import numpy as np
import torch

from divide_conquer.train import Trainer, StrongViewGenerator, slices, M
from cue_sfda.method.losses import (
    balanced_masked_binary_cross_entropy_from_logits as balanced_bce,
    masked_soft_dice_loss,
)


def verified_region(reliable, own, reference=None, votes=None):
    if reference is None:
        return reliable, own
    foreground = reference >= 0.5
    consensus = torch.where(foreground, votes >= 6, votes <= 2)
    agree = (own >= 0.5) == foreground
    return reliable & consensus & agree, (own + reference) * 0.5


def reconstruction_region(reliable, reference, votes):
    foreground = reference >= 0.5
    consensus = torch.where(foreground, votes >= 6, votes <= 2)
    return ~reliable & consensus, reference


def visual_semantic_regions(reliable, own, semantic, votes, visual, visual_only=False):
    """Create symmetric C/D masks from fixed visual confidence and optional R5 agreement."""
    visual_confident = (visual >= 0.75) | (visual <= 0.25)
    if visual_only:
        evidence = visual_confident
        target = visual
    else:
        semantic_foreground = semantic >= 0.5
        semantic_consensus = torch.where(semantic_foreground, votes >= 6, votes <= 2)
        evidence = (visual_confident & semantic_consensus &
                    ((visual >= 0.5) == semantic_foreground))
        target = (semantic + visual) * 0.5
    c_region = reliable & evidence & ((own >= 0.5) == (target >= 0.5))
    d_region = ~reliable & evidence
    return c_region, target, d_region, target


class LabTrainer(Trainer):
    def branch(self, iteration, index, partner, weights):
        meta = self.meta[index]
        if meta['group'] == 'high':
            return super().branch(iteration, index, partner, weights)
        runtime = self.rt
        params = M.activate(runtime, True)
        volume, windows, geometry = self.store.sliding_window_with_geometry(self.cases[index], 0.5)
        other, partner_windows = self.store.sliding_window(self.cases[partner], 0.5)
        filename = f"{meta['index']:03}.npz"
        with np.load(self.mask_dir / filename) as cached:
            reliable = torch.from_numpy(cached['r']).to(runtime.device)
            own = torch.from_numpy(cached['self_prob']).to(runtime.device)
            self_consensus = (torch.from_numpy(cached['soft']).to(runtime.device)
                              if self.cfg['arm'] == 'K4' else None)
        if own.shape != geometry['roi_shape'] or reliable.shape != own.shape:
            raise ValueError('Low supervision geometry mismatch')
        if self_consensus is not None and (self_consensus.shape != own.shape or
                                           not bool(torch.isfinite(self_consensus).all()) or
                                           not bool(((self_consensus >= 0) & (self_consensus <= 1)).all())):
            raise ValueError('Invalid frozen self-view consensus')
        reference = votes = visual = None
        if self.cfg['arm'] in ('K3_R2', 'K5_R2', 'K3_R3', 'K5_R3',
                               'K3_R4', 'K5_R4',
                               'K3_R5', 'K4', 'K5_R5', 'K5_R1',
                               'K6', 'K6_visual_only'):
            with np.load(self.reference_dir / filename) as cached:
                if cached['teacher'].item() != self.teacher_hash:
                    raise ValueError('Reference checkpoint mismatch')
                strategy = ('R5' if self.cfg['arm'] == 'K4' or self.cfg['arm'].startswith('K6')
                            else self.cfg['arm'].split('_', 1)[1])
                if 'strategy' in cached and cached['strategy'].item() != strategy:
                    raise ValueError('Reference strategy mismatch')
                reference = torch.from_numpy(cached['probability']).to(runtime.device)
                votes = torch.from_numpy(cached['votes']).to(runtime.device)
                if self.cfg['arm'].startswith('K6'):
                    visual = torch.from_numpy(cached['visual']).to(runtime.device)
            if reference.shape != own.shape or votes.shape != own.shape:
                raise ValueError('Reference geometry mismatch')
            if visual is not None and (visual.shape != own.shape or
                                       not bool(torch.isfinite(visual).all()) or
                                       not bool(((visual >= 0) & (visual <= 1)).all())):
                raise ValueError('Invalid local visual reference')
        if self.cfg['arm'].startswith('K6'):
            region, target, d_region, d_target = visual_semantic_regions(
                reliable, own, reference, votes, visual,
                visual_only=self.cfg['arm'] == 'K6_visual_only')
        else:
            region, target = verified_region(reliable, own, reference, votes)
        if self.cfg['arm'] == 'K4':
            d_region, _ = reconstruction_region(reliable, reference, votes)
            d_target = self_consensus
        elif self.cfg['arm'].startswith('K5_'):
            d_region, d_target = reconstruction_region(reliable, reference, votes)
        elif not self.cfg['arm'].startswith('K6'):
            d_region, d_target = torch.zeros_like(reliable), own
        comparison = target if self.cfg['arm'].startswith('K6') else reference
        info = dict(group='low', index=index, partner=partner, patches=len(windows),
                    active=0, background_only=0, loss=0.0, supervised=0,
                    reliable=int(reliable.sum()), reliable_fg=int((reliable & (own >= 0.5)).sum()),
                    retained=int(region.sum()), retained_fg=int((region & (own >= 0.5)).sum()),
                    d_retained=int(d_region.sum()), d_retained_fg=int((d_region & (d_target >= 0.5)).sum()),
                    conflicts=int((reliable & ((own >= 0.5) != (comparison >= 0.5))).sum())
                    if comparison is not None else 0,
                    visual_confident=int(((visual >= 0.75) | (visual <= 0.25)).sum())
                    if visual is not None else 0)
        gradients = {}
        for number, window in enumerate(windows):
            patch, roi = slices(window, meta['roi'])
            mask = region[roi]
            d_mask = d_region[roi]
            if not bool(mask.any()) and not bool(d_mask.any()):
                continue
            labels = target[roi]
            info['background_only'] += int(not bool((((labels >= 0.5) & mask) |
                                                     ((d_target[roi] >= 0.5) & d_mask)).any()))
            info['supervised'] += int(mask.sum() + d_mask.sum())
            image = self.store.extract_patch(volume, window)[None].to(runtime.device)
            alternate = partner_windows[number % len(partner_windows)]
            style = self.store.extract_patch(other, alternate)[None].to(runtime.device)
            seed = 43 + iteration * 10000 + index * 64 + number
            view = StrongViewGenerator(self.cfg['method'], seed).make_views(image, style, 2)[1]
            with torch.autocast('cuda'):
                logits = runtime.model(view.image, runtime.embedding)
            aligned = M.finite(view.align(logits)[0, 0][patch].float())
            terms = {}
            if bool(mask.any()):
                terms['C'] = balanced_bce(aligned, labels, mask) + masked_soft_dice_loss(aligned.sigmoid(), labels, mask)
            if bool(d_mask.any()):
                terms['D'] = balanced_bce(aligned, d_target[roi], d_mask)
            loss = sum(terms.values())
            info['loss'] += float(loss.detach())
            info['active'] += 1
            for key, vector in M.gradients(terms, params, self.scale, True).items():
                if key in gradients:
                    gradients[key].add_(vector)
                else:
                    gradients[key] = vector
            del logits, aligned, loss
        if gradients:
            for vector in gradients.values():
                vector.div_(info['active'])
            info['loss'] /= info['active']
        info['grad_total'] = float(sum(gradients.values()).norm()) if gradients else 0.0
        return info, gradients, params
