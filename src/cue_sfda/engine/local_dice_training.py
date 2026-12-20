"""Four-prompt Local Dice training for Stage W and shared-initialization arms."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint, checkpoint_sequential

from cue_sfda.engine.ema_self_training import EMASelfTrainingExperiment
from cue_sfda.engine.p3a_stage2 import (
    _balanced_elementwise_bce,
    _four_prompt_probability_and_logs,
)
from cue_sfda.engine.p3a_refreshed_supervision import compute_refreshed_patch_losses
from cue_sfda.engine.local_dice_mechanisms import (
    interval_candidate_loss, local_dice_directional_reliability,
)
from cue_sfda.method.losses import masked_soft_dice_loss
from cue_sfda.high_selection.amp import scaler_will_skip_step


def masked_channel_mean(features: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Pool selected spatial positions while preserving the feature channel axis."""
    weight = mask.to(dtype=features.dtype)
    return (features * weight).sum(dim=(0, 2, 3, 4)) / weight.sum().clamp_min(1.0)


class _CheckpointedModule(torch.nn.Module):
    """Recompute a frozen 3D decoder block during backward to fit four prompts."""

    def __init__(self, module):
        super().__init__()
        self.module = module

    def forward(self, *args):
        if self.training and torch.is_grad_enabled():
            if len(args) == 1 and hasattr(self.module, "all_modules"):
                return checkpoint_sequential(
                    self.module.all_modules, 2, args[0], use_reentrant=False
                )
            return checkpoint(self.module, *args, use_reentrant=False)
        return self.module(*args)


class LocalDiceExperiment(EMASelfTrainingExperiment):
    """Reuse VoxTell LoRA/EMA/checkpoint machinery with fixed four-prompt targets."""

    def __init__(self, config, runtime, train_cases, logger, cache_dir, prompts, stage, evidence_bank=None):
        super().__init__(config, runtime, train_cases, logger)
        decoder = getattr(getattr(runtime.model, "source_model", None), "decoder", None)
        if decoder is not None and not getattr(decoder, "_local_dice_checkpointed", False):
            decoder.stages = torch.nn.ModuleList(_CheckpointedModule(m) for m in decoder.stages)
            decoder.transpconvs = torch.nn.ModuleList(_CheckpointedModule(m) for m in decoder.transpconvs)
            decoder._local_dice_checkpointed = True
        self.prompts = list(prompts)
        self.stage = stage
        self.variant = f"local-dice-{stage}"
        self.night_variant = str(config.get("local_dice", {}).get("night_variant", "B0_control"))
        self.quality_q_by_case = dict(config.get("local_dice", {}).get("quality_q_by_case", {}))
        self.pixel_cache_dir = Path(config.get("local_dice", {}).get("pixel_cache_dir", "" )).resolve()
        self.view_cache_dir = Path(config.get("local_dice", {}).get("view_cache_dir", "" )).resolve()
        self.current_prompt_index = 0
        self.evidence_bank = evidence_bank
        self.cache_dir = Path(cache_dir).resolve()
        self.cache_case = None
        self.cache_arrays = None
        self.prompt_generator = torch.Generator(device="cpu").manual_seed(int(config["experiment"]["seed"]) + 2_000_300)
        self.reference_generator = torch.Generator(device="cpu").manual_seed(int(config["experiment"]["seed"]) + 9_000_301)
        self.teacher_prompt_forwards = 0
        self.student_prompt_forwards = 0

    def _cache(self, case):
        if self.cache_case != case.name:
            path = self.cache_dir / f"{case.name.removesuffix('.nii.gz')}.npz"
            with np.load(path, allow_pickle=False) as z:
                self.cache_arrays = {k: z[k].copy() for k in ("valid", "reliable", "reliable_fg", "reliable_bg", "fn", "fp", "prompt_views")}
                self.cache_meta = json.loads(str(z["metadata"].item()))
            if self.night_variant == "I1_interval":
                view_path = self.view_cache_dir / f"{case.name.removesuffix('.nii.gz')}.npz"
                with np.load(view_path, allow_pickle=False) as z:
                    image_views = z["image_views"].astype(np.float32, copy=False)
                    frozen_prompts = z["prompt_views"].astype(np.float32, copy=False)
                    view_meta = json.loads(str(z["metadata"].item()))
                with view_path.open("rb") as stream:
                    view_sha = hashlib.file_digest(stream, "sha256").hexdigest()
                if (view_meta.get("model_checkpoint_sha256") != self.cache_meta.get("checkpoint_sha256") or
                        view_meta.get("case_id") != case.name or frozen_prompts.shape[0] != 4 or
                        image_views.shape[0] != 10 or
                        tuple(view_meta.get("padded_shape", ())) != tuple(self.cache_arrays["valid"].shape) or
                        tuple(view_meta.get("roi_shape", ())) != tuple(image_views.shape[-3:]) or
                        view_sha != self.cache_meta.get("probability_sha256")):
                    raise ValueError(f"Frozen-view binding mismatch for {case.name}")
                roi = tuple(slice(int(a), int(b)) for a, b in view_meta["roi_slicer"])
                rel_fg, rel_bg = local_dice_directional_reliability(image_views, frozen_prompts)
                padded_fg = np.zeros_like(self.cache_arrays["valid"], dtype=np.float32)
                padded_bg = np.zeros_like(self.cache_arrays["valid"], dtype=np.float32)
                padded_fg[roi], padded_bg[roi] = rel_fg, rel_bg
                self.cache_arrays["reliability_foreground"] = padded_fg
                self.cache_arrays["reliability_background"] = padded_bg
            self.cache_case = case.name
        return self.cache_arrays

    def set_training_step(self, zero_based_step: int) -> None:
        """Set P0's balanced prompt cycle without consuming the shared data RNG."""
        self.current_prompt_index = int(zero_based_step) % len(self.prompt_embeddings)

    def _mask_patch(self, arrays, key, slicer):
        x = np.ascontiguousarray(arrays[key][tuple(slicer)])
        return torch.from_numpy(x.astype(bool, copy=False)).to(self.device)[None, None]

    def _float_patch(self, arrays, key, slicer):
        x = np.ascontiguousarray(arrays[key][tuple(slicer)])
        return torch.from_numpy(x.astype(np.float32, copy=False)).to(self.device)[None, None]

    def _prompt_patch(self, arrays, slicer):
        x = np.ascontiguousarray(arrays["prompt_views"][(slice(None), *slicer)])
        return torch.from_numpy(x).to(self.device)[None]

    def _teacher_target(self, image):
        if self.night_variant == "P0_cross_prompt_uniform":
            values = []
            with self.teacher.activate(), torch.no_grad(), self._autocast():
                for index, embedding in enumerate(self.prompt_embeddings):
                    if index == self.current_prompt_index:
                        continue
                    values.append(torch.sigmoid(self.model(image, embedding).float()))
                    self.teacher_prompt_forwards += 1
            return torch.stack(values, dim=0).mean(0).detach()
        values = []
        with self.teacher.activate(), torch.no_grad(), self._autocast():
            for embedding in self.prompt_embeddings:
                values.append(torch.sigmoid(self.model(image, embedding).float()))
                self.teacher_prompt_forwards += 1
        return torch.stack(values).mean(0).detach()

    def _student_mix(self, image, align):
        if self.night_variant == "P0_cross_prompt_uniform":
            self.student_prompt_forwards += 1
            with self._autocast():
                logits = align(checkpoint(
                    self.model, image, self.prompt_embeddings[self.current_prompt_index],
                    use_reentrant=False,
                ).float())
            return torch.sigmoid(logits), F.logsigmoid(logits), F.logsigmoid(-logits)
        self.student_prompt_forwards += len(self.prompt_embeddings)
        with self._autocast():
            return _four_prompt_probability_and_logs(self.model, image, self.prompt_embeddings, align)

    def _entropy_loss(self, probability, arrays, slicer, reliable_fg, fn, fp):
        prompt_views = self._prompt_patch(arrays, slicer)
        fg_agree = (prompt_views >= .5).sum(dim=1, keepdim=True) >= 3
        bg_agree = (prompt_views < .5).sum(dim=1, keepdim=True) >= 3
        student_fg = probability.detach() >= .5
        pos = (reliable_fg | fn) & fg_agree & student_fg
        neg = fp & bg_agree & ~student_fg
        p = probability.float().clamp(1e-7, 1 - 1e-7)
        entropy = -(p * p.log2() + (1 - p) * (1 - p).log2())
        directions = [entropy[mask].mean() for mask in (pos.detach(), neg.detach()) if bool(mask.any())]
        return torch.stack(directions).mean() if directions else probability.sum() * 0.0

    def _select_references(self, class_name, case_name):
        if self.evidence_bank is None:
            return None
        rows = self.evidence_bank[class_name]
        keep = [i for i, name in enumerate(rows["case_names"]) if name != case_name]
        if not keep:
            return None
        count = min(8, len(keep))
        perm = torch.randperm(len(keep), generator=self.reference_generator)[:count].tolist()
        ix = [keep[i] for i in perm]
        return torch.as_tensor(rows["features"][ix], dtype=torch.float32, device=self.device).detach()

    def _semantic_loss(self, image, arrays, slicer, case_name, student_view):
        if self.stage != "B1":
            return image.sum() * 0.0, image.sum() * 0.0
        # Keep the channelwise native mask-head contribution: D5 pre-head
        # visual features multiplied by the projected prompt query. Its channel
        # sum is the decoder's native final einsum logit.
        source_model = self.runtime.model.source_model
        with self._autocast():
            _, diagnostics = checkpoint(
                lambda image, embedding: source_model(image, embedding, return_features=True),
                student_view.image, self.prompt_embeddings[0], use_reentrant=False,
            )
            projected_query = source_model.project_to_decoder_channels[0](diagnostics["mask_embedding"])
        features = student_view.align(diagnostics["d5_pre_head"][:, 0].float())
        projected_query = projected_query[:, 0].float()
        pos_mask = self._mask_patch(arrays, "reliable_fg", slicer)
        fp_mask = self._mask_patch(arrays, "fp", slicer)
        def pooled(mask):
            m = F.adaptive_max_pool3d(mask.float(), features.shape[-3:]) > 0
            if not bool(m.any()): return None
            visual = F.normalize(masked_channel_mean(features, m), dim=0)
            return F.normalize(visual * F.normalize(projected_query[0], dim=0), dim=0)
        q_pos, q_neg = pooled(pos_mask), pooled(fp_mask)
        pos_ref = self._select_references("positive", case_name)
        neg_ref = self._select_references("negative", case_name)
        zero = features.sum() * 0.0
        terms = []
        if q_pos is not None and pos_ref is not None:
            positive_cosine = F.cosine_similarity(pos_ref, q_pos[None], dim=1)
            terms.append(F.relu(.5 - positive_cosine).mean())
        if q_neg is not None and neg_ref is not None:
            negative_cosine = F.cosine_similarity(neg_ref, q_neg[None], dim=1)
            terms.append(F.relu(negative_cosine - .2).mean())
        semantic = torch.stack(terms).mean() if terms else zero
        # Matched control uses BCE at the same positive/negative regions and never loads references.
        control = zero
        return semantic, control

    def train_iteration(self, case, partner):
        volume, slicers = self.store.sliding_window(case, self.tile_step_size)
        partner_volume, partner_slicers = self.store.sliding_window(partner, self.tile_step_size)
        arrays = self._cache(case)
        self.optimizer.zero_grad(set_to_none=True)
        effective = skipped = low_voxels = candidate_only_patches = 0
        sums = {k: 0.0 for k in ("total", "high", "low", "entropy", "semantic", "control")}
        last_grad_scale = float("nan")
        threshold = float(self.config["method"].get("probability_threshold", .5))
        minimum = int(self.config["method"].get("min_pseudo_foreground_voxels", 8))
        for index, slicer in enumerate(slicers):
            image = self._patch(volume, slicer)
            target = self._teacher_target(image)
            reliable = self._mask_patch(arrays, "reliable", slicer)
            reliable_fg = self._mask_patch(arrays, "reliable_fg", slicer)
            reliable_bg = self._mask_patch(arrays, "reliable_bg", slicer)
            fn = self._mask_patch(arrays, "fn", slicer)
            fp = self._mask_patch(arrays, "fp", slicer)
            high_valid = int((target >= threshold).sum()) >= minimum and int((reliable_fg & (target >= threshold)).sum()) >= minimum
            candidate_valid = bool((fn | fp).any())
            if (self.stage == "W" and not high_valid) or (
                self.stage != "W" and not (high_valid or candidate_valid)
            ):
                skipped += 1; continue
            partner_slicer = partner_slicers[index % len(partner_slicers)]
            partner_image = self._patch(partner_volume, partner_slicer)
            student_view = self.views.make_views(image, partner_image, count=2)[1]
            self.model.train()
            probability, log_p, log_1mp = self._student_mix(student_view.image, student_view.align)
            bce_element = -target * log_p - (1 - target) * log_1mp
            if self.stage == "W":
                high_bce = _balanced_elementwise_bce(bce_element, target, reliable.float(), threshold)
                high_dice = masked_soft_dice_loss(probability, target, reliable.float())
                high_loss = high_bce + high_dice if high_valid else probability.sum() * 0.0
                low_loss = probability.sum() * 0.0
            else:
                losses = compute_refreshed_patch_losses(
                    "N1", probability, target, reliable, fn, fp, high_valid, threshold,
                    1.0, 1.0, mixture_log_p=log_p, mixture_log_1mp=log_1mp,
                    allow_low_without_high=True,
                )
                high_loss = losses["loss_high"]
                if self.night_variant == "I1_interval":
                    q = float(self.quality_q_by_case.get(case.name, 0.0))
                    reliability_foreground = self._float_patch(
                        arrays, "reliability_foreground", slicer
                    )
                    reliability_background = self._float_patch(
                        arrays, "reliability_background", slicer
                    )
                    low_loss = interval_candidate_loss(
                        probability, self._prompt_patch(arrays, slicer),
                        reliability_foreground, reliability_background,
                        fn, fp, q,
                    )
                else:
                    low_loss = losses["loss_low"]
            entropy_loss = self._entropy_loss(probability, arrays, slicer, reliable_fg, fn, fp) if self.stage == "E1" else probability.sum() * 0.0
            semantic_loss, control_loss = self._semantic_loss(image, arrays, slicer, case.name, student_view) \
                if self.stage != "B1" else (probability.sum() * 0.0, probability.sum() * 0.0)
            if self.stage == "B1-control":
                # Same supervised regions as B1's evidence objective; control has no feature comparison.
                control_terms = []
                if bool(reliable_fg.any()):
                    control_terms.append(_balanced_elementwise_bce(bce_element, target, reliable_fg.float(), threshold))
                if bool(fp.any()):
                    control_terms.append(_balanced_elementwise_bce(-fp.float() * log_1mp, torch.zeros_like(target), fp.float(), threshold))
                control_loss = torch.stack(control_terms).mean() if control_terms else probability.sum() * 0.0
            extra = semantic_loss if self.stage == "B1" else control_loss if self.stage == "B1-control" else entropy_loss if self.stage == "E1" else probability.sum() * 0.0
            scale = float(self.config.get("local_dice", {}).get("lambda", 0.0))
            total = high_loss + low_loss + scale * extra
            if not torch.isfinite(total):
                raise FloatingPointError(f"Non-finite {self.stage} loss at {case.name} patch {index}")
            if self.stage == "E1" and bool(entropy_loss.requires_grad):
                ent_grads = torch.autograd.grad(entropy_loss, self.runtime.trainable_parameters, retain_graph=True, allow_unused=True)
                base_grads = torch.autograd.grad(high_loss + low_loss, self.runtime.trainable_parameters, retain_graph=True, allow_unused=True)
                ent_norm = torch.sqrt(sum((g.float().square().sum() for g in ent_grads if g is not None), torch.zeros((), device=self.device)))
                base_norm = torch.sqrt(sum((g.float().square().sum() for g in base_grads if g is not None), torch.zeros((), device=self.device)))
                last_grad_scale = float((scale * ent_norm / base_norm.clamp_min(1e-12)).detach())
            if self.stage == "B1":
                self.scaler.scale(high_loss + low_loss).backward()
                semantic_loss, control_loss = self._semantic_loss(image, arrays, slicer, case.name, student_view)
                weighted_semantic = scale * semantic_loss
                if not torch.isfinite(weighted_semantic):
                    raise FloatingPointError(f"Non-finite B1 semantic loss at {case.name} patch {index}")
                self.scaler.scale(weighted_semantic).backward()
                total = high_loss.detach() + low_loss.detach() + weighted_semantic.detach()
            else:
                self.scaler.scale(total).backward()
            effective += 1; low_voxels += int((fn | fp).sum())
            candidate_only_patches += int(not high_valid and candidate_valid)
            for key, val in (("total", total), ("high", high_loss), ("low", low_loss),
                             ("entropy", entropy_loss), ("semantic", semantic_loss), ("control", control_loss)):
                sums[key] += float(val.detach())
        stepped = False
        if effective:
            self.scaler.unscale_(self.optimizer)
            for parameter in self.runtime.trainable_parameters:
                if parameter.grad is not None: parameter.grad.div_(effective)
            grad_norm = torch.nn.utils.clip_grad_norm_(self.runtime.trainable_parameters, float(self.config["train"]["max_grad_norm"]))
            skip = scaler_will_skip_step(self.scaler, self.optimizer)
            self.scaler.step(self.optimizer); self.scaler.update(); stepped = not skip
            if stepped:
                self.successful_steps += 1
                if self.successful_steps % self.ema_interval == 0: self.teacher.update()
        else:
            grad_norm = torch.tensor(0.0); self.optimizer.zero_grad(set_to_none=True)
        d = max(effective, 1)
        return {"case_id": case.name, "effective_patches": effective, "skipped_patches": skipped,
                "candidate_only_effective_patches": candidate_only_patches,
                "low_candidate_voxels": low_voxels, "optimizer_step_executed": int(stepped),
                "successful_optimizer_steps": self.successful_steps, "ema_update_count": self.teacher.update_count,
                "teacher_prompt_forwards": self.teacher_prompt_forwards,
                "student_prompt_forwards": self.student_prompt_forwards,
                "gradient_norm": float(grad_norm), "entropy_to_base_gradient_ratio": last_grad_scale,
                **{f"loss_{k}": v / d for k, v in sums.items()}}
