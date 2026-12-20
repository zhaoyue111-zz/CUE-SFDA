import math
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as functional

import common
from divide_conquer.train import slices
from nnunetv2.inference.sliding_window_prediction import compute_gaussian


SCALES = (3, 4)
TOKEN_LIMIT = 32
REFERENCE_COUNT = 8
TEMPERATURE = 0.1


def token_grid(feature, valid):
    shape = feature.shape[-3:]
    coverage = functional.adaptive_avg_pool3d(valid[None].float(), shape).flatten()
    tokens = feature[0].flatten(1).T.float()
    return functional.normalize(tokens, dim=1), coverage


def sample_support(feature, valid, foreground, background, generator):
    tokens, coverage = token_grid(feature, valid)
    shape = feature.shape[-3:]
    fg_mass, bg_mass = functional.adaptive_avg_pool3d(
        torch.stack([foreground, background]).float(), shape).flatten(1)
    fg = torch.where(fg_mass > 0)[0]
    bg = torch.where((fg_mass == 0) & (bg_mass > 0) & (bg_mass >= coverage * 0.5))[0]
    count = min(TOKEN_LIMIT, len(fg), len(bg))
    if not count:
        return None
    selected = []
    for indices in (fg, bg):
        order = torch.randperm(len(indices), generator=generator)[:count]
        selected.append(tokens[indices[order]].half().cpu())
    descriptor = functional.normalize(tokens[coverage > 0].mean(0), dim=0)
    return torch.stack(selected), descriptor.half().cpu()


def build_bank(trainer, encode, extract, folder, groups=('high',)):
    runtime = trainer.rt
    model = runtime.model.source_model
    generator = torch.Generator().manual_seed(42)
    bank = []
    skipped = dict(no_foreground=0, missing_support=0)
    for case, meta in zip(trainer.cases, trainer.meta, strict=True):
        if meta['group'] not in groups:
            continue
        case_index = meta['index']
        with np.load(trainer.mask_dir / f'{case_index:03}.npz') as masks:
            reliable, prediction = masks['r'], masks['fg']
        volume, windows = trainer.store.sliding_window(case, 0.5)
        for number, window in enumerate(windows):
            patch, roi = slices(window, meta['roi'])
            positive = reliable[roi] & prediction[roi]
            if not positive.any():
                skipped['no_foreground'] += 1
                continue
            negative = reliable[roi] & ~prediction[roi]
            valid = torch.zeros(runtime.patch_size, dtype=torch.bool, device=runtime.device)
            foreground, background = torch.zeros_like(valid), torch.zeros_like(valid)
            valid[patch] = True
            foreground[patch] = torch.from_numpy(positive).to(runtime.device)
            background[patch] = torch.from_numpy(negative).to(runtime.device)
            image = trainer.store.extract_patch(volume, window)[None].to(runtime.device)
            with torch.autocast('cuda'):
                skips = encode(model, image)
                query = extract(model, skips, runtime.embedding)
            pairs = [sample_support(skips[level], valid, foreground, background, generator)
                     for level in SCALES]
            if any(pair is None for pair in pairs):
                skipped['missing_support'] += 1
                del skips
                continue
            entry = dict(case=case_index, patch=number, start=[axis.start for axis in window],
                         quality=meta['quality_score'], query=query.cpu(), teacher=trainer.teacher_hash,
                         tokens=[pair[0] for pair in pairs], pooled=[pair[1] for pair in pairs])
            torch.save(dict(**entry, maps=[skips[level].half().cpu() for level in SCALES],
                            fg=torch.from_numpy(np.packbits(positive)), bg=torch.from_numpy(np.packbits(negative)),
                            roi_shape=list(positive.shape), offset=[axis.start for axis in patch]),
                       folder / f'{case_index:03}_{number:03}.pt')
            bank.append(entry)
            del skips
    common.write(folder / 'manifest.json', dict(teacher=trainer.teacher_hash, count=len(bank),
                 groups=sorted(groups),
                 skipped=skipped, scales=SCALES, tokens=TOKEN_LIMIT, top_k=5, top_fraction=0.01,
                 visual='sigmoid(mean of scale and reference cosine margins / 0.1); uncalibrated'))
    if len(bank) < REFERENCE_COUNT:
        raise RuntimeError(f'Reference bank requires eight valid patches; found {len(bank)}')
    return bank


def local_margin(query, support):
    support = functional.normalize(support.float(), dim=-1)
    top = min(5, support.size(1))
    similarity = query @ support.flatten(0, 1).T
    scores = similarity.view(len(query), 2, -1).topk(top, dim=-1).values.mean(-1)
    return scores[:, 0] - scores[:, 1]


def distinct_best(scores, cases, count=REFERENCE_COUNT):
    order = sorted(range(len(scores)), key=lambda index: -scores[index])
    seen, unique, remaining = set(), [], []
    for index in order:
        (remaining if cases[index] in seen else unique).append(index)
        seen.add(cases[index])
    return (unique + remaining)[:count]


def retrieve(skips, valid, bank):
    scores = torch.zeros(len(bank), device=valid.device)
    grids = []
    for scale, level in enumerate(SCALES):
        tokens, coverage = token_grid(skips[level], valid)
        active = coverage > 0
        query = tokens[active]
        take = max(1, math.ceil(len(query) * 0.01))
        grids.append((query, active, skips[level].shape[-3:]))
        for index, entry in enumerate(bank):
            margin = local_margin(query, entry['tokens'][scale])
            scores[index] += margin.topk(take).values.mean() / len(SCALES)
    if not bool(torch.isfinite(scores).all()):
        raise FloatingPointError('Nonfinite R5 retrieval score')
    indices = distinct_best(scores.tolist(), [entry['case'] for entry in bank])
    visual = torch.zeros_like(valid, dtype=torch.float32)
    for scale, (query, active, shape) in enumerate(grids):
        margin = torch.zeros_like(active, dtype=torch.float32)
        margin[active] = torch.stack([local_margin(query, bank[index]['tokens'][scale])
                                      for index in indices]).mean(0)
        visual += functional.interpolate(margin.view(1, 1, *shape), size=valid.shape,
                                         mode='trilinear', align_corners=False)[0, 0] / len(SCALES)
    return indices, scores[indices].tolist(), visual / TEMPERATURE


def random_retrieve(bank, case_index, patch_index=0):
    generator = np.random.default_rng(42000 + case_index * 10000 + patch_index)
    eligible = [index for index, entry in enumerate(bank) if entry['case'] != case_index]
    generator.shuffle(eligible)
    selected = distinct_best([-float(position) for position in range(len(eligible))],
                             [bank[index]['case'] for index in eligible])
    return [eligible[position] for position in selected]


def diverse_retrieve(bank, case_index):
    eligible = [index for index, entry in enumerate(bank) if entry['case'] != case_index]
    embeddings = torch.cat([bank[index]['query'].float().reshape(1, -1).cpu()
                            for index in eligible])
    embeddings = functional.normalize(embeddings, dim=1)
    similarity = embeddings @ embeddings.T
    selected = [int(similarity.mean(1).argmax())]
    seen = {bank[eligible[selected[0]]]['case']}
    while len(selected) < REFERENCE_COUNT:
        nearest_similarity = similarity[:, selected].max(1).values
        candidates = [position for position, index in enumerate(eligible)
                      if position not in selected and bank[index]['case'] not in seen]
        if not candidates:
            candidates = [position for position in range(len(eligible)) if position not in selected]
        choice = min(candidates, key=lambda position: (float(nearest_similarity[position]),
                                                       bank[eligible[position]]['case'],
                                                       bank[eligible[position]]['patch']))
        selected.append(choice)
        seen.add(bank[eligible[choice]]['case'])
    return [eligible[position] for position in selected]


def global_retrieve(skips, valid, bank, case_index):
    """Rank references by foreground-agnostic, globally pooled visual features."""
    query_descriptors = []
    for level in SCALES:
        tokens, coverage = token_grid(skips[level], valid)
        active = coverage > 0
        if not bool(active.any()):
            raise ValueError('R4 query patch has no valid visual tokens')
        query_descriptors.append(functional.normalize(tokens[active].mean(0), dim=0))
    scores = []
    cases = []
    eligible = []
    for index, entry in enumerate(bank):
        if entry['case'] == case_index:
            continue
        score = sum(float((query * functional.normalize(entry['pooled'][scale].float(), dim=0)).sum())
                    for scale, query in enumerate(query_descriptors)) / len(SCALES)
        eligible.append(index)
        scores.append(score)
        cases.append(entry['case'])
    if len(eligible) < REFERENCE_COUNT or not all(math.isfinite(score) for score in scores):
        raise FloatingPointError('Invalid R4 global retrieval scores')
    positions = distinct_best(scores, cases)
    return [eligible[position] for position in positions], [scores[position] for position in positions]


def load_shared_bank(folder, teacher_hash, device):
    manifest = common.read(folder / 'manifest.json')
    if manifest['teacher'] != teacher_hash or manifest['count'] < REFERENCE_COUNT:
        raise ValueError('Shared reference bank checkpoint mismatch')
    entries = []
    for path in sorted(folder.glob('[0-9][0-9][0-9]_[0-9][0-9][0-9].pt')):
        item = torch.load(path, map_location='cpu', weights_only=True)
        if item['teacher'] != teacher_hash:
            raise ValueError(f'Reference token checkpoint mismatch: {path.name}')
        entries.append({key: item[key] for key in ('case', 'patch', 'quality', 'query', 'tokens', 'pooled')})
    if len(entries) != manifest['count']:
        raise ValueError('Incomplete shared reference bank')
    for entry in entries:
        entry['query'] = entry['query'].to(device)
        entry['tokens'] = [tokens.to(device) for tokens in entry['tokens']]
        entry['pooled'] = [descriptor.to(device) for descriptor in entry['pooled']]
    return entries


def predict_case(trainer, case, meta, bank, encode, decode, folder, strategy='R5'):
    runtime = trainer.rt
    model = runtime.model.source_model
    volume, windows, geometry = trainer.store.sliding_window_with_geometry(case, 0.5)
    if list(geometry['padded_shape']) != meta['padded']:
        raise ValueError('Reference patch coordinates changed')
    shape = geometry['roi_shape']
    gaussian = compute_gaussian(runtime.patch_size, sigma_scale=1 / 8, value_scaling_factor=10,
                                dtype=torch.float16, device=runtime.device).float()
    totals = torch.zeros((REFERENCE_COUNT + 1, *shape), device=runtime.device)
    weights = torch.zeros(shape, device=runtime.device)
    retrieval = []
    for number, window in enumerate(windows):
        patch, roi = slices(window, meta['roi'])
        valid = torch.zeros(runtime.patch_size, dtype=torch.bool, device=runtime.device)
        valid[patch] = True
        image = trainer.store.extract_patch(volume, window)[None].to(runtime.device)
        with torch.autocast('cuda'):
            skips = encode(model, image)
        if strategy == 'R5':
            selected, scores, visual = retrieve(skips, valid, bank)
        elif strategy in ('R1', 'R2'):
            selected = random_retrieve(bank, meta['index'], number)
            scores = [0.0] * len(selected)
            visual = torch.zeros_like(valid, dtype=torch.float32)
        elif strategy == 'R3':
            selected = diverse_retrieve(bank, meta['index'])
            scores = [0.0] * len(selected)
            visual = torch.zeros_like(valid, dtype=torch.float32)
        elif strategy == 'R4':
            selected, scores = global_retrieve(skips, valid, bank, meta['index'])
            visual = torch.zeros_like(valid, dtype=torch.float32)
        else:
            raise ValueError(f'Unsupported reference strategy: {strategy}')
        weight = gaussian[patch]
        weights[roi] += weight
        totals[-1][roi] += visual[patch] * weight
        for rank, index in enumerate(selected):
            reference = bank[index]
            if reference['case'] == meta['index']:
                raise ValueError('Self reference is forbidden')
            with torch.autocast('cuda'):
                logits = decode(model, skips, reference['query'])[0, 0]
            totals[rank][roi] += logits[patch].float() * weight
            retrieval.append(dict(window=number, rank=rank, case=reference['case'],
                                  patch=reference['patch'], quality=reference['quality'], score=scores[rank]))
        del skips
    if not bool((weights > 0).all()) or not bool(torch.isfinite(totals).all()):
        raise FloatingPointError('Invalid reference fusion')
    totals.div_(weights).sigmoid_()
    probability = totals[:-1].mean(0).cpu().numpy()
    votes = (totals[:-1] >= 0.5).sum(0).byte().cpu().numpy()
    variance = totals[:-1].var(0, unbiased=False).cpu().numpy()
    stem = f"{meta['index']:03}"
    with np.load(trainer.mask_dir / f'{stem}.npz') as cached:
        own = cached['self_prob']
    temporary = folder / f'{stem}.npz.writing.npz'
    np.savez_compressed(temporary, teacher=trainer.teacher_hash, strategy=strategy,
                        probability=probability, votes=votes, variance=variance,
                        visual=totals[-1].cpu().numpy(), difference=probability-own)
    with np.load(temporary) as checked:
        if checked['probability'].shape != own.shape or checked['teacher'].item() != trainer.teacher_hash:
            raise ValueError('Incomplete reference cache')
    os.replace(temporary, folder / f'{stem}.npz')
    common.write(folder / f'{stem}.json', dict(teacher=trainer.teacher_hash, strategy=strategy, retrieval=retrieval,
                 self_fg=int((own >= 0.5).sum()), ref_fg=int((probability >= 0.5).sum()),
                 consensus_fg=int((votes >= 6).sum()), consensus_bg=int((votes <= 2).sum()),
                 variance=float(variance.mean())))


def prepare_from_shared(trainer, source_bank, encode, decode, strategy):
    folder = trainer.d / 'reference_predictions'
    folder.mkdir(exist_ok=True)
    bank = load_shared_bank(Path(source_bank), trainer.teacher_hash, trainer.rt.device)
    for case, meta in zip(trainer.cases, trainer.meta, strict=True):
        if meta['group'] != 'low':
            continue
        path = folder / f"{meta['index']:03}.npz"
        if path.is_file():
            try:
                with np.load(path) as cached:
                    if (cached['teacher'].item() == trainer.teacher_hash and
                            cached['strategy'].item() == strategy and
                            cached['probability'].shape == tuple(end - start for start, end in meta['roi'])):
                        continue
            except (OSError, KeyError, ValueError):
                pass
        predict_case(trainer, case, meta, bank, encode, decode, folder, strategy)
        print(strategy, 'cached', meta['index'], flush=True)
    return folder


def prepare_general_random(trainer, encode, extract, decode):
    """Build the R1 bank from all Fit81 groups and cache random-reference predictions."""
    folder = trainer.d / 'reference_bank'
    folder.mkdir(exist_ok=True)
    build_bank(trainer, encode, extract, folder, groups=('high', 'low'))
    return prepare_from_shared(trainer, folder, encode, decode, 'R1')


def prepare_references(trainer, encode, extract, decode):
    checkpoint = trainer.d / f"student_{trainer.t['warmup']:04}.ckpt"
    trainer.teacher_hash = common.sha(checkpoint)
    folder = trainer.d / 'reference_bank'
    folder.mkdir(exist_ok=True)
    bank = build_bank(trainer, encode, extract, folder)
    print('High reference patches:', len(bank), flush=True)
    for entry in bank:
        entry['tokens'] = [tokens.to(trainer.rt.device) for tokens in entry['tokens']]
        entry['query'] = entry['query'].to(trainer.rt.device)
    predictions = trainer.d / 'reference_predictions'
    predictions.mkdir(exist_ok=True)
    for case, meta in zip(trainer.cases, trainer.meta, strict=True):
        if meta['group'] == 'low':
            predict_case(trainer, case, meta, bank, encode, decode, predictions)
            print('R5 cached', meta['index'], flush=True)
