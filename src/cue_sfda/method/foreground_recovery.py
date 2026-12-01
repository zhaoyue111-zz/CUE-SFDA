"""Frozen multiview candidate construction for incomplete pseudo labels.

All arrays in this module use the cropped source-probability ROI geometry. The
serialized masks are padded back to the P3a training geometry by the caller.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from cue_sfda.engine.otsu_ema_self_training import otsu_threshold


@dataclass
class CandidateMasks:
    candidate: np.ndarray
    image_only: np.ndarray
    prompt_only: np.ndarray
    both: np.ndarray
    selected: np.ndarray
    soft_lower_bound: np.ndarray
    threshold_status: str


def _high_otsu(values: np.ndarray) -> tuple[np.ndarray, str]:
    values = np.asarray(values, dtype=np.float32)
    valid = np.isfinite(values)
    if not valid.any() or float(values[valid].max()) <= 0:
        return np.zeros(values.shape, dtype=bool), "no_positive_evidence"
    threshold, status = otsu_threshold(values[valid])
    if threshold is None or status != "otsu":
        return np.zeros(values.shape, dtype=bool), status
    selected = valid & (values >= threshold) & (values > 0)
    if not selected.any():
        return np.zeros(values.shape, dtype=bool), "empty_high_set"
    return selected, status


def build_multiview_candidates(
    original: np.ndarray,
    image_views: np.ndarray,
    prompt_views: np.ndarray,
    reliable: np.ndarray,
    variant: str,
) -> CandidateMasks:
    """Build M1/M4/M5 masks from one frozen case cache."""
    p0 = np.asarray(original, dtype=np.float32).squeeze()
    images = np.asarray(image_views, dtype=np.float32)
    prompts = np.asarray(prompt_views, dtype=np.float32)
    rel = np.asarray(reliable, dtype=bool).squeeze()
    if images.ndim != 4 or prompts.ndim != 4:
        raise ValueError("Expected image_views [V,D,H,W] and prompt_views [P,D,H,W]")
    if p0.shape != rel.shape or images.shape[1:] != p0.shape or prompts.shape[1:] != p0.shape:
        raise ValueError("Original, views, and P3a reliability mask must share ROI geometry")
    if images.shape[0] != 10 or prompts.shape[0] != 4:
        raise ValueError("Recovery requires the fixed 10 Image and 4 Prompt views")
    image_union = np.any(images >= 0.5, axis=0)
    prompt_union = np.any(prompts >= 0.5, axis=0)
    original_foreground = p0 >= 0.5
    candidate = (image_union | prompt_union) & ~original_foreground
    image_only = image_union & ~prompt_union & candidate
    prompt_only = prompt_union & ~image_union & candidate
    both = image_union & prompt_union & candidate
    image_evidence = np.maximum(2.0 * images - 1.0, 0.0).mean(axis=0)
    prompt_evidence = np.maximum(2.0 * prompts - 1.0, 0.0).mean(axis=0)
    balanced_score = 0.5 * image_evidence + 0.5 * prompt_evidence
    selected = np.zeros(candidate.shape, dtype=bool)
    statuses: list[str] = []
    if variant in {"M1a", "M2", "M3"}:
        subset, status = _high_otsu(balanced_score[candidate])
        statuses.append(status)
        if subset.shape == (int(candidate.sum()),):
            selected[candidate] = subset
    elif variant == "M1b":
        for region in (image_only, prompt_only, both):
            subset, status = _high_otsu(balanced_score[region])
            statuses.append(status)
            if subset.shape == (int(region.sum()),):
                selected[region] = subset
    elif variant == "M4":
        # Prompt 0 is the canonical liver-cancer prompt. A voxel needs positive
        # evidence from at least two *other* prompts before casewise Otsu.
        prompt_support = prompts >= 0.5
        consensus = prompt_support.sum(axis=0) >= 2
        other_score = np.maximum(2.0 * prompts[1:] - 1.0, 0.0).mean(axis=0)
        pool = candidate & consensus
        subset, status = _high_otsu(other_score[pool])
        statuses.append(status)
        if subset.shape == (int(pool.sum()),):
            selected[pool] = subset
    elif variant == "M5":
        pass
    elif variant != "M0":
        raise ValueError(f"Unknown foreground recovery variant: {variant}")
    p_balanced = 0.5 * images.mean(axis=0) + 0.5 * prompts.mean(axis=0)
    lower = np.maximum(0.0, 2.0 * p_balanced - 1.0).astype(np.float32)
    status = ";".join(statuses) if statuses else "baseline"
    return CandidateMasks(candidate, image_only, prompt_only, both, selected, lower, status)


def visual_nearest_neighbor_score(
    candidate_features: np.ndarray,
    foreground_features: np.ndarray,
    background_features: np.ndarray,
    chunk_size: int = 4096,
) -> np.ndarray:
    """Chunked max cosine foreground-minus-background similarity."""
    cand = _normalise(candidate_features)
    fg = _normalise(foreground_features)
    bg = _normalise(background_features)
    if not len(fg) or not len(bg):
        return np.empty((0,), dtype=np.float32)
    scores = np.empty((len(cand),), dtype=np.float32)
    fg_t, bg_t = fg.T.copy(), bg.T.copy()
    for start in range(0, len(cand), int(chunk_size)):
        block = cand[start:start + int(chunk_size)]
        sfg = (block @ fg_t).max(axis=1)
        sbg = (block @ bg_t).max(axis=1)
        scores[start:start + len(block)] = sfg - sbg
    return scores


def _normalise(features: np.ndarray) -> np.ndarray:
    values = np.asarray(features, dtype=np.float32).reshape(-1, np.asarray(features).shape[-1])
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    return values / np.maximum(norms, 1e-8)


def random_walker_candidate_support(
    shape: tuple[int, int, int],
    candidate: np.ndarray,
    foreground_seed: np.ndarray,
    background_seed: np.ndarray,
    features: np.ndarray,
    beta: float = 10.0,
) -> np.ndarray:
    """Sparse 6-neighbour graph propagation, solved independently per ROI.

    Features must be aligned to ``shape``. Only candidate voxels are unknown;
    fixed P3a foreground/background labels remain boundary conditions.
    """
    from scipy import sparse
    from scipy.sparse.linalg import cg
    from scipy.ndimage import label

    c = np.asarray(candidate, dtype=bool)
    fg = np.asarray(foreground_seed, dtype=bool) & ~c
    bg = np.asarray(background_seed, dtype=bool) & ~c
    feat = np.asarray(features, dtype=np.float32)
    if feat.ndim != 4 or tuple(feat.shape[:3]) != tuple(shape):
        raise ValueError("Random-walker features must be [D,H,W,C] and spatially aligned")
    labels, ncomp = label(c)
    support = np.zeros(shape, dtype=bool)
    if not fg.any() or not bg.any() or ncomp == 0:
        return support
    feat /= np.maximum(np.linalg.norm(feat, axis=-1, keepdims=True), 1e-8)
    offsets = ((1,0,0),(-1,0,0),(0,1,0),(0,-1,0),(0,0,1),(0,0,-1))
    for comp_id in range(1, ncomp + 1):
        region = labels == comp_id
        # Include one-voxel boundary shell so seeds become graph boundary nodes.
        coords = np.argwhere(region)
        if not len(coords):
            continue
        lo = np.maximum(coords.min(axis=0) - 1, 0)
        hi = np.minimum(coords.max(axis=0) + 2, shape)
        sl = tuple(slice(int(a), int(b)) for a, b in zip(lo, hi))
        local_c, local_fg, local_bg = c[sl], fg[sl], bg[sl]
        local_features = feat[sl]
        domain = local_c | local_fg | local_bg
        points = np.argwhere(domain)
        if not len(points) or not local_fg.any() or not local_bg.any():
            continue
        index = np.full(domain.shape, -1, dtype=np.int32)
        index[tuple(points.T)] = np.arange(len(points), dtype=np.int32)
        rows, cols, weights = [], [], []
        for off in offsets:
            shifted = np.roll(domain, off, axis=(0,1,2))
            valid = domain & shifted
            # Exclude wrap-around edges at local box boundaries.
            for axis, delta in enumerate(off):
                if delta == 1:
                    edge = [slice(None)] * 3; edge[axis] = -1; valid[tuple(edge)] = False
                elif delta == -1:
                    edge = [slice(None)] * 3; edge[axis] = 0; valid[tuple(edge)] = False
            a = np.argwhere(valid)
            if not len(a):
                continue
            b = a + np.asarray(off)
            fa = local_features[tuple(a.T)]
            fb = local_features[tuple(b.T)]
            sim = np.sum(fa * fb, axis=1)
            w = np.exp(-float(beta) * np.maximum(0.0, 1.0 - sim)).astype(np.float64) + 1e-8
            rows.extend(index[tuple(a.T)].tolist()); cols.extend(index[tuple(b.T)].tolist()); weights.extend(w.tolist())
        graph = sparse.coo_matrix((weights, (rows, cols)), shape=(len(points), len(points))).tocsr()
        graph = (graph + graph.T) * 0.5
        degree = np.asarray(graph.sum(axis=1)).ravel()
        laplacian = sparse.diags(degree) - graph
        point_fg = local_fg[tuple(points.T)]
        point_bg = local_bg[tuple(points.T)]
        fixed = point_fg | point_bg
        unknown = ~fixed
        if not point_fg.any() or not point_bg.any() or not unknown.any():
            continue
        fixed_ids = np.flatnonzero(fixed); unknown_ids = np.flatnonzero(unknown)
        rhs = -(laplacian[unknown_ids][:, fixed_ids] @ point_fg[fixed_ids].astype(float))
        matrix = laplacian[unknown_ids][:, unknown_ids].tocsr()
        try:
            solution, info = cg(matrix, rhs, rtol=1e-5, atol=1e-7, maxiter=1000)
        except TypeError:
            solution, info = cg(matrix, rhs, tol=1e-5, maxiter=1000)
        if info != 0 or not np.isfinite(solution).all():
            continue
        probability = np.zeros(len(points), dtype=np.float32)
        probability[point_fg] = 1.0
        probability[unknown_ids] = np.clip(solution, 0.0, 1.0)
        recovered = (probability > 0.5) & local_c[tuple(points.T)]
        local_support = np.zeros(domain.shape, dtype=bool)
        local_support[tuple(points[recovered].T)] = True
        view = support[sl]
        view |= local_support
    return support


def build_padded_recovery_cache(
    probability_dir: str,
    pe_dir: str,
    cases,
    output_dir: str,
    variant: str,
) -> list[dict]:
    """Create immutable per-case training masks in the P3a padded geometry."""
    import json
    from pathlib import Path
    from scipy.ndimage import binary_dilation

    source_root, reliability_root = Path(probability_dir), Path(pe_dir)
    target_root = Path(output_dir)
    target_root.mkdir(parents=True, exist_ok=True)
    rows = []
    for case in sorted(cases, key=lambda item: item.name):
        case_id = case.name[:-7] if case.name.lower().endswith(".nii.gz") else Path(case.name).stem
        prob_path = source_root / f"{case_id}.npz"
        with np.load(prob_path, allow_pickle=False) as z:
            original = z["original"].astype(np.float32, copy=False).squeeze()
            images, prompts = z["image_views"], z["prompt_views"]
            metadata = json.loads(str(z["metadata"].item()))
        pe_path = reliability_root / f"{case_id}.npz"
        with np.load(pe_path, allow_pickle=False) as z:
            pe_key = "mask" if "mask" in z.files else "weight"
            pe = z[pe_key].astype(np.float32, copy=False)
            pe_metadata = json.loads(str(z["metadata"].item()))
        if pe_metadata.get("roi_slicer") != metadata.get("roi_slicer"):
            raise ValueError(f"P3a PE/probability geometry mismatch for {case.name}")
        bounds = metadata["roi_slicer"]
        roi = tuple(slice(int(pair[0]), int(pair[1])) for pair in bounds)
        reliability = pe[(0, *roi)] > 0
        masks = build_multiview_candidates(original, images, prompts, reliability, variant)
        base_foreground = original >= 0.5
        neighbor_structure = np.zeros((3, 3, 3), dtype=bool)
        neighbor_structure[1, 1, 1] = True
        neighbor_structure[0, 1, 1] = neighbor_structure[2, 1, 1] = True
        neighbor_structure[1, 0, 1] = neighbor_structure[1, 2, 1] = True
        neighbor_structure[1, 1, 0] = neighbor_structure[1, 1, 2] = True
        nearby = binary_dilation(masks.candidate, structure=neighbor_structure)
        reliable_background = reliability & ~base_foreground & ~masks.candidate & nearby
        if variant in {"M1a", "M1b", "M2", "M3", "M4"}:
            selected = masks.selected.copy()
            # M2/M3 are tightened by optional precomputed spatial cache files.
            if variant in {"M2", "M3"}:
                feature_root = Path(output_dir).parent / "features"
                feature_file = feature_root / f"{case_id}.npz"
                if feature_file.is_file():
                    with np.load(feature_file, allow_pickle=False) as fz:
                        feature = fz["features"].astype(np.float32, copy=False)
                    if feature.shape[:3] != original.shape:
                        raise ValueError(f"Feature/probability geometry mismatch for {case.name}")
                    if variant == "M2":
                        coords = np.argwhere(masks.selected)
                        fg_coords = np.argwhere(reliability & base_foreground)
                        bg_coords = np.argwhere(reliable_background)
                        if len(fg_coords) and len(bg_coords) and len(coords):
                            # Fixed deterministic stride caps the case-level feature banks.
                            fg_coords = fg_coords[::max(1, len(fg_coords)//4096)][:4096]
                            bg_coords = bg_coords[::max(1, len(bg_coords)//4096)][:4096]
                            cf = feature[tuple(coords.T)]
                            scores = visual_nearest_neighbor_score(
                                cf, feature[tuple(fg_coords.T)], feature[tuple(bg_coords.T)]
                            )
                            selected[:] = False
                            selected[tuple(coords[scores > 0].T)] = True
                        else:
                            selected[:] = False
                    else:
                        selected = selected & random_walker_candidate_support(
                            original.shape, masks.candidate,
                            reliability & base_foreground,
                            reliable_background,
                            feature,
                        )
                else:
                    raise FileNotFoundError(
                        f"Frozen D5 feature cache missing for {case.name}: {feature_file}"
                    )
            weight_roi = reliability | selected
        elif variant == "M5":
            selected = np.zeros_like(masks.candidate)
            weight_roi = reliability & ~masks.candidate
        else:  # M0: exact P3a mask, no candidates.
            selected = np.zeros_like(masks.candidate)
            weight_roi = reliability
        padded_shape = tuple(int(v) for v in pe.shape[1:])
        padded_weight = np.zeros((1, *padded_shape), dtype=np.float32)
        padded_selected = np.zeros((1, *padded_shape), dtype=bool)
        padded_candidate = np.zeros((1, *padded_shape), dtype=bool)
        padded_lower = np.zeros((1, *padded_shape), dtype=np.float32)
        padded_prompt_binary = np.zeros((4, *padded_shape), dtype=bool)
        padded_original_binary = np.zeros((1, *padded_shape), dtype=bool)
        padded_by_prompt = np.zeros((4, *padded_shape), dtype=bool)
        padded_image_only = np.zeros((1, *padded_shape), dtype=bool)
        padded_prompt_only = np.zeros((1, *padded_shape), dtype=bool)
        padded_both = np.zeros((1, *padded_shape), dtype=bool)
        padded_weight[(0, *roi)] = weight_roi.astype(np.float32)
        padded_selected[(0, *roi)] = selected
        padded_candidate[(0, *roi)] = masks.candidate
        padded_lower[(0, *roi)] = masks.soft_lower_bound
        padded_prompt_binary[(slice(None), *roi)] = prompts >= 0.5
        padded_original_binary[(0, *roi)] = base_foreground
        padded_image_only[(0, *roi)] = masks.image_only
        padded_prompt_only[(0, *roi)] = masks.prompt_only
        padded_both[(0, *roi)] = masks.both
        if variant == "M4":
            for prompt_index in range(4):
                other = np.delete(prompts, prompt_index, axis=0)
                prompt_support = (other >= 0.5).sum(axis=0) >= 2
                pool = masks.candidate & prompt_support
                score = np.maximum(2.0 * other - 1.0, 0.0).mean(axis=0)
                chosen, _ = _high_otsu(score[pool])
                if chosen.shape == (int(pool.sum()),):
                    by_prompt = np.zeros_like(pool)
                    by_prompt[pool] = chosen
                    padded_by_prompt[(prompt_index, *roi)] = by_prompt
        info = {
            "case_id": case.name, "variant": variant,
            "candidate_voxels": int(masks.candidate.sum()),
            "image_only_voxels": int(masks.image_only.sum()),
            "prompt_only_voxels": int(masks.prompt_only.sum()),
            "both_voxels": int(masks.both.sum()),
            "selected_voxels": int(selected.sum()),
            "threshold_status": masks.threshold_status,
        }
        path = target_root / f"{case_id}.npz"
        temp = path.with_suffix(".npz.tmp")
        with temp.open("wb") as handle:
            np.savez_compressed(
                handle, weight=padded_weight, selected=padded_selected,
                candidate=padded_candidate, lower=padded_lower,
                prompt_binary=padded_prompt_binary,
                original_binary=padded_original_binary,
                selected_by_prompt=padded_by_prompt,
                image_only=padded_image_only,
                prompt_only=padded_prompt_only,
                both=padded_both,
                metadata=np.asarray(json.dumps({**metadata, **info}, sort_keys=True)),
            )
        temp.replace(path)
        rows.append(info)
    return rows


def audit_selected_candidates_with_gt(
    config: dict, cases, gt_path: str, cache_dir: str, probability_dir: str, output_path: str
) -> list[dict]:
    """Post-hoc candidate TP/FP/precision/FN coverage; never read by training."""
    import csv
    import json
    from pathlib import Path
    from nnunetv2.imageio.nibabel_reader_writer import NibabelIOWithReorient
    from nnunetv2.preprocessing.cropping.cropping import crop_to_nonzero

    reader = NibabelIOWithReorient()
    rows = []
    for case in sorted(cases, key=lambda item: item.name):
        case_id = case.name[:-7] if case.name.lower().endswith(".nii.gz") else Path(case.name).stem
        with np.load(Path(cache_dir) / f"{case_id}.npz", allow_pickle=False) as z:
            selected_padded = z["selected"].astype(bool, copy=False)[0]
            meta = json.loads(str(z["metadata"].item()))
        roi = tuple(slice(int(a), int(b)) for a, b in meta["roi_slicer"])
        selected = selected_padded[roi]
        image, _ = reader.read_images([str(case.image_path)])
        label, _ = reader.read_seg(str(Path(gt_path) / case.name))
        _, cropped_label, _ = crop_to_nonzero(image.astype(np.float32, copy=False), label)
        truth = np.squeeze(cropped_label) == int(config["evaluation"]["label_value"])
        if truth.shape != selected.shape:
            raise ValueError(f"Offline candidate audit geometry mismatch for {case.name}")
        tp = int((selected & truth).sum()); fp = int((selected & ~truth).sum())
        fn = int((~selected & truth).sum())
        rows.append({
            "case_id": case.name, "selected_voxels": int(selected.sum()),
            "tp": tp, "fp": fp, "precision": tp / max(tp + fp, 1),
            "fn_coverage": tp / max(tp + fn, 1),
            "gt_role": "offline_evaluation_only",
        })
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    return rows


@torch.inference_mode()
def extract_voxtell_spatial_features(
    runtime, cases, patch_size, tile_step_size, output_dir, probability_dir
):
    """Cache text-conditioned D5 decoder features aligned to source ROI voxels.

    DynamicVoxTell exposes ``d5_pre_head`` from the final spatial decoder stage.
    It is produced after the text-conditioned decoder and has a spatial grid;
    trilinear interpolation to the input patch and overlap averaging maps it
    back to the exact padded image coordinates used by TargetVolumeStore.
    """
    import json
    from pathlib import Path
    import torch
    import torch.nn.functional as F
    from cue_sfda.data import TargetVolumeStore

    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    store = TargetVolumeStore(tuple(int(x) for x in patch_size))
    was_training = runtime.model.training
    runtime.model.eval()
    rows = []
    for case in sorted(cases, key=lambda item: item.name):
        case_id = case.name[:-7] if case.name.lower().endswith(".nii.gz") else Path(case.name).stem
        destination = root / f"{case_id}.npz"
        if destination.is_file():
            rows.append({"case_id": case.name, "reused": True})
            continue
        volume, slicers = store.sliding_window(case, float(tile_step_size))
        probability_path = Path(probability_dir) / f"{case_id}.npz"
        with np.load(probability_path, allow_pickle=False) as z:
            metadata = json.loads(str(z["metadata"].item()))
        roi = tuple(slice(int(a), int(b)) for a, b in metadata["roi_slicer"])
        roi_shape = tuple(int(s.stop - s.start) for s in roi)
        feature_sum = None
        feature_count = np.zeros(roi_shape, dtype=np.float32)
        for slicer in slicers:
            image = store.extract_patch(volume, slicer).unsqueeze(0).to(runtime.device)
            with torch.autocast(
                device_type="cuda", dtype=torch.float16,
                enabled=runtime.device.type == "cuda",
            ):
                _, feature = runtime.model(image, runtime.embedding, return_features=True)
            feature = F.interpolate(
                feature.float(), size=tuple(int(x.stop-x.start) for x in slicer),
                mode="trilinear", align_corners=False,
            )[0].cpu().numpy()
            if feature_sum is None:
                feature_sum = np.zeros((feature.shape[0], *roi_shape), dtype=np.float32)
            intersection = tuple(
                slice(max(int(p.start), int(r.start)), min(int(p.stop), int(r.stop)))
                for p, r in zip(slicer, roi)
            )
            if all(s.stop > s.start for s in intersection):
                patch_slice = tuple(
                    slice(int(i.start - p.start), int(i.stop - p.start))
                    for i, p in zip(intersection, slicer)
                )
                roi_slice = tuple(
                    slice(int(i.start - r.start), int(i.stop - r.start))
                    for i, r in zip(intersection, roi)
                )
                feature_sum[(slice(None), *roi_slice)] += feature[(slice(None), *patch_slice)]
                feature_count[roi_slice] += 1.0
            del image, feature
        if feature_sum is None or np.any(feature_count == 0):
            raise RuntimeError(f"Incomplete D5 feature tiling for {case.name}")
        feature_sum /= np.maximum(feature_count[None], 1.0)
        # Match the cropped probability ROI and keep feature-last layout.
        feature_roi = np.moveaxis(feature_sum, 0, -1)
        temp = destination.with_suffix(".npz.tmp")
        with temp.open("wb") as handle:
            np.savez_compressed(
                handle, features=feature_roi.astype(np.float16),
                metadata=np.asarray(json.dumps({
                    "feature": "d5_pre_head", "text_conditioned": True,
                    "spatial_alignment": "trilinear_to_input_then_overlap_average",
                    "source_roi_slicer": metadata["roi_slicer"],
                })),
            )
        temp.replace(destination)
        rows.append({"case_id": case.name, "reused": False})
    runtime.model.train(was_training)
    return rows
