"""Frozen multiview candidate construction for incomplete pseudo labels.

All arrays in this module use the cropped source-probability ROI geometry. The
serialized masks are padded back to the P3a training geometry by the caller.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from cue_sfda.engine.otsu_ema_self_training import otsu_threshold

ND_6 = np.zeros((3, 3, 3), dtype=bool)
ND_6[1, 1, 1] = True
ND_6[0, 1, 1] = ND_6[2, 1, 1] = True
ND_6[1, 0, 1] = ND_6[1, 2, 1] = True
ND_6[1, 1, 0] = ND_6[1, 1, 2] = True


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


def _deterministic_sample(coords: np.ndarray, count: int, shape: tuple[int, ...]) -> np.ndarray:
    coords = np.asarray(coords, dtype=np.int64).reshape(-1, len(shape))
    if count <= 0 or len(coords) == 0:
        return coords[:0]
    order = np.argsort(np.ravel_multi_index(coords.T, shape), kind="stable")
    coords = coords[order]
    if len(coords) <= count:
        return coords
    indices = np.floor(np.linspace(0, len(coords), num=count, endpoint=False)).astype(np.int64)
    return coords[indices]


def _sparse_feature_lookup(
    cache_coords: np.ndarray,
    cache_features: np.ndarray,
    query_coords: np.ndarray,
    shape: tuple[int, int, int],
) -> np.ndarray:
    cache_coords = np.asarray(cache_coords, dtype=np.int64).reshape(-1, 3)
    cache_features = np.asarray(cache_features, dtype=np.float32)
    query_coords = np.asarray(query_coords, dtype=np.int64).reshape(-1, 3)
    if not len(query_coords):
        return np.empty((0, cache_features.shape[-1]), dtype=np.float32)
    cache_keys = np.ravel_multi_index(cache_coords.T, shape)
    order = np.argsort(cache_keys, kind="stable")
    cache_keys, cache_features = cache_keys[order], cache_features[order]
    query_keys = np.ravel_multi_index(query_coords.T, shape)
    positions = np.searchsorted(cache_keys, query_keys)
    valid = positions < len(cache_keys)
    valid[valid] &= cache_keys[positions[valid]] == query_keys[valid]
    if not valid.all():
        raise ValueError(f"Shared D5 feature cache misses {int((~valid).sum())} requested voxels")
    return cache_features[positions]


def _component_neighborhood(region: np.ndarray, radius: int = 5):
    """Return a bounded local Euclidean neighborhood around one component."""
    coords = np.argwhere(region)
    shape = region.shape
    lo = np.maximum(coords.min(axis=0) - int(radius), 0)
    hi = np.minimum(coords.max(axis=0) + int(radius) + 1, shape)
    sl = tuple(slice(int(a), int(b)) for a, b in zip(lo, hi))
    from scipy.ndimage import distance_transform_edt

    local_region = region[sl]
    neighborhood = distance_transform_edt(~local_region) <= float(radius)
    return sl, neighborhood


def refine_spatial_candidates(
    variant: str,
    candidate: np.ndarray,
    m1a_selected: np.ndarray,
    reliable_foreground: np.ndarray,
    reliable_background: np.ndarray,
    feature_coords: np.ndarray,
    feature_values: np.ndarray,
    max_reference_vectors: int = 4096,
    diagnostics: dict | None = None,
) -> np.ndarray:
    """Apply M2 visual NN or M3 constrained RW using sparse sampled D5 vectors."""
    from scipy.ndimage import distance_transform_edt, label

    c = np.asarray(candidate, dtype=bool)
    selected = np.asarray(m1a_selected, dtype=bool) & c
    rf = np.asarray(reliable_foreground, dtype=bool)
    rb = np.asarray(reliable_background, dtype=bool)
    shape = tuple(int(v) for v in c.shape)
    if variant == "M3":
        support = random_walker_candidate_support(
            shape, c, rf, rb, (feature_coords, feature_values)
        )
        return selected & support
    if variant != "M2":
        raise ValueError(f"Expected M2/M3, got {variant}")
    labels, count = label(c)
    result = np.zeros(shape, dtype=bool)
    if diagnostics is not None:
        diagnostics.setdefault("reference_k_by_component", [])
        diagnostics.setdefault("case_level_rf_fallback_components", 0)
        diagnostics.setdefault("no_reference_components", 0)
    for component_id in range(1, count + 1):
        region = labels == component_id
        if not np.any(region & selected):
            continue
        local_slices, neighborhood = _component_neighborhood(region, 5)
        local_rf, local_rb = rf[local_slices], rb[local_slices]
        lo = np.asarray([int(s.start) for s in local_slices])
        fg_coords = np.argwhere(local_rf & neighborhood) + lo
        if not len(fg_coords):
            fg_coords = np.argwhere(rf)  # case-level RF fallback
            if diagnostics is not None and len(fg_coords):
                diagnostics["case_level_rf_fallback_components"] += 1
        bg_coords = np.argwhere(local_rb & neighborhood) + lo
        vector_count = min(len(fg_coords), len(bg_coords), int(max_reference_vectors))
        if diagnostics is not None:
            diagnostics["reference_k_by_component"].append(int(vector_count))
        if vector_count < 1:
            if diagnostics is not None:
                diagnostics["no_reference_components"] += 1
            continue
        fg_coords = _deterministic_sample(fg_coords, vector_count, shape)
        bg_coords = _deterministic_sample(bg_coords, vector_count, shape)
        query_coords = np.argwhere(region & selected)
        fg_vectors = _sparse_feature_lookup(feature_coords, feature_values, fg_coords, shape)
        bg_vectors = _sparse_feature_lookup(feature_coords, feature_values, bg_coords, shape)
        query_vectors = _sparse_feature_lookup(feature_coords, feature_values, query_coords, shape)
        scores = visual_nearest_neighbor_score(query_vectors, fg_vectors, bg_vectors)
        result[tuple(query_coords[scores > 0].T)] = True
    return result


def random_walker_candidate_support(
    shape: tuple[int, int, int],
    candidate: np.ndarray,
    foreground_seed: np.ndarray,
    background_seed: np.ndarray,
    features: tuple[np.ndarray, np.ndarray],
    beta: float = 10.0,
) -> np.ndarray:
    """Sparse 6-neighbour graph propagation, solved independently per ROI.

    Features must be aligned to ``shape``. Only candidate voxels are unknown;
    fixed P3a foreground/background labels remain boundary conditions.
    """
    from scipy import sparse
    from scipy.sparse.csgraph import connected_components
    from scipy.sparse.linalg import cg
    from scipy.ndimage import binary_dilation, label

    c = np.asarray(candidate, dtype=bool)
    fg = np.asarray(foreground_seed, dtype=bool) & ~c
    bg = np.asarray(background_seed, dtype=bool) & ~c
    feature_coords = np.asarray(features[0], dtype=np.int64).reshape(-1, 3)
    feature_values = np.asarray(features[1], dtype=np.float32)
    if feature_values.ndim != 2 or len(feature_coords) != len(feature_values):
        raise ValueError("Sparse D5 coordinates/features must have matching [N,3]/[N,C] shapes")
    feature_keys = np.ravel_multi_index(feature_coords.T, shape)
    order = np.argsort(feature_keys)
    feature_keys, feature_values = feature_keys[order], feature_values[order]

    def lookup(coords):
        keys = np.ravel_multi_index(coords.T, shape)
        positions = np.searchsorted(feature_keys, keys)
        valid = positions < len(feature_keys)
        valid[valid] &= feature_keys[positions[valid]] == keys[valid]
        if not valid.all():
            raise ValueError("Sparse D5 cache is missing graph-node features")
        return feature_values[positions].copy()
    labels, ncomp = label(c)
    support = np.zeros(shape, dtype=bool)
    if not fg.any() or not bg.any() or ncomp == 0:
        return support
    # Direct face-adjacency is used throughout; no roll/wrap edges are possible.
    for comp_id in range(1, ncomp + 1):
        region = labels == comp_id
        coords = np.argwhere(region)
        if not len(coords):
            continue
        lo = np.maximum(coords.min(axis=0) - 1, 0)
        hi = np.minimum(coords.max(axis=0) + 2, shape)
        sl = tuple(slice(int(a), int(b)) for a, b in zip(lo, hi))
        local_c = region[sl]
        shell = binary_dilation(local_c, structure=ND_6)
        local_fg = fg[sl] & shell
        local_bg = bg[sl] & shell
        domain = local_c | local_fg | local_bg
        points = np.argwhere(domain)
        if not len(points) or not local_fg.any() or not local_bg.any():
            continue
        index = np.full(domain.shape, -1, dtype=np.int32)
        index[tuple(points.T)] = np.arange(len(points), dtype=np.int32)
        rows, cols, weights = [], [], []
        for axis in range(3):
            left = [slice(None)] * 3
            right = [slice(None)] * 3
            left[axis], right[axis] = slice(0, -1), slice(1, None)
            left, right = tuple(left), tuple(right)
            valid = domain[left] & domain[right]
            a_local = np.argwhere(valid)
            if not len(a_local):
                continue
            a = a_local.copy()
            b = a_local.copy()
            b[:, axis] += 1
            a_global = a + lo
            b_global = b + lo
            ida, idb = index[tuple(a.T)], index[tuple(b.T)]
            if np.any(ida < 0) or np.any(idb < 0) or np.any(ida >= len(points)) or np.any(idb >= len(points)):
                raise RuntimeError("Random-walker edge references a non-node index")
            fa, fb = lookup(a_global), lookup(b_global)
            fa /= np.maximum(np.linalg.norm(fa, axis=1, keepdims=True), 1e-8)
            fb /= np.maximum(np.linalg.norm(fb, axis=1, keepdims=True), 1e-8)
            sim = np.sum(fa * fb, axis=1)
            w = np.exp(-float(beta) * np.maximum(0.0, 1.0 - sim)).astype(np.float64) + 1e-8
            rows.extend(ida.tolist()); cols.extend(idb.tolist()); weights.extend(w.tolist())
        graph = sparse.coo_matrix((weights, (rows, cols)), shape=(len(points), len(points))).tocsr()
        graph = (graph + graph.T) * 0.5
        degree = np.asarray(graph.sum(axis=1)).ravel()
        laplacian = sparse.diags(degree) - graph
        point_fg = local_fg[tuple(points.T)]
        point_bg = local_bg[tuple(points.T)]
        probability = np.zeros(len(points), dtype=np.float32)
        graph_count, graph_labels = connected_components(graph, directed=False)
        for graph_id in range(graph_count):
            node_ids = np.flatnonzero(graph_labels == graph_id)
            fg_ids = node_ids[point_fg[node_ids]]
            bg_ids = node_ids[point_bg[node_ids]]
            unknown_ids = node_ids[~(point_fg[node_ids] | point_bg[node_ids])]
            # An unknown component is only solvable when it touches both classes.
            if not len(fg_ids) or not len(bg_ids) or not len(unknown_ids):
                continue
            fixed_ids = np.concatenate((fg_ids, bg_ids))
            matrix = laplacian[unknown_ids][:, unknown_ids].tocsr()
            rhs = -(laplacian[unknown_ids][:, fg_ids] @ np.ones(len(fg_ids), dtype=np.float64))
            try:
                solution, info = cg(matrix, rhs, rtol=1e-5, atol=1e-7, maxiter=1000)
            except TypeError:
                solution, info = cg(matrix, rhs, tol=1e-5, maxiter=1000)
            if info == 0 and np.isfinite(solution).all():
                probability[unknown_ids] = np.clip(solution, 0.0, 1.0)
                probability[fg_ids] = 1.0
                probability[bg_ids] = 0.0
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
    feature_dir: str | None = None,
    defer_spatial: bool = False,
) -> list[dict]:
    """Create immutable per-case training masks in the P3a padded geometry."""
    import json
    from pathlib import Path

    source_root, reliability_root = Path(probability_dir), Path(pe_dir)
    target_root = Path(output_dir)
    target_root.mkdir(parents=True, exist_ok=True)
    rows = []
    for case in sorted(cases, key=lambda item: item.name):
        case_id = case.name[:-7] if case.name.lower().endswith(".nii.gz") else Path(case.name).stem
        prob_path = source_root / f"{case_id}.npz"
        with np.load(prob_path, allow_pickle=False) as z:
            original = z["original"].astype(np.float32, copy=False).squeeze()
            metadata = json.loads(str(z["metadata"].item()))
            if variant == "M0":
                images = prompts = None
            else:
                images, prompts = z["image_views"], z["prompt_views"]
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
        if variant == "M0":
            zeros = np.zeros(original.shape, dtype=bool)
            masks = CandidateMasks(
                zeros, zeros, zeros, zeros, zeros, np.zeros(original.shape, dtype=np.float32),
                "baseline_no_candidates",
            )
            prompts = np.zeros((4, *original.shape), dtype=np.float32)
        else:
            masks = build_multiview_candidates(original, images, prompts, reliability, variant)
        base_foreground = original >= 0.5
        reliable_background = reliability & ~base_foreground & ~masks.candidate
        spatial_diagnostics = {}
        if variant in {"M1a", "M1b", "M2", "M3", "M4"}:
            selected = masks.selected.copy()
            if variant in {"M2", "M3"} and not defer_spatial:
                feature_root = Path(feature_dir or Path(output_dir).parent / "features")
                feature_file = feature_root / f"{case_id}.npz"
                if feature_file.is_file():
                    with np.load(feature_file, allow_pickle=False) as fz:
                        feature_coords = fz["coords"].astype(np.int32, copy=False)
                        feature_values = fz["features"].astype(np.float32, copy=False)
                    selected = refine_spatial_candidates(
                        variant, masks.candidate, masks.selected,
                        reliability & base_foreground, reliable_background,
                        feature_coords, feature_values, diagnostics=spatial_diagnostics,
                    )
                else:
                    raise FileNotFoundError(
                        f"Frozen D5 feature cache missing for {case.name}: {feature_file}"
                    )
            weight_roi = reliability if variant == "M4" else (reliability | selected)
        elif variant == "M5":
            selected = np.zeros_like(masks.candidate)
            weight_roi = reliability & ~masks.candidate
        else:  # M0: exact P3a mask, no candidates.
            selected = np.zeros_like(masks.candidate)
            weight_roi = reliability
        padded_shape = tuple(int(v) for v in pe.shape[1:])
        padded_weight = np.zeros((1, *padded_shape), dtype=np.float32)
        padded_reliable = np.zeros((1, *padded_shape), dtype=bool)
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
        padded_reliable[(0, *roi)] = reliability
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
            **{
                f"spatial_{key}": value
                for key, value in spatial_diagnostics.items()
            },
        }
        path = target_root / f"{case_id}.npz"
        temp = path.with_suffix(".npz.tmp")
        with temp.open("wb") as handle:
            np.savez_compressed(
                handle, weight=padded_weight, selected=padded_selected,
                reliable=padded_reliable,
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
    config: dict, cases, gt_path: str, cache_dir: str, output_path: str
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
            selected_by_prompt = z["selected_by_prompt"].astype(bool, copy=False)
            candidate_padded = z["candidate"].astype(bool, copy=False)[0]
            lower_padded = z["lower"].astype(np.float32, copy=False)[0]
            original_padded = z["original_binary"].astype(bool, copy=False)[0]
            meta = json.loads(str(z["metadata"].item()))
        roi = tuple(slice(int(a), int(b)) for a, b in meta["roi_slicer"])
        original = original_padded[roi]
        if meta["variant"] == "M4":
            selections = [
                (index, selected_by_prompt[index][roi])
                for index in range(4)
            ]
        elif meta["variant"] == "M5":
            selections = [(None, candidate_padded[roi] & (lower_padded[roi] > 0))]
        else:
            selections = [(None, selected_padded[roi])]
        image, _ = reader.read_images([str(case.image_path)])
        label, _ = reader.read_seg(str(Path(gt_path) / case.name))
        _, cropped_label, _ = crop_to_nonzero(image.astype(np.float32, copy=False), label)
        truth = np.squeeze(cropped_label) == int(config["evaluation"]["label_value"])
        if truth.shape != original.shape:
            raise ValueError(f"Offline candidate audit geometry mismatch for {case.name}")
        original_fn = truth & ~original
        for prompt_index, selected in selections:
            tp = int((selected & original_fn).sum())
            fp = int((selected & ~truth).sum())
            rows.append({
                "case_id": case.name,
                "student_prompt_index": "" if prompt_index is None else prompt_index,
                "selected_voxels": int(selected.sum()),
                "original_fn_voxels": int(original_fn.sum()),
                "tp_original_fn": tp, "fp": fp,
                "precision": tp / max(tp + fp, 1),
                "fn_coverage": tp / max(int(original_fn.sum()), 1),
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
    runtime, cases, patch_size, tile_step_size, output_dir, recovery_mask_dir,
    source_checkpoint_path=None,
):
    """Cache D5 vectors only at candidate/reference coordinates, once for M2/M3."""
    import fcntl
    import json
    import os
    import resource
    from pathlib import Path
    import torch
    import torch.nn.functional as F
    from scipy.ndimage import binary_dilation, label
    from cue_sfda.data import TargetVolumeStore
    from cue_sfda.modeling.lora import lora_disabled

    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    lock_path = root / ".features.lock"
    store = TargetVolumeStore(tuple(int(x) for x in patch_size))
    was_training = runtime.model.training
    runtime.model.eval()
    rows = []
    with lock_path.open("a+") as lock_handle:
        fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX)
        manifest_path = root / "feature_manifest.json"
        manifest = json.loads(manifest_path.read_text()) if manifest_path.is_file() else {}
        source_checkpoint = (
            str(Path(source_checkpoint_path).expanduser().resolve())
            if source_checkpoint_path else ""
        )
        if manifest.get("source_model_checkpoint", source_checkpoint) != source_checkpoint:
            raise ValueError("Shared D5 cache was produced by a different source checkpoint")
        probe_channels = manifest.get("feature_channels")
        probe_grid = manifest.get("feature_grid_shape")
        for case in sorted(cases, key=lambda item: item.name):
            case_id = case.name[:-7] if case.name.lower().endswith(".nii.gz") else Path(case.name).stem
            destination = root / f"{case_id}.npz"
            cache_path = Path(recovery_mask_dir) / f"{case_id}.npz"
            with np.load(cache_path, allow_pickle=False) as mask_payload:
                info = json.loads(str(mask_payload["metadata"].item()))
            if destination.is_file():
                with np.load(destination, allow_pickle=False) as z:
                    if not {"coords", "features", "metadata"}.issubset(z.files):
                        raise ValueError(f"Invalid sparse D5 cache file: {destination}")
                    cached_meta = json.loads(str(z["metadata"].item()))
                    if cached_meta.get("lora") != "disabled_frozen_source":
                        raise ValueError(f"D5 cache is not frozen-source feature data: {destination}")
                    if cached_meta.get("source_model_checkpoint", "") != source_checkpoint:
                        raise ValueError(f"D5 cache source checkpoint mismatch: {destination}")
                    if cached_meta.get("roi_slicer") != info.get("roi_slicer"):
                        raise ValueError(f"D5 cache ROI geometry mismatch: {destination}")
                    if z["features"].ndim != 2 or z["features"].shape[0] != len(z["coords"]):
                        raise ValueError(f"D5 cache coordinate/feature shape mismatch: {destination}")
                rows.append({"case_id": case.name, "reused": True})
                continue
            with np.load(cache_path, allow_pickle=False) as z:
                candidate = z["candidate"].astype(bool, copy=False)[0]
                reliable = z["reliable"].astype(bool, copy=False)[0]
                original = z["original_binary"].astype(bool, copy=False)[0]
                spatial_regions = (
                    z["spatial_regions"].astype(bool, copy=False)
                    if "spatial_regions" in z.files else None
                )
            roi = tuple(slice(int(a), int(b)) for a, b in info["roi_slicer"])
            c = candidate[roi]
            rel = reliable[roi]
            p0 = original[roi]
            rf, rb = rel & p0, rel & ~p0 & ~c
            coords_needed = [np.argwhere(c)]
            labels, ncomp = label(c)
            for comp_id in range(1, ncomp + 1):
                region = labels == comp_id
                if not region.any():
                    continue
                shell = binary_dilation(region, structure=ND_6)
                # M3 fixed boundary nodes are only immediate six-neighbours.
                coords_needed.extend((np.argwhere(rf & shell), np.argwhere(rb & shell)))
                # M2 uses deterministic equal-size reference banks within a 5-voxel
                # Euclidean neighborhood, with case-level RF fallback.
                local_slices, neighborhood = _component_neighborhood(region, 5)
                local_rf, local_rb = rf[local_slices], rb[local_slices]
                lo = np.asarray([int(s.start) for s in local_slices])
                fg_coords = np.argwhere(local_rf & neighborhood) + lo
                if not len(fg_coords):
                    fg_coords = np.argwhere(rf)
                bg_coords = np.argwhere(local_rb & neighborhood) + lo
                k = min(len(fg_coords), len(bg_coords), 4096)
                if k:
                    coords_needed.extend((
                        _deterministic_sample(fg_coords, k, c.shape),
                        _deterministic_sample(bg_coords, k, c.shape),
                    ))
            # Stage-two visual correction may split U into UF and UB components.
            # Cache their exact 5-voxel references too; the components can be
            # smaller than components of the union U and therefore need distinct
            # local RF/RB neighborhoods. Coordinates remain sparse.
            if spatial_regions is not None:
                regions = spatial_regions[(slice(None), *roi)]
                if regions.ndim != 4:
                    raise ValueError(f"Invalid stage-two spatial regions in {cache_path}")
                for region_layer in regions:
                    region_labels, region_count = label(region_layer)
                    for region_id in range(1, region_count + 1):
                        region = region_labels == region_id
                        if not region.any():
                            continue
                        coords_needed.append(np.argwhere(region))
                        local_slices, neighborhood = _component_neighborhood(region, 5)
                        local_rf, local_rb = rf[local_slices], rb[local_slices]
                        lo = np.asarray([int(s.start) for s in local_slices])
                        fg_coords = np.argwhere(local_rf & neighborhood) + lo
                        if not len(fg_coords):
                            fg_coords = np.argwhere(rf)
                        bg_coords = np.argwhere(local_rb & neighborhood) + lo
                        k = min(len(fg_coords), len(bg_coords), 4096)
                        if k:
                            coords_needed.extend((
                                _deterministic_sample(fg_coords, k, c.shape),
                                _deterministic_sample(bg_coords, k, c.shape),
                            ))
            unique_coords = np.unique(
                np.concatenate([x for x in coords_needed if len(x)], axis=0), axis=0
            ) if any(len(x) for x in coords_needed) else np.empty((0, 3), dtype=np.int64)
            coords_padded = unique_coords + np.asarray([int(s.start) for s in roi], dtype=np.int64)
            features_out = None
            written = np.zeros(len(unique_coords), dtype=bool)
            if runtime.device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(runtime.device)
            volume, slicers = store.sliding_window(case, float(tile_step_size))
            was_case_cached = False
            with torch.no_grad(), lora_disabled(runtime.model):
                for slicer in slicers:
                    if len(unique_coords):
                        starts = np.asarray([int(s.start) for s in slicer])
                        stops = np.asarray([int(s.stop) for s in slicer])
                        inside = np.all((coords_padded >= starts) & (coords_padded < stops), axis=1) & ~written
                        ids = np.flatnonzero(inside)
                    else:
                        ids = np.empty((0,), dtype=np.int64)
                    image = store.extract_patch(volume, slicer).unsqueeze(0).to(runtime.device)
                    with torch.autocast(
                        device_type="cuda", dtype=torch.float16,
                        enabled=runtime.device.type == "cuda",
                    ):
                        _, d5 = runtime.model(image, runtime.embedding, return_features=True)
                    if d5.ndim != 5 or not torch.isfinite(d5).all():
                        raise ValueError(f"Invalid frozen-source D5 output for {case.name}: {tuple(d5.shape)}")
                    grid_shape = tuple(int(v) for v in d5.shape[2:])
                    channels = int(d5.shape[1])
                    if probe_channels is None:
                        probe_channels, probe_grid = channels, list(grid_shape)
                    elif channels != int(probe_channels):
                        raise ValueError("D5 channel count changed between patches/cases")
                    elif list(grid_shape) != list(probe_grid):
                        raise ValueError("D5 spatial grid changed between patches/cases")
                    if features_out is None:
                        features_out = np.zeros((len(unique_coords), channels), dtype=np.float16)
                    patch_size_actual = tuple(int(s.stop - s.start) for s in slicer)
                    for chunk_start in range(0, len(ids), 8192):
                        chunk_ids = ids[chunk_start:chunk_start + 8192]
                        local = coords_padded[chunk_ids] - np.asarray([int(s.start) for s in slicer])
                        norms = np.stack((
                            2.0 * (local[:, 2] + 0.5) / patch_size_actual[2] - 1.0,
                            2.0 * (local[:, 1] + 0.5) / patch_size_actual[1] - 1.0,
                            2.0 * (local[:, 0] + 0.5) / patch_size_actual[0] - 1.0,
                        ), axis=1).astype(np.float32)
                        grid = torch.from_numpy(norms).to(runtime.device).view(1, 1, 1, -1, 3)
                        sampled = F.grid_sample(
                            d5.float(), grid, mode="bilinear",
                            padding_mode="border", align_corners=False,
                        )[0, :, 0, 0].T
                        features_out[chunk_ids] = sampled.cpu().numpy().astype(np.float16)
                        written[chunk_ids] = True
                    del image, d5
            if not written.all():
                raise RuntimeError(f"D5 features missing for {int((~written).sum())} requested voxels in {case.name}")
            if features_out is None:
                features_out = np.empty((0, int(probe_channels or 0)), dtype=np.float16)
            metadata = {
                "feature": "d5_pre_head",
                "text_conditioned": True,
                "lora": "disabled_frozen_source",
                "source_model_checkpoint": source_checkpoint,
                "feature_channels": int(probe_channels or features_out.shape[1]),
                "feature_grid_shape": probe_grid,
                "sampled_feature_vectors": int(len(unique_coords)),
                "coordinate_mapping": "ROI voxel center -> padded tile coordinate -> normalized grid_sample align_corners=False",
                "gpu_peak_allocated_bytes": int(torch.cuda.max_memory_allocated(runtime.device)) if runtime.device.type == "cuda" else 0,
                "gpu_peak_reserved_bytes": int(torch.cuda.max_memory_reserved(runtime.device)) if runtime.device.type == "cuda" else 0,
                "cpu_maxrss_bytes": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1024 if os.name == "posix" else 1)),
                "roi_slicer": info["roi_slicer"],
            }
            temp = destination.with_suffix(".npz.tmp")
            with temp.open("wb") as handle:
                np.savez_compressed(
                    handle, coords=unique_coords.astype(np.int32),
                    features=features_out,
                    metadata=np.asarray(json.dumps(metadata, sort_keys=True)),
                )
            temp.replace(destination)
            rows.append({"case_id": case.name, **metadata, "reused": False})
        manifest.update({
            "feature": "d5_pre_head", "lora": "disabled_frozen_source",
            "source_model_checkpoint": source_checkpoint,
            "feature_channels": probe_channels, "feature_grid_shape": probe_grid,
            "coordinate_mapping": "ROI voxel center -> padded tile coordinate -> normalized grid_sample align_corners=False",
            "cases": rows,
        })
        temp_manifest = manifest_path.with_suffix(".json.tmp")
        temp_manifest.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
        temp_manifest.replace(manifest_path)
        fcntl.flock(lock_handle.fileno(), fcntl.LOCK_UN)
    runtime.model.train(was_training)
    return rows
