#!/usr/bin/env python3
"""Build the fixed Train101-only empty-prediction lesion-pair supplement.

This is an offline asset step. It uses only the frozen raw model, raw views,
raw supervision and the immutable DWI_P pair cache; it never opens labels or
Validation44. The resulting manifest is shared read-only by Insert and Swap.
"""
from __future__ import annotations

import argparse
import csv
import fcntl
import hashlib
import itertools
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
import yaml
from nnunetv2.inference.sliding_window_prediction import compute_gaussian
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts/voxtell_dual"))

from assets import (  # noqa: E402
    _paired_placebo_domain, _runtime, atomic_json, atomic_npz, case_cache_id,
    keyed_seed, sha256,
)
from cue_sfda.dataset_io import TargetVolumeStore, load_split  # noqa: E402
from cue_sfda.engine.empty_insert_training import (  # noqa: E402
    EMPTY_INSERT_CACHE_SCHEMA, translated_pair_images,
)
from cue_sfda.engine.paired_training import (  # noqa: E402
    PAIR_CACHE_SCHEMA, PairedTrainingCache, local_background_replacement, supported_core,
)
from cue_sfda.modeling.lora import lora_disabled  # noqa: E402


def _window_tuple(slicer) -> tuple[tuple[int, int], ...]:
    return tuple((int(axis.start), int(axis.stop)) for axis in slicer)


def _crop_bbox(residual: np.ndarray, footprint: np.ndarray, core: np.ndarray
               ) -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple[int, int, int]]:
    support = np.asarray(footprint, dtype=bool) | np.asarray(core, dtype=bool)
    coords = np.argwhere(support)
    if coords.size == 0:
        raise ValueError("Donor residual and core have no support")
    start = coords.min(axis=0)
    stop = coords.max(axis=0) + 1
    slices = tuple(slice(int(a), int(b)) for a, b in zip(start, stop, strict=True))
    return (np.asarray(residual, dtype=np.float32)[slices].copy(),
            np.asarray(footprint, dtype=bool)[slices].copy(),
            np.asarray(core, dtype=bool)[slices].copy(), tuple(int(value) for value in start))


def _resample_donor(residual: np.ndarray, footprint: np.ndarray, core: np.ndarray,
                    source_spacing: tuple[float, float, float],
                    target_spacing: tuple[float, float, float]
                    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    source_spacing = tuple(float(value) for value in source_spacing)
    target_spacing = tuple(float(value) for value in target_spacing)
    if (len(source_spacing) != 3 or len(target_spacing) != 3 or
            any(not np.isfinite(value) or value <= 0 for value in (*source_spacing, *target_spacing))):
        raise ValueError("Donor or recipient has invalid physical spacing")
    factors = tuple(source / target for source, target in zip(source_spacing, target_spacing, strict=True))
    result = ndimage.zoom(np.asarray(residual, dtype=np.float32), factors, order=1,
                          mode="nearest", prefilter=True, grid_mode=False).astype(np.float32, copy=False)
    resized_footprint = ndimage.zoom(np.asarray(footprint, dtype=np.uint8), factors, order=0,
                                     mode="nearest", prefilter=False, grid_mode=False).astype(bool)
    resized_core = ndimage.zoom(np.asarray(core, dtype=np.uint8), factors, order=0,
                                mode="nearest", prefilter=False, grid_mode=False).astype(bool)
    # scipy rounds all three consistently, but guard version-specific behavior.
    if result.shape != resized_footprint.shape or result.shape != resized_core.shape:
        shape = tuple(min(result.shape[axis], resized_footprint.shape[axis], resized_core.shape[axis])
                      for axis in range(3))
        slices = tuple(slice(0, value) for value in shape)
        result, resized_footprint, resized_core = result[slices], resized_footprint[slices], resized_core[slices]
    if not np.any(resized_footprint) or not np.any(resized_core):
        raise ValueError("Physical resampling erased donor residual or core")
    resized_footprint |= resized_core
    result = np.where(resized_footprint, result, 0.0).astype(np.float32, copy=False)
    return result, resized_footprint, resized_core


def _placebo_payload(source_donor: dict, rng: np.random.Generator,
                     target_spacing: tuple[float, float, float], *, radius_mm: float,
                     feather_width_mm: float, minimum_ring: int,
                     expected_shape: tuple[int, int, int]) -> tuple[dict | None, str | None]:
    """Build an equivalent stable-background edit aligned to the complete domain.

    The complete raw foreground component determines the edited support. Its
    reliable core is translated by the same bounding-box offset for scoring.
    This avoids using the smaller core bbox as the edit bbox.
    """
    stable = np.asarray(source_donor["donor_stable"], dtype=bool)
    domain = np.asarray(source_donor["full_domain"], dtype=bool)
    core = np.asarray(source_donor["full_core"], dtype=bool)
    valid = np.asarray(source_donor["donor_valid"], dtype=bool)
    all_domains = np.asarray(source_donor["donor_all_domains"], dtype=bool)
    spacing = tuple(float(value) for value in source_donor["spacing"])
    # Keep the complete feather band inside valid, non-predicted tissue. This
    # prevents the background edit from being clipped differently than the
    # donor edit at padding or a neighbouring predicted component.
    safe_margin = (ndimage.distance_transform_edt(valid, sampling=spacing) > feather_width_mm) & (
        ndimage.distance_transform_edt(~all_domains, sampling=spacing) > feather_width_mm)
    placebo_domain = _paired_placebo_domain(stable & safe_margin, domain, rng)
    if placebo_domain is None:
        return None, "no_stable_placebo_domain"
    try:
        placebo_core = _translated_core_for_domain(core, domain, placebo_domain)
    except ValueError:
        return None, "placebo_core_alignment_failed"
    edit = local_background_replacement(
        source_donor["donor_window"], placebo_domain, stable,
        all_domains, valid, spacing, background_radius_mm=radius_mm,
        feather_width_mm=feather_width_mm, minimum_background_voxels=minimum_ring,
    )
    if edit is None:
        return None, "placebo_background_edit_unavailable"
    placebo_x0, _feather, _metadata = edit
    residual = np.asarray(source_donor["donor_window"], dtype=np.float32) - placebo_x0
    full_footprint = residual != 0.0
    placebo_std = _ring_std(source_donor["donor_window"], full_footprint, stable,
                            spacing, radius_mm, minimum_ring)
    if placebo_std is None:
        return None, "placebo_background_std_degenerate"
    try:
        residual, footprint, placebo_core, _origin = _crop_bbox(residual, full_footprint, placebo_core)
        if residual.shape != np.asarray(source_donor["residual"]).shape:
            return None, "placebo_edit_bbox_differs_from_full_donor_edit"
        residual, footprint, placebo_core = _resample_donor(
            residual, footprint, placebo_core, spacing, target_spacing,
        )
    except (ValueError, FloatingPointError):
        return None, "placebo_resample_or_crop_failed"
    if residual.shape != tuple(expected_shape):
        return None, "placebo_resampled_bbox_differs_from_donor"
    return {"residual": residual, "footprint": footprint, "core": placebo_core,
            "domain": placebo_domain, "background_std": float(placebo_std)}, None


def _ring_std(image: np.ndarray, footprint: np.ndarray, allowed: np.ndarray,
              spacing: tuple[float, float, float], radius_mm: float,
              minimum_voxels: int) -> float | None:
    distance = ndimage.distance_transform_edt(~np.asarray(footprint, dtype=bool), sampling=spacing)
    ring = (np.asarray(allowed, dtype=bool) & ~footprint & (distance > 0) &
            (distance <= float(radius_mm)))
    values = np.asarray(image, dtype=np.float32)[ring]
    if values.size < int(minimum_voxels):
        return None
    value = float(np.std(values, dtype=np.float64))
    return value if np.isfinite(value) and value > 1e-8 else None


def _raw_prompt_logits(runtime, embedding, patch: np.ndarray) -> np.ndarray:
    tensor = torch.from_numpy(np.ascontiguousarray(patch, dtype=np.float32)).to(runtime.device)[None, None]
    amp = runtime.device.type == "cuda"
    with torch.inference_mode(), lora_disabled(runtime.model):
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
            logits = runtime.model(tensor, embedding).float()[0, 0]
    result = logits.detach().cpu().numpy().astype(np.float32, copy=False)
    if result.shape != patch.shape or not np.isfinite(result).all():
        raise FloatingPointError("Frozen raw prompt inference returned invalid logits")
    return result


def _raw_prompt_responses(runtime, embeddings, patch: np.ndarray,
                          masks: tuple[np.ndarray, ...]) -> list[list[np.ndarray]]:
    """Return [prompt][mask][core voxel], including single-mask strong images."""
    result = []
    for embedding in embeddings:
        logits = _raw_prompt_logits(runtime, embedding, patch)
        row = []
        for mask in masks:
            selected = logits[np.asarray(mask, dtype=bool)]
            if selected.size == 0:
                raise ValueError("Raw response core is empty")
            row.append(selected.copy())
        result.append(row)
    return result


def _scores_and_probabilities(values: list[list[np.ndarray]]) -> tuple[list[list[float]], list[list[np.ndarray]]]:
    scores, probabilities = [], []
    for prompt_values in values:
        prompt_scores, prompt_probs = [], []
        for logits in prompt_values:
            if logits.size == 0 or not np.isfinite(logits).all():
                raise FloatingPointError("Raw response contains empty or non-finite logits")
            prompt_scores.append(float(logits.mean(dtype=np.float64)))
            prompt_probs.append((1.0 / (1.0 + np.exp(-np.clip(logits, -80.0, 80.0)))).astype(np.float32))
        scores.append(prompt_scores)
        probabilities.append(prompt_probs)
    return scores, probabilities


def _raw_padded_prompt(runtime, embedding, volume, slicers, padded_shape: tuple[int, ...],
                       patch_size: tuple[int, ...]) -> np.ndarray:
    """Raw prompt probability on the padded normalized volume using same W-grid fusion."""
    gaussian = compute_gaussian(patch_size, sigma_scale=1 / 8, value_scaling_factor=10,
                                dtype=torch.float32, device=torch.device("cpu")).numpy()
    accumulated = np.zeros(padded_shape, dtype=np.float32)
    normalizer = np.zeros(padded_shape, dtype=np.float32)
    for slicer in slicers:
        patch = volume[(slice(None), *slicer)].unsqueeze(0).to(runtime.device)
        logits = _raw_prompt_logits(runtime, embedding, patch[0, 0].detach().cpu().numpy())
        accumulated[slicer] += logits * gaussian
        normalizer[slicer] += gaussian
    fused = accumulated / np.maximum(normalizer, 1e-6)
    return (1.0 / (1.0 + np.exp(-np.clip(fused, -80.0, 80.0)))).astype(np.float32)


def _load_npz(path: Path) -> tuple[dict[str, np.ndarray], dict]:
    if path.is_symlink() or not path.is_file():
        raise FileNotFoundError(f"Missing or unsafe raw cache input: {path}")
    with np.load(path, allow_pickle=False) as archive:
        arrays = {key: archive[key].copy() for key in archive.files if key != "metadata"}
        metadata = json.loads(str(archive["metadata"].item()))
    return arrays, metadata


def _translated_core_for_domain(core: np.ndarray, source_domain: np.ndarray,
                                target_domain: np.ndarray) -> np.ndarray:
    """Keep reliable-core coordinates fixed relative to the full lesion domain."""
    core_mask = np.asarray(core, dtype=bool)
    source = np.asarray(source_domain, dtype=bool)
    target = np.asarray(target_domain, dtype=bool)
    if core_mask.shape != source.shape or source.shape != target.shape:
        raise ValueError("Placebo domain/core fields must share one window geometry")
    source_coords, target_coords, core_coords = np.argwhere(source), np.argwhere(target), np.argwhere(core_mask)
    if source_coords.size == 0 or target_coords.size == 0 or core_coords.size == 0:
        raise ValueError("Placebo source/target domains and reliable core must be non-empty")
    if len(source_coords) != len(target_coords) or not np.all(source[core_mask]):
        raise ValueError("Placebo translation must preserve complete domain size and contain its core")
    source_origin, target_origin = source_coords.min(axis=0), target_coords.min(axis=0)
    source_extent = source_coords.max(axis=0) - source_origin
    target_extent = target_coords.max(axis=0) - target_origin
    if not np.array_equal(source_extent, target_extent):
        raise ValueError("Placebo domain translation changed its bounding box")
    moved = core_coords - source_origin + target_origin
    if np.any(moved < 0) or np.any(moved >= np.asarray(target.shape)):
        raise ValueError("Translated placebo core falls outside the target window")
    result = np.zeros(target.shape, dtype=bool)
    result[tuple(moved[:, axis] for axis in range(3))] = True
    if np.any(result & ~target):
        raise ValueError("Translated placebo core no longer lies inside its complete domain")
    return result


def _donor_payload(sample, case, volume, supervision_path: Path, view_path: Path,
                   spacing: tuple[float, float, float], radius_mm: float,
                   minimum_ring: int, probability_threshold: float,
                   model_identity: str, prompts: list[str]) -> dict:
    arrays, metadata = _load_npz(supervision_path)
    if metadata.get("case_id") != case.name or metadata.get("gt_used") is not False:
        raise ValueError(f"Donor supervision metadata mismatch: {case.name}")
    views, view_metadata = _load_npz(view_path)
    if (view_metadata.get("case_id") not in {case.name, case_cache_id(case.name)} or
            view_metadata.get("task") != "hcc" or view_metadata.get("source") != "raw" or
            view_metadata.get("model_identity") != model_identity or
            view_metadata.get("prompts") != list(prompts) or view_metadata.get("lora_enabled") is not False or
            view_metadata.get("label_free") is not True or views["prompt_views"].shape[0] != 4 or
            views["image_views"].shape[0] != 10):
        raise ValueError(f"Donor raw-view metadata mismatch: {case.name}")
    roi = tuple(slice(int(a), int(b)) for a, b in metadata["roi_slicer"])
    components = supported_core(
        np.asarray(views["original"], dtype=np.float32).squeeze(),
        np.asarray(views["prompt_views"], dtype=np.float32),
        np.asarray(views["image_views"], dtype=np.float32),
        arrays["reliable_fg"].astype(bool, copy=False)[roi],
        threshold=float(probability_threshold),
    )
    region_index = int(sample.metadata["region_id"]) - 1
    if region_index < 0 or region_index >= len(components):
        raise ValueError(f"P donor region index is outside reconstructed raw components: {case.name}")
    slicer = tuple(slice(int(a), int(b)) for a, b in sample.window)
    x1 = volume[(0, *slicer)].detach().cpu().numpy().astype(np.float32, copy=False)
    residual = x1 - np.asarray(sample.x0, dtype=np.float32)
    domain_roi, core_roi = components[region_index]
    full_domain = np.zeros(arrays["valid"].shape, dtype=bool)
    full_core = np.zeros(arrays["valid"].shape, dtype=bool)
    full_prediction = np.zeros(arrays["valid"].shape, dtype=bool)
    full_domain[roi], full_core[roi] = domain_roi, core_roi
    full_prediction[roi] = np.asarray(views["original"], dtype=np.float32).squeeze() >= float(probability_threshold)
    domain = full_domain[slicer].copy()
    core = full_core[slicer].copy()
    if not np.array_equal(core, np.asarray(sample.core, dtype=bool)):
        raise ValueError(f"Reconstructed P donor reliable core differs from its cached region: {case.name}")
    footprint = np.any(residual != 0.0, axis=0) if residual.ndim == 4 else residual != 0.0
    if (residual.shape != core.shape or footprint.shape != core.shape or
            not np.any(footprint & core) or not np.all(domain[core])):
        raise ValueError("P donor residual/core geometry is invalid")
    valid = arrays["valid"].astype(bool, copy=False)[slicer]
    stable = arrays["reliable_bg"].astype(bool, copy=False)[slicer] & valid
    donor_std = _ring_std(x1, footprint, stable, spacing, radius_mm, minimum_ring)
    cropped_r, cropped_f, cropped_k, crop_origin = _crop_bbox(residual, footprint, core)
    return {"case_id": case.name, "sample_id": int(sample.sample_id),
            "region_id": int(sample.metadata["region_id"]), "window": sample.window,
            "residual": cropped_r, "footprint": cropped_f, "core": cropped_k,
            "full_footprint": footprint.copy(), "full_core": core.copy(),
            "full_domain": domain.copy(),
            "donor_all_domains": full_prediction[slicer].copy(),
            "crop_origin": crop_origin, "spacing": tuple(float(value) for value in spacing),
            "donor_std": donor_std, "donor_window": x1, "donor_stable": stable,
            "donor_valid": valid}


def _candidate_origins(y: np.ndarray, eligible: np.ndarray, footprint: np.ndarray,
                       core: np.ndarray, rng: np.random.Generator, max_candidates: int
                       ) -> list[tuple[int, int, int]]:
    extent = np.asarray(footprint.shape, dtype=np.int64)
    centers = np.argwhere(np.asarray(eligible, dtype=bool))
    if centers.size == 0:
        return []
    order = rng.permutation(len(centers))[:min(int(max_candidates), len(centers))]
    result, seen = [], set()
    allowed = np.asarray(eligible, dtype=bool)
    for item in order:
        origin_array = centers[item] - extent // 2
        origin = tuple(int(value) for value in origin_array)
        if origin in seen or np.any(origin_array < 0) or np.any(origin_array + extent > np.asarray(y.shape)):
            continue
        seen.add(origin)
        slices = tuple(slice(origin[axis], origin[axis] + int(extent[axis])) for axis in range(3))
        local_allowed = allowed[slices]
        if local_allowed.shape != footprint.shape or not np.all(local_allowed[footprint]) or not np.all(local_allowed[core]):
            continue
        result.append(origin)
    return result


def _footprints_overlap(footprint: np.ndarray, origin_a, origin_b) -> bool:
    """Check translated supports without allocating two full-window masks."""
    extent = np.asarray(footprint.shape, dtype=np.int64)
    start_a, start_b = np.asarray(origin_a, dtype=np.int64), np.asarray(origin_b, dtype=np.int64)
    start = np.maximum(start_a, start_b)
    stop = np.minimum(start_a + extent, start_b + extent)
    if np.any(start >= stop):
        return False
    slice_a = tuple(slice(int(start[axis] - start_a[axis]), int(stop[axis] - start_a[axis]))
                    for axis in range(3))
    slice_b = tuple(slice(int(start[axis] - start_b[axis]), int(stop[axis] - start_b[axis]))
                    for axis in range(3))
    return bool(np.any(np.asarray(footprint, dtype=bool)[slice_a] &
                       np.asarray(footprint, dtype=bool)[slice_b]))


def _next_prechecked_pair(pool: dict, failures: dict) -> dict | None:
    """Return a randomized legal pair before charging the raw-model score budget."""
    origins = pool["origins"]
    while pool["pair_cursor"] < len(pool["pair_indices"]):
        first, second = pool["pair_indices"][pool["pair_cursor"]]
        pool["pair_cursor"] += 1
        origin_a, origin_b = origins[int(first)], origins[int(second)]
        if _footprints_overlap(pool["footprint"], origin_a, origin_b):
            failures["overlapping_candidate_placement"] = failures.get(
                "overlapping_candidate_placement", 0) + 1
            continue

        position_stats = pool["position_ring_std"]
        for origin in (origin_a, origin_b):
            if origin not in position_stats:
                extent = np.asarray(pool["footprint"].shape, dtype=np.int64)
                slices = tuple(slice(origin[axis], origin[axis] + int(extent[axis])) for axis in range(3))
                mask = np.zeros(pool["window_eligible"].shape, dtype=bool)
                mask[slices] = pool["footprint"]
                position_stats[origin] = _ring_std(
                    pool["y"], mask, pool["window_eligible"], pool["spacing"],
                    pool["radius_mm"], pool["minimum_ring"],
                )
        std_a, std_b = position_stats[origin_a], position_stats[origin_b]
        donor_std = float(pool["donor_std"])
        if (std_a is None or std_b is None or not np.isfinite(donor_std) or donor_std <= 1e-8):
            failures["degenerate_background_ring"] = failures.get("degenerate_background_ring", 0) + 1
            continue
        scale = (0.5 * (float(std_a) + float(std_b))) / donor_std
        if not np.isfinite(scale) or scale <= 0:
            failures["invalid_intensity_scale"] = failures.get("invalid_intensity_scale", 0) + 1
            continue
        return {"origin_a": origin_a, "origin_b": origin_b,
                "ring_std_a": float(std_a), "ring_std_b": float(std_b),
                "intensity_scale": float(scale)}
    return None


def _place_pair(y: np.ndarray, residual: np.ndarray, footprint: np.ndarray,
                origin_a, origin_b, alpha: float) -> tuple[np.ndarray, np.ndarray]:
    weak_a, weak_b = translated_pair_images(y, residual * float(alpha), footprint,
                                             tuple(origin_a), tuple(origin_b))
    return weak_a, weak_b


def _try_pair(runtime, embeddings, y: np.ndarray, residual: np.ndarray, footprint: np.ndarray,
              core: np.ndarray, origin_a, origin_b, alphas: tuple[float, ...], *,
              raw_zero_logits: tuple[np.ndarray, ...] | None = None) -> dict | None:
    strong_a, strong_b = _place_pair(y, residual, footprint, origin_a, origin_b, 1.0)
    extent = np.asarray(core.shape, dtype=np.int64)
    mask_a, mask_b = np.zeros(y.shape, dtype=bool), np.zeros(y.shape, dtype=bool)
    slices_a = tuple(slice(int(origin_a[axis]), int(origin_a[axis]) + int(extent[axis])) for axis in range(3))
    slices_b = tuple(slice(int(origin_b[axis]), int(origin_b[axis]) + int(extent[axis])) for axis in range(3))
    mask_a[slices_a], mask_b[slices_b] = core, core
    strong_a_rows = _raw_prompt_responses(runtime, embeddings, strong_a, (mask_a,))
    strong_b_rows = _raw_prompt_responses(runtime, embeddings, strong_b, (mask_b,))
    strong_a_scores, strong_a_prob = _scores_and_probabilities(strong_a_rows)
    strong_b_scores, strong_b_prob = _scores_and_probabilities(strong_b_rows)
    if raw_zero_logits is None:
        raw_zero_rows = _raw_prompt_responses(runtime, embeddings, y, (mask_a, mask_b))
        zero_scores, _zero_probabilities = _scores_and_probabilities(raw_zero_rows)
    else:
        if len(raw_zero_logits) != len(embeddings):
            raise ValueError("Cached raw-zero logits differ from the fixed HCC prompt count")
        zero_scores = []
        for logits in raw_zero_logits:
            if np.asarray(logits).shape != y.shape:
                raise ValueError("Cached raw-zero logits differ from the current window geometry")
            zero_scores.append([float(np.asarray(logits)[mask_a].mean(dtype=np.float64)),
                                float(np.asarray(logits)[mask_b].mean(dtype=np.float64))])
    for alpha in alphas:
        weak_a, weak_b = _place_pair(y, residual, footprint, origin_a, origin_b, float(alpha))
        weak_a_rows = _raw_prompt_responses(runtime, embeddings, weak_a, (mask_a, mask_b))
        weak_b_rows = _raw_prompt_responses(runtime, embeddings, weak_b, (mask_a, mask_b))
        weak_a_scores, _ = _scores_and_probabilities(weak_a_rows)
        weak_b_scores, _ = _scores_and_probabilities(weak_b_rows)
        valid_prompts = []
        for prompt in range(len(embeddings)):
            strong_a_score, strong_b_score = strong_a_scores[prompt][0], strong_b_scores[prompt][0]
            weak_a_score, weak_b_score = weak_a_scores[prompt][0], weak_b_scores[prompt][1]
            cross_score_a, cross_score_b = weak_b_scores[prompt][0], weak_a_scores[prompt][1]
            if (strong_a_score > 0 and strong_b_score > 0 and weak_a_score <= 0 and weak_b_score <= 0 and
                    weak_a_score > zero_scores[prompt][0] and weak_b_score > zero_scores[prompt][1] and
                    weak_a_score > cross_score_a and weak_b_score > cross_score_b):
                valid_prompts.append(prompt)
        if 0 not in valid_prompts:
            continue
        target_a = np.stack([strong_a_prob[prompt][0] for prompt in valid_prompts]).astype(np.float32)
        target_b = np.stack([strong_b_prob[prompt][0] for prompt in valid_prompts]).astype(np.float32)
        return {"alpha": float(alpha), "prompt_indices": valid_prompts,
                "target_a": target_a, "target_b": target_b,
                "raw_strong_a": [strong_a_scores[p][0] for p in valid_prompts],
                "raw_strong_b": [strong_b_scores[p][0] for p in valid_prompts],
                "raw_weak_a": [weak_a_scores[p][0] for p in valid_prompts],
                "raw_weak_b": [weak_b_scores[p][1] for p in valid_prompts],
                "raw_zero_a": [zero_scores[p][0] for p in valid_prompts],
                "raw_zero_b": [zero_scores[p][1] for p in valid_prompts],
                "raw_cross_a": [weak_b_scores[p][0] for p in valid_prompts],
                "raw_cross_b": [weak_a_scores[p][1] for p in valid_prompts]}
    return None


def _manifest_route(path: Path, train_cases) -> tuple[dict[str, dict], set[str]]:
    if path.is_symlink() or not path.is_file():
        raise FileNotFoundError(f"Raw Train101 route is missing or unsafe: {path}")
    with path.open("r", newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    by_case = {row["case_id"]: row for row in rows if row.get("split") == "train"}
    expected = {case.name for case in train_cases}
    if set(by_case) != expected:
        raise ValueError("Raw route does not cover exactly Train101")
    empty = {case_id for case_id, row in by_case.items() if int(row.get("empty_prediction", "-1")) == 1}
    return by_case, empty


def build_cache(config_path: Path, gpu: int = 0) -> dict:
    config_path = Path(config_path).resolve()
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    build_config = config["empty_insert"]
    output = Path(build_config["cache_dir"]).expanduser()
    if not output.is_absolute():
        output = ROOT / output
    output = output.resolve()
    run_root = Path(config["experiment"]["run_root"]).expanduser()
    if not run_root.is_absolute():
        run_root = ROOT / run_root
    run_root = run_root.resolve()
    if output == run_root or run_root not in output.parents:
        raise ValueError("Supplement cache must stay within the new experiment run root")
    train_cases, validation_cases = load_split(config["data"]["image_dir"], config["data"]["split_json"])
    if len(train_cases) != 101 or len(validation_cases) != 44:
        raise ValueError("Empty-insert cache requires Train101/Validation44")
    raw_dir = Path(config["assets"]["raw_supervision_dir"]).expanduser().resolve()
    raw_view_dir = Path(config["assets"]["raw_train_views"]).expanduser().resolve()
    pair_dir = Path(config["paired_training"]["cache_dir"]).expanduser().resolve()
    route_path = raw_dir / "case_route.csv"
    raw_manifest_path = raw_dir / "manifest.json"
    raw_views_manifest_path = raw_view_dir / "experiment_manifest.json"
    pair_manifest_path = pair_dir / "manifest.json"
    for path in (raw_manifest_path, raw_views_manifest_path, pair_manifest_path):
        if path.is_symlink() or not path.is_file():
            raise FileNotFoundError(f"Read-only raw/P cache dependency missing: {path}")
    raw_manifest = json.loads(raw_manifest_path.read_text(encoding="utf-8"))
    view_manifest = json.loads(raw_views_manifest_path.read_text(encoding="utf-8"))
    pair_manifest = json.loads(pair_manifest_path.read_text(encoding="utf-8"))
    prompts = list(config["prompts"]["hcc"])
    model_identity = str(pair_manifest.get("source_model_identity", ""))
    if (pair_manifest.get("schema") != PAIR_CACHE_SCHEMA or pair_manifest.get("status") != "ready" or
            pair_manifest.get("gt_used") is not False or raw_manifest.get("gt_used") is not False or
            raw_manifest.get("source") != "raw" or view_manifest.get("source") != "raw" or
            raw_manifest.get("source_model_identity") != model_identity or
            view_manifest.get("model_identity") != model_identity or
            pair_manifest.get("split_sha256") != sha256(Path(config["data"]["split_json"])) or
            pair_manifest.get("prompts") != prompts):
        raise ValueError("Raw supervision/views/P pair-cache identities do not match")
    expected_pair_builder = {
        "scripts/voxtell_dual/assets.py": sha256(ROOT / "scripts/voxtell_dual/assets.py"),
        "src/cue_sfda/engine/paired_training.py": sha256(ROOT / "src/cue_sfda/engine/paired_training.py"),
    }
    if pair_manifest.get("builder_code_hashes") != expected_pair_builder:
        raise ValueError("Immutable DWI_P donor cache builder hashes differ from this checkout")
    route, empty_cases = _manifest_route(route_path, train_cases)
    if len(empty_cases) != 20:
        raise ValueError(f"Task contract expects exactly 20 raw-main-empty Train cases; got {len(empty_cases)}")
    pair_cache = PairedTrainingCache(pair_dir, train_cases,
                                     expected_model_identity=model_identity,
                                     prompts=prompts,
                                     split_sha256=sha256(Path(config["data"]["split_json"])))
    pair_manifest_hash = sha256(pair_manifest_path)
    output.mkdir(parents=True, exist_ok=True)
    if output.is_symlink():
        raise ValueError(f"Refusing symlink supplement output: {output}")
    lock_path = output / ".empty_insert_assets.lock"
    with lock_path.open("a+") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        manifest_path = output / "manifest.json"
        if manifest_path.is_file() and not manifest_path.is_symlink():
            from cue_sfda.engine.empty_insert_training import EmptyInsertCache
            try:
                reused = EmptyInsertCache(output, pair_manifest_sha256=pair_manifest_hash,
                                          source_model_identity=model_identity,
                                          split_sha256=sha256(Path(config["data"]["split_json"])),
                                          prompts=prompts, expected_empty_cases=empty_cases)
                payload = json.loads(manifest_path.read_text(encoding="utf-8"))
                expected_builder_hashes = {
                    "scripts/voxtell_dual/dwi_empty_insert_assets.py": sha256(Path(__file__).resolve()),
                    "src/cue_sfda/engine/empty_insert_training.py": sha256(
                        ROOT / "src/cue_sfda/engine/empty_insert_training.py"),
                }
                if (payload.get("builder_code_hashes") != expected_builder_hashes or
                        payload.get("raw_supervision_manifest_sha256") != sha256(raw_manifest_path) or
                        payload.get("raw_view_manifest_sha256") != sha256(raw_views_manifest_path) or
                        payload.get("raw_route_sha256") != sha256(route_path) or
                        payload.get("geometry_contract", {}).get("patch_size") !=
                        list(config["data"]["patch_size"]) or
                        float(payload.get("geometry_contract", {}).get("tile_step_size", -1)) !=
                        float(config["data"]["tile_step_size"])):
                    raise ValueError("Existing insert cache raw assets or builder version changed")
                print(json.dumps({"status": "reused", "manifest_sha256": reused.asset_hash,
                                  "summary": payload.get("summary", {})}, sort_keys=True))
                return payload
            except (OSError, ValueError, KeyError, json.JSONDecodeError):
                pass
        # Only abandoned atomic writes inside this explicitly assigned cache are removed.
        abandoned = []
        for parent, dirs, files in os.walk(output, topdown=True, followlinks=False):
            parent_path = Path(parent)
            dirs[:] = [name for name in dirs if not (parent_path / name).is_symlink()]
            for name in files:
                candidate = parent_path / name
                if name.endswith(".writing") and not candidate.is_symlink() and candidate.is_file():
                    abandoned.append({"path": str(candidate.relative_to(output)),
                                      "bytes": candidate.stat(follow_symlinks=False).st_size})
                    candidate.unlink()
        if abandoned:
            with (output / "cleanup.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps({"objects": abandoned,
                                         "reason": "retry after released cache builder lock",
                                         "released_bytes": sum(row["bytes"] for row in abandoned),
                                         "retained": ["manifest.json", "cases/*.npz"]}, sort_keys=True) + "\n")

        torch.cuda.set_device(int(gpu))
        runtime, hcc_embeddings, identity, local_config = _runtime(
            config, "hcc", output / "prompt_cache", "raw", None,
        )
        if identity != model_identity:
            raise ValueError("Loaded frozen raw runtime differs from P donor cache")
        organ_prompts = list(build_config["organ_prompts"])
        if organ_prompts != ["liver", "whole liver"]:
            raise ValueError("Frozen organ prompts must remain liver and whole liver")
        from cue_sfda.modeling import load_prompt_embedding
        organ_embeddings = [load_prompt_embedding(local_config, prompt, output / "prompt_cache", runtime.device)
                            for prompt in organ_prompts]
        store = TargetVolumeStore(tuple(config["data"]["patch_size"]), cache_size=1)
        train_by_name = {case.name: case for case in train_cases}
        donors = []
        donor_case_count = set()
        donor_failures = {}
        radius = float(build_config["background_radius_mm"])
        minimum_ring = int(build_config["minimum_ring_voxels"])
        for donor_case_id in sorted(pair_cache.high_cases):
            donor_case = train_by_name[donor_case_id]
            volume, _slicers, geometry = store.sliding_window_with_geometry(
                donor_case, float(config["data"]["tile_step_size"]))
            supervision_path = raw_dir / "supervision" / f"{case_cache_id(donor_case.name)}.npz"
            view_path = raw_view_dir / "probabilities" / f"{case_cache_id(donor_case.name)}.npz"
            for p_sample in pair_cache.samples(donor_case_id):
                try:
                    donor = _donor_payload(p_sample, donor_case, volume, supervision_path, view_path,
                                           tuple(float(value) for value in geometry["spacing"]),
                                           radius, minimum_ring,
                                           float(config["method"]["probability_threshold"]), model_identity,
                                           prompts)
                    if donor["donor_std"] is None:
                        donor_failures["degenerate_donor_background_std"] = donor_failures.get("degenerate_donor_background_std", 0) + 1
                        continue
                    donors.append(donor)
                    donor_case_count.add(donor_case_id)
                except (ValueError, FloatingPointError, FileNotFoundError) as error:
                    key = str(error).split(":", 1)[0][:96]
                    donor_failures[key] = donor_failures.get(key, 0) + 1
        if len(donors) != 24 or len(donor_case_count) != 23:
            raise ValueError(f"P donor source differs from required 23 cases/24 regions: {len(donor_case_count)}/{len(donors)}")
        rng = np.random.default_rng(int(config["experiment"]["seed"]) + 71_003)
        donor_order = rng.permutation(len(donors)).tolist()
        alpha_order = tuple(float(value) for value in build_config["alpha_candidates"])
        if alpha_order != (0.75, 0.5, 0.25):
            raise ValueError("Insert weak strengths must remain [0.75, 0.5, 0.25]")
        case_records, case_diagnostics = {}, {}
        legal = placebo_checks = placebo_passes = 0
        placebo_failure_reasons = {}
        used_donors = set()
        for case_index, case in enumerate(sorted((train_by_name[name] for name in empty_cases),
                                                  key=lambda row: row.name), start=1):
            volume, slicers, geometry = store.sliding_window_with_geometry(
                case, float(config["data"]["tile_step_size"]))
            supervision_path = raw_dir / "supervision" / f"{case_cache_id(case.name)}.npz"
            view_path = raw_view_dir / "probabilities" / f"{case_cache_id(case.name)}.npz"
            supervision, sup_meta = _load_npz(supervision_path)
            views, view_meta = _load_npz(view_path)
            if (sup_meta.get("case_id") != case.name or sup_meta.get("gt_used") is not False or
                    view_meta.get("model_identity") != model_identity or
                    view_meta.get("source") != "raw" or view_meta.get("lora_enabled") is not False or
                    view_meta.get("prompts") != prompts or int(route[case.name]["empty_prediction"]) != 1):
                raise ValueError(f"Recipient raw-empty/view metadata mismatch: {case.name}")
            valid = supervision["valid"].astype(bool, copy=False)
            reliable_bg = supervision["reliable_bg"].astype(bool, copy=False)
            fn = supervision["fn"].astype(bool, copy=False)
            fp = supervision["fp"].astype(bool, copy=False)
            roi = tuple(slice(int(a), int(b)) for a, b in sup_meta["roi_slicer"])
            patch_size = tuple(int(value) for value in config["data"]["patch_size"])
            raw_liver = _raw_padded_prompt(runtime, organ_embeddings[0], volume, slicers,
                                           tuple(valid.shape), patch_size)
            raw_whole_liver = _raw_padded_prompt(runtime, organ_embeddings[1], volume, slicers,
                                                 tuple(valid.shape), patch_size)
            raw_liver_support = raw_liver >= float(build_config["organ_threshold"])
            raw_whole_support = raw_whole_liver >= float(build_config["organ_threshold"])
            original = views["original"].astype(np.float32, copy=False).squeeze()
            prompt_views = views["prompt_views"].astype(np.float32, copy=False)
            suspicious = np.zeros_like(valid, dtype=bool)
            suspicious[roi] = np.any(prompt_views >= float(config["method"]["probability_threshold"]), axis=0)
            eligible = valid & raw_liver_support & raw_whole_support & reliable_bg & ~suspicious & ~fn & ~fp
            # A high-degree dilation keeps every transition voxel away from known candidates.
            exclusion = suspicious | fn | fp
            exclusion = ndimage.binary_dilation(exclusion, iterations=int(build_config["exclusion_dilation_voxels"]))
            eligible &= ~exclusion
            case_rng = np.random.default_rng(keyed_seed(int(config["experiment"]["seed"]), "hcc",
                                                        "empty_insert_locations", case.name, 0))
            selected = None
            failures = {}
            attempt_count = 0
            maximum_pairs = int(build_config["candidate_pairs_per_case"])
            window_inputs = []
            for window_index, slicer in enumerate(slicers):
                window_eligible = eligible[slicer]
                y = volume[(0, *slicer)].detach().cpu().numpy().astype(np.float32, copy=False)
                window_inputs.append({"window_index": window_index, "slicer": slicer,
                                      "y": y, "window_eligible": window_eligible})

            # Prepare bounded, randomized donor/window pools. Score one pair
            # per pool per round, so early donor or window ordering cannot
            # exhaust the raw-model budget on a single source/location.
            pools_by_donor = {}
            donor_sequence = [donor_order[(case_index - 1 + donor_attempt) % len(donors)]
                              for donor_attempt in range(min(int(build_config["donor_retries"]), len(donors)))]
            pair_scan_limit = max(64, maximum_pairs * 8)
            for donor_index in donor_sequence:
                candidate_donor = donors[donor_index]
                try:
                    residual, footprint, core = _resample_donor(
                        candidate_donor["residual"], candidate_donor["footprint"], candidate_donor["core"],
                        candidate_donor["spacing"], tuple(float(value) for value in geometry["spacing"]))
                except ValueError:
                    failures["resample_erased_support"] = failures.get("resample_erased_support", 0) + 1
                    continue
                donor_pools = []
                for window in window_inputs:
                    window_eligible, y = window["window_eligible"], window["y"]
                    if not np.any(window_eligible):
                        failures["window_has_no_eligible_liver_background"] = failures.get(
                            "window_has_no_eligible_liver_background", 0) + 1
                        continue
                    origins = _candidate_origins(
                        y, window_eligible, footprint, core, case_rng,
                        int(build_config["candidate_origins_per_window"]),
                    )
                    if len(origins) < 2:
                        failures["fewer_than_two_legal_origins"] = failures.get(
                            "fewer_than_two_legal_origins", 0) + 1
                        continue
                    all_pairs = list(itertools.combinations(range(len(origins)), 2))
                    pair_order = case_rng.permutation(len(all_pairs))[:min(pair_scan_limit, len(all_pairs))]
                    donor_pools.append({
                        "donor_index": donor_index, "donor": candidate_donor,
                        "residual": residual, "footprint": footprint, "core": core,
                        "donor_std": candidate_donor["donor_std"],
                        "window_index": window["window_index"], "slicer": window["slicer"],
                        "y": y, "window_eligible": window_eligible,
                        "spacing": tuple(float(value) for value in geometry["spacing"]),
                        "radius_mm": radius, "minimum_ring": minimum_ring,
                        "origins": origins,
                        "pair_indices": [all_pairs[int(index)] for index in pair_order],
                        "pair_cursor": 0, "position_ring_std": {},
                    })
                case_rng.shuffle(donor_pools)
                if donor_pools:
                    pools_by_donor[donor_index] = donor_pools

            ordered_pools = []
            max_windows_per_donor = max((len(rows) for rows in pools_by_donor.values()), default=0)
            for window_round in range(max_windows_per_donor):
                for donor_index in donor_sequence:
                    donor_pools = pools_by_donor.get(donor_index, [])
                    if window_round < len(donor_pools):
                        ordered_pools.append(donor_pools[window_round])

            raw_zero_logits_cache = {}
            raw_zero_cache_hits = raw_zero_cache_misses = 0
            scored_donors, scored_windows = set(), set()
            while attempt_count < maximum_pairs:
                any_candidate_scored = False
                for pool in ordered_pools:
                    prechecked = _next_prechecked_pair(pool, failures)
                    if prechecked is None:
                        continue
                    any_candidate_scored = True
                    attempt_count += 1
                    window_index = pool["window_index"]
                    if window_index in raw_zero_logits_cache:
                        raw_zero_cache_hits += 1
                    else:
                        raw_zero_logits_cache[window_index] = tuple(
                            _raw_prompt_logits(runtime, embedding, pool["y"])
                            for embedding in hcc_embeddings
                        )
                        raw_zero_cache_misses += 1
                    scored_donors.add((pool["donor"]["case_id"], int(pool["donor"]["sample_id"])))
                    scored_windows.add(int(pool["window_index"]))
                    scaled_residual = (
                        pool["residual"] * np.float32(prechecked["intensity_scale"])
                    ).astype(np.float32, copy=False)
                    pair = _try_pair(
                        runtime, hcc_embeddings, pool["y"], scaled_residual,
                        pool["footprint"], pool["core"],
                        prechecked["origin_a"], prechecked["origin_b"], alpha_order,
                        raw_zero_logits=raw_zero_logits_cache[window_index],
                    )
                    if pair is None:
                        failures["no_shared_prompt_strength"] = failures.get(
                            "no_shared_prompt_strength", 0) + 1
                    else:
                        candidate_donor = pool["donor"]
                        selected = {
                            **pair, "residual": scaled_residual,
                            "footprint": pool["footprint"], "core": pool["core"],
                            "origin_a": prechecked["origin_a"],
                            "origin_b": prechecked["origin_b"],
                            "window": _window_tuple(pool["slicer"]),
                            "window_index": pool["window_index"],
                            "intensity_scale": prechecked["intensity_scale"],
                            "ring_std_a": prechecked["ring_std_a"],
                            "ring_std_b": prechecked["ring_std_b"],
                            "donor_std": float(pool["donor_std"]),
                            "donor_case_id": candidate_donor["case_id"],
                            "donor_sample_id": candidate_donor["sample_id"],
                            "source_donor": candidate_donor,
                            "candidate_attempts": attempt_count,
                        }
                        used_donors.add((candidate_donor["case_id"], candidate_donor["sample_id"]))
                        break
                    if selected is not None or attempt_count >= maximum_pairs:
                        break
                if selected is not None or not any_candidate_scored:
                    break
            case_diag = {"case_id": case.name, "raw_empty_prediction": True,
                         "eligible_voxels": int(eligible.sum()), "candidate_attempts": attempt_count,
                         "raw_zero_cache_hits": raw_zero_cache_hits,
                         "raw_zero_cache_misses": raw_zero_cache_misses,
                         "scored_donor_samples": len(scored_donors),
                         "scored_windows": sorted(scored_windows),
                         "failure_reasons": failures, "legal_pair": selected is not None,
                         "donor_case_id": selected["donor_case_id"] if selected else None,
                         "donor_sample_id": selected["donor_sample_id"] if selected else None,
                         "prompt_indices": selected["prompt_indices"] if selected else [],
                         "alpha": selected["alpha"] if selected else None,
                         "strong_scores_a": selected["raw_strong_a"] if selected else [],
                         "strong_scores_b": selected["raw_strong_b"] if selected else [],
                         "weak_scores_a": selected["raw_weak_a"] if selected else [],
                         "weak_scores_b": selected["raw_weak_b"] if selected else [],
                         "intensity_scale": selected["intensity_scale"] if selected else None,
                         "ring_std_a": selected["ring_std_a"] if selected else None,
                         "ring_std_b": selected["ring_std_b"] if selected else None,
                         "donor_std": selected["donor_std"] if selected else None}
            case_diagnostics[case.name] = case_diag
            if selected is not None:
                slicer = slicers[selected["window_index"]]
                window_eligible = eligible[slicer]
                y = volume[(0, *slicer)].detach().cpu().numpy().astype(np.float32, copy=False)
                source_donor = selected["source_donor"]
                placebo, placebo_failure = _placebo_payload(
                    source_donor,
                    np.random.default_rng(keyed_seed(int(config["experiment"]["seed"]), "hcc",
                                                     "empty_insert_placebo", case.name, 0)),
                    tuple(float(value) for value in geometry["spacing"]),
                    radius_mm=radius,
                    feather_width_mm=float(config["paired_training"]["feather_width_mm"]),
                    minimum_ring=minimum_ring,
                    expected_shape=tuple(selected["residual"].shape),
                )
                if placebo_failure is None:
                    place_a, place_b = selected["origin_a"], selected["origin_b"]
                    extent = np.asarray(placebo["footprint"].shape, dtype=np.int64)
                    slice_a = tuple(slice(place_a[axis], place_a[axis] + extent[axis]) for axis in range(3))
                    slice_b = tuple(slice(place_b[axis], place_b[axis] + extent[axis]) for axis in range(3))
                    placebo_mask_a = np.zeros_like(eligible[slicer], dtype=bool)
                    placebo_mask_b = np.zeros_like(eligible[slicer], dtype=bool)
                    placebo_mask_a[slice_a], placebo_mask_b[slice_b] = placebo["footprint"], placebo["footprint"]
                    target_std_a = _ring_std(y, placebo_mask_a, window_eligible,
                                             tuple(geometry["spacing"]), radius, minimum_ring)
                    target_std_b = _ring_std(y, placebo_mask_b, window_eligible,
                                             tuple(geometry["spacing"]), radius, minimum_ring)
                    if target_std_a is None or target_std_b is None:
                        placebo_failure = "recipient_placebo_ring_degenerate"
                    else:
                        placebo_scale = (0.5 * (target_std_a + target_std_b)) / placebo["background_std"]
                        try:
                            placebo_result = _try_pair(
                                runtime, hcc_embeddings, y,
                                placebo["residual"] * np.float32(placebo_scale),
                                placebo["footprint"], placebo["core"], place_a, place_b, alpha_order,
                            )
                            placebo_checks += 1
                            placebo_passes += int(placebo_result is not None)
                            case_diag["placebo_checked"] = True
                            case_diag["placebo_passed_same_filter"] = bool(placebo_result is not None)
                        except (ValueError, FloatingPointError):
                            placebo_failure = "placebo_raw_scoring_failed"
                if placebo_failure is not None:
                    placebo_failure_reasons[placebo_failure] = placebo_failure_reasons.get(placebo_failure, 0) + 1
                    case_diag["placebo_checked"] = False
                    case_diag["placebo_failure_reason"] = placebo_failure
                case_diagnostics[case.name] = case_diag
            samples, arrays_out = [], {}
            if selected is not None:
                sample_id = 0
                arrays_out.update({f"residual_{sample_id:03d}": selected["residual"],
                                   f"footprint_{sample_id:03d}": selected["footprint"].astype(np.uint8),
                                   f"core_{sample_id:03d}": selected["core"].astype(np.uint8),
                                   f"target_a_{sample_id:03d}": selected["target_a"],
                                   f"target_b_{sample_id:03d}": selected["target_b"]})
                pids = selected["prompt_indices"]
                scores = {}
                for key in ("raw_strong_a", "raw_strong_b", "raw_weak_a", "raw_weak_b",
                            "raw_zero_a", "raw_zero_b", "raw_cross_a", "raw_cross_b"):
                    scores[key] = [float(value) for value in selected[key]]
                samples.append({"sample_id": sample_id, "window": [list(pair) for pair in selected["window"]],
                                "window_index": selected["window_index"],
                                "origin_a": list(selected["origin_a"]), "origin_b": list(selected["origin_b"]),
                                "prompt_indices": pids, "alpha": selected["alpha"],
                                "margin_a": [0.5 * (a - b) for a, b in zip(selected["raw_strong_a"], selected["raw_weak_a"], strict=True)],
                                "margin_b": [0.5 * (a - b) for a, b in zip(selected["raw_strong_b"], selected["raw_weak_b"], strict=True)],
                                "intensity_scale": selected["intensity_scale"],
                                "edit_voxels": int(selected["footprint"].sum()),
                                "core_voxels": int(selected["core"].sum()),
                                "candidate_attempts": selected["candidate_attempts"],
                                "donor_case_id": selected["donor_case_id"],
                                "donor_sample_id": selected["donor_sample_id"], **scores})
                legal += 1
            cache_path = output / "cases" / f"{case_cache_id(case.name)}.npz"
            atomic_npz(cache_path, **arrays_out,
                       metadata=np.asarray(json.dumps({"case_id": case.name,
                                                       "source_model_identity": model_identity,
                                                       "gt_used": False, "samples": samples},
                                                      sort_keys=True, allow_nan=False)))
            case_records[case.name] = {"sample_count": len(samples), "sha256": sha256(cache_path)}
            print(json.dumps({"phase": "empty_insert_assets", "case_index": case_index,
                              "case_count": len(empty_cases), "case_id": case.name,
                              "legal_pair": selected is not None, "candidate_attempts": attempt_count},
                             sort_keys=True), flush=True)

        summary = {"empty_train_cases": len(empty_cases), "legal_pairs": legal,
                   "coverage_fraction": legal / len(empty_cases),
                   "unique_donor_samples_used": len(used_donors),
                   "unique_donor_cases_used": len({case_id for case_id, _ in used_donors}),
                   "candidate_attempts": int(sum(row["candidate_attempts"] for row in case_diagnostics.values())),
                   "pre_score_rejections": {
                       reason: int(sum(row["failure_reasons"].get(reason, 0)
                                       for row in case_diagnostics.values()))
                       for reason in ("overlapping_candidate_placement", "degenerate_background_ring",
                                      "invalid_intensity_scale", "fewer_than_two_legal_origins",
                                      "window_has_no_eligible_liver_background", "resample_erased_support")
                   },
                   "raw_zero_response_cache_hits": int(sum(
                       row.get("raw_zero_cache_hits", 0) for row in case_diagnostics.values())),
                   "raw_zero_response_cache_misses": int(sum(
                       row.get("raw_zero_cache_misses", 0) for row in case_diagnostics.values())),
                   "placebo_checks": placebo_checks, "placebo_passes": placebo_passes,
                   "placebo_pass_fraction": (placebo_passes / placebo_checks if placebo_checks else None),
                   "placebo_failure_reasons": placebo_failure_reasons,
                   "donor_source_cases": len(donor_case_count), "donor_source_regions": len(donors),
                   "nonempty_cases_eligible": 0}
        if legal <= 0:
            status = "no_legal_pairs"
        elif placebo_checks <= 0:
            status = "diagnostic_only_no_placebo_checks"
        elif placebo_passes / placebo_checks >= 0.5:
            status = "diagnostic_only_placebo_filter_ambiguous"
        else:
            status = "ready"
        manifest = {"schema": EMPTY_INSERT_CACHE_SCHEMA, "status": status,
                    "source": "raw", "task": "hcc", "gt_used": False,
                    "source_model_identity": model_identity,
                    "split_sha256": sha256(Path(config["data"]["split_json"])),
                    "pair_manifest_sha256": pair_manifest_hash,
                    "raw_supervision_manifest_sha256": sha256(raw_manifest_path),
                    "raw_view_manifest_sha256": sha256(raw_views_manifest_path),
                    "raw_route_sha256": sha256(route_path),
                    "builder_code_hashes": {
                        "scripts/voxtell_dual/dwi_empty_insert_assets.py": sha256(Path(__file__).resolve()),
                        "src/cue_sfda/engine/empty_insert_training.py": sha256(
                            ROOT / "src/cue_sfda/engine/empty_insert_training.py"),
                    },
                    "prompts": prompts, "organ_prompts": organ_prompts,
                    "empty_train_cases": sorted(empty_cases),
                    "geometry_contract": {"patch_size": list(config["data"]["patch_size"]),
                                          "tile_step_size": float(config["data"]["tile_step_size"]),
                                          "residual_interpolation": "linear once in physical-spacing coordinates",
                                          "core_interpolation": "nearest neighbor once",
                                          "intensity_scale": "mean of A/B stable exterior-ring std divided by donor ring std",
                                          "window_padding_preserved": True},
                    "summary": summary, "donor_failures": donor_failures,
                    "cases": case_records}
        atomic_json(output / "diagnostics.json", {"schema": "cue-sfda-dwi-empty-insert-diagnostics-v1",
                                                   "gt_used": False, "summary": summary,
                                                   "cases": case_diagnostics})
        manifest["diagnostics_sha256"] = sha256(output / "diagnostics.json")
        atomic_json(manifest_path, manifest)
        return manifest


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "configs/voxtell_dual/dwi_empty_insert.yaml")
    parser.add_argument("--gpu", type=int, default=0)
    args = parser.parse_args()
    result = build_cache(args.config, args.gpu)
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    print(json.dumps({"status": result["status"], "summary": result["summary"],
                      "cache": str(Path(config["empty_insert"]["cache_dir"]).expanduser())}, sort_keys=True))
    return 0 if result["status"] == "ready" else 2


if __name__ == "__main__":
    raise SystemExit(main())
