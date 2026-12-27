#!/usr/bin/env python3
"""Build a Train-only local-feature discriminator and aligned score maps.

The feature head is fitted from reliable paired cores and local reliable
background in Train101. Validation labels are not read until the separate
diagnostic script runs after this ready manifest has been sealed.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from scipy import ndimage
import yaml
from nnunetv2.inference.sliding_window_prediction import compute_gaussian
from torch.utils.checkpoint import checkpoint

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from cue_sfda.dataset_io import TargetVolumeStore, load_split  # noqa: E402
from cue_sfda.engine.dwi_feature_training import (  # noqa: E402
    FEATURE_CACHE_SCHEMA,
    LinearFeatureHead,
    fit_case_balanced_head,
    feature_region_loss,
    multiscale_feature_score,
    fixed_gradient_reference,
    relative_feature_maps,
    sample_case_descriptors,
    sha256,
)
from cue_sfda.engine.paired_training import PairedTrainingCache  # noqa: E402
from cue_sfda.modeling import build_runtime, load_prompt_embedding  # noqa: E402
from cue_sfda.modeling.lora import (  # noqa: E402
    configure_lora_route, inject_recovery_lora, lora_disabled,
)


def _atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{os.getpid()}.writing")
    try:
        with temporary.open("x", encoding="utf-8") as stream:
            json.dump(payload, stream, sort_keys=True, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        json.loads(temporary.read_text(encoding="utf-8"))
        os.replace(temporary, path)
    finally:
        if temporary.is_file() and not temporary.is_symlink():
            temporary.unlink()


def _atomic_npz(path: Path, arrays: dict[str, np.ndarray]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{os.getpid()}.writing")
    try:
        with temporary.open("xb") as stream:
            np.savez_compressed(stream, **arrays)
            stream.flush()
            os.fsync(stream.fileno())
        with np.load(temporary, allow_pickle=False) as archive:
            if set(archive.files) != set(arrays):
                raise IOError(f"Feature NPZ verification failed: {temporary}")
            for key, value in arrays.items():
                if archive[key].shape != value.shape or archive[key].dtype != value.dtype:
                    raise IOError(f"Feature NPZ field mismatch for {key}: {temporary}")
        os.replace(temporary, path)
    finally:
        if temporary.is_file() and not temporary.is_symlink():
            temporary.unlink()
    return sha256(path)


def _load_npz(path: Path) -> tuple[dict, dict]:
    if path.is_symlink() or not path.is_file():
        raise FileNotFoundError(f"Required frozen raw asset missing or unsafe: {path}")
    with np.load(path, allow_pickle=False) as archive:
        arrays = {key: archive[key].copy() for key in archive.files if key != "metadata"}
        metadata = json.loads(str(archive["metadata"].item())) if "metadata" in archive.files else {}
    return arrays, metadata


def _roi_slices(metadata: dict) -> tuple[slice, slice, slice]:
    result = tuple(slice(int(axis[0]), int(axis[1])) for axis in metadata.get("roi_slicer", ()))
    if len(result) != 3:
        raise ValueError("Raw frozen-view metadata lacks a 3-D ROI slicer")
    return result


def _encoder_features(source_model, image: torch.Tensor) -> tuple[torch.Tensor, ...]:
    skips = source_model.encoder(image)
    if not isinstance(skips, (list, tuple)) or len(skips) < 3:
        raise ValueError("VoxTell encoder did not return at least three spatial feature levels")
    # Keep the two finest encoder skip scales; both retain spatial localization
    # and have substantially lower memory cost than a full-resolution map.
    chosen = (skips[0], skips[1])
    if any(not torch.is_tensor(value) or value.ndim != 5 for value in chosen):
        raise ValueError("Selected VoxTell skip levels are not [B,C,D,H,W] tensors")
    if tuple(chosen[0].shape[-3:]) == tuple(chosen[1].shape[-3:]):
        raise ValueError("Selected VoxTell skip levels do not have distinct spatial scales")
    return chosen


def _relative(source_model, image: torch.Tensor, valid: torch.Tensor,
              spacing: tuple[float, float, float],
              background: torch.Tensor | None = None,
              background_radius_mm: float = 12.0) -> tuple[torch.Tensor, ...]:
    with torch.inference_mode():
        if image.device.type == "cuda":
            with torch.autocast("cuda", dtype=torch.float16):
                features = _encoder_features(source_model, image)
        else:
            features = _encoder_features(source_model, image)
        return relative_feature_maps(features, valid, spacing,
                                     background_radius_mm=background_radius_mm,
                                     background_mask=background)


def _patch_view(image: torch.Tensor, gamma: float) -> torch.Tensor:
    minimum = image.amin(dim=(2, 3, 4), keepdim=True)
    maximum = image.amax(dim=(2, 3, 4), keepdim=True)
    normalized = ((image - minimum) / (maximum - minimum).clamp_min(1e-5)).clamp(0.0, 1.0)
    transformed = normalized.pow(float(gamma)) * (maximum - minimum) + minimum
    return torch.where(image != 0, transformed, torch.zeros_like(transformed))


def _raw_prompt_probability(runtime, embedding, patch: np.ndarray) -> np.ndarray:
    tensor = torch.from_numpy(np.ascontiguousarray(patch, dtype=np.float32)).to(runtime.device)[None, None]
    amp = runtime.device.type == "cuda"
    with torch.inference_mode(), lora_disabled(runtime.model):
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
            logits = runtime.model(tensor, embedding).float()[0, 0]
    logits_np = logits.detach().cpu().numpy().astype(np.float32, copy=False)
    if logits_np.shape != patch.shape or not np.isfinite(logits_np).all():
        raise FloatingPointError("Frozen raw organ prompt inference returned invalid logits")
    return (1.0 / (1.0 + np.exp(-np.clip(logits_np, -80.0, 80.0)))).astype(np.float32)


def _raw_padded_prompt(runtime, embedding, volume, slicers,
                       padded_shape: tuple[int, ...], patch_size: tuple[int, ...]) -> np.ndarray:
    gaussian = compute_gaussian(patch_size, sigma_scale=1 / 8, value_scaling_factor=10,
                                dtype=torch.float32, device=torch.device("cpu")).numpy()
    accumulated = np.zeros(padded_shape, dtype=np.float32)
    normalizer = np.zeros(padded_shape, dtype=np.float32)
    for slicer in slicers:
        patch = volume[(slice(None), *slicer)][0].detach().cpu().numpy()
        probability = _raw_prompt_probability(runtime, embedding, patch)
        accumulated[slicer] += probability * gaussian
        normalizer[slicer] += gaussian
    return accumulated / np.maximum(normalizer, 1e-6)


def _organ_support(config: dict, runtime, organ_embeddings, volume, slicers,
                   padded_shape: tuple[int, ...]) -> np.ndarray:
    feature_config = config["dwi_feature"]
    prompts = list(feature_config["organ_prompts"])
    if prompts != ["liver", "whole liver"]:
        raise ValueError("Frozen organ support must use the fixed liver and whole liver prompts")
    patch_size = tuple(int(value) for value in config["data"]["patch_size"])
    threshold = float(feature_config["organ_threshold"])
    probabilities = [_raw_padded_prompt(runtime, embedding, volume, slicers, padded_shape, patch_size)
                     for embedding in organ_embeddings]
    return (probabilities[0] >= threshold) & (probabilities[1] >= threshold)


def _training_path_smoke(config: dict, runtime, prompt_cache: Path, volume, slicers,
                         organ_support: np.ndarray) -> dict:
    if len(slicers) < 2:
        raise RuntimeError("The 192-cube smoke case needs multiple real sliding windows")
    prompts = list(config["prompts"]["hcc"])
    embeddings = [load_prompt_embedding(config, prompt, prompt_cache, runtime.device)
                  for prompt in prompts]
    if len(embeddings) != 4:
        raise RuntimeError("Feature training smoke requires the fixed four HCC prompts")
    inject_recovery_lora(runtime.model)
    configure_lora_route(runtime.model, enabled=("base", "recovery"), trainable=("recovery",))
    runtime.model.train()
    base_parameters = [parameter for name, parameter in runtime.model.named_parameters()
                       if ".lora_" in name and ".recovery_lora_" not in name]
    recovery_parameters = [parameter for name, parameter in runtime.model.named_parameters()
                           if ".recovery_lora_" in name]
    completed_windows = 0
    for slicer in slicers[:2]:
        image = volume[(slice(None), *slicer)][None].to(runtime.device)
        support = np.asarray(organ_support[slicer], dtype=bool)
        coordinates = np.argwhere(support)
        if coordinates.shape[0] < 2:
            continue
        positive_np = np.zeros(support.shape, dtype=bool)
        negative_np = np.zeros(support.shape, dtype=bool)
        positive_np[tuple(coordinates[0])] = True
        negative_np[tuple(coordinates[-1])] = True
        positive = torch.from_numpy(positive_np).to(runtime.device)[None, None]
        negative = torch.from_numpy(negative_np).to(runtime.device)[None, None]
        positive_target = torch.full((1, 1, *support.shape), 0.9, device=runtime.device)
        negative_target = torch.full_like(positive_target, 0.1)
        for embedding in embeddings:
            runtime.model.clear_forward_context()
            with torch.autocast("cuda", dtype=torch.float16, enabled=runtime.device.type == "cuda"):
                logits = checkpoint(runtime.model, image, embedding, use_reentrant=False).float()
            loss, details = feature_region_loss(logits, positive, negative,
                                                positive_target, negative_target)
            if not details["active"] or not torch.isfinite(loss):
                raise RuntimeError("Feature smoke produced an inactive or non-finite region loss")
            (loss / len(embeddings)).backward()
        completed_windows += 1
    base_gradient_present = any(parameter.grad is not None for parameter in base_parameters)
    recovery_squared = sum((parameter.grad.detach().float().square().sum()
                            for parameter in recovery_parameters if parameter.grad is not None),
                           torch.zeros((), device=runtime.device))
    recovery_gradient_norm = float(torch.sqrt(recovery_squared).detach().cpu())
    if completed_windows != 2 or base_gradient_present or not np.isfinite(recovery_gradient_norm) or recovery_gradient_norm <= 0:
        raise RuntimeError("Feature smoke violated multi-window Recovery-only gradient checks")
    runtime.model.zero_grad(set_to_none=True)
    runtime.model.eval()
    return {"multi_window_count": completed_windows, "prompt_count": len(embeddings),
            "feature_auxiliary_forward_count": completed_windows * len(embeddings),
            "base_gradient_present": base_gradient_present,
            "recovery_gradient_norm": recovery_gradient_norm,
            "feature_route": "Recovery-only", "backward_passed": True}


def _load_supervision(root: Path, case_id: str) -> tuple[dict, dict]:
    return _load_npz(root / "supervision" / f"{case_id.removesuffix('.nii.gz')}.npz")


def _fit_head(config: dict, train_cases, route: dict[str, str], store: TargetVolumeStore,
              source_model, paired_cache: PairedTrainingCache, supervision_root: Path,
              runtime, organ_embeddings, *, max_training_cases: int | None = None) -> tuple[object, dict]:
    case_ids = [case.name for case in train_cases if route.get(case.name) == "high"]
    if max_training_cases is not None:
        case_ids = case_ids[:int(max_training_cases)]
    samples = {}
    for case_id in case_ids:
        case = paired_cache.case_by_name[case_id]
        pairs = paired_cache.samples(case_id)
        if not pairs:
            continue
        volume, slicers = store.sliding_window(case, float(config["data"]["tile_step_size"]))
        supervision, metadata = _load_supervision(supervision_root, case_id)
        spacing = tuple(float(value) for value in metadata.get("spacing", ()))
        if len(spacing) != 3:
            view_arrays, view_metadata = _load_npz(
                Path(config["assets"]["raw_train_views"]) / "probabilities" /
                f"{case_id.removesuffix('.nii.gz')}.npz"
            )
            del view_arrays
            spacing = tuple(float(value) for value in view_metadata["spacing"])
        organ = _organ_support(config, runtime, organ_embeddings, volume, slicers,
                               tuple(supervision["valid"].shape))
        case_rows, case_labels = [], []
        by_window = {}
        for sample in pairs:
            by_window.setdefault(sample.window, []).append(sample)
        for window, window_pairs in sorted(by_window.items()):
            slicer = tuple(slice(int(start), int(stop)) for start, stop in window)
            image = volume[(slice(None), *slicer)][None].to(next(source_model.parameters()).device)
            valid_np = supervision["valid"][slicer].astype(bool, copy=False) & organ[slicer]
            bg_np = supervision["reliable_bg"][slicer].astype(bool, copy=False) & valid_np
            positive_np = np.zeros_like(valid_np)
            for sample in window_pairs:
                positive_np |= np.asarray(sample.core, dtype=bool)
            positive_np &= valid_np
            if not positive_np.any():
                continue
            distance = ndimage.distance_transform_edt(~positive_np, sampling=spacing)
            negative_np = bg_np & valid_np & (distance > 0.0) & (distance <= 12.0)
            if not negative_np.any():
                continue
            valid = torch.from_numpy(np.ascontiguousarray(valid_np)).to(image.device)[None, None]
            background = torch.from_numpy(np.ascontiguousarray(bg_np)).to(image.device)[None, None]
            positive = torch.from_numpy(np.ascontiguousarray(positive_np)).to(image.device)[None, None]
            negative = torch.from_numpy(np.ascontiguousarray(negative_np)).to(image.device)[None, None]
            relative = _relative(
                source_model, image, valid, spacing, background,
                float(config["dwi_feature"].get("background_radius_mm", 12.0)),
            )
            x, y = sample_case_descriptors(relative, positive, negative, maximum_per_class=128,
                                           seed=int(config["experiment"]["seed"]))
            if x.shape[0]:
                case_rows.append(x)
                case_labels.append(y)
        if case_rows:
            x = np.concatenate(case_rows)
            y = np.concatenate(case_labels)
            selected = []
            rng = np.random.default_rng(int(config["experiment"]["seed"]))
            for label in (0, 1):
                options = np.flatnonzero(y == label)
                if options.size:
                    if options.size > 512:
                        options = rng.choice(options, size=512, replace=False)
                    selected.extend(options.tolist())
            selected = np.asarray(sorted(selected), dtype=np.int64)
            if set(y[selected].tolist()) == {0, 1}:
                samples[case_id] = (x[selected], y[selected])
    head = fit_case_balanced_head(samples, ridge=float(config["dwi_feature"].get("ridge", 0.01)))
    return head, {"sampled_case_count": len(samples),
                  "positive_samples": int(sum(int((labels == 1).sum()) for _x, labels in samples.values())),
                  "negative_samples": int(sum(int((labels == 0).sum()) for _x, labels in samples.values()))}


def _score_case(config: dict, case, store: TargetVolumeStore, source_model,
                head, supervision_root: Path, raw_view_root: Path, cache_root: Path,
                route: dict[str, str], split_name: str, runtime,
                organ_embeddings) -> dict:
    volume, slicers = store.sliding_window(case, float(config["data"]["tile_step_size"]))
    supervision, _supervision_metadata = _load_supervision(supervision_root, case.name)
    view_arrays, view_metadata = _load_npz(raw_view_root / f"{case.name.removesuffix('.nii.gz')}.npz")
    roi = _roi_slices(view_metadata)
    roi_shape = tuple(int(value) for value in view_arrays["original"].shape[-3:])
    if tuple(view_metadata.get("padded_shape", ())) != tuple(supervision["valid"].shape):
        raise ValueError(f"Raw supervision/view padded geometries differ for {case.name}")
    organ = _organ_support(config, runtime, organ_embeddings, volume, slicers,
                           tuple(supervision["valid"].shape))
    valid_roi = supervision["valid"][roi].astype(bool, copy=True) & organ[roi]
    raw_probability = view_arrays["original"][0].astype(np.float32, copy=False)
    if valid_roi.shape != roi_shape or raw_probability.shape != roi_shape:
        raise ValueError(f"ROI field geometry differs for {case.name}")
    spacing = tuple(float(value) for value in view_metadata["spacing"])
    score_sum = np.zeros(roi_shape, dtype=np.float32)
    spread_sum = np.zeros(roi_shape, dtype=np.float32)
    overlap_count = np.zeros(roi_shape, dtype=np.uint16)
    for slicer in slicers:
        image = volume[(slice(None), *slicer)][None].to(next(source_model.parameters()).device)
        valid_patch_np = supervision["valid"][slicer].astype(bool, copy=False) & organ[slicer]
        background_patch_np = supervision["reliable_bg"][slicer].astype(bool, copy=False) & valid_patch_np
        valid = torch.from_numpy(np.ascontiguousarray(valid_patch_np)).to(image.device)[None, None]
        background = torch.from_numpy(np.ascontiguousarray(background_patch_np)).to(image.device)[None, None]
        scores = []
        for gamma in (0.85, 1.0, 1.15):
            transformed = _patch_view(image, gamma)
            relative = _relative(
                source_model, transformed, valid, spacing, background,
                float(config["dwi_feature"].get("background_radius_mm", 12.0)),
            )
            score = multiscale_feature_score(relative, head, tuple(image.shape[-3:]))
            scores.append(score[0, 0].float().cpu().numpy())
        stack = np.stack(scores, axis=0)
        patch_score = stack.mean(axis=0, dtype=np.float32)
        patch_spread = stack.std(axis=0, dtype=np.float32)
        source_slices, target_slices = [], []
        for patch_axis, roi_axis in zip(slicer, roi, strict=True):
            start = max(int(patch_axis.start), int(roi_axis.start))
            stop = min(int(patch_axis.stop), int(roi_axis.stop))
            if stop <= start:
                source_slices = []
                break
            source_slices.append(slice(start - int(patch_axis.start), stop - int(patch_axis.start)))
            target_slices.append(slice(start - int(roi_axis.start), stop - int(roi_axis.start)))
        if not source_slices:
            continue
        key = tuple(target_slices)
        source_key = tuple(source_slices)
        score_sum[key] += patch_score[source_key]
        spread_sum[key] += patch_spread[source_key]
        overlap_count[key] += 1
    if np.any(overlap_count == 0):
        raise RuntimeError(f"Feature windows left uncovered voxels inside ROI for {case.name}")
    score = score_sum / overlap_count
    view_spread = spread_sum / overlap_count
    positive_confidence, negative_confidence = head.confidence(score)
    positive_threshold = float(head.positive_threshold)
    negative_threshold = float(head.negative_threshold)
    max_view_spread = float(config["dwi_feature"].get("max_view_spread", 0.25))
    raw_prompt_mean = view_arrays["prompt_views"].astype(np.float32, copy=False).mean(axis=0)
    positive_candidate = (valid_roi & (view_spread <= max_view_spread) &
                          (score >= positive_threshold) & (raw_prompt_mean < 0.5))
    negative_candidate = (valid_roi & (view_spread <= max_view_spread) &
                          (score <= negative_threshold) & (raw_prompt_mean >= 0.5))
    uncertain_candidate = valid_roi & ~(positive_candidate | negative_candidate)
    arrays = {
        "score": score.astype(np.float16),
        "view_spread": view_spread.astype(np.float16),
        "positive_confidence": positive_confidence.astype(np.float16),
        "negative_confidence": negative_confidence.astype(np.float16),
        "positive_candidate": positive_candidate.astype(np.uint8),
        "negative_candidate": negative_candidate.astype(np.uint8),
        "uncertain_candidate": uncertain_candidate.astype(np.uint8),
        "valid": valid_roi.astype(np.uint8),
    }
    reliable_roi = supervision["reliable"][roi].astype(bool, copy=False) & valid_roi
    positive_candidate_reliable_background_voxels = int((positive_candidate & reliable_roi &
        supervision["reliable_bg"][roi].astype(bool, copy=False)).sum())
    reliable_background_roi = supervision["reliable_bg"][roi].astype(bool, copy=False) & valid_roi
    candidate_window_indices, positive_candidate_window_indices = [], []
    positive_reliable_background_window_indices = []
    for index, slicer in enumerate(slicers):
        target_slices = []
        for patch_axis, roi_axis in zip(slicer, roi, strict=True):
            start = max(int(patch_axis.start), int(roi_axis.start))
            stop = min(int(patch_axis.stop), int(roi_axis.stop))
            if stop <= start:
                target_slices = []
                break
            target_slices.append(slice(start - int(roi_axis.start), stop - int(roi_axis.start)))
        if not target_slices:
            continue
        roi_key = tuple(target_slices)
        positive_window = positive_candidate[roi_key]
        negative_window = negative_candidate[roi_key]
        if not bool(positive_window.any() or negative_window.any()):
            continue
        candidate_window_indices.append(index)
        if bool(positive_window.any()):
            positive_candidate_window_indices.append(index)
        if bool((positive_window & reliable_background_roi[roi_key] & reliable_roi[roi_key]).any()):
            positive_reliable_background_window_indices.append(index)
    path = cache_root / "cases" / f"{case.name.removesuffix('.nii.gz')}.npz"
    file_hash = _atomic_npz(path, {"metadata": np.asarray(json.dumps({
        "case_id": case.name, "split": split_name, "route": route.get(case.name),
        "gt_used": False, "padded_shape": list(supervision["valid"].shape),
        "roi_shape": list(roi_shape), "roi_slicer": [[axis.start, axis.stop] for axis in roi],
        "spacing": list(spacing), "feature_scales": list(head.weight.shape),
        "photometric_views": [0.85, 1.0, 1.15],
        "raw_nonempty": bool(float(np.max(raw_probability, initial=0.0)) >= 0.5),
        "feature_rule": "case-held-out calibrated local relative multi-scale encoder score; four-prompt raw probability mean gates FN/FP candidates",
        "organ_support": {"prompts": list(config["dwi_feature"]["organ_prompts"]),
                          "threshold": float(config["dwi_feature"]["organ_threshold"]),
                          "rule": "frozen raw prompt intersection", "gt_used": False},
    }), dtype=np.str_), **arrays})
    record = {"sha256": file_hash, "split": split_name, "route": route.get(case.name),
              "shape": list(roi_shape), "positive_candidate_voxels": int(positive_candidate.sum()),
              "positive_candidate_reliable_background_voxels": positive_candidate_reliable_background_voxels,
              "candidate_window_indices": candidate_window_indices,
              "positive_candidate_window_indices": positive_candidate_window_indices,
              "positive_reliable_background_window_indices": positive_reliable_background_window_indices,
              "negative_candidate_voxels": int(negative_candidate.sum()),
              "uncertain_candidate_voxels": int(uncertain_candidate.sum()),
              "raw_nonempty": bool(float(np.max(raw_probability, initial=0.0)) >= 0.5)}
    return record


def _route_map(path: Path, cases: list, validation_cases: list) -> dict[str, str]:
    with path.open("r", newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    routes = {row["case_id"]: row["assigned_branch"] for row in rows}
    expected = {case.name for case in cases + validation_cases}
    if not expected.issubset(routes):
        raise ValueError("Frozen raw route file is missing Train101/Validation44 cases")
    if any(routes[name] not in {"high", "low"} for name in expected):
        raise ValueError("Frozen raw route file contains an unknown branch")
    return routes


def _candidate_coverage_summary(case_records: dict, route_path: Path,
                                reference_training_log: Path) -> dict:
    with route_path.open("r", newline="", encoding="utf-8") as stream:
        route_rows = list(csv.DictReader(stream))
    initial_empty_validation = {
        row["case_id"] for row in route_rows
        if row.get("split") == "validation" and int(row.get("empty_prediction", "0")) == 1
    }
    low_train = {case_id: row for case_id, row in case_records.items()
                 if row.get("split") == "train" and row.get("route") == "low"}
    low_positive = {case_id for case_id, row in low_train.items()
                    if int(row.get("positive_candidate_voxels", 0)) > 0}
    low_negative = {case_id for case_id, row in low_train.items()
                    if int(row.get("negative_candidate_voxels", 0)) > 0}
    low_any = low_positive | low_negative
    empty_positive = {case_id for case_id in initial_empty_validation
                      if int(case_records.get(case_id, {}).get("positive_candidate_voxels", 0)) > 0}
    empty_negative = {case_id for case_id in initial_empty_validation
                      if int(case_records.get(case_id, {}).get("negative_candidate_voxels", 0)) > 0}
    sequence_rows = [json.loads(line) for line in reference_training_log.read_text(encoding="utf-8").splitlines()
                     if line.strip()]
    visit_counts: dict[str, int] = {}
    eligible_rows, positive_rows, conflict_rows = [], [], []
    for row in sequence_rows:
        case_id = str(row.get("case_id", ""))
        record = low_train.get(case_id)
        candidate_windows = list(record.get("candidate_window_indices", ())) if record else []
        if not candidate_windows:
            continue
        visit = visit_counts.get(case_id, 0)
        selected = int(candidate_windows[visit % len(candidate_windows)])
        visit_counts[case_id] = visit + 1
        eligible_rows.append(row)
        if selected in {int(value) for value in record.get("positive_candidate_window_indices", ())}:
            positive_rows.append(row)
        if selected in {int(value) for value in record.get("positive_reliable_background_window_indices", ())}:
            conflict_rows.append(row)
    return {
        "low_quality_train_case_count": len(low_train),
        "low_quality_train_positive_candidate_case_count": len(low_positive),
        "low_quality_train_negative_candidate_case_count": len(low_negative),
        "low_quality_train_positive_candidate_voxels": int(sum(
            int(row.get("positive_candidate_voxels", 0)) for row in low_train.values())),
        "low_quality_train_negative_candidate_voxels": int(sum(
            int(row.get("negative_candidate_voxels", 0)) for row in low_train.values())),
        "low_quality_train_uncertain_voxels": int(sum(
            int(row.get("uncertain_candidate_voxels", 0)) for row in low_train.values())),
        "low_quality_train_positive_reliable_background_overlap_voxels": int(sum(
            int(row.get("positive_candidate_reliable_background_voxels", 0))
            for row in low_train.values())),
        "initial_empty_validation_case_count": len(initial_empty_validation),
        "initial_empty_positive_candidate_case_count": len(empty_positive),
        "initial_empty_negative_candidate_case_count": len(empty_negative),
        "initial_empty_positive_candidate_voxels": int(sum(
            int(case_records.get(case_id, {}).get("positive_candidate_voxels", 0))
            for case_id in initial_empty_validation)),
        "initial_empty_negative_candidate_voxels": int(sum(
            int(case_records.get(case_id, {}).get("negative_candidate_voxels", 0))
            for case_id in initial_empty_validation)),
        "initial_empty_uncertain_voxels": int(sum(
            int(case_records.get(case_id, {}).get("uncertain_candidate_voxels", 0))
            for case_id in initial_empty_validation)),
        "reference_sampling_sequence_rows": len(sequence_rows),
        "expected_auxiliary_update_calls": len(eligible_rows),
        "expected_positive_auxiliary_calls": len(positive_rows),
        "expected_conflict_screening_calls": len(conflict_rows),
        "expected_auxiliary_calls_with_historical_optimizer_step": sum(
            int(row.get("optimizer_step_executed", 0)) == 1 for row in eligible_rows),
        "candidate_cases_in_reference_sequence": sorted({str(row["case_id"]) for row in eligible_rows}),
    }


def build(config_path: Path, output_dir: Path, gpu: int, *, max_cases: int | None = None,
          max_training_cases: int | None = None, smoke_only: bool = False) -> dict:
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    output_dir = output_dir.expanduser().absolute()
    if output_dir.is_symlink():
        raise ValueError(f"Refusing symlink feature output directory: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    config["experiment"]["gpu_id"] = int(gpu)
    config["model"].update({
        "prompt": list(config["prompts"]["hcc"])[0],
        "lora_rank": int(config["model"]["rank"]),
        "lora_alpha": float(config["model"]["alpha"]),
        "lora_dropout": float(config["model"].get("dropout", 0.0)),
        "lora_linear_targets": ["text_projection", "final_mask_projection"],
    })
    prompt_cache = Path(config["assets"]["frozen_prompt_cache"]).expanduser()
    if not prompt_cache.is_absolute():
        prompt_cache = ROOT / prompt_cache
    prompt_cache = prompt_cache.resolve()
    expected_prompts = set(config["prompts"]["hcc"]) | set(config["dwi_feature"]["organ_prompts"])
    cached_prompts = set()
    prompt_cache_hashes = {}
    for cache_file in prompt_cache.glob("*.pt"):
        if cache_file.is_symlink():
            raise ValueError(f"Frozen prompt cache contains a symlink: {cache_file}")
        payload = torch.load(cache_file, map_location="cpu", weights_only=False)
        if isinstance(payload, dict) and isinstance(payload.get("prompt"), str):
            cached_prompts.add(payload["prompt"])
            if payload["prompt"] in expected_prompts:
                prompt_cache_hashes[payload["prompt"]] = {
                    "path": cache_file.name, "sha256": sha256(cache_file),
                }
    if not expected_prompts.issubset(cached_prompts):
        raise FileNotFoundError(
            f"Shared frozen prompt cache is missing required prompts: "
            f"{sorted(expected_prompts - cached_prompts)}"
        )
    runtime = build_runtime(config, prompt_cache)
    runtime.model.eval()
    source_model = runtime.model.source_model
    organ_prompts = list(config["dwi_feature"]["organ_prompts"])
    if organ_prompts != ["liver", "whole liver"]:
        raise ValueError("Frozen organ prompts must remain [liver, whole liver]")
    organ_embeddings = [load_prompt_embedding(config, prompt, prompt_cache, runtime.device)
                        for prompt in organ_prompts]
    raw_root = Path(config["assets"]["raw_supervision_dir"]).expanduser().resolve()
    supervision_root = raw_root
    raw_view_root = Path(config["assets"]["raw_train_views"]).expanduser().resolve() / "probabilities"
    raw_manifest = Path(config["assets"]["raw_train_manifest"]).expanduser().resolve()
    route_path = raw_root / "case_route.csv"
    pair_dir = Path(config["paired_training"]["cache_dir"]).expanduser().resolve()
    pair_manifest_path = pair_dir / "manifest.json"
    pair_manifest = json.loads(pair_manifest_path.read_text(encoding="utf-8"))
    train_cases, validation_cases = load_split(config["data"]["image_dir"], config["data"]["split_json"])
    route = _route_map(route_path, train_cases, validation_cases)
    paired_cache = PairedTrainingCache(
        pair_dir, train_cases,
        expected_model_identity=str(pair_manifest["source_model_identity"]),
        prompts=list(config["prompts"]["hcc"]),
        split_sha256=sha256(Path(config["data"]["split_json"])),
    )
    store = TargetVolumeStore(tuple(config["data"]["patch_size"]), cache_size=1)
    if smoke_only:
        channels = list(source_model.encoder.output_channels)
        dimension = int(channels[0]) + int(channels[1])
        weight = np.zeros(dimension, dtype=np.float32)
        weight[0] = 1.0
        head = LinearFeatureHead(np.zeros(dimension, dtype=np.float32),
                                 np.ones(dimension, dtype=np.float32), weight, 0.0,
                                 0.0, -0.0, 1.0, 0,
                                 {"fold": "smoke_only", "auroc": None, "auprc": None})
        fit_summary = {"smoke_only": True, "head_fitted": False}
    else:
        head, fit_summary = _fit_head(
            config, train_cases, route, store, source_model, paired_cache, supervision_root,
            runtime, organ_embeddings, max_training_cases=max_training_cases,
        )
    head_payload = {
        "mean": head.mean.tolist(), "scale": head.scale.tolist(),
        "weight": head.weight.tolist(), "bias": float(head.bias),
        "positive_threshold": float(head.positive_threshold),
        "negative_threshold": float(head.negative_threshold),
        "thresholds": {"positive": float(head.positive_threshold),
                        "negative": float(head.negative_threshold),
                        "uncertain": "valid organ voxels outside strong positive/negative gates",
                        "score_scale": float(head.score_scale)},
        "score_scale": float(head.score_scale),
        "training_case_count": int(head.training_case_count),
        "oof_metrics": head.oof_metrics,
        "fit_summary": fit_summary,
        "threshold_source": "Train101 case-held-out only",
    }
    _atomic_json(output_dir / "head.json", head_payload)
    if smoke_only:
        case = train_cases[0]
        volume, slicers = store.sliding_window(case, float(config["data"]["tile_step_size"]))
        supervision, metadata = _load_supervision(supervision_root, case.name)
        if len(metadata.get("spacing", ())) == 3:
            spacing = tuple(float(value) for value in metadata["spacing"])
        else:
            _view_arrays, view_metadata = _load_npz(
                raw_view_root / f"{case.name.removesuffix('.nii.gz')}.npz"
            )
            spacing = tuple(float(value) for value in view_metadata["spacing"])
        image = volume[(slice(None), *slicers[0])][None].to(runtime.device)
        organ = _organ_support(config, runtime, organ_embeddings, volume, slicers,
                               tuple(supervision["valid"].shape))
        valid_np = supervision["valid"][slicers[0]].astype(bool, copy=False) & organ[slicers[0]]
        valid = torch.from_numpy(np.ascontiguousarray(valid_np)).to(runtime.device)[None, None]
        background_np = supervision["reliable_bg"][slicers[0]].astype(bool, copy=False) & valid_np
        background = torch.from_numpy(np.ascontiguousarray(background_np)).to(runtime.device)[None, None]
        relative = _relative(
            source_model, image, valid, spacing, background,
            float(config["dwi_feature"].get("background_radius_mm", 12.0)),
        )
        score = multiscale_feature_score(relative, head, tuple(image.shape[-3:]))
        if score.shape != (1, 1, *config["data"]["patch_size"]) or not torch.isfinite(score).all():
            raise RuntimeError("192-cube multiscale feature smoke failed geometry or finiteness checks")
        training_path = _training_path_smoke(config, runtime, prompt_cache, volume, slicers, organ)
        result = {"status": "smoke_passed", "group": "local_relative_feature",
                  "case_id": case.name, "window_shape": list(image.shape[-3:]),
                  "feature_shapes": [list(value.shape[1:]) for value in relative],
                  "score_shape": list(score.shape), "score_finite": True,
                  "organ_support_voxels": int(organ.sum()), "training_path": training_path,
                  "head_oof_metrics": head.oof_metrics,
                  "trainable_source_parameters": int(sum(parameter.requires_grad for parameter in source_model.parameters())),
                  "validation_gt_read": False}
        _atomic_json(output_dir / "feature_smoke.json", result)
        return result

    reference_lab = Path(config["dwi_feature"]["split_best_lab"]).expanduser()
    if not reference_lab.is_absolute():
        reference_lab = ROOT / reference_lab
    gradient_reference = fixed_gradient_reference(reference_lab, route_path)

    selected = train_cases + validation_cases
    if max_cases is not None:
        selected = selected[:int(max_cases)]
    case_records = {}
    for case in selected:
        split_name = "train" if case in train_cases else "validation"
        record = _score_case(
            config, case, store, source_model, head, supervision_root,
            raw_view_root, output_dir, route, split_name, runtime, organ_embeddings,
        )
        case_records[case.name] = record
        if runtime.device.type == "cuda":
            torch.cuda.empty_cache()
    full = max_cases is None and max_training_cases is None
    candidate_coverage = (_candidate_coverage_summary(
        case_records, route_path, reference_lab / "training.jsonl"
    ) if full else None)
    manifest = {
        "schema": FEATURE_CACHE_SCHEMA,
        "status": "ready" if full else "preflight_partial",
        "gt_used": False,
        "threshold_source": "Train101 case-held-out only",
        "pair_manifest_sha256": sha256(pair_manifest_path),
        "source_model_identity": pair_manifest["source_model_identity"],
        "split_sha256": sha256(Path(config["data"]["split_json"])),
        "prompts": list(config["prompts"]["hcc"]),
        "prompt_cache_hashes": prompt_cache_hashes,
        "raw_supervision_manifest_sha256": sha256(raw_root / "manifest.json"),
        "raw_view_manifest_sha256": sha256(raw_manifest),
        "config_sha256": sha256(config_path),
        "raw_route_sha256": sha256(route_path),
        "builder_code_hashes": {
            "scripts/voxtell_dual/dwi_feature_assets.py": sha256(Path(__file__).resolve()),
            "src/cue_sfda/engine/dwi_feature_training.py": sha256(
                ROOT / "src/cue_sfda/engine/dwi_feature_training.py"),
        },
        "geometry_contract": {"patch_size": list(config["data"]["patch_size"]),
                              "tile_step_size": float(config["data"]["tile_step_size"]),
                              "roi_aligned": True, "window_overlap_averaged": True},
        "feature_structure": {"source": "VoxTell frozen encoder skip tensors",
                              "scales": "two finest spatial encoder levels",
                              "relative_background_radius_mm": float(config["dwi_feature"].get("background_radius_mm", 12.0)),
                              "photometric_views": [0.85, 1.0, 1.15]},
        "organ_support": {"prompts": organ_prompts,
                          "threshold": float(config["dwi_feature"]["organ_threshold"]),
                          "rule": "intersection of frozen raw liver and whole liver prompt probabilities",
                          "gt_used": False},
        "head": head_payload,
        "max_view_spread": float(config["dwi_feature"].get("max_view_spread", 0.25)),
        "gradient_reference": gradient_reference,
        "cases": case_records,
        "summary": {"case_count": len(case_records),
                    "train_case_count": sum(row["split"] == "train" for row in case_records.values()),
                    "validation_case_count": sum(row["split"] == "validation" for row in case_records.values()),
                    "positive_candidate_voxels": int(sum(row["positive_candidate_voxels"] for row in case_records.values())),
                    "negative_candidate_voxels": int(sum(row["negative_candidate_voxels"] for row in case_records.values())),
                    "uncertain_candidate_voxels": int(sum(row.get("uncertain_candidate_voxels", 0)
                                                           for row in case_records.values())),
                    "train_initial_empty_case_count": int(sum(row["raw_nonempty"] is False and row["split"] == "train"
                                                               for row in case_records.values())),
                    "candidate_coverage": candidate_coverage,
                    "fit": fit_summary},
    }
    _atomic_json(output_dir / "manifest.json", manifest)
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "configs/voxtell_dual/dwi_feature.yaml")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--max-cases", type=int, default=None)
    parser.add_argument("--max-training-cases", type=int, default=None)
    parser.add_argument("--smoke-only", action="store_true")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    output_dir = args.output_dir or (ROOT / config["dwi_feature"]["cache_dir"])
    result = build(args.config.resolve(), output_dir, args.gpu, max_cases=args.max_cases,
                   max_training_cases=args.max_training_cases, smoke_only=args.smoke_only)
    print(json.dumps(result if args.smoke_only else {
        "status": result["status"], "case_count": len(result["cases"]),
        "summary": result["summary"], "manifest": str(output_dir / "manifest.json")},
        sort_keys=True, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
