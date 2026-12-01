#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import gzip
import json
import sys
from collections import defaultdict
from pathlib import Path

import nibabel as nib
import numpy as np
from acvl_utils.cropping_and_padding.padding import pad_nd_image
from nnunetv2.imageio.nibabel_reader_writer import NibabelIOWithReorient
from nnunetv2.preprocessing.cropping.cropping import crop_to_nonzero
from scipy.ndimage import binary_dilation, find_objects, label
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from cue_sfda.config import load_config  # noqa: E402
from cue_sfda.data import CaseRecord, load_split  # noqa: E402
from cue_sfda.engine.high_only_fixed import load_pairwise_hard_partition  # noqa: E402
from cue_sfda.engine.otsu_ema_self_training import build_fixed_otsu_masks  # noqa: E402


METHODS = ("baseline", "R0", "R0-balanced", "R1", "R2", "R3", "R3-active")
SUPPORT_GROUPS = ("all", "image_only", "prompt_only", "both_supported")
FIXED_RECALLS = (0.25, 0.50, 0.75, 0.90)
CONNECTIVITY = np.ones((3, 3, 3), dtype=np.uint8)
LOCAL_DILATION_RADIUS = 5
EXPECTED_TOTALS = {
    "candidate_voxels": 368191,
    "true_candidate_voxels": 25850,
    "original_fn_voxels": 120347,
}


def _case_id(name: str) -> str:
    return name[:-7] if name.lower().endswith(".nii.gz") else Path(name).stem


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"Refusing to write empty CSV: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    fields: list[str] = []
    for row in rows:
        for field in row:
            if field not in fields:
                fields.append(field)
    opener = gzip.open if path.suffix == ".gz" else Path.open
    open_kwargs = {"mode": "wt", "newline": "", "encoding": "utf-8"}
    if path.suffix != ".gz":
        open_kwargs["mode"] = "w"
    with opener(path, **open_kwargs) as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _safe_ratio(numerator: int | float, denominator: int | float) -> float:
    return float(numerator / denominator) if denominator > 0 else float("nan")


def _classification_metrics(
    labels: np.ndarray, scores: np.ndarray
) -> tuple[float, float, str]:
    labels = np.asarray(labels, dtype=np.uint8)
    scores = np.asarray(scores, dtype=np.float64)
    finite = np.isfinite(scores)
    labels = labels[finite]
    scores = scores[finite]
    if labels.size == 0:
        return float("nan"), float("nan"), "empty"
    positive_count = int(labels.sum())
    if positive_count == labels.size:
        return float("nan"), 1.0, "all_positive"
    if positive_count == 0:
        return float("nan"), 0.0, "all_negative"
    return float(roc_auc_score(labels, scores)), float(
        average_precision_score(labels, scores)
    ), "mixed"


def _operating_points(
    labels: np.ndarray,
    scores: np.ndarray,
    total_fn_voxels: int,
) -> list[dict]:
    """Return exact score>=threshold operating points without recall interpolation."""
    labels = np.asarray(labels, dtype=np.uint8)
    scores = np.asarray(scores, dtype=np.float64)
    finite = np.isfinite(scores)
    labels = labels[finite]
    scores = scores[finite]
    if labels.size == 0:
        return []
    order = np.argsort(-scores, kind="stable")
    sorted_scores = scores[order]
    sorted_labels = labels[order].astype(np.int64, copy=False)
    last_for_threshold = np.flatnonzero(
        np.r_[sorted_scores[1:] != sorted_scores[:-1], True]
    )
    cumulative_tp = np.cumsum(sorted_labels)
    selected = last_for_threshold + 1
    tp = cumulative_tp[last_for_threshold]
    fp = selected - tp
    candidate_positives = int(labels.sum())
    rows: list[dict] = []
    for index, true_positive, false_positive in zip(
        last_for_threshold, tp, fp, strict=True
    ):
        predicted_positive = int(true_positive + false_positive)
        rows.append(
            {
                "threshold": float(sorted_scores[index]),
                "selected_voxels": predicted_positive,
                "true_positive_voxels": int(true_positive),
                "false_positive_voxels": int(false_positive),
                "precision": _safe_ratio(int(true_positive), predicted_positive),
                "candidate_recall": _safe_ratio(
                    int(true_positive), candidate_positives
                ),
                "total_fn_recovery_recall": _safe_ratio(
                    int(true_positive), int(total_fn_voxels)
                ),
            }
        )
    return rows


def _fixed_recall_point(
    operating_points: list[dict], recall_field: str, target: float
) -> tuple[float, float, float, str]:
    """Choose an attainable point: max precision, then highest threshold."""
    feasible = [
        row
        for row in operating_points
        if np.isfinite(float(row[recall_field]))
        and float(row[recall_field]) >= float(target)
    ]
    if not feasible:
        return float("nan"), float("nan"), float("nan"), "unattainable"
    best = max(
        feasible,
        key=lambda row: (float(row["precision"]), float(row["threshold"])),
    )
    return (
        float(best["precision"]),
        float(best["threshold"]),
        float(best[recall_field]),
        "attained",
    )


def _load_probability_cache(
    probability_dir: Path, case: CaseRecord
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    path = probability_dir / f"{_case_id(case.name)}.npz"
    if not path.is_file():
        raise FileNotFoundError(
            f"Multiview cache missing for {case.name}; run the P3a recovery analysis first: {path}"
        )
    with np.load(path, allow_pickle=False) as payload:
        stored_case_id = str(payload["case_id"].item())
        original = payload["original"].astype(np.float32, copy=False)
        image_views = payload["image_views"].astype(np.float32, copy=False)
        prompt_views = payload["prompt_views"].astype(np.float32, copy=False)
        metadata = json.loads(str(payload["metadata"].item()))
    expected_case_id = _case_id(case.name)
    if stored_case_id != expected_case_id or metadata.get("case_id") != expected_case_id:
        raise ValueError(
            f"Cache case ID mismatch for {case.name}: "
            f"array={stored_case_id}, metadata={metadata.get('case_id')}"
        )
    if original.ndim != 4 or original.shape[0] != 1:
        raise ValueError(f"Original cache shape must be [1,D,H,W] for {case.name}")
    original = np.squeeze(original, axis=0)
    if image_views.shape[0] != 10 or prompt_views.shape[0] != 4:
        raise ValueError(
            f"Expected 10 Image and 4 Prompt views for {case.name}, got "
            f"{image_views.shape[0]}/{prompt_views.shape[0]}"
        )
    if image_views.shape[1:] != original.shape or prompt_views.shape[1:] != original.shape:
        raise ValueError(f"Multiview spatial mismatch for {case.name}")
    for name, values in (
        ("original", original),
        ("image_views", image_views),
        ("prompt_views", prompt_views),
    ):
        if not np.isfinite(values).all():
            raise ValueError(f"Non-finite {name} probability for {case.name}")
        if float(values.min()) < 0.0 or float(values.max()) > 1.0:
            raise ValueError(f"Out-of-range {name} probability for {case.name}")
    return original, image_views, prompt_views, metadata


def _audit_source_geometry(
    case: CaseRecord,
    metadata: dict,
    probability_shape: tuple[int, ...],
    patch_size: tuple[int, int, int],
    reader,
) -> dict:
    errors: list[str] = []
    image, properties = reader.read_images([str(case.image_path)])
    cropped, _, crop_bbox = crop_to_nonzero(image.astype(np.float32, copy=False), None)
    padded, revert_slicer = pad_nd_image(
        cropped,
        patch_size,
        "constant",
        {"value": 0},
        True,
        None,
    )
    roi_shape = tuple(int(value) for value in cropped.shape[-3:])
    padded_shape = tuple(int(value) for value in padded.shape[-3:])
    roi_slicer = [
        [int(axis.start or 0), int(axis.stop)] for axis in revert_slicer[-3:]
    ]
    metadata_roi_shape = tuple(int(value) for value in metadata.get("roi_shape", ()))
    metadata_padded_shape = tuple(
        int(value) for value in metadata.get("padded_shape", ())
    )
    metadata_roi_slicer = metadata.get("roi_slicer")
    spacing = tuple(float(value) for value in properties.get("spacing", ()))
    metadata_spacing = tuple(float(value) for value in metadata.get("spacing", ()))
    if tuple(probability_shape) != roi_shape:
        errors.append(f"probability_shape={probability_shape} source_roi_shape={roi_shape}")
    if metadata_roi_shape != roi_shape:
        errors.append(f"metadata_roi_shape={metadata_roi_shape} source_roi_shape={roi_shape}")
    if metadata_padded_shape != padded_shape:
        errors.append(
            f"metadata_padded_shape={metadata_padded_shape} source_padded_shape={padded_shape}"
        )
    if metadata_roi_slicer != roi_slicer:
        errors.append(
            f"metadata_roi_slicer={metadata_roi_slicer} source_roi_slicer={roi_slicer}"
        )
    if len(spacing) != 3 or len(metadata_spacing) != 3 or not np.allclose(
        spacing, metadata_spacing, rtol=0.0, atol=1e-5
    ):
        errors.append(f"metadata_spacing={metadata_spacing} source_spacing={spacing}")
    roi_extent = tuple(stop - start for start, stop in metadata_roi_slicer or [])
    if roi_extent != roi_shape:
        errors.append(f"roi_slicer_extent={roi_extent} roi_shape={roi_shape}")
    if any(
        start < 0 or stop > padded_shape[axis] or start >= stop
        for axis, (start, stop) in enumerate(metadata_roi_slicer or [])
    ):
        errors.append("roi_slicer lies outside padded_shape")
    nibabel_stuff = properties.get("nibabel_stuff", {})
    original_affine = np.asarray(nibabel_stuff.get("original_affine"), dtype=float)
    reoriented_affine = np.asarray(nibabel_stuff.get("reoriented_affine"), dtype=float)
    if original_affine.shape != (4, 4) or reoriented_affine.shape != (4, 4):
        errors.append("source affine/orientation metadata missing")
        original_axcodes = reoriented_axcodes = "missing"
    else:
        original_axcodes = "".join(nib.aff2axcodes(original_affine))
        reoriented_axcodes = "".join(nib.aff2axcodes(reoriented_affine))
    row = {
        "case_id": case.name,
        "status": "ok" if not errors else "failed",
        "errors": " | ".join(errors),
        "source_reader_shape": json.dumps(list(image.shape[-3:])),
        "source_crop_bbox": json.dumps(
            [[int(axis[0]), int(axis[1])] for axis in crop_bbox[-3:]]
        ),
        "roi_shape": json.dumps(list(roi_shape)),
        "padded_shape": json.dumps(list(padded_shape)),
        "roi_slicer": json.dumps(roi_slicer),
        "spacing": json.dumps(list(spacing)),
        "source_original_axcodes": original_axcodes,
        "source_reoriented_axcodes": reoriented_axcodes,
        "source_original_affine": json.dumps(original_affine.tolist()),
        "source_reoriented_affine": json.dumps(reoriented_affine.tolist()),
    }
    if errors:
        raise ValueError(f"Cache/source geometry audit failed for {case.name}: {row['errors']}")
    return row


def _load_p3a_mask(
    mask_dir: Path, case: CaseRecord, source_metadata: dict | None = None
) -> np.ndarray:
    path = mask_dir / f"{_case_id(case.name)}.npz"
    with np.load(path, allow_pickle=False) as payload:
        mask = payload["mask"].astype(bool, copy=False)
        metadata = json.loads(str(payload["metadata"].item()))
    if metadata.get("variant") != "P3a":
        raise ValueError(f"Expected a P3a reliability mask for {case.name}")
    if metadata.get("case_id") not in {case.name, _case_id(case.name)}:
        raise ValueError(f"P3a mask case ID mismatch for {case.name}")
    padded_shape = tuple(int(value) for value in metadata.get("padded_shape", ()))
    if mask.shape != (1, *padded_shape):
        raise ValueError(f"P3a padded mask geometry mismatch for {case.name}")
    if source_metadata is not None:
        for field in ("roi_shape", "padded_shape", "roi_slicer", "spacing"):
            if metadata.get(field) != source_metadata.get(field):
                raise ValueError(
                    f"P3a/source metadata mismatch for {case.name}: {field}"
                )
    roi = tuple(
        slice(int(bounds[0]), int(bounds[1])) for bounds in metadata["roi_slicer"]
    )
    return mask[(0, *roi)]


def _load_gt(reader, case: CaseRecord, gt_dir: Path) -> np.ndarray:
    image, _ = reader.read_images([str(case.image_path)])
    label_image, _ = reader.read_seg(str(gt_dir / case.name))
    _, cropped, _ = crop_to_nonzero(
        image.astype(np.float32, copy=False), label_image
    )
    return np.squeeze(cropped) > 0


def _expanded_slice(component_slice: tuple[slice, ...], shape: tuple[int, ...]) -> tuple[slice, ...]:
    return tuple(
        slice(
            max(0, int(axis_slice.start) - LOCAL_DILATION_RADIUS),
            min(int(size), int(axis_slice.stop) + LOCAL_DILATION_RADIUS),
        )
        for axis_slice, size in zip(component_slice, shape, strict=True)
    )


def _cosine_diversity(evidence: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    evidence64 = evidence.astype(np.float64, copy=False)
    norms = np.linalg.norm(evidence64, axis=1)
    similarities = np.zeros((evidence.shape[0], evidence.shape[0]), dtype=np.float64)
    nonzero = norms > 0.0
    valid_indices = np.flatnonzero(nonzero)
    if valid_indices.size:
        normalized = evidence64[valid_indices] / norms[valid_indices, None]
        block = normalized @ normalized.T
        similarities[np.ix_(valid_indices, valid_indices)] = np.clip(block, 0.0, 1.0)
    np.fill_diagonal(similarities, 0.0)
    diversity = 1.0 / (1.0 + similarities.sum(axis=1))
    return diversity.astype(np.float32), similarities.astype(np.float32)


def _view_quality(labels: np.ndarray, probability: np.ndarray) -> tuple[float, float, float]:
    supported = probability >= 0.5
    precision = _safe_ratio(int((supported & labels).sum()), int(supported.sum()))
    auroc, auprc, _ = _classification_metrics(labels, probability)
    return precision, auroc, auprc


def _reference_values(
    views: np.ndarray,
    local: np.ndarray,
    case_reference_count: int,
) -> tuple[np.ndarray | None, str, int]:
    local_count = int(local.sum())
    if local_count > 0:
        return views[:, local].mean(axis=1), "local", local_count
    if case_reference_count > 0:
        return None, "case", case_reference_count
    return None, "missing", 0


def _analyze_case(
    case: CaseRecord,
    probability_dir: Path,
    mask_dir: Path,
    gt_dir: Path,
    reader,
    quality_group: str,
) -> tuple[list[dict], list[dict], list[dict], dict[tuple[str, str], tuple[np.ndarray, np.ndarray]]]:
    original_probability, image_views, prompt_views, _ = _load_probability_cache(
        probability_dir, case
    )
    views = np.concatenate((image_views, prompt_views), axis=0)
    view_names = [f"image_{index:02d}" for index in range(10)] + [
        f"prompt_{index:02d}" for index in range(4)
    ]
    view_types = ["image"] * 10 + ["prompt"] * 4
    original = original_probability >= 0.5
    image_union = (image_views >= 0.5).any(axis=0)
    prompt_union = (prompt_views >= 0.5).any(axis=0)
    all_union = original | image_union | prompt_union
    candidate = all_union & ~original
    p3a_mask = _load_p3a_mask(mask_dir, case)
    ground_truth = _load_gt(reader, case, gt_dir)
    if p3a_mask.shape != original.shape or ground_truth.shape != original.shape:
        raise ValueError(f"ROI mismatch for {case.name}")

    reliable_foreground = p3a_mask & original & ~candidate
    reliable_background = p3a_mask & ~original & ~candidate
    case_reliable_fg_count = int(reliable_foreground.sum())
    case_reliable_bg_count = int(reliable_background.sum())
    component_labels, component_count = label(all_union, structure=CONNECTIVITY)
    component_slices = find_objects(component_labels)
    score_volumes = {
        method: np.full(original.shape, np.nan, dtype=np.float32) for method in METHODS
    }
    score_volumes["baseline"][candidate] = original_probability[candidate]
    region_rows: list[dict] = []
    view_rows: list[dict] = []

    for component_index, component_slice in enumerate(component_slices, start=1):
        if component_slice is None:
            continue
        component_local = component_labels[component_slice] == component_index
        candidate_local = candidate[component_slice] & component_local
        candidate_count = int(candidate_local.sum())
        if candidate_count == 0:
            continue
        expanded = _expanded_slice(component_slice, original.shape)
        component_in_expanded = component_labels[expanded] == component_index
        local_neighborhood = binary_dilation(
            component_in_expanded,
            structure=CONNECTIVITY,
            iterations=LOCAL_DILATION_RADIUS,
        )
        local_reliable_fg = local_neighborhood & reliable_foreground[expanded]
        local_reliable_bg = local_neighborhood & reliable_background[expanded]
        r_fg, fg_scope, fg_reference_count = _reference_values(
            views[(slice(None), *expanded)],
            local_reliable_fg,
            case_reliable_fg_count,
        )
        if fg_scope == "case":
            r_fg = views[:, reliable_foreground].mean(axis=1)
        r_bg_inverse, bg_scope, bg_reference_count = _reference_values(
            1.0 - views[(slice(None), *expanded)],
            local_reliable_bg,
            case_reliable_bg_count,
        )
        if bg_scope == "case":
            r_bg_inverse = (1.0 - views[:, reliable_background]).mean(axis=1)
        reliability_available = r_fg is not None and r_bg_inverse is not None
        if reliability_available:
            denominator = r_fg + r_bg_inverse
            reliability = np.divide(
                2.0 * r_fg * r_bg_inverse,
                denominator,
                out=np.zeros_like(denominator, dtype=np.float32),
                where=denominator > 0,
            ).astype(np.float32)
        else:
            reliability = np.full(14, np.nan, dtype=np.float32)
        reliability_zero_sum_fallback = bool(
            reliability_available and float(reliability.sum()) <= 0.0
        )
        scoring_reliability = (
            reliability
            if reliability_available and not reliability_zero_sum_fallback
            else np.ones(14, dtype=np.float32)
        )

        candidate_indices = np.where(candidate_local)
        component_view_probability = views[
            (slice(None),) + tuple(axis + int(component_slice[dim].start) for dim, axis in enumerate(candidate_indices))
        ]
        evidence = np.maximum(2.0 * component_view_probability - 1.0, 0.0)
        diversity, _ = _cosine_diversity(evidence)
        r0_weights = np.full(14, 1.0 / 14.0, dtype=np.float32)
        r1_denominator = float(scoring_reliability.sum())
        r1_weights = scoring_reliability / max(r1_denominator, 1e-12)
        r2_weights = diversity / max(float(diversity.sum()), 1e-12)
        combined = scoring_reliability * diversity
        r3_weights = combined / max(float(combined.sum()), 1e-12)
        region_scores = {
            "R0": (r0_weights[:, None] * evidence).sum(axis=0),
            "R1": (r1_weights[:, None] * evidence).sum(axis=0),
            "R2": (r2_weights[:, None] * evidence).sum(axis=0),
            "R3": (r3_weights[:, None] * evidence).sum(axis=0),
        }
        global_candidate_indices = tuple(
            axis + int(component_slice[dim].start)
            for dim, axis in enumerate(candidate_indices)
        )
        for method, scores in region_scores.items():
            score_volumes[method][global_candidate_indices] = scores.astype(np.float32)

        region_labels = ground_truth[global_candidate_indices]
        true_count = int(region_labels.sum())
        component_bbox = [
            [int(axis_slice.start), int(axis_slice.stop)]
            for axis_slice in component_slice
        ]
        expanded_bbox = [
            [int(axis_slice.start), int(axis_slice.stop)] for axis_slice in expanded
        ]
        region_row: dict[str, float | int | str] = {
            "case_id": case.name,
            "quality_group": quality_group,
            "component_id": component_index,
            "component_voxels": int(component_local.sum()),
            "candidate_voxels": candidate_count,
            "true_candidate_voxels": true_count,
            "true_candidate_precision": _safe_ratio(true_count, candidate_count),
            "component_bbox_start_stop": json.dumps(component_bbox),
            "expanded_bbox_start_stop": json.dumps(expanded_bbox),
            "local_neighborhood_voxels": int(local_neighborhood.sum()),
            "fg_reference_scope": fg_scope,
            "bg_reference_scope": bg_scope,
            "fg_reference_voxels": fg_reference_count,
            "bg_reference_voxels": bg_reference_count,
            "reliability_available": int(reliability_available),
            "reliability_neutral_fallback": int(
                not reliability_available or reliability_zero_sum_fallback
            ),
            "reliability_missing_reference_fallback": int(not reliability_available),
            "reliability_zero_sum_fallback": int(reliability_zero_sum_fallback),
            "local_rule": "26-connectivity component dilated by 5 voxels; candidate C excluded",
        }
        for method in METHODS:
            region_scores_for_method = (
                original_probability[global_candidate_indices]
                if method == "baseline"
                else region_scores[method]
            )
            auroc, auprc, status = _safe_auc(region_labels, region_scores_for_method)
            region_row[f"{method}_auroc"] = auroc
            region_row[f"{method}_auprc"] = auprc
            region_row[f"{method}_metric_status"] = status
        region_rows.append(region_row)

        for view_index, (view_name, view_type) in enumerate(
            zip(view_names, view_types, strict=True)
        ):
            view_precision, view_auroc, view_auprc = _view_quality(
                region_labels, component_view_probability[view_index]
            )
            view_rows.append(
                {
                    "case_id": case.name,
                    "quality_group": quality_group,
                    "component_id": component_index,
                    "view_index": view_index,
                    "view_name": view_name,
                    "view_type": view_type,
                    "candidate_voxels": candidate_count,
                    "true_candidate_voxels": true_count,
                    "region_true_candidate_precision": _safe_ratio(
                        true_count, candidate_count
                    ),
                    "r_fg": float("nan") if r_fg is None else float(r_fg[view_index]),
                    "r_bg": (
                        float("nan")
                        if r_bg_inverse is None
                        else float(r_bg_inverse[view_index])
                    ),
                    "reliability": float(reliability[view_index]),
                    "diversity": float(diversity[view_index]),
                    "R0_weight": float(r0_weights[view_index]),
                    "R1_weight": float(r1_weights[view_index]),
                    "R2_weight": float(r2_weights[view_index]),
                    "R3_weight": float(r3_weights[view_index]),
                    "positive_support_voxels": int(
                        (component_view_probability[view_index] >= 0.5).sum()
                    ),
                    "true_support_precision": view_precision,
                    "true_support_auroc": view_auroc,
                    "true_support_auprc": view_auprc,
                    "reliability_available": int(reliability_available),
                    "reliability_neutral_fallback": int(
                        not reliability_available or reliability_zero_sum_fallback
                    ),
                    "reliability_missing_reference_fallback": int(
                        not reliability_available
                    ),
                    "reliability_zero_sum_fallback": int(
                        reliability_zero_sum_fallback
                    ),
                    "fg_reference_scope": fg_scope,
                    "bg_reference_scope": bg_scope,
                }
            )

    if candidate.any():
        for method in METHODS:
            if not np.isfinite(score_volumes[method][candidate]).all():
                raise RuntimeError(f"Unassigned candidate scores for {case.name} method={method}")
    support_masks = {
        "all": candidate,
        "image_only": candidate & image_union & ~prompt_union,
        "prompt_only": candidate & prompt_union & ~image_union,
        "both_supported": candidate & image_union & prompt_union,
    }
    case_rows: list[dict] = []
    pooled: dict[tuple[str, str], tuple[np.ndarray, np.ndarray]] = {}
    for support_group, support_mask in support_masks.items():
        labels = ground_truth[support_mask].astype(np.uint8)
        for method in METHODS:
            scores = score_volumes[method][support_mask]
            auroc, auprc, status = _safe_auc(labels, scores)
            curve = _precision_on_grid(labels, scores)
            row: dict[str, float | int | str] = {
                "case_id": case.name,
                "quality_group": quality_group,
                "support_group": support_group,
                "method": method,
                "candidate_voxels": int(labels.size),
                "true_candidate_voxels": int(labels.sum()),
                "true_candidate_precision": _safe_ratio(int(labels.sum()), int(labels.size)),
                "auroc": auroc,
                "auprc": auprc,
                "metric_status": status,
                "component_count": component_count,
                "reliability_fallback_components": sum(
                    int(row["reliability_neutral_fallback"]) for row in region_rows
                ),
            }
            for target_recall in FIXED_RECALLS:
                row[f"precision_at_recall_{target_recall:.2f}"] = (
                    float("nan")
                    if curve is None
                    else float(np.interp(target_recall, RECALL_GRID, curve))
                )
            case_rows.append(row)
            pooled[(support_group, method)] = (labels, scores)
    return case_rows, region_rows, view_rows, pooled


def _fusion_weights(
    evidence: np.ndarray,
    reliability: np.ndarray,
    diversity: np.ndarray,
) -> tuple[dict[str, np.ndarray], dict[str, float | int | str]]:
    """Construct the unchanged RDF weights plus the two requested controls."""
    view_count = int(evidence.shape[0])
    if evidence.ndim != 2 or view_count != 14:
        raise ValueError("RDF evidence must have shape [14, candidate_voxels]")
    reliability = np.asarray(reliability, dtype=np.float32)
    diversity = np.asarray(diversity, dtype=np.float32)
    if reliability.shape != (14,) or diversity.shape != (14,):
        raise ValueError("Reliability and Diversity must each contain 14 views")
    reliability_sum = float(reliability.sum())
    reliability_zero_sum_fallback = reliability_sum <= 0.0
    scoring_reliability = (
        np.ones(14, dtype=np.float32)
        if reliability_zero_sum_fallback
        else reliability
    )
    reliability_sum = float(scoring_reliability.sum())

    r0 = np.full(14, 1.0 / 14.0, dtype=np.float32)
    r0_balanced = np.concatenate(
        (
            np.full(10, 0.5 / 10.0, dtype=np.float32),
            np.full(4, 0.5 / 4.0, dtype=np.float32),
        )
    )
    r1 = scoring_reliability / reliability_sum
    diversity_sum = float(diversity.sum())
    r2 = (
        diversity / diversity_sum
        if diversity_sum > 0.0
        else r0.copy()
    )
    combined = scoring_reliability * diversity
    combined_sum = float(combined.sum())
    r3 = combined / combined_sum if combined_sum > 0.0 else r0.copy()

    active = np.any(evidence > 0.0, axis=1)
    active_count = int(active.sum())
    active_combined = combined * active.astype(np.float32)
    active_denominator = float(active_combined.sum())
    active_reliability = float(scoring_reliability[active].sum())
    reliability_coverage = (
        active_reliability / reliability_sum if reliability_sum > 0.0 else 0.0
    )
    r3_active = np.zeros(14, dtype=np.float32)
    if active_count == 0:
        active_status = "empty_active_set"
        reliability_coverage = 0.0
    elif active_denominator <= 0.0 or reliability_sum <= 0.0:
        active_status = "zero_active_denominator"
    else:
        r3_active = (
            active_combined / active_denominator * reliability_coverage
        ).astype(np.float32)
        active_status = "ok"
    return {
        "R0": r0,
        "R0-balanced": r0_balanced,
        "R1": r1.astype(np.float32),
        "R2": r2.astype(np.float32),
        "R3": r3.astype(np.float32),
        "R3-active": r3_active,
    }, {
        "active_view_count": active_count,
        "active_reliability_coverage": reliability_coverage,
        "active_weight_denominator": active_denominator,
        "r3_active_status": active_status,
        "fusion_reliability_zero_sum_fallback": int(
            reliability_zero_sum_fallback
        ),
    }


def _generate_case_scores(
    case: CaseRecord,
    probability_dir: Path,
    mask_dir: Path,
    reader,
    patch_size: tuple[int, int, int],
    quality_group: str,
) -> tuple[dict, dict]:
    """Generate every RDF score without loading or touching GT."""
    original_probability, image_views, prompt_views, metadata = (
        _load_probability_cache(probability_dir, case)
    )
    audit_row = _audit_source_geometry(
        case, metadata, original_probability.shape, patch_size, reader
    )
    views = np.concatenate((image_views, prompt_views), axis=0)
    view_names = [f"image_{index:02d}" for index in range(10)] + [
        f"prompt_{index:02d}" for index in range(4)
    ]
    view_types = ["image"] * 10 + ["prompt"] * 4
    original = original_probability >= 0.5
    image_union = (image_views >= 0.5).any(axis=0)
    prompt_union = (prompt_views >= 0.5).any(axis=0)
    all_union = original | image_union | prompt_union
    candidate = all_union & ~original
    candidate_flat = np.flatnonzero(candidate.ravel())
    image_candidate = image_union.ravel()[candidate_flat]
    prompt_candidate = prompt_union.ravel()[candidate_flat]
    support_code = (
        image_candidate.astype(np.uint8)
        + 2 * prompt_candidate.astype(np.uint8)
    )
    if not np.isin(support_code, (1, 2, 3)).all():
        raise RuntimeError(f"Invalid candidate support partition for {case.name}")

    p3a_mask = _load_p3a_mask(mask_dir, case, metadata)
    if p3a_mask.shape != original.shape:
        raise ValueError(f"P3a/source ROI mismatch for {case.name}")
    reliable_foreground = p3a_mask & original & ~candidate
    reliable_background = p3a_mask & ~original & ~candidate
    case_reliable_fg_count = int(reliable_foreground.sum())
    case_reliable_bg_count = int(reliable_background.sum())
    component_labels, component_count = label(all_union, structure=CONNECTIVITY)
    component_slices = find_objects(component_labels)
    scores = {
        method: np.full(candidate_flat.size, np.nan, dtype=np.float32)
        for method in METHODS
    }
    scores["baseline"] = original_probability.ravel()[candidate_flat].astype(
        np.float32, copy=True
    )
    regions: list[dict] = []

    for component_index, component_slice in enumerate(component_slices, start=1):
        if component_slice is None:
            continue
        component_local = component_labels[component_slice] == component_index
        candidate_local = candidate[component_slice] & component_local
        candidate_count = int(candidate_local.sum())
        if candidate_count == 0:
            continue
        expanded = _expanded_slice(component_slice, original.shape)
        component_in_expanded = component_labels[expanded] == component_index
        local_neighborhood = binary_dilation(
            component_in_expanded,
            structure=CONNECTIVITY,
            iterations=LOCAL_DILATION_RADIUS,
        )
        local_reliable_fg = local_neighborhood & reliable_foreground[expanded]
        local_reliable_bg = local_neighborhood & reliable_background[expanded]
        r_fg, fg_scope, fg_reference_count = _reference_values(
            views[(slice(None), *expanded)],
            local_reliable_fg,
            case_reliable_fg_count,
        )
        if fg_scope == "case":
            r_fg = views[:, reliable_foreground].mean(axis=1)
        r_bg, bg_scope, bg_reference_count = _reference_values(
            1.0 - views[(slice(None), *expanded)],
            local_reliable_bg,
            case_reliable_bg_count,
        )
        if bg_scope == "case":
            r_bg = (1.0 - views[:, reliable_background]).mean(axis=1)
        reliability_available = r_fg is not None and r_bg is not None
        if reliability_available:
            denominator = r_fg + r_bg
            reliability = np.divide(
                2.0 * r_fg * r_bg,
                denominator,
                out=np.zeros_like(denominator, dtype=np.float32),
                where=denominator > 0,
            ).astype(np.float32)
        else:
            reliability = np.full(14, np.nan, dtype=np.float32)
        missing_reference_fallback = not reliability_available
        raw_reliability_zero_sum = bool(
            reliability_available and float(reliability.sum()) <= 0.0
        )
        scoring_reliability = (
            reliability
            if reliability_available and not raw_reliability_zero_sum
            else np.ones(14, dtype=np.float32)
        )

        candidate_indices = np.where(candidate_local)
        global_candidate_indices = tuple(
            axis + int(component_slice[dim].start)
            for dim, axis in enumerate(candidate_indices)
        )
        global_candidate_flat = np.ravel_multi_index(
            global_candidate_indices, original.shape
        )
        candidate_positions = np.searchsorted(candidate_flat, global_candidate_flat)
        if not np.array_equal(candidate_flat[candidate_positions], global_candidate_flat):
            raise RuntimeError(f"Candidate indexing mismatch for {case.name}")
        component_view_probability = views[
            (slice(None),) + global_candidate_indices
        ]
        if component_view_probability.shape != (14, candidate_count):
            raise RuntimeError(f"View/candidate shape mismatch for {case.name}")
        evidence = np.maximum(2.0 * component_view_probability - 1.0, 0.0)
        diversity, _ = _cosine_diversity(evidence)
        weights, fusion_diagnostics = _fusion_weights(
            evidence, scoring_reliability, diversity
        )
        for method, method_weights in weights.items():
            scores[method][candidate_positions] = (
                method_weights[:, None] * evidence
            ).sum(axis=0)

        if not reliability_available:
            reference_mode = "unestimable"
        elif fg_scope == "local" and bg_scope == "local":
            reference_mode = "local"
        else:
            reference_mode = "case_fallback"
        component_bbox = [
            [int(axis.start), int(axis.stop)] for axis in component_slice
        ]
        expanded_bbox = [[int(axis.start), int(axis.stop)] for axis in expanded]
        region_row: dict[str, float | int | str] = {
            "case_id": case.name,
            "quality_group": quality_group,
            "component_id": component_index,
            "component_voxels": int(component_local.sum()),
            "candidate_voxels": candidate_count,
            "component_bbox_start_stop": json.dumps(component_bbox),
            "expanded_bbox_start_stop": json.dumps(expanded_bbox),
            "local_neighborhood_voxels": int(local_neighborhood.sum()),
            "fg_reference_scope": fg_scope,
            "bg_reference_scope": bg_scope,
            "reference_mode": reference_mode,
            "fg_reference_voxels": fg_reference_count,
            "bg_reference_voxels": bg_reference_count,
            "reliability_available": int(reliability_available),
            "reliability_neutral_fallback": int(
                missing_reference_fallback or raw_reliability_zero_sum
            ),
            "reliability_missing_reference_fallback": int(
                missing_reference_fallback
            ),
            "reliability_zero_sum_fallback": int(raw_reliability_zero_sum),
            "r_bg_std_14_views": (
                float("nan") if r_bg is None else float(np.std(r_bg, ddof=0))
            ),
            "local_rule": "26-connectivity component dilated by 5 voxels; candidate C excluded",
            **fusion_diagnostics,
        }
        view_rows_base: list[dict] = []
        for view_index, (view_name, view_type) in enumerate(
            zip(view_names, view_types, strict=True)
        ):
            view_rows_base.append(
                {
                    "case_id": case.name,
                    "quality_group": quality_group,
                    "component_id": component_index,
                    "view_index": view_index,
                    "view_name": view_name,
                    "view_type": view_type,
                    "candidate_voxels": candidate_count,
                    "r_fg": (
                        float("nan") if r_fg is None else float(r_fg[view_index])
                    ),
                    "r_bg": (
                        float("nan") if r_bg is None else float(r_bg[view_index])
                    ),
                    "reliability": float(reliability[view_index]),
                    "diversity": float(diversity[view_index]),
                    **{
                        f"{method}_weight": float(method_weights[view_index])
                        for method, method_weights in weights.items()
                    },
                    "positive_support_voxels": int(
                        (component_view_probability[view_index] >= 0.5).sum()
                    ),
                    "reliability_available": int(reliability_available),
                    "reliability_neutral_fallback": int(
                        missing_reference_fallback or raw_reliability_zero_sum
                    ),
                    "fg_reference_scope": fg_scope,
                    "bg_reference_scope": bg_scope,
                    "reference_mode": reference_mode,
                    **fusion_diagnostics,
                }
            )
        regions.append(
            {
                "row": region_row,
                "view_rows": view_rows_base,
                "candidate_flat": global_candidate_flat.astype(np.int64),
                "view_probability": component_view_probability.astype(
                    np.float32, copy=True
                ),
            }
        )

    for method in METHODS:
        if not np.isfinite(scores[method]).all():
            raise RuntimeError(f"Unassigned candidate scores for {case.name}: {method}")
    return {
        "case": case,
        "quality_group": quality_group,
        "shape": original.shape,
        "candidate_flat": candidate_flat.astype(np.int64),
        "support_code": support_code,
        "scores": scores,
        "regions": regions,
        "component_count": int(component_count),
    }, audit_row


def _load_gt_with_audit(
    reader,
    case: CaseRecord,
    gt_dir: Path,
    expected_roi_shape: tuple[int, ...],
) -> tuple[np.ndarray, dict]:
    gt_path = gt_dir / case.name
    source_nifti = nib.load(str(case.image_path))
    gt_nifti = nib.load(str(gt_path))
    errors: list[str] = []
    if tuple(source_nifti.shape[:3]) != tuple(gt_nifti.shape[:3]):
        errors.append(
            f"raw_shape source={source_nifti.shape[:3]} gt={gt_nifti.shape[:3]}"
        )
    if not np.allclose(source_nifti.affine, gt_nifti.affine, rtol=0.0, atol=1e-4):
        errors.append("source/GT affine mismatch")
    source_axcodes = "".join(nib.aff2axcodes(source_nifti.affine))
    gt_axcodes = "".join(nib.aff2axcodes(gt_nifti.affine))
    if source_axcodes != gt_axcodes:
        errors.append(f"orientation source={source_axcodes} gt={gt_axcodes}")
    image, image_properties = reader.read_images([str(case.image_path)])
    label_image, label_properties = reader.read_seg(str(gt_path))
    _, cropped, crop_bbox = crop_to_nonzero(
        image.astype(np.float32, copy=False), label_image
    )
    ground_truth = np.squeeze(cropped) > 0
    if ground_truth.shape != tuple(expected_roi_shape):
        errors.append(
            f"GT ROI shape={ground_truth.shape} expected={expected_roi_shape}"
        )
    source_spacing = tuple(float(value) for value in image_properties.get("spacing", ()))
    gt_spacing = tuple(float(value) for value in label_properties.get("spacing", ()))
    if len(source_spacing) != 3 or len(gt_spacing) != 3 or not np.allclose(
        source_spacing, gt_spacing, rtol=0.0, atol=1e-5
    ):
        errors.append(f"spacing source={source_spacing} gt={gt_spacing}")
    audit = {
        "gt_status": "ok" if not errors else "failed",
        "gt_errors": " | ".join(errors),
        "source_raw_shape": json.dumps(list(source_nifti.shape[:3])),
        "gt_raw_shape": json.dumps(list(gt_nifti.shape[:3])),
        "source_raw_axcodes": source_axcodes,
        "gt_raw_axcodes": gt_axcodes,
        "source_gt_affine_aligned": int(
            np.allclose(source_nifti.affine, gt_nifti.affine, rtol=0.0, atol=1e-4)
        ),
        "gt_crop_bbox": json.dumps(
            [[int(axis[0]), int(axis[1])] for axis in crop_bbox[-3:]]
        ),
    }
    if errors:
        raise ValueError(f"GT spatial audit failed for {case.name}: {audit['gt_errors']}")
    return ground_truth, audit


def _within_region_correlations(view_rows: list[dict]) -> list[dict]:
    predictors = (
        "reliability",
        "diversity",
        "R0_weight",
        "R0-balanced_weight",
        "R1_weight",
        "R2_weight",
        "R3_weight",
        "R3-active_weight",
    )
    result: list[dict] = []
    target = np.asarray(
        [float(row["true_support_precision"]) for row in view_rows], dtype=float
    )
    for predictor in predictors:
        values = np.asarray([float(row[predictor]) for row in view_rows], dtype=float)
        finite = np.isfinite(values) & np.isfinite(target)
        valid_count = int(finite.sum())
        if (
            valid_count < 3
            or np.unique(values[finite]).size < 2
            or np.unique(target[finite]).size < 2
        ):
            correlation = float("nan")
            status = "insufficient_variation"
        else:
            correlation = float(spearmanr(values[finite], target[finite]).statistic)
            status = "ok" if np.isfinite(correlation) else "undefined"
        result.append(
            {
                "case_id": view_rows[0]["case_id"],
                "component_id": view_rows[0]["component_id"],
                "predictor": predictor,
                "valid_view_count": valid_count,
                "spearman": correlation,
                "status": status,
            }
        )
    return result


def _evaluate_case_generation(
    generation: dict,
    probability_dir: Path,
    gt_dir: Path,
    reader,
) -> tuple[
    list[dict],
    list[dict],
    list[dict],
    list[dict],
    dict[tuple[str, str], tuple[np.ndarray, np.ndarray, int]],
    dict,
    dict,
]:
    case = generation["case"]
    ground_truth, gt_audit = _load_gt_with_audit(
        reader, case, gt_dir, generation["shape"]
    )
    with np.load(
        probability_dir / f"{_case_id(case.name)}.npz", allow_pickle=False
    ) as payload:
        original_probability = np.squeeze(
            payload["original"].astype(np.float32, copy=False), axis=0
        )
    original_prediction = original_probability >= 0.5
    original_fn_voxels = int((~original_prediction & ground_truth).sum())
    candidate_flat = generation["candidate_flat"]
    candidate_labels = ground_truth.ravel()[candidate_flat].astype(np.uint8)
    candidate_audit = {
        "case_id": case.name,
        "candidate_voxels": int(candidate_flat.size),
        "true_candidate_voxels": int(candidate_labels.sum()),
        "original_fn_voxels": original_fn_voxels,
    }

    region_rows: list[dict] = []
    view_rows: list[dict] = []
    within_rows: list[dict] = []
    for region in generation["regions"]:
        region_labels = ground_truth.ravel()[region["candidate_flat"]].astype(np.uint8)
        row = dict(region["row"])
        true_count = int(region_labels.sum())
        row.update(
            {
                "true_candidate_voxels": true_count,
                "true_candidate_precision": _safe_ratio(
                    true_count, int(region_labels.size)
                ),
            }
        )
        positions = np.searchsorted(candidate_flat, region["candidate_flat"])
        for method in METHODS:
            auroc, ap, class_status = _classification_metrics(
                region_labels, generation["scores"][method][positions]
            )
            row[f"{method}_auroc"] = auroc
            row[f"{method}_ap"] = ap
            row[f"{method}_class_status"] = class_status
        region_rows.append(row)

        evaluated_view_rows: list[dict] = []
        for view_index, base in enumerate(region["view_rows"]):
            view_probability = region["view_probability"][view_index]
            view_precision, view_auroc, view_ap = _view_quality(
                region_labels.astype(bool), view_probability
            )
            view_row = dict(base)
            view_row.update(
                {
                    "true_candidate_voxels": true_count,
                    "region_true_candidate_precision": _safe_ratio(
                        true_count, int(region_labels.size)
                    ),
                    "true_support_precision": view_precision,
                    "true_support_auroc": view_auroc,
                    "true_support_ap": view_ap,
                }
            )
            evaluated_view_rows.append(view_row)
        view_rows.extend(evaluated_view_rows)
        within_rows.extend(_within_region_correlations(evaluated_view_rows))

    support_masks = {
        "all": np.ones(candidate_flat.size, dtype=bool),
        "image_only": generation["support_code"] == 1,
        "prompt_only": generation["support_code"] == 2,
        "both_supported": generation["support_code"] == 3,
    }
    case_rows: list[dict] = []
    pooled: dict[tuple[str, str], tuple[np.ndarray, np.ndarray, int]] = {}
    for support_group, support_mask in support_masks.items():
        labels = candidate_labels[support_mask]
        for method in METHODS:
            method_scores = generation["scores"][method][support_mask]
            auroc, ap, class_status = _classification_metrics(labels, method_scores)
            points = _operating_points(labels, method_scores, original_fn_voxels)
            row: dict[str, float | int | str] = {
                "case_id": case.name,
                "quality_group": generation["quality_group"],
                "support_group": support_group,
                "method": method,
                "candidate_voxels": int(labels.size),
                "true_candidate_voxels": int(labels.sum()),
                "original_fn_voxels": original_fn_voxels,
                "true_candidate_precision": _safe_ratio(
                    int(labels.sum()), int(labels.size)
                ),
                "maximum_total_fn_recovery_recall": _safe_ratio(
                    int(labels.sum()), original_fn_voxels
                ),
                "auroc": auroc,
                "ap": ap,
                "class_status": class_status,
                "component_count": generation["component_count"],
                "reliability_fallback_components": sum(
                    int(region["row"]["reliability_neutral_fallback"])
                    for region in generation["regions"]
                ),
            }
            for target in FIXED_RECALLS:
                for recall_field, prefix in (
                    ("candidate_recall", "candidate_recall"),
                    ("total_fn_recovery_recall", "total_fn_recovery_recall"),
                ):
                    precision, threshold, achieved, status = _fixed_recall_point(
                        points, recall_field, target
                    )
                    row[f"precision_at_{prefix}_{target:.2f}"] = precision
                    row[f"threshold_at_{prefix}_{target:.2f}"] = threshold
                    row[f"achieved_{prefix}_{target:.2f}"] = achieved
                    row[f"{prefix}_{target:.2f}_status"] = status
            case_rows.append(row)
            pooled[(support_group, method)] = (
                labels,
                method_scores,
                original_fn_voxels,
            )
    return (
        case_rows,
        region_rows,
        view_rows,
        within_rows,
        pooled,
        candidate_audit,
        gt_audit,
    )


def _finite_mean(values: list[float]) -> float:
    finite = [value for value in values if np.isfinite(value)]
    return float(np.mean(finite)) if finite else float("nan")


def _aggregate_metrics(
    case_rows: list[dict],
    pooled_lists: dict[tuple[str, str], list[tuple[np.ndarray, np.ndarray]]],
) -> tuple[list[dict], list[dict]]:
    summary_rows: list[dict] = []
    curve_rows: list[dict] = []
    for support_group in SUPPORT_GROUPS:
        for method in METHODS:
            selected = [
                row
                for row in case_rows
                if row["support_group"] == support_group and row["method"] == method
            ]
            valid_auc = [float(row["auroc"]) for row in selected]
            valid_ap = [float(row["auprc"]) for row in selected]
            macro_curves = []
            for labels, scores in pooled_lists[(support_group, method)]:
                curve = _precision_on_grid(labels, scores)
                if curve is not None:
                    macro_curves.append(curve)
            macro_curve = (
                np.mean(np.stack(macro_curves), axis=0)
                if macro_curves
                else np.full_like(RECALL_GRID, np.nan)
            )
            labels = np.concatenate(
                [pair[0] for pair in pooled_lists[(support_group, method)]], axis=0
            )
            scores = np.concatenate(
                [pair[1] for pair in pooled_lists[(support_group, method)]], axis=0
            )
            micro_auc, micro_ap, micro_status = _safe_auc(labels, scores)
            micro_curve = _precision_on_grid(labels, scores)
            if micro_curve is None:
                micro_curve = np.full_like(RECALL_GRID, np.nan)
            for aggregation, auroc, auprc, curve, valid_count in (
                (
                    "case_macro",
                    _finite_mean(valid_auc),
                    _finite_mean(valid_ap),
                    macro_curve,
                    len(macro_curves),
                ),
                ("voxel_micro", micro_auc, micro_ap, micro_curve, int(micro_status == "ok")),
            ):
                row: dict[str, float | int | str] = {
                    "support_group": support_group,
                    "method": method,
                    "aggregation": aggregation,
                    "auroc": auroc,
                    "auprc": auprc,
                    "candidate_voxels": int(labels.size),
                    "positive_voxels": int(labels.sum()),
                    "case_count": len(selected),
                    "valid_case_count": valid_count,
                    "zero_or_single_class_case_count": len(selected) - len(macro_curves),
                }
                for target_recall in FIXED_RECALLS:
                    row[f"precision_at_recall_{target_recall:.2f}"] = float(
                        np.interp(target_recall, RECALL_GRID, curve)
                    )
                summary_rows.append(row)
                for recall_value, precision_value in zip(
                    RECALL_GRID, curve, strict=True
                ):
                    curve_rows.append(
                        {
                            "support_group": support_group,
                            "method": method,
                            "aggregation": aggregation,
                            "recall": float(recall_value),
                            "precision": float(precision_value),
                        }
                    )
    return summary_rows, curve_rows


def _aggregate_metrics_v2(
    case_rows: list[dict],
    pooled_lists: dict[
        tuple[str, str], list[tuple[np.ndarray, np.ndarray, int]]
    ],
    operating_point_path: Path,
) -> tuple[list[dict], list[dict]]:
    summary_rows: list[dict] = []
    plot_operating_point_rows: list[dict] = []
    operating_point_path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "support_group",
        "method",
        "aggregation",
        "class_status",
        "threshold",
        "selected_voxels",
        "true_positive_voxels",
        "false_positive_voxels",
        "precision",
        "candidate_recall",
        "total_fn_recovery_recall",
    ]
    with gzip.open(
        operating_point_path, "wt", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for support_group in SUPPORT_GROUPS:
            for method in METHODS:
                selected = [
                    row
                    for row in case_rows
                    if row["support_group"] == support_group
                    and row["method"] == method
                ]
                class_counts = {
                    status: sum(row["class_status"] == status for row in selected)
                    for status in ("empty", "all_positive", "all_negative", "mixed")
                }
                labels = np.concatenate(
                    [entry[0] for entry in pooled_lists[(support_group, method)]],
                    axis=0,
                )
                scores = np.concatenate(
                    [entry[1] for entry in pooled_lists[(support_group, method)]],
                    axis=0,
                )
                total_fn_voxels = sum(
                    int(entry[2]) for entry in pooled_lists[(support_group, method)]
                )
                micro_auroc, micro_ap, micro_class_status = _classification_metrics(
                    labels, scores
                )
                micro_points = _operating_points(labels, scores, total_fn_voxels)
                for point in micro_points:
                    enriched = {
                        "support_group": support_group,
                        "method": method,
                        "aggregation": "voxel_micro",
                        "class_status": micro_class_status,
                        **point,
                    }
                    writer.writerow(enriched)
                if micro_points:
                    sample_count = min(5000, len(micro_points))
                    sample_indices = np.linspace(
                        0, len(micro_points) - 1, sample_count, dtype=int
                    )
                    for index in np.unique(sample_indices):
                        plot_operating_point_rows.append(
                            {
                                "support_group": support_group,
                                "method": method,
                                "aggregation": "voxel_micro",
                                "class_status": micro_class_status,
                                **micro_points[index],
                            }
                        )

                for aggregation in ("case_macro", "voxel_micro"):
                    if aggregation == "case_macro":
                        auroc = _finite_mean(
                            [float(row["auroc"]) for row in selected]
                        )
                        ap = _finite_mean([float(row["ap"]) for row in selected])
                        class_status = "case_macro"
                    else:
                        auroc = micro_auroc
                        ap = micro_ap
                        class_status = micro_class_status
                    summary: dict[str, float | int | str] = {
                    "support_group": support_group,
                    "method": method,
                    "aggregation": aggregation,
                    "auroc": auroc,
                    "average_precision": ap,
                    "class_status": class_status,
                    "candidate_voxels": int(labels.size),
                    "positive_voxels": int(labels.sum()),
                    "original_fn_voxels": int(total_fn_voxels),
                    "maximum_total_fn_recovery_recall": _safe_ratio(
                        int(labels.sum()), total_fn_voxels
                    ),
                    "case_count": len(selected),
                    "empty_case_count": class_counts["empty"],
                    "all_positive_case_count": class_counts["all_positive"],
                    "all_negative_case_count": class_counts["all_negative"],
                    "mixed_case_count": class_counts["mixed"],
                    "valid_auroc_case_count": class_counts["mixed"],
                    "valid_ap_case_count": len(selected) - class_counts["empty"],
                }
                    for target in FIXED_RECALLS:
                        for recall_field, prefix in (
                        ("candidate_recall", "candidate_recall"),
                        ("total_fn_recovery_recall", "total_fn_recovery_recall"),
                    ):
                            if aggregation == "case_macro":
                                values = [
                                float(row[f"precision_at_{prefix}_{target:.2f}"])
                                for row in selected
                            ]
                                thresholds = [
                                float(row[f"threshold_at_{prefix}_{target:.2f}"])
                                for row in selected
                            ]
                                achieved = [
                                float(row[f"achieved_{prefix}_{target:.2f}"])
                                for row in selected
                            ]
                                summary[f"precision_at_{prefix}_{target:.2f}"] = (
                                    _finite_mean(values)
                                )
                                summary[f"threshold_at_{prefix}_{target:.2f}"] = (
                                    _finite_mean(thresholds)
                                )
                                summary[f"achieved_{prefix}_{target:.2f}"] = (
                                    _finite_mean(achieved)
                                )
                                summary[
                                    f"attainable_cases_at_{prefix}_{target:.2f}"
                                ] = sum(np.isfinite(value) for value in values)
                            else:
                                precision, threshold, achieved, status = (
                                    _fixed_recall_point(
                                        micro_points, recall_field, target
                                    )
                                )
                                summary[
                                    f"precision_at_{prefix}_{target:.2f}"
                                ] = precision
                                summary[
                                    f"threshold_at_{prefix}_{target:.2f}"
                                ] = threshold
                                summary[f"achieved_{prefix}_{target:.2f}"] = achieved
                                summary[f"{prefix}_{target:.2f}_status"] = status
                    summary_rows.append(summary)
    return summary_rows, plot_operating_point_rows


def _correlations(view_rows: list[dict]) -> list[dict]:
    rows: list[dict] = []
    predictors = (
        "reliability",
        "diversity",
        "R0-balanced_weight",
        "R1_weight",
        "R2_weight",
        "R3_weight",
        "R3-active_weight",
    )
    targets = ("true_support_precision", "true_support_auroc", "true_support_ap")
    for view_type in ("all", "image", "prompt"):
        selected = [
            row for row in view_rows if view_type == "all" or row["view_type"] == view_type
        ]
        for predictor in predictors:
            for target in targets:
                x = np.asarray([float(row[predictor]) for row in selected])
                y = np.asarray([float(row[target]) for row in selected])
                finite = np.isfinite(x) & np.isfinite(y)
                if int(finite.sum()) < 3 or np.unique(x[finite]).size < 2 or np.unique(y[finite]).size < 2:
                    pearson = spearman = float("nan")
                    status = "insufficient_variation"
                else:
                    pearson = float(pearsonr(x[finite], y[finite]).statistic)
                    spearman = float(spearmanr(x[finite], y[finite]).statistic)
                    status = "ok"
                rows.append(
                    {
                        "view_type": view_type,
                        "predictor": predictor,
                        "target": target,
                        "n": int(finite.sum()),
                        "pearson": pearson,
                        "spearman": spearman,
                        "status": status,
                    }
                )
    return rows


def _describe_values(values: np.ndarray, weights: np.ndarray | None = None) -> dict:
    values = np.asarray(values, dtype=float)
    finite = np.isfinite(values)
    data = values[finite]
    if data.size == 0:
        return {
            "count": 0,
            "mean": float("nan"),
            "std": float("nan"),
            "min": float("nan"),
            "q05": float("nan"),
            "q25": float("nan"),
            "median": float("nan"),
            "q75": float("nan"),
            "q95": float("nan"),
            "max": float("nan"),
            "candidate_weighted_mean": float("nan"),
        }
    quantiles = np.quantile(data, (0.0, 0.05, 0.25, 0.5, 0.75, 0.95, 1.0))
    weighted_mean = float("nan")
    if weights is not None:
        finite_weights = np.asarray(weights, dtype=float)[finite]
        valid_weights = np.isfinite(finite_weights) & (finite_weights > 0)
        if valid_weights.any():
            weighted_mean = float(
                np.average(data[valid_weights], weights=finite_weights[valid_weights])
            )
    return {
        "count": int(data.size),
        "mean": float(np.mean(data)),
        "std": float(np.std(data, ddof=0)),
        "min": float(quantiles[0]),
        "q05": float(quantiles[1]),
        "q25": float(quantiles[2]),
        "median": float(quantiles[3]),
        "q75": float(quantiles[4]),
        "q95": float(quantiles[5]),
        "max": float(quantiles[6]),
        "candidate_weighted_mean": weighted_mean,
    }


def _reliability_distribution_summaries(view_rows: list[dict]) -> list[dict]:
    metrics = (
        "r_fg",
        "r_bg",
        "reliability",
        "diversity",
        "R0_weight",
        "R0-balanced_weight",
        "R1_weight",
        "R2_weight",
        "R3_weight",
        "R3-active_weight",
    )
    group_specs: list[tuple[str, str | None, str | None]] = [
        ("all_views", None, None),
        ("image_group", "image", None),
        ("prompt_group", "prompt", None),
    ]
    group_specs.extend(
        (f"view:{name}", None, name)
        for name in sorted({str(row["view_name"]) for row in view_rows})
    )
    summaries: list[dict] = []
    for group_name, view_type, view_name in group_specs:
        selected = [
            row
            for row in view_rows
            if (view_type is None or row["view_type"] == view_type)
            and (view_name is None or row["view_name"] == view_name)
        ]
        candidate_weights = np.asarray(
            [float(row["candidate_voxels"]) for row in selected], dtype=float
        )
        for metric in metrics:
            values = np.asarray([float(row[metric]) for row in selected], dtype=float)
            summaries.append(
                {
                    "view_group": group_name,
                    "view_type": "all" if view_type is None else view_type,
                    "view_name": "all" if view_name is None else view_name,
                    "metric": metric,
                    **_describe_values(values, candidate_weights),
                }
            )
    return summaries


def _r_bg_discrimination_summary(region_rows: list[dict]) -> list[dict]:
    rows: list[dict] = []
    for reference_mode in ("all", "local", "case_fallback", "unestimable"):
        selected = [
            row
            for row in region_rows
            if reference_mode == "all" or row["reference_mode"] == reference_mode
        ]
        values = np.asarray(
            [float(row["r_bg_std_14_views"]) for row in selected], dtype=float
        )
        candidate_weights = np.asarray(
            [float(row["candidate_voxels"]) for row in selected], dtype=float
        )
        rows.append(
            {
                "reference_mode": reference_mode,
                "region_count": len(selected),
                **_describe_values(values, candidate_weights),
            }
        )
    return rows


def _reference_fallback_summary(region_rows: list[dict]) -> list[dict]:
    total_regions = len(region_rows)
    total_candidates = sum(int(row["candidate_voxels"]) for row in region_rows)
    rows: list[dict] = []
    for mode in ("local", "case_fallback", "unestimable"):
        selected = [row for row in region_rows if row["reference_mode"] == mode]
        candidates = sum(int(row["candidate_voxels"]) for row in selected)
        rows.append(
            {
                "reference_mode": mode,
                "region_count": len(selected),
                "region_fraction": _safe_ratio(len(selected), total_regions),
                "candidate_voxels": candidates,
                "candidate_voxel_fraction": _safe_ratio(candidates, total_candidates),
            }
        )
    return rows


def _within_correlation_summary(within_rows: list[dict]) -> list[dict]:
    summaries: list[dict] = []
    predictors = sorted({str(row["predictor"]) for row in within_rows})
    for predictor in predictors:
        selected = [row for row in within_rows if row["predictor"] == predictor]
        valid = [row for row in selected if np.isfinite(float(row["spearman"]))]
        summaries.append(
            {
                "predictor": predictor,
                "aggregation": "region_macro",
                "spearman": _finite_mean(
                    [float(row["spearman"]) for row in selected]
                ),
                "region_count": len(selected),
                "valid_region_count": len(valid),
                "invalid_region_count": len(selected) - len(valid),
                "valid_case_count": len({row["case_id"] for row in valid}),
            }
        )
        case_means: list[float] = []
        for case_id in sorted({str(row["case_id"]) for row in selected}):
            case_values = [
                float(row["spearman"])
                for row in selected
                if row["case_id"] == case_id
                and np.isfinite(float(row["spearman"]))
            ]
            if case_values:
                case_means.append(float(np.mean(case_values)))
        summaries.append(
            {
                "predictor": predictor,
                "aggregation": "case_macro_of_region_correlations",
                "spearman": _finite_mean(case_means),
                "region_count": len(selected),
                "valid_region_count": len(valid),
                "invalid_region_count": len(selected) - len(valid),
                "valid_case_count": len(case_means),
            }
        )
    return summaries


def _plot(
    summary_rows: list[dict], curve_rows: list[dict], view_rows: list[dict], output_dir: Path
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure_dir = output_dir / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    for support_group in SUPPORT_GROUPS:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        for axis, metric in zip(axes, ("auroc", "auprc"), strict=True):
            for offset, aggregation in ((-0.18, "case_macro"), (0.18, "voxel_micro")):
                values = [
                    next(
                        float(row[metric])
                        for row in summary_rows
                        if row["support_group"] == support_group
                        and row["method"] == method
                        and row["aggregation"] == aggregation
                    )
                    for method in METHODS
                ]
                axis.bar(
                    np.arange(len(METHODS)) + offset,
                    values,
                    width=0.36,
                    label=aggregation,
                )
            axis.set_xticks(np.arange(len(METHODS)), METHODS)
            axis.set_ylim(0.0, 1.0)
            axis.set_title(metric.upper())
            axis.legend(fontsize=8)
        fig.suptitle(f"RDF candidate ranking: {support_group}")
        fig.tight_layout()
        fig.savefig(figure_dir / f"ranking_{support_group}.png", dpi=180)
        plt.close(fig)

    for support_group in SUPPORT_GROUPS:
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        for axis, aggregation in zip(
            axes, ("case_macro", "voxel_micro"), strict=True
        ):
            for method in METHODS:
                rows = [
                    row
                    for row in curve_rows
                    if row["support_group"] == support_group
                    and row["aggregation"] == aggregation
                    and row["method"] == method
                ]
                axis.plot(
                    [row["recall"] for row in rows],
                    [row["precision"] for row in rows],
                    label=method,
                )
            axis.set(
                xlabel="Recovery Recall",
                ylabel="Precision",
                xlim=(0, 1),
                ylim=(0, 1),
            )
            axis.legend(fontsize=8)
            axis.set_title(aggregation)
        fig.suptitle(f"Candidate-region PR curves: {support_group}")
        fig.tight_layout()
        fig.savefig(figure_dir / f"pr_curves_{support_group}.png", dpi=180)
        plt.close(fig)

    y = np.asarray([float(row["true_support_precision"]) for row in view_rows])
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    for axis, field, label_text in zip(
        axes,
        ("reliability", "diversity", "R3_weight"),
        ("Reliability", "Diversity", "R3 normalized weight"),
        strict=True,
    ):
        x = np.asarray([float(row[field]) for row in view_rows])
        finite = np.isfinite(x) & np.isfinite(y)
        axis.scatter(x[finite], y[finite], s=8, alpha=0.25)
        axis.set(xlabel=label_text, ylabel="True support precision")
        axis.set_title(f"{label_text} vs quality")
    fig.tight_layout()
    fig.savefig(figure_dir / "rdf_vs_true_precision.png", dpi=180)
    plt.close(fig)


def _write_report(output_dir: Path, summary_rows: list[dict], region_rows: list[dict]) -> None:
    lookup = {
        (row["support_group"], row["method"], row["aggregation"]): row
        for row in summary_rows
    }
    lines = [
        "# P3a RDF multi-view foreground recovery diagnostic",
        "",
        "This is a frozen-cache offline diagnostic. No training, parameter update, threshold search, EMA change, or GT-assisted candidate/weight construction was performed.",
        "",
        "## Local reliability rule",
        "",
        "All Union uses 26-connected 3-D components. For each component containing new candidate voxels, the local neighborhood is the component dilated outward by five voxels with 26-connectivity and clipped to the valid cropped ROI. Reliable foreground/background are P3a-reliable voxels intersected with Original foreground/background. The complete candidate region C is excluded from references. A missing local class falls back to that class's case-level reference. If either class remains missing, reliability is unavailable: R1 uses equal view weights (R0), while R3 uses diversity-only weights (R2). The same neutral fallback is used if all estimated reliability values sum to zero. GT is never used in this process.",
        "",
        f"- Candidate-bearing connected regions: {len(region_rows)}",
        f"- Neutral reliability fallbacks: {sum(int(row['reliability_neutral_fallback']) for row in region_rows)}",
        f"- Missing-reference fallbacks: {sum(int(row['reliability_missing_reference_fallback']) for row in region_rows)}",
        f"- Zero-sum reliability fallbacks: {sum(int(row['reliability_zero_sum_fallback']) for row in region_rows)}",
        "",
        "## All-candidate results",
        "",
        "| Method | Macro AUROC | Macro AUPRC | Micro AUROC | Micro AUPRC | Micro P@R=0.50 | Micro P@R=0.90 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for method in METHODS:
        macro = lookup[("all", method, "case_macro")]
        micro = lookup[("all", method, "voxel_micro")]
        lines.append(
            "| {} | {:.6f} | {:.6f} | {:.6f} | {:.6f} | {:.6f} | {:.6f} |".format(
                method,
                float(macro["auroc"]),
                float(macro["auprc"]),
                float(micro["auroc"]),
                float(micro["auprc"]),
                float(micro["precision_at_recall_0.50"]),
                float(micro["precision_at_recall_0.90"]),
            )
        )
    lines.extend(
        [
            "",
            "## Support-region comparison",
            "",
            "Image-only, Prompt-only and Both-supported are disjoint voxel-level partitions of C. The table reports all methods for each partition.",
            "",
            "| Support | Method | Macro AUPRC | Micro AUPRC | Macro P@R=0.50 | Micro P@R=0.50 |",
            "|---|---|---:|---:|---:|---:|",
        ]
    )
    for support_group in SUPPORT_GROUPS[1:]:
        for method in METHODS:
            macro = lookup[(support_group, method, "case_macro")]
            micro = lookup[(support_group, method, "voxel_micro")]
            lines.append(
                "| {} | {} | {:.6f} | {:.6f} | {:.6f} | {:.6f} |".format(
                    support_group,
                    method,
                    float(macro["auprc"]),
                    float(micro["auprc"]),
                    float(macro["precision_at_recall_0.50"]),
                    float(micro["precision_at_recall_0.50"]),
                )
            )
    lines.extend(
        [
            "",
            "## Denominator handling",
            "",
            "Case AUROC/AUPRC and PR curves are undefined for empty or single-class candidate subsets and are stored as NaN. Macro means exclude NaN and report valid/invalid case counts. Micro metrics pool all candidate voxels first. Zero foreground-evidence vectors have cosine similarity zero to every view, including other zero vectors.",
            "",
            "## Outputs",
            "",
            "- `per_case_metrics.csv`: method metrics for each case and support subgroup.",
            "- `per_region_metrics.csv`: connected-region references, fallbacks, quality and method metrics.",
            "- `per_region_view_metrics.csv`: Reliability, Diversity, normalized weights and true view quality.",
            "- `summary_metrics.csv` and `pr_curves.csv`: macro/micro comparisons.",
            "- `correlations.csv`: correlations of reliability/diversity/weights with true offline quality.",
            "- `figures/`: rankings, PR curves and reliability-quality plot.",
        ]
    )
    (output_dir / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _plot_v2(
    summary_rows: list[dict],
    operating_points: list[dict],
    view_rows: list[dict],
    region_rows: list[dict],
    fallback_rows: list[dict],
    output_dir: Path,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure_dir = output_dir / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    for support_group in SUPPORT_GROUPS:
        fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
        for axis, metric in zip(
            axes, ("auroc", "average_precision"), strict=True
        ):
            for offset, aggregation in ((-0.18, "case_macro"), (0.18, "voxel_micro")):
                values = [
                    next(
                        float(row[metric])
                        for row in summary_rows
                        if row["support_group"] == support_group
                        and row["method"] == method
                        and row["aggregation"] == aggregation
                    )
                    for method in METHODS
                ]
                axis.bar(
                    np.arange(len(METHODS)) + offset,
                    values,
                    width=0.36,
                    label=aggregation,
                )
            axis.set_xticks(np.arange(len(METHODS)), METHODS, rotation=25, ha="right")
            axis.set_ylim(0.0, 1.0)
            axis.set_title(metric.replace("_", " ").upper())
            axis.legend(fontsize=8)
        fig.suptitle(f"RDF candidate ranking: {support_group}")
        fig.tight_layout()
        fig.savefig(figure_dir / f"ranking_{support_group}.png", dpi=180)
        plt.close(fig)

        fig, axes = plt.subplots(1, 2, figsize=(13, 5))
        for axis, recall_field, title in (
            (axes[0], "candidate_recall", "Candidate Recall"),
            (axes[1], "total_fn_recovery_recall", "Total FN Recovery Recall"),
        ):
            for method in METHODS:
                selected = [
                    row
                    for row in operating_points
                    if row["support_group"] == support_group
                    and row["method"] == method
                    and np.isfinite(float(row[recall_field]))
                ]
                axis.step(
                    [float(row[recall_field]) for row in selected],
                    [float(row["precision"]) for row in selected],
                    where="post",
                    label=method,
                )
            axis.set(xlabel=title, ylabel="Precision", xlim=(0, 1), ylim=(0, 1))
            axis.legend(fontsize=7)
        fig.suptitle(f"Exact micro operating points: {support_group}")
        fig.tight_layout()
        fig.savefig(figure_dir / f"pr_operating_points_{support_group}.png", dpi=180)
        plt.close(fig)

    y = np.asarray([float(row["true_support_precision"]) for row in view_rows])
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    for axis, field, label_text in zip(
        axes,
        ("reliability", "diversity", "R3-active_weight"),
        ("Reliability", "Diversity", "R3-active effective weight"),
        strict=True,
    ):
        x = np.asarray([float(row[field]) for row in view_rows])
        finite = np.isfinite(x) & np.isfinite(y)
        axis.scatter(x[finite], y[finite], s=8, alpha=0.25)
        axis.set(xlabel=label_text, ylabel="True support precision")
    fig.tight_layout()
    fig.savefig(figure_dir / "rdf_vs_true_precision.png", dpi=180)
    plt.close(fig)

    r_bg_std = np.asarray(
        [float(row["r_bg_std_14_views"]) for row in region_rows], dtype=float
    )
    fig, axis = plt.subplots(figsize=(7, 5))
    axis.hist(r_bg_std[np.isfinite(r_bg_std)], bins=40)
    axis.set(
        xlabel="Within-region std of r_bg across 14 views",
        ylabel="Connected-region count",
        title="Background reliability discrimination",
    )
    fig.tight_layout()
    fig.savefig(figure_dir / "r_bg_std_distribution.png", dpi=180)
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(7, 4.5))
    axis.bar(
        [row["reference_mode"] for row in fallback_rows],
        [float(row["candidate_voxel_fraction"]) for row in fallback_rows],
    )
    axis.set(ylabel="Candidate voxel fraction", ylim=(0, 1))
    axis.set_title("Reliability reference modes")
    fig.tight_layout()
    fig.savefig(figure_dir / "reference_mode_candidate_fraction.png", dpi=180)
    plt.close(fig)


def _write_report_v2(
    output_dir: Path,
    summary_rows: list[dict],
    fallback_rows: list[dict],
    candidate_totals: dict,
    within_summary: list[dict],
) -> None:
    lookup = {
        (row["support_group"], row["method"], row["aggregation"]): row
        for row in summary_rows
    }
    lines = [
        "# P3a RDF multi-view foreground recovery diagnostic (revised)",
        "",
        "This run is a frozen-cache offline diagnostic. All candidate regions, local references, Reliability, Diversity and method scores were generated for all 101 cases before GT was loaded for spatial audit and evaluation. No training, threshold search, EMA change or GT-assisted weighting was performed.",
        "",
        "## Locked method contract",
        "",
        "- Candidate: `All Union - Original`, with probability threshold 0.5.",
        "- Components: 26-connected 3-D components on All Union.",
        "- Local reference: component dilated outward by exactly five voxels with 26-connectivity, clipped to the cropped ROI; C is excluded.",
        "- R0, R1, R2 and R3 retain their original formulas.",
        "- R0-balanced assigns total weight 0.5 to the ten Image views and 0.5 to the four Prompt views.",
        "- R3-active normalizes only active-view `r*d` but multiplies by active Reliability coverage, so unsupported views are not silently discarded and renormalized away.",
        "",
        "## Consistency audit",
        "",
        "| Quantity | Expected | Observed | Match |",
        "|---|---:|---:|---:|",
    ]
    for key in ("candidate_voxels", "true_candidate_voxels", "original_fn_voxels"):
        lines.append(
            f"| {key} | {EXPECTED_TOTALS[key]} | {candidate_totals[key]} | "
            f"{int(EXPECTED_TOTALS[key] == candidate_totals[key])} |"
        )
    lines.extend(
        [
            "",
            "Cache auditing verifies NPZ and metadata case IDs, probability finiteness/range, original and view shapes, source crop bbox and ROI shape, padded shape, roi_slicer, spacing, source orientation/affines, P3a geometry, and source/GT raw shape, affine and orientation alignment.",
            "",
            "## Evaluation convention",
            "",
            "AUROC is defined only for mixed positive/negative candidates. AP is NaN for empty candidates, 1 for all-positive candidates, 0 for all-negative candidates, and standard average precision for mixed candidates. Exact PR operating points use every distinct score as a `score >= threshold` decision. Fixed-Recall Precision chooses, among actually attainable points meeting the target Recall, maximum Precision and then the highest threshold; unattainable targets remain NaN. Candidate Recall divides by positives inside that candidate subset. Total FN Recovery Recall divides by all original FN voxels in the corresponding cases.",
            "",
            "## All-candidate results",
            "",
            "| Method | Macro AUROC | Macro AP | Micro AUROC | Micro AP | Micro P@CandidateR=0.50 | Micro P@TotalFNR=0.50 |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for method in METHODS:
        macro = lookup[("all", method, "case_macro")]
        micro = lookup[("all", method, "voxel_micro")]
        lines.append(
            "| {} | {:.6f} | {:.6f} | {:.6f} | {:.6f} | {:.6f} | {:.6f} |".format(
                method,
                float(macro["auroc"]),
                float(macro["average_precision"]),
                float(micro["auroc"]),
                float(micro["average_precision"]),
                float(micro["precision_at_candidate_recall_0.50"]),
                float(micro["precision_at_total_fn_recovery_recall_0.50"]),
            )
        )
    lines.extend(
        [
            "",
            "## Reliability reference coverage",
            "",
            "| Mode | Regions | Region fraction | Candidate voxels | Candidate fraction |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for row in fallback_rows:
        lines.append(
            "| {} | {} | {:.6f} | {} | {:.6f} |".format(
                row["reference_mode"],
                row["region_count"],
                float(row["region_fraction"]),
                row["candidate_voxels"],
                float(row["candidate_voxel_fraction"]),
            )
        )
    lines.extend(
        [
            "",
            "## Within-region correlations",
            "",
            "| Predictor | Aggregation | Spearman | Valid regions | Invalid regions | Valid cases |",
            "|---|---|---:|---:|---:|---:|",
        ]
    )
    for row in within_summary:
        lines.append(
            "| {} | {} | {:.6f} | {} | {} | {} |".format(
                row["predictor"],
                row["aggregation"],
                float(row["spearman"]),
                row["valid_region_count"],
                row["invalid_region_count"],
                row["valid_case_count"],
            )
        )
    lines.extend(
        [
            "",
            "## Outputs",
            "",
            "- `cache_spatial_audit.csv`, `candidate_consistency_audit.csv`, `consistency_audit.json`",
            "- `per_case_metrics.csv`, `per_region_metrics.csv`, `per_region_view_metrics.csv`",
            "- `summary_metrics.csv`, `pr_operating_points.csv.gz`",
            "- `reliability_distribution_summary.csv`, `r_bg_discrimination_summary.csv`, `reference_fallback_summary.csv`",
            "- `global_correlations.csv`, `within_region_correlations.csv`, `within_region_correlation_summary.csv`",
            "- `figures/` and `analysis_contract.json`",
        ]
    )
    (output_dir / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="P3a RDF recovery diagnostic")
    parser.add_argument("--config", type=Path, default=Path("configs/otsu_p3a_pe.yaml"))
    parser.add_argument(
        "--probability-dir",
        type=Path,
        default=Path("analysis/hierarchical_uncertainty/stage1_image_level/probabilities"),
    )
    parser.add_argument(
        "--p3a-mask-dir",
        type=Path,
        default=Path("analysis/p3a_multiview_recovery/fixed_p3a_masks"),
    )
    parser.add_argument("--gt-dir", type=Path, required=True)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("analysis/p3a_rdf_recovery")
    )
    args = parser.parse_args()
    config = load_config(args.config)
    probability_dir = (
        (ROOT / args.probability_dir).resolve()
        if not args.probability_dir.is_absolute()
        else args.probability_dir.resolve()
    )
    output_dir = (
        (ROOT / args.output_dir).resolve()
        if not args.output_dir.is_absolute()
        else args.output_dir.resolve()
    )
    mask_dir = (
        (ROOT / args.p3a_mask_dir).resolve()
        if not args.p3a_mask_dir.is_absolute()
        else args.p3a_mask_dir.resolve()
    )
    gt_dir = args.gt_dir.expanduser().resolve()
    train_cases, _ = load_split(config["data"]["image_dir"], config["data"]["split_json"])
    if len(train_cases) != 101:
        raise ValueError(f"Expected 101 training cases, got {len(train_cases)}")
    missing = [
        case.name
        for case in train_cases
        if not (probability_dir / f"{_case_id(case.name)}.npz").is_file()
    ]
    if missing:
        raise FileNotFoundError(
            f"RDF analysis requires the existing complete benchmark cache; missing={missing[:5]}"
        )
    config["otsu_self_training"]["source_probability_dir"] = str(probability_dir)
    pe_dir = Path(config["otsu_self_training"]["pixel_pe_cache_dir"])
    if not pe_dir.is_absolute():
        pe_dir = (ROOT / pe_dir).resolve()
    config["otsu_self_training"]["pixel_pe_cache_dir"] = str(pe_dir)
    score_csv = Path(config["otsu_self_training"]["p0_partition_scores_csv"])
    if not score_csv.is_absolute():
        score_csv = (ROOT / score_csv).resolve()
    config["otsu_self_training"]["p0_partition_scores_csv"] = str(score_csv)
    missing_masks_before = [
        case.name
        for case in train_cases
        if not (mask_dir / f"{_case_id(case.name)}.npz").is_file()
    ]
    if missing_masks_before:
        build_fixed_otsu_masks(config, train_cases, mask_dir)
    missing_masks_after = [
        case.name
        for case in train_cases
        if not (mask_dir / f"{_case_id(case.name)}.npz").is_file()
    ]
    if missing_masks_after:
        raise FileNotFoundError(
            f"P3a fixed masks remain incomplete: {missing_masks_after[:5]}"
        )
    quality_groups, _ = load_pairwise_hard_partition(
        score_csv, train_cases, prompt_weight=0.6
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    reader = NibabelIOWithReorient()
    patch_size = tuple(int(value) for value in config["data"]["patch_size"])

    # Phase 1: source/cache audit and complete RDF score generation. GT is not
    # opened anywhere in this phase.
    generations: list[dict] = []
    cache_audit_rows: list[dict] = []
    for case in sorted(train_cases, key=lambda item: item.name):
        try:
            generation, audit_row = _generate_case_scores(
                case,
                probability_dir,
                mask_dir,
                reader,
                patch_size,
                quality_groups[case.name],
            )
            generations.append(generation)
            cache_audit_rows.append(audit_row)
        except Exception as error:
            cache_audit_rows.append(
                {
                    "case_id": case.name,
                    "status": "failed",
                    "errors": f"{type(error).__name__}: {error}",
                }
            )
            _write_csv(output_dir / "cache_spatial_audit.csv", cache_audit_rows)
            raise

    # Phase 2: only after every score has been generated, load GT for spatial
    # verification and offline evaluation.
    case_rows: list[dict] = []
    region_rows: list[dict] = []
    view_rows: list[dict] = []
    within_rows: list[dict] = []
    candidate_audit_rows: list[dict] = []
    pooled_lists: dict[
        tuple[str, str], list[tuple[np.ndarray, np.ndarray, int]]
    ] = defaultdict(list)
    for generation, cache_audit_row in zip(
        generations, cache_audit_rows, strict=True
    ):
        try:
            (
                case_result,
                region_result,
                view_result,
                within_result,
                pooled,
                candidate_audit,
                gt_audit,
            ) = _evaluate_case_generation(
                generation,
                probability_dir,
                gt_dir,
                reader,
            )
        except Exception as error:
            cache_audit_row.update(
                {
                    "gt_status": "failed",
                    "gt_errors": f"{type(error).__name__}: {error}",
                }
            )
            _write_csv(output_dir / "cache_spatial_audit.csv", cache_audit_rows)
            raise
        cache_audit_row.update(gt_audit)
        case_rows.extend(case_result)
        region_rows.extend(region_result)
        view_rows.extend(view_result)
        within_rows.extend(within_result)
        candidate_audit_rows.append(candidate_audit)
        for key, value in pooled.items():
            pooled_lists[key].append(value)

    _write_csv(output_dir / "cache_spatial_audit.csv", cache_audit_rows)
    _write_csv(
        output_dir / "candidate_consistency_audit.csv", candidate_audit_rows
    )
    candidate_totals = {
        key: sum(int(row[key]) for row in candidate_audit_rows)
        for key in EXPECTED_TOTALS
    }
    consistency = {
        "expected": EXPECTED_TOTALS,
        "observed": candidate_totals,
        "delta": {
            key: candidate_totals[key] - EXPECTED_TOTALS[key]
            for key in EXPECTED_TOTALS
        },
        "match": all(
            candidate_totals[key] == EXPECTED_TOTALS[key]
            for key in EXPECTED_TOTALS
        ),
        "failure_policy": "stop_before_metric_aggregation_if_any_total_differs",
    }
    (output_dir / "consistency_audit.json").write_text(
        json.dumps(consistency, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    if not consistency["match"]:
        raise RuntimeError(
            "Candidate consistency audit failed; see consistency_audit.json. "
            f"delta={consistency['delta']}"
        )

    summary_rows, plot_operating_points = _aggregate_metrics_v2(
        case_rows,
        pooled_lists,
        output_dir / "pr_operating_points.csv.gz",
    )
    global_correlation_rows = _correlations(view_rows)
    within_summary = _within_correlation_summary(within_rows)
    reliability_summaries = _reliability_distribution_summaries(view_rows)
    r_bg_summaries = _r_bg_discrimination_summary(region_rows)
    fallback_rows = _reference_fallback_summary(region_rows)

    _write_csv(output_dir / "per_case_metrics.csv", case_rows)
    _write_csv(output_dir / "per_region_metrics.csv", region_rows)
    _write_csv(output_dir / "per_region_view_metrics.csv", view_rows)
    _write_csv(output_dir / "summary_metrics.csv", summary_rows)
    _write_csv(output_dir / "global_correlations.csv", global_correlation_rows)
    _write_csv(output_dir / "within_region_correlations.csv", within_rows)
    _write_csv(
        output_dir / "within_region_correlation_summary.csv", within_summary
    )
    _write_csv(
        output_dir / "reliability_distribution_summary.csv",
        reliability_summaries,
    )
    _write_csv(output_dir / "r_bg_discrimination_summary.csv", r_bg_summaries)
    _write_csv(output_dir / "reference_fallback_summary.csv", fallback_rows)
    _plot_v2(
        summary_rows,
        plot_operating_points,
        view_rows,
        region_rows,
        fallback_rows,
        output_dir,
    )
    _write_report_v2(
        output_dir,
        summary_rows,
        fallback_rows,
        candidate_totals,
        within_summary,
    )
    (output_dir / "analysis_contract.json").write_text(
        json.dumps(
            {
                "training": False,
                "candidate": "All Union minus Original",
                "threshold": 0.5,
                "views": {"image": 10, "prompt": 4},
                "connectivity": 26,
                "local_dilation_radius_voxels": LOCAL_DILATION_RADIUS,
                "candidate_excluded_from_reliability_reference": True,
                "methods": list(METHODS),
                "r0_balanced_group_weights": {"image": 0.5, "prompt": 0.5},
                "r3_active_preserves_reliability_coverage": True,
                "probability_cache": str(probability_dir),
                "p3a_mask_dir": str(mask_dir),
                "p3a_masks_reused": len(missing_masks_before) == 0,
                "p3a_masks_built_from_fixed_caches": len(missing_masks_before) > 0,
                "gt_role": "offline_evaluation_only",
                "gt_loaded_after_all_scores_generated": True,
                "expected_totals": EXPECTED_TOTALS,
                "observed_totals": candidate_totals,
                "threshold_search": False,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
