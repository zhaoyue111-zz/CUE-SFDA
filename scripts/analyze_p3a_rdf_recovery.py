#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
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


METHODS = ("baseline", "R0", "R1", "R2", "R3")
SUPPORT_GROUPS = ("all", "image_only", "prompt_only", "both_supported")
RECALL_GRID = np.linspace(0.0, 1.0, 101)
FIXED_RECALLS = (0.25, 0.50, 0.75, 0.90)
CONNECTIVITY = np.ones((3, 3, 3), dtype=np.uint8)
LOCAL_DILATION_RADIUS = 5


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
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _safe_ratio(numerator: int | float, denominator: int | float) -> float:
    return float(numerator / denominator) if denominator > 0 else float("nan")


def _safe_auc(labels: np.ndarray, scores: np.ndarray) -> tuple[float, float, str]:
    labels = np.asarray(labels, dtype=np.uint8)
    scores = np.asarray(scores, dtype=np.float64)
    finite = np.isfinite(scores)
    labels = labels[finite]
    scores = scores[finite]
    if labels.size == 0:
        return float("nan"), float("nan"), "empty"
    if np.unique(labels).size < 2:
        return float("nan"), float("nan"), "single_class"
    return (
        float(roc_auc_score(labels, scores)),
        float(average_precision_score(labels, scores)),
        "ok",
    )


def _precision_on_grid(labels: np.ndarray, scores: np.ndarray) -> np.ndarray | None:
    labels = np.asarray(labels, dtype=np.uint8)
    scores = np.asarray(scores, dtype=np.float64)
    finite = np.isfinite(scores)
    labels = labels[finite]
    scores = scores[finite]
    if labels.size == 0 or np.unique(labels).size < 2:
        return None
    precision, recall, _ = precision_recall_curve(labels, scores)
    recall = recall[::-1]
    precision = precision[::-1]
    unique_recall, unique_indices = np.unique(recall, return_index=True)
    unique_precision = precision[unique_indices]
    return np.interp(RECALL_GRID, unique_recall, unique_precision)


def _load_probability_cache(
    probability_dir: Path, case: CaseRecord
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    path = probability_dir / f"{_case_id(case.name)}.npz"
    if not path.is_file():
        raise FileNotFoundError(
            f"Multiview cache missing for {case.name}; run the P3a recovery analysis first: {path}"
        )
    with np.load(path, allow_pickle=False) as payload:
        original = payload["original"].astype(np.float32, copy=False)
        image_views = payload["image_views"].astype(np.float32, copy=False)
        prompt_views = payload["prompt_views"].astype(np.float32, copy=False)
        metadata = json.loads(str(payload["metadata"].item()))
    original = np.squeeze(original, axis=0)
    if image_views.shape[0] != 10 or prompt_views.shape[0] != 4:
        raise ValueError(
            f"Expected 10 Image and 4 Prompt views for {case.name}, got "
            f"{image_views.shape[0]}/{prompt_views.shape[0]}"
        )
    if image_views.shape[1:] != original.shape or prompt_views.shape[1:] != original.shape:
        raise ValueError(f"Multiview spatial mismatch for {case.name}")
    return original, image_views, prompt_views, metadata


def _load_p3a_mask(mask_dir: Path, case: CaseRecord) -> np.ndarray:
    path = mask_dir / f"{_case_id(case.name)}.npz"
    with np.load(path, allow_pickle=False) as payload:
        mask = payload["mask"].astype(bool, copy=False)
        metadata = json.loads(str(payload["metadata"].item()))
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
    auroc, auprc, _ = _safe_auc(labels, probability)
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


def _correlations(view_rows: list[dict]) -> list[dict]:
    rows: list[dict] = []
    predictors = ("reliability", "diversity", "R1_weight", "R2_weight", "R3_weight")
    targets = ("true_support_precision", "true_support_auroc", "true_support_auprc")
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
    reader = NibabelIOWithReorient()
    case_rows: list[dict] = []
    region_rows: list[dict] = []
    view_rows: list[dict] = []
    pooled_lists: dict[tuple[str, str], list[tuple[np.ndarray, np.ndarray]]] = defaultdict(list)
    for case in sorted(train_cases, key=lambda item: item.name):
        case_result, region_result, view_result, pooled = _analyze_case(
            case,
            probability_dir,
            mask_dir,
            gt_dir,
            reader,
            quality_groups[case.name],
        )
        case_rows.extend(case_result)
        region_rows.extend(region_result)
        view_rows.extend(view_result)
        for key, value in pooled.items():
            pooled_lists[key].append(value)
    summary_rows, curve_rows = _aggregate_metrics(case_rows, pooled_lists)
    correlation_rows = _correlations(view_rows)
    output_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(output_dir / "per_case_metrics.csv", case_rows)
    _write_csv(output_dir / "per_region_metrics.csv", region_rows)
    _write_csv(output_dir / "per_region_view_metrics.csv", view_rows)
    _write_csv(output_dir / "summary_metrics.csv", summary_rows)
    _write_csv(output_dir / "pr_curves.csv", curve_rows)
    _write_csv(output_dir / "correlations.csv", correlation_rows)
    _plot(summary_rows, curve_rows, view_rows, output_dir)
    _write_report(output_dir, summary_rows, region_rows)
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
                "probability_cache": str(probability_dir),
                "p3a_mask_dir": str(mask_dir),
                "p3a_masks_reused": len(missing_masks_before) == 0,
                "p3a_masks_built_from_fixed_caches": len(missing_masks_before) > 0,
                "gt_role": "offline_evaluation_only",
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
