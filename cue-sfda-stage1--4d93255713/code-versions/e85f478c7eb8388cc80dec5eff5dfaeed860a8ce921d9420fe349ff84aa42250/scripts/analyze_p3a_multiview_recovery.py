#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from acvl_utils.cropping_and_padding.bounding_boxes import insert_crop_into_image
from nnunetv2.imageio.nibabel_reader_writer import NibabelIOWithReorient
from nnunetv2.preprocessing.cropping.cropping import crop_to_nonzero


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from cue_sfda.config import load_config  # noqa: E402
from cue_sfda.data import CaseRecord, load_split  # noqa: E402
from cue_sfda.engine.high_only_fixed import load_pairwise_hard_partition  # noqa: E402
from cue_sfda.engine.otsu_ema_self_training import build_fixed_otsu_masks  # noqa: E402


METHODS = (
    "original",
    "image_union",
    "prompt_union",
    "original_image_union",
    "original_prompt_union",
    "image_prompt_union",
    "all_union",
)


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


def _segmentation_metrics(
    prediction: np.ndarray, ground_truth: np.ndarray
) -> dict[str, float | int]:
    tp = int((prediction & ground_truth).sum())
    fp = int((prediction & ~ground_truth).sum())
    fn = int((~prediction & ground_truth).sum())
    pred = tp + fp
    gt = tp + fn
    dice_denominator = 2 * tp + fp + fn
    if gt == 0:
        score = 1.0 if pred == 0 else 0.0
        dice = score
        precision = score
        recall = 1.0
    else:
        dice = _safe_ratio(2 * tp, dice_denominator)
        precision = 0.0 if pred == 0 else _safe_ratio(tp, pred)
        recall = _safe_ratio(tp, gt)
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "predicted_voxels": pred,
        "gt_voxels": gt,
        "dice": dice,
        "precision": precision,
        "recall": recall,
        "dice_denominator_zero": int(dice_denominator == 0),
        "precision_denominator_zero": int(pred == 0),
        "recall_denominator_zero": int(gt == 0),
    }


def _cache_is_complete(path: Path) -> bool:
    if not path.is_file():
        return False
    try:
        with np.load(path, allow_pickle=False) as payload:
            return (
                payload["original"].shape[0] == 1
                and payload["image_views"].shape[0] == 10
                and payload["prompt_views"].shape[0] == 4
            )
    except Exception:
        return False


def _ensure_probability_cache(
    cases: list[CaseRecord],
    probability_dir: Path,
    benchmark_root: Path,
    gt_dir: Path,
    devices: list[int],
    benchmark_config: Path,
    reference_dir: Path,
) -> dict:
    missing_before = [
        case.name
        for case in cases
        if not _cache_is_complete(probability_dir / f"{_case_id(case.name)}.npz")
    ]
    if missing_before:
        command = [
            sys.executable,
            str(ROOT / "scripts/run_image_level_benchmark.py"),
            "--config",
            str(benchmark_config),
            "--output-dir",
            str(benchmark_root),
            "--gt-dir",
            str(gt_dir),
            "--reference-dir",
            str(reference_dir),
            "--devices",
            *[str(device) for device in devices],
        ]
        subprocess.run(command, cwd=ROOT, check=True)
    missing_after = [
        case.name
        for case in cases
        if not _cache_is_complete(probability_dir / f"{_case_id(case.name)}.npz")
    ]
    if missing_after:
        raise RuntimeError(f"Incomplete multiview cache after recovery: {missing_after[:5]}")
    return {
        "expected_cases": len(cases),
        "missing_before": missing_before,
        "supplemental_inference_cases": len(missing_before),
        "missing_after": missing_after,
    }


def _load_gt(reader, case: CaseRecord, gt_dir: Path) -> np.ndarray:
    image, _ = reader.read_images([str(case.image_path)])
    label, _ = reader.read_seg(str(gt_dir / case.name))
    _, cropped, _ = crop_to_nonzero(image.astype(np.float32, copy=False), label)
    return np.squeeze(cropped) > 0


def _load_p3a_mask(mask_dir: Path, case: CaseRecord) -> np.ndarray:
    with np.load(mask_dir / f"{_case_id(case.name)}.npz", allow_pickle=False) as payload:
        mask = payload["mask"].astype(bool, copy=False)
        metadata = json.loads(str(payload["metadata"].item()))
    roi = tuple(
        slice(int(bounds[0]), int(bounds[1])) for bounds in metadata["roi_slicer"]
    )
    return mask[(0, *roi)]


def _analyze_case(
    case: CaseRecord,
    probability_dir: Path,
    mask_dir: Path,
    union_mask_dir: Path,
    gt_dir: Path,
    reader,
    quality_group: str,
    historical_probability_dir: Path | None = None,
) -> dict:
    with np.load(
        probability_dir / f"{_case_id(case.name)}.npz", allow_pickle=False
    ) as payload:
        original_probability = payload["original"].astype(np.float32, copy=False)
        image_views = payload["image_views"].astype(np.float32, copy=False)
        prompt_views = payload["prompt_views"].astype(np.float32, copy=False)
        source_metadata = json.loads(str(payload["metadata"].item()))
    if historical_probability_dir is not None:
        with np.load(
            historical_probability_dir / f"{_case_id(case.name)}.npz",
            allow_pickle=False,
        ) as historical:
            original_matches_history = np.array_equal(
                original_probability, historical["original"]
            )
            prompts_match_history = np.array_equal(
                prompt_views, historical["prompt_views"]
            )
        if not original_matches_history or not prompts_match_history:
            raise ValueError(
                f"Original/Prompt predictions changed for {case.name}: "
                f"original={original_matches_history}, prompts={prompts_match_history}"
            )
    original_probability = np.squeeze(original_probability, axis=0)
    original = original_probability >= 0.5
    image_union = (image_views >= 0.5).any(axis=0)
    prompt_union = (prompt_views >= 0.5).any(axis=0)
    image_prompt_union = image_union | prompt_union
    union_mask_dir.mkdir(parents=True, exist_ok=True)
    union_path = union_mask_dir / f"{_case_id(case.name)}.npz"
    union_metadata = {
        **source_metadata,
        "case_id": _case_id(case.name),
        "threshold": 0.5,
        "image_view_count": int(image_views.shape[0]),
        "prompt_view_count": int(prompt_views.shape[0]),
        "image_union": "union of thresholded Image views; Original excluded",
        "prompt_union": "union of thresholded Prompt views; Original excluded",
        "image_prompt_union": "image_union OR prompt_union; Original excluded",
        "mask_storage": "aligned cropped ROI",
    }
    temporary_union_path = union_path.with_suffix(".npz.tmp")
    with temporary_union_path.open("wb") as handle:
        np.savez_compressed(
            handle,
            image_union=image_union.astype(np.bool_, copy=False),
            prompt_union=prompt_union.astype(np.bool_, copy=False),
            image_prompt_union=image_prompt_union.astype(np.bool_, copy=False),
            metadata=np.asarray(json.dumps(union_metadata, sort_keys=True)),
        )
    temporary_union_path.replace(union_path)
    source_image, source_properties = reader.read_images([str(case.image_path)])
    cropped_image, _, bounding_box = crop_to_nonzero(
        source_image.astype(np.float32, copy=False), None
    )
    if tuple(cropped_image.shape[1:]) != tuple(image_union.shape):
        raise ValueError(
            f"Union/image ROI mismatch for {case.name}: "
            f"{image_union.shape} vs {cropped_image.shape[1:]}"
        )
    for mask_name, roi_mask in (
        ("image_union", image_union),
        ("prompt_union", prompt_union),
        ("image_prompt_union", image_prompt_union),
    ):
        full_mask = np.zeros(source_image.shape[1:], dtype=np.uint8)
        full_mask = insert_crop_into_image(
            full_mask, roi_mask.astype(np.uint8, copy=False), bounding_box
        )
        nifti_dir = union_mask_dir / mask_name
        nifti_dir.mkdir(parents=True, exist_ok=True)
        reader.write_seg(
            full_mask,
            str(nifti_dir / case.name),
            source_properties,
        )
    predictions = {
        "original": original,
        "image_union": image_union,
        "prompt_union": prompt_union,
        "original_image_union": original | image_union,
        "original_prompt_union": original | prompt_union,
        "image_prompt_union": image_prompt_union,
        "all_union": original | image_prompt_union,
    }
    ground_truth = _load_gt(reader, case, gt_dir)
    p3a_mask = _load_p3a_mask(mask_dir, case)
    if ground_truth.shape != original.shape or p3a_mask.shape != original.shape:
        raise ValueError(
            f"ROI mismatch for {case.name}: GT={ground_truth.shape} "
            f"P={original.shape} mask={p3a_mask.shape}"
        )
    row: dict[str, float | int | str] = {
        "case_id": case.name,
        "quality_group": quality_group,
        "original_empty": int(not original.any()),
        "original_matches_historical": int(
            historical_probability_dir is None or original_matches_history
        ),
        "prompt_views_match_historical": int(
            historical_probability_dir is None or prompts_match_history
        ),
    }
    method_metrics: dict[str, dict[str, float | int]] = {}
    for method, prediction in predictions.items():
        metrics = _segmentation_metrics(prediction, ground_truth)
        method_metrics[method] = metrics
        for key, value in metrics.items():
            row[f"{method}_{key}"] = value

    original_fn = (~original) & ground_truth
    original_tp = original & ground_truth
    candidate = predictions["all_union"] & ~original
    true_candidate = candidate & ground_truth
    false_candidate = candidate & ~ground_truth
    recoverable_fn = original_fn & (image_union | prompt_union)
    unrecoverable_fn = original_fn & ~(image_union | prompt_union)
    oracle = original | true_candidate
    oracle_metrics = _segmentation_metrics(oracle, ground_truth)
    ignored_candidate = candidate & ~p3a_mask
    supervised_background_candidate = candidate & p3a_mask
    ignored_true = ignored_candidate & ground_truth
    supervised_true = supervised_background_candidate & ground_truth
    p3a_recoverable_fn = p3a_mask & recoverable_fn
    support_regions = {
        "image_only": candidate & image_union & ~prompt_union,
        "prompt_only": candidate & prompt_union & ~image_union,
        "both_supported": candidate & image_union & prompt_union,
    }

    candidate_count = int(candidate.sum())
    true_candidate_count = int(true_candidate.sum())
    false_candidate_count = int(false_candidate.sum())
    original_fn_count = int(original_fn.sum())
    recoverable_count = int(recoverable_fn.sum())
    unrecoverable_count = int(unrecoverable_fn.sum())
    row.update(
        original_tp_voxels=int(original_tp.sum()),
        original_fn_voxels=original_fn_count,
        candidate_voxels=candidate_count,
        candidate_true_foreground_voxels=true_candidate_count,
        candidate_false_foreground_voxels=false_candidate_count,
        candidate_precision=_safe_ratio(true_candidate_count, candidate_count),
        candidate_precision_denominator_zero=int(candidate_count == 0),
        fn_coverage=_safe_ratio(true_candidate_count, original_fn_count),
        fn_coverage_denominator_zero=int(original_fn_count == 0),
        recoverable_fn_voxels=recoverable_count,
        unrecoverable_fn_voxels=unrecoverable_count,
        recoverable_fn_ratio=_safe_ratio(recoverable_count, original_fn_count),
        unrecoverable_fn_ratio=_safe_ratio(unrecoverable_count, original_fn_count),
        oracle_recovery_dice=oracle_metrics["dice"],
        oracle_tp=oracle_metrics["tp"],
        oracle_fp=oracle_metrics["fp"],
        oracle_fn=oracle_metrics["fn"],
        ignored_candidate_voxels=int(ignored_candidate.sum()),
        ignored_candidate_true_fn_voxels=int(ignored_true.sum()),
        ignored_candidate_precision=_safe_ratio(
            int(ignored_true.sum()), int(ignored_candidate.sum())
        ),
        ignored_candidate_fn_coverage=_safe_ratio(
            int(ignored_true.sum()), original_fn_count
        ),
        supervised_background_candidate_voxels=int(
            supervised_background_candidate.sum()
        ),
        supervised_background_true_fn_voxels=int(supervised_true.sum()),
        supervised_background_candidate_precision=_safe_ratio(
            int(supervised_true.sum()), int(supervised_background_candidate.sum())
        ),
        supervised_background_fn_coverage=_safe_ratio(
            int(supervised_true.sum()), original_fn_count
        ),
        p3a_mask_recoverable_fn_voxels=int(p3a_recoverable_fn.sum()),
        p3a_mask_recoverable_fn_coverage=_safe_ratio(
            int(p3a_recoverable_fn.sum()), recoverable_count
        ),
    )
    for view_index, view_probability in enumerate(image_views):
        view_metrics = _segmentation_metrics(view_probability >= 0.5, ground_truth)
        for metric in ("dice", "precision", "recall", "predicted_voxels", "tp", "fp", "fn"):
            row[f"image_view_{view_index + 1}_{metric}"] = view_metrics[metric]
    for region_name, region in support_regions.items():
        region_true = region & ground_truth
        region_count = int(region.sum())
        true_count = int(region_true.sum())
        row[f"{region_name}_candidate_voxels"] = region_count
        row[f"{region_name}_true_foreground_voxels"] = true_count
        row[f"{region_name}_false_foreground_voxels"] = region_count - true_count
        row[f"{region_name}_precision"] = _safe_ratio(true_count, region_count)
        row[f"{region_name}_fn_coverage"] = _safe_ratio(true_count, original_fn_count)
    return row


def _finite_mean(values: list[float]) -> float:
    finite = [value for value in values if np.isfinite(value)]
    return float(np.mean(finite)) if finite else float("nan")


def _summary_groups(rows: list[dict]) -> dict[str, list[dict]]:
    return {
        "all101": rows,
        "high59": [row for row in rows if row["quality_group"] == "high"],
        "low42": [row for row in rows if row["quality_group"] == "low"],
        "original_empty": [row for row in rows if int(row["original_empty"]) == 1],
        "original_nonempty": [row for row in rows if int(row["original_empty"]) == 0],
        "original_tp_and_fn": [
            row
            for row in rows
            if int(row["original_tp_voxels"]) > 0 and int(row["original_fn_voxels"]) > 0
        ],
    }


def _append_summary(
    output: list[dict],
    group: str,
    aggregation: str,
    metric: str,
    value: float,
    numerator: float | int | None,
    denominator: float | int | None,
    rows: list[dict],
    source_field: str | None = None,
) -> None:
    zero_cases = 0
    finite_cases = len(rows)
    if source_field is not None:
        values = [float(row[source_field]) for row in rows]
        finite_cases = sum(np.isfinite(value) for value in values)
        zero_cases = len(rows) - finite_cases
    output.append(
        {
            "group": group,
            "aggregation": aggregation,
            "metric": metric,
            "value": value,
            "numerator": "" if numerator is None else numerator,
            "denominator": "" if denominator is None else denominator,
            "case_count": len(rows),
            "finite_case_count": finite_cases,
            "zero_denominator_case_count": zero_cases,
        }
    )


def _summarize(rows: list[dict]) -> list[dict]:
    output: list[dict] = []
    for group, selected in _summary_groups(rows).items():
        if not selected:
            continue
        for method in METHODS:
            for metric in ("dice", "precision", "recall", "predicted_voxels"):
                field = f"{method}_{metric}"
                macro = _finite_mean([float(row[field]) for row in selected])
                _append_summary(
                    output, group, "case_macro", field, macro, None, None, selected, field
                )
            tp = sum(int(row[f"{method}_tp"]) for row in selected)
            fp = sum(int(row[f"{method}_fp"]) for row in selected)
            fn = sum(int(row[f"{method}_fn"]) for row in selected)
            pred = tp + fp
            gt = tp + fn
            dice_den = 2 * tp + fp + fn
            micro_values = {
                "dice": 1.0 if dice_den == 0 else _safe_ratio(2 * tp, dice_den),
                "precision": (
                    1.0 if pred == 0 and gt == 0 else 0.0 if pred == 0 else _safe_ratio(tp, pred)
                ),
                "recall": 1.0 if gt == 0 else _safe_ratio(tp, gt),
                "predicted_voxels": float(pred),
            }
            denominators = {
                "dice": dice_den,
                "precision": pred,
                "recall": gt,
                "predicted_voxels": None,
            }
            numerators = {
                "dice": 2 * tp,
                "precision": tp,
                "recall": tp,
                "predicted_voxels": pred,
            }
            for metric, value in micro_values.items():
                _append_summary(
                    output, group, "voxel_micro", f"{method}_{metric}", value,
                    numerators[metric], denominators[metric], selected,
                )

        for view_index in range(1, 11):
            for metric in ("dice", "precision", "recall", "predicted_voxels"):
                field = f"image_view_{view_index}_{metric}"
                _append_summary(
                    output, group, "case_macro", field,
                    _finite_mean([float(row[field]) for row in selected]),
                    None, None, selected, field,
                )
            view_tp = sum(int(row[f"image_view_{view_index}_tp"]) for row in selected)
            view_fp = sum(int(row[f"image_view_{view_index}_fp"]) for row in selected)
            view_fn = sum(int(row[f"image_view_{view_index}_fn"]) for row in selected)
            view_pred = view_tp + view_fp
            view_gt = view_tp + view_fn
            for metric, value, numerator, denominator in (
                ("dice", _safe_ratio(2 * view_tp, 2 * view_tp + view_fp + view_fn),
                 2 * view_tp, 2 * view_tp + view_fp + view_fn),
                ("precision", _safe_ratio(view_tp, view_pred), view_tp, view_pred),
                ("recall", _safe_ratio(view_tp, view_gt), view_tp, view_gt),
                ("predicted_voxels", float(view_pred), view_pred, None),
            ):
                _append_summary(
                    output, group, "voxel_micro",
                    f"image_view_{view_index}_{metric}", value,
                    numerator, denominator, selected,
                )

        for support_group in ("image_only", "prompt_only", "both_supported"):
            for metric in ("candidate_voxels", "true_foreground_voxels", "false_foreground_voxels", "precision", "fn_coverage"):
                field = f"{support_group}_{metric}"
                _append_summary(
                    output, group, "case_macro", field,
                    _finite_mean([float(row[field]) for row in selected]),
                    None, None, selected, field,
                )
            candidates = sum(int(row[f"{support_group}_candidate_voxels"]) for row in selected)
            positives = sum(int(row[f"{support_group}_true_foreground_voxels"]) for row in selected)
            fn_total = sum(int(row["original_fn_voxels"]) for row in selected)
            for metric, numerator, denominator in (
                ("precision", positives, candidates),
                ("fn_coverage", positives, fn_total),
            ):
                _append_summary(
                    output, group, "voxel_micro", f"{support_group}_{metric}",
                    _safe_ratio(numerator, denominator), numerator, denominator, selected,
                )

        macro_fields = (
            "candidate_precision",
            "fn_coverage",
            "recoverable_fn_ratio",
            "unrecoverable_fn_ratio",
            "oracle_recovery_dice",
            "ignored_candidate_precision",
            "ignored_candidate_fn_coverage",
            "supervised_background_candidate_precision",
            "supervised_background_fn_coverage",
            "p3a_mask_recoverable_fn_coverage",
        )
        for field in macro_fields:
            value = _finite_mean([float(row[field]) for row in selected])
            _append_summary(
                output, group, "case_macro", field, value, None, None, selected, field
            )

        count_fields = (
            "original_fn_voxels",
            "candidate_voxels",
            "candidate_true_foreground_voxels",
            "candidate_false_foreground_voxels",
            "recoverable_fn_voxels",
            "unrecoverable_fn_voxels",
            "ignored_candidate_voxels",
            "ignored_candidate_true_fn_voxels",
            "supervised_background_candidate_voxels",
            "supervised_background_true_fn_voxels",
            "p3a_mask_recoverable_fn_voxels",
        )
        for field in count_fields:
            macro_value = float(np.mean([int(row[field]) for row in selected]))
            total_value = int(sum(int(row[field]) for row in selected))
            _append_summary(
                output, group, "case_macro", field, macro_value,
                None, None, selected, field,
            )
            _append_summary(
                output, group, "voxel_micro", field, float(total_value),
                total_value, None, selected,
            )

        candidate = sum(int(row["candidate_voxels"]) for row in selected)
        candidate_true = sum(
            int(row["candidate_true_foreground_voxels"]) for row in selected
        )
        original_fn = sum(int(row["original_fn_voxels"]) for row in selected)
        recoverable = sum(int(row["recoverable_fn_voxels"]) for row in selected)
        unrecoverable = sum(int(row["unrecoverable_fn_voxels"]) for row in selected)
        ignored = sum(int(row["ignored_candidate_voxels"]) for row in selected)
        ignored_true = sum(
            int(row["ignored_candidate_true_fn_voxels"]) for row in selected
        )
        supervised = sum(
            int(row["supervised_background_candidate_voxels"]) for row in selected
        )
        supervised_true = sum(
            int(row["supervised_background_true_fn_voxels"]) for row in selected
        )
        p3a_recoverable = sum(int(row["p3a_mask_recoverable_fn_voxels"]) for row in selected)
        oracle_tp = sum(int(row["oracle_tp"]) for row in selected)
        oracle_fp = sum(int(row["oracle_fp"]) for row in selected)
        oracle_fn = sum(int(row["oracle_fn"]) for row in selected)
        micro = {
            "candidate_precision": (candidate_true, candidate),
            "fn_coverage": (candidate_true, original_fn),
            "recoverable_fn_ratio": (recoverable, original_fn),
            "unrecoverable_fn_ratio": (unrecoverable, original_fn),
            "oracle_recovery_dice": (
                2 * oracle_tp, 2 * oracle_tp + oracle_fp + oracle_fn
            ),
            "ignored_candidate_precision": (ignored_true, ignored),
            "ignored_candidate_fn_coverage": (ignored_true, original_fn),
            "supervised_background_candidate_precision": (
                supervised_true, supervised
            ),
            "supervised_background_fn_coverage": (
                supervised_true, original_fn
            ),
            "p3a_mask_recoverable_fn_coverage": (p3a_recoverable, recoverable),
        }
        for metric, (numerator, denominator) in micro.items():
            value = (
                1.0
                if metric == "oracle_recovery_dice" and denominator == 0
                else _safe_ratio(numerator, denominator)
            )
            _append_summary(
                output, group, "voxel_micro", metric, value,
                numerator, denominator, selected,
            )
    return output


def _plot(summary: list[dict], output_dir: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure_dir = output_dir / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)

    def value(group: str, aggregation: str, metric: str) -> float:
        return next(
            float(row["value"])
            for row in summary
            if row["group"] == group
            and row["aggregation"] == aggregation
            and row["metric"] == metric
        )

    labels = [
        "Original", "Image Union", "Prompt Union", "+Image", "+Prompt",
        "Image+Prompt", "All",
    ]
    for metric in ("dice", "precision", "recall"):
        fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
        for axis, aggregation in zip(axes, ("case_macro", "voxel_micro"), strict=True):
            values = [value("all101", aggregation, f"{method}_{metric}") for method in METHODS]
            axis.bar(labels, values)
            axis.set_ylim(0.0, 1.0)
            axis.tick_params(axis="x", rotation=25)
            axis.set_title(aggregation.replace("_", " "))
            axis.set_ylabel(metric.capitalize())
        fig.suptitle(f"Multi-view union {metric}")
        fig.tight_layout()
        fig.savefig(figure_dir / f"union_{metric}.png", dpi=180)
        plt.close(fig)

    groups = ["all101", "high59", "low42", "original_empty", "original_nonempty", "original_tp_and_fn"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    for axis, metric in zip(axes, ("candidate_precision", "fn_coverage"), strict=True):
        macro = [value(group, "case_macro", metric) for group in groups]
        micro = [value(group, "voxel_micro", metric) for group in groups]
        positions = np.arange(len(groups))
        axis.bar(positions - 0.18, macro, 0.36, label="case macro")
        axis.bar(positions + 0.18, micro, 0.36, label="voxel micro")
        axis.set_xticks(positions, groups, rotation=30, ha="right")
        axis.set_ylim(0.0, 1.0)
        axis.set_title(metric.replace("_", " "))
        axis.legend()
    fig.tight_layout()
    fig.savefig(figure_dir / "candidate_recovery.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    split_metrics = (
        ("ignored_candidate_precision", "supervised_background_candidate_precision"),
        ("ignored_candidate_fn_coverage", "supervised_background_fn_coverage"),
    )
    for axis, metrics in zip(axes, split_metrics, strict=True):
        axis.bar(
            ["Ignored", "Supervised as BG"],
            [value("all101", "voxel_micro", metric) for metric in metrics],
        )
        axis.set_ylim(0.0, 1.0)
        axis.set_title("Precision" if "precision" in metrics[0] else "Original FN coverage")
    fig.tight_layout()
    fig.savefig(figure_dir / "p3a_candidate_split.png", dpi=180)
    plt.close(fig)


def _write_report(
    output_dir: Path, summary: list[dict], cache_audit: dict, case_count: int
) -> None:
    lookup = {
        (row["group"], row["aggregation"], row["metric"]): float(row["value"])
        for row in summary
    }
    lines = [
        "# P3a multi-view foreground recovery upper-bound analysis",
        "",
        "No training, threshold search, or model update was performed. Candidate regions use only cached frozen-source predictions; GT is read after candidate and P3a mask construction for offline evaluation.",
        "",
        f"- Cases: {case_count}",
        f"- Supplemental inference cases: {cache_audit['supplemental_inference_cases']}",
        "- Binarization threshold: 0.5",
        "- Image views: 10; Prompt views: 4",
        "",
        "## All-101 headline results",
        "",
        "| Aggregation | Original Dice | Image Union Dice | Prompt Union Dice | All Union Dice | Candidate Precision | FN Coverage | Oracle Recovery Dice |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for aggregation in ("case_macro", "voxel_micro"):
        lines.append(
            "| {} | {:.6f} | {:.6f} | {:.6f} | {:.6f} | {:.6f} | {:.6f} | {:.6f} |".format(
                aggregation,
                lookup[("all101", aggregation, "original_dice")],
                lookup[("all101", aggregation, "image_union_dice")],
                lookup[("all101", aggregation, "prompt_union_dice")],
                lookup[("all101", aggregation, "all_union_dice")],
                lookup[("all101", aggregation, "candidate_precision")],
                lookup[("all101", aggregation, "fn_coverage")],
                lookup[("all101", aggregation, "oracle_recovery_dice")],
            )
        )
    lines.extend(
        [
            "",
            "## Denominator-zero conventions",
            "",
            "For empty GT and empty prediction, Dice/Precision/Recall are 1. If GT is nonempty and prediction is empty, Dice and Precision are 0. Recall is 1 when GT is empty. Candidate Precision and FN Coverage are NaN when their candidate or original-FN denominator is zero; macro averages exclude NaN and report finite/zero-denominator case counts in `summary_long.csv`. Micro values pool voxel counts before division.",
            "",
            "## Outputs",
            "",
            "- `per_case_recovery.csv`: complete per-case counts and metrics.",
            "- `summary_long.csv`: macro and micro group summaries.",
            "- `figures/`: union performance, recovery, and P3a split plots.",
            "- `fixed_p3a_masks/`: fixed masks rebuilt from the existing source and PE caches.",
            "- `union_masks/image_union/*.nii.gz`: Image-view union masks in original image space.",
            "- `union_masks/prompt_union/*.nii.gz`: Prompt-view union masks in original image space.",
            "- `union_masks/image_prompt_union/*.nii.gz`: Image+Prompt union masks in original image space.",
        ]
    )
    (output_dir / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="P3a multi-view recovery upper bound")
    parser.add_argument("--config", type=Path, default=Path("configs/otsu_p3a_pe.yaml"))
    parser.add_argument(
        "--benchmark-root",
        type=Path,
        default=Path("analysis/hierarchical_uncertainty/stage1_image_level"),
    )
    parser.add_argument(
        "--benchmark-config",
        type=Path,
        default=Path("configs/response_routing_liver_cancer_E.yaml"),
    )
    parser.add_argument("--gt-dir", type=Path, required=True)
    parser.add_argument("--pixel-pe-cache-dir", type=Path)
    parser.add_argument("--historical-cache-dir", type=Path)
    parser.add_argument("--devices", type=int, nargs="+", default=(0, 1))
    parser.add_argument(
        "--reference-dir", type=Path, default=Path("/home/ubuntu/zy/pythoncode/sfda/CUE-SFDA")
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("analysis/p3a_multiview_recovery"),
    )
    args = parser.parse_args()
    benchmark_root = (ROOT / args.benchmark_root).resolve() if not args.benchmark_root.is_absolute() else args.benchmark_root.resolve()
    probability_dir = benchmark_root / "probabilities"
    output_dir = (ROOT / args.output_dir).resolve() if not args.output_dir.is_absolute() else args.output_dir.resolve()
    gt_dir = args.gt_dir.expanduser().resolve()
    historical_probability_dir = (
        None if args.historical_cache_dir is None
        else args.historical_cache_dir.expanduser().resolve()
    )
    config = load_config(args.config)
    train_cases, _ = load_split(config["data"]["image_dir"], config["data"]["split_json"])
    cache_audit = _ensure_probability_cache(
        train_cases,
        probability_dir,
        benchmark_root,
        gt_dir,
        list(args.devices),
        args.benchmark_config.resolve(),
        args.reference_dir.resolve(),
    )
    config["otsu_self_training"]["source_probability_dir"] = str(probability_dir)
    pe_dir = args.pixel_pe_cache_dir or Path(config["otsu_self_training"]["pixel_pe_cache_dir"])
    if not pe_dir.is_absolute():
        pe_dir = (ROOT / pe_dir).resolve()
    config["otsu_self_training"]["pixel_pe_cache_dir"] = str(pe_dir)
    score_csv = Path(config["otsu_self_training"]["p0_partition_scores_csv"])
    if not score_csv.is_absolute():
        score_csv = (ROOT / score_csv).resolve()
    config["otsu_self_training"]["p0_partition_scores_csv"] = str(score_csv)
    mask_dir = output_dir / "fixed_p3a_masks"
    union_mask_dir = output_dir / "union_masks"
    build_fixed_otsu_masks(config, train_cases, mask_dir)
    quality_groups, _ = load_pairwise_hard_partition(
        score_csv, train_cases, prompt_weight=0.6
    )
    reader = NibabelIOWithReorient()
    rows = [
        _analyze_case(
            case,
            probability_dir,
            mask_dir,
            union_mask_dir,
            gt_dir,
            reader,
            quality_groups[case.name],
            historical_probability_dir,
        )
        for case in sorted(train_cases, key=lambda item: item.name)
    ]
    summary = _summarize(rows)
    output_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(output_dir / "per_case_recovery.csv", rows)
    _write_csv(output_dir / "summary_long.csv", summary)
    (output_dir / "cache_audit.json").write_text(
        json.dumps(cache_audit, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    _plot(summary, output_dir)
    _write_report(output_dir, summary, cache_audit, len(rows))


if __name__ == "__main__":
    main()
