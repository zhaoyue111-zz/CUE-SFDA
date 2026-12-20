#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import chisquare
from nnunetv2.imageio.nibabel_reader_writer import NibabelIOWithReorient
from nnunetv2.preprocessing.cropping.cropping import crop_to_nonzero


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_rows(path: Path, rows: list[dict]) -> None:
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def summary_value(path: Path, group: str, aggregation: str, metric: str) -> float:
    rows = read_rows(path)
    matches = [
        row for row in rows
        if row.get("group") == group
        and row.get("aggregation") == aggregation
        and row.get("metric") == metric
    ]
    if len(matches) != 1:
        raise ValueError(f"Expected one summary row for {(group, aggregation, metric)} in {path}")
    return float(matches[0]["value"])


def rdf_row(path: Path, method: str, aggregation: str) -> dict[str, str]:
    matches = [
        row for row in read_rows(path)
        if row["support_group"] == "all"
        and row["method"] == method
        and row["aggregation"] == aggregation
    ]
    if len(matches) != 1:
        raise ValueError(f"Expected one RDF row for {(method, aggregation)} in {path}")
    return matches[0]


def image_only_reference(
    old_cache_dir: Path, image_dir: Path, gt_dir: Path, case_ids: list[str]
) -> dict[tuple[str, str], float]:
    reader = NibabelIOWithReorient()
    totals = {name: {"voxels": 0, "positive": 0, "fn": 0} for name in ("image_only", "prompt_only", "both_supported")}
    union_metrics = {name: {"tp": 0, "fp": 0, "fn": 0, "case_dice": []} for name in ("image_union", "prompt_union")}
    case_values: dict[tuple[str, str], list[float]] = {
        (aggregation, f"{name}_{metric}"): []
        for aggregation in ("case_macro", "voxel_micro")
        for name in totals
        for metric in ("precision", "fn_coverage")
    }
    for case_id in case_ids:
        with np.load(old_cache_dir / f"{case_id}.npz", allow_pickle=False) as z:
            original = z["original"].astype(np.float32, copy=False)
            image_views = z["image_views"].astype(np.float32, copy=False)
            prompt_views = z["prompt_views"].astype(np.float32, copy=False)
        if original.ndim == 4:
            original = original[0]
        original = original >= 0.5
        image_union = (image_views >= 0.5).any(axis=0)
        prompt_union = (prompt_views >= 0.5).any(axis=0)
        image, _ = reader.read_images([str(image_dir / f"{case_id}.nii.gz")])
        label, _ = reader.read_seg(str(gt_dir / f"{case_id}.nii.gz"))
        _, cropped_gt, _ = crop_to_nonzero(image.astype(np.float32, copy=False), label)
        ground_truth = np.squeeze(cropped_gt) > 0
        if ground_truth.shape != original.shape:
            raise ValueError(f"Old cache/GT ROI mismatch for {case_id}")
        original_fn = ~original & ground_truth
        for name, prediction in (("image_union", image_union), ("prompt_union", prompt_union)):
            tp = int((prediction & ground_truth).sum())
            fp = int((prediction & ~ground_truth).sum())
            fn = int((~prediction & ground_truth).sum())
            union_metrics[name]["tp"] += tp
            union_metrics[name]["fp"] += fp
            union_metrics[name]["fn"] += fn
            denominator = 2 * tp + fp + fn
            union_metrics[name]["case_dice"].append(2 * tp / denominator if denominator else 1.0)
        candidate = (original | image_union | prompt_union) & ~original
        groups = {
            "image_only": candidate & image_union & ~prompt_union,
            "prompt_only": candidate & prompt_union & ~image_union,
            "both_supported": candidate & image_union & prompt_union,
        }
        for name, region in groups.items():
            count = int(region.sum())
            positive = int((region & ground_truth).sum())
            fn_count = int(original_fn.sum())
            totals[name]["voxels"] += count
            totals[name]["positive"] += positive
            totals[name]["fn"] += fn_count
            case_values[("case_macro", f"{name}_precision")].append(positive / count if count else float("nan"))
            case_values[("case_macro", f"{name}_fn_coverage")].append(positive / fn_count if fn_count else float("nan"))
    output = {}
    for name, counts in totals.items():
        output[("voxel_micro", f"{name}_precision")] = counts["positive"] / counts["voxels"] if counts["voxels"] else float("nan")
        output[("voxel_micro", f"{name}_fn_coverage")] = counts["positive"] / counts["fn"] if counts["fn"] else float("nan")
        for metric in ("precision", "fn_coverage"):
            vals = [x for x in case_values[("case_macro", f"{name}_{metric}")] if np.isfinite(x)]
            output[("case_macro", f"{name}_{metric}")] = float(np.mean(vals)) if vals else float("nan")
    for name, counts in union_metrics.items():
        denominator = 2 * counts["tp"] + counts["fp"] + counts["fn"]
        output[("case_macro", f"{name}_dice")] = float(np.mean(counts["case_dice"]))
        output[("voxel_micro", f"{name}_dice")] = 2 * counts["tp"] / denominator if denominator else 1.0
    return output


def metric_rows(old_root: Path, old_rdf: Path, old_cache: Path,
                image_dir: Path, gt_dir: Path, new_root: Path) -> list[dict]:
    old_mv = old_root / "per_case_recovery.csv"
    new_mv = new_root / "multiview_recovery" / "per_case_recovery.csv"
    rows: list[dict] = []
    old_cases = read_rows(old_mv)
    old_support = image_only_reference(
        old_cache, image_dir, gt_dir, [row["case_id"].removesuffix(".nii.gz") for row in old_cases]
    )
    for aggregation in ("case_macro", "voxel_micro"):
        for metric in (
            "candidate_precision", "fn_coverage", "oracle_recovery_dice",
            "image_union_dice", "prompt_union_dice", "all_union_dice",
            "image_only_precision", "image_only_fn_coverage",
            "prompt_only_precision", "prompt_only_fn_coverage",
            "both_supported_precision", "both_supported_fn_coverage",
        ):
            new_value = summary_value(new_mv.parent / "summary_long.csv", "all101", aggregation, metric)
            if metric.startswith(("image_only_", "prompt_only_", "both_supported_")) or metric in {"image_union_dice", "prompt_union_dice"}:
                old_value = old_support[(aggregation, metric)]
            else:
                old_value = summary_value(old_mv.parent / "summary_long.csv", "all101", aggregation, metric)
            rows.append({"section": "multiview", "aggregation": aggregation,
                         "metric": metric, "old": old_value, "new": new_value,
                         "delta_new_minus_old": new_value - old_value})
    old_rdf_dir = old_rdf
    old_rdf = old_rdf_dir / "summary_metrics.csv"
    new_rdf = new_root / "rdf_recovery" / "summary_metrics.csv"
    for method in ("baseline", "R0", "R0-balanced", "R1", "R2", "R3", "R3-active"):
        for aggregation in ("case_macro", "voxel_micro"):
            old_row = rdf_row(old_rdf, method, aggregation)
            new_row = rdf_row(new_rdf, method, aggregation)
            for metric in ("auroc", "average_precision"):
                old_value, new_value = float(old_row[metric]), float(new_row[metric])
                rows.append({"section": f"rdf:{method}", "aggregation": aggregation,
                             "metric": metric, "old": old_value, "new": new_value,
                             "delta_new_minus_old": new_value - old_value})
            for recall in ("0.25", "0.50", "0.75", "0.90"):
                metric = f"precision_at_candidate_recall_{recall}"
                old_value, new_value = float(old_row[metric]), float(new_row[metric])
                rows.append({"section": f"rdf:{method}", "aggregation": aggregation,
                             "metric": metric, "old": old_value, "new": new_value,
                             "delta_new_minus_old": new_value - old_value})
            for recall in ("0.05", "0.10", "0.15", "0.20"):
                metric = f"precision_at_total_fn_recovery_recall_{recall}"
                old_value, new_value = float(old_row[metric]), float(new_row[metric])
                rows.append({"section": f"rdf:{method}", "aggregation": aggregation,
                             "metric": metric, "old": old_value, "new": new_value,
                             "delta_new_minus_old": new_value - old_value})
    old_corr = {r["predictor"]: float(r["spearman"]) for r in read_rows(old_rdf_dir / "within_region_correlation_summary.csv") if r["aggregation"] == "region_macro"}
    new_corr = {r["predictor"]: float(r["spearman"]) for r in read_rows(new_root / "rdf_recovery" / "within_region_correlation_summary.csv") if r["aggregation"] == "region_macro"}
    for predictor in ("reliability", "diversity", "R0-balanced_weight", "R1_weight", "R2_weight", "R3_weight"):
        old_value, new_value = old_corr[predictor], new_corr[predictor]
        rows.append({"section": "within_region_spearman", "aggregation": "region_macro",
                     "metric": predictor, "old": old_value, "new": new_value,
                     "delta_new_minus_old": new_value - old_value})
    return rows


def augmentation_sampling(new_root: Path) -> tuple[list[dict], dict]:
    probability_dir = new_root / "benchmark" / "probabilities"
    per_case = []
    totals = {"gamma": 0, "brightness": 0, "gaussian_noise": 0}
    total_expected = 0
    for path in sorted(probability_dir.glob("*.npz")):
        with np.load(path, allow_pickle=False) as payload:
            metadata = json.loads(str(payload["metadata"].item()))
        if metadata.get("uncertainty_view_mode") != "single_photometric":
            raise ValueError(f"Unexpected augmentation mode in {path.name}")
        counts = metadata.get("image_view_augmentation_type_counts", {})
        case = {kind: int(counts.get(kind, 0)) for kind in totals}
        expected = int(metadata["patch_count"]) * int(metadata["image_view_count"])
        observed = sum(case.values())
        if observed != expected:
            raise ValueError(f"Enhancement count mismatch in {path.name}: {observed} != {expected}")
        if int(metadata["image_view_count"]) != 10:
            raise ValueError(f"Expected 10 image views in {path.name}")
        totals = {kind: totals[kind] + case[kind] for kind in totals}
        total_expected += expected
        per_case.append({"case_id": metadata["case_id"], "patch_count": metadata["patch_count"],
                         "view_count": metadata["image_view_count"], **case,
                         "sampled_view_total": observed, "expected_view_total": expected,
                         "single_transform_per_view_verified": int(observed == expected)})
    if len(per_case) != 101:
        raise ValueError(f"Expected 101 generated probability files, found {len(per_case)}")
    chi2, p_value = chisquare([totals[kind] for kind in totals])
    summary = {"case_count": len(per_case), "counts": totals,
               "sampled_view_total": sum(totals.values()),
               "expected_view_total": total_expected,
               "single_transform_per_view_verified": sum(
                   row["single_transform_per_view_verified"] for row in per_case
               ) == len(per_case),
               "equal_probability_chi_square": float(chi2),
               "equal_probability_p_value": float(p_value)}
    return per_case, summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--new-root", type=Path, required=True)
    parser.add_argument("--old-multiview", type=Path, required=True)
    parser.add_argument("--old-rdf", type=Path, required=True)
    parser.add_argument("--old-cache", type=Path, default=Path("analysis/hierarchical_uncertainty/stage1_image_level/probabilities"))
    parser.add_argument("--image-dir", type=Path, default=Path("/data/hilab/datasets/WCH_MRI145/DWI/images"))
    parser.add_argument("--gt-dir", type=Path, default=Path("/data/hilab/datasets/WCH_MRI145/DWI/labels"))
    args = parser.parse_args()
    new_root = args.new_root.resolve()
    old_root = args.old_multiview.resolve()
    old_rdf = args.old_rdf.resolve()
    rows = metric_rows(old_root, old_rdf, args.old_cache.resolve(),
                       args.image_dir.resolve(), args.gt_dir.resolve(), new_root)
    write_rows(new_root / "comparison_summary.csv", rows)
    sampling_rows, sampling = augmentation_sampling(new_root)
    write_rows(new_root / "augmentation_sampling_counts.csv", sampling_rows)
    (new_root / "augmentation_sampling_summary.json").write_text(
        json.dumps(sampling, indent=2) + "\n", encoding="utf-8"
    )

    lookup = {(r["section"], r["aggregation"], r["metric"]): r for r in rows}
    lines = [
        "# Single augmentation P3a diagnostic: old vs new",
        "",
        "The old results are `p3a_multiview_recovery` and `p3a_rdf_recovery_gpu0`; the new run uses independently regenerated Image predictions, copied historical Original and Prompt predictions, and new P3a PE masks.",
        "",
        "## Candidate recovery",
        "",
        "| Aggregation | Metric | Old | New | Delta |",
        "|---|---|---:|---:|---:|",
    ]
    for aggregation in ("case_macro", "voxel_micro"):
        for metric in ("image_only_precision", "image_only_fn_coverage", "prompt_only_precision", "prompt_only_fn_coverage", "both_supported_precision", "both_supported_fn_coverage", "candidate_precision", "fn_coverage", "oracle_recovery_dice", "image_union_dice", "prompt_union_dice", "all_union_dice"):
            r = lookup[("multiview", aggregation, metric)]
            lines.append(f"| {aggregation} | {metric} | {r['old']:.6f} | {r['new']:.6f} | {r['delta_new_minus_old']:+.6f} |")
    lines += ["", "### New individual Image view quality", "",
              "| View | Dice macro | Precision macro | Recall macro | Predicted foreground voxels macro |",
              "|---:|---:|---:|---:|---:|"]
    new_summary_path = new_root / "multiview_recovery" / "summary_long.csv"
    for view_index in range(1, 11):
        values = [summary_value(new_summary_path, "all101", "case_macro", f"image_view_{view_index}_{metric}")
                  for metric in ("dice", "precision", "recall", "predicted_voxels")]
        lines.append(f"| {view_index} | {values[0]:.6f} | {values[1]:.6f} | {values[2]:.6f} | {values[3]:.1f} |")
    lines += ["", "### P3a mask coverage of recoverable FN", "",
              "| Aggregation | New coverage |",
              "|---|---:|"]
    for aggregation in ("case_macro", "voxel_micro"):
        value = summary_value(new_summary_path, "all101", aggregation, "p3a_mask_recoverable_fn_coverage")
        lines.append(f"| {aggregation} | {value:.6f} |")
    lines += ["", "## RDF method checks", "", "| Aggregation | Measure | Old | New | Delta |", "|---|---|---:|---:|---:|"]
    for aggregation in ("case_macro", "voxel_micro"):
        for metric in ("precision_at_candidate_recall_0.50", "precision_at_total_fn_recovery_recall_0.10", "average_precision"):
            r3 = lookup[("rdf:R3", aggregation, metric)]
            r0b = lookup[("rdf:R0-balanced", aggregation, metric)]
            lines.append(f"| {aggregation} | R3 {metric} | {r3['old']:.6f} | {r3['new']:.6f} | {r3['delta_new_minus_old']:+.6f} |")
            lines.append(f"| {aggregation} | R0-balanced {metric} | {r0b['old']:.6f} | {r0b['new']:.6f} | {r0b['delta_new_minus_old']:+.6f} |")
    lines += ["", "### R3 minus R0-balanced at matched recall", "",
              "| Aggregation | Operating point | Old difference | New difference |",
              "|---|---|---:|---:|"]
    for aggregation in ("case_macro", "voxel_micro"):
        for metric in ("precision_at_candidate_recall_0.25", "precision_at_candidate_recall_0.50",
                       "precision_at_candidate_recall_0.75", "precision_at_candidate_recall_0.90",
                       "precision_at_total_fn_recovery_recall_0.05", "precision_at_total_fn_recovery_recall_0.10",
                       "precision_at_total_fn_recovery_recall_0.15", "precision_at_total_fn_recovery_recall_0.20"):
            old_delta = lookup[("rdf:R3", aggregation, metric)]["old"] - lookup[("rdf:R0-balanced", aggregation, metric)]["old"]
            new_delta = lookup[("rdf:R3", aggregation, metric)]["new"] - lookup[("rdf:R0-balanced", aggregation, metric)]["new"]
            lines.append(f"| {aggregation} | {metric.removeprefix('precision_at_')} | {old_delta:+.6f} | {new_delta:+.6f} |")
    lines += ["", "## Reliability and Diversity", "", "| Predictor | Old within-region Spearman | New | Delta |", "|---|---:|---:|---:|"]
    for predictor in ("reliability", "diversity", "R0-balanced_weight", "R1_weight", "R2_weight", "R3_weight"):
        r = lookup[("within_region_spearman", "region_macro", predictor)]
        lines.append(f"| {predictor} | {r['old']:.6f} | {r['new']:.6f} | {r['delta_new_minus_old']:+.6f} |")
    lines += ["", "## Enhancement sampling", "", f"- Cases: {sampling['case_count']}",
              f"- Per-view single-transform check: {sampling['single_transform_per_view_verified']}",
              f"- Sample totals: {sampling['counts']}",
              f"- Total sampled views / expected: {sampling['sampled_view_total']} / {sampling['expected_view_total']}",
              f"- Equal-probability chi-square p-value: {sampling['equal_probability_p_value']:.6g}",
              "", "`comparison_summary.csv` contains deltas for every RDF method at all requested fixed Candidate Recall and Total FN Recovery Recall points. `augmentation_sampling_counts.csv` has per-case counts.", ""]
    (new_root / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
