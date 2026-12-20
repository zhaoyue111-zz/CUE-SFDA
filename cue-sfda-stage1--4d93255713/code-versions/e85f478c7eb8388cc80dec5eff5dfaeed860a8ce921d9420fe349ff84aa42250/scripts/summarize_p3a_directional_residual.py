#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

METRICS = (
    "mean_dice", "mean_iou", "mean_precision", "mean_recall", "mean_hd95", "mean_asd",
    "hd95_valid_cases", "asd_valid_cases", "mean_predicted_voxels",
    "mean_predicted_volume_mm3", "empty_prediction_cases", "case_count",
)
SPLITS = ("train", "test", "all")


def _read_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _as_float(row: dict, key: str):
    try:
        return float(row[key])
    except (KeyError, TypeError, ValueError):
        return None


def _normalize_summary(path: Path, method: str, iteration_hint: int | None = None) -> list[dict]:
    if not path.is_file():
        return []
    normalized = []
    for row in _read_csv(path):
        group = row.get("group", row.get("split", ""))
        if group not in SPLITS:
            continue
        iteration = int(row["iteration"]) if row.get("iteration", "") else iteration_hint
        if iteration is None:
            iteration = 300
        item = {"method": method, "iteration": int(iteration), "split": group}
        for key in METRICS:
            item[key] = _as_float(row, key)
            if key == "case_count" and item[key] is None:
                item[key] = _as_float(row, "num_cases")
        normalized.append(item)
    return normalized


def _history_curve(root: Path, method: str) -> list[dict]:
    return _normalize_summary(root / "metrics_summary.csv", method)


def _residual_curve(root: Path, method: str) -> list[dict]:
    curve = []
    for evaluation in sorted(root.glob("evaluations/iteration_*/metrics_summary.csv")):
        try:
            iteration = int(evaluation.parent.name.removeprefix("iteration_"))
        except ValueError:
            continue
        curve.extend(_normalize_summary(evaluation, method, iteration))
    return curve


def _p3a_300_curve(path: Path) -> list[dict]:
    return _normalize_summary(path, "P3a@300", 300)


def _aggregate_sum(rows: list[dict], keys: tuple[str, ...], tags: dict) -> dict:
    output = dict(tags)
    for key in keys:
        output[key] = sum(int(float(row.get(key, 0) or 0)) for row in rows)
    return output


def _assert_r1_spatial_protection(method: str, iteration: int, per_case: list[dict]) -> int:
    outside = sum(int(row.get("gate_outside_changed_voxels", 0) or 0) for row in per_case)
    if method.startswith("R1-") and outside:
        raise RuntimeError(f"{method} iteration {iteration} has {outside} gate-outside changes")
    return outside


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize historical, directional, residual and direct results")
    parser.add_argument("--directional-root", type=Path, default=Path("outputs/p3a_stage2_directional"))
    parser.add_argument("--residual-root", type=Path, default=Path("outputs/p3a_stage2_residual"))
    parser.add_argument("--historical-root", type=Path, default=Path("outputs/p3a_stage2_low_confidence"))
    parser.add_argument("--baseline-root", type=Path,
                        default=Path("outputs/p3a_stage2_low_confidence/baseline_iteration_000300"))
    parser.add_argument("--direct-root", type=Path, default=Path("outputs/p3a_stage2_residual/R-Direct"))
    parser.add_argument("--output", type=Path, default=Path("outputs/p3a_stage2_directional_residual"))
    args = parser.parse_args()
    out = args.output.expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)

    curves: list[dict] = []
    curves += _p3a_300_curve(args.baseline_root / "metrics_summary.csv")
    curves += _history_curve(args.historical_root / "S0", "S0")
    curves += _history_curve(args.historical_root / "S1", "S1")
    for method in ("S1-FP", "S1-FN"):
        curves += _history_curve(args.directional_root / method, method)
    for method in ("R1-FP", "R1-FN", "R1-Both"):
        curves += _residual_curve(args.residual_root / method, method)
    for method in ("R-Direct-FP", "R-Direct-FN", "R-Direct-Both"):
        path = args.direct_root / method / "metrics_summary.csv"
        if not path.is_file():
            path = args.direct_root / "metrics_summary.csv"
        curves += _normalize_summary(path, method, 300)

    unique = {}
    for row in curves:
        unique[(row["method"], row["iteration"], row["split"])] = row
    curves = sorted(unique.values(), key=lambda row: (row["method"], row["iteration"], row["split"]))
    _write_csv(out / "complete_curves.csv", curves)

    indexed = {(r["method"], r["iteration"], r["split"]): r for r in curves}
    delta_rows = []
    for row in curves:
        method, iteration, split = row["method"], row["iteration"], row["split"]
        references = ["S0", "S1"] if method not in {"S0", "S1", "P3a@300"} else []
        if method.startswith("R1-"):
            direct = "R-Direct-" + method.removeprefix("R1-")
            references.append(direct)
        for reference in references:
            ref_iter = 300 if reference.startswith("R-Direct-") or reference == "P3a@300" else iteration
            ref = indexed.get((reference, ref_iter, split))
            if not ref:
                continue
            result = {"method": method, "reference": reference, "iteration": iteration, "split": split}
            for metric in ("mean_dice", "mean_iou", "mean_precision", "mean_recall",
                           "mean_hd95", "mean_asd", "mean_predicted_volume_mm3"):
                left, right = row.get(metric), ref.get(metric)
                result[f"delta_{metric}"] = (float(left) - float(right)
                    if left is not None and right is not None else None)
            delta_rows.append(result)
    _write_csv(out / "paired_differences.csv", delta_rows)

    best_rows = []
    methods = sorted({row["method"] for row in curves})
    for method in methods:
        test_rows = [r for r in curves if r["method"] == method and r["split"] == "test"
                     and r.get("mean_dice") is not None]
        if not test_rows:
            continue
        peak = max(test_rows, key=lambda row: float(row["mean_dice"]))
        final = next((r for r in test_rows if int(r["iteration"]) == 600), None)
        best_rows.append({"method": method, "peak_test_dice": peak["mean_dice"],
                          "peak_iteration": peak["iteration"],
                          "final600_test_dice": final["mean_dice"] if final else None,
                          "final600_available": bool(final)})
    _write_csv(out / "peak_and_final.csv", best_rows)

    regional_rows, candidate_rows, resource_rows, consistency_rows = [], [], [], []
    for method in ("R1-FP", "R1-FN", "R1-Both"):
        root = args.residual_root / method
        for evaluation in sorted(root.glob("evaluations/iteration_*")):
            try:
                iteration = int(evaluation.name.removeprefix("iteration_"))
            except ValueError:
                continue
            per_case_path = evaluation / "metrics_per_case.csv"
            if per_case_path.is_file():
                per_case = _read_csv(per_case_path)
                _assert_r1_spatial_protection(method, iteration, per_case)
                if iteration == 300:
                    changes = sum(int(row.get("changed_voxels_vs_P3a300", 0) or 0) for row in per_case)
                    dice_error = max((abs(float(row["dice"]) - float(row["base_dice"]))
                                      for row in per_case if row.get("dice") and row.get("base_dice")), default=0.0)
                    if changes != 0 or dice_error > 1e-7:
                        raise RuntimeError(f"{method} zero-residual/base inference mismatch at iteration 300")
                    consistency_rows.append({"method": method, "iteration": iteration,
                        "binary_changed_voxels": changes, "max_case_dice_error": dice_error,
                        "base_equals_zero_residual": True})
            for filename, destination, grouping in (
                ("prediction_change_audit.csv", regional_rows, "region"),
                ("candidate_state_audit.csv", candidate_rows, "region"),
            ):
                audit_path = evaluation / filename
                if not audit_path.is_file():
                    continue
                audit = _read_csv(audit_path)
                groups = sorted({r.get(grouping, "") for r in audit})
                for group in groups:
                    selected = [r for r in audit if r.get(grouping) == group]
                    numeric = tuple(key for key in selected[0]
                        if key not in {"case", "split", "region", "gt_role"} and
                        all(str(r.get(key, "")).replace(".", "", 1).isdigit() for r in selected))
                    tags = {"method": method, "iteration": iteration, "region": group}
                    destination.append(_aggregate_sum(selected, numeric, tags))

    training_curves = {
        "S0": args.historical_root / "S0" / "training_curve.csv",
        "S1": args.historical_root / "S1" / "training_curve.csv",
        "S1-FP": args.directional_root / "S1-FP" / "training_curve.csv",
        "S1-FN": args.directional_root / "S1-FN" / "training_curve.csv",
        **{method: args.residual_root / method / "training_curve.csv"
           for method in ("R1-FP", "R1-FN", "R1-Both")},
    }
    for method, curve_path in training_curves.items():
        if not curve_path.is_file():
            continue
        rows = _read_csv(curve_path)
        resource_rows.append({"method": method, "iterations": len(rows),
            "successful_optimizer_steps": sum(int(r.get("optimizer_step_executed", 0) or 0) for r in rows),
            "effective_patches_total": sum(int(r.get("effective_patches", 0) or 0) for r in rows),
            "low_supervision_voxels_total": sum(int(r.get("low_patch_voxels", 0) or 0) for r in rows),
            "candidate_patch_voxels_total": sum(int(r.get("candidate_patch_voxels", 0) or 0) for r in rows),
            "max_gpu_peak_allocated_bytes": max((int(r.get("gpu_peak_allocated_bytes", 0) or 0) for r in rows), default=0),
            "max_cpu_maxrss_bytes": max((int(r.get("cpu_maxrss_bytes", 0) or 0) for r in rows), default=0)})
    _write_csv(out / "regional_changes.csv", regional_rows)
    _write_csv(out / "candidate_corrections.csv", candidate_rows)
    _write_csv(out / "resources.csv", resource_rows)
    _write_csv(out / "zero_residual_consistency.csv", consistency_rows)

    report = {
        "methods_with_curve_rows": {method: sum(r["method"] == method for r in curves) for method in methods},
        "methods_missing_curves": [method for method in ("P3a@300", "S0", "S1", "S1-FP", "S1-FN",
            "R1-FP", "R1-FN", "R1-Both", "R-Direct-FP", "R-Direct-FN", "R-Direct-Both")
            if method not in methods],
        "complete_curves_csv": str(out / "complete_curves.csv"),
        "peak_and_final_csv": str(out / "peak_and_final.csv"),
        "paired_differences_csv": str(out / "paired_differences.csv"),
        "regional_changes_csv": str(out / "regional_changes.csv"),
        "candidate_corrections_csv": str(out / "candidate_corrections.csv"),
        "resources_csv": str(out / "resources.csv"),
        "zero_residual_consistency_csv": str(out / "zero_residual_consistency.csv"),
    }
    (out / "summary_manifest.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
