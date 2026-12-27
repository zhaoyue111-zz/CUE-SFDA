#!/usr/bin/env python3
"""Summarize completed local-feature best evaluations and their fixed-volume analyses."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
import sys
sys.path.insert(0, str(ROOT / "src"))
from cue_sfda.dataset_io import load_split  # noqa: E402


def _read_case_metrics(path: Path) -> dict[str, dict]:
    if path.is_symlink() or not path.is_file():
        raise FileNotFoundError(f"Independent best per-case metrics are missing: {path}")
    with path.open("r", newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    result = {}
    numeric = {"dice", "precision", "recall", "tp", "fp", "fn", "hd95", "asd", "predicted_voxels"}
    for row in rows:
        converted = dict(row)
        for field in numeric:
            if field in row and row[field] not in {"", "None"}:
                value = float(row[field])
                converted[field] = value
            else:
                converted[field] = None
        result[str(row["case"])] = converted
    if len(result) != 44:
        raise ValueError(f"Expected 44 unique Validation44 metric rows in {path}")
    return result


def _finite_mean(rows: list[dict], field: str) -> float | None:
    values = [float(row[field]) for row in rows
              if row.get(field) is not None and math.isfinite(float(row[field]))]
    return sum(values) / len(values) if values else None


def _case_summary(by_case: dict[str, dict], names: list[str]) -> dict:
    rows = [by_case[name] for name in names if name in by_case]
    return {
        "case_count": len(rows),
        "mean_dice": _finite_mean(rows, "dice"),
        "mean_precision": _finite_mean(rows, "precision"),
        "mean_recall": _finite_mean(rows, "recall"),
        "mean_hd95_mm": _finite_mean(rows, "hd95"),
        "mean_asd_mm": _finite_mean(rows, "asd"),
        "mean_prediction_voxels": _finite_mean(rows, "predicted_voxels"),
        "tp": int(sum(int(row["tp"] or 0) for row in rows)),
        "fp": int(sum(int(row["fp"] or 0) for row in rows)),
        "fn": int(sum(int(row["fn"] or 0) for row in rows)),
        "hit_cases": int(sum(int(row["tp"] or 0) > 0 for row in rows)),
        "empty_prediction_cases": int(sum(int(row["predicted_voxels"] or 0) == 0 for row in rows)),
    }


def _read_route(path: Path) -> tuple[dict[str, str], set[str]]:
    with path.open("r", newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    routes = {str(row["case_id"]): str(row["assigned_branch"]) for row in rows}
    empty = {str(row["case_id"]) for row in rows if int(row.get("empty_prediction", 0)) == 1}
    return routes, empty


def _training_summary(path: Path) -> dict:
    if path.is_symlink() or not path.is_file():
        raise FileNotFoundError(f"Training log is missing: {path}")
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    active = [row.get("feature_auxiliary") for row in rows
              if isinstance(row.get("feature_auxiliary"), dict) and row["feature_auxiliary"].get("active")]
    raw = [float(row["raw_feature_gradient_norm"]) for row in active
           if row.get("raw_feature_gradient_norm") is not None]
    weighted = [float(row["weighted_feature_gradient_norm"]) for row in active
                if row.get("weighted_feature_gradient_norm") is not None]
    multipliers = [float(row["gradient_multiplier"]) for row in active
                   if row.get("gradient_multiplier") is not None]
    recovery_preclip, base_preclip, recovery_update, base_update = [], [], [], []
    conflict_removed, conflict_delta = 0, []
    for row in rows:
        norms = row.get("base_recovery_gradient_norms") or {}
        updates = row.get("base_recovery_update_l2") or {}
        if norms.get("recovery") is not None:
            recovery_preclip.append(float(norms["recovery"]))
        if norms.get("base") is not None:
            base_preclip.append(float(norms["base"]))
        if updates.get("recovery") is not None:
            recovery_update.append(float(updates["recovery"]))
        if updates.get("base") is not None:
            base_update.append(float(updates["base"]))
        conflict_removed += int(row.get("feature_conflict_removed_voxels", 0))
        if row.get("feature_conflict_n1_loss_delta") is not None:
            conflict_delta.append(float(row["feature_conflict_n1_loss_delta"]))
    return {
        "training_rows": len(rows), "feature_active_rows": len(active),
        "raw_feature_gradient_mean": _finite_mean([{"x": value} for value in raw], "x"),
        "raw_feature_gradient_max": max(raw) if raw else None,
        "weighted_feature_gradient_mean": _finite_mean([{"x": value} for value in weighted], "x"),
        "weighted_feature_gradient_max": max(weighted) if weighted else None,
        "gradient_multiplier_mean": sum(multipliers) / len(multipliers) if multipliers else None,
        "recovery_preclip_gradient_mean": sum(recovery_preclip) / len(recovery_preclip) if recovery_preclip else None,
        "base_preclip_gradient_mean": sum(base_preclip) / len(base_preclip) if base_preclip else None,
        "recovery_parameter_update_l2_mean": sum(recovery_update) / len(recovery_update) if recovery_update else None,
        "base_parameter_update_l2_mean": sum(base_update) / len(base_update) if base_update else None,
        "conflict_reliable_background_voxels_removed": conflict_removed,
        "conflict_n1_loss_delta_mean": sum(conflict_delta) / len(conflict_delta) if conflict_delta else None,
    }


def _component_summary(topk_cases: dict[str, dict], names: list[str]) -> dict:
    rows = [topk_cases[name]["connected_component_false_positives"]
            for name in names if name in topk_cases]
    fields = ("prediction_components", "gt_intersecting_components", "fully_disjoint_fp_components",
              "gt_intersecting_component_voxels", "gt_intersecting_component_fp_voxels",
              "fully_disjoint_fp_component_voxels")
    return {"case_count": len(rows), **{field: int(sum(int(row[field]) for row in rows)) for field in fields}}


def _region_changes(path: Path) -> dict:
    if path.is_symlink() or not path.is_file():
        raise FileNotFoundError(f"Independent best R_bg/U/R_fg summary is missing: {path}")
    raw = json.loads(path.read_text(encoding="utf-8"))
    r, rb, u = raw["R"], raw["RB"], raw["non_reliable"]
    fields = ("voxels", "true_background_voxels", "student_tp", "student_fp", "student_fn",
              "w_tp", "w_fp", "w_fn", "net_prediction_delta", "new_fp", "eliminated_fp",
              "recovered_tp", "lost_tp")
    r_fg = {field: int(r[field]) - int(rb[field]) for field in fields}
    r_fg["student_fp_per_10000_true_background"] = (
        10000.0 * r_fg["student_fp"] / r_fg["true_background_voxels"]
        if r_fg["true_background_voxels"] else None
    )
    return {"R_bg": rb, "U": u, "R_fg": r_fg}


def _subsets(route: dict[str, str], empty: set[str], diagnostics: dict) -> dict[str, list[str]]:
    names = sorted(route)
    low = [name for name in names if route[name] == "low"]
    return {
        "all": names,
        "high_quality_23": [name for name in names if route[name] == "high"],
        "low_quality_21": low,
        "initial_empty_13": [name for name in names if name in empty],
        "low_initially_nonempty_8": [name for name in low if name not in empty],
        "split_best_fixed_hit": list(diagnostics["split_best_low_quality_hit_case_ids"]),
        "split_best_fixed_missed": list(diagnostics["split_best_low_quality_missed_case_ids"]),
    }


def summarize(config_path: Path, run_root: Path, split_lab: Path,
              diagnostics_path: Path, topk_path: Path, output_dir: Path) -> dict:
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    diagnostics = json.loads(diagnostics_path.read_text(encoding="utf-8"))
    topk = json.loads(topk_path.read_text(encoding="utf-8"))
    if diagnostics.get("status") != "complete" or topk.get("status") != "complete":
        raise ValueError("Result summary requires completed preflight diagnostics and trained Top-K")
    route_path = Path(config["assets"]["raw_supervision_dir"]).expanduser().resolve() / "case_route.csv"
    full_route, full_empty = _read_route(route_path)
    _train_cases, validation_cases = load_split(config["data"]["image_dir"], config["data"]["split_json"])
    validation_names = {case.name for case in validation_cases}
    if len(validation_names) != 44 or not validation_names.issubset(full_route):
        raise ValueError("Final summary requires the frozen Validation44 route")
    route = {name: full_route[name] for name in validation_names}
    empty = full_empty & validation_names
    if sum(value == "high" for value in route.values()) != 23 or sum(value == "low" for value in route.values()) != 21:
        raise ValueError("Validation quality route differs from the fixed 23 high/21 low split")
    subsets = _subsets(route, empty, diagnostics)
    groups = {}
    for group in ("DWI_Split_Feature", "DWI_Split_Feature_Conflict"):
        lab = run_root / "experiments" / group / "attempt-001"
        done_path = lab / "done.json"
        marker_path = lab / "independent_validation" / "best_reload.json"
        for path in (done_path, marker_path):
            if path.is_symlink() or not path.is_file():
                raise FileNotFoundError(f"Completed training and independent best reload are required: {path}")
        done = json.loads(done_path.read_text(encoding="utf-8"))
        marker = json.loads(marker_path.read_text(encoding="utf-8"))
        if done.get("status") != "completed" or marker.get("status") != "complete" or marker.get("group") != group:
            raise ValueError(f"Group is not completed and independently re-evaluated: {group}")
        case_metrics = _read_case_metrics(Path(marker["metrics_per_case_path"]))
        topk_cases = {row["case_id"]: row for row in topk["groups"][group]["cases"]}
        if set(case_metrics) != set(topk_cases) or set(case_metrics) != set(route):
            raise ValueError(f"Best metrics, Top-K and fixed route do not cover identical cases: {group}")
        groups[group] = {
            "best_iteration": int(marker["best_iteration"]),
            "best_validation_dice": float(marker["best_validation_dice"]),
            "best_checkpoint": marker["best_checkpoint_path"],
            "best_checkpoint_sha256": marker["best_checkpoint_sha256"],
            "independent_best_marker_sha256": hashlib.sha256(marker_path.read_bytes()).hexdigest(),
            "independent_metrics_summary_path": marker["metrics_summary_path"],
            "overall_independent": _case_summary(case_metrics, subsets["all"]),
            "subgroups": {name: _case_summary(case_metrics, case_ids)
                          for name, case_ids in subsets.items()},
            "region_changes": _region_changes(lab / "validation" / "best_reload" / "metrics_region_summary.json"),
            "trained_topk": {name: {
                "case_count": sum(case_id in case_ids for case_id in topk_cases),
                "mean_dice": _finite_mean([topk_cases[case_id]["topk"] for case_id in case_ids
                                            if case_id in topk_cases], "dice"),
                "mean_precision": _finite_mean([topk_cases[case_id]["topk"] for case_id in case_ids
                                                 if case_id in topk_cases], "precision"),
                "mean_recall": _finite_mean([topk_cases[case_id]["topk"] for case_id in case_ids
                                              if case_id in topk_cases], "recall"),
                "tp": sum(int(topk_cases[case_id]["topk"]["tp"]) for case_id in case_ids if case_id in topk_cases),
                "fp": sum(int(topk_cases[case_id]["topk"]["fp"]) for case_id in case_ids if case_id in topk_cases),
                "fn": sum(int(topk_cases[case_id]["topk"]["fn"]) for case_id in case_ids if case_id in topk_cases),
                "threshold_prediction_connected_components": _component_summary(topk_cases, case_ids),
            } for name, case_ids in subsets.items()},
            "training_gradients_and_updates": _training_summary(lab / "training.jsonl"),
            "done_marker": str(done_path),
            "independent_best_marker": str(marker_path),
        }
    baseline_case_metrics = _read_case_metrics(
        split_lab / "validation" / "best_reload" / "metrics_per_case.csv"
    )
    baseline = {"best_lab": str(split_lab),
                "overall": _case_summary(baseline_case_metrics, subsets["all"]),
                "subgroups": {name: _case_summary(baseline_case_metrics, case_ids)
                              for name, case_ids in subsets.items()}}
    for values in groups.values():
        values["delta_vs_split_best"] = {
            name: {
                metric: (values["subgroups"][name][metric] - baseline["subgroups"][name][metric]
                         if values["subgroups"][name][metric] is not None and
                         baseline["subgroups"][name][metric] is not None else None)
                for metric in ("mean_dice", "mean_precision", "mean_recall", "mean_hd95_mm", "mean_asd_mm")
            } for name in subsets
        }
    result = {
        "schema": "cue-sfda-dwi-feature-final-summary-v1", "status": "complete",
        "split": "Train101/Validation44", "seed": 42,
        "diagnostics_path": str(diagnostics_path), "trained_topk_path": str(topk_path),
        "split_baseline": baseline, "groups": groups,
        "pretraining_feature_diagnostics": {
            "auroc_macro": diagnostics["feature_score_auroc_macro"],
            "auprc_macro": diagnostics["feature_score_auprc_macro"],
            "topk_raw": diagnostics["groups"]["all"]["topk_raw"],
            "topk_split_best": diagnostics["groups"]["all"]["topk_split_best"],
            "topk_feature": diagnostics["groups"]["all"]["topk_feature"],
            "initial_empty_13": diagnostics["groups"]["initial_empty_13"],
            "split_best_missed_case_ids": diagnostics["split_best_low_quality_missed_case_ids"],
            "split_best_hit_case_ids": diagnostics["split_best_low_quality_hit_case_ids"],
            "failure_interpretation": diagnostics["failure_interpretation"],
        },
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "dwi_feature_final_summary.json"
    temporary = json_path.with_name(json_path.name + ".writing")
    temporary.write_text(json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2,
                                    allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(json_path)
    lines = ["# DWI local relative-feature final summary", "",
             "Best checkpoints were selected only by their own Validation44 trajectory and then independently reloaded.",
             "Feature scores are ranking evidence, not probabilities.", "",
             "| Group | Step | All Dice | High 23 | Low 21 | Empty 13 | Low nonempty | Top-K Dice |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for group, values in groups.items():
        top = values["trained_topk"]["all"]["mean_dice"]
        lines.append(
            f"| {group} | {values['best_iteration']} | {values['overall_independent']['mean_dice']:.4f} | "
            f"{values['subgroups']['high_quality_23']['mean_dice']:.4f} | "
            f"{values['subgroups']['low_quality_21']['mean_dice']:.4f} | "
            f"{values['subgroups']['initial_empty_13']['mean_dice']:.4f} | "
            f"{values['subgroups']['low_initially_nonempty_8']['mean_dice']:.4f} | {top:.4f} |"
        )
    lines += ["", f"- Feature score AUROC/AUPRC macro: {result['pretraining_feature_diagnostics']['auroc_macro']} / "
              f"{result['pretraining_feature_diagnostics']['auprc_macro']}",
              f"- Split-best missed low case IDs: {', '.join(result['pretraining_feature_diagnostics']['split_best_missed_case_ids'])}",
              f"- Report JSON: `{json_path}`", ""]
    (output_dir / "dwi_feature_final_summary.md").write_text("\n".join(lines), encoding="utf-8")
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "configs/voxtell_dual/dwi_feature.yaml")
    parser.add_argument("--run-root", type=Path)
    parser.add_argument("--split-lab", type=Path)
    parser.add_argument("--diagnostics", type=Path)
    parser.add_argument("--trained-topk", type=Path)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    run_root = args.run_root or Path(os.environ.get(
        "RUN_ROOT", ROOT / config["experiment"]["run_root"]
    )).expanduser()
    if not run_root.is_absolute():
        run_root = ROOT / run_root
    split_lab = args.split_lab or ROOT / config["dwi_feature"]["split_best_lab"]
    report_dir = args.output_dir or run_root / "report"
    result = summarize(
        args.config.resolve(), run_root.resolve(), split_lab.resolve(),
        (args.diagnostics or report_dir / "dwi_feature_diagnostics.json").resolve(),
        (args.trained_topk or report_dir / "dwi_feature_trained_topk.json").resolve(),
        report_dir.resolve(),
    )
    print(json.dumps({"status": result["status"],
                      "groups": {name: value["overall_independent"]["mean_dice"]
                                 for name, value in result["groups"].items()},
                      "report_dir": str(report_dir)}, sort_keys=True, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
