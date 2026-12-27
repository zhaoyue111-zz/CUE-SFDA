#!/usr/bin/env python3
"""Report Validation44 best-model and fixed-volume analyses for Insert/Swap."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]


def read_json(path: Path) -> dict:
    if path.is_symlink() or not path.is_file():
        raise FileNotFoundError(f"Missing or unsafe report input: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def read_rows(path: Path) -> list[dict]:
    if path.is_symlink() or not path.is_file():
        raise FileNotFoundError(f"Missing or unsafe Validation44 metrics: {path}")
    with path.open("r", newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 44 or len({row.get("case") for row in rows}) != 44:
        raise ValueError(f"Expected 44 unique Validation44 rows in {path}")
    return rows


def f(row: dict, key: str) -> float:
    value = row.get(key)
    if value in (None, ""):
        raise ValueError(f"Validation44 row is missing {key}")
    result = float(value)
    if not np.isfinite(result):
        raise ValueError(f"Validation44 row has non-finite {key}")
    return result


def summarize(rows: list[dict]) -> dict:
    if not rows:
        raise ValueError("Cannot summarize an empty subgroup")
    result = {"case_count": len(rows)}
    for metric in ("dice", "precision", "recall"):
        result[f"mean_{metric}"] = float(np.mean([f(row, metric) for row in rows]))
    for metric in ("hd95", "asd"):
        values = [float(row[metric]) for row in rows]
        finite = [value for value in values if np.isfinite(value)]
        result[f"mean_{metric}"] = float(np.mean(finite)) if len(finite) == len(values) else None
        result[f"finite_mean_{metric}"] = float(np.mean(finite)) if finite else None
        result[f"{metric}_infinite_cases"] = int(len(values) - len(finite))
    for metric in ("tp", "fp", "fn"):
        result[metric] = int(sum(int(float(row[metric])) for row in rows))
    result["hit_cases"] = sum(int(float(row["tp"])) > 0 for row in rows)
    result["dice_at_least_0_3_cases"] = sum(f(row, "dice") >= 0.3 for row in rows)
    result["R_bg_fp"] = int(sum(int(float(row.get("region_R_bg_student_fp", 0))) for row in rows))
    result["R_bg_voxels"] = int(sum(int(float(row.get("region_R_bg_voxels", 0))) for row in rows))
    return result


def fixed_reference_replay(actual: int, expected: int, *, tolerance: int = 16) -> dict:
    """Keep the historical reference while exposing bounded independent replay drift."""
    delta = int(actual) - int(expected)
    return {"expected_R_bg_fp_reference": int(expected),
            "actual_independent_R_bg_fp": int(actual),
            "independent_minus_historical": delta,
            "replay_drift_tolerance": int(tolerance),
            "within_replay_drift_tolerance": abs(delta) <= int(tolerance)}


def paired_bootstrap(candidate: list[dict], reference: list[dict], *, seed: int = 42,
                     samples: int = 10000) -> dict:
    left = {row["case"]: f(row, "dice") for row in candidate}
    right = {row["case"]: f(row, "dice") for row in reference}
    if len(left) != 44 or set(left) != set(right):
        raise ValueError("Paired bootstrap case IDs differ")
    keys = sorted(left)
    delta = np.asarray([left[key] - right[key] for key in keys], dtype=np.float64)
    rng = np.random.default_rng(int(seed))
    bootstrap = np.empty(int(samples), dtype=np.float64)
    for index in range(int(samples)):
        bootstrap[index] = delta[rng.integers(0, len(delta), size=len(delta))].mean()
    max_index = int(np.argmax(delta))
    leave_max = np.delete(delta, max_index)
    return {"mean_dice_delta": float(delta.mean()),
            "bootstrap_seed": int(seed), "bootstrap_replicates": int(samples),
            "paired_bootstrap_95pct_ci": [float(np.quantile(bootstrap, 0.025)),
                                           float(np.quantile(bootstrap, 0.975))],
            "max_gain_case": keys[max_index], "max_gain_delta": float(delta[max_index]),
            "mean_delta_after_removing_max_gain_case": float(leave_max.mean()),
            "case_better": int(np.sum(delta > 1e-12)),
            "case_equal": int(np.sum(np.abs(delta) <= 1e-12)),
            "case_worse": int(np.sum(delta < -1e-12))}


def atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{os.getpid()}.writing")
    try:
        with temporary.open("w", encoding="utf-8") as stream:
            json.dump(value, stream, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        json.loads(temporary.read_text(encoding="utf-8"))
        os.replace(temporary, path)
    finally:
        if temporary.is_file() and not temporary.is_symlink():
            temporary.unlink()


def atomic_text(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{os.getpid()}.writing")
    try:
        with temporary.open("w", encoding="utf-8") as stream:
            stream.write(value)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.is_file() and not temporary.is_symlink():
            temporary.unlink()


def markdown_report(report: dict) -> str:
    lines = ["# DWI empty-prediction Insert/Swap results", "",
             "Independent Validation44 best checkpoints and fixed P-best-volume Top-K analysis.", "",
             "| Group | Best step | Macro Dice | High 23 | Low 21 | Empty hits / 13 | R_bg FP (low) |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for group in ("DWI_P_Split", "DWI_Split_Insert", "DWI_Split_Swap"):
        values = report["group_metrics"][group]
        lines.append(
            f"| {group} | {values['best_iteration']} | {values['overall']['mean_dice']:.6f} | "
            f"{values['subgroups']['high_23']['mean_dice']:.6f} | "
            f"{values['subgroups']['low_21']['mean_dice']:.6f} | "
            f"{values['subgroups']['raw_initial_empty_13']['hit_cases']} / 13 | "
            f"{values['subgroups']['low_21']['R_bg_fp']} |"
        )
    lines.extend(["", "## Paired best-model comparisons", "",
                  "| Comparison | Mean Dice delta | 95% paired bootstrap CI | After removing largest gain |",
                  "|---|---:|---:|---:|"])
    for name, value in report["paired_comparisons"].items():
        ci = value["paired_bootstrap_95pct_ci"]
        lines.append(f"| {name} | {value['mean_dice_delta']:.6f} | "
                     f"[{ci[0]:.6f}, {ci[1]:.6f}] | "
                     f"{value['mean_delta_after_removing_max_gain_case']:.6f} |")
    lines.extend(["", "## Goal checks", ""])
    for name, passed in report["goal_checks"].items():
        lines.append(f"- {'PASS' if passed else 'FAIL'}: `{name}`")
    interpretation = report["interpretation"]
    lines.extend(["", "## Localization interpretation", "",
                  f"Mechanism supported: **{interpretation['localization_mechanism_supported']}**.",
                  f"Swap net R_bg FP reduction on 13 low-quality Split hits: "
                  f"{interpretation['R_bg_fp_net_reduction_on_split_best_hit_13']}.",
                  f"Swap net R_bg FP reduction on 8 low-quality Split misses: "
                  f"{interpretation['R_bg_fp_net_reduction_on_split_best_miss_8']}.",
                  "", "Connected-component FP counts and the full per-case evidence are in the JSON report.", ""])
    return "\n".join(lines)


def build_report(config_path: Path) -> dict:
    config_path = Path(config_path).resolve()
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    run_root = Path(config["experiment"]["run_root"]).expanduser()
    if not run_root.is_absolute():
        run_root = ROOT / run_root
    run_root = run_root.resolve()
    baseline_report_path = Path(config["baseline"]["report"]).expanduser()
    if not baseline_report_path.is_absolute():
        baseline_report_path = ROOT / baseline_report_path
    baseline_report = read_json(baseline_report_path.resolve())
    historical_root = Path(baseline_report["run_root"]).expanduser().resolve()
    dual_root = Path(config["comparison"]["dual_lora_run_root"]).expanduser()
    if not dual_root.is_absolute():
        dual_root = ROOT / dual_root
    dual_root = dual_root.resolve()
    group_roots = {
        "DWI_P": historical_root,
        "DWI_P_Split": dual_root,
        "DWI_P_Isolate": dual_root,
        "DWI_Split_Insert": run_root,
        "DWI_Split_Swap": run_root,
    }
    groups, rows, done_records, independent_records = {}, {}, {}, {}
    for group, root in group_roots.items():
        lab = root / "experiments" / group / "attempt-001"
        done = read_json(lab / "done.json")
        independent = read_json(lab / "independent_validation/best_reload.json")
        best_path = lab / "checkpoints/best.ckpt"
        if best_path.is_symlink() or not best_path.is_file():
            raise FileNotFoundError(f"Best checkpoint missing or unsafe: {best_path}")
        best_hash = hashlib.sha256(best_path.read_bytes()).hexdigest()
        if (done.get("status") != "completed" or independent.get("status") != "complete" or
                done.get("best_checkpoint_sha256") != best_hash or
                independent.get("best_checkpoint_sha256") != best_hash or
                int(independent.get("case_count", 0)) != 44):
            raise ValueError(f"Completed training and independent best reload do not agree: {group}")
        metrics_path = lab / "validation/best_reload/metrics_per_case.csv"
        summary_path = lab / "validation/best_reload/metrics_summary.json"
        if (independent.get("metrics_per_case_sha256") != hashlib.sha256(metrics_path.read_bytes()).hexdigest() or
                independent.get("metrics_summary_sha256") != hashlib.sha256(summary_path.read_bytes()).hexdigest()):
            raise ValueError(f"Independent metric file hashes do not match for {group}")
        group_rows = read_rows(metrics_path)
        seal_path = lab / "validation/best_reload/sealed_predictions.json"
        seal = read_json(seal_path)
        seal_rows = seal.get("cases", [])
        prediction_hashes = {str(row["case_id"]): str(row["sha256"]) for row in seal_rows}
        if (int(seal.get("case_count", 0)) != 44 or len(seal_rows) != 44 or
                len(prediction_hashes) != 44 or
                {row["case"] for row in group_rows} != set(prediction_hashes) or
                any(row.get("prediction_sha256") != prediction_hashes[row["case"]]
                    for row in group_rows)):
            raise ValueError(f"Independent per-case masks do not match their 44-case seal for {group}")
        groups[group] = {"lab_dir": str(lab), "best_iteration": int(independent["best_iteration"]),
                         "best_checkpoint_sha256": best_hash,
                         "best_validation_dice": float(independent["best_validation_dice"]),
                         "validation_mask_sha256_by_case": prediction_hashes,
                         "subgroups": {}, "overall": summarize(group_rows)}
        rows[group], done_records[group], independent_records[group] = group_rows, done, independent

    p_rows = rows["DWI_P"]
    if set(row["case"] for row in p_rows) != set(row["case"] for row in rows["DWI_P_Split"]):
        raise ValueError("Historical P and Split Validation44 IDs differ")
    rows_by_id = {group: {row["case"]: row for row in group_rows}
                  for group, group_rows in rows.items()}
    split_rows = rows_by_id["DWI_P_Split"]
    for group, group_rows in rows.items():
        subgroups = {
            "all_44": group_rows,
            "high_23": [row for row in group_rows if row.get("frozen_quality_group") == "high"],
            "low_21": [row for row in group_rows if row.get("frozen_quality_group") == "low"],
            "raw_initial_empty_13": [row for row in group_rows if int(float(row.get("w_initial_empty_prediction", 0))) == 1],
            "low_initially_nonempty_8": [row for row in group_rows if row.get("frozen_quality_group") == "low"
                                         and int(float(row.get("w_initial_empty_prediction", 0))) == 0],
            "raw_initial_hit_25": [row for row in group_rows if int(float(row.get("w_initial_hit", 0))) == 1],
        }
        expected = {"all_44": 44, "high_23": 23, "low_21": 21,
                    "raw_initial_empty_13": 13, "low_initially_nonempty_8": 8,
                    "raw_initial_hit_25": 25}
        counts = {name: len(subset) for name, subset in subgroups.items()}
        if counts != expected:
            raise ValueError(f"Frozen subgroup counts differ for {group}: {counts}")
        groups[group]["subgroups"] = {name: summarize(subset) for name, subset in subgroups.items()}

    split_training_node = (dual_root / "experiments" / "DWI_P_Split" / "attempt-001" /
                           "validation" / "runs" /
                           f"step_{int(done_records['DWI_P_Split']['best_iteration']):04d}" /
                           "metrics_per_case.csv")
    historical_split_rows = read_rows(split_training_node)
    if {row["case"] for row in historical_split_rows} != set(split_rows):
        raise ValueError("Historical Split training node and independent case IDs differ")
    low_split_hit_ids = sorted(row["case"] for row in historical_split_rows
                               if row.get("frozen_quality_group") == "low" and int(float(row["tp"])) > 0)
    low_split_miss_ids = sorted(row["case"] for row in historical_split_rows
                                if row.get("frozen_quality_group") == "low" and int(float(row["tp"])) == 0)
    if (len(low_split_hit_ids), len(low_split_miss_ids)) != (13, 8):
        raise ValueError("Historical Split training node no longer matches the fixed 13/8 case split")
    historical_hit_fp = summarize([row for row in historical_split_rows
                                   if row["case"] in set(low_split_hit_ids)])["R_bg_fp"]
    historical_miss_fp = summarize([row for row in historical_split_rows
                                    if row["case"] in set(low_split_miss_ids)])["R_bg_fp"]
    if (historical_hit_fp, historical_miss_fp) != (18717, 30264):
        raise ValueError("Historical Split training-node R_bg FP references changed")
    comparisons = {}
    for candidate, reference in (("DWI_P_Split", "DWI_P"),
                                 ("DWI_P_Isolate", "DWI_P_Split"),
                                 ("DWI_Split_Insert", "DWI_P_Split"),
                                 ("DWI_Split_Swap", "DWI_Split_Insert"),
                                 ("DWI_Split_Swap", "DWI_P_Split")):
        comparisons[f"{candidate}_minus_{reference}"] = paired_bootstrap(
            rows[candidate], rows[reference], seed=42, samples=10000)

    fixed_low_split = {}
    for label, case_ids, expected_fp in (("split_best_hit_13", low_split_hit_ids, 18717),
                                         ("split_best_miss_8", low_split_miss_ids, 30264)):
        actual_fp = summarize([split_rows[case_id] for case_id in case_ids])["R_bg_fp"]
        reference_check = fixed_reference_replay(actual_fp, expected_fp)
        fixed_low_split[label] = {
            "case_ids": case_ids,
            "historical_split_training_node": str(split_training_node),
            **{group: summarize([by_case[case_id] for case_id in case_ids])
               for group, by_case in rows_by_id.items()},
            **reference_check,
            "R_bg_fp_matches_reference": actual_fp == expected_fp,
        }
        if not reference_check["within_replay_drift_tolerance"]:
            raise ValueError(
                f"Fixed Split-best {label} R_bg FP drift {reference_check['independent_minus_historical']} "
                f"exceeds the {reference_check['replay_drift_tolerance']} voxel replay tolerance")

    topk_path = run_root / "report/p_best_volume_topk.json"
    topk = read_json(topk_path)
    required_topk = {"DWI_P", "DWI_P_Split_BaseOnly", "DWI_P_Split", "DWI_P_Isolate",
                     "DWI_Split_Insert", "DWI_Split_Swap"}
    if not required_topk.issubset(set(topk.get("groups", []))):
        raise ValueError("P-best-volume Top-K report is missing one or more required model groups")
    if not topk.get("base_only_high_route_replay", {}).get("all_exact"):
        raise ValueError("Base-only replay did not exactly preserve all high-route Split predictions")
    diagnostics_path = Path(config["empty_insert"]["cache_dir"]).expanduser()
    if not diagnostics_path.is_absolute():
        diagnostics_path = ROOT / diagnostics_path
    insert_manifest = read_json(diagnostics_path / "manifest.json")
    if insert_manifest.get("status") != "ready" or insert_manifest.get("gt_used") is not False:
        raise ValueError("Empty-insert cache is not a ready label-free asset")
    insert_diagnostics = read_json(diagnostics_path / "diagnostics.json")
    # A result must distinguish response-only changes from localization evidence.
    split_low = groups["DWI_P_Split"]["subgroups"]["low_21"]
    insert_low = groups["DWI_Split_Insert"]["subgroups"]["low_21"]
    swap_low = groups["DWI_Split_Swap"]["subgroups"]["low_21"]
    empty_base = groups["DWI_P_Split"]["subgroups"]["raw_initial_empty_13"]
    empty_insert = groups["DWI_Split_Insert"]["subgroups"]["raw_initial_empty_13"]
    empty_swap = groups["DWI_Split_Swap"]["subgroups"]["raw_initial_empty_13"]
    goals = {
        "insert_macro_dice_at_least_0_410": groups["DWI_Split_Insert"]["overall"]["mean_dice"] >= 0.410,
        "swap_macro_dice_at_least_0_410": groups["DWI_Split_Swap"]["overall"]["mean_dice"] >= 0.410,
        "insert_high_dice_at_least_0_526197": groups["DWI_Split_Insert"]["subgroups"]["high_23"]["mean_dice"] >= 0.526197,
        "swap_high_dice_at_least_0_526197": groups["DWI_Split_Swap"]["subgroups"]["high_23"]["mean_dice"] >= 0.526197,
        "insert_low_not_below_split": insert_low["mean_dice"] >= split_low["mean_dice"],
        "swap_low_not_below_split": swap_low["mean_dice"] >= split_low["mean_dice"],
        "insert_empty_hits_at_least_8_and_mean_not_lower": (
            empty_insert["hit_cases"] >= 8 and empty_insert["mean_dice"] >= empty_base["mean_dice"]
        ),
        "swap_empty_hits_at_least_8_and_mean_not_lower": (
            empty_swap["hit_cases"] >= 8 and empty_swap["mean_dice"] >= empty_base["mean_dice"]
        ),
        "insert_low_R_bg_fp_below_48981": insert_low["R_bg_fp"] < 48981,
        "swap_low_R_bg_fp_below_48981": swap_low["R_bg_fp"] < 48981,
        "swap_macro_dice_above_insert": groups["DWI_Split_Swap"]["overall"]["mean_dice"] >
                                        groups["DWI_Split_Insert"]["overall"]["mean_dice"],
    }
    component_analysis = topk.get("connected_component_fp_offline", {})
    component_summary = {
        group: {key: int(sum(int(row.get(key, 0)) for row in case_rows.values()))
                for key in ("prediction_components", "gt_intersecting_components",
                            "fully_disjoint_fp_components", "gt_intersecting_component_voxels",
                            "gt_intersecting_component_fp_voxels", "fully_disjoint_fp_component_voxels")}
        for group, case_rows in component_analysis.items()
    }
    # Use the same low-quality cases for every group. Count FP increases too.
    for stratum in fixed_low_split.values():
        stratum["net_R_bg_fp_reduction_vs_split"] = {
            group: stratum["DWI_P_Split"]["R_bg_fp"] - stratum[group]["R_bg_fp"]
            for group in ("DWI_Split_Insert", "DWI_Split_Swap")
        }
    rbg_net_reduction_hit = fixed_low_split["split_best_hit_13"]["net_R_bg_fp_reduction_vs_split"]["DWI_Split_Swap"]
    rbg_net_reduction_miss = fixed_low_split["split_best_miss_8"]["net_R_bg_fp_reduction_vs_split"]["DWI_Split_Swap"]
    report = {
        "schema": "cue-sfda-dwi-empty-insert-report-v1", "status": "complete",
        "config": str(config_path), "run_root": str(run_root),
        "group_metrics": groups, "paired_comparisons": comparisons,
        "fixed_split_best_low_strata": fixed_low_split,
        "p_best_volume_topk": {"summary": topk.get("summary"),
                               "base_only_high_route_replay": topk.get("base_only_high_route_replay"),
                               "connected_component_fp_offline": component_analysis,
                               "connected_component_fp_totals": component_summary,
                               "used_for_selection": False},
        "insert_cache": {"manifest_sha256": hashlib.sha256((diagnostics_path / "manifest.json").read_bytes()).hexdigest(),
                         "summary": insert_manifest.get("summary"),
                         "diagnostics": insert_diagnostics.get("cases")},
        "goal_checks": goals,
        "interpretation": {
            "localization_mechanism_supported": bool(
                goals["swap_macro_dice_above_insert"] and
                groups["DWI_Split_Swap"]["overall"]["mean_dice"] > groups["DWI_P_Split"]["overall"]["mean_dice"] and
                topk.get("summary", {}).get("DWI_Split_Swap", {}).get("mean_topk_dice", -1) >
                topk.get("summary", {}).get("DWI_P_Split", {}).get("mean_topk_dice", float("inf")) and
                rbg_net_reduction_hit > 0
            ),
            "R_bg_fp_net_reduction_on_split_best_hit_13": int(rbg_net_reduction_hit),
            "R_bg_fp_net_reduction_on_split_best_miss_8": int(rbg_net_reduction_miss),
            "single_seed_requires_matched_seed_replication": True,
            "no_sweep_or_automatic_seed_extension": True,
        },
        "training_diagnostics": {
            group: {"training_rows": len((Path(group_roots[group]) / "experiments" / group /
                                          "attempt-001/training.jsonl").read_text(encoding="utf-8").splitlines()),
                    "insert_auxiliary_updates": sum(bool(json.loads(line).get("empty_insert_auxiliary"))
                                                     for line in (Path(group_roots[group]) / "experiments" / group /
                                                                  "attempt-001/training.jsonl").read_text(encoding="utf-8").splitlines()
                                                     if line.strip())}
            for group in ("DWI_Split_Insert", "DWI_Split_Swap")
        },
    }
    destination = run_root / "report/dwi_empty_insert_results.json"
    atomic_json(destination, report)
    markdown_path = run_root / "report/dwi_empty_insert_results.md"
    atomic_text(markdown_path, markdown_report(report))
    report["report_path"] = str(destination)
    report["markdown_report_path"] = str(markdown_path)
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "configs/voxtell_dual/dwi_empty_insert.yaml")
    args = parser.parse_args()
    result = build_report(args.config)
    print(json.dumps({"status": result["status"], "report": result["report_path"],
                      "markdown_report": result["markdown_report_path"],
                      "goal_checks": result["goal_checks"]}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
