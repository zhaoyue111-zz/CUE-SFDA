#!/usr/bin/env python3
"""Summarize the two independent dual-LoRA Validation44 best checkpoints."""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
GROUPS = ("DWI_P_Split", "DWI_P_Isolate")
SUBGROUPS = {
    "all": lambda row: True,
    "high_quality_23": lambda row: row.get("frozen_quality_group") == "high",
    "low_quality_21": lambda row: row.get("frozen_quality_group") == "low",
    "raw_initial_empty_13": lambda row: int(float(row.get("w_initial_empty_prediction", 0))) == 1,
}


def read_json(path: Path) -> dict:
    if path.is_symlink() or not path.is_file():
        raise FileNotFoundError(f"Missing or unsafe report input: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def read_rows(path: Path) -> list[dict]:
    if path.is_symlink() or not path.is_file():
        raise FileNotFoundError(f"Missing or unsafe per-case metrics: {path}")
    with path.open("r", newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def summarize(rows: list[dict]) -> dict:
    if not rows:
        raise ValueError("Cannot summarize an empty Validation44 subgroup")
    result = {"case_count": len(rows)}
    for metric in ("dice", "precision", "recall"):
        result[f"mean_{metric}"] = sum(float(row[metric]) for row in rows) / len(rows)
    for metric in ("tp", "fp", "fn"):
        result[metric] = sum(int(float(row[metric])) for row in rows)
    result["hit_cases"] = sum(int(float(row["tp"])) > 0 for row in rows)
    return result


def gradient_diagnostics(path: Path) -> dict:
    if path.is_symlink() or not path.is_file():
        raise FileNotFoundError(f"Training diagnostics missing: {path}")
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    def stats(key: str) -> dict:
        values = {component: [] for component in ("base", "recovery")}
        missing = {component: 0 for component in values}
        for row in records:
            current = row.get(key) or {}
            for component in values:
                value = current.get(component)
                if value is None or not math.isfinite(float(value)):
                    missing[component] += 1
                else:
                    values[component].append(float(value))
        return {component: {"mean": (sum(values[component]) / len(values[component])
                                    if values[component] else None),
                            "observations": len(values[component]),
                            "missing_or_nonfinite": missing[component]}
                for component in values}
    return {"case_attempts": len(records),
            "mean_gradient_norm": stats("base_recovery_gradient_norms"),
            "mean_parameter_update_l2": stats("base_recovery_update_l2"),
            "gradient_present_counts": {
                component: sum(bool((row.get("base_recovery_gradient_present") or {}).get(component))
                               for row in records)
                for component in ("base", "recovery")
            }}


def load_group(run_root: Path, group: str) -> tuple[dict, list[dict]]:
    lab = run_root / "experiments" / group / "attempt-001"
    done = read_json(lab / "done.json")
    independent = read_json(lab / "independent_validation/best_reload.json")
    read_json(lab / "validation/nodes" / f"step_{int(independent['best_iteration']):04d}.json")
    if done.get("status") != "completed" or independent.get("status") != "complete":
        raise ValueError(f"{group} lacks a completed independent best reload")
    rows = read_rows(lab / "validation/best_reload/metrics_per_case.csv")
    if len(rows) != 44 or len({row.get("case") for row in rows}) != 44:
        raise ValueError(f"{group} does not have 44 unique Validation44 metric rows")
    counts = {name: sum(predicate(row) for row in rows) for name, predicate in SUBGROUPS.items()}
    expected = {"all": 44, "high_quality_23": 23, "low_quality_21": 21,
                "raw_initial_empty_13": 13}
    if counts != expected:
        raise ValueError(f"{group} frozen subgroup counts differ: {counts}")
    summaries = {name: summarize([row for row in rows if predicate(row)])
                 for name, predicate in SUBGROUPS.items()}
    curve = []
    for node_path in sorted((lab / "validation/nodes").glob("step_*.json")):
        node = read_json(node_path)
        if node.get("status") == "committed":
            summary = node.get("summary", {})
            curve.append({"step": int(node["step"]),
                          **{key: summary.get(key) for key in
                             ("mean_dice", "mean_precision", "mean_recall", "tp", "fp", "fn")}})
    result = {
        "best_iteration": int(independent["best_iteration"]),
        "best_validation_dice": float(independent["best_validation_dice"]),
        "best_checkpoint_path": independent["best_checkpoint_path"],
        "best_checkpoint_sha256": independent["best_checkpoint_sha256"],
        "best_subgroups": summaries,
        "curve": curve,
        "training_diagnostics": gradient_diagnostics(lab / "training.jsonl"),
        "step0_historical_parity": read_json(lab / "step0_historical_parity.json"),
    }
    return result, rows


def paired_delta(candidate: list[dict], reference: list[dict]) -> dict:
    left = {row["case"]: row for row in candidate}
    right = {row["case"]: row for row in reference}
    if set(left) != set(right) or len(left) != 44:
        raise ValueError("Paired Validation44 case IDs differ")
    return {"mean_dice_delta": sum(float(left[key]["dice"]) - float(right[key]["dice"])
                                   for key in left) / 44,
            "delta_tp": sum(int(float(left[key]["tp"])) - int(float(right[key]["tp"])) for key in left),
            "delta_fp": sum(int(float(left[key]["fp"])) - int(float(right[key]["fp"])) for key in left),
            "delta_fn": sum(int(float(left[key]["fn"])) - int(float(right[key]["fn"])) for key in left)}


def write_report(config_path: Path, output_path: Path | None = None) -> dict:
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    run_root = Path(config["experiment"]["run_root"]).expanduser()
    if not run_root.is_absolute():
        run_root = ROOT / run_root
    run_root = run_root.resolve()
    baseline_path = Path(config["baseline"]["report"]).expanduser()
    if not baseline_path.is_absolute():
        baseline_path = ROOT / baseline_path
    baseline = read_json(baseline_path.resolve())
    baseline_root = Path(baseline["run_root"]).expanduser().resolve()
    baseline_p = baseline_root / "experiments/DWI_P/attempt-001/validation/best_reload/metrics_per_case.csv"
    p_rows = read_rows(baseline_p)
    groups, rows = {}, {}
    for group in GROUPS:
        groups[group], rows[group] = load_group(run_root, group)
    report = {"schema": "cue-sfda-dwi-dual-lora-report-v1", "status": "complete",
              "config": str(config_path.resolve()), "run_root": str(run_root),
              "baseline_report": str(baseline_path.resolve()),
              "historical_p_best_subgroups": {
                  name: summarize([row for row in p_rows if predicate(row)])
                  for name, predicate in SUBGROUPS.items()},
              "groups": groups,
              "comparisons_vs_historical_p": {
                  group: paired_delta(rows[group], p_rows) for group in GROUPS},
              "goal_checks": {
                  group: {"high_quality_at_least_0_526197":
                          groups[group]["best_subgroups"]["high_quality_23"]["mean_dice"] >= 0.526197,
                          "overall_above_0_40":
                          groups[group]["best_subgroups"]["all"]["mean_dice"] > 0.40,
                          "initial_empty_hit_cases":
                          groups[group]["best_subgroups"]["raw_initial_empty_13"]["hit_cases"],
                          "initial_empty_denominator": 13}
                  for group in GROUPS}}
    if output_path is None:
        output_path = run_root / "report/dwi_dual_lora_results.json"
    output_path = output_path.resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_name(output_path.name + f".{os.getpid()}.writing")
    temporary.write_text(json.dumps(report, ensure_ascii=False, sort_keys=True,
                                    indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temporary, output_path)
    report["report_path"] = str(output_path)
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "configs/voxtell_dual/dwi_dual_lora.yaml")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    print(json.dumps(write_report(args.config.resolve(), args.output), ensure_ascii=False,
                     sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
