#!/usr/bin/env python3
"""Summarize the two independent dual-LoRA Validation44 best checkpoints."""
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


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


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
    best_path = lab / "checkpoints/best.ckpt"
    if best_path.is_symlink() or not best_path.is_file():
        raise FileNotFoundError(f"Missing or unsafe best checkpoint: {best_path}")
    best_hash = file_sha256(best_path)
    if (done.get("status") != "completed" or independent.get("status") != "complete" or
            independent.get("group") != group or int(independent.get("case_count", 0)) != 44 or
            done.get("best_checkpoint_sha256") != best_hash or
            independent.get("best_checkpoint_sha256") != best_hash):
        raise ValueError(f"{group} completion, independent reload, and best.ckpt hashes differ")
    step = int(independent["best_iteration"])
    training_node_record_path = lab / "validation/nodes" / f"step_{step:04d}.json"
    training_node_record = read_json(training_node_record_path)
    training_node = lab / training_node_record["metrics_dir"]
    if (training_node_record.get("student_parameter_sha256") and
            independent.get("loaded_student_parameter_sha256") !=
            training_node_record["student_parameter_sha256"]):
        raise ValueError(f"{group} reloaded trainable parameter hash differs from its best node")
    if training_node.is_symlink() or not training_node.is_dir():
        raise FileNotFoundError(f"Selected training-node metrics are missing or unsafe: {training_node}")
    independent_node = lab / "validation/best_reload"
    training_seal_path = training_node / "sealed_predictions.json"
    independent_seal_path = independent_node / "sealed_predictions.json"
    training_seal = read_json(training_seal_path)
    independent_seal = read_json(independent_seal_path)

    def seal_hashes(seal: dict) -> dict[str, str]:
        entries = seal.get("cases", [])
        values = {str(entry["case_id"]): str(entry["sha256"]) for entry in entries}
        if (int(seal.get("case_count", 0)) != 44 or len(entries) != 44 or len(values) != 44 or
                any(len(value) != 64 for value in values.values())):
            raise ValueError(f"{group} does not have 44 unique sealed Validation44 mask hashes")
        return values

    training_hashes, independent_hashes = seal_hashes(training_seal), seal_hashes(independent_seal)
    if set(training_hashes) != set(independent_hashes):
        raise ValueError(f"{group} independent and selected-node mask case IDs differ")
    metrics_path = independent_node / "metrics_per_case.csv"
    summary_path = independent_node / "metrics_summary.json"
    rows = read_rows(metrics_path)
    if len(rows) != 44 or len({row.get("case") for row in rows}) != 44:
        raise ValueError(f"{group} does not have 44 unique Validation44 metric rows")
    if (independent.get("metrics_per_case_sha256") != file_sha256(metrics_path) or
            independent.get("metrics_summary_sha256") != file_sha256(summary_path)):
        raise ValueError(f"{group} independent metric hashes do not match their marker")
    training_rows = read_rows(training_node / "metrics_per_case.csv")
    training_by_case = {row["case"]: row for row in training_rows}
    independent_by_case = {row["case"]: row for row in rows}
    if set(training_by_case) != set(independent_by_case) or set(independent_by_case) != set(independent_hashes):
        raise ValueError(f"{group} selected-node, reload, and sealed case IDs differ")
    bounds = independent.get("replay_bounds", {})
    max_case_count_delta = 0
    for case_id, row in independent_by_case.items():
        if row.get("prediction_sha256") != independent_hashes[case_id]:
            raise ValueError(f"{group} per-case prediction hash differs for {case_id}")
        for metric in ("tp", "fp", "fn"):
            delta = abs(int(float(row[metric])) - int(float(training_by_case[case_id][metric])))
            max_case_count_delta = max(max_case_count_delta, delta)
            if delta > int(bounds.get("max_case_count_delta_voxels", 0)):
                raise ValueError(f"{group} independent {metric} exceeds the recorded replay bound for {case_id}")
    hash_mismatches = sum(training_hashes[case_id] != independent_hashes[case_id]
                          for case_id in training_hashes)
    if (hash_mismatches != int(independent.get("prediction_hash_mismatch_cases", -1)) or
            (hash_mismatches == 0) != bool(independent.get("prediction_hashes_match")) or
            max_case_count_delta != int(independent.get("max_case_count_delta_voxels", -1))):
        raise ValueError(f"{group} independent replay diagnostics do not match the sealed artifacts")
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
        "independent_mean_dice": float(independent["independent_mean_dice"]),
        "independent_mean_dice_delta_from_training": (
            float(independent["independent_mean_dice"]) - float(independent["best_validation_dice"])),
        "best_checkpoint_path": independent["best_checkpoint_path"],
        "best_checkpoint_sha256": independent["best_checkpoint_sha256"],
        "loaded_student_parameter_sha256": independent.get("loaded_student_parameter_sha256"),
        "numeric_replay_consistency": independent.get("numeric_replay_consistency"),
        "validation_mask_hashes_match_selected_node": hash_mismatches == 0,
        "prediction_hash_mismatch_cases": hash_mismatches,
        "max_case_count_delta_voxels": max_case_count_delta,
        "replay_bounds": bounds,
        "per_case_tp_fp_fn_match_selected_node": max_case_count_delta == 0,
        "per_case_evidence": {case_id: {
            "prediction_sha256": independent_hashes[case_id],
            **{metric: int(float(independent_by_case[case_id][metric])) for metric in ("tp", "fp", "fn")},
        } for case_id in sorted(independent_by_case)},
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
    expected_macro_dice = {"DWI_P_Split": 0.40110958448517303,
                           "DWI_P_Isolate": 0.39042321480198366}
    anchor_checks = {}
    for group, expected in expected_macro_dice.items():
        training_record = read_json(run_root / "experiments" / group / "attempt-001" /
                                    "validation/nodes" /
                                    f"step_{groups[group]['best_iteration']:04d}.json")
        training_observed = float(training_record["summary"]["mean_dice"])
        independent_observed = float(groups[group]["independent_mean_dice"])
        if abs(training_observed - expected) > 1e-12:
            raise ValueError(f"{group} selected training-node Dice differs from its task anchor")
        if abs(independent_observed - expected) > 1e-4:
            raise ValueError(f"{group} independent Dice exceeds the bounded replay tolerance")
        anchor_checks[group] = {
            "training_node_exact_match": True,
            "independent_mean_dice": independent_observed,
            "independent_delta_from_anchor": independent_observed - expected,
            "within_bounded_replay_tolerance": True,
        }
    report = {"schema": "cue-sfda-dwi-dual-lora-report-v1", "status": "complete",
              "config": str(config_path.resolve()), "run_root": str(run_root),
              "baseline_report": str(baseline_path.resolve()),
              "historical_p_best_subgroups": {
                  name: summarize([row for row in p_rows if predicate(row)])
                  for name, predicate in SUBGROUPS.items()},
              "groups": groups,
              "comparisons_vs_historical_p": {
                  group: paired_delta(rows[group], p_rows) for group in GROUPS},
              "task_anchor_checks": {"expected_best_macro_dice": expected_macro_dice,
                                     "checks": anchor_checks, "all_matched": True},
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
