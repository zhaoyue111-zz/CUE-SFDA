#!/usr/bin/env python3
"""Independently rebuild a DWI pair group's raw model and reload best.ckpt."""
from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import os
import sys
from pathlib import Path

import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts/voxtell_dual"))

from scripts.voxtell_single_dice.dispatch import _install_data_compat
from scripts.voxtell_whole_liver.checkpoint_contract import checkpoint_paths

_install_data_compat()

from cue_sfda.dataset_io import load_split
from cue_sfda.engine.paired_training import PAIR_GROUPS
from cue_sfda.engine.dwi_variant_training import DWI_DUAL_LORA_GROUPS, DWI_VARIANT_GROUPS
from cue_sfda.modeling import build_runtime, load_prompt_embedding
from cue_sfda.modeling.lora import (configure_lora_route, load_lora_state_dict,
                                    dual_lora_route_for_case,
                                    load_trainable_parameter_state_dict)
from train_group import (evaluate_node, parameter_state_hash, read_route,
                         select_parameters, sha256)


MAX_REPLAY_CASE_COUNT_DELTA = 16
MAX_REPLAY_AGGREGATE_COUNT_DELTA = 64
MAX_REPLAY_MEAN_METRIC_DELTA = 1e-4


def training_best_record(output: Path, payload: dict) -> tuple[dict, Path, dict]:
    step = int(payload["iteration"])
    record_path = output / "validation" / "nodes" / f"step_{step:04d}.json"
    if record_path.is_symlink() or not record_path.is_file():
        raise FileNotFoundError(f"Best checkpoint has no committed Validation44 record: {record_path}")
    record = json.loads(record_path.read_text(encoding="utf-8"))
    if (record.get("status") != "committed" or int(record.get("step", -1)) != step or
            int(record.get("case_count", 0)) != 44 or
            not math.isclose(float(record.get("mean_dice", -1)),
                             float(payload["best_validation_dice"]), rel_tol=0.0, abs_tol=1e-12)):
        raise ValueError("best.ckpt does not match its committed training Validation44 node")
    node = output / record["metrics_dir"]
    if node.is_symlink() or not node.is_dir():
        raise ValueError("Training Validation44 metrics directory is missing or unsafe")
    return record, record_path, node


def assert_independent_consistency(output: Path, payload: dict, record: dict,
                                   training_node: Path, independent: dict,
                                   independent_node: Path) -> dict:
    if int(independent.get("case_count", 0)) != 44:
        raise ValueError("Independent best reload did not score exactly 44 cases")
    expected = record.get("summary", {})
    expected_parameter_sha = record.get("student_parameter_sha256")
    if (expected_parameter_sha and
            independent.get("loaded_student_parameter_sha256") != expected_parameter_sha):
        raise ValueError("Independent reload parameter hash differs from the selected training node")
    scalar_keys = ("mean_dice", "mean_precision", "mean_recall", "tp", "fp", "fn")
    summary_deltas = {}
    for key in scalar_keys:
        observed_key = f"independent_{key}" if f"independent_{key}" in independent else key
        if key not in expected or observed_key not in independent:
            raise ValueError(f"Validation44 consistency record is missing {key}")
        if key in {"tp", "fp", "fn"}:
            summary_deltas[key] = int(independent[observed_key]) - int(expected[key])
            if abs(summary_deltas[key]) > MAX_REPLAY_AGGREGATE_COUNT_DELTA:
                raise ValueError(
                    f"Independent best {key} drift exceeds the bounded replay allowance: "
                    f"delta={summary_deltas[key]}"
                )
        else:
            summary_deltas[key] = float(independent[observed_key]) - float(expected[key])
            if abs(summary_deltas[key]) > MAX_REPLAY_MEAN_METRIC_DELTA:
                raise ValueError(
                    f"Independent best {key} drift exceeds the bounded replay allowance: "
                    f"delta={summary_deltas[key]}"
                )
    independent_dice = independent.get("independent_mean_dice", independent.get("mean_dice"))
    if abs(float(independent_dice) - float(payload["best_validation_dice"])) > MAX_REPLAY_MEAN_METRIC_DELTA:
        raise ValueError("Independent best Dice drift exceeds the bounded replay allowance")
    train_seal_path = training_node / "sealed_predictions.json"
    independent_seal_path = independent_node / "sealed_predictions.json"
    for path in (train_seal_path, independent_seal_path):
        if path.is_symlink() or not path.is_file():
            raise FileNotFoundError(f"Validation prediction seal missing or unsafe: {path}")
    train_seal = json.loads(train_seal_path.read_text(encoding="utf-8"))
    independent_seal = json.loads(independent_seal_path.read_text(encoding="utf-8"))
    expected_step = int(payload["iteration"])
    for label, seal in (("training", train_seal), ("independent", independent_seal)):
        if (int(seal.get("step", -1)) != expected_step or
                seal.get("config_hash") != payload.get("config_hash") or
                seal.get("asset_hash") != payload.get("asset_hash")):
            raise ValueError(f"{label} Validation44 seal identity differs from best iteration")
    if (train_seal.get("config_hash") != independent_seal.get("config_hash") or
            train_seal.get("asset_hash") != independent_seal.get("asset_hash")):
        raise ValueError("Independent and training Validation44 seals use different config/assets")
    def hash_map(seal):
        rows = seal.get("cases", [])
        values = {str(row["case_id"]): str(row["sha256"]) for row in rows}
        if (seal.get("case_count") != 44 or len(rows) != 44 or len(values) != 44 or
                any(len(value) != 64 for value in values.values())):
            raise ValueError("Validation prediction seal does not contain 44 unique cases")
        return values
    train_hashes = hash_map(train_seal)
    independent_hashes = hash_map(independent_seal)
    if set(independent_hashes) != set(train_hashes):
        raise ValueError("Independent best and training prediction seal case IDs differ")
    metric_path = Path(str(independent.get("metrics_summary_path", "")))
    per_case_path = independent_node / "metrics_per_case.csv"
    if (metric_path.is_symlink() or not metric_path.is_file() or
            per_case_path.is_symlink() or not per_case_path.is_file()):
        raise FileNotFoundError("Independent best metric files are missing or unsafe")
    train_per_case_path = training_node / "metrics_per_case.csv"
    if train_per_case_path.is_symlink() or not train_per_case_path.is_file():
        raise FileNotFoundError("Training-node per-case metrics are missing or unsafe")
    def load_case_metrics(path: Path) -> dict:
        with path.open("r", newline="", encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        required = {"case", "dice", "iou", "precision", "recall", "tp", "fp", "fn"}
        if len(rows) != 44 or any(not required.issubset(row) for row in rows):
            raise ValueError(f"Per-case Validation44 metrics are incomplete: {path}")
        by_case = {str(row["case"]): row for row in rows}
        if len(by_case) != 44:
            raise ValueError(f"Per-case Validation44 metrics contain duplicate cases: {path}")
        return by_case
    independent_cases = load_case_metrics(per_case_path)
    training_cases = load_case_metrics(train_per_case_path)
    if set(independent_cases) != set(training_cases):
        raise ValueError("Independent best and training-node per-case IDs differ")
    max_case_count_delta = 0
    for case_id in training_cases:
        if independent_cases[case_id].get("prediction_sha256") != independent_hashes[case_id]:
            raise ValueError(f"Independent per-case prediction hash differs from its seal for {case_id}")
        for key in ("tp", "fp", "fn"):
            if key not in training_cases[case_id] or key not in independent_cases[case_id]:
                continue
            delta = abs(int(float(training_cases[case_id][key])) -
                        int(float(independent_cases[case_id][key])))
            max_case_count_delta = max(max_case_count_delta, delta)
            if delta > MAX_REPLAY_CASE_COUNT_DELTA:
                raise ValueError(
                    f"Independent best {key} drift exceeds the bounded replay allowance for "
                    f"{case_id}: {delta} voxels"
                )
    summary = json.loads(metric_path.read_text(encoding="utf-8"))
    if (int(summary.get("num_cases", 0)) != 44 or
            abs(float(summary["mean_dice"]) - float(payload["best_validation_dice"])) >
            MAX_REPLAY_MEAN_METRIC_DELTA):
        raise ValueError("Independent summary mean Dice drift exceeds the bounded replay allowance")
    hash_mismatches = sum(independent_hashes[case_id] != train_hashes[case_id]
                          for case_id in train_hashes)
    return {"training_node_path": str(training_node.relative_to(output)),
            "training_node_sha256": sha256(output / "validation" / "nodes" /
                                            f"step_{int(payload['iteration']):04d}.json"),
            "training_prediction_manifest_sha256": sha256(train_seal_path),
            "independent_prediction_manifest_sha256": sha256(independent_seal_path),
            "prediction_hashes_match": hash_mismatches == 0,
            "prediction_hash_match_cases": 44 - hash_mismatches,
            "prediction_hash_mismatch_cases": hash_mismatches,
            "summary_deltas_from_training_node": summary_deltas,
            "max_case_count_delta_voxels": max_case_count_delta,
            "numeric_replay_consistency": "exact" if hash_mismatches == 0 else "bounded_drift",
            "replay_bounds": {"max_case_count_delta_voxels": MAX_REPLAY_CASE_COUNT_DELTA,
                              "max_aggregate_count_delta_voxels": MAX_REPLAY_AGGREGATE_COUNT_DELTA,
                              "max_mean_metric_delta": MAX_REPLAY_MEAN_METRIC_DELTA},
            "case_count": 44,
            "metrics_summary_sha256": sha256(metric_path),
            "metrics_per_case_sha256": sha256(per_case_path),
            "training_metrics_per_case_sha256": sha256(train_per_case_path)}


def evaluate_best(config_path: Path, lab_dir: Path, gpu: int = 0) -> dict:
    base = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    output = lab_dir.resolve()
    resolved_path = output / "resolved_config.json"
    if resolved_path.is_symlink() or not resolved_path.is_file():
        raise FileNotFoundError("Independent best reload needs a safe resolved config and best.ckpt")
    resolved = json.loads(resolved_path.read_text(encoding="utf-8"))
    _, best_path = checkpoint_paths(resolved, output)
    if not best_path.is_file():
        raise FileNotFoundError(f"Independent best reload needs best.ckpt: {best_path}")
    group = str(resolved.get("group", ""))
    task = str(resolved.get("task", base.get("experiment", {}).get(
        "task", "liver" if group.startswith("Liver_") else "hcc"
    )))
    if group not in (PAIR_GROUPS | DWI_VARIANT_GROUPS | DWI_DUAL_LORA_GROUPS) or resolved.get("source_reconstruction", {}).get("uses_current_code_as_original") is not False:
        raise ValueError("Independent reload only accepts explicitly reconstructed raw-initialized DWI groups")
    if group in DWI_DUAL_LORA_GROUPS:
        raw_checkpoint = Path(resolved["model"]["model_dir"]).expanduser().resolve() / "checkpoint_final.pth"
        if raw_checkpoint.is_symlink() or not raw_checkpoint.is_file() or sha256(raw_checkpoint) != resolved.get("local_dice", {}).get("raw_model_identity"):
            raise ValueError("Dual-LoRA best reload raw VoxTell identity differs from the paired assets")
    payload = torch.load(best_path, map_location="cpu", weights_only=False)
    if (payload.get("kind") != "best_inference_checkpoint" or
            payload.get("config_hash") != resolved.get("config_hash") or
            payload.get("asset_hash") != resolved.get("asset_hash")):
        raise ValueError("best.ckpt identity differs from its resolved training configuration")
    best_sha = sha256(best_path)
    best_record, best_record_path, training_node = training_best_record(output, payload)
    marker_path = output / "independent_validation" / "best_reload.json"
    if marker_path.is_file() and not marker_path.is_symlink():
        existing = json.loads(marker_path.read_text(encoding="utf-8"))
        if existing.get("best_checkpoint_sha256") == best_sha and existing.get("status") == "complete":
            summary_path = Path(str(existing.get("metrics_summary_path", "")))
            per_case_path = Path(str(existing.get("metrics_per_case_path", "")))
            train_per_case_path = training_node / "metrics_per_case.csv"
            if (existing.get("config_hash") == resolved.get("config_hash") and
                    existing.get("asset_hash") == resolved.get("asset_hash") and
                    existing.get("best_iteration") == int(payload["iteration"]) and
                    existing.get("loaded_student_parameter_sha256") ==
                    best_record.get("student_parameter_sha256") and
                    existing.get("training_node_sha256") == sha256(best_record_path) and
                    existing.get("metrics_summary_sha256") and summary_path.is_file() and
                    not summary_path.is_symlink() and sha256(summary_path) == existing["metrics_summary_sha256"] and
                    existing.get("metrics_per_case_sha256") and per_case_path.is_file() and
                    not per_case_path.is_symlink() and sha256(per_case_path) == existing["metrics_per_case_sha256"] and
                    train_per_case_path.is_file() and not train_per_case_path.is_symlink() and
                    existing.get("training_metrics_per_case_sha256") ==
                    sha256(train_per_case_path)):
                assert_independent_consistency(
                    output, payload, best_record, training_node, existing,
                    output / "validation" / "best_reload",
                )
                return existing

    torch.cuda.set_device(int(gpu))
    prompt_cache = output / "prompt_cache"
    for prompt in resolved["prompts"][task]:
        load_prompt_embedding(resolved, prompt, prompt_cache, torch.device("cuda:0"))
    runtime = build_runtime(resolved, prompt_cache)
    setattr(runtime, "_rank", int(base["model"]["rank"]))
    setattr(runtime, "_alpha", float(base["model"]["alpha"]))
    select_parameters(runtime, group)
    load_lora_state_dict(runtime.model, payload["student_lora_state"])
    load_trainable_parameter_state_dict(runtime.model, payload.get("student_trainable_state", {}))
    loaded_parameter_sha = parameter_state_hash(runtime.trainable_parameters)
    training_parameter_sha = best_record.get("student_parameter_sha256")
    if training_parameter_sha and loaded_parameter_sha != training_parameter_sha:
        raise ValueError("Reloaded best trainable parameters differ from the committed training node")
    runtime.model.eval()
    train_cases, validation_cases = load_split(resolved["data"]["image_dir"], resolved["data"]["split_json"])
    forward_context_callback = None
    if group in DWI_DUAL_LORA_GROUPS:
        route_path = Path(resolved["local_dice"]["cache_dir"]).resolve().parent / "case_route.csv"
        route, _quality = read_route(route_path, train_cases)

        def forward_context_callback(case, _slicer, _patch_index=0):
            branch = route.get(case.name)
            if branch is None:
                raise ValueError(f"Validation case has no frozen quality route: {case.name}")
            enabled, trainable = dual_lora_route_for_case(group, branch)
            configure_lora_route(runtime.model, enabled=enabled, trainable=trainable)
    logger = logging.getLogger(f"independent_best_{group}")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    logger.addHandler(logging.StreamHandler(sys.stdout))
    result, summary, node = evaluate_node(
        resolved, runtime, validation_cases, output, int(payload["iteration"]), logger,
        str(resolved["config_hash"]), str(resolved["asset_hash"]), node_name="best_reload",
        forward_context_callback=forward_context_callback,
    )
    summary_path = node / "metrics_summary.json"
    record = {
        "schema": "cue-sfda-independent-best-validation-v1", "status": "complete",
        "group": group, "best_iteration": int(payload["iteration"]),
        "best_validation_dice": float(payload["best_validation_dice"]),
        "independent_mean_dice": float(result["mean_dice"]),
        "independent_mean_precision": float(result["mean_precision"]),
        "independent_mean_recall": float(result["mean_recall"]),
        "independent_tp": int(result["tp"]), "independent_fp": int(result["fp"]),
        "independent_fn": int(result["fn"]), "case_count": len(validation_cases),
        "best_checkpoint_path": str(best_path), "best_checkpoint_sha256": best_sha,
        "loaded_student_parameter_sha256": loaded_parameter_sha,
        "metrics_summary_path": str(summary_path), "metrics_summary_sha256": sha256(summary_path),
        "metrics_per_case_path": str(node / "metrics_per_case.csv"),
        "metrics_per_case_sha256": sha256(node / "metrics_per_case.csv"),
        "config_hash": resolved["config_hash"], "asset_hash": resolved["asset_hash"],
    }
    record.update(assert_independent_consistency(
        output, payload, best_record, training_node, record, node,
    ))
    marker_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = marker_path.with_name(marker_path.name + f".{os.getpid()}.writing")
    temporary.write_text(json.dumps(record, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, marker_path)
    return record


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "configs/voxtell_dual/dwi_dual_lora.yaml")
    parser.add_argument("--lab-dir", type=Path, required=True)
    parser.add_argument("--gpu", type=int, default=0)
    args = parser.parse_args()
    print(json.dumps(evaluate_best(args.config, args.lab_dir, args.gpu), ensure_ascii=False,
                     sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
