#!/usr/bin/env python3
"""Independently rebuild a DWI pair group's raw model and reload best.ckpt."""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path

import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts/voxtell_dual"))

from cue_sfda.dataset_io import load_split
from cue_sfda.engine.paired_training import PAIR_GROUPS
from cue_sfda.modeling import build_runtime, load_prompt_embedding
from cue_sfda.modeling.lora import load_lora_state_dict, load_trainable_parameter_state_dict
from train_group import evaluate_node, select_parameters, sha256


def evaluate_best(config_path: Path, lab_dir: Path, gpu: int = 0) -> dict:
    base = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    output = lab_dir.resolve()
    resolved_path = output / "resolved_config.json"
    best_path = output / "checkpoints" / "best.ckpt"
    if any(path.is_symlink() or not path.is_file() for path in (resolved_path, best_path)):
        raise FileNotFoundError("Independent best reload needs a safe resolved config and best.ckpt")
    resolved = json.loads(resolved_path.read_text(encoding="utf-8"))
    group = str(resolved.get("group", ""))
    if group not in PAIR_GROUPS or resolved.get("source_reconstruction", {}).get("uses_current_code_as_original") is not False:
        raise ValueError("Independent reload only accepts explicitly reconstructed DWI_J/R/P groups")
    payload = torch.load(best_path, map_location="cpu", weights_only=False)
    if (payload.get("kind") != "best_inference_checkpoint" or
            payload.get("config_hash") != resolved.get("config_hash") or
            payload.get("asset_hash") != resolved.get("asset_hash")):
        raise ValueError("best.ckpt identity differs from its resolved training configuration")
    best_sha = sha256(best_path)
    marker_path = output / "independent_validation" / "best_reload.json"
    if marker_path.is_file() and not marker_path.is_symlink():
        existing = json.loads(marker_path.read_text(encoding="utf-8"))
        if existing.get("best_checkpoint_sha256") == best_sha and existing.get("status") == "complete":
            return existing

    torch.cuda.set_device(int(gpu))
    prompt_cache = output / "prompt_cache"
    for prompt in resolved["prompts"]["hcc"]:
        load_prompt_embedding(resolved, prompt, prompt_cache, torch.device("cuda:0"))
    runtime = build_runtime(resolved, prompt_cache)
    setattr(runtime, "_rank", int(base["model"]["rank"]))
    setattr(runtime, "_alpha", float(base["model"]["alpha"]))
    select_parameters(runtime, group)
    load_lora_state_dict(runtime.model, payload["student_lora_state"])
    load_trainable_parameter_state_dict(runtime.model, payload.get("student_trainable_state", {}))
    runtime.model.eval()
    _train, validation_cases = load_split(resolved["data"]["image_dir"], resolved["data"]["split_json"])
    logger = logging.getLogger(f"independent_best_{group}")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    logger.addHandler(logging.StreamHandler(sys.stdout))
    result, summary, node = evaluate_node(
        resolved, runtime, validation_cases, output, int(payload["iteration"]), logger,
        str(resolved["config_hash"]), str(resolved["asset_hash"]), node_name="best_reload",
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
        "metrics_summary_path": str(summary_path), "metrics_summary_sha256": sha256(summary_path),
        "config_hash": resolved["config_hash"], "asset_hash": resolved["asset_hash"],
    }
    marker_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = marker_path.with_name(marker_path.name + f".{os.getpid()}.writing")
    temporary.write_text(json.dumps(record, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, marker_path)
    return record


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "configs/voxtell_dual/dwi_same_location.yaml")
    parser.add_argument("--lab-dir", type=Path, required=True)
    parser.add_argument("--gpu", type=int, default=0)
    args = parser.parse_args()
    print(json.dumps(evaluate_best(args.config, args.lab_dir, args.gpu), ensure_ascii=False,
                     sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
