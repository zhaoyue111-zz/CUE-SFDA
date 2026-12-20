#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch

from cue_sfda.config import load_config, validate_config
from cue_sfda.data import load_split
from cue_sfda.engine.directional_residual import run_r1_experiment
from cue_sfda.engine.p3a_stage2 import PROMPTS, run_p3a_stage2
from cue_sfda.modeling import build_runtime, load_prompt_embedding
from cue_sfda.utils import configure_logging, save_json, seed_everything


METHOD_TO_CONFIG = {
    "S1-FP": ("S1", "fp_only"), "S1-FN": ("S1", "fn_only"),
    "R1-FP": ("R1-FP", "both"), "R1-FN": ("R1-FN", "both"),
    "R1-Both": ("R1-Both", "both"),
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run S1 directional ablations or frozen-P3a local residual training")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--method", choices=tuple(METHOD_TO_CONFIG), required=True)
    parser.add_argument("--gpu-id", type=int, required=True)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--base-checkpoint", type=Path)
    args = parser.parse_args()
    config = load_config(args.config)
    config["experiment"]["gpu_id"] = int(args.gpu_id)
    if args.output_dir:
        config["experiment"]["output_dir"] = str(args.output_dir)
    if args.base_checkpoint:
        config["p3a_stage2"]["base_checkpoint"] = str(args.base_checkpoint)
    config["p3a_directional"]["method"] = args.method
    stage2_method, direction = METHOD_TO_CONFIG[args.method]
    config["p3a_stage2"]["method"] = stage2_method
    config["p3a_stage2"]["low_supervision_direction"] = direction
    validate_config(config)
    output = Path(config["experiment"]["output_dir"]).expanduser()
    output = (ROOT / output).resolve() if not output.is_absolute() else output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    logger = configure_logging(output)
    base = Path(config["p3a_stage2"]["base_checkpoint"]).expanduser()
    base = (ROOT / base).resolve() if not base.is_absolute() else base.resolve()
    if not base.is_file():
        raise FileNotFoundError(f"P3a@300 checkpoint required; no substitute is allowed: {base}")
    config["p3a_stage2"]["base_checkpoint"] = str(base)
    train_cases, test_cases = load_split(config["data"]["image_dir"], config["data"]["split_json"])
    if len(train_cases) != 101 or len(test_cases) != 44:
        raise ValueError(f"Expected Train101/Test44 split, got {len(train_cases)}/{len(test_cases)}")
    seed_everything(int(config["experiment"]["seed"]))
    (output / "resolved_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    save_json({"method": args.method, "base_checkpoint": str(base),
        "base_checkpoint_sha256": __import__("cue_sfda.engine.directional_residual", fromlist=["sha256_file"]).sha256_file(base),
        "low_supervision_direction": direction, "train_count": 101, "test_count": 44,
        "gt_used_for_training": False, "test_gate_cache_dir": config["p3a_directional"]["test_gate_cache_dir"]},
        output / "experiment_contract.json")

    prompt_cache = Path(config["p3a_directional"]["prompt_cache_dir"]).expanduser().resolve()
    if args.method.startswith("S1-"):
        baseline_path = ROOT / "outputs/p3a_stage2_low_confidence/baseline_iteration_000300/baseline_audit.json"
        if not baseline_path.is_file():
            raise FileNotFoundError(f"Prior iteration-300 baseline audit is required: {baseline_path}")
        # Stage2 evaluator reports the same four prompt metrics as its parent
        # study, so load the cached embeddings before model construction.
        alternate = {prompt: load_prompt_embedding(
            config, prompt, prompt_cache, torch.device(f"cuda:{args.gpu_id}")) for prompt in PROMPTS[1:]}
        runtime = build_runtime(config, prompt_cache)
        runtime.stage2_prompt_embeddings = alternate
        logger.info("Starting %s from P3a@300; only S1 low-supervision direction=%s is changed", args.method, direction)
        result = run_p3a_stage2(config, runtime, train_cases, test_cases, "S1", output, logger)
    else:
        runtime = build_runtime(config, prompt_cache)
        logger.info("Starting %s with frozen P3a@300 and a new %d-parameter residual head", args.method,
                    32 * 42 + 32 + 32 + 1)
        result = run_r1_experiment(config, runtime, train_cases, test_cases, args.method, output, logger)
    logger.info("Completed %s: %s", args.method, json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
