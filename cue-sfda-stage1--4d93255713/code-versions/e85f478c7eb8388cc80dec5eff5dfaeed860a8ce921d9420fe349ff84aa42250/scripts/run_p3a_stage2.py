#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch

from cue_sfda.config import load_config, validate_config
from cue_sfda.data import load_split
from cue_sfda.engine.p3a_stage2 import PROMPTS, run_p3a_stage2
from cue_sfda.modeling import build_runtime, load_prompt_embedding
from cue_sfda.utils import configure_logging, seed_everything


def main() -> None:
    parser = argparse.ArgumentParser(description="Continue historical P3a with stage-two low-confidence learning")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--method", choices=("S0", "S1", "S2", "S3", "S4"), required=True)
    parser.add_argument("--gpu-id", type=int, required=True)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    config = load_config(args.config)
    config["experiment"]["gpu_id"] = int(args.gpu_id)
    if args.output_dir:
        config["experiment"]["output_dir"] = str(args.output_dir)
    validate_config(config)
    output = Path(config["experiment"]["output_dir"]).expanduser()
    if not output.is_absolute():
        output = ROOT / output
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    logger = configure_logging(output)
    baseline_path = ROOT / "outputs/p3a_stage2_low_confidence/baseline_iteration_000300/baseline_audit.json"
    if not baseline_path.is_file():
        raise FileNotFoundError(f"Fresh P3a baseline audit must finish before training: {baseline_path}")
    baseline = json.loads(baseline_path.read_text())
    if int(baseline.get("checkpoint_iteration", -1)) != 300:
        raise ValueError("Baseline audit is not from iteration 300")
    required_groups = {row["group"]: float(row["mean_dice"]) for row in baseline.get("evaluation", [])}
    expected = {"train": 0.3743435669, "test": 0.3524330888, "all": 0.3676948701}
    if any(group not in required_groups or abs(required_groups[group] - value) > 0.002 for group, value in expected.items()):
        raise RuntimeError(f"Fresh baseline differs from historical P3a; refusing training: {required_groups}")

    seed_everything(int(config["experiment"]["seed"]))
    train_cases, test_cases = load_split(config["data"]["image_dir"], config["data"]["split_json"])
    prompt_cache = ROOT / "analysis/p3a_single_augmentation_20261201/benchmark/prompt_cache_fp16"
    if not prompt_cache.is_dir():
        raise FileNotFoundError(prompt_cache)
    # Load cached embeddings before the segmentation model occupies VRAM.
    alternate = {
        prompt: load_prompt_embedding(
            config, prompt, prompt_cache, torch.device(f"cuda:{args.gpu_id}")
        ) for prompt in PROMPTS[1:]
    }
    runtime = build_runtime(config, prompt_cache)
    runtime.stage2_prompt_embeddings = alternate
    config["p3a_stage2"]["method"] = args.method
    (output / "resolved_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    (output / "experiment_contract.json").write_text(json.dumps({
        "method": args.method,
        "base_checkpoint": str((ROOT / config["p3a_stage2"]["base_checkpoint"]).resolve()),
        "global_iteration_start": 300,
        "global_iteration_end": 600,
        "gt_used_for_training_decisions": False,
        "history_global_rng_available": baseline.get("global_python_numpy_torch_rng_saved", False),
        "history_rng_keys": baseline.get("checkpoint_rng_keys", []),
        "fixed_r_u_masks": True,
    }, indent=2), encoding="utf-8")
    logger.info("Starting %s from immutable P3a iteration 300 on GPU %d", args.method, args.gpu_id)
    report = run_p3a_stage2(
        config, runtime, train_cases, test_cases, args.method, output, logger
    )
    logger.info("Completed %s: %s", args.method, json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
