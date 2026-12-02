#!/usr/bin/env python3
"""Freshly evaluate the immutable historical P3a iteration-300 checkpoint."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch

from cue_sfda.data import load_split
from cue_sfda.engine.ema_self_training import _write_csv
from cue_sfda.evaluation import evaluate
from cue_sfda.modeling import build_runtime
from cue_sfda.modeling.lora import load_lora_state_dict
from cue_sfda.utils import configure_logging, seed_everything


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--checkpoint", type=Path,
        default=ROOT / "outputs/ema_self_training/P3a/checkpoints/iteration_000300.pt",
    )
    parser.add_argument("--gpu-id", type=int, default=0)
    parser.add_argument(
        "--gt-path", type=Path,
        default=Path("/data/hilab/datasets/WCH_MRI145/DWI/labels"),
    )
    parser.add_argument(
        "--output-dir", type=Path,
        default=ROOT / "outputs/p3a_stage2_low_confidence/baseline_iteration_000300",
    )
    args = parser.parse_args()
    checkpoint = args.checkpoint.expanduser().resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if int(payload.get("iteration", -1)) != 300:
        raise ValueError("Expected the historical P3a iteration-300 checkpoint")
    config = payload.get("config")
    if not isinstance(config, dict):
        raise ValueError("Checkpoint does not contain the resolved training config")
    config = json.loads(json.dumps(config))
    config["experiment"]["gpu_id"] = int(args.gpu_id)
    config["experiment"]["output_dir"] = str(args.output_dir.expanduser().resolve())
    output = Path(config["experiment"]["output_dir"])
    output.mkdir(parents=True, exist_ok=True)
    logger = configure_logging(output)
    seed_everything(int(config["experiment"]["seed"]))

    train_cases, test_cases = load_split(
        config["data"]["image_dir"], config["data"]["split_json"]
    )
    runtime = build_runtime(config, output / "prompt_cache")
    load_lora_state_dict(runtime.model, payload["student_lora_state"])
    runtime.model.eval()
    logger.info(
        "Fresh baseline inference: checkpoint=%s iteration=%d train=%d test=%d",
        checkpoint, payload["iteration"], len(train_cases), len(test_cases),
    )
    evaluation_rows = []
    per_case_rows = []
    for group, cases in (("train", train_cases), ("test", test_cases), ("all", train_cases + test_cases)):
        metrics = evaluate(
            config, runtime, cases, args.gt_path,
            output / group, logger, save_predictions=False,
        )
        evaluation_rows.append({"group": group, **metrics})
        source_rows = list(csv.DictReader((output / group / "metrics_per_case.csv").open()))
        per_case_rows.extend({"group": group, **row} for row in source_rows)
    _write_csv(output / "metrics_summary.csv", evaluation_rows)
    _write_csv(output / "metrics_per_case_by_split.csv", per_case_rows)
    result = {
        "checkpoint": str(checkpoint),
        "checkpoint_iteration": int(payload["iteration"]),
        "checkpoint_rng_keys": sorted(payload.get("rng_state", {}).keys()),
        "global_python_numpy_torch_rng_saved": all(
            key in payload.get("rng_state", {}) for key in ("python", "numpy", "torch", "cuda")
        ),
        "evaluation": evaluation_rows,
        "legacy_expected": {
            "train_mean_dice": 0.3743435669,
            "test_mean_dice": 0.3524330888,
            "all_mean_dice": 0.3676948701,
        },
    }
    (output / "baseline_audit.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    logger.info("Baseline audit written to %s", output / "baseline_audit.json")


if __name__ == "__main__":
    main()
