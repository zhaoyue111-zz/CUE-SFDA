#!/usr/bin/env python3
"""Evaluate the shared iteration-300 checkpoint with all four fixed Prompts."""
from __future__ import annotations

import csv
import json
from pathlib import Path
import sys

import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import torch

from cue_sfda.data import load_split
from cue_sfda.engine.ema_self_training import _write_csv
from cue_sfda.engine.ema_self_training import METRICS
from cue_sfda.evaluation import evaluate
from cue_sfda.modeling import build_runtime, load_prompt_embedding
from cue_sfda.modeling.lora import load_lora_state_dict
from cue_sfda.utils import configure_logging, seed_everything

PROMPTS = ["liver cancer", "liver tumor", "HCC", "hepatocellular carcinoma"]


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu-id", type=int, default=0)
    args = parser.parse_args()
    base_dir = ROOT / "outputs/p3a_stage2_low_confidence/baseline_iteration_000300"
    payload = torch.load(ROOT / "outputs/ema_self_training/P3a/checkpoints/iteration_000300.pt", map_location="cpu", weights_only=False)
    config = json.loads(json.dumps(payload["config"]))
    config["experiment"]["gpu_id"] = args.gpu_id
    config["experiment"]["output_dir"] = str(base_dir)
    seed_everything(int(config["experiment"]["seed"]))
    _, cases = load_split(config["data"]["image_dir"], config["data"]["split_json"])
    cache = ROOT / "outputs/p3a_stage2_low_confidence/baseline_iteration_000300/prompt_cache"
    benchmark_cache = ROOT / "analysis/p3a_single_augmentation_20261201/benchmark/prompt_cache_fp16"
    embeddings = {
        PROMPTS[0]: load_prompt_embedding(config, PROMPTS[0], cache, torch.device(f"cuda:{args.gpu_id}")),
        **{prompt: load_prompt_embedding(config, prompt, benchmark_cache, torch.device(f"cuda:{args.gpu_id}")) for prompt in PROMPTS[1:]},
    }
    runtime = build_runtime(config, cache)
    load_lora_state_dict(runtime.model, payload["student_lora_state"])
    runtime.model.eval()
    logger = configure_logging(base_dir)
    summary_rows, case_rows = [], []
    for prompt in PROMPTS:
        runtime.embedding = embeddings[prompt]
        prompt_config = json.loads(json.dumps(config))
        prompt_config["model"]["prompt"] = prompt
        eval_dir = base_dir / "prompt_evaluations" / prompt.replace(" ", "_")
        evaluate(prompt_config, runtime, cases, "/data/hilab/datasets/WCH_MRI145/DWI/labels", eval_dir, logger, save_predictions=False)
        with (eval_dir / "metrics_per_case.csv").open(newline="", encoding="utf-8") as f:
            prompt_cases = list(csv.DictReader(f))
        finite_metrics = {}
        for name in METRICS:
            finite_values = [float(row[name]) for row in prompt_cases if np.isfinite(float(row[name]))]
            finite_metrics[f"mean_{name}"] = float(np.mean(finite_values)) if finite_values else float("nan")
            if name in {"hd95", "asd"}:
                finite_metrics[f"{name}_valid_cases"] = len(finite_values)
        summary_rows.append({
            "iteration": 300, "model": "student", "prompt": prompt,
            "group": "test", "num_cases": len(prompt_cases), **finite_metrics,
            "mean_predicted_voxels": float(np.mean([int(row["predicted_voxels"]) for row in prompt_cases])),
            "mean_predicted_volume_mm3": float(np.mean([float(row["predicted_volume_mm3"]) for row in prompt_cases])),
            "empty_prediction_cases": sum(int(row["empty_prediction"]) for row in prompt_cases),
        })
        case_rows.extend({"iteration": 300, "prompt": prompt, **row} for row in prompt_cases)
    _write_csv(base_dir / "prompt_metrics_summary.csv", summary_rows)
    _write_csv(base_dir / "prompt_metrics_per_case.csv", case_rows)


if __name__ == "__main__":
    main()
