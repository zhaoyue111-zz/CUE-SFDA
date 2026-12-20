#!/usr/bin/env python3
"""Evaluate a locked 101/44 checkpoint once, producing subgroup and case metrics."""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import torch
from cue_sfda.config import load_config
from cue_sfda.data import load_split
from cue_sfda.evaluation import evaluate
from cue_sfda.engine.p3a_refreshed_supervision import sha256_file
from cue_sfda.modeling import build_runtime
from cue_sfda.modeling.lora import load_lora_state_dict
from cue_sfda.utils import configure_logging, seed_everything


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--checkpoint", required=True, type=Path)
    ap.add_argument("--iteration", required=True, type=int)
    ap.add_argument("--output-dir", required=True, type=Path)
    ap.add_argument("--gpu-id", required=True, type=int)
    args = ap.parse_args()
    cfg = load_config(args.config)
    cfg["experiment"]["gpu_id"] = args.gpu_id
    seed_everything(int(cfg["experiment"].get("seed", 42)))
    train, test = load_split(cfg["data"]["image_dir"], cfg["data"]["split_json"])
    if len(train) != 101 or len(test) != 44 or {c.name for c in train} & {c.name for c in test}:
        raise RuntimeError(f"Expected disjoint Train101/Test44, got {len(train)}/{len(test)}")
    checkpoint = args.checkpoint.resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    observed = int(payload.get("iteration", -1))
    if observed != args.iteration:
        raise RuntimeError(f"Checkpoint iteration mismatch: expected {args.iteration}, got {observed}")
    state = payload.get("student_lora_state")
    if not isinstance(state, dict) or not state:
        raise RuntimeError("Checkpoint has no student_lora_state")
    output = args.output_dir.resolve()
    logger = configure_logging(output)
    runtime = build_runtime(cfg, output / "prompt_cache")
    load_lora_state_dict(runtime.model, state)
    runtime.model.eval()
    del payload, state
    result = evaluate(cfg, runtime, train + test, cfg.get("p3a_stage2", {}).get("gt_path", "/data/hilab/datasets/WCH_MRI145/DWI/labels"), output / "evaluation", logger, save_predictions=False)
    raw = list(csv.DictReader((output / "evaluation/metrics_per_case.csv").open(newline="", encoding="utf-8")))
    values = {row["case"] if "case" in row else row["case_id"]: row for row in raw}
    grouped = {"train": [case.name for case in train], "test": [case.name for case in test], "all": [case.name for case in train + test]}
    summary_rows = []
    for group, ids in grouped.items():
        cases = [values[case_id] for case_id in ids]
        row = {"iteration": args.iteration, "model": "student", "group": group, "case_count": len(cases)}
        for key in ("dice", "iou", "precision", "recall", "hd95", "asd", "predicted_voxels", "predicted_volume_mm3"):
            nums = [float(case[key]) for case in cases]
            finite = [value for value in nums if math.isfinite(value)]
            row[f"mean_{key}"] = float(np.mean(finite)) if finite else ""
            if key in {"hd95", "asd"}:
                row[f"{key}_valid_cases"] = len(finite)
                row[f"{key}_infinite_cases"] = sum(math.isinf(value) for value in nums)
        row["empty_prediction_cases"] = sum(int(case["empty_prediction"]) for case in cases)
        summary_rows.append(row)
    with (output / "metrics_summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0]))
        writer.writeheader(); writer.writerows(summary_rows)
    test_rows = [{"case_id": name, **values[name]} for name in grouped["test"]]
    with (output / "per_case_test44.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(test_rows[0]))
        writer.writeheader(); writer.writerows(test_rows)
    manifest = {"status": "complete", "train_cases": 101, "test_cases": 44,
                "checkpoint": str(checkpoint), "checkpoint_sha256": sha256_file(checkpoint),
                "iteration": args.iteration, "test44_selection": False,
                "selection_rule": f"fixed iteration {args.iteration}; checkpoint locked before Test44 evaluation",
                "metrics_summary": str(output / "metrics_summary.csv"),
                "per_case_test44": str(output / "per_case_test44.csv"),
                "aggregate_metrics": result}
    (output / "evaluation_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
