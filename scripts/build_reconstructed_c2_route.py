#!/usr/bin/env python3
"""Build the fixed 8:2 image/prompt quality route from fresh P3a views."""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np

from cue_sfda.config import load_config
from cue_sfda.data import load_split
from cue_sfda.engine.p3a_stage2 import PROMPTS


def consistency(views: np.ndarray) -> float:
    values = views.reshape(len(views), -1).astype(np.float64)
    norm = (values * values).sum(axis=1)
    scores = [(2 * np.dot(values[i], values[j]) + 1e-6) /
              (norm[i] + norm[j] + 1e-6)
              for i in range(len(values)) for j in range(i + 1, len(values))]
    return float(np.mean(scores))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--views", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--raw", action="store_true", help="Read original VoxTell views before P3a")
    parser.add_argument("--validation", action="store_true", help="Assign Test44 from the fixed Train101 quality threshold")
    parser.add_argument("--train-route", type=Path)
    args = parser.parse_args()
    cfg = load_config(args.config)
    train, validation = load_split(cfg["data"]["image_dir"], cfg["data"]["split_json"])
    cases = validation if args.validation else train
    if args.raw:
        source = json.loads((args.views / "resolved_config.json").read_text())
        if source["method"]["routing_prompts"] != PROMPTS:
            raise ValueError("Original VoxTell views have another prompt order")
    else:
        manifest = json.loads((args.views / "manifest.json").read_text())
        if manifest["status"] != "complete" or manifest["contract"]["prompt_order"] != PROMPTS:
            raise ValueError("Fresh P3a views are incomplete or have another prompt order")
    rows = []
    for case in cases:
        cid = case.name.removesuffix(".nii.gz")
        with np.load(args.views / "probabilities" / f"{cid}.npz", allow_pickle=False) as cached:
            image = cached["image_views"]
            prompts = cached["prompt_views"]
            standard = cached["original" if args.raw else "p300"]
        if image.shape[0] != 10 or prompts.shape[0] != 4 or image.shape[1:] != prompts.shape[1:]:
            raise ValueError(f"View count or shape mismatch for {case.name}")
        image_quality = consistency(image)
        prompt_quality = consistency(prompts)
        rows.append({"case_id": case.name, "image_consistency": image_quality,
                     "prompt_consistency": prompt_quality,
                     "quality_score": 0.8 * image_quality + 0.2 * prompt_quality,
                     "original_prediction_empty": int(not np.any(standard >= 0.5))})
    rows.sort(key=lambda row: (row["original_prediction_empty"], -row["quality_score"], row["case_id"]))
    if args.validation:
        if args.train_route is None:
            raise ValueError("--validation requires --train-route")
        with args.train_route.open(newline="", encoding="utf-8") as stream:
            trained = list(csv.DictReader(stream))
        threshold = float(next(row["quality_score"] for row in trained if row["quality_rank"] == "59"))
    for rank, row in enumerate(rows, 1):
        row["quality_rank"] = rank
        row["assigned_branch"] = ("high" if not row["original_prediction_empty"] and
                                  (row["quality_score"] >= threshold if args.validation else rank <= 59)
                                  else "low")
    if any(row["original_prediction_empty"] and row["assigned_branch"] == "high" for row in rows):
        raise ValueError("Empty standard-prompt prediction entered the high-quality group")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_name(args.output.name + f".{os.getpid()}.tmp")
    try:
        with temporary.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        temporary.replace(args.output)
    finally:
        temporary.unlink(missing_ok=True)
    print(f"Wrote {sum(row['assigned_branch'] == 'high' for row in rows)} high and "
          f"{sum(row['assigned_branch'] == 'low' for row in rows)} low cases to {args.output}")


if __name__ == "__main__":
    main()
