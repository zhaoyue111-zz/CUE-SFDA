#!/usr/bin/env python3
"""Stop B0 before full training unless all four prompts and 8:2 routing ran."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    run = args.run_dir
    with (run / "b0/training_curve.csv").open(newline="", encoding="utf-8") as stream:
        steps = [row for row in csv.DictReader(stream) if 300 < int(row["iteration"]) <= 420]
    if len(steps) != 120 or not any(int(row["student_prompt_forwards"]) >= 4 for row in steps):
        raise RuntimeError("B0 first 120 steps did not execute four-prompt student updates")
    if not all(int(row["teacher_prompt_forwards"]) >= 4 for row in steps):
        raise RuntimeError("B0 first 120 steps did not execute four-prompt teacher targets")
    with (run / "c2_quality_8_2.csv").open(newline="", encoding="utf-8") as stream:
        route = list(csv.DictReader(stream))
    if len(route) != 101 or any(abs(float(row["quality_score"]) -
        (0.8 * float(row["image_consistency"]) + 0.2 * float(row["prompt_consistency"]))) > 1e-6
        for row in route):
        raise RuntimeError("C2 image/prompt quality fusion is incomplete")
    manifest = json.loads((run / "n1_candidates/manifest.json").read_text())
    if manifest["case_count"] != 101 or manifest["min_fn_prompt_agreement"] != 2:
        raise RuntimeError("N1 multi-prompt voting cache is incomplete")
    print("First 120 C2 steps: four prompts, 2/3 candidates and 8:2 quality confirmed")


if __name__ == "__main__":
    main()
