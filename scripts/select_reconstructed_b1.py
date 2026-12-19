#!/usr/bin/env python3
"""Choose the short B1 arm from Test44 validation and gate removal."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

IMPLEMENTATION = "four_prompt_mixture_bce_anchor_squared_dice_v2"


def check_implementation(path: Path) -> None:
    summary = json.loads((path / "training_summary.json").read_text())
    if summary.get("reconstructed_c2_implementation") != IMPLEMENTATION:
        raise SystemExit(f"{path.name} uses the legacy reconstructed C2 gradient implementation; do not mix it with repaired arms")


def best_test(path: Path, maximum: int) -> dict:
    with (path / "metrics_summary.csv").open(newline="", encoding="utf-8") as stream:
        rows = [row for row in csv.DictReader(stream)
                if row["model"] == "student" and row["group"] == "test"
                and 300 <= int(row["iteration"]) <= maximum]
    if not rows:
        raise ValueError(f"No Test44 validation rows in {path}")
    return max(rows, key=lambda row: (float(row["mean_dice"]), -int(row["iteration"])))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--check-removal", choices=("b1_005", "b1_010"))
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    run = args.run_dir
    if args.preflight:
        check_implementation(run / "b0")
        summary = json.loads((run / "b0/training_summary.json").read_text())
        if int(summary["final_iteration"]) != 1000:
            raise SystemExit("B0 full 1000-step run is not complete")
        b0 = best_test(run / "b0", 1000)
        if float(b0["mean_dice"]) < 0.37:
            raise SystemExit("B0 has not approached 0.3774; stop before B1")
        print("B0 passed the reconstructed C2 gate")
        return
    if args.check_removal:
        check_implementation(run / "b0")
        check_implementation(run / args.check_removal)
        if int(json.loads((run / args.check_removal / "training_summary.json").read_text())["final_iteration"]) != 1000:
            raise SystemExit("Selected B1 full run is incomplete")
        b0 = best_test(run / "b0", 1000)
        b1 = best_test(run / args.check_removal, 1000)
        if float(b1["mean_dice"]) > max(float(b0["mean_dice"]), 0.38306):
            print("B1 exceeded B0 and 0.38306; running removal control")
            return
        raise SystemExit(1)
    baseline = best_test(run / "b0", 480)
    check_implementation(run / "b0")
    candidates = []
    for name in ("b1_005", "b1_010"):
        check_implementation(run / name)
        summary = json.loads((run / name / "training_summary.json").read_text())
        if int(summary["final_iteration"]) != 480:
            raise RuntimeError(f"{name} short run is incomplete")
        row = best_test(run / name, 480)
        precision_drop = float(baseline["mean_precision"]) - float(row["mean_precision"])
        recall_gain = float(row["mean_recall"]) - float(baseline["mean_recall"])
        eligible = precision_drop <= 0.02 or recall_gain >= 0.01
        candidates.append({"name": name, "step": int(row["iteration"]),
                           "dice": float(row["mean_dice"]),
                           "precision_drop": precision_drop, "recall_gain": recall_gain,
                           "eligible": eligible})
    acceptable = [row for row in candidates if row["eligible"] and
                  row["dice"] > float(baseline["mean_dice"])]
    decision = {"B0_short_best": {"step": int(baseline["iteration"]),
                                  "dice": float(baseline["mean_dice"])},
                "candidates": candidates,
                "selected": max(acceptable, key=lambda row: row["dice"])["name"] if acceptable else None,
                "precision_drop_rejection": 0.02, "minimum_recall_gain": 0.01}
    (run / "b1_selection.json").write_text(json.dumps(decision, indent=2), encoding="utf-8")
    if decision["selected"] is None:
        raise SystemExit("B1 screening did not improve B0; stop anchor route")
    print(decision["selected"])


if __name__ == "__main__":
    main()
