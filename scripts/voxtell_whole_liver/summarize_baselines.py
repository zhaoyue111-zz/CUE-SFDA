#!/usr/bin/env python3
"""Collect completed independent raw-prompt baseline LAB_DIR summaries."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    args = parser.parse_args()
    root = args.run_root.resolve()
    prompts = ["liver", "whole liver", "entire liver", "complete liver", "hepatic organ"]
    rows = []
    for prompt in prompts:
        slug = prompt.replace(" ", "_")
        lab_dir = root / "experiments" / f"ZS_{slug}" / "attempt-001"
        path = lab_dir / "metrics_summary.json"
        if path.is_symlink() or not path.is_file():
            raise FileNotFoundError(f"Missing completed baseline summary: {path}")
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("status") != "complete" or payload.get("prompt") != prompt:
            raise ValueError(f"Baseline identity mismatch: {path}")
        rows.append({
            "group": f"ZS_{slug}", "prompt": prompt,
            "mean_dice": payload["mean_dice"], "median_dice": payload["median_dice"],
            "mean_miou": payload["mean_miou"],
            "mean_precision": payload["mean_precision"],
            "mean_recall": payload["mean_recall"],
            "mean_hd95": payload["mean_hd95"], "mean_asd": payload["mean_asd"],
            "mean_predicted_to_gt_volume_ratio": payload["mean_predicted_to_gt_volume_ratio"],
            "tp": payload["tp"], "fp": payload["fp"], "fn": payload["fn"],
            "cases": payload["case_count"],
            "lab_dir": str(lab_dir),
            "raw_voxtell_sha256": payload["raw_voxtell_sha256"],
            "split_sha256": payload["split_sha256"],
        })
    report_dir = root / "report"
    report_dir.mkdir(parents=True, exist_ok=True)
    output = report_dir / "baseline_prompt_sweep.csv"
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Refusing to overwrite baseline report: {output}")
    with output.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    best = max(rows, key=lambda row: (float(row["mean_dice"]), row["prompt"]))
    report = {
        "status": "complete",
        "split": "WCH_MRI145 DWI Validation44",
        "selection_scope": "development-only prompt comparison on the requested Validation44",
        "prompts": rows,
        "best_mean_dice_prompt": best["prompt"],
        "best_mean_dice": best["mean_dice"],
        "baseline_csv": str(output),
    }
    json_path = report_dir / "baseline_prompt_sweep.json"
    if json_path.exists() or json_path.is_symlink():
        raise FileExistsError(f"Refusing to overwrite baseline report: {json_path}")
    json_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
