#!/usr/bin/env python3
"""Write a compact report from all completed whole-liver adaptation groups."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--output-stem", default="adaptation_summary")
    args = parser.parse_args()
    root = args.run_root.resolve()
    names = ("L1", "L2", "L3", "L3T", "L4", "L5", "L6")
    rows = []
    failures = []
    recovered_failures = []
    for name in names:
        attempts = sorted((root / "experiments" / name).glob("attempt-*/metrics_summary.json"))
        result_path = attempts[-1] if attempts else None
        if result_path is not None:
            lab = result_path.parent
        else:
            failed = sorted((root / "experiments" / name).glob("attempt-*/failure.json"))
            lab = failed[-1].parent if failed else root / "experiments" / name / "attempt-001"
        failure_path = lab / "failure.json"
        if result_path.is_symlink() or failure_path.is_symlink():
            raise ValueError(f"Unexpected symbolic link in experiment output: {lab}")
        if result_path is not None and result_path.is_file():
            result = json.loads(result_path.read_text(encoding="utf-8"))
            metric = result["independent_best"]
            rows.append({
                "group": name, "status": result["status"], "prompt": result["prompt"],
                "best_validation_dice": result["best_validation_dice"],
                "median_dice": metric["median_dice"], "mean_miou": metric["mean_miou"],
                "mean_precision": metric["mean_precision"], "mean_recall": metric["mean_recall"],
                "mean_hd95": metric["mean_hd95"], "mean_asd": metric["mean_asd"],
                "tp": metric["tp"], "fp": metric["fp"], "fn": metric["fn"],
                "mean_predicted_to_gt_volume_ratio": metric["mean_predicted_to_gt_volume_ratio"],
                "best_step": result["best_step"], "latest_step": result["latest_step"],
                "early_stop_reason": result["early_stop_reason"],
                "loss": result["loss"], "learning_rate": result["learning_rate"],
                "lora_scope": result["lora_scope"], "teacher": result["teacher"],
                "anchor_alpha": result["anchor_alpha"], "lab_dir": str(lab),
            })
            for old_failure in sorted((root / "experiments" / name).glob("attempt-*/failure.json")):
                detail = json.loads(old_failure.read_text(encoding="utf-8"))
                repair = old_failure.parent / "repair.json"
                detail.update({"group": name, "lab_dir": str(old_failure.parent)})
                if repair.is_file():
                    detail["repair"] = json.loads(repair.read_text(encoding="utf-8"))
                    detail["resolution"] = "repaired_in_place"
                elif old_failure.parent != lab:
                    detail["resolution"] = "superseded_by_later_attempt"
                else:
                    failures.append(detail)
                    continue
                recovered_failures.append(detail)
        elif failure_path.is_file():
            failures.append(json.loads(failure_path.read_text(encoding="utf-8")))
        else:
            failures.append({"group": name, "status": "not_run"})
    report_dir = root / "report"
    csv_path = report_dir / f"{args.output_stem}.csv"
    json_path = report_dir / f"{args.output_stem}.json"
    for path in (csv_path, json_path):
        if path.exists() or path.is_symlink():
            raise FileExistsError(f"Refusing to overwrite report: {path}")
    if rows:
        with csv_path.open("x", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    best = max(rows, key=lambda item: float(item["best_validation_dice"])) if rows else None
    payload = {"status": "complete" if len(rows) == len(names) and not failures else "partial",
               "split": "WCH_MRI145 DWI Validation44", "groups": rows,
               "recovered_failures": recovered_failures,
               "failures_or_unrun": failures,
               "best_group": best["group"] if best else None,
               "best_validation_dice": best["best_validation_dice"] if best else None,
               "csv_path": str(csv_path) if rows else None}
    json_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0 if rows else 1


if __name__ == "__main__":
    raise SystemExit(main())
