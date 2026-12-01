#!/usr/bin/env python3
"""Post-hoc aggregation for the seven foreground-recovery runs and historical P3a."""
from __future__ import annotations

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/foreground_recovery"
METHODS = ("M0", "M1a", "M1b", "M2", "M3", "M4", "M5")
HISTORY = ROOT / "outputs/ema_self_training/P3a/metrics_summary.csv"


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def number(row: dict, key: str, default=float("nan")) -> float:
    try:
        return float(row[key])
    except (KeyError, TypeError, ValueError):
        return default


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    keys = list(dict.fromkeys(key for row in rows for key in row))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    combined: list[dict] = []
    for method in METHODS:
        for row in read_csv(OUT / method / "metrics_summary.csv"):
            combined.append({"experiment": method, **row})
    for row in read_csv(HISTORY):
        combined.append({"experiment": "Historical_P3a", **row})
    write_csv(OUT / "summary_all_methods.csv", combined)

    key_rows = []
    for method in (*METHODS, "Historical_P3a"):
        values = [r for r in combined if r["experiment"] == method]
        for role in ("student", "teacher"):
            for group in ("train", "test", "all"):
                subsets = {}
                for row in values:
                    if row.get("model") == role and row.get("group") == group:
                        subsets.setdefault(row.get("prompt", "liver cancer"), []).append(row)
                for prompt, subset in subsets.items():
                    final = max(subset, key=lambda row: number(row, "iteration", -1))
                    peak = max(subset, key=lambda row: number(row, "mean_dice", float("-inf")))
                    key_rows.append({
                    "experiment": method, "model": role, "group": group,
                    "prompt": prompt,
                    "final_iteration": final.get("iteration"),
                    "final_dice": final.get("mean_dice"),
                    "final_miou": final.get("mean_iou"),
                    "final_precision": final.get("mean_precision"),
                    "final_recall": final.get("mean_recall"),
                    "final_hd95": final.get("mean_hd95"),
                    "final_asd": final.get("mean_asd"),
                    "hd95_valid_cases": final.get("hd95_valid_cases"),
                    "asd_valid_cases": final.get("asd_valid_cases"),
                    "final_empty_cases": final.get("empty_prediction_cases"),
                    "final_mean_predicted_voxels": final.get("mean_predicted_voxels"),
                    "posthoc_peak_dice": peak.get("mean_dice"),
                    "posthoc_peak_iteration": peak.get("iteration"),
                    })
    write_csv(OUT / "summary_final_and_peak.csv", key_rows)

    lines = [
        "# Foreground Recovery SFDA Experiment Report",
        "",
        "This report is generated from the completed run CSVs. Peak iteration is a post-hoc statistic and was not used for checkpoint selection.",
        "",
        "## Final and post-hoc peak results",
        "",
        "| Method | Prompt | Model | Group | Final Dice | Final mIoU | Precision | Recall | HD95 | ASD | Empty cases | Peak Dice (iteration) |",
        "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in key_rows:
        lines.append(
            f"| {r['experiment']} | {r['prompt']} | {r['model']} | {r['group']} | {r['final_dice']} | "
            f"{r['final_miou']} | {r['final_precision']} | {r['final_recall']} | "
            f"{r['final_hd95']} ({r['hd95_valid_cases']}) | {r['final_asd']} ({r['asd_valid_cases']}) | "
            f"{r['final_empty_cases']} | {r['posthoc_peak_dice']} ({r['posthoc_peak_iteration']}) |"
        )
    lines += [
        "",
        "HD95 and ASD show the number of finite cases in parentheses. Empty-prediction handling follows the evaluator; non-finite values are excluded from the mean only and remain counted through valid-case columns.",
        "",
        "## Method questions",
        "",
        "The rows above support the requested comparisons: M0 vs historical P3a measures the refreshed PE effect; M1a/M1b vs M0 measure direct completion; M2/M3 vs M1a measure visual and structural evidence; M4 measures cross-prompt transfer; M5 measures partial supervision. Compare the full learning curves and per-case rows before drawing conclusions about early gains, late over-segmentation, or collapse.",
        "",
        "Candidate selection TP, FP, precision, and FN coverage are in each run's `candidate_offline_gt_audit.csv`. These files are post-hoc reports and are not consumed by training.",
        "",
        "Training curves, per-case evaluations, fixed candidate masks, configs, and checkpoints remain in each method's isolated output directory.",
        "",
    ]
    (OUT / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
