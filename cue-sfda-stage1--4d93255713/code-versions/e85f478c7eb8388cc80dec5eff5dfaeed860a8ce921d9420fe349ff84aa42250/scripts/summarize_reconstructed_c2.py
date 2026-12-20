#!/usr/bin/env python3
"""Write the one-page B0/B1 Test44 result and per-case Dice changes."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def best_rows(arm: Path) -> tuple[dict, dict[str, dict]]:
    summary = json.loads((arm / "training_summary.json").read_text())
    step = int(summary["best_iteration"])
    with (arm / "metrics_summary.csv").open(newline="", encoding="utf-8") as stream:
        aggregate = next(row for row in csv.DictReader(stream)
                         if row["model"] == "student" and row["group"] == "test"
                         and int(row["iteration"]) == step)
    with (arm / "metrics_per_case.csv").open(newline="", encoding="utf-8") as stream:
        cases = {row["case_id"]: row for row in csv.DictReader(stream)
                 if row["model"] == "student" and int(row["iteration"]) == step}
    if len(cases) != 44:
        raise ValueError(f"Expected 44 best-node cases in {arm}")
    return aggregate, cases


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    run = args.run_dir
    selection_path = run / "b1_selection.json"
    selected = json.loads(selection_path.read_text()).get("selected") if selection_path.exists() else None
    if selected and (run / selected / "training_summary.json").is_file() and int(
        json.loads((run / selected / "training_summary.json").read_text())["final_iteration"]
    ) == 1000:
        names = ["b0", selected]
    else:
        names = ["b0"] + [name for name in ("b1_005", "b1_010")
                          if (run / name / "training_summary.json").is_file()]
    if (run / "removed/training_summary.json").exists():
        names.append("removed")
    implementations = {}
    for name in names:
        run_summary = json.loads((run / name / "training_summary.json").read_text())
        implementations[name] = run_summary.get(
            "reconstructed_c2_implementation", "legacy gradient implementation"
        )
    scores = {}
    cases = {}
    for name in names:
        scores[name], cases[name] = best_rows(run / name)
    comparisons_allowed = len(set(implementations.values())) == 1
    if comparisons_allowed:
        base_cases = cases["b0"]
        comparison = []
        for case_id in sorted(base_cases):
            row = {"case_id": case_id, "b0_dice": base_cases[case_id]["dice"]}
            for name in names[1:]:
                row[f"{name}_dice"] = cases[name][case_id]["dice"]
                row[f"{name}_minus_b0"] = float(cases[name][case_id]["dice"]) - float(base_cases[case_id]["dice"])
            comparison.append(row)
        with (run / "per_case_dice_difference.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(comparison[0]))
            writer.writeheader()
            writer.writerows(comparison)
    columns = [("mean_dice", "Dice"), ("mean_iou", "Foreground IoU"),
               ("mean_miou", "mIoU"),
               ("mean_precision", "Precision"), ("mean_recall", "Recall"),
               ("mean_hd95", "HD95"), ("mean_asd", "ASD"),
               ("empty_prediction_cases", "Empty"),
               ("mean_predicted_volume_mm3", "FG volume mm³"),
               ("effective_updates", "Effective updates"),
               ("anchor_effective_updates", "Anchor updates"),
               ("anchor_trigger_rate", "Anchor trigger rate")]
    lines = ["# Reconstructed C2: 44-case validation", "",
             "| Arm | Step | Implementation | " + " | ".join(title for _, title in columns) + " |",
             "|---|---:|---|" + "---:|" * len(columns)]
    for name in names:
        row = scores[name]
        run_summary = json.loads((run / name / "training_summary.json").read_text())
        implementation = implementations[name]
        lines.append("| " + name + " | " + row["iteration"] + " | " + implementation + " | " +
                     " | ".join(
                         f"{float(row[key]):.4f}" if key in row else str(run_summary.get(key, ""))
                         for key, _ in columns
                     ) + " |")
    full_names = [name for name in names if int(json.loads(
        (run / name / "training_summary.json").read_text())["final_iteration"]) == 1000]
    lines.append("")
    if len(set(implementations.values())) == 1:
        best_name = max(full_names, key=lambda name: float(scores[name]["mean_dice"]))
        lines.append(f"Best full run: {best_name}. Exceeds 0.38306: " +
                     str(float(scores[best_name]["mean_dice"]) > 0.38306) + ".")
    else:
        lines.append("Legacy and repaired gradient implementations are mixed; treat legacy rows as historical and do not compare them with repaired arms.")
    details = "Per-case changes: `per_case_dice_difference.csv`." if comparisons_allowed else "Per-case comparison omitted because gradient implementations differ."
    lines.extend([f"Reproduce with `bash scripts/run_gpu0_full.sh {run.name}` then "
                  f"`bash scripts/run_gpu1_full.sh {run.name}`.", details, ""])
    (run / "RESULTS.md").write_text("\n".join(lines), encoding="utf-8")
    print(run / "RESULTS.md")


if __name__ == "__main__":
    main()
