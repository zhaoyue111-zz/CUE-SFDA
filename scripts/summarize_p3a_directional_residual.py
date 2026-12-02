#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def rows(path: Path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def metric_row(path: Path, group: str):
    found = [row for row in rows(path) if row["group"] == group]
    if found and "iteration" in found[0]:
        found = [row for row in found if int(row["iteration"]) == 600]
    if len(found) != 1:
        raise ValueError(f"Expected one {group} row in {path}, got {len(found)}")
    return found[0]


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize S1 directional and local residual experiments")
    parser.add_argument("--directional-root", type=Path, default=Path("outputs/p3a_stage2_directional"))
    parser.add_argument("--residual-root", type=Path, default=Path("outputs/p3a_stage2_residual"))
    parser.add_argument("--output", type=Path, default=Path("outputs/p3a_stage2_directional_residual"))
    args = parser.parse_args()
    out = args.output.expanduser().resolve(); out.mkdir(parents=True, exist_ok=True)
    summary = []
    lines = ["# S1 Directional Ablation and Spatial Residual Report", "",
        "All methods start from the same P3a iteration-300 checkpoint. S1-FP/FN change only the enabled S1 direction. R1 freezes the complete P3a model and optimizes a zero-initialized 1x1 shared MLP. Test gates must come from the frozen source model and are generated independently of GT.", "",
        "| Method | Group | Dice | IoU | Precision | Recall | HD95 valid | ASD valid | Predicted volume mm³ | Empty cases |", "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    paths = {
        "S1-FP": args.directional_root / "S1-FP" / "metrics_summary.csv",
        "S1-FN": args.directional_root / "S1-FN" / "metrics_summary.csv",
    }
    for method in ("R1-FP", "R1-FN", "R1-Both"):
        paths[method] = args.residual_root / method / "evaluations/iteration_000600/metrics_summary.csv"
    for method, path in paths.items():
        for group in ("train", "test", "all", "high", "low", "dice_0_0.1", "dice_0.1_0.5", "dice_0.5_plus"):
            try:
                row = metric_row(path, group)
            except (FileNotFoundError, ValueError):
                if group in {"high", "low", "dice_0_0.1", "dice_0.1_0.5", "dice_0.5_plus"}:
                    continue
                raise
            normalized = {"method": method, **row}
            summary.append(normalized)
            lines.append(f"| {method} | {group} | {float(row['mean_dice']):.4f} | {float(row['mean_iou']):.4f} | {float(row['mean_precision']):.4f} | {float(row['mean_recall']):.4f} | {row.get('hd95_valid_cases', '')} | {row.get('asd_valid_cases', '')} | {float(row['mean_predicted_volume_mm3']):.1f} | {row['empty_prediction_cases']} |")
    if summary:
        fields = list(summary[0])
        with (out / "summary.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
            writer.writeheader(); writer.writerows(summary)
    lines.extend(["", "## Direct correction comparison", "",
        "Run the three R-Direct methods on the same gate caches, then compare their `metrics_summary.csv` with R1-FP/FN/Both. R-Direct contains no learned parameters. A separate `candidate_state_audit.csv` records whether P3a@300 had already corrected each source-model candidate before this stage.", "",
        "## Spatial protection checks", "",
        "For each R1 evaluation node, inspect `prediction_change_audit.csv`: gate-outside changes are required to be zero. Inspect `candidate_state_audit.csv` for actual corrected/worsened candidates and `metrics_per_case.csv` for changed voxels versus P3a@300. `R1-Both` applies signed straight-through residual projection and only changes the union of C_FP/C_FN.", "",
        "## Training details", "",
        "The residual head has 1,409 trainable parameters (42→32→1). Base VoxTell and all P3a LoRA parameters are frozen. The head input concatenates D5 pre-head (32), base logit (1), source P0 (1), three alternative Prompt probabilities (3), Pixel PE (1), S1 foreground/background evidence (2), and UF/UB flags (2). D5 is computed on its native 192³ patch grid and only gate coordinates are gathered. R1 uses raw cropped image tiles to keep the evidence and D5 coordinates aligned; this is the documented augmentation difference from S1. No EMA Teacher is used.", "",
        "The forward direction projection is `FP=min(r,0)` and `FN=max(r,0)`. A straight-through backward passes gradients through the projection at zero. The final MLP layer is zero initialized, so initial logits exactly equal P3a while the first backward can update the output layer. Training and inference use the same projection.", "",
        "Test gate caches are built from original frozen-source P0, ten historical photometric Image views, four historical Prompt views, exact P3a entropy PE/Otsu masks, and S1 direction consensus. The cache generator has no GT argument. Training caches and test caches are separate.", "",
        "## Evaluation limits", "",
        "GT is accessed only by the evaluation path after predictions are complete. The Test44 results remain exploratory because P3a@300 was selected using the historical test set. This summarizer does not run inference; it only reads completed result files.", ""])
    (out / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({"summary_rows": len(summary), "report": str(out / "REPORT.md")}))


if __name__ == "__main__":
    main()
