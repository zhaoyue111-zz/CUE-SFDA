#!/usr/bin/env python3
"""Combine correct-tumor-GT reevaluations of raw and retained checkpoints."""
from __future__ import annotations
import argparse, csv, json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--indices",nargs="+",type=Path,required=True)
    ap.add_argument("--output",type=Path,required=True)
    a=ap.parse_args(); out=a.output.resolve(); out.mkdir(parents=True,exist_ok=True)
    summary=[]; per_case=[]
    for index_path in a.indices:
        index_path=index_path.resolve(); index=json.loads(index_path.read_text())
        if index["evaluation_gt"]!="/data/hilab/datasets/WCH_MRI145/DWI/labels" or index["label_value"]!=1:
            raise ValueError(f"Wrong GT contract in {index_path}")
        for item in index["evaluations"]:
            role=("raw" if item["name"]=="raw_voxtell" else
                  "best" if item["name"].endswith("_best_rescored") else
                  "latest" if item["name"].endswith("_latest_rescored") else "unknown")
            summary.append({"model":item["name"],"checkpoint_role":role,
                "saved_iteration":item.get("saved_iteration"),"mean_dice":item["mean_dice"],
                "mean_precision":item["mean_precision"],"mean_recall":item["mean_recall"],
                "mean_predicted_volume_mm3":item["mean_predicted_volume_mm3"],
                "empty_prediction_cases":item["empty_prediction_cases"],
                "mean_foreground_iou":item["mean_foreground_iou"],"mean_miou":item["mean_miou"],
                "mean_hd95":item["mean_hd95"],"mean_asd":item["mean_asd"],"num_cases":item["num_cases"],
                "selection_gt":"not_applicable_raw" if role=="raw" else item["legacy_selection_gt"],
                "evaluation_gt":index["evaluation_gt"],"source_checkpoint":item.get("source_checkpoint",item.get("source"))})
            if role=="raw":
                metrics_dir=index_path.parent/item["name"]
            else:
                metrics_dir=index_path.parent/item["name"]
            metrics_path=metrics_dir/"metrics_per_case.csv"
            with metrics_path.open(newline="") as f:
                for row in csv.DictReader(f):
                    per_case.append({"model":item["name"],"saved_iteration":item.get("saved_iteration"),
                                     "selection_gt":"not_applicable_raw" if role=="raw" else item["legacy_selection_gt"],
                                     "evaluation_gt":index["evaluation_gt"],**row})
    if not summary: raise ValueError("No correct-GT evaluations were found")
    with (out/"legacy_reevaluation_summary.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(summary[0]));w.writeheader();w.writerows(summary)
    with (out/"legacy_reevaluation_per_case.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(per_case[0]));w.writeheader();w.writerows(per_case)
    lines=["# Retained-model reevaluation under tumor GT", "",
      "Evaluation: Validation44, `DWI/labels`, label 1. Old CSVs were not read or reused.",
      "Legacy checkpoints were originally selected against the organ mask `DWI/liver`; rescored rows below are not correct-GT-selected best checkpoints.",
      "Only retained `best.pt` and `latest.pt` files were available, so a full correct-GT selection curve cannot be reconstructed.",
      "Legacy B1 rows also contain the feature-pooling implementation defect and are retained for issue documentation, not as a final route conclusion.",
      "", "| Model/checkpoint | Saved step | Dice | Precision | Recall | Predicted volume (mm³) | Empty predictions |",
      "|---|---:|---:|---:|---:|---:|---:|"]
    for row in summary:
        lines.append(f"| {row['model']} | {row['saved_iteration'] if row['saved_iteration'] is not None else '—'} | {row['mean_dice']:.6f} | {row['mean_precision']:.6f} | {row['mean_recall']:.6f} | {row['mean_predicted_volume_mm3']:.1f} | {row['empty_prediction_cases']} |")
    (out/"legacy_reevaluation_report.md").write_text("\n".join(lines)+"\n")
    print(f"wrote {len(summary)} summary rows and {len(per_case)} case rows to {out}")

if __name__=="__main__": main()
