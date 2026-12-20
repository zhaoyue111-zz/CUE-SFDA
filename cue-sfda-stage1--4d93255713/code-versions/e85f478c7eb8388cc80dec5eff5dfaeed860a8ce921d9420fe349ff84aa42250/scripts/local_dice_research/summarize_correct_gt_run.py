#!/usr/bin/env python3
"""Report raw, Stage W and B0 Validation44 metrics from the corrected run."""
from __future__ import annotations
import argparse,csv,json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
METRICS=("dice","iou","background_iou","miou","precision","recall","hd95","asd",
         "predicted_voxels","predicted_volume_mm3","empty_prediction","ground_truth_voxels","ground_truth_volume_mm3")

def read_rows(path):
    with path.open(newline="") as f:return list(csv.DictReader(f))

def curve_stats(stage_dir,best_iteration):
    rows=read_rows(stage_dir/"training_curve.csv") if (stage_dir/"training_curve.csv").is_file() else []
    def sum_int(key,upto):return sum(int(float(r.get(key,0) or 0)) for r in rows if int(r["iteration"])<=upto)
    return {"updates_to_best":sum_int("optimizer_step_executed",best_iteration),
            "total_updates":sum_int("optimizer_step_executed",10**12),
            "candidate_only_to_best":sum_int("candidate_only_effective_patches",best_iteration),
            "candidate_only_total":sum_int("candidate_only_effective_patches",10**12)}

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--output-root",type=Path,default=ROOT/"outputs/local_dice_research_20261219_gt_correct")
    ap.add_argument("--raw-metrics",type=Path,default=ROOT/"outputs/local_dice_research_20261219_gt_correct/legacy_reevaluation/raw_W_B0_E1/raw_voxtell/metrics_per_case.csv")
    ap.add_argument("--report-dir",type=Path,default=ROOT/"analysis/local_dice_research_20261219_gt_correct")
    a=ap.parse_args(); out=a.output_root.resolve(); report=a.report_dir.resolve(); report.mkdir(parents=True,exist_ok=True)
    entries=[]
    raw=read_rows(a.raw_metrics.resolve())
    entries.append(("raw_voxtell_zero_update",0,0,0,0,0,raw))
    for name,directory in (("stage_w",out/"stage_w"),("B0",out/"B0")):
        summary_path=directory/"training_summary.json"
        if not summary_path.is_file():continue
        summary=json.loads(summary_path.read_text());best=int(summary["best_iteration"])
        final_step=int(summary.get("final_stage_step",best))
        base_step=int(summary.get("global_iteration",final_step))-final_step
        best_metrics=directory/"evaluations"/f"iteration_{best:06d}"/"metrics_per_case.csv"
        entries.append((f"{name}_best",best,base_step+best,
                        int(summary.get("successful_optimizer_steps",0)),
                        int(summary.get("candidate_only_effective_patches",0)),
                        final_step,read_rows(best_metrics)))
        if name=="B0":
            zero=directory/"evaluations/iteration_000000/metrics_per_case.csv"
            entries.append(("B0_zero_update",0,base_step,0,0,final_step,read_rows(zero)))
    summary_rows=[]; per_case=[]
    for name,step,global_step,total_updates,total_candidate,final_step,rows in entries:
        stage_dir=out/"stage_w" if name.startswith("stage_w") else out/"B0"
        best_stats=curve_stats(stage_dir,step) if name.startswith(("stage_w","B0")) else {"updates_to_best":0,"candidate_only_to_best":0}
        def mean(key):return sum(float(r[key]) for r in rows)/len(rows)
        summary_rows.append({"model":name,"stage_step":step,"global_iteration":global_step,
            "mean_dice":mean("dice"),"mean_precision":mean("precision"),"mean_recall":mean("recall"),
            "mean_predicted_volume_mm3":mean("predicted_volume_mm3"),
            "empty_prediction_cases":sum(int(float(r["empty_prediction"])) for r in rows),
            "mean_foreground_iou":mean("iou"),"mean_miou":mean("miou"),
            "successful_optimizer_steps_to_best":best_stats.get("updates_to_best",0),
            "total_successful_optimizer_steps":total_updates,
            "candidate_only_patches_to_best":best_stats.get("candidate_only_to_best",0),
            "candidate_only_patches_total":total_candidate,"final_stage_step":final_step,"num_cases":len(rows)})
        for row in rows:per_case.append({"model":name,"stage_step":step,**row})
    if not entries:raise SystemExit("No corrected Stage W or B0 training summary is available yet")
    with (report/"correct_gt_run_summary.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(summary_rows[0]));w.writeheader();w.writerows(summary_rows)
    with (report/"correct_gt_run_per_case.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(per_case[0]));w.writeheader();w.writerows(per_case)
    retention=[]
    assets=ROOT/"analysis/local_dice_research_20261219_gt_correct"
    for label,manifest_path in (("raw_voxtell",assets/"raw_assets/pixel_cache/manifest.csv"),
                                ("W-best",assets/"wbest_assets/pixel_cache/manifest.csv")):
        if not manifest_path.is_file():continue
        rows=read_rows(manifest_path)
        fg_valid=sum(int(r["foreground_valid_voxels"]) for r in rows)
        fg_kept=sum(int(r["foreground_reliable_voxels"]) for r in rows)
        bg_valid=sum(int(r["background_valid_voxels"]) for r in rows)
        bg_kept=sum(int(r["background_reliable_voxels"]) for r in rows)
        retention.append({"source":label,"cases":len(rows),"foreground_valid_voxels":fg_valid,
          "foreground_reliable_voxels":fg_kept,"foreground_retention":fg_kept/max(fg_valid,1),
          "foreground_case_macro_retention":sum(float(r["foreground_reliable_rate"]) for r in rows)/len(rows),
          "background_valid_voxels":bg_valid,"background_reliable_voxels":bg_kept,
          "background_retention":bg_kept/max(bg_valid,1),
          "background_case_macro_retention":sum(float(r["background_reliable_rate"]) for r in rows)/len(rows),
          "padding_included":False})
    if retention:
        with (report/"reliability_retention_summary.csv").open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(retention[0]));w.writeheader();w.writerows(retention)
    lines=["# Correct tumor-GT training results","","Validation44; `DWI/labels`, label 1. All means are case macro averages.",
      "`raw_voxtell_zero_update` is the frozen original model. `B0_zero_update` is W-best before B0 updates.",
      "| Model | Stage step | Global step | Dice | Precision | Recall | Predicted volume (mm³) | Empty cases | Successful updates to best / total | Candidate-only patches to best / total |",
      "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in summary_rows:
        lines.append(f"| {r['model']} | {r['stage_step']} | {r['global_iteration']} | {r['mean_dice']:.6f} | {r['mean_precision']:.6f} | {r['mean_recall']:.6f} | {r['mean_predicted_volume_mm3']:.1f} | {r['empty_prediction_cases']} | {r['successful_optimizer_steps_to_best']} / {r['total_successful_optimizer_steps']} | {r['candidate_only_patches_to_best']} / {r['candidate_only_patches_total']} |")
    if retention:
        lines += ["", "## Otsu reliable-pixel retention", "", "Rates use valid ROI voxels only; padding is excluded.",
          "| Source | Cases | Foreground kept / valid | Foreground rate | Background kept / valid | Background rate |",
          "|---|---:|---:|---:|---:|---:|"]
        for r in retention:
            lines.append(f"| {r['source']} | {r['cases']} | {r['foreground_reliable_voxels']} / {r['foreground_valid_voxels']} | {r['foreground_retention']:.4%} (case macro {r['foreground_case_macro_retention']:.4%}) | {r['background_reliable_voxels']} / {r['background_valid_voxels']} | {r['background_retention']:.4%} (case macro {r['background_case_macro_retention']:.4%}) |")
    (report/"correct_gt_run_report.md").write_text("\n".join(lines)+"\n")
    print(f"wrote {len(summary_rows)} model rows and {len(per_case)} case rows")

if __name__=="__main__":main()
