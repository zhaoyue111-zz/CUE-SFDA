#!/usr/bin/env python3
"""Combine historical S0/S1 controls and N1--N4 evaluations after runs finish."""
from __future__ import annotations
import argparse,csv
from pathlib import Path
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
DEFAULTS={"P3a@300":ROOT/"outputs/p3a_stage2_low_confidence/baseline_iteration_000300","S0":ROOT/"outputs/p3a_stage2_low_confidence/S0","S1":ROOT/"outputs/p3a_stage2_low_confidence/S1","S1-FP":ROOT/"outputs/p3a_stage2_directional/S1-FP","S1-FN":ROOT/"outputs/p3a_stage2_directional/S1-FN",**{f"N{i}":ROOT/f"outputs/p3a_stage2_refreshed/N{i}" for i in range(1,5)}}

def main():
 ap=argparse.ArgumentParser();ap.add_argument("--output",type=Path,default=ROOT/"outputs/p3a_stage2_refreshed/summary");ap.add_argument("--result",action="append",default=[],help="NAME=/path/to/result (overrides defaults)");ap.add_argument("--candidate-audit",type=Path,default=ROOT/"analysis/p3a_refreshed_candidates/candidate_offline_gt_audit.csv");a=ap.parse_args()
 paths=dict(DEFAULTS)
 for item in a.result:
  name,path=item.split("=",1);paths[name]=Path(path)
 curves=[]
 for name,root in paths.items():
  p=root/"metrics_summary.csv"
  if not p.is_file():continue
  df=pd.read_csv(p);df.insert(0,"method",name);curves.append(df)
 if not curves:raise FileNotFoundError("No result metrics_summary.csv files found")
 curve=pd.concat(curves,ignore_index=True,sort=False);out=a.output.resolve();out.mkdir(parents=True,exist_ok=True);curve.to_csv(out/"complete_train_test_all_curves.csv",index=False)
 test=curve[(curve.group=="test")&(curve.model=="student")]
 peaks=[]
 for name,group in test.groupby("method"):
  peak=group.loc[group.mean_dice.astype(float).idxmax()];final=group.loc[group.iteration.astype(int).idxmax()]
  at=curve[(curve.method==name)&(curve.iteration==peak.iteration)&(curve.group.isin(["train","test","all"]))]
  final_at=curve[(curve.method==name)&(curve.iteration==final.iteration)&(curve.group.isin(["train","test","all"]))]
  peaks.append({"method":name,"test_peak_dice":float(peak.mean_dice),"peak_iteration":int(peak.iteration),"test_final_dice":float(final.mean_dice),"final_iteration":int(final.iteration),"peak_train_dice":float(at[at.group=="train"].mean_dice.iloc[0]) if (at.group=="train").any() else float("nan"),"peak_all_dice":float(at[at.group=="all"].mean_dice.iloc[0]) if (at.group=="all").any() else float("nan"),"final_train_dice":float(final_at[final_at.group=="train"].mean_dice.iloc[0]) if (final_at.group=="train").any() else float("nan"),"final_all_dice":float(final_at[final_at.group=="all"].mean_dice.iloc[0]) if (final_at.group=="all").any() else float("nan"),"test_peak_is_posthoc":True})
 pd.DataFrame(peaks).to_csv(out/"peak_and_final.csv",index=False)
 wide=curve[curve.group.isin(["train","test","all"])].pivot_table(index=["iteration","group"],columns="method",values="mean_dice",aggfunc="first").reset_index()
 for control in ("S0","S1"):
  if control in wide:
   for method in ("N1","N2","N3","N4"):
    if method in wide:wide[f"{method}_minus_{control}"]=wide[method]-wide[control]
 wide.to_csv(out/"same_iteration_differences.csv",index=False)
 if a.candidate_audit.is_file():
  audit=pd.read_csv(a.candidate_audit);summary=audit.groupby(["method","candidate_class"],dropna=False).agg(cases=("case_id","nunique"),candidate_voxels=("candidate_voxels","sum"),correct=("correct_against_p300_residual_error","sum"),available_errors=("available_p300_error_voxels","sum"),correct_p0=("correct_against_p0_error","sum"),available_p0_errors=("available_p0_error_voxels","sum"),available_same_direction=("available_same_direction_voxels","sum"),old_candidate_voxels=("old_s1_candidate_voxels","sum"),new_old_intersection=("new_old_intersection","sum"),new_only=("new_only_voxels","sum"),old_only=("old_only_voxels","sum")).reset_index();summary["precision"]=summary.correct/summary.candidate_voxels.replace(0,float("nan"));summary["p300_error_coverage"]=summary.correct/summary.available_errors.replace(0,float("nan"));summary["p0_error_coverage"]=summary.correct_p0/summary.available_p0_errors.replace(0,float("nan"));summary["same_direction_coverage"]=summary.correct/summary.available_same_direction.replace(0,float("nan"));summary.to_csv(out/"candidate_quality.csv",index=False)
 training=[]; per_case=[]; regional=[]
 for name,root in paths.items():
  p=root/"training_curve.csv"
  if p.is_file():
   df=pd.read_csv(p);df.insert(0,"method",name);training.append(df)
  p=root/"metrics_per_case.csv"
  if p.is_file():
   df=pd.read_csv(p);df.insert(0,"method",name);per_case.append(df)
  p=root/"regional_gt_summary.csv"
  if p.is_file():
   df=pd.read_csv(p);df.insert(0,"method",name);regional.append(df)
 if training:
  train_curve=pd.concat(training,ignore_index=True,sort=False);train_curve.to_csv(out/"training_and_resource_curves.csv",index=False)
  numeric=[c for c in ("effective_patches","optimizer_step_executed","successful_optimizer_steps","amp_overflow_skips","n4_low_only_patches","n4_low_only_case","n4_low_only_candidate_voxels","n4_low_only_fn_voxels","n4_low_only_fp_voxels","n3_a_used_voxels","n3_b_used_voxels","n3_c_used_voxels","n3_d_used_voxels","gpu_peak_allocated_bytes","cpu_maxrss_bytes") if c in train_curve]
  if numeric:train_curve.groupby("method")[numeric].agg(["sum","max","mean"]).to_csv(out/"training_resource_summary.csv")
 if per_case:
  cases=pd.concat(per_case,ignore_index=True,sort=False);cases.to_csv(out/"all_per_case_evaluations.csv",index=False)
  low=cases[(cases.group.astype(str).str.contains("dice_0_0.1")) | (cases.dice.astype(float)<0.1)]
  low.groupby(["method","iteration"],dropna=False).agg(cases=("case_id","nunique"),mean_dice=("dice","mean"),empty_predictions=("empty_prediction","sum")).reset_index().to_csv(out/"low_dice_and_empty_case_changes.csv",index=False)
 if regional:pd.concat(regional,ignore_index=True,sort=False).to_csv(out/"regional_gt_comparison.csv",index=False)
 print(f"Wrote {out}")
if __name__=="__main__":main()
