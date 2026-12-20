#!/usr/bin/env python3
"""Offline-only GT audit. Candidate construction/training never imports this module."""
from __future__ import annotations
import argparse,csv,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/"src"))
import numpy as np
from nnunetv2.imageio.nibabel_reader_writer import NibabelIOWithReorient
from nnunetv2.preprocessing.cropping.cropping import crop_to_nonzero
from cue_sfda.data import load_split
from cue_sfda.engine.otsu_ema_self_training import _case_id
from cue_sfda.engine.ema_self_training import _write_csv
from cue_sfda.engine.p3a_refreshed_supervision import roi_bounds_to_slicer

def main():
 ap=argparse.ArgumentParser();ap.add_argument("--config",type=Path,default=ROOT/"configs/p3a_stage2_s1.yaml");ap.add_argument("--views",type=Path,default=ROOT/"analysis/p3a_refreshed_views/probabilities");ap.add_argument("--candidates",type=Path,default=ROOT/"analysis/p3a_refreshed_candidates");ap.add_argument("--legacy",type=Path,default=ROOT/"outputs/p3a_stage2_low_confidence/shared_supervision");ap.add_argument("--output",type=Path,default=ROOT/"analysis/p3a_refreshed_candidates/candidate_offline_gt_audit.csv");a=ap.parse_args()
 import yaml
 cfg=yaml.safe_load(a.config.read_text());train,_=load_split(cfg["data"]["image_dir"],cfg["data"]["split_json"]);reader=NibabelIOWithReorient();gtroot=Path(cfg["p3a_stage2"]["gt_path"]);rows=[]
 fields={"N1":{"fn":"n1_fn","fp":"n1_fp"},"N2":{"fn":"n2_fn","fp":"n2_fp"},"N3":{"A":"n3_a","B":"n3_b","C":"n3_c","D":"n3_d"},"N4":{"fn":"n4_fn","fp":"n4_fp"}}
 for case in sorted(train,key=lambda x:x.name):
  cid=_case_id(case.name)
  with np.load(a.views/f"{cid}.npz",allow_pickle=False) as z: meta=json.loads(str(z["metadata"].item()));p=z["p300"]>=.5
  roi=roi_bounds_to_slicer(meta["roi_slicer"])
  gt,_=reader.read_seg(str(gtroot/case.name));img,_=reader.read_images([str(case.image_path)]);_,_,crop=crop_to_nonzero(img.astype(np.float32,copy=False),None);cs=tuple(slice(int(lo),int(hi)) for lo,hi in crop);truth=(np.squeeze(gt)==int(cfg["evaluation"]["label_value"]))[cs]
  if truth.shape!=p.shape:raise ValueError(f"GT/cache ROI mismatch {case.name}: {truth.shape} vs {p.shape}")
  with np.load(a.candidates/f"{cid}.npz",allow_pickle=False) as z, np.load(a.legacy/f"{cid}.npz",allow_pickle=False) as old:
   p0=old["original_binary"].astype(bool)[0][roi]
   for method,dirs in fields.items():
    for direction,key in dirs.items():
     mask=z[key].astype(bool)[roi]
     expected=((~p & truth) if direction in {"fn","A"} else (p & ~truth) if direction in {"fp","B"} else (p & truth) if direction=="C" else (~p & ~truth))
     old_key="s1_fn" if direction in {"fn","A"} else "s1_fp" if direction in {"fp","B"} else None
     old_mask=old[old_key].astype(bool)[0][roi] if old_key else np.zeros_like(mask)
     p0_error=((~p0 & truth) if direction in {"fn","A"} else (p0 & ~truth) if direction in {"fp","B"} else np.zeros_like(mask))
     is_error=direction in {"fn","fp","A","B"}; denominator=int(expected.sum());p0_denominator=int(p0_error.sum())
     rows.append({"case_id":case.name,"method":method,"candidate_class":direction,"candidate_voxels":int(mask.sum()),"correct_against_p300_residual_error":int((mask&expected).sum()),"precision":float((mask&expected).sum()/mask.sum()) if mask.any() else float("nan"),"covered_p300_error_voxels":int((mask&expected).sum()) if is_error else 0,"available_p300_error_voxels":denominator if is_error else 0,"p300_error_coverage":float((mask&expected).sum()/denominator) if is_error and denominator else float("nan"),"correct_against_p0_error":int((mask&p0_error).sum()),"available_p0_error_voxels":p0_denominator,"p0_error_coverage":float((mask&p0_error).sum()/p0_denominator) if p0_denominator else float("nan"),"available_same_direction_voxels":denominator if not is_error else 0,"same_direction_coverage":float((mask&expected).sum()/denominator) if not is_error and denominator else float("nan"),"historical_s1_candidate_p0_precision":float((old_mask&p0_error).sum()/old_mask.sum()) if old_mask.any() else float("nan"),"old_s1_candidate_voxels":int(old_mask.sum()),"new_old_intersection":int((mask&old_mask).sum()),"new_only_voxels":int((mask&~old_mask).sum()),"old_only_voxels":int((old_mask&~mask).sum()),"gt_used_for_training":False})
 _write_csv(a.output,rows);print(f"wrote {len(rows)} offline audit rows to {a.output}")
if __name__=="__main__":main()
