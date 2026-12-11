#!/usr/bin/env python3
"""Materialize reviewable T0--T3 configs without launching training."""
from __future__ import annotations
import argparse
from copy import deepcopy
from pathlib import Path
import yaml

ROOT=Path(__file__).resolve().parents[2]
EXPS={
 "T0":{"metric":"pe","cache":"analysis/hierarchical_cross_modal_dice/training_cache/T0_pe","kernel":1,"weights":(.5,.5,0)},
 "T1":{"metric":"pointwise_classaware_dice","cache":"analysis/hierarchical_cross_modal_dice/training_cache/T1_pointwise_classaware","kernel":1,"weights":(.2,.6,.2)},
 "T2":{"metric":"local_symmetric_dice","cache":"analysis/hierarchical_cross_modal_dice/training_cache/T2_local3_symmetric","kernel":3,"weights":(0,1,0)},
 "T3":{"metric":"pointwise_classaware_dice","cache":"analysis/hierarchical_cross_modal_dice/training_cache/T3_cross_classaware","kernel":1,"weights":(.2,.4,.4)},
}

def main():
 ap=argparse.ArgumentParser();ap.add_argument("--out",type=Path,default=ROOT/"configs/hierarchical_cross_modal_dice/generated");args=ap.parse_args()
 stage1_base=yaml.safe_load((ROOT/"configs/otsu_p3a_pe.yaml").read_text())
 stage2_base=yaml.safe_load((ROOT/"configs/p3a_stage2_n1.yaml").read_text())
 args.out.mkdir(parents=True,exist_ok=True)
 for name,spec in EXPS.items():
  c=deepcopy(stage1_base);c["experiment"]["output_dir"]=f"outputs/hierarchical_cross_modal_dice/{name}/stage1"
  c["method"]["iterations"]=1000;c["train"]["early_stopping_patience"]=5;c["train"]["validation_every"]=30;c["train"]["save_every"]=30
  c["otsu_self_training"]["pixel_pe_cache_dir"]=spec["cache"]
  c["liver_n1_search"]={"enabled":True,"stage":"stage1","evaluation_every":30,"max_iterations":1000,"patience_evaluations":5,"min_delta":0.0,
                        "selection_set":"Train101 internal validation"}
  c["liver_n1_protected"]={"enabled":True,"partition_csv":"analysis/liver_n1/source_views/high_low_partition.csv",
                            "validation_high":12,"validation_low":8,"volume":{"weight":0.0},
                            "reliable_background":{"weight":0.0},"spatial":{"weight":0.0}}
  c["hierarchical_cross_modal_dice"]={"metric":spec["metric"],"cache_dir":spec["cache"],"kernel_size":spec["kernel"],"epsilon":1e-6,
    "lambda_image":spec["weights"][0],"lambda_prompt":spec["weights"][1],"lambda_cross":spec["weights"][2],"empty_aware_case_routing":False}
  (args.out/f"{name}_stage1.yaml").write_text(yaml.safe_dump(c,sort_keys=False),encoding="utf-8")
  s=deepcopy(stage2_base);s["experiment"]["output_dir"]=f"outputs/hierarchical_cross_modal_dice/{name}/stage2"
  s["otsu_self_training"]["pixel_pe_cache_dir"]=spec["cache"]
  s["p3a_stage2"]["p3a_mask_dir"]=f"outputs/hierarchical_cross_modal_dice/{name}/stage1/fixed_otsu_masks"
  s["p3a_stage2"]["base_checkpoint"]=f"outputs/hierarchical_cross_modal_dice/{name}/stage1/checkpoints/best.pt"
  s["p3a_stage2"]["refreshed_view_cache_dir"]=f"analysis/hierarchical_cross_modal_dice/{name}/refreshed_views"
  s["p3a_stage2"]["refreshed_candidate_dir"]=f"analysis/hierarchical_cross_modal_dice/{name}/refreshed_candidates"
  s["p3a_stage2"]["full_training_iterations"]=1000;s["p3a_stage2"]["max_new_iterations"]=1000;s["p3a_stage2"]["total_global_iteration"]=2000
  s["p3a_stage2"]["early_stopping"]={"patience_evaluations":5,"min_delta":0.0,"criterion":"training_loss"}
  s["method"]["iterations"]=2000;s["train"]["early_stopping_patience"]=5;s["train"]["validation_every"]=30;s["train"]["save_every"]=30
  s["liver_n1_search"]={"enabled":True,"stage":"stage2","max_new_iterations":1000,"evaluation_every":30,"patience_evaluations":5,"min_delta":0.0,
                        "selection_set":"Train101 (stage2 training-set monitoring)"}
  s["hierarchical_cross_modal_dice"]=c["hierarchical_cross_modal_dice"]
  (args.out/f"{name}_stage2.yaml").write_text(yaml.safe_dump(s,sort_keys=False),encoding="utf-8")
 print(f"Generated T0--T3 review configs under {args.out}")

if __name__=="__main__":main()
