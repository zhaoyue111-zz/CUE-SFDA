#!/usr/bin/env python3
"""Create the new-directory Stage W -> W-best assets -> B0 queue."""
from __future__ import annotations
import argparse,json,sys
from datetime import datetime,timezone
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/"analysis/local_dice_research_20261219_gt_correct"
OUT=ROOT/"outputs/local_dice_research_20261219_gt_correct"
CONFIG=ROOT/"configs/local_dice_research/base.yaml"
RAW=ROOT/"analysis/hierarchical_uncertainty/stage1_image_level/probabilities"
RAW_ASSETS=BASE/"raw_assets"
W=OUT/"stage_w"
WBEST=W/"checkpoints/best.pt"
WBEST_ASSETS=BASE/"wbest_assets"
TRAIN=ROOT/"scripts/local_dice_research/train.py"

def py(script,*args):return [sys.executable,str(script),*map(str,args)]
def task(name,command,deps,gpu,output=None,success=None):
    return {"task_id":name,"status":"pending","dependencies":list(deps),"gpu":gpu,
        "command":command,"retries":0,"current_iteration":0,"latest_checkpoint":None,
        "best_checkpoint":None,"latest_validation_dice":None,"best_validation_dice":None,
        "output_dir":str(output.relative_to(ROOT)) if output else None,
        "success_file":str(success.relative_to(ROOT)) if success else None,"env":{},
        "description":name,"created_at":datetime.now(timezone.utc).isoformat()}

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--queue",type=Path,default=BASE/"w_b0_queue.json");a=ap.parse_args()
    q=a.queue.resolve();
    tasks=[
      task("raw_local_dice_assets",py(ROOT/"scripts/local_dice_research/prepare_raw_assets.py",
          "--config",CONFIG,"--probabilities",RAW,"--output",RAW_ASSETS,"--gpu-id",0),(),0,success=RAW_ASSETS/"SUCCESS.json"),
      task("stage_w_correct_gt",py(TRAIN,"--config",CONFIG,"--stage","W","--gpu-id",0,
          "--probabilities",RAW,"--pixel-cache",RAW_ASSETS/"pixel_cache","--shared-cache",RAW_ASSETS/"shared_cache",
          "--output",W,"--max-iterations",1000),("raw_local_dice_assets",),0,output=W),
      task("wbest_train101_assets",py(ROOT/"scripts/local_dice_research/prepare_wbest_assets.py",
          "--config",CONFIG,"--checkpoint",WBEST,"--output",WBEST_ASSETS,"--gpu-id",0,"--skip-evidence-bank"),
          ("stage_w_correct_gt",),0,success=WBEST_ASSETS/"SUCCESS.json"),
      task("b0_correct_gt",py(TRAIN,"--config",CONFIG,"--stage","B0","--gpu-id",0,
          "--probabilities",WBEST_ASSETS/"views/probabilities","--pixel-cache",WBEST_ASSETS/"pixel_cache",
          "--shared-cache",WBEST_ASSETS/"shared_cache","--base-checkpoint",WBEST,"--output",OUT/"B0",
          "--max-iterations",700),("wbest_train101_assets",),1,output=OUT/"B0"),
    ]
    if q.exists():raise SystemExit(f"Refusing to replace existing queue: {q}")
    q.parent.mkdir(parents=True,exist_ok=True)
    state={"schema":"local-dice-correct-tumor-gt-w-b0-v1","created_at":datetime.now(timezone.utc).isoformat(),
      "scheduler":{"status":"not_started","max_parallel_gpus":1,"durable_state_path":str(q.relative_to(ROOT))},
      "protocol":"DWI/labels label 1; Stage W <=1000 iterations, Validation44 Dice patience 5; fixed W-best caches; B0 <=700 iterations; no E1/B1/B2",
      "tasks":tasks}
    tmp=q.with_suffix(".tmp");tmp.write_text(json.dumps(state,indent=2)+"\n");tmp.replace(q)
    print(f"Created {len(tasks)} dependent W/B0 tasks: {q}")

if __name__=="__main__":main()
