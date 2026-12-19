#!/usr/bin/env python3
"""Create a task.md queue for the new Local Dice trainer and existing scheduler."""
from __future__ import annotations
import argparse, json, sys
from datetime import datetime, timezone
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
ASSETS=ROOT/"analysis/local_dice_research_20261219/wbest_assets"
LABS=ROOT/"outputs/local_dice_research_20261219"
RAW_PROB=ROOT/"analysis/hierarchical_uncertainty/stage1_image_level/probabilities"
RAW_PIXEL=ROOT/"analysis/local_dice_research_20261219/raw_pixel_cache"
RAW_SHARED=ROOT/"analysis/local_dice_research_20261219/stagew_raw_init"
W=LABS/"stage_w"
W_BEST=W/"checkpoints/best.pt"
TRAIN=ROOT/"scripts/local_dice_research/train.py"
CONFIG=ROOT/"configs/local_dice_research/base.yaml"

def task(name,command,deps=(),gpu=None,output=None,success=None):
    return {"task_id":name,"status":"pending","dependencies":list(deps),"gpu":gpu,
            "command":command,"retries":0,"current_iteration":0,"latest_checkpoint":None,
            "best_checkpoint":None,"latest_validation_dice":None,"best_validation_dice":None,
            "output_dir":str(output.relative_to(ROOT)) if output else None,
            "success_file":str(success.relative_to(ROOT)) if success else None,
            "env":{},"description":name,"created_at":datetime.now(timezone.utc).isoformat()}

def py(script,*args): return [sys.executable,str(script),*map(str,args)]

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--continue-lambda",type=float,choices=(.05,.10))
    ap.add_argument("--continue-e1",action="store_true")
    ap.add_argument("--queue",type=Path)
    a=ap.parse_args()
    if a.continue_lambda is not None or a.continue_e1:
        queue=(a.queue or ROOT/"analysis/local_dice_research_20261219/continue_queue.json").resolve()
        tasks=[]
        if a.continue_e1:
            tasks.append(task("E1_continue",py(TRAIN,"--config",CONFIG,"--stage","E1","--gpu-id",0,
                "--probabilities",ASSETS/"views/probabilities","--pixel-cache",ASSETS/"pixel_cache",
                "--shared-cache",ASSETS/"shared_cache","--base-checkpoint",W_BEST,
                "--output",LABS/"E1","--max-iterations",700),gpu=None,output=LABS/"E1"))
        if a.continue_lambda is not None:
            suffix=f"{int(round(a.continue_lambda*100)):03d}"
            for stage in ("B1-control","B1"):
                kwargs=["--config",CONFIG,"--stage",stage,"--gpu-id",0,"--probabilities",ASSETS/"views/probabilities",
                        "--pixel-cache",ASSETS/"pixel_cache","--shared-cache",ASSETS/"shared_cache",
                        "--base-checkpoint",W_BEST,"--output",LABS/f"{stage.replace('-', '_')}_{suffix}",
                        "--lambda",a.continue_lambda]
                if stage=="B1": kwargs += ["--evidence-bank",ASSETS/"evidence_bank.npz"]
                out=LABS/f"{stage.replace('-', '_')}_{suffix}"
                tasks.append(task(f"{stage}_{suffix}_continue",py(TRAIN,*kwargs),gpu=None,output=out))
    else:
        queue=(a.queue or ROOT/"analysis/local_dice_research_20261219/experiment_queue.json").resolve()
        assets_script=ROOT/"scripts/local_dice_research/prepare_wbest_assets.py"
        tasks=[task("Stage_W",py(TRAIN,"--config",CONFIG,"--stage","W","--gpu-id",0,
                    "--probabilities",RAW_PROB,"--pixel-cache",RAW_PIXEL,"--shared-cache",RAW_SHARED,
                    "--output",W),gpu=0,output=W),
               task("Wbest_assets",py(assets_script,"--config",CONFIG,"--checkpoint",W_BEST,
                    "--output",ASSETS,"--gpu-id",0),deps=("Stage_W",),gpu=0,
                    success=ASSETS/"SUCCESS.json")]
        for name,gpu,extra in (("B0",0,[]),("E1",1,["--stop-after",180])):
            out=LABS/name
            cmd=py(TRAIN,"--config",CONFIG,"--stage",name,"--gpu-id",0,
                   "--probabilities",ASSETS/"views/probabilities","--pixel-cache",ASSETS/"pixel_cache",
                   "--shared-cache",ASSETS/"shared_cache","--base-checkpoint",W_BEST,"--output",out,*extra)
            tasks.append(task(name,cmd,deps=("Wbest_assets",),gpu=gpu,output=out))
        for value in (.05,.10):
            suffix=f"{int(round(value*100)):03d}"
            for stage in ("B1-control","B1"):
                out=LABS/f"{stage.replace('-', '_')}_{suffix}"
                cmd=py(TRAIN,"--config",CONFIG,"--stage",stage,"--gpu-id",0,
                       "--probabilities",ASSETS/"views/probabilities","--pixel-cache",ASSETS/"pixel_cache",
                       "--shared-cache",ASSETS/"shared_cache","--base-checkpoint",W_BEST,"--output",out,
                       "--lambda",value,"--stop-after",180)
                if stage=="B1":cmd += ["--evidence-bank",str(ASSETS/"evidence_bank.npz")]
                tasks.append(task(f"{stage}_{suffix}",cmd,deps=("Wbest_assets","B0","E1"),gpu=None,output=out))
    if queue.exists(): raise SystemExit(f"Refusing to replace existing queue: {queue}")
    queue.parent.mkdir(parents=True,exist_ok=True)
    state={"schema":"local-dice-research-task-md-v1","created_at":datetime.now(timezone.utc).isoformat(),
           "scheduler":{"status":"not_started","max_parallel_gpus":2,"durable_state_path":str(queue.relative_to(ROOT))},
           "protocol":"task.md Stage W -> fixed W-best caches -> B0/E1 -> B1-control/B1 180-step screens",
           "tasks":tasks}
    tmp=queue.with_suffix(".tmp");tmp.write_text(json.dumps(state,indent=2)+"\n");tmp.replace(queue)
    print(f"Created {len(tasks)} task queue: {queue}")

if __name__=="__main__":main()
