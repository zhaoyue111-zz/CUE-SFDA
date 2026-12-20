#!/usr/bin/env python3
"""Queue raw and available legacy checkpoints for Validation44 tumor-GT rescoring."""
from __future__ import annotations
import json,sys
from datetime import datetime,timezone
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
OLD=ROOT/"outputs/local_dice_research_20261219"
NEW=ROOT/"outputs/local_dice_research_20261219_gt_correct/legacy_reevaluation"
CONFIG=ROOT/"configs/local_dice_research/base.yaml"
SCRIPT=ROOT/"scripts/local_dice_research/reevaluate_checkpoints.py"

def make_task(name,gpu,raw,entries):
    out=NEW/name
    cmd=[sys.executable,str(SCRIPT),"--config",str(CONFIG),"--output",str(out),"--gpu-id","0"]
    if raw:cmd.append("--raw")
    for tag,path in entries:cmd += ["--checkpoint",f"{tag}={path}"]
    return {"task_id":name,"status":"pending","dependencies":[],"gpu":gpu,"command":cmd,
            "retries":0,"output_dir":None,"success_file":str((out/"SUCCESS.json").relative_to(ROOT)),
            "env":{},"description":"Validation44 reevaluation with explicit DWI/labels tumor GT",
            "created_at":datetime.now(timezone.utc).isoformat()}

def main():
    ap=__import__("argparse").ArgumentParser();ap.add_argument("--queue",type=Path,default=ROOT/"analysis/local_dice_research_20261219_gt_correct/reevaluation_queue.json");a=ap.parse_args()
    paths=[]
    for stage in ("stage_w","B0","E1","B1_control_005","B1_005","B1_control_010","B1_010"):
        for kind in ("best","latest"):
            path=OLD/stage/"checkpoints"/f"{kind}.pt"
            if path.is_file(): paths.append((f"legacy_wrong_gt_{stage}_{kind}_rescored",path))
    if len(paths)!=14: raise FileNotFoundError(f"Expected best/latest for 7 legacy stages; found {len(paths)}")
    # Put W/B0/E1 together with the raw source; B1 arms run on the second GPU.
    first=[(name,path) for name,path in paths if any(key in name for key in ("stage_w","_B0_","_E1_"))]
    second=[(name,path) for name,path in paths if name not in {x[0] for x in first}]
    tasks=[make_task("raw_W_B0_E1",0,True,first),make_task("legacy_B1_arms",1,False,second)]
    queue=a.queue.resolve()
    if queue.exists():raise SystemExit(f"Refusing to overwrite queue {queue}")
    queue.parent.mkdir(parents=True,exist_ok=True)
    state={"schema":"correct-tumor-gt-reevaluation-queue-v1","created_at":datetime.now(timezone.utc).isoformat(),
           "protocol":"Rescore raw VoxTell and every retained legacy best/latest under Validation44 DWI/labels, label 1",
           "scheduler":{"status":"not_started","max_parallel_gpus":2,"durable_state_path":str(queue.relative_to(ROOT))},"tasks":tasks}
    tmp=queue.with_suffix(".tmp");tmp.write_text(json.dumps(state,indent=2)+"\n");tmp.replace(queue)
    print(f"Created {queue} with {len(paths)+1} checkpoint evaluations in two GPU jobs")

if __name__=="__main__":main()
