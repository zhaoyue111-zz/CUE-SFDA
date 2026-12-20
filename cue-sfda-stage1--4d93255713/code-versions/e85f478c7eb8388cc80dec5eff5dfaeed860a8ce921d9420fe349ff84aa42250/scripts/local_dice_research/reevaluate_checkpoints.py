#!/usr/bin/env python3
"""Rescore raw and legacy Local Dice checkpoints under the tumor-label GT."""
from __future__ import annotations
import argparse, hashlib, json, sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"src"))
import torch, yaml
from cue_sfda.data import load_split
from cue_sfda.evaluation import evaluate
from cue_sfda.modeling import build_runtime
from cue_sfda.modeling.lora import load_lora_state_dict, lora_disabled
from cue_sfda.utils import configure_logging, seed_everything

def sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda:f.read(1024*1024),b""): h.update(block)
    return h.hexdigest()

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--config",type=Path,default=ROOT/"configs/local_dice_research/base.yaml")
    ap.add_argument("--output",type=Path,required=True)
    ap.add_argument("--gpu-id",type=int,default=0)
    ap.add_argument("--raw",action="store_true")
    ap.add_argument("--checkpoint",action="append",default=[],help="name=/path/to/checkpoint.pt; repeatable")
    a=ap.parse_args(); cfg=yaml.safe_load(a.config.read_text()); cfg["experiment"]["gpu_id"]=a.gpu_id
    if "gt_path" not in cfg.get("evaluation",{}): raise KeyError("evaluation.gt_path must be explicit")
    gt=Path(cfg["evaluation"]["gt_path"]).expanduser().resolve()
    if not gt.is_dir(): raise FileNotFoundError(gt)
    if not a.raw and not a.checkpoint: raise ValueError("Specify --raw and/or --checkpoint")
    torch.cuda.set_device(a.gpu_id); seed_everything(int(cfg["experiment"]["seed"]))
    train,val=load_split(cfg["data"]["image_dir"],cfg["data"]["split_json"])
    if len(val)!=44: raise ValueError(f"Expected Validation44, got {len(val)}")
    output=a.output.resolve(); output.mkdir(parents=True,exist_ok=True)
    runtime=build_runtime(cfg,output/"prompt_cache")
    logger=configure_logging(output)
    rows=[]
    if a.raw:
        name="raw_voxtell"
        with lora_disabled(runtime.model):
            result=evaluate(cfg,runtime,val,gt,output/name,logger,save_predictions=False)
        rows.append({"name":name,"source":"raw VoxTell checkpoint_final.pth","checkpoint_sha256":sha(Path(cfg["model"]["model_dir"])/"checkpoint_final.pth"),**result})
    for spec in a.checkpoint:
        if "=" not in spec: raise ValueError(f"Expected name=path, got {spec}")
        name,path_text=spec.split("=",1); path=Path(path_text).resolve()
        payload=torch.load(path,map_location="cpu",weights_only=False)
        if "student_lora_state" not in payload: raise KeyError(f"No student_lora_state in {path}")
        load_lora_state_dict(runtime.model,payload["student_lora_state"])
        result=evaluate(cfg,runtime,val,gt,output/name,logger,save_predictions=False)
        rows.append({"name":name,"source_checkpoint":str(path),"source_checkpoint_sha256":sha(path),
                     "saved_iteration":int(payload["iteration"]),"legacy_selection_gt":"/data/hilab/datasets/WCH_MRI145/DWI/liver",**result})
    index={"schema":"correct-tumor-gt-reevaluation-v1","evaluation_gt":str(gt),"label_value":int(cfg["evaluation"]["label_value"]),
           "split":"Validation44","legacy_best_semantics":"checkpoint selected under wrong organ-mask GT; rescored here, not a correct-GT-selected best",
           "evaluations":rows}
    (output/"reevaluation_index.json").write_text(json.dumps(index,indent=2,sort_keys=True)+"\n")
    (output/"SUCCESS.json").write_text(json.dumps({"count":len(rows),"gt":str(gt)},indent=2)+"\n")
    print(json.dumps(index,indent=2))

if __name__=="__main__":main()
