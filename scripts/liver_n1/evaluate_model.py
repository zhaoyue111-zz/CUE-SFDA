#!/usr/bin/env python3
from __future__ import annotations
import argparse,csv,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'src'))
import torch
from cue_sfda.config import load_config
from cue_sfda.data import load_split
from cue_sfda.evaluation import evaluate
from cue_sfda.modeling import build_runtime
from cue_sfda.modeling.lora import load_lora_state_dict
from cue_sfda.utils import configure_logging,seed_everything
from cue_sfda.engine.ema_self_training import _read_evaluation,_evaluation_rows,_write_csv
def main():
 p=argparse.ArgumentParser();p.add_argument('--config',type=Path,required=True);p.add_argument('--checkpoint',type=Path);p.add_argument('--output-dir',type=Path,required=True);p.add_argument('--gpu-id',type=int,default=0);a=p.parse_args();c=load_config(a.config);c['experiment']['gpu_id']=a.gpu_id;c['model']['text_encoder_dtype']='float16';out=a.output_dir.resolve() if a.output_dir.is_absolute() else (ROOT/a.output_dir).resolve();out.mkdir(parents=True,exist_ok=True);torch.cuda.set_device(a.gpu_id);seed_everything(int(c['experiment']['seed']));logger=configure_logging(out);tr,te=load_split(c['data']['image_dir'],c['data']['split_json']);runtime=build_runtime(c,out/'prompt_cache')
 if a.checkpoint:
  payload=torch.load(a.checkpoint,map_location='cpu',weights_only=False);load_lora_state_dict(runtime.model,payload['student_lora_state'])
 route_path=ROOT/'analysis/liver_n1/source_views/high_low_partition.csv';route={r['case_id']:r['assigned_branch'] for r in csv.DictReader(route_path.open())} if route_path.exists() else {}
 groups={x.name:{'train','all'}|({route[x.name]} if x.name in route else set()) for x in tr};groups.update({x.name:{'test','all'} for x in te});all_cases=tr+te
 d=out/'evaluations/all';evaluate(c,runtime,all_cases,c['liver_n1']['gt_path'],d,logger,save_predictions=False);values=_read_evaluation(d/'metrics_per_case.csv');summary,cases=_evaluation_rows(0,'student',values,groups)
 _write_csv(out/'metrics_summary.csv',summary);_write_csv(out/'metrics_per_case.csv',cases)
if __name__=='__main__':main()
