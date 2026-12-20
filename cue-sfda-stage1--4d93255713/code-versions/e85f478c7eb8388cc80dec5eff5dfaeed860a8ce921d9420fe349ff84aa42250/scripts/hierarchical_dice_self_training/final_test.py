#!/usr/bin/env python3
"""One-time frozen Test44 evaluation after all Train101 model selection is locked."""
from __future__ import annotations
import csv,hashlib,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'src'))
import torch,yaml
from cue_sfda.config import load_config
from cue_sfda.data import load_split
from cue_sfda.evaluation import evaluate
from cue_sfda.modeling import build_runtime,load_prompt_embedding
from cue_sfda.modeling.lora import load_lora_state_dict
from cue_sfda.engine.p3a_stage2 import PROMPTS
from cue_sfda.utils import configure_logging

def main():
 import argparse
 ap=argparse.ArgumentParser();ap.add_argument('--gpu-id',type=int,default=0);ap.add_argument('--queue',type=Path,default=ROOT/'analysis/hierarchical_dice_self_training/experiment_queue.json');a=ap.parse_args()
 queue=json.loads(a.queue.read_text());tasks=queue['tasks'];failed=[t['task_id'] for t in tasks if t['task_id']!='final_test44' and t.get('status') not in {'completed','early_stopped'}]
 if failed:raise RuntimeError(f'Final Test44 blocked until all locked training tasks are complete: {failed}')
 candidates=[]
 for t in tasks:
  output_dir=t.get('output_dir')
  if not output_dir:
   continue
  out=ROOT/output_dir
  report=out/'training_summary.json'
  if not report.is_file():continue
  summary=json.loads(report.read_text());ckpt=out/'checkpoints'/'best.pt'
  if ckpt.is_file():candidates.append((t,summary,ckpt))
 if not candidates:raise RuntimeError('No best checkpoints found')
 # Include the unchanged source model in the same final evaluation pass.
 initial=ROOT/'outputs/hierarchical_dice_self_training/E_ref/checkpoints/iteration_000000.pt'
 if not initial.is_file():raise RuntimeError('Missing frozen zero-shot iteration-0 checkpoint')
 zero={'task_id':'Zero_shot','output_dir':'outputs/hierarchical_dice_self_training/E_ref','status':'locked_reference'}
 candidates.insert(0,(zero,{'best_iteration':0},initial))
 train,test=load_split('/data/hilab/datasets/WCH_MRI145/DWI/images','/data/hilab/datasets/WCH_MRI145/DWI/split.json')
 if len(train)!=101 or len(test)!=44:raise RuntimeError('Expected fixed Train101/Test44')
 result_root=ROOT/'analysis/hierarchical_dice_self_training/final_test';result_root.mkdir(parents=True,exist_ok=True)
 lock={'protocol':'one-time Test44 after all configurations locked; resumable per model/prompt without repeating completed evaluations','training_tasks':[t['task_id'] for t,_,_ in candidates],'checkpoint_sha256':{t['task_id']:hashlib.sha256(c.read_bytes()).hexdigest() for t,_,c in candidates},'test_case_names':[c.name for c in test],'test_evaluated_once':True,'gt_used_for_selection':False}
 lockpath=result_root/'test_lock.json'
 if lockpath.exists() and json.loads(lockpath.read_text())!=lock:raise RuntimeError('Existing final Test lock differs; refusing repeat with another model set')
 lockpath.write_text(json.dumps(lock,indent=2)+'\n')
 all_rows=[]
 for task,summary,checkpoint in candidates:
  out=ROOT/task['output_dir'];cfgpath=out/'resolved_config.json'
  if cfgpath.is_file():config=load_config(cfgpath)
  else:
   name=task['task_id'];config=load_config(ROOT/f'configs/hierarchical_dice_self_training/{name}.yaml')
  config['experiment']['gpu_id']=a.gpu_id
  prompt_cache=ROOT/'analysis/p3a_single_augmentation_20261201/benchmark/prompt_cache_fp16'
  runtime=build_runtime(config,prompt_cache);payload=torch.load(checkpoint,map_location='cpu',weights_only=False);load_lora_state_dict(runtime.model,payload['student_lora_state']);del payload
  logger=configure_logging(result_root/task['task_id'])
  prompt_list=PROMPTS if task['task_id'].startswith(('S0_','S1_','S2_','S3_','S4_','S_ref_')) else [str(config['model'].get('prompt','liver cancer'))]
  for prompt in prompt_list:
   if prompt==str(config['model'].get('prompt','liver cancer')):embedding=runtime.embedding
   else:embedding=load_prompt_embedding(config,prompt,prompt_cache,runtime.device)
   runtime.embedding=embedding
   dest=result_root/task['task_id']/prompt.replace(' ','_')
   metrics_path=dest/'metrics_per_case.csv';pred_dir=dest/'predictions'
   complete=metrics_path.is_file() and all((pred_dir/c.name).is_file() for c in test)
   if not complete:
    evaluate(config,runtime,test,'/data/hilab/datasets/WCH_MRI145/DWI/labels',dest,logger,save_predictions=True)
   with metrics_path.open(newline='',encoding='utf-8') as f:rows=list(csv.DictReader(f))
   for r in rows:r['task_id']=task['task_id'];r['checkpoint_iteration']=summary.get('best_iteration');r['prompt']=prompt
   all_rows.extend(rows)
  del runtime
  if torch.cuda.is_available():torch.cuda.empty_cache()
 with (result_root/'per_case_test44.csv').open('w',newline='',encoding='utf-8') as f:
  if all_rows:
   w=csv.DictWriter(f,fieldnames=list(all_rows[0]));w.writeheader();w.writerows(all_rows)
 import pandas as pd
 df=pd.DataFrame(all_rows);metrics=['dice','iou','precision','recall','hd95','asd']
 summaries=[]
 for (task_id,prompt),g in df.groupby(['task_id','prompt'],sort=True):
  row={'task_id':task_id,'prompt':prompt,'cases':len(g)}
  for metric in metrics:
   vals=pd.to_numeric(g[metric],errors='coerce')
   row[f'mean_{metric}_all_cases']=vals.mean()
   if metric in {'hd95','asd'}:
    finite=vals[pd.notna(vals)&(vals<float('inf'))]
    row[f'mean_{metric}_finite_cases']=finite.mean() if len(finite) else float('nan')
    row[f'{metric}_valid_cases']=int(len(finite))
  row['empty_prediction_cases']=int(pd.to_numeric(g['empty_prediction'],errors='coerce').fillna(0).sum())
  row['empty_prediction_with_positive_gt_cases']=int(((pd.to_numeric(g['empty_prediction'],errors='coerce')>0)&(pd.to_numeric(g['ground_truth_voxels'],errors='coerce')>0)).sum())
  row['empty_prediction_surface_distance_protocol']='infinite HD95/ASD when exactly one mask is empty; report finite-case mean and count'
  summaries.append(row)
 pd.DataFrame(summaries).to_csv(result_root/'summary_test44.csv',index=False)
 print(pd.DataFrame(summaries).to_string(index=False))
if __name__=='__main__':main()
