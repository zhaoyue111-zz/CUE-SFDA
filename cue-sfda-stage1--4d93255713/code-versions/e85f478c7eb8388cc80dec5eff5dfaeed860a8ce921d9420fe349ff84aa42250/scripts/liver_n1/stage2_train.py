#!/usr/bin/env python3
from __future__ import annotations
import argparse,csv,hashlib,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'src'))
import numpy as np,torch
from cue_sfda.config import load_config,validate_config
from cue_sfda.data import load_split
from cue_sfda.engine.ema_self_training import _write_csv,_read_evaluation,_evaluation_rows
from cue_sfda.engine.otsu_ema_self_training import _restore_checkpoint
from cue_sfda.engine.p3a_stage2 import P3aStage2Experiment
from cue_sfda.engine.p3a_refreshed_supervision import sha256_file,validate_refreshed_cache_binding
from cue_sfda.evaluation import evaluate
from cue_sfda.modeling import build_runtime
from cue_sfda.utils import configure_logging,save_json,seed_everything

def main():
 p=argparse.ArgumentParser();p.add_argument('--config',type=Path,required=True);p.add_argument('--gpu-id',type=int,required=True);p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--output-dir',type=Path,required=True);p.add_argument('--max-new-iterations',type=int,default=1000);a=p.parse_args()
 c=load_config(a.config);c['experiment']['gpu_id']=a.gpu_id;c['experiment']['output_dir']=str((ROOT/a.output_dir).resolve() if not a.output_dir.is_absolute() else a.output_dir.resolve());c['p3a_stage2']['base_checkpoint']=str(a.checkpoint.expanduser().resolve());c['allow_ema_interval_search']=True
 if abs(float(c['model']['lora_alpha'])/int(c['model']['lora_rank'])-2.0)>1e-9:raise ValueError('Stage2 must use the selected Stage1 LoRA alpha/rank scaling')
 for key in ('refreshed_candidate_dir','fixed_partition_csv','gt_path','supervision_cache_dir'):
  v=Path(c['p3a_stage2'][key]);c['p3a_stage2'][key]=str((ROOT/v).resolve() if not v.is_absolute() else v.resolve())
 validate_config(c);out=Path(c['experiment']['output_dir']);out.mkdir(parents=True,exist_ok=True)
 train,test=load_split(c['data']['image_dir'],c['data']['split_json'])
 if (len(train),len(test))!=(101,44):raise ValueError(f'Expected Train101/Test44, got {len(train)}/{len(test)}')
 base=Path(c['p3a_stage2']['base_checkpoint']);payload=torch.load(base,map_location='cpu',weights_only=False);start=int(payload.get('iteration',-1))
 if not isinstance(payload.get('student_lora_state'),dict) or not payload['student_lora_state']:raise ValueError('Stage1 best checkpoint has no student LoRA state')
 candidate_dir=Path(c['p3a_stage2']['refreshed_candidate_dir']);views_dir=Path(c['p3a_stage2']['refreshed_view_cache_dir'])
 cm=json.loads((candidate_dir/'manifest.json').read_text());vm=json.loads((views_dir/'manifest.json').read_text())
 validate_refreshed_cache_binding(sha256_file(base),cm,vm,[x.name for x in train])
 selection_path=candidate_dir/'candidate_selection.csv'
 cached_names={r['case_id'] for r in csv.DictReader(selection_path.open(newline='',encoding='utf-8'))}
 if cached_names!={x.name for x in train}:raise ValueError('Candidate cache case list differs from Train101')
 missing=[x.name for x in train if not (candidate_dir/((x.name[:-7] if x.name.lower().endswith('.nii.gz') else Path(x.name).stem)+'.npz')).is_file()]
 if missing:raise FileNotFoundError(f'Candidate cache is missing Train101 cases: {missing[:5]}')
 if cm.get('views_contract',{}).get('prompt_order')!=list(c['liver_n1']['prompts']):raise ValueError('Candidate cache prompt order differs from Liver contract')
 route={r['case_id']:r['assigned_branch'] for r in csv.DictReader(Path(c['p3a_stage2']['fixed_partition_csv']).open())}
 if len(route)!=101 or set(route)!={x.name for x in train}:raise ValueError('High/Low evaluation partition does not match Train101')
 protected=c.get('liver_n1_protected',{});protected_enabled=bool(protected.get('enabled',False))
 training_cases=train;validation_names=[];selection_group='test'
 partition_sha256=''
 if protected_enabled:
  from cue_sfda.engine.liver_n1_protected import split_train_validation
  partition=Path(protected.get('partition_csv',c['p3a_stage2']['fixed_partition_csv']))
  if not partition.is_absolute():partition=(ROOT/partition).resolve()
  protected['partition_csv']=str(partition)
  partition_sha256=hashlib.sha256(partition.read_bytes()).hexdigest();protected['partition_sha256']=partition_sha256
  if protected.get('map_dir'):
   mp=Path(protected['map_dir']);protected['map_dir']=str((ROOT/mp).resolve() if not mp.is_absolute() else mp.resolve())
  training_cases,validation_cases,validation_names=split_train_validation(
   train,partition,seed=int(c['experiment']['seed']),
   validation_high=int(protected.get('validation_high',12)),validation_low=int(protected.get('validation_low',8)))
  selection_group='validation'
 config_payload={k:v for k,v in c.items() if not k.startswith('_')};config_payload['experiment']=dict(config_payload['experiment']);config_payload['experiment']['gpu_id']=None;contract={'task':'liver-n1-search','stage':'protected_stage2' if protected_enabled else 'stage2','method':'N1','base_checkpoint':str(base),'base_checkpoint_sha256':sha256_file(base),'start_iteration':start,'max_new_iterations':a.max_new_iterations,'candidate_fingerprint':cm['fingerprint'],'views_contract':cm['views_contract'],'validation_partition_sha256':partition_sha256,'validation_case_ids':validation_names,'model_selection_set':selection_group,'config':config_payload,'gt_role':'offline_evaluation_and_internal_validation_checkpoint_selection' if protected_enabled else 'evaluation_and_checkpoint_selection_only'}
 cp=out/'experiment_contract.json'
 if cp.exists() and json.loads(cp.read_text())!=contract:raise ValueError('Existing Stage2 experiment contract differs; refusing resume')
 if not cp.exists() and any((out/'checkpoints').glob('iteration_*.pt')):raise ValueError('Checkpoint exists without experiment contract')
 if not any((out/'checkpoints').glob('iteration_*.pt')) and any((out/x).exists() for x in ('training_curve.csv','metrics_summary.csv','metrics_per_case.csv')):raise ValueError('Stage2 curves exist without a resumable checkpoint')
 cp.write_text(json.dumps(contract,indent=2,sort_keys=True,default=str)+'\n')
 (out/'resolved_config.json').write_text(json.dumps({k:v for k,v in c.items() if not k.startswith('_')},indent=2,sort_keys=True,default=str)+'\n')
 torch.cuda.set_device(a.gpu_id);seed_everything(int(c['experiment']['seed']));logger=configure_logging(out);runtime=build_runtime(c,out/'prompt_cache')
 experiment=P3aStage2Experiment(c,runtime,training_cases,logger,'N1',out,c['p3a_stage2']['refreshed_candidate_dir'])
 def set_search_lr():
  lr=float(c['train']['learning_rate'])
  for group in experiment.optimizer.param_groups:group['lr']=lr
  if any(float(group['lr'])!=lr for group in experiment.optimizer.param_groups):raise RuntimeError('Stage2 learning rate override did not take effect')
 set_search_lr()
 checkpoint_dir=out/'checkpoints';checkpoint_dir.mkdir(exist_ok=True)
 checkpoints=sorted(checkpoint_dir.glob('iteration_*.pt'))
 if checkpoints:
  last=checkpoints[-1]; saved=torch.load(last,map_location='cpu',weights_only=False)
  extra=saved.get('extra',{})
  if extra.get('base_checkpoint_sha256')!=sha256_file(base) or extra.get('candidate_cache_fingerprint')!=cm['fingerprint']:raise ValueError('Resume checkpoint base/cache fingerprint mismatch')
  current=_restore_checkpoint(experiment,last)
  set_search_lr() # Optimizer restore carries Stage1 LR; the searched Stage2 LR must win.
  if current!=int(last.stem.split('_')[-1]):raise ValueError('Resume checkpoint filename/iteration mismatch')
  rows=lambda fn:list(csv.DictReader((out/fn).open(newline='',encoding='utf-8'))) if (out/fn).is_file() else []
  train_rows=rows('training_curve.csv');summary_rows=rows('metrics_summary.csv');case_rows=rows('metrics_per_case.csv')
  train_rows=[r for r in train_rows if int(r['iteration'])<=current];summary_rows=[r for r in summary_rows if int(r['iteration'])<=current];case_rows=[r for r in case_rows if int(r['iteration'])<=current]
  expected={start}|set(range(start+30,current+1,30))|{current}
  observed_train=[int(r['iteration']) for r in train_rows]
  if observed_train!=list(range(start+1,current+1)):raise ValueError('Stage2 checkpoint and per-iteration training curve disagree')
  observed={int(r['iteration']) for r in summary_rows}
  if observed-expected:raise ValueError('Unexpected Stage2 evaluation node in resume CSV')
  for node in sorted(expected-{current}):
   node_cases=[r for r in case_rows if int(r['iteration'])==node];node_groups={r.get('group') for r in summary_rows if int(r['iteration'])==node}
   required={'train','test','all'}|({selection_group} if protected_enabled else set())
   if node not in observed or len(node_cases)!=145 or len({r.get('case_id') for r in node_cases})!=145 or not required.issubset(node_groups):raise ValueError(f'Earlier Stage2 evaluation node {node} is missing or incomplete')
  required={'train','test','all'}|({selection_group} if protected_enabled else set())
  eval_complete=(current in observed and len([r for r in case_rows if int(r['iteration'])==current])==145 and required.issubset({r.get('group') for r in summary_rows if int(r['iteration'])==current}))
 else:
  current=_restore_checkpoint(experiment,base);set_search_lr();train_rows=[];summary_rows=[];case_rows=[];eval_complete=False
  experiment.save_stage2_checkpoint(checkpoint_dir/f'iteration_{current:06d}.pt',current,{'stage2_method':'N1','base_checkpoint_sha256':sha256_file(base),'candidate_cache_fingerprint':cm['fingerprint']})
 all_cases=train+test;groups={x.name:{route[x.name],'train','all'} for x in train};groups.update({x.name:{'test','all'} for x in test})
 for case in train:
  if case.name in validation_names:groups[case.name].add('validation')
 def eval_node(node):
  nonlocal summary_rows,case_rows
  ed=out/'evaluations'/f'iteration_{node:06d}'/'student';evaluate(c,runtime,all_cases,c['p3a_stage2']['gt_path'],ed,logger,save_predictions=False)
  values=_read_evaluation(ed/'metrics_per_case.csv');new_s,new_c=_evaluation_rows(node,'student',values,groups)
  summary_rows=[r for r in summary_rows if int(r['iteration'])!=node]+new_s;case_rows=[r for r in case_rows if int(r['iteration'])!=node]+new_c
  _write_csv(out/'metrics_summary.csv',summary_rows);_write_csv(out/'metrics_per_case.csv',case_rows)
 if not eval_complete:eval_node(current)
 def score(node):return float(next(r['mean_dice'] for r in summary_rows if int(r['iteration'])==node and r.get('group')==selection_group and r.get('model')=='student'))
 prior=[(int(r['iteration']),float(r['mean_dice'])) for r in summary_rows if r.get('group')==selection_group and r.get('model')=='student']
 best_node,best_dice=max(prior,key=lambda x:x[1]);best_ckpt=checkpoint_dir/'best.pt'
 if best_ckpt.exists():
  best_payload=torch.load(best_ckpt,map_location='cpu',weights_only=False)
  if int(best_payload.get('iteration',-1))!=best_node:raise ValueError('Stage2 best checkpoint iteration differs from selected validation curve')
  best_extra=best_payload.get('extra',{})
  if best_extra.get('base_checkpoint_sha256')!=sha256_file(base) or best_extra.get('candidate_cache_fingerprint')!=cm['fingerprint']:raise ValueError('Stage2 best checkpoint contract mismatch')
 elif best_node==current:
  experiment.save_stage2_checkpoint(best_ckpt,best_node,{'stage2_method':'N1',f'best_{selection_group}_dice':best_dice,'base_checkpoint_sha256':sha256_file(base),'candidate_cache_fingerprint':cm['fingerprint']})
 else:
  prior_best=checkpoint_dir/f'iteration_{best_node:06d}.pt'
  if not prior_best.is_file():raise FileNotFoundError(f'Missing checkpoint for prior best evaluation node {best_node}')
  import shutil;shutil.copy2(prior_best,best_ckpt)
 patience=int(c['train'].get('early_stopping_patience',5));stale=0
 ordered=sorted(set(x[0] for x in prior));
 for node in ordered:
  if node==best_node:stale=0
  elif node>best_node:stale+=1
 stop='max_iterations';experiment.model.train()
 if patience and stale>=patience:stop=f'{selection_group}_dice_patience';steps=range(0)
 else:steps=range(current-start+1,a.max_new_iterations+1)
 for step in steps:
  ix=int(torch.randint(len(training_cases),(1,),generator=experiment.generator).item());jx=int(torch.randint(len(training_cases),(1,),generator=experiment.generator).item())
  metrics=experiment.train_iteration(training_cases[ix],training_cases[jx]);global_it=start+step;train_rows.append({'iteration':global_it,**metrics})
  if step%30==0 or step==a.max_new_iterations:
   _write_csv(out/'training_curve.csv',train_rows);experiment.save_stage2_checkpoint(checkpoint_dir/f'iteration_{global_it:06d}.pt',global_it,{'stage2_method':'N1','base_checkpoint_sha256':sha256_file(base),'candidate_cache_fingerprint':cm['fingerprint']});eval_node(global_it)
   value=score(global_it)
   if value>best_dice:
    best_dice,best_node,stale=value,global_it,0;experiment.save_stage2_checkpoint(best_ckpt,global_it,{'stage2_method':'N1',f'best_{selection_group}_dice':value,'base_checkpoint_sha256':sha256_file(base),'candidate_cache_fingerprint':cm['fingerprint']})
   else:stale+=1
   if patience and stale>=patience:stop=f'{selection_group}_dice_patience';break
  if global_it%int(c['train']['log_every'])==0:logger.info('Stage2 N1 iteration=%d loss=%.6f low=%.6f candidates=%d',global_it,metrics['loss'],metrics['loss_low'],metrics['low_patch_voxels'])
 final_it=int(train_rows[-1]['iteration']) if train_rows else current
 experiment.save_stage2_checkpoint(checkpoint_dir/'last.pt',final_it,{'stage2_method':'N1','base_checkpoint_sha256':sha256_file(base),'candidate_cache_fingerprint':cm['fingerprint']})
 save_json({'method':'N1','start_iteration':start,'final_iteration':final_it,'best_iteration':best_node,f'best_{selection_group}_dice':best_dice,'model_selection_set':'Train101 internal validation' if protected_enabled else 'Test44','validation_case_ids':validation_names,'early_stop_reason':stop,'best_checkpoint':str(best_ckpt),'last_checkpoint':str(checkpoint_dir/'last.pt'),'successful_optimizer_steps':experiment.successful_steps,'ema_updates':experiment.teacher.update_count,'amp_overflow_skips':experiment.amp_overflows,'low_loss_weight':c['p3a_stage2'].get('low_loss_weight',1.0),'fn_loss_weight':c['p3a_stage2'].get('fn_loss_weight',1.0),'fp_loss_weight':c['p3a_stage2'].get('fp_loss_weight',1.0),'gt_used_for_training_decisions':False},out/'training_summary.json')
 logger.info('Liver Stage2 N1 complete; best iteration=%d Dice=%.6f',best_node,best_dice)
if __name__=='__main__':main()
