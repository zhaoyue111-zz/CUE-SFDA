#!/usr/bin/env python3
"""Bounded P3a + N1 Liver search orchestration. Dry-run is the default audit path."""
from __future__ import annotations
import argparse,csv,hashlib,json,os,subprocess,sys,time
from concurrent.futures import ThreadPoolExecutor,as_completed
from copy import deepcopy
from pathlib import Path
import yaml
ROOT=Path(__file__).resolve().parents[2];BASE=ROOT/'configs/liver_n1/base.yaml';GT=Path('/data/hilab/datasets/WCH_MRI145/DWI/liver')
PROMPTS=['liver','whole liver','hepatic organ','liver organ']
def atomic_json(path,payload):
 path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(payload,indent=2,sort_keys=True,default=str)+'\n');tmp.replace(path)
def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()
def stage1a_specs():
 return [
  ('ref_lr1e5',{}),('lr5e6',{'lr':5e-6}),('lr1e6',{'lr':1e-6}),
  ('unbalanced_bce',{'balanced':False}),('text_projection_only',{'targets':['text_projection']}),
  ('mask_projection_only',{'targets':['final_mask_projection']}),('bce05',{'bce':.5}),('bce2',{'bce':2.}),
  ('dice05',{'dice':.5}),('dice2',{'dice':2.}),('lr5e6_unbalanced',{'lr':5e-6,'balanced':False}),
  ('bce05_dice05',{'bce':.5,'dice':.5}),('lr5e6_bce2_dice05',{'lr':5e-6,'bce':2.,'dice':.5}),
 ]
def apply_spec(c,spec):
 c=deepcopy(c);m=c['model'];t=c['train'];e=c['ema_self_training'];d=spec.get('rank',8);m['lora_rank']=d;m['lora_alpha']=float(d*2) # preserve alpha/rank=2, the reference scaling
 m['lora_linear_targets']=spec.get('targets',['text_projection','final_mask_projection']);t['learning_rate']=spec.get('lr',1e-5);t['balance_high_bce']=spec.get('balanced',True);t['high_bce_weight']=spec.get('bce',1.);t['high_dice_weight']=spec.get('dice',1.);e['ema_decay']=spec.get('ema',.99);e['ema_update_every_successful_steps']=spec.get('interval',100)
 c['allow_ema_interval_search']=True
 c['liver_n1_search']['config_parameters']={'lora_alpha_over_rank':2.0,'lora_alpha_rule':'alpha=2*rank','spec':spec}
 return c
def stage1b_specs(parents):
 specs=[]
 for pi,parent in enumerate(parents[:2]):
  base=deepcopy(parent['spec']);tag=parent['name']
  for suffix,updates in [('ema999',{'ema':.999}),('ema50',{'ema':.99,'interval':50}),('ema200',{'ema':.99,'interval':200})]:
   specs.append((f'{tag}_{suffix}',{**base,**updates}))
  rank=4 if int(base.get('rank',8))==8 else 8
  specs.append((f'{tag}_rank{rank}',{**base,'rank':rank}))
 return specs
def normalized_stage1_spec(spec):
 return json.dumps({'lr':spec.get('lr',1e-5),'balanced':spec.get('balanced',True),'bce':spec.get('bce',1.0),'dice':spec.get('dice',1.0),'targets':spec.get('targets',['text_projection','final_mask_projection']),'ema':spec.get('ema',.99),'interval':spec.get('interval',100),'rank':spec.get('rank',8)},sort_keys=True)
def stage2_specs():
 return [
  ('reference',{'lr':1e-5,'low':1.,'fn':1.,'fp':1.}),('lr5e6',{'lr':5e-6,'low':1.,'fn':1.,'fp':1.}),('lr1e6',{'lr':1e-6,'low':1.,'fn':1.,'fp':1.}),
  ('low01',{'lr':1e-5,'low':.1,'fn':1.,'fp':1.}),('low025',{'lr':1e-5,'low':.25,'fn':1.,'fp':1.}),('low05',{'lr':1e-5,'low':.5,'fn':1.,'fp':1.}),
  ('fn025',{'lr':1e-5,'low':.5,'fn':.25,'fp':1.}),('fn05',{'lr':1e-5,'low':.5,'fn':.5,'fp':1.}),
  ('fp05',{'lr':1e-5,'low':.5,'fn':1.,'fp':.5}),('fp2',{'lr':1e-5,'low':.5,'fn':1.,'fp':2.}),
  ('ema999',{'lr':1e-5,'low':.5,'fn':1.,'fp':1.,'ema':.999}),
  ('lr5e6_low025',{'lr':5e-6,'low':.25,'fn':1.,'fp':1.}),('lr1e6_low05',{'lr':1e-6,'low':.5,'fn':1.,'fp':1.}),('low025_fn05_fp2',{'lr':1e-5,'low':.25,'fn':.5,'fp':2.}),
 ]
def write_cfg(c,path):
 path.parent.mkdir(parents=True,exist_ok=True);path.write_text(yaml.safe_dump(c,sort_keys=False,allow_unicode=True))
def make_stage1_configs():
 base=yaml.safe_load(BASE.read_text());res=[];seen=set()
 def save(name,spec,phase):
  c=apply_spec(base,spec);c['liver_n1_search']['phase']=phase;c['experiment']['output_dir']=str((ROOT/'outputs/liver_n1/stage1_search'/phase/name).resolve());fp=json.dumps({k:v for k,v in spec.items()},sort_keys=True)
  if fp in seen:return
  seen.add(fp);path=ROOT/'configs/liver_n1/generated'/f'{phase}_{name}.yaml';write_cfg(c,path);res.append({'name':name,'phase':phase,'spec':spec,'config':path,'output':Path(c['experiment']['output_dir'])})
 for name,spec in stage1a_specs():save(name,spec,'stage1a')
 return res
def stage1_command(item,gpu):return [sys.executable,str(ROOT/'scripts/liver_n1/stage1_train.py'),'--config',str(item['config']),'--gpu-id',str(gpu),'--output-dir',str(item['output']),'--gt-path',str(GT)]
def run_pool(items,gpus,resume,dry):
 if dry:
  for ix,item in enumerate(items):print(f"PLAN {item['phase']} {item['name']} gpu_slot={gpus[ix%len(gpus)]} output={item['output']} command={' '.join(stage1_command(item,gpus[ix%len(gpus)]))}")
  return
 todo=[]
 for item in items:
  out=item['output'];summary=out/'training_summary.json'
  if resume and summary.is_file() and (out/'checkpoints/best.pt').is_file():continue
  todo.append(item)
 def worker(ix,item):
  gpu=gpus[ix%len(gpus)];logdir=ROOT/'outputs/liver_n1/logs';logdir.mkdir(parents=True,exist_ok=True);log=logdir/f"{item['phase']}_{item['name']}.log";status=log.with_suffix('.status.json');cmd=stage1_command(item,gpu)
  atomic_json(status,{'state':'running','command':cmd,'gpu_id':gpu,'started_at':time.time()})
  with log.open('a',encoding='utf-8') as f:
   proc=subprocess.run(cmd,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT)
  payload={'state':'complete' if proc.returncode==0 else 'failed','returncode':proc.returncode,'command':cmd,'gpu_id':gpu,'finished_at':time.time(),'log':str(log)};atomic_json(status,payload)
  if proc.returncode:raise RuntimeError(f"{item['name']} failed rc={proc.returncode}; see {log}")
 with ThreadPoolExecutor(max_workers=len(gpus)) as pool:
  futures=[pool.submit(worker,i,item) for i,item in enumerate(todo)]
  for f in as_completed(futures):f.result()
def result_for(item):
 p=item['output']/'training_summary.json'
 if not p.is_file():return None
 d=json.loads(p.read_text());iteration=int(d.get('best_iteration') or 0);testrow=next((r for r in csv.DictReader((item['output']/'metrics_summary.csv').open()) if int(r['iteration'])==iteration and r.get('model')=='student' and r.get('group')=='test'),{})
 return {'name':item['name'],'phase':item['phase'],'spec':item['spec'],'output':str(item['output']),'best_iteration':iteration,'test_dice':float(d.get('best_test_dice') if d.get('best_test_dice') is not None else float('nan')),'test_hd95':float(testrow.get('mean_hd95','nan')),'test_asd':float(testrow.get('mean_asd','nan')),'test_predicted_volume_mm3':float(testrow.get('mean_predicted_volume_mm3','nan')),'early_stop_reason':d.get('early_stop_reason',''),'checkpoint':str(item['output']/'checkpoints/best.pt')}
def select_best(items,stage):
 rows=[r for x in items if (r:=result_for(x)) is not None]
 baseline_path=ROOT/'outputs/liver_n1/zero_shot/metrics_summary.csv';baseline_volume=float('nan')
 if baseline_path.is_file():
  b=next((r for r in csv.DictReader(baseline_path.open()) if r.get('group')=='test'),None)
  if b:baseline_volume=float(b.get('mean_predicted_volume_mm3','nan'))
 for r in rows:r['predicted_volume_change_mm3']=abs(r['test_predicted_volume_mm3']-baseline_volume) if r['test_predicted_volume_mm3']==r['test_predicted_volume_mm3'] and baseline_volume==baseline_volume else float('nan')
 rows.sort(key=lambda x:(-x['test_dice'],x['test_hd95'] if x['test_hd95']==x['test_hd95'] else float('inf'),x['test_asd'] if x['test_asd']==x['test_asd'] else float('inf'),x['predicted_volume_change_mm3'] if x['predicted_volume_change_mm3']==x['predicted_volume_change_mm3'] else float('inf'),0 if x['early_stop_reason']=='max_iterations' else 1,-x['best_iteration']))
 if not rows:raise RuntimeError(f'No completed {stage} runs')
 return rows

def verify_environment():
 split=Path('/data/hilab/datasets/WCH_MRI145/DWI/split.json');images=Path('/data/hilab/datasets/WCH_MRI145/DWI/images');base=Path('/home/ubuntu/zy/pythoncode/sfda/VoxTell_from_disk/model/checkpoint_final.pth')
 for x in (split,images,GT,base):
  if not x.exists():raise FileNotFoundError(x)
 data=json.loads(split.read_text());tr=data['train_cases'];te=data['test_cases']
 if len(tr)!=101 or len(te)!=44:raise ValueError(f'Expected split 101/44, got {len(tr)}/{len(te)}')
 missing=[Path(x).name for x in tr+te if not (images/Path(x).name).is_file() or not (GT/Path(x).name).is_file()]
 if missing:raise FileNotFoundError(f'Missing image/Liver GT for cases: {missing[:5]}')
 gpu_status='nvidia-smi unavailable'
 try:
  gpu_status=subprocess.run(['nvidia-smi','--query-gpu=index,memory.used,memory.total','--format=csv,noheader,nounits'],check=True,capture_output=True,text=True).stdout.strip()
 except (FileNotFoundError,subprocess.CalledProcessError):pass
 return {'train':len(tr),'test':len(te),'gt_path':str(GT),'raw_checkpoint_sha256':sha(base),'gpu_memory_used_total_mib':gpu_status}
def run_checked(cmd,log=None):
 print('RUN',' '.join(map(str,cmd)),flush=True)
 if log:
  Path(log).parent.mkdir(parents=True,exist_ok=True)
  with Path(log).open('a') as f:r=subprocess.run(list(map(str,cmd)),cwd=ROOT,stdout=f,stderr=subprocess.STDOUT)
 else:r=subprocess.run(list(map(str,cmd)),cwd=ROOT)
 if r.returncode:raise RuntimeError(f'Command failed ({r.returncode}): {cmd}; log={log}')
def prepare_source(gpus,resume):
 out=ROOT/'analysis/liver_n1/source_views';manifest=out/'probabilities'
 if not resume or not (out/'probabilities').is_dir() or len(list((out/'probabilities').glob('*.npz')))!=101:
  run_checked([sys.executable,ROOT/'scripts/run_image_level_benchmark.py','--config',ROOT/'configs/liver_n1/source_views.yaml','--output-dir',out,'--devices',*gpus,'--inference-only'],ROOT/'outputs/liver_n1/logs/source_views.log')
 pe=ROOT/'analysis/liver_n1/pixel_uncertainty'
 if not resume or not (pe/'manifest.json').is_file():run_checked([sys.executable,ROOT/'scripts/prepare_hierarchical_pe_cache.py','--config',BASE,'--probability-dir',out/'probabilities','--output-dir',pe],ROOT/'outputs/liver_n1/logs/pixel_pe.log')
 route=out/'high_low_partition.csv'
 if not route.is_file():run_checked([sys.executable,ROOT/'scripts/liver_n1/prepare_partition.py','--config',BASE,'--probability-dir',out/'probabilities','--output',route])
 baseline=ROOT/'outputs/liver_n1/zero_shot'
 if not (baseline/'metrics_summary.csv').is_file():run_checked([sys.executable,ROOT/'scripts/liver_n1/evaluate_model.py','--config',BASE,'--output-dir',baseline,'--gpu-id',str(gpus[0])],ROOT/'outputs/liver_n1/logs/zero_shot.log')
def select_and_save(rows,path):
 chosen=rows[0];payload={**chosen,'selection_set':'Test44 model-selection set; not blind test','fallback_iteration0_allowed':True}
 atomic_json(path,payload);return chosen

def generate_stage2_configs(best,views,candidates):
 base_path=Path(best.get('config') or (ROOT/'configs/liver_n1/generated'/f"{best['phase']}_{best['name']}.yaml"))
 base=yaml.safe_load(base_path.read_text());res=[];seen=set();K=int(best['best_iteration']);checkpoint=Path(best['checkpoint'])
 for name,spec in stage2_specs():
  key=json.dumps(spec,sort_keys=True)
  if key in seen:continue
  seen.add(key);c=deepcopy(base);c['experiment']['output_dir']=str((ROOT/'outputs/liver_n1/stage2_search'/name).resolve());c['method']['iterations']=1000;c['train']['early_stopping_patience']=5;c['ema_self_training']['ema_decay']=spec.get('ema',base['ema_self_training']['ema_decay']);c['liver_n1_search']={'enabled':True,'stage':'stage2','max_new_iterations':1000,'evaluation_every':30,'patience_evaluations':5,'min_delta':0.0,'parameters':spec}
  c['train']['learning_rate']=spec['lr'];c['p3a_stage2']={'method':'N1','base_checkpoint':str(checkpoint.resolve()),'base_iteration':K,'supervision_cache_dir':str(candidates.resolve()),'refreshed_candidate_dir':str(candidates.resolve()),'refreshed_view_cache_dir':str(views.resolve()),'fixed_partition_csv':str((ROOT/'analysis/liver_n1/source_views/high_low_partition.csv').resolve()),'gt_path':str(GT),'low_loss_weight':spec['low'],'fn_loss_weight':spec['fn'],'fp_loss_weight':spec['fp'],'low_supervision_direction':'both','s2_mask_cache_dir':str(candidates.resolve()),'p3a_mask_dir':str(Path(best['output'])/'fixed_otsu_masks')}
  c['liver_n1']={'standard_prompt':'liver','prompts':PROMPTS,'gt_path':str(GT)};path=ROOT/'configs/liver_n1/generated'/f'stage2_{name}.yaml';write_cfg(c,path);res.append({'name':name,'phase':'stage2','spec':spec,'config':path,'output':Path(c['experiment']['output_dir']),'checkpoint':checkpoint,'start_iteration':K})
 return res

def main():
 p=argparse.ArgumentParser();p.add_argument('--mode',choices=['full','stage1','stage2'],default='full');p.add_argument('--gpus',type=int,nargs='+',default=[0,1]);p.add_argument('--dry-run',action='store_true');p.add_argument('--resume',action='store_true');p.add_argument('--max-experiments',type=int);p.add_argument('--stage1-checkpoint',type=Path);p.add_argument('--stage1-config',type=Path);a=p.parse_args()
 if len(set(a.gpus))!=len(a.gpus) or not a.gpus:raise ValueError('GPU IDs must be distinct and nonempty')
 print('Environment:',json.dumps(verify_environment(),indent=2))
 stage1=make_stage1_configs();
 if a.mode in {'full','stage1'}:
  print(f'Stage1-A candidates={len(stage1)}; Stage1-B target=8; max 1000 iterations, eval every30, patience5.')
  if not a.dry_run:prepare_source(a.gpus,a.resume)
  if a.max_experiments:stage1=stage1[:a.max_experiments]
  run_pool(stage1,a.gpus,a.resume,a.dry_run)
  if not a.dry_run:
   ranks=select_best(stage1,'Stage1-A');parents=[]
   for r in ranks[:2]:parents.append(next(x for x in stage1 if x['name']==r['name']))
   parent_items=[{'name':r['name'],'spec':r['spec']} for r in ranks[:2]]
   b_specs=stage1b_specs(parent_items);bitems=[];seen_specs={normalized_stage1_spec(x['spec']) for x in stage1}
   for name,spec in b_specs:
    key=normalized_stage1_spec(spec)
    if key in seen_specs:continue
    seen_specs.add(key)
    c=apply_spec(yaml.safe_load(BASE.read_text()),spec);c['liver_n1_search']['phase']='stage1b';c['experiment']['output_dir']=str((ROOT/'outputs/liver_n1/stage1_search/stage1b'/name).resolve());path=ROOT/'configs/liver_n1/generated'/f'stage1b_{name}.yaml';write_cfg(c,path);bitems.append({'name':name,'phase':'stage1b','spec':spec,'config':path,'output':Path(c['experiment']['output_dir'])})
   if a.max_experiments is not None:bitems=bitems[:max(0,a.max_experiments-len(stage1))]
   run_pool(bitems,a.gpus,a.resume,False);all1=stage1+bitems;rows=select_best(all1,'Stage1');best=rows[0]
   # A strictly better zero-shot (iteration 0 is present in every best score) is retained by ranking.
   src=Path(best['output']);best_config=next(x['config'] for x in all1 if x['name']==best['name']);best_ckpt=Path(best['checkpoint']);selection=ROOT/'outputs/liver_n1/best/stage1_selection.json';chosen=select_and_save(rows,selection);(ROOT/'outputs/liver_n1/best').mkdir(parents=True,exist_ok=True)
   import shutil;shutil.copy2(best_config,ROOT/'outputs/liver_n1/best/stage1_best.yaml');shutil.copy2(best_ckpt,ROOT/'outputs/liver_n1/best/stage1_best.pt')
   masks_src=src/'fixed_otsu_masks';masks_dst=ROOT/'outputs/liver_n1/best/fixed_otsu_masks'
   if not masks_dst.exists():shutil.copytree(masks_src,masks_dst)
   best.update({'source_experiment_dir':str(src.resolve()),'output':str((ROOT/'outputs/liver_n1/best').resolve()),'config':str((ROOT/'outputs/liver_n1/best/stage1_best.yaml').resolve()),'checkpoint':str((ROOT/'outputs/liver_n1/best/stage1_best.pt').resolve())})
   atomic_json(selection,best);(ROOT/'outputs/liver_n1/best/stage1_runs.json').write_text(json.dumps(rows,indent=2)+'\n')
   regional_out=ROOT/'outputs/liver_n1/best/stage1_regional'
   if not (regional_out/'regional_summary.csv').is_file():
    run_checked([sys.executable,ROOT/'scripts/liver_n1/regional_audit.py','--config',ROOT/'outputs/liver_n1/best/stage1_best.yaml','--checkpoint',ROOT/'outputs/liver_n1/best/stage1_best.pt','--source-masks',ROOT/'outputs/liver_n1/best/fixed_otsu_masks','--output',regional_out,'--gpu-id',str(a.gpus[0])],ROOT/'outputs/liver_n1/logs/stage1_regional_audit.log')
   if a.mode=='stage1':
    run_checked([sys.executable,ROOT/'scripts/liver_n1/summarize.py','--root',ROOT/'outputs/liver_n1'])
    return
  elif a.dry_run:
   for i,x in enumerate(stage1):print(f"DRY-RUN {x['name']}: {' '.join(stage1_command(x,a.gpus[i%len(a.gpus)]))}")
   print('Would run 8 Stage1-B configs selected from top 2 Stage1-A parents after Stage1-A completes.')
   if a.mode=='stage1':return
 if a.mode in {'full','stage2'}:
  selection=ROOT/'outputs/liver_n1/best/stage1_selection.json'
  if a.mode=='stage2':
   if not a.stage1_checkpoint or not a.stage1_config:raise ValueError('--mode stage2 requires --stage1-checkpoint and --stage1-config')
   checkpoint=a.stage1_checkpoint.expanduser().resolve();stage1_config=a.stage1_config.expanduser().resolve()
   if not checkpoint.is_file():raise FileNotFoundError(f'Stage1 checkpoint not found: {checkpoint}; complete Stage1 first or pass --stage1-checkpoint to its best.pt')
   if not stage1_config.is_file():raise FileNotFoundError(f'Stage1 config not found: {stage1_config}; pass --stage1-config from the same selected Stage1 run')
   stage1_output=checkpoint.parent if (checkpoint.parent/'fixed_otsu_masks').is_dir() else checkpoint.parent.parent
   best={'name':'provided','phase':'stage1b','spec':{},'output':str(stage1_output),'checkpoint':str(checkpoint),'config':str(stage1_config)}
  elif a.dry_run:
   print('DRY-RUN Stage2 requires Stage1 selection; planned Stage2 search has 14 deduplicated configs from the selected Stage1 best checkpoint.')
   print('Planned: generate 10+4 P_best views; build N1 candidates in Liver U0; run 14 Stage2 configs with same start checkpoint.')
   return
  else:
   if not selection.is_file():raise FileNotFoundError(f'Stage1 selection is missing: {selection}; run --mode stage1 first')
   best=json.loads(selection.read_text());best['config']=str((ROOT/'outputs/liver_n1/best/stage1_best.yaml').resolve());best['checkpoint']=str((ROOT/'outputs/liver_n1/best/stage1_best.pt').resolve())
  bc=Path(best['checkpoint']).expanduser().resolve();bcfg=Path(best['config']).expanduser().resolve()
  if not bc.is_file():raise FileNotFoundError(f'Selected Stage1 checkpoint is missing: {bc}; finish Stage1 selection before starting Stage2')
  if not bcfg.is_file():raise FileNotFoundError(f'Selected Stage1 config is missing: {bcfg}; finish Stage1 selection before starting Stage2')
  payload=__import__('torch').load(bc,map_location='cpu',weights_only=False)
  if 'iteration' not in payload:raise ValueError(f'Selected Stage1 checkpoint has no iteration field: {bc}')
  K=int(payload['iteration'])
  recorded_iteration=best.get('best_iteration')
  if recorded_iteration is not None and int(recorded_iteration)!=K:
   raise ValueError(f'Stage1 selection iteration ({recorded_iteration}) does not match checkpoint iteration ({K})')
  best['best_iteration']=K
  views=ROOT/'analysis/liver_n1/refreshed_views';cand=ROOT/'analysis/liver_n1/refreshed_candidates'
  if not a.dry_run:
   # shard workers use case-local RNG plus atomic cache writes; all share the same P_best contract.
   procs=[]
   for gpu in a.gpus:
    cmd=[sys.executable,ROOT/'scripts/prepare_p3a_refreshed_views.py','--config',bcfg,'--checkpoint',bc,'--output',views,'--prompt-cache',views/'prompt_cache','--gpu-id',str(gpu),'--devices',*map(str,a.gpus),'--prompts',*PROMPTS,'--expected-iteration',str(K)]
    procs.append(subprocess.Popen(list(map(str,cmd)),cwd=ROOT))
   codes=[q.wait() for q in procs]
   if any(codes):raise RuntimeError(f'P_best cache worker failures: {codes}')
   run_checked([sys.executable,ROOT/'scripts/prepare_p3a_refreshed_candidates.py','--config',bcfg,'--views',views,'--source-mask-dir',Path(best['output'])/'fixed_otsu_masks','--output',cand],ROOT/'outputs/liver_n1/logs/candidate_generation.log')
   run_checked([sys.executable,ROOT/'scripts/liver_n1/audit_candidates.py','--config',bcfg,'--p0-views',ROOT/'analysis/liver_n1/source_views/probabilities','--source-masks',Path(best['output'])/'fixed_otsu_masks','--pbest-views',views/'probabilities','--candidates',cand,'--output',cand/'candidate_offline_gt_audit.csv'],ROOT/'outputs/liver_n1/logs/candidate_audit.log')
  items=generate_stage2_configs(best,views,cand)
  if a.max_experiments:items=items[:a.max_experiments]
  if a.dry_run:
   print(f'Stage2 configs={len(items)} (planned {len(stage2_specs())}); start global iteration K={K}, max 1000 new iterations.')
   for i,x in enumerate(items):print(f"PLAN stage2 {x['name']} gpu_slot={a.gpus[i%len(a.gpus)]} command={sys.executable} {ROOT/'scripts/liver_n1/stage2_train.py'} --config {x['config']} --gpu-id {a.gpus[i%len(a.gpus)]} --checkpoint {bc} --output-dir {x['output']}")
   return
  # Stage2 uses same one-process-per-GPU scheduler as Stage1.
  def one(ix,item):
   gpu=a.gpus[ix%len(a.gpus)];log=ROOT/'outputs/liver_n1/logs'/f"stage2_{item['name']}.log";status=log.with_suffix('.status.json');cmd=[sys.executable,ROOT/'scripts/liver_n1/stage2_train.py','--config',str(item['config']),'--gpu-id',str(gpu),'--checkpoint',str(bc),'--output-dir',str(item['output'])]
   if a.resume and (item['output']/'training_summary.json').is_file() and (item['output']/'checkpoints/last.pt').is_file():return
   atomic_json(status,{'state':'running','command':cmd,'gpu_id':gpu,'started_at':time.time()});log.parent.mkdir(parents=True,exist_ok=True)
   with log.open('a') as f:r=subprocess.run(cmd,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT)
   atomic_json(status,{'state':'complete' if not r.returncode else 'failed','returncode':r.returncode,'command':cmd,'gpu_id':gpu,'finished_at':time.time(),'log':str(log)})
   if r.returncode:raise RuntimeError(f"Stage2 {item['name']} failed; log={log}")
  with ThreadPoolExecutor(max_workers=len(a.gpus)) as pool:
   fut=[pool.submit(one,i,x) for i,x in enumerate(items)]
   for f in as_completed(fut):f.result()
  run_checked([sys.executable,ROOT/'scripts/liver_n1/summarize.py','--root',ROOT/'outputs/liver_n1'],ROOT/'outputs/liver_n1/logs/summary.log')
  stage1_regional=ROOT/'outputs/liver_n1/best/stage1_regional'
  if not (stage1_regional/'regional_summary.csv').is_file():
   run_checked([sys.executable,ROOT/'scripts/liver_n1/regional_audit.py','--config',ROOT/'outputs/liver_n1/best/stage1_best.yaml','--checkpoint',ROOT/'outputs/liver_n1/best/stage1_best.pt','--source-masks',ROOT/'outputs/liver_n1/best/fixed_otsu_masks','--output',stage1_regional,'--gpu-id',str(a.gpus[0])],ROOT/'outputs/liver_n1/logs/stage1_regional_audit.log')
  s2_selection=ROOT/'outputs/liver_n1/best/stage2_selection.json'
  if s2_selection.is_file():
   s2=json.loads(s2_selection.read_text());regional_out=ROOT/'outputs/liver_n1/best/stage2_regional'
   if not (regional_out/'regional_summary.csv').is_file():
    run_checked([sys.executable,ROOT/'scripts/liver_n1/regional_audit.py','--config',s2['config'],'--checkpoint',s2['checkpoint'],'--source-masks',ROOT/'outputs/liver_n1/best/fixed_otsu_masks','--output',regional_out,'--gpu-id',str(a.gpus[0])],ROOT/'outputs/liver_n1/logs/stage2_regional_audit.log')
  run_checked([sys.executable,ROOT/'scripts/liver_n1/summarize.py','--root',ROOT/'outputs/liver_n1'],ROOT/'outputs/liver_n1/logs/summary.log')
if __name__=='__main__':main()
