#!/usr/bin/env python3
from __future__ import annotations
import json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'analysis/hierarchical_dice_self_training'
local=json.loads((OUT/'local_selection.json').read_text())
fg,bg=int(local['fg_kernel']),int(local['bg_kernel'])
subprocess_cmd=[sys.executable,str(ROOT/'scripts/hierarchical_dice_self_training/prepare_pixel_cache_bundle.py')]

def task(task_id,command,*,deps=(),gpu=None,output=None,success=None,env=None,description=''):
 d={'task_id':task_id,'status':'pending','dependencies':list(deps),'gpu':gpu,'command':command,'retries':0,'current_iteration':0,'latest_checkpoint':None,'best_checkpoint':None,'latest_validation_dice':None,'best_validation_dice':None,'output_dir':str(output.relative_to(ROOT)) if output else None,'success_file':str(success.relative_to(ROOT)) if success else None,'env':env or {},'description':description,'created_at':__import__('datetime').datetime.now(__import__('datetime').timezone.utc).isoformat()}
 return d

tasks=[task('prepare_pixel_caches',subprocess_cmd,gpu=0,success=ROOT/'analysis/hierarchical_dice_self_training/pixel_caches/SUCCESS',env={'LOCAL_KERNELS':f'{fg},{bg}'},description='Generate frozen 101-case PE equal, PE 2:8 and selected Local 2:8 reliability caches')]
tasks.append(task('real_training_smoke',[sys.executable,str(ROOT/'scripts/hierarchical_dice_self_training/smoke_real_training.py')],deps=('prepare_pixel_caches',),gpu=1,success=ROOT/'analysis/hierarchical_dice_self_training/smoke/real_train/smoke_result.json',description='Two real P3a optimizer updates with the new quality-guided sampler on fitting cases only'))
for name in ('E_ref','E0','E1','E2','E3'):
 tasks.append(task(name,[sys.executable,str(ROOT/'scripts/run_otsu_ema_self_training.py'),'--config',str(ROOT/f'configs/hierarchical_dice_self_training/{name}.yaml'),'--gt-path','/data/hilab/datasets/WCH_MRI145/DWI/labels','--gpu-id','0'],deps=('prepare_pixel_caches','real_training_smoke'),output=ROOT/f'outputs/hierarchical_dice_self_training/{name}',description=f'Stage1 controlled ablation {name}, fixed internal validation'))
def s2_task(task_id,stage1,label,mode='uniform',ratio=.75,deps=None):
 command=[sys.executable,str(ROOT/'scripts/hierarchical_dice_self_training/run_stage2.py'),'--stage1',stage1,'--method','N1','--label',label,'--mode',mode,'--high-probability',str(ratio),'--gpu-id','0']
 tasks.append(task(task_id,command,deps=deps or (stage1,),output=ROOT/f'outputs/hierarchical_dice_self_training/{label}',description=f'Stage2 N1 from {stage1} best; sampler={mode}, High={ratio}'))
tasks.append(task('S0_E3', [sys.executable,str(ROOT/'scripts/hierarchical_dice_self_training/run_stage2.py'),'--stage1','E3','--method','S0','--label','S0_E3','--mode','quality_guided','--high-probability','0.75','--gpu-id','0'],deps=('E3',),output=ROOT/'outputs/hierarchical_dice_self_training/S0_E3',description='E3 best Stage2 continuation with no low-confidence correction'))
prep_cmd=[sys.executable,str(ROOT/'scripts/hierarchical_dice_self_training/run_stage2.py'),'--stage1','E3','--method','N1','--label','prepare_E3_N1_cache','--mode','quality_guided','--high-probability','0.75','--gpu-id','0','--prepare-only']
tasks.append(task('prepare_E3_N1_cache',prep_cmd,deps=('E3',),gpu=0,success=ROOT/'outputs/hierarchical_dice_self_training/E3/refreshed_candidates/manifest.json',description='Bind Stage1 E3 best checkpoint to fit81 refreshed views, candidates and fixed R0/U0 cache'))
s2_task('S1_E3_H75','E3','S1_E3_N1_H75','quality_guided',.75,('prepare_E3_N1_cache',))
s2_task('S2_E3_H50','E3','S2_E3_N1_H50','quality_guided',.50,('prepare_E3_N1_cache',))
s2_task('S3_E1_uniform','E1','S3_E1_N1_uniform','uniform',.75,('E1',))
s2_task('S4_E0_uniform','E0','S4_E0_N1_uniform','uniform',.75,('E0',))
s2_task('S_ref_Eref_uniform','E_ref','S_ref_Eref_N1_uniform','uniform',.75,('E_ref',))
final_deps=('E2','S0_E3','S1_E3_H75','S2_E3_H50','S3_E1_uniform','S4_E0_uniform','S_ref_Eref_uniform')
tasks.append(task('final_test44',[sys.executable,str(ROOT/'scripts/hierarchical_dice_self_training/final_test.py'),'--gpu-id','0'],deps=final_deps,gpu=0,success=ROOT/'analysis/hierarchical_dice_self_training/final_test/summary_test44.csv',description='One-time Test44 evaluation after all model selection is locked'))
state={'schema':'hierarchical-dice-experiment-queue-v1','created_at':__import__('datetime').datetime.now(__import__('datetime').timezone.utc).isoformat(),'protocol':json.loads((OUT/'protocol_manifest.json').read_text()),'local_config':local,'scheduler':{'status':'not_started','max_parallel_gpus':2,'durable_state_path':str((OUT/'experiment_queue.json').relative_to(ROOT))},'tasks':tasks}
path=OUT/'experiment_queue.json'
if path.exists():raise SystemExit(f'Refusing to replace existing queue: {path}')
tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(state,indent=2)+'\n');tmp.replace(path)
print(f'Created durable queue with {len(tasks)} tasks: {path}')
