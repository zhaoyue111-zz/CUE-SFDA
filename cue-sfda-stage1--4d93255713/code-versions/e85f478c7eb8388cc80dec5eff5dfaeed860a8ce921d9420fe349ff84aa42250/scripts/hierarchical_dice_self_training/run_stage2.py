#!/usr/bin/env python3
"""Prepare and run one protected Stage2 branch from its own Stage1 best checkpoint."""
from __future__ import annotations
import argparse,csv,hashlib,json,shutil,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
import torch,yaml
from cue_sfda.data import load_split
from cue_sfda.engine.liver_n1_protected import split_train_validation
from cue_sfda.engine.p3a_stage2 import PROMPTS,prepare_stage2_masks,run_p3a_stage2
from cue_sfda.engine.p3a_refreshed_supervision import sha256_file,validate_p3a300_checkpoint_payload
from cue_sfda.modeling import build_runtime,load_prompt_embedding
from cue_sfda.utils import configure_logging,seed_everything

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--stage1',choices=['E_ref','E0','E1','E2','E3'],required=True);ap.add_argument('--method',choices=['S0','N1'],required=True);ap.add_argument('--label',required=True);ap.add_argument('--mode',choices=['uniform','quality_guided'],default='uniform');ap.add_argument('--high-probability',type=float,default=.75);ap.add_argument('--gpu-id',type=int,required=True);ap.add_argument('--prepare-only',action='store_true');a=ap.parse_args()
 protocol=ROOT/'analysis/hierarchical_dice_self_training';route_path=protocol/'quality_route_case_names.csv';split_path=protocol/'internal_split.csv'
 cfg=yaml.safe_load((ROOT/'configs/p3a_stage2_s1.yaml').read_text());cfg['experiment']['seed']=42;cfg['experiment']['gpu_id']=a.gpu_id
 train,test=load_split(cfg['data']['image_dir'],cfg['data']['split_json']);fit,val,val_names=split_train_validation(train,route_path,seed=42,validation_high=12,validation_low=8)
 if len(fit)!=81 or len(val)!=20:raise RuntimeError('Protocol split must remain fit81/validation20')
 s1out=ROOT/f'outputs/hierarchical_dice_self_training/{a.stage1}';best=s1out/'checkpoints/best.pt'
 if not best.is_file():raise FileNotFoundError(f'Stage1 best checkpoint missing: {best}')
 payload=torch.load(best,map_location='cpu',weights_only=False);base_iteration=int(payload.get('iteration',-1));validate_p3a300_checkpoint_payload(payload,expected_iteration=base_iteration);del payload
 mask_dir=s1out/'fixed_otsu_masks';cache_dir=Path(yaml.safe_load((ROOT/f'configs/hierarchical_dice_self_training/{a.stage1}.yaml').read_text())['otsu_self_training']['pixel_pe_cache_dir'])
 output=ROOT/f'outputs/hierarchical_dice_self_training/{a.label}';output.mkdir(parents=True,exist_ok=True)
 shared_supervision=s1out/'stage2_supervision_cache';views_dir=s1out/'refreshed_views';candidate_dir=s1out/'refreshed_candidates'
 cfg['experiment']['output_dir']=str(output);cfg['otsu_self_training']['source_probability_dir']=str(ROOT/'analysis/hierarchical_uncertainty/stage1_image_level/probabilities');cfg['otsu_self_training']['pixel_pe_cache_dir']=str(cache_dir)
 cfg['p3a_stage2'].update({'base_checkpoint':str(best),'p3a_mask_dir':str(mask_dir),'supervision_cache_dir':str(shared_supervision),'fixed_partition_csv':str(route_path),'full_training_iterations':base_iteration,'total_global_iteration':base_iteration+1000,'gt_path':'/data/hilab/datasets/WCH_MRI145/DWI/labels','refreshed_candidate_dir':str(candidate_dir),'refreshed_view_cache_dir':str(views_dir),'max_new_iterations':1000,'early_stopping':{'patience_evaluations':5,'min_delta':0.0,'criterion':'validation_dice'}})
 cfg['liver_dice_protocol']={'defer_test_until_locked':True,'fit_validation_split_csv':str(split_path),'test_split_size':44}
 cfg['liver_quality_sampling']={'enabled':True,'mode':a.mode,'high_probability':a.high_probability,'quality_route_csv':str(route_path),'fit_validation_split_csv':str(split_path),'seed':42}
 cfg['liver_n1_protected']={'enabled':True}
 cfg['experiment']['seed']=42;cfg['method']['iterations']=1000;cfg['train']['early_stopping_patience']=0
 if a.method=='N1':
  # A shared, immutable cache is generated once per Stage1 checkpoint.
  views_manifest=views_dir/'manifest.json'
  if not views_manifest.is_file() or json.loads(views_manifest.read_text()).get('status')!='complete':
   cmd=[sys.executable,str(ROOT/'scripts/prepare_p3a_refreshed_views.py'),'--config',str(ROOT/'configs/p3a_stage2_s1.yaml'),'--checkpoint',str(best),'--expected-iteration',str(base_iteration),'--output',str(views_dir),'--gpu-id','0','--case-list',str(split_path)]
   subprocess.run(cmd,cwd=ROOT,check=True)
  vmanifest=json.loads(views_manifest.read_text());fit_names={c.name for c in fit}
  if set(vmanifest.get('completed_cases',[]))!=fit_names or vmanifest.get('expected_train_cases')!=81:raise RuntimeError('Refreshed views are not exactly bound to fit81')
  candidate_manifest=candidate_dir/'manifest.json'
  if not candidate_manifest.is_file():
   cmd=[sys.executable,str(ROOT/'scripts/prepare_p3a_refreshed_candidates.py'),'--config',str(ROOT/'configs/p3a_stage2_s1.yaml'),'--views',str(views_dir),'--source-mask-dir',str(mask_dir),'--output',str(candidate_dir),'--case-list',str(split_path)]
   subprocess.run(cmd,cwd=ROOT,check=True)
  cmanifest=json.loads(candidate_manifest.read_text())
  if cmanifest.get('views_contract')!=vmanifest.get('contract') or int(cmanifest.get('case_count',-1))!=81:raise RuntimeError('Candidate cache is not bound to this checkpoint and fit81 views')
  if cmanifest['views_contract'].get('checkpoint_sha256')!=sha256_file(best):raise RuntimeError('Candidate cache checkpoint SHA256 mismatch')
 # Prepare exactly the fixed Stage1 R0/U0 masks for fit81. No validation or Test labels are consulted.
 prepare_stage2_masks(cfg,fit,mask_dir,shared_supervision)
 if a.prepare_only:
  if a.method!='N1':raise ValueError('--prepare-only is only supported for N1 candidate preparation')
  print(json.dumps({'stage1':a.stage1,'base_iteration':base_iteration,'fit_cases':len(fit),'views':str(views_dir),'candidates':str(candidate_dir),'supervision':str(shared_supervision),'status':'complete'},indent=2));return
 seed_everything(42)
 prompt_cache=ROOT/'analysis/p3a_single_augmentation_20261201/benchmark/prompt_cache_fp16'
 alternate={p:load_prompt_embedding(cfg,p,prompt_cache,torch.device('cuda:0')) for p in PROMPTS[1:]}
 runtime=build_runtime(cfg,prompt_cache);runtime.stage2_prompt_embeddings=alternate
 cfg['p3a_stage2']['method']=a.method
 resolved=output/'resolved_config.json';serialized=json.dumps(cfg,indent=2,sort_keys=True,default=str)
 if resolved.exists() and resolved.read_text()!=serialized+'\n':raise RuntimeError('Resolved Stage2 config differs; refusing overwrite')
 resolved.write_text(serialized+'\n')
 pixel_contract_path=cache_dir/'contract.json';pixel_contract=json.loads(pixel_contract_path.read_text())
 r0u0_manifest=shared_supervision/'mask_manifest.csv'
 contract={'stage1':a.stage1,'stage1_best_checkpoint':str(best),'stage1_best_sha256':sha256_file(best),'stage1_best_iteration':base_iteration,'method':a.method,'sampling_mode':a.mode,'high_probability':a.high_probability,'fit_cases':sorted(c.name for c in fit),'validation_cases':sorted(c.name for c in val),'test44_used':False,'candidate_manifest':str(candidate_dir/'manifest.json') if a.method=='N1' else None,'candidate_fingerprint':cmanifest.get('fingerprint') if a.method=='N1' else None,'pixel_metric_cache':str(cache_dir),'pixel_metric_contract':pixel_contract,'pixel_metric_contract_sha256':sha256_file(pixel_contract_path),'fixed_r0_u0_manifest':str(r0u0_manifest),'fixed_r0_u0_manifest_sha256':sha256_file(r0u0_manifest),'checkpoint_selection':'internal validation Dice'}
 cp=output/'experiment_contract.json'
 if cp.exists() and json.loads(cp.read_text())!=contract:raise RuntimeError('Stage2 experiment contract changed')
 cp.write_text(json.dumps(contract,indent=2)+'\n')
 logger=configure_logging(output)
 report=run_p3a_stage2(cfg,runtime,fit,val,a.method,output,logger)
 logger.info('Finished protected Stage2 %s: %s',a.label,json.dumps(report,sort_keys=True))
if __name__=='__main__':main()
