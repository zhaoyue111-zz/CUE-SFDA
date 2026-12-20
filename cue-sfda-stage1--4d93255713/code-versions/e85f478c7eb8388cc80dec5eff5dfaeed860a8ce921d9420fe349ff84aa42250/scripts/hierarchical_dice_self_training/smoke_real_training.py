#!/usr/bin/env python3
"""Run two actual P3a optimizer iterations through the quality sampler on small fit cases."""
from __future__ import annotations
import csv,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'src'))
import numpy as np,yaml
from cue_sfda.data import load_split
from cue_sfda.engine.liver_n1_protected import split_train_validation
from cue_sfda.engine.otsu_ema_self_training import OtsuEMASelfTrainingExperiment,build_fixed_otsu_masks,FixedOtsuReliability
from cue_sfda.engine.hierarchical_sampling import sample_primary_case
from cue_sfda.modeling import build_runtime
from cue_sfda.utils import configure_logging,seed_everything

def main():
 cfg=yaml.safe_load((ROOT/'configs/hierarchical_dice_self_training/E3.yaml').read_text());out=ROOT/'analysis/hierarchical_dice_self_training/smoke/real_train';cfg['experiment']['output_dir']=str(out);cfg['experiment']['gpu_id']=0;cfg['model']['amp_init_scale']=128.0
 train,_=load_split(cfg['data']['image_dir'],cfg['data']['split_json']);route={r['case_id']:r['assigned_branch'] for r in csv.DictReader((ROOT/'analysis/hierarchical_dice_self_training/quality_route_case_names.csv').open())};fit,_,_=split_train_validation(train,ROOT/'analysis/hierarchical_dice_self_training/quality_route_case_names.csv',seed=42,validation_high=12,validation_low=8)
 candidates={'high':[],'low':[]}
 for case in fit:
  with np.load(ROOT/'analysis/hierarchical_uncertainty/stage1_image_level/probabilities'/f'{Path(case.name).name.removesuffix(".nii.gz")}.npz',allow_pickle=False) as z:
   meta=json.loads(str(z['metadata'].item()));shape=meta['padded_shape'];size=int(np.prod(shape))
   foreground=int((z['original'] >= 0.5).sum())
  # Tiny cases often have a single patch with no teacher foreground and are
  # intentionally skipped by the P3a minimum foreground gate. Exercise a real
  # optimizer update by choosing one fitting case per group with the most
  # source-predicted foreground voxels.
  candidates[route[case.name]].append((foreground,case))
 smoke=[max(candidates[g],key=lambda x:x[0])[1] for g in ('high','low')]
 seed_everything(42);out.mkdir(parents=True,exist_ok=True);logger=configure_logging(out);runtime=build_runtime(cfg,out/'prompt_cache')
 maskdir=out/'masks';build_fixed_otsu_masks(cfg,smoke,maskdir)
 experiment=OtsuEMASelfTrainingExperiment(cfg,runtime,smoke,logger);experiment.variant='P3a';experiment.pe=FixedOtsuReliability(maskdir,smoke)
 rows=[]
 previous_group=None
 for i in range(1,3):
  probability=.5 if previous_group is None else (0.0 if previous_group=='high' else 1.0)
  primary,group=sample_primary_case(smoke,route,experiment.generator,mode='quality_guided',high_probability=probability)
  previous_group=group
  partner=smoke[int(__import__('torch').randint(len(smoke),(1,),generator=experiment.generator).item())]
  metrics=experiment.train_iteration(primary,partner);rows.append({'iteration':i,'primary_case':primary.name,'sampled_quality_group':group,'partner_case':partner.name,**metrics});logger.info('smoke iteration=%d primary=%s group=%s partner=%s loss=%.6f updates=%s',i,primary.name,group,partner.name,metrics['loss'],metrics['successful_optimizer_steps'])
 experiment.save_checkpoint(out/'smoke_checkpoint.pt',2)
 (out/'smoke_result.json').write_text(json.dumps({'iterations':rows,'case_subset':[c.name for c in smoke],'subset_source':'highest source-prediction foreground counts in fit81, one per P0 quality group','validation_cases_used':False,'test44_used':False,'checkpoint':str(out/'smoke_checkpoint.pt')},indent=2)+'\n')
 updates=sum(int(r['successful_optimizer_steps']) for r in rows)
 if updates<2:raise RuntimeError(f'Expected two successful smoke optimizer updates, got {updates}')
 print(json.dumps({'iterations':len(rows),'successful_optimizer_steps':updates,'groups':[r['sampled_quality_group'] for r in rows],'checkpoint':str(out/'smoke_checkpoint.pt')},indent=2))
if __name__=='__main__':main()
