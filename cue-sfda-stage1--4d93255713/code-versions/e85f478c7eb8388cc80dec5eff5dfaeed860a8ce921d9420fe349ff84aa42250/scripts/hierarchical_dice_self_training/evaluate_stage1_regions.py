#!/usr/bin/env python3
"""Post-selection fit81 regional evaluation for Stage1 best checkpoints.

This uses GT only for descriptive regional reporting after checkpoint selection;
it does not change checkpoints, hyperparameters, or Test44 results.
"""
from __future__ import annotations
import csv,json,sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import yaml

ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'src'))
from cue_sfda.config import load_config
from cue_sfda.data import load_split
from cue_sfda.evaluation import evaluate
from cue_sfda.modeling import build_runtime
from cue_sfda.modeling.lora import load_lora_state_dict
from cue_sfda.utils import configure_logging
from nnunetv2.imageio.nibabel_reader_writer import NibabelIOWithReorient
from nnunetv2.preprocessing.cropping.cropping import crop_to_nonzero

A=ROOT/'analysis/hierarchical_dice_self_training';OUT=ROOT/'outputs/hierarchical_dice_self_training'
TASKS={'E_ref':('E_ref','S_ref_Eref_N1_uniform'),'E0':('E0','S4_E0_N1_uniform'),'E1':('E1','S3_E1_N1_uniform'),'E2':('E2',None),'E3':('E3','S1_E3_N1_H75')}
GT=Path('/data/hilab/datasets/WCH_MRI145/DWI/labels')
SOURCE_PROBS=ROOT/'analysis/hierarchical_uncertainty/stage1_image_level/probabilities'

def _load_regions(exp,case,region_cache):
    cid=case.name[:-7]
    if region_cache:
        path=region_cache/f'{cid}.npz'
        if path.is_file():
            with np.load(path,allow_pickle=False) as z:
                meta=json.loads(str(z['metadata'].item()));roi=tuple(slice(int(a),int(b)) for a,b in meta['roi_slicer'])
                return {n:z[n].astype(bool,copy=False)[0][roi] for n in ('reliable','uf','ub','original_binary')}
    fixed_path=OUT/exp/'fixed_otsu_masks'/f'{cid}.npz'
    with np.load(fixed_path,allow_pickle=False) as z:
        meta=json.loads(str(z['metadata'].item()));roi=tuple(slice(int(a),int(b)) for a,b in meta['roi_slicer']);reliable=z['mask'].astype(bool,copy=False)[0][roi]
    with np.load(SOURCE_PROBS/f'{cid}.npz',allow_pickle=False) as z: p0=z['prompt_views'][0]
    original=p0>=.5
    return {'reliable':reliable,'uf':original&~reliable,'ub':~original&~reliable,'original_binary':original}

def _regional_audit(exp,cases,pred_dir,region_cache,best_iteration):
    reader=NibabelIOWithReorient();rows=[]
    for case in cases:
        pred,_=reader.read_seg(str(pred_dir/case.name));truth,_=reader.read_seg(str(GT/case.name));image,_=reader.read_images([str(case.image_path)])
        _,_,box=crop_to_nonzero(image.astype(np.float32,copy=False),None);sl=tuple(slice(int(a),int(b)) for a,b in box)
        pred=np.squeeze(pred)==1;truth=np.squeeze(truth)==1;pred=pred[sl];truth=truth[sl]
        rr=_load_regions(exp,case,region_cache)
        if any(x.shape!=pred.shape for x in rr.values()):raise ValueError(f'{case.name}: prediction {pred.shape}; regions {[ (k,v.shape) for k,v in rr.items() ]}')
        for name,mask in [('R',rr['reliable']),('UF',rr['uf']),('UB',rr['ub']),('U',rr['uf']|rr['ub'])]:
            rows.append({'iteration':best_iteration,'case_id':case.name,'region':name,'tp':int((mask&pred&truth).sum()),'fp':int((mask&pred&~truth).sum()),'tn':int((mask&~pred&~truth).sum()),'fn':int((mask&~pred&truth).sum()),'original_correct_foreground_destroyed':int((mask&rr['original_binary']&truth&~pred).sum()),'original_correct_background_destroyed':int((mask&~rr['original_binary']&~truth&pred).sum()),'restored_original_fn':int((mask&~rr['original_binary']&truth&pred).sum()),'removed_original_fp':int((mask&rr['original_binary']&~truth&~pred).sum()),'gt_role':'post_selection_fit81_audit_only'})
    out=OUT/exp;pd.DataFrame(rows).to_csv(out/'regional_gt_audit.csv',index=False)
    summary=[]
    d=pd.DataFrame(rows)
    for region,g in d.groupby('region',sort=False):
        for metric in ('tp','fp','tn','fn','original_correct_foreground_destroyed','original_correct_background_destroyed','restored_original_fn','removed_original_fp'):
            vals=pd.to_numeric(g[metric]);summary.append({'iteration':best_iteration,'region':region,'metric':metric,'micro':int(vals.sum()),'macro':float(vals.mean()),'cases':int(len(vals))})
    pd.DataFrame(summary).to_csv(out/'regional_gt_summary.csv',index=False)
    return rows

def main():
    split=pd.read_csv(A/'internal_split.csv');fit=set(split.loc[split.split=='fit','case_id'].astype(str))
    train,_=load_split('/data/hilab/datasets/WCH_MRI145/DWI/images','/data/hilab/datasets/WCH_MRI145/DWI/split.json');cases=[c for c in train if c.name in fit]
    if len(cases)!=81:raise RuntimeError(f'Expected fit81, got {len(cases)}')
    prompt_cache=ROOT/'analysis/p3a_single_augmentation_20261201/benchmark/prompt_cache_fp16'
    for exp,(outname,region_source) in TASKS.items():
        out=OUT/outname;sm=json.loads((out/'training_summary.json').read_text());best=int(sm['best_iteration']);dest=out/'regional_eval_fit81_best'
        metrics=dest/'metrics_per_case.csv';pred_dir=dest/'predictions'
        if not (metrics.is_file() and len(list(pred_dir.glob('*.nii.gz')))==81):
            config=load_config(out/'resolved_config.json');config['experiment']['gpu_id']=0
            runtime=build_runtime(config,prompt_cache);checkpoint=torch.load(out/'checkpoints'/'best.pt',map_location='cpu',weights_only=False);load_lora_state_dict(runtime.model,checkpoint['student_lora_state']);del checkpoint
            logger=configure_logging(dest/'evaluate_fit81')
            evaluate(config,runtime,cases,str(GT),dest,logger,save_predictions=True)
            del runtime
            if torch.cuda.is_available():torch.cuda.empty_cache()
        region_cache=None
        if region_source:
            sc=json.loads((OUT/region_source/'resolved_config.json').read_text())['p3a_stage2']['supervision_cache_dir'];region_cache=Path(sc)
        _regional_audit(exp,cases,pred_dir,region_cache,best)
        print(f'{exp}: regional audit completed at best iteration {best}, cases={len(cases)}')

if __name__=='__main__':main()
