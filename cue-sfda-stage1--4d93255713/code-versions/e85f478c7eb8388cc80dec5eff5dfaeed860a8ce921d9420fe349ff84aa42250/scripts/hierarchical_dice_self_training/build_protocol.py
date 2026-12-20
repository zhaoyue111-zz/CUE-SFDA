#!/usr/bin/env python3
"""Freeze prediction-only Train101 quality route and stratified internal split."""
from __future__ import annotations
import csv, hashlib, json, sys
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))
from cue_sfda.data import load_split
from cue_sfda.engine.liver_n1_protected import split_train_validation

CACHE=ROOT/'analysis/hierarchical_uncertainty/stage1_image_level/probabilities'
SOURCE=ROOT/'analysis/hierarchical_cross_modal_dice/image_level/per_case_metrics.csv'
OUT=ROOT/'analysis/hierarchical_dice_self_training'
train,test=load_split('/data/hilab/datasets/WCH_MRI145/DWI/images','/data/hilab/datasets/WCH_MRI145/DWI/split.json')
train_ids={Path(c.name).name.removesuffix('.nii.gz') for c in train}
df=pd.read_csv(SOURCE,usecols=['case_id','metric','variant','uncertainty','prediction_voxels'],dtype={'case_id':str})
sel=df[(df.metric=='H_fg')&(df.variant=='I0.2_T0.8_C0')].copy()
sel['case_id']=sel.case_id.map(lambda x:Path(str(x)).name.removesuffix('.nii.gz'))
if len(sel)!=101 or set(sel.case_id)!=train_ids or len(set(sel.case_id))!=101:raise SystemExit('HCDC case set mismatch')
empty=set()
for p in sorted(CACHE.glob('*.npz')):
    import numpy as np
    with np.load(p,allow_pickle=False) as z:
        p0=z['original'];p0=p0[0] if p0.ndim==4 else p0
        if not (p0>=.5).any():empty.add(p.stem)
sel['empty_prediction']=sel.case_id.isin(empty)
sel['quality']=1.0-sel.uncertainty
sel=sel.sort_values(['empty_prediction','quality','case_id'],ascending=[True,False,True],kind='mergesort').reset_index(drop=True)
sel['rank_all101']=range(1,102)
sel['assigned_branch']=sel.rank_all101.map(lambda r:'high' if r<=59 else 'low')
route_cols=['case_id','assigned_branch','quality','uncertainty','prediction_voxels','empty_prediction','rank_all101','metric','variant']
route=OUT/'quality_route_train101.csv';sel[route_cols].to_csv(route,index=False)
# Split routine uses exact case names, which in load_split are NIfTI names.
route_df=sel[route_cols].copy();route_df['case_id']=route_df.case_id.map(lambda x:x+'.nii.gz')
route_for_split=OUT/'quality_route_case_names.csv';route_df.to_csv(route_for_split,index=False)
fit,val,val_names=split_train_validation(train,route_for_split,seed=42,validation_high=12,validation_low=8)
with (OUT/'internal_split.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=['case_id','split','p0_quality_branch','p0_quality','rank_all101','seed']);w.writeheader()
    v=set(val_names)
    for row in sel.to_dict('records'):
        name=row['case_id']+'.nii.gz'
        w.writerow({'case_id':name,'split':'validation' if name in v else 'fit','p0_quality_branch':row['assigned_branch'],'p0_quality':row['quality'],'rank_all101':row['rank_all101'],'seed':42})
val_stems={n.removesuffix('.nii.gz') for n in val_names}
manifest={'train_cases':len(train),'test_cases':len(test),'fit_cases':len(fit),'validation_cases':len(val),'validation_high':int(sel.loc[sel.case_id.isin(val_stems),'assigned_branch'].eq('high').sum()),'validation_low':int(sel.loc[sel.case_id.isin(val_stems),'assigned_branch'].eq('low').sum()),'source_metric':'H_fg I0.2_T0.8_C0','empty_cases_forced_low':len(empty),'seed':42,'route_sha256':hashlib.sha256(route.read_bytes()).hexdigest(),'split_sha256':hashlib.sha256((OUT/'internal_split.csv').read_bytes()).hexdigest(),'gt_used_for_route_or_split':False}
(OUT/'protocol_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
print(json.dumps(manifest,indent=2))
