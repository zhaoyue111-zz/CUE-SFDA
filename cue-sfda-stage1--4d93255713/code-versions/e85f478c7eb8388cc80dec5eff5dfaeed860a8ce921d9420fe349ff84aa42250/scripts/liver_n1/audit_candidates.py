#!/usr/bin/env python3
"""Offline GT audit of P_best N1 masks; never imported by training code."""
from __future__ import annotations
import argparse,csv,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'src'))
import numpy as np,yaml
from nnunetv2.imageio.nibabel_reader_writer import NibabelIOWithReorient
from nnunetv2.preprocessing.cropping.cropping import crop_to_nonzero
from cue_sfda.data import load_split
from cue_sfda.engine.otsu_ema_self_training import _case_id
from cue_sfda.engine.p3a_refreshed_supervision import build_n_candidates,roi_bounds_to_slicer

def main():
 p=argparse.ArgumentParser();p.add_argument('--config',type=Path,required=True);p.add_argument('--p0-views',type=Path,default=ROOT/'analysis/liver_n1/source_views/probabilities');p.add_argument('--source-masks',type=Path,required=True);p.add_argument('--pbest-views',type=Path,required=True);p.add_argument('--candidates',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();c=yaml.safe_load(a.config.read_text());tr,_=load_split(c['data']['image_dir'],c['data']['split_json']);reader=NibabelIOWithReorient();rows=[]
 for case in sorted(tr,key=lambda x:x.name):
  cid=_case_id(case.name)
  with np.load(a.p0_views/f'{cid}.npz',allow_pickle=False) as z:p0=z['original'].astype(np.float32).squeeze();pv0=z['prompt_views'].astype(np.float32);m0=json.loads(str(z['metadata'].item()))
  with np.load(a.source_masks/f'{cid}.npz',allow_pickle=False) as z:r0=z['mask'].astype(bool)[0];mm=json.loads(str(z['metadata'].item()))
  roi=roi_bounds_to_slicer(m0['roi_slicer']);r0=r0[roi];u0=~r0
  old=build_n_candidates(p0,pv0,{'uf':np.zeros_like(r0),'ub':np.zeros_like(r0),'valid':np.ones_like(r0),'reliable':r0},n1_u0=u0,r0=r0)
  with np.load(a.pbest_views/f'{cid}.npz',allow_pickle=False) as z:p=z['p300'].astype(np.float32);pv=z['prompt_views'].astype(np.float32);meta=json.loads(str(z['metadata'].item()))
  if meta['roi_slicer']!=m0['roi_slicer'] or p.shape!=p0.shape:raise ValueError(f'P0/Pbest geometry mismatch for {case.name}')
  with np.load(a.candidates/f'{cid}.npz',allow_pickle=False) as z:
   candidate_meta=json.loads(str(z['metadata'].item()))
   if candidate_meta.get('roi_slicer')!=m0['roi_slicer'] or candidate_meta.get('padded_shape')!=m0.get('padded_shape'):
    raise ValueError(f'Candidate/P0 geometry metadata mismatch for {case.name}')
   fn_full=z['n1_fn'].astype(bool);fp_full=z['n1_fp'].astype(bool)
   if fn_full.ndim==4 and fn_full.shape[0]==1:fn_full=fn_full[0]
   if fp_full.ndim==4 and fp_full.shape[0]==1:fp_full=fp_full[0]
   padded_shape=tuple(int(x) for x in m0['padded_shape'])
   if fn_full.shape!=padded_shape or fp_full.shape!=padded_shape:
    raise ValueError(f'Candidate padded shape mismatch for {case.name}: {fn_full.shape}, {fp_full.shape}, expected {padded_shape}')
   fn=fn_full[roi];fp=fp_full[roi]
  image,_=reader.read_images([str(case.image_path)]);gt,_=reader.read_seg(str(Path(c['liver_n1']['gt_path'])/case.name));_,_,box=crop_to_nonzero(image.astype(np.float32,copy=False),None);sl=tuple(slice(int(lo),int(hi)) for lo,hi in box);truth=np.squeeze(gt)[sl]>0
  if truth.shape!=p.shape:raise ValueError(f'GT ROI mismatch for {case.name}: {truth.shape} vs {p.shape}')
  oldfn=old['n1_fn'];oldfp=old['n1_fp'];cur=p>=.5;truthfn=(~cur)&truth;truthfp=cur&~truth
  for name,mask,correct,oldmask,available in [('FN',fn,truthfn,oldfn,truthfn),('FP',fp,truthfp,oldfp,truthfp)]:
   n=int(mask.sum());good=int((mask&correct).sum());oldn=int(oldmask.sum());rows.append({'case_id':case.name,'direction':name,'candidate_voxels':n,'candidate_correct':good,'candidate_precision':good/n if n else float('nan'),'pbest_residual_error_voxels':int(available.sum()),'pbest_error_coverage':good/int(available.sum()) if available.any() else float('nan'),'p0_s1_candidate_voxels':oldn,'candidate_intersection':int((mask&oldmask).sum()),'new_only':int((mask&~oldmask).sum()),'p0_only':int((oldmask&~mask).sum()),'gt_role':'offline_audit_only'})
 a.output.parent.mkdir(parents=True,exist_ok=True)
 with a.output.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 print(f'Offline candidate audit wrote {len(rows)} rows: {a.output}')
if __name__=='__main__':main()
