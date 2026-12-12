#!/usr/bin/env python3
"""Re-evaluate reused U1-U3 maps on protocol's expanded regions and candidate denominators."""
from __future__ import annotations
import argparse,json,os,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];SCRIPT=ROOT/'scripts/hierarchical_dice_self_training/evaluate_existing_local.py'
sys.path.insert(0,str(ROOT/'scripts/hierarchical_cross_modal_dice'))
import numpy as np,pandas as pd,torch
from nnunetv2.imageio.nibabel_reader_writer import NibabelIOWithReorient
from nnunetv2.preprocessing.cropping.cropping import crop_to_nonzero
from run_pointwise import components,entropy,evaluate_map,region_audit,weight_name
from cue_sfda.data import CaseRecord,TargetVolumeStore
from cue_sfda.engine.otsu_ema_self_training import otsu_threshold
CACHE=ROOT/'analysis/hierarchical_uncertainty/stage1_image_level/probabilities';OUT=ROOT/'analysis/hierarchical_dice_self_training'
KERNELS={'U1':(1,1),'U2':(3,3),'U3':(5,5),'U4':(3,5),'U5':(3,7),'U6':(1,5)}

def worker(args):
 device=torch.device(f'cuda:{args.gpu_id}' if torch.cuda.is_available() else 'cpu');reader=NibabelIOWithReorient();store=TargetVolumeStore((192,192,192),cache_size=1);files=sorted(CACHE.glob('*.npz'));files=files[:args.limit_cases] if args.limit_cases else files;files=[p for i,p in enumerate(files) if i%args.world==args.rank]
 for path in files:
  dest=OUT/'reused_kernel_evaluation'/args.config/path.stem;dest.mkdir(parents=True,exist_ok=True)
  if (dest/'complete.json').is_file() and (dest/'patch_gate.csv').is_file() and (dest/'reliability_coverage.csv').is_file():continue
  with np.load(path,allow_pickle=False) as z:
   p=z['original'].astype(np.float32);p=p[0] if p.ndim==4 else p;ivn=z['image_views'].astype(np.float32);pvn=z['prompt_views'].astype(np.float32);meta=json.loads(str(z['metadata'].item()))
  image,_=reader.read_images([str(args.image_dir/f'{path.stem}.nii.gz')]);gt,_=reader.read_seg(str(args.gt_dir/f'{path.stem}.nii.gz'));gt=gt[0] if gt.ndim==4 else gt;_,_,bbox=crop_to_nonzero(image,None);sl=tuple(slice(int(x[0]),int(x[1])) for x in bbox);gt=gt[sl]>0
  pred=p>=.5;union=pred|(ivn>=.5).any(0)|(pvn>=.5).any(0);regions={'Full_valid':np.ones_like(pred),'Multi_view_union':union,'Prediction_foreground':pred,'Prediction_background':~pred,'Union_prediction_background':union&~pred,'Union_outside_prediction':~union}
  tp=pred&gt;tn=(~pred)&(~gt);fp=pred&(~gt);fn=(~pred)&gt
  iv=torch.as_tensor(ivn,device=device);pv=torch.as_tensor(pvn,device=device);p0=torch.as_tensor(p,device=device);k=KERNELS[args.config]
  c=components(iv,pv,p0,'classaware',k,1e-6,2);u=(.2*c['II']+.8*c['TT']).cpu().numpy().astype(np.float32)
  upe=(.2*entropy(iv.mean(0))+.8*entropy(pv.mean(0))).cpu().numpy().astype(np.float32)
  ueq=(.5*entropy(iv.mean(0))+.5*entropy(pv.mean(0))).cpu().numpy().astype(np.float32)
  metrics=[];stats=[];coverage=[];reliability_rows=[]
  for metric,variant,arr in [('H_classaware',weight_name((.2,.8,0)),u),('PE',weight_name((.2,.8,0)),upe),('PE','Equal',ueq)]:
   m,s,cov=evaluate_map(path.stem,metric,variant,arr,regions,tp,tn,fp,fn);metrics+=m;stats+=s;coverage+=cov
  regions_a=[region_audit(path.stem,'H_classaware',weight_name((.2,.8,0)),u,pred,gt,pvn,ivn),region_audit(path.stem,'PE',weight_name((.2,.8,0)),upe,pred,gt,pvn,ivn),region_audit(path.stem,'PE','Equal',ueq,pred,gt,pvn,ivn)]
  correctness=(pred==gt).ravel();tp_mask=(pred&gt).ravel();total_tp=int(tp_mask.sum())
  for metric,variant,arr in [('H_classaware',weight_name((.2,.8,0)),u),('PE',weight_name((.2,.8,0)),upe),('PE','Equal',ueq)]:
   order=np.argsort(arr.ravel(),kind='stable');flat=arr.size
   for retained in np.arange(.1,1.01,.1):
    count=max(1,int(np.ceil(flat*retained)));keep=order[:count]
    reliability_rows.append({'case_id':path.stem,'metric':metric,'variant':variant,'retained_fraction':float(retained),'retained_voxels':count,'correctness':float(correctness[keep].mean()),'retained_tp_voxels':int(tp_mask[keep].sum()),'total_tp_voxels':total_tp,'tp_retention':float(tp_mask[keep].sum()/total_tp) if total_tp else np.nan,'case_has_true_positive':bool(total_tp)})
  case=CaseRecord(name=f'{path.stem}.nii.gz',image_path=args.image_dir/f'{path.stem}.nii.gz');volume,slicers,geometry=store.sliding_window_with_geometry(case,.5)
  if list(geometry['padded_shape'])!=list(meta['padded_shape']) or [[int(s.start),int(s.stop)] for s in geometry['roi_slicer']]!=meta['roi_slicer']:raise ValueError(f'Patch gate/source cache geometry mismatch for {path.stem}')
  patch_rows=[]
  for metric,arr in [('H_classaware_2_8',u),('PE_Equal',ueq),('PE_2_8',upe)]:
   reliable=np.zeros_like(pred)
   for region in (pred,~pred):
    threshold,_=otsu_threshold(arr[region])
    if threshold is not None:reliable|=region&(arr<=threshold)
   padded_p=np.zeros(meta['padded_shape'],bool);padded_r=np.zeros(meta['padded_shape'],bool);roi=tuple(slice(int(a),int(b)) for a,b in meta['roi_slicer']);padded_p[roi]=pred;padded_r[roi]=reliable
   raw=passed=0
   for slicer in slicers:
    raw_count=int(padded_p[slicer].sum());reliable_count=int((padded_p[slicer]&padded_r[slicer]).sum());raw+=raw_count>=8;passed+=(raw_count>=8 and reliable_count>=8)
   patch_rows.append({'case_id':path.stem,'metric':metric,'patches':len(slicers),'raw_prediction_gate_pass':raw,'reliable_foreground_gate_pass':passed,'raw_gate_pass_fraction':raw/max(len(slicers),1),'reliable_gate_pass_fraction':passed/max(len(slicers),1),'gate':'source P0 approximation; teacher predictions may change during training'})
  pd.DataFrame(metrics).to_csv(dest/'pixel_metrics.csv',index=False);pd.DataFrame(stats).to_csv(dest/'region_statistics.csv',index=False);pd.DataFrame(coverage).to_csv(dest/'error_coverage.csv',index=False);pd.DataFrame(regions_a).to_csv(dest/'region_audit.csv',index=False);pd.DataFrame(patch_rows).to_csv(dest/'patch_gate.csv',index=False);pd.DataFrame(reliability_rows).to_csv(dest/'reliability_coverage.csv',index=False);(dest/'complete.json').write_text('{"complete":true}\n')
  print(args.config,args.rank,path.stem,flush=True)

def merge(args):
 roots=sorted((OUT/'reused_kernel_evaluation'/args.config).glob('*/complete.json'));dirs=[p.parent for p in roots]
 if len(dirs)!=101:raise RuntimeError(f'{args.config}: expected 101 completed cases, got {len(dirs)}')
 mappings=[('pixel_metrics.csv','pixel_level_per_case.csv'),('region_statistics.csv','region_uncertainty_statistics.csv'),('error_coverage.csv','error_coverage.csv'),('region_audit.csv','region_quality_per_case.csv'),('patch_gate.csv','patch_gate_per_case.csv')]
 if all((d/'reliability_coverage.csv').is_file() for d in dirs):mappings.append(('reliability_coverage.csv','reliability_coverage_per_case.csv'))
 for src,destname in mappings:
  frames=[pd.read_csv(d/src,dtype={'case_id':str}) for d in dirs];merged=pd.concat(frames,ignore_index=True);merged.to_csv(OUT/'reused_kernel_evaluation'/args.config/destname,index=False)
  if src=='patch_gate.csv':merged.groupby('metric',as_index=False).agg(cases=('case_id','nunique'),patches=('patches','sum'),raw_prediction_gate_pass=('raw_prediction_gate_pass','sum'),reliable_foreground_gate_pass=('reliable_foreground_gate_pass','sum'),raw_gate_pass_fraction=('raw_gate_pass_fraction','mean'),reliable_gate_pass_fraction=('reliable_gate_pass_fraction','mean')).to_csv(OUT/'reused_kernel_evaluation'/args.config/'patch_gate_summary.csv',index=False)

if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--worker',action='store_true');ap.add_argument('--config',choices=KERNELS);ap.add_argument('--gpu-id',type=int,default=0);ap.add_argument('--rank',type=int,default=0);ap.add_argument('--world',type=int,default=1);ap.add_argument('--image-dir',type=Path,default=Path('/data/hilab/datasets/WCH_MRI145/DWI/images'));ap.add_argument('--gt-dir',type=Path,default=Path('/data/hilab/datasets/WCH_MRI145/DWI/labels'));ap.add_argument('--devices',type=int,nargs='+',default=[0,1]);ap.add_argument('--limit-cases',type=int);a=ap.parse_args()
 if a.worker:worker(a)
 else:
  ps=[]
  for rank,gpu in enumerate(a.devices):
   cmd=[sys.executable,str(SCRIPT),'--worker','--config',a.config,'--gpu-id',str(gpu),'--rank',str(rank),'--world',str(len(a.devices))]
   if a.limit_cases:cmd+=['--limit-cases',str(a.limit_cases)]
   ps.append(subprocess.Popen(cmd,cwd=ROOT,env={**os.environ,'PYTHONPATH':str(ROOT/'src')}))
  codes=[p.wait() for p in ps]
  if any(codes):raise SystemExit(codes)
  merge(a)
