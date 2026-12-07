#!/usr/bin/env python3
"""Offline Train101 comparison against P0 in its fixed R0/UF0/UB0 regions."""
from __future__ import annotations
import argparse,csv,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'src'))
import numpy as np,torch,yaml
from nnunetv2.imageio.nibabel_reader_writer import NibabelIOWithReorient
from nnunetv2.preprocessing.cropping.cropping import crop_to_nonzero
from cue_sfda.config import load_config
from cue_sfda.data import load_split
from cue_sfda.evaluation import evaluate
from cue_sfda.modeling import build_runtime
from cue_sfda.modeling.lora import load_lora_state_dict
from cue_sfda.utils import configure_logging,seed_everything
from cue_sfda.engine.otsu_ema_self_training import _case_id

def write(path,rows):
 path.parent.mkdir(parents=True,exist_ok=True)
 with path.open('w',newline='',encoding='utf-8') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def main():
 p=argparse.ArgumentParser();p.add_argument('--config',type=Path,required=True);p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--source-views',type=Path,default=ROOT/'analysis/liver_n1/source_views/probabilities');p.add_argument('--source-masks',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--gpu-id',type=int,default=0);a=p.parse_args()
 c=load_config(a.config);c['experiment']['gpu_id']=a.gpu_id;torch.cuda.set_device(a.gpu_id);seed_everything(int(c['experiment']['seed']));out=a.output.resolve() if a.output.is_absolute() else (ROOT/a.output).resolve();logger=configure_logging(out);train,_=load_split(c['data']['image_dir'],c['data']['split_json']);runtime=build_runtime(c,out/'prompt_cache');payload=torch.load(a.checkpoint,map_location='cpu',weights_only=False);load_lora_state_dict(runtime.model,payload['student_lora_state']);ed=out/'evaluation';evaluate(c,runtime,train,c['liver_n1']['gt_path'],ed,logger,save_predictions=True)
 reader=NibabelIOWithReorient();case_rows=[];region_sums={name:{k:0 for k in ('voxels','before_errors','after_errors','recovered_errors','destroyed_correct')} for name in ('R0','UF0','UB0')}
 predroot=ed/'predictions';gtroot=Path(c['liver_n1']['gt_path'])
 for case in train:
  cid=_case_id(case.name)
  with np.load(a.source_views/f'{cid}.npz',allow_pickle=False) as z:p0=z['original'].astype(np.float32).squeeze();meta=json.loads(str(z['metadata'].item()))
  with np.load(a.source_masks/f'{cid}.npz',allow_pickle=False) as z:rpad=z['mask'].astype(bool,copy=False)[0];mmeta=json.loads(str(z['metadata'].item()))
  if meta.get('roi_slicer')!=mmeta.get('roi_slicer') or meta.get('padded_shape')!=mmeta.get('padded_shape'):raise ValueError(f'P0 geometry/mask mismatch: {case.name}')
  roi=tuple(slice(int(ab[0]),int(ab[1])) for ab in meta['roi_slicer']);r=rpad[roi];p0fg=p0>=.5;u=~r;regions={'R0':r,'UF0':u&p0fg,'UB0':u&~p0fg}
  image,_=reader.read_images([str(case.image_path)]);gt,_=reader.read_seg(str(gtroot/case.name));pred,_=reader.read_seg(str(predroot/case.name));_,_,box=crop_to_nonzero(image.astype(np.float32,copy=False),None);sl=tuple(slice(int(lo),int(hi)) for lo,hi in box);truth=np.squeeze(gt)[sl]==int(c['evaluation']['label_value']);pred=np.squeeze(pred)[sl]==int(c['evaluation']['label_value'])
  if truth.shape!=p0.shape or pred.shape!=p0.shape:raise ValueError(f'ROI alignment error for {case.name}: GT {truth.shape}, P0 {p0.shape}, pred {pred.shape}')
  before=p0fg
  for name,mask in regions.items():
   old_error=mask&(before!=truth);new_error=mask&(pred!=truth);recovered=old_error&~new_error;destroyed=mask&(before==truth)&(pred!=truth);s=region_sums[name];s['voxels']+=int(mask.sum());s['before_errors']+=int(old_error.sum());s['after_errors']+=int(new_error.sum());s['recovered_errors']+=int(recovered.sum());s['destroyed_correct']+=int(destroyed.sum())
   case_rows.append({'case_id':case.name,'region':name,'voxels':int(mask.sum()),'p0_errors':int(old_error.sum()),'best_errors':int(new_error.sum()),'p0_errors_corrected':int(recovered.sum()),'p0_correct_predictions_broken':int(destroyed.sum()),'net_error_change':int(new_error.sum()-old_error.sum())})
 write(out/'regional_per_case.csv',case_rows)
 summary=[]
 for region,s in region_sums.items():summary.append({'region':region,**s,'p0_error_rate':s['before_errors']/s['voxels'] if s['voxels'] else float('nan'),'best_error_rate':s['after_errors']/s['voxels'] if s['voxels'] else float('nan'),'net_error_change':s['after_errors']-s['before_errors'],'gt_role':'offline_diagnostic_only'})
 write(out/'regional_summary.csv',summary)
 print(f'Wrote fixed P0 region audit for {len(train)} Train cases: {out}')
if __name__=='__main__':main()
