#!/usr/bin/env python3
"""One-pass post-hoc N1 cache quality audit; GT never feeds training."""
import argparse, csv, json, sys
from pathlib import Path
import numpy as np
from nnunetv2.imageio.nibabel_reader_writer import NibabelIOWithReorient
from nnunetv2.preprocessing.cropping.cropping import crop_to_nonzero

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from cue_sfda.data import load_split
from cue_sfda.method.dynamic_hard import reconstruct_cross_modal_consensus

def main():
 p=argparse.ArgumentParser(); p.add_argument('--cache',required=True); p.add_argument('--images',required=True); p.add_argument('--labels',required=True); p.add_argument('--out',required=True); a=p.parse_args()
 cases,_=load_split(a.images,Path(a.images).parent/'split.json')
 reader=NibabelIOWithReorient(); rows=[]; threshold=.5
 for case in cases:
  path=Path(a.cache)/'version_0000'/'cases'/f'{case.name}.npz'
  with np.load(path,allow_pickle=False) as d:
   payload={k:d[k] for k in d.files}
  geometry=json.loads(str(payload['geometry_json'].item()))
  if 'image_view_probabilities' in payload and 'prompt_view_probabilities' in payload:
   reconstructed, reliable_fg, reliable_bg = reconstruct_cross_modal_consensus(payload['image_view_probabilities'],payload['prompt_view_probabilities'])
   payload['reconstructed_probability']=reconstructed
   payload['reliable_foreground']=reliable_fg.astype(np.uint8)
   payload['reliable_background']=reliable_bg.astype(np.uint8)
   payload.pop('image_view_probabilities',None);payload.pop('prompt_view_probabilities',None)
   temp=path.with_suffix('.npz.tmp')
   with temp.open('wb') as f: np.savez_compressed(f,**payload)
   temp.replace(path)
  else:
   reconstructed=payload['reconstructed_probability']
  original=payload['joint_probability'][0]; recon=reconstructed[0]
  image,_=reader.read_images([str(case.image_path)])
  gt,_=reader.read_seg(str(Path(a.labels)/case.name))
  _,gt_crop,_=crop_to_nonzero(image,gt)
  bounds=geometry['roi_slicer']; sl=tuple(slice(int(b[0]),int(b[1])) for b in bounds)
  original=original[sl]>=threshold; reconstructed=recon[sl]>=threshold; gt=(gt_crop[0]==1)
  if original.shape!=gt.shape: raise ValueError(f'GT geometry mismatch {case.name}: {original.shape} vs {gt.shape}')
  def dice(x,y): return float(2*np.logical_and(x,y).sum()/max(int(x.sum()+y.sum()),1))
  added=reconstructed&~original; rows.append({'case':case.name,'original_dice':dice(original,gt),'reconstructed_dice':dice(reconstructed,gt),'original_voxels':int(original.sum()),'reconstructed_voxels':int(reconstructed.sum()),'added_voxels':int(added.sum()),'added_tp':int((added & gt).sum()),'added_fp':int((added & ~gt).sum()),'removed_voxels':int((original & ~reconstructed).sum()),'removed_fp':int((original & ~reconstructed & ~gt).sum()),'gt_voxels':int(gt.sum())})
 out=Path(a.out); out.mkdir(parents=True,exist_ok=True)
 with (out/'cache_quality_per_case.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 keys=['original_dice','reconstructed_dice','original_voxels','reconstructed_voxels','added_voxels','added_tp','added_fp','removed_voxels','removed_fp','gt_voxels']
 summary={k:float(np.mean([r[k] for r in rows])) for k in keys};summary['cases']=len(rows);summary['total_added_tp']=sum(r['added_tp'] for r in rows);summary['total_added_fp']=sum(r['added_fp'] for r in rows);summary['total_added_voxels']=sum(r['added_voxels'] for r in rows)
 (out/'cache_quality_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
 print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
