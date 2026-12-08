#!/usr/bin/env python3
"""Create the fixed 59/42 evaluation-only routing partition from Liver P0 uncertainty."""
import argparse,csv,json
from pathlib import Path
import numpy as np
import sys
ROOT=Path(__file__).resolve().parents[2]
if str(ROOT/'src') not in sys.path:
 sys.path.insert(0,str(ROOT/'src'))
from cue_sfda.data import load_split
def main():
 p=argparse.ArgumentParser();p.add_argument('--config',type=Path,default=ROOT/'configs/liver_n1/base.yaml');p.add_argument('--probability-dir',type=Path,default=ROOT/'analysis/liver_n1/source_views/probabilities');p.add_argument('--output',type=Path,default=ROOT/'analysis/liver_n1/source_views/high_low_partition.csv');a=p.parse_args()
 import yaml
 c=yaml.safe_load(a.config.read_text());train,_=load_split(c['data']['image_dir'],c['data']['split_json']);
 if len(train)!=101:raise ValueError('Expected Train101')
 rows=[]
 for case in sorted(train,key=lambda x:x.name):
  cid=case.name[:-7] if case.name.endswith('.nii.gz') else Path(case.name).stem
  with np.load(a.probability_dir/f'{cid}.npz',allow_pickle=False) as z:
   iv=z['image_views'].astype(np.float32);pv=z['prompt_views'].astype(np.float32);original=z['original'].astype(np.float32)
  def h(x):
   x=np.clip(x,1e-6,1-1e-6);return -(x*np.log2(x)+(1-x)*np.log2(1-x))
  confidence=1.-float(.5*h(iv.mean(0)).mean()+.5*h(pv.mean(0)).mean())
  rows.append({'case_id':case.name,'confidence':confidence,'empty_prediction':not bool(np.any(original>=.5))})
 nonempty=sum(not r['empty_prediction'] for r in rows)
 if nonempty<59:raise ValueError(f'Gated High59 partition requires at least 59 nonempty source predictions, found {nonempty}')
 rows.sort(key=lambda x:(x['empty_prediction'],-x['confidence'],x['case_id']))
 out=[]
 for rank,r in enumerate(rows,1):out.append({'case_id':r['case_id'],'assigned_branch':'high' if rank<=59 else 'low','metric':'I1_Pairwise_Hard','gating':'gated','alpha':'0.6','top59_all101':str(rank<=59).lower(),'rank_all101':rank,'confidence':r['confidence'],'empty_prediction':str(r['empty_prediction']).lower()})
 a.output.parent.mkdir(parents=True,exist_ok=True)
 with a.output.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(out[0]));w.writeheader();w.writerows(out)
 print(json.dumps({'cases':len(out),'high':59,'low':42,'evaluation_only':True,'output':str(a.output.resolve())},indent=2))
if __name__=='__main__':main()
