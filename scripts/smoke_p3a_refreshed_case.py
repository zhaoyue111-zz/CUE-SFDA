#!/usr/bin/env python3
"""Optional one-case real-data cache smoke check; never run by the unit suite."""
from __future__ import annotations
import argparse,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/"src"),str(ROOT/"scripts")]
import numpy as np,torch,yaml
from cue_sfda.data import TargetVolumeStore,load_split
from cue_sfda.engine.otsu_ema_self_training import _case_id
from cue_sfda.engine.p3a_refreshed_supervision import PROMPTS,pe300,refreshed_regions
from cue_sfda.method.augmentations import StrongViewGenerator
from cue_sfda.modeling import build_runtime,load_prompt_embedding
from cue_sfda.modeling.lora import load_lora_state_dict
from run_image_level_benchmark import predict_group

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--config',type=Path,default=ROOT/'configs/p3a_stage2_s1.yaml');ap.add_argument('--checkpoint',type=Path,default=ROOT/'outputs/ema_self_training/P3a/checkpoints/iteration_000300.pt');ap.add_argument('--case-id',required=True);ap.add_argument('--gpu-id',type=int,default=0);a=ap.parse_args()
 cfg=yaml.safe_load(a.config.read_text());cfg['experiment']['gpu_id']=a.gpu_id;torch.cuda.set_device(a.gpu_id)
 train,_=load_split(cfg['data']['image_dir'],cfg['data']['split_json']);case=next((c for c in train if _case_id(c.name)==a.case_id),None)
 if case is None:raise ValueError(f'{a.case_id} is not a Train101 case')
 prompt_cache=ROOT/'analysis/p3a_single_augmentation_20261201/benchmark/prompt_cache_fp16';runtime=build_runtime(cfg,prompt_cache);payload=torch.load(a.checkpoint,map_location='cpu',weights_only=False);load_lora_state_dict(runtime.model,payload['student_lora_state'])
 for p in runtime.model.parameters():p.requires_grad_(False)
 runtime.model.eval();emb=[runtime.embedding]+[load_prompt_embedding(cfg,p,prompt_cache,runtime.device) for p in PROMPTS[1:]]
 store=TargetVolumeStore(tuple(cfg['data']['patch_size']),cache_size=1);volume,slicers,geometry=store.sliding_window_with_geometry(case,float(cfg['train']['tile_step_size']));amp=bool(cfg['model'].get('amp',True))
 seed=int(cfg['experiment']['seed']);views=StrongViewGenerator(cfg['method'],seed)
 p=predict_group(runtime,store,volume,slicers,geometry,emb[0],amp,disable_lora=False)[0]
 iv=predict_group(runtime,store,volume,slicers,geometry,emb[0],amp,views=views,view_count=10,disable_lora=False)
 pv=np.concatenate([predict_group(runtime,store,volume,slicers,geometry,e,amp,disable_lora=False) for e in emb],axis=0)
 pe=pe300(iv,pv);regions=refreshed_regions(p,pe,np.ones_like(p,bool))
 assert p.shape==tuple(geometry['roi_shape']) and iv.shape==(10,*p.shape) and pv.shape==(4,*p.shape)
 print(json.dumps({'case_id':case.name,'lora_enabled':True,'checkpoint_iteration':payload.get('iteration'),'patches':len(slicers),'roi_shape':list(p.shape),'p300_foreground':int((p>=.5).sum()),'pe_range':[float(pe.min()),float(pe.max())],'reliable':int(regions['reliable'].sum()),'uncertain':int(regions['uncertain'].sum()),'geometry':{'roi_slicer':[[int(s.start or 0),int(s.stop)] for s in geometry['roi_slicer']],'spacing':list(geometry['spacing'])}},indent=2))
if __name__=='__main__':main()
