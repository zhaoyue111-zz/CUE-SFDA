#!/usr/bin/env python3
"""Build P3a-compatible padded reliability caches from frozen HCDC views."""
from __future__ import annotations
import argparse,hashlib,json,os,sys
from pathlib import Path
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/"src"));sys.path.insert(0,str(Path(__file__).parent))
from cue_sfda.engine.otsu_ema_self_training import otsu_threshold
from run_pointwise import components,entropy

CHOICES=("pe","pointwise_fg_dice","pointwise_classaware_dice","pointwise_symmetric_dice","local_fg_dice","local_classaware_dice","local_symmetric_dice")

def atomic_npz(path,**arrays):
    path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix(path.suffix+f".{os.getpid()}.tmp")
    with tmp.open("wb") as f:np.savez_compressed(f,**arrays)
    tmp.replace(path)

def sha256_file(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda:f.read(1024*1024),b""):h.update(block)
    return h.hexdigest()

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--metric",choices=CHOICES,required=True);ap.add_argument("--cache",type=Path,default=ROOT/"analysis/hierarchical_uncertainty/stage1_image_level/probabilities")
    ap.add_argument("--out",type=Path,required=True);ap.add_argument("--kernel-size",type=str,default="3");ap.add_argument("--epsilon",type=float,default=1e-6)
    ap.add_argument("--lambda-image",type=float,default=.2);ap.add_argument("--lambda-prompt",type=float,default=.6);ap.add_argument("--lambda-cross",type=float,default=.2)
    ap.add_argument("--pe-image-weight",type=float,default=.5);ap.add_argument("--pe-prompt-weight",type=float,default=.5)
    ap.add_argument("--confidence-beta",type=float,default=0.0);ap.add_argument("--gpu-id",type=int,default=0);ap.add_argument("--limit-cases",type=int);ap.add_argument("--resume",action="store_true");args=ap.parse_args()
    weights=np.array([args.lambda_image,args.lambda_prompt,args.lambda_cross]);
    if np.any(weights<0) or not np.isclose(weights.sum(),1):raise ValueError("lambda weights must be nonnegative and sum to 1")
    if not 0<=args.confidence_beta<=1:raise ValueError("confidence beta must be in [0,1]")
    kernels=tuple(int(value) for value in args.kernel_size.split(","))
    if len(kernels) not in (1,2) or any(k<1 or k%2==0 for k in kernels):raise ValueError("kernel-size must be odd K or odd FG,BG")
    if len(kernels)==2 and args.metric!="local_classaware_dice":raise ValueError("separate FG/BG kernels require local_classaware_dice")
    kernel_value=kernels[0] if len(kernels)==1 else list(kernels)
    if not np.isclose(args.pe_image_weight+args.pe_prompt_weight,1) or min(args.pe_image_weight,args.pe_prompt_weight)<0:raise ValueError("PE weights must be nonnegative and sum to one")
    device=torch.device(f"cuda:{args.gpu_id}" if torch.cuda.is_available() else "cpu");files=sorted(args.cache.glob("*.npz"));files=files[:args.limit_cases] if args.limit_cases else files
    rows=[];source_identities=[]
    for n,path in enumerate(files,1):
        target=args.out/f"{path.stem}.npz"
        input_fingerprint=sha256_file(path)
        with np.load(path,allow_pickle=False) as z:
            p=z["original"].astype(np.float32);p=p[0] if p.ndim==4 else p;iv=z["image_views"].astype(np.float32);pv=z["prompt_views"].astype(np.float32);meta=json.loads(str(z["metadata"].item()))
        source_identities.append(meta.get("model_checkpoint_sha256") or meta.get("model_checkpoint"))
        local_classaware=args.metric=="local_classaware_dice"
        contract={"metric":args.metric,"kernel_size":kernel_value if args.metric.startswith("local_") else 1,"epsilon":args.epsilon,"lambda_image":args.lambda_image,"lambda_prompt":args.lambda_prompt,"lambda_cross":args.lambda_cross,"pe_image_weight":args.pe_image_weight,"pe_prompt_weight":args.pe_prompt_weight,"confidence_beta":args.confidence_beta,"source_cache":str(path.resolve()),"input_probability_sha256":input_fingerprint,"checkpoint_source_identity":meta.get("model_checkpoint_sha256") or meta.get("model_checkpoint"),"roi_slicer":meta["roi_slicer"],"padded_shape":meta["padded_shape"],"value":"classwise Otsu reliable mask; uncertainty retained separately" if local_classaware else "continuous 1-uncertainty weight (legacy metric path)","gt_used":False}
        if target.is_file():
            with np.load(target,allow_pickle=False) as z:
                existing=json.loads(str(z["metadata"].item()))
                if existing.get("input_probability_sha256")!=input_fingerprint:
                    raise ValueError(f"Input probability fingerprint changed for {path.name}; use a new cache directory")
                if existing!=contract:raise ValueError(f"Existing training cache contract mismatch: {target}; use a new directory")
                if z["weight"].shape!=(1,*meta["padded_shape"]):raise ValueError(f"Existing training cache geometry mismatch: {target}")
            if args.resume:
                with np.load(target,allow_pickle=False) as z:
                    reliable=z["mask"].astype(bool,copy=False)
                    cached_uncertainty=z["uncertainty"].astype(np.float32,copy=False)
                roi_slicer=tuple(slice(int(a),int(b)) for a,b in meta["roi_slicer"])
                reliable_roi=reliable[0][roi_slicer]
                uncertainty_roi=cached_uncertainty[0][roi_slicer]
                foreground=p>=0.5
                rf=int((reliable_roi&foreground).sum());nf=int(foreground.sum());rb=int((reliable_roi&~foreground).sum());nb=int((~foreground).sum())
                tf,_=otsu_threshold(uncertainty_roi[foreground]) if local_classaware else (None,"not_applicable")
                tb,_=otsu_threshold(uncertainty_roi[~foreground]) if local_classaware else (None,"not_applicable")
                rows.append({"case_id":path.stem,"input_probability_sha256":input_fingerprint,"foreground_valid_voxels":nf,"foreground_reliable_voxels":rf,"foreground_reliable_rate":rf/max(nf,1),"foreground_otsu_threshold":tf,"background_valid_voxels":nb,"background_reliable_voxels":rb,"background_reliable_rate":rb/max(nb,1),"background_otsu_threshold":tb})
                continue
            raise FileExistsError(f"Training cache already exists: {target}; pass --resume to verify and skip")
        ti=torch.as_tensor(iv,device=device);tt=torch.as_tensor(pv,device=device);t0=torch.as_tensor(p,device=device)
        pe=args.pe_image_weight*entropy(ti.mean(0))+args.pe_prompt_weight*entropy(tt.mean(0))
        if args.metric=="pe":u=pe
        else:
            local=args.metric.startswith("local_");kind=args.metric.removeprefix("local_").removeprefix("pointwise_").removesuffix("_dice")
            kernel_arg=kernel_value if local else 1
            c=components(ti,tt,t0,kind,kernel_arg,args.epsilon,2);u=weights[0]*c["II"]+weights[1]*c["TT"]+weights[2]*c["IT"]
            if args.confidence_beta:u=(1-args.confidence_beta)*u+args.confidence_beta*pe
        roi=np.clip(u.detach().cpu().numpy(),0,1).astype(np.float32)
        foreground=p>=0.5;reliable=np.zeros_like(foreground);thresholds={}
        if local_classaware:
            for name,region in (("foreground",foreground),("background",~foreground)):
                threshold,status=otsu_threshold(roi[region])
                thresholds[name]={"threshold":threshold,"status":status,"voxels":int(region.sum())}
                if threshold is not None:reliable|=region&(roi<=threshold)
            weight=reliable.astype(np.float32)
        else:
            weight=np.clip(1.0-roi,0.0,1.0).astype(np.float32)
            reliable=weight>0
        padded=np.zeros((1,*meta["padded_shape"]),np.float32);padded_uncertainty=np.zeros((1,*meta["padded_shape"]),np.float32);sl=tuple(slice(int(a),int(b)) for a,b in meta["roi_slicer"]);padded[(0,*sl)]=weight;padded_uncertainty[(0,*sl)]=roi
        atomic_npz(target,weight=padded,mask=np.asarray(padded>0),uncertainty=padded_uncertainty,metadata=np.asarray(json.dumps(contract,sort_keys=True)))
        rf=int((reliable&foreground).sum());nf=int(foreground.sum());rb=int((reliable&~foreground).sum());nb=int((~foreground).sum())
        rows.append({"case_id":path.stem,"input_probability_sha256":input_fingerprint,"foreground_valid_voxels":nf,"foreground_reliable_voxels":rf,"foreground_reliable_rate":rf/max(nf,1),"foreground_otsu_threshold":thresholds["foreground"]["threshold"],"background_valid_voxels":nb,"background_reliable_voxels":rb,"background_reliable_rate":rb/max(nb,1),"background_otsu_threshold":thresholds["background"]["threshold"]});print(f"{n}/{len(files)} {path.stem}",flush=True)
    args.out.mkdir(parents=True,exist_ok=True)
    if rows:
        import pandas as pd;pd.DataFrame(rows).to_csv(args.out/"manifest.csv",index=False)
    source_manifest=args.cache.parent/"experiment_manifest.json"
    source_meta={}
    if files:
        with np.load(files[0],allow_pickle=False) as z:
            source_meta=json.loads(str(z["metadata"].item()))
    recorded_checkpoint=source_meta.get("model_checkpoint")
    source_path=(recorded_checkpoint.get("path", "") if isinstance(recorded_checkpoint,dict)
                 else recorded_checkpoint or "")
    source_model=Path(source_path)
    source_identity=source_meta.get("model_checkpoint_sha256") or source_meta.get("model_checkpoint")
    if source_identities and any(value!=source_identities[0] for value in source_identities):raise ValueError("Input probability cache mixes checkpoint source identities; use a clean cache directory")
    source_identity_digest=(source_meta.get("model_checkpoint_sha256") or hashlib.sha256(
        json.dumps(source_meta.get("model_checkpoint"),sort_keys=True,separators=(",",":")).encode()
    ).hexdigest())
    algorithm=("class_aware_local_sum" if args.metric=="local_classaware_dice" else args.metric)
    consistency=("(2*sum_N(p*q)+epsilon)/(sum_N(p^2+q^2)+epsilon), foreground branch on p0>=0.5; background branch on 1-p0"
                 if args.metric=="local_classaware_dice" else "HCDC consistency specified by metric; see metric and neighborhood fields")
    manifest={"algorithm":algorithm,"algorithm_version":"1.0",
        "consistency":consistency,
        "neighborhood_zyx":{"foreground":kernel_value[0] if isinstance(kernel_value,list) else kernel_value,
                            "background":kernel_value[1] if isinstance(kernel_value,list) else kernel_value},
        "epsilon":args.epsilon,"padding":"outside cropped ROI excluded; padded reliability is zero",
        "aggregation":{"image":args.lambda_image,"prompt":args.lambda_prompt,"cross":args.lambda_cross},
        "confidence_beta":args.confidence_beta,
        "source_checkpoint":str(source_model.resolve()) if str(source_model) and source_model.is_file() else str(source_model),
        "source_checkpoint_recorded_identity":source_identity,
        "source_probability_identity":source_identity_digest,
        "source_view_manifest_sha256":sha256_file(source_manifest) if source_manifest.is_file() else None,
        "source_cache":str(args.cache.resolve()),"case_count":len(files),"input_probability_fingerprints":{p.stem:sha256_file(p) for p in files},"gt_used":False}
    (args.out/"manifest.json").write_text(json.dumps(manifest,indent=2,sort_keys=True)+"\n")
    (args.out/"contract.json").write_text(json.dumps({"cases_requested":len(files),"algorithm_manifest":"manifest.json","parameters":vars(args)|{"cache":str(args.cache.resolve()),"out":str(args.out.resolve())}},indent=2,default=str)+"\n")
if __name__=="__main__":main()
