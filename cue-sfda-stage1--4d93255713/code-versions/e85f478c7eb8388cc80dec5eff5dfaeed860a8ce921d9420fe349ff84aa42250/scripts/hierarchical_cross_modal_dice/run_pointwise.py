#!/usr/bin/env python3
"""Resumable HCDC point-wise/local offline evaluation on frozen Train101 caches."""
from __future__ import annotations
import argparse, csv, json, os, resource, shutil, subprocess, sys, time
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from nnunetv2.imageio.nibabel_reader_writer import NibabelIOWithReorient
from nnunetv2.preprocessing.cropping.cropping import crop_to_nonzero

ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/"src"))
from cue_sfda.engine.otsu_ema_self_training import otsu_threshold
from cue_sfda.benchmark.metrics import hard_dice

DEFAULT_CACHE=ROOT/"analysis/hierarchical_uncertainty/stage1_image_level/probabilities"
DEFAULT_OUT=ROOT/"analysis/hierarchical_cross_modal_dice/pointwise"
WEIGHTS=[(1,0,0),(0.8,0.2,0),(0.6,0.4,0),(0.5,0.5,0),(0.4,0.6,0),(0.2,0.8,0),(0,1,0),
         (1/3,1/3,1/3),(0.4,0.4,0.2),(0.3,0.3,0.4),(0.2,0.4,0.4),(0.2,0.6,0.2),(0,0,1)]
TOPS=(1,5,10,20);BINS=4096

def weight_name(w):return f"I{w[0]:.6g}_T{w[1]:.6g}_C{w[2]:.6g}"
def atomic_csv(path,rows):
    if not rows:return
    path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix(path.suffix+f".{os.getpid()}.tmp")
    pd.DataFrame(rows).to_csv(tmp,index=False);tmp.replace(path)

def pair_indices(ki,kt,device):
    ii=list(combinations(range(ki),2));tt=list(combinations(range(kt),2));it=[(i,j) for i in range(ki) for j in range(kt)]
    return {"II":(torch.tensor([x[0] for x in ii],device=device),torch.tensor([x[1] for x in ii],device=device)),
            "TT":(torch.tensor([x[0] for x in tt],device=device),torch.tensor([x[1] for x in tt],device=device)),
            "IT":(torch.tensor([x[0] for x in it],device=device),torch.tensor([x[1] for x in it],device=device))}

def hard_component(left,right=None):
    lv=(left>=.5).float();kl=lv.shape[0]
    if right is None:
        k=lv.sum(0);return (2*k*(kl-k)/(kl*(kl-1))).float()
    rv=(right>=.5).float();kr=rv.shape[0];a=lv.sum(0);b=rv.sum(0)
    return ((a*(kr-b)+(kl-a)*b)/(kl*kr)).float()

def soft_component(left,right,indices,kind,original,kernel,epsilon,batch=4):
    total=torch.zeros_like(original,dtype=torch.float32);ia,ib=indices;n=len(ia)
    for start in range(0,n,batch):
        a=left[ia[start:start+batch]];b=right[ib[start:start+batch]]
        if kind=="classaware":
            k_fg,k_bg=(kernel,kernel) if isinstance(kernel,int) else kernel
            ba,bb=1-a,1-b
            def local_sum(values,k):
                if k==1:return values
                return F.avg_pool3d(values[:,None],k,1,k//2,count_include_pad=True)[:,0]*float(k**3)
            fg_prod=local_sum(a*b,k_fg);fg_den=local_sum(a*a+b*b,k_fg)
            bg_prod=local_sum(ba*bb,k_bg);bg_den=local_sum(ba*ba+bb*bb,k_bg)
            fg_c=(2*fg_prod+epsilon)/(fg_den+epsilon);bg_c=(2*bg_prod+epsilon)/(bg_den+epsilon)
            consistency=torch.where(original>=.5,fg_c,bg_c)
            total+=(1-consistency).sum(0)
            continue
        if kind=="symmetric":
            prod=a*b+(1-a)*(1-b);den=a*a+b*b+(1-a)**2+(1-b)**2
        else:prod=a*b;den=a*a+b*b
        if kernel>1:
            # Restore true LocalSum before adding epsilon.  Using averages is
            # ratio-equivalent only at epsilon=0 and would otherwise make the
            # effective smoothing depend on window support.
            scale=float(kernel**3)
            prod=F.avg_pool3d(prod[:,None],kernel,1,kernel//2,count_include_pad=True)[:,0]*scale
            den=F.avg_pool3d(den[:,None],kernel,1,kernel//2,count_include_pad=True)[:,0]*scale
        consistency=(2*prod+epsilon)/(den+epsilon)
        total+=(1-consistency).sum(0)
    return torch.clamp(total/n,0,1)

def components(iv,pv,original,kind,kernel,epsilon,batch):
    if kind=="hard":return {"II":hard_component(iv),"TT":hard_component(pv),"IT":hard_component(iv,pv)}
    inds=pair_indices(len(iv),len(pv),iv.device)
    return {"II":soft_component(iv,iv,inds["II"],kind,original,kernel,epsilon,batch),
            "TT":soft_component(pv,pv,inds["TT"],kind,original,kernel,epsilon,batch),
            "IT":soft_component(iv,pv,inds["IT"],kind,original,kernel,epsilon,batch)}

def entropy(mean):
    p=mean.clamp(1e-7,1-1e-7);return -(p*torch.log2(p)+(1-p)*torch.log2(1-p))

def hist_metric(scores,labels,lo=0.,hi=1.):
    n=len(labels);pos=int(labels.sum());neg=n-pos
    if not n:return np.nan,np.nan,"empty_region"
    scaled=np.floor((np.clip(scores,lo,hi)-lo)/(hi-lo)*BINS).astype(np.int32);scaled=np.clip(scaled,0,BINS-1)
    ph=np.bincount(scaled[labels],minlength=BINS).astype(float);th=np.bincount(scaled,minlength=BINS).astype(float);nh=th-ph
    auc=np.nan if not(pos and neg) else float(np.sum(ph*(np.cumsum(nh)-nh+.5*nh))/(pos*neg))
    if pos:
        pd=ph[::-1];td=th[::-1];ap=float(np.sum((pd/pos)*(np.cumsum(pd)/np.maximum(np.cumsum(td),1))))
    else:ap=np.nan
    return auc,ap,"" if pos and neg else ("no_positive" if not pos else "no_negative")

def top_mask(scores,percent):
    n=scores.size;k=max(1,int(np.ceil(n*percent/100))) if n else 0;result=np.zeros(n,bool)
    if not k:return result
    threshold=np.partition(scores,n-k)[n-k];result=scores>threshold;need=k-int(result.sum())
    if need:result[np.flatnonzero(scores==threshold)[:need]]=True
    return result

def evaluate_map(cid,metric,variant,u,regions,tp,tn,fp,fn):
    rows=[];stats=[];coverage=[];errors={"Error":fp|fn,"FP":fp,"FN":fn}
    for region_name,region in regions.items():
        scores=u[region].astype(np.float32,copy=False)
        for target,labelmap in errors.items():
            labels=labelmap[region];auc,ap,reason=hist_metric(scores,labels)
            rows.append({"case_id":cid,"metric":metric,"variant":variant,"region":region_name,"target":target,
                         "n_voxels":len(scores),"positive_voxels":int(labels.sum()),"AUROC":auc,"AUPRC":ap,
                         "undefined_reason":reason,"mean_uncertainty":float(scores.mean()) if len(scores) else np.nan})
        tops={p:top_mask(scores,p) for p in TOPS}
        for name,mask in (("TP",tp),("TN",tn),("FP",fp),("FN",fn)):
            values=u[region&mask];stats.append({"case_id":cid,"metric":metric,"variant":variant,"region":region_name,
               "confusion":name,"voxels":values.size,"mean_uncertainty":float(values.mean()) if values.size else np.nan})
        for pct,t in tops.items():
            for name,mask in (("FP",fp),("FN",fn)):
                denom=int((region&mask).sum());num=int((t&mask[region]).sum())
                coverage.append({"case_id":cid,"metric":metric,"variant":variant,"region":region_name,"top_percent":pct,
                                 "error_type":name,"error_voxels":denom,"selected_error_voxels":num,
                                 "coverage":num/denom if denom else np.nan,"undefined_reason":"" if denom else f"no_{name}"})
    return rows,stats,coverage

def region_audit(cid,metric,variant,u,pred,gt,prompt_views,image_views=None):
    valid=np.ones(pred.shape,bool);reliable=np.zeros_like(valid);details={}
    for name,region in (("foreground",pred),("background",~pred)):
        threshold,status=otsu_threshold(u[region]);selected=region&(u<=threshold) if threshold is not None else np.zeros_like(valid)
        reliable|=selected;details[name]=(threshold,status)
    uf=(~reliable)&pred;ub=(~reliable)&(~pred);tp=pred&gt;tn=(~pred)&(~gt);fp=pred&(~gt);fn=(~pred)&gt
    # N1 direction consensus, using alternate prompts only and the exact >=2 rule.
    alt=prompt_views[1:]>=.5;fn_cand=ub&(alt.sum(0)>=2);fp_cand=uf&((~alt).sum(0)>=2)
    union=pred|(prompt_views>=.5).any(0)
    if image_views is not None:union|=(image_views>=.5).any(0)
    total_fn=int(fn.sum());outside_fn=int((fn&~union).sum())
    return {"case_id":cid,"metric":metric,"variant":variant,"valid_voxels":valid.size,"reliable_voxels":int(reliable.sum()),
      "reliable_fraction":float(reliable.mean()),"reliable_accuracy":float(((pred==gt)&reliable).sum()/max(int(reliable.sum()),1)),
      "reliable_fg_accuracy":float((tp&reliable).sum()/max(int((pred&reliable).sum()),1)),
      "reliable_bg_accuracy":float((tn&reliable).sum()/max(int(((~pred)&reliable).sum()),1)),
      "reliable_tp":int((tp&reliable).sum()),"tp_retention":float((tp&reliable).sum()/max(int(tp.sum()),1)),
      "reliable_fp":int((fp&reliable).sum()),"reliable_fn":int((fn&reliable).sum()),
      "uf_error_enrichment":float((fp&uf).sum()/max(int(uf.sum()),1)),"ub_error_enrichment":float((fn&ub).sum()/max(int(ub.sum()),1)),
      "fp_to_uf_coverage":float((fp&uf).sum()/max(int(fp.sum()),1)),"fn_to_ub_coverage":float((fn&ub).sum()/max(int(fn.sum()),1)),
      "fp_in_uf":int((fp&uf).sum()),"fn_in_ub":int((fn&ub).sum()),"total_tp":int(tp.sum()),"total_fp":int(fp.sum()),"total_fn":int(fn.sum()),
      "tp_in_uf":int((tp&uf).sum()),"tn_in_ub":int((tn&ub).sum()),
      "fn_candidates":int(fn_cand.sum()),"fn_candidate_true":int((fn_cand&fn).sum()),"fn_candidate_precision":float((fn_cand&fn).sum()/max(int(fn_cand.sum()),1)),
      "fn_candidate_coverage":float((fn_cand&fn).sum()/max(int(fn.sum()),1)),"fp_candidates":int(fp_cand.sum()),
      "fp_candidate_true":int((fp_cand&fp).sum()),"fp_candidate_precision":float((fp_cand&fp).sum()/max(int(fp_cand.sum()),1)),
      "fp_candidate_coverage":float((fp_cand&fp).sum()/max(int(fp.sum()),1)),
      "fn_voxels":total_fn,"fn_outside_union_voxels":outside_fn,"fn_outside_union_fraction":float(outside_fn/max(total_fn,1)),
      "fn_candidate_cases_denominator":int(fn_cand.sum()>0),"fp_candidate_cases_denominator":int(fp_cand.sum()>0),
      "foreground_otsu":details["foreground"][0],"background_otsu":details["background"][0]}

def global_components(views_l,kind,original,views_r=None,epsilon=1e-6):
    right=views_l if views_r is None else views_r;pairs=list(combinations(range(len(views_l)),2)) if views_r is None else [(i,j) for i in range(len(views_l)) for j in range(len(views_r))]
    scores=[];fg=original>=.5
    for i,j in pairs:
        a=views_l[i].astype(np.float64);b=right[j].astype(np.float64)
        if kind=="hard":
            aa=a>=.5;bb=b>=.5;den=aa.sum()+bb.sum();scores.append(1. if den==0 else 2*(aa&bb).sum()/den);continue
        if kind=="classaware":a=np.where(fg,a,1-a);b=np.where(fg,b,1-b)
        if kind=="symmetric":num=2*np.sum(a*b+(1-a)*(1-b))+epsilon;den=np.sum(a*a+b*b+(1-a)**2+(1-b)**2)+epsilon
        else:num=2*np.sum(a*b)+epsilon;den=np.sum(a*a+b*b)+epsilon
        scores.append(num/den if den else 1.)
    return 1-float(np.mean(scores))

def process_case(path,args,device,reader):
    start=time.perf_counter();cid=path.stem
    with np.load(path,allow_pickle=False) as z:
        original=z["original"].astype(np.float32);original=original[0] if original.ndim==4 else original
        iv_np=z["image_views"].astype(np.float32);pv_np=z["prompt_views"].astype(np.float32);metadata=json.loads(str(z["metadata"].item()))
    image,_=reader.read_images([str(args.image_dir/f"{cid}.nii.gz")]);gt_raw,_=reader.read_seg(str(args.gt_dir/f"{cid}.nii.gz"));gt_raw=gt_raw[0] if gt_raw.ndim==4 else gt_raw
    _,_,bbox=crop_to_nonzero(image,None);sl=tuple(slice(int(x[0]),int(x[1])) for x in bbox);gt=gt_raw[sl]>0
    if gt.shape!=original.shape:raise ValueError(f"GT/cache mismatch {cid}: {gt.shape} {original.shape}")
    pred=original>=.5;union=pred|(iv_np>=.5).any(0)|(pv_np>=.5).any(0);regions={"Full_valid":np.ones_like(pred),"Multi_view_union":union,"Prediction_foreground":pred,"Prediction_background":~pred,"Union_prediction_background":union&~pred,"Union_outside_prediction":~union}
    tp=pred&gt;tn=(~pred)&(~gt);fp=pred&(~gt);fn=(~pred)&gt
    iv=torch.as_tensor(iv_np,device=device);pv=torch.as_tensor(pv_np,device=device);p0=torch.as_tensor(original,device=device)
    kinds=["hard","fg","classaware","symmetric"];component_maps={}
    for kind in kinds:
        kernel=args.kernel_size if kind=="classaware" else (1 if isinstance(args.kernel_size,tuple) else args.kernel_size)
        component_maps[kind]=components(iv,pv,p0,kind,kernel,args.epsilon,args.pair_batch)
    pe_maps={"II":entropy(iv.mean(0)),"TT":entropy(pv.mean(0))};pe_maps["IT"]=torch.abs(iv.mean(0)-pv.mean(0))
    metric_rows=[];stat_rows=[];coverage_rows=[];region_rows=[];image_rows=[]
    for kind in kinds:
        # Experiment A: image, prompt, equal non-cross.
        variants=[("Image-only",(1,0,0)),("Prompt-only",(0,1,0)),("Equal",(.5,.5,0))]
        # Experiment B for three continuous Dice metrics.
        if kind!="hard":variants += [(weight_name(w),w) for w in WEIGHTS if w not in ((1,0,0),(0,1,0),(.5,.5,0))]
        gc={"II":global_components(iv_np,kind,original,epsilon=args.epsilon),"TT":global_components(pv_np,kind,original,epsilon=args.epsilon),"IT":global_components(iv_np,kind,original,pv_np,args.epsilon)}
        for variant,w in variants:
            u=(w[0]*component_maps[kind]["II"]+w[1]*component_maps[kind]["TT"]+w[2]*component_maps[kind]["IT"]).detach().cpu().numpy().astype(np.float32)
            a,b,c=evaluate_map(cid,"H_"+kind,variant,u,regions,tp,tn,fp,fn);metric_rows+=a;stat_rows+=b;coverage_rows+=c
            image_rows.append({"case_id":cid,"metric":"H_"+kind,"variant":variant,"lambda_image":w[0],"lambda_prompt":w[1],"lambda_cross":w[2],
                               "uncertainty":w[0]*gc["II"]+w[1]*gc["TT"]+w[2]*gc["IT"],"dice":hard_dice(pred,gt),
                               "prediction_voxels":int(pred.sum()),"gt_voxels":int(gt.sum())})
            if (kind,variant) in {("classaware","Equal"),("classaware",weight_name((.2,.8,0))),("classaware",weight_name((.2,.4,.4))),("symmetric","Equal"),("symmetric",weight_name((.2,.4,.4)))}:
                region_rows.append(region_audit(cid,"H_"+kind,variant,u,pred,gt,pv_np,iv_np))
    for variant,w in (("Image-only",(1,0,0)),("Prompt-only",(0,1,0)),("Equal",(.5,.5,0)),(weight_name((.2,.8,0)),(.2,.8,0))):
        u=(w[0]*pe_maps["II"]+w[1]*pe_maps["TT"]).detach().cpu().numpy().astype(np.float32)
        a,b,c=evaluate_map(cid,"PE",variant,u,regions,tp,tn,fp,fn);metric_rows+=a;stat_rows+=b;coverage_rows+=c
        if variant in {"Equal",weight_name((.2,.8,0))}:region_rows.append(region_audit(cid,"PE",variant,u,pred,gt,pv_np,iv_np))
    elapsed=time.perf_counter()-start
    runtime={"case_id":cid,"kernel_size":json.dumps(args.kernel_size),"seconds":elapsed,"roi_voxels":original.size,"roi_shape":json.dumps(original.shape),
             "spacing":json.dumps(metadata["spacing"]),"peak_gpu_bytes":torch.cuda.max_memory_allocated(device),"max_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
    return metric_rows,stat_rows,coverage_rows,region_rows,image_rows,runtime

def worker(args):
    device=torch.device(f"cuda:{args.gpu_id}" if torch.cuda.is_available() else "cpu");reader=NibabelIOWithReorient();files=sorted(args.cache.glob("*.npz"))
    if args.limit_cases:files=files[:args.limit_cases]
    files=[p for i,p in enumerate(files) if i%args.world==args.worker_rank];out=args.out/".workers"/f"rank{args.worker_rank}";out.mkdir(parents=True,exist_ok=True)
    done={p.stem for p in out.glob("*/complete.json")} if args.resume else set()
    for n,path in enumerate(files,1):
        if path.stem in done:continue
        caseout=out/path.stem;caseout.mkdir(parents=True,exist_ok=True)
        parts=process_case(path,args,device,reader);names=("pixel_metrics.csv","region_statistics.csv","error_coverage.csv","region_audit.csv","image_metrics.csv")
        for name,rows in zip(names,parts[:-1]):atomic_csv(caseout/name,rows)
        (caseout/"runtime.json").write_text(json.dumps(parts[-1],indent=2)+"\n");(caseout/"complete.json").write_text(json.dumps({"complete":True})+"\n")
        print(f"rank={args.worker_rank} {n}/{len(files)} {path.stem} {parts[-1]['seconds']:.2f}s",flush=True)

def merge(args):
    roots=sorted((args.out/".workers").glob("rank*/*"));complete=[p for p in roots if (p/"complete.json").is_file()]
    expected=args.limit_cases or len(list(args.cache.glob("*.npz")))
    if len(complete)!=expected:raise RuntimeError(f"Expected {expected} completed cases, found {len(complete)}")
    summary_root=args.out.parent if args.kernel_size==1 else args.out
    mappings={"pixel_metrics.csv":summary_root/"pixel_level/per_case_metrics.csv","region_statistics.csv":summary_root/"pixel_level/region_uncertainty_statistics.csv",
              "error_coverage.csv":summary_root/"pixel_level/error_coverage_summary.csv","region_audit.csv":summary_root/"region_audit/per_case_region_quality.csv",
              "image_metrics.csv":summary_root/"image_level/per_case_metrics.csv"}
    for source,dest in mappings.items():
        frames=[pd.read_csv(p/source,dtype={"case_id":str}) for p in complete if (p/source).is_file()];dest.parent.mkdir(parents=True,exist_ok=True);pd.concat(frames,ignore_index=True).to_csv(dest,index=False)
    runtime=[json.loads((p/"runtime.json").read_text()) for p in complete];atomic_csv(summary_root/"runtime/runtime_summary.csv",runtime)
    print(f"Merged {len(complete)} cases into {summary_root}")

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--cache",type=Path,default=DEFAULT_CACHE);ap.add_argument("--out",type=Path,default=DEFAULT_OUT)
    ap.add_argument("--image-dir",type=Path,default=Path("/data/hilab/datasets/WCH_MRI145/DWI/images"));ap.add_argument("--gt-dir",type=Path,default=Path("/data/hilab/datasets/WCH_MRI145/DWI/labels"))
    ap.add_argument("--devices",type=int,nargs="+",default=[0,1]);ap.add_argument("--gpu-id",type=int);ap.add_argument("--worker-rank",type=int);ap.add_argument("--world",type=int,default=1)
    ap.add_argument("--limit-cases",type=int);ap.add_argument("--kernel-size",type=str,default="1");ap.add_argument("--epsilon",type=float,default=1e-6);ap.add_argument("--pair-batch",type=int,default=4);ap.add_argument("--resume",action="store_true")
    args=ap.parse_args();kernel_values=tuple(int(x) for x in args.kernel_size.split(","));args.kernel_size=kernel_values[0] if len(kernel_values)==1 else kernel_values
    if len(kernel_values)>2 or any(k<1 or k%2==0 for k in kernel_values):raise ValueError("kernel-size must be odd K or odd FG,BG")
    args.out.mkdir(parents=True,exist_ok=True)
    if args.worker_rank is not None:worker(args);return
    procs=[]
    for rank,gpu in enumerate(args.devices):
        cmd=[sys.executable,str(Path(__file__).resolve()),"--cache",str(args.cache),"--out",str(args.out),"--image-dir",str(args.image_dir),"--gt-dir",str(args.gt_dir),"--gpu-id",str(gpu),"--worker-rank",str(rank),"--world",str(len(args.devices)),"--kernel-size",",".join(map(str,args.kernel_size if isinstance(args.kernel_size,tuple) else (args.kernel_size,))),"--epsilon",str(args.epsilon),"--pair-batch",str(args.pair_batch)]
        if args.limit_cases:cmd += ["--limit-cases",str(args.limit_cases)]
        if args.resume:cmd += ["--resume"]
        procs.append((gpu,subprocess.Popen(cmd,cwd=ROOT,env={**os.environ,"PYTHONPATH":str(ROOT/"src")})))
    status=[(g,p.wait()) for g,p in procs]
    if any(s for _,s in status):raise RuntimeError(status)
    merge(args)
if __name__=="__main__":main()
