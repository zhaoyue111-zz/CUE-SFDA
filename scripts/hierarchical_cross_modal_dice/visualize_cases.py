#!/usr/bin/env python3
"""Generate fixed-scale real-case HCDC Figures 3--6 and aligned NIfTI maps."""
from __future__ import annotations
import json,sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pandas as pd
import torch
from nnunetv2.imageio.nibabel_reader_writer import NibabelIOWithReorient
from nnunetv2.preprocessing.cropping.cropping import crop_to_nonzero

ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/"src"));sys.path.insert(0,str(Path(__file__).parent))
from run_pointwise import components,entropy

AN=ROOT/"analysis/hierarchical_cross_modal_dice";CACHE=ROOT/"analysis/hierarchical_uncertainty/stage1_image_level/probabilities"
IMAGE=Path("/data/hilab/datasets/WCH_MRI145/DWI/images");GT=Path("/data/hilab/datasets/WCH_MRI145/DWI/labels")

def select_cases():
    im=pd.read_csv(AN/"image_level/per_case_metrics.csv",dtype={"case_id":str});base=im.drop_duplicates("case_id")[["case_id","dice","prediction_voxels","gt_voxels"]]
    selected=[]
    def add(label,row):
        cid=str(row.case_id).zfill(10)
        if cid not in [x[1] for x in selected]:selected.append((label,cid))
    add("high_quality",base.sort_values("dice",ascending=False).iloc[0])
    add("medium_quality",base.iloc[(base.dice-.5).abs().argsort()].iloc[0])
    low=base[(base.prediction_voxels>0)&(base.dice<.2)];add("low_nonempty",low.sort_values("dice").iloc[len(low)//2])
    empty=base[(base.prediction_voxels==0)&(base.gt_voxels>0)];add("empty_prediction",empty.iloc[0])
    h=im[im.metric=="H_classaware"].pivot(index="case_id",columns="variant",values="uncertainty")
    h["gap"]=(h["Image-only"]-h["Prompt-only"]).abs();cid=h.gap.idxmax();add("image_prompt_disagreement",base[base.case_id==cid].iloc[0])
    pm=pd.read_csv(AN/"pixel_level/per_case_metrics.csv",dtype={"case_id":str});x=pm[(pm.metric=="H_classaware")&(pm.region=="Multi_view_union")&(pm.target=="Error")]
    w="I0.2_T0.4_C0.4";wide=x[x.variant.isin(["Equal",w])].pivot(index="case_id",columns="variant",values="AUROC").dropna();wide["gain"]=wide[w]-wide["Equal"]
    for label,cid in (("cross_helpful",wide.gain.idxmax()),("cross_harmful",wide.gain.idxmin())):add(label,base[base.case_id==cid].iloc[0])
    return selected

def load_case(cid,device):
    with np.load(CACHE/f"{cid}.npz",allow_pickle=False) as z:
        p=z["original"].astype(np.float32);p=p[0] if p.ndim==4 else p;iv=z["image_views"].astype(np.float32);pv=z["prompt_views"].astype(np.float32)
    reader=NibabelIOWithReorient();image,props=reader.read_images([str(IMAGE/f"{cid}.nii.gz")]);gt0,_=reader.read_seg(str(GT/f"{cid}.nii.gz"));gt0=gt0[0] if gt0.ndim==4 else gt0
    _,_,bbox=crop_to_nonzero(image,None);sl=tuple(slice(int(x[0]),int(x[1])) for x in bbox);mri=image[0][sl].astype(np.float32);gt=gt0[sl]>0;pred=p>=.5
    tiv=torch.as_tensor(iv,device=device);tpv=torch.as_tensor(pv,device=device);t0=torch.as_tensor(p,device=device)
    cheb=(tiv.var(0,unbiased=False)/(tiv.var(0,unbiased=False)+(tiv.mean(0)-.5)**2+1e-8)).cpu().numpy()
    pe=(.5*entropy(tiv.mean(0))+.5*entropy(tpv.mean(0))).cpu().numpy()
    ca=components(tiv,tpv,t0,"classaware",1,1e-6,2);u_ca=(.2*ca["II"]+.6*ca["TT"]+.2*ca["IT"]).cpu().numpy()
    sy1=components(tiv,tpv,t0,"symmetric",1,1e-6,2);u_cross=sy1["IT"].cpu().numpy();u_joint=(.2*sy1["II"]+.4*sy1["TT"]+.4*sy1["IT"]).cpu().numpy()
    locals={1:sy1["TT"].cpu().numpy()}
    for k in (3,5,7):locals[k]=components(tiv,tpv,t0,"symmetric",k,1e-6,2)["TT"].cpu().numpy()
    return {"mri":mri,"gt":gt,"pred":pred,"iv":iv,"pv":pv,"cheb":cheb,"pe":pe,"ca":u_ca,"cross":u_cross,"joint":u_joint,"II":sy1["II"].cpu().numpy(),"TT":sy1["TT"].cpu().numpy(),"locals":locals,"props":props,"sl":sl,"full_shape":image[0].shape}

def choose_slice(d):
    score=(d["gt"]|d["pred"]).sum((1,2));return int(np.argmax(score)) if score.max() else d["mri"].shape[0]//2
def overlay(ax,base,u,title,vmin,vmax):
    ax.imshow(base,cmap="gray");im=ax.imshow(u,cmap="magma",vmin=vmin,vmax=vmax,alpha=.7);ax.set_title(title,fontsize=8);ax.axis("off");return im
def contours(ax,gt,pred):
    if gt.any():ax.contour(gt,levels=[.5],colors=["lime"],linewidths=.7)
    if pred.any():ax.contour(pred,levels=[.5],colors=["cyan"],linewidths=.7)
def write_nifti(path,roi,data):
    full=np.zeros(data["full_shape"],np.float32);full[data["sl"]]=roi.astype(np.float32);aff=np.asarray(data["props"]["nibabel_stuff"]["reoriented_affine"]);path.parent.mkdir(parents=True,exist_ok=True);nib.save(nib.Nifti1Image(full.transpose(2,1,0),aff),str(path))

def main():
    device=torch.device("cuda:0" if torch.cuda.is_available() else "cpu");selected=select_cases();loaded={};samples=[]
    for label,cid in selected:
        d=load_case(cid,device);loaded[cid]=d;good=d["mri"][np.isfinite(d["mri"])&(d["mri"]!=0)];samples.append(good[::max(1,len(good)//50000)])
        nroot=AN/"visualizations/nifti"/cid
        for name,array in (("GT",d["gt"]),("Prediction",d["pred"]),("PE",d["pe"]),("H3_classaware",d["ca"]),("H4_cross",d["cross"]),("H4_joint",d["joint"]),("Local3_symmetric_prompt",d["locals"][3])):write_nifti(nroot/f"{name}.nii.gz",array,d)
    vals=np.concatenate(samples);lo,hi=np.percentile(vals,[1,99]);figdir=AN/"figures";figdir.mkdir(parents=True,exist_ok=True)
    fig,axes=plt.subplots(len(selected),9,figsize=(15,2.15*len(selected)),constrained_layout=True,squeeze=False)
    for row,(label,cid) in enumerate(selected):
        d=loaded[cid];z=choose_slice(d);m=d["mri"][z];gt=d["gt"][z];pred=d["pred"][z];err=np.zeros_like(m);err[(pred)&(~gt)]=1;err[(~pred)&gt]=2
        axes[row,0].imshow(m,cmap="gray",vmin=lo,vmax=hi);axes[row,0].set_title(f"{label}\n{cid}",fontsize=8);axes[row,0].axis("off")
        for col,(mask,title,color) in enumerate(((gt,"GT","Greens"),(pred,"Prediction","Blues"),(err,"FP/FN","coolwarm")),1):axes[row,col].imshow(m,cmap="gray",vmin=lo,vmax=hi);axes[row,col].imshow(mask,cmap=color,vmin=0,vmax=2 if title=="FP/FN" else 1,alpha=.65);axes[row,col].set_title(title,fontsize=8);axes[row,col].axis("off")
        for col,(u,title) in enumerate(((d["cheb"],"Chebyshev"),(d["pe"],"PE"),(d["ca"],"Point H3"),(d["locals"][3],"Local3 H4"),(d["cross"],"Cross H4")),4):overlay(axes[row,col],m,u[z],title,0,1);contours(axes[row,col],gt,pred)
    for ext in ("png","svg"):fig.savefig(figdir/f"fig3_real_case_metrics.{ext}",dpi=220,bbox_inches="tight")
    plt.close(fig)
    # Fig.4: largest image/prompt disagreement.
    cid=next(cid for label,cid in selected if label=="image_prompt_disagreement");d=loaded[cid];z=choose_slice(d);m=d["mri"][z];gt=d["gt"][z];pred=d["pred"][z]
    fig,axes=plt.subplots(2,5,figsize=(14,6),constrained_layout=True)
    panels=[(d["iv"][0,z],"Image view 0"),(d["iv"][1,z],"Image view 1"),(d["pv"][0,z],"Prompt standard"),(d["pv"][1,z],"Prompt alternate"),(pred,"Prediction"),(d["II"][z],"U_II"),(d["TT"][z],"U_TT"),(d["cross"][z],"U_IT"),(d["joint"][z],"U_joint"),(pred!=gt,"True error")]
    for ax,(u,title) in zip(axes.flat,panels):overlay(ax,m,u,title,0,1);contours(ax,gt,pred)
    fig.suptitle(f"Image–Prompt cross consistency: {cid}")
    for ext in ("png","svg"):fig.savefig(figdir/f"fig4_cross_modal_{cid}.{ext}",dpi=220,bbox_inches="tight")
    plt.close(fig)
    # Fig.5: same slice/window scale.
    cid=next(cid for label,cid in selected if label=="cross_helpful");d=loaded[cid];z=choose_slice(d);m=d["mri"][z];fig,axes=plt.subplots(1,6,figsize=(16,3),constrained_layout=True)
    axes[0].imshow(m,cmap="gray",vmin=lo,vmax=hi);axes[0].set_title("MRI");axes[0].axis("off")
    axes[1].imshow(m,cmap="gray",vmin=lo,vmax=hi);axes[1].imshow((d["pred"]!=d["gt"])[z],cmap="Reds",vmin=0,vmax=1,alpha=.7);axes[1].set_title("True error");axes[1].axis("off")
    for ax,k in zip(axes[2:],(1,3,5,7)):overlay(ax,m,d["locals"][k][z],f"{k}³",0,1);contours(ax,d["gt"][z],d["pred"][z])
    fig.suptitle(f"Local window effect: {cid}")
    for ext in ("png","svg"):fig.savefig(figdir/f"fig5_local_windows_{cid}.{ext}",dpi=220,bbox_inches="tight")
    plt.close(fig)
    # Fig.6 Otsu R/UF/UB maps.
    cid=next(cid for label,cid in selected if label=="medium_quality");d=loaded[cid];z=choose_slice(d);fig,axes=plt.subplots(1,5,figsize=(15,3),constrained_layout=True)
    axes[0].imshow(d["mri"][z],cmap="gray",vmin=lo,vmax=hi);axes[0].set_title("MRI");axes[0].axis("off")
    for ax,(u,title) in zip(axes[1:4],((d["pe"],"PE"),(d["ca"],"H3 Dice"),(d["joint"],"Cross Dice"))):
        rel=np.zeros_like(d["pred"],bool)
        for reg in (d["pred"],~d["pred"]):
            th,_=__import__("cue_sfda.engine.otsu_ema_self_training",fromlist=["otsu_threshold"]).otsu_threshold(u[reg]);rel|=reg&(u<=th)
        code=np.zeros_like(u,np.uint8);code[rel]=1;code[(~rel)&d["pred"]]=2;code[(~rel)&(~d["pred"])]=3
        ax.imshow(d["mri"][z],cmap="gray",vmin=lo,vmax=hi);ax.imshow(code[z],cmap="viridis",vmin=0,vmax=3,alpha=.68);ax.set_title(title+" R/UF/UB");ax.axis("off")
    axes[4].imshow(d["mri"][z],cmap="gray",vmin=lo,vmax=hi);axes[4].imshow((d["pred"]!=d["gt"])[z],cmap="Reds",vmin=0,vmax=1,alpha=.7);axes[4].set_title("True FP/FN");axes[4].axis("off")
    fig.suptitle(f"Reliable-region comparison: {cid}")
    for ext in ("png","svg"):fig.savefig(figdir/f"fig6_reliable_regions_{cid}.{ext}",dpi=220,bbox_inches="tight")
    plt.close(fig)
    pd.DataFrame([{"category":a,"case_id":b,"slice_z":choose_slice(loaded[b])} for a,b in selected]).to_csv(AN/"visualizations/selected_cases.csv",index=False)
    print(selected)
if __name__=="__main__":main()
