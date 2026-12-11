#!/usr/bin/env python3
"""Summarize HCDC case, voxel, fusion, reliable-region and candidate results."""
from __future__ import annotations
import argparse,json,sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import pearsonr,spearmanr
from sklearn.metrics import average_precision_score,roc_auc_score

ROOT=Path(__file__).resolve().parents[2];DEFAULT=ROOT/"analysis/hierarchical_cross_modal_dice"

def aurc(dice,confidence):
    order=np.lexsort((np.arange(len(confidence)),-confidence));risk=1-np.asarray(dice)[order]
    return float(np.mean(np.cumsum(risk)/np.arange(1,len(risk)+1)))
def corr(fn,a,b):
    good=np.isfinite(a)&np.isfinite(b)
    return float(fn(a[good],b[good]).statistic) if good.sum()>2 and np.unique(a[good]).size>1 and np.unique(b[good]).size>1 else np.nan

def summarize_image(root,bootstrap):
    df=pd.read_csv(root/"image_level/per_case_metrics.csv",dtype={"case_id":str});rows=[];rankings={}
    for (metric,variant),g in df.groupby(["metric","variant"],sort=False):
        g=g.sort_values("case_id");dice=g.dice.to_numpy(float);u=g.uncertainty.to_numpy(float);empty=g.prediction_voxels.to_numpy(int)==0
        for gating in ("raw","empty_aware"):
            confidence=-u.copy()
            if gating=="empty_aware":confidence[empty]=np.nanmin(confidence[~empty])-1 if (~empty).any() else -1
            order=np.lexsort((g.case_id.to_numpy(),-confidence));high=order[:59];low=order[59:]
            failure=(dice<.1).astype(int);score=-confidence
            row={"metric":metric,"variant":variant,"gating":gating,"cases":len(g),"nonempty_cases":int((~empty).sum()),
                 "spearman_all":corr(spearmanr,dice,confidence),"pearson_all":corr(pearsonr,dice,confidence),
                 "spearman_nonempty":corr(spearmanr,dice[~empty],confidence[~empty]),"pearson_nonempty":corr(pearsonr,dice[~empty],confidence[~empty]),
                 "AURC":aurc(dice,confidence),"failure_AUROC":roc_auc_score(failure,score),"failure_AUPRC":average_precision_score(failure,score),
                 "high59_mean_dice":float(dice[high].mean()),"low42_mean_dice":float(dice[low].mean()),
                 "high59_empty":int(empty[high].sum()),"high59_nonempty_dice_zero":int(((dice[high]==0)&(~empty[high])).sum())}
            for k in (10,20,40,59):row[f"top{k}_mean_dice"]=float(dice[order[:k]].mean())
            for lo,hi,name in ((-1e-12,.1,"lt_0.1"),(.1,.5,"0.1_0.5"),(.5,1.01,"gt_0.5")):
                mask=(dice>lo)&(dice<=hi);row[f"{name}_high_rate"]=float(np.isin(np.flatnonzero(mask),high).mean()) if mask.any() else np.nan
            rows.append(row);rankings[(metric,variant,gating)]=(dice,confidence)
    out=pd.DataFrame(rows);out.to_csv(root/"image_level_summary.csv",index=False)
    # Paired case bootstrap for the leading gated configuration vs H_fg Equal.
    gated=out[out.gating=="empty_aware"].sort_values(["AURC","spearman_nonempty"],ascending=[True,False]);best=gated.iloc[0]
    refkey=("H_fg","Equal","empty_aware");bestkey=(best.metric,best.variant,best.gating);rng=np.random.default_rng(20261209);boot=[]
    d0,c0=rankings[refkey];d1,c1=rankings[bestkey];n=len(d0)
    for _ in range(bootstrap):
        ix=rng.integers(0,n,n);boot.append((corr(spearmanr,d1[ix],c1[ix])-corr(spearmanr,d0[ix],c0[ix]),aurc(d1[ix],c1[ix])-aurc(d0[ix],c0[ix])))
    b=np.asarray(boot);pd.DataFrame([{"reference":"H_fg/Equal/empty_aware","candidate":"/".join(map(str,bestkey)),"resamples":bootstrap,
      "delta_spearman":corr(spearmanr,d1,c1)-corr(spearmanr,d0,c0),"delta_spearman_ci_low":np.nanquantile(b[:,0],.025),"delta_spearman_ci_high":np.nanquantile(b[:,0],.975),
      "delta_AURC":aurc(d1,c1)-aurc(d0,c0),"delta_AURC_ci_low":np.nanquantile(b[:,1],.025),"delta_AURC_ci_high":np.nanquantile(b[:,1],.975)}]).to_csv(root/"image_level/bootstrap_comparison.csv",index=False)
    return out

def summarize_pixel(root):
    df=pd.read_csv(root/"pixel_level/per_case_metrics.csv",dtype={"case_id":str})
    summary=df.groupby(["metric","variant","region","target"],dropna=False).agg(cases=("case_id","nunique"),AUROC_valid_cases=("AUROC","count"),
      AUPRC_valid_cases=("AUPRC","count"),case_macro_AUROC=("AUROC","mean"),case_macro_AUPRC=("AUPRC","mean"),mean_uncertainty=("mean_uncertainty","mean"),
      mean_positive_voxels=("positive_voxels","mean")).reset_index()
    summary.to_csv(root/"pixel_level_summary.csv",index=False)
    return summary

def summarize_regions(root):
    df=pd.read_csv(root/"region_audit/per_case_region_quality.csv",dtype={"case_id":str})
    numeric=[c for c in df.columns if c not in {"case_id","metric","variant"}]
    summary=df.groupby(["metric","variant"])[numeric].mean(numeric_only=True).reset_index();summary.insert(2,"cases",df.groupby(["metric","variant"]).case_id.nunique().to_numpy())
    summary.to_csv(root/"region_quality_summary.csv",index=False)
    candidates=summary[["metric","variant","cases","fn_candidates","fn_candidate_true","fn_candidate_precision","fn_candidate_coverage","fp_candidates","fp_candidate_true","fp_candidate_precision","fp_candidate_coverage"]]
    candidates.to_csv(root/"candidate_quality_summary.csv",index=False)
    return summary

def fusion(root,image,pixel,regions):
    weights=pd.read_csv(root/"image_level/per_case_metrics.csv").drop_duplicates(["metric","variant"])[["metric","variant","lambda_image","lambda_prompt","lambda_cross"]]
    im=image[image.gating=="empty_aware"]
    px=pixel[(pixel.target=="Error")]
    wide=px.pivot_table(index=["metric","variant"],columns="region",values=["case_macro_AUROC","case_macro_AUPRC"]);wide.columns=[f"pixel_{a}_{b}" for a,b in wide.columns];wide=wide.reset_index()
    out=weights.merge(im,on=["metric","variant"],how="left").merge(wide,on=["metric","variant"],how="left").merge(regions,on=["metric","variant"],how="left",suffixes=("","_region"))
    out.to_csv(root/"fusion_summary.csv",index=False)
    figdir=root/"figures";figdir.mkdir(exist_ok=True,parents=True)
    plot=out[(out.metric=="H_classaware")&(out.lambda_cross==0)].sort_values("lambda_prompt")
    fig,ax=plt.subplots(1,3,figsize=(12,3.5),constrained_layout=True)
    ax[0].plot(plot.lambda_prompt,plot.spearman_nonempty,"o-");ax[0].set(ylabel="Image-level Spearman",xlabel="Prompt weight")
    ax[1].plot(plot.lambda_prompt,plot.pixel_case_macro_AUROC_Multi_view_union,"o-",label="AUROC");ax[1].plot(plot.lambda_prompt,plot.pixel_case_macro_AUPRC_Multi_view_union,"s-",label="AUPRC");ax[1].legend();ax[1].set(xlabel="Prompt weight",ylabel="Pixel metric")
    audited=out[(out.metric=="H_classaware")&out.reliable_accuracy.notna()]
    ax[2].scatter(audited.reliable_fraction,audited.reliable_accuracy,c=audited.lambda_cross,cmap="viridis",s=60);ax[2].set(xlabel="Reliable coverage",ylabel="Reliable accuracy")
    fig.suptitle("HCDC fusion across image, voxel and reliable-region levels")
    for ext in ("png","svg"):fig.savefig(figdir/f"fig7_unified_fusion.{ext}",dpi=240,bbox_inches="tight")
    plt.close(fig);return out

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--root",type=Path,default=DEFAULT);ap.add_argument("--bootstrap",type=int,default=2000);args=ap.parse_args()
    image=summarize_image(args.root,args.bootstrap);pixel=summarize_pixel(args.root);regions=summarize_regions(args.root);out=fusion(args.root,image,pixel,regions)
    best_image=image[image.gating=="empty_aware"].sort_values("AURC").iloc[0].to_dict();best_union=pixel[(pixel.region=="Multi_view_union")&(pixel.target=="Error")].sort_values("case_macro_AUROC",ascending=False).iloc[0].to_dict()
    (args.root/"summary_selection.json").write_text(json.dumps({"descriptive_best_image_AURC":best_image,"descriptive_best_union_AUROC":best_union},indent=2,default=str)+"\n")
    print(json.dumps({"best_image":[best_image["metric"],best_image["variant"],best_image["AURC"]],"best_union":[best_union["metric"],best_union["variant"],best_union["case_macro_AUROC"]]},indent=2))
if __name__=="__main__":main()
