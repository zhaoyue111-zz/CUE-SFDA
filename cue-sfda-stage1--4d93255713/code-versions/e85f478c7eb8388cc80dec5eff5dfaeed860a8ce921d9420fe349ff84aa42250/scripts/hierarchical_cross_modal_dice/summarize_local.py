#!/usr/bin/env python3
from pathlib import Path
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]/"analysis/hierarchical_cross_modal_dice"
rows=[]
for kernel,base in [(1,ROOT),(3,ROOT/"local_sum/k3"),(5,ROOT/"local_sum/k5"),(7,ROOT/"local_sum/k7")]:
    p=pd.read_csv(base/"pixel_level_summary.csv")
    p=p[(p.target=="Error") & (p.metric.isin(["H_fg","H_classaware","H_symmetric"]))]
    for r in p.itertuples(index=False):
        rows.append({"kernel_size":kernel,"metric":r.metric,"variant":r.variant,"region":r.region,
                     "case_macro_AUROC":r.case_macro_AUROC,"case_macro_AUPRC":r.case_macro_AUPRC,
                     "AUROC_valid_cases":r.AUROC_valid_cases,"AUPRC_valid_cases":r.AUPRC_valid_cases})
out=pd.DataFrame(rows)
out.to_csv(ROOT/"neighborhood_size_ablation.csv",index=False)
best=out.sort_values("case_macro_AUROC",ascending=False).groupby(["kernel_size","region"],as_index=False).first()
best.to_csv(ROOT/"local/best_by_kernel_region.csv",index=False)
print(best.to_string(index=False))

# Paired case bootstrap on the headline union comparison.  Both columns are
# case-level statistics, so volume size does not alter sampling weight.
base=pd.read_csv(ROOT/"pixel_level/per_case_metrics.csv",dtype={"case_id":str})
local=pd.read_csv(ROOT/"local_sum/k3/pixel_level/per_case_metrics.csv",dtype={"case_id":str})
def pick(frame,metric,variant):
    return frame[(frame.metric==metric)&(frame.variant==variant)&(frame.region=="Multi_view_union")&(frame.target=="Error")][["case_id","AUROC","AUPRC"]]
comparisons=[];rng=np.random.default_rng(20261209)
for ref_metric,ref_variant,cand_metric,cand_variant,label in [
    ("PE","Prompt-only","H_symmetric","Prompt-only","k3_symmetric_vs_PE"),
    ("H_symmetric","Prompt-only","H_symmetric","Prompt-only","k3_vs_pointwise_symmetric")]:
    ref_frame=base
    if ref_metric=="H_symmetric" and label=="k3_vs_pointwise_symmetric":
        ref_frame=base
    reference=pick(ref_frame,ref_metric,ref_variant);candidate=pick(local,cand_metric,cand_variant)
    joined=reference.merge(candidate,on="case_id",suffixes=("_ref","_candidate")).dropna()
    deltas=[]
    for _ in range(2000):
        sample=joined.iloc[rng.integers(0,len(joined),len(joined))]
        deltas.append([float((sample.AUROC_candidate-sample.AUROC_ref).mean()),float((sample.AUPRC_candidate-sample.AUPRC_ref).mean())])
    d=np.asarray(deltas)
    comparisons.append({"comparison":label,"common_valid_cases":len(joined),"delta_AUROC":float((joined.AUROC_candidate-joined.AUROC_ref).mean()),
      "delta_AUROC_ci_low":np.quantile(d[:,0],.025),"delta_AUROC_ci_high":np.quantile(d[:,0],.975),
      "delta_AUPRC":float((joined.AUPRC_candidate-joined.AUPRC_ref).mean()),"delta_AUPRC_ci_low":np.quantile(d[:,1],.025),"delta_AUPRC_ci_high":np.quantile(d[:,1],.975)})
pd.DataFrame(comparisons).to_csv(ROOT/"local/paired_bootstrap_comparison.csv",index=False)
