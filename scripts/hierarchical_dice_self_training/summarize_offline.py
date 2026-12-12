#!/usr/bin/env python3
"""Summarize offline maps; candidate selection is restricted to fitting81."""
from pathlib import Path
import csv
import pandas as pd
ROOT=Path(__file__).resolve().parents[2];BASE=ROOT/'analysis/hierarchical_dice_self_training/reused_kernel_evaluation';OUT=ROOT/'analysis/hierarchical_dice_self_training'
split=list(csv.DictReader((OUT/'internal_split.csv').open()))
# Split manifests retain the original .nii.gz filename; metric tables use the stem.
fit={r['case_id'].removesuffix('.nii.gz') for r in split if r['split']=='fit'};val={r['case_id'].removesuffix('.nii.gz') for r in split if r['split']=='validation'}
scopes={'all_train101':None,'fit81':fit,'validation20':val}
rows=[]
coverage_rows=[]
reliability_rows=[]
for config in ('U1','U2','U3','U4','U5','U6'):
 d=BASE/config;pm=pd.read_csv(d/'pixel_level_per_case.csv',dtype={'case_id':str});ra=pd.read_csv(d/'region_quality_per_case.csv',dtype={'case_id':str});pg=pd.read_csv(d/'patch_gate_per_case.csv',dtype={'case_id':str});rs=pd.read_csv(d/'region_uncertainty_statistics.csv',dtype={'case_id':str});cv=pd.read_csv(d/'error_coverage.csv',dtype={'case_id':str});rel=pd.read_csv(d/'reliability_coverage_per_case.csv',dtype={'case_id':str}) if (d/'reliability_coverage_per_case.csv').is_file() else pd.DataFrame()
 for scope,ids in scopes.items():
  p0=pm if ids is None else pm[pm.case_id.isin(ids)];r0=ra if ids is None else ra[ra.case_id.isin(ids)]
  cv0=cv if ids is None else cv[cv.case_id.isin(ids)]
  rel0=rel if ids is None or rel.empty else rel[rel.case_id.isin(ids)]
  if len(rel0):
   for (metric,variant,fraction),g in rel0.groupby(['metric','variant','retained_fraction']):
    reliability_rows.append({'scope':scope,'config':config,'metric':metric,'variant':variant,'retained_fraction':fraction,'cases':g.case_id.nunique(),'case_macro_reliability':g.correctness.mean(),'micro_reliability':g.correctness.mul(g.retained_voxels).sum()/max(g.retained_voxels.sum(),1),'case_macro_tp_retention_positive_cases':g.loc[g.case_has_true_positive.astype(bool),'tp_retention'].mean(),'tp_valid_cases':int(g.case_has_true_positive.astype(bool).sum()),'micro_tp_retention':g.retained_tp_voxels.sum()/max(g.total_tp_voxels.sum(),1)})
  for metric,variant in [('H_classaware','I0.2_T0.8_C0'),('PE','I0.2_T0.8_C0'),('PE','Equal')]:
   z=cv0[(cv0.metric==metric)&(cv0.variant==variant)]
   if len(z):
    grouped=z.groupby(['region','top_percent','error_type'],dropna=False).agg(case_macro_coverage=('coverage','mean'),valid_cases=('coverage','count'),error_voxels=('error_voxels','sum'),selected_error_voxels=('selected_error_voxels','sum')).reset_index()
    for rec in grouped.to_dict('records'):coverage_rows.append({'scope':scope,'config':config,'metric':metric,'variant':variant,**rec})
  for metric,variant in [('H_classaware','I0.2_T0.8_C0'),('PE','I0.2_T0.8_C0'),('PE','Equal')]:
   pix=p0[(p0.metric==metric)&(p0.variant==variant)];audit=r0[(r0.metric==metric)&(r0.variant==variant)]
   out={'scope':scope,'config':config,'metric':metric,'variant':variant,'cases':pix.case_id.nunique()}
   for region in ('Full_valid','Multi_view_union','Prediction_foreground','Prediction_background','Union_prediction_background','Union_outside_prediction'):
    for target in ('Error','FP','FN'):
     x=pix[(pix.region==region)&(pix.target==target)];auc=pd.to_numeric(x.AUROC,errors='coerce');ap=pd.to_numeric(x.AUPRC,errors='coerce')
     out[f'{region}_{target}_case_macro_AUROC']=auc.mean();out[f'{region}_{target}_case_macro_AUPRC']=ap.mean();out[f'{region}_{target}_AUROC_valid_cases']=int(auc.notna().sum())
   stat=rs if ids is None else rs[rs.case_id.isin(ids)]
   for region in ('Prediction_foreground','Prediction_background','Multi_view_union','Union_prediction_background'):
    for confusion in ('TP','FP','TN','FN'):
     out[f'{region}_{confusion}_voxels_micro']=int(stat[(stat.region==region)&(stat.confusion==confusion)].voxels.sum())
   out['reliable_fg_accuracy_micro']=audit.reliable_tp.sum()/max((audit.reliable_tp+audit.reliable_fp).sum(),1)
   out['reliable_tp_retention_micro']=audit.reliable_tp.sum()/max(audit.total_tp.sum(),1)
   out['fp_to_uf_coverage_micro']=audit.fp_in_uf.sum()/max(audit.total_fp.sum(),1)
   out['fn_to_ub_coverage_micro']=audit.fn_in_ub.sum()/max(audit.total_fn.sum(),1)
   out['fn_outside_union_voxels']=int(audit.fn_outside_union_voxels.sum());out['fn_outside_union_fraction']=audit.fn_outside_union_voxels.sum()/max(audit.total_fn.sum(),1)
   for etype,count_col,true_col,total_col in [('fn','fn_candidates','fn_candidate_true','total_fn'),('fp','fp_candidates','fp_candidate_true','total_fp')]:
    candidate=audit[count_col].fillna(0);true=audit[true_col].fillna(0);den=int(candidate.sum());positive_cases=int((candidate>0).sum())
    out[f'{etype}_candidate_micro_precision']=true.sum()/max(den,1)
    out[f'{etype}_candidate_macro_precision_positive_cases']=float((true[candidate>0]/candidate[candidate>0]).mean()) if positive_cases else float('nan')
    out[f'{etype}_candidate_count_micro']=den;out[f'{etype}_candidate_correct_micro']=int(true.sum());out[f'{etype}_candidate_positive_cases']=positive_cases;out[f'{etype}_candidate_no_candidate_cases']=int(len(audit)-positive_cases)
    out[f'{etype}_candidate_total_error_voxels']=int(audit[total_col].sum());out[f'{etype}_candidate_coverage_micro']=true.sum()/max(audit[total_col].sum(),1)
   gate_metric={'H_classaware':'H_classaware_2_8','PE':'PE_2_8' if variant!='Equal' else 'PE_Equal'}[metric]
   gate=pg[pg.metric==gate_metric];gate=gate if ids is None else gate[gate.case_id.isin(ids)]
   out['patch_gate_cases']=gate.case_id.nunique();out['patch_gate_patch_count']=int(gate.patches.sum());out['patch_gate_raw_pass_count']=int(gate.raw_prediction_gate_pass.sum());out['patch_gate_reliable_pass_count']=int(gate.reliable_foreground_gate_pass.sum());out['patch_gate_raw_pass_fraction_micro']=gate.raw_prediction_gate_pass.sum()/max(gate.patches.sum(),1);out['patch_gate_reliable_pass_fraction_micro']=gate.reliable_foreground_gate_pass.sum()/max(gate.patches.sum(),1);out['patch_gate_raw_pass_fraction_case_macro']=gate.raw_gate_pass_fraction.mean();out['patch_gate_reliable_foreground_pass_fraction_case_macro']=gate.reliable_gate_pass_fraction.mean()
   rows.append(out)
summary=pd.DataFrame(rows);summary.to_csv(OUT/'offline_protocol_summary.csv',index=False)
pd.DataFrame(coverage_rows).to_csv(OUT/'reliability_coverage_summary.csv',index=False)
pd.DataFrame(reliability_rows).to_csv(OUT/'retention_reliability_curve.csv',index=False)
fit_h3=summary[(summary.scope=='fit81')&(summary.metric=='H_classaware')]
print(fit_h3[['config','Prediction_foreground_Error_case_macro_AUROC','Prediction_foreground_Error_case_macro_AUPRC','Prediction_background_Error_case_macro_AUROC','Union_prediction_background_Error_case_macro_AUROC','reliable_fg_accuracy_micro','reliable_tp_retention_micro','fp_to_uf_coverage_micro','fn_to_ub_coverage_micro','fp_candidate_micro_precision','fn_candidate_micro_precision']].to_string(index=False))
