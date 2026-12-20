#!/usr/bin/env python3
"""Select a Local kernel using only fitting81 GT diagnostics and a declared balanced score."""
import json
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parents[2];p=ROOT/'analysis/hierarchical_dice_self_training/offline_protocol_summary.csv'
d=pd.read_csv(p);d=d[(d.scope=='fit81')&(d.metric=='H_classaware')&(d.variant=='I0.2_T0.8_C0')].copy()
weights={'reliable_fg_accuracy_micro':.25,'reliable_tp_retention_micro':.25,'fp_to_uf_coverage_micro':.25,'fn_to_ub_coverage_micro':.25}
d['balanced_score']=sum(d[key]*weight for key,weight in weights.items())
rank=d.sort_values(['balanced_score','reliable_fg_accuracy_micro','reliable_tp_retention_micro','config'],ascending=[False,False,False,True],kind='mergesort')
selected=rank.iloc[0];kernels={'U1':(1,1),'U2':(3,3),'U3':(5,5),'U4':(3,5),'U5':(3,7),'U6':(1,5)}
fg,bg=kernels[selected.config]
payload={'selected_config':selected.config,'fg_kernel':fg,'bg_kernel':bg,'selection_scope':'fit81 only','validation20_used_for_offline_configuration_selection':False,'test44_used':False,'decision_rule':'maximize the equally weighted mean of reliable foreground accuracy, reliable TP retention, FP-to-UF coverage, and FN-to-UB coverage; tie-break by foreground accuracy, TP retention, then config ID','weights':weights,'balanced_score':float(selected.balanced_score),'selected_metrics':{key:float(selected[key]) for key in weights},'candidate_precision_reported_but_not_used_for_selection':{'fp_candidate_micro_precision':float(selected.fp_candidate_micro_precision),'fn_candidate_micro_precision':float(selected.fn_candidate_micro_precision)},'ranking':rank[['config','balanced_score',*weights]].to_dict('records')}
out=ROOT/'analysis/hierarchical_dice_self_training/local_selection.json';out.write_text(json.dumps(payload,indent=2)+'\n');print(json.dumps(payload,indent=2))
