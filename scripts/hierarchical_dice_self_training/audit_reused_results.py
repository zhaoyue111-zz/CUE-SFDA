#!/usr/bin/env python3
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parents[2]
configs={'U1':ROOT/'analysis/hierarchical_cross_modal_dice/pixel_level/per_case_metrics.csv','U2':ROOT/'analysis/hierarchical_cross_modal_dice/local_sum/k3/pixel_level/per_case_metrics.csv','U3':ROOT/'analysis/hierarchical_cross_modal_dice/local_sum/k5/pixel_level/per_case_metrics.csv'}
rows=[];keys=['case_id','metric','variant','region','target']
for config,oldpath in configs.items():
 new=pd.read_csv(ROOT/f'analysis/hierarchical_dice_self_training/reused_kernel_evaluation/{config}/pixel_level_per_case.csv',dtype={'case_id':str})
 old=pd.read_csv(oldpath,dtype={'case_id':str})
 for metric,variant in [('H_classaware','I0.2_T0.8_C0'),('PE','Equal')]:
  a=new[(new.metric==metric)&(new.variant==variant)&(new.target=='Error')];b=old[(old.metric==metric)&(old.variant==variant)&(old.target=='Error')]
  matched=a.merge(b,on=keys,suffixes=('_new','_old'))
  for region,g in matched.groupby('region'):
   for column in ('AUROC','AUPRC'):
    rows.append({'config':config,'metric':metric,'variant':variant,'region':region,'score':column,'cases_matched':g.case_id.nunique(),'max_abs_difference':float((g[f'{column}_new']-g[f'{column}_old']).abs().max()),'mean_abs_difference':float((g[f'{column}_new']-g[f'{column}_old']).abs().mean()),'reuse_source':str(oldpath.relative_to(ROOT))})
summary=pd.DataFrame(rows);out=ROOT/'analysis/hierarchical_dice_self_training/reused_results_consistency.csv';summary.to_csv(out,index=False);print(summary.to_string(index=False))
if (summary.cases_matched!=101).any() or (summary.max_abs_difference>1e-5).any():raise SystemExit('Reused same-kernel results exceed tolerance or have incomplete cases')
