#!/usr/bin/env python3
"""Build locked-protocol tables and figures from completed Train101 runs."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import yaml
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import nibabel as nib

ROOT=Path(__file__).resolve().parents[2]
A=ROOT/'analysis/hierarchical_dice_self_training'; O=ROOT/'outputs/hierarchical_dice_self_training'
FIG=A/'figures'; FIG.mkdir(parents=True,exist_ok=True)
S1={'E_ref':'E_ref','E0':'E0','E1':'E1','E2':'E2','E3':'E3'}
S2={'S0':'S0_E3','S1':'S1_E3_N1_H75','S2':'S2_E3_N1_H50','S3':'S3_E1_N1_uniform','S4':'S4_E0_N1_uniform','S_ref':'S_ref_Eref_N1_uniform','S5_E2_N1_H75':'S5_E2_N1_H75'}
def summary(name): return json.loads((O/name/'training_summary.json').read_text())
_gt_counts={}
def _gt_geometry(case):
 case=str(case)
 if case not in _gt_counts:
  lab=nib.load('/data/hilab/datasets/WCH_MRI145/DWI/labels/'+case);arr=np.asanyarray(lab.dataobj);_gt_counts[case]=(int((arr>0).sum()),int(arr.size))
 return _gt_counts[case]
def augment_run_metrics(name):
 od=O/name;per=pd.read_csv(od/'metrics_per_case.csv');summ=pd.read_csv(od/'metrics_summary.csv')
 per['gt_voxels']=per.case_id.map(lambda c:_gt_geometry(c)[0]);per['all_voxels']=per.case_id.map(lambda c:_gt_geometry(c)[1])
 recall=pd.to_numeric(per.recall,errors='coerce').fillna(0);pred=pd.to_numeric(per.predicted_voxels,errors='coerce').fillna(0)
 tp=np.minimum(np.maximum(recall*per.gt_voxels,0),np.minimum(per.gt_voxels,pred));fn=np.maximum(per.gt_voxels-tp,0);fp=np.maximum(pred-tp,0);tn=np.maximum(per.all_voxels-tp-fn-fp,0)
 denominator=tn+fp+fn
 per['background_iou']=np.divide(tn,denominator,out=np.full(len(tn),np.nan,dtype=float),where=denominator>0)
 per['miou_two_class']=(pd.to_numeric(per.iou,errors='coerce')+per.background_iou)/2
 keys=['iteration','model','group']+(['prompt'] if 'prompt' in per.columns and 'prompt' in summ.columns else [])
 aggregate=per.groupby(keys,dropna=False).agg(mean_miou_two_class=('miou_two_class','mean'),miou_valid_cases=('miou_two_class','count')).reset_index()
 summ=summ.drop(columns=['mean_miou_two_class','miou_valid_cases'],errors='ignore').merge(aggregate,on=keys,how='left')
 per.to_csv(od/'metrics_per_case.csv',index=False);summ.to_csv(od/'metrics_summary.csv',index=False)
def curve(name):
 d=pd.read_csv(O/name/'metrics_summary.csv')
 per=pd.read_csv(O/name/'metrics_per_case.csv');per=per[(per.model=='student')&(per.group=='validation')].copy()
 case_ids=per.case_id.dropna().astype(str).unique()
 for case in case_ids:
  _gt_geometry(case)
 per['gt_voxels']=per.case_id.map(lambda c:_gt_counts[str(c)][0]);per['all_voxels']=per.case_id.map(lambda c:_gt_counts[str(c)][1])
 tp=np.minimum(np.maximum(pd.to_numeric(per.recall).fillna(0)*per.gt_voxels,0),np.minimum(per.gt_voxels,pd.to_numeric(per.predicted_voxels)))
 fn=np.maximum(per.gt_voxels-tp,0);fp=np.maximum(pd.to_numeric(per.predicted_voxels)-tp,0);tn=np.maximum(per.all_voxels-tp-fn-fp,0)
 per['miou_two_class']=(pd.to_numeric(per.iou)+tn/(tn+fp+fn).replace(0,np.nan))/2
 miou=per.groupby('iteration').miou_two_class.mean().rename('mean_miou_two_class').reset_index()
 return d.drop(columns=['mean_miou_two_class','miou_valid_cases'],errors='ignore').merge(miou,on='iteration',how='left')
def perf_table(groups):
 rows=[]
 for tag,name in groups.items():
  sm=summary(name); it=int(sm['best_iteration']); d=curve(name)
  row=d[(d.iteration==it)&(d.model=='student')&(d.group=='validation')].iloc[0].to_dict()
  row.update(experiment=tag,output_name=name,best_iteration=it,best_validation_dice=sm['best_validation_dice'],final_iteration=sm['final_iteration'],successful_optimizer_steps=sm['successful_optimizer_steps'],runtime_seconds=sm['runtime_seconds'],early_stop_reason=sm['early_stop_reason'])
  rows.append(row)
 return pd.DataFrame(rows)
for _name in [*S1.values(),*S2.values()]:
 augment_run_metrics(_name)
s1=perf_table(S1);s2=perf_table(S2)
s1.to_csv(A/'stage1_comparison.csv',index=False);s2.to_csv(A/'stage2_comparison.csv',index=False)
# Human-requested names for the already audited, fit81-only neighborhood and region/candidate analyses.
off=pd.read_csv(A/'offline_protocol_summary.csv');off[off.scope=='fit81'].to_csv(A/'neighborhood_ablation.csv',index=False)
rp=pd.read_csv(A/'reused_kernel_evaluation/U6/region_quality_per_case.csv')
rp.groupby(['metric','variant']).agg(cases=('case_id','nunique'),reliable_accuracy_macro=('reliable_accuracy','mean'),reliable_fg_accuracy_macro=('reliable_fg_accuracy','mean'),reliable_bg_accuracy_macro=('reliable_bg_accuracy','mean'),tp_retention_macro=('tp_retention','mean'),fp_to_uf_coverage_macro=('fp_to_uf_coverage','mean'),fn_to_ub_coverage_macro=('fn_to_ub_coverage','mean'),fn_outside_union_fraction_macro=('fn_outside_union_fraction','mean')).reset_index().to_csv(A/'region_quality_summary.csv',index=False)
rows=[]
for (metric,variant),g in rp.groupby(['metric','variant']):
 for kind in ['fn','fp']:
  ncol=f'{kind}_candidates';pcol=f'{kind}_candidate_precision';covcol=f'{kind}_candidate_coverage';tcol=f'{kind}_candidate_true'
  nonempty=g[pd.to_numeric(g[ncol])>0]; cand=pd.to_numeric(g[ncol]); true=pd.to_numeric(g[tcol]); precision=pd.to_numeric(g[pcol],errors='coerce')
  rows.append({'metric':metric,'variant':variant,'candidate_type':kind.upper(),'candidate_voxels_micro':int(cand.sum()),'true_candidate_voxels_micro':int(true.sum()),'micro_precision':true.sum()/cand.sum() if cand.sum() else np.nan,'macro_precision_nonempty_cases':precision.loc[nonempty.index].mean() if len(nonempty) else np.nan,'cases_with_candidates':int(len(nonempty)),'cases_without_candidates':int(len(g)-len(nonempty)),'case_macro_coverage':pd.to_numeric(g[covcol],errors='coerce').mean(),'valid_coverage_cases':int(pd.to_numeric(g[covcol],errors='coerce').notna().sum())})
pd.DataFrame(rows).to_csv(A/'candidate_quality_summary.csv',index=False)
# Per-experiment Stage1 files bind the offline candidate audit to the actual pixel metric/weight condition.
split_cases=set(pd.read_csv(A/'internal_split.csv').query("split == 'fit'").case_id.astype(str))
stage1_candidate_settings={'E_ref':('PE','Equal'),'E0':('PE','I0.2_T0.8_C0'),'E1':('H_classaware','I0.2_T0.8_C0'),'E2':('PE','I0.2_T0.8_C0'),'E3':('H_classaware','I0.2_T0.8_C0')}
for tag,name in S1.items():
 metric,variant=stage1_candidate_settings[tag];g=rp[(rp.metric==metric)&(rp.variant==variant)&rp.case_id.astype(str).isin(split_cases)]
 local=[]
 for kind in ('fn','fp'):
  ncol=f'{kind}_candidates';pcol=f'{kind}_candidate_precision';covcol=f'{kind}_candidate_coverage';tcol=f'{kind}_candidate_true';counts=pd.to_numeric(g[ncol]);true=pd.to_numeric(g[tcol]);precision=pd.to_numeric(g[pcol],errors='coerce');nonempty=counts>0
  local.append({'experiment':tag,'scope':'fit81 offline P0 audit; no Stage1 N1 candidate training','metric':metric,'variant':variant,'candidate_type':kind.upper(),'candidate_voxels_micro':int(counts.sum()),'true_candidate_voxels_micro':int(true.sum()),'micro_precision':true.sum()/counts.sum() if counts.sum() else np.nan,'macro_precision_nonempty_cases':precision[nonempty].mean() if nonempty.any() else np.nan,'cases_with_candidates':int(nonempty.sum()),'cases_without_candidates':int((~nonempty).sum()),'case_macro_coverage':pd.to_numeric(g[covcol],errors='coerce').mean(),'valid_coverage_cases':int(pd.to_numeric(g[covcol],errors='coerce').notna().sum())})
 pd.DataFrame(local).to_csv(O/name/'candidate_quality_summary.csv',index=False)
# Factorial contrasts use same-protocol validation Dice at each condition's selected checkpoint.
v={r.experiment:r.best_validation_dice for r in s1.itertuples()}
factor=pd.DataFrame([{'contrast':'E1 - E0 (pixel metric)','delta_validation_dice':v['E1']-v['E0']},{'contrast':'E2 - E0 (image routing)','delta_validation_dice':v['E2']-v['E0']},{'contrast':'E3 - E1 (routing with Local)','delta_validation_dice':v['E3']-v['E1']},{'contrast':'E3 - E2 (Local under routing)','delta_validation_dice':v['E3']-v['E2']},{'contrast':'E3 - E1 - E2 + E0 (interaction)','delta_validation_dice':v['E3']-v['E1']-v['E2']+v['E0']}])
factor.to_csv(A/'factorial_ablation.csv',index=False);factor.iloc[-1:].to_csv(A/'interaction_effect.csv',index=False)
# Per-case selected validation and training-case changes.
parts=[]
for tag,name in {**S1,**S2}.items():
 sm=summary(name); d=pd.read_csv(O/name/'metrics_per_case.csv'); best=int(sm['best_iteration']); d=d[(d.iteration==best)&(d.model=='student')].copy();d['experiment']=tag;parts.append(d)
pd.concat(parts,ignore_index=True).to_csv(A/'per_case_improvement.csv',index=False)
# Sampling table reports attempted primary-case draws and successful optimizer steps by drawn group.
sampling=[]
for tag,name in {**S1,**S2}.items():
 d=pd.read_csv(O/name/'training_curve.csv'); sm=summary(name)
 for group in ('high','low','uniform'):
  g=d[d.sampled_quality_group.astype(str).str.lower()==group]
  sampling.append({'experiment':tag,'group':group,'sampled_case_iterations':len(g),'successful_optimizer_updates_this_stage':int(pd.to_numeric(g.optimizer_step_executed,errors='coerce').fillna(0).sum()),'rows_with_effective_patches':int((pd.to_numeric(g.effective_patches,errors='coerce').fillna(0)>0).sum()) if 'effective_patches' in g else np.nan,'effective_patches_sum':int(pd.to_numeric(g.effective_patches,errors='coerce').fillna(0).sum()) if 'effective_patches' in g else np.nan,'runtime_seconds':sm.get('runtime_seconds'),'successful_steps_cumulative_checkpoint_counter':sm.get('successful_optimizer_steps')})
pd.DataFrame(sampling).to_csv(A/'sampling_comparison.csv',index=False)
for tag,name in {**S1,**S2}.items():
 od=O/name; sm=summary(name)
 resolved=json.loads((od/'resolved_config.json').read_text())
 with (od/'resolved_config.yaml').open('w',encoding='utf-8') as handle:yaml.safe_dump(resolved,handle,sort_keys=False,allow_unicode=True)
 group_frame=pd.DataFrame(sampling); group_frame[group_frame.experiment==tag].to_csv(od/'sampling_statistics.csv',index=False)
 pd.DataFrame([{'experiment':tag,'runtime_seconds':sm.get('runtime_seconds'),'final_iteration':sm.get('final_iteration'),'best_iteration':sm.get('best_iteration'),'best_validation_dice':sm.get('best_validation_dice'),'optimizer_updates_this_stage':int(pd.to_numeric(pd.read_csv(od/'training_curve.csv').optimizer_step_executed,errors='coerce').fillna(0).sum()),'successful_steps_cumulative_checkpoint_counter':sm.get('successful_optimizer_steps'),'ema_update_count':sm.get('ema_update_count'),'early_stop_reason':sm.get('early_stop_reason')}]).to_csv(od/'runtime_summary.csv',index=False)
 totals=sm.get('candidate_cache_totals',{})
 if totals:
  pd.DataFrame([{'experiment':tag,'candidate_cache_fingerprint':sm.get('candidate_cache_fingerprint'),'cache_dir':sm.get('candidate_cache_dir'),**totals}]).to_csv(od/'candidate_quality_summary.csv',index=False)
 elif tag=='S0':
  pd.DataFrame([{'experiment':tag,'candidate_type':kind,'candidate_status':'not_generated','reason':'S0 is reliable-region-only and does not run N1 low-confidence correction','candidate_voxels_micro':0,'cases_with_candidates':0,'cases_without_candidates':81} for kind in ('FN','FP')]).to_csv(od/'candidate_quality_summary.csv',index=False)
# Stage2 overall test-facing selection table is reserved for frozen Test44 summary; label internal values clearly.
all_internal=pd.concat([s1.assign(stage='Stage1'),s2.assign(stage='Stage2')],ignore_index=True)
all_internal.to_csv(A/'internal_validation_comparison.csv',index=False)
# Plot metric trajectories, keeping validation metrics only.
def plot_curves(groups, filename, title):
 fig,axs=plt.subplots(2,3,figsize=(15,8),constrained_layout=True); axs=axs.ravel(); metrics=[('mean_dice','Dice'),('mean_miou_two_class','mIoU (2 class)'),('mean_precision','Precision'),('mean_recall','Recall'),('mean_predicted_volume_mm3','Predicted volume (mm³)')]
 for tag,name in groups.items():
  d=curve(name); d=d[(d.model=='student')&(d.group=='validation')]
  best=int(summary(name)['best_iteration'])
  for ax,(col,label) in zip(axs,metrics):
   ax.plot(d.iteration,d[col],marker='o',ms=2,label=tag); ax.scatter([best],[float(d.loc[d.iteration==best,col].iloc[0])],s=35,marker='*')
 for ax,(_,label) in zip(axs,metrics): ax.set_title(label);ax.set_xlabel('Global iteration');ax.grid(alpha=.25)
 handles,labels=axs[0].get_legend_handles_labels();axs[5].axis('off');axs[5].legend(handles,labels,loc='center',ncol=2,frameon=False)
 fig.suptitle(title);fig.savefig(FIG/(filename+'.png'),dpi=220);fig.savefig(FIG/(filename+'.svg'));plt.close(fig)
plot_curves(S1,'Fig3_stage1_curves','Stage1: Train101 internal validation (stars mark selected best checkpoints)')
plot_curves(S2,'Fig4_stage2_curves','Stage2: Train101 internal validation (stars mark selected best checkpoints)')
# Sampling counts and pre/post case Dice by P0 quality group.
fig,axs=plt.subplots(1,2,figsize=(12,5),constrained_layout=True)
names=['E2','E3','S0','S1','S2','S5']; mapping={'E2':S1['E2'],'E3':S1['E3'],'S0':S2['S0'],'S1':S2['S1'],'S2':S2['S2'],'S5':S2['S5_E2_N1_H75']}
for g,off,color in [('high',-.18,'#2468a2'),('low',.18,'#dc7f23')]:
 vals=[]
 for tag in names:
  d=pd.read_csv(O/mapping[tag]/'training_curve.csv');d=d[d.sampled_quality_group.astype(str).str.lower()==g]
  vals.append((int(len(d)),int(d.optimizer_step_executed.sum()) if 'optimizer_step_executed' in d else int((d.effective_patches>0).sum())))
 x=np.arange(len(names))+off;axs[0].bar(x,[z[0] for z in vals],.34,label=g.title(),color=color);axs[1].bar(x,[z[1] for z in vals],.34,label=g.title(),color=color)
for ax,t in zip(axs,['Case sampling events','Successful optimizer updates by sampled group']): ax.set_xticks(np.arange(len(names)),names);ax.set_title(t);ax.grid(axis='y',alpha=.25);ax.legend()
fig.savefig(FIG/'Fig5_sampling_counts.png',dpi=220);fig.savefig(FIG/'Fig5_sampling_counts.svg');plt.close(fig)
# High/low Train101 per-case Dice before vs selected best for Stage1 variants.
fig,ax=plt.subplots(figsize=(9,5),constrained_layout=True)
for tag,name in S1.items():
 d=pd.read_csv(O/name/'metrics_per_case.csv'); sm=summary(name); group_col='group'
 # Training case metrics only; compare iteration zero to best checkpoint by P0 high/low assignment.
 d=d[(d.model=='student')&d[group_col].astype(str).str.contains('train')]
 a=d[d.iteration==0].set_index('case_id');b=d[d.iteration==int(sm['best_iteration'])].set_index('case_id'); common=a.index.intersection(b.index)
 q=pd.read_csv(A/'quality_route_train101.csv'); q['case_id']=q.case_id.astype(str).str.replace('.nii.gz','',regex=False); q=q.set_index('case_id')
 for qual in ('high','low'):
  ids=[i for i in common if i.replace('.nii.gz','') in q.index and str(q.loc[i.replace('.nii.gz',''),'assigned_branch']).lower()==qual]
  if ids: ax.plot([tag+' '+qual],[b.loc[ids,'dice'].mean()-a.loc[ids,'dice'].mean()],'o',label=tag if qual=='high' else None,color={'high':'#2468a2','low':'#dc7f23'}[qual])
ax.axhline(0,color='black',lw=.8);ax.set_ylabel('Mean Train101 Dice change (best − iteration 0)');ax.set_title('Case-macro change by frozen P0 quality group');ax.grid(axis='y',alpha=.25)
ax.legend(handles=[plt.Line2D([0],[0],marker='o',color='#2468a2',label='High'),plt.Line2D([0],[0],marker='o',color='#dc7f23',label='Low')]);fig.savefig(FIG/'Fig5_quality_group_dice.png',dpi=220);fig.savefig(FIG/'Fig5_quality_group_dice.svg');plt.close(fig)
# Regional Stage2 gains from matching Stage1-best checkpoint. Report case-macro Dice derived from pooled confusion counts.
regional=[]
for tag,name,base_tag in [('S0',S2['S0'],'E3'),('S1',S2['S1'],'E3'),('S2',S2['S2'],'E3'),('S3',S2['S3'],'E1'),('S4',S2['S4'],'E0'),('S_ref',S2['S_ref'],'E_ref'),('S5_E2_N1_H75',S2['S5_E2_N1_H75'],'E2')]:
 d=pd.read_csv(O/name/'regional_gt_summary.csv'); st=int(summary(name)['start_iteration']); best=int(summary(name)['best_iteration']);
 for it,label in [(st,'stage1_start'),(best,'stage2_best')]:
  x=d[d.iteration==it]
  for region,g in x.groupby('region'):
   m={r.metric:r for r in g.itertuples()}
   tp=m.get('tp');fp=m.get('fp');fn=m.get('fn');
   if tp and fp and fn:
    denom=2*tp.micro+fp.micro+fn.micro
    regional.append({'experiment':tag,'region':region,'checkpoint':label,'iteration':it,'micro_dice':2*tp.micro/denom if denom else np.nan,'restored_original_fn':m.get('restored_original_fn').micro if m.get('restored_original_fn') else np.nan,'removed_original_fp':m.get('removed_original_fp').micro if m.get('removed_original_fp') else np.nan,'original_correct_foreground_destroyed':m.get('original_correct_foreground_destroyed').micro if m.get('original_correct_foreground_destroyed') else np.nan,'original_correct_background_destroyed':m.get('original_correct_background_destroyed').micro if m.get('original_correct_background_destroyed') else np.nan})
pd.DataFrame(regional).to_csv(A/'regional_stage2_summary.csv',index=False)
fig,axs=plt.subplots(1,2,figsize=(15,5),constrained_layout=True);ax=axs[0]
rd=pd.DataFrame(regional); focus=rd[rd.checkpoint.isin(['stage1_start','stage2_best'])]
for (exp,reg),g in focus.groupby(['experiment','region']):
 if exp in ('S0','S1','S2','S5_E2_N1_H75') and reg in ('R','UF','UB'):
  g=g.sort_values('checkpoint'); ax.plot([f'{exp}:{reg}'],[g.micro_dice.iloc[-1]-g.micro_dice.iloc[0]],'o',label=f'{exp} {reg}')
ax.axhline(0,color='black',lw=.8);ax.set_ylabel('Micro Dice change (best − Stage1 start)');ax.set_title('Regional Dice change');ax.grid(axis='y',alpha=.25);ax.tick_params(axis='x',rotation=45);ax.legend(ncol=3,fontsize=8)
ax=axs[1]; counts=['restored_original_fn','removed_original_fp','original_correct_foreground_destroyed','original_correct_background_destroyed']; labels=['FN recovered','FP removed','correct FG lost','correct BG lost']; xx=np.arange(len(counts)); width=.24
for j,exp in enumerate(['S0','S1','S2']):
 vals=[]
 for metric in counts:
  g=rd[(rd.experiment==exp)&(rd.region=='U')&(rd.checkpoint.isin(['stage1_start','stage2_best']))&(rd.metric==metric)] if 'metric' in rd else pd.DataFrame()
  vals.append(0)
 # Use the U ROI rows from the source regional audit, which stores micro error counts at each checkpoint.
 task=S2[exp]; raw=pd.read_csv(O/task/'regional_gt_summary.csv'); start=int(summary(task)['start_iteration']); best=int(summary(task)['best_iteration'])
 for k,metric in enumerate(counts):
  x=raw[(raw.region=='U')&(raw.metric==metric)]
  v0=float(x.loc[x.iteration==start,'micro'].iloc[0]) if (x.iteration==start).any() else 0
  v1=float(x.loc[x.iteration==best,'micro'].iloc[0]) if (x.iteration==best).any() else v0
  vals[k]=v1-v0
 ax.bar(xx+(j-1)*width,vals,width,label=exp)
ax.axhline(0,color='black',lw=.8);ax.set_xticks(xx,labels,rotation=25,ha='right');ax.set_ylabel('Change in voxel count');ax.set_title('Recovered and broken voxels (whole ROI)');ax.grid(axis='y',alpha=.25);ax.legend()
fig.suptitle('Stage2 regional audit; micro confusion counts');fig.savefig(FIG/'Fig6_region_changes.png',dpi=220);fig.savefig(FIG/'Fig6_region_changes.svg');plt.close(fig)
print('Wrote Train101 summary tables and Fig3–6.')
