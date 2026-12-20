#!/usr/bin/env python3
"""Summarize the one-time frozen Test44 pass and create real-case figures."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import nibabel as nib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[2]; A=ROOT/'analysis/hierarchical_dice_self_training'; F=A/'figures'
TEST=A/'final_test'; IM=Path('/data/hilab/datasets/WCH_MRI145/DWI/images'); GT=Path('/data/hilab/datasets/WCH_MRI145/DWI/labels')
def main():
 p=TEST/'per_case_test44.csv'
 if not p.is_file(): raise SystemExit('Test44 task has not written per_case_test44.csv yet')
 d=pd.read_csv(p); lock=json.loads((TEST/'test_lock.json').read_text())
 case_col='case_id' if 'case_id' in d.columns else 'case'
 if d[case_col].nunique()!=44: raise SystemExit(f'Expected 44 unique test cases, found {d[case_col].nunique()}')
 if set(d[case_col].unique())!=set(lock['test_case_names']): raise SystemExit('Test case names disagree with frozen lock')
 d=d.rename(columns={case_col:'case_id'})
 # Reconstruct binary confusion and two-class mIoU from saved native-space masks/metrics.
 shapes={c:nib.load(str(GT/c)).shape for c in d.case_id.unique()}; d['total_voxels']=d.case_id.map({c:int(np.prod(s)) for c,s in shapes.items()})
 gtv=pd.to_numeric(d.ground_truth_voxels); pred=pd.to_numeric(d.predicted_voxels); rec=pd.to_numeric(d.recall).fillna(0)
 d['tp_reconstructed']=np.minimum(np.maximum(rec*gtv,0),np.minimum(gtv,pred)); d['fn_reconstructed']=np.maximum(0,gtv-d.tp_reconstructed);d['fp_reconstructed']=np.maximum(0,pred-d.tp_reconstructed);d['tn_reconstructed']=np.maximum(0,d.total_voxels-d.tp_reconstructed-d.fn_reconstructed-d.fp_reconstructed)
 d['background_iou']=d.tn_reconstructed/(d.tn_reconstructed+d.fp_reconstructed+d.fn_reconstructed).replace(0,np.nan)
 d['miou_two_class']=(pd.to_numeric(d.iou)+d.background_iou)/2
 d.to_csv(TEST/'per_case_test44.csv',index=False)
 metrics=['dice','iou','miou_two_class','precision','recall','hd95','asd','predicted_voxels','predicted_volume_mm3']
 rows=[]
 for (task,prompt),g in d.groupby(['task_id','prompt'],sort=True):
  r={'task_id':task,'prompt':prompt,'cases':len(g),'primary_prompt':prompt=='liver cancer'}
  for m in metrics:
   x=pd.to_numeric(g[m],errors='coerce');r[f'mean_{m}_all_cases']=x.mean()
   if m in ('hd95','asd'):
    finite=x[np.isfinite(x)];r[f'mean_{m}_finite_cases']=finite.mean() if len(finite) else np.nan;r[f'{m}_valid_cases']=len(finite);r[f'{m}_infinite_cases']=int(np.isinf(x).sum())
  r['empty_prediction_cases']=int(pd.to_numeric(g.empty_prediction).fillna(0).sum());r['empty_prediction_with_positive_gt_cases']=int(((pd.to_numeric(g.empty_prediction)>0)&(gtv.loc[g.index]>0)).sum())
  rows.append(r)
 summ=pd.DataFrame(rows);summ.to_csv(TEST/'summary_test44.csv',index=False)
 primary=summ[summ.primary_prompt].copy();primary.to_csv(A/'final_comparison.csv',index=False)
 summ[summ.task_id.str.startswith(('S0_','S1_','S2_','S3_','S4_','S_ref_'))].to_csv(A/'stage2_prompt_comparison.csv',index=False)
 # Frozen per-case deltas for every model relative to the source and E3 reference.
 primary_cases=d[d.prompt=='liver cancer']
 pvt=primary_cases.pivot_table(index='case_id',columns='task_id',values='dice',aggfunc='first').reset_index()
 for model in [c for c in pvt.columns if c!='case_id']:
  pvt[f'{model}_minus_Zero_shot']=pvt[model]-pvt['Zero_shot']
  if 'E3' in pvt:pvt[f'{model}_minus_E3']=pvt[model]-pvt['E3']
 pvt.to_csv(A/'per_case_improvement.csv',index=False)
 # Stage1/2 comparison tables join same-protocol internal selection with frozen final test.
 stage2_ids={'S0':'S0_E3','S1':'S1_E3_H75','S2':'S2_E3_H50','S3':'S3_E1_uniform','S4':'S4_E0_uniform','S_ref':'S_ref_Eref_uniform'}
 for src,mapping in [('stage1_comparison.csv',{k:k for k in ['E_ref','E0','E1','E2','E3']}),('stage2_comparison.csv',stage2_ids)]:
  tab=pd.read_csv(A/src);wanted=set(mapping.values());test=primary[primary.task_id.isin(wanted)].copy();test['experiment']=test.task_id.map({v:k for k,v in mapping.items()});tab.merge(test,on='experiment',how='left',suffixes=('_validation','_test')).to_csv(A/src,index=False)
 # Descriptive test factorial contrasts: use primary prompt and the fixed 5-run factorial.
 q=primary.set_index('task_id').mean_dice_all_cases
 fac=pd.DataFrame([{'contrast':'E1 - E0 (pixel metric)','delta_test_dice':q.get('E1',np.nan)-q.get('E0',np.nan)},{'contrast':'E2 - E0 (image routing)','delta_test_dice':q.get('E2',np.nan)-q.get('E0',np.nan)},{'contrast':'E3 - E1 (routing with Local)','delta_test_dice':q.get('E3',np.nan)-q.get('E1',np.nan)},{'contrast':'E3 - E2 (Local under routing)','delta_test_dice':q.get('E3',np.nan)-q.get('E2',np.nan)},{'contrast':'E3 - E1 - E2 + E0 (interaction)','delta_test_dice':q.get('E3',np.nan)-q.get('E1',np.nan)-q.get('E2',np.nan)+q.get('E0',np.nan)}])
 fac.to_csv(A/'test_factorial_ablation.csv',index=False)
 # Fig.7: same native MRI slice/GT and predictions across frozen models; representative bins use Zero-shot Dice descriptively.
 z=d[(d.task_id=='Zero_shot')&(d.prompt=='liver cancer')].copy().sort_values('dice'); z=z.reset_index(drop=True)
 candidates=[]
 for title,ix in [('low',int(.15*(len(z)-1))),('middle',len(z)//2),('high',int(.85*(len(z)-1)))]: candidates.append((title,z.iloc[ix].case_id))
 empty=z[pd.to_numeric(z.empty_prediction)>0]
 if len(empty): candidates.append(('empty Zero-shot',empty.sort_values('dice').iloc[0].case_id))
 # make selected case IDs unique, while retaining the empty case.
 seen=set(); picks=[]
 for title,case in candidates:
  if case not in seen: picks.append((title,case));seen.add(case)
 model_list=['Zero_shot','E_ref','E0','E1','E2','E3','S1_E3_H75']
 fig,axs=plt.subplots(len(picks),len(model_list)+2,figsize=(2.0*(len(model_list)+2),2.5*len(picks)),squeeze=False,constrained_layout=True)
 for row,(title,case) in enumerate(picks):
  img=nib.load(str(IM/case)).get_fdata(dtype=np.float32); gt=nib.load(str(GT/case)).get_fdata()>0
  # Choose one shared native axial slice with the largest annotated lesion area.
  areas=gt.sum(axis=(0,1)); sl=int(np.argmax(areas)) if areas.max()>0 else img.shape[2]//2
  plane=img[:,:,sl]; lo,hi=np.percentile(plane[np.isfinite(plane)],[1,99]); norm=np.clip((plane-lo)/max(hi-lo,1e-6),0,1)
  axs[row,0].imshow(norm.T,cmap='gray',origin='lower');axs[row,0].set_title(f'{title}\nMRI {case}, z={sl}');axs[row,1].imshow(norm.T,cmap='gray',origin='lower');axs[row,1].imshow(gt[:,:,sl].T,cmap=plt.cm.colors.ListedColormap(['none','#00e676']),alpha=.65,origin='lower');axs[row,1].set_title('GT overlay')
  for j,model in enumerate(model_list,start=2):
   path=TEST/model/'liver_cancer'/'predictions'/case
   ax=axs[row,j];ax.imshow(norm.T,cmap='gray',origin='lower')
   if path.is_file():
    predmask=nib.load(str(path)).get_fdata()>0
    if predmask.shape==img.shape: ax.imshow(predmask[:,:,sl].T,cmap=plt.cm.colors.ListedColormap(['none','#ff1744']),alpha=.62,origin='lower')
   ax.set_title(model)
  for ax in axs[row]:ax.axis('off')
 fig.suptitle('Fig.7 Frozen Test44 examples; same native MRI slice and ground truth overlay; red prediction, green GT',fontsize=13);fig.savefig(F/'Fig7_real_test_cases.png',dpi=240);fig.savefig(F/'Fig7_real_test_cases.svg');plt.close(fig)
 print(summ[summ.primary_prompt].to_string(index=False)); print('Wrote final comparison and Fig7.')
if __name__=='__main__':main()
