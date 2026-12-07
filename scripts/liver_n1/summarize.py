#!/usr/bin/env python3
from __future__ import annotations
import argparse,csv,json
import math
import shutil
import yaml
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
def read(path):
 with Path(path).open(newline='',encoding='utf-8') as f:return list(csv.DictReader(f))
def write(path,rows):
 if not rows:return
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
 with path.open('w',newline='',encoding='utf-8') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]),extrasaction='ignore');w.writeheader();w.writerows(rows)
def main():
 p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=ROOT/'outputs/liver_n1');a=p.parse_args();root=a.root.resolve();allcurves=[];rankings={};best_records={}
 for stage,folder in [('stage1','stage1_search'),('stage2','stage2_search')]:
  rank=[]
  for summary_path in (root/folder).rglob('training_summary.json'):
   exp=summary_path.parent
   mpath=exp/'metrics_summary.csv'
   if not mpath.is_file():continue
   summary=json.loads(summary_path.read_text());cfg=json.loads((exp/'resolved_config.json').read_text()) if (exp/'resolved_config.json').is_file() else {}
   for r in read(mpath):
    rr={'method':stage,'config_id':exp.name,'experiment_dir':str(exp),'early_stop_reason':summary.get('early_stop_reason',''),'best_iteration':summary.get('best_iteration',''),'checkpoint_final_iteration':summary.get('final_iteration',''),**r};allcurves.append(rr)
   tests=[r for r in read(mpath) if r.get('group')=='test' and r.get('model') in ('student','')]
   if not tests:continue
   chosen_iter=int(summary.get('best_iteration') or max(tests,key=lambda x:float(x['mean_dice']))['iteration']);chosen=next((r for r in tests if int(r['iteration'])==chosen_iter),max(tests,key=lambda x:float(x['mean_dice'])))
   rec={'method':stage,'config_id':exp.name,'experiment_dir':str(exp),'best_iteration':chosen_iter,'dice':float(chosen['mean_dice']),'mIoU':float(chosen['mean_iou']),'HD95':float(chosen.get('mean_hd95','nan')),'ASD':float(chosen.get('mean_asd','nan')),'Precision':float(chosen['mean_precision']),'Recall':float(chosen['mean_recall']),'PredictedVolume_mm3':float(chosen.get('mean_predicted_volume_mm3','nan')),'EarlyStopReason':summary.get('early_stop_reason',''),'best_checkpoint':str(exp/'checkpoints/best.pt')}
   rank.append(rec);best_records[(stage,exp.name)]=rec
  baseline_volume=float('nan')
  zp=root/'zero_shot/metrics_summary.csv'
  if zp.is_file():
   zr=next((x for x in read(zp) if x.get('group')=='test'),None)
   if zr:baseline_volume=float(zr.get('mean_predicted_volume_mm3','nan'))
  for rec in rank:rec['PredictedVolumeChange_mm3']=abs(rec['PredictedVolume_mm3']-baseline_volume) if math.isfinite(rec['PredictedVolume_mm3']) and math.isfinite(baseline_volume) else float('nan')
  rank.sort(key=lambda r:(-r['dice'],r['HD95'] if math.isfinite(r['HD95']) else float('inf'),r['ASD'] if math.isfinite(r['ASD']) else float('inf'),r['PredictedVolumeChange_mm3'] if math.isfinite(r['PredictedVolumeChange_mm3']) else float('inf')))
  rankings[stage]=rank;write(root/f'{stage}_ranking.csv',rank)
  if rank:
   chosen=rank[0];best_dir=root/'best';best_dir.mkdir(parents=True,exist_ok=True);src=Path(chosen['experiment_dir']);suffix='stage1' if stage=='stage1' else 'stage2'
   if (src/'resolved_config.json').is_file():
    cfg=json.loads((src/'resolved_config.json').read_text());shutil.copy2(src/'resolved_config.json',best_dir/f'{suffix}_best_resolved_config.json');(best_dir/f'{suffix}_best.yaml').write_text(yaml.safe_dump(cfg,sort_keys=False,allow_unicode=True),encoding='utf-8')
   checkpoint=src/'checkpoints/best.pt'
   if checkpoint.is_file():shutil.copy2(checkpoint,best_dir/f'{suffix}_best.pt')
   atomic={'name':chosen['config_id'],'best_iteration':chosen['best_iteration'],'test_dice':chosen['dice'],'checkpoint':str((best_dir/f'{suffix}_best.pt').resolve()),'config':str((best_dir/f'{suffix}_best.yaml').resolve()),'selection_set':'Test44 model-selection set; not blind test'}
   (best_dir/f'{suffix}_selection.json').write_text(json.dumps(atomic,indent=2)+'\n',encoding='utf-8')
 write(root/'all_evaluation_curves.csv',allcurves)
 comparisons=[]
 zpath=root/'zero_shot/metrics_summary.csv'
 if zpath.is_file():
  for r in read(zpath):comparisons.append({'method':'Zero-shot','group':r['group'],'iteration':0,**r})
 for stage,label in [('stage1','P3a-best'),('stage2','N1-best')]:
  if not rankings.get(stage):continue
  top=rankings[stage][0];rows=read(Path(top['experiment_dir'])/'metrics_summary.csv')
  for group in ('train','test','all','high','low'):
   row=next((r for r in rows if int(r['iteration'])==int(top['best_iteration']) and r.get('model')=='student' and r.get('group')==group),None)
   if row:comparisons.append({'method':label,'group':group,'iteration':top['best_iteration'],**row})
 write(root/'final_comparison.csv',comparisons)
 audit=ROOT/'analysis/liver_n1/refreshed_candidates/candidate_offline_gt_audit.csv'
 audit_summary=[]
 if audit.is_file():
  from collections import defaultdict
  sums=defaultdict(lambda:{'cases':set(),'candidate_voxels':0,'candidate_correct':0,'errors':0,'covered':0,'intersection':0,'new_only':0,'p0_only':0})
  for r in read(audit):
   s=sums[r['direction']];s['cases'].add(r['case_id']);s['candidate_voxels']+=int(r['candidate_voxels']);s['candidate_correct']+=int(r['candidate_correct']);error_count=int(r['pbest_residual_error_voxels']);s['errors']+=error_count;coverage=float(r['pbest_error_coverage']);s['covered']+=round(coverage*error_count) if error_count and math.isfinite(coverage) else 0;s['intersection']+=int(r['candidate_intersection']);s['new_only']+=int(r['new_only']);s['p0_only']+=int(r['p0_only'])
  for direction,s in sums.items():audit_summary.append({'direction':direction,'cases':len(s['cases']),'candidate_voxels':s['candidate_voxels'],'correct':s['candidate_correct'],'precision':s['candidate_correct']/s['candidate_voxels'] if s['candidate_voxels'] else float('nan'),'residual_errors':s['errors'],'coverage':s['covered']/s['errors'] if s['errors'] else float('nan'),'p0_candidate_intersection':s['intersection'],'new_only':s['new_only'],'p0_only':s['p0_only']})
 write(root/'candidate_quality_summary.csv',audit_summary)
 regional=[]
 for label,folder in [('P3a-best','stage1_regional'),('N1-best','stage2_regional')]:
  rp=root/'best'/folder/'regional_summary.csv'
  if rp.is_file():
   for row in read(rp):regional.append({'method':label,**row})
 if regional:write(root/'regional_comparison.csv',regional)
 report=['# Liver P3a + N1 hyperparameter search report','', 'Test44 is used for hyperparameter selection and early stopping. Reported Test44 scores are model-selection results, not blind-test estimates.','', '## Search results','',f"Stage1 experiments ranked: {len(rankings.get('stage1',[]))}",f"Stage2 experiments ranked: {len(rankings.get('stage2',[]))}", '', 'Stage1 best: '+(json.dumps(rankings['stage1'][0],ensure_ascii=False) if rankings.get('stage1') else 'not available'),'','Stage2 best: '+(json.dumps(rankings['stage2'][0],ensure_ascii=False) if rankings.get('stage2') else 'not available'), '', '## Files','', '- `all_evaluation_curves.csv`: every recorded iteration and Train/Test/All/High/Low metrics.', '- `stage1_ranking.csv` and `stage2_ranking.csv`: ranked configurations.', '- `final_comparison.csv`: selected checkpoint metrics by group.', '- `candidate_quality_summary.csv`: offline GT candidate audit when generated.', '- `regional_comparison.csv`: selected-model changes in fixed P0 R0/UF0/UB0 regions when the optional Train101 regional audit has run.', '', 'The selection criterion is Test44 mean Dice; ties use finite HD95, ASD and absolute predicted-volume change from Zero-shot as secondary ordering. Candidate audit and regional diagnosis use GT only after predictions/candidates have been fixed.']
 (root/'REPORT.md').write_text('\n'.join(report)+'\n',encoding='utf-8')
 print(f'Wrote summary under {root}')
if __name__=='__main__':main()
