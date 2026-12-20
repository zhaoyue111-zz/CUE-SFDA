#!/usr/bin/env python3
"""Create all-node metric and initial-Dice-stratum tables for N0-N4."""
import csv
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
ARMS={
 'N0':'outputs/cross_modal_consensus/N0_unified_dynamic_hard_v2',
 'N1':'outputs/cross_modal_consensus/N1_cross_modal_reconstruction',
 'N2':'outputs/cross_modal_consensus/N2_three_state_supervision',
 'N3':'outputs/cross_modal_consensus/N3_dynamic_memory_evolution',
 'N4':'outputs/cross_modal_consensus/N4_semantic_candidate_validation',
}
METRICS=('dice','iou','precision','recall','hd95','asd','predicted_voxels')
def rows(p):
 with p.open(newline='') as f:return list(csv.DictReader(f))
def main():
 base=ROOT/ARMS['N0']/'validation/iteration_000000/metrics_per_case.csv'
 if not base.exists():raise FileNotFoundError(base)
 base_rows=rows(base); baseline={r['case']:float(r['dice']) for r in base_rows}
 groups={case:('low' if dice<.1 else 'mid' if dice<.5 else 'high') for case,dice in baseline.items()}
 node_rows=[];case_rows=[]
 for arm,rel in ARMS.items():
  root=ROOT/rel/'validation'
  if not root.is_dir():continue
  for folder in sorted(root.glob('iteration_*')):
   metric_file=folder/'metrics_per_case.csv'
   if not metric_file.exists():continue
   data=rows(metric_file); iteration=int(folder.name.rsplit('_',1)[1])
   if {r['case'] for r in data}!=set(baseline):continue
   for r in data:
    case=r['case'];row={'arm':arm,'iteration':iteration,'case':case,'initial_dice':baseline[case],'initial_group':groups[case]}
    for m in METRICS:row[m]=float(r[m])
    case_rows.append(row)
   for group in ('all','low','mid','high'):
    selected=[r for r in data if group=='all' or groups[r['case']]==group]
    out={'arm':arm,'iteration':iteration,'group':group,'case_count':len(selected),'empty_predictions':sum(int(float(r['predicted_voxels'])==0) for r in selected)}
    for m in METRICS:
     vals=np.asarray([float(r[m]) for r in selected],dtype=float)
     out[f'mean_{m}']=float(np.mean(vals))
     if m in ('hd95','asd'):
      finite=vals[np.isfinite(vals)];out[f'finite_mean_{m}']=float(finite.mean()) if len(finite) else float('nan');out[f'finite_{m}_cases']=int(len(finite))
    node_rows.append(out)
 out=ROOT/'outputs/cross_modal_consensus/summary';out.mkdir(parents=True,exist_ok=True)
 for name,data in [('validation_nodes.csv',node_rows),('per_case_nodes.csv',case_rows)]:
  if data:
   with (out/name).open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
 print(f'wrote {len(node_rows)} aggregate rows and {len(case_rows)} per-case rows to {out}')
if __name__=='__main__':main()
