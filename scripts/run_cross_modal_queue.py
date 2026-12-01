#!/usr/bin/env python3
"""Persistent N0-N4 runner with checkpoint/cache continuation after interruption."""
from __future__ import annotations
import json, os, signal, subprocess, sys, time
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
QUEUE=ROOT/'outputs/cross_modal_consensus/queue/experiment_queue.json'
CURRENT=None
GT='/data/hilab/datasets/WCH_MRI145/DWI/labels'
IMAGES='/data/hilab/datasets/WCH_MRI145/DWI/images'
SPLIT=Path(IMAGES).parent/'split.json'

def load(): return json.loads(QUEUE.read_text())
def save(q):
 t=QUEUE.with_suffix('.tmp');t.write_text(json.dumps(q,indent=2)+'\n');t.replace(QUEUE)
def alive(pid):
 try:
  pid=int(pid)
  os.kill(pid,0)
  # kill(pid, 0) reports zombies as present; treat an exited child as dead so
  # the durable queue can resume it from the latest checkpoint.
  stat=Path(f'/proc/{pid}/stat').read_text()
  state=stat.rsplit(')',1)[1].strip().split()[0]
  return state!='Z'
 except (ProcessLookupError,ValueError,TypeError): return False
 except OSError: return False
def done(output):
 p=ROOT/output/'training_summary.json'
 try:
  summary=json.loads(p.read_text())
  completed=int(summary.get('iterations_completed',0))
  if completed>=2000: return True
  # Dynamic-hard preserves the historical validation-based early stopping.
  # A stopped run is complete even when patience ends before the iteration cap.
  stopping=json.loads((ROOT/output/'early_stopping.json').read_text())
  return (stopping.get('stop_reason')=='early_stopping_patience'
          and stopping.get('stop_iteration') is not None
          and completed>=int(stopping['stop_iteration']))
 except (OSError,ValueError,TypeError): return False
def start(task, cmd, logpath):
 log=ROOT/logpath;log.parent.mkdir(parents=True,exist_ok=True)
 with log.open('a') as f: proc=subprocess.Popen(cmd,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
 task.update(pid=proc.pid,status='running',started_at=time.strftime('%Y-%m-%d %H:%M:%S %Z'),command=cmd)
 save(CURRENT)
 return proc.pid
def ensure_train(task, gpu):
 output=task['output']; config=task['config']
 if done(output): task.update(status='complete',pid=None); return
 if alive(task.get('pid')): return
 out=ROOT/output; latest=out/'checkpoints/latest.pt'
 cmd=[sys.executable,'-u','scripts/run_cue_sfda.py','train','--config',config,'--gt-path',GT,'--gpu-id',str(gpu)]
 if latest.is_file(): cmd += ['--resume',str(latest)]
 task.update(gpu=gpu,status='queued' if not latest.is_file() else 'resuming')
 start(task,cmd,f'{output}/train.log')
def link_initial_cache(source_output, target_output):
 source=ROOT/source_output/'dynamic_hard_cache'; target=ROOT/target_output/'dynamic_hard_cache'
 source_version=source/'version_0000'; target_version=target/'version_0000'
 if not (source_version/'metadata.json').is_file(): return False
 target_version.mkdir(parents=True,exist_ok=True)
 for src in source_version.rglob('*'):
  dst=target_version/src.relative_to(source_version)
  if src.is_dir(): dst.mkdir(parents=True,exist_ok=True)
  elif src.is_file() and not dst.exists(): dst.parent.mkdir(parents=True,exist_ok=True); os.link(src,dst)
 target.mkdir(parents=True,exist_ok=True)
 active=source/'metadata.json'
 if active.is_file() and not (target/'metadata.json').exists():
  initial=json.loads((source_version/'metadata.json').read_text())
  initial.update(active_version=0,cache_version=0,teacher_type='frozen_source')
  (target/'metadata.json').write_text(json.dumps(initial,indent=2,sort_keys=True)+'\n')
 return (target/'metadata.json').is_file()
def restore_historical_cache_pointer():
 path=ROOT/'outputs/hierarchical_dynamic/M0_aligned_dynamic_hard/dynamic_hard_cache/metadata.json'
 if not path.is_file(): return
 payload=json.loads(path.read_text())
 if (ROOT/'outputs/hierarchical_dynamic/M0_aligned_dynamic_hard/dynamic_hard_cache/version_0001/metadata.json').is_file():
  payload.update(active_version=1,cache_version=1,teacher_type='student_snapshot')
  tmp=path.with_suffix('.json.tmp');tmp.write_text(json.dumps(payload,indent=2,sort_keys=True));tmp.replace(path)
def gpu_for(tasks):
 used={int(t['gpu']) for t in tasks if t.get('status')=='running' and alive(t.get('pid')) and t.get('gpu') is not None}
 for gpu in (0,1):
  if gpu not in used:return gpu
 return None
def main():
 global CURRENT
 while True:
  q=load(); CURRENT=q; tasks={t['id']:t for t in q['tasks']}
  # Cache construction is case-atomic and the builder safely reuses finished cases.
  cache_task=tasks['N1_cache']; cache=ROOT/'outputs/cross_modal_consensus/shared_dynamic_hard_cache/version_0000'
  expected=101
  count=len(list((cache/'cases').glob('*.npz'))) if (cache/'cases').is_dir() else 0
  cache_task.update(completed_cases=count,total_cases=expected)
  if count<expected and not alive(cache_task.get('pid')):
   cache_task['status']='resuming_cache'
   start(cache_task,[sys.executable,'-u','scripts/build_cross_modal_cache.py','--config','configs/N1_cross_modal_reconstruction.yaml','--gpu-id','1'],'outputs/cross_modal_consensus/N1_cross_modal_reconstruction/cache_build.log')
  elif count==expected and not alive(cache_task.get('pid')) and (cache/'metadata.json').is_file():
   cache_task.update(completed_cases=count,pid=None)
   audit=ROOT/'outputs/cross_modal_consensus/N1_cross_modal_reconstruction/cache_quality_summary.json'
   if audit.is_file():
    cache_task.update(status='complete',audit_pid=None)
   elif alive(cache_task.get('audit_pid')):
    cache_task['status']='audit_running'
   else:
    cache_log=(ROOT/'outputs/cross_modal_consensus/N1_cross_modal_reconstruction/cache_audit.log').open('a')
    proc=subprocess.Popen([sys.executable,'-u','scripts/diagnose_cross_modal_cache.py','--cache','outputs/cross_modal_consensus/shared_dynamic_hard_cache','--images',IMAGES,'--labels',GT,'--out','outputs/cross_modal_consensus/N1_cross_modal_reconstruction'],cwd=ROOT,stdout=cache_log,stderr=subprocess.STDOUT,start_new_session=True)
    cache_task.update(status='audit_running',audit_pid=proc.pid,audit_started_at=time.strftime('%Y-%m-%d %H:%M:%S %Z'))
   q['tasks']=[tasks[k] for k in ('N0','N1_cache','N1','N2','N3','N4') if k in tasks];save(q)
  # N0 runs alongside cache generation and resumes from latest after quota/process loss.
  ensure_train(tasks['N0'],0)
  if tasks['N0'].get('status')=='complete': restore_historical_cache_pointer()
  if tasks['N1_cache'].get('status') in ('audit_running','complete'):
   # The cache targets are complete before audit; atomic compaction preserves every key training reads.
   # Run N1 while the CPU-side GT audit continues, keeping GPU 1 occupied.
   for name in ('N1','N2'):
    task=tasks[name]
    if task.get('status')=='complete' or (task.get('status')=='running' and alive(task.get('pid'))): continue
    gpu=gpu_for(list(tasks.values()))
    if gpu is None: break
    task['output']=f'outputs/cross_modal_consensus/{name}_'+('cross_modal_reconstruction' if name=='N1' else 'three_state_supervision')
    ensure_train(task,gpu)
  if done(tasks['N1'].get('output','')) and done(tasks['N2'].get('output','')):
   n3=tasks['N3']; source=ROOT/'outputs/cross_modal_consensus/shared_dynamic_hard_cache'; target=ROOT/'outputs/cross_modal_consensus/N3_dynamic_memory_evolution/dynamic_hard_cache'
   target.parent.mkdir(parents=True,exist_ok=True)
   for src in source.rglob('*'):
    dst=target/src.relative_to(source)
    if src.is_dir(): dst.mkdir(parents=True,exist_ok=True)
    elif src.is_file() and not dst.exists(): dst.parent.mkdir(parents=True,exist_ok=True); os.link(src,dst)
   if n3.get('output') is None:n3['output']='outputs/cross_modal_consensus/N3_dynamic_memory_evolution'
   ensure_train(n3,gpu_for(list(tasks.values())) or 0)
  if 'N4' in tasks:
   n4=tasks['N4']
   if link_initial_cache(n3.get('output','outputs/cross_modal_consensus/N3_dynamic_memory_evolution'), n4['output']):
    ensure_train(n4,gpu_for(list(tasks.values())) or 1)
  save(q)
  if all(tasks[k].get('status')=='complete' for k in ('N0','N1_cache','N1','N2','N3','N4') if k in tasks):
   subprocess.run([sys.executable,'scripts/summarize_cross_modal_results.py'],cwd=ROOT,check=True)
   return
  time.sleep(20)
if __name__=='__main__':main()
