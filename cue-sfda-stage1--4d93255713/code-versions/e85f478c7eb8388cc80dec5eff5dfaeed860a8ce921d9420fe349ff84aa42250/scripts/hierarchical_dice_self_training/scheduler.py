#!/usr/bin/env python3
"""Durable local two-GPU experiment queue. Child runners resume from their latest checkpoint."""
from __future__ import annotations
import argparse,fcntl,json,os,signal,subprocess,sys,time
from datetime import datetime,timezone
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
QUEUE=ROOT/'analysis/hierarchical_dice_self_training/experiment_queue.json'
LOGS=ROOT/'analysis/hierarchical_dice_self_training/logs'
LOCK=ROOT/'analysis/hierarchical_dice_self_training/scheduler.lock'

def now():return datetime.now(timezone.utc).isoformat(timespec='seconds')
def atomic(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix(path.suffix+f'.{os.getpid()}.tmp')
    with tmp.open('w') as f:json.dump(obj,f,indent=2,sort_keys=True);f.write('\n');f.flush();os.fsync(f.fileno())
    os.replace(tmp,path)
def alive(pid):
    if not pid:return False
    try:os.kill(int(pid),0);return True
    except ProcessLookupError:return False
    except PermissionError:return True
def process_meta(task):
    out=ROOT/task['output_dir'] if task.get('output_dir') else None
    # Non-training tasks (for example the frozen final test) may expose a
    # durable success marker without having an output_dir. Check it before
    # returning so a scheduler restart can recognize a finished child.
    if task.get('success_file') and (ROOT/task['success_file']).is_file():task['completion_marker']=True
    if not out:return
    curve=out/'training_curve.csv';
    if curve.is_file():
        try:
            import csv
            with curve.open(newline='') as f:rows=list(csv.DictReader(f))
            if rows:
                task['current_iteration']=int(rows[-1]['iteration'])
                from collections import Counter,defaultdict
                task['case_sample_counts']=dict(Counter(r.get('primary_case_id','') for r in rows if r.get('primary_case_id')))
                task['partner_access_counts']=dict(Counter(r.get('partner_case_id','') for r in rows if r.get('partner_case_id')))
                groups=Counter(r.get('sampled_quality_group','uniform') for r in rows)
                task['quality_group_sample_counts']=dict(groups)
                updates=defaultdict(int)
                for r in rows:
                    # The runner's successful_optimizer_steps is a cumulative
                    # counter; count per-iteration executed steps here.
                    try:updates[r.get('sampled_quality_group','uniform')]+=int(float(r.get('optimizer_step_executed',0)))
                    except (TypeError,ValueError):pass
                task['quality_group_successful_optimizer_steps']=dict(updates)
                effective=0
                for r in rows:
                    try:effective+=int(float(r.get('effective_patches',0) or 0))
                    except (TypeError,ValueError):pass
                task['effective_patch_total']=effective
        except Exception:pass
    ckpt=out/'checkpoints'
    if ckpt.is_dir():
        latest=sorted(ckpt.glob('iteration_*.pt'))
        if (ckpt/'latest.pt').is_file():task['latest_checkpoint']=str((ckpt/'latest.pt').relative_to(ROOT))
        elif latest:task['latest_checkpoint']=str(latest[-1].relative_to(ROOT))
        if (ckpt/'best.pt').is_file():task['best_checkpoint']=str((ckpt/'best.pt').relative_to(ROOT))
    summary=out/'metrics_summary.csv'
    if summary.is_file():
        try:
            import pandas as pd
            d=pd.read_csv(summary);d=d[(d['model']=='student')&(d['group']=='validation')]
            if len(d):task['latest_validation_dice']=float(d.iloc[-1]['mean_dice'])
            if len(d):task['best_validation_dice']=float(d['mean_dice'].max())
        except Exception:pass
    if task.get('success_file') and (ROOT/task['success_file']).is_file():task['completion_marker']=True
    if out and (out/'training_summary.json').is_file():task['completion_marker']=True

def run_loop(state_path=QUEUE,devices=(0,1),poll=3):
    LOCK.parent.mkdir(parents=True,exist_ok=True)
    lock=LOCK.open('w')
    try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:raise SystemExit('scheduler already running')
    state=json.loads(state_path.read_text());state['scheduler']={'pid':os.getpid(),'status':'running','started_at':state.get('scheduler',{}).get('started_at',now()),'heartbeat':now(),'devices':list(devices)}
    active={}
    # Reattach to persisted child processes after a scheduler restart.
    for task in state['tasks']:
        if task['status']=='running':
            pid=task.get('pid')
            if alive(pid):active[int(task['gpu'])]=(task,int(pid),None)
            else:
                process_meta(task)
                if task.get('completion_marker'):
                    task['status']='completed';task['pid']=None;task['updated_at']=now()
                else:
                    task['status']='pending';task['pid']=None;task['retries']=int(task.get('retries',0))+1;task['resume_after_interruption']=True;task['updated_at']=now()
    atomic(state_path,state)
    stop=False
    def shutdown(*_):
        nonlocal stop;stop=True
    signal.signal(signal.SIGTERM,shutdown);signal.signal(signal.SIGINT,shutdown)
    while not stop:
        for gpu,(task,pid,proc) in list(active.items()):
            process_meta(task);rc=proc.poll() if proc is not None else (0 if not alive(pid) and task.get('_reattached_done') else None)
            if proc is None and not alive(pid):rc=0 if task.get('completion_marker') else 1
            if rc is not None:
                task.pop('_reattached_done',None);task['return_code']=int(rc);task['finished_at']=now();task['pid']=None
                if rc==0:
                    task['status']='completed'
                    if task.get('output_dir'):
                        report=ROOT/task['output_dir']/'training_summary.json'
                        if report.is_file():
                            try:
                                task['summary']=json.loads(report.read_text())
                                if task['summary'].get('early_stop_reason','max_iterations')!='max_iterations':task['status']='early_stopped'
                            except Exception:pass
                elif int(task.get('retries',0))<3:
                    task['status']='pending';task['retries']=int(task.get('retries',0))+1;task['last_error']=f'runner exited {rc}; will resume from checkpoint'
                else:task['status']='failed';task['last_error']=f'runner exited {rc} after retries'
                task['updated_at']=now();del active[gpu]
        for task in state['tasks']:
            if task['status']!='pending':continue
            deps=[next(x for x in state['tasks'] if x['task_id']==dep) for dep in task.get('dependencies',[])]
            if any(dep['status'] in {'failed','blocked'} for dep in deps):
                task['status']='blocked';task['blocked_by']=[dep['task_id'] for dep in deps if dep['status'] in {'failed','blocked'}];task['updated_at']=now()
        for gpu in devices:
            if gpu in active:continue
            candidates=[t for t in state['tasks'] if t['status']=='pending' and all(next(x for x in state['tasks'] if x['task_id']==d)['status'] in {'completed','early_stopped'} for d in t.get('dependencies',[])) and (t.get('gpu') in (None,gpu))]
            if not candidates:continue
            task=candidates[0];task['gpu']=gpu;task['status']='running';task['started_at']=now();task['updated_at']=now();task['host_pid']=os.getpid()
            LOGS.mkdir(parents=True,exist_ok=True);log_path=LOGS/f"{task['task_id']}_gpu{gpu}.log"
            env=os.environ.copy();env.update(task.get('env',{}));env['CUDA_VISIBLE_DEVICES']=str(gpu);env['PYTHONUNBUFFERED']='1';env['PYTHONPATH']=str(ROOT/'src')+os.pathsep+env.get('PYTHONPATH','')
            with log_path.open('a') as log:
                log.write(f"\n[{now()}] launch GPU {gpu}: {task['command']}\n");log.flush()
                proc=subprocess.Popen(task['command'],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            task['pid']=proc.pid;task['log']=str(log_path.relative_to(ROOT));active[gpu]=(task,proc.pid,proc)
        state['scheduler']['heartbeat']=now();state['scheduler']['active_gpus']=sorted(active)
        atomic(state_path,state)
        if not active and all(t['status'] in {'completed','failed','blocked','early_stopped'} for t in state['tasks']):break
        time.sleep(poll)
    state['scheduler']['heartbeat']=now();state['scheduler']['stopped_at']=now();state['scheduler']['status']='finished' if all(t['status'] in {'completed','early_stopped','failed','blocked'} for t in state['tasks']) else 'stopped';atomic(state_path,state)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--queue',type=Path,default=QUEUE);ap.add_argument('--devices',type=int,nargs='+',default=[0,1]);ap.add_argument('--poll-seconds',type=float,default=3);ap.add_argument('--daemon',action='store_true');a=ap.parse_args()
    run_loop(a.queue,a.devices,a.poll_seconds)
if __name__=='__main__':main()
