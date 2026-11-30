#!/usr/bin/env python3
"""Queue A3 after an A1 arm completes; resume A3 after an early exit."""
import json, os, shutil, subprocess, sys, time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
QUEUE=ROOT/'analysis/hierarchical_stability/experiment_queue.json'
LOG=ROOT/'analysis/hierarchical_stability/auto_launch_A3.log'
A3_ID='A3_lr1e-5_stepcap5e-4'
A3_CONFIG=ROOT/'configs/hierarchical_A3_lr1e-5_stepcap5e-4.yaml'
A3_OUTPUT=ROOT/'outputs/hierarchical_stability/A3_lr1e-5_stepcap5e-4'
A3_CACHE=A3_OUTPUT/'dynamic_hard_cache'
SOURCE_CACHE=ROOT/'outputs/hierarchical_stability/A1_lr5e-6/dynamic_hard_cache'
GT='/data/hilab/datasets/WCH_MRI145/DWI/labels'

def note(message):
    with LOG.open('a') as f: f.write(time.strftime('%Y-%m-%d %H:%M:%S %Z ')+message+'\n'); f.flush()
def loadq(): return json.loads(QUEUE.read_text())
def alive(pid):
    try: return b'cue_sfda.cli train' in Path(f'/proc/{int(pid)}/cmdline').read_bytes().replace(b'\0', b' ')
    except (FileNotFoundError,ProcessLookupError,ValueError): return False
def free_gpus():
    out=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used','--format=csv,noheader,nounits'],text=True)
    return [int(x.split(',')[0].strip()) for x in out.splitlines() if int(x.split(',')[1].strip())<1000]
def clone_cache():
    if A3_CACHE.exists(): return
    A3_OUTPUT.mkdir(parents=True,exist_ok=True)
    subprocess.run(['cp','-al',str(SOURCE_CACHE),str(A3_CACHE)],check=True)
    for p in A3_CACHE.rglob('metadata.json'):
        source=SOURCE_CACHE/p.relative_to(A3_CACHE);p.unlink();shutil.copy2(source,p)
    note('Created A3 cache with hard-linked immutable case arrays and independent metadata')
def launch(gpu,resume=False):
    A3_OUTPUT.mkdir(parents=True,exist_ok=True)
    args=[sys.executable,'-u','-m','cue_sfda.cli','train','--config',str(A3_CONFIG),'--gt-path',GT,'--gpu-id','0']
    checkpoint=A3_OUTPUT/'checkpoints/latest.pt'
    if resume and checkpoint.exists(): args += ['--resume',str(checkpoint)]
    env=os.environ.copy();env['CUDA_VISIBLE_DEVICES']=str(gpu);env['PYTHONPATH']=str(ROOT/'src')+os.pathsep+env.get('PYTHONPATH','')
    log=(A3_OUTPUT/'run.log').open('a')
    proc=subprocess.Popen(args,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    q=loadq();a3=next(e for e in q['experiments'] if e['id']==A3_ID)
    a3.update(status='training_started_by_queue',physical_gpu=gpu,worker_pid=proc.pid,started_local=time.strftime('%Y-%m-%d %H:%M %Z'),execution_session_id=None)
    command=' '.join([f'CUDA_VISIBLE_DEVICES={gpu}','PYTHONPATH=src']+args);a3['command']=command;a3['resume']=command if '--resume' in args else None
    q['phase']='A3 parameter-update cap';q['last_reviewed_local']=time.strftime('%Y-%m-%d %H:%M %Z');QUEUE.write_text(json.dumps(q,indent=2)+'\n')
    note(f'started {A3_ID} pid={proc.pid} on physical GPU{gpu}; resume={resume}')
    return proc.pid
def main():
    note('watcher started; waiting for an A1 run to complete')
    while True:
        q=loadq();a3=next(e for e in q['experiments'] if e['id']==A3_ID)
        if a3.get('status')=='completed': note('A3 completed; watcher exiting');return
        if a3.get('worker_pid') and a3.get('status','').startswith('training') and not alive(a3['worker_pid']):
            summary=A3_OUTPUT/'training_summary.json';iterations=int(json.loads(summary.read_text()).get('iterations_completed',0)) if summary.exists() else 0
            if iterations>=2000:
                a3.update(status='completed',last_observed_iteration=iterations);q['last_reviewed_local']=time.strftime('%Y-%m-%d %H:%M %Z');QUEUE.write_text(json.dumps(q,indent=2)+'\n');note('A3 completed 2,000 iterations');return
            gpu=a3.get('physical_gpu')
            while True:
                available=free_gpus()
                if gpu in available: break
                gpu=available[0] if available else None
                if gpu is not None: break
                note('A3 exited early but GPU remains occupied; retrying in 60s');time.sleep(60)
            # Leave time for initialization errors to reach run.log and avoid
            # a rapid respawn loop if the worker cannot start.
            note('A3 worker exited before budget completion; waiting 60s before one resume attempt')
            time.sleep(60)
            launch(gpu,resume=True);continue
        if a3.get('status')=='queued_after_A1_GPU_frees':
            completed=[]
            for e in q['experiments']:
                if e['id'] not in {'A1_lr5e-6','A1_lr1e-6'}: continue
                if not e.get('worker_pid') or alive(e['worker_pid']): continue
                summary=ROOT/e['output_dir']/'training_summary.json'
                iterations=int(json.loads(summary.read_text()).get('iterations_completed',0)) if summary.exists() else 0
                if (
                    e.get('status') == 'stopped_collapse_gate'
                    or iterations >= int(e.get('iterations',2000))
                ):
                    completed.append(e)
            if completed:
                gpu=completed[0].get('physical_gpu')
                while True:
                    available=free_gpus()
                    if gpu in available: break
                    gpu=available[0] if available else None
                    if gpu is not None: break
                    note('A1 finished but GPU has not been released; retrying in 60s');time.sleep(60)
                clone_cache();launch(gpu,resume=False);continue
        time.sleep(60)
if __name__=='__main__': main()
