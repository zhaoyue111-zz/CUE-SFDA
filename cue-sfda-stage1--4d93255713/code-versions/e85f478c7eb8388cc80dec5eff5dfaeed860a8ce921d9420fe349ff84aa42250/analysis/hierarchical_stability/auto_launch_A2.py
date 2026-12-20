#!/usr/bin/env python3
"""Launch and resume the batch-4 case-accumulation experiment."""
import json,os,shutil,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];QUEUE=ROOT/'analysis/hierarchical_stability/experiment_queue.json';LOG=ROOT/'analysis/hierarchical_stability/auto_launch_A2.log'
ID='A2_cases4_lr5e-6';CONFIG=ROOT/'configs/hierarchical_A2_cases4_lr5e-6.yaml';OUTPUT=ROOT/'outputs/hierarchical_stability/A2_cases4_lr5e-6';CACHE=OUTPUT/'dynamic_hard_cache';SOURCE=ROOT/'outputs/hierarchical_stability/A1_lr5e-6/dynamic_hard_cache';GT='/data/hilab/datasets/WCH_MRI145/DWI/labels'
def note(s):
 with LOG.open('a') as f:f.write(time.strftime('%Y-%m-%d %H:%M:%S %Z ')+s+'\n');f.flush()
def loadq():return json.loads(QUEUE.read_text())
def alive(pid):
 try:return b'cue_sfda.cli train' in Path(f'/proc/{int(pid)}/cmdline').read_bytes().replace(b'\0',b' ')
 except (FileNotFoundError,ProcessLookupError,ValueError):return False
def free_gpus():
 o=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used','--format=csv,noheader,nounits'],text=True)
 return [int(x.split(',')[0].strip()) for x in o.splitlines() if int(x.split(',')[1].strip())<1000]
def clone_cache():
 if CACHE.exists():return
 OUTPUT.mkdir(parents=True,exist_ok=True);subprocess.run(['cp','-al',str(SOURCE),str(CACHE)],check=True)
 for p in CACHE.rglob('metadata.json'):
  source=SOURCE/p.relative_to(CACHE);p.unlink();shutil.copy2(source,p)
 note('Created A2 cache with hard-linked immutable case arrays and independent metadata')
def launch(gpu,resume):
 OUTPUT.mkdir(parents=True,exist_ok=True);args=[sys.executable,'-u','-m','cue_sfda.cli','train','--config',str(CONFIG),'--gt-path',GT,'--gpu-id','0']
 if resume and (OUTPUT/'checkpoints/latest.pt').exists():args+=['--resume',str(OUTPUT/'checkpoints/latest.pt')]
 env=os.environ.copy();env['CUDA_VISIBLE_DEVICES']=str(gpu);env['PYTHONPATH']=str(ROOT/'src')+os.pathsep+env.get('PYTHONPATH','')
 log=(OUTPUT/'run.log').open('a');proc=subprocess.Popen(args,cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,close_fds=True)
 q=loadq();e=next(x for x in q['experiments'] if x['id']==ID);e.update(status='training_started_by_queue',physical_gpu=gpu,worker_pid=proc.pid,started_local=time.strftime('%Y-%m-%d %H:%M %Z'),execution_session_id=None)
 command=' '.join([f'CUDA_VISIBLE_DEVICES={gpu}','PYTHONPATH=src']+args);e['command']=command;e['resume']=command if '--resume' in args else None
 q['phase']='A2 batch-4 case gradient accumulation';q['last_reviewed_local']=time.strftime('%Y-%m-%d %H:%M %Z');QUEUE.write_text(json.dumps(q,indent=2)+'\n');note(f'started {ID} pid={proc.pid} on physical GPU{gpu}; resume={resume}')
def main():
 note('watcher started; waiting for B2 start/completion and an idle GPU')
 while True:
  q=loadq();a2=next(e for e in q['experiments'] if e['id']==ID);b2=next(e for e in q['experiments'] if e['id']=='B2_local_pe_strategy_lr5e-6')
  if a2.get('status') in {'completed','stopped_collapse_gate'}:note('A2 reached terminal status; watcher exiting without restart');return
  if a2.get('worker_pid') and a2.get('status','').startswith('training') and not alive(a2['worker_pid']):
   summary=OUTPUT/'training_summary.json';it=int(json.loads(summary.read_text()).get('iterations_completed',0)) if summary.exists() else 0
   if it>=2000:
    a2.update(status='completed',last_observed_iteration=it);q['last_reviewed_local']=time.strftime('%Y-%m-%d %H:%M %Z');QUEUE.write_text(json.dumps(q,indent=2)+'\n');note('A2 completed 2,000 iterations');return
   target=a2.get('physical_gpu')
   while True:
    available=free_gpus()
    if target in available:break
    target=available[0] if available else None
    if target is not None:break
    note('A2 exited early but GPU remains occupied; retrying in 60s');time.sleep(60)
   launch(target,True);continue
  b2_ready=(b2.get('status')=='completed') or (b2.get('worker_pid') and alive(b2['worker_pid']))
  if a2.get('status')=='queued_after_B2_starts_and_GPU_frees' and b2_ready:
   available=free_gpus()
   if available:clone_cache();launch(available[0],False);continue
  time.sleep(60)
if __name__=='__main__':main()
