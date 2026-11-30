#!/usr/bin/env python3
"""Launch and resume the queued local PE strategy experiment after A3 starts."""
import json,os,shutil,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
QUEUE=ROOT/'analysis/hierarchical_stability/experiment_queue.json'
LOG=ROOT/'analysis/hierarchical_stability/auto_launch_B2.log'
ID='B2_local_pe_strategy_lr5e-6'
CONFIG=ROOT/'configs/hierarchical_B2_local_pe_strategy_lr5e-6.yaml'
OUTPUT=ROOT/'outputs/hierarchical_stability/B2_local_pe_strategy_lr5e-6'
CACHE=OUTPUT/'dynamic_hard_cache'
SOURCE=ROOT/'outputs/hierarchical_stability/A1_lr5e-6/dynamic_hard_cache'
GT='/data/hilab/datasets/WCH_MRI145/DWI/labels'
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
 note('Created B2 cache with hard-linked immutable case arrays and independent metadata')
def launch(gpu,resume):
 OUTPUT.mkdir(parents=True,exist_ok=True)
 args=[sys.executable,'-u','-m','cue_sfda.cli','train','--config',str(CONFIG),'--gt-path',GT,'--gpu-id','0']
 if resume and (OUTPUT/'checkpoints/latest.pt').exists():args+=['--resume',str(OUTPUT/'checkpoints/latest.pt')]
 env=os.environ.copy();env['CUDA_VISIBLE_DEVICES']=str(gpu);env['PYTHONPATH']=str(ROOT/'src')+os.pathsep+env.get('PYTHONPATH','')
 log=(OUTPUT/'run.log').open('a');proc=subprocess.Popen(args,cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,close_fds=True)
 q=loadq();e=next(x for x in q['experiments'] if x['id']==ID);e.update(status='training_started_by_queue',physical_gpu=gpu,worker_pid=proc.pid,started_local=time.strftime('%Y-%m-%d %H:%M %Z'),execution_session_id=None)
 command=' '.join([f'CUDA_VISIBLE_DEVICES={gpu}','PYTHONPATH=src']+args);e['command']=command;e['resume']=command if '--resume' in args else None
 q['phase']='B2 local PE strategy';q['last_reviewed_local']=time.strftime('%Y-%m-%d %H:%M %Z');QUEUE.write_text(json.dumps(q,indent=2)+'\n');note(f'started {ID} pid={proc.pid} on physical GPU{gpu}; resume={resume}')
def main():
 note('watcher started; waiting for A3 start and an idle GPU')
 while True:
  q=loadq();b2=next(e for e in q['experiments'] if e['id']==ID);a3=next(e for e in q['experiments'] if e['id']=='A3_lr1e-5_stepcap5e-4')
  if b2.get('status')=='completed':note('B2 completed; watcher exiting');return
  if b2.get('status')=='stopped_collapse_gate':note('B2 stopped at the registered collapse gate; watcher exiting without restart');return
  if b2.get('worker_pid') and b2.get('status','').startswith('training') and not alive(b2['worker_pid']):
   summary=OUTPUT/'training_summary.json';it=int(json.loads(summary.read_text()).get('iterations_completed',0)) if summary.exists() else 0
   if it>=2000:
    b2.update(status='completed',last_observed_iteration=it);q['last_reviewed_local']=time.strftime('%Y-%m-%d %H:%M %Z');QUEUE.write_text(json.dumps(q,indent=2)+'\n');note('B2 completed 2,000 iterations');return
   target_gpu=b2.get('physical_gpu')
   while True:
    available=free_gpus()
    if target_gpu in available:break
    target_gpu=available[0] if available else None
    if target_gpu is not None:break
    note('B2 exited early but GPU remains occupied; retrying in 60s');time.sleep(60)
   launch(target_gpu,True);continue
  a3_started=bool(a3.get('worker_pid'))
  a3_ready=(a3.get('status')=='completed') or (a3_started and alive(a3['worker_pid']))
  if b2.get('status')=='queued_after_A3_starts_and_GPU_frees' and a3_ready:
   available=free_gpus()
   if available:
    clone_cache();launch(available[0],False);continue
  time.sleep(60)
if __name__=='__main__':main()
