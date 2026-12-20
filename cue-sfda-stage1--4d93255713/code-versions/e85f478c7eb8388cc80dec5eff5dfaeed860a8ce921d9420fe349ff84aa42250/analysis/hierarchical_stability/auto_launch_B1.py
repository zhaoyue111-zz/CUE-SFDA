#!/usr/bin/env python3
"""Run unified-sampling B1 High-only then Low-only arms as GPUs free."""
import json, os, shutil, subprocess, sys, time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
QUEUE=ROOT/'analysis/hierarchical_stability/experiment_queue.json'
LOG=ROOT/'analysis/hierarchical_stability/auto_launch_B1.log'
GT='/data/hilab/datasets/WCH_MRI145/DWI/labels'
SOURCE=ROOT/'outputs/hierarchical_stability/A1_lr5e-6/dynamic_hard_cache'
ARMS=[
 ('B1_high_only_lr5e-6','configs/B1_high_only_lr5e-6.yaml','outputs/hierarchical_stability/B1_high_only_lr5e-6'),
 ('B1_low_only_lr5e-6','configs/B1_low_only_lr5e-6.yaml','outputs/hierarchical_stability/B1_low_only_lr5e-6'),
]
def note(s):
 with LOG.open('a') as f:f.write(time.strftime('%Y-%m-%d %H:%M:%S %Z ')+s+'\n');f.flush()
def loadq():return json.loads(QUEUE.read_text())
def alive(pid):
 try:return b'cue_sfda.cli train' in Path(f'/proc/{int(pid)}/cmdline').read_bytes().replace(b'\0',b' ')
 except (FileNotFoundError,ProcessLookupError,ValueError):return False
def free_gpus():
 o=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used','--format=csv,noheader,nounits'],text=True)
 return [int(x.split(',')[0].strip()) for x in o.splitlines() if int(x.split(',')[1].strip())<1000]
def clone_cache(dst):
 cache=dst/'dynamic_hard_cache'
 if cache.exists():return
 dst.mkdir(parents=True,exist_ok=True);subprocess.run(['cp','-al',str(SOURCE),str(cache)],check=True)
 for meta in cache.rglob('metadata.json'):
  source=SOURCE/meta.relative_to(cache);meta.unlink();shutil.copy2(source,meta)
 note(f'Created immutable hard-linked cache for {dst.name}')
def launch(entry,gpu,resume):
 exp_id=entry['id'];config=ROOT/entry['config'];out=ROOT/entry['output_dir'];out.mkdir(parents=True,exist_ok=True)
 args=[sys.executable,'-u','-m','cue_sfda.cli','train','--config',str(config),'--gt-path',GT,'--gpu-id','0']
 checkpoint=out/'checkpoints/latest.pt'
 if resume and checkpoint.exists():args+=['--resume',str(checkpoint)]
 env=os.environ.copy();env['CUDA_VISIBLE_DEVICES']=str(gpu);env['PYTHONPATH']=str(ROOT/'src')+os.pathsep+env.get('PYTHONPATH','')
 log=(out/'run.log').open('a');proc=subprocess.Popen(args,cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,close_fds=True)
 q=loadq();e=next(x for x in q['experiments'] if x['id']==exp_id);cmd=' '.join([f'CUDA_VISIBLE_DEVICES={gpu}','PYTHONPATH=src']+args)
 e.update(status='training_started_by_queue',physical_gpu=gpu,worker_pid=proc.pid,started_local=time.strftime('%Y-%m-%d %H:%M %Z'),command=cmd,resume=cmd if '--resume' in args else None,execution_session_id=None)
 q['phase']=f'B1 single strategy: {exp_id}';q['last_reviewed_local']=time.strftime('%Y-%m-%d %H:%M %Z');QUEUE.write_text(json.dumps(q,indent=2)+'\n')
 note(f'started {exp_id} pid={proc.pid} GPU{gpu} resume={resume}')
def main():
 note('watcher started; B1 arms wait for A2 to start and a GPU to become idle')
 while True:
  q=loadq();a2=next(x for x in q['experiments'] if x['id']=='A2_cases4_lr5e-6')
  if not (a2.get('status')=='completed' or (a2.get('worker_pid') and alive(a2['worker_pid']))):time.sleep(60);continue
  all_done=True
  for exp_id,config,outdir in ARMS:
   e=next(x for x in loadq()['experiments'] if x['id']==exp_id);out=ROOT/outdir
   if e.get('status') in {'completed','stopped_collapse_gate'}:continue
   all_done=False
   if e.get('worker_pid') and e.get('status','').startswith('training'):
    if alive(e['worker_pid']):
     time.sleep(60);break
    summary=out/'training_summary.json';it=int(json.loads(summary.read_text()).get('iterations_completed',0)) if summary.exists() else 0
    if it>=2000:
     q=loadq();e=next(x for x in q['experiments'] if x['id']==exp_id);e.update(status='completed',last_observed_iteration=it);q['last_reviewed_local']=time.strftime('%Y-%m-%d %H:%M %Z');QUEUE.write_text(json.dumps(q,indent=2)+'\n');note(f'{exp_id} completed 2,000 visits');continue
   available=free_gpus()
   if available:
    dst=ROOT/outdir;clone_cache(dst);launch(e,available[0],resume=(dst/'checkpoints/latest.pt').exists());break
   time.sleep(60);break
  else:
   if all_done:note('both B1 arms completed; watcher exiting');return
if __name__=='__main__':main()
