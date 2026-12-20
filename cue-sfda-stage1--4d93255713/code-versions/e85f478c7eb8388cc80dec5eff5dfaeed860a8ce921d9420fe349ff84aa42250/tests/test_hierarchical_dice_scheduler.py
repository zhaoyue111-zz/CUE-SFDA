import importlib.util
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
SCHED_PATH=ROOT/'scripts/hierarchical_dice_self_training/scheduler.py'
spec=importlib.util.spec_from_file_location('hcdc_scheduler_test',SCHED_PATH)
scheduler=importlib.util.module_from_spec(spec);spec.loader.exec_module(scheduler)


def test_scheduler_smoke_dependency_resume_state_and_two_workers(tmp_path):
    marker=tmp_path/'markers';marker.mkdir();queue=tmp_path/'queue.json'
    def command(name,delay):
        code="import pathlib,time; p=pathlib.Path(%r); time.sleep(%s); p.write_text('ok')"%(str(marker/name),delay)
        return [sys.executable,'-c',code]
    tasks=[{'task_id':'a','status':'pending','dependencies':[],'gpu':None,'command':command('a',.25),'retries':0},
           {'task_id':'b','status':'pending','dependencies':[],'gpu':None,'command':command('b',.25),'retries':0},
           {'task_id':'c','status':'pending','dependencies':['a','b'],'gpu':None,'command':[sys.executable,'-c',"import pathlib; assert pathlib.Path(%r).is_file() and pathlib.Path(%r).is_file(); pathlib.Path(%r).write_text('ok')"%(str(marker/'a'),str(marker/'b'),str(marker/'c'))],'retries':0}]
    queue.write_text(json.dumps({'tasks':tasks,'scheduler':{}}))
    scheduler.run_loop(queue,(0,1),.02)
    state=json.loads(queue.read_text())
    assert [t['status'] for t in state['tasks']]==['completed','completed','completed']
    assert state['tasks'][0]['gpu']!=state['tasks'][1]['gpu']
    assert (marker/'c').read_text()=='ok'
    assert state['scheduler']['stopped_at']
