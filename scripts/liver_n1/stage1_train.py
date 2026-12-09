#!/usr/bin/env python3
from __future__ import annotations
import argparse, hashlib, json, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))
from cue_sfda.config import load_config,validate_config
from cue_sfda.data import load_split
from cue_sfda.engine.otsu_ema_self_training import run_otsu_ema_self_training
from cue_sfda.modeling import build_runtime
from cue_sfda.utils import configure_logging,seed_everything
import torch

def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
 return h.hexdigest()
def main():
 p=argparse.ArgumentParser();p.add_argument('--config',type=Path,required=True);p.add_argument('--gpu-id',type=int,required=True);p.add_argument('--output-dir',type=Path,required=True);p.add_argument('--gt-path',type=Path,default=Path('/data/hilab/datasets/WCH_MRI145/DWI/liver'));a=p.parse_args()
 c=load_config(a.config);c['experiment']['gpu_id']=a.gpu_id;c['experiment']['output_dir']=str((ROOT/a.output_dir).resolve() if not a.output_dir.is_absolute() else a.output_dir.resolve());c['allow_ema_interval_search']=True
 if abs(float(c['model']['lora_alpha'])/int(c['model']['lora_rank'])-2.0)>1e-9:raise ValueError('Liver search preserves the reference LoRA alpha/rank ratio of 2')
 for sec,key in [('otsu_self_training','source_probability_dir'),('otsu_self_training','pixel_pe_cache_dir'),('otsu_self_training','p0_partition_scores_csv')]:
  v=Path(c[sec][key]);c[sec][key]=str((ROOT/v).resolve() if not v.is_absolute() else v.resolve())
 protected=c.get('liver_n1_protected',{})
 for key in ('partition_csv','map_dir'):
  if protected.get(key):
   v=Path(protected[key]);protected[key]=str((ROOT/v).resolve() if not v.is_absolute() else v.resolve())
 validate_config(c);out=Path(c['experiment']['output_dir']);out.mkdir(parents=True,exist_ok=True)
 train,test=load_split(c['data']['image_dir'],c['data']['split_json'])
 if (len(train),len(test))!=(101,44):raise ValueError(f'Expected Train101/Test44, got {len(train)}/{len(test)}')
 gt=a.gt_path.expanduser().resolve()
 if not gt.is_dir():raise FileNotFoundError(f'Liver GT path missing: {gt}')
 source=Path(c['model']['model_dir'])/'checkpoint_final.pth'
 contract_config={k:v for k,v in c.items() if not k.startswith('_')};contract_config['experiment']=dict(contract_config['experiment']);contract_config['experiment']['gpu_id']=None
 protected_enabled=bool(c.get('liver_n1_protected',{}).get('enabled',False))
 contract={'task':'liver-p3a-search','stage':'protected_stage1' if protected_enabled else 'stage1','prompt':'liver','source_checkpoint':str(source.resolve()),'source_checkpoint_sha256':sha(source),'config':contract_config,'gt_path':str(gt),'gt_role':'offline_evaluation_and_internal_validation_checkpoint_selection' if protected_enabled else 'evaluation_and_checkpoint_selection_only'}
 cp=out/'search_contract.json'
 if cp.exists() and json.loads(cp.read_text())!=contract:raise ValueError('Existing Stage1 experiment contract differs; refusing resume')
 if not cp.exists() and (any((out/'checkpoints').glob('iteration_*.pt')) or any((out/x).exists() for x in ('training_curve.csv','metrics_summary.csv','metrics_per_case.csv'))):raise ValueError('Existing Stage1 artifacts exist without contract; refusing ambiguous resume')
 if cp.exists() and not any((out/'checkpoints').glob('iteration_*.pt')) and any((out/x).exists() for x in ('training_curve.csv','metrics_summary.csv','metrics_per_case.csv')):raise ValueError('Stage1 curves exist without a resumable checkpoint')
 cp.write_text(json.dumps(contract,indent=2,sort_keys=True,default=str)+'\n')
 torch.cuda.set_device(a.gpu_id);seed_everything(int(c['experiment']['seed']));logger=configure_logging(out)
 runtime=build_runtime(c,out/'prompt_cache')
 result=run_otsu_ema_self_training(c,runtime,train,test,gt,out,logger)
 logger.info('Liver Stage1 complete: %s',json.dumps(result,sort_keys=True))
if __name__=='__main__':main()
