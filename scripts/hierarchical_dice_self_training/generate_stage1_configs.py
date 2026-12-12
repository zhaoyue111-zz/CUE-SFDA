#!/usr/bin/env python3
from __future__ import annotations
import json,sys
from pathlib import Path
import yaml
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'src'))
from cue_sfda.config import validate_config
BASE=json.loads((ROOT/'outputs/ema_self_training/P3a/resolved_config.json').read_text())
P=ROOT/'analysis/hierarchical_dice_self_training'
CACHE=ROOT/'analysis/hierarchical_dice_self_training/pixel_caches'
OUT=ROOT/'configs/hierarchical_dice_self_training'

def build(local_fg=3,local_bg=5):
    specs={
      'E_ref':('pe_equal','uniform',None,'original PE 5:5; uniform case sampling'),
      'E0':('pe_82','uniform',None,'PE 2:8; uniform case sampling'),
      'E1':('local_selected','uniform',None,f'Class-aware Local Dice {local_fg}:{local_bg}; uniform case sampling'),
      'E2':('pe_82','quality',.75,'PE 2:8; High 75%/Low 25% group sampling'),
      'E3':('local_selected','quality',.75,f'Class-aware Local Dice {local_fg}:{local_bg}; High 75%/Low 25% group sampling'),
    }
    paths={
      'pe_equal':ROOT/'analysis/hierarchical_dice_self_training/pixel_caches/pe_equal',
      'pe_82':ROOT/'analysis/hierarchical_dice_self_training/pixel_caches/pe_82',
      'local_selected':ROOT/'analysis/hierarchical_dice_self_training/pixel_caches/local_selected',
    }
    OUT.mkdir(parents=True,exist_ok=True)
    for name,(cache,mode,hp,description) in specs.items():
        cfg=json.loads(json.dumps(BASE));cfg['experiment']['output_dir']=str(ROOT/f'outputs/hierarchical_dice_self_training/{name}')
        cfg['experiment']['seed']=42;cfg['experiment']['gpu_id']=0
        # The default 65536 FP16 scale overflowed on representative 3D P3a
        # patches before any update; retain dynamic scaling with a stable start.
        cfg['model']['amp_init_scale']=128.0
        cfg['method']['iterations']=1000;cfg['train']['early_stopping_patience']=5
        cfg['train']['validate_at_start']=True;cfg['train']['save_every']=30
        cfg['otsu_self_training']['pixel_pe_cache_dir']=str(paths[cache])
        cfg['liver_n1_search']={'enabled':True,'max_iterations':1000,'evaluation_every':30,'patience':5,'min_delta':0.0}
        cfg['liver_n1_protected']={'enabled':True,'partition_csv':str(P/'quality_route_case_names.csv'),'validation_high':12,'validation_low':8}
        cfg['liver_dice_protocol']={'defer_test_until_locked':True,'fit_validation_split_csv':str(P/'internal_split.csv'),'test_split_size':44}
        cfg['liver_quality_sampling']={'enabled':True,'mode':'quality_guided' if mode=='quality' else 'uniform','high_probability':hp if hp is not None else .75,'quality_route_csv':str(P/'quality_route_case_names.csv'),'fit_validation_split_csv':str(P/'internal_split.csv'),'seed':42}
        cfg['research_description']=description
        validate_config(cfg)
        (OUT/f'{name}.yaml').write_text(yaml.safe_dump(cfg,sort_keys=False,allow_unicode=True),encoding='utf-8')
    selection={'local_fg_kernel':local_fg,'local_bg_kernel':local_bg,'source':'analysis/hierarchical_dice_self_training/local_selection.json'}
    (OUT/'stage1_matrix.json').write_text(json.dumps(selection,indent=2)+'\n')
    print(f'Generated {len(specs)} validated configs with Local {local_fg}:{local_bg}')
if __name__=='__main__':
    import argparse
    ap=argparse.ArgumentParser();ap.add_argument('--local-fg',type=int,default=3);ap.add_argument('--local-bg',type=int,default=5);a=ap.parse_args();build(a.local_fg,a.local_bg)
