#!/usr/bin/env python3
import json,os,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
env=os.environ.copy();env['GPU_ID']=str(env.get('GPU_ID','0'));env['LOCAL_KERNELS']=env.get('LOCAL_KERNELS','3,5')
p=subprocess.run(['bash',str(ROOT/'scripts/hierarchical_dice_self_training/prepare_pixel_caches.sh')],cwd=ROOT,env=env)
if p.returncode:raise SystemExit(p.returncode)
for name in ('pe_equal','pe_82','local_selected'):
 d=ROOT/'analysis/hierarchical_dice_self_training/pixel_caches'/name
 files=list(d.glob('*.npz'))
 if len(files)!=101 or not (d/'contract.json').is_file():raise RuntimeError(f'Incomplete cache {name}: {len(files)}/101')
(ROOT/'analysis/hierarchical_dice_self_training/pixel_caches/SUCCESS').write_text(json.dumps({'status':'complete','cases':101,'local_kernels':env['LOCAL_KERNELS']},indent=2)+'\n')
