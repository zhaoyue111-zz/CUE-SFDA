#!/usr/bin/env python3
"""Build all W-best-bound probability, Local Dice, route and evidence caches."""
from __future__ import annotations
import argparse, hashlib, json, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

def sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda:f.read(1024*1024),b""): h.update(block)
    return h.hexdigest()

def run(*args): subprocess.run([sys.executable, *map(str,args)], cwd=ROOT, check=True)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--checkpoint",type=Path,required=True)
    ap.add_argument("--config",type=Path,default=ROOT/"configs/local_dice_research/base.yaml")
    ap.add_argument("--output",type=Path,required=True)
    ap.add_argument("--gpu-id",type=int,default=0)
    ap.add_argument("--skip-evidence-bank",action="store_true")
    a=ap.parse_args(); out=a.output.resolve(); out.mkdir(parents=True,exist_ok=True)
    views=out/"views"; pixel=out/"pixel_cache"; shared=out/"shared_cache"; bank=out/"evidence_bank.npz"
    checkpoint=a.checkpoint.resolve(); checkpoint_sha=sha(checkpoint)
    run(ROOT/"scripts/local_dice_research/build_views.py","--config",a.config.resolve(),"--stage-checkpoint",checkpoint,
        "--subset","train","--output",views,"--gpu-id",a.gpu_id)
    run(ROOT/"scripts/hierarchical_cross_modal_dice/prepare_training_cache.py","--metric","local_classaware_dice",
        "--kernel-size","1,5","--epsilon","1e-6","--lambda-image","0.2","--lambda-prompt","0.8",
        "--lambda-cross","0.0","--confidence-beta","0.0","--cache",views/"probabilities",
        "--out",pixel,"--gpu-id",a.gpu_id,"--resume")
    run(ROOT/"scripts/local_dice_research/build_shared_supervision.py","--config",a.config.resolve(),"--probabilities",
        views/"probabilities","--reliability",pixel,"--out",shared,"--checkpoint-sha256",checkpoint_sha,"--train-only")
    if not a.skip_evidence_bank:
        run(ROOT/"scripts/local_dice_research/build_evidence_bank.py","--config",a.config.resolve(),"--shared-cache",shared,
            "--checkpoint",checkpoint,"--output",bank,"--gpu-id",a.gpu_id)
    (out/"SUCCESS.json").write_text(json.dumps({"checkpoint_sha256":checkpoint_sha,"shared_cache":str(shared),
        "evidence_bank":None if a.skip_evidence_bank else str(bank),
        "subset":"Train101"},indent=2)+"\n")
    print(f"W-best assets ready: {out}")

if __name__=="__main__": main()
