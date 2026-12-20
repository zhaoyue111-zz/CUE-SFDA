#!/usr/bin/env python3
"""Build new, protocol-bound raw VoxTell reliability and Stage W route caches."""
from __future__ import annotations
import argparse,json,subprocess,sys
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
RAW_PROBABILITIES=ROOT/"analysis/hierarchical_uncertainty/stage1_image_level/probabilities"

def run(*args): subprocess.run([sys.executable,*map(str,args)],cwd=ROOT,check=True)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--config",type=Path,default=ROOT/"configs/local_dice_research/base.yaml")
    ap.add_argument("--probabilities",type=Path,default=RAW_PROBABILITIES)
    ap.add_argument("--output",type=Path,default=ROOT/"analysis/local_dice_research_20261219_gt_correct/raw_assets")
    ap.add_argument("--gpu-id",type=int,default=0)
    a=ap.parse_args(); out=a.output.resolve(); out.mkdir(parents=True,exist_ok=True)
    import yaml
    sys.path.insert(0,str(ROOT/"src"))
    from cue_sfda.data import load_split
    cfg=yaml.safe_load(a.config.read_text())
    train,_=load_split(cfg["data"]["image_dir"],cfg["data"]["split_json"])
    if len(train)!=101: raise ValueError(f"Expected Train101, got {len(train)}")
    source=Path(cfg["model"]["model_dir"])/"checkpoint_final.pth"
    stat=source.stat()
    expected={c.name.removesuffix(".nii.gz") for c in train}
    files={p.stem:p for p in a.probabilities.resolve().glob("*.npz")}
    if set(files)!=expected: raise ValueError(f"Raw probability cache must contain exactly Train101: found={len(files)}, expected={len(expected)}")
    for cid,path in files.items():
        with np.load(path,allow_pickle=False) as z:
            meta=json.loads(str(z["metadata"].item()))
        recorded=meta.get("model_checkpoint")
        if meta.get("case_id") not in {cid,cid+".nii.gz"} or not isinstance(recorded,dict):
            raise ValueError(f"Missing generation-time raw checkpoint identity in {path.name}")
        if (Path(recorded["path"]).resolve()!=source.resolve() or recorded.get("size")!=stat.st_size
                or recorded.get("mtime_ns")!=stat.st_mtime_ns):
            raise ValueError(f"Raw probability source identity differs from current VoxTell checkpoint: {path.name}")
    pixel=out/"pixel_cache"; shared=out/"shared_cache"
    run(ROOT/"scripts/hierarchical_cross_modal_dice/prepare_training_cache.py","--metric","local_classaware_dice",
        "--kernel-size","1,5","--epsilon","1e-6","--lambda-image","0.2","--lambda-prompt","0.8",
        "--lambda-cross","0.0","--confidence-beta","0.0","--cache",a.probabilities.resolve(),
        "--out",pixel,"--gpu-id",a.gpu_id,"--resume")
    pixel_manifest=json.loads((pixel/"manifest.json").read_text())
    run(ROOT/"scripts/local_dice_research/build_shared_supervision.py","--config",a.config.resolve(),
        "--probabilities",a.probabilities.resolve(),"--reliability",pixel,"--out",shared,
        "--checkpoint-sha256",pixel_manifest["source_probability_identity"],"--train-only")
    (out/"SUCCESS.json").write_text(json.dumps({"source_probability_identity":pixel_manifest["source_probability_identity"],
        "pixel_manifest":str(pixel/"manifest.json"),"shared_manifest":str(shared/"manifest.json")},indent=2)+"\n")
    print(f"Raw Local Dice assets ready: {out}")

if __name__=="__main__":main()
