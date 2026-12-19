#!/usr/bin/env python3
"""Write frozen multi-view probabilities bound to raw VoxTell or W-best."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from cue_sfda.data import TargetVolumeStore, load_split
from cue_sfda.method.augmentations import StrongViewGenerator
from cue_sfda.modeling import build_runtime, load_prompt_embedding
from cue_sfda.modeling.lora import load_lora_state_dict
from cue_sfda.utils import seed_everything
from run_image_level_benchmark import predict_group

PROMPTS = ["liver cancer", "liver tumor", "HCC", "hepatocellular carcinoma"]


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def atomic_npz(path: Path, **payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".{__import__('os').getpid()}.tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f, **payload); f.flush()
    tmp.replace(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=ROOT / "configs/response_routing_liver_cancer_E.yaml")
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--gpu-id", type=int, default=0)
    ap.add_argument("--stage-checkpoint", type=Path)
    ap.add_argument("--subset", choices=("train", "validation", "all"), default="all")
    ap.add_argument("--limit-cases", type=int)
    a = ap.parse_args()
    import yaml
    cfg = yaml.safe_load(a.config.read_text()); cfg["experiment"]["gpu_id"] = a.gpu_id
    torch.cuda.set_device(a.gpu_id); seed_everything(int(cfg["experiment"]["seed"]))
    train, val = load_split(cfg["data"]["image_dir"], cfg["data"]["split_json"])
    cases = train if a.subset == "train" else val if a.subset == "validation" else [*train, *val]
    cases = sorted(cases, key=lambda x: x.name)
    if a.limit_cases is not None: cases = cases[:a.limit_cases]
    out = a.output.resolve(); out.mkdir(parents=True, exist_ok=True)
    prob_dir = out / "probabilities"; prob_dir.mkdir(exist_ok=True)
    prompt_cache = out / "prompt_cache_fp16"
    runtime = build_runtime(cfg, prompt_cache)
    stage_ckpt = a.stage_checkpoint.resolve() if a.stage_checkpoint else None
    if stage_ckpt:
        payload = torch.load(stage_ckpt, map_location="cpu", weights_only=False)
        load_lora_state_dict(runtime.model, payload["student_lora_state"])
        checkpoint_sha = sha(stage_ckpt); source_kind = "stage_checkpoint"
    else:
        source = Path(cfg["model"]["model_dir"]) / "checkpoint_final.pth"
        checkpoint_sha = sha(source); source_kind = "raw_voxtell"
    for p in runtime.model.parameters(): p.requires_grad_(False)
    runtime.model.eval()
    embeddings = [runtime.embedding]
    for prompt in PROMPTS[1:]:
        embeddings.append(load_prompt_embedding(cfg, prompt, prompt_cache, runtime.device))
    store = TargetVolumeStore(tuple(cfg["data"]["patch_size"]), cache_size=1)
    views = StrongViewGenerator(cfg["method"], int(cfg["experiment"]["seed"]) + 1)
    amp = bool(cfg["model"].get("amp", True))
    for case in cases:
        cid = case.name.removesuffix(".nii.gz")
        target = prob_dir / f"{cid}.npz"
        if target.is_file():
            with np.load(target, allow_pickle=False) as z:
                old = json.loads(str(z["metadata"].item()))
            if old.get("model_checkpoint_sha256") == checkpoint_sha and old.get("prompts") == PROMPTS:
                continue
            raise ValueError(f"Existing probability cache binding differs: {target}; use a new directory")
        volume, slicers, geometry = store.sliding_window_with_geometry(case, float(cfg["train"]["tile_step_size"]))
        original = predict_group(runtime, store, volume, slicers, geometry, embeddings[0], amp,
                                 disable_lora=stage_ckpt is None)[0]
        image_views = predict_group(runtime, store, volume, slicers, geometry, embeddings[0], amp,
                                    views=views, view_count=int(cfg["method"]["num_views"]),
                                    disable_lora=stage_ckpt is None)
        prompt_views = np.concatenate([
            predict_group(runtime, store, volume, slicers, geometry, emb, amp,
                          disable_lora=stage_ckpt is None) for emb in embeddings
        ], axis=0)
        metadata = {"case_id": case.name, "prompts": PROMPTS, "image_view_count": len(image_views),
                    "prompt_view_count": len(prompt_views), "roi_shape": list(geometry["roi_shape"]),
                    "padded_shape": list(geometry["padded_shape"]),
                    "roi_slicer": [[int(s.start or 0), int(s.stop)] for s in geometry["roi_slicer"]],
                    "spacing": list(geometry["spacing"]), "tile_step_size": float(cfg["train"]["tile_step_size"]),
                    "checkpoint_kind": source_kind, "model_checkpoint_sha256": checkpoint_sha,
                    "model_checkpoint": str(stage_ckpt or (Path(cfg["model"]["model_dir"]) / "checkpoint_final.pth")),
                    "lora_enabled": bool(stage_ckpt), "gt_used": False}
        atomic_npz(target, case_id=np.asarray(case.name), original=original,
                   image_views=image_views, prompt_views=prompt_views,
                   metadata=np.asarray(json.dumps(metadata, sort_keys=True)))
        print(f"{case.name} {len(slicers)} patches", flush=True)
    manifest = {"schema": "local-dice-multiview-v1", "status": "complete" if len(list(prob_dir.glob('*.npz'))) == len(cases) else "partial",
                "source_kind": source_kind, "checkpoint": str(stage_ckpt or (Path(cfg["model"]["model_dir"]) / "checkpoint_final.pth")),
                "checkpoint_sha256": checkpoint_sha, "prompts": PROMPTS, "subset": a.subset,
                "case_count": len(list(prob_dir.glob('*.npz'))), "expected_case_count": len(cases),
                "tile_step_size": float(cfg["train"]["tile_step_size"]), "gt_used": False}
    (out / "experiment_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__": main()
