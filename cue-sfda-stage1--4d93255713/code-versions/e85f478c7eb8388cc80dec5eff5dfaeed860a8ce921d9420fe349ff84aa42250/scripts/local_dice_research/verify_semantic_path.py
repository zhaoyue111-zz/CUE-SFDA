#!/usr/bin/env python3
"""Small native VoxTell D5 gradient check for the B1 reference loss path."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
import torch
import torch.nn.functional as F
import yaml
from cue_sfda.data import TargetVolumeStore, load_split
from cue_sfda.modeling import build_runtime, load_prompt_embedding
from cue_sfda.modeling.lora import load_lora_state_dict


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=ROOT / "configs/local_dice_research/base.yaml")
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--gpu-id", type=int, default=0)
    args = ap.parse_args()
    cfg = yaml.safe_load(args.config.read_text()); cfg["experiment"]["gpu_id"] = args.gpu_id
    torch.cuda.set_device(args.gpu_id)
    train, _ = load_split(cfg["data"]["image_dir"], cfg["data"]["split_json"])
    train = sorted(train, key=lambda x: x.name)[:2]
    runtime = build_runtime(cfg, args.checkpoint.resolve().parent / "prompt_cache")
    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    load_lora_state_dict(runtime.model, payload["student_lora_state"])
    embedding = load_prompt_embedding(cfg, "liver cancer", args.checkpoint.resolve().parent / "prompt_cache", runtime.device)
    store = TargetVolumeStore(tuple(cfg["data"]["patch_size"]), cache_size=1)
    patches = []
    for case in train:
        volume, slicers = store.sliding_window(case, float(cfg["train"]["tile_step_size"]))
        patches.append(store.extract_patch(volume, slicers[0]).unsqueeze(0).to(runtime.device))
    amp = bool(cfg["model"].get("amp", True))
    source = runtime.model.source_model
    runtime.model.eval()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=amp):
        _, reference = source(patches[1], embedding, return_features=True)
        reference_visual = reference["d5_pre_head"][:, 0].float().mean(dim=(2, 3, 4))
        reference_prompt = source.project_to_decoder_channels[0](reference["mask_embedding"])[:, 0].float()
        reference_vector = F.normalize(F.normalize(reference_visual, dim=1) * F.normalize(reference_prompt, dim=1), dim=1).detach()
    runtime.model.train()
    with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
        _, query = source(patches[0], embedding, return_features=True)
        query_visual = query["d5_pre_head"][:, 0].float().mean(dim=(2, 3, 4))
        query_prompt = source.project_to_decoder_channels[0](query["mask_embedding"])[:, 0].float()
        query_vector = F.normalize(F.normalize(query_visual, dim=1) * F.normalize(query_prompt, dim=1), dim=1)
        semantic = F.smooth_l1_loss(query_vector, reference_vector)
    semantic.backward()
    grad_norm = torch.sqrt(sum((p.grad.float().square().sum() for p in runtime.trainable_parameters if p.grad is not None),
                               torch.zeros((), device=runtime.device)))
    if not torch.isfinite(semantic) or not torch.isfinite(grad_norm) or float(grad_norm) <= 0:
        grads = [(name, None if p.grad is None else float(p.grad.float().norm()))
                 for name, p in runtime.model.named_parameters() if p.requires_grad]
        raise RuntimeError(f"Native D5 query loss did not produce a finite LoRA gradient: loss={semantic.item()}, grad={grad_norm.item()}, query_grad={query.requires_grad}/{query.grad_fn}, grads={grads}")
    if reference["d5_pre_head"].requires_grad or reference["mask_embedding"].requires_grad:
        raise RuntimeError("W-best reference feature unexpectedly requires gradients")
    print({"native_feature": "d5_pre_head", "reference_detached": True,
           "query_lora_gradient_norm": float(grad_norm.detach()), "semantic_loss": float(semantic.detach())})


if __name__ == "__main__": main()
