#!/usr/bin/env python3
"""Bounded real-CUDA checks for attention bias, D1-D4 gates and D5 diagnostics."""
from __future__ import annotations
import argparse, json, os, random, sys
from pathlib import Path
import numpy as np
import torch, yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from cue_sfda.data import TargetVolumeStore, load_split
from cue_sfda.modeling import build_runtime
from cue_sfda.modeling.lora import lora_state_dict


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "configs/voxtell_dual/base.yaml")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--case", default="0008006851.nii.gz")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/voxtell_mlmp_20261221/smoke/cuda_probe.json")
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    cfg["experiment"]["gpu_id"] = int(args.gpu)
    cfg["experiment"]["output_dir"] = str(args.output.parent / "prompt_cache")
    cfg["model"]["prompt"] = cfg["prompts"]["hcc"][0]
    cfg["model"]["lora_rank"] = int(cfg["model"]["rank"])
    cfg["model"]["lora_alpha"] = float(cfg["model"]["alpha"])
    cfg["model"]["lora_dropout"] = float(cfg["model"]["dropout"])
    cfg["model"]["lora_linear_targets"] = ["text_projection", "final_mask_projection"]
    torch.manual_seed(42); random.seed(42); np.random.seed(42)
    torch.cuda.set_device(int(args.gpu))
    runtime = build_runtime(cfg, args.output.parent / "prompt_cache")
    train, _ = load_split(cfg["data"]["image_dir"], cfg["data"]["split_json"])
    case = next(item for item in train if item.name == args.case)
    store = TargetVolumeStore(tuple(cfg["data"]["patch_size"]), cache_size=1)
    volume, slicers = store.sliding_window(case, .5)
    patch = store.extract_patch(volume, slicers[0]).unsqueeze(0).to(runtime.device)
    runtime.model.eval()
    use_amp = runtime.device.type == "cuda"
    state = lora_state_dict(runtime.model)
    source = runtime.model.source_model
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
        reference, diagnostics = runtime.model(patch, runtime.embedding, return_features=True, return_diagnostics=True)
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
        query = source.project_to_decoder_channels[0](diagnostics["mask_embedding"])
    d5 = torch.einsum("bcdhw,bc->bdhw", diagnostics["d5_pre_head"][:, 0], query[:, 0])
    d5_error = float((d5 - reference[:, 0].float()).abs().max().cpu())
    if d5_error > .05:
        raise AssertionError(f"D5 feature/vector identity failed: {d5_error}")
    memory_tokens = int(np.prod(source.DECODER_CONFIGS[source.selected_decoder_layer]["shape"]))
    zero_bias = torch.zeros((1, memory_tokens), device=runtime.device, dtype=torch.float16)
    runtime.model.set_forward_context(memory_attention_bias=zero_bias)
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
        zero_bias_logits = runtime.model(patch, runtime.embedding)
    zero_error = float((zero_bias_logits - reference).abs().max().cpu())
    if zero_error > 1e-5:
        raise AssertionError(f"Zero additive attention bias was not identity: {zero_error}")
    nonuniform = torch.linspace(-2.0, 0.0, memory_tokens, device=runtime.device, dtype=torch.float16)[None]
    runtime.model.set_forward_context(memory_attention_bias=nonuniform)
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
        biased = runtime.model(patch, runtime.embedding)
    bias_change = float((biased - reference).abs().max().cpu())
    if not torch.isfinite(biased).all() or bias_change <= 1e-6:
        raise AssertionError(f"Nonuniform additive attention bias had no finite effect: {bias_change}")

    gate_diffs, gate_stats = {}, {}
    for label, mask in (("zero", torch.zeros((1, 1, *patch.shape[-3:]), device=runtime.device)),
                        ("one", torch.ones((1, 1, *patch.shape[-3:]), device=runtime.device)),
                        ("local", torch.zeros((1, 1, *patch.shape[-3:]), device=runtime.device))):
        if label == "local": mask[:, :, 48:144, 48:144, 48:144] = 1
        runtime.model.set_forward_context(gate=mask, w_reference_state=state, gate_variant="smoke")
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            gated = runtime.model(patch, runtime.embedding)
        gate_diffs[label] = float((gated - reference).abs().max().cpu())
        gate_stats[label] = runtime.model._forward_context.get("gate_stats", [])
        if not torch.isfinite(gated).all() or len(gate_stats[label]) != 4:
            raise AssertionError(f"D1-D4 gate forward failed for {label}")
        if label in {"zero", "one"} and gate_diffs[label] > 1e-5:
            raise AssertionError(f"Zero-increment gated branch changed W at step 0 ({label}): {gate_diffs[label]}")
    runtime.model.clear_forward_context()
    result = {"status": "passed", "case_id": case.name, "logical_device": str(runtime.device),
              "external_voxtell_model": str(Path(__import__("voxtell.model.voxtell_model", fromlist=["__file__"]).__file__).resolve()),
              "d5_identity_max_abs": d5_error, "zero_attention_bias_max_abs": zero_error,
              "nonuniform_attention_bias_max_change": bias_change,
              "gate_max_changes": gate_diffs, "gate_stats": gate_stats,
              "peak_allocated_mib": torch.cuda.max_memory_allocated(runtime.device) / 1024**2,
              "prompt_forwards": 7}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__": raise SystemExit(main())
