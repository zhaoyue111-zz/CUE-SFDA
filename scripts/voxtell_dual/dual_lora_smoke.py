#!/usr/bin/env python3
"""One-case, one-patch VoxTell GPU checks for the dual-LoRA DWI P routes."""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.checkpoint import checkpoint

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts/voxtell_dual"))

from cue_sfda.dataset_io import TargetVolumeStore, load_split
from cue_sfda.engine.ema_self_training import SharedBackboneEMATeacher
from cue_sfda.engine.local_dice_training import _CheckpointedModule
from cue_sfda.engine.paired_training import PairedTrainingCache, pair_loss, recovery_loss
from cue_sfda.modeling import build_runtime, load_prompt_embedding
from cue_sfda.modeling.lora import configure_lora_route, lora_disabled
from train_group import read_route, select_parameters, sha256


def parameters_for(model, component: str):
    token = ".recovery_lora_" if component == "recovery" else ".lora_"
    return [(name, parameter) for name, parameter in model.named_parameters() if token in name]


def snapshot(model, component: str):
    return [parameter.detach().clone() for _name, parameter in parameters_for(model, component)]


def update_probe(runtime, optimizer, scaler, image, embedding, *, enabled, trainable):
    model = runtime.model
    configure_lora_route(model, enabled=enabled, trainable=trainable)
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast("cuda", dtype=torch.float16):
        logits = checkpoint(model, image, embedding, use_reentrant=False).float()
        loss = logits.mean()
    scaler.scale(loss).backward()
    scaler.unscale_(optimizer)
    norms, present = {}, {}
    before = {}
    for component in ("base", "recovery"):
        rows = parameters_for(model, component)
        present[component] = any(parameter.grad is not None for _name, parameter in rows)
        squared_norm = sum((
            parameter.grad.detach().float().square().sum()
            for _name, parameter in rows if parameter.grad is not None
        ), torch.zeros((), device=image.device))
        norms[component] = float(torch.sqrt(squared_norm).cpu())
        before[component] = snapshot(model, component)
    input_grad = image.grad
    scaler.step(optimizer)
    scaler.update()
    deltas = {component: float(torch.sqrt(sum(
        (parameter.detach().float() - old.float()).square().sum()
        for (_name, parameter), old in zip(parameters_for(model, component), before[component], strict=True)
    )).cpu()) for component in ("base", "recovery")}
    return {"loss": float(loss.detach().cpu()), "gradient_norms": norms,
            "gradient_present": present, "parameter_update_l2": deltas,
            "input_gradient_l2": (float(input_grad.detach().float().norm().cpu())
                                  if input_grad is not None else None)}


def read_real_patch(store, case, tile_step):
    volume, slicers = store.sliding_window(case, tile_step)
    patch = store.extract_patch(volume, slicers[0]).unsqueeze(0)
    return volume, slicers, patch


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "configs/voxtell_dual/dwi_dual_lora.yaml")
    parser.add_argument("--output", type=Path,
                        default=ROOT / "outputs/voxtell_dwi_dual_lora_20261227/preflight/dual_lora_smoke.json")
    parser.add_argument("--gpu", type=int, default=0,
                        help="CUDA device visible to this process; use CUDA_VISIBLE_DEVICES for physical mapping")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("Real DWI smoke requires a CUDA device")
    torch.cuda.set_device(int(args.gpu))
    device = torch.device("cuda", int(args.gpu))
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    seed = int(config["experiment"]["seed"])
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    prompts = list(config["prompts"]["hcc"])
    config["model"].update({
        "prompt": prompts[0],
        "lora_rank": int(config["model"]["rank"]),
        "lora_alpha": float(config["model"]["alpha"]),
        "lora_dropout": float(config["model"]["dropout"]),
        "lora_linear_targets": ["text_projection", "final_mask_projection"],
    })
    args.output = args.output.resolve()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    prompt_cache = args.output.parent / "prompt_cache"
    embeddings = [load_prompt_embedding(config, prompt, prompt_cache, device) for prompt in prompts]
    runtime = build_runtime(config, prompt_cache)
    runtime._rank = int(config["model"]["rank"])
    runtime._alpha = float(config["model"]["alpha"])
    names = select_parameters(runtime, "DWI_P_Split")
    decoder = runtime.model.source_model.decoder
    decoder.stages = torch.nn.ModuleList(_CheckpointedModule(module) for module in decoder.stages)
    decoder.transpconvs = torch.nn.ModuleList(_CheckpointedModule(module) for module in decoder.transpconvs)
    runtime.model.eval()
    train_cases, _validation_cases = load_split(config["data"]["image_dir"], config["data"]["split_json"])
    raw_supervision_dir = config.get("assets", {}).get("raw_supervision_dir")
    route_dir = (Path(raw_supervision_dir) if raw_supervision_dir else
                 Path(config["experiment"]["run_root"]) / "assets/hcc/raw")
    if not route_dir.is_absolute():
        route_dir = ROOT / route_dir
    route_path = route_dir.expanduser().resolve() / "case_route.csv"
    route, _quality = read_route(route_path, train_cases)
    high_case = next(case for case in train_cases if route[case.name] == "high")
    low_case = next(case for case in train_cases if route[case.name] == "low")
    store = TargetVolumeStore(tuple(config["data"]["patch_size"]), cache_size=1)
    _high_volume, _high_slicers, high_image = read_real_patch(
        store, high_case, float(config["train"]["tile_step_size"]))
    _low_volume, _low_slicers, low_image = read_real_patch(
        store, low_case, float(config["train"]["tile_step_size"]))
    high_image = high_image.to(device, non_blocking=True)
    low_image = low_image.to(device, non_blocking=True)

    torch.cuda.reset_peak_memory_stats(device)
    initial_identity = {}
    for label, image, branch in (("high_real", high_image, "high"), ("low_real", low_image, "low")):
        configure_lora_route(runtime.model, enabled=("base",), trainable=("base",))
        with torch.inference_mode(), lora_disabled(runtime.model), torch.autocast("cuda", dtype=torch.float16):
            raw = runtime.model(image, embeddings[0]).float()
        enabled = ("base",) if branch == "high" else ("base", "recovery")
        trainable = ("base",) if branch == "high" else ("recovery",)
        configure_lora_route(runtime.model, enabled=enabled, trainable=trainable)
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
            initial = runtime.model(image, embeddings[0]).float()
        difference = float((raw - initial).abs().max().cpu())
        if difference > 1e-5:
            raise AssertionError(f"Dual-LoRA step-zero identity failed on {label}: {difference}")
        initial_identity[label] = {"route": list(enabled), "max_abs_logit_difference": difference}

    teacher = SharedBackboneEMATeacher(runtime, float(config["experiment"]["ema_decay"]))
    teacher_routes = {}
    for label, image, enabled, trainable in (
        ("high", high_image, ("base",), ("base",)),
        ("low", low_image, ("base", "recovery"), ("recovery",)),
    ):
        configure_lora_route(runtime.model, enabled=enabled, trainable=trainable)
        with teacher.activate(), torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
            teacher_routes[label] = tuple(runtime.model(image, embeddings[0]).shape)
    if len(teacher.state_dict()) != len(runtime.trainable_parameters):
        raise AssertionError("EMA teacher does not hold both LoRA parameter sets")

    optimizer = torch.optim.AdamW(runtime.trainable_parameters,
                                  lr=float(config["train"]["learning_rate"]),
                                  weight_decay=float(config["train"]["weight_decay"]))
    scaler = torch.amp.GradScaler("cuda", enabled=True,
                                  init_scale=float(config["experiment"]["amp_init_scale"]))
    runtime.model.train()
    results = {
        "high_real_base_only": update_probe(
            runtime, optimizer, scaler, high_image, embeddings[0],
            enabled=("base",), trainable=("base",)),
        "low_real_p_split": update_probe(
            runtime, optimizer, scaler, low_image, embeddings[0],
            enabled=("base", "recovery"), trainable=("base", "recovery")),
        "low_real_p_isolate": update_probe(
            runtime, optimizer, scaler, low_image, embeddings[0],
            enabled=("base", "recovery"), trainable=("recovery",)),
    }
    if results["high_real_base_only"]["gradient_norms"]["recovery"] != 0.0:
        raise AssertionError("High-quality real case produced a Recovery gradient")
    if results["low_real_p_split"]["gradient_norms"]["base"] == 0.0 or results["low_real_p_split"]["gradient_norms"]["recovery"] == 0.0:
        raise AssertionError("P-Split low-quality real case did not update both adapters")
    if results["low_real_p_isolate"]["gradient_norms"]["base"] != 0.0 or results["low_real_p_isolate"]["parameter_update_l2"]["base"] != 0.0:
        raise AssertionError("P-Isolate changed Base LoRA on a low-quality real case")

    pair_cache = PairedTrainingCache(
        config["paired_training"]["cache_dir"], train_cases,
        expected_model_identity=str(json.loads((route_path.parent / "manifest.json").read_text())["source_model_identity"]),
        prompts=prompts, split_sha256=sha256(Path(config["data"]["split_json"])),
    )
    pair_case = next(case for case in train_cases if pair_cache.samples(case.name))
    sample = pair_cache.select(pair_case.name, 0)
    volume, slicers = store.sliding_window(pair_case, float(config["train"]["tile_step_size"]))
    expected = tuple((int(axis.start), int(axis.stop)) for axis in
                     (slice(*bounds) for bounds in sample.window))
    selected = next(slicer for slicer in slicers if tuple((int(axis.start), int(axis.stop)) for axis in slicer) == expected)
    x1 = store.extract_patch(volume, selected).unsqueeze(0).to(device)
    x0 = torch.from_numpy(np.ascontiguousarray(sample.x0)).to(device)[None, None]
    core = torch.from_numpy(np.ascontiguousarray(sample.core)).to(device).bool().reshape(-1)
    prompt_slot = list(sample.prompt_indices).index(0)
    raw_s0 = torch.tensor([sample.raw_s0[0]], device=device, dtype=torch.float32)
    raw_prompt_cache = Path(config["paired_training"]["cache_dir"]).expanduser().resolve() / "prompt_cache"
    cached_prompt = None
    for candidate in raw_prompt_cache.glob("*.pt"):
        payload = torch.load(candidate, map_location="cpu", weights_only=False)
        if payload.get("prompt") == prompts[0]:
            cached_prompt = payload["embedding"].to(device)
            break
    if cached_prompt is None:
        raise FileNotFoundError(f"Canonical frozen-raw prompt embedding not found for {prompts[0]!r}")
    was_training = runtime.model.training
    runtime.model.eval()
    try:
        with torch.inference_mode(), lora_disabled(runtime.model), torch.autocast("cuda", dtype=torch.float16):
            raw_control = runtime.model(x0, cached_prompt).float()[0, 0].reshape(-1)[core].mean()
    finally:
        runtime.model.train(was_training)
    raw_control_error = float((raw_control - raw_s0[0]).abs().cpu())
    configure_lora_route(runtime.model, enabled=("base", "recovery"), trainable=("recovery",))
    optimizer.zero_grad(set_to_none=True)
    alpha = float(sample.alpha)
    xa = x0 + alpha * (x1 - x0)
    with torch.autocast("cuda", dtype=torch.float16):
        weak_logits = checkpoint(runtime.model, xa, embeddings[0], use_reentrant=False).float()[0, 0].reshape(-1)[core]
        control_logits = checkpoint(runtime.model, x0, embeddings[0], use_reentrant=False).float()[0, 0].reshape(-1)[core]
        weak_logits = weak_logits.reshape(1, -1)
        control_logits = control_logits.reshape(1, -1)
        recovery_loss_value = recovery_loss(
            weak_logits, torch.from_numpy(np.ascontiguousarray(sample.raw_target[prompt_slot:prompt_slot + 1])).to(device))
        pair_loss_value, pair_details = pair_loss(
            weak_logits, control_logits,
            torch.tensor([sample.raw_s1[0]], device=device), raw_s0,
            torch.tensor([sample.raw_sa[0]], device=device),
        )
        auxiliary_loss = recovery_loss_value + pair_loss_value
    scaler.scale(auxiliary_loss).backward()
    scaler.unscale_(optimizer)
    base_pair_grad_sq = sum((
        parameter.grad.detach().float().square().sum()
        for _name, parameter in parameters_for(runtime.model, "base") if parameter.grad is not None
    ), torch.zeros((), device=device))
    recovery_pair_grad_sq = sum((
        parameter.grad.detach().float().square().sum()
        for _name, parameter in parameters_for(runtime.model, "recovery") if parameter.grad is not None
    ), torch.zeros((), device=device))
    base_pair_grad_norm = float(torch.sqrt(base_pair_grad_sq).cpu())
    recovery_pair_grad_norm = float(torch.sqrt(recovery_pair_grad_sq).cpu())
    if base_pair_grad_norm != 0.0 or recovery_pair_grad_norm == 0.0:
        raise AssertionError("Synthetic P pair must update Recovery only")
    pair_before = {component: snapshot(runtime.model, component)
                   for component in ("base", "recovery")}
    scaler.step(optimizer); scaler.update(); teacher.update()
    pair_update_l2 = {component: float(torch.sqrt(sum(
        (parameter.detach().float() - old.float()).square().sum()
        for (_name, parameter), old in zip(parameters_for(runtime.model, component),
                                           pair_before[component], strict=True)
    )).cpu()) for component in ("base", "recovery")}
    if pair_update_l2["base"] != 0.0 or pair_update_l2["recovery"] == 0.0:
        raise AssertionError("Synthetic P pair changed Base or failed to update Recovery")
    results["synthetic_p_pair_recovery_only"] = {
        "loss_recovery": float(recovery_loss_value.detach().cpu()),
        "loss_pair": float(pair_loss_value.detach().cpu()),
        "pair_details": pair_details,
        "base_gradient_norm": base_pair_grad_norm,
        "recovery_gradient_norm": recovery_pair_grad_norm,
        "parameter_update_l2": pair_update_l2,
        "raw_control_s0_abs_error": raw_control_error,
        "raw_control_logit_mean": float(raw_control.detach().cpu()),
        "raw_s0_frozen_cache_value": float(raw_s0[0].cpu()),
        "raw_reference_source": "immutable pair cache, raw VoxTell checkpoint identity verified",
        "ema_update_count": teacher.update_count,
    }
    peak_allocated = int(torch.cuda.max_memory_allocated(device))
    peak_reserved = int(torch.cuda.max_memory_reserved(device))
    if peak_allocated > 10_750 * 1024 * 1024:
        raise RuntimeError(f"Single 192^3 patch exceeded the 2080Ti safety budget: {peak_allocated} bytes")
    result = {
        "schema": "cue-sfda-dwi-dual-lora-gpu-smoke-v1", "status": "passed",
        "device": torch.cuda.get_device_name(device),
        "total_memory_bytes": int(torch.cuda.get_device_properties(device).total_memory),
        "peak_allocated_bytes": peak_allocated, "peak_reserved_bytes": peak_reserved,
        "patch_shape": list(high_image.shape), "trainable_parameter_count": len(names),
        "trainable_parameter_names_sha256": __import__("hashlib").sha256(
            "\n".join(names).encode()).hexdigest(),
        "initial_identity": initial_identity, "teacher_routes": teacher_routes,
        "real_and_pair_route_checks": results,
        "amp_enabled": scaler.is_enabled(), "gradient_checkpointing": True,
        "frozen_quality_route_sha256": sha256(route_path),
        "raw_supervision_manifest_gt_used": json.loads(
            (route_path.parent / "manifest.json").read_text(encoding="utf-8")).get("gt_used"),
    }
    if result["raw_supervision_manifest_gt_used"] is not False:
        raise AssertionError("Frozen quality route manifest is not explicitly GT-free")
    temporary = args.output.with_name(args.output.name + f".{os.getpid()}.writing")
    temporary.write_text(json.dumps(result, ensure_ascii=False, sort_keys=True,
                                    indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temporary, args.output)
    print(json.dumps({"status": result["status"], "device": result["device"],
                      "peak_allocated_bytes": peak_allocated,
                      "peak_reserved_bytes": peak_reserved, "output": str(args.output)},
                     sort_keys=True))


if __name__ == "__main__":
    main()
