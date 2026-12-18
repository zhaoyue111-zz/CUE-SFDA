#!/usr/bin/env python3
"""Prepare resumable, immutable P3a@300 multiview probabilities (Train101 only)."""
from __future__ import annotations

import argparse, fcntl, hashlib, json, os, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
import numpy as np
import torch
import yaml
from cue_sfda.data import TargetVolumeStore, load_split
from cue_sfda.engine.otsu_ema_self_training import _case_id
from cue_sfda.engine.p3a_refreshed_supervision import SCHEMA, PROMPTS, pe300, refreshed_regions, sha256_file, fingerprint, roi_slicer_to_bounds, validate_p3a300_checkpoint_payload
from cue_sfda.method.augmentations import StrongViewGenerator
from cue_sfda.modeling import build_runtime, load_prompt_embedding
from cue_sfda.modeling.lora import load_lora_state_dict
from run_image_level_benchmark import predict_group, _prompt_cache_path


def atomic_npz(path, **arrays):
    tmp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f, **arrays); f.flush(); os.fsync(f.fileno())
    tmp.replace(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=ROOT / "configs/p3a_stage2_s1.yaml")
    ap.add_argument("--checkpoint", type=Path, default=ROOT / "outputs/ema_self_training/P3a/checkpoints/iteration_000300.pt")
    ap.add_argument("--output", type=Path, default=ROOT / "analysis/p3a_refreshed_views")
    ap.add_argument("--prompt-cache", type=Path, default=ROOT / "analysis/p3a_single_augmentation_20261201/benchmark/prompt_cache_fp16")
    ap.add_argument("--source-config", type=Path, default=ROOT / "analysis/hierarchical_uncertainty/stage1_image_level/resolved_config.json")
    ap.add_argument("--prompts", nargs=4, default=None, help="standard prompt followed by three alternates")
    ap.add_argument("--expected-iteration", type=int, default=300)
    ap.add_argument("--gpu-id", type=int, required=True)
    ap.add_argument("--devices", type=int, nargs="+")
    ap.add_argument("--limit-cases", type=int)
    ap.add_argument("--case-list", type=Path, help="Protocol split CSV; only rows with split=fit are generated")
    ap.add_argument("--validation-only", action="store_true", help="Generate label-free views for Test44 subgroup reporting")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    if args.force:
        raise ValueError("Immutable cache overwrite is prohibited; choose a new output directory")
    cfg = yaml.safe_load(args.config.read_text())
    prompts = list(args.prompts or PROMPTS)
    if len(prompts) != 4 or prompts[0] != str(cfg["model"]["prompt"]):
        raise ValueError("--prompts must contain four entries and start with model.prompt")
    cfg["experiment"]["gpu_id"] = args.gpu_id
    device_ids = args.devices or [args.gpu_id]
    if args.gpu_id not in device_ids:
        raise ValueError("--gpu-id must be listed in --devices")
    rank, world = device_ids.index(args.gpu_id), len(device_ids)
    torch.cuda.set_device(args.gpu_id)
    torch.manual_seed(int(cfg["experiment"]["seed"]))
    np.random.seed(int(cfg["experiment"]["seed"]))
    output = args.output.resolve(); probdir = output / "probabilities"; probdir.mkdir(parents=True, exist_ok=True)
    train, validation = load_split(cfg["data"]["image_dir"], cfg["data"]["split_json"])
    if len(train) != 101:
        raise ValueError(f"Expected the fixed Train101 split, found {len(train)} cases")
    cases = sorted(validation if args.validation_only else train, key=lambda c: c.name)
    if args.case_list and args.validation_only:
        raise ValueError("--case-list and --validation-only are exclusive")
    if args.case_list:
        import csv
        with args.case_list.open(newline="", encoding="utf-8") as f:
            selected={row["case_id"] for row in csv.DictReader(f) if row.get("split")=="fit"}
        if len(selected)!=81 or not selected.issubset({c.name for c in train}):
            raise ValueError("Internal Stage2 view preparation requires exactly the frozen fitting81 cases")
        cases=[c for c in cases if c.name in selected]
    if args.limit_cases is not None: cases = cases[:max(0, args.limit_cases)]
    if not args.checkpoint.is_file(): raise FileNotFoundError(args.checkpoint)
    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    validate_p3a300_checkpoint_payload(payload, expected_iteration=args.expected_iteration)
    if not isinstance(payload.get("student_lora_state"), dict) or not payload["student_lora_state"]:
        raise ValueError("Checkpoint must contain a nonempty student_lora_state")
    checkpoint_sha = sha256_file(args.checkpoint)
    source_cfg_path = args.source_config.resolve()
    source_cfg = json.loads(source_cfg_path.read_text())
    # Historical cache used the combined 10-view augmentation; retain those exact settings.
    if source_cfg["method"].get("uncertainty_view_mode", "combined") != "combined":
        raise ValueError("Historical Image views are not combined; refusing to change cache semantics")
    if list(cfg["data"]["patch_size"]) != [192, 192, 192] or list(source_cfg["data"]["patch_size"]) != [192, 192, 192]:
        raise ValueError("P3a refreshed views require the historical 192^3 patch size")
    if float(cfg["train"]["tile_step_size"]) != 0.5 or float(source_cfg["train"]["tile_step_size"]) != 0.5:
        raise ValueError("P3a refreshed views require the historical tile step size 0.5")
    method_cfg = dict(source_cfg["method"])
    for key in ("num_views", "mixup_alpha", "style_mix_probability", "noise_std", "gamma_range"):
        if key in cfg["method"] and cfg["method"][key] != method_cfg.get(key):
            raise ValueError(f"P3a stage-two {key} differs from historical Image views config")
    method_cfg["uncertainty_view_mode"] = "combined"
    views_signature = {"mode": "combined", "method": method_cfg, "prompts": prompts, "patch_size": cfg["data"]["patch_size"], "tile_step_size": cfg["train"]["tile_step_size"], "amp": bool(cfg["model"].get("amp", True)), "probability_dtype": "float32"}
    cache_contract = {"schema": SCHEMA, "checkpoint_sha256": checkpoint_sha, "checkpoint_iteration": int(args.expected_iteration), "historical_config_sha256": sha256_file(source_cfg_path), "view_signature": fingerprint(views_signature), "prompt_order": prompts, "pe_algorithm_version": "historical-p3a-log2-eps1e-6-v1", "otsu_algorithm_version": "cue-otsu-256-v1", "lora_enabled": True, "case_split": "Test44" if args.validation_only else ("fit81" if args.case_list else "Train101"), "case_names": sorted(case.name for case in cases)}
    manifest = output / "manifest.json"
    with (output / ".generation.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if manifest.exists():
            old = json.loads(manifest.read_text())
            if old.get("contract") != cache_contract: raise ValueError("Existing cache fingerprint differs; use a new cache directory")
        else:
            tmp = manifest.with_suffix(".tmp"); tmp.write_text(json.dumps({"contract": cache_contract, "expected_train_cases": len(cases), "case_split": "Test44" if args.validation_only else ("fit81" if args.case_list else "Train101"), "status": "incomplete"}, indent=2)); tmp.replace(manifest)
        fcntl.flock(lock, fcntl.LOCK_UN)
    prompt_cache = args.prompt_cache.expanduser().resolve()
    prompt_cache.mkdir(parents=True, exist_ok=True)
    runtime = build_runtime(cfg, prompt_cache)
    load_lora_state_dict(runtime.model, payload["student_lora_state"])
    for param in runtime.model.parameters(): param.requires_grad_(False)
    runtime.model.eval()
    embeddings = [runtime.embedding] + [load_prompt_embedding(cfg, p, prompt_cache, runtime.device) for p in prompts[1:]]
    store = TargetVolumeStore(tuple(cfg["data"]["patch_size"]), cache_size=1)
    amp = bool(cfg["model"].get("amp", True)) and runtime.device.type == "cuda"
    for case in (c for i, c in enumerate(cases) if i % world == rank):
        cid = _case_id(case.name); path = probdir / f"{cid}.npz"
        if path.is_file():
            try:
                with np.load(path, allow_pickle=False) as z:
                    meta = json.loads(str(z["metadata"].item()))
                    if meta.get("contract") == cache_contract and z["image_views"].shape[0] == 10 and z["prompt_views"].shape[0] == 4: continue
            except Exception: pass
            raise ValueError(f"Existing case cache is invalid or fingerprint-mismatched: {path}")
        # Case-local RNG makes resume/sharding independent of skipped cases.
        seed = int(hashlib.sha256(f"{cfg['experiment']['seed']}:{cid}".encode()).hexdigest()[:8], 16)
        image_views = StrongViewGenerator(method_cfg, seed)
        volume, slicers, geometry = store.sliding_window_with_geometry(case, float(cfg["train"]["tile_step_size"]))
        p300 = predict_group(runtime, store, volume, slicers, geometry, embeddings[0], amp, disable_lora=False)[0]
        image_probs = predict_group(runtime, store, volume, slicers, geometry, embeddings[0], amp, views=image_views, view_count=10, disable_lora=False)
        prompt_probs = np.concatenate([predict_group(runtime, store, volume, slicers, geometry, emb, amp, disable_lora=False) for emb in embeddings], axis=0)
        pe = pe300(image_probs, prompt_probs)
        valid = np.ones(p300.shape, dtype=bool); regions = refreshed_regions(p300, pe, valid)
        roi = roi_slicer_to_bounds(geometry["roi_slicer"])
        metadata = {"case_id": case.name, "schema": SCHEMA, "contract": cache_contract, "checkpoint_sha256": checkpoint_sha, "checkpoint_iteration": int(args.expected_iteration), "lora_enabled": True, "lora_state": "adapted student LoRA restored", "prompt_order": prompts, "view_seed": seed, "view_rng_strategy": "sha256(global_seed:case_id)", "image_view_mode": "combined", "image_view_count": 10, "prompt_view_count": 4, "probability_dtype": "float32", "pe_dtype": "float32", "roi_shape": list(geometry["roi_shape"]), "padded_shape": list(geometry["padded_shape"]), "roi_slicer": roi, "spacing": list(geometry["spacing"]), "patch_size": list(runtime.patch_size), "tile_step_size": float(cfg["train"]["tile_step_size"]), "otsu": regions["details"], "gt_used": False}
        # Probability precision follows historical cache float32; masks are packed by NPZ compression.
        atomic_npz(path, p300=p300.astype(np.float32), image_views=image_probs.astype(np.float32), prompt_views=prompt_probs.astype(np.float32), pe300=pe.astype(np.float32), reliable=regions["reliable"], uncertain=regions["uncertain"], uf=regions["uf"], ub=regions["ub"], valid=valid, metadata=np.asarray(json.dumps(metadata, sort_keys=True)))
    with (output / ".generation.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        done = []
        for case in sorted(cases, key=lambda c: c.name):
            p = probdir / f"{_case_id(case.name)}.npz"
            if p.exists(): done.append(case.name)
        if len(done) == len(cases):
            temp = manifest.with_suffix(".tmp"); temp.write_text(json.dumps({"contract": cache_contract, "expected_train_cases": len(cases), "case_split": "Test44" if args.validation_only else ("fit81" if args.case_list else "Train101"), "completed_cases": done, "status": "complete"}, indent=2)); temp.replace(manifest)
        fcntl.flock(lock, fcntl.LOCK_UN)
    print(f"rank={rank}/{world} wrote cache cases; global completion is recorded in {manifest}")

if __name__ == "__main__": main()
