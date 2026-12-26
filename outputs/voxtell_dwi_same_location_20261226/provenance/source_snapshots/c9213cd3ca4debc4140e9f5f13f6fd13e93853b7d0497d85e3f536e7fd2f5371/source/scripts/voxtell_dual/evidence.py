#!/usr/bin/env python3
"""Build label-free E evidence with raw organ prior, W attention bias and shifted grids."""
from __future__ import annotations

import argparse
import csv
import fcntl
import hashlib
import json
import os
import sys
from itertools import product
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import distance_transform_edt
from nnunetv2.inference.sliding_window_prediction import compute_steps_for_sliding_window

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts/voxtell_dual"))
from cue_sfda.data import TargetVolumeStore, load_split
from cue_sfda.benchmark.hcdc import global_pairwise_square_dice
from cue_sfda.modeling import build_runtime, load_prompt_embedding
from cue_sfda.modeling.voxtell import _prompt_cache_path
from assets import atomic_json, atomic_npz, case_cache_id, load_config, run_views, sha256


def shifted_grid(spatial_shape, patch_size, step_fraction):
    base_axes = compute_steps_for_sliding_window(tuple(spatial_shape), tuple(patch_size), float(step_fraction))
    base_axes = [list(map(int, axis)) for axis in base_axes]
    half_steps = [max(int(round((patch_size[i] * step_fraction) / 2)), 1) for i in range(3)]
    max_starts = [int(spatial_shape[i] - patch_size[i]) for i in range(3)]
    shifted_axes = []
    for axis in range(3):
        shifted_axes.append(sorted({min(max(value + half_steps[axis], 0), max_starts[axis])
                                    for value in base_axes[axis]}))
    base = [(d, h, w) for d, h, w in product(*base_axes)]
    base_set = set(base)
    shifted = [(d, h, w) for d, h, w in product(*shifted_axes) if (d, h, w) not in base_set]
    return base, shifted, half_steps


def _slice(start, patch_size):
    return tuple(slice(int(start[i]), int(start[i] + patch_size[i])) for i in range(3))


def _attention_bias(runtime, organ_patch, reliability):
    source = runtime.model.source_model
    spatial = tuple(int(v) for v in source.DECODER_CONFIGS[source.selected_decoder_layer]["shape"])
    pooled = F.adaptive_avg_pool3d(organ_patch.float(), spatial)
    # VoxTell memory is rearranged [D,H,W] -> [H,W,D] before flattening.
    memory_probability = pooled[0, 0].permute(1, 2, 0).contiguous().reshape(1, -1)
    bias = float(reliability) * torch.log(1e-6 + (1.0 - 1e-6) * memory_probability)
    if bias.numel() != int(np.prod(spatial)):
        raise RuntimeError("Attention-bias token order/shape mismatch")
    return bias


def organ_prior(liver_view_path: Path, hcc_meta: dict):
    with np.load(liver_view_path, allow_pickle=False) as archive:
        prompt_views = archive["prompt_views"].astype(np.float32, copy=False)
        meta = json.loads(str(archive["metadata"].item()))
    if prompt_views.shape[0] != 4:
        raise ValueError(f"Expected four independent organ prompt predictions: {liver_view_path}")
    if (meta.get("case_id") not in {hcc_meta["case_id"], case_cache_id(hcc_meta["case_id"])} or
            meta.get("roi_slicer") != hcc_meta.get("roi_slicer") or
            tuple(meta.get("padded_shape", ())) != tuple(hcc_meta.get("padded_shape", ())) or
            tuple(meta.get("roi_shape", ())) != tuple(hcc_meta.get("roi_shape", ()))):
        raise ValueError(f"HCC/organ geometry mismatch: {hcc_meta['case_id']}")
    organ = (prompt_views[0] + prompt_views[1]) * 0.5
    valid = np.isfinite(organ).all() and np.isfinite(prompt_views[:2]).all()
    empty = any(not np.any(prompt_views[index] >= 0.5) for index in (0, 1))
    reliability = float(global_pairwise_square_dice(prompt_views[:2], epsilon=1e-6)) if valid and not empty else 0.0
    if not np.isfinite(reliability):
        reliability = 0.0
    return organ.astype(np.float32), reliability, {"finite": bool(valid), "empty_prompt": bool(empty),
                                                   "fallback": bool(not valid or empty),
                                                   "reliability": reliability}


@torch.inference_mode()
def build_evidence(config: dict, output: Path, hcc_views: Path, organ_views: Path,
                   w_checkpoint: Path, gpu: int = 0):
    torch.cuda.set_device(int(gpu))
    train, validation = load_split(config["data"]["image_dir"], config["data"]["split_json"])
    cases = sorted([*train, *validation], key=lambda case: case.name)
    route_path = output.parent / "W" / "case_route.csv"
    route = {}
    with route_path.open("r", newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            route[row["case_id"]] = row.get("assigned_branch", "low")
    local = json.loads(json.dumps(config))
    local["model"]["prompt"] = config["prompts"]["hcc"][0]
    local["model"]["lora_rank"] = int(config["model"]["rank"])
    local["model"]["lora_alpha"] = float(config["model"]["alpha"])
    local["model"]["lora_dropout"] = float(config["model"]["dropout"])
    local["model"]["lora_linear_targets"] = ["text_projection", "final_mask_projection"]
    local["experiment"]["gpu_id"] = 0
    local["experiment"]["output_dir"] = str(output / "prompt_cache")
    prompt_cache = output / "prompt_cache"
    prompt_cache.mkdir(parents=True, exist_ok=True)
    prompt_list = list(config["prompts"]["hcc"]) + list(config["analysis"]["lesion_prompts"])
    for source_cache in (hcc_views / "prompt_cache_hcc_W_gpu0",
                         organ_views / "prompt_cache_liver_raw_gpu0"):
        if source_cache.is_dir():
            for source_path in source_cache.glob("*.pt"):
                destination = prompt_cache / source_path.name
                if not destination.exists():
                    import shutil
                    temporary = destination.with_name(destination.name + f".{os.getpid()}.writing")
                    shutil.copy2(source_path, temporary)
                    os.replace(temporary, destination)
    for prompt in prompt_list:
        load_prompt_embedding(local, prompt, prompt_cache, torch.device("cuda:0"))
    runtime = build_runtime(local, prompt_cache)
    payload = torch.load(w_checkpoint, map_location="cpu", weights_only=False)
    if payload.get("extra", {}).get("stage") != "W_rebuilt":
        raise ValueError("E evidence requires the shared W_rebuilt checkpoint")
    from cue_sfda.modeling.lora import load_lora_state_dict
    load_lora_state_dict(runtime.model, payload["student_lora_state"])
    runtime.model.eval()
    prompts = list(config["prompts"]["hcc"])
    embeddings = [runtime.embedding]
    for prompt in prompts[1:] + list(config["analysis"]["lesion_prompts"]):
        embeddings.append(load_prompt_embedding(local, prompt, prompt_cache, runtime.device))
    store = TargetVolumeStore(tuple(config["data"]["patch_size"]), cache_size=1)
    destination = output / "supervision"
    destination.mkdir(parents=True, exist_ok=True)
    rows = []
    checkpoint_hash = sha256(w_checkpoint)
    organ_manifest = json.loads((organ_views / "experiment_manifest.json").read_text(encoding="utf-8"))
    if organ_manifest.get("source") != "raw" or organ_manifest.get("task") != "liver":
        raise ValueError("E1 organ prior must bind to the frozen raw VoxTell Liver views")

    for case_index, case in enumerate(cases, start=1):
        cid = case_cache_id(case.name)
        hcc_path = hcc_views / "probabilities" / f"{cid}.npz"
        liver_path = organ_views / "probabilities" / f"{cid}.npz"
        with np.load(hcc_path, allow_pickle=False) as archive:
            hcc_meta = json.loads(str(archive["metadata"].item()))
        organ_roi, reliability, organ_status = organ_prior(liver_path, hcc_meta)
        volume, standard_slicers, geometry = store.sliding_window_with_geometry(
            case, float(config["data"]["tile_step_size"])
        )
        if tuple(geometry["padded_shape"]) != tuple(hcc_meta["padded_shape"]):
            raise ValueError(f"Evidence input geometry differs from frozen W views: {case.name}")
        roi = tuple(geometry["roi_slicer"])
        organ_padded = np.zeros(geometry["padded_shape"], dtype=np.float32)
        organ_padded[roi] = organ_roi
        organ_tensor = torch.from_numpy(organ_padded).to(runtime.device)[None, None]
        standard_starts = [(int(s[0].start), int(s[1].start), int(s[2].start)) for s in standard_slicers]
        base_grid, shifted_grid_starts, offset = shifted_grid(
            geometry["padded_shape"], tuple(config["data"]["patch_size"]),
            float(config["data"]["tile_step_size"])
        )
        standard_starts = base_grid
        shifted_set = set(shifted_grid_starts)

        liver_binary = organ_padded >= 0.5
        if liver_binary.any() and reliability > 0:
            spacing = tuple(float(x) for x in geometry["spacing"])
            dilation = distance_transform_edt(~liver_binary, sampling=spacing) <= float(config["method"]["organ_prior_radius_mm"])
        else:
            dilation = np.asarray(geometry["valid_roi"] if "valid_roi" in geometry else np.ones(geometry["padded_shape"], bool))
        patch_size = tuple(int(x) for x in config["data"]["patch_size"])
        starts = [(start, False) for start in standard_starts] + [(start, True) for start in shifted_grid_starts]
        starts.sort(key=lambda item: (not bool(dilation[_slice(item[0], patch_size)].any()), item[1], item[0]))

        target = destination / f"{cid}.npz"
        if target.is_file():
            with np.load(target, allow_pickle=False) as archive:
                old = json.loads(str(archive["metadata"].item()))
                cached_candidate = archive["evidence"].astype(bool, copy=False)
                cached_support = archive["support_count"].astype(np.uint16, copy=False)
                cached_shifted = archive["shifted_support_count"].astype(np.uint16, copy=False)
            if (old.get("checkpoint_sha256") != checkpoint_hash or
                    old.get("hcc_views_sha256") != sha256(hcc_path) or
                    old.get("organ_views_manifest_sha256") != sha256(organ_views / "experiment_manifest.json") or
                    old.get("route") != route.get(case.name, "low") or
                    old.get("roi_slicer") != hcc_meta["roi_slicer"] or
                    tuple(old.get("padded_shape", ())) != tuple(geometry["padded_shape"]) or
                    old.get("candidate_rule") != "two distinct windows, at least one shifted; target>=2 including cancer/tumor and >=1 broad lesion prompt"):
                raise ValueError(f"Existing E evidence cache identity mismatch: {target}")
            rows.append({"case_id": case.name, "split": "train" if case in train else "validation",
                         "route": old["route"], "evidence_voxels": int(cached_candidate.sum()),
                         "total_support_voxels": int((cached_support > 0).sum()),
                         "two_window_voxels": int((cached_support >= 2).sum()),
                         "shifted_support_voxels": int((cached_shifted > 0).sum()),
                         "windows": int(old.get("windows_total", 0)),
                         "standard_windows": int(old.get("standard_windows", 0)),
                         "shifted_windows": int(old.get("shifted_windows", 0)),
                         "organ_reliability": reliability, "fallback": int(organ_status["fallback"])})
            print(json.dumps({"phase": "evidence", "case_id": case.name,
                              "case_index": case_index, "case_count": len(cases),
                              "cached": True, "evidence_voxels": int(cached_candidate.sum())}, sort_keys=True), flush=True)
            continue

        total_support = np.zeros(geometry["padded_shape"], dtype=np.uint16)
        shifted_support = np.zeros(geometry["padded_shape"], dtype=np.uint16)
        stage_counts = {"windows_total": len(starts), "standard_windows": len(standard_starts),
                        "shifted_windows": len(shifted_grid_starts), "target_votes": 0,
                        "target_plus_broad": 0, "two_window_support": 0,
                        "shifted_window_support": 0, "reliability_fallback": int(organ_status["fallback"])}
        if route.get(case.name, "low") == "low":
            for window_index, (start, is_shifted) in enumerate(starts):
                slicer = _slice(start, patch_size)
                patch = store.extract_patch(volume, slicer).unsqueeze(0).to(runtime.device)
                organ_patch = organ_tensor[(slice(None), slice(None), *slicer)]
                bias = _attention_bias(runtime, organ_patch, reliability)
                target_hits = torch.zeros(patch_size, dtype=torch.uint8, device=runtime.device)
                cancer_or_tumor = torch.zeros(patch_size, dtype=torch.bool, device=runtime.device)
                broad_hit = torch.zeros(patch_size, dtype=torch.bool, device=runtime.device)
                with torch.autocast("cuda", dtype=torch.float16,
                                    enabled=bool(config["experiment"].get("amp", True))):
                    for prompt_index, embedding in enumerate(embeddings):
                        runtime.model.set_forward_context(memory_attention_bias=bias)
                        logits = runtime.model(patch, embedding)
                        hit = torch.sigmoid(logits.float()[0, 0]) >= 0.5
                        if prompt_index < 4:
                            target_hits += hit.to(torch.uint8)
                            if prompt_index < 2:
                                cancer_or_tumor |= hit
                        else:
                            broad_hit |= hit
                supported = (target_hits >= 2) & cancer_or_tumor & broad_hit
                stage_counts["target_votes"] += int(((target_hits >= 2) & cancer_or_tumor).sum().item())
                stage_counts["target_plus_broad"] += int(supported.sum().item())
                if bool(supported.any()):
                    total_support[slicer] += supported.to(torch.uint16).cpu().numpy()
                    if is_shifted:
                        shifted_support[slicer] += supported.to(torch.uint16).cpu().numpy()
                print(json.dumps({"phase": "evidence", "case_id": case.name,
                                  "case_index": case_index, "case_count": len(cases),
                                  "window": window_index + 1, "window_count": len(starts),
                                  "shifted": bool(is_shifted)}, sort_keys=True), flush=True)
            candidate = (total_support >= 2) & (shifted_support >= 1)
            candidate &= np.pad(np.ones(geometry["roi_shape"], dtype=bool),
                                [(roi[i].start, geometry["padded_shape"][i] - roi[i].stop) for i in range(3)])
        else:
            candidate = np.zeros(geometry["padded_shape"], dtype=bool)
        stage_counts["two_window_support"] = int((total_support >= 2).sum())
        stage_counts["shifted_window_support"] = int((shifted_support >= 1).sum())
        metadata = {"case_id": case.name, "checkpoint_sha256": checkpoint_hash,
                    "organ_views_manifest_sha256": sha256(organ_views / "experiment_manifest.json"),
                    "hcc_views_sha256": sha256(hcc_path), "route": route.get(case.name, "low"),
                    "roi_slicer": hcc_meta["roi_slicer"], "padded_shape": hcc_meta["padded_shape"],
                    "organ_reliability": reliability, "organ_status": organ_status,
                    "shift_offset_voxels": offset, "candidate_rule": "two distinct windows, at least one shifted; target>=2 including cancer/tumor and >=1 broad lesion prompt",
                    "gt_used": False, **stage_counts}
        atomic_npz(target, evidence=candidate.astype(np.uint8),
                   support_count=total_support, shifted_support_count=shifted_support,
                   metadata=np.asarray(json.dumps(metadata, sort_keys=True)))
        rows.append({"case_id": case.name, "split": "train" if case in train else "validation",
                     "route": route.get(case.name, "low"), "evidence_voxels": int(candidate.sum()),
                     "total_support_voxels": int((total_support > 0).sum()),
                     "two_window_voxels": int((total_support >= 2).sum()),
                     "shifted_support_voxels": int((shifted_support > 0).sum()),
                     "windows": len(starts), "standard_windows": len(standard_starts),
                     "shifted_windows": len(shifted_grid_starts), "organ_reliability": reliability,
                     "fallback": int(organ_status["fallback"])})
    route_csv = output / "evidence_coverage.csv"
    with route_csv.with_name(route_csv.name + ".writing").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
        handle.flush(); os.fsync(handle.fileno())
    os.replace(route_csv.with_name(route_csv.name + ".writing"), route_csv)
    manifest = {"status": "complete", "schema": "voxtell-e11-evidence-v1",
                "source_checkpoint_sha256": checkpoint_hash,
                "organ_source_identity": organ_manifest.get("model_identity"),
                "split_sha256": sha256(Path(config["data"]["split_json"])),
                "target_prompts": list(config["prompts"]["hcc"]),
                "organ_prompts": list(config["analysis"]["organ_prompts"]),
                "broad_prompts": list(config["analysis"]["lesion_prompts"]),
                "candidate_rule": "per-window >=2/4 targets including liver cancer or liver tumor AND >=1/2 broad lesion prompts; >=2 distinct supporting starts including >=1 shifted start",
                "training_cases": 101, "validation_cases": 44,
                "gt_used": False,
                "case_hashes": {row["case_id"]: sha256(destination / f"{case_cache_id(row['case_id'])}.npz") for row in rows}}
    atomic_json(output / "manifest.json", manifest)
    return manifest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "configs/voxtell_dual/base.yaml")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--hcc-views", type=Path, required=True)
    parser.add_argument("--organ-views", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--gpu", type=int, default=0)
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".evidence_prepare.lock").open("a+") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        result = build_evidence(load_config(args.config), output, args.hcc_views.resolve(),
                                args.organ_views.resolve(), args.checkpoint.resolve(), args.gpu)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
