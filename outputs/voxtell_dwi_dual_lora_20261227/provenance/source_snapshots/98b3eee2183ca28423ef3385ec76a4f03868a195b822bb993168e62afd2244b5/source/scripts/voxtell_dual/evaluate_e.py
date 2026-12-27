#!/usr/bin/env python3
"""Frozen E00/E10/E01/E11 validation and sealed-candidate scoring."""
from __future__ import annotations

import argparse
import csv
import fcntl
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from nnunetv2.inference.sliding_window_prediction import compute_gaussian

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts/voxtell_dual"))
from cue_sfda.data import TargetVolumeStore, load_split
from cue_sfda.evaluation import binary_metrics_full
from cue_sfda.modeling import build_runtime
from assets import atomic_json, load_config, sha256
from evidence import _attention_bias, organ_prior, shifted_grid
from ab_analysis import _ground_truth_for_geometry


def atomic_csv(path: Path, rows: list[dict]):
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{os.getpid()}.writing")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
        handle.flush(); os.fsync(handle.fileno())
    os.replace(temporary, path)


def load_route(path: Path):
    result = {}
    with path.open("r", newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["split"] == "validation":
                result[row["case_id"]] = row["assigned_branch"]
    return result


@torch.inference_mode()
def shifted_predictions(runtime, store, case, config, hcc_meta, liver_path, amp):
    organ_roi, reliability, organ_status = organ_prior(liver_path, hcc_meta)
    volume, base_slicers, geometry = store.sliding_window_with_geometry(
        case, float(config["evaluation"]["tile_step_size"])
    )
    if tuple(geometry["padded_shape"]) != tuple(hcc_meta["padded_shape"]):
        raise ValueError(f"E grid differs from W geometry for {case.name}")
    patch_size = tuple(int(v) for v in config["data"]["patch_size"])
    standard, shifted, offset = shifted_grid(
        geometry["padded_shape"], patch_size, float(config["data"]["tile_step_size"])
    )
    standard_from_volume = [(int(s[0].start), int(s[1].start), int(s[2].start)) for s in base_slicers]
    if standard != standard_from_volume:
        raise ValueError(f"Standard window enumeration mismatch for {case.name}")
    roi = tuple(geometry["roi_slicer"])
    organ_padded = np.zeros(geometry["padded_shape"], dtype=np.float32)
    organ_padded[roi] = organ_roi
    organ_tensor = torch.from_numpy(organ_padded).to(runtime.device)[None, None]
    starts = [(start, False) for start in standard] + [(start, True) for start in shifted]
    starts.sort(key=lambda item: (not item[1], item[0]))
    dtype = torch.float16 if amp else torch.float32
    gaussian = compute_gaussian(patch_size, sigma_scale=1 / 8, value_scaling_factor=10,
                                dtype=dtype, device=runtime.device)
    norm_std = torch.zeros(geometry["padded_shape"], dtype=dtype, device=runtime.device)
    norm_shift = torch.zeros_like(norm_std)
    no_bias_std = torch.zeros_like(norm_std)
    bias_std = torch.zeros_like(norm_std)
    no_bias_all = torch.zeros_like(norm_std)
    bias_all = torch.zeros_like(norm_std)
    standard_count = shifted_count = no_bias_forwards = bias_forwards = 0
    started = time.monotonic()
    for start, is_shifted in starts:
        slicer = tuple(slice(int(start[axis]), int(start[axis] + patch_size[axis])) for axis in range(3))
        patch = store.extract_patch(volume, slicer).unsqueeze(0).to(runtime.device)
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
            runtime.model.clear_forward_context()
            no_bias_logits = runtime.model(patch, runtime.embedding)[0, 0]
        no_bias_forwards += 1
        bias = _attention_bias(runtime, organ_tensor[(slice(None), slice(None), *slicer)], reliability)
        runtime.model.set_forward_context(memory_attention_bias=bias)
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
            bias_logits = runtime.model(patch, runtime.embedding)[0, 0]
        runtime.model.clear_forward_context(); bias_forwards += 1
        no_bias = no_bias_logits.to(dtype) * gaussian
        with_bias = bias_logits.to(dtype) * gaussian
        if is_shifted:
            no_bias_all[slicer] += no_bias; bias_all[slicer] += with_bias
            norm_shift[slicer] += gaussian; shifted_count += 1
        else:
            no_bias_std[slicer] += no_bias; bias_std[slicer] += with_bias
            norm_std[slicer] += gaussian; norm_shift[slicer] += gaussian
            no_bias_all[slicer] += no_bias; bias_all[slicer] += with_bias
            standard_count += 1
    roi_cpu = tuple(roi)
    to_prob = lambda logits, norm: torch.sigmoid((logits / norm.clamp_min(1e-6)).float())[roi_cpu].cpu().numpy().astype(np.float32)
    elapsed = time.monotonic() - started
    return {
        "E10": to_prob(no_bias_all, norm_shift),
        "E01": to_prob(bias_std, norm_std),
        "E11": to_prob(bias_all, norm_shift),
    }, geometry, {
        "standard_windows": standard_count, "shifted_windows": shifted_count,
        "attention_reliability": reliability, "organ_status": organ_status,
        "shift_offset_voxels": offset, "physical_forward_calls": no_bias_forwards + bias_forwards,
        "wall_seconds": elapsed,
    }


def score_e(config: dict, output: Path, w_checkpoint: Path, hcc_views: Path,
            organ_views: Path, evidence_dir: Path, gpu: int):
    torch.cuda.set_device(int(gpu))
    train, validation = load_split(config["data"]["image_dir"], config["data"]["split_json"])
    run_root = Path(config["experiment"]["run_root"]).resolve()
    route_assets = run_root / "assets/hcc/W"
    route = load_route(route_assets / "case_route.csv")
    if len(route) != len(validation):
        raise ValueError(f"Validation q route does not cover Validation44: {len(route)}")
    evidence_manifest = evidence_dir / "manifest.json"
    if not evidence_manifest.is_file():
        raise FileNotFoundError(f"Sealed E cache manifest missing: {evidence_manifest}")
    evidence_identity = json.loads(evidence_manifest.read_text(encoding="utf-8"))
    if evidence_identity.get("gt_used") is not False or evidence_identity.get("validation_cases") != len(validation):
        raise ValueError("E cache manifest is not a sealed label-free Validation44 cache")
    prompt_dir = output / "prompt_cache"
    prompt_dir.mkdir(parents=True, exist_ok=True)
    local = json.loads(json.dumps(config))
    local["model"]["prompt"] = config["prompts"]["hcc"][0]
    local["model"]["lora_rank"] = int(config["model"]["rank"])
    local["model"]["lora_alpha"] = float(config["model"]["alpha"])
    local["model"]["lora_dropout"] = float(config["model"]["dropout"])
    local["model"]["lora_linear_targets"] = ["text_projection", "final_mask_projection"]
    local["experiment"]["gpu_id"] = 0
    local["experiment"]["output_dir"] = str(output)
    for source_cache in (hcc_views / "prompt_cache_hcc_W_gpu0", organ_views / "prompt_cache_liver_raw_gpu0"):
        if source_cache.is_dir():
            for path in source_cache.glob("*.pt"):
                destination = prompt_dir / path.name
                if not destination.exists():
                    import shutil
                    temporary = destination.with_name(destination.name + f".{os.getpid()}.writing")
                    shutil.copy2(path, temporary); os.replace(temporary, destination)
    from cue_sfda.modeling.voxtell import _prompt_cache_path
    for prompt in config["prompts"]["hcc"]:
        cache = _prompt_cache_path(prompt_dir, prompt, Path(local["model"]["text_encoder"]))
        if not cache.is_file():
            from cue_sfda.modeling import load_prompt_embedding
            load_prompt_embedding(local, prompt, prompt_dir, torch.device("cuda:0"))
    runtime = build_runtime(local, prompt_dir)
    from cue_sfda.modeling.lora import load_lora_state_dict
    checkpoint = torch.load(w_checkpoint, map_location="cpu", weights_only=False)
    if checkpoint.get("extra", {}).get("stage") != "W_rebuilt":
        raise ValueError("E comparison must use the shared W_rebuilt checkpoint")
    load_lora_state_dict(runtime.model, checkpoint["student_lora_state"])
    runtime.model.eval()
    amp = bool(config["experiment"].get("amp", True))
    store = TargetVolumeStore(tuple(config["data"]["patch_size"]), cache_size=1)
    rows = []
    candidate_rows = []
    progress = output / "progress.json"
    for index, case in enumerate(validation, start=1):
        cid = case.name.removesuffix(".nii.gz")
        hcc_path = hcc_views / "probabilities" / f"{cid}.npz"
        organ_path = organ_views / "probabilities" / f"{cid}.npz"
        with np.load(hcc_path, allow_pickle=False) as archive:
            w_prob = archive["original"].astype(np.float32, copy=False).squeeze()
            hcc_meta = json.loads(str(archive["metadata"].item()))
        probabilities = {"E00": w_prob}
        details = {"standard_windows": int(hcc_meta["window_count"]), "shifted_windows": 0,
                   "physical_forward_calls": 0, "wall_seconds": 0.0,
                   "attention_reliability": None, "shift_offset_voxels": None}
        if route[case.name] == "low":
            shifted_probs, geometry, details = shifted_predictions(runtime, store, case, config,
                                                                   hcc_meta, organ_path, amp)
            probabilities.update(shifted_probs)
        else:
            geometry = store.sliding_window_with_geometry(case, float(config["evaluation"]["tile_step_size"]))[2]
            probabilities.update({"E10": w_prob, "E01": w_prob, "E11": w_prob})
        gt = _ground_truth_for_geometry(case, store, geometry, config["data"]["tumor_gt_dir"],
                                        int(config["data"]["label_value"]))
        spacing = tuple(float(x) for x in geometry["spacing"])
        for name in ("E00", "E10", "E01", "E11"):
            prediction = probabilities[name] >= .5
            rows.append({"case_id": case.name, "route": route[case.name], "model": name,
                         **binary_metrics_full(prediction, gt, spacing=spacing),
                         "predicted_voxels": int(prediction.sum()),
                         "predicted_volume_ml": float(prediction.sum() * np.prod(spacing) / 1000),
                         "empty_prediction": int(not prediction.any()),
                         "nonempty_zero_overlap": int(bool(prediction.any() and gt.any() and not (prediction & gt).any())),
                         "standard_windows": details["standard_windows"],
                         "shifted_windows": details["shifted_windows"],
                         "physical_forward_calls": details["physical_forward_calls"],
                         "attention_reliability": details["attention_reliability"],
                         "wall_seconds": details["wall_seconds"]})
        epath = evidence_dir / "supervision" / f"{cid}.npz"
        with np.load(epath, allow_pickle=False) as archive:
            evidence = archive["evidence"].astype(bool, copy=False)[tuple(geometry["roi_slicer"])]
            support = archive["support_count"].astype(np.uint16, copy=False)[tuple(geometry["roi_slicer"])]
            shifted_support = archive["shifted_support_count"].astype(np.uint16, copy=False)[tuple(geometry["roi_slicer"])]
        w_binary = w_prob >= .5
        candidate_rows.append({"case_id": case.name, "route": route[case.name],
                               "evidence_voxels": int(evidence.sum()),
                               "candidate_gt_overlap_voxels": int((evidence & gt).sum()),
                               "candidate_fp_voxels": int((evidence & ~gt).sum()),
                               "candidate_precision": float((evidence & gt).sum() / evidence.sum()) if evidence.any() else None,
                               "w_missed_gt_voxels": int((gt & ~w_binary).sum()),
                               "candidate_recall_of_w_miss": float((evidence & gt & ~w_binary).sum() / (gt & ~w_binary).sum()) if (gt & ~w_binary).any() else None,
                               "original_empty": int(not w_binary.any()),
                               "empty_prediction_candidate": int(not w_binary.any() and evidence.any()),
                               "support_ge2_voxels": int((support >= 2).sum()),
                               "shifted_support_voxels": int((shifted_support > 0).sum())})
        atomic_json(progress, {"phase": "E_validation_scoring", "case_id": case.name,
                               "case_index": index, "case_count": len(validation),
                               "last_progress_time": time.time()})
        print(json.dumps({"phase": "E_validation_scoring", "case_id": case.name,
                          "case_index": index, "case_count": len(validation)}, sort_keys=True), flush=True)
    atomic_csv(output / "E_per_case_metrics.csv", rows)
    atomic_csv(output / "E_candidate_validation.csv", candidate_rows)
    summaries = {}
    for model in ("E00", "E10", "E01", "E11"):
        subset = [row for row in rows if row["model"] == model]
        summaries[model] = {"mean_dice_all": float(np.mean([x["dice"] for x in subset])),
                            "mean_dice_low": float(np.mean([x["dice"] for x in subset if x["route"] == "low"])),
                            "mean_dice_high": float(np.mean([x["dice"] for x in subset if x["route"] == "high"])),
                            "empty_predictions": int(sum(x["empty_prediction"] for x in subset))}
    manifest = {"status": "completed", "models": summaries, "validation_cases": len(validation),
                "evidence_manifest_sha256": sha256(evidence_manifest),
                "source_checkpoint_sha256": sha256(w_checkpoint),
                "validation_is_exploratory": True}
    atomic_json(output / "E_summary.json", manifest)
    return manifest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "configs/voxtell_dual/base.yaml")
    parser.add_argument("--gpu", type=int, default=0)
    args = parser.parse_args()
    config = load_config(args.config)
    root = Path(config["experiment"]["run_root"]).resolve()
    output = root / "analysis/E_frozen"
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".E_eval.lock").open("a+") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        result = score_e(config, output, Path(config["assets"]["reference_checkpoint"]).resolve(),
                         root / "assets/hcc/W_views", root / "assets/liver/raw_views",
                         root / "assets/hcc/evidence", args.gpu)
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
