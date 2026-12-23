#!/usr/bin/env python3
"""Build protocol-bound label-free views and R/U assets for VoxTell MLMP."""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch
import yaml
from nnunetv2.inference.sliding_window_prediction import compute_gaussian

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from cue_sfda.dataset_io import TargetVolumeStore, load_split
from cue_sfda.engine.local_dice_mechanisms import midrank_quality
from cue_sfda.engine.otsu_ema_self_training import otsu_threshold
from cue_sfda.engine.p3a_stage2 import _directional_consensus
from cue_sfda.benchmark.hcdc import global_pairwise_square_dice, pairwise_uncertainty
from cue_sfda.method.augmentations import StrongViewGenerator
from cue_sfda.modeling import build_runtime, load_prompt_embedding
from cue_sfda.modeling.voxtell import _prompt_cache_path
from cue_sfda.modeling.lora import load_lora_state_dict, lora_disabled


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def keyed_seed(seed: int, task: str, source: str, case: str, patch: int) -> int:
    raw = f"{seed}:{task}:{source}:{case}:{patch}".encode()
    return int.from_bytes(hashlib.sha256(raw).digest()[:8], "little") & 0x7FFFFFFF


def atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(payload, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def atomic_npz(path: Path, **arrays) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
        stream.flush()
        os.fsync(stream.fileno())
    # Verify the archive before it becomes visible to another worker.
    with np.load(temporary, allow_pickle=False) as check:
        for key in arrays:
            if key not in check:
                raise IOError(f"Incomplete NPZ write, missing {key}: {temporary}")
    os.replace(temporary, path)


def load_config(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def case_cache_id(name: str) -> str:
    return name.removesuffix(".nii.gz")


def _runtime(config: dict, task: str, output: Path, source: str, checkpoint: Path | None):
    task_prompts = config["prompts"][task]
    local_config = json.loads(json.dumps(config))
    local_config["model"]["prompt"] = task_prompts[0]
    local_config["experiment"]["output_dir"] = str(output)
    local_config["model"]["lora_rank"] = int(config["model"]["rank"])
    local_config["model"]["lora_alpha"] = float(config["model"]["alpha"])
    local_config["model"]["lora_dropout"] = float(config["model"]["dropout"])
    local_config["model"]["lora_linear_targets"] = ["text_projection", "final_mask_projection"]
    output.mkdir(parents=True, exist_ok=True)
    # Reuse the verified HCC prompt vectors from the external cache when the
    # exact prompt and text-model path key matches. This avoids loading Qwen on
    # a second GPU while the segmentation model is resident.
    source_prompt_cache = Path(config["assets"]["raw_prompt_cache"]).resolve()
    prompt_lock_path = output / ".prompt_cache.lock"
    with prompt_lock_path.open("a+") as prompt_lock:
        fcntl.flock(prompt_lock.fileno(), fcntl.LOCK_EX)
        for prompt in task_prompts:
            name = _prompt_cache_path(Path("/unused"), prompt, Path(local_config["model"]["text_encoder"])).name
            candidate = source_prompt_cache / name
            target = output / name
            if candidate.is_file() and not target.exists():
                import shutil
                temporary = target.with_name(target.name + f".{os.getpid()}.writing")
                shutil.copy2(candidate, temporary)
                os.replace(temporary, target)
    # Encode all task prompts before the segmentation model occupies VRAM.
    for prompt in task_prompts:
        name = _prompt_cache_path(Path("/unused"), prompt, Path(local_config["model"]["text_encoder"]))
        target = output / name.name
        if not target.is_file():
            load_prompt_embedding(local_config, prompt, output, torch.device("cuda:0"))
    runtime = build_runtime(local_config, output)
    if source == "W":
        if checkpoint is None or not checkpoint.is_file():
            raise FileNotFoundError(f"W checkpoint is not available: {checkpoint}")
        payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
        if payload.get("extra", {}).get("stage") not in {"W", "W_rebuilt"}:
            raise ValueError("Reference checkpoint is not a W/W_rebuilt Stage-W checkpoint")
        load_lora_state_dict(runtime.model, payload["student_lora_state"])
        model_identity = sha256(checkpoint)
    else:
        raw = Path(config["model"]["model_dir"]) / "checkpoint_final.pth"
        model_identity = sha256(raw)
    embeddings = [runtime.embedding]
    for prompt in task_prompts[1:]:
        embeddings.append(load_prompt_embedding(local_config, prompt, output, runtime.device))
    for parameter in runtime.model.parameters():
        parameter.requires_grad_(False)
    runtime.model.eval()
    return runtime, embeddings, model_identity, local_config


@torch.inference_mode()
def infer_case(runtime, store, case, embeddings, config, task: str, source: str, views):
    volume, slicers, geometry = store.sliding_window_with_geometry(
        case, float(config["data"]["tile_step_size"])
    )
    padded_shape = tuple(int(value) for value in geometry["padded_shape"])
    roi_slicer = tuple(geometry["roi_slicer"])
    amp = bool(config["experiment"].get("amp", True)) and runtime.device.type == "cuda"
    accum_dtype = torch.float16 if amp else torch.float32
    gaussian = compute_gaussian(
        tuple(int(v) for v in config["data"]["patch_size"]),
        sigma_scale=1 / 8,
        value_scaling_factor=10,
        dtype=accum_dtype,
        device=runtime.device,
    )
    accum = [torch.zeros(padded_shape, dtype=accum_dtype, device=runtime.device) for _ in range(15)]
    normalizer = torch.zeros(padded_shape, dtype=accum_dtype, device=runtime.device)
    for patch_index, slicer in enumerate(slicers):
        patch = store.extract_patch(volume, slicer).unsqueeze(0).to(runtime.device)
        generator = views
        torch_state = generator.generator.get_state()
        python_state = generator.python_generator.getstate()
        seed = keyed_seed(int(config["experiment"]["seed"]), task, source, case.name, patch_index)
        try:
            generator.generator.manual_seed(seed)
            generator.python_generator.seed(seed)
            image_views = generator.make_uncertainty_views(patch)
        finally:
            generator.generator.set_state(torch_state)
            generator.python_generator.setstate(python_state)
        # Context-manager instances cannot be re-entered. Build one per
        # window so raw multi-window cases consistently run without LoRA.
        model_context = (lora_disabled(runtime.model) if source == "raw"
                         else __import__("contextlib").nullcontext())
        with model_context:
            with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                base_logits = runtime.model(patch, embeddings[0])
            accum[0][slicer] += base_logits[0, 0].to(accum_dtype) * gaussian
            for view_index, view in enumerate(image_views, start=1):
                with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                    logits = runtime.model(view.image, embeddings[0])
                accum[view_index][slicer] += logits[0, 0].to(accum_dtype) * gaussian
            for prompt_index, embedding in enumerate(embeddings, start=11):
                with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                    logits = runtime.model(patch, embedding)
                accum[prompt_index][slicer] += logits[0, 0].to(accum_dtype) * gaussian
        normalizer[slicer] += gaussian
    predictions = []
    for value in accum:
        fused = value / normalizer.clamp_min(1e-6)
        predictions.append(torch.sigmoid(fused.float())[roi_slicer].cpu().numpy().astype(np.float32))
    return predictions[0][None], np.stack(predictions[1:11]), np.stack(predictions[11:15]), geometry, len(slicers)


def run_views(config: dict, task: str, source: str, subset: str, output: Path,
              gpu: int, shard: int, world: int, checkpoint: Path | None = None) -> dict:
    if task not in {"hcc", "liver"} or source not in {"raw", "W"}:
        raise ValueError(f"Unsupported view job: task={task}, source={source}")
    torch.cuda.set_device(gpu)
    train, validation = load_split(config["data"]["image_dir"], config["data"]["split_json"])
    cases = train if subset == "train" else validation if subset == "validation" else [*train, *validation]
    cases = sorted(cases, key=lambda item: item.name)
    cases = [case for index, case in enumerate(cases) if index % int(world) == int(shard)]
    prompt_cache = output / f"prompt_cache_{task}_{source}_gpu{gpu}"
    runtime, embeddings, model_identity, _ = _runtime(config, task, prompt_cache, source, checkpoint)
    store = TargetVolumeStore(tuple(config["data"]["patch_size"]), cache_size=1)
    view_generator = StrongViewGenerator(config["method"], int(config["experiment"]["seed"]) + 101)
    prediction_dir = output / "probabilities"
    prediction_dir.mkdir(parents=True, exist_ok=True)
    for index, case in enumerate(cases, start=1):
        target = prediction_dir / f"{case_cache_id(case.name)}.npz"
        if target.is_file():
            with np.load(target, allow_pickle=False) as archive:
                metadata = json.loads(str(archive["metadata"].item()))
            if metadata.get("model_identity") == model_identity and metadata.get("prompts") == config["prompts"][task]:
                continue
            raise ValueError(f"Existing view file has incompatible identity; use a new run directory: {target}")
        original, image_views, prompt_views, geometry, window_count = infer_case(
            runtime, store, case, embeddings, config, task, source, view_generator
        )
        metadata = {
            "case_id": case.name,
            "task": task,
            "source": source,
            "prompts": list(config["prompts"][task]),
            "image_view_count": 10,
            "prompt_view_count": 4,
            "roi_shape": list(geometry["roi_shape"]),
            "padded_shape": list(geometry["padded_shape"]),
            "roi_slicer": [[int(axis.start), int(axis.stop)] for axis in geometry["roi_slicer"]],
            "spacing": list(geometry["spacing"]),
            "patch_size": list(config["data"]["patch_size"]),
            "tile_step_size": float(config["data"]["tile_step_size"]),
            "window_count": int(window_count),
            "model_identity": model_identity,
            "checkpoint": str(checkpoint.resolve()) if checkpoint else str(Path(config["model"]["model_dir"]) / "checkpoint_final.pth"),
            "lora_enabled": source == "W",
            "label_free": True,
        }
        atomic_npz(target, original=original, image_views=image_views, prompt_views=prompt_views,
                   metadata=np.asarray(json.dumps(metadata, sort_keys=True)))
        print(json.dumps({"phase": "views", "task": task, "source": source, "gpu": gpu,
                          "case": case.name, "case_index": index, "case_count": len(cases),
                          "windows": window_count}, sort_keys=True), flush=True)
    shard_manifest = output / "shards" / f"{task}_{source}_{subset}_{shard}_of_{world}.json"
    atomic_json(shard_manifest, {"status": "complete", "task": task, "source": source,
                                 "subset": subset, "shard": shard, "world": world,
                                 "case_ids": [case.name for case in cases], "model_identity": model_identity,
                                 "prompts": list(config["prompts"][task]), "gpu": gpu})
    return {"task": task, "source": source, "subset": subset, "shard": shard,
            "case_count": len(cases), "model_identity": model_identity}


def _build_one_training_case(case, view_path: Path, cache_path: Path, config: dict,
                             model_identity: str, route: str, task: str, source: str) -> dict:
    from cue_sfda.engine.local_dice_mechanisms import midrank_quality

    with np.load(view_path, allow_pickle=False) as archive:
        p = archive["original"].astype(np.float32, copy=False).squeeze()
        image_views = archive["image_views"].astype(np.float32, copy=False)
        prompt_views = archive["prompt_views"].astype(np.float32, copy=False)
        metadata = json.loads(str(archive["metadata"].item()))
    if p.ndim != 3 or image_views.shape != (10, *p.shape) or prompt_views.shape != (4, *p.shape):
        raise ValueError(f"Invalid frozen view shape for {case.name}")
    recorded_identity = metadata.get("model_identity")
    if source == "raw" and recorded_identity is None:
        recorded = metadata.get("model_checkpoint")
        raw_path = (Path(config["model"]["model_dir"]) / "checkpoint_final.pth").resolve()
        stat = raw_path.stat()
        if (isinstance(recorded, dict)
                and Path(recorded.get("path", "")).resolve() == raw_path
                and int(recorded.get("size", -1)) == stat.st_size
                and int(recorded.get("mtime_ns", -1)) == stat.st_mtime_ns):
            recorded_identity = sha256(raw_path)
    if (recorded_identity != model_identity
            or metadata.get("case_id") not in {case.name, case_cache_id(case.name)}):
        raise ValueError(f"Frozen view identity mismatch for {case.name}")
    epsilon = float(config["method"]["local_dice_epsilon"])
    image_fg_u = pairwise_uncertainty(
        image_views, "classaware", original=p, epsilon=epsilon,
        kernel_size=int(config["method"]["foreground_kernel"]),
    )
    image_bg_u = pairwise_uncertainty(
        image_views, "classaware", original=p, epsilon=epsilon,
        kernel_size=int(config["method"]["background_kernel"]),
    )
    prompt_fg_u = pairwise_uncertainty(
        prompt_views, "classaware", original=p, epsilon=epsilon,
        kernel_size=int(config["method"]["foreground_kernel"]),
    )
    prompt_bg_u = pairwise_uncertainty(
        prompt_views, "classaware", original=p, epsilon=epsilon,
        kernel_size=int(config["method"]["background_kernel"]),
    )
    foreground = p >= float(config["method"]["probability_threshold"])
    u_image = np.where(foreground, image_fg_u, image_bg_u)
    u_prompt = np.where(foreground, prompt_fg_u, prompt_bg_u)
    uncertainty = (float(config["method"]["reliability_image_weight"]) * u_image
                   + float(config["method"]["reliability_prompt_weight"]) * u_prompt)
    reliable_roi = np.zeros(p.shape, dtype=bool)
    thresholds = {}
    for label, region in (("foreground", foreground), ("background", ~foreground)):
        threshold, status = otsu_threshold(uncertainty[region])
        thresholds[label] = {"threshold": threshold, "status": status, "valid_voxels": int(region.sum())}
        if threshold is not None:
            reliable_roi |= region & (uncertainty <= float(threshold))
    roi = tuple(slice(int(axis[0]), int(axis[1])) for axis in metadata["roi_slicer"])
    padded_shape = tuple(int(value) for value in metadata["padded_shape"])
    valid = np.zeros(padded_shape, dtype=bool)
    valid[roi] = True
    reliable = np.zeros(padded_shape, dtype=bool)
    reliable[roi] = reliable_roi
    reliable_fg = reliable & valid & np.pad(foreground, [(roi[i].start, padded_shape[i] - roi[i].stop) for i in range(3)])
    reliable_bg = reliable & valid & ~reliable_fg
    u_roi = ~reliable_roi
    fn_roi, _ = _directional_consensus(u_roi & ~foreground, prompt_views[1:], True, 2)
    fp_roi, _ = _directional_consensus(u_roi & foreground, prompt_views[1:], False, 2)
    fn = np.zeros(padded_shape, dtype=bool)
    fp = np.zeros(padded_shape, dtype=bool)
    fn[roi] = fn_roi
    fp[roi] = fp_roi
    view_sha = sha256(view_path)
    contract = {
        "case_id": case.name,
        "task": task,
        "checkpoint_sha256": model_identity,
        "probability_sha256": view_sha,
        "prompts": list(config["prompts"][task]),
        "roi_slicer": metadata["roi_slicer"],
        "padded_shape": metadata["padded_shape"],
        "reliability": "local class-aware Dice: image=0.2, prompt=0.8, cross=0; K_fg=1, K_bg=5; class-wise Otsu",
        "candidate_votes": 2,
        "gt_used": False,
    }
    if cache_path.is_file():
        with np.load(cache_path, allow_pickle=False) as archive:
            old = json.loads(str(archive["metadata"].item()))
        if old != contract:
            raise ValueError(f"Existing training cache binding differs: {cache_path}")
    else:
        atomic_npz(cache_path, valid=valid.astype(np.uint8), reliable=reliable.astype(np.uint8),
                   reliable_fg=reliable_fg.astype(np.uint8), reliable_bg=reliable_bg.astype(np.uint8),
                   fn=fn.astype(np.uint8), fp=fp.astype(np.uint8),
                   uncertainty=np.pad(uncertainty, [(roi[i].start, padded_shape[i] - roi[i].stop) for i in range(3)]).astype(np.float32),
                   metadata=np.asarray(json.dumps(contract, sort_keys=True)))
    image_q = global_pairwise_square_dice(image_views, epsilon=epsilon)
    prompt_q = global_pairwise_square_dice(prompt_views, epsilon=epsilon)
    return {"case_id": case.name, "split": "train" if route == "train" else route,
            "image_quality": float(image_q), "prompt_quality": float(prompt_q),
            "quality_score": float(config["method"]["quality_image_weight"]) * image_q
                             + float(config["method"]["quality_prompt_weight"]) * prompt_q,
            "empty_prediction": int(not np.any(foreground)),
            "reliable_fg_voxels": int(reliable_fg.sum()), "reliable_bg_voxels": int(reliable_bg.sum()),
            "fn_candidates": int(fn.sum()), "fp_candidates": int(fp.sum()),
            "probability_sha256": view_sha, "otsu": thresholds}


def build_training_assets(config: dict, task: str, source: str, view_dir: Path, output: Path,
                          subset: str = "all") -> dict:
    train, validation = load_split(config["data"]["image_dir"], config["data"]["split_json"])
    cases = train if subset == "train" else validation if subset == "validation" else [*train, *validation]
    cases = sorted(cases, key=lambda case: case.name)
    output.mkdir(parents=True, exist_ok=True)
    lock_path = output / ".assets_prepare.lock"
    with lock_path.open("a+") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        return _build_training_assets_locked(config, task, source, view_dir, output, subset)


def _build_training_assets_locked(config: dict, task: str, source: str, view_dir: Path,
                                  output: Path, subset: str) -> dict:
    train, validation = load_split(config["data"]["image_dir"], config["data"]["split_json"])
    cases = train if subset == "train" else validation if subset == "validation" else [*train, *validation]
    cases = sorted(cases, key=lambda case: case.name)
    output.mkdir(parents=True, exist_ok=True)
    probability_dir = view_dir if list(view_dir.glob("*.npz")) else view_dir / "probabilities"
    view_manifest_path = (view_dir.parent / "experiment_manifest.json"
                          if probability_dir == view_dir else view_dir / "experiment_manifest.json")
    model_identity = None
    if view_manifest_path.is_file():
        view_manifest = json.loads(view_manifest_path.read_text(encoding="utf-8"))
        model_identity = view_manifest.get("model_identity")
    if model_identity is None:
        first = probability_dir / f"{case_cache_id(cases[0].name)}.npz"
        with np.load(first, allow_pickle=False) as archive:
            first_metadata = json.loads(str(archive["metadata"].item()))
        model_identity = first_metadata.get("model_identity")
        if model_identity is None and source == "raw":
            recorded = first_metadata.get("model_checkpoint")
            raw_path = Path(config["model"]["model_dir"]) / "checkpoint_final.pth"
            stat = raw_path.stat()
            if (isinstance(recorded, dict)
                    and Path(recorded.get("path", "")).resolve() == raw_path.resolve()
                    and int(recorded.get("size", -1)) == stat.st_size
                    and int(recorded.get("mtime_ns", -1)) == stat.st_mtime_ns):
                model_identity = sha256(raw_path)
    if not model_identity:
        raise ValueError(f"Could not determine frozen source identity in {view_dir}")
    rows = []
    cache_dir = output / "supervision"
    cache_dir.mkdir(parents=True, exist_ok=True)
    for index, case in enumerate(cases, start=1):
        view_path = probability_dir / f"{case_cache_id(case.name)}.npz"
        if not view_path.is_file():
            raise FileNotFoundError(f"Frozen views missing for {case.name}: {view_path}")
        split_name = "train" if case in train else "validation"
        rows.append(_build_one_training_case(case, view_path, cache_dir / f"{case_cache_id(case.name)}.npz",
                                             config, model_identity, split_name, task, source))
        if index % 10 == 0 or index == len(cases):
            print(json.dumps({"phase": "training_assets", "task": task, "source": source,
                              "case_index": index, "case_count": len(cases)}, sort_keys=True), flush=True)

    train_rows = [row for row in rows if row["split"] == "train"]
    empty = {row["case_id"] for row in train_rows if row["empty_prediction"]}
    raw_scores = {row["case_id"]: row["quality_score"] for row in train_rows}
    q_train = midrank_quality(raw_scores, empty)
    ordered_nonempty = sorted(
        (row for row in train_rows if not row["empty_prediction"]),
        key=lambda row: (-row["quality_score"], row["case_id"]),
    )
    high_count = int(config["method"]["high_case_count"])
    if len(ordered_nonempty) < high_count:
        raise ValueError(f"Only {len(ordered_nonempty)} nonempty training cases; cannot assign High{high_count}")
    high_ids = {row["case_id"] for row in ordered_nonempty[:high_count]}
    threshold = float(ordered_nonempty[high_count - 1]["quality_score"])
    for row in rows:
        if row["split"] == "train":
            row["quality_q"] = float(q_train[row["case_id"]])
            row["assigned_branch"] = "high" if row["case_id"] in high_ids else "low"
        else:
            if row["empty_prediction"]:
                row["quality_q"] = 0.0
                row["assigned_branch"] = "low"
            else:
                nonempty_scores = sorted(float(r["quality_score"]) for r in train_rows if not r["empty_prediction"])
                grouped_values = sorted({float(r["quality_score"]) for r in train_rows if not r["empty_prediction"]})
                grouped_q = []
                denom = max(len(nonempty_scores) - 1, 1)
                for value in grouped_values:
                    positions = [i for i, existing in enumerate(nonempty_scores) if existing == value]
                    grouped_q.append((sum(positions) / len(positions)) / denom)
                row["quality_q"] = float(np.interp(float(row["quality_score"]), grouped_values, grouped_q))
                row["assigned_branch"] = "high" if float(row["quality_score"]) >= threshold else "low"
    for case in cases:
        cid = case_cache_id(case.name)
        row = next(item for item in rows if item["case_id"] == case.name)
        cache_path = cache_dir / f"{cid}.npz"
        # R/U archive identity is carried in its per-case metadata; quality route is separate.
        with np.load(cache_path, allow_pickle=False) as archive:
            fields = {key: archive[key].copy() for key in archive.files if key != "metadata"}
            old = json.loads(str(archive["metadata"].item()))
        old["quality_q"] = float(row["quality_q"])
        old["assigned_branch"] = row["assigned_branch"]
        old["route_threshold"] = threshold
        atomic_npz(cache_path, **fields, metadata=np.asarray(json.dumps(old, sort_keys=True)))
    route_path = output / "case_route.csv"
    route_rows = [{key: row[key] for key in ("case_id", "split", "image_quality", "prompt_quality", "quality_score",
                                              "quality_q", "empty_prediction", "assigned_branch", "fn_candidates", "fp_candidates")}
                  for row in rows]
    import csv
    temp_csv = route_path.with_suffix(".csv.tmp")
    with temp_csv.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(route_rows[0]))
        writer.writeheader()
        writer.writerows(route_rows)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temp_csv, route_path)
    manifest = {
        "schema": "voxtell-mlmp-label-free-supervision-v1",
        "status": "complete",
        "task": task,
        "source": source,
        "source_model_identity": model_identity,
        "view_manifest_sha256": sha256(view_manifest_path) if view_manifest_path.is_file() else None,
        "split_sha256": sha256(Path(config["data"]["split_json"])),
        "prompts": list(config["prompts"][task]),
        "train_cases": len(train) if subset != "validation" else 0,
        "validation_cases": len(validation) if subset != "train" else 0,
        "high_case_count": high_count,
        "low_case_count": int(config["method"]["low_case_count"]),
        "route_threshold": threshold,
        "reliability": {"image": 0.2, "prompt": 0.8, "cross": 0.0,
                        "foreground_kernel": 1, "background_kernel": 5, "epsilon": 1e-6},
        "gt_used": False,
        "route_csv_sha256": sha256(route_path),
        "cases": {row["case_id"]: {"quality_q": row["quality_q"], "route": row["assigned_branch"],
                                     "empty_prediction": row["empty_prediction"],
                                     "cache_sha256": sha256(cache_dir / f"{case_cache_id(row['case_id'])}.npz")}
                  for row in rows},
    }
    atomic_json(output / "manifest.json", manifest)
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "configs/voxtell_dual/base.yaml")
    parser.add_argument("--mode", choices=("views", "assets", "finalize"), required=True)
    parser.add_argument("--task", choices=("hcc", "liver"), required=True)
    parser.add_argument("--source", choices=("raw", "W"), required=True)
    parser.add_argument("--subset", choices=("train", "validation", "all"), default="all")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--view-dir", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--world", type=int, default=1)
    args = parser.parse_args()
    config = load_config(args.config)
    output = args.output.resolve()
    if args.mode == "views":
        result = run_views(config, args.task, args.source, args.subset, output, args.gpu,
                           args.shard, args.world, args.checkpoint.resolve() if args.checkpoint else None)
    elif args.mode == "assets":
        view_dir = args.view_dir.resolve() if args.view_dir else Path(config["assets"]["raw_train_views"]).resolve()
        result = build_training_assets(config, args.task, args.source, view_dir, output, args.subset)
    else:
        train, validation = load_split(config["data"]["image_dir"], config["data"]["split_json"])
        cases = train if args.subset == "train" else validation if args.subset == "validation" else [*train, *validation]
        expected_ids = [case_cache_id(case.name) for case in cases]
        probability_dir = output / "probabilities"
        missing = [case_id for case_id in expected_ids if not (probability_dir / f"{case_id}.npz").is_file()]
        if missing:
            raise FileNotFoundError(f"Cannot finalize {task}/{source} views; missing {len(missing)} cases: {missing[:8]}")
        identities = set()
        for case_id in expected_ids:
            with np.load(probability_dir / f"{case_id}.npz", allow_pickle=False) as archive:
                metadata = json.loads(str(archive["metadata"].item()))
            identities.add(metadata.get("model_identity"))
        if len(identities) != 1 or None in identities:
            raise ValueError(f"View files mix or lack a model identity: {identities}")
        manifest = {"schema": "voxtell-mlmp-views-v1", "status": "complete", "task": args.task,
                    "source": args.source, "subset": args.subset, "case_count": len(expected_ids),
                    "model_identity": next(iter(identities)), "prompts": list(config["prompts"][args.task]),
                    "probability_files": {case_id: sha256(probability_dir / f"{case_id}.npz") for case_id in expected_ids},
                    "label_free": True}
        atomic_json(output / "experiment_manifest.json", manifest)
        result = manifest
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
