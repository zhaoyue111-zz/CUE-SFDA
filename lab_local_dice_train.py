"""Standalone entry point for the eight fixed correct-GT Local Dice arms."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import os
from pathlib import Path
import random
import signal
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

TASK = "local_dice_night_20261220"
SUPPORTED = {
    "B0_control", "I1_interval", "P0_cross_prompt_uniform",
    "P1_cross_prompt_hierarchical", "O0_region_pixel",
    "O1_region_hierarchical", "C0_global_style_consistency",
    "C1_protected_context",
}
PROMPTS = ["liver cancer", "liver tumor", "HCC", "hepatocellular carcinoma"]
INTERRUPTED = False


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def canonical_hash(value) -> str:
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                     allow_nan=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def run_config_hash(cfg) -> str:
    import copy
    value = copy.deepcopy(cfg)
    experiment = value.get("night_experiment", {})
    experiment.pop("physical_gpu", None)
    experiment.pop("run_config_sha256", None)
    experiment.pop("source_checkpoint_sha256", None)
    return canonical_hash(value)


def atomic_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".writing")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def _load_run_totals(path: Path, config_hash: str, source_hash: str) -> dict:
    if not path.is_file():
        return {}
    totals = json.loads(path.read_text(encoding="utf-8"))
    if (totals.get("run_config_sha256") != config_hash or
            totals.get("initialization_sha256") != source_hash):
        raise ValueError("run_totals.json belongs to a different configuration or W-best")
    return totals


def write_curve(path: Path, rows: list[dict]) -> None:
    ordered = sorted({int(row["step"]): row for row in rows}.values(), key=lambda row: int(row["step"]))
    temporary = path.with_name(path.name + ".writing")
    with temporary.open("w", encoding="utf-8") as stream:
        for row in ordered:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def cleanup_owned_temps(directory: Path, train_cases, reason: str, schedule: dict) -> None:
    candidates = [
        directory / "resolved_config.json.writing", directory / "analysis.json.writing",
        directory / "run_state.json.writing", directory / "done.json.writing",
        directory / "progress.json.writing", directory / "run_totals.json.writing",
        directory / "validation_curve.jsonl.writing",
        directory / "iterations.jsonl.writing",
        directory / "checkpoints/best.ckpt.writing", directory / "checkpoints/latest.ckpt.writing",
    ]
    max_steps = int(schedule["max_steps"])
    intervals = {int(schedule["save_every"]), int(schedule["validation_every"])}
    steps = {0, max_steps}
    for interval in intervals:
        steps.update(range(interval, max_steps + 1, interval))
    for step in sorted(steps):
        candidates.extend([
            directory / "evaluations" / f"step_{step:06d}" / "metrics_per_case.csv.writing",
            directory / "evaluations" / f"step_{step:06d}" / "metrics_summary.json.writing",
        ])
    candidates.extend(directory / "region_matches" / f"{case.name.removesuffix('.nii.gz')}.json.writing"
                      for case in train_cases)
    removed = []
    root = directory.resolve()
    for path in candidates:
        try:
            relative = path.relative_to(directory)
            current = directory
            safe = True
            for part in relative.parts[:-1]:
                current = current / part
                if current.is_symlink():
                    safe = False
                    break
            if not safe or path.is_symlink() or not path.is_file():
                continue
            size = path.stat().st_size
            path.unlink()
            removed.append({"file": str(path.relative_to(root)), "released_bytes": size})
        except (OSError, ValueError):
            continue
    with (directory / "cleanup.jsonl").open("a", encoding="utf-8") as stream:
        if removed:
            for item in removed:
                stream.write(json.dumps({**item, "reason": reason,
                                         "retained_weights": ["checkpoints/best.ckpt", "checkpoints/latest.ckpt"]},
                                        allow_nan=False) + "\n")
        else:
            stream.write(json.dumps({"file": None, "reason": reason, "released_bytes": 0,
                                     "retained_weights": ["checkpoints/best.ckpt", "checkpoints/latest.ckpt"]},
                                    allow_nan=False) + "\n")


def _read_yaml(path: Path):
    import yaml
    with path.open("r", encoding="utf-8") as stream:
        return yaml.safe_load(stream)


def _load_q_and_routes(shared_dir: Path, train_cases):
    from cue_sfda.engine.local_dice_mechanisms import midrank_quality

    with (shared_dir / "case_route.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    scores = {row["case_id"]: float(row["quality_score"]) for row in rows}
    empty = {row["case_id"] for row in rows if row["empty_prediction"] == "1"}
    q_by_case = midrank_quality(scores, empty)
    routes = {row["case_id"]: row["assigned_branch"] for row in rows}
    expected = {case.name for case in train_cases}
    if set(q_by_case) != expected or set(routes) != expected:
        raise ValueError("Shared Train101 quality map does not exactly cover the training split")
    nonempty = [row for row in rows if row["empty_prediction"] != "1"]
    nonempty.sort(key=lambda row: (-float(row["image_consistency"]), row["case_id"]))
    reference_count = max(1, int((len(nonempty) + 3) // 4))
    top_image_quality_references = [row["case_id"] for row in nonempty[:reference_count]]
    return q_by_case, routes, top_image_quality_references


def make_config(variant: str, output_dir: Path, physical_gpu: str, train_cases, shared_dir: Path):
    import copy

    config_path = ROOT / "configs/local_dice_night/base.yaml"
    cfg = _read_yaml(config_path)
    if variant not in SUPPORTED:
        raise ValueError(f"Unknown Local Dice variant: {variant}")
    schedule = cfg["local_dice"]
    for key in ("max_steps", "validation_every", "save_every", "patience"):
        if key not in schedule:
            raise KeyError(f"configs/local_dice_night/base.yaml missing local_dice.{key}")
    if int(schedule["max_steps"]) <= 0 or int(schedule["validation_every"]) <= 0 or int(schedule["save_every"]) <= 0:
        raise ValueError("Local Dice step and interval settings must be positive")
    if int(schedule["patience"]) < 0:
        raise ValueError("Local Dice patience cannot be negative")
    q_by_case, routes, top_image_quality_refs = _load_q_and_routes(shared_dir, train_cases)
    cfg["experiment"].update(seed=42, gpu_id=0, output_dir=str(output_dir.resolve()))
    cfg["train"].update(learning_rate=1e-5, weight_decay=0.0001,
                         tile_step_size=0.5)
    cfg["evaluation"].update(gt_path="/data/hilab/datasets/WCH_MRI145/DWI/labels",
                              label_value=1, threshold=0.5)
    cfg["ema_self_training"].update(variant="P1", ema_decay=0.99,
                                    ema_update_every_successful_steps=100,
                                    pixel_pe_cache_dir=str(Path(cfg["local_dice"]["pixel_cache_dir"]).resolve()))
    cfg["local_dice"].update(
        stage="night", night_variant=variant,
        shared_cache=str(shared_dir.resolve()),
        pixel_cache_dir=str(Path(cfg["local_dice"]["pixel_cache_dir"]).resolve()),
        view_cache_dir=str(Path(cfg["local_dice"]["view_cache_dir"]).resolve()),
        quality_q_by_case=q_by_case, style_reference_cases=(
            top_image_quality_refs if variant == "C1_protected_context"
            else [case.name for case in train_cases]
        ),
    )
    # Materialize the sole YAML schedule into the legacy general-purpose
    # config field consumed by runtime builders; these values remain hashed.
    cfg["method"]["iterations"] = int(schedule["max_steps"])
    cfg["train"].update(
        save_every=int(schedule["save_every"]),
        validation_every=int(schedule["validation_every"]),
        early_stopping_patience=int(schedule["patience"]),
    )
    cfg["local_dice"]["case_routes"] = routes
    cfg["night_experiment"] = {
        "task": TASK, "variant": variant, "seed": 42,
        "physical_gpu": str(physical_gpu), "visible_device": "cuda:0",
        "adaptation_split": "Train101", "selection_split": "Validation44 exploratory",
        "gt_path": cfg["evaluation"]["gt_path"], "label_value": 1,
        "wbest_path": str(Path(cfg["local_dice"]["wbest_path"]).resolve()),
        "wbest_sha256": cfg["local_dice"]["expected_wbest_sha256"],
        "split_sha256": cfg["local_dice"]["expected_split_sha256"],
        "cache_binding_manifest": str(Path(cfg["local_dice"]["cache_binding_manifest"]).resolve()),
        "cache_binding_manifest_sha256": cfg["local_dice"]["expected_cache_binding_sha256"],
        "case_route_path": str((Path(shared_dir) / "case_route.csv").resolve()),
        "case_route_sha256": cfg["local_dice"]["expected_case_route_sha256"],
        "gt_used_for_training_decisions": False,
        "P1_shared_model_limitation": variant == "P1_cross_prompt_hierarchical",
    }
    if cfg["local_dice"]["prompts"] != PROMPTS:
        raise ValueError("Four ordered Local Dice prompts differ from the fixed protocol")
    if cfg["local_dice"]["pixel_reliability"] != {
        "algorithm": "class_aware_local_sum", "algorithm_version": "1.0", "epsilon": 1e-6,
        "foreground_kernel": 1, "background_kernel": 5, "lambda_image": 0.2,
        "lambda_prompt": 0.8, "lambda_cross": 0.0, "confidence_beta": 0.0,
    }:
        raise ValueError("Pixel reliability configuration changed from the frozen protocol")
    cfg["night_experiment"]["run_config_sha256"] = run_config_hash(cfg)
    return cfg


def preflight(cfg, check_cuda: bool = True, progress_callback=None):
    import torch
    from cue_sfda.data import load_split

    local = cfg["local_dice"]
    if progress_callback:
        progress_callback({"phase": "preflight", "detail": "checking model and data identities"})
    model_cfg = cfg["model"]
    model_dir = Path(model_cfg["model_dir"]).expanduser().resolve()
    text_encoder = Path(model_cfg["text_encoder"]).expanduser().resolve()
    voxtell_root = Path(model_cfg["voxtell_root"]).expanduser().resolve()
    required_model_files = [
        voxtell_root / "voxtell/model/voxtell_model.py",
        model_dir / "plans.json", model_dir / "checkpoint_final.pth",
        text_encoder / "config.json", text_encoder / "tokenizer.json",
        text_encoder / "tokenizer_config.json",
    ]
    missing_model_files = [str(path) for path in required_model_files if not path.is_file()]
    if missing_model_files:
        raise FileNotFoundError("Missing local VoxTell/text assets: " + ", ".join(missing_model_files))
    model_index = text_encoder / "model.safetensors.index.json"
    if model_index.is_file():
        index = json.loads(model_index.read_text(encoding="utf-8"))
        shard_names = sorted(set(index.get("weight_map", {}).values()))
        missing_shards = [name for name in shard_names if not (text_encoder / name).is_file()]
        if not shard_names or missing_shards:
            raise FileNotFoundError(
                f"Local text encoder shard index is incomplete: {model_index}; missing={missing_shards}"
            )
    elif not any((text_encoder / name).is_file() for name in ("model.safetensors", "pytorch_model.bin")):
        raise FileNotFoundError(f"No local text encoder weight file or shard index under {text_encoder}")
    if str(voxtell_root) not in sys.path:
        sys.path.insert(0, str(voxtell_root))
    try:
        from voxtell.model.voxtell_model import VoxTellModel  # noqa: F401
        from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: F401
    except Exception as exc:
        raise RuntimeError(f"Local VoxTell/text encoder imports are unavailable: {exc}") from exc
    wbest = Path(local["wbest_path"]).resolve(strict=True)
    split_path = Path(cfg["data"]["split_json"]).resolve(strict=True)
    labels = Path(cfg["evaluation"]["gt_path"]).resolve(strict=True)
    if labels.name != "labels" or labels.parent.name != "DWI" or "liver" in str(labels).lower():
        raise ValueError(f"GT must be DWI/labels, got {labels}")
    observed_wbest = sha256(wbest)
    if observed_wbest != local["expected_wbest_sha256"]:
        raise ValueError(f"W-best SHA256 mismatch: expected {local['expected_wbest_sha256']}, got {observed_wbest}")
    if sha256(split_path) != local["expected_split_sha256"]:
        raise ValueError("DWI split SHA256 differs from the confirmed Train101/Validation44 split")
    payload = torch.load(wbest, map_location="cpu", weights_only=False)
    extra = payload.get("extra", {})
    if (extra.get("stage") != "W" or int(payload.get("iteration", -1)) != 240 or
            int(extra.get("best_iteration", -1)) != 240):
        raise ValueError("Common initialization is not W-best step 240; latest is not accepted")
    train_cases, validation_cases = load_split(cfg["data"]["image_dir"], split_path)
    if len(train_cases) != 101 or len(validation_cases) != 44:
        raise ValueError(f"Expected Train101/Validation44, found {len(train_cases)}/{len(validation_cases)}")
    missing_labels = [case.name for case in validation_cases if not (labels / case.name).is_file()]
    if missing_labels:
        raise FileNotFoundError(f"Missing Validation44 DWI/labels: {missing_labels[:5]}")
    train_names = {case.name for case in train_cases}
    validation_names = {case.name for case in validation_cases}
    if train_names & validation_names:
        raise ValueError("Train101 and Validation44 overlap")

    paths = {
        "shared_manifest": Path(local["shared_cache"]) / "manifest.json",
        "pixel_manifest": Path(local["pixel_cache_dir"]) / "manifest.json",
        "view_manifest": Path(local["view_manifest"]),
        "binding_manifest": Path(local["cache_binding_manifest"]),
        "case_route": Path(cfg["night_experiment"]["case_route_path"]),
    }
    for name, path in paths.items():
        if not path.is_file() or path.is_symlink():
            raise FileNotFoundError(f"Missing or symlinked {name}: {path}")
    if sha256(paths["binding_manifest"]) != local["expected_cache_binding_sha256"]:
        raise ValueError("Pinned shared-cache binding manifest SHA256 mismatch")
    if sha256(paths["case_route"]) != local["expected_case_route_sha256"]:
        raise ValueError("Pinned Train101 case-route CSV SHA256 mismatch")
    manifests = {name: json.loads(path.read_text(encoding="utf-8"))
                 for name, path in paths.items() if name != "case_route"}
    shared = manifests["shared_manifest"]
    pixel = manifests["pixel_manifest"]
    views = manifests["view_manifest"]
    binding = manifests["binding_manifest"]
    for name, manifest in (("shared", shared), ("views", views)):
        if manifest.get("status") != "complete":
            raise ValueError(f"{name} manifest status is not complete")
    if (shared.get("checkpoint_sha256") != observed_wbest or shared.get("train_cases") != 101 or
            shared.get("validation_cases") != 0 or set(shared.get("cases", {})) !=
            {case.name.removesuffix(".nii.gz") for case in train_cases}):
        raise ValueError("Shared cache does not exactly cover Train101 or is not W-best-bound")
    if (pixel.get("case_count") != 101 or pixel.get("gt_used") is not False or
            pixel.get("source_checkpoint_recorded_identity") != observed_wbest or
            pixel.get("source_view_manifest_sha256") != sha256(paths["view_manifest"])):
        raise ValueError("Pixel reliability cache identity, GT exclusion or view binding is invalid")
    expected_stems = {case.name.removesuffix(".nii.gz") for case in train_cases}
    fingerprints = pixel.get("input_probability_fingerprints", {})
    if set(fingerprints) != expected_stems:
        raise ValueError("Pixel cache manifest does not exactly cover Train101 fingerprints")
    if (views.get("subset") != "train" or views.get("case_count") != 101 or
            views.get("checkpoint_sha256") != observed_wbest or views.get("gt_used") is not False):
        raise ValueError("Frozen view cache must be W-best-bound Train101 with GT excluded")
    expected_deps = {str(paths[name].resolve()): sha256(paths[name])
                     for name in ("shared_manifest", "pixel_manifest", "view_manifest")}
    dependency_map = {str(Path(row["path"]).resolve()): row.get("sha256")
                      for row in binding.get("dependencies", [])}
    if dependency_map != expected_deps:
        raise ValueError("Cache binding manifest does not match the current three manifests")
    source_config_hash = json.loads((ROOT / "analysis/local_dice_research_20261219_gt_correct/run_provenance.json").read_text())[
        "stages"]["stage_w"]["experiment_contract"]["resolved_config_sha256"]
    for row in binding["dependencies"]:
        if (row.get("checkpoint_hash") != observed_wbest or
                row.get("dataset_split_hash") != local["expected_split_sha256"] or
                row.get("method_config_hash") != source_config_hash):
            raise ValueError("A shared cache dependency is not bound to W-best, split and producer configuration")
    # Validate every Train101 cache record and geometry contract without reading GT.
    shared_dir, pixel_dir, view_dir = (Path(local[key]) for key in
                                      ("shared_cache", "pixel_cache_dir", "view_cache_dir"))
    missing = []
    for case_index, case in enumerate(train_cases):
        if progress_callback:
            progress_callback({"phase": "preflight", "case_id": case.name,
                               "completed_cases": case_index,
                               "total_cases": len(train_cases)})
        stem = case.name.removesuffix(".nii.gz")
        shared_file = shared_dir / f"{stem}.npz"
        pixel_file = pixel_dir / f"{stem}.npz"
        view_file = view_dir / f"{stem}.npz"
        missing.extend(str(path) for path in (shared_file, pixel_file, view_file) if not path.is_file())
        if not shared_file.is_file() or not pixel_file.is_file() or not view_file.is_file():
            continue
        import numpy as np
        with np.load(shared_file, allow_pickle=False) as archive:
            meta = json.loads(str(archive["metadata"].item()))
            if (meta.get("case_id") != case.name or meta.get("checkpoint_sha256") != observed_wbest or
                    meta.get("gt_used") is not False or archive["prompt_views"].shape[0] != 4 or
                    any(k not in archive for k in ("valid", "reliable", "reliable_fg", "reliable_bg", "fn", "fp"))):
                raise ValueError(f"Invalid shared supervision record for {case.name}")
            padded_shape = tuple(archive["valid"].shape)
        shared_case = shared.get("cases", {}).get(stem, {})
        if (shared_case.get("case_id") != case.name or shared_case.get("gt_used") is not False or
                shared_case.get("checkpoint_sha256") != observed_wbest or
                shared_case.get("probability_sha256") != meta.get("probability_sha256")):
            raise ValueError(f"Shared manifest identity or GT exclusion mismatch for {case.name}")
        with np.load(pixel_file, allow_pickle=False) as archive:
            pixel_meta = json.loads(str(archive["metadata"].item()))
            expected_pixel_shape = (1, *padded_shape)
            if (pixel_meta.get("checkpoint_source_identity") != observed_wbest or
                    pixel_meta.get("gt_used") is not False or
                    pixel_meta.get("input_probability_sha256") != meta.get("probability_sha256") or
                    fingerprints.get(stem) != meta.get("probability_sha256") or
                    tuple(pixel_meta.get("padded_shape", ())) != padded_shape or
                    Path(pixel_meta.get("source_cache", "")).resolve() != view_file.resolve() or
                    sha256(pixel_file) != shared_case.get("reliability_sha256") or
                    any(key not in archive or tuple(archive[key].shape) != expected_pixel_shape
                        for key in ("weight", "mask", "uncertainty"))):
                raise ValueError(f"Invalid pixel reliability identity or geometry for {case.name}")
        with np.load(view_file, allow_pickle=False) as archive:
            meta = json.loads(str(archive["metadata"].item()))
            if (meta.get("case_id") != case.name or meta.get("model_checkpoint_sha256") != observed_wbest or
                    meta.get("gt_used") is not False or tuple(meta.get("padded_shape", ())) != padded_shape or
                    archive["image_views"].shape[0] != 10 or archive["prompt_views"].shape[0] != 4 or
                    tuple(archive["image_views"].shape[-3:]) != tuple(meta.get("roi_shape", ()))):
                raise ValueError(f"Invalid frozen view geometry or binding for {case.name}")
            roi = meta.get("roi_slicer", [])
            if (len(roi) != 3 or len(meta.get("spacing", [])) != 3 or
                    any(int(pair[0]) < 0 or int(pair[1]) > padded_shape[axis] or
                        int(pair[1]) <= int(pair[0]) for axis, pair in enumerate(roi)) or
                    tuple(int(pair[1]) - int(pair[0]) for pair in roi) != tuple(meta["roi_shape"]) or
                    any(not np.isfinite(float(value)) or float(value) <= 0 for value in meta["spacing"])):
                raise ValueError(f"Invalid frozen view ROI or physical spacing for {case.name}")
            with view_file.open("rb") as stream:
                view_sha = hashlib.file_digest(stream, "sha256").hexdigest()
        with np.load(shared_file, allow_pickle=False) as archive:
            meta = json.loads(str(archive["metadata"].item()))
            if meta.get("probability_sha256") != view_sha:
                raise ValueError(f"Frozen probabilities differ from shared cache for {case.name}")
    if missing:
        raise FileNotFoundError("Missing Train101 cache files: " + ", ".join(missing[:10]))
    if check_cuda:
        visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
        if not visible:
            raise RuntimeError("CUDA_VISIBLE_DEVICES is unset; the launcher must map one physical GPU")
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise RuntimeError(f"Expected exactly one visible CUDA device, got available={torch.cuda.is_available()}, count={torch.cuda.device_count()}")
        if torch.cuda.current_device() != 0:
            raise RuntimeError("Visible GPU must be addressed inside the process as cuda:0")
    if progress_callback:
        progress_callback({"phase": "preflight", "detail": "all assets validated",
                           "completed_cases": len(train_cases), "total_cases": len(train_cases)})
    return train_cases, validation_cases, observed_wbest


def _write_case_metrics(directory: Path, step: int, rows: list[dict], summary: dict):
    node = directory / "evaluations" / f"step_{step:06d}"
    node.mkdir(parents=True, exist_ok=True)
    fields = ["case", "Dice", "mIoU", "Precision", "Recall", "HD95", "ASD",
              "HD95_valid", "ASD_valid", "empty_prediction", "predicted_voxels",
              "predicted_volume_mm3", "ground_truth_voxels"]
    temp = node / "metrics_per_case.csv.writing"
    with temp.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temp, node / "metrics_per_case.csv")
    atomic_json(node / "metrics_summary.json", summary)
    return {
        "metrics_per_case": str((node / "metrics_per_case.csv").relative_to(directory)),
        "metrics_per_case_sha256": sha256(node / "metrics_per_case.csv"),
        "metrics_summary": str((node / "metrics_summary.json").relative_to(directory)),
        "metrics_summary_sha256": sha256(node / "metrics_summary.json"),
    }


def _archive_uncommitted_node(directory: Path, step: int, committed_steps: set[int]) -> None:
    node = directory / "evaluations" / f"step_{int(step):06d}"
    if int(step) in committed_steps or not node.exists():
        return
    if node.is_symlink() or any(path.is_symlink() for path in node.iterdir()):
        raise ValueError(f"Refusing to archive symlinked uncommitted validation node: {node}")
    target_root = directory / "evaluations" / "orphaned"
    target_root.mkdir(parents=True, exist_ok=True)
    target = target_root / f"step_{int(step):06d}_{time.time_ns()}"
    node.rename(target)
    _record_orphan(directory, {"step": int(step), "reason": "uncommitted_validation_replayed",
                               "archived_to": str(target.relative_to(directory))})


def _record_orphan(directory: Path, record: dict) -> None:
    path = directory / "validation_orphans.jsonl"
    key = canonical_hash(record)
    prior = set()
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                prior.add(canonical_hash(json.loads(line)))
            except (ValueError, TypeError):
                continue
    if key not in prior:
        with path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, allow_nan=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())


def _validate_committed_history(directory: Path, state: dict) -> list[dict]:
    extra = state.get("extra", {})
    state_step = int(state.get("iteration", -1))
    if int(extra.get("checkpoint_iteration", -2)) != state_step:
        raise ValueError("latest checkpoint iteration and checkpoint_iteration metadata disagree")
    history = extra.get("validation_history")
    if not isinstance(history, list) or not history:
        raise ValueError("latest checkpoint has no committed validation history")
    seen = set()
    ordered = []
    for item in history:
        step = int(item["step"])
        if step in seen or step < 0 or step > state_step:
            raise ValueError(f"Invalid/duplicate committed validation step {step}")
        seen.add(step)
        node = directory / "evaluations" / f"step_{step:06d}"
        per_case = node / "metrics_per_case.csv"
        summary_path = node / "metrics_summary.json"
        if (item.get("metrics_per_case") != str(per_case.relative_to(directory)) or
                item.get("metrics_summary") != str(summary_path.relative_to(directory))):
            raise ValueError(f"Committed validation paths are invalid at step {step}")
        if (not per_case.is_file() or per_case.is_symlink() or
                sha256(per_case) != item.get("metrics_per_case_sha256") or
                not summary_path.is_file() or summary_path.is_symlink() or
                sha256(summary_path) != item.get("metrics_summary_sha256")):
            raise ValueError(f"Committed Validation44 metrics are missing or changed at step {step}")
        observed = json.loads(summary_path.read_text(encoding="utf-8"))
        if observed != item.get("summary") or int(observed.get("step", -1)) != step:
            raise ValueError(f"Committed validation summary differs from latest checkpoint at step {step}")
        ordered.append(item)
    ordered.sort(key=lambda item: int(item["step"]))
    validation_step = int(extra.get("validation_step", -1))
    if int(ordered[-1]["step"]) != validation_step:
        raise ValueError(
            f"latest validation_step={validation_step} disagrees with committed history "
            f"last step={ordered[-1]['step']}"
        )
    best_step = int(extra.get("best_iteration", -1))
    best_score = float(extra.get("best_validation_Dice"))
    best_rows = [item for item in ordered if int(item["step"]) == best_step]
    if (len(best_rows) != 1 or
            float(best_rows[0]["summary"]["Dice"]) != best_score or
            best_step > validation_step):
        raise ValueError("latest best_iteration/best Dice do not match committed Validation44 history")
    max_dice = max(float(item["summary"]["Dice"]) for item in ordered)
    earliest_best_step = min(int(item["step"]) for item in ordered
                             if float(item["summary"]["Dice"]) == max_dice)
    stale_expected = sum(int(item["step"]) > best_step for item in ordered)
    if best_score != max_dice or best_step != earliest_best_step:
        raise ValueError("latest best checkpoint is not the strict-improvement/earliest-tie Validation44 choice")
    if int(extra.get("stale_validations", -1)) != stale_expected:
        raise ValueError("latest stale validation count disagrees with committed validation history")
    latest_validation = ordered[-1]["summary"]
    if float(extra.get("validation_Dice")) != float(latest_validation["Dice"]):
        raise ValueError("latest validation_Dice does not match its committed validation_step")

    curve_path = directory / "validation_curve.jsonl"
    curve = []
    if curve_path.is_file():
        for line in curve_path.read_text(encoding="utf-8").splitlines():
            try:
                curve.append(json.loads(line))
            except ValueError:
                _record_orphan(directory, {"reason": "invalid_curve_line", "line": line[:256]})
    expected_curve = [{"step": int(item["step"]), "metrics": item["summary"]} for item in ordered]
    if curve != expected_curve:
        _record_orphan(directory, {"reason": "curve_not_checkpoint_committed",
                                   "curve_steps": [row.get("step") for row in curve],
                                   "committed_steps": [row["step"] for row in expected_curve]})
        write_curve(curve_path, expected_curve)
    evaluations = directory / "evaluations"
    if evaluations.is_dir():
        for node in evaluations.glob("step_[0-9]*"):
            try:
                step = int(node.name.removeprefix("step_"))
            except ValueError:
                continue
            if step not in seen:
                _record_orphan(directory, {"step": step, "reason": "validation_node_not_checkpoint_committed",
                                           "path": str(node.relative_to(directory))})
    return ordered


def _read_validation_rows(directory: Path, step: int) -> list[dict]:
    with (directory / "evaluations" / f"step_{step:06d}" / "metrics_per_case.csv").open(
        newline="", encoding="utf-8"
    ) as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        for field in ("Dice", "mIoU", "Precision", "Recall", "HD95", "ASD",
                      "predicted_voxels", "predicted_volume_mm3", "ground_truth_voxels"):
            if row.get(field, "") == "":
                row[field] = None
            elif field in {"HD95", "ASD"} and row[field].lower() in {"nan", "none"}:
                row[field] = None
            elif field not in {"HD95", "ASD"} or row[field] is not None:
                row[field] = float(row[field]) if field not in {"predicted_voxels", "ground_truth_voxels"} else int(float(row[field]))
        for field in ("HD95_valid", "ASD_valid", "empty_prediction"):
            row[field] = int(row[field])
    return rows


def _reconcile_iteration_log(directory: Path, committed_step: int) -> None:
    """Keep the main iteration log aligned with latest; preserve later rows as orphaned attempts."""
    path = directory / "iterations.jsonl"
    if not path.is_file():
        return
    if path.is_symlink():
        raise ValueError(f"Refusing to reconcile symlinked iteration log: {path}")
    committed_lines, orphan_rows = [], []
    for raw in path.read_text(encoding="utf-8").splitlines():
        try:
            row = json.loads(raw)
            if int(row["step"]) <= int(committed_step):
                committed_lines.append(raw)
            else:
                orphan_rows.append(row)
        except (ValueError, TypeError, KeyError):
            orphan_rows.append({"unparsed_line": raw})
    orphan_path = directory / "iterations_orphaned.jsonl"
    if orphan_path.is_symlink():
        raise ValueError(f"Refusing to write symlinked orphan iteration log: {orphan_path}")
    if orphan_path.is_symlink():
        raise ValueError(f"Refusing to write symlinked orphan iteration log: {orphan_path}")
    existing_keys = set()
    if orphan_path.is_file():
        for raw in orphan_path.read_text(encoding="utf-8").splitlines():
            try:
                row = json.loads(raw)
                existing_keys.add(row.get("source_line_sha256"))
            except ValueError:
                continue
    with orphan_path.open("a", encoding="utf-8") as stream:
        for row in orphan_rows:
            original = json.dumps(row, ensure_ascii=False, sort_keys=True, allow_nan=False)
            digest = hashlib.sha256(original.encode("utf-8")).hexdigest()
            if digest in existing_keys:
                continue
            stream.write(json.dumps({
                "reason": "iteration_after_latest_checkpoint",
                "latest_step": int(committed_step),
                "source_line_sha256": digest,
                "row": row,
            }, ensure_ascii=False, allow_nan=False) + "\n")
            existing_keys.add(digest)
        stream.flush()
        os.fsync(stream.fileno())
    temporary = path.with_name(path.name + ".writing")
    if temporary.is_symlink():
        raise ValueError(f"Refusing to replace symlinked iteration log temp: {temporary}")
    if temporary.is_symlink():
        raise ValueError(f"Refusing to replace symlinked iteration log temp: {temporary}")
    with temporary.open("w", encoding="utf-8") as stream:
        for raw in committed_lines:
            stream.write(raw + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def _commit_validation(directory: Path, step: int, rows: list[dict], summary: dict,
                       history: list[dict], extra: dict, experiment, latest: Path,
                       best: Path, improved: bool, fault_inject=None) -> list[dict]:
    _archive_uncommitted_node(directory, step, {int(item["step"]) for item in history})
    files = _write_case_metrics(directory, step, rows, summary)
    entry = {"step": int(step), **files, "summary": summary}
    history = [item for item in history if int(item["step"]) != int(step)] + [entry]
    history.sort(key=lambda item: int(item["step"]))
    extra["validation_history"] = history
    extra["validation_step"] = int(step)
    if fault_inject:
        fault_inject("metrics_written")
    experiment.save_checkpoint(latest, int(extra["checkpoint_iteration"]), extra)
    if fault_inject:
        fault_inject("latest_written")
    if improved:
        experiment.save_checkpoint(best, int(step), extra)
        if fault_inject:
            fault_inject("best_written")
    write_curve(directory / "validation_curve.jsonl",
                [{"step": int(item["step"]), "metrics": item["summary"]} for item in history])
    return history


def validate_44(runtime, cfg, cases, step: int, progress_callback=None):
    import numpy as np
    import torch
    from cue_sfda.data import TargetVolumeStore
    from cue_sfda.evaluation import binary_metrics_full, predict_volume

    labels = Path(cfg["evaluation"]["gt_path"])
    store = TargetVolumeStore(runtime.patch_size, cache_size=1)
    rows = []
    runtime.model.eval()
    with torch.inference_mode():
        for index, case in enumerate(cases):
            if progress_callback:
                progress_callback({"phase": "validation", "step": int(step),
                                   "validation_case": case.name,
                                   "validation_case_index": index + 1,
                                   "validation_case_count": len(cases)})
            image, image_props = store.reader.read_images([str(case.image_path)])
            truth_volume, label_props = store.reader.read_seg(str(labels / case.name))
            spacing = tuple(float(value) for value in image_props["spacing"])
            if image.shape != truth_volume.shape or not np.allclose(spacing, label_props["spacing"]):
                raise ValueError(f"Validation44 image/GT geometry mismatch: {case.name}")
            probability = predict_volume(runtime, image, store.normalizer, cfg)
            if not np.isfinite(probability).all():
                raise FloatingPointError(f"Nonfinite Validation44 probability: {case.name}")
            prediction = probability >= float(cfg["evaluation"]["threshold"])
            truth = truth_volume[0] == 1
            distances = binary_metrics_full(prediction, truth, spacing=spacing)
            predicted_count, truth_count = int(prediction.sum()), int(truth.sum())
            hd95 = float(distances["hd95"])
            asd = float(distances["asd"])
            rows.append({
                "case": case.name,
                "Dice": float(distances["dice"]),
                "mIoU": float(distances["miou"]),
                "Precision": float(distances["precision"]),
                "Recall": float(distances["recall"]),
                "HD95": hd95 if np.isfinite(hd95) else None,
                "ASD": asd if np.isfinite(asd) else None,
                "HD95_valid": int(np.isfinite(hd95)), "ASD_valid": int(np.isfinite(asd)),
                "empty_prediction": int(predicted_count == 0),
                "predicted_voxels": predicted_count,
                "predicted_volume_mm3": float(predicted_count * np.prod(spacing)),
                "ground_truth_voxels": truth_count,
            })
    if len(rows) != 44:
        raise ValueError(f"Validation44 returned {len(rows)} cases")
    summary = {metric: float(np.mean([row[metric] for row in rows]))
               for metric in ("Dice", "mIoU", "Precision", "Recall")}
    for metric in ("HD95", "ASD"):
        values = [row[metric] for row in rows if row[f"{metric}_valid"]]
        summary[metric] = float(np.mean(values)) if values else None
        summary[f"{metric}_valid_cases"] = len(values)
        summary[f"{metric}_invalid_cases"] = 44 - len(values)
    summary.update(step=step, cases=44,
                   empty_predictions=sum(row["empty_prediction"] for row in rows),
                   mean_predicted_voxels=float(np.mean([row["predicted_voxels"] for row in rows])),
                   mean_predicted_volume_mm3=float(np.mean([row["predicted_volume_mm3"] for row in rows])))
    return summary, rows


def _summarize_case_rows(rows: list[dict], step: int):
    import numpy as np
    summary = {metric: float(np.mean([row[metric] for row in rows]))
               for metric in ("Dice", "mIoU", "Precision", "Recall")}
    for metric in ("HD95", "ASD"):
        values = [row[metric] for row in rows if row[f"{metric}_valid"]]
        summary[metric] = float(np.mean(values)) if values else None
        summary[f"{metric}_valid_cases"] = len(values)
        summary[f"{metric}_invalid_cases"] = len(rows) - len(values)
    summary.update(step=int(step), cases=len(rows),
                   empty_predictions=sum(int(row["empty_prediction"]) for row in rows),
                   mean_predicted_voxels=float(np.mean([row["predicted_voxels"] for row in rows])),
                   mean_predicted_volume_mm3=float(np.mean([row["predicted_volume_mm3"] for row in rows])))
    return summary


def reuse_wbest_initial_metrics(cfg, validation_cases):
    """Reuse the confirmed step-240 W-best Validation44 record as every step 0."""
    provenance_path = ROOT / "analysis/local_dice_research_20261219_gt_correct/run_provenance.json"
    provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
    if (provenance.get("evaluation", {}).get("gt_path") != cfg["evaluation"]["gt_path"] or
            int(provenance.get("evaluation", {}).get("label_value", -1)) != 1):
        raise ValueError("Retained W-best baseline was not evaluated with DWI/labels label 1")
    source_dir = ROOT / "outputs/local_dice_research_20261219_gt_correct/stage_w/evaluations/iteration_000240"
    case_path = source_dir / "metrics_per_case.csv"
    if not case_path.is_file():
        raise FileNotFoundError(f"Confirmed W-best step-240 per-case evaluation is missing: {case_path}")
    source_checkpoint = Path(cfg["local_dice"]["wbest_path"])
    recorded = provenance["stages"]["stage_w"]["checkpoints"]["best.pt"]["sha256"]
    if sha256(source_checkpoint) != recorded:
        raise ValueError("W-best changed since the retained step-240 evaluation")
    with case_path.open(newline="", encoding="utf-8") as stream:
        source_rows = list(csv.DictReader(stream))
    if len(source_rows) != 44 or {row["case"] for row in source_rows} != {c.name for c in validation_cases}:
        raise ValueError("Retained W-best baseline does not exactly cover Validation44")
    rows = []
    for row in source_rows:
        def numeric(name):
            value = float(row[name])
            return value if np.isfinite(value) else None
        import numpy as np
        rows.append({
            "case": row["case"], "Dice": float(row["dice"]), "mIoU": float(row["miou"]),
            "Precision": float(row["precision"]), "Recall": float(row["recall"]),
            "HD95": numeric("hd95"), "ASD": numeric("asd"),
            "HD95_valid": int(np.isfinite(float(row["hd95"]))),
            "ASD_valid": int(np.isfinite(float(row["asd"]))),
            "empty_prediction": int(row["empty_prediction"]),
            "predicted_voxels": int(row["predicted_voxels"]),
            "predicted_volume_mm3": float(row["predicted_volume_mm3"]),
            "ground_truth_voxels": int(row["ground_truth_voxels"]),
        })
    return _summarize_case_rows(rows, 0), rows


def _checkpoint_inventory(directory: Path):
    import torch
    result = {}
    for name in ("best.ckpt", "latest.ckpt"):
        path = directory / "checkpoints" / name
        if not path.is_file():
            continue
        state = torch.load(path, map_location="cpu", weights_only=False)
        extra = state.get("extra", {})
        result[name] = {
            "path": str(path.resolve()), "sha256": sha256(path),
            "step": int(state["iteration"]), "best_step": int(extra.get("best_iteration", 0)),
            "validation_step": int(extra.get("validation_step", 0)),
            "validation_Dice": extra.get("validation_Dice"),
            "best_validation_Dice": extra.get("best_validation_Dice"),
        }
    return result


def _write_failure(directory: Path, cfg, exc: BaseException, exit_code: int):
    try:
        atomic_json(directory / "failure_report.json", {
            "task": TASK, "variant": cfg.get("local_dice", {}).get("night_variant"),
            "exit_code": int(exit_code), "exception_type": type(exc).__name__,
            "exception": str(exc), "traceback": traceback.format_exc(),
            "config": cfg, "wbest_sha256": cfg.get("night_experiment", {}).get("wbest_sha256"),
        })
    except Exception:
        traceback.print_exc(file=sys.stderr)


def _write_done_marker(output_dir: Path, marker: dict, fault_inject=None) -> None:
    atomic_json(output_dir / "done.json", marker)
    if fault_inject:
        fault_inject("done_written")


def _base_checkpoint_extra(variant, source_hash, config_hash, config, best_step, best_dice,
                           validation_step, validation_dice, stale, history, iteration,
                           exp, stop_reason=None):
    return {
        "stage": "night", "variant": variant, "initialization_hash": source_hash,
        "run_config_sha256": config_hash, "method_config_hash": run_config_hash(config),
        "best_iteration": int(best_step), "validation_step": int(validation_step),
        "best_validation_Dice": float(best_dice), "stale_validations": int(stale),
        "validation_Dice": float(validation_dice), "selection_split": "Validation44 exploratory",
        "patience": int(config["local_dice"]["patience"]),
        "validation_history": history, "checkpoint_iteration": int(iteration),
        "successful_updates": int(exp.successful_steps),
        "teacher_prompt_forwards": int(exp.teacher_prompt_forwards),
        "student_prompt_forwards": int(exp.student_prompt_forwards),
        "training_wall_seconds": float(getattr(exp, "training_wall_seconds", 0.0)),
        "validation_wall_seconds": list(getattr(exp, "validation_wall_seconds", [])),
        "elapsed_seconds": float(getattr(exp, "elapsed_seconds_before", 0.0) +
                                  getattr(exp, "current_elapsed_seconds", 0.0)),
        "amp_overflow_count": int(getattr(exp, "amp_overflow_count", 0)),
        "amp_overflow_streak": int(getattr(exp, "amp_overflow_streak", 0)),
        "stop_reason": stop_reason,
    }


def _done_matches(output_dir: Path, variant: str, config_hash: str, source_hash: str) -> bool:
    path = output_dir / "done.json"
    if not path.is_file():
        return False
    marker = json.loads(path.read_text(encoding="utf-8"))
    if (marker.get("task") != TASK or marker.get("variant") != variant or
            marker.get("config_sha256") != config_hash or
            marker.get("initialization_sha256") != source_hash):
        raise ValueError("Existing done.json identity/configuration does not match this run")
    for name, digest in (("best.ckpt", marker.get("best_sha256")),
                         ("latest.ckpt", marker.get("latest_sha256"))):
        checkpoint = output_dir / "checkpoints" / name
        if not checkpoint.is_file() or sha256(checkpoint) != digest:
            raise ValueError(f"Existing done.json has invalid {name} hash")
    return True


def run_variant(variant: str, output_dir: Path, physical_gpu: str, smoke_steps: int | None = None):
    import torch
    from cue_sfda.data import load_split
    from cue_sfda.engine.hierarchical_sampling import sample_primary_case
    from cue_sfda.engine.local_dice_training import LocalDiceExperiment
    from cue_sfda.engine.otsu_ema_self_training import _restore_checkpoint
    from cue_sfda.modeling import build_runtime, load_prompt_embedding
    from cue_sfda.modeling.lora import load_lora_state_dict
    from cue_sfda.utils import configure_logging, seed_everything

    output_dir = output_dir.resolve()
    if output_dir.is_symlink():
        raise ValueError(f"Output directory cannot be a symlink: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    progress_path = output_dir / "progress.json"
    cfg = None
    exp = None
    active_train_started = None
    logger = configure_logging(output_dir)

    def progress(record):
        payload = {"pid": os.getpid(), "updated_at": time.time(),
                   "last_successful_update": int(getattr(exp, "successful_steps", 0)), **record}
        atomic_json(progress_path, payload)

    try:
        if variant not in SUPPORTED:
            raise ValueError(f"Unknown Local Dice variant: {variant}")
        cfg0 = _read_yaml(ROOT / "configs/local_dice_night/base.yaml")
        train_cases, validation_cases = load_split(cfg0["data"]["image_dir"], cfg0["data"]["split_json"])
        shared_dir = Path(cfg0["local_dice"]["shared_cache"])
        cfg = make_config(variant, output_dir, physical_gpu, train_cases, shared_dir)
        config_hash = cfg["night_experiment"]["run_config_sha256"]
        progress({"phase": "preflight", "detail": "starting frozen asset checks"})
        train_cases, validation_cases, source_hash = preflight(cfg, progress_callback=progress)
        totals_path = output_dir / "run_totals.json"
        run_totals = _load_run_totals(totals_path, config_hash, source_hash)
        if smoke_steps is None:
            cleanup_owned_temps(output_dir, train_cases, "retry cleanup of owned incomplete writes",
                                cfg["local_dice"])
        cfg["night_experiment"]["source_checkpoint_sha256"] = source_hash
        config_path = output_dir / "resolved_config.json"
        if config_path.is_file():
            old = json.loads(config_path.read_text(encoding="utf-8"))
            old_hash = old.get("night_experiment", {}).get("run_config_sha256")
            if old_hash != config_hash:
                raise ValueError("Existing run directory contains a different configuration; refusing overwrite")
        atomic_json(config_path, cfg)
        if _done_matches(output_dir, variant, config_hash, source_hash):
            progress({"phase": "completed", "detail": "validated done marker"})
            return 0
        seed_everything(42)
        progress({"phase": "model_load", "detail": "building runtime and prompt embeddings"})
        runtime = build_runtime(cfg, output_dir / "prompt_cache")
        payload = torch.load(Path(cfg["local_dice"]["wbest_path"]), map_location="cpu", weights_only=False)
        load_lora_state_dict(runtime.model, payload["student_lora_state"])
        embeddings = [runtime.embedding]
        for prompt in PROMPTS[1:]:
            embeddings.append(load_prompt_embedding(cfg, prompt, output_dir / "prompt_cache", runtime.device))
        exp = LocalDiceExperiment(cfg, runtime, train_cases, logger, shared_dir, PROMPTS, "B0")
        exp.prompt_embeddings = embeddings
        exp.variant = f"local-dice-night-{variant}"
        exp.training_wall_seconds = 0.0
        exp.validation_wall_seconds = []
        exp.elapsed_seconds_before = 0.0
        exp.current_elapsed_seconds = 0.0
        exp.progress_callback = progress
        latest = output_dir / "checkpoints/latest.ckpt"
        best = output_dir / "checkpoints/best.ckpt"
        latest.parent.mkdir(parents=True, exist_ok=True)
        start = 0
        best_step = 0
        best_dice = None
        stale = 0
        history = []
        last_validation = None
        last_rows = []
        latest_state = None
        if latest.exists():
            latest_state = torch.load(latest, map_location="cpu", weights_only=False)
            extra = latest_state.get("extra", {})
            payload_config_hash = latest_state.get("config", {}).get("night_experiment", {}).get("run_config_sha256")
            if (extra.get("initialization_hash") != source_hash or
                    extra.get("run_config_sha256") != config_hash or
                    payload_config_hash != config_hash or extra.get("variant") != variant):
                raise ValueError("latest checkpoint is not compatible with this W-best/config/variant")
            start = int(_restore_checkpoint(exp, latest))
            if start != int(latest_state["iteration"]):
                raise ValueError("Restored step differs from latest checkpoint iteration")
            history = _validate_committed_history(output_dir, latest_state)
            best_step = int(extra["best_iteration"])
            best_dice = float(extra["best_validation_Dice"])
            stale = int(extra["stale_validations"])
            last_validation = history[-1]["summary"]
            last_rows = _read_validation_rows(output_dir, int(history[-1]["step"]))
            exp.training_wall_seconds = float(extra.get("training_wall_seconds", 0.0))
            exp.validation_wall_seconds = list(extra.get("validation_wall_seconds", []))
            exp.elapsed_seconds_before = float(extra.get("elapsed_seconds", 0.0))
            exp.teacher_prompt_forwards = int(extra.get("teacher_prompt_forwards", 0))
            exp.student_prompt_forwards = int(extra.get("student_prompt_forwards", 0))
            exp.amp_overflow_count = int(extra.get("amp_overflow_count", 0))
            exp.amp_overflow_streak = int(extra.get("amp_overflow_streak", 0))
            exp.training_wall_seconds = max(
                exp.training_wall_seconds, float(run_totals.get("training_wall_seconds", 0.0))
            )
            if len(run_totals.get("validation_wall_seconds", [])) > len(exp.validation_wall_seconds):
                exp.validation_wall_seconds = list(run_totals["validation_wall_seconds"])
            exp.teacher_prompt_forwards = max(
                exp.teacher_prompt_forwards, int(run_totals.get("teacher_prompt_forwards", 0))
            )
            exp.student_prompt_forwards = max(
                exp.student_prompt_forwards, int(run_totals.get("student_prompt_forwards", 0))
            )
            exp.amp_overflow_count = max(
                exp.amp_overflow_count, int(run_totals.get("amp_overflow_count", 0))
            )
            if "amp_overflow_streak" in run_totals:
                exp.amp_overflow_streak = int(run_totals["amp_overflow_streak"])
            if best.is_file():
                best_payload = torch.load(best, map_location="cpu", weights_only=False)
                best_extra = best_payload.get("extra", {})
                best_ok = (
                    int(best_payload.get("iteration", -1)) == best_step and
                    int(best_extra.get("best_iteration", -1)) == best_step and
                    float(best_extra.get("best_validation_Dice", float("nan"))) == best_dice and
                    best_extra.get("variant") == variant and
                    best_extra.get("run_config_sha256") == config_hash and
                    best_extra.get("initialization_hash") == source_hash
                )
            else:
                best_ok = False
            if not best_ok:
                if best_step != start or int(history[-1]["step"]) != best_step:
                    raise ValueError(
                        "best/latest are from different commits and the older best cannot be reconstructed safely"
                    )
                logger.warning("Rebuilding best.ckpt from latest's committed best validation state at step %d", best_step)
                exp.save_checkpoint(best, best_step, extra)
            _validate_committed_history(output_dir, latest_state)
        elif best.exists():
            raise ValueError("best.ckpt exists without latest.ckpt; refusing to restart over partial run")
        else:
            exp.training_wall_seconds = float(run_totals.get("training_wall_seconds", 0.0))
            exp.validation_wall_seconds = list(run_totals.get("validation_wall_seconds", []))
            exp.teacher_prompt_forwards = int(run_totals.get("teacher_prompt_forwards", 0))
            exp.student_prompt_forwards = int(run_totals.get("student_prompt_forwards", 0))
            exp.amp_overflow_count = int(run_totals.get("amp_overflow_count", 0))
            exp.amp_overflow_streak = int(run_totals.get("amp_overflow_streak", 0))
            baseline, baseline_rows = reuse_wbest_initial_metrics(cfg, validation_cases)
            best_dice = float(baseline["Dice"])
            last_validation, last_rows = baseline, baseline_rows
            exp.validation_wall_seconds.append(0.0)
            extra = _base_checkpoint_extra(
                variant, source_hash, config_hash, cfg, 0, best_dice, 0, best_dice,
                0, [], 0, exp,
            )
            extra["checkpoint_iteration"] = 0
            history = _commit_validation(output_dir, 0, baseline_rows, baseline, [], extra,
                                         exp, latest, best, True)
        _reconcile_iteration_log(output_dir, start)
        schedule = cfg["local_dice"]
        max_steps = int(smoke_steps) if smoke_steps is not None else int(schedule["max_steps"])
        validation_every = int(schedule["validation_every"])
        save_every = int(schedule["save_every"])
        patience = int(schedule["patience"])
        if max_steps < start:
            raise ValueError(f"Requested max_steps={max_steps} precedes restored step={start}")
        started = time.monotonic()
        stopped_reason = None
        completed = start
        if latest_state is not None:
            persisted_reason = latest_state.get("extra", {}).get("stop_reason")
            if persisted_reason in {"patience", "iteration_limit"}:
                stopped_reason = persisted_reason
            elif start >= max_steps and smoke_steps is None:
                stopped_reason = "iteration_limit"
        if stopped_reason is None:
            for iteration in range(start + 1, max_steps + 1):
                if INTERRUPTED:
                    stopped_reason = "interrupted"
                    break
                progress({"phase": "training", "step": iteration, "detail": "sampling Train101"})
                case, group = sample_primary_case(
                    train_cases, cfg["local_dice"]["case_routes"], exp.generator,
                    mode="quality_guided", high_probability=0.75,
                )
                partner = train_cases[int(torch.randint(len(train_cases), (1,), generator=exp.generator).item())]
                exp.set_training_step(iteration - 1)
                active_train_started = time.monotonic()
                metrics = exp.train_iteration(case, partner)
                exp.training_wall_seconds += time.monotonic() - active_train_started
                active_train_started = None
                run_totals = {
                    "run_config_sha256": config_hash,
                    "initialization_sha256": source_hash,
                    "last_attempted_step": int(iteration),
                    "training_wall_seconds": float(exp.training_wall_seconds),
                    "validation_wall_seconds": list(exp.validation_wall_seconds),
                    "teacher_prompt_forwards": int(exp.teacher_prompt_forwards),
                    "student_prompt_forwards": int(exp.student_prompt_forwards),
                    "amp_overflow_count": int(exp.amp_overflow_count),
                    "amp_overflow_streak": int(exp.amp_overflow_streak),
                }
                atomic_json(totals_path, run_totals)
                completed = iteration
                exp.current_elapsed_seconds = exp.elapsed_seconds_before + time.monotonic() - started
                row = {"step": iteration, "quality_group": group, "case_id": case.name,
                       "partner_case_id": partner.name, **metrics}
                with (output_dir / "iterations.jsonl").open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(row, allow_nan=False) + "\n")
                    stream.flush()
                do_validate = smoke_steps is None and (iteration % validation_every == 0 or iteration == max_steps)
                if do_validate:
                    eval_started = time.monotonic()
                    last_validation, last_rows = validate_44(
                        runtime, cfg, validation_cases, iteration, progress_callback=progress
                    )
                    exp.validation_wall_seconds.append(time.monotonic() - eval_started)
                    exp.current_elapsed_seconds = exp.elapsed_seconds_before + time.monotonic() - started
                    run_totals.update({
                        "run_config_sha256": config_hash,
                        "initialization_sha256": source_hash,
                        "last_attempted_step": int(iteration),
                        "training_wall_seconds": float(exp.training_wall_seconds),
                        "validation_wall_seconds": list(exp.validation_wall_seconds),
                        "teacher_prompt_forwards": int(exp.teacher_prompt_forwards),
                        "student_prompt_forwards": int(exp.student_prompt_forwards),
                        "amp_overflow_count": int(exp.amp_overflow_count),
                        "amp_overflow_streak": int(exp.amp_overflow_streak),
                    })
                    atomic_json(totals_path, run_totals)
                    current_dice = float(last_validation["Dice"])
                    improved = current_dice > float(best_dice)
                    stale = 0 if improved else stale + 1
                    if improved:
                        best_dice, best_step = current_dice, iteration
                    if patience > 0 and stale >= patience:
                        stopped_reason = "patience"
                    elif iteration >= max_steps:
                        stopped_reason = "iteration_limit" if smoke_steps is None else "smoke_limit"
                    extra = _base_checkpoint_extra(
                        variant, source_hash, config_hash, cfg, best_step, best_dice,
                        iteration, current_dice, stale, history, iteration, exp, stopped_reason,
                    )
                    extra["checkpoint_iteration"] = iteration
                    history = _commit_validation(output_dir, iteration, last_rows, last_validation,
                                                 history, extra, exp, latest, best, improved)
                    logger.info("%s step=%d Dice=%.6f best=%.6f@%d stale=%d updates=%d",
                                variant, iteration, current_dice, best_dice, best_step, stale,
                                exp.successful_steps)
                    if stopped_reason in {"patience", "iteration_limit"}:
                        break
                elif iteration % save_every == 0:
                    extra = _base_checkpoint_extra(
                        variant, source_hash, config_hash, cfg, best_step, best_dice,
                        int(history[-1]["step"]), float(last_validation["Dice"]), stale,
                        history, iteration, exp,
                    )
                    extra["checkpoint_iteration"] = iteration
                    exp.save_checkpoint(latest, iteration, extra)
                if INTERRUPTED:
                    stopped_reason = "interrupted"
                    break
        if stopped_reason == "interrupted" or INTERRUPTED:
            stopped_reason = "interrupted"
            extra = _base_checkpoint_extra(
                variant, source_hash, config_hash, cfg, best_step, best_dice,
                int(history[-1]["step"]), float(last_validation["Dice"]), stale,
                history, completed, exp, stopped_reason,
            )
            extra["checkpoint_iteration"] = completed
            exp.save_checkpoint(latest, completed, extra)
            atomic_json(output_dir / "run_state.json", {"status": "interrupted", "step": completed,
                                                         "best_step": best_step, "best_dice": best_dice})
            progress({"phase": "interrupted", "step": completed})
            logger.warning("Received interrupt; latest checkpoint saved at step %d", completed)
            return 130
        if stopped_reason is None:
            stopped_reason = "smoke_limit" if smoke_steps is not None else "iteration_limit"
        if last_validation is None:
            raise ValueError("No committed Validation44 result is available for finalization")
        if exp.successful_steps <= 0 and smoke_steps is None:
            raise RuntimeError("No successful optimizer update; best/latest and detailed logs retained")
        exp.current_elapsed_seconds = exp.elapsed_seconds_before + time.monotonic() - started
        latest_extra = _base_checkpoint_extra(
            variant, source_hash, config_hash, cfg, best_step, best_dice,
            int(history[-1]["step"]), float(last_validation["Dice"]), stale,
            history, completed, exp, stopped_reason,
        )
        latest_extra["checkpoint_iteration"] = completed
        if not (latest_state is not None and latest_state.get("extra", {}).get("stop_reason") in
                {"patience", "iteration_limit"} and stopped_reason == latest_state["extra"].get("stop_reason")):
            exp.save_checkpoint(latest, completed, latest_extra)
        inventory = _checkpoint_inventory(output_dir)
        analysis = {
            "config": cfg, "variant": variant, "selection_split": "Validation44 exploratory",
            "adaptation_split": "Train101", "gt_path": cfg["evaluation"]["gt_path"], "label_value": 1,
            "initialization_sha256": source_hash, "checkpoints": inventory,
            "actual_budget": {"completed_steps": completed, "successful_updates": int(exp.successful_steps),
                              "teacher_prompt_forwards": int(exp.teacher_prompt_forwards),
                              "student_prompt_forwards": int(exp.student_prompt_forwards),
                              "amp_overflow_count": int(exp.amp_overflow_count),
                              "training_wall_seconds": float(exp.training_wall_seconds),
                              "validation_wall_seconds": exp.validation_wall_seconds,
                              "elapsed_seconds": float(exp.elapsed_seconds_before + time.monotonic() - started),
                              "stop_reason": stopped_reason},
            "final_validation": last_validation,
        }
        atomic_json(output_dir / "analysis.json", analysis)
        if smoke_steps is None:
            _write_done_marker(output_dir, {
                "task": TASK, "variant": variant, "config_sha256": config_hash,
                "initialization_sha256": source_hash, "step": completed,
                "stop_reason": stopped_reason, "best_step": best_step,
                "best_validation_Dice": best_dice,
                "best_sha256": inventory["best.ckpt"]["sha256"],
                "latest_sha256": inventory["latest.ckpt"]["sha256"],
            })
        atomic_json(output_dir / "run_state.json", {"status": "complete" if smoke_steps is None else "smoke_complete",
                                                     "step": completed, "stop_reason": stopped_reason,
                                                     "best_step": best_step, "best_dice": best_dice})
        progress({"phase": "completed", "step": completed, "stop_reason": stopped_reason})
        logger.info("%s finished at step %d (%s), successful updates=%d", variant, completed,
                    stopped_reason, exp.successful_steps)
        if smoke_steps is None:
            cleanup_owned_temps(output_dir, train_cases, "successful stage cleanup of owned temporary writes",
                                cfg["local_dice"])
        return 0
    except BaseException as exc:
        if (cfg is not None and exp is not None and "config_hash" in locals() and
                "source_hash" in locals()):
            if active_train_started is not None:
                exp.training_wall_seconds += time.monotonic() - active_train_started
                active_train_started = None
            try:
                atomic_json(output_dir / "run_totals.json", {
                    "run_config_sha256": config_hash,
                    "initialization_sha256": source_hash,
                    "training_wall_seconds": float(exp.training_wall_seconds),
                    "validation_wall_seconds": list(exp.validation_wall_seconds),
                    "teacher_prompt_forwards": int(exp.teacher_prompt_forwards),
                    "student_prompt_forwards": int(exp.student_prompt_forwards),
                    "amp_overflow_count": int(exp.amp_overflow_count),
                    "amp_overflow_streak": int(exp.amp_overflow_streak),
                })
            except Exception:
                logger.exception("Could not persist cumulative counters after failure")
        if smoke_steps is None:
            try:
                if cfg is not None:
                    cleanup_owned_temps(output_dir, train_cases if "train_cases" in locals() else [],
                                        "failed stage cleanup of owned incomplete writes",
                                        cfg["local_dice"])
            except Exception:
                logger.exception("Could not clean owned temporary files after failure")
        if cfg is not None:
            _write_failure(output_dir, cfg, exc, 1)
        logger.exception("Local Dice run failed; prior valid checkpoints were retained")
        try:
            progress({"phase": "failed", "error": f"{type(exc).__name__}: {exc}"})
        except Exception:
            pass
        raise


def _signal_handler(signum, frame):
    global INTERRUPTED
    INTERRUPTED = True


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=sorted(SUPPORTED), required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--physical-gpu", default=os.environ.get("CUE_SFDA_PHYSICAL_GPU", "0"))
    parser.add_argument("--smoke-steps", type=int)
    args = parser.parse_args(argv)
    signal.signal(signal.SIGINT, _signal_handler)
    signal.signal(signal.SIGTERM, _signal_handler)
    if args.smoke_steps is not None and not 1 <= args.smoke_steps <= 2:
        parser.error("--smoke-steps must be 1 or 2")
    return run_variant(args.variant, args.output_dir, str(args.physical_gpu), args.smoke_steps)


if __name__ == "__main__":
    raise SystemExit(main())
