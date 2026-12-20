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


def write_curve(path: Path, rows: list[dict]) -> None:
    ordered = sorted({int(row["step"]): row for row in rows}.values(), key=lambda row: int(row["step"]))
    temporary = path.with_name(path.name + ".writing")
    with temporary.open("w", encoding="utf-8") as stream:
        for row in ordered:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def cleanup_owned_temps(directory: Path, train_cases, reason: str) -> None:
    candidates = [
        directory / "resolved_config.json.writing", directory / "analysis.json.writing",
        directory / "run_state.json.writing", directory / "done.json.writing",
        directory / "checkpoints/best.ckpt.writing", directory / "checkpoints/latest.ckpt.writing",
    ]
    for step in [0, *range(30, 1000, 30), 1000]:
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
    q_by_case, routes, top_image_quality_refs = _load_q_and_routes(shared_dir, train_cases)
    cfg["experiment"].update(seed=42, gpu_id=0, output_dir=str(output_dir.resolve()))
    cfg["train"].update(learning_rate=1e-5, weight_decay=0.0001,
                         tile_step_size=0.5, save_every=30, validation_every=30,
                         early_stopping_patience=10)
    cfg["evaluation"].update(gt_path="/data/hilab/datasets/WCH_MRI145/DWI/labels",
                              label_value=1, threshold=0.5)
    cfg["ema_self_training"].update(variant="P1", ema_decay=0.99,
                                    ema_update_every_successful_steps=100,
                                    pixel_pe_cache_dir=str(Path(cfg["local_dice"]["pixel_cache_dir"]).resolve()))
    cfg["local_dice"].update(
        stage="night", night_variant=variant, max_iterations=1000,
        evaluation_every=30, patience=10, shared_cache=str(shared_dir.resolve()),
        pixel_cache_dir=str(Path(cfg["local_dice"]["pixel_cache_dir"]).resolve()),
        view_cache_dir=str(Path(cfg["local_dice"]["view_cache_dir"]).resolve()),
        quality_q_by_case=q_by_case, style_reference_cases=(
            top_image_quality_refs if variant == "C1_protected_context"
            else [case.name for case in train_cases]
        ),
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


def preflight(cfg, check_cuda: bool = True):
    import torch
    from cue_sfda.data import load_split

    local = cfg["local_dice"]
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
    for case in train_cases:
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


def validate_44(runtime, cfg, cases, step: int):
    import numpy as np
    import torch
    from cue_sfda.data import TargetVolumeStore
    from cue_sfda.evaluation import binary_metrics_full, predict_volume

    labels = Path(cfg["evaluation"]["gt_path"])
    store = TargetVolumeStore(runtime.patch_size, cache_size=1)
    rows = []
    runtime.model.eval()
    with torch.inference_mode():
        for case in cases:
            image, image_props = store.reader.read_images([str(case.image_path)])
            truth_volume, label_props = store.reader.read_seg([str(labels / case.name)])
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


def run_variant(variant: str, output_dir: Path, physical_gpu: str, smoke_steps: int | None = None):
    import numpy as np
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
    cfg0 = _read_yaml(ROOT / "configs/local_dice_night/base.yaml")
    train_cases, validation_cases = load_split(cfg0["data"]["image_dir"], cfg0["data"]["split_json"])
    shared_dir = Path(cfg0["local_dice"]["shared_cache"])
    cfg = make_config(variant, output_dir, physical_gpu, train_cases, shared_dir)
    logger = configure_logging(output_dir)
    try:
        train_cases, validation_cases, source_hash = preflight(cfg)
        if smoke_steps is None:
            cleanup_owned_temps(output_dir, train_cases, "retry cleanup of owned incomplete writes")
        config_hash = cfg["night_experiment"]["run_config_sha256"]
        cfg["night_experiment"]["source_checkpoint_sha256"] = source_hash
        config_path = output_dir / "resolved_config.json"
        if config_path.is_file():
            old = json.loads(config_path.read_text(encoding="utf-8"))
            old_hash = old.get("night_experiment", {}).get("run_config_sha256")
            if old_hash != config_hash:
                raise ValueError("Existing run directory contains a different configuration; refusing overwrite")
        atomic_json(config_path, cfg)
        seed_everything(42)
        runtime = build_runtime(cfg, output_dir / "prompt_cache")
        payload = torch.load(Path(cfg["local_dice"]["wbest_path"]), map_location="cpu", weights_only=False)
        load_lora_state_dict(runtime.model, payload["student_lora_state"])
        embeddings = [runtime.embedding]
        for prompt in PROMPTS[1:]:
            embeddings.append(load_prompt_embedding(cfg, prompt, output_dir / "prompt_cache", runtime.device))
        exp = LocalDiceExperiment(cfg, runtime, train_cases, logger, shared_dir, PROMPTS, "B0")
        exp.prompt_embeddings = embeddings
        exp.variant = f"local-dice-night-{variant}"
        exp.gpu_training_seconds = 0.0
        exp.validation_wall_seconds = []
        exp.elapsed_seconds_before = 0.0
        latest = output_dir / "checkpoints/latest.ckpt"
        best = output_dir / "checkpoints/best.ckpt"
        latest.parent.mkdir(parents=True, exist_ok=True)
        curve_path = output_dir / "validation_curve.jsonl"
        curve = [json.loads(line) for line in curve_path.read_text(encoding="utf-8").splitlines()] if curve_path.is_file() else []
        start = 0
        best_step = 0
        best_dice = None
        stale = 0
        last_validation = None
        last_rows = []
        if latest.exists():
            state = torch.load(latest, map_location="cpu", weights_only=False)
            extra = state.get("extra", {})
            if (extra.get("initialization_hash") != source_hash or extra.get("run_config_sha256") != config_hash or
                    extra.get("variant") != variant):
                raise ValueError("latest checkpoint is not compatible with this W-best/config/variant")
            if not best.is_file():
                raise FileNotFoundError("Compatible latest exists without best.ckpt; refusing to replace state")
            start = _restore_checkpoint(exp, latest)
            best_step = int(extra["best_iteration"])
            best_dice = float(extra["best_validation_Dice"])
            stale = int(extra["stale_validations"])
            if curve:
                last_validation = curve[-1]["metrics"]
        elif best.exists():
            raise ValueError("best.ckpt exists without latest.ckpt; refusing to restart over partial run")
        else:
            baseline, baseline_rows = reuse_wbest_initial_metrics(cfg, validation_cases)
            exp.validation_wall_seconds.append(0.0)
            best_dice = float(baseline["Dice"])
            last_validation, last_rows = baseline, baseline_rows
            base_extra = {
                "stage": "night", "variant": variant, "initialization_hash": source_hash,
                "run_config_sha256": config_hash, "method_config_hash": run_config_hash(cfg),
                "best_iteration": 0, "validation_step": 0,
                "best_validation_Dice": best_dice, "stale_validations": 0,
                "validation_Dice": best_dice, "selection_split": "Validation44 exploratory",
                "patience": 10,
            }
            _write_case_metrics(output_dir, 0, baseline_rows, baseline)
            curve = [{"step": 0, "metrics": baseline}]
            write_curve(curve_path, curve)
            exp.save_checkpoint(best, 0, base_extra)
            exp.save_checkpoint(latest, 0, base_extra)
        max_steps = int(smoke_steps) if smoke_steps is not None else 1000
        if max_steps < start:
            raise ValueError(f"Requested max_steps={max_steps} precedes restored step={start}")
        started = time.monotonic()
        gpu_events = []
        stopped_reason = None
        completed = start
        iteration = start
        for iteration in range(start + 1, max_steps + 1):
            if INTERRUPTED:
                stopped_reason = "interrupted"
                break
            case, group = sample_primary_case(train_cases, cfg["local_dice"]["case_routes"], exp.generator,
                                              mode="quality_guided", high_probability=0.75)
            partner = train_cases[int(torch.randint(len(train_cases), (1,), generator=exp.generator).item())]
            exp.set_training_step(iteration - 1)
            if runtime.device.type == "cuda":
                event_start, event_end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                event_start.record()
            metrics = exp.train_iteration(case, partner)
            completed = iteration
            if runtime.device.type == "cuda":
                event_end.record()
                gpu_events.append((event_start, event_end))
            row = {"step": iteration, "quality_group": group, "case_id": case.name,
                   "partner_case_id": partner.name, **metrics}
            with (output_dir / "iterations.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(row, allow_nan=False) + "\n")
            do_validate = smoke_steps is None and (iteration % 30 == 0 or iteration == max_steps)
            if do_validate:
                if gpu_events:
                    torch.cuda.synchronize()
                    exp.gpu_training_seconds += sum(a.elapsed_time(b) for a, b in gpu_events) / 1000.0
                    gpu_events.clear()
                eval_started = time.monotonic()
                last_validation, last_rows = validate_44(runtime, cfg, validation_cases, iteration)
                exp.validation_wall_seconds.append(time.monotonic() - eval_started)
                current_dice = float(last_validation["Dice"])
                improved = current_dice > float(best_dice)
                stale = 0 if improved else stale + 1
                if improved:
                    best_dice, best_step = current_dice, iteration
                extra = {
                    "stage": "night", "variant": variant, "initialization_hash": source_hash,
                    "run_config_sha256": config_hash, "method_config_hash": run_config_hash(cfg),
                    "best_iteration": best_step, "validation_step": iteration,
                    "best_validation_Dice": best_dice, "stale_validations": stale,
                    "validation_Dice": current_dice, "selection_split": "Validation44 exploratory",
                    "patience": 10, "successful_updates": int(exp.successful_steps),
                }
                _write_case_metrics(output_dir, iteration, last_rows, last_validation)
                curve = [row for row in curve if int(row["step"]) != iteration]
                curve.append({"step": iteration, "metrics": last_validation})
                write_curve(curve_path, curve)
                if improved:
                    exp.save_checkpoint(best, iteration, extra)
                exp.save_checkpoint(latest, iteration, extra)
                logger.info("%s step=%d Dice=%.6f best=%.6f@%d stale=%d updates=%d",
                            variant, iteration, current_dice, best_dice, best_step, stale, exp.successful_steps)
                if stale >= 10:
                    stopped_reason = "patience"
                    break
            if INTERRUPTED:
                stopped_reason = "interrupted"
                break
        if stopped_reason == "interrupted" or INTERRUPTED:
            if gpu_events:
                torch.cuda.synchronize()
                exp.gpu_training_seconds += sum(a.elapsed_time(b) for a, b in gpu_events) / 1000.0
            extra = {
                "stage": "night", "variant": variant, "initialization_hash": source_hash,
                "run_config_sha256": config_hash, "method_config_hash": run_config_hash(cfg),
                "best_iteration": best_step, "validation_step": curve[-1]["step"] if curve else 0,
                "best_validation_Dice": best_dice, "stale_validations": stale,
                "validation_Dice": last_validation["Dice"] if last_validation else None,
                "selection_split": "Validation44 exploratory", "patience": 10,
                "interrupted": True, "successful_updates": int(exp.successful_steps),
            }
            exp.save_checkpoint(latest, completed, extra)
            atomic_json(output_dir / "run_state.json", {"status": "interrupted", "step": completed,
                                                         "best_step": best_step, "best_dice": best_dice})
            logger.warning("Received interrupt; latest checkpoint saved at step %d", completed)
            return 130
        if stopped_reason is None:
            stopped_reason = "iteration_limit" if completed >= 1000 else "smoke_limit"
        if last_validation is None:
            last_validation, last_rows = validate_44(runtime, cfg, validation_cases, completed)
        if exp.successful_steps <= 0:
            raise RuntimeError("No successful optimizer update; best/latest and detailed logs retained")
        latest_extra = {
            "stage": "night", "variant": variant, "initialization_hash": source_hash,
            "run_config_sha256": config_hash, "method_config_hash": run_config_hash(cfg),
            "best_iteration": best_step, "validation_step": curve[-1]["step"] if curve else 0,
            "best_validation_Dice": best_dice, "stale_validations": stale,
            "validation_Dice": last_validation["Dice"], "selection_split": "Validation44 exploratory",
            "patience": 10, "successful_updates": int(exp.successful_steps),
            "stop_reason": stopped_reason,
        }
        exp.save_checkpoint(latest, completed, latest_extra)
        inventory = _checkpoint_inventory(output_dir)
        analysis = {
            "config": cfg, "variant": variant, "selection_split": "Validation44 exploratory",
            "adaptation_split": "Train101", "gt_path": cfg["evaluation"]["gt_path"], "label_value": 1,
            "initialization_sha256": source_hash, "checkpoints": inventory,
            "actual_budget": {"completed_steps": completed, "successful_updates": int(exp.successful_steps),
                              "teacher_prompt_forwards": int(exp.teacher_prompt_forwards),
                              "student_prompt_forwards": int(exp.student_prompt_forwards),
                              "gpu_training_seconds": float(exp.gpu_training_seconds),
                              "validation_wall_seconds": exp.validation_wall_seconds,
                              "elapsed_seconds": float(time.monotonic() - started),
                              "stop_reason": stopped_reason},
            "final_validation": last_validation,
        }
        atomic_json(output_dir / "analysis.json", analysis)
        if smoke_steps is None:
            atomic_json(output_dir / "done.json", {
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
        logger.info("%s finished at step %d (%s), successful updates=%d", variant, completed,
                    stopped_reason, exp.successful_steps)
        if smoke_steps is None:
            cleanup_owned_temps(output_dir, train_cases, "successful stage cleanup of owned temporary writes")
        return 0
    except BaseException as exc:
        if smoke_steps is None:
            cleanup_owned_temps(output_dir, train_cases, "failed stage cleanup of owned incomplete writes")
        _write_failure(output_dir, cfg, exc, 1)
        logger.exception("Local Dice run failed; prior valid checkpoints were retained")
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
