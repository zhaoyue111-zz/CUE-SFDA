#!/usr/bin/env python3
"""Unlabelled LoRA adaptation for the WCH_MRI145 whole-liver task."""
from __future__ import annotations

import argparse
import csv
import fcntl
import hashlib
import json
import logging
import math
import os
import random
import shutil
import sys
import traceback
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from acvl_utils.cropping_and_padding.padding import pad_nd_image

ROOT = Path(__file__).resolve().parents[2]
STABLE_SRC = ROOT / "scripts/voxtell_whole_liver/stable_src/src"
sys.path.insert(0, str(STABLE_SRC))

from cue_sfda.data import TargetVolumeStore, load_split  # noqa: E402
from cue_sfda.evaluation import evaluate  # noqa: E402
from cue_sfda.method.augmentations import StrongViewGenerator  # noqa: E402
from cue_sfda.method.refinement import affinity_random_walk  # noqa: E402
from cue_sfda.modeling.lora import (  # noqa: E402
    load_lora_state_dict,
    lora_disabled,
    lora_state_dict,
)
from cue_sfda.modeling.voxtell import build_runtime  # noqa: E402
from cue_sfda.utils import seed_everything  # noqa: E402

RAW_SHA256 = "a3b0f825e358690da1f1d99642933133f05d47dc2572821f3b094fb3cc369470"
STABLE_COMMIT = "602f2a37908df57f294d883cefe31cd08ddabece"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path: Path, payload: dict) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.writing")
    try:
        with temporary.open("x", encoding="utf-8") as stream:
            json.dump(payload, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        json.loads(temporary.read_text(encoding="utf-8"))
        os.replace(temporary, path)
    finally:
        if temporary.is_file() and not temporary.is_symlink():
            temporary.unlink()


def named_lora_state(model) -> dict[str, torch.Tensor]:
    return {key: value.detach().cpu().clone() for key, value in lora_state_dict(model).items()}


def state_is_finite(state: dict[str, torch.Tensor]) -> bool:
    return all(bool(torch.isfinite(value).all()) for value in state.values())


def atomic_checkpoint(path: Path, payload: dict, *, full_state: bool) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.writing")
    try:
        torch.save(payload, temporary)
        check = torch.load(temporary, map_location="cpu", weights_only=False)
        required = {"step", "lora_state", "config_hash", "raw_checkpoint_sha256"}
        if full_state:
            required |= {"optimizer_state", "scaler_state", "rng_state", "best_dice", "best_step"}
        if not required.issubset(check):
            raise RuntimeError(f"Checkpoint is missing fields: {sorted(required - set(check))}")
        if not state_is_finite(check["lora_state"]):
            raise RuntimeError("Checkpoint LoRA tensors contain non-finite values")
        os.replace(temporary, path)
    finally:
        if temporary.is_file() and not temporary.is_symlink():
            temporary.unlink()


def cleanup_owned_temp_files(output_dir: Path, phase: str) -> dict:
    """Remove only interrupted atomic-write files created inside this LAB_DIR."""
    root = output_dir.resolve()
    removed = []
    for current, directories, filenames in os.walk(root, topdown=True, followlinks=False):
        current_path = Path(current)
        directories[:] = [name for name in directories if not (current_path / name).is_symlink()]
        for name in filenames:
            path = current_path / name
            if not name.startswith(".") or not name.endswith(".writing") or path.is_symlink():
                continue
            try:
                size = path.stat(follow_symlinks=False).st_size
                path.unlink()
                removed.append({"path": str(path.relative_to(root)), "bytes": size,
                                "reason": "orphaned temporary file from interrupted atomic write"})
            except FileNotFoundError:
                continue
    best = root / "checkpoints/best.ckpt"
    latest = root / "checkpoints/latest.ckpt"
    record = {
        "phase": phase,
        "removed": removed,
        "bytes_freed": sum(item["bytes"] for item in removed),
        "retained_weights": {
            "best": {"path": str(best), "exists": best.is_file() and not best.is_symlink()},
            "latest": {"path": str(latest), "exists": latest.is_file() and not latest.is_symlink()},
        },
        "scope": str(root),
    }
    with (root / "cleanup.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, sort_keys=True) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    return record


def set_trainable_scope(runtime, scope: str) -> list[torch.nn.Parameter]:
    selected = []
    for name, parameter in runtime.model.named_parameters():
        parameter.requires_grad_(False)
        if ".lora_" not in name:
            continue
        if scope == "stable_combo":
            include = (
                ".transformer_decoder." in name
                or ".project_text_embed." in name
                or ".project_to_decoder_channels.0." in name
            )
        elif scope == "text_only":
            include = ".project_text_embed." in name
        else:
            raise ValueError(f"Unknown LoRA scope: {scope}")
        if include:
            parameter.requires_grad_(True)
            selected.append(parameter)
    if not selected:
        raise RuntimeError(f"LoRA scope {scope!r} selected no parameters")
    runtime.trainable_parameters = selected
    return selected


def make_patch(store, case, patch_size: tuple[int, int, int], rng: torch.Generator) -> torch.Tensor:
    volume = store.load(case)
    padded, _ = pad_nd_image(volume, patch_size, "constant", {"value": 0}, True, None)
    starts = []
    for size, extent in zip(patch_size, padded.shape[-3:], strict=True):
        high = int(extent) - int(size)
        starts.append(int(torch.randint(high + 1, (1,), generator=rng).item()) if high else 0)
    d, h, w = starts
    pd, ph, pw = patch_size
    return padded[:, d:d + pd, h:h + ph, w:w + pw].contiguous()


def balanced_bce(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    losses = F.binary_cross_entropy_with_logits(logits.float(), target.float(), reduction="none")
    foreground = target >= 0.5
    background = ~foreground
    parts = []
    if bool(foreground.any()):
        parts.append(losses[foreground].mean())
    if bool(background.any()):
        parts.append(losses[background].mean())
    return torch.stack(parts).mean() if parts else losses.mean()


def soft_dice_loss(probability: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    probability = probability.float()
    target = target.float()
    return 1.0 - (2.0 * (probability * target).sum() + 1e-5) / (
        probability.sum() + target.sum() + 1e-5
    )


def train_loss(logits: torch.Tensor, target: torch.Tensor, loss_name: str) -> tuple[torch.Tensor, dict[str, float]]:
    probability = torch.sigmoid(logits.float())
    dice = soft_dice_loss(probability, target)
    if loss_name == "dice":
        total = dice
        bce = torch.zeros((), device=logits.device)
    elif loss_name == "balanced_bce_dice":
        bce = balanced_bce(logits, target)
        total = dice + bce
    else:
        raise ValueError(f"Unknown loss: {loss_name}")
    volume_ratio = float((probability >= 0.5).sum().detach()) / max(
        float((target >= 0.5).sum().detach()), 1.0
    )
    return total, {"dice_loss": float(dice.detach()), "bce_loss": float(bce.detach()),
                   "train_volume_ratio": volume_ratio}


def row_summary(rows: list[dict]) -> dict:
    def values(key: str) -> list[float]:
        output = []
        for row in rows:
            value = row.get(key)
            if value in (None, ""):
                continue
            number = float(value)
            if math.isfinite(number):
                output.append(number)
        return output

    summary = {"case_count": len(rows)}
    for key in ("dice", "miou", "precision", "recall", "hd95", "asd"):
        found = values(key)
        summary[f"mean_{key}"] = float(np.mean(found)) if found else None
        summary[f"{key}_defined_cases"] = len(found)
    summary["median_dice"] = float(np.median(values("dice")))
    summary["tp"] = sum(int(row["true_positives"]) for row in rows)
    summary["fp"] = sum(int(row["false_positives"]) for row in rows)
    summary["fn"] = sum(int(row["false_negatives"]) for row in rows)
    ratios = [float(row["predicted_to_gt_volume_ratio"]) for row in rows]
    summary["mean_predicted_to_gt_volume_ratio"] = float(np.mean(ratios))
    summary["pooled_predicted_to_gt_volume_ratio"] = sum(
        int(row["predicted_voxels"]) for row in rows
    ) / max(sum(int(row["ground_truth_voxels"]) for row in rows), 1)
    summary["predicted_voxels"] = sum(int(row["predicted_voxels"]) for row in rows)
    summary["ground_truth_voxels"] = sum(int(row["ground_truth_voxels"]) for row in rows)
    summary["empty_prediction_cases"] = sum(int(row["empty_prediction"]) for row in rows)
    return summary


def evaluate_step(config: dict, runtime, cases, gt_dir: Path, output_dir: Path,
                  logger, save_predictions: bool) -> dict:
    values = evaluate(config, runtime, cases, gt_dir, output_dir, logger,
                      save_predictions=save_predictions, save_probabilities=False)
    with (output_dir / "metrics_per_case.csv").open("r", encoding="utf-8", newline="") as stream:
        raw_rows = list(csv.DictReader(stream))
    rows = []
    for raw in raw_rows:
        gt_voxels = int(raw["ground_truth_voxels"])
        pred_voxels = int(raw["predicted_voxels"])
        tp = int(round(float(raw["recall"]) * gt_voxels))
        row = dict(raw)
        row.update({
            "true_positives": tp,
            "false_positives": pred_voxels - tp,
            "false_negatives": gt_voxels - tp,
            "predicted_to_gt_volume_ratio": pred_voxels / max(gt_voxels, 1),
            "mIoU": raw.get("miou"),
        })
        rows.append(row)
    summary = row_summary(rows)
    for key, value in values.items():
        if isinstance(value, (int, float)):
            number = float(value)
            if math.isfinite(number):
                summary[key] = number
            elif key not in summary or summary[key] is None:
                summary[key] = None
        else:
            summary[key] = value
    summary["per_case_csv"] = str(output_dir / "metrics_per_case.csv")
    summary["per_case_enriched_csv"] = str(output_dir / "metrics_per_case_enriched.csv")
    enriched_path = output_dir / "metrics_per_case_enriched.csv"
    if rows:
        with enriched_path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    return summary


def rng_payload() -> dict:
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }


def restore_rng(payload: dict) -> None:
    random.setstate(payload["python"])
    np.random.set_state(payload["numpy"])
    torch.set_rng_state(payload["torch"])
    if torch.cuda.is_available() and payload.get("cuda"):
        torch.cuda.set_rng_state_all(payload["cuda"])


def make_optimizer(runtime, cfg: dict):
    return torch.optim.AdamW(runtime.trainable_parameters,
                             lr=float(cfg["learning_rate"]),
                             weight_decay=float(cfg.get("weight_decay", 1e-4)))


def teacher_target(runtime, tile: torch.Tensor, embedding: torch.Tensor, strategy: str,
                   alpha: float, train_config: dict, ema_state: dict[str, torch.Tensor] | None,
                   amp_enabled: bool) -> torch.Tensor:
    amp = torch.autocast("cuda", dtype=torch.float16) if amp_enabled else torch.autocast("cpu", enabled=False)
    raw_features = None
    with torch.no_grad(), lora_disabled(runtime.model):
        with amp:
            raw_logits, raw_features = runtime.model(tile, embedding, return_features=True)
    raw_probability = torch.sigmoid(raw_logits.float()).detach()
    if strategy in {"random_walk_anchor", "ema_anchor_mix"}:
        refined = affinity_random_walk(
            raw_probability, raw_features.detach(), tuple(int(x) for x in tile.shape[-3:]),
            tuple(int(x) for x in train_config["random_walk_size"]),
            int(train_config["random_walk_steps"]), float(alpha),
            float(train_config["random_walk_temperature"]), score_pooling="average", image=tile,
        ).detach()
    else:
        refined = raw_probability
    if strategy != "ema_anchor_mix":
        return refined
    if ema_state is None:
        raise RuntimeError("EMA anchor strategy started without EMA teacher weights")
    student_state = named_lora_state(runtime.model)
    try:
        load_lora_state_dict(runtime.model, ema_state)
        runtime.model.eval()
        amp = torch.autocast("cuda", dtype=torch.float16) if amp_enabled else torch.autocast("cpu", enabled=False)
        with torch.no_grad(), amp:
            ema_logits = runtime.model(tile, embedding)
        ema_probability = torch.sigmoid(ema_logits.float()).detach()
    finally:
        load_lora_state_dict(runtime.model, student_state)
        runtime.model.train()
        runtime.model.source_model.eval()
    return (0.5 * ema_probability + 0.5 * refined).clamp_(0.0, 1.0)


def get_initial_baseline(config: dict, runtime, cases, prompt: str,
                         destination: Path, logger) -> dict:
    run_root = ROOT / config["experiment"]["run_root"]
    slug = prompt.replace(" ", "_")
    cache_root = run_root / "report/stable_raw_baselines"
    cache_root.mkdir(parents=True, exist_ok=True)
    lock_path = cache_root / f".ZS_{slug}.lock"
    with lock_path.open("a", encoding="utf-8") as lock_stream:
        fcntl.flock(lock_stream.fileno(), fcntl.LOCK_EX)
        shared = cache_root / f"ZS_{slug}"
        summary_path = shared / "metrics_summary.json"
        if shared.exists() and not summary_path.is_file():
            case_metrics = shared / "metrics_per_case_enriched.csv"
            if case_metrics.is_file() and not case_metrics.is_symlink():
                source_summary = row_summary(list(csv.DictReader(case_metrics.open(encoding="utf-8"))))
                source_summary.update({"status": "complete", "prompt": prompt,
                                       "stable_source_commit": STABLE_COMMIT,
                                       "raw_checkpoint_sha256": RAW_SHA256,
                                       "per_case_csv": str(shared / "metrics_per_case.csv"),
                                       "per_case_enriched_csv": str(case_metrics)})
                atomic_json(summary_path, source_summary)
            else:
                raise RuntimeError(f"Stable-source baseline cache is incomplete: {shared}")
        if summary_path.is_file():
            source_summary = json.loads(summary_path.read_text(encoding="utf-8"))
            if source_summary.get("prompt") != prompt or source_summary.get("status") != "complete":
                raise ValueError(f"Stable-source baseline identity mismatch: {summary_path}")
            for filename in ("metrics_per_case.csv", "metrics_per_case_enriched.csv"):
                from_path = shared / filename
                if from_path.is_symlink() or not from_path.is_file():
                    raise FileNotFoundError(f"Stable baseline case metrics are missing: {from_path}")
                shutil.copy2(from_path, destination / filename)
        else:
            shared.mkdir(parents=True, exist_ok=False)
            gt_dir = Path(config["data"]["liver_gt_dir"]).expanduser().resolve()
            with lora_disabled(runtime.model):
                source_summary = evaluate_step(config, runtime, cases, gt_dir, destination,
                                               logger, save_predictions=False)
            source_summary.update({"status": "complete", "prompt": prompt,
                                   "stable_source_commit": STABLE_COMMIT,
                                   "raw_checkpoint_sha256": RAW_SHA256})
            for filename in ("metrics_per_case.csv", "metrics_per_case_enriched.csv"):
                shutil.copy2(destination / filename, shared / filename)
            source_summary["per_case_csv"] = str(shared / "metrics_per_case.csv")
            source_summary["per_case_enriched_csv"] = str(shared / "metrics_per_case_enriched.csv")
            atomic_json(summary_path, source_summary)
        atomic_json(destination / "metrics_summary.json", source_summary)

        original = run_root / "experiments" / f"ZS_{slug}" / "attempt-001" / "metrics_summary.json"
        if original.is_file() and not original.is_symlink():
            current = json.loads(original.read_text(encoding="utf-8"))
            atomic_json(shared / "comparison_to_workspace_baseline.json", {
                "prompt": prompt,
                "workspace_implementation_mean_dice": current.get("mean_dice"),
                "stable_commit_mean_dice": source_summary.get("mean_dice"),
                "mean_dice_delta_stable_minus_workspace": (
                    float(source_summary["mean_dice"]) - float(current["mean_dice"])
                ),
                "workspace_raw_sha256": current.get("raw_voxtell_sha256"),
                "stable_raw_sha256": RAW_SHA256,
            })
        fcntl.flock(lock_stream.fileno(), fcntl.LOCK_UN)
    return source_summary


def run(args) -> dict:
    base = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    group = str(args.group)
    if group not in base["training_groups"]:
        raise ValueError(f"Unknown training group {group!r}")
    group_config = dict(base["training_groups"][group])
    if group == "L5":
        if not args.base_group or args.base_group not in {"L2", "L3", "L3T", "L4"}:
            raise ValueError("L5 requires --base-group from a completed stage-two group")
        group_config.update(base["training_groups"][args.base_group])
        group_config.update({"description": base["training_groups"]["L5"]["description"],
                             "teacher": "ema_anchor_mix", "anchor_alpha": 0.5})
    prompt = str(group_config["prompt"])
    output_dir = args.lab_dir.expanduser().resolve()
    if output_dir.is_symlink():
        raise ValueError(f"LAB_DIR may not be a symlink: {output_dir}")
    resuming = bool(args.resume)
    if output_dir.exists() and not resuming:
        raise FileExistsError(f"Refusing to reuse LAB_DIR: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "logs").mkdir(exist_ok=True)
    (output_dir / "checkpoints").mkdir(exist_ok=True)
    (output_dir / "validation").mkdir(exist_ok=True)
    cleanup_owned_temp_files(output_dir, "before_training_or_resume")
    logger = logging.getLogger(f"whole_liver_{group}_{output_dir.name}")
    logger.handlers.clear()
    logger.setLevel(logging.INFO)
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    for handler in (logging.StreamHandler(sys.stdout),
                    logging.FileHandler(output_dir / "logs/train.log", mode="a", encoding="utf-8")):
        handler.setFormatter(formatter)
        logger.addHandler(handler)

    cfg = json.loads(json.dumps(base))
    cfg["experiment"]["gpu_id"] = 0
    cfg["experiment"]["group"] = group
    cfg["experiment"]["physical_gpu"] = int(args.physical_gpu)
    cfg["experiment"]["output_dir"] = str(output_dir)
    cfg["model"]["prompt"] = prompt
    cfg["train"]["learning_rate"] = float(group_config["learning_rate"])
    cfg["train"]["loss"] = str(group_config["loss"])
    cfg["train"]["lora_scope"] = str(group_config["lora_scope"])
    cfg["train"]["teacher"] = str(group_config["teacher"])
    cfg["train"]["anchor_alpha"] = float(group_config.get("anchor_alpha", 0.0))
    cfg["train"]["base_group"] = args.base_group
    config_text = json.dumps(cfg, sort_keys=True, ensure_ascii=False, default=str)
    config_hash = hashlib.sha256(config_text.encode("utf-8")).hexdigest()
    config_path = output_dir / "resolved_config.json"
    if resuming:
        saved = json.loads(config_path.read_text(encoding="utf-8"))
        if saved.get("config_hash") != config_hash:
            raise ValueError("Resume config differs from the saved training config")
    else:
        atomic_json(config_path, {**cfg, "config_hash": config_hash,
                                  "stable_source_commit": STABLE_COMMIT,
                                  "initialization": "raw VoxTell only; no adapted checkpoint",
                                  "raw_checkpoint_sha256": RAW_SHA256})

    raw_path = Path(cfg["model"]["model_dir"]).expanduser().resolve() / "checkpoint_final.pth"
    raw_hash = sha256(raw_path)
    if raw_hash != RAW_SHA256:
        raise ValueError(f"Raw VoxTell checkpoint SHA mismatch: {raw_hash}")
    torch.cuda.set_device(0)
    seed_everything(int(cfg["experiment"]["seed"]))
    train_cases, validation_cases = load_split(cfg["data"]["image_dir"], cfg["data"]["split_json"])
    if len(train_cases) != 101 or len(validation_cases) != 44:
        raise ValueError(f"Expected Train101/Validation44, got {len(train_cases)}/{len(validation_cases)}")
    if set(case.name for case in train_cases) & set(case.name for case in validation_cases):
        raise ValueError("Train and Validation cases overlap")
    prompt_cache = output_dir / "prompt_cache"
    runtime = build_runtime(cfg, prompt_cache)
    runtime.model.eval()
    trainable = set_trainable_scope(runtime, group_config["lora_scope"])
    optimizer = make_optimizer(runtime, cfg["train"])
    amp_enabled = bool(cfg["model"].get("amp", True)) and runtime.device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", init_scale=float(cfg["train"]["amp_init_scale"]),
                                  enabled=amp_enabled)
    store = TargetVolumeStore(tuple(int(x) for x in cfg["data"]["patch_size"]), cache_size=2)
    augmentation = StrongViewGenerator({
        "num_views": 2, "style_mix_probability": 0.75, "noise_std": 0.08,
        "gamma_range": [0.7, 1.5], "mixup_alpha": 0.75,
        "blur_probability": 0.5, "brightness_range": [0.8, 1.2],
        "uncertainty_view_mode": "single_photometric",
    }, int(cfg["experiment"]["seed"]) + 901)
    patch_generator = torch.Generator().manual_seed(int(cfg["experiment"]["seed"]) + 1701)

    logger.info("group=%s prompt=%r physical_gpu=%d train=%d val=%d lora_scope=%s trainable=%d lr=%.2g loss=%s teacher=%s",
                group, prompt, args.physical_gpu, len(train_cases), len(validation_cases),
                group_config["lora_scope"], sum(p.numel() for p in trainable),
                float(group_config["learning_rate"]), group_config["loss"], group_config["teacher"])
    logger.info("raw_sha256=%s stable_source_commit=%s; Liver GT is read only for Validation44 evaluation",
                raw_hash, STABLE_COMMIT)

    best_path = output_dir / "checkpoints/best.ckpt"
    latest_path = output_dir / "checkpoints/latest.ckpt"
    ema_state = named_lora_state(runtime.model)
    best_dice = -1.0
    best_step = 0
    stale_validations = 0
    step = 0
    previous_ratio = None
    below_low_dice_declines = 0
    consecutive_nonfinite_updates = 0
    validation_curve = []
    if resuming:
        payload = torch.load(args.resume, map_location="cpu", weights_only=False)
        if payload.get("config_hash") != config_hash or payload.get("raw_checkpoint_sha256") != raw_hash:
            raise ValueError("Resume checkpoint provenance does not match this run")
        load_lora_state_dict(runtime.model, payload["lora_state"])
        optimizer.load_state_dict(payload["optimizer_state"])
        scaler.load_state_dict(payload["scaler_state"])
        ema_state = payload["ema_state"]
        step = int(payload["step"])
        best_dice = float(payload["best_dice"])
        best_step = int(payload["best_step"])
        stale_validations = int(payload["stale_validations"])
        previous_ratio = payload.get("previous_ratio")
        below_low_dice_declines = int(payload.get("below_low_dice_declines", 0))
        validation_curve = list(payload.get("validation_curve", []))
        restore_rng(payload["rng_state"])
        logger.info("resumed latest full state at step=%d", step)
    else:
        initial_dir = output_dir / "validation/step_000000"
        initial_dir.mkdir(exist_ok=False)
        initial = get_initial_baseline(cfg, runtime, validation_cases, prompt, initial_dir, logger)
        initial_row = {"step": 0, **{key: initial.get(key) for key in (
            "mean_dice", "median_dice", "mean_miou", "mean_precision", "mean_recall",
            "mean_hd95", "mean_asd", "tp", "fp", "fn", "mean_predicted_to_gt_volume_ratio",
            "predicted_voxels", "ground_truth_voxels", "empty_prediction_cases")}}
        best_dice = float(initial["mean_dice"])
        best_step = 0
        validation_curve.append(initial_row)
        atomic_checkpoint(best_path, {"step": 0, "best_step": 0, "best_dice": best_dice,
                                      "lora_state": named_lora_state(runtime.model),
                                      "config_hash": config_hash, "raw_checkpoint_sha256": raw_hash,
                                      "prompt": prompt, "kind": "best_inference"}, full_state=False)
        atomic_checkpoint(latest_path, {"step": 0, "lora_state": named_lora_state(runtime.model),
                                        "optimizer_state": optimizer.state_dict(),
                                        "scaler_state": scaler.state_dict(), "ema_state": ema_state,
                                        "rng_state": rng_payload(), "best_dice": best_dice,
                                        "best_step": best_step, "stale_validations": 0,
                                        "previous_ratio": None, "below_low_dice_declines": 0,
                                        "validation_curve": validation_curve,
                                        "config_hash": config_hash,
                                        "raw_checkpoint_sha256": raw_hash}, full_state=True)
        atomic_json(output_dir / "validation/step_000000/metrics_summary.json", initial)

    train_csv = output_dir / "train_metrics.csv"
    if not train_csv.exists():
        with train_csv.open("x", encoding="utf-8", newline="") as stream:
            csv.writer(stream).writerow(["step", "loss", "dice_loss", "bce_loss", "gradient_norm",
                                         "learning_rate", "train_volume_ratio", "amp_scale"])
    early_reason = "maximum_steps"
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    runtime.model.train()
    runtime.model.source_model.eval()
    while step < int(cfg["train"]["maximum_steps"]):
        case = train_cases[int(torch.randint(len(train_cases), (1,), generator=patch_generator).item())]
        patch = make_patch(store, case, runtime.patch_size, patch_generator).unsqueeze(0).to(runtime.device)
        target = teacher_target(runtime, patch, runtime.embedding, group_config["teacher"],
                                float(group_config.get("anchor_alpha", 0.0)), cfg["train"],
                                ema_state if group_config["teacher"] == "ema_anchor_mix" else None,
                                amp_enabled)
        view = augmentation.make_views(patch, patch, count=2)[1]
        student_image = view.image.to(runtime.device)
        target = view.align_model_output(target)
        optimizer.zero_grad(set_to_none=True)
        amp = torch.autocast("cuda", dtype=torch.float16) if amp_enabled else torch.autocast("cpu", enabled=False)
        with amp:
            student_logits = runtime.model(student_image, runtime.embedding)
        loss, pieces = train_loss(student_logits, target, group_config["loss"])
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        gradient_norm = float(torch.nn.utils.clip_grad_norm_(trainable, float(cfg["train"]["max_grad_norm"])))
        finite = math.isfinite(gradient_norm) and all(
            p.grad is None or bool(torch.isfinite(p.grad).all()) for p in trainable
        )
        if finite:
            scaler.step(optimizer)
            scaler.update()
            step += 1
            consecutive_nonfinite_updates = 0
            if group_config["teacher"] == "ema_anchor_mix":
                current = named_lora_state(runtime.model)
                decay = float(cfg["train"]["ema_decay"])
                ema_state = {key: (ema_state[key] * decay + current[key] * (1.0 - decay))
                             for key in current}
        else:
            scaler.update()
            consecutive_nonfinite_updates += 1
            logger.warning("non-finite gradient at attempted step %d; optimizer skipped", step + 1)
            if consecutive_nonfinite_updates >= 3:
                early_reason = "three_consecutive_nonfinite_gradient_updates"
                logger.error("stopping after three non-finite optimizer updates")
                raise FloatingPointError(early_reason)
            continue
        lr = float(optimizer.param_groups[0]["lr"])
        with train_csv.open("a", encoding="utf-8", newline="") as stream:
            csv.writer(stream).writerow([step, float(loss.detach()), pieces["dice_loss"],
                                         pieces["bce_loss"], gradient_norm, lr,
                                         pieces["train_volume_ratio"], scaler.get_scale()])
        if step == 0 or step % int(cfg["train"]["validation_every"]) != 0:
            continue
        runtime.model.eval()
        valid_out = output_dir / f"validation/step_{step:06d}"
        valid_out.mkdir(exist_ok=False)
        metrics = evaluate_step(cfg, runtime, validation_cases,
                                Path(cfg["data"]["liver_gt_dir"]).expanduser().resolve(),
                                valid_out, logger, save_predictions=False)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        runtime.model.train()
        runtime.model.source_model.eval()
        dice = float(metrics["mean_dice"])
        ratio = float(metrics["mean_predicted_to_gt_volume_ratio"])
        prior_ratio = previous_ratio
        improved = dice > best_dice
        if improved:
            best_dice, best_step, stale_validations = dice, step, 0
            atomic_checkpoint(best_path, {"step": step, "best_step": step, "best_dice": dice,
                                          "lora_state": named_lora_state(runtime.model),
                                          "config_hash": config_hash, "raw_checkpoint_sha256": raw_hash,
                                          "prompt": prompt, "kind": "best_inference"}, full_state=False)
        else:
            stale_validations += 1
        if dice < 0.3 and validation_curve and dice < float(validation_curve[-1]["mean_dice"]):
            below_low_dice_declines += 1
        else:
            below_low_dice_declines = 0
        record = {"step": step, **{key: metrics.get(key) for key in (
            "mean_dice", "median_dice", "mean_miou", "mean_precision", "mean_recall",
            "mean_hd95", "mean_asd", "tp", "fp", "fn", "mean_predicted_to_gt_volume_ratio",
            "pooled_predicted_to_gt_volume_ratio", "predicted_voxels", "ground_truth_voxels",
            "empty_prediction_cases")}}
        record["best_so_far"] = best_dice
        record["best_step"] = best_step
        record["stale_validations"] = stale_validations
        validation_curve.append(record)
        atomic_json(output_dir / "progress.json", {"status": "running", "group": group,
                                                    "step": step, "best_step": best_step,
                                                    "best_validation_dice": best_dice,
                                                    "latest_validation_dice": dice,
                                                    "latest_volume_ratio": ratio})
        logger.info("validation step=%d dice=%.6f best=%.6f@%d volume_ratio=%.4f precision=%.4f recall=%.4f fp=%d",
                    step, dice, best_dice, best_step, ratio, metrics["mean_precision"],
                    metrics["mean_recall"], metrics["fp"])
        latest_payload = {
            "step": step, "lora_state": named_lora_state(runtime.model),
            "optimizer_state": optimizer.state_dict(), "scaler_state": scaler.state_dict(),
            "ema_state": ema_state, "rng_state": rng_payload(),
            "best_dice": best_dice, "best_step": best_step,
            "stale_validations": stale_validations, "previous_ratio": ratio,
            "below_low_dice_declines": below_low_dice_declines,
            "validation_curve": validation_curve, "config_hash": config_hash,
            "raw_checkpoint_sha256": raw_hash,
        }
        atomic_checkpoint(latest_path, latest_payload, full_state=True)
        if (prior_ratio is not None and ratio > float(prior_ratio) * float(cfg["train"]["rapid_volume_growth_factor"])
                and ratio > 1.5 and metrics["fp"] > int(validation_curve[0].get("fp", 0)) * 1.5):
            early_reason = "rapid_foreground_expansion_and_fp_growth"
            logger.warning("stopping: rapid liver-volume expansion and FP growth")
            break
        if ratio < float(cfg["train"]["foreground_ratio_stop_low"]):
            early_reason = "foreground_collapse"
            logger.warning("stopping: predicted foreground volume collapsed")
            break
        if ratio > float(cfg["train"]["foreground_ratio_stop_high"]):
            early_reason = "foreground_volume_expansion"
            logger.warning("stopping: predicted foreground volume exceeded safety bound")
            break
        previous_ratio = ratio
        if below_low_dice_declines >= int(cfg["train"]["early_stop_low_dice_runs"]):
            early_reason = "three_declining_validations_below_0.3"
            logger.warning("stopping: Dice below 0.3 and declining for three validations")
            break
        if stale_validations >= int(cfg["train"]["early_stopping_patience"]):
            early_reason = "validation_early_stopping_patience"
            logger.info("stopping after %d validations without strict improvement", stale_validations)
            break

    if step > 0 and not latest_path.exists():
        raise RuntimeError("Training ended without a recoverable latest checkpoint")
    if step > 0 and step % int(cfg["train"]["validation_every"]) != 0:
        latest_payload = {"step": step, "lora_state": named_lora_state(runtime.model),
                          "optimizer_state": optimizer.state_dict(), "scaler_state": scaler.state_dict(),
                          "ema_state": ema_state, "rng_state": rng_payload(),
                          "best_dice": best_dice, "best_step": best_step,
                          "stale_validations": stale_validations, "previous_ratio": previous_ratio,
                          "below_low_dice_declines": below_low_dice_declines,
                          "validation_curve": validation_curve, "config_hash": config_hash,
                          "raw_checkpoint_sha256": raw_hash}
        atomic_checkpoint(latest_path, latest_payload, full_state=True)
    if step == 0:
        atomic_checkpoint(latest_path, {"step": 0, "lora_state": named_lora_state(runtime.model),
                                        "optimizer_state": optimizer.state_dict(),
                                        "scaler_state": scaler.state_dict(), "ema_state": ema_state,
                                        "rng_state": rng_payload(), "best_dice": best_dice,
                                        "best_step": best_step, "stale_validations": stale_validations,
                                        "previous_ratio": previous_ratio, "below_low_dice_declines": 0,
                                        "validation_curve": validation_curve, "config_hash": config_hash,
                                        "raw_checkpoint_sha256": raw_hash}, full_state=True)

    final_runtime = build_runtime(cfg, output_dir / "prompt_cache")
    final_runtime.model.eval()
    best_payload = torch.load(best_path, map_location="cpu", weights_only=False)
    load_lora_state_dict(final_runtime.model, best_payload["lora_state"])
    independent_dir = output_dir / "independent_best"
    independent_dir.mkdir(exist_ok=False)
    final_metrics = evaluate_step(cfg, final_runtime, validation_cases,
                                  Path(cfg["data"]["liver_gt_dir"]).expanduser().resolve(),
                                  independent_dir, logger, save_predictions=True)
    if abs(float(final_metrics["mean_dice"]) - float(best_payload["best_dice"])) > 1e-10:
        raise RuntimeError("Independent best-checkpoint replay differs from its validation score")
    with (output_dir / "validation_curve.csv").open("x", encoding="utf-8", newline="") as stream:
        keys = list(dict.fromkeys(key for row in validation_curve for key in row))
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        writer.writerows(validation_curve)
    result = {
        "status": "complete", "group": group, "prompt": prompt,
        "base_group": args.base_group, "initialization": "raw VoxTell checkpoint only",
        "raw_checkpoint_sha256": raw_hash, "stable_source_commit": STABLE_COMMIT,
        "best_validation_dice": float(best_payload["best_dice"]),
        "best_step": int(best_payload["best_step"]), "latest_step": step,
        "latest_checkpoint": str(latest_path), "best_checkpoint": str(best_path),
        "early_stop_reason": early_reason, "loss": group_config["loss"],
        "lora_scope": group_config["lora_scope"], "learning_rate": float(group_config["learning_rate"]),
        "teacher": group_config["teacher"], "anchor_alpha": float(group_config.get("anchor_alpha", 0.0)),
        "validation_curve": validation_curve, "independent_best": final_metrics,
        "independent_best_dir": str(independent_dir), "config_hash": config_hash,
    }
    atomic_json(output_dir / "metrics_summary.json", result)
    atomic_json(output_dir / "progress.json", {"status": "complete", "group": group,
                                                "step": step, "best_step": best_step,
                                                "best_validation_dice": best_dice,
                                                "early_stop_reason": early_reason})
    cleanup_owned_temp_files(output_dir, "successful_completion")
    logger.info("complete group=%s best_dice=%.6f@%d latest=%d stop=%s independent=%.6f",
                group, best_dice, best_step, step, early_reason, final_metrics["mean_dice"])
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--group", required=True)
    parser.add_argument("--lab-dir", type=Path, required=True)
    parser.add_argument("--physical-gpu", type=int, required=True)
    parser.add_argument("--base-group")
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    try:
        result = run(args)
        print(json.dumps({"status": result["status"], "group": result["group"],
                          "best_validation_dice": result["best_validation_dice"],
                          "best_step": result["best_step"]}, indent=2))
        return 0
    except Exception as error:
        if not args.lab_dir.is_symlink():
            args.lab_dir.mkdir(parents=True, exist_ok=True)
            try:
                cleanup_owned_temp_files(args.lab_dir, "failed_exit")
            except Exception:
                pass
            try:
                atomic_json(args.lab_dir / "failure.json", {
                    "status": "failed", "group": args.group,
                    "exception": f"{type(error).__name__}: {error}",
                    "traceback": traceback.format_exc(),
                    "resume_checkpoint": str(args.lab_dir / "checkpoints/latest.ckpt"),
                })
            except Exception as record_error:
                print(f"Could not write failure.json without masking the training error: {record_error}",
                      file=sys.stderr)
        raise


if __name__ == "__main__":
    raise SystemExit(main())
