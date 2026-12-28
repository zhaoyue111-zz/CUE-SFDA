#!/usr/bin/env python3
"""Evaluate one raw VoxTell Liver prompt on the fixed WCH_MRI145 Validation44."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import math
import os
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
import yaml
from nnunetv2.imageio.nibabel_reader_writer import NibabelIOWithReorient
from nnunetv2.preprocessing.normalization.default_normalization_schemes import ZScoreNormalization

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from cue_sfda.dataset_io import load_split  # noqa: E402
from cue_sfda.evaluation import evaluate  # noqa: E402
from cue_sfda.modeling.lora import configure_lora_route  # noqa: E402
from cue_sfda.modeling.voxtell import build_runtime  # noqa: E402


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def mask_sha256(mask: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(mask, dtype=np.uint8).tobytes()).hexdigest()


def atomic_json(path: Path, payload: dict) -> None:
    temp = path.with_name(path.name + f".{os.getpid()}.writing")
    try:
        with temp.open("x", encoding="utf-8") as stream:
            json.dump(payload, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        json.loads(temp.read_text(encoding="utf-8"))
        os.replace(temp, path)
    finally:
        if temp.is_file() and not temp.is_symlink():
            temp.unlink()


def cleanup_owned_temp_files(output_dir: Path, phase: str) -> dict:
    """Remove only orphaned atomic-write files under this baseline LAB_DIR."""
    root = output_dir.resolve()
    removed = []
    for current, directories, filenames in os.walk(root, topdown=True, followlinks=False):
        current_path = Path(current)
        directories[:] = [name for name in directories if not (current_path / name).is_symlink()]
        for name in filenames:
            path = current_path / name
            if not name.endswith(".writing") or path.is_symlink():
                continue
            try:
                size = path.stat(follow_symlinks=False).st_size
                path.unlink()
                removed.append({"path": str(path.relative_to(root)), "bytes": size,
                                "reason": "orphaned temporary file from interrupted atomic write"})
            except FileNotFoundError:
                continue
    record = {"phase": phase, "scope": str(root), "removed": removed,
              "bytes_freed": sum(item["bytes"] for item in removed),
              "retained_predictions": True, "retained_metrics": True}
    with (root / "cleanup.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, sort_keys=True) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    return record


def inventory_validation(cases, gt_dir: Path) -> list[dict]:
    reader = NibabelIOWithReorient()
    records = []
    for case in cases:
        gt_path = gt_dir / case.name
        if not gt_path.is_file() or gt_path.is_symlink():
            raise FileNotFoundError(f"Missing or unsafe Liver GT: {gt_path}")
        image_nii = nib.load(str(case.image_path))
        gt_nii = nib.load(str(gt_path))
        if image_nii.shape[-3:] != gt_nii.shape[-3:] or not np.allclose(
            image_nii.affine, gt_nii.affine, rtol=0.0, atol=1e-5
        ):
            raise ValueError(f"Native image/Liver GT geometry differs: {case.name}")
        image, image_properties = reader.read_images([str(case.image_path)])
        label, label_properties = reader.read_seg(str(gt_path))
        if image.shape[1:] != label.shape[1:]:
            raise ValueError(f"Reoriented image/Liver GT shape differs: {case.name}")
        if not np.allclose(image_properties["spacing"], label_properties["spacing"],
                           rtol=0.0, atol=1e-6):
            raise ValueError(f"Reoriented image/Liver GT spacing differs: {case.name}")
        squeezed = np.squeeze(label)
        values, counts = np.unique(squeezed, return_counts=True)
        integer_values = [int(value) for value in values]
        if integer_values != [0, 1]:
            raise ValueError(f"Expected binary 0/1 Liver GT for {case.name}, got {integer_values}")
        records.append({
            "case_id": case.name,
            "image_path": str(case.image_path),
            "gt_path": str(gt_path),
            "native_shape": list(image_nii.shape[-3:]),
            "spacing_mm": [float(value) for value in image_properties["spacing"]],
            "label_values": integer_values,
            "label_counts": {str(value): int(count) for value, count in zip(values, counts, strict=True)},
            "geometry_match": True,
        })
    return records


def summarize_metrics(rows: list[dict]) -> dict:
    def numeric(key: str) -> list[float]:
        result = []
        for row in rows:
            value = row.get(key)
            if value is not None and math.isfinite(float(value)):
                result.append(float(value))
        return result

    dice = numeric("dice")
    gt_voxels = sum(int(row["ground_truth_voxels"]) for row in rows)
    predicted_voxels = sum(int(row["predicted_voxels"]) for row in rows)
    output = {"case_count": len(rows)}
    for key in ("dice", "miou", "precision", "recall", "hd95", "asd"):
        values = numeric(key)
        output[f"mean_{key}"] = float(np.mean(values)) if values else None
        output[f"{key}_defined_cases"] = len(values)
    output["median_dice"] = float(np.median(dice)) if dice else None
    output["mean_predicted_to_gt_volume_ratio"] = float(np.mean([
        int(row["predicted_voxels"]) / max(int(row["ground_truth_voxels"]), 1)
        for row in rows
    ]))
    output["pooled_predicted_to_gt_volume_ratio"] = predicted_voxels / max(gt_voxels, 1)
    output["predicted_voxels"] = predicted_voxels
    output["ground_truth_voxels"] = gt_voxels
    output["tp"] = sum(int(row["true_positives"]) for row in rows)
    output["fp"] = sum(int(row["false_positives"]) for row in rows)
    output["fn"] = sum(int(row["false_negatives"]) for row in rows)
    output["empty_prediction_cases"] = sum(int(row["empty_prediction"]) for row in rows)
    return output


def run(config_path: Path, output_dir: Path, prompt: str, visible_gpu: int,
        physical_gpu: int) -> dict:
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    prompts = list(config["prompts"]["liver"])
    if prompt not in prompts:
        raise ValueError(f"Prompt is outside the sealed prompt list: {prompt!r}")
    if output_dir.exists() or output_dir.is_symlink():
        raise FileExistsError(f"Refusing to reuse LAB_DIR: {output_dir}")
    config["model"]["prompt"] = prompt
    config["experiment"]["gpu_id"] = int(visible_gpu)
    train_cases, validation_cases = load_split(
        config["data"]["image_dir"], config["data"]["split_json"]
    )
    if len(train_cases) != 101 or len(validation_cases) != 44:
        raise ValueError(f"Expected Train101/Validation44, got {len(train_cases)}/{len(validation_cases)}")
    if set(case.name for case in train_cases) & set(case.name for case in validation_cases):
        raise ValueError("Train101 and Validation44 overlap")
    gt_dir = Path(config["data"]["liver_gt_dir"]).expanduser().resolve()
    inventory = inventory_validation(validation_cases, gt_dir)

    output_dir.mkdir(parents=True, exist_ok=False)
    (output_dir / "logs").mkdir()
    cleanup_owned_temp_files(output_dir, "before_inference")
    logger = logging.getLogger(f"whole_liver_baseline_{prompt.replace(' ', '_')}")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    for handler in (logging.StreamHandler(sys.stdout),
                    logging.FileHandler(output_dir / "logs/inference.log", mode="x", encoding="utf-8")):
        handler.setFormatter(formatter)
        logger.addHandler(handler)

    split_path = Path(config["data"]["split_json"]).resolve()
    base_checkpoint = Path(config["model"]["model_dir"]).expanduser().resolve() / "checkpoint_final.pth"
    if not base_checkpoint.is_file() or base_checkpoint.is_symlink():
        raise FileNotFoundError(f"Raw VoxTell checkpoint is missing or unsafe: {base_checkpoint}")
    base_hash = sha256(base_checkpoint)
    expected_hash = "a3b0f825e358690da1f1d99642933133f05d47dc2572821f3b094fb3cc369470"
    if base_hash != expected_hash:
        raise ValueError(f"Raw VoxTell checkpoint identity changed: {base_hash}")
    split_hash = sha256(split_path)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for 192-cube VoxTell inference")
    torch.cuda.set_device(int(visible_gpu))
    prompt_cache = output_dir / "prompt_cache"
    runtime = build_runtime(config, prompt_cache)
    configure_lora_route(runtime.model, enabled=(), trainable=())
    for parameter in runtime.model.parameters():
        parameter.requires_grad_(False)
    runtime.model.eval()

    logger.info("prompt=%r; visible_gpu=%d; physical_gpu=%d; val_cases=%d",
                prompt, visible_gpu, physical_gpu, len(validation_cases))
    logger.info("raw_voxtell_sha256=%s; split_sha256=%s; gt_dir=%s; label_value=1",
                base_hash, split_hash, gt_dir)
    metrics_dir = output_dir / "validation"
    raw_metrics = evaluate(
        config, runtime, validation_cases, gt_dir, metrics_dir, logger,
        save_predictions=True, save_probabilities=False,
    )
    with (metrics_dir / "metrics_per_case.csv").open("r", newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 44 or len({row["case"] for row in rows}) != 44:
        raise ValueError("Baseline metrics do not contain all 44 unique Validation44 cases")
    enriched = []
    reader = NibabelIOWithReorient()
    for row in rows:
        gt = int(row["ground_truth_voxels"])
        pred = int(row["predicted_voxels"])
        intersection = int(round(float(row["recall"]) * gt)) if gt else 0
        prediction_path = metrics_dir / "predictions" / row["case"]
        reloaded, _ = reader.read_seg(str(prediction_path))
        if mask_sha256(np.squeeze(reloaded)) != row["prediction_sha256"]:
            raise ValueError(f"Prediction NIfTI failed its reload/hash check: {prediction_path}")
        row.update({
            "prompt": prompt,
            "predicted_to_gt_volume_ratio": pred / max(gt, 1),
            "true_positives": intersection,
            "false_positives": pred - intersection,
            "false_negatives": gt - intersection,
            "mIoU": float(row["miou"]),
            "prediction_reload_verified": True,
        })
        enriched.append(row)
    with (metrics_dir / "metrics_per_case_enriched.csv").open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(enriched[0]))
        writer.writeheader()
        writer.writerows(enriched)

    summary = summarize_metrics(enriched)
    summary.update({
        "status": "complete",
        "scope": "WCH_MRI145 DWI Validation44; development/model selection cohort",
        "prompt": prompt,
        "threshold": 0.5,
        "label_value": 1,
        "inference": "raw VoxTell; 192^3 sliding windows; stride ratio 0.5; Gaussian logit fusion; full native-space output",
        "train_case_count": len(train_cases),
        "validation_case_count": len(validation_cases),
        "liver_gt_dir": str(gt_dir),
        "liver_gt_label_values": sorted({value for item in inventory for value in item["label_values"]}),
        "geometry_verified_cases": len(inventory),
        "raw_voxtell_checkpoint": str(base_checkpoint),
        "raw_voxtell_sha256": base_hash,
        "split_path": str(split_path),
        "split_sha256": split_hash,
        "source_revision": "602f2a37908df57f294d883cefe31cd08ddabece",
        "mean_dice_from_evaluator": float(raw_metrics["mean_dice"]),
    })
    atomic_json(output_dir / "metrics_summary.json", summary)
    atomic_json(output_dir / "input_manifest.json", {
        "status": "complete",
        "prompt": prompt,
        "case_count": len(inventory),
        "gt_path": str(gt_dir),
        "label_value": 1,
        "split_sha256": split_hash,
        "raw_voxtell_sha256": base_hash,
        "cases": inventory,
    })
    atomic_json(output_dir / "progress.json", {
        "status": "complete", "prompt": prompt, "case_count": len(validation_cases),
        "mean_dice": summary["mean_dice"], "physical_gpu": physical_gpu,
    })
    cleanup_owned_temp_files(output_dir, "successful_completion")
    logger.info("complete prompt=%r mean_dice=%.9f median_dice=%.9f",
                prompt, summary["mean_dice"], summary["median_dice"])
    for handler in logger.handlers:
        handler.flush()
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/voxtell_whole_liver.yaml")
    parser.add_argument("--lab-dir", type=Path, required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--visible-gpu", type=int, default=0)
    parser.add_argument("--physical-gpu", type=int, required=True)
    args = parser.parse_args()
    lab_dir = args.lab_dir.expanduser().absolute()
    try:
        run(args.config.resolve(), lab_dir, args.prompt, args.visible_gpu, args.physical_gpu)
    except Exception as error:
        if not lab_dir.is_symlink():
            lab_dir.mkdir(parents=True, exist_ok=True)
            try:
                cleanup_owned_temp_files(lab_dir, "failed_exit")
            except Exception:
                pass
            try:
                atomic_json(lab_dir / "failure.json", {
                    "status": "failed", "prompt": args.prompt,
                    "exception": f"{type(error).__name__}: {error}",
                    "traceback": __import__("traceback").format_exc(),
                })
            except Exception as record_error:
                print(f"Could not write failure.json without masking inference error: {record_error}",
                      file=sys.stderr)
        raise
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
