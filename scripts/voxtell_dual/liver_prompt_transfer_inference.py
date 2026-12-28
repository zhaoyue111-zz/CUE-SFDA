#!/usr/bin/env python3
"""Run an exploratory single-prompt liver transfer inference on Validation44.

The project has no independent DWI Test Split. The configured ``test_cases``
are the historical Validation44 used for model selection, so every artifact
from this script is explicitly labeled exploratory rather than independent.
"""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import logging
import math
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import torch
import yaml
from matplotlib.patches import Patch
from nnunetv2.imageio.nibabel_reader_writer import NibabelIOWithReorient
from nnunetv2.preprocessing.normalization.default_normalization_schemes import ZScoreNormalization

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts/voxtell_dual"))

from cue_sfda.dataset_io import load_split  # noqa: E402
from cue_sfda.evaluation import binary_metrics_full, predict_volume  # noqa: E402
from cue_sfda.modeling import build_runtime  # noqa: E402
from cue_sfda.modeling.lora import (  # noqa: E402
    configure_lora_route,
    dual_lora_route_for_case,
    load_lora_state_dict,
    load_trainable_parameter_state_dict,
)
from train_group import parameter_state_hash, read_route, select_parameters  # noqa: E402


PROMPT = "liver"
PROMPT_COUNT = 1
THRESHOLD = 0.5
LIVER_LABEL_VALUE = 1
GROUP = "DWI_P_Split"
LAB_RELATIVE = Path(
    "outputs/voxtell_dwi_dual_lora_20261227/experiments/DWI_P_Split/attempt-001"
)
DEFAULT_OUTPUT = ROOT / "outputs/voxtell_dwi_liver_prompt_test"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f".{os.getpid()}.writing")
    try:
        with temp.open("x", encoding="utf-8") as stream:
            json.dump(payload, stream, sort_keys=True, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        json.loads(temp.read_text(encoding="utf-8"))
        os.replace(temp, path)
    finally:
        if temp.is_file() and not temp.is_symlink():
            temp.unlink()


def write_prediction(reader: NibabelIOWithReorient, mask: np.ndarray,
                     properties: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name.removesuffix(".nii.gz") + ".writing.nii.gz")
    if temp.exists() or temp.is_symlink():
        raise FileExistsError(f"Prediction temporary path already exists: {temp}")
    reader.write_seg(np.asarray(mask, dtype=np.uint8), str(temp), properties)
    reloaded, _ = reader.read_seg(str(temp))
    if np.squeeze(reloaded).shape != mask.shape or not np.array_equal(
            np.squeeze(reloaded).astype(bool), np.asarray(mask, dtype=bool)):
        temp.unlink(missing_ok=True)
        raise RuntimeError(f"Saved NIfTI prediction failed an immediate round-trip check: {temp}")
    os.replace(temp, path)


def mask_sha256(mask: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(mask, dtype=np.uint8).tobytes()).hexdigest()


def configure_case_route(runtime, route: dict[str, str], case_id: str) -> str:
    branch = route.get(case_id)
    if branch not in {"high", "low"}:
        raise ValueError(f"Case has no frozen DWI_P_Split quality route: {case_id}")
    enabled, _ = dual_lora_route_for_case(GROUP, branch)
    configure_lora_route(runtime.model, enabled=enabled, trainable=())
    return branch


def inventory_cases(cases, liver_gt_dir: Path, reader: NibabelIOWithReorient) -> list[dict]:
    records = []
    for case in cases:
        gt_path = liver_gt_dir / case.name
        if not case.image_path.is_file() or not gt_path.is_file():
            raise FileNotFoundError(f"Missing image or complete Liver GT for {case.name}")
        image_nii = nib.load(str(case.image_path))
        gt_nii = nib.load(str(gt_path))
        if image_nii.shape[-3:] != gt_nii.shape[-3:] or not np.allclose(
                image_nii.affine, gt_nii.affine, rtol=0.0, atol=1e-5):
            raise ValueError(f"Image/Liver GT native geometry differs for {case.name}")
        image, image_properties = reader.read_images([str(case.image_path)])
        label, label_properties = reader.read_seg(str(gt_path))
        if image.shape[1:] != label.shape[1:]:
            raise ValueError(f"Reoriented image/Liver GT shape differs for {case.name}")
        if not np.allclose(image_properties["spacing"], label_properties["spacing"],
                           rtol=0.0, atol=1e-6):
            raise ValueError(f"Reoriented image/Liver GT spacing differs for {case.name}")
        values, counts = np.unique(label, return_counts=True)
        integer_values = [int(round(float(value))) for value in values]
        if any(not math.isclose(float(value), integer, abs_tol=1e-6)
               for value, integer in zip(values, integer_values, strict=True)):
            raise ValueError(f"Liver GT contains non-integer labels for {case.name}: {values}")
        if not set(integer_values).issubset({0, LIVER_LABEL_VALUE}):
            raise ValueError(f"Unexpected Liver GT label encoding for {case.name}: {integer_values}")
        gt_voxels = int(np.count_nonzero(np.squeeze(label) == LIVER_LABEL_VALUE))
        if gt_voxels <= 0:
            raise ValueError(f"Liver GT has no foreground voxels for {case.name}")
        records.append({
            "case_id": case.name,
            "image_path": str(case.image_path),
            "liver_gt_path": str(gt_path),
            "native_shape": list(image_nii.shape[-3:]),
            "reoriented_shape": list(image.shape[1:]),
            "spacing_mm": [float(value) for value in image_properties["spacing"]],
            "label_values": integer_values,
            "label_counts": {str(value): int(count) for value, count in zip(values, counts, strict=True)},
            "liver_gt_voxels": gt_voxels,
            "geometry_match": True,
        })
    return records


def metric_row(prediction: np.ndarray, ground_truth: np.ndarray,
               spacing: tuple[float, float, float]) -> dict:
    pred = np.asarray(prediction, dtype=bool)
    truth = np.asarray(ground_truth, dtype=bool)
    if pred.shape != truth.shape:
        raise ValueError(f"Saved prediction/GT shape mismatch: {pred.shape} vs {truth.shape}")
    metrics = binary_metrics_full(pred, truth, spacing=spacing)
    pred_voxels = int(pred.sum())
    gt_voxels = int(truth.sum())
    if gt_voxels <= 0:
        raise ValueError("Liver GT became empty during independent evaluation")
    ratio = float(pred_voxels / gt_voxels)
    spacing_array = np.asarray(spacing, dtype=np.float64)
    voxel_volume_mm3 = float(np.prod(spacing_array))
    hd95 = float(metrics["hd95"])
    asd = float(metrics["asd"])
    return {
        "dice": float(metrics["dice"]),
        "iou": float(metrics["iou"]),
        "miou": float(metrics["miou"]),
        "precision": float(metrics["precision"]),
        "recall": float(metrics["recall"]),
        "hd95_mm": hd95 if math.isfinite(hd95) else None,
        "asd_mm": asd if math.isfinite(asd) else None,
        "surface_metrics_defined": bool(math.isfinite(hd95) and math.isfinite(asd)),
        "empty_prediction": bool(pred_voxels == 0),
        "predicted_liver_voxels": pred_voxels,
        "ground_truth_liver_voxels": gt_voxels,
        "predicted_liver_volume_mm3": float(pred_voxels * voxel_volume_mm3),
        "ground_truth_liver_volume_mm3": float(gt_voxels * voxel_volume_mm3),
        "predicted_to_gt_volume_ratio": ratio,
        "oversegmentation_by_volume": bool(ratio > 1.0),
        "undersegmentation_by_volume": bool(ratio < 1.0),
        "extrahepatic_false_positive_voxels": int(np.count_nonzero(pred & ~truth)),
        "missed_liver_false_negative_voxels": int(np.count_nonzero(~pred & truth)),
    }


def summarize(rows: list[dict], prefix: str) -> dict:
    def values(key: str) -> list[float]:
        return [float(row[f"{prefix}_{key}"]) for row in rows
                if row.get(f"{prefix}_{key}") is not None]

    out = {}
    for metric in ("dice", "miou", "precision", "recall", "predicted_to_gt_volume_ratio"):
        observed = values(metric)
        out[f"mean_{metric}"] = float(np.mean(observed)) if observed else None
        if metric == "dice" or metric == "predicted_to_gt_volume_ratio":
            out[f"median_{metric}"] = float(np.median(observed)) if observed else None
    for metric in ("hd95_mm", "asd_mm"):
        observed = values(metric)
        out[f"mean_{metric}"] = float(np.mean(observed)) if observed else None
        out[f"median_{metric}"] = float(np.median(observed)) if observed else None
        out[f"{metric}_defined_case_count"] = len(observed)
        out[f"{metric}_undefined_case_count"] = len(rows) - len(observed)
    out.update({
        "case_count": len(rows),
        "empty_prediction_case_count": sum(bool(row[f"{prefix}_empty_prediction"]) for row in rows),
        "fully_missing_liver_case_count": sum(bool(row[f"{prefix}_empty_prediction"]) for row in rows),
        "oversegmentation_case_count": sum(bool(row[f"{prefix}_oversegmentation_by_volume"]) for row in rows),
        "undersegmentation_case_count": sum(bool(row[f"{prefix}_undersegmentation_by_volume"]) for row in rows),
        "predicted_liver_voxels": int(sum(row[f"{prefix}_predicted_liver_voxels"] for row in rows)),
        "ground_truth_liver_voxels": int(sum(row[f"{prefix}_ground_truth_liver_voxels"] for row in rows)),
        "extrahepatic_false_positive_voxels": int(sum(
            row[f"{prefix}_extrahepatic_false_positive_voxels"] for row in rows)),
        "missed_liver_false_negative_voxels": int(sum(
            row[f"{prefix}_missed_liver_false_negative_voxels"] for row in rows)),
    })
    out["pooled_predicted_to_gt_volume_ratio"] = (
        out["predicted_liver_voxels"] / out["ground_truth_liver_voxels"]
        if out["ground_truth_liver_voxels"] else None
    )
    return out


def save_visualization(case_id: str, roles: list[str], image_path: Path, gt_path: Path,
                       pred_path: Path, raw_pred_path: Path, output_path: Path,
                       reader: NibabelIOWithReorient) -> None:
    image, properties = reader.read_images([str(image_path)])
    gt, _ = reader.read_seg(str(gt_path))
    pred, _ = reader.read_seg(str(pred_path))
    raw_pred, _ = reader.read_seg(str(raw_pred_path))
    image = np.squeeze(image).astype(np.float32, copy=False)
    gt = np.squeeze(gt).astype(bool, copy=False)
    pred = np.squeeze(pred).astype(bool, copy=False)
    raw_pred = np.squeeze(raw_pred).astype(bool, copy=False)
    if not (image.shape == gt.shape == pred.shape == raw_pred.shape):
        raise ValueError(f"Visualization arrays do not share native geometry for {case_id}")
    coords = np.argwhere(gt)
    center = np.rint(coords.mean(axis=0)).astype(int)
    d, h, w = (int(value) for value in center)
    spacing = tuple(float(value) for value in properties["spacing"])
    planes = (
        ("Sagittal", image[d, :, :], gt[d, :, :], pred[d, :, :], raw_pred[d, :, :], spacing[1] / spacing[2]),
        ("Coronal", image[:, h, :], gt[:, h, :], pred[:, h, :], raw_pred[:, h, :], spacing[0] / spacing[2]),
        ("Axial", image[:, :, w], gt[:, :, w], pred[:, :, w], raw_pred[:, :, w], spacing[0] / spacing[1]),
    )
    fig, axes = plt.subplots(1, 3, figsize=(15, 5), constrained_layout=True)
    for axis, (plane, image_slice, gt_slice, pred_slice, raw_slice, aspect) in zip(axes, planes, strict=True):
        axis.imshow(image_slice, cmap="gray", interpolation="nearest", aspect=aspect, origin="lower")
        for mask, color in ((gt_slice, "lime"), (pred_slice, "red"), (raw_slice, "deepskyblue")):
            if np.any(mask):
                axis.contour(mask.astype(np.uint8), levels=[0.5], colors=[color], linewidths=1.2,
                             origin="lower")
        axis.set_title(plane)
        axis.axis("off")
    legend = [Patch(facecolor="none", edgecolor="lime", label="Liver GT"),
              Patch(facecolor="none", edgecolor="red", label="Adapted, liver prompt"),
              Patch(facecolor="none", edgecolor="deepskyblue", label="Raw VoxTell, liver prompt")]
    fig.suptitle(f"{case_id} | roles: {', '.join(roles)}")
    fig.legend(handles=legend, loc="lower center", ncol=3, frameon=False)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def write_report(path: Path, summary: dict, rows: list[dict], roles: dict[str, list[str]],
                 checkpoint: dict, preflight: dict) -> None:
    adapted = summary["adapted"]
    raw = summary["raw_voxtell"]
    comparison = summary["adapted_minus_raw"]
    lowest = min(rows, key=lambda row: (row["adapted_dice"], row["case_id"]))
    best = max(rows, key=lambda row: (row["adapted_dice"], row["case_id"]))
    lines = [
        "# Liver prompt transfer on historical Validation44 (exploratory)", "",
        "> This cohort is not an independent test set. The configured `test_cases` are the historical Validation44 and were used for development/model selection. Results below are exploratory.", "",
        "## Frozen inference setup", "",
        f"- Cases: {summary['case_count']} from `split.json:test_cases` (historical Validation44).",
        f"- Prompt: exactly one text prompt, `{PROMPT}`; no prompt fusion.",
        f"- Threshold: {THRESHOLD:.1f}; no test-time tuning or postprocessing search.",
        f"- Selected checkpoint: `{checkpoint['checkpoint_path']}` (step {checkpoint['iteration']}, recorded Validation44 Dice {checkpoint['best_validation_dice']:.9f}).",
        f"- Checkpoint SHA256: `{checkpoint['checkpoint_sha256']}`.",
        f"- Raw VoxTell base checkpoint: `{checkpoint['base_checkpoint_path']}`.",
        f"- Base SHA256: `{checkpoint['base_checkpoint_sha256']}`.",
        f"- Complete dual-LoRA state loaded: Base tensors {checkpoint['base_lora_tensor_count']}, Recovery tensors {checkpoint['recovery_lora_tensor_count']}; per-case frozen quality route is preserved.",
        f"- Liver GT preflight: {preflight['case_count']} present, label encoding {preflight['label_values']}, image/GT geometry matched for all cases.",
        "- Predictions use the project sliding-window, normalization, crop/pad, sigmoid and native-grid restoration path. The prompt/output contract enforces one batch and one foreground prompt channel.",
        "- Metrics were computed only after inference from independently reloaded NIfTI prediction masks. They did not affect model, threshold, or postprocessing choices.", "",
        "## Adapted model metrics", "",
        f"- Mean Dice: {adapted['mean_dice']:.6f}; median Dice: {adapted['median_dice']:.6f}.",
        f"- Mean mIoU: {adapted['mean_miou']:.6f}; mean precision: {adapted['mean_precision']:.6f}; mean recall: {adapted['mean_recall']:.6f}.",
        f"- Mean HD95: {adapted['mean_hd95_mm'] if adapted['mean_hd95_mm'] is not None else 'undefined'} mm ({adapted['hd95_mm_defined_case_count']} defined, {adapted['hd95_mm_undefined_case_count']} undefined).",
        f"- Mean ASD: {adapted['mean_asd_mm'] if adapted['mean_asd_mm'] is not None else 'undefined'} mm ({adapted['asd_mm_defined_case_count']} defined, {adapted['asd_mm_undefined_case_count']} undefined).",
        f"- Empty predictions: {adapted['empty_prediction_case_count']}/{summary['case_count']}; volume over/under-segmentation cases: {adapted['oversegmentation_case_count']}/{adapted['undersegmentation_case_count']}.",
        f"- Pooled predicted/GT liver volume ratio: {adapted['pooled_predicted_to_gt_volume_ratio']:.6f}; extrahepatic FP voxels: {adapted['extrahepatic_false_positive_voxels']}; missed liver voxels: {adapted['missed_liver_false_negative_voxels']}.",
        "", "## Raw VoxTell comparison", "",
        f"- Raw mean Dice: {raw['mean_dice']:.6f}; adapted minus raw: {comparison['mean_dice']:.6f}.",
        f"- Raw mean recall: {raw['mean_recall']:.6f}; adapted minus raw: {comparison['mean_recall']:.6f}.",
        f"- Raw mean precision: {raw['mean_precision']:.6f}; adapted minus raw: {comparison['mean_precision']:.6f}.",
        "- Both predictions used the same 44 images, `liver` prompt, preprocessing, sliding-window settings, threshold, native-space writer and GT evaluation.",
        "- These paired numbers describe transfer on the reused Validation44 cohort and do not establish independent generalization.", "",
        "## Per-case inspection", "",
        f"- Best Dice: `{best['case_id']}` ({best['adapted_dice']:.6f}).",
        f"- Lowest Dice: `{lowest['case_id']}` ({lowest['adapted_dice']:.6f}).",
        "- Visualizations show GT contours in green, adapted prediction contours in red and raw VoxTell contours in blue, with physical aspect ratios from image spacing. Selected roles: " +
        "; ".join(f"`{case}`: {', '.join(case_roles)}" for case, case_roles in roles.items()) + ".",
        "- Red contours outside green are extrahepatic false positives; green contours without red are missed liver. Review the saved overlays for contour integrity and localized misses.", "",
        "## Outputs", "",
        "- `config_snapshot.yaml`, `test_case_list.json`, `metrics_per_case.csv`, `metrics_summary.json`.",
        "- Adapted masks: `prediction/`; raw baseline masks: `baseline_raw/prediction/`.",
        "- Overlays: `visualizations/`; full log: `logs/inference.log`.",
        "- Reload verification record: `metrics_summary.json` (`prediction_reload_verified=true`).", "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def run(config_path: Path, output_dir: Path, gpu: int) -> dict:
    config_path = config_path.resolve()
    if output_dir.exists() or output_dir.is_symlink():
        raise FileExistsError(f"Refusing to overwrite existing independent output directory: {output_dir}")
    base = json.loads((ROOT / LAB_RELATIVE / "resolved_config.json").read_text(encoding="utf-8"))
    lab = ROOT / LAB_RELATIVE
    best_path = lab / "checkpoints/best.ckpt"
    done_path = lab / "done.json"
    node_path = lab / "validation/nodes/step_0300.json"
    for path in (best_path, done_path, node_path):
        if path.is_symlink() or not path.is_file():
            raise FileNotFoundError(f"Required historical best-checkpoint evidence is missing or unsafe: {path}")
    done = json.loads(done_path.read_text(encoding="utf-8"))
    payload = torch.load(best_path, map_location="cpu", weights_only=False)
    checkpoint_hash = sha256(best_path)
    if (done.get("status") != "completed" or done.get("group") != GROUP or
            int(done.get("best_iteration", -1)) != 300 or
            done.get("best_checkpoint_sha256") != checkpoint_hash or
            payload.get("kind") != "best_inference_checkpoint" or
            int(payload.get("iteration", -1)) != 300 or
            not math.isclose(float(payload.get("best_validation_dice", -1)),
                             float(done.get("best_validation_dice", -2)), rel_tol=0.0, abs_tol=1e-12) or
            payload.get("config_hash") != base.get("config_hash") or
            payload.get("asset_hash") != base.get("asset_hash")):
        raise ValueError("DWI_P_Split best checkpoint does not match its completed step-300 seal")
    base_checkpoint = Path(base["model"]["model_dir"]).expanduser().resolve() / "checkpoint_final.pth"
    base_hash = sha256(base_checkpoint)
    if base_hash != base.get("local_dice", {}).get("raw_model_identity"):
        raise ValueError("Raw VoxTell base checkpoint no longer matches the DWI_P_Split bound identity")
    node = json.loads(node_path.read_text(encoding="utf-8"))
    if (node.get("status") != "committed" or int(node.get("step", -1)) != 300 or
            not math.isclose(float(node.get("mean_dice", -1)),
                             float(payload["best_validation_dice"]), rel_tol=0.0, abs_tol=1e-12)):
        raise ValueError("Step-300 best checkpoint differs from its committed Validation44 node")
    training_prompts = list(base.get("prompts", {}).get("hcc", []))
    if training_prompts != ["liver cancer", "liver tumor", "HCC", "hepatocellular carcinoma"]:
        raise ValueError(f"Unexpected DWI_P_Split training prompt set: {training_prompts}")

    inference_config = copy.deepcopy(base)
    inference_config["model"]["prompt"] = PROMPT
    inference_config["experiment"]["gpu_id"] = int(gpu)
    inference_config["evaluation"]["threshold"] = THRESHOLD
    train_cases, cases = load_split(inference_config["data"]["image_dir"],
                                    inference_config["data"]["split_json"])
    if len(train_cases) != 101 or len(cases) != 44:
        raise ValueError(f"Exploratory split changed: Train={len(train_cases)}, Validation44={len(cases)}")
    case_names = [case.name for case in cases]
    if len(set(case_names)) != 44:
        raise ValueError("The Validation44 case list contains duplicate case IDs")

    liver_gt_dir = Path(inference_config["data"]["liver_gt_dir"]).expanduser().resolve()
    reader = NibabelIOWithReorient()
    inventory = inventory_cases(cases, liver_gt_dir, reader)
    unique_values = sorted({value for record in inventory for value in record["label_values"]})
    if unique_values != [0, 1]:
        raise ValueError(f"Liver GT label encoding is not binary 0/1: {unique_values}")

    route_path = Path(inference_config["local_dice"]["cache_dir"]).resolve().parent / "case_route.csv"
    route, _quality = read_route(route_path, train_cases)
    if not set(case_names).issubset(route):
        raise ValueError("Frozen training route does not cover all Validation44 inference cases")

    output_dir.mkdir(parents=True, exist_ok=False)
    (output_dir / "logs").mkdir()
    logger = logging.getLogger("liver_prompt_transfer")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)
    file_handler = logging.FileHandler(output_dir / "logs/inference.log", mode="x", encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)
    logger.addHandler(file_handler)

    split_path = Path(inference_config["data"]["split_json"]).resolve()
    snapshot = copy.deepcopy(inference_config)
    snapshot["inference_protocol"] = {
        "status": "exploratory_only_not_independent_test",
        "split_key": "test_cases (historical Validation44)",
        "prompt": PROMPT,
        "prompt_count": PROMPT_COUNT,
        "threshold": THRESHOLD,
        "liver_gt_label_value": LIVER_LABEL_VALUE,
        "training_prompts": training_prompts,
        "test_gt_used_for_parameter_selection": False,
        "postprocessing_or_threshold_search": False,
        "checkpoint_path": str(best_path),
        "checkpoint_sha256": checkpoint_hash,
        "checkpoint_iteration": int(payload["iteration"]),
        "checkpoint_best_validation_dice": float(payload["best_validation_dice"]),
        "base_checkpoint_path": str(base_checkpoint),
        "base_checkpoint_sha256": base_hash,
        "quality_route_path": str(route_path),
        "quality_route_sha256": sha256(route_path),
    }
    (output_dir / "config_snapshot.yaml").write_text(
        yaml.safe_dump(snapshot, sort_keys=False, allow_unicode=True), encoding="utf-8"
    )
    case_list = {
        "schema": "cue-sfda-liver-prompt-validation44-exploratory-v1",
        "status": "exploratory_only_not_independent_test",
        "source_split": str(split_path),
        "source_split_sha256": sha256(split_path),
        "split_key": "test_cases",
        "project_role": "historical Validation44; previously used for model selection",
        "case_count": len(cases),
        "prompt": PROMPT,
        "label_value": LIVER_LABEL_VALUE,
        "cases": inventory,
    }
    atomic_json(output_dir / "test_case_list.json", case_list)

    checkpoint_info = {
        "checkpoint_path": str(best_path), "checkpoint_sha256": checkpoint_hash,
        "iteration": int(payload["iteration"]),
        "best_validation_dice": float(payload["best_validation_dice"]),
        "base_checkpoint_path": str(base_checkpoint), "base_checkpoint_sha256": base_hash,
        "base_lora_tensor_count": sum(
            ".lora_" in key and "recovery_lora_" not in key
            for field in ("student_lora_state", "student_trainable_state")
            for key in payload.get(field, {})
        ),
        "recovery_lora_tensor_count": sum(
            ".recovery_lora_" in key
            for field in ("student_lora_state", "student_trainable_state")
            for key in payload.get(field, {})
        ),
    }
    logger.info("scope=exploratory Validation44; prompt=%r; threshold=%.1f; case_count=%d",
                PROMPT, THRESHOLD, len(cases))
    logger.info("checkpoint=%s sha256=%s step=%d dice=%.9f",
                best_path, checkpoint_hash, checkpoint_info["iteration"],
                checkpoint_info["best_validation_dice"])
    logger.info("base_checkpoint=%s sha256=%s", base_checkpoint, base_hash)
    logger.info("liver_gt_preflight=complete cases=%d labels=%s", len(inventory), unique_values)

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this VoxTell 192-cube inference")
    torch.cuda.set_device(int(gpu))
    inference_config["model"]["prompt"] = PROMPT
    prompt_cache = output_dir / "prompt_cache"
    runtime = build_runtime(inference_config, prompt_cache)
    setattr(runtime, "_rank", int(base["model"]["rank"]))
    setattr(runtime, "_alpha", float(base["model"]["alpha"]))
    select_parameters(runtime, GROUP)
    load_lora_state_dict(runtime.model, payload["student_lora_state"])
    load_trainable_parameter_state_dict(runtime.model, payload.get("student_trainable_state", {}))
    loaded_parameter_hash = parameter_state_hash(runtime.trainable_parameters)
    expected_parameter_hash = node.get("student_parameter_sha256")
    if expected_parameter_hash and loaded_parameter_hash != expected_parameter_hash:
        raise ValueError("Loaded Base/Recovery LoRA parameters differ from the committed step-300 best node")
    if (runtime.embedding.ndim != 3 or tuple(runtime.embedding.shape[:2]) != (1, 1)):
        raise ValueError(f"Single-prompt encoding contract failed: {tuple(runtime.embedding.shape)}")
    if runtime.model.architecture is not None:
        raise ValueError("DWI_P_Split unexpectedly contains a post-head architecture")
    for parameter in runtime.model.parameters():
        parameter.requires_grad_(False)
    runtime.model.eval()
    logger.info("prompt_embedding_shape=%s; loaded_student_parameter_sha256=%s",
                tuple(runtime.embedding.shape), loaded_parameter_hash)

    normalizer = ZScoreNormalization(intensityproperties={})
    adapted_dir = output_dir / "prediction"
    raw_dir = output_dir / "baseline_raw/prediction"
    adapted_dir.mkdir(parents=True)
    raw_dir.mkdir(parents=True)
    prediction_hashes = {"adapted": {}, "raw_voxtell": {}}
    route_rows = []
    for index, case in enumerate(cases, start=1):
        image, properties = reader.read_images([str(case.image_path)])
        branch = configure_case_route(runtime, route, case.name)
        adapted_probability = predict_volume(
            runtime, image, normalizer, inference_config, case=case,
            spacing_mm=tuple(float(value) for value in properties.get("spacing", ())),
            expected_prompt_count=PROMPT_COUNT,
        )
        adapted_mask = adapted_probability >= THRESHOLD
        adapted_hash = mask_sha256(adapted_mask)
        write_prediction(reader, adapted_mask, properties, adapted_dir / case.name)
        configure_lora_route(runtime.model, enabled=(), trainable=())
        raw_probability = predict_volume(
            runtime, image, normalizer, inference_config, case=case,
            spacing_mm=tuple(float(value) for value in properties.get("spacing", ())),
            expected_prompt_count=PROMPT_COUNT,
        )
        raw_mask = raw_probability >= THRESHOLD
        raw_hash = mask_sha256(raw_mask)
        write_prediction(reader, raw_mask, properties, raw_dir / case.name)
        prediction_hashes["adapted"][case.name] = adapted_hash
        prediction_hashes["raw_voxtell"][case.name] = raw_hash
        route_rows.append({"case_id": case.name, "frozen_quality_branch": branch})
        atomic_json(output_dir / "progress.json", {
            "status": "inference_in_progress", "case_index": index,
            "case_count": len(cases), "last_case": case.name,
            "prompt": PROMPT, "checkpoint_sha256": checkpoint_hash,
        })
        logger.info("inference=%d/%d case=%s route=%s adapted_voxels=%d raw_voxels=%d",
                    index, len(cases), case.name, branch, int(adapted_mask.sum()),
                    int(raw_mask.sum()))
        del image, adapted_probability, adapted_mask, raw_probability, raw_mask
        if runtime.device.type == "cuda":
            torch.cuda.empty_cache()
    atomic_json(output_dir / "prediction_manifest.json", {
        "status": "complete", "prompt": PROMPT, "threshold": THRESHOLD,
        "case_count": len(cases), "checkpoint_sha256": checkpoint_hash,
        "adapted_prediction_hashes": prediction_hashes["adapted"],
        "raw_voxtell_prediction_hashes": prediction_hashes["raw_voxtell"],
        "routes": route_rows,
    })
    runtime.model.clear_forward_context()
    del runtime, payload
    torch.cuda.empty_cache()

    # Evaluate only after every prediction is sealed to disk. All metrics are
    # recomputed from independently reloaded native-space NIfTI masks.
    rows = []
    reload_verified = {"adapted": 0, "raw_voxtell": 0}
    inventory_by_case = {record["case_id"]: record for record in inventory}
    for index, case in enumerate(cases, start=1):
        record = inventory_by_case[case.name]
        gt, _gt_properties = reader.read_seg(record["liver_gt_path"])
        truth = np.squeeze(gt).astype(bool, copy=False)
        spacing = tuple(float(value) for value in record["spacing_mm"])
        row = {"case_id": case.name, "scope": "historical Validation44 exploratory",
               "prompt": PROMPT, "frozen_quality_branch": route[case.name]}
        for prefix, path in (("adapted", adapted_dir / case.name),
                             ("raw_voxtell", raw_dir / case.name)):
            if path.is_symlink() or not path.is_file():
                raise FileNotFoundError(f"Prediction is missing or unsafe: {path}")
            loaded, _properties = reader.read_seg(str(path))
            prediction = np.squeeze(loaded).astype(bool, copy=False)
            observed_hash = mask_sha256(prediction)
            if observed_hash != prediction_hashes[prefix][case.name]:
                raise ValueError(f"Reloaded NIfTI prediction hash differs for {case.name} ({prefix})")
            reload_verified[prefix] += 1
            for metric, value in metric_row(prediction, truth, spacing).items():
                row[f"{prefix}_{metric}"] = value
        rows.append(row)
        if index % 10 == 0 or index == len(cases):
            logger.info("independent_reload_evaluation=%d/%d", index, len(cases))
    if len(rows) != len(cases) or any(value != len(cases) for value in reload_verified.values()):
        raise RuntimeError("Independent NIfTI reload evaluation did not cover every case")

    fields = list(rows[0])
    with (output_dir / "metrics_per_case.csv").open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    adapted_summary = summarize(rows, "adapted")
    raw_summary = summarize(rows, "raw_voxtell")
    comparison = {
        key: (float(adapted_summary[key] - raw_summary[key])
              if adapted_summary.get(key) is not None and raw_summary.get(key) is not None else None)
        for key in ("mean_dice", "median_dice", "mean_miou", "mean_precision", "mean_recall",
                    "mean_hd95_mm", "mean_asd_mm", "mean_predicted_to_gt_volume_ratio")
    }
    summary = {
        "schema": "cue-sfda-liver-prompt-validation44-exploratory-v1",
        "status": "complete_exploratory_not_independent_test",
        "scope": "historical Validation44 (split.json:test_cases), not an independent Test Split",
        "case_count": len(cases),
        "prompt": PROMPT,
        "prompt_count": PROMPT_COUNT,
        "threshold": THRESHOLD,
        "liver_gt_label_value": LIVER_LABEL_VALUE,
        "checkpoint": checkpoint_info,
        "raw_base_model": {"path": str(base_checkpoint), "sha256": base_hash},
        "training_prompts": training_prompts,
        "loaded_student_parameter_sha256": loaded_parameter_hash,
        "loaded_base_lora_tensor_count": checkpoint_info["base_lora_tensor_count"],
        "loaded_recovery_lora_tensor_count": checkpoint_info["recovery_lora_tensor_count"],
        "quality_route_path": str(route_path),
        "quality_route_sha256": sha256(route_path),
        "split_path": str(split_path),
        "split_sha256": sha256(split_path),
        "liver_gt_case_count": len(inventory),
        "liver_gt_label_values": unique_values,
        "liver_gt_geometry_verified_case_count": len(inventory),
        "test_gt_used_for_parameter_selection": False,
        "threshold_or_postprocessing_search": False,
        "inference_method": "single liver prompt; project predict_volume preprocessing, sliding windows, sigmoid and native-grid restoration",
        "prediction_reload_verified": True,
        "reloaded_prediction_count": reload_verified,
        "adapted": adapted_summary,
        "raw_voxtell": raw_summary,
        "adapted_minus_raw": comparison,
        "visual_cases": {},
    }
    summary_path = output_dir / "metrics_summary.json"
    atomic_json(summary_path, summary)

    best = min(rows, key=lambda row: (-row["adapted_dice"], row["case_id"]))
    lowest = min(rows, key=lambda row: (row["adapted_dice"], row["case_id"]))
    over_candidates = [row for row in rows if row["adapted_oversegmentation_by_volume"]]
    under_candidates = [row for row in rows if row["adapted_undersegmentation_by_volume"]]
    roles = {}
    selected = [("best_dice", best)]
    if over_candidates:
        selected.append(("oversegmentation", min(
            over_candidates, key=lambda row: (-row["adapted_predicted_to_gt_volume_ratio"], row["case_id"]))))
    if under_candidates:
        selected.append(("undersegmentation", min(
            under_candidates, key=lambda row: (row["adapted_predicted_to_gt_volume_ratio"], row["case_id"]))))
    selected.append(("lowest_dice", lowest))
    for role, row in selected:
        roles.setdefault(row["case_id"], []).append(role)
    visual_dir = output_dir / "visualizations"
    visual_dir.mkdir()
    for case_id, case_roles in roles.items():
        case = next(item for item in cases if item.name == case_id)
        filename = case_id.removesuffix(".nii.gz") + "__" + "_".join(case_roles) + ".png"
        save_visualization(case_id, case_roles, case.image_path,
                           liver_gt_dir / case_id, adapted_dir / case_id,
                           raw_dir / case_id, visual_dir / filename, reader)
        logger.info("visualization=%s roles=%s", filename, ",".join(case_roles))
    atomic_json(visual_dir / "selected_cases.json", {"selection_is_reporting_only": True,
                                                       "cases": roles})
    summary["visual_cases"] = roles
    atomic_json(summary_path, summary)
    write_report(output_dir / "experiment_report.md", summary, rows, roles,
                 checkpoint_info,
                 {"case_count": len(inventory), "label_values": unique_values})
    atomic_json(output_dir / "progress.json", {
        "status": "complete", "case_count": len(cases),
        "prompt": PROMPT, "checkpoint_sha256": checkpoint_hash,
        "prediction_reload_verified": True,
    })
    logger.info("complete output_dir=%s mean_dice=%.6f raw_mean_dice=%.6f",
                output_dir, adapted_summary["mean_dice"], raw_summary["mean_dice"])
    for handler in logger.handlers:
        handler.flush()
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path,
                        default=ROOT / "configs/voxtell_dual/dwi_dual_lora.yaml")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--gpu", type=int, default=0)
    args = parser.parse_args()
    run(args.config, args.output_dir.expanduser().resolve(), args.gpu)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
