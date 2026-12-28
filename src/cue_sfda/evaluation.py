from __future__ import annotations

import csv
import hashlib
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import nibabel as nib
from nibabel.orientations import axcodes2ornt, io_orientation, ornt_transform
from scipy.ndimage import binary_erosion, distance_transform_edt, generate_binary_structure
from acvl_utils.cropping_and_padding.bounding_boxes import insert_crop_into_image
from acvl_utils.cropping_and_padding.padding import pad_nd_image
from nnunetv2.imageio.nibabel_reader_writer import NibabelIOWithReorient
from nnunetv2.inference.sliding_window_prediction import compute_gaussian
from nnunetv2.inference.sliding_window_prediction import (
    compute_steps_for_sliding_window,
)
from nnunetv2.preprocessing.cropping.cropping import crop_to_nonzero
from nnunetv2.preprocessing.normalization.default_normalization_schemes import (
    ZScoreNormalization,
)
from cue_sfda.dataset_io import CaseRecord, TargetVolumeStore
from cue_sfda.method.source_volume import SourceVolumeCache
from cue_sfda.modeling.voxtell import VoxTellRuntime


def evaluate(
    config: dict,
    runtime: VoxTellRuntime,
    cases: list[CaseRecord],
    gt_path: str | Path,
    output_dir: str | Path,
    logger,
    save_predictions: bool = True,
    save_probabilities: bool = False,
    progress_callback=None,
    forward_context_callback=None,
) -> dict[str, float]:
    gt_root = Path(gt_path).expanduser().resolve()
    if not gt_root.is_dir():
        raise FileNotFoundError(f"GT directory does not exist: {gt_root}")
    output_root = Path(output_dir)
    prediction_dir = output_root / "predictions"
    probability_dir = output_root / "probabilities"
    if save_predictions:
        prediction_dir.mkdir(parents=True, exist_ok=True)
    if save_probabilities:
        probability_dir.mkdir(parents=True, exist_ok=True)
    else:
        output_root.mkdir(parents=True, exist_ok=True)
    reader = NibabelIOWithReorient()
    normalizer = ZScoreNormalization(intensityproperties={})
    liver_config = config.get("liver_adaptation", {})
    source_cache = None
    source_store = None
    source_tile_step = float(config["train"].get("tile_step_size", 0.5))
    if liver_config:
        source_cache = SourceVolumeCache(
            liver_config["teacher_cache_dir"],
            str(config["model"]["prompt"]),
            config["model"],
        )
        source_store = TargetVolumeStore(
            tuple(int(value) for value in config["data"]["patch_size"])
        )
    rows = []
    runtime.model.eval()
    for index, case in enumerate(cases, start=1):
        gt_file = gt_root / case.name
        if not gt_file.is_file():
            raise FileNotFoundError(f"Missing GT file: {gt_file}")
        image, properties = reader.read_images([str(case.image_path)])
        label, _ = reader.read_seg(str(gt_file))
        source_prediction = None
        if source_cache is not None and source_store is not None:
            source_volume, source_slicers, source_geometry = (
                source_store.sliding_window_with_geometry(case, source_tile_step)
            )
            source_prediction = source_cache.get_or_build(
                case,
                source_volume,
                source_slicers,
                source_geometry,
                source_store,
                runtime,
                runtime.embedding,
                config["model"],
                source_tile_step,
                logger,
            )
        probability = predict_volume(
            runtime,
            image,
            normalizer,
            config,
            case=case,
            forward_context_callback=forward_context_callback,
            spacing_mm=tuple(float(value) for value in properties.get("spacing", ())),
        )
        threshold = float(config["evaluation"]["threshold"])
        prediction = probability >= threshold
        label_value = int(config["evaluation"]["label_value"])
        ground_truth = label == label_value
        prediction_sha256 = hashlib.sha256(
            np.ascontiguousarray(prediction, dtype=np.uint8).tobytes()
        ).hexdigest()
        metrics = binary_metrics_full(
            prediction,
            ground_truth,
            spacing=tuple(float(value) for value in properties.get("spacing", (1.0, 1.0, 1.0))),
        )
        spacing = tuple(
            float(value) for value in properties.get("spacing", (1.0, 1.0, 1.0))
        )
        voxel_volume_mm3 = float(np.prod(spacing))
        if save_predictions:
            prediction_path = prediction_dir / case.name
            reader.write_seg(
                prediction.astype(np.uint8),
                str(prediction_path),
                properties,
            )
        if save_probabilities:
            probability_path = probability_dir / case.name
            _write_probability_nifti(probability, probability_path, properties)
        row = {
            "case": case.name,
            **metrics,
            "predicted_voxels": int(prediction.sum()),
            "predicted_volume_mm3": float(prediction.sum()) * voxel_volume_mm3,
            "empty_prediction": int(not prediction.any()),
            "prediction_sha256": prediction_sha256,
            "ground_truth_voxels": int(ground_truth.sum()),
            "ground_truth_volume_mm3": float(ground_truth.sum()) * voxel_volume_mm3,
        }
        if source_prediction is not None:
            teacher_volume = source_prediction.soft_volume
            student_soft_volume = float(probability.astype(np.float64).sum())
            row.update(
                teacher_predicted_voxels=source_prediction.foreground_voxels,
                teacher_soft_volume=teacher_volume,
                student_soft_volume=student_soft_volume,
                student_teacher_soft_volume_ratio=(
                    student_soft_volume / max(teacher_volume, 1e-6)
                ),
                predicted_ground_truth_volume_ratio=(
                    int(prediction.sum()) / max(int(ground_truth.sum()), 1)
                ),
            )
        rows.append(row)
        if progress_callback is not None:
            progress_callback({"phase": "validation", "case_id": case.name,
                               "case_index": index, "case_count": len(cases)})
        logger.info(
            "evaluation=%d/%d case=%s dice=%.6f iou=%.6f",
            index,
            len(cases),
            case.name,
            metrics["dice"],
            metrics["iou"],
        )
    metrics_path = output_root / "metrics_per_case.csv"
    with metrics_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = {
        "mean_dice": float(np.mean([row["dice"] for row in rows])),
        "mean_iou": float(np.mean([row["iou"] for row in rows])),
        "mean_foreground_iou": float(np.mean([row["iou"] for row in rows])),
        "mean_miou": float(np.mean([row["miou"] for row in rows])),
        "mean_precision": float(np.mean([row["precision"] for row in rows])),
        "mean_recall": float(np.mean([row["recall"] for row in rows])),
        "mean_predicted_volume_mm3": float(
            np.mean([row["predicted_volume_mm3"] for row in rows])
        ),
        "empty_prediction_cases": int(
            sum(int(row["empty_prediction"]) for row in rows)
        ),
        "mean_hd95": float(np.mean([row["hd95"] for row in rows])),
        "mean_asd": float(np.mean([row["asd"] for row in rows])),
        "num_cases": len(rows),
    }
    if source_cache is not None:
        summary.update(
            mean_student_teacher_soft_volume_ratio=(
                float(sum(row["student_soft_volume"] for row in rows))
                / max(float(sum(row["teacher_soft_volume"] for row in rows)), 1e-6)
            ),
            mean_predicted_ground_truth_volume_ratio=float(
                np.mean([row["predicted_ground_truth_volume_ratio"] for row in rows])
            ),
            mean_teacher_predicted_voxels=float(
                np.mean([row["teacher_predicted_voxels"] for row in rows])
            ),
            mean_student_soft_volume=float(
                np.mean([row["student_soft_volume"] for row in rows])
            ),
            mean_teacher_soft_volume=float(
                np.mean([row["teacher_soft_volume"] for row in rows])
            ),
        )
    summary_path = output_root / "metrics_summary.csv"
    with summary_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary))
        writer.writeheader()
        writer.writerow(summary)
    logger.info(
        "Evaluation complete: mean_dice=%.6f foreground_iou=%.6f miou=%.6f n=%d",
        summary["mean_dice"],
        summary["mean_iou"],
        summary["mean_miou"],
        summary["num_cases"],
    )
    return summary


def _write_probability_nifti(
    probability: np.ndarray,
    output_path: str | Path,
    properties: dict,
) -> None:
    """Write a float probability volume with the source image's original geometry."""
    nibabel_properties = properties["nibabel_stuff"]
    canonical = nib.Nifti1Image(
        np.asarray(probability, dtype=np.float32).transpose((2, 1, 0)),
        nibabel_properties["reoriented_affine"],
    )
    original_orientation = io_orientation(nibabel_properties["original_affine"])
    canonical_orientation = axcodes2ornt("RAS")
    from_canonical = ornt_transform(canonical_orientation, original_orientation)
    restored = canonical.as_reoriented(from_canonical)
    if not np.allclose(
        nibabel_properties["original_affine"], restored.affine, atol=1e-5
    ):
        raise RuntimeError(f"Could not restore original image affine for {output_path}")
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    nib.save(restored, str(output_path))


@torch.inference_mode()
def predict_volume(
    runtime: VoxTellRuntime,
    image: np.ndarray,
    normalizer: ZScoreNormalization,
    config: dict,
    case: CaseRecord | None = None,
    forward_context_callback=None,
    spacing_mm: tuple[float, float, float] | None = None,
    expected_prompt_count: int | None = None,
) -> np.ndarray:
    if expected_prompt_count is not None:
        expected_prompt_count = int(expected_prompt_count)
        if (expected_prompt_count <= 0 or runtime.embedding.ndim != 3 or
                runtime.embedding.shape[0] != 1 or
                runtime.embedding.shape[1] != expected_prompt_count):
            raise ValueError(
                "Prompt-count contract differs from the runtime text embedding: "
                f"expected={expected_prompt_count}, embedding={tuple(runtime.embedding.shape)}"
            )
    data = image.astype(np.float32, copy=True)
    original_shape = data.shape[1:]
    data, _, bounding_box = crop_to_nonzero(data, None)
    # The frozen supervision cache defines validity as the full nonzero crop
    # bounding box, including internal zero-intensity voxels. Keep the same
    # ROI contract for architecture conditioning; only external padding is
    # invalid. Using ``data != 0`` here changes A2's global coefficient pool.
    valid_data = np.ones(data.shape, dtype=np.float32)
    data = normalizer.run(data, None)
    data_tensor = torch.from_numpy(np.ascontiguousarray(data)).float()
    valid_tensor = torch.from_numpy(np.ascontiguousarray(valid_data)).float()
    patch_size = tuple(int(value) for value in config["data"]["patch_size"])
    padded, revert_slicer = pad_nd_image(
        data_tensor,
        patch_size,
        "constant",
        {"value": 0},
        True,
        None,
    )
    valid_padded, _ = pad_nd_image(
        valid_tensor,
        patch_size,
        "constant",
        {"value": 0},
        True,
        None,
    )
    spatial_shape = tuple(int(value) for value in padded.shape[1:])
    step_size = float(config["evaluation"]["tile_step_size"])
    steps = compute_steps_for_sliding_window(spatial_shape, patch_size, step_size)
    amp_enabled = bool(config["model"].get("amp", True))
    amp_enabled = amp_enabled and runtime.device.type == "cuda"
    accumulation_dtype = torch.float16 if amp_enabled else torch.float32
    accumulated_logits = torch.zeros(
        spatial_shape,
        dtype=accumulation_dtype,
        device=runtime.device,
    )
    normalization = torch.zeros(
        spatial_shape,
        dtype=accumulation_dtype,
        device=runtime.device,
    )
    gaussian = compute_gaussian(
        patch_size,
        sigma_scale=1.0 / 8.0,
        value_scaling_factor=10,
        dtype=accumulation_dtype,
        device=runtime.device,
    )
    amp_context = torch.autocast if amp_enabled else None
    patch_index = 0
    for start_d in steps[0]:
        for start_h in steps[1]:
            for start_w in steps[2]:
                spatial_slice = (
                    slice(start_d, start_d + patch_size[0]),
                    slice(start_h, start_h + patch_size[1]),
                    slice(start_w, start_w + patch_size[2]),
                )
                tile = padded[(slice(None), *spatial_slice)].unsqueeze(0)
                tile = tile.to(runtime.device, non_blocking=True)
                if forward_context_callback is not None:
                    if case is None:
                        raise ValueError("Forward context callback requires a CaseRecord")
                    forward_context_callback(case, spatial_slice, patch_index)
                elif getattr(runtime.model, "architecture", None) is not None:
                    architecture_valid = valid_padded[(slice(None), *spatial_slice)].unsqueeze(0)
                    context = {
                        "architecture_valid_mask": architecture_valid.to(
                            runtime.device, non_blocking=True
                        )
                    }
                    if getattr(runtime.model.architecture, "variant", None) in {"BR0", "BR1", "BR2"}:
                        if spacing_mm is None:
                            raise ValueError("boundary relocation inference requires voxel spacing in mm")
                        context["architecture_spacing_mm"] = torch.as_tensor(
                            spacing_mm, dtype=torch.float32, device=runtime.device
                        ).reshape(1, 3)
                    runtime.model.set_forward_context(**context)
                context = (
                    amp_context("cuda", dtype=torch.float16)
                    if amp_context
                    else nullcontext()
                )
                with context:
                    logits = runtime.model(tile, runtime.embedding)
                if expected_prompt_count is not None and (
                        logits.ndim != 5 or logits.shape[0] != tile.shape[0] or
                        logits.shape[1] != expected_prompt_count):
                    raise RuntimeError(
                        "VoxTell returned a different foreground-prompt layout than requested: "
                        f"expected one batch and {expected_prompt_count} prompt channel(s), "
                        f"got {tuple(logits.shape)}"
                    )
                patch_index += 1
                tile_logits = logits[0, 0].to(dtype=accumulation_dtype)
                accumulated_logits[spatial_slice] += tile_logits * gaussian
                normalization[spatial_slice] += gaussian
    fused_logits = accumulated_logits / normalization.clamp_min(1e-6)
    cropped_probability = torch.sigmoid(fused_logits.float())
    cropped_probability = cropped_probability[revert_slicer[1:]].cpu().numpy()
    restored = np.zeros(original_shape, dtype=np.float32)
    restored = insert_crop_into_image(restored, cropped_probability, bounding_box)
    runtime.model.clear_forward_context()
    return restored


def binary_metrics(
    prediction: np.ndarray,
    ground_truth: np.ndarray,
    epsilon: float = 1e-7,
) -> tuple[float, float]:
    metrics = binary_metrics_full(prediction, ground_truth, epsilon)
    return metrics["dice"], metrics["iou"]


def binary_metrics_full(
    prediction: np.ndarray,
    ground_truth: np.ndarray,
    epsilon: float = 1e-7,
    spacing: tuple[float, ...] | None = None,
) -> dict[str, float]:
    prediction = np.squeeze(prediction).astype(bool, copy=False)
    ground_truth = np.squeeze(ground_truth).astype(bool, copy=False)
    if prediction.shape != ground_truth.shape:
        raise ValueError(
            "Prediction and ground-truth shapes differ after removing singleton "
            f"axes: {prediction.shape} vs {ground_truth.shape}"
        )
    if prediction.ndim < 2:
        raise ValueError(f"Segmentation metrics require spatial arrays, got {prediction.shape}")
    prediction_sum = int(prediction.sum())
    ground_truth_sum = int(ground_truth.sum())
    intersection = int(np.logical_and(prediction, ground_truth).sum())
    total_voxels = int(prediction.size)
    background_union = total_voxels - intersection
    background_intersection = total_voxels - prediction_sum - ground_truth_sum + intersection
    background_iou = (
        (background_intersection + epsilon) / (background_union + epsilon)
        if background_union else 1.0
    )
    if prediction_sum == 0 and ground_truth_sum == 0:
        hd95 = 0.0
        asd = 0.0
    elif prediction_sum == 0 or ground_truth_sum == 0:
        hd95 = float("inf")
        asd = float("inf")
    else:
        sample_spacing = tuple(float(v) for v in (spacing or (1.0,) * prediction.ndim))
        if len(sample_spacing) != prediction.ndim or any(v <= 0.0 for v in sample_spacing):
            raise ValueError(f"Invalid spacing for surface metrics: {sample_spacing}")
        structure = generate_binary_structure(prediction.ndim, 1)
        pred_surface = prediction ^ binary_erosion(prediction, structure=structure, border_value=0)
        gt_surface = ground_truth ^ binary_erosion(ground_truth, structure=structure, border_value=0)
        distance_to_gt = distance_transform_edt(~gt_surface, sampling=sample_spacing)
        distance_to_pred = distance_transform_edt(~pred_surface, sampling=sample_spacing)
        distances = np.concatenate((distance_to_gt[pred_surface], distance_to_pred[gt_surface]))
        hd95 = float(np.percentile(distances, 95))
        asd = float(distances.mean())
    if ground_truth_sum == 0:
        score = 1.0 if prediction_sum == 0 else 0.0
        return {
            "dice": score, "iou": score, "precision": score, "recall": 1.0,
            "background_iou": float(background_iou),
            "miou": float((score + background_iou) / 2),
            "hd95": hd95, "asd": asd,
        }
    union = int(np.logical_or(prediction, ground_truth).sum())
    dice = (2.0 * intersection + epsilon) / (
        prediction_sum + ground_truth_sum + epsilon
    )
    iou = (intersection + epsilon) / (union + epsilon)
    precision = 0.0 if prediction_sum == 0 else intersection / prediction_sum
    recall = (intersection + epsilon) / (ground_truth_sum + epsilon)
    return {
        "dice": float(dice),
        "iou": float(iou),
        "background_iou": float(background_iou),
        "miou": float((iou + background_iou) / 2),
        "precision": float(precision),
        "recall": float(recall),
        "hd95": hd95,
        "asd": asd,
    }
