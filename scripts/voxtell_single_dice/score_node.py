"""Score sealed Validation44 predictions in a process separate from training."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
from nnunetv2.imageio.nibabel_reader_writer import NibabelIOWithReorient

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
for local_path in (str(ROOT), str(SRC)):
    if local_path not in sys.path:
        sys.path.insert(0, local_path)

from scripts.voxtell_single_dice.dispatch import _install_data_compat

_install_data_compat()
from cue_sfda.evaluation import binary_metrics_full


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def binary_mask_sha256(mask: np.ndarray) -> str:
    """Hash binary mask bytes using the same convention as cue_sfda.evaluation."""
    binary = np.ascontiguousarray(np.asarray(mask, dtype=np.uint8))
    return hashlib.sha256(binary.tobytes()).hexdigest()


def _region_delta_counts(
    prediction: np.ndarray,
    ground_truth: np.ndarray,
    w_prediction: np.ndarray,
    valid: np.ndarray,
    reliable: np.ndarray,
    reliable_bg: np.ndarray,
) -> dict:
    """Compare a student mask with frozen W inside label-free reliability regions."""
    arrays = [np.asarray(x, dtype=bool) for x in
              (prediction, ground_truth, w_prediction, valid, reliable, reliable_bg)]
    if len({x.shape for x in arrays}) != 1:
        raise ValueError("Prediction, W, label, and reliability masks must share padded geometry")
    pred, gt, w_pred, valid_mask, reliable_mask, reliable_bg_mask = arrays
    regions = {
        "R": valid_mask & reliable_mask,
        "RB": valid_mask & reliable_mask & reliable_bg_mask,
        "non_reliable": valid_mask & ~reliable_mask,
    }
    result = {}
    for name, region in regions.items():
        current = pred & region
        baseline = w_pred & region
        target = gt & region
        current_tp = int((current & target).sum())
        current_fp = int((current & ~target).sum())
        current_fn = int((~current & target).sum())
        w_tp = int((baseline & target).sum())
        w_fp = int((baseline & ~target).sum())
        w_fn = int((~baseline & target).sum())
        true_background = int((region & ~gt).sum())
        name_prefix = f"region_{name}"
        result.update({
            f"{name_prefix}_voxels": int(region.sum()),
            f"{name_prefix}_true_background_voxels": true_background,
            f"{name_prefix}_student_tp": current_tp,
            f"{name_prefix}_student_fp": current_fp,
            f"{name_prefix}_student_fn": current_fn,
            f"{name_prefix}_w_tp": w_tp,
            f"{name_prefix}_w_fp": w_fp,
            f"{name_prefix}_w_fn": w_fn,
            f"{name_prefix}_net_prediction_delta": int(current.sum()) - int(baseline.sum()),
            f"{name_prefix}_new_fp": int((current & ~baseline & ~gt).sum()),
            f"{name_prefix}_eliminated_fp": int((baseline & ~current & ~gt).sum()),
            f"{name_prefix}_recovered_tp": int((current & ~baseline & gt).sum()),
            f"{name_prefix}_lost_tp": int((baseline & ~current & gt).sum()),
            f"{name_prefix}_student_fp_per_10000_true_background": (
                float(10000.0 * current_fp / true_background) if true_background else None
            ),
            f"{name_prefix}_w_fp_per_10000_true_background": (
                float(10000.0 * w_fp / true_background) if true_background else None
            ),
        })
    # Project the existing frozen reliability partition onto the task's named
    # R_bg/U/R_fg regions. R_fg is R minus its stable-background subset.
    region_fields = (
        "voxels", "true_background_voxels", "student_tp", "student_fp", "student_fn",
        "w_tp", "w_fp", "w_fn", "net_prediction_delta", "new_fp", "eliminated_fp",
        "recovered_tp", "lost_tp",
    )
    for alias, source_name in (("R_bg", "RB"), ("U", "non_reliable")):
        for field in region_fields:
            result[f"region_{alias}_{field}"] = result[f"region_{source_name}_{field}"]
    for field in region_fields:
        result[f"region_R_fg_{field}"] = (
            int(result[f"region_R_{field}"]) - int(result[f"region_RB_{field}"])
        )
    for alias in ("R_bg", "U", "R_fg"):
        true_background = result[f"region_{alias}_true_background_voxels"]
        student_fp = result[f"region_{alias}_student_fp"]
        w_fp = result[f"region_{alias}_w_fp"]
        result[f"region_{alias}_student_fp_per_10000_true_background"] = (
            float(10000.0 * student_fp / true_background) if true_background else None
        )
        result[f"region_{alias}_w_fp_per_10000_true_background"] = (
            float(10000.0 * w_fp / true_background) if true_background else None
        )
    return result


def _embed_cropped_mask(
    mask: np.ndarray,
    crop_slicer: tuple[slice, slice, slice],
    padded_slicer: tuple[slice, slice, slice],
    padded_shape: tuple[int, int, int],
    name: str,
) -> np.ndarray:
    """Map an original-volume mask through the DWI crop into frozen W geometry."""
    cropped = np.asarray(mask, dtype=bool)[crop_slicer]
    expected = tuple(int(axis.stop - axis.start) for axis in padded_slicer)
    if cropped.shape != expected:
        raise ValueError(
            f"{name} cropped geometry {cropped.shape} differs from frozen W ROI {expected}"
        )
    embedded = np.zeros(padded_shape, dtype=bool)
    embedded[padded_slicer] = cropped
    return embedded


def _load_frozen_w_region(case_name: str, supervision_dir: Path, view_dir: Path,
                          *, return_probability: bool = False):
    stem = case_name.removesuffix(".nii.gz")
    supervision_path = supervision_dir / f"{stem}.npz"
    view_path = view_dir / f"{stem}.npz"
    for path in (supervision_path, view_path):
        if path.is_symlink() or not path.is_file():
            raise FileNotFoundError(f"Frozen W region dependency is missing or unsafe: {path}")
    with np.load(supervision_path, allow_pickle=False) as archive:
        valid = archive["valid"].astype(bool, copy=True)
        reliable = archive["reliable"].astype(bool, copy=True)
        reliable_bg = archive["reliable_bg"].astype(bool, copy=True)
        metadata = json.loads(str(archive["metadata"].item()))
    with np.load(view_path, allow_pickle=False) as archive:
        w_probability = archive["original"][0].astype(np.float32, copy=True)
        view_metadata = json.loads(str(archive["metadata"].item()))
    if (metadata.get("case_id") != case_name or view_metadata.get("case_id") not in
            {case_name, stem} or metadata.get("gt_used") is not False or
            metadata.get("checkpoint_sha256") != view_metadata.get("model_identity") or
            w_probability.ndim != 3 or valid.ndim != 3 or valid.shape != reliable.shape or
            valid.shape != reliable_bg.shape):
        raise ValueError(f"Frozen W region cache identity or geometry is invalid: {case_name}")
    roi = tuple(slice(int(start), int(stop)) for start, stop in metadata["roi_slicer"])
    roi_shape = tuple(int(axis.stop - axis.start) for axis in roi)
    if w_probability.shape != roi_shape:
        raise ValueError(f"Frozen W probability ROI geometry differs: {case_name}")
    if not np.isfinite(w_probability).all() or np.any((w_probability < 0) | (w_probability > 1)):
        raise ValueError(f"Frozen W probability field is not finite in [0,1]: {case_name}")
    return valid, reliable, reliable_bg, (w_probability if return_probability else w_probability >= 0.5), roi, metadata


def volume_matched_w_topk(probability: np.ndarray, target: np.ndarray, valid: np.ndarray,
                          predicted_voxels: int, total_gt_voxels: int) -> dict:
    """Rank frozen W only; choose exactly the student's volume without label-based ties."""
    probability = np.asarray(probability)
    target = np.asarray(target, dtype=bool)
    valid = np.asarray(valid, dtype=bool)
    if probability.shape != target.shape or target.shape != valid.shape:
        raise ValueError("W Top-K requires aligned probability, target, and valid fields")
    indices = np.flatnonzero(valid.ravel())
    values = probability.ravel()[indices]
    if not np.isfinite(values).all() or np.any((values < 0) | (values > 1)):
        raise ValueError("W Top-K probabilities must be finite in [0,1]")
    k = int(predicted_voxels)
    if k < 0 or k > indices.size or int(total_gt_voxels) < int(target[valid].sum()):
        raise ValueError("W Top-K volume exceeds the valid field or GT total is inconsistent")
    selected = np.zeros(values.size, dtype=bool)
    ties = selected_ties = 0
    cutoff = None
    if k:
        cutoff = float(np.partition(values, values.size - k)[values.size - k])
        selected = values > cutoff
        equal = np.flatnonzero(values == cutoff)
        ties = int(equal.size)
        selected_ties = k - int(selected.sum())
        # flatnonzero is in native D/H/W index order and never inspects labels.
        selected[equal[:selected_ties]] = True
    truth = target.ravel()[indices]
    tp = int(truth[selected].sum())
    w_selected = values >= 0.5
    w_tp = int(truth[w_selected].sum())
    gt_count = int(total_gt_voxels)
    epsilon = 1e-7
    return {
        "w_topk_k": k, "w_topk_tp": tp, "w_topk_fp": k - tp,
        "w_topk_fn": gt_count - tp,
        "w_topk_dice": (2 * tp + epsilon) / (k + gt_count + epsilon),
        "w_topk_precision": (tp + epsilon) / (k + epsilon),
        "w_topk_recall": (tp + epsilon) / (gt_count + epsilon),
        "w_topk_cutoff": cutoff, "w_topk_cutoff_ties": ties,
        "w_topk_selected_cutoff_ties": selected_ties,
        "w_topk_tie_rule": "ascending native D/H/W flat index; no GT access",
        "w_cached_predicted_voxels": int(w_selected.sum()), "w_cached_tp": w_tp,
        "w_cached_dice": (2 * w_tp + epsilon) / (int(w_selected.sum()) + gt_count + epsilon),
    }


def _region_summary(rows: list[dict]) -> dict:
    summary = {}
    for name in ("R", "RB", "non_reliable"):
        prefix = f"region_{name}_"
        total_fields = (
            "voxels", "true_background_voxels", "student_tp", "student_fp", "student_fn",
            "w_tp", "w_fp", "w_fn", "net_prediction_delta", "new_fp", "eliminated_fp",
            "recovered_tp", "lost_tp",
        )
        totals = {field: int(sum(int(row.get(prefix + field, 0) or 0) for row in rows))
                  for field in total_fields}
        true_background = totals["true_background_voxels"]
        totals["student_fp_per_10000_true_background"] = (
            10000.0 * totals["student_fp"] / true_background if true_background else None
        )
        totals["w_fp_per_10000_true_background"] = (
            10000.0 * totals["w_fp"] / true_background if true_background else None
        )
        summary[name] = totals
    return summary


def load_comparison_analyses(specs: list[dict]) -> dict:
    """Read hash-bound prior Validation44 evidence, never weights or test labels."""
    result = {}
    for spec in specs:
        label = spec["label"]
        if label not in {"br0", "br1"} or label in result:
            raise ValueError("Comparison labels must be unique br0/br1")
        path = Path(spec["path"])
        if not path.is_absolute() or path.is_symlink() or not path.is_file() or sha256(path) != spec["sha256"]:
            raise ValueError("Historical comparison analysis is missing or has a mismatched SHA-256")
        analysis = json.loads(path.read_text(encoding="utf-8"))
        config = analysis["actual_config"]
        if (config["method"].lower() != label or int(config["seed"]) != 42
                or config["dataset_split_hash"] != spec["dataset_split_hash"]
                or config["initialization_hash"] != spec["initialization_hash"]
                or analysis["validation"]["split"] != "Validation44"):
            raise ValueError("Historical comparison uses a different method, seed, initialization, or split")
        rows = analysis["sample_metrics"]
        by_case = {row["case"]: row for row in rows}
        if len(rows) != 44 or len(by_case) != 44:
            raise ValueError("Historical comparison must contain 44 unique cases")
        result[label] = {"rows": by_case, "spec": spec}
    return result


def score_sealed_node(node_dir: Path, gt_dir: Path, label_value: int,
                      w_supervision_dir: Path | None = None,
                      w_view_dir: Path | None = None,
                      image_dir: Path | None = None,
                      volume_matched_topk: bool = False,
                      comparison_analyses: list[dict] | None = None) -> dict:
    """Verify a sealed prediction manifest, then read Validation labels and score it."""
    node_dir = node_dir.resolve()
    gt_dir = gt_dir.resolve()
    seal_path = node_dir / "sealed_predictions.json"
    seal = json.loads(seal_path.read_text(encoding="utf-8"))
    if seal.get("schema") != "voxtell-single-dice-sealed-predictions-v1":
        raise ValueError("Unsupported sealed-prediction manifest")
    comparisons = load_comparison_analyses(comparison_analyses or [])
    sealed_case_ids = {item["case_id"] for item in seal["cases"]}
    if any(set(item["rows"]) != sealed_case_ids for item in comparisons.values()):
        raise ValueError("Comparison cases differ from this sealed Validation44 set")
    reader = NibabelIOWithReorient()
    if (w_supervision_dir is None) != (w_view_dir is None):
        raise ValueError("Both frozen W supervision and view directories must be supplied together")
    w_supervision_dir = w_supervision_dir.resolve() if w_supervision_dir is not None else None
    w_view_dir = w_view_dir.resolve() if w_view_dir is not None else None
    rows = []
    if w_supervision_dir is not None and image_dir is None:
        raise ValueError("DWI image directory is required to map full-volume predictions into W crop geometry")
    image_dir = image_dir.resolve() if image_dir is not None else None
    for item in seal["cases"]:
        case_name = str(item["case_id"])
        if Path(case_name).name != case_name or case_name in {"", ".", ".."}:
            raise ValueError("Sealed case ID is not a single safe filename")
        rel = Path(str(item["prediction_path"]))
        if rel.is_absolute() or ".." in rel.parts:
            raise ValueError("Prediction manifest path escapes the sealed node directory")
        pred_path = node_dir / rel
        if pred_path.is_symlink() or not pred_path.is_file():
            raise FileNotFoundError(f"Sealed prediction missing or unsafe: {pred_path}")
        pred_hash = sha256(pred_path)
        if pred_hash != item["sha256"]:
            raise ValueError(f"Sealed prediction hash mismatch: {case_name}")
        gt_path = gt_dir / case_name
        if gt_path.is_symlink() or not gt_path.is_file():
            raise FileNotFoundError(f"Validation label missing or unsafe: {gt_path}")
        prediction, _ = reader.read_seg(str(pred_path))
        ground_truth, properties = reader.read_seg(str(gt_path))
        prediction = np.squeeze(prediction) != 0
        ground_truth = np.squeeze(ground_truth) == int(label_value)
        if prediction.shape != ground_truth.shape:
            raise ValueError(f"Prediction/label geometry differs for {case_name}")
        tp = int(np.logical_and(prediction, ground_truth).sum())
        fp = int(np.logical_and(prediction, ~ground_truth).sum())
        fn = int(np.logical_and(~prediction, ground_truth).sum())
        spacing = tuple(float(value) for value in properties.get("spacing", (1.0, 1.0, 1.0)))
        metrics = binary_metrics_full(prediction, ground_truth, spacing=spacing)
        row = {
            "case": case_name,
            **metrics,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "predicted_voxels": int(prediction.sum()),
            "ground_truth_voxels": int(ground_truth.sum()),
            "empty_prediction": int(not prediction.any()),
            "empty_ground_truth": int(not ground_truth.any()),
            "nonempty_tp_zero": int(bool(prediction.any()) and tp == 0),
            "prediction_sha256": pred_hash,
            "prediction_mask_sha256": binary_mask_sha256(prediction),
        }
        if w_supervision_dir is not None and w_view_dir is not None:
            valid, reliable, reliable_bg, w_probability, roi, w_metadata = _load_frozen_w_region(
                case_name, w_supervision_dir, w_view_dir, return_probability=True
            )
            w_prediction = w_probability >= 0.5
            from nnunetv2.preprocessing.cropping.cropping import crop_to_nonzero

            if image_dir is None:
                raise ValueError("DWI image directory is required for frozen W region analysis")
            image_path = image_dir / case_name
            if image_path.is_symlink() or not image_path.is_file():
                raise FileNotFoundError(f"DWI image missing or unsafe for W region mapping: {image_path}")
            image, _ = reader.read_images([str(image_path)])
            _, _, crop_bbox = crop_to_nonzero(image.astype(np.float32, copy=False), None)
            crop_slicer = tuple(
                slice(int(axis[0]), int(axis[1])) for axis in crop_bbox
            )
            if tuple(int(axis) for axis in image.shape[-3:]) != prediction.shape:
                raise ValueError(f"Prediction geometry differs from DWI image geometry: {case_name}")
            padded_prediction = _embed_cropped_mask(
                prediction, crop_slicer, roi, valid.shape, "prediction"
            )
            padded_ground_truth = _embed_cropped_mask(
                ground_truth, crop_slicer, roi, valid.shape, "ground truth"
            )
            padded_w_prediction = np.zeros(valid.shape, dtype=bool)
            if w_prediction.shape != tuple(int(axis.stop - axis.start) for axis in roi):
                raise ValueError(f"Frozen W probability ROI geometry is invalid: {case_name}")
            padded_w_prediction[roi] = w_prediction
            row["frozen_quality_group"] = str(w_metadata.get("assigned_branch", "unknown"))
            row["w_initial_empty_prediction"] = int(not w_prediction.any())
            raw_tp = int((padded_w_prediction & padded_ground_truth).sum())
            raw_fp = int((padded_w_prediction & ~padded_ground_truth).sum())
            raw_fn = int((~padded_w_prediction & padded_ground_truth).sum())
            row["w_initial_tp"] = raw_tp
            row["w_initial_fp"] = raw_fp
            row["w_initial_fn"] = raw_fn
            row["w_initial_hit"] = int(raw_tp > 0)
            row["w_initial_zero_hit"] = int(raw_tp == 0)
            row["w_initial_nonempty_zero_hit"] = int(bool(padded_w_prediction.any()) and raw_tp == 0)
            row.update(_region_delta_counts(
                padded_prediction, padded_ground_truth, padded_w_prediction,
                valid, reliable, reliable_bg,
            ))
            if volume_matched_topk:
                row.update(volume_matched_w_topk(
                    w_probability, padded_ground_truth[roi], valid[roi],
                    int(prediction.sum()), int(ground_truth.sum()),
                ))
                row["dice_minus_volume_matched_w_topk"] = row["dice"] - row["w_topk_dice"]
                row["w_probability_sha256"] = hashlib.sha256(
                    np.ascontiguousarray(w_probability).tobytes()
                ).hexdigest()
                row["w_topk_probability_source"] = "frozen original[0] cache converted to float32"
                for label, evidence in comparisons.items():
                    prior = evidence["rows"][case_name]
                    control = volume_matched_w_topk(
                        w_probability, padded_ground_truth[roi], valid[roi],
                        int(prior["predicted_voxels"]), int(ground_truth.sum()),
                    )
                    row.update({f"{label}_{key}": value for key, value in control.items()})
                    row[f"{label}_dice"] = float(prior["dice"])
                    row[f"{label}_dice_minus_volume_matched_w_topk"] = float(prior["dice"]) - control["w_topk_dice"]
        rows.append(row)
    if len(rows) != 44 or len({row["case"] for row in rows}) != 44:
        raise ValueError(f"Expected 44 unique sealed Validation44 predictions, found {len(rows)}")
    fields = list(rows[0])
    with (node_dir / "metrics_per_case.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
        handle.flush()
        os.fsync(handle.fileno())
    summary = {
        "num_cases": len(rows),
        "mean_dice": float(np.mean([row["dice"] for row in rows])),
        "median_dice": float(np.median([row["dice"] for row in rows])),
        "mean_iou": float(np.mean([row["iou"] for row in rows])),
        "mean_miou": float(np.mean([row["miou"] for row in rows])),
        "mean_precision": float(np.mean([row["precision"] for row in rows])),
        "mean_recall": float(np.mean([row["recall"] for row in rows])),
        "mean_hd95": float(np.mean([row["hd95"] for row in rows])),
        "mean_asd": float(np.mean([row["asd"] for row in rows])),
        "mean_predicted_to_gt_volume_ratio": float(np.mean([
            row["predicted_voxels"] / max(row["ground_truth_voxels"], 1) for row in rows
        ])),
        "pooled_predicted_to_gt_volume_ratio": float(
            sum(row["predicted_voxels"] for row in rows) /
            max(sum(row["ground_truth_voxels"] for row in rows), 1)
        ),
        "predicted_voxels": int(sum(row["predicted_voxels"] for row in rows)),
        "ground_truth_voxels": int(sum(row["ground_truth_voxels"] for row in rows)),
        "hd95_valid_cases": int(sum(np.isfinite(row["hd95"]) for row in rows)),
        "asd_valid_cases": int(sum(np.isfinite(row["asd"]) for row in rows)),
        "empty_prediction_cases": int(sum(row["empty_prediction"] for row in rows)),
        "empty_ground_truth_cases": int(sum(row["empty_ground_truth"] for row in rows)),
        "nonempty_tp_zero_cases": int(sum(row["nonempty_tp_zero"] for row in rows)),
        "tp": int(sum(row["tp"] for row in rows)),
        "fp": int(sum(row["fp"] for row in rows)),
        "fn": int(sum(row["fn"] for row in rows)),
        "sealed_predictions_sha256": sha256(seal_path),
    }
    summary_fields = list(summary)
    with (node_dir / "metrics_summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=summary_fields)
        writer.writeheader()
        writer.writerow(summary)
        handle.flush()
        os.fsync(handle.fileno())
    nonfinite = [key for key, value in summary.items()
                 if isinstance(value, (int, float)) and not np.isfinite(value)]
    json_summary = {
        key: (None if isinstance(value, (int, float)) and not np.isfinite(value) else value)
        for key, value in summary.items()
    }
    json_summary["nonfinite_summary_fields"] = nonfinite
    if w_supervision_dir is not None and w_view_dir is not None:
        json_summary["region_analysis"] = _region_summary(rows)
        if volume_matched_topk:
            json_summary["volume_matched_w_topk"] = {
                "case_count": len(rows),
                "mean_dice": float(np.mean([row["w_topk_dice"] for row in rows])),
                "mean_cached_w_dice": float(np.mean([row["w_cached_dice"] for row in rows])),
                "student_wins": sum(row["dice_minus_volume_matched_w_topk"] > 0 for row in rows),
                "student_losses": sum(row["dice_minus_volume_matched_w_topk"] < 0 for row in rows),
                "equal_volume_verified": all(row["w_topk_k"] == row["predicted_voxels"] for row in rows),
                "cutoff_tie_cases": sum(row["w_topk_cutoff_ties"] > 1 for row in rows),
                "w_hit_cases": sum(row["w_cached_tp"] > 0 for row in rows),
                "w_zero_overlap_cases": sum(row["w_cached_tp"] == 0 for row in rows),
                "w_empty_cases": sum(row["w_cached_predicted_voxels"] == 0 for row in rows),
                "interpretation": "cached W ranking control; ties use fixed index order; no prediction threshold changed",
            }
            json_summary["historical_volume_matched_w_topk"] = {
                label: {
                    "evidence": evidence["spec"], "case_count": len(rows),
                    "student_mean_dice": float(np.mean([row[f"{label}_dice"] for row in rows])),
                    "w_topk_mean_dice": float(np.mean([row[f"{label}_w_topk_dice"] for row in rows])),
                    "student_wins": sum(row[f"{label}_dice_minus_volume_matched_w_topk"] > 0 for row in rows),
                    "student_losses": sum(row[f"{label}_dice_minus_volume_matched_w_topk"] < 0 for row in rows),
                } for label, evidence in comparisons.items()
            }
        region_path = node_dir / "metrics_region_summary.json"
        region_temporary = node_dir / "metrics_region_summary.json.writing"
        region_temporary.write_text(json.dumps(json_summary["region_analysis"], ensure_ascii=False,
                                                sort_keys=True, indent=2, allow_nan=False) + "\n",
                                    encoding="utf-8")
        os.replace(region_temporary, region_path)
    temporary = node_dir / "metrics_summary.json.writing"
    temporary.write_text(json.dumps(json_summary, ensure_ascii=False, sort_keys=True,
                                    indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temporary, node_dir / "metrics_summary.json")
    return json_summary


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--node-dir", type=Path, required=True)
    parser.add_argument("--gt-dir", type=Path, required=True)
    parser.add_argument("--label-value", type=int, default=1)
    parser.add_argument("--w-supervision-dir", type=Path)
    parser.add_argument("--w-view-dir", type=Path)
    parser.add_argument("--image-dir", type=Path)
    parser.add_argument("--volume-matched-w-topk", action="store_true")
    parser.add_argument("--comparison-analyses", default="[]")
    args = parser.parse_args()
    print(json.dumps(score_sealed_node(
        args.node_dir, args.gt_dir, args.label_value,
        args.w_supervision_dir, args.w_view_dir, args.image_dir, args.volume_matched_w_topk,
        json.loads(args.comparison_analyses),
    ), sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
