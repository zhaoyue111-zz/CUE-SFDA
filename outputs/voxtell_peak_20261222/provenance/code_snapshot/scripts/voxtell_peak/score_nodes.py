#!/usr/bin/env python3
"""Independent post-seal Validation44 scoring with explicit confusion counts."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from acvl_utils.cropping_and_padding.padding import pad_nd_image
from nnunetv2.preprocessing.cropping.cropping import crop_to_nonzero

from cue_sfda.data import TargetVolumeStore, load_split
from cue_sfda.evaluation import binary_metrics_full
from common import LAB, atomic_json, load_config, sha256_file


def read_route() -> dict[str, dict]:
    path = LAB.parent / "voxtell_mlmp_20261221/assets/hcc/W/case_route.csv"
    with path.open(newline="", encoding="utf-8") as stream:
        return {row["case_id"]: row for row in csv.DictReader(stream) if row["split"] == "validation"}


def load_gt(case, store, geometry, gt_dir: Path, label_value: int) -> np.ndarray:
    image, _ = store.reader.read_images([str(case.image_path)])
    label, _ = store.reader.read_seg(str(gt_dir / case.name))
    _, crop_label, _ = crop_to_nonzero(image, label)
    if crop_label is None:
        raise RuntimeError(f"Missing cropped label for {case.name}")
    label_tensor = torch.from_numpy(np.ascontiguousarray(crop_label)).float()
    padded, _ = pad_nd_image(label_tensor, store.patch_size, "constant", {"value": 0}, True, None)
    return (padded[0][tuple(geometry["roi_slicer"])].numpy() == int(label_value))


def metric_row(case_id: str, model: str, logits: np.ndarray, gt: np.ndarray,
               spacing: tuple[float, ...], route: dict) -> dict:
    pred = logits >= 0.0
    tp = int(np.logical_and(pred, gt).sum(dtype=np.int64))
    pred_voxels = int(pred.sum(dtype=np.int64))
    gt_voxels = int(gt.sum(dtype=np.int64))
    fp = pred_voxels - tp
    fn = gt_voxels - tp
    metrics = binary_metrics_full(pred, gt, spacing=spacing)
    dice = 1.0 if (pred_voxels + gt_voxels) == 0 else 2.0 * tp / (pred_voxels + gt_voxels)
    iou = 1.0 if (pred_voxels + gt_voxels - tp) == 0 else tp / (pred_voxels + gt_voxels - tp)
    precision = 1.0 if pred_voxels == 0 and gt_voxels == 0 else (0.0 if pred_voxels == 0 else tp / pred_voxels)
    recall = 1.0 if gt_voxels == 0 else tp / gt_voxels
    return {
        "case_id": case_id, "model": model, "dice": dice, "iou": iou,
        "background_iou": metrics["background_iou"], "miou": (iou + metrics["background_iou"]) / 2.0,
        "precision": precision, "recall": recall,
        "hd95": metrics["hd95"], "asd": metrics["asd"],
        "hd95_valid": int(np.isfinite(metrics["hd95"])), "asd_valid": int(np.isfinite(metrics["asd"])),
        "tp_voxels": tp, "fp_voxels": fp, "fn_voxels": fn,
        "predicted_voxels": pred_voxels, "ground_truth_voxels": gt_voxels,
        "predicted_volume_ml": float(pred_voxels * np.prod(spacing) / 1000.0),
        "ground_truth_volume_ml": float(gt_voxels * np.prod(spacing) / 1000.0),
        "empty_prediction": int(pred_voxels == 0), "empty_ground_truth": int(gt_voxels == 0),
        "nonempty_zero_overlap": int(pred_voxels > 0 and gt_voxels > 0 and tp == 0),
        "route": route.get("assigned_branch", "unknown"),
        "w_empty": int(route.get("empty_prediction", "0")),
        "route_quality": float(route.get("quality_score", "nan")),
    }


def summarize_rows(rows: list[dict], group: str, step: int) -> list[dict]:
    frame = pd.DataFrame(rows)
    masks = {
        "all": np.ones(len(frame), dtype=bool),
        "High": frame.route.eq("high").to_numpy(),
        "Low_nonempty": (frame.route.eq("low") & frame.w_empty.eq(0)).to_numpy(),
        "Low_empty": (frame.route.eq("low") & frame.w_empty.eq(1)).to_numpy(),
    }
    result = []
    for subgroup, mask in masks.items():
        selected = frame.loc[mask]
        if selected.empty:
            continue
        result.append({
            "group": group, "step": int(step), "subgroup": subgroup, "n_cases": len(selected),
            "mean_dice": float(selected.dice.mean()), "mean_iou": float(selected.iou.mean()),
            "mean_miou": float(selected.miou.mean()), "mean_precision": float(selected.precision.mean()),
            "mean_recall": float(selected.recall.mean()),
            "mean_hd95": float(selected.hd95[np.isfinite(selected.hd95)].mean()) if np.isfinite(selected.hd95).any() else None,
            "mean_asd": float(selected.asd[np.isfinite(selected.asd)].mean()) if np.isfinite(selected.asd).any() else None,
            "hd95_valid_cases": int(selected.hd95_valid.sum()), "asd_valid_cases": int(selected.asd_valid.sum()),
            "tp_voxels": int(selected.tp_voxels.sum()), "fp_voxels": int(selected.fp_voxels.sum()),
            "fn_voxels": int(selected.fn_voxels.sum()),
            "mean_predicted_volume_ml": float(selected.predicted_volume_ml.mean()),
            "nonempty_zero_overlap_cases": int(selected.nonempty_zero_overlap.sum()),
            "empty_prediction_cases": int(selected.empty_prediction.sum()),
        })
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--group", choices=("P3a", "C0", "C1", "C2"), required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    config = load_config()
    run_dir = LAB / args.group / f"seed{args.seed:02d}" / "native"
    done_path = run_dir / "done.json"
    if not done_path.is_file():
        raise FileNotFoundError(f"Refusing to score unsealed inference: {done_path}")
    done = json.loads(done_path.read_text(encoding="utf-8"))
    if done.get("status") != "complete" or done.get("case_count") != 44:
        raise ValueError("Sealed inference does not cover all 44 cases")
    expected_nodes = [300] if args.group == "P3a" else list(range(300, 601, 30))
    if done.get("nodes") != expected_nodes:
        raise ValueError(f"Sealed inference node grid mismatch: {done.get('nodes')} != {expected_nodes}")
    train, validation = load_split(config["data"]["image_dir"], config["data"]["split_json"])
    validation = sorted(validation, key=lambda case: case.name)
    route = read_route()
    if set(route) != {case.name for case in validation}:
        raise ValueError("The frozen W route does not exactly match Validation44")
    store = TargetVolumeStore(tuple(config["data"]["patch_size"]), cache_size=1)
    metrics_dir = LAB / args.group / f"seed{args.seed:02d}" / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    per_case_rows, summary_rows = [], []
    for step in done["nodes"]:
        node_dir = run_dir / f"step_{int(step):06d}"
        node_manifest_path = node_dir / "sealed_predictions.json"
        node_manifest = json.loads(node_manifest_path.read_text(encoding="utf-8"))
        if node_manifest.get("status") != "complete" or node_manifest.get("case_count") != 44:
            raise ValueError(f"Node is not fully sealed: {node_manifest_path}")
        rows = []
        for case in validation:
            path = node_dir / f"{case.name.removesuffix('.nii.gz')}.npz"
            cid = case.name.removesuffix(".nii.gz")
            if node_manifest["prediction_sha256"].get(cid) != sha256_file(path):
                raise ValueError(f"Prediction hash mismatch: {path}")
            with np.load(path, allow_pickle=False) as archive:
                logits = archive["logits"].astype(np.float32, copy=False)
                metadata = json.loads(str(archive["metadata"].item()))
            volume, _, geometry = store.sliding_window_with_geometry(case, float(config["evaluation"]["tile_step_size"]))
            del volume
            if metadata.get("roi_shape") != list(geometry["roi_shape"]):
                raise ValueError(f"Geometry mismatch while scoring {case.name}")
            gt = load_gt(case, store, geometry, Path(config["evaluation"]["gt_path"]), int(config["evaluation"]["label_value"]))
            if logits.shape != gt.shape:
                raise ValueError(f"Logit/label ROI mismatch for {case.name}: {logits.shape}/{gt.shape}")
            rows.append(metric_row(case.name, f"{args.group}_s{args.seed}_i{int(step)}", logits, gt,
                                   tuple(geometry["spacing"]), route[case.name]))
        per_case_rows.extend(rows)
        summary_rows.extend(summarize_rows(rows, args.group, int(step)))
        atomic_json(metrics_dir / f"scored_step_{int(step):06d}.json", {
            "group": args.group, "seed": args.seed, "step": int(step), "case_count": 44,
            "prediction_manifest_sha256": sha256_file(node_manifest_path), "gt_label_value": 1,
            "scored_after_prediction_seal": True,
        })
        print(f"scored {args.group} seed {args.seed} step {step}: mean Dice="
              f"{np.mean([row['dice'] for row in rows]):.6f}", flush=True)
    pd.DataFrame(per_case_rows).to_csv(metrics_dir / "metrics_per_case.csv", index=False)
    pd.DataFrame(summary_rows).to_csv(metrics_dir / "metrics_summary.csv", index=False)
    atomic_json(metrics_dir / "score_manifest.json", {"group": args.group, "seed": args.seed,
                "status": "complete", "steps": done["nodes"], "cases": 44,
                "source_prediction_done_sha256": sha256_file(done_path), "label_value": 1})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
