#!/usr/bin/env python3
"""Evaluate a fixed majority vote of the five approved raw-prompt predictions."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import nibabel as nib
import numpy as np

from cue_sfda.evaluation import binary_metrics_full


PROMPTS = ("liver", "whole liver", "entire liver", "complete liver", "hepatic organ")


def sha256_bytes(data: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(data, dtype=np.uint8).tobytes()).hexdigest()


def finite_or_none(value):
    number = float(value)
    return number if math.isfinite(number) else None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--gt-dir", type=Path, default=Path("/data/hilab/datasets/WCH_MRI145/DWI/liver"))
    args = parser.parse_args()
    root = args.run_root.resolve()
    lab = root / "experiments" / "M1_prompt_majority" / "attempt-001"
    if lab.exists() or lab.is_symlink():
        raise FileExistsError(f"Refusing to overwrite prompt-majority LAB_DIR: {lab}")
    pred_root = lab / "predictions"
    pred_root.mkdir(parents=True)
    source_dirs = [root / "experiments" / f"ZS_{prompt.replace(' ', '_')}" / "attempt-001" / "validation" / "predictions" for prompt in PROMPTS]
    cases = sorted(path.name for path in source_dirs[0].glob("*.nii.gz"))
    if len(cases) != 44:
        raise ValueError(f"Expected 44 raw-prompt predictions, found {len(cases)}")
    for source_dir in source_dirs:
        if source_dir.is_symlink() or sorted(path.name for path in source_dir.glob("*.nii.gz")) != cases:
            raise ValueError(f"Prompt prediction inventory differs or is unsafe: {source_dir}")

    manifest_cases = []
    rows = []
    for case in cases:
        input_paths = [directory / case for directory in source_dirs]
        gt_path = args.gt_dir.resolve() / case
        if gt_path.is_symlink() or not gt_path.is_file():
            raise FileNotFoundError(f"Missing or unsafe Whole Liver GT: {gt_path}")
        gt_nii = nib.load(str(gt_path))
        gt = np.asanyarray(gt_nii.dataobj) == 1
        if set(np.unique(np.asanyarray(gt_nii.dataobj)).astype(int).tolist()) - {0, 1}:
            raise ValueError(f"Expected binary 0/1 Whole Liver GT for {case}")
        votes = []
        input_records = []
        for prompt, path in zip(PROMPTS, input_paths, strict=True):
            if path.is_symlink() or not path.is_file():
                raise FileNotFoundError(f"Missing or unsafe raw-prompt prediction: {path}")
            nii = nib.load(str(path))
            if nii.shape != gt_nii.shape or not np.allclose(nii.affine, gt_nii.affine, rtol=0.0, atol=1e-5):
                raise ValueError(f"Prediction/GT geometry mismatch for {case} ({prompt})")
            votes.append(np.asanyarray(nii.dataobj) > 0)
            input_records.append({"prompt": prompt, "path": str(path)})
        prediction = np.stack(votes, axis=0).sum(axis=0) >= 3
        metrics = binary_metrics_full(prediction, gt, spacing=tuple(float(v) for v in gt_nii.header.get_zooms()[:3]))
        intersection = int(np.logical_and(prediction, gt).sum())
        predicted_voxels, gt_voxels = int(prediction.sum()), int(gt.sum())
        output_path = pred_root / case
        header = gt_nii.header.copy()
        header.set_data_dtype(np.uint8)
        nib.save(nib.Nifti1Image(prediction.astype(np.uint8), gt_nii.affine, header), str(output_path))
        rows.append({
            "case": case, **{key: finite_or_none(value) for key, value in metrics.items()},
            "true_positives": intersection, "false_positives": predicted_voxels - intersection,
            "false_negatives": gt_voxels - intersection, "predicted_voxels": predicted_voxels,
            "ground_truth_voxels": gt_voxels, "predicted_to_gt_volume_ratio": predicted_voxels / max(gt_voxels, 1),
            "empty_prediction": int(predicted_voxels == 0), "prediction_sha256": sha256_bytes(prediction),
        })
        manifest_cases.append({"case": case, "gt_path": str(gt_path), "inputs": input_records,
                               "output_prediction": str(output_path), "output_sha256": rows[-1]["prediction_sha256"]})

    metrics_path = lab / "metrics_per_case.csv"
    with metrics_path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = {"status": "complete", "group": "M1_prompt_majority", "prompt": "majority vote of five approved prompts",
               "split": "WCH_MRI145 DWI Validation44", "cases": len(rows), "vote_threshold": 3,
               "mean_dice": float(np.mean([r["dice"] for r in rows])),
               "median_dice": float(np.median([r["dice"] for r in rows])),
               "mean_miou": float(np.mean([r["miou"] for r in rows])),
               "mean_precision": float(np.mean([r["precision"] for r in rows])),
               "mean_recall": float(np.mean([r["recall"] for r in rows])),
               "mean_hd95": float(np.mean([r["hd95"] for r in rows if r["hd95"] is not None])),
               "mean_asd": float(np.mean([r["asd"] for r in rows if r["asd"] is not None])),
               "hd95_defined_cases": sum(r["hd95"] is not None for r in rows),
               "asd_defined_cases": sum(r["asd"] is not None for r in rows),
               "tp": sum(r["true_positives"] for r in rows), "fp": sum(r["false_positives"] for r in rows),
               "fn": sum(r["false_negatives"] for r in rows), "empty_prediction_cases": sum(r["empty_prediction"] for r in rows),
               "mean_predicted_to_gt_volume_ratio": float(np.mean([r["predicted_to_gt_volume_ratio"] for r in rows])),
               "pooled_predicted_to_gt_volume_ratio": sum(r["predicted_voxels"] for r in rows) / max(sum(r["ground_truth_voxels"] for r in rows), 1),
               "metrics_per_case": str(metrics_path), "predictions_dir": str(pred_root)}
    (lab / "metrics_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    (lab / "input_manifest.json").write_text(json.dumps({"method": "fixed three-of-five majority vote", "prompts": list(PROMPTS), "cases": manifest_cases}, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (lab / "config.json").write_text(json.dumps({"method": "fixed three-of-five majority vote", "input_prediction_groups": [f"ZS_{p.replace(' ', '_')}" for p in PROMPTS], "vote_threshold": 3, "gt_path": str(args.gt_dir.resolve()), "seed": 42, "uses_validation_for_reporting_only": True}, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (lab / "progress.json").write_text(json.dumps({"status": "complete", "case_count": len(rows), "mean_dice": summary["mean_dice"]}, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
