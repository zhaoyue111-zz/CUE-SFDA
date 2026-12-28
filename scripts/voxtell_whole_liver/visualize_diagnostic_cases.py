#!/usr/bin/env python3
"""Render native-space Validation44 overlays for diagnostic cases only."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np


def rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--best-lab-dir", type=Path, required=True)
    parser.add_argument("--gt-dir", type=Path, default=Path("/data/hilab/datasets/WCH_MRI145/DWI/liver"))
    parser.add_argument("--image-dir", type=Path, default=Path("/data/hilab/datasets/WCH_MRI145/DWI/images"))
    args = parser.parse_args()
    lab = args.best_lab_dir.resolve()
    report_dir = args.run_root.resolve() / "report"
    output = report_dir / "diagnostic_case_overlays.png"
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Refusing to overwrite diagnostic figure: {output}")
    candidates = rows(lab / "independent_best" / "metrics_per_case_enriched.csv")
    selected = []
    for key, row in (
        ("lowest Dice", min(candidates, key=lambda r: float(r["dice"]))),
        ("largest predicted/GT volume", max(candidates, key=lambda r: float(r["predicted_to_gt_volume_ratio"]))),
        ("smallest predicted/GT volume", min(candidates, key=lambda r: float(r["predicted_to_gt_volume_ratio"]))),
    ):
        if all(existing[1]["case"] != row["case"] for existing in selected):
            selected.append((key, row))
    if len(selected) < 2:
        raise ValueError("Diagnostic selection unexpectedly contains fewer than two unique cases")

    fig, axes = plt.subplots(len(selected), 3, figsize=(12, 4.1 * len(selected)), squeeze=False)
    for row_index, (reason, metric) in enumerate(selected):
        case = metric["case"]
        image_path = args.image_dir / case
        gt_path = args.gt_dir / case
        prediction_path = lab / "independent_best" / "predictions" / case
        for path in (image_path, gt_path, prediction_path):
            if path.is_symlink() or not path.is_file():
                raise FileNotFoundError(f"Missing or unsafe diagnostic NIfTI: {path}")
        image_nii, gt_nii, pred_nii = (nib.load(str(path)) for path in (image_path, gt_path, prediction_path))
        if gt_nii.shape != pred_nii.shape or not np.allclose(gt_nii.affine, pred_nii.affine, rtol=0.0, atol=1e-5):
            raise ValueError(f"GT and prediction geometry mismatch for diagnostic display: {case}")
        image = np.asarray(image_nii.dataobj, dtype=np.float32).squeeze()
        gt = np.asarray(gt_nii.dataobj).squeeze() > 0
        pred = np.asarray(pred_nii.dataobj).squeeze() > 0
        if image.shape != gt.shape or gt.shape != pred.shape or gt.ndim != 3:
            raise ValueError(f"Expected aligned 3D arrays for diagnostic display: {case}")
        low, high = np.percentile(image, [1, 99])
        image = np.clip((image - low) / max(float(high - low), 1e-6), 0.0, 1.0)
        slice_indices = (
            int(np.argmax(gt.sum(axis=(0, 1)))),
            int(np.argmax(gt.sum(axis=(0, 2)))),
            int(np.argmax(gt.sum(axis=(1, 2)))),
        )
        image_slices = (image[:, :, slice_indices[0]], image[:, slice_indices[1], :], image[slice_indices[2], :, :])
        gt_slices = (gt[:, :, slice_indices[0]], gt[:, slice_indices[1], :], gt[slice_indices[2], :, :])
        pred_slices = (pred[:, :, slice_indices[0]], pred[:, slice_indices[1], :], pred[slice_indices[2], :, :])
        for col, (view, image_slice, gt_slice, pred_slice) in enumerate(zip(
            ("Axial", "Coronal", "Sagittal"), image_slices, gt_slices, pred_slices, strict=True
        )):
            ax = axes[row_index, col]
            ax.imshow(np.rot90(image_slice), cmap="gray", vmin=0, vmax=1)
            if gt_slice.any():
                ax.contour(np.rot90(gt_slice), levels=[0.5], colors=["#00e676"], linewidths=1.1)
            if pred_slice.any():
                ax.contour(np.rot90(pred_slice), levels=[0.5], colors=["#ff1744"], linewidths=1.0)
            ax.set_axis_off()
            ax.set_title(f"{view} | native index {slice_indices[col]}")
        axes[row_index, 0].text(
            -0.03, 0.5,
            f"{case}\n{reason}\nDice={float(metric['dice']):.3f}, P={float(metric['precision']):.3f}, R={float(metric['recall']):.3f}\nPred/GT={float(metric['predicted_to_gt_volume_ratio']):.3f}",
            transform=axes[row_index, 0].transAxes, ha="right", va="center", fontsize=8,
        )
    fig.suptitle("Validation44 diagnostic overlays: green=GT boundary, red=prediction boundary", fontsize=13)
    fig.tight_layout(rect=(0.08, 0.0, 1.0, 0.96))
    fig.savefig(output, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
