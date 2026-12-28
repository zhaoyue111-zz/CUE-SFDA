#!/usr/bin/env python3
"""Plot validation, optimization, and volume diagnostics for completed groups."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    args = parser.parse_args()
    root = args.run_root.resolve()
    report_dir = root / "report"
    output = report_dir / "training_curves.png"
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Refusing to overwrite curve figure: {output}")
    groups = []
    for group in ("L1", "L2", "L3", "L3T", "L4", "L5", "L6"):
        attempts = sorted((root / "experiments" / group).glob("attempt-*/metrics_summary.json"))
        if not attempts:
            continue
        summary_path = attempts[-1]
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        lab = summary_path.parent
        groups.append((group, summary, csv_rows(lab / "train_metrics.csv")))
    if not groups:
        raise ValueError("No completed training groups were found")

    colors = dict(zip((g[0] for g in groups), plt.cm.tab10.colors, strict=False))
    fig, axes = plt.subplots(3, 2, figsize=(13, 14))
    panels = [
        (axes[0, 0], "Validation44 mean foreground Dice", "Dice", 0.76),
        (axes[0, 1], "Validation44 predicted / GT volume", "Volume ratio", None),
    ]
    for group, summary, train_rows in groups:
        validations = summary["validation_curve"]
        xs = [int(row["step"]) for row in validations]
        for axis, title, key, reference in panels:
            ys = [float(row["mean_dice"] if key == "Dice" else row["mean_predicted_to_gt_volume_ratio"]) for row in validations]
            axis.plot(xs, ys, marker="o", markersize=3, label=group, color=colors[group])
            axis.set_title(title)
            axis.set_xlabel("Training step")
            axis.set_ylabel(key)
            axis.grid(alpha=0.25)
        steps = [int(row["step"]) for row in train_rows]
        if train_rows:
            axes[1, 0].plot(steps, [float(row["loss"]) for row in train_rows], linewidth=1, label=group, color=colors[group], alpha=0.8)
            axes[1, 1].plot(steps, [max(float(row["gradient_norm"]), 1e-8) for row in train_rows], linewidth=1, label=group, color=colors[group], alpha=0.8)
            axes[2, 0].plot(steps, [float(row["learning_rate"]) for row in train_rows], linewidth=1.5, label=group, color=colors[group])
            axes[2, 1].plot(steps, [max(float(row["train_volume_ratio"]), 1e-3) for row in train_rows], linewidth=1, label=group, color=colors[group], alpha=0.8)
    axes[1, 0].set_title("Training loss")
    axes[1, 1].set_title("Gradient norm before clipping")
    axes[1, 1].set_yscale("log")
    axes[2, 0].set_title("Learning rate")
    axes[2, 0].set_yscale("log")
    axes[2, 1].set_title("Training patch foreground volume ratio")
    axes[2, 1].set_yscale("log")
    axes[0, 0].axhline(0.76, color="black", linestyle="--", linewidth=1, label="0.76 target")
    for axis in (axes[1, 0], axes[1, 1], axes[2, 0], axes[2, 1]):
        axis.set_xlabel("Training step")
        axis.grid(alpha=0.25)
    for axis in axes.ravel():
        axis.legend(fontsize=8)
    fig.suptitle("Whole Liver DWI adaptation diagnostics (Validation44 is development-only)", fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(output, dpi=170, bbox_inches="tight")
    plt.close(fig)
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
