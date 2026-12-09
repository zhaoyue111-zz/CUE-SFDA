#!/usr/bin/env python3
"""Prepare immutable source-derived background and spatial maps (no GT access)."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from cue_sfda.config import load_config
from cue_sfda.data import load_split
from cue_sfda.engine.liver_n1_protected import (
    reliable_background_mask,
    source_foreground_dilation,
    stable_fingerprint,
)
from cue_sfda.engine.otsu_ema_self_training import _case_id


def atomic_npz(path: Path, **arrays) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as handle:
        np.savez_compressed(handle, **arrays)
    temporary.replace(path)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/liver_n1/base.yaml")
    parser.add_argument("--views", type=Path, default=ROOT / "analysis/liver_n1/source_views/probabilities")
    parser.add_argument("--p3a-mask-dir", type=Path, default=ROOT / "outputs/liver_n1/best/fixed_otsu_masks")
    parser.add_argument("--output", type=Path, default=ROOT / "analysis/liver_n1_protected/source_maps_v4")
    parser.add_argument("--radii-mm", type=float, nargs="+", default=[10.0, 20.0, 30.0])
    args = parser.parse_args()
    config = load_config(args.config)
    train, _ = load_split(config["data"]["image_dir"], config["data"]["split_json"])
    if len(train) != 101:
        raise ValueError(f"Expected Train101, got {len(train)}")
    source_root = args.views.expanduser().resolve()
    output_root = args.output.expanduser().resolve()
    p3a_mask_root = args.p3a_mask_dir.expanduser().resolve()
    manifest_path = next((path for path in (source_root / "manifest.json", source_root.parent / "experiment_manifest.json") if path.is_file()), None)
    if manifest_path is None:
        raise FileNotFoundError(f"Source P0 view manifest missing below {source_root.parent}")
    source_manifest = json.loads(manifest_path.read_text())
    background_root = output_root / "reliable_background"
    spatial_roots = {radius: output_root / f"source_dilation_{radius:g}mm" for radius in args.radii_mm}
    rows = []
    for case in sorted(train, key=lambda item: item.name):
        cid = _case_id(case.name)
        source_path = source_root / f"{cid}.npz"
        if not source_path.is_file():
            raise FileNotFoundError(source_path)
        with np.load(source_path, allow_pickle=False) as payload:
            original = payload["original"].astype(np.float32, copy=False).squeeze()
            image_views = payload["image_views"].astype(np.float32, copy=False)
            prompt_views = payload["prompt_views"].astype(np.float32, copy=False)
            metadata = json.loads(str(payload["metadata"].item()))
        p3a_mask_path = p3a_mask_root / f"{cid}.npz"
        with np.load(p3a_mask_path, allow_pickle=False) as payload:
            p3a_metadata = json.loads(str(payload["metadata"].item()))
            p3a_mask = np.asarray(payload["mask"], dtype=bool)
        roi_bounds = metadata["roi_slicer"]
        roi_slicer = tuple(slice(int(a), int(b)) for a, b in roi_bounds)
        padded_shape = tuple(int(value) for value in metadata["padded_shape"])
        roi_shape = tuple(int(value) for value in metadata["roi_shape"])
        if original.shape != roi_shape or image_views.shape[1:] != roi_shape or prompt_views.shape[1:] != roi_shape:
            raise ValueError(f"Source view ROI mismatch for {case.name}")
        if p3a_metadata.get("roi_slicer") != roi_bounds or p3a_metadata.get("padded_shape") != metadata.get("padded_shape"):
            raise ValueError(f"P3a reliability mask geometry differs from source P0 cache: {case.name}")
        if p3a_mask.shape != (1, *padded_shape):
            raise ValueError(f"P3a reliability mask padded shape mismatch: {case.name}")
        p3a_roi = p3a_mask[0][tuple(slice(int(a), int(b)) for a, b in roi_bounds)]
        reliable_bg = reliable_background_mask(original, image_views, prompt_views)
        if reliable_bg.shape != roi_shape:
            raise AssertionError(f"Reliable background ROI mismatch: {case.name}")
        padded_bg = np.zeros(padded_shape, dtype=np.bool_)
        padded_bg[roi_slicer] = reliable_bg
        contract = {
            "case_id": case.name,
            "source_views_manifest_contract": source_manifest.get("contract", {}),
            "roi_slicer": roi_bounds,
            "roi_shape": list(roi_shape),
            "padded_shape": list(padded_shape),
            "reliable_background_thresholds": {
                "source_probability_max": 0.05,
                "maximum_multiview_foreground_probability": 0.1,
                "prompt_normalized_entropy_max": 0.1,
            "p3a_reliable_region_used_to_scope_existing_negative_bce_weights": True,
            "p3a_mask_metadata_sha256": hashlib.sha256(json.dumps(p3a_metadata, sort_keys=True).encode()).hexdigest(),
            "p0_probability_sha256": sha256_file(source_path),
            "p3a_mask_sha256": sha256_file(p3a_mask_path),
            "source_manifest_sha256": sha256_file(manifest_path),
            },
            "gt_used": False,
        }
        contract["fingerprint"] = stable_fingerprint(contract)
        bg_path = background_root / f"{cid}.npz"
        bg_meta = {**contract, "mask_voxels": int(reliable_bg.sum())}
        if bg_path.is_file():
            with np.load(bg_path, allow_pickle=False) as payload:
                existing_meta = json.loads(str(payload["metadata"].item()))
                if existing_meta != bg_meta:
                    raise ValueError(f"Existing reliable-background cache contract mismatch: {bg_path}")
        else:
            atomic_npz(bg_path, reliable_background=padded_bg, metadata=np.asarray(json.dumps(bg_meta, sort_keys=True)))
        spacing = tuple(float(value) for value in metadata["spacing"])
        counts = {}
        for radius, root in spatial_roots.items():
            roi_mask = source_foreground_dilation(original, spacing, radius)
            if roi_mask.shape != roi_shape:
                raise AssertionError(f"Spatial source ROI mismatch: {case.name}")
            padded_mask = np.zeros(padded_shape, dtype=np.bool_)
            padded_mask[roi_slicer] = roi_mask
            path = root / f"{cid}.npz"
            spatial_meta = {
                **contract,
                "radius_mm": float(radius),
                "spacing": list(spacing),
                "source_foreground_voxels": int((original >= 0.5).sum()),
                "allowed_dilated_voxels": int(roi_mask.sum()),
            }
            if path.is_file():
                with np.load(path, allow_pickle=False) as payload:
                    if json.loads(str(payload["metadata"].item())) != spatial_meta:
                        raise ValueError(f"Existing spatial cache contract mismatch: {path}")
            else:
                atomic_npz(path, source_dilated_foreground=padded_mask, metadata=np.asarray(json.dumps(spatial_meta, sort_keys=True)))
            counts[f"dilation_{radius:g}mm_voxels"] = int(roi_mask.sum())
        bg_inside_r0 = int((reliable_bg & p3a_roi).sum())
        rows.append({"case_id": case.name, "reliable_background_voxels": int(reliable_bg.sum()),
                     "reliable_background_inside_p3a_r0_voxels": bg_inside_r0,
                     "reliable_background_r0_overlap_fraction": bg_inside_r0 / max(int(reliable_bg.sum()), 1),
                     **counts})
        print(f"prepared {case.name} background={int(reliable_bg.sum())}", flush=True)
    output_root.mkdir(parents=True, exist_ok=True)
    final_manifest = {
        "status": "complete", "case_count": len(rows), "cases": [row["case_id"] for row in rows],
        "source_views_contract": source_manifest.get("contract", {}),
        "source_manifest_sha256": sha256_file(manifest_path),
        "source_manifest_path": str(manifest_path),
        "p3a_mask_dir": str(p3a_mask_root),
        "radii_mm": [float(v) for v in args.radii_mm], "gt_used": False,
    }
    manifest_out = output_root / "manifest.json"
    if manifest_out.is_file():
        old_manifest = json.loads(manifest_out.read_text())
        for key in ("source_views_contract", "source_manifest_sha256", "p3a_mask_dir", "radii_mm", "cases"):
            if old_manifest.get(key) != final_manifest.get(key):
                raise ValueError(f"Existing protected map manifest mismatch in {key}: {manifest_out}")
    manifest_out.write_text(json.dumps(final_manifest, indent=2, sort_keys=True) + "\n")
    import csv
    with (output_root / "map_counts.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
