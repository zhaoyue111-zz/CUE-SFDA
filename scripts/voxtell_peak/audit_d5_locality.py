#!/usr/bin/env python3
"""GT-only audit of whether D5P false-positive changes occur inside B."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from cue_sfda.data import TargetVolumeStore, load_split
from common import LAB, load_config
from score_nodes import load_gt


def main() -> int:
    config = load_config()
    _, validation = load_split(config["data"]["image_dir"], config["data"]["split_json"])
    cases = sorted(validation, key=lambda case: case.name)
    store = TargetVolumeStore(tuple(config["data"]["patch_size"]), cache_size=1)
    rows = []
    for case in cases:
        volume, _, geometry = store.sliding_window_with_geometry(
            case, float(config["evaluation"]["tile_step_size"]))
        del volume
        gt = load_gt(case, store, geometry, Path(config["evaluation"]["gt_path"]),
                     int(config["evaluation"]["label_value"]))
        case_id = case.name
        for seed in (42, 43):
            path = LAB / "C0" / f"seed{seed:02d}" / "pair_420_480" / f"{case_id.removesuffix('.nii.gz')}.npz"
            with np.load(path, allow_pickle=False) as archive:
                metadata = json.loads(str(archive["metadata"].item()))
                background = archive["B_W"].astype(bool)
                late = archive["LL"] >= 0
                d5p = archive["D5P_W"] >= 0
            if metadata["w_route"] != "low":
                continue
            changed = d5p != late
            added_fp = changed & ~late & d5p & ~gt
            cleared_fp = changed & late & ~d5p & ~gt
            rows.append({
                "seed": seed,
                "case_id": case_id,
                "B_voxels": int(background.sum()),
                "D5P_changed_voxels": int(changed.sum()),
                "D5P_added_fp": int(added_fp.sum()),
                "added_fp_in_B": int((added_fp & background).sum()),
                "added_fp_outside_B": int((added_fp & ~background).sum()),
                "cleared_fp_in_B": int((cleared_fp & background).sum()),
                "cleared_fp_outside_B": int((cleared_fp & ~background).sum()),
            })
    output = LAB / "metrics" / "d5_background_locality_per_case.csv"
    pd.DataFrame(rows).to_csv(output, index=False)
    totals = pd.DataFrame(rows).groupby("seed").sum(numeric_only=True)
    print(totals.to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
