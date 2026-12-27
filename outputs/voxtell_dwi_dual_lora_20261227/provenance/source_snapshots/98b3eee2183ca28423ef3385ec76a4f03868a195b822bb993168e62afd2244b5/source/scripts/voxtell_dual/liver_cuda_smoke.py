#!/usr/bin/env python3
"""One-case raw-prompt Liver_J/Liver_GQ CUDA dispatch smoke.

Creates a disposable 14-view, label-free Liver supervision fixture for the
first Train case. It never reads Liver GT and never touches formal assets.
"""
from __future__ import annotations

import argparse
import json
import sys
import traceback
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts/voxtell_dual"))
import assets
from cue_sfda.data import load_split
from cuda_smoke import run_group


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "configs/voxtell_dual/base.yaml")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--output", type=Path,
                        default=ROOT / "outputs/voxtell_mlmp_20261221/smoke_final_liver")
    args = parser.parse_args()
    torch.cuda.set_device(args.gpu)
    base = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    train, _ = load_split(base["data"]["image_dir"], base["data"]["split_json"])
    case = sorted(train, key=lambda item: item.name)[0]
    output = args.output.resolve()
    base["experiment"]["run_root"] = str(output)
    views_dir = output / "assets/liver/raw_views"
    base["assets"]["raw_train_views"] = str(views_dir)

    # Restrict raw inference to this predetermined Train case for the smoke.
    assets.load_split = lambda *_args, **_kwargs: ([case], [])
    try:
        result = assets.run_views(base, "liver", "raw", "train", views_dir,
                                  args.gpu, shard=0, world=1)
        view_path = views_dir / "probabilities" / f"{case.name.removesuffix('.nii.gz')}.npz"
        cache_path = output / "assets/liver/raw/supervision" / view_path.name
        if cache_path.is_file():
            with np.load(cache_path, allow_pickle=False) as archive:
                cached_meta = json.loads(str(archive["metadata"].item()))
            if cached_meta.get("smoke_only"):
                row = {"case_id": case.name, "supervision_cache_reused": True,
                       "reliable_fg_voxels": int(cached_meta.get("reliable_fg_voxels", 0)),
                       "reliable_bg_voxels": int(cached_meta.get("reliable_bg_voxels", 0)),
                       "fn_candidates": int(cached_meta.get("fn_candidates", 0)),
                       "fp_candidates": int(cached_meta.get("fp_candidates", 0))}
            else:
                raise ValueError(f"Refusing incompatible pre-existing smoke cache: {cache_path}")
        else:
            row = assets._build_one_training_case(
                case, view_path, cache_path, base, result["model_identity"], "train", "liver", "raw"
            )
        with np.load(cache_path, allow_pickle=False) as archive:
            fields = {key: archive[key].copy() for key in archive.files if key != "metadata"}
            metadata = json.loads(str(archive["metadata"].item()))
        # The single-case route/q are smoke-only values used solely to exercise
        # GQ; the formal route is rebuilt over all Train101 cases.
        metadata.update({"assigned_branch": "low", "quality_q": 0.5, "smoke_only": True,
                         "reliable_fg_voxels": int(fields["reliable_fg"].sum()),
                         "reliable_bg_voxels": int(fields["reliable_bg"].sum()),
                         "fn_candidates": int(fields["fn"].sum()), "fp_candidates": int(fields["fp"].sum())})
        assets.atomic_npz(cache_path, **fields, metadata=np.asarray(json.dumps(metadata, sort_keys=True)))

        route = {item.name: "low" for item in train}
        quality = {item.name: 0.5 for item in train}
        results = []
        for group in ("Liver_J", "Liver_GQ"):
            result = run_group(base, group, args.gpu, output / "dispatch", train, route,
                               quality, parity=False, smoke_case=case)
            results.append(result)
        summary_path = output / "liver_summary.json"
        summary_path.write_text(json.dumps({"case_id": case.name, "asset_row": row,
                                            "groups": results}, indent=2, sort_keys=True) + "\n",
                                encoding="utf-8")
        print(json.dumps({"status": "passed", "case_id": case.name,
                          "groups": [result["group"] for result in results]}, sort_keys=True), flush=True)
    except BaseException:
        (output / "liver_smoke_traceback.txt").write_text(traceback.format_exc(), encoding="utf-8")
        raise


if __name__ == "__main__":
    raise SystemExit(main())
