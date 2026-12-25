#!/usr/bin/env python3
"""Build E@420's label-free image/text views and Train101-frozen quality route."""
from __future__ import annotations

import argparse
import csv
import fcntl
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

from cue_sfda.data import TargetVolumeStore, load_split
from cue_sfda.method.augmentations import StrongViewGenerator
from cue_sfda.modeling import load_prompt_embedding
from cue_sfda.modeling.lora import load_lora_state_dict
from common import LAB, ROOT, atomic_json, atomic_npz, build_runtime, checkpoint_path
from common import load_checkpoint_lora, load_config, sha256_file

sys.path.insert(0, str(ROOT / "scripts/voxtell_dual"))
import assets as asset_builder


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--group", choices=("C0",), default="C0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--step", type=int, default=420)
    parser.add_argument("--gpu", type=int, required=True)
    args = parser.parse_args()
    config = load_config()
    # Bind augmentation replay to the registered trajectory, including seed 43.
    config["experiment"]["seed"] = int(args.seed)
    train, validation = load_split(config["data"]["image_dir"], config["data"]["split_json"])
    cases = sorted([*train, *validation], key=lambda case: case.name)
    if len(train) != 101 or len(validation) != 44 or len(cases) != 145:
        raise ValueError("E-self views require the disjoint 101/44 split")
    job_name = f"{args.group}_seed{args.seed:02d}_i{args.step:03d}"
    root = LAB / "self_route" / job_name
    view_dir = root / "views"
    probability_dir = view_dir / "probabilities"
    assets_dir = root / "assets"
    root.mkdir(parents=True, exist_ok=True)
    lock_path = root / ".views.lock"
    with lock_path.open("a+") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        checkpoint = checkpoint_path(args.group, args.seed, args.step)
        state, payload = load_checkpoint_lora(checkpoint)
        weight_hash = sha256_file(checkpoint)
        runtime, prompt_cache = build_runtime(config, f"self_route_gpu{args.gpu}")
        load_lora_state_dict(runtime.model, state)
        prompt_texts = config["prompts"]["hcc"]
        embeddings = [runtime.embedding]
        for prompt in prompt_texts[1:]:
            embeddings.append(load_prompt_embedding(config, prompt, prompt_cache, runtime.device))
        store = TargetVolumeStore(tuple(config["data"]["patch_size"]), cache_size=1)
        views = StrongViewGenerator(config["method"], int(config["experiment"]["seed"]) + 101)
        source = f"E_{args.group}_seed{args.seed}_i{args.step}"
        manifest = {"schema": "voxtell-peak-self-view-job-v1", "group": args.group,
                    "seed": args.seed, "step": args.step, "checkpoint": str(checkpoint),
                    "checkpoint_sha256": weight_hash, "cases": [c.name for c in cases],
                    "experiment_seed": int(config["experiment"]["seed"]),
                    "split_sha256": sha256_file(config["data"]["split_json"]),
                    "prompts": prompt_texts, "image_view_count": 10, "prompt_view_count": 4,
                    "patch_size": config["data"]["patch_size"], "tile_step_size": config["data"]["tile_step_size"],
                    "label_free": True}
        contract_path = root / "view_contract.json"
        if contract_path.is_file() and json.loads(contract_path.read_text()) != manifest:
            raise ValueError("E-self view contract differs; refusing to mix predictions")
        if not contract_path.is_file(): atomic_json(contract_path, manifest)
        progress = {"status": "running", "completed_cases": 0, "case_count": len(cases),
                    "group": args.group, "seed": args.seed, "step": args.step,
                    "checkpoint_sha256": weight_hash, "gpu": args.gpu}
        atomic_json(root / "progress.json", progress)
        start = time.monotonic()
        for index, case in enumerate(cases, start=1):
            cid = case.name.removesuffix(".nii.gz")
            target = probability_dir / f"{cid}.npz"
            if target.is_file():
                with np.load(target, allow_pickle=False) as archive:
                    old = json.loads(str(archive["metadata"].item()))
                if old.get("model_identity") != weight_hash or old.get("case_id") != case.name or old.get("source") != source:
                    raise ValueError(f"Incompatible existing E-self probability: {target}")
                continue
            original, image_views, prompt_views, geometry, window_count = asset_builder.infer_case(
                runtime, store, case, embeddings, config, "hcc", source, views
            )
            metadata = {
                "case_id": case.name, "task": "hcc", "source": source,
                "prompts": list(prompt_texts), "image_view_count": 10, "prompt_view_count": 4,
                "roi_shape": list(geometry["roi_shape"]), "padded_shape": list(geometry["padded_shape"]),
                "roi_slicer": [[int(axis.start), int(axis.stop)] for axis in geometry["roi_slicer"]],
                "spacing": list(geometry["spacing"]), "patch_size": list(config["data"]["patch_size"]),
                "tile_step_size": float(config["data"]["tile_step_size"]), "window_count": int(window_count),
                "model_identity": weight_hash, "checkpoint": str(checkpoint.resolve()),
                "lora_enabled": True, "label_free": True,
            }
            atomic_npz(target, original=original, image_views=image_views, prompt_views=prompt_views,
                       metadata=np.asarray(json.dumps(metadata, sort_keys=True)))
            progress.update({"completed_cases": index, "case_id": case.name, "window_count": window_count,
                             "elapsed_seconds": time.monotonic() - start})
            atomic_json(root / "progress.json", progress)
            print(json.dumps({"event": "self_view_case_complete", "case": case.name, "case_index": index,
                              "case_count": len(cases), "windows": window_count,
                              "elapsed_seconds": round(time.monotonic() - start, 2)}, sort_keys=True), flush=True)
        view_manifest = {"schema": "voxtell-mlmp-views-v1", "status": "complete", "task": "hcc",
                         "source": source, "subset": "all", "case_count": len(cases),
                         "model_identity": weight_hash, "prompts": list(prompt_texts),
                         "probability_files": {p.stem: sha256_file(p) for p in sorted(probability_dir.glob("*.npz"))},
                         "checkpoint_sha256": weight_hash, "label_free": True}
        atomic_json(view_dir / "experiment_manifest.json", view_manifest)
        atomic_json(root / "progress.json", {**progress, "status": "views_complete", "elapsed_seconds": time.monotonic() - start})

        # Build the matching class-aware Local Dice masks and the Train101
        # nonempty rank-59 route with the existing, audited asset builder.
        asset_target = assets_dir
        if (asset_target / "manifest.json").is_file():
            old_manifest = json.loads((asset_target / "manifest.json").read_text())
            if old_manifest.get("source_model_identity") != weight_hash or old_manifest.get("gt_used") is not False:
                raise ValueError("Existing E-self asset manifest has another model identity")
        else:
            # The existing builder commits per-case supervision before the
            # route manifest. If interrupted, preserve it and retry in a fresh
            # recorded directory instead of overwriting ambiguous caches.
            if (asset_target / "supervision").exists() and any((asset_target / "supervision").glob("*.npz")):
                suffix = 1
                while (root / f"assets_retry{suffix}").exists(): suffix += 1
                asset_target = root / f"assets_retry{suffix}"
            result = asset_builder.build_training_assets(config, "hcc", source, view_dir, asset_target, "all")
            print(json.dumps({"event": "self_route_assets_complete", "manifest": result,
                              "assets_dir": str(asset_target)}, sort_keys=True), flush=True)
        route_csv = asset_target / "case_route.csv"
        route = list(csv.DictReader(route_csv.open(newline="", encoding="utf-8")))
        if len(route) != 145 or sum(row["split"] == "validation" for row in route) != 44:
            raise ValueError("E-self route asset count is not 101/44")
        high = [row for row in route if row["split"] == "validation" and row["assigned_branch"] == "high"]
        low = [row for row in route if row["split"] == "validation" and row["assigned_branch"] == "low"]
        final = {"status": "complete", "group": args.group, "seed": args.seed, "step": args.step,
                 "checkpoint_sha256": weight_hash, "case_count": 145,
                 "train_count": 101, "validation_count": 44, "validation_high": len(high),
                 "validation_low": len(low), "route_csv_sha256": sha256_file(route_csv),
                 "views_manifest_sha256": sha256_file(view_dir / "experiment_manifest.json"),
                 "assets_manifest_sha256": sha256_file(asset_target / "manifest.json"),
                 "assets_dir": str(asset_target), "label_free": True}
        atomic_json(root / "done.json", final)
        atomic_json(root / "progress.json", {**final, "elapsed_seconds": time.monotonic() - start})
        print(json.dumps(final, indent=2, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
