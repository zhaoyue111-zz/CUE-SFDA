#!/usr/bin/env python3
"""Score trained feature groups at the presealed DWI_P_Split equal-volume K."""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
import yaml
from nnunetv2.imageio.nibabel_reader_writer import NibabelIOWithReorient
from nnunetv2.preprocessing.cropping.cropping import crop_to_nonzero
from nnunetv2.preprocessing.normalization.default_normalization_schemes import ZScoreNormalization

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts/voxtell_dual"))

from cue_sfda.dataset_io import load_split  # noqa: E402
from cue_sfda.engine.dwi_feature_training import DWIFeatureCache, sha256  # noqa: E402
from cue_sfda.evaluation import predict_volume  # noqa: E402
from dwi_feature_diagnostics import _metric, _read_routes, _topk  # noqa: E402
from dwi_topk_analysis import component_false_positive_metrics, load_float_predictor, route_for_topk  # noqa: E402


def _per_case_k(diagnostics: dict) -> dict[str, int]:
    rows = diagnostics.get("cases", [])
    values = {str(row["case_id"]): int(row["split_best_volume_k"]) for row in rows}
    if len(rows) != 44 or len(values) != 44:
        raise ValueError("Pretraining diagnostics must seal one Split-best K for every Validation44 case")
    return values


def score(config_path: Path, diagnostics_path: Path, feature_cache_dir: Path,
          lab_dirs: dict[str, Path], output_path: Path, gpu: int) -> dict:
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    diagnostics = json.loads(diagnostics_path.read_text(encoding="utf-8"))
    if (diagnostics.get("status") != "complete" or
            diagnostics.get("thresholds_frozen_before_gt_read") is not True):
        raise ValueError("Trained Top-K needs completed pretraining diagnostics with frozen thresholds")
    pair_manifest = Path(config["paired_training"]["cache_dir"]).expanduser().resolve() / "manifest.json"
    feature_manifest = json.loads((feature_cache_dir / "manifest.json").read_text(encoding="utf-8"))
    feature_cache = DWIFeatureCache(
        feature_cache_dir, pair_manifest_sha256=sha256(pair_manifest),
        source_model_identity=feature_manifest["source_model_identity"],
        split_sha256=sha256(Path(config["data"]["split_json"])),
        prompts=list(config["prompts"]["hcc"]),
    )
    if feature_cache.asset_hash != diagnostics.get("feature_manifest_sha256"):
        raise ValueError("Top-K cache differs from the sealed Validation44 feature diagnostics")
    diagnostic_cases = {row["case_id"]: row for row in diagnostics["cases"]}
    _train, validation = load_split(config["data"]["image_dir"], config["data"]["split_json"])
    if len(validation) != 44:
        raise ValueError("Trained Top-K requires exactly Validation44")
    k_by_case = _per_case_k(diagnostics)
    route_path = Path(config["assets"]["raw_supervision_dir"]).expanduser().resolve() / "case_route.csv"
    route, _empty = _read_routes(route_path)
    reader = NibabelIOWithReorient()
    normalizer = ZScoreNormalization(intensityproperties={})
    group_results = {}
    for group, lab_dir in lab_dirs.items():
        marker = lab_dir / "independent_validation" / "best_reload.json"
        if marker.is_symlink() or not marker.is_file():
            raise FileNotFoundError(f"Independent best re-evaluation is required before Top-K: {marker}")
        marker_payload = json.loads(marker.read_text(encoding="utf-8"))
        if marker_payload.get("status") != "complete" or marker_payload.get("group") != group:
            raise ValueError(f"Independent best marker does not match {group}: {marker}")
        resolved, runtime, _payload, best_path, checkpoint_group = load_float_predictor(
            config, lab_dir, group, gpu,
        )
        if checkpoint_group != group:
            raise ValueError(f"Top-K checkpoint group mismatch for {group}")
        rows = []
        try:
            for index, case in enumerate(sorted(validation, key=lambda item: item.name), start=1):
                feature_arrays = feature_cache.arrays(case.name)
                image, properties = reader.read_images([str(case.image_path)])
                _, _, bbox = crop_to_nonzero(image, None)
                crop = tuple(slice(int(axis[0]), int(axis[1])) for axis in bbox)
                target_full, _ = reader.read_seg(
                    str(Path(config["data"]["tumor_gt_dir"]).expanduser().resolve() / case.name)
                )
                target = np.squeeze(target_full)[crop] == int(config["evaluation"]["label_value"])
                valid = feature_arrays["valid"].astype(bool, copy=False)
                if target.shape != valid.shape:
                    raise ValueError(f"Feature/GT crop geometry mismatch: {case.name}")
                route_for_topk(runtime, resolved, group, checkpoint_group, case.name, route)
                probability = predict_volume(
                    runtime, image, normalizer, resolved, case=case,
                    spacing_mm=tuple(float(value) for value in properties.get("spacing", ())),
                )[crop].astype(np.float32, copy=False)
                k = k_by_case[case.name]
                selected = _topk(probability, valid, k)
                threshold_prediction = probability >= float(config["evaluation"]["threshold"])
                rows.append({
                    "case_id": case.name, "quality_group": route[case.name],
                    "initial_raw_empty": bool(diagnostic_cases[case.name]["initial_raw_empty"]),
                    "split_best_volume_k": int(k),
                    "threshold_prediction_voxels": int(threshold_prediction.sum()),
                    "topk": _metric(selected, target, valid),
                    "connected_component_false_positives": component_false_positive_metrics(
                        threshold_prediction, target, valid,
                    ),
                })
                if index % 10 == 0:
                    print(json.dumps({"phase": "dwi_feature_trained_topk", "group": group,
                                      "case_index": index, "case_count": 44}, sort_keys=True), flush=True)
                del image, target_full, probability
        finally:
            del runtime, resolved, _payload
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        by_id = {row["case_id"]: row for row in rows}
        if len(by_id) != 44:
            raise ValueError(f"Trained Top-K did not score 44 unique cases for {group}")
        group_results[group] = {
            "lab_dir": str(lab_dir), "best_checkpoint": str(best_path),
            "best_checkpoint_sha256": sha256(best_path),
            "independent_best_sha256": sha256(marker), "case_count": 44,
            "mean_topk_dice": float(np.mean([row["topk"]["dice"] for row in rows])),
            "mean_topk_precision": float(np.mean([row["topk"]["precision"] for row in rows])),
            "mean_topk_recall": float(np.mean([row["topk"]["recall"] for row in rows])),
            "tp": int(sum(row["topk"]["tp"] for row in rows)),
            "fp": int(sum(row["topk"]["fp"] for row in rows)),
            "fn": int(sum(row["topk"]["fn"] for row in rows)),
            "cases": rows,
        }
    result = {"schema": "cue-sfda-dwi-feature-trained-topk-v1", "status": "complete",
              "k_source": str(diagnostics_path),
              "feature_manifest_sha256": feature_cache.asset_hash,
              "groups": group_results}
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_name(output_path.name + ".writing")
    temporary.write_text(json.dumps(result, sort_keys=True, indent=2, allow_nan=False) + "\n",
                         encoding="utf-8")
    temporary.replace(output_path)
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "configs/voxtell_dual/dwi_feature.yaml")
    parser.add_argument("--diagnostics", type=Path)
    parser.add_argument("--feature-cache", type=Path)
    parser.add_argument("--lab-feature", type=Path)
    parser.add_argument("--lab-conflict", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--gpu", type=int, default=0)
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    run_root = Path(os.environ.get("RUN_ROOT", ROOT / config["experiment"]["run_root"])).expanduser()
    if not run_root.is_absolute():
        run_root = ROOT / run_root
    diagnostics = args.diagnostics or run_root / "report/dwi_feature_diagnostics.json"
    feature_cache = args.feature_cache or ROOT / config["dwi_feature"]["cache_dir"]
    labs = {
        "DWI_Split_Feature": args.lab_feature or run_root / "experiments/DWI_Split_Feature/attempt-001",
        "DWI_Split_Feature_Conflict": args.lab_conflict or run_root / "experiments/DWI_Split_Feature_Conflict/attempt-001",
    }
    output = args.output or run_root / "report/dwi_feature_trained_topk.json"
    result = score(args.config.resolve(), diagnostics.resolve(), feature_cache.resolve(),
                   {key: path.resolve() for key, path in labs.items()}, output.resolve(), args.gpu)
    print(json.dumps({"status": result["status"],
                      "groups": {key: value["mean_topk_dice"] for key, value in result["groups"].items()},
                      "output": str(output)}, sort_keys=True, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
