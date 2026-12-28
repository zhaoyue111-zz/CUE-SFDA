#!/usr/bin/env python3
"""Evaluate frozen Train-calibrated local-feature evidence on Validation44."""
from __future__ import annotations

import argparse
import csv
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
from cue_sfda.engine.dwi_feature_training import DWIFeatureCache, _roc_metrics, sha256  # noqa: E402
from cue_sfda.engine.dwi_variant_training import DWI_DUAL_LORA_GROUPS  # noqa: E402
from cue_sfda.evaluation import predict_volume  # noqa: E402
from dwi_topk_analysis import (  # noqa: E402
    component_false_positive_metrics,
    load_float_predictor,
    route_for_topk,
)


def _bbox_slices(bounding_box) -> tuple[slice, ...]:
    result = []
    for axis in bounding_box:
        if isinstance(axis, slice):
            result.append(slice(int(axis.start), int(axis.stop)))
        else:
            result.append(slice(int(axis[0]), int(axis[1])))
    if len(result) != 3:
        raise ValueError("Expected a 3-D crop bounding box")
    return tuple(result)


def _metric(prediction: np.ndarray, target: np.ndarray, valid: np.ndarray) -> dict:
    pred = np.asarray(prediction, dtype=bool) & np.asarray(valid, dtype=bool)
    truth = np.asarray(target, dtype=bool) & np.asarray(valid, dtype=bool)
    tp = int((pred & truth).sum())
    fp = int((pred & ~truth).sum())
    fn = int((~pred & truth & valid).sum())
    return {"tp": tp, "fp": fp, "fn": fn,
            "precision": float(tp / max(tp + fp, 1)),
            "recall": float(tp / max(tp + fn, 1)),
            "dice": float(2 * tp / max(2 * tp + fp + fn, 1)),
            "prediction_voxels": int(pred.sum()), "ground_truth_voxels": int(truth.sum())}


def _topk(score: np.ndarray, valid: np.ndarray, count: int) -> np.ndarray:
    value = np.asarray(score, dtype=np.float32)
    mask = np.asarray(valid, dtype=bool)
    if value.shape != mask.shape or not np.isfinite(value).all():
        raise ValueError("Top-K scores and valid organ map are not aligned finite arrays")
    result = np.zeros(value.shape, dtype=bool)
    indices = np.flatnonzero(mask.reshape(-1))
    keep = min(max(int(count), 0), int(indices.size))
    if keep:
        order = np.argsort(-value.reshape(-1)[indices], kind="stable")[:keep]
        result.reshape(-1)[indices[order]] = True
    return result


def _read_routes(path: Path) -> tuple[dict[str, str], set[str]]:
    if path.is_symlink() or not path.is_file():
        raise FileNotFoundError(f"Frozen quality route missing: {path}")
    with path.open("r", newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    route = {row["case_id"]: row["assigned_branch"] for row in rows}
    empty = {row["case_id"] for row in rows if int(row.get("empty_prediction", "0")) == 1}
    return route, empty


def _group_summary(rows: list[dict], names: list[str], key: str) -> dict:
    by_id = {row["case_id"]: row for row in rows}
    selected = [by_id[name][key] for name in names if name in by_id]
    if not selected:
        return {"case_count": 0}
    return {"case_count": len(selected),
            **{field: float(np.mean([item[field] for item in selected]))
               for field in ("dice", "precision", "recall")},
            "tp": int(sum(item["tp"] for item in selected)),
            "fp": int(sum(item["fp"] for item in selected)),
            "fn": int(sum(item["fn"] for item in selected))}


def _fixed_split_groups(split_lab: Path, route: dict[str, str], validation_names: set[str]) -> tuple[set[str], set[str], Path]:
    path = split_lab / "validation" / "best_reload" / "metrics_per_case.csv"
    if path.is_symlink() or not path.is_file():
        raise FileNotFoundError(f"Historical Split-best per-case metrics are missing: {path}")
    with path.open("r", newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    by_case = {str(row["case"]): row for row in rows}
    low_names = {name for name in validation_names if route.get(name) == "low"}
    if len(by_case) != 44 or len(low_names) != 21 or not low_names.issubset(by_case):
        raise ValueError("Historical Split-best metrics do not cover the fixed Validation44 low group")
    hit = {name for name in low_names if int(by_case[name]["tp"]) > 0}
    missed = low_names - hit
    if len(hit) != 13 or len(missed) != 8:
        raise ValueError(f"Historical Split-best fixed groups must be 13 hit/8 missed, got {len(hit)}/{len(missed)}")
    return hit, missed, path


def diagnose(config_path: Path, cache_dir: Path, split_lab: Path, output_dir: Path, gpu: int) -> dict:
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    feature_manifest_path = cache_dir / "manifest.json"
    manifest = json.loads(feature_manifest_path.read_text(encoding="utf-8"))
    pair_manifest_path = Path(config["paired_training"]["cache_dir"]).expanduser().resolve() / "manifest.json"
    raw_manifest_path = Path(config["assets"]["raw_supervision_dir"]).expanduser().resolve() / "manifest.json"
    raw_view_manifest_path = Path(config["assets"]["raw_train_manifest"]).expanduser().resolve()
    route_path = Path(config["assets"]["raw_supervision_dir"]).expanduser().resolve() / "case_route.csv"
    expected_builders = {
        "scripts/voxtell_dual/dwi_feature_assets.py": sha256(ROOT / "scripts/voxtell_dual/dwi_feature_assets.py"),
        "src/cue_sfda/engine/dwi_feature_training.py": sha256(ROOT / "src/cue_sfda/engine/dwi_feature_training.py"),
    }
    prompt_cache_dir = Path(config["assets"]["frozen_prompt_cache"]).expanduser()
    if not prompt_cache_dir.is_absolute():
        prompt_cache_dir = ROOT / prompt_cache_dir
    prompt_cache_hashes = manifest.get("prompt_cache_hashes", {})
    prompt_cache_matches = set(prompt_cache_hashes) == (
        set(config["prompts"]["hcc"]) | set(config["dwi_feature"]["organ_prompts"])
    )
    if prompt_cache_matches:
        for record in prompt_cache_hashes.values():
            prompt_path = prompt_cache_dir / str(record.get("path", ""))
            if prompt_path.is_symlink() or not prompt_path.is_file() or sha256(prompt_path) != record.get("sha256"):
                prompt_cache_matches = False
                break
    if (manifest.get("config_sha256") != sha256(config_path) or
            manifest.get("raw_supervision_manifest_sha256") != sha256(raw_manifest_path) or
            manifest.get("raw_view_manifest_sha256") != sha256(raw_view_manifest_path) or
            manifest.get("raw_route_sha256") != sha256(route_path) or
            manifest.get("builder_code_hashes") != expected_builders or not prompt_cache_matches):
        raise ValueError("Feature evidence manifest differs from current frozen assets, prompt cache, or builder")
    feature_cache = DWIFeatureCache(
        cache_dir, pair_manifest_sha256=sha256(pair_manifest_path),
        source_model_identity=manifest["source_model_identity"],
        split_sha256=sha256(Path(config["data"]["split_json"])),
        prompts=list(config["prompts"]["hcc"]),
    )
    train_cases, validation_cases = load_split(config["data"]["image_dir"], config["data"]["split_json"])
    if len(train_cases) != 101 or len(validation_cases) != 44:
        raise ValueError(f"Feature diagnostics require Train101/Validation44, got {len(train_cases)}/{len(validation_cases)}")
    if set(feature_cache.cases) != {case.name for case in train_cases + validation_cases}:
        raise ValueError("Feature maps do not cover the fixed Train101/Validation44 split")
    route, initial_empty = _read_routes(route_path)
    if sum(case.name in initial_empty for case in validation_cases) != 13:
        raise ValueError("Frozen raw cache no longer identifies the fixed 13 initially empty validation cases")
    if manifest.get("status") != "ready" or manifest.get("gt_used") is not False:
        raise ValueError("Validation diagnostics require a sealed complete GT-free feature manifest")
    if manifest.get("threshold_source") != "Train101 case-held-out only":
        raise ValueError("Refusing to read Validation44 GT before Train-only thresholds are frozen")
    coverage_preflight = manifest.get("summary", {}).get("candidate_coverage")
    if not isinstance(coverage_preflight, dict):
        raise ValueError("Feature manifest lacks Train candidate and historical-sequence coverage")
    if (int(coverage_preflight.get("expected_auxiliary_update_calls", 0)) <= 0 or
            int(coverage_preflight.get("low_quality_train_positive_candidate_case_count", 0)) +
            int(coverage_preflight.get("low_quality_train_negative_candidate_case_count", 0)) <= 0):
        raise ValueError("No low-quality Train candidate is active in the historical Split sampling sequence")
    thresholds = manifest.get("head", {}).get("thresholds", {})
    if float(thresholds.get("positive", -np.inf)) <= float(thresholds.get("negative", np.inf)):
        raise ValueError("Sealed Train feature thresholds do not define disjoint strong-evidence regions")

    validation_names_set = {case.name for case in validation_cases}
    split_hit, split_missed, historical_metrics_path = _fixed_split_groups(
        split_lab, route, validation_names_set,
    )

    resolved, runtime, payload, best_path, checkpoint_group = load_float_predictor(
        config, split_lab, "DWI_P_Split", gpu,
    )
    if checkpoint_group not in DWI_DUAL_LORA_GROUPS:
        raise ValueError("DWI_P_Split best predictor resolved to an unexpected group")
    if (resolved.get("paired_training_manifest_sha256") != sha256(pair_manifest_path) or
            resolved.get("local_dice", {}).get("raw_model_identity") != manifest["source_model_identity"]):
        raise ValueError("Split-best predictor and frozen feature evidence have different raw assets")
    gt_root = Path(config["data"]["tumor_gt_dir"]).expanduser().resolve()
    raw_views = Path(config["assets"]["raw_train_views"]).expanduser().resolve() / "probabilities"
    raw_supervision = Path(config["assets"]["raw_supervision_dir"]).expanduser().resolve() / "supervision"
    reader = NibabelIOWithReorient()
    normalizer = ZScoreNormalization(intensityproperties={})
    output_rows = []
    auc_values = {"full_valid_space": [], "predicted_liver_space": []}
    ap_values = {"full_valid_space": [], "predicted_liver_space": []}
    try:
        for index, case in enumerate(sorted(validation_cases, key=lambda value: value.name), start=1):
            arrays = feature_cache.arrays(case.name)
            metadata = feature_cache.metadata(case.name)
            image, properties = reader.read_images([str(case.image_path)])
            _cropped, _seg, bbox = crop_to_nonzero(image, None)
            crop = _bbox_slices(bbox)
            raw_archive = np.load(raw_views / f"{case.name.removesuffix('.nii.gz')}.npz", allow_pickle=False)
            raw_probability = raw_archive["original"][0].astype(np.float32, copy=True)
            raw_archive.close()
            if tuple(raw_probability.shape) != tuple(arrays["score"].shape):
                raise ValueError(f"Raw/feature crop shape mismatch for {case.name}")
            route_for_topk(runtime, resolved, "DWI_P_Split", checkpoint_group, case.name, route)
            split_probability = predict_volume(
                runtime, image, normalizer, resolved, case=case,
                spacing_mm=tuple(float(value) for value in properties.get("spacing", ())),
            )[crop].astype(np.float32, copy=False)
            if split_probability.shape != raw_probability.shape:
                raise ValueError(f"Split-best/raw probability crop shape mismatch for {case.name}")
            label, _ = reader.read_seg(str(gt_root / case.name))
            target = np.squeeze(label)[crop] == int(config["evaluation"]["label_value"])
            roi = tuple(slice(int(axis[0]), int(axis[1])) for axis in metadata["roi_slicer"])
            with np.load(raw_supervision / f"{case.name.removesuffix('.nii.gz')}.npz",
                         allow_pickle=False) as archive:
                full_valid = archive["valid"][roi].astype(bool, copy=True)
            predicted_liver = arrays["valid"].astype(bool, copy=False)
            if target.shape != full_valid.shape or target.shape != predicted_liver.shape:
                raise ValueError(f"Validation GT/feature valid geometry mismatch for {case.name}")
            feature_score = arrays["score"].astype(np.float32, copy=False)
            feature_positive = arrays["positive_candidate"].astype(bool, copy=False)
            feature_negative = arrays["negative_candidate"].astype(bool, copy=False)
            view_spread_in_valid = arrays["view_spread"].astype(np.float32, copy=False)[predicted_liver]
            split_mask = split_probability >= float(config["evaluation"]["threshold"])
            raw_mask = raw_probability >= float(config["evaluation"]["threshold"])
            spaces = {}
            for space_name, valid in (("full_valid_space", full_valid),
                                      ("predicted_liver_space", predicted_liver)):
                k = int((split_mask & valid).sum())
                positive_metric = _metric(feature_positive, target, valid)
                negative_metric = _metric(feature_negative, ~target, valid)
                metrics = _roc_metrics(feature_score[valid], target[valid].astype(np.int8))
                if metrics["auroc"] is not None:
                    auc_values[space_name].append(float(metrics["auroc"]))
                    ap_values[space_name].append(float(metrics["auprc"]))
                spaces[space_name] = {
                    "valid_voxels": int(valid.sum()),
                    "strong_positive_candidate_voxels": int((feature_positive & valid).sum()),
                    "strong_negative_candidate_voxels": int((feature_negative & valid).sum()),
                    "uncertain_voxels": int((valid & ~feature_positive & ~feature_negative).sum()),
                    "split_best_volume_k": k,
                    "raw": _metric(raw_mask, target, valid),
                    "split_best": _metric(split_mask, target, valid),
                    "feature_positive_candidates": positive_metric,
                    "feature_negative_candidates_background": negative_metric,
                    "positive_candidate_case_covered": bool((feature_positive & valid).any()),
                    "negative_candidate_case_covered": bool((feature_negative & valid).any()),
                    "positive_candidate_gt_coverage": float(
                        (feature_positive & target & valid).sum() / max(int((target & valid).sum()), 1)),
                    "negative_candidate_background_coverage": float(
                        (feature_negative & ~target & valid).sum() / max(int((~target & valid).sum()), 1)),
                    "topk": {
                        "raw": _metric(_topk(raw_probability, valid, k), target, valid),
                        "split_best": _metric(_topk(split_probability, valid, k), target, valid),
                        "feature": _metric(_topk(feature_score, valid, k), target, valid),
                    },
                    "feature_score_auroc": metrics["auroc"],
                    "feature_score_auprc": metrics["auprc"],
                }
            valid = predicted_liver
            liver_scope = spaces["predicted_liver_space"]
            raw_metric, split_metric = liver_scope["raw"], liver_scope["split_best"]
            feature_metric = liver_scope["feature_positive_candidates"]
            negative_metric = liver_scope["feature_negative_candidates_background"]
            output_rows.append({
                "case_id": case.name, "quality_group": route[case.name],
                "initial_raw_empty": case.name in initial_empty,
                "valid_voxels": int(valid.sum()),
                "split_best_volume_k": liver_scope["split_best_volume_k"],
                "raw": raw_metric, "split_best": split_metric,
                "feature_positive_candidates": feature_metric,
                "feature_negative_candidates_background": negative_metric,
                "spaces": spaces,
                "topk": liver_scope["topk"],
                "connected_component_false_positives": {
                    "raw": component_false_positive_metrics(raw_mask, target, valid),
                    "split_best": component_false_positive_metrics(split_mask, target, valid),
                    "feature_candidate": component_false_positive_metrics(feature_positive, target, valid),
                },
                "feature_score_auroc": liver_scope["feature_score_auroc"],
                "feature_score_auprc": liver_scope["feature_score_auprc"],
                "feature_view_spread_mean": (float(view_spread_in_valid.mean())
                                              if view_spread_in_valid.size else None),
                "feature_positive_candidate_gt_coverage": liver_scope["positive_candidate_gt_coverage"],
            })
            del image, label, split_probability, raw_probability
            if index % 10 == 0:
                print(json.dumps({"phase": "dwi_feature_validation_diagnostics",
                                  "case_index": index, "case_count": 44}, sort_keys=True), flush=True)
    finally:
        del runtime, resolved, payload
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    rows_by_id = {row["case_id"]: row for row in output_rows}
    validation_names = [case.name for case in validation_cases]
    high_names = [name for name in validation_names if route[name] == "high"]
    low_names = [name for name in validation_names if route[name] == "low"]
    empty_names = [name for name in validation_names if name in initial_empty]
    if split_missed | split_hit != set(low_names):
        raise ValueError("Fixed historical Split-best hit/missed groups do not partition low-quality Validation44")
    split_missed = sorted(split_missed)
    split_hit = sorted(split_hit)
    group_name_to_cases = (
        ("all", validation_names), ("high_quality", high_names),
        ("low_quality", low_names), ("initial_empty_13", empty_names),
        ("low_initially_nonempty", [name for name in low_names if name not in empty_names]),
        ("split_best_fixed_missed_8", split_missed),
        ("split_best_fixed_hit_13", split_hit),
    )
    groups_by_space = {}
    for space_name in ("full_valid_space", "predicted_liver_space"):
        scoped_rows = [{
            "case_id": row["case_id"],
            "raw": row["spaces"][space_name]["raw"],
            "split_best": row["spaces"][space_name]["split_best"],
            "feature_positive_candidates": row["spaces"][space_name]["feature_positive_candidates"],
            "feature_negative_candidates_background": row["spaces"][space_name]["feature_negative_candidates_background"],
            "topk_raw": row["spaces"][space_name]["topk"]["raw"],
            "topk_split_best": row["spaces"][space_name]["topk"]["split_best"],
            "topk_feature": row["spaces"][space_name]["topk"]["feature"],
            "positive_candidate_case_covered": row["spaces"][space_name]["positive_candidate_case_covered"],
            "negative_candidate_case_covered": row["spaces"][space_name]["negative_candidate_case_covered"],
            "uncertain_voxels": row["spaces"][space_name]["uncertain_voxels"],
        } for row in output_rows]
        scoped = {}
        for group_name, names in group_name_to_cases:
            selected = [row for row in scoped_rows if row["case_id"] in set(names)]
            scoped[group_name] = {
                "case_count": len(selected),
                "raw": _group_summary(scoped_rows, names, "raw"),
                "split_best": _group_summary(scoped_rows, names, "split_best"),
                "feature_positive_candidates": _group_summary(scoped_rows, names, "feature_positive_candidates"),
                "feature_negative_candidates_background": _group_summary(
                    scoped_rows, names, "feature_negative_candidates_background"),
                "positive_candidate_case_count": int(sum(row["positive_candidate_case_covered"] for row in selected)),
                "negative_candidate_case_count": int(sum(row["negative_candidate_case_covered"] for row in selected)),
                "uncertain_candidate_voxels": int(sum(row["uncertain_voxels"] for row in selected)),
                "topk_raw": _group_summary(scoped_rows, names, "topk_raw"),
                "topk_split_best": _group_summary(scoped_rows, names, "topk_split_best"),
                "topk_feature": _group_summary(scoped_rows, names, "topk_feature"),
            }
        groups_by_space[space_name] = scoped
    group_summaries = groups_by_space["predicted_liver_space"]
    feature_topk_delta = {
        scope: (groups_by_space[scope]["all"]["topk_feature"].get("dice", 0.0) -
                groups_by_space[scope]["all"]["topk_split_best"].get("dice", 0.0))
        for scope in groups_by_space
    }
    missed_candidate_tp = {
        scope: sum(rows_by_id[name]["spaces"][scope]["feature_positive_candidates"]["tp"]
                   for name in split_missed)
        for scope in groups_by_space
    }
    failure_interpretation = "; ".join(
        f"{scope}: feature Top-K Dice delta vs Split-best {delta:.6f}, fixed missed-group positive-candidate TP {missed_candidate_tp[scope]}"
        for scope, delta in feature_topk_delta.items()
    )
    result = {
        "schema": "cue-sfda-dwi-local-relative-feature-validation-v1",
        "status": "complete", "split": "Validation44",
        "feature_manifest": str(feature_manifest_path),
        "feature_manifest_sha256": sha256(feature_manifest_path),
        "pair_manifest_sha256": sha256(pair_manifest_path),
        "raw_supervision_manifest_sha256": sha256(raw_manifest_path),
        "split_best_checkpoint": str(best_path),
        "split_best_checkpoint_sha256": sha256(best_path),
        "historical_split_best_metrics_path": str(historical_metrics_path),
        "historical_split_best_metrics_sha256": sha256(historical_metrics_path),
        "historical_split_best_group_scope": "stored Split-best TP in original evaluation valid space",
        "split_best_fixed_low_quality_hit_case_count": len(split_hit),
        "split_best_fixed_low_quality_hit_case_ids": split_hit,
        "split_best_fixed_low_quality_missed_case_count": len(split_missed),
        "split_best_fixed_low_quality_missed_case_ids": split_missed,
        "thresholds_frozen_before_gt_read": True,
        "thresholds": manifest["head"],
        "candidate_coverage_preflight": coverage_preflight,
        "feature_scores_are_probabilities": False,
        "feature_score_auroc_macro": (float(np.mean(auc_values["predicted_liver_space"]))
                                       if auc_values["predicted_liver_space"] else None),
        "feature_score_auprc_macro": (float(np.mean(ap_values["predicted_liver_space"]))
                                       if ap_values["predicted_liver_space"] else None),
        "feature_score_metrics_by_space": {
            scope: {
                "auroc_macro": float(np.mean(auc_values[scope])) if auc_values[scope] else None,
                "auprc_macro": float(np.mean(ap_values[scope])) if ap_values[scope] else None,
            } for scope in auc_values
        },
        "feature_candidate_counts": {
            "tp": int(sum(row["feature_positive_candidates"]["tp"] for row in output_rows)),
            "fp": int(sum(row["feature_positive_candidates"]["fp"] for row in output_rows)),
            "fn": int(sum(row["feature_positive_candidates"]["fn"] for row in output_rows)),
            "positive_candidate_gt_coverage_macro": float(np.mean(
                [row["feature_positive_candidate_gt_coverage"] for row in output_rows])),
        },
        "candidate_coverage_by_space": {
            scope: {
                group: {
                    "case_count": groups_by_space[scope][group]["case_count"],
                    "positive_candidate_cases": groups_by_space[scope][group]["positive_candidate_case_count"],
                    "negative_candidate_cases": groups_by_space[scope][group]["negative_candidate_case_count"],
                    "positive_candidate_tp": groups_by_space[scope][group]["feature_positive_candidates"]["tp"],
                    "positive_candidate_fn": groups_by_space[scope][group]["feature_positive_candidates"]["fn"],
                    "negative_candidate_background_tp": groups_by_space[scope][group][
                        "feature_negative_candidates_background"]["tp"],
                    "uncertain_candidate_voxels": groups_by_space[scope][group][
                        "uncertain_candidate_voxels"],
                } for group in ("all", "low_quality", "initial_empty_13",
                               "split_best_fixed_missed_8", "split_best_fixed_hit_13")
            } for scope in groups_by_space
        },
        "feature_topk_dice_delta_vs_split_best": feature_topk_delta["predicted_liver_space"],
        "feature_topk_dice_delta_vs_split_best_by_space": feature_topk_delta,
        "split_best_missed_candidate_tp": missed_candidate_tp["predicted_liver_space"],
        "split_best_missed_candidate_tp_by_space": missed_candidate_tp,
        "groups": group_summaries,
        "groups_by_space": groups_by_space,
        "split_best_low_quality_missed_case_count": len(split_missed),
        "split_best_low_quality_missed_case_ids": split_missed,
        "split_best_low_quality_hit_case_count": len(split_hit),
        "split_best_low_quality_hit_case_ids": split_hit,
        "cases": output_rows,
        "failure_interpretation": failure_interpretation,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    result_path = output_dir / "dwi_feature_diagnostics.json"
    temporary = result_path.with_name(result_path.name + ".writing")
    temporary.write_text(json.dumps(result, sort_keys=True, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(result_path)
    lines = ["# DWI local relative-feature diagnostics", "",
             "Validation44 was opened only after the Train101 case-held-out head and thresholds were sealed.",
             "Feature scores are ranking evidence, not probabilities.", "",
             f"- Feature cache SHA256: `{result['feature_manifest_sha256']}`",
             f"- AUROC (macro): {result['feature_score_auroc_macro']}",
             f"- AUPRC (macro): {result['feature_score_auprc_macro']}",
             f"- Fixed historical Split-best low hit/missed groups: {len(split_hit)}/{len(split_missed)}",
             f"- Candidate-coverage preflight: `{json.dumps(coverage_preflight, sort_keys=True)}`", ""]
    for space_name, title in (("full_valid_space", "Full valid space"),
                              ("predicted_liver_space", "Predicted liver space")):
        lines += [f"## {title}", "",
                  "| Group | n | Positive candidate cases | Positive candidate recall | Top-K raw Dice | Top-K Split Dice | Top-K feature Dice |",
                  "|---|---:|---:|---:|---:|---:|---:|"]
        for name, row in groups_by_space[space_name].items():
            lines.append(f"| {name} | {row['case_count']} | {row['positive_candidate_case_count']} | "
                         f"{row['feature_positive_candidates'].get('recall', 0):.4f} | "
                         f"{row['topk_raw'].get('dice', 0):.4f} | "
                         f"{row['topk_split_best'].get('dice', 0):.4f} | "
                         f"{row['topk_feature'].get('dice', 0):.4f} |")
    (output_dir / "dwi_feature_diagnostics.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "configs/voxtell_dual/dwi_feature.yaml")
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--split-lab", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--gpu", type=int, default=0)
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    cache_dir = args.cache_dir or ROOT / config["dwi_feature"]["cache_dir"]
    split_lab = args.split_lab or ROOT / config["dwi_feature"].get(
        "split_best_lab", "outputs/voxtell_dwi_dual_lora_20261227/experiments/DWI_P_Split/attempt-001")
    run_root = Path(os.environ.get("RUN_ROOT", ROOT / config["experiment"]["run_root"])).expanduser()
    if not run_root.is_absolute():
        run_root = ROOT / run_root
    output_dir = args.output_dir or run_root / "report"
    result = diagnose(args.config.resolve(), cache_dir.resolve(), split_lab.resolve(), output_dir.resolve(), args.gpu)
    print(json.dumps({"status": result["status"],
                      "feature_score_auroc_macro": result["feature_score_auroc_macro"],
                      "feature_score_auprc_macro": result["feature_score_auprc_macro"],
                      "split_best_low_quality_missed_case_count": result["split_best_low_quality_missed_case_count"],
                      "report": str(output_dir / "dwi_feature_diagnostics.json")}, sort_keys=True, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
