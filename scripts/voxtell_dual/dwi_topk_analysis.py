#!/usr/bin/env python3
"""Offline Validation44 ranking at each case's DWI_P-best foreground volume."""
from __future__ import annotations

import argparse
import json
import logging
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
from cue_sfda.engine.dwi_variant_training import atomic_json  # noqa: E402
from cue_sfda.engine.paired_training import PAIR_GROUPS  # noqa: E402
from cue_sfda.engine.dwi_variant_training import DWI_VARIANT_GROUPS  # noqa: E402
from cue_sfda.evaluation import predict_volume  # noqa: E402
from cue_sfda.modeling import build_runtime, load_prompt_embedding  # noqa: E402
from cue_sfda.modeling.lora import load_lora_state_dict, load_trainable_parameter_state_dict  # noqa: E402
from evaluate_group_best import sha256, select_parameters  # noqa: E402


def load_float_predictor(config: dict, lab: Path, group: str, gpu: int):
    resolved_path = lab / "resolved_config.json"
    best_path = lab / "checkpoints" / "best.ckpt"
    for path in (resolved_path, best_path):
        if path.is_symlink() or not path.is_file():
            raise FileNotFoundError(f"Top-K requires a safe best-weight input: {path}")
    resolved = json.loads(resolved_path.read_text(encoding="utf-8"))
    payload = torch.load(best_path, map_location="cpu", weights_only=False)
    if (resolved.get("group") != group or payload.get("kind") != "best_inference_checkpoint" or
            payload.get("config_hash") != resolved.get("config_hash") or
            payload.get("asset_hash") != resolved.get("asset_hash")):
        raise ValueError(f"Top-K group/best checkpoint identity mismatch: {group}")
    torch.cuda.set_device(int(gpu))
    prompt = resolved["prompts"]["hcc"][0]
    prompt_cache = lab / "prompt_cache"
    load_prompt_embedding(resolved, prompt, prompt_cache, torch.device("cuda:0"))
    runtime = build_runtime(resolved, prompt_cache)
    setattr(runtime, "_rank", int(config["model"]["rank"]))
    setattr(runtime, "_alpha", float(config["model"]["alpha"]))
    select_parameters(runtime, group)
    load_lora_state_dict(runtime.model, payload["student_lora_state"])
    load_trainable_parameter_state_dict(runtime.model, payload.get("student_trainable_state", {}))
    runtime.model.eval()
    return resolved, runtime, payload, best_path


def choose_topk(probability: np.ndarray, valid: np.ndarray, k: int) -> tuple[np.ndarray, dict]:
    values = np.asarray(probability, dtype=np.float32).ravel()
    valid_indices = np.flatnonzero(np.asarray(valid, dtype=bool).ravel())
    valid_values = values[valid_indices]
    if (not np.isfinite(valid_values).all() or np.any((valid_values < 0.0) | (valid_values > 1.0)) or
            int(k) < 0 or int(k) > valid_indices.size):
        raise ValueError("Top-K received invalid probabilities or an out-of-range K")
    selected = np.zeros(values.shape, dtype=bool)
    if int(k) == 0:
        return selected.reshape(probability.shape), {"cutoff": None, "cutoff_ties": 0,
                                                     "selected_cutoff_ties": 0}
    # Primary descending probability; exact ties resolve by ascending native flat index.
    order = np.lexsort((valid_indices, -valid_values))
    selected_indices = valid_indices[order[:int(k)]]
    selected[selected_indices] = True
    cutoff = float(valid_values[order[int(k) - 1]])
    ties = int(np.count_nonzero(valid_values == cutoff))
    above = int(np.count_nonzero(valid_values > cutoff))
    return selected.reshape(probability.shape), {"cutoff": cutoff, "cutoff_ties": ties,
                                                 "selected_cutoff_ties": int(k) - above}


def build_analysis(config_path: Path, gpu: int = 0) -> dict:
    config_path = Path(config_path).resolve()
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    baseline_path = Path(config["baseline"]["report"]).expanduser()
    if not baseline_path.is_absolute():
        baseline_path = ROOT / baseline_path
    baseline_path = baseline_path.resolve()
    if baseline_path.is_symlink() or not baseline_path.is_file():
        raise FileNotFoundError(f"Read-only DWI baseline report is missing: {baseline_path}")
    baseline_report = json.loads(baseline_path.read_text(encoding="utf-8"))
    baseline_root = Path(baseline_report["run_root"]).expanduser().resolve()
    run_root = Path(config["experiment"]["run_root"]).expanduser()
    if not run_root.is_absolute():
        run_root = ROOT / run_root
    run_root = run_root.resolve()
    groups = ["DWI_J", "DWI_R", "DWI_P", "DWI_Anchor"]
    near_lab = run_root / "experiments" / "DWI_Near" / "attempt-001"
    near_done = near_lab / "done.json"
    if near_done.is_file() and not near_done.is_symlink():
        if json.loads(near_done.read_text(encoding="utf-8")).get("status") == "completed":
            groups.append("DWI_Near")
    labs = {group: (baseline_root if group in PAIR_GROUPS else run_root) / "experiments" / group / "attempt-001"
            for group in groups}
    predictors = {}
    best_hashes = {}
    for group in groups:
        resolved, runtime, payload, best_path = load_float_predictor(config, labs[group], group, gpu)
        predictors[group] = (resolved, runtime)
        best_hashes[group] = sha256(best_path)
    _train, validation = load_split(config["data"]["image_dir"], config["data"]["split_json"])
    if len(validation) != 44:
        raise ValueError(f"Top-K analysis requires Validation44, got {len(validation)}")
    reader = NibabelIOWithReorient()
    normalizer = ZScoreNormalization(intensityproperties={})
    gt_root = Path(config["data"]["tumor_gt_dir"]).expanduser().resolve()
    threshold = float(config["evaluation"]["threshold"])
    rows = []
    for case_index, case in enumerate(sorted(validation, key=lambda item: item.name), start=1):
        image, properties = reader.read_images([str(case.image_path)])
        _, _, bounding_box = crop_to_nonzero(image, None)
        valid = np.zeros(image.shape[1:], dtype=bool)
        valid[bounding_box] = True
        p_resolved, p_runtime = predictors["DWI_P"]
        p_probability = predict_volume(
            p_runtime, image, normalizer, p_resolved, case=case,
            spacing_mm=tuple(float(value) for value in properties.get("spacing", ())),
        )
        k = int(np.count_nonzero((p_probability >= threshold) & valid))
        ranked_masks = {}
        rank_details = {}
        for group, (resolved, runtime) in predictors.items():
            probability = (p_probability if group == "DWI_P" else predict_volume(
                runtime, image, normalizer, resolved, case=case,
                spacing_mm=tuple(float(value) for value in properties.get("spacing", ())),
            ))
            ranked_masks[group], rank_details[group] = choose_topk(probability, valid, k)
        gt_path = gt_root / case.name
        if gt_path.is_symlink() or not gt_path.is_file():
            raise FileNotFoundError(f"Missing Validation44 label for offline scoring: {gt_path}")
        label, _ = reader.read_seg(str(gt_path))
        target = label == int(config["evaluation"]["label_value"])
        if target.shape != valid.shape or p_probability.shape != valid.shape:
            raise ValueError(f"Top-K native geometry mismatch for {case.name}")
        group_metrics = {}
        for group in predictors:
            selected, tie = ranked_masks[group], rank_details[group]
            tp = int(np.count_nonzero(selected & target & valid))
            gt_count = int(np.count_nonzero(target & valid))
            fp, fn = int(k - tp), int(gt_count - tp)
            dice = (2 * tp + 1e-7) / (k + gt_count + 1e-7)
            group_metrics[group] = {
                "topk_k": k, "topk_tp": tp, "topk_fp": fp, "topk_fn": fn,
                "topk_dice": float(dice), "topk_precision": (tp + 1e-7) / (k + 1e-7),
                "topk_recall": (tp + 1e-7) / (gt_count + 1e-7),
                "valid_voxels": int(valid.sum()), "target_voxels_valid": gt_count,
                **tie,
            }
        rows.append({"case_id": case.name, "groups": group_metrics})
        print(json.dumps({"phase": "dwi_p_best_volume_topk", "case_index": case_index,
                          "case_count": len(validation), "case_id": case.name, "k": k}, sort_keys=True), flush=True)
    group_summaries = {}
    for group in groups:
        group_rows = [row["groups"][group] for row in rows]
        group_summaries[group] = {
            "case_count": len(group_rows),
            "mean_topk_dice": float(np.mean([row["topk_dice"] for row in group_rows])),
            "mean_topk_precision": float(np.mean([row["topk_precision"] for row in group_rows])),
            "mean_topk_recall": float(np.mean([row["topk_recall"] for row in group_rows])),
            "tp": int(sum(row["topk_tp"] for row in group_rows)),
            "fp": int(sum(row["topk_fp"] for row in group_rows)),
            "fn": int(sum(row["topk_fn"] for row in group_rows)),
            "tie_cases": int(sum(row["cutoff_ties"] > 1 for row in group_rows)),
            "k_matches_p_best_volume": all(row["topk_k"] == rows[index]["groups"]["DWI_P"]["topk_k"]
                                             for index, row in enumerate(group_rows)),
        }
    result = {
        "schema": "cue-sfda-dwi-p-best-volume-topk-v1", "status": "complete",
        "config": str(config_path), "baseline_report": str(baseline_path),
        "baseline_report_sha256": sha256(baseline_path),
        "split": "Validation44", "split_sha256": sha256(Path(config["data"]["split_json"])),
        "source_volume_group": "DWI_P", "source_volume_checkpoint_sha256": best_hashes["DWI_P"],
        "groups": groups, "best_checkpoint_sha256": best_hashes,
        "threshold_for_p_best_k": threshold,
        "valid_space": "native voxel grid inside the original nonzero crop bounding box; same mask for every group",
        "tie_rule": "descending float32 probability; exact ties resolved by ascending native D/H/W flat index",
        "used_for_training_or_model_selection": False,
        "summary": group_summaries, "cases": rows,
    }
    destination = run_root / "report" / "p_best_volume_topk.json"
    atomic_json(destination, result)
    result["output_path"] = str(destination)
    print(json.dumps({"output_path": str(destination), "summary": group_summaries}, sort_keys=True))
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--gpu", type=int, default=0)
    args = parser.parse_args()
    build_analysis(args.config, args.gpu)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
