#!/usr/bin/env python3
"""Offline Validation44 ranking at each historical DWI_P-best foreground volume."""
from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
import yaml
from scipy import ndimage
from nnunetv2.imageio.nibabel_reader_writer import NibabelIOWithReorient
from nnunetv2.preprocessing.cropping.cropping import crop_to_nonzero
from nnunetv2.preprocessing.normalization.default_normalization_schemes import ZScoreNormalization

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts/voxtell_dual"))

from cue_sfda.dataset_io import load_split  # noqa: E402
from cue_sfda.engine.dwi_variant_training import atomic_json  # noqa: E402
from cue_sfda.engine.paired_training import PAIR_GROUPS  # noqa: E402
from cue_sfda.engine.dwi_variant_training import DWI_DUAL_LORA_GROUPS  # noqa: E402
from cue_sfda.evaluation import predict_volume  # noqa: E402
from cue_sfda.modeling import build_runtime, load_prompt_embedding  # noqa: E402
from cue_sfda.modeling.lora import (  # noqa: E402
    configure_lora_route, dual_lora_route_for_case, load_lora_state_dict,
    load_trainable_parameter_state_dict,
)
from evaluate_group_best import sha256, select_parameters  # noqa: E402


def load_float_predictor(config: dict, lab: Path, group: str, gpu: int,
                         *, checkpoint_group: str | None = None):
    """Load one group's model. Callers release it before loading the next group."""
    resolved_path = lab / "resolved_config.json"
    best_path = lab / "checkpoints" / "best.ckpt"
    done_path = lab / "done.json"
    for path in (resolved_path, best_path, done_path):
        if path.is_symlink() or not path.is_file():
            raise FileNotFoundError(f"Top-K requires a safe completed best-weight input: {path}")
    resolved = json.loads(resolved_path.read_text(encoding="utf-8"))
    done = json.loads(done_path.read_text(encoding="utf-8"))
    payload = torch.load(best_path, map_location="cpu", weights_only=False)
    checkpoint_group = checkpoint_group or group
    if (done.get("status") != "completed" or done.get("best_checkpoint_sha256") != sha256(best_path) or
            resolved.get("group") != checkpoint_group or payload.get("kind") != "best_inference_checkpoint" or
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
    select_parameters(runtime, checkpoint_group)
    load_lora_state_dict(runtime.model, payload["student_lora_state"])
    load_trainable_parameter_state_dict(runtime.model, payload.get("student_trainable_state", {}))
    runtime.model.eval()
    return resolved, runtime, payload, best_path, checkpoint_group


def route_for_topk(runtime, resolved: dict, group: str, checkpoint_group: str,
                   case_id: str, route_by_case: dict[str, str]) -> None:
    if checkpoint_group not in DWI_DUAL_LORA_GROUPS:
        return
    branch = route_by_case.get(case_id)
    if branch not in {"high", "low"}:
        raise ValueError(f"Top-K case has no frozen dual-LoRA route: {case_id}")
    if group == "DWI_P_Split_BaseOnly" and branch == "low":
        configure_lora_route(runtime.model, enabled=("base",), trainable=())
        return
    enabled, trainable = dual_lora_route_for_case(checkpoint_group, branch)
    configure_lora_route(runtime.model, enabled=enabled, trainable=trainable)


def bbox_to_slices(bounding_box) -> tuple[slice, ...]:
    """Convert nnUNet's [start, end] bounds to a NumPy index tuple."""
    result = []
    for axis in bounding_box:
        if isinstance(axis, slice):
            if axis.start is None or axis.stop is None:
                raise ValueError("Non-bounded crop slice is not valid for the Top-K analysis")
            start, end = axis.start, axis.stop
        else:
            if len(axis) != 2:
                raise ValueError(f"Expected [start, end] crop bound, got {axis!r}")
            start, end = axis
        result.append(slice(int(start), int(end)))
    if not result:
        raise ValueError("Empty nonzero crop bounding box")
    return tuple(result)


def valid_crop_mask(native_shape: tuple[int, ...], bounding_box) -> np.ndarray:
    valid = np.zeros(tuple(int(value) for value in native_shape), dtype=bool)
    valid[bbox_to_slices(bounding_box)] = True
    return valid


def normalize_label_shape(label: np.ndarray, native_shape: tuple[int, ...]) -> np.ndarray:
    """Remove the singleton segmentation-channel dimension returned by nnUNet."""
    target = np.asarray(label)
    native_shape = tuple(int(value) for value in native_shape)
    if target.ndim == len(native_shape) + 1 and target.shape[0] == 1:
        target = target[0]
    if tuple(target.shape) != native_shape:
        raise ValueError(f"Validation label shape {target.shape} differs from native image {native_shape}")
    return target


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


def read_metrics(path: Path) -> list[dict]:
    if path.is_symlink() or not path.is_file():
        raise FileNotFoundError(f"Historical P-best metrics missing or unsafe: {path}")
    with path.open("r", newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 44 or len({str(row.get("case", "")) for row in rows}) != 44:
        raise ValueError("Historical DWI_P best metrics must contain 44 unique Validation44 cases")
    if any("predicted_voxels" not in row for row in rows):
        raise ValueError("Historical DWI_P metrics do not record per-case prediction volumes")
    return rows


def historical_p_volumes(baseline_root: Path) -> tuple[dict[str, int], dict[str, str], str]:
    lab = baseline_root / "experiments/DWI_P/attempt-001"
    metrics_path = lab / "validation/best_reload/metrics_per_case.csv"
    seal_path = lab / "validation/best_reload/sealed_predictions.json"
    done_path = lab / "done.json"
    for path in (seal_path, done_path):
        if path.is_symlink() or not path.is_file():
            raise FileNotFoundError(f"Historical DWI_P best evidence missing or unsafe: {path}")
    rows = read_metrics(metrics_path)
    done = json.loads(done_path.read_text(encoding="utf-8"))
    seal = json.loads(seal_path.read_text(encoding="utf-8"))
    if (done.get("status") != "completed" or seal.get("step") != done.get("best_iteration") or
            seal.get("case_count") != 44 or len(seal.get("cases", [])) != 44):
        raise ValueError("Historical DWI_P best prediction seal does not match its completed best step")
    sealed = {str(row["case_id"]): str(row["sha256"]) for row in seal["cases"]}
    volumes = {}
    hashes = {}
    for row in rows:
        case_id = str(row["case"])
        if case_id not in sealed or row.get("prediction_sha256") != sealed[case_id]:
            raise ValueError(f"Historical DWI_P metric/seal mismatch for {case_id}")
        volumes[case_id] = int(row["predicted_voxels"])
        hashes[case_id] = sealed[case_id]
    if set(volumes) != set(sealed):
        raise ValueError("Historical DWI_P metric and prediction case IDs differ")
    return volumes, hashes, sha256(metrics_path)


def check_p_best_volume(probability: np.ndarray, valid: np.ndarray, historical_volume: int,
                        threshold: float, case_id: str) -> dict:
    full_volume = int(np.count_nonzero(np.asarray(probability) >= float(threshold)))
    valid_volume = int(np.count_nonzero((np.asarray(probability) >= float(threshold)) &
                                        np.asarray(valid, dtype=bool)))
    difference = valid_volume - int(historical_volume)
    return {"case_id": str(case_id),
            "historical_predicted_voxels": int(historical_volume),
            "recomputed_full_grid_voxels": full_volume,
            "recomputed_valid_space_voxels": valid_volume,
            "full_grid_delta_from_history": full_volume - int(historical_volume),
            "valid_space_delta_from_history": difference,
            "matches_historical": full_volume == int(historical_volume) and
                                   valid_volume == int(historical_volume)}


def score_topk_masks(groups: list[str], cases, mask_root: Path, k_by_case: dict[str, int],
                     tie_details: dict[str, dict], gt_root: Path, reader, config: dict) -> tuple[list[dict], dict]:
    rows = []
    for case_index, case in enumerate(sorted(cases, key=lambda item: item.name), start=1):
        image, properties = reader.read_images([str(case.image_path)])
        native_shape = tuple(int(value) for value in image.shape[1:])
        _, _, bounding_box = crop_to_nonzero(image, None)
        valid = valid_crop_mask(native_shape, bounding_box)
        gt_path = gt_root / case.name
        if gt_path.is_symlink() or not gt_path.is_file():
            raise FileNotFoundError(f"Missing Validation44 label for offline scoring: {gt_path}")
        label, _ = reader.read_seg(str(gt_path))
        target = normalize_label_shape(label, native_shape) == int(config["evaluation"]["label_value"])
        case_groups = {}
        k = int(k_by_case[case.name])
        for group in groups:
            path = mask_root / group / f"{case.name.removesuffix('.nii.gz')}.npz"
            with np.load(path, allow_pickle=False) as archive:
                selected = archive["selected"].astype(bool, copy=False)
                valid_voxels = int(archive["valid_voxels"].item())
            if selected.shape != native_shape:
                raise ValueError(f"Top-K mask shape differs from native image for {group}/{case.name}")
            if np.any(selected & ~valid) or valid_voxels != int(valid.sum()):
                raise ValueError(f"Top-K mask escaped or disagrees with the shared valid space for {group}/{case.name}")
            tp = int(np.count_nonzero(selected & target & valid))
            gt_count = int(np.count_nonzero(target & valid))
            fp, fn = int(k - tp), int(gt_count - tp)
            dice = (2 * tp + 1e-7) / (k + gt_count + 1e-7)
            case_groups[group] = {
                "topk_k": k, "topk_tp": tp, "topk_fp": fp, "topk_fn": fn,
                "topk_dice": float(dice), "topk_precision": (tp + 1e-7) / (k + 1e-7),
                "topk_recall": (tp + 1e-7) / (gt_count + 1e-7),
                "valid_voxels": valid_voxels, "target_voxels_valid": gt_count,
                **tie_details[group][case.name],
            }
        rows.append({"case_id": case.name, "groups": case_groups})
        print(json.dumps({"phase": "dwi_p_best_volume_topk", "case_index": case_index,
                          "case_count": len(cases), "case_id": case.name, "k": k}, sort_keys=True), flush=True)
    summaries = {}
    for group in groups:
        group_rows = [row["groups"][group] for row in rows]
        summaries[group] = {
            "case_count": len(group_rows),
            "mean_topk_dice": float(np.mean([row["topk_dice"] for row in group_rows])),
            "mean_topk_precision": float(np.mean([row["topk_precision"] for row in group_rows])),
            "mean_topk_recall": float(np.mean([row["topk_recall"] for row in group_rows])),
            "tp": int(sum(row["topk_tp"] for row in group_rows)),
            "fp": int(sum(row["topk_fp"] for row in group_rows)),
            "fn": int(sum(row["topk_fn"] for row in group_rows)),
            "tie_cases": int(sum(row["cutoff_ties"] > 1 for row in group_rows)),
        }
    return rows, summaries


def component_false_positive_metrics(prediction: np.ndarray, target: np.ndarray,
                                     valid: np.ndarray) -> dict:
    pred = np.asarray(prediction, dtype=bool) & np.asarray(valid, dtype=bool)
    gt = np.asarray(target, dtype=bool) & np.asarray(valid, dtype=bool)
    if pred.shape != gt.shape or gt.shape != np.asarray(valid).shape:
        raise ValueError("Component FP masks must share one native geometry")
    labels, count = ndimage.label(pred, structure=ndimage.generate_binary_structure(3, 1))
    intersecting = disjoint = intersecting_voxels = disjoint_voxels = 0
    intersecting_fp = 0
    for component_id in range(1, int(count) + 1):
        component = labels == component_id
        voxels = int(component.sum())
        if np.any(component & gt):
            intersecting += 1
            intersecting_voxels += voxels
            intersecting_fp += voxels - int(np.count_nonzero(component & gt))
        else:
            disjoint += 1
            disjoint_voxels += voxels
    return {"prediction_components": int(count),
            "gt_intersecting_components": intersecting,
            "fully_disjoint_fp_components": disjoint,
            "gt_intersecting_component_voxels": intersecting_voxels,
            "gt_intersecting_component_fp_voxels": intersecting_fp,
            "fully_disjoint_fp_component_voxels": disjoint_voxels}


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
    dual_root = Path(config.get("comparison", {}).get(
        "dual_lora_run_root", "outputs/voxtell_dwi_dual_lora_20261227")).expanduser()
    if not dual_root.is_absolute():
        dual_root = ROOT / dual_root
    dual_root = dual_root.resolve()
    groups = ["DWI_P", "DWI_P_Split_BaseOnly", "DWI_P_Split", "DWI_P_Isolate"]
    missing_new_groups = []
    for candidate in ("DWI_Split_Insert", "DWI_Split_Swap"):
        done_path = run_root / "experiments" / candidate / "attempt-001" / "done.json"
        if (done_path.is_file() and not done_path.is_symlink() and
                json.loads(done_path.read_text(encoding="utf-8")).get("status") == "completed"):
            groups.append(candidate)
        else:
            missing_new_groups.append(candidate)
    labs = {
        "DWI_P": baseline_root / "experiments/DWI_P/attempt-001",
        "DWI_P_Split_BaseOnly": dual_root / "experiments/DWI_P_Split/attempt-001",
        "DWI_P_Split": dual_root / "experiments/DWI_P_Split/attempt-001",
        "DWI_P_Isolate": dual_root / "experiments/DWI_P_Isolate/attempt-001",
        "DWI_Split_Insert": run_root / "experiments/DWI_Split_Insert/attempt-001",
        "DWI_Split_Swap": run_root / "experiments/DWI_Split_Swap/attempt-001",
    }
    validation_train, validation = load_split(config["data"]["image_dir"], config["data"]["split_json"])
    del validation_train
    if len(validation) != 44:
        raise ValueError(f"Top-K analysis requires Validation44, got {len(validation)}")
    p_volumes, p_sealed_hashes, p_metrics_hash = historical_p_volumes(baseline_root)
    if set(p_volumes) != {case.name for case in validation}:
        raise ValueError("Historical DWI_P best volumes do not match the configured Validation44 IDs")
    reader = NibabelIOWithReorient()
    normalizer = ZScoreNormalization(intensityproperties={})
    threshold = float(config["evaluation"]["threshold"])
    gt_root = Path(config["data"]["tumor_gt_dir"]).expanduser().resolve()
    best_hashes = {}
    probability_hashes = {group: {} for group in groups}
    dual_route_by_case = {}
    component_details = {group: {} for group in groups}
    p_volume_checks = {}
    tie_details = {group: {} for group in groups}
    report_dir = run_root / "report"
    report_dir.mkdir(parents=True, exist_ok=True)

    # A single model is created, used for all 44 cases, and released before the next group.
    # Only binary Top-K masks are kept on disk; five 3D models are never resident together.
    with tempfile.TemporaryDirectory(prefix=".dwi_topk_work_", dir=report_dir) as temporary:
        mask_root = Path(temporary)
        for group in groups:
            lab = labs[group]
            checkpoint_group = "DWI_P_Split" if group == "DWI_P_Split_BaseOnly" else group
            resolved, runtime, payload, best_path, checkpoint_group = load_float_predictor(
                config, lab, group, gpu, checkpoint_group=checkpoint_group,
            )
            best_hashes[group] = sha256(best_path)
            if checkpoint_group in DWI_DUAL_LORA_GROUPS:
                route_path = Path(resolved["local_dice"]["cache_dir"]).resolve().parent / "case_route.csv"
                if route_path.is_symlink() or not route_path.is_file():
                    raise FileNotFoundError(f"Frozen route missing for {group}: {route_path}")
                with route_path.open("r", newline="", encoding="utf-8") as stream:
                    route_by_case = {row["case_id"]: row["assigned_branch"] for row in csv.DictReader(stream)}
                dual_route_by_case.update(route_by_case)
            else:
                route_by_case = {}
            group_dir = mask_root / group
            group_dir.mkdir(parents=True, exist_ok=True)
            try:
                for case_index, case in enumerate(sorted(validation, key=lambda item: item.name), start=1):
                    image, properties = reader.read_images([str(case.image_path)])
                    _, _, bounding_box = crop_to_nonzero(image, None)
                    bbox = bbox_to_slices(bounding_box)
                    valid = valid_crop_mask(tuple(int(value) for value in image.shape[1:]), bbox)
                    route_for_topk(runtime, resolved, group, checkpoint_group, case.name, route_by_case)
                    probability = predict_volume(
                        runtime, image, normalizer, resolved, case=case,
                        spacing_mm=tuple(float(value) for value in properties.get("spacing", ())),
                    )
                    if probability.shape != valid.shape:
                        raise ValueError(f"Native probability geometry mismatch for {group}/{case.name}")
                    probability_hashes[group][case.name] = hashlib.sha256(
                        np.ascontiguousarray(probability, dtype=np.float32).tobytes()
                    ).hexdigest()
                    label, _ = reader.read_seg(str(gt_root / case.name))
                    target = normalize_label_shape(label, tuple(int(value) for value in image.shape[1:])) == int(
                        config["evaluation"]["label_value"])
                    component_details[group][case.name] = component_false_positive_metrics(
                        probability >= threshold, target, valid,
                    )
                    k = int(p_volumes[case.name])
                    if group == "DWI_P":
                        p_volume_checks[case.name] = check_p_best_volume(
                            probability, valid, k, threshold, case.name
                        )
                        p_volume_checks[case.name]["historical_prediction_sha256"] = p_sealed_hashes[case.name]
                    selected, tie = choose_topk(probability, valid, k)
                    path = group_dir / f"{case.name.removesuffix('.nii.gz')}.npz"
                    with path.open("wb") as stream:
                        np.savez_compressed(stream, selected=selected.astype(np.uint8, copy=False),
                                            valid_voxels=np.asarray(int(valid.sum()), dtype=np.int64))
                    tie_details[group][case.name] = tie
                    del probability, selected, valid, image
                    if case_index % 10 == 0:
                        print(json.dumps({"phase": "dwi_p_best_volume_topk_inference", "group": group,
                                          "case_index": case_index, "case_count": len(validation)}, sort_keys=True),
                              flush=True)
            finally:
                del runtime, resolved, payload
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        rows, group_summaries = score_topk_masks(
            groups, validation, mask_root, p_volumes, tie_details, gt_root, reader, config
        )
    high_cases = sorted(case_id for case_id, branch in dual_route_by_case.items()
                        if branch == "high" and case_id in probability_hashes.get("DWI_P_Split", {}))
    high_base_only_differences = {
        case_id: probability_hashes["DWI_P_Split_BaseOnly"][case_id] !=
                 probability_hashes["DWI_P_Split"][case_id]
        for case_id in high_cases
    }
    if len(high_cases) != 23 or any(high_base_only_differences.values()):
        raise RuntimeError("Base-only replay changed a high-route Split prediction")
    result = {
        "schema": "cue-sfda-dwi-p-best-volume-topk-v2", "status": "complete",
        "config": str(config_path), "baseline_report": str(baseline_path),
        "baseline_report_sha256": sha256(baseline_path),
        "split": "Validation44", "split_sha256": sha256(Path(config["data"]["split_json"])),
        "source_volume_group": "DWI_P", "source_volume_checkpoint_sha256": best_hashes["DWI_P"],
        "not_run_groups": missing_new_groups,
        "historical_p_metrics_sha256": p_metrics_hash,
        "groups": groups, "best_checkpoint_sha256": best_hashes,
        "float_prediction_sha256": probability_hashes,
        "connected_component_fp_offline": component_details,
        "base_only_high_route_replay": {
            "case_count": len(high_cases),
            "exact_float_prediction_match_cases": sum(not value for value in high_base_only_differences.values()),
            "all_exact": not any(high_base_only_differences.values()),
            "case_differences": high_base_only_differences,
        },
        "threshold_for_p_best_volume": threshold,
        "p_best_volume_historical_crosscheck": {
            "case_count": len(p_volume_checks),
            "all_match": len(p_volume_checks) == 44 and
                         all(row["matches_historical"] for row in p_volume_checks.values()),
            "mismatched_case_count": sum(not row["matches_historical"]
                                          for row in p_volume_checks.values()),
            "cases": p_volume_checks,
        },
        "valid_space": "native voxel grid inside the original nonzero crop bounding box; same mask for every group",
        "tie_rule": "descending float32 probability; exact ties resolved by ascending native D/H/W flat index",
        "used_for_training_or_model_selection": False,
        "summary": group_summaries, "cases": rows,
    }
    destination = report_dir / "p_best_volume_topk.json"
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
