#!/usr/bin/env python3
"""Build hash-bound offline DWI_Near strength and matched-placebo selections."""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts/voxtell_dual"))

from assets import _paired_placebo_domain, _runtime, keyed_seed, sha256  # noqa: E402
from cue_sfda.dataset_io import TargetVolumeStore, load_split  # noqa: E402
from cue_sfda.engine.dwi_variant_training import (  # noqa: E402
    NEAR_BISECTION_STEPS, NEAR_CACHE_SCHEMA, NearWeakCache, absolute_without_symlinks, atomic_json,
    choose_near_alpha,
)
from cue_sfda.engine.paired_training import (  # noqa: E402
    PAIR_CACHE_SCHEMA, PairedTrainingCache, local_background_replacement,
    supported_core,
)
from cue_sfda.modeling.lora import lora_disabled  # noqa: E402


def as_patch(value: np.ndarray, device: torch.device) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(value, dtype=np.float32)).to(device)[None, None]


def score_one(runtime, embedding, patch: np.ndarray, mask: np.ndarray) -> float:
    patch_tensor = as_patch(patch, runtime.device)
    with torch.inference_mode(), lora_disabled(runtime.model):
        with torch.autocast("cuda", dtype=torch.float16,
                            enabled=runtime.device.type == "cuda"):
            logits = runtime.model(patch_tensor, embedding).float()[0, 0]
    values = logits.detach().cpu().numpy()[np.asarray(mask, dtype=bool)]
    if values.size == 0 or not np.isfinite(values).all():
        raise FloatingPointError("Frozen raw prompt score has empty/non-finite core")
    return float(values.mean(dtype=np.float64))


def score_summary(values: list[float]) -> dict:
    array = np.asarray(values, dtype=np.float64)
    if array.size == 0:
        return {"count": 0, "mean": None, "median": None, "min": None, "max": None}
    if not np.isfinite(array).all():
        raise FloatingPointError("Non-finite values in Near cache summary")
    return {"count": int(array.size), "mean": float(array.mean()),
            "median": float(np.median(array)), "min": float(array.min()),
            "max": float(array.max())}


def build_near_cache(config_path: Path, gpu: int = 0) -> dict:
    config_path = Path(config_path).resolve()
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    output = Path(config["near_weak_cache"]["cache_dir"]).expanduser()
    if not output.is_absolute():
        output = ROOT / output
    output = absolute_without_symlinks(output)
    run_root = Path(config["experiment"]["run_root"]).expanduser()
    if not run_root.is_absolute():
        run_root = ROOT / run_root
    run_root = absolute_without_symlinks(run_root)
    if output == run_root or run_root not in output.parents:
        raise ValueError("Near supplement output must stay inside the new round-two run root")
    pair_dir = Path(config["paired_training"]["cache_dir"]).expanduser().resolve()
    pair_manifest_path = pair_dir / "manifest.json"
    raw_dir = Path(config["assets"]["raw_supervision_dir"]).expanduser().resolve()
    raw_manifest_path = raw_dir / "manifest.json"
    raw_views = Path(config["assets"]["raw_train_views"]).expanduser().resolve()
    raw_views_manifest_path = raw_views / "experiment_manifest.json"
    for path in (pair_manifest_path, raw_manifest_path, raw_views_manifest_path):
        if path.is_symlink() or not path.is_file():
            raise FileNotFoundError(f"Near cache dependency missing or unsafe: {path}")
    pair_manifest = json.loads(pair_manifest_path.read_text(encoding="utf-8"))
    raw_manifest = json.loads(raw_manifest_path.read_text(encoding="utf-8"))
    view_manifest = json.loads(raw_views_manifest_path.read_text(encoding="utf-8"))
    pair_builder = {
        "scripts/voxtell_dual/assets.py": sha256(ROOT / "scripts/voxtell_dual/assets.py"),
        "src/cue_sfda/engine/paired_training.py": sha256(ROOT / "src/cue_sfda/engine/paired_training.py"),
    }
    split_path = Path(config["data"]["split_json"]).expanduser().resolve()
    prompts = list(config["prompts"]["hcc"])
    if (pair_manifest.get("schema") != PAIR_CACHE_SCHEMA or pair_manifest.get("status") != "ready" or
            pair_manifest.get("gt_used") is not False or pair_manifest.get("task") != "hcc" or
            pair_manifest.get("source") != "raw" or pair_manifest.get("builder_code_hashes") != pair_builder or
            pair_manifest.get("source_model_identity") != raw_manifest.get("source_model_identity") or
            pair_manifest.get("source_model_identity") != view_manifest.get("model_identity") or
            pair_manifest.get("split_sha256") != sha256(split_path) or
            pair_manifest.get("raw_supervision_manifest_sha256") != sha256(raw_manifest_path) or
            pair_manifest.get("raw_view_manifest_sha256") != sha256(raw_views_manifest_path) or
            pair_manifest.get("prompts") != prompts):
        raise ValueError("Original DWI pair cache failed raw model/split/prompt/source hash checks")
    train_cases, validation_cases = load_split(config["data"]["image_dir"], str(split_path))
    if len(train_cases) != 101 or len(validation_cases) != 44:
        raise ValueError("DWI_Near requires Train101 and Validation44")
    expected_high = {case.name for case in train_cases
                     if case.name in set(pair_manifest.get("high_train_cases", []))}
    if expected_high != set(pair_manifest.get("high_train_cases", [])) or len(expected_high) != 59:
        raise ValueError("Original pair cache high-route cases differ from Train101")
    pair_cache = PairedTrainingCache(
        pair_dir, train_cases, expected_model_identity=str(pair_manifest["source_model_identity"]),
        prompts=prompts, split_sha256=sha256(split_path),
    )
    pair_manifest_hash = sha256(pair_manifest_path)
    output.mkdir(parents=True, exist_ok=True)
    if output.is_symlink():
        raise ValueError(f"Refusing symlink Near output directory: {output}")
    lock_path = output / ".near_assets.lock"
    with lock_path.open("a+") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        old_manifest = output / "manifest.json"
        if old_manifest.is_file() and not old_manifest.is_symlink():
            try:
                NearWeakCache(output, pair_manifest_sha256=pair_manifest_hash,
                              source_model_identity=str(pair_manifest["source_model_identity"]),
                              split_sha256=sha256(split_path), prompts=prompts,
                              allow_no_change=True)
                payload = json.loads(old_manifest.read_text(encoding="utf-8"))
                print(json.dumps({"status": "reused", "near_status": payload["status"],
                                  "manifest_sha256": sha256(old_manifest),
                                  "summary": payload.get("summary", {})}, sort_keys=True))
                return payload
            except (OSError, ValueError, KeyError, json.JSONDecodeError):
                pass
        # Remove only abandoned writes inside this newly allocated supplement cache.
        removed = []
        for parent, dirs, files in os.walk(output, topdown=True, followlinks=False):
            parent_path = Path(parent)
            dirs[:] = [name for name in dirs if not (parent_path / name).is_symlink()]
            for name in files:
                candidate = parent_path / name
                if name.endswith(".writing") and not candidate.is_symlink() and candidate.is_file():
                    size = candidate.stat(follow_symlinks=False).st_size
                    candidate.unlink()
                    removed.append({"path": str(candidate.relative_to(output)), "bytes": size})

        torch.cuda.set_device(int(gpu))
        runtime, embeddings, model_identity, _ = _runtime(
            config, "hcc", output / "prompt_cache", "raw", None,
        )
        if model_identity != pair_manifest["source_model_identity"]:
            raise ValueError("Frozen raw runtime identity differs from original pair cache")
        store = TargetVolumeStore(tuple(int(value) for value in config["data"]["patch_size"]), cache_size=1)
        pair_diagnostics_path = pair_dir / "diagnostics.json"
        if pair_diagnostics_path.is_symlink() or not pair_diagnostics_path.is_file():
            raise FileNotFoundError("Original pair cache lacks its placebo diagnostics")
        original_placebo = json.loads(pair_diagnostics_path.read_text(encoding="utf-8"))
        placebo_by_region = {(row["case_id"], int(row["region_id"])): row
                             for row in original_placebo.get("placebo_score_deltas", [])}
        radius = float(config["paired_training"]["background_radius_mm"])
        feather = float(config["paired_training"]["feather_width_mm"])
        minimum_bg = int(config["paired_training"]["minimum_background_voxels"])
        case_records = {}
        all_a_before, all_a_after = [], []
        all_s_before, all_s_after = [], []
        all_m_before, all_m_after = [], []
        placebo_before, placebo_after = [], []
        placebo_equivalent_before = placebo_equivalent_after = placebo_compared = 0
        changed_count = selection_count = 0
        for case_index, case in enumerate(sorted(train_cases, key=lambda row: row.name), start=1):
            samples = pair_cache.samples(case.name)
            sample_rows = []
            if samples:
                case_stem = case.name.removesuffix(".nii.gz")
                view_path = raw_views / "probabilities" / f"{case_stem}.npz"
                if not view_path.is_file():
                    view_path = raw_views / f"{case_stem}.npz"
                supervision_path = raw_dir / "supervision" / f"{case_stem}.npz"
                for path in (view_path, supervision_path):
                    if path.is_symlink() or not path.is_file():
                        raise FileNotFoundError(f"Near cache raw dependency missing or unsafe: {path}")
                with np.load(view_path, allow_pickle=False) as archive:
                    original = archive["original"].astype(np.float32, copy=False).squeeze()
                    image_views = archive["image_views"].astype(np.float32, copy=False)
                    prompt_views = archive["prompt_views"].astype(np.float32, copy=False)
                    view_meta = json.loads(str(archive["metadata"].item()))
                with np.load(supervision_path, allow_pickle=False) as archive:
                    reliable_fg = archive["reliable_fg"].astype(bool, copy=False)
                    reliable_bg = archive["reliable_bg"].astype(bool, copy=False)
                    valid = archive["valid"].astype(bool, copy=False)
                    supervision_meta = json.loads(str(archive["metadata"].item()))
                if (view_meta.get("case_id") not in {case.name, case_stem} or
                        view_meta.get("model_identity") != model_identity or
                        view_meta.get("source") != "raw" or view_meta.get("lora_enabled") is not False or
                        view_meta.get("prompts") != prompts or supervision_meta.get("case_id") != case.name or
                        supervision_meta.get("checkpoint_sha256") != model_identity or
                        supervision_meta.get("gt_used") is not False or
                        image_views.shape != (10, *original.shape) or prompt_views.shape != (4, *original.shape)):
                    raise ValueError(f"Raw cache metadata/shape mismatch in {case.name}")
                roi = tuple(slice(int(a), int(b)) for a, b in supervision_meta["roi_slicer"])
                components = supported_core(
                    original, prompt_views, image_views, reliable_fg[roi],
                    threshold=float(config["method"]["probability_threshold"]),
                )
                volume, slicers, geometry = store.sliding_window_with_geometry(
                    case, float(config["data"]["tile_step_size"])
                )
                if (tuple(geometry["padded_shape"]) != tuple(valid.shape) or
                        tuple(geometry["roi_slicer"]) != roi):
                    raise ValueError(f"Raw padded geometry differs from pair cache for {case.name}")
                padded_prediction = np.zeros(valid.shape, dtype=bool)
                padded_prediction[roi] = original >= float(config["method"]["probability_threshold"])
                by_id = {sample.sample_id: sample for sample in samples}
                if list(sorted(by_id)) != list(range(len(samples))):
                    raise ValueError(f"Original pair sample IDs are not contiguous for {case.name}")
                for sample in samples:
                    region_index = int(sample.metadata["region_id"]) - 1
                    if region_index < 0 or region_index >= len(components):
                        raise ValueError(f"Pair region index is outside raw component order: {case.name}")
                    component_roi, core_roi = components[region_index]
                    full_domain = np.zeros(valid.shape, dtype=bool)
                    full_core = np.zeros(valid.shape, dtype=bool)
                    full_domain[roi], full_core[roi] = component_roi, core_roi
                    rankings = [(int(full_core[slicer].sum()), index, slicer)
                                for index, slicer in enumerate(slicers)]
                    _, window_index, slicer = max(rankings, default=(0, -1, None),
                                                  key=lambda row: (row[0], -row[1]))
                    expected_window = tuple((int(axis.start), int(axis.stop)) for axis in slicer)
                    if expected_window != sample.window or window_index != int(sample.metadata["window_index"]):
                        raise ValueError(f"Pair window no longer matches raw sampling for {case.name}/{sample.sample_id}")
                    core = full_core[slicer]
                    domain = full_domain[slicer]
                    x1 = volume[(0, *slicer)].detach().cpu().numpy().astype(np.float32, copy=False)
                    x0 = sample.x0
                    if not np.array_equal(core, sample.core):
                        raise ValueError(f"Pair core differs from raw supported component: {case.name}/{sample.sample_id}")
                    alpha_old = float(sample.alpha)
                    selection = {}
                    for prompt_index in sample.prompt_indices:
                        s0 = float(sample.raw_s0[prompt_index])
                        s1 = float(sample.raw_s1[prompt_index])
                        s_old = float(sample.raw_sa[prompt_index])
                        if not (s0 < s_old <= 0.0 < s1):
                            raise ValueError(f"Original weak-score ordering failed for {case.name}/{sample.sample_id}/{prompt_index}")
                        def score_at(alpha: float) -> float:
                            mixed = x0 + float(alpha) * (x1 - x0)
                            return score_one(runtime, embeddings[prompt_index], mixed, core)
                        old_score_check = score_at(alpha_old)
                        if not np.isclose(old_score_check, s_old, rtol=0.0, atol=1e-4):
                            raise ValueError(f"Frozen raw score at original alpha mismatches cache for {case.name}/{sample.sample_id}/{prompt_index}")
                        chosen = choose_near_alpha(alpha_old, s0, s1, s_old, score_at)
                        alpha_new, s_new = float(chosen["alpha"]), float(chosen["score"])
                        margin_old = 0.5 * (s1 - s_old)
                        margin_new = 0.5 * (s1 - s_new)
                        selection[str(prompt_index)] = {
                            "alpha": alpha_new, "score": s_new, "s0": s0, "s1": s1,
                            "score_old": s_old, "margin": margin_new,
                            "margin_old": margin_old, "changed": bool(chosen["changed"]),
                            "candidates": chosen["candidates"],
                        }
                        all_a_before.append(alpha_old); all_a_after.append(alpha_new)
                        all_s_before.append(s_old); all_s_after.append(s_new)
                        all_m_before.append(margin_old); all_m_after.append(margin_new)
                        selection_count += 1
                        changed_count += int(chosen["changed"])

                    # Reconstruct the same keyed background placebo from the original cache builder.
                    stable_patch = reliable_bg[slicer] & valid[slicer]
                    all_domains_patch = padded_prediction[slicer]
                    placebo_rng = np.random.default_rng(keyed_seed(
                        int(config["experiment"]["seed"]), "hcc", "raw_pair_placebo",
                        case.name, region_index,
                    ))
                    placebo = _paired_placebo_domain(stable_patch & ~all_domains_patch, domain, placebo_rng)
                    placebo_record = {"available": False, "reason": "no_deterministic_stable_placebo"}
                    original_placebo_record = placebo_by_region.get((case.name, region_index + 1))
                    if placebo is not None:
                        placebo_edit = local_background_replacement(
                            x1, placebo, stable_patch, all_domains_patch, valid[slicer],
                            tuple(float(v) for v in geometry["spacing"]),
                            background_radius_mm=radius, feather_width_mm=feather,
                            minimum_background_voxels=minimum_bg,
                        )
                        if placebo_edit is not None:
                            placebo_x0, _, _ = placebo_edit
                            p0 = score_one(runtime, embeddings[0], x1, placebo)
                            p_old = score_one(runtime, embeddings[0],
                                              placebo_x0 + alpha_old * (x1 - placebo_x0), placebo)
                            p_new = score_one(runtime, embeddings[0],
                                              placebo_x0 + float(selection["0"]["alpha"]) *
                                              (x1 - placebo_x0), placebo)
                            delta_old, delta_new = p0 - p_old, p0 - p_new
                            if original_placebo_record is None:
                                raise ValueError(f"Original placebo diagnostics missing for {case.name}/{region_index + 1}")
                            if not np.isclose(delta_old, float(original_placebo_record["main_prompt_placebo_delta"]),
                                              rtol=0.0, atol=1e-3):
                                raise ValueError(f"Rebuilt original placebo response mismatches diagnostics for {case.name}/{region_index + 1}")
                            lesion_old = float(sample.raw_s1[0]) - float(sample.raw_sa[0])
                            lesion_new = float(sample.raw_s1[0]) - float(selection["0"]["score"])
                            eq_old = abs(delta_old) >= float(config["paired_training"]["placebo_equivalent_ratio"]) * abs(lesion_old)
                            eq_new = abs(delta_new) >= float(config["paired_training"]["placebo_equivalent_ratio"]) * abs(lesion_new)
                            placebo_before.append(delta_old); placebo_after.append(delta_new)
                            placebo_equivalent_before += int(eq_old)
                            placebo_equivalent_after += int(eq_new)
                            placebo_compared += 1
                            placebo_record = {
                                "available": True, "prompt_index": 0,
                                "alpha_before": alpha_old,
                                "alpha_after": float(selection["0"]["alpha"]),
                                "raw_placebo_s0": float(p0),
                                "raw_placebo_sa_before": float(p_old),
                                "raw_placebo_sa_after": float(p_new),
                                "placebo_response_before": float(delta_old),
                                "placebo_response_after": float(delta_new),
                                "lesion_response_before": float(lesion_old),
                                "lesion_response_after": float(lesion_new),
                                "equivalent_before": bool(eq_old), "equivalent_after": bool(eq_new),
                            }
                    sample_rows.append({"sample_id": int(sample.sample_id),
                                        "region_id": int(sample.metadata["region_id"]),
                                        "window_index": int(sample.metadata["window_index"]),
                                        "prompt_indices": list(sample.prompt_indices),
                                        "alpha_old": alpha_old,
                                        "prompt_selections": selection,
                                        "placebo_response": placebo_record})
            case_payload = {"case_id": case.name, "gt_used": False, "samples": sample_rows}
            case_path = output / "cases" / f"{case.name.removesuffix('.nii.gz')}.json"
            atomic_json(case_path, case_payload)
            case_records[case.name] = {"sample_count": len(sample_rows), "sha256": sha256(case_path)}
            print(json.dumps({"phase": "dwi_near_cache", "case_index": case_index,
                              "case_count": len(train_cases), "case_id": case.name,
                              "sample_count": len(sample_rows)}, sort_keys=True), flush=True)
        changed_fraction = (changed_count / selection_count) if selection_count else 0.0
        summary = {
            "selection_count": selection_count, "changed_count": changed_count,
            "unchanged_count": selection_count - changed_count,
            "unchanged_fraction": (1.0 - changed_fraction) if selection_count else 1.0,
            "alpha_before": score_summary(all_a_before), "alpha_after": score_summary(all_a_after),
            "raw_s_before": score_summary(all_s_before), "raw_s_after": score_summary(all_s_after),
            "margin_before": score_summary(all_m_before), "margin_after": score_summary(all_m_after),
            "placebo_comparisons": placebo_compared,
            "placebo_response_before": score_summary(placebo_before),
            "placebo_response_after": score_summary(placebo_after),
            "placebo_equivalent_before": placebo_equivalent_before,
            "placebo_equivalent_after": placebo_equivalent_after,
            "placebo_equivalent_fraction_before": (placebo_equivalent_before / placebo_compared
                                                    if placebo_compared else None),
            "placebo_equivalent_fraction_after": (placebo_equivalent_after / placebo_compared
                                                   if placebo_compared else None),
        }
        manifest = {
            "schema": NEAR_CACHE_SCHEMA,
            "status": "no_change" if changed_count == 0 else "ready",
            "gt_used": False, "source": "frozen_raw", "task": "hcc",
            "pair_manifest_path": str(pair_manifest_path),
            "pair_manifest_sha256": pair_manifest_hash,
            "pair_schema": pair_manifest["schema"],
            "source_model_identity": model_identity,
            "split_sha256": sha256(split_path), "prompts": prompts,
            "bisection_steps": NEAR_BISECTION_STEPS,
            "search_contract": "five midpoint probes on [a_old,1]; candidates include a_old; no global monotonicity assumed",
            "valid_score_contract": "s(0)<s(a)<=0<s(1); maximize s(a), ties choose larger a; no improvement keeps a_old",
            "builder_code_hashes": {
                "scripts/voxtell_dual/dwi_near_assets.py": sha256(Path(__file__).resolve()),
                "src/cue_sfda/engine/dwi_variant_training.py": sha256(ROOT / "src/cue_sfda/engine/dwi_variant_training.py"),
            },
            "cases": case_records,
            "case_count": len(case_records), "train_case_count": len(train_cases),
            "high_case_count": len(expected_high), "sample_count": sum(row["sample_count"] for row in case_records.values()),
            "summary": summary,
            "created_at_unix": time.time(),
        }
        atomic_json(output / "manifest.json", manifest)
        cleanup_path = output / "cleanup.jsonl"
        with cleanup_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps({"objects": removed, "reason": "near-cache atomic write retry cleanup",
                                     "released_bytes": sum(row["bytes"] for row in removed),
                                     "retained": ["manifest.json", "cases/*.json"]}, sort_keys=True) + "\n")
            stream.flush(); os.fsync(stream.fileno())
        print(json.dumps({"status": manifest["status"], "manifest_sha256": sha256(output / "manifest.json"),
                          "summary": summary}, sort_keys=True, allow_nan=False))
        return manifest


def near_cache_exit_code(status: str) -> int:
    """Both a usable cache and an intentional duplicate-training skip succeed."""
    return 0 if status in {"ready", "no_change"} else 1


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--gpu", type=int, default=0)
    args = parser.parse_args()
    result = build_near_cache(args.config, args.gpu)
    return near_cache_exit_code(str(result.get("status", "")))


if __name__ == "__main__":
    raise SystemExit(main())
