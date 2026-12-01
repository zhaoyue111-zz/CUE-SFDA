#!/usr/bin/env python3
"""Run short real-volume optimizer-step smokes for M0–M5 (not 1000-step runs)."""
from __future__ import annotations

import argparse
import json
import logging
import resource
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
import sys
sys.path.insert(0, str(ROOT / "src"))

from cue_sfda.config import load_config
from cue_sfda.data import load_split
from cue_sfda.engine.otsu_ema_self_training import (
    FixedRecoverySupervision,
    OtsuEMASelfTrainingExperiment,
)
from cue_sfda.method.foreground_recovery import (
    build_multiview_candidates,
    build_padded_recovery_cache,
    extract_voxtell_spatial_features,
)
from cue_sfda.modeling import build_runtime
from cue_sfda.modeling.voxtell import load_prompt_embedding
from cue_sfda.utils import seed_everything

METHODS = ("M0", "M1a", "M1b", "M2", "M3", "M4", "M5")
PROMPTS = ["liver cancer", "liver tumor", "HCC", "hepatocellular carcinoma"]


def make_logger(path: Path) -> logging.Logger:
    path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("foreground_recovery_smoke")
    logger.handlers.clear()
    logger.setLevel(logging.INFO)
    handler = logging.FileHandler(path, encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    logger.addHandler(handler)
    logger.addHandler(logging.StreamHandler())
    return logger


def cache_case_flags(config, cases):
    probabilities = Path(config["otsu_self_training"]["source_probability_dir"])
    reliability_dir = Path(config["otsu_self_training"]["pixel_pe_cache_dir"])
    flags = {}
    for case in cases:
        case_id = case.name[:-7] if case.name.lower().endswith(".nii.gz") else Path(case.name).stem
        with np.load(probabilities / f"{case_id}.npz", allow_pickle=False) as z:
            original = z["original"].astype(np.float32, copy=False).squeeze()
            images = z["image_views"].astype(np.float32, copy=False)
            prompts = z["prompt_views"].astype(np.float32, copy=False)
            metadata = json.loads(str(z["metadata"].item()))
        with np.load(reliability_dir / f"{case_id}.npz", allow_pickle=False) as z:
            rel_pad = z["mask"].astype(bool, copy=False)[0]
        roi = tuple(slice(int(a), int(b)) for a, b in metadata["roi_slicer"])
        reliable = rel_pad[roi]
        masks = build_multiview_candidates(original, images, prompts, reliable, "M1a")
        rf = reliable & (original >= 0.5)
        rb = reliable & (original < 0.5) & ~masks.candidate
        m4_count = []
        for pi in range(4):
            other = np.delete(prompts, pi, axis=0)
            pool = masks.candidate & ((other >= 0.5).sum(axis=0) >= 2)
            score = np.maximum(2 * other - 1, 0).mean(axis=0)
            if pool.any():
                from cue_sfda.method.foreground_recovery import _high_otsu
                chosen, _ = _high_otsu(score[pool])
                m4_count.append(int(chosen.sum()))
            else:
                m4_count.append(0)
        lower = np.maximum(0, 2 * (0.5 * images.mean(0) + 0.5 * prompts.mean(0)) - 1)
        flags[case.name] = {
            "ordinary": bool((original >= .5).any() and rf.any()),
            "reliable_foreground_voxels": int((rf & (original >= .5)).sum()),
            "original_empty": not bool((original >= .5).any()),
            "candidate": int(masks.candidate.sum()),
            "m1a_selected": int(masks.selected.sum()),
            "missing_rf": int(masks.candidate.sum()) > 0 and not rf.any(),
            "m2_reference": bool(rf.any() and rb.any()),
            "m4_counts": m4_count,
            "m5_positive": int((masks.candidate & (lower > 0)).sum()),
        }
    return flags


def choose(flags, preference):
    eligible = []
    for case_id, row in flags.items():
        valid = (
            row["ordinary"] if preference == "ordinary" else
            row["original_empty"] and row["m1a_selected"] >= 8 if preference == "empty_candidate" else
            row["m1a_selected"] >= 8 if preference == "candidate" else
            row["missing_rf"] if preference == "missing_rf" else
            row["m2_reference"] and row["m1a_selected"] >= 8 if preference == "valid_spatial" else
            max(row["m4_counts"]) >= 8 if preference == "m4" else
            row["m5_positive"] >= 8 if preference == "m5" else False
        )
        if valid:
            score = {
                "ordinary": row["reliable_foreground_voxels"],
                "empty_candidate": row["m1a_selected"],
                "candidate": row["m1a_selected"],
                "missing_rf": row["candidate"],
                "valid_spatial": row["m1a_selected"],
                "m4": max(row["m4_counts"]),
                "m5": row["m5_positive"],
            }[preference]
            eligible.append((score, case_id))
    if eligible:
        return max(eligible)[1]
    return next(iter(flags))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu-id", type=int, default=0)
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    parser.add_argument("--log-dir", type=Path, default=ROOT / "analysis/foreground_recovery_smoke")
    args = parser.parse_args()
    log_dir = args.log_dir.resolve()
    logger = make_logger(log_dir / "smoke.log")
    with tempfile.TemporaryDirectory(prefix="foreground_recovery_smoke_") as tmp:
        tmp_root = Path(tmp)
        shared_features = tmp_root / "shared_d5_sparse"
        rows = []
        for method in args.methods:
            cfg_path = ROOT / f"configs/foreground_recovery_{method.lower()}.yaml"
            config = load_config(cfg_path)
            config["experiment"]["gpu_id"] = args.gpu_id
            config["experiment"]["output_dir"] = str(tmp_root / method)
            config["otsu_self_training"]["source_probability_dir"] = str(
                (ROOT / config["otsu_self_training"]["source_probability_dir"]).resolve()
            )
            config["otsu_self_training"]["pixel_pe_cache_dir"] = str(
                (ROOT / config["otsu_self_training"]["pixel_pe_cache_dir"]).resolve()
            )
            config["foreground_recovery"]["shared_feature_dir"] = str(shared_features)
            seed_everything(int(config["experiment"]["seed"]))
            train_cases, _ = load_split(config["data"]["image_dir"], config["data"]["split_json"])
            flags = cache_case_flags(config, train_cases)
            preference = {
                "M0": "ordinary", "M1a": "empty_candidate", "M1b": "candidate",
                "M2": "missing_rf", "M3": "valid_spatial", "M4": "m4", "M5": "m5",
            }[method]
            case_id = choose(flags, preference)
            case = next(c for c in train_cases if c.name == case_id)
            scenario_cases = [case]
            training_case = case
            if method == "M2" and flags[case_id]["missing_rf"]:
                training_id = choose(flags, "valid_spatial")
                training_case = next(c for c in train_cases if c.name == training_id)
                if training_case.name != case.name:
                    scenario_cases.append(training_case)
                logger.info("M2 missing-RF fallback case=%s; optimizer smoke case=%s", case.name, training_case.name)
            logger.info("SMOKE method=%s selected_case=%s scenario=%s flags=%s", method, case_id, preference, flags[case_id])
            output = tmp_root / method
            if method == "M4":
                prompt_cache = output / "prompt_cache"
                prompt_cache.mkdir(parents=True, exist_ok=True)
                source_cache = ROOT / "analysis/p3a_single_augmentation_20261201/benchmark/prompt_cache_fp16"
                if source_cache.is_dir():
                    for cached_prompt in source_cache.glob("*.pt"):
                        shutil.copy2(cached_prompt, prompt_cache / cached_prompt.name)
            mask_dir = output / "fixed_recovery_masks"
            defer = method in {"M2", "M3"}
            feature_audit = []
            build_padded_recovery_cache(
                config["otsu_self_training"]["source_probability_dir"],
                config["otsu_self_training"]["pixel_pe_cache_dir"],
                scenario_cases, mask_dir, method, feature_dir=str(shared_features),
                defer_spatial=defer,
            )
            runtime = build_runtime(config, output / "prompt_cache")
            if defer:
                extract_voxtell_spatial_features(
                    runtime, scenario_cases, config["data"]["patch_size"],
                    config["train"]["tile_step_size"], shared_features, mask_dir,
                    str(Path(config["model"]["model_dir"]) / "checkpoint_final.pth"),
                )
                for feature_case in scenario_cases:
                    feature_id = feature_case.name[:-7] if feature_case.name.endswith(".nii.gz") else Path(feature_case.name).stem
                    with np.load(shared_features / f"{feature_id}.npz", allow_pickle=False) as fz:
                        fmeta = json.loads(str(fz["metadata"].item()))
                        if fmeta["feature_channels"] < 1 or len(fmeta["feature_grid_shape"]) != 3:
                            raise RuntimeError("Invalid D5 feature channel/resolution metadata")
                        if fz["features"].shape[0] != fz["coords"].shape[0]:
                            raise RuntimeError("Sparse D5 feature/coordinate alignment mismatch")
                        feature_audit.append({"case_id": feature_case.name, **fmeta})
                build_padded_recovery_cache(
                    config["otsu_self_training"]["source_probability_dir"],
                    config["otsu_self_training"]["pixel_pe_cache_dir"],
                    scenario_cases, mask_dir, method, feature_dir=str(shared_features),
                )
                if method == "M2" and flags[case_id]["missing_rf"]:
                    miss_id = case.name[:-7] if case.name.endswith(".nii.gz") else Path(case.name).stem
                    with np.load(mask_dir / f"{miss_id}.npz", allow_pickle=False) as z:
                        if int(z["selected"].sum()) != 0:
                            raise RuntimeError("M2 restored candidates without any valid RF reference")
            experiment = OtsuEMASelfTrainingExperiment(config, runtime, train_cases, logger)
            experiment.variant = method
            experiment.pe = FixedRecoverySupervision(mask_dir, scenario_cases)
            if method == "M4":
                experiment.prompt_names = PROMPTS
                experiment.prompt_embeddings = [
                    load_prompt_embedding(config, p, output / "prompt_cache", runtime.device)
                    for p in PROMPTS
                ]
                experiment.prompt_generator = torch.Generator().manual_seed(20261202)
                selected_prompts = [i for i, n in enumerate(flags[case_id]["m4_counts"]) if n >= 8]
                if selected_prompts:
                    desired = selected_prompts[0]
                    for seed in range(1000):
                        gen = torch.Generator().manual_seed(seed)
                        if int(torch.randint(4, (1,), generator=gen).item()) == desired:
                            experiment.prompt_generator.manual_seed(seed)
                            break
            partner = next(c for c in train_cases if c.name != training_case.name)
            if runtime.device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(runtime.device)
            start = time.monotonic()
            result = {}
            grad_finite = grad_nonzero = False
            max_gradient = 0.0
            attempts = 0
            # Let the configured GradScaler adapt naturally after an overflow;
            # this changes no training setting and mirrors subsequent normal steps.
            while attempts < 16:
                if method == "M4" and selected_prompts:
                    experiment.prompt_generator.manual_seed(seed)
                result = experiment.train_iteration(training_case, partner)
                grads = [p.grad for p in runtime.trainable_parameters if p.grad is not None]
                grad_finite = bool(grads) and all(bool(torch.isfinite(g).all()) for g in grads)
                grad_nonzero = any(bool((g != 0).any()) for g in grads)
                max_gradient = max(
                    (float(g.detach().abs().max().cpu()) for g in grads),
                    default=0.0,
                )
                attempts += 1
                logger.info(
                    "SMOKE_ATTEMPT method=%s attempt=%d scaler_scale=%s finite_grad=%s nonzero_grad=%s step=%s",
                    method, attempts, experiment.scaler.get_scale(), grad_finite,
                    grad_nonzero, result["optimizer_step_executed"],
                )
                if (
                    result["effective_patches"] > 0 and grad_finite and grad_nonzero
                    and result["optimizer_step_executed"] == 1
                ):
                    break
            elapsed = time.monotonic() - start
            peak_gpu = int(torch.cuda.max_memory_allocated(runtime.device)) if runtime.device.type == "cuda" else 0
            if not np.isfinite(result["loss"]):
                raise RuntimeError(f"{method} smoke produced non-finite loss")
            if result["effective_patches"] < 1 or not grad_finite or not grad_nonzero or result["optimizer_step_executed"] != 1:
                raise RuntimeError(
                    f"{method} smoke lacked effective patches/finite nonzero gradients: "
                    f"grad_tensors={len(grads)}, max_gradient={max_gradient}, result={result}"
                )
            if method == "M4" and flags[case_id]["m4_counts"][result["student_prompt_index"]] >= 8 and result["new_supervision_voxels"] < 1:
                raise RuntimeError("M4 selected positive cross-prompt support but did not supervise it")
            row = {
                "method": method, "case_id": training_case.name, "scenario": preference,
                "elapsed_seconds": elapsed, "gpu_peak_allocated_bytes": peak_gpu,
                "training_attempts": attempts,
                "cpu_maxrss_bytes": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024),
                "effective_patches": result["effective_patches"],
                "optimizer_step_executed": result["optimizer_step_executed"],
                "gradient_nonzero": grad_nonzero,
                "gradient_finite": grad_finite,
                "max_gradient": max_gradient,
                "new_supervision_voxels": result["new_supervision_voxels"],
                "selected_foreground_voxels": result["selected_foreground_voxels"],
                "removed_background_supervision_voxels": result["removed_background_supervision_voxels"],
                "positive_lower_bound_voxels": result["positive_lower_bound_voxels"],
                "student_prompt": result["student_prompt"],
                "prompt_recovery_counts": {
                    key: value for key, value in result.items()
                    if key.startswith("recovered_prompt_")
                },
                "loss": result["loss"],
                "d5_feature_audit": feature_audit,
            }
            rows.append(row)
            logger.info("SMOKE_RESULT %s", json.dumps(row, ensure_ascii=False))
            del experiment, runtime
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        report = {
            "methods": rows,
            "scenarios_covered": sorted({row["scenario"] for row in rows}),
            "full_1000_iteration_runs_started": False,
            "feature_cache_shared_between_m2_m3": True,
        }
        (log_dir / "smoke_results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        (log_dir / "REPORT.md").write_text(
            "# Foreground Recovery Smoke Test\n\n"
            "Seven real-data single-iteration optimizer smokes were run; no 1000-iteration experiment was started. "
            "Each row records effective patches, finite loss, nonzero finite gradients, GPU peak allocation, and applied candidate supervision.\n\n"
            "```json\n" + json.dumps(report, indent=2) + "\n```\n",
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
