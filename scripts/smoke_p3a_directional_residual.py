#!/usr/bin/env python3
"""Single-case real-data R1 integration smoke; intentionally not run in code-only review."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from nnunetv2.imageio.nibabel_reader_writer import NibabelIOWithReorient

from cue_sfda.config import load_config, validate_config
from cue_sfda.data import load_split
from cue_sfda.engine.directional_residual import (
    R1ResidualExperiment,
    _select_direction,
    predict_residual_case,
    verify_s1_candidate_cache,
)
from cue_sfda.evaluation import predict_volume
from cue_sfda.modeling import build_runtime
from cue_sfda.utils import configure_logging, seed_everything


def _assert_directional_delta(debug: dict, method: str) -> None:
    delta = debug["fused_residual"]
    fp = debug["gate_fp"]
    fn = debug["gate_fn"]
    if "FP" in method or "Both" in method:
        if torch.any(delta[fp] > 0):
            raise AssertionError("FP residual increased a foreground logit")
    if "FN" in method or "Both" in method:
        if torch.any(delta[fn] < 0):
            raise AssertionError("FN residual decreased a foreground logit")


def main() -> None:
    parser = argparse.ArgumentParser(description="Real single-case R1 train/inference integration smoke")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--method", choices=("R1-FP", "R1-FN", "R1-Both"), required=True)
    parser.add_argument("--gpu-id", type=int, required=True)
    parser.add_argument("--case-id", required=True, help="Train case ID without .nii.gz")
    parser.add_argument("--output-dir", type=Path,
                        default=Path("outputs/smoke_p3a_directional_residual"))
    args = parser.parse_args()

    config = load_config(args.config)
    validate_config(config)
    config["experiment"]["gpu_id"] = args.gpu_id
    train_cases, _ = load_split(config["data"]["image_dir"], config["data"]["split_json"])
    case = next((row for row in train_cases if row.name.removesuffix(".nii.gz") == args.case_id), None)
    if case is None:
        raise ValueError(f"{args.case_id} is not in the Train101 split")
    output = args.output_dir.expanduser()
    if not output.is_absolute():
        output = ROOT / output
    output = output.resolve()
    smoke_root = (ROOT / "outputs/smoke_p3a_directional_residual").resolve()
    if output != smoke_root and smoke_root not in output.parents:
        raise ValueError(f"Smoke output must stay under {smoke_root}")
    output.mkdir(parents=True, exist_ok=True)
    logger = configure_logging(output)
    seed_everything(int(config["experiment"]["seed"]))

    candidate_counts = verify_s1_candidate_cache(
        train_cases, config["p3a_stage2"]["supervision_cache_dir"], config=config
    )
    runtime = build_runtime(config, config["p3a_directional"]["prompt_cache_dir"])
    experiment = R1ResidualExperiment(config, runtime, train_cases, args.method, output, logger)
    base_checkpoint = torch.load(experiment.base_checkpoint, map_location="cpu", weights_only=False)
    if int(base_checkpoint.get("iteration", -1)) != 300:
        raise AssertionError("Smoke did not restore exact P3a@300 weights")
    if any(parameter.requires_grad for parameter in runtime.model.parameters()):
        raise AssertionError("Frozen P3a base has trainable parameters")

    gate_cache = _select_direction(experiment._case_cache(case), args.method)
    if len(gate_cache["coords"]) == 0:
        raise ValueError(f"Selected case has no {args.method} candidates: {case.name}")
    if tuple(gate_cache["g_fp"].shape) != tuple(gate_cache["metadata"]["padded_shape"]):
        raise AssertionError("Padded train cache and image coordinate grid do not match")

    # Exercise the complete native-grid sliding-window path before and after one update.
    base_full, zero_final, zero_regions, properties, zero_debug = predict_residual_case(
        runtime, experiment.head, case, config, gate_cache, args.method, runtime.device,
        return_debug=True,
    )
    if not np.array_equal(base_full, zero_final):
        raise AssertionError("Zero-initialized residual changed the base binary prediction")
    if torch.count_nonzero(zero_debug["fused_residual"]).item() != 0:
        raise AssertionError("Zero-initialized residual did not fuse to exact zero")

    raw_image, _ = NibabelIOWithReorient().read_images([str(case.image_path)])
    standard_probability = predict_volume(runtime, raw_image, experiment.store.normalizer, config)
    standard_binary = standard_probability >= float(config["evaluation"]["threshold"])
    if not np.array_equal(base_full, standard_binary):
        raise AssertionError("R1 zero-residual sliding prediction differs from standard predict_volume")
    zero_probability_error = float(np.max(np.abs(
        zero_debug["base_probability_full"] - standard_probability
    )))
    if zero_probability_error > 1e-4:
        raise AssertionError(
            f"R1 zero-residual probability map differs from standard predict_volume "
            f"by {zero_probability_error:.6g} (>1e-4)"
        )

    step = experiment.train_iteration(case)
    if step["effective_patches"] <= 0 or step["optimizer_step_executed"] != 1:
        raise AssertionError(f"Single real R1 update was skipped: {step}")
    if not np.isfinite(step["loss"]) or step["gradient_norm_before_clipping"] <= 0:
        raise AssertionError(f"R1 update did not produce finite loss and nonzero gradient: {step}")
    if step["d5_channels"] != 32 or step["d5_spatial_shape"] != "192x192x192":
        raise AssertionError(f"Unexpected real D5 feature grid: {step}")

    base_after, final_after, regions, _, debug = predict_residual_case(
        runtime, experiment.head, case, config, gate_cache, args.method, runtime.device,
        return_debug=True,
    )
    _assert_directional_delta(debug, args.method)
    gate = debug["gate_fp"] | debug["gate_fn"]
    changed_logits = debug["base_logits"] != debug["final_logits"]
    if torch.any(changed_logits & ~gate):
        raise AssertionError("R1 changed a padded-grid logit outside the global candidate gate")
    if torch.any(changed_logits & ~debug["valid_grid"]):
        raise AssertionError("R1 changed a logit in padded voxels")
    if np.any((base_after != final_after) & regions["R"]):
        raise AssertionError("R1 changed a prediction in reliable region R")
    if np.any((base_after != final_after) & ~regions["C_FP"] & ~regions["C_FN"]):
        raise AssertionError("R1 changed a prediction outside selected candidates")
    if not np.array_equal(base_after[~regions["C_FP"] & ~regions["C_FN"]],
                          final_after[~regions["C_FP"] & ~regions["C_FN"]]):
        raise AssertionError("R1 binary predictions outside the gate are not bitwise equal")

    direct_method = args.method.replace("R1-", "R-Direct-")
    direct_base, direct_final, direct_regions, _, _ = predict_residual_case(
        runtime, None, case, config, gate_cache, direct_method, runtime.device,
        return_debug=True,
    )
    direct_outside = ~(direct_regions["C_FP"] | direct_regions["C_FN"])
    if np.any((direct_base != direct_final) & direct_outside):
        raise AssertionError("R-Direct changed predictions outside candidate gates")

    report = {
        "method": args.method, "case": case.name, "checkpoint_iteration": 300,
        "base_checkpoint": str(experiment.base_checkpoint),
        "candidate_cache_counts": candidate_counts, "step": step,
        "zero_initialized_residual_binary_equal": True,
        "standard_predict_volume_binary_equal": True,
        "zero_residual_probability_max_abs_error": zero_probability_error,
        "full_sliding_window_residual_fusion": True,
        "gate_outside_changed_logits": int((changed_logits & ~gate).sum()),
        "padding_changed_logits": int((changed_logits & ~debug["valid_grid"]).sum()),
        "reliable_region_changed_predictions": int(np.sum((base_after != final_after) & regions["R"])),
        "R_direct_inference": {"method": direct_method,
            "changed_voxels": int(np.sum(direct_base != direct_final))},
        "spacing": properties.get("spacing"), "gt_used": False,
    }
    (output / f"{case.name.removesuffix('.nii.gz')}_{args.method}_smoke.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    logger.info("Single-case integration smoke passed: %s", json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
