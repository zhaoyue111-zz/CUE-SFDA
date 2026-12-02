#!/usr/bin/env python3
"""Future single-case data/GPU smoke test. Not run by the code-only setup task."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cue_sfda.config import load_config, validate_config
from cue_sfda.data import load_split
from cue_sfda.engine.directional_residual import R1ResidualExperiment, verify_s1_candidate_cache
from cue_sfda.modeling import build_runtime
from cue_sfda.utils import configure_logging, seed_everything


def main() -> None:
    parser = argparse.ArgumentParser(description="One real train case, one sparse R1 step, no full evaluation")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--method", choices=("R1-FP", "R1-FN", "R1-Both"), required=True)
    parser.add_argument("--gpu-id", type=int, required=True)
    parser.add_argument("--case-id", required=True, help="Training case ID without .nii.gz")
    parser.add_argument("--output-dir", type=Path, required=True, help="Scratch directory; never a final experiment directory")
    args = parser.parse_args()
    config = load_config(args.config)
    validate_config(config)
    config["experiment"]["gpu_id"] = args.gpu_id
    train_cases, _ = load_split(config["data"]["image_dir"], config["data"]["split_json"])
    case = next((row for row in train_cases if row.name.removesuffix(".nii.gz") == args.case_id), None)
    if case is None:
        raise ValueError(f"{args.case_id} is not in the 101-case training split")
    out = args.output_dir.expanduser().resolve()
    if "outputs/p3a_stage2_residual" in str(out):
        raise ValueError("Smoke test must use a scratch output directory")
    logger = configure_logging(out)
    seed_everything(int(config["experiment"]["seed"]))
    counts = verify_s1_candidate_cache(train_cases, config["p3a_directional"]["train_gate_cache_dir"])
    runtime = build_runtime(config, config["p3a_directional"]["prompt_cache_dir"])
    experiment = R1ResidualExperiment(config, runtime, train_cases, args.method, out, logger)
    result = experiment.train_iteration(case)
    if not result["effective_patches"] or not result["optimizer_step_executed"]:
        raise RuntimeError(f"Smoke case did not produce a valid update: {result}")
    report = {"method": args.method, "case": case.name, "candidate_cache_totals": counts,
              "result": result, "residual_parameters": experiment.head.parameter_count,
              "d5_channels": 32, "gt_used": False, "full_dataset_eval": False}
    (out / "smoke_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    logger.info("Smoke completed: %s", json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
