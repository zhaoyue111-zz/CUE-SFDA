#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cue_sfda.config import load_config, validate_config
from cue_sfda.data import load_split
from cue_sfda.engine.directional_residual import evaluate_direct_correction, load_frozen_p3a_runtime
from cue_sfda.modeling import build_runtime
from cue_sfda.utils import configure_logging


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate R-Direct; no training or residual head")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--method", choices=("R-Direct-FP", "R-Direct-FN", "R-Direct-Both"), required=True)
    parser.add_argument("--gpu-id", type=int, required=True)
    parser.add_argument("--base-checkpoint", type=Path)
    parser.add_argument("--gate-cache-dir", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    config = load_config(args.config)
    validate_config(config)
    if args.base_checkpoint:
        config["p3a_stage2"]["base_checkpoint"] = str(args.base_checkpoint)
    train_cases, test_cases = load_split(config["data"]["image_dir"], config["data"]["split_json"])
    config["experiment"]["gpu_id"] = int(args.gpu_id)
    output = args.output_dir.expanduser()
    output = (ROOT / output).resolve() if not output.is_absolute() else output.resolve()
    logger = configure_logging(output)
    runtime = build_runtime(config, config["p3a_directional"]["prompt_cache_dir"])
    base_path = Path(config["p3a_stage2"]["base_checkpoint"]).expanduser()
    base_path = (ROOT / base_path).resolve() if not base_path.is_absolute() else base_path.resolve()
    base_hash = load_frozen_p3a_runtime(runtime, base_path)
    gates = args.gate_cache_dir or Path(config["p3a_directional"]["test_gate_cache_dir"])
    gates = gates.expanduser()
    gates = (ROOT / gates).resolve() if not gates.is_absolute() else gates.resolve()
    logger.info("R-Direct uses P3a@300 sha256=%s; test gates=%s", base_hash, gates)
    result = evaluate_direct_correction(config, runtime, train_cases, test_cases,
        args.method, gates, output, logger)
    logger.info("R-Direct complete: %s", result)


if __name__ == "__main__":
    main()
