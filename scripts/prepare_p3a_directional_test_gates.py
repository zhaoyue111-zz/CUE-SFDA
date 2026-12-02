#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from cue_sfda.config import load_config, validate_config
from cue_sfda.data import load_split
from cue_sfda.engine.directional_residual import prepare_test_gate_cache
from cue_sfda.utils import configure_logging


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate only label-free test44 gates from frozen source VoxTell")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--gpu-id", type=int, required=True)
    parser.add_argument("--cache-dir", type=Path)
    args = parser.parse_args()
    config = load_config(args.config)
    validate_config(config)
    _, test_cases = load_split(config["data"]["image_dir"], config["data"]["split_json"])
    if len(test_cases) != 44:
        raise ValueError(f"Expected 44 test cases, got {len(test_cases)}")
    output = args.cache_dir or Path(config["p3a_directional"]["test_gate_cache_dir"])
    output = output.expanduser()
    output = (ROOT / output).resolve() if not output.is_absolute() else output.resolve()
    train_cache = Path(config["p3a_directional"]["train_gate_cache_dir"]).expanduser().resolve()
    if output == train_cache or train_cache in output.parents or output in train_cache.parents:
        raise ValueError("Test gate cache and S1 training cache directories must be separate")
    logger = configure_logging(output)
    config["experiment"]["gpu_id"] = int(args.gpu_id)
    logger.info("Generating test-only gates with frozen source VoxTell; GT is not opened")
    result = prepare_test_gate_cache(config, test_cases, output, args.gpu_id)
    logger.info("Test gates ready: %s", json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
