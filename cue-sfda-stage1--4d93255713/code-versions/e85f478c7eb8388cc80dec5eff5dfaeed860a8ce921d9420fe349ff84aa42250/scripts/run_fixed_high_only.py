#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from cue_sfda.config import load_config, validate_config  # noqa: E402
from cue_sfda.data import load_split  # noqa: E402
from cue_sfda.engine.high_only_fixed import (  # noqa: E402
    load_pairwise_hard_partition,
    run_fixed_high_only,
)
from cue_sfda.modeling import build_runtime  # noqa: E402
from cue_sfda.utils import configure_logging, seed_everything  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fixed Pairwise-Hard High-only VoxTell adaptation"
    )
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--gt-path", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--gpu-id", type=int)
    args = parser.parse_args()

    config = load_config(args.config)
    if args.output_dir is not None:
        config["experiment"]["output_dir"] = str(args.output_dir)
    if args.gpu_id is not None:
        config["experiment"]["gpu_id"] = int(args.gpu_id)
    validate_config(config)
    output_dir = Path(config["experiment"]["output_dir"]).expanduser()
    if not output_dir.is_absolute():
        output_dir = (ROOT / output_dir).resolve()
    config["experiment"]["output_dir"] = str(output_dir)

    train_cases, _ = load_split(
        config["data"]["image_dir"], config["data"]["split_json"]
    )
    groups, _ = load_pairwise_hard_partition(
        config["fixed_high_only"]["benchmark_scores_csv"], train_cases
    )
    logger = configure_logging(output_dir)
    seed_everything(int(config["experiment"]["seed"]))
    logger.info(
        "Validated frozen Pairwise Hard route before loading VoxTell: High=%d Low=%d Evaluation=%d",
        sum(group == "high" for group in groups.values()),
        sum(group == "low" for group in groups.values()),
        len(train_cases),
    )
    runtime = build_runtime(config, output_dir / "prompt_cache")
    logger.info(
        "Loaded original VoxTell; LoRA trainable parameters=%d; no adapted checkpoint loaded",
        sum(parameter.numel() for parameter in runtime.trainable_parameters),
    )
    run_fixed_high_only(
        config,
        runtime,
        train_cases,
        args.gt_path,
        output_dir,
        logger,
    )


if __name__ == "__main__":
    main()
