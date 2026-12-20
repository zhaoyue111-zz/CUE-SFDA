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
from cue_sfda.engine.ema_self_training import run_ema_self_training  # noqa: E402
from cue_sfda.modeling import build_runtime  # noqa: E402
from cue_sfda.utils import configure_logging, seed_everything  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="P1/P2 EMA Teacher-Student VoxTell")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--gt-path", type=Path, required=True)
    parser.add_argument("--gpu-id", type=int)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()

    config = load_config(args.config)
    if args.gpu_id is not None:
        config["experiment"]["gpu_id"] = int(args.gpu_id)
    if args.output_dir is not None:
        config["experiment"]["output_dir"] = str(args.output_dir)
    validate_config(config)
    output_dir = Path(config["experiment"]["output_dir"]).expanduser()
    if not output_dir.is_absolute():
        output_dir = (ROOT / output_dir).resolve()
    config["experiment"]["output_dir"] = str(output_dir)
    cache_path = Path(config["ema_self_training"]["p0_partition_scores_csv"])
    if not cache_path.is_absolute():
        config["ema_self_training"]["p0_partition_scores_csv"] = str(
            (ROOT / cache_path).resolve()
        )
    pixel_path = config["ema_self_training"].get("pixel_pe_cache_dir")
    if pixel_path:
        pixel_path = Path(pixel_path)
        if not pixel_path.is_absolute():
            pixel_path = (ROOT / pixel_path).resolve()
        config["ema_self_training"]["pixel_pe_cache_dir"] = str(pixel_path)

    logger = configure_logging(output_dir)
    seed_everything(int(config["experiment"]["seed"]))
    train_cases, test_cases = load_split(
        config["data"]["image_dir"], config["data"]["split_json"]
    )
    runtime = build_runtime(config, output_dir / "prompt_cache")
    logger.info(
        "Initialized %s independently from original VoxTell on GPU %s; "
        "shared backbone with separate Student/Teacher LoRA states; train=%d test=%d",
        config["ema_self_training"]["variant"],
        config["experiment"].get("gpu_id"),
        len(train_cases),
        len(test_cases),
    )
    run_ema_self_training(
        config,
        runtime,
        train_cases,
        test_cases,
        args.gt_path,
        output_dir,
        logger,
    )


if __name__ == "__main__":
    main()
