#!/usr/bin/env python3
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from cue_sfda.config import load_config, validate_config  # noqa: E402
from cue_sfda.data import load_split  # noqa: E402
from cue_sfda.engine.otsu_ema_self_training import run_otsu_ema_self_training  # noqa: E402
from cue_sfda.modeling import build_runtime  # noqa: E402
from cue_sfda.utils import configure_logging, seed_everything  # noqa: E402


def _resolve(root: Path, value: str | Path) -> str:
    path = Path(value).expanduser()
    return str(path.resolve() if path.is_absolute() else (root / path).resolve())


def main() -> None:
    parser = argparse.ArgumentParser(description="P3a/P3b fixed Otsu EMA self-training")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--gt-path", type=Path, required=True)
    parser.add_argument("--gpu-id", type=int)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--prompt-cache", type=Path)
    args = parser.parse_args()
    config = load_config(args.config)
    if args.gpu_id is not None:
        config["experiment"]["gpu_id"] = int(args.gpu_id)
    if args.output_dir is not None:
        config["experiment"]["output_dir"] = str(args.output_dir)
    validate_config(config)
    config["experiment"]["output_dir"] = _resolve(
        ROOT, config["experiment"]["output_dir"]
    )
    settings = config["otsu_self_training"]
    for key in (
        "source_probability_dir", "pixel_pe_cache_dir", "p0_partition_scores_csv"
    ):
        if settings.get(key):
            settings[key] = _resolve(ROOT, settings[key])
    recovery = config.get("foreground_recovery", {})
    for key in ("shared_feature_dir", "zero_shot_train_metrics_csv", "zero_shot_test_metrics_csv"):
        if recovery.get(key):
            recovery[key] = _resolve(ROOT, recovery[key])

    output_dir = Path(config["experiment"]["output_dir"])
    if config["otsu_self_training"]["variant"] == "M4":
        benchmark_prompt_cache = ROOT / "analysis/p3a_single_augmentation_20261201/benchmark/prompt_cache_fp16"
        if benchmark_prompt_cache.is_dir():
            prompt_cache = output_dir / "prompt_cache"
            prompt_cache.mkdir(parents=True, exist_ok=True)
            for cached_prompt in benchmark_prompt_cache.glob("*.pt"):
                shutil.copy2(cached_prompt, prompt_cache / cached_prompt.name)
    logger = configure_logging(output_dir)
    seed_everything(int(config["experiment"]["seed"]))
    train_cases, test_cases = load_split(
        config["data"]["image_dir"], config["data"]["split_json"]
    )
    runtime = build_runtime(config, args.prompt_cache or output_dir / "prompt_cache")
    run_otsu_ema_self_training(
        config, runtime, train_cases, test_cases, args.gt_path, output_dir, logger
    )


if __name__ == "__main__":
    main()
