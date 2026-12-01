#!/usr/bin/env python3
"""Build frozen-source Dynamic-hard cache plus raw views and N1/N2 targets."""
from pathlib import Path
import argparse
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cue_sfda.config import load_config
from cue_sfda.data import load_split
from cue_sfda.method.augmentations import StrongViewGenerator
from cue_sfda.method.dynamic_hard import DynamicHardCacheBuilder
from cue_sfda.modeling import build_runtime, load_prompt_embedding
from cue_sfda.utils import configure_logging, seed_everything


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--gpu-id", type=int, default=1)
    args = parser.parse_args()
    config = load_config(args.config)
    config["experiment"]["gpu_id"] = args.gpu_id
    out = Path(config["experiment"]["output_dir"]).resolve()
    logger = configure_logging(out)
    seed_everything(int(config["experiment"]["seed"]))
    cases, _ = load_split(config["data"]["image_dir"], config["data"]["split_json"])
    runtime = build_runtime(config, out / "prompt_cache")
    from cue_sfda.data import TargetVolumeStore
    store = TargetVolumeStore(tuple(config["data"]["patch_size"]))
    prompts = {p: load_prompt_embedding(config, p, out / "prompt_cache", runtime.device) for p in config["dynamic_hard"]["prompts"]}
    builder = DynamicHardCacheBuilder(config, runtime, store, StrongViewGenerator(config["method"], int(config["experiment"]["seed"]) + 10000), prompts, logger)
    builder.disable_lora = True
    builder.build(cases, builder_cache(config), 0, "frozen_source")
    logger.info("Frozen source cross-modal cache complete: cases=%d", len(cases))


def builder_cache(config):
    from cue_sfda.method.dynamic_hard import DynamicHardCache
    return DynamicHardCache(config["dynamic_hard"]["cache_dir"])


if __name__ == "__main__":
    main()
