#!/usr/bin/env python3
"""Rebuild fixed R0/U0 and N1 supervision inside the current experiment."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cue_sfda.config import load_config
from cue_sfda.data import load_split
from cue_sfda.engine.p3a_stage2 import prepare_stage2_masks


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    cfg = load_config(args.config)
    train, _ = load_split(cfg["data"]["image_dir"], cfg["data"]["split_json"])
    if len(train) != 101:
        raise ValueError("Expected Train101")
    prepare_stage2_masks(cfg, train, cfg["p3a_stage2"]["p3a_mask_dir"],
                         cfg["p3a_stage2"]["supervision_cache_dir"])


if __name__ == "__main__":
    main()
