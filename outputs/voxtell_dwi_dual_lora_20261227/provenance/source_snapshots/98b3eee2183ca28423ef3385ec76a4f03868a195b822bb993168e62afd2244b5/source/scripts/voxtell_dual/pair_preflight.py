#!/usr/bin/env python3
"""CPU-only contract checks for the DWI same-location scheduler protocol."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def preflight(config_path: Path, gpu0: int, gpu1: int) -> dict:
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    run_root = Path(config["experiment"]["run_root"]).expanduser()
    if not run_root.is_absolute():
        run_root = ROOT / run_root
    run_root = run_root.resolve()
    legacy_config_path = ROOT / "configs/voxtell_dual/base.yaml"
    legacy_config = yaml.safe_load(legacy_config_path.read_text(encoding="utf-8"))
    legacy_root = Path(legacy_config["experiment"]["run_root"]).expanduser()
    if not legacy_root.is_absolute():
        legacy_root = ROOT / legacy_root
    if run_root == legacy_root.resolve():
        raise ValueError("DWI pair run root must be separate from the existing MLMP suite")
    if int(gpu0) == int(gpu1):
        raise ValueError("DWI paired groups require two distinct physical GPUs")
    if config["experiment"]["seed"] != 42 or config["experiment"]["max_steps"] != 600:
        raise ValueError("DWI pair protocol must use seed 42 and a 600-iteration ceiling")
    expected_steps = [0, 5, 10, 20, 30, *range(60, 601, 30)]
    if list(config["experiment"]["validation_steps"]) != expected_steps:
        raise ValueError("DWI pair validation schedule differs from the task contract")
    if config["prompts"]["hcc"] != ["liver cancer", "liver tumor", "HCC", "hepatocellular carcinoma"]:
        raise ValueError("DWI pair prompt order differs from the task contract")
    if (config["method"]["foreground_kernel"] != 1 or config["method"]["background_kernel"] != 5 or
            config["method"]["reliability_image_weight"] != 0.2 or
            config["method"]["reliability_prompt_weight"] != 0.8 or
            config["method"]["reliability_cross_weight"] != 0.0 or
            config["method"]["quality_image_weight"] != 0.8 or
            config["method"]["quality_prompt_weight"] != 0.2):
        raise ValueError("DWI pair Local Dice or case-quality constants differ from the task contract")
    paired = config["paired_training"]
    if list(paired["alpha_candidates"]) != [0.75, 0.5, 0.25]:
        raise ValueError("DWI pair alpha candidates must stay fixed at 0.75, 0.5, 0.25")
    train = config["data"]
    split_path = Path(train["split_json"]).expanduser().resolve()
    split = json.loads(split_path.read_text(encoding="utf-8"))
    train_ids = split.get("train_cases", split.get("train", []))
    validation_ids = split.get("test_cases", split.get("test", []))
    if len(train_ids) != 101 or len(validation_ids) != 44:
        raise ValueError(f"DWI pair protocol requires Train101/Validation44; got {len(train_ids)}/{len(validation_ids)}")
    image_root = Path(train["image_dir"]).expanduser().resolve()
    missing = [name for name in [*train_ids, *validation_ids] if not (image_root / Path(name).name).is_file()]
    if missing:
        raise FileNotFoundError(f"Split references {len(missing)} missing DWI images: {missing[:5]}")
    model_dir = Path(config["model"]["model_dir"]).expanduser().resolve()
    raw_checkpoint = model_dir / "checkpoint_final.pth"
    if raw_checkpoint.is_symlink() or not raw_checkpoint.is_file():
        raise FileNotFoundError(f"Raw VoxTell checkpoint missing or unsafe: {raw_checkpoint}")
    external_model = Path(config["model"]["voxtell_root"]).expanduser().resolve()
    if not (external_model / "voxtell" / "model" / "voxtell_model.py").is_file():
        raise FileNotFoundError(f"VoxTell source tree is missing: {external_model}")
    dirs = {group: (run_root / "experiments" / group / "attempt-001").resolve()
            for group in ("DWI_J", "DWI_R", "DWI_P")}
    if len(set(dirs.values())) != 3:
        raise ValueError("DWI groups must resolve to three independent LAB_DIRs")
    if any(path == run_root or run_root not in path.parents for path in dirs.values()):
        raise ValueError("DWI LAB_DIR escaped the new run root")
    return {
        "status": "passed", "protocol": "same-location-raw-reference-pairs-v1",
        "run_root": str(run_root), "lab_dirs": {key: str(value) for key, value in dirs.items()},
        "physical_gpus": [int(gpu0), int(gpu1)], "seed": 42,
        "train_cases": 101, "validation_cases": 44, "raw_checkpoint_sha256": sha256(raw_checkpoint),
        "split_sha256": sha256(split_path), "validation_steps": expected_steps,
        "gt_accessed": False,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "configs/voxtell_dual/dwi_same_location.yaml")
    parser.add_argument("--gpu0", type=int, default=0)
    parser.add_argument("--gpu1", type=int, default=1)
    args = parser.parse_args()
    print(json.dumps(preflight(args.config.resolve(), args.gpu0, args.gpu1), sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
