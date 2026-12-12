#!/usr/bin/env python3
"""One real N1 update and Train-only metric pass for C0 and C1 cache paths."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch
from cue_sfda.config import load_config
from cue_sfda.data import load_split
from cue_sfda.engine.p3a_stage2 import P3aStage2Experiment, _restore_checkpoint
from cue_sfda.evaluation import evaluate
from cue_sfda.modeling import build_runtime
from cue_sfda.utils import configure_logging, seed_everything
from cue_sfda.engine.p3a_refreshed_supervision import sha256_file


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpus", nargs=2, type=int, default=[0, 1])
    args = ap.parse_args()
    root = ROOT / "outputs/101_44_fair_rerun/smoke"
    root.mkdir(parents=True, exist_ok=True)
    results = []
    for (name, config_name), gpu in zip((("C0", "C0_N1_PE_REPRO.yaml"), ("C1", "C1_NEW_PIXEL_N1.yaml")), args.gpus):
        cfg_path = ROOT / "configs/101_44_fair_rerun" / config_name
        cfg = load_config(cfg_path)
        cfg["experiment"]["gpu_id"] = gpu
        cfg["experiment"]["seed"] = 42
        seed_everything(42)
        train, test = load_split(cfg["data"]["image_dir"], cfg["data"]["split_json"])
        if len(train) != 101 or len(test) != 44:
            raise RuntimeError(f"Bad fixed split: {len(train)}/{len(test)}")
        case, partner = sorted(train, key=lambda c: c.name)[:2]
        logger = configure_logging(root / name)
        cache = ROOT / "analysis/p3a_single_augmentation_20261201/benchmark/prompt_cache_fp16"
        runtime = build_runtime(cfg, cache)
        experiment = P3aStage2Experiment(cfg, runtime, train, logger, "N1", root / name, cfg["p3a_stage2"]["supervision_cache_dir"])
        base = Path(cfg["p3a_stage2"]["base_checkpoint"])
        _restore_checkpoint(experiment, base)
        update = experiment.train_iteration(case, partner)
        if not update["optimizer_step_executed"] or not torch.isfinite(torch.tensor(update["loss"])):
            raise RuntimeError(f"{name} smoke update did not produce a finite optimizer step: {update}")
        # The metric path is run only on one Train101 case; Test44 is never opened by smoke.
        metrics = evaluate(cfg, runtime, [case], cfg["p3a_stage2"]["gt_path"], root / name / "metric_train_case", logger, save_predictions=False)
        result = {"experiment": name, "gpu_id": gpu, "case_id": case.name, "partner_case_id": partner.name,
                  "source_checkpoint": str(base), "source_checkpoint_sha256": sha256_file(base),
                  "optimizer_step_executed": update["optimizer_step_executed"], "loss": update["loss"],
                  "low_candidate_voxels": update["low_patch_voxels"], "train_case_metrics": metrics}
        results.append(result)
        del experiment, runtime
        torch.cuda.empty_cache()
    payload = {"status": "passed", "test44_accessed": False, "results": results}
    (root / "smoke_results.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
