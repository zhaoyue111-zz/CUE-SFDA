#!/usr/bin/env python3
"""Real-data one-step smoke for S0–S4 from the immutable P3a checkpoint."""
from __future__ import annotations

import argparse
import json
import shutil
import tempfile
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np
import torch

from cue_sfda.config import load_config
from cue_sfda.data import load_split
from cue_sfda.engine.otsu_ema_self_training import _restore_checkpoint
from cue_sfda.engine.p3a_stage2 import (
    PROMPTS, P3aStage2Experiment, build_s2_visual_masks, prepare_stage2_masks,
)
from cue_sfda.method.foreground_recovery import extract_voxtell_spatial_features
from cue_sfda.modeling import build_runtime, load_prompt_embedding
from cue_sfda.utils import configure_logging, seed_everything


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu-id", type=int, default=1)
    parser.add_argument("--case-id", default="0011024068.nii.gz")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/p3a_stage2_low_confidence/smoke")
    args = parser.parse_args()
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    logger = configure_logging(out)
    cfg = load_config(ROOT / "configs/p3a_stage2_s0.yaml")
    cfg["experiment"]["gpu_id"] = int(args.gpu_id)
    cfg["experiment"]["output_dir"] = str(out)
    train, _ = load_split(cfg["data"]["image_dir"], cfg["data"]["split_json"])
    selected_case = next(case for case in train if case.name == args.case_id)
    partner = next(case for case in train if case.name != args.case_id)
    base = Path(cfg["p3a_stage2"]["supervision_cache_dir"])
    prepare_stage2_masks(cfg, train, cfg["p3a_stage2"]["p3a_mask_dir"], base)
    shared_prompt_cache = ROOT / "analysis/p3a_single_augmentation_20261201/benchmark/prompt_cache_fp16"
    seed_everything(int(cfg["experiment"]["seed"]))
    alt_embeddings = {
        prompt: load_prompt_embedding(cfg, prompt, shared_prompt_cache, torch.device(f"cuda:{args.gpu_id}"))
        for prompt in PROMPTS[1:]
    }
    runtime = build_runtime(cfg, shared_prompt_cache)
    runtime.stage2_prompt_embeddings = alt_embeddings
    base_checkpoint = ROOT / cfg["p3a_stage2"]["base_checkpoint"]
    with tempfile.TemporaryDirectory(prefix="p3a_stage2_smoke_") as temporary:
        temp = Path(temporary)
        feature_dir = temp / "features"
        extract_voxtell_spatial_features(
            runtime, [selected_case], cfg["data"]["patch_size"],
            cfg["train"]["tile_step_size"], feature_dir, base,
            str(Path(cfg["model"]["model_dir"]) / "checkpoint_final.pth"),
        )
        with np.load(base / f"{args.case_id[:-7]}.npz", allow_pickle=False) as z:
            v, r = z["valid"][0].astype(bool), z["reliable"][0].astype(bool)
            uf, ub = z["uf"][0].astype(bool), z["ub"][0].astype(bool)
            s1_fn, s1_fp = z["s1_fn"][0].astype(bool), z["s1_fp"][0].astype(bool)
            s4_support = z["s4_mask"].astype(bool)
            meta = json.loads(str(z["metadata"].item()))
        assert not np.any(r & (uf | ub)) and np.array_equal(v, r | uf | ub)
        assert not np.any((s1_fn | s1_fp) & ~v)
        assert not np.any(s4_support & ~v[None, None])
        s2_dir = temp / "s2_masks"
        s2_rows = build_s2_visual_masks([selected_case], base, feature_dir, s2_dir)
        with np.load(s2_dir / f"{args.case_id[:-7]}.npz", allow_pickle=False) as z:
            fn = z["s2_fn"].astype(bool, copy=False)
            fp = z["s2_fp"].astype(bool, copy=False)
        s2_data = {}
        with np.load(base / f"{args.case_id[:-7]}.npz", allow_pickle=False) as z:
            s2_data = {key: z[key].copy() for key in z.files}
        s2_data.update({"s2_fn": fn, "s2_fp": fp})
        merged_dir = temp / "s2_merged"
        merged_dir.mkdir()
        np.savez_compressed(merged_dir / f"{args.case_id[:-7]}.npz", **s2_data)

        results = []
        for method in ("S0", "S1", "S2", "S3", "S4"):
            config = load_config(ROOT / f"configs/p3a_stage2_{method.lower()}.yaml")
            config["experiment"]["gpu_id"] = int(args.gpu_id)
            config["experiment"]["output_dir"] = str(out / method)
            supervision = merged_dir if method == "S2" else base
            experiment = P3aStage2Experiment(config, runtime, train, logger, method, out / method, supervision)
            _restore_checkpoint(experiment, base_checkpoint)
            if method == "S4":
                experiment._smoke_prompt_index = 0
            torch.cuda.reset_peak_memory_stats(runtime.device)
            metrics = experiment.train_iteration(selected_case, partner)
            grads = [p.grad for p in runtime.trainable_parameters if p.grad is not None]
            grad_finite = bool(grads) and all(bool(torch.isfinite(g).all()) for g in grads)
            grad_norm = float(torch.sqrt(sum((g.float().square().sum() for g in grads))).cpu()) if grads else 0.0
            if not np.isfinite(metrics["loss"]) or metrics["optimizer_step_executed"] != 1 or not grad_finite or grad_norm <= 0:
                raise RuntimeError(f"{method} real-data smoke failed: {metrics}, grad_norm={grad_norm}, finite={grad_finite}")
            if method in {"S1", "S2", "S4"} and metrics["low_patch_voxels"] < 1:
                raise RuntimeError(f"{method} smoke did not use low-confidence supervision: {metrics}")
            row = {"method": method, "case_id": selected_case.name, "partner_case_id": partner.name,
                   **metrics, "gradient_norm": grad_norm, "gradient_finite": grad_finite,
                   "s2_fn_mask_voxels": int(fn.sum()), "s2_fp_mask_voxels": int(fp.sum()),
                   "s2_reference_audit": s2_rows[0]}
            results.append(row)
            logger.info("REAL_SMOKE %s", json.dumps(row, ensure_ascii=False))
            del experiment
        report = {
            "checkpoint": str(base_checkpoint), "checkpoint_iteration": 300,
            "case": selected_case.name, "methods": results,
            "r_u_disjoint": True, "padding_excluded": True,
            "s2_sparse_features": True, "full_training_started": False,
        }
        (out / "smoke_results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        (out / "SMOKE_REPORT.md").write_text(
            "# P3a Stage2 Real Data Smoke\n\n"
            "Each method restored the historical iteration-300 checkpoint and completed one real-data optimizer update. "
            "The smoke checked R/U partitioning, padding exclusion, finite nonzero gradients, and low-confidence supervision. "
            "The full 300-iteration stage-two runs are separate.\n\n```json\n"
            + json.dumps(report, indent=2) + "\n```\n", encoding="utf-8"
        )


if __name__ == "__main__":
    main()
