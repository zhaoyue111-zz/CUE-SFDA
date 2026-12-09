#!/usr/bin/env python3
"""Create Stage2 N1 ablation configs tied to one protected P3a checkpoint."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage1-experiment", type=Path, required=True)
    parser.add_argument("--base-config", type=Path, default=ROOT / "configs/p3a_stage2_n1.yaml")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "configs/liver_n1/protected_stage2")
    args = parser.parse_args()
    exp = args.stage1_experiment.expanduser().resolve()
    checkpoint = exp / "checkpoints/best.pt"
    resolved = exp / "resolved_config.json"
    if not checkpoint.is_file() or not resolved.is_file():
        raise FileNotFoundError(f"Protected P3a best checkpoint/config missing under {exp}")
    stage1 = json.loads(resolved.read_text())
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    iteration = int(payload.get("iteration", -1))
    if iteration < 0 or not payload.get("student_lora_state"):
        raise ValueError("Protected Stage1 best checkpoint lacks an iteration or student LoRA")
    base = yaml.safe_load(args.base_config.read_text(encoding="utf-8"))
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    variants = {
        "fp_only": ("fp_only", 1.0, 2),
        "fn_only": ("fn_only", 1.0, 2),
        "both": ("both", 1.0, 2),
        "fn_weight_0_5": ("both", 0.5, 2),
        "strict_fn_agreement": ("both", 1.0, 3),
    }
    for name, (direction, fn_weight, agreement) in variants.items():
        cfg = json.loads(json.dumps(base))
        # Keep the selected P3a model/prompt/data and optimizer settings.
        for key in ("data", "model", "train", "evaluation", "method", "ema_self_training", "otsu_self_training", "liver_n1"):
            if key in stage1:
                cfg[key] = stage1[key]
        cfg["p3a_stage2"]["base_checkpoint"] = str(checkpoint)
        # The protected Stage1 runs segment the liver-organ mask.  The generic
        # historical N1 config points at the tumor-label directory, so carry
        # Stage1's evaluation label path forward to keep Stage2 metrics and
        # internal-validation selection on the same target.
        liver_gt = stage1.get("liver_n1", {}).get("gt_path")
        if not liver_gt:
            raise ValueError("Protected Stage1 config is missing liver_n1.gt_path")
        cfg["p3a_stage2"]["gt_path"] = str(liver_gt)
        cfg["p3a_stage2"]["refreshed_view_cache_dir"] = str(ROOT / "analysis/liver_n1_protected/stage2_views" / exp.name)
        cfg["p3a_stage2"]["refreshed_candidate_dir"] = str(ROOT / "analysis/liver_n1_protected/stage2_candidates" / f"{exp.name}_fnvote{agreement}")
        cfg["p3a_stage2"]["fixed_partition_csv"] = str(ROOT / "analysis/liver_n1/source_views/high_low_partition.csv")
        cfg["p3a_stage2"]["low_supervision_direction"] = direction
        cfg["p3a_stage2"]["fn_loss_weight"] = fn_weight
        cfg["liver_n1_protected"] = stage1.get("liver_n1_protected", {})
        cfg["liver_n1_protected"]["enabled"] = True
        cfg["liver_n1_protected"]["phase"] = f"stage2_{name}"
        cfg["liver_n1_protected"]["partition_csv"] = str(ROOT / "analysis/liver_n1/source_views/high_low_partition.csv")
        cfg["experiment"]["output_dir"] = str(ROOT / "outputs/liver_n1_protected/stage2" / name)
        cfg["train"]["early_stopping_patience"] = 5
        path = output_dir / f"{name}.yaml"
        path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
        print(f"{name}: config={path} checkpoint={checkpoint} iteration={iteration} fn_agreement={agreement}")


if __name__ == "__main__":
    main()
