#!/usr/bin/env python3
"""Small CPU-only checks for the fixed paired-loss and skip contracts."""
from __future__ import annotations

import ast
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from cue_sfda.engine.paired_training import (  # noqa: E402
    PAIR_METHODS,
    eligible_prompt_indices,
    pair_loss,
    recovery_loss,
    supported_core,
)


def check() -> dict:
    checks = {}
    weak = torch.full((1, 8), -0.1, dtype=torch.float32, requires_grad=True)
    control = torch.zeros((1, 8), dtype=torch.float32, requires_grad=True)
    raw_s1 = torch.tensor([1.0])
    raw_s0 = torch.tensor([0.0])
    raw_sa = torch.tensor([-0.1])
    base_loss, base_details = pair_loss(weak, control, raw_s1, raw_s0, raw_sa)
    base_loss.backward()
    if not torch.isfinite(weak.grad).all() or not torch.isfinite(control.grad).all():
        raise AssertionError("paired loss did not produce finite gradients")
    checks["pair_gradient_finite"] = True

    _, shifted_details = pair_loss(weak.detach() + 0.25, control.detach() + 0.25,
                                   raw_s1, raw_s0, raw_sa)
    if not np.isclose(base_details["hinge_mean"], shifted_details["hinge_mean"], atol=1e-7):
        raise AssertionError("a shared additive shift changed the paired difference term")
    checks["common_shift_does_not_improve_difference"] = True

    _, lowered_details = pair_loss(weak.detach(), control.detach() - 0.1,
                                   raw_s1, raw_s0, raw_sa)
    lowered_loss, _ = pair_loss(weak.detach(), control.detach() - 0.1,
                                raw_s1, raw_s0, raw_sa)
    if lowered_details["control_anchor_mean"] <= base_details["control_anchor_mean"] or lowered_loss <= base_loss.detach():
        raise AssertionError("lowering a zero-drift control reduced the anchored pair loss")
    checks["lowering_zero_drift_control_cannot_reduce_pair_loss"] = True

    recovery_logits = torch.full((2, 8), -1.0, requires_grad=True)
    recovery_target = torch.full((2, 8), 0.8)
    rec = recovery_loss(recovery_logits, recovery_target)
    rec.backward()
    if not torch.isfinite(rec) or recovery_logits.grad is None or not torch.isfinite(recovery_logits.grad).all():
        raise AssertionError("weak-image recovery loss did not produce finite gradients")
    checks["recovery_gradient_finite"] = True

    if eligible_prompt_indices(np.ones(4), np.zeros(4), np.zeros(4)):
        raise AssertionError("equal weak/control scores should skip the region")
    checks["ineligible_prompts_skip"] = True

    shape = (8, 8, 8)
    original = np.zeros(shape, dtype=np.float32)
    original[3:5, 3:5, 3:5] = 0.9
    prompt_views = np.broadcast_to(original, (4, *shape)).copy()
    image_views = np.broadcast_to(original, (10, *shape)).copy()
    reliable = np.zeros(shape, dtype=bool)
    reliable[3:5, 3:5, 3:5] = True
    if len(supported_core(original, prompt_views, image_views, reliable)) != 1:
        raise AssertionError("supported raw core was not retained")
    if supported_core(original, prompt_views, image_views, np.zeros(shape, dtype=bool)):
        raise AssertionError("unsupported raw core was not skipped")
    checks["core_support_and_skip"] = True

    if "DWI_J" in PAIR_METHODS:
        raise AssertionError("J must run the common Joint path without paired auxiliary work")
    training_source = (ROOT / "src/cue_sfda/engine/local_dice_training.py").read_text(encoding="utf-8")
    launcher_source = (ROOT / "scripts/voxtell_dual/train_group.py").read_text(encoding="utf-8")
    if "paired_visit_counts" not in launcher_source or "paired_visit_counts" not in training_source:
        raise AssertionError("paired visit rotation is not represented in the resumable checkpoint path")
    if 'self.night_variant in PAIR_METHODS' not in training_source:
        raise AssertionError("paired work is not gated away from DWI_J")
    checks["joint_path_is_unpaired_and_rotation_is_resumable"] = True

    asset_source = (ROOT / "scripts/voxtell_dual/assets.py").read_text(encoding="utf-8")
    paired_builder = asset_source.split("def build_paired_assets(", 1)[1].split(
        "def _build_training_assets_locked(", 1
    )[0]
    if "tumor_gt_dir" in paired_builder or "liver_gt_dir" in paired_builder or '"gt_path"' in paired_builder:
        raise AssertionError("paired training asset construction references a validation label path")
    checks["paired_asset_builder_has_no_validation_gt_path"] = True

    for relative in (
        "scripts/voxtell_dual/assets.py",
        "scripts/voxtell_dual/train_group.py",
        "scripts/voxtell_dual/run_suite.py",
        "scripts/voxtell_dual/archive_dwi_source.py",
        "scripts/voxtell_dual/evaluate_group_best.py",
        "scripts/voxtell_dual/report_pair.py",
    ):
        source = (ROOT / relative).read_text(encoding="utf-8")
        tree = ast.parse(source, filename=relative)
        if tree is None:
            raise AssertionError(f"could not parse {relative}")
    checks["entrypoint_ast_parse"] = True
    return checks


if __name__ == "__main__":
    print(json.dumps(check(), sort_keys=True))
