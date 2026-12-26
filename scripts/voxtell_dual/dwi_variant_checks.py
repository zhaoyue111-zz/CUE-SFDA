#!/usr/bin/env python3
"""Small CPU checks for DWI_Anchor and DWI_Near contracts."""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts/voxtell_dual"))

from cue_sfda.engine.dwi_variant_training import (  # noqa: E402
    NEAR_CACHE_SCHEMA, NearWeakCache, anchor_control_loss,
    choose_near_alpha, dwi_variant_pair_component, sha256,
)
from cue_sfda.engine.paired_training import pair_loss, recovery_loss  # noqa: E402
from dwi_topk_analysis import choose_topk  # noqa: E402


def check() -> dict:
    checks = {}
    calls = []
    def improving_score(alpha: float) -> float:
        calls.append(alpha)
        return alpha - 0.8
    selected = choose_near_alpha(0.5, -1.0, 1.0, -0.3, improving_score)
    assert len(calls) == 5 and len(selected["candidates"]) == 6
    assert selected["score"] > -0.3 and -1.0 < selected["score"] <= 0.0
    checks["near_runs_exactly_five_bisection_probes"] = True

    unchanged = choose_near_alpha(0.5, -1.0, 1.0, -0.1, lambda _a: -0.2)
    assert unchanged["alpha"] == 0.5 and not unchanged["changed"]
    checks["near_keeps_original_when_no_candidate_improves"] = True

    tied = choose_near_alpha(0.5, -1.0, 1.0, -0.5, lambda _a: -0.5)
    assert tied["alpha"] == 0.5
    checks["near_tie_does_not_replace_original_without_improvement"] = True

    # When Near is forced to the original a and s(a), its loss and gradients
    # must be bitwise the same formula as P's pair term.
    weak_a = torch.tensor([[-0.12, 0.08, -0.2, 0.01]], requires_grad=True)
    ctrl_a = torch.tensor([[0.02, -0.04, 0.0, 0.06]], requires_grad=True)
    weak_b = weak_a.detach().clone().requires_grad_(True)
    ctrl_b = ctrl_a.detach().clone().requires_grad_(True)
    refs = (torch.tensor([0.9]), torch.tensor([-0.1]), torch.tensor([-0.3]))
    loss_p, _ = pair_loss(weak_a, ctrl_a, *refs)
    loss_near, _ = dwi_variant_pair_component("DWI_Near", weak_b, ctrl_b, *refs)
    loss_p.backward(); loss_near.backward()
    assert torch.equal(loss_p.detach(), loss_near.detach())
    assert torch.equal(weak_a.grad, weak_b.grad) and torch.equal(ctrl_a.grad, ctrl_b.grad)
    checks["near_forced_old_strength_matches_p_loss_and_gradients"] = True

    raw_s0 = torch.tensor([-0.25, 0.4])
    control = torch.tensor([[-0.15, -0.35], [0.2, 0.6]], requires_grad=True)
    anchor, details = anchor_control_loss(control, raw_s0)
    # g0 is [0,0], so its absolute drift penalty is exactly zero.
    assert torch.equal(anchor.detach(), torch.tensor(0.0))
    assert details["g_control_abs_mean"] == 0.0
    checks["anchor_is_zero_at_raw_control_response"] = True

    weak = torch.zeros((1, 3), requires_grad=True)
    ctrl = torch.full((1, 3), 0.2, requires_grad=True)
    anchor, _ = dwi_variant_pair_component("DWI_Anchor", weak, ctrl,
                                           torch.tensor([1.0]), torch.tensor([0.0]),
                                           torch.tensor([-0.2]))
    anchor.backward()
    assert weak.grad is None
    assert torch.all(ctrl.grad > 0)
    checks["anchor_penalizes_control_drift_without_weak_branch_gradient"] = True

    # With the anchor coefficient disabled, Anchor reduces exactly to R's
    # weak-image recovery objective and contributes no control gradient.
    logits_a = torch.tensor([[-0.1, 0.2, 0.4]], requires_grad=True)
    logits_r = logits_a.detach().clone().requires_grad_(True)
    control_a = torch.tensor([[0.3, -0.2, 0.1]], requires_grad=True)
    target = torch.tensor([[0.7, 0.2, 0.9]])
    rec_a = recovery_loss(logits_a, target)
    rec_r = recovery_loss(logits_r, target)
    zero_anchor, _ = anchor_control_loss(control_a, torch.tensor([0.5]), weight=0.0)
    (rec_a + zero_anchor).backward(); rec_r.backward()
    assert torch.equal(rec_a.detach() + zero_anchor.detach(), rec_r.detach())
    assert torch.equal(logits_a.grad, logits_r.grad) and control_a.grad is not None
    assert torch.equal(control_a.grad, torch.zeros_like(control_a.grad))
    checks["anchor_without_anchor_term_matches_r_loss_and_gradient"] = True

    with tempfile.TemporaryDirectory(prefix="dwi-near-contract-") as temp:
        cache = Path(temp)
        case_dir = cache / "cases"
        case_dir.mkdir()
        case_path = case_dir / "case-a.json"
        case_payload = {"case_id": "case-a.nii.gz", "gt_used": False,
                        "samples": [{"sample_id": 0, "prompt_selections": {
                            "0": {"alpha": 0.6, "score": -0.1, "s0": -1.0,
                                  "s1": 1.0, "margin": 0.55}}}]}
        case_path.write_text(json.dumps(case_payload), encoding="utf-8")
        manifest = {"schema": NEAR_CACHE_SCHEMA, "status": "ready", "gt_used": False,
                    "pair_manifest_sha256": "pair-hash", "source_model_identity": "model-hash",
                    "split_sha256": "split-hash", "prompts": ["p0"],
                    "builder_code_hashes": {
                        "scripts/voxtell_dual/dwi_near_assets.py": sha256(ROOT / "scripts/voxtell_dual/dwi_near_assets.py"),
                        "src/cue_sfda/engine/dwi_variant_training.py": sha256(ROOT / "src/cue_sfda/engine/dwi_variant_training.py"),
                    },
                    "cases": {"case-a.nii.gz": {"sample_count": 1, "sha256": sha256(case_path)}}}
        (cache / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        near = NearWeakCache(cache, pair_manifest_sha256="pair-hash",
                             source_model_identity="model-hash", split_sha256="split-hash",
                             prompts=["p0"])
        chosen = near.selection("case-a.nii.gz", 0, (0,))
        assert chosen[0]["alpha"] == 0.6 and chosen[0]["margin"] == 0.55
        try:
            NearWeakCache(cache, pair_manifest_sha256="wrong", source_model_identity="model-hash",
                          split_sha256="split-hash", prompts=["p0"])
        except ValueError:
            pass
        else:
            raise AssertionError("mismatched original pair cache hash was accepted")
    checks["near_cache_hash_binding_and_prompt_lookup"] = True

    probability = torch.tensor([0.5, 0.5, 0.9, 0.4]).numpy()
    valid = torch.tensor([True, True, True, True]).numpy()
    selected, tie = choose_topk(probability, valid, 2)
    assert selected.tolist() == [True, False, True, False]
    assert tie["cutoff_ties"] == 2 and tie["selected_cutoff_ties"] == 1
    checks["p_best_volume_topk_uses_fixed_flat_index_ties"] = True

    training_source = (ROOT / "src/cue_sfda/engine/local_dice_training.py").read_text(encoding="utf-8")
    builder_source = (ROOT / "scripts/voxtell_dual/dwi_near_assets.py").read_text(encoding="utf-8")
    if "_backward_paired_auxiliary(" not in training_source:
        raise AssertionError("main replay or label-free Near preprocessing contract is missing")
    if any(token in builder_source for token in ("tumor_gt_dir", "liver_gt_dir", "read_seg(")):
        raise AssertionError("Near preprocessing has a Validation44/GT access path")
    checks["main_branch_stays_single_and_near_cache_is_label_free"] = True
    return checks


if __name__ == "__main__":
    print(json.dumps(check(), sort_keys=True))
