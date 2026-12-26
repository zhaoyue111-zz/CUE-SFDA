#!/usr/bin/env python3
"""Fast CPU checks for the fixed VoxTell MLMP math and spatial helpers."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts/voxtell_dual"))
from cue_sfda.engine.local_dice_mechanisms import (
    cross_prompt_teacher, interval_bernoulli_kl, interval_bernoulli_kl_from_log_probs,
    interval_slack, match_candidate_regions, protected_style_intervention,
    region_frontier_loss,
)
from evidence import shifted_grid


def run():
    results = {}

    p = torch.tensor([[[[[.5]]]]], requires_grad=True)
    zero = interval_bernoulli_kl(p, torch.tensor([[[[[.1]]]]]),
                                 torch.tensor([[[[[.9]]]]]), torch.ones_like(p, dtype=torch.bool))
    zero.backward()
    assert float(zero.detach()) == 0 and float(p.grad.abs().max()) == 0
    results["interval_inside_exact_zero"] = True

    for logit, lower, upper, expected_sign in ((80.0, 0.0, .2, 1), (-80.0, .8, 1.0, -1)):
        x = torch.tensor([logit], dtype=torch.float32, requires_grad=True)
        prob = torch.sigmoid(x)
        target = torch.minimum(torch.maximum(prob.detach(), torch.tensor([lower])), torch.tensor([upper]))
        loss = interval_bernoulli_kl_from_log_probs(target, torch.nn.functional.logsigmoid(x),
                                                    torch.nn.functional.logsigmoid(-x))
        loss.backward()
        assert torch.isfinite(loss) and torch.isfinite(x.grad).all() and float(x.grad[0]) * expected_sign > 0
    results["interval_extreme_stable_direction"] = True

    logits = torch.tensor([0.0, -1.0, 2.0], requires_grad=True)
    pred = torch.sigmoid(logits)
    lower_qhigh = interval_slack(.9, torch.full_like(pred, .8))
    lower_qlow = interval_slack(.1, torch.full_like(pred, .8))
    lower_rhigh = interval_slack(.9, torch.full_like(pred, .8))
    lower_rlow = interval_slack(.9, torch.full_like(pred, .1))
    assert torch.all(lower_qlow >= lower_qhigh) and torch.all(lower_rlow >= lower_rhigh)
    results["interval_relaxation_monotone"] = True

    prompts = torch.zeros((1, 4, 1, 1, 2), requires_grad=True)
    with torch.no_grad(): prompts[:, 0] = .1; prompts[:, 1] = .9; prompts[:, 2] = .3; prompts[:, 3] = .5
    teacher_a = cross_prompt_teacher(prompts, 1, .4)
    with torch.no_grad(): prompts[:, 1] = .01
    teacher_b = cross_prompt_teacher(prompts, 1, .4)
    assert torch.equal(teacher_a, teacher_b) and not teacher_a.requires_grad
    results["cross_prompt_exclusion_and_detach"] = True

    prompt_views = np.zeros((4, 8, 8, 8), np.float32)
    image_views = np.zeros((10, 8, 8, 8), np.float32)
    prompt_views[0, 1:3, 1:3, 1:3] = 1  # standard anchor
    prompt_views[1, 1:3, 1:3, 1:3] = 1
    prompt_views[2, 6, 6, 6] = 1       # small view-only candidate
    image_views[0, 6, 6, 6] = 1
    ids_a, matches_a = match_candidate_regions(prompt_views, image_views)
    ids_b, matches_b = match_candidate_regions(prompt_views, image_views)
    assert np.array_equal(ids_a, ids_b) and matches_a == matches_b
    assert len(matches_a) >= 2 and int((ids_a == 2).sum()) == 1
    assert matches_a[1].prompt_support >= 1 and matches_a[1].image_support >= 1
    results["region_ids_deterministic_small_alt_only_retained"] = True

    student = torch.full((1, 1, 1, 2, 2), .5, requires_grad=True)
    frozen = torch.full((4, 1, 1, 2, 2), .5)
    region = torch.ones((1, 1, 1, 2, 2), dtype=torch.bool)
    loss = region_frontier_loss(student, frozen, region, region, slack=.1)
    loss.backward()
    assert float(loss.detach()) == 0 and float(student.grad.abs().max()) == 0
    results["region_in_interval_zero_gradient"] = True

    image = np.zeros((5, 5, 5), dtype=np.float32)
    valid = np.ones_like(image, dtype=bool)
    protected = np.zeros_like(valid); protected[2, 2, 2] = True
    changed, _ = protected_style_intervention(image, valid, protected,
                                               spacing=(2.0, 1.0, 1.0), scale=1.1,
                                               offset=.1, radius_mm=1.0, transition_mm=0.0)
    assert changed[3, 2, 2] != image[3, 2, 2] and changed[2, 3, 2] == image[2, 3, 2]
    results["millimeter_spacing_guard"] = True

    base, shifted, offsets = shifted_grid((288, 288, 288), (192, 192, 192), .5)
    assert len(base) == len(set(base)) and len(shifted) == len(set(shifted))
    assert set(base).isdisjoint(shifted) and offsets == [48, 48, 48]
    assert all(all(0 <= start <= 96 for start in item) for item in shifted)
    results["shifted_grid_unique_and_bounded"] = True

    fw = torch.randn(1, 3, 2, 3, 4); fa = torch.randn_like(fw)
    ww = torch.randn(1, 3); wa = torch.randn_like(ww)
    delta = torch.einsum("bcdhw,bc->bdhw", fa, wa) - torch.einsum("bcdhw,bc->bdhw", fw, ww)
    terms = (torch.einsum("bcdhw,bc->bdhw", fa - fw, ww),
             torch.einsum("bcdhw,bc->bdhw", fw, wa - ww),
             torch.einsum("bcdhw,bc->bdhw", fa - fw, wa - ww))
    assert torch.allclose(delta.float(), sum(item.float() for item in terms), atol=2e-6, rtol=0)
    results["d5_three_term_identity"] = True

    return results


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, sort_keys=True))
