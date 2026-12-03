import importlib.util
from pathlib import Path

import numpy as np
import torch
from torch import nn

from cue_sfda.engine.otsu_ema_self_training import otsu_threshold
from cue_sfda.engine.p3a_refreshed_supervision import (
    build_n_candidates, fingerprint, n3_supervision, n4_patch_mode, pe300,
    refreshed_patch_mode, refreshed_regions, roi_bounds_to_slicer,
    roi_slicer_to_bounds,
)
from cue_sfda.engine.p3a_stage2 import _directional_soft_bce
from cue_sfda.modeling.lora import LoRALinear, lora_disabled


def test_pe300_matches_historical_entropy_expression():
    rng = np.random.default_rng(7)
    image = rng.uniform(0, 1, (10, 2, 3, 4)).astype(np.float32)
    prompt = rng.uniform(0, 1, (4, 2, 3, 4)).astype(np.float32)
    def h(p):
        p = np.clip(p.astype(np.float32), 1e-6, 1 - 1e-6)
        return -(p * np.log2(p) + (1 - p) * np.log2(1 - p))
    expected = .5 * h(image.mean(0)) + .5 * h(prompt.mean(0))
    assert np.allclose(pe300(image, prompt), expected, atol=1e-7)


def test_otsu_degenerate_cases_and_region_partition():
    assert otsu_threshold(np.array([])) == (None, "empty")
    assert otsu_threshold(np.ones(7)) == (1.0, "constant")
    assert otsu_threshold(np.r_[np.zeros(20), np.ones(20)])[1] == "otsu"
    p = np.linspace(.05, .95, 60, dtype=np.float32).reshape(3, 4, 5)
    pe = np.linspace(0, 1, 60, dtype=np.float32).reshape(p.shape)
    valid = np.ones_like(p, bool); valid[0, 0, 0] = False
    regions = refreshed_regions(p, pe, valid)
    assert np.array_equal(regions["reliable"] | regions["uncertain"], valid)
    assert not np.any(regions["reliable"] & regions["uncertain"])
    assert np.array_equal(regions["uf"] | regions["ub"], regions["uncertain"])
    assert not np.any(regions["uf"] & regions["ub"])
    assert not regions["valid"][0, 0, 0]


def test_constant_pe_uses_historical_otsu_inclusion():
    p = np.array([[[.9, .1], [.9, .1]]], dtype=np.float32)
    regions = refreshed_regions(p, np.full_like(p, .25), np.ones_like(p, bool))
    assert regions["reliable"].all()
    assert not regions["uncertain"].any()


def test_n1_regions_remain_u0_but_candidate_direction_uses_p300():
    # Every voxel gets 3-vote agreement with varied evidence so historical Otsu
    # retains a subset. The test checks direction and mask scope rather than count.
    shape = (2, 3, 4)
    p = np.full(shape, .8, np.float32); p.flat[::2] = .2
    prompts = np.empty((4, *shape), np.float32); prompts[0] = p
    for i, val in enumerate((.55, .7, .9)):
        prompts[i + 1] = val
    prompts[1, :, :, 1::2] = .1; prompts[2, :, :, 1::2] = .2; prompts[3, :, :, 1::2] = .4
    valid = np.ones(shape, bool); valid[0, 0, 1] = False; reliable = np.zeros(shape, bool)
    regions = {"valid": valid, "reliable": reliable, "uncertain": valid, "uf": valid & (p >= .5), "ub": valid & (p < .5)}
    u0 = valid.copy(); u0[0, 0, 0] = False
    c = build_n_candidates(p, prompts, regions, n1_u0=u0)
    assert not (c["n1_fn"] & (p >= .5)).any()
    assert not (c["n1_fp"] & (p < .5)).any()
    assert not (c["n1_fn"] | c["n1_fp"])[0, 0, 0]
    for key, mask in c.items():
        assert not (mask & ~valid).any(), key
    assert not (c["n2_fn"] & (p >= .5)).any()
    assert not (c["n2_fp"] & (p < .5)).any()
    assert np.array_equal(c["n3_a"], c["n2_fn"])
    assert np.array_equal(c["n3_b"], c["n2_fp"])
    assert not (c["n2_fn"] & reliable).any() and not (c["n2_fp"] & reliable).any()


def test_n3_reconstruction_has_disjoint_direction_masks():
    a = np.array([1, 0, 0, 0], bool); b = np.array([0, 1, 0, 0], bool)
    c = np.array([0, 0, 1, 0], bool); d = np.array([0, 0, 0, 1], bool)
    fg, bg = n3_supervision({"n3_a": a, "n3_b": b, "n3_c": c, "n3_d": d})
    assert np.array_equal(fg, [1, 0, 1, 0])
    assert np.array_equal(bg, [0, 1, 0, 1])
    bad = {"n3_a": a, "n3_b": b, "n3_c": a, "n3_d": d}
    try: n3_supervision(bad)
    except ValueError: pass
    else: raise AssertionError("overlapping N3 classes were accepted")


def test_n4_covers_all_patch_gate_combinations():
    assert [n4_patch_mode(h, l) for h, l in ((1, 1), (1, 0), (0, 1), (0, 0))] == ["high+low", "high", "low", "skip"]
    for method in ("N1", "N2", "N3"):
        assert refreshed_patch_mode(method, False, True) == "skip"
        assert refreshed_patch_mode(method, True, False) == "high"


def test_roi_runtime_slices_and_json_integer_bounds_are_distinct():
    runtime=(slice(83,108),slice(0,297),slice(0,376))
    assert roi_slicer_to_bounds(runtime)==[[83,108],[0,297],[0,376]]
    decoded=roi_bounds_to_slicer([[83,108],[0,297],[0,376]])
    assert all(isinstance(x,slice) for x in decoded)
    assert tuple((x.start,x.stop) for x in decoded)==((83,108),(0,297),(0,376))
    try: roi_slicer_to_bounds([[83,108],[0,297],[0,376]])
    except TypeError: pass
    else: raise AssertionError("JSON bounds were treated as runtime slices")


def test_n4_low_only_patch_has_candidate_gradient_without_high_loss():
    logits = nn.Parameter(torch.tensor([0.1, -0.2]))
    optimizer = torch.optim.SGD([logits], lr=0.1)
    before = logits.detach().clone()
    probability = torch.sigmoid(logits).reshape(1, 1, 1, 1, 2)
    fg = torch.tensor([[[[[True, False]]]]]); bg = ~fg
    assert n4_patch_mode(False, True) == "low"
    loss = _directional_soft_bce(probability, fg.float(), fg, torch.zeros_like(bg))
    loss.backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all() and logits.grad.abs().sum() > 0
    optimizer.step()
    assert not torch.equal(before, logits.detach())


def test_empty_refreshed_low_directions_are_finite_zero():
    logits = torch.zeros(4, requires_grad=True)
    probability = torch.sigmoid(logits).reshape(1, 1, 1, 1, 4)
    empty = torch.zeros_like(probability, dtype=torch.bool)
    loss = _directional_soft_bce(probability, empty.float(), empty, empty)
    assert loss.item() == 0 and torch.isfinite(loss)
    loss.backward()
    assert logits.grad is not None and torch.count_nonzero(logits.grad) == 0


def test_lora_context_default_disables_and_explicit_p3a_keeps_adaptation():
    spec = importlib.util.spec_from_file_location("image_benchmark", Path(__file__).parents[1] / "scripts/run_image_level_benchmark.py")
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    model = nn.Sequential(LoRALinear(nn.Linear(2, 2, bias=False), rank=1, alpha=1)).eval()
    with torch.no_grad(): model[0].lora_B.fill_(1)
    x = torch.ones(1, 2)
    adapted = model(x)
    with module.prediction_lora_context(model): source = model(x)
    with module.prediction_lora_context(model, disable_lora=False): restored = model(x)
    assert not torch.allclose(adapted, source)
    assert torch.equal(adapted, restored)


def test_fingerprint_is_stable_and_sensitive():
    assert fingerprint({"x": 1, "y": 2}) == fingerprint({"y": 2, "x": 1})
    assert fingerprint({"x": 1}) != fingerprint({"x": 2})

