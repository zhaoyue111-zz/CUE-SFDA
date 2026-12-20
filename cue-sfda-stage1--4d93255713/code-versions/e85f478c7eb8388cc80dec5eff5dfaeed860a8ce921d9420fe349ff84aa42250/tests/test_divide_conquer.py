from pathlib import Path
import sys
from types import SimpleNamespace
import pytest
import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/divide_conquer"))
from common import NAMES
import method as M
from protocol import settings, assign
from views import derive
from train import plan
from cue_sfda.modeling.lora import LoRALinear, LoRAMultiheadAttention


def test_projection():
    h = torch.tensor([2.0, 0.0])
    for l, expected in [
        ([-1.0, 4.0], [0.0, 4.0]),
        ([3.0, 4.0], [3.0, 4.0]),
        ([0.0, -1.0], [0.0, -1.0]),
    ]:
        g = torch.tensor(l)
        assert torch.allclose(M.project(h, g, True)[0], torch.tensor(expected))
        assert torch.equal(M.project(h, g, False)[0], g)
        assert torch.equal(M.project(h * 1e-9, g, True)[0], g)
        assert torch.equal(M.project(h * 0, g, True)[0], g)
    for invalid in [float("nan"), float("inf")]:
        with pytest.raises(FloatingPointError):
            M.project(h, h * invalid, True)
    p = nn.Parameter(h.clone())
    opt = torch.optim.AdamW([p])
    assert not M.step(opt, [p], h * 0, 1.0)
    assert torch.equal(p, h)


@pytest.mark.parametrize("key", list(NAMES))
def test_permissions_and_gradients(key):
    s = settings(key)
    w = M.weights(s, 1.0)
    p = torch.tensor([0.8, 0.1, 0.6, 0.7, 0.2, 0.3], requires_grad=True)
    y = torch.tensor([0.9, 0.05, 0.08, 0.8, 0.1, 0.1])
    masks = {
        k: torch.tensor([i in v for i in range(6)])
        for k, v in dict(r=[0, 1, 2], u=[3, 4, 5], fn=[4], fp=[3], protect=[2]).items()
    }
    masks["soft"] = torch.full_like(y, 0.45)
    for low in (True, False):
        terms = M.losses(s, w, low, "normal", p, y, masks)
        grads = M.gradients(terms, [p], 16.0, True)
        assert all(float(g.norm()) > 0 for g in grads.values())
        g = sum(grads.values())
        assert g[0] < 0 and g[1] > 0
        assert bool(g[2] == 0) == (low and s["low_protect"])
        if low or s["high_directions"]:
            assert g[4] < 0 and g[3] > 0 and g[5] == 0
        elif s["high_weak"]:
            assert g[4] < 0 and g[3] > 0 and g[5] < 0
        else:
            assert not g[3:].any()
        assert M.gate(s, low, 7, 0) == "skip"
        assert M.gate(s, low, 8, 0) == "normal"
        assert (M.gate(s, low, 0, 2) == "fn_only") == (key == "gate" and low)
    only = M.losses(settings("gate"), w, True, "fn_only", p, y, masks)
    g = torch.autograd.grad(sum(only.values()), p)[0]
    assert int(g.count_nonzero()) == 1 and g[4] < 0
    masks["fn"].zero_()
    masks["fp"].zero_()
    assert set(M.losses(s, w, True, "normal", p, y, masks)) == {"C"}


def test_schedule():
    for t, expected in [
        (0, (1, 0.02, 0.25, 0)),
        (0.3, (1, 0.044, 0.475, 0.5)),
        (0.5, (1, 0.06, 0.625, 1)),
        (1, (1, 0.1, 1, 1)),
    ]:
        assert list(M.weights(settings("D5"), t).values()) == pytest.approx(expected)


def test_dual_update():
    net = nn.ModuleList(
        [
            LoRALinear(nn.Linear(4, 4), 2, 4),
            LoRAMultiheadAttention(nn.MultiheadAttention(4, 1), 2, 4),
        ]
    )
    shared = [p for p in net.parameters() if p.requires_grad]
    rt = SimpleNamespace(model=net, shared=shared, correction=M.add_correction(net))
    opt = torch.optim.AdamW(net.parameters())
    for low in (False, True, False):
        params = M.activate(rt, low)
        before = {p: p.detach().clone() for p in net.parameters()}
        x = net[0](torch.randn(3, 1, 4))
        v = net[1](x, x, x)[0].sum()
        grad = M.gradients({"v": v}, params, 32, False)["total"]
        assert M.step(opt, params, grad, 1)
        changed = {p for p in net.parameters() if not torch.equal(p, before[p])}
        assert changed and changed <= set(rt.correction if low else rt.shared)


def test_empty_uncertainty():
    meta, x = derive(
        np.zeros((10, 7, 7, 7), "f"),
        np.zeros((4, 7, 7, 7), "f"),
        [5.0, 1.0, 1.0],
        "cpu",
    )
    assert meta["empty"] and meta["all_views_empty"] and meta["quality_score"] == 1
    assert x["r"].all() and not x["fn"].any() and not x["fp"].any()
    rows = [
        dict(case_id=str(i), quality_score=1.0 - i / 200, empty=i == 0)
        for i in range(103)
    ]
    rows[-1].update(quality_score=1.0, empty=True)
    assign(rows)
    assert rows[0]["group"] == rows[-1]["group"] == "low"
    assert sum(r["group"] == "high" for r in rows) == 59
    cases = [SimpleNamespace(name=r["case_id"]) for r in rows[:101]]
    groups = {r["case_id"]: r["group"] for r in rows[:101]}
    draw = lambda k: plan(cases, groups, settings(k))
    assert draw("D3") == draw("pair") == draw("D6")
    assert draw("D0") == draw("D2") == draw("gate") == draw("D5")


@pytest.mark.parametrize("empty", [0, 1, 2, 3])
def test_metrics_match_native(empty):
    from score import metrics
    from cue_sfda.evaluation import binary_metrics_full

    rng = np.random.default_rng(73)
    p, g = [rng.random((15, 17, 31)) > 0.95 for _ in range(2)]
    if empty & 1:
        p[:] = False
    if empty & 2:
        g[:] = False
    spacing = (5.0, 0.7, 1.3)
    expected = binary_metrics_full(p, g, spacing=spacing)
    actual = metrics(p, g, spacing)
    for k, v in expected.items():
        assert actual[k] == pytest.approx(v, abs=1e-9)


def test_pretrain_views_and_split():
    from common import split

    a, b = split()
    assert len(a) == 101 and len(b) == 44 and not set(a) & set(b)
    rng = np.random.default_rng(0)
    iv, pv = [rng.random((n, 7, 7, 7), dtype="f") for n in [10, 4]]
    meta, x = derive(iv, pv, [7.0, 1.0, 1.0], "cpu")
    assert meta["quality_score"] == pytest.approx(
        0.8 * meta["image_consistency"] + 0.2 * meta["prompt_consistency"]
    )
    assert np.array_equal(x["fg"], pv[0] >= 0.5)
    assert not np.any(x["r"] & (x["fn"] | x["fp"]))
    assert np.all(np.sum(pv[1:] >= 0.5, axis=0)[x["fn"]] >= 2)
    assert np.all(np.sum(pv[1:] < 0.5, axis=0)[x["fp"]] >= 2)


@pytest.mark.parametrize("arm", list(NAMES))
def test_stable_logit_parity(arm):
    s = settings(arm)
    w = M.weights(s, 1.0)
    y = torch.tensor([0.8, 0.01, 0.02, 0.9, 0.01, 0.2])
    m = dict(r=torch.tensor([1, 1, 1, 0, 0, 0], dtype=torch.bool), soft=y)
    m["u"] = ~m["r"]
    for k, j in [("fn", 4), ("fp", 3), ("protect", 1)]:
        m[k] = torch.arange(6) == j
    for low in [True, False]:
        for scale in [1.0, 100.0]:
            z = (
                torch.tensor([-1.0, 1.0, 0.0, 1.0, -1.0, 1.0], requires_grad=True)
                * scale
            )
            p = z.sigmoid()
            ref = M.losses(s, w, low, "normal", p, y, m)
            actual = M.losses(s, w, low, "normal", p, y, m, logits=z)
            assert ref.keys() == actual.keys()
            for k in ref:
                torch.testing.assert_close(actual[k], ref[k])
            g = torch.autograd.grad(sum(actual.values()), z, retain_graph=True)[0]
            if scale == 1:
                torch.testing.assert_close(
                    g, torch.autograd.grad(sum(ref.values()), z)[0]
                )
            assert g[0] < 0
            if low:
                assert g[4] < 0 and g[3] > 0
