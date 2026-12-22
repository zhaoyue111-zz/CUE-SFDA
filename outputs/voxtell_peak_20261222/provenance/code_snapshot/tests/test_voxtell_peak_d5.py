from __future__ import annotations

import pytest
import torch

from scripts.voxtell_peak.d5_ops import clean_forward_context, correct_vector, protected_logits


def masks(shape=(4, 4, 4)):
    background = torch.zeros(shape, dtype=torch.bool)
    foreground = torch.zeros(shape, dtype=torch.bool)
    background.reshape(-1)[:8] = True
    foreground.reshape(-1)[8:16] = True
    return background, foreground


def ordinary_features(shape=(4, 4, 4)):
    f = torch.zeros((2, *shape), dtype=torch.float32)
    bg, fg = masks(shape)
    f[0, bg] = 1.0
    f[1, fg] = 1.0
    return f, bg, fg


def test_e_equals_l_returns_ll_unchanged():
    f, bg, fg = ordinary_features()
    early = torch.tensor([1.0, 0.0])
    late = early.clone()
    result, stats = correct_vector(f, early, late, bg, fg, "D5P")
    assert torch.equal(result, late)
    assert not stats["effective"]
    assert stats["reason"] == "nonpositive_background_delta"


@pytest.mark.parametrize("which", ["background", "foreground"])
def test_missing_small_background_or_foreground_falls_back(which):
    f, bg, fg = ordinary_features()
    if which == "background":
        bg.reshape(-1)[1:] = False
    else:
        fg.reshape(-1)[:] = False
    late = torch.tensor([2.0, 1.0])
    result, stats = correct_vector(f, torch.tensor([1.0, 0.0]), late, bg, fg, "D5P")
    assert torch.equal(result, late)
    assert not stats["effective"]
    assert stats["reason"] == f"{which}_too_small"


def test_colinear_foreground_projection_falls_back_but_d4_is_defined():
    shape = (4, 4, 4)
    bg, fg = masks(shape)
    f = torch.zeros((2, *shape), dtype=torch.float32)
    f[0, bg | fg] = 1.0
    early = torch.tensor([0.0, 1.0])
    late = torch.tensor([1.0, 1.0])
    d5, d5_stats = correct_vector(f, early, late, bg, fg, "D5P")
    d4, d4_stats = correct_vector(f, early, late, bg, fg, "D4")
    assert torch.equal(d5, late)
    assert d5_stats["reason"] == "projection_degenerate"
    assert d4_stats["effective"]
    assert not torch.equal(d4, late)


def test_ordinary_d5p_preserves_mean_foreground_response_and_suppresses_background_delta():
    f, bg, fg = ordinary_features()
    early = torch.tensor([0.0, 1.0])
    late = torch.tensor([1.0, 1.0])
    corrected, stats = correct_vector(f, early, late, bg, fg, "D5P")
    assert stats["effective"]
    assert abs(float(torch.dot(torch.tensor([0.0, 1.0]), corrected - early))) < 1e-6
    assert abs(stats["post_correction_background_residual_abs"]) < 1e-6
    assert corrected[0] < late[0]


def test_projection_norm_limit_clips_large_correction():
    shape = (4, 4, 4)
    bg, fg = masks(shape)
    f = torch.zeros((2, *shape), dtype=torch.float32)
    f[0, bg] = 1.0
    f[0, fg] = 1.0
    f[1, fg] = 1e-3
    early = torch.tensor([0.0, 1.0])
    late = torch.tensor([1.0, 1.0])
    corrected, stats = correct_vector(f, early, late, bg, fg, "D5P")
    assert stats["effective"]
    assert stats["clip_scale"] < 1.0
    assert float(torch.linalg.vector_norm(corrected - late)) <= float(torch.linalg.vector_norm(late - early)) + 1e-6


def test_window_calls_are_independent():
    f1, bg, fg = ordinary_features()
    f2 = f1.clone()
    f2[0, bg] = 2.0
    f2[1, bg] = 1.0
    early = torch.tensor([0.0, 1.0])
    late = torch.tensor([1.0, 1.0])
    first, _ = correct_vector(f1, early, late, bg, fg, "D4")
    second, _ = correct_vector(f2, early, late, bg, fg, "D4")
    assert not torch.equal(first, second)


def test_high_route_is_bit_identical_early_and_low_route_uses_low_logits():
    early = torch.tensor([[[1.0, 2.0]]])
    low = torch.tensor([[[-1.0, -2.0]]])
    high = torch.tensor([[[True, False]]])
    result = protected_logits(early, low, high)
    assert result[0, 0, 0].item() == early[0, 0, 0].item()
    assert result[0, 0, 1].item() == low[0, 0, 1].item()


class DummyModel:
    def __init__(self):
        self.context = {"gate": 1}
        self.clear_count = 0

    def clear_forward_context(self):
        self.context.clear()
        self.clear_count += 1


def test_forward_context_is_cleared_on_entry_and_exit_even_after_error():
    model = DummyModel()
    with pytest.raises(RuntimeError):
        with clean_forward_context(model):
            assert not model.context
            model.context["new"] = 2
            raise RuntimeError("expected synthetic failure")
    assert not model.context
    assert model.clear_count == 2
