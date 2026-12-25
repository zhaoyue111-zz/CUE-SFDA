"""Pure FP32 dynamic classification-vector correction helpers."""
from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator

import torch


def correct_vector(feature_late: torch.Tensor, vector_early: torch.Tensor, vector_late: torch.Tensor,
                   background: torch.Tensor, foreground: torch.Tensor, method: str,
                   minimum_voxels: int = 8) -> tuple[torch.Tensor, dict]:
    """Apply the specified local background-direction correction to one window.

    ``feature_late`` is [C,D,H,W], the vectors are [C], and masks are [D,H,W].
    ``method`` is ``D4`` (v=b) or ``D5P`` (remove the foreground component).
    """
    if method not in {"D4", "D5P"}:
        raise ValueError(f"Unsupported vector correction: {method}")
    f = feature_late.detach().to(dtype=torch.float32)
    we = vector_early.detach().to(device=f.device, dtype=torch.float32).reshape(-1)
    wl = vector_late.detach().to(device=f.device, dtype=torch.float32).reshape(-1)
    bg = background.detach().to(device=f.device, dtype=torch.bool)
    fg = foreground.detach().to(device=f.device, dtype=torch.bool)
    counts = {"background_voxels": int(bg.sum()), "foreground_voxels": int(fg.sum())}

    def fallback(reason: str, **extra):
        return wl.clone(), {"method": method, "effective": False, "reason": reason, **counts, **extra}

    if bg.sum() < minimum_voxels:
        return fallback("background_too_small")
    if fg.sum() < minimum_voxels:
        return fallback("foreground_too_small")
    if not (torch.isfinite(f).all() and torch.isfinite(we).all() and torch.isfinite(wl).all()):
        return fallback("nonfinite_input")
    d = wl - we
    norm_e, norm_l = float(torch.linalg.vector_norm(we)), float(torch.linalg.vector_norm(wl))
    norm_d = float(torch.linalg.vector_norm(d))
    if norm_e <= 1e-8 or norm_l <= 1e-8:
        return fallback("near_zero_classifier_vector", norm_early=norm_e, norm_late=norm_l, norm_delta=norm_d)

    b = f[:, bg].mean(dim=1)
    a = f[:, fg].mean(dim=1)
    b_norm = torch.linalg.vector_norm(b)
    a_norm = torch.linalg.vector_norm(a)
    norm_b = float(b_norm)
    if not torch.isfinite(b_norm) or norm_b <= 1e-8:
        return fallback("near_zero_background_direction", norm_background=norm_b)
    if not torch.isfinite(a_norm) or float(a_norm) <= 1e-8:
        return fallback("near_zero_foreground_direction", norm_background=norm_b, norm_foreground=float(a_norm))

    if method == "D5P":
        aa = torch.dot(a, a)
        if not torch.isfinite(aa) or float(aa) <= 1e-8:
            return fallback("foreground_projection_denominator", norm_background=norm_b)
        v = b - a * (torch.dot(a, b) / aa)
        norm_v = float(torch.linalg.vector_norm(v))
        if not torch.isfinite(torch.tensor(norm_v)) or norm_v <= 1e-4 * norm_b:
            return fallback("projection_degenerate", norm_background=norm_b, norm_projected=norm_v)
    else:
        v = b
        norm_v = norm_b

    b_dot_d = torch.dot(b, d)
    b_dot_v = torch.dot(b, v)
    if not (torch.isfinite(b_dot_d) and torch.isfinite(b_dot_v)):
        return fallback("nonfinite_projection", norm_background=norm_b, norm_projected=norm_v)
    if float(b_dot_d) <= 0.0:
        return fallback("nonpositive_background_delta", norm_background=norm_b, norm_projected=norm_v,
                        background_delta=float(b_dot_d))
    if float(b_dot_v) <= 1e-8:
        return fallback("background_projection_denominator", norm_background=norm_b, norm_projected=norm_v,
                        background_delta=float(b_dot_d), background_projection=float(b_dot_v))

    c = (b_dot_d / b_dot_v) * v
    norm_c = float(torch.linalg.vector_norm(c))
    scale = min(1.0, norm_d / max(norm_c, 1e-8))
    c_safe = c * scale
    new_vector = wl - c_safe
    if not torch.isfinite(new_vector).all():
        return fallback("nonfinite_corrected_vector", norm_background=norm_b, norm_projected=norm_v)
    a_dot_c = float(torch.dot(a, c_safe))
    after_background_residual = float(torch.dot(b, new_vector - we))
    if method == "D5P" and abs(a_dot_c) > 1e-4 * max(float(a_norm) * float(torch.linalg.vector_norm(c_safe)), 1e-8):
        return fallback("foreground_orthogonality_check", norm_background=norm_b,
                        norm_foreground=float(a_norm), foreground_orthogonality_a_dot_c=a_dot_c)
    background_tolerance = 1e-5 * max(abs(float(b_dot_d)), 1.0)
    if abs(after_background_residual) > abs(float(b_dot_d)) + background_tolerance:
        return fallback("background_residual_increased", norm_background=norm_b,
                        background_delta=float(b_dot_d),
                        post_correction_background_residual=after_background_residual)
    return new_vector, {
        "method": method, "effective": bool(float(torch.linalg.vector_norm(c_safe)) > 0.0),
        "reason": "corrected" if scale == 1.0 else "corrected_clipped",
        **counts, "norm_early": norm_e, "norm_late": norm_l,
        "norm_delta": norm_d, "norm_background": norm_b, "norm_foreground": float(a_norm),
        "norm_projected": norm_v, "norm_c": norm_c, "clip_scale": scale,
        "background_delta": float(b_dot_d), "background_projection": float(b_dot_v),
        "foreground_orthogonality_a_dot_c": a_dot_c,
        "post_correction_background_residual": after_background_residual,
        "post_correction_background_residual_abs": abs(after_background_residual),
        "relative_vector_change": float(torch.linalg.vector_norm(c_safe) / max(norm_l, 1e-8)),
    }


def protected_logits(logits_high: torch.Tensor, logits_low: torch.Tensor,
                     high_mask: torch.Tensor) -> torch.Tensor:
    """Keep the high route exactly equal to the early prediction."""
    return torch.where(high_mask.to(device=logits_high.device, dtype=torch.bool), logits_high, logits_low)


@contextmanager
def clean_forward_context(model) -> Iterator[None]:
    """Clear mutable model context at both boundaries, including exceptional exits."""
    model.clear_forward_context()
    try:
        yield
    finally:
        model.clear_forward_context()
