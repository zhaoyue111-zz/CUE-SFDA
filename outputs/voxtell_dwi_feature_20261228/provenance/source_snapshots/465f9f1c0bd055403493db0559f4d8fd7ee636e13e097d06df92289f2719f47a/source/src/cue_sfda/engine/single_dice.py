"""Shared losses and optimizer-proposal guards for the single-student study."""
from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn.functional as F


def single_student_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    uncertainty: torch.Tensor,
    valid: torch.Tensor,
    *,
    epsilon: float = 1e-6,
    variant: str = "G0",
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Class-balanced weighted BCE and the configured soft Dice denominator.

    ``G0``, A and A0--A3 use S, B uses S*H(y), C uses S with a squared Dice
    denominator, D combines S*H(y) with the squared denominator, and E uses
    H(y). ``S_BCE`` uses S with no Dice term. All target-derived weights are
    detached from the student graph.
    """
    logits32 = logits.float()
    target32 = target.detach().float().clamp(0.0, 1.0)
    if variant not in {"G0", "G1", "G2", "G3", "A", "A0", "A1", "A2", "A3",
                       "B", "C", "D", "E", "S_BCE"}:
        raise ValueError(f"unsupported confidence soft-label loss variant: {variant}")
    survival = (1.0 - uncertainty.detach().float().clamp(0.0, 1.0)).clamp(0.0, 1.0)
    valid_weight = valid.detach().float().clamp(0.0, 1.0)
    entropy_confidence = binary_entropy_confidence(target32).detach()
    if variant in {"B", "D"}:
        voxel_weight = survival * entropy_confidence
    elif variant == "E":
        voxel_weight = entropy_confidence
    else:
        voxel_weight = survival
    weight = (valid_weight * voxel_weight).detach()
    elementwise = F.binary_cross_entropy_with_logits(logits32, target32, reduction="none")
    terms = []
    for foreground in (False, True):
        class_mask = target32 >= 0.5 if foreground else target32 < 0.5
        class_weight = weight * class_mask
        denominator = class_weight.sum()
        if bool(denominator.detach() > 0):
            terms.append((class_weight * elementwise).sum() / denominator)
    bce = torch.stack(terms).mean() if terms else logits32.sum() * 0.0
    probability = torch.sigmoid(logits32)
    numerator = 2.0 * (weight * probability * target32).sum() + float(epsilon)
    if variant in {"C", "D"}:
        denominator = (weight * (probability.square() + target32.square())).sum() + float(epsilon)
    else:
        denominator = (weight * (probability + target32)).sum() + float(epsilon)
    if variant == "S_BCE":
        dice = logits32.sum() * 0.0
    else:
        dice = 1.0 - numerator / denominator if bool(weight.sum().detach() > 0) else logits32.sum() * 0.0
    return bce + dice, {"bce": bce, "dice": dice, "weight_sum": weight.sum()}


def binary_entropy_confidence(probability: torch.Tensor) -> torch.Tensor:
    """Return 1 minus binary entropy in bits, with finite endpoint handling."""
    value = probability.detach().float().clamp(0.0, 1.0)
    tiny = torch.finfo(value.dtype).tiny
    p_log = torch.where(value > 0, value * value.clamp_min(tiny).log2(), torch.zeros_like(value))
    complement = 1.0 - value
    q_log = torch.where(complement > 0,
                        complement * complement.clamp_min(tiny).log2(),
                        torch.zeros_like(complement))
    return (1.0 + p_log + q_log).clamp(0.0, 1.0)


def bim_confidence(probability: torch.Tensor) -> torch.Tensor:
    """Return 1-min(p,1-p)/max(p,1-p), including exact endpoints."""
    value = probability.detach().float().clamp(0.0, 1.0)
    lower = torch.minimum(value, 1.0 - value)
    upper = torch.maximum(value, 1.0 - value)
    return torch.where(upper > 0, 1.0 - lower / upper.clamp_min(torch.finfo(value.dtype).tiny),
                       torch.ones_like(value)).clamp(0.0, 1.0)


def logmeanexp(values: torch.Tensor) -> torch.Tensor:
    """FP32 log-mean-exp for a nonempty vector of reference responses."""
    values32 = values.float().reshape(-1)
    if values32.numel() == 0:
        raise ValueError("reference response requires at least one value")
    return torch.logsumexp(values32, dim=0) - values32.new_tensor(float(values32.numel())).log()


def _dot(left: Sequence[torch.Tensor], right: Sequence[torch.Tensor]) -> torch.Tensor:
    if len(left) != len(right) or not left:
        raise ValueError("parameter vectors must be nonempty and have equal lengths")
    return sum((a.float().reshape(-1) * b.float().reshape(-1)).sum() for a, b in zip(left, right, strict=True))


def guarded_delta(
    proposal: Sequence[torch.Tensor],
    response_gradient: Sequence[torch.Tensor],
    budget: float,
    *,
    variant: str,
    norm_epsilon: float = 1e-20,
) -> tuple[list[torch.Tensor], dict[str, float | bool | str | None]]:
    """Project G1/G2 updates or length-match the hypothetical projection for G3."""
    if variant not in {"G1", "G2", "G3"}:
        raise ValueError(f"unsupported guarded variant: {variant}")
    if len(proposal) != len(response_gradient) or not proposal:
        raise ValueError("proposal and response-gradient vectors must have equal nonzero lengths")
    d = [x.detach().float().clone() for x in proposal]
    g = [x.detach().float() for x in response_gradient]
    finite = all(bool(torch.isfinite(x).all()) for x in (*d, *g)) and torch.isfinite(torch.tensor(float(budget)))
    if not finite:
        return d, {"applied": False, "reason": "non_finite", "dot_before": None,
                   "norm_before": None, "norm_after": None, "residual": None}
    dot_before = _dot(g, d)
    norm_g2 = _dot(g, g)
    norm_d = _dot(d, d).clamp_min(0).sqrt()
    if float(norm_g2) <= norm_epsilon:
        return d, {"applied": False, "reason": "near_zero_gradient", "dot_before": float(dot_before),
                   "norm_before": float(norm_d), "norm_after": float(norm_d), "residual": float(max(0.0, float(dot_before) - budget))}
    excess = torch.clamp(dot_before - float(budget), min=0.0)
    safe = [value - (excess / norm_g2) * grad for value, grad in zip(d, g, strict=True)]
    applied = bool(excess > 0)
    reason = "projected" if applied else "within_budget"
    if variant == "G3":
        safe_norm = _dot(safe, safe).clamp_min(0).sqrt()
        if float(norm_d) > norm_epsilon:
            scale = safe_norm / norm_d
            safe = [value * scale for value in d]
            reason = "length_matched" if applied else "unchanged_length"
        else:
            safe = d
            reason = "zero_proposal"
        applied = bool(applied and float(norm_d) > norm_epsilon)
    dot_after = _dot(g, safe)
    residual = torch.clamp(dot_after - float(budget), min=0.0)
    return safe, {"applied": applied, "reason": reason, "dot_before": float(dot_before),
                  "dot_after": float(dot_after), "budget": float(budget),
                  "norm_before": float(norm_d), "norm_after": float(_dot(safe, safe).clamp_min(0).sqrt()),
                  "gradient_norm_squared": float(norm_g2), "residual": float(residual)}
