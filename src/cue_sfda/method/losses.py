from __future__ import annotations

import torch
import torch.nn.functional as F


def masked_binary_cross_entropy(
    probability: torch.Tensor,
    target: torch.Tensor,
    weight: torch.Tensor,
) -> torch.Tensor:
    loss = F.binary_cross_entropy(
        probability.clamp(1e-6, 1.0 - 1e-6),
        target.float(),
        reduction="none",
    )
    return (loss * weight.float()).sum() / weight.sum().clamp_min(1.0)


def balanced_masked_binary_cross_entropy(
    probability: torch.Tensor,
    target: torch.Tensor,
    weight: torch.Tensor,
    threshold: float = 0.5,
) -> torch.Tensor:
    """BCE with equal foreground/background mass inside the reliable region."""
    loss = F.binary_cross_entropy(
        probability.float().clamp(1e-6, 1.0 - 1e-6),
        target.float(),
        reduction="none",
    )
    weight = weight.float()
    foreground = (target >= float(threshold)).float() * weight
    background = (target < float(threshold)).float() * weight
    terms = []
    if bool(foreground.sum() > 0):
        terms.append((loss * foreground).sum() / foreground.sum())
    if bool(background.sum() > 0):
        terms.append((loss * background).sum() / background.sum())
    if not terms:
        return loss.sum() * 0.0
    return torch.stack(terms).mean()


def balanced_masked_one_sided_candidate_bce(
    probability: torch.Tensor,
    target: torch.Tensor,
    reliable_weight: torch.Tensor,
    candidate: torch.Tensor,
    soft_foreground_lower_bound: torch.Tensor,
    threshold: float = 0.5,
) -> torch.Tensor:
    """P3a balanced reliable BCE plus positive-only candidate constraints.

    Reliable foreground/background each contribute equal normalized mass when
    both exist. Candidate mass is the sum of its soft lower bounds. If there is
    no positive candidate evidence, this exactly reduces to balanced masked BCE.
    """
    probability = probability.float().clamp(1e-6, 1.0 - 1e-6)
    target = target.float()
    reliable = reliable_weight.float().clamp_min(0.0)
    lower = soft_foreground_lower_bound.float().clamp_min(0.0)
    candidate_weight = candidate.float() * (lower > 0).float()
    elementwise = F.binary_cross_entropy(probability, target, reduction="none")
    fg = reliable * (target >= float(threshold)).float()
    bg = reliable * (target < float(threshold)).float()
    balanced_weight = torch.zeros_like(reliable)
    has_fg, has_bg = bool(fg.sum() > 0), bool(bg.sum() > 0)
    if has_fg:
        balanced_weight += 0.5 * fg / fg.sum()
    if has_bg:
        balanced_weight += (0.5 if has_fg else 1.0) * bg / bg.sum()
    numerator = (elementwise * balanced_weight).sum()
    numerator += (-lower * torch.log(probability) * candidate_weight).sum()
    denominator = balanced_weight.sum() + (lower * candidate_weight).sum()
    return numerator / denominator.clamp_min(1.0)


def masked_soft_dice_loss(
    probability: torch.Tensor,
    target: torch.Tensor,
    weight: torch.Tensor,
    epsilon: float = 1e-5,
) -> torch.Tensor:
    probability = probability.float()
    target = target.float()
    weight = weight.float()
    intersection = (probability * target * weight).sum()
    denominator = ((probability + target) * weight).sum()
    return 1.0 - (2.0 * intersection + epsilon) / (denominator + epsilon)


def consistency_loss(
    student: torch.Tensor,
    teacher: torch.Tensor,
    foreground_weight: float = 1.0,
) -> torch.Tensor:
    target = teacher.detach()
    weight = 1.0 + (float(foreground_weight) - 1.0) * target
    squared_error = (student - target).square()
    return (squared_error * weight).sum() / weight.sum().clamp_min(1.0)


def balanced_consistency_loss(
    student: torch.Tensor,
    teacher: torch.Tensor,
    threshold: float = 0.5,
) -> torch.Tensor:
    """Give sparse foreground and background equal influence."""
    target = teacher.detach().float()
    squared_error = (student.float() - target).square()
    foreground = target >= float(threshold)
    background = ~foreground
    terms = []
    if bool(foreground.any()):
        terms.append(squared_error[foreground].mean())
    if bool(background.any()):
        terms.append(squared_error[background].mean())
    return torch.stack(terms).mean()


def bernoulli_kl_divergence(
    prototype: torch.Tensor,
    prediction: torch.Tensor,
    balanced: bool = False,
    threshold: float = 0.5,
) -> torch.Tensor:
    """KL(prototype || prediction) for a two-class Bernoulli distribution."""
    target = prototype.detach().float().clamp(1e-6, 1.0 - 1e-6)
    student = prediction.float().clamp(1e-6, 1.0 - 1e-6)
    divergence = target * (target.log() - student.log())
    divergence = divergence + (1.0 - target) * (
        (1.0 - target).log() - (1.0 - student).log()
    )
    if not balanced:
        return divergence.mean()
    foreground = target >= float(threshold)
    terms = []
    if bool(foreground.any()):
        terms.append(divergence[foreground].mean())
    if bool((~foreground).any()):
        terms.append(divergence[~foreground].mean())
    return torch.stack(terms).mean()


def weighted_bernoulli_kl_divergence(
    prototype: torch.Tensor,
    prediction: torch.Tensor,
    weight: torch.Tensor,
    balanced: bool = True,
    threshold: float = 0.5,
) -> torch.Tensor:
    """Confidence-weighted KL with optional equal foreground/background mass."""
    target = prototype.detach().float().clamp(1e-6, 1.0 - 1e-6)
    student = prediction.float().clamp(1e-6, 1.0 - 1e-6)
    weight = weight.detach().float().clamp_min(0.0)
    divergence = target * (target.log() - student.log())
    divergence = divergence + (1.0 - target) * (
        (1.0 - target).log() - (1.0 - student).log()
    )
    if not balanced:
        return (divergence * weight).sum() / weight.sum().clamp_min(1.0)
    foreground = (target >= float(threshold)).float() * weight
    background = (target < float(threshold)).float() * weight
    terms = []
    if bool(foreground.sum() > 0):
        terms.append((divergence * foreground).sum() / foreground.sum())
    if bool(background.sum() > 0):
        terms.append((divergence * background).sum() / background.sum())
    if not terms:
        return divergence.sum() * 0.0
    return torch.stack(terms).mean()


def binary_entropy(probability: torch.Tensor) -> torch.Tensor:
    probability = probability.float().clamp(1e-6, 1.0 - 1e-6)
    entropy = -probability * probability.log()
    entropy = entropy - (1.0 - probability) * (1.0 - probability).log()
    return entropy.mean()
