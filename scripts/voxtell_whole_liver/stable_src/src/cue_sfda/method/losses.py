from __future__ import annotations

import torch
import torch.nn.functional as F


class _BCEValueWithStableLogitGradient(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        probability = torch.sigmoid(logits.float())
        target = target.float()
        ctx.save_for_backward(probability, target)
        return F.binary_cross_entropy(
            probability.clamp(1e-6, 1.0 - 1e-6),
            target,
            reduction="none",
        )

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        probability, target = ctx.saved_tensors
        # Exact BCE-with-logits derivative, including regions where the forward
        # probability clamp would otherwise sever all gradients.
        return grad_output * (probability - target), None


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


def balanced_masked_binary_cross_entropy_from_logits(
    logits: torch.Tensor,
    target: torch.Tensor,
    weight: torch.Tensor,
    threshold: float = 0.5,
) -> torch.Tensor:
    """Same forward value as the probability BCE with a stable logit gradient."""
    elementwise = _BCEValueWithStableLogitGradient.apply(logits.float(), target.float())
    weight = weight.float()
    foreground = (target >= float(threshold)).float() * weight
    background = (target < float(threshold)).float() * weight
    terms = []
    if bool(foreground.sum() > 0):
        terms.append((elementwise * foreground).sum() / foreground.sum())
    if bool(background.sum() > 0):
        terms.append((elementwise * background).sum() / background.sum())
    if not terms:
        return elementwise.sum() * 0.0
    return torch.stack(terms).mean()


def balanced_masked_one_sided_candidate_bce(
    probability: torch.Tensor,
    target: torch.Tensor,
    reliable_weight: torch.Tensor,
    candidate: torch.Tensor,
    soft_foreground_lower_bound: torch.Tensor,
    threshold: float = 0.5,
    logits: torch.Tensor | None = None,
) -> torch.Tensor:
    """P3a balanced BCE and fixed equal-weight one-sided probability constraint.

    Each term is independently normalized. Duplicating candidate voxels cannot
    increase the candidate term's scale. With no positive lower-bound evidence,
    the result is exactly the P3a balanced BCE on the supplied reliable mask.
    """
    reliable_bce = (
        balanced_masked_binary_cross_entropy_from_logits(
            logits, target, reliable_weight, threshold=threshold
        )
        if logits is not None else balanced_masked_binary_cross_entropy(
            probability, target, reliable_weight, threshold=threshold
        )
    )
    lower = soft_foreground_lower_bound.float().clamp_min(0.0)
    valid = candidate.bool() & (lower > 0)
    if not bool(valid.any()):
        return reliable_bce
    constraint = torch.relu(lower[valid] - probability.float()[valid]).square().mean()
    return 0.5 * reliable_bce + 0.5 * constraint


def cross_prompt_recovery_supervision(
    p3a_reliable: torch.Tensor,
    prompt_prediction: torch.Tensor,
    source_label: torch.Tensor,
    recovered: torch.Tensor,
    teacher_target: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return M4 shared agreement plus prompt-specific recovered supervision."""
    shared = p3a_reliable.float() * (prompt_prediction.bool() == source_label.bool()).float()
    recovered = recovered.bool()
    final_weight = torch.maximum(shared, recovered.float())
    final_target = torch.where(recovered, torch.ones_like(teacher_target), teacher_target)
    # Caller applies the original minimum-pseudo-foreground gate to this count.
    return final_weight, final_target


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
