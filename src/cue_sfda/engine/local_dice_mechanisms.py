"""Small, label-free mechanisms for the local-Dice follow-up study.

This module contains pure helpers so their math and geometry can be checked on
CPU without constructing VoxTell or touching a GPU.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import distance_transform_edt, find_objects, generate_binary_structure, label


def midrank_quality(scores: dict[str, float], empty: set[str] | None = None) -> dict[str, float]:
    """Map Train101 raw quality scores to [0,1] using a deterministic midrank ECDF."""
    empty = empty or set()
    valid = sorted((float(value), str(name)) for name, value in scores.items()
                   if name not in empty and np.isfinite(value))
    result = {str(name): 0.0 for name in empty}
    if not valid:
        return {str(name): result.get(str(name), 0.0) for name in scores}
    n = len(valid)
    i = 0
    while i < n:
        j = i + 1
        while j < n and valid[j][0] == valid[i][0]:
            j += 1
        # Average one-based rank, normalized to [0, 1]. A singleton minimum is 0.
        q = ((i + 1 + j) / 2.0 - 1.0) / max(n - 1, 1)
        for _, name in valid[i:j]:
            result[name] = float(q)
        i = j
    return {str(name): float(result.get(str(name), 0.0)) for name in scores}


def interval_bernoulli_kl(
    probability: torch.Tensor,
    lower: torch.Tensor,
    upper: torch.Tensor,
    candidate: torch.Tensor,
) -> torch.Tensor:
    """KL(Bernoulli(clamp(p.detach(),lo,hi)) || Bernoulli(p)).

    Values inside the allowed interval are explicitly masked to exact zero,
    including their gradient. ``candidate`` remains the denominator domain.
    """
    p = probability.float()
    lo = lower.detach().float().clamp(0.0, 1.0)
    hi = upper.detach().float().clamp(0.0, 1.0)
    mask = candidate.detach().bool()
    if torch.any(lo > hi):
        raise ValueError("Interval lower bound exceeds upper bound")
    detached = probability.detach().float()
    target = torch.minimum(torch.maximum(detached, lo), hi)
    outside = (detached < lo) | (detached > hi)
    log_p = torch.log(p)
    log_not_p = torch.log1p(-p)
    kl = interval_bernoulli_kl_from_log_probs(
        target, log_p, log_not_p
    )
    selected = mask & outside
    denominator = mask.sum().clamp_min(1).to(dtype=kl.dtype)
    return torch.where(selected, kl, torch.zeros_like(kl)).sum() / denominator


def interval_bernoulli_kl_from_log_probs(
    target: torch.Tensor,
    log_probability: torch.Tensor,
    log_complement: torch.Tensor,
) -> torch.Tensor:
    """Stable pointwise KL from a detached Bernoulli target and log probs.

    Callers that have logits should pass ``logsigmoid(logits)`` and
    ``logsigmoid(-logits)``. This keeps useful gradients when sigmoid rounds
    to zero or one in float32.
    """
    target = target.detach().float()
    log_probability = log_probability.float()
    log_complement = log_complement.float()
    return (torch.special.xlogy(target, target)
            + torch.special.xlogy(1.0 - target, 1.0 - target)
            - target * log_probability - (1.0 - target) * log_complement)


def interval_candidate_loss(
    probability: torch.Tensor,
    prompt_views: torch.Tensor,
    reliability_foreground: torch.Tensor,
    reliability_background: torch.Tensor,
    fn: torch.Tensor,
    fp: torch.Tensor,
    quality_q: float,
    log_probability: torch.Tensor | None = None,
    log_complement: torch.Tensor | None = None,
) -> torch.Tensor:
    """I1 loss with original FN/FP candidate counts as fixed denominators."""
    t = torch.median(prompt_views[:, 1:4].detach().float(), dim=1).values.unsqueeze(1)
    q = min(1.0, max(0.0, float(quality_q)))
    r_fg = reliability_foreground.detach().float().clamp(0, 1)
    r_bg = reliability_background.detach().float().clamp(0, 1)
    a = (t - interval_slack(q, r_fg)).clamp(0, 1)
    b = (t + interval_slack(q, r_bg)).clamp(0, 1)
    # FN correction uses the foreground Local-Dice branch; FP uses background.
    fn_legal = a > 0.5
    fp_legal = b < 0.5
    fn_lower = torch.where(fn_legal, a, torch.zeros_like(a))
    fp_upper = torch.where(fp_legal, b, torch.ones_like(b))
    # Original candidate masks stay the denominators; illegal/abstained voxels
    # receive the vacuous interval [0,1], hence exactly zero numerator.
    if (log_probability is None) != (log_complement is None):
        raise ValueError("Both stable log-probability tensors must be supplied together")
    def candidate_kl(lower, upper, mask):
        if log_probability is None:
            return interval_bernoulli_kl(probability, lower, upper, mask)
        p = probability.detach().float()
        target = torch.minimum(torch.maximum(p, lower.detach().float()), upper.detach().float())
        selected = mask.detach().bool() & ((p < lower) | (p > upper))
        kl = interval_bernoulli_kl_from_log_probs(target, log_probability, log_complement)
        return torch.where(selected, kl, torch.zeros_like(kl)).sum() / mask.sum().clamp_min(1)
    fn_loss = candidate_kl(fn_lower, torch.ones_like(a), fn)
    fp_loss = candidate_kl(torch.zeros_like(b), fp_upper, fp)
    active = int(bool(fn.any())) + int(bool(fp.any()))
    return (fn_loss + fp_loss) / max(active, 1)


def interval_slack(quality_q: float, directional_reliability: torch.Tensor) -> torch.Tensor:
    """I1 interval width; it cannot shrink as q or branch reliability falls."""
    q = min(1.0, max(0.0, float(quality_q)))
    reliability = directional_reliability.detach().float().clamp(0.0, 1.0)
    return 0.05 + 0.20 * (1.0 - q * reliability)


def local_dice_directional_reliability(
    image_views: np.ndarray,
    prompt_views: np.ndarray,
    image_weight: float = 0.2,
    prompt_weight: float = 0.8,
    epsilon: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray]:
    """Return foreground/background branch reliabilities from frozen W-best views."""
    from cue_sfda.benchmark.hcdc import pairwise_uncertainty

    image = np.asarray(image_views, dtype=np.float32)
    prompt = np.asarray(prompt_views, dtype=np.float32)
    if image.ndim != 4 or prompt.ndim != 4 or image.shape[1:] != prompt.shape[1:]:
        raise ValueError("Frozen image and prompt views must share ROI geometry")
    if not np.isclose(image_weight + prompt_weight, 1.0):
        raise ValueError("Image/prompt reliability weights must sum to one")
    image_fg = pairwise_uncertainty(image, "fg", epsilon=epsilon, kernel_size=1)
    prompt_fg = pairwise_uncertainty(prompt, "fg", epsilon=epsilon, kernel_size=1)
    image_bg = pairwise_uncertainty(1.0 - image, "fg", epsilon=epsilon, kernel_size=5)
    prompt_bg = pairwise_uncertainty(1.0 - prompt, "fg", epsilon=epsilon, kernel_size=5)
    foreground = 1.0 - (image_weight * image_fg + prompt_weight * prompt_fg)
    background = 1.0 - (image_weight * image_bg + prompt_weight * prompt_bg)
    return (np.clip(foreground, 0.0, 1.0).astype(np.float32),
            np.clip(background, 0.0, 1.0).astype(np.float32))


def whole_liver_dynamic_directional_weights(
    probability: torch.Tensor,
    target: torch.Tensor,
    reliable_foreground: torch.Tensor,
    reliable_background: torch.Tensor,
    *,
    minimum_scale: float = 0.5,
    maximum_scale: float = 1.5,
) -> dict[str, torch.Tensor | float | int]:
    """Set detached class scales from current agreement on frozen reliable masks.

    A class with stronger current prediction agreement receives more loss weight.
    Per-voxel certainty separately reduces supervision near p=0.5, so a noisy
    boundary cannot gain weight merely because its class average is low.
    This helper uses only detached model probabilities, pseudo-targets and the
    existing label-free reliability masks; it never reads target GT.
    """
    low, high = float(minimum_scale), float(maximum_scale)
    if not 0.0 < low <= 1.0 <= high:
        raise ValueError("dynamic class scale bounds must contain 1 and be positive")
    p = probability.detach().float()
    t = target.detach().float()
    foreground = reliable_foreground.detach().bool()
    background = reliable_background.detach().bool()
    if p.shape != t.shape or p.shape != foreground.shape or p.shape != background.shape:
        raise ValueError("dynamic supervision probability, target and masks must share a shape")
    if torch.any(foreground & background):
        raise ValueError("reliable foreground and background masks must not overlap")
    if not torch.isfinite(p).all() or not torch.isfinite(t).all():
        raise FloatingPointError("dynamic supervision received non-finite prediction or target")
    certainty = (2.0 * (p - 0.5).abs()).clamp(0.0, 1.0)
    agreement = (1.0 - (p - t).abs()).clamp(0.0, 1.0)
    fg_count, bg_count = int(foreground.sum()), int(background.sum())
    fg_quality = float(agreement[foreground].mean()) if fg_count else None
    bg_quality = float(agreement[background].mean()) if bg_count else None
    fg_scale = bg_scale = 1.0
    if fg_count and bg_count:
        # Reliability-proportional reciprocal scaling prevents a poorly
        # supported foreground class from gaining influence as it expands.
        fg_scale = min(high, max(low, ((fg_quality + 0.05) / (bg_quality + 0.05)) ** 0.5))
        bg_scale = min(high, max(low, ((bg_quality + 0.05) / (fg_quality + 0.05)) ** 0.5))
    return {
        "certainty": certainty,
        "foreground_scale": float(fg_scale),
        "background_scale": float(bg_scale),
        "foreground_agreement": fg_quality,
        "background_agreement": bg_quality,
        "foreground_support_voxels": fg_count,
        "background_support_voxels": bg_count,
        "foreground_mean_certainty": (float(certainty[foreground].mean()) if fg_count else None),
        "background_mean_certainty": (float(certainty[background].mean()) if bg_count else None),
    }


def whole_liver_spatial_consistency_weight(
    image_views: torch.Tensor,
    target: torch.Tensor,
    *,
    kernel_size: int = 3,
) -> torch.Tensor:
    """Weight stable pseudo-label regions using frozen views and local support.

    View agreement reduces supervision where VoxTell's spatial augmentations
    disagree. Local target support reduces isolated pseudo-foreground and
    boundary supervision. No labels or learned parameters are used.
    """
    views = image_views.detach().float()
    pseudo = target.detach().float()
    if (views.ndim != 5 or pseudo.ndim != 5 or views.shape[0] != pseudo.shape[0]
            or views.shape[1] < 2 or pseudo.shape[1] != 1
            or views.shape[-3:] != pseudo.shape[-3:]):
        raise ValueError("spatial consistency expects [N,V,D,H,W] views and [N,1,D,H,W] targets")
    if int(kernel_size) < 3 or int(kernel_size) % 2 == 0:
        raise ValueError("spatial consistency kernel_size must be odd and at least 3")
    if not torch.isfinite(views).all() or not torch.isfinite(pseudo).all():
        raise FloatingPointError("spatial consistency received non-finite prediction or target")
    mean_view = views.mean(dim=1, keepdim=True)
    view_disagreement = (views - mean_view).abs().mean(dim=1, keepdim=True)
    view_agreement = (1.0 - 2.0 * view_disagreement).clamp(0.0, 1.0)
    local_mean = F.avg_pool3d(
        pseudo, kernel_size=int(kernel_size), stride=1,
        padding=int(kernel_size) // 2, count_include_pad=False,
    )
    neighborhood_support = (1.0 - (pseudo - local_mean).abs()).clamp(0.0, 1.0)
    return (view_agreement * neighborhood_support).detach()


def whole_liver_directional_bce(
    elementwise_bce: torch.Tensor,
    foreground_mask: torch.Tensor,
    background_mask: torch.Tensor,
    certainty: torch.Tensor,
    foreground_scale: float,
    background_scale: float,
    reliability_weight: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return weighted BCE by class while preserving optional voxel reliability."""
    element = elementwise_bce.float()
    certainty = certainty.detach().float().clamp(0.0, 1.0)
    foreground = foreground_mask.detach().bool()
    background = background_mask.detach().bool()
    if element.shape != foreground.shape or element.shape != background.shape or element.shape != certainty.shape:
        raise ValueError("directional BCE tensors and masks must share a shape")
    if reliability_weight is None:
        reliability = torch.ones_like(certainty)
    else:
        reliability = reliability_weight.detach().float()
        if reliability.shape != element.shape:
            raise ValueError("directional BCE reliability weight must match elementwise loss shape")
        if not torch.isfinite(reliability).all():
            raise FloatingPointError("directional BCE reliability weight is non-finite")
        reliability = reliability.clamp(0.0, 1.0)
    if torch.any(foreground & background):
        raise ValueError("directional BCE foreground and background masks overlap")
    zero = element.sum() * 0.0
    fg_weight = foreground.float() * certainty * reliability
    bg_weight = background.float() * certainty * reliability
    fg = ((element * fg_weight).sum() / fg_weight.sum().clamp_min(1e-8)
          if bool(foreground.any()) else zero)
    bg = ((element * bg_weight).sum() / bg_weight.sum().clamp_min(1e-8)
          if bool(background.any()) else zero)
    active = []
    if bool(foreground.any()):
        active.append((fg, float(foreground_scale)))
    if bool(background.any()):
        active.append((bg, float(background_scale)))
    if not active:
        return zero, zero, zero
    denominator = sum(weight for _term, weight in active)
    denominator = max(denominator, 1e-8)
    fg_component = fg * float(foreground_scale) / denominator if bool(foreground.any()) else zero
    bg_component = bg * float(background_scale) / denominator if bool(background.any()) else zero
    return fg_component + bg_component, fg_component, bg_component


def cross_prompt_teacher(
    prompt_probabilities: torch.Tensor,
    student_prompt: int,
    quality_q: float,
    hierarchical: bool = False,
) -> torch.Tensor:
    """Detach an EMA leave-one-prompt-out target; never includes student view."""
    if prompt_probabilities.ndim < 2 or prompt_probabilities.shape[1] != 4:
        raise ValueError("Expected four prompt probability volumes")
    if student_prompt not in range(4):
        raise ValueError("student_prompt must be in [0,3]")
    ids = [i for i in range(4) if i != student_prompt]
    values = prompt_probabilities[:, ids].detach().float()
    if not hierarchical:
        return values.mean(dim=1, keepdim=True).detach()
    weights = []
    # Class-aware local-Dice agreement of each teacher view against the other two.
    for local_index in range(3):
        own = values[:, local_index:local_index + 1]
        peers = torch.cat([values[:, j:j + 1] for j in range(3) if j != local_index], dim=1).mean(1, keepdim=True)
        fg = (2 * own * peers + 1e-6) / (own.square() + peers.square() + 1e-6)
        bg_own, bg_peer = 1 - own, 1 - peers
        bg_num = F.avg_pool3d(F.pad(bg_own * bg_peer, (2, 2, 2, 2, 2, 2)), 5, stride=1)
        bg_den = F.avg_pool3d(F.pad(bg_own.square() + bg_peer.square(), (2, 2, 2, 2, 2, 2)), 5, stride=1)
        bg = (2 * bg_num + 1e-6) / (bg_den + 1e-6)
        weights.append(torch.where(own >= 0.5, fg, bg).detach().clamp_min(1e-6))
    weight = torch.cat(weights, dim=1)
    weight = weight / weight.sum(dim=1, keepdim=True).clamp_min(1e-6)
    weighted = (values * weight).sum(dim=1, keepdim=True)
    median = values.median(dim=1, keepdim=True).values
    q = min(1.0, max(0.0, float(quality_q)))
    return (q * weighted + (1 - q) * median).detach()


@dataclass(frozen=True)
class RegionMatch:
    region_id: int
    voxel_count: int
    prompt_support: int
    image_support: int
    matches: tuple[tuple[str, int, float], ...]


def match_candidate_regions(
    prompt_views: np.ndarray,
    image_views: np.ndarray,
    iou_threshold: float = 0.1,
) -> tuple[np.ndarray, list[RegionMatch]]:
    """Build deterministic candidates from every view without transitive merges.

    Standard-prompt components are the first anchors. Components found only in
    alternative prompt or image views are promoted in fixed view/component
    order when they do not match an existing anchor. Each anchor records all
    IoU links independently; a bridge may support multiple anchors but never
    unions them.
    """
    prompts = np.asarray(prompt_views)
    images = np.asarray(image_views)
    if prompts.ndim != 4 or images.ndim != 4 or prompts.shape[1:] != images.shape[1:]:
        raise ValueError("Prompt/image views must be [views, depth, height, width]")
    structure = generate_binary_structure(3, 1)
    views = [("prompt", i, view) for i, view in enumerate(prompts)]
    views += [("image", i, view) for i, view in enumerate(images)]
    components = []
    for kind, view_index, view in views:
        labels, count = label(view >= 0.5, structure=structure)
        sizes = np.bincount(labels.reshape(-1), minlength=count + 1)
        boxes = find_objects(labels, max_label=count)
        for component_id in range(1, count + 1):
            bbox = boxes[component_id - 1]
            if bbox is not None:
                components.append((kind, view_index, component_id, labels,
                                   bbox, int(sizes[component_id])))

    def component_iou(left, right):
        left_box, right_box = left[4], right[4]
        overlap = []
        for a, b in zip(left_box, right_box, strict=True):
            start, stop = max(a.start, b.start), min(a.stop, b.stop)
            if stop <= start:
                return 0.0
            overlap.append(slice(start, stop))
        intersection = int(np.count_nonzero(
            (left[3][tuple(overlap)] == left[2]) & (right[3][tuple(overlap)] == right[2])
        ))
        union = left[5] + right[5] - intersection
        return intersection / union if union else 0.0

    # Component records are kept in source-view order, then component ID order.
    standard = [row for row in components if row[0] == "prompt" and row[1] == 0]
    other = [row for row in components if not (row[0] == "prompt" and row[1] == 0)]
    anchors = list(standard)
    for component in other:
        if not any(component_iou(anchor, component) >= float(iou_threshold)
                   for anchor in anchors):
            anchors.append(component)
    ids = np.zeros(prompts.shape[1:], dtype=np.int32)
    rows: list[RegionMatch] = []
    for next_id, anchor in enumerate(anchors, start=1):
        anchor_kind, anchor_view, anchor_component, labels, bbox, ref_count = anchor
        matches: list[tuple[str, int, float]] = []
        ps = {anchor_view} if anchor_kind == "prompt" else set()
        ims = {anchor_view} if anchor_kind == "image" else set()
        for candidate in components:
            kind, view_index, component_id = candidate[:3]
            if kind == anchor_kind and view_index == anchor_view and component_id == anchor_component:
                continue
            iou = component_iou(anchor, candidate)
            if iou >= float(iou_threshold):
                matches.append((kind, view_index, float(iou)))
                (ps if kind == "prompt" else ims).add(view_index)
        ref = labels[bbox] == anchor_component
        id_region = ids[bbox]
        id_region[ref & (id_region == 0)] = next_id
        rows.append(RegionMatch(next_id, ref_count, len(ps), len(ims), tuple(matches)))
    return ids, rows


def region_frontier_loss(
    student_probability: torch.Tensor,
    frozen_views: torch.Tensor,
    region: torch.Tensor,
    uncertain: torch.Tensor,
    slack: float = 0.1,
) -> torch.Tensor:
    """Patch-intersection foreground-mass interval, averaged equally by region."""
    mask = region.detach().bool() & uncertain.detach().bool()
    valid_region_count = int(region.detach().bool().sum())
    if not bool(mask.any()):
        return student_probability.sum() * 0.0
    values = frozen_views.detach().float()
    sums = (values.flatten(1) * mask.flatten().float()).sum(dim=1)
    q20, median, q80 = torch.quantile(sums, torch.tensor([0.2, 0.5, 0.8], device=sums.device))
    scale = torch.maximum(median, median.new_tensor(1.0))
    lower = torch.clamp(q20 - float(slack) * scale, min=0.0)
    upper = torch.clamp(q80 + float(slack) * scale, max=float(valid_region_count))
    mass = (student_probability.float() * mask).sum()
    return (F.relu(lower - mass) + F.relu(mass - upper)) / scale


def protected_style_intervention(
    image: np.ndarray,
    valid: np.ndarray,
    protected_foreground: np.ndarray,
    spacing: tuple[float, float, float],
    scale: float,
    offset: float,
    radius_mm: float = 12.0,
    transition_mm: float = 3.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply smooth affine background change outside a physical-distance guard."""
    image = np.asarray(image)
    valid = np.asarray(valid, dtype=bool)
    foreground = np.asarray(protected_foreground, dtype=bool)
    if image.shape != valid.shape or image.shape != foreground.shape or len(spacing) != 3:
        raise ValueError("Image, valid ROI, foreground and spacing geometry must agree")
    distance = (distance_transform_edt(~foreground, sampling=tuple(float(x) for x in spacing))
                if foreground.any() else np.full(image.shape, np.inf, dtype=np.float64))
    # Exact mm ball support is represented by physical distance, including anisotropic spacing.
    guard = foreground | (distance <= float(radius_mm))
    if transition_mm <= 0:
        weight = (~guard & valid).astype(np.float32)
    else:
        ramp = np.clip((distance - float(radius_mm)) / float(transition_mm), 0.0, 1.0)
        weight = ramp.astype(np.float32) * (~guard & valid).astype(np.float32)
    changed = image * (1.0 + (float(scale) - 1.0) * weight) + float(offset) * weight
    result = np.where(valid, changed, image).astype(image.dtype, copy=False)
    if not np.array_equal(result[guard & valid], image[guard & valid]):
        raise RuntimeError("Protected values changed during style intervention")
    return result, weight
