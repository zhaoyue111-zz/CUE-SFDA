"""Hierarchical cross-modal Dice consistency (HCDC) primitives.

The functions in this module are deliberately independent of ground truth.
They operate on aligned foreground-probability views with shape ``(K, D, H,
W)`` and return uncertainty maps ``U = 1 - C``.  Evaluation code may use GT,
but uncertainty construction must not.
"""
from __future__ import annotations

from itertools import combinations
from typing import Iterator, Literal

import numpy as np
from scipy.ndimage import uniform_filter


DiceKind = Literal["hard", "fg", "classaware", "symmetric"]


def _pairs(left: int, right: int | None = None) -> Iterator[tuple[int, int]]:
    if right is None:
        yield from combinations(range(left), 2)
    else:
        for i in range(left):
            for j in range(right):
                yield i, j


def smoothed_square_dice(p: np.ndarray, q: np.ndarray, epsilon: float = 1e-6) -> np.ndarray:
    """Squared-denominator Soft Dice with symmetric numerator smoothing."""
    p = np.asarray(p, dtype=np.float32)
    q = np.asarray(q, dtype=np.float32)
    eps = np.float32(epsilon)
    return (np.float32(2) * p * q + eps) / (p * p + q * q + eps)


def pointwise_pair_consistency(
    p: np.ndarray,
    q: np.ndarray,
    kind: DiceKind,
    original: np.ndarray | None = None,
    epsilon: float = 1e-6,
    threshold: float = 0.5,
) -> np.ndarray:
    """One aligned view-pair consistency map."""
    p = np.asarray(p, dtype=np.float32)
    q = np.asarray(q, dtype=np.float32)
    if kind == "hard":
        return ((p >= threshold) == (q >= threshold)).astype(np.float32)
    if kind == "fg":
        return smoothed_square_dice(p, q, epsilon)
    if kind == "classaware":
        if original is None:
            raise ValueError("class-aware Dice requires the standard-prompt original")
        foreground = np.asarray(original) >= threshold
        rp = np.where(foreground, p, np.float32(1) - p)
        rq = np.where(foreground, q, np.float32(1) - q)
        return smoothed_square_dice(rp, rq, epsilon)
    if kind == "symmetric":
        eps = np.float32(epsilon)
        numerator = np.float32(2) * (p * q + (np.float32(1) - p) * (np.float32(1) - q)) + eps
        denominator = p*p + q*q + (np.float32(1)-p)**2 + (np.float32(1)-q)**2 + eps
        return numerator / denominator
    raise ValueError(f"Unsupported Dice kind: {kind}")


def _local_sum(array: np.ndarray, kernel_size: int) -> np.ndarray:
    if kernel_size < 1 or kernel_size % 2 != 1:
        raise ValueError("kernel_size must be a positive odd integer")
    if kernel_size == 1:
        return np.asarray(array, dtype=np.float32)
    # uniform_filter is a separable box filter.  Multiplication restores sums;
    # constant padding excludes data outside the valid cropped ROI.
    return uniform_filter(
        np.asarray(array, dtype=np.float32), size=kernel_size, mode="constant", cval=0.0
    ) * np.float32(kernel_size ** 3)


def local_pair_consistency(
    p: np.ndarray,
    q: np.ndarray,
    kind: Literal["fg", "classaware", "symmetric"],
    original: np.ndarray | None = None,
    kernel_size: int = 3,
    epsilon: float = 1e-6,
    threshold: float = 0.5,
) -> np.ndarray:
    """ROI-aware local Dice for one pair without constructing sliding windows."""
    p = np.asarray(p, dtype=np.float32)
    q = np.asarray(q, dtype=np.float32)
    eps = np.float32(epsilon)

    def dice_for(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        numerator = np.float32(2) * _local_sum(a*b, kernel_size) + eps
        denominator = _local_sum(a*a + b*b, kernel_size) + eps
        return np.clip(numerator / denominator, 0.0, 1.0)

    if kind == "fg":
        return dice_for(p, q)
    if kind == "classaware":
        if original is None:
            raise ValueError("class-aware Dice requires the standard-prompt original")
        fg = dice_for(p, q)
        bg = dice_for(np.float32(1)-p, np.float32(1)-q)
        return np.where(np.asarray(original) >= threshold, fg, bg).astype(np.float32)
    if kind == "symmetric":
        numerator = np.float32(2) * _local_sum(
            p*q + (np.float32(1)-p)*(np.float32(1)-q), kernel_size
        ) + eps
        denominator = _local_sum(
            p*p + q*q + (np.float32(1)-p)**2 + (np.float32(1)-q)**2,
            kernel_size,
        ) + eps
        return np.clip(numerator / denominator, 0.0, 1.0)
    raise ValueError(f"Unsupported local Dice kind: {kind}")


def pairwise_uncertainty(
    left_views: np.ndarray,
    kind: DiceKind,
    original: np.ndarray | None = None,
    epsilon: float = 1e-6,
    kernel_size: int = 1,
    right_views: np.ndarray | None = None,
    threshold: float = 0.5,
) -> np.ndarray:
    """Mean pair uncertainty within a group or across two modality groups.

    The accumulation is streaming: only one pair map and the running sum are
    resident in addition to the input views.
    """
    left = np.asarray(left_views, dtype=np.float32)
    right = None if right_views is None else np.asarray(right_views, dtype=np.float32)
    if left.ndim != 4 or (right is not None and right.ndim != 4):
        raise ValueError("views must have shape (K,D,H,W)")
    pair_iter = _pairs(len(left), None if right is None else len(right))
    total = np.zeros(left.shape[1:], dtype=np.float32)
    count = 0
    for i, j in pair_iter:
        q = left[j] if right is None else right[j]
        if kernel_size == 1:
            c = pointwise_pair_consistency(left[i], q, kind, original, epsilon, threshold)
        else:
            if kind == "hard":
                raise ValueError("Local hard Dice is not part of the HCDC protocol")
            c = local_pair_consistency(left[i], q, kind, original, kernel_size, epsilon, threshold)
        total += np.float32(1) - c
        count += 1
    if not count:
        raise ValueError("At least one view pair is required")
    total /= np.float32(count)
    return np.clip(total, 0.0, 1.0)


def modality_components(
    image_views: np.ndarray,
    prompt_views: np.ndarray,
    kind: DiceKind,
    original: np.ndarray,
    epsilon: float = 1e-6,
    kernel_size: int = 1,
    threshold: float = 0.5,
) -> dict[str, np.ndarray]:
    """Return separately normalized image, prompt, and cross uncertainties."""
    kwargs = dict(kind=kind, original=original, epsilon=epsilon,
                  kernel_size=kernel_size, threshold=threshold)
    return {
        "II": pairwise_uncertainty(image_views, **kwargs),
        "TT": pairwise_uncertainty(prompt_views, **kwargs),
        "IT": pairwise_uncertainty(image_views, right_views=prompt_views, **kwargs),
    }


def fuse_components(
    components: dict[str, np.ndarray],
    lambda_image: float,
    lambda_prompt: float,
    lambda_cross: float,
) -> np.ndarray:
    weights = np.asarray([lambda_image, lambda_prompt, lambda_cross], dtype=np.float64)
    if np.any(weights < 0) or not np.isclose(weights.sum(), 1.0, atol=1e-8):
        raise ValueError("fusion weights must be non-negative and sum to one")
    return np.asarray(
        weights[0]*components["II"] + weights[1]*components["TT"] + weights[2]*components["IT"],
        dtype=np.float32,
    )


def global_pairwise_square_dice(
    left_views: np.ndarray,
    right_views: np.ndarray | None = None,
    epsilon: float = 0.0,
) -> float:
    """Mean global squared-denominator Dice, with epsilon once per pair."""
    left = np.asarray(left_views, dtype=np.float64)
    right = None if right_views is None else np.asarray(right_views, dtype=np.float64)
    scores = []
    for i, j in _pairs(len(left), None if right is None else len(right)):
        q = left[j] if right is None else right[j]
        numerator = 2.0*float(np.sum(left[i]*q, dtype=np.float64)) + float(epsilon)
        denominator = float(np.sum(left[i]*left[i] + q*q, dtype=np.float64)) + float(epsilon)
        scores.append(1.0 if denominator == 0.0 else numerator/denominator)
    if not scores:
        raise ValueError("At least one pair is required")
    return float(np.mean(scores))


def aggregate_pointwise_pair(
    p: np.ndarray,
    q: np.ndarray,
    epsilon_global: float = 0.0,
) -> tuple[float, float]:
    """Direct global Dice and its exact pointwise weighted reconstruction.

    ``epsilon_global / N`` is assigned to each of the N voxels, so summing the
    point weights recovers a global definition that adds epsilon exactly once.
    """
    p = np.asarray(p, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    n = p.size
    epsilon_v = float(epsilon_global) / n if n else 0.0
    weight = p*p + q*q + epsilon_v
    numerator = 2.0*p*q + epsilon_v
    local = np.divide(numerator, weight, out=np.ones_like(weight), where=weight != 0)
    reconstructed = float(np.sum(weight*local, dtype=np.float64)/np.sum(weight, dtype=np.float64)) if np.any(weight) else 1.0
    direct_denominator = float(np.sum(p*p+q*q, dtype=np.float64)) + float(epsilon_global)
    direct = ((2.0*float(np.sum(p*q, dtype=np.float64)) + float(epsilon_global))/direct_denominator
              if direct_denominator else 1.0)
    return direct, reconstructed


def normalized_predictive_entropy(views: np.ndarray, epsilon: float = 1e-8) -> np.ndarray:
    """Bernoulli predictive entropy in bits, already normalized to [0, 1]."""
    mean = np.asarray(views, dtype=np.float64).mean(axis=0)
    mean = np.clip(mean, epsilon, 1.0-epsilon)
    return (-(mean*np.log2(mean)+(1.0-mean)*np.log2(1.0-mean))).astype(np.float32)

