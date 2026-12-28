"""Train-only, case-balanced local feature evidence for DWI Split variants.

The discriminator consumes multiscale frozen encoder features after subtracting
the nearby valid-tissue feature mean.  Its scores are evidence ranks, not lesion
probabilities.  Feature maps and thresholds are built offline and hash-bound to
the raw P cache before either training group can read them.
"""
from __future__ import annotations

import hashlib
import csv
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


DWI_FEATURE_GROUPS = {"DWI_Split_Feature", "DWI_Split_Feature_Conflict"}
FEATURE_CACHE_SCHEMA = "cue-sfda-dwi-local-relative-feature-v1"


def sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def fixed_gradient_reference(lab_dir: str | Path, route_path: str | Path) -> dict:
    """Return a hash-bound, case-balanced Recovery gradient scale from P-Split.

    Only optimizer-applied, non-auxiliary gradients from low-quality, raw-
    nonempty Train cases are used. Each logged aggregate is divided by the
    number of effective patches, summarized within case, then summarized
    across cases so case volume cannot dominate the A/B feature scale.
    """
    lab = Path(lab_dir).expanduser().resolve(strict=True)
    if lab.is_symlink() or not lab.is_dir():
        raise ValueError(f"Unsafe P-Split reference lab: {lab}")
    done_path = lab / "done.json"
    log_path = lab / "training.jsonl"
    resolved_path = lab / "resolved_config.json"
    for path in (done_path, log_path, resolved_path, Path(route_path)):
        if path.is_symlink() or not path.is_file():
            raise FileNotFoundError(f"P-Split gradient reference input is missing or unsafe: {path}")
    route_file = Path(route_path).resolve(strict=True)
    done = json.loads(done_path.read_text(encoding="utf-8"))
    if done.get("status") != "completed" or done.get("group") != "DWI_P_Split":
        raise ValueError("Gradient reference requires a completed DWI_P_Split run")
    checkpoint = Path(str(done.get("best_checkpoint_path", ""))).expanduser()
    if not checkpoint.is_absolute():
        checkpoint = lab / checkpoint
    checkpoint = checkpoint.resolve(strict=True)
    checkpoint_hash = sha256(checkpoint)
    if checkpoint_hash != done.get("best_checkpoint_sha256"):
        raise ValueError("P-Split best checkpoint hash differs from its done marker")

    selected_cases: set[str] = set()
    with route_file.open("r", encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            if (row.get("split") == "train" and row.get("assigned_branch") == "low" and
                    str(row.get("empty_prediction", "")) == "0"):
                selected_cases.add(str(row.get("case_id", "")))

    values_by_case: dict[str, list[float]] = {}
    with log_path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            record = json.loads(line)
            case_id = str(record.get("case_id", ""))
            if (case_id not in selected_cases or record.get("optimizer_step_executed") != 1 or
                    record.get("paired_auxiliary") is not None):
                continue
            try:
                effective = int(record.get("effective_patches", 0))
                recovery_norm = float(record["base_recovery_gradient_norms"]["recovery"])
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"Malformed P-Split gradient record at line {line_number}") from exc
            if effective <= 0 or not np.isfinite(recovery_norm) or recovery_norm <= 0:
                continue
            values_by_case.setdefault(case_id, []).append(recovery_norm / effective)

    per_case = {case_id: float(np.median(values))
                for case_id, values in sorted(values_by_case.items()) if values}
    if not per_case:
        raise ValueError("P-Split logs contain no eligible low-quality nonempty Train gradients")
    reference = float(np.median(list(per_case.values())))
    if not np.isfinite(reference) or reference <= 0:
        raise ValueError("P-Split case-balanced Recovery gradient reference is invalid")
    return {
        "source_lab": str(lab),
        "statistic": "median of per-case medians of recovery_norm/effective_patches",
        "reference_norm": reference,
        "case_count": len(per_case),
        "row_count": int(sum(len(values) for values in values_by_case.values())),
        "per_case_reference_norms": per_case,
        "source_hashes": {
            "done.json": sha256(done_path),
            "training.jsonl": sha256(log_path),
            "resolved_config.json": sha256(resolved_path),
            "case_route.csv": sha256(route_file),
            "best_checkpoint": checkpoint_hash,
        },
    }


def relative_feature_maps(
    features: tuple[torch.Tensor, ...] | list[torch.Tensor],
    valid_mask: torch.Tensor,
    spacing_mm: tuple[float, float, float] | list[float],
    *,
    background_radius_mm: float = 12.0,
    background_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, ...]:
    """Compute ``F_l(v) - mean(F_l(B(v)))`` at each encoder scale.

    ``valid_mask`` is a frozen organ prediction in input-image coordinates.
    The mean is a masked local average over reliable-background support with
    the configured physical radius. Outputs
    stay at native encoder resolutions to keep the 192-cube path bounded.
    """
    if not features or valid_mask.ndim != 5 or valid_mask.shape[1] != 1:
        raise ValueError("Expected multiscale [B,C,D,H,W] features and [B,1,D,H,W] valid mask")
    spacing = tuple(float(value) for value in spacing_mm)
    if len(spacing) != 3 or any(not np.isfinite(value) or value <= 0 for value in spacing):
        raise ValueError("Physical spacing must contain three finite positive values")
    if not np.isfinite(float(background_radius_mm)) or background_radius_mm <= 0:
        raise ValueError("Local background radius must be finite and positive")
    if background_mask is not None and background_mask.shape != valid_mask.shape:
        raise ValueError("Reliable-background mask must share input-image geometry")
    result = []
    for feature in features:
        if feature.ndim != 5 or feature.shape[0] != valid_mask.shape[0]:
            raise ValueError("Every encoder scale must be [B,C,D,H,W] with a matching batch")
        size = tuple(int(value) for value in feature.shape[-3:])
        ratio = tuple(valid_mask.shape[-3 + axis] / size[axis] for axis in range(3))
        spacing_low = tuple(spacing[axis] * ratio[axis] for axis in range(3))
        kernel = tuple(max(3, int(round(2.0 * background_radius_mm / step)) | 1)
                       for step in spacing_low)
        maximum_odd = tuple(max(1, extent if extent % 2 else extent - 1) for extent in size)
        kernel = tuple(min(value, maximum_odd[axis]) for axis, value in enumerate(kernel))
        kernel = tuple(value if value % 2 else max(1, value - 1) for value in kernel)
        padding = tuple(value // 2 for value in kernel)
        valid = F.adaptive_max_pool3d(valid_mask.float(), size) > 0
        valid_f = valid.to(dtype=torch.float32)
        background_source = valid_mask if background_mask is None else background_mask
        background = F.adaptive_max_pool3d(background_source.float(), size) > 0
        background_f = background.to(dtype=torch.float32)
        # Average-pool numerator and support separately so padding and predicted
        # non-organ space cannot shift the background reference. Compute one
        # channel block at a time: a full FP32 copy of a 3-D skip tensor plus
        # its pooled intermediates can exceed the memory budget on 10 GiB GPUs.
        denominator = F.avg_pool3d(background_f, kernel, stride=1, padding=padding,
                                   count_include_pad=False)
        output_dtype = torch.float16 if feature.device.type == "cuda" else torch.float32
        relative = torch.empty(feature.shape, dtype=output_dtype, device=feature.device)
        channel_chunk_size = 8
        for channel_start in range(0, int(feature.shape[1]), channel_chunk_size):
            channel_stop = min(channel_start + channel_chunk_size, int(feature.shape[1]))
            source = feature[:, channel_start:channel_stop].float()
            numerator = F.avg_pool3d(
                source * background_f, kernel, stride=1, padding=padding,
                count_include_pad=False,
            )
            local_mean = numerator / denominator.clamp_min(1e-6)
            block = (source - local_mean) * valid_f
            relative[:, channel_start:channel_stop].copy_(block.to(dtype=output_dtype))
            del source, numerator, local_mean, block
        result.append(relative)
    return tuple(result)


@dataclass(frozen=True)
class LinearFeatureHead:
    mean: np.ndarray
    scale: np.ndarray
    weight: np.ndarray
    bias: float
    positive_threshold: float
    negative_threshold: float
    score_scale: float
    training_case_count: int
    oof_metrics: dict

    def score(self, descriptors: np.ndarray) -> np.ndarray:
        values = np.asarray(descriptors, dtype=np.float32)
        if values.shape[-1] != self.weight.shape[0] or not np.isfinite(values).all():
            raise ValueError("Feature descriptors have an invalid width or contain non-finite values")
        return ((values - self.mean) / self.scale @ self.weight + self.bias).astype(np.float32)

    def confidence(self, scores: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        value = np.asarray(scores, dtype=np.float32)
        if not np.isfinite(value).all():
            raise FloatingPointError("Feature evidence scores must be finite")
        positive = 1.0 / (1.0 + np.exp(-np.clip((value - self.positive_threshold) / self.score_scale, -30, 30)))
        negative = 1.0 / (1.0 + np.exp(-np.clip((self.negative_threshold - value) / self.score_scale, -30, 30)))
        return positive.astype(np.float32), negative.astype(np.float32)


def _case_class_rows(samples_by_case: dict[str, tuple[np.ndarray, np.ndarray]]):
    rows = []
    dimension = None
    for case_id in sorted(samples_by_case):
        features, labels = samples_by_case[case_id]
        x = np.asarray(features, dtype=np.float64)
        y = np.asarray(labels, dtype=np.int8)
        if x.ndim != 2 or y.shape != (x.shape[0],) or not np.isfinite(x).all():
            raise ValueError(f"Invalid finite feature sample table for {case_id}")
        if not np.isin(y, (0, 1)).all():
            raise ValueError(f"Feature labels must be binary for {case_id}")
        if dimension is None:
            dimension = x.shape[1]
        if x.shape[1] != dimension:
            raise ValueError("Feature channel dimensions differ between cases")
        for label in (0, 1):
            class_values = x[y == label]
            if class_values.shape[0]:
                rows.append((case_id, label, class_values))
    cases = {case for case, label, _values in rows}
    if len(cases) < 3 or not {0, 1}.issubset({label for _, label, _values in rows}):
        raise ValueError("Case-held-out fitting requires at least three cases and both classes")
    return rows, int(dimension)


def _fit_linear_discriminant(rows, dimension: int, excluded_case: str | None = None,
                             ridge: float = 1e-2):
    selected = [(case, label, values) for case, label, values in rows if case != excluded_case]
    class_case_means = {0: [], 1: []}
    for _case, label, values in selected:
        class_case_means[label].append(values.mean(axis=0))
    if not class_case_means[0] or not class_case_means[1]:
        raise ValueError("A training fold is missing a positive or negative class")
    mean0 = np.mean(class_case_means[0], axis=0)
    mean1 = np.mean(class_case_means[1], axis=0)
    shared_mean = 0.5 * (mean0 + mean1)
    # Normalize channels with equal case/class weighting, then estimate a
    # regularized pooled within-class covariance with equal case contribution.
    variance_rows = []
    covariance = np.zeros((dimension, dimension), dtype=np.float64)
    for case, label, values in selected:
        centered = values - values.mean(axis=0, keepdims=True)
        if values.shape[0] > 1:
            covariance += centered.T @ centered / float(values.shape[0] - 1)
            variance_rows.append(np.mean(centered * centered, axis=0))
    case_class_count = max(1, len(selected))
    covariance /= case_class_count
    scale = np.sqrt(np.mean(np.stack(variance_rows), axis=0) + 1e-6) if variance_rows else np.ones(dimension)
    scale = np.maximum(scale, 1e-3)
    covariance_scaled = covariance / scale[:, None] / scale[None, :]
    covariance_scaled += np.eye(dimension, dtype=np.float64) * float(ridge)
    delta = (mean1 - mean0) / scale
    try:
        weight = np.linalg.solve(covariance_scaled, delta)
    except np.linalg.LinAlgError:
        weight = np.linalg.pinv(covariance_scaled) @ delta
    norm = float(np.linalg.norm(weight))
    if not np.isfinite(norm) or norm < 1e-10:
        raise ValueError("Local feature classes have no separable direction")
    weight /= norm
    # The returned scores standardize around ``shared_mean`` already, so the
    # equal-prior LDA boundary has zero intercept in this centered space.
    bias = 0.0
    return shared_mean, scale, weight, bias


def _roc_metrics(scores: np.ndarray, labels: np.ndarray) -> dict:
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int8)
    positives = int(y.sum())
    negatives = int(y.size - positives)
    if not positives or not negatives:
        return {"auroc": None, "auprc": None, "positive_count": positives, "negative_count": negatives}
    order = np.argsort(-s, kind="stable")
    sorted_y = y[order]
    tp = np.cumsum(sorted_y == 1)
    fp = np.cumsum(sorted_y == 0)
    recall = tp / positives
    precision = tp / np.maximum(tp + fp, 1)
    # Average precision (step integral) and Mann-Whitney AUROC with tie averaging.
    auprc = float(np.sum(precision[sorted_y == 1]) / positives)
    ranks = np.empty(y.size, dtype=np.float64)
    sorted_scores = s[order]
    left = 0
    while left < y.size:
        right = left + 1
        while right < y.size and sorted_scores[right] == sorted_scores[left]:
            right += 1
        ranks[order[left:right]] = y.size - 0.5 * (left + right - 1)
        left = right
    rank_sum = float(ranks[y == 1].sum())
    auroc = (rank_sum - positives * (positives + 1) / 2.0) / (positives * negatives)
    return {"auroc": float(auroc), "auprc": auprc,
            "positive_count": positives, "negative_count": negatives}


def sample_case_descriptors(relative_maps: tuple[torch.Tensor, ...] | list[torch.Tensor],
                            positive_mask: torch.Tensor, negative_mask: torch.Tensor, *,
                            maximum_per_class: int = 512, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    """Sample equal numbers of relative descriptors from each supplied case."""
    if maximum_per_class <= 0 or not relative_maps:
        raise ValueError("Feature sampling needs scales and a positive per-class limit")
    common = tuple(min(int(feature.shape[-3 + axis]) for feature in relative_maps) for axis in range(3))
    blocks = [F.interpolate(feature.float(), size=common, mode="trilinear", align_corners=False)
              for feature in relative_maps]
    descriptor = torch.cat(blocks, dim=1)
    pos = F.adaptive_max_pool3d(positive_mask.float(), common)[0, 0] > 0
    neg = F.adaptive_max_pool3d(negative_mask.float(), common)[0, 0] > 0
    if torch.any(pos & neg):
        neg &= ~pos
    generator = torch.Generator(device="cpu").manual_seed(int(seed))
    rows, labels = [], []
    flat = descriptor[0].permute(1, 2, 3, 0).reshape(-1, descriptor.shape[1]).detach().cpu()
    for label, mask in ((1, pos), (0, neg)):
        indices = torch.nonzero(mask.reshape(-1).cpu(), as_tuple=False).reshape(-1)
        if not indices.numel():
            continue
        if indices.numel() > maximum_per_class:
            order = torch.randperm(indices.numel(), generator=generator)[:maximum_per_class]
            indices = indices[order]
        rows.append(flat[indices].numpy())
        labels.append(np.full(indices.numel(), label, dtype=np.int8))
    if not rows:
        return np.empty((0, descriptor.shape[1]), dtype=np.float32), np.empty((0,), dtype=np.int8)
    return np.concatenate(rows).astype(np.float32), np.concatenate(labels)


def multiscale_feature_score(relative_maps: tuple[torch.Tensor, ...] | list[torch.Tensor],
                             head: LinearFeatureHead, output_shape: tuple[int, int, int]) -> torch.Tensor:
    """Apply a fitted linear head scale by scale without expanding channel maps."""
    if not relative_maps or sum(int(feature.shape[1]) for feature in relative_maps) != head.weight.size:
        raise ValueError("Relative-feature scales do not match the fitted head")
    total = None
    offset = 0
    for feature in relative_maps:
        channels = int(feature.shape[1])
        mean = torch.as_tensor(head.mean[offset:offset + channels], device=feature.device)[None, :, None, None, None]
        scale = torch.as_tensor(head.scale[offset:offset + channels], device=feature.device)[None, :, None, None, None]
        weight = torch.as_tensor(head.weight[offset:offset + channels], device=feature.device)[None, :, None, None, None]
        local = (((feature.float() - mean) / scale) * weight).sum(dim=1, keepdim=True)
        local = F.interpolate(local, size=output_shape, mode="trilinear", align_corners=False)
        total = local if total is None else total + local
        offset += channels
    return total + float(head.bias)


def fit_case_balanced_head(
    samples_by_case: dict[str, tuple[np.ndarray, np.ndarray]], *, ridge: float = 1e-2,
) -> LinearFeatureHead:
    """Fit an equal-case/equal-class LDA head and calibrate with leave-one-case-out scores."""
    rows, dimension = _case_class_rows(samples_by_case)
    oof_scores, oof_labels, oof_cases = [], [], []
    for case_id in sorted({row[0] for row in rows}):
        mean, scale, weight, bias = _fit_linear_discriminant(rows, dimension, case_id, ridge)
        x, y = samples_by_case[case_id]
        if np.asarray(x).shape[0]:
            scores = ((np.asarray(x, dtype=np.float64) - mean) / scale @ weight + bias)
            oof_scores.extend(scores.tolist())
            oof_labels.extend(np.asarray(y, dtype=np.int8).tolist())
            oof_cases.extend([case_id] * len(scores))
    score = np.asarray(oof_scores, dtype=np.float64)
    label = np.asarray(oof_labels, dtype=np.int8)
    metrics = _roc_metrics(score, label)
    neg = score[label == 0]
    pos = score[label == 1]
    # Keep only separated tails.  Taking the maximum upper quartile and the
    # minimum lower quartile makes overlap between class distributions widen
    # the uncertain band instead of deleting both candidate classes.
    positive_threshold = float(max(
        np.quantile(neg, 0.75, method="higher"),
        np.quantile(pos, 0.75, method="higher"),
    ))
    negative_threshold = float(min(
        np.quantile(neg, 0.25, method="lower"),
        np.quantile(pos, 0.25, method="lower"),
    ))
    spread = np.concatenate((np.abs(neg - positive_threshold), np.abs(pos - negative_threshold)))
    score_scale = max(float(np.median(spread)), 1e-3)
    mean, scale, weight, bias = _fit_linear_discriminant(rows, dimension, None, ridge)
    metrics.update({"fold": "leave_one_case_out", "case_count": len({row[0] for row in rows}),
                    "positive_threshold": positive_threshold,
                    "negative_threshold": negative_threshold,
                    "threshold_rule": "positive=max(Q75(OOF-background),Q75(OOF-lesion)); negative=min(Q25(OOF-background),Q25(OOF-lesion))",
                    "threshold_gap": float(negative_threshold - positive_threshold),
                    "thresholds_separable": bool(negative_threshold < positive_threshold),
                    "case_order_sha256": hashlib.sha256("\n".join(sorted({row[0] for row in rows})).encode()).hexdigest()})
    if positive_threshold <= negative_threshold:
        # A fully tied score distribution has no useful evidence. Keep the
        # thresholds disjoint while retaining a conservative background tail.
        positive_threshold = float(np.nextafter(np.float32(negative_threshold), np.float32(np.inf)))
    metrics["threshold_gap"] = float(positive_threshold - negative_threshold)
    metrics["thresholds_separable"] = bool(negative_threshold < positive_threshold)
    return LinearFeatureHead(mean.astype(np.float32), scale.astype(np.float32), weight.astype(np.float32),
                             bias, positive_threshold, negative_threshold, score_scale,
                             len({row[0] for row in rows}), metrics)


def candidate_masks(
    scores: np.ndarray,
    prediction: np.ndarray,
    valid_mask: np.ndarray,
    *,
    positive_threshold: float,
    negative_threshold: float,
    view_spread: np.ndarray | None = None,
    max_view_spread: float = float("inf"),
) -> tuple[np.ndarray, np.ndarray]:
    """Select confident FN/FP regions across the whole frozen organ prediction."""
    score = np.asarray(scores, dtype=np.float32)
    probability = np.asarray(prediction, dtype=np.float32)
    valid = np.asarray(valid_mask, dtype=bool)
    if score.shape != probability.shape or valid.shape != score.shape:
        raise ValueError("Feature score, prediction, and organ mask must share geometry")
    if not all(np.isfinite(value).all() for value in (score, probability)):
        raise FloatingPointError("Non-finite feature candidate input")
    if not float(positive_threshold) > float(negative_threshold):
        raise ValueError("Strong foreground and background feature thresholds must be disjoint")
    stable = np.ones(score.shape, dtype=bool)
    if view_spread is not None:
        spread = np.asarray(view_spread, dtype=np.float32)
        if spread.shape != score.shape or not np.isfinite(spread).all():
            raise ValueError("Aligned feature view spread has invalid geometry or values")
        stable = spread <= float(max_view_spread)
    positive = valid & stable & (score >= float(positive_threshold)) & (probability < 0.5)
    negative = valid & stable & (score <= float(negative_threshold)) & (probability >= 0.5)
    if np.any(positive & negative):
        raise AssertionError("Feature positive and negative regions overlap")
    return positive, negative


def feature_region_loss(
    logits: torch.Tensor,
    positive_mask: torch.Tensor,
    negative_mask: torch.Tensor,
    positive_target: torch.Tensor,
    negative_target: torch.Tensor,
) -> tuple[torch.Tensor, dict]:
    """Equalize positive and negative soft-supervision contributions."""
    if logits.shape != positive_mask.shape or logits.shape != negative_mask.shape:
        raise ValueError("Feature masks must match student logits")
    if positive_target.shape != logits.shape or negative_target.shape != logits.shape:
        raise ValueError("Feature soft targets must match student logits")
    if torch.any(positive_mask.bool() & negative_mask.bool()):
        raise ValueError("Feature positive and negative masks must be disjoint")
    terms = []
    details = {"positive_voxels": int(positive_mask.sum().detach()),
               "negative_voxels": int(negative_mask.sum().detach())}
    for name, mask, target in (("positive", positive_mask.bool(), positive_target),
                               ("negative", negative_mask.bool(), negative_target)):
        if bool(mask.any()):
            selected_target = target.float().detach().clamp(0.0, 1.0)[mask]
            selected_logits = logits.float()[mask]
            term = F.binary_cross_entropy_with_logits(selected_logits, selected_target, reduction="mean")
            terms.append(term)
            details[f"{name}_loss"] = float(term.detach())
        else:
            details[f"{name}_loss"] = None
    if terms:
        loss = torch.stack(terms).mean()
    else:
        loss = logits.sum() * 0.0
    details["loss"] = float(loss.detach())
    details["active"] = bool(terms)
    return loss, details


def subtract_conflicting_background(reliable_background: np.ndarray,
                                    positive_candidates: np.ndarray) -> tuple[np.ndarray, dict]:
    """Remove only actual N1 reliable-background voxels covered by strong FN evidence."""
    background = np.asarray(reliable_background, dtype=bool)
    candidates = np.asarray(positive_candidates, dtype=bool)
    if background.shape != candidates.shape:
        raise ValueError("Conflict candidate and reliable-background geometry differ")
    removed = background & candidates
    updated = background & ~candidates
    return updated, {"candidate_voxels": int(candidates.sum()),
                     "reliable_background_before": int(background.sum()),
                     "reliable_background_removed": int(removed.sum()),
                     "reliable_background_after": int(updated.sum()),
                     "changed_n1_background": bool(removed.any())}


class DWIFeatureCache:
    """Read-only feature evidence maps verified against a Train-only manifest."""

    def __init__(self, cache_dir: str | Path, *, pair_manifest_sha256: str,
                 source_model_identity: str, split_sha256: str, prompts: list[str]):
        self.cache_dir = Path(cache_dir).expanduser().absolute()
        current = Path(self.cache_dir.anchor)
        for component in self.cache_dir.parts[1:]:
            current = current / component
            if current.is_symlink():
                raise ValueError(f"Feature cache path contains a symlink: {current}")
        manifest_path = self.cache_dir / "manifest.json"
        if not manifest_path.is_file() or manifest_path.is_symlink():
            raise FileNotFoundError(f"Feature cache manifest missing or unsafe: {manifest_path}")
        self.manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        expected = {"schema": FEATURE_CACHE_SCHEMA, "status": "ready", "gt_used": False,
                    "pair_manifest_sha256": pair_manifest_sha256,
                    "source_model_identity": source_model_identity,
                    "split_sha256": split_sha256, "prompts": list(prompts)}
        if any(self.manifest.get(key) != value for key, value in expected.items()):
            raise ValueError("DWI feature cache is not bound to this raw pair/model/split/prompt contract")
        if self.manifest.get("threshold_source") != "Train101 case-held-out only":
            raise ValueError("Feature thresholds were not declared Train101-only")
        self.asset_hash = sha256(manifest_path)
        self.cases = self.manifest.get("cases")
        if not isinstance(self.cases, dict):
            raise ValueError("Feature manifest has no case map")
        self._loaded_case = None
        self._loaded_arrays = None
        self._loaded_metadata = None
        for case_id, row in self.cases.items():
            path = self.cache_dir / "cases" / f"{case_id.removesuffix('.nii.gz')}.npz"
            if path.is_symlink() or not path.is_file() or sha256(path) != row.get("sha256"):
                raise ValueError(f"Feature case cache hash mismatch: {path}")

    def arrays(self, case_id: str) -> dict[str, np.ndarray]:
        row = self.cases.get(case_id)
        if row is None:
            raise KeyError(f"Feature cache does not contain case {case_id}")
        if case_id != self._loaded_case:
            path = self.cache_dir / "cases" / f"{case_id.removesuffix('.nii.gz')}.npz"
            if path.is_symlink() or not path.is_file() or sha256(path) != row.get("sha256"):
                raise ValueError(f"Feature case cache changed after preflight: {path}")
            with np.load(path, allow_pickle=False) as archive:
                arrays = {key: archive[key].copy() for key in archive.files if key != "metadata"}
                metadata = json.loads(str(archive["metadata"].item()))
            if (metadata.get("case_id") != case_id or metadata.get("gt_used") is not False or
                    tuple(metadata.get("roi_shape", ())) != tuple(arrays.get("valid", ()).shape) or
                    len(metadata.get("roi_slicer", ())) != 3):
                raise ValueError(f"Feature case metadata/geometry mismatch: {path}")
            required = {"score", "view_spread", "positive_confidence", "negative_confidence",
                        "positive_candidate", "negative_candidate", "valid"}
            if not required.issubset(arrays) or any(not np.isfinite(arrays[key]).all() for key in required - {"valid"}):
                raise ValueError(f"Feature case cache fields are incomplete or non-finite: {path}")
            if any(arrays[key].shape != arrays["valid"].shape for key in required):
                raise ValueError(f"Feature case cache fields have mismatched ROI geometry: {path}")
            self._loaded_case, self._loaded_arrays, self._loaded_metadata = case_id, arrays, metadata
        return self._loaded_arrays

    def metadata(self, case_id: str) -> dict:
        self.arrays(case_id)
        return dict(self._loaded_metadata)
