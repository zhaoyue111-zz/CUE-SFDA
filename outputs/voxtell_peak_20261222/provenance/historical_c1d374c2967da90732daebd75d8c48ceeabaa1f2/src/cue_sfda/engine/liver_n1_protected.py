from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


def split_train_validation(
    train_cases,
    partition_csv: str | Path,
    *,
    seed: int = 42,
    validation_high: int = 12,
    validation_low: int = 8,
):
    """Create a deterministic High/Low-stratified internal holdout from Train101."""
    with Path(partition_csv).open(newline="", encoding="utf-8") as handle:
        route = {row["case_id"]: row["assigned_branch"] for row in csv.DictReader(handle)}
    if set(route) != {case.name for case in train_cases}:
        raise ValueError("High/Low partition does not exactly match Train101")
    generator = np.random.default_rng(int(seed))
    validation_names: set[str] = set()
    for branch, count in (("high", int(validation_high)), ("low", int(validation_low))):
        candidates = sorted(case.name for case in train_cases if route[case.name] == branch)
        if len(candidates) < count:
            raise ValueError(f"Not enough {branch} cases for internal validation: {len(candidates)} < {count}")
        chosen = generator.choice(candidates, size=count, replace=False)
        validation_names.update(str(value) for value in chosen)
    fitting = [case for case in train_cases if case.name not in validation_names]
    validation = [case for case in train_cases if case.name in validation_names]
    if len(fitting) + len(validation) != len(train_cases):
        raise AssertionError("Train/validation split lost cases")
    return fitting, validation, sorted(validation_names)


def normalized_binary_entropy(probability: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(probability, dtype=np.float32), 1e-6, 1.0 - 1e-6)
    return -(p * np.log2(p) + (1.0 - p) * np.log2(1.0 - p))


def reliable_background_mask(
    original: np.ndarray,
    image_views: np.ndarray,
    prompt_views: np.ndarray,
    *,
    source_max: float = 0.05,
    multiview_max: float = 0.1,
    prompt_uncertainty_max: float = 0.1,
) -> np.ndarray:
    """Conservative fixed background evidence from frozen source views only."""
    p0 = np.asarray(original, dtype=np.float32).squeeze()
    image = np.asarray(image_views, dtype=np.float32)
    prompts = np.asarray(prompt_views, dtype=np.float32)
    if image.ndim != 4 or prompts.ndim != 4 or image.shape[1:] != p0.shape or prompts.shape[1:] != p0.shape:
        raise ValueError("Source probability views and Original ROI geometry differ")
    max_multiview = np.maximum(image.max(axis=0), prompts.max(axis=0))
    prompt_uncertainty = normalized_binary_entropy(prompts.mean(axis=0))
    return (
        (p0 < float(source_max))
        & (max_multiview < float(multiview_max))
        & (prompt_uncertainty < float(prompt_uncertainty_max))
    )


def source_foreground_dilation(
    original: np.ndarray,
    spacing: tuple[float, float, float],
    radius_mm: float,
) -> np.ndarray:
    from scipy.ndimage import distance_transform_edt

    p0 = np.asarray(original, dtype=np.float32).squeeze()
    if p0.ndim != 3 or len(spacing) != 3 or any(float(v) <= 0 for v in spacing):
        raise ValueError("Expected a 3D source ROI and positive 3D spacing")
    foreground = p0 >= 0.5
    if not foreground.any():
        return np.zeros_like(foreground)
    distance = distance_transform_edt(~foreground, sampling=tuple(float(v) for v in spacing))
    return distance <= float(radius_mm)


def protected_high_weights(target: torch.Tensor, reliability: torch.Tensor, foreground_weight: float, threshold: float = 0.5):
    if float(foreground_weight) <= 0:
        raise ValueError("high_foreground_weight must be positive")
    foreground = target.detach() >= float(threshold)
    factor = torch.where(
        foreground,
        torch.as_tensor(float(foreground_weight), dtype=reliability.dtype, device=reliability.device),
        torch.ones((), dtype=reliability.dtype, device=reliability.device),
    )
    return reliability.float() * factor.float(), foreground


def protected_balanced_bce_from_logits(logits: torch.Tensor, target: torch.Tensor, reliability: torch.Tensor, foreground_weight: float = 1.0, threshold: float = 0.5, background_focus=None, background_boost: float = 0.0) -> torch.Tensor:
    """Balanced BCE with a normalized class-level foreground multiplier."""
    element = F.binary_cross_entropy_with_logits(logits.float(), target.float(), reduction="none")
    positive = target.detach() >= float(threshold)
    terms = []
    if bool(positive.any()):
        terms.append((element * reliability.float())[positive].sum() / reliability.float()[positive].sum().clamp_min(1.0))
    background_weight = reliability.float()
    if background_focus is not None and float(background_boost) > 0:
        focus = background_focus.bool()
        while focus.ndim < target.ndim:
            focus = focus.unsqueeze(0)
        background_weight = background_weight * torch.where(
            (~positive) & focus,
            torch.as_tensor(1.0 + float(background_boost), device=target.device, dtype=target.dtype),
            torch.ones((), device=target.device, dtype=target.dtype),
        )
    if bool((~positive).any()):
        terms.append((element * background_weight)[~positive].sum() / background_weight[~positive].sum().clamp_min(1.0))
    if not terms:
        return element.sum() * 0.0
    if len(terms) == 1:
        return terms[0]
    positive_term, background_term = terms
    fg = float(foreground_weight)
    return (fg * positive_term + background_term) / (fg + 1.0)


def protected_high_bce(logits, target, reliability, foreground_weight=1.0, threshold=0.5, balanced=True, background_focus=None, background_boost=0.0):
    """P3a BCE with a foreground class multiplier, opt-in for liver protection."""
    if balanced:
        return protected_balanced_bce_from_logits(logits, target, reliability, foreground_weight, threshold, background_focus, background_boost)
    element = F.binary_cross_entropy_with_logits(logits.float(), target.float(), reduction="none")
    positive = target.detach() >= float(threshold)
    class_weight = torch.where(positive, float(foreground_weight), 1.0).to(element.device, element.dtype)
    if background_focus is not None and float(background_boost) > 0:
        focus = background_focus.bool()
        while focus.ndim < target.ndim:
            focus = focus.unsqueeze(0)
        class_weight = class_weight * torch.where(
            (~positive) & focus, 1.0 + float(background_boost), 1.0
        ).to(device=element.device, dtype=element.dtype)
    weight = reliability.float() * class_weight
    return (element * weight).sum() / weight.sum().clamp_min(1.0)


def protected_high_bce_probability(probability, target, reliability, foreground_weight=1.0, threshold=0.5, background_focus=None, background_boost=0.0):
    element = F.binary_cross_entropy(probability.float().clamp(1e-6, 1.0 - 1e-6), target.float(), reduction="none")
    positive = target.detach() >= float(threshold)
    weight = reliability.float()
    terms = []
    if bool(positive.any()):
        terms.append((element[positive] * weight[positive]).sum() / weight[positive].sum().clamp_min(1.0))
    if bool((~positive).any()):
        bg_weight = weight
        if background_focus is not None and float(background_boost) > 0:
            focus = background_focus.bool()
            while focus.ndim < target.ndim:
                focus = focus.unsqueeze(0)
            bg_weight = weight * torch.where((~positive) & focus, 1.0 + float(background_boost), 1.0).to(weight.dtype)
        terms.append((element[~positive] * bg_weight[~positive]).sum() / bg_weight[~positive].sum().clamp_min(1.0))
    if not terms:
        return element.sum() * 0.0
    if len(terms) == 1:
        return terms[0]
    fg = float(foreground_weight)
    return (fg * terms[0] + terms[1]) / (fg + 1.0)


def patch_foreground_volume_loss(student_logits, source_probability, *, margin: float, minimum_source_voxels: int = 64, valid_region=None):
    """Patch-local upper-volume penalty; empty/low-quality P0 patches are skipped."""
    source = source_probability.detach().float().to(student_logits.device)
    student = torch.sigmoid(student_logits.float())
    if source.shape != student.shape:
        raise ValueError(f"P0/student patch shape mismatch: {tuple(source.shape)} vs {tuple(student.shape)}")
    valid = torch.ones_like(source, dtype=torch.bool) if valid_region is None else valid_region.bool().to(student.device)
    while valid.ndim < source.ndim:
        valid = valid.unsqueeze(0)
    if valid.shape != source.shape:
        raise ValueError(f"Valid ROI and P0 patch differ: {tuple(valid.shape)} vs {tuple(source.shape)}")
    if int(((source >= 0.5) & valid).sum().item()) < int(minimum_source_voxels):
        return student_logits.sum() * 0.0, float("nan"), False
    ratio = (student * valid).sum() / (source * valid).sum().clamp_min(1e-6)
    loss = F.relu(ratio - (1.0 + float(margin))).square()
    return loss, float(ratio.detach()), True


def reliable_background_loss(student_logits, reliable_background):
    mask = reliable_background.bool()
    while mask.ndim < student_logits.ndim:
        mask = mask.unsqueeze(0)
    if not bool(mask.any()):
        return student_logits.sum() * 0.0, 0
    element = F.binary_cross_entropy_with_logits(
        student_logits.float(), torch.zeros_like(student_logits, dtype=torch.float32), reduction="none"
    )
    return element[mask].mean(), int(mask.sum().item())


def outside_source_loss(student_logits, dilated_source_mask, valid_region=None):
    outside = ~dilated_source_mask.bool()
    while outside.ndim < student_logits.ndim:
        outside = outside.unsqueeze(0)
    if valid_region is not None:
        valid = valid_region.bool()
        while valid.ndim < student_logits.ndim:
            valid = valid.unsqueeze(0)
        outside &= valid
    if not bool(outside.any()):
        return student_logits.sum() * 0.0, 0
    probability = torch.sigmoid(student_logits.float())
    return probability[outside].square().mean(), int(outside.sum().item())


class ProtectedSourceCache:
    """One-case CPU cache for immutable P0 maps used by protected P3a/N1 losses."""

    def __init__(self, cache_dir: str | Path, source_probability_dir: str | Path, cases):
        self.cache_dir = Path(cache_dir).expanduser().resolve()
        self.source_probability_dir = Path(source_probability_dir).expanduser().resolve()
        self.case_names = {case.name for case in cases}
        self.case_name = None
        self.arrays = None
        self.metadata = None

    @staticmethod
    def _cid(case):
        name = case.name if hasattr(case, "name") else str(case)
        return name[:-7] if name.lower().endswith(".nii.gz") else Path(name).stem

    def load(self, case):
        if self.case_name != case.name:
            source_path = self.source_probability_dir / f"{self._cid(case)}.npz"
            with np.load(source_path, allow_pickle=False) as payload:
                self.original = np.asarray(payload["original"], dtype=np.float32).squeeze().copy()
                self.source_metadata = json.loads(str(payload["metadata"].item()))
            self.original_padded = np.zeros(tuple(self.source_metadata["padded_shape"]), dtype=np.float32)
            source_roi = tuple(slice(int(a), int(b)) for a, b in self.source_metadata["roi_slicer"])
            self.original_padded[source_roi] = self.original
            self.valid_mask = np.zeros(tuple(self.source_metadata["padded_shape"]), dtype=np.bool_)
            self.valid_mask[source_roi] = True
            self.metadata = self.source_metadata
            self.arrays = {}
            path = self.cache_dir / "reliable_background" / f"{self._cid(case)}.npz"
            if path.is_file():
                with np.load(path, allow_pickle=False) as payload:
                    self.arrays = {name: payload[name].copy() for name in payload.files if name != "metadata"}
                    protected_metadata = json.loads(str(payload["metadata"].item()))
                self.metadata = protected_metadata
                if protected_metadata.get("roi_slicer") != self.source_metadata.get("roi_slicer"):
                    raise ValueError(f"Protected mask/P0 ROI mismatch: {case.name}")
            self.case_name = case.name
        return self.arrays, self.metadata

    def patch(self, key, case, slicer, device):
        arrays, _ = self.load(case)
        if key not in arrays:
            path = self.cache_dir / key / f"{self._cid(case)}.npz"
            if not path.is_file():
                raise FileNotFoundError(path)
            with np.load(path, allow_pickle=False) as payload:
                array_name = "source_dilated_foreground" if key.startswith("source_dilation_") else key
                values = np.asarray(payload[array_name]).copy()
                metadata = json.loads(str(payload["metadata"].item()))
            if metadata.get("case_id") != case.name:
                raise ValueError(f"Protected map case mismatch: {path}")
            arrays[key] = values
        else:
            values = arrays[key]
        patch = np.ascontiguousarray(values[slicer])
        return torch.from_numpy(patch).to(device=device, non_blocking=True)

    def original_patch(self, case, slicer, device):
        """Return P0 probabilities aligned to the padded training volume."""
        self.load(case)
        return torch.from_numpy(np.ascontiguousarray(self.original_padded[slicer])).unsqueeze(0).unsqueeze(0).to(device=device, non_blocking=True)

    def reliable_background_patch(self, case, slicer, device):
        return self.patch("reliable_background", case, slicer, device).bool().unsqueeze(0).unsqueeze(0)

    def dilation_patch(self, case, slicer, device, radius_mm: float):
        key = f"source_dilation_{float(radius_mm):g}mm"
        return self.patch(key, case, slicer, device).bool().unsqueeze(0).unsqueeze(0)

    def valid_patch(self, case, slicer, device):
        self.load(case)
        return torch.from_numpy(np.ascontiguousarray(self.valid_mask[slicer])).unsqueeze(0).unsqueeze(0).to(device=device, non_blocking=True)

    def source_roi(self, case):
        self.load(case)
        return self.original, self.source_metadata


def stable_fingerprint(value: dict) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), default=str).encode()
    return hashlib.sha256(encoded).hexdigest()
