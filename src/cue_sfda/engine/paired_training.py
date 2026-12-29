"""Fixed raw-reference paired interventions for same-location lesion recovery.

The asset builder creates each intervention once from the frozen raw model.
Training only reads those assets; it never changes the main Local Dice input or
reselects regions from the adapted student.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage


PAIR_GROUPS = {"DWI_J", "DWI_R", "DWI_P"}
PAIR_METHODS = {"DWI_R", "DWI_P"}
PAIR_CACHE_SCHEMA = "cue-sfda-same-location-pairs-v1"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def case_cache_id(name: str) -> str:
    return name[:-7] if name.lower().endswith(".nii.gz") else Path(name).stem


def supported_core(main_probability: np.ndarray, prompt_views: np.ndarray,
                   image_views: np.ndarray, reliable_foreground: np.ndarray,
                   *, threshold: float = 0.5) -> list[tuple[np.ndarray, np.ndarray]]:
    """Return (3-D component, supported core) pairs in frozen raw geometry."""
    main = np.asarray(main_probability, dtype=np.float32)
    prompts = np.asarray(prompt_views, dtype=np.float32)
    images = np.asarray(image_views, dtype=np.float32)
    reliable_fg = np.asarray(reliable_foreground, dtype=bool)
    prompt_count = int(prompts.shape[0]) if prompts.ndim == 4 else 0
    if main.ndim != 3 or prompt_count < 2 or prompts.shape != (prompt_count, *main.shape) or images.shape != (10, *main.shape):
        raise ValueError("Raw main, prompt, image, and R_fg fields have incompatible shapes")
    if reliable_fg.shape != main.shape:
        raise ValueError("R_fg and raw prediction geometry differ")
    if not all(np.isfinite(value).all() for value in (main, prompts, images)):
        raise FloatingPointError("Non-finite frozen raw prediction in pair-cache input")
    labels, count = ndimage.label(main >= float(threshold))
    prompt_support_minimum = max(1, int(np.ceil(0.75 * prompt_count)))
    prompt_support = (prompts >= float(threshold)).sum(axis=0) >= prompt_support_minimum
    image_support = (images >= float(threshold)).sum(axis=0) >= 6
    result = []
    for label_id in range(1, int(count) + 1):
        component = labels == label_id
        core = component & reliable_fg & prompt_support & image_support
        if np.any(core):
            result.append((component, core))
    return result


def local_background_replacement(image: np.ndarray, domain: np.ndarray,
                                 stable_background: np.ndarray, all_domains: np.ndarray,
                                 valid_mask: np.ndarray,
                                 spacing_mm: tuple[float, float, float], *,
                                 background_radius_mm: float = 12.0,
                                 feather_width_mm: float = 3.0,
                                 minimum_background_voxels: int = 64
                                 ) -> tuple[np.ndarray, np.ndarray, dict] | None:
    """Replace a domain using nearby stable tissue and a cosine feather band.

    A normalized Gaussian interpolation estimates the local background field.
    The nearest stable-tissue residual supplies matched local texture. Blending
    is one inside the domain and cosine-tapers to zero over ``feather_width_mm``.
    All distances and smoothing scales are expressed in physical millimetres.
    """
    source = np.asarray(image, dtype=np.float32)
    lesion = np.asarray(domain, dtype=bool)
    stable = np.asarray(stable_background, dtype=bool).copy()
    all_predicted = np.asarray(all_domains, dtype=bool).copy()
    valid = np.asarray(valid_mask, dtype=bool)
    spacing = tuple(float(v) for v in spacing_mm)
    if source.ndim != 3 or any(value.shape != source.shape for value in (lesion, stable, all_predicted, valid)):
        raise ValueError("Background replacement fields must share a 3-D geometry")
    if len(spacing) != 3 or any(not np.isfinite(v) or v <= 0 for v in spacing):
        raise ValueError(f"Invalid physical spacing: {spacing}")
    if not np.isfinite(source).all() or not np.any(lesion):
        raise ValueError("Background replacement needs a finite image and non-empty domain")
    if not np.any(valid) or np.any(lesion & ~valid):
        raise ValueError("Background replacement domain must be contained in a non-empty valid region")
    stable &= valid
    all_predicted &= valid
    outside_distance = ndimage.distance_transform_edt(~lesion, sampling=spacing)
    local_stable = valid & stable & ~all_predicted & (outside_distance > 0) & (outside_distance <= background_radius_mm)
    stable_count = int(local_stable.sum())
    if stable_count < int(minimum_background_voxels):
        return None

    sigma = tuple(max((background_radius_mm / 2.0) / value, 0.5) for value in spacing)
    stable_weight = ndimage.gaussian_filter(local_stable.astype(np.float32), sigma=sigma, mode="nearest")
    numerator = ndimage.gaussian_filter(source * local_stable, sigma=sigma, mode="nearest")
    smooth = numerator / np.maximum(stable_weight, 1e-6)
    _, nearest = ndimage.distance_transform_edt(~local_stable, sampling=spacing, return_indices=True)
    nearest_index = tuple(nearest[axis] for axis in range(3))
    nearest_residual = source[nearest_index] - smooth[nearest_index]
    ring_residual = (source - smooth)[local_stable]
    local_scale = float(np.std(ring_residual))
    nearest_scale = float(np.std(nearest_residual[lesion]))
    if not np.isfinite(local_scale + nearest_scale):
        return None
    texture_scale = (local_scale / nearest_scale) if nearest_scale > 1e-6 else 1.0
    texture_scale = float(np.clip(texture_scale, 0.5, 2.0))
    replacement = smooth + nearest_residual * texture_scale

    distance_to_domain = ndimage.distance_transform_edt(~lesion, sampling=spacing)
    feather = np.zeros(source.shape, dtype=np.float32)
    feather[lesion] = 1.0
    transition = valid & (~lesion) & (distance_to_domain < float(feather_width_mm))
    phase = np.clip(distance_to_domain[transition] / float(feather_width_mm), 0.0, 1.0)
    feather[transition] = (0.5 * (1.0 + np.cos(np.pi * phase))).astype(np.float32)
    feather[all_predicted & ~lesion] = 0.0
    feather[~valid] = 0.0
    x0 = source * (1.0 - feather) + replacement.astype(np.float32) * feather
    if not np.isfinite(x0).all():
        raise FloatingPointError("Non-finite local background replacement")
    details = {
        "background_radius_mm": float(background_radius_mm),
        "feather_width_mm": float(feather_width_mm),
        "feather_implementation": "cosine distance taper; 1 inside domain, 0 at transition width",
        "interpolation": "normalized Gaussian over nearby stable R_bg, sigma=radius/2 in physical space",
        "residual_texture": "nearest stable R_bg residual, scaled to local residual standard deviation",
        "stable_background_voxels": stable_count,
        "texture_scale": texture_scale,
        "changed_voxels": int(np.count_nonzero(feather)),
        "changed_invalid_voxels": int(np.count_nonzero((feather > 0) & ~valid)),
        "max_invalid_abs_delta": float(np.max(np.abs(x0[~valid] - source[~valid]))) if np.any(~valid) else 0.0,
        "domain_voxels": int(lesion.sum()),
        "changed_domain_voxels": int(np.count_nonzero(feather[lesion] > 0)),
        "transition_voxels": int(transition.sum()),
        "mean_abs_domain_edit": float(np.mean(np.abs(x0[lesion] - source[lesion]))),
        "max_abs_domain_edit": float(np.max(np.abs(x0[lesion] - source[lesion]))),
        "mean_abs_transition_edit": (float(np.mean(np.abs(x0[transition] - source[transition])))
                                     if np.any(transition) else 0.0),
        "max_abs_transition_edit": (float(np.max(np.abs(x0[transition] - source[transition])))
                                    if np.any(transition) else 0.0),
        "mean_abs_total_edit": float(np.mean(np.abs(x0[valid] - source[valid]))),
        "max_abs_total_edit": float(np.max(np.abs(x0[valid] - source[valid]))),
    }
    return x0.astype(np.float32, copy=False), feather, details


def eligible_prompt_indices(s1: np.ndarray, s0: np.ndarray, sa: np.ndarray) -> list[int]:
    """Keep prompts with strong original, missed weak response, and strict order."""
    values = tuple(np.asarray(x, dtype=np.float64) for x in (s1, s0, sa))
    prompt_count = int(values[0].size)
    if (prompt_count < 2 or any(value.shape != (prompt_count,) or not np.isfinite(value).all()
                               for value in values)):
        raise ValueError("Pair scores must be finite raw prompt means with matching prompt counts")
    original, control, weak = values
    return [int(index) for index in range(prompt_count)
            if original[index] > 0.0 and weak[index] <= 0.0 and original[index] > weak[index] > control[index]]


def recovery_loss(weak_logits: torch.Tensor, raw_original_probability: torch.Tensor) -> torch.Tensor:
    """BCE on K, averaging voxels within prompt and then valid prompts."""
    if weak_logits.ndim != 2 or raw_original_probability.shape != weak_logits.shape or weak_logits.shape[1] == 0:
        raise ValueError("Recovery logits/targets must be [valid_prompts, core_voxels]")
    if not torch.isfinite(weak_logits).all() or not torch.isfinite(raw_original_probability).all():
        raise FloatingPointError("Non-finite recovery logits or raw soft targets")
    target = raw_original_probability.detach().to(dtype=weak_logits.dtype).clamp(0.0, 1.0)
    return F.binary_cross_entropy_with_logits(weak_logits, target, reduction="none").mean(dim=1).mean()


def pair_loss(weak_logits: torch.Tensor, control_logits: torch.Tensor,
              raw_s1: torch.Tensor, raw_s0: torch.Tensor, raw_sa: torch.Tensor) -> tuple[torch.Tensor, dict]:
    """Same-position difference loss with a raw-anchored control response."""
    if weak_logits.ndim != 2 or control_logits.shape != weak_logits.shape or weak_logits.shape[1] == 0:
        raise ValueError("Pair logits must be [valid_prompts, core_voxels]")
    refs = [torch.as_tensor(value, dtype=torch.float32, device=weak_logits.device).detach()
            for value in (raw_s1, raw_s0, raw_sa)]
    if any(value.shape != (weak_logits.shape[0],) or not torch.isfinite(value).all() for value in refs):
        raise ValueError("Pair raw references must be finite and match selected prompts")
    if not torch.isfinite(weak_logits).all() or not torch.isfinite(control_logits).all():
        raise FloatingPointError("Non-finite student logits in pair loss")
    s1, s0, sa = refs
    g_a = weak_logits.float().mean(dim=1) - sa
    g_0 = control_logits.float().mean(dim=1) - s0
    margin = 0.5 * (s1 - sa)
    hinge = F.relu(margin - (g_a - g_0))
    anchor = 2.0 * g_0.abs()
    total = (hinge + anchor).mean()
    return total, {
        "hinge_mean": float(hinge.detach().mean()),
        "control_anchor_mean": float(anchor.detach().mean()),
        "margin_mean": float(margin.detach().mean()),
        "g_weak_mean": float(g_a.detach().mean()),
        "g_control_mean": float(g_0.detach().mean()),
    }


@dataclass(frozen=True)
class PairSample:
    case_id: str
    sample_id: int
    x0: np.ndarray
    core: np.ndarray
    raw_target: np.ndarray
    window: tuple[tuple[int, int], tuple[int, int], tuple[int, int]]
    prompt_indices: tuple[int, ...]
    alpha: float
    raw_s1: tuple[float, ...]
    raw_s0: tuple[float, ...]
    raw_sa: tuple[float, ...]
    metadata: dict


class PairedTrainingCache:
    """Read-only view of a content-bound shared R/P training cache."""

    def __init__(self, cache_dir: str | Path, train_cases, *, expected_model_identity: str,
                 prompts: list[str], split_sha256: str):
        self.cache_dir = Path(cache_dir).expanduser().resolve()
        self.cases_dir = self.cache_dir / "cases"
        if self.cases_dir.is_symlink() or not self.cases_dir.is_dir():
            raise ValueError(f"Paired cache cases directory missing or unsafe: {self.cases_dir}")
        manifest_path = self.cache_dir / "manifest.json"
        if manifest_path.is_symlink() or not manifest_path.is_file():
            raise FileNotFoundError(f"Paired training manifest missing or unsafe: {manifest_path}")
        self.manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        expected = {case.name for case in train_cases}
        high = set(self.manifest.get("high_train_cases", []))
        case_records = self.manifest.get("cases")
        if (self.manifest.get("schema") != PAIR_CACHE_SCHEMA or self.manifest.get("status") != "ready" or
                self.manifest.get("gt_used") is not False or
                self.manifest.get("task") not in {"hcc", "liver"} or
                self.manifest.get("source") != "raw" or
                self.manifest.get("source_model_identity") != expected_model_identity or
                self.manifest.get("prompts") != list(prompts) or
                self.manifest.get("split_sha256") != split_sha256 or
                not high or not high.issubset(expected) or not isinstance(case_records, dict) or
                set(case_records) != high or
                int(self.manifest.get("high_case_count", len(high))) != len(high) or
                int(self.manifest.get("train_case_count", len(expected))) != len(expected)):
            raise ValueError("Paired cache does not match this raw model, prompt order, split, or Train101")
        self.high_cases = high
        self._memory_case: str | None = None
        self._memory_samples: list[PairSample] = []
        self.asset_hash = sha256(manifest_path)
        self.case_by_name = {case.name: case for case in train_cases}
        for case_name, record in case_records.items():
            if case_name not in high:
                raise ValueError(f"Paired cache contains a non-high training case: {case_name}")
            path = self.cases_dir / f"{case_cache_id(case_name)}.npz"
            if path.is_symlink() or not path.is_file() or sha256(path) != record.get("sha256"):
                raise ValueError(f"Paired sample cache hash mismatch: {path}")
            if int(record.get("sample_count", -1)) < 0:
                raise ValueError(f"Paired manifest has an invalid sample count for {case_name}")

    def samples(self, case_name: str) -> list[PairSample]:
        if case_name not in self.case_by_name:
            raise ValueError(f"Pair request is outside Train101: {case_name}")
        # A leftover NPZ outside the manifest is never a cache entry.  This is
        # especially important for legal low-quality cases, which have no pair
        # supervision even if an old file remains on disk.
        if case_name not in self.high_cases:
            return []
        if case_name not in self.manifest["cases"]:
            raise ValueError(f"High case is not registered in paired manifest: {case_name}")
        if case_name != self._memory_case:
            case_path = self.cases_dir / f"{case_cache_id(case_name)}.npz"
            manifest_record = self.manifest["cases"][case_name]
            if (not case_path.is_file() or case_path.is_symlink() or
                    sha256(case_path) != manifest_record.get("sha256")):
                raise ValueError(f"Paired sample cache no longer matches manifest: {case_path}")
            with np.load(case_path, allow_pickle=False) as archive:
                metadata = json.loads(str(archive["metadata"].item()))
                if (metadata.get("case_id") != case_name or metadata.get("gt_used") is not False or
                        metadata.get("source_model_identity") != self.manifest["source_model_identity"] or
                        metadata.get("prompts") != self.manifest["prompts"]):
                    raise ValueError(f"Paired cache metadata mismatch: {case_path}")
                records = metadata.get("samples", [])
                if (len(records) != int(manifest_record.get("sample_count", -1)) or
                        metadata.get("sample_count") != len(records) or
                        [int(item.get("sample_id", -1)) for item in records] != list(range(len(records)))):
                    raise ValueError(f"Paired cache sample manifest mismatch: {case_path}")
                samples = []
                for sample_record in records:
                    index = int(sample_record["sample_id"])
                    x0 = archive[f"x0_{index:03d}"].astype(np.float32, copy=True)
                    core = archive[f"core_{index:03d}"].astype(bool, copy=True)
                    raw_target = archive[f"target_{index:03d}"].astype(np.float32, copy=True)
                    if x0.ndim != 3 or core.shape != x0.shape or raw_target.shape != (len(sample_record["prompt_indices"]), int(core.sum())):
                        raise ValueError(f"Invalid paired sample geometry or target in {case_path}")
                    if not np.isfinite(x0).all() or not np.isfinite(raw_target).all():
                        raise FloatingPointError(f"Non-finite paired sample in {case_path}")
                    samples.append(PairSample(
                        case_id=case_name, sample_id=index, x0=x0, core=core,
                        raw_target=raw_target,
                        window=tuple(tuple(int(v) for v in item) for item in sample_record["window"]),
                        prompt_indices=tuple(int(v) for v in sample_record["prompt_indices"]),
                        alpha=float(sample_record["alpha"]),
                        raw_s1=tuple(float(v) for v in sample_record["raw_s1"]),
                        raw_s0=tuple(float(v) for v in sample_record["raw_s0"]),
                        raw_sa=tuple(float(v) for v in sample_record["raw_sa"]),
                        metadata=dict(sample_record),
                    ))
                if len(samples) != int(manifest_record.get("sample_count", -1)):
                    raise ValueError(f"Paired sample count differs from manifest: {case_path}")
            self._memory_case, self._memory_samples = case_name, samples
        return self._memory_samples

    def select(self, case_name: str, visit_index: int) -> PairSample | None:
        choices = self.samples(case_name)
        if not choices:
            return None
        return choices[int(visit_index) % len(choices)]
