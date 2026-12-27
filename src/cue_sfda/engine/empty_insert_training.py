"""Hash-bound paired synthetic lesions for initially empty DWI predictions.

The cache is built offline from Train101-only, frozen-raw predictions. Training
reads a fixed residual and two locations; it never chooses locations or reads
labels. This module contains the cache contract and differentiable objective.
"""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


EMPTY_INSERT_GROUPS = {"DWI_Split_Insert", "DWI_Split_Swap"}
EMPTY_INSERT_CACHE_SCHEMA = "cue-sfda-dwi-empty-insert-pairs-v1"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _finite_vector(value, *, name: str, count: int) -> torch.Tensor:
    result = torch.as_tensor(value, dtype=torch.float32).detach()
    if result.shape != (count,) or not torch.isfinite(result).all():
        raise ValueError(f"{name} must be a finite vector of length {count}")
    return result


def empty_insert_position_loss(weak_logits: torch.Tensor, control_logits: torch.Tensor,
                               target_probability: torch.Tensor, raw_weak_score,
                               raw_control_score, margin) -> tuple[torch.Tensor, dict]:
    """One prompt/position term from the task's BCE + difference + anchor loss.

    Student control logits retain their graph. Frozen raw scores and the soft
    target are detached by design.
    """
    if weak_logits.ndim != 1 or control_logits.shape != weak_logits.shape:
        raise ValueError("Insert weak/control logits must be matching one-dimensional core values")
    if target_probability.shape != weak_logits.shape or weak_logits.numel() == 0:
        raise ValueError("Insert target must match a non-empty core")
    if not torch.isfinite(weak_logits).all() or not torch.isfinite(control_logits).all():
        raise FloatingPointError("Non-finite student values in insert loss")
    target = target_probability.detach().to(device=weak_logits.device, dtype=torch.float32).clamp(0.0, 1.0)
    raw_weak = torch.as_tensor(raw_weak_score, dtype=torch.float32, device=weak_logits.device).detach()
    raw_control = torch.as_tensor(raw_control_score, dtype=torch.float32, device=weak_logits.device).detach()
    raw_margin = torch.as_tensor(margin, dtype=torch.float32, device=weak_logits.device).detach()
    if not all(torch.isfinite(value).all() for value in (target, raw_weak, raw_control, raw_margin)):
        raise FloatingPointError("Non-finite frozen raw reference or target in insert loss")
    if raw_weak.numel() != 1 or raw_control.numel() != 1 or raw_margin.numel() != 1:
        raise ValueError("Insert raw score and margin references must be scalar")
    z_mean = weak_logits.float().mean()
    c_mean = control_logits.float().mean()
    g_weak = z_mean - raw_weak
    g_control = c_mean - raw_control
    bce = F.binary_cross_entropy_with_logits(weak_logits.float(), target, reduction="mean")
    hinge = F.relu(raw_margin - g_weak + g_control)
    anchor = 2.0 * g_control.abs()
    total = bce + hinge + anchor
    return total, {"bce": float(bce.detach()), "hinge": float(hinge.detach()),
                   "anchor": float(anchor.detach()), "g_weak": float(g_weak.detach()),
                   "g_control": float(g_control.detach()), "margin": float(raw_margin.detach())}


def translated_pair_images(image: np.ndarray, residual: np.ndarray, footprint: np.ndarray,
                           origin_a: tuple[int, int, int], origin_b: tuple[int, int, int]
                           ) -> tuple[np.ndarray, np.ndarray]:
    """Add the same complete residual at two non-overlapping patch positions."""
    source = np.asarray(image, dtype=np.float32)
    delta = np.asarray(residual, dtype=np.float32)
    mask = np.asarray(footprint, dtype=bool)
    if source.ndim != 3 or delta.ndim != 3 or mask.shape != delta.shape:
        raise ValueError("Image, residual, and footprint must have 3-D compatible shapes")
    if not np.isfinite(source).all() or not np.isfinite(delta).all():
        raise FloatingPointError("Non-finite image or insertion residual")
    slices_a = tuple(slice(int(start), int(start) + size) for start, size in zip(origin_a, delta.shape, strict=True))
    slices_b = tuple(slice(int(start), int(start) + size) for start, size in zip(origin_b, delta.shape, strict=True))
    for slices in (slices_a, slices_b):
        if any(axis.start < 0 or axis.stop > source.shape[index] for index, axis in enumerate(slices)):
            raise ValueError("Synthetic insertion extends outside the original window")
    placed_a = np.zeros(source.shape, dtype=bool)
    placed_b = np.zeros(source.shape, dtype=bool)
    placed_a[slices_a] = mask
    placed_b[slices_b] = mask
    if np.any(placed_a & placed_b):
        raise ValueError("Synthetic A/B footprints overlap")
    result_a, result_b = source.copy(), source.copy()
    patch_a = result_a[slices_a]
    patch_b = result_b[slices_b]
    patch_a += delta
    patch_b += delta
    if not np.array_equal(result_a[~placed_a], source[~placed_a]):
        raise RuntimeError("A insertion changed pixels outside its edit footprint")
    if not np.array_equal(result_b[~placed_b], source[~placed_b]):
        raise RuntimeError("B insertion changed pixels outside its edit footprint")
    return result_a, result_b


@dataclass(frozen=True)
class EmptyInsertSample:
    case_id: str
    sample_id: int
    window: tuple[tuple[int, int], tuple[int, int], tuple[int, int]]
    residual: np.ndarray
    footprint: np.ndarray
    core: np.ndarray
    origin_a: tuple[int, int, int]
    origin_b: tuple[int, int, int]
    prompt_indices: tuple[int, ...]
    alpha: float
    target_a: np.ndarray
    target_b: np.ndarray
    raw_strong_a: tuple[float, ...]
    raw_strong_b: tuple[float, ...]
    raw_weak_a: tuple[float, ...]
    raw_weak_b: tuple[float, ...]
    raw_zero_a: tuple[float, ...]
    raw_zero_b: tuple[float, ...]
    raw_cross_a: tuple[float, ...]
    raw_cross_b: tuple[float, ...]
    metadata: dict


class EmptyInsertCache:
    """Read-only supplement bound to the immutable P pair/raw assets."""

    def __init__(self, cache_dir: str | Path, *, pair_manifest_sha256: str,
                 source_model_identity: str, split_sha256: str,
                 prompts: list[str], expected_empty_cases: set[str]):
        self.cache_dir = Path(cache_dir).expanduser().resolve()
        manifest_path = self.cache_dir / "manifest.json"
        cases_dir = self.cache_dir / "cases"
        if (self.cache_dir.is_symlink() or manifest_path.is_symlink() or
                cases_dir.is_symlink() or not manifest_path.is_file() or not cases_dir.is_dir()):
            raise FileNotFoundError(f"Empty-insert cache is missing or unsafe: {self.cache_dir}")
        self.manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if (self.manifest.get("schema") != EMPTY_INSERT_CACHE_SCHEMA or
                self.manifest.get("status") != "ready" or self.manifest.get("gt_used") is not False or
                self.manifest.get("pair_manifest_sha256") != pair_manifest_sha256 or
                self.manifest.get("source_model_identity") != source_model_identity or
                self.manifest.get("split_sha256") != split_sha256 or
                self.manifest.get("prompts") != list(prompts) or
                set(self.manifest.get("empty_train_cases", [])) != set(expected_empty_cases)):
            raise ValueError("Empty-insert cache does not match raw P assets, Train101, or prompt order")
        cases = self.manifest.get("cases")
        if not isinstance(cases, dict) or set(cases) != set(expected_empty_cases):
            raise ValueError("Empty-insert cache must register every and only frozen raw-empty Train case")
        self.asset_hash = sha256(manifest_path)
        self.case_records = cases
        self._memory_case: str | None = None
        self._memory_sample: EmptyInsertSample | None = None
        self._memory_has_no_pair = False
        for case_id, record in cases.items():
            path = self.cache_dir / "cases" / f"{case_id.removesuffix('.nii.gz')}.npz"
            if path.is_symlink() or not path.is_file() or sha256(path) != record.get("sha256"):
                raise ValueError(f"Empty-insert sample hash mismatch: {path}")

    @property
    def legal_pair_count(self) -> int:
        return int(self.manifest.get("summary", {}).get("legal_pairs", 0))

    def sample(self, case_id: str) -> EmptyInsertSample | None:
        if case_id not in self.case_records:
            return None
        if case_id == self._memory_case:
            return None if self._memory_has_no_pair else self._memory_sample
        path = self.cache_dir / "cases" / f"{case_id.removesuffix('.nii.gz')}.npz"
        record = self.case_records[case_id]
        if path.is_symlink() or not path.is_file() or sha256(path) != record.get("sha256"):
            raise ValueError(f"Empty-insert sample changed after preflight: {path}")
        with np.load(path, allow_pickle=False) as archive:
            metadata = json.loads(str(archive["metadata"].item()))
            if (metadata.get("case_id") != case_id or metadata.get("gt_used") is not False or
                    metadata.get("source_model_identity") != self.manifest.get("source_model_identity")):
                raise ValueError(f"Empty-insert metadata mismatch: {path}")
            rows = metadata.get("samples", [])
            if not rows:
                self._memory_case, self._memory_sample, self._memory_has_no_pair = case_id, None, True
                return None
            if len(rows) != 1 or int(record.get("sample_count", -1)) != 1:
                raise ValueError(f"Expected one fixed pair per empty case in {path}")
            row = rows[0]
            sample_id = int(row["sample_id"])
            residual = archive[f"residual_{sample_id:03d}"].astype(np.float32, copy=True)
            footprint = archive[f"footprint_{sample_id:03d}"].astype(bool, copy=True)
            core = archive[f"core_{sample_id:03d}"].astype(bool, copy=True)
            target_a = archive[f"target_a_{sample_id:03d}"].astype(np.float32, copy=True)
            target_b = archive[f"target_b_{sample_id:03d}"].astype(np.float32, copy=True)
        prompts = tuple(int(value) for value in row["prompt_indices"])
        if (residual.ndim != 3 or footprint.shape != residual.shape or core.shape != residual.shape or
                not np.any(footprint) or not np.any(core) or not np.all(np.isfinite(residual)) or
                not np.all((target_a >= 0.0) & (target_a <= 1.0)) or
                not np.all((target_b >= 0.0) & (target_b <= 1.0)) or
                target_a.shape != (len(prompts), int(core.sum())) or
                target_b.shape != target_a.shape or not prompts or 0 not in prompts):
            raise ValueError(f"Invalid synthetic insert arrays in {path}")
        alpha = float(row["alpha"])
        if not np.isfinite(alpha) or alpha not in (0.25, 0.5, 0.75):
            raise ValueError(f"Invalid fixed insert strength in {path}")
        sample = EmptyInsertSample(
            case_id=case_id, sample_id=sample_id,
            window=tuple(tuple(int(v) for v in pair) for pair in row["window"]),
            residual=residual, footprint=footprint, core=core,
            origin_a=tuple(int(v) for v in row["origin_a"]),
            origin_b=tuple(int(v) for v in row["origin_b"]),
            prompt_indices=prompts, alpha=alpha,
            target_a=target_a, target_b=target_b,
            raw_strong_a=tuple(float(v) for v in row["raw_strong_a"]),
            raw_strong_b=tuple(float(v) for v in row["raw_strong_b"]),
            raw_weak_a=tuple(float(v) for v in row["raw_weak_a"]),
            raw_weak_b=tuple(float(v) for v in row["raw_weak_b"]),
            raw_zero_a=tuple(float(v) for v in row["raw_zero_a"]),
            raw_zero_b=tuple(float(v) for v in row["raw_zero_b"]),
            raw_cross_a=tuple(float(v) for v in row["raw_cross_a"]),
            raw_cross_b=tuple(float(v) for v in row["raw_cross_b"]),
            metadata=dict(row),
        )
        score_rows = (sample.raw_strong_a, sample.raw_strong_b, sample.raw_weak_a,
                      sample.raw_weak_b, sample.raw_zero_a, sample.raw_zero_b,
                      sample.raw_cross_a, sample.raw_cross_b)
        if any(len(value) != len(prompts) or not np.isfinite(value).all() for value in score_rows):
            raise ValueError(f"Invalid prompt response vectors in {path}")
        if any(sample.raw_weak_a[i] > 0.0 or sample.raw_weak_b[i] > 0.0 or
               sample.raw_weak_a[i] <= sample.raw_zero_a[i] or
               sample.raw_weak_b[i] <= sample.raw_zero_b[i] or
               sample.raw_weak_a[i] <= sample.raw_cross_a[i] or
               sample.raw_weak_b[i] <= sample.raw_cross_b[i] or
               sample.raw_strong_a[i] <= 0.0 or sample.raw_strong_b[i] <= 0.0
               for i in range(len(prompts))):
            raise ValueError(f"Cached prompt selection does not satisfy strict response order: {path}")
        self._memory_case, self._memory_sample, self._memory_has_no_pair = case_id, sample, False
        return sample
