"""Label-free P3a@300 view and supervision cache helpers for N1--N4.

This module deliberately keeps candidate construction independent of GT.  The
separate audit command is the only code path that opens training labels.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from cue_sfda.engine.otsu_ema_self_training import otsu_threshold

SCHEMA = "p3a-refreshed-views-v1"
PROMPTS = ["liver cancer", "liver tumor", "HCC", "hepatocellular carcinoma"]


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def fingerprint(payload: dict) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def normalized_binary_entropy(probability: np.ndarray) -> np.ndarray:
    # Match prepare_hierarchical_pe_cache.py, including its epsilon and log2.
    p = np.clip(np.asarray(probability, dtype=np.float32), 1e-6, 1.0 - 1e-6)
    return (-(p * np.log2(p) + (1.0 - p) * np.log2(1.0 - p))).astype(np.float32)


def pe300(image_views: np.ndarray, prompt_views: np.ndarray) -> np.ndarray:
    image_views = np.asarray(image_views, dtype=np.float32)
    prompt_views = np.asarray(prompt_views, dtype=np.float32)
    if image_views.shape[0] != 10 or prompt_views.shape[0] != 4:
        raise ValueError("P3a@300 cache requires 10 Image and 4 ordered Prompt views")
    if image_views.shape[1:] != prompt_views.shape[1:]:
        raise ValueError("Image and Prompt view ROI shapes differ")
    combined_entropy = 0.5 * normalized_binary_entropy(image_views.mean(axis=0)) + 0.5 * normalized_binary_entropy(prompt_views.mean(axis=0))
    # Reproduce the historical PE cache's stored reliability then complement;
    # the float32 round trip can differ by an ulp from the algebraic expression.
    reliability = np.clip(1.0 - combined_entropy, 0.0, 1.0).astype(np.float32)
    return (1.0 - reliability).astype(np.float32)


def refreshed_regions(p300: np.ndarray, pe: np.ndarray, valid: np.ndarray):
    """P3a fixed-Otsu region split; degenerate Otsu behavior matches history."""
    p = np.asarray(p300, dtype=np.float32)
    uncertainty = np.asarray(pe, dtype=np.float32)
    valid = np.asarray(valid, dtype=bool)
    if p.shape != uncertainty.shape or p.shape != valid.shape:
        raise ValueError("P300, PE300 and valid ROI shapes must match")
    foreground = valid & (p >= 0.5)
    background = valid & ~foreground
    reliable = np.zeros_like(valid)
    details = {}
    for name, region in (("foreground", foreground), ("background", background)):
        values = uncertainty[region]
        threshold, status = otsu_threshold(values)
        # Historical P3a keeps values at/below the Otsu threshold; a constant
        # region therefore remains reliable in full, while an empty one stays empty.
        selected = region & (uncertainty <= threshold) if threshold is not None else np.zeros_like(valid)
        reliable |= selected
        details[name] = {"threshold": threshold, "status": status, "region_voxels": int(region.sum()), "reliable_voxels": int(selected.sum())}
    uncertain = valid & ~reliable
    return {"valid": valid, "reliable": reliable, "uncertain": uncertain,
            "uf": uncertain & foreground, "ub": uncertain & background,
            "details": details}


def build_n_candidates(p300, prompt_views, regions, n1_u0=None, r0=None):
    """Construct N1--N4 supervision using the historical S1 consensus/Otsu."""
    from cue_sfda.engine.p3a_stage2 import _directional_consensus
    p = np.asarray(p300, dtype=np.float32)
    prompts = np.asarray(prompt_views, dtype=np.float32)
    if prompts.shape[0] != 4 or prompts.shape[1:] != p.shape:
        raise ValueError("Expected standard plus three alternate Prompt predictions")
    alts = prompts[1:]
    current_fg = p >= 0.5
    uf, ub = regions["uf"], regions["ub"]
    n2_fn, _ = _directional_consensus(ub, alts, True, 2)
    n2_fp, _ = _directional_consensus(uf, alts, False, 2)
    n3_c, _ = _directional_consensus(uf, alts, True, 2)
    n3_d, _ = _directional_consensus(ub, alts, False, 2)
    n1_fn = n1_fp = np.zeros_like(current_fg)
    if n1_u0 is not None:
        u0 = np.asarray(n1_u0, dtype=bool)
        n1_fn, _ = _directional_consensus(u0 & ~current_fg, alts, True, 2)
        n1_fp, _ = _directional_consensus(u0 & current_fg, alts, False, 2)
        if np.any((n1_fn | n1_fp) & ~u0):
            raise AssertionError("N1 candidate escaped historical U0")
        if r0 is not None and np.any((n1_fn | n1_fp) & np.asarray(r0, dtype=bool)):
            raise AssertionError("N1 candidate overlaps historical R0")
    result = {
        "n1_fn": n1_fn, "n1_fp": n1_fp,
        "n2_fn": n2_fn, "n2_fp": n2_fp,
        "n3_a": n2_fn.copy(), "n3_b": n2_fp.copy(),
        "n3_c": n3_c, "n3_d": n3_d,
        "n4_fn": n2_fn.copy(), "n4_fp": n2_fp.copy(),
    }
    valid = np.asarray(regions["valid"], dtype=bool)
    pad = ~valid
    for key, mask in result.items():
        if np.any(mask & pad):
            raise AssertionError(f"Candidate enters padding: {key}")
        if key.endswith("_fn") or key in {"n3_a", "n3_c"}:
            if np.any(mask & current_fg):
                raise AssertionError(f"FN/foreground candidate direction mismatch: {key}")
        if key.endswith("_fp") or key in {"n3_b", "n3_d"}:
            if np.any(mask & ~current_fg):
                raise AssertionError(f"FP/background candidate direction mismatch: {key}")
    if np.any(n2_fn & regions["reliable"]) or np.any(n2_fp & regions["reliable"]):
        raise AssertionError("N2 candidate overlaps refreshed reliable region")
    return result


def n3_supervision(candidates: dict):
    a, b, c, d = (np.asarray(candidates[k], dtype=bool) for k in ("n3_a", "n3_b", "n3_c", "n3_d"))
    if np.any(a & b) or np.any(a & c) or np.any(a & d) or np.any(b & c) or np.any(b & d) or np.any(c & d):
        raise ValueError("N3 candidate classes must be disjoint")
    fg, bg = a | c, b | d
    if np.any(fg & bg):
        raise ValueError("N3 foreground/background supervision conflicts")
    return fg, bg


def n4_patch_mode(high_valid: bool, low_valid: bool) -> str:
    if high_valid and low_valid:
        return "high+low"
    if high_valid:
        return "high"
    if low_valid:
        return "low"
    return "skip"


def refreshed_patch_mode(method: str, high_valid: bool, low_valid: bool) -> str:
    """N1--N3 retain the original high gate; only N4 adds a low gate entry."""
    method = str(method).upper()
    if method == "N4":
        return n4_patch_mode(high_valid, low_valid)
    if method not in {"N1", "N2", "N3"}:
        raise ValueError(f"Unknown refreshed method: {method}")
    return "high" if high_valid else "skip"


def roi_slicer_to_bounds(roi_slicer) -> list[list[int]]:
    """Serialize TargetVolumeStore's runtime tuple[slice] geometry."""
    if len(roi_slicer) != 3 or any(not isinstance(axis, slice) for axis in roi_slicer):
        raise TypeError("Runtime ROI geometry must be three slice objects")
    result = []
    for axis in roi_slicer:
        if axis.start is None or axis.stop is None or axis.step not in (None, 1):
            raise ValueError("ROI slices require finite start/stop and unit stride")
        result.append([int(axis.start), int(axis.stop)])
    return result


def roi_bounds_to_slicer(bounds) -> tuple[slice, slice, slice]:
    """Decode JSON metadata integer bounds, never unpack runtime slice objects."""
    if len(bounds) != 3:
        raise ValueError("ROI metadata must contain three integer-bound pairs")
    parsed = []
    for axis in bounds:
        if len(axis) != 2 or any(not isinstance(v, (int, np.integer)) for v in axis):
            raise TypeError("ROI metadata must use integer [start, stop] pairs")
        start, stop = map(int, axis)
        if start < 0 or stop <= start:
            raise ValueError("Invalid ROI metadata bounds")
        parsed.append(slice(start, stop))
    return tuple(parsed)

