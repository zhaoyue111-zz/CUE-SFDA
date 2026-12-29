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


def validate_p3a300_checkpoint_payload(payload: dict, expected_iteration: int = 300) -> None:
    """Validate a P3a checkpoint while retaining the historical @300 default."""
    if int(payload.get("iteration", -1)) != int(expected_iteration):
        raise ValueError(f"Expected P3a checkpoint iteration {expected_iteration}, got {payload.get('iteration')}")
    if not isinstance(payload.get("student_lora_state"), dict) or not payload["student_lora_state"]:
        raise ValueError("P3a@300 checkpoint must contain a nonempty student_lora_state")


def validate_train_test_split(train_cases, test_cases, expected_train=101, expected_test=44):
    train_names = [str(getattr(case, "name", case)) for case in train_cases]
    test_names = [str(getattr(case, "name", case)) for case in test_cases]
    if len(train_names) != expected_train or len(test_names) != expected_test:
        raise ValueError(f"Expected Train{expected_train}/Test{expected_test}, found {len(train_names)}/{len(test_names)}")
    if len(set(train_names)) != len(train_names) or len(set(test_names)) != len(test_names):
        raise ValueError("Train/Test split contains duplicate case IDs")
    overlap = set(train_names) & set(test_names)
    if overlap:
        raise ValueError(f"Train/Test split overlaps: {sorted(overlap)[:5]}")
    return train_names, test_names


def validate_refreshed_cache_binding(checkpoint_sha256, candidate_manifest, views_manifest, train_case_names):
    contract = views_manifest.get("contract", {})
    if views_manifest.get("status") != "complete":
        raise ValueError("P3a@300 views manifest is not complete")
    if contract.get("checkpoint_sha256") != checkpoint_sha256:
        raise ValueError("P3a@300 checkpoint SHA256 differs from cached views")
    if candidate_manifest.get("views_contract") != contract:
        raise ValueError("Candidate cache is not bound to this complete P3a@300 views cache")
    expected = set(train_case_names)
    completed = set(views_manifest.get("completed_cases", []))
    if completed != expected or int(views_manifest.get("expected_train_cases", -1)) != len(expected):
        raise ValueError("P3a@300 views manifest does not exactly cover Train101")
    if candidate_manifest.get("schema") != "p3a-refreshed-candidates-v1" or candidate_manifest.get("status") != "complete" or int(candidate_manifest.get("case_count", -1)) != len(expected):
        raise ValueError("Candidate manifest is incomplete or has an unsupported schema")


def current_evaluation_is_complete(summary_rows, case_rows, expected_nodes, current_node, case_count):
    """Allow only the saved checkpoint's own evaluation node to be replayed."""
    expected_nodes = set(map(int, expected_nodes))
    observed_nodes = {int(row["iteration"]) for row in summary_rows}
    if observed_nodes - expected_nodes:
        raise RuntimeError(f"Unexpected evaluation nodes: {sorted(observed_nodes - expected_nodes)}")
    if int(current_node) not in expected_nodes:
        raise ValueError(f"Current checkpoint iteration {current_node} is not an evaluation node")
    for node in sorted(expected_nodes):
        node_summary = [row for row in summary_rows if int(row["iteration"]) == node]
        node_cases = [row for row in case_rows if int(row["iteration"]) == node]
        groups_complete = {"train", "test", "all"}.issubset({row.get("group") for row in node_summary})
        cases_complete = len(node_cases) == int(case_count) and len({row.get("case_id") for row in node_cases}) == int(case_count)
        if groups_complete and cases_complete:
            continue
        if node == int(current_node):
            return False
        raise RuntimeError(f"Earlier evaluation node {node} is missing or incomplete")
    return True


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


def build_n_candidates(p300, prompt_views, regions, n1_u0=None, r0=None, min_fn_agreement=2, min_fp_agreement=2):
    """Construct N1--N4 supervision using the historical S1 consensus/Otsu."""
    from cue_sfda.engine.p3a_stage2 import _directional_consensus
    if int(min_fn_agreement) not in {2, 3} or int(min_fp_agreement) not in {2, 3}:
        raise ValueError("Prompt agreement must be two or three votes")
    p = np.asarray(p300, dtype=np.float32)
    prompts = np.asarray(prompt_views, dtype=np.float32)
    if prompts.shape[0] != 4 or prompts.shape[1:] != p.shape:
        raise ValueError("Expected standard plus three alternate Prompt predictions")
    alts = prompts[1:]
    current_fg = p >= 0.5
    uf, ub = regions["uf"], regions["ub"]
    n2_fn, _ = _directional_consensus(ub, alts, True, min_fn_agreement)
    n2_fp, _ = _directional_consensus(uf, alts, False, min_fp_agreement)
    n3_c, _ = _directional_consensus(uf, alts, True, min_fn_agreement)
    n3_d, _ = _directional_consensus(ub, alts, False, min_fp_agreement)
    n1_fn = n1_fp = np.zeros_like(current_fg)
    if n1_u0 is not None:
        u0 = np.asarray(n1_u0, dtype=bool)
        n1_fn, _ = _directional_consensus(u0 & ~current_fg, alts, True, min_fn_agreement)
        n1_fp, _ = _directional_consensus(u0 & current_fg, alts, False, min_fp_agreement)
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
        if key.endswith("_fn") or key in {"n3_a", "n3_d"}:
            if np.any(mask & current_fg):
                raise AssertionError(f"Expected current background: {key}")
        if key.endswith("_fp") or key in {"n3_b", "n3_c"}:
            if np.any(mask & ~current_fg):
                raise AssertionError(f"Expected current foreground: {key}")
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
    if not high_valid:
        return "skip"
    return "high+low" if low_valid else "high"


def compute_refreshed_patch_losses(
    method, probability, teacher_target, reliable, low_fg, low_bg,
    high_valid, threshold, high_bce_weight, high_dice_weight,
    low_loss_weight=1.0, fn_loss_weight=1.0, fp_loss_weight=1.0,
    high_foreground_weight=1.0, high_background_focus=None, high_background_boost=0.0,
    mixture_log_p=None, mixture_log_1mp=None, allow_low_without_high=False,
    low_voxel_weight=None,
):
    """Shared N1--N4 patch loss path, exercised by both training and tests."""
    from cue_sfda.engine.p3a_stage2 import (
        _balanced_elementwise_bce, _directional_soft_bce, _mixture_probability_bce,
    )
    from cue_sfda.method.losses import balanced_masked_binary_cross_entropy, masked_soft_dice_loss

    low_valid = bool((low_fg | low_bg).any())
    if allow_low_without_high:
        if str(method).upper() not in {"N1", "N2", "N3", "N4"}:
            raise ValueError("Independent low-candidate gating is only defined for N1-N4")
        mode = n4_patch_mode(bool(high_valid), low_valid)
    else:
        mode = refreshed_patch_mode(method, bool(high_valid), low_valid)
    use_high = mode in {"high", "high+low"}
    use_low = mode in {"low", "high+low"}
    zero = probability.sum() * 0.0
    high_mixture_bce = (
        _mixture_probability_bce(mixture_log_p, mixture_log_1mp, teacher_target)
        if mixture_log_p is not None and mixture_log_1mp is not None else None
    )
    low_mixture_bce = (
        _mixture_probability_bce(mixture_log_p, mixture_log_1mp, low_fg.float())
        if mixture_log_p is not None and mixture_log_1mp is not None else None
    )
    if use_high:
        if high_mixture_bce is not None and float(high_foreground_weight) == 1.0:
            high_bce = _balanced_elementwise_bce(
                high_mixture_bce, teacher_target, reliable.float(), threshold=float(threshold)
            )
        elif float(high_foreground_weight) == 1.0:
            high_bce = balanced_masked_binary_cross_entropy(
                probability, teacher_target, reliable.float(), threshold=float(threshold)
            )
        else:
            from cue_sfda.engine.liver_n1_protected import protected_high_bce_probability
            high_bce = protected_high_bce_probability(
                probability, teacher_target, reliable.float(),
                foreground_weight=float(high_foreground_weight), threshold=float(threshold),
                background_focus=high_background_focus,
                background_boost=float(high_background_boost),
            )
        high_dice = masked_soft_dice_loss(probability, teacher_target, reliable.float())
    else:
        high_bce = high_dice = zero
    loss_high = float(high_bce_weight) * high_bce + float(high_dice_weight) * high_dice
    loss_low = (
        float(low_loss_weight) * _directional_soft_bce(
            probability, low_fg.float(), low_fg, low_bg,
            fg_weight=float(fn_loss_weight), bg_weight=float(fp_loss_weight),
            elementwise_bce=low_mixture_bce,
            voxel_weight=low_voxel_weight,
        ) if use_low else zero
    )
    loss_total = (loss_high if use_high else zero) + (loss_low if use_low else zero)
    return {
        "mode": mode, "use_high": use_high, "use_low": use_low,
        "loss_high": loss_high, "loss_low": loss_low, "loss_total": loss_total,
        "bce_high": high_bce, "dice_high": high_dice,
        "low_patch_voxels": int((low_fg | low_bg).sum()) if use_low else 0,
    }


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

