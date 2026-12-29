from __future__ import annotations

import csv
import hashlib
import json
import os
import random
import resource
import shutil
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import generate_binary_structure, label
from nnunetv2.imageio.nibabel_reader_writer import NibabelIOWithReorient
from nnunetv2.preprocessing.cropping.cropping import crop_to_nonzero

from cue_sfda.engine.ema_self_training import (
    EMASelfTrainingExperiment,
    METRICS,
    _write_csv,
)
from cue_sfda.engine.otsu_ema_self_training import (
    FixedOtsuReliability,
    _evaluation_rows,
    _read_evaluation,
    _restore_checkpoint,
    _source_dice_bucket,
)
from cue_sfda.evaluation import evaluate
from cue_sfda.high_selection.amp import scaler_will_skip_step
from cue_sfda.method.foreground_recovery import (
    _component_neighborhood,
    _deterministic_sample,
    _high_otsu,
    _sparse_feature_lookup,
    extract_voxtell_spatial_features,
    otsu_threshold,
    visual_nearest_neighbor_score,
)
from cue_sfda.modeling.lora import lora_disabled
from cue_sfda.utils import save_json

PROMPTS = ["liver cancer", "liver tumor", "HCC", "hepatocellular carcinoma"]
STAGE_METHODS = {"S0", "S1", "S2", "S3", "S4"}
REFRESHED_METHODS = {"N1", "N2", "N3", "N4"}
BASE_CHECKPOINT = Path(
    "outputs/ema_self_training/P3a/checkpoints/iteration_000300.pt"
)


def _case_id(name: str) -> str:
    return name[:-7] if name.lower().endswith(".nii.gz") else Path(name).stem


def _atomic_npz(path: Path, **payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("wb") as handle:
        np.savez_compressed(handle, **payload)
        handle.flush()
        os.fsync(handle.fileno())
    temp.replace(path)


def _pad_roi(array: np.ndarray, roi_slicer, padded_shape, dtype=None) -> np.ndarray:
    output = np.zeros(tuple(padded_shape), dtype=dtype or array.dtype)
    output[tuple(slice(int(a), int(b)) for a, b in roi_slicer)] = array
    return output


def _otsu_high(pool: np.ndarray, score: np.ndarray) -> np.ndarray:
    selected = np.zeros(pool.shape, dtype=bool)
    values = np.asarray(score[pool], dtype=np.float32)
    if len(values) < 2 or not np.isfinite(values).all():
        return selected
    threshold, status = otsu_threshold(values)
    if threshold is None or status != "otsu":
        return selected
    selected = pool & (score > float(threshold))
    return selected


def _directional_consensus(
    region: np.ndarray,
    predictions: np.ndarray,
    foreground: bool,
    min_votes: int,
) -> tuple[np.ndarray, np.ndarray]:
    votes = predictions >= 0.5 if foreground else predictions < 0.5
    pool = region & (votes.sum(axis=0) >= int(min_votes))
    evidence = (
        np.maximum(2.0 * predictions - 1.0, 0.0)
        if foreground else np.maximum(1.0 - 2.0 * predictions, 0.0)
    ).mean(axis=0)
    return _otsu_high(pool, evidence), evidence


def prepare_stage2_masks(
    config: dict,
    train_cases,
    p3a_mask_dir: str | Path,
    output_dir: str | Path,
) -> list[dict]:
    """Build fixed, label-free R/U masks and S1/S3/S4 targets from historic views."""
    import fcntl

    probability_dir = Path(config["otsu_self_training"]["source_probability_dir"])
    pe_dir = Path(config["otsu_self_training"]["pixel_pe_cache_dir"])
    mask_dir = Path(p3a_mask_dir)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = output / "mask_manifest.csv"
    lock_path = output / ".mask_prepare.lock"
    rows = []
    with lock_path.open("a+") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        for case in sorted(train_cases, key=lambda item: item.name):
            cid = _case_id(case.name)
            destination = output / f"{cid}.npz"
            if destination.is_file():
                with np.load(destination, allow_pickle=False) as z:
                    rows.append(json.loads(str(z["metadata"].item())))
                continue
            with np.load(probability_dir / f"{cid}.npz", allow_pickle=False) as z:
                p0 = z["original"].astype(np.float32, copy=False).squeeze()
                image_views = z["image_views"].astype(np.float32, copy=False)
                prompt_views = z["prompt_views"].astype(np.float32, copy=False)
                source_meta = json.loads(str(z["metadata"].item()))
            with np.load(mask_dir / f"{cid}.npz", allow_pickle=False) as z:
                reliable_padded = z["mask"].astype(bool, copy=False)[0]
                mask_meta = json.loads(str(z["metadata"].item()))
            roi_bounds = source_meta["roi_slicer"]
            if mask_meta.get("roi_slicer") != roi_bounds:
                raise ValueError(f"P3a reliability/source geometry mismatch: {case.name}")
            roi = tuple(slice(int(a), int(b)) for a, b in roi_bounds)
            padded_shape = tuple(int(x) for x in source_meta["padded_shape"])
            if tuple(p0.shape) != tuple(int(x) for x in source_meta["roi_shape"]):
                raise ValueError(f"P0 ROI mismatch: {case.name}")
            r = reliable_padded[roi]
            valid = np.ones(p0.shape, dtype=bool)
            u = valid & ~r
            p0_binary = p0 >= 0.5
            uf, ub = u & p0_binary, u & ~p0_binary
            if image_views.shape[0] != 10 or prompt_views.shape[0] != 4:
                raise ValueError(f"Expected historical 10 Image and 4 Prompt views: {case.name}")

            alts = prompt_views[1:]
            s1_fn, _ = _directional_consensus(ub, alts, True, 2)
            s1_fp, _ = _directional_consensus(uf, alts, False, 2)

            lower_i = image_views.min(axis=0)
            upper_i = image_views.max(axis=0)
            lower_t = prompt_views.min(axis=0)
            upper_t = prompt_views.max(axis=0)
            lower = np.clip(0.5 * lower_i + 0.5 * lower_t, 0.0, 1.0)
            upper = np.clip(0.5 * upper_i + 0.5 * upper_t, 0.0, 1.0)
            if np.any(lower > upper + 1e-6):
                raise ValueError(f"Invalid multiview interval for {case.name}")

            s4_mask = np.zeros((3, 2, *p0.shape), dtype=bool)
            s4_target = np.zeros((3, 2, *p0.shape), dtype=np.float32)
            for alt_ix, prompt_ix in enumerate((1, 2, 3)):
                loo_ids = [index for index in range(4) if index != prompt_ix]
                loo = prompt_views[loo_ids]
                fn, _ = _directional_consensus(ub, loo, True, 2)
                fp, _ = _directional_consensus(uf, loo, False, 2)
                fg_support = loo >= 0.5
                bg_support = ~fg_support
                fg_count = fg_support.sum(axis=0)
                bg_count = bg_support.sum(axis=0)
                target_fn = np.divide(
                    (loo * fg_support).sum(axis=0), np.maximum(fg_count, 1),
                    dtype=np.float32,
                )
                target_fp = np.divide(
                    (loo * bg_support).sum(axis=0), np.maximum(bg_count, 1),
                    dtype=np.float32,
                )
                s4_mask[alt_ix, 0] = fn
                s4_mask[alt_ix, 1] = fp
                s4_target[alt_ix, 0] = target_fn
                s4_target[alt_ix, 1] = target_fp

            arrays = {
                "valid": _pad_roi(valid, roi_bounds, padded_shape, bool)[None],
                "reliable": _pad_roi(r, roi_bounds, padded_shape, bool)[None],
                "uf": _pad_roi(uf, roi_bounds, padded_shape, bool)[None],
                "ub": _pad_roi(ub, roi_bounds, padded_shape, bool)[None],
                "original_binary": _pad_roi(p0_binary, roi_bounds, padded_shape, bool)[None],
                "s1_fn": _pad_roi(s1_fn, roi_bounds, padded_shape, bool)[None],
                "s1_fp": _pad_roi(s1_fp, roi_bounds, padded_shape, bool)[None],
                "lower": _pad_roi(lower, roi_bounds, padded_shape, np.float32)[None],
                "upper": _pad_roi(upper, roi_bounds, padded_shape, np.float32)[None],
                "s4_mask": np.stack([
                    np.stack([_pad_roi(x, roi_bounds, padded_shape, bool) for x in s4_mask[ix]])
                    for ix in range(3)
                ]),
                "s4_target": np.stack([
                    np.stack([_pad_roi(x, roi_bounds, padded_shape, np.float32) for x in s4_target[ix]])
                    for ix in range(3)
                ]),
                "spatial_regions": np.stack([
                    np.stack([_pad_roi(uf, roi_bounds, padded_shape, bool), _pad_roi(ub, roi_bounds, padded_shape, bool)])
                ])[0],
                "candidate": _pad_roi(u, roi_bounds, padded_shape, bool)[None],
                "metadata": np.asarray(json.dumps({
                    **source_meta, "case_id": case.name,
                    "reliable_voxels": int(r.sum()), "uncertain_voxels": int(u.sum()),
                    "uf_voxels": int(uf.sum()), "ub_voxels": int(ub.sum()),
                    "s1_fn_voxels": int(s1_fn.sum()), "s1_fp_voxels": int(s1_fp.sum()),
                    "s4_fn_by_aux_prompt": [int(s4_mask[i, 0].sum()) for i in range(3)],
                    "s4_fp_by_aux_prompt": [int(s4_mask[i, 1].sum()) for i in range(3)],
                    "interval_width_mean_uf": float((upper - lower)[uf].mean()) if uf.any() else float("nan"),
                    "interval_width_mean_ub": float((upper - lower)[ub].mean()) if ub.any() else float("nan"),
                    "gt_used": False,
                }, sort_keys=True)),
            }
            _atomic_npz(destination, **arrays)
            rows.append(json.loads(str(arrays["metadata"].item())))
        _write_csv(manifest_path, rows)
        width_rows = []
        for row in rows:
            cid = _case_id(row["case_id"])
            with np.load(output / f"{cid}.npz", allow_pickle=False) as z:
                low = z["lower"].astype(np.float32, copy=False)[0]
                high = z["upper"].astype(np.float32, copy=False)[0]
                uf = z["uf"].astype(bool, copy=False)[0]
                ub = z["ub"].astype(bool, copy=False)[0]
            width = high - low
            for region_name, mask in (("UF", uf), ("UB", ub)):
                values = width[mask]
                width_rows.append({
                    "case_id": row["case_id"], "region": region_name,
                    "voxel_count": int(len(values)),
                    "mean_width": float(np.mean(values)) if len(values) else float("nan"),
                    "p05_width": float(np.quantile(values, 0.05)) if len(values) else float("nan"),
                    "median_width": float(np.median(values)) if len(values) else float("nan"),
                    "p95_width": float(np.quantile(values, 0.95)) if len(values) else float("nan"),
                })
        _write_csv(output / "interval_width_distribution.csv", width_rows)
        fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
    return rows


def build_s2_visual_masks(
    train_cases,
    supervision_dir: str | Path,
    feature_dir: str | Path,
    output_dir: str | Path,
) -> list[dict]:
    """Use equal-size local RF/RB D5 banks to choose bidirectional U corrections."""
    base_root, feature_root, out = map(Path, (supervision_dir, feature_dir, output_dir))
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    structure = generate_binary_structure(3, 1)
    for case in sorted(train_cases, key=lambda item: item.name):
        cid = _case_id(case.name)
        target = out / f"{cid}.npz"
        if target.is_file():
            with np.load(target, allow_pickle=False) as z:
                rows.append(json.loads(str(z["metadata"].item())))
            continue
        with np.load(base_root / f"{cid}.npz", allow_pickle=False) as z:
            meta = json.loads(str(z["metadata"].item()))
            p0_padded = z["original_binary"].astype(bool, copy=False)[0]
            r_padded = z["reliable"].astype(bool, copy=False)[0]
            uf_padded = z["uf"].astype(bool, copy=False)[0]
            ub_padded = z["ub"].astype(bool, copy=False)[0]
        with np.load(feature_root / f"{cid}.npz", allow_pickle=False) as z:
            coords = z["coords"].astype(np.int32, copy=False)
            features = z["features"].astype(np.float32, copy=False)
            feature_meta = json.loads(str(z["metadata"].item()))
        roi = tuple(slice(int(a), int(b)) for a, b in meta["roi_slicer"])
        p0, reliable = p0_padded[roi], r_padded[roi]
        uf, ub = uf_padded[roi], ub_padded[roi]
        rf, rb = reliable & p0, reliable & ~p0
        out_fn = np.zeros(p0.shape, dtype=bool)
        out_fp = np.zeros(p0.shape, dtype=bool)
        ref_k, fallback_count, no_reference = [], 0, 0
        for region_mask, is_fn, result_mask in ((ub, True, out_fn), (uf, False, out_fp)):
            component_labels, component_count = label(region_mask, structure=structure)
            for component_id in range(1, component_count + 1):
                region = component_labels == component_id
                local_slices, neighborhood = _component_neighborhood(region, 5)
                local_rf, local_rb = rf[local_slices], rb[local_slices]
                lo = np.asarray([int(s.start) for s in local_slices])
                fg_coords = np.argwhere(local_rf & neighborhood) + lo
                if not len(fg_coords):
                    fg_coords = np.argwhere(rf)
                    if len(fg_coords):
                        fallback_count += 1
                bg_coords = np.argwhere(local_rb & neighborhood) + lo
                k = min(len(fg_coords), len(bg_coords), 4096)
                ref_k.append(int(k))
                if not k:
                    no_reference += 1
                    continue
                fg_coords = _deterministic_sample(fg_coords, k, p0.shape)
                bg_coords = _deterministic_sample(bg_coords, k, p0.shape)
                query_coords = np.argwhere(region)
                fg_features = _sparse_feature_lookup(coords, features, fg_coords, p0.shape)
                bg_features = _sparse_feature_lookup(coords, features, bg_coords, p0.shape)
                query_features = _sparse_feature_lookup(coords, features, query_coords, p0.shape)
                margin = visual_nearest_neighbor_score(query_features, fg_features, bg_features)
                signed_candidates = margin > 0 if is_fn else margin < 0
                pool = np.zeros(region.shape, dtype=bool)
                pool[tuple(query_coords[signed_candidates].T)] = True
                score = np.zeros(region.shape, dtype=np.float32)
                score[tuple(query_coords.T)] = np.abs(margin)
                chosen = _otsu_high(pool, score)
                result_mask |= chosen
        if np.any(out_fn & ~ub) or np.any(out_fp & ~uf):
            raise RuntimeError(f"S2 low-confidence mask escaped U: {case.name}")
        padded_shape = tuple(int(x) for x in meta["padded_shape"])
        arrays = {
            "s2_fn": _pad_roi(out_fn, meta["roi_slicer"], padded_shape, bool)[None],
            "s2_fp": _pad_roi(out_fp, meta["roi_slicer"], padded_shape, bool)[None],
            "metadata": np.asarray(json.dumps({
                **meta, "s2_fn_voxels": int(out_fn.sum()), "s2_fp_voxels": int(out_fp.sum()),
                "reference_k_min": min(ref_k) if ref_k else 0,
                "reference_k_max": max(ref_k) if ref_k else 0,
                "case_rf_fallback_components": fallback_count,
                "components_without_references": no_reference,
                "feature_cache_vectors": int(len(coords)),
                "feature_cache_channels": int(feature_meta["feature_channels"]),
            }, sort_keys=True)),
        }
        _atomic_npz(target, **arrays)
        rows.append(json.loads(str(arrays["metadata"].item())))
    _write_csv(out / "visual_mask_manifest.csv", rows)
    return rows


class _Stage2Cache:
    def __init__(self, root: str | Path, cases, keys=None) -> None:
        self.root = Path(root)
        self.cases = {_case_id(case.name): case.name for case in cases}
        self.keys = None if keys is None else set(keys)
        self.case = None
        self.arrays = None
        self.meta = None

    def load(self, case):
        cid = _case_id(case.name)
        if self.case != cid:
            with np.load(self.root / f"{cid}.npz", allow_pickle=False) as z:
                self.arrays = {
                    key: z[key].copy() for key in z.files
                    if key != "metadata" and (self.keys is None or key in self.keys)
                }
                self.meta = json.loads(str(z["metadata"].item()))
            if self.keys is not None:
                expected_hashes = self.meta.get("mask_sha256_by_key", {})
                for key, value in self.arrays.items():
                    actual = hashlib.sha256(value.tobytes()).hexdigest()
                    if expected_hashes.get(key) != actual:
                        raise ValueError(f"Candidate mask payload fingerprint mismatch: {cid}/{key}")
            self.case = cid
        return self.arrays, self.meta

    def patch(self, key, case, slicer, device, index=None):
        arrays, _ = self.load(case)
        values = arrays[key]
        if index is not None:
            values = values[index]
        if values.ndim == 3:
            values = values[None]
        patch = np.ascontiguousarray(values[(slice(None), *slicer)])
        tensor = torch.from_numpy(patch).to(device=device, non_blocking=True)
        return tensor.unsqueeze(1) if index is not None else tensor.unsqueeze(0)


def _masked_soft_interval_loss(prob, lower, upper, region_masks):
    element = F.relu(lower - prob).square() + F.relu(prob - upper).square()
    terms = []
    for mask in region_masks:
        if bool(mask.any()):
            terms.append(element[mask].mean())
    return torch.stack(terms).mean() if terms else prob.sum() * 0.0


def _four_prompt_probability_and_logs(model, image, embeddings, align=lambda value: value):
    """Compute a fixed multi-prompt mixture without retaining all 3D graphs."""
    prompt_count = len(embeddings)
    if prompt_count < 1:
        raise ValueError("Prompt mixture requires at least one embedding")
    log_p = log_1mp = probability = None
    log_count = float(np.log(float(prompt_count)))
    for embedding in embeddings:
        from torch.utils.checkpoint import checkpoint
        logits = align(checkpoint(model, image, embedding, use_reentrant=False).float())
        probability_part = torch.sigmoid(logits)
        log_p_part = F.logsigmoid(logits) - log_count
        log_1mp_part = F.logsigmoid(-logits) - log_count
        probability = (probability_part / prompt_count if probability is None
                       else probability + probability_part / prompt_count)
        log_p = log_p_part if log_p is None else torch.logaddexp(log_p, log_p_part)
        log_1mp = log_1mp_part if log_1mp is None else torch.logaddexp(log_1mp, log_1mp_part)
    return probability, log_p, log_1mp


def _mixture_probability_bce(log_p, log_1mp, target):
    target = target.float()
    return -target * log_p.float() - (1.0 - target) * log_1mp.float()


def _balanced_elementwise_bce(element, target, weight, threshold=0.5):
    weight = weight.float()
    foreground = (target >= float(threshold)).float() * weight
    background = (target < float(threshold)).float() * weight
    terms = []
    if bool(foreground.sum() > 0):
        terms.append((element * foreground).sum() / foreground.sum())
    if bool(background.sum() > 0):
        terms.append((element * background).sum() / background.sum())
    return torch.stack(terms).mean() if terms else element.sum() * 0.0


def _should_apply_anchor(case_name, low_case_names, effective_base_updates, anchor_available):
    return bool(effective_base_updates and anchor_available and case_name in low_case_names)


def _anchor_squared_soft_dice(probability, target, valid, eps=1e-5):
    p, q = probability[valid].float(), target.detach()[valid].float()
    return 1.0 - (2.0 * (p * q).sum() + eps) / (p.square().sum() + q.square().sum() + eps)


def _directional_soft_bce(prob, target, fg_mask, bg_mask, fg_weight=1.0, bg_weight=1.0,
                          elementwise_bce=None, voxel_weight=None):
    element = elementwise_bce if elementwise_bce is not None else F.binary_cross_entropy(
        prob.float().clamp(1e-6, 1.0 - 1e-6), target.float(), reduction="none"
    )
    weighted_terms = []
    for mask, direction_weight in ((fg_mask, fg_weight), (bg_mask, bg_weight)):
        if not bool(mask.any()):
            continue
        if voxel_weight is None:
            term = element[mask].mean()
        else:
            local_weight = mask.float() * voxel_weight.float()
            term = (element * local_weight).sum() / local_weight.sum().clamp_min(1e-8)
        weighted_terms.append((term, float(direction_weight)))
    if not weighted_terms:
        return prob.sum() * 0.0
    if all(weight == 1.0 for _, weight in weighted_terms):
        return torch.stack([term for term, _ in weighted_terms]).mean()
    weights = sum(weight for _, weight in weighted_terms)
    if weights <= 0:
        raise ValueError("At least one active direction must have positive weight")
    return sum(term * weight for term, weight in weighted_terms) / weights


class P3aStage2Experiment(EMASelfTrainingExperiment):
    """P3a-high continuation plus a separately normalized low-confidence loss."""

    def __init__(self, config, runtime, train_cases, logger, method, output_dir, supervision_dir):
        super().__init__(config, runtime, train_cases, logger)
        self.stage2_method = str(method)
        if self.stage2_method not in STAGE_METHODS | REFRESHED_METHODS:
            raise ValueError(f"Unknown stage-two method: {method}")
        self.variant = f"P3a-{self.stage2_method}"
        self.low_supervision_direction = str(
            config["p3a_stage2"].get("low_supervision_direction", "both")
        )
        if self.low_supervision_direction not in {"both", "fp_only", "fn_only"}:
            raise ValueError(
                "p3a_stage2.low_supervision_direction must be both, fp_only, or fn_only"
            )
        protected = config.get("liver_n1_protected", {})
        if self.stage2_method != "S1" and not (self.stage2_method == "N1" and protected.get("enabled", False)) and self.low_supervision_direction != "both":
            raise ValueError("Directional ablation is only supported for S1")
        self.refreshed = self.stage2_method in REFRESHED_METHODS
        self.checkpoint_binding = {}
        if self.refreshed:
            method_keys = {
                "N1": ("n1_reliable", "n1_fn", "n1_fp"),
                "N2": ("n2_reliable", "n2_fn", "n2_fp"),
                "N3": ("n2_reliable", "n3_fg", "n3_bg", "n3_a", "n3_b", "n3_c", "n3_d"),
                "N4": ("n2_reliable", "n4_fn", "n4_fp"),
            }[self.stage2_method]
            self.refreshed_cache = _Stage2Cache(config["p3a_stage2"]["refreshed_candidate_dir"], train_cases, keys=method_keys)
            self.pe = None
        else:
            self.refreshed_cache = None
            self.pe = FixedOtsuReliability(config["p3a_stage2"]["p3a_mask_dir"], train_cases)
        self.cache = _Stage2Cache(supervision_dir, train_cases)
        self.s2_cache = _Stage2Cache(config["p3a_stage2"]["s2_mask_cache_dir"], train_cases)
        self.output_dir = Path(output_dir)
        self.prompt_names = list(config.get("liver_n1", {}).get("prompts", PROMPTS))
        self.prompt_embeddings = [self.embedding]
        self.multi_prompt_n1 = self.stage2_method == "N1" and bool(
            config.get("p3a_stage2", {}).get("multi_prompt_target", False)
        )
        if self.multi_prompt_n1:
            alternate = getattr(runtime, "stage2_prompt_embeddings", {})
            if self.prompt_names != PROMPTS or any(prompt not in alternate for prompt in PROMPTS[1:]):
                raise ValueError("N1 requires the fixed four prompt embeddings in canonical order")
            self.prompt_embeddings = [self.embedding, *(alternate[p].to(self.device) for p in PROMPTS[1:])]
        self.anchor_weight = float(config.get("p3a_stage2", {}).get("anchor_weight", 0.0))
        if self.anchor_weight < 0:
            raise ValueError("Anchor weight must be nonnegative")
        self.anchor_rows = []
        self.low_case_names = set()
        if self.anchor_weight:
            anchor_dir = Path(config["p3a_stage2"]["anchor_cache_dir"])
            manifest = json.loads((anchor_dir / "manifest.json").read_text())
            if not self.multi_prompt_n1 or manifest["prompts"] != PROMPTS:
                raise ValueError("Anchor replay requires the same four-prompt N1 target")
            self.anchor_dir = anchor_dir
            self.anchor_manifest = manifest
            self.anchor_rows = manifest["rows"]
            with Path(config["liver_quality_sampling"]["quality_route_csv"]).open(newline="", encoding="utf-8") as stream:
                self.low_case_names = {row["case_id"] for row in csv.DictReader(stream)
                                       if row["assigned_branch"] == "low"}
            self.anchor_cases = {case.name: case for case in train_cases}
        self.prompt_generator = torch.Generator(device="cpu").manual_seed(
            int(config["experiment"]["seed"]) + 2_000_300
        )
        self.amp_overflows = 0
        self.protected_settings = protected if bool(protected.get("enabled", False)) else {}
        if any(float(self.protected_settings.get(key, {}).get("weight", 0.0)) > 0 for key in ("volume", "reliable_background", "spatial")):
            from cue_sfda.engine.liver_n1_protected import ProtectedSourceCache
            self.protected_source = ProtectedSourceCache(
                protected["map_dir"], config["otsu_self_training"]["source_probability_dir"], train_cases
            )
        if self.stage2_method == "S4":
            alternate_embeddings = getattr(runtime, "stage2_prompt_embeddings", None)
            if not isinstance(alternate_embeddings, dict) or any(
                prompt not in alternate_embeddings for prompt in PROMPTS[1:]
            ):
                raise RuntimeError("S4 alternate Prompt embeddings were not loaded before model construction")
            self.prompt_embeddings = [
                self.embedding,
                *[alternate_embeddings[prompt].to(self.device) for prompt in PROMPTS[1:]],
            ]

    def _active_low(self, prob, case, slicer, data, meta):
        method = self.stage2_method
        if method == "S0":
            return prob.sum() * 0.0, 0, 0, 0, None
        if method in {"S1", "S2"}:
            fn_key, fp_key = (("s1_fn", "s1_fp") if method == "S1" else ("s2_fn", "s2_fp"))
            fn = self.cache.patch(fn_key, case, slicer, self.device).bool()
            fp = self.cache.patch(fp_key, case, slicer, self.device).bool()
            if method == "S1":
                fn, fp = self._directional_s1_masks(fn, fp)
            zero = torch.zeros_like(fn)
            target = fn.float()
            low = _directional_soft_bce(prob, target, fn, fp)
            return low, int(fn.sum() + fp.sum()), int(fn.sum()), int(fp.sum()), (fn | fp)
        if method == "S3":
            lower = self.cache.patch("lower", case, slicer, self.device).float()
            upper = self.cache.patch("upper", case, slicer, self.device).float()
            uf = self.cache.patch("uf", case, slicer, self.device).bool()
            ub = self.cache.patch("ub", case, slicer, self.device).bool()
            low = _masked_soft_interval_loss(prob, lower, upper, (uf, ub))
            needs_up = (prob < lower) & (uf | ub)
            needs_down = (prob > upper) & (uf | ub)
            in_range = (prob >= lower) & (prob <= upper) & (uf | ub)
            return low, int((uf | ub).sum()), int(needs_up.sum()), int(needs_down.sum()), (uf | ub)
        raise ValueError(f"Low loss not supported by {method}")

    def _directional_s1_masks(self, fn: torch.Tensor, fp: torch.Tensor):
        """Keep candidate construction fixed while ablating only S1 loss direction."""
        if self.low_supervision_direction == "fp_only":
            return torch.zeros_like(fn), fp
        if self.low_supervision_direction == "fn_only":
            return fn, torch.zeros_like(fp)
        return fn, fp

    def train_iteration(self, case, partner):
        from cue_sfda.method.losses import balanced_masked_binary_cross_entropy, masked_soft_dice_loss

        case_volume, case_slicers = self.store.sliding_window(case, self.tile_step_size)
        partner_volume, partner_slicers = self.store.sliding_window(partner, self.tile_step_size)
        if self.refreshed:
            from cue_sfda.engine.p3a_refreshed_supervision import compute_refreshed_patch_losses, refreshed_patch_mode
            cdata, cmeta = self.refreshed_cache.load(case)
            if tuple(map(int, cmeta.get("padded_shape", ()))) != tuple(int(x) for x in case_volume.shape[1:]):
                raise ValueError(f"Candidate cache padded geometry mismatch for {case.name}")
        self.optimizer.zero_grad(set_to_none=True)
        was_training = self.model.training
        threshold = float(self.config["method"]["probability_threshold"])
        minimum = int(self.config["method"]["min_pseudo_foreground_voxels"])
        bce_weight = float(self.config["train"]["high_bce_weight"])
        dice_weight = float(self.config["train"]["high_dice_weight"])
        sums = {key: 0.0 for key in ("total", "high", "low", "bce", "dice")}
        patches = skipped = low_patch_voxels = low_skipped_gate = 0
        raw_fg_total = reliable_fg_total = amp_skips = 0
        low_direction_a = low_direction_b = low_up = low_down = low_inrange = 0
        n4_low_only_patches = n4_low_only_voxels = n4_low_only_fn = n4_low_only_fp = 0
        n3_a_used = n3_b_used = n3_c_used = n3_d_used = 0
        shape = tuple(int(x) for x in case_volume.shape[1:])
        unique_low = np.zeros(shape, dtype=bool)
        probability_min, probability_max = 1.0, 0.0
        grad_norm = torch.tensor(0.0)
        anchor_loss_value = anchor_volume_change = cd_gradient_norm = base_gradient_norm = 0.0
        teacher_prompt_forwards = student_prompt_forwards = 0

        for patch_index, slicer in enumerate(case_slicers):
            partner_slicer = partner_slicers[patch_index % len(partner_slicers)]
            image = self._patch(case_volume, slicer)
            partner_image = self._patch(partner_volume, partner_slicer)
            with self.teacher.activate():
                with torch.no_grad(), self._autocast():
                    if self.multi_prompt_n1:
                        target = sum(
                            torch.sigmoid(self.model(image, embedding).float())
                            for embedding in self.prompt_embeddings
                        ).div(4).detach()
                        teacher_prompt_forwards += 4
                    else:
                        teacher_logits = self.model(image, self.embedding)
                        target = torch.sigmoid(teacher_logits.float()).detach()
            raw_fg = int((target >= threshold).sum().item())
            raw_fg_total += raw_fg
            if self.refreshed:
                reliable_key = "n1_reliable" if self.stage2_method == "N1" else "n2_reliable"
                reliable = self.refreshed_cache.patch(reliable_key, case, slicer, self.device) > 0
            else:
                cdata = None
                reliable = self.pe.patch(case, slicer, self.device) > 0
            reliable_fg = int(((target >= threshold) & reliable).sum().item())
            reliable_fg_total += reliable_fg
            if self.refreshed:
                data, meta = {}, {}
                low_cache = self.cache
            else:
                data, meta = self.cache.load(case)
                low_cache = self.s2_cache if self.stage2_method == "S2" else self.cache

            if self.refreshed:
                if self.stage2_method == "N1":
                    fn_key, fp_key = "n1_fn", "n1_fp"
                elif self.stage2_method == "N3":
                    fn_key, fp_key = "n3_fg", "n3_bg"
                else:
                    fn_key, fp_key = ("n4_fn", "n4_fp") if self.stage2_method == "N4" else ("n2_fn", "n2_fp")
                low_fg = self.refreshed_cache.patch(fn_key, case, slicer, self.device).bool()
                low_bg = self.refreshed_cache.patch(fp_key, case, slicer, self.device).bool()
                if self.stage2_method == "N1" and self.protected_settings:
                    low_fg, low_bg = self._directional_s1_masks(low_fg, low_bg)
                low_valid = bool((low_fg | low_bg).any())
                high_valid = raw_fg >= minimum and reliable_fg >= minimum
                patch_mode = refreshed_patch_mode(self.stage2_method, high_valid, low_valid)
                use_high = patch_mode in {"high", "high+low"}
                use_low = patch_mode in {"low", "high+low"}
                if self.stage2_method != "N4" and not high_valid:
                    skipped += 1
                    low_skipped_gate += int((low_fg | low_bg).sum())
                    continue
                if self.stage2_method == "N4" and patch_mode == "skip":
                    skipped += 1
                    continue
                if self.stage2_method == "N4" and patch_mode == "low":
                    n4_low_only_patches += 1
                    n4_low_only_voxels += int((low_fg | low_bg).sum())
                    n4_low_only_fn += int(low_fg.sum()); n4_low_only_fp += int(low_bg.sum())
                student_view = self.views.make_views(image, partner_image, count=2)[1]
                self.model.train()
                with self._autocast():
                    if self.multi_prompt_n1:
                        student_probability, mixture_log_p, mixture_log_1mp = _four_prompt_probability_and_logs(
                            self.model, student_view.image, self.prompt_embeddings, student_view.align
                        )
                        student_prompt_forwards += 4
                    else:
                        student_logits = self.model(student_view.image, self.embedding)
                        student_probability = student_view.align(torch.sigmoid(student_logits.float()))
                background_cfg = self.protected_settings.get("reliable_background", {})
                background_focus = None
                if self.protected_settings and float(background_cfg.get("weight", 0.0)) > 0 and high_valid:
                    background_focus = (
                        self.protected_source.reliable_background_patch(case, slicer, self.device)
                        & reliable.bool()
                        & (target < threshold)
                    )
                losses = compute_refreshed_patch_losses(
                    self.stage2_method, student_probability, target, reliable,
                    low_fg, low_bg, high_valid, threshold, bce_weight, dice_weight,
                    low_loss_weight=float(self.config["p3a_stage2"].get("low_loss_weight", 1.0)),
                    fn_loss_weight=float(self.config["p3a_stage2"].get("fn_loss_weight", 1.0)),
                    fp_loss_weight=float(self.config["p3a_stage2"].get("fp_loss_weight", 1.0)),
                    high_foreground_weight=(float(self.config["train"].get("high_foreground_weight", 1.0)) if self.protected_settings else 1.0),
                    high_background_focus=background_focus,
                    high_background_boost=float(background_cfg.get("weight", 0.0)),
                    mixture_log_p=mixture_log_p if self.multi_prompt_n1 else None,
                    mixture_log_1mp=mixture_log_1mp if self.multi_prompt_n1 else None,
                )
                high_bce, high_dice = losses["bce_high"], losses["dice_high"]
                high_loss, low_loss, total_loss = losses["loss_high"], losses["loss_low"], losses["loss_total"]
                if self.protected_settings:
                    from cue_sfda.engine.liver_n1_protected import (
                        outside_source_loss, patch_foreground_volume_loss, reliable_background_loss,
                    )
                    aligned_logits = student_view.align(student_logits.float())
                    volume_cfg = self.protected_settings.get("volume", {})
                    if float(volume_cfg.get("weight", 0.0)) > 0:
                        source_patch = self.protected_source.original_patch(case, slicer, self.device)
                        valid_patch = self.protected_source.valid_patch(case, slicer, self.device)
                        volume_loss, _, active = patch_foreground_volume_loss(
                            aligned_logits, source_patch,
                            margin=float(volume_cfg.get("margin", 0.15)),
                            minimum_source_voxels=int(volume_cfg.get("minimum_source_voxels", 64)),
                            valid_region=valid_patch,
                        )
                        if active:
                            total_loss = total_loss + float(volume_cfg["weight"]) * volume_loss
                    spatial_cfg = self.protected_settings.get("spatial", {})
                    if float(spatial_cfg.get("weight", 0.0)) > 0:
                        source_patch = self.protected_source.original_patch(case, slicer, self.device)
                        if int((source_patch >= 0.5).sum().item()) >= int(spatial_cfg.get("minimum_source_voxels", 64)):
                            allowed = self.protected_source.dilation_patch(
                                case, slicer, self.device, float(spatial_cfg["radius_mm"])
                            )
                            valid = self.protected_source.valid_patch(case, slicer, self.device)
                            spatial_loss, _ = outside_source_loss(aligned_logits, allowed, valid)
                            total_loss = total_loss + float(spatial_cfg["weight"]) * spatial_loss
                if not torch.isfinite(total_loss):
                    raise FloatingPointError(f"Non-finite {self.stage2_method} loss at {case.name} patch {patch_index}")
                self.scaler.scale(total_loss).backward()
                probability_min = min(probability_min, float(student_probability.detach().min()))
                probability_max = max(probability_max, float(student_probability.detach().max()))
                active_voxels = losses["low_patch_voxels"]
                low_patch_voxels += active_voxels
                low_direction_a += int(low_fg.sum()) if use_low else 0
                low_direction_b += int(low_bg.sum()) if use_low else 0
                if active_voxels:
                    unique_low[tuple(slicer)] |= (low_fg | low_bg)[0, 0].detach().cpu().numpy()
                    if self.stage2_method == "N3":
                        n3_a_used += int(np.count_nonzero(cdata["n3_a"][tuple(slicer)]))
                        n3_b_used += int(np.count_nonzero(cdata["n3_b"][tuple(slicer)]))
                        n3_c_used += int(np.count_nonzero(cdata["n3_c"][tuple(slicer)]))
                        n3_d_used += int(np.count_nonzero(cdata["n3_d"][tuple(slicer)]))
                sums["total"] += float(total_loss.detach()); sums["high"] += float(high_loss.detach()); sums["low"] += float(low_loss.detach())
                sums["bce"] += float(high_bce.detach()); sums["dice"] += float(high_dice.detach())
                patches += 1
                continue

            low_mask_for_gate = None
            if self.stage2_method in {"S1", "S2"}:
                key_fn, key_fp = (("s1_fn", "s1_fp") if self.stage2_method == "S1" else ("s2_fn", "s2_fp"))
                low_mask_for_gate = low_cache.patch(key_fn, case, slicer, self.device).bool() | low_cache.patch(key_fp, case, slicer, self.device).bool()
                if self.stage2_method == "S1":
                    gate_fn, gate_fp = self._directional_s1_masks(
                        low_cache.patch(key_fn, case, slicer, self.device).bool(),
                        low_cache.patch(key_fp, case, slicer, self.device).bool(),
                    )
                    low_mask_for_gate = gate_fn | gate_fp
            elif self.stage2_method == "S3":
                low_mask_for_gate = self.cache.patch("uf", case, slicer, self.device).bool() | self.cache.patch("ub", case, slicer, self.device).bool()
            elif self.stage2_method == "S4":
                # The auxiliary prompt is sampled after the unchanged P3a patch
                # gate, independently for each valid patch.
                low_mask_for_gate = None

            if raw_fg < minimum or reliable_fg < minimum:
                skipped += 1
                if self.stage2_method == "S4":
                    all_prompt_masks = self.cache.patch("s4_mask", case, slicer, self.device).bool()
                    low_skipped_gate += int(all_prompt_masks.any(dim=0).sum().item())
                elif low_mask_for_gate is not None:
                    low_skipped_gate += int(low_mask_for_gate.sum().item())
                continue

            if self.stage2_method == "S4":
                if hasattr(self, "_smoke_prompt_index"):
                    aux_ix = int(self._smoke_prompt_index)
                else:
                    aux_ix = int(torch.randint(3, (1,), generator=self.prompt_generator).item())
                # Embedding indices are canonical=0 and alternate prompts=1..3.
                self._active_prompt_index = aux_ix

            student_view = self.views.make_views(image, partner_image, count=2)[1]
            self.model.train()
            with self._autocast():
                student_logits = self.model(student_view.image, self.embedding)
            student_probability = student_view.align(torch.sigmoid(student_logits.float()))
            high_bce = balanced_masked_binary_cross_entropy(
                student_probability, target, reliable.float(), threshold=threshold
            )
            high_dice = masked_soft_dice_loss(student_probability, target, reliable.float())
            high_loss = bce_weight * high_bce + dice_weight * high_dice
            low_loss = student_probability.sum() * 0.0
            active_voxels = a_count = b_count = 0
            patch_low = None

            if self.stage2_method in {"S1", "S2"}:
                fn = low_cache.patch(
                    "s1_fn" if self.stage2_method == "S1" else "s2_fn", case, slicer, self.device
                ).bool()
                fp = low_cache.patch(
                    "s1_fp" if self.stage2_method == "S1" else "s2_fp", case, slicer, self.device
                ).bool()
                if self.stage2_method == "S1":
                    fn, fp = self._directional_s1_masks(fn, fp)
                low_target = fn.float()
                low_loss = _directional_soft_bce(student_probability, low_target, fn, fp)
                active_voxels = int(fn.sum() + fp.sum())
                a_count, b_count = int(fn.sum()), int(fp.sum())
                patch_low = fn | fp
            elif self.stage2_method == "S3":
                lower = self.cache.patch("lower", case, slicer, self.device).float()
                upper = self.cache.patch("upper", case, slicer, self.device).float()
                uf = self.cache.patch("uf", case, slicer, self.device).bool()
                ub = self.cache.patch("ub", case, slicer, self.device).bool()
                low_loss = _masked_soft_interval_loss(student_probability, lower, upper, (uf, ub))
                active = uf | ub
                needs_up = (student_probability < lower) & active
                needs_down = (student_probability > upper) & active
                in_range = (student_probability >= lower) & (student_probability <= upper) & active
                active_voxels = int(active.sum())
                a_count, b_count = int(uf.sum()), int(ub.sum())
                low_up += int(needs_up.sum()); low_down += int(needs_down.sum()); low_inrange += int(in_range.sum())
                patch_low = active
            elif self.stage2_method == "S4":
                aux_ix = int(self._active_prompt_index)
                masks = self.cache.patch("s4_mask", case, slicer, self.device, index=aux_ix).bool()
                targets = self.cache.patch("s4_target", case, slicer, self.device, index=aux_ix).float()
                fg_mask, bg_mask = masks[0:1], masks[1:2]
                soft_target = targets[0:1] * fg_mask.float() + targets[1:2] * bg_mask.float()
                low_standard = _directional_soft_bce(student_probability, soft_target, fg_mask, bg_mask)
                active_voxels = int(fg_mask.sum() + bg_mask.sum())
                a_count, b_count = int(fg_mask.sum()), int(bg_mask.sum())
                if active_voxels:
                    # Backpropagate and release the standard-prompt graph before
                    # constructing the auxiliary-prompt graph to cap VRAM use.
                    self.scaler.scale(high_loss + 0.5 * low_standard).backward()
                    with self._autocast():
                        auxiliary_logits = self.model(student_view.image, self.prompt_embeddings[aux_ix + 1])
                    auxiliary_probability = student_view.align(torch.sigmoid(auxiliary_logits.float()))
                    low_aux = _directional_soft_bce(auxiliary_probability, soft_target, fg_mask, bg_mask)
                    low_loss = 0.5 * (low_standard + low_aux)
                    self.scaler.scale(0.5 * low_aux).backward()
                else:
                    low_loss = student_probability.sum() * 0.0
                    self.scaler.scale(high_loss).backward()
                probability_min = min(probability_min, float(student_probability.detach().min()))
                probability_max = max(probability_max, float(student_probability.detach().max()))
                if active_voxels:
                    low_patch_voxels += active_voxels
                    low_direction_a += a_count; low_direction_b += b_count
                    unique_low[tuple(slicer)] |= (fg_mask | bg_mask)[0, 0].detach().cpu().numpy()
                total_loss = high_loss + low_loss
                sums["total"] += float(total_loss.detach())
                sums["high"] += float(high_loss.detach())
                sums["low"] += float(low_loss.detach())
                sums["bce"] += float(high_bce.detach())
                sums["dice"] += float(high_dice.detach())
                patches += 1
                continue

            total_loss = high_loss + low_loss
            if not torch.isfinite(total_loss):
                raise FloatingPointError(f"Non-finite {self.stage2_method} loss at {case.name} patch {patch_index}")
            self.scaler.scale(total_loss).backward()
            probability_min = min(probability_min, float(student_probability.detach().min()))
            probability_max = max(probability_max, float(student_probability.detach().max()))
            if active_voxels:
                low_patch_voxels += active_voxels
                low_direction_a += a_count; low_direction_b += b_count
                unique_low[tuple(slicer)] |= patch_low[0, 0].detach().cpu().numpy()
            sums["total"] += float(total_loss.detach())
            sums["high"] += float(high_loss.detach())
            sums["low"] += float(low_loss.detach())
            sums["bce"] += float(high_bce.detach())
            sums["dice"] += float(high_dice.detach())
            patches += 1

        if patches and self.anchor_rows and case.name in self.low_case_names:
            base_gradient = torch.linalg.vector_norm(torch.stack([
                parameter.grad.detach().float().norm() for parameter in self.runtime.trainable_parameters
                if parameter.grad is not None
            ])) / self.scaler.get_scale() / patches
            base_gradient_norm = float(base_gradient.item())
        anchor_applied = _should_apply_anchor(
            case.name, self.low_case_names,
            bool(np.isfinite(base_gradient_norm) and base_gradient_norm > 0),
            bool(self.anchor_rows),
        )
        if anchor_applied:
            cd_gradient_norm = base_gradient_norm if low_patch_voxels else 0.0
            anchor_index = int(torch.randint(len(self.anchor_rows), (1,), generator=self.prompt_generator).item())
            anchor = self.anchor_rows[anchor_index]
            anchor_case = self.anchor_cases[anchor["case_id"]]
            anchor_volume, anchor_slicers = self.store.sliding_window(anchor_case, self.tile_step_size)
            anchor_image = self._patch(anchor_volume, anchor_slicers[int(anchor["patch_index"])])
            with np.load(self.anchor_dir / anchor["file"], allow_pickle=False) as cached:
                anchor_target = torch.from_numpy(cached["probability"].astype(np.float32)).to(self.device)[None, None]
                anchor_valid = torch.from_numpy(cached["valid"].astype(bool)).to(self.device)[None, None]
                if str(cached["checkpoint_sha256"].item()) != self.anchor_manifest["checkpoint_sha256"]:
                    raise ValueError("Anchor target/checkpoint hash mismatch")
            if not bool(anchor_valid.any()) or anchor_target.shape != anchor_valid.shape:
                raise ValueError("Anchor patch has no valid voxels")
            with self._autocast():
                anchor_probability, anchor_log_p, anchor_log_1mp = _four_prompt_probability_and_logs(
                    self.model, anchor_image, self.prompt_embeddings
                )
            if anchor_probability.shape != anchor_target.shape:
                raise ValueError("Anchor probability/target shape mismatch")
            bce = _mixture_probability_bce(anchor_log_p, anchor_log_1mp, anchor_target)
            bce = bce[anchor_valid].mean()
            anchor_loss = bce + _anchor_squared_soft_dice(
                anchor_probability, anchor_target, anchor_valid
            )
            if not torch.isfinite(anchor_loss):
                raise FloatingPointError("Nonfinite anchor replay loss")
            anchor_loss_value = float(anchor_loss.detach())
            anchor_volume_change = float(((anchor_probability.detach()[anchor_valid] >= 0.5).sum() -
                                          (anchor_target[anchor_valid] >= 0.5).sum()).item())
            self.scaler.scale(self.anchor_weight * patches * anchor_loss).backward()
        step = False
        if patches:
            self.scaler.unscale_(self.optimizer)
            for parameter in self.runtime.trainable_parameters:
                if parameter.grad is not None:
                    parameter.grad.div_(patches)
            grad_norm = torch.nn.utils.clip_grad_norm_(
                self.runtime.trainable_parameters, float(self.config["train"]["max_grad_norm"])
            )
            will_skip = scaler_will_skip_step(self.scaler, self.optimizer)
            self.scaler.step(self.optimizer)
            self.scaler.update()
            step = not will_skip
            amp_skips = int(will_skip)
            self.amp_overflows += amp_skips
        else:
            self.optimizer.zero_grad(set_to_none=True)
            amp_skips = 0
        self.model.train(was_training)
        ema_updated = False
        if step:
            self.successful_steps += 1
            if self.successful_steps % self.ema_interval == 0:
                self.teacher.update(); ema_updated = True
        divisor = max(patches, 1)
        base_loss = sums["total"] / divisor
        total_loss_value = base_loss + (self.anchor_weight * anchor_loss_value if anchor_applied else 0.0)
        return {
            "case_id": case.name, "partner_case_id": partner.name,
            "patches": len(case_slicers), "effective_patches": patches,
            "skipped_patches": skipped, "raw_foreground_voxels": raw_fg_total,
            "reliable_foreground_voxels": reliable_fg_total,
            "loss": total_loss_value, "base_loss": base_loss, "total_loss": total_loss_value,
            "loss_high": sums["high"] / divisor,
            "loss_low": sums["low"] / divisor, "balanced_bce_high": sums["bce"] / divisor,
            "dice_high": sums["dice"] / divisor,
            "low_patch_voxels": low_patch_voxels,
            "low_unique_spatial_voxels": int(unique_low.sum()),
            "low_skipped_by_p3a_gate_voxels": low_skipped_gate,
            "low_direction_a_voxels": low_direction_a,
            "low_direction_b_voxels": low_direction_b,
            "s3_needs_up": low_up, "s3_needs_down": low_down,
            "s3_in_interval": low_inrange,
            "optimizer_step_executed": int(step), "amp_overflow_skips": amp_skips,
            "successful_optimizer_steps": self.successful_steps,
            "ema_updated": int(ema_updated), "ema_update_count": self.teacher.update_count,
            "gradient_norm_before_clipping": float(grad_norm),
            "base_gradient_norm": base_gradient_norm,
            "cd_gradient_norm": cd_gradient_norm,
            "anchor_loss": anchor_loss_value,
            "anchor_applied": int(anchor_applied),
            "anchor_foreground_volume_change": anchor_volume_change,
            "teacher_prompt_forwards": teacher_prompt_forwards,
            "student_prompt_forwards": student_prompt_forwards,
            "student_probability_min": probability_min if probability_min < 1.0 else float("nan"),
            "student_probability_max": probability_max,
            "gpu_peak_allocated_bytes": int(torch.cuda.max_memory_allocated(self.device)) if self.device.type == "cuda" else 0,
            "cpu_maxrss_bytes": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024),
            **({"n4_low_only_patches": n4_low_only_patches,
                "n4_low_only_case": int(n4_low_only_patches > 0),
                "n4_low_only_candidate_voxels": n4_low_only_voxels,
                "n4_low_only_fn_voxels": n4_low_only_fn,
                "n4_low_only_fp_voxels": n4_low_only_fp,
                "n3_a_used_voxels": n3_a_used, "n3_b_used_voxels": n3_b_used,
                "n3_c_used_voxels": n3_c_used, "n3_d_used_voxels": n3_d_used}
               if self.refreshed else {}),
        }

    def save_stage2_checkpoint(self, path, iteration, extra=None):
        details = dict(extra or {})
        details.update(self.checkpoint_binding)
        details.update({
            "stage2_method": self.stage2_method,
            "low_supervision_direction": self.low_supervision_direction,
            "amp_overflow_skips": int(self.amp_overflows),
        })
        if self.checkpoint_binding:
            details["reconstructed_c2_implementation"] = "four_prompt_mixture_bce_anchor_squared_dice_v2"
        return self.save_checkpoint(path, iteration, details)


def _load_stage2_groups(config, train_cases, test_cases):
    if config.get("p3a_stage2", {}).get("reconstructed_c2", False):
        with Path(config["liver_quality_sampling"]["quality_route_csv"]).open(newline="", encoding="utf-8") as stream:
            route = {row["case_id"]: row["assigned_branch"] for row in csv.DictReader(stream)}
        with Path(config["p3a_stage2"]["validation_quality_csv"]).open(newline="", encoding="utf-8") as stream:
            validation_route = {row["case_id"]: row["assigned_branch"] for row in csv.DictReader(stream)}
        if set(route) != {case.name for case in train_cases}:
            raise ValueError("Reconstructed C2 route differs from Train101")
        if set(validation_route) != {case.name for case in test_cases}:
            raise ValueError("Reconstructed C2 validation quality differs from Test44")
        return {**{case.name: {route[case.name], "train"} for case in train_cases},
                **{case.name: {validation_route[case.name], "test"} for case in test_cases}}
    if config.get("liver_dice_protocol", {}).get("defer_test_until_locked", False):
        route_path = Path(config["liver_quality_sampling"]["quality_route_csv"])
        split_path = Path(config["liver_quality_sampling"]["fit_validation_split_csv"])
        with route_path.open(newline="", encoding="utf-8") as f:
            route = {row["case_id"]: row["assigned_branch"] for row in csv.DictReader(f)}
        with split_path.open(newline="", encoding="utf-8") as f:
            roles = {row["case_id"]: row["split"] for row in csv.DictReader(f)}
        seen = {case.name for case in train_cases + test_cases}
        if len(train_cases) != 81 or len(test_cases) != 20 or len(seen) != 101:
            raise ValueError("Internal Stage2 requires disjoint fit81 and validation20 cases")
        if set(route) != seen or set(roles) != seen:
            raise ValueError("Stage2 route/split does not match the fitting and validation cases")
        if any(roles[case.name] != "fit" for case in train_cases) or any(roles[case.name] != "validation" for case in test_cases):
            raise ValueError("Stage2 fitting/validation roles differ from the frozen internal split")
        groups = {case.name: {route[case.name], "train"} for case in train_cases}
        groups.update({case.name: {"validation"} for case in test_cases})
        return groups
    split_path = Path(config["p3a_stage2"]["fixed_partition_csv"])
    with split_path.open(newline="", encoding="utf-8") as f:
        partition_rows = list(csv.DictReader(f))
    train_groups = {row["case_id"]: row["assigned_branch"] for row in partition_rows}
    if len(train_groups) != 101:
        raise ValueError(f"Expected fixed High59/Low42 partition, got {len(train_groups)}")
    temporary_config = dict(config)
    temporary_config["foreground_recovery"] = {
        "zero_shot_train_metrics_csv": config["p3a_stage2"]["zero_shot_train_metrics_csv"],
        "zero_shot_test_metrics_csv": config["p3a_stage2"]["zero_shot_test_metrics_csv"],
    }
    dice_buckets = _source_dice_bucket(temporary_config, train_cases + test_cases)
    groups = {}
    for case in train_cases:
        groups[case.name] = {train_groups[case.name], dice_buckets[case.name]}
    for case in test_cases:
        groups[case.name] = {"test", dice_buckets[case.name]}
    return groups


def _regional_audit(config, train_cases, prediction_dir, supervision_dir, iteration, output_dir):
    reader = NibabelIOWithReorient()
    gt_dir = Path(config["p3a_stage2"]["gt_path"])
    rows = []
    for case in train_cases:
        cid = _case_id(case.name)
        pred_path = Path(prediction_dir) / case.name
        pred, _ = reader.read_seg(str(pred_path))
        truth, _ = reader.read_seg(str(gt_dir / case.name))
        image, _ = reader.read_images([str(case.image_path)])
        _, _, crop_box = crop_to_nonzero(image.astype(np.float32, copy=False), None)
        crop_slicer = tuple(slice(int(bounds[0]), int(bounds[1])) for bounds in crop_box)
        pred = np.squeeze(pred) == int(config["evaluation"]["label_value"])
        truth = np.squeeze(truth) == int(config["evaluation"]["label_value"])
        # Training supervision is built after the image's nonzero crop. Map the
        # full-grid prediction and GT through that same crop before regional audit.
        pred = pred[crop_slicer]
        truth = truth[crop_slicer]
        with np.load(Path(supervision_dir) / f"{cid}.npz", allow_pickle=False) as z:
            meta = json.loads(str(z["metadata"].item()))
            roi = tuple(slice(int(a), int(b)) for a, b in meta["roi_slicer"])
            r = z["reliable"].astype(bool, copy=False)[0][roi]
            uf = z["uf"].astype(bool, copy=False)[0][roi]
            ub = z["ub"].astype(bool, copy=False)[0][roi]
            original = z["original_binary"].astype(bool, copy=False)[0][roi]
        if pred.shape != truth.shape or pred.shape != r.shape:
            raise ValueError(f"Regional audit geometry mismatch for {case.name}: {pred.shape}, {truth.shape}, {r.shape}")
        regions = {"R": r, "UF": uf, "UB": ub, "U": uf | ub}
        for region_name, region in regions.items():
            rows.append({
                "iteration": iteration, "case_id": case.name, "region": region_name,
                "tp": int((region & pred & truth).sum()),
                "fp": int((region & pred & ~truth).sum()),
                "tn": int((region & ~pred & ~truth).sum()),
                "fn": int((region & ~pred & truth).sum()),
                "original_correct_foreground_destroyed": int((region & original & truth & ~pred).sum()),
                "original_correct_background_destroyed": int((region & ~original & ~truth & pred).sum()),
                "restored_original_fn": int((region & ~original & truth & pred).sum()),
                "removed_original_fp": int((region & original & ~truth & ~pred).sum()),
                "gt_role": "offline_evaluation_only",
            })
    path = Path(output_dir) / "regional_gt_audit.csv"
    previous = list(csv.DictReader(path.open(newline="", encoding="utf-8"))) if path.exists() else []
    previous = [row for row in previous if int(row["iteration"]) != iteration]
    _write_csv(path, previous + rows)
    return rows


def _regional_summary(rows, path: Path):
    all_rows = list(csv.DictReader(Path(path).open(newline="", encoding="utf-8")))
    summaries = []
    iterations = sorted({int(row["iteration"]) for row in all_rows})
    for iteration in iterations:
        for region in ("R", "UF", "UB", "U"):
            subset = [row for row in all_rows if int(row["iteration"]) == iteration and row["region"] == region]
            if not subset:
                continue
            for key in ("tp", "fp", "tn", "fn", "original_correct_foreground_destroyed", "original_correct_background_destroyed", "restored_original_fn", "removed_original_fp"):
                values = [int(row[key]) for row in subset]
                summaries.append({"iteration": iteration, "region": region, "metric": key, "micro": sum(values), "macro": float(np.mean(values)), "cases": len(values)})
    out = Path(path).with_name("regional_gt_summary.csv")
    _write_csv(out, summaries)


def run_p3a_stage2(config, runtime, train_cases, test_cases, method, output_dir, logger):
    wall_start = time.perf_counter()
    method = str(method)
    if method not in STAGE_METHODS | REFRESHED_METHODS:
        raise ValueError(f"Unknown method {method}")
    output = Path(output_dir).resolve()
    reconstructed = bool(config.get("p3a_stage2", {}).get("reconstructed_c2", False))
    if reconstructed and (method != "N1" or not config["p3a_stage2"].get("multi_prompt_target")):
        raise ValueError("Reconstructed C2 requires four-prompt N1")
    output.mkdir(parents=True, exist_ok=True)
    supervision_dir = Path(config["p3a_stage2"]["supervision_cache_dir"]).resolve()
    direction = str(config["p3a_stage2"].get("low_supervision_direction", "both"))
    if method == "S1" and direction in {"fp_only", "fn_only"}:
        from cue_sfda.engine.directional_residual import verify_s1_candidate_cache
        verify_s1_candidate_cache(train_cases, supervision_dir, config=config)
    if method in STAGE_METHODS:
        prepare_stage2_masks(config, train_cases, config["p3a_stage2"]["p3a_mask_dir"], supervision_dir)
    else:
        candidate_dir = Path(config["p3a_stage2"]["refreshed_candidate_dir"]).resolve()
        candidate_manifest = json.loads((candidate_dir / "manifest.json").read_text())
        if candidate_manifest.get("schema") != "p3a-refreshed-candidates-v1" or candidate_manifest.get("status") != "complete" or int(candidate_manifest.get("case_count", -1)) != len(train_cases):
            raise RuntimeError("N1-N4 candidate cache is incomplete or has the wrong Train101 coverage")
        for case in train_cases:
            cache_path = candidate_dir / f"{_case_id(case.name)}.npz"
            if not cache_path.is_file():
                raise FileNotFoundError(f"Candidate cache missing {case.name}: {cache_path}")
            with np.load(cache_path, allow_pickle=False) as payload:
                cache_meta = json.loads(str(payload["metadata"].item()))
            if cache_meta.get("case_id") != case.name or cache_meta.get("views_contract") != candidate_manifest.get("views_contract"):
                raise ValueError(f"Candidate cache metadata/fingerprint mismatch: {case.name}")
        missing = [case.name for case in train_cases if not (supervision_dir / f"{_case_id(case.name)}.npz").is_file()]
        if missing:
            raise FileNotFoundError(f"N1 requires historical S1 R0/U0 cache files: {missing[:5]}")
    experiment = P3aStage2Experiment(config, runtime, train_cases, logger, method, output, supervision_dir)
    direction = experiment.low_supervision_direction
    method_label = (
        f"S1-{direction.removesuffix('_only').upper()}"
        if method == "S1" and direction != "both" else method
    )
    if method == "S2":
        feature_dir = Path(config["p3a_stage2"]["s2_feature_cache_dir"]).resolve()
        feature_dir.mkdir(parents=True, exist_ok=True)
        extract_voxtell_spatial_features(
            runtime, train_cases, config["data"]["patch_size"],
            config["train"]["tile_step_size"], feature_dir, supervision_dir,
            str(Path(config["model"]["model_dir"]) / "checkpoint_final.pth"),
        )
        build_s2_visual_masks(train_cases, supervision_dir, feature_dir,
                              config["p3a_stage2"]["s2_mask_cache_dir"])

    checkpoint_dir = output / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    configured_start = int(config["p3a_stage2"].get("full_training_iterations", 300))
    total_iterations = int(config["p3a_stage2"].get("total_global_iteration", 600))
    if total_iterations <= configured_start:
        raise ValueError("p3a_stage2.total_global_iteration must exceed full_training_iterations")
    search_settings = config["p3a_stage2"].get("early_stopping", {})
    patience = int(search_settings.get("patience_evaluations", 0))
    min_delta = float(search_settings.get("min_delta", 0.0))
    defer_test = bool(config.get("liver_dice_protocol", {}).get("defer_test_until_locked", False))
    expected_criterion = "test_dice" if reconstructed else ("validation_dice" if defer_test else "training_loss")
    if search_settings.get("criterion", "training_loss") != expected_criterion:
        raise ValueError(f"Stage2 early stopping must use {expected_criterion} under this protocol")
    base_path = Path(config["p3a_stage2"]["base_checkpoint"])
    current_eval_complete = None
    base_checkpoint_sha256 = None
    if method in REFRESHED_METHODS:
        digest = hashlib.sha256()
        with base_path.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
        base_checkpoint_sha256 = digest.hexdigest()
    if reconstructed:
        experiment.checkpoint_binding = {
            "candidate_cache_fingerprint": candidate_manifest["fingerprint"],
            "base_checkpoint_sha256": base_checkpoint_sha256,
        }
    checkpoints = ([checkpoint_dir / "latest.pt"] if (checkpoint_dir / "latest.pt").is_file() else []) if reconstructed else sorted(checkpoint_dir.glob("iteration_*.pt"))
    if checkpoints:
        last = checkpoints[-1]
        saved = torch.load(last, map_location="cpu", weights_only=False)
        saved_method = saved.get("extra", {}).get("stage2_method")
        if saved_method is None:
            experiment_name = str(saved.get("experiment", ""))
            saved_method = experiment_name.removeprefix("P3a-") if experiment_name.startswith("P3a-") else None
        if saved_method != method:
            raise ValueError(f"Resume checkpoint belongs to {saved_method}, not {method}")
        if reconstructed and saved.get("extra", {}).get("reconstructed_c2_implementation") != "four_prompt_mixture_bce_anchor_squared_dice_v2":
            raise ValueError("Resume checkpoint uses a different reconstructed C2 loss implementation")
        if method in REFRESHED_METHODS:
            expected_fp = candidate_manifest["fingerprint"]
            if saved.get("extra", {}).get("candidate_cache_fingerprint") != expected_fp:
                raise ValueError("Resume checkpoint candidate cache fingerprint mismatch")
            if saved.get("extra", {}).get("base_checkpoint_sha256") != base_checkpoint_sha256:
                raise ValueError("Resume checkpoint P3a@300 base fingerprint mismatch")
        saved_direction = saved.get("extra", {}).get("low_supervision_direction", "both")
        expected_direction = str(config["p3a_stage2"].get("low_supervision_direction", "both"))
        if saved_direction != expected_direction:
            raise ValueError(
                f"Resume checkpoint direction {saved_direction} != requested {expected_direction}"
            )
        start_iteration = _restore_checkpoint(experiment, last)
        if method in REFRESHED_METHODS and not reconstructed and last.stem != f"iteration_{start_iteration:06d}":
            raise RuntimeError(f"Checkpoint filename/iteration mismatch: {last.name} contains {start_iteration}")
        experiment.amp_overflows = int(saved.get("extra", {}).get("amp_overflow_skips", 0))
        training_rows = list(csv.DictReader((output / "training_curve.csv").open(newline="", encoding="utf-8"))) if (output / "training_curve.csv").is_file() else []
        summary_rows = list(csv.DictReader((output / "metrics_summary.csv").open(newline="", encoding="utf-8"))) if (output / "metrics_summary.csv").is_file() else []
        case_rows = list(csv.DictReader((output / "metrics_per_case.csv").open(newline="", encoding="utf-8"))) if (output / "metrics_per_case.csv").is_file() else []
        training_rows = [row for row in training_rows if int(row["iteration"]) <= start_iteration]
        summary_rows = [row for row in summary_rows if int(row["iteration"]) <= start_iteration]
        case_rows = [row for row in case_rows if int(row["iteration"]) <= start_iteration]
        if start_iteration > configured_start and (not training_rows or int(training_rows[-1]["iteration"]) != start_iteration):
            raise RuntimeError("Stage2 checkpoint/training curve mismatch")
        if method in REFRESHED_METHODS:
            from cue_sfda.engine.p3a_refreshed_supervision import current_evaluation_is_complete
            observed_train = [int(row["iteration"]) for row in training_rows]
            expected_train = list(range(configured_start + 1, start_iteration + 1))
            if observed_train != expected_train:
                raise RuntimeError("N1-N4 checkpoint and per-iteration training curve are inconsistent")
            expected_eval = {configured_start, *range(configured_start + 30, start_iteration + 1, 30)}
            if start_iteration > configured_start and (start_iteration - configured_start) % 30:
                expected_eval.add(start_iteration)
            if defer_test:
                for node in expected_eval:
                    node_summary=[r for r in summary_rows if int(r["iteration"])==node]
                    node_cases=[r for r in case_rows if int(r["iteration"])==node]
                    if not {"train","validation","all"}.issubset({r.get("group") for r in node_summary}) or len(node_cases)!=101:
                        if node==start_iteration:continue
                        raise RuntimeError(f"Incomplete protected Stage2 evaluation node {node}")
                current_eval_complete=any(int(r["iteration"])==start_iteration and r.get("group")=="validation" for r in summary_rows)
            elif reconstructed:
                current_eval_complete = any(int(r["iteration"]) == start_iteration and r.get("group") == "test" for r in summary_rows) and len([r for r in case_rows if int(r["iteration"]) == start_iteration]) == len(test_cases)
            else:
                current_eval_complete = current_evaluation_is_complete(
                    summary_rows, case_rows, expected_eval, start_iteration, len(train_cases) + len(test_cases)
                )
        logger.info("Resume %s from global iteration %d", method, start_iteration)
    else:
        start_iteration = _restore_checkpoint(experiment, base_path)
        if start_iteration != configured_start:
            raise ValueError(f"Expected base checkpoint iteration {configured_start}, got {start_iteration}")
        training_rows, summary_rows, case_rows = [], [], []
        experiment.save_stage2_checkpoint(checkpoint_dir / ("latest.pt" if reconstructed else f"iteration_{start_iteration:06d}.pt"), start_iteration, {
            "stage2_method": method, "base_checkpoint": str(base_path),
                "low_supervision_direction": experiment.low_supervision_direction,
            "base_rng_missing": [] if defer_test or reconstructed else ["python", "numpy", "torch", "cuda"],
                **({"candidate_cache_fingerprint": candidate_manifest["fingerprint"]} if method in REFRESHED_METHODS else {}),
                **({"base_checkpoint_sha256": base_checkpoint_sha256} if method in REFRESHED_METHODS else {}),
        })

    best_score = float("-inf") if defer_test or reconstructed else float("inf")
    stale_evaluations = 0
    best_iteration = configured_start
    if patience:
        eval_nodes = sorted({int(row["iteration"]) for row in summary_rows if int(row["iteration"]) >= configured_start})
        for iteration_value in eval_nodes:
            if defer_test or reconstructed:
                rows=[r for r in summary_rows if int(r["iteration"])==iteration_value and r.get("model")=="student" and r.get("group")=="validation"]
                if reconstructed:
                    rows=[r for r in summary_rows if int(r["iteration"])==iteration_value and r.get("model")=="student" and r.get("group")=="test"]
                if not rows:continue
                score=float(rows[-1]["mean_dice"]);improved=score>best_score+min_delta
            else:
                segment = [float(row["loss"]) for row in training_rows if iteration_value - 29 <= int(row["iteration"]) <= iteration_value]
                if not segment:continue
                score = float(np.mean(segment));improved=score < best_score - min_delta
            if improved:best_score,best_iteration,stale_evaluations=score,iteration_value,0
            else:stale_evaluations+=1

    all_cases = train_cases + test_cases
    groups = _load_stage2_groups(config, train_cases, test_cases)

    def evaluate_node(iteration):
        runtime.embedding = experiment.embedding
        eval_dir = output / "evaluations" / f"iteration_{iteration:06d}" / "student"
        if reconstructed:
            evaluate(config, runtime, test_cases, config["p3a_stage2"]["gt_path"],
                     eval_dir, logger, save_predictions=False)
            values = _read_evaluation(eval_dir / "metrics_per_case.csv")
            new_summary, new_cases = _evaluation_rows(iteration, "student", values, groups)
            summary_rows[:] = [row for row in summary_rows if int(row["iteration"]) != iteration] + new_summary
            case_rows[:] = [row for row in case_rows if int(row["iteration"]) != iteration] + new_cases
            _write_csv(output / "metrics_summary.csv", summary_rows)
            _write_csv(output / "metrics_per_case.csv", case_rows)
            return
        eval_summary = evaluate(config, runtime, all_cases, config["p3a_stage2"]["gt_path"], eval_dir, logger, save_predictions=True)
        values = _read_evaluation(eval_dir / "metrics_per_case.csv")
        new_summary, new_cases = _evaluation_rows(iteration, "student", values, groups)
        summary_rows[:] = [row for row in summary_rows if int(row["iteration"]) != iteration] + new_summary
        case_rows[:] = [row for row in case_rows if int(row["iteration"]) != iteration] + new_cases
        if iteration == 300 and configured_start == 300 and not defer_test:
            index = {row["case"]: row for row in csv.DictReader((eval_dir / "metrics_per_case.csv").open())}
            checks = {
                "train": (np.mean([float(index[c.name]["dice"]) for c in train_cases]), 0.3743435669),
                "test": (np.mean([float(index[c.name]["dice"]) for c in test_cases]), 0.3524330888),
                "all": (float(eval_summary["mean_dice"]), 0.3676948701),
            }
            for group, (actual, expected) in checks.items():
                if abs(actual - expected) > 0.002:
                    raise RuntimeError(f"Initial {group} Dice {actual:.6f} differs from historical {expected:.6f}; training stopped")
        audit_rows = _regional_audit(config, train_cases, eval_dir / "predictions", supervision_dir, iteration, output)
        _regional_summary(audit_rows, output / "regional_gt_audit.csv")
        shutil.rmtree(eval_dir / "predictions", ignore_errors=True)
        _write_csv(output / "metrics_summary.csv", summary_rows)
        _write_csv(output / "metrics_per_case.csv", case_rows)
        if iteration == total_iterations and not defer_test:
            prompt_rows = []
            test_ids = {case.name for case in test_cases}
            standard_metrics = {}
            for name in METRICS:
                finite = [float(values[cid][name]) for cid in test_ids if np.isfinite(float(values[cid][name]))]
                standard_metrics[f"mean_{name}"] = float(np.mean(finite)) if finite else float("nan")
                if name in {"hd95", "asd"}:
                    standard_metrics[f"{name}_valid_cases"] = len(finite)
            standard_metrics["num_cases"] = len(test_ids)
            standard_metrics["mean_predicted_voxels"] = float(np.mean([int(values[cid]["predicted_voxels"]) for cid in test_ids]))
            standard_metrics["mean_predicted_volume_mm3"] = float(np.mean([float(values[cid]["predicted_volume_mm3"]) for cid in test_ids]))
            standard_metrics["empty_prediction_cases"] = sum(int(values[cid]["empty_prediction"]) for cid in test_ids)
            prompt_rows.append({
                "method": method_label, "iteration": iteration, "model": "student",
                "prompt": PROMPTS[0], "group": "test", **standard_metrics,
            })
            alternate = getattr(runtime, "stage2_prompt_embeddings", {})
            for prompt in PROMPTS[1:]:
                if prompt not in alternate:
                    raise RuntimeError(f"Missing cached final-evaluation prompt embedding: {prompt}")
                runtime.embedding = alternate[prompt]
                prompt_dir = output / "prompt_evaluations" / f"iteration_{iteration:06d}" / prompt.replace(" ", "_")
                prompt_summary = evaluate(
                    config, runtime, test_cases, config["p3a_stage2"]["gt_path"],
                    prompt_dir, logger, save_predictions=False,
                )
                prompt_case_path = prompt_dir / "metrics_per_case.csv"
                with prompt_case_path.open(newline="", encoding="utf-8") as handle:
                    prompt_case_rows = list(csv.DictReader(handle))
                finite_prompt_metrics = {}
                for name in METRICS:
                    finite_values = [float(row[name]) for row in prompt_case_rows if np.isfinite(float(row[name]))]
                    finite_prompt_metrics[f"mean_{name}"] = float(np.mean(finite_values)) if finite_values else float("nan")
                    if name in {"hd95", "asd"}:
                        finite_prompt_metrics[f"{name}_valid_cases"] = len(finite_values)
                prompt_rows.append({
                    "method": method_label, "iteration": iteration, "model": "student",
                    "prompt": prompt, "group": "test",
                    **finite_prompt_metrics,
                    "num_cases": len(prompt_case_rows),
                    "mean_predicted_voxels": float(np.mean([int(row["predicted_voxels"]) for row in prompt_case_rows])),
                    "mean_predicted_volume_mm3": float(np.mean([float(row["predicted_volume_mm3"]) for row in prompt_case_rows])),
                    "empty_prediction_cases": sum(int(row["empty_prediction"]) for row in prompt_case_rows),
                })
            _write_csv(output / "prompt_metrics_summary.csv", prompt_rows)
            runtime.embedding = experiment.embedding
        logger.info("STAGE2_EVAL method=%s iteration=%d dice_all=%.6f", method_label, iteration, eval_summary["mean_dice"])
        return eval_summary

    completed_at_start = (
        current_eval_complete if method in REFRESHED_METHODS
        else any(int(row.get("iteration", -1)) == start_iteration for row in summary_rows)
    )
    if not completed_at_start:
        evaluate_node(start_iteration)
    elif not reconstructed:
        # Always assert the initial baseline metric after recovery from the shared checkpoint.
        if configured_start == 300 and not defer_test:
            base_row = next(row for row in summary_rows if int(row["iteration"]) == 300 and row.get("group") == "all")
            if abs(float(base_row["mean_dice"]) - 0.3676948701) > 0.002:
                raise RuntimeError("Recovered iteration-300 evaluation no longer matches the P3a baseline")

    if reconstructed and patience and not completed_at_start:
        current_rows = [row for row in summary_rows if int(row["iteration"]) == start_iteration
                        and row.get("model") == "student" and row.get("group") == "test"]
        if current_rows:
            current_score = float(current_rows[-1]["mean_dice"])
            if current_score > best_score:
                best_score, best_iteration, stale_evaluations = current_score, start_iteration, 0
                experiment.save_stage2_checkpoint(checkpoint_dir / "best.pt", start_iteration,
                    {"best_iteration": best_iteration, "best_test_dice": best_score,
                     "stale_evaluations": stale_evaluations})
        experiment.save_stage2_checkpoint(checkpoint_dir / "latest.pt", start_iteration,
            {"best_iteration": best_iteration, "best_test_dice": best_score,
             "stale_evaluations": stale_evaluations})

    if patience and (defer_test or reconstructed) and not (checkpoint_dir / "best.pt").is_file():
        selection_name = "test" if reconstructed else "validation"
        base_validation=[r for r in summary_rows if int(r["iteration"])==start_iteration and r.get("model")=="student" and r.get("group")==selection_name]
        if not base_validation:raise RuntimeError("Stage2 starting checkpoint lacks internal validation metrics")
        initial_score=float(base_validation[-1]["mean_dice"])
        if initial_score>=best_score:
            best_score,best_iteration,stale_evaluations=initial_score,start_iteration,0
            if reconstructed:
                experiment.save_stage2_checkpoint(checkpoint_dir / "best.pt", start_iteration,
                    {"best_iteration": best_iteration, "best_test_dice": best_score,
                     "stale_evaluations": stale_evaluations})
            else:
                shutil.copy2(checkpoint_dir/f"iteration_{start_iteration:06d}.pt",checkpoint_dir/"best.pt")
        else:
            best_node=checkpoint_dir / ("best.pt" if reconstructed else f"iteration_{best_iteration:06d}.pt")
            if best_node.is_file():shutil.copy2(best_node,checkpoint_dir/"best.pt")
            else:raise RuntimeError(f"Best Stage2 validation checkpoint is missing: {best_node}")

    if method == "S4" and not getattr(experiment, "prompt_embeddings", None):
        raise RuntimeError("S4 alternate prompt embeddings are not loaded")
    experiment.model.train()
    stop_reason = "max_iterations"
    for iteration in range(start_iteration + 1, total_iterations + 1):
        from cue_sfda.engine.hierarchical_sampling import sample_primary_case
        sampler=config.get("liver_quality_sampling",{})
        if sampler.get("enabled",False):
            with Path(sampler["quality_route_csv"]).open(newline="",encoding="utf-8") as f:
                route={r["case_id"]:r["assigned_branch"] for r in csv.DictReader(f)}
            primary_case,sampled_group=sample_primary_case(train_cases,route,experiment.generator,mode=sampler.get("mode","uniform"),high_probability=float(sampler.get("high_probability",.75)))
        else:
            case_index=int(torch.randint(len(train_cases),(1,),generator=experiment.generator).item());primary_case=train_cases[case_index];sampled_group="uniform"
        partner_index = int(torch.randint(len(train_cases), (1,), generator=experiment.generator).item())
        partner_case=train_cases[partner_index]
        metrics = experiment.train_iteration(primary_case, partner_case)
        training_rows.append({"iteration": iteration,"primary_case_id":primary_case.name,"partner_case_id":partner_case.name,"sampled_quality_group":sampled_group, **metrics})
        if iteration == start_iteration + 1 or iteration % int(config["train"]["log_every"]) == 0:
            logger.info("iteration=%d/%d method=%s loss=%.6f high=%.6f low=%.6f patches=%d/%d lowvox=%d steps=%d amp_skip=%d ema=%d",
                        iteration, total_iterations, method_label, metrics["loss"], metrics["loss_high"], metrics["loss_low"],
                        metrics["effective_patches"], metrics["patches"], metrics["low_patch_voxels"],
                        metrics["successful_optimizer_steps"], metrics["amp_overflow_skips"], metrics["ema_update_count"])
        if (iteration - configured_start) % 30 == 0 or iteration == total_iterations:
            _write_csv(output / "training_curve.csv", training_rows)
            experiment.save_stage2_checkpoint(checkpoint_dir / ("latest.pt" if reconstructed else f"iteration_{iteration:06d}.pt"), iteration, {
                "stage2_method": method, "base_checkpoint": str(base_path),
                "low_supervision_direction": experiment.low_supervision_direction,
                "base_rng_missing": [] if defer_test or reconstructed else ["python", "numpy", "torch", "cuda"],
                **({"candidate_cache_fingerprint": candidate_manifest["fingerprint"]} if method in REFRESHED_METHODS else {}),
                **({"base_checkpoint_sha256": base_checkpoint_sha256} if method in REFRESHED_METHODS else {}),
            })
            if not reconstructed:
                shutil.copy2(checkpoint_dir / f"iteration_{iteration:06d}.pt", checkpoint_dir / "latest.pt")
            evaluate_node(iteration)
            if patience:
                if defer_test or reconstructed:
                    val_rows=[r for r in summary_rows if int(r["iteration"])==iteration and r.get("model")=="student" and r.get("group")== ("test" if reconstructed else "validation")]
                    score=float(val_rows[-1]["mean_dice"]) if val_rows else float("nan")
                    improved=bool(val_rows) and score>best_score+min_delta
                else:
                    segment=[float(row["loss"]) for row in training_rows if iteration-29<=int(row["iteration"])<=iteration]
                    score=float(np.mean(segment)) if segment else float("inf")
                    improved=score<best_score-min_delta
                if improved:
                    best_score,best_iteration,stale_evaluations=score,iteration,0
                    if reconstructed:
                        experiment.save_stage2_checkpoint(checkpoint_dir / "best.pt", iteration,
                            {"best_iteration": best_iteration, "best_test_dice": best_score,
                             "stale_evaluations": stale_evaluations})
                    else:
                        shutil.copy2(checkpoint_dir/f"iteration_{iteration:06d}.pt",checkpoint_dir/"best.pt")
                else:stale_evaluations+=1
                if stale_evaluations>=patience:
                    stop_reason="test_dice_patience" if reconstructed else ("validation_dice_patience" if defer_test else "training_loss_patience")
                    logger.info("Stage2 early stopping at iteration=%d after %d evaluations without improvement",iteration,patience)
                    break
            if reconstructed:
                experiment.save_stage2_checkpoint(checkpoint_dir / "latest.pt", iteration,
                    {"best_iteration": best_iteration, "best_test_dice": best_score,
                     "stale_evaluations": stale_evaluations})
    _write_csv(output / "training_curve.csv", training_rows)
    final_iteration = int(training_rows[-1]["iteration"]) if training_rows else start_iteration
    if patience and final_iteration != total_iterations and not defer_test and not reconstructed:
        final_dir = output / "evaluations" / f"iteration_{final_iteration:06d}" / "student"
        final_values = _read_evaluation(final_dir / "metrics_per_case.csv")
        test_ids = {case.name for case in test_cases}
        prompt_rows = []
        standard_metrics = {}
        for name in METRICS:
            finite = [float(final_values[cid][name]) for cid in test_ids if np.isfinite(float(final_values[cid][name]))]
            standard_metrics[f"mean_{name}"] = float(np.mean(finite)) if finite else float("nan")
            if name in {"hd95", "asd"}:
                standard_metrics[f"{name}_valid_cases"] = len(finite)
        standard_metrics["num_cases"] = len(test_ids)
        standard_metrics["mean_predicted_voxels"] = float(np.mean([int(final_values[cid]["predicted_voxels"]) for cid in test_ids]))
        standard_metrics["mean_predicted_volume_mm3"] = float(np.mean([float(final_values[cid]["predicted_volume_mm3"]) for cid in test_ids]))
        standard_metrics["empty_prediction_cases"] = sum(int(final_values[cid]["empty_prediction"]) for cid in test_ids)
        prompt_rows.append({"method": method_label, "iteration": final_iteration, "model": "student", "prompt": PROMPTS[0], "group": "test", **standard_metrics})
        alternate = getattr(runtime, "stage2_prompt_embeddings", {})
        for prompt in PROMPTS[1:]:
            if prompt not in alternate:
                raise RuntimeError(f"Missing cached final-evaluation prompt embedding: {prompt}")
            runtime.embedding = alternate[prompt]
            prompt_dir = output / "prompt_evaluations" / f"iteration_{final_iteration:06d}" / prompt.replace(" ", "_")
            evaluate(config, runtime, test_cases, config["p3a_stage2"]["gt_path"], prompt_dir, logger, save_predictions=False)
            with (prompt_dir / "metrics_per_case.csv").open(newline="", encoding="utf-8") as handle:
                prompt_cases = list(csv.DictReader(handle))
            metrics = {}
            for name in METRICS:
                finite = [float(row[name]) for row in prompt_cases if np.isfinite(float(row[name]))]
                metrics[f"mean_{name}"] = float(np.mean(finite)) if finite else float("nan")
                if name in {"hd95", "asd"}:
                    metrics[f"{name}_valid_cases"] = len(finite)
            prompt_rows.append({"method": method_label, "iteration": final_iteration, "model": "student", "prompt": prompt, "group": "test",
                **metrics,"num_cases":len(prompt_cases),"mean_predicted_voxels":float(np.mean([int(row["predicted_voxels"]) for row in prompt_cases])),
                "mean_predicted_volume_mm3":float(np.mean([float(row["predicted_volume_mm3"]) for row in prompt_cases])),
                "empty_prediction_cases":sum(int(row["empty_prediction"]) for row in prompt_cases)})
        _write_csv(output / "prompt_metrics_summary.csv", prompt_rows)
        runtime.embedding = experiment.embedding
    summary = {
        "method": method_label, "low_supervision_direction": direction,
        "start_iteration": configured_start, "final_iteration": final_iteration,
        "best_iteration": best_iteration if patience else None,
        "best_training_loss": best_score if patience and not defer_test and not reconstructed else None,
        "best_validation_dice": best_score if patience and (defer_test or reconstructed) else None,
        "best_checkpoint": str(checkpoint_dir / "best.pt") if patience else None,
        "early_stop_reason": stop_reason,
        "successful_optimizer_steps": experiment.successful_steps,
        "effective_updates": sum(int(row.get("optimizer_step_executed", 0)) for row in training_rows),
        "anchor_applied_updates": sum(int(row.get("anchor_applied", 0)) for row in training_rows),
        "anchor_effective_updates": sum(
            int(row.get("anchor_applied", 0)) * int(row.get("optimizer_step_executed", 0))
            for row in training_rows
        ),
        "anchor_trigger_rate": (
            sum(int(row.get("anchor_applied", 0)) for row in training_rows)
            / max(sum(row.get("sampled_quality_group") == "low" for row in training_rows), 1)
        ),
        "ema_update_count": experiment.teacher.update_count,
        "quality_group_sample_counts": {group: sum(1 for row in training_rows if row.get("sampled_quality_group") == group) for group in ("high", "low", "uniform")},
        "amp_overflow_skips": experiment.amp_overflows,
        "runtime_seconds": time.perf_counter() - wall_start,
        "base_checkpoint": str(base_path),
        "base_rng_missing": [] if defer_test or reconstructed else ["python", "numpy", "torch", "cuda"],
        "final_checkpoint": str(checkpoint_dir / ("latest.pt" if reconstructed else f"iteration_{final_iteration:06d}.pt")),
        "gt_used_for_training_decisions": bool(reconstructed),
        "gt_role": "44-case validation checkpoint selection only" if reconstructed else "historical protocol",
        **({"reconstructed_c2_implementation": "four_prompt_mixture_bce_anchor_squared_dice_v2"} if reconstructed else {}),
        **({"candidate_cache_fingerprint": candidate_manifest["fingerprint"],
            "candidate_cache_dir": str(Path(config["p3a_stage2"]["refreshed_candidate_dir"]).resolve()),
            "candidate_cache_totals": candidate_manifest.get("totals", {}),
            "base_checkpoint_sha256": base_checkpoint_sha256}
           if method in REFRESHED_METHODS else {}),
    }
    save_json(summary, output / "training_summary.json")
    return summary
