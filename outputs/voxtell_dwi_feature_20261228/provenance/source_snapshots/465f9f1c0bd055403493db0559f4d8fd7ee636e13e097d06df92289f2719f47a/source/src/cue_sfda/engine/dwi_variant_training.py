"""Second round DWI paired variants built on the immutable J/R/P cache.

This module deliberately lives beside, rather than inside, paired_training.py:
the latter's source hash is part of the existing read-only pair-cache contract.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
from typing import Callable

import numpy as np
import torch

from cue_sfda.engine.paired_training import pair_loss
from cue_sfda.engine.empty_insert_training import EMPTY_INSERT_GROUPS
from cue_sfda.engine.dwi_feature_training import DWI_FEATURE_GROUPS


DWI_VARIANT_GROUPS = {"DWI_Anchor", "DWI_Near"}
DWI_DUAL_LORA_GROUPS = {"DWI_P_Split", "DWI_P_Isolate"} | EMPTY_INSERT_GROUPS | DWI_FEATURE_GROUPS
DWI_ALL_GROUPS = {"DWI_J", "DWI_R", "DWI_P"} | DWI_VARIANT_GROUPS | DWI_DUAL_LORA_GROUPS
DWI_HISTORICAL_GROUPS = ("DWI_J", "DWI_R", "DWI_P")
NEAR_BISECTION_STEPS = 5
NEAR_CACHE_SCHEMA = "cue-sfda-dwi-near-weak-cache-v1"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def absolute_without_symlinks(path: str | Path) -> Path:
    """Return an absolute lexical path after rejecting every symlink component."""
    candidate = Path(path).expanduser()
    if not candidate.is_absolute():
        candidate = Path.cwd() / candidate
    candidate = Path(os.path.abspath(candidate))
    current = Path(candidate.anchor)
    for part in candidate.parts[1:]:
        current = current / part
        if current.is_symlink():
            raise ValueError(f"Refusing symlink path component: {current}")
    return candidate


def anchor_control_loss(control_logits: torch.Tensor, raw_s0: torch.Tensor | np.ndarray | list[float],
                        *, weight: float = 2.0) -> tuple[torch.Tensor, dict]:
    """Return mean(2*abs(g0)) for matching prompt/core control logits."""
    if control_logits.ndim != 2 or control_logits.shape[1] == 0:
        raise ValueError("Anchor control logits must be [valid_prompts, core_voxels]")
    reference = torch.as_tensor(raw_s0, dtype=torch.float32, device=control_logits.device).detach()
    if reference.shape != (control_logits.shape[0],) or not torch.isfinite(reference).all():
        raise ValueError("Anchor raw s(0) must be finite and match valid prompts")
    if not torch.isfinite(control_logits).all() or not math.isfinite(float(weight)) or weight < 0:
        raise FloatingPointError("Anchor control input or weight is non-finite/invalid")
    g0 = control_logits.float().mean(dim=1) - reference
    terms = float(weight) * g0.abs()
    result = terms.mean()
    return result, {"control_anchor_mean": float(terms.detach().mean()),
                    "g_control_mean": float(g0.detach().mean()),
                    "g_control_abs_mean": float(g0.detach().abs().mean())}


def dwi_variant_pair_component(group: str, weak_logits: torch.Tensor,
                               control_logits: torch.Tensor, raw_s1, raw_s0, raw_sa,
                               *, anchor_weight: float = 2.0) -> tuple[torch.Tensor, dict]:
    """Variant-specific auxiliary term; Near delegates exactly to P's loss."""
    if group == "DWI_Anchor":
        loss, detail = anchor_control_loss(control_logits, raw_s0, weight=anchor_weight)
        return loss, {"hinge_mean": 0.0, **detail}
    if group == "DWI_Near":
        return pair_loss(weak_logits, control_logits, raw_s1, raw_s0, raw_sa)
    raise ValueError(f"Unknown DWI second-round group: {group}")


def verify_historical_step0_parity(group: str, initial_trainable_sha256: str,
                                   prediction_hashes: dict[str, str],
                                   historical: dict[str, tuple[str, dict[str, str]]]) -> dict:
    """Require a new variant to match all historical J/R/P step-zero identities."""
    if group not in DWI_VARIANT_GROUPS:
        raise ValueError(f"Historical step-zero parity is only for second-round DWI groups: {group}")
    if not isinstance(initial_trainable_sha256, str) or len(initial_trainable_sha256) != 64:
        raise ValueError("Current DWI step-zero trainable parameter hash is missing or malformed")
    if (not isinstance(prediction_hashes, dict) or len(prediction_hashes) != 44 or
            any(not isinstance(key, str) or not isinstance(value, str) or len(value) != 64
                for key, value in prediction_hashes.items())):
        raise ValueError("Current DWI step-zero predictions must seal 44 unique case hashes")
    if set(historical) != set(DWI_HISTORICAL_GROUPS):
        raise ValueError("Historical parity requires exactly DWI_J, DWI_R and DWI_P")
    historical_initial = {}
    historical_prediction_hashes = {}
    for historical_group in DWI_HISTORICAL_GROUPS:
        identity_hash, prediction_map = historical[historical_group]
        if identity_hash != initial_trainable_sha256:
            raise ValueError(f"{group} initial parameters differ from historical {historical_group}")
        if (not isinstance(prediction_map, dict) or len(prediction_map) != 44 or
                any(not isinstance(key, str) or not isinstance(value, str) or len(value) != 64
                    for key, value in prediction_map.items())):
            raise ValueError(f"Historical {historical_group} step-zero predictions are incomplete")
        if prediction_map != prediction_hashes:
            raise ValueError(f"{group} Validation44 step-zero predictions differ from historical {historical_group}")
        historical_initial[historical_group] = identity_hash
        historical_prediction_hashes[historical_group] = hashlib.sha256(json.dumps(
            prediction_map, sort_keys=True, separators=(",", ":")
        ).encode("utf-8")).hexdigest()
    return {
        "schema": "cue-sfda-dwi-round2-step0-history-parity-v1",
        "status": "passed", "group": group,
        "initial_trainable_sha256": initial_trainable_sha256,
        "historical_initial_trainable_sha256": historical_initial,
        "validation_case_count": 44,
        "validation_prediction_manifest_sha256": hashlib.sha256(json.dumps(
            prediction_hashes, sort_keys=True, separators=(",", ":")
        ).encode("utf-8")).hexdigest(),
        "historical_prediction_manifest_sha256": historical_prediction_hashes,
        "checked_before_first_parameter_update": True,
    }


def choose_near_alpha(alpha_old: float, s0: float, s1: float, s_old: float,
                      score_at: Callable[[float], float], *, steps: int = NEAR_BISECTION_STEPS) -> dict:
    """Run the specified five midpoint probes and choose the closest valid score."""
    values = (float(alpha_old), float(s0), float(s1), float(s_old))
    if not all(math.isfinite(value) for value in values):
        raise FloatingPointError("Near weak-strength inputs must be finite")
    alpha_old, s0, s1, s_old = values
    if not 0.0 < alpha_old < 1.0 or not (s0 < s_old <= 0.0 < s1):
        raise ValueError("Near search requires 0<a_old<1 and s(0)<s(a_old)<=0<s(1)")
    if int(steps) != NEAR_BISECTION_STEPS:
        raise ValueError("The DWI_Near protocol fixes exactly five bisection probes")
    left, right = alpha_old, 1.0
    candidates = [{"alpha": alpha_old, "score": s_old, "kind": "original"}]
    for probe in range(1, NEAR_BISECTION_STEPS + 1):
        middle = (left + right) / 2.0
        score = float(score_at(middle))
        if not math.isfinite(score):
            raise FloatingPointError(f"Non-finite frozen-raw score at a={middle:.9g}")
        candidates.append({"alpha": middle, "score": score, "kind": f"midpoint_{probe}"})
        if score > 0.0:
            right = middle
        else:
            left = middle
    valid = [row for row in candidates if s0 < float(row["score"]) <= 0.0]
    if not valid:
        raise ValueError("Near search lost the original valid weak point")
    # For an exact score tie the larger alpha is selected.
    chosen = max(valid, key=lambda row: (float(row["score"]), float(row["alpha"])))
    if float(chosen["score"]) <= s_old:
        chosen = candidates[0]
    return {"alpha": float(chosen["alpha"]), "score": float(chosen["score"]),
            "changed": not math.isclose(float(chosen["alpha"]), alpha_old, rel_tol=0.0, abs_tol=1e-15),
            "candidates": candidates}


def atomic_json(path: Path, payload: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{os.getpid()}.writing")
    try:
        with temporary.open("w", encoding="utf-8") as stream:
            json.dump(payload, stream, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        checked = json.loads(temporary.read_text(encoding="utf-8"))
        if checked != payload:
            raise IOError(f"Atomic JSON verification failed: {temporary}")
        os.replace(temporary, path)
    finally:
        if temporary.is_file() and not temporary.is_symlink():
            temporary.unlink()


class NearWeakCache:
    """Hash-bound read-only selections supplementing the original pair cache."""

    def __init__(self, cache_dir: str | Path, *, pair_manifest_sha256: str,
                 source_model_identity: str, split_sha256: str, prompts: list[str],
                 allow_no_change: bool = False):
        self.cache_dir = absolute_without_symlinks(cache_dir)
        manifest_path = self.cache_dir / "manifest.json"
        if self.cache_dir.is_symlink() or manifest_path.is_symlink() or not manifest_path.is_file():
            raise FileNotFoundError(f"Near cache manifest missing or unsafe: {manifest_path}")
        self.manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        project_root = Path(__file__).resolve().parents[3]
        builder_hashes = {
            "scripts/voxtell_dual/dwi_near_assets.py": sha256(
                project_root / "scripts/voxtell_dual/dwi_near_assets.py"
            ),
            "src/cue_sfda/engine/dwi_variant_training.py": sha256(Path(__file__).resolve()),
        }
        status_ok = self.manifest.get("status") == "ready" or (
            allow_no_change and self.manifest.get("status") == "no_change"
        )
        if (self.manifest.get("schema") != NEAR_CACHE_SCHEMA or not status_ok or
                self.manifest.get("gt_used") is not False or
                self.manifest.get("pair_manifest_sha256") != pair_manifest_sha256 or
                self.manifest.get("source_model_identity") != source_model_identity or
                self.manifest.get("split_sha256") != split_sha256 or
                self.manifest.get("prompts") != list(prompts) or
                self.manifest.get("builder_code_hashes") != builder_hashes):
            raise ValueError("Near cache does not match the original pair cache/model/split/prompts")
        self.asset_hash = sha256(manifest_path)
        self.case_records = self.manifest.get("cases")
        if not isinstance(self.case_records, dict):
            raise ValueError("Near cache has no case records")
        self._memory_case: str | None = None
        self._memory_samples: dict[int, dict] = {}
        for case_id, row in self.case_records.items():
            path = self.cache_dir / "cases" / f"{case_id.removesuffix('.nii.gz')}.json"
            if path.is_symlink() or not path.is_file() or sha256(path) != row.get("sha256"):
                raise ValueError(f"Near supplement hash mismatch: {path}")

    def samples(self, case_id: str) -> dict[int, dict]:
        if case_id != self._memory_case:
            row = self.case_records.get(case_id)
            if row is None:
                raise ValueError(f"Near cache has no registered case: {case_id}")
            path = self.cache_dir / "cases" / f"{case_id.removesuffix('.nii.gz')}.json"
            if path.is_symlink() or not path.is_file() or sha256(path) != row.get("sha256"):
                raise ValueError(f"Near supplement changed after preflight: {path}")
            payload = json.loads(path.read_text(encoding="utf-8"))
            if payload.get("case_id") != case_id or payload.get("gt_used") is not False:
                raise ValueError(f"Near supplement metadata mismatch: {path}")
            samples = payload.get("samples")
            if not isinstance(samples, list) or len(samples) != int(row.get("sample_count", -1)):
                raise ValueError(f"Near supplement sample count mismatch: {path}")
            self._memory_samples = {int(item["sample_id"]): item for item in samples}
            if len(self._memory_samples) != len(samples):
                raise ValueError(f"Near supplement sample IDs are duplicated: {path}")
            self._memory_case = case_id
        return self._memory_samples

    def selection(self, case_id: str, sample_id: int, prompt_indices: tuple[int, ...]) -> dict[int, dict]:
        samples = self.samples(case_id)
        if int(sample_id) not in samples:
            raise ValueError(f"Near supplement missing sample {case_id}/{sample_id}")
        row = samples[int(sample_id)]
        selected = row.get("prompt_selections", {})
        expected = {str(int(index)) for index in prompt_indices}
        if set(selected) != expected:
            raise ValueError(f"Near prompt map differs from the original cache for {case_id}/{sample_id}")
        result = {}
        for key, value in selected.items():
            alpha, score, margin = (float(value[name]) for name in ("alpha", "score", "margin"))
            if not all(math.isfinite(item) for item in (alpha, score, margin)) or not 0.0 < alpha < 1.0:
                raise FloatingPointError("Near cache contains non-finite or invalid selection")
            if not math.isclose(margin, 0.5 * (float(value["s1"]) - score), rel_tol=0.0, abs_tol=1e-7):
                raise ValueError("Near cache margin does not match its s(1) and selected s(a)")
            result[int(key)] = {"alpha": alpha, "score": score, "margin": margin,
                                "s0": float(value["s0"]), "s1": float(value["s1"])}
        return result
