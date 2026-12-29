#!/usr/bin/env python3
"""Resumable training entry point for VoxTell MLMP groups."""
from __future__ import annotations

import argparse
import atexit
import csv
import fcntl
import hashlib
import json
import logging
import os
import random
import signal
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "scripts/voxtell_dual"))

from scripts.voxtell_single_dice.dispatch import _install_data_compat
from scripts.voxtell_whole_liver.checkpoint_contract import (
    checkpoint_paths, cleanup_checkpoint_writes, record_checkpoint_write,
    scheduler_checkpoint_path,
)

_install_data_compat()

from cue_sfda.dataset_io import TargetVolumeStore, load_split
from cue_sfda.engine.local_dice_training import LocalDiceExperiment
from cue_sfda.engine.otsu_ema_self_training import otsu_threshold
from cue_sfda.benchmark.hcdc import pairwise_uncertainty
from cue_sfda.engine.paired_training import PAIR_GROUPS
from cue_sfda.engine.dwi_variant_training import (
    DWI_DUAL_LORA_GROUPS, DWI_VARIANT_GROUPS, NearWeakCache, absolute_without_symlinks,
    verify_historical_step0_parity,
)
from cue_sfda.engine.dwi_feature_training import (
    DWI_FEATURE_GROUPS, DWIFeatureCache, fixed_gradient_reference,
)
from cue_sfda.engine.empty_insert_training import EMPTY_INSERT_GROUPS, EmptyInsertCache
from cue_sfda.engine.single_dice_guard import ReferenceResponseGuard, build_reference_bank
from cue_sfda.engine.otsu_ema_self_training import _restore_checkpoint
from cue_sfda.engine.validation_stop import (
    PAIRED_COLLAPSE_STOP_REASON,
    STRICT_DECLINE_STOP_REASON,
    make_strict_early_stop,
    paired_collapse_record,
    strict_decline_below_threshold,
    validation_history_from_nodes,
)
from cue_sfda.evaluation import evaluate, predict_volume
from cue_sfda.modeling import build_runtime, load_prompt_embedding
from cue_sfda.modeling.lora import (
    configure_lora_route,
    dual_lora_route_for_case,
    inject_linear_lora,
    inject_recovery_lora,
    lora_disabled,
    lora_state_dict,
    load_lora_state_dict,
    trainable_parameter_state_dict,
)
from nnunetv2.imageio.nibabel_reader_writer import NibabelIOWithReorient
from nnunetv2.preprocessing.normalization.default_normalization_schemes import ZScoreNormalization
from assets import sha256
from assets import infer_case
from cue_sfda.method.augmentations import StrongViewGenerator
from ab_analysis import run_a_cross_analysis, run_b_protection


STOP_REQUESTED = False
STOP_SIGNAL = signal.SIGINT
LAB_LOCK_HANDLE = None
DWI_TRAIN_GROUPS = PAIR_GROUPS | DWI_VARIANT_GROUPS | DWI_DUAL_LORA_GROUPS


class StopRequested(Exception):
    """A signal arrived at a safe case/patch boundary."""


def on_signal(signum, _frame):
    global STOP_REQUESTED, STOP_SIGNAL
    STOP_REQUESTED = True
    STOP_SIGNAL = int(signum)


def json_safe(value):
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, (np.floating, float)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, Path):
        return str(value)
    if torch.is_tensor(value):
        return value.detach().cpu()
    return value


def atomic_json(path: Path, payload: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{os.getpid()}.writing")
    try:
        with temporary.open("w", encoding="utf-8") as handle:
            json.dump(json_safe(payload), handle, ensure_ascii=False, sort_keys=True,
                      indent=2, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.is_file() and not temporary.is_symlink():
            released = temporary.stat().st_size
            try:
                temporary.unlink()
                with (path.parent / "cleanup.jsonl").open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps({"file": temporary.name, "reason": "uncommitted atomic JSON",
                                             "released_bytes": released}, sort_keys=True) + "\n")
            except OSError:
                pass


def cleanup_uncommitted_writes(output: Path, reason: str) -> dict:
    """Remove only this LAB_DIR's abandoned atomic-write temporaries."""
    if output.is_symlink() or not output.is_dir():
        raise ValueError(f"Refusing cleanup outside a real LAB_DIR directory: {output}")
    removed = []
    released = 0
    for parent, dirs, files in os.walk(output, topdown=True, followlinks=False):
        parent_path = Path(parent)
        dirs[:] = [name for name in dirs if not (parent_path / name).is_symlink()]
        for name in files:
            path = parent_path / name
            if not name.endswith(".writing") or path.is_symlink() or not path.is_file():
                continue
            size = path.stat(follow_symlinks=False).st_size
            path.unlink()
            released += size
            removed.append({"path": str(path.relative_to(output)), "bytes": size})
    with (output / "cleanup.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps({"objects": removed, "reason": reason,
                                 "released_bytes": released,
                                 "retained_weights": ["checkpoints/best.ckpt", "checkpoints/latest.ckpt"]},
                                sort_keys=True) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    return {"objects": removed, "released_bytes": released}


def reconcile_training_log(output: Path, committed_case_attempts: int) -> dict:
    """Drop uncommitted tail rows and deduplicate attempts after checkpoint restore."""
    path = output / "training.jsonl"
    if not path.exists():
        if int(committed_case_attempts) > 0:
            raise FileNotFoundError(f"Committed DWI attempts have no training log: {path}")
        return {"rows_kept": 0, "rows_removed": 0, "duplicate_attempts_removed": 0}
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Unsafe training log path: {path}")
    rows = []
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Malformed training log at {path}:{line_number}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"Training log row must be an object at {path}:{line_number}")
            if "case_attempt" not in row:
                raise ValueError(f"Resumable DWI log row lacks case_attempt at {path}:{line_number}")
            attempt = int(row["case_attempt"])
            if attempt <= int(committed_case_attempts):
                rows.append((attempt, row))
    last_by_attempt = {}
    for attempt, row in rows:
        previous = last_by_attempt.get(attempt)
        if previous is not None:
            ignored = {"elapsed_seconds"}
            previous_semantic = {key: value for key, value in previous.items() if key not in ignored}
            current_semantic = {key: value for key, value in row.items() if key not in ignored}
            if previous_semantic != current_semantic:
                raise ValueError(f"Conflicting duplicate committed case_attempt={attempt} in {path}")
        last_by_attempt[attempt] = row
    # Preserve the last row for each attempt while keeping attempt order.
    kept = sorted(last_by_attempt.items(), key=lambda item: item[0])
    if [attempt for attempt, _ in kept] != list(range(1, len(kept) + 1)):
        raise ValueError("Committed DWI log attempts are not contiguous from one")
    old_bytes = path.stat(follow_symlinks=False).st_size
    old_lines = sum(1 for line in path.open("r", encoding="utf-8") if line.strip())
    removed = old_lines - len(kept)
    duplicate_count = len(rows) - len({attempt for attempt, _ in rows})
    if removed:
        temporary = path.with_name(path.name + f".{os.getpid()}.writing")
        if temporary.exists() or temporary.is_symlink():
            raise FileExistsError(f"Refusing to overwrite a training-log temporary: {temporary}")
        with temporary.open("x", encoding="utf-8") as stream:
            for _, row in kept:
                stream.write(json.dumps(json_safe(row), sort_keys=True, allow_nan=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        released = max(0, old_bytes - path.stat(follow_symlinks=False).st_size)
        with (output / "cleanup.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps({"objects": [{"path": "training.jsonl tail/duplicates",
                                                   "rows": removed}],
                                     "reason": "reconcile training log to restored latest.ckpt",
                                     "released_bytes": released,
                                     "retained_weights": ["checkpoints/best.ckpt",
                                                          "checkpoints/latest.ckpt"]}, sort_keys=True) + "\n")
            stream.flush(); os.fsync(stream.fileno())
    return {"rows_kept": len(kept), "rows_removed": removed,
            "duplicate_attempts_removed": duplicate_count}


def restore_pair_resume_metadata(experiment, checkpoint_payload: dict) -> dict:
    """Restore state that is outside the optimizer/model tensors for DWI resume."""
    extra = checkpoint_payload.get("extra", {})
    visit_counts = extra.get("paired_visit_counts", {})
    if not isinstance(visit_counts, dict) or any(int(value) < 0 for value in visit_counts.values()):
        raise ValueError("latest.ckpt has invalid paired-case rotation state")
    experiment.paired_visit_counts = {str(key): int(value) for key, value in visit_counts.items()}
    experiment.teacher_prompt_forwards = int(extra.get("teacher_prompt_forwards", 0))
    experiment.student_prompt_forwards = int(extra.get("student_prompt_forwards", 0))
    experiment.amp_overflow_count = int(extra.get("amp_overflow_count", 0))
    insert_visits = extra.get("empty_insert_visit_counts", {})
    if not isinstance(insert_visits, dict) or any(int(value) < 0 for value in insert_visits.values()):
        raise ValueError("latest.ckpt has invalid empty-insert pair rotation state")
    experiment.empty_insert_visit_counts = {str(key): int(value) for key, value in insert_visits.items()}
    feature_visits = extra.get("feature_visit_counts", {})
    if not isinstance(feature_visits, dict) or any(int(value) < 0 for value in feature_visits.values()):
        raise ValueError("latest.ckpt has invalid local-feature case rotation state")
    experiment.feature_visit_counts = {str(key): int(value) for key, value in feature_visits.items()}
    feature_gradient_sum = float(extra.get("feature_main_gradient_sum", 0.0))
    feature_gradient_count = int(extra.get("feature_main_gradient_count", 0))
    if (not np.isfinite(feature_gradient_sum) or feature_gradient_sum < 0 or
            feature_gradient_count < 0):
        raise ValueError("latest.ckpt has invalid local-feature gradient reference state")
    if experiment.night_variant in DWI_FEATURE_GROUPS:
        expected_sum = float(experiment.feature_main_gradient_sum)
        expected_count = int(experiment.feature_main_gradient_count)
        if (not np.isclose(feature_gradient_sum, expected_sum, rtol=1e-12, atol=1e-12) or
                feature_gradient_count != expected_count):
            raise ValueError("latest.ckpt uses a different fixed P-Split gradient reference")
    experiment.feature_main_gradient_sum = feature_gradient_sum
    experiment.feature_main_gradient_count = feature_gradient_count
    feature_observations = int(extra.get("feature_main_gradient_observations", 0))
    if feature_observations < 0:
        raise ValueError("latest.ckpt has invalid local-feature gradient observation count")
    experiment.feature_main_gradient_observations = feature_observations
    return {"paired_visit_counts": dict(experiment.paired_visit_counts),
            "teacher_prompt_forwards": experiment.teacher_prompt_forwards,
            "student_prompt_forwards": experiment.student_prompt_forwards,
            "amp_overflow_count": experiment.amp_overflow_count,
            "empty_insert_visit_counts": dict(experiment.empty_insert_visit_counts),
            "feature_visit_counts": dict(experiment.feature_visit_counts),
            "feature_main_gradient_sum": experiment.feature_main_gradient_sum,
            "feature_main_gradient_count": experiment.feature_main_gradient_count,
            "feature_main_gradient_observations": experiment.feature_main_gradient_observations}


def acquire_lab_lock(output: Path):
    """Prevent concurrent writers before inspecting or cleaning a LAB_DIR."""
    global LAB_LOCK_HANDLE
    lock_path = output / ".training.lock"
    handle = lock_path.open("a+")
    try:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        handle.close()
        raise RuntimeError(f"Another process is using this LAB_DIR: {output}") from exc
    LAB_LOCK_HANDLE = handle
    atexit.register(handle.close)


def validate_pair_lab_dir(selected: Path, run_root: Path, group: str) -> Path:
    """Require a DWI group's output to stay in its own run-root subtree."""
    run_root = Path(os.path.abspath(run_root.expanduser()))
    selected = Path(os.path.abspath(selected.expanduser()))
    expected = run_root / "experiments" / group
    if selected == expected or expected not in selected.parents:
        raise ValueError(f"{group} LAB_DIR must be a child of {expected}; got {selected}")
    current = Path(selected.anchor)
    for part in selected.parts[1:]:
        current = current / part
        if current.is_symlink():
            raise ValueError(f"Refusing a symlink in the {group} LAB_DIR path: {current}")
    return selected


def stable_hash(payload: dict) -> str:
    raw = json.dumps(json_safe(payload), sort_keys=True, ensure_ascii=False,
                     separators=(",", ":"), allow_nan=False, default=str).encode()
    return hashlib.sha256(raw).hexdigest()


def _archive_code_snapshot_locked(root: Path, code_files: tuple[Path, ...], code_hashes: dict[str, str],
                                  run_root: Path) -> Path:
    """Create or verify one shared, content-addressed source snapshot."""
    identity = stable_hash({"code_hashes": code_hashes})
    destination = run_root / "provenance" / "source_snapshots" / identity
    manifest_path = destination / "source_manifest.json"
    if destination.exists():
        if destination.is_symlink() or manifest_path.is_symlink() or not manifest_path.is_file():
            raise ValueError(f"Existing source snapshot is unsafe or incomplete: {destination}")
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        if existing.get("code_hashes") != code_hashes:
            raise ValueError(f"Existing source snapshot identity differs: {destination}")
        for record in existing.get("files", {}).values():
            copied = destination / record["snapshot_path"]
            if copied.is_symlink() or not copied.is_file() or sha256(copied) != record["sha256"]:
                raise ValueError(f"Archived source file failed hash validation: {copied}")
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f".{identity}.", dir=destination.parent))
    try:
        files = {}
        for source in code_files:
            if source.is_symlink() or not source.is_file():
                raise FileNotFoundError(f"Source snapshot input is missing or unsafe: {source}")
            recorded_key = str(source.relative_to(root) if source.is_relative_to(root) else source)
            relative = (Path("source") / source.relative_to(root) if source.is_relative_to(root)
                        else Path("external") / hashlib.sha256(str(source).encode()).hexdigest()[:16] / source.name)
            copied = temporary / relative
            copied.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, copied)
            digest = sha256(copied)
            if digest != code_hashes.get(recorded_key):
                raise IOError(f"Archived source hash changed while copying: {source}")
            files[recorded_key] = {"source_path": str(source), "snapshot_path": str(relative), "sha256": digest}
        snapshot_manifest = {
            "schema": "cue-sfda-source-snapshot-v1", "identity": identity,
            "code_hashes": code_hashes, "files": files,
            "source_reconstruction": {
                "status": "reconstructed_from_task_and_archived_run_records",
                "original_snapshot_available": False,
                "recorded_snapshot": "snapshot-f5f107b80ae9c2252a100f6d277ce8887ed5cbc249bbe86e977a6dd50b5f0cd9",
                "uses_current_code_as_original": False,
            },
        }
        atomic_json(temporary / "source_manifest.json", snapshot_manifest)
        os.replace(temporary, destination)
    except BaseException:
        if temporary.exists() and not temporary.is_symlink():
            shutil.rmtree(temporary)
        raise
    return destination


def archive_code_snapshot(root: Path, code_files: tuple[Path, ...], code_hashes: dict[str, str],
                          run_root: Path) -> Path:
    """Serialize shared snapshot creation when independent groups start together."""
    identity = stable_hash({"code_hashes": code_hashes})
    parent = run_root / "provenance" / "source_snapshots"
    parent.mkdir(parents=True, exist_ok=True)
    lock_path = parent / f".{identity}.lock"
    with lock_path.open("a+") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        return _archive_code_snapshot_locked(root, code_files, code_hashes, run_root)


def source_snapshot_files(config_path: Path, external_root: Path) -> tuple[Path, ...]:
    """List the complete runtime, task, config, and external model sources."""
    external_root = Path(external_root).expanduser().resolve()
    external_code_files = tuple(
        external_root / relative for relative in
        ("voxtell/model/voxtell_model.py", "voxtell/model/transformer.py")
    )
    return (tuple(sorted((ROOT / "scripts/voxtell_dual").glob("*.py"))) +
            tuple(sorted((ROOT / "scripts/voxtell_single_dice").glob("*.py"))) +
            (ROOT / "scripts/voxtell_whole_liver/checkpoint_contract.py",
             ROOT / "scripts/voxtell_whole_liver/result_contract.py",
             ROOT / "scripts/voxtell_whole_liver/transfer_entry.py") +
            (ROOT / "train.py", ROOT / "evaluate.py",
             ROOT / "src/cue_sfda/modeling/voxtell.py",
             ROOT / "src/cue_sfda/modeling/cross_modal_consensus.py",
             ROOT / "src/cue_sfda/modeling/boundary_relocation.py",
             ROOT / "src/cue_sfda/modeling/lora.py",
             ROOT / "src/cue_sfda/engine/local_dice_training.py",
             ROOT / "src/cue_sfda/engine/paired_training.py",
             ROOT / "src/cue_sfda/engine/dwi_variant_training.py",
             ROOT / "src/cue_sfda/engine/dwi_feature_training.py",
             ROOT / "src/cue_sfda/engine/empty_insert_training.py",
             ROOT / "src/cue_sfda/engine/validation_stop.py",
             ROOT / "src/cue_sfda/engine/single_dice.py",
             ROOT / "src/cue_sfda/engine/single_dice_guard.py",
             ROOT / "src/cue_sfda/engine/ema_self_training.py",
             ROOT / "src/cue_sfda/engine/local_dice_mechanisms.py",
             ROOT / "src/cue_sfda/engine/p3a_refreshed_supervision.py",
             ROOT / "src/cue_sfda/engine/p3a_stage2.py",
             ROOT / "src/cue_sfda/method/augmentations.py",
             ROOT / "src/cue_sfda/evaluation.py",
             Path(config_path).resolve(), ROOT / "task.md", ROOT / "AGENTS.md") +
            external_code_files)


def parameter_state_hash(parameters) -> str:
    digest = hashlib.sha256()
    for index, parameter in enumerate(parameters):
        tensor = parameter.detach().to(device="cpu").contiguous()
        digest.update(str(index).encode("ascii"))
        digest.update(str(tuple(tensor.shape)).encode("ascii"))
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def fixed_local_dice_diagnostics(cases) -> dict:
    """Freeze only four deterministic Validation44 IDs; never freeze masks."""
    case_ids = [case.name for case in sorted(cases, key=lambda item: item.name)[:4]]
    if len(case_ids) != 4 or len(set(case_ids)) != 4:
        raise ValueError("The fixed Local Dice diagnostic requires four unique Validation44 cases")
    return {"selection_rule": "lexicographically first four Validation44 case IDs; fixed before step 0",
            "case_ids": case_ids,
            "source": "case IDs only; Local Dice/Otsu/reliability recomputed from current student at every node"}


def current_student_local_dice_diagnostics(config: dict, runtime, validation_cases,
                                           step: int) -> dict:
    """Recompute student Local Dice uncertainty, Otsu and reliability per node."""
    case_ids = list(config.get("analysis", {}).get("fixed_local_dice_case_ids", []))
    if len(case_ids) != 4 or len(set(case_ids)) != 4:
        raise ValueError("DWI validation needs four fixed Local Dice case IDs")
    by_name = {case.name: case for case in validation_cases}
    if any(case_id not in by_name for case_id in case_ids):
        raise ValueError("Fixed Local Dice IDs are outside current Validation44")
    threshold = float(config["method"].get("probability_threshold", 0.5))
    view_generator = StrongViewGenerator(
        config["method"], int(config["experiment"]["seed"]) + 101,
    )
    trainable_sha = parameter_state_hash(runtime.trainable_parameters)
    raw_sha = str(config.get("local_dice", {}).get("raw_model_identity", ""))
    if not raw_sha:
        raise ValueError("Dynamic Local Dice needs the frozen raw model identity")
    model_identity = hashlib.sha256((raw_sha + trainable_sha).encode("ascii")).hexdigest()
    store = TargetVolumeStore(tuple(config["data"]["patch_size"]), cache_size=1)
    prompt_cache_value = (config.get("local_dice", {}).get("prompt_cache_dir") or
                          config.get("experiment", {}).get("output_dir") or
                          config["assets"]["raw_prompt_cache"])
    prompt_cache = Path(prompt_cache_value)
    embeddings = [runtime.embedding]
    task = str(config.get("task", config.get("experiment", {}).get("task", "hcc")))
    for prompt in config["prompts"][task][1:]:
        embeddings.append(load_prompt_embedding(config, prompt, prompt_cache, runtime.device))
    rows = []
    runtime.model.eval()
    dual_route = {}
    if config.get("group") in DWI_DUAL_LORA_GROUPS:
        route_path = Path(config["local_dice"]["cache_dir"]).resolve().parent / "case_route.csv"
        with route_path.open("r", newline="", encoding="utf-8") as stream:
            dual_route = {row["case_id"]: row["assigned_branch"] for row in csv.DictReader(stream)}
    for case_id in case_ids:
        case = by_name[case_id]
        if dual_route:
            branch = dual_route.get(case.name)
            if branch is None:
                raise ValueError(f"Fixed Local Dice case has no frozen quality route: {case.name}")
            enabled, trainable = dual_lora_route_for_case(str(config["group"]), branch)
            configure_lora_route(runtime.model, enabled=enabled, trainable=trainable)
        original_batch, image_views, prompt_views, geometry, window_count = infer_case(
            runtime, store, case, embeddings,
            config, task, "student", view_generator, accumulation_device="cpu",
        )
        original = original_batch[0].astype(np.float32, copy=False)
        image_views = np.asarray(image_views, dtype=np.float32)
        prompt_views = np.asarray(prompt_views, dtype=np.float32)
        if (image_views.shape != (10, *original.shape) or
                prompt_views.shape != (len(embeddings), *original.shape) or
                not all(np.isfinite(value).all() for value in (original, image_views, prompt_views))):
            raise ValueError(f"Current-student diagnostic predictions have invalid geometry: {case_id}")
        image_fg = pairwise_uncertainty(image_views, "classaware", original=original, kernel_size=1)
        image_bg = pairwise_uncertainty(image_views, "classaware", original=original, kernel_size=5)
        prompt_fg = pairwise_uncertainty(prompt_views, "classaware", original=original, kernel_size=1)
        prompt_bg = pairwise_uncertainty(prompt_views, "classaware", original=original, kernel_size=5)
        uncertainty = np.where(
            original >= float(threshold), 0.2 * image_fg + 0.8 * prompt_fg,
            0.2 * image_bg + 0.8 * prompt_bg,
        )
        foreground = original >= float(threshold)
        class_rows = {}
        for label, mask in (("foreground", foreground), ("background", ~foreground)):
            otsu, status = otsu_threshold(uncertainty[mask])
            class_rows[label] = {
                "otsu_threshold": otsu, "otsu_status": status,
                "voxels": int(mask.sum()),
                "reliable_fraction": (float(np.mean(uncertainty[mask] <= otsu)) if otsu is not None and mask.any() else None),
                "mean_uncertainty": float(np.mean(uncertainty[mask])) if mask.any() else None,
            }
        array_digest = hashlib.sha256()
        for field in (original, image_views, prompt_views):
            array_digest.update(np.ascontiguousarray(field).tobytes())
        rows.append({"case_id": case.name, "step": int(step),
                     "student_model_sha256": model_identity,
                     "student_trainable_sha256": trainable_sha,
                     "prediction_fields_sha256": array_digest.hexdigest(),
                     "sliding_window_count": int(window_count),
                     "reliability_weights": {"image": 0.2, "prompt": 0.8},
                     "foreground_kernel": 1, "background_kernel": 5,
                     "classes": class_rows})
    return {"case_ids": case_ids, "step": int(step),
            "selection_rule": "fixed IDs; per-node current-student predictions; no training-mask writes",
            "source": (f"current student with deterministic original+10 image views+{len(embeddings)} prompt views; "
                       "no ground truth read"),
            "cases": rows}


def stamp_group_identity(resolved: dict, group: str) -> dict:
    """Bind all config consumers to the same training and inference group."""
    if not isinstance(resolved.get("local_dice"), dict):
        raise ValueError("Group identity requires a Local Dice configuration")
    resolved["group"] = str(group)
    resolved["local_dice"]["night_variant"] = str(group)
    return resolved


def read_route(path: Path, train_cases) -> tuple[dict[str, str], dict[str, float]]:
    with path.open("r", newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    expected = {case.name for case in train_cases}
    all_by_case = {row["case_id"]: row for row in rows}
    by_case = {name: row for name, row in all_by_case.items() if row.get("split") == "train"}
    if set(by_case) != expected:
        raise ValueError(f"Route file coverage mismatch: expected {len(expected)}, got {len(by_case)}")
    route = {name: row["assigned_branch"] for name, row in all_by_case.items()}
    q = {name: float(row["quality_q"]) for name, row in all_by_case.items()}
    train_routes = [row["assigned_branch"] for row in by_case.values()]
    high_count = sum(value == "high" for value in train_routes)
    low_count = sum(value == "low" for value in train_routes)
    if high_count != 59 or low_count != 42:
        raise ValueError(
            f"Frozen Train101 route must be High59/Low42; got High{high_count}/Low{low_count}"
        )
    return route, q


def select_parameters(runtime, group: str):
    source = runtime.model.source_model
    if group in {"M", "J", "GU", "GQ", "GE", "GE_FN", "Liver_J", "Liver_GQ"} | DWI_TRAIN_GROUPS:
        for index in range(1, 5):
            count = inject_linear_lora(source.project_to_decoder_channels[index],
                                       int(runtime._rank), float(runtime._alpha))
            if count != 2:
                raise RuntimeError(f"Projection {index} expected two Linear adapters, found {count}")
    if group in DWI_DUAL_LORA_GROUPS:
        injected = inject_recovery_lora(source)
        if injected < 1:
            raise RuntimeError("Dual-LoRA groups require Recovery injection at every P adapter site")
    for parameter in runtime.model.parameters():
        parameter.requires_grad_(False)
    trainable = []
    names = []
    for name, parameter in runtime.model.named_parameters():
        selected = False
        is_lora_parameter = ".lora_" in name or ".recovery_lora_" in name
        if group in {"B0", "W_rebuilt", "G0", "G1", "G2", "G3", "A", "A0", "B", "C", "D", "E", "S_BCE"}:
            selected = is_lora_parameter and ".project_to_decoder_channels.1." not in name and ".project_to_decoder_channels.2." not in name and ".project_to_decoder_channels.3." not in name and ".project_to_decoder_channels.4." not in name
        elif group in {"A1", "A2", "A3", "BR0", "BR1", "BR2"}:
            selected = name.startswith("architecture.")
        elif group == "F":
            selected = ".project_to_decoder_channels.0." in name and is_lora_parameter
        elif group == "M":
            selected = any(f".project_to_decoder_channels.{index}." in name for index in range(1, 5)) and is_lora_parameter
        elif group in {"J", "GU", "GQ", "GE", "GE_FN", "Liver_J", "Liver_GQ"} | DWI_TRAIN_GROUPS:
            selected = (".project_to_decoder_channels.0." in name or
                        any(f".project_to_decoder_channels.{index}." in name for index in range(1, 5))) and is_lora_parameter
        if selected:
            parameter.requires_grad_(True)
            trainable.append(parameter)
            names.append(name)
    if not trainable:
        raise RuntimeError(f"No trainable parameters selected for {group}")
    runtime.trainable_parameters = trainable
    return names


def atomic_best(path: Path, state: dict, step: int, dice: float, config_hash: str, asset_hash: str,
                stage: str | None = None):
    if "student_lora_state" in state:
        lora_state = state["student_lora_state"]
        trainable_state = state.get("student_trainable_state", {})
    else:
        lora_state = state
        trainable_state = {}
    payload = {"format_version": 1, "kind": "best_inference_checkpoint",
               "iteration": int(step), "best_iteration": int(step),
               "best_validation_dice": float(dice), "config_hash": config_hash,
               "asset_hash": asset_hash, "student_lora_state": lora_state,
               "student_trainable_state": trainable_state,
               "extra": {"stage": stage or ("W_rebuilt" if path.parent.parent.name == "W_rebuilt" else path.parent.parent.name)}}
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{os.getpid()}.writing")
    record_checkpoint_write(path, temporary)
    try:
        with temporary.open("wb") as handle:
            torch.save(payload, handle)
            handle.flush()
            os.fsync(handle.fileno())
        checked = torch.load(temporary, map_location="cpu", weights_only=False)
        if (checked.get("config_hash") != config_hash or checked.get("asset_hash") != asset_hash
                or checked.get("iteration") != int(step)
                or not np.isclose(float(checked.get("best_validation_dice", -1)), float(dice), atol=0, rtol=0)):
            raise IOError("Best checkpoint verification failed")
        if set(checked["student_lora_state"]) != set(lora_state):
            raise IOError("Best checkpoint LoRA state is incomplete")
        if set(checked.get("student_trainable_state", {})) != set(trainable_state):
            raise IOError("Best checkpoint trainable architecture state is incomplete")
        os.replace(temporary, path)
    finally:
        if temporary.is_file() and not temporary.is_symlink():
            released = temporary.stat().st_size
            try:
                temporary.unlink()
                with (path.parent / "cleanup.jsonl").open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps({"file": temporary.name,
                                             "reason": "uncommitted best checkpoint",
                                             "released_bytes": released,
                                             "retained": [str(path), str(path.parent / "latest.ckpt")]},
                                            sort_keys=True) + "\n")
            except OSError:
                pass


def write_latest(experiment, path: Path, step: int, state: dict):
    extra = dict(state)
    extra.update({
        "teacher_prompt_forwards": int(experiment.teacher_prompt_forwards),
        "student_prompt_forwards": int(experiment.student_prompt_forwards),
        "amp_overflow_count": int(experiment.amp_overflow_count),
        "stage": str(experiment.night_variant),
        "paired_visit_counts": dict(getattr(experiment, "paired_visit_counts", {})),
        "empty_insert_visit_counts": dict(getattr(experiment, "empty_insert_visit_counts", {})),
        "feature_visit_counts": dict(getattr(experiment, "feature_visit_counts", {})),
        "feature_main_gradient_sum": float(getattr(experiment, "feature_main_gradient_sum", 0.0)),
        "feature_main_gradient_count": int(getattr(experiment, "feature_main_gradient_count", 0)),
        "feature_main_gradient_observations": int(
            getattr(experiment, "feature_main_gradient_observations", 0)),
    })
    if getattr(experiment, "validation_stop", None) is not None:
        state_dict = getattr(experiment.validation_stop, "state_dict", None)
        extra["early_stop_state"] = (
            state_dict() if callable(state_dict) else {
                "restoration": "replay_validation_history",
                "validation_history": list(state.get("validation_history", [])),
                "stale_validations": int(state.get("stale_validations", 0)),
            }
        )
    record_checkpoint_write(path, path.with_suffix(path.suffix + ".writing"))
    experiment.save_checkpoint(path, step, extra=extra)


def commit_scheduler_validation(experiment, stop, latest_path: Path, best_path: Path,
                                step: int, state: dict, stage: str) -> bool:
    """Commit resumable state before the scheduler atomically replaces best.

    If saving best fails, the previous best remains valid and retry reconstructs
    the intended best from latest plus the pending validation node. EarlyStop
    state is restored by replaying that same complete validation history.
    """
    # Check the callback destination before touching either valid checkpoint.
    scheduler_checkpoint_path(stop.path, best_path)

    def save_best(path):
        destination = scheduler_checkpoint_path(path, best_path)
        if int(state["best_iteration"]) != int(step):
            raise ValueError("Scheduler and trainer disagree on the improving validation step")
        model_state = {
            "student_lora_state": state["best_lora_state"],
            "student_trainable_state": state["best_trainable_state"],
        }
        atomic_best(destination, model_state, step, float(state["validation_dice"]),
                    state["config_hash"], state["asset_hash"], stage=stage)

    write_latest(experiment, latest_path, step, state)
    return bool(stop.update(float(state["validation_dice"]), save_best))


def restore_best_from_latest(latest_extra: dict, best_path: Path, config_hash: str, asset_hash: str):
    state = {
        "student_lora_state": latest_extra.get("best_lora_state"),
        "student_trainable_state": latest_extra.get("best_trainable_state", {}),
    }
    iteration = latest_extra.get("best_iteration")
    dice = latest_extra.get("best_validation_dice")
    if state["student_lora_state"] is None or iteration is None or dice is None:
        raise ValueError("Latest checkpoint lacks its committed best model reference")
    if latest_extra.get("config_hash") != config_hash or latest_extra.get("asset_hash") != asset_hash:
        raise ValueError("Latest checkpoint configuration or asset identity mismatch")
    existing = None
    if best_path.is_file():
        existing = torch.load(best_path, map_location="cpu", weights_only=False)
    def same_state(left, right):
        return (isinstance(left, dict) and isinstance(right, dict) and set(left) == set(right)
                and all(torch.equal(left[key].cpu(), right[key].cpu()) for key in left))

    state_matches = (existing is not None
                     and same_state(existing.get("student_lora_state"), state["student_lora_state"])
                     and same_state(existing.get("student_trainable_state", {}), state["student_trainable_state"]))
    if (existing is None or existing.get("config_hash") != config_hash or
            existing.get("asset_hash") != asset_hash or not state_matches or
            int(existing.get("iteration", -1)) != int(iteration) or
            not np.isclose(float(existing.get("best_validation_dice", -1)), float(dice), atol=0, rtol=0)):
        atomic_best(best_path, state, int(iteration), float(dice), config_hash, asset_hash,
                    stage=str(latest_extra.get("stage", "unknown")))


def inference_model_state(runtime) -> dict:
    return {
        "student_lora_state": lora_state_dict(runtime.model),
        "student_trainable_state": trainable_parameter_state_dict(
            runtime.model, runtime.trainable_parameters
        ),
    }


def orphan_pending_validation(output: Path, latest_validation_step: int, latest_dice: float | None):
    nodes = output / "validation" / "nodes"
    orphan = output / "validation" / "uncommitted"
    if not nodes.is_dir():
        return
    for record_path in sorted(nodes.glob("step_*.json")):
        record = json.loads(record_path.read_text(encoding="utf-8"))
        step = int(record["step"])
        committed = step < latest_validation_step or (
            step == latest_validation_step and latest_dice is not None and
            np.isclose(float(record["mean_dice"]), float(latest_dice), atol=1e-12, rtol=0)
        )
        if step == latest_validation_step and committed and record.get("status") != "committed":
            record["status"] = "committed"
            atomic_json(record_path, record)
        elif step > latest_validation_step or (step == latest_validation_step and not committed):
            orphan.mkdir(parents=True, exist_ok=True)
            record["status"] = "uncommitted_or_mismatched"
            atomic_json(orphan / record_path.name, record)
            record_path.unlink()


def validation_reference_cache_args(config: dict) -> list[str]:
    """Build optional W-cache arguments for the isolated validation scorer."""
    local = config.get("local_dice", {})
    if local.get("night_variant") not in {"G0", "G1", "G2", "G3", "A", "A0", "A1", "A2", "A3", "BR0", "BR1", "BR2", "B", "C", "D", "E", "S_BCE"} | DWI_TRAIN_GROUPS:
        return []
    supervision_dir = local.get("cache_dir")
    view_dir = local.get("view_cache_dir")
    if not supervision_dir or not view_dir:
        raise ValueError("single-dice validation needs both frozen W cache paths")
    result = ["--w-supervision-dir", str(supervision_dir),
              "--w-view-dir", str(view_dir),
              "--image-dir", str(config["data"]["image_dir"])]
    if local.get("night_variant") in DWI_TRAIN_GROUPS:
        result.append("--volume-matched-w-topk")
    return result


def run_g0_gradient_conflict_probe(experiment, runtime, train_cases, route, output: Path,
                                   seed: int, step: int, logger) -> dict:
    from voxtell_single_dice.gradient_conflict import run_gradient_conflict_probe

    result = run_gradient_conflict_probe(
        experiment, runtime, train_cases, route, output, seed, step
    )
    logger.info(
        "G0 gradient-conflict probe complete step=%d pairs=%d state_unchanged=%s",
        int(step), len(result.get("pair_observations", [])),
        all(result["state_invariance"].values()),
    )
    return result


def evaluate_node(config, runtime, validation_cases, output: Path, step: int, logger,
                  config_hash: str, asset_hash: str, forward_context_callback=None,
                  node_name: str | None = None):
    node = (output / "validation" / node_name if node_name else
            output / "validation" / "runs" / f"step_{step:04d}")
    if node.exists():
        import shutil
        quarantine = output / "validation" / "uncommitted" / "runs"
        quarantine.mkdir(parents=True, exist_ok=True)
        suffix = 0
        target = quarantine / f"step_{step:04d}_{int(time.time())}_{suffix}"
        while target.exists():
            suffix += 1
            target = quarantine / f"step_{step:04d}_{int(time.time())}_{suffix}"
        shutil.move(str(node), str(target))
    prediction_dir = node / "predictions"
    prediction_dir.mkdir(parents=True, exist_ok=True)
    reader = NibabelIOWithReorient()
    normalizer = ZScoreNormalization(intensityproperties={})
    sealed = []
    runtime.model.eval()
    for index, case in enumerate(validation_cases, start=1):
        if STOP_REQUESTED:
            raise StopRequested()
        image, properties = reader.read_images([str(case.image_path)])
        probability = predict_volume(
            runtime, image, normalizer, config, case=case,
            forward_context_callback=forward_context_callback,
            spacing_mm=tuple(float(value) for value in properties.get("spacing", ())),
        )
        prediction = probability >= float(config["evaluation"]["threshold"])
        prediction_path = prediction_dir / case.name
        reader.write_seg(prediction.astype(np.uint8), str(prediction_path), properties)
        sealed.append({
            "case_id": case.name,
            "prediction_path": str(prediction_path.relative_to(node)),
            "sha256": sha256(prediction_path),
        })
        write_progress(output, output.name, {"phase": "validation_inference", "step": step,
                                             "case_id": case.name, "case_index": index,
                                             "case_count": len(validation_cases)}, config_hash, asset_hash)
    atomic_json(node / "sealed_predictions.json", {
        "schema": "voxtell-single-dice-sealed-predictions-v1",
        "step": int(step), "case_count": len(sealed), "config_hash": config_hash,
        "asset_hash": asset_hash, "cases": sealed,
    })
    # Validation labels are read only by this separate scoring process. The
    # training process sees the returned per-node metrics and prediction hashes.
    scorer = ROOT / "scripts/voxtell_single_dice/score_node.py"
    scorer_command = [sys.executable, str(scorer), "--node-dir", str(node),
                      "--gt-dir", str(config["evaluation"]["gt_path"]),
                      "--label-value", str(config["evaluation"]["label_value"])]
    scorer_command.extend(validation_reference_cache_args(config))
    completed = subprocess.run(
        scorer_command,
        cwd=ROOT, text=True, capture_output=True, check=False,
    )
    if completed.returncode != 0:
        atomic_json(node / "scorer_failure.json", {
            "return_code": int(completed.returncode),
            "stdout": completed.stdout[-20000:],
            "stderr": completed.stderr[-20000:],
            "prediction_manifest_sha256": sha256(node / "sealed_predictions.json"),
        })
        raise RuntimeError(
            f"Independent Validation44 scorer exited {completed.returncode}: "
            f"{completed.stderr[-4000:]}"
        )
    result = json.loads(completed.stdout.strip().splitlines()[-1])
    summary_path = node / "metrics_summary.csv"
    per_case_path = node / "metrics_per_case.csv"
    if any(path.is_symlink() or not path.is_file() for path in (summary_path, per_case_path)):
        raise FileNotFoundError(f"Independent scorer did not commit both metric records for {node}")
    with summary_path.open("r", newline="", encoding="utf-8") as handle:
        summary = next(csv.DictReader(handle))
    # Keep the immutable seal and per-case hash/metric record, and remove only
    # the predictions created for this node after the independent score passed.
    seal_path = node / "sealed_predictions.json"
    if seal_path.is_symlink() or not seal_path.is_file():
        raise FileNotFoundError(f"Sealed prediction manifest missing after scoring: {seal_path}")
    seal = json.loads(seal_path.read_text(encoding="utf-8"))
    if (seal.get("case_count") != len(validation_cases) or
            seal.get("config_hash") != config_hash or seal.get("asset_hash") != asset_hash or
            len(seal.get("cases", [])) != len(validation_cases)):
        raise ValueError(f"Sealed prediction manifest does not match scored Validation44: {seal_path}")
    if config.get("analysis", {}).get("fixed_local_dice_case_ids"):
        local_dice = current_student_local_dice_diagnostics(
            config, runtime, validation_cases, int(step)
        )
        atomic_json(node / "fixed_local_dice.json", local_dice)
        result["fixed_local_dice"] = local_dice
    removed, released = [], 0
    for record in seal["cases"]:
        path = node / record["prediction_path"]
        resolved_prediction = path.resolve(strict=False)
        if (path.is_symlink() or not path.is_file() or
                resolved_prediction.parent != prediction_dir.resolve() or
                sha256(path) != record.get("sha256")):
            raise ValueError(f"Scored prediction does not match its sealed hash: {path}")
        size = path.stat(follow_symlinks=False).st_size
        path.unlink()
        removed.append({"path": str(path.relative_to(output)), "bytes": size})
        released += size
    prediction_dir.rmdir()
    with (output / "cleanup.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({"objects": removed, "reason": "sealed Validation44 node predictions scored by an independent process",
                                 "released_bytes": released,
                                 "retained_weights": ["checkpoints/best.ckpt", "checkpoints/latest.ckpt"]},
                                sort_keys=True) + "\n")
    return result, summary, node


def whole_liver_volume_stop_reason(result: dict, task: str, group: str) -> str | None:
    """Stop a Whole Liver run if complete-Validation44 foreground volume collapses or explodes."""
    if task != "liver" or group not in DWI_DUAL_LORA_GROUPS:
        return None
    if "mean_predicted_to_gt_volume_ratio" not in result:
        raise ValueError("Whole Liver validation summary lacks mean predicted/GT volume ratio")
    ratio = float(result["mean_predicted_to_gt_volume_ratio"])
    if not np.isfinite(ratio):
        raise FloatingPointError("Whole Liver Validation44 predicted/GT volume ratio is non-finite")
    if ratio < 0.20:
        return f"whole_liver_volume_collapse: mean_predicted_to_gt_volume_ratio={ratio:.6f} < 0.20"
    if ratio > 2.00:
        return f"whole_liver_volume_expansion: mean_predicted_to_gt_volume_ratio={ratio:.6f} > 2.00"
    return None


def train(args):
    global STOP_REQUESTED
    signal.signal(signal.SIGTERM, on_signal)
    signal.signal(signal.SIGINT, on_signal)
    base = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    group = args.group
    task = str(base.get("experiment", {}).get(
        "task", "liver" if group.startswith("Liver_") else "hcc"
    ))
    if task not in {"hcc", "liver"}:
        raise ValueError(f"Unsupported training task: {task}")
    needs_forward_context = (group in {"GU", "GQ", "GE", "GE_FN", "Liver_GQ", "A1", "A2", "A3", "BR0", "BR1", "BR2"}
                             or group in DWI_DUAL_LORA_GROUPS)
    strict_decline_stop = group in {"BR0", "BR1", "BR2"}
    paired_collapse_stop = group in DWI_TRAIN_GROUPS
    prompts = list(base["prompts"][task])
    lab_dir_groups = {"G0", "G1", "G2", "G3", "A", "A0", "A1", "A2", "A3", "BR0", "BR1", "BR2", "B", "C", "D", "E", "S_BCE"} | DWI_TRAIN_GROUPS
    if group in lab_dir_groups:
        selected_lab_dir = args.lab_dir or (Path(os.environ["LAB_DIR"]) if os.environ.get("LAB_DIR") else None)
        if selected_lab_dir is None:
            raise ValueError(f"{group} requires an explicit --lab-dir or LAB_DIR")
        if group in DWI_TRAIN_GROUPS:
            configured_run_root = Path(base["experiment"]["run_root"]).expanduser()
            if not configured_run_root.is_absolute():
                configured_run_root = ROOT / configured_run_root
            output = validate_pair_lab_dir(
                selected_lab_dir, configured_run_root, group
            )
        else:
            output = selected_lab_dir.resolve()
    else:
        output = (Path(base["experiment"]["run_root"]) / group).resolve()
    output.mkdir(parents=True, exist_ok=True)
    latest_path, best_path = checkpoint_paths(base, output)
    for subdir in ("checkpoints", "validation", "logs"):
        (output / subdir).mkdir(parents=True, exist_ok=True)
    if group in DWI_TRAIN_GROUPS:
        acquire_lab_lock(output)
        cleanup_result = cleanup_uncommitted_writes(
            output, "retry startup after previous process has released the LAB_DIR lock"
        )
        cleanup_checkpoint_writes(
            latest_path, best_path,
            reason="retry startup after acquiring the exclusive training LAB_DIR lock",
        )
    else:
        cleanup_result = {"objects": [], "released_bytes": 0}
    logger = logging.getLogger("voxtell_mlmp")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    stream = logging.StreamHandler(sys.stdout); stream.setFormatter(fmt); logger.addHandler(stream)
    file_handler = logging.FileHandler(output / "logs" / "train.log", encoding="utf-8")
    file_handler.setFormatter(fmt); logger.addHandler(file_handler)
    if cleanup_result["objects"]:
        logger.info("removed abandoned atomic-write temporaries=%s released_bytes=%d",
                    cleanup_result["objects"], cleanup_result["released_bytes"])

    train_cases, validation_cases = load_split(base["data"]["image_dir"], base["data"]["split_json"])
    if group in {"G0", "G1", "G2", "G3", "A", "A0", "A1", "A2", "A3", "BR0", "BR1", "BR2", "B", "C", "D", "E", "S_BCE"}:
        route_dir = Path(base["assets"]["w_supervision_dir"]).resolve()
    elif group in DWI_TRAIN_GROUPS and base.get("assets", {}).get("raw_supervision_dir"):
        route_dir = Path(base["assets"]["raw_supervision_dir"]).expanduser().resolve()
    else:
        source_kind = "raw" if group.startswith("Liver_") or group in DWI_TRAIN_GROUPS or group == "W_rebuilt" else "W"
        route_dir = Path(base["experiment"]["run_root"]) / "assets" / task / source_kind
    cache_dir = route_dir / "supervision"
    route, quality = read_route(route_dir / "case_route.csv", train_cases)
    cache_manifest = route_dir / "manifest.json"
    if not cache_manifest.is_file():
        raise FileNotFoundError(f"Supervision manifest missing: {cache_manifest}")
    manifest = json.loads(cache_manifest.read_text(encoding="utf-8"))
    if group in DWI_TRAIN_GROUPS:
        raw_checkpoint = Path(base["model"]["model_dir"]).expanduser().resolve() / "checkpoint_final.pth"
        if raw_checkpoint.is_symlink() or not raw_checkpoint.is_file():
            raise FileNotFoundError(f"Frozen raw VoxTell checkpoint missing or unsafe: {raw_checkpoint}")
        current_raw_identity = sha256(raw_checkpoint)
        if manifest.get("source_model_identity") != current_raw_identity:
            raise ValueError("Frozen DWI supervision/pair cache was built from another raw VoxTell checkpoint")
    if group in {"G0", "G1", "G2", "G3", "A", "A0", "A1", "A2", "A3", "BR0", "BR1", "BR2", "B", "C", "D", "E", "S_BCE"}:
        view_dir = Path(base["assets"]["w_view_dir"]).resolve()
    else:
        view_kind = "raw_views" if group.startswith("Liver_") or group in DWI_TRAIN_GROUPS else "W_views"
        view_dir = (Path(base["assets"]["raw_train_views"]).expanduser().resolve()
                    if group == "W_rebuilt" or group in DWI_TRAIN_GROUPS
                    else Path(base["experiment"]["run_root"]) / "assets" / task / view_kind)
    # Staged view directories contain complete Train101 + Validation44 entries.
    if task == "hcc" and group == "W_rebuilt":
        view_dir = Path(base["assets"]["raw_train_views"]).resolve()
    probability_subdir = view_dir / "probabilities"
    if probability_subdir.is_dir():
        view_dir = probability_subdir
    if not view_dir.is_dir():
        raise FileNotFoundError(f"Frozen view directory missing: {view_dir}")

    resolved = stamp_group_identity(json.loads(json.dumps(base)), group)
    resolved["environment"] = {"python": sys.version, "executable": sys.executable,
                               "torch": str(torch.__version__)}
    resolved["experiment"]["output_dir"] = str(output)
    resolved["experiment"]["gpu_id"] = 0
    resolved["model"]["prompt"] = prompts[0]
    resolved["model"]["lora_rank"] = int(base["model"]["rank"])
    resolved["model"]["lora_alpha"] = float(base["model"]["alpha"])
    resolved["model"]["lora_dropout"] = float(base["model"]["dropout"])
    resolved["model"]["lora_linear_targets"] = ["text_projection", "final_mask_projection"]
    if group in {"A1", "A2", "A3", "BR0", "BR1", "BR2"}:
        resolved["model"]["architecture_variant"] = group
        resolved["model"]["architecture_rank"] = int(base["model"]["rank"])
    else:
        resolved["model"].pop("architecture_variant", None)
        resolved["model"].pop("architecture_rank", None)
    resolved["local_dice"]["cache_dir"] = str(cache_dir)
    resolved["local_dice"]["view_cache_dir"] = str(view_dir)
    resolved["local_dice"]["prompt_cache_dir"] = str(output / "prompt_cache")
    if group in {"GE", "GE_FN"}:
        resolved["local_dice"]["evidence_cache_dir"] = str(
            Path(base["experiment"]["run_root"]) / "assets/hcc/evidence/supervision")
    resolved["local_dice"]["quality_q_by_case"] = quality
    if group in DWI_DUAL_LORA_GROUPS:
        resolved["dual_lora"] = {
            "policy": group,
            "base_rank": int(base["model"]["rank"]),
            "base_alpha": float(base["model"]["alpha"]),
            "recovery_rank": int(base["model"]["rank"]),
            "recovery_alpha": float(base["model"]["alpha"]),
            "recovery_init": "Kaiming A, zero B; same rule as P Base LoRA",
            "quality_route_source": str(route_dir / "case_route.csv"),
            "quality_route_sha256": sha256(route_dir / "case_route.csv"),
        }
    fixed_local_dice = fixed_local_dice_diagnostics(validation_cases) if paired_collapse_stop else None
    if paired_collapse_stop:
        resolved.setdefault("analysis", {})["fixed_local_dice_case_ids"] = fixed_local_dice["case_ids"]
        resolved["analysis"]["fixed_local_dice_selection_rule"] = fixed_local_dice["selection_rule"]
        atomic_json(output / "fixed_local_dice.json", fixed_local_dice)
    resolved["evaluation"]["gt_path"] = base["data"]["liver_gt_dir"] if task == "liver" else base["data"]["tumor_gt_dir"]
    resolved["evaluation"]["label_value"] = int(base["data"]["label_value"])
    resolved["ema_self_training"]["ema_decay"] = float(base["experiment"]["ema_decay"])
    resolved["ema_self_training"]["ema_update_every_successful_steps"] = int(base["experiment"]["ema_update_every_successful_steps"])
    resolved["train"]["tile_step_size"] = float(base["train"]["tile_step_size"])
    if strict_decline_stop:
        if len(validation_cases) != 44:
            raise ValueError(f"BR0/BR1/BR2 require complete Validation44, got {len(validation_cases)} cases")
        schedule = {
            "max_steps": int(base["experiment"]["max_steps"]),
            "validation_steps": [int(x) for x in base["experiment"]["validation_steps"]],
            "stop_rule": "three_strict_validation_declines_below_0.3",
        }
    elif paired_collapse_stop and task == "liver":
        schedule = {
            "max_steps": int(base["experiment"]["max_steps"]),
            "validation_steps": [int(x) for x in base["experiment"]["validation_steps"]],
            "stop_rule": "scheduler_EarlyStop_plus_paired_collapse_and_volume_guard",
        }
    elif paired_collapse_stop:
        schedule = {"max_steps": 600,
                    "validation_steps": [0, 5, 10, 20, 30, *range(60, 601, 30)],
                    "stop_rule": PAIRED_COLLAPSE_STOP_REASON}
    elif group == "W_rebuilt":
        reference = base["reference_stage"]
        reference_steps = list(range(0, int(reference["max_steps"]) + 1,
                                     int(reference["validation_interval"])))
        if not reference_steps or reference_steps[-1] != int(reference["max_steps"]):
            reference_steps.append(int(reference["max_steps"]))
        schedule = {"max_steps": int(reference["max_steps"]),
                    "validation_steps": reference_steps,
                    "patience": int(reference["patience"]),
                    "minimum_early_stop_step": int(reference["minimum_early_stop_step"])}
    else:
        schedule = {"max_steps": int(base["experiment"]["max_steps"]),
                    "validation_steps": [int(x) for x in base["experiment"]["validation_steps"]],
                    "patience": int(base["experiment"]["early_stopping_patience"]),
                    "minimum_early_stop_step": int(base["experiment"]["minimum_early_stop_step"])}
    resolved["training_schedule"] = schedule
    if paired_collapse_stop:
        pair_cfg = base.get("paired_training", {})
        pair_cache = Path(pair_cfg["cache_dir"]).resolve()
        pair_manifest_path = pair_cache / "manifest.json"
        if pair_manifest_path.is_symlink() or not pair_manifest_path.is_file():
            raise FileNotFoundError(f"Shared raw paired cache missing or unsafe: {pair_manifest_path}")
        pair_manifest = json.loads(pair_manifest_path.read_text(encoding="utf-8"))
        expected_high_cases = {case.name for case in train_cases if route[case.name] == "high"}
        expected_pair_builder = {
            "scripts/voxtell_dual/assets.py": sha256(ROOT / "scripts/voxtell_dual/assets.py"),
            "src/cue_sfda/engine/paired_training.py": sha256(
                ROOT / "src/cue_sfda/engine/paired_training.py"
            ),
        }
        if (pair_manifest.get("status") != "ready" or pair_manifest.get("gt_used") is not False or
                pair_manifest.get("source_model_identity") != manifest.get("source_model_identity") or
                pair_manifest.get("builder_code_hashes") != expected_pair_builder or
                pair_manifest.get("split_sha256") != sha256(Path(base["data"]["split_json"])) or
                set(pair_manifest.get("high_train_cases", [])) != expected_high_cases or
                int(pair_manifest.get("high_case_count", -1)) != len(expected_high_cases)):
            raise ValueError("Paired cache failed its raw-model/split/placebo preflight")
        resolved["paired_training"]["cache_dir"] = str(pair_cache)
        resolved["paired_training_manifest_sha256"] = sha256(pair_manifest_path)
        resolved["local_dice"]["raw_model_identity"] = manifest["source_model_identity"]
        resolved["local_dice"]["split_sha256"] = sha256(Path(base["data"]["split_json"]))
        if group == "DWI_Near":
            near_cfg = base.get("near_weak_cache", {})
            near_dir = Path(near_cfg.get("cache_dir", "")).expanduser()
            if not near_dir.is_absolute():
                near_dir = ROOT / near_dir
            near_dir = absolute_without_symlinks(near_dir)
            configured_run_root = Path(base["experiment"]["run_root"]).expanduser()
            if not configured_run_root.is_absolute():
                configured_run_root = ROOT / configured_run_root
            configured_run_root = absolute_without_symlinks(configured_run_root)
            if near_dir == configured_run_root or configured_run_root not in near_dir.parents:
                raise ValueError("DWI_Near supplement must stay in this round's isolated run root")
            near_manifest_path = near_dir / "manifest.json"
            if near_manifest_path.is_symlink() or not near_manifest_path.is_file():
                raise FileNotFoundError(f"DWI_Near supplemental cache missing or unsafe: {near_manifest_path}")
            near_cache = NearWeakCache(
                near_dir, pair_manifest_sha256=resolved["paired_training_manifest_sha256"],
                source_model_identity=manifest["source_model_identity"],
                split_sha256=sha256(Path(base["data"]["split_json"])),
                prompts=prompts, allow_no_change=True,
            )
            if near_cache.manifest.get("status") == "no_change":
                raise ValueError("All DWI_Near prompt strengths are unchanged; skip duplicate training")
            resolved["near_weak_cache"] = {"cache_dir": str(near_dir),
                                            "manifest_sha256": near_cache.asset_hash,
                                            "summary": near_cache.manifest.get("summary", {})}
        if group in EMPTY_INSERT_GROUPS:
            insert_cfg = base.get("empty_insert", {})
            insert_dir = Path(insert_cfg.get("cache_dir", "")).expanduser()
            if not insert_dir.is_absolute():
                insert_dir = ROOT / insert_dir
            insert_dir = absolute_without_symlinks(insert_dir)
            if insert_dir == configured_run_root or configured_run_root not in insert_dir.parents:
                raise ValueError("Empty-insert supplement must stay in this round's isolated run root")
            route_rows_path = route_dir / "case_route.csv"
            with route_rows_path.open("r", newline="", encoding="utf-8") as stream:
                route_rows = list(csv.DictReader(stream))
            empty_cases = {row["case_id"] for row in route_rows
                           if row.get("split") == "train" and int(row.get("empty_prediction", "-1")) == 1}
            if len(empty_cases) != int(insert_cfg.get("empty_case_count", -1)) or len(empty_cases) != 20:
                raise ValueError(f"DWI empty-insert groups require the fixed 20 raw-empty Train cases; got {len(empty_cases)}")
            insert_cache = EmptyInsertCache(
                insert_dir, pair_manifest_sha256=resolved["paired_training_manifest_sha256"],
                source_model_identity=manifest["source_model_identity"],
                split_sha256=sha256(Path(base["data"]["split_json"])),
                prompts=prompts, expected_empty_cases=empty_cases,
            )
            raw_view_manifest = Path(base["assets"]["raw_train_manifest"]).expanduser().resolve()
            expected_insert_builder_hashes = {
                "scripts/voxtell_dual/dwi_empty_insert_assets.py": sha256(
                    ROOT / "scripts/voxtell_dual/dwi_empty_insert_assets.py"),
                "src/cue_sfda/engine/empty_insert_training.py": sha256(
                    ROOT / "src/cue_sfda/engine/empty_insert_training.py"),
            }
            insert_manifest = insert_cache.manifest
            geometry = insert_manifest.get("geometry_contract", {})
            if (insert_manifest.get("builder_code_hashes") != expected_insert_builder_hashes or
                    insert_manifest.get("raw_supervision_manifest_sha256") != sha256(cache_manifest) or
                    insert_manifest.get("raw_view_manifest_sha256") != sha256(raw_view_manifest) or
                    insert_manifest.get("raw_route_sha256") != sha256(route_rows_path) or
                    geometry.get("patch_size") != list(base["data"]["patch_size"]) or
                    float(geometry.get("tile_step_size", -1)) != float(base["data"]["tile_step_size"]) or
                    geometry.get("window_padding_preserved") is not True):
                raise ValueError("Empty-insert cache raw assets, geometry, or builder version differ")
            if insert_cache.legal_pair_count <= 0:
                raise ValueError("Empty-insert supplement has no legal pair; do not launch a duplicate Split run")
            resolved["local_dice"]["raw_empty_prediction_case_ids"] = sorted(empty_cases)
            resolved["empty_insert_training"] = {
                "cache_dir": str(insert_dir), "manifest_sha256": insert_cache.asset_hash,
                "summary": insert_cache.manifest.get("summary", {}),
                "objective": ("Split_Insert: y0 controls at both positions" if group == "DWI_Split_Insert"
                              else "Split_Swap: opposite weak image controls at current core"),
            }
        if group in DWI_FEATURE_GROUPS:
            feature_config = base.get("dwi_feature", {})
            feature_dir = Path(feature_config.get("cache_dir", "")).expanduser()
            if not feature_dir.is_absolute():
                feature_dir = ROOT / feature_dir
            feature_dir = absolute_without_symlinks(feature_dir)
            feature_cache = DWIFeatureCache(
                feature_dir, pair_manifest_sha256=resolved["paired_training_manifest_sha256"],
                source_model_identity=manifest["source_model_identity"],
                split_sha256=sha256(Path(base["data"]["split_json"])), prompts=prompts,
            )
            feature_manifest = feature_cache.manifest
            candidate_coverage = feature_manifest.get("summary", {}).get("candidate_coverage")
            if not isinstance(candidate_coverage, dict):
                raise ValueError("Feature cache lacks Train/initial-empty candidate coverage preflight")
            low_candidate_cases = (
                int(candidate_coverage.get("low_quality_train_positive_candidate_case_count", 0)) +
                int(candidate_coverage.get("low_quality_train_negative_candidate_case_count", 0))
            )
            if (low_candidate_cases <= 0 or
                    int(candidate_coverage.get("expected_auxiliary_update_calls", 0)) <= 0):
                raise ValueError("No low-quality Train candidate is active in the historical Split sampling sequence; refusing a duplicate Split run")
            if group == "DWI_Split_Feature_Conflict" and (
                    int(candidate_coverage.get("low_quality_train_positive_candidate_case_count", 0)) <= 0 or
                    int(candidate_coverage.get("expected_conflict_screening_calls", 0)) <= 0 or
                    int(candidate_coverage.get(
                        "low_quality_train_positive_reliable_background_overlap_voxels", 0)) <= 0):
                raise ValueError("Conflict group has no historical visit that can screen a low-quality positive candidate from reliable background; refusing an identical A/B run")
            expected_feature_builders = {
                "scripts/voxtell_dual/dwi_feature_assets.py": sha256(
                    ROOT / "scripts/voxtell_dual/dwi_feature_assets.py"),
                "src/cue_sfda/engine/dwi_feature_training.py": sha256(
                    ROOT / "src/cue_sfda/engine/dwi_feature_training.py"),
            }
            raw_view_manifest = Path(base["assets"]["raw_train_manifest"]).expanduser().resolve()
            route_rows_path = route_dir / "case_route.csv"
            case_ids = {case.name for case in train_cases + validation_cases}
            prompt_cache_dir = Path(base["assets"]["frozen_prompt_cache"]).expanduser()
            if not prompt_cache_dir.is_absolute():
                prompt_cache_dir = ROOT / prompt_cache_dir
            prompt_cache_dir = absolute_without_symlinks(prompt_cache_dir)
            prompt_cache_hashes = feature_manifest.get("prompt_cache_hashes", {})
            expected_prompt_cache_names = set(prompts) | set(base["dwi_feature"]["organ_prompts"])
            prompt_cache_matches = set(prompt_cache_hashes) == expected_prompt_cache_names
            if prompt_cache_matches:
                for prompt, record in prompt_cache_hashes.items():
                    prompt_path = prompt_cache_dir / str(record.get("path", ""))
                    if (prompt_path.is_symlink() or not prompt_path.is_file() or
                            sha256(prompt_path) != record.get("sha256")):
                        prompt_cache_matches = False
                        break
            reference_lab = Path(feature_config["split_best_lab"]).expanduser()
            if not reference_lab.is_absolute():
                reference_lab = ROOT / reference_lab
            expected_gradient_reference = fixed_gradient_reference(reference_lab, route_rows_path)
            if feature_manifest.get("gradient_reference") != expected_gradient_reference:
                raise ValueError("Local-feature cache P-Split gradient reference is stale or altered")
            if (feature_manifest.get("builder_code_hashes") != expected_feature_builders or
                    feature_manifest.get("raw_supervision_manifest_sha256") != sha256(cache_manifest) or
                    feature_manifest.get("raw_view_manifest_sha256") != sha256(raw_view_manifest) or
                    feature_manifest.get("raw_route_sha256") != sha256(route_rows_path) or
                    feature_manifest.get("config_sha256") != sha256(args.config.resolve()) or
                    not prompt_cache_matches or
                    set(feature_manifest.get("cases", {})) != case_ids or
                    feature_manifest.get("geometry_contract", {}).get("patch_size") != list(base["data"]["patch_size"]) or
                    float(feature_manifest.get("geometry_contract", {}).get("tile_step_size", -1)) !=
                    float(base["data"]["tile_step_size"])):
                raise ValueError("Local-feature cache raw assets, builder version, split coverage, or geometry differ")
            resolved["dwi_feature"] = {
                "cache_dir": str(feature_dir), "manifest_sha256": feature_cache.asset_hash,
                "summary": feature_manifest.get("summary", {}),
                "thresholds": feature_manifest.get("head", {}).get("thresholds", {}),
                "max_view_spread": float(feature_manifest.get("max_view_spread", -1)),
                "max_gradient_fraction": float(feature_config.get("max_gradient_fraction", 0.10)),
                "gradient_reference": expected_gradient_reference,
            }
    if group in {"G0", "G1", "G2", "G3", "A", "A0", "A1", "A2", "A3", "BR0", "BR1", "BR2", "B", "C", "D", "E", "S_BCE"}:
        resolved["initialization_hash"] = sha256(Path(base["assets"]["reference_checkpoint"]))
    code_files = source_snapshot_files(args.config.resolve(), Path(base["model"]["voxtell_root"]))
    code_hashes = {str(path.relative_to(ROOT) if path.is_relative_to(ROOT) else path): sha256(path)
                   for path in code_files}
    configured_run_root = Path(base["experiment"]["run_root"]).expanduser()
    if not configured_run_root.is_absolute():
        configured_run_root = ROOT / configured_run_root
    source_snapshot = archive_code_snapshot(ROOT, code_files, code_hashes, configured_run_root.resolve())
    resolved["source_snapshot_dir"] = str(source_snapshot)
    resolved["source_snapshot_identity"] = source_snapshot.name
    config_hash = stable_hash({"resolved_config": resolved, "code_hashes": code_hashes,
                               "source_snapshot": str(source_snapshot),
                               "split_sha256": sha256(Path(base["data"]["split_json"]))})
    evidence_manifest = (Path(resolved["local_dice"]["evidence_cache_dir"]).parent / "manifest.json"
                         if group in {"GE", "GE_FN"} else None)
    if evidence_manifest is not None and not evidence_manifest.is_file():
        raise FileNotFoundError(f"Frozen E evidence manifest missing: {evidence_manifest}")
    view_manifest_path = view_dir.parent / "experiment_manifest.json"
    asset_hash = stable_hash({"manifest": sha256(cache_manifest), "supervision": manifest["cases"],
                              "views": str(view_dir),
                              "view_manifest_sha256": sha256(view_manifest_path) if view_manifest_path.is_file() else None,
                              "reference_checkpoint_sha256": sha256(Path(base["assets"]["reference_checkpoint"]))
                              if group in {"G0", "G1", "G2", "G3", "A", "A0", "A1", "A2", "A3", "BR0", "BR1", "BR2", "B", "C", "D", "E", "S_BCE"} else None,
                              "paired_manifest_sha256": sha256(Path(base["paired_training"]["cache_dir"]) / "manifest.json")
                              if paired_collapse_stop else None,
                              "near_weak_manifest_sha256": (resolved.get("near_weak_cache", {}).get("manifest_sha256")
                                                             if group == "DWI_Near" else None),
                              "empty_insert_manifest_sha256": (resolved.get("empty_insert_training", {}).get("manifest_sha256")
                                                                if group in EMPTY_INSERT_GROUPS else None),
                              "dwi_feature_manifest_sha256": (resolved.get("dwi_feature", {}).get("manifest_sha256")
                                                               if group in DWI_FEATURE_GROUPS else None),
                              "source_model": manifest["source_model_identity"],
                              "evidence_manifest": sha256(evidence_manifest) if evidence_manifest else None})
    try:
        code_revision = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
        code_revision_source = "git"
        working_tree_status = subprocess.check_output(
            ["git", "status", "--short"], cwd=ROOT, text=True, stderr=subprocess.DEVNULL
        ).splitlines()[:200]
    except (OSError, subprocess.CalledProcessError):
        # codex-agent snapshots deliberately omit .git. Bind the run to the
        # complete explicit source hash map instead of failing before training.
        code_revision = f"snapshot-{stable_hash(code_hashes)}"
        code_revision_source = "source_hash_manifest"
        working_tree_status = ["git metadata unavailable in immutable code snapshot"]
    atomic_json(output / "resolved_config.json", {**resolved, "config_hash": config_hash, "asset_hash": asset_hash,
                                                   "code_hashes": code_hashes,
                                                   "group": group, "task": task,
                                                   "source_reconstruction": {
                                                       "status": "reconstructed_from_task_and_archived_run_records",
                                                       "original_snapshot_available": False,
                                                       "recorded_snapshot": "snapshot-f5f107b80ae9c2252a100f6d277ce8887ed5cbc249bbe86e977a6dd50b5f0cd9",
                                                       "archived_runs": ["ld-joint-1--5d89ab8bfc9db202", "ld-staged-211--02e09a6e4210ddff"],
                                                       "uses_current_code_as_original": False,
                                                   },
                                                   "code_revision": code_revision,
                                                   "code_revision_source": code_revision_source,
                                                   "working_tree_status": working_tree_status})

    prompt_cache = output / "prompt_cache"
    # Materialize every fixed prompt vector before loading the segmentation
    # network, so Qwen never competes with the 192^3 VoxTell forward for VRAM.
    for prompt in prompts:
        load_prompt_embedding(resolved, prompt, prompt_cache, torch.device("cuda:0"))
    seed = int(base["experiment"]["seed"])
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    runtime = build_runtime(resolved, prompt_cache)
    if runtime.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(runtime.device)
    setattr(runtime, "_rank", int(base["model"]["rank"]))
    setattr(runtime, "_alpha", float(base["model"]["alpha"]))
    reference_payload = None
    if group != "W_rebuilt" and not group.startswith("Liver_") and group not in DWI_TRAIN_GROUPS:
        w_path = Path(base["assets"]["reference_checkpoint"]).resolve()
        if not w_path.is_file():
            raise FileNotFoundError(f"Common W_rebuilt checkpoint unavailable: {w_path}")
        reference_payload = torch.load(w_path, map_location="cpu", weights_only=False)
        if reference_payload.get("extra", {}).get("stage") != "W_rebuilt":
            raise ValueError("HCC group must initialize from the shared W_rebuilt checkpoint")
        load_lora_state_dict(runtime.model, reference_payload["student_lora_state"])
    names = select_parameters(runtime, group)
    current_state = lora_state_dict(runtime.model)
    if reference_payload is not None:
        reference_state = {key: value.detach().cpu().clone() for key, value in current_state.items()}
        for key, value in reference_payload["student_lora_state"].items():
            if key not in reference_state:
                raise ValueError(f"W checkpoint state does not match current model: {key}")
            reference_state[key] = value.detach().cpu().clone()
    else:
        reference_state = {key: value.detach().cpu().clone() for key, value in current_state.items()}
    runtime.model.set_forward_context()

    experiment = LocalDiceExperiment(resolved, runtime, train_cases, logger,
                                     cache_dir, prompts,
                                     "W" if group == "W_rebuilt" else "N1")
    if group in {"G1", "G2", "G3"}:
        reference_bank, reference_manifest = build_reference_bank(
            resolved, runtime, train_cases, route, output
        )
        experiment.single_dice_guard = ReferenceResponseGuard(
            reference_bank, train_cases, experiment.store, runtime.embedding,
            group, seed, float(base["train"]["tile_step_size"]),
        )
        atomic_json(output / "reference_guard.json", {
            "variant": group,
            "reference_bank": "reference_bank.pt",
            "reference_bank_sha256": reference_manifest["reference_bank_sha256"],
            "input_identity_hash": reference_manifest["input_identity_hash"],
            "reference_count": len(reference_bank),
            "covered_high_case_count": reference_manifest["covered_high_case_count"],
            "high_case_count": reference_manifest["high_case_count"],
            "skipped_high_cases": reference_manifest["skipped_high_cases"],
            "reference_order_seed": seed,
            "reference_rng_stream": "independent deterministic order; no training RNG consumption",
        })
    experiment.w_reference_state = reference_state
    experiment.route_by_case = route
    experiment.quality_q_by_case = quality
    progress_callback = make_progress_callback(output, group, config_hash, asset_hash)
    experiment.progress_callback = progress_callback
    identity_path = output / "step0_identity.json"
    existing_identity = None
    if identity_path.is_file() and not identity_path.is_symlink():
        try:
            existing_identity = json.loads(identity_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            existing_identity = None
    expected_identity_comparison = "raw_lora_disabled_vs_seed42_new_lora_enabled" if group in DWI_TRAIN_GROUPS else None
    if (not isinstance(existing_identity, dict) or existing_identity.get("status") != "passed" or
            (group in DWI_TRAIN_GROUPS and existing_identity.get("comparison") != expected_identity_comparison)):
        identity = verify_step0_identity(experiment, train_cases, output, group)
        logger.info("step0 identity group=%s status=%s max_abs=%s", group,
                    identity["status"], identity.get("max_abs_logit_diff"))
    atomic_json(output / "trainable_parameters.json", {
        "group": group, "names": names, "parameter_count": sum(p.numel() for p in runtime.trainable_parameters),
        "w_state_sha256": sha256(Path(base["assets"]["reference_checkpoint"])) if reference_payload else None,
    })
    atomic_json(output / "resolved_config.json", {**resolved, "config_hash": config_hash, "asset_hash": asset_hash,
                                                   "code_hashes": code_hashes,
                                                   "group": group, "task": task,
                                                   "source_reconstruction": {
                                                       "status": "reconstructed_from_task_and_archived_run_records",
                                                       "original_snapshot_available": False,
                                                       "recorded_snapshot": "snapshot-f5f107b80ae9c2252a100f6d277ce8887ed5cbc249bbe86e977a6dd50b5f0cd9",
                                                       "archived_runs": ["ld-joint-1--5d89ab8bfc9db202", "ld-staged-211--02e09a6e4210ddff"],
                                                       "uses_current_code_as_original": False,
                                                   },
                                                   "code_revision": code_revision,
                                                   "code_revision_source": code_revision_source,
                                                   "working_tree_status": working_tree_status,
                                                   "trainable_parameter_names": names})

    latest_path, best_path = checkpoint_paths(resolved, output)
    max_steps = int(schedule["max_steps"])
    validation_steps = set(int(x) for x in schedule["validation_steps"])
    patience = int(schedule.get("patience", 0))
    minimum_stop_step = int(schedule.get("minimum_early_stop_step", 0))
    if strict_decline_stop and (patience != 0 or "patience" in schedule):
        raise ValueError("BR0/BR1/BR2 cannot use patience-based early stopping")
    step, validation_step, stale, best_dice, best_iteration = 0, -1, 0, None, None
    validation_history: list[dict] = []
    attempted_case_iterations = 0
    total_elapsed = 0.0
    last_successful = 0
    if latest_path.is_file():
        payload = torch.load(latest_path, map_location="cpu", weights_only=False)
        latest_extra = payload.get("extra", {})
        if latest_extra.get("config_hash") != config_hash or latest_extra.get("asset_hash") != asset_hash:
            raise ValueError("latest.ckpt identity differs from resolved configuration or assets")
        step = _restore_checkpoint(experiment, latest_path)
        validation_step = int(latest_extra.get("validation_step", -1))
        stale = int(latest_extra.get("stale_validations", 0))
        stored_best_dice = latest_extra.get("best_validation_dice")
        stored_best_iteration = latest_extra.get("best_iteration")
        best_dice = float(stored_best_dice) if stored_best_dice is not None else None
        best_iteration = int(stored_best_iteration) if stored_best_iteration is not None else None
        total_elapsed = float(latest_extra.get("total_elapsed_seconds", 0.0))
        last_successful = int(payload.get("successful_optimizer_steps", 0))
        attempted_case_iterations = int(latest_extra.get("attempted_case_iterations", step))
        if group in DWI_TRAIN_GROUPS:
            restore_pair_resume_metadata(experiment, payload)
        else:
            experiment.teacher_prompt_forwards = int(latest_extra.get("teacher_prompt_forwards", 0))
            experiment.student_prompt_forwards = int(latest_extra.get("student_prompt_forwards", 0))
            experiment.amp_overflow_count = int(latest_extra.get("amp_overflow_count", 0))
        orphan_pending_validation(output, validation_step, latest_extra.get("validation_dice"))
        # A crash can occur after latest.ckpt was atomically written but before
        # its matching node record was marked committed. Promote that matching
        # record first, then rebuild the complete curve used by strict stopping.
        validation_history = validation_history_from_nodes(
            output / "validation" / "nodes", expected_case_count=44
        )
        if validation_step >= 0:
            restore_best_from_latest(latest_extra, best_path, config_hash, asset_hash)
        elif best_path.is_file():
            raise ValueError("latest has no committed step-zero validation but best.ckpt already exists")
        if validation_step >= 0:
            row_path = output / "validation" / "nodes" / f"step_{validation_step:04d}.json"
            if not row_path.is_file():
                raise ValueError(f"latest references missing validation record: {row_path}")
            record = json.loads(row_path.read_text(encoding="utf-8"))
            if not np.isclose(float(record["mean_dice"]), float(latest_extra["validation_dice"]), atol=1e-12, rtol=0):
                raise ValueError("Committed validation record and latest checkpoint metrics differ")
        if group in DWI_TRAIN_GROUPS:
            reconciliation = reconcile_training_log(output, attempted_case_iterations)
            logger.info("resume training log reconciled rows=%d removed=%d duplicate_attempts=%d",
                        reconciliation["rows_kept"], reconciliation["rows_removed"],
                        reconciliation["duplicate_attempts_removed"])
        logger.info("resume step=%d validation_step=%d best_step=%s best_dice=%s",
                    step, validation_step, best_iteration, best_dice)
    elif best_path.exists():
        raise ValueError("best exists without latest; refusing to guess a training state")
    elif group in DWI_TRAIN_GROUPS:
        training_log = output / "training.jsonl"
        if training_log.is_symlink():
            raise ValueError(f"Unsafe DWI training log path: {training_log}")
        if training_log.exists() and not training_log.is_file():
            raise ValueError(f"DWI training log path is not a regular file: {training_log}")
        if training_log.is_file() and training_log.stat(follow_symlinks=False).st_size:
            raise ValueError("DWI training log exists without latest.ckpt; refusing to replay uncommitted attempts")

    if (strict_decline_stop or paired_collapse_stop) and validation_step >= 0:
        expected_history_steps = sorted(node for node in validation_steps if node <= validation_step)
        if [row["step"] for row in validation_history] != expected_history_steps:
            raise ValueError("Resume requires every scheduled complete Validation44 node; refusing to skip a missing node")
    stop = make_strict_early_stop(validation_history) if strict_decline_stop else None
    scheduler_stop = None
    scheduler_stop_triggered = False
    if task == "liver" and group in DWI_DUAL_LORA_GROUPS:
        from lab_stop import EarlyStop
        scheduler_stop = EarlyStop()
        for saved_validation in validation_history:
            scheduler_stop_triggered = scheduler_stop.update(
                float(saved_validation["mean_dice"]), lambda _path: None
            )
    experiment.validation_stop = stop if stop is not None else scheduler_stop
    stop_triggered = strict_decline_stop and strict_decline_below_threshold(validation_history)
    paired_stop_evidence = paired_collapse_record(validation_history) if paired_collapse_stop else None

    route_high = [case for case in train_cases if route[case.name] == "high"]
    route_low = [case for case in train_cases if route[case.name] == "low"]
    if not route_high or not route_low:
        raise ValueError("Both frozen High and Low routes must be nonempty")
    done_path = output / "done.json"
    if done_path.exists():
        done = json.loads(done_path.read_text(encoding="utf-8"))
        valid_done = (
            done.get("config_hash") == config_hash and done.get("asset_hash") == asset_hash and
            latest_path.is_file() and best_path.is_file() and
            done.get("latest_checkpoint_sha256") == sha256(latest_path) and
            done.get("best_checkpoint_sha256") == sha256(best_path)
        )
        if valid_done:
            logger.info("group already complete; marker and identities verified")
            return 0
        raise ValueError("Existing done marker belongs to a different configuration")

    stop_reason = None
    volume_stop_reason = None
    pause_after = int(args.pause_after) if args.pause_after is not None else None
    run_start = time.monotonic()
    elapsed_base = total_elapsed
    previous_parameter_hash = parameter_state_hash(runtime.trainable_parameters)
    try:
        # Step zero is a real 44-case evaluation and is committed before any update.
        if validation_step < 0:
            if not latest_path.is_file():
                initial_state = {"config_hash": config_hash, "asset_hash": asset_hash,
                                 "validation_step": -1, "validation_dice": None,
                                 "best_lora_state": None, "best_iteration": None,
                                 "best_validation_dice": None, "stale_validations": 0,
                                 "validation_history": [],
                                 "total_elapsed_seconds": total_elapsed,
                                 "attempted_case_iterations": attempted_case_iterations,
                                 "stop_reason": None}
                write_latest(experiment, latest_path, 0, initial_state)
            runtime.model.eval()
            result, summary, node = evaluate_node(resolved, runtime, validation_cases, output, 0, logger,
                                                  config_hash, asset_hash,
                                                  forward_context_callback=(experiment.validation_forward_context
                                                                            if needs_forward_context else None))
            volume_stop_reason = whole_liver_volume_stop_reason(result, task, group)
            if volume_stop_reason:
                logger.error("Whole Liver volume safety stop: %s", volume_stop_reason)
            current_dice = float(result["mean_dice"])
            if group in {"A0", "A1", "A2", "A3", "BR0", "BR1", "BR2"}:
                expected_w_dice = 0.3405891856216839
                if not np.isclose(current_dice, expected_w_dice, atol=5e-5, rtol=0):
                    raise RuntimeError(
                        f"step-zero W identity failed for {group}: Validation44 Dice "
                        f"{current_dice:.12f} != {expected_w_dice:.12f}"
                    )
            best_state = inference_model_state(runtime)
            best_dice, best_iteration, stale, validation_step = current_dice, 0, 0, 0
            validation_history = [{"step": 0, "mean_dice": current_dice, "case_count": len(validation_cases),
                                   "validation_complete": True}]
            if paired_collapse_stop:
                required = ("mean_precision", "fp", "tp", "empty_prediction_cases")
                if len(validation_cases) != 44 or any(key not in result for key in required):
                    raise ValueError("DWI pair stopping requires complete Validation44 Dice/Precision/FP/TP")
                validation_history[0].update({key: result[key] for key in required})
            record = {"step": 0, "status": "pending", "mean_dice": current_dice,
                      "case_count": len(validation_cases), "validation_complete": True,
                      "summary": json_safe(result), "metrics_dir": str(node.relative_to(output))}
            if paired_collapse_stop:
                record["student_parameter_sha256"] = parameter_state_hash(runtime.trainable_parameters)
                record["fixed_local_dice_case_ids"] = fixed_local_dice["case_ids"]
                record["fixed_local_dice"] = result["fixed_local_dice"]
                record["fixed_local_dice_sha256"] = sha256(node / "fixed_local_dice.json")
            atomic_json(output / "validation" / "nodes" / "step_0000.json", record)
            state = {"config_hash": config_hash, "asset_hash": asset_hash,
                     "validation_step": 0, "validation_dice": current_dice,
                     "best_lora_state": best_state["student_lora_state"],
                     "best_trainable_state": best_state["student_trainable_state"],
                     "best_iteration": 0,
                     "best_validation_dice": current_dice, "stale_validations": 0,
                     "validation_history": validation_history,
                     "total_elapsed_seconds": total_elapsed,
                     "attempted_case_iterations": attempted_case_iterations,
                     "stop_reason": None}
            if stop is not None:
                stop.set_validation(0, len(validation_cases))
                stop_triggered = stop.update(current_dice, lambda _path: None)
            if scheduler_stop is not None:
                scheduler_stop_triggered = commit_scheduler_validation(
                    experiment, scheduler_stop, latest_path, best_path, 0, state, group
                )
                stop_triggered = stop_triggered or scheduler_stop_triggered
            else:
                write_latest(experiment, latest_path, 0, state)
                atomic_best(best_path, best_state, 0, current_dice, config_hash, asset_hash, stage=group)
            record["status"] = "committed"
            atomic_json(output / "validation" / "nodes" / "step_0000.json", record)
            validation_step = 0

        if group in DWI_VARIANT_GROUPS:
            parity = verify_dwi_round2_historical_step0(output, base, group)
            logger.info("historical step-zero parity passed before first update: group=%s cases=%d",
                        group, parity["validation_case_count"])
        elif group in DWI_DUAL_LORA_GROUPS and task == "hcc":
            parity = verify_dual_lora_step0(output, base, group)
            logger.info("historical P step-zero parity passed before first update: group=%s cases=%d",
                        group, parity["case_count"])

        if group == "G0" and step == 0:
            run_g0_gradient_conflict_probe(
                experiment, runtime, train_cases, route, output, seed, 0, logger
            )

        if step >= max_steps:
            stop_reason = "max_steps_reached"
        elif strict_decline_stop and stop_triggered:
            stop_reason = STRICT_DECLINE_STOP_REASON
        elif volume_stop_reason:
            stop_reason = volume_stop_reason
        elif paired_collapse_stop and paired_stop_evidence:
            stop_reason = str(paired_stop_evidence["reason"])
        elif scheduler_stop_triggered:
            stop_reason = "scheduler_early_stop"
        elif not strict_decline_stop and not paired_collapse_stop and step >= minimum_stop_step and stale >= patience:
            stop_reason = "early_stopping_patience_reached"
        elif pause_after is not None and attempted_case_iterations >= pause_after:
            stop_reason = "round_pause"
        while stop_reason is None:
            if STOP_REQUESTED:
                stop_reason = "interrupted"
                break
            attempted_case_iterations += 1
            if group in DWI_TRAIN_GROUPS:
                case = train_cases[int(torch.randint(len(train_cases), (1,), generator=experiment.generator).item())]
            else:
                draw = float(torch.rand((), generator=experiment.generator).item())
                pool = route_high if draw < float(base["method"]["high_sampling_probability"]) else route_low
                case = pool[int(torch.randint(len(pool), (1,), generator=experiment.generator).item())]
            partner_pool = [item for item in train_cases if item.name != case.name]
            partner = partner_pool[int(torch.randint(len(partner_pool), (1,), generator=experiment.generator).item())]
            next_step = step + 1
            experiment.set_training_step(next_step - 1)
            before_success = experiment.successful_steps
            train_record = experiment.train_iteration(case, partner)
            step = next_step
            if experiment.successful_steps < before_success:
                raise RuntimeError("Successful update counter moved backwards")
            elapsed = elapsed_base + (time.monotonic() - run_start)
            train_record.update({"step": step, "case_attempt": attempted_case_iterations,
                                 "partner_case_id": partner.name,
                                 "elapsed_seconds": elapsed, "sampling_branch": route[case.name],
                                 "sampling_q": quality[case.name]})
            if group in {"G0", "G1", "G2", "G3", "A", "A0", "A1", "A2", "A3",
                         "BR0", "BR1", "BR2", "B", "C", "D", "E", "S_BCE"}:
                train_record["loss_single"] = train_record.pop("loss_total", None)
                train_record.pop("loss_high", None)
                train_record.pop("loss_low", None)
                train_record.pop("loss_style", None)
                current_parameter_hash = parameter_state_hash(runtime.trainable_parameters)
                train_record.update({
                    "parameter_state_sha256": current_parameter_hash,
                    "parameter_changed": current_parameter_hash != previous_parameter_hash,
                    "guard_variant": group,
                    "guard_triggered": bool((train_record.get("guard") or {}).get("applied", False)),
                    "guard_reason": ((train_record.get("guard") or {}).get("reason")
                                     if group != "G0" else "disabled_for_G0"),
                })
                previous_parameter_hash = current_parameter_hash
            with (output / "training.jsonl").open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(json_safe(train_record), sort_keys=True, allow_nan=False) + "\n")
                handle.flush(); os.fsync(handle.fileno())

            scheduler_stop_triggered = False
            validate_now = step in validation_steps
            if validate_now:
                runtime.model.eval()
                result, summary, node = evaluate_node(resolved, runtime, validation_cases, output, step, logger,
                                                      config_hash, asset_hash,
                                                      forward_context_callback=(experiment.validation_forward_context
                                                                                if needs_forward_context else None))
                volume_stop_reason = whole_liver_volume_stop_reason(result, task, group)
                if volume_stop_reason:
                    logger.error("Whole Liver volume safety stop: %s", volume_stop_reason)
                if group == "G0" and step in {30, 60, 120}:
                    run_g0_gradient_conflict_probe(
                        experiment, runtime, train_cases, route, output, seed, step, logger
                    )
                current_dice = float(result["mean_dice"])
                if not np.isfinite(current_dice):
                    raise FloatingPointError(f"Non-finite Validation44 mean Dice at step {step}")
                if paired_collapse_stop:
                    if len(validation_cases) != 44:
                        raise ValueError("DWI pair stopping requires all 44 validation cases")
                    for key in ("mean_precision", "fp", "tp", "empty_prediction_cases"):
                        if key not in result:
                            raise ValueError(f"DWI pair validation summary is missing {key}")
                    if not np.isfinite(float(result["mean_precision"])):
                        raise FloatingPointError(f"Non-finite Validation44 precision at step {step}")
                if strict_decline_stop and len(validation_cases) != 44:
                    raise ValueError("strict-decline stopping requires all 44 validation cases")
                if task == "hcc" and group == "B0" and step in {30, 60}:
                    diagnostic = output / "analysis" / f"step_{step:04d}"
                    run_b_protection(resolved, runtime, validation_cases, experiment.w_reference_state,
                                     view_dir, route_dir, diagnostic / "B", step, group,
                                     forward_context_callback=experiment.validation_forward_context,
                                     progress_callback=progress_callback)
                    run_a_cross_analysis(resolved, runtime, validation_cases,
                                         experiment.w_reference_state, diagnostic / "A", step,
                                         progress_callback=progress_callback)
                elif task == "hcc" and group in {"J", "GU", "GQ", "GE", "GE_FN"} and step in {60, 180}:
                    diagnostic = output / "analysis" / f"step_{step:04d}" / "B"
                    run_b_protection(resolved, runtime, validation_cases, experiment.w_reference_state,
                                     view_dir, route_dir, diagnostic, step, group,
                                     forward_context_callback=experiment.validation_forward_context,
                                     progress_callback=progress_callback)
                elif task == "liver" and group in {"Liver_J", "Liver_GQ"} and step in {60, 180}:
                    diagnostic = output / "analysis" / f"step_{step:04d}" / "B"
                    run_b_protection(resolved, runtime, validation_cases, experiment.w_reference_state,
                                     view_dir, route_dir, diagnostic, step, group,
                                     forward_context_callback=experiment.validation_forward_context,
                                     progress_callback=progress_callback)
                improved = best_dice is None or current_dice > best_dice
                regular_patience_check = (
                    (scheduler_stop is not None or
                     (not strict_decline_stop and not paired_collapse_stop and step % 30 == 0))
                    and step > 0
                )
                if improved:
                    stale = 0
                elif regular_patience_check:
                    stale += 1
                if improved:
                    best_dice, best_iteration = current_dice, step
                    best_state = inference_model_state(runtime)
                    if stop is None and scheduler_stop is None:
                        atomic_best(best_path, best_state, step, current_dice, config_hash, asset_hash, stage=group)
                if stop is not None:
                    stop.set_validation(step, len(validation_cases))
                    stop_triggered = stop.update(current_dice, lambda _path: atomic_best(
                        best_path, best_state, step, current_dice, config_hash, asset_hash, stage=group
                    ))
                if strict_decline_stop:
                    validation_history = [row for row in validation_history if int(row["step"]) != step]
                    validation_history.append({"step": int(step), "mean_dice": current_dice,
                                               "case_count": len(validation_cases),
                                               "validation_complete": True})
                    validation_history.sort(key=lambda row: int(row["step"]))
                elif paired_collapse_stop:
                    current_history = {
                        "step": int(step), "mean_dice": current_dice,
                        "mean_precision": float(result["mean_precision"]),
                        "fp": int(result["fp"]), "tp": int(result["tp"]),
                        "empty_prediction_cases": int(result["empty_prediction_cases"]),
                        "case_count": len(validation_cases), "validation_complete": True,
                    }
                    validation_history = [row for row in validation_history if int(row["step"]) != step]
                    validation_history.append(current_history)
                    validation_history.sort(key=lambda row: int(row["step"]))
                    paired_stop_evidence = paired_collapse_record(validation_history)
                record = {"step": step, "status": "pending", "mean_dice": current_dice,
                          "case_count": len(validation_cases), "validation_complete": True,
                          "improved": bool(improved), "stale_validations": stale,
                          "patience_counted": bool(regular_patience_check and not improved),
                          "summary": json_safe(result), "metrics_dir": str(node.relative_to(output))}
                if paired_collapse_stop:
                    record["collapse_stop_evidence"] = json_safe(paired_stop_evidence)
                    record["student_parameter_sha256"] = parameter_state_hash(runtime.trainable_parameters)
                    record["fixed_local_dice_case_ids"] = fixed_local_dice["case_ids"]
                    record["fixed_local_dice"] = result["fixed_local_dice"]
                    record["fixed_local_dice_sha256"] = sha256(node / "fixed_local_dice.json")
                atomic_json(output / "validation" / "nodes" / f"step_{step:04d}.json", record)
                validation_step = step
                state = {"config_hash": config_hash, "asset_hash": asset_hash,
                         "validation_step": validation_step,
                         "validation_dice": current_dice,
                         "best_lora_state": (best_state["student_lora_state"] if improved else
                                             torch.load(latest_path, map_location="cpu", weights_only=False)["extra"]["best_lora_state"]),
                         "best_trainable_state": (best_state["student_trainable_state"] if improved else
                                                   torch.load(latest_path, map_location="cpu", weights_only=False)["extra"].get("best_trainable_state", {})),
                         "best_iteration": best_iteration, "best_validation_dice": best_dice,
                         "stale_validations": stale,
                         "validation_history": validation_history,
                         "total_elapsed_seconds": elapsed,
                         "attempted_case_iterations": attempted_case_iterations,
                         "stop_reason": None}
            else:
                latest_extra = torch.load(latest_path, map_location="cpu", weights_only=False)["extra"]
                state = {**{key: latest_extra[key] for key in ("config_hash", "asset_hash", "validation_step", "validation_dice", "best_lora_state", "best_trainable_state", "best_iteration", "best_validation_dice", "stale_validations")},
                         "validation_history": validation_history,
                         "total_elapsed_seconds": elapsed,
                         "attempted_case_iterations": attempted_case_iterations,
                         "stop_reason": None}
            if validate_now and scheduler_stop is not None:
                scheduler_stop_triggered = commit_scheduler_validation(
                    experiment, scheduler_stop, latest_path, best_path, step, state, group
                )
                stop_triggered = stop_triggered or scheduler_stop_triggered
            else:
                write_latest(experiment, latest_path, step, state)
            if validate_now:
                record["status"] = "committed"
                atomic_json(output / "validation" / "nodes" / f"step_{step:04d}.json", record)
            if experiment.successful_steps != last_successful:
                last_successful = experiment.successful_steps
            total_elapsed = elapsed
            if step >= max_steps:
                stop_reason = "max_steps_reached"
            elif strict_decline_stop and stop_triggered:
                stop_reason = STRICT_DECLINE_STOP_REASON
            elif volume_stop_reason:
                stop_reason = volume_stop_reason
            elif paired_collapse_stop and paired_stop_evidence:
                stop_reason = str(paired_stop_evidence["reason"])
            elif scheduler_stop_triggered:
                stop_reason = "scheduler_early_stop"
            elif not strict_decline_stop and not paired_collapse_stop and step >= minimum_stop_step and stale >= patience:
                stop_reason = "early_stopping_patience_reached"
            elif STOP_REQUESTED:
                stop_reason = "interrupted"
            elif pause_after is not None and attempted_case_iterations >= pause_after:
                stop_reason = "round_pause"
            if stop_reason:
                final_extra = torch.load(latest_path, map_location="cpu", weights_only=False)["extra"]
                final_extra["stop_reason"] = stop_reason
                final_extra["total_elapsed_seconds"] = total_elapsed
                write_latest(experiment, latest_path, step, final_extra)

        if stop_reason == "interrupted":
            atomic_json(output / "status.json", {"status": "partial", "reason": stop_reason,
                                                  "step": step, "config_hash": config_hash,
                                                  "asset_hash": asset_hash})
            if group in DWI_TRAIN_GROUPS:
                cleanup_uncommitted_writes(output, "group phase interrupted at a safe boundary")
            return 128 + (signal.SIGINT if STOP_REQUESTED else signal.SIGTERM)
        if stop_reason == "round_pause":
            atomic_json(output / "status.json", {"status": "partial", "reason": stop_reason,
                                                  "step": step, "resume_from_latest": True,
                                                  "config_hash": config_hash, "asset_hash": asset_hash})
            if group in DWI_TRAIN_GROUPS:
                cleanup_uncommitted_writes(output, "group phase paused with latest.ckpt verified")
            logger.info("round pause group=%s step=%d; latest is resumable", group, step)
            return 0
        if task == "hcc" and group == "B0" and step not in {30, 60}:
            diagnostic = output / "analysis" / f"step_{step:04d}"
            if not (diagnostic / "A" / "a_case_metrics.csv").is_file():
                run_b_protection(resolved, runtime, validation_cases, experiment.w_reference_state,
                                 view_dir, route_dir, diagnostic / "B", step, group,
                                 progress_callback=progress_callback)
                run_a_cross_analysis(resolved, runtime, validation_cases,
                                     experiment.w_reference_state, diagnostic / "A", step,
                                     progress_callback=progress_callback)
        if group in {"G0", "G1", "G2", "G3", "A", "A0", "A1", "A2", "A3", "BR0", "BR1", "BR2", "B", "C", "D", "E", "S_BCE"} and experiment.successful_steps <= 0:
            raise RuntimeError("single-dice training completed zero successful optimizer updates")
        latest_extra = torch.load(latest_path, map_location="cpu", weights_only=False)["extra"]
        if latest_extra.get("stop_reason") != stop_reason:
            latest_extra["stop_reason"] = stop_reason
            latest_extra["total_elapsed_seconds"] = total_elapsed
            write_latest(experiment, latest_path, step, latest_extra)
        done = {"status": "completed", "group": group, "step": step,
                "stop_reason": stop_reason, "best_iteration": best_iteration,
                "latest_iteration": step,
                "attempted_case_iterations": attempted_case_iterations,
                "latest_validation_dice": latest_extra.get("validation_dice"),
                "best_checkpoint_path": str(best_path), "latest_checkpoint_path": str(latest_path),
                "best_validation_dice": best_dice, "successful_optimizer_steps": experiment.successful_steps,
                "validation_history": validation_history,
                "paired_case_visits": dict(experiment.paired_visit_counts),
                "paired_cache_manifest_sha256": resolved.get("paired_training_manifest_sha256"),
                "empty_insert_cache_manifest_sha256": resolved.get("empty_insert_training", {}).get("manifest_sha256"),
                "empty_insert_pair_visits": dict(experiment.empty_insert_visit_counts),
                "feature_cache_manifest_sha256": resolved.get("dwi_feature", {}).get("manifest_sha256"),
                "feature_case_visits": dict(experiment.feature_visit_counts),
                "feature_main_gradient_reference": {
                    "sum": float(experiment.feature_main_gradient_sum),
                    "count": int(experiment.feature_main_gradient_count),
                    "mean": (float(experiment.feature_main_gradient_sum / experiment.feature_main_gradient_count)
                             if experiment.feature_main_gradient_count else None),
                    "observed_low_nonempty_train_cases": int(
                        experiment.feature_main_gradient_observations),
                    "source": resolved.get("dwi_feature", {}).get("gradient_reference"),
                },
                "ema_update_count": experiment.teacher.update_count,
                "teacher_prompt_forwards": experiment.teacher_prompt_forwards,
                "student_prompt_forwards": experiment.student_prompt_forwards,
                "peak_gpu_memory_mib": (float(torch.cuda.max_memory_allocated(runtime.device) / (1024 ** 2))
                                         if runtime.device.type == "cuda" else None),
                "physical_gpu_visible": os.environ.get("CUDA_VISIBLE_DEVICES"),
                "total_elapsed_seconds": total_elapsed, "config_hash": config_hash,
                "asset_hash": asset_hash, "best_checkpoint_sha256": sha256(best_path),
                "latest_checkpoint_sha256": sha256(latest_path)}
        if group in DWI_TRAIN_GROUPS:
            cleanup_uncommitted_writes(output, "group phase completed after result and weight verification")
        atomic_json(done_path, done)
        atomic_json(output / "status.json", {"status": "completed", **done})
        logger.info("completed group=%s step=%d successful_updates=%d attempts=%d stop=%s best=%.6f@%d", group,
                    step, experiment.successful_steps, attempted_case_iterations,
                    stop_reason, best_dice, best_iteration)
        return 0
    except StopRequested:
        atomic_json(output / "status.json", {"status": "partial", "reason": "interrupted",
                                              "step": step, "resume_from_latest": True,
                                              "config_hash": config_hash, "asset_hash": asset_hash})
        if group in DWI_TRAIN_GROUPS:
            try:
                cleanup_uncommitted_writes(output, "safe stop exception; valid latest checkpoint retained")
            except Exception:
                logger.exception("scoped temporary cleanup failed after safe stop; exit status preserved")
        logger.info("stop requested at safe boundary; latest remains resumable at step=%d", step)
        return 128 + int(STOP_SIGNAL)
    except BaseException:
        exc = traceback.format_exc()
        failures_dir = output / "failures"
        failures_dir.mkdir(parents=True, exist_ok=True)
        attempt = f"attempt_{int(time.time())}_{os.getpid()}"
        (failures_dir / f"{attempt}.traceback.txt").write_text(exc, encoding="utf-8")
        (output / "traceback.txt").write_text(exc, encoding="utf-8")
        atomic_json(output / "exit_code.json", {"exit_code": 1, "group": group,
                                                 "config_hash": config_hash, "asset_hash": asset_hash,
                                                 "latest_valid": latest_path.is_file(),
                                                 "traceback_file": f"failures/{attempt}.traceback.txt"})
        with (output / "failures.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({"attempt": attempt, "exit_code": 1,
                                     "config_hash": config_hash, "asset_hash": asset_hash,
                                     "traceback_file": f"failures/{attempt}.traceback.txt"},
                                    sort_keys=True) + "\n")
            handle.flush(); os.fsync(handle.fileno())
        atomic_json(output / "status.json", {"status": "failed", "group": group,
                                              "step": step, "config_hash": config_hash,
                                              "asset_hash": asset_hash})
        logger.exception("group failed")
        if group in DWI_TRAIN_GROUPS:
            try:
                cleanup_uncommitted_writes(output, "failed phase; traceback and valid checkpoints retained")
            except Exception:
                logger.exception("scoped temporary cleanup failed; original training failure preserved")
        raise


def write_progress(output: Path, group: str, payload: dict, config_hash: str, asset_hash: str):
    atomic_json(output / "progress.json", {"pid": os.getpid(), "group": group,
                                            "phase": payload.get("phase", "training"),
                                            "step": payload.get("step"),
                                            "case_id": payload.get("case_id"),
                                            "patch_index": payload.get("patch_index"),
                                            "patch_count": payload.get("patch_count"),
                                            "successful_updates": payload.get("successful_updates"),
                                            "last_progress_time": time.time(),
                                            "config_hash": config_hash, "asset_hash": asset_hash})


def make_progress_callback(output: Path, group: str, config_hash: str, asset_hash: str):
    def callback(payload):
        write_progress(output, group, payload, config_hash, asset_hash)
        if STOP_REQUESTED:
            raise StopRequested()
    return callback


def verify_step0_identity(experiment, train_cases, output: Path, group: str):
    if group == "W_rebuilt":
        result = {"status": "raw_reference_stage", "max_abs_logit_diff": None}
        atomic_json(output / "step0_identity.json", result)
        return result
    case = sorted(train_cases, key=lambda item: item.name)[0]
    store = TargetVolumeStore(tuple(experiment.config["data"]["patch_size"]), cache_size=1)
    volume, slicers = store.sliding_window(case, float(experiment.config["train"]["tile_step_size"]))
    patch = experiment._patch(volume, slicers[0])
    arrays = experiment._cache(case)
    if group in DWI_DUAL_LORA_GROUPS:
        experiment._configure_dual_lora_route(str(arrays.get("assigned_branch", "low")))
    current_state = lora_state_dict(experiment.model)
    experiment.model.eval()
    experiment._set_gate_context(arrays, slicers[0], str(arrays.get("assigned_branch", "low")))
    if group in DWI_TRAIN_GROUPS:
        with torch.inference_mode(), lora_disabled(experiment.model), experiment._autocast():
            raw_logits = experiment.model(patch, experiment.prompt_embeddings[0]).float()
        experiment._set_gate_context(arrays, slicers[0], str(arrays.get("assigned_branch", "low")))
        with torch.inference_mode(), experiment._autocast():
            initial_logits = experiment.model(patch, experiment.prompt_embeddings[0]).float()
        reference_logits = raw_logits
    else:
        reference_state = current_state if group.startswith("Liver_") else experiment.w_reference_state
        experiment.model._replace_lora_subset(experiment.model.source_model, reference_state)
        with torch.inference_mode(), experiment._autocast():
            reference_logits = experiment.model(patch, experiment.prompt_embeddings[0]).float()
        experiment.model._replace_lora_subset(experiment.model.source_model, current_state)
        experiment._set_gate_context(arrays, slicer[0], str(arrays.get("assigned_branch", "low")))
        with torch.inference_mode(), experiment._autocast():
            initial_logits = experiment.model(patch, experiment.prompt_embeddings[0]).float()
    experiment.model.clear_forward_context()
    difference = float((reference_logits - initial_logits).abs().max().cpu())
    tolerance = 1e-5 if group in DWI_TRAIN_GROUPS else 0.05
    if not np.isfinite(difference) or difference > tolerance:
        raise RuntimeError(f"Step-0 identity failed for {group}: max logit difference={difference}")
    result = {"schema": "cue-sfda-step0-identity-v2", "status": "passed", "case_id": case.name,
              "comparison": "raw_lora_disabled_vs_seed42_new_lora_enabled" if group in DWI_TRAIN_GROUPS else "reference_vs_initial_student",
              "max_abs_logit_diff": difference,
              "max_abs_logit_tolerance": tolerance,
              "raw_disabled_logits_sha256": hashlib.sha256(
                  reference_logits.detach().float().cpu().contiguous().numpy().tobytes()
              ).hexdigest() if group in DWI_TRAIN_GROUPS else None,
              "initial_enabled_logits_sha256": hashlib.sha256(
                  initial_logits.detach().float().cpu().contiguous().numpy().tobytes()
              ).hexdigest(),
              "initial_lora_sha256": hashlib.sha256(json.dumps(
                  {key: hashlib.sha256(value.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
                   for key, value in sorted(current_state.items())}, sort_keys=True
              ).encode("utf-8")).hexdigest(),
              "initial_trainable_sha256": parameter_state_hash(experiment.runtime.trainable_parameters),
              "trainable_parameter_count": sum(parameter.numel() for parameter in experiment.runtime.trainable_parameters),
              "trainable_parameter_names": [name for name, parameter in experiment.model.named_parameters()
                                             if parameter.requires_grad]}
    atomic_json(output / "step0_identity.json", result)
    return result


def verify_dwi_round2_historical_step0(output: Path, config: dict, group: str) -> dict:
    """Gate the first optimizer update on J/R/P parameter and Validation44 parity."""
    if group not in DWI_VARIANT_GROUPS:
        raise ValueError(f"Historical DWI step-zero gate called for unrelated group: {group}")

    def read_step0_seal(path: Path, expected_group: str) -> dict[str, str]:
        if path.is_symlink() or not path.is_file():
            raise FileNotFoundError(f"Step-zero prediction seal is missing or unsafe: {path}")
        seal = json.loads(path.read_text(encoding="utf-8"))
        rows = seal.get("cases", [])
        if seal.get("step") != 0 or seal.get("case_count") != 44 or len(rows) != 44:
            raise ValueError(f"{expected_group} does not have a complete Validation44 step-zero seal")
        result = {str(row.get("case_id", "")): str(row.get("sha256", "")) for row in rows}
        if len(result) != 44 or "" in result or any(len(value) != 64 for value in result.values()):
            raise ValueError(f"{expected_group} has malformed or duplicate step-zero prediction hashes")
        return result

    current_identity_path = output / "step0_identity.json"
    if current_identity_path.is_symlink() or not current_identity_path.is_file():
        raise FileNotFoundError(f"Current step-zero identity is missing or unsafe: {current_identity_path}")
    current_identity = json.loads(current_identity_path.read_text(encoding="utf-8"))
    if (current_identity.get("status") != "passed" or
            current_identity.get("comparison") != "raw_lora_disabled_vs_seed42_new_lora_enabled"):
        raise ValueError(f"Current {group} seed-42 raw initialization check did not pass")
    current_seal = output / "validation/runs/step_0000/sealed_predictions.json"
    current_hashes = read_step0_seal(current_seal, group)

    baseline_path = Path(config["baseline"]["report"]).expanduser()
    if not baseline_path.is_absolute():
        baseline_path = ROOT / baseline_path
    if baseline_path.is_symlink() or not baseline_path.is_file():
        raise FileNotFoundError(f"Historical DWI baseline report is missing or unsafe: {baseline_path}")
    baseline_report = json.loads(baseline_path.read_text(encoding="utf-8"))
    baseline_root = Path(baseline_report["run_root"]).expanduser().resolve()
    historical = {}
    historical_paths = {}
    for historical_group in ("DWI_J", "DWI_R", "DWI_P"):
        lab = baseline_root / "experiments" / historical_group / "attempt-001"
        identity_path = lab / "step0_identity.json"
        if identity_path.is_symlink() or not identity_path.is_file():
            raise FileNotFoundError(f"Historical {historical_group} step-zero identity is missing: {identity_path}")
        identity = json.loads(identity_path.read_text(encoding="utf-8"))
        if (identity.get("status") != "passed" or
                identity.get("comparison") != "raw_lora_disabled_vs_seed42_new_lora_enabled"):
            raise ValueError(f"Historical {historical_group} raw initialization check did not pass")
        seal_path = lab / "validation/runs/step_0000/sealed_predictions.json"
        historical[historical_group] = (
            str(identity.get("initial_trainable_sha256", "")),
            read_step0_seal(seal_path, historical_group),
        )
        historical_paths[historical_group] = {
            "identity_path": str(identity_path), "identity_sha256": sha256(identity_path),
            "prediction_manifest_path": str(seal_path), "prediction_manifest_sha256": sha256(seal_path),
        }
    parity = verify_historical_step0_parity(
        group, str(current_identity.get("initial_trainable_sha256", "")), current_hashes,
        historical,
    )
    parity["historical_evidence"] = historical_paths
    parity["current_prediction_manifest_path"] = str(current_seal)
    parity["current_prediction_manifest_sha256"] = sha256(current_seal)
    atomic_json(output / "step0_historical_parity.json", parity)
    return parity


def verify_dual_lora_step0(output: Path, config: dict, group: str) -> dict:
    """Require both zero-initialized adapters to reproduce historical P on all 44 cases."""
    if group not in DWI_DUAL_LORA_GROUPS:
        raise ValueError(f"Dual-LoRA step-zero gate called for unrelated group: {group}")

    def read_seal(path: Path) -> dict[str, str]:
        if path.is_symlink() or not path.is_file():
            raise FileNotFoundError(f"Step-zero seal missing or unsafe: {path}")
        seal = json.loads(path.read_text(encoding="utf-8"))
        rows = seal.get("cases", [])
        result = {str(row.get("case_id", "")): str(row.get("sha256", "")) for row in rows}
        if (int(seal.get("step", -1)) != 0 or int(seal.get("case_count", 0)) != 44 or
                len(rows) != 44 or len(result) != 44 or "" in result or
                any(len(value) != 64 for value in result.values())):
            raise ValueError(f"Malformed step-zero Validation44 seal: {path}")
        return result

    current_identity_path = output / "step0_identity.json"
    if current_identity_path.is_symlink() or not current_identity_path.is_file():
        raise FileNotFoundError(f"Dual-LoRA identity record missing: {current_identity_path}")
    identity = json.loads(current_identity_path.read_text(encoding="utf-8"))
    if (identity.get("status") != "passed" or
            identity.get("comparison") != "raw_lora_disabled_vs_seed42_new_lora_enabled"):
        raise ValueError(f"{group} did not pass raw/initial dual-LoRA identity")
    baseline_path = Path(config["baseline"]["report"]).expanduser()
    if not baseline_path.is_absolute():
        baseline_path = ROOT / baseline_path
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    p_lab = Path(baseline["run_root"]).expanduser().resolve() / "experiments/DWI_P/attempt-001"
    p_seal_path = p_lab / "validation/runs/step_0000/sealed_predictions.json"
    current_seal_path = output / "validation/runs/step_0000/sealed_predictions.json"
    current_hashes, p_hashes = read_seal(current_seal_path), read_seal(p_seal_path)
    if current_hashes != p_hashes:
        different = sorted(case for case in set(current_hashes) | set(p_hashes)
                           if current_hashes.get(case) != p_hashes.get(case))
        raise RuntimeError(f"{group} step-zero predictions differ from historical P: {different[:5]}")
    record = {
        "schema": "cue-sfda-dwi-dual-lora-step0-parity-v1", "status": "passed",
        "group": group, "case_count": 44, "reference_group": "DWI_P",
        "current_prediction_manifest": str(current_seal_path),
        "current_prediction_manifest_sha256": sha256(current_seal_path),
        "historical_p_prediction_manifest": str(p_seal_path),
        "historical_p_prediction_manifest_sha256": sha256(p_seal_path),
        "per_case_prediction_hashes_match": True,
        "identity_max_abs_logit_diff": identity.get("max_abs_logit_diff"),
    }
    atomic_json(output / "step0_historical_parity.json", record)
    return record


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "configs/voxtell_dual/base.yaml")
    parser.add_argument("--group", required=True,
                        choices=("W_rebuilt", "B0", "M", "F", "J", "GU", "GQ", "GE", "GE_FN",
                                 "Liver_J", "Liver_GQ", "DWI_J", "DWI_R", "DWI_P", "DWI_Anchor", "DWI_Near",
                                 "DWI_P_Split", "DWI_P_Isolate",
                                 "DWI_Split_Insert", "DWI_Split_Swap",
                                 "DWI_Split_Feature", "DWI_Split_Feature_Conflict",
                                 "G0", "G1", "G2", "G3", "A", "A0", "A1", "A2", "A3",
                                 "BR0", "BR1", "BR2", "B", "C", "D", "E", "S_BCE"))
    parser.add_argument("--lab-dir", type=Path,
                        help="Isolated output directory for groups that require a LAB_DIR")
    parser.add_argument("--pause-after", type=int, default=None,
                        help="Persist at a common comparison node and exit partial for a later round")
    args = parser.parse_args()
    return train(args)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except BaseException:
        raise
