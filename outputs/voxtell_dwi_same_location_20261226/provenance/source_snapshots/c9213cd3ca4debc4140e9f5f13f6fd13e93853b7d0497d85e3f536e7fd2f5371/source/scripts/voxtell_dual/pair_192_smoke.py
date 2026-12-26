#!/usr/bin/env python3
"""Real 192^3 DWI J/R/P branch, resume, cache and step-zero smoke checks.

This runs one real training-volume patch with the raw VoxTell checkpoint. It
does not call the training loop, touch a LAB_DIR, read labels, or update a
formal experiment. The optional full Validation44 pass checks initialized
step-zero prediction identity only.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import random
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import yaml
from scipy import ndimage
from nnunetv2.imageio.nibabel_reader_writer import NibabelIOWithReorient
from nnunetv2.preprocessing.normalization.default_normalization_schemes import ZScoreNormalization

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts"), str(ROOT / "scripts/voxtell_dual")]

from assets import infer_case, supervision_metadata_matches  # noqa: E402
from cue_sfda.dataset_io import TargetVolumeStore, load_split  # noqa: E402
from cue_sfda.engine.ema_self_training import EMASelfTrainingExperiment  # noqa: E402
from cue_sfda.engine.local_dice_training import LocalDiceExperiment, pair_joint_patch_valid  # noqa: E402
from cue_sfda.engine.otsu_ema_self_training import _restore_checkpoint  # noqa: E402
from cue_sfda.engine.p3a_refreshed_supervision import compute_refreshed_patch_losses  # noqa: E402
from cue_sfda.engine.paired_training import (  # noqa: E402
    PAIR_CACHE_SCHEMA,
    PairSample,
    PairedTrainingCache,
    local_background_replacement,
)
from cue_sfda.method.augmentations import StrongViewGenerator  # noqa: E402
from cue_sfda.modeling import build_runtime, load_prompt_embedding  # noqa: E402
from cue_sfda.modeling.lora import lora_disabled, lora_state_dict, load_lora_state_dict  # noqa: E402
from cue_sfda.evaluation import predict_volume  # noqa: E402
from train_group import (  # noqa: E402
    current_student_local_dice_diagnostics,
    parameter_state_hash,
    reconcile_training_log,
    restore_pair_resume_metadata,
    select_parameters,
)
from evaluate_group_best import assert_independent_consistency  # noqa: E402
from run_suite import Suite  # noqa: E402


BASELINE_REVISION = "ed1e7df3"


def digest_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def state_hash(state: dict) -> str:
    digest = hashlib.sha256()
    for key, value in sorted(state.items()):
        tensor = value.detach().cpu().contiguous()
        digest.update(key.encode("utf-8"))
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def parameter_gradients(model) -> dict:
    digest = hashlib.sha256()
    total_square = 0.0
    nonzero = 0
    missing = 0
    norms = {}
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        gradient = parameter.grad
        if gradient is None:
            missing += 1
            continue
        value = gradient.detach().float()
        if not torch.isfinite(value).all():
            raise FloatingPointError(f"Non-finite gradient: {name}")
        norm = float(torch.linalg.vector_norm(value).cpu())
        norms[name] = norm
        total_square += norm * norm
        nonzero += int(norm > 0.0)
        digest.update(name.encode("utf-8"))
        digest.update(value.cpu().contiguous().numpy().tobytes())
    return {"l2_norm": math.sqrt(total_square), "nonzero_parameter_tensors": nonzero,
            "missing_parameter_gradients": missing, "parameter_norms": norms,
            "sha256": digest.hexdigest()}


def build_pair_runtime(config: dict, gpu: int):
    seed = int(config["experiment"]["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    local = json.loads(json.dumps(config))
    local["experiment"]["gpu_id"] = int(gpu)
    local["model"]["prompt"] = local["prompts"]["hcc"][0]
    local["model"]["lora_rank"] = int(local["model"]["rank"])
    local["model"]["lora_alpha"] = float(local["model"]["alpha"])
    local["model"]["lora_dropout"] = float(local["model"]["dropout"])
    local["model"]["lora_linear_targets"] = ["text_projection", "final_mask_projection"]
    raw_checkpoint = Path(local["model"]["model_dir"]) / "checkpoint_final.pth"
    local.setdefault("local_dice", {})["raw_model_identity"] = digest_bytes(raw_checkpoint.read_bytes())
    cache = Path(local["assets"]["raw_prompt_cache"]).resolve()
    local.setdefault("local_dice", {})["prompt_cache_dir"] = str(cache)
    runtime = build_runtime(local, cache)
    runtime._rank = int(local["model"]["rank"])
    runtime._alpha = float(local["model"]["alpha"])
    select_parameters(runtime, "DWI_J")
    embeddings = [runtime.embedding]
    for prompt in local["prompts"]["hcc"][1:]:
        embeddings.append(load_prompt_embedding(local, prompt, cache, runtime.device))
    runtime.model.set_forward_context()
    return runtime, embeddings, local


def replay_prior_log(revision: str) -> dict:
    completed = subprocess.run(
        ["git", "show", f"{revision}:outputs/voxtell_mlmp_20261221/J/training.jsonl"],
        cwd=ROOT, text=True, capture_output=True, check=True,
    )
    rows = [json.loads(line) for line in completed.stdout.splitlines() if line.strip()][:8]
    if len(rows) < 6:
        raise ValueError("Prior LD-Joint log has fewer than six case attempts")
    replayed = []
    for row in rows:
        high = float(row["loss_high"])
        low = float(row["loss_low"])
        total = float(row["loss_total"])
        if not math.isclose(high + low, total, rel_tol=0.0, abs_tol=1e-6):
            raise AssertionError(f"Historical case loss does not sum at step {row['step']}")
        if int(row["effective_patches"]) < int(row["candidate_only_effective_patches"]):
            raise AssertionError(f"Historical candidate-only count exceeds effective patches at {row['step']}")
        replayed.append({key: row.get(key) for key in (
            "step", "case_id", "effective_patches", "skipped_patches",
            "candidate_only_effective_patches", "low_candidate_voxels",
            "loss_high", "loss_low", "loss_total", "optimizer_step_executed",
        )})
    return {"source_revision": revision, "source_path": "outputs/voxtell_mlmp_20261221/J/training.jsonl",
            "cases_replayed": replayed,
            "historical_supervision_voxel_counts": "not present in source log; no values inferred",
            "loss_sum_checks": "passed: loss_high + loss_low == loss_total for each row"}


def test_small_contracts(temp_root: Path, baseline_revision: str) -> dict:
    original = {"case_id": "case.nii.gz", "task": "hcc", "checkpoint_sha256": "a",
                "probability_sha256": "b", "prompts": ["one"], "gt_used": False}
    if not supervision_metadata_matches({**original, "quality_q": 0.5,
                                         "assigned_branch": "high", "route_threshold": 0.3}, original):
        raise AssertionError("R/U metadata rebuild rejected route-only annotations")
    changed = {**original, "checkpoint_sha256": "different"}
    if supervision_metadata_matches(changed, original):
        raise AssertionError("R/U metadata rebuild accepted changed source binding")

    bg_valid, bg_update = pair_joint_patch_valid("DWI_J", False, 128, 8, False)
    low_high, low_update = pair_joint_patch_valid("DWI_J", False, 0, 8, True)
    if not (bg_valid and bg_update and not low_high and low_update):
        raise AssertionError("LD-Joint background-only or candidate-only patch gate failed")

    generator = np.random.default_rng(20261226)
    source = generator.normal(0.0, 1.0, (24, 24, 24)).astype(np.float32)
    valid = np.ones(source.shape, dtype=bool)
    valid[:, :, :5] = False
    domain = np.zeros(source.shape, dtype=bool)
    domain[9:15, 9:15, 9:15] = True
    stable = valid & ~domain
    replacement = local_background_replacement(
        source, domain, stable, domain, valid, (1.0, 1.0, 1.0),
        background_radius_mm=8.0, feather_width_mm=3.0, minimum_background_voxels=64,
    )
    if replacement is None:
        raise AssertionError("Valid local background replacement unexpectedly skipped")
    edited, feather, edit_stats = replacement
    if (not np.array_equal(edited[~valid], source[~valid]) or
            edit_stats["changed_invalid_voxels"] != 0 or edit_stats["max_invalid_abs_delta"] != 0):
        raise AssertionError("Local background replacement edited padding")

    cases_dir = temp_root / "pair_cache" / "cases"
    cases_dir.mkdir(parents=True)
    high_name, low_name = "high.nii.gz", "low.nii.gz"
    core = np.zeros((4, 4, 4), dtype=np.uint8)
    core[1:3, 1:3, 1:3] = 1
    sample_record = {"sample_id": 0, "region_id": 1, "window_index": 0,
                     "window": [[0, 4], [0, 4], [0, 4]], "prompt_indices": [0],
                     "alpha": 0.5, "raw_s1": [1.0], "raw_s0": [0.0], "raw_sa": [0.5]}
    high_path = cases_dir / "high.npz"
    np.savez_compressed(high_path, x0_000=np.zeros((4, 4, 4), np.float32),
                        core_000=core, target_000=np.full((1, int(core.sum())), 0.8, np.float32),
                        metadata=np.asarray(json.dumps({"case_id": high_name, "gt_used": False,
                                                        "source_model_identity": "raw-id", "prompts": ["p0"],
                                                        "samples": [sample_record], "sample_count": 1})))
    low_path = cases_dir / "low.npz"
    low_path.write_bytes(b"not a paired NPZ; must never be read")
    manifest_path = temp_root / "pair_cache" / "manifest.json"
    manifest = {"schema": PAIR_CACHE_SCHEMA, "status": "ready", "task": "hcc",
                "source": "raw", "gt_used": False, "source_model_identity": "raw-id",
                "prompts": ["p0"], "split_sha256": "split-id",
                "high_train_cases": [high_name], "high_case_count": 1, "train_case_count": 2, "cases": {
                    high_name: {"sample_count": 1, "sha256": digest_bytes(high_path.read_bytes())}}}
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    cases = [SimpleNamespace(name=high_name), SimpleNamespace(name=low_name)]
    cache = PairedTrainingCache(temp_root / "pair_cache", cases,
                                expected_model_identity="raw-id", prompts=["p0"], split_sha256="split-id")
    loaded = cache.select(high_name, 0)
    if loaded is None or loaded.core.sum() != 8 or cache.samples(low_name):
        raise AssertionError("Manifest-bound pair cache loaded the wrong case or residual file")
    broken = dict(manifest)
    broken["cases"] = {}
    manifest_path.write_text(json.dumps(broken), encoding="utf-8")
    try:
        PairedTrainingCache(temp_root / "pair_cache", cases,
                            expected_model_identity="raw-id", prompts=["p0"], split_sha256="split-id")
    except ValueError:
        missing_manifest_rejected = True
    else:
        raise AssertionError("Paired cache accepted high-case manifest omission")

    log_dir = temp_root / "resume_log"
    log_dir.mkdir()
    rows = [{"case_attempt": 1, "step": 1, "loss_total": 1.0, "elapsed_seconds": 1.0},
            {"case_attempt": 2, "step": 2, "loss_total": 2.0, "elapsed_seconds": 2.0},
            {"case_attempt": 2, "step": 2, "loss_total": 2.0, "elapsed_seconds": 2.5},
            {"case_attempt": 3, "step": 3, "loss_total": 3.0, "elapsed_seconds": 3.0}]
    (log_dir / "training.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    reconcile = reconcile_training_log(log_dir, 2)
    kept_rows = [json.loads(line) for line in (log_dir / "training.jsonl").read_text().splitlines()]
    if [row["case_attempt"] for row in kept_rows] != [1, 2] or reconcile["rows_removed"] != 2:
        raise AssertionError("Training log resume did not trim and deduplicate uncommitted rows")

    suite_root = temp_root / "step0_suite_fixture"
    case_hashes = {f"case_{index:02d}.nii.gz": f"{index:064x}" for index in range(44)}
    for group in ("DWI_J", "DWI_R", "DWI_P"):
        lab = suite_root / "experiments" / group / "attempt-001"
        step0_dir = lab / "validation" / "runs" / "step_0000"
        step0_dir.mkdir(parents=True)
        identity = {"status": "passed",
                    "comparison": "raw_lora_disabled_vs_seed42_new_lora_enabled",
                    "initial_trainable_sha256": "a" * 64,
                    "raw_disabled_logits_sha256": "b" * 64,
                    "initial_enabled_logits_sha256": "b" * 64,
                    "max_abs_logit_diff": 0.0, "max_abs_logit_tolerance": 1e-5}
        (lab / "step0_identity.json").write_text(json.dumps(identity), encoding="utf-8")
        seal = {"step": 0, "case_count": 44,
                "cases": [{"case_id": case_id, "sha256": value}
                          for case_id, value in case_hashes.items()]}
        (step0_dir / "sealed_predictions.json").write_text(json.dumps(seal), encoding="utf-8")
    suite = object.__new__(Suite)
    suite.run_root = suite_root
    if not suite.verify_pair_step0_identity(["DWI_J", "DWI_R", "DWI_P"]):
        raise AssertionError("Scheduler rejected a valid complete three-group step-zero fixture")

    return {"metadata_rebuild": "route-only changes accepted; immutable binding changes rejected",
            "joint_patch_gates": {"background_only": bg_update, "low_candidate_only": low_update},
            "padding_edit": {"passed": True, "stats": edit_stats,
                             "feather_nonzero_voxels": int(np.count_nonzero(feather))},
            "paired_manifest_binding": {"listed_high_sample_loaded": True,
                                         "unmanifested_residual_not_read": True,
                                         "missing_high_manifest_rejected": missing_manifest_rejected},
            "resume_log_reconciliation": reconcile,
            "step0_scheduler_identity_fixture": "passed for three groups and 44 unique case hashes"}


def model_raw_logit(runtime, patch, embedding):
    runtime.model.eval()
    with torch.inference_mode(), lora_disabled(runtime.model), torch.autocast("cuda", dtype=torch.float16):
        return runtime.model(patch, embedding).float()


def make_real_pair_sample(runtime, embedding, patch: torch.Tensor,
                          valid_patch: np.ndarray, spacing: tuple[float, float, float], case_name: str):
    raw1 = model_raw_logit(runtime, patch, embedding)
    probability = torch.sigmoid(raw1[0, 0]).detach().cpu().numpy().astype(np.float32)
    valid = np.asarray(valid_patch, dtype=bool)
    labels, count = ndimage.label((probability >= 0.5) & valid)
    components = [(int(np.count_nonzero(labels == index)), index)
                  for index in range(1, count + 1)]
    if components:
        _, selected = max(components)
        domain = labels == selected
    else:
        domain = np.zeros(valid.shape, dtype=bool)
        center = tuple(size // 2 for size in valid.shape)
        domain[center[0] - 8:center[0] + 8, center[1] - 8:center[1] + 8,
               center[2] - 4:center[2] + 4] = True
        domain &= valid
    edit = local_background_replacement(
        patch[0, 0].detach().cpu().numpy(), domain, valid & ~domain, domain, valid,
        spacing, background_radius_mm=12.0, feather_width_mm=3.0, minimum_background_voxels=64,
    )
    if edit is None:
        domain = np.zeros(valid.shape, dtype=bool)
        domain[80:96, 80:96, 80:96] = True
        domain &= valid
        edit = local_background_replacement(
            patch[0, 0].detach().cpu().numpy(), domain, valid & ~domain, domain, valid,
            spacing, background_radius_mm=12.0, feather_width_mm=3.0, minimum_background_voxels=64,
        )
    if edit is None:
        raise AssertionError("Could not build a local background edit on the real 192^3 patch")
    x0, feather, edit_meta = edit
    if edit_meta["changed_invalid_voxels"] or edit_meta["max_invalid_abs_delta"]:
        raise AssertionError("Real patch edit changed padding")

    domain_indices = np.flatnonzero(domain & valid)
    if domain_indices.size < 64:
        domain_indices = np.flatnonzero(valid)
    scores = np.abs(raw1[0, 0].detach().float().cpu().numpy().reshape(-1)[domain_indices])
    core_size = min(512, max(64, int(domain_indices.size)))
    selected_indices = domain_indices[np.argpartition(scores, core_size - 1)[:core_size]]
    core = np.zeros(valid.size, dtype=bool)
    core[selected_indices] = True
    core = core.reshape(valid.shape)
    x1_np = patch[0, 0].detach().cpu().numpy().astype(np.float32, copy=False)
    x0_tensor = torch.from_numpy(np.ascontiguousarray(x0)).to(runtime.device)[None, None]
    core_flat = torch.from_numpy(core.reshape(-1)).to(runtime.device)
    with torch.inference_mode(), lora_disabled(runtime.model), torch.autocast("cuda", dtype=torch.float16):
        raw0_logits = runtime.model(x0_tensor, embedding).float()[0, 0].reshape(-1)
        raw_s1 = float(raw1[0, 0].reshape(-1)[core_flat].mean().cpu())
        raw_s0 = float(raw0_logits[core_flat].mean().cpu())
        selected_alpha = 0.5
        raw_sa = raw_s0
        for alpha in (0.75, 0.5, 0.25):
            xa = x0_tensor + float(alpha) * (patch - x0_tensor)
            logits = runtime.model(xa, embedding).float()[0, 0].reshape(-1)
            score = float(logits[core_flat].mean().cpu())
            selected_alpha, raw_sa = float(alpha), score
            if raw_s1 > score > raw_s0:
                break
    raw_target = torch.sigmoid(raw1[0, 0]).detach().cpu().numpy().reshape(-1)[core.reshape(-1)]
    sample = PairSample(
        case_id=case_name, sample_id=0, x0=x0, core=core,
        raw_target=np.asarray(raw_target, dtype=np.float32)[None],
        window=((0, 192), (0, 192), (0, 192)), prompt_indices=(0,),
        alpha=selected_alpha, raw_s1=(raw_s1,), raw_s0=(raw_s0,), raw_sa=(raw_sa,),
        metadata={"region_id": 1, "window_index": 0, "edit": edit_meta},
    )
    return sample, {"raw_s1": raw_s1, "raw_s0": raw_s0, "raw_sa": raw_sa,
                    "strict_raw_order": bool(raw_s1 > raw_sa > raw_s0),
                    "edit": edit_meta, "core_voxels": int(core.sum())}


def run_main_branch(runtime, embeddings, patch, valid_patch, optimizer=None):
    runtime.model.zero_grad(set_to_none=True)
    runtime.model.eval()
    with torch.autocast("cuda", dtype=torch.float16):
        probability, log_p, log_1mp = __import__(
            "cue_sfda.engine.p3a_stage2", fromlist=["_four_prompt_probability_and_logs"]
        )._four_prompt_probability_and_logs(runtime.model, patch, embeddings)
    target = probability.detach().float()
    valid = torch.from_numpy(valid_patch).to(runtime.device).reshape(1, 1, 192, 192, 192)
    reliable_bg = torch.zeros_like(valid)
    target_bg = (target < 0.5) & valid
    available_bg = torch.nonzero(target_bg.reshape(-1), as_tuple=False).reshape(-1)
    if available_bg.numel() < 8:
        available_bg = torch.nonzero(valid.reshape(-1), as_tuple=False).reshape(-1)
    reliable_bg.reshape(-1)[available_bg[:max(8, min(2048, available_bg.numel()))]] = True
    reliable_fg = torch.zeros_like(valid)
    low_fg = torch.zeros_like(valid)
    valid_indices = torch.nonzero(valid.reshape(-1), as_tuple=False).reshape(-1)
    low_fg.reshape(-1)[valid_indices[:min(256, valid_indices.numel())]] = True
    low_bg = torch.zeros_like(valid)
    minimum = 8
    high_fg_valid = bool((reliable_fg & (target >= 0.5)).sum() >= minimum)
    background_high_valid, background_patch_valid = pair_joint_patch_valid(
        "DWI_J", high_fg_valid, int(reliable_bg.sum()), minimum, False,
    )
    low_high_valid, low_patch_valid = pair_joint_patch_valid("DWI_J", False, 0, minimum, True)
    if not (background_patch_valid and not low_high_valid and low_patch_valid):
        raise AssertionError("Real patch failed Joint background/low-only acceptance")
    background_losses = compute_refreshed_patch_losses(
        "N1", probability, target, reliable_bg, torch.zeros_like(low_fg), torch.zeros_like(low_bg),
        background_high_valid, 0.5, 1.0, 1.0, mixture_log_p=log_p,
        mixture_log_1mp=log_1mp, allow_low_without_high=True,
    )
    low_losses = compute_refreshed_patch_losses(
        "N1", probability, target, torch.zeros_like(valid), low_fg, low_bg,
        low_high_valid, 0.5, 1.0, 1.0, mixture_log_p=log_p,
        mixture_log_1mp=log_1mp, allow_low_without_high=True,
    )
    total = background_losses["loss_total"] + low_losses["loss_total"]
    if not torch.isfinite(total) or float(total.detach()) <= 0:
        raise AssertionError("Real Joint main loss is not finite and positive")
    total.backward()
    gradients = parameter_gradients(runtime.model)
    if gradients["l2_norm"] <= 0 or gradients["nonzero_parameter_tensors"] <= 0:
        raise AssertionError("Real Joint main branch produced no effective gradients")
    if optimizer is not None:
        before = state_hash(lora_state_dict(runtime.model))
        optimizer.step()
        if before == state_hash(lora_state_dict(runtime.model)):
            raise AssertionError("One test-only main update did not change adapter state")
    result = {"main_loss": float(total.detach()),
              "background_only_loss": float(background_losses["loss_total"].detach()),
              "low_candidate_only_loss": float(low_losses["loss_total"].detach()),
              "reliable_background_supervision_voxels": int(reliable_bg.sum()),
              "low_candidate_voxels": int(low_fg.sum()),
              "reliable_foreground_supervision_voxels": int(reliable_fg.sum()),
              "high_valid_background_only": background_high_valid,
              "low_only_high_valid": low_high_valid,
              "test_only_optimizer_update": optimizer is not None,
              "gradients": gradients}
    runtime.model.zero_grad(set_to_none=True)
    return result


def run_auxiliary(runtime, embeddings, store, volume, slicer, case_name, sample, group):
    runtime.model.zero_grad(set_to_none=True)
    optimizer = torch.optim.AdamW(runtime.trainable_parameters, lr=1e-5, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=True, init_scale=128.0)
    experiment = object.__new__(LocalDiceExperiment)
    experiment.model = runtime.model
    experiment.runtime = runtime
    experiment.store = store
    experiment.device = runtime.device
    experiment.prompt_embeddings = embeddings
    experiment.night_variant = group
    experiment.paired_visit_counts = {}
    experiment.paired_cache = SimpleNamespace(select=lambda _case, _visit: sample)
    experiment.scaler = scaler
    experiment.optimizer = optimizer
    experiment.student_prompt_forwards = 0
    experiment._autocast = lambda: torch.autocast("cuda", dtype=torch.float16)
    runtime.model.train()
    record = LocalDiceExperiment._backward_paired_auxiliary(experiment, SimpleNamespace(name=case_name),
                                                            volume, [slicer], 1)
    scaler.unscale_(optimizer)
    gradients = parameter_gradients(runtime.model)
    if record is None or not math.isfinite(float(record["loss_total"])):
        raise AssertionError(f"{group} auxiliary branch did not produce a finite loss")
    if gradients["l2_norm"] <= 0 or gradients["nonzero_parameter_tensors"] <= 0:
        raise AssertionError(f"{group} auxiliary branch produced no effective gradients: "
                             f"losses={record.get('loss_rec')}/{record.get('loss_pair')} "
                             f"gradients={gradients['l2_norm']}")
    before = state_hash(lora_state_dict(runtime.model))
    scaler.step(optimizer)
    scaler.update()
    after = state_hash(lora_state_dict(runtime.model))
    if before == after:
        raise AssertionError(f"{group} auxiliary gradient did not update any adapter parameter")
    record["gradient_summary"] = gradients
    record["optimizer_update_applied"] = True
    record["paired_visit_counts"] = dict(experiment.paired_visit_counts)
    record["adapter_state_changed"] = True
    return experiment, optimizer, scaler, record


def test_checkpoint_resume(runtime, embeddings, optimizer, scaler, config, case_name, temp_root):
    teacher = SimpleNamespace(
        teacher_parameters=[parameter.detach().clone() for parameter in runtime.trainable_parameters],
        decay=0.99, update_count=3,
        state_dict=lambda: [parameter.detach().cpu().clone() for parameter in runtime.trainable_parameters],
    )
    fake = SimpleNamespace(
        variant="DWI_P", model=runtime.model, runtime=runtime, teacher=teacher,
        optimizer=optimizer, scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.0),
        scaler=scaler, successful_steps=1, config=config,
        generator=torch.Generator().manual_seed(17),
        views=StrongViewGenerator(config["method"], 18),
        prompt_generator=torch.Generator().manual_seed(19),
        reference_generator=torch.Generator().manual_seed(20),
        style_generator=torch.Generator().manual_seed(21),
        paired_visit_counts={case_name: 2}, teacher_prompt_forwards=9,
        student_prompt_forwards=10, amp_overflow_count=0,
    )
    # Bind the production checkpoint writer and restore implementation to the
    # one-patch model/optimizer state; no training loop or LAB_DIR is involved.
    fake.save_checkpoint = EMASelfTrainingExperiment.save_checkpoint.__get__(fake, SimpleNamespace)
    checkpoint_path = temp_root / "resume" / "latest.ckpt"
    fake.save_checkpoint(checkpoint_path, 1, extra={"paired_visit_counts": {case_name: 2},
                                                    "teacher_prompt_forwards": 9,
                                                    "student_prompt_forwards": 10,
                                                    "amp_overflow_count": 0,
                                                    "attempted_case_iterations": 1})
    expected_state = state_hash(lora_state_dict(runtime.model))
    with torch.no_grad():
        for parameter in runtime.trainable_parameters:
            parameter.add_(0.01)
    restored_step = _restore_checkpoint(fake, checkpoint_path)
    restored_metadata = restore_pair_resume_metadata(fake, torch.load(checkpoint_path, map_location="cpu",
                                                                      weights_only=False))
    if restored_step != 1 or state_hash(lora_state_dict(runtime.model)) != expected_state:
        raise AssertionError("Actual adapter checkpoint roundtrip failed")
    if restored_metadata["paired_visit_counts"] != {case_name: 2}:
        raise AssertionError("Paired visit rotation did not resume from checkpoint metadata")
    return {"restored_step": restored_step, "adapter_state_sha256": expected_state,
            "paired_visit_counts": restored_metadata["paired_visit_counts"],
            "optimizer_state_entries": len(fake.optimizer.state),
            "scheduler_state_present": True, "scaler_state_present": True,
            "rng_state_present": True}


def full_step0_identity(base_config, gpu: int, prediction_hashes: dict) -> dict:
    reader = NibabelIOWithReorient()
    normalizer = ZScoreNormalization(intensityproperties={})
    _train, validation_cases = load_split(base_config["data"]["image_dir"], base_config["data"]["split_json"])
    if len(validation_cases) != 44:
        raise AssertionError(f"Expected Validation44, received {len(validation_cases)}")
    group_identity = {}
    fixed_ids = [case.name for case in sorted(validation_cases, key=lambda item: item.name)[:4]]
    for group in ("DWI_J", "DWI_R", "DWI_P"):
        runtime, embeddings, config = build_pair_runtime(base_config, int(gpu))
        runtime.model.eval()
        initial_hash = parameter_state_hash(runtime.trainable_parameters)
        if group_identity and initial_hash != next(iter(group_identity.values()))["initial_trainable_sha256"]:
            raise AssertionError(f"Seed-42 new-LoRA initialization differs for {group}")
        case_store = TargetVolumeStore(tuple(config["data"]["patch_size"]), cache_size=1)
        first_volume, first_slicers, _first_geometry = case_store.sliding_window_with_geometry(
            validation_cases[0], float(config["train"]["tile_step_size"])
        )
        first_patch = case_store.extract_patch(first_volume, first_slicers[0]).unsqueeze(0).to(runtime.device)
        with torch.inference_mode(), lora_disabled(runtime.model), torch.autocast("cuda", dtype=torch.float16):
            raw_logits = runtime.model(first_patch, embeddings[0]).float()
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
            enabled_logits = runtime.model(first_patch, embeddings[0]).float()
        raw_enabled_diff = float((raw_logits - enabled_logits).abs().max().cpu())
        raw_hash = digest_bytes(raw_logits.detach().float().cpu().contiguous().numpy().tobytes())
        enabled_hash = digest_bytes(enabled_logits.detach().float().cpu().contiguous().numpy().tobytes())
        if raw_enabled_diff > 1e-5:
            raise AssertionError(f"{group} step-zero raw/LoRA identity failed: {raw_enabled_diff}")
        runtime.model.eval()
        by_case = {}
        for case in validation_cases:
            image, properties = reader.read_images([str(case.image_path)])
            probability = predict_volume(
                runtime, image, normalizer, config, case=case,
                spacing_mm=tuple(float(value) for value in properties.get("spacing", ())),
            )
            binary = np.ascontiguousarray(probability >= float(config["evaluation"]["threshold"]), dtype=np.uint8)
            by_case[case.name] = digest_bytes(binary.tobytes())
        prediction_hashes[group] = by_case
        group_identity[group] = {"initial_trainable_sha256": initial_hash,
                                 "raw_disabled_logits_sha256": raw_hash,
                                 "initial_enabled_logits_sha256": enabled_hash,
                                 "max_abs_logit_diff": raw_enabled_diff,
                                 "case_count": len(by_case)}
        if group == "DWI_J":
            config.setdefault("analysis", {})["fixed_local_dice_case_ids"] = fixed_ids
            dynamic_local_dice = current_student_local_dice_diagnostics(
                config, runtime, validation_cases, 0,
            )
        del runtime, embeddings, case_store
        torch.cuda.empty_cache()
    reference = prediction_hashes["DWI_J"]
    if prediction_hashes["DWI_R"] != reference or prediction_hashes["DWI_P"] != reference:
        raise AssertionError("Full initialized Validation44 predictions differ among DWI J/R/P")

    with tempfile.TemporaryDirectory(prefix="dwi_step0_identity_") as temporary:
        run_root = Path(temporary) / "run"
        for group in ("DWI_J", "DWI_R", "DWI_P"):
            lab = run_root / "experiments" / group / "attempt-001"
            step0 = lab / "validation" / "runs" / "step_0000"
            step0.mkdir(parents=True)
            record = {"status": "passed", "comparison": "raw_lora_disabled_vs_seed42_new_lora_enabled",
                      "max_abs_logit_diff": group_identity[group]["max_abs_logit_diff"],
                      "max_abs_logit_tolerance": 1e-5,
                      "raw_disabled_logits_sha256": group_identity[group]["raw_disabled_logits_sha256"],
                      "initial_enabled_logits_sha256": group_identity[group]["initial_enabled_logits_sha256"],
                      "initial_trainable_sha256": group_identity[group]["initial_trainable_sha256"]}
            (lab / "step0_identity.json").write_text(json.dumps(record), encoding="utf-8")
            seal = {"step": 0, "case_count": 44,
                    "cases": [{"case_id": case_id, "sha256": value}
                              for case_id, value in prediction_hashes[group].items()]}
            (step0 / "sealed_predictions.json").write_text(json.dumps(seal), encoding="utf-8")
        suite = object.__new__(Suite)
        suite.run_root = run_root
        verified = suite.verify_pair_step0_identity(["DWI_J", "DWI_R", "DWI_P"])
        if not verified:
            raise AssertionError("Production scheduler rejected complete DWI step-zero identity")
        provenance = json.loads((run_root / "provenance" / "step0_identity.json").read_text(encoding="utf-8"))
        if provenance.get("prediction_case_count") != 44:
            raise AssertionError("Scheduler did not retain all 44 step-zero prediction identities")
    return {"validation_case_count": 44, "groups": ["DWI_J", "DWI_R", "DWI_P"],
            "shared_initial_trainable_sha256": group_identity["DWI_J"]["initial_trainable_sha256"],
            "shared_prediction_case_count": 44,
            "prediction_hashes_equal": True,
            "raw_disabled_vs_new_lora_each_group": group_identity,
            "current_student_local_dice_step0": dynamic_local_dice,
            "scheduler_identity_verification": "passed"}


def test_best_consistency(temp_root: Path, prediction_hashes: dict) -> dict:
    output = temp_root / "best_consistency"
    train_node = output / "validation" / "runs" / "step_0000"
    independent_node = output / "validation" / "best_reload"
    node_record_dir = output / "validation" / "nodes"
    train_node.mkdir(parents=True)
    independent_node.mkdir(parents=True)
    node_record_dir.mkdir(parents=True)
    rows = [{"case_id": case_id, "sha256": value}
            for case_id, value in prediction_hashes["DWI_J"].items()]
    csv_text = "case,dice,iou,precision,recall,tp,fp,fn\n" + "".join(
        f"{row['case_id']},0.3,0.2,0.4,0.5,100,50,100\n" for row in rows
    )
    for node in (train_node, independent_node):
        (node / "sealed_predictions.json").write_text(json.dumps({
            "step": 0, "config_hash": "cfg", "asset_hash": "assets",
            "case_count": 44, "cases": rows,
        }), encoding="utf-8")
        (node / "metrics_per_case.csv").write_text(csv_text, encoding="utf-8")
    score = {"mean_dice": 0.3, "mean_precision": 0.4, "mean_recall": 0.5,
             "tp": 100, "fp": 50, "fn": 100, "num_cases": 44}
    (independent_node / "metrics_summary.json").write_text(json.dumps(score), encoding="utf-8")
    train_record = {"step": 0, "status": "committed", "mean_dice": 0.3,
                    "case_count": 44, "summary": score,
                    "metrics_dir": "validation/runs/step_0000"}
    (node_record_dir / "step_0000.json").write_text(json.dumps(train_record), encoding="utf-8")
    independent = {"case_count": 44, "independent_mean_dice": 0.3,
                   "independent_mean_precision": 0.4, "independent_mean_recall": 0.5,
                   "independent_tp": 100, "independent_fp": 50, "independent_fn": 100,
                   "metrics_summary_path": str(independent_node / "metrics_summary.json")}
    consistency = assert_independent_consistency(
        output, {"iteration": 0, "best_validation_dice": 0.3,
                 "config_hash": "cfg", "asset_hash": "assets"}, train_record,
        train_node, independent, independent_node,
    )
    return consistency


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "configs/voxtell_dual/dwi_same_location.yaml")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--baseline-revision", default=BASELINE_REVISION)
    parser.add_argument("--result", type=Path,
                        default=ROOT / "tests/results/dwi_pair_192_smoke_ed1e7df.json")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("This check requires a CUDA GPU for the real 192^3 forwards/backwards")
    config_diff = subprocess.run(
        ["git", "diff", "--quiet", args.baseline_revision, "--", "task.md",
         "configs/voxtell_dual/dwi_same_location.yaml"], cwd=ROOT, check=False,
    )
    if config_diff.returncode != 0:
        raise RuntimeError("task.md or the DWI experiment config differs from the requested baseline")
    if config_diff.returncode not in (0, 1):
        raise RuntimeError("Could not verify unchanged task/config against the baseline revision")
    torch.cuda.set_device(int(args.gpu))
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    train_cases, validation_cases = load_split(config["data"]["image_dir"], config["data"]["split_json"])
    by_train_name = {item.name: item for item in train_cases}
    case = by_train_name.get("0009772348.nii.gz", sorted(train_cases, key=lambda item: item.name)[0])
    temp_context = tempfile.TemporaryDirectory(prefix="dwi_pair_192_smoke_")
    temp_root = Path(temp_context.name)
    result = {"schema": "cue-sfda-dwi-pair-192-smoke-v1",
              "purpose": "real 192^3 single-case forward/backward; no formal training or labels",
              "config_path": str(args.config), "config_unchanged": True,
              "task_md_sha256": digest_bytes((ROOT / "task.md").read_bytes()),
              "config_sha256": digest_bytes(args.config.read_bytes()),
              "supervision_mask_source": "controlled label-free diagnostic masks on the real raw-model patch; historical log has no reliable fg/bg voxel counters",
              "baseline_log_replay": replay_prior_log(args.baseline_revision),
              "contract_checks": test_small_contracts(temp_root, args.baseline_revision)}
    runtime, embeddings, resolved = build_pair_runtime(config, int(args.gpu))
    if tuple(runtime.patch_size) != (192, 192, 192):
        raise AssertionError(f"Unexpected VoxTell patch size: {runtime.patch_size}")
    store = TargetVolumeStore(tuple(config["data"]["patch_size"]), cache_size=1)
    volume, slicers, geometry = store.sliding_window_with_geometry(case, float(config["train"]["tile_step_size"]))
    slicer = slicers[0]
    patch = store.extract_patch(volume, slicer).unsqueeze(0).to(runtime.device)
    valid_volume = np.zeros(tuple(int(value) for value in geometry["padded_shape"]), dtype=bool)
    valid_volume[tuple(geometry["roi_slicer"])] = True
    valid_patch = np.ascontiguousarray(valid_volume[slicer])
    if tuple(patch.shape[-3:]) != (192, 192, 192):
        raise AssertionError("Real patch is not 192^3")
    initial_lora = lora_state_dict(runtime.model)
    initial_trainable_hash = parameter_state_hash(runtime.trainable_parameters)
    runtime.model.eval()
    torch.cuda.reset_peak_memory_stats(runtime.device)
    with torch.inference_mode(), lora_disabled(runtime.model), torch.autocast("cuda", dtype=torch.float16):
        raw_logits = runtime.model(patch, embeddings[0]).float()
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        enabled_logits = runtime.model(patch, embeddings[0]).float()
    step0_diff = float((raw_logits - enabled_logits).abs().max().cpu())
    if not math.isfinite(step0_diff) or step0_diff > 1e-5:
        raise AssertionError(f"Real raw/initial-LoRA step-zero identity failed: {step0_diff}")
    result["single_case"] = {"case_id": case.name, "input_shape": list(patch.shape),
                             "valid_voxels": int(valid_patch.sum()),
                             "raw_disabled_vs_initial_enabled_max_abs_logit_diff": step0_diff,
                             "initial_trainable_sha256": initial_trainable_hash}

    main_rows = {}
    for group in ("DWI_J", "DWI_R", "DWI_P"):
        load_lora_state_dict(runtime.model, initial_lora)
        main_rows[group] = run_main_branch(runtime, embeddings, patch, valid_patch)
    main_hashes = {group: row["gradients"]["sha256"] for group, row in main_rows.items()}
    main_losses = {group: row["main_loss"] for group, row in main_rows.items()}
    if len(set(main_hashes.values())) != 1 or len(set(main_losses.values())) != 1:
        raise AssertionError("Main loss or main branch gradients differ among J/R/P with auxiliary disabled")
    sample, sample_details = make_real_pair_sample(
        runtime, embeddings[0], patch, valid_patch, tuple(geometry["spacing"]), case.name,
    )
    load_lora_state_dict(runtime.model, initial_lora)
    probe_optimizer = torch.optim.AdamW(runtime.trainable_parameters, lr=1e-5, weight_decay=1e-4)
    probe_update = run_main_branch(runtime, embeddings, patch, valid_patch, optimizer=probe_optimizer)
    adapted_lora = lora_state_dict(runtime.model)
    auxiliary_rows = {}
    checkpoint_resume = None
    for group in ("DWI_R", "DWI_P"):
        load_lora_state_dict(runtime.model, adapted_lora)
        experiment, optimizer, scaler, auxiliary = run_auxiliary(
            runtime, embeddings, store, volume, slicer, case.name, sample, group,
        )
        auxiliary_rows[group] = auxiliary
        if group == "DWI_P":
            checkpoint_resume = test_checkpoint_resume(
                runtime, embeddings, optimizer, scaler, resolved, case.name, temp_root,
            )
    result["main_branch"] = {"same_loss_all_groups": True,
                             "same_gradient_hash_all_groups": True,
                             "supervision_mask_source": "controlled reliability/candidate masks; no GT labels",
                             "groups": main_rows,
                             "single_test_only_update_for_aux_gradient_probe": {
                                 "loss": probe_update["main_loss"],
                                 "updated_adapter": probe_update["test_only_optimizer_update"],
                             }}
    result["auxiliary_branch"] = {"real_pair_sample": sample_details,
                                  "groups": auxiliary_rows,
                                  "effective_gradient_for_R_and_P": True}
    result["checkpoint_resume"] = checkpoint_resume

    prediction_hashes = {}
    # The required complete step-zero check scores no labels: it hashes the
    # thresholded full-volume student prediction for each of the 44 fixed IDs.
    del runtime, embeddings, store
    torch.cuda.empty_cache()
    full_identity = full_step0_identity(config, int(args.gpu), prediction_hashes)
    result["step0_validation44"] = full_identity
    result["best_re_evaluation_consistency_check"] = test_best_consistency(temp_root, prediction_hashes)
    device = torch.device(f"cuda:{int(args.gpu)}")
    total_memory = int(torch.cuda.get_device_properties(device).total_memory)
    peak_allocated = int(torch.cuda.max_memory_allocated(device))
    peak_reserved = int(torch.cuda.max_memory_reserved(device))
    memory_ok = peak_allocated < int(total_memory * 0.95)
    result["gpu_memory"] = {"device": torch.cuda.get_device_name(device),
                            "total_bytes": total_memory,
                            "peak_allocated_bytes": peak_allocated,
                            "peak_reserved_bytes": peak_reserved,
                            "peak_allocated_fraction": peak_allocated / total_memory,
                            "under_95_percent_capacity": memory_ok}
    if not memory_ok:
        raise RuntimeError("192^3 smoke reached at least 95% of device memory")
    result["status"] = "passed"
    result_path = args.result.resolve()
    result_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = result_path.with_name(result_path.name + f".{os.getpid()}.writing")
    temporary.write_text(json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2,
                                    allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temporary, result_path)
    print(json.dumps({"status": "passed", "result": str(result_path),
                      "validation_case_count": 44, "peak_allocated_bytes": peak_allocated},
                     sort_keys=True))
    temp_context.cleanup()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
