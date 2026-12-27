#!/usr/bin/env python3
"""Exercise DWI dual-LoRA routes through LocalDiceExperiment.train_iteration."""
from __future__ import annotations

import argparse
import copy
import csv
import json
import logging
import random
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts/voxtell_dual"))

from cue_sfda.dataset_io import TargetVolumeStore, load_split
from cue_sfda.engine.empty_insert_training import EMPTY_INSERT_GROUPS, EmptyInsertCache
from cue_sfda.engine.local_dice_training import LocalDiceExperiment, _CheckpointedModule
from cue_sfda.engine.otsu_ema_self_training import _restore_checkpoint
from cue_sfda.modeling import build_runtime, load_prompt_embedding
from cue_sfda.modeling.lora import (
    dual_lora_route_for_case,
    lora_state_dict,
)
from train_group import (
    read_route,
    restore_pair_resume_metadata,
    select_parameters,
    sha256,
    stamp_group_identity,
    write_latest,
)


def npz_path(cache_dir: Path, case_id: str) -> Path:
    return cache_dir / f"{case_id.removesuffix('.nii.gz')}.npz"


def effective_slicers(store: TargetVolumeStore, cache_dir: Path, case, tile_step: float,
                      minimum: int, *, require_candidate: bool = False,
                      limit: int = 2) -> tuple[torch.Tensor, list[tuple[slice, slice, slice]]] | None:
    """Select real windows admitted by the unchanged dual-group N1 mask gate."""
    with np.load(npz_path(cache_dir, case.name), allow_pickle=False) as archive:
        reliable_bg = archive["reliable_bg"].astype(bool, copy=False)
        fn = archive["fn"].astype(bool, copy=False)
        fp = archive["fp"].astype(bool, copy=False)
    volume, slicers = store.sliding_window(case, tile_step)
    selected = []
    for slicer in slicers:
        region = tuple(slicer)
        bg_count = int(reliable_bg[region].sum())
        candidate_count = int((fn[region] | fp[region]).sum())
        if (bg_count >= minimum or candidate_count > 0) and (
            not require_candidate or candidate_count > 0
        ):
            selected.append(slicer)
            if len(selected) >= int(limit):
                break
    return (volume, selected) if selected else None


def same_value(left, right) -> bool:
    if torch.is_tensor(left) and torch.is_tensor(right):
        return left.device == right.device and left.dtype == right.dtype and torch.equal(left, right)
    if isinstance(left, np.ndarray) and isinstance(right, np.ndarray):
        return np.array_equal(left, right)
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(same_value(left[key], right[key]) for key in left)
    if isinstance(left, (list, tuple)) and isinstance(right, (list, tuple)):
        return type(left) is type(right) and len(left) == len(right) and all(
            same_value(a, b) for a, b in zip(left, right, strict=True))
    return left == right


def component_gradient_delta(model, before: dict[str, torch.Tensor | None], component: str,
                             device: torch.device, scale: float) -> float:
    token = ".recovery_lora_" if component == "recovery" else ".lora_"
    squared = torch.zeros((), dtype=torch.float32, device=device)
    seen = False
    for name, parameter in model.named_parameters():
        if token not in name or parameter.grad is None:
            continue
        previous = before[name]
        delta = parameter.grad.detach().float() if previous is None else (
            parameter.grad.detach().float() - previous.to(device=device, dtype=torch.float32))
        squared += delta.square().sum()
        seen = True
    return float(torch.sqrt(squared).cpu()) / float(scale) if seen else 0.0


def checkpoint_roundtrip(experiment, checkpoint_extra: dict) -> dict:
    """Use the trainer's writer and restore path; compare full dual-LoRA state."""
    # Ensure the train sampler has a non-default position in the serialized state.
    torch.randint(0, 2**20, (1,), generator=experiment.generator)
    expected_lora = {name: value.detach().cpu().clone()
                     for name, value in lora_state_dict(experiment.model).items()}
    expected_teacher = [value.detach().cpu().clone()
                        for value in experiment.teacher.teacher_parameters]
    expected_optimizer = copy.deepcopy(experiment.optimizer.state_dict())
    expected_scheduler = copy.deepcopy(experiment.scheduler.state_dict())
    expected_scaler = copy.deepcopy(experiment.scaler.state_dict())
    expected_sampler = experiment.generator.get_state().clone()
    expected_view = experiment.views.generator.get_state().clone()
    expected_view_python = experiment.views.python_generator.getstate()
    expected_pairs = dict(experiment.paired_visit_counts)
    expected_insert_pairs = dict(experiment.empty_insert_visit_counts)
    expected_steps = int(experiment.successful_steps)

    with tempfile.TemporaryDirectory(prefix="dual-lora-training-entry-") as directory:
        path = Path(directory) / "latest.ckpt"
        write_latest(experiment, path, expected_steps,
                     {"config_hash": "training-entry-smoke", "asset_hash": "fixed-assets",
                      **checkpoint_extra})
        payload = torch.load(path, map_location="cpu", weights_only=False)
        required = {"student_lora_state", "teacher_lora_parameters", "optimizer_state",
                    "scheduler_state", "scaler_state", "rng_state", "extra"}
        if not required.issubset(payload):
            raise AssertionError(f"Trainer checkpoint missing state: {sorted(required - set(payload))}")
        if not any("recovery_lora_" in name for name in payload["student_lora_state"]):
            raise AssertionError("Trainer checkpoint omitted Recovery LoRA weights")

        with torch.no_grad():
            for parameter in experiment.runtime.trainable_parameters:
                parameter.add_(0.25)
            for parameter in experiment.teacher.teacher_parameters:
                parameter.add_(0.5)
            for state in experiment.optimizer.state.values():
                for value in state.values():
                    if torch.is_tensor(value):
                        value.zero_()
        experiment.generator.manual_seed(999)
        experiment.views.generator.manual_seed(999)
        experiment.views.python_generator.seed(999)
        experiment.paired_visit_counts = {}
        experiment.empty_insert_visit_counts = {}

        restored_iteration = _restore_checkpoint(experiment, path)
        pair_resume = restore_pair_resume_metadata(experiment, payload)
        restored_lora = lora_state_dict(experiment.model)
        if restored_iteration != expected_steps:
            raise AssertionError("Trainer checkpoint restored the wrong iteration")
        if set(restored_lora) != set(expected_lora) or any(
            not torch.equal(restored_lora[name].cpu(), value) for name, value in expected_lora.items()
        ):
            raise AssertionError("Trainer checkpoint did not restore both LoRA parameter sets")
        restored_teacher = [value.detach().cpu() for value in experiment.teacher.teacher_parameters]
        if not same_value(restored_teacher, expected_teacher):
            raise AssertionError("Trainer checkpoint did not restore the dual-LoRA EMA state")
        if not same_value(experiment.optimizer.state_dict(), expected_optimizer):
            raise AssertionError("Trainer checkpoint did not restore optimizer moments")
        if not same_value(experiment.scheduler.state_dict(), expected_scheduler):
            raise AssertionError("Trainer checkpoint did not restore scheduler state")
        if not same_value(experiment.scaler.state_dict(), expected_scaler):
            raise AssertionError("Trainer checkpoint did not restore AMP scaler state")
        if not torch.equal(experiment.generator.get_state(), expected_sampler):
            raise AssertionError("Trainer checkpoint did not restore the case sampler state")
        if not torch.equal(experiment.views.generator.get_state(), expected_view):
            raise AssertionError("Trainer checkpoint did not restore augmentation RNG state")
        if experiment.views.python_generator.getstate() != expected_view_python:
            raise AssertionError("Trainer checkpoint did not restore Python augmentation RNG state")
        rng = payload["rng_state"]
        if random.getstate() != rng["python"]:
            raise AssertionError("Trainer checkpoint did not restore Python sampler RNG state")
        if not same_value(np.random.get_state(), rng["numpy"]):
            raise AssertionError("Trainer checkpoint did not restore NumPy sampler RNG state")
        if not torch.equal(torch.get_rng_state(), rng["torch"]):
            raise AssertionError("Trainer checkpoint did not restore CPU torch RNG state")
        if not same_value(torch.cuda.get_rng_state_all(), rng["cuda"]):
            raise AssertionError("Trainer checkpoint did not restore CUDA RNG state")
        if experiment.teacher.update_count != int(payload["ema_update_count"]):
            raise AssertionError("Trainer checkpoint did not restore the EMA update counter")
        if experiment.paired_visit_counts != expected_pairs or pair_resume["paired_visit_counts"] != expected_pairs:
            raise AssertionError("Trainer checkpoint did not restore P pair rotation state")
        if (experiment.empty_insert_visit_counts != expected_insert_pairs or
                pair_resume["empty_insert_visit_counts"] != expected_insert_pairs):
            raise AssertionError("Trainer checkpoint did not restore empty-insert pair rotation state")
        return {"status": "passed", "iteration": restored_iteration,
                "lora_parameter_count": len(expected_lora),
                "ema_parameter_count": len(expected_teacher),
                "optimizer_state_entries": len(expected_optimizer["state"]),
                "scheduler_and_scaler_restored": True,
                "case_sampler_view_and_global_rng_restored": True,
                "ema_update_count": int(experiment.teacher.update_count),
                "paired_visit_counts": expected_pairs,
                "empty_insert_visit_counts": expected_insert_pairs}


def run_group(config: dict, group: str, output_path: Path, device: torch.device) -> dict:
    seed = int(config["experiment"]["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    prompts = list(config["prompts"]["hcc"])
    prompt_cache = output_path.parent / "training_entry_prompt_cache"
    group_config = stamp_group_identity(copy.deepcopy(config), group)
    group_config["experiment"]["output_dir"] = str(output_path.parent / f"localdice-{group}")
    group_config["experiment"]["gpu_id"] = int(device.index or 0)
    group_config["model"].update({
        "prompt": prompts[0],
        "lora_rank": int(config["model"]["rank"]),
        "lora_alpha": float(config["model"]["alpha"]),
        "lora_dropout": float(config["model"]["dropout"]),
        "lora_linear_targets": ["text_projection", "final_mask_projection"],
    })
    for prompt in prompts:
        load_prompt_embedding(group_config, prompt, prompt_cache, device)
    runtime = build_runtime(group_config, prompt_cache)
    runtime._rank = int(config["model"]["rank"])
    runtime._alpha = float(config["model"]["alpha"])
    select_parameters(runtime, group)
    decoder = runtime.model.source_model.decoder
    decoder.stages = torch.nn.ModuleList(_CheckpointedModule(module) for module in decoder.stages)
    decoder.transpconvs = torch.nn.ModuleList(_CheckpointedModule(module) for module in decoder.transpconvs)

    raw_root = Path(config["assets"]["raw_supervision_dir"]).expanduser().resolve()
    raw_manifest = json.loads((raw_root / "manifest.json").read_text(encoding="utf-8"))
    train_cases, _validation_cases = load_split(config["data"]["image_dir"], config["data"]["split_json"])
    route, quality = read_route(raw_root / "case_route.csv", train_cases)
    empty_case_ids = set()
    if group in EMPTY_INSERT_GROUPS:
        with (raw_root / "case_route.csv").open("r", newline="", encoding="utf-8") as stream:
            empty_case_ids = {row["case_id"] for row in csv.DictReader(stream)
                              if row.get("split") == "train" and
                              int(row.get("empty_prediction", "-1")) == 1}
        if len(empty_case_ids) != 20:
            raise AssertionError(f"New Insert/Swap route must have 20 raw-empty cases; got {len(empty_case_ids)}")
        insert_dir = Path(config["empty_insert"]["cache_dir"]).expanduser()
        if not insert_dir.is_absolute():
            insert_dir = ROOT / insert_dir
        insert_dir = insert_dir.resolve()
        pair_manifest_path = Path(config["paired_training"]["cache_dir"]).expanduser().resolve() / "manifest.json"
        insert_cache = EmptyInsertCache(
            insert_dir, pair_manifest_sha256=sha256(pair_manifest_path),
            source_model_identity=raw_manifest["source_model_identity"],
            split_sha256=sha256(Path(config["data"]["split_json"]).expanduser().resolve()),
            prompts=prompts, expected_empty_cases=empty_case_ids,
        )
        group_config["paired_training_manifest_sha256"] = sha256(pair_manifest_path)
        group_config["local_dice"]["raw_empty_prediction_case_ids"] = sorted(empty_case_ids)
        group_config["empty_insert_training"] = {
            "cache_dir": str(insert_dir), "manifest_sha256": insert_cache.asset_hash,
        }
    group_config["local_dice"].update({
        "night_variant": group,
        "cache_dir": str(raw_root / "supervision"),
        "view_cache_dir": str(Path(config["assets"]["raw_train_views"]).expanduser().resolve() / "probabilities"),
        "prompt_cache_dir": str(prompt_cache),
        "quality_q_by_case": quality,
        "raw_model_identity": raw_manifest["source_model_identity"],
        "split_sha256": sha256(Path(config["data"]["split_json"]).expanduser().resolve()),
    })
    group_config["paired_training"]["cache_dir"] = str(
        Path(config["paired_training"]["cache_dir"]).expanduser().resolve())
    logger = logging.getLogger(f"dual-lora-entry-{group}")
    logger.handlers.clear()
    logger.addHandler(logging.NullHandler())
    experiment = LocalDiceExperiment(
        group_config, runtime, train_cases, logger,
        group_config["local_dice"]["cache_dir"], prompts, "N1",
    )
    experiment.route_by_case = route
    experiment.quality_q_by_case = quality
    if experiment.night_variant != group or experiment.config.get("group") != group:
        raise AssertionError("Formal LocalDiceExperiment received inconsistent group identity")

    high_cases = [case for case in train_cases if route[case.name] == "high" and
                  (group not in EMPTY_INSERT_GROUPS or case.name not in empty_case_ids)]
    low_cases = [case for case in train_cases if route[case.name] == "low" and
                 (group not in EMPTY_INSERT_GROUPS or case.name not in empty_case_ids)]
    high_case = None
    high_slicer = None
    for candidate in high_cases:
        if experiment.paired_cache.samples(candidate.name):
            continue
        found = effective_slicers(experiment.store, Path(experiment.cache_dir), candidate,
                                  experiment.tile_step_size,
                                  int(group_config["method"].get("min_pseudo_foreground_voxels", 8)),
                                  require_candidate=True, limit=2)
        if found is not None and len(found[1]) >= 2:
            _volume, high_slicer = found
            high_case = candidate
            break
    if high_case is None:
        raise RuntimeError("Could not find a high-quality no-pair case with a legal cached N1 window")
    low_case = None
    low_slicer = None
    for candidate in low_cases:
        found = effective_slicers(experiment.store, Path(experiment.cache_dir), candidate,
                                  experiment.tile_step_size,
                                  int(group_config["method"].get("min_pseudo_foreground_voxels", 8)),
                                  require_candidate=True, limit=2)
        if found is not None:
            low_case, low_slicer = candidate, found[1]
            break
    if low_case is None:
        raise RuntimeError("Could not find a low-quality case with a legal cached N1 window")

    paired_case = None
    paired_slicer = None
    paired_sample = None
    pair_manifest = experiment.paired_cache.manifest
    for case_id, info in pair_manifest["cases"].items():
        if int(info.get("sample_count", 0)) < 1 or route.get(case_id) != "high":
            continue
        case = next((item for item in high_cases if item.name == case_id), None)
        if case is None:
            continue
        samples = experiment.paired_cache.samples(case.name)
        if not samples:
            continue
        sample = samples[0]
        volume, slicers = experiment.store.sliding_window(case, experiment.tile_step_size)
        expected = tuple((int(start), int(stop)) for start, stop in sample.window)
        slicer = next((candidate for candidate in slicers if tuple(
            (int(axis.start), int(axis.stop)) for axis in candidate) == expected), None)
        if slicer is None:
            continue
        with np.load(npz_path(Path(experiment.cache_dir), case.name), allow_pickle=False) as archive:
            bg_count = int(archive["reliable_bg"][tuple(slicer)].sum())
            candidate_count = int((archive["fn"][tuple(slicer)].astype(bool) |
                                   archive["fp"][tuple(slicer)].astype(bool)).sum())
        if bg_count < int(group_config["method"].get("min_pseudo_foreground_voxels", 8)) and not candidate_count:
            continue
        paired_case, paired_slicer, paired_sample = case, slicer, sample
        break
    if paired_case is None or paired_sample is None or paired_slicer is None:
        raise RuntimeError("Could not find a P pair case whose cached window also admits N1")

    store_sliding_window = experiment.store.sliding_window

    def install_window(case, selected):
        def one_window(requested_case, tile_step):
            volume, windows = store_sliding_window(requested_case, tile_step)
            chosen = selected if requested_case.name == case.name else [windows[0]]
            if not isinstance(chosen, list):
                chosen = [chosen]
            return volume, chosen
        experiment.store.sliding_window = one_window

    records = {}
    pair_gradient_delta = None
    cases_to_run = (("high_real", high_case, high_slicer, False),
                    ("low_real", low_case, low_slicer, False),
                    ("high_real_with_p_pair", paired_case, paired_slicer, True))
    torch.cuda.reset_peak_memory_stats(device)
    for case_index, (label, case, slicer, has_pair) in enumerate(cases_to_run):
        partner = next(item for item in train_cases if item.name != case.name)
        install_window(case, slicer)
        arrays = experiment._cache(case)
        if (arrays["image_views"].shape[0] != 10 or
                arrays["frozen_prompt_views"].shape[0] != 4):
            raise AssertionError("Dual-LoRA training did not load the frozen 10-image/4-prompt cache")
        train_prompt_before = experiment.student_prompt_forwards
        teacher_prompt_before = experiment.teacher_prompt_forwards
        experiment.set_training_step(case_index)
        if has_pair:
            original_pair_update = experiment._backward_paired_auxiliary

            def instrumented_pair_update(pair_case, volume, slicers, normalization_count):
                before = {name: (parameter.grad.detach().clone() if parameter.grad is not None else None)
                          for name, parameter in experiment.model.named_parameters()}
                result = original_pair_update(pair_case, volume, slicers, normalization_count)
                pair_gradient_delta = {
                    component: component_gradient_delta(
                        experiment.model, before, component, device,
                        experiment.scaler.get_scale())
                    for component in ("base", "recovery")
                }
                instrumented_pair_update.last_gradient_delta = pair_gradient_delta
                return result

            instrumented_pair_update.last_gradient_delta = None
            experiment._backward_paired_auxiliary = instrumented_pair_update
        record = experiment.train_iteration(case, partner)
        if group in EMPTY_INSERT_GROUPS and record["empty_insert_auxiliary"] is not None:
            raise AssertionError("A raw-nonempty case incorrectly received the new insert auxiliary")
        if record["optimizer_step_executed"] != 1:
            raise AssertionError(f"{label} did not execute an optimizer step: {record}")
        if int(record["student_prompt_forwards"]) - train_prompt_before < 4:
            raise AssertionError(f"{label} bypassed the four-prompt N1 student loss")
        # The teacher runs once per prompt for each visited window, before masking.
        expected_teacher = len(prompts) * int(record["window_count"])
        if int(record["teacher_prompt_forwards"]) - teacher_prompt_before != expected_teacher:
            raise AssertionError(f"{label} expected {expected_teacher} teacher prompt forwards")
        branch = route[case.name]
        if label == "high_real":
            if branch != "high" or record["base_recovery_gradient_norms"]["base"] <= 0 or \
                    record["base_recovery_gradient_norms"]["recovery"] != 0 or \
                    record["base_recovery_update_l2"]["base"] <= 0 or \
                    record["base_recovery_update_l2"]["recovery"] != 0:
                raise AssertionError("High-quality real case did not update Base only")
        elif label == "low_real":
            if branch != "low":
                raise AssertionError("Low-quality test case does not use the frozen low route")
            expected_recovery_only = group == "DWI_P_Isolate"
            base_grad = float(record["base_recovery_gradient_norms"]["base"] or 0.0)
            recovery_grad = float(record["base_recovery_gradient_norms"]["recovery"] or 0.0)
            base_delta = float(record["base_recovery_update_l2"]["base"] or 0.0)
            recovery_delta = float(record["base_recovery_update_l2"]["recovery"] or 0.0)
            if recovery_grad <= 0 or recovery_delta <= 0 or (base_grad == 0) != expected_recovery_only or \
                    (base_delta == 0) != expected_recovery_only or float(record["loss_low"]) <= 0:
                raise AssertionError(f"{group} low-quality gradient/update route failed")
        else:
            pair = record["paired_auxiliary"]
            pair_gradient_delta = instrumented_pair_update.last_gradient_delta
            if pair is None or pair_gradient_delta is None or \
                    pair_gradient_delta["base"] != 0 or pair_gradient_delta["recovery"] <= 0:
                raise AssertionError("P auxiliary task did not add Recovery-only gradients")
            if pair["sample_id"] != paired_sample.sample_id:
                raise AssertionError("Formal P auxiliary task selected a different cached sample")
            experiment._backward_paired_auxiliary = original_pair_update
        records[label] = {
            "case_id": case.name,
            "frozen_quality_route": branch,
            "student_prompt_forwards": int(record["student_prompt_forwards"]) - train_prompt_before,
            "teacher_prompt_forwards": int(record["teacher_prompt_forwards"]) - teacher_prompt_before,
            "loss_high": float(record["loss_high"]),
            "loss_low": float(record["loss_low"]),
            "loss_total": float(record["loss_total"]),
            "effective_patches": int(record["effective_patches"]),
            "optimizer_step_executed": int(record["optimizer_step_executed"]),
            "gradient_norms": record["base_recovery_gradient_norms"],
            "gradient_present": record["base_recovery_gradient_present"],
            "parameter_update_l2": record["base_recovery_update_l2"],
            "paired_auxiliary": record["paired_auxiliary"],
            "paired_gradient_delta_norms": pair_gradient_delta if has_pair else None,
            "window_count": len(slicer) if isinstance(slicer, list) else 1,
        }
        if not np.isfinite([records[label]["loss_high"], records[label]["loss_low"],
                            records[label]["loss_total"]]).all():
            raise FloatingPointError(f"Non-finite four-prompt N1 loss for {label}")

    # Release the single-case override before finding the next case's cached window.
    experiment.store.sliding_window = store_sliding_window
    if len(high_slicer) < 2 or records["high_real"]["effective_patches"] < 2:
        raise AssertionError("Training-entry smoke did not backpropagate across two real 192^3 windows")
    if group in EMPTY_INSERT_GROUPS:
        empty_case, empty_sample, empty_slicer = None, None, None
        by_name = {case.name: case for case in train_cases}
        for case_id in sorted(empty_case_ids):
            sample = experiment.empty_insert_cache.sample(case_id)
            case = by_name.get(case_id)
            if sample is None or case is None:
                continue
            _volume, windows = experiment.store.sliding_window(case, experiment.tile_step_size)
            expected = tuple((int(start), int(stop)) for start, stop in sample.window)
            selected = next((candidate for candidate in windows if tuple(
                (int(axis.start), int(axis.stop)) for axis in candidate) == expected), None)
            if selected is not None:
                empty_case, empty_sample, empty_slicer = case, sample, selected
                break
        if empty_case is None or empty_sample is None or empty_slicer is None:
            raise RuntimeError("No legal cached empty-insert pair maps to an exact training window")
        install_window(empty_case, empty_slicer)
        experiment.set_training_step(len(cases_to_run))
        empty_record = experiment.train_iteration(empty_case, next(
            item for item in train_cases if item.name != empty_case.name))
        insert_aux = empty_record["empty_insert_auxiliary"]
        diagnostics = empty_record["empty_insert_gradient_diagnostics"]
        if (insert_aux is None or diagnostics is None or
                int(empty_record["optimizer_step_executed"]) != 1 or
                diagnostics["new_insert_preclip_normalized"]["base"] != 0 or
                diagnostics["main_preclip_normalized"]["base"] <= 0 or
                diagnostics["new_insert_preclip_normalized"]["recovery"] <= 0 or
                insert_aux["control_policy"] != ("y0_at_both_positions" if group == "DWI_Split_Insert"
                                                    else "opposite_weak_image_at_current_core") or
                experiment.empty_insert_visit_counts.get(empty_case.name) != 1):
            raise AssertionError("Empty-insert backward, control policy, Base main gradient, or rotation failed")
        records["raw_empty_insert_auxiliary"] = {
            "case_id": empty_case.name, "sample_id": empty_sample.sample_id,
            "control_policy": insert_aux["control_policy"],
            "insert_gradient_diagnostics": diagnostics,
            "base_main_gradient_retained": True,
            "empty_insert_visit_count": experiment.empty_insert_visit_counts[empty_case.name],
            "optimizer_step_executed": int(empty_record["optimizer_step_executed"]),
        }

    experiment.teacher.update()
    checkpoint_result = checkpoint_roundtrip(
        experiment, {"config_hash": "training-entry-smoke", "asset_hash": sha256(raw_root / "manifest.json")}
    )
    peak_allocated = int(torch.cuda.max_memory_allocated(device))
    peak_reserved = int(torch.cuda.max_memory_reserved(device))
    if peak_allocated > 10_750 * 1024 * 1024:
        raise RuntimeError(f"Formal N1 training exceeded the 2080Ti memory budget: {peak_allocated} bytes")
    group_result = {
        "group": group,
        "experiment_group": experiment.config["group"],
        "local_dice_variant": experiment.night_variant,
        "cases": records,
        "checkpoint_roundtrip": checkpoint_result,
        "peak_allocated_bytes": peak_allocated,
        "peak_reserved_bytes": peak_reserved,
        "trainable_parameter_count": len(runtime.trainable_parameters),
        "ema_parameter_count": len(experiment.teacher.teacher_parameters),
        "amp_enabled": bool(experiment.amp_enabled),
        "gradient_checkpointing": True,
        "paired_cache_sample_id": paired_sample.sample_id,
    }
    del experiment, runtime
    torch.cuda.empty_cache()
    return group_result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "configs/voxtell_dual/dwi_dual_lora.yaml")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--groups", nargs="+", choices=(
        "DWI_P_Split", "DWI_P_Isolate", "DWI_Split_Insert", "DWI_Split_Swap"))
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("Formal dual-LoRA training-entry smoke requires CUDA")
    torch.cuda.set_device(int(args.gpu))
    device = torch.device("cuda", int(args.gpu))
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if tuple(int(value) for value in config["data"]["patch_size"]) != (192, 192, 192):
        raise ValueError("Formal DWI entry smoke requires the original 192^3 patch geometry")
    if args.output is None:
        if "empty_insert" in config:
            args.output = ROOT / "outputs/voxtell_dwi_empty_insert_20261227/preflight/empty_insert_training_entry_smoke.json"
        else:
            args.output = ROOT / "outputs/voxtell_dwi_dual_lora_20261227/preflight/dual_lora_training_entry_smoke.json"
    args.output = args.output.resolve()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    groups_to_run = args.groups or (("DWI_Split_Insert", "DWI_Split_Swap") if "empty_insert" in config else (
        "DWI_P_Split", "DWI_P_Isolate"))
    groups = {
        group: run_group(config, group, args.output, device)
        for group in groups_to_run
    }
    result = {
        "schema": "cue-sfda-dual-lora-formal-training-entry-smoke-v1",
        "status": "passed",
        "device": torch.cuda.get_device_name(device),
        "patch_shape": list(config["data"]["patch_size"]),
        "n1_supervision": "formal LocalDiceExperiment.train_iteration with all four frozen prompts",
        "groups": groups,
    }
    temporary = args.output.with_name(args.output.name + f".{__import__('os').getpid()}.writing")
    temporary.write_text(json.dumps(result, ensure_ascii=False, sort_keys=True,
                                    indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(args.output)
    print(json.dumps({"status": result["status"], "device": result["device"],
                      "output": str(args.output),
                      "peak_allocated_bytes": {group: row["peak_allocated_bytes"]
                                               for group, row in groups.items()}}, sort_keys=True))


if __name__ == "__main__":
    main()
