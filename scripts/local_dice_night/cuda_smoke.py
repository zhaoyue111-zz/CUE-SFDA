#!/usr/bin/env python3
"""Bounded real-case CUDA dispatch, save/restore and second-update smoke."""
from __future__ import annotations

import importlib.util
import hashlib
import json
import logging
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
REPORT = ROOT / "analysis/local_dice_night_20261220/cuda_smoke_report.json"


def load_entry():
    spec = importlib.util.spec_from_file_location("lab_local_dice_train", ROOT / "lab_local_dice_train.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def same_nested(a, b):
    import numpy as np
    import torch
    if isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor):
        return torch.equal(a.cpu(), b.cpu())
    if isinstance(a, np.ndarray) and isinstance(b, np.ndarray):
        return np.array_equal(a, b)
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(same_nested(a[k], b[k]) for k in a)
    if isinstance(a, (tuple, list)) and isinstance(b, (tuple, list)):
        return len(a) == len(b) and all(same_nested(x, y) for x, y in zip(a, b, strict=True))
    try:
        return bool(a == b)
    except Exception:
        return False


def capture_rng(experiment):
    import random
    import numpy as np
    import torch
    return {
        "sampler": experiment.generator.get_state(),
        "view": experiment.views.generator.get_state(),
        "view_python": experiment.views.python_generator.getstate(),
        "prompt": experiment.prompt_generator.get_state(),
        "reference": experiment.reference_generator.get_state(),
        "style": experiment.style_generator.get_state(),
        "region": None,
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }


def parameter_snapshot(model):
    return {key: value.detach().cpu().clone() for key, value in model.state_dict().items()
            if "lora" in key.lower()}


def changed(before, after):
    import torch
    return any(not torch.equal(before[key], after[key].detach().cpu()) for key in before)


def bind_one_real_patch(experiment, case, partner):
    """Choose the first label-free cached-support patch; never rank by loss/gradient."""
    import numpy as np
    import torch
    original = experiment.store.sliding_window
    volume, slicers = original(case, experiment.tile_step_size)
    partner_volume, partner_slicers = original(partner, experiment.tile_step_size)
    arrays = experiment._cache(case)
    variant = experiment.night_variant
    peer_support_views = None
    if variant in {"P0_cross_prompt_uniform", "P1_cross_prompt_hierarchical"}:
        cache_path = experiment.cache_dir / f"{case.name.removesuffix('.nii.gz')}.npz"
        with np.load(cache_path, allow_pickle=False) as archive:
            peer_support_views = archive["prompt_views"].astype(np.float32, copy=False)
    cross_support_masks = []
    if peer_support_views is not None:
        for student_prompt in (0, 1):
            other_prompts = np.concatenate((peer_support_views[:student_prompt],
                                            peer_support_views[student_prompt + 1:]), axis=0)
            peer_fg = np.count_nonzero(other_prompts >= 0.5, axis=0) >= 2
            peer_bg = np.count_nonzero(other_prompts < 0.5, axis=0) >= 2
            cross_support_masks.append(
                ((arrays["fn"] > 0) & peer_fg) | ((arrays["fp"] > 0) & peer_bg)
            )
    ranked = []
    for index, slicer in enumerate(slicers):
        candidate_count = sum(
            int(np.count_nonzero(arrays[key][slicer])) for key in ("fn", "fp")
        )
        foreground_count = int(np.count_nonzero(arrays["reliable_fg"][slicer]))
        region_count = 0
        cross_support_count = 0
        if cross_support_masks:
            cross_support_count = min(
                int(np.count_nonzero(mask[slicer])) for mask in cross_support_masks
            )
        if variant in {"O0_region_pixel", "O1_region_hierarchical"}:
            valid = arrays["valid"][slicer].astype(bool, copy=False)
            uncertain = valid & ~arrays["reliable"][slicer].astype(bool, copy=False)
            region_ids = arrays["region_ids"][slicer]
            region_count = sum(
                int(np.count_nonzero((region_ids == region_id) & uncertain))
                for region_id in arrays["supported_region_ids"]
            )
        if variant in {"O0_region_pixel", "O1_region_hierarchical"}:
            primary = region_count
            supported = region_count > 0
        elif variant in {"C0_global_style_consistency", "C1_protected_context"}:
            primary = candidate_count
            supported = candidate_count > 0 and foreground_count == 0
        elif variant in {"P0_cross_prompt_uniform", "P1_cross_prompt_hierarchical"}:
            primary = foreground_count
            supported = cross_support_count > 0 and foreground_count >= 8
        else:
            primary = max(foreground_count, candidate_count)
            supported = foreground_count >= 8 or candidate_count > 0
        ranked.append(((int(supported), primary, foreground_count, candidate_count, -index),
                       index, candidate_count, foreground_count, region_count, cross_support_count))
    best = next((item for item in ranked if item[0][0]), None)
    if best is None:
        best = max(ranked, key=lambda item: item[0])
    if best[0][0] == 0:
        raise RuntimeError(
            f"{variant} has no one-patch smoke case with its required cached support: "
            f"{[(row[2], row[3], row[4], row[5]) for row in ranked]}"
        )
    selected = slicers[best[1]]

    def bounded(record, step_size):
        loaded_volume, loaded_slicers = original(record, step_size)
        if record.name == case.name:
            return loaded_volume, [selected]
        if record.name == partner.name:
            return loaded_volume, [partner_slicers[0]]
        return loaded_volume, loaded_slicers

    experiment.store.sliding_window = bounded
    return {
        "patch_index": int(best[1]),
        "patch_slicer": [[int(axis.start), int(axis.stop)] for axis in selected],
        "candidate_voxels": int(best[2]),
        "reliable_foreground_voxels": int(best[3]),
        "supported_region_uncertain_voxels": int(best[4]),
        "supported_cross_prompt_voxels": int(best[5]),
        "selection_rule": "first patch in sliding-window order with the required cached mechanism support",
        "case_volume_shape": list(volume.shape),
        "partner_volume_shape": list(partner_volume.shape),
    }


def main():
    import torch
    from cue_sfda.data import load_split
    from cue_sfda.engine.local_dice_training import (
        LocalDiceExperiment, finish_local_dice_optimizer_step,
    )
    from cue_sfda.engine.otsu_ema_self_training import _restore_checkpoint
    from cue_sfda.modeling import build_runtime, load_prompt_embedding
    from cue_sfda.modeling.lora import load_lora_state_dict, lora_state_dict
    from cue_sfda.utils import seed_everything

    physical = os.environ.get("CUE_SFDA_PHYSICAL_GPU", "0")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != physical:
        raise RuntimeError("CUDA_VISIBLE_DEVICES and CUE_SFDA_PHYSICAL_GPU differ")
    module = load_entry()
    base = module._read_yaml(ROOT / "configs/local_dice_night/base.yaml")
    train_cases, _ = load_split(base["data"]["image_dir"], base["data"]["split_json"])
    shared_dir = Path(base["local_dice"]["shared_cache"])
    configs = {name: module.make_config(name, ROOT / "outputs/local_dice_night_20261220/.smoke" / name,
                                        physical, train_cases, shared_dir)
               for name in sorted(module.SUPPORTED)}
    _, validation_cases, source_hash = module.preflight(configs["B0_control"], check_cuda=True)
    baseline_metrics, _ = module.reuse_wbest_initial_metrics(configs["B0_control"], validation_cases)
    seed_everything(42)
    smoke_root = Path(tempfile.mkdtemp(prefix="cue-sfda-local-dice-smoke-"))
    logger = logging.getLogger("local_dice_cuda_smoke")
    logger.handlers.clear()
    logger.addHandler(logging.NullHandler())
    started = time.monotonic()
    results = []
    success = False
    try:
        runtime = build_runtime(configs["B0_control"], smoke_root / "prompt_cache")
        wbest_payload = torch.load(Path(base["local_dice"]["wbest_path"]),
                                   map_location="cpu", weights_only=False)
        load_lora_state_dict(runtime.model, wbest_payload["student_lora_state"])
        embeddings = [runtime.embedding]
        for prompt in module.PROMPTS[1:]:
            embeddings.append(load_prompt_embedding(configs["B0_control"], prompt,
                                                    smoke_root / "prompt_cache", runtime.device))
        case_name = "0000155006.nii.gz"
        case_by_name = {case.name: case for case in train_cases}
        if case_name not in case_by_name:
            raise ValueError(f"Required label-free smoke case is not in Train101: {case_name}")
        case = case_by_name[case_name]
        partner = next(item for item in train_cases if item.name != case.name)
        from cue_sfda.engine.hierarchical_sampling import sample_primary_case
        overflow_parameter = torch.nn.Parameter(torch.tensor(1.0, device="cuda"))
        overflow_optimizer = torch.optim.AdamW([overflow_parameter], lr=1e-2)
        overflow_scheduler = torch.optim.lr_scheduler.LambdaLR(overflow_optimizer, lambda _: 1.0)
        overflow_scaler = torch.amp.GradScaler("cuda", enabled=True, init_scale=128.0)
        overflow_scaler.scale(overflow_parameter.square()).backward()
        overflow_parameter.grad.fill_(float("inf"))
        overflow_scaler.unscale_(overflow_optimizer)
        old_parameter = overflow_parameter.detach().clone()
        old_scale = overflow_scaler.get_scale()
        old_scheduler_epoch = overflow_scheduler.last_epoch
        did_step, _, overflow = finish_local_dice_optimizer_step(
            overflow_scaler, overflow_optimizer, [overflow_parameter], 1, 1.0
        )
        if (not overflow or did_step or overflow_scaler.get_scale() >= old_scale or
                not torch.equal(overflow_parameter.detach(), old_parameter) or
                overflow_optimizer.state or overflow_scheduler.last_epoch != old_scheduler_epoch):
            raise RuntimeError("CUDA GradScaler overflow did not skip optimizer and back off scale")
        for variant in sorted(module.SUPPORTED):
            seed_everything(42)
            cfg = configs[variant]
            out = smoke_root / variant
            cfg["experiment"]["output_dir"] = str(out)
            cfg["night_experiment"]["smoke_only"] = True
            load_lora_state_dict(runtime.model, wbest_payload["student_lora_state"])
            exp = LocalDiceExperiment(cfg, runtime, train_cases, logger, shared_dir,
                                      module.PROMPTS, "B0")
            exp.prompt_embeddings = embeddings
            exp.variant = f"local-dice-smoke-{variant}"
            exp.set_training_step(0)
            if variant.startswith("C"):
                smoke_case = None
                patch_details = None
                for candidate_case in train_cases:
                    candidate_partner = next(item for item in train_cases if item.name != candidate_case.name)
                    try:
                        candidate_patch = bind_one_real_patch(exp, candidate_case, candidate_partner)
                    except RuntimeError:
                        continue
                    smoke_case, partner, patch_details = candidate_case, candidate_partner, candidate_patch
                    break
                if smoke_case is None:
                    raise RuntimeError(f"No no-reliable-foreground candidate patch found for {variant}")
                case = smoke_case
            else:
                patch_details = bind_one_real_patch(exp, case, partner)
            checkpoint = out / "latest.ckpt"
            extra = {"variant": variant, "initialization_hash": source_hash,
                     "run_config_sha256": cfg["night_experiment"]["run_config_sha256"],
                     "best_iteration": 0, "validation_step": 0,
                     "best_validation_Dice": baseline_metrics["Dice"], "stale_validations": 0,
                     "teacher_prompt_forwards": 0, "student_prompt_forwards": 0,
                     "amp_overflow_count": 0, "amp_overflow_streak": 0}
            exp.save_checkpoint(checkpoint, 0, extra)
            saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
            # One update from the initial checkpoint, then restore and repeat
            # that same next-step draw and update. Total per arm is two update
            # attempts, while both execution paths cover the actual dispatch.
            def run_next(experiment, trace_view):
                selected_case, group = sample_primary_case(
                    train_cases, cfg["local_dice"]["case_routes"], experiment.generator,
                    mode="quality_guided", high_probability=0.75,
                )
                selected_partner = train_cases[int(torch.randint(
                    len(train_cases), (1,), generator=experiment.generator
                ).item())]
                view_hashes = []
                original_base_view = experiment._base_view

                def traced_base_view(*args, **kwargs):
                    view = original_base_view(*args, **kwargs)
                    view_hashes.append(hashlib.sha256(
                        view.image.detach().cpu().contiguous().numpy().tobytes()
                    ).hexdigest())
                    return view

                if trace_view:
                    experiment._base_view = traced_base_view
                experiment.set_training_step(0)
                metrics = experiment.train_iteration(case, partner)
                experiment._base_view = original_base_view
                return selected_case, selected_partner, group, metrics, view_hashes

            next_a = run_next(exp, True)
            torch.cuda.synchronize()
            first = next_a[3]
            if first["effective_patches"] != 1:
                raise RuntimeError(f"{variant} did not execute its selected supported patch: {first}")
            if first["gradient_norm"] is not None and not torch.isfinite(torch.tensor(float(first["gradient_norm"]))):
                raise FloatingPointError(f"{variant} produced a non-finite gradient norm")
            if variant == "I1_interval" and float(first["loss_low"]) < 0:
                raise RuntimeError("I1 interval loss unexpectedly became negative")
            if variant.startswith("P") and (first["teacher_prompt_forwards"] <= 0 or
                                              first["student_prompt_forwards"] <= 0 or
                                              first["cross_prompt_supported_voxels"] <= 0):
                raise RuntimeError(f"{variant} leave-one-prompt-out dispatch did not run")
            if variant.startswith("O") and first["region_supervision_calls"] <= 0:
                raise RuntimeError(f"{variant} did not call supported 3D region supervision")
            if variant.startswith("C") and not (
                patch_details["candidate_voxels"] > 0 and
                patch_details["reliable_foreground_voxels"] == 0 and
                first["candidate_only_effective_patches"] == 1 and
                first["style_forward_count"] == 0
            ):
                raise RuntimeError(f"{variant} no-reliable-foreground candidate path did not run: {first}")
            state_a = {
                "parameters": parameter_snapshot(runtime.model),
                "optimizer": exp.optimizer.state_dict(),
                "scheduler": exp.scheduler.state_dict(),
                "ema": exp.teacher.state_dict(),
                "scaler": exp.scaler.state_dict(),
                "rng": capture_rng(exp),
                "successful_steps": exp.successful_steps,
                "ema_updates": exp.teacher.update_count,
            }
            restored_step = _restore_checkpoint(exp, checkpoint)
            exp.teacher_prompt_forwards = 0
            exp.student_prompt_forwards = 0
            exp.amp_overflow_count = 0
            exp.amp_overflow_streak = 0
            if restored_step != 0:
                raise RuntimeError(f"{variant} restored wrong iteration: {restored_step}")
            if not same_nested(exp.teacher.state_dict(), saved["teacher_lora_parameters"]):
                raise RuntimeError(f"{variant} EMA state did not restore exactly")
            if not same_nested(lora_state_dict(runtime.model), saved["student_lora_state"]):
                raise RuntimeError(f"{variant} student LoRA state did not restore exactly")
            if not same_nested(exp.optimizer.state_dict(), saved["optimizer_state"]):
                raise RuntimeError(f"{variant} optimizer state did not restore exactly")
            if not same_nested(exp.scaler.state_dict(), saved["scaler_state"]):
                raise RuntimeError(f"{variant} scaler state did not restore exactly")
            if not same_nested(exp.scheduler.state_dict(), saved["scheduler_state"]):
                raise RuntimeError(f"{variant} learning-rate scheduler did not restore exactly")
            if any(abs(float(group["lr"]) - float(cfg["train"]["learning_rate"])) > 1e-15
                   for group in exp.optimizer.param_groups):
                raise RuntimeError(f"{variant} constant learning rate changed during restore")
            if not same_nested(capture_rng(exp), saved["rng_state"]):
                raise RuntimeError(f"{variant} full RNG state did not restore exactly")
            next_b = run_next(exp, True)
            torch.cuda.synchronize()
            state_b = {
                "parameters": parameter_snapshot(runtime.model),
                "optimizer": exp.optimizer.state_dict(),
                "scheduler": exp.scheduler.state_dict(),
                "ema": exp.teacher.state_dict(),
                "scaler": exp.scaler.state_dict(),
                "rng": capture_rng(exp),
                "successful_steps": exp.successful_steps,
                "ema_updates": exp.teacher.update_count,
            }
            comparable_a = {key: value for key, value in state_a.items()}
            comparable_b = {key: value for key, value in state_b.items()}
            if not same_nested(comparable_a, comparable_b):
                raise RuntimeError(f"{variant} uninterrupted and resumed next-step states differ")
            if (next_a[0].name != next_b[0].name or next_a[1].name != next_b[1].name or
                    next_a[2] != next_b[2] or next_a[4] != next_b[4] or
                    not same_nested(next_a[3], next_b[3])):
                raise RuntimeError(f"{variant} sample/partner/augmentation/metrics differ after restore")
            results.append({"variant": variant, "case_id": case.name, "partner_case_id": partner.name,
                            "first_optimizer_step": first["optimizer_step_executed"],
                            "restored_iteration": restored_step,
                            "second_optimizer_step": next_b[3]["optimizer_step_executed"],
                            "first_loss": first["loss_total"], "first_high_loss": first["loss_high"],
                            "first_low_loss": first["loss_low"], "first_style_loss": first["loss_style"],
                            "region_supervision_calls": first["region_supervision_calls"],
                            "style_forward_count": first["style_forward_count"],
                            "teacher_prompt_forwards": first["teacher_prompt_forwards"],
                            "student_prompt_forwards": first["student_prompt_forwards"],
                            "cross_prompt_supported_voxels": first["cross_prompt_supported_voxels"],
                            "patch_details": patch_details,
                            "successful_updates": exp.successful_steps,
                            "gradient_norm": first["gradient_norm"],
                            "resume_equivalence": True,
                            "next_case": next_a[0].name, "next_partner": next_a[1].name,
                            "next_view_hashes": next_a[4]})
            del exp, first, saved
            torch.cuda.empty_cache()
        success = True
        return {"status": "passed", "physical_gpu": physical, "visible_device": "cuda:0",
                "wbest_sha256": source_hash, "updates_per_variant": 2,
                "amp_overflow_control": "passed", "resume_equivalence": "passed",
                "variant_count": len(results), "elapsed_seconds": time.monotonic() - started,
                "results": results, "temporary_root": str(smoke_root)}
    except BaseException:
        report = {"status": "failed", "physical_gpu": physical, "temporary_root": str(smoke_root),
                  "traceback": traceback.format_exc(), "results": results,
                  "elapsed_seconds": time.monotonic() - started}
        REPORT.parent.mkdir(parents=True, exist_ok=True)
        module.atomic_json(REPORT, report)
        raise
    finally:
        if success:
            released = sum(path.stat().st_size for path in smoke_root.rglob("*")
                           if path.is_file() and not path.is_symlink())
            shutil.rmtree(smoke_root)
            results_report = {"status": "passed", "physical_gpu": physical,
                              "visible_device": "cuda:0", "wbest_sha256": source_hash,
                              "updates_per_variant": 2, "variant_count": len(results),
                              "amp_overflow_control": "passed", "resume_equivalence": "passed",
                              "elapsed_seconds": time.monotonic() - started,
                              "temporary_artifacts_removed_bytes": released,
                              "results": results}
            REPORT.parent.mkdir(parents=True, exist_ok=True)
            module.atomic_json(REPORT, results_report)


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, allow_nan=False), flush=True)
