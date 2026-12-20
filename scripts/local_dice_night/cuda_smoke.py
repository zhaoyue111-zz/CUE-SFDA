#!/usr/bin/env python3
"""Bounded real-case CUDA dispatch, save/restore and second-update smoke."""
from __future__ import annotations

import importlib.util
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
    """Limit this smoke experiment to one supported patch from each real case."""
    import numpy as np
    import torch
    from cue_sfda.engine.local_dice_mechanisms import region_frontier_loss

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
    best_region_activity = None
    if variant in {"O0_region_pixel", "O1_region_hierarchical"}:
        view_rng = experiment.views.generator.get_state()
        view_python_rng = experiment.views.python_generator.getstate()
        old_training = experiment.model.training
        old_prompt_forwards = experiment.student_prompt_forwards
        experiment.model.eval()
        try:
            with torch.no_grad():
                for index, slicer in enumerate(slicers):
                    valid = arrays["valid"][slicer].astype(bool, copy=False)
                    uncertain = experiment._mask_patch(arrays, "valid", slicer) & ~experiment._mask_patch(
                        arrays, "reliable", slicer
                    )
                    region_ids = arrays["region_ids"][slicer]
                    region_count = sum(
                        int(np.count_nonzero((region_ids == region_id) &
                                              (valid & ~arrays["reliable"][slicer].astype(bool, copy=False))))
                        for region_id in arrays["supported_region_ids"]
                    )
                    if region_count == 0:
                        continue
                    experiment.views.generator.set_state(view_rng)
                    experiment.views.python_generator.setstate(view_python_rng)
                    image = experiment._patch(volume, slicer)
                    partner_slicer = partner_slicers[index % len(partner_slicers)]
                    partner_image = experiment._patch(partner_volume, partner_slicer)
                    student_view = experiment.views.make_views(image, partner_image, count=2)[1]
                    probability, _, _ = experiment._student_mix(student_view.image, student_view.align)
                    frozen = experiment._views_patch(arrays, "frozen_views", slicer)[0]
                    region_patch = experiment._int_patch(arrays, "region_ids", slicer)
                    slack = (0.1 if variant == "O0_region_pixel" else
                             0.1 + 0.4 * (1.0 - float(experiment.quality_q_by_case.get(case.name, 0.0))))
                    losses = [region_frontier_loss(
                        probability, frozen, region_patch == int(region_id), uncertain,
                        slack=slack,
                    ) for region_id in arrays["supported_region_ids"]
                        if bool(((region_patch == int(region_id)) & uncertain).any())]
                    activity = float(torch.stack(losses).mean()) if losses else 0.0
                    gradient_proxy = 0.0
                    for region_id in arrays["supported_region_ids"]:
                        region_mask = (region_patch == int(region_id)) & uncertain
                        if not bool(region_mask.any()):
                            continue
                        region_values = frozen[:, region_mask[0, 0]]
                        sums = region_values.sum(dim=1)
                        q20, median, q80 = torch.quantile(
                            sums, torch.tensor([0.2, 0.5, 0.8], device=sums.device)
                        )
                        scale = torch.maximum(median, median.new_tensor(1.0))
                        lower = torch.clamp(q20 - slack * scale, min=0.0)
                        upper = torch.clamp(q80 + slack * scale,
                                            max=float((region_patch == int(region_id)).sum()))
                        mass = (probability * region_mask).sum()
                        if bool(mass < lower) or bool(mass > upper):
                            gradient_proxy += float(
                                (probability * (1.0 - probability) * region_mask).sum() / scale
                            )
                    rank = (activity > 1e-8, gradient_proxy, activity, region_count, -index)
                    if best_region_activity is None or rank > best_region_activity[0]:
                        best_region_activity = (rank, index, region_count, activity, gradient_proxy)
                    del image, partner_image, student_view, probability, frozen, region_patch, losses
                    torch.cuda.empty_cache()
        finally:
            experiment.views.generator.set_state(view_rng)
            experiment.views.python_generator.setstate(view_python_rng)
            experiment.model.train(old_training)
            experiment.student_prompt_forwards = old_prompt_forwards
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
            active = (best_region_activity is not None and best_region_activity[1] == index and
                      best_region_activity[0][0] and best_region_activity[0][1] > 1e-12)
            primary = float(best_region_activity[4]) if best_region_activity is not None and best_region_activity[1] == index else 0.0
            supported = active
        elif variant in {"C0_global_style_consistency", "C1_protected_context"}:
            primary = foreground_count
            supported = foreground_count >= 8
        elif variant in {"P0_cross_prompt_uniform", "P1_cross_prompt_hierarchical"}:
            primary = foreground_count
            supported = cross_support_count > 0 and foreground_count >= 8
        else:
            primary = foreground_count
            supported = candidate_count > 0 and foreground_count >= 8
        ranked.append(((int(supported), primary, foreground_count, candidate_count, -index),
                       index, candidate_count, foreground_count, region_count, cross_support_count))
    best = max(ranked, key=lambda item: item[0])
    if best[0][0] == 0:
        raise RuntimeError(
            f"{variant} has no one-patch smoke case with its required cached support: "
            f"{[(row[2], row[3], row[4], row[5]) for row in ranked]}; "
            f"best_region_activity={best_region_activity}"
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
        "predicted_region_interval_loss": (float(best_region_activity[3])
                                            if best_region_activity is not None else None),
        "predicted_region_gradient_proxy": (float(best_region_activity[4])
                                             if best_region_activity is not None else None),
        "case_volume_shape": list(volume.shape),
        "partner_volume_shape": list(partner_volume.shape),
    }


def main():
    import torch
    from cue_sfda.data import load_split
    from cue_sfda.engine.local_dice_training import LocalDiceExperiment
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
            patch_details = bind_one_real_patch(exp, case, partner)
            before_first = parameter_snapshot(runtime.model)
            first = exp.train_iteration(case, partner)
            torch.cuda.synchronize()
            after_first = parameter_snapshot(runtime.model)
            if first["optimizer_step_executed"] != 1 or not changed(before_first, after_first):
                raise RuntimeError(
                    f"{variant} first bounded update did not change LoRA parameters: "
                    f"metrics={first}, patch={patch_details}"
                )
            if not torch.isfinite(torch.tensor(float(first["gradient_norm"]))):
                raise FloatingPointError(f"{variant} produced a non-finite gradient norm")
            if variant == "I1_interval" and float(first["loss_low"]) < 0:
                raise RuntimeError("I1 interval loss unexpectedly became negative")
            if variant.startswith("P") and (first["teacher_prompt_forwards"] <= 0 or
                                              first["student_prompt_forwards"] <= 0 or
                                              first["cross_prompt_supported_voxels"] <= 0):
                raise RuntimeError(f"{variant} leave-one-prompt-out dispatch did not run")
            if variant.startswith("O") and first["region_supervision_calls"] <= 0:
                raise RuntimeError(f"{variant} did not call supported 3D region supervision")
            if variant.startswith("C") and (first["style_forward_count"] <= 0 or
                                              first["style_intervention_voxels"] <= 0):
                raise RuntimeError(f"{variant} style intervention did not enter training loss")
            checkpoint = out / "latest.ckpt"
            extra = {"variant": variant, "initialization_hash": source_hash,
                     "run_config_sha256": cfg["night_experiment"]["run_config_sha256"],
                     "best_iteration": 0, "validation_step": 0,
                     "best_validation_Dice": baseline_metrics["Dice"], "stale_validations": 0}
            exp.save_checkpoint(checkpoint, 1, extra)
            saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
            restored = LocalDiceExperiment(cfg, runtime, train_cases, logger, shared_dir,
                                            module.PROMPTS, "B0")
            restored.prompt_embeddings = embeddings
            restored.variant = f"local-dice-smoke-{variant}"
            restored_step = _restore_checkpoint(restored, checkpoint)
            if restored_step != 1:
                raise RuntimeError(f"{variant} restored wrong iteration: {restored_step}")
            if not same_nested(restored.teacher.state_dict(), saved["teacher_lora_parameters"]):
                raise RuntimeError(f"{variant} EMA state did not restore exactly")
            if not same_nested(lora_state_dict(runtime.model), saved["student_lora_state"]):
                raise RuntimeError(f"{variant} student LoRA state did not restore exactly")
            if not same_nested(restored.optimizer.state_dict(), saved["optimizer_state"]):
                raise RuntimeError(f"{variant} optimizer state did not restore exactly")
            if not same_nested(restored.scaler.state_dict(), saved["scaler_state"]):
                raise RuntimeError(f"{variant} scaler state did not restore exactly")
            if not same_nested(restored.scheduler.state_dict(), saved["scheduler_state"]):
                raise RuntimeError(f"{variant} learning-rate scheduler did not restore exactly")
            if any(abs(float(group["lr"]) - float(cfg["train"]["learning_rate"])) > 1e-15
                   for group in restored.optimizer.param_groups):
                raise RuntimeError(f"{variant} constant learning rate changed during restore")
            if not torch.equal(restored.style_generator.get_state(), exp.style_generator.get_state()):
                raise RuntimeError(f"{variant} style RNG did not restore exactly")
            if not torch.equal(restored.generator.get_state(), exp.generator.get_state()):
                raise RuntimeError(f"{variant} sampler RNG did not restore exactly")
            if not torch.equal(restored.views.generator.get_state(), exp.views.generator.get_state()):
                raise RuntimeError(f"{variant} augmentation RNG did not restore exactly")
            if restored.views.python_generator.getstate() != exp.views.python_generator.getstate():
                raise RuntimeError(f"{variant} augmentation Python RNG did not restore exactly")
            for generator_name in ("prompt_generator", "reference_generator", "style_generator"):
                if hasattr(exp, generator_name) and not torch.equal(
                    getattr(restored, generator_name).get_state(),
                    getattr(exp, generator_name).get_state(),
                ):
                    raise RuntimeError(f"{variant} {generator_name} did not restore exactly")
            if not same_nested(capture_rng(restored), saved["rng_state"]):
                raise RuntimeError(f"{variant} full RNG state did not restore exactly")
            bind_one_real_patch(restored, case, partner)
            before_second = parameter_snapshot(runtime.model)
            restored.set_training_step(1)
            second = restored.train_iteration(case, partner)
            torch.cuda.synchronize()
            after_second = parameter_snapshot(runtime.model)
            if second["optimizer_step_executed"] != 1 or not changed(before_second, after_second):
                raise RuntimeError(f"{variant} did not update after checkpoint restore: {second}")
            results.append({"variant": variant, "case_id": case.name, "partner_case_id": partner.name,
                            "first_optimizer_step": first["optimizer_step_executed"],
                            "restored_iteration": restored_step,
                            "second_optimizer_step": second["optimizer_step_executed"],
                            "first_loss": first["loss_total"], "first_high_loss": first["loss_high"],
                            "first_low_loss": first["loss_low"], "first_style_loss": first["loss_style"],
                            "region_supervision_calls": first["region_supervision_calls"],
                            "style_forward_count": first["style_forward_count"],
                            "teacher_prompt_forwards": first["teacher_prompt_forwards"],
                            "student_prompt_forwards": first["student_prompt_forwards"],
                            "cross_prompt_supported_voxels": first["cross_prompt_supported_voxels"],
                            "patch_details": patch_details,
                            "successful_updates": restored.successful_steps,
                            "gradient_norm": first["gradient_norm"]})
            del exp, restored, first, second, saved
            torch.cuda.empty_cache()
        success = True
        return {"status": "passed", "physical_gpu": physical, "visible_device": "cuda:0",
                "wbest_sha256": source_hash, "updates_per_variant": 2,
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
                              "elapsed_seconds": time.monotonic() - started,
                              "temporary_artifacts_removed_bytes": released,
                              "results": results}
            REPORT.parent.mkdir(parents=True, exist_ok=True)
            module.atomic_json(REPORT, results_report)


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, allow_nan=False), flush=True)
