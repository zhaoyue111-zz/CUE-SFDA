"""One isolated A1 P1/P2/P3 virtual-update probe, called only by the scheduler."""
from __future__ import annotations

import copy
import logging
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from scripts.voxtell_single_dice.gradient_conflict import (
    _atomic_json, _choose_candidate_window, _make_payload, _optimizer_hash,
    _parameter_hash, _restore_rng_state, _rng_state, _rng_states_equal,
)


def probe_regions(target, original, valid, reliable, reliable_bg):
    """Keep probability ambiguity and spatial edge as independent frozen attributes."""
    valid = valid.bool()
    foreground = original >= .5
    inside_edge = foreground & (F.max_pool3d((~foreground).float(), 3, 1, 1) > 0)
    outside_edge = ~foreground & (F.max_pool3d(foreground.float(), 3, 1, 1) > 0)
    edge = inside_edge | outside_edge
    ambiguous = (target >= .4) & (target <= .6)
    return {
        "P1": valid & reliable.bool(), "P2": valid & ambiguous, "P3": valid,
        "contour_inside": valid & inside_edge, "contour_outside": valid & outside_edge,
        "reliable_background": valid & reliable_bg.bool(),
        "ambiguous_at_edge": valid & ambiguous & edge,
        "ambiguous_away_from_edge": valid & ambiguous & ~edge,
        "confident_at_edge": valid & ~ambiguous & edge,
    }


def _vector_norm(values):
    return sum(float(value.detach().double().square().sum().cpu()) for value in values) ** .5


def _drift(before, after, regions):
    difference = (after - before).float()
    if not torch.isfinite(difference).all():
        raise FloatingPointError("Non-finite paired-probe logit drift")
    result = {}
    for name, mask in regions.items():
        values = difference[mask.bool()]
        result[name] = {
            "voxel_count": values.numel(),
            "mean_signed": float(values.mean()) if values.numel() else None,
            "mean_absolute": float(values.abs().mean()) if values.numel() else None,
            "max_absolute": float(values.abs().max()) if values.numel() else None,
        }
    return result


def run_virtual_updates(experiment, payloads, update_count=2):
    """Restore model/optimizer/scaler/buffers/RNG before every single AdamW proposal."""
    from cue_sfda.engine.local_dice_training import finish_local_dice_optimizer_step
    from cue_sfda.engine.single_dice import single_student_loss
    from cue_sfda.method.augmentations import AugmentedView

    parameters = list(experiment.runtime.trainable_parameters)
    initial = [p.detach().clone() for p in parameters]
    buffers = {name: value.detach().clone() for name, value in experiment.model.named_buffers()}
    optimizer_state = copy.deepcopy(experiment.optimizer.state_dict())
    scaler_state = copy.deepcopy(experiment.scaler.state_dict())
    rng = _rng_state(experiment)
    initial_hash = _parameter_hash(parameters)
    optimizer_hash = _optimizer_hash(experiment.optimizer)
    was_training = experiment.model.training
    context = dict(experiment.model._forward_context)

    def restore():
        with torch.no_grad():
            for p, value in zip(parameters, initial, strict=True):
                p.copy_(value)
            for name, value in experiment.model.named_buffers():
                value.copy_(buffers[name])
        experiment.optimizer.load_state_dict(copy.deepcopy(optimizer_state))
        experiment.optimizer.zero_grad(set_to_none=True)
        experiment.scaler.load_state_dict(copy.deepcopy(scaler_state))
        _restore_rng_state(experiment, rng)
        experiment.model.set_forward_context(**context)

    def logits(payload, gradient):
        view = AugmentedView(payload["image"].to(experiment.device), payload["flipped_axes"])
        valid = payload["valid"].to(experiment.device)
        experiment.model.set_forward_context(architecture_valid_mask=view.align(valid))
        if gradient:
            _, log_p, log_q = experiment._student_mix(view.image, view.align)
            return (log_p - log_q).float()
        with torch.no_grad(), experiment._autocast():
            return view.align(experiment.model(view.image, experiment.prompt_embeddings[0]).float()).cpu()

    baseline, proposals, results = [], {}, {}
    try:
        experiment.model.eval()
        baseline = [logits(payload, False) for payload in payloads]
        for region in ("P1", "P2", "P3"):
            restore()
            experiment.model.train()
            loss_values, effective, supervised_voxels = [], 0, 0
            for payload in payloads[:update_count]:
                mask = payload["regions"][region]
                supervised_voxels += int(mask.sum())
                if not bool(mask.any()):
                    continue
                current = logits(payload, True)
                loss, parts = single_student_loss(
                    current, payload["target"].to(experiment.device),
                    payload["uncertainty"].to(experiment.device),
                    mask.to(experiment.device).float(), variant="A1",
                )
                if not bool(parts["weight_sum"] > 0):
                    continue
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Non-finite {region} A1 probe loss")
                experiment.scaler.scale(loss).backward()
                effective += 1
                loss_values.append(float(loss.detach()))
                del current, loss, parts
            norm, stepped = None, False
            if effective:
                experiment.scaler.unscale_(experiment.optimizer)
                stepped, norm, _ = finish_local_dice_optimizer_step(
                    experiment.scaler, experiment.optimizer, parameters, effective,
                    float(experiment.config["train"]["max_grad_norm"]),
                )
            deltas = [p.detach().clone() - value for p, value in zip(parameters, initial, strict=True)]
            proposals[region] = deltas
            results[region] = {
                "effective_windows": effective, "supervised_voxels": supervised_voxels,
                "gradient_l2_before_clipping": norm, "optimizer_updates": int(stepped),
                "raw_update_l2": _vector_norm(deltas), "losses": loss_values,
                "initialization_sha256": initial_hash, "optimizer_initial_sha256": optimizer_hash,
            }
        common_norm = results["P3"]["raw_update_l2"]
        for region, deltas in proposals.items():
            restore()
            raw_norm = results[region]["raw_update_l2"]
            if raw_norm <= 0 or common_norm <= 0:
                results[region]["equal_norm_status"] = "not_assessable_zero_update"
                continue
            with torch.no_grad():
                for p, value, delta in zip(parameters, initial, deltas, strict=True):
                    p.copy_(value + delta * (common_norm / raw_norm))
            actual_norm = _vector_norm([p.detach() - value for p, value in zip(parameters, initial, strict=True)])
            experiment.model.eval()
            results[region].update({
                "equal_norm_status": "measured", "target_update_l2": common_norm,
                "actual_equal_update_l2": actual_norm,
                "relative_norm_error": abs(actual_norm - common_norm) / common_norm,
                "logit_drift": [{
                    "case_id": payload["case_id"],
                    "role": "update_window" if index < update_count else "other_case",
                    "regions": _drift(baseline[index], logits(payload, False), payload["regions"]),
                } for index, payload in enumerate(payloads)],
            })
    finally:
        restore()
        experiment.model.train(was_training)
    restored = (_parameter_hash(parameters) == initial_hash
                and _optimizer_hash(experiment.optimizer) == optimizer_hash
                and _rng_states_equal(rng, _rng_state(experiment))
                and all(torch.equal(value, buffers[name]) for name, value in experiment.model.named_buffers()))
    if not restored:
        raise RuntimeError("A1 paired probe failed to restore parameters, buffers, optimizer, or RNG")
    return {"status": "completed", "regions": results, "state_restored": restored,
            "update_windows": update_count, "other_case_windows": len(payloads) - update_count,
            "norm_reference": "P3 single AdamW update; no learning-rate search"}


def run_a1_paired_probe(resolved: dict, out: Path) -> dict:
    """Use a separate A1 runtime after main evaluation has released its model."""
    from cue_sfda.dataset_io import load_split
    from cue_sfda.engine.local_dice_training import LocalDiceExperiment
    from cue_sfda.modeling import build_runtime, load_prompt_embedding
    from cue_sfda.modeling.lora import load_lora_state_dict
    from scripts.voxtell_dual.train_group import read_route, select_parameters

    destination = out / "paired_probe"
    if destination.is_symlink():
        raise ValueError("Paired probe output cannot be a symlink")
    destination.mkdir(exist_ok=True)
    result_path = destination / "paired_probe.json"
    if result_path.is_file():
        import json
        result = json.loads(result_path.read_text(encoding="utf-8"))
        if result.get("status") == "completed" and result.get("initialization_hash") == resolved["initialization_hash"]:
            return result
        raise ValueError("Existing paired probe has an incompatible identity")
    config = copy.deepcopy(resolved)
    config.pop("boundary_relocation", None)
    config["model"]["architecture_variant"] = "A1"
    config["local_dice"]["night_variant"] = "A1"
    config["experiment"]["output_dir"] = str(destination)
    config["local_dice"]["pixel_cache_dir"] = ""
    config["local_dice"]["prompt_cache_dir"] = str(destination / "prompt_cache")
    seed = int(config["experiment"]["seed"])
    if seed != 42:
        raise ValueError("A1 paired probe requires seed 42")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    # Materialize Qwen vectors before allocating the segmentation runtime.
    for prompt in config["prompts"]["hcc"]:
        load_prompt_embedding(config, prompt, destination / "prompt_cache", torch.device("cuda:0"))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    runtime = build_runtime(config, destination / "prompt_cache")
    payload = torch.load(Path(config["assets"]["reference_checkpoint"]), map_location="cpu", weights_only=False)
    load_lora_state_dict(runtime.model, payload["student_lora_state"])
    select_parameters(runtime, "A1")
    cases, _ = load_split(config["data"]["image_dir"], config["data"]["split_json"])
    route, quality = read_route(Path(config["assets"]["w_supervision_dir"]) / "case_route.csv", cases)
    experiment = LocalDiceExperiment(
        config, runtime, cases, logging.getLogger("a1_paired_probe"),
        Path(config["local_dice"]["cache_dir"]), config["prompts"]["hcc"], "N1",
    )
    experiment.quality_q_by_case = quality
    # Fixed case-ID order, first two legal windows per frozen group. No GT read.
    selection = {"high": [], "low": []}
    fixed_targets, payloads = {}, []
    for group in ("high", "low"):
        for case in sorted((c for c in cases if route[c.name] == group), key=lambda c: c.name):
            _, _, candidate = _choose_candidate_window(experiment, case)
            if candidate is None or candidate[0] <= 0:
                continue
            partner = next(c for c in cases if c.name != case.name)
            current, info = _make_payload(experiment, case, partner, candidate[1], 0, seed, fixed_targets, True)
            arrays = experiment._cache(case)
            _, windows = experiment.store.sliding_window(case, experiment.tile_step_size)
            window = windows[candidate[1]]
            current["regions"] = probe_regions(
                current["target"], experiment._roi_view_patch(arrays, "original_prediction", window).cpu(),
                current["valid"], experiment._mask_patch(arrays, "reliable", window).cpu(),
                experiment._mask_patch(arrays, "reliable_bg", window).cpu(),
            )
            current["selection"] = info
            selection[group].append(current)
            if len(selection[group]) == 2:
                break
        if len(selection[group]) != 2:
            raise ValueError(f"Insufficient legal {group} windows for the paired probe")
    payloads = [selection["high"][0], selection["low"][0], selection["high"][1], selection["low"][1]]
    result = run_virtual_updates(experiment, payloads)
    result.update({
        "schema": "a1-paired-reliable-ambiguous-valid-v1", "method": "A1", "seed": seed,
        "initialization_hash": resolved["initialization_hash"],
        "selection_split": "Train101_unlabeled", "gt_used": False,
        "probability_ambiguity": "0.4 <= fixed four-prompt soft teacher target <= 0.6",
        "spatial_edge": "one-voxel inner/outer band of frozen single-prompt W at 0.5",
        "windows": [{"case_id": p["case_id"], "selection": p["selection"],
                     "image_sha256": _parameter_hash([p["image"]]),
                     "target_sha256": _parameter_hash([p["target"]]),
                     "region_voxels": {name: int(mask.sum()) for name, mask in p["regions"].items()}}
                    for p in payloads],
        "environment": {"python": sys.version, "executable": sys.executable, "torch": str(torch.__version__)},
    })
    _atomic_json(result_path, result)
    return result
