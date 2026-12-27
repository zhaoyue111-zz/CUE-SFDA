"""Read-only, fixed-window G0 gradient-conflict probes for the Dice study."""
from __future__ import annotations

import hashlib
import json
import math
import os
import random
import re
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from cue_sfda.engine.single_dice import single_student_loss
from cue_sfda.engine.single_dice_guard import ReferenceResponseGuard
from cue_sfda.method.augmentations import AugmentedView


PROBE_STEPS = (0, 30, 60, 120)
PROBE_COUNTS = {"high_low": 4, "high_high": 2, "low_low": 2}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{os.getpid()}.writing")
    try:
        with temporary.open("w", encoding="utf-8") as stream:
            json.dump(value, stream, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.is_file() and not temporary.is_symlink():
            temporary.unlink()


def _parameter_hash(parameters) -> str:
    digest = hashlib.sha256()
    for index, parameter in enumerate(parameters):
        value = parameter.detach().float().cpu().contiguous()
        digest.update(str(index).encode())
        digest.update(str(tuple(value.shape)).encode())
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def _optimizer_hash(optimizer) -> str:
    digest = hashlib.sha256()
    for group in optimizer.param_groups:
        scalar_group = {key: value for key, value in group.items() if key != "params"}
        digest.update(json.dumps(scalar_group, sort_keys=True, default=str).encode())
        for parameter in group["params"]:
            state = optimizer.state.get(parameter, {})
            for key in sorted(state):
                digest.update(str(key).encode())
                value = state[key]
                if torch.is_tensor(value):
                    tensor = value.detach().cpu().contiguous()
                    digest.update(str(tuple(tensor.shape)).encode())
                    digest.update(tensor.numpy().tobytes())
                else:
                    digest.update(repr(value).encode())
    return digest.hexdigest()


def _rng_state(experiment) -> dict[str, Any]:
    state = {
        "torch": torch.get_rng_state().clone(),
        "numpy": np.random.get_state(),
        "python": random.getstate(),
        "sampler": experiment.generator.get_state().clone(),
        "view": experiment.views.generator.get_state().clone(),
        "view_python": experiment.views.python_generator.getstate(),
        "prompt": experiment.prompt_generator.get_state().clone(),
        "reference": experiment.reference_generator.get_state().clone(),
        "style": experiment.style_generator.get_state().clone(),
    }
    if experiment.device.type == "cuda":
        state["cuda"] = [value.clone() for value in torch.cuda.get_rng_state_all()]
    return state


def _rng_states_equal(left: dict[str, Any], right: dict[str, Any]) -> bool:
    for key in left:
        if key == "numpy":
            a, b = left[key], right[key]
            if a[0] != b[0] or a[2:] != b[2:] or not np.array_equal(a[1], b[1]):
                return False
        elif key == "python" or key == "view_python":
            if left[key] != right[key]:
                return False
        elif key == "cuda":
            if len(left[key]) != len(right[key]) or any(
                not torch.equal(a, b) for a, b in zip(left[key], right[key], strict=True)
            ):
                return False
        elif not torch.equal(left[key], right[key]):
            return False
    return True


def _restore_rng_state(experiment, state: dict[str, Any]) -> None:
    torch.set_rng_state(state["torch"])
    np.random.set_state(state["numpy"])
    random.setstate(state["python"])
    experiment.generator.set_state(state["sampler"])
    experiment.views.generator.set_state(state["view"])
    experiment.views.python_generator.setstate(state["view_python"])
    experiment.prompt_generator.set_state(state["prompt"])
    experiment.reference_generator.set_state(state["reference"])
    experiment.style_generator.set_state(state["style"])
    if "cuda" in state:
        torch.cuda.set_rng_state_all(state["cuda"])


def _roi_window(view: np.ndarray, roi: tuple[slice, slice, slice],
                window: tuple[slice, slice, slice]) -> np.ndarray:
    shape = tuple(int(axis.stop) - int(axis.start) for axis in window)
    result = np.zeros((view.shape[0], *shape), dtype=np.float32)
    source, target = [], []
    for patch_axis, roi_axis in zip(window, roi, strict=True):
        start = max(int(patch_axis.start), int(roi_axis.start))
        stop = min(int(patch_axis.stop), int(roi_axis.stop))
        if stop <= start:
            return result
        source.append(slice(start - int(roi_axis.start), stop - int(roi_axis.start)))
        target.append(slice(start - int(patch_axis.start), stop - int(patch_axis.start)))
    result[(slice(None), *target)] = view[(slice(None), *source)]
    return result


def _case_statistics(experiment, cases, route: dict[str, str]) -> dict[str, dict[str, Any]]:
    view_dir = experiment.view_cache_dir
    result = {}
    for case in cases:
        if route.get(case.name) not in {"high", "low"}:
            raise ValueError(f"G0 probe has no frozen route for {case.name}")
        view_path = view_dir / f"{case.name.removesuffix('.nii.gz')}.npz"
        with np.load(view_path, allow_pickle=False) as archive:
            original = archive["original"][0]
            metadata = json.loads(str(archive["metadata"].item()))
        if metadata.get("case_id") not in {case.name, case.name.removesuffix(".nii.gz")}:
            raise ValueError(f"Fixed probe view identity mismatch for {case.name}")
        result[case.name] = {
            "case_id": case.name,
            "group": route[case.name],
            "window_count": int(metadata["window_count"]),
            "w_foreground_voxels": int(np.count_nonzero(original >= 0.5)),
            "initial_empty": int(not np.any(original >= 0.5)),
        }
    return result


def _pair_cost(first: dict[str, Any], second: dict[str, Any]) -> float:
    return (abs(math.log1p(first["window_count"]) - math.log1p(second["window_count"])) +
            abs(math.log1p(first["w_foreground_voxels"]) -
                math.log1p(second["w_foreground_voxels"])))


def _greedy_pairs(first: list[dict[str, Any]], second: list[dict[str, Any]], count: int,
                  *, disjoint: bool = True) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    candidates = sorted(
        ((_pair_cost(a, b), a["case_id"], b["case_id"], a, b) for a in first for b in second
         if a["case_id"] != b["case_id"]),
        key=lambda item: (item[0], item[1], item[2]),
    )
    used_first, used_second, pairs = set(), set(), []
    for _, _, _, a, b in candidates:
        if disjoint and (a["case_id"] in used_first or b["case_id"] in used_second):
            continue
        pairs.append((a, b))
        used_first.add(a["case_id"])
        used_second.add(b["case_id"])
        if len(pairs) >= int(count):
            break
    return pairs


def _make_selection(experiment, cases, route, seed: int) -> dict[str, Any]:
    stats = _case_statistics(experiment, cases, route)
    high = sorted((item for item in stats.values() if item["group"] == "high"), key=lambda x: x["case_id"])
    low = sorted((item for item in stats.values() if item["group"] == "low"), key=lambda x: x["case_id"])
    cross = _greedy_pairs(high, low, PROBE_COUNTS["high_low"])
    used_high = {a["case_id"] for a, _ in cross}
    used_low = {b["case_id"] for _, b in cross}
    high_control = _greedy_pairs([x for x in high if x["case_id"] not in used_high],
                                 [x for x in high if x["case_id"] not in used_high],
                                 PROBE_COUNTS["high_high"])
    low_control = _greedy_pairs([x for x in low if x["case_id"] not in used_low],
                                [x for x in low if x["case_id"] not in used_low],
                                PROBE_COUNTS["low_low"])
    groups = {"high_low": cross, "high_high": high_control, "low_low": low_control}
    if any(len(groups[name]) != PROBE_COUNTS[name] for name in groups):
        raise ValueError("Could not select the fixed matched High/Low and same-group probe pairs")
    serialized = {
        "schema": "voxtell-single-dice-g0-conflict-samples-v1",
        "seed": int(seed),
        "selection": "greedy minimum log-window-count plus log-W-foreground-count distance; disjoint pairs",
        "case_statistics": stats,
        "pairs": {
            kind: [{"case_a": a["case_id"], "case_b": b["case_id"],
                    "distance": float(_pair_cost(a, b))} for a, b in pairs]
            for kind, pairs in groups.items()
        },
    }
    return serialized


def _get_selection(experiment, cases, route, seed: int, output: Path) -> dict[str, Any]:
    path = output / "analysis" / "gradient_conflict" / "fixed_samples.json"
    if path.is_file():
        existing = json.loads(path.read_text(encoding="utf-8"))
        if existing.get("seed") != int(seed):
            raise ValueError("Saved gradient-conflict sample seed differs from this G0 run")
        body = {key: value for key, value in existing.items() if key != "sha256"}
        expected_hash = hashlib.sha256(json.dumps(
            body, sort_keys=True, separators=(",", ":")
        ).encode()).hexdigest()
        if existing.get("sha256") != expected_hash:
            raise ValueError("Saved gradient-conflict sample selection hash is invalid")
        return existing
    selection = _make_selection(experiment, cases, route, seed)
    selection["sha256"] = hashlib.sha256(json.dumps(
        selection, sort_keys=True, separators=(",", ":")
    ).encode()).hexdigest()
    _atomic_json(path, selection)
    return selection


def _save_fixed_targets(path: Path, seed: int, selection_sha256: str,
                        targets: dict[str, dict[str, Any]]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{os.getpid()}.writing")
    payload = {
        "schema": "voxtell-single-dice-g0-fixed-probe-targets-v1",
        "seed": int(seed),
        "selection_sha256": selection_sha256,
        "targets": targets,
    }
    try:
        with temporary.open("wb") as stream:
            torch.save(payload, stream)
            stream.flush()
            os.fsync(stream.fileno())
        checked = torch.load(temporary, map_location="cpu", weights_only=True)
        if (checked.get("schema") != payload["schema"] or
                checked.get("seed") != int(seed) or
                checked.get("selection_sha256") != selection_sha256 or
                set(checked.get("targets", {})) != set(targets)):
            raise IOError("Fixed gradient-probe targets failed write verification")
        os.replace(temporary, path)
    finally:
        if temporary.is_file() and not temporary.is_symlink():
            temporary.unlink()
    return _sha256(path)


def _load_fixed_targets(path: Path, seed: int, selection_sha256: str) -> dict[str, dict[str, Any]]:
    if path.is_symlink() or not path.is_file():
        raise FileNotFoundError(f"Fixed G0 probe targets are missing or unsafe: {path}")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if (payload.get("schema") != "voxtell-single-dice-g0-fixed-probe-targets-v1" or
            int(payload.get("seed", -1)) != int(seed) or
            payload.get("selection_sha256") != selection_sha256 or
            not isinstance(payload.get("targets"), dict)):
        raise ValueError("Fixed G0 probe targets are bound to a different sample selection")
    for case_name, item in payload["targets"].items():
        if not isinstance(item, dict) or "window_index" not in item:
            raise ValueError(f"Malformed fixed G0 target record for {case_name}")
        target = item.get("target")
        if target is not None and (not torch.is_tensor(target) or target.dtype != torch.float16):
            raise ValueError(f"Fixed G0 target must be a CPU float16 tensor: {case_name}")
    return payload["targets"]


def _choose_candidate_window(experiment, case):
    volume, windows = experiment.store.sliding_window(case, experiment.tile_step_size)
    arrays = experiment._cache(case)
    roi = arrays["view_roi_slicer"]
    original = arrays["original_prediction"]
    prompts = arrays["frozen_prompt_views"]
    best = None
    for index, window in enumerate(windows):
        valid = np.asarray(arrays["valid"][window], dtype=bool)
        original_patch = _roi_window(original, roi, window)[0] >= 0.5
        prompt_patch = _roi_window(prompts, roi, window) >= 0.5
        auxiliary = prompt_patch[1:].sum(axis=0) >= 2
        candidate_count = int(np.count_nonzero(valid & (original_patch | auxiliary)))
        if best is None or candidate_count > best[0]:
            best = (candidate_count, index, window)
    return volume, windows, best


def _fixed_view(experiment, image, partner_image, case_name: str, patch_index: int,
                seed: int):
    key = f"gradient-conflict-v1:{seed}:{case_name}:{patch_index}".encode()
    fixed_seed = int.from_bytes(hashlib.sha256(key).digest()[:8], "little") & 0x7FFFFFFF
    generator_state = experiment.views.generator.get_state()
    python_state = experiment.views.python_generator.getstate()
    try:
        experiment.views.generator.manual_seed(fixed_seed)
        experiment.views.python_generator.seed(fixed_seed)
        return experiment.views.make_views(image, partner_image, count=2)[1]
    finally:
        experiment.views.generator.set_state(generator_state)
        experiment.views.python_generator.setstate(python_state)


def _make_payload(experiment, case, partner, selected_window: int, partner_window: int,
                  seed: int, fixed_targets: dict[str, dict[str, Any]],
                  capture_target: bool) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    volume, windows, candidate = _choose_candidate_window(experiment, case)
    info = {"case_id": case.name, "candidate_window_count": int(candidate[0]),
            "window_index": int(candidate[1]), "window_count": len(windows)}
    fixed = fixed_targets.get(case.name)
    if fixed is not None and int(fixed["window_index"]) != int(selected_window):
        raise ValueError(f"Fixed G0 target window changed for {case.name}")
    if int(candidate[0]) <= 0:
        if fixed is None and capture_target:
            fixed_targets[case.name] = {"window_index": int(selected_window), "target": None}
        return None, {**info, "status": "no_candidate_window"}
    if int(candidate[1]) != int(selected_window):
        raise ValueError(f"Fixed candidate window changed for {case.name}")
    partner_volume, partner_windows = experiment.store.sliding_window(partner, experiment.tile_step_size)
    if int(partner_window) < 0 or int(partner_window) >= len(partner_windows):
        raise ValueError(f"Fixed partner window outside geometry for {partner.name}")
    window = windows[int(selected_window)]
    image = experiment._patch(volume, window)
    partner_image = experiment._patch(partner_volume, partner_windows[int(partner_window)])
    view = _fixed_view(experiment, image, partner_image, case.name, int(selected_window), seed)
    arrays = experiment._cache(case)
    if fixed is None:
        if not capture_target:
            raise ValueError(f"No frozen step-0 G0 target exists for {case.name}")
        target = experiment._teacher_target(image).detach().float().cpu().half().contiguous()
        fixed_targets[case.name] = {"window_index": int(selected_window), "target": target}
    else:
        if fixed.get("target") is None:
            raise ValueError(f"Frozen G0 target unexpectedly has no candidate for {case.name}")
        target = fixed["target"].float()
    uncertainty = experiment._float_patch(arrays, "uncertainty", window)
    valid = experiment._mask_patch(arrays, "valid", window).float()
    payload = {
        "case_id": case.name,
        "image": view.image.detach().cpu(),
        "flipped_axes": tuple(int(x) for x in view.flipped_axes),
        "target": target.detach().float().cpu(),
        "uncertainty": uncertainty.detach().float().cpu(),
        "valid": valid.detach().float().cpu(),
        "window_index": int(selected_window),
        "partner_case_id": partner.name,
        "candidate_window_count": int(candidate[0]),
    }
    del image, partner_image, view, target, uncertainty, valid
    if experiment.device.type == "cuda":
        torch.cuda.empty_cache()
    return payload, {**info, "status": "candidate"}


def _payload_loss(experiment, payload: dict[str, Any], *, with_gradient: bool) -> torch.Tensor:
    device = experiment.device
    view = AugmentedView(payload["image"].to(device, non_blocking=True),
                         tuple(payload["flipped_axes"]))
    target = payload["target"].to(device, non_blocking=True)
    uncertainty = payload["uncertainty"].to(device, non_blocking=True)
    valid = payload["valid"].to(device, non_blocking=True)
    if with_gradient:
        probability, log_p, log_1mp = experiment._student_mix(view.image, view.align)
        logits = (log_p - log_1mp).float()
    else:
        with experiment._autocast():
            logits = view.align(experiment.model(view.image, experiment.prompt_embeddings[0]).float())
        log_p = F.logsigmoid(logits)
        log_1mp = F.logsigmoid(-logits)
    loss, parts = single_student_loss(logits, target, uncertainty, valid)
    if not bool(parts["weight_sum"].detach() > 0):
        return loss * 0.0
    return loss


def _compute_gradient(experiment, payload: dict[str, Any] | None,
                      parameters: list[torch.nn.Parameter]) -> dict[str, Any]:
    if payload is None:
        return {"status": "no_candidate_window", "loss": None,
                "grads": [None for _ in parameters], "unused_parameter_count": len(parameters)}
    loss = _payload_loss(experiment, payload, with_gradient=True)
    if not bool(torch.isfinite(loss)):
        return {"status": "nonfinite_proxy_loss", "loss": None,
                "grads": [None for _ in parameters], "unused_parameter_count": len(parameters)}
    raw = torch.autograd.grad(loss, parameters, allow_unused=True, retain_graph=False)
    grads = [None if value is None else value.detach().float().cpu() for value in raw]
    nonzero = any(value is not None and bool(torch.count_nonzero(value)) for value in grads)
    return {"status": "gradient" if nonzero else "zero_gradient",
            "loss": float(loss.detach().cpu()), "grads": grads,
            "unused_parameter_count": int(sum(value is None for value in grads))}


def _component_indices(parameter_names: list[str]) -> dict[str, list[int]]:
    result = {"all_lora": list(range(len(parameter_names))), "cross_attention_qkv": [],
              "text_projection": [], "final_mask_projection": []}
    for index, name in enumerate(parameter_names):
        if "multihead_attn" in name and any(token in name for token in
                                               ("lora_q_", "lora_k_", "lora_v_")):
            result["cross_attention_qkv"].append(index)
        if "project_text_embed" in name:
            result["text_projection"].append(index)
        if "project_to_decoder_channels.0." in name:
            result["final_mask_projection"].append(index)
    return result


def _flat_gradient(grads: list[torch.Tensor | None], indices: list[int]) -> torch.Tensor:
    values = [grads[index].reshape(-1).float() for index in indices if grads[index] is not None]
    return torch.cat(values) if values else torch.empty(0, dtype=torch.float32)


def _cosine(a: dict[str, Any], b: dict[str, Any], indices: list[int]) -> float | None:
    if a["status"] not in {"gradient", "zero_gradient"} or b["status"] not in {"gradient", "zero_gradient"}:
        return None
    left, right = _flat_gradient(a["grads"], indices), _flat_gradient(b["grads"], indices)
    if left.numel() == 0 or right.numel() == 0:
        return None
    left_norm = torch.linalg.vector_norm(left)
    right_norm = torch.linalg.vector_norm(right)
    if left_norm <= 1e-12 or right_norm <= 1e-12:
        return None
    return float(torch.dot(left, right) / (left_norm * right_norm))


def _cosine_summary(values: list[float | None]) -> dict[str, Any]:
    observed = np.asarray([value for value in values if value is not None], dtype=np.float64)
    return {
        "assessable_pair_count": int(observed.size),
        "unassessable_pair_count": int(len(values) - observed.size),
        "median_cosine": float(np.median(observed)) if observed.size else None,
        "mean_cosine": float(np.mean(observed)) if observed.size else None,
        "negative_cosine_fraction": float(np.mean(observed < 0.0)) if observed.size else None,
    }


def _adamw_proposal(optimizer, parameters, gradients: list[torch.Tensor | None],
                    *, force_zero: bool = False) -> list[torch.Tensor]:
    groups = {id(parameter): group for group in optimizer.param_groups for parameter in group["params"]}
    proposals = []
    for index, parameter in enumerate(parameters):
        group = groups[id(parameter)]
        if gradients[index] is None and not force_zero:
            proposals.append(torch.zeros_like(parameter, dtype=torch.float32, device="cpu"))
            continue
        gradient = torch.zeros_like(parameter, dtype=torch.float32) if force_zero else gradients[index]
        gradient = gradient.to(device=parameter.device, dtype=torch.float32)
        if group.get("maximize", False):
            gradient = -gradient
        state = optimizer.state.get(parameter, {})
        beta1, beta2 = group["betas"]
        step_value = state.get("step", 0)
        step = int(step_value.item()) if torch.is_tensor(step_value) else int(step_value)
        step += 1
        exp_avg = state.get("exp_avg", torch.zeros_like(parameter, dtype=torch.float32)).detach().float()
        exp_avg_sq = state.get("exp_avg_sq", torch.zeros_like(parameter, dtype=torch.float32)).detach().float()
        new_avg = exp_avg * beta1 + gradient * (1.0 - beta1)
        new_avg_sq = exp_avg_sq * beta2 + gradient.square() * (1.0 - beta2)
        bias1 = 1.0 - beta1 ** step
        bias2 = 1.0 - beta2 ** step
        step_size = float(group["lr"]) / bias1
        denominator = new_avg_sq.sqrt() / math.sqrt(bias2) + float(group["eps"])
        old = parameter.detach().float()
        weight_decay = float(group.get("weight_decay", 0.0))
        proposed = old * (1.0 - float(group["lr"]) * weight_decay) - step_size * new_avg / denominator
        proposals.append((proposed - old).detach().cpu())
    return proposals


def _evaluate_with_delta(experiment, payload, parameters, deltas) -> float:
    before = [parameter.detach().clone() for parameter in parameters]
    try:
        with torch.no_grad():
            for parameter, old, delta in zip(parameters, before, deltas, strict=True):
                parameter.copy_(old + delta.to(device=parameter.device, dtype=parameter.dtype))
        return float(_payload_loss(experiment, payload, with_gradient=False).detach().cpu())
    finally:
        with torch.no_grad():
            for parameter, old in zip(parameters, before, strict=True):
                parameter.copy_(old)


def _delta_norm(deltas: list[torch.Tensor]) -> float:
    return float(math.sqrt(sum(float(value.float().square().sum()) for value in deltas)))


def _dot_grad_delta(gradient: list[torch.Tensor], delta: list[torch.Tensor]) -> float:
    return float(sum(float((g.detach().float().cpu() * d.detach().float().cpu()).sum())
                     for g, d in zip(gradient, delta, strict=True)))


def _shared_reference_bank(output: Path, seed: int) -> tuple[list[dict[str, Any]], Path]:
    task_root = output.resolve().parents[2]
    candidates = []
    for path in sorted((task_root / "experiments").glob("g2-*/attempt-001/reference_bank.pt")):
        job_path = path.parent / "job.json"
        if not job_path.is_file() or job_path.is_symlink():
            continue
        job = json.loads(job_path.read_text(encoding="utf-8"))
        if int(job.get("seed", -1)) == int(seed) and job.get("method") == "G2":
            candidates.append(path)
    retry_order = []
    for path in candidates:
        parent_name = path.parent.parent.name
        retry_match = re.search(r"retry(\d+)", parent_name)
        retry_order.append((int(retry_match.group(1)) if retry_match else 0, parent_name, path))
    for _, _, path in sorted(retry_order, reverse=True):
        manifest_path = path.with_name("reference_bank_manifest.json")
        if path.is_file() and manifest_path.is_file():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if manifest.get("reference_bank_sha256") != _sha256(path):
                continue
            bank = torch.load(path, map_location="cpu", weights_only=True)
            if isinstance(bank, list) and len(bank) == int(manifest.get("reference_count", -1)):
                return bank, path
    raise FileNotFoundError(f"No verified seed{seed} shared G2 reliable-background reference bank is available")


def run_gradient_conflict_probe(experiment, runtime, train_cases, route, output: Path,
                                seed: int, step: int) -> dict[str, Any]:
    """Probe matched fixed training windows without changing training state or RNG."""
    step = int(step)
    if step not in PROBE_STEPS:
        raise ValueError(f"Unsupported gradient-conflict probe node: {step}")
    target_path = output / "analysis" / "gradient_conflict" / f"step_{step:04d}.json"
    if target_path.is_file():
        saved = json.loads(target_path.read_text(encoding="utf-8"))
        if int(saved.get("step", -1)) == step and saved.get("status") == "complete":
            return saved
        raise ValueError("An incomplete or mismatched G0 gradient-conflict probe already exists")

    selection = _get_selection(experiment, train_cases, route, int(seed), output)
    by_name = {case.name: case for case in train_cases}
    stats = selection["case_statistics"]
    pairs_by_kind = selection["pairs"]
    named_parameters = [(name, parameter) for name, parameter in experiment.model.named_parameters()
                        if parameter.requires_grad]
    parameters = list(runtime.trainable_parameters)
    if [id(parameter) for _, parameter in named_parameters] != [id(parameter) for parameter in parameters]:
        raise ValueError("G0 probe trainable parameter order differs from the optimizer order")
    names = [name for name, _ in named_parameters]
    components = _component_indices(names)
    fixed_targets_path = output / "analysis" / "gradient_conflict" / "fixed_targets.pt"
    if fixed_targets_path.is_file():
        fixed_targets = _load_fixed_targets(
            fixed_targets_path, int(seed), str(selection.get("sha256", ""))
        )
        capture_fixed_targets = False
    elif step == 0:
        fixed_targets = {}
        capture_fixed_targets = True
    else:
        raise FileNotFoundError("G0 probes after step0 require the fixed step0 pseudo-target artifact")
    parameter_hash_before = _parameter_hash(parameters)
    optimizer_hash_before = _optimizer_hash(experiment.optimizer)
    rng_before = _rng_state(experiment)
    training_mode = experiment.model.training
    checkpoint_flags = []
    for module in experiment.model.modules():
        if hasattr(module, "force_checkpoint"):
            checkpoint_flags.append((module, bool(module.force_checkpoint)))
            module.force_checkpoint = True
    teacher_count = experiment.teacher_prompt_forwards
    student_count = experiment.student_prompt_forwards
    old_training_step = experiment.current_training_step
    experiment.current_training_step = max(0, step - 1)
    case_observations = []
    pair_observations = []
    response_direction = []
    try:
        bank, bank_path = _shared_reference_bank(output, int(seed))
    except FileNotFoundError:
        bank, bank_path = None, None
    reference_guard = None
    reference_record = None
    reference_patch = None
    if bank is not None:
        reference_guard = ReferenceResponseGuard(
            bank, train_cases, experiment.store, runtime.embedding,
            "G2", int(seed), float(experiment.tile_step_size),
        )
        reference_record = reference_guard.pick(step, "")
        reference_patch = reference_guard.load_patch(reference_record, runtime.device)
    cache_case_before, cache_arrays_before = experiment.cache_case, experiment.cache_arrays
    store_cache_before = experiment.store.cache.copy()
    store_properties_before = experiment.store.properties.copy()
    try:
        experiment.model.eval()
        response_score, response_gradients, response_details = None, None, None
        if reference_guard is not None:
            response_score, response_gradients, response_details = reference_guard.score_and_gradient(
                experiment.model, reference_record, reference_patch, parameters, "G2", with_gradient=True
            )
            if response_gradients is None:
                raise RuntimeError("Fixed background response gradient is unavailable")
            response_gradients = [value.detach().float().cpu() for value in response_gradients]
        for kind, pair_specs in pairs_by_kind.items():
            for pair_index, pair in enumerate(pair_specs):
                case_a = by_name[pair["case_a"]]
                case_b = by_name[pair["case_b"]]
                stat_a, stat_b = stats[case_a.name], stats[case_b.name]
                # Candidate indices are fixed from label-free W evidence and stored once.
                if "probe_window_index" not in stat_a or "probe_window_index" not in stat_b:
                    volume_a, windows_a, candidate_a = _choose_candidate_window(experiment, case_a)
                    volume_b, windows_b, candidate_b = _choose_candidate_window(experiment, case_b)
                    stat_a["probe_window_index"] = int(candidate_a[1])
                    stat_b["probe_window_index"] = int(candidate_b[1])
                    selection["case_statistics"] = stats
                    fixed_path = output / "analysis" / "gradient_conflict" / "fixed_samples.json"
                    selection["sha256"] = hashlib.sha256(json.dumps(
                        {key: value for key, value in selection.items() if key != "sha256"},
                        sort_keys=True, separators=(",", ":")
                    ).encode()).hexdigest()
                    _atomic_json(fixed_path, selection)
                    del volume_a, windows_a, volume_b, windows_b
                window_index_a = int(stat_a["probe_window_index"])
                window_index_b = int(stat_b["probe_window_index"])
                if int(stat_a.get("probe_window_index", -1)) < 0 or int(stat_b.get("probe_window_index", -1)) < 0:
                    pair_observations.append({"pair_type": kind, "case_a": case_a.name,
                                              "case_b": case_b.name, "status": "no_candidate_window"})
                    continue
                payload_a, selection_a = _make_payload(
                    experiment, case_a, case_b, window_index_a, window_index_b, int(seed),
                    fixed_targets, capture_fixed_targets,
                )
                payload_b, selection_b = _make_payload(
                    experiment, case_b, case_a, window_index_b, window_index_a, int(seed),
                    fixed_targets, capture_fixed_targets,
                )
                grad_a = _compute_gradient(experiment, payload_a, parameters)
                grad_b = _compute_gradient(experiment, payload_b, parameters)
                case_observations.extend([
                    {"pair_type": kind, **selection_a, "gradient_status": grad_a["status"],
                     "loss": grad_a["loss"], "unused_parameter_count": grad_a["unused_parameter_count"]},
                    {"pair_type": kind, **selection_b, "gradient_status": grad_b["status"],
                     "loss": grad_b["loss"], "unused_parameter_count": grad_b["unused_parameter_count"]},
                ])
                cosines = {name: _cosine(grad_a, grad_b, indices) for name, indices in components.items()}
                pair_row = {"pair_type": kind, "pair_index": pair_index, "case_a": case_a.name,
                            "case_b": case_b.name, "selection_distance": float(pair["distance"]),
                            "window_a": window_index_a, "window_b": window_index_b,
                            "candidate_voxels_a": int(selection_a.get("candidate_window_count", 0)),
                            "candidate_voxels_b": int(selection_b.get("candidate_window_count", 0)),
                            "gradient_status_a": grad_a["status"], "gradient_status_b": grad_b["status"],
                            "gradient_cosines": cosines}
                if payload_a is not None and payload_b is not None and grad_a["status"] in {"gradient", "zero_gradient"} and grad_b["status"] in {"gradient", "zero_gradient"}:
                    delta_a = _adamw_proposal(experiment.optimizer, parameters, grad_a["grads"])
                    delta_b = _adamw_proposal(experiment.optimizer, parameters, grad_b["grads"])
                    zero_delta = _adamw_proposal(experiment.optimizer, parameters,
                                                 [None for _ in parameters], force_zero=True)
                    before_a, before_b = float(grad_a["loss"]), float(grad_b["loss"])
                    after_b_from_a = _evaluate_with_delta(experiment, payload_b, parameters, delta_a)
                    after_a_from_b = _evaluate_with_delta(experiment, payload_a, parameters, delta_b)
                    after_a_zero = _evaluate_with_delta(experiment, payload_a, parameters, zero_delta)
                    after_b_zero = _evaluate_with_delta(experiment, payload_b, parameters, zero_delta)
                    pair_row["adamw_cross_impact"] = {
                        "a_update_on_b_loss_delta": after_b_from_a - before_b,
                        "b_update_on_a_loss_delta": after_a_from_b - before_a,
                        "zero_gradient_momentum_on_a_loss_delta": after_a_zero - before_a,
                        "zero_gradient_momentum_on_b_loss_delta": after_b_zero - before_b,
                        "proposal_norm_a": _delta_norm(delta_a),
                        "proposal_norm_b": _delta_norm(delta_b),
                        "zero_proposal_norm": _delta_norm(zero_delta),
                    }
                    if response_gradients is not None:
                        for sample_name, delta in (
                            (case_a.name, delta_a), (case_b.name, delta_b)
                        ):
                            response_direction.append({
                                "case_id": sample_name,
                                "group": route[sample_name],
                                "pair_type": kind,
                                "reference_score": float(response_score),
                                "reference_case_id": str(reference_record["case_id"]),
                                "response_gradient_reconstruction_error": response_details["reconstruction_error"],
                                "adamw_directional_background_score_change": _dot_grad_delta(response_gradients, delta),
                            })
                else:
                    pair_row["adamw_cross_impact"] = {"status": "not_assessable_due_to_zero_or_missing_gradient"}
                pair_observations.append(pair_row)
                del payload_a, payload_b, grad_a, grad_b
                if runtime.device.type == "cuda":
                    torch.cuda.empty_cache()
        required_target_cases = {
            case_name
            for pair_specs in pairs_by_kind.values()
            for pair in pair_specs
            for case_name in (pair["case_a"], pair["case_b"])
        }
        if set(fixed_targets) != required_target_cases:
            raise ValueError("Fixed G0 target artifact does not cover every selected probe case")
        if capture_fixed_targets:
            fixed_targets_sha256 = _save_fixed_targets(
                fixed_targets_path, int(seed), str(selection.get("sha256", "")), fixed_targets
            )
        else:
            fixed_targets_sha256 = _sha256(fixed_targets_path)
    finally:
        experiment.model.clear_forward_context()
        experiment.model.train(training_mode)
        for module, flag in checkpoint_flags:
            module.force_checkpoint = flag
        experiment.teacher_prompt_forwards = teacher_count
        experiment.student_prompt_forwards = student_count
        experiment.current_training_step = old_training_step
        experiment.cache_case, experiment.cache_arrays = cache_case_before, cache_arrays_before
        experiment.store.cache.clear()
        experiment.store.cache.update(store_cache_before)
        experiment.store.properties.clear()
        experiment.store.properties.update(store_properties_before)
        _restore_rng_state(experiment, rng_before)
        if runtime.device.type == "cuda":
            torch.cuda.empty_cache()

    summaries = {}
    gradient_coverage = {}
    for pair_type in pairs_by_kind:
        rows = [row for row in pair_observations if row.get("pair_type") == pair_type]
        summaries[pair_type] = {
            component: _cosine_summary([row.get("gradient_cosines", {}).get(component) for row in rows])
            for component in components
        }
        cases_for_type = [row for row in case_observations if row.get("pair_type") == pair_type]
        status_counts = {
            status: sum(row.get("gradient_status") == status for row in cases_for_type)
            for status in ("gradient", "zero_gradient", "no_candidate_window", "nonfinite_proxy_loss")
        }
        parameter_slots = max(len(parameters) * len(cases_for_type), 1)
        gradient_coverage[pair_type] = {
            "case_count": len(cases_for_type),
            "status_counts": status_counts,
            "nonzero_gradient_case_fraction": float(status_counts["gradient"] / len(cases_for_type))
            if cases_for_type else None,
            "zero_or_missing_gradient_case_fraction": float(
                (len(cases_for_type) - status_counts["gradient"]) / len(cases_for_type)
            ) if cases_for_type else None,
            "unused_parameter_fraction": float(
                sum(int(row.get("unused_parameter_count", 0)) for row in cases_for_type) / parameter_slots
            ) if cases_for_type else None,
        }
    background_groups = {}
    for group in ("high", "low"):
        values = [float(row["adamw_directional_background_score_change"])
                  for row in response_direction if row["group"] == group]
        background_groups[group] = {
            "assessable_case_count": len(values),
            "positive_direction_fraction": (float(np.mean(np.asarray(values) > 0.0)) if values else None),
            "median_directional_change": (float(np.median(values)) if values else None),
            "mean_directional_change": (float(np.mean(values)) if values else None),
        }
    parameter_hash_after = _parameter_hash(parameters)
    optimizer_hash_after = _optimizer_hash(experiment.optimizer)
    rng_after = _rng_state(experiment)
    payload = {
        "schema": "voxtell-single-dice-g0-gradient-conflict-v1",
        "status": "complete",
        "step": step,
        "seed": int(seed),
        "sample_selection_sha256": selection.get("sha256"),
        "fixed_target_sha256": fixed_targets_sha256,
        "fixed_target_case_count": len(fixed_targets),
        "fixed_target_dtype": "float16 (step-0 EMA teacher probabilities)",
        "sample_selection": {kind: pairs for kind, pairs in selection["pairs"].items()},
        "cosine_summary": summaries,
        "gradient_coverage_by_pair_type": gradient_coverage,
        "case_observations": case_observations,
        "pair_observations": pair_observations,
        "background_response_direction_by_frozen_quality": background_groups,
        "background_response_direction_cases": response_direction,
        "zero_gradient_case_count": int(sum(row["gradient_status"] == "zero_gradient" for row in case_observations)),
        "no_candidate_case_count": int(sum(row["gradient_status"] == "no_candidate_window" for row in case_observations)),
        "state_invariance": {
            "trainable_parameters_unchanged": parameter_hash_before == parameter_hash_after,
            "optimizer_state_unchanged": optimizer_hash_before == optimizer_hash_after,
            "all_rng_streams_unchanged": _rng_states_equal(rng_before, rng_after),
            "parameter_state_sha256_before": parameter_hash_before,
            "parameter_state_sha256_after": parameter_hash_after,
            "optimizer_state_sha256_before": optimizer_hash_before,
            "optimizer_state_sha256_after": optimizer_hash_after,
            "shared_reference_bank": str(bank_path) if bank_path is not None else None,
            "shared_reference_bank_sha256": _sha256(bank_path) if bank_path is not None else None,
        },
    }
    if not all(payload["state_invariance"][key] for key in
               ("trainable_parameters_unchanged", "optimizer_state_unchanged", "all_rng_streams_unchanged")):
        raise RuntimeError("Read-only G0 conflict probe changed training state, optimizer, or RNG")
    _atomic_json(target_path, payload)
    return payload
