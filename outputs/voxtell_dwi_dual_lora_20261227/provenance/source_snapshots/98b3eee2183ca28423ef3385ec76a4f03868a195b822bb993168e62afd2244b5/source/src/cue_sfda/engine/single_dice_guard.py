"""Fixed Train101 reliable-background references for G1/G2/G3 updates."""
from __future__ import annotations

import hashlib
import json
import math
import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from cue_sfda.engine.single_dice import guarded_delta, logmeanexp


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_name(path.name + f".{os.getpid()}.writing")
    try:
        with temporary.open("w", encoding="utf-8") as stream:
            json.dump(payload, stream, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.is_file() and not temporary.is_symlink():
            temporary.unlink()


def _window_view(views: np.ndarray, roi: tuple[slice, slice, slice],
                 window: tuple[slice, slice, slice]) -> np.ndarray:
    shape = tuple(int(axis.stop) - int(axis.start) for axis in window)
    result = np.zeros((views.shape[0], *shape), dtype=np.float32)
    src, dst = [], []
    for axis, roi_axis in zip(window, roi, strict=True):
        start = max(int(axis.start), int(roi_axis.start))
        stop = min(int(axis.stop), int(roi_axis.stop))
        if stop <= start:
            return result
        src.append(slice(start - int(roi_axis.start), stop - int(roi_axis.start)))
        dst.append(slice(start - int(axis.start), stop - int(axis.start)))
    result[(slice(None), *dst)] = views[(slice(None), *src)]
    return result


def _window_record(case_id: str, window_index: int, window: tuple[slice, slice, slice],
                   points: torch.Tensor, features: torch.Tensor, classifier: torch.Tensor,
                   score0: float, eligible_count: int, mean_logit: float,
                   geometry_hash: str) -> dict[str, Any]:
    return {
        "case_id": case_id,
        "window_index": int(window_index),
        "window": [[int(axis.start), int(axis.stop)] for axis in window],
        "points": points.to(dtype=torch.int32, device="cpu"),
        "features_w": features.to(dtype=torch.float32, device="cpu"),
        "classifier_w": classifier.to(dtype=torch.float32, device="cpu"),
        "score0": float(score0),
        "eligible_count": int(eligible_count),
        "mean_logit": float(mean_logit),
        "geometry_hash": geometry_hash,
    }


def _native_reconstruction_error(reconstructed: torch.Tensor, logits: torch.Tensor) -> float:
    """Compare the prompt-free D5 point product with VoxTell's single-prompt logits."""
    if logits.ndim != reconstructed.ndim + 1 or logits.shape[1] != 1:
        raise ValueError("Expected logits [B,1,H,W,D] and reconstruction [B,H,W,D]")
    native_logits = logits[:, 0].float()
    if native_logits.shape != reconstructed.shape:
        raise ValueError(
            f"D5 reconstruction geometry differs from logits: "
            f"{tuple(reconstructed.shape)} vs {tuple(native_logits.shape)}"
        )
    if reconstructed.numel() == 0:
        return 0.0
    return float((reconstructed.float() - native_logits).abs().max().detach().cpu())


def _forward_with_d5_classifier(model, source, patch: torch.Tensor, prompt_embedding: torch.Tensor):
    """Return the classifier tensor actually consumed by the D5 mask head.

    Capturing the projection output from the forward avoids a second projection
    call whose rounding or module state could differ from the value used to
    produce the native logits. The hook is temporary and preserves the live
    autograd graph for G1/G2/G3 response gradients.
    """
    captured: list[torch.Tensor] = []

    def capture(_module, _inputs, output):
        captured.append(output)

    handle = source.project_to_decoder_channels[0].register_forward_hook(capture)
    try:
        result = model(
            patch,
            prompt_embedding,
            return_features=True,
            return_diagnostics=True,
        )
    finally:
        handle.remove()
    if len(captured) != 1:
        raise RuntimeError(
            "Expected the D5 classifier projection exactly once in a single-prompt forward; "
            f"captured {len(captured)} outputs"
        )
    return result, captured[0]


def _native_d5_product(features: torch.Tensor, classifier: torch.Tensor) -> torch.Tensor:
    """Recreate VoxTell's native channel sum without changing AMP dtypes."""
    if features.ndim != 5 or classifier.ndim != 3 or classifier.shape[1] != 1:
        raise ValueError("Expected D5 features [B,C,H,W,D] and classifier [B,1,C]")
    return torch.einsum("bchwd,bc->bhwd", features, classifier[:, 0])


def _d5_logit_decomposition(features_w: torch.Tensor, classifier_w: torch.Tensor,
                           features_student: torch.Tensor,
                           classifier_student: torch.Tensor) -> dict[str, float]:
    """Summarize exact W-to-student D5 logit changes by space, class, and interaction."""
    if (features_w.ndim != 2 or features_student.shape != features_w.shape or
            classifier_w.ndim != 1 or classifier_student.shape != classifier_w.shape or
            features_w.shape[1] != classifier_w.numel()):
        raise ValueError("D5 decomposition expects aligned [K,C] features and [C] classifiers")
    f_w = features_w.float()
    f_s = features_student.float()
    w_w = classifier_w.float()
    w_s = classifier_student.float()
    delta_f = f_s - f_w
    delta_w = w_s - w_w
    components = {
        "spatial": (delta_f * w_w).sum(dim=1),
        "classifier": (f_w * delta_w).sum(dim=1),
        "interaction": (delta_f * delta_w).sum(dim=1),
    }
    baseline = (f_w * w_w).sum(dim=1)
    student = (f_s * w_s).sum(dim=1)
    reconstructed_delta = torch.stack(tuple(components.values())).sum(dim=0)
    residual = student - baseline - reconstructed_delta
    result = {"residual_max_abs": float(residual.abs().max().cpu()) if residual.numel() else 0.0}
    for name, values in components.items():
        values = values.detach().float()
        result[f"{name}_mean"] = float(values.mean().cpu()) if values.numel() else 0.0
        result[f"{name}_median"] = float(values.median().cpu()) if values.numel() else 0.0
        result[f"{name}_rms"] = float(values.square().mean().sqrt().cpu()) if values.numel() else 0.0
        result[f"{name}_max_abs"] = float(values.abs().max().cpu()) if values.numel() else 0.0
    return result


def build_reference_bank(config: dict, runtime, train_cases: list, route: dict[str, str],
                         output_dir: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Select one frozen, sparse W reference per eligible High Train101 case."""
    import csv

    output_dir = output_dir.resolve()
    bank_path = output_dir / "reference_bank.pt"
    manifest_path = output_dir / "reference_bank_manifest.json"
    supervision = Path(config["local_dice"]["cache_dir"]).resolve()
    view_root = Path(config["local_dice"]["view_cache_dir"]).resolve()
    view_manifest_path = view_root.parent / "experiment_manifest.json"
    supervision_manifest_path = supervision.parent / "manifest.json"
    reference_checkpoint = Path(config["assets"]["reference_checkpoint"]).resolve()
    split_path = Path(config["data"]["split_json"]).resolve()
    manifest = json.loads(supervision_manifest_path.read_text(encoding="utf-8"))
    view_manifest = json.loads(view_manifest_path.read_text(encoding="utf-8"))
    checkpoint_hash = _sha256(reference_checkpoint)
    split_hash = _sha256(split_path)
    input_identity = {
        "schema": "single-dice-reference-bank-input-v1",
        "checkpoint_sha256": checkpoint_hash,
        "split_sha256": split_hash,
        "supervision_manifest_sha256": _sha256(supervision_manifest_path),
        "view_manifest_sha256": _sha256(view_manifest_path),
        "high_case_ids": [case.name for case in train_cases if route.get(case.name) == "high"],
        "prompts": ["liver cancer", "liver tumor", "HCC", "hepatocellular carcinoma"],
        "selection": "valid & reliable_bg & four prompts < 0.5 & native W logit < 0; top 128",
        "max_points": 128,
    }
    identity_hash = hashlib.sha256(json.dumps(input_identity, sort_keys=True,
                                             separators=(",", ":")).encode()).hexdigest()
    if bank_path.is_file() and manifest_path.is_file():
        saved_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if saved_manifest.get("input_identity_hash") != identity_hash:
            raise ValueError("Existing reliable-background reference bank has different source identity")
        if saved_manifest.get("reference_bank_sha256") != _sha256(bank_path):
            raise ValueError("Reliable-background reference bank hash mismatch")
        bank = torch.load(bank_path, map_location="cpu", weights_only=True)
        if not isinstance(bank, list) or len(bank) != int(saved_manifest.get("reference_count", -1)):
            raise ValueError("Reliable-background reference bank is incomplete")
        return bank, saved_manifest

    patch_size = tuple(int(value) for value in config["data"]["patch_size"])
    store = runtime_store(config, patch_size)
    source = runtime.model.source_model
    use_amp = bool(config["model"].get("amp", True)) and runtime.device.type == "cuda"
    high_cases = [case for case in train_cases if route.get(case.name) == "high"]
    if len(high_cases) != 59:
        raise ValueError(f"Expected frozen Train101 High59 route, found {len(high_cases)}")
    references: list[dict[str, Any]] = []
    skipped: list[dict[str, str]] = []
    was_training = runtime.model.training
    runtime.model.eval()
    runtime.model.clear_forward_context()
    try:
        for case in high_cases:
            stem = case.name.removesuffix(".nii.gz")
            supervision_path = supervision / f"{stem}.npz"
            view_path = view_root / f"{stem}.npz"
            if not supervision_path.is_file() or not view_path.is_file():
                raise FileNotFoundError(f"Fixed W reference inputs missing for {case.name}")
            with np.load(supervision_path, allow_pickle=False) as archive:
                valid = archive["valid"].astype(bool, copy=False)
                reliable_bg = archive["reliable_bg"].astype(bool, copy=False)
                supervision_meta = json.loads(str(archive["metadata"].item()))
            with np.load(view_path, allow_pickle=False) as archive:
                prompt_views = archive["prompt_views"].astype(np.float32, copy=False)
                view_meta = json.loads(str(archive["metadata"].item()))
            if (supervision_meta.get("case_id") != case.name or view_meta.get("case_id") != case.name
                    or supervision_meta.get("checkpoint_sha256") != checkpoint_hash
                    or view_meta.get("model_identity") != checkpoint_hash
                    or supervision_meta.get("gt_used") is not False or view_meta.get("label_free") is not True):
                raise ValueError(f"W reference cache identity or label-free contract mismatch for {case.name}")
            roi = tuple(slice(int(a), int(b)) for a, b in view_meta["roi_slicer"])
            volume, windows = store.sliding_window(case, float(config["evaluation"]["tile_step_size"]))
            padded_shape = tuple(int(value) for value in volume.shape[-3:])
            if valid.shape != padded_shape or reliable_bg.shape != padded_shape:
                raise ValueError(f"Reliable-background geometry differs from W windows for {case.name}")
            if prompt_views.ndim != 4 or prompt_views.shape[0] != 4:
                raise ValueError(f"Expected four ordered prompt views for {case.name}")
            best = None
            for window_index, window in enumerate(windows):
                window_valid = valid[window]
                window_bg = reliable_bg[window]
                if not bool(np.logical_and(window_valid, window_bg).any()):
                    continue
                prompt_patch = _window_view(prompt_views, roi, window)
                all_prompt_bg = np.all(prompt_patch < 0.5, axis=0)
                eligible = np.logical_and(np.logical_and(window_valid, window_bg), all_prompt_bg)
                del prompt_patch, all_prompt_bg, window_valid, window_bg
                if not bool(eligible.any()):
                    del eligible
                    continue
                patch = store.extract_patch(volume, window).unsqueeze(0).to(runtime.device, non_blocking=True)
                devices = [runtime.device.index or 0] if runtime.device.type == "cuda" else []
                with torch.random.fork_rng(devices=devices):
                    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                        (logits, diagnostics), classifier_tokens = _forward_with_d5_classifier(
                            runtime.model, source, patch, runtime.embedding
                        )
                    features_native = diagnostics["d5_pre_head"][:, 0]
                    reconstructed = _native_d5_product(features_native, classifier_tokens)
                if logits.shape[1] != 1 or features_native.shape[-3:] != tuple(logits.shape[-3:]):
                    raise ValueError("Native D5 features do not align with single-prompt logits")
                reconstruction_error = _native_reconstruction_error(reconstructed, logits)
                if reconstruction_error > 1e-4:
                    raise RuntimeError(f"F_W^T w_W does not reconstruct W logits ({reconstruction_error:.3g})")
                features = features_native.float()
                classifier = classifier_tokens[:, 0].float()
                logits_np = logits[0, 0].float().cpu().numpy()
                eligible &= logits_np < 0.0
                flat = np.flatnonzero(eligible)
                eligible_count = int(flat.size)
                if eligible_count:
                    flat_logits = logits_np.reshape(-1)[flat]
                    take = min(128, eligible_count)
                    local = np.argpartition(flat_logits, eligible_count - take)[eligible_count - take:]
                    local = local[np.argsort(flat_logits[local])[::-1]]
                    chosen_flat = flat[local]
                    chosen_logits = flat_logits[local]
                    coords_np = np.stack(np.unravel_index(chosen_flat, logits_np.shape), axis=1)
                    coords = torch.as_tensor(coords_np, dtype=torch.long, device=runtime.device)
                    selected_f = features[0, :, coords[:, 0], coords[:, 1], coords[:, 2]].T.contiguous()
                    selected_w = classifier[0].contiguous()
                    point_logits = (selected_f * selected_w[None]).sum(dim=1)
                    score0 = float(logmeanexp(point_logits).cpu())
                    geometry_payload = {
                        "case_id": case.name,
                        "window_index": int(window_index),
                        "window": [[int(axis.start), int(axis.stop)] for axis in window],
                        "roi": [[int(axis.start), int(axis.stop)] for axis in roi],
                        "points": coords_np.tolist(),
                    }
                    geometry_hash = hashlib.sha256(json.dumps(
                        geometry_payload, sort_keys=True, separators=(",", ":")
                    ).encode()).hexdigest()
                    candidate = _window_record(
                        case.name, window_index, window,
                        torch.as_tensor(coords_np, dtype=torch.int32), selected_f.detach().cpu(),
                        selected_w.detach().cpu(), score0, eligible_count,
                        float(np.mean(chosen_logits)), geometry_hash,
                    )
                    key = (eligible_count, float(np.mean(chosen_logits)), -window_index)
                    if best is None or key > best[0]:
                        best = (key, candidate)
                runtime.model.clear_forward_context()
                del patch, logits, diagnostics, features, classifier, reconstructed, logits_np, eligible
                if runtime.device.type == "cuda":
                    torch.cuda.empty_cache()
            if best is None:
                skipped.append({"case_id": case.name, "reason": "no reliable four-prompt negative voxel"})
            else:
                references.append(best[1])
    finally:
        runtime.model.clear_forward_context()
        runtime.model.train(was_training)
    if not references:
        raise RuntimeError("No eligible High-case reliable-background reference windows were found")
    temporary = bank_path.with_name(bank_path.name + f".{os.getpid()}.writing")
    try:
        torch.save(references, temporary)
        with temporary.open("rb") as stream:
            os.fsync(stream.fileno())
        checked = torch.load(temporary, map_location="cpu", weights_only=True)
        if len(checked) != len(references):
            raise IOError("Reference-bank write verification failed")
        os.replace(temporary, bank_path)
    finally:
        if temporary.is_file() and not temporary.is_symlink():
            temporary.unlink()
    result_manifest = {
        **input_identity,
        "input_identity_hash": identity_hash,
        "reference_bank_sha256": _sha256(bank_path),
        "reference_count": len(references),
        "high_case_count": len(high_cases),
        "covered_high_case_count": len(references),
        "skipped_high_cases": skipped,
        "references": [{key: value for key, value in record.items() if key not in {"points", "features_w", "classifier_w"}}
                       for record in references],
    }
    _atomic_json(manifest_path, result_manifest)
    return references, result_manifest


def runtime_store(config: dict, patch_size: tuple[int, int, int]):
    from cue_sfda.dataset_io import TargetVolumeStore
    return TargetVolumeStore(patch_size)


class ReferenceResponseGuard:
    """Apply a G1/G2 local first-order response constraint or G3 length match."""

    def __init__(self, bank: list[dict[str, Any]], train_cases: list, store,
                 prompt_embedding: torch.Tensor, variant: str, seed: int,
                 tile_step_size: float) -> None:
        if variant not in {"G1", "G2", "G3"}:
            raise ValueError(f"Unsupported response guard: {variant}")
        if not bank:
            raise ValueError("Response guard needs at least one fixed reference window")
        self.bank = bank
        self.by_name = {case.name: case for case in train_cases}
        self.store = store
        self.prompt_embedding = prompt_embedding
        self.variant = variant
        self.tile_step_size = float(tile_step_size)
        self.order = list(range(len(bank)))
        random.Random(int(seed) + 9_000_301).shuffle(self.order)

    def pick(self, successful_step: int, training_case_id: str) -> dict[str, Any]:
        base = int(successful_step) % len(self.order)
        for offset in range(len(self.order)):
            record = self.bank[self.order[(base + offset) % len(self.order)]]
            if record["case_id"] != training_case_id:
                return record
        return self.bank[self.order[base]]

    def load_patch(self, record: dict[str, Any], device: torch.device) -> torch.Tensor:
        case = self.by_name[str(record["case_id"])]
        volume, windows = self.store.sliding_window(case, self.tile_step_size)
        index = int(record["window_index"])
        if index < 0 or index >= len(windows):
            raise ValueError("Reference-window index is outside its fixed geometry")
        window = windows[index]
        stored = record["window"]
        if stored != [[int(axis.start), int(axis.stop)] for axis in window]:
            raise ValueError("Reference-window geometry changed since bank creation")
        return self.store.extract_patch(volume, window).unsqueeze(0).to(device, non_blocking=True)

    def score_and_gradient(self, model, record: dict[str, Any], patch: torch.Tensor,
                           parameters: list[torch.nn.Parameter], variant: str,
                           *, with_gradient: bool) -> tuple[float, list[torch.Tensor] | None, dict[str, float]]:
        if variant not in {"G1", "G2", "G3"}:
            raise ValueError(f"Unsupported response variant: {variant}")
        source = model.source_model
        was_training = model.training
        model.eval()
        checkpoint_state = []
        if with_gradient:
            decoder = getattr(source, "decoder", None)
            if decoder is not None:
                for block in (*decoder.stages, *decoder.transpconvs):
                    if hasattr(block, "force_checkpoint"):
                        checkpoint_state.append((block, block.force_checkpoint))
                        block.force_checkpoint = True
        model.clear_forward_context()
        coords = record["points"].to(device=patch.device, dtype=torch.long)
        amp = patch.device.type == "cuda"
        devices = [patch.device.index or 0] if patch.device.type == "cuda" else []
        try:
            with torch.random.fork_rng(devices=devices):
                with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                    (logits, diagnostics), classifier_tokens = _forward_with_d5_classifier(
                        model, source, patch, self.prompt_embedding
                    )
                features_native = diagnostics["d5_pre_head"][:, 0]
                reconstructed = _native_d5_product(features_native, classifier_tokens)
            reconstruction_error = _native_reconstruction_error(reconstructed, logits)
            if reconstruction_error > 1e-4:
                raise RuntimeError(f"Student F^T w does not reconstruct native logits: {reconstruction_error:.3g}")
            features = features_native.float()
            classifier = classifier_tokens[:, 0].float()
            dynamic_features = features[0, :, coords[:, 0], coords[:, 1], coords[:, 2]].T.contiguous()
            dynamic_classifier = classifier[0]
            if variant in {"G2", "G3"}:
                selected_features = record["features_w"].to(device=patch.device, dtype=torch.float32)
            else:
                selected_features = dynamic_features
            values = (selected_features * dynamic_classifier[None]).sum(dim=1)
            score = logmeanexp(values)
            score_value = float(score.detach().cpu())
            gradients = None
            if with_gradient:
                raw = torch.autograd.grad(score, parameters, allow_unused=True, retain_graph=False)
                gradients = [torch.zeros_like(parameter) if value is None else value.detach().float()
                             for parameter, value in zip(parameters, raw, strict=True)]
            with torch.no_grad():
                decomposition = _d5_logit_decomposition(
                    record["features_w"].to(device=patch.device, dtype=torch.float32),
                    record["classifier_w"].to(device=patch.device, dtype=torch.float32),
                    dynamic_features.detach().float(), dynamic_classifier.detach().float(),
                )
            return score_value, gradients, {"reconstruction_error": (reconstruction_error
                                                                       if math.isfinite(reconstruction_error) else None),
                                            "point_count": int(coords.shape[0]),
                                            "d5_decomposition": decomposition}
        finally:
            for block, previous in checkpoint_state:
                block.force_checkpoint = previous
            model.clear_forward_context()
            model.train(was_training)

    def prepare(self, model, record: dict[str, Any], patch: torch.Tensor,
                parameters: list[torch.nn.Parameter]) -> dict[str, Any]:
        score, gradients, detail = self.score_and_gradient(
            model, record, patch, parameters, self.variant, with_gradient=True
        )
        if gradients is None:
            raise RuntimeError("Response-gradient computation returned no gradient list")
        score0 = float(record["score0"])
        finite_score = math.isfinite(score)
        if not finite_score:
            gradients = [torch.full_like(value, float("nan")) for value in gradients]
        return {"score_before": (score if finite_score else None), "raw_score_before": score,
                "score0": score0,
                "budget": max(0.0, score0 - score) if finite_score else 0.0,
                "gradients": gradients,
                "reference_case_id": str(record["case_id"]),
                "reference_window_index": int(record["window_index"]),
                "geometry_hash": str(record["geometry_hash"]), **detail}

    @torch.no_grad()
    def apply(self, model, parameters: list[torch.nn.Parameter], old: list[torch.Tensor],
              context: dict[str, Any], record: dict[str, Any], patch: torch.Tensor) -> dict[str, Any]:
        proposal = [parameter.detach().float() - before.float()
                    for parameter, before in zip(parameters, old, strict=True)]
        final_delta, metrics = guarded_delta(
            proposal, context["gradients"], context["budget"], variant=self.variant
        )
        for parameter, before, delta in zip(parameters, old, final_delta, strict=True):
            parameter.copy_(before + delta.to(dtype=parameter.dtype))
        after, _, after_detail = self.score_and_gradient(
            model, record, patch, parameters, self.variant, with_gradient=False
        )
        before_value = context["score_before"]
        after_value = after if math.isfinite(after) else None
        return {**metrics, "score_before": before_value, "score_after": after_value,
                "score0": context["score0"],
                "actual_change": (after - before_value if after_value is not None and before_value is not None else None),
                "linear_budget": context["budget"],
                "reference_case_id": context["reference_case_id"],
                "reference_window_index": context["reference_window_index"],
                "geometry_hash": context["geometry_hash"],
                "reconstruction_error": context["reconstruction_error"],
                "point_count": context["point_count"],
                "d5_decomposition_before": context["d5_decomposition"],
                "d5_decomposition_after": after_detail["d5_decomposition"]}
