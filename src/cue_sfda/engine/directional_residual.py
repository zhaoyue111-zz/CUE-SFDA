from __future__ import annotations

import csv
import contextlib
import fcntl
import hashlib
import json
import logging
import os
import random
import resource
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from cue_sfda.data import TargetVolumeStore, load_split
from cue_sfda.engine.ema_self_training import METRICS, _write_csv
from cue_sfda.engine.p3a_stage2 import (
    PROMPTS,
    _case_id,
    _directional_consensus,
    _pad_roi,
)
from cue_sfda.evaluation import binary_metrics_full
from cue_sfda.modeling.lora import load_lora_state_dict, lora_disabled
from cue_sfda.utils import save_json


def prepare_test_gate_cache(config: dict, test_cases, cache_dir: str | Path, device: int) -> dict:
    """Generate frozen-source, label-free test gates. Never reads GT or trains."""
    from cue_sfda.config import load_config
    from cue_sfda.method.augmentations import StrongViewGenerator
    from cue_sfda.modeling.voxtell import build_runtime, load_prompt_embedding

    output = Path(cache_dir).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    lock_path = output / ".test_gate_generation.lock"
    prompt_cache = Path(config["p3a_directional"]["prompt_cache_dir"]).expanduser().resolve()
    with lock_path.open("a+") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        missing = [case for case in test_cases if not (output / f"{_case_id(case.name)}.npz").is_file()]
        if not missing:
            for case in test_cases:
                _load_test_gate_data(case, output)
            manifest = {
                "split": "test44", "case_count": len(test_cases), "generated_now": 0,
                "cache_schema": "p3a-directional-gates-v1", "gt_used": False,
                "train_cache_dir": str(Path(config["p3a_directional"]["train_gate_cache_dir"]).resolve()),
            }
            if not (output / "manifest.json").is_file():
                save_json(manifest, output / "manifest.json")
            return {"generated": 0, "existing": len(test_cases), "cache_dir": str(output)}
        config["experiment"]["gpu_id"] = int(device)
        runtime = build_runtime(config, prompt_cache)
        for parameter in runtime.model.parameters():
            parameter.requires_grad_(False)
        runtime.model.eval()
        embeddings = {PROMPTS[0]: runtime.embedding}
        embeddings.update({
            prompt: load_prompt_embedding(config, prompt, prompt_cache, runtime.device)
            for prompt in PROMPTS[1:]
        })
        store = TargetVolumeStore(tuple(int(value) for value in config["data"]["patch_size"]), cache_size=1)
        source_views_path = Path(config["p3a_directional"]["source_views_config"]).expanduser()
        if not source_views_path.is_absolute():
            source_views_path = Path(__file__).resolve().parents[2] / source_views_path
        source_views_config = load_config(source_views_path)
        if int(source_views_config["method"]["num_views"]) != 10:
            raise ValueError("Resolved historical source-view config must use 10 Image views")
        views = StrongViewGenerator(source_views_config["method"],
                                    int(source_views_config["experiment"]["seed"]) + 1)
        amp = bool(config["model"].get("amp", True)) and runtime.device.type == "cuda"
        from scripts.run_image_level_benchmark import predict_group
        generated = 0
        for case in sorted(missing, key=lambda row: row.name):
            target = output / f"{_case_id(case.name)}.npz"
            if target.exists():
                with np.load(target, allow_pickle=False) as z:
                    if str(json.loads(str(z["metadata"].item())).get("case_id")) == case.name:
                        continue
                target.unlink()
            volume, slicers, geometry = store.sliding_window_with_geometry(
                case, float(config["train"]["tile_step_size"])
            )
            original = predict_group(runtime, store, volume, slicers, geometry,
                                     embeddings[PROMPTS[0]], amp)[0]
            image_views = predict_group(runtime, store, volume, slicers, geometry,
                                        embeddings[PROMPTS[0]], amp, views, 10)
            prompt_views = np.concatenate([
                predict_group(runtime, store, volume, slicers, geometry, embeddings[prompt], amp)
                for prompt in PROMPTS
            ], axis=0)
            pe = p3a_pe_from_views(image_views, prompt_views)
            masks = build_label_free_gates(original, prompt_views, pe)
            metadata = {
                "case_id": case.name,
                "roi_shape": list(geometry["roi_shape"]),
                "padded_shape": list(geometry["padded_shape"]),
                "roi_slicer": [[int(item.start or 0), int(item.stop)] for item in geometry["roi_slicer"]],
                "spacing": list(geometry["spacing"]),
                "source_model": str(Path(config["model"]["model_dir"]).resolve() / "checkpoint_final.pth"),
                "source_lora": "disabled_frozen_source",
                "prompt_order": PROMPTS,
                "test_cache_only": True,
                "cache_schema": "p3a-directional-gates-v1",
            }
            payload = build_case_gate_payload(original, image_views, prompt_views, pe, metadata)
            temp = target.with_suffix(f".npz.{os.getpid()}.tmp")
            with temp.open("wb") as handle:
                np.savez_compressed(handle, **payload)
                handle.flush(); os.fsync(handle.fileno())
            temp.replace(target)
            generated += 1
        manifest = {
            "split": "test44", "case_count": len(test_cases), "generated_now": generated,
            "cache_schema": "p3a-directional-gates-v1", "gt_used": False,
            "train_cache_dir": str(Path(config["p3a_directional"]["train_gate_cache_dir"]).resolve()),
        }
        save_json(manifest, output / "manifest.json")
        return {"generated": generated, "existing": len(test_cases) - generated, "cache_dir": str(output)}


def _load_test_gate_data(case, cache_dir: str | Path) -> dict:
    path = Path(cache_dir) / f"{_case_id(case.name)}.npz"
    if not path.is_file():
        raise FileNotFoundError(f"Test gate missing: {path}. Run prepare_test_gates.py before R1.")
    with np.load(path, allow_pickle=False) as z:
        metadata = json.loads(str(z["metadata"].item()))
        if metadata.get("case_id") != case.name or metadata.get("gt_used") is not False:
            raise ValueError(f"Invalid or label-dependent test gate cache: {path}")
        result = {key: z[key].copy() for key in z.files if key != "metadata"} | {"metadata": metadata}
    expected_shape = (1, *tuple(int(v) for v in metadata["padded_shape"]))
    for key in ("valid", "reliable", "uf", "ub", "s1_fp", "s1_fn"):
        if key not in result or result[key].shape != expected_shape:
            actual = result[key].shape if key in result else None
            raise ValueError(f"Test gate {key} geometry mismatch in {path}: expected {expected_shape}, got {actual}")
    if result["candidate_coords"].ndim != 2 or result["candidate_coords"].shape[1] != 3:
        raise ValueError(f"Invalid sparse candidate coordinate shape in {path}")
    if result["candidate_fields"].shape != (len(result["candidate_coords"]), 9):
        raise ValueError(f"Sparse feature rows do not align with candidates in {path}")
    if result["candidate_direction"].shape != (len(result["candidate_coords"]),):
        raise ValueError(f"Sparse direction rows do not align with candidates in {path}")
    if np.any((result["candidate_direction"] != -1) & (result["candidate_direction"] != 1)):
        raise ValueError(f"Invalid directional candidate code in {path}")
    return result


def _cache_to_case_fields(cache: dict) -> dict:
    coords = cache.get("candidate_coords", np.empty((0, 3), np.int32)).astype(np.int32, copy=False)
    fields = cache.get("candidate_fields", np.empty((0, 9), np.float16)).astype(np.float32, copy=False)
    codes = cache.get("candidate_direction", np.empty((0,), np.int8)).astype(np.int8, copy=False)
    return {
        "coords": coords, "fields": fields, "codes": codes,
        "g_fp": cache["s1_fp"].astype(bool, copy=False)[0],
        "g_fn": cache["s1_fn"].astype(bool, copy=False)[0],
        "reliable": cache["reliable"].astype(bool, copy=False)[0],
        "uf": cache["uf"].astype(bool, copy=False)[0],
        "ub": cache["ub"].astype(bool, copy=False)[0],
        "valid": cache["valid"].astype(bool, copy=False)[0],
        "metadata": cache["metadata"],
    }


def _select_direction(cache: dict, method: str):
    if method == "R1-FP" or method == "R-Direct-FP":
        keep = cache["codes"] < 0
    elif method == "R1-FN" or method == "R-Direct-FN":
        keep = cache["codes"] > 0
    elif method in {"R1-Both", "R-Direct-Both"}:
        keep = np.ones(len(cache["codes"]), dtype=bool)
    else:
        raise ValueError(f"Unknown residual direction method: {method}")
    selected = dict(cache)
    selected["coords"] = cache["coords"][keep]
    selected["fields"] = cache["fields"][keep]
    selected["codes"] = cache["codes"][keep]
    selected["g_fp"] = cache["g_fp"] if "FP" in method or "Both" in method else np.zeros_like(cache["g_fp"])
    selected["g_fn"] = cache["g_fn"] if "FN" in method or "Both" in method else np.zeros_like(cache["g_fn"])
    return selected


def _base_model_logits_and_d5(runtime, image: torch.Tensor, amp: bool):
    with torch.no_grad():
        context = torch.autocast("cuda", dtype=torch.float16, enabled=amp)
        with context:
            logits, d5 = runtime.model(image, runtime.embedding, return_features=True)
    if d5.shape[1] != 32:
        raise ValueError(f"Expected actual D5 pre-head channels=32, got {d5.shape[1]}")
    if tuple(d5.shape[-3:]) != tuple(image.shape[-3:]):
        raise ValueError(
            f"Sparse D5 coordinates require native input-grid alignment: "
            f"image={tuple(image.shape[-3:])}, D5={tuple(d5.shape[-3:])}"
        )
    if tuple(logits.shape[-3:]) != tuple(image.shape[-3:]):
        raise ValueError(f"Base logits are not input-grid aligned: {tuple(logits.shape)} vs {tuple(image.shape)}")
    return logits.detach(), d5.detach()


def _sparse_patch_rows(cache: dict, slicer):
    coords = cache["coords"]
    if not len(coords):
        return np.empty((0, 3), np.int64), np.empty((0, 9), np.float32), np.empty((0,), np.int8)
    starts = np.asarray([int(item.start) for item in slicer])
    stops = np.asarray([int(item.stop) for item in slicer])
    keep = np.all((coords >= starts) & (coords < stops), axis=1)
    return coords[keep].astype(np.int64) - starts, cache["fields"][keep], cache["codes"][keep]


def sparse_residual_forward(head, logits, d5, cache, slicer, device):
    local, scalar_fields, codes = _sparse_patch_rows(cache, slicer)
    if not len(local):
        return local, logits.new_empty((0, 1)), logits.new_empty((0, 1))
    d, h, w = (torch.as_tensor(local[:, axis], device=device, dtype=torch.long) for axis in range(3))
    sparse_d5 = d5[0, :, d, h, w].transpose(0, 1)
    base = logits[0, 0, d, h, w][:, None]
    fields = torch.as_tensor(scalar_fields, device=device, dtype=torch.float32)
    inputs = assemble_residual_inputs(sparse_d5, base, fields)
    direction = torch.as_tensor(codes, device=device, dtype=torch.int8)[:, None]
    delta = head(inputs, direction)
    return local, base, delta


def _loss_for_residual_logits(base, delta, codes):
    if not len(codes):
        return (base.sum() + delta.sum()) * 0.0
    return masked_directional_bce(base + delta, codes)


class R1ResidualExperiment:
    def __init__(self, config, runtime, train_cases, method, output_dir, logger):
        self.config = config
        self.runtime = runtime
        self.train_cases = train_cases
        self.method = method
        self.output_dir = Path(output_dir).resolve()
        self.logger = logger
        self.device = runtime.device
        self.settings = config["p3a_directional"]
        self.base_checkpoint = Path(config["p3a_stage2"]["base_checkpoint"]).resolve()
        if not self.base_checkpoint.is_file():
            raise FileNotFoundError(f"Required P3a@300 checkpoint missing: {self.base_checkpoint}")
        self.base_sha256 = sha256_file(self.base_checkpoint)
        base_payload = torch.load(self.base_checkpoint, map_location="cpu", weights_only=False)
        if int(base_payload.get("iteration", -1)) != 300:
            raise ValueError("R1 requires exactly historical P3a iteration 300")
        load_lora_state_dict(runtime.model, base_payload["student_lora_state"])
        for parameter in runtime.model.parameters():
            parameter.requires_grad_(False)
        runtime.model.eval()
        if any(parameter.requires_grad for parameter in runtime.model.parameters()):
            raise AssertionError("Base VoxTell/LoRA parameters must all be frozen for R1")
        self.head = SpatialResidualHead().to(self.device)
        self.optimizer = torch.optim.AdamW(
            self.head.parameters(), lr=float(config["train"]["learning_rate"]),
            weight_decay=float(config["train"]["weight_decay"]),
        )
        self.amp = bool(config["model"].get("amp", True)) and self.device.type == "cuda"
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.amp)
        self.store = TargetVolumeStore(tuple(int(x) for x in config["data"]["patch_size"]), cache_size=2)
        self.tile_step = float(config["train"]["tile_step_size"])
        self.successful_steps = 0
        self.generator = torch.Generator(device="cpu")
        rng = base_payload.get("rng_state", {})
        if "sampler" in rng:
            self.generator.set_state(rng["sampler"])
        else:
            self.generator.manual_seed(int(config["experiment"]["seed"]))
        self.python_rng = random.getstate()
        self.numpy_rng = np.random.get_state()
        self.torch_rng = torch.get_rng_state()
        self.cuda_rng = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        self.max_candidate_cases = 0
        self.candidate_cases_seen: set[str] = set()

    def _case_cache(self, case):
        return _load_train_gate_data(case, self.config)

    def train_iteration(self, case):
        cache = _select_direction(self._case_cache(case), self.method)
        volume, slicers = self.store.sliding_window(case, self.tile_step)
        if tuple(volume.shape[-3:]) != tuple(cache["g_fp"].shape):
            raise ValueError(f"Gate/image padded shape mismatch for {case.name}")
        self.optimizer.zero_grad(set_to_none=True)
        losses = []
        candidate_patch_voxels = 0
        seen_coords = set()
        amp_skips = 0
        max_grad = 0.0
        actual_d5_shape = None
        for slicer in slicers:
            local, scalar, codes = _sparse_patch_rows(cache, slicer)
            if not len(local):
                continue
            image = self.store.extract_patch(volume, slicer).unsqueeze(0).to(self.device, non_blocking=True)
            logits, d5 = _base_model_logits_and_d5(self.runtime, image, self.amp)
            actual_d5_shape = tuple(int(v) for v in d5.shape[1:])
            d, h, w = (torch.as_tensor(local[:, axis], device=self.device, dtype=torch.long) for axis in range(3))
            sparse_d5 = d5[0, :, d, h, w].transpose(0, 1)
            base = logits[0, 0, d, h, w][:, None]
            fields = torch.as_tensor(scalar, device=self.device, dtype=torch.float32)
            inputs = assemble_residual_inputs(sparse_d5, base, fields)
            direction = torch.as_tensor(codes, device=self.device, dtype=torch.int8)[:, None]
            delta = self.head(inputs, direction)
            loss = masked_directional_bce(base + delta, direction)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite {self.method} loss for {case.name}")
            self.scaler.scale(loss).backward()
            losses.append(float(loss.detach()))
            candidate_patch_voxels += len(codes)
            starts = [int(item.start) for item in slicer]
            seen_coords.update(tuple((local + np.asarray(starts)).tolist()[i]) for i in range(len(local)))

        step = False
        if losses:
            self.scaler.unscale_(self.optimizer)
            for parameter in self.head.parameters():
                if parameter.grad is not None:
                    parameter.grad.div_(len(losses))
            grad_norm = torch.nn.utils.clip_grad_norm_(
                self.head.parameters(), float(self.config["train"]["max_grad_norm"])
            )
            max_grad = float(grad_norm)
            from cue_sfda.high_selection.amp import scaler_will_skip_step
            will_skip = scaler_will_skip_step(self.scaler, self.optimizer)
            self.scaler.step(self.optimizer)
            self.scaler.update()
            step = not will_skip
            amp_skips = int(will_skip)
            if step:
                self.successful_steps += 1
                self.candidate_cases_seen.add(case.name)
        else:
            self.optimizer.zero_grad(set_to_none=True)
        return {
            "case_id": case.name, "patch_count": len(slicers), "effective_patches": len(losses),
            "candidate_patch_voxels": candidate_patch_voxels,
            "candidate_unique_voxels": len(seen_coords),
            "gate_skipped_empty_patches": len(slicers) - len(losses),
            "loss": float(np.mean(losses)) if losses else 0.0,
            "optimizer_step_executed": int(step), "amp_overflow_skips": amp_skips,
            "successful_optimizer_steps": self.successful_steps,
            "gradient_norm_before_clipping": max_grad,
            "candidate_cases_with_update": len(self.candidate_cases_seen),
            "d5_channels": 32 if actual_d5_shape else 0,
            "d5_spatial_shape": "x".join(str(v) for v in actual_d5_shape[-3:]) if actual_d5_shape else "",
            "d5_coordinate_mapping": "identity sparse indices on native input/tile grid",
            "gpu_peak_allocated_bytes": int(torch.cuda.max_memory_allocated(self.device)) if self.device.type == "cuda" else 0,
            "cpu_maxrss_bytes": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024),
        }

    def save_checkpoint(self, path: Path, global_iteration: int):
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "format_version": 1, "method": self.method,
            "global_iteration": int(global_iteration),
            "residual_head_state_dict": self.head.state_dict(),
            "optimizer_state": self.optimizer.state_dict(),
            "scaler_state": self.scaler.state_dict(),
            "successful_optimizer_steps": self.successful_steps,
            "rng_state": {
                "sampler": self.generator.get_state(),
                "python": random.getstate(), "numpy": np.random.get_state(),
                "torch": torch.get_rng_state(),
                "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            },
            "base_checkpoint_path": str(self.base_checkpoint),
            "base_checkpoint_sha256": self.base_sha256,
            "input_features": {
                "d5_pre_head_channels": 32, "d5_grid": "native_192x192x192_tile",
                "scalar_fields": ["z_base", "p0", "p_liver_tumor", "p_HCC",
                    "p_hepatocellular_carcinoma", "pixel_PE", "s_fg", "s_bg", "UF", "UB"],
                "alignment": "original cropped image tiles; same coordinates as fixed gate masks",
            },
            "gate_config": {"method": self.method, "source": "cached S1 prompt consensus", "gt_used": False},
            "cache_schema": "p3a-directional-gates-v1",
            "config": self.config,
        }
        temporary = path.with_suffix(path.suffix + ".tmp")
        torch.save(payload, temporary)
        temporary.replace(path)

    def restore(self, path: Path):
        payload = torch.load(path, map_location="cpu", weights_only=False)
        if payload.get("method") != self.method or payload.get("base_checkpoint_sha256") != self.base_sha256:
            raise ValueError("R1 checkpoint method or frozen P3a base hash mismatch")
        self.head.load_state_dict(payload["residual_head_state_dict"])
        self.optimizer.load_state_dict(payload["optimizer_state"])
        self.scaler.load_state_dict(payload.get("scaler_state", {}))
        self.successful_steps = int(payload.get("successful_optimizer_steps", 0))
        state = payload.get("rng_state", {})
        if "sampler" in state:
            self.generator.set_state(state["sampler"])
        if "python" in state:
            random.setstate(state["python"])
        if "numpy" in state:
            np.random.set_state(state["numpy"])
        if "torch" in state:
            torch.set_rng_state(state["torch"])
        if "cuda" in state and torch.cuda.is_available() and state["cuda"] is not None:
            torch.cuda.set_rng_state_all(state["cuda"])
        return int(payload["global_iteration"])


@torch.inference_mode()
def predict_residual_case(runtime, head, case, config, cache, method, device):
    from acvl_utils.cropping_and_padding.bounding_boxes import insert_crop_into_image
    from nnunetv2.inference.sliding_window_prediction import compute_gaussian
    from nnunetv2.imageio.nibabel_reader_writer import NibabelIOWithReorient
    from nnunetv2.preprocessing.cropping.cropping import crop_to_nonzero

    store = TargetVolumeStore(tuple(int(x) for x in config["data"]["patch_size"]), cache_size=1)
    volume, slicers, geometry = store.sliding_window_with_geometry(case, float(config["evaluation"]["tile_step_size"]))
    if tuple(volume.shape[-3:]) != tuple(cache["g_fp"].shape):
        raise ValueError(f"Gate/padded input geometry mismatch for {case.name}")
    amp = bool(config["model"].get("amp", True)) and device.type == "cuda"
    accum_dtype = torch.float16 if amp else torch.float32
    gaussian = compute_gaussian(runtime.patch_size, sigma_scale=1.0 / 8.0,
                                value_scaling_factor=10, dtype=accum_dtype, device=device)
    base_sum = torch.zeros(tuple(volume.shape[-3:]), device=device, dtype=accum_dtype)
    delta_sum = torch.zeros_like(base_sum, dtype=torch.float32)
    norm = torch.zeros_like(base_sum, dtype=accum_dtype)
    if head is not None:
        head.eval()
    runtime.model.eval()
    for slicer in slicers:
        image = store.extract_patch(volume, slicer).unsqueeze(0).to(device, non_blocking=True)
        local, scalar, codes = _sparse_patch_rows(cache, slicer)
        context = torch.autocast("cuda", dtype=torch.float16, enabled=amp)
        with context:
            if len(local):
                logits, d5 = runtime.model(image, runtime.embedding, return_features=True)
                if d5.shape[1] != 32 or tuple(d5.shape[-3:]) != tuple(image.shape[-3:]):
                    raise ValueError(f"D5 feature grid is not aligned with input patch: {tuple(d5.shape)} vs {tuple(image.shape)}")
                if tuple(logits.shape[-3:]) != tuple(image.shape[-3:]):
                    raise ValueError(f"Base logits are not aligned with input patch: {tuple(logits.shape)} vs {tuple(image.shape)}")
            else:
                logits = runtime.model(image, runtime.embedding)
                d5 = None
        base_sum[slicer] += logits[0, 0].to(accum_dtype) * gaussian
        norm[slicer] += gaussian
        if len(local) and head is not None:
            d, h, w = (torch.as_tensor(local[:, axis], device=device, dtype=torch.long) for axis in range(3))
            sparse_d5 = d5[0, :, d, h, w].transpose(0, 1)
            base_sparse = logits[0, 0, d, h, w][:, None].float()
            evidence = torch.as_tensor(scalar, device=device, dtype=torch.float32)
            inputs = assemble_residual_inputs(sparse_d5, base_sparse, evidence)
            direction = torch.as_tensor(codes, device=device, dtype=torch.int8)[:, None]
            delta = head(inputs, direction).reshape(-1).float()
            starts = [int(item.start) for item in slicer]
            local_t = torch.as_tensor(local, device=device, dtype=torch.long)
            gd, gh, gw = (local_t[:, axis] + starts[axis] for axis in range(3))
            delta_sum[gd, gh, gw] += delta * gaussian[local_t[:, 0], local_t[:, 1], local_t[:, 2]].float()
    base = (base_sum / norm.clamp_min(1e-6)).float()
    delta = delta_sum / norm.float().clamp_min(1e-6)
    gate_fp = torch.as_tensor(cache["g_fp"], device=device, dtype=torch.bool)
    gate_fn = torch.as_tensor(cache["g_fn"], device=device, dtype=torch.bool)
    active = gate_fp | gate_fn
    roi = tuple(slice(int(a), int(b)) for a, b in geometry["roi_slicer"])
    if method.startswith("R-Direct"):
        use_fp = "FP" in method or "Both" in method
        use_fn = "FN" in method or "Both" in method
        final_binary = direct_correct_binary(
            base, gate_fp if use_fp else torch.zeros_like(gate_fp),
            gate_fn if use_fn else torch.zeros_like(gate_fn),
            float(config["evaluation"]["threshold"]),
        )
        final_roi = final_binary[roi].cpu().numpy().astype(bool)
    else:
        if head is None:
            raise ValueError("R1 inference requires a trained residual head")
        z_final = apply_global_spatial_gate(base, delta, active)
        final_roi = (torch.sigmoid(z_final[roi]) >= float(config["evaluation"]["threshold"])).cpu().numpy().astype(bool)
    base_roi = (torch.sigmoid(base[roi]) >= float(config["evaluation"]["threshold"])).cpu().numpy().astype(bool)
    gate_fp_roi = cache["g_fp"][roi]
    gate_fn_roi = cache["g_fn"][roi]
    reliable_roi = cache["reliable"][roi]
    uf_roi, ub_roi = cache["uf"][roi], cache["ub"][roi]
    reader = NibabelIOWithReorient()
    raw_image, properties = reader.read_images([str(case.image_path)])
    _, _, box = crop_to_nonzero(raw_image.astype(np.float32, copy=False), None)
    base_full = insert_crop_into_image(np.zeros(raw_image.shape[-3:], dtype=np.uint8), base_roi.astype(np.uint8), box).astype(bool)
    final_full = insert_crop_into_image(np.zeros(raw_image.shape[-3:], dtype=np.uint8), final_roi.astype(np.uint8), box).astype(bool)
    region_full = {name: insert_crop_into_image(np.zeros(raw_image.shape[-3:], dtype=np.uint8), arr.astype(np.uint8), box).astype(bool)
                   for name, arr in {"R": reliable_roi, "UF": uf_roi, "UB": ub_roi,
                                     "C_FP": gate_fp_roi, "C_FN": gate_fn_roi}.items()}
    return base_full, final_full, region_full, properties


def evaluate_residual_all(config, runtime, head, train_cases, test_cases, method, cache_dir, output_dir, logger):
    from nnunetv2.imageio.nibabel_reader_writer import NibabelIOWithReorient
    from cue_sfda.engine.p3a_stage2 import _load_stage2_groups

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    rows, audit_rows, candidate_audit_rows = [], [], []
    gt_root = Path(config["p3a_stage2"]["gt_path"])
    train_names = {case.name for case in train_cases}
    for case in train_cases + test_cases:
        cache = (_load_train_gate_data(case, config) if case.name in train_names
                 else _cache_to_case_fields(_load_test_gate_data(case, cache_dir)))
        cache = _select_direction(cache, method if not method.startswith("R-Direct") else method)
        base, final, regions, properties = predict_residual_case(
            runtime, head, case, config, cache, method, runtime.device
        )
        reader = NibabelIOWithReorient()
        truth, _ = reader.read_seg(str(gt_root / case.name))
        truth = np.squeeze(truth) == int(config["evaluation"]["label_value"])
        spacing = tuple(float(x) for x in properties.get("spacing", (1.0, 1.0, 1.0)))
        metric = binary_metrics_full(final, truth, spacing=spacing)
        base_metric = binary_metrics_full(base, truth, spacing=spacing)
        changed = final != base
        outside = ~(regions["C_FP"] | regions["C_FN"])
        row = {
            "case": case.name, "split": "train" if case.name in train_names else "test",
            **metric, "base_dice": base_metric["dice"],
            "predicted_voxels": int(final.sum()),
            "predicted_volume_mm3": float(final.sum() * np.prod(spacing)),
            "empty_prediction": int(not final.any()),
            "changed_voxels_vs_P3a300": int(changed.sum()),
            "gate_voxels": int((regions["C_FP"] | regions["C_FN"]).sum()),
            "gate_outside_changed_voxels": int((changed & outside).sum()),
            "gt_role": "offline_evaluation_only",
        }
        rows.append(row)
        for region_name in ("R", "UF", "UB"):
            region = regions[region_name]
            pred0, pred1 = base & region, final & region
            truth_r = truth & region
            audit_rows.append({
                "case": case.name, "split": row["split"], "region": region_name,
                "tp": int((pred1 & truth_r).sum()), "fp": int((pred1 & ~truth_r & region).sum()),
                "tn": int((~pred1 & ~truth_r & region).sum()), "fn": int((~pred1 & truth_r).sum()),
                "correct_foreground_destroyed_vs_P3a300": int((pred0 & truth_r & ~pred1).sum()),
                "correct_background_destroyed_vs_P3a300": int((~pred0 & ~truth_r & pred1 & region).sum()),
                "new_true_FN_recoveries": int((~pred0 & truth_r & pred1 & region).sum()),
                "new_true_FP_removals": int((pred0 & ~truth_r & ~pred1 & region).sum()),
                "gt_role": "offline_evaluation_only",
            })
        for candidate_name, candidate_mask, is_fp in (
            ("C_FP", regions["C_FP"], True), ("C_FN", regions["C_FN"], False)
        ):
            cand = candidate_mask
            before_fg, after_fg = base & cand, final & cand
            truth_cand = truth & cand
            changes = (base != final) & cand
            if is_fp:
                already_target_correct = ~base & ~truth & cand
                corrected = base & ~truth & ~final & cand
                newly_wrong = base & truth & ~final & cand
            else:
                already_target_correct = base & truth & cand
                corrected = ~base & truth & final & cand
                newly_wrong = ~base & ~truth & final & cand
            candidate_audit_rows.append({
                "case": case.name, "split": row["split"], "region": candidate_name,
                "candidate_voxels": int(cand.sum()),
                "base_foreground_voxels": int(before_fg.sum()),
                "base_true_positive_voxels": int((before_fg & truth_cand).sum()),
                "base_false_positive_voxels": int((before_fg & ~truth & cand).sum()),
                "base_false_negative_voxels": int((~base & truth_cand).sum()),
                "base_true_negative_voxels": int((~base & ~truth & cand).sum()),
                "base_already_correct_for_requested_target": int(already_target_correct.sum()),
                "actual_candidate_changes": int(changes.sum()),
                "correct_candidate_corrections": int(corrected.sum()),
                "wrong_candidate_changes": int(newly_wrong.sum()),
                "gt_role": "offline_evaluation_only",
            })
        logger.info("%s %s dice=%.6f changed=%d outside=%d", method, case.name,
                    metric["dice"], row["changed_voxels_vs_P3a300"], row["gate_outside_changed_voxels"])
    _write_csv(output / "metrics_per_case.csv", rows)
    _write_csv(output / "prediction_change_audit.csv", audit_rows)
    _write_csv(output / "candidate_state_audit.csv", candidate_audit_rows)
    memberships = _load_stage2_groups(config, train_cases, test_cases)
    groups = {"all": rows, "train": [r for r in rows if r["split"] == "train"],
              "test": [r for r in rows if r["split"] == "test"]}
    for name in ("high", "low", "dice_0_0.1", "dice_0.1_0.5", "dice_0.5_plus"):
        case_ids = {case_id for case_id, tags in memberships.items() if name in tags}
        selected = [r for r in rows if r["case"] in case_ids]
        if selected:
            groups[name] = selected
    group_rows = []
    for name, selected in groups.items():
        summary = {"method": method, "group": name, "case_count": len(selected)}
        for metric in METRICS:
            values = np.asarray([float(row[metric]) for row in selected], dtype=np.float64)
            finite = np.isfinite(values)
            summary[f"mean_{metric}"] = float(values[finite].mean()) if finite.any() else float("nan")
            if metric in {"hd95", "asd"}:
                summary[f"{metric}_valid_cases"] = int(finite.sum())
        summary.update({
            "mean_predicted_voxels": float(np.mean([row["predicted_voxels"] for row in selected])),
            "mean_predicted_volume_mm3": float(np.mean([row["predicted_volume_mm3"] for row in selected])),
            "empty_prediction_cases": int(sum(row["empty_prediction"] for row in selected)),
            "mean_base_dice": float(np.mean([row["base_dice"] for row in selected])),
            "mean_changed_voxels_vs_P3a300": float(np.mean([row["changed_voxels_vs_P3a300"] for row in selected])),
            "gate_outside_changed_voxels": int(sum(row["gate_outside_changed_voxels"] for row in selected)),
        })
        group_rows.append(summary)
    _write_csv(output / "metrics_summary.csv", group_rows)
    return {"method": method, "case_count": len(rows), "output_dir": str(output)}


def run_r1_experiment(config, runtime, train_cases, test_cases, method, output_dir, logger):
    if method not in {"R1-FP", "R1-FN", "R1-Both"}:
        raise ValueError(f"Invalid R1 method: {method}")
    counts = verify_s1_candidate_cache(train_cases, config["p3a_stage2"]["supervision_cache_dir"])
    exp = R1ResidualExperiment(config, runtime, train_cases, method, output_dir, logger)
    test_cache = Path(config["p3a_directional"]["test_gate_cache_dir"])
    if not (test_cache / "manifest.json").is_file():
        raise FileNotFoundError("Test gates are not prepared; run scripts/prepare_p3a_directional_test_gates.py")
    out = Path(output_dir).resolve()
    checkpoint_dir = out / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    checkpoints = sorted(checkpoint_dir.glob("iteration_*.pt"))
    training_rows = []
    if checkpoints:
        start = exp.restore(checkpoints[-1])
        curve = out / "training_curve.csv"
        if curve.is_file():
            training_rows = [r for r in csv.DictReader(curve.open(newline="", encoding="utf-8"))
                             if int(r["global_iteration"]) <= start]
        expected_rows = max(0, start - 300)
        if len(training_rows) != expected_rows or (training_rows and
                int(training_rows[-1]["global_iteration"]) != start):
            raise ValueError(
                f"R1 checkpoint/curve mismatch: checkpoint={start}, "
                f"training rows={len(training_rows)}, expected={expected_rows}"
            )
    else:
        start = 300
        exp.save_checkpoint(checkpoint_dir / "iteration_000300.pt", 300)
    completed = set(int(r["global_iteration"]) for r in training_rows)
    eval_nodes = [int(r["global_iteration"]) for r in csv.DictReader((out / "evaluation_nodes.csv").open())] if (out / "evaluation_nodes.csv").is_file() else []
    if start == 300 and 300 not in eval_nodes:
        evaluate_residual_all(config, runtime, exp.head, train_cases, test_cases, method,
                              test_cache, out / "evaluations" / "iteration_000300", logger)
        eval_nodes.append(300)
        _write_csv(out / "evaluation_nodes.csv", [{"global_iteration": n} for n in sorted(set(eval_nodes))])
    elif start > 300 and start % 30 == 0 and start not in eval_nodes:
        evaluate_residual_all(config, runtime, exp.head, train_cases, test_cases, method,
                              test_cache, out / "evaluations" / f"iteration_{start:06d}", logger)
        eval_nodes.append(start)
        _write_csv(out / "evaluation_nodes.csv", [{"global_iteration": n} for n in sorted(set(eval_nodes))])
    for global_iteration in range(max(300, start) + 1, 601):
        case_idx = int(torch.randint(len(train_cases), (1,), generator=exp.generator).item())
        _partner_idx = int(torch.randint(len(train_cases), (1,), generator=exp.generator).item())
        metrics = exp.train_iteration(train_cases[case_idx])
        training_rows.append({"global_iteration": global_iteration, **metrics})
        if global_iteration % 10 == 0:
            logger.info("iteration=%d/600 method=%s loss=%.6f candidate=%d patches=%d/%d steps=%d",
                global_iteration, method, metrics["loss"], metrics["candidate_patch_voxels"],
                metrics["effective_patches"], metrics["patch_count"], metrics["successful_optimizer_steps"])
        if global_iteration % 30 == 0 or global_iteration == 600:
            _write_csv(out / "training_curve.csv", training_rows)
            exp.save_checkpoint(checkpoint_dir / f"iteration_{global_iteration:06d}.pt", global_iteration)
            evaluate_residual_all(config, runtime, exp.head, train_cases, test_cases, method,
                                  test_cache, out / "evaluations" / f"iteration_{global_iteration:06d}", logger)
            eval_nodes.append(global_iteration)
            _write_csv(out / "evaluation_nodes.csv", [{"global_iteration": n} for n in sorted(set(eval_nodes))])
    _write_csv(out / "training_curve.csv", training_rows)
    summary = {
        "method": method, "base_checkpoint": str(exp.base_checkpoint),
        "base_checkpoint_sha256": exp.base_sha256,
        "start_global_iteration": 300, "final_global_iteration": 600,
        "residual_head_parameters": exp.head.parameter_count,
        "successful_optimizer_steps": exp.successful_steps,
        "s1_candidate_counts_validated": counts,
        "ema_teacher": "not used; frozen base P3a and residual head only",
        "gt_used_for_training": False,
    }
    save_json(summary, out / "training_summary.json")
    return summary


def evaluate_direct_correction(config, runtime, train_cases, test_cases, method, gate_cache_dir, output_dir, logger):
    if method not in {"R-Direct-FP", "R-Direct-FN", "R-Direct-Both"}:
        raise ValueError(f"Invalid direct correction method: {method}")
    return evaluate_residual_all(config, runtime, None, train_cases, test_cases,
                                 method, gate_cache_dir, output_dir, logger)


S1_EXPECTED_CANDIDATES = {"s1_fn": 8974, "s1_fp": 11265}
INPUT_FEATURES = 42
HIDDEN_FEATURES = 32


class _StraightThroughDirection(torch.autograd.Function):
    """Forward-project residual signs while preserving a usable zero gradient."""

    @staticmethod
    def forward(ctx, raw: torch.Tensor, direction: torch.Tensor) -> torch.Tensor:
        direction = direction.to(device=raw.device, dtype=torch.int8)
        ctx.save_for_backward(direction)
        return torch.where(direction < 0, torch.minimum(raw, torch.zeros_like(raw)),
                           torch.maximum(raw, torch.zeros_like(raw)))

    @staticmethod
    def backward(ctx, gradient: torch.Tensor):
        (direction,) = ctx.saved_tensors
        return gradient, None


def project_residual_direction(raw: torch.Tensor, direction: torch.Tensor) -> torch.Tensor:
    """direction=-1 permits nonpositive FP deltas; +1 permits nonnegative FN deltas."""
    return _StraightThroughDirection.apply(raw, direction)


class SpatialResidualHead(nn.Module):
    """Shared per-voxel MLP: 42 -> 32 -> 1, exactly zero initialized at output."""

    def __init__(self, input_features: int = INPUT_FEATURES, hidden_features: int = HIDDEN_FEATURES):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(int(input_features), int(hidden_features)),
            nn.GELU(),
            nn.Linear(int(hidden_features), 1),
        )
        nn.init.zeros_(self.layers[-1].weight)
        nn.init.zeros_(self.layers[-1].bias)

    @property
    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())

    def forward(self, features: torch.Tensor, direction: torch.Tensor | None = None) -> torch.Tensor:
        raw = self.layers(features.float())
        return raw if direction is None else project_residual_direction(raw, direction)


def assemble_residual_inputs(
    d5: torch.Tensor,
    base_logits: torch.Tensor,
    scalar_fields: torch.Tensor,
) -> torch.Tensor:
    """Combine D5[32], z_base[1], and cached evidence fields[9] -> 42 channels.

    scalar_fields columns: p0, three alternative Prompt probabilities, PE,
    S1 foreground/background evidence, UF bit, UB bit.
    """
    if d5.ndim != 2 or d5.shape[1] != 32:
        raise ValueError(f"Expected sparse D5 features [N,32], got {tuple(d5.shape)}")
    if base_logits.ndim == 1:
        base_logits = base_logits[:, None]
    if scalar_fields.ndim != 2 or scalar_fields.shape[1] != 9:
        raise ValueError(f"Expected scalar evidence [N,9], got {tuple(scalar_fields.shape)}")
    if not (len(d5) == len(base_logits) == len(scalar_fields)):
        raise ValueError("D5, base logit, and evidence coordinates do not align")
    return torch.cat((d5.float(), base_logits.float(), scalar_fields.float()), dim=1)


def masked_directional_bce(logits: torch.Tensor, direction: torch.Tensor) -> torch.Tensor:
    """Mean FP/FN BCE, separately normalized by direction then averaged."""
    if logits.ndim == 1:
        logits = logits[:, None]
    if direction.ndim == 1:
        direction = direction[:, None]
    terms = []
    for code, target in ((-1, 0.0), (1, 1.0)):
        selected = direction == code
        if bool(selected.any()):
            terms.append(F.binary_cross_entropy_with_logits(
                logits[selected].float(), torch.full_like(logits[selected].float(), target)
            ))
    return torch.stack(terms).mean() if terms else logits.sum() * 0.0


def apply_global_spatial_gate(
    base_logits: torch.Tensor, fused_residual: torch.Tensor, gate: torch.Tensor
) -> torch.Tensor:
    """Apply the binary gate after overlap fusion; zero-gate logits stay bitwise equal."""
    if base_logits.shape != fused_residual.shape or base_logits.shape != gate.shape:
        raise ValueError("Base logits, fused residual, and global gate must have equal shapes")
    gate = gate.to(dtype=torch.bool)
    return torch.where(gate, base_logits + fused_residual, base_logits)


def direct_correct_binary(base_logits: torch.Tensor, gate_fp: torch.Tensor,
                          gate_fn: torch.Tensor, probability_threshold: float) -> torch.Tensor:
    """Threshold base probabilities, then apply binary candidate corrections."""
    if base_logits.shape != gate_fp.shape or base_logits.shape != gate_fn.shape:
        raise ValueError("Direct correction logits and gates must have identical shapes")
    prediction = torch.sigmoid(base_logits) >= float(probability_threshold)
    prediction = prediction.clone()
    prediction[gate_fp.bool()] = False
    prediction[gate_fn.bool()] = True
    return prediction


def fuse_patch_residuals(
    residual_sum: torch.Tensor, norm_sum: torch.Tensor, slicer, local_values: torch.Tensor,
    local_indices: tuple[torch.Tensor, torch.Tensor, torch.Tensor], gaussian: torch.Tensor,
) -> None:
    """Scatter sparse patch deltas with the same Gaussian weights as base logits."""
    d, h, w = local_indices
    global_d = d + int(slicer[0].start)
    global_h = h + int(slicer[1].start)
    global_w = w + int(slicer[2].start)
    residual_sum[global_d, global_h, global_w] += local_values.reshape(-1) * gaussian[d, h, w]
    norm_sum[slicer] += gaussian


def direction_codes_from_gates(g_fp: torch.Tensor, g_fn: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    if g_fp.shape != g_fn.shape or bool((g_fp.bool() & g_fn.bool()).any()):
        raise ValueError("FP and FN gates must be aligned and disjoint")
    gate = g_fp.bool() | g_fn.bool()
    codes = torch.zeros_like(g_fp, dtype=torch.int8)
    codes[g_fp.bool()] = -1
    codes[g_fn.bool()] = 1
    return gate, codes


def _entropy(probability: np.ndarray) -> np.ndarray:
    values = np.clip(np.asarray(probability, dtype=np.float32), 1e-6, 1.0 - 1e-6)
    return -(values * np.log2(values) + (1.0 - values) * np.log2(1.0 - values))


def p3a_reliable_from_pe(original: np.ndarray, pe: np.ndarray) -> np.ndarray:
    """Exact P3a Otsu convention: low PE is reliable, separately per class."""
    from cue_sfda.engine.otsu_ema_self_training import otsu_threshold

    p0 = np.asarray(original, dtype=np.float32).squeeze()
    uncertainty = np.asarray(pe, dtype=np.float32).squeeze()
    if p0.shape != uncertainty.shape:
        raise ValueError(f"Original/PE geometry mismatch: {p0.shape} vs {uncertainty.shape}")
    source_fg = p0 >= 0.5
    source_bg = ~source_fg
    reliable = np.zeros(p0.shape, dtype=bool)
    for region in (source_fg, source_bg):
        values = uncertainty[region]
        threshold, _ = otsu_threshold(values)
        if threshold is not None:
            reliable[region] = values <= float(threshold)
    return reliable


def p3a_pe_from_views(image_views: np.ndarray, prompt_views: np.ndarray) -> np.ndarray:
    image_views = np.asarray(image_views, dtype=np.float32)
    prompt_views = np.asarray(prompt_views, dtype=np.float32)
    if image_views.shape[0] != 10 or prompt_views.shape[0] != 4:
        raise ValueError("Historical P3a PE requires 10 Image and 4 Prompt views")
    if image_views.shape[1:] != prompt_views.shape[1:]:
        raise ValueError("Historical Image/Prompt views are not spatially aligned")
    return np.clip(0.5 * _entropy(image_views.mean(axis=0)) +
                   0.5 * _entropy(prompt_views.mean(axis=0)), 0.0, 1.0)


def build_label_free_gates(original, prompt_views, pe, reliable=None):
    """Use frozen-source probabilities only; returns ROI-level gates and evidence."""
    from cue_sfda.engine.p3a_stage2 import _directional_consensus

    p0 = np.asarray(original, dtype=np.float32).squeeze()
    prompt = np.asarray(prompt_views, dtype=np.float32)
    uncertainty = np.asarray(pe, dtype=np.float32).squeeze()
    if prompt.shape != (4, *p0.shape) or uncertainty.shape != p0.shape:
        raise ValueError("P0, four Prompt maps, and PE must share one ROI geometry")
    reliable = p3a_reliable_from_pe(p0, uncertainty) if reliable is None else np.asarray(reliable, dtype=bool)
    if reliable.shape != p0.shape:
        raise ValueError("Reliable P3a mask is not aligned to P0")
    valid = np.ones(p0.shape, dtype=bool)
    uf = valid & ~reliable & (p0 >= 0.5)
    ub = valid & ~reliable & (p0 < 0.5)
    alts = prompt[1:]
    c_fn, _ = _directional_consensus(ub, alts, True, 2)
    c_fp, _ = _directional_consensus(uf, alts, False, 2)
    s_fg = np.maximum(2.0 * alts - 1.0, 0.0).mean(axis=0)
    s_bg = np.maximum(1.0 - 2.0 * alts, 0.0).mean(axis=0)
    if np.any(c_fn & ~ub) or np.any(c_fp & ~uf):
        raise AssertionError("S1 candidates escaped their low-confidence source class")
    return {"valid": valid, "reliable": reliable, "uf": uf, "ub": ub,
            "s1_fn": c_fn, "s1_fp": c_fp, "s_fg": s_fg.astype(np.float32),
            "s_bg": s_bg.astype(np.float32), "pe": uncertainty}


def _roi_to_padded(array: np.ndarray, metadata: dict) -> np.ndarray:
    return _pad_roi(array, metadata["roi_slicer"], metadata["padded_shape"], array.dtype)


def _scalar_rows_for_candidates(p0, prompt_views, pe, uf, ub, gate_fp, gate_fn, roi_slicer):
    candidate = gate_fp | gate_fn
    local_coords = np.argwhere(candidate)
    if not len(local_coords):
        return np.empty((0, 3), np.int32), np.empty((0, 9), np.float32), np.empty((0,), np.int8)
    alt = np.asarray(prompt_views[1:], dtype=np.float32)
    s_fg = np.maximum(2.0 * alt - 1.0, 0.0).mean(axis=0)
    s_bg = np.maximum(1.0 - 2.0 * alt, 0.0).mean(axis=0)
    fields = np.column_stack((
        np.asarray(p0).squeeze()[tuple(local_coords.T)],
        alt[(0, *local_coords.T)], alt[(1, *local_coords.T)], alt[(2, *local_coords.T)],
        np.asarray(pe).squeeze()[tuple(local_coords.T)],
        s_fg[tuple(local_coords.T)], s_bg[tuple(local_coords.T)],
        uf[tuple(local_coords.T)].astype(np.float32), ub[tuple(local_coords.T)].astype(np.float32),
    )).astype(np.float32, copy=False)
    offset = np.asarray([int(bounds[0]) for bounds in roi_slicer], dtype=np.int32)
    coords = local_coords.astype(np.int32) + offset
    codes = np.where(gate_fp[tuple(local_coords.T)], -1, 1).astype(np.int8)
    return coords, fields, codes


def build_case_gate_payload(original, image_views, prompt_views, pe, metadata):
    masks = build_label_free_gates(original, prompt_views, pe)
    coords, fields, codes = _scalar_rows_for_candidates(
        original, prompt_views, pe, masks["uf"], masks["ub"], masks["s1_fp"], masks["s1_fn"],
        metadata["roi_slicer"],
    )
    payload = {key: _roi_to_padded(value.astype(bool), metadata)[None]
               for key, value in masks.items() if key in {"valid", "reliable", "uf", "ub", "s1_fn", "s1_fp"}}
    payload.update({
        "candidate_coords": coords,
        "candidate_fields": fields.astype(np.float16),
        "candidate_direction": codes,
        "metadata": np.asarray(json.dumps({**metadata, "gt_used": False,
            "view_count_image": 10, "view_count_prompt": 4,
            "candidate_fp": int(masks["s1_fp"].sum()), "candidate_fn": int(masks["s1_fn"].sum()),
            "cache_schema": "p3a-directional-gates-v1"}, sort_keys=True)),
    })
    return payload


def _load_train_gate_data(case, config):
    settings = config["p3a_stage2"]
    cid = _case_id(case.name)
    supervision_dir = Path(settings["supervision_cache_dir"])
    probability_dir = Path(config["otsu_self_training"]["source_probability_dir"])
    pe_dir = Path(config["otsu_self_training"]["pixel_pe_cache_dir"])
    with np.load(supervision_dir / f"{cid}.npz", allow_pickle=False) as z:
        sup_meta = json.loads(str(z["metadata"].item()))
        uf, ub, fn, fp = (z[key].astype(bool, copy=False)[0] for key in ("uf", "ub", "s1_fn", "s1_fp"))
        valid = z["valid"].astype(bool, copy=False)[0]
        reliable = z["reliable"].astype(bool, copy=False)[0]
    with np.load(probability_dir / f"{cid}.npz", allow_pickle=False) as z:
        p0 = z["original"].astype(np.float32, copy=False).squeeze()
        prompts = z["prompt_views"].astype(np.float32, copy=False)
        source_meta = json.loads(str(z["metadata"].item()))
    with np.load(pe_dir / f"{cid}.npz", allow_pickle=False) as z:
        reliability = z["weight"].astype(np.float32, copy=False)[0]
        pe_meta = json.loads(str(z["metadata"].item()))
    for name, meta in (("source", source_meta), ("PE", pe_meta)):
        if meta.get("roi_slicer") != sup_meta.get("roi_slicer") or meta.get("padded_shape") != sup_meta.get("padded_shape"):
            raise ValueError(f"{name}/S1 supervision ROI mismatch for {case.name}")
    if prompts.shape[0] != 4 or tuple(p0.shape) != tuple(sup_meta["roi_shape"]):
        raise ValueError(f"Historical source probabilities are incomplete or misaligned for {case.name}")
    if fn.shape != fp.shape or fn.shape != valid.shape or reliable.shape != valid.shape:
        raise ValueError(f"S1 gate geometry mismatch for {case.name}")
    if np.any(fn & ~ub) or np.any(fp & ~uf) or np.any((fn | fp) & ~valid):
        raise ValueError(f"S1 candidates outside valid low-confidence classes for {case.name}")
    pe = 1.0 - reliability[tuple(slice(int(a), int(b)) for a, b in sup_meta["roi_slicer"])]
    fields = np.stack((p0, *prompts[1:], pe,
        np.maximum(2.0 * prompts[1:] - 1.0, 0.0).mean(axis=0),
        np.maximum(1.0 - 2.0 * prompts[1:], 0.0).mean(axis=0),
        uf[tuple(slice(int(a), int(b)) for a, b in sup_meta["roi_slicer"])].astype(np.float32),
        ub[tuple(slice(int(a), int(b)) for a, b in sup_meta["roi_slicer"])].astype(np.float32),
    ), axis=-1)
    # Existing supervision masks are padded to the image tile grid. Map ROI
    # probability fields and candidate coordinates into that same grid.
    roi = tuple(slice(int(a), int(b)) for a, b in sup_meta["roi_slicer"])
    fp_roi, fn_roi = fp[roi], fn[roi]
    coords_local = np.argwhere(fp_roi | fn_roi)
    offset = np.asarray([int(a) for a, _ in sup_meta["roi_slicer"]], dtype=np.int32)
    coords = coords_local.astype(np.int32) + offset if len(coords_local) else np.empty((0, 3), np.int32)
    if len(coords_local):
        local_fields = fields[tuple(coords_local.T)]
        codes = np.where(fp_roi[tuple(coords_local.T)], -1, 1).astype(np.int8)
    else:
        local_fields = np.empty((0, 9), np.float32)
        codes = np.empty((0,), np.int8)
    expected_fn = int(sup_meta.get("s1_fn_voxels", fn.sum()))
    expected_fp = int(sup_meta.get("s1_fp_voxels", fp.sum()))
    if int(fn.sum()) != expected_fn or int(fp.sum()) != expected_fp:
        raise ValueError(f"Stored candidate counts differ from S1 metadata for {case.name}")
    return {"coords": coords, "fields": local_fields.astype(np.float32), "codes": codes,
            "g_fp": fp, "g_fn": fn, "reliable": reliable, "uf": uf, "ub": ub,
            "valid": valid, "metadata": sup_meta}


def verify_s1_candidate_cache(train_cases, supervision_dir: str | Path) -> dict:
    manifest = Path(supervision_dir) / "mask_manifest.csv"
    if not manifest.is_file():
        raise FileNotFoundError(f"Historical S1 candidate manifest missing: {manifest}")
    rows = list(csv.DictReader(manifest.open(newline="", encoding="utf-8")))
    by_case = {row["case_id"]: row for row in rows}
    missing = [case.name for case in train_cases if _case_id(case.name) not in by_case]
    if missing or len(by_case) != len(train_cases):
        raise ValueError(f"S1 candidate cache case coverage mismatch; missing={missing[:4]} rows={len(by_case)} train={len(train_cases)}")
    counts = {
        "s1_fn": sum(int(row["s1_fn_voxels"]) for row in rows),
        "s1_fp": sum(int(row["s1_fp_voxels"]) for row in rows),
    }
    if counts != S1_EXPECTED_CANDIDATES:
        raise ValueError(f"S1 candidate totals {counts} != audited totals {S1_EXPECTED_CANDIDATES}")
    for case in train_cases:
        path = Path(supervision_dir) / f"{_case_id(case.name)}.npz"
        if not path.is_file():
            raise FileNotFoundError(path)
        with np.load(path, allow_pickle=False) as z:
            for key in ("s1_fp", "s1_fn", "uf", "ub", "valid", "reliable", "metadata"):
                if key not in z.files:
                    raise ValueError(f"S1 candidate cache missing {key}: {path}")
            metadata = json.loads(str(z["metadata"].item()))
        if metadata.get("gt_used", True):
            raise ValueError(f"GT was used to build S1 gate cache: {path}")
    return counts


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_frozen_p3a_runtime(runtime, checkpoint_path: str | Path):
    path = Path(checkpoint_path).expanduser().resolve()
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if int(payload.get("iteration", -1)) != 300:
        raise ValueError(f"Expected P3a iteration 300 checkpoint, got {payload.get('iteration')}")
    load_lora_state_dict(runtime.model, payload["student_lora_state"])
    for parameter in runtime.model.parameters():
        parameter.requires_grad_(False)
    runtime.model.eval()
    if any(parameter.requires_grad for parameter in runtime.model.parameters()):
        raise AssertionError("P3a base model did not freeze")
    return sha256_file(path)
