"""LAB_DIR entry points for the frozen single-student Dice experiment."""
from __future__ import annotations

import csv
import fcntl
import hashlib
import importlib
import json
import logging
import os
import shutil
import sys
import time
import traceback
from pathlib import Path
from types import SimpleNamespace

import torch
import yaml
from contextlib import contextmanager

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

BASE_CONFIG = ROOT / "configs/voxtell_single_dice/base.yaml"
SUPPORTED_GROUPS = {"G0", "G1", "G2", "G3", "A", "A0", "A1", "A2", "A3", "BR0", "BR1", "BR2",
                    "B", "C", "D", "E", "S_BCE"}
ARCHITECTURE_GROUPS = {"A1", "A2", "A3", "BR0", "BR1", "BR2"}
BOUNDARY_RELOCATION_GROUPS = {"BR0", "BR1", "BR2"}
NEW_EXPERIMENT_GROUPS = {"A0", "A1", "A2", "A3", "BR0", "BR1", "BR2"}
ARCHITECTURE_VARIANT = "cross_modal_consensus_v1"
BOUNDARY_RELOCATION_VARIANT = "boundary_relocation_v1"
BOUNDARY_RELOCATION_RETRY_VARIANT = "boundary_relocation_v1_retry1"
BOUNDARY_RELOCATION_OVERLAP_VARIANT = "boundary_relocation_v2_overlap"
BOUNDARY_RELOCATION_OVERLAP_RETRY_VARIANT = "boundary_relocation_v2_overlap_retry1"
BOUNDARY_RELOCATION_CONDITIONED_VARIANT = "boundary_relocation_v3_perturbation_conditioned"
BOUNDARY_RELOCATION_VARIANTS = {
    BOUNDARY_RELOCATION_VARIANT,
    BOUNDARY_RELOCATION_RETRY_VARIANT,
    BOUNDARY_RELOCATION_OVERLAP_VARIANT,
    BOUNDARY_RELOCATION_OVERLAP_RETRY_VARIANT,
    BOUNDARY_RELOCATION_CONDITIONED_VARIANT,
}
MAX_ITERATIONS = 600
PATIENCE = 10
VALIDATION_STEPS = [0, 5, 10, 20, *range(30, MAX_ITERATIONS + 1, 30)]
LEGACY_MAX_ITERATIONS = 180
LEGACY_VALIDATION_STEPS = [0, 30, 60, 90, 120, 150, 180]
SOFT_LABEL_LOSSES = {
    "A": {"voxel_weight": "S", "dice_denominator": "sum_a_times_p_plus_y"},
    "A0": {"voxel_weight": "S", "dice_denominator": "sum_a_times_p_plus_y"},
    "A1": {"voxel_weight": "S", "dice_denominator": "sum_a_times_p_plus_y"},
    "A2": {"voxel_weight": "S", "dice_denominator": "sum_a_times_p_plus_y"},
    "A3": {"voxel_weight": "S", "dice_denominator": "sum_a_times_p_plus_y"},
    "B": {"voxel_weight": "S_times_H_y", "dice_denominator": "sum_a_times_p_plus_y"},
    "C": {"voxel_weight": "S", "dice_denominator": "sum_a_times_p_squared_plus_y_squared"},
    "D": {"voxel_weight": "S_times_H_y", "dice_denominator": "sum_a_times_p_squared_plus_y_squared"},
    "E": {"voxel_weight": "H_y", "dice_denominator": "sum_a_times_p_plus_y"},
    "S_BCE": {"voxel_weight": "S", "dice_denominator": "none_bce_only"},
}


def _actual_budget_summary(done: dict, training_records: list[dict]) -> dict:
    """Report the fixed case-iteration budget separately from successful updates."""
    is_new_experiment = done.get("group") in NEW_EXPERIMENT_GROUPS
    planned_iterations = MAX_ITERATIONS if is_new_experiment else LEGACY_MAX_ITERATIONS
    completed_iterations = int(done.get("step", 0))
    attempted_iterations = int(done.get("attempted_case_iterations", len(training_records)))
    no_update = [row for row in training_records if not bool(row.get("optimizer_step_executed"))]
    no_effective_window = [row for row in no_update if int(row.get("effective_patches", 0)) == 0]
    successful_updates = int(done.get("successful_optimizer_steps", 0))
    strict_decline_stop = done.get("stop_reason") == "three_strict_validation_declines_below_0.3"
    legal_early_stop = (is_new_experiment and done.get("group") not in BOUNDARY_RELOCATION_GROUPS
                        and done.get("stop_reason") == "early_stopping_patience_reached")
    max_budget_reached = done.get("stop_reason") == "max_steps_reached"
    return {
        "planned_iterations": planned_iterations,
        "completed_iterations": completed_iterations,
        "attempted_case_iterations": attempted_iterations,
        "optimizer_steps": successful_updates,
        "successful_optimizer_steps": successful_updates,
        "iterations_without_optimizer_update": len(no_update),
        "skipped_for_no_effective_windows": len(no_effective_window),
        "skipped_with_effective_windows": len(no_update) - len(no_effective_window),
        "iteration_budget_complete": bool(
            attempted_iterations == completed_iterations
            and ((is_new_experiment and max_budget_reached and completed_iterations == planned_iterations)
                 or (legal_early_stop and 30 <= completed_iterations < planned_iterations)
                 or (done.get("group") in BOUNDARY_RELOCATION_GROUPS and strict_decline_stop
                     and 10 <= completed_iterations < planned_iterations)
                 or (not is_new_experiment and completed_iterations == planned_iterations))
        ),
        "early_stopped_by_patience": legal_early_stop,
        "early_stopped_by_three_strict_validation_declines": bool(
            done.get("group") in BOUNDARY_RELOCATION_GROUPS and strict_decline_stop
        ),
        "optimizer_update_policy": (
            f"The budget counts {planned_iterations} outer case iterations. An iteration with no legal candidate window "
            "or an AMP non-finite skip remains in the fixed iteration count but does not advance the "
            "successful optimizer update count."
        ),
        "ema_update_count": int(done.get("ema_update_count", 0)),
        "elapsed_seconds": float(done.get("total_elapsed_seconds", 0.0)),
    }


def _completed_schedule_valid(group: str, step: int, stop_reason: str,
                              validation_history: list[dict] | None = None) -> bool:
    if group in BOUNDARY_RELOCATION_GROUPS:
        step = int(step)
        if step not in VALIDATION_STEPS:
            return False
        history = validation_history or []
        history = [{**row, "validation_complete": (
            row.get("validation_complete") is True
            or (type(row.get("validation_complete")) is int and row["validation_complete"] == 1)
        )} for row in history]
        if [int(row.get("step", -1)) for row in history] != [node for node in VALIDATION_STEPS if node <= step]:
            return False
        import math
        if any(row.get("validation_complete") is not True or int(row.get("case_count", -1)) != 44
               or not math.isfinite(float(row.get("mean_dice", float("nan")))) for row in history):
            return False
        latest_is_complete = (
            bool(history)
            and int(history[-1].get("step", -1)) == step
            and int(history[-1].get("case_count", -1)) == 44
            and history[-1].get("validation_complete") is True
        )
        if stop_reason == "max_steps_reached":
            return step == MAX_ITERATIONS and latest_is_complete
        return (10 <= step < MAX_ITERATIONS
                and stop_reason == "three_strict_validation_declines_below_0.3"
                and latest_is_complete
                and _strict_decline_below_threshold(history))
    if group in NEW_EXPERIMENT_GROUPS:
        return (
            30 <= int(step) <= MAX_ITERATIONS
            and stop_reason in {"max_steps_reached", "early_stopping_patience_reached"}
            and (stop_reason != "max_steps_reached" or int(step) == MAX_ITERATIONS)
            and (stop_reason != "early_stopping_patience_reached" or int(step) % 30 == 0)
        )
    return int(step) == LEGACY_MAX_ITERATIONS


def _strict_decline_below_threshold(history: list[dict]) -> bool:
    """Import the engine helper only after the frozen-snapshot data shim is ready."""
    _install_data_compat()
    from cue_sfda.engine.validation_stop import strict_decline_below_threshold

    return strict_decline_below_threshold(history)


def _compat_data_module():
    """Build the small data API needed when a frozen snapshot omits cue_sfda.data."""
    import json as _json
    from collections import OrderedDict
    from dataclasses import dataclass

    import numpy as np
    import torch
    from acvl_utils.cropping_and_padding.padding import pad_nd_image
    from nnunetv2.imageio.nibabel_reader_writer import NibabelIOWithReorient
    from nnunetv2.inference.sliding_window_prediction import compute_steps_for_sliding_window
    from nnunetv2.preprocessing.cropping.cropping import crop_to_nonzero
    from nnunetv2.preprocessing.normalization.default_normalization_schemes import ZScoreNormalization

    @dataclass(frozen=True)
    class CaseRecord:
        name: str
        image_path: Path

    def load_split(image_dir, split_json):
        image_root = Path(image_dir)
        if not image_root.is_dir():
            raise FileNotFoundError(f"Image directory does not exist: {image_root}")
        with Path(split_json).open("r", encoding="utf-8") as handle:
            split = _json.load(handle)
        train_entries = split.get("train_cases", split.get("train"))
        validation_entries = split.get(
            "validation_cases", split.get("validation", split.get("test_cases", split.get("test")))
        )
        if train_entries is None or validation_entries is None:
            raise KeyError("Split JSON must contain Train and Validation case lists")

        def build(entries, split_name):
            records = []
            for entry in entries:
                name = Path(entry).name
                image_path = image_root / name
                if not image_path.is_file():
                    raise FileNotFoundError(f"Missing {split_name} image: {image_path}")
                records.append(CaseRecord(name=name, image_path=image_path))
            if len({case.name for case in records}) != len(records):
                raise ValueError(f"Duplicate case in {split_name} split")
            return records

        train_cases = build(train_entries, "train")
        validation_cases = build(validation_entries, "validation")
        overlap = {case.name for case in train_cases}.intersection(case.name for case in validation_cases)
        if overlap:
            raise ValueError(f"Train/validation overlap: {sorted(overlap)[:5]}")
        return train_cases, validation_cases

    class TargetVolumeStore:
        def __init__(self, patch_size, cache_size=8):
            self.patch_size = tuple(int(value) for value in patch_size)
            self.cache_size = int(cache_size)
            self.reader = NibabelIOWithReorient()
            self.normalizer = ZScoreNormalization(intensityproperties={})
            self.cache = OrderedDict()
            self.properties = OrderedDict()

        def load(self, case):
            cached = self.cache.pop(case.name, None)
            if cached is not None:
                self.cache[case.name] = cached
                return cached
            image, properties = self.reader.read_images([str(case.image_path)])
            image = image.astype(np.float32, copy=False)
            image, _, _ = crop_to_nonzero(image, None)
            image = self.normalizer.run(image, None)
            tensor = torch.from_numpy(np.ascontiguousarray(image)).float()
            self.cache[case.name] = tensor
            self.properties[case.name] = dict(properties)
            while len(self.cache) > self.cache_size:
                evicted, _ = self.cache.popitem(last=False)
                self.properties.pop(evicted, None)
            return tensor

        def sliding_window(self, case, step_size):
            volume, _ = pad_nd_image(self.load(case), self.patch_size, "constant", {"value": 0}, True, None)
            return volume, self._make_slicers(volume, step_size)

        def sliding_window_with_geometry(self, case, step_size):
            import numpy as _np

            unpadded = self.load(case)
            volume, revert_slicer = pad_nd_image(unpadded, self.patch_size, "constant", {"value": 0}, True, None)
            slicers = self._make_slicers(volume, step_size)
            properties = self.properties.get(case.name, {})
            spacing = tuple(float(value) for value in properties.get("spacing", ()))
            if len(spacing) != 3 or any(not _np.isfinite(value) or value <= 0 for value in spacing):
                raise ValueError(f"Invalid physical spacing for {case.name}: {properties.get('spacing')}")
            roi_slicer = tuple(
                slice(int(item.start or 0), int(item.stop or size))
                for item, size in zip(revert_slicer[1:], unpadded.shape[-3:], strict=True)
            )
            geometry = {"roi_shape": tuple(int(value) for value in unpadded.shape[-3:]),
                        "padded_shape": tuple(int(value) for value in volume.shape[-3:]),
                        "roi_slicer": roi_slicer, "spacing": spacing}
            return volume, slicers, geometry

        def _make_slicers(self, volume, step_size):
            spatial_shape = tuple(int(value) for value in volume.shape[-3:])
            steps = compute_steps_for_sliding_window(spatial_shape, self.patch_size, float(step_size))
            return [
                (slice(start_d, start_d + self.patch_size[0]),
                 slice(start_h, start_h + self.patch_size[1]),
                 slice(start_w, start_w + self.patch_size[2]))
                for start_d in steps[0]
                for start_h in steps[1]
                for start_w in steps[2]
            ]

        @staticmethod
        def extract_patch(volume, slicer):
            return volume[(slice(None), *slicer)].clone()

    from types import ModuleType

    module = ModuleType("cue_sfda.data")
    module.__dict__.update({"CaseRecord": CaseRecord, "TargetVolumeStore": TargetVolumeStore,
                            "load_split": load_split, "__all__": ["CaseRecord", "TargetVolumeStore", "load_split"]})
    return module


def _install_data_compat() -> None:
    """Supply data imports in frozen code bundles that omit the tracked data package."""
    package = importlib.import_module("cue_sfda")
    try:
        dataset_io_module = importlib.import_module("cue_sfda.dataset_io")
    except ModuleNotFoundError as exc:
        if exc.name != "cue_sfda.dataset_io":
            raise
        dataset_io_module = None
    try:
        data_module = importlib.import_module("cue_sfda.data")
    except ModuleNotFoundError as exc:
        if exc.name != "cue_sfda.data":
            raise
        data_module = dataset_io_module or sys.modules.get("cue_sfda.data") or _compat_data_module()
        sys.modules["cue_sfda.data"] = data_module
        setattr(package, "data", data_module)
    if dataset_io_module is None:
        dataset_io_module = data_module
        sys.modules["cue_sfda.dataset_io"] = dataset_io_module
        setattr(package, "dataset_io", dataset_io_module)


def _supported_variant(value: object) -> bool:
    if value == ARCHITECTURE_VARIANT:
        return True
    if value in BOUNDARY_RELOCATION_VARIANTS:
        return True
    if value == "confidence_softlabel_v1":
        return True
    if value == "single_dice_v1":
        return True
    if not isinstance(value, str) or not value.startswith("single_dice_v1_retry"):
        return False
    suffix = value.removeprefix("single_dice_v1_retry")
    return suffix.isdigit() and int(suffix) > 0


def _lab_dir() -> Path:
    value = os.environ.get("LAB_DIR")
    if not value:
        raise RuntimeError("LAB_DIR is required for voxtell_single_dice jobs")
    path = Path(value).resolve()
    if not path.is_dir():
        raise FileNotFoundError(f"LAB_DIR does not exist: {path}")
    return path


def _job() -> dict:
    path = _lab_dir() / "job.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("params"), dict):
        raise ValueError("job.json must contain a params object")
    # codex-agent keeps the complete validated job in ``spec`` and mirrors
    # only the fields needed by the generic launcher at top level.
    spec = data.get("spec")
    if isinstance(spec, dict):
        for key in ("method", "variant", "seed", "hypothesis_id",
                    "dataset_split_hash", "initialization_hash", "cache_dependencies"):
            if (key not in data or data[key] is None) and key in spec:
                data[key] = spec[key]
    return data


def is_job() -> bool:
    try:
        job = _job()
    except (FileNotFoundError, OSError, ValueError, json.JSONDecodeError):
        return False
    return _supported_variant(job.get("variant")) and job.get("method") in SUPPORTED_GROUPS


def _configuration(job: dict, out: Path) -> dict:
    config = yaml.safe_load(BASE_CONFIG.read_text(encoding="utf-8"))
    params = job["params"]
    group = str(job["method"])
    if not _supported_variant(job.get("variant")) or group not in SUPPORTED_GROUPS:
        raise ValueError("unsupported single-dice job identity")
    if group in BOUNDARY_RELOCATION_GROUPS and job.get("variant") not in BOUNDARY_RELOCATION_VARIANTS:
        raise ValueError("BR0/BR1/BR2 jobs must use a supported boundary-relocation variant")
    if group not in BOUNDARY_RELOCATION_GROUPS and job.get("variant") in BOUNDARY_RELOCATION_VARIANTS:
        raise ValueError("boundary-relocation variants are reserved for BR0/BR1/BR2")
    if int(job.get("seed", -1)) != 42:
        raise ValueError("this task permits seed=42 only")
    is_new_experiment = group in NEW_EXPERIMENT_GROUPS
    max_iterations = MAX_ITERATIONS if is_new_experiment else LEGACY_MAX_ITERATIONS
    validation_steps = VALIDATION_STEPS if is_new_experiment else LEGACY_VALIDATION_STEPS
    patience = 0 if group in BOUNDARY_RELOCATION_GROUPS else (PATIENCE if is_new_experiment else 10000)
    minimum_early_stop_step = 0 if group in BOUNDARY_RELOCATION_GROUPS else (30 if is_new_experiment else 10000)
    expected = {
        "steps": max_iterations,
        "validation_steps": validation_steps,
        "learning_rate": 1e-5,
        "weight_decay": 1e-4,
        "rank": 8,
        "alpha": 16.0,
        "dropout": 0.0,
        "ema_decay": 0.99,
        "ema_every": 100,
        "sampling_high_probability": 0.75,
        "prompt": "liver cancer",
        "prompts": ["liver cancer", "liver tumor", "HCC", "hepatocellular carcinoma"],
    }
    for key, value in expected.items():
        if params.get(key) != value:
            raise ValueError(f"job param {key!r} differs from the fixed protocol")
    loss_spec = None
    if group in {"A0", "A1", "A2", "A3"}:
        if params.get("loss") != SOFT_LABEL_LOSSES["A"]:
            raise ValueError("A0-A3 loss must match the original A confidence-weighted soft Dice")
        loss_spec = SOFT_LABEL_LOSSES["A"]
    elif group in SOFT_LABEL_LOSSES:
        loss_spec = params.get("loss")
        if loss_spec != SOFT_LABEL_LOSSES[group]:
            raise ValueError(f"job loss specification does not match group {group}")
        if job.get("variant") != "confidence_softlabel_v1":
            raise ValueError("A-E groups require confidence_softlabel_v1")
    training_budget = int(params.get("training_budget", params["steps"]))
    if training_budget != int(expected["steps"]):
        raise ValueError(f"job training_budget differs from the fixed {max_iterations}-iteration protocol")
    config["experiment"].update({
        "seed": int(job["seed"]), "run_root": str(out), "max_steps": max_iterations,
        "validation_steps": list(expected["validation_steps"]),
        "ema_decay": 0.99, "ema_update_every_successful_steps": 100,
        "gpu_id": 0,
    })
    if group in BOUNDARY_RELOCATION_GROUPS:
        config["experiment"].pop("early_stopping_patience", None)
        config["experiment"].pop("minimum_early_stop_step", None)
    else:
        config["experiment"].update({
            "early_stopping_patience": patience,
            "minimum_early_stop_step": minimum_early_stop_step,
        })
    config["model"].update({"rank": 8, "alpha": 16.0, "dropout": 0.0,
                            "amp": True, "amp_init_scale": 128.0})
    if group in BOUNDARY_RELOCATION_GROUPS:
        expected_boundary = {
            "max_displacement_mm": 5.0,
            "synthetic_displacement_mm": 4.0,
            "feature_channels": {"D3": 32, "D4": 32},
            "image_unchanged": True,
            "trainable_component": "boundary_head_only",
        }
        if job.get("variant") in {BOUNDARY_RELOCATION_OVERLAP_VARIANT,
                                  BOUNDARY_RELOCATION_OVERLAP_RETRY_VARIANT}:
            expected_boundary.update({
                "natural_overlap_supervision": True,
                "overlap_loss_weight": 0.25,
            })
        if job.get("variant") == BOUNDARY_RELOCATION_CONDITIONED_VARIANT:
            expected_boundary.update({
                "perturbation_conditioning": True,
            })
        if params.get("boundary_relocation") != expected_boundary:
            raise ValueError("boundary-relocation settings differ from the fixed protocol")
        config["boundary_relocation"] = expected_boundary
        config["experiment"]["early_stopping_rule"] = "three_strict_validation_declines_below_0.3"
    else:
        config.pop("boundary_relocation", None)
        config["experiment"].pop("early_stopping_rule", None)
    if group in ARCHITECTURE_GROUPS:
        config["model"]["architecture_variant"] = group
        config["model"]["architecture_rank"] = 8
    else:
        config["model"].pop("architecture_variant", None)
        config["model"].pop("architecture_rank", None)
    config["train"].update({"learning_rate": 1e-5, "weight_decay": 1e-4,
                            "max_grad_norm": 1.0, "tile_step_size": 0.5})
    config["local_dice"].update({"max_iterations": max_iterations, "evaluation_every": 30})
    if group in BOUNDARY_RELOCATION_GROUPS:
        config["local_dice"].pop("patience", None)
    else:
        config["local_dice"]["patience"] = patience
    # The old Local Dice config carried this path for unrelated variants. The
    # single-student objective never reads PE or historical E evidence.
    config["local_dice"]["pixel_cache_dir"] = ""
    config["local_dice"].pop("evidence_cache_dir", None)
    config["assets"]["reference_checkpoint"] = str(Path(config["assets"]["reference_checkpoint"]).resolve())
    config["assets"]["w_supervision_dir"] = str(Path(config["assets"]["w_supervision_dir"]).resolve())
    config["assets"]["w_view_dir"] = str(Path(config["assets"]["w_view_dir"]).resolve())
    config["_job"] = {"method": group, "variant": job["variant"], "seed": int(job["seed"]),
                      "hypothesis_id": str(job.get("hypothesis_id", "")),
                      "training_budget": training_budget, "loss": loss_spec}
    if "scheduler_diagnostics" in params:
        expected_diagnostics = {"a1_paired_probe": True, "volume_matched_w_topk": True}
        if group not in BOUNDARY_RELOCATION_GROUPS or params["scheduler_diagnostics"] != expected_diagnostics:
            raise ValueError("scheduler diagnostics differ from the fixed paired-probe/Top-K contract")
        config["scheduler_diagnostics"] = expected_diagnostics
    if params.get("comparison_analyses"):
        for item in params["comparison_analyses"]:
            if (item["dataset_split_hash"] != job["dataset_split_hash"]
                    or item["initialization_hash"] != job["initialization_hash"]):
                raise ValueError("comparison evidence split/initialization differs from this job")
        config["comparison_analyses"] = params["comparison_analyses"]
    return config


def _atomic_json(path: Path, payload: dict) -> None:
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
            released = temporary.stat().st_size
            try:
                temporary.unlink()
                with (path.parent / "cleanup.jsonl").open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps({"file": temporary.name, "reason": "uncommitted atomic JSON",
                                             "released_bytes": released}, sort_keys=True) + "\n")
            except OSError:
                pass


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _assert_prediction_hashes_match(expected: dict[str, str], actual: dict[str, str]) -> None:
    if len(expected) != 44 or len(actual) != 44 or actual != expected:
        raise RuntimeError("reloaded best checkpoint binary Validation44 predictions differ from the committed outputs")


def _w_cache_scorer_args(resolved: dict) -> list[str]:
    """Use the concrete per-case cache directories recorded by training."""
    local = resolved.get("local_dice", {})
    supervision_dir = local.get("cache_dir")
    view_dir = local.get("view_cache_dir")
    if not supervision_dir or not view_dir:
        raise ValueError("independent region scoring requires both resolved frozen W cache directories")
    return ["--w-supervision-dir", str(Path(supervision_dir).resolve()),
            "--w-view-dir", str(Path(view_dir).resolve())]


def _validate_existing_sealed_predictions(metrics_dir: Path, expected_cases: set[str],
                                          step: int, config_hash: str, asset_hash: str,
                                          file_sha256) -> None:
    prediction_dir = metrics_dir / "predictions"
    seal_path = metrics_dir / "sealed_predictions.json"
    if (metrics_dir.is_symlink() or prediction_dir.is_symlink() or
            not prediction_dir.is_dir() or not seal_path.is_file() or seal_path.is_symlink()):
        raise FileExistsError(f"Independent validation output is incomplete or unsafe: {metrics_dir}")
    sealed = json.loads(seal_path.read_text(encoding="utf-8"))
    sealed_rows = sealed.get("cases", [])
    if (sealed.get("schema") != "voxtell-single-dice-sealed-predictions-v1" or
            int(sealed.get("step", -1)) != int(step) or
            int(sealed.get("case_count", -1)) != len(expected_cases) or
            sealed.get("config_hash") != str(config_hash) or
            sealed.get("asset_hash") != str(asset_hash) or
            {row.get("case_id") for row in sealed_rows} != expected_cases):
        raise ValueError("Existing independent prediction seal has a mismatched identity")
    for row in sealed_rows:
        relative = Path(str(row.get("prediction_path", "")))
        if (relative.is_absolute() or len(relative.parts) != 2 or
                relative.parts[0] != "predictions" or relative.name != str(row["case_id"])
                or relative.name not in expected_cases):
            raise ValueError("Existing independent prediction path escapes its sealed folder")
        prediction_path = metrics_dir / relative
        if (prediction_path.is_symlink() or not prediction_path.is_file() or
                file_sha256(prediction_path) != row.get("sha256")):
            raise ValueError(f"Existing sealed prediction is missing or changed: {row['case_id']}")


def _json_safe_metric_summary(summary: dict, np_module) -> tuple[dict, list[str]]:
    """Replace non-finite aggregate metrics with JSON null and report their keys."""
    safe = {}
    nonfinite = []
    for key, value in summary.items():
        if isinstance(value, (int, float, np_module.number)):
            number = float(value)
            if not np_module.isfinite(number):
                safe[key] = None
                nonfinite.append(str(key))
            else:
                safe[key] = number
        else:
            safe[key] = value
    return safe, nonfinite


def _flat_validation_metrics(summary: dict, best_iteration: int, best_dice: float, np_module) -> dict:
    """Return the numeric-only flat schema required by the lab metric reader."""
    payload = {}
    for key, value in summary.items():
        if isinstance(value, (int, float, np_module.number)) and not isinstance(value, bool):
            number = float(value)
            if np_module.isfinite(number):
                payload[str(key)] = number
    payload["Dice"] = float(summary["mean_dice"])
    payload["best_iteration"] = int(best_iteration)
    payload["best_validation_dice"] = float(best_dice)
    if any(not np_module.isfinite(value) for value in payload.values()):
        raise ValueError("validation metrics must be finite numeric values")
    return payload


def _verify_cache_binding(job: dict, config: dict) -> dict:
    params = job["params"]
    spec = params.get("cache_binding_manifest")
    if not isinstance(spec, dict) or not spec.get("path") or not spec.get("sha256"):
        raise ValueError("single-dice training requires a bound shared-cache manifest")
    manifest_path = Path(spec["path"]).resolve()
    if _sha256(manifest_path) != spec["sha256"]:
        raise ValueError("shared-cache binding manifest SHA-256 mismatch")
    binding = json.loads(manifest_path.read_text(encoding="utf-8"))
    declared = job.get("cache_dependencies")
    nested_declared = job.get("spec", {}).get("cache_dependencies") if isinstance(job.get("spec"), dict) else None
    if declared is None:
        declared = nested_declared
    elif nested_declared is not None and declared != nested_declared:
        raise ValueError("top-level and spec cache_dependencies disagree")
    if not isinstance(declared, list) or binding.get("dependencies") != declared:
        raise ValueError("job cache_dependencies do not exactly match the frozen manifest")
    producer_path = Path(binding["producer_config_path"]).resolve()
    if _sha256(producer_path) != binding.get("producer_config_sha256"):
        raise ValueError("producer resolved config SHA-256 differs from cache binding")
    producer = json.loads(producer_path.read_text(encoding="utf-8"))
    producer_hash = str(producer.get("config_hash", ""))
    if producer_hash != binding.get("producer_config_hash"):
        raise ValueError("producer config hash does not match its resolved provenance")
    split_hash = _sha256(Path(config["data"]["split_json"]).resolve())
    if split_hash != str(job.get("dataset_split_hash")):
        raise ValueError("dataset split hash differs from the job identity")
    initial_hash = str(job.get("initialization_hash", ""))
    for dependency in declared:
        needed = {"checkpoint_hash", "dataset_split_hash", "method_config_hash", "sha256", "path"}
        if not needed.issubset(dependency):
            raise ValueError("cache dependency is missing a required contract field")
        path = Path(dependency["path"]).resolve()
        if _sha256(path) != dependency["sha256"]:
            raise ValueError(f"cache dependency content mismatch: {path}")
        if dependency["checkpoint_hash"] != initial_hash or dependency["dataset_split_hash"] != split_hash:
            raise ValueError(f"cache dependency identity mismatch: {path}")
        if dependency["method_config_hash"] != producer_hash:
            raise ValueError(f"cache dependency producer config mismatch: {path}")
    reference = Path(config["assets"]["reference_checkpoint"]).resolve()
    if _sha256(reference) != initial_hash:
        raise ValueError("fixed W initialization hash differs from the job identity")
    checkpoint = torch.load(reference, map_location="cpu", weights_only=False)
    extra = checkpoint.get("extra", {})
    if (extra.get("stage") != "W_rebuilt" or int(checkpoint.get("iteration", -1)) != 210
            or int(checkpoint.get("best_iteration", -1)) != 210
            or not checkpoint.get("student_lora_state")):
        raise ValueError("fixed initialization is not the verified W_rebuilt best checkpoint at step 210")
    binding["_initialization_audit"] = {
        "checkpoint_path": str(reference),
        "checkpoint_sha256": initial_hash,
        "stage": str(extra["stage"]),
        "iteration": int(checkpoint["iteration"]),
        "best_iteration": int(checkpoint["best_iteration"]),
        "best_validation_dice": float(checkpoint["best_validation_dice"]),
        "lora_tensor_count": len(checkpoint["student_lora_state"]),
        "source_model_dir": str(producer.get("model", {}).get("model_dir", "")),
        "source_voxtell_root": str(producer.get("model", {}).get("voxtell_root", "")),
        "producer_config_hash": producer_hash,
        "producer_asset_hash": str(producer.get("asset_hash", "")),
        "historical_E_summary_W_hash_prefix_match": initial_hash.startswith("dd21157fcc37"),
    }
    return binding


def _save_training_input_manifest(job: dict, config: dict, out: Path, binding: dict) -> None:
    from cue_sfda.dataset_io import load_split

    train_cases, validation_cases = load_split(config["data"]["image_dir"], config["data"]["split_json"])
    if len(train_cases) != 101 or len(validation_cases) != 44:
        raise ValueError("expected exactly Train101 and Validation44")
    split_hash = _sha256(Path(config["data"]["split_json"]))
    supervision = Path(config["assets"]["w_supervision_dir"])
    view_root = Path(config["assets"]["w_view_dir"])
    view_manifest = json.loads((view_root / "experiment_manifest.json").read_text(encoding="utf-8"))
    supervision_manifest = json.loads((supervision / "manifest.json").read_text(encoding="utf-8"))
    training_files = []
    for case in train_cases:
        stem = case.name.removesuffix(".nii.gz")
        cache = supervision / "supervision" / f"{stem}.npz"
        view = view_root / "probabilities" / f"{stem}.npz"
        expected_cache = supervision_manifest["cases"][case.name]["cache_sha256"]
        expected_view = view_manifest["probability_files"][stem]
        hashes = {"image_sha256": _sha256(case.image_path),
                  "supervision_sha256": _sha256(cache), "view_sha256": _sha256(view)}
        if hashes["supervision_sha256"] != expected_cache or hashes["view_sha256"] != expected_view:
            raise ValueError(f"frozen W cache content mismatch for a Train101 case: {case.name}")
        training_files.append({"case_id": case.name, **hashes})
    _atomic_json(out / "input_manifest.json", {
        "schema": "voxtell-single-dice-input-manifest-v1",
        "dataset_split_sha256": split_hash,
        "train_case_ids": [case.name for case in train_cases],
        "validation_case_ids": [case.name for case in validation_cases],
        "train_file_hashes": training_files,
        "validation_images_used_for_fixed_node_inference_only": True,
        "validation_labels_read_by_training_process": bool(
            job.get("method") in SOFT_LABEL_LOSSES and job.get("method") not in NEW_EXPERIMENT_GROUPS
        ),
        "validation_labels_read_for_offline_confidence_diagnostics": bool(
            job.get("method") in SOFT_LABEL_LOSSES and job.get("method") not in NEW_EXPERIMENT_GROUPS),
        "validation_labels_read_by_separate_node_scorer": True,
        "validation_images_or_labels_used_for_training_updates": False,
        "initialization_sha256": str(job["initialization_hash"]),
        "cache_binding_manifest": str(params_path(job["params"])),
        "cache_binding_manifest_sha256": _sha256(Path(params_path(job["params"]))),
        "cache_dependencies": binding["dependencies"],
        "w_initialization": binding.get("_initialization_audit"),
        "pe_dataflow_audit": {
            "pixel_pe_cache_dir": "",
            "pixel_pe_weight_loader_called": False,
            "historical_entropy_masks_or_teacher_used": False,
            "supervision_source": "frozen W reliable-region and continuous probability caches",
        },
    })


def params_path(params: dict) -> str:
    return str(Path(params["cache_binding_manifest"]["path"]).resolve())


def _reuse_completed_attempt(job: dict, out: Path) -> bool:
    """Copy verified artifacts from a completed same-seed attempt for evaluation-only recovery."""
    resume = job["params"].get("resume_completed_attempt")
    if resume is None:
        return False
    if not isinstance(resume, dict) or not resume.get("path") or not resume.get("done_sha256"):
        raise ValueError("resume_completed_attempt requires path and done_sha256")
    supplied_root = Path(str(resume["path"]))
    if not supplied_root.is_absolute() or supplied_root.is_symlink():
        raise ValueError("completed-attempt source must be an absolute, non-symlink directory")
    source = supplied_root.resolve(strict=True)
    if not source.is_dir() or source == out.resolve():
        raise ValueError("completed-attempt source is not a separate directory")

    def source_file(relative: str) -> Path:
        path = source / relative
        if path.is_symlink() or not path.is_file() or not path.resolve().is_relative_to(source):
            raise FileNotFoundError(f"completed-attempt artifact is missing or unsafe: {relative}")
        return path

    done_path = source_file("done.json")
    if _sha256(done_path) != str(resume["done_sha256"]):
        raise ValueError("completed-attempt done.json hash mismatch")
    source_job = json.loads(source_file("job.json").read_text(encoding="utf-8"))
    source_params = source_job.get("params")
    current_params = dict(job["params"])
    current_params.pop("resume_completed_attempt", None)
    if (source_params != current_params or source_job.get("method") != job.get("method")
            or int(source_job.get("seed", -1)) != int(job.get("seed", -2))
            or source_job.get("dataset_split_hash") != job.get("dataset_split_hash")
            or source_job.get("initialization_hash") != job.get("initialization_hash")):
        raise ValueError("completed-attempt identity or parameters differ from this job")

    done = json.loads(done_path.read_text(encoding="utf-8"))
    resolved = json.loads(source_file("resolved_config.json").read_text(encoding="utf-8"))
    input_manifest = json.loads(source_file("input_manifest.json").read_text(encoding="utf-8"))
    is_new_experiment = job.get("method") in NEW_EXPERIMENT_GROUPS
    step = int(done.get("step", -1))
    schedule_valid = _completed_schedule_valid(
        str(job.get("method")), step, str(done.get("stop_reason")),
        done.get("validation_history", []),
    )
    if (done.get("status") != "completed" or not schedule_valid
            or int(done.get("successful_optimizer_steps", 0)) <= 0
            or done.get("group") != job.get("method")
            or done.get("config_hash") != resolved.get("config_hash")
            or done.get("asset_hash") != resolved.get("asset_hash")
            or resolved.get("group") != job.get("method")
            or int(resolved.get("experiment", {}).get("seed", -1)) != int(job["seed"])
            or resolved.get("initialization_hash") != job.get("initialization_hash")
            or input_manifest.get("dataset_split_sha256") != job.get("dataset_split_hash")
            or input_manifest.get("initialization_sha256") != job.get("initialization_hash")):
        raise ValueError("completed-attempt budget, config, split, or initialization is incompatible")

    checkpoint_relatives = ("checkpoints/best.ckpt", "checkpoints/latest.ckpt")
    checkpoint_sources = {relative: source_file(relative) for relative in checkpoint_relatives}
    if (_sha256(checkpoint_sources["checkpoints/best.ckpt"]) != done.get("best_checkpoint_sha256")
            or _sha256(checkpoint_sources["checkpoints/latest.ckpt"]) != done.get("latest_checkpoint_sha256")):
        raise ValueError("completed-attempt best/latest checkpoint hash mismatch")
    latest_checkpoint = torch.load(checkpoint_sources["checkpoints/latest.ckpt"],
                                   map_location="cpu", weights_only=False)
    latest_extra = latest_checkpoint.get("extra", {})
    if (int(latest_checkpoint.get("iteration", -1)) != int(done["step"])
            or latest_extra.get("stop_reason") != done.get("stop_reason")
            or (job.get("method") in BOUNDARY_RELOCATION_GROUPS
                and latest_extra.get("validation_history") != done.get("validation_history"))
            or (is_new_experiment and done.get("stop_reason") == "early_stopping_patience_reached"
                and int(latest_extra.get("stale_validations", -1)) != PATIENCE)):
        raise ValueError("completed-attempt scheduler stop reason is not verified by latest.ckpt")

    validation_relatives = []
    validation_nodes = [int(value) for value in resolved.get("experiment", {}).get("validation_steps", [])
                        if int(value) <= int(done.get("step", -1))]
    for step in validation_nodes:
        node_relative = f"validation/nodes/step_{step:04d}.json"
        node = json.loads(source_file(node_relative).read_text(encoding="utf-8"))
        if node.get("status") != "committed" or int(node.get("step", -1)) != step:
            raise ValueError(f"completed-attempt validation node is not committed: step {step}")
        metric_relative = f"validation/runs/step_{step:04d}/metrics_per_case.csv"
        metrics_path = source_file(metric_relative)
        with metrics_path.open("r", newline="", encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        if (len(rows) != 44 or len({row.get("case") for row in rows}) != 44
                or any(len(row.get("prediction_mask_sha256", "")) != 64 for row in rows)):
            raise ValueError(f"completed-attempt per-case metrics are incomplete: step {step}")
        validation_relatives.extend((node_relative, metric_relative))
        for name in ("metrics_summary.csv", "metrics_summary.json", "sealed_predictions.json"):
            relative = f"validation/runs/step_{step:04d}/{name}"
            optional = source / relative
            if optional.exists() and not optional.is_symlink():
                if not optional.is_file() or not optional.resolve().is_relative_to(source):
                    raise ValueError(f"completed-attempt validation artifact is unsafe: {relative}")
                validation_relatives.append(relative)

    artifact_relatives = [
        "done.json", "resolved_config.json", "training.jsonl",
        "trainable_parameters.json", "step0_identity.json", "logs/train.log",
        *checkpoint_relatives, *validation_relatives,
    ]
    for relative in ("reference_guard.json", "diagnostics.json"):
        optional = source / relative
        if optional.is_symlink():
            raise ValueError(f"completed-attempt diagnostic is unsafe: {relative}")
        if optional.exists():
            artifact_relatives.append(relative)
    source_files = {relative: source_file(relative) for relative in artifact_relatives}
    for relative in artifact_relatives:
        destination = out / relative
        if destination.exists() or destination.is_symlink():
            raise FileExistsError(f"refusing to overwrite current LAB_DIR artifact: {relative}")
    copied = []
    for relative, path in source_files.items():
        destination = out / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, destination)
        copied.append(relative)
    _atomic_json(out / "resumed_completed_attempt.json", {
        "source_path": str(source),
        "source_done_sha256": str(resume["done_sha256"]),
        "best_checkpoint_sha256": str(done["best_checkpoint_sha256"]),
        "latest_checkpoint_sha256": str(done["latest_checkpoint_sha256"]),
        "copied_artifacts": copied,
        "reason": "reuse same-identity completed training after evaluation serialization failure",
    })
    return True


def _write_run_config(out: Path, config: dict) -> Path:
    safe = {key: value for key, value in config.items() if not key.startswith("_")}
    path = out / "run_config.yaml"
    temporary = path.with_name(path.name + f".{os.getpid()}.writing")
    try:
        temporary.write_text(yaml.safe_dump(safe, sort_keys=False), encoding="utf-8")
        os.replace(temporary, path)
    finally:
        if temporary.is_file() and not temporary.is_symlink():
            try:
                temporary.unlink()
            except OSError:
                pass
    return path


def _cleanup_prompt_cache(out: Path, cache_name: str) -> None:
    target = out / cache_name
    if target.is_symlink() or not target.is_dir():
        return
    removed = []
    freed = 0
    try:
        for entry in os.scandir(target):
            path = Path(entry.path)
            try:
                if entry.is_symlink() or not entry.is_file(follow_symlinks=False):
                    continue
                size = entry.stat(follow_symlinks=False).st_size
                path.unlink()
                removed.append({"path": str(path.relative_to(out)), "bytes": size})
                freed += size
            except OSError:
                continue
    except OSError:
        return
    try:
        target.rmdir()
    except OSError:
        pass
    if removed:
        try:
            with (out / "cleanup.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps({"objects": removed,
                                         "reason": "rebuildable prompt embedding cache after stage completion",
                                         "released_bytes": freed,
                                         "retained_weights": ["checkpoints/best.ckpt", "checkpoints/latest.ckpt"]},
                                        sort_keys=True) + "\n")
        except OSError:
            pass


def _write_loss_probe(out: Path, group: str) -> dict:
    """Record a deterministic CPU-only loss/gradient probe without touching training state."""
    from cue_sfda.engine.single_dice import single_student_loss

    target_values = [0.10, 0.20, 0.35, 0.49, 0.51, 0.65, 0.80, 0.90]
    probability_values = [0.08, 0.14, 0.24, 0.35, 0.40, 0.60, 0.78, 0.92]
    target = torch.tensor(target_values, dtype=torch.float32)
    probability = torch.tensor(probability_values, dtype=torch.float32)
    logits = torch.logit(probability).detach().requires_grad_(True)
    uncertainty = torch.tensor([0.05, 0.20, 0.35, 0.50, 0.10, 0.25, 0.40, 0.15])
    valid = torch.ones_like(target)
    loss, components = single_student_loss(logits, target, uncertainty, valid, variant=group)
    bce_grad = torch.autograd.grad(components["bce"], logits, retain_graph=True)[0]
    dice_grad = torch.autograd.grad(components["dice"], logits)[0]
    with torch.no_grad():
        survival = 1.0 - uncertainty
        entropy_conf = 1.0 - (-(target * target.clamp_min(torch.finfo(target.dtype).tiny).log2() +
                                (1 - target) * (1 - target).clamp_min(torch.finfo(target.dtype).tiny).log2()))
        base = (survival if group in {"A", "C", "S_BCE"} else
                survival * entropy_conf if group in {"B", "D"} else entropy_conf)
        weight = base * valid
        normalized = torch.zeros_like(weight)
        for foreground in (False, True):
            mask = target >= 0.5 if foreground else target < 0.5
            class_weight = weight * mask
            denominator = class_weight.sum()
            if denominator > 0:
                normalized[mask] = class_weight[mask] / denominator
    soft_window = [index for index, value in enumerate(target_values) if 0.2 <= value < 0.5]
    result = {
        "schema": "confidence-softlabel-loss-probe-v1",
        "method": group,
        "state_changed": False,
        "target_probability": target_values,
        "student_probability": probability_values,
        "voxel_weight_before_class_normalization": weight.tolist(),
        "voxel_weight_after_class_normalization": normalized.tolist(),
        "bce": float(components["bce"].detach()),
        "dice": float(components["dice"].detach()),
        "total": float(loss.detach()),
        "bce_gradient_wrt_logits": bce_grad.tolist(),
        "dice_gradient_wrt_logits": dice_grad.tolist(),
        "soft_target_window_0_2_to_0_5": [
            {"index": index, "target": target_values[index],
             "dice_gradient_wrt_logit": float(dice_grad[index]),
             "dice_gradient_descent_increases_probability": bool(dice_grad[index] < 0)}
            for index in soft_window
        ],
        "numerical_checks": {},
    }
    # p=y, a missing class, and all-zero weights must remain finite and detached.
    equal_logits = torch.logit(target.clamp(1e-5, 1 - 1e-5)).detach().requires_grad_(True)
    equal_loss, _ = single_student_loss(equal_logits, target, uncertainty, valid, variant=group)
    equal_grad = torch.autograd.grad(equal_loss, equal_logits)[0]
    only_foreground = torch.full_like(target, 0.8)
    missing_logits = torch.zeros_like(target, requires_grad=True)
    missing_loss, _ = single_student_loss(missing_logits, only_foreground, uncertainty, valid, variant=group)
    zero_logits = torch.zeros_like(target, requires_grad=True)
    zero_loss, zero_components = single_student_loss(zero_logits, target, torch.zeros_like(target),
                                                       torch.zeros_like(valid), variant=group)
    zero_grad = torch.autograd.grad(zero_loss, zero_logits)[0]
    checks = {
        "p_equals_y_finite": bool(torch.isfinite(equal_loss) and torch.isfinite(equal_grad).all()),
        "missing_class_finite": bool(torch.isfinite(missing_loss)),
        "zero_weight_zero_loss": bool(zero_loss.detach() == 0 and zero_components["weight_sum"].detach() == 0),
        "zero_weight_zero_gradient": bool(torch.equal(zero_grad, torch.zeros_like(zero_grad))),
        "targets_weights_detached": not target.requires_grad,
    }
    if not all(checks.values()) or not torch.isfinite(loss.detach()):
        raise RuntimeError(f"confidence soft-label loss probe failed: {checks}")
    result["numerical_checks"] = checks
    _atomic_json(out / "loss_probe.json", result)
    return result


@contextmanager
def _stage_lock(out: Path):
    path = out / ".single_dice_stage.lock"
    with path.open("a+") as handle:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("another train/evaluate process owns this LAB_DIR") from exc
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _cleanup_uncommitted_writes(out: Path) -> None:
    removed = []
    for parent, directories, files in os.walk(out, topdown=True, followlinks=False):
        parent_path = Path(parent)
        directories[:] = [name for name in directories
                          if not (parent_path / name).is_symlink()]
        for name in files:
            if not name.endswith(".writing"):
                continue
            path = parent_path / name
            try:
                if path.is_symlink() or not path.is_file():
                    continue
                size = path.stat(follow_symlinks=False).st_size
                path.unlink()
                removed.append({"path": str(path.relative_to(out)), "bytes": size})
            except OSError:
                continue
    if removed:
        try:
            with (out / "cleanup.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps({"objects": removed,
                                         "reason": "uncommitted writes from a prior finished attempt",
                                         "released_bytes": sum(item["bytes"] for item in removed),
                                         "retained_weights": ["checkpoints/best.ckpt", "checkpoints/latest.ckpt"]},
                                        sort_keys=True) + "\n")
        except OSError:
            pass


def _record_stage_failure(out: Path, stage: str, group: str, exc: BaseException) -> None:
    """Preserve a traceback and exit code without replacing an earlier trainer record."""
    try:
        failures = out / "failures"
        failures.mkdir(parents=True, exist_ok=True)
        trace_path = failures / f"{stage}_{int(time.time())}_{os.getpid()}.traceback.txt"
        trace_path.write_text(traceback.format_exc(), encoding="utf-8")
        code = int(exc.code) if isinstance(exc, SystemExit) and isinstance(exc.code, int) else (
            130 if isinstance(exc, KeyboardInterrupt) else 1
        )
        exit_path = out / "exit_code.json"
        if not exit_path.exists():
            _atomic_json(exit_path, {"exit_code": code, "stage": stage, "group": group,
                                     "traceback_file": str(trace_path.relative_to(out))})
        else:
            existing = json.loads(exit_path.read_text(encoding="utf-8"))
            if not existing.get("traceback_file"):
                existing["traceback_file"] = str(trace_path.relative_to(out))
                _atomic_json(exit_path, existing)
        status_path = out / "status.json"
        if not status_path.exists():
            _atomic_json(status_path, {"status": "partial" if code in {130, 143} else "failed",
                                       "stage": stage, "group": group})
        log_dir = out / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        with (log_dir / f"{stage}.log").open("a", encoding="utf-8") as stream:
            stream.write(f"stage failure group={group} exit_code={code} traceback={trace_path.name}\n")
    except OSError:
        # Preserve the original stage exception and exit code if failure logging itself fails.
        pass


def run(stage: str) -> None:
    if stage not in {"train", "evaluate"}:
        raise ValueError(f"unsupported stage: {stage}")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["WANDB_MODE"] = "disabled"
    for name in ("http_proxy", "https_proxy", "all_proxy", "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"):
        os.environ.pop(name, None)
    _install_data_compat()
    job = _job()
    out = _lab_dir()
    with _stage_lock(out):
        _cleanup_uncommitted_writes(out)
        config = _configuration(job, out)
        config_path = _write_run_config(out, config)
        group = str(job["method"])
        if stage == "train":
            phase = "pretrain_diagnostic"
            try:
                binding = _verify_cache_binding(job, config)
                _save_training_input_manifest(job, config, out, binding)
                if group in SOFT_LABEL_LOSSES and group not in NEW_EXPERIMENT_GROUPS:
                    from scripts.voxtell_single_dice.confidence_diagnostics import run_confidence_diagnostics

                    run_confidence_diagnostics(config, out)
                    _write_loss_probe(out, group)
                phase = "training"
                if not _reuse_completed_attempt(job, out):
                    from scripts.voxtell_dual.train_group import train
                    return_code = train(SimpleNamespace(config=config_path, group=group, pause_after=None))
                    if return_code not in (None, 0):
                        _atomic_json(out / "exit_code.json", {
                            "exit_code": int(return_code), "stage": "training", "group": group,
                            "reason": "trainer returned a nonzero status",
                        })
                        raise SystemExit(int(return_code))
            except BaseException as exc:
                _record_stage_failure(out, phase, group, exc)
                raise
            finally:
                _cleanup_prompt_cache(out, "prompt_cache")
        else:
            phase = "evaluation"
            try:
                _evaluate_best(out, config)
                if config.get("scheduler_diagnostics", {}).get("a1_paired_probe"):
                    _run_paired_probe_after_evaluation(out)
                log_dir = out / "logs"
                log_dir.mkdir(parents=True, exist_ok=True)
                with (log_dir / "evaluate.log").open("a", encoding="utf-8") as stream:
                    stream.write("independent Validation44 evaluation completed\n")
            except BaseException as exc:
                _record_stage_failure(out, phase, group, exc)
                raise
            finally:
                _cleanup_prompt_cache(out, "evaluation_prompt_cache")
                _cleanup_prompt_cache(out, "paired_probe/prompt_cache")


def _run_paired_probe_after_evaluation(out: Path) -> None:
    """A diagnostic failure is recorded separately after formal train/evaluate succeeded."""
    import gc
    from scripts.voxtell_single_dice.paired_probe import run_a1_paired_probe

    paths = [out / "checkpoints" / name for name in ("best.ckpt", "latest.ckpt")]
    before = {str(path): _sha256(path) for path in paths}
    gc.collect()
    torch.cuda.empty_cache()
    try:
        resolved = json.loads((out / "resolved_config.json").read_text(encoding="utf-8"))
        result = run_a1_paired_probe(resolved, out)
        diagnostic = {"status": result["status"], "path": "paired_probe/paired_probe.json",
                      "state_restored": result["state_restored"]}
    except Exception:
        diagnostic = {"status": "failed", "traceback": traceback.format_exc(),
                      "formal_train_and_validation_preserved": True}
        _atomic_json(out / "paired_probe_failure.json", diagnostic)
        with (out / "logs" / "evaluate.log").open("a", encoding="utf-8") as stream:
            stream.write("A1 paired diagnostic failed; see paired_probe_failure.json\n")
    if {str(path): _sha256(path) for path in paths} != before:
        raise RuntimeError("A1 paired diagnostic changed a formal checkpoint")
    analysis = json.loads((out / "analysis.json").read_text(encoding="utf-8"))
    analysis["diagnostics"]["a1_paired_probe"] = diagnostic
    _atomic_json(out / "analysis.json", analysis)


def _evaluate_best(out: Path, config: dict) -> None:
    import numpy as np
    from cue_sfda.dataset_io import CaseRecord
    from nnunetv2.imageio.nibabel_reader_writer import NibabelIOWithReorient
    from nnunetv2.preprocessing.normalization.default_normalization_schemes import ZScoreNormalization
    from scripts.voxtell_dual.assets import sha256

    resolved_path = out / "resolved_config.json"
    if not resolved_path.is_file():
        raise FileNotFoundError(f"training config is missing: {resolved_path}")
    resolved = json.loads(resolved_path.read_text(encoding="utf-8"))
    best_path = out / "checkpoints/best.ckpt"
    latest_path = out / "checkpoints/latest.ckpt"
    done_path = out / "done.json"
    if not done_path.is_file():
        raise FileNotFoundError("completed training marker is required before independent evaluation")
    done = json.loads(done_path.read_text(encoding="utf-8"))
    if done.get("status") != "completed":
        raise RuntimeError("independent evaluation requires a completed training stage")
    group = str(config["_job"]["method"])
    if group in BOUNDARY_RELOCATION_GROUPS and not _completed_schedule_valid(
        group, int(done["step"]), str(done.get("stop_reason", "")), done.get("validation_history")
    ):
        raise RuntimeError("BR evaluation requires the complete scheduled Validation44 curve and a legal stop reason")
    if int(done.get("successful_optimizer_steps", 0)) <= 0:
        raise RuntimeError("A diagnostic with zero optimizer updates cannot satisfy formal training")
    if done.get("latest_checkpoint_sha256") != sha256(latest_path):
        raise RuntimeError("latest checkpoint hash differs from the committed training marker")
    best = torch.load(best_path, map_location="cpu", weights_only=False)
    if done.get("best_checkpoint_sha256") != sha256(best_path):
        raise RuntimeError("best checkpoint hash differs from the committed training marker")
    if best.get("extra", {}).get("stage") != str(config["_job"]["method"]):
        raise ValueError("best checkpoint group identity differs from job.json")
    split = json.loads(Path(resolved["data"]["split_json"]).read_text(encoding="utf-8"))
    entries = split.get("validation_cases", split.get("validation", split.get("test_cases", split.get("test"))))
    if entries is None or len(entries) != 44:
        raise ValueError("Validation44 list is missing or has the wrong size")
    validation_cases = [CaseRecord(Path(name).name, Path(resolved["data"]["image_dir"]) / Path(name).name)
                        for name in entries]
    if len({case.name for case in validation_cases}) != 44:
        raise ValueError("Validation44 contains duplicate IDs")
    metrics_dir = out / "independent_validation"
    prediction_dir = metrics_dir / "predictions"
    seal_path = metrics_dir / "sealed_predictions.json"
    reuse_sealed = False
    if metrics_dir.exists():
        expected_cases = {case.name for case in validation_cases}
        _validate_existing_sealed_predictions(
            metrics_dir, expected_cases, int(best["iteration"]),
            str(resolved.get("config_hash", "")), str(resolved.get("asset_hash", "")), sha256,
        )
        reuse_sealed = True
    else:
        prediction_dir.mkdir(parents=True)
    if not reuse_sealed:
        from cue_sfda.evaluation import predict_volume
        from cue_sfda.modeling import build_runtime
        from cue_sfda.modeling.lora import (
            load_lora_state_dict,
            load_trainable_parameter_state_dict,
        )

        runtime = build_runtime(resolved, out / "evaluation_prompt_cache")
        load_lora_state_dict(runtime.model, best["student_lora_state"])
        if best.get("student_trainable_state"):
            load_trainable_parameter_state_dict(runtime.model, best["student_trainable_state"])
        reader = NibabelIOWithReorient()
        normalizer = ZScoreNormalization(intensityproperties={})
        sealed_cases = []
        runtime.model.eval()
        with torch.inference_mode():
            for case in validation_cases:
                image, properties = reader.read_images([str(case.image_path)])
                probability = predict_volume(
                    runtime,
                    image,
                    normalizer,
                    resolved,
                    case=case,
                    spacing_mm=tuple(float(value) for value in properties.get("spacing", ())),
                )
                prediction = probability >= float(resolved["evaluation"]["threshold"])
                prediction_path = prediction_dir / case.name
                reader.write_seg(prediction.astype(np.uint8), str(prediction_path), properties)
                sealed_cases.append({"case_id": case.name,
                                     "prediction_path": str(prediction_path.relative_to(metrics_dir)),
                                     "sha256": sha256(prediction_path)})
        _atomic_json(seal_path, {"schema": "voxtell-single-dice-sealed-predictions-v1",
                                 "step": int(best["iteration"]), "case_count": len(sealed_cases),
                                 "config_hash": str(resolved.get("config_hash", "")),
                                 "asset_hash": str(resolved.get("asset_hash", "")),
                                 "cases": sealed_cases})
    scorer = ROOT / "scripts/voxtell_single_dice/score_node.py"
    completed = __import__("subprocess").run(
        [sys.executable, str(scorer), "--node-dir", str(metrics_dir),
         "--gt-dir", str(resolved["evaluation"]["gt_path"]),
         "--label-value", str(resolved["evaluation"]["label_value"]),
         "--image-dir", str(resolved["data"]["image_dir"]),
         "--volume-matched-w-topk",
         "--comparison-analyses", json.dumps(config.get("comparison_analyses", [])),
         *_w_cache_scorer_args(resolved)],
        cwd=ROOT, text=True, capture_output=True, check=False,
    )
    if completed.returncode != 0:
        _atomic_json(metrics_dir / "scorer_failure.json", {
            "return_code": int(completed.returncode), "stdout": completed.stdout[-20000:],
            "stderr": completed.stderr[-20000:], "sealed_predictions_sha256": sha256(seal_path),
        })
        raise RuntimeError(f"Independent Validation44 scorer failed: {completed.stderr[-4000:]}")
    result = json.loads((metrics_dir / "metrics_summary.json").read_text(encoding="utf-8"))
    nonfinite_summary_fields = list(result.pop("nonfinite_summary_fields", []))
    result, additional_nonfinite = _json_safe_metric_summary(result, np)
    nonfinite_summary_fields.extend(additional_nonfinite)
    if abs(float(result["mean_dice"]) - float(best["best_validation_dice"])) > 1e-6:
        raise RuntimeError("reloaded best checkpoint does not reproduce its committed Validation44 Dice")
    best_node = out / "validation/runs" / f"step_{int(best['iteration']):04d}" / "metrics_per_case.csv"
    if not best_node.is_file():
        raise FileNotFoundError(f"best checkpoint validation record is missing: {best_node}")
    with best_node.open("r", newline="", encoding="utf-8") as stream:
        expected_hashes = {row["case"]: row["prediction_mask_sha256"] for row in csv.DictReader(stream)}
    with (metrics_dir / "metrics_per_case.csv").open("r", newline="", encoding="utf-8") as stream:
        actual_hashes = {row["case"]: row["prediction_mask_sha256"] for row in csv.DictReader(stream)}
    _assert_prediction_hashes_match(expected_hashes, actual_hashes)
    removed, released = [], 0
    for path in prediction_dir.iterdir():
        if path.is_symlink() or not path.is_file():
            continue
        size = path.stat(follow_symlinks=False).st_size
        path.unlink()
        removed.append({"path": str(path.relative_to(out)), "bytes": size})
        released += size
    prediction_dir.rmdir()
    _atomic_json(out / "independent_validation_cleanup.json", {
        "objects": removed,
        "reason": "reloaded-best Dice and binary prediction hashes passed independent validation",
        "released_bytes": released,
        "retained": ["independent_validation/sealed_predictions.json",
                     "independent_validation/metrics_per_case.csv",
                     "independent_validation/metrics_summary.json"],
    })
    _atomic_json(out / "validation.json", _flat_validation_metrics(
        result, int(best["iteration"]), float(best["best_validation_dice"]), np))
    curve = []
    nodes = out / "validation/nodes"
    if nodes.is_dir():
        for path in sorted(nodes.glob("step_*.json")):
            row = json.loads(path.read_text(encoding="utf-8"))
            if row.get("status") == "committed":
                curve.append({"step": int(row["step"]), "Dice": float(row["mean_dice"])})
    sample_path = metrics_dir / "metrics_per_case.csv"
    sample_metrics = []
    if sample_path.is_file():
        with sample_path.open("r", newline="", encoding="utf-8") as stream:
            sample_metrics = list(csv.DictReader(stream))
    training_records = []
    training_log = out / "training.jsonl"
    if training_log.is_file():
        for line in training_log.read_text(encoding="utf-8").splitlines():
            if line.strip():
                training_records.append(json.loads(line))
    nonzero_gradients = [row for row in training_records
                         if isinstance(row.get("gradient_norm"), (int, float))
                         and float(row["gradient_norm"]) > 0.0]
    no_optimizer_update = [row for row in training_records
                           if not bool(row.get("optimizer_step_executed"))]
    no_effective_window_updates = [row for row in no_optimizer_update
                                   if int(row.get("effective_patches", 0)) == 0]
    parameter_hashes = [row["parameter_state_sha256"] for row in training_records
                        if row.get("parameter_state_sha256")]
    sampled_case_ids = {str(row.get("case_id")) for row in training_records if row.get("case_id")}
    auxiliary_only_case_ids = {str(row.get("case_id")) for row in training_records
                               if int(row.get("auxiliary_only_candidate_windows", 0)) > 0}
    actual_config = dict(resolved)
    actual_config.update({
        "method": str(config["_job"]["method"]),
        "variant": str(_job()["variant"]),
        "hypothesis_id": str(config["_job"].get("hypothesis_id", "")),
        "loss": config["_job"].get("loss"),
        "seed": int(config["_job"]["seed"]),
        "dataset_split_hash": str(_job()["dataset_split_hash"]),
        "initialization_hash": str(_job()["initialization_hash"]),
        "learning_rate": float(config["train"]["learning_rate"]),
        "training_budget": config["_job"].get("training_budget"),
        "steps": int(config["experiment"]["max_steps"]),
    })
    optimizer_steps = int(done.get("successful_optimizer_steps", 0))
    analysis = {
        "actual_config": actual_config,
        "curve": curve,
        "validation": {"metric": "Dice", "split": "Validation44", "summary": result,
                       "best_iteration": int(best["iteration"]),
                       "nonfinite_summary_fields": nonfinite_summary_fields},
        "checkpoints": [
            {"path": str(best_path), "sha256": sha256(best_path), "iteration": int(best["iteration"]),
             "metric": float(best["best_validation_dice"])},
            {"path": str(latest_path), "sha256": str(done["latest_checkpoint_sha256"]),
             "iteration": int(done["step"]), "metric": done.get("latest_validation_dice")},
        ],
        "sample_metrics": sample_metrics,
        "actual_budget": _actual_budget_summary(done, training_records),
        "diagnostics": {"method": config["_job"]["method"], "seed": config["_job"]["seed"],
                        "initialization_sha256": str(resolved.get("initialization_hash", "")),
                        "ema_update_count": int(done.get("ema_update_count", 0)),
                        "nonzero_gradient_case_iterations": len(nonzero_gradients),
                        "no_optimizer_update_case_iterations": len(no_optimizer_update),
                        "no_effective_window_skip_case_iterations": len(no_effective_window_updates),
                        "no_update_with_effective_windows_case_iterations": (
                            len(no_optimizer_update) - len(no_effective_window_updates)),
                        "optimizer_steps_with_nonzero_gradient": sum(
                            int(bool(row.get("optimizer_step_executed"))) for row in nonzero_gradients),
                        "parameter_state_hash_count": len(parameter_hashes),
                        "distinct_parameter_state_hashes": len(set(parameter_hashes)),
                        "reloaded_binary_outputs_match_committed_best": True,
                        "sampled_train_case_count": len(sampled_case_ids),
                        "auxiliary_only_candidate_case_count_among_sampled": len(auxiliary_only_case_ids),
                        "candidate_windows_across_sampled_iterations": sum(
                            int(row.get("candidate_windows", 0)) for row in training_records),
                        "auxiliary_only_candidate_windows_across_sampled_iterations": sum(
                            int(row.get("auxiliary_only_candidate_windows", 0)) for row in training_records),
                        "guard_trigger_count": sum(int(bool(row.get("guard_triggered")))
                                                    for row in training_records),
                        "guard_projection_count": sum(
                            int(bool((row.get("guard") or {}).get("applied")))
                            for row in training_records),
                        "guard_linear_residual_max": max(
                            [float((row["guard"] or {}).get("residual", 0.0))
                             for row in training_records if isinstance(row.get("guard"), dict)
                             and isinstance((row["guard"] or {}).get("residual"), (int, float))]
                            or [0.0]
                        ),
                        "guard_reference_coverage": (
                            json.loads((out / "reference_guard.json").read_text(encoding="utf-8"))
                            if (out / "reference_guard.json").is_file() else None),
                        "resumed_completed_attempt": (
                            json.loads((out / "resumed_completed_attempt.json").read_text(encoding="utf-8"))
                            if (out / "resumed_completed_attempt.json").is_file() else None),
                        "pe_cache_used": False},
    }
    if config["_job"]["method"] in BOUNDARY_RELOCATION_GROUPS:
        mode_counts = {"none": 0, "inward": 0, "outward": 0, "nonuniform": 0}
        for row in training_records:
            for mode, count in (row.get("synthetic_relocation_mode_counts") or {}).items():
                mode_counts[str(mode)] = mode_counts.get(str(mode), 0) + int(count)
        relocation_rows = [row for row in training_records
                           if int(sum((row.get("synthetic_relocation_mode_counts") or {}).values())) > 0]
        analysis["diagnostics"].update({
            "synthetic_relocation_mode_counts": mode_counts,
            "synthetic_relocation_contour_voxels": sum(
                int(row.get("synthetic_relocation_contour_voxels", 0)) for row in training_records),
            "training_iterations_with_relocation": len(relocation_rows),
            "mean_relocation_gate": (
                float(np.mean([float(row["mean_relocation_gate"]) for row in relocation_rows]))
                if relocation_rows else None),
            "mean_predicted_displacement_mm": (
                float(np.mean([float(row["mean_predicted_displacement_mm"]) for row in relocation_rows]))
                if relocation_rows else None),
            "natural_overlap_supervision": bool(
                config.get("boundary_relocation", {}).get("natural_overlap_supervision", False)
            ),
            "natural_overlap_loss_weight": float(
                config.get("boundary_relocation", {}).get("overlap_loss_weight", 0.0)
            ),
            "natural_overlap_pairs": sum(
                int(row.get("natural_overlap_pairs", 0)) for row in training_records
            ),
            "natural_overlap_voxels": sum(
                int(row.get("natural_overlap_voxels", 0)) for row in training_records
            ),
            "mean_natural_overlap_loss": (
                float(np.mean([
                    float(row["mean_natural_overlap_loss"]) for row in training_records
                    if int(row.get("natural_overlap_pairs", 0)) > 0
                ]))
                if any(int(row.get("natural_overlap_pairs", 0)) > 0 for row in training_records)
                else None
            ),
        })
        for name, count_name in [("mean_valid_relocation_gate", "relocation_safe_voxels"),
                                 ("mean_contour_relocation_gate", "relocation_contour_safe_voxels"),
                                 ("mean_contour_displacement_mm", "relocation_contour_safe_voxels")]:
            count = sum(int(row.get(count_name, 0)) for row in training_records)
            analysis["diagnostics"][name] = (
                sum(float(row.get(name, 0)) * int(row.get(count_name, 0)) for row in training_records) / count
                if count else None
            )
        analysis["diagnostics"]["gate_averaging_note"] = (
            "mean_relocation_gate includes padded/unsafe zero gates; valid and contour means exclude them"
        )
    if (out / "diagnostics.json").is_file():
        analysis["diagnostics"]["confidence_diagnostics"] = json.loads(
            (out / "diagnostics.json").read_text(encoding="utf-8")
        )
    if (out / "loss_probe.json").is_file():
        analysis["diagnostics"]["loss_probe"] = json.loads(
            (out / "loss_probe.json").read_text(encoding="utf-8")
        )
    _atomic_json(out / "analysis.json", analysis)
    group = str(config["_job"]["method"])
    best_dice = float(best["best_validation_dice"])
    strongest_reference = 0.342520
    difference = best_dice - strongest_reference
    signed_difference = f"{difference:+.6f}"
    update_count = int(done.get("successful_optimizer_steps", 0))
    stop_reason = str(done.get("stop_reason", "unknown"))
    summary = (
        f"# {group} 组中文小结\n\n"
        f"- 最佳 Validation44 Dice：{best_dice:.6f}，step {int(best['iteration'])}。\n"
        f"- 最新完整验证 Dice：{float(done.get('latest_validation_dice') or 0.0):.6f}，step {int(done['step'])}。\n"
        f"- 训练：{int(done['step'])} 次病例迭代，{update_count} 次成功优化更新；停止原因为 `{stop_reason}`。\n"
        f"- 历史强对照 A1：0.342520；本组差值 {signed_difference}。W 为 0.340589，A0 为 0.341619。\n"
        f"- 独立 Validation44 已重载 best.ckpt 复评，并通过逐例二值预测哈希核验。\n"
        f"- best：`{best_path}`；latest：`{latest_path}`；验证指标：`{out / 'validation.json'}`；分析：`{out / 'analysis.json'}`。\n"
    )
    summary_path = out / "summary_zh.md"
    temporary = summary_path.with_name(summary_path.name + f".{os.getpid()}.writing")
    try:
        with temporary.open("w", encoding="utf-8") as stream:
            stream.write(summary)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, summary_path)
    finally:
        if temporary.is_file() and not temporary.is_symlink():
            temporary.unlink()
