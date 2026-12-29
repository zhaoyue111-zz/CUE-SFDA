from __future__ import annotations

import csv
import json
import os
import random
from contextlib import contextmanager, nullcontext
from pathlib import Path

import numpy as np
import torch

from cue_sfda.dataset_io import CaseRecord, TargetVolumeStore
from cue_sfda.engine.high_only_fixed import load_pairwise_hard_partition
from cue_sfda.evaluation import evaluate
from cue_sfda.high_selection.amp import scaler_will_skip_step
from cue_sfda.method.augmentations import StrongViewGenerator
from cue_sfda.method.losses import (
    balanced_masked_binary_cross_entropy,
    masked_soft_dice_loss,
)
from cue_sfda.modeling.lora import lora_state_dict, trainable_parameter_state_dict
from cue_sfda.utils import save_json


METRICS = ("dice", "iou", "precision", "recall", "hd95", "asd")


def _case_id(name: str) -> str:
    return name[:-7] if name.lower().endswith(".nii.gz") else Path(name).stem


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"Refusing to write empty CSV: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


class SharedBackboneEMATeacher:
    """Keep a second LoRA state while sharing the frozen VoxTell backbone."""

    def __init__(self, runtime, decay: float) -> None:
        self.model = runtime.model
        self.student_parameters = list(runtime.trainable_parameters)
        self.decay = float(decay)
        if not 0.0 <= self.decay < 1.0:
            raise ValueError("EMA decay must be in [0, 1)")
        self.teacher_parameters = [
            parameter.detach().clone() for parameter in self.student_parameters
        ]
        self.update_count = 0

    @torch.no_grad()
    def update(self) -> None:
        for teacher, student in zip(
            self.teacher_parameters, self.student_parameters, strict=True
        ):
            teacher.mul_(self.decay).add_(student.detach(), alpha=1.0 - self.decay)
        self.update_count += 1

    @contextmanager
    def activate(self):
        student_snapshot = [
            parameter.detach().clone() for parameter in self.student_parameters
        ]
        was_training = self.model.training
        try:
            with torch.no_grad():
                for parameter, teacher in zip(
                    self.student_parameters, self.teacher_parameters, strict=True
                ):
                    parameter.copy_(teacher)
            self.model.eval()
            yield
        finally:
            with torch.no_grad():
                for parameter, student in zip(
                    self.student_parameters, student_snapshot, strict=True
                ):
                    parameter.copy_(student)
            self.model.train(was_training)

    def state_dict(self) -> list[torch.Tensor]:
        return [parameter.detach().cpu() for parameter in self.teacher_parameters]


class FixedPixelReliability:
    def __init__(self, cache_dir: str | Path, cases: list[CaseRecord]) -> None:
        self.cache_dir = Path(cache_dir).expanduser().resolve()
        if not self.cache_dir.is_dir():
            raise FileNotFoundError(f"Pixel PE cache does not exist: {self.cache_dir}")
        missing = [
            case.name
            for case in cases
            if not (self.cache_dir / f"{_case_id(case.name)}.npz").is_file()
        ]
        if missing:
            raise FileNotFoundError(
                f"Pixel PE cache is missing {len(missing)} training cases: {missing[:5]}"
            )
        self.memory_case: str | None = None
        self.memory_weight: np.ndarray | None = None

    def patch(
        self,
        case: CaseRecord,
        slicer: tuple[slice, slice, slice],
        device: torch.device,
    ) -> torch.Tensor:
        if self.memory_case != case.name:
            path = self.cache_dir / f"{_case_id(case.name)}.npz"
            with np.load(path, allow_pickle=False) as payload:
                weight = payload["weight"].astype(np.float32, copy=False)
            if weight.ndim != 4 or weight.shape[0] != 1:
                raise ValueError(f"Invalid Pixel PE weight shape in {path}: {weight.shape}")
            if not np.isfinite(weight).all() or weight.min() < 0.0 or weight.max() > 1.0:
                raise ValueError(f"Pixel PE weight is outside [0,1]: {path}")
            self.memory_weight = weight
            self.memory_case = case.name
        if self.memory_weight is None:
            raise RuntimeError("Pixel PE cache was not initialized")
        patch = np.ascontiguousarray(
            self.memory_weight[(slice(None), *slicer)]
        )
        return torch.from_numpy(patch).unsqueeze(0).to(device, non_blocking=True)


class EMASelfTrainingExperiment:
    def __init__(self, config: dict, runtime, train_cases: list[CaseRecord], logger) -> None:
        self.config = config
        self.runtime = runtime
        self.model = runtime.model
        self.embedding = runtime.embedding
        self.device = runtime.device
        self.train_cases = train_cases
        self.logger = logger
        self.settings = dict(config["ema_self_training"])
        self.variant = str(self.settings["variant"])
        if self.variant not in {"P1", "P2"}:
            raise ValueError("ema_self_training.variant must be P1 or P2")
        self.patch_size = tuple(int(value) for value in config["data"]["patch_size"])
        self.store = TargetVolumeStore(self.patch_size)
        seed = int(config["experiment"]["seed"])
        self.generator = torch.Generator().manual_seed(seed)
        self.views = StrongViewGenerator(config["method"], seed + 1)
        self.optimizer = torch.optim.AdamW(
            runtime.trainable_parameters,
            lr=float(config["train"]["learning_rate"]),
            weight_decay=float(config["train"]["weight_decay"]),
        )
        self.amp_enabled = bool(config["model"].get("amp", True))
        self.amp_enabled = self.amp_enabled and self.device.type == "cuda"
        amp_init_scale = float(config.get("model", {}).get("amp_init_scale", 65536.0))
        self.scaler = torch.amp.GradScaler(
            "cuda", enabled=self.amp_enabled, init_scale=amp_init_scale
        )
        self.teacher = SharedBackboneEMATeacher(
            runtime, float(self.settings["ema_decay"])
        )
        self.tile_step_size = float(config["train"]["tile_step_size"])
        self.pe = (
            FixedPixelReliability(self.settings["pixel_pe_cache_dir"], train_cases)
            if self.variant == "P2"
            else None
        )
        self.successful_steps = 0
        self.ema_interval = int(self.settings["ema_update_every_successful_steps"])
        if self.ema_interval != 100 and not bool(config.get("allow_ema_interval_search", False)):
            raise ValueError("EMA update interval must be exactly 100 successful steps")

    def _autocast(self):
        if not self.amp_enabled:
            return nullcontext()
        return torch.autocast(device_type="cuda", dtype=torch.float16)

    def _patch(
        self, volume: torch.Tensor, slicer: tuple[slice, slice, slice]
    ) -> torch.Tensor:
        return self.store.extract_patch(volume, slicer).unsqueeze(0).to(
            self.device, non_blocking=True
        )

    def train_iteration(self, case: CaseRecord, partner: CaseRecord) -> dict:
        case_volume, case_slicers = self.store.sliding_window(
            case, self.tile_step_size
        )
        partner_volume, partner_slicers = self.store.sliding_window(
            partner, self.tile_step_size
        )
        self.optimizer.zero_grad(set_to_none=True)
        was_training = self.model.training
        loss_sum = 0.0
        bce_sum = 0.0
        dice_sum = 0.0
        effective_patches = 0
        raw_foreground_voxels = 0
        reliability_sum = 0.0
        threshold = float(self.config["method"]["probability_threshold"])
        minimum = int(self.config["method"]["min_pseudo_foreground_voxels"])
        bce_weight = float(self.config["train"]["high_bce_weight"])
        dice_weight = float(self.config["train"]["high_dice_weight"])

        for patch_index, slicer in enumerate(case_slicers):
            partner_slicer = partner_slicers[patch_index % len(partner_slicers)]
            image = self._patch(case_volume, slicer)
            partner_image = self._patch(partner_volume, partner_slicer)
            with self.teacher.activate():
                with torch.no_grad(), self._autocast():
                    teacher_logits = self.model(image, self.embedding)
                target = torch.sigmoid(teacher_logits.float()).detach()
            foreground_voxels = int((target >= threshold).sum().item())
            raw_foreground_voxels += foreground_voxels
            if foreground_voxels < minimum:
                continue

            student_view = self.views.make_views(
                image, partner_image, count=2
            )[1]
            self.model.train()
            with self._autocast():
                student_logits = self.model(student_view.image, self.embedding)
            student_probability = student_view.align(
                torch.sigmoid(student_logits.float())
            )
            weight = (
                torch.ones_like(target)
                if self.pe is None
                else self.pe.patch(case, slicer, self.device)
            )
            if weight.shape != target.shape:
                raise ValueError(
                    f"PE/target shape mismatch for {case.name}: "
                    f"{tuple(weight.shape)} vs {tuple(target.shape)}"
                )
            bce = balanced_masked_binary_cross_entropy(
                student_probability, target, weight, threshold=threshold
            )
            dice = masked_soft_dice_loss(student_probability, target, weight)
            loss = bce_weight * bce + dice_weight * dice
            if not torch.isfinite(loss):
                raise FloatingPointError(
                    f"Non-finite {self.variant} loss for {case.name} patch {patch_index}"
                )
            self.scaler.scale(loss).backward()
            loss_sum += float(loss.detach())
            bce_sum += float(bce.detach())
            dice_sum += float(dice.detach())
            reliability_sum += float(weight.detach().mean())
            effective_patches += 1

        step_executed = False
        if effective_patches > 0:
            self.scaler.unscale_(self.optimizer)
            for parameter in self.runtime.trainable_parameters:
                if parameter.grad is not None:
                    parameter.grad.div_(effective_patches)
            torch.nn.utils.clip_grad_norm_(
                self.runtime.trainable_parameters,
                float(self.config["train"]["max_grad_norm"]),
            )
            will_skip = scaler_will_skip_step(self.scaler, self.optimizer)
            self.scaler.step(self.optimizer)
            self.scaler.update()
            step_executed = not will_skip
        else:
            self.optimizer.zero_grad(set_to_none=True)
        self.model.train(was_training)

        ema_updated = False
        if step_executed:
            self.successful_steps += 1
            if self.successful_steps % self.ema_interval == 0:
                self.teacher.update()
                ema_updated = True
        denominator = max(effective_patches, 1)
        return {
            "case_id": case.name,
            "partner_case_id": partner.name,
            "patches": len(case_slicers),
            "effective_patches": effective_patches,
            "skipped_patches": len(case_slicers) - effective_patches,
            "loss": loss_sum / denominator,
            "balanced_bce": bce_sum / denominator,
            "dice_loss": dice_sum / denominator,
            "mean_reliability": reliability_sum / denominator,
            "raw_foreground_voxels": raw_foreground_voxels,
            "optimizer_step_executed": int(step_executed),
            "successful_optimizer_steps": self.successful_steps,
            "ema_updated": int(ema_updated),
            "ema_update_count": self.teacher.update_count,
        }

    def save_checkpoint(self, path: Path, iteration: int, extra: dict | None = None) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        trainable_parameters = getattr(
            getattr(self, "runtime", None), "trainable_parameters", None
        )
        payload = {
            "format_version": 1,
            "experiment": self.variant,
            "iteration": int(iteration),
            "student_lora_state": lora_state_dict(self.model),
            "student_trainable_state": trainable_parameter_state_dict(
                self.model, trainable_parameters
            ),
            "teacher_lora_parameters": self.teacher.state_dict(),
            "optimizer_state": self.optimizer.state_dict(),
            "scheduler_state": (
                self.scheduler.state_dict() if hasattr(self, "scheduler") else None
            ),
            "scaler_state": self.scaler.state_dict(),
            "successful_optimizer_steps": self.successful_steps,
            "ema_update_count": self.teacher.update_count,
            "ema_decay": self.teacher.decay,
            "config": self.config,
            "rng_state": {
                "sampler": self.generator.get_state(),
                "view": self.views.generator.get_state(),
                "view_python": self.views.python_generator.getstate(),
                "prompt": (
                    self.prompt_generator.get_state()
                    if hasattr(self, "prompt_generator") else None
                ),
                "reference": (
                    self.reference_generator.get_state()
                    if hasattr(self, "reference_generator") else None
                ),
                "style": (
                    self.style_generator.get_state()
                    if hasattr(self, "style_generator") else None
                ),
                "region": (
                    self.region_generator.get_state()
                    if hasattr(self, "region_generator") else None
                ),
                "python": random.getstate(),
                "numpy": np.random.get_state(),
                "torch": torch.get_rng_state(),
                "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            },
            "extra": dict(extra or {}),
        }
        temporary = path.with_suffix(path.suffix + ".writing")
        try:
            with temporary.open("wb") as handle:
                torch.save(payload, handle)
                handle.flush()
                os.fsync(handle.fileno())
            checked = torch.load(temporary, map_location="cpu", weights_only=False)
            required = ("student_lora_state", "student_trainable_state", "teacher_lora_parameters", "optimizer_state", "scheduler_state",
                        "scaler_state", "rng_state", "config", "iteration",
                        "successful_optimizer_steps", "ema_update_count")
            if checked["iteration"] != int(iteration) or any(key not in checked for key in required):
                raise ValueError("Incomplete EMA checkpoint write")
            if (not checked["student_lora_state"] or not checked["student_trainable_state"] or
                    not checked["teacher_lora_parameters"]):
                raise ValueError("Checkpoint model or EMA state is empty")
            if not all(key in checked["rng_state"] for key in (
                "sampler", "view", "view_python", "python", "numpy", "torch", "cuda"
            )):
                raise ValueError("Checkpoint RNG state is incomplete")
            if checked.get("extra", {}).get("reconstructed_c2_implementation"):
                extra = checked["extra"]
                if not extra.get("candidate_cache_fingerprint") or not extra.get("base_checkpoint_sha256"):
                    raise ValueError("Incomplete reconstructed C2 checkpoint binding")
            os.replace(temporary, path)
        finally:
            if temporary.is_file() and not temporary.is_symlink():
                released = temporary.stat().st_size
                temporary.unlink()
                try:
                    with (path.parent / "cleanup.jsonl").open("a", encoding="utf-8") as stream:
                        print(json.dumps({"file": temporary.name, "reason": "incomplete checkpoint",
                                          "released_bytes": released,
                                          "retained": [f"best{path.suffix}", f"latest{path.suffix}"]}), file=stream)
                except OSError:
                    pass
        return path


def _read_evaluation(path: Path) -> dict[str, dict[str, float | int]]:
    with path.open("r", newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    return {
        str(row["case"]): {
            **{metric: float(row[metric]) for metric in METRICS},
            "background_iou": float(row.get("background_iou", "nan")),
            "miou": float(row.get("miou", "nan")),
            "predicted_voxels": int(row["predicted_voxels"]),
            "predicted_volume_mm3": float(row["predicted_volume_mm3"]),
            "empty_prediction": int(row["empty_prediction"]),
            "hd95_valid": int(np.isfinite(float(row["hd95"]))),
            "asd_valid": int(np.isfinite(float(row["asd"]))),
        }
        for row in rows
    }


def _evaluation_rows(
    iteration: int,
    role: str,
    values: dict[str, dict[str, float | int]],
    groups: dict[str, str | set[str]],
) -> tuple[list[dict], list[dict]]:
    summary_rows: list[dict] = []
    case_rows: list[dict] = []
    memberships = {
        case_id: ({value} if isinstance(value, str) else set(value))
        for case_id, value in groups.items()
    }
    for tags in memberships.values():
        if ("high" in tags or "low" in tags) and "test" not in tags and "validation" not in tags:
            tags.add("train")
    for group in (
        "train", "high", "low", "validation", "test", "all",
        "dice_0_0.1", "dice_0.1_0.5", "dice_0.5_plus",
    ):
        selected = sorted(
            case_id
            for case_id in values
            if group == "all" or group in memberships[case_id]
        )
        if not selected:
            continue
        row: dict[str, float | int | str] = {
            "iteration": iteration,
            "model": role,
            "group": group,
            "case_count": len(selected),
        }
        for metric in METRICS:
            metric_values = np.asarray(
                [float(values[case_id][metric]) for case_id in selected],
                dtype=np.float64,
            )
            finite = np.isfinite(metric_values)
            row[f"mean_{metric}"] = float(np.mean(metric_values[finite])) if finite.any() else float("nan")
            if metric in {"hd95", "asd"}:
                row[f"{metric}_valid_cases"] = int(finite.sum())
                row[f"{metric}_infinite_cases"] = int(np.isinf(metric_values).sum())
                row[f"{metric}_invalid_cases"] = int(np.isnan(metric_values).sum())
        for name in ("background_iou", "miou"):
            metric_values = np.asarray([float(values[case_id].get(name, float("nan"))) for case_id in selected])
            finite = np.isfinite(metric_values)
            row[f"mean_{name}"] = float(np.mean(metric_values[finite])) if finite.any() else float("nan")
        row["mean_predicted_voxels"] = float(
            np.mean([int(values[case_id]["predicted_voxels"]) for case_id in selected])
        )
        row["mean_predicted_volume_mm3"] = float(
            np.mean(
                [float(values[case_id]["predicted_volume_mm3"]) for case_id in selected]
            )
        )
        row["empty_prediction_cases"] = int(
            sum(int(values[case_id]["empty_prediction"]) for case_id in selected)
        )
        summary_rows.append(row)
    for case_id in sorted(values):
        case_rows.append(
            {
                "iteration": iteration,
                "model": role,
                "case_id": case_id,
                "group": ";".join(sorted(memberships[case_id])),
                **values[case_id],
            }
        )
    return summary_rows, case_rows


def run_ema_self_training(
    config: dict,
    runtime,
    train_cases: list[CaseRecord],
    test_cases: list[CaseRecord],
    gt_path: str | Path,
    output_dir: str | Path,
    logger,
) -> dict:
    output_root = Path(output_dir).expanduser().resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    settings = config["ema_self_training"]
    total_iterations = int(config["method"]["iterations"])
    if total_iterations != 2000:
        raise ValueError("P1/P2 require exactly 2000 maximum iterations")
    if int(config["train"]["early_stopping_patience"]) != 500:
        raise ValueError("P1/P2 require patience=500 iterations")
    if str(config["model"]["prompt"]) != "liver cancer":
        raise ValueError("P1/P2 require the fixed prompt 'liver cancer'")
    if not np.isclose(float(settings["ema_decay"]), 0.99):
        raise ValueError("P1/P2 require EMA decay=0.99")
    if not bool(config["train"].get("balance_high_bce", False)):
        raise ValueError("P1/P2 require P0 Balanced BCE")
    if int(config.get("gradient_accumulation", {}).get("cases_per_optimizer_step", 1)) != 1:
        raise ValueError("P1/P2 must inherit P0's one-case optimizer steps")
    forbidden = {
        "dynamic_hard": str(config.get("dynamic_hard", {}).get("mode", "none")) != "none",
        "high_selection": str(config.get("high_selection", {}).get("mode", "none")) != "none",
        "image_discount": bool(config.get("image_uncertainty")),
    }
    enabled = [name for name, value in forbidden.items() if value]
    if enabled:
        raise ValueError(f"Forbidden mechanisms are enabled: {enabled}")
    if len(train_cases) != 101 or len(test_cases) != 44:
        raise ValueError(
            f"Expected Train=101/Test=44, got {len(train_cases)}/{len(test_cases)}"
        )

    route, route_rows = load_pairwise_hard_partition(
        settings["p0_partition_scores_csv"], train_cases, prompt_weight=0.6
    )
    all_cases = [*train_cases, *test_cases]
    groups = {
        **{case.name: route[case.name] for case in train_cases},
        **{case.name: "test" for case in test_cases},
    }
    if len(groups) != 145:
        raise ValueError("Evaluation grouping must contain exactly 145 unique cases")
    partition_rows = [*route_rows]
    partition_rows.extend(
        {
            "case_id": case.name,
            "assigned_branch": "test",
            "metric": "",
            "image_weight": "",
            "prompt_weight": "",
            "gating": "",
            "confidence": "",
            "rank_all101": "",
            "empty_prediction": "",
        }
        for case in test_cases
    )
    _write_csv(output_root / "evaluation_partition.csv", partition_rows)
    save_json(
        {
            "training_sampling": "uniform over all 101 training cases",
            "routing_used_for_training": False,
            "high": 59,
            "low": 42,
            "test": 44,
            "all": 145,
            "teacher_student_initialization": "same original VoxTell + identical LoRA initialization",
            "shared_frozen_backbone": True,
            "teacher_trainable": False,
            "pixel_pe_refresh": False,
            "early_stopping_metric": "Student All-145 mean Dice",
            "early_stopping_patience_iterations": 500,
        },
        output_root / "experiment_contract.json",
    )
    with (output_root / "resolved_config.json").open("w", encoding="utf-8") as handle:
        json.dump(config, handle, ensure_ascii=False, indent=2, default=str)

    experiment = EMASelfTrainingExperiment(config, runtime, train_cases, logger)
    checkpoint_dir = output_root / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    training_rows: list[dict] = []
    summary_rows: list[dict] = []
    per_case_rows: list[dict] = []
    best_dice = float("-inf")
    best_iteration = 0
    stop_iteration: int | None = None
    stop_reason = "max_iterations"
    evaluation_every = int(settings["evaluation_every"])
    if evaluation_every != 60:
        raise ValueError("P1/P2 evaluation interval must be 60 iterations")
    extra_evaluations = {int(value) for value in settings.get("extra_evaluation_iterations", [])}

    def run_evaluation(iteration: int) -> float:
        nonlocal best_dice, best_iteration
        role_values: dict[str, dict[str, dict[str, float | int]]] = {}
        evaluate(
            config,
            runtime,
            all_cases,
            gt_path,
            output_root / "evaluations" / f"iteration_{iteration:06d}" / "student",
            logger,
            save_predictions=False,
        )
        role_values["student"] = _read_evaluation(
            output_root
            / "evaluations"
            / f"iteration_{iteration:06d}"
            / "student"
            / "metrics_per_case.csv"
        )
        with experiment.teacher.activate():
            evaluate(
                config,
                runtime,
                all_cases,
                gt_path,
                output_root / "evaluations" / f"iteration_{iteration:06d}" / "teacher",
                logger,
                save_predictions=False,
            )
        role_values["teacher"] = _read_evaluation(
            output_root
            / "evaluations"
            / f"iteration_{iteration:06d}"
            / "teacher"
            / "metrics_per_case.csv"
        )
        for role in ("student", "teacher"):
            rows, cases = _evaluation_rows(
                iteration, role, role_values[role], groups
            )
            summary_rows.extend(rows)
            per_case_rows.extend(cases)
            for row in rows:
                logger.info(
                    "iteration=%d model=%s group=%s n=%d Dice=%.6f mIoU=%.6f "
                    "Precision=%.6f Recall=%.6f volume_mm3=%.3f empty=%d",
                    iteration,
                    role,
                    row["group"],
                    row["case_count"],
                    row["mean_dice"],
                    row["mean_iou"],
                    row["mean_precision"],
                    row["mean_recall"],
                    row["mean_predicted_volume_mm3"],
                    row["empty_prediction_cases"],
                )
        _write_csv(output_root / "metrics_summary.csv", summary_rows)
        _write_csv(output_root / "metrics_per_case.csv", per_case_rows)
        student_all_dice = next(
            float(row["mean_dice"])
            for row in reversed(summary_rows)
            if row["iteration"] == iteration
            and row["model"] == "student"
            and row["group"] == "all"
        )
        if student_all_dice > best_dice:
            best_dice = student_all_dice
            best_iteration = iteration
            experiment.save_checkpoint(
                checkpoint_dir / "best.pt",
                iteration,
                {"best_student_all_dice": best_dice},
            )
        return student_all_dice

    experiment.save_checkpoint(checkpoint_dir / "iteration_000000.pt", 0)
    run_evaluation(0)
    experiment.model.train()
    for iteration in range(1, total_iterations + 1):
        case_index = int(
            torch.randint(len(train_cases), (1,), generator=experiment.generator).item()
        )
        partner_index = int(
            torch.randint(len(train_cases), (1,), generator=experiment.generator).item()
        )
        metrics = experiment.train_iteration(
            train_cases[case_index], train_cases[partner_index]
        )
        training_rows.append({"iteration": iteration, **metrics})
        if iteration == 1 or iteration % int(config["train"]["log_every"]) == 0:
            logger.info(
                "iteration=%d/%d variant=%s case=%s loss=%.6f BCE=%.6f DiceLoss=%.6f "
                "effective=%d/%d step=%d successful_steps=%d ema_updates=%d",
                iteration,
                total_iterations,
                experiment.variant,
                metrics["case_id"],
                metrics["loss"],
                metrics["balanced_bce"],
                metrics["dice_loss"],
                metrics["effective_patches"],
                metrics["patches"],
                metrics["optimizer_step_executed"],
                metrics["successful_optimizer_steps"],
                metrics["ema_update_count"],
            )
        should_evaluate = iteration % evaluation_every == 0
        should_evaluate = should_evaluate or iteration in extra_evaluations
        should_evaluate = should_evaluate or iteration == total_iterations
        if should_evaluate:
            _write_csv(output_root / "training_curve.csv", training_rows)
            experiment.save_checkpoint(
                checkpoint_dir / f"iteration_{iteration:06d}.pt", iteration
            )
            run_evaluation(iteration)
            if iteration - best_iteration >= int(
                config["train"]["early_stopping_patience"]
            ):
                stop_iteration = iteration
                stop_reason = "student_all_dice_patience"
                break

    final_iteration = stop_iteration or total_iterations
    if not summary_rows or int(summary_rows[-1]["iteration"]) != final_iteration:
        experiment.save_checkpoint(
            checkpoint_dir / f"iteration_{final_iteration:06d}.pt", final_iteration
        )
        run_evaluation(final_iteration)
    _write_csv(output_root / "training_curve.csv", training_rows)
    experiment.save_checkpoint(
        checkpoint_dir / "last.pt",
        final_iteration,
        {
            "stop_reason": stop_reason,
            "best_iteration": best_iteration,
            "best_student_all_dice": best_dice,
        },
    )
    report = {
        "variant": experiment.variant,
        "final_iteration": final_iteration,
        "stop_reason": stop_reason,
        "best_iteration": best_iteration,
        "best_student_all_dice": best_dice,
        "successful_optimizer_steps": experiment.successful_steps,
        "ema_update_count": experiment.teacher.update_count,
        "last_checkpoint": str(checkpoint_dir / "last.pt"),
        "best_checkpoint": str(checkpoint_dir / "best.pt"),
    }
    save_json(report, output_root / "training_summary.json")
    return report
