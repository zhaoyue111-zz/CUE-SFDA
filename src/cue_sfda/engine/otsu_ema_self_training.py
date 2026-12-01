from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import torch
from nnunetv2.imageio.nibabel_reader_writer import NibabelIOWithReorient
from nnunetv2.preprocessing.cropping.cropping import crop_to_nonzero

from cue_sfda.data import CaseRecord
from cue_sfda.engine.ema_self_training import (
    EMASelfTrainingExperiment,
    _evaluation_rows,
    _read_evaluation,
    _write_csv,
)
from cue_sfda.engine.high_only_fixed import load_pairwise_hard_partition
from cue_sfda.evaluation import evaluate
from cue_sfda.high_selection.amp import scaler_will_skip_step
from cue_sfda.utils import save_json


def _case_id(name: str) -> str:
    return name[:-7] if name.lower().endswith(".nii.gz") else Path(name).stem


def _safe_ratio(numerator: int, denominator: int) -> float:
    return float(numerator / denominator) if denominator > 0 else float("nan")


def otsu_threshold(values: np.ndarray, bins: int = 256) -> tuple[float | None, str]:
    """Return an Otsu threshold without inventing a split for degenerate data."""
    data = np.asarray(values, dtype=np.float64).reshape(-1)
    data = data[np.isfinite(data)]
    if data.size == 0:
        return None, "empty"
    lower = float(data.min())
    upper = float(data.max())
    if lower == upper:
        return lower, "constant"
    histogram, edges = np.histogram(data, bins=int(bins), range=(lower, upper))
    centers = (edges[:-1] + edges[1:]) * 0.5
    counts = histogram.astype(np.float64)
    cumulative_count = np.cumsum(counts)
    cumulative_mean = np.cumsum(counts * centers)
    total_count = cumulative_count[-1]
    total_mean = cumulative_mean[-1]
    background_count = cumulative_count[:-1]
    foreground_count = total_count - background_count
    valid = (background_count > 0) & (foreground_count > 0)
    if not bool(valid.any()):
        return float(np.median(data)), "unsplittable"
    background_mean = np.zeros_like(background_count)
    foreground_mean = np.zeros_like(background_count)
    background_mean[valid] = cumulative_mean[:-1][valid] / background_count[valid]
    foreground_mean[valid] = (
        total_mean - cumulative_mean[:-1][valid]
    ) / foreground_count[valid]
    variance = np.full_like(background_count, -np.inf)
    variance[valid] = (
        background_count[valid]
        * foreground_count[valid]
        * (background_mean[valid] - foreground_mean[valid]) ** 2
    )
    index = int(np.argmax(variance))
    return float(centers[index]), "otsu"


def _load_source_probability(
    probability_dir: Path, case: CaseRecord
) -> tuple[np.ndarray, dict]:
    path = probability_dir / f"{_case_id(case.name)}.npz"
    if not path.is_file():
        raise FileNotFoundError(f"Frozen source probability missing: {path}")
    with np.load(path, allow_pickle=False) as payload:
        probability = payload["original"].astype(np.float32, copy=False)
        metadata = json.loads(str(payload["metadata"].item()))
    if probability.ndim == 4 and probability.shape[0] == 1:
        probability = probability[0]
    if probability.ndim != 3:
        raise ValueError(f"Invalid source probability shape in {path}: {probability.shape}")
    if not np.isfinite(probability).all():
        raise ValueError(f"Non-finite source probability: {path}")
    return np.clip(probability, 0.0, 1.0), metadata


def build_fixed_otsu_masks(
    config: dict,
    cases: list[CaseRecord],
    output_dir: str | Path,
) -> list[dict]:
    settings = config["otsu_self_training"]
    variant = str(settings["variant"])
    if variant not in {"P3a", "P3b"}:
        raise ValueError("otsu_self_training.variant must be P3a or P3b")
    probability_dir = Path(settings["source_probability_dir"]).expanduser().resolve()
    pe_dir = Path(settings.get("pixel_pe_cache_dir", "")).expanduser().resolve()
    if not probability_dir.is_dir():
        raise FileNotFoundError(f"Source probability directory missing: {probability_dir}")
    if variant == "P3a" and not pe_dir.is_dir():
        raise FileNotFoundError(f"Pixel PE cache directory missing: {pe_dir}")
    mask_dir = Path(output_dir).expanduser().resolve()
    mask_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    source_threshold = float(config["method"]["probability_threshold"])
    if not np.isclose(source_threshold, 0.5):
        raise ValueError("P3a/P3b require source foreground threshold=0.5")

    for case in sorted(cases, key=lambda item: item.name):
        case_id = _case_id(case.name)
        probability, metadata = _load_source_probability(probability_dir, case)
        roi_bounds = metadata.get("roi_slicer")
        padded_shape = tuple(int(value) for value in metadata.get("padded_shape", ()))
        if len(roi_bounds or []) != 3 or len(padded_shape) != 3:
            raise ValueError(f"Source geometry missing for {case.name}")
        roi_slicer = tuple(
            slice(int(bounds[0]), int(bounds[1])) for bounds in roi_bounds
        )
        if tuple(probability.shape) != tuple(int(v) for v in metadata["roi_shape"]):
            raise ValueError(f"Source ROI shape mismatch for {case.name}")
        predicted_foreground = probability >= source_threshold
        predicted_background = ~predicted_foreground

        if variant == "P3a":
            pe_path = pe_dir / f"{case_id}.npz"
            if not pe_path.is_file():
                raise FileNotFoundError(f"Pixel PE cache missing: {pe_path}")
            with np.load(pe_path, allow_pickle=False) as payload:
                reliability = payload["weight"].astype(np.float32, copy=False)
                pe_metadata = json.loads(str(payload["metadata"].item()))
            if tuple(reliability.shape) != (1, *padded_shape):
                raise ValueError(f"PE/source padded geometry mismatch for {case.name}")
            if pe_metadata.get("roi_slicer") != roi_bounds:
                raise ValueError(f"PE/source ROI geometry mismatch for {case.name}")
            pe = 1.0 - np.clip(reliability[(0, *roi_slicer)], 0.0, 1.0)
            foreground_values = pe[predicted_foreground]
            background_values = pe[predicted_background]
        else:
            foreground_values = probability[predicted_foreground]
            background_values = probability[predicted_background]

        foreground_threshold, foreground_status = otsu_threshold(foreground_values)
        background_threshold, background_status = otsu_threshold(background_values)
        selected_foreground = np.zeros_like(predicted_foreground, dtype=bool)
        selected_background = np.zeros_like(predicted_background, dtype=bool)
        if foreground_threshold is not None:
            if variant == "P3a":
                selected_foreground[predicted_foreground] = (
                    foreground_values <= foreground_threshold
                )
            else:
                selected_foreground[predicted_foreground] = (
                    foreground_values >= foreground_threshold
                )
        if background_threshold is not None:
            selected_background[predicted_background] = (
                background_values <= background_threshold
            )
        selected = selected_foreground | selected_background
        padded_mask = np.zeros((1, *padded_shape), dtype=np.bool_)
        padded_mask[(slice(None), *roi_slicer)] = selected[None]

        row = {
            "case_id": case.name,
            "variant": variant,
            "foreground_threshold": (
                float("nan") if foreground_threshold is None else foreground_threshold
            ),
            "background_threshold": (
                float("nan") if background_threshold is None else background_threshold
            ),
            "foreground_threshold_status": foreground_status,
            "background_threshold_status": background_status,
            "foreground_voxels": int(predicted_foreground.sum()),
            "background_voxels": int(predicted_background.sum()),
            "selected_foreground_voxels": int(selected_foreground.sum()),
            "selected_background_voxels": int(selected_background.sum()),
            "foreground_retention_ratio": _safe_ratio(
                int(selected_foreground.sum()), int(predicted_foreground.sum())
            ),
            "background_retention_ratio": _safe_ratio(
                int(selected_background.sum()), int(predicted_background.sum())
            ),
            "selected_voxels": int(selected.sum()),
            "roi_voxels": int(selected.size),
        }
        target = mask_dir / f"{case_id}.npz"
        temporary = target.with_suffix(".npz.tmp")
        with temporary.open("wb") as handle:
            np.savez_compressed(
                handle,
                mask=padded_mask,
                metadata=np.asarray(json.dumps({**metadata, **row}, sort_keys=True)),
            )
        temporary.replace(target)
        rows.append(row)
    _write_csv(mask_dir.parent / "otsu_thresholds_and_retention.csv", rows)
    return rows


class FixedOtsuReliability:
    def __init__(self, mask_dir: str | Path, cases: list[CaseRecord]) -> None:
        self.mask_dir = Path(mask_dir).expanduser().resolve()
        missing = [
            case.name
            for case in cases
            if not (self.mask_dir / f"{_case_id(case.name)}.npz").is_file()
        ]
        if missing:
            raise FileNotFoundError(f"Fixed Otsu masks missing: {missing[:5]}")
        self.memory_case: str | None = None
        self.memory: np.ndarray | None = None

    def patch(
        self,
        case: CaseRecord,
        slicer: tuple[slice, slice, slice],
        device: torch.device,
    ) -> torch.Tensor:
        if self.memory_case != case.name:
            path = self.mask_dir / f"{_case_id(case.name)}.npz"
            with np.load(path, allow_pickle=False) as payload:
                mask = payload["mask"].astype(np.float32, copy=False)
            if mask.ndim != 4 or mask.shape[0] != 1:
                raise ValueError(f"Invalid fixed Otsu mask: {path}")
            self.memory = mask
            self.memory_case = case.name
        if self.memory is None:
            raise RuntimeError("Fixed Otsu mask was not initialized")
        patch = np.ascontiguousarray(self.memory[(slice(None), *slicer)])
        return torch.from_numpy(patch).unsqueeze(0).to(device, non_blocking=True)


class OtsuEMASelfTrainingExperiment(EMASelfTrainingExperiment):
    """P1 training mechanics with a fixed binary Otsu supervision mask."""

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
        reliability_sum = 0.0
        raw_foreground_voxels = 0
        selected_foreground_voxels = 0
        effective_patches = 0
        threshold = float(self.config["method"]["probability_threshold"])
        minimum = int(self.config["method"]["min_pseudo_foreground_voxels"])
        bce_weight = float(self.config["train"]["high_bce_weight"])
        dice_weight = float(self.config["train"]["high_dice_weight"])

        from cue_sfda.method.losses import (
            balanced_masked_binary_cross_entropy,
            masked_soft_dice_loss,
        )

        for patch_index, slicer in enumerate(case_slicers):
            partner_slicer = partner_slicers[patch_index % len(partner_slicers)]
            image = self._patch(case_volume, slicer)
            partner_image = self._patch(partner_volume, partner_slicer)
            with self.teacher.activate():
                with torch.no_grad(), self._autocast():
                    teacher_logits = self.model(image, self.embedding)
                target = torch.sigmoid(teacher_logits.float()).detach()
            raw_foreground = int((target >= threshold).sum().item())
            raw_foreground_voxels += raw_foreground
            if raw_foreground < minimum:
                continue
            if self.pe is None:
                raise RuntimeError("P3 requires a fixed Otsu mask")
            weight = self.pe.patch(case, slicer, self.device)
            if weight.shape != target.shape:
                raise ValueError(
                    f"Otsu mask/target shape mismatch for {case.name}: "
                    f"{tuple(weight.shape)} vs {tuple(target.shape)}"
                )
            selected_foreground = int(
                ((target >= threshold) & (weight > 0)).sum().item()
            )
            selected_foreground_voxels += selected_foreground
            if selected_foreground < minimum:
                # Skip the whole patch. Background-only supervision is forbidden.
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
            "selected_foreground_voxels": selected_foreground_voxels,
            "optimizer_step_executed": int(step_executed),
            "successful_optimizer_steps": self.successful_steps,
            "ema_updated": int(ema_updated),
            "ema_update_count": self.teacher.update_count,
        }


def audit_masks_with_gt(
    config: dict,
    cases: list[CaseRecord],
    gt_path: str | Path,
    mask_dir: str | Path,
    output_path: str | Path,
) -> list[dict]:
    """Offline audit only; output is never consumed by training or selection."""
    probability_dir = Path(
        config["otsu_self_training"]["source_probability_dir"]
    ).expanduser().resolve()
    gt_root = Path(gt_path).expanduser().resolve()
    mask_root = Path(mask_dir).expanduser().resolve()
    reader = NibabelIOWithReorient()
    rows: list[dict] = []
    for case in sorted(cases, key=lambda item: item.name):
        probability, _ = _load_source_probability(probability_dir, case)
        with np.load(mask_root / f"{_case_id(case.name)}.npz", allow_pickle=False) as payload:
            mask = payload["mask"]
            metadata = json.loads(str(payload["metadata"].item()))
        roi_slicer = tuple(
            slice(int(bounds[0]), int(bounds[1]))
            for bounds in metadata["roi_slicer"]
        )
        selected = mask[(0, *roi_slicer)].astype(bool, copy=False)
        image, _ = reader.read_images([str(case.image_path)])
        label, _ = reader.read_seg(str(gt_root / case.name))
        _, cropped_label, _ = crop_to_nonzero(
            image.astype(np.float32, copy=False), label
        )
        ground_truth = np.squeeze(cropped_label) == int(config["evaluation"]["label_value"])
        if ground_truth.shape != probability.shape or selected.shape != probability.shape:
            raise ValueError(f"GT/source/mask ROI mismatch for {case.name}")
        predicted_foreground = probability >= 0.5
        predicted_background = ~predicted_foreground
        tp = predicted_foreground & ground_truth
        tn = predicted_background & ~ground_truth
        fp = predicted_foreground & ~ground_truth
        fn = predicted_background & ground_truth
        correct = tp | tn
        rows.append(
            {
                "case_id": case.name,
                "variant": config["otsu_self_training"]["variant"],
                "tp_retention_rate": _safe_ratio(int((selected & tp).sum()), int(tp.sum())),
                "tn_retention_rate": _safe_ratio(int((selected & tn).sum()), int(tn.sum())),
                "fp_filtering_rate": _safe_ratio(int(((~selected) & fp).sum()), int(fp.sum())),
                "fn_filtering_rate": _safe_ratio(int(((~selected) & fn).sum()), int(fn.sum())),
                "supervision_accuracy_before": _safe_ratio(int(correct.sum()), int(correct.size)),
                "supervision_accuracy_after": _safe_ratio(
                    int((selected & correct).sum()), int(selected.sum())
                ),
                "selected_voxels": int(selected.sum()),
                "correct_selected_voxels": int((selected & correct).sum()),
                "gt_role": "offline_audit_only",
            }
        )
    _write_csv(Path(output_path), rows)
    return rows


def run_otsu_ema_self_training(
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
    variant = str(config["otsu_self_training"]["variant"])
    if variant not in {"P3a", "P3b"}:
        raise ValueError("P3 variant must be P3a or P3b")
    if int(config["method"]["iterations"]) != 1000:
        raise ValueError("P3a/P3b require exactly 1000 iterations")
    if int(config["train"].get("early_stopping_patience", 0)) != 0:
        raise ValueError("P3a/P3b forbid early stopping")
    if len(train_cases) != 101 or len(test_cases) != 44:
        raise ValueError("P3a/P3b require the fixed Train=101/Test=44 split")
    if str(config.get("dynamic_hard", {}).get("mode", "none")) != "none":
        raise ValueError("P3a/P3b forbid Dynamic-hard")
    if str(config.get("high_selection", {}).get("mode", "none")) != "none":
        raise ValueError("P3a/P3b forbid CSS/high-selection")
    if config.get("image_uncertainty"):
        raise ValueError("P3a/P3b forbid image-level weighting/routing")

    mask_dir = output_root / "fixed_otsu_masks"
    build_fixed_otsu_masks(config, train_cases, mask_dir)
    audit_masks_with_gt(
        config,
        train_cases,
        gt_path,
        mask_dir,
        output_root / "otsu_offline_gt_audit.csv",
    )
    route, route_rows = load_pairwise_hard_partition(
        config["otsu_self_training"]["p0_partition_scores_csv"],
        train_cases,
        prompt_weight=0.6,
    )
    all_cases = [*train_cases, *test_cases]
    groups = {
        **{case.name: route[case.name] for case in train_cases},
        **{case.name: "test" for case in test_cases},
    }
    _write_csv(output_root / "evaluation_partition_train101.csv", route_rows)
    with (output_root / "resolved_config.json").open("w", encoding="utf-8") as handle:
        json.dump(config, handle, ensure_ascii=False, indent=2, default=str)
    save_json(
        {
            "variant": variant,
            "mask_refresh": False,
            "threshold_gt_usage": False,
            "training_gt_usage": False,
            "early_stopping": False,
            "checkpoint_selection": "fixed schedule only",
            "training_sampling": "uniform all 101 cases",
            "evaluation_groups_only": {"high": 59, "low": 42, "test": 44, "all": 145},
        },
        output_root / "experiment_contract.json",
    )

    experiment = OtsuEMASelfTrainingExperiment(config, runtime, train_cases, logger)
    experiment.variant = variant
    experiment.pe = FixedOtsuReliability(mask_dir, train_cases)
    checkpoint_dir = output_root / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    training_rows: list[dict] = []
    summary_rows: list[dict] = []
    per_case_rows: list[dict] = []

    def run_evaluation(iteration: int) -> None:
        for role in ("student", "teacher"):
            evaluation_dir = (
                output_root / "evaluations" / f"iteration_{iteration:06d}" / role
            )
            if role == "teacher":
                with experiment.teacher.activate():
                    evaluate(
                        config, runtime, all_cases, gt_path, evaluation_dir, logger,
                        save_predictions=False,
                    )
            else:
                evaluate(
                    config, runtime, all_cases, gt_path, evaluation_dir, logger,
                    save_predictions=False,
                )
            values = _read_evaluation(evaluation_dir / "metrics_per_case.csv")
            rows, cases = _evaluation_rows(iteration, role, values, groups)
            summary_rows.extend(rows)
            per_case_rows.extend(cases)
            for row in rows:
                logger.info(
                    "iteration=%d model=%s group=%s Dice=%.6f mIoU=%.6f "
                    "Precision=%.6f Recall=%.6f volume_mm3=%.3f empty=%d",
                    iteration, role, row["group"], row["mean_dice"],
                    row["mean_iou"], row["mean_precision"], row["mean_recall"],
                    row["mean_predicted_volume_mm3"], row["empty_prediction_cases"],
                )
        _write_csv(output_root / "metrics_summary.csv", summary_rows)
        _write_csv(output_root / "metrics_per_case.csv", per_case_rows)

    experiment.save_checkpoint(checkpoint_dir / "iteration_000000.pt", 0)
    run_evaluation(0)
    experiment.model.train()
    total_iterations = int(config["method"]["iterations"])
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
                "iteration=%d/%d variant=%s loss=%.6f effective=%d/%d "
                "successful_steps=%d ema_updates=%d",
                iteration, total_iterations, variant, metrics["loss"],
                metrics["effective_patches"], metrics["patches"],
                metrics["successful_optimizer_steps"], metrics["ema_update_count"],
            )
        if iteration % 60 == 0 or iteration == total_iterations:
            _write_csv(output_root / "training_curve.csv", training_rows)
            experiment.save_checkpoint(
                checkpoint_dir / f"iteration_{iteration:06d}.pt", iteration
            )
            run_evaluation(iteration)

    _write_csv(output_root / "training_curve.csv", training_rows)
    last_checkpoint = experiment.save_checkpoint(
        checkpoint_dir / "last.pt", total_iterations,
        {"checkpoint_selection": "none", "gt_used_for_training_decisions": False},
    )
    report = {
        "variant": variant,
        "final_iteration": total_iterations,
        "successful_optimizer_steps": experiment.successful_steps,
        "ema_update_count": experiment.teacher.update_count,
        "last_checkpoint": str(last_checkpoint),
        "best_checkpoint": None,
    }
    save_json(report, output_root / "training_summary.json")
    return report
