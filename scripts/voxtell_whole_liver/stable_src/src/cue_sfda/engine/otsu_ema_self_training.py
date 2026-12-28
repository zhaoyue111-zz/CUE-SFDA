from __future__ import annotations

import csv
import json
import random
import time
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
from cue_sfda.modeling.lora import (
    load_lora_state_dict,
    load_trainable_parameter_state_dict,
)


def p3a_high_bce(logits, target, weight, threshold=0.5, balanced=True):
    """P3a high-region BCE with an explicit, testable balancing ablation."""
    from cue_sfda.method.losses import balanced_masked_binary_cross_entropy_from_logits

    if balanced:
        return balanced_masked_binary_cross_entropy_from_logits(
            logits, target, weight, threshold=threshold
        )
    elementwise = torch.nn.functional.binary_cross_entropy_with_logits(
        logits.float(), target.float(), reduction="none"
    )
    weight = weight.float()
    return (elementwise * weight).sum() / weight.sum().clamp_min(1.0)


def _case_id(name: str) -> str:
    return name[:-7] if name.lower().endswith(".nii.gz") else Path(name).stem


def _safe_ratio(numerator: int, denominator: int) -> float:
    return float(numerator / denominator) if denominator > 0 else float("nan")


def _restore_checkpoint(experiment, path: Path) -> int:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    load_lora_state_dict(experiment.model, payload["student_lora_state"])
    if payload.get("student_trainable_state"):
        load_trainable_parameter_state_dict(
            experiment.model, payload["student_trainable_state"]
        )
    teacher = payload["teacher_lora_parameters"]
    with torch.no_grad():
        for target, source in zip(experiment.teacher.teacher_parameters, teacher, strict=True):
            target.copy_(source.to(device=target.device, dtype=target.dtype))
    experiment.optimizer.load_state_dict(payload["optimizer_state"])
    scheduler_state = payload.get("scheduler_state")
    if hasattr(experiment, "scheduler"):
        if scheduler_state is None:
            raise ValueError("Checkpoint is missing the configured learning-rate scheduler state")
        experiment.scheduler.load_state_dict(scheduler_state)
    elif scheduler_state is not None:
        raise ValueError("Checkpoint contains a scheduler but experiment has none")
    experiment.scaler.load_state_dict(payload.get("scaler_state", {}))
    experiment.successful_steps = int(payload.get("successful_optimizer_steps", 0))
    experiment.teacher.update_count = int(payload.get("ema_update_count", 0))
    rng = payload.get("rng_state", {})
    if "sampler" in rng:
        experiment.generator.set_state(rng["sampler"])
    if "view" in rng:
        experiment.views.generator.set_state(rng["view"])
    if "view_python" in rng:
        experiment.views.python_generator.setstate(rng["view_python"])
    if "prompt" in rng and rng["prompt"] is not None and hasattr(experiment, "prompt_generator"):
        experiment.prompt_generator.set_state(rng["prompt"])
    if "reference" in rng and rng["reference"] is not None and hasattr(experiment, "reference_generator"):
        experiment.reference_generator.set_state(rng["reference"])
    if "style" in rng and rng["style"] is not None and hasattr(experiment, "style_generator"):
        experiment.style_generator.set_state(rng["style"])
    if "region" in rng and rng["region"] is not None and hasattr(experiment, "region_generator"):
        experiment.region_generator.set_state(rng["region"])
    if "python" in rng:
        random.setstate(rng["python"])
    if "numpy" in rng:
        np.random.set_state(rng["numpy"])
    if "torch" in rng:
        torch.set_rng_state(rng["torch"])
    if "cuda" in rng and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(rng["cuda"])
    return int(payload["iteration"])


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


def _source_dice_bucket(config: dict, cases: list[CaseRecord]) -> dict[str, str]:
    """Load the historical zero-shot per-case strata; never read multiview test caches."""
    settings = config.get("foreground_recovery", {})
    train_path = Path(settings["zero_shot_train_metrics_csv"]).expanduser().resolve()
    dice_by_case: dict[str, float] = {}
    expected = {case.name for case in cases}

    def load(path: Path, *, test_only: bool = False) -> None:
        if not path.is_file():
            raise FileNotFoundError(f"Historical zero-shot metrics missing: {path}")
        with path.open("r", newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        if test_only and rows and "experiment" in rows[0]:
            rows = [row for row in rows if row.get("experiment") == "Zero-shot"]
        for row in rows:
            case_id = str(row.get("case", row.get("case_id", "")))
            if not case_id:
                continue
            try:
                dice = float(row.get("dice", row.get("initial_zero_shot_dice", "nan")))
            except (TypeError, ValueError):
                continue
            if case_id in dice_by_case and not np.isclose(dice_by_case[case_id], dice):
                raise ValueError(f"Conflicting historical zero-shot Dice for {case_id}")
            dice_by_case[case_id] = dice

    load(train_path)
    # Deferred Train101 runs need no Test44 metrics to form training strata.
    # Read the held-out baseline file only when the requested cases include IDs
    # absent from Train101 (for example, a post-lock Train101+Test44 evaluation).
    if expected - set(dice_by_case):
        test_csv = settings.get("zero_shot_test_metrics_csv")
        if not test_csv:
            raise KeyError("foreground_recovery.zero_shot_test_metrics_csv is required for cases outside the train metrics")
        load(Path(test_csv).expanduser().resolve(), test_only=True)
    missing = sorted(expected - set(dice_by_case))
    if missing:
        raise ValueError(f"Historical zero-shot Dice missing {len(missing)} cases: {missing[:5]}")
    result = {}
    for case_id in expected:
        dice = dice_by_case[case_id]
        bucket = "dice_0_0.1" if dice < 0.1 else ("dice_0.1_0.5" if dice < 0.5 else "dice_0.5_plus")
        result[case_id] = bucket
    return result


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


class FixedRecoverySupervision(FixedOtsuReliability):
    """Padded reliability and frozen candidate caches for M0–M5."""

    def _load(self, case: CaseRecord) -> None:
        if self.memory_case == case.name:
            return
        path = self.mask_dir / f"{_case_id(case.name)}.npz"
        with np.load(path, allow_pickle=False) as payload:
            self.memory = payload["weight"].astype(np.float32, copy=False)
            self.selected = payload["selected"].astype(bool, copy=False)
            self.candidate = payload["candidate"].astype(bool, copy=False)
            self.reliable = payload["reliable"].astype(bool, copy=False)
            self.lower = payload["lower"].astype(np.float32, copy=False)
            self.prompt_binary = payload["prompt_binary"].astype(bool, copy=False)
            self.original_binary = payload["original_binary"].astype(bool, copy=False)
            self.selected_by_prompt = payload["selected_by_prompt"].astype(bool, copy=False)
            self.image_only = payload["image_only"].astype(bool, copy=False)
            self.prompt_only = payload["prompt_only"].astype(bool, copy=False)
            self.both = payload["both"].astype(bool, copy=False)
        self.memory_case = case.name

    def patch(self, case, slicer, device):
        self._load(case)
        patch = np.ascontiguousarray(self.memory[(slice(None), *slicer)])
        return torch.from_numpy(patch).unsqueeze(0).to(device, non_blocking=True)

    def _boolean_patch(self, field, case, slicer, device):
        self._load(case)
        patch = np.ascontiguousarray(field[(slice(None), *slicer)])
        return torch.from_numpy(patch).unsqueeze(0).to(device, non_blocking=True)

    def selected_patch(self, case, slicer, device):
        return self._boolean_patch(self.selected, case, slicer, device)

    def candidate_patch(self, case, slicer, device):
        return self._boolean_patch(self.candidate, case, slicer, device)

    def reliable_patch(self, case, slicer, device):
        return self._boolean_patch(self.reliable, case, slicer, device)

    def lower_patch(self, case, slicer, device):
        self._load(case)
        patch = np.ascontiguousarray(self.lower[(slice(None), *slicer)])
        return torch.from_numpy(patch).unsqueeze(0).to(device, non_blocking=True)

    def prompt_patch(self, case, slicer, device, prompt_index):
        self._load(case)
        patch = np.ascontiguousarray(
            self.prompt_binary[(int(prompt_index), *slicer)]
        )
        return torch.from_numpy(patch).unsqueeze(0).unsqueeze(0).to(device, non_blocking=True)

    def original_patch(self, case, slicer, device):
        self._load(case)
        patch = np.ascontiguousarray(self.original_binary[(slice(None), *slicer)])
        return torch.from_numpy(patch).unsqueeze(0).to(device, non_blocking=True)

    def selected_for_prompt_patch(self, case, slicer, device, prompt_index):
        self._load(case)
        patch = np.ascontiguousarray(
            self.selected_by_prompt[(int(prompt_index), *slicer)]
        )
        return torch.from_numpy(patch).unsqueeze(0).unsqueeze(0).to(device, non_blocking=True)

    def source_patch(self, source, case, slicer, device):
        self._load(case)
        field = {"image_only": self.image_only, "prompt_only": self.prompt_only, "both": self.both}[source]
        patch = np.ascontiguousarray(field[(slice(None), *slicer)])
        return torch.from_numpy(patch).unsqueeze(0).to(device, non_blocking=True)


class OtsuEMASelfTrainingExperiment(EMASelfTrainingExperiment):
    """P1 training mechanics with a fixed binary Otsu supervision mask."""

    def train_iteration(self, case: CaseRecord, partner: CaseRecord) -> dict:
        prompt_index = None
        if self.variant == "M4":
            if not getattr(self, "prompt_embeddings", None):
                raise RuntimeError("M4 requires all four fixed prompt embeddings")
            prompt_index = int(torch.randint(4, (1,), generator=self.prompt_generator).item())
            self.active_student_embedding = self.prompt_embeddings[prompt_index]
        else:
            self.active_student_embedding = self.embedding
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
        new_supervision_voxels = 0
        selected_image_only_voxels = 0
        selected_prompt_only_voxels = 0
        selected_both_voxels = 0
        student_probability_min = float("inf")
        student_probability_max = float("-inf")
        student_logit_min = float("inf")
        student_logit_max = float("-inf")
        protected_volume_sum = 0.0
        protected_volume_ratio_sum = 0.0
        protected_volume_patches = 0
        protected_background_voxels = 0
        protected_spatial_voxels = 0
        protected_spatial_loss_sum = 0.0
        removed_background_voxels = 0
        positive_candidate_voxels = 0
        background_only_dice_patches = 0
        prompt_recovered_voxels = [0, 0, 0, 0]
        threshold = float(self.config["method"]["probability_threshold"])
        minimum = int(self.config["method"]["min_pseudo_foreground_voxels"])
        bce_weight = float(self.config["train"]["high_bce_weight"])
        dice_weight = float(self.config["train"]["high_dice_weight"])

        from cue_sfda.method.losses import (
            balanced_masked_one_sided_candidate_bce,
            cross_prompt_recovery_supervision,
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
            if raw_foreground < minimum and self.variant in {"P3a", "P3b", "M0"}:
                continue
            if self.pe is None:
                raise RuntimeError("P3 requires a fixed Otsu mask")
            weight = self.pe.patch(case, slicer, self.device)
            if weight.shape != target.shape:
                raise ValueError(
                    f"Otsu mask/target shape mismatch for {case.name}: "
                    f"{tuple(weight.shape)} vs {tuple(target.shape)}"
                )
            if hasattr(self.pe, "selected_patch"):
                recovered = self.pe.selected_patch(case, slicer, self.device)
                candidate = self.pe.candidate_patch(case, slicer, self.device)
                if self.variant == "M4":
                    recovered = self.pe.selected_for_prompt_patch(
                        case, slicer, self.device, prompt_index
                    )
            else:
                recovered = torch.zeros_like(target, dtype=torch.bool)
                candidate = torch.zeros_like(target, dtype=torch.bool)
            if recovered.shape != target.shape or candidate.shape != target.shape:
                raise ValueError(f"Candidate mask/target shape mismatch for {case.name}")
            if self.variant in {"M1a", "M1b", "M2", "M3"}:
                target = torch.where(recovered, torch.ones_like(target), target)
            if self.variant == "M4":
                p3a_reliable = self.pe.reliable_patch(case, slicer, self.device).float()
                prompt_prediction = self.pe.prompt_patch(
                    case, slicer, self.device, prompt_index
                )
                source_label = self.pe.original_patch(case, slicer, self.device)
                weight, target = cross_prompt_recovery_supervision(
                    p3a_reliable, prompt_prediction, source_label, recovered, target
                )
            selected_foreground = int(
                ((target >= threshold) & (weight > 0)).sum().item()
            )
            lower_bound = None
            positive_here = 0
            removed_background_here = 0
            if self.variant == "M5":
                lower_bound = self.pe.lower_patch(case, slicer, self.device).float()
                positive_here = int(((lower_bound > 0) & candidate).sum().item())
                selected_foreground += positive_here
                p3a_reliable = self.pe.reliable_patch(case, slicer, self.device)
                source_label = self.pe.original_patch(case, slicer, self.device)
                removed_background_here = int(
                    (p3a_reliable & ~source_label & candidate).sum().item()
                )
            selected_foreground_voxels += selected_foreground
            if selected_foreground < minimum:
                # Skip the whole patch. Background-only supervision is forbidden.
                continue

            new_supervision_voxels += (
                positive_here if self.variant == "M5" else int(recovered.sum().item())
            )
            if self.variant == "M5" and not bool(
                ((target >= threshold) & (weight > 0)).any()
            ):
                background_only_dice_patches += 1
            positive_candidate_voxels += positive_here
            removed_background_voxels += removed_background_here
            if prompt_index is not None:
                prompt_recovered_voxels[prompt_index] += int(recovered.sum().item())
            if hasattr(self.pe, "source_patch"):
                selected_image_only_voxels += int(
                    (recovered & self.pe.source_patch("image_only", case, slicer, self.device)).sum().item()
                )
                selected_prompt_only_voxels += int(
                    (recovered & self.pe.source_patch("prompt_only", case, slicer, self.device)).sum().item()
                )
                selected_both_voxels += int(
                    (recovered & self.pe.source_patch("both", case, slicer, self.device)).sum().item()
                )

            student_view = self.views.make_views(
                image, partner_image, count=2
            )[1]
            self.model.train()
            with self._autocast():
                student_logits = self.model(
                    student_view.image, self.active_student_embedding
                )
            student_logit_min = min(student_logit_min, float(student_logits.detach().min()))
            student_logit_max = max(student_logit_max, float(student_logits.detach().max()))
            aligned_student_logits = student_view.align(student_logits.float())
            student_probability = torch.sigmoid(aligned_student_logits)
            student_probability_min = min(
                student_probability_min, float(student_probability.detach().min())
            )
            student_probability_max = max(
                student_probability_max, float(student_probability.detach().max())
            )
            if self.variant == "M5":
                bce = balanced_masked_one_sided_candidate_bce(
                    student_probability, target, weight, candidate,
                    lower_bound, threshold=threshold,
                    logits=aligned_student_logits,
                )
            else:
                protected = self.config.get("liver_n1_protected", {})
                if bool(protected.get("enabled", False)):
                    from cue_sfda.engine.liver_n1_protected import (
                        outside_source_loss, patch_foreground_volume_loss,
                        protected_high_bce, reliable_background_loss,
                    )
                    bg_cfg = protected.get("reliable_background", {})
                    background_focus = None
                    if float(bg_cfg.get("weight", 0.0)) > 0:
                        background_focus = (
                            self.protected_source.reliable_background_patch(case, slicer, self.device)
                            & (weight > 0)
                            & (target < threshold)
                        )
                        protected_background_voxels += int(background_focus.sum().item())
                    bce = protected_high_bce(
                        aligned_student_logits, target, weight,
                        foreground_weight=float(self.config["train"].get("high_foreground_weight", 1.0)),
                        threshold=threshold,
                        balanced=bool(self.config["train"].get("balance_high_bce", True)),
                        background_focus=background_focus,
                        background_boost=float(bg_cfg.get("weight", 0.0)),
                    )
                else:
                    bce = p3a_high_bce(
                        aligned_student_logits, target, weight, threshold,
                        balanced=bool(self.config["train"].get("balance_high_bce", True)),
                    )
            dice = masked_soft_dice_loss(student_probability, target, weight)
            # In M5, weight excludes C, so background-only Dice never treats
            # unknown candidate voxels as negatives or conflicts with their hinge.
            loss = bce_weight * bce + dice_weight * dice
            protected = self.config.get("liver_n1_protected", {})
            if bool(protected.get("enabled", False)):
                from cue_sfda.engine.liver_n1_protected import (
                    outside_source_loss, patch_foreground_volume_loss,
                    reliable_background_loss,
                )
                source_patch = None
                volume_cfg = protected.get("volume", {})
                if float(volume_cfg.get("weight", 0.0)) > 0:
                    source_patch = self.protected_source.original_patch(case, slicer, self.device)
                    valid_patch = self.protected_source.valid_patch(case, slicer, self.device)
                    volume_loss, ratio, active = patch_foreground_volume_loss(
                        aligned_student_logits, source_patch,
                        margin=float(volume_cfg.get("margin", 0.15)),
                        minimum_source_voxels=int(volume_cfg.get("minimum_source_voxels", 64)),
                        valid_region=valid_patch,
                    )
                    if active:
                        loss = loss + float(volume_cfg["weight"]) * volume_loss
                        protected_volume_sum += float(volume_loss.detach())
                        protected_volume_ratio_sum += ratio
                        protected_volume_patches += 1
                spatial_cfg = protected.get("spatial", {})
                if float(spatial_cfg.get("weight", 0.0)) > 0:
                    if source_patch is None:
                        source_patch = self.protected_source.original_patch(case, slicer, self.device)
                    if int((source_patch >= 0.5).sum().item()) >= int(spatial_cfg.get("minimum_source_voxels", 64)):
                        allowed = self.protected_source.dilation_patch(
                            case, slicer, self.device, float(spatial_cfg["radius_mm"])
                        )
                        valid = self.protected_source.valid_patch(case, slicer, self.device)
                        spatial_loss, spatial_voxels = outside_source_loss(
                            aligned_student_logits, allowed, valid
                        )
                        if spatial_voxels:
                            loss = loss + float(spatial_cfg["weight"]) * spatial_loss
                            protected_spatial_loss_sum += float(spatial_loss.detach())
                            protected_spatial_voxels += spatial_voxels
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
            grad_norm = torch.nn.utils.clip_grad_norm_(
                self.runtime.trainable_parameters,
                float(self.config["train"]["max_grad_norm"]),
            )
            will_skip = scaler_will_skip_step(self.scaler, self.optimizer)
            self.scaler.step(self.optimizer)
            self.scaler.update()
            step_executed = not will_skip
        else:
            self.optimizer.zero_grad(set_to_none=True)
            grad_norm = torch.tensor(0.0)
        self.model.train(was_training)

        ema_updated = False
        if step_executed:
            self.successful_steps += 1
            if self.successful_steps % self.ema_interval == 0:
                self.teacher.update()
                ema_updated = True
        denominator = max(effective_patches, 1)
        prompt_names = getattr(
            self, "prompt_names",
            ["prompt_0", "prompt_1", "prompt_2", "prompt_3"],
        )
        return {
            "case_id": case.name,
            "partner_case_id": partner.name,
            "patches": len(case_slicers),
            "effective_patches": effective_patches,
            "skipped_patches": len(case_slicers) - effective_patches,
            "loss": loss_sum / denominator,
            "balanced_bce": bce_sum / denominator,
            "dice_loss": dice_sum / denominator,
            "protected_volume_loss": protected_volume_sum / max(protected_volume_patches, 1),
            "protected_volume_ratio": protected_volume_ratio_sum / max(protected_volume_patches, 1),
            "protected_volume_patches": protected_volume_patches,
            "protected_reliable_background_voxels": protected_background_voxels,
            "protected_spatial_loss": protected_spatial_loss_sum / max(effective_patches, 1),
            "protected_spatial_voxels": protected_spatial_voxels,
            "mean_reliability": reliability_sum / denominator,
            "student_probability_min": student_probability_min if np.isfinite(student_probability_min) else float("nan"),
            "student_probability_max": student_probability_max if np.isfinite(student_probability_max) else float("nan"),
            "student_logit_min": student_logit_min if np.isfinite(student_logit_min) else float("nan"),
            "student_logit_max": student_logit_max if np.isfinite(student_logit_max) else float("nan"),
            "gradient_norm_before_clipping": float(grad_norm),
            "raw_foreground_voxels": raw_foreground_voxels,
            "selected_foreground_voxels": selected_foreground_voxels,
            "new_supervision_voxels": new_supervision_voxels,
            "removed_background_supervision_voxels": removed_background_voxels,
            "positive_lower_bound_voxels": positive_candidate_voxels,
            "background_only_dice_patches": background_only_dice_patches,
            "candidate_voxels_in_dice": 0 if self.variant == "M5" else -1,
            "selected_image_only_voxels": selected_image_only_voxels,
            "selected_prompt_only_voxels": selected_prompt_only_voxels,
            "selected_both_supported_voxels": selected_both_voxels,
            "student_prompt_index": -1 if prompt_index is None else prompt_index,
            "student_prompt": (
                "" if prompt_index is None else prompt_names[prompt_index]
            ),
            **{
                f"recovered_prompt_{prompt_names[index]}_voxels": count
                for index, count in enumerate(prompt_recovered_voxels)
            },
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
    wall_start = time.perf_counter()
    output_root.mkdir(parents=True, exist_ok=True)
    variant = str(config["otsu_self_training"]["variant"])
    recovery_mode = variant in {"M0", "M1a", "M1b", "M2", "M3", "M4", "M5"}
    if variant not in {"P3a", "P3b", "M0", "M1a", "M1b", "M2", "M3", "M4", "M5"}:
        raise ValueError("Unknown P3/foreground-recovery variant")
    liver_search = bool(config.get("liver_n1_search", {}).get("enabled", False))
    fixed_step_protocol = config.get("liver_fixed_step_protocol", {})
    fixed_step_enabled = bool(fixed_step_protocol.get("enabled", False))
    rolling_reconstruction = bool(config.get("p3a_reproduction", {}).get("rolling_checkpoints", False))
    protected_settings = config.get("liver_n1_protected", {})
    protected_enabled = bool(protected_settings.get("enabled", False))
    defer_test = bool(config.get("liver_dice_protocol", {}).get("defer_test_until_locked", False))
    if not liver_search and not fixed_step_enabled and int(config["method"]["iterations"]) != 1000:
        raise ValueError("P3a/P3b require exactly 1000 iterations")
    if not liver_search and int(config["train"].get("early_stopping_patience", 0)) != 0:
        raise ValueError("P3a/P3b forbid early stopping")
    if fixed_step_enabled:
        fixed_iteration = int(fixed_step_protocol.get("fixed_global_iteration", 0))
        if liver_search or protected_enabled or not defer_test:
            raise ValueError("Fixed-step full-Train101 mode requires search/protection off and Test44 deferred")
        if fixed_iteration <= 0 or fixed_iteration != int(config["method"]["iterations"]):
            raise ValueError("Fixed-step mode must train exactly to fixed_global_iteration")
        if int(config["train"].get("early_stopping_patience", 0)) != 0:
            raise ValueError("Fixed-step mode forbids early stopping")
    if len(train_cases) != 101 or (len(test_cases) != 44 and not defer_test):
        raise ValueError("P3a/P3b require the fixed Train=101/Test=44 split")
    if str(config.get("dynamic_hard", {}).get("mode", "none")) != "none":
        raise ValueError("P3a/P3b forbid Dynamic-hard")
    if str(config.get("high_selection", {}).get("mode", "none")) != "none":
        raise ValueError("P3a/P3b forbid CSS/high-selection")
    if config.get("image_uncertainty"):
        raise ValueError("P3a/P3b forbid image-level weighting/routing")

    mask_dir = output_root / ("fixed_recovery_masks" if recovery_mode else "fixed_otsu_masks")
    if recovery_mode:
        from cue_sfda.method.foreground_recovery import (
            audit_selected_candidates_with_gt,
            build_padded_recovery_cache,
            extract_voxtell_spatial_features,
        )

        recovery_settings = config.get("foreground_recovery", {})
        if variant in {"M2", "M3"}:
            feature_dir = Path(recovery_settings["shared_feature_dir"]).expanduser().resolve()
            build_padded_recovery_cache(
                config["otsu_self_training"]["source_probability_dir"],
                config["otsu_self_training"]["pixel_pe_cache_dir"],
                train_cases,
                mask_dir,
                variant,
                feature_dir=feature_dir,
                defer_spatial=True,
            )
            extract_voxtell_spatial_features(
                runtime, train_cases, config["data"]["patch_size"],
                float(config["train"]["tile_step_size"]), feature_dir, mask_dir,
                str(Path(config["model"]["model_dir"]) / "checkpoint_final.pth"),
            )
            cache_rows = build_padded_recovery_cache(
                config["otsu_self_training"]["source_probability_dir"],
                config["otsu_self_training"]["pixel_pe_cache_dir"],
                train_cases, mask_dir, variant, feature_dir=feature_dir,
            )
            save_json(
                {"shared_feature_dir": str(feature_dir), "source": "frozen_source_lora_disabled"},
                output_root / "feature_cache_reference.json",
            )
        else:
            cache_rows = build_padded_recovery_cache(
                config["otsu_self_training"]["source_probability_dir"],
                config["otsu_self_training"]["pixel_pe_cache_dir"],
                train_cases, mask_dir, variant,
            )
        _write_csv(output_root / "candidate_selection.csv", cache_rows)
        audit_selected_candidates_with_gt(
            config, train_cases, str(gt_path), str(mask_dir),
            str(output_root / "candidate_offline_gt_audit.csv"),
        )
    else:
        build_fixed_otsu_masks(config, train_cases, mask_dir)
        audit_cases = train_cases
        if protected_enabled:
            from cue_sfda.engine.liver_n1_protected import split_train_validation
            audit_cases, _, _ = split_train_validation(
                train_cases,
                protected_settings["partition_csv"],
                seed=int(config["experiment"]["seed"]),
                validation_high=int(protected_settings.get("validation_high", 12)),
                validation_low=int(protected_settings.get("validation_low", 8)),
            )
        if not rolling_reconstruction:
            audit_masks_with_gt(
                config, audit_cases, gt_path, mask_dir,
                output_root / "otsu_offline_gt_audit.csv",
            )
    quality_sampling = config.get("liver_quality_sampling", {})
    if quality_sampling.get("enabled", False):
        import csv
        route_path = Path(quality_sampling["quality_route_csv"]).expanduser().resolve()
        with route_path.open(newline="", encoding="utf-8") as handle:
            route_rows = list(csv.DictReader(handle))
        route = {row["case_id"]: row["assigned_branch"] for row in route_rows}
        if set(route) != {case.name for case in train_cases}:
            raise ValueError("Quality route must match Train101 exactly")
        counts = {branch: sum(value == branch for value in route.values()) for branch in ("high", "low")}
        if counts != {"high": 59, "low": 42}:
            raise ValueError(f"Expected Train101 High59/Low42 quality route, got {counts}")
    else:
        route, route_rows = load_pairwise_hard_partition(
            config["otsu_self_training"]["p0_partition_scores_csv"],
            train_cases,
            prompt_weight=0.6,
        )
    training_cases = train_cases
    validation_names: list[str] = []
    selection_group = "test" if liver_search else None
    if protected_enabled:
        from cue_sfda.engine.liver_n1_protected import ProtectedSourceCache, split_train_validation
        import hashlib

        partition_path = Path(config["liver_n1_protected"]["partition_csv"]).expanduser().resolve()
        training_cases, validation_cases, validation_names = split_train_validation(
            train_cases,
            partition_path,
            seed=int(config["experiment"]["seed"]),
            validation_high=int(protected_settings.get("validation_high", 12)),
            validation_low=int(protected_settings.get("validation_low", 8)),
        )
        protected_settings["partition_sha256"] = hashlib.sha256(partition_path.read_bytes()).hexdigest()
        selection_group = "validation"
        if any(float(protected_settings.get(key, {}).get("weight", 0.0)) > 0 for key in ("volume", "reliable_background", "spatial")):
            experiment_maps = protected_settings["map_dir"]
        else:
            experiment_maps = None
    else:
        experiment_maps = None
    evaluation_cases = list(test_cases) if rolling_reconstruction else (list(train_cases) if defer_test else [*train_cases, *test_cases])
    all_cases = evaluation_cases
    if liver_search:
        groups = {}
        for case in train_cases:
            if case.name in validation_names:
                groups[case.name] = {"validation"}
            else:
                groups[case.name] = {route[case.name], "train"}
        if not defer_test:
            groups.update({case.name: {"test"} for case in test_cases})
    else:
        raw_dice_bins = _source_dice_bucket(config, all_cases)
        groups = {
            **{
                case.name: {route[case.name], "train", raw_dice_bins[case.name]}
                for case in train_cases
            },
        }
        if not defer_test:
            groups.update({case.name: {"test", raw_dice_bins[case.name]} for case in test_cases})
    _write_csv(output_root / "evaluation_partition_train101.csv", route_rows)
    with (output_root / "resolved_config.json").open("w", encoding="utf-8") as handle:
        json.dump(config, handle, ensure_ascii=False, indent=2, default=str)
    experiment_contract = {
            "variant": variant,
            "mask_refresh": False,
            "threshold_gt_usage": False,
            "training_gt_usage": False,
            "early_stopping": bool(liver_search and int(config["train"].get("early_stopping_patience", 0)) > 0),
            "checkpoint_selection": selection_group if liver_search else "fixed schedule only",
            "training_sampling": (f"{quality_sampling.get('mode', 'uniform')} sampler over {len(training_cases)} fitting cases; validation cases held out" if protected_enabled and quality_sampling.get("enabled", False) else (f"uniform {len(training_cases)} Train101 fitting cases; validation cases held out" if protected_enabled else "uniform all 101 cases")),
            "evaluation_groups_only": {"high": 59, "low": 42, "test": 0 if defer_test else 44, "validation": len(validation_names), "all": len(all_cases)},
            "test_evaluation_deferred_until_locked": defer_test,
            "model_selection_set": selection_group,
            "validation_case_ids": validation_names,
            "validation_partition_sha256": protected_settings.get("partition_sha256", ""),
            "protection_enabled": protected_enabled,
        }
    if quality_sampling.get("enabled", False):
        import hashlib
        pixel_cache_contract = Path(config["otsu_self_training"]["pixel_pe_cache_dir"]).expanduser().resolve() / "contract.json"
        if not pixel_cache_contract.is_file():
            raise FileNotFoundError(f"Hierarchical pixel cache contract missing: {pixel_cache_contract}")
        experiment_contract.update({
            "quality_route_sha256": hashlib.sha256(Path(quality_sampling["quality_route_csv"]).expanduser().resolve().read_bytes()).hexdigest(),
            "pixel_cache_contract_path": str(pixel_cache_contract),
            "pixel_cache_contract_sha256": hashlib.sha256(pixel_cache_contract.read_bytes()).hexdigest(),
            "pixel_cache_contract": json.loads(pixel_cache_contract.read_text()),
            "case_sampler": quality_sampling,
        })
    experiment_contract_path = output_root / "experiment_contract.json"
    if protected_enabled and experiment_contract_path.is_file():
        old_contract = json.loads(experiment_contract_path.read_text())
        if old_contract != experiment_contract:
            stable_keys = (
                "variant", "threshold_gt_usage", "training_gt_usage",
                "model_selection_set", "validation_case_ids", "protection_enabled",
                "quality_route_sha256", "pixel_cache_contract_sha256", "case_sampler",
            )
            if any(old_contract.get(key) != experiment_contract.get(key) for key in stable_keys):
                raise ValueError("Protected P3a resume contract changed (including internal validation split)")
            old_partition_hash = old_contract.get("validation_partition_sha256", "")
            if old_partition_hash and old_partition_hash != experiment_contract["validation_partition_sha256"]:
                raise ValueError("Protected P3a validation partition content changed")
    save_json(experiment_contract, experiment_contract_path)

    experiment = OtsuEMASelfTrainingExperiment(config, runtime, training_cases, logger)
    experiment.variant = variant
    experiment.pe = (
        FixedRecoverySupervision(mask_dir, train_cases)
        if recovery_mode else FixedOtsuReliability(mask_dir, train_cases)
    )
    if protected_enabled and experiment_maps is not None:
        experiment.protected_source = ProtectedSourceCache(
            experiment_maps,
            config["otsu_self_training"]["source_probability_dir"],
            train_cases,
        )
    if variant == "M4":
        from cue_sfda.modeling.voxtell import load_prompt_embedding

        prompts = config.get("foreground_recovery", {}).get(
            "prompts", ["liver cancer", "liver tumor", "HCC", "hepatocellular carcinoma"]
        )
        if len(prompts) != 4 or prompts[0] != "liver cancer":
            raise ValueError("M4 prompt order must start with canonical 'liver cancer'")
        experiment.prompt_embeddings = [
            load_prompt_embedding(config, prompt, output_root / "prompt_cache", runtime.device)
            for prompt in prompts
        ]
        experiment.prompt_names = list(prompts)
        experiment.prompt_generator = torch.Generator(device="cpu").manual_seed(
            int(config["experiment"]["seed"]) + 1_000_003
        )
    checkpoint_dir = output_root / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    training_rows: list[dict] = []
    summary_rows: list[dict] = []
    per_case_rows: list[dict] = []
    checkpoints = ([checkpoint_dir / "latest.pt"] if (checkpoint_dir / "latest.pt").is_file() else []) if rolling_reconstruction else sorted(checkpoint_dir.glob("iteration_*.pt"))
    if checkpoints:
        start_iteration = _restore_checkpoint(experiment, checkpoints[-1])
        if (output_root / "training_curve.csv").is_file():
            with (output_root / "training_curve.csv").open(newline="", encoding="utf-8") as f:
                training_rows = list(csv.DictReader(f))
        if (output_root / "metrics_summary.csv").is_file():
            with (output_root / "metrics_summary.csv").open(newline="", encoding="utf-8") as f:
                summary_rows = list(csv.DictReader(f))
        if (output_root / "metrics_per_case.csv").is_file():
            with (output_root / "metrics_per_case.csv").open(newline="", encoding="utf-8") as f:
                per_case_rows = list(csv.DictReader(f))
        training_rows = [
            row for row in training_rows
            if int(row.get("iteration", -1)) <= start_iteration
        ]
        summary_rows = [
            row for row in summary_rows
            if int(row.get("iteration", -1)) <= start_iteration
        ]
        per_case_rows = [
            row for row in per_case_rows
            if int(row.get("iteration", -1)) <= start_iteration
        ]
        if start_iteration > 0 and (
            not training_rows or int(training_rows[-1]["iteration"]) != start_iteration
        ):
            raise RuntimeError(
                f"Checkpoint/curve mismatch at iteration {start_iteration}; "
                "refusing a non-deterministic resume"
            )
        if liver_search and [int(row["iteration"]) for row in training_rows] != list(range(1, start_iteration + 1)):
            raise RuntimeError("Liver P3a checkpoint and complete per-iteration training curve disagree")
        logger.info("resuming %s at iteration %d", variant, start_iteration)
    else:
        start_iteration = 0

    def run_evaluation(iteration: int) -> None:
        summary_rows[:] = [
            row for row in summary_rows if int(row.get("iteration", -1)) != iteration
        ]
        per_case_rows[:] = [
            row for row in per_case_rows if int(row.get("iteration", -1)) != iteration
        ]
        for role in ("student", "teacher"):
            default_prompt = str(config["model"].get("prompt", "liver cancer"))
            prompts = config.get("foreground_recovery", {}).get("prompts", [default_prompt])
            embeddings = getattr(experiment, "prompt_embeddings", [runtime.embedding])
            if variant != "M4":
                prompts, embeddings = [default_prompt], [runtime.embedding]
            for prompt, embedding in zip(prompts, embeddings, strict=True):
                runtime.embedding = embedding
                prompt_slug = "" if prompt == default_prompt else "_" + "_".join(prompt.lower().split())
                evaluation_dir = (
                    output_root / "evaluations" / f"iteration_{iteration:06d}"
                    / f"{role}{prompt_slug}"
                )
                if role == "teacher":
                    with experiment.teacher.activate():
                        evaluate(config, runtime, all_cases, gt_path, evaluation_dir, logger, save_predictions=False)
                else:
                    evaluate(config, runtime, all_cases, gt_path, evaluation_dir, logger, save_predictions=False)
                values = _read_evaluation(evaluation_dir / "metrics_per_case.csv")
                rows, cases = _evaluation_rows(iteration, role, values, groups)
                for row in rows:
                    row["prompt"] = prompt
                for row in cases:
                    row["prompt"] = prompt
                summary_rows.extend(rows)
                per_case_rows.extend(cases)
                for row in rows:
                    logger.info(
                        "iteration=%d model=%s prompt=%s group=%s Dice=%.6f mIoU=%.6f",
                        iteration, role, prompt, row["group"], row["mean_dice"], row["mean_iou"],
                    )
        runtime.embedding = experiment.embedding
        _write_csv(output_root / "metrics_summary.csv", summary_rows)
        _write_csv(output_root / "metrics_per_case.csv", per_case_rows)

    def evaluation_complete(iteration: int) -> bool:
        prompt_count = 4 if variant == "M4" else 1
        expected = len(all_cases) * 2 * prompt_count
        node_cases = [row for row in per_case_rows if int(row.get("iteration", -1)) == iteration]
        prompts = {str(row.get("prompt", "")) for row in node_cases}
        unique = {
            (str(row.get("model", "")), str(row.get("case_id", "")), str(row.get("prompt", "")))
            for row in node_cases
        }
        node_summary = [row for row in summary_rows if int(row.get("iteration", -1)) == iteration]
        required_groups = ({"test", "all"} if rolling_reconstruction else {"train", "all", *([selection_group] if selection_group else [])})
        if not defer_test:
            required_groups.add("test")
        roles_complete = all(
            required_groups.issubset(
                {row.get("group") for row in node_summary if row.get("model") == role}
            )
            for role in ("student", "teacher")
        )
        return len(node_cases) == expected and len(unique) == expected and len(prompts) == prompt_count and roles_complete

    if liver_search and start_iteration > 0:
        earlier_nodes = {0, *range(30, start_iteration, 30)}
        for node in sorted(earlier_nodes):
            if not evaluation_complete(node):
                raise RuntimeError(f"Earlier Liver P3a evaluation node {node} is missing or incomplete")

    if start_iteration == 0:
        experiment.save_checkpoint(checkpoint_dir / ("latest.pt" if rolling_reconstruction else "iteration_000000.pt"), 0)
        if not rolling_reconstruction:
            import shutil
            shutil.copy2(checkpoint_dir / "iteration_000000.pt", checkpoint_dir / "latest.pt")
        run_evaluation(0)
    elif not evaluation_complete(start_iteration):
        logger.info("rebuilding incomplete evaluation rows for iteration %d", start_iteration)
        run_evaluation(start_iteration)
    experiment.model.train()
    total_iterations = int(config["method"]["iterations"])
    evaluation_every = (
        int(fixed_step_protocol.get("evaluation_every", 30))
        if fixed_step_enabled else (30 if liver_search else 60)
    )
    search_settings = config.get("liver_n1_search", {})
    patience = int(config["train"].get("early_stopping_patience", 0)) if liver_search else 0
    best_score = float("-inf")
    best_iteration = 0
    stale_evaluations = 0
    if liver_search:
        prior_scores = [
            (int(row["iteration"]), float(row["mean_dice"]))
            for row in summary_rows
            if row.get("model") == "student" and row.get("group") == selection_group
        ]
        if prior_scores:
            best_iteration, best_score = max(prior_scores, key=lambda item: item[1])
            running_best = float("-inf")
            for _, score in sorted(prior_scores):
                if score > running_best:
                    running_best = score
                    stale_evaluations = 0
                else:
                    stale_evaluations += 1
        else:
            base_rows = [row for row in summary_rows if row.get("model") == "student" and row.get("group") == selection_group]
            if base_rows:
                best_score = float(base_rows[-1]["mean_dice"])
        best_path = checkpoint_dir / "best.pt"
        best_node_path = checkpoint_dir / ("latest.pt" if rolling_reconstruction and best_iteration == start_iteration else f"iteration_{best_iteration:06d}.pt")
        if not best_path.is_file() and best_node_path.is_file():
            import shutil
            shutil.copy2(best_node_path, best_path)
    if liver_search and start_iteration == 0:
        initial = [row for row in summary_rows if int(row["iteration"]) == 0 and row.get("model") == "student" and row.get("group") == selection_group]
        if initial:
            best_score = float(initial[0]["mean_dice"])
            experiment.save_checkpoint(checkpoint_dir / "best.pt", 0, {f"best_{selection_group}_dice": best_score})
        if rolling_reconstruction:
            experiment.save_checkpoint(checkpoint_dir / "latest.pt", 0,
                {"best_iteration": best_iteration, "best_test_dice": best_score,
                 "stale_evaluations": stale_evaluations})
    stop_reason = "max_iterations"
    sampler_settings = config.get("liver_quality_sampling", {})
    from cue_sfda.engine.hierarchical_sampling import sample_primary_case
    sampling_counts = {"high": 0, "low": 0}
    for row in training_rows:
        group = str(row.get("sampled_quality_group", ""))
        if group in sampling_counts:
            sampling_counts[group] += 1
    for iteration in range(start_iteration + 1, total_iterations + 1):
        if liver_search and patience > 0 and stale_evaluations >= patience:
            stop_reason = f"{selection_group}_dice_patience"
            break
        sampling_mode = sampler_settings.get("mode", "uniform") if sampler_settings.get("enabled", False) else "uniform"
        primary_case, sampled_group = sample_primary_case(
            training_cases, route, experiment.generator, mode=sampling_mode,
            high_probability=float(sampler_settings.get("high_probability", 0.75)),
        )
        if sampled_group in sampling_counts:
            sampling_counts[sampled_group] += 1
        partner_index = int(
            torch.randint(len(training_cases), (1,), generator=experiment.generator).item()
        )
        partner_case = training_cases[partner_index]
        metrics = experiment.train_iteration(primary_case, partner_case)
        training_rows.append({"iteration": iteration, "primary_case_id": primary_case.name, "partner_case_id": partner_case.name, "sampled_quality_group": sampled_group, **metrics})
        if iteration == 1 or iteration % int(config["train"]["log_every"]) == 0:
            logger.info(
                "iteration=%d/%d variant=%s loss=%.6f effective=%d/%d "
                "successful_steps=%d ema_updates=%d",
                iteration, total_iterations, variant, metrics["loss"],
                metrics["effective_patches"], metrics["patches"],
                metrics["successful_optimizer_steps"], metrics["ema_update_count"],
            )
        if iteration % evaluation_every == 0 or iteration == total_iterations:
            _write_csv(output_root / "training_curve.csv", training_rows)
            experiment.save_checkpoint(
                checkpoint_dir / ("latest.pt" if rolling_reconstruction else f"iteration_{iteration:06d}.pt"), iteration,
                {"best_iteration": best_iteration, "best_test_dice": best_score,
                 "stale_evaluations": stale_evaluations},
            )
            if not rolling_reconstruction:
                import shutil
                shutil.copy2(checkpoint_dir / f"iteration_{iteration:06d}.pt", checkpoint_dir / "latest.pt")
            run_evaluation(iteration)
            if liver_search:
                selection_rows = [row for row in summary_rows if int(row["iteration"]) == iteration and row.get("model") == "student" and row.get("group") == selection_group]
                if selection_rows:
                    score = float(selection_rows[-1]["mean_dice"])
                    if score > best_score:
                        best_score, best_iteration, stale_evaluations = score, iteration, 0
                        experiment.save_checkpoint(checkpoint_dir / "best.pt", iteration, {f"best_{selection_group}_dice": score})
                    else:
                        stale_evaluations += 1
                    if patience > 0 and stale_evaluations >= patience:
                        stop_reason = f"{selection_group}_dice_patience"
                        logger.info("Early stopping at iteration=%d after %d %s evaluations without improvement", iteration, patience, selection_group)
                        break
            if rolling_reconstruction:
                experiment.save_checkpoint(checkpoint_dir / "latest.pt", iteration,
                    {"best_iteration": best_iteration, "best_test_dice": best_score,
                     "stale_evaluations": stale_evaluations})

    if rolling_reconstruction and start_iteration == total_iterations and (output_root / "training_summary.json").is_file():
        return json.loads((output_root / "training_summary.json").read_text(encoding="utf-8"))
    _write_csv(output_root / "training_curve.csv", training_rows)
    final_iteration = int(training_rows[-1]["iteration"]) if training_rows else start_iteration
    last_checkpoint = experiment.save_checkpoint(
        checkpoint_dir / ("latest.pt" if rolling_reconstruction else "last.pt"), final_iteration,
        {"checkpoint_selection": "best.pt", "best_iteration": best_iteration,
         "best_test_dice": best_score, "stale_evaluations": stale_evaluations,
         "gt_used_for_training_decisions": False},
    )
    report = {
        "variant": variant,
        "final_iteration": final_iteration,
        "best_iteration": best_iteration if liver_search else None,
        f"best_{selection_group}_dice": best_score if liver_search else None,
        "best_checkpoint": str(checkpoint_dir / "best.pt") if liver_search else None,
        "model_selection_set": "Train101 internal validation" if protected_enabled else ("Test44" if liver_search else None),
        "early_stop_reason": stop_reason,
        "successful_optimizer_steps": experiment.successful_steps,
        "quality_group_sample_counts": sampling_counts,
        "ema_update_count": experiment.teacher.update_count,
        "last_checkpoint": str(last_checkpoint),
        "runtime_seconds": time.perf_counter() - wall_start,
    }
    save_json(report, output_root / "training_summary.json")
    return report
