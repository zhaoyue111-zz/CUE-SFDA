"""Four-prompt Local Dice training for Stage W and shared-initialization arms."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint, checkpoint_sequential

from cue_sfda.engine.ema_self_training import EMASelfTrainingExperiment
from cue_sfda.engine.p3a_stage2 import (
    _balanced_elementwise_bce,
    _four_prompt_probability_and_logs,
)
from cue_sfda.engine.p3a_refreshed_supervision import compute_refreshed_patch_losses
from cue_sfda.engine.local_dice_mechanisms import (
    cross_prompt_teacher, interval_candidate_loss, local_dice_directional_reliability,
    match_candidate_regions, protected_style_intervention, region_frontier_loss,
    whole_liver_directional_bce, whole_liver_dynamic_directional_weights,
    whole_liver_spatial_consistency_weight,
)
from cue_sfda.method.losses import masked_soft_dice_loss
from cue_sfda.engine.single_dice import single_student_loss
from cue_sfda.engine.single_dice_guard import ReferenceResponseGuard
from cue_sfda.engine.paired_training import (
    PAIR_GROUPS,
    PAIR_METHODS,
    PairedTrainingCache,
    pair_loss as same_location_pair_loss,
    recovery_loss as weak_image_recovery_loss,
)
from cue_sfda.engine.dwi_variant_training import (
    DWI_DUAL_LORA_GROUPS,
    DWI_VARIANT_GROUPS,
    NearWeakCache,
    dwi_variant_pair_component,
)
from cue_sfda.engine.dwi_feature_training import DWI_FEATURE_GROUPS, DWIFeatureCache, feature_region_loss
from cue_sfda.engine.empty_insert_training import (
    EMPTY_INSERT_GROUPS, EmptyInsertCache, empty_insert_position_loss,
)
from cue_sfda.modeling.boundary_relocation import (
    boundary_relocation_loss,
    boundary_support_from_views,
    overlap_window_consistency_loss,
    synthetic_boundary_displacement_mm,
)
from cue_sfda.modeling.lora import configure_lora_route, dual_lora_route_for_case
from cue_sfda.high_selection.amp import scaler_will_skip_step
from cue_sfda.modeling.voxtell import load_prompt_embedding


LOCAL_DICE_VARIANTS = {
    "B0_control", "I1_interval", "P0_cross_prompt_uniform",
    "P1_cross_prompt_hierarchical", "O0_region_pixel",
    "O1_region_hierarchical", "C0_global_style_consistency",
    "C1_protected_context",
}
MLMP_VARIANTS = {"B0", "W_rebuilt", "M", "F", "J", "GU", "GQ", "GE", "GE_FN", "Liver_J", "Liver_GQ",
                 "DWI_J", "DWI_R", "DWI_P", "DWI_Anchor", "DWI_Near", *DWI_DUAL_LORA_GROUPS,
                 "G0", "G1", "G2", "G3", "A", "A0", "A1", "A2", "A3", "BR0", "BR1", "BR2",
                 "B", "C", "D", "E", "S_BCE"}
SINGLE_DICE_VARIANTS = {"G0", "G1", "G2", "G3", "A", "A0", "A1", "A2", "A3",
                        "BR0", "BR1", "BR2", "B", "C", "D", "E", "S_BCE"}
ARCHITECTURE_VARIANTS = {"A1", "A2", "A3", "BR0", "BR1", "BR2"}
BOUNDARY_RELOCATION_VARIANTS = {"BR0", "BR1", "BR2"}


def _gradient_l2(loss: torch.Tensor, parameters) -> float:
    """Measure one component's unscaled pre-clipping gradient without touching .grad."""
    parameters = tuple(parameter for parameter in parameters if parameter.requires_grad)
    if not parameters or not loss.requires_grad:
        return 0.0
    gradients = torch.autograd.grad(
        loss, parameters, retain_graph=True, allow_unused=True,
    )
    squared = 0.0
    for gradient in gradients:
        if gradient is not None:
            squared += float(gradient.detach().float().square().sum().cpu())
    return float(np.sqrt(squared))


def pair_joint_patch_valid(night_variant: str, high_foreground_valid: bool,
                           reliable_background_voxels: int, minimum_voxels: int,
                           low_candidate_valid: bool) -> tuple[bool, bool]:
    """Return (high-valid, patch-valid) for Joint's frozen N1 supervision.

    DWI Joint admits reliable background as high supervision even when the
    patch has no reliable foreground.  Its independent low-candidate path also
    admits FN/FP-only patches.  The loss computation remains N1 unchanged.
    """
    high_valid = bool(high_foreground_valid) or (
        night_variant in (PAIR_GROUPS | DWI_VARIANT_GROUPS | DWI_DUAL_LORA_GROUPS) and
        int(reliable_background_voxels) >= int(minimum_voxels)
    )
    return high_valid, bool(high_valid or low_candidate_valid)


def backward_patch_losses(scaler, high_loss, low_loss, total_loss, style_loss,
                          *, style_variant: bool, style_graph_built: bool,
                          style_scale: float, has_legal_supervision: bool,
                          include_base: bool = True) -> int:
    """Run only the backward passes whose graphs were independently built."""
    if not has_legal_supervision:
        return 0
    if not style_variant:
        scaler.scale(total_loss).backward()
        return 1
    count = 0
    if include_base:
        scaler.scale(high_loss + low_loss).backward()
        count = 1
    if style_graph_built:
        scaler.scale(style_scale * style_loss).backward()
        count += 1
    return count


def finish_local_dice_optimizer_step(scaler, optimizer, parameters, effective_patches,
                                     max_grad_norm: float, *, prepare_update=None,
                                     apply_update=None):
    """Finish the GradScaler unscale/step protocol without counting AMP skips."""
    if int(effective_patches) <= 0:
        optimizer.zero_grad(set_to_none=True)
        return False, None, True
    overflow = scaler_will_skip_step(scaler, optimizer)
    if overflow:
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
        return False, None, True
    for parameter in parameters:
        if parameter.grad is not None:
            if not torch.isfinite(parameter.grad).all():
                raise FloatingPointError("Non-finite gradient without a GradScaler overflow")
            parameter.grad.div_(int(effective_patches))
    grad_norm = torch.nn.utils.clip_grad_norm_(parameters, float(max_grad_norm))
    if not torch.isfinite(grad_norm):
        raise FloatingPointError("Non-finite clipped gradient norm")
    old_parameters = ([parameter.detach().clone() for parameter in parameters]
                      if apply_update is not None else None)
    update_context = prepare_update() if prepare_update is not None else None
    scaler.step(optimizer)
    scaler.update()
    if apply_update is not None:
        apply_update(old_parameters, update_context)
    return True, float(grad_norm.detach()), False


def masked_channel_mean(features: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Pool selected spatial positions while preserving the feature channel axis."""
    weight = mask.to(dtype=features.dtype)
    return (features * weight).sum(dim=(0, 2, 3, 4)) / weight.sum().clamp_min(1.0)


class _CheckpointedModule(torch.nn.Module):
    """Recompute a frozen 3D decoder block during backward for prompt mixtures."""

    def __init__(self, module):
        super().__init__()
        self.module = module
        # Reference-response gradients run the student in eval mode to keep
        # dropout and normalization behavior fixed. They can still opt into
        # the same activation recomputation used for ordinary training.
        self.force_checkpoint = False

    def forward(self, *args):
        if (self.training or self.force_checkpoint) and torch.is_grad_enabled():
            if len(args) == 1 and hasattr(self.module, "all_modules"):
                return checkpoint_sequential(
                    self.module.all_modules, 2, args[0], use_reentrant=False
                )
            return checkpoint(self.module, *args, use_reentrant=False)
        return self.module(*args)


class LocalDiceExperiment(EMASelfTrainingExperiment):
    """Reuse VoxTell LoRA/EMA/checkpoint machinery with fixed prompt targets."""

    def __init__(self, config, runtime, train_cases, logger, cache_dir, prompts, stage, evidence_bank=None):
        super().__init__(config, runtime, train_cases, logger)
        decoder = getattr(getattr(runtime.model, "source_model", None), "decoder", None)
        if decoder is not None and not getattr(decoder, "_local_dice_checkpointed", False):
            decoder.stages = torch.nn.ModuleList(_CheckpointedModule(m) for m in decoder.stages)
            decoder.transpconvs = torch.nn.ModuleList(_CheckpointedModule(m) for m in decoder.transpconvs)
            decoder._local_dice_checkpointed = True
        self.prompts = list(prompts)
        if len(self.prompts) < 2:
            raise ValueError(f"MLMP requires at least two ordered prompts, got {self.prompts}")
        self.prompt_embeddings = [runtime.embedding]
        for prompt in self.prompts[1:]:
            self.prompt_embeddings.append(
                load_prompt_embedding(
                    config, prompt,
                    Path(config.get("local_dice", {}).get("prompt_cache_dir", config["experiment"]["output_dir"])),
                    runtime.device,
                )
            )
        self.stage = stage
        self.variant = f"local-dice-{stage}"
        self.night_variant = str(config.get("local_dice", {}).get("night_variant", "B0_control"))
        if self.night_variant not in LOCAL_DICE_VARIANTS | MLMP_VARIANTS:
            raise ValueError(f"Unknown Local Dice variant: {self.night_variant}")
        boundary_config = config.get("boundary_relocation", {})
        self.natural_overlap_supervision = bool(
            boundary_config.get("natural_overlap_supervision", False)
        )
        self.natural_overlap_loss_weight = float(boundary_config.get("overlap_loss_weight", 0.0))
        if self.natural_overlap_supervision and not 0.0 < self.natural_overlap_loss_weight <= 1.0:
            raise ValueError("boundary overlap loss weight must be in (0, 1]")
        self.quality_q_by_case = dict(config.get("local_dice", {}).get("quality_q_by_case", {}))
        whole_liver_cfg = config.get("whole_liver_transfer", {})
        self.whole_liver_prompt_reliability = bool(
            whole_liver_cfg.get("prompt_consensus_reliability", False)
        )
        self.whole_liver_prompt_reliability_floor = float(
            whole_liver_cfg.get("prompt_consensus_floor", 0.15)
        )
        self.whole_liver_dynamic_supervision = bool(
            whole_liver_cfg.get("dynamic_class_supervision", False)
        )
        self.whole_liver_spatial_consistency = bool(
            whole_liver_cfg.get("spatial_consistency_weighting", False)
        )
        if not 0.0 <= self.whole_liver_prompt_reliability_floor <= 1.0:
            raise ValueError("whole_liver_transfer.prompt_consensus_floor must be in [0, 1]")
        if self.whole_liver_dynamic_supervision and not (
                self.night_variant in DWI_DUAL_LORA_GROUPS and self.stage == "N1"):
            raise ValueError("Whole Liver dynamic class supervision is scoped to the DWI dual-LoRA N1 path")
        if self.whole_liver_spatial_consistency and not (
                self.whole_liver_prompt_reliability and self.whole_liver_dynamic_supervision
                and self.night_variant in DWI_DUAL_LORA_GROUPS and self.stage == "N1"):
            raise ValueError("Whole Liver spatial consistency requires the B3 prompt and dynamic N1 path")
        self.last_prompt_consensus_weight = None
        # The established protocol uses a fixed learning rate. Persist a
        # constant scheduler so resumable state still records its full schedule.
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(
            self.optimizer, lr_lambda=lambda _: 1.0
        )
        self.pixel_cache_dir = Path(config.get("local_dice", {}).get("pixel_cache_dir", "" )).resolve()
        self.view_cache_dir = Path(config.get("local_dice", {}).get("view_cache_dir", "" )).resolve()
        self.current_prompt_index = 0
        self.current_training_step = 0
        self.progress_callback = None
        self.amp_overflow_streak = 0
        self.amp_overflow_count = 0
        self.max_consecutive_amp_overflows = int(
            config.get("local_dice", {}).get("max_consecutive_amp_overflows", 8)
        )
        if self.max_consecutive_amp_overflows <= 0:
            raise ValueError("local_dice.max_consecutive_amp_overflows must be positive")
        self.evidence_bank = evidence_bank
        self.cache_dir = Path(cache_dir).resolve()
        self.cache_case = None
        self.cache_arrays = None
        self.prompt_generator = torch.Generator(device="cpu").manual_seed(int(config["experiment"]["seed"]) + 2_000_300)
        self.reference_generator = torch.Generator(device="cpu").manual_seed(int(config["experiment"]["seed"]) + 9_000_301)
        self.style_generator = torch.Generator(device="cpu").manual_seed(int(config["experiment"]["seed"]) + 7_000_307)
        self.case_by_name = {case.name: case for case in train_cases}
        self.style_reference_cases = list(config.get("local_dice", {}).get(
            "style_reference_cases", [case.name for case in train_cases]
        ))
        self.teacher_prompt_forwards = 0
        self.student_prompt_forwards = 0
        self.output_dir = Path(config["experiment"]["output_dir"]).resolve()
        self._region_records_written: set[str] = set()
        self.single_dice_guard: ReferenceResponseGuard | None = None
        self.paired_cache: PairedTrainingCache | None = None
        self.near_weak_cache: NearWeakCache | None = None
        self.paired_visit_counts: dict[str, int] = {}
        self.empty_insert_cache: EmptyInsertCache | None = None
        self.empty_insert_visit_counts: dict[str, int] = {}
        self.feature_cache: DWIFeatureCache | None = None
        self.feature_visit_counts: dict[str, int] = {}
        feature_reference = config.get("dwi_feature", {}).get("gradient_reference", {})
        if self.night_variant in DWI_FEATURE_GROUPS and not feature_reference:
            raise ValueError("Feature training requires a hash-bound P-Split gradient reference")
        reference_norm = float(feature_reference.get("reference_norm", 0.0))
        reference_case_count = int(feature_reference.get("case_count", 0))
        if (self.night_variant in DWI_FEATURE_GROUPS and
                (not np.isfinite(reference_norm) or reference_norm <= 0 or reference_case_count <= 0)):
            raise ValueError("Feature training has an invalid fixed gradient reference")
        self.feature_main_gradient_sum = reference_norm * reference_case_count
        self.feature_main_gradient_count = reference_case_count
        self.feature_main_gradient_observations = 0
        self.paired_method = (self.night_variant in PAIR_METHODS or
                              self.night_variant in DWI_VARIANT_GROUPS or
                              self.night_variant in DWI_DUAL_LORA_GROUPS)
        if self.paired_method:
            paired_config = config.get("paired_training", {})
            self.paired_cache = PairedTrainingCache(
                paired_config["cache_dir"], train_cases,
                expected_model_identity=str(config["local_dice"]["raw_model_identity"]),
                prompts=self.prompts,
                split_sha256=str(config["local_dice"]["split_sha256"]),
            )
        if self.night_variant == "DWI_Near":
            near_config = config.get("near_weak_cache", {})
            self.near_weak_cache = NearWeakCache(
                near_config["cache_dir"],
                pair_manifest_sha256=str(config["paired_training_manifest_sha256"]),
                source_model_identity=str(config["local_dice"]["raw_model_identity"]),
                split_sha256=str(config["local_dice"]["split_sha256"]),
                prompts=self.prompts,
            )
        if self.night_variant in EMPTY_INSERT_GROUPS:
            insert_config = config.get("empty_insert_training", {})
            self.empty_insert_cache = EmptyInsertCache(
                insert_config["cache_dir"],
                pair_manifest_sha256=str(config["paired_training_manifest_sha256"]),
                source_model_identity=str(config["local_dice"]["raw_model_identity"]),
                split_sha256=str(config["local_dice"]["split_sha256"]),
                prompts=self.prompts,
                expected_empty_cases=set(config["local_dice"]["raw_empty_prediction_case_ids"]),
            )
        if self.night_variant in DWI_FEATURE_GROUPS:
            feature_config = config.get("dwi_feature", {})
            self.feature_cache = DWIFeatureCache(
                feature_config["cache_dir"],
                pair_manifest_sha256=str(config["paired_training_manifest_sha256"]),
                source_model_identity=str(config["local_dice"]["raw_model_identity"]),
                split_sha256=str(config["local_dice"]["split_sha256"]),
                prompts=self.prompts,
            )

    def _cache(self, case):
        if self.cache_case != case.name:
            path = self.cache_dir / f"{case.name.removesuffix('.nii.gz')}.npz"
            with np.load(path, allow_pickle=False) as z:
                self.cache_arrays = {k: z[k].copy() for k in (
                    "valid", "reliable", "reliable_fg", "reliable_bg", "fn", "fp", "uncertainty", "evidence"
                ) if k in z}
                self.cache_meta = json.loads(str(z["metadata"].item()))
                self.cache_arrays["assigned_branch"] = self.cache_meta.get("assigned_branch", "low")
            evidence_dir = self.config.get("local_dice", {}).get("evidence_cache_dir")
            if evidence_dir:
                evidence_path = Path(evidence_dir).resolve() / f"{case.name.removesuffix('.nii.gz')}.npz"
                if evidence_path.is_file():
                    with np.load(evidence_path, allow_pickle=False) as evidence_archive:
                        evidence_meta = json.loads(str(evidence_archive["metadata"].item()))
                        if (evidence_meta.get("case_id") != case.name or
                                tuple(evidence_meta.get("padded_shape", ())) != tuple(self.cache_arrays["valid"].shape) or
                                evidence_meta.get("route") != self.cache_arrays["assigned_branch"]):
                            raise ValueError(f"E evidence geometry/route binding mismatch for {case.name}")
                        self.cache_arrays["evidence"] = evidence_archive["evidence"].astype(bool, copy=True)
                elif self.night_variant in {"GE", "GE_FN"}:
                    raise FileNotFoundError(f"GE variants require frozen E evidence: {evidence_path}")
            uses_frozen_views = self.night_variant in {
                "I1_interval", "O0_region_pixel", "O1_region_hierarchical",
                "C0_global_style_consistency", "C1_protected_context",
            } | MLMP_VARIANTS
            if uses_frozen_views:
                view_path = self.view_cache_dir / f"{case.name.removesuffix('.nii.gz')}.npz"
                with np.load(view_path, allow_pickle=False) as z:
                    image_views = z["image_views"].astype(np.float32, copy=False)
                    frozen_prompts = z["prompt_views"].astype(np.float32, copy=False)
                    original_prediction = z["original"].astype(np.float32, copy=False)
                    view_meta = json.loads(str(z["metadata"].item()))
                with view_path.open("rb") as stream:
                    view_sha = hashlib.file_digest(stream, "sha256").hexdigest()
                view_identity = view_meta.get("model_identity", view_meta.get("model_checkpoint_sha256"))
                is_raw_pair = self.night_variant in (PAIR_GROUPS | DWI_VARIANT_GROUPS | DWI_DUAL_LORA_GROUPS)
                expected_view_source = "raw" if is_raw_pair else "W"
                expected_lora_enabled = not is_raw_pair
                if view_identity is None:
                    recorded = view_meta.get("model_checkpoint")
                    raw_path = Path(self.config["model"]["model_dir"]).resolve() / "checkpoint_final.pth"
                    if isinstance(recorded, dict) and raw_path.is_file():
                        stat = raw_path.stat()
                        if (Path(recorded.get("path", "")).resolve() == raw_path and
                                int(recorded.get("size", -1)) == stat.st_size and
                                int(recorded.get("mtime_ns", -1)) == stat.st_mtime_ns):
                            view_identity = self.cache_meta.get("checkpoint_sha256")
                if (view_identity != self.cache_meta.get("checkpoint_sha256") or
                        view_meta.get("case_id") not in {case.name, case.name.removesuffix(".nii.gz")} or frozen_prompts.shape[0] != len(self.prompts) or
                        image_views.shape[0] != 10 or
                        original_prediction.shape != (1, *image_views.shape[-3:]) or
                        view_meta.get("source") != expected_view_source or
                        view_meta.get("lora_enabled") is not expected_lora_enabled or
                        list(view_meta.get("prompts", ())) != self.prompts or
                        int(view_meta.get("image_view_count", -1)) != 10 or
                        int(view_meta.get("prompt_view_count", -1)) != len(self.prompts) or
                        tuple(view_meta.get("patch_size", ())) != tuple(self.patch_size) or
                        not np.isclose(float(view_meta.get("tile_step_size", -1.0)), self.tile_step_size) or
                        tuple(view_meta.get("padded_shape", ())) != tuple(self.cache_arrays["valid"].shape) or
                        tuple(view_meta.get("roi_shape", ())) != tuple(image_views.shape[-3:]) or
                        view_sha != self.cache_meta.get("probability_sha256")):
                    raise ValueError(f"Frozen-view binding mismatch for {case.name}")
                if not np.allclose(original_prediction[0], frozen_prompts[0], atol=1e-6, rtol=1e-6):
                    raise ValueError(f"W original prediction differs from the first standard-prompt view for {case.name}")
                roi = tuple(slice(int(a), int(b)) for a, b in view_meta["roi_slicer"])
                self.cache_arrays["image_views"] = image_views.copy()
                self.cache_arrays["frozen_prompt_views"] = frozen_prompts.copy()
                if self.night_variant in SINGLE_DICE_VARIANTS:
                    self.cache_arrays["original_prediction"] = original_prediction.copy()
                if self.night_variant == "I1_interval":
                    rel_fg, rel_bg = local_dice_directional_reliability(image_views, frozen_prompts)
                    padded_fg = np.zeros_like(self.cache_arrays["valid"], dtype=np.float32)
                    padded_bg = np.zeros_like(self.cache_arrays["valid"], dtype=np.float32)
                    padded_fg[roi], padded_bg[roi] = rel_fg, rel_bg
                    self.cache_arrays["reliability_foreground"] = padded_fg
                    self.cache_arrays["reliability_background"] = padded_bg
                if self.night_variant in {"O0_region_pixel", "O1_region_hierarchical", "C1_protected_context"}:
                    protected_roi = np.any(image_views >= 0.5, axis=0) | np.any(frozen_prompts >= 0.5, axis=0)
                    protected = np.zeros_like(self.cache_arrays["valid"], dtype=bool)
                    protected[roi] = protected_roi
                    self.cache_arrays["protected_foreground"] = protected
                if self.night_variant in {"O0_region_pixel", "O1_region_hierarchical"}:
                    ids_roi, matches = match_candidate_regions(frozen_prompts, image_views)
                    region_ids = np.zeros_like(self.cache_arrays["valid"], dtype=np.int32)
                    region_ids[roi] = ids_roi
                    accepted = [row for row in matches
                                if row.prompt_support >= 2 and row.image_support >= 2]
                    self.cache_arrays["region_ids"] = region_ids
                    self.cache_arrays["supported_region_ids"] = tuple(row.region_id for row in accepted)
                    self._write_region_matches(case, view_sha, matches, roi)
                self.cache_arrays["view_roi_slicer"] = roi
                self.cache_arrays["spacing"] = tuple(float(x) for x in view_meta["spacing"])
            self.cache_case = case.name
        return self.cache_arrays

    def _write_region_matches(self, case, source_sha, matches, roi):
        directory = self.output_dir / "region_matches"
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"{case.name.removesuffix('.nii.gz')}.json"
        payload = {
            "case_id": case.name,
            "source_view_sha256": source_sha,
            "roi_slicer": [[int(s.start), int(s.stop)] for s in roi],
            "regions": [
                {"region_id": row.region_id, "voxel_count": row.voxel_count,
                 "prompt_support": row.prompt_support, "image_support": row.image_support,
                 "supported": row.prompt_support >= 2 and row.image_support >= 2,
                 "matches": [{"kind": kind, "view_index": index, "iou": iou}
                             for kind, index, iou in row.matches]}
                for row in matches
            ],
        }
        temporary = path.with_suffix(".json.writing")
        temporary.write_text(json.dumps(payload, sort_keys=True, indent=2, allow_nan=False), encoding="utf-8")
        temporary.replace(path)

    def set_training_step(self, zero_based_step: int) -> None:
        """Set P0's balanced prompt cycle without consuming the shared data RNG."""
        self.current_training_step = int(zero_based_step)
        self.current_prompt_index = int(zero_based_step) % len(self.prompt_embeddings)

    def _set_gate_context(self, arrays, slicer, branch: str, align=None,
                          relocation_perturbation_mm=None):
        """Set masks in the same spatial frame as this pass's model input."""
        valid = self._mask_patch(arrays, "valid", slicer).float()
        context = {}
        if self.night_variant in ARCHITECTURE_VARIANTS:
            context["architecture_valid_mask"] = align(valid) if align is not None else valid
        if self.night_variant in BOUNDARY_RELOCATION_VARIANTS:
            spacing = torch.as_tensor(arrays["spacing"], dtype=torch.float32, device=self.device).reshape(1, 3)
            context["architecture_spacing_mm"] = spacing
            if relocation_perturbation_mm is not None:
                context["boundary_perturbation_mm"] = relocation_perturbation_mm
        if self.night_variant not in {"GU", "GQ", "GE", "GE_FN", "Liver_GQ"}:
            self.model.set_forward_context(**context)
            return
        reliable = self._mask_patch(arrays, "reliable", slicer).float()
        uncertainty = valid * (1.0 - reliable)
        q = float(self.quality_q_by_case.get(self.cache_case, 0.0))
        b = 0.0 if branch == "high" else 1.0 - q
        if self.night_variant == "GU":
            gate = uncertainty
        elif self.night_variant in {"GQ", "Liver_GQ"}:
            gate = uncertainty + b * (valid * reliable)
        else:
            reliable_fg = self._mask_patch(arrays, "reliable_fg", slicer).float()
            reliable_bg = self._mask_patch(arrays, "reliable_bg", slicer).float()
            if "evidence" not in arrays:
                evidence = torch.zeros_like(reliable_bg)
            else:
                evidence = self._mask_patch(arrays, "evidence", slicer).float()
            gate = uncertainty + b * (reliable_fg + reliable_bg * evidence)
        gate = gate.clamp_(0.0, 1.0)
        if align is not None:
            gate = align(gate)
        context.update({"gate": gate, "w_reference_state": self.w_reference_state,
                        "gate_variant": self.night_variant})
        self.model.set_forward_context(**context)

    def _boundary_training_targets(self, arrays, slicer):
        prompt_views = self._prompt_patch(arrays, slicer).float()
        image_views = self._roi_view_patch(arrays, "image_views", slicer).float()
        valid = self._mask_patch(arrays, "valid", slicer).float()
        target, stable, contour, stable_fg = boundary_support_from_views(
            prompt_views, image_views, valid,
            threshold=float(self.config["method"].get("probability_threshold", 0.5)),
        )
        stable_bg = stable & ~stable_fg
        return target.detach(), stable, contour, stable_fg, stable_bg, valid

    def validation_forward_context(self, case, slicer, _patch_index=0):
        arrays = self._cache(case)
        if self.night_variant in DWI_DUAL_LORA_GROUPS:
            assigned = str(arrays.get("assigned_branch", "low"))
            if self.route_by_case and self.route_by_case.get(case.name) != assigned:
                raise ValueError(f"Frozen validation route cache mismatch for {case.name}")
            self._configure_dual_lora_route(assigned)
        self._set_gate_context(arrays, slicer, str(arrays.get("assigned_branch", "low")))

    def _configure_dual_lora_route(self, branch: str, *, paired: bool = False) -> None:
        if self.night_variant not in DWI_DUAL_LORA_GROUPS:
            return
        enabled, trainable = dual_lora_route_for_case(
            self.night_variant, branch, paired=paired
        )
        configure_lora_route(self.model, enabled=enabled, trainable=trainable)

    def _feature_candidate_windows(self, case, slicers):
        if self.feature_cache is None:
            return []
        arrays = self.feature_cache.arrays(case.name)
        if str(arrays.get("assigned_branch", "low")) != "low":
            return []
        candidates = []
        for index, slicer in enumerate(slicers):
            positive = self._feature_patch(case, slicer, "positive_candidate").bool()
            negative = self._feature_patch(case, slicer, "negative_candidate").bool()
            if bool(positive.any() or negative.any()):
                candidates.append((index, positive, negative))
        return candidates

    def _selected_feature_window(self, case, slicers):
        candidates = self._feature_candidate_windows(case, slicers)
        if not candidates:
            return None
        visit = int(self.feature_visit_counts.get(case.name, 0))
        return candidates[visit % len(candidates)][0]

    def training_region_masks(self, case, arrays, slicer, reliable, fn, fp, reliable_bg,
                              target=None, *, feature_auxiliary_window=False,
                              feature_auxiliary_window_index=None, threshold=0.5):
        details = None
        route = str(arrays.get("assigned_branch", "low"))
        if self.night_variant == "GE_FN":
            if route != "low" or "evidence" not in arrays:
                return reliable, fn, fp, reliable_bg, details
            evidence = self._mask_patch(arrays, "evidence", slicer)
            conflict = fn | fp
            selected = reliable_bg & evidence & ~conflict
            if bool(selected.any()):
                reliable = reliable & ~selected
                fn = fn | selected
            return reliable, fn, fp, reliable_bg, details
        if self.night_variant != "DWI_Split_Feature_Conflict" or route != "low":
            return reliable, fn, fp, reliable_bg, details
        if not feature_auxiliary_window or target is None:
            return reliable, fn, fp, reliable_bg, details
        candidate = self._feature_patch(case, slicer, "positive_candidate").bool()
        teacher_background = target < float(threshold)
        supported_conflict = candidate & teacher_background & reliable_bg & reliable
        removed = supported_conflict
        reliable_bg = reliable_bg & ~removed
        reliable = reliable & ~removed
        details = {"positive_candidate_voxels": int(candidate.sum().detach()),
                   "teacher_background_supported_positive_candidate_voxels": int(
                       (candidate & teacher_background).sum().detach()),
                   "reliable_background_before": int((reliable_bg | removed).sum().detach()),
                   "reliable_background_removed": int(removed.sum().detach()),
                   "reliable_background_after": int(reliable_bg.sum().detach()),
                   "changed_n1_background": bool(removed.any()),
                   "auxiliary_window_index": int(feature_auxiliary_window_index)}
        return reliable, fn, fp, reliable_bg, details

    def _base_view(self, image, partner_image, case_name: str, patch_index: int):
        """Generate a common augmentation from its fixed input position.

        The keyed seed prevents a method's patch gate or auxiliary RNG calls
        from shifting the base augmentation stream of later patches.
        """
        seed = int(self.config["experiment"]["seed"])
        key = f"{seed}:{self.current_training_step}:{case_name}:{int(patch_index)}".encode()
        keyed_seed = int.from_bytes(hashlib.sha256(key).digest()[:8], "little") & 0x7FFFFFFF
        torch_state = self.views.generator.get_state()
        python_state = self.views.python_generator.getstate()
        try:
            self.views.generator.manual_seed(keyed_seed)
            self.views.python_generator.seed(keyed_seed)
            return self.views.make_views(image, partner_image, count=2)[1]
        finally:
            self.views.generator.set_state(torch_state)
            self.views.python_generator.setstate(python_state)

    def _mask_patch(self, arrays, key, slicer):
        x = np.ascontiguousarray(arrays[key][tuple(slicer)])
        return torch.from_numpy(x.astype(bool, copy=False)).to(self.device)[None, None]

    def _float_patch(self, arrays, key, slicer):
        x = np.ascontiguousarray(arrays[key][tuple(slicer)])
        return torch.from_numpy(x.astype(np.float32, copy=False)).to(self.device)[None, None]

    def _int_patch(self, arrays, key, slicer):
        x = np.ascontiguousarray(arrays[key][tuple(slicer)])
        return torch.from_numpy(x.astype(np.int32, copy=False)).to(self.device)[None, None]

    def _feature_patch(self, case, slicer, key):
        if self.feature_cache is None:
            raise RuntimeError("Feature evidence was requested without a validated feature cache")
        arrays = self.feature_cache.arrays(case.name)
        metadata = self.feature_cache.metadata(case.name)
        roi = tuple(slice(int(axis[0]), int(axis[1])) for axis in metadata["roi_slicer"])
        patch_shape = tuple(int(axis.stop - axis.start) for axis in slicer)
        if key not in arrays:
            raise KeyError(f"Feature evidence cache is missing {key}: {case.name}")
        patch = np.zeros(patch_shape, dtype=arrays[key].dtype)
        source_slices, target_slices = [], []
        for patch_axis, roi_axis in zip(slicer, roi, strict=True):
            start = max(int(patch_axis.start), int(roi_axis.start))
            stop = min(int(patch_axis.stop), int(roi_axis.stop))
            if stop <= start:
                return torch.from_numpy(patch).to(self.device)[None, None]
            source_slices.append(slice(start - int(roi_axis.start), stop - int(roi_axis.start)))
            target_slices.append(slice(start - int(patch_axis.start), stop - int(patch_axis.start)))
        patch[tuple(target_slices)] = arrays[key][tuple(source_slices)]
        return torch.from_numpy(np.ascontiguousarray(patch)).to(self.device)[None, None]

    def _views_patch(self, arrays, key, slicer):
        if key != "frozen_views":
            raise ValueError(f"Unsupported frozen-view patch key: {key}")
        roi = arrays["view_roi_slicer"]
        patch_shape = tuple(int(axis.stop - axis.start) for axis in slicer)
        patch = np.zeros((14, *patch_shape), dtype=np.float32)
        source_slices, target_slices = [], []
        for patch_axis, roi_axis in zip(slicer, roi, strict=True):
            start = max(int(patch_axis.start), int(roi_axis.start))
            stop = min(int(patch_axis.stop), int(roi_axis.stop))
            if stop <= start:
                return torch.from_numpy(patch).to(self.device)[None]
            source_slices.append(slice(start - int(roi_axis.start), stop - int(roi_axis.start)))
            target_slices.append(slice(start - int(patch_axis.start), stop - int(patch_axis.start)))
        patch[(slice(0, 10), *target_slices)] = arrays["image_views"][(slice(None), *source_slices)]
        patch[(slice(10, 14), *target_slices)] = arrays["frozen_prompt_views"][(slice(None), *source_slices)]
        return torch.from_numpy(patch).to(self.device)[None]

    def _prompt_patch(self, arrays, slicer):
        return self._roi_view_patch(arrays, "frozen_prompt_views", slicer)

    def _roi_view_patch(self, arrays, key, slicer):
        views = arrays[key]
        roi = arrays["view_roi_slicer"]
        patch_shape = tuple(int(axis.stop - axis.start) for axis in slicer)
        patch = np.zeros((views.shape[0], *patch_shape), dtype=np.float32)
        source_slices, target_slices = [], []
        for patch_axis, roi_axis in zip(slicer, roi, strict=True):
            start = max(int(patch_axis.start), int(roi_axis.start))
            stop = min(int(patch_axis.stop), int(roi_axis.stop))
            if stop <= start:
                return torch.from_numpy(patch).to(self.device)[None]
            source_slices.append(slice(start - int(roi_axis.start), stop - int(roi_axis.start)))
            target_slices.append(slice(start - int(patch_axis.start), stop - int(patch_axis.start)))
        patch[(slice(None), *target_slices)] = views[(slice(None), *source_slices)]
        return torch.from_numpy(patch).to(self.device)[None]

    def _teacher_target(self, image):
        self.last_cross_prompt_values = None
        self.last_prompt_consensus_weight = None
        if (self.whole_liver_prompt_reliability and
                self.night_variant in DWI_DUAL_LORA_GROUPS):
            values = []
            with self.teacher.activate(), torch.no_grad(), self._autocast():
                for embedding in self.prompt_embeddings:
                    values.append(torch.sigmoid(self.model(image, embedding).float()))
                    self.teacher_prompt_forwards += 1
            prompt_probabilities = torch.stack(values, dim=1)
            target = prompt_probabilities.mean(dim=1)
            disagreement = (prompt_probabilities - target.unsqueeze(1)).abs().mean(dim=1)
            self.last_prompt_consensus_weight = (
                1.0 - 2.0 * disagreement
            ).clamp_(self.whole_liver_prompt_reliability_floor, 1.0).detach()
            return target.detach()
        if self.night_variant in {"P0_cross_prompt_uniform", "P1_cross_prompt_hierarchical"}:
            values = []
            with self.teacher.activate(), torch.no_grad(), self._autocast():
                for index, embedding in enumerate(self.prompt_embeddings):
                    if index == self.current_prompt_index:
                        values.append(None)
                        continue
                    prompt_probability = torch.sigmoid(self.model(image, embedding).float())
                    if prompt_probability.ndim != 5 or prompt_probability.shape[1] != 1:
                        raise ValueError(
                            f"Cross-prompt teacher expected [B,1,D,H,W], got "
                            f"{tuple(prompt_probability.shape)}"
                        )
                    values.append(prompt_probability[:, 0])
                    self.teacher_prompt_forwards += 1
            peers = torch.stack([value for value in values if value is not None], dim=1).detach()
            packed = []
            peer_index = 0
            for value in values:
                if value is None:
                    packed.append(torch.zeros_like(peers[:, 0]))
                else:
                    packed.append(peers[:, peer_index])
                    peer_index += 1
            packed = torch.stack(packed, dim=1)
            self.last_cross_prompt_values = peers
            return cross_prompt_teacher(
                packed, self.current_prompt_index,
                float(self.quality_q_by_case.get(self.cache_case, 0.0)),
                hierarchical=self.night_variant == "P1_cross_prompt_hierarchical",
            )
        values = []
        with self.teacher.activate(), torch.no_grad(), self._autocast():
            for embedding in self.prompt_embeddings:
                values.append(torch.sigmoid(self.model(image, embedding).float()))
                self.teacher_prompt_forwards += 1
        return torch.stack(values).mean(0).detach()

    def _student_mix(self, image, align):
        if self.night_variant in SINGLE_DICE_VARIANTS:
            self.student_prompt_forwards += 1
            with self._autocast():
                logits = align(checkpoint(
                    self.model, image, self.prompt_embeddings[0], use_reentrant=False,
                ).float())
            return torch.sigmoid(logits), F.logsigmoid(logits), F.logsigmoid(-logits)
        if self.night_variant in {"P0_cross_prompt_uniform", "P1_cross_prompt_hierarchical"}:
            self.student_prompt_forwards += 1
            with self._autocast():
                logits = align(checkpoint(
                    self.model, image, self.prompt_embeddings[self.current_prompt_index],
                    use_reentrant=False,
                ).float())
            return torch.sigmoid(logits), F.logsigmoid(logits), F.logsigmoid(-logits)
        self.student_prompt_forwards += len(self.prompt_embeddings)
        with self._autocast():
            return _four_prompt_probability_and_logs(self.model, image, self.prompt_embeddings, align)

    def _style_intervention(self, case, volume, arrays):
        """Build the C0/C1 spatially aligned image using a separate RNG stream."""
        candidates = self.style_reference_cases
        if not candidates:
            raise ValueError(f"No valid style reference cases for {self.night_variant}")
        index = int(torch.randint(len(candidates), (1,), generator=self.style_generator).item())
        reference = self.case_by_name[candidates[index]]
        reference_volume, _ = self.store.sliding_window(reference, self.tile_step_size)
        reference_arrays = self._cache(reference)
        if self.night_variant == "C1_protected_context":
            ref_mask = np.asarray(reference_arrays["valid"], dtype=bool) & np.asarray(
                reference_arrays["reliable_bg"], dtype=bool
            )
        else:
            ref_mask = np.asarray(reference_arrays["valid"], dtype=bool)
        ref_values = reference_volume[0].detach().cpu().numpy()[ref_mask]
        current_values = volume[0].detach().cpu().numpy()[np.asarray(arrays["valid"], dtype=bool)]
        if ref_values.size == 0 or current_values.size == 0:
            raise ValueError(f"Style reference or source ROI is empty for {case.name}")
        ref_mean, ref_std = float(np.mean(ref_values)), float(np.std(ref_values))
        current_mean, current_std = float(np.mean(current_values)), float(np.std(current_values))
        source_scale = max(current_std, 1e-6)
        scale = float(np.clip(ref_std / source_scale, 0.9, 1.1))
        offset = float(np.clip(ref_mean - current_mean, -0.1 * source_scale, 0.1 * source_scale))
        source = volume[0].detach().cpu().numpy()
        valid = np.asarray(arrays["valid"], dtype=bool)
        if self.night_variant == "C1_protected_context":
            changed, weight = protected_style_intervention(
                source, valid, arrays["protected_foreground"], arrays["spacing"],
                scale, offset, radius_mm=12.0, transition_mm=3.0,
            )
        else:
            weight = valid.astype(np.float32)
            changed = np.where(valid, source * scale + offset, source).astype(np.float32)
        tensor = torch.from_numpy(np.ascontiguousarray(changed)).unsqueeze(0).to(self.device)
        return tensor, int(np.count_nonzero(weight)), {"reference_case_id": reference.name,
                                                       "scale": scale, "offset": offset}

    def _entropy_loss(self, probability, arrays, slicer, reliable_fg, fn, fp):
        prompt_views = self._prompt_patch(arrays, slicer)
        fg_agree = (prompt_views >= .5).sum(dim=1, keepdim=True) >= 3
        bg_agree = (prompt_views < .5).sum(dim=1, keepdim=True) >= 3
        student_fg = probability.detach() >= .5
        pos = (reliable_fg | fn) & fg_agree & student_fg
        neg = fp & bg_agree & ~student_fg
        p = probability.float().clamp(1e-7, 1 - 1e-7)
        entropy = -(p * p.log2() + (1 - p) * (1 - p).log2())
        directions = [entropy[mask].mean() for mask in (pos.detach(), neg.detach()) if bool(mask.any())]
        return torch.stack(directions).mean() if directions else probability.sum() * 0.0

    def _select_references(self, class_name, case_name):
        if self.evidence_bank is None:
            return None
        rows = self.evidence_bank[class_name]
        keep = [i for i, name in enumerate(rows["case_names"]) if name != case_name]
        if not keep:
            return None
        count = min(8, len(keep))
        perm = torch.randperm(len(keep), generator=self.reference_generator)[:count].tolist()
        ix = [keep[i] for i in perm]
        return torch.as_tensor(rows["features"][ix], dtype=torch.float32, device=self.device).detach()

    def _semantic_loss(self, image, arrays, slicer, case_name, student_view):
        if self.stage != "B1":
            return image.sum() * 0.0, image.sum() * 0.0
        # Keep the channelwise native mask-head contribution: D5 pre-head
        # visual features multiplied by the projected prompt query. Its channel
        # sum is the decoder's native final einsum logit.
        source_model = self.runtime.model.source_model
        with self._autocast():
            _, diagnostics = checkpoint(
                lambda image, embedding: source_model(image, embedding, return_features=True),
                student_view.image, self.prompt_embeddings[0], use_reentrant=False,
            )
            projected_query = source_model.project_to_decoder_channels[0](diagnostics["mask_embedding"])
        features = student_view.align(diagnostics["d5_pre_head"][:, 0].float())
        projected_query = projected_query[:, 0].float()
        pos_mask = self._mask_patch(arrays, "reliable_fg", slicer)
        fp_mask = self._mask_patch(arrays, "fp", slicer)
        def pooled(mask):
            m = F.adaptive_max_pool3d(mask.float(), features.shape[-3:]) > 0
            if not bool(m.any()): return None
            visual = F.normalize(masked_channel_mean(features, m), dim=0)
            return F.normalize(visual * F.normalize(projected_query[0], dim=0), dim=0)
        q_pos, q_neg = pooled(pos_mask), pooled(fp_mask)
        pos_ref = self._select_references("positive", case_name)
        neg_ref = self._select_references("negative", case_name)
        zero = features.sum() * 0.0
        terms = []
        if q_pos is not None and pos_ref is not None:
            positive_cosine = F.cosine_similarity(pos_ref, q_pos[None], dim=1)
            terms.append(F.relu(.5 - positive_cosine).mean())
        if q_neg is not None and neg_ref is not None:
            negative_cosine = F.cosine_similarity(neg_ref, q_neg[None], dim=1)
            terms.append(F.relu(negative_cosine - .2).mean())
        semantic = torch.stack(terms).mean() if terms else zero
        # Matched control uses BCE at the same positive/negative regions and never loads references.
        control = zero
        return semantic, control

    def _backward_paired_auxiliary(self, case, volume, slicers, normalization_count: int):
        """Backprop one fixed raw-cache region without touching the main image branch."""
        if self.paired_cache is None:
            return None
        visit = int(self.paired_visit_counts.get(case.name, 0))
        sample = self.paired_cache.select(case.name, visit)
        if sample is None:
            return None
        self.paired_visit_counts[case.name] = visit + 1
        expected = tuple((int(axis.start), int(axis.stop)) for axis in
                         (slice(*bounds) for bounds in sample.window))
        selected_slicer = next((slicer for slicer in slicers
                                if tuple((int(axis.start), int(axis.stop)) for axis in slicer) == expected), None)
        if selected_slicer is None:
            raise ValueError(f"Cached pair window is not in the training grid for {case.name}: {expected}")
        x1 = self._patch(volume, selected_slicer)
        x0 = torch.from_numpy(np.ascontiguousarray(sample.x0)).to(self.device)[None, None]
        if tuple(x0.shape[-3:]) != tuple(x1.shape[-3:]):
            raise ValueError(f"Cached x0 shape differs from the raw training window for {case.name}")
        core_numpy = np.ascontiguousarray(sample.core)
        core = torch.from_numpy(core_numpy).to(self.device).bool().reshape(-1)
        if not bool(core.any()):
            raise ValueError(f"Cached paired core is empty for {case.name}")
        if not np.isfinite(float(sample.alpha)) or not 0.0 < float(sample.alpha) < 1.0:
            raise ValueError(f"Cached alpha is invalid for {case.name}")
        prompt_ids = tuple(int(index) for index in sample.prompt_indices)
        if not prompt_ids or 0 not in prompt_ids:
            raise ValueError(f"Cached pair does not include the main prompt for {case.name}")
        near_selection = (self.near_weak_cache.selection(case.name, sample.sample_id, prompt_ids)
                          if self.near_weak_cache is not None else {})
        raw_s1 = torch.as_tensor([sample.raw_s1[index] for index in prompt_ids],
                                 dtype=torch.float32, device=self.device)
        raw_s0 = torch.as_tensor([sample.raw_s0[index] for index in prompt_ids],
                                 dtype=torch.float32, device=self.device)
        selected_alphas = [near_selection[index]["alpha"] if self.night_variant == "DWI_Near"
                           else float(sample.alpha) for index in prompt_ids]
        selected_scores = [near_selection[index]["score"] if self.night_variant == "DWI_Near"
                           else float(sample.raw_sa[index]) for index in prompt_ids]
        raw_sa = torch.as_tensor(selected_scores,
                                 dtype=torch.float32, device=self.device)
        targets = torch.from_numpy(np.ascontiguousarray(sample.raw_target)).to(self.device).float()
        if targets.shape != (len(prompt_ids), int(core.sum())):
            raise ValueError(f"Cached raw soft target shape differs from core for {case.name}")
        if self.night_variant in DWI_DUAL_LORA_GROUPS:
            self._configure_dual_lora_route("low", paired=True)
        self.model.clear_forward_context()
        self.model.train()
        rec_values, pair_values, control_values, weak_values = [], [], [], []
        pair_details = []
        for prompt_slot, prompt_index in enumerate(prompt_ids):
            embedding = self.prompt_embeddings[prompt_index]
            xa = x0 + float(selected_alphas[prompt_slot]) * (x1 - x0)
            with self._autocast():
                weak_logits = checkpoint(self.model, xa, embedding, use_reentrant=False).float()[0, 0].reshape(-1)[core]
            target = targets[prompt_slot]
            rec = weak_image_recovery_loss(weak_logits[None], target[None])
            if self.night_variant in {"DWI_P", "DWI_Anchor", "DWI_Near"} | DWI_DUAL_LORA_GROUPS:
                with self._autocast():
                    control_logits = checkpoint(self.model, x0, embedding, use_reentrant=False).float()[0, 0].reshape(-1)[core]
                if self.night_variant == "DWI_Near":
                    pair_value, detail = dwi_variant_pair_component(
                        self.night_variant, weak_logits[None], control_logits[None],
                        raw_s1[prompt_slot:prompt_slot + 1], raw_s0[prompt_slot:prompt_slot + 1],
                        raw_sa[prompt_slot:prompt_slot + 1],
                    )
                elif self.night_variant == "DWI_Anchor":
                    pair_value, detail = dwi_variant_pair_component(
                        self.night_variant, weak_logits[None], control_logits[None],
                        raw_s1[prompt_slot:prompt_slot + 1], raw_s0[prompt_slot:prompt_slot + 1],
                        raw_sa[prompt_slot:prompt_slot + 1],
                    )
                else:
                    pair_value, detail = same_location_pair_loss(
                        weak_logits[None], control_logits[None], raw_s1[prompt_slot:prompt_slot + 1],
                        raw_s0[prompt_slot:prompt_slot + 1], raw_sa[prompt_slot:prompt_slot + 1],
                    )
                pair_values.append(pair_value.detach())
                pair_details.append(detail)
            else:
                with torch.no_grad(), self._autocast():
                    control_logits = self.model(x0, embedding).float()[0, 0].reshape(-1)[core]
            total = rec if self.night_variant == "DWI_R" else rec + pair_value
            self.scaler.scale(total * float(normalization_count) / len(prompt_ids)).backward()
            rec_values.append(rec.detach())
            control_values.append(control_logits.detach().float().mean())
            weak_values.append(weak_logits.detach().float().mean())
            self.student_prompt_forwards += 2
        result = {
            "sample_id": int(sample.sample_id), "region_id": int(sample.metadata["region_id"]),
            "window_index": int(sample.metadata["window_index"]),
            "prompt_indices": list(prompt_ids), "alpha": float(sample.alpha),
            "alpha_by_prompt": [float(value) for value in selected_alphas],
            "core_voxels": int(core.sum()),
            "loss_rec": float(torch.stack(rec_values).mean()),
            "loss_pair": float(torch.stack(pair_values).mean()) if pair_values else 0.0,
            "student_xa_mean_logit": float(torch.stack(weak_values).mean()),
            "student_x0_mean_logit": float(torch.stack(control_values).mean()),
            "raw_s1": [float(sample.raw_s1[index]) for index in prompt_ids],
            "raw_s0": [float(sample.raw_s0[index]) for index in prompt_ids],
            "raw_sa": [float(value) for value in selected_scores],
            "margin_by_prompt": ([float(near_selection[index]["margin"]) for index in prompt_ids]
                                 if self.night_variant == "DWI_Near" else
                                 [0.5 * (float(sample.raw_s1[index]) - float(sample.raw_sa[index]))
                                  for index in prompt_ids]),
            "pair_terms": pair_details,
            "loss_total": float(torch.stack(rec_values).mean() + (torch.stack(pair_values).mean() if pair_values else 0.0)),
        }
        if not np.isfinite(result["loss_total"]):
            raise FloatingPointError(f"Non-finite same-location auxiliary loss in {case.name}")
        return result

    def _backward_feature_auxiliary(self, case, volume, slicers, normalization_count: int,
                                    before_snapshot: dict[str, torch.Tensor],
                                    reference_main_gradient_norm: float | None,
                                    *, selected_window_index: int | None = None):
        """Apply one fixed feature-guided low-case window through Recovery LoRA only."""
        if self.feature_cache is None:
            return None
        arrays = self.feature_cache.arrays(case.name)
        metadata = self.feature_cache.metadata(case.name)
        if str(arrays.get("assigned_branch", metadata.get("route", "low"))) != "low":
            return None
        if reference_main_gradient_norm is None or reference_main_gradient_norm <= 0:
            return {"skipped": "no_nonempty_low_main_gradient_reference",
                    "reference_main_gradient_norm": reference_main_gradient_norm}
        candidate_rows = self._feature_candidate_windows(case, slicers)
        candidates = [row[0] for row in candidate_rows]
        if not candidates:
            return {"skipped": "no_confident_feature_region",
                    "reference_main_gradient_norm": reference_main_gradient_norm}
        visit = int(self.feature_visit_counts.get(case.name, 0))
        index = (candidates[visit % len(candidates)] if selected_window_index is None
                 else int(selected_window_index))
        if index not in candidates:
            raise ValueError("Selected feature auxiliary window no longer has a candidate")
        self.feature_visit_counts[case.name] = visit + 1
        slicer = slicers[index]
        _selected, positive, negative = next(row for row in candidate_rows if row[0] == index)
        positive_target = self._feature_patch(case, slicer, "positive_confidence").float()
        negative_target = 1.0 - self._feature_patch(case, slicer, "negative_confidence").float()
        image = self._patch(volume, slicer)
        self.model.train()
        # The Base route remains active for the matching Split function, while
        # only Recovery parameters receive this new auxiliary gradient.
        configure_lora_route(self.model, enabled=("base", "recovery"), trainable=("recovery",))
        prompt_details = []
        try:
            prompt_count = len(self.prompt_embeddings)
            for embedding in self.prompt_embeddings:
                self.model.clear_forward_context()
                with self._autocast():
                    logits = checkpoint(self.model, image, embedding, use_reentrant=False).float()
                loss, details = feature_region_loss(
                    logits, positive, negative, positive_target, negative_target,
                )
                prompt_details.append(details)
                if details["active"]:
                    self.scaler.scale(
                        loss * float(max(normalization_count, 1)) / prompt_count
                    ).backward()
            active_details = [detail for detail in prompt_details if detail["active"]]
            if not active_details:
                return {"skipped": "empty_feature_loss", **details}
        finally:
            self._configure_dual_lora_route("low", paired=True)
        self.student_prompt_forwards += prompt_count
        after_snapshot = self._dual_lora_gradient_snapshot()
        divisor = float(self.scaler.get_scale()) * max(int(normalization_count), 1)
        delta_norms = self._dual_lora_gradient_delta_norms(
            before_snapshot, after_snapshot, divisor=divisor,
        )
        raw_norm = float(delta_norms["recovery"])
        fraction = float(self.config["dwi_feature"].get("max_gradient_fraction", 0.10))
        if not np.isfinite(fraction) or fraction <= 0 or fraction > 1:
            raise ValueError("Feature gradient fraction must be in (0, 1]")
        target_norm = float(reference_main_gradient_norm) * fraction
        multiplier = min(1.0, target_norm / max(raw_norm, 1e-12))
        if multiplier < 1.0:
            named = dict(self.model.named_parameters())
            for name, current in after_snapshot.items():
                if ".recovery_lora_" not in name:
                    continue
                parameter = named[name]
                previous = before_snapshot.get(name)
                previous_device = (torch.zeros_like(parameter.grad, dtype=torch.float32)
                                   if previous is None else previous.to(parameter.grad.device))
                parameter.grad.copy_((previous_device + (parameter.grad.detach().float() - previous_device) * multiplier)
                                     .to(dtype=parameter.grad.dtype))
        details = dict(active_details[-1])
        for key in ("loss", "positive_loss", "negative_loss"):
            values = [float(detail[key]) for detail in active_details if detail.get(key) is not None]
            details[key] = float(np.mean(values)) if values else None
        details.update({"window_index": int(index), "visit_index": visit,
                        "prompt_count": int(prompt_count),
                        "prompt_losses": [detail["loss"] for detail in prompt_details],
                        "raw_feature_gradient_norm": raw_norm,
                        "weighted_feature_gradient_norm": raw_norm * multiplier,
                        "reference_nonempty_low_main_gradient_norm": float(reference_main_gradient_norm),
                        "max_gradient_fraction": fraction, "gradient_multiplier": float(multiplier),
                        "feature_parameter_route": "Recovery-only"})
        return details

    def _backward_empty_insert_auxiliary(self, case, volume, slicers, normalization_count: int):
        """Backprop the fixed two-location objective on an initially empty Train case."""
        if self.empty_insert_cache is None:
            return None
        sample = self.empty_insert_cache.sample(case.name)
        if sample is None:
            return None
        visit = int(self.empty_insert_visit_counts.get(case.name, 0))
        self.empty_insert_visit_counts[case.name] = visit + 1
        selected_slicer = next((slicer for slicer in slicers
                                if tuple((int(axis.start), int(axis.stop)) for axis in slicer) == sample.window), None)
        if selected_slicer is None:
            raise ValueError(f"Cached insert window is outside the current training grid: {case.name}")
        base = self._patch(volume, selected_slicer)
        patch_shape = tuple(int(value) for value in base.shape[-3:])
        residual = torch.from_numpy(np.ascontiguousarray(sample.residual)).to(self.device)[None, None]
        footprint = np.asarray(sample.footprint, dtype=bool)
        core_crop = np.asarray(sample.core, dtype=bool)
        if residual.shape[-3:] != footprint.shape or footprint.shape != core_crop.shape:
            raise ValueError(f"Cached insert residual/core geometry differs for {case.name}")
        def placement(origin):
            origin = tuple(int(value) for value in origin)
            slices = tuple(slice(origin[axis], origin[axis] + residual.shape[-3 + axis])
                           for axis in range(3))
            if any(axis.start < 0 or axis.stop > patch_shape[index]
                   for index, axis in enumerate(slices)):
                raise ValueError(f"Cached insert extends outside its window for {case.name}")
            footprint_full = np.zeros(patch_shape, dtype=bool)
            core_full = np.zeros(patch_shape, dtype=bool)
            footprint_full[slices], core_full[slices] = footprint, core_crop
            image = base.clone()
            image[(slice(None), slice(None), *slices)] = (
                image[(slice(None), slice(None), *slices)] + float(sample.alpha) * residual
            )
            return image, torch.from_numpy(footprint_full).to(self.device).reshape(-1), \
                torch.from_numpy(core_full).to(self.device).bool().reshape(-1)
        weak_a, footprint_a, core_a = placement(sample.origin_a)
        weak_b, footprint_b, core_b = placement(sample.origin_b)
        if bool((footprint_a & footprint_b).any()) or not bool(core_a.any()) or not bool(core_b.any()):
            raise ValueError(f"Cached insert locations overlap or have an empty core: {case.name}")
        prompt_ids = tuple(int(index) for index in sample.prompt_indices)
        if not prompt_ids or 0 not in prompt_ids:
            raise ValueError(f"Cached insert pair omitted the fixed main prompt: {case.name}")
        if sample.target_a.shape != (len(prompt_ids), int(core_a.sum())) or \
                sample.target_b.shape != (len(prompt_ids), int(core_b.sum())):
            raise ValueError(f"Cached insert soft targets differ from translated cores: {case.name}")
        if self.night_variant in DWI_DUAL_LORA_GROUPS:
            self._configure_dual_lora_route("low", paired=True)
        self.model.clear_forward_context()
        self.model.train()
        rows = []
        for prompt_slot, prompt_index in enumerate(prompt_ids):
            embedding = self.prompt_embeddings[prompt_index]
            with self._autocast():
                logits_a = checkpoint(self.model, weak_a, embedding, use_reentrant=False).float()[0, 0].reshape(-1)
                logits_b = checkpoint(self.model, weak_b, embedding, use_reentrant=False).float()[0, 0].reshape(-1)
            if self.night_variant == "DWI_Split_Insert":
                with self._autocast():
                    control_logits = checkpoint(self.model, base, embedding, use_reentrant=False).float()[0, 0].reshape(-1)
                control_a, control_b = control_logits[core_a], control_logits[core_b]
                raw_control_a, raw_control_b = sample.raw_zero_a[prompt_slot], sample.raw_zero_b[prompt_slot]
            elif self.night_variant == "DWI_Split_Swap":
                control_a, control_b = logits_b[core_a], logits_a[core_b]
                raw_control_a, raw_control_b = sample.raw_cross_a[prompt_slot], sample.raw_cross_b[prompt_slot]
            else:
                raise ValueError(f"Insert objective was requested for {self.night_variant}")
            weak_core_a, weak_core_b = logits_a[core_a], logits_b[core_b]
            target_a = torch.from_numpy(np.ascontiguousarray(sample.target_a[prompt_slot])).to(self.device)
            target_b = torch.from_numpy(np.ascontiguousarray(sample.target_b[prompt_slot])).to(self.device)
            margin_a = 0.5 * (sample.raw_strong_a[prompt_slot] - sample.raw_weak_a[prompt_slot])
            margin_b = 0.5 * (sample.raw_strong_b[prompt_slot] - sample.raw_weak_b[prompt_slot])
            loss_a, detail_a = empty_insert_position_loss(
                weak_core_a, control_a, target_a, sample.raw_weak_a[prompt_slot],
                raw_control_a, margin_a,
            )
            loss_b, detail_b = empty_insert_position_loss(
                weak_core_b, control_b, target_b, sample.raw_weak_b[prompt_slot],
                raw_control_b, margin_b,
            )
            prompt_loss = 0.5 * (loss_a + loss_b)
            self.scaler.scale(prompt_loss * float(normalization_count) / len(prompt_ids)).backward()
            rows.append({"prompt_index": prompt_index,
                         "loss_a": float(loss_a.detach()), "loss_b": float(loss_b.detach()),
                         "terms_a": detail_a, "terms_b": detail_b})
            self.student_prompt_forwards += 3 if self.night_variant == "DWI_Split_Insert" else 2
        result = {"sample_id": int(sample.sample_id), "visit_index": visit,
                  "window_index": int(sample.metadata["window_index"]),
                  "donor_case_id": sample.metadata["donor_case_id"],
                  "donor_sample_id": int(sample.metadata["donor_sample_id"]),
                  "origin_a": list(sample.origin_a), "origin_b": list(sample.origin_b),
                  "prompt_indices": list(prompt_ids), "alpha": float(sample.alpha),
                  "core_voxels_each": int(core_a.sum()),
                  "edit_voxels_each": int(footprint_a.sum()),
                  "control_policy": "y0_at_both_positions" if self.night_variant == "DWI_Split_Insert"
                                   else "opposite_weak_image_at_current_core",
                  "loss": float(np.mean([0.5 * (row["loss_a"] + row["loss_b"]) for row in rows])),
                  "prompts": rows}
        if not np.isfinite(result["loss"]):
            raise FloatingPointError(f"Non-finite empty-insert objective for {case.name}")
        return result

    def _dual_lora_gradient_snapshot(self) -> dict[str, torch.Tensor]:
        snapshot = {}
        for name, parameter in self.model.named_parameters():
            if ".lora_" not in name and ".recovery_lora_" not in name:
                continue
            if parameter.grad is not None:
                snapshot[name] = parameter.grad.detach().float().clone()
        return snapshot

    def _dual_lora_gradient_delta_norms(self, left: dict[str, torch.Tensor],
                                        right: dict[str, torch.Tensor],
                                        *, divisor: float) -> dict[str, float]:
        squares = {"base": 0.0, "recovery": 0.0}
        names = set(left) | set(right)
        for name in names:
            component = "recovery" if ".recovery_lora_" in name else "base"
            reference = left.get(name)
            current = right.get(name)
            if reference is None:
                delta = current
            elif current is None:
                delta = -reference
            else:
                delta = current - reference
            squares[component] += float(delta.square().sum().cpu())
        scale = max(float(divisor), 1e-12)
        return {component: float(np.sqrt(value) / scale) for component, value in squares.items()}

    def train_iteration(self, case, partner):
        volume, slicers = self.store.sliding_window(case, self.tile_step_size)
        partner_volume, partner_slicers = self.store.sliding_window(partner, self.tile_step_size)
        arrays = self._cache(case)
        if self.night_variant in DWI_DUAL_LORA_GROUPS:
            assigned = str(arrays.get("assigned_branch", "low"))
            if self.route_by_case and self.route_by_case.get(case.name) != assigned:
                raise ValueError(f"Frozen route cache mismatch for {case.name}")
            self._configure_dual_lora_route(assigned)
        self.optimizer.zero_grad(set_to_none=True)
        feature_auxiliary_window = (
            self._selected_feature_window(case, slicers)
            if self.night_variant in DWI_FEATURE_GROUPS else None
        )
        effective = skipped = low_voxels = candidate_only_patches = 0
        reliable_supervision_voxels = reliable_fg_supervision_voxels = reliable_bg_supervision_voxels = 0
        low_fg_candidate_voxels = low_bg_candidate_voxels = 0
        reliable_background_only_patches = 0
        feature_conflict_candidate_voxels = 0
        feature_conflict_removed_voxels = 0
        feature_conflict_n1_loss_delta = 0.0
        feature_conflict_changed_patches = 0
        candidate_windows = standard_candidate_windows = auxiliary_only_candidate_windows = 0
        region_supervision_calls = style_forward_count = 0
        cross_prompt_supported_voxels = 0
        relocation_mode_counts = {"none": 0, "inward": 0, "outward": 0, "nonuniform": 0}
        relocation_contour_voxels = 0
        relocation_gate_sum = 0.0
        relocation_displacement_sum_mm = 0.0
        relocation_valid_gate_sum = relocation_contour_gate_sum = relocation_contour_displacement_sum = 0.0
        relocation_valid_voxels = relocation_safe_voxels = relocation_contour_safe_voxels = 0
        natural_overlap_references = []
        natural_overlap_pairs = 0
        natural_overlap_voxels = 0
        natural_overlap_loss_sum = 0.0
        prompt_consensus_high_scale_sum = 0.0
        prompt_consensus_low_scale_sum = 0.0
        prompt_consensus_scale_count = 0
        prompt_consensus_weight_sum = 0.0
        prompt_consensus_weight_count = 0
        spatial_weight_sum = 0.0
        spatial_weight_count = 0
        spatial_unstable_voxels = 0
        spatial_valid_voxels = 0
        dynamic_class_scale_sums = {"foreground": 0.0, "background": 0.0}
        dynamic_class_agreement_sums = {"foreground": 0.0, "background": 0.0}
        dynamic_class_agreement_counts = {"foreground": 0, "background": 0}
        dynamic_certainty_sums = {"foreground": 0.0, "background": 0.0}
        dynamic_support_voxels = {"foreground": 0, "background": 0}
        dynamic_loss_sums = {
            "high_foreground": 0.0, "high_background": 0.0,
            "low_fn": 0.0, "low_fp": 0.0,
        }
        dynamic_gradient_squares = {"foreground": 0.0, "background": 0.0}
        dynamic_gradient_counts = {"foreground": 0, "background": 0}
        dynamic_patch_count = 0
        sums = {k: 0.0 for k in ("total", "high", "low", "style", "natural_overlap")}
        gate_stage_sums = {}
        gate_stage_counts = {}
        last_grad_scale = None
        threshold = float(self.config["method"].get("probability_threshold", .5))
        minimum = int(self.config["method"].get("min_pseudo_foreground_voxels", 8))
        style_details = None
        style_volume = None
        if self.night_variant in {"C0_global_style_consistency", "C1_protected_context"}:
            style_volume, style_voxels, style_details = self._style_intervention(case, volume, arrays)
        else:
            style_voxels = 0
        for index, slicer in enumerate(slicers):
            if self.progress_callback is not None:
                self.progress_callback({"phase": "training", "step": self.current_training_step + 1,
                                        "case_id": case.name, "patch_index": index,
                                        "patch_count": len(slicers),
                                        "successful_updates": self.successful_steps})
            image = self._patch(volume, slicer)
            self._set_gate_context(arrays, slicer, str(arrays.get("assigned_branch", "low")))
            if self.night_variant in BOUNDARY_RELOCATION_VARIANTS:
                target, stable_support, contour_support, stable_fg_support, stable_bg_support, valid_support = (
                    self._boundary_training_targets(arrays, slicer)
                )
                if not bool(stable_support.any()):
                    skipped += 1
                    continue
            else:
                target = self._teacher_target(image)
            prompt_consensus_weight = self.last_prompt_consensus_weight
            reliable = self._mask_patch(arrays, "reliable", slicer)
            reliable_fg = self._mask_patch(arrays, "reliable_fg", slicer)
            reliable_bg = self._mask_patch(arrays, "reliable_bg", slicer)
            fn = self._mask_patch(arrays, "fn", slicer)
            fp = self._mask_patch(arrays, "fp", slicer)
            valid_patch = self._mask_patch(arrays, "valid", slicer) > 0
            reliable = (reliable > 0) & valid_patch
            reliable_fg = (reliable_fg > 0) & valid_patch
            reliable_bg = (reliable_bg > 0) & valid_patch
            fn = (fn > 0) & valid_patch
            fp = (fp > 0) & valid_patch
            if self.night_variant in SINGLE_DICE_VARIANTS:
                frozen_prompts = self._prompt_patch(arrays, slicer)
                original_prediction = self._roi_view_patch(arrays, "original_prediction", slicer)
                valid_patch = self._mask_patch(arrays, "valid", slicer) > 0
                standard_foreground = original_prediction >= threshold
                auxiliary_votes = (frozen_prompts[:, 1:] >= threshold).sum(dim=1, keepdim=True) >= 2
                candidate = valid_patch & (standard_foreground | auxiliary_votes)
                standard_supported = bool((valid_patch & standard_foreground).any())
                auxiliary_supported = bool((valid_patch & auxiliary_votes).any())
                if not bool(candidate.any()):
                    skipped += 1
                    continue
                candidate_windows += 1
                standard_candidate_windows += int(standard_supported)
                auxiliary_only_candidate_windows += int(auxiliary_supported and not standard_supported)
            reliable_before_feature_conflict = reliable
            reliable, fn, fp, reliable_bg, conflict_details = self.training_region_masks(
                case, arrays, slicer, reliable, fn, fp, reliable_bg, target,
                feature_auxiliary_window=(index == feature_auxiliary_window),
                feature_auxiliary_window_index=feature_auxiliary_window,
                threshold=threshold,
            )
            if conflict_details is not None:
                feature_conflict_candidate_voxels += conflict_details["positive_candidate_voxels"]
                feature_conflict_removed_voxels += conflict_details["reliable_background_removed"]
                feature_conflict_changed_patches += int(conflict_details["changed_n1_background"])
            high_foreground_valid = (
                int((target >= threshold).sum()) >= minimum and
                int((reliable_fg & (target >= threshold)).sum()) >= minimum
            )
            reliable_background_count = int((reliable_bg > 0).sum())
            cross_low_fg, cross_low_bg = fn, fp
            if self.night_variant in {"P0_cross_prompt_uniform", "P1_cross_prompt_hierarchical"}:
                peer_values = self.last_cross_prompt_values
                peer_fg = (peer_values >= 0.5).sum(dim=1, keepdim=True) >= 2
                peer_bg = (peer_values < 0.5).sum(dim=1, keepdim=True) >= 2
                cross_low_fg, cross_low_bg = fn & peer_fg, fp & peer_bg
                cross_prompt_supported_voxels += int((cross_low_fg | cross_low_bg).sum())
            region_patch = None
            region_u = None
            supported_ids = ()
            if self.night_variant in {"O0_region_pixel", "O1_region_hierarchical"}:
                region_patch = self._int_patch(arrays, "region_ids", slicer)
                region_u = self._mask_patch(arrays, "valid", slicer) & ~reliable
                supported_ids = arrays["supported_region_ids"]
                candidate_valid = any(bool(((region_patch == int(region_id)) & region_u).any())
                                      for region_id in supported_ids)
            elif self.night_variant in {"P0_cross_prompt_uniform", "P1_cross_prompt_hierarchical"}:
                candidate_valid = bool((cross_low_fg | cross_low_bg).any())
            else:
                candidate_valid = bool((fn | fp).any())
            high_valid, joint_patch_valid = pair_joint_patch_valid(
                self.night_variant, high_foreground_valid, reliable_background_count,
                minimum, candidate_valid,
            )
            consensus = None
            high_reliability_weight = reliable.float()
            if prompt_consensus_weight is not None:
                consensus = prompt_consensus_weight.to(device=target.device, dtype=torch.float32)
                consensus = consensus.clamp(self.whole_liver_prompt_reliability_floor, 1.0)
                if tuple(consensus.shape[-3:]) != tuple(target.shape[-3:]):
                    raise ValueError("Prompt-consensus reliability geometry differs from teacher target")
                high_reliability_weight = high_reliability_weight * consensus
            spatial_weight = None
            if self.whole_liver_spatial_consistency:
                image_views = self._roi_view_patch(arrays, "image_views", slicer).float()
                spatial_weight = whole_liver_spatial_consistency_weight(image_views, target)
                if spatial_weight.shape != target.shape:
                    raise ValueError("Spatial consistency geometry differs from teacher target")
                spatial_weight = spatial_weight * valid_patch.float()
                valid_count = int(valid_patch.sum())
                if valid_count:
                    spatial_weight_sum += float(spatial_weight[valid_patch].mean().detach())
                    spatial_weight_count += 1
                    spatial_unstable_voxels += int(((spatial_weight < 0.5) & valid_patch).sum())
                    spatial_valid_voxels += valid_count
                high_reliability_weight = high_reliability_weight * spatial_weight
            dynamic_voxel_weight = spatial_weight if consensus is None else consensus
            if spatial_weight is not None and consensus is not None:
                dynamic_voxel_weight = consensus * spatial_weight
            if self.night_variant not in SINGLE_DICE_VARIANTS and (
                (self.stage == "W" and not high_valid) or
                (self.stage != "W" and not joint_patch_valid)
            ):
                skipped += 1; continue
            partner_slicer = partner_slicers[index % len(partner_slicers)]
            partner_image = self._patch(partner_volume, partner_slicer)
            relocation_mode = None
            if self.night_variant in BOUNDARY_RELOCATION_VARIANTS:
                relocation_mode = ("none", "inward", "outward", "nonuniform")[(self.current_training_step + index) % 4]
                spacing_tensor = torch.as_tensor(arrays["spacing"], dtype=torch.float32,
                                                 device=self.device).reshape(1, 3)
                perturbation = synthetic_boundary_displacement_mm(
                    target, stable_fg_support, stable_bg_support, spacing_tensor,
                    relocation_mode,
                )
                student_view = SimpleNamespace(image=image, align_model_output=lambda value: value)
                self._set_gate_context(
                    arrays, slicer, str(arrays.get("assigned_branch", "low")),
                    relocation_perturbation_mm=perturbation,
                )
            else:
                student_view = self._base_view(image, partner_image, case.name, index)
                self._set_gate_context(
                    arrays, slicer, str(arrays.get("assigned_branch", "low")),
                    align=student_view.align_model_output,
                )
            self.model.train()
            probability, log_p, log_1mp = self._student_mix(
                student_view.image, student_view.align_model_output
            )
            for gate_stat in self.model._forward_context.get("gate_stats", []):
                stage_name = str(gate_stat["stage"])
                current = gate_stage_sums.setdefault(stage_name, {"mean": 0.0, "coverage": 0.0, "change": 0.0})
                for metric_name in current:
                    current[metric_name] += float(gate_stat[metric_name])
                gate_stage_counts[stage_name] = gate_stage_counts.get(stage_name, 0) + 1
            bce_element = -target * log_p - (1 - target) * log_1mp
            if self.night_variant in BOUNDARY_RELOCATION_VARIANTS:
                boundary_diagnostics = self.model._forward_context.get("boundary_diagnostics")
                if not isinstance(boundary_diagnostics, dict):
                    raise RuntimeError("boundary relocation forward omitted its diagnostics")
                total_loss, components = boundary_relocation_loss(
                    boundary_diagnostics["output_logits"],
                    boundary_diagnostics["base_logits"],
                    target,
                    stable_support,
                    contour_support,
                    valid_support,
                    relocation_mode,
                )
                high_loss = total_loss
                low_loss = probability.sum() * 0.0
                relocation_mode_counts[relocation_mode] += 1
                relocation_contour_voxels += int(contour_support.sum())
                relocation_gate_sum += float(boundary_diagnostics["gate"].detach().mean())
                relocation_displacement_sum_mm += float(
                    torch.linalg.vector_norm(
                        boundary_diagnostics["displacement_mm"].detach().float(), dim=1
                    ).mean()
                )
                if boundary_diagnostics.get("conditioned_perturbation_mm") is not None:
                    sums["conditioning_mm"] = sums.get("conditioning_mm", 0.0) + float(
                        torch.linalg.vector_norm(
                            boundary_diagnostics["conditioned_perturbation_mm"].detach().float(), dim=1
                        ).mean()
                    )
                safe_support = (valid_support > 0) & boundary_diagnostics["safe_sampling_mask"].bool()
                contour_safe = contour_support.bool() & safe_support
                relocation_valid_voxels += int((valid_support > 0).sum())
                relocation_safe_voxels += int(safe_support.sum())
                relocation_contour_safe_voxels += int(contour_safe.sum())
                gate_value = boundary_diagnostics["gate"].detach().float()
                displacement_value = torch.linalg.vector_norm(
                    boundary_diagnostics["displacement_mm"].detach().float(), dim=1, keepdim=True
                )
                relocation_valid_gate_sum += float(gate_value[safe_support].sum())
                relocation_contour_gate_sum += float(gate_value[contour_safe].sum())
                relocation_contour_displacement_sum += float(displacement_value[contour_safe].sum())
                sums["supervised"] = sums.get("supervised", 0.0) + float(components["supervised"])
                sums["preserve"] = sums.get("preserve", 0.0) + float(components["preserve"])
                sums["neutral"] = sums.get("neutral", 0.0) + float(components["neutral"])
            elif self.night_variant in SINGLE_DICE_VARIANTS:
                uncertainty = self._float_patch(arrays, "uncertainty", slicer)
                valid_weight = self._mask_patch(arrays, "valid", slicer).float()
                total_loss, components = single_student_loss(
                    (log_p - log_1mp).float(),
                    target, uncertainty, valid_weight, variant=self.night_variant,
                )
                if not bool(components["weight_sum"].detach() > 0):
                    skipped += 1
                    continue
                high_loss = total_loss
                low_loss = probability.sum() * 0.0
                sums["bce"] = sums.get("bce", 0.0) + float(components["bce"].detach())
                sums["dice"] = sums.get("dice", 0.0) + float(components["dice"].detach())
            elif self.stage == "W":
                high_bce = _balanced_elementwise_bce(bce_element, target, high_reliability_weight, threshold)
                high_dice = masked_soft_dice_loss(probability, target, high_reliability_weight)
                high_loss = high_bce + high_dice if high_valid else probability.sum() * 0.0
                low_loss = probability.sum() * 0.0
            else:
                losses = compute_refreshed_patch_losses(
                    "N1", probability, target, high_reliability_weight, cross_low_fg, cross_low_bg, high_valid, threshold,
                    1.0, 1.0, mixture_log_p=log_p, mixture_log_1mp=log_1mp,
                    allow_low_without_high=True,
                    low_voxel_weight=consensus,
                )
                if (conflict_details is not None and
                        conflict_details["reliable_background_removed"] > 0):
                    before_losses = compute_refreshed_patch_losses(
                        "N1", probability, target, reliable_before_feature_conflict,
                        cross_low_fg, cross_low_bg, high_valid, threshold, 1.0, 1.0,
                        mixture_log_p=log_p, mixture_log_1mp=log_1mp,
                        allow_low_without_high=True,
                        low_voxel_weight=consensus,
                    )
                    feature_conflict_n1_loss_delta += float(
                        (before_losses["loss_high"] - losses["loss_high"]).detach()
                    )
                high_loss = losses["loss_high"]
                if self.night_variant == "I1_interval":
                    q = float(self.quality_q_by_case.get(case.name, 0.0))
                    reliability_foreground = self._float_patch(
                        arrays, "reliability_foreground", slicer
                    )
                    reliability_background = self._float_patch(
                        arrays, "reliability_background", slicer
                    )
                    low_loss = interval_candidate_loss(
                        probability, self._prompt_patch(arrays, slicer),
                        reliability_foreground, reliability_background,
                        fn, fp, q, log_probability=log_p, log_complement=log_1mp,
                    )
                elif self.night_variant in {"O0_region_pixel", "O1_region_hierarchical"}:
                    frozen = self._views_patch(arrays, "frozen_views", slicer)[0]  # [14, D, H, W]
                    q = float(self.quality_q_by_case.get(case.name, 0.0))
                    slack = 0.1 if self.night_variant == "O0_region_pixel" else 0.1 + 0.4 * (1.0 - q)
                    region_terms = []
                    for region_id in supported_ids:
                        mask = (region_patch == int(region_id)) & region_u
                        if bool(mask.any()):
                            region_supervision_calls += 1
                            region_terms.append(region_frontier_loss(
                                probability, frozen, region_patch == int(region_id),
                                region_u, slack=slack,
                            ))
                    low_loss = torch.stack(region_terms).mean() if region_terms else probability.sum() * 0.0
                else:
                    low_loss = losses["loss_low"]
                if self.whole_liver_dynamic_supervision:
                    high_fg_support = reliable & reliable_fg
                    high_bg_support = reliable & reliable_bg
                    dynamic = whole_liver_dynamic_directional_weights(
                        probability, target, high_fg_support, high_bg_support,
                        minimum_scale=0.5, maximum_scale=1.5,
                    )
                    fg_scale = float(dynamic["foreground_scale"])
                    bg_scale = float(dynamic["background_scale"])
                    certainty = dynamic["certainty"]
                    zero_component = probability.sum() * 0.0
                    high_fg_component = high_bg_component = zero_component
                    low_fn_component = low_fp_component = zero_component
                    if bool(losses["use_high"]):
                        _high_bce, high_fg_component, high_bg_component = whole_liver_directional_bce(
                            bce_element, high_fg_support, high_bg_support, certainty,
                            fg_scale, bg_scale, reliability_weight=dynamic_voxel_weight,
                        )
                        high_dice = masked_soft_dice_loss(
                            probability, target, high_reliability_weight * certainty,
                        )
                        high_fg_component = high_fg_component + fg_scale * high_dice
                        high_loss = high_fg_component + high_bg_component
                    else:
                        high_loss = zero_component
                    low_element = (
                        cross_low_fg.float() * (-log_p)
                        + cross_low_bg.float() * (-log_1mp)
                    )
                    if bool(losses["use_low"]):
                        low_loss, low_fn_component, low_fp_component = whole_liver_directional_bce(
                            low_element, cross_low_fg, cross_low_bg, certainty,
                            fg_scale, bg_scale, reliability_weight=dynamic_voxel_weight,
                        )
                    else:
                        low_loss = zero_component

                    foreground_component = high_fg_component + low_fn_component
                    background_component = high_bg_component + low_fp_component
                    if bool(high_fg_support.any() or cross_low_fg.any()):
                        dynamic_gradient_squares["foreground"] += _gradient_l2(
                            foreground_component, self.runtime.trainable_parameters,
                        ) ** 2
                        dynamic_gradient_counts["foreground"] += 1
                    if bool(high_bg_support.any() or cross_low_bg.any()):
                        dynamic_gradient_squares["background"] += _gradient_l2(
                            background_component, self.runtime.trainable_parameters,
                        ) ** 2
                        dynamic_gradient_counts["background"] += 1

                    dynamic_patch_count += 1
                    dynamic_class_scale_sums["foreground"] += fg_scale
                    dynamic_class_scale_sums["background"] += bg_scale
                    for cls in ("foreground", "background"):
                        agreement = dynamic[f"{cls}_agreement"]
                        mean_certainty = dynamic[f"{cls}_mean_certainty"]
                        support_count = int(dynamic[f"{cls}_support_voxels"])
                        dynamic_support_voxels[cls] += support_count
                        if agreement is not None:
                            dynamic_class_agreement_sums[cls] += float(agreement)
                            dynamic_class_agreement_counts[cls] += 1
                        if mean_certainty is not None:
                            dynamic_certainty_sums[cls] += float(mean_certainty)
                    dynamic_loss_sums["high_foreground"] += float(high_fg_component.detach())
                    dynamic_loss_sums["high_background"] += float(high_bg_component.detach())
                    dynamic_loss_sums["low_fn"] += float(low_fn_component.detach())
                    dynamic_loss_sums["low_fp"] += float(low_fp_component.detach())
            high_consensus_scale = 1.0
            low_consensus_scale = 1.0
            if prompt_consensus_weight is not None:
                high_support = reliable | reliable_fg | reliable_bg
                low_support = cross_low_fg | cross_low_bg
                high_values = consensus[high_support]
                low_values = consensus[low_support]
                if high_values.numel():
                    high_consensus_scale = float(high_values.mean().detach())
                if low_values.numel():
                    low_consensus_scale = float(low_values.mean().detach())
                prompt_consensus_high_scale_sum += high_consensus_scale
                prompt_consensus_low_scale_sum += low_consensus_scale
                prompt_consensus_scale_count += 1
                prompt_consensus_weight_sum += float(consensus.mean().detach())
                prompt_consensus_weight_count += 1
            style_variant = self.night_variant in {"C0_global_style_consistency", "C1_protected_context"}
            style_loss = probability.new_zeros(())
            style_graph_built = False
            if style_variant:
                if not torch.isfinite(high_loss + low_loss):
                    raise FloatingPointError(f"Non-finite base loss in {self.night_variant}, {case.name}, patch {index}")
                backward_patch_losses(
                    self.scaler, high_loss, low_loss, high_loss + low_loss, style_loss,
                    style_variant=True, style_graph_built=False, style_scale=0.0,
                    has_legal_supervision=True,
                )
            if style_variant and style_voxels > 0 and bool(reliable_fg.any()):
                style_patch = self._patch(style_volume, slicer)
                style_probability, style_log_p, style_log_1mp = self._student_mix(style_patch, lambda value: value)
                style_forward_count += 1
                style_element = -target * style_log_p - (1 - target) * style_log_1mp
                style_bce = _balanced_elementwise_bce(
                    style_element, target, reliable_fg.float(), threshold,
                )
                style_dice = masked_soft_dice_loss(style_probability, target, reliable_fg.float())
                style_loss = style_bce + style_dice
                style_graph_built = True
            style_scale = 0.1 if style_variant else 0.0
            natural_overlap_loss = probability.sum() * 0.0
            if self.natural_overlap_supervision:
                boundary_diagnostics = self.model._forward_context.get("boundary_diagnostics")
                if not isinstance(boundary_diagnostics, dict):
                    raise RuntimeError("overlap supervision requires boundary relocation diagnostics")
                current_slices = tuple(
                    slice(int(axis.start), int(axis.stop)) for axis in slicer
                )
                overlap_terms = []
                for reference_slices, reference_logits, reference_contour, reference_valid in natural_overlap_references[-4:]:
                    overlap_term, overlap_voxels = overlap_window_consistency_loss(
                        boundary_diagnostics["output_logits"], reference_logits,
                        current_slices, reference_slices, contour_support, valid_support,
                        reference_contour, reference_valid,
                    )
                    if overlap_voxels:
                        overlap_terms.append(overlap_term)
                        natural_overlap_pairs += 1
                        natural_overlap_voxels += overlap_voxels
                if overlap_terms:
                    natural_overlap_loss = torch.stack(overlap_terms).mean()
                    natural_overlap_loss_sum += float(torch.stack(overlap_terms).sum().detach())
                base_logits = boundary_diagnostics["base_logits"].detach().to(
                    device="cpu", dtype=torch.float16
                )
                natural_overlap_references.append((
                    current_slices, base_logits,
                    contour_support.detach().to(device="cpu", dtype=torch.bool),
                    valid_support.detach().to(device="cpu", dtype=torch.bool),
                ))
                if len(natural_overlap_references) > 4:
                    natural_overlap_references.pop(0)
            total = (high_loss + low_loss + style_scale * style_loss
                     + self.natural_overlap_loss_weight * natural_overlap_loss)
            if not torch.isfinite(total):
                raise FloatingPointError(f"Non-finite {self.night_variant} loss at {case.name} patch {index}")
            if not torch.isfinite(high_loss) or not torch.isfinite(low_loss) or not torch.isfinite(style_loss):
                raise FloatingPointError(f"Non-finite component loss in {self.night_variant}, {case.name}, patch {index}")
            if style_variant:
                if style_graph_built:
                    backward_patch_losses(
                        self.scaler, high_loss, low_loss, total, style_loss,
                        style_variant=True, style_graph_built=True, style_scale=style_scale,
                        has_legal_supervision=True, include_base=False,
                    )
            else:
                backward_patch_losses(
                    self.scaler, high_loss, low_loss, total, style_loss,
                    style_variant=False, style_graph_built=False, style_scale=0.0,
                    has_legal_supervision=True,
                )
            effective += 1; low_voxels += int((fn | fp).sum())
            candidate_only_patches += int(not high_valid and candidate_valid)
            patch_reliable_fg = int(((reliable > 0) & (reliable_fg > 0)).sum())
            patch_reliable_bg = int(((reliable > 0) & (reliable_bg > 0)).sum())
            reliable_supervision_voxels += int(reliable.sum())
            patch_low_fg = int(cross_low_fg.sum())
            patch_low_bg = int(cross_low_bg.sum())
            reliable_fg_supervision_voxels += patch_reliable_fg
            reliable_bg_supervision_voxels += patch_reliable_bg
            low_fg_candidate_voxels += patch_low_fg
            low_bg_candidate_voxels += patch_low_bg
            reliable_background_only_patches += int(
                patch_reliable_bg > 0 and patch_reliable_fg == 0 and patch_low_fg + patch_low_bg == 0
            )
            for key, val in (("total", total), ("high", high_loss), ("low", low_loss),
                             ("style", style_loss), ("natural_overlap", natural_overlap_loss)):
                sums[key] += float(val.detach())
            # Main-patch graphs have already backpropagated. Drop their large
            # window tensors before the optional fixed auxiliary forward.
            image = target = reliable = reliable_fg = reliable_bg = None
            fn = fp = frozen_prompts = original_prediction = valid_patch = None
            student_view = probability = log_p = log_1mp = bce_element = None
            high_loss = low_loss = style_loss = total = None
            partner_image = uncertainty = valid_weight = None
        feature_main_gradient_norm = None
        feature_main_gradient_reference = None
        if self.night_variant in DWI_FEATURE_GROUPS:
            main_gradient_snapshot = self._dual_lora_gradient_snapshot()
            feature_main_gradient_norm = self._dual_lora_gradient_delta_norms(
                {}, main_gradient_snapshot,
                divisor=float(self.scaler.get_scale()) * max(effective, 1),
            )["recovery"]
            feature_metadata = self.feature_cache.metadata(case.name)
            if (str(arrays.get("assigned_branch", "low")) == "low" and
                    bool(feature_metadata.get("raw_nonempty", False)) and
                    np.isfinite(feature_main_gradient_norm) and feature_main_gradient_norm > 0):
                self.feature_main_gradient_observations += 1
            feature_main_gradient_reference = float(
                self.config["dwi_feature"]["gradient_reference"]["reference_norm"]
            )
        else:
            main_gradient_snapshot = (self._dual_lora_gradient_snapshot()
                                      if self.night_variant in EMPTY_INSERT_GROUPS else {})
        paired_record = self._backward_paired_auxiliary(
            case, volume, slicers, max(effective, 1)
        ) if self.paired_method else None
        paired_gradient_snapshot = (self._dual_lora_gradient_snapshot()
                                    if self.night_variant in EMPTY_INSERT_GROUPS else {})
        feature_record = None
        if self.night_variant in DWI_FEATURE_GROUPS:
            paired_gradient_snapshot = self._dual_lora_gradient_snapshot()
            feature_record = self._backward_feature_auxiliary(
                case, volume, slicers, max(effective, 1), paired_gradient_snapshot,
                feature_main_gradient_reference,
                selected_window_index=feature_auxiliary_window,
            )
            feature_gradient_snapshot = self._dual_lora_gradient_snapshot()
        else:
            feature_gradient_snapshot = {}
        empty_insert_record = (self._backward_empty_insert_auxiliary(
            case, volume, slicers, max(effective, 1)
        ) if self.night_variant in EMPTY_INSERT_GROUPS else None)
        total_gradient_snapshot = (self._dual_lora_gradient_snapshot()
                                   if self.night_variant in EMPTY_INSERT_GROUPS else {})
        stepped = False
        adapter_gradient_norms = {}
        dual_lora_gradient_norms = {"base": 0.0, "recovery": 0.0}
        dual_lora_gradient_seen = {"base": False, "recovery": False}
        dual_lora_gradient_finite = {"base": True, "recovery": True}
        dual_lora_update_l2 = {"base": 0.0, "recovery": 0.0}
        guard_metrics = None
        normalization_count = effective if effective > 0 else (1 if paired_record is not None else 0)
        if feature_record is not None and feature_record.get("active"):
            normalization_count = max(normalization_count, 1)
        if empty_insert_record is not None and normalization_count == 0:
            normalization_count = 1
        insert_gradient_diagnostics = None
        if self.night_variant in EMPTY_INSERT_GROUPS:
            divisor = float(self.scaler.get_scale()) * max(normalization_count, 1)
            main_norm = self._dual_lora_gradient_delta_norms({}, main_gradient_snapshot, divisor=divisor)
            p_norm = self._dual_lora_gradient_delta_norms(main_gradient_snapshot,
                                                          paired_gradient_snapshot, divisor=divisor)
            insert_norm = self._dual_lora_gradient_delta_norms(paired_gradient_snapshot,
                                                               total_gradient_snapshot, divisor=divisor)
            combined_norm = self._dual_lora_gradient_delta_norms({}, total_gradient_snapshot, divisor=divisor)
            main_total = float(np.sqrt(sum(value * value for value in main_norm.values())))
            insert_total = float(np.sqrt(sum(value * value for value in insert_norm.values())))
            insert_gradient_diagnostics = {
                "normalization_count": int(max(normalization_count, 1)),
                "amp_scale": float(self.scaler.get_scale()),
                "main_preclip_normalized": main_norm,
                "existing_p_aux_preclip_normalized": p_norm,
                "new_insert_preclip_normalized": insert_norm,
                "combined_preclip_normalized": combined_norm,
                "new_to_main_l2_ratio": insert_total / max(main_total, 1e-12),
            }
        if normalization_count:
            self.scaler.unscale_(self.optimizer)
            grad_squares = {}
            grad_finite = {}
            for name, parameter in self.model.named_parameters():
                if parameter.grad is None or (
                        not parameter.requires_grad and self.night_variant not in DWI_FEATURE_GROUPS):
                    continue
                component = "other"
                for projection_index in range(5):
                    if f"project_to_decoder_channels.{projection_index}." in name:
                        component = f"D{5 - projection_index}"
                        break
                grad = parameter.grad.detach().float()
                if self.night_variant in DWI_DUAL_LORA_GROUPS:
                    lora_component = ("recovery" if ".recovery_lora_" in name else
                                      "base" if ".lora_" in name else None)
                    if lora_component is not None:
                        dual_lora_gradient_seen[lora_component] = True
                        dual_lora_gradient_finite[lora_component] &= bool(torch.isfinite(grad).all())
                        if bool(torch.isfinite(grad).all()):
                            dual_lora_gradient_norms[lora_component] += float(grad.square().sum().cpu())
                grad_finite[component] = grad_finite.get(component, True) and bool(torch.isfinite(grad).all())
                if bool(torch.isfinite(grad).all()):
                    grad_squares[component] = grad_squares.get(component, 0.0) + float(grad.square().sum().cpu())
            adapter_gradient_norms = {
                component: (float(np.sqrt(total)) if grad_finite.get(component, True) else None)
                for component, total in grad_squares.items()
            }
            if self.night_variant in DWI_DUAL_LORA_GROUPS:
                dual_lora_gradient_norms = {
                    component: (float(np.sqrt(dual_lora_gradient_norms[component]))
                                if dual_lora_gradient_finite[component] else None)
                    for component in ("base", "recovery")
                }
            guard = self.single_dice_guard if self.night_variant in {"G1", "G2", "G3"} else None
            guard_record = None
            guard_patch = None
            guard_context = None
            if guard is not None:
                # The main window has already completed backward. Drop its
                # retained output/loss tensors before the separate reference
                # autograd pass; keeping them alive can push the 192^3 guard
                # forward over the memory limit on the smaller training GPUs.
                del (image, partner_image, target, reliable, reliable_fg, reliable_bg,
                     fn, fp, frozen_prompts, original_prediction, valid_patch,
                     standard_foreground, auxiliary_votes, candidate, student_view,
                     probability, log_p, log_1mp, bce_element, uncertainty,
                     valid_weight, total_loss, components, high_loss, low_loss,
                     style_loss)
                self.model.clear_forward_context()
                if self.device.type == "cuda":
                    torch.cuda.empty_cache()
                guard_record = guard.pick(self.successful_steps, case.name)
                guard_patch = guard.load_patch(guard_record, self.device)

            def prepare_guard_update():
                nonlocal guard_context
                if guard is not None:
                    guard_context = guard.prepare(
                        self.model, guard_record, guard_patch, self.runtime.trainable_parameters
                    )
                return guard_context

            def apply_guard_update(old_parameters, prepared):
                nonlocal guard_metrics
                if guard is None:
                    return
                if prepared is None:
                    raise RuntimeError("Response guard update was not prepared")
                guard_metrics = guard.apply(
                    self.model, self.runtime.trainable_parameters, old_parameters,
                    prepared, guard_record, guard_patch,
                )

            parameters_before = ([parameter.detach().clone() for parameter in self.runtime.trainable_parameters]
                                 if self.paired_method else None)
            stepped, grad_norm_value, skip = finish_local_dice_optimizer_step(
                self.scaler, self.optimizer, self.runtime.trainable_parameters,
                normalization_count, float(self.config["train"]["max_grad_norm"]),
                prepare_update=prepare_guard_update if guard is not None else None,
                apply_update=apply_guard_update if guard is not None else None,
            )
            if skip:
                self.amp_overflow_streak += 1
                self.amp_overflow_count += 1
                grad_norm = grad_norm_value
                if self.amp_overflow_streak >= self.max_consecutive_amp_overflows:
                    raise FloatingPointError(
                        f"AMP overflow recovery limit reached ({self.amp_overflow_streak}) "
                        f"for {self.night_variant} at {case.name}; scaler scale={self.scaler.get_scale()}"
                    )
            else:
                grad_norm = grad_norm_value
            parameter_update_l2 = None
            if stepped and parameters_before is not None:
                parameter_update_l2 = float(torch.sqrt(sum(
                    (parameter.detach().float() - before.float()).square().sum()
                    for parameter, before in zip(self.runtime.trainable_parameters, parameters_before, strict=True)
                )))
                if self.night_variant in DWI_DUAL_LORA_GROUPS:
                    previous_by_parameter = {
                        id(parameter): before for parameter, before in zip(
                            self.runtime.trainable_parameters, parameters_before, strict=True
                        )
                    }
                    for name, parameter in self.model.named_parameters():
                        before = previous_by_parameter.get(id(parameter))
                        if before is None:
                            continue
                        component = ("recovery" if ".recovery_lora_" in name else
                                     "base" if ".lora_" in name else None)
                        if component is not None:
                            delta = parameter.detach().float() - before.float()
                            dual_lora_update_l2[component] += float(delta.square().sum().cpu())
                    dual_lora_update_l2 = {
                        key: float(np.sqrt(value)) for key, value in dual_lora_update_l2.items()
                    }
            if stepped:
                self.amp_overflow_streak = 0
                self.successful_steps += 1
                self.scheduler.step()
                if self.successful_steps % self.ema_interval == 0: self.teacher.update()
        else:
            grad_norm = torch.tensor(0.0); self.optimizer.zero_grad(set_to_none=True)
            parameter_update_l2 = None
        d = max(effective, 1)
        return {"case_id": case.name, "effective_patches": effective, "skipped_patches": skipped,
                "window_count": len(slicers),
                "candidate_only_effective_patches": candidate_only_patches,
                "reliable_supervision_voxels": reliable_supervision_voxels,
                "reliable_fg_supervision_voxels": reliable_fg_supervision_voxels,
                "reliable_bg_supervision_voxels": reliable_bg_supervision_voxels,
                "low_fg_candidate_voxels": low_fg_candidate_voxels,
                "low_bg_candidate_voxels": low_bg_candidate_voxels,
                "reliable_background_only_patches": reliable_background_only_patches,
                "candidate_windows": candidate_windows,
                "standard_candidate_windows": standard_candidate_windows,
                "auxiliary_only_candidate_windows": auxiliary_only_candidate_windows,
                "low_candidate_voxels": low_voxels, "optimizer_step_executed": int(stepped),
                "successful_optimizer_steps": self.successful_steps, "ema_update_count": self.teacher.update_count,
                "variant": self.night_variant,
                "region_supervision_calls": region_supervision_calls,
                "cross_prompt_supported_voxels": cross_prompt_supported_voxels,
                "prompt_consensus_reliability": {
                    "enabled": self.whole_liver_prompt_reliability,
                    "mean_weight": (prompt_consensus_weight_sum / prompt_consensus_weight_count
                                    if prompt_consensus_weight_count else None),
                    "mean_high_loss_scale": (prompt_consensus_high_scale_sum / prompt_consensus_scale_count
                                             if prompt_consensus_scale_count else None),
                    "mean_low_loss_scale": (prompt_consensus_low_scale_sum / prompt_consensus_scale_count
                                            if prompt_consensus_scale_count else None),
                },
                "spatial_consistency": {
                    "enabled": self.whole_liver_spatial_consistency,
                    "mean_weight": (spatial_weight_sum / spatial_weight_count
                                    if spatial_weight_count else None),
                    "unstable_voxel_fraction": (
                        spatial_unstable_voxels / spatial_valid_voxels
                        if spatial_valid_voxels else None
                    ),
                    "valid_voxels": spatial_valid_voxels,
                    "patch_count": spatial_weight_count,
                },
                "dynamic_foreground_background": {
                    "enabled": self.whole_liver_dynamic_supervision,
                    "patch_count": dynamic_patch_count,
                    "mean_foreground_weight": (
                        dynamic_class_scale_sums["foreground"] / dynamic_patch_count
                        if dynamic_patch_count else None
                    ),
                    "mean_background_weight": (
                        dynamic_class_scale_sums["background"] / dynamic_patch_count
                        if dynamic_patch_count else None
                    ),
                    "mean_foreground_agreement": (
                        dynamic_class_agreement_sums["foreground"]
                        / dynamic_class_agreement_counts["foreground"]
                        if dynamic_class_agreement_counts["foreground"] else None
                    ),
                    "mean_background_agreement": (
                        dynamic_class_agreement_sums["background"]
                        / dynamic_class_agreement_counts["background"]
                        if dynamic_class_agreement_counts["background"] else None
                    ),
                    "mean_foreground_certainty": (
                        dynamic_certainty_sums["foreground"] / dynamic_class_agreement_counts["foreground"]
                        if dynamic_class_agreement_counts["foreground"] else None
                    ),
                    "mean_background_certainty": (
                        dynamic_certainty_sums["background"] / dynamic_class_agreement_counts["background"]
                        if dynamic_class_agreement_counts["background"] else None
                    ),
                    "reliable_foreground_voxels": dynamic_support_voxels["foreground"],
                    "reliable_background_voxels": dynamic_support_voxels["background"],
                    "directional_loss_sums": dict(dynamic_loss_sums),
                    "foreground_gradient_norm_rms": (
                        float(np.sqrt(dynamic_gradient_squares["foreground"]
                                      / dynamic_gradient_counts["foreground"]))
                        if dynamic_gradient_counts["foreground"] else None
                    ),
                    "background_gradient_norm_rms": (
                        float(np.sqrt(dynamic_gradient_squares["background"]
                                      / dynamic_gradient_counts["background"]))
                        if dynamic_gradient_counts["background"] else None
                    ),
                    "foreground_gradient_observations": dynamic_gradient_counts["foreground"],
                    "background_gradient_observations": dynamic_gradient_counts["background"],
                },
                "synthetic_relocation_mode_counts": relocation_mode_counts,
                "synthetic_relocation_contour_voxels": relocation_contour_voxels,
                "mean_relocation_gate": relocation_gate_sum / max(sum(relocation_mode_counts.values()), 1),
                "mean_predicted_displacement_mm": relocation_displacement_sum_mm / max(sum(relocation_mode_counts.values()), 1),
                "relocation_valid_voxels": relocation_valid_voxels,
                "relocation_safe_voxels": relocation_safe_voxels,
                "relocation_contour_safe_voxels": relocation_contour_safe_voxels,
                "mean_valid_relocation_gate": relocation_valid_gate_sum / max(relocation_safe_voxels, 1),
                "mean_contour_relocation_gate": relocation_contour_gate_sum / max(relocation_contour_safe_voxels, 1),
                "mean_contour_displacement_mm": relocation_contour_displacement_sum / max(relocation_contour_safe_voxels, 1),
                "natural_overlap_pairs": natural_overlap_pairs,
                "natural_overlap_voxels": natural_overlap_voxels,
                "mean_natural_overlap_loss": natural_overlap_loss_sum / max(natural_overlap_pairs, 1),
                "mean_conditioning_displacement_mm": sums.get("conditioning_mm", 0.0) / max(
                    sum(relocation_mode_counts.values()), 1
                ),
                "style_forward_count": style_forward_count,
                "style_intervention_voxels": int(style_voxels),
                "teacher_prompt_forwards": self.teacher_prompt_forwards,
                "student_prompt_forwards": self.student_prompt_forwards,
                "gradient_norm": None if grad_norm is None else float(grad_norm),
                "amp_overflow_count": int(self.amp_overflow_count),
                "amp_overflow_streak": int(self.amp_overflow_streak),
                "style_reference": style_details,
                "guard": guard_metrics,
                "gate_stage_statistics": {
                    stage_name: {metric: total / max(gate_stage_counts.get(stage_name, 0), 1)
                                 for metric, total in values.items()}
                    for stage_name, values in gate_stage_sums.items()
                },
                "adapter_gradient_norms": adapter_gradient_norms,
                "base_recovery_gradient_norms": (dual_lora_gradient_norms
                                                  if self.night_variant in DWI_DUAL_LORA_GROUPS else None),
                "base_recovery_gradient_present": (dual_lora_gradient_seen
                                                    if self.night_variant in DWI_DUAL_LORA_GROUPS else None),
                "base_recovery_update_l2": (dual_lora_update_l2
                                             if self.night_variant in DWI_DUAL_LORA_GROUPS else None),
                "paired_auxiliary": paired_record,
                "feature_auxiliary": feature_record,
                "feature_main_gradient_norm": feature_main_gradient_norm,
                "feature_main_gradient_reference_norm": feature_main_gradient_reference,
                "feature_gradient_reference_count": int(self.feature_main_gradient_count),
                "feature_gradient_reference_sum": float(self.feature_main_gradient_sum),
                "feature_gradient_reference_observations": int(self.feature_main_gradient_observations),
                "feature_gradient_delta_norms": (
                    self._dual_lora_gradient_delta_norms(
                        paired_gradient_snapshot, feature_gradient_snapshot,
                        divisor=float(self.scaler.get_scale()) * max(normalization_count, 1),
                    ) if self.night_variant in DWI_FEATURE_GROUPS and feature_record is not None and
                    feature_record.get("active") else None
                ),
                "empty_insert_auxiliary": empty_insert_record,
                "feature_conflict_candidate_voxels": int(feature_conflict_candidate_voxels),
                "feature_conflict_removed_voxels": int(feature_conflict_removed_voxels),
                "feature_conflict_n1_loss_delta": float(feature_conflict_n1_loss_delta),
                "feature_conflict_changed_patches": int(feature_conflict_changed_patches),
                "empty_insert_gradient_diagnostics": insert_gradient_diagnostics,
                "paired_update": {
                    "normalization_count": int(normalization_count),
                    "main_effective_patches": int(effective),
                    "parameter_update_l2": parameter_update_l2,
                    "preclip_grad_norm": (float(grad_norm) if grad_norm is not None else None),
                } if self.paired_method else None,
                **{f"loss_{k}": v / d for k, v in sums.items()}}
