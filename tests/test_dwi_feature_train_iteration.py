from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

from cue_sfda.engine.local_dice_training import LocalDiceExperiment
from cue_sfda.modeling.lora import LoRALinear, inject_recovery_lora


class _TinyDualVolume(nn.Module):
    def __init__(self):
        super().__init__()
        self.projection = LoRALinear(nn.Linear(1, 1, bias=True), rank=1, alpha=1.0)
        inject_recovery_lora(self)
        self._forward_context = {"gate_stats": []}

    def clear_forward_context(self):
        self._forward_context = {"gate_stats": []}

    def set_forward_context(self, **context):
        self._forward_context = {"gate_stats": [], **context}

    def forward(self, image, embedding):
        batch, _channels, depth, height, width = image.shape
        values = image[:, 0].reshape(-1, 1) + embedding.float().mean()
        logits = self.projection(values)
        return logits.reshape(batch, 1, depth, height, width)


class _TinyStore:
    def __init__(self, volume, slicer):
        self.volume = volume
        self.slicer = slicer

    def sliding_window(self, _case, _step):
        return self.volume, [self.slicer]

    def extract_patch(self, volume, slicer):
        return volume[(slice(None), *slicer)]


class _TinyFeatureCache:
    def __init__(self):
        self.case_arrays = {
            "assigned_branch": "low",
            "positive_candidate": np.array([[[1, 0], [0, 0]]], dtype=np.uint8),
            "negative_candidate": np.array([[[0, 1], [1, 1]]], dtype=np.uint8),
            "positive_confidence": np.array([[[0.9, 0.5], [0.5, 0.5]]], dtype=np.float16),
            "negative_confidence": np.array([[[0.5, 0.9], [0.9, 0.9]]], dtype=np.float16),
        }

    def arrays(self, _case_id):
        return self.case_arrays

    def metadata(self, _case_id):
        return {"route": "low", "raw_nonempty": True,
                "roi_slicer": [[0, 1], [0, 2], [0, 2]]}


class _TinyTeacher:
    update_count = 0

    def update(self):
        self.update_count += 1


def _run_one_feature_iteration(group: str, teacher_value: float = 0.1) -> dict:
    torch.manual_seed(100)
    model = _TinyDualVolume()
    parameters = [parameter for parameter in model.parameters()
                  if ".lora_" in next((name for name, value in model.named_parameters()
                                       if value is parameter), "") or
                  ".recovery_lora_" in next((name for name, value in model.named_parameters()
                                              if value is parameter), "")]
    if not parameters:
        raise AssertionError("Tiny model has no dual LoRA parameters")
    case = SimpleNamespace(name="synthetic-low-case.nii.gz")
    partner = SimpleNamespace(name="synthetic-partner.nii.gz")
    volume = torch.tensor([[[[-0.9, -0.3], [0.4, 0.9]]]], dtype=torch.float32)
    slicer = (slice(0, 1), slice(0, 2), slice(0, 2))
    experiment = object.__new__(LocalDiceExperiment)
    experiment.config = {
        "experiment": {"seed": 42},
        "method": {"probability_threshold": 0.5, "min_pseudo_foreground_voxels": 1},
        "train": {"max_grad_norm": 100.0},
        "dwi_feature": {"gradient_reference": {"reference_norm": 0.001},
                        "max_gradient_fraction": 0.10},
    }
    experiment.runtime = SimpleNamespace(trainable_parameters=parameters)
    experiment.model = model
    experiment.device = torch.device("cpu")
    experiment.store = _TinyStore(volume, slicer)
    experiment.tile_step_size = 1.0
    experiment.night_variant = group
    experiment.stage = "N1"
    experiment.route_by_case = {}
    experiment.optimizer = torch.optim.AdamW(parameters, lr=0.05, weight_decay=0.0)
    experiment.scheduler = torch.optim.lr_scheduler.LambdaLR(experiment.optimizer, lambda _step: 1.0)
    experiment.scaler = torch.amp.GradScaler("cuda", enabled=False)
    experiment.teacher = _TinyTeacher()
    experiment.successful_steps = 0
    experiment.ema_interval = 100
    experiment.amp_enabled = False
    experiment.amp_overflow_streak = 0
    experiment.amp_overflow_count = 0
    experiment.max_consecutive_amp_overflows = 8
    experiment.current_training_step = 0
    experiment.current_prompt_index = 0
    experiment.progress_callback = None
    experiment.teacher_prompt_forwards = 0
    experiment.student_prompt_forwards = 0
    experiment.prompt_embeddings = [torch.tensor([value], dtype=torch.float32)
                                    for value in (0.0, 0.1, -0.1, 0.2)]
    experiment.feature_cache = _TinyFeatureCache()
    experiment.feature_visit_counts = {}
    experiment.feature_main_gradient_sum = 0.001
    experiment.feature_main_gradient_count = 1
    experiment.feature_main_gradient_observations = 0
    experiment.paired_method = True
    experiment.natural_overlap_supervision = False
    experiment.natural_overlap_loss_weight = 0.0
    experiment.last_cross_prompt_values = None
    arrays = {
        "assigned_branch": "low",
        "reliable": np.ones((1, 2, 2), dtype=np.uint8),
        "reliable_fg": np.zeros((1, 2, 2), dtype=np.uint8),
        "reliable_bg": np.ones((1, 2, 2), dtype=np.uint8),
        "fn": np.zeros((1, 2, 2), dtype=np.uint8),
        "fp": np.zeros((1, 2, 2), dtype=np.uint8),
        "valid": np.ones((1, 2, 2), dtype=np.uint8),
    }
    teacher_target = torch.full((1, 1, 1, 2, 2), teacher_value)
    experiment._cache = lambda _case: arrays
    experiment._teacher_target = lambda _image: teacher_target
    experiment._set_gate_context = lambda _arrays, _slicer, _branch, align=None: None
    experiment._base_view = lambda image, _partner, _name, _index: SimpleNamespace(
        image=image, align_model_output=lambda value: value,
    )
    experiment._backward_paired_auxiliary = lambda *_args: None

    base_before = {name: parameter.detach().clone() for name, parameter in model.named_parameters()
                   if ".lora_" in name and ".recovery_lora_" not in name}
    recovery_before = {name: parameter.detach().clone() for name, parameter in model.named_parameters()
                       if ".recovery_lora_" in name}
    row = experiment.train_iteration(case, partner)
    base_updates = [not torch.equal(parameter.detach(), base_before[name])
                    for name, parameter in model.named_parameters()
                    if name in base_before]
    recovery_updates = [not torch.equal(parameter.detach(), recovery_before[name])
                        for name, parameter in model.named_parameters()
                        if name in recovery_before]
    assert row["optimizer_step_executed"] == 1
    assert row["loss_high"] > 0.0
    assert row["feature_auxiliary"]["active"] is True
    assert row["feature_auxiliary"]["gradient_multiplier"] < 1.0
    assert row["feature_auxiliary"]["weighted_feature_gradient_norm"] <= 0.0001001
    assert any(base_updates)
    assert any(recovery_updates)
    if group == "DWI_Split_Feature_Conflict" and teacher_value < 0.5:
        assert row["feature_conflict_removed_voxels"] == 1
        assert row["feature_conflict_n1_loss_delta"] != 0.0
    else:
        assert row["feature_conflict_removed_voxels"] == 0
    return row


def test_feature_groups_execute_main_aux_clipping_conflict_and_optimizer_step():
    feature = _run_one_feature_iteration("DWI_Split_Feature")
    conflict = _run_one_feature_iteration("DWI_Split_Feature_Conflict")
    already_recovered = _run_one_feature_iteration("DWI_Split_Feature_Conflict", teacher_value=0.9)
    assert feature["optimizer_step_executed"] == conflict["optimizer_step_executed"] == 1
    assert feature["feature_auxiliary"]["window_index"] == conflict["feature_auxiliary"]["window_index"] == 0
    assert already_recovered["optimizer_step_executed"] == 1
    assert already_recovered["feature_conflict_removed_voxels"] == 0
