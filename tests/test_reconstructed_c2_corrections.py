import numpy as np
import torch
import torch.nn.functional as F
from types import SimpleNamespace
from torch import nn

from cue_sfda.engine.p3a_stage2 import (
    P3aStage2Experiment,
    _directional_soft_bce,
    _anchor_squared_soft_dice,
    _four_prompt_probability_and_logs,
    _mixture_probability_bce,
    _should_apply_anchor,
)
from cue_sfda.evaluation import binary_metrics_full
from cue_sfda.engine.ema_self_training import METRICS, _evaluation_rows
from cue_sfda.engine.otsu_ema_self_training import _restore_checkpoint
from cue_sfda.engine.ema_self_training import EMASelfTrainingExperiment
from cue_sfda.modeling.lora import inject_decoder_qkv_lora
from cue_sfda.engine.p3a_refreshed_supervision import compute_refreshed_patch_losses


def test_probability_mixture_bce_matches_definition_and_keeps_saturated_gradient():
    logits = torch.tensor([-1.1, -0.2, 0.4, 1.3], dtype=torch.float32).reshape(4, 1)
    target = torch.tensor([0.0])
    probability, log_p, log_1mp = _four_prompt_probability_and_logs(
        lambda _image, embedding: embedding, torch.empty(0), logits
    )
    expected = F.binary_cross_entropy(probability, target)
    actual = _mixture_probability_bce(log_p, log_1mp, target).mean()
    assert torch.allclose(actual, expected, atol=1e-6)

    wrong_logits = torch.full((4, 1), -20.0, requires_grad=True)
    _, wrong_log_p, wrong_log_1mp = _four_prompt_probability_and_logs(
        lambda _image, embedding: embedding, torch.empty(0), wrong_logits
    )
    loss = _mixture_probability_bce(wrong_log_p, wrong_log_1mp, torch.ones(1)).mean()
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(wrong_logits.grad).all()
    assert loss.item() > 19.0 and torch.count_nonzero(wrong_logits.grad).item() == 4


def test_anchor_gate_uses_low_quality_and_effective_base_update_only():
    assert _should_apply_anchor("low-case", {"low-case"}, True, True)
    assert not _should_apply_anchor("high-case", {"low-case"}, True, True)
    assert not _should_apply_anchor("low-case", {"low-case"}, False, True)
    assert not _should_apply_anchor("low-case", {"low-case"}, True, False)


def test_anchor_squared_dice_is_stationary_when_student_matches_cached_target():
    probability = torch.tensor([0.2, 0.7, 0.9], requires_grad=True)
    target = probability.detach().clone()
    valid = torch.tensor([True, False, True])
    loss = _anchor_squared_soft_dice(probability, target, valid)
    loss.backward()
    assert abs(loss.item()) < 1e-7
    assert probability.grad is not None and probability.grad.abs().max().item() < 1e-6


def test_foreground_iou_and_case_miou_are_reported_separately():
    truth = np.array([[1, 0], [0, 0]], dtype=bool)
    prediction = np.array([[1, 1], [0, 0]], dtype=bool)
    metrics = binary_metrics_full(prediction, truth)
    assert np.isclose(metrics["iou"], 0.5)
    assert np.isclose(metrics["background_iou"], 2 / 3)
    assert np.isclose(metrics["miou"], (0.5 + 2 / 3) / 2)
    values = {
        "a": {**{name: 0.0 for name in METRICS}, "iou": 0.5,
              "background_iou": 2 / 3, "miou": (0.5 + 2 / 3) / 2,
              "predicted_voxels": 2, "predicted_volume_mm3": 2.0, "empty_prediction": 0},
        "b": {**{name: 0.0 for name in METRICS}, "iou": 0.25,
              "background_iou": 0.8, "miou": (0.25 + 0.8) / 2,
              "predicted_voxels": 1, "predicted_volume_mm3": 1.0, "empty_prediction": 0},
    }
    summary, _ = _evaluation_rows(30, "student", values, {"a": "validation", "b": "validation"})
    row = next(item for item in summary if item["group"] == "validation")
    assert np.isclose(row["mean_iou"], 0.375)
    assert np.isclose(row["mean_miou"], np.mean([values["a"]["miou"], values["b"]["miou"]]))


def test_stage2_checkpoint_binding_cannot_be_overwritten_by_dynamic_extra():
    experiment = object.__new__(P3aStage2Experiment)
    experiment.stage2_method = "N1"
    experiment.low_supervision_direction = "both"
    experiment.amp_overflows = 2
    experiment.checkpoint_binding = {
        "candidate_cache_fingerprint": "cache-fixed",
        "base_checkpoint_sha256": "base-fixed",
    }
    captured = {}

    def save_checkpoint(path, iteration, extra):
        captured.update(extra)
        return path

    experiment.save_checkpoint = save_checkpoint
    experiment.save_stage2_checkpoint("latest.pt", 420, {
        "candidate_cache_fingerprint": "wrong",
        "base_checkpoint_sha256": "wrong",
        "best_iteration": 390,
        "best_test_dice": 0.38,
    })
    assert captured["candidate_cache_fingerprint"] == "cache-fixed"
    assert captured["base_checkpoint_sha256"] == "base-fixed"
    assert captured["best_iteration"] == 390 and captured["best_test_dice"] == 0.38


def test_stage2_checkpoint_restores_optimizer_ema_and_sampling_rng(tmp_path):
    class ToyModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.multihead_attn = nn.MultiheadAttention(8, 2)

    experiment = object.__new__(P3aStage2Experiment)
    experiment.model = ToyModel()
    inject_decoder_qkv_lora(experiment.model, rank=2, alpha=2.0, dropout=0.0)
    params = [parameter for parameter in experiment.model.parameters() if parameter.requires_grad]
    experiment.optimizer = torch.optim.AdamW(params, lr=1e-3)
    (experiment.model.multihead_attn(
        torch.randn(2, 1, 8), torch.randn(2, 1, 8), torch.randn(2, 1, 8)
    )[0].sum()).backward()
    experiment.optimizer.step()
    experiment.teacher = SimpleNamespace(
        teacher_parameters=[parameter.detach().clone() for parameter in params],
        update_count=7, decay=0.99,
    )
    experiment.teacher.state_dict = lambda: [value.detach().clone() for value in experiment.teacher.teacher_parameters]
    experiment.successful_steps = 123
    experiment.scaler = torch.amp.GradScaler("cuda", enabled=False)
    experiment.generator = torch.Generator().manual_seed(11)
    experiment.views = SimpleNamespace(
        generator=torch.Generator().manual_seed(12),
        python_generator=__import__("random").Random(13),
    )
    experiment.prompt_generator = torch.Generator().manual_seed(14)
    experiment.config = {"experiment": {"gpu_id": 0}}
    experiment.variant = "P3a-N1"
    experiment.stage2_method = "N1"
    experiment.low_supervision_direction = "both"
    experiment.amp_overflows = 0
    experiment.checkpoint_binding = {
        "candidate_cache_fingerprint": "fixed-cache",
        "base_checkpoint_sha256": "fixed-base",
    }
    path = tmp_path / "latest.pt"
    experiment.save_stage2_checkpoint(path, 420, {"best_iteration": 390, "best_test_dice": 0.38})
    expected_next = torch.randint(10000, (1,), generator=experiment.generator)
    expected_lora = [value.clone() for value in experiment.teacher.teacher_parameters]

    with torch.no_grad():
        for parameter in params:
            parameter.add_(1)
        for parameter in experiment.teacher.teacher_parameters:
            parameter.zero_()
    experiment.optimizer.state.clear()
    experiment.successful_steps = 0
    experiment.teacher.update_count = 0
    assert _restore_checkpoint(experiment, path) == 420
    actual_next = torch.randint(10000, (1,), generator=experiment.generator)
    saved = torch.load(path, map_location="cpu", weights_only=False)
    assert torch.equal(actual_next, expected_next)
    assert experiment.successful_steps == 123 and experiment.teacher.update_count == 7
    assert all(torch.equal(a, b) for a, b in zip(experiment.teacher.teacher_parameters, expected_lora))
    assert saved["extra"]["candidate_cache_fingerprint"] == "fixed-cache"
    assert saved["extra"]["base_checkpoint_sha256"] == "fixed-base"
    assert saved["extra"]["best_iteration"] == 390
    assert saved["optimizer_state"]["state"]


def test_refreshed_loss_uses_directional_target_for_stable_low_bce():
    def evaluate(student_probability, teacher_probability, fn):
        logit = torch.logit(torch.tensor(student_probability))
        logits = logit.expand(4, 1, 1, 1, 1, 1).clone().requires_grad_()
        log_p = torch.logsumexp(F.logsigmoid(logits), dim=0) - np.log(4.0)
        log_1mp = torch.logsumexp(F.logsigmoid(-logits), dim=0) - np.log(4.0)
        probability = torch.sigmoid(logits).mean(dim=0)
        teacher = torch.full_like(probability, teacher_probability)
        reliable = torch.ones_like(probability, dtype=torch.bool)
        low_fn = torch.full_like(reliable, fn)
        low_fp = ~low_fn
        losses = compute_refreshed_patch_losses(
            "N1", probability, teacher, reliable, low_fn, low_fp,
            True, 0.5, 1.0, 1.0, mixture_log_p=log_p, mixture_log_1mp=log_1mp,
        )
        losses["loss_low"].backward()
        return probability, losses["loss_low"], logits.grad

    _, _, fn_gradient = evaluate(0.2, 0.1, True)
    assert torch.all(fn_gradient < 0)
    _, _, fp_gradient = evaluate(0.8, 0.9, False)
    assert torch.all(fp_gradient > 0)

    # Even at the teacher probability, the FN/FP hard target still corrects student logits.
    _, fn_equal_loss, fn_equal_gradient = evaluate(0.2, 0.2, True)
    _, fp_equal_loss, fp_equal_gradient = evaluate(0.8, 0.8, False)
    assert fn_equal_loss.item() > 0 and torch.all(fn_equal_gradient < 0)
    assert fp_equal_loss.item() > 0 and torch.all(fp_equal_gradient > 0)

    probability, actual, _ = evaluate(0.2, 0.1, True)
    fn_mask = torch.ones_like(probability, dtype=torch.bool)
    fp_mask = torch.zeros_like(fn_mask)
    expected = _directional_soft_bce(
        probability.detach(), torch.ones_like(probability), fn_mask, fp_mask
    )
    assert torch.allclose(actual.detach(), expected, atol=1e-6)
