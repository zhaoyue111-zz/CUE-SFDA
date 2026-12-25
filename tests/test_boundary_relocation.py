import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from cue_sfda.engine.validation_stop import (
    strict_decline_below_threshold,
    validation_history_from_nodes,
)
from cue_sfda.modeling.boundary_relocation import (
    BoundaryRelocationHead,
    boundary_relocation_loss,
    boundary_support_from_views,
    overlap_window_consistency_loss,
    synthetic_boundary_displacement_mm,
    warp_logits_locally,
)


def _shape_fixture(size=9):
    axis = torch.arange(size, dtype=torch.float32) - (size - 1) / 2
    z, y, x = torch.meshgrid(axis, axis, axis, indexing="ij")
    distance = torch.sqrt(z.square() + y.square() + x.square())
    target = torch.sigmoid((3.0 - distance) * 1.5)[None, None]
    stable_fg = target >= 0.8
    stable_bg = target <= 0.2
    valid = torch.ones_like(target)
    spacing = torch.tensor([[1.5, 1.0, 0.8]])
    return target, stable_fg, stable_bg, valid, spacing


def test_zero_displacement_is_exact_identity_and_nonzero_gradient_updates_head():
    torch.manual_seed(42)
    target, stable_fg, stable_bg, valid, spacing = _shape_fixture()
    head = BoundaryRelocationHead(d5_channels=6, variant="BR1")
    d3 = torch.randn(1, 32, 5, 5, 5)
    d4 = torch.randn(1, 32, 7, 7, 7)
    d5 = torch.randn(1, 6, 9, 9, 9)
    base = torch.logit(target.clamp(1e-4, 1 - 1e-4))
    candidate = torch.roll(base, shifts=1, dims=-1)
    output, diagnostics = head(d3, d4, d5, candidate, spacing, valid)
    assert torch.equal(diagnostics["displacement_mm"], torch.zeros_like(diagnostics["displacement_mm"]))
    assert torch.allclose(output, candidate, atol=1e-6, rtol=0)

    contour = (F.max_pool3d(stable_fg.float(), 3, 1, 1) > 0) & (F.max_pool3d(stable_bg.float(), 3, 1, 1) > 0)
    loss, _ = boundary_relocation_loss(output, base, target, valid.bool(), contour, valid, "outward")
    optimizer = torch.optim.SGD(head.parameters(), lr=1e-2)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    assert head.output.weight.grad is not None
    assert torch.isfinite(head.output.weight.grad).all()
    assert float(head.output.weight.grad.abs().sum()) > 0
    before = head.output.weight.detach().clone()
    optimizer.step()
    assert not torch.equal(before, head.output.weight)


def test_bounded_local_blend_stays_inside_neighboring_valid_logits():
    torch.manual_seed(42)
    target, _, _, valid, spacing = _shape_fixture()
    head = BoundaryRelocationHead(d5_channels=4, variant="BR1", max_displacement_mm=0.3)
    with torch.no_grad():
        head.output.bias[:3].fill_(0.5)
        head.output.bias[3].fill_(0.0)
    logits = torch.randn_like(target)
    output, diagnostics = head(
        torch.randn(1, 32, 5, 5, 5), torch.randn(1, 32, 6, 6, 6),
        torch.randn(1, 4, 9, 9, 9), logits, spacing, valid,
    )
    local_min = -F.max_pool3d(-logits, 3, stride=1, padding=1)
    local_max = F.max_pool3d(logits, 3, stride=1, padding=1)
    # Samples that reach outside the valid tensor are rejected and retain the
    # original logit. Interior samples must stay inside the neighboring values.
    assert bool(diagnostics["safe_sampling_mask"].any())
    assert bool((~diagnostics["safe_sampling_mask"]).any())
    assert bool((output >= local_min - 1e-5).all())
    assert bool((output <= local_max + 1e-5).all())
    assert torch.equal(output[~diagnostics["safe_sampling_mask"]], logits[~diagnostics["safe_sampling_mask"]])


def test_br2_conditions_bounded_displacement_on_the_known_synthetic_warp():
    torch.manual_seed(42)
    target, stable_fg, stable_bg, valid, spacing = _shape_fixture()
    head = BoundaryRelocationHead(4, "BR2")
    d3, d4, d5 = torch.randn(1, 32, 5, 5, 5), torch.randn(1, 32, 6, 6, 6), torch.randn(1, 4, 9, 9, 9)
    base = torch.logit(target.clamp(1e-4, 1 - 1e-4))
    perturbation = torch.zeros(1, 3, *base.shape[-3:])
    perturbation[:, 2].fill_(1.5)
    output, diagnostics = head(d3, d4, d5, base, spacing, valid, perturbation)
    assert torch.allclose(output, base, atol=1e-6, rtol=0)
    assert torch.equal(diagnostics["conditioned_perturbation_mm"], perturbation)
    contour = (F.max_pool3d(stable_fg.float(), 3, 1, 1) > 0) & (F.max_pool3d(stable_bg.float(), 3, 1, 1) > 0)
    loss, _ = boundary_relocation_loss(output, base, target, valid.bool(), contour, valid, "outward")
    loss.backward()
    assert head.output.weight.grad is not None
    assert float(head.output.weight.grad.abs().sum()) > 0
    with torch.no_grad():
        head.output.bias[:3].fill_(0.2)
    corrected, corrected_diagnostics = head(d3, d4, d5, base, spacing, valid, perturbation)
    assert float(corrected_diagnostics["displacement_mm"].detach().abs().max()) <= 5.0
    assert corrected_diagnostics["conditioned_perturbation_mm"] is not None


def test_natural_overlap_consistency_uses_only_aligned_supported_intersection():
    current = torch.zeros(1, 1, 4, 4, 4, requires_grad=True)
    reference = torch.ones(1, 1, 4, 4, 4)
    support = torch.zeros_like(current, dtype=torch.bool)
    support[:, :, 2, :, :] = True
    valid = torch.ones_like(current, dtype=torch.bool)
    loss, count = overlap_window_consistency_loss(
        current, reference,
        (slice(0, 4), slice(0, 4), slice(0, 4)),
        (slice(2, 6), slice(0, 4), slice(0, 4)), support, valid,
    )
    assert count == 4 * 4
    assert float(loss.detach()) > 0
    loss.backward()
    assert current.grad is not None and float(current.grad.abs().sum()) > 0
    no_overlap, no_overlap_count = overlap_window_consistency_loss(
        current, reference,
        (slice(0, 4), slice(0, 4), slice(0, 4)),
        (slice(4, 8), slice(0, 4), slice(0, 4)), support, valid,
    )
    assert no_overlap_count == 0 and float(no_overlap.detach()) == 0.0


def test_br0_masks_only_d3_d4_and_has_equal_head_budget():
    torch.manual_seed(42)
    br0 = BoundaryRelocationHead(6, "BR0")
    br1 = BoundaryRelocationHead(6, "BR1")
    assert sum(p.numel() for p in br0.parameters()) == sum(p.numel() for p in br1.parameters())
    with torch.no_grad():
        br0.output.weight.normal_(0, 0.01)
        br1.output.weight.normal_(0, 0.01)
    target, _, _, valid, spacing = _shape_fixture()
    d5 = torch.randn(1, 6, 9, 9, 9)
    base = torch.randn_like(target)
    first = br0(torch.zeros(1, 32, 5, 5, 5), torch.zeros(1, 32, 6, 6, 6), d5, base, spacing, valid)[0]
    second = br0(torch.randn(1, 32, 5, 5, 5), torch.randn(1, 32, 6, 6, 6), d5, base, spacing, valid)[0]
    assert torch.equal(first, second)


def test_consensus_support_and_synthetic_inward_outward_nonuniform_fields():
    target, stable_fg, stable_bg, valid, spacing = _shape_fixture()
    prompt_views = target.repeat(1, 4, 1, 1, 1)
    image_views = target.repeat(1, 10, 1, 1, 1)
    soft, stable, contour, supported_fg = boundary_support_from_views(prompt_views, image_views, valid)
    assert torch.allclose(soft, target, atol=1e-7, rtol=1e-6)
    assert bool(stable.any()) and bool(contour.any())
    inward = synthetic_boundary_displacement_mm(soft, supported_fg, stable & ~supported_fg, spacing, "inward")
    outward = synthetic_boundary_displacement_mm(soft, supported_fg, stable & ~supported_fg, spacing, "outward")
    nonuniform = synthetic_boundary_displacement_mm(soft, supported_fg, stable & ~supported_fg, spacing, "nonuniform")
    assert torch.allclose(inward, -outward)
    assert float(outward.abs().max()) <= 4.0 + 1e-5
    assert float(nonuniform.std()) > 0
    no_change = synthetic_boundary_displacement_mm(soft, stable_fg, stable_bg, spacing, "none")
    base = torch.randn_like(target)
    warped, safe = warp_logits_locally(base, no_change, spacing, valid)
    assert torch.allclose(warped, base, atol=1e-6, rtol=0)
    assert bool(safe.all())


def test_strict_validation_decline_trigger_boundaries_and_resume_history():
    from scripts.voxtell_single_dice.dispatch import _completed_schedule_valid

    complete = lambda step, dice: {
        "step": step, "mean_dice": dice, "case_count": 44, "validation_complete": True
    }
    assert strict_decline_below_threshold([complete(0, 0.29), complete(5, 0.28), complete(10, 0.27)])
    assert not strict_decline_below_threshold([complete(0, 0.30), complete(5, 0.29), complete(10, 0.28)])
    assert not strict_decline_below_threshold([complete(0, 0.29), complete(5, 0.28), complete(10, 0.28)])
    assert not strict_decline_below_threshold([complete(0, 0.29), complete(5, 0.27), complete(10, 0.28)])
    assert not strict_decline_below_threshold([complete(0, 0.31), complete(5, 0.29), complete(10, 0.28)])
    incomplete = complete(10, 0.27)
    incomplete["validation_complete"] = False
    assert not strict_decline_below_threshold([complete(0, 0.29), complete(5, 0.28), incomplete])
    # A resumed latest checkpoint carries the same ordered curve as the committed nodes.
    restored = [complete(0, 0.29), complete(5, 0.28), complete(10, 0.27)]
    assert strict_decline_below_threshold(restored[-3:])
    assert _completed_schedule_valid("BR1", 10, "three_strict_validation_declines_below_0.3", restored)
    assert not _completed_schedule_valid("BR1", 20, "three_strict_validation_declines_below_0.3", restored)
    assert not _completed_schedule_valid("BR1", 15, "three_strict_validation_declines_below_0.3", restored)
    assert not _completed_schedule_valid("BR1", 5, "three_strict_validation_declines_below_0.3", restored)
    incomplete_latest = [*restored[:-1], {**restored[-1], "case_count": 43}]
    assert not _completed_schedule_valid(
        "BR1", 10, "three_strict_validation_declines_below_0.3", incomplete_latest
    )
    assert not _completed_schedule_valid("BR1", 570, "max_steps_reached", restored)
    assert not _completed_schedule_valid("BR0", 600, "max_steps_reached", [*restored, complete(600, 0.20)])
    max_history = [complete(step, .34) for step in [0, 5, 10, 20, *range(30, 601, 30)]]
    assert _completed_schedule_valid("BR0", 600, "max_steps_reached", max_history)
    assert not _completed_schedule_valid("BR1", 10, "early_stopping_patience_reached", restored)


def test_validation_history_uses_only_committed_complete_nodes(tmp_path: Path):
    nodes = tmp_path / "nodes"
    nodes.mkdir()
    rows = [
        {"step": 0, "status": "committed", "mean_dice": 0.29, "case_count": 44,
         "validation_complete": True},
        {"step": 5, "status": "pending", "mean_dice": 0.28, "case_count": 44,
         "validation_complete": True},
        {"step": 10, "status": "committed", "mean_dice": 0.27, "case_count": 43,
         "validation_complete": True},
    ]
    for row in rows:
        (nodes / f"step_{row['step']:04d}.json").write_text(json.dumps(row), encoding="utf-8")
    assert validation_history_from_nodes(nodes) == [
        {"step": 0, "mean_dice": 0.29, "case_count": 44, "validation_complete": True}
    ]


def test_boundary_job_configuration_has_fixed_budget_and_no_patience():
    from scripts.voxtell_single_dice.dispatch import _configuration

    params = {
        "steps": 600,
        "validation_steps": [0, 5, 10, 20, *range(30, 601, 30)],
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
        "training_budget": 600,
        "boundary_relocation": {
            "max_displacement_mm": 5.0,
            "synthetic_displacement_mm": 4.0,
            "feature_channels": {"D3": 32, "D4": 32},
            "image_unchanged": True,
            "trainable_component": "boundary_head_only",
        },
    }
    job = {"method": "BR1", "variant": "boundary_relocation_v1_retry1", "seed": 42,
           "hypothesis_id": "H_BOUNDARY_RELOCATION", "params": params}
    config = _configuration(job, Path("/tmp/br1-config"))
    assert config["experiment"]["validation_steps"] == params["validation_steps"]
    assert config["experiment"]["max_steps"] == 600
    assert "early_stopping_patience" not in config["experiment"]
    assert "minimum_early_stop_step" not in config["experiment"]
    assert config["experiment"]["early_stopping_rule"] == "three_strict_validation_declines_below_0.3"
    assert config["model"]["architecture_variant"] == "BR1"
    overlap_params = dict(params)
    overlap_params["boundary_relocation"] = dict(params["boundary_relocation"])
    overlap_params["boundary_relocation"].update({
        "natural_overlap_supervision": True,
        "overlap_loss_weight": 0.25,
    })
    overlap_job = {
        "method": "BR1", "variant": "boundary_relocation_v2_overlap", "seed": 42,
        "hypothesis_id": "H_BR1_OVERLAP_NATURAL_MISALIGNMENT", "params": overlap_params,
    }
    overlap_config = _configuration(overlap_job, Path("/tmp/br1-overlap-config"))
    assert overlap_config["boundary_relocation"]["natural_overlap_supervision"] is True
    assert overlap_config["boundary_relocation"]["overlap_loss_weight"] == 0.25
    overlap_job["variant"] = "boundary_relocation_v2_overlap_retry1"
    overlap_job["params"]["scheduler_diagnostics"] = {"a1_paired_probe": True, "volume_matched_w_topk": True}
    retry_config = _configuration(overlap_job, Path("/tmp/br1-overlap-retry-config"))
    assert retry_config["boundary_relocation"] == overlap_config["boundary_relocation"]
    assert retry_config["scheduler_diagnostics"]["a1_paired_probe"] is True

    conditioned_params = dict(params)
    conditioned_params["boundary_relocation"] = dict(params["boundary_relocation"])
    conditioned_params["boundary_relocation"].update({
        "perturbation_conditioning": True,
    })
    conditioned_job = {
        "method": "BR2", "variant": "boundary_relocation_v3_perturbation_conditioned", "seed": 42,
        "hypothesis_id": "H_BR2_PERTURBATION_CONDITIONED_DISPLACEMENT", "params": conditioned_params,
    }
    conditioned_config = _configuration(conditioned_job, Path("/tmp/br2-conditioned-config"))
    assert conditioned_config["model"]["architecture_variant"] == "BR2"
    assert conditioned_config["boundary_relocation"]["perturbation_conditioning"] is True


def test_dispatch_import_defers_engine_until_data_compatibility_is_ready():
    root = Path(__file__).resolve().parents[1]
    script = r"""
import importlib.abc
import sys
class MissingFrozenData(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "cue_sfda.data":
            raise ModuleNotFoundError("frozen snapshot omits cue_sfda.data", name=fullname)
sys.meta_path.insert(0, MissingFrozenData())
import scripts.voxtell_single_dice.dispatch
"""
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join((str(root), str(root / "src")))
    completed = subprocess.run(
        [sys.executable, "-c", script], cwd=root, env=env,
        text=True, capture_output=True, timeout=20, check=False,
    )
    assert completed.returncode == 0, completed.stderr


@pytest.mark.parametrize("variant,overlap", [("BR0", False), ("BR1", False), ("BR1", True), ("BR2", False)])
def test_real_train_iteration_records_overlap_and_performs_update(variant, overlap):
    """Tiny CPU windows exercise the exact loop that failed before optimizer.step."""
    from cue_sfda.engine.local_dice_training import LocalDiceExperiment

    torch.manual_seed(42)
    target, _, _, _, spacing = _shape_fixture()
    # Two naturally overlapping windows in a single unchanged synthetic image.
    full_target = torch.cat((target, target[..., :4]), dim=-1)
    full_logits = torch.logit(full_target.clamp(1e-4, 1 - 1e-4))[0]
    windows = [(slice(0, 9), slice(0, 9), slice(start, start + 9)) for start in (0, 4)]
    masks = {name: np.ones(full_target.shape[-3:], dtype=bool)
             for name in ("valid", "reliable", "reliable_fg", "reliable_bg")}
    masks.update({name: np.zeros(full_target.shape[-3:], dtype=bool) for name in ("fn", "fp")})
    masks.update({"assigned_branch": "high", "spacing": spacing[0].numpy()})

    class TinyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.architecture = BoundaryRelocationHead(2, variant)
            self._forward_context = {}

        def set_forward_context(self, **context):
            self._forward_context = context

    experiment = LocalDiceExperiment.__new__(LocalDiceExperiment)
    experiment.model = TinyModel()
    parameters = list(experiment.model.parameters())
    experiment.runtime = SimpleNamespace(trainable_parameters=parameters)
    experiment.device = torch.device("cpu")
    experiment.config = {"method": {"probability_threshold": .5, "min_pseudo_foreground_voxels": 1},
                         "train": {"max_grad_norm": 1.0}}
    experiment.store = SimpleNamespace(sliding_window=lambda *args: (full_logits, windows))
    experiment.tile_step_size = .5
    experiment.optimizer = torch.optim.AdamW(parameters, lr=1e-3)
    experiment.scheduler = torch.optim.lr_scheduler.LambdaLR(experiment.optimizer, lambda _: 1.0)
    experiment.scaler = torch.amp.GradScaler("cpu", enabled=False)
    experiment.teacher = SimpleNamespace(update_count=0)
    experiment.ema_interval = 100
    experiment.successful_steps = 0
    experiment.stage = "N1"
    experiment.night_variant = variant
    experiment.current_training_step = 1
    experiment.progress_callback = None
    experiment.natural_overlap_supervision = overlap
    experiment.natural_overlap_loss_weight = .25 if overlap else 0.0
    experiment.teacher_prompt_forwards = experiment.student_prompt_forwards = 0
    experiment.amp_overflow_count = experiment.amp_overflow_streak = 0
    experiment.max_consecutive_amp_overflows = 8
    experiment._cache = lambda _: masks
    experiment._patch = lambda volume, slicer: volume[(slice(None), *slicer)][None]
    experiment._mask_patch = lambda arrays, key, slicer: torch.from_numpy(arrays[key][slicer])[None, None]
    experiment._prompt_patch = lambda arrays, slicer: full_target[(slice(None), slice(None), *slicer)].repeat(1, 4, 1, 1, 1)
    experiment._roi_view_patch = lambda arrays, key, slicer: full_target[(slice(None), slice(None), *slicer)].repeat(1, 10 if key == "image_views" else 1, 1, 1, 1)
    experiment.training_region_masks = lambda case, arrays, slicer, reliable, fn, fp: (reliable, fn, fp)

    def student_mix(image, align):
        context = experiment.model._forward_context
        candidate, _ = warp_logits_locally(
            image, context["boundary_perturbation_mm"], spacing, context["architecture_valid_mask"]
        )
        output, diagnostics = experiment.model.architecture(
            image.repeat(1, 32, 1, 1, 1), image.repeat(1, 32, 1, 1, 1),
            image.repeat(1, 2, 1, 1, 1), candidate, spacing, context["architecture_valid_mask"],
            context["boundary_perturbation_mm"],
        )
        context["boundary_diagnostics"] = {**diagnostics, "output_logits": output, "base_logits": image}
        return output.sigmoid(), F.logsigmoid(output), F.logsigmoid(-output)

    experiment._student_mix = student_mix
    before = experiment.model.architecture.output.weight.detach().clone()
    row = experiment.train_iteration(SimpleNamespace(name="synthetic"), SimpleNamespace(name="partner"))
    assert row["optimizer_step_executed"] == 1 and row["successful_optimizer_steps"] == 1
    assert row["effective_patches"] == 2 and row["gradient_norm"] > 0
    assert not torch.equal(before, experiment.model.architecture.output.weight)
    assert np.isfinite(row["loss_natural_overlap"])
    assert row["relocation_safe_voxels"] > 0 and 0 <= row["mean_valid_relocation_gate"] <= 1
    assert row["relocation_contour_safe_voxels"] > 0 and row["mean_contour_displacement_mm"] >= 0
    if variant == "BR2":
        assert row["mean_conditioning_displacement_mm"] > 0
    if overlap:
        assert row["natural_overlap_pairs"] == 1 and row["natural_overlap_voxels"] > 0
    else:
        assert row["natural_overlap_pairs"] == row["natural_overlap_voxels"] == 0


def test_w_topk_exact_volume_and_label_independent_ties():
    from scripts.voxtell_single_dice.score_node import volume_matched_w_topk

    probability = np.array([.9, .8, .8, .1], dtype=np.float32).reshape(1, 2, 2)
    target = np.array([0, 1, 0, 1], dtype=bool).reshape(probability.shape)
    valid = np.ones_like(target)
    result = volume_matched_w_topk(probability, target, valid, 2, 2)
    assert result["w_topk_k"] == 2 and result["w_topk_tp"] == 1
    assert result["w_topk_cutoff_ties"] == 2 and result["w_topk_selected_cutoff_ties"] == 1
    # The fixed second index wins a tie regardless of the labels.
    flipped = volume_matched_w_topk(probability, ~target, valid, 2, 2)
    assert result["w_topk_cutoff"] == flipped["w_topk_cutoff"]
    assert volume_matched_w_topk(probability, target, valid, 0, 2)["w_topk_tp"] == 0
    assert volume_matched_w_topk(probability, target, valid, 4, 2)["w_topk_tp"] == 2
    with pytest.raises(ValueError, match="volume exceeds"):
        volume_matched_w_topk(probability, target, valid, 5, 2)


def test_overlap_requires_support_from_both_windows():
    current = torch.zeros(1, 1, 4, 4, 4, requires_grad=True)
    reference = torch.ones_like(current)
    supported = torch.ones_like(current, dtype=torch.bool)
    reference_support = supported.clone()
    reference_support[:, :, 0] = False
    windows = (slice(0, 4),) * 3
    loss, count = overlap_window_consistency_loss(
        current, reference, windows, windows, supported, supported, reference_support, supported,
    )
    assert count == 48
    loss.backward()
    assert bool((current.grad[:, :, 0] == 0).all())
    assert bool((current.grad[:, :, 1:] != 0).all())


def test_a1_paired_virtual_updates_restore_all_cpu_state():
    import random
    from scripts.voxtell_single_dice.paired_probe import probe_regions, run_virtual_updates

    torch.manual_seed(42)
    class TinyA1(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.architecture = torch.nn.Conv3d(1, 1, 1)
            torch.nn.init.zeros_(self.architecture.weight)
            torch.nn.init.zeros_(self.architecture.bias)
            self.register_buffer("buffer", torch.zeros(1))
            self._forward_context = {}

        def set_forward_context(self, **context):
            self._forward_context = context

        def forward(self, image, embedding):
            return image + self.architecture(image)

    model = TinyA1()
    parameters = list(model.parameters())
    experiment = SimpleNamespace(
        model=model, runtime=SimpleNamespace(trainable_parameters=parameters), device=torch.device("cpu"),
        config={"train": {"max_grad_norm": 1.0}}, prompt_embeddings=[None],
        optimizer=torch.optim.AdamW(parameters, lr=1e-3),
        scaler=torch.amp.GradScaler("cpu", enabled=False),
        generator=torch.Generator().manual_seed(42),
        views=SimpleNamespace(generator=torch.Generator().manual_seed(42), python_generator=random.Random(42)),
        prompt_generator=torch.Generator().manual_seed(42),
        reference_generator=torch.Generator().manual_seed(42),
        style_generator=torch.Generator().manual_seed(42),
    )
    from contextlib import nullcontext
    experiment._autocast = nullcontext
    def student(image, align):
        current = align(model(image, None))
        return current.sigmoid(), F.logsigmoid(current), F.logsigmoid(-current)
    experiment._student_mix = student
    payloads = []
    for index in range(4):
        image = torch.linspace(-1, 1, 125).reshape(1, 1, 5, 5, 5) + index * .01
        target = (image * .5).sigmoid()
        valid = torch.ones_like(image)
        reliable = image < 0
        regions = probe_regions(target, image.sigmoid(), valid, reliable, reliable)
        assert bool(regions["ambiguous_at_edge"].any())
        assert bool(regions["ambiguous_away_from_edge"].any())
        payloads.append({"case_id": str(index), "image": image, "target": target,
                         "valid": valid, "uncertainty": valid * .2,
                         "flipped_axes": (), "regions": regions})
    before = [p.detach().clone() for p in parameters]
    result = run_virtual_updates(experiment, payloads)
    assert result["state_restored"] and not experiment.optimizer.state
    assert all(torch.equal(a, b) for a, b in zip(before, parameters))
    for region in ("P1", "P2", "P3"):
        row = result["regions"][region]
        assert row["optimizer_updates"] == 1 and row["gradient_l2_before_clipping"] > 0
        assert row["equal_norm_status"] == "measured" and row["relative_norm_error"] < 1e-5
        assert len(row["logit_drift"]) == 4
        assert row["logit_drift"][2]["role"] == "other_case"


@pytest.mark.parametrize("values,expected", [
    ([.29, .28, .27], True), ([.3, .29, .28], False),
    ([.29, .28, .28], False), ([.29, .27, .28], False),
])
def test_injected_early_stop_interface_replaces_patience_and_resumes(monkeypatch, values, expected):
    from cue_sfda.engine.validation_stop import make_strict_early_stop
    class LegacyInjectedEarlyStop:
        def update(self, metric, callback):
            raise AssertionError("legacy patience rule must never run")
    monkeypatch.setitem(sys.modules, "lab_stop", SimpleNamespace(EarlyStop=LegacyInjectedEarlyStop))
    writes = []
    stop = make_strict_early_stop()
    for step, metric in zip((0, 5), values[:2]):
        stop.set_validation(step, 44)
        assert not stop.update(metric, writes.append)
    saved = stop.state_dict()
    restored = make_strict_early_stop(saved["validation_history"])
    restored.set_validation(10, 44)
    assert restored.update(values[2], writes.append) is expected
    assert writes == ["checkpoints/best.ckpt"]  # strictly lower values and ties never replace best
    assert restored.update(values[2], writes.append) is expected  # deduplicate resumed validation
    assert len(restored.state_dict()["validation_history"]) == 3
    with pytest.raises(ValueError, match="complete Validation44"):
        restored.set_validation(20, 43)


def test_validation_json_round_trip_and_legacy_integer_flags(tmp_path):
    from cue_sfda.engine.validation_stop import make_strict_early_stop
    from scripts.voxtell_dual.train_group import atomic_json
    from scripts.voxtell_single_dice.dispatch import _completed_schedule_valid

    nodes = tmp_path / "nodes"
    history = []
    for step, metric in [(0, .29), (5, .28), (10, .27)]:
        row = {"step": step, "mean_dice": metric, "case_count": 44,
               "validation_complete": True, "status": "committed"}
        path = nodes / f"step_{step:04d}.json"
        atomic_json(path, row)
        assert json.loads(path.read_text())["validation_complete"] is True
        row["validation_complete"] = 1  # reproduce pre-fix artifacts without changing them on disk
        path.write_text(json.dumps(row))
        history.append(row)
    restored = validation_history_from_nodes(nodes)
    assert len(restored) == 3 and all(row["validation_complete"] is True for row in restored)
    assert make_strict_early_stop(restored).state_dict()["stopped"] is True
    assert _completed_schedule_valid("BR1", 10, "three_strict_validation_declines_below_0.3", history)
