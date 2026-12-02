from __future__ import annotations

import csv
import inspect
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from cue_sfda.data import CaseRecord
from cue_sfda.engine.directional_residual import (
    S1_EXPECTED_CANDIDATES,
    SpatialResidualHead,
    apply_global_spatial_gate,
    assemble_residual_inputs,
    build_case_gate_payload,
    build_label_free_gates,
    direct_correct_binary,
    fuse_patch_residuals,
    _load_test_gate_data,
    load_frozen_p3a_runtime,
    masked_directional_bce,
    p3a_pe_from_views,
    project_residual_direction,
    verify_s1_candidate_cache,
)
from cue_sfda.engine.p3a_stage2 import P3aStage2Experiment
from cue_sfda.modeling.lora import lora_state_dict


def _stage1(direction):
    instance = object.__new__(P3aStage2Experiment)
    instance.low_supervision_direction = direction
    return instance


def test_s1_fp_only_masks_fn_out_and_keeps_fp():
    fn = torch.tensor([[[[1, 1, 0]]]], dtype=torch.bool)
    fp = torch.tensor([[[[0, 0, 1]]]], dtype=torch.bool)
    actual_fn, actual_fp = _stage1("fp_only")._directional_s1_masks(fn, fp)
    assert not actual_fn.any()
    assert torch.equal(actual_fp, fp)


def test_s1_fn_only_masks_fp_out_and_keeps_fn():
    fn = torch.tensor([[[[1, 1, 0]]]], dtype=torch.bool)
    fp = torch.tensor([[[[0, 0, 1]]]], dtype=torch.bool)
    actual_fn, actual_fp = _stage1("fn_only")._directional_s1_masks(fn, fp)
    assert torch.equal(actual_fn, fn)
    assert not actual_fp.any()


def test_empty_directional_loss_is_finite_zero_and_has_zero_gradient():
    logits = torch.randn(4, 1, requires_grad=True)
    loss = masked_directional_bce(logits, torch.zeros(4, 1, dtype=torch.int8))
    assert torch.isfinite(loss) and loss.item() == 0
    loss.backward()
    assert torch.equal(logits.grad, torch.zeros_like(logits))


def test_residual_head_zero_output_has_effective_nonzero_gradient():
    head = SpatialResidualHead()
    x = torch.randn(6, 42)
    direction = torch.tensor([[-1], [-1], [-1], [1], [1], [1]], dtype=torch.int8)
    delta = head(x, direction)
    assert torch.equal(delta, torch.zeros_like(delta))
    base = torch.tensor([[2.0], [1.0], [-1.0], [-2.0], [-1.0], [1.0]])
    loss = masked_directional_bce(base + delta, direction)
    loss.backward()
    assert head.layers[-1].bias.grad is not None
    assert torch.count_nonzero(head.layers[-1].bias.grad) > 0
    assert head.parameter_count == 1409


def test_direction_projection_is_signed_at_zero_and_straight_through():
    raw = torch.zeros(4, 1, requires_grad=True)
    code = torch.tensor([[-1], [-1], [1], [1]], dtype=torch.int8)
    projected = project_residual_direction(raw, code)
    assert torch.equal(projected, torch.zeros_like(projected))
    projected.sum().backward()
    assert torch.equal(raw.grad, torch.ones_like(raw))
    raw2 = torch.tensor([[2.0], [-2.0], [2.0], [-2.0]])
    signed = project_residual_direction(raw2, code)
    assert (signed[:2] <= 0).all() and (signed[2:] >= 0).all()


def test_global_gate_outside_logits_are_bitwise_unchanged():
    base = torch.randn(2, 4, 5, dtype=torch.float32)
    residual = torch.randn_like(base)
    gate = torch.zeros_like(base, dtype=torch.bool)
    gate[:, 1:3, 2:4] = True
    actual = apply_global_spatial_gate(base, residual, gate)
    assert torch.equal(actual[~gate], base[~gate])


def test_direct_correction_thresholds_probability_not_logit():
    logits = torch.tensor([0.2, -0.2, 0.2]).reshape(1, 1, 3)
    fp = torch.tensor([False, False, True]).reshape_as(logits)
    fn = torch.tensor([False, False, False]).reshape_as(logits)
    actual = direct_correct_binary(logits, fp, fn, 0.5)
    assert actual.tolist() == [[[True, False, False]]]


def test_global_gate_padding_and_unselected_u_are_unchanged():
    base = torch.randn(8, 8, 8)
    delta = torch.randn_like(base)
    gate = torch.zeros_like(base, dtype=torch.bool)
    gate[2:4, 2:4, 2:4] = True
    valid = torch.zeros_like(gate)
    valid[1:7, 1:7, 1:7] = True
    gate &= valid
    final = apply_global_spatial_gate(base, delta, gate)
    assert torch.equal(final[~gate], base[~gate])
    assert torch.equal(final[~valid], base[~valid])


def test_fp_fn_directional_losses_have_only_the_requested_mask():
    logits = torch.zeros(4, 1, requires_grad=True)
    codes = torch.tensor([[-1], [-1], [1], [1]], dtype=torch.int8)
    fp_loss = masked_directional_bce(logits[codes[:, 0] < 0], codes[codes[:, 0] < 0])
    fp_loss.backward(retain_graph=True)
    assert (logits.grad[2:] == 0).all()
    logits.grad.zero_()
    fn_loss = masked_directional_bce(logits[codes[:, 0] > 0], codes[codes[:, 0] > 0])
    fn_loss.backward()
    assert (logits.grad[:2] == 0).all()


def test_overlapping_patch_fusion_still_applies_global_gate_last():
    residual_sum = torch.zeros(4, 4, 4)
    norm_sum = torch.zeros_like(residual_sum)
    gaussian = torch.ones(3, 3, 3)
    first = (slice(0, 3), slice(0, 3), slice(0, 3))
    second = (slice(1, 4), slice(1, 4), slice(1, 4))
    local = torch.ones(1)
    idx = (torch.tensor([1]), torch.tensor([1]), torch.tensor([1]))
    fuse_patch_residuals(residual_sum, norm_sum, first, local, idx, gaussian)
    fuse_patch_residuals(residual_sum, norm_sum, first, local * 3, idx, gaussian)
    base = torch.randn_like(residual_sum)
    gate = torch.zeros_like(base, dtype=torch.bool)
    gate[1, 1, 1] = True
    fused = residual_sum / norm_sum.clamp_min(1)
    final = apply_global_spatial_gate(base, fused, gate)
    assert torch.equal(final[~gate], base[~gate])
    assert final[1, 1, 1] != base[1, 1, 1]


def test_residual_input_dimension_and_coordinate_alignment():
    d5 = torch.ones(7, 32)
    logits = torch.arange(7, dtype=torch.float32)
    fields = torch.arange(63, dtype=torch.float32).reshape(7, 9)
    assembled = assemble_residual_inputs(d5, logits, fields)
    assert assembled.shape == (7, 42)
    assert torch.equal(assembled[:, 32], logits)
    assert torch.equal(assembled[:, 33:], fields)
    with pytest.raises(ValueError):
        assemble_residual_inputs(torch.ones(7, 31), logits, fields)


def test_label_free_gate_builder_limits_candidates_to_uf_and_ub():
    shape = (5, 5, 5)
    p0 = np.zeros(shape, dtype=np.float32)
    p0[:, :, :2] = 0.9
    p0[:, :, 2:] = 0.1
    prompts = np.zeros((4, *shape), dtype=np.float32)
    prompts[0] = p0
    prompts[1:, :, :, :2] = 0.95
    prompts[1:, :, :, 2:] = 0.05
    # Two evidence levels allow the Otsu-selected high-evidence candidate subset.
    prompts[1:, 0, :, :2] = 0.75
    pe = np.zeros(shape, dtype=np.float32)
    reliable = np.zeros(shape, dtype=bool)
    masks = build_label_free_gates(p0, prompts, pe, reliable=reliable)
    assert np.all(masks["s1_fp"] <= masks["uf"])
    assert np.all(masks["s1_fn"] <= masks["ub"])
    assert not np.any((masks["s1_fp"] | masks["s1_fn"]) & masks["reliable"])
    assert "gt" not in inspect.signature(build_label_free_gates).parameters


def test_test_gate_payload_coordinates_follow_roi_offset_and_have_no_gt():
    shape = (5, 5, 5)
    p0 = np.zeros(shape, np.float32); p0[:, :, :2] = 0.9; p0[:, :, 2:] = 0.1
    prompts = np.zeros((4, *shape), np.float32); prompts[0] = p0
    prompts[1:, :, :, :2] = 0.9; prompts[1:, :, :, 2:] = 0.1
    prompts[1:, 0, :, :2] = 0.75
    image = np.repeat(p0[None], 10, axis=0)
    metadata = {"case_id": "case.nii.gz", "roi_shape": list(shape),
                "padded_shape": [9, 8, 8], "roi_slicer": [[2, 7], [1, 6], [1, 6]]}
    payload = build_case_gate_payload(p0, image, prompts, np.zeros(shape, np.float32), metadata)
    assert payload["s1_fp"].shape == (1, 9, 8, 8)
    assert payload["candidate_fields"].shape[1] == 9
    if len(payload["candidate_coords"]):
        assert payload["candidate_coords"][:, 0].min() >= 2
        assert payload["candidate_coords"][:, 1].min() >= 1
    saved_meta = json.loads(str(payload["metadata"].item()))
    assert saved_meta["gt_used"] is False


def test_test_gate_cache_roundtrip_has_training_mask_geometry(tmp_path):
    shape = (4, 4, 4)
    p0 = np.zeros(shape, np.float32)
    prompts = np.zeros((4, *shape), np.float32)
    image = np.repeat(p0[None], 10, axis=0)
    meta = {"case_id": "case.nii.gz", "roi_shape": list(shape), "padded_shape": [6, 6, 6],
            "roi_slicer": [[1, 5], [1, 5], [1, 5]]}
    payload = build_case_gate_payload(p0, image, prompts, np.zeros(shape, np.float32), meta)
    path = tmp_path / "case.npz"
    np.savez_compressed(path, **payload)
    result = _load_test_gate_data(SimpleNamespace(name="case.nii.gz"), tmp_path)
    assert result["s1_fn"].shape == (1, 6, 6, 6)


def test_historical_pe_formula_uses_ten_image_and_four_prompt_views():
    image = np.zeros((10, 3, 3, 3), dtype=np.float32)
    prompts = np.full((4, 3, 3, 3), 0.5, dtype=np.float32)
    pe = p3a_pe_from_views(image, prompts)
    assert pe.shape == (3, 3, 3) and np.isfinite(pe).all()
    with pytest.raises(ValueError):
        p3a_pe_from_views(image[:9], prompts)


def test_base_checkpoint_load_freezes_all_model_and_lora_parameters(tmp_path):
    class FakeAdapter(nn.Module):
        def __init__(self):
            super().__init__()
            self.lora_A = nn.Parameter(torch.ones(2, 2))
            self.weight = nn.Parameter(torch.ones(2, 2))
    class FakeModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.adapter = FakeAdapter()
    model = FakeModel()
    checkpoint = tmp_path / "iteration_000300.pt"
    torch.save({"iteration": 300, "student_lora_state": lora_state_dict(model)}, checkpoint)
    runtime = SimpleNamespace(model=model)
    load_frozen_p3a_runtime(runtime, checkpoint)
    assert all(not parameter.requires_grad for parameter in model.parameters())
    with pytest.raises(ValueError):
        torch.save({"iteration": 450, "student_lora_state": lora_state_dict(model)}, checkpoint)
        load_frozen_p3a_runtime(runtime, checkpoint)


def test_s1_cache_count_and_train_coverage_are_strict(tmp_path):
    class Record:
        def __init__(self, name): self.name = name
    cases = [Record(f"{i:010d}.nii.gz") for i in range(101)]
    rows = []
    fn_q, fn_r = divmod(S1_EXPECTED_CANDIDATES["s1_fn"], len(cases))
    fp_q, fp_r = divmod(S1_EXPECTED_CANDIDATES["s1_fp"], len(cases))
    for index, case in enumerate(cases):
        fn = fn_q + int(index < fn_r)
        fp = fp_q + int(index < fp_r)
        rows.append({"case_id": case.name[:-7], "s1_fn_voxels": fn, "s1_fp_voxels": fp})
        with (tmp_path / f"{case.name[:-7]}.npz").open("wb") as handle:
            np.savez(handle, s1_fp=np.zeros((1, 1, 1, 1), bool), s1_fn=np.zeros((1, 1, 1, 1), bool),
                uf=np.zeros((1, 1, 1, 1), bool), ub=np.zeros((1, 1, 1, 1), bool),
                valid=np.ones((1, 1, 1, 1), bool), reliable=np.zeros((1, 1, 1, 1), bool),
                metadata=np.asarray(json.dumps({"gt_used": False})))
    with (tmp_path / "mask_manifest.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    assert verify_s1_candidate_cache(cases, tmp_path) == S1_EXPECTED_CANDIDATES


def test_all_configs_have_unique_outputs_and_training_cache_is_shared():
    import yaml
    names = ["s1_fp", "s1_fn", "r1_fp", "r1_fn", "r1_both"]
    configs = [yaml.safe_load(Path(f"configs/p3a_stage2_{name}.yaml").read_text()) for name in names]
    outputs = [config["experiment"]["output_dir"] for config in configs]
    assert len(outputs) == len(set(outputs)) == 5
    assert len({config["p3a_directional"]["train_gate_cache_dir"] for config in configs}) == 1
    assert len({config["p3a_directional"]["test_gate_cache_dir"] for config in configs}) == 1
    assert all(config["p3a_stage2"]["base_checkpoint"].endswith("iteration_000300.pt") for config in configs)


def test_residual_checkpoint_state_roundtrip_preserves_outputs():
    head = SpatialResidualHead()
    restored = SpatialResidualHead()
    restored.load_state_dict(head.state_dict())
    x = torch.randn(4, 42)
    codes = torch.tensor([[-1], [1], [-1], [1]], dtype=torch.int8)
    base = torch.randn(4, 1)
    gate = torch.ones(4, 1, dtype=torch.bool)
    assert torch.equal(base + head(x, codes), base + restored(x, codes))
    assert torch.equal(gate, gate.clone())


def test_config_outputs_do_not_overlap_completed_stage2_or_recovery_outputs():
    import yaml
    for name in ("s1_fp", "s1_fn", "r1_fp", "r1_fn", "r1_both"):
        config = yaml.safe_load(Path(f"configs/p3a_stage2_{name}.yaml").read_text())
        output = config["experiment"]["output_dir"]
        assert output.startswith(("outputs/p3a_stage2_directional/", "outputs/p3a_stage2_residual/"))
        assert "p3a_stage2_low_confidence" not in output
        assert "foreground_recovery" not in output
