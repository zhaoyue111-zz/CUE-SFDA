import csv
import json

import numpy as np
import torch

from cue_sfda.engine.dwi_feature_training import (
    candidate_masks,
    fixed_gradient_reference,
    feature_region_loss,
    fit_case_balanced_head,
    relative_feature_maps,
    sample_case_descriptors,
    sha256,
    subtract_conflicting_background,
)


def _case_samples(seed: int, count: int = 64):
    rng = np.random.default_rng(seed)
    negative = rng.normal(loc=(-1.0, 0.0), scale=0.15, size=(count, 2))
    positive = rng.normal(loc=(1.0, 0.0), scale=0.15, size=(count, 2))
    return np.concatenate((negative, positive)).astype(np.float32), np.concatenate((
        np.zeros(count, dtype=np.int8), np.ones(count, dtype=np.int8)))


def test_relative_multiscale_features_and_case_balanced_sampling_preserve_geometry():
    valid = torch.ones((1, 1, 8, 8, 8))
    first = torch.arange(512, dtype=torch.float32).reshape(1, 1, 8, 8, 8)
    second = torch.cat((first, first * 0.5), dim=1)
    maps = relative_feature_maps((first, second), valid, (1.0, 1.0, 1.0))
    assert len(maps) == 2
    assert maps[0].shape == first.shape
    assert maps[1].shape == second.shape
    assert torch.isfinite(maps[0]).all()

    positive = torch.zeros_like(valid)
    negative = torch.zeros_like(valid)
    positive[..., :4, :, :] = 1
    negative[..., 4:, :, :] = 1
    x, y = sample_case_descriptors(maps, positive, negative, maximum_per_class=8, seed=7)
    assert x.shape == (16, 3)
    assert int((y == 1).sum()) == int((y == 0).sum()) == 8


def test_case_held_out_discriminator_calibrates_and_selects_only_confident_regions():
    samples = {f"case-{index}": _case_samples(index) for index in range(4)}
    head = fit_case_balanced_head(samples)
    assert head.training_case_count == 4
    assert head.oof_metrics["fold"] == "leave_one_case_out"
    assert head.oof_metrics["auroc"] > 0.99
    assert head.oof_metrics["auprc"] > 0.99
    assert head.oof_metrics["thresholds_separable"] is True
    score = head.score(samples["case-0"][0])
    assert score.shape == (128,)
    prediction = np.full((128,), 0.9, dtype=np.float32)
    prediction[64:] = 0.1
    valid = np.ones((128,), dtype=bool)
    fg, bg = candidate_masks(score, prediction, valid,
                             positive_threshold=head.positive_threshold,
                             negative_threshold=head.negative_threshold)
    assert not fg[:64].any()
    assert fg[64:].all()
    assert bg[:64].all()
    assert not bg[64:].any()


def test_feature_loss_normalizes_positive_and_negative_regions_separately():
    logits = torch.zeros((1, 1, 1, 1, 64), requires_grad=True)
    positive = torch.zeros_like(logits, dtype=torch.bool)
    negative = torch.zeros_like(positive)
    positive[..., :4] = True
    negative[..., 4:] = True
    positive_target = torch.full_like(logits, 0.9)
    negative_target = torch.full_like(logits, 0.1)
    loss, details = feature_region_loss(logits, positive, negative,
                                        positive_target, negative_target)
    loss.backward()
    assert details["positive_voxels"] == 4
    assert details["negative_voxels"] == 60
    assert torch.isfinite(logits.grad).all()
    assert torch.all(logits.grad[..., :4] < 0)
    assert torch.all(logits.grad[..., 4:] > 0)


def test_empty_feature_candidates_leave_the_auxiliary_loss_inactive():
    logits = torch.zeros((1, 1, 2, 2, 2), requires_grad=True)
    empty = torch.zeros_like(logits, dtype=torch.bool)
    targets = torch.full_like(logits, 0.5)
    loss, details = feature_region_loss(logits, empty, empty, targets, targets)
    assert details["active"] is False
    assert details["positive_voxels"] == details["negative_voxels"] == 0
    assert float(loss.detach()) == 0.0


def test_conflict_mask_only_removes_real_reliable_background():
    reliable_background = np.array([True, True, False, False])
    candidates = np.array([True, False, True, False])
    updated, detail = subtract_conflicting_background(reliable_background, candidates)
    np.testing.assert_array_equal(updated, [False, True, False, False])
    assert detail["reliable_background_removed"] == 1
    assert detail["changed_n1_background"] is True


def test_fixed_gradient_reference_is_case_balanced_and_hash_bound(tmp_path):
    lab = tmp_path / "DWI_P_Split"
    lab.mkdir()
    checkpoint = lab / "best.ckpt"
    checkpoint.write_bytes(b"frozen-best")
    (lab / "resolved_config.json").write_text("{}\n")
    records = [
        {"case_id": "a", "optimizer_step_executed": 1, "effective_patches": 2,
         "paired_auxiliary": None, "base_recovery_gradient_norms": {"recovery": 10}},
        {"case_id": "a", "optimizer_step_executed": 1, "effective_patches": 2,
         "paired_auxiliary": None, "base_recovery_gradient_norms": {"recovery": 30}},
        {"case_id": "b", "optimizer_step_executed": 1, "effective_patches": 1,
         "paired_auxiliary": None, "base_recovery_gradient_norms": {"recovery": 8}},
        {"case_id": "b", "optimizer_step_executed": 1, "effective_patches": 1,
         "paired_auxiliary": {"active": True}, "base_recovery_gradient_norms": {"recovery": 100}},
        {"case_id": "c", "optimizer_step_executed": 0, "effective_patches": 1,
         "paired_auxiliary": None, "base_recovery_gradient_norms": {"recovery": 100}},
    ]
    (lab / "training.jsonl").write_text("".join(json.dumps(row) + "\n" for row in records))
    route = tmp_path / "case_route.csv"
    with route.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=("case_id", "split", "assigned_branch", "empty_prediction"))
        writer.writeheader()
        writer.writerows([
            {"case_id": "a", "split": "train", "assigned_branch": "low", "empty_prediction": 0},
            {"case_id": "b", "split": "train", "assigned_branch": "low", "empty_prediction": 0},
            {"case_id": "c", "split": "train", "assigned_branch": "low", "empty_prediction": 0},
            {"case_id": "high", "split": "train", "assigned_branch": "high", "empty_prediction": 0},
            {"case_id": "val", "split": "validation", "assigned_branch": "low", "empty_prediction": 0},
        ])
    (lab / "done.json").write_text(json.dumps({
        "status": "completed", "group": "DWI_P_Split",
        "best_checkpoint_path": str(checkpoint),
        "best_checkpoint_sha256": sha256(checkpoint),
    }))

    result = fixed_gradient_reference(lab, route)
    assert result["reference_norm"] == 9.0
    assert result["case_count"] == 2
    assert result["row_count"] == 3
    assert result["per_case_reference_norms"] == {"a": 10.0, "b": 8.0}
    assert result["source_hashes"]["best_checkpoint"] == sha256(checkpoint)
