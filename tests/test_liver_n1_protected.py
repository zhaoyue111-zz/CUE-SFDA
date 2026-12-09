from __future__ import annotations

import csv

import numpy as np
import torch

from cue_sfda.engine.liver_n1_protected import (
    ProtectedSourceCache,
    outside_source_loss,
    patch_foreground_volume_loss,
    protected_high_bce,
    reliable_background_loss,
    split_train_validation,
)


def test_foreground_multiplier_changes_gradient_and_weight_one_is_balanced():
    logits = torch.tensor([[[[[0.0, 0.0, 0.0, 0.0]]]]], requires_grad=True)
    target = torch.tensor([[[[[1.0, 1.0, 0.0, 0.0]]]]])
    reliability = torch.ones_like(target)
    base = protected_high_bce(logits, target, reliability, 1.0, balanced=True)
    weighted = protected_high_bce(logits, target, reliability, 2.0, balanced=True)
    assert torch.allclose(base, torch.tensor(np.log(2.0), dtype=base.dtype))
    base_grad = torch.autograd.grad(base, logits, retain_graph=True)[0]
    weighted_grad = torch.autograd.grad(weighted, logits)[0]
    assert not torch.allclose(base_grad, weighted_grad)


def test_optional_losses_mask_voxels_and_skip_empty_or_low_quality_source():
    logits = torch.full((1, 1, 2, 2, 2), 2.0, requires_grad=True)
    mask = torch.zeros_like(logits, dtype=torch.bool)
    mask[..., 0, 0, 0] = True
    bg_loss, count = reliable_background_loss(logits, mask)
    assert count == 1 and bg_loss.item() > 0
    allowed = torch.ones_like(mask)
    allowed[..., 1, 1, 1] = False
    spatial, spatial_count = outside_source_loss(logits, allowed, torch.ones_like(mask))
    assert spatial_count == 1 and spatial.item() > 0
    low_source = torch.zeros_like(logits)
    _, _, active = patch_foreground_volume_loss(logits, low_source, margin=0.15)
    assert not active
    source = torch.full_like(logits, 0.5)
    loss, ratio, active = patch_foreground_volume_loss(
        logits, source, margin=0.0, minimum_source_voxels=1
    )
    assert active and ratio > 1.0 and loss.item() > 0
    loss.backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()
    # A high padded-region probability is excluded from the volume numerator.
    padded_logits = torch.full((1, 1, 1, 1, 4), 8.0)
    padded_source = torch.zeros_like(padded_logits)
    padded_source[..., :2] = 0.5
    valid = torch.zeros_like(padded_logits, dtype=torch.bool)
    valid[..., :2] = True
    pad_loss, pad_ratio, active = patch_foreground_volume_loss(
        padded_logits, padded_source, margin=0.0, minimum_source_voxels=1, valid_region=valid
    )
    assert active and 1.9 < pad_ratio < 2.01 and pad_loss.item() > 0.0


def test_reliable_background_boost_reweights_existing_bce_without_extra_term():
    logits = torch.zeros((1, 1, 1, 1, 3), requires_grad=True)
    target = torch.zeros_like(logits)
    target[..., 2] = 1.0
    reliability = torch.ones_like(target)
    focus = torch.zeros_like(target, dtype=torch.bool)
    focus[..., 0] = True
    loss = protected_high_bce(
        logits, target, reliability, 1.0, balanced=True,
        background_focus=focus, background_boost=1.0,
    )
    grad = torch.autograd.grad(loss, logits)[0]
    assert torch.all(grad[..., 0] > grad[..., 1])
    assert grad[..., 2] < 0


def test_internal_validation_is_deterministic_and_stratified(tmp_path):
    class Case:
        def __init__(self, name):
            self.name = name

    cases = [Case(f"c{i:03d}.nii.gz") for i in range(40)]
    route_path = tmp_path / "route.csv"
    with route_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["case_id", "assigned_branch"])
        writer.writeheader()
        for i, case in enumerate(cases):
            writer.writerow({"case_id": case.name, "assigned_branch": "high" if i < 20 else "low"})
    fit1, val1, names1 = split_train_validation(cases, route_path, seed=7, validation_high=4, validation_low=3)
    fit2, val2, names2 = split_train_validation(cases, route_path, seed=7, validation_high=4, validation_low=3)
    assert names1 == names2 and [c.name for c in val1] == [c.name for c in val2]
    assert len(fit1) == len(fit2) == 33 and len(val1) == len(val2) == 7
    assert sum(c.name in names1 for c in cases[:20]) == 4
    assert sum(c.name in names1 for c in cases[20:]) == 3


def test_protected_source_cache_pads_source_and_valid_roi_consistently(tmp_path):
    class Case:
        name = "case.nii.gz"

    source_dir = tmp_path / "source"
    maps = tmp_path / "maps"
    (maps / "reliable_background").mkdir(parents=True)
    source_dir.mkdir()
    roi_bounds = [[1, 3], [0, 2], [1, 3]]
    metadata = {"case_id": "case.nii.gz", "padded_shape": [4, 2, 4], "roi_shape": [2, 2, 2], "roi_slicer": roi_bounds}
    np.savez_compressed(source_dir / "case.npz", original=np.ones((1, 2, 2, 2), np.float32), metadata=np.asarray(__import__("json").dumps(metadata)))
    np.savez_compressed(maps / "reliable_background/case.npz", reliable_background=np.zeros((4, 2, 4), bool), metadata=np.asarray(__import__("json").dumps(metadata)))
    cache = ProtectedSourceCache(maps, source_dir, [Case()])
    slicer = (slice(0, 4), slice(0, 2), slice(0, 4))
    p0 = cache.original_patch(Case(), slicer, "cpu")
    valid = cache.valid_patch(Case(), slicer, "cpu")
    assert p0.shape == valid.shape == (1, 1, 4, 2, 4)
    assert int((p0 > 0).sum()) == int(valid.sum()) == 8
    assert torch.equal(p0.bool(), valid)
