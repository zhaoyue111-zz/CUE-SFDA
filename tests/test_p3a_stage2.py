from types import SimpleNamespace

import numpy as np
import torch

from cue_sfda.engine.p3a_stage2 import (
    _directional_consensus,
    _masked_soft_interval_loss,
    _otsu_high,
    prepare_stage2_masks,
)
from cue_sfda.method.losses import balanced_masked_binary_cross_entropy, masked_soft_dice_loss


def test_stage2_consensus_supports_bidirectional_correction_only_inside_region():
    shape = (4, 4, 4)
    uf = np.zeros(shape, dtype=bool)
    ub = np.zeros(shape, dtype=bool)
    uf[1, 1, :4] = True
    ub[2, 2, :4] = True
    views = np.zeros((3, *shape), dtype=np.float32)
    views[:, 1, 1, :4] = np.array([[0.05, 0.2, 0.3, 0.45]] * 3)
    views[:, 2, 2, :4] = np.array([[0.55, 0.7, 0.8, 0.95]] * 3)
    fp, _ = _directional_consensus(uf, views, False, 2)
    fn, _ = _directional_consensus(ub, views, True, 2)
    assert fp.any() and fn.any()
    assert np.all(~fp | uf)
    assert np.all(~fn | ub)


def test_stage2_otsu_degenerate_support_conservatively_ignores():
    pool = np.ones((2, 2, 2), dtype=bool)
    score = np.full(pool.shape, 0.5, dtype=np.float32)
    assert not _otsu_high(pool, score).any()
    assert not _otsu_high(np.zeros_like(pool), np.arange(8).reshape(pool.shape)).any()


def test_stage2_interval_inside_has_zero_loss_and_zero_gradient():
    probability = torch.tensor([0.25, 0.5, 0.75], requires_grad=True)
    lower = torch.tensor([0.2, 0.4, 0.7])
    upper = torch.tensor([0.3, 0.6, 0.8])
    mask = torch.ones_like(probability, dtype=torch.bool)
    loss = _masked_soft_interval_loss(probability, lower, upper, (mask,))
    loss.backward()
    assert loss.item() == 0.0
    assert torch.equal(probability.grad, torch.zeros_like(probability))


def test_stage2_s0_high_loss_is_original_probability_p3a_bce_plus_dice():
    probability = torch.tensor([[[[[0.1, 0.8, 0.4, 0.9]]]]], requires_grad=True)
    target = torch.tensor([[[[[0.0, 1.0, 0.25, 0.75]]]]])
    reliable = torch.tensor([[[[[1.0, 1.0, 0.0, 1.0]]]]])
    old = balanced_masked_binary_cross_entropy(probability, target, reliable)
    dice = masked_soft_dice_loss(probability, target, reliable)
    loss = old + dice + probability.sum() * 0.0  # S0 has L_low=0.
    expected = balanced_masked_binary_cross_entropy(probability, target, reliable) + masked_soft_dice_loss(probability, target, reliable)
    assert torch.equal(loss, expected)


def test_stage2_mask_preparation_partitions_valid_roi_and_excludes_padding(tmp_path):
    probability_dir = tmp_path / "prob"
    pe_dir = tmp_path / "pe"
    mask_dir = tmp_path / "p3a"
    cache_dir = tmp_path / "cache"
    for path in (probability_dir, pe_dir, mask_dir):
        path.mkdir()
    roi_bounds = [[1, 4], [0, 4], [1, 5]]
    roi = tuple(slice(*bounds) for bounds in roi_bounds)
    padded_shape = (4, 5, 6)
    shape = (3, 4, 4)
    p0 = np.zeros(shape, dtype=np.float32)
    p0[0, 0, :] = 0.8
    image_views = np.stack([np.linspace(0.05 + i * 0.01, 0.95 - i * 0.01, np.prod(shape), dtype=np.float32).reshape(shape) for i in range(10)])
    prompt_views = np.stack([np.linspace(0.03 + i * 0.02, 0.97 - i * 0.02, np.prod(shape), dtype=np.float32).reshape(shape) for i in range(4)])
    metadata = {"roi_slicer": roi_bounds, "roi_shape": shape, "padded_shape": padded_shape}
    np.savez_compressed(
        probability_dir / "case.npz", original=p0[None], image_views=image_views,
        prompt_views=prompt_views, metadata=np.asarray(__import__("json").dumps(metadata)),
    )
    reliable = np.zeros((1, *padded_shape), dtype=bool)
    reliable[0, 1:3, 0:2, 1:4] = True
    np.savez_compressed(
        mask_dir / "case.npz", mask=reliable,
        metadata=np.asarray(__import__("json").dumps(metadata)),
    )
    config = {"otsu_self_training": {"source_probability_dir": str(probability_dir), "pixel_pe_cache_dir": str(pe_dir)}}
    rows = prepare_stage2_masks(config, [SimpleNamespace(name="case.nii.gz")], mask_dir, cache_dir)
    assert len(rows) == 1
    with np.load(cache_dir / "case.npz", allow_pickle=False) as z:
        valid = z["valid"][0]
        reliable = z["reliable"][0]
        uf, ub = z["uf"][0], z["ub"][0]
        all_low = z["s1_fn"][0] | z["s1_fp"][0]
        s4 = z["s4_mask"]
        assert np.all(reliable <= valid)
        assert not np.any(reliable & (uf | ub))
        assert np.array_equal(valid, reliable | uf | ub)
        assert not np.any(all_low & ~valid)
        assert not np.any(s4 & ~valid[None, None])
        assert not valid[0].any() and not valid[:, -1].any() and not valid[:, :, 0].any()
        assert np.all(z["lower"] <= z["upper"] + 1e-6)


def test_validation_quality_group_does_not_become_training_group():
    from cue_sfda.engine.ema_self_training import METRICS, _evaluation_rows

    values = {"validation_case.nii.gz": {
        **{metric: 0.5 for metric in METRICS},
        "predicted_voxels": 10, "predicted_volume_mm3": 10.0,
        "empty_prediction": 0,
    }}
    summary, cases = _evaluation_rows(
        30, "student", values, {"validation_case.nii.gz": {"test", "high"}}
    )
    assert {row["group"] for row in summary} == {"high", "test", "all"}
    assert cases[0]["group"] == "high;test"
