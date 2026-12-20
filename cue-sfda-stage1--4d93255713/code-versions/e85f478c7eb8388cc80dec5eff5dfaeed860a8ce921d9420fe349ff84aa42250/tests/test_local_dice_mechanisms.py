import numpy as np
import torch

from cue_sfda.engine.local_dice_mechanisms import (
    cross_prompt_teacher,
    interval_candidate_loss,
    interval_bernoulli_kl,
    local_dice_directional_reliability,
    match_candidate_regions,
    midrank_quality,
    protected_style_intervention,
    region_frontier_loss,
)


def test_midrank_quality_handles_ties_and_empty_cases():
    q = midrank_quality({"a": 1.0, "b": 2.0, "c": 2.0, "d": 4.0}, {"d"})
    assert q == {"a": 0.0, "b": 0.75, "c": 0.75, "d": 0.0}


def test_interval_kl_zero_inside_and_correct_outside_gradient():
    inside = torch.tensor([[[[[0.5]]]]], requires_grad=True)
    loss = interval_bernoulli_kl(inside, torch.tensor([[[[[0.4]]]]]),
                                 torch.tensor([[[[[0.6]]]]]), torch.ones_like(inside, dtype=torch.bool))
    loss.backward()
    assert loss.item() == 0.0 and inside.grad.item() == 0.0
    fn = torch.tensor([[[[[0.4]]]]], requires_grad=True)
    fn_loss = interval_bernoulli_kl(fn, torch.tensor([[[[[0.7]]]]]), torch.ones_like(fn),
                                    torch.ones_like(fn, dtype=torch.bool))
    fn_loss.backward()
    assert fn.grad.item() < 0.0
    fp = torch.tensor([[[[[0.6]]]]], requires_grad=True)
    fp_loss = interval_bernoulli_kl(fp, torch.zeros_like(fp), torch.tensor([[[[[0.3]]]]]),
                                    torch.ones_like(fp, dtype=torch.bool))
    fp_loss.backward()
    assert fp.grad.item() > 0.0


def test_interval_candidate_abstention_keeps_original_denominator():
    probability = torch.tensor([[[[[0.55, 0.55]]]]], requires_grad=True)
    prompts = torch.zeros((1, 4, 1, 1, 2))
    prompts[:, 1:4, :, :, 0] = 0.65
    prompts[:, 1:4, :, :, 1] = 0.20
    rel_fg = torch.ones_like(probability)
    rel_bg = torch.zeros_like(probability)
    fn = torch.ones_like(probability, dtype=torch.bool)
    fp = torch.zeros_like(fn)
    loss = interval_candidate_loss(probability, prompts, rel_fg, rel_bg, fn, fp, 1.0)
    # The second voxel abstains; its zero contribution still occupies half of FN's denominator.
    single = interval_bernoulli_kl(probability[..., :1], torch.full_like(probability[..., :1], 0.60),
                                  torch.ones_like(probability[..., :1]), torch.ones_like(fn[..., :1]))
    assert torch.allclose(loss, single / 2)
    loss.backward()
    assert probability.grad[..., 0].item() < 0 and probability.grad[..., 1].item() == 0


def test_cross_prompt_teacher_excludes_student_and_detaches():
    p = torch.arange(4.0).reshape(1, 4, 1, 1, 1).requires_grad_()
    target = cross_prompt_teacher(p, student_prompt=2, quality_q=0.5)
    assert torch.allclose(target, torch.tensor([[[[[4.0 / 3.0]]]]]))
    assert not target.requires_grad
    weighted = cross_prompt_teacher(p.expand(1, 4, 3, 3, 3), 2, 0.5, hierarchical=True)
    assert torch.isfinite(weighted).all() and not weighted.requires_grad


def test_directional_local_dice_reliability_is_finite_on_roi_views():
    image = np.linspace(0.1, 0.9, 2 * 5 * 5 * 5, dtype=np.float32).reshape(2, 5, 5, 5)
    prompt = image[:1].repeat(4, axis=0)
    foreground, background = local_dice_directional_reliability(image, prompt)
    assert foreground.shape == image.shape[1:] == background.shape
    assert np.isfinite(foreground).all() and np.isfinite(background).all()


def test_component_matching_is_deterministic_and_keeps_small_regions_and_empty():
    prompts = np.zeros((4, 5, 5, 5), dtype=np.float32)
    images = np.zeros((3, 5, 5, 5), dtype=np.float32)
    prompts[0, 0, 0, 0] = prompts[0, 4, 4, 4] = 0.9
    prompts[1:, 0, 0, 0] = prompts[1:, 4, 4, 4] = 0.9
    images[:, 0, 0, 0] = images[:, 4, 4, 4] = 0.9
    ids1, rows1 = match_candidate_regions(prompts, images)
    ids2, rows2 = match_candidate_regions(prompts, images)
    assert np.array_equal(ids1, ids2) and rows1 == rows2
    assert len(rows1) == 2 and all(row.prompt_support >= 2 and row.image_support >= 2 for row in rows1)
    empty_ids, empty_rows = match_candidate_regions(np.zeros_like(prompts), np.zeros_like(images))
    assert not empty_ids.any() and empty_rows == []


def test_region_frontier_has_zero_gradient_inside_mass_range():
    p = torch.full((1, 1, 1, 1, 2), 0.5, requires_grad=True)
    frozen = torch.full((3, 1, 1, 1, 2), 0.5)
    region = torch.ones_like(p, dtype=torch.bool)
    loss = region_frontier_loss(p, frozen, region, region)
    loss.backward()
    assert loss.item() == 0.0 and torch.equal(p.grad, torch.zeros_like(p))


def test_protected_style_guard_uses_physical_spacing_and_preserves_values():
    image = np.ones((7, 7, 7), dtype=np.float32)
    valid = np.ones_like(image, dtype=bool)
    foreground = np.zeros_like(valid)
    foreground[3, 3, 3] = True
    changed, weight = protected_style_intervention(
        image, valid, foreground, (3.0, 1.0, 1.0), 1.1, 0.05,
        radius_mm=2.0, transition_mm=3.0,
    )
    assert changed[foreground][0] == image[foreground][0]
    assert changed[4, 3, 3] > image[4, 3, 3]  # 3 mm axial offset is in smooth transition
    assert changed[3, 6, 3] > image[3, 6, 3]
    assert np.isfinite(weight).all()
