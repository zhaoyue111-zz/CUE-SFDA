import numpy as np
import torch
import json

from cue_sfda.engine.local_dice_mechanisms import (
    cross_prompt_teacher,
    interval_candidate_loss,
    interval_bernoulli_kl,
    interval_bernoulli_kl_from_log_probs,
    interval_slack,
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


def test_interval_log_probability_gradients_at_extreme_logits():
    logits = torch.tensor([-40.0, 40.0], requires_grad=True)
    log_p = torch.nn.functional.logsigmoid(logits)
    log_not_p = torch.nn.functional.logsigmoid(-logits)
    probability = torch.sigmoid(logits)
    target = torch.tensor([0.7, 0.3])
    loss = interval_bernoulli_kl_from_log_probs(target, log_p, log_not_p).sum()
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(logits.grad).all()
    assert logits.grad[0] < 0 and logits.grad[1] > 0


def test_interval_slack_does_not_decrease_with_lower_quality_or_reliability():
    reliability = torch.tensor([0.2, 0.8])
    strict = interval_slack(1.0, reliability)
    lower_quality = interval_slack(0.5, reliability)
    lower_reliability = interval_slack(1.0, reliability * 0.5)
    assert torch.all(lower_quality >= strict)
    assert torch.all(lower_reliability >= strict)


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


def test_component_matching_promotes_alternative_only_region():
    prompts = np.zeros((4, 8, 8, 8), dtype=np.float32)
    images = np.zeros((3, 8, 8, 8), dtype=np.float32)
    # No standard-prompt foreground. An alternate prompt and two image views
    # independently support a small candidate, which must remain eligible.
    prompts[1, 2, 2, 2] = prompts[2, 2, 2, 2] = 0.9
    images[0, 2, 2, 2] = images[1, 2, 2, 2] = 0.9
    ids, rows = match_candidate_regions(prompts, images)
    assert len(rows) == 1
    assert rows[0].prompt_support >= 2 and rows[0].image_support >= 2
    assert ids[2, 2, 2] == rows[0].region_id


def test_region_frontier_has_zero_gradient_inside_mass_range():
    p = torch.full((1, 1, 1, 1, 2), 0.5, requires_grad=True)
    frozen = torch.full((3, 1, 1, 1, 2), 0.5)
    region = torch.ones_like(p, dtype=torch.bool)
    loss = region_frontier_loss(p, frozen, region, region)
    loss.backward()
    assert loss.item() == 0.0 and torch.equal(p.grad, torch.zeros_like(p))


def test_region_frontier_excludes_padding_outside_valid_uncertain_roi():
    p = torch.tensor([[[[[0.9, 0.0]]]]], requires_grad=True)
    frozen = torch.tensor([[[[[0.2, 1.0]]]], [[[[0.2, 1.0]]]]])
    region = torch.ones_like(p, dtype=torch.bool)
    uncertain = torch.tensor([[[[[True, False]]]]])
    loss = region_frontier_loss(p, frozen, region, uncertain, slack=0.1)
    loss.backward()
    assert loss.item() > 0.0
    assert p.grad[0, 0, 0, 0, 0] > 0
    assert p.grad[0, 0, 0, 0, 1] == 0
    p2 = torch.tensor([[[[[0.9, 0.99]]]]])
    loss2 = region_frontier_loss(p2, frozen, region, uncertain, slack=0.1)
    assert torch.equal(loss.detach(), loss2.detach())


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
    assert changed[3, 4, 3] == image[3, 4, 3]  # 1 mm remains inside the physical guard.
    assert changed[4, 3, 3] > image[4, 3, 3]  # 3 mm axial offset is in smooth transition
    assert changed[3, 6, 3] > image[3, 6, 3]
    assert np.isfinite(weight).all()


def test_not_applicable_distance_metrics_are_strict_json_values():
    from lab_local_dice_train import _summarize_case_rows

    rows = [{"case": "a", "Dice": 0.5, "mIoU": 0.4, "Precision": 0.5, "Recall": 0.5,
             "HD95": None, "ASD": None, "HD95_valid": 0, "ASD_valid": 0,
             "empty_prediction": 1, "predicted_voxels": 0, "predicted_volume_mm3": 0.0}]
    summary = _summarize_case_rows(rows, 0)
    encoded = json.dumps(summary, allow_nan=False)
    assert json.loads(encoded)["HD95"] is None
