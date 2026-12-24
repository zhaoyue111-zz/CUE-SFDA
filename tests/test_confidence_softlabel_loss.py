import torch

from cue_sfda.engine.single_dice import (
    bim_confidence,
    binary_entropy_confidence,
    single_student_loss,
)


def test_confidence_maps_have_the_expected_endpoints_and_midpoint():
    probability = torch.tensor([0.0, 0.25, 0.5, 0.75, 1.0])
    entropy = binary_entropy_confidence(probability)
    bim = bim_confidence(probability)
    assert torch.allclose(entropy, torch.tensor([1.0, 0.1887219, 0.0, 0.1887219, 1.0]), atol=1e-6)
    assert torch.allclose(bim, torch.tensor([1.0, 2 / 3, 0.0, 2 / 3, 1.0]), atol=1e-6)


def test_all_groups_are_finite_when_student_probability_matches_soft_target():
    target = torch.tensor([0.15, 0.31, 0.48, 0.62, 0.85])
    logits = torch.logit(target).detach().requires_grad_(True)
    uncertainty = torch.tensor([0.1, 0.2, 0.3, 0.4, 0.5])
    valid = torch.ones_like(target)
    for variant in ("A", "B", "C", "D", "E", "S_BCE"):
        loss, parts = single_student_loss(logits, target, uncertainty, valid, variant=variant)
        gradient = torch.autograd.grad(loss, logits, retain_graph=True)[0]
        assert torch.isfinite(loss)
        assert torch.isfinite(parts["bce"])
        assert torch.isfinite(parts["dice"])
        assert torch.isfinite(gradient).all()


def test_s_bce_omits_dice_term():
    target = torch.tensor([0.2, 0.35, 0.49, 0.7])
    logits = torch.logit(torch.tensor([0.15, 0.4, 0.54, 0.65])).requires_grad_(True)
    uncertainty = torch.tensor([0.1, 0.2, 0.3, 0.4])
    loss, parts = single_student_loss(
        logits, target, uncertainty, torch.ones_like(target), variant="S_BCE"
    )
    assert torch.isfinite(loss)
    assert parts["dice"].item() == 0.0
    assert torch.equal(loss, parts["bce"])


def test_missing_class_and_zero_effective_weight_have_finite_zero_gradient():
    target = torch.full((4,), 0.8)
    logits = torch.zeros_like(target, requires_grad=True)
    uncertainty = torch.zeros_like(target)
    valid = torch.ones_like(target)
    loss, _ = single_student_loss(logits, target, uncertainty, valid, variant="D")
    assert torch.isfinite(loss)

    zero_logits = torch.zeros_like(target, requires_grad=True)
    zero_loss, parts = single_student_loss(
        zero_logits, target, uncertainty, torch.zeros_like(valid), variant="D"
    )
    gradient = torch.autograd.grad(zero_loss, zero_logits)[0]
    assert zero_loss.item() == 0.0
    assert parts["weight_sum"].item() == 0.0
    assert torch.equal(gradient, torch.zeros_like(gradient))


def test_target_and_uncertainty_do_not_receive_gradients():
    target = torch.tensor([0.2, 0.8], requires_grad=True)
    uncertainty = torch.tensor([0.1, 0.2], requires_grad=True)
    logits = torch.zeros_like(target, requires_grad=True)
    loss, _ = single_student_loss(logits, target, uncertainty, torch.ones_like(target), variant="B")
    loss.backward()
    assert target.grad is None
    assert uncertainty.grad is None
    assert logits.grad is not None
