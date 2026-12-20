import math

import torch
import torch.nn.functional as F

from cue_sfda.engine.local_dice_training import masked_channel_mean
from cue_sfda.engine.p3a_refreshed_supervision import compute_refreshed_patch_losses


def test_candidate_only_n1_loss_updates_without_reliable_foreground():
    logits = torch.tensor(
        [[[[[-2.0, 2.0]]], [[[-2.0, 2.0]]], [[[-2.0, 2.0]]], [[[-2.0, 2.0]]]]],
        requires_grad=True,
    )
    probability = torch.sigmoid(logits).mean(dim=1, keepdim=True)
    log_p = torch.logsumexp(F.logsigmoid(logits), dim=1, keepdim=True) - math.log(4.0)
    log_1mp = torch.logsumexp(F.logsigmoid(-logits), dim=1, keepdim=True) - math.log(4.0)
    teacher = torch.full_like(probability, 0.5)
    reliable = torch.zeros_like(probability, dtype=torch.bool)
    fn = torch.tensor([[[[[True, False]]]]])
    fp = torch.tensor([[[[[False, True]]]]])

    losses = compute_refreshed_patch_losses(
        "N1", probability, teacher, reliable, fn, fp, False, .5, 1.0, 1.0,
        mixture_log_p=log_p, mixture_log_1mp=log_1mp, allow_low_without_high=True,
    )
    assert losses["mode"] == "low"
    assert losses["loss_high"].item() == 0.0
    assert losses["loss_low"].item() > 0.0
    losses["loss_low"].backward()
    assert torch.all(logits.grad[..., 0] < 0)  # FN pushes logits upward.
    assert torch.all(logits.grad[..., 1] > 0)  # FP pushes logits downward.


def test_masked_pool_preserves_channel_axis_and_query_gradient():
    features = torch.tensor(
        [[[[[1.0, 3.0, 5.0, 7.0]]], [[[10.0, 30.0, 50.0, 70.0]]]]],
        requires_grad=True,
    )
    mask = torch.tensor([[[[[True, False, True, False]]]]])
    pooled = masked_channel_mean(features, mask)
    assert torch.equal(pooled, torch.tensor([3.0, 30.0]))

    query = torch.tensor([2.0, 5.0], requires_grad=True)
    descriptor = F.normalize(F.normalize(pooled, dim=0) * F.normalize(query, dim=0), dim=0)
    ref = torch.tensor([0.6, 0.8])
    loss = 1.0 - F.cosine_similarity(descriptor[None], ref[None]).mean()
    loss.backward()
    assert query.grad is not None and torch.linalg.vector_norm(query.grad) > 0
