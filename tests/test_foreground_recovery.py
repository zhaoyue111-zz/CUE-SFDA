import numpy as np
import torch

from cue_sfda.method.losses import (
    balanced_masked_binary_cross_entropy,
    balanced_masked_one_sided_candidate_bce,
)
from cue_sfda.method.foreground_recovery import (
    build_multiview_candidates,
    random_walker_candidate_support,
    visual_nearest_neighbor_score,
)


def _views(shape=(8, 8, 8)):
    original = np.zeros(shape, dtype=np.float32)
    images = np.zeros((10, *shape), dtype=np.float32)
    prompts = np.zeros((4, *shape), dtype=np.float32)
    images[:, 2:4, 2:4, 2:4] = 0.9
    prompts[:, 4:6, 4:6, 4:6] = 0.9
    reliable = np.ones(shape, dtype=bool)
    return original, images, prompts, reliable


def test_m1_candidates_are_disjoint_by_source_and_do_not_select_degenerate_scores():
    original, images, prompts, reliable = _views()
    masks = build_multiview_candidates(original, images, prompts, reliable, "M1b")
    assert not np.any(masks.image_only & masks.prompt_only)
    assert not np.any(masks.both & (masks.image_only | masks.prompt_only))
    assert masks.image_only.sum() == 8
    assert masks.prompt_only.sum() == 8
    assert not masks.selected.any()  # constant within each source group => conservative fallback


def test_balanced_candidate_score_selects_only_candidates():
    original, images, prompts, reliable = _views()
    images[0, 4:6, 4:6, 4:6] = 0.8
    masks = build_multiview_candidates(original, images, prompts, reliable, "M1a")
    assert np.all(masks.selected <= masks.candidate)
    assert masks.candidate.sum() == 16


def test_chunked_nearest_neighbor_score_matches_cosine_difference():
    candidate = np.asarray([[1, 0], [0, 1], [1, 1]], dtype=np.float32)
    foreground = np.asarray([[1, 0], [0.8, 0.2]], dtype=np.float32)
    background = np.asarray([[0, 1]], dtype=np.float32)
    scores = visual_nearest_neighbor_score(candidate, foreground, background, chunk_size=1)
    assert scores[0] > 0.9
    assert scores[1] < -0.7
    assert np.isfinite(scores).all()


def test_sparse_random_walker_only_labels_candidate_nodes():
    shape = (1, 1, 5)
    candidate = np.zeros(shape, dtype=bool)
    candidate[0, 0, 1:4] = True
    foreground = np.zeros(shape, dtype=bool)
    foreground[0, 0, 0] = True
    background = np.zeros(shape, dtype=bool)
    background[0, 0, 4] = True
    features = np.ones((*shape, 2), dtype=np.float32)
    features[..., 0] = 1.0
    support = random_walker_candidate_support(
        shape, candidate, foreground, background, features
    )
    assert np.all(~support | candidate)
    assert support[0, 0, 1]


def test_m5_without_positive_evidence_reduces_to_p3a_and_has_gradients():
    target = torch.tensor([[[[[0.1, 0.9, 0.2, 0.8]]]]])
    weight = torch.ones_like(target)
    candidate = torch.tensor([[[[[True, True, False, False]]]]])
    lower = torch.zeros_like(target)
    probability = torch.tensor([[[[[0.3, 0.7, 0.4, 0.6]]]]], requires_grad=True)
    recovered = balanced_masked_one_sided_candidate_bce(
        probability, target, weight, candidate, lower
    )
    baseline = balanced_masked_binary_cross_entropy(probability, target, weight)
    assert torch.allclose(recovered, baseline)
    lower[..., 0] = 0.4
    constrained = balanced_masked_one_sided_candidate_bce(
        probability, target, weight, candidate, lower
    )
    constrained.backward()
    assert probability.grad is not None
    assert torch.isfinite(probability.grad).all()
