import numpy as np
import torch

from cue_sfda.method.losses import (
    balanced_masked_binary_cross_entropy,
    balanced_masked_binary_cross_entropy_from_logits,
    balanced_masked_one_sided_candidate_bce,
    cross_prompt_recovery_supervision,
)
from cue_sfda.method.foreground_recovery import refine_spatial_candidates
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


def _sparse_constant_features(shape, vector=(1.0, 1.0)):
    coords = np.indices(shape).reshape(3, -1).T
    values = np.broadcast_to(np.asarray(vector, dtype=np.float32), (len(coords), len(vector))).copy()
    return coords, values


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
    features = _sparse_constant_features(shape)
    support = random_walker_candidate_support(
        shape, candidate, foreground, background, features
    )
    assert np.all(~support | candidate)
    assert support[0, 0, 1]


def test_random_walker_irregular_hole_and_multiple_components_are_bounded():
    shape = (9, 9, 11)
    candidate = np.zeros(shape, dtype=bool)
    first = np.zeros(shape, dtype=bool)
    first[1:5, 1:5, 1:5] = True
    first[2:4, 2:4, 2:4] = False  # hole/concavity
    candidate |= first
    candidate[5:7, 5:7, 7:9] = True  # second disconnected component
    foreground = np.zeros(shape, dtype=bool)
    background = np.zeros(shape, dtype=bool)
    foreground[1, 1, 0] = True
    background[1, 1, 5] = True
    foreground[5, 5, 6] = True
    background[5, 5, 9] = True
    features = _sparse_constant_features(shape, (0.8, 1.0, 1.0))
    support = random_walker_candidate_support(
        shape, candidate, foreground, background, features
    )
    assert np.all(~support | candidate)
    assert not support[2:4, 2:4, 2:4].any()
    assert support.any()


def test_random_walker_leaves_missing_seeds_and_isolated_nodes_unknown():
    shape = (7, 7, 7)
    candidate = np.zeros(shape, dtype=bool)
    candidate[2, 2, 2] = True
    candidate[6, 6, 6] = True
    features = _sparse_constant_features(shape)
    fg = np.zeros(shape, dtype=bool)
    bg = np.zeros(shape, dtype=bool)
    fg[2, 2, 1] = True
    assert not random_walker_candidate_support(shape, candidate, fg, bg, features).any()
    bg[2, 2, 3] = True
    # Equidistant seeds give an unresolved 0.5 node, not a forced foreground.
    tie = random_walker_candidate_support(shape, candidate, fg, bg, features)
    assert not tie.any()
    # The isolated component has no boundary seeds and remains unknown.
    fg[2, 2, 2] = False
    bg[2, 2, 3] = False
    fg[2, 2, 1] = True
    bg[2, 2, 3] = True
    feature_coords, feature_values = features
    feature_values[np.all(feature_coords == [2, 2, 3], axis=1)] = [0.0, 1.0]
    features = feature_coords, feature_values
    supported = random_walker_candidate_support(shape, candidate, fg, bg, features)
    assert supported[2, 2, 2]
    assert not supported[6, 6, 6]


def test_random_walker_sparse_cache_rejects_missing_edge_endpoint():
    shape = (1, 1, 3)
    candidate = np.zeros(shape, dtype=bool)
    candidate[0, 0, 1] = True
    fg = np.zeros(shape, dtype=bool)
    bg = np.zeros(shape, dtype=bool)
    fg[0, 0, 0] = True
    bg[0, 0, 2] = True
    with np.testing.assert_raises(ValueError):
        random_walker_candidate_support(
            shape, candidate, fg, bg,
            (np.asarray([[0, 0, 1], [0, 0, 0]]), np.ones((2, 2), dtype=np.float32)),
        )


def test_m2_uses_equal_reference_budget_and_skips_missing_reference():
    shape = (12, 12, 12)
    candidate = np.zeros(shape, dtype=bool)
    candidate[5, 5, 5:8] = True
    selected = candidate.copy()
    rf = np.zeros(shape, dtype=bool)
    rb = np.zeros(shape, dtype=bool)
    rf[5, 5, 4] = True
    rb[5, 5, 8:10] = True
    coords = np.indices(shape).reshape(3, -1).T
    vectors = np.ones((len(coords), 3), dtype=np.float32)
    vectors[:, 0] = coords[:, 0] / 12
    diag = {}
    refine_spatial_candidates(
        "M2", candidate, selected, rf, rb, coords, vectors, diagnostics=diag
    )
    assert diag["reference_k_by_component"] == [1]
    no_rf = refine_spatial_candidates(
        "M2", candidate, selected, np.zeros_like(rf), rb, coords, vectors
    )
    assert not no_rf.any()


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


def test_m5_satisfied_bound_has_zero_candidate_gradient_and_duplicate_invariance():
    probability = torch.tensor([0.8], requires_grad=True)
    target = torch.zeros_like(probability)
    reliable = torch.zeros_like(probability)
    candidate = torch.ones_like(probability, dtype=torch.bool)
    lower = torch.tensor([0.5])
    loss = balanced_masked_one_sided_candidate_bce(
        probability, target, reliable, candidate, lower
    )
    loss.backward()
    assert probability.grad.item() == 0.0
    below = torch.tensor([0.2], requires_grad=True)
    unmet = balanced_masked_one_sided_candidate_bce(
        below, torch.zeros_like(below), reliable, candidate, torch.tensor([0.5])
    )
    unmet.backward()
    assert below.grad.item() < 0

    q = torch.tensor([0.2, 0.7], requires_grad=True)
    t = torch.tensor([0.0, 1.0])
    w = torch.ones_like(q)
    c = torch.tensor([True, False])
    lo = torch.tensor([0.4, 0.0])
    one = balanced_masked_one_sided_candidate_bce(q, t, w, c, lo)
    duplicated = balanced_masked_one_sided_candidate_bce(
        q.repeat(3), t.repeat(3), w.repeat(3), c.repeat(3), lo.repeat(3)
    )
    assert torch.allclose(one, duplicated)


def test_m5_reliable_foreground_only_bce_has_finite_balanced_normalization():
    probability = torch.tensor([0.25, 0.5], requires_grad=True)
    target = torch.tensor([0.8, 0.9])
    reliable = torch.ones_like(target)
    candidate = torch.zeros_like(target, dtype=torch.bool)
    lower = torch.zeros_like(target)
    loss = balanced_masked_one_sided_candidate_bce(
        probability, target, reliable, candidate, lower
    )
    expected = torch.nn.functional.binary_cross_entropy(probability, target)
    assert torch.isfinite(loss)
    assert torch.allclose(loss, expected)


def test_stable_probability_bce_preserves_forward_value_and_repairs_saturated_gradient():
    logits = torch.tensor([-212.0, 20.0], requires_grad=True)
    target = torch.tensor([1.0, 0.0])
    weight = torch.ones_like(target)
    probability = torch.sigmoid(logits.detach())
    old_value = balanced_masked_binary_cross_entropy(probability, target, weight)
    stable_value = balanced_masked_binary_cross_entropy_from_logits(
        logits, target, weight
    )
    assert torch.allclose(stable_value, old_value)
    stable_value.backward()
    assert torch.isfinite(logits.grad).all()
    assert torch.all(logits.grad.abs() > 0)


def test_m4_recovery_is_not_removed_by_prompt_disagreement_and_gets_gradient():
    reliable = torch.tensor([1.0, 1.0])
    prompt_prediction = torch.tensor([False, False])
    source_label = torch.tensor([False, True])
    recovered = torch.tensor([True, False])
    target = torch.tensor([0.2, 0.8], requires_grad=False)
    weight, target = cross_prompt_recovery_supervision(
        reliable, prompt_prediction, source_label, recovered, target
    )
    assert weight.tolist() == [1.0, 0.0]
    assert torch.allclose(target, torch.tensor([1.0, 0.8]))
    student = torch.tensor([0.25, 0.75], requires_grad=True)
    loss = torch.nn.functional.binary_cross_entropy(student, target, reduction="none")
    (loss * weight).sum().backward()
    assert student.grad[0] < 0
    assert student.grad[1] == 0
