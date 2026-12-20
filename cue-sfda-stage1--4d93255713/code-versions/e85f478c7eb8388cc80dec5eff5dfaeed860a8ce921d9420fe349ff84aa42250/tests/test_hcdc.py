import numpy as np

from cue_sfda.benchmark.hcdc import (
    aggregate_pointwise_pair,
    fuse_components,
    local_pair_consistency,
    modality_components,
    pointwise_pair_consistency,
)


def test_epsilon_b_preserves_identity_and_empty_case():
    p = np.array([0.0, 0.01, 0.5, 0.95], dtype=np.float32)
    assert np.allclose(pointwise_pair_consistency(p, p, "fg", epsilon=1e-6), 1.0)
    assert pointwise_pair_consistency(np.array(0.0), np.array(0.0), "fg").item() == 1.0


def test_local_one_is_pointwise_for_all_soft_variants():
    rng = np.random.default_rng(4)
    p, q, original = rng.random((3, 4, 5)), rng.random((3, 4, 5)), rng.random((3, 4, 5))
    for kind in ("fg", "classaware", "symmetric"):
        expected = pointwise_pair_consistency(p, q, kind, original, 1e-6)
        actual = local_pair_consistency(p, q, kind, original, 1, 1e-6)
        assert np.allclose(actual, expected, atol=2e-6)


def test_pair_specific_weighted_aggregation_recovers_global_dice():
    rng = np.random.default_rng(8)
    p, q = rng.random((5, 6, 7)), rng.random((5, 6, 7))
    for epsilon in (0.0, 1e-8, 1e-6, 1e-2):
        direct, reconstructed = aggregate_pointwise_pair(p, q, epsilon)
        assert abs(direct-reconstructed) < 1e-12


def test_cross_component_detects_internally_consistent_modal_conflict():
    images = np.full((3, 2, 2, 2), 0.95, dtype=np.float32)
    prompts = np.full((2, 2, 2, 2), 0.05, dtype=np.float32)
    original = prompts[0]
    components = modality_components(images, prompts, "symmetric", original)
    assert float(components["II"].max()) < 1e-6
    assert float(components["TT"].max()) < 1e-6
    assert float(components["IT"].min()) > 0.89
    joint = fuse_components(components, 0.3, 0.3, 0.4)
    assert float(joint.min()) > 0.35


def test_hard_pairwise_is_pair_disagreement_fraction():
    # k=2 foreground votes among K=4 -> 2*k*(K-k)/(K*(K-1)) = 2/3.
    views = np.array([1, 1, 0, 0], dtype=np.float32)[:, None, None, None]
    components = modality_components(views, views, "hard", views[0])
    assert np.allclose(components["II"], 2/3)

