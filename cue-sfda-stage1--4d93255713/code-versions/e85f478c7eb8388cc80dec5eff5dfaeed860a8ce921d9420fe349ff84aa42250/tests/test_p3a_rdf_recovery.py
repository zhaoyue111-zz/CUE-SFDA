import numpy as np

from scripts.analyze_p3a_rdf_recovery import (
    _classification_metrics,
    _cosine_diversity,
    _fixed_recall_point,
    _fusion_weights,
    _operating_points,
    _reference_values,
)


def _base_fusion(evidence: np.ndarray):
    reliability = np.ones(14, dtype=np.float32)
    diversity = np.ones(14, dtype=np.float32)
    return _fusion_weights(evidence, reliability, diversity)


def test_r0_balanced_assigns_half_weight_to_each_view_family():
    evidence = np.ones((14, 3), dtype=np.float32)
    weights, _ = _base_fusion(evidence)
    balanced = weights["R0-balanced"]
    assert np.isclose(balanced[:10].sum(), 0.5)
    assert np.isclose(balanced[10:].sum(), 0.5)
    assert np.allclose(balanced[:10], 0.05)
    assert np.allclose(balanced[10:], 0.125)


def test_duplicate_and_zero_evidence_views_have_defined_diversity():
    evidence = np.asarray(
        [[1.0, 0.0], [1.0, 0.0], [0.0, 0.0]], dtype=np.float32
    )
    diversity, similarity = _cosine_diversity(evidence)
    assert np.isclose(similarity[0, 1], 1.0)
    assert np.isclose(similarity[1, 0], 1.0)
    assert np.allclose(similarity[2], 0.0)
    assert np.allclose(diversity, [0.5, 0.5, 1.0])


def test_r3_active_empty_active_set_is_zero_without_nan():
    evidence = np.zeros((14, 5), dtype=np.float32)
    weights, diagnostics = _base_fusion(evidence)
    assert diagnostics["active_view_count"] == 0
    assert diagnostics["r3_active_status"] == "empty_active_set"
    assert diagnostics["active_reliability_coverage"] == 0.0
    assert np.all(weights["R3-active"] == 0.0)
    assert np.isfinite(weights["R3-active"]).all()


def test_r3_active_zero_active_denominator_preserves_zero_coverage():
    evidence = np.zeros((14, 2), dtype=np.float32)
    evidence[0, 0] = 1.0
    reliability = np.ones(14, dtype=np.float32)
    reliability[0] = 0.0
    diversity = np.ones(14, dtype=np.float32)
    weights, diagnostics = _fusion_weights(evidence, reliability, diversity)
    assert diagnostics["active_view_count"] == 1
    assert diagnostics["r3_active_status"] == "zero_active_denominator"
    assert diagnostics["active_reliability_coverage"] == 0.0
    assert np.all(weights["R3-active"] == 0.0)


def test_r3_active_all_zero_reliability_uses_existing_neutral_fallback():
    evidence = np.zeros((14, 2), dtype=np.float32)
    evidence[0, 0] = 1.0
    reliability = np.zeros(14, dtype=np.float32)
    diversity = np.ones(14, dtype=np.float32)
    weights, diagnostics = _fusion_weights(evidence, reliability, diversity)
    assert diagnostics["fusion_reliability_zero_sum_fallback"] == 1
    assert diagnostics["r3_active_status"] == "ok"
    assert np.isclose(diagnostics["active_reliability_coverage"], 1.0 / 14.0)
    assert np.isclose(weights["R3-active"].sum(), 1.0 / 14.0)


def test_missing_reliability_reference_reports_case_and_missing_fallbacks():
    views = np.asarray([[0.2, 0.8], [0.3, 0.7]], dtype=np.float32)
    local = np.zeros(2, dtype=bool)
    values, scope, count = _reference_values(views, local, case_reference_count=5)
    assert values is None and scope == "case" and count == 5
    values, scope, count = _reference_values(views, local, case_reference_count=0)
    assert values is None and scope == "missing" and count == 0


def test_single_class_and_empty_ap_auroc_conventions():
    auroc, ap, status = _classification_metrics(
        np.ones(3, dtype=np.uint8), np.asarray([0.1, 0.2, 0.3])
    )
    assert np.isnan(auroc) and ap == 1.0 and status == "all_positive"
    auroc, ap, status = _classification_metrics(
        np.zeros(3, dtype=np.uint8), np.asarray([0.1, 0.2, 0.3])
    )
    assert np.isnan(auroc) and ap == 0.0 and status == "all_negative"
    auroc, ap, status = _classification_metrics(
        np.asarray([], dtype=np.uint8), np.asarray([], dtype=float)
    )
    assert np.isnan(auroc) and np.isnan(ap) and status == "empty"


def test_tied_scores_form_one_exact_point_and_fixed_recall_uses_real_point():
    labels = np.asarray([1, 0, 1, 0], dtype=np.uint8)
    scores = np.asarray([0.9, 0.9, 0.5, 0.2], dtype=float)
    points = _operating_points(labels, scores, total_fn_voxels=4)
    assert [point["threshold"] for point in points] == [0.9, 0.5, 0.2]
    assert points[0]["selected_voxels"] == 2
    assert points[0]["true_positive_voxels"] == 1
    assert np.isclose(points[0]["candidate_recall"], 0.5)
    precision, threshold, achieved, status = _fixed_recall_point(
        points, "candidate_recall", 0.5
    )
    assert status == "attained"
    assert np.isclose(precision, 2.0 / 3.0)
    assert threshold == 0.5
    assert achieved == 1.0
    precision, threshold, achieved, status = _fixed_recall_point(
        points, "total_fn_recovery_recall", 0.75
    )
    assert status == "unattainable"
    assert np.isnan(precision) and np.isnan(threshold) and np.isnan(achieved)
