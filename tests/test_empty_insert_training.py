from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

from cue_sfda.engine.empty_insert_training import (
    EMPTY_INSERT_CACHE_SCHEMA,
    EmptyInsertCache,
    empty_insert_position_loss,
    sha256,
    translated_pair_images,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/voxtell_dual"))
from dwi_empty_insert_assets import (  # noqa: E402
    _footprints_overlap, _next_prechecked_pair, _placebo_payload,
    _raw_prompt_logits, _try_pair,
)
from report_dwi_empty_insert import fixed_reference_replay  # noqa: E402
from cue_sfda.engine.paired_training import local_background_replacement  # noqa: E402


def _write_cache(root: Path, *, pair_hash: str = "pair-hash", with_sample: bool = True) -> str:
    cases_dir = root / "cases"
    cases_dir.mkdir(parents=True)
    case_id = "empty_001.nii.gz"
    rows = []
    arrays = {"metadata": np.asarray("")}
    if with_sample:
        rows.append({
            "sample_id": 0, "window": [[0, 4], [0, 4], [0, 4]],
            "origin_a": [0, 0, 0], "origin_b": [2, 2, 2],
            "prompt_indices": [0], "alpha": 0.5,
            "raw_strong_a": [1.0], "raw_strong_b": [1.0],
            "raw_weak_a": [-0.1], "raw_weak_b": [-0.1],
            "raw_zero_a": [-0.2], "raw_zero_b": [-0.2],
            "raw_cross_a": [-0.3], "raw_cross_b": [-0.3],
        })
        arrays.update({
            "residual_000": np.ones((2, 2, 2), dtype=np.float32) * 0.25,
            "footprint_000": np.ones((2, 2, 2), dtype=bool),
            "core_000": np.ones((2, 2, 2), dtype=bool),
            "target_a_000": np.full((1, 8), 0.8, dtype=np.float32),
            "target_b_000": np.full((1, 8), 0.8, dtype=np.float32),
        })
    arrays["metadata"] = np.asarray(json.dumps({
        "case_id": case_id, "source_model_identity": "raw-v1", "gt_used": False,
        "samples": rows,
    }))
    case_path = cases_dir / "empty_001.npz"
    np.savez_compressed(case_path, **arrays)
    record = {"sample_count": len(rows), "sha256": sha256(case_path)}
    manifest = {
        "schema": EMPTY_INSERT_CACHE_SCHEMA, "status": "ready", "gt_used": False,
        "pair_manifest_sha256": pair_hash, "source_model_identity": "raw-v1",
        "split_sha256": "split-hash", "prompts": ["liver"],
        "empty_train_cases": [case_id], "cases": {case_id: record},
        "summary": {"legal_pairs": len(rows)},
    }
    (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return case_id


def _cache(root: Path, *, pair_hash: str = "pair-hash") -> EmptyInsertCache:
    return EmptyInsertCache(
        root, pair_manifest_sha256=pair_hash, source_model_identity="raw-v1",
        split_sha256="split-hash", prompts=["liver"],
        expected_empty_cases={"empty_001.nii.gz"},
    )


def test_translated_pair_reuses_residual_and_preserves_exterior() -> None:
    image = np.arange(8**3, dtype=np.float32).reshape(8, 8, 8)
    residual = np.full((2, 2, 2), 0.5, dtype=np.float32)
    footprint = np.ones((2, 2, 2), dtype=bool)
    a, b = translated_pair_images(image, residual, footprint, (0, 0, 0), (5, 5, 5))
    b_swapped, a_swapped = translated_pair_images(image, residual, footprint, (5, 5, 5), (0, 0, 0))
    assert np.array_equal(a, a_swapped)
    assert np.array_equal(b, b_swapped)
    assert np.array_equal(a[2:5, 2:5, 2:5], image[2:5, 2:5, 2:5])
    assert np.array_equal(b[0:5, 0:5, 0:5][~np.pad(footprint, ((0, 3),) * 3)],
                          image[0:5, 0:5, 0:5][~np.pad(footprint, ((0, 3),) * 3)])


def test_insert_loss_backpropagates_through_weak_and_control_and_hinge_is_shift_invariant() -> None:
    weak = torch.full((8,), 0.4, requires_grad=True)
    control = torch.full((8,), 0.2, requires_grad=True)
    target = torch.full((8,), 0.8, requires_grad=True)
    loss, details = empty_insert_position_loss(weak, control, target, 0.0, 0.0, 0.5)
    loss.backward()
    assert weak.grad is not None and torch.count_nonzero(weak.grad)
    assert control.grad is not None and torch.count_nonzero(control.grad)
    assert target.grad is None
    shifted = empty_insert_position_loss(weak.detach() + 0.3, control.detach() + 0.3,
                                        target.detach(), 0.0, 0.0, 0.5)[1]
    assert details["hinge"] == pytest.approx(shifted["hinge"])


def test_empty_insert_cache_accepts_fixed_pair_and_skips_cases_without_pair(tmp_path: Path) -> None:
    case_id = _write_cache(tmp_path)
    cache = _cache(tmp_path)
    sample = cache.sample(case_id)
    assert sample is not None
    assert sample.sample_id == 0
    assert sample.prompt_indices == (0,)
    assert cache.sample("not-in-the-raw-empty-route.nii.gz") is None

    empty_root = tmp_path / "no-pair"
    _write_cache(empty_root, with_sample=False)
    assert _cache(empty_root).sample(case_id) is None


def test_empty_insert_cache_rejects_wrong_pair_hash_and_changed_case_file(tmp_path: Path) -> None:
    case_id = _write_cache(tmp_path)
    with pytest.raises(ValueError, match="does not match"):
        _cache(tmp_path, pair_hash="wrong-pair-hash")
    case_path = tmp_path / "cases" / "empty_001.npz"
    case_path.write_bytes(case_path.read_bytes() + b"changed")
    # A fresh constructor catches corruption before any training read.
    with pytest.raises(ValueError, match="hash mismatch"):
        EmptyInsertCache(
            tmp_path, pair_manifest_sha256="pair-hash", source_model_identity="raw-v1",
            split_sha256="split-hash", prompts=["liver"], expected_empty_cases={case_id},
        )


class _AffinePromptModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.forward_calls = 0

    def forward(self, image: torch.Tensor, embedding: torch.Tensor) -> torch.Tensor:
        self.forward_calls += 1
        prompt_index = int(embedding.item())
        bias = -1.6 - 0.05 * prompt_index
        return 2.0 * image + bias


class _CpuRuntime:
    def __init__(self) -> None:
        self.device = torch.device("cpu")
        self.model = _AffinePromptModel()


def _write_scored_four_prompt_cache(root: Path, result: dict) -> tuple[str, list[str]]:
    prompts = ["liver cancer", "liver tumor", "HCC", "hepatocellular carcinoma"]
    case_id = "empty_004.nii.gz"
    cases_dir = root / "cases"
    cases_dir.mkdir(parents=True)
    row = {key: result[key] for key in (
        "raw_strong_a", "raw_strong_b", "raw_weak_a", "raw_weak_b",
        "raw_zero_a", "raw_zero_b", "raw_cross_a", "raw_cross_b",
    )}
    row.update({
        "sample_id": 0, "window": [[0, 8], [0, 8], [0, 8]],
        "origin_a": [1, 1, 1], "origin_b": [5, 5, 5],
        "prompt_indices": result["prompt_indices"], "alpha": result["alpha"],
        "window_index": 0, "donor_case_id": "donor_001.nii.gz", "donor_sample_id": 2,
    })
    path = cases_dir / "empty_004.npz"
    np.savez_compressed(
        path, residual_000=np.ones((2, 2, 2), dtype=np.float32),
        footprint_000=np.ones((2, 2, 2), dtype=np.uint8),
        core_000=np.ones((2, 2, 2), dtype=np.uint8),
        target_a_000=result["target_a"], target_b_000=result["target_b"],
        metadata=np.asarray(json.dumps({"case_id": case_id, "source_model_identity": "raw-v1",
                                        "gt_used": False, "samples": [row]})),
    )
    manifest = {
        "schema": EMPTY_INSERT_CACHE_SCHEMA, "status": "ready", "gt_used": False,
        "pair_manifest_sha256": "pair-hash", "source_model_identity": "raw-v1",
        "split_sha256": "split-hash", "prompts": prompts, "empty_train_cases": [case_id],
        "cases": {case_id: {"sample_count": 1, "sha256": sha256(path)}},
        "summary": {"legal_pairs": 1},
    }
    (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return case_id, prompts


def test_four_prompt_two_position_raw_scores_and_cache_roundtrip(tmp_path: Path) -> None:
    y = np.zeros((8, 8, 8), dtype=np.float32)
    residual = np.ones((2, 2, 2), dtype=np.float32)
    footprint = np.ones((2, 2, 2), dtype=bool)
    core = np.ones((2, 2, 2), dtype=bool)
    embeddings = [torch.tensor(float(index)) for index in range(4)]
    runtime = _CpuRuntime()
    result = _try_pair(
        runtime, embeddings, y,
        residual, footprint, core, (1, 1, 1), (5, 5, 5), (0.75, 0.5, 0.25),
    )
    assert result is not None
    assert result["alpha"] == 0.75
    assert result["prompt_indices"] == [0, 1, 2, 3]
    biases = np.asarray([-1.6 - 0.05 * index for index in range(4)], dtype=np.float32)
    np.testing.assert_allclose(result["raw_strong_a"], biases + 2.0, rtol=0, atol=1e-6)
    np.testing.assert_allclose(result["raw_strong_b"], biases + 2.0, rtol=0, atol=1e-6)
    np.testing.assert_allclose(result["raw_weak_a"], biases + 1.5, rtol=0, atol=1e-6)
    np.testing.assert_allclose(result["raw_weak_b"], biases + 1.5, rtol=0, atol=1e-6)
    np.testing.assert_allclose(result["raw_zero_a"], biases, rtol=0, atol=1e-6)
    np.testing.assert_allclose(result["raw_zero_b"], biases, rtol=0, atol=1e-6)
    np.testing.assert_allclose(result["raw_cross_a"], biases, rtol=0, atol=1e-6)
    np.testing.assert_allclose(result["raw_cross_b"], biases, rtol=0, atol=1e-6)
    expected_target = 1.0 / (1.0 + np.exp(-(biases + 2.0)))
    np.testing.assert_allclose(result["target_a"], np.repeat(expected_target[:, None], 8, axis=1), atol=1e-6)
    np.testing.assert_allclose(result["target_b"], np.repeat(expected_target[:, None], 8, axis=1), atol=1e-6)

    cached_runtime = _CpuRuntime()
    raw_zero_logits = tuple(_raw_prompt_logits(cached_runtime, embedding, y) for embedding in embeddings)
    cached_result = _try_pair(
        cached_runtime, embeddings, y, residual, footprint, core,
        (1, 1, 1), (5, 5, 5), (0.75, 0.5, 0.25), raw_zero_logits=raw_zero_logits,
    )
    assert cached_result is not None
    for key in ("raw_strong_a", "raw_strong_b", "raw_weak_a", "raw_weak_b",
                "raw_zero_a", "raw_zero_b", "raw_cross_a", "raw_cross_b"):
        np.testing.assert_allclose(cached_result[key], result[key], rtol=0, atol=0)
    # A second placement in the same window reuses the four cached raw forwards.
    _try_pair(cached_runtime, embeddings, y, residual, footprint, core,
              (0, 0, 0), (5, 5, 5), (0.75, 0.5, 0.25), raw_zero_logits=raw_zero_logits)
    assert cached_runtime.model.forward_calls == 2 * runtime.model.forward_calls - 4

    case_id, prompts = _write_scored_four_prompt_cache(tmp_path / "scored-cache", result)
    cache = EmptyInsertCache(
        tmp_path / "scored-cache", pair_manifest_sha256="pair-hash",
        source_model_identity="raw-v1", split_sha256="split-hash", prompts=prompts,
        expected_empty_cases={case_id},
    )
    sample = cache.sample(case_id)
    assert sample is not None
    for name in ("raw_strong_a", "raw_strong_b", "raw_weak_a", "raw_weak_b",
                 "raw_zero_a", "raw_zero_b", "raw_cross_a", "raw_cross_b"):
        np.testing.assert_allclose(getattr(sample, name), result[name], rtol=0, atol=1e-7)
    np.testing.assert_allclose(sample.target_a, result["target_a"], rtol=0, atol=0)
    np.testing.assert_allclose(sample.target_b, result["target_b"], rtol=0, atol=0)
    assert sample.origin_a == (1, 1, 1) and sample.origin_b == (5, 5, 5)


def test_placebo_uses_full_domain_bbox_and_keeps_reliable_core_aligned() -> None:
    rng = np.random.default_rng(1903)
    image = rng.normal(size=(48, 48, 48)).astype(np.float32)
    domain = np.zeros(image.shape, dtype=bool)
    domain[20:27, 20:26, 19:25] = True
    core = np.zeros_like(domain)
    core[22:25, 22:24, 21:24] = True
    valid = np.ones_like(domain)
    stable = valid & ~domain
    donor_edit = local_background_replacement(
        image, domain, stable, domain, valid, (1.0, 1.0, 1.0),
        background_radius_mm=8.0, feather_width_mm=3.0, minimum_background_voxels=64,
    )
    assert donor_edit is not None
    x0, _feather, _metadata = donor_edit
    donor_residual = image - x0
    donor_footprint = donor_residual != 0.0
    coords = np.argwhere(donor_footprint | core)
    bbox = tuple(slice(int(coords[:, axis].min()), int(coords[:, axis].max()) + 1) for axis in range(3))
    expected_shape = tuple(axis.stop - axis.start for axis in bbox)
    source_donor = {
        "donor_stable": stable, "full_domain": domain, "full_core": core,
        "donor_window": image, "donor_all_domains": domain, "donor_valid": valid,
        "spacing": (1.0, 1.0, 1.0), "full_footprint": donor_footprint,
        "residual": donor_residual[bbox],
    }
    placebo, failure = _placebo_payload(
        source_donor, np.random.default_rng(8), (1.0, 1.0, 1.0), radius_mm=8.0,
        feather_width_mm=3.0, minimum_ring=64, expected_shape=expected_shape,
    )
    assert failure is None, failure
    assert placebo is not None
    assert placebo["residual"].shape == expected_shape
    assert int(placebo["core"].sum()) == int(core.sum())
    assert int(placebo["domain"].sum()) == int(domain.sum())


def test_candidate_geometry_rejections_do_not_yield_scored_pairs() -> None:
    footprint = np.ones((2, 2, 2), dtype=bool)
    assert _footprints_overlap(footprint, (0, 0, 0), (1, 1, 1))
    assert not _footprints_overlap(footprint, (0, 0, 0), (5, 5, 5))
    rng = np.random.default_rng(12)
    pool = {
        "origins": [(0, 0, 0), (1, 1, 1), (5, 5, 5)],
        "pair_indices": [(0, 1), (0, 2)], "pair_cursor": 0,
        "position_ring_std": {}, "footprint": footprint,
        "y": rng.normal(size=(8, 8, 8)).astype(np.float32),
        "window_eligible": np.ones((8, 8, 8), dtype=bool),
        "spacing": (1.0, 1.0, 1.0), "radius_mm": 3.0,
        "minimum_ring": 1, "donor_std": 1.0,
    }
    failures = {}
    candidate = _next_prechecked_pair(pool, failures)
    assert candidate is not None
    assert candidate["origin_a"] == (0, 0, 0)
    assert candidate["origin_b"] == (5, 5, 5)
    assert failures == {"overlapping_candidate_placement": 1}


def test_fixed_rbg_reference_preserves_history_and_reports_replay_drift() -> None:
    hit = fixed_reference_replay(18708, 18717)
    miss = fixed_reference_replay(30273, 30264)
    assert hit["expected_R_bg_fp_reference"] == 18717
    assert hit["actual_independent_R_bg_fp"] == 18708
    assert hit["independent_minus_historical"] == -9
    assert hit["within_replay_drift_tolerance"] is True
    assert miss["expected_R_bg_fp_reference"] == 30264
    assert miss["actual_independent_R_bg_fp"] == 30273
    assert miss["independent_minus_historical"] == 9
    assert miss["within_replay_drift_tolerance"] is True
