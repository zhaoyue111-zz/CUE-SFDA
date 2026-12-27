from __future__ import annotations

import json
from pathlib import Path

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
