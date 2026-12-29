"""Short CPU tests of the scheduler payload and fixed B0/B1 comparison."""
from __future__ import annotations

import ast
import importlib.util
import hashlib
import json
import math
import re
import shutil
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import yaml

from scripts.voxtell_whole_liver.result_contract import numeric_validation_metrics
from scripts.voxtell_whole_liver.transfer_entry import _atomic_json, _resolved_config


def test_payload_against_actual_scheduler_scores(tmp_path):
    # Load just the pure validator, without importing the scheduler's process,
    # proxy, or notification modules and without changing any scheduler file.
    spec = importlib.util.find_spec("lab")
    if spec is None:
        pytest.skip("scheduler module is not on the test import path")
    tree = ast.parse(Path(spec.origin).read_text(encoding="utf-8"))
    function = next(node for node in tree.body
                    if isinstance(node, ast.FunctionDef) and node.name == "scores")
    namespace = {"math": math, "read": lambda path: json.loads(path.read_text())}
    exec(compile(ast.Module(body=[function], type_ignores=[]), spec.origin, "exec"), namespace)
    scores = namespace["scores"]
    details = {"Dice": 0.73, "case_count": 44, "precision": 0.75,
               "hd95": None, "asd": None, "split": "Validation44",
               "case_metrics_path": "/local/private/table.csv", "verified": True}
    original = dict(details)
    path = tmp_path / "validation.json"
    _atomic_json(path, details)
    with pytest.raises(ValueError, match="invalid validation metrics"):
        scores(path)
    metrics = numeric_validation_metrics(details)
    _atomic_json(path, metrics)
    assert scores(path) == {"Dice": 0.73, "case_count": 44, "precision": 0.75}
    assert details == original  # Missing surface metrics remain explicit locally.
    assert "private" not in path.read_text()
    assert all(type(value) in (int, float) and math.isfinite(value)
               for value in metrics.values())


@pytest.mark.parametrize("dice", [None, float("nan"), float("inf"), -0.1])
def test_primary_metric_is_never_silently_dropped(dice):
    with pytest.raises(ValueError, match="Dice"):
        numeric_validation_metrics({"Dice": dice, "case_count": 44})


def test_validation_never_drops_a_zero_dice_case():
    assert numeric_validation_metrics({"Dice": 0.0, "case_count": 44})["Dice"] == 0.0
    with pytest.raises(ValueError, match="44"):
        numeric_validation_metrics({"Dice": 0.73, "case_count": 43})


def test_actual_scheduler_export_keeps_only_numeric_public_validation(tmp_path):
    spec = importlib.util.find_spec("research")
    if spec is None:
        pytest.skip("scheduler module is not on the test import path")
    tree = ast.parse(Path(spec.origin).read_text(encoding="utf-8"))
    definitions = [node for node in tree.body if (
        isinstance(node, ast.FunctionDef) and node.name == "export"
    ) or (
        isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == "SENSITIVE_EXPORT"
                for target in node.targets)
    )]
    namespace = {"Path": Path, "json": json, "math": math, "re": re,
                 "shutil": shutil, "hashlib": hashlib, "write": _atomic_json,
                 "read": lambda path, default=None: json.loads(path.read_text()) if path.is_file() else default,
                 "filehash": lambda path: hashlib.sha256(path.read_bytes()).hexdigest()}
    exec(compile(ast.Module(body=definitions, type_ignores=[]), spec.origin, "exec"), namespace)
    source, destination = tmp_path / "source", tmp_path / "public"
    source.mkdir()
    details = {"Dice": 0.73, "case_count": 44, "hd95": None,
               "case_metrics_path": "/local/private/table.csv"}
    _atomic_json(source / "validation_details.json", details)
    _atomic_json(source / "validation.json", numeric_validation_metrics(details))
    _atomic_json(source / "analysis.json", {"actual_config": {}, "checkpoints": []})
    manifest = namespace["export"](source, destination, {"method": "unit-test"}, "unit-test")
    assert "validation.json" in manifest
    assert json.loads((destination / "validation.json").read_text()) == {"Dice": 0.73, "case_count": 44}
    assert not (destination / "validation_details.json").exists()
    assert "private" not in "".join(path.read_text() for path in destination.iterdir())


def test_b0_retry4_and_b1_differ_only_by_reliability_and_identity(tmp_path):
    configs = []
    for variant in ("B0_retry4", "B1"):
        lab = tmp_path / variant
        lab.mkdir()
        params = {"max_steps": 600, "validation_interval": 10, "learning_rate": 1e-5,
                  "prompt_consensus_reliability": variant == "B1",
                  "prompt_set": ["liver", "whole liver", "complete liver"]}
        path, nested = _resolved_config(lab, params, variant)
        config = yaml.safe_load(path.read_text())
        assert config["whole_liver_transfer"]["prompt_consensus_reliability"] == (variant == "B1")
        assert config["whole_liver_transfer"]["checkpoint_dir"] == str(lab)
        assert nested.is_relative_to(lab)
        config["experiment"].pop("run_id")
        config["whole_liver_transfer"].pop("variant")
        config["whole_liver_transfer"].pop("prompt_consensus_reliability")
        configs.append(json.loads(json.dumps(config).replace(str(lab), "$LAB_DIR")))
    assert configs[0] == configs[1]


def test_three_prompt_teacher_preserves_probabilities_and_weights_disagreement():
    from cue_sfda.engine.local_dice_training import LocalDiceExperiment
    probabilities = [torch.tensor([0.9, 0.1, value, 0.5]).reshape(1, 1, 1, 1, 4)
                     for value in (0.1, 0.6, 0.9)]
    probe = SimpleNamespace(
        whole_liver_prompt_reliability=True, night_variant="DWI_P_Split",
        whole_liver_prompt_reliability_floor=0.15,
        teacher=SimpleNamespace(activate=nullcontext), _autocast=nullcontext,
        prompt_embeddings=[0, 1, 2], teacher_prompt_forwards=0,
        model=lambda image, embedding: torch.logit(probabilities[embedding]),
    )
    target = LocalDiceExperiment._teacher_target(probe, None)
    assert torch.allclose(target, torch.stack(probabilities).mean(0))
    assert not target.requires_grad
    assert probe.teacher_prompt_forwards == 3
    weights = probe.last_prompt_consensus_weight.flatten()
    assert torch.allclose(weights[[0, 1, 3]], torch.ones(3))
    assert 0.15 <= weights[2] < 1
    assert 0 < float(target.flatten()[2]) < 1
    probe.whole_liver_prompt_reliability = False
    raw_target = LocalDiceExperiment._teacher_target(probe, None)
    assert torch.allclose(raw_target, target)
    assert probe.last_prompt_consensus_weight is None
