"""CPU-only tests of paths and checkpoint transactions; no model is built."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from scripts.voxtell_dual import train_group as trainer
from scripts.voxtell_whole_liver.checkpoint_contract import (
    checkpoint_paths, cleanup_checkpoint_writes, record_checkpoint_write,
    scheduler_checkpoint_path,
)
from scripts.voxtell_whole_liver.transfer_entry import (
    METHOD, _job, _offline_environment, _resolved_config,
)


class SyntheticCheckpointWriter:
    teacher_prompt_forwards = student_prompt_forwards = amp_overflow_count = 0
    night_variant = "DWI_P_Split"

    def __init__(self, stop):
        self.validation_stop = stop

    def save_checkpoint(self, path, step, extra):
        # Only the transaction metadata is needed here, with no model/optimizer.
        torch.save({"iteration": step, "extra": extra}, path)


def setup_stop(monkeypatch, lab):
    monkeypatch.setenv("LAB_DIR", str(lab))
    monkeypatch.setenv("LAB_PATIENCE", "2")
    monkeypatch.setenv("LAB_MODE", "max")
    return pytest.importorskip("lab_stop", reason="scheduler-injected module").EarlyStop()


def state(step, dice, *, best_step=None, best_dice=None, history=None):
    best_step = step if best_step is None else best_step
    best_dice = dice if best_dice is None else best_dice
    return {
        "config_hash": "config", "asset_hash": "assets",
        "validation_step": step, "validation_dice": dice,
        "best_iteration": best_step, "best_validation_dice": best_dice,
        "best_lora_state": {"adapter": torch.tensor([float(best_step)])},
        "best_trainable_state": {}, "stale_validations": int(step != best_step),
        "validation_history": history or [{"step": step, "mean_dice": dice,
                                           "case_count": 44, "validation_complete": True}],
    }


def test_retry_config_and_all_consumers_use_the_scheduler_pair(tmp_path, monkeypatch):
    job = {"method": METHOD, "variant": "B0_retry3", "seed": 42,
           "params": {"max_steps": 600, "validation_interval": 10,
                      "learning_rate": 1e-5, "prompt_consensus_reliability": False,
                      "prompt_set": ["liver", "whole liver", "complete liver"]}}
    (tmp_path / "job.json").write_text(json.dumps(job), encoding="utf-8")
    actual_job, params = _job(tmp_path)
    path, nested = _resolved_config(tmp_path, params, actual_job["variant"])
    import yaml
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    latest, best = checkpoint_paths(config, nested)
    stop = setup_stop(monkeypatch, tmp_path)
    assert latest == tmp_path / "latest.ckpt"
    assert best == stop.path == tmp_path / "best.ckpt"
    assert config["experiment"]["validation_steps"] == list(range(0, 601, 10))
    assert config["train"]["learning_rate"] == 1e-5
    assert config["prompts"]["liver"] == job["params"]["prompt_set"]
    assert scheduler_checkpoint_path(stop.path, best) == best
    from scripts.voxtell_dual import evaluate_group_best as evaluator
    assert evaluator.checkpoint_paths(config, nested) == (latest, best)
    assert checkpoint_paths({}, nested) == (
        nested / "checkpoints/latest.ckpt", nested / "checkpoints/best.ckpt")


def test_paths_reject_escape_and_symlinks(tmp_path):
    root = tmp_path / "lab"
    root.mkdir()
    nested = root / "training/attempt-001"
    config = {"whole_liver_transfer": {"checkpoint_dir": str(root)}}
    with pytest.raises(ValueError, match="outside"):
        checkpoint_paths(config, tmp_path / "another-lab")
    with pytest.raises(ValueError, match="absolute"):
        scheduler_checkpoint_path(Path("best.ckpt"), root / "best.ckpt")
    with pytest.raises(ValueError, match="canonical"):
        scheduler_checkpoint_path(tmp_path / "best.ckpt", root / "best.ckpt")
    alias = root / "training"
    alias.symlink_to(tmp_path / "other", target_is_directory=True)
    with pytest.raises(ValueError, match="symlink"):
        checkpoint_paths(config, nested)
    alias.unlink()
    (root / "best.ckpt").symlink_to(tmp_path / "shared.ckpt")
    with pytest.raises(ValueError, match="symlink"):
        checkpoint_paths(config, nested)


def test_cleanup_is_limited_to_registered_checkpoint_temporaries(tmp_path):
    latest, best = tmp_path / "latest.ckpt", tmp_path / "best.ckpt"
    temporary = tmp_path / "latest.ckpt.writing"
    record_checkpoint_write(latest, temporary)
    temporary.write_bytes(b"incomplete")
    unknown = tmp_path / "best.ckpt.123.writing"
    unknown.write_bytes(b"unregistered")
    other = tmp_path / "other.bin"
    other.write_bytes(b"keep")
    internal = tmp_path / ".internal"
    internal.mkdir()
    internal_temp = internal / "latest.ckpt.writing"
    internal_temp.write_bytes(b"scheduler-owned")
    alias = tmp_path / "best.ckpt.456.writing"
    record_checkpoint_write(best, alias)
    alias.symlink_to(other)
    result = cleanup_checkpoint_writes(latest, best, reason="unit test; no live worker")
    assert result["released_bytes"] == len(b"incomplete")
    assert not temporary.exists()
    assert unknown.read_bytes() == b"unregistered"
    assert internal_temp.read_bytes() == b"scheduler-owned"
    assert other.read_bytes() == b"keep"
    assert alias.is_symlink()
    assert len(result["skipped"]) == 1


def test_worker_environment_is_offline_and_has_no_proxy(tmp_path, monkeypatch):
    monkeypatch.setenv("HTTPS_PROXY", "http://must-not-be-used.invalid")
    monkeypatch.setenv("http_proxy", "http://must-not-be-used.invalid")
    monkeypatch.setenv("LAB_DIR", str(tmp_path))
    environment = _offline_environment(tmp_path)
    assert not any(key.lower().endswith("_proxy") for key in environment)
    assert environment["HF_HUB_OFFLINE"] == "1"
    assert environment["TRANSFORMERS_OFFLINE"] == "1"
    assert environment["WANDB_MODE"] == "disabled"
    assert environment["PYTHONDONTWRITEBYTECODE"] == "1"
    assert environment["LAB_DIR"] == str(tmp_path)


def test_real_early_stop_keeps_ties_and_latest_advances(tmp_path, monkeypatch):
    stop = setup_stop(monkeypatch, tmp_path)
    writer = SyntheticCheckpointWriter(stop)
    latest, best = tmp_path / "latest.ckpt", tmp_path / "best.ckpt"
    save_best = trainer.atomic_best
    best_writes = []

    def assert_latest_precedes_best(path, model_state, step, *args, **kwargs):
        assert torch.load(latest, weights_only=False)["iteration"] == step
        best_writes.append(step)
        return save_best(path, model_state, step, *args, **kwargs)

    monkeypatch.setattr(trainer, "atomic_best", assert_latest_precedes_best)
    assert not trainer.commit_scheduler_validation(
        writer, stop, latest, best, 0, state(0, 0.7), "DWI_P_Split")
    first_bytes = best.read_bytes()
    assert not trainer.commit_scheduler_validation(
        writer, stop, latest, best, 10, state(10, 0.7, best_step=0, best_dice=0.7), "DWI_P_Split")
    assert best.read_bytes() == first_bytes
    assert torch.load(latest, weights_only=False)["iteration"] == 10
    assert trainer.commit_scheduler_validation(
        writer, stop, latest, best, 20, state(20, 0.69, best_step=0, best_dice=0.7), "DWI_P_Split")
    assert best.read_bytes() == first_bytes
    assert torch.load(latest, weights_only=False)["iteration"] == 20
    assert best_writes == [0]
    assert best.stat().st_ino != latest.stat().st_ino
    assert set(tmp_path.glob("*.ckpt")) == {latest, best}


@pytest.mark.parametrize("fail_at", [0, 10])
def test_failed_best_write_preserves_previous_and_recovers_from_latest(tmp_path, monkeypatch, fail_at):
    stop = setup_stop(monkeypatch, tmp_path)
    writer = SyntheticCheckpointWriter(stop)
    latest, best = tmp_path / "latest.ckpt", tmp_path / "best.ckpt"
    history = [{"step": 0, "mean_dice": 0.7, "case_count": 44, "validation_complete": True}]
    if fail_at:
        trainer.commit_scheduler_validation(writer, stop, latest, best, 0, state(0, 0.7), "DWI_P_Split")
        history.append({"step": 10, "mean_dice": 0.72, "case_count": 44, "validation_complete": True})
    previous = best.read_bytes() if best.exists() else None
    real_replace = trainer.os.replace

    def fail_best_replace(source, destination):
        if Path(destination) == best:
            raise OSError("synthetic disk write failure")
        return real_replace(source, destination)

    monkeypatch.setattr(trainer.os, "replace", fail_best_replace)
    with pytest.raises(OSError, match="synthetic disk"):
        trainer.commit_scheduler_validation(
            writer, stop, latest, best, fail_at,
            state(fail_at, history[-1]["mean_dice"], history=history), "DWI_P_Split")
    assert (best.read_bytes() if best.exists() else None) == previous
    assert not list(tmp_path.glob("*.writing"))
    assert (tmp_path / "cleanup.jsonl").is_file()
    assert not (tmp_path.parent / "cleanup.jsonl").exists()
    saved = torch.load(latest, weights_only=False)
    assert saved["iteration"] == fail_at
    monkeypatch.setattr(trainer.os, "replace", real_replace)
    trainer.restore_best_from_latest(saved["extra"], best, "config", "assets")
    assert torch.load(best, weights_only=False)["iteration"] == fail_at
    restored_stop = setup_stop(monkeypatch, tmp_path)
    for row in saved["extra"]["validation_history"]:
        restored_stop.update(row["mean_dice"], lambda _path: None)
    assert restored_stop.best == history[-1]["mean_dice"]
    assert restored_stop.stale == 0
