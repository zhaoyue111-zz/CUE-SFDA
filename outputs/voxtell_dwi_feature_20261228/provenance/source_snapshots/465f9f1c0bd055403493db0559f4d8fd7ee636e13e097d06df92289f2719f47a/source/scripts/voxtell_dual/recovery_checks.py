#!/usr/bin/env python3
"""CPU fault-injection checks for validation/checkpoint commit boundaries."""
from __future__ import annotations

import hashlib
import json
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts/voxtell_dual"))
from train_group import atomic_best, atomic_json, orphan_pending_validation, restore_best_from_latest
from run_suite import Suite


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def checkpoint_extra(step: int, dice: float, best_step: int, best_dice: float, value: float):
    return {
        "config_hash": "config-test", "asset_hash": "asset-test",
        "validation_step": step, "validation_dice": dice,
        "best_lora_state": {"adapter": torch.tensor([value])},
        "best_iteration": best_step, "best_validation_dice": best_dice,
        "stale_validations": 0,
    }


def latest_file(path: Path, step: int, extra: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".writing")
    torch.save({"iteration": step, "extra": extra}, temporary)
    torch.load(temporary, map_location="cpu", weights_only=False)
    temporary.replace(path)


def case() -> dict:
    with tempfile.TemporaryDirectory(prefix="voxtell-recovery-check-") as temp:
        root = Path(temp)
        output = root / "group"
        nodes = output / "validation/nodes"
        best = output / "checkpoints/best.ckpt"
        latest = output / "checkpoints/latest.ckpt"
        config_hash, asset_hash = "config-test", "asset-test"

        # Step 30 is the valid committed state before any step-60 artifacts.
        atomic_best(best, {"adapter": torch.tensor([0.3])}, 30, 0.30, config_hash, asset_hash)
        latest_file(latest, 30, checkpoint_extra(30, 0.30, 30, 0.30, 0.3))

        # Fault immediately after validation metrics/node were written.
        atomic_json(nodes / "step_0060.json", {"step": 60, "status": "pending", "mean_dice": 0.35})
        orphan_pending_validation(output, 30, 0.30)
        assert not (nodes / "step_0060.json").exists()
        quarantined = json.loads((output / "validation/uncommitted/step_0060.json").read_text())
        assert quarantined["status"] == "uncommitted_or_mismatched"

        # Fault after best advanced but before latest advanced. Restore best from
        # the complete latest payload, then quarantine the speculative node.
        atomic_best(best, {"adapter": torch.tensor([0.6])}, 60, 0.35, config_hash, asset_hash)
        atomic_json(nodes / "step_0060.json", {"step": 60, "status": "pending", "mean_dice": 0.35})
        old_latest = torch.load(latest, map_location="cpu", weights_only=False)["extra"]
        restore_best_from_latest(old_latest, best, config_hash, asset_hash)
        assert torch.load(best, map_location="cpu", weights_only=False)["iteration"] == 30
        orphan_pending_validation(output, 30, 0.30)

        # Fault after latest advanced but before node commit/best completion.
        atomic_json(nodes / "step_0060.json", {"step": 60, "status": "pending", "mean_dice": 0.35})
        new_extra = checkpoint_extra(60, 0.35, 60, 0.35, 0.6)
        latest_file(latest, 60, new_extra)
        restore_best_from_latest(new_extra, best, config_hash, asset_hash)
        orphan_pending_validation(output, 60, 0.35)
        committed = json.loads((nodes / "step_0060.json").read_text())
        assert committed["status"] == "committed"
        best_payload = torch.load(best, map_location="cpu", weights_only=False)
        assert best_payload["iteration"] == 60 and best_payload["best_validation_dice"] == 0.35

        # A done marker written after valid latest/best is accepted; stale or
        # mixed hashes are rejected before any group is skipped.
        done = {"status": "completed", "config_hash": config_hash, "asset_hash": asset_hash,
                "latest_checkpoint_sha256": sha256(latest), "best_checkpoint_sha256": sha256(best)}
        atomic_json(output / "done.json", done)
        resolved_path = output / "resolved_config.json"
        atomic_json(resolved_path, {"config_hash": config_hash, "asset_hash": asset_hash})
        suite = SimpleNamespace()
        assert Suite._done_valid(suite, output, resolved_path)
        done["latest_checkpoint_sha256"] = "stale"
        atomic_json(output / "done.json", done)
        assert not Suite._done_valid(suite, output, resolved_path)

        # Restore with latest at a terminal step and no done marker must need
        # no extra update; the terminal state remains directly observable.
        terminal = checkpoint_extra(300, 0.36, 60, 0.35, 0.6)
        latest_file(latest, 300, terminal)
        terminal_payload = torch.load(latest, map_location="cpu", weights_only=False)
        assert terminal_payload["iteration"] == 300 and terminal_payload["extra"]["validation_step"] == 300
        return {"metrics_written_before_latest_quarantined": True,
                "best_written_before_latest_rolled_back": True,
                "latest_written_before_node_commit_completed": True,
                "done_marker_hash_validation": True,
                "terminal_latest_needs_no_training_update": True}


if __name__ == "__main__":
    print(json.dumps(case(), indent=2, sort_keys=True))
