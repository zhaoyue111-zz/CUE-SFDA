#!/usr/bin/env python3
"""Commit strict-validation best and latest seed-43 checkpoints atomically."""
from __future__ import annotations

import csv
import json
import os
from pathlib import Path

import torch

from common import LAB, atomic_json, sha256_file


def atomic_checkpoint_copy(source: Path, target: Path, iteration: int) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f"{target.name}.{os.getpid()}.writing")
    payload = torch.load(source, map_location="cpu", weights_only=False)
    if "scheduler_state" not in payload:
        # This N1 contract uses a fixed learning rate and has no scheduler
        # object. Persist the explicit null state so the resume loader can
        # distinguish this contract from a truncated legacy checkpoint.
        payload["scheduler_state"] = None
    extra = dict(payload.get("extra") or {})
    groups = payload.get("optimizer_state", {}).get("param_groups", [])
    learning_rate = float(groups[0]["lr"]) if groups else None
    extra.setdefault("scheduler_contract", {
        "kind": "fixed_learning_rate",
        "learning_rate": learning_rate,
        "scheduler_state": None,
    })
    extra.setdefault("early_stopping_contract", {
        "enabled": False,
        "counter": 0,
        "reason": "disabled_by_config",
    })
    payload["extra"] = extra
    try:
        with temporary.open("wb") as dst:
            torch.save(payload, dst)
            dst.flush()
            os.fsync(dst.fileno())
        payload = torch.load(temporary, map_location="cpu", weights_only=False)
        required = {"iteration", "student_lora_state", "teacher_lora_parameters", "optimizer_state",
                    "scheduler_state", "scaler_state", "successful_optimizer_steps", "ema_update_count",
                    "rng_state", "config"}
        missing = required - set(payload)
        if missing or int(payload.get("iteration", -1)) != iteration:
            raise ValueError(f"Invalid checkpoint temp {temporary}, missing={sorted(missing)}")
        if not payload["student_lora_state"] or not payload["teacher_lora_parameters"]:
            raise ValueError(f"Empty model or EMA state in {temporary}")
        if not all(key in payload["rng_state"] for key in ("sampler", "view", "view_python", "python", "numpy", "torch", "cuda")):
            raise ValueError(f"Incomplete RNG state in {temporary}")
        os.replace(temporary, target)
    finally:
        if temporary.is_file() and not temporary.is_symlink():
            temporary.unlink()


def main() -> int:
    run = LAB / "C0/seed43/train"
    metrics = LAB / "C0/seed43/metrics/metrics_summary.csv"
    checkpoint_dir = run / "checkpoints"
    if not metrics.is_file():
        raise FileNotFoundError("Score all sealed C0/seed43 native nodes first")
    with metrics.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    rows = [row for row in rows if row["subgroup"] == "all"]
    scores = {int(row["step"]): float(row["mean_dice"]) for row in rows}
    expected = list(range(300, 601, 30))
    if sorted(scores) != expected:
        raise ValueError("Seed43 best selection requires all 11 sealed node scores")
    best_step = expected[0]
    best_score = scores[best_step]
    strict_updates = []
    for step in expected[1:]:
        if scores[step] > best_score:
            best_step, best_score = step, scores[step]
            strict_updates.append({"step": step, "mean_dice": best_score})
    latest_step = expected[-1]
    best_source = checkpoint_dir / f"iteration_{best_step:06d}.pt"
    latest_source = checkpoint_dir / "latest.pt"
    if not best_source.is_file() or not latest_source.is_file():
        raise FileNotFoundError("Best node or latest resume checkpoint is missing")
    # Normalize every retained training state atomically. The fixed N1 LR
    # contract is represented by an explicit null scheduler state plus the
    # optimizer's persisted current LR and metadata in `extra`.
    for step in expected:
        path = checkpoint_dir / f"iteration_{step:06d}.pt"
        if not path.is_file():
            raise FileNotFoundError(f"Missing seed43 node checkpoint: {path}")
        atomic_checkpoint_copy(path, path, step)
    atomic_checkpoint_copy(latest_source, latest_source, latest_step)
    atomic_checkpoint_copy(best_source, checkpoint_dir / "best.ckpt", best_step)
    atomic_checkpoint_copy(latest_source, checkpoint_dir / "latest.ckpt", latest_step)
    latest_payload = torch.load(latest_source, map_location="cpu", weights_only=False)
    if int(latest_payload.get("iteration", -1)) != latest_step:
        raise ValueError("Latest training state does not represent iteration 600")
    manifest = {"schema": "voxtell-peak-best-latest-v1", "group": "C0", "seed": 43,
                "status": "complete", "best": {"step": best_step, "mean_dice": best_score,
                    "path": str((checkpoint_dir / "best.ckpt").resolve()),
                    "sha256": sha256_file(checkpoint_dir / "best.ckpt")},
                "latest": {"step": latest_step, "mean_dice": scores[latest_step],
                    "path": str((checkpoint_dir / "latest.ckpt").resolve()),
                    "sha256": sha256_file(checkpoint_dir / "latest.ckpt"),
                    "successful_optimizer_steps": int(latest_payload["successful_optimizer_steps"]),
                    "ema_update_count": int(latest_payload["ema_update_count"])},
                "strict_improvement_updates": strict_updates,
                "scheduler_contract": {
                    "kind": "fixed_learning_rate",
                    "learning_rate": float(latest_payload["optimizer_state"]["param_groups"][0]["lr"]),
                    "state_saved_as": None,
                },
                "early_stopping_contract": {
                    "enabled": False,
                    "counter": 0,
                    "reason": "disabled_by_config",
                },
                "selection_metric": "Validation44 patient macro Dice, strictly greater only, ascending 30-step node order",
                "prediction_score_manifest_sha256": sha256_file(LAB / "C0/seed43/metrics/score_manifest.json")}
    atomic_json(run / "best_latest_manifest.json", manifest)
    print(json.dumps(manifest, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
