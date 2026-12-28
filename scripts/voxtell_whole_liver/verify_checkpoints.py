#!/usr/bin/env python3
"""Load and verify every completed adaptation group's best/latest checkpoints."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch


RAW_SHA256 = "a3b0f825e358690da1f1d99642933133f05d47dc2572821f3b094fb3cc369470"
GROUPS = ("L1", "L2", "L3", "L3T", "L4", "L5", "L6")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_state_finite(state: dict) -> bool:
    return all(bool(torch.isfinite(value).all()) for value in state.values())


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--output-name", default="checkpoint_verification.json")
    args = parser.parse_args()
    root = args.run_root.resolve()
    report_path = root / "report" / args.output_name
    if report_path.exists() or report_path.is_symlink():
        raise FileExistsError(f"Refusing to overwrite verification report: {report_path}")
    verified = []
    for group in GROUPS:
        summaries = sorted((root / "experiments" / group).glob("attempt-*/metrics_summary.json"))
        if not summaries:
            raise FileNotFoundError(f"Missing completed summary for group {group}")
        summary_path = summaries[-1]
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        if summary.get("status") != "complete":
            raise ValueError(f"Group {group} is not complete")
        lab = summary_path.parent
        best_path = lab / "checkpoints/best.ckpt"
        latest_path = lab / "checkpoints/latest.ckpt"
        for path in (best_path, latest_path):
            if path.is_symlink() or not path.is_file():
                raise FileNotFoundError(f"Missing or unsafe checkpoint: {path}")
        best = torch.load(best_path, map_location="cpu", weights_only=False)
        latest = torch.load(latest_path, map_location="cpu", weights_only=False)
        if best.get("kind") != "best_inference":
            raise ValueError(f"Unexpected best checkpoint kind for {group}")
        latest_required = {"optimizer_state", "scaler_state", "rng_state", "ema_state", "validation_curve", "stale_validations"}
        if not latest_required.issubset(latest):
            raise ValueError(f"Latest checkpoint is missing recoverable state for {group}: {sorted(latest_required - set(latest))}")
        if int(best["step"]) != int(summary["best_step"]) or int(latest["step"]) != int(summary["latest_step"]):
            raise ValueError(f"Checkpoint iteration mismatch for {group}")
        if int(latest["best_step"]) != int(summary["best_step"]):
            raise ValueError(f"Latest checkpoint best-step mismatch for {group}")
        if abs(float(best["best_dice"]) - float(summary["best_validation_dice"])) > 1e-12:
            raise ValueError(f"Best checkpoint metric mismatch for {group}")
        if best["config_hash"] != latest["config_hash"] or best["raw_checkpoint_sha256"] != RAW_SHA256 or latest["raw_checkpoint_sha256"] != RAW_SHA256:
            raise ValueError(f"Checkpoint provenance mismatch for {group}")
        if not verify_state_finite(best["lora_state"]) or not verify_state_finite(latest["lora_state"]):
            raise ValueError(f"Checkpoint contains non-finite LoRA tensors for {group}")
        if best_path.stat().st_ino == latest_path.stat().st_ino:
            raise ValueError(f"best and latest are aliases for {group}")
        case_metrics = summary["independent_best"]
        prediction_dir = lab / "independent_best/predictions"
        prediction_files = sorted(prediction_dir.glob("*.nii.gz"))
        if len(prediction_files) != 44 or case_metrics["case_count"] != 44:
            raise ValueError(f"Independent replay does not contain all Validation44 outputs for {group}")
        if abs(float(case_metrics["mean_dice"]) - float(summary["best_validation_dice"])) > 1e-10:
            raise ValueError(f"Independent best replay metric mismatch for {group}")
        verified.append({
            "group": group, "lab_dir": str(lab), "status": "verified",
            "best_step": int(best["step"]), "best_dice": float(best["best_dice"]),
            "best_path": str(best_path), "best_bytes": best_path.stat().st_size,
            "best_sha256": sha256(best_path), "latest_step": int(latest["step"]),
            "latest_path": str(latest_path), "latest_bytes": latest_path.stat().st_size,
            "latest_sha256": sha256(latest_path), "latest_has_full_resume_state": True,
            "raw_checkpoint_sha256": RAW_SHA256, "independent_validation_cases": len(prediction_files),
            "independent_replay_dice": float(case_metrics["mean_dice"]),
        })
    payload = {"status": "complete", "groups_verified": len(verified), "groups": verified}
    report_path.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
