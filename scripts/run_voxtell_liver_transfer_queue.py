#!/usr/bin/env python3
"""Run the independent Liver_J/Liver_GQ transfer after the HCC matrix."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts/voxtell_dual"))
from run_suite import Suite


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_liver_assets(suite: Suite) -> list[str]:
    root = suite.run_root
    asset_dir = root / "assets/liver/raw"
    view_dir = root / "assets/liver/raw_views"
    manifest_path = asset_dir / "manifest.json"
    route_path = asset_dir / "case_route.csv"
    view_manifest_path = view_dir / "experiment_manifest.json"
    missing = [str(path) for path in (manifest_path, route_path, view_manifest_path) if not path.is_file()]
    if missing:
        return [f"missing required Liver asset files: {', '.join(missing)}"]

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    view_manifest = json.loads(view_manifest_path.read_text(encoding="utf-8"))
    split_path = Path(suite.config["data"]["split_json"]).resolve()
    errors = []
    checks = (
        (manifest.get("status") == "complete", "Liver supervision manifest is not complete"),
        (manifest.get("task") == "liver", "Liver supervision task identity mismatch"),
        (manifest.get("source") == "raw", "Liver supervision must come from raw VoxTell"),
        (manifest.get("gt_used") is False, "Liver asset creation must remain GT-free"),
        (manifest.get("prompts") == suite.config["prompts"]["liver"], "Liver prompt identity mismatch"),
        (manifest.get("split_sha256") == sha256(split_path), "Liver asset split hash mismatch"),
        (manifest.get("view_manifest_sha256") == sha256(view_manifest_path), "Liver view manifest hash mismatch"),
        (manifest.get("route_csv_sha256") == sha256(route_path), "Liver route file hash mismatch"),
        (manifest.get("source_model_identity") == view_manifest.get("model_identity"),
         "Liver raw view and supervision model identities differ"),
        (manifest.get("train_cases") == 101 and manifest.get("validation_cases") == 44 and
         len(manifest.get("cases", {})) == 145, "Liver assets do not cover Train101 + Validation44"),
    )
    errors.extend(message for passed, message in checks if not passed)

    with route_path.open("r", newline="", encoding="utf-8") as handle:
        route_rows = list(csv.DictReader(handle))
    train_rows = [row for row in route_rows if row.get("split") == "train"]
    high = sum(row.get("assigned_branch") == "high" for row in train_rows)
    low = sum(row.get("assigned_branch") == "low" for row in train_rows)
    if len(train_rows) != 101 or high != 59 or low != 42:
        errors.append(f"Liver Train route must be High59/Low42; got {len(train_rows)}/{high}/{low}")

    for case_id, case_info in manifest.get("cases", {}).items():
        cache = asset_dir / "supervision" / f"{Path(case_id).name.removesuffix('.nii.gz')}.npz"
        if not cache.is_file() or sha256(cache) != case_info.get("cache_sha256"):
            errors.append(f"Liver cache identity mismatch: {cache}")
            if len(errors) > 12:
                break
    if manifest_path.is_file() and manifest.get("cases") and not errors:
        print(f"[liver_assets] verified {len(manifest['cases'])} GT-free cases, Train101/Validation44, High59/Low42", flush=True)
    return errors


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "configs/voxtell_dual/base.yaml")
    parser.add_argument("--gpu0", type=int, default=int(os.environ.get("VOXTELL_GPU0", "0")))
    parser.add_argument("--gpu1", type=int, default=int(os.environ.get("VOXTELL_GPU1", "1")))
    parser.add_argument("--python", default=None)
    parser.add_argument("--stall-timeout", type=float, default=None)
    args = parser.parse_args()

    suite = Suite(args)
    queue_dir = suite.run_root / "queue"
    suite.state_path = queue_dir / "liver_transfer_queue_state.json"
    suite.log_root = queue_dir / "logs" / "liver_transfer"
    suite.log_root.mkdir(parents=True, exist_ok=True)

    asset_errors = verify_liver_assets(suite)
    if asset_errors:
        suite.failures.extend(f"liver_assets: {message}" for message in asset_errors)
        suite.save_state()
        print("Liver transfer preflight failed:", *asset_errors, sep="\n- ", flush=True)
        return 1

    preflight = suite.add_job(
        "liver_transfer_preflight", suite.gpus[0],
        suite.command("scripts/voxtell_dual/preflight.py", "--gpu0", suite.gpus[0], "--gpu1", suite.gpus[1]),
        "cache_preflight", timeout=1800,
    )
    suite.launch(preflight)
    suite.wait_for_job(preflight)
    if suite.stop_requested:
        suite.save_state()
        print("Liver queue interrupted during preflight; rerun the same command to resume.", flush=True)
        return 130
    if preflight.status != "completed":
        suite.failures.append("liver_transfer_preflight")
        suite.save_state()
        print("Liver preflight failed; no Liver training was launched.", flush=True)
        return 1

    groups = ["Liver_J", "Liver_GQ"]
    max_steps = int(suite.config["experiment"]["max_steps"])
    for target in (60, 120, 180, max_steps):
        pending = [group for group in groups
                   if group not in suite.failed_groups and not suite._done_valid(
                       suite.run_root / group, suite.run_root / group / "resolved_config.json")]
        if pending:
            suite.run_group_round(pending, target)
        else:
            print(f"[liver_round_{target}] both Liver groups already completed and verified", flush=True)
        if suite.stop_requested:
            suite.save_state()
            print("Liver queue interrupted safely. Rerun the same command to resume.", flush=True)
            return 130

    completed = [group for group in groups if suite._done_valid(
        suite.run_root / group, suite.run_root / group / "resolved_config.json")]
    failed = [group for group in groups if group not in completed]
    if failed:
        suite.failures.extend(group for group in failed if group not in suite.failures)

    report = suite.add_job(
        "build_final_report", suite.gpus[0], suite.command("scripts/voxtell_dual/report.py"),
        "report_generation", timeout=3600,
    )
    suite.launch(report)
    suite.wait_for_job(report)
    if report.status != "completed":
        suite.failures.append("final_report")
    suite.save_state()
    if suite.failures:
        print("Liver transfer finished with failed work: " + ", ".join(dict.fromkeys(suite.failures)), flush=True)
        return 1
    print("Liver transfer completed and its checkpoints/report were verified.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
