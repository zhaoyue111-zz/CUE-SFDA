#!/usr/bin/env python3
"""Archive round-two code, config and immutable input identities before launch."""
from __future__ import annotations

import argparse
import difflib
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts/voxtell_dual"))

from dwi_round2_preflight import preflight  # noqa: E402
from train_group import archive_code_snapshot, source_snapshot_files  # noqa: E402
from cue_sfda.engine.dwi_variant_training import absolute_without_symlinks  # noqa: E402


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{__import__('os').getpid()}.writing")
    try:
        temporary.write_text(json.dumps(payload, ensure_ascii=False, sort_keys=True,
                                        indent=2, allow_nan=False) + "\n", encoding="utf-8")
        checked = json.loads(temporary.read_text(encoding="utf-8"))
        if checked != payload:
            raise IOError("Round-two archive verification failed")
        temporary.replace(path)
    finally:
        if temporary.exists() and not temporary.is_symlink():
            temporary.unlink()


def archive(config_path: Path) -> dict:
    config_path = Path(config_path).resolve()
    checks = preflight(config_path)
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    run_root = Path(config["experiment"]["run_root"]).expanduser()
    if not run_root.is_absolute():
        run_root = ROOT / run_root
    run_root = absolute_without_symlinks(run_root)
    provenance = run_root / "provenance"
    provenance.mkdir(parents=True, exist_ok=True)
    external_root = Path(config["model"]["voxtell_root"]).expanduser().resolve()
    code_files = source_snapshot_files(config_path, external_root)
    code_hashes = {str(path.relative_to(ROOT) if path.is_relative_to(ROOT) else path): sha256(path)
                   for path in code_files}
    snapshot = archive_code_snapshot(ROOT, code_files, code_hashes, run_root)
    baseline_path = Path(config["baseline"]["report"]).expanduser()
    if not baseline_path.is_absolute():
        baseline_path = ROOT / baseline_path
    baseline_path = baseline_path.resolve()
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    baseline_root = Path(baseline["run_root"]).expanduser().resolve()
    input_paths = {
        "raw_checkpoint": Path(config["model"]["model_dir"]).expanduser() / "checkpoint_final.pth",
        "split": Path(config["data"]["split_json"]).expanduser(),
        "raw_supervision_manifest": Path(config["assets"]["raw_supervision_dir"]).expanduser() / "manifest.json",
        "raw_view_manifest": Path(config["assets"]["raw_train_manifest"]).expanduser(),
        "pair_manifest": Path(config["paired_training"]["cache_dir"]).expanduser() / "manifest.json",
        "baseline_report": baseline_path,
    }
    for group in ("DWI_J", "DWI_R", "DWI_P"):
        lab = baseline_root / "experiments" / group / "attempt-001"
        input_paths[f"{group}_resolved_config"] = lab / "resolved_config.json"
        input_paths[f"{group}_best"] = lab / "checkpoints/best.ckpt"
        input_paths[f"{group}_latest"] = lab / "checkpoints/latest.ckpt"
        input_paths[f"{group}_step0"] = lab / "step0_identity.json"
    input_hashes = {}
    for key, path in input_paths.items():
        path = path.resolve()
        if path.is_symlink() or not path.is_file():
            raise FileNotFoundError(f"Round-two archive input missing or unsafe: {path}")
        input_hashes[key] = {"path": str(path), "sha256": sha256(path), "bytes": path.stat().st_size}

    diff_lines = []
    source_changes = []
    for path in code_files:
        try:
            relative = str(path.relative_to(ROOT))
        except ValueError:
            continue
        current = path.read_text(encoding="utf-8").splitlines(keepends=True)
        baseline_result = subprocess.run(
            ["git", "show", f"953408c:{relative}"], cwd=ROOT,
            capture_output=True, check=False,
        )
        if baseline_result.returncode == 0:
            previous_text = baseline_result.stdout.decode("utf-8")
            status = "modified" if previous_text.splitlines(keepends=True) != current else "unchanged"
        else:
            previous_text = ""
            status = "added"
        source_changes.append({"path": relative, "status_vs_953408c": status,
                               "current_sha256": sha256(path),
                               "baseline_sha256": (hashlib.sha256(baseline_result.stdout).hexdigest()
                                                   if baseline_result.returncode == 0 else None)})
        if status != "unchanged":
            diff_lines.extend(difflib.unified_diff(
                previous_text.splitlines(keepends=True), current,
                fromfile=f"953408c/{relative}", tofile=f"worktree/{relative}",
            ))
    diff_path = provenance / "round2_source_changes.diff"
    diff_temp = diff_path.with_name(diff_path.name + f".{__import__('os').getpid()}.writing")
    diff_temp.write_text("".join(diff_lines), encoding="utf-8")
    diff_temp.replace(diff_path)
    config_copy = provenance / "dwi_recovery_round2.yaml"
    shutil.copy2(config_path, config_copy)
    manifest = {
        "schema": "cue-sfda-dwi-round2-provenance-v1", "status": "archived_prelaunch",
        "baseline_commit": "953408c", "config_path": str(config_path),
        "config_sha256": sha256(config_path), "config_archive": str(config_copy),
        "config_archive_sha256": sha256(config_copy),
        "source_snapshot_dir": str(snapshot),
        "source_snapshot_identity": snapshot.name,
        "source_snapshot_manifest_sha256": sha256(snapshot / "source_manifest.json"),
        "source_files": source_changes,
        "source_diff_path": str(diff_path), "source_diff_sha256": sha256(diff_path),
        "preflight": checks,
        "read_only_inputs": input_hashes,
        "groups": ["DWI_Anchor", "DWI_Near"],
        "gpu_assignment": {"DWI_Anchor": 0, "DWI_Near": 1},
        "full_training_started": False,
    }
    atomic_json(provenance / "round2_source_manifest.json", manifest)
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    manifest = archive(args.config)
    config = yaml.safe_load(args.config.resolve().read_text(encoding="utf-8"))
    run_root = Path(config["experiment"]["run_root"]).expanduser()
    if not run_root.is_absolute():
        run_root = ROOT / run_root
    print(json.dumps({"status": manifest["status"], "snapshot": manifest["source_snapshot_identity"],
                      "config_sha256": manifest["config_sha256"],
                      "source_diff_sha256": manifest["source_diff_sha256"],
                      "provenance": str(run_root / "provenance" / "round2_source_manifest.json")}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
