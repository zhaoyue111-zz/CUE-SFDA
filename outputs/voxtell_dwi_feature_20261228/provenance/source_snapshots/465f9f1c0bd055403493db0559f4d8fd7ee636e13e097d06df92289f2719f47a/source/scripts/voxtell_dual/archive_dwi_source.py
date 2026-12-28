#!/usr/bin/env python3
"""Archive the DWI protocol's exact source/config snapshot without loading a model."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/voxtell_dual"))
from train_group import archive_code_snapshot, source_snapshot_files


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "configs/voxtell_dual/dwi_same_location.yaml")
    args = parser.parse_args()
    config_path = args.config.resolve()
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    files = source_snapshot_files(config_path, Path(config["model"]["voxtell_root"]))
    code_hashes = {
        str(path.relative_to(ROOT) if path.is_relative_to(ROOT) else path): sha256(path)
        for path in files
    }
    run_root = Path(config["experiment"]["run_root"]).expanduser()
    if not run_root.is_absolute():
        run_root = ROOT / run_root
    snapshot = archive_code_snapshot(ROOT, files, code_hashes, run_root.resolve())
    manifest_path = snapshot / "source_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    print(json.dumps({
        "status": "archived", "snapshot": str(snapshot), "identity": snapshot.name,
        "file_count": len(manifest["files"]), "manifest_sha256": sha256(manifest_path),
        "config": str(config_path), "config_sha256": sha256(config_path),
        "uses_current_code_as_original": False,
    }, ensure_ascii=False, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
