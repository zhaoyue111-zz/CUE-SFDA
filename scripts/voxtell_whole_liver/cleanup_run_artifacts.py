#!/usr/bin/env python3
"""Safely remove only orphaned atomic-write temporaries in this run's LAB_DIRs."""
from __future__ import annotations

import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    args = parser.parse_args()
    root = args.run_root.resolve()
    experiment_root = root / "experiments"
    if root.is_symlink() or experiment_root.is_symlink() or not experiment_root.is_dir():
        raise ValueError(f"Unsafe or missing run output root: {experiment_root}")
    records = []
    for group_dir in sorted(experiment_root.iterdir()):
        if group_dir.is_symlink() or not group_dir.is_dir():
            continue
        for lab in sorted(group_dir.iterdir()):
            if lab.is_symlink() or not lab.is_dir() or not lab.name.startswith("attempt-"):
                continue
            resolved = lab.resolve()
            if not resolved.is_relative_to(root):
                raise ValueError(f"LAB_DIR escaped the run root: {lab}")
            removed = []
            for current, directories, filenames in os.walk(resolved, topdown=True, followlinks=False):
                current_path = Path(current)
                directories[:] = [name for name in directories if not (current_path / name).is_symlink()]
                for name in filenames:
                    path = current_path / name
                    if not name.endswith(".writing") or path.is_symlink():
                        continue
                    size = path.stat(follow_symlinks=False).st_size
                    path.unlink()
                    removed.append({"path": str(path.relative_to(resolved)), "bytes": size,
                                    "reason": "orphaned temporary file from interrupted atomic write"})
            weights = {}
            for kind in ("best", "latest"):
                path = resolved / "checkpoints" / f"{kind}.ckpt"
                weights[kind] = {"path": str(path), "retained": path.is_file() and not path.is_symlink(),
                                 "bytes": path.stat().st_size if path.is_file() and not path.is_symlink() else 0}
            record = {
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "phase": "post_run_cleanup_audit",
                "group": group_dir.name,
                "lab_dir": str(resolved),
                "removed": removed,
                "bytes_freed": sum(item["bytes"] for item in removed),
                "retained_weights": weights,
                "retained_metrics_logs_predictions_and_failure_records": True,
                "reason_if_nothing_removed": "No safe orphaned temporary files found; all required outputs and recoverable checkpoints were preserved.",
            }
            with (resolved / "cleanup.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(record, sort_keys=True) + "\n")
                stream.flush()
                os.fsync(stream.fileno())
            records.append(record)
    report = {"status": "complete", "run_root": str(root), "lab_dirs_audited": len(records),
              "removed_file_count": sum(len(record["removed"]) for record in records),
              "bytes_freed": sum(record["bytes_freed"] for record in records),
              "lab_dirs": records,
              "scope_note": "Only .writing temporaries under this task's experiments/*/attempt-* directories were considered. No predictions, metrics, logs, checkpoints, source, datasets, or other run roots were removed."}
    report_path = root / "report" / "cleanup_audit.json"
    if report_path.exists() or report_path.is_symlink():
        raise FileExistsError(f"Refusing to overwrite cleanup report: {report_path}")
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"status": report["status"], "lab_dirs_audited": report["lab_dirs_audited"],
                      "removed_file_count": report["removed_file_count"], "bytes_freed": report["bytes_freed"],
                      "cleanup_report": str(report_path)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
