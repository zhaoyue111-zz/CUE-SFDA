#!/usr/bin/env python3
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch independent P1/P2 jobs on two GPUs")
    parser.add_argument("--gt-path", type=Path, required=True)
    parser.add_argument("--gpu-ids", type=int, nargs=2, default=(0, 1))
    parser.add_argument(
        "--output-root", type=Path, default=Path("outputs/ema_self_training")
    )
    args = parser.parse_args()
    output_root = args.output_root
    if not output_root.is_absolute():
        output_root = (ROOT / output_root).resolve()
    jobs = (
        ("P1", ROOT / "configs/ema_p1.yaml", args.gpu_ids[0]),
        ("P2", ROOT / "configs/ema_p2_pe.yaml", args.gpu_ids[1]),
    )
    processes = []
    for name, config, gpu_id in jobs:
        command = [
            sys.executable,
            str(ROOT / "scripts/run_ema_self_training.py"),
            "--config",
            str(config),
            "--gt-path",
            str(args.gt_path),
            "--gpu-id",
            str(gpu_id),
            "--output-dir",
            str(output_root / name),
        ]
        processes.append((name, subprocess.Popen(command, cwd=ROOT)))
    failures = []
    for name, process in processes:
        return_code = process.wait()
        if return_code != 0:
            failures.append((name, return_code))
    if failures:
        raise SystemExit(f"EMA jobs failed: {failures}")


if __name__ == "__main__":
    main()
