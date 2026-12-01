#!/usr/bin/env python3
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch P3a/P3b on two GPUs")
    parser.add_argument("--gt-path", type=Path, required=True)
    parser.add_argument("--gpu-ids", type=int, nargs=2, default=(0, 1))
    parser.add_argument(
        "--output-root", type=Path, default=Path("outputs/otsu_ema_self_training")
    )
    args = parser.parse_args()
    output_root = args.output_root
    if not output_root.is_absolute():
        output_root = (ROOT / output_root).resolve()
    jobs = (
        ("P3a", ROOT / "configs/otsu_p3a_pe.yaml", args.gpu_ids[0]),
        ("P3b", ROOT / "configs/otsu_p3b_probability.yaml", args.gpu_ids[1]),
    )
    processes = []
    for name, config, gpu_id in jobs:
        command = [
            sys.executable,
            str(ROOT / "scripts/run_otsu_ema_self_training.py"),
            "--config", str(config),
            "--gt-path", str(args.gt_path),
            "--gpu-id", str(gpu_id),
            "--output-dir", str(output_root / name),
        ]
        processes.append((name, subprocess.Popen(command, cwd=ROOT)))
    failures = []
    for name, process in processes:
        return_code = process.wait()
        if return_code != 0:
            failures.append((name, return_code))
    if failures:
        raise SystemExit(f"P3 jobs failed: {failures}")


if __name__ == "__main__":
    main()
