#!/usr/bin/env python3
"""Run and resume the fixed-cache batch-4, reduced-learning-rate A2 arm."""
from __future__ import annotations

import fcntl
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
QUEUE = ROOT / "analysis/hierarchical_stability/experiment_queue.json"
CONFIG = ROOT / "configs/A2_cases4_lr1e-6.yaml"
OUTPUT = ROOT / "outputs/hierarchical_stability/A2_cases4_lr1e-6"
GT = "/data/hilab/datasets/WCH_MRI145/DWI/labels"
EXP_ID = "A2_cases4_lr1e-6"
LOCK = QUEUE.with_suffix(".lock")


def update_queue(**fields: object) -> None:
    with LOCK.open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        queue = json.loads(QUEUE.read_text(encoding="utf-8"))
        entry = next((item for item in queue["experiments"] if item.get("id") == EXP_ID), None)
        if entry is None:
            entry = {
                "id": EXP_ID,
                "config": "configs/A2_cases4_lr1e-6.yaml",
                "output_dir": "outputs/hierarchical_stability/A2_cases4_lr1e-6",
                "learning_rate": 1e-6,
                "source_initialization": "independent VoxTell source checkpoint",
                "cache_protocol": "hard-linked frozen-source version0 cache cloned from completed A1_lr1e-6; cache metadata copied independently; refresh disabled",
                "strategy": "M3-discount with 4 cases per optimizer step; same A2 sampling/loss protocol, lr reduced from 5e-6 to 1e-6",
                "optimizer_step_batch_cases": 4,
                "iterations": 2000,
                "command": "CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src python -u -m cue_sfda.cli train --config configs/A2_cases4_lr1e-6.yaml --gt-path /data/hilab/datasets/WCH_MRI145/DWI/labels --gpu-id 0",
                "resume": "CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src python -u -m cue_sfda.cli train --config configs/A2_cases4_lr1e-6.yaml --gt-path /data/hilab/datasets/WCH_MRI145/DWI/labels --gpu-id 0 --resume outputs/hierarchical_stability/A2_cases4_lr1e-6/checkpoints/latest.pt",
            }
            queue["experiments"].append(entry)
        entry.update(fields)
        queue["phase"] = "A2 batch-4 low-rate stability follow-up"
        queue["last_reviewed_local"] = time.strftime("%Y-%m-%d %H:%M CST")
        temporary = QUEUE.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(queue, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        temporary.replace(QUEUE)
        fcntl.flock(lock, fcntl.LOCK_UN)


def free_gpus() -> list[int]:
    output = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
        text=True,
    )
    return [int(row.split(",")[0].strip()) for row in output.splitlines() if int(row.split(",")[1].strip()) < 1000]


def current_iteration() -> int:
    found = []
    summary = OUTPUT / "training_summary.json"
    if summary.exists():
        try:
            found.append(int(json.loads(summary.read_text()).get("iterations_completed", 0)))
        except (OSError, ValueError, json.JSONDecodeError):
            pass
    log = OUTPUT / "run.log"
    if log.exists():
        import re
        found.extend(int(value) for value in re.findall(r"iteration=(\d+)/2000", log.read_text(errors="ignore")))
    return max(found, default=0)


def launch(gpu: int, resume: bool) -> subprocess.Popen:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    command = [
        sys.executable, "-u", "-m", "cue_sfda.cli", "train",
        "--config", str(CONFIG), "--gt-path", GT, "--gpu-id", "0",
    ]
    if resume:
        command += ["--resume", str(OUTPUT / "checkpoints/latest.pt")]
    environment = os.environ.copy()
    environment["CUDA_VISIBLE_DEVICES"] = str(gpu)
    environment["PYTHONPATH"] = str(ROOT / "src") + os.pathsep + environment.get("PYTHONPATH", "")
    log = (OUTPUT / "run.log").open("a", encoding="utf-8")
    process = subprocess.Popen(
        command, cwd=ROOT, env=environment, stdin=subprocess.DEVNULL,
        stdout=log, stderr=subprocess.STDOUT, start_new_session=True, close_fds=True,
    )
    update_queue(
        status=f"training_iteration_{current_iteration()}", physical_gpu=gpu,
        worker_pid=process.pid, started_local=time.strftime("%Y-%m-%d %H:%M CST"),
        latest_validated_iteration=max(
            (int(path.name.split("_")[-1]) for path in (OUTPUT / "validation").glob("iteration_*")),
            default=0,
        ),
    )
    return process


def main() -> None:
    if not (OUTPUT / "dynamic_hard_cache/version_0000/metadata.json").exists():
        raise RuntimeError("Independent frozen-source cache is missing or incomplete")
    gpu = 0
    while gpu not in free_gpus():
        available = free_gpus()
        if available:
            gpu = available[0]
            break
        time.sleep(60)
    process = launch(gpu, resume=(OUTPUT / "checkpoints/latest.pt").exists())
    while True:
        try:
            return_code = process.wait(timeout=60)
        except subprocess.TimeoutExpired:
            iteration = current_iteration()
            validated = sorted((OUTPUT / "validation").glob("iteration_*"))
            fields: dict[str, object] = {"last_observed_iteration": iteration, "status": f"training_iteration_{iteration}"}
            if validated:
                last = validated[-1]
                fields["latest_validated_iteration"] = int(last.name.split("_")[-1])
                summary_path = last / "metrics_summary.csv"
                if summary_path.exists():
                    import csv
                    with summary_path.open(encoding="utf-8", newline="") as handle:
                        fields["latest_validated_dice"] = float(next(csv.DictReader(handle))["mean_dice"])
            update_queue(**fields)
            continue
        iteration = current_iteration()
        early_stop_path = OUTPUT / "early_stopping.json"
        stop_reason = None
        if early_stop_path.exists():
            stop_reason = json.loads(early_stop_path.read_text()).get("stop_reason")
        if iteration >= 2000 or stop_reason:
            terminal = "completed" if iteration >= 2000 else "stopped_by_training_gate"
            update_queue(status=terminal, last_observed_iteration=iteration, worker_return_code=return_code)
            return
        if return_code != 0:
            update_queue(last_worker_return_code=return_code, last_observed_iteration=iteration)
        time.sleep(10)
        available = free_gpus()
        if not available:
            while not available:
                time.sleep(60)
                available = free_gpus()
        gpu = gpu if gpu in available else available[0]
        process = launch(gpu, resume=True)


if __name__ == "__main__":
    main()
