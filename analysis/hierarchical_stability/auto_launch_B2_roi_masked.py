#!/usr/bin/env python3
"""Queue the padding-masked B2 follow-up after both B1 arms finish."""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
QUEUE = ROOT / "analysis/hierarchical_stability/experiment_queue.json"
LOG = ROOT / "analysis/hierarchical_stability/auto_launch_B2_roi_masked.log"
ID = "B2_roi_masked_local_pe_lr5e-6"
CONFIG = ROOT / "configs/B2_local_pe_strategy_roi_masked_lr5e-6.yaml"
OUTPUT = ROOT / "outputs/hierarchical_stability/B2_local_pe_strategy_roi_masked_lr5e-6"
CACHE = OUTPUT / "dynamic_hard_cache"
SOURCE_CACHE = ROOT / "outputs/hierarchical_stability/A1_lr5e-6/dynamic_hard_cache"
GT = "/data/hilab/datasets/WCH_MRI145/DWI/labels"


def note(message: str) -> None:
    with LOG.open("a", encoding="utf-8") as handle:
        handle.write(time.strftime("%Y-%m-%d %H:%M:%S %Z ") + message + "\n")
        handle.flush()


def load_queue() -> dict:
    return json.loads(QUEUE.read_text(encoding="utf-8"))


def alive(pid: int | str | None) -> bool:
    if not pid:
        return False
    try:
        command = Path(f"/proc/{int(pid)}/cmdline").read_bytes().replace(b"\0", b" ")
        return b"cue_sfda.cli train" in command
    except (FileNotFoundError, ProcessLookupError, ValueError):
        return False


def free_gpus() -> list[int]:
    output = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
        text=True,
    )
    return [
        int(line.split(",")[0].strip())
        for line in output.splitlines()
        if int(line.split(",")[1].strip()) < 1000
    ]


def clone_cache() -> None:
    if CACHE.exists():
        return
    OUTPUT.mkdir(parents=True, exist_ok=True)
    subprocess.run(["cp", "-al", str(SOURCE_CACHE), str(CACHE)], check=True)
    for metadata in CACHE.rglob("metadata.json"):
        source = SOURCE_CACHE / metadata.relative_to(CACHE)
        metadata.unlink()
        shutil.copy2(source, metadata)
    note("Created independent metadata and hard-linked immutable source-cache arrays")


def launch(gpu: int, resume: bool) -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    command = [
        sys.executable,
        "-u",
        "-m",
        "cue_sfda.cli",
        "train",
        "--config",
        str(CONFIG),
        "--gt-path",
        GT,
        "--gpu-id",
        "0",
    ]
    checkpoint = OUTPUT / "checkpoints/latest.pt"
    if resume and checkpoint.is_file():
        command.extend(["--resume", str(checkpoint)])
    environment = os.environ.copy()
    environment["CUDA_VISIBLE_DEVICES"] = str(gpu)
    environment["PYTHONPATH"] = str(ROOT / "src") + os.pathsep + environment.get("PYTHONPATH", "")
    with (OUTPUT / "run.log").open("a", encoding="utf-8") as log:
        process = subprocess.Popen(
            command,
            cwd=ROOT,
            env=environment,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            close_fds=True,
        )
    queue = load_queue()
    entry = next(item for item in queue["experiments"] if item["id"] == ID)
    shell_command = " ".join([f"CUDA_VISIBLE_DEVICES={gpu}", "PYTHONPATH=src"] + command)
    entry.update(
        status="training_started_by_queue",
        physical_gpu=gpu,
        worker_pid=process.pid,
        started_local=time.strftime("%Y-%m-%d %H:%M %Z"),
        command=shell_command,
        resume=shell_command if "--resume" in command else None,
    )
    queue["phase"] = "ROI-masked B2 local-PE follow-up"
    queue["last_reviewed_local"] = time.strftime("%Y-%m-%d %H:%M %Z")
    QUEUE.write_text(json.dumps(queue, indent=2) + "\n", encoding="utf-8")
    note(f"started {ID} pid={process.pid} on physical GPU{gpu}; resume={resume}")


def main() -> None:
    note("watcher started; waiting for both B1 arms to complete")
    while True:
        queue = load_queue()
        entry = next(item for item in queue["experiments"] if item["id"] == ID)
        b1_ids = ("B1_high_only_lr5e-6", "B1_low_only_lr5e-6")
        b1 = [next(item for item in queue["experiments"] if item["id"] == key) for key in b1_ids]
        if entry.get("status") == "completed":
            note("ROI-masked B2 completed; watcher exiting")
            return
        if entry.get("worker_pid") and entry.get("status", "").startswith("training"):
            if alive(entry["worker_pid"]):
                time.sleep(60)
                continue
            summary = OUTPUT / "training_summary.json"
            iterations = int(json.loads(summary.read_text()).get("iterations_completed", 0)) if summary.exists() else 0
            if iterations >= 2000:
                entry.update(status="completed", last_observed_iteration=iterations)
                queue["last_reviewed_local"] = time.strftime("%Y-%m-%d %H:%M %Z")
                QUEUE.write_text(json.dumps(queue, indent=2) + "\n", encoding="utf-8")
                note("ROI-masked B2 completed 2,000 visits")
                return
            available = free_gpus()
            if not available:
                time.sleep(60)
                continue
            launch(entry.get("physical_gpu") if entry.get("physical_gpu") in available else available[0], True)
            continue
        high_done = b1[0].get("status") in {"completed", "stopped_collapse_gate"}
        low_active = b1[1].get("status", "").startswith("training") and alive(b1[1].get("worker_pid"))
        all_b1_terminal = all(item.get("status") in {"completed", "stopped_collapse_gate"} for item in b1)
        if (high_done and low_active) or all_b1_terminal:
            available = free_gpus()
            if available:
                clone_cache()
                launch(available[0], (OUTPUT / "checkpoints/latest.pt").exists())
                continue
        time.sleep(60)


if __name__ == "__main__":
    main()
