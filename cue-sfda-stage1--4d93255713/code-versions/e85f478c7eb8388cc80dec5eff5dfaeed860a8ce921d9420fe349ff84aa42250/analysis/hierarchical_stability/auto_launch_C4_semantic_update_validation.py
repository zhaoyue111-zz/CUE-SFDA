#!/usr/bin/env python3
"""Keep the C4 semantic-update-validation arm running and resume from latest.pt."""
import json
import fcntl
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
QUEUE = ROOT / "analysis/hierarchical_stability/experiment_queue.json"
EXP_ID = os.environ.get("CUE_EXP_ID", "C2_source_anchor_lr5e-6")
LOG = ROOT / "analysis/hierarchical_stability" / f"auto_launch_{EXP_ID}.log"
OUTPUT = ROOT / "outputs/hierarchical_stability" / EXP_ID
CONFIG = ROOT / "configs" / f"{EXP_ID}.yaml"
GT = "/data/hilab/datasets/WCH_MRI145/DWI/labels"


def note(message: str) -> None:
    with LOG.open("a", encoding="utf-8") as handle:
        handle.write(time.strftime("%Y-%m-%d %H:%M:%S %Z ") + message + "\n")
        handle.flush()


def load_queue() -> dict:
    return json.loads(QUEUE.read_text(encoding="utf-8"))


def save_queue_update(update) -> None:
    """Serialize read/modify/write across concurrent experiment supervisors."""
    lock_path = QUEUE.with_suffix(".lock")
    with lock_path.open("a", encoding="utf-8") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        queue = load_queue()
        update(queue)
        temporary = QUEUE.with_suffix(".tmp")
        temporary.write_text(json.dumps(queue, indent=2) + "\n", encoding="utf-8")
        temporary.replace(QUEUE)
        fcntl.flock(lock.fileno(), fcntl.LOCK_UN)


def entry_for(queue: dict) -> dict:
    return next(item for item in queue["experiments"] if item["id"] == EXP_ID)


def alive(pid: int | str | None) -> bool:
    if not pid:
        return False
    try:
        # Linux separates argv entries with NUL bytes in /proc/<pid>/cmdline.
        # Normalize those separators before searching the command line.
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
    cache = OUTPUT / "dynamic_hard_cache"
    if cache.exists():
        return
    source = Path(
        os.environ.get(
            "CUE_CACHE_SOURCE",
            str(ROOT / "outputs/hierarchical_stability/B1_low_only_lr5e-6"),
        )
    ) / "dynamic_hard_cache"
    OUTPUT.mkdir(parents=True, exist_ok=True)
    subprocess.run(["cp", "-al", str(source), str(cache)], check=True)
    for metadata in cache.rglob("metadata.json"):
        original = source / metadata.relative_to(cache)
        metadata.unlink()
        import shutil

        shutil.copy2(original, metadata)
    note("Created independent Dynamic-hard metadata over immutable source-cache arrays")


def publish_live_state(queue: dict, entry: dict) -> None:
    summary_path = OUTPUT / "training_summary.json"
    if summary_path.is_file():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        entry["last_observed_iteration"] = int(summary.get("iterations_completed", 0))
        entry["last_checkpoint_iteration"] = int(summary.get("iterations_completed", 0))
        entry["optimizer_steps"] = int(summary.get("optimizer_steps", 0))
        entry["parameter_update_diagnostics"] = summary.get("parameter_update_diagnostics", {})
        entry["remote_background_loss_means"] = summary.get("liver_loss_means", {})
        entry["remote_background_support_fraction"] = summary.get(
            "hierarchical_component_means", {}
        ).get("remote_background_support_fraction")
    validations = sorted((OUTPUT / "validation").glob("iteration_*/metrics_summary.csv"))
    if validations:
        latest = validations[-1]
        with latest.open(newline="", encoding="utf-8") as handle:
            import csv

            row = next(csv.DictReader(handle))
        iteration = int(latest.parent.name.rsplit("_", 1)[-1])
        entry.update(
            latest_validated_iteration=iteration,
            latest_validated_dice=float(row["mean_dice"]),
            latest_validated_miou=float(row["mean_iou"]),
        )
        entry["status"] = f"training_iteration_{iteration}"
    def update(latest: dict) -> None:
        current = entry_for(latest)
        current.update(entry)
        latest["last_reviewed_local"] = time.strftime("%Y-%m-%d %H:%M %Z")

    save_queue_update(update)


def launch(gpu: int, resume: bool) -> int:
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
    def update(queue: dict) -> None:
        entry = entry_for(queue)
        entry.update(
            status="training_started_by_queue",
            physical_gpu=gpu,
            worker_pid=process.pid,
            started_local=time.strftime("%Y-%m-%d %H:%M %Z"),
            resume=resume,
            command=" ".join([f"CUDA_VISIBLE_DEVICES={gpu}", "PYTHONPATH=src"] + command),
        )
        queue["phase"] = entry.get(
            "phase", "C4 semantic gate + source-anchor + ROI-masked B2"
        )

    save_queue_update(update)
    note(f"started {EXP_ID} pid={process.pid} on GPU{gpu}; resume={resume}")
    return process.pid


def main() -> None:
    note(f"{EXP_ID} supervisor started; wait for a free GPU and auto-resume from latest.pt")
    while True:
        queue = load_queue()
        entry = entry_for(queue)
        if entry.get("status") in {
            "completed",
            "stopped_collapse_gate",
            "stopped_ineffective_gate",
        }:
            note(f"{EXP_ID} terminal status={entry['status']}; exiting")
            return
        pid = entry.get("worker_pid")
        if pid and entry.get("status", "").startswith("training"):
            if alive(pid):
                publish_live_state(queue, entry)
                time.sleep(60)
                continue
            summary = OUTPUT / "training_summary.json"
            iterations = (
                int(json.loads(summary.read_text()).get("iterations_completed", 0))
                if summary.is_file()
                else 0
            )
            if iterations >= 2000:
                def update(latest: dict) -> None:
                    current = entry_for(latest)
                    current.update(status="completed", last_observed_iteration=iterations)
                save_queue_update(update)
                note(f"{EXP_ID} completed 2,000 visits")
                return
            available = free_gpus()
            if not available:
                time.sleep(60)
                continue
            launch(entry.get("physical_gpu") if entry.get("physical_gpu") in available else available[0], True)
            continue
        available = free_gpus()
        if available:
            clone_cache()
            launch(available[0], (OUTPUT / "checkpoints/latest.pt").is_file())
            continue
        time.sleep(60)


if __name__ == "__main__":
    main()
