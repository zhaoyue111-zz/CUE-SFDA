#!/usr/bin/env python3
"""Start the queued A1 1e-6 arm on the first freed physical GPU."""
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
QUEUE = ROOT / "analysis/hierarchical_stability/experiment_queue.json"
LOG = ROOT / "analysis/hierarchical_stability/auto_launch_lr1e-6.log"
SOURCE_CACHE = ROOT / "outputs/hierarchical_stability/A1_lr5e-6/dynamic_hard_cache"
TARGET_CACHE = ROOT / "outputs/hierarchical_stability/A1_lr1e-6/dynamic_hard_cache"
CONFIG = ROOT / "configs/hierarchical_A1_lr1e-6.yaml"
OUTPUT = ROOT / "outputs/hierarchical_stability/A1_lr1e-6"
GT = "/data/hilab/datasets/WCH_MRI145/DWI/labels"


def note(message):
    with LOG.open("a") as f:
        f.write(time.strftime("%Y-%m-%d %H:%M:%S %Z ") + message + "\n")
        f.flush()


def load_queue():
    return json.loads(QUEUE.read_text())


def process_alive(pid):
    try:
        raw = Path(f"/proc/{int(pid)}/cmdline").read_bytes().replace(b"\0", b" ")
        return b"cue_sfda.cli train" in raw
    except (FileNotFoundError, ProcessLookupError, ValueError):
        return False


def free_gpus():
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
        text=True,
    )
    return [int(line.split(",")[0].strip()) for line in out.splitlines()
            if int(line.split(",")[1].strip()) < 1000]


def clone_cache():
    if TARGET_CACHE.exists():
        return
    TARGET_CACHE.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["cp", "-al", str(SOURCE_CACHE), str(TARGET_CACHE)], check=True)
    for metadata in TARGET_CACHE.rglob("metadata.json"):
        source = SOURCE_CACHE / metadata.relative_to(TARGET_CACHE)
        if metadata.exists():
            metadata.unlink()
        shutil.copy2(source, metadata)
    note("Created 1e-6 version-0 cache using hard-linked immutable case arrays and independent metadata")


def main():
    note("watcher started; waiting for either A1 process to free a GPU")
    while True:
        queue = load_queue()
        arms = [e for e in queue["experiments"] if e["id"] in {"A1_lr1e-5_control", "A1_lr5e-6", "A1_lr1e-6"}]
        pids = {int(e["worker_pid"]): e for e in arms if e.get("worker_pid")}
        terminal_statuses = {"stopped_collapse_gate", "completed"}
        dead = [
            pid for pid, entry in pids.items()
            if not process_alive(pid) and entry.get("status") not in terminal_statuses
        ]
        if dead:
            # An unexpected exit before the 2,000-iteration budget is a resume,
            # not a reason to skip ahead in the queue.
            incomplete = []
            for pid in dead:
                prior = pids[pid]
                if prior.get("status") == "stopped_collapse_gate":
                    continue
                summary_path = ROOT / prior["output_dir"] / "training_summary.json"
                iterations = 0
                if summary_path.exists():
                    try:
                        iterations = int(json.loads(summary_path.read_text()).get("iterations_completed", 0))
                    except (ValueError, OSError):
                        pass
                if iterations < int(prior.get("iterations", 2000)):
                    incomplete.append((prior, iterations))
            # Preserve which card became available, then wait for a genuinely idle card.
            chosen = incomplete[0][0] if incomplete else next(
                (pids[pid] for pid in dead if pids[pid].get("physical_gpu") is not None), None
            )
            freed = chosen.get("physical_gpu") if chosen else None
            while True:
                available = free_gpus()
                gpu = int(freed) if freed is not None and int(freed) in available else (available[0] if available else None)
                if gpu is not None:
                    break
                note("A1 process exited but no physical GPU is idle; retrying in 60s")
                time.sleep(60)
            if incomplete:
                prior, completed_iterations = incomplete[0]
                output = ROOT / prior["output_dir"]
                config = ROOT / prior["config"]
                args = [sys.executable, "-u", "-m", "cue_sfda.cli", "train", "--config", str(config), "--gt-path", GT, "--gpu-id", "0", "--resume", str(output / "checkpoints/latest.pt")]
                arm = prior
            elif next(e for e in queue["experiments"] if e["id"] == "A1_lr1e-6").get("status") == "queued_waiting_for_gpu":
                clone_cache()
                OUTPUT.mkdir(parents=True, exist_ok=True)
                args = [sys.executable, "-u", "-m", "cue_sfda.cli", "train", "--config", str(CONFIG), "--gt-path", GT, "--gpu-id", "0"]
                resume = OUTPUT / "checkpoints/latest.pt"
                if resume.exists():
                    args += ["--resume", str(resume)]
                arm = next(e for e in queue["experiments"] if e["id"] == "A1_lr1e-6")
            else:
                for e in arms:
                    if int(e.get("worker_pid", -1)) in dead and e.get("status") != "stopped_collapse_gate":
                        summary_path = ROOT / e["output_dir"] / "training_summary.json"
                        completed = int(json.loads(summary_path.read_text()).get("iterations_completed", 0)) if summary_path.exists() else 0
                        e["status"] = "completed" if completed >= int(e.get("iterations", 2000)) else "process_exited_checkpoint_preserved"
                queue["last_reviewed_local"] = time.strftime("%Y-%m-%d %H:%M %Z")
                QUEUE.write_text(json.dumps(queue, indent=2) + "\n")
                still_active = any(
                    e.get("worker_pid") and process_alive(e["worker_pid"])
                    for e in arms
                    if e.get("status") not in terminal_statuses
                )
                if still_active:
                    note("one A1 arm completed; continuing to monitor remaining A1 process")
                    time.sleep(60)
                    continue
                note("all queued A1 arms have terminal state; watcher exiting")
                return
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = str(gpu)
            env["PYTHONPATH"] = str(ROOT / "src") + os.pathsep + env.get("PYTHONPATH", "")
            output = ROOT / arm["output_dir"]
            output.mkdir(parents=True, exist_ok=True)
            log = (output / "run.log").open("a")
            child = subprocess.Popen(args, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            if incomplete:
                arm.update(status="auto_resumed_after_unexpected_exit", physical_gpu=gpu, worker_pid=child.pid,
                           last_observed_iteration=completed_iterations)
                queue["phase"] = f"resuming {arm['id']} after unexpected exit"
                arm["started_local"] = time.strftime("%Y-%m-%d %H:%M %Z")
                arm["execution_session_id"] = None
                arm["command"] = " ".join([f"CUDA_VISIBLE_DEVICES={gpu}", "PYTHONPATH=src"] + args)
                arm["resume"] = arm["command"]
            else:
                for e in queue["experiments"]:
                    if e["id"] in {"A1_lr1e-5_control", "A1_lr5e-6", "A1_lr1e-6"} and int(e.get("worker_pid", -1)) in dead:
                        if e.get("status") != "stopped_collapse_gate":
                            e["status"] = "completed" if int(json.loads((ROOT / e["output_dir"] / "training_summary.json").read_text()).get("iterations_completed", 0)) >= int(e.get("iterations", 2000)) else "process_exited_checkpoint_preserved"
                arm.update(status="training_started_by_auto_launcher", physical_gpu=gpu, worker_pid=child.pid,
                       started_local=time.strftime("%Y-%m-%d %H:%M %Z"), execution_session_id=None,
                       command=" ".join([f"CUDA_VISIBLE_DEVICES={gpu}", "PYTHONPATH=src"] + args),
                       resume=(" ".join([f"CUDA_VISIBLE_DEVICES={gpu}", "PYTHONPATH=src"] + args) if "--resume" in args else None))
                queue["phase"] = "A1 learning-rate stability; lr1e-6 auto-launched"
            queue["last_reviewed_local"] = time.strftime("%Y-%m-%d %H:%M %Z")
            QUEUE.write_text(json.dumps(queue, indent=2) + "\n")
            note(f"started {arm['id']} pid={child.pid} on physical GPU{gpu}; checkpoint_resume={'--resume' in args}")
            if incomplete:
                continue
            return
        time.sleep(60)


if __name__ == "__main__":
    main()
