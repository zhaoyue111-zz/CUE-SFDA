#!/usr/bin/env python3
"""Persistent, resumable Stage2 seed-43 scheduler using the isolated legacy runner."""
from __future__ import annotations

import fcntl
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from common import LAB, ROOT, atomic_json, sha256_file

RUNTIME = LAB / "provenance/seed43_runtime_source"
CONFIG = ROOT / "configs/voxtell_peak/C0_seed43_N1.yaml"
OUT = LAB / "C0/seed43/train"
STATUS = LAB / "scheduler/seed43_queue.json"
LOCK = LAB / "scheduler/seed43_queue.lock"
LOG = LAB / "scheduler/logs/C0_seed43_train.log"


def process_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    try:
        command = Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ")
    except OSError:
        return False
    return str(RUNTIME / "scripts/run_p3a_refreshed_supervision.py").encode() in command


def validate_complete() -> dict:
    curve = OUT / "training_curve.csv"
    latest = OUT / "checkpoints/latest.pt"
    required_nodes = [OUT / f"checkpoints/iteration_{n:06d}.pt" for n in range(300, 601, 30)]
    if not curve.is_file() or not latest.is_file() or any(not p.is_file() for p in required_nodes):
        raise RuntimeError("Training exited without the complete 300--600 checkpoint grid")
    import csv
    with curve.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 300 or int(rows[-1]["iteration"]) != 600:
        raise RuntimeError(f"Training curve has {len(rows)} iterations, expected 300")
    return {"training_rows": len(rows), "first_iteration": int(rows[0]["iteration"]),
            "last_iteration": int(rows[-1]["iteration"]),
            "checkpoint_sha256": {str(p.name): sha256_file(p) for p in [latest, *required_nodes]}}


def main() -> int:
    STATUS.parent.mkdir(parents=True, exist_ok=True)
    LOG.parent.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, str(RUNTIME / "scripts/run_p3a_refreshed_supervision.py"),
               "--config", str(CONFIG), "--method", "N1", "--gpu-id", "0",
               "--checkpoint", "/home/ubuntu/zy/pythoncode/sfda/backup/CUE-SFDA-Stage1/outputs/ema_self_training/P3a/checkpoints/iteration_000300.pt",
               "--output-dir", str(OUT)]
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(RUNTIME / "src") + os.pathsep + str(ROOT / "src")
    environment["VOXTELL_PEAK_PROMPT_CACHE"] = str(LAB / "prompt_cache/native_gpu0")
    environment["CUDA_VISIBLE_DEVICES"] = "0"
    config_identity = sha256_file(CONFIG)
    runner_identity = sha256_file(command[1])
    with LOCK.open("a+") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        previous = json.loads(STATUS.read_text()) if STATUS.is_file() else {}
        if previous and (previous.get("config_sha256") != config_identity or previous.get("runner_sha256") != runner_identity):
            raise RuntimeError("Existing seed43 scheduler state has another config/runner identity")
        if previous.get("status") == "completed":
            verified = validate_complete()
            print(json.dumps({"event": "already_complete", **verified}, sort_keys=True))
            return 0
        old_pid = int(previous.get("pid", -1))
        attached = process_alive(old_pid)
        atomic_json(STATUS, {"schema": "voxtell-peak-seed43-queue-v1", "status": "running",
                             "config_sha256": config_identity, "runner_sha256": runner_identity,
                             "command": command, "pid": old_pid if attached else None,
                             "attached_to_existing_process": attached, "log": str(LOG),
                             "started_epoch": previous.get("started_epoch", time.time()),
                             "updated_epoch": time.time()})
        if attached:
            child = None
            with LOG.open("ab") as stream:
                while process_alive(old_pid):
                    time.sleep(10)
                    atomic_json(STATUS, {**json.loads(STATUS.read_text()), "pid": old_pid,
                                         "updated_epoch": time.time()})
            # wait on the recovered training process without relying on its old parent.
            result = subprocess.run(["bash", "-lc", f"while kill -0 {old_pid} 2>/dev/null; do sleep 10; done"], check=False)
            exit_code = result.returncode
        else:
            with LOG.open("ab") as stream:
                stream.write(("\n=== seed43 scheduler start " + time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()) + " ===\n").encode())
                stream.flush()
                child = subprocess.Popen(command, cwd=ROOT, env=environment, stdout=stream, stderr=subprocess.STDOUT,
                                         start_new_session=True)
            atomic_json(STATUS, {**json.loads(STATUS.read_text()), "pid": child.pid,
                                 "updated_epoch": time.time()})
            while (exit_code := child.poll()) is None:
                time.sleep(10)
                state = json.loads(STATUS.read_text())
                state.update({"pid": child.pid, "updated_epoch": time.time()})
                atomic_json(STATUS, state)
        final = {**json.loads(STATUS.read_text()), "exit_code": int(exit_code),
                 "finished_epoch": time.time(), "updated_epoch": time.time()}
        if exit_code == 0:
            final["status"] = "completed"
            final["verified"] = validate_complete()
        else:
            final["status"] = "failed"
            final["log_tail"] = LOG.read_text(errors="replace")[-8000:]
        atomic_json(STATUS, final)
        print(json.dumps({"event": final["status"], "exit_code": exit_code,
                          "verified": final.get("verified")}, sort_keys=True))
        return int(exit_code)


if __name__ == "__main__":
    raise SystemExit(main())
