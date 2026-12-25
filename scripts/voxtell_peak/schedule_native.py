#!/usr/bin/env python3
"""Persistent two-GPU scheduler for the frozen C0/C1 native-node evaluations."""
from __future__ import annotations

import fcntl
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from common import LAB, ROOT, atomic_json, load_config, sha256_file


def main() -> int:
    scheduler_dir = LAB / "scheduler"
    logs_dir = scheduler_dir / "logs"
    scheduler_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)
    lock_path = scheduler_dir / "native.lock"
    with lock_path.open("a+") as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("A native inference scheduler is already active") from exc
        identity = {
            "schema": "voxtell-peak-persistent-queue-v1",
            "groups": {"C0": {"seed": 42, "physical_gpu": 0}, "C1": {"seed": 42, "physical_gpu": 1}},
            "nodes": list(range(300, 601, 30)),
            "config_sha256": sha256_file(ROOT / "configs/voxtell_peak/experiment.json"),
            "split_sha256": sha256_file(Path(load_config()["data"]["split_json"])),
            "runner_sha256": sha256_file(ROOT / "scripts/voxtell_peak/infer_nodes.py"),
            "source_sha256": {name: sha256_file(ROOT / name) for name in (
                "src/cue_sfda/modeling/voxtell.py", "src/cue_sfda/evaluation.py",
                "src/cue_sfda/data/volumes.py")},
        }
        state_path = scheduler_dir / "native_queue.json"
        if state_path.is_file():
            old = json.loads(state_path.read_text(encoding="utf-8"))
            for key, value in identity.items():
                if old.get(key) != value:
                    raise ValueError(f"Persisted queue identity changed at {key}; use a new LAB_DIR")
        state = {**identity, "status": "running", "updated_epoch": time.time(), "jobs": {}}
        procs: dict[str, subprocess.Popen] = {}
        handles = {}
        for group, gpu in (("C0", 0), ("C1", 1)):
            log_path = logs_dir / f"{group}_seed42_native.log"
            handles[group] = log_path.open("a", encoding="utf-8", buffering=1)
            command = [sys.executable, str(ROOT / "scripts/voxtell_peak/infer_nodes.py"),
                       "--group", group, "--seed", "42", "--gpu", str(gpu)]
            env = dict(os.environ)
            env["CUDA_VISIBLE_DEVICES"] = str(gpu)
            env["PYTHONUNBUFFERED"] = "1"
            env["PYTHONPATH"] = str(ROOT / "src") + os.pathsep + str(ROOT / "scripts/voxtell_peak") + os.pathsep + env.get("PYTHONPATH", "")
            process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=handles[group], stderr=subprocess.STDOUT)
            procs[group] = process
            state["jobs"][group] = {"seed": 42, "gpu": gpu, "pid": process.pid, "command": command,
                                    "log": str(log_path), "status": "running", "exit_code": None,
                                    "started_epoch": time.time()}
            atomic_json(state_path, state)
            print(json.dumps({"event": "job_started", "group": group, "gpu": gpu,
                              "pid": process.pid, "log": str(log_path)}, sort_keys=True), flush=True)
        while procs:
            for group in list(procs):
                process = procs[group]
                code = process.poll()
                if code is None:
                    continue
                state["jobs"][group]["status"] = "completed" if code == 0 else "failed"
                state["jobs"][group]["exit_code"] = int(code)
                state["jobs"][group]["finished_epoch"] = time.time()
                del procs[group]
                print(json.dumps({"event": "job_finished", "group": group, "exit_code": int(code)}, sort_keys=True), flush=True)
                atomic_json(state_path, state)
            state["updated_epoch"] = time.time()
            atomic_json(state_path, state)
            time.sleep(10)
        for handle in handles.values():
            handle.close()
        failed = [key for key, job in state["jobs"].items() if job["status"] != "completed"]
        state["status"] = "failed" if failed else "completed"
        state["failed_jobs"] = failed
        state["finished_epoch"] = time.time()
        atomic_json(state_path, state)
        return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
