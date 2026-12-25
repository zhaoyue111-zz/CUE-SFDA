#!/usr/bin/env python3
"""Persistent resumable queue for C2/42 and C0/43 native node inference."""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from common import LAB, ROOT, atomic_json, sha256_file


def validate_done(group: str, seed: int) -> bool:
    path = LAB / group / f"seed{seed:02d}/native/done.json"
    if not path.is_file():
        return False
    try:
        done = json.loads(path.read_text())
        expected_nodes = [300] if group == "P3a" else list(range(300, 601, 30))
        if done.get("status") != "complete" or done.get("case_count") != 44 or done.get("nodes") != expected_nodes:
            return False
        for step, expected in done.get("node_manifests", {}).items():
            manifest = LAB / group / f"seed{seed:02d}/native/step_{int(step):06d}/sealed_predictions.json"
            if not manifest.is_file() or sha256_file(manifest) != expected:
                return False
        return len(done.get("node_manifests", {})) == len(expected_nodes)
    except Exception:
        return False


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--job", action="append", required=True,
                        help="GROUP:SEED:PHYSICAL_GPU, for example C2:42:0")
    args = parser.parse_args()
    jobs = {}
    for raw in args.job:
        group, seed, gpu = raw.split(":")
        key = f"{group}_seed{int(seed)}"
        if group not in {"P3a", "C0", "C1", "C2"} or int(seed) not in {42, 43} or (int(seed) == 43 and group != "C0") or (group == "P3a" and int(seed) != 42):
            raise ValueError(f"Unsupported registered job: {raw}")
        jobs[key] = {"group": group, "seed": int(seed), "gpu": int(gpu)}
    if len({job["gpu"] for job in jobs.values()}) != len(jobs):
        raise ValueError("At most one job per physical GPU")
    scheduler = LAB / "scheduler"
    log_dir = scheduler / "logs"
    scheduler.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    queue_tag = "_".join(sorted(jobs))
    state_path = scheduler / f"additional_native_{queue_tag}.json"
    with (scheduler / f"additional_native_{queue_tag}.lock").open("a+") as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("Additional native queue is already active") from exc
        identity = {"schema": "voxtell-peak-native-queue-v1", "jobs": jobs,
                    "nodes": list(range(300, 601, 30)),
                    "runner_sha256": sha256_file(ROOT / "scripts/voxtell_peak/infer_nodes.py"),
                    "model_sha256": sha256_file(ROOT / "src/cue_sfda/modeling/voxtell.py"),
                    "split_sha256": sha256_file(Path("/data/hilab/datasets/WCH_MRI145/DWI/split.json"))}
        old = json.loads(state_path.read_text()) if state_path.is_file() else {}
        if old and any(old.get(key) != value for key, value in identity.items()):
            raise ValueError("Persisted native queue identity differs; use a new queue")
        state = {**identity, "status": "running", "started_epoch": old.get("started_epoch", time.time()),
                 "updated_epoch": time.time(), "job_state": old.get("job_state", {})}
        processes: dict[str, subprocess.Popen] = {}
        handles = {}
        for key, job in jobs.items():
            if state["job_state"].get(key, {}).get("status") == "completed" and validate_done(job["group"], job["seed"]):
                continue
            log = log_dir / f"{key}_native.log"
            handles[key] = log.open("a", encoding="utf-8", buffering=1)
            command = [sys.executable, str(ROOT / "scripts/voxtell_peak/infer_nodes.py"),
                       "--group", job["group"], "--seed", str(job["seed"]), "--gpu", str(job["gpu"])]
            env = dict(os.environ)
            env["CUDA_VISIBLE_DEVICES"] = str(job["gpu"])
            env["PYTHONUNBUFFERED"] = "1"
            env["PYTHONPATH"] = str(ROOT / "src") + os.pathsep + str(ROOT / "scripts/voxtell_peak") + os.pathsep + env.get("PYTHONPATH", "")
            process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=handles[key], stderr=subprocess.STDOUT)
            processes[key] = process
            state["job_state"][key] = {**job, "status": "running", "pid": process.pid,
                                       "command": command, "log": str(log), "started_epoch": time.time()}
            atomic_json(state_path, state)
            print(json.dumps({"event": "job_started", "job": key, "pid": process.pid, "gpu": job["gpu"]}), flush=True)
        while processes:
            for key, process in list(processes.items()):
                code = process.poll()
                if code is None:
                    continue
                job = jobs[key]
                complete = code == 0 and validate_done(job["group"], job["seed"])
                state["job_state"][key].update({"status": "completed" if complete else "failed",
                                                "exit_code": int(code), "finished_epoch": time.time()})
                del processes[key]
                print(json.dumps({"event": "job_finished", "job": key, "exit_code": code,
                                  "sealed_complete": complete}), flush=True)
                atomic_json(state_path, state)
            state["updated_epoch"] = time.time()
            atomic_json(state_path, state)
            time.sleep(10)
        for handle in handles.values():
            handle.close()
        failed = [key for key in jobs if not validate_done(jobs[key]["group"], jobs[key]["seed"])]
        state.update({"status": "failed" if failed else "completed", "failed_jobs": failed,
                      "finished_epoch": time.time(), "updated_epoch": time.time()})
        atomic_json(state_path, state)
        return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
