#!/usr/bin/env python3
"""Persistent two-GPU scheduler for same-window crossover/D1--D6 jobs."""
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


def self_assets(group: str, seed: int) -> Path:
    if group != "C0":
        raise ValueError("E-self partition is registered only for C0")
    done_path = LAB / "self_route" / f"C0_seed{seed:02d}_i420" / "done.json"
    if not done_path.is_file():
        raise FileNotFoundError(f"E-self route assets must be complete first: {done_path}")
    done = json.loads(done_path.read_text())
    assets = Path(done["assets_dir"])
    if done.get("status") != "complete" or not (assets / "manifest.json").is_file():
        raise ValueError(f"E-self assets are not sealed: {assets}")
    return assets


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--job", action="append", required=True, help="GROUP:SEED:GPU")
    parser.add_argument("--attempt", type=int, default=1,
                        help="Persistent attempt number; use a new number after a failed, code-fixed queue")
    args = parser.parse_args()
    if args.attempt < 1:
        raise ValueError("Attempt number must be positive")
    jobs = {}
    for item in args.job:
        group, seed_text, gpu_text = item.split(":")
        seed, gpu = int(seed_text), int(gpu_text)
        if group not in {"C0", "C1"} or (seed == 43 and group != "C0") or seed not in {42, 43}:
            raise ValueError(f"Unsupported crossover job: {item}")
        if group == "C0":
            assets = self_assets(group, seed)
        else:
            assets = None
        key = f"{group}_seed{seed}"
        jobs[key] = {"group": group, "seed": seed, "gpu": gpu,
                     "self_assets": str(assets.resolve()) if assets else None}
    if len({j["gpu"] for j in jobs.values()}) != len(jobs):
        raise ValueError("At most one pair job may run on each physical GPU")
    scheduler = LAB / "scheduler"
    logs = scheduler / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    tag = "_".join(sorted(jobs))
    queue_path = scheduler / f"pair_{tag}_attempt{args.attempt}.json"
    lock_path = scheduler / f"pair_{tag}_attempt{args.attempt}.lock"
    with lock_path.open("a+") as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("Pair scheduler with this job set is already active") from exc
        identity = {"schema": "voxtell-peak-pair-queue-v1", "jobs": jobs,
                    "attempt": args.attempt,
                    "runner_sha256": sha256_file(ROOT / "scripts/voxtell_peak/pair_ablation.py"),
                    "source_sha256": {name: sha256_file(ROOT / name) for name in (
                        "src/cue_sfda/modeling/voxtell.py", "src/cue_sfda/data/volumes.py")}}
        old = json.loads(queue_path.read_text()) if queue_path.is_file() else {}
        if old and any(old.get(key) != value for key, value in identity.items()):
            raise ValueError("Persisted pair queue identity differs")
        state = {**identity, "status": "running", "started_epoch": old.get("started_epoch", time.time()),
                 "updated_epoch": time.time(), "job_state": old.get("job_state", {})}
        children = {}; handles = {}
        for key, job in jobs.items():
            out = LAB / job["group"] / f"seed{job['seed']:02d}/pair_420_480/sealed_predictions.json"
            if state["job_state"].get(key, {}).get("status") == "completed" and out.is_file():
                if json.loads(out.read_text()).get("status") == "complete":
                    continue
            command = [sys.executable, str(ROOT / "scripts/voxtell_peak/pair_ablation.py"),
                       "--group", job["group"], "--seed", str(job["seed"]), "--gpu", str(job["gpu"])]
            if job["self_assets"]:
                command += ["--self-assets", job["self_assets"]]
            log = logs / f"{key}_pair_attempt{args.attempt}.log"
            handles[key] = log.open("a", encoding="utf-8", buffering=1)
            env = dict(os.environ)
            env["CUDA_VISIBLE_DEVICES"] = str(job["gpu"])
            env["PYTHONUNBUFFERED"] = "1"
            env["PYTHONPATH"] = str(ROOT / "src") + os.pathsep + str(ROOT / "scripts/voxtell_peak") + os.pathsep + env.get("PYTHONPATH", "")
            child = subprocess.Popen(command, cwd=ROOT, env=env, stdout=handles[key], stderr=subprocess.STDOUT)
            children[key] = child
            state["job_state"][key] = {**job, "status": "running", "pid": child.pid,
                                       "command": command, "log": str(log), "started_epoch": time.time()}
            atomic_json(queue_path, state)
        while children:
            for key, child in list(children.items()):
                code = child.poll()
                if code is None:
                    continue
                job = jobs[key]
                seal_path = LAB / job["group"] / f"seed{job['seed']:02d}/pair_420_480/sealed_predictions.json"
                complete = code == 0 and seal_path.is_file() and json.loads(seal_path.read_text()).get("status") == "complete"
                state["job_state"][key].update({"status": "completed" if complete else "failed",
                                                "exit_code": int(code), "finished_epoch": time.time()})
                del children[key]
                atomic_json(queue_path, state)
            state["updated_epoch"] = time.time()
            atomic_json(queue_path, state)
            time.sleep(10)
        for handle in handles.values():
            handle.close()
        failed = [key for key in jobs if state["job_state"].get(key, {}).get("status") != "completed"]
        state.update({"status": "failed" if failed else "completed", "failed_jobs": failed,
                      "finished_epoch": time.time(), "updated_epoch": time.time()})
        atomic_json(queue_path, state)
        print(json.dumps({"status": state["status"], "failed_jobs": failed}, sort_keys=True))
        return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
