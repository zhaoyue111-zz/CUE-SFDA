#!/usr/bin/env python3
"""Persistent resumable scheduler for a model's own quality/voxel route assets."""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from common import LAB, ROOT, atomic_json, checkpoint_path, sha256_file


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--group", choices=("C0",), required=True)
    parser.add_argument("--seed", type=int, choices=(42, 43), required=True)
    parser.add_argument("--step", type=int, choices=(420,), default=420)
    parser.add_argument("--gpu", type=int, required=True, help="physical GPU id")
    args = parser.parse_args()
    job = f"{args.group}_seed{args.seed:02d}_i{args.step:03d}"
    scheduler = LAB / "scheduler"
    logs = scheduler / "logs"
    scheduler.mkdir(parents=True, exist_ok=True)
    logs.mkdir(parents=True, exist_ok=True)
    state_path = scheduler / f"{job}_own_route.json"
    lock_path = scheduler / f"{job}_own_route.lock"
    command = [sys.executable, str(ROOT / "scripts/voxtell_peak/own_route_views.py"),
               "--group", args.group, "--seed", str(args.seed), "--step", str(args.step),
               "--gpu", str(args.gpu)]
    with lock_path.open("a+") as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"Own-route job already scheduled: {job}") from exc
        identity = {"schema": "voxtell-peak-own-route-queue-v1", "job": job,
                    "group": args.group, "seed": args.seed, "step": args.step, "gpu": args.gpu,
                    "checkpoint_sha256": sha256_file(checkpoint_path(args.group, args.seed, args.step)),
                    "runner_sha256": sha256_file(ROOT / "scripts/voxtell_peak/own_route_views.py"),
                    "scheduler_sha256": sha256_file(Path(__file__).resolve()),
                    "split_sha256": sha256_file(Path("/data/hilab/datasets/WCH_MRI145/DWI/split.json"))}
        old = json.loads(state_path.read_text()) if state_path.is_file() else {}
        if old and any(old.get(key) != value for key, value in identity.items()):
            raise ValueError("Persisted own-route queue identity differs; use an explicit new LAB directory")
        done = LAB / "self_route" / job / "done.json"
        if done.is_file():
            manifest = json.loads(done.read_text())
            if (manifest.get("status") == "complete" and manifest.get("group") == args.group
                    and int(manifest.get("seed", -1)) == args.seed
                    and int(manifest.get("step", -1)) == args.step
                    and manifest.get("checkpoint_sha256") == identity["checkpoint_sha256"]):
                atomic_json(state_path, {**identity, "status": "completed", "reused_sealed": True,
                                         "finished_epoch": time.time()})
                print(json.dumps({"status": "completed", "reused_sealed": True, "job": job}))
                return 0
        log_path = logs / f"{job}_own_route.log"
        state = {**identity, "status": "running", "command": command,
                 "log": str(log_path), "started_epoch": old.get("started_epoch", time.time()),
                 "updated_epoch": time.time()}
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
        env["PYTHONUNBUFFERED"] = "1"
        env["PYTHONPATH"] = str(ROOT / "src") + os.pathsep + str(ROOT / "scripts/voxtell_peak") + os.pathsep + env.get("PYTHONPATH", "")
        with log_path.open("a", encoding="utf-8", buffering=1) as handle:
            process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=handle, stderr=subprocess.STDOUT)
            state["pid"] = process.pid
            atomic_json(state_path, state)
            while process.poll() is None:
                state["updated_epoch"] = time.time()
                atomic_json(state_path, state)
                time.sleep(10)
        code = int(process.returncode)
        complete = False
        if done.is_file():
            manifest = json.loads(done.read_text())
            complete = (manifest.get("status") == "complete" and manifest.get("group") == args.group
                        and int(manifest.get("seed", -1)) == args.seed
                        and int(manifest.get("step", -1)) == args.step
                        and manifest.get("checkpoint_sha256") == identity["checkpoint_sha256"])
        state.update({"status": "completed" if code == 0 and complete else "failed",
                      "exit_code": code, "sealed_complete": complete,
                      "finished_epoch": time.time(), "updated_epoch": time.time()})
        atomic_json(state_path, state)
        print(json.dumps({"status": state["status"], "exit_code": code,
                          "sealed_complete": complete, "job": job}, sort_keys=True))
        return 0 if code == 0 and complete else 1


if __name__ == "__main__":
    raise SystemExit(main())
