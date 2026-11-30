#!/usr/bin/env python3
"""Launch C7 after C6 reaches a recorded terminal decision; generic supervisor resumes it."""
from __future__ import annotations
import fcntl, hashlib, json, os, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
QUEUE = ROOT / "analysis/hierarchical_stability/experiment_queue.json"
LOCK = QUEUE.with_suffix(".lock")
EXP_ID = "C7_semantic_subspace_anchorw0p3_lr1e-6"
PREREQUISITE = "C6_B3_pe_sqrt_roi_lr1e-6"
SUPERVISOR = ROOT / "analysis/hierarchical_stability/auto_launch_C4_semantic_update_validation.py"
CACHE_SOURCE = "outputs/hierarchical_stability/C4_semantic_subspace_B2_anchor_w0p3_lr5e-6"
LOG = ROOT / "analysis/hierarchical_stability/auto_launch_C7_semantic_subspace.log"
TERMINAL = {"completed", "stopped_by_training_gate", "stopped_ineffective_gate", "stopped_collapse_gate"}

def update_entry(**fields):
    with LOCK.open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        q = json.loads(QUEUE.read_text())
        e = next(x for x in q["experiments"] if x["id"] == EXP_ID)
        e.update(fields)
        q["last_reviewed_local"] = time.strftime("%Y-%m-%d %H:%M CST")
        tmp = QUEUE.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(q, indent=2, ensure_ascii=False) + "\n")
        tmp.replace(QUEUE)
        fcntl.flock(lock, fcntl.LOCK_UN)

def note(message):
    with LOG.open("a", encoding="utf-8") as f:
        f.write(time.strftime("%Y-%m-%d %H:%M:%S %Z ") + message + "\n")
        f.flush()

def main():
    note("watcher started; waiting for C6 terminal decision")
    while True:
        q = json.loads(QUEUE.read_text())
        prior = next(x for x in q["experiments"] if x["id"] == PREREQUISITE)
        if prior.get("status") in TERMINAL:
            env = os.environ.copy()
            env["CUE_EXP_ID"] = EXP_ID
            env["CUE_CACHE_SOURCE"] = CACHE_SOURCE
            with LOG.open("a", encoding="utf-8") as log:
                child = subprocess.Popen(
                    [sys.executable, "-u", str(SUPERVISOR)],
                    cwd=ROOT, env=env, stdin=subprocess.DEVNULL,
                    stdout=log, stderr=subprocess.STDOUT,
                    start_new_session=True, close_fds=True,
                )
            update_entry(status="supervisor_waiting_gpu", supervisor_pid=child.pid,
                         started_after=PREREQUISITE)
            note(f"{PREREQUISITE} terminal; launched C7 supervisor pid={child.pid}")
            return
        time.sleep(30)

if __name__ == "__main__":
    main()
