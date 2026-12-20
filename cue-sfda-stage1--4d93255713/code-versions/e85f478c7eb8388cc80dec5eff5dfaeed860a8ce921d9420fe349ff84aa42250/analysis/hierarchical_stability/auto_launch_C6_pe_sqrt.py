#!/usr/bin/env python3
"""Queue the PE square-root calibration after the A2 batch-4 arm finishes."""
from __future__ import annotations

import fcntl
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
QUEUE = ROOT / "analysis/hierarchical_stability/experiment_queue.json"
LOCK = QUEUE.with_suffix(".lock")
EXP_ID = "C6_B3_pe_sqrt_roi_lr1e-6"
PREREQUISITES = ("A2_cases4_lr1e-6", "C5_B3_pe_rankcal_top10_lr1e-6")
SUPERVISOR = ROOT / "analysis/hierarchical_stability/auto_launch_C4_semantic_update_validation.py"
OUTPUT = ROOT / "outputs/hierarchical_stability" / EXP_ID
LOG = ROOT / "analysis/hierarchical_stability/auto_launch_C6_pe_sqrt.log"
CACHE_SOURCE = "outputs/hierarchical_stability/C4_B3_anchor_w0p5_target_fusion_sourceweight1_lr1e-6"


def note(message: str) -> None:
    with LOG.open("a", encoding="utf-8") as handle:
        handle.write(time.strftime("%Y-%m-%d %H:%M:%S %Z ") + message + "\n")
        handle.flush()


def ensure_queue_entry() -> list[dict]:
    with LOCK.open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        queue = json.loads(QUEUE.read_text(encoding="utf-8"))
        entry = next((item for item in queue["experiments"] if item.get("id") == EXP_ID), None)
        if entry is None:
            config = ROOT / "configs" / f"{EXP_ID}.yaml"
            entry = {
                "id": EXP_ID,
                "status": "queued_wait_A2",
                "config": f"configs/{config.name}",
                "config_sha256": hashlib.sha256(config.read_bytes()).hexdigest(),
                "output_dir": f"outputs/hierarchical_stability/{EXP_ID}",
                "learning_rate": 1e-6,
                "source_initialization": "independent frozen VoxTell source checkpoint",
                "cache_protocol": "independent metadata clone of C4/B3 fixed-source version0 cache; no GT; no refresh",
                "strategy": "C4/B3 source-anchor and fused-target fixed-cache baseline with ROI square-root PE-uncertainty calibration for local Low strategy",
                "mechanism": "The fixed PE cache has ROI mean uncertainty0.001783; q90 upper-tail mapping altered its mean only6.6% and barely changed >0.05 support. Apply sqrt(U_PE) within ROI, keeping all other protocol and losses fixed, to amplify small nonzero uncertainty continuously.",
                "paired_control": "C4_B3_anchor_w0p5_target_fusion_sourceweight1_lr1e-6",
                "iterations": 2000,
                "phase": "C6 ROI square-root PE calibration",
                "supervisor_script": "analysis/hierarchical_stability/auto_launch_C4_semantic_update_validation.py",
                "supervisor_env": {
                    "CUE_EXP_ID": EXP_ID,
                    "CUE_CACHE_SOURCE": CACHE_SOURCE,
                },
                "collapse_monitor": "Validation every50; monitor Dice, Precision/Recall, volume, empty predictions, local Low support, optimizer steps and parameter drift; complete2,000 visits unless sustained collapse.",
            }
            queue["experiments"].append(entry)
        prerequisites = [
            next(item for item in queue["experiments"] if item.get("id") == exp_id)
            for exp_id in PREREQUISITES
        ]
        temp = QUEUE.with_suffix(".json.tmp")
        temp.write_text(json.dumps(queue, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        temp.replace(QUEUE)
        fcntl.flock(lock, fcntl.LOCK_UN)
        return prerequisites


def worker_alive(pid: int | None) -> bool:
    if not pid:
        return False
    try:
        cmd = Path(f"/proc/{int(pid)}/cmdline").read_bytes().replace(b"\0", b" ")
        return b"cue_sfda.cli train" in cmd
    except (FileNotFoundError, ProcessLookupError, ValueError):
        return False


def main() -> None:
    note("watcher started; waiting for A2 or C5 to release a GPU")
    while True:
        prerequisites = ensure_queue_entry()
        terminal_prerequisite = None
        for prerequisite in prerequisites:
            summary = ROOT / prerequisite["output_dir"] / "training_summary.json"
            at_budget = False
            if summary.is_file():
                try:
                    at_budget = int(json.loads(summary.read_text()).get("iterations_completed", 0)) >= 2000
                except (OSError, ValueError, json.JSONDecodeError):
                    pass
            completed = prerequisite.get("status") in {
                "completed", "stopped_by_training_gate", "stopped_ineffective_gate"
            }
            if completed or (at_budget and not worker_alive(prerequisite.get("worker_pid"))):
                terminal_prerequisite = prerequisite
                break
        if terminal_prerequisite is not None:
            env = os.environ.copy()
            env["CUE_EXP_ID"] = EXP_ID
            env["CUE_CACHE_SOURCE"] = CACHE_SOURCE
            with LOG.open("a", encoding="utf-8") as log:
                child = subprocess.Popen(
                    [sys.executable, "-u", str(SUPERVISOR)],
                    cwd=ROOT,
                    env=env,
                    stdin=subprocess.DEVNULL,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                    close_fds=True,
                )
            note(
                f"{terminal_prerequisite['id']} terminal; launched C6 supervisor pid={child.pid}"
            )
            with LOCK.open("a+") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                queue = json.loads(QUEUE.read_text(encoding="utf-8"))
                item = next(x for x in queue["experiments"] if x["id"] == EXP_ID)
                item.update(
                    status="supervisor_waiting_gpu",
                    supervisor_pid=child.pid,
                    started_after=terminal_prerequisite["id"],
                )
                temp = QUEUE.with_suffix(".json.tmp")
                temp.write_text(json.dumps(queue, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
                temp.replace(QUEUE)
                fcntl.flock(lock, fcntl.LOCK_UN)
            return
        time.sleep(30)


if __name__ == "__main__":
    main()
