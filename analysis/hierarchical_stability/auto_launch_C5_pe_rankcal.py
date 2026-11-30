#!/usr/bin/env python3
"""Queue one PE rank-calibration experiment after the Student-refresh arm finishes."""
from __future__ import annotations

import fcntl
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
QUEUE = ROOT / "analysis/hierarchical_stability/experiment_queue.json"
LOCK = QUEUE.with_suffix(".lock")
EXP_ID = "C5_B3_pe_rankcal_top10_lr1e-6"
PREREQUISITE = "C4_B3_student_snapshot_refresh_once_anchorw0p5_lr1e-6"
SUPERVISOR = ROOT / "analysis/hierarchical_stability/auto_launch_C4_semantic_update_validation.py"
OUTPUT = ROOT / "outputs/hierarchical_stability" / EXP_ID
CONTROL_CACHE = ROOT / "outputs/hierarchical_stability/C4_B3_anchor_w0p5_target_fusion_sourceweight1_lr1e-6"
LOG = ROOT / "analysis/hierarchical_stability/auto_launch_C5_pe_rankcal.log"


def note(message: str) -> None:
    with LOG.open("a", encoding="utf-8") as handle:
        handle.write(time.strftime("%Y-%m-%d %H:%M:%S %Z ") + message + "\n")
        handle.flush()


def ensure_queue_entry() -> dict:
    with LOCK.open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        queue = json.loads(QUEUE.read_text(encoding="utf-8"))
        entry = next((item for item in queue["experiments"] if item.get("id") == EXP_ID), None)
        if entry is None:
            config = ROOT / "configs" / f"{EXP_ID}.yaml"
            entry = {
                "id": EXP_ID,
                "status": "queued_wait_dependency",
                "config": "configs/" + config.name,
                "config_sha256": __import__("hashlib").sha256(config.read_bytes()).hexdigest(),
                "output_dir": f"outputs/hierarchical_stability/{EXP_ID}",
                "learning_rate": 1e-6,
                "source_initialization": "independent frozen VoxTell source checkpoint",
                "cache_protocol": "independent metadata clone of C4/B3 fixed-source version0 cache; no GT; no refresh",
                "strategy": "C4/B3 source-anchor and fused-target fixed-cache baseline with ROI upper-tail PE-uncertainty calibration for local Low strategy",
                "mechanism": "Fixed PE reliability is near saturation inside ROI and prior B3 runs support local Low strategy on only about 0.05% of voxels. Calibrate the upper 10% of within-ROI PE uncertainty continuously to [0,1], holding other protocol and losses fixed.",
                "paired_control": "C4_B3_anchor_w0p5_target_fusion_sourceweight1_lr1e-6",
                "iterations": 2000,
                "phase": "C5 ROI PE upper-quantile calibration",
                "supervisor_script": "analysis/hierarchical_stability/auto_launch_C4_semantic_update_validation.py",
                "supervisor_env": {
                    "CUE_EXP_ID": EXP_ID,
                    "CUE_CACHE_SOURCE": "outputs/hierarchical_stability/C4_B3_anchor_w0p5_target_fusion_sourceweight1_lr1e-6",
                },
                "collapse_monitor": "Validation every50; monitor Dice, Precision/Recall, volume, empty predictions, Low support, optimizer steps and drift; complete2,000 visits unless sustained collapse.",
            }
            queue["experiments"].append(entry)
        prerequisite = next(item for item in queue["experiments"] if item.get("id") == PREREQUISITE)
        temp = QUEUE.with_suffix(".json.tmp")
        temp.write_text(json.dumps(queue, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        temp.replace(QUEUE)
        fcntl.flock(lock, fcntl.LOCK_UN)
        return prerequisite


def worker_alive(pid: int | None) -> bool:
    if not pid:
        return False
    try:
        cmd = Path(f"/proc/{int(pid)}/cmdline").read_bytes().replace(b"\0", b" ")
        return b"cue_sfda.cli train" in cmd
    except (FileNotFoundError, ProcessLookupError, ValueError):
        return False


def main() -> None:
    note("watcher started; waiting for C4 Student-snapshot refresh @2,000")
    while True:
        prerequisite = ensure_queue_entry()
        summary_path = ROOT / prerequisite["output_dir"] / "training_summary.json"
        completed_budget = False
        if summary_path.is_file():
            try:
                completed_budget = int(json.loads(summary_path.read_text()).get("iterations_completed", 0)) >= 2000
            except (OSError, ValueError, json.JSONDecodeError):
                pass
        worker_done = not worker_alive(prerequisite.get("worker_pid"))
        terminal = prerequisite.get("status") == "completed" or (completed_budget and worker_done)
        if terminal:
            environment = os.environ.copy()
            environment["CUE_EXP_ID"] = EXP_ID
            environment["CUE_CACHE_SOURCE"] = "outputs/hierarchical_stability/C4_B3_anchor_w0p5_target_fusion_sourceweight1_lr1e-6"
            with LOG.open("a", encoding="utf-8") as log:
                child = subprocess.Popen(
                    [sys.executable, "-u", str(SUPERVISOR)],
                    cwd=ROOT,
                    env=environment,
                    stdin=subprocess.DEVNULL,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                    close_fds=True,
                )
            note(f"launched C5 supervisor pid={child.pid}; it will wait for a free GPU and auto-resume")
            with LOCK.open("a+") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                queue = json.loads(QUEUE.read_text(encoding="utf-8"))
                item = next(x for x in queue["experiments"] if x["id"] == EXP_ID)
                item.update(status="supervisor_waiting_gpu", supervisor_pid=child.pid, started_after=PREREQUISITE)
                temp = QUEUE.with_suffix(".json.tmp")
                temp.write_text(json.dumps(queue, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
                temp.replace(QUEUE)
                fcntl.flock(lock, fcntl.LOCK_UN)
            return
        time.sleep(30)


if __name__ == "__main__":
    main()
