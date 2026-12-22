#!/usr/bin/env python3
"""Resume the MLMP scheduler while deferring organ transfer training.

The frozen raw-organ views remain enabled because HCC E1 needs them. Liver_J
and Liver_GQ adapter runs are held until the HCC method is selected.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts/voxtell_dual"))
import run_suite

_launch = run_suite.Suite.launch


def launch_with_liver_deferred(self, job):
    if job.group in {"Liver_J", "Liver_GQ"}:
        job.status = "deferred"
        job.reason = "held until HCC method selection per latest user instruction"
        job.started = job.finished = time.time()
        print(f"[{job.name}] deferred: HCC method selection comes first", flush=True)
        self.save_state()
        return True
    return _launch(self, job)


_run = run_suite.Suite.run


def run_with_deferred_notice(self):
    code = _run(self)
    if any(job.status == "deferred" for job in self.jobs.values()):
        print("HCC suite finished; Liver_J/Liver_GQ remain deferred by user plan.", flush=True)
    return code


run_suite.Suite.launch = launch_with_liver_deferred
run_suite.Suite.run = run_with_deferred_notice

if __name__ == "__main__":
    raise SystemExit(run_suite.main())
