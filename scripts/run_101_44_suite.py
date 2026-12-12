#!/usr/bin/env python3
"""Detached, resumable runner for the 101/44 liver N1 comparison suite."""
from __future__ import annotations

import argparse
import csv
import json
import os
import signal
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SUITE = ROOT / "outputs/101_44_fair_rerun"
STATE = SUITE / "suite_state.json"
TRAIN = ROOT / "scripts/run_p3a_refreshed_supervision.py"
TASKS = {
    "C0": ("C0_N1_PE_REPRO", "C0_N1_PE_REPRO.yaml"),
    "C1": ("C1_NEW_PIXEL_N1", "C1_NEW_PIXEL_N1.yaml"),
    "C1a": ("C1a_NEW_PIXEL_HIGH_ONLY", "C1a_NEW_PIXEL_HIGH_ONLY.yaml"),
    "C2": ("C2_NEW_PIXEL_IMAGE_N1", "C2_NEW_PIXEL_IMAGE_N1.yaml"),
}
PIDS: dict[str, subprocess.Popen] = {}
EXTERNAL_PIDS: dict[str, int] = {}
STOP = False


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def load_state() -> dict:
    if STATE.is_file():
        state = json.loads(STATE.read_text())
        state.setdefault("experiments", {})
        return state
    return {"schema": "101-44-suite-state-v1", "created_at": now(), "experiments": {}}


def save_state(state: dict) -> None:
    state["updated_at"] = now()
    tmp = STATE.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(state, indent=2) + "\n")
    tmp.replace(STATE)


def log(message: str) -> None:
    print(f"[{now()}] {message}", flush=True)


def csv_rows(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def summarize(state: dict) -> None:
    """Publish a common fixed-450 comparison and separately disclose Test44 selection."""
    rows = []
    metrics_by_task = {}
    for key, (folder, _) in TASKS.items():
        exp = SUITE / folder
        status = state["experiments"].get(key, {})
        metrics = csv_rows(exp / "metrics_summary.csv")
        cases = csv_rows(exp / "metrics_per_case.csv")
        at450 = [r for r in metrics if r.get("model") == "student" and r.get("group") in {"train", "test", "all"} and int(float(r.get("iteration", -1))) == 450]
        max_test = [r for r in metrics if r.get("model") == "student" and r.get("group") == "test"]
        best_test = max(max_test, key=lambda r: float(r.get("mean_dice", "nan")), default={})
        fixed = {r.get("group"): r for r in at450}
        fixed_checkpoint = exp / "checkpoints/iteration_000450.pt"
        legacy_iteration = int(float(best_test["iteration"])) if best_test.get("iteration") not in (None, "") else ""
        if fixed and fixed_checkpoint.is_file():
            legacy_checkpoint = exp / "checkpoints" / f"iteration_{legacy_iteration:06d}.pt" if legacy_iteration != "" else ""
            (exp / "best_checkpoint.txt").write_text(
                f"fixed_global_iteration=450\nfixed_checkpoint={fixed_checkpoint}\n"
                f"legacy_test_selected=true\nlegacy_best_test_iteration={legacy_iteration}\n"
                f"legacy_best_test_checkpoint={legacy_checkpoint}\n",
                encoding="utf-8",
            )
        if "train" in fixed and "test" in fixed:
            metrics_by_task[key] = {"train": fixed["train"], "test": fixed["test"], "iteration": 450}
        rows.append({
            "experiment": key,
            "pixel_metric": "PE (0.5 image entropy + 0.5 prompt entropy)" if key == "C0" else "Class-aware Local Dice 1x5 (Image:Prompt 2:8)",
            "image_level": "off" if key != "C2" else "on; quality guided High75/Low25",
            "image_prompt_ratio": "8:2" if key == "C2" else "n/a",
            "high_branch": "N1 reliable-region self-training",
            "low_branch": "N1 directional FN/FP correction" if key != "C1a" else "disabled",
            "train_dice": fixed.get("train", {}).get("mean_dice", ""),
            "test_dice": fixed.get("test", {}).get("mean_dice", ""),
            "miou": fixed.get("test", {}).get("mean_iou", ""),
            "hd95": fixed.get("test", {}).get("mean_hd95", ""),
            "asd": fixed.get("test", {}).get("mean_asd", ""),
            "delta_vs_C0": "",
            "delta_vs_C1": "",
            "checkpoint": str(fixed_checkpoint) if fixed_checkpoint.is_file() else "",
            "iteration": 450 if fixed else "",
            "seed": 42,
            "selection_rule": "fixed global iteration 450; legacy Test44 maximum separately reported as test-selected",
            "legacy_best_test_iteration": best_test.get("iteration", ""),
            "legacy_best_test_dice": best_test.get("mean_dice", ""),
            "status": status.get("status", "not_started"),
            "case_rows": len(cases),
        })
    index = {r["experiment"]: r for r in rows}
    for r in rows:
        if r["test_dice"] != "" and index["C0"]["test_dice"] != "":
            r["delta_vs_C0"] = float(r["test_dice"]) - float(index["C0"]["test_dice"])
        if r["test_dice"] != "" and index["C1"]["test_dice"] != "":
            r["delta_vs_C1"] = float(r["test_dice"]) - float(index["C1"]["test_dice"])
    summary = SUITE / "summary"
    summary.mkdir(parents=True, exist_ok=True)
    target = summary / "all_results.csv"
    with target.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    # Paired Test44 differences are always computed at the common fixed node.
    per_case = {}
    for key, (folder, _) in TASKS.items():
        path = SUITE / folder / "metrics_per_case.csv"
        selected = {}
        for item in csv_rows(path):
            if item.get("model") != "student" or int(float(item.get("iteration", -1))) != 450:
                continue
            group = str(item.get("group", ""))
            if group == "test" or group.endswith(";test"):
                selected[item.get("case_id", "")] = item
        per_case[key] = selected
    comparisons = (("C1-C0", "C1", "C0"), ("C2-C1", "C2", "C1"), ("C2-C0", "C2", "C0"))
    paired_rows = []
    paired_stats = []
    for label, adapted, baseline in comparisons:
        left, right = per_case[adapted], per_case[baseline]
        shared = sorted(set(left) & set(right))
        deltas = [float(left[cid]["dice"]) - float(right[cid]["dice"]) for cid in shared]
        for cid, delta in zip(shared, deltas):
            paired_rows.append({"comparison": label, "case_id": cid,
                                "baseline_dice": float(right[cid]["dice"]),
                                "adapted_dice": float(left[cid]["dice"]), "delta_dice": delta})
        paired_stats.append({"comparison": label, "baseline": baseline, "adapted": adapted,
                             "case_count": len(shared),
                             "mean_delta": statistics.mean(deltas) if deltas else "",
                             "median_delta": statistics.median(deltas) if deltas else "",
                             "std_delta": statistics.stdev(deltas) if len(deltas) > 1 else (0.0 if deltas else ""),
                             "improved_case_count": sum(v > 1e-6 for v in deltas),
                             "degraded_case_count": sum(v < -1e-6 for v in deltas),
                             "unchanged_case_count": sum(abs(v) <= 1e-6 for v in deltas)})
    with (summary / "paired_test44_case_deltas.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["comparison", "case_id", "baseline_dice", "adapted_dice", "delta_dice"])
        writer.writeheader(); writer.writerows(paired_rows)
    with (summary / "paired_test44_statistics.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(paired_stats[0]))
        writer.writeheader(); writer.writerows(paired_stats)
    c0 = index["C0"]["test_dice"]
    c1 = index["C1"]["test_dice"]
    c1a = index["C1a"]["test_dice"]
    c2 = index["C2"]["test_dice"]
    report = ["# 101/44 fair rerun report", "", "Fixed comparison uses global iteration 450 for every run. Test44 metrics are test-selected only when reporting each run's legacy maximum; those maxima are not held-out estimates.", "",
              "## Core questions", "",
              f"1. C0 reproduces historical N1 within ±0.01 at fixed iteration 450: {('pending' if c0 == '' else 'yes' if abs(float(c0)-0.377420) <= 0.01 else 'no')} (C0 Test44 Dice={c0 or 'pending'}; historical=0.377420).",
              f"2. C1 > C0: {('pending' if c1 == '' or c0 == '' else str(float(c1)>float(c0)))}.",
              f"3. C1 > C1a: {('pending' if c1 == '' or c1a == '' else str(float(c1)>float(c1a)))}.",
              f"4. C2 > C1: {('pending' if c2 == '' or c1 == '' else str(float(c2)>float(c1)))}.",
              f"5. C2 > C1 > C0: {('pending' if c2 == '' or c1 == '' or c0 == '' else str(float(c2)>float(c1)>float(c0)))}.", "", "## Runs", "",
              "See `all_results.csv` for fixed-step metrics, deltas, status, and separately labeled legacy Test44 maxima.", ""]
    report.extend(["## Paired Test44 changes at fixed iteration 450", "",
                   "See `paired_test44_statistics.csv` for mean/median/sample-standard-deviation deltas and improved/degraded counts; `paired_test44_case_deltas.csv` contains each case's baseline, adapted Dice, and delta.", ""])
    (summary / "REPORT.md").write_text("\n".join(report), encoding="utf-8")


def complete(state: dict, key: str) -> bool:
    out = SUITE / TASKS[key][0]
    s = state["experiments"].get(key, {})
    return s.get("status") == "success" and (out / "training_summary.json").is_file()


def active_child(pid: int, key: str) -> bool:
    """Recognize a still-running child after the controller itself was restarted."""
    try:
        command = Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace")
    except (FileNotFoundError, PermissionError, ProcessLookupError):
        return False
    return str(TRAIN) in command and str(ROOT / "configs/101_44_fair_rerun" / TASKS[key][1]) in command


def spawn(state: dict, key: str, gpu: int) -> None:
    folder, config_name = TASKS[key]
    exp = SUITE / folder
    exp.mkdir(parents=True, exist_ok=True)
    stdout_path = exp / "stdout.log"
    cmd = [sys.executable, str(TRAIN), "--config", str(ROOT / "configs/101_44_fair_rerun" / config_name), "--method", "N1", "--gpu-id", str(gpu), "--output-dir", str(exp)]
    (exp / "command.txt").write_text(" ".join(cmd) + "\n", encoding="utf-8")
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    (exp / "git_commit.txt").write_text(commit + "\n", encoding="utf-8")
    log_file = stdout_path.open("a", buffering=1, encoding="utf-8")
    proc = subprocess.Popen(cmd, cwd=ROOT, stdout=log_file, stderr=subprocess.STDOUT, start_new_session=True, env={**os.environ, "PYTHONUNBUFFERED": "1"})
    PIDS[key] = proc
    state["experiments"][key] = {"status": "running", "pid": proc.pid, "gpu_id": gpu, "log": str(stdout_path), "command": cmd, "started_at": now(), "return_code": None}
    (exp / "status.json").write_text(json.dumps(state["experiments"][key], indent=2) + "\n")
    save_state(state)
    log(f"started {key}: pid={proc.pid} gpu={gpu} log={stdout_path} command={' '.join(cmd)}")


def stop_handler(signum, frame):
    global STOP
    STOP = True
    log(f"received signal {signum}; stopping child processes for clean resume")
    for proc in PIDS.values():
        if proc.poll() is None:
            proc.send_signal(signal.SIGINT)
    for pid in EXTERNAL_PIDS.values():
        try:
            os.kill(pid, signal.SIGINT)
        except ProcessLookupError:
            pass


def run_pair(state: dict, keys: list[str], gpus: list[int]) -> None:
    for key in keys:
        if complete(state, key):
            log(f"skip completed {key}")
    for key, gpu in zip(keys, gpus):
        if complete(state, key):
            continue
        prior = state["experiments"].get(key, {})
        prior_pid = int(prior.get("pid", 0) or 0)
        if prior.get("status") == "running" and prior_pid and active_child(prior_pid, key):
            EXTERNAL_PIDS[key] = prior_pid
            log(f"reattached to active {key}: pid={prior_pid} gpu={prior.get('gpu_id')} log={prior.get('log')}")
            continue
        spawn(state, key, gpu)
    while PIDS or EXTERNAL_PIDS:
        for key, proc in list(PIDS.items()):
            rc = proc.poll()
            if rc is None:
                continue
            entry = state["experiments"][key]
            entry["return_code"] = rc
            entry["finished_at"] = now()
            out = SUITE / TASKS[key][0]
            entry["status"] = "success" if rc == 0 and (out / "training_summary.json").is_file() else "failed"
            if entry["status"] == "success":
                try:
                    entry["final_checkpoint"] = json.loads((out / "training_summary.json").read_text()).get("final_checkpoint", "")
                except Exception:
                    pass
            (out / "status.json").write_text(json.dumps(entry, indent=2) + "\n")
            log(f"finished {key}: status={entry['status']} rc={rc}")
            del PIDS[key]
            save_state(state)
            summarize(state)
        for key, pid in list(EXTERNAL_PIDS.items()):
            if active_child(pid, key):
                continue
            entry = state["experiments"][key]
            out = SUITE / TASKS[key][0]
            entry["finished_at"] = now()
            entry["status"] = "success" if (out / "training_summary.json").is_file() else "failed"
            entry["return_code"] = 0 if entry["status"] == "success" else None
            if entry["status"] == "success":
                entry["final_checkpoint"] = json.loads((out / "training_summary.json").read_text()).get("final_checkpoint", "")
            (out / "status.json").write_text(json.dumps(entry, indent=2) + "\n")
            log(f"reattached {key} exited; inferred status={entry['status']} from persisted outputs")
            del EXTERNAL_PIDS[key]
            save_state(state); summarize(state)
        if STOP and not PIDS and not EXTERNAL_PIDS:
            break
        time.sleep(10)
    # Waited children must be reaped and statuses updated even after completion.
    for key, proc in list(PIDS.items()):
        rc = proc.wait()
        entry = state["experiments"][key]
        entry.update({"return_code": rc, "finished_at": now(), "status": "success" if rc == 0 and (SUITE / TASKS[key][0] / "training_summary.json").is_file() else "failed"})
        (SUITE / TASKS[key][0] / "status.json").write_text(json.dumps(entry, indent=2) + "\n")
        del PIDS[key]
    save_state(state); summarize(state)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpus", nargs=2, type=int, default=[0, 1])
    ap.add_argument("--c0-reproduction-tolerance", type=float, default=0.01)
    ap.add_argument("--first-stage-only", action="store_true")
    args = ap.parse_args()
    signal.signal(signal.SIGINT, stop_handler); signal.signal(signal.SIGTERM, stop_handler)
    manifest = json.loads((SUITE / "preparation_manifest.json").read_text())
    if manifest.get("status") != "ready" or manifest.get("train_cases") != 101 or manifest.get("test_cases") != 44:
        raise RuntimeError("Preparation manifest is not ready for Train101/Test44")
    state = load_state(); state["runner_pid"] = os.getpid(); state["runner_command"] = " ".join(sys.argv); state["gpu_ids"] = args.gpus
    save_state(state)
    run_pair(state, ["C0", "C1"], args.gpus)
    if STOP:
        log("stopped after clean child shutdown; rerun this command to resume")
        return
    if not complete(state, "C0"):
        state["formal_conclusions_blocked"] = True
        state["blocked_reason"] = "C0 did not complete successfully; C1a/C2 were not launched. C1 metrics remain exploratory."
        save_state(state); summarize(state); log("C0 failed; blocking C1a/C2 conclusions")
        return
    c0row = next((r for r in csv_rows(SUITE / "C0_N1_PE_REPRO/metrics_summary.csv") if r.get("model") == "student" and r.get("group") == "test" and int(float(r.get("iteration", -1))) == 450), None)
    if c0row is None or abs(float(c0row["mean_dice"]) - 0.377420) > args.c0_reproduction_tolerance:
        state["formal_conclusions_blocked"] = True
        state["blocked_reason"] = f"C0 fixed-450 Test44 Dice does not reproduce historical 0.377420 within {args.c0_reproduction_tolerance}; C1a/C2 not launched."
        save_state(state); summarize(state); log(state["blocked_reason"])
        return
    if args.first_stage_only:
        log("first stage complete; second stage deferred by flag")
        return
    run_pair(state, ["C1a", "C2"], args.gpus)
    if not STOP:
        state["suite_status"] = "complete" if all(complete(state, key) for key in TASKS) else "partial"
        save_state(state); summarize(state)


if __name__ == "__main__":
    main()
