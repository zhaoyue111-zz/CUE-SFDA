#!/usr/bin/env python3
"""Durable second-phase queue for legacy positive candidates migrated to 101/44."""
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
MIGRATED = SUITE / "migrated_positive"
STATE_PATH = MIGRATED / "runner_state.json"
LOG_DIR = MIGRATED / "logs"
STOP = False
CHILDREN: dict[str, subprocess.Popen] = {}
EXTERNAL: dict[str, int] = {}


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def read_json(path: Path, default=None):
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else default


def save_state(state: dict) -> None:
    state["updated_at"] = now()
    STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = STATE_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
    tmp.replace(STATE_PATH)


def log(message: str) -> None:
    print(f"[{now()}] {message}", flush=True)


def task_specs(gpus: list[int]) -> dict[str, dict]:
    specs = {}
    for name in ("E0", "E1", "E2", "E3"):
        out = MIGRATED / f"{name}_101_44"
        cfg = ROOT / "configs/101_44_fair_rerun/migrated" / f"{name}_101_44.yaml"
        specs[f"{name}_101_44"] = {"phase": "stage1", "out": out,
            "success_file": out / "training_summary.json",
            "command": [sys.executable, str(ROOT / "scripts/run_otsu_ema_self_training.py"),
                        "--config", str(cfg), "--gt-path", "/data/hilab/datasets/WCH_MRI145/DWI/labels",
                        "--gpu-id", "{gpu}", "--output-dir", str(out)]}
        specs[f"{name}_LOCKED_EVAL"] = {"phase": "locked_eval", "out": out / "locked_evaluation",
            "success_file": out / "locked_evaluation/evaluation_manifest.json",
            "command": [sys.executable, str(ROOT / "scripts/eval_101_44_checkpoint.py"),
                        "--config", str(cfg), "--checkpoint", str(out / "checkpoints/iteration_000180.pt"),
                        "--iteration", "180", "--output-dir", str(out / "locked_evaluation"), "--gpu-id", "{gpu}"]}
    prep_specs = {
        "PREP_E1_N1": ("prepare-e1", "E1"),
        "PREP_E3_N1": ("prepare-e3", "E3"),
    }
    for name, (mode, parent) in prep_specs.items():
        out = MIGRATED / f"{parent}_101_44/stage2_shared"
        specs[name] = {"phase": "cache_prep", "out": out,
            "success_file": out / "cache_contract.json",
            "command": [sys.executable, str(ROOT / "scripts/prepare_101_44_migrated.py"), mode,
                        "--gpu-id", "{gpu}"]}
    stage2 = {
        "S1_E3_N1_H75": "S1_E3_N1_H75.yaml",
        "S2_E3_N1_H50": "S2_E3_N1_H50.yaml",
        "S3_E1_N1_uniform": "S3_E1_N1_uniform.yaml",
    }
    for name, config in stage2.items():
        out = MIGRATED / name
        cfg = ROOT / "configs/101_44_fair_rerun/migrated" / config
        specs[name] = {"phase": "stage2", "out": out,
            "success_file": out / "training_summary.json",
            "command": [sys.executable, str(ROOT / "scripts/run_p3a_refreshed_supervision.py"),
                        "--config", str(cfg), "--method", "N1", "--gpu-id", "{gpu}",
                        "--output-dir", str(out)]}
    return specs


def proc_matches(pid: int, command: list[str]) -> bool:
    try:
        actual = Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace")
    except (FileNotFoundError, PermissionError, ProcessLookupError):
        return False
    required = [part for part in command if part and part != "{gpu}"]
    return all(part in actual for part in required)


def valid_done(spec: dict) -> bool:
    marker = spec["success_file"]
    return marker.is_file()


def run_pair(state: dict, specs: dict[str, dict], names: list[str], gpus: list[int]) -> None:
    global STOP
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    for name, gpu in zip(names, gpus):
        spec = specs[name]
        existing = state["tasks"].get(name, {})
        if existing.get("status") == "success" and valid_done(spec):
            log(f"skip completed {name}")
            continue
        pid = int(existing.get("pid", 0) or 0)
        if existing.get("status") == "running" and pid and proc_matches(pid, existing.get("command", [])):
            EXTERNAL[name] = pid
            log(f"reattached {name}: pid={pid}, gpu={existing.get('gpu_id')}, log={existing.get('log')}")
            continue
        command = [str(gpu) if part == "{gpu}" else part for part in spec["command"]]
        spec["out"].mkdir(parents=True, exist_ok=True)
        task_log = LOG_DIR / f"{name}.log"
        (spec["out"] / "command.txt").write_text(" ".join(command) + "\n", encoding="utf-8")
        (spec["out"] / "git_commit.txt").write_text(subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip() + "\n", encoding="utf-8")
        log_handle = task_log.open("a", buffering=1, encoding="utf-8")
        proc = subprocess.Popen(command, cwd=ROOT, stdout=log_handle, stderr=subprocess.STDOUT,
                                start_new_session=True, env={**os.environ, "PYTHONUNBUFFERED": "1"})
        CHILDREN[name] = proc
        state["tasks"][name] = {"status": "running", "pid": proc.pid, "gpu_id": gpu,
                                "command": command, "log": str(task_log), "started_at": now(),
                                "return_code": None, "success_file": str(spec["success_file"])}
        (spec["out"] / "status.json").write_text(json.dumps(state["tasks"][name], indent=2) + "\n")
        save_state(state)
        log(f"started {name}: pid={proc.pid}, gpu={gpu}, log={task_log}, command={' '.join(command)}")
    while CHILDREN or EXTERNAL:
        for name, proc in list(CHILDREN.items()):
            rc = proc.poll()
            if rc is None:
                continue
            spec = specs[name]
            entry = state["tasks"][name]
            entry.update({"return_code": rc, "finished_at": now(),
                          "status": "success" if rc == 0 and valid_done(spec) else "failed"})
            (spec["out"] / "status.json").write_text(json.dumps(entry, indent=2) + "\n")
            log(f"finished {name}: {entry['status']} rc={rc}")
            del CHILDREN[name]
            save_state(state)
        for name, pid in list(EXTERNAL.items()):
            if proc_matches(pid, state["tasks"][name].get("command", [])):
                continue
            spec = specs[name]
            entry = state["tasks"][name]
            entry.update({"finished_at": now(), "return_code": 0 if valid_done(spec) else None,
                          "status": "success" if valid_done(spec) else "failed"})
            (spec["out"] / "status.json").write_text(json.dumps(entry, indent=2) + "\n")
            log(f"reattached task {name} exited; inferred status={entry['status']} from artifact")
            del EXTERNAL[name]
            save_state(state)
        if STOP and not CHILDREN and not EXTERNAL:
            break
        time.sleep(10)


def mark_blocked(state: dict, name: str, reason: str) -> None:
    state["tasks"][name] = {"status": "blocked", "reason": reason, "updated_at": now()}
    save_state(state)
    log(f"blocked {name}: {reason}")


def read_csv(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def summarize_all(state: dict, specs: dict[str, dict]) -> None:
    core_path = SUITE / "summary/all_results.csv"
    core_rows = read_csv(core_path)
    migrated_rows = []
    base_fields = ["experiment", "pixel_metric", "image_level", "image_prompt_ratio", "high_branch", "low_branch",
                   "train_dice", "test_dice", "miou", "hd95", "asd", "delta_vs_C0", "delta_vs_C1",
                   "checkpoint", "iteration", "seed", "selection_rule", "legacy_test_selected",
                   "legacy_best_test_iteration", "legacy_best_test_dice", "legacy_best_test_checkpoint", "status"]
    e_meta = {
        "E0": ("PE, Image:Prompt=2:8", "off; uniform sampling", "n/a", "N1 P3a Otsu self-training", "N1 low branch"),
        "E1": ("Class-aware Local Dice 1x5, Image:Prompt=2:8", "off; uniform sampling", "n/a", "N1 P3a Otsu self-training", "N1 low branch"),
        "E2": ("PE, Image:Prompt=2:8", "on; High75/Low25", "2:8", "N1 P3a Otsu self-training", "N1 low branch"),
        "E3": ("Class-aware Local Dice 1x5, Image:Prompt=2:8", "on; High75/Low25", "2:8", "N1 P3a Otsu self-training", "N1 low branch"),
        "S1_E3_N1_H75": ("Inherited from migrated E3", "on; High75/Low25", "2:8", "N1 reliable-region self-training", "N1 directional FN/FP correction"),
        "S2_E3_N1_H50": ("Inherited from migrated E3", "on; High50/Low50", "2:8", "N1 reliable-region self-training", "N1 directional FN/FP correction"),
        "S3_E1_N1_uniform": ("Inherited from migrated E1", "off; uniform sampling", "n/a", "N1 reliable-region self-training", "N1 directional FN/FP correction"),
    }
    for name, spec in specs.items():
        if name not in e_meta:
            continue
        prefix = name.split("_101_44")[0] if name.endswith("_101_44") else name
        exp = spec["out"]
        if prefix.startswith("E"):
            rows = read_csv(exp / "locked_evaluation/metrics_summary.csv")
            step = 180
            checkpoint = exp / "checkpoints/iteration_000180.pt"
        else:
            rows = read_csv(exp / "metrics_summary.csv")
            step = 450
            checkpoint = exp / "checkpoints/iteration_000450.pt"
        fixed = {r.get("group"): r for r in rows if int(float(r.get("iteration", -1))) == step and r.get("model") == "student"}
        train_row, test_row = fixed.get("train", {}), fixed.get("test", {})
        if test_row and checkpoint.is_file():
            (exp / "best_checkpoint.txt").write_text(
                f"selection_rule=fixed global iteration {step}; Test44 evaluated after checkpoint lock\n"
                f"fixed_checkpoint={checkpoint}\nlegacy_test_selected=false\n",
                encoding="utf-8",
            )
        pixel, image, ratio, high, low = e_meta[prefix]
        status = state["tasks"].get(name, {}).get("status", "not_started")
        migrated_rows.append({
            "experiment": prefix, "pixel_metric": pixel, "image_level": image, "image_prompt_ratio": ratio,
            "high_branch": high, "low_branch": low, "train_dice": train_row.get("mean_dice", ""),
            "test_dice": test_row.get("mean_dice", ""), "miou": test_row.get("mean_miou_two_class", test_row.get("mean_iou", "")),
            "hd95": test_row.get("mean_hd95", ""), "asd": test_row.get("mean_asd", ""),
            "delta_vs_C0": "", "delta_vs_C1": "", "checkpoint": str(checkpoint) if checkpoint.is_file() else "",
            "iteration": step if test_row else "", "seed": 42,
            "selection_rule": f"fixed global iteration {step}; Test44 evaluated after checkpoint lock",
            # Migrated Stage2 logged periodic Test44 diagnostics but did not use
            # them for stopping or checkpoint selection.
            "legacy_test_selected": "false",
            "legacy_best_test_iteration": "",
            "legacy_best_test_dice": "",
            "legacy_best_test_checkpoint": "",
            "status": status,
        })
    idx = {row["experiment"]: row for row in [*core_rows, *migrated_rows]}
    core_dirs = {"C0": "C0_N1_PE_REPRO", "C1": "C1_NEW_PIXEL_N1",
                 "C1a": "C1a_NEW_PIXEL_HIGH_ONLY", "C2": "C2_NEW_PIXEL_IMAGE_N1"}
    for row in core_rows:
        exp_name = row.get("experiment")
        if exp_name in core_dirs:
            exp = SUITE / core_dirs[exp_name]
            fixed_checkpoint = exp / "checkpoints/iteration_000450.pt"
            metrics = read_csv(exp / "metrics_summary.csv")
            legacy_row = max((r for r in metrics if r.get("model") == "student" and r.get("group") == "test"),
                             key=lambda r: float(r.get("mean_dice", "nan")), default={})
            legacy = legacy_row.get("iteration", "")
            legacy_checkpoint = exp / "checkpoints" / f"iteration_{int(float(legacy)):06d}.pt" if legacy not in ("", None) else ""
            row["legacy_test_selected"] = "true"
            row["legacy_best_test_iteration"] = legacy
            row["legacy_best_test_dice"] = legacy_row.get("mean_dice", "")
            row["legacy_best_test_checkpoint"] = str(legacy_checkpoint) if legacy_checkpoint and legacy_checkpoint.is_file() else ""
            if fixed_checkpoint.is_file():
                row["checkpoint"] = str(fixed_checkpoint)
                (exp / "best_checkpoint.txt").write_text(
                    f"fixed_global_iteration=450\nfixed_checkpoint={fixed_checkpoint}\n"
                    f"legacy_test_selected=true\nlegacy_best_test_iteration={legacy}\n"
                    f"legacy_best_test_dice={legacy_row.get('mean_dice', '')}\n"
                    f"legacy_best_test_checkpoint={legacy_checkpoint}\n", encoding="utf-8")
    c0 = idx.get("C0", {}).get("test_dice", "")
    c1 = idx.get("C1", {}).get("test_dice", "")
    for row in migrated_rows:
        if row["test_dice"] not in ("", None) and c0 not in ("", None):
            row["delta_vs_C0"] = float(row["test_dice"]) - float(c0)
        if row["test_dice"] not in ("", None) and c1 not in ("", None):
            row["delta_vs_C1"] = float(row["test_dice"]) - float(c1)
    migrated_names = {row["experiment"] for row in migrated_rows}
    # A resumed queue can leave an earlier blocked row in all_results.csv.
    # Replace those rows with the current task state instead of appending a duplicate.
    all_rows = [row for row in core_rows if row.get("experiment") not in migrated_names]
    all_rows.extend(migrated_rows)
    legacy_core_rows = []
    for name, folder in core_dirs.items():
        exp = SUITE / folder
        metrics = read_csv(exp / "metrics_summary.csv")
        test_rows = [r for r in metrics if r.get("model") == "student" and r.get("group") == "test"]
        best = max(test_rows, key=lambda r: float(r.get("mean_dice", "nan")), default={})
        it = best.get("iteration", "")
        ckpt = exp / "checkpoints" / f"iteration_{int(float(it)):06d}.pt" if it not in ("", None) else ""
        legacy_core_rows.append({"experiment": name, "legacy_test_selected": "true", "iteration": it,
                                 "test_dice": best.get("mean_dice", ""), "mean_iou": best.get("mean_iou", ""),
                                 "mean_hd95": best.get("mean_hd95", ""), "mean_asd": best.get("mean_asd", ""),
                                 "checkpoint": str(ckpt) if ckpt and ckpt.is_file() else ""})
    legacy_fields = ["experiment", "legacy_test_selected", "iteration", "test_dice", "mean_iou", "mean_hd95", "mean_asd", "checkpoint"]
    with (SUITE / "summary/legacy_best_core.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=legacy_fields); writer.writeheader(); writer.writerows(legacy_core_rows)
    if all_rows:
        with core_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=base_fields, extrasaction="ignore")
            writer.writeheader()
            for row in all_rows:
                writer.writerow({key: row.get(key, "") for key in base_fields})
    migration_path = MIGRATED / "comparison_101_44.csv"
    if migrated_rows:
        with migration_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=base_fields, extrasaction="ignore")
            writer.writeheader(); writer.writerows(migrated_rows)

    # Required Train/Test44 paired casewise deltas for the core uncertainty chain.
    case_maps = {}
    for key in ("C0", "C1", "C2"):
        out = SUITE / {"C0": "C0_N1_PE_REPRO", "C1": "C1_NEW_PIXEL_N1", "C2": "C2_NEW_PIXEL_IMAGE_N1"}[key]
        case_maps[key] = {r.get("case_id"): r for r in read_csv(out / "metrics_per_case.csv")
                          if r.get("model") == "student" and int(float(r.get("iteration", -1))) == 450
                          and (r.get("group") == "test" or str(r.get("group", "")).endswith(";test"))}
    pair_stats = []
    pair_rows = []
    for label, adapted, baseline in (("C1-C0", "C1", "C0"), ("C2-C1", "C2", "C1"), ("C2-C0", "C2", "C0")):
        a, b = case_maps[adapted], case_maps[baseline]
        ids = sorted(set(a) & set(b))
        deltas = [float(a[c]["dice"]) - float(b[c]["dice"]) for c in ids]
        for case_id, delta in zip(ids, deltas):
            pair_rows.append({"comparison": label, "case_id": case_id, "baseline_dice": b[case_id]["dice"],
                              "adapted_dice": a[case_id]["dice"], "delta_dice": delta})
        pair_stats.append({"comparison": label, "case_count": len(ids),
                           "mean_delta": statistics.mean(deltas) if deltas else "",
                           "median_delta": statistics.median(deltas) if deltas else "",
                           "std_delta": statistics.stdev(deltas) if len(deltas) > 1 else "",
                           "improved_case_count": sum(d > 1e-6 for d in deltas),
                           "degraded_case_count": sum(d < -1e-6 for d in deltas),
                           "unchanged_case_count": sum(abs(d) <= 1e-6 for d in deltas)})
    summary_dir = SUITE / "summary"
    summary_dir.mkdir(parents=True, exist_ok=True)
    for name, rows, fields in (("paired_test44_case_deltas.csv", pair_rows,
                                ["comparison", "case_id", "baseline_dice", "adapted_dice", "delta_dice"]),
                               ("paired_test44_statistics.csv", pair_stats, list(pair_stats[0]) if pair_stats else ["comparison"])):
        with (summary_dir / name).open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fields); writer.writeheader(); writer.writerows(rows)

    c0dice, c1dice, c1adice, c2dice = [idx.get(k, {}).get("test_dice", "") for k in ("C0", "C1", "C1a", "C2")]
    questions = [
        "# 101/44 fair rerun report", "",
        "Fixed comparisons use global iteration 450 for C0/C1/C1a/C2 and migrated N1 Stage2; migrated Stage1 candidates use fixed global iteration 180. The legacy Test44 maximum is reported separately and is test-selected, never described as held-out performance. Migrated Stage2 used no early stopping or checkpoint selection; it logged periodic 145-case diagnostics during training and reports the fixed iteration-450 result.", "",
        "## Core questions", "",
        f"1. C0 reproduces historical N1 within ±0.01 at fixed iteration 450: {('pending' if c0dice == '' else 'yes' if abs(float(c0dice)-0.377420) <= 0.01 else 'no')} (C0 Test44 Dice={c0dice or 'pending'}; historical=0.377420).",
        f"2. C1 > C0: {('pending' if c1dice == '' or c0dice == '' else str(float(c1dice)>float(c0dice)))}.",
        f"3. C1 > C1a: {('pending' if c1dice == '' or c1adice == '' else str(float(c1dice)>float(c1adice)))}.",
        f"4. C2 > C1: {('pending' if c2dice == '' or c1dice == '' else str(float(c2dice)>float(c1dice)))}.",
        f"5. C2 > C1 > C0: {('pending' if c2dice == '' or c1dice == '' or c0dice == '' else str(float(c2dice)>float(c1dice)>float(c0dice)))}.", "",
        "## Core legacy Test44 maxima", "", "These maxima search the saved student Test44 evaluations at iterations 300–600 in 30-iteration steps. Selection uses Test44, so these are test-selected exploratory metrics, not held-out performance. Iteration 300 is the shared initialization checkpoint.", "",
        "| Experiment | Best Test44 Dice | Iteration | Checkpoint |", "|---|---:|---:|---|",
        *[f"| {r['experiment']} | {float(r['test_dice']):.6f} | {r['iteration']} | `{r['checkpoint']}` |" for r in legacy_core_rows],
        "", "Full legacy metrics are in `summary/legacy_best_core.csv`; `summary/all_results.csv` includes both fixed-step and legacy-selection fields.", "",
        "## Migrated positive candidates", "", "See `migrated_positive/comparison_101_44.csv` and `summary/legacy_candidate_screening.csv` for fixed-step metrics and the legacy screening basis.", "",
        "## Paired core case analysis", "", "See `summary/paired_test44_statistics.csv` and `summary/paired_test44_case_deltas.csv` for per-case baseline/adapted Dice, mean/median/std delta and improved/degraded counts.", "",
        "## Run table", "", "See `summary/all_results.csv` for config dimensions, checkpoint, iteration, seed, status and deltas.", "",
    ]
    (summary_dir / "REPORT.md").write_text("\n".join(questions), encoding="utf-8")


def on_signal(signum, frame):
    global STOP
    STOP = True
    log(f"received signal {signum}; forwarding interrupt to owned/re-attached tasks")
    for proc in CHILDREN.values():
        if proc.poll() is None:
            proc.send_signal(signal.SIGINT)
    for pid in EXTERNAL.values():
        try:
            os.kill(pid, signal.SIGINT)
        except ProcessLookupError:
            pass


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpus", nargs=2, type=int, default=[0, 1])
    ap.add_argument("--wait-for-core", action="store_true")
    args = ap.parse_args()
    signal.signal(signal.SIGINT, on_signal); signal.signal(signal.SIGTERM, on_signal)
    generated = subprocess.run([sys.executable, str(ROOT / "scripts/prepare_101_44_migrated.py"), "generate"], cwd=ROOT)
    if generated.returncode:
        raise RuntimeError("Could not generate/verify migrated positive candidate plan")
    specs = task_specs(args.gpus)
    state = read_json(STATE_PATH, {"schema": "101-44-migrated-runner-v1", "created_at": now(), "tasks": {}})
    state["runner_pid"] = os.getpid(); state["runner_command"] = " ".join(sys.argv); state["gpu_ids"] = args.gpus
    save_state(state)
    suite_state_path = SUITE / "suite_state.json"
    if args.wait_for_core:
        while True:
            if STOP:
                state["status"] = "interrupted"; save_state(state); log("stopped while waiting for the core runner")
                return
            suite_state = read_json(suite_state_path, {})
            if suite_state.get("formal_conclusions_blocked"):
                state["status"] = "blocked_by_c0_gate"; state["reason"] = suite_state.get("blocked_reason")
                save_state(state); log(state["reason"]); return
            core = suite_state.get("experiments", {})
            if all(core.get(k, {}).get("status") in {"success", "failed"} for k in ("C1a", "C2")):
                if core.get("C0", {}).get("status") != "success":
                    state["status"] = "blocked_by_c0_gate"; save_state(state); return
                break
            log("waiting for the core controller to finish C1a/C2 before migrated-positive runs")
            time.sleep(60)
    if STOP:
        state["status"] = "interrupted"; save_state(state); return

    # Stage1 candidates run in pairs, each fixed at global iteration 180.
    run_pair(state, specs, ["E0_101_44", "E1_101_44"], args.gpus)
    if STOP: state["status"] = "interrupted"; save_state(state); return
    run_pair(state, specs, ["E2_101_44", "E3_101_44"], args.gpus)
    if STOP: state["status"] = "interrupted"; save_state(state); return
    # Test44 is evaluated only after all relevant stage-one checkpoints are fixed.
    eval_names = [f"{name}_LOCKED_EVAL" for name in ("E0", "E1", "E2", "E3")
                  if specs[f"{name}_101_44"]["success_file"].is_file()]
    for offset in range(0, len(eval_names), 2):
        run_pair(state, specs, eval_names[offset:offset + 2], args.gpus)
    if STOP: state["status"] = "interrupted"; save_state(state); return
    # Stage2 cache preparation is tied to the exact locked E1/E3@180 checkpoints.
    prep_names = []
    for parent, task in (("E1", "PREP_E1_N1"), ("E3", "PREP_E3_N1")):
        if specs[f"{parent}_101_44"]["success_file"].is_file():
            prep_names.append(task)
        else:
            mark_blocked(state, task, f"Parent {parent}_101_44 did not complete successfully")
    run_pair(state, specs, prep_names, args.gpus[:len(prep_names)])
    if STOP: state["status"] = "interrupted"; save_state(state); return
    if state["tasks"].get("PREP_E3_N1", {}).get("status") == "success":
        run_pair(state, specs, ["S1_E3_N1_H75", "S2_E3_N1_H50"], args.gpus)
    else:
        mark_blocked(state, "S1_E3_N1_H75", "E3 N1 cache preparation did not complete")
        mark_blocked(state, "S2_E3_N1_H50", "E3 N1 cache preparation did not complete")
    if state["tasks"].get("PREP_E1_N1", {}).get("status") == "success":
        run_pair(state, specs, ["S3_E1_N1_uniform"], [args.gpus[0]])
    else:
        mark_blocked(state, "S3_E1_N1_uniform", "E1 N1 cache preparation did not complete")
    if not STOP:
        state["status"] = "complete" if all(state["tasks"].get(k, {}).get("status") in {"success", "blocked"} for k in specs) else "partial"
    save_state(state)
    summarize_all(state, specs)
    log(f"migrated-positive phase finished with status={state['status']}")


if __name__ == "__main__":
    main()
