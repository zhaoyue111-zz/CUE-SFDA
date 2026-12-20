#!/usr/bin/env python3
"""Fixed, serial, resumable GPU queue for Local Dice night arms."""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
import signal

ROOT = Path(__file__).resolve().parents[2]
ANALYSIS_ROOT = ROOT / "analysis/local_dice_night_20261220"
OUTPUT_ROOT = ROOT / "outputs/local_dice_night_20261220"
DEFAULT_GPU0 = ["B0_control", "I1_interval", "O0_region_pixel", "O1_region_hierarchical"]
DEFAULT_GPU1 = ["P0_cross_prompt_uniform", "P1_cross_prompt_hierarchical",
                "C0_global_style_consistency", "C1_protected_context"]
CURRENT_PROCESS = None
INTERRUPT_REQUESTED = False
GPU_LOCK_HANDLE = None


def _handle_signal(signum, frame):
    global INTERRUPT_REQUESTED
    INTERRUPT_REQUESTED = True
    if CURRENT_PROCESS is not None and CURRENT_PROCESS.poll() is None:
        try:
            CURRENT_PROCESS.send_signal(signum)
        except ProcessLookupError:
            pass


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def atomic_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".writing")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def load_entry():
    path = ROOT / "lab_local_dice_train.py"
    spec = importlib.util.spec_from_file_location("lab_local_dice_train", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load training entry: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def done_marker_valid(module, variant: str, output: Path, cfg: dict, source_hash: str):
    import torch

    marker_path = output / "done.json"
    if not marker_path.is_file():
        return False, "no completion marker"
    marker = json.loads(marker_path.read_text(encoding="utf-8"))
    config_hash = cfg["night_experiment"]["run_config_sha256"]
    if (marker.get("task") != module.TASK or marker.get("variant") != variant or
            marker.get("config_sha256") != config_hash or
            marker.get("initialization_sha256") != source_hash):
        return False, "completion marker identity/config mismatch"
    for name, expected, expected_step in (
        ("best.ckpt", marker.get("best_sha256"), marker.get("best_step")),
        ("latest.ckpt", marker.get("latest_sha256"), marker.get("step")),
    ):
        path = output / "checkpoints" / name
        if not path.is_file() or not expected or sha256(path) != expected:
            return False, f"{name} missing or completion hash mismatch"
        try:
            state = torch.load(path, map_location="cpu", weights_only=False)
            required = ("student_lora_state", "teacher_lora_parameters", "optimizer_state",
                        "scheduler_state", "scaler_state", "rng_state", "config", "iteration",
                        "successful_optimizer_steps", "ema_update_count")
            if any(key not in state for key in required):
                return False, f"{name} lacks resumable checkpoint fields"
            if (state["scheduler_state"] is None or not state["student_lora_state"] or
                    not state["teacher_lora_parameters"]):
                return False, f"{name} lacks scheduler or model/EMA state"
            extra = state.get("extra", {})
            rng = state["rng_state"]
            if any(key not in rng for key in ("sampler", "view", "view_python", "python",
                                                "numpy", "torch", "cuda", "style", "reference", "prompt")):
                return False, f"{name} lacks required RNG state"
            if (int(state["iteration"]) != int(expected_step) or extra.get("variant") != variant or
                    extra.get("initialization_hash") != source_hash or
                    extra.get("run_config_sha256") != config_hash or
                    int(extra.get("best_iteration", -1)) != int(marker.get("best_step", -2))):
                return False, f"{name} checkpoint identity or step mismatch"
        except Exception as exc:
            return False, f"{name} cannot be loaded: {type(exc).__name__}: {exc}"
    return True, "completed marker and both checkpoint hashes verified"


def _phase_timeout(phase: str) -> float:
    key = {
        "preflight": "CUE_SFDA_PREFLIGHT_STALL_TIMEOUT",
        "validation": "CUE_SFDA_VALIDATION_STALL_TIMEOUT",
        "training": "CUE_SFDA_TRAINING_STALL_TIMEOUT",
    }.get(phase, "CUE_SFDA_PROCESS_STALL_TIMEOUT")
    defaults = {
        "CUE_SFDA_PREFLIGHT_STALL_TIMEOUT": 1800,
        "CUE_SFDA_VALIDATION_STALL_TIMEOUT": 7200,
        "CUE_SFDA_TRAINING_STALL_TIMEOUT": 7200,
        "CUE_SFDA_PROCESS_STALL_TIMEOUT": 7200,
    }
    return float(os.environ.get(key, defaults[key]))


def acquire_lock_with_timeout(lock_handle, timeout: float, label: str) -> None:
    deadline = time.monotonic() + float(timeout)
    while True:
        try:
            fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            return
        except BlockingIOError:
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Timed out waiting for {label} lock after {timeout:.0f}s")
            print(f"waiting for {label} lock", flush=True)
            time.sleep(min(5.0, max(0.1, deadline - time.monotonic())))


def monitor_process(proc, progress_path: Path, process_log, poll_seconds: float,
                    grace_seconds: float):
    """Poll exit and phase-specific progress; return bounded stall failures."""
    last_progress_at = time.monotonic()
    last_signature = None
    last_printed = 0.0
    stall_reason = None
    while True:
        return_code = proc.poll()
        if return_code is not None:
            return return_code, stall_reason
        record = None
        try:
            record = json.loads(progress_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            pass
        now = time.monotonic()
        phase = str(record.get("phase", "preflight")) if record else "preflight"
        if record:
            signature = (record.get("phase"), record.get("step"), record.get("case_id"),
                         record.get("patch_index"), record.get("validation_case_index"),
                         record.get("detail"))
            if signature != last_signature:
                last_progress_at = now
                last_signature = signature
            if now - last_printed >= max(10.0, poll_seconds):
                detail = (f"step={record.get('step')} patch={record.get('patch_index')} "
                          f"case={record.get('case_id') or record.get('validation_case') or '-'} "
                          f"updates={record.get('last_successful_update', 0)}")
                print(f"PID {proc.pid} {phase}: {detail}", flush=True)
                last_printed = now
        timeout = _phase_timeout(phase)
        idle = now - last_progress_at
        if idle >= timeout:
            stall_reason = (f"no progress for {idle:.0f}s during {phase}; "
                            f"last record={record}")
            line = f"STALL: {stall_reason}; sending SIGINT for safe checkpoint save\n"
            process_log.write(line)
            process_log.flush()
            print(line.strip(), file=sys.stderr, flush=True)
            if proc.poll() is None:
                proc.send_signal(signal.SIGINT)
            deadline = time.monotonic() + grace_seconds
            while proc.poll() is None and time.monotonic() < deadline:
                time.sleep(min(poll_seconds, max(0.1, deadline - time.monotonic())))
            if proc.poll() is None:
                process_log.write("STALL: safe exit grace expired; sending terminate\n")
                process_log.flush()
                proc.terminate()
                try:
                    proc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    process_log.write("STALL: terminate grace expired; sending kill\n")
                    process_log.flush()
                    proc.kill()
                    proc.wait(timeout=30)
            return proc.returncode, stall_reason
        if INTERRUPT_REQUESTED and proc.poll() is None:
            deadline = time.monotonic() + grace_seconds
            while proc.poll() is None and time.monotonic() < deadline:
                time.sleep(min(poll_seconds, max(0.1, deadline - time.monotonic())))
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=30)
            return proc.returncode, stall_reason
        time.sleep(poll_seconds)


def main(argv=None):
    global CURRENT_PROCESS, INTERRUPT_REQUESTED, GPU_LOCK_HANDLE
    parser = argparse.ArgumentParser()
    parser.add_argument("--physical-gpu", required=True)
    parser.add_argument("--groups", nargs="*", default=None)
    parser.add_argument("--progress-poll-seconds", type=float,
                        default=float(os.environ.get("CUE_SFDA_PROGRESS_POLL_SECONDS", "30")))
    parser.add_argument("--safe-stop-grace-seconds", type=float,
                        default=float(os.environ.get("CUE_SFDA_SAFE_STOP_GRACE_SECONDS", "900")))
    args = parser.parse_args(argv)
    if args.progress_poll_seconds <= 0 or args.safe_stop_grace_seconds <= 0:
        parser.error("progress poll and safe stop grace must be positive")
    if any(_phase_timeout(phase) <= 0 for phase in ("preflight", "training", "validation", "model_load")):
        parser.error("phase-specific stall timeouts must be positive")
    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)
    if not Path(sys.executable).is_file():
        raise SystemExit(f"Python executable is unavailable: {sys.executable}")
    if args.physical_gpu not in {"0", "1"} and not args.physical_gpu.isdigit():
        raise SystemExit(f"Invalid physical GPU index: {args.physical_gpu}")
    try:
        device_check = subprocess.run(
            ["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"],
            check=True, capture_output=True, text=True,
        )
        physical_ids = {line.strip() for line in device_check.stdout.splitlines() if line.strip()}
        if args.physical_gpu not in physical_ids:
            raise RuntimeError(f"Physical GPU {args.physical_gpu} is unavailable; nvidia-smi lists {sorted(physical_ids)}")
    except FileNotFoundError as exc:
        raise SystemExit("nvidia-smi is missing; cannot validate physical GPU mapping") from exc
    ANALYSIS_ROOT.mkdir(parents=True, exist_ok=True)
    GPU_LOCK_HANDLE = (ANALYSIS_ROOT / f".gpu{args.physical_gpu}.queue.lock").open("a+")
    try:
        fcntl.flock(GPU_LOCK_HANDLE.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        raise SystemExit(
            f"Physical GPU {args.physical_gpu} already has an active Local Dice queue"
        ) from exc
    os.environ["CUDA_VISIBLE_DEVICES"] = args.physical_gpu
    os.environ["CUE_SFDA_PHYSICAL_GPU"] = args.physical_gpu
    os.environ.update(HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                      HF_HUB_DISABLE_TELEMETRY="1", WANDB_MODE="disabled")
    os.chdir(ROOT)
    ANALYSIS_ROOT.mkdir(parents=True, exist_ok=True)
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    entry = load_entry()
    groups = args.groups if args.groups else (
        DEFAULT_GPU0 if args.physical_gpu == "0" else DEFAULT_GPU1
    )
    unknown = set(groups) - entry.SUPPORTED
    if unknown:
        raise SystemExit(f"Unknown queue groups: {sorted(unknown)}")
    started = time.time()
    state_path = ANALYSIS_ROOT / f"queue_gpu{args.physical_gpu}.json"
    state = {"task": entry.TASK, "physical_gpu": args.physical_gpu,
             "visible_device": "cuda:0", "started_at": started, "status": "preflight"}
    try:
        # The lock covers inspection and the atomic identity marker. No cache is
        # rebuilt here; missing/incompatible assets stop before any model starts.
        lock_path = ANALYSIS_ROOT / ".shared_assets.lock"
        with lock_path.open("a+") as lock:
            acquire_lock_with_timeout(lock, _phase_timeout("preflight"), "shared-assets")
            import torch
            cfg0 = entry._read_yaml(ROOT / "configs/local_dice_night/base.yaml")
            from cue_sfda.data import load_split
            train_cases, _ = load_split(cfg0["data"]["image_dir"], cfg0["data"]["split_json"])
            shared_dir = Path(cfg0["local_dice"]["shared_cache"])
            cfg = entry.make_config(groups[0], OUTPUT_ROOT / groups[0], args.physical_gpu,
                                    train_cases, shared_dir)
            preflight_path = ANALYSIS_ROOT / f"preflight_gpu{args.physical_gpu}.json"
            last_preflight_print = [0.0]
            previous_alarm_handler = signal.getsignal(signal.SIGALRM)
            def preflight_timeout_handler(signum, frame):
                raise TimeoutError(
                    f"Shared-cache preflight made no progress for {_phase_timeout('preflight'):.0f}s"
                )
            signal.signal(signal.SIGALRM, preflight_timeout_handler)
            signal.setitimer(signal.ITIMER_REAL, _phase_timeout("preflight"))
            def preflight_progress(record):
                signal.setitimer(signal.ITIMER_REAL, _phase_timeout("preflight"))
                item = {"pid": os.getpid(), "updated_at": time.time(), **record}
                atomic_json(preflight_path, item)
                now = time.monotonic()
                if now - last_preflight_print[0] >= 10:
                    print(f"preflight: {record.get('completed_cases', 0)}/"
                          f"{record.get('total_cases', 101)} cases; {record.get('case_id', record.get('detail', 'checking'))}",
                          flush=True)
                    last_preflight_print[0] = now
            try:
                _, validation_cases, source_hash = entry.preflight(
                    cfg, check_cuda=True, progress_callback=preflight_progress
                )
            finally:
                signal.setitimer(signal.ITIMER_REAL, 0)
                signal.signal(signal.SIGALRM, previous_alarm_handler)
            if torch.cuda.get_device_name(0) == "":
                raise RuntimeError("Visible cuda:0 has no device name")
            manifests = [Path(cfg["local_dice"][key]) for key in
                         ("shared_cache", "pixel_cache_dir", "view_cache_dir")]
            manifest_paths = [path / "manifest.json" if path.is_dir() else path
                              for path in manifests]
            if not manifest_paths[-1].is_file():
                manifest_paths[-1] = Path(cfg["local_dice"]["view_manifest"])
            manifest_paths.append(Path(cfg["night_experiment"]["case_route_path"]))
            identity = {
                "task": entry.TASK, "source_checkpoint_sha256": source_hash,
                "split_sha256": cfg["local_dice"]["expected_split_sha256"],
                "cache_binding_sha256": cfg["local_dice"]["expected_cache_binding_sha256"],
                "manifests": {str(path.resolve()): sha256(path) for path in manifest_paths},
                "train_cases": 101, "validation_cases": len(validation_cases),
                "gt_path": cfg["evaluation"]["gt_path"], "label_value": 1,
                "status": "validated_no_rebuild",
            }
            atomic_json(ANALYSIS_ROOT / "shared_assets_validated.json", identity)
            fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
    except BaseException as exc:
        state.update(status="preflight_failed", ended_at=time.time(),
                     error=str(exc), traceback=traceback.format_exc())
        atomic_json(state_path, state)
        print(f"PRECHECK FAILED: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        return 2

    state.update(status="running", preflight_completed_at=time.time(), groups={})
    failures = []
    interrupted = False
    atomic_json(state_path, state)
    for variant in groups:
        if INTERRUPT_REQUESTED:
            interrupted = True
            break
        output = OUTPUT_ROOT / variant
        output.mkdir(parents=True, exist_ok=True)
        lock_path = output / ".queue.lock"
        with lock_path.open("a+") as group_lock:
            try:
                fcntl.flock(group_lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                reason = "group lock held by another queue"
                state["groups"][variant] = {"status": "locked", "reason": reason}
                failures.append(variant)
                atomic_json(state_path, state)
                print(f"{variant}: {reason}", file=sys.stderr, flush=True)
                continue
            try:
                base = entry._read_yaml(ROOT / "configs/local_dice_night/base.yaml")
                from cue_sfda.data import load_split
                train_cases, _ = load_split(base["data"]["image_dir"], base["data"]["split_json"])
                cfg = entry.make_config(variant, output, args.physical_gpu, train_cases,
                                        Path(base["local_dice"]["shared_cache"]))
                is_done, reason = done_marker_valid(entry, variant, output, cfg, source_hash)
                if is_done:
                    state["groups"][variant] = {"status": "skipped_completed", "reason": reason}
                    atomic_json(state_path, state)
                    print(f"{variant}: skipped ({reason})", flush=True)
                    continue
                if (output / "done.json").exists():
                    raise ValueError(f"Existing completion marker failed validation: {reason}")
                logs = output / "logs"
                logs.mkdir(parents=True, exist_ok=True)
                process_log = logs / "queue_process.log"
                command = [sys.executable, str(ROOT / "lab_local_dice_train.py"),
                           "--variant", variant, "--output-dir", str(output),
                           "--physical-gpu", args.physical_gpu]
                state["groups"][variant] = {"status": "running", "command": command,
                                            "log": str(process_log), "started_at": time.time(),
                                            "resume": (output / "checkpoints/latest.ckpt").is_file(),
                                            "progress_file": str(output / "progress.json")}
                atomic_json(state_path, state)
                with process_log.open("a", encoding="utf-8") as log:
                    log.write(f"\n[{time.strftime('%Y-%m-%d %H:%M:%S')}] {command!r}\n")
                    log.flush()
                    proc = subprocess.Popen(command, cwd=ROOT, env=os.environ.copy(),
                                            stdout=log, stderr=subprocess.STDOUT)
                    CURRENT_PROCESS = proc
                    try:
                        state["groups"][variant]["pid"] = proc.pid
                        atomic_json(state_path, state)
                        code, stall_reason = monitor_process(
                            proc, output / "progress.json", log,
                            args.progress_poll_seconds, args.safe_stop_grace_seconds,
                        )
                    except KeyboardInterrupt:
                        INTERRUPT_REQUESTED = True
                        if proc.poll() is None:
                            proc.send_signal(signal.SIGINT)
                        code, stall_reason = monitor_process(
                            proc, output / "progress.json", log,
                            args.progress_poll_seconds, args.safe_stop_grace_seconds,
                        )
                    finally:
                        CURRENT_PROCESS = None
                if INTERRUPT_REQUESTED and code == 0:
                    code = 130
                if code == 130 and stall_reason is None:
                    state["groups"][variant].update(status="interrupted", return_code=code,
                                                    finished_at=time.time())
                    interrupted = True
                    atomic_json(state_path, state)
                    break
                if code != 0:
                    state["groups"][variant].update(status="failed", return_code=code,
                                                    finished_at=time.time(),
                                                    failure_report=str(output / "failure_report.json"),
                                                    stall_reason=stall_reason)
                    failures.append(variant)
                    print(f"{variant}: failed with exit code {code}; continuing", file=sys.stderr, flush=True)
                else:
                    valid, done_reason = done_marker_valid(entry, variant, output, cfg, source_hash)
                    if not valid:
                        state["groups"][variant].update(status="failed", return_code=0,
                                                        finished_at=time.time(), reason=done_reason)
                        failures.append(variant)
                    else:
                        state["groups"][variant].update(status="completed", return_code=0,
                                                        finished_at=time.time(), reason=done_reason)
                atomic_json(state_path, state)
            except BaseException as exc:
                state["groups"][variant] = {"status": "failed", "finished_at": time.time(),
                                            "error": str(exc), "traceback": traceback.format_exc()}
                failures.append(variant)
                atomic_json(state_path, state)
                print(f"{variant}: queue error {type(exc).__name__}: {exc}; continuing", file=sys.stderr, flush=True)
            finally:
                fcntl.flock(group_lock.fileno(), fcntl.LOCK_UN)
        if interrupted:
            break

    status = "interrupted" if interrupted else ("failed" if failures else "completed")
    state.update(status=status, failed_groups=failures, ended_at=time.time(),
                 elapsed_seconds=time.time() - started)
    atomic_json(state_path, state)
    if interrupted:
        print("Queue interrupted; current latest checkpoint was saved. Rerun the same script to resume.", file=sys.stderr)
        return 130
    if failures:
        print("Queue finished with failed groups: " + ", ".join(failures), file=sys.stderr)
        return 1
    print(f"GPU {args.physical_gpu} queue completed: {', '.join(groups)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
