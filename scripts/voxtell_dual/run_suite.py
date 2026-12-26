#!/usr/bin/env python3
"""Persistent two-GPU scheduler for the VoxTell MLMP experiment suite."""
from __future__ import annotations

import argparse
import csv
import fcntl
import hashlib
import json
import math
import os
import signal
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
PYTHON = Path("/home/ubuntu/anaconda3/envs/voxtell/bin/python")


def atomic_json(path: Path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{os.getpid()}.writing")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        handle.write("\n"); handle.flush(); os.fsync(handle.fileno())
    os.replace(temporary, path)


@dataclass
class Job:
    name: str
    gpu: int
    command: list[str]
    phase: str
    log_path: Path
    timeout: float
    progress_path: Path | None = None
    group: str | None = None
    process: subprocess.Popen | None = None
    started: float = 0.0
    finished: float = 0.0
    last_progress: float = 0.0
    last_size: int = 0
    last_report: float = 0.0
    lock_handle: object | None = None
    exit_code: int | None = None
    status: str = "queued"
    reason: str | None = None
    command_text: list[str] = field(default_factory=list)


class Suite:
    def __init__(self, args):
        self.args = args
        self.config_path = args.config.resolve()
        self.config = yaml.safe_load(self.config_path.read_text(encoding="utf-8"))
        self.root = ROOT
        self.run_root = Path(self.config["experiment"]["run_root"]).resolve()
        self.state_path = self.run_root / "queue" / "queue_state.json"
        self.log_root = self.run_root / "queue" / "logs"
        self.log_root.mkdir(parents=True, exist_ok=True)
        suite_lock_path = self.run_root / "queue" / "suite.lock"
        self.suite_lock = suite_lock_path.open("a+")
        try:
            fcntl.flock(self.suite_lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            self.suite_lock.close()
            raise RuntimeError(f"Another suite scheduler holds {suite_lock_path}") from exc
        self.gpus = [int(args.gpu0), int(args.gpu1)]
        self.py = Path(args.python or os.environ.get("VOXTELL_PYTHON", str(PYTHON))).expanduser().resolve()
        if not self.py.is_file():
            raise FileNotFoundError(f"Configured Python is missing: {self.py}")
        self.timeout = float(args.stall_timeout or self.config.get("queue", {}).get("stall_timeout_seconds", 7200))
        self.grace = float(self.config.get("queue", {}).get("terminate_grace_seconds", 300))
        self.jobs: dict[str, Job] = {}
        self.running: dict[int, Job] = {}
        self.failures: list[str] = []
        self.failed_groups: set[str] = set()
        self.stop_requested = False
        self.code_identity = self._code_identity()
        signal.signal(signal.SIGINT, self._signal)
        signal.signal(signal.SIGTERM, self._signal)

    def _signal(self, _signum, _frame):
        self.stop_requested = True

    def _code_identity(self):
        import hashlib
        digest = hashlib.sha256()
        for relative in ("scripts/voxtell_dual/assets.py", "scripts/voxtell_dual/train_group.py",
                         "scripts/voxtell_dual/archive_dwi_source.py",
                         "scripts/voxtell_dual/evaluate_group_best.py", "scripts/voxtell_dual/report_pair.py",
                         "scripts/voxtell_dual/pair_contract_checks.py",
                         "scripts/voxtell_dual/dwi_near_assets.py",
                         "scripts/voxtell_dual/dwi_variant_checks.py",
                         "scripts/voxtell_dual/dwi_round2_preflight.py",
                         "scripts/voxtell_dual/archive_dwi_round2.py",
                         "scripts/voxtell_dual/dwi_topk_analysis.py",
                         "scripts/voxtell_dual/report_dwi_round2.py",
                         "src/cue_sfda/modeling/voxtell.py", "src/cue_sfda/engine/local_dice_training.py",
                         "src/cue_sfda/engine/paired_training.py", "src/cue_sfda/engine/validation_stop.py",
                         "src/cue_sfda/engine/dwi_variant_training.py",
                         "scripts/voxtell_single_dice/score_node.py"):
            path = self.root / relative
            digest.update(relative.encode()); digest.update(path.read_bytes())
        return digest.hexdigest()

    def save_state(self):
        atomic_json(self.state_path, {
            "run_id": self.config["experiment"]["run_id"], "updated_at": time.time(),
            "physical_gpus": self.gpus, "python": str(self.py), "code_identity": self.code_identity,
            "protocol": self.args.protocol,
            "jobs": {name: {"gpu": job.gpu, "phase": job.phase, "status": job.status,
                            "exit_code": job.exit_code, "reason": job.reason,
                            "command": job.command_text, "log": str(job.log_path),
                            "started_at": job.started or None, "finished_at": job.finished or None,
                            "duration_seconds": (job.finished - job.started) if job.finished and job.started else None,
                            "last_progress": job.last_progress or None,
                            "group": job.group}
                     for name, job in self.jobs.items()},
            "failures": list(self.failures),
        })

    def acquire_group_lock(self, job: Job):
        if job.group is None:
            return True
        lock_dir = self.run_root / ".locks"
        lock_dir.mkdir(parents=True, exist_ok=True)
        handle = (lock_dir / f"{job.group}.lock").open("a+")
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            handle.close()
            job.status = "blocked"
            job.reason = "another scheduler holds the group lock"
            return False
        job.lock_handle = handle
        return True

    def add_job(self, name, gpu, command, phase, *, group=None, progress_path=None, timeout=None):
        job = Job(name=name, gpu=int(gpu), command=list(command), phase=phase,
                  log_path=self.log_root / f"{name}.log", timeout=float(timeout or self.timeout),
                  progress_path=progress_path, group=group, command_text=list(command))
        self.jobs[name] = job
        return job

    @staticmethod
    def file_sha256(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()

    def training_assets_valid(self, asset_dir: Path, view_dir: Path) -> bool:
        manifest_path = asset_dir / "manifest.json"
        route_path = asset_dir / "case_route.csv"
        view_manifest_path = view_dir / "experiment_manifest.json"
        if not manifest_path.is_file() or not route_path.is_file() or not view_manifest_path.is_file():
            return False
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            view_manifest = json.loads(view_manifest_path.read_text(encoding="utf-8"))
            split_path = Path(self.config["data"]["split_json"])
            if (manifest.get("status") != "complete" or manifest.get("task") != "hcc" or
                    manifest.get("source") != "W" or manifest.get("gt_used") is not False or
                    manifest.get("source_model_identity") != view_manifest.get("model_identity") or
                    manifest.get("split_sha256") != self.file_sha256(split_path) or
                    manifest.get("view_manifest_sha256") != self.file_sha256(view_manifest_path) or
                    manifest.get("route_csv_sha256") != self.file_sha256(route_path)):
                return False
            cases = manifest.get("cases", {})
            if (len(cases) != 145 or manifest.get("train_cases") != 101 or
                    manifest.get("validation_cases") != 44):
                return False
            with route_path.open("r", newline="", encoding="utf-8") as handle:
                train_rows = [row for row in csv.DictReader(handle) if row.get("split") == "train"]
            if (len(train_rows) != 101 or
                    sum(row.get("assigned_branch") == "high" for row in train_rows) != 59 or
                    sum(row.get("assigned_branch") == "low" for row in train_rows) != 42):
                return False
            for case_id, case_info in cases.items():
                cache_path = asset_dir / "supervision" / f"{Path(case_id).name.removesuffix('.nii.gz')}.npz"
                if not cache_path.is_file() or self.file_sha256(cache_path) != case_info.get("cache_sha256"):
                    return False
            return True
        except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError):
            return False

    def launch(self, job: Job):
        if job.gpu in self.running:
            raise RuntimeError(f"GPU {job.gpu} already has a process")
        if not self.acquire_group_lock(job):
            self.failures.append(job.group or job.name)
            self.save_state()
            return False
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(job.gpu)
        env["PYTHONUNBUFFERED"] = "1"
        env["CUE_SFDA_RUN_ID"] = str(self.config["experiment"]["run_id"])
        job.log_path.parent.mkdir(parents=True, exist_ok=True)
        log = job.log_path.open("ab", buffering=0)
        try:
            job.process = subprocess.Popen(job.command, cwd=self.root, env=env,
                                           stdout=log, stderr=subprocess.STDOUT,
                                           start_new_session=True)
        finally:
            log.close()
        job.status = "running"
        job.started = job.last_progress = time.time()
        job.last_report = 0
        self.running[job.gpu] = job
        self.save_state()
        print(f"[{job.name}] started pid={job.process.pid} gpu={job.gpu} phase={job.phase}", flush=True)
        return True

    def progress_stamp(self, job: Job):
        if job.progress_path is not None and job.progress_path.is_file():
            try:
                data = json.loads(job.progress_path.read_text(encoding="utf-8"))
                stamp = float(data.get("last_progress_time", job.progress_path.stat().st_mtime))
                return stamp, data
            except (OSError, ValueError, json.JSONDecodeError):
                pass
        if job.log_path.is_file():
            stat = job.log_path.stat()
            if stat.st_size != job.last_size:
                job.last_size = stat.st_size
                return stat.st_mtime, None
        return job.last_progress, None

    def terminate_stalled(self, job: Job, description: str):
        job.reason = f"stalled during {job.phase}: {description}"
        print(f"[{job.name}] {job.reason}; requesting safe stop", flush=True)
        try:
            os.killpg(job.process.pid, signal.SIGINT)
        except ProcessLookupError:
            pass
        deadline = time.time() + self.grace
        while job.process.poll() is None and time.time() < deadline:
            time.sleep(2)
        if job.process.poll() is None:
            print(f"[{job.name}] graceful-stop grace expired; sending SIGTERM", flush=True)
            try:
                os.killpg(job.process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                job.process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(job.process.pid, signal.SIGKILL)
        job.exit_code = job.process.wait()
        job.status = "interrupted" if description == "scheduler interrupted" or self.stop_requested else "failed"
        self.finish_job(job)

    def monitor(self):
        now = time.time()
        for gpu, job in list(self.running.items()):
            code = job.process.poll()
            stamp, detail = self.progress_stamp(job)
            if stamp > job.last_progress:
                job.last_progress = stamp
            if now - job.last_report > 60:
                fields = []
                if isinstance(detail, dict):
                    fields = [f"{key}={detail[key]}" for key in ("step", "case_id", "patch_index", "case_index") if key in detail]
                print(f"[{job.name}] alive phase={job.phase} {' '.join(fields)} idle={int(now-job.last_progress)}s", flush=True)
                job.last_report = now
                self.save_state()
            if code is not None:
                job.exit_code = int(code)
                interrupted = False
                if code == 130 and job.progress_path is not None:
                    status_path = job.progress_path.parent / "status.json"
                    try:
                        child_status = json.loads(status_path.read_text(encoding="utf-8"))
                        interrupted = child_status.get("status") == "partial" and child_status.get("reason") == "interrupted"
                    except (OSError, json.JSONDecodeError):
                        pass
                job.status = "completed" if code == 0 else ("interrupted" if interrupted else "failed")
                self.finish_job(job)
                continue
            if now - job.last_progress > job.timeout:
                self.terminate_stalled(job, f"no progress for {int(now-job.last_progress)} seconds")

    def finish_job(self, job: Job):
        job.finished = time.time()
        self.running.pop(job.gpu, None)
        if job.lock_handle is not None:
            fcntl.flock(job.lock_handle.fileno(), fcntl.LOCK_UN)
            job.lock_handle.close()
            job.lock_handle = None
        if job.status == "interrupted":
            print(f"[{job.name}] interrupted; latest/cache state is resumable", flush=True)
        elif job.status != "completed":
            self.failures.append(job.group or job.name)
            if job.group:
                self.failed_groups.add(job.group)
            print(f"[{job.name}] {job.status} exit={job.exit_code}; independent work continues", flush=True)
        else:
            print(f"[{job.name}] completed", flush=True)
        self.save_state()

    def wait_for_all(self):
        while self.running and not self.stop_requested:
            self.monitor()
            time.sleep(5)
        if self.stop_requested:
            for job in list(self.running.values()):
                self.terminate_stalled(job, "scheduler interrupted")

    def wait_for_job(self, target: Job):
        while target.status in {"queued", "running"} and not self.stop_requested:
            self.monitor()
            if target.status in {"queued", "running"}:
                time.sleep(5)

    def command(self, script, *args):
        return [str(self.py), str(self.root / script), "--config", str(self.config_path), *map(str, args)]

    def ensure_raw_assets(self):
        hcc_raw = self.run_root / "assets/hcc/raw"
        if not (hcc_raw / "manifest.json").is_file():
            job = self.add_job("prepare_hcc_raw_train_assets", self.gpus[0],
                               self.command("scripts/voxtell_dual/assets.py", "--mode", "assets", "--task", "hcc",
                                            "--source", "raw", "--subset", "train", "--output", hcc_raw,
                                            "--view-dir", self.config["assets"]["raw_train_views"]),
                               "cache_preflight", timeout=float(self.config.get("queue", {}).get("cache_timeout_seconds", 21600)))
            if not self.launch(job): return False
            self.wait_for_all()
            if job.status != "completed": return False
        return True

    def run_assets_and_training(self):
        if not self.ensure_raw_assets():
            self.failures.append("hcc_raw_assets")
            return
        liver_views = self.run_root / "assets/liver/raw_views"
        liver_manifest = liver_views / "experiment_manifest.json"
        w_group = self.run_root / "W_rebuilt"
        w_job = self.add_job("group_W_rebuilt", self.gpus[0],
                             self.command("scripts/voxtell_dual/train_group.py", "--group", "W_rebuilt"),
                             "training", group="W_rebuilt", progress_path=w_group / "progress.json")
        if self._done_valid(w_group, w_group / "resolved_config.json"):
            w_job.status = "completed"
            w_job.exit_code = 0
            w_job.started = w_job.finished = time.time()
            print("[group_W_rebuilt] completed checkpoint pair already verified; reusing W.", flush=True)
            self.save_state()
        else:
            self.launch(w_job)
        liver_job = None
        raw_views_ready = liver_manifest.is_file()
        if not raw_views_ready:
            liver_job = self.add_job("liver_raw_views", self.gpus[1],
                                     self.command("scripts/voxtell_dual/assets.py", "--mode", "views", "--task", "liver",
                                                  "--source", "raw", "--subset", "all", "--output", liver_views,
                                                  "--gpu", "0"),
                                     "cache_preflight", timeout=float(self.config.get("queue", {}).get("cache_timeout_seconds", 21600)))
            self.launch(liver_job)
            self.wait_for_job(liver_job)
        if self.stop_requested:
            return
        if liver_job is not None and liver_job.status != "completed":
            self.failures.append("liver_raw_views")
        else:
            if not liver_manifest.is_file():
                finalize_liver = self.add_job("finalize_liver_raw_views", self.gpus[1],
                                              self.command("scripts/voxtell_dual/assets.py", "--mode", "finalize",
                                                           "--task", "liver", "--source", "raw", "--subset", "all",
                                                           "--output", liver_views),
                                              "cache_preflight", timeout=3600)
                self.launch(finalize_liver); self.wait_for_job(finalize_liver)
                if finalize_liver.status != "completed":
                    self.failures.append("liver_raw_views_finalize")
                    liver_job = finalize_liver
            if liver_manifest.is_file():
                liver_assets = self.run_root / "assets/liver/raw"
                if not (liver_assets / "manifest.json").is_file():
                    prep = self.add_job("prepare_liver_assets", self.gpus[1],
                                        self.command("scripts/voxtell_dual/assets.py", "--mode", "assets", "--task", "liver",
                                                     "--source", "raw", "--subset", "all", "--output", liver_assets,
                                                     "--view-dir", liver_views),
                                        "cache_preflight", timeout=float(self.config.get("queue", {}).get("cache_timeout_seconds", 21600)))
                    # The shared W_rebuilt training owns GPU0 while liver
                    # assets are prepared, so keep this dependent work on GPU1.
                    self.launch(prep); self.wait_for_job(prep)
                    if prep.status != "completed":
                        self.failures.append("liver_assets")
                if (liver_assets / "manifest.json").is_file() and not self.stop_requested:
                    liver_group = "Liver_J"
                    group_path = self.run_root / liver_group
                    if not self._done_valid(group_path, group_path / "resolved_config.json"):
                        lj = self.add_job("group_Liver_J", self.gpus[1],
                                          self.command("scripts/voxtell_dual/train_group.py", "--group", liver_group),
                                          "training", group=liver_group, progress_path=group_path / "progress.json")
                        self.launch(lj); self.wait_for_job(lj)
                    liver_group = "Liver_GQ"
                    group_path = self.run_root / liver_group
                    if not self.stop_requested and not self._done_valid(group_path, group_path / "resolved_config.json"):
                        lg = self.add_job("group_Liver_GQ", self.gpus[1],
                                          self.command("scripts/voxtell_dual/train_group.py", "--group", liver_group),
                                          "training", group=liver_group, progress_path=group_path / "progress.json")
                        self.launch(lg); self.wait_for_job(lg)

        self.wait_for_job(w_job)
        if w_job.status != "completed" and not self._done_valid(w_group, w_group / "resolved_config.json"):
            self.failures.append("W_rebuilt")
            return
        w_best = w_group / "checkpoints/best.ckpt"
        if not w_best.is_file():
            self.failures.append("W_rebuilt_best_missing")
            return

        hcc_views = self.run_root / "assets/hcc/W_views"
        probability_dir = hcc_views / "probabilities"
        expected_ids = [Path(x).name.removesuffix(".nii.gz") for x in []]
        # Generate Train and Validation shards on both GPUs. Per-case NPZ writes
        # are atomic and safe to resume after scheduler interruption.
        view_jobs = []
        for task_subset in ("train", "validation"):
            for shard, gpu in enumerate(self.gpus):
                name = f"hcc_W_views_{task_subset}_{shard}"
                job = self.add_job(name, gpu,
                                   self.command("scripts/voxtell_dual/assets.py", "--mode", "views", "--task", "hcc",
                                                "--source", "W", "--subset", task_subset, "--output", hcc_views,
                                                "--checkpoint", w_best, "--gpu", "0", "--shard", shard, "--world", 2),
                                   "cache_preflight", timeout=float(self.config.get("queue", {}).get("cache_timeout_seconds", 21600)))
                view_jobs.append(job)
        # Run each subset as a two-process barrier, one process per physical GPU.
        for offset in (0, 2):
            for job in view_jobs[offset:offset + 2]: self.launch(job)
            self.wait_for_all()
            if self.stop_requested or any(job.status != "completed" for job in view_jobs[offset:offset + 2]):
                self.failures.append("hcc_W_views")
                return
        finalize = self.add_job("finalize_hcc_W_views", self.gpus[0],
                                self.command("scripts/voxtell_dual/assets.py", "--mode", "finalize", "--task", "hcc",
                                             "--source", "W", "--subset", "all", "--output", hcc_views),
                                "cache_preflight", timeout=3600)
        self.launch(finalize); self.wait_for_all()
        if finalize.status != "completed": return
        hcc_assets = self.run_root / "assets/hcc/W"
        if self.training_assets_valid(hcc_assets, hcc_views):
            print("[prepare_hcc_W_assets] completed asset identity and all per-case hashes verified; reusing.", flush=True)
        else:
            build = self.add_job("prepare_hcc_W_assets", self.gpus[0],
                                 self.command("scripts/voxtell_dual/assets.py", "--mode", "assets", "--task", "hcc",
                                              "--source", "W", "--subset", "all", "--output", hcc_assets,
                                              "--view-dir", hcc_views),
                                 "cache_preflight", timeout=float(self.config.get("queue", {}).get("cache_timeout_seconds", 21600)))
            self.launch(build); self.wait_for_all()
            if build.status != "completed": return

        evidence_dir = self.run_root / "assets/hcc/evidence"
        evidence_ready = (evidence_dir / "manifest.json").is_file()
        evidence_job = None
        if not (evidence_dir / "manifest.json").is_file():
            evidence_job = self.add_job("build_E_evidence", self.gpus[0],
                                        self.command("scripts/voxtell_dual/evidence.py", "--output", evidence_dir,
                                                     "--hcc-views", hcc_views,
                                                     "--organ-views", liver_views,
                                                     "--checkpoint", w_best, "--gpu", "0"),
                                        "cache_preflight", timeout=float(self.config.get("queue", {}).get("cache_timeout_seconds", 43200)))
            self.launch(evidence_job)

        independent_groups = ["B0", "M", "F", "J", "GU", "GQ"]
        # Start the shared-init comparisons on the free GPU while E is built
        # on the other one. GE/GE_FN remain dependency-gated until its manifest
        # is complete.
        self.run_group_round(independent_groups, 60)
        if self.stop_requested:
            return
        if evidence_job is not None:
            self.wait_for_job(evidence_job)
            evidence_ready = evidence_job.status == "completed" and (evidence_dir / "manifest.json").is_file()
            if not evidence_ready:
                self.failures.append("E_evidence")
        if evidence_ready:
            e_job = self.add_job("evaluate_E00_E10_E01_E11", self.gpus[0],
                                 self.command("scripts/voxtell_dual/evaluate_e.py"),
                                 "E_validation_scoring",
                                 progress_path=self.run_root / "analysis/E_frozen/progress.json",
                                 timeout=float(self.config.get("queue", {}).get("e_validation_timeout_seconds", 43200)))
            self.launch(e_job)
            self.run_group_round(["GE", "GE_FN"], 60)
        else:
            self.failures.extend(["GE", "GE_FN"])
        if self.stop_requested:
            return
        all_groups = independent_groups + (["GE", "GE_FN"] if evidence_ready else [])
        for target in (120, 180, int(self.config["experiment"]["max_steps"])):
            self.run_group_round(all_groups, target)
            if self.stop_requested:
                break

    def pair_raw_views_valid(self, view_dir: Path) -> bool:
        manifest_path = view_dir / "experiment_manifest.json"
        if manifest_path.is_symlink() or not manifest_path.is_file():
            return False
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            split = json.loads(Path(self.config["data"]["split_json"]).read_text(encoding="utf-8"))
            expected = {Path(name).name.removesuffix(".nii.gz") for name in
                        [*split.get("train_cases", split.get("train", [])),
                         *split.get("test_cases", split.get("test", []))]}
            probabilities = view_dir / "probabilities"
            files = manifest.get("probability_files", {})
            if (manifest.get("status") != "complete" or manifest.get("task") != "hcc" or
                    manifest.get("source") != "raw" or manifest.get("subset") != "all" or
                    manifest.get("label_free") is not True or set(files) != expected):
                return False
            return all((probabilities / f"{case_id}.npz").is_file() and
                       not (probabilities / f"{case_id}.npz").is_symlink() and
                       self.file_sha256(probabilities / f"{case_id}.npz") == digest
                       for case_id, digest in files.items())
        except (OSError, ValueError, TypeError, KeyError, json.JSONDecodeError):
            return False

    def pair_raw_supervision_valid(self, asset_dir: Path, view_dir: Path) -> bool:
        manifest_path = asset_dir / "manifest.json"
        route_path = asset_dir / "case_route.csv"
        view_manifest = view_dir / "experiment_manifest.json"
        if any(path.is_symlink() or not path.is_file() for path in (manifest_path, route_path, view_manifest)):
            return False
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            views = json.loads(view_manifest.read_text(encoding="utf-8"))
            split_path = Path(self.config["data"]["split_json"])
            cases = manifest.get("cases", {})
            if (manifest.get("status") != "complete" or manifest.get("task") != "hcc" or
                    manifest.get("source") != "raw" or manifest.get("gt_used") is not False or
                    manifest.get("source_model_identity") != views.get("model_identity") or
                    manifest.get("view_manifest_sha256") != self.file_sha256(view_manifest) or
                    manifest.get("split_sha256") != self.file_sha256(split_path) or
                    manifest.get("route_csv_sha256") != self.file_sha256(route_path) or
                    manifest.get("train_cases") != 101 or manifest.get("validation_cases") != 44 or
                    len(cases) != 145 or manifest.get("high_case_count") != 59 or
                    manifest.get("low_case_count") != 42):
                return False
            paths = [asset_dir / "supervision" / f"{Path(case).name.removesuffix('.nii.gz')}.npz"
                     for case in cases]
            return all(not path.is_symlink() and path.is_file() and
                       self.file_sha256(path) == cases[case].get("cache_sha256")
                       for case, path in zip(cases, paths, strict=True))
        except (OSError, ValueError, TypeError, KeyError, json.JSONDecodeError):
            return False

    def paired_cache_valid(self, pair_dir: Path, raw_assets: Path, raw_views: Path) -> bool:
        manifest_path = pair_dir / "manifest.json"
        if manifest_path.is_symlink() or not manifest_path.is_file():
            return False
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            raw_manifest = json.loads((raw_assets / "manifest.json").read_text(encoding="utf-8"))
            builder_hashes = {
                "scripts/voxtell_dual/assets.py": self.file_sha256(ROOT / "scripts/voxtell_dual/assets.py"),
                "src/cue_sfda/engine/paired_training.py": self.file_sha256(
                    ROOT / "src/cue_sfda/engine/paired_training.py"
                ),
            }
            if (manifest.get("status") not in {"ready", "diagnostic_only_no_usable_pairs",
                                                "diagnostic_only_no_placebo_checks",
                                                "diagnostic_only_placebo_edge_failure",
                                                "diagnostic_only_nonfinite_pair_values"} or
                    manifest.get("gt_used") is not False or
                    manifest.get("source_model_identity") != raw_manifest.get("source_model_identity") or
                    manifest.get("builder_code_hashes") != builder_hashes or
                    manifest.get("raw_view_manifest_sha256") != self.file_sha256(raw_views / "experiment_manifest.json") or
                    manifest.get("raw_supervision_manifest_sha256") != self.file_sha256(raw_assets / "manifest.json") or
                    manifest.get("split_sha256") != self.file_sha256(Path(self.config["data"]["split_json"]))):
                return False
            return all((pair_dir / "cases" / f"{Path(case).name.removesuffix('.nii.gz')}.npz").is_file() and
                       not (pair_dir / "cases" / f"{Path(case).name.removesuffix('.nii.gz')}.npz").is_symlink() and
                       self.file_sha256(pair_dir / "cases" / f"{Path(case).name.removesuffix('.nii.gz')}.npz") == row.get("sha256")
                       for case, row in manifest.get("cases", {}).items())
        except (OSError, ValueError, TypeError, KeyError, json.JSONDecodeError):
            return False

    def run_one(self, job: Job) -> bool:
        if not self.launch(job):
            return False
        self.wait_for_job(job)
        return job.status == "completed"

    def run_pair_groups(self, groups: list[str], *, phase: str, retry_interruptions: bool = True) -> bool:
        pending = list(groups)
        retry_count = {group: 0 for group in groups}
        round_index = 0
        while pending and not self.stop_requested:
            active = []
            for group in pending:
                lab_dir = self.run_root / "experiments" / group / "attempt-001"
                if self._done_valid(lab_dir, lab_dir / "resolved_config.json"):
                    print(f"[{group}] best/latest and done marker verified; reusing.", flush=True)
                    continue
                if len(active) >= len(self.gpus):
                    break
                gpu = self.gpus[len(active)]
                job = self.add_job(
                    f"{phase}_{group}_retry{retry_count[group]}", gpu,
                    self.command("scripts/voxtell_dual/train_group.py", "--group", group,
                                 "--lab-dir", lab_dir),
                    phase, group=group, progress_path=lab_dir / "progress.json",
                )
                active.append(job)
                self.launch(job)
            self.wait_for_all()
            pending = []
            for job in active:
                if job.status == "completed":
                    continue
                if job.status == "interrupted" and retry_interruptions and retry_count[job.group] < 1 and not self.stop_requested:
                    retry_count[job.group] += 1
                    pending.append(job.group)
                else:
                    self.failed_groups.add(job.group)
                    self.failures.append(job.group)
            round_index += 1
        return not self.stop_requested and not any(group in self.failed_groups for group in groups)

    def verify_pair_step0_identity(self, groups: list[str]) -> bool:
        hashes = {}
        prediction_records = {}
        prediction_manifest_hashes = {}
        for group in groups:
            lab = self.run_root / "experiments" / group / "attempt-001"
            path = lab / "step0_identity.json"
            if path.is_symlink() or not path.is_file():
                return False
            try:
                record = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                return False
            tolerance = float(record.get("max_abs_logit_tolerance", float("inf")))
            difference = float(record.get("max_abs_logit_diff", float("inf")))
            if (record.get("status") != "passed" or
                    record.get("comparison") != "raw_lora_disabled_vs_seed42_new_lora_enabled" or
                    not record.get("initial_trainable_sha256") or
                    not record.get("raw_disabled_logits_sha256") or
                    not record.get("initial_enabled_logits_sha256") or
                    not math.isfinite(difference) or not math.isfinite(tolerance) or
                    tolerance < 0 or difference > tolerance):
                return False
            hashes[group] = record["initial_trainable_sha256"]
            seal_path = lab / "validation" / "runs" / "step_0000" / "sealed_predictions.json"
            if seal_path.is_symlink() or not seal_path.is_file():
                return False
            try:
                seal = json.loads(seal_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                return False
            rows = seal.get("cases", [])
            ids = [str(row.get("case_id", "")) for row in rows]
            if (seal.get("step") != 0 or seal.get("case_count") != 44 or
                    len(rows) != 44 or len(set(ids)) != 44 or
                    any(len(str(row.get("sha256", ""))) != 64 for row in rows)):
                return False
            prediction_records[group] = {str(row["case_id"]): str(row["sha256"]) for row in rows}
            prediction_manifest_hashes[group] = hashlib.sha256(seal_path.read_bytes()).hexdigest()
        if len(set(hashes.values())) != 1:
            print("Step-zero new-LoRA identity differs across DWI groups: " + str(hashes), flush=True)
            return False
        common_cases = sorted(next(iter(prediction_records.values())))
        reference_predictions = prediction_records[groups[0]]
        for group in groups[1:]:
            if prediction_records[group] != reference_predictions:
                print(f"Step-zero Validation44 predictions differ between {groups[0]} and {group}", flush=True)
                return False
        if len(groups) == 3 and set(groups) != {"DWI_J", "DWI_R", "DWI_P"}:
            print("Final DWI step-zero identity must include J, R and P", flush=True)
            return False
        identity = {"status": "verified", "groups": hashes,
                    "shared_initial_trainable_sha256": next(iter(hashes.values())),
                    "prediction_manifest_sha256": prediction_manifest_hashes,
                    "prediction_case_count": len(common_cases),
                    "prediction_case_ids": common_cases,
                    "shared_prediction_hashes": reference_predictions,
                    "source": "raw VoxTell with a new seed-42 LoRA; raw disabled/enabled initialization logits checked; full step-zero Validation44 hashes compared"}
        path = self.run_root / "provenance" / "step0_identity.json"
        atomic_json(path, identity)
        return True

    def run_paired_protocol(self) -> int:
        preflight = self.add_job(
            "dwi_pair_preflight", self.gpus[0],
            self.command("scripts/voxtell_dual/pair_preflight.py", "--gpu0", self.gpus[0], "--gpu1", self.gpus[1]),
            "cache_preflight", timeout=1800,
        )
        if not self.run_one(preflight):
            self.failures.append("dwi_pair_preflight")
            return 1

        asset_root = self.run_root / "assets" / "hcc"
        raw_views = asset_root / "raw_views"
        raw_assets = asset_root / "raw"
        pair_cache = asset_root / "raw_pairs"
        if not self.pair_raw_views_valid(raw_views):
            jobs = []
            for shard, gpu in enumerate(self.gpus):
                job = self.add_job(
                    f"dwi_raw_views_shard_{shard}", gpu,
                    self.command("scripts/voxtell_dual/assets.py", "--mode", "views", "--task", "hcc",
                                 "--source", "raw", "--subset", "all", "--output", raw_views,
                                 "--gpu", 0, "--shard", shard, "--world", len(self.gpus)),
                    "cache_preflight", timeout=float(self.config.get("queue", {}).get("cache_timeout_seconds", 21600)),
                )
                jobs.append(job)
                self.launch(job)
            self.wait_for_all()
            if self.stop_requested or any(job.status != "completed" for job in jobs):
                return 130 if self.stop_requested else 1
            finalize = self.add_job(
                "dwi_finalize_raw_views", self.gpus[0],
                self.command("scripts/voxtell_dual/assets.py", "--mode", "finalize", "--task", "hcc",
                             "--source", "raw", "--subset", "all", "--output", raw_views),
                "cache_preflight", timeout=3600,
            )
            if not self.run_one(finalize) or not self.pair_raw_views_valid(raw_views):
                self.failures.append("dwi_raw_views")
                return 1
        else:
            print("[dwi_raw_views] verified complete raw view cache; reusing.", flush=True)

        if not self.pair_raw_supervision_valid(raw_assets, raw_views):
            build = self.add_job(
                "dwi_raw_supervision", self.gpus[0],
                self.command("scripts/voxtell_dual/assets.py", "--mode", "assets", "--task", "hcc",
                             "--source", "raw", "--subset", "all", "--output", raw_assets,
                             "--view-dir", raw_views),
                "cache_preflight", timeout=float(self.config.get("queue", {}).get("cache_timeout_seconds", 21600)),
            )
            if not self.run_one(build) or not self.pair_raw_supervision_valid(raw_assets, raw_views):
                self.failures.append("dwi_raw_supervision")
                return 1
        else:
            print("[dwi_raw_supervision] verified raw Train101/Validation44 cache; reusing.", flush=True)

        if not self.paired_cache_valid(pair_cache, raw_assets, raw_views):
            build_pairs = self.add_job(
                "dwi_same_location_pairs", self.gpus[0],
                self.command("scripts/voxtell_dual/assets.py", "--mode", "pairs", "--task", "hcc",
                             "--source", "raw", "--subset", "train", "--output", pair_cache,
                             "--view-dir", raw_views, "--supervision-dir", raw_assets, "--gpu", 0),
                "cache_preflight", timeout=float(self.config.get("queue", {}).get("cache_timeout_seconds", 21600)),
            )
            if not self.run_one(build_pairs):
                self.failures.append("dwi_same_location_pairs")
                return 1
        pair_manifest = json.loads((pair_cache / "manifest.json").read_text(encoding="utf-8"))
        if pair_manifest.get("status") != "ready":
            print("Pair cache is diagnostic-only; formal J/R/P training is blocked: " +
                  str(pair_manifest.get("status")), flush=True)
            self.save_state()
            return 2

        if not self.run_pair_groups(["DWI_J", "DWI_R"], phase="paired_J_R"):
            return 130 if self.stop_requested else 1
        if not self.verify_pair_step0_identity(["DWI_J", "DWI_R"]):
            self.failures.append("dwi_pair_step0_identity")
            return 1
        if not self.run_pair_groups(["DWI_P"], phase="paired_P"):
            return 130 if self.stop_requested else 1
        if not self.verify_pair_step0_identity(["DWI_J", "DWI_R", "DWI_P"]):
            self.failures.append("dwi_pair_step0_identity")
            return 1

        eval_jobs = []
        for index, group in enumerate(("DWI_J", "DWI_R")):
            lab_dir = self.run_root / "experiments" / group / "attempt-001"
            job = self.add_job(
                f"independent_best_{group}", self.gpus[index],
                self.command("scripts/voxtell_dual/evaluate_group_best.py", "--lab-dir", lab_dir, "--gpu", 0),
                "independent_best_validation", group=group,
                timeout=float(self.config.get("queue", {}).get("cache_timeout_seconds", 21600)),
            )
            eval_jobs.append(job)
            self.launch(job)
        self.wait_for_all()
        if self.stop_requested or any(job.status != "completed" for job in eval_jobs):
            return 130 if self.stop_requested else 1
        p_lab = self.run_root / "experiments" / "DWI_P" / "attempt-001"
        p_eval = self.add_job(
            "independent_best_DWI_P", self.gpus[0],
            self.command("scripts/voxtell_dual/evaluate_group_best.py", "--lab-dir", p_lab, "--gpu", 0),
            "independent_best_validation", group="DWI_P",
            timeout=float(self.config.get("queue", {}).get("cache_timeout_seconds", 21600)),
        )
        if not self.run_one(p_eval):
            return 1
        report = self.add_job(
            "dwi_same_location_report", self.gpus[0],
            self.command("scripts/voxtell_dual/report_pair.py"),
            "report_generation", timeout=3600,
        )
        if not self.run_one(report):
            return 1
        self.save_state()
        return 0

    def run_dwi_round2_protocol(self) -> int:
        """Schedule only DWI_Anchor/DWI_Near under this config's new run root."""
        preflight = self.add_job(
            "dwi_round2_preflight", self.gpus[0],
            self.command("scripts/voxtell_dual/dwi_round2_preflight.py"),
            "cache_preflight", timeout=1800,
        )
        if not self.run_one(preflight):
            self.failures.append("dwi_round2_preflight")
            return 1
        near_cache = Path(self.config["near_weak_cache"]["cache_dir"]).expanduser()
        if not near_cache.is_absolute():
            near_cache = ROOT / near_cache
        near_manifest = near_cache / "manifest.json"
        near_assets = self.add_job(
            "dwi_near_weak_cache", self.gpus[1],
            self.command("scripts/voxtell_dual/dwi_near_assets.py", "--gpu", 0),
            "cache_preflight",
            timeout=float(self.config.get("queue", {}).get("cache_timeout_seconds", 21600)),
        )
        if not self.run_one(near_assets) and near_assets.exit_code != 2:
            self.failures.append("dwi_near_weak_cache")
            return 1
        near_status = None
        if near_manifest.is_file() and not near_manifest.is_symlink():
            near_status = json.loads(near_manifest.read_text(encoding="utf-8")).get("status")
        if near_status not in {"ready", "no_change"}:
            self.failures.append("dwi_near_weak_cache_status_invalid")
            return 1
        if near_status == "no_change":
            print("[DWI_Near] all selected prompt strengths stayed at a_old; duplicate training is skipped.", flush=True)
            groups = ["DWI_Anchor"]
        else:
            groups = ["DWI_Anchor", "DWI_Near"]
        if not self.run_pair_groups(groups, phase="dwi_round2"):
            return 130 if self.stop_requested else 1
        if not self.verify_pair_step0_identity(groups):
            self.failures.append("dwi_round2_step0_identity")
            return 1

        eval_jobs = []
        for index, group in enumerate(groups):
            lab_dir = self.run_root / "experiments" / group / "attempt-001"
            job = self.add_job(
                f"independent_best_{group}", self.gpus[index],
                self.command("scripts/voxtell_dual/evaluate_group_best.py",
                             "--lab-dir", lab_dir, "--gpu", 0),
                "independent_best_validation", group=group,
                timeout=float(self.config.get("queue", {}).get("cache_timeout_seconds", 21600)),
            )
            eval_jobs.append(job)
            self.launch(job)
        self.wait_for_all()
        if self.stop_requested or any(job.status != "completed" for job in eval_jobs):
            return 130 if self.stop_requested else 1

        topk = self.add_job(
            "dwi_p_best_volume_topk", self.gpus[0],
            self.command("scripts/voxtell_dual/dwi_topk_analysis.py", "--gpu", 0),
            "offline_validation_analysis",
            timeout=float(self.config.get("queue", {}).get("cache_timeout_seconds", 21600)),
        )
        if not self.run_one(topk):
            self.failures.append("dwi_p_best_volume_topk")
            return 1
        report = self.add_job(
            "dwi_round2_report", self.gpus[0],
            self.command("scripts/voxtell_dual/report_dwi_round2.py"),
            "report_generation", timeout=3600,
        )
        if not self.run_one(report):
            self.failures.append("dwi_round2_report")
            return 1
        self.save_state()
        return 0

    def run_group_round(self, groups: list[str], target: int):
        pending = [group for group in groups if group not in self.failed_groups]
        retried_groups = set()
        handled_interruptions = set()
        round_jobs = []
        while (pending or self.running) and not self.stop_requested:
            for gpu in self.gpus:
                if gpu in self.running or not pending:
                    continue
                group = pending.pop(0)
                group_path = self.run_root / group
                group_args = ["--group", group]
                if target < int(self.config["experiment"]["max_steps"]):
                    group_args.extend(["--pause-after", target])
                suffix = f"_retry{len(retried_groups)}" if group in retried_groups else ""
                job = self.add_job(f"group_{group}_through_{target}{suffix}", gpu,
                                   self.command("scripts/voxtell_dual/train_group.py", *group_args),
                                   f"training_round_{target}", group=group,
                                   progress_path=group_path / "progress.json")
                round_jobs.append(job)
                self.launch(job)
            self.monitor()
            for job in round_jobs:
                if job.status != "interrupted" or job.name in handled_interruptions or not job.group:
                    continue
                handled_interruptions.add(job.name)
                if job.group not in retried_groups:
                    retried_groups.add(job.group)
                    pending.append(job.group)
                    print(f"[group_{job.group}] resuming once from latest after interruption", flush=True)
                else:
                    self.failed_groups.add(job.group)
                    self.failures.append(job.group)
                    print(f"[group_{job.group}] second interruption in one round; stopping retries", flush=True)
            time.sleep(5)

    def _done_valid(self, group_dir: Path, config_path: Path):
        done = group_dir / "done.json"
        latest = group_dir / "checkpoints/latest.ckpt"
        best = group_dir / "checkpoints/best.ckpt"
        if not done.is_file() or not latest.is_file() or not best.is_file():
            return False
        try:
            marker = json.loads(done.read_text(encoding="utf-8"))
            resolved = json.loads(config_path.read_text(encoding="utf-8")) if config_path.is_file() else {}
            import torch
            payload = torch.load(latest, map_location="cpu", weights_only=False)
            best_payload = torch.load(best, map_location="cpu", weights_only=False)
            return (marker.get("status") == "completed" and
                    marker.get("latest_checkpoint_sha256") == __import__("hashlib").sha256(latest.read_bytes()).hexdigest() and
                    marker.get("best_checkpoint_sha256") == __import__("hashlib").sha256(best.read_bytes()).hexdigest() and
                    marker.get("config_hash") == resolved.get("config_hash") and
                    marker.get("asset_hash") == resolved.get("asset_hash") and
                    payload.get("extra", {}).get("config_hash") == marker.get("config_hash") and
                    payload.get("extra", {}).get("asset_hash") == marker.get("asset_hash") and
                    best_payload.get("config_hash") == marker.get("config_hash") and
                    best_payload.get("asset_hash") == marker.get("asset_hash"))
        except Exception:
            return False

    def run(self):
        if self.args.protocol == "paired":
            return self.run_paired_protocol()
        if self.args.protocol == "dwi_round2":
            return self.run_dwi_round2_protocol()
        preflight = self.add_job("preflight", self.gpus[0],
                                 self.command("scripts/voxtell_dual/preflight.py",
                                              "--gpu0", self.gpus[0], "--gpu1", self.gpus[1]),
                                 "cache_preflight", timeout=1800)
        self.launch(preflight); self.wait_for_all()
        if self.stop_requested:
            print("Queue interrupted during preflight; rerun the same command to resume.", flush=True)
            return 130
        if preflight.status != "completed":
            print("Preflight failed; no training was launched.", flush=True)
            return 1
        self.run_assets_and_training()
        if self.stop_requested:
            for job in list(self.running.values()):
                self.terminate_stalled(job, "scheduler interrupted")
            self.save_state()
            print("Queue interrupted safely. Rerun the same command to resume.", flush=True)
            return 130
        report = self.add_job("build_final_report", self.gpus[0],
                              self.command("scripts/voxtell_dual/report.py"),
                              "report_generation", timeout=3600)
        if self.launch(report):
            self.wait_for_job(report)
            if report.status != "completed": self.failures.append("final_report")
        self.save_state()
        if self.failures:
            print("Queue finished with failed/blocked work: " + ", ".join(dict.fromkeys(self.failures)), flush=True)
            return 1
        print("Queue finished: all scheduled work completed or verified.", flush=True)
        return 0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "configs/voxtell_dual/base.yaml")
    parser.add_argument("--gpu0", type=int, default=int(os.environ.get("VOXTELL_GPU0", "0")))
    parser.add_argument("--gpu1", type=int, default=int(os.environ.get("VOXTELL_GPU1", "1")))
    parser.add_argument("--python", default=None)
    parser.add_argument("--stall-timeout", type=float, default=None)
    parser.add_argument("--protocol", choices=("legacy", "paired", "dwi_round2"), default="legacy")
    args = parser.parse_args()
    return Suite(args).run()


if __name__ == "__main__":
    raise SystemExit(main())
