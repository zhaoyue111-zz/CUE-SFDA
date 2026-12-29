#!/usr/bin/env python3
"""LAB_DIR adapter for the historical DWI_P_Split Whole Liver transfer."""
from __future__ import annotations

import csv
import hashlib
import json
import os
import subprocess
import sys
import traceback
from pathlib import Path

import yaml

from scripts.voxtell_whole_liver.checkpoint_contract import checkpoint_paths
from scripts.voxtell_whole_liver.result_contract import numeric_validation_metrics

ROOT = Path(__file__).resolve().parents[2]
METHOD = "whole_liver_dual_lora_transfer"
PROMPTS = ["liver", "whole liver", "complete liver"]
RAW_SHA256 = "a3b0f825e358690da1f1d99642933133f05d47dc2572821f3b094fb3cc369470"


def _lab_dir() -> Path:
    value = os.environ.get("LAB_DIR")
    if not value:
        raise RuntimeError("The scheduler must set LAB_DIR for Whole Liver transfer jobs")
    path = Path(value).expanduser().absolute()
    if path.is_symlink():
        raise ValueError(f"LAB_DIR may not be a symlink: {path}")
    path.mkdir(parents=True, exist_ok=True)
    return path.resolve()


def _job(lab: Path) -> tuple[dict, dict]:
    path = lab / "job.json"
    if path.is_symlink() or not path.is_file():
        raise FileNotFoundError(f"Scheduler job contract is missing or unsafe: {path}")
    job = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(job, dict) or job.get("method") != METHOD:
        raise ValueError(f"job.json does not select {METHOD}")
    params = job.get("params", {})
    if isinstance(params, str):
        params = json.loads(params)
    if not isinstance(params, dict):
        raise ValueError("job.json params must be an object")
    variant = str(job.get("variant", params.get("variant", "")))
    if variant not in {"B0", "B1", "B2", "B3", "B4", "B0_retry1", "B0_retry2", "B0_retry3", "B0_retry4"}:
        raise ValueError(f"Unsupported Whole Liver variant: {variant}")
    if int(job.get("seed", params.get("seed", 42))) != 42:
        raise ValueError("Whole Liver transfer experiments use the fixed seed 42")
    return job, params


def is_job() -> bool:
    value = os.environ.get("LAB_DIR")
    if not value:
        return False
    path = Path(value).expanduser() / "job.json"
    if path.is_symlink() or not path.is_file():
        return False
    try:
        job = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    return isinstance(job, dict) and job.get("method") == METHOD


def _atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{os.getpid()}.writing")
    try:
        with temporary.open("x", encoding="utf-8") as stream:
            json.dump(payload, stream, ensure_ascii=False, sort_keys=True,
                      indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        json.loads(temporary.read_text(encoding="utf-8"))
        os.replace(temporary, path)
    finally:
        if temporary.is_file() and not temporary.is_symlink():
            temporary.unlink()


def _atomic_text(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{os.getpid()}.writing")
    try:
        with temporary.open("x", encoding="utf-8") as stream:
            stream.write(value)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.is_file() and not temporary.is_symlink():
            temporary.unlink()


def _write_task_docs(lab: Path, variant: str) -> None:
    audit = """# Whole Liver migration audit

Historical source inspected: commit `602f2a37908df57f294d883cefe31cd08ddabece`,
`scripts/voxtell_dual/train_group.py`, `src/cue_sfda/engine/local_dice_training.py`,
`src/cue_sfda/modeling/lora.py`, and `configs/voxtell_dual/dwi_dual_lora.yaml`.

| Component | Historical DWI_P_Split | Whole Liver job |
|---|---|---|
| Model | Raw VoxTell, rank-8 LoRA plus separately initialized Recovery LoRA | Same construction; each LAB_DIR verifies the pinned raw VoxTell SHA-256 |
| High/Low routing | Label-free reliability route, Train101 High59/Low42 | Same route builder, regenerated per LAB_DIR from raw Whole Liver predictions |
| Branch update | High uses base; Low uses base and Recovery; paired branch trains Recovery | Same DWI_P_Split branch routing and pair loss |
| Text | Four HCC prompts | Three fixed prompts: `liver`, `whole liver`, `complete liver` |
| Pseudo labels | Raw multi-prompt and multi-view reliability masks; no Train GT | Same label-free builder on Whole Liver prompts; Validation44 GT is only read for evaluation |
| Optimizer/checkpoints | AdamW, clipped gradients, EMA, resumable latest and strict-improvement best | Same trainer and selection rule; validation every 10 iterations and scheduler EarlyStop; canonical best/latest at top-level LAB_DIR |
| Task-specific change | HCC labels/prompts | Explicit `task=liver`, `DWI/liver`, label value 1; fixed cohort/GT preflight |

The old Whole Liver adaptation entry was single-LoRA and did not implement this core.
The job dispatcher now invokes the historical dual-LoRA trainer for B0. B1 adds a
continuous per-voxel Prompt disagreement weight to high and low pseudo-label losses.
B2 independently rebalances reliable foreground/background pseudo-label losses
from detached student/teacher agreement and downweights uncertain voxels. B3
combines both reliability weights, applying Prompt consensus inside the dynamic
foreground/background losses as well as the baseline high and low losses. B4
adds a parameter-free spatial reliability weight from the ten frozen image views
and local neighborhood support; it lowers supervision for unstable boundaries
and isolated pseudo-foreground candidates.
Each execution phase records its status and artifacts below LAB_DIR.
The nested trainer, injected EarlyStop callback, and independent best reload
share this one checkpoint pair. Latest is committed before replacing best;
retry may rebuild a failed best write from latest's committed best state.
Only registered checkpoint temporaries are eligible for top-level cleanup,
after acquiring the exclusive trainer lock; scheduler-owned files are not walked.
The scheduler-facing validation.json contains only finite aggregate numbers.
Split metadata, local artifact paths, and undefined distance metrics remain in
validation_details.json and analysis.json, with all 44 per-case rows retained.

The historical run-specific resolved config, checkpoint, and train/evaluate logs
were not present in the supplied project evidence, so exact runtime-only overrides
cannot be certified from this checkout. The checked-in historical config and code
are the migration reference; this job records its resolved config and identities.
"""
    plan = f"""# Whole Liver experiment plan

- Active group: `{variant}`, seed 42, raw VoxTell initialization.
- Cohort: WCH_MRI145 DWI, Train101 for label-free adaptation and complete Validation44 for selection/replay.
- Prompt order: liver; whole liver; complete liver.
- Budget: at most 600 updates, full Validation44 every 10 updates, with scheduler `EarlyStop`, paired-collapse checks, and an explicit prediction-volume guard.
- B0 is the unmodified DWI_P_Split migration baseline. B1 changes only the continuous Prompt-consensus reliability weighting. B2 changes only dynamic foreground/background reliability weighting and records separate losses and gradients. B3 combines B1 and B2, preserving Prompt reliability weights inside both dynamic class losses. B4 adds only a parameter-free spatial reliability weighting based on frozen multiview stability and local neighborhood support.
- All model, prompt, supervision and pair caches plus logs/checkpoints are scoped below this LAB_DIR.
- B3/B4 remain gated on the paired B1/B2 evidence and are not launched by this job.
"""
    for name, content in (("migration_audit.md", audit), ("experiment_plan.md", plan)):
        path = lab / name
        if path.exists() or path.is_symlink():
            if path.is_symlink() or not path.is_file() or path.read_text(encoding="utf-8") != content:
                raise ValueError(f"Existing task document has a different identity: {path}")
        else:
            _atomic_text(path, content)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _resolved_config(lab: Path, params: dict, variant: str) -> tuple[Path, Path]:
    source = ROOT / "configs/voxtell_whole_liver_dual_lora.yaml"
    config = yaml.safe_load(source.read_text(encoding="utf-8"))
    max_steps = int(params.get("max_steps", 600))
    validation_interval = int(params.get("validation_interval", 10))
    if max_steps <= 0 or validation_interval <= 0:
        raise ValueError("Training budget and validation interval must be positive")
    if max_steps % validation_interval:
        raise ValueError("max_steps must be divisible by validation_interval")
    prompt_set = params.get("prompt_set", PROMPTS)
    if list(prompt_set) != PROMPTS:
        raise ValueError(f"The fixed Whole Liver prompt order must be {PROMPTS}")
    prompt_consensus_expected = variant in {"B1", "B3", "B4"}
    prompt_consensus_reliability = bool(
        params.get("prompt_consensus_reliability", prompt_consensus_expected)
    )
    if prompt_consensus_reliability != prompt_consensus_expected:
        raise ValueError("Only B1, B3 and B4 enable multi-prompt consensus reliability weighting")
    dynamic_class_expected = variant in {"B2", "B3", "B4"}
    dynamic_class_supervision = bool(
        params.get("dynamic_class_supervision", dynamic_class_expected)
    )
    if dynamic_class_supervision != dynamic_class_expected:
        raise ValueError("Only B2, B3 and B4 enable dynamic foreground/background supervision")
    spatial_consistency_expected = variant == "B4"
    spatial_consistency_weighting = bool(
        params.get("spatial_consistency_weighting", spatial_consistency_expected)
    )
    if spatial_consistency_weighting != spatial_consistency_expected:
        raise ValueError("Only B4 enables spatial consistency weighting")

    assets = lab / "assets"
    views = assets / "raw_views"
    supervision = assets / "raw_supervision"
    pairs = assets / "raw_pairs"
    training_root = lab / "training"
    config["experiment"].update({
        "task": "liver", "seed": 42, "run_id": f"whole_liver_{variant.lower()}",
        "run_root": str(training_root),
        "validation_steps": [0, *range(validation_interval, max_steps + 1, validation_interval)],
        "max_steps": max_steps,
    })
    config["prompts"] = {"liver": PROMPTS}
    config["model"]["prompt"] = PROMPTS[0]
    config["data"]["image_dir"] = str(Path(config["data"]["image_dir"]).resolve())
    config["data"]["split_json"] = str(Path(config["data"]["split_json"]).resolve())
    config["data"]["liver_gt_dir"] = str(Path(config["data"]["liver_gt_dir"]).resolve())
    config["evaluation"]["gt_path"] = config["data"]["liver_gt_dir"]
    config["evaluation"]["label_value"] = 1
    config["method"]["reliability_cross_weight"] = 0.0
    config["local_dice"].update({
        "night_variant": "DWI_P_Split",
        "max_iterations": max_steps,
        "evaluation_every": validation_interval,
        "cache_dir": str(supervision / "supervision"),
        "view_cache_dir": str(views / "probabilities"),
        "prompt_cache_dir": str(lab / "prompt_cache"),
        "raw_model_identity": RAW_SHA256,
    })
    config["paired_training"]["cache_dir"] = str(pairs)
    config["assets"].update({
        "raw_supervision_dir": str(supervision),
        "raw_train_views": str(views),
        "raw_train_manifest": str(views / "experiment_manifest.json"),
        "raw_prompt_cache": str(lab / "prompt_seed_cache"),
    })
    config["whole_liver_transfer"].update({
        "variant": variant,
        "checkpoint_dir": str(lab),
        "prompt_consensus_reliability": prompt_consensus_reliability,
        "prompt_consensus_floor": float(params.get("prompt_consensus_floor", 0.15)),
        "dynamic_class_supervision": dynamic_class_supervision,
        "spatial_consistency_weighting": spatial_consistency_weighting,
    })
    config["train"]["learning_rate"] = float(params.get("learning_rate", 1e-5))
    config_path = lab / "resolved_job_config.yaml"
    if config_path.exists() or config_path.is_symlink():
        existing = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        if existing != config:
            raise ValueError("Resolved job config already exists with a different identity")
    else:
        temporary = config_path.with_name(config_path.name + f".{os.getpid()}.writing")
        temporary.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
        os.replace(temporary, config_path)
    training_lab = training_root / "experiments" / "DWI_P_Split" / "attempt-001"
    return config_path, training_lab


def _validate_cohort_and_gt(lab: Path, config_path: Path) -> dict:
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    sys.path.insert(0, str(ROOT / "src"))
    # Frozen scheduler snapshots may omit the tracked cue_sfda.data package.
    # Reuse the existing lightweight compatibility shim before importing
    # baseline_inference, whose evaluation dependency imports that package.
    from scripts.voxtell_single_dice.dispatch import _install_data_compat
    _install_data_compat()
    from cue_sfda.dataset_io import load_split
    from scripts.voxtell_whole_liver.baseline_inference import inventory_validation

    train_cases, validation_cases = load_split(
        config["data"]["image_dir"], config["data"]["split_json"]
    )
    if (len(train_cases), len(validation_cases)) != (101, 44):
        raise ValueError(
            f"Expected fixed Train101/Validation44, got {len(train_cases)}/{len(validation_cases)}"
        )
    train_ids = {case.name for case in train_cases}
    validation_ids = {case.name for case in validation_cases}
    if len(train_ids) != 101 or len(validation_ids) != 44 or train_ids & validation_ids:
        raise ValueError("Train101/Validation44 manifests are duplicated or overlapping")
    records = inventory_validation(
        validation_cases, Path(config["data"]["liver_gt_dir"]).resolve()
    )
    split_path = Path(config["data"]["split_json"])
    job, _ = _job(lab)
    split_sha256 = _sha256(split_path)
    raw_checkpoint = Path(config["model"]["model_dir"]) / "checkpoint_final.pth"
    if raw_checkpoint.is_symlink() or not raw_checkpoint.is_file():
        raise FileNotFoundError(f"Missing or unsafe raw VoxTell checkpoint: {raw_checkpoint}")
    initialization_sha256 = _sha256(raw_checkpoint)
    if split_sha256 != job.get("dataset_split_hash"):
        raise ValueError("Actual Train101/Validation44 manifest differs from job dataset_split_hash")
    if initialization_sha256 != job.get("initialization_hash") or initialization_sha256 != RAW_SHA256:
        raise ValueError("Actual raw VoxTell initialization differs from the pinned job identity")
    payload = {
        "status": "verified", "dataset": "WCH_MRI145", "sequence": "DWI",
        "train_case_count": len(train_cases), "validation_case_count": len(validation_cases),
        "split_sha256": split_sha256, "initialization_sha256": initialization_sha256,
        "gt_path": config["data"]["liver_gt_dir"], "gt_label_value": 1,
        "validation_gt_cases_checked": len(records),
        "validation_gt_label_values": sorted({
            int(value) for record in records for value in record["label_values"]
        }),
        "train_gt_opened": 0,
    }
    _atomic_json(lab / "data_inventory.json", payload)
    if payload["validation_gt_label_values"] != [0, 1]:
        raise ValueError("Validation44 DWI/liver must contain only foreground label 1 and background 0")
    return payload


def _offline_environment(lab: Path) -> dict[str, str]:
    environment = {key: value for key, value in os.environ.items()
                   if not key.lower().endswith("_proxy")}
    environment.update({
        "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
        "HF_DATASETS_OFFLINE": "1", "HF_HUB_DISABLE_TELEMETRY": "1",
        "WANDB_MODE": "disabled", "WANDB_DISABLED": "true", "DO_NOT_TRACK": "1",
        "PYTHONDONTWRITEBYTECODE": "1", "HF_HOME": str(lab / "offline_hf_cache"),
    })
    return environment


def _run_logged(command: list[str], lab: Path, log_name: str) -> None:
    logs = lab / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    log_path = logs / log_name
    with log_path.open("a", encoding="utf-8") as stream:
        stream.write("\n$ " + " ".join(command) + "\n")
        stream.flush()
        environment = _offline_environment(lab)
        # Child interpreters do not inherit the parent's sys.path or aliases.
        # Retain injected scheduler modules (including lab_stop) explicitly.
        import_paths = [str(lab), str(ROOT), str(ROOT / "src"), *sys.path]
        import_paths.extend(environment.get("PYTHONPATH", "").split(os.pathsep))
        environment["PYTHONPATH"] = os.pathsep.join(dict.fromkeys(
            value for value in import_paths if value
        ))
        subprocess.run(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT,
                       check=True, env=environment)


def _train(lab: Path, params: dict, variant: str) -> dict:
    config_path, training_lab = _resolved_config(lab, params, variant)
    _validate_cohort_and_gt(lab, config_path)
    asset_script = str(ROOT / "scripts/voxtell_dual/assets.py")
    _run_logged([
        sys.executable, asset_script, "--config", str(config_path), "--mode", "views",
        "--task", "liver", "--source", "raw", "--subset", "all",
        "--output", str(lab / "assets/raw_views"), "--gpu", "0",
    ], lab, "asset_preparation.log")
    _run_logged([
        sys.executable, asset_script, "--config", str(config_path), "--mode", "finalize",
        "--task", "liver", "--source", "raw", "--subset", "all",
        "--output", str(lab / "assets/raw_views"),
    ], lab, "asset_preparation.log")
    _run_logged([
        sys.executable, asset_script, "--config", str(config_path), "--mode", "assets",
        "--task", "liver", "--source", "raw", "--subset", "all",
        "--view-dir", str(lab / "assets/raw_views"),
        "--output", str(lab / "assets/raw_supervision"),
    ], lab, "asset_preparation.log")
    _run_logged([
        sys.executable, asset_script, "--config", str(config_path), "--mode", "pairs",
        "--task", "liver", "--source", "raw", "--subset", "train",
        "--view-dir", str(lab / "assets/raw_views"),
        "--supervision-dir", str(lab / "assets/raw_supervision"),
        "--output", str(lab / "assets/raw_pairs"), "--gpu", "0",
    ], lab, "asset_preparation.log")
    _run_logged([
        sys.executable, str(ROOT / "scripts/voxtell_dual/train_group.py"),
        "--config", str(config_path), "--group", "DWI_P_Split",
        "--lab-dir", str(training_lab),
    ], lab, "train.log")
    done_path = training_lab / "done.json"
    if done_path.is_symlink() or not done_path.is_file():
        raise FileNotFoundError(f"Training completed without a safe done.json: {done_path}")
    done = json.loads(done_path.read_text(encoding="utf-8"))
    if int(done.get("successful_optimizer_steps", 0)) <= 0:
        raise RuntimeError("Whole Liver formal training completed zero optimizer updates")
    return done


def _read_json(path: Path) -> dict:
    if path.is_symlink() or not path.is_file():
        raise FileNotFoundError(f"Required LAB_DIR result is missing or unsafe: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _actual_config(lab: Path, params: dict, variant: str, resolved: dict | None = None) -> dict:
    """Expose job identity fields at the level expected by the research analyzer."""
    job, _ = _job(lab)
    actual = dict(resolved or {})
    actual.update({
        "method": METHOD, "variant": variant, "seed": 42,
        "dataset_split_hash": job.get("dataset_split_hash"),
        "initialization_hash": job.get("initialization_hash"),
        "learning_rate": float(params.get("learning_rate", 1e-5)),
        "steps": int(params.get("max_steps", 600)),
        "validation_interval": int(params.get("validation_interval", 10)),
        "params": params,
        "execution_environment": {
            "python": sys.version, "executable": sys.executable,
            "conda_env": os.environ.get("CONDA_DEFAULT_ENV"),
            "torch": str(sys.modules["torch"].__version__) if "torch" in sys.modules else None,
            "offline": True,
        },
    })
    # Record the hashes actually verified by execution, when available.
    inventory_path = lab / "data_inventory.json"
    if inventory_path.is_file() and not inventory_path.is_symlink():
        inventory = _read_json(inventory_path)
        actual["dataset_split_hash"] = inventory["split_sha256"]
        if inventory.get("initialization_sha256"):
            actual["initialization_hash"] = inventory["initialization_sha256"]
    return actual


def _write_training_curve(lab: Path, curve: list[dict]) -> None:
    os.environ["MPLCONFIGDIR"] = str(lab / "matplotlib_cache")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(figsize=(7, 4))
    try:
        axes.plot([row["step"] for row in curve], [row["Dice"] for row in curve], marker=".")
        axes.set(xlabel="Iteration", ylabel="Validation44 Mean Foreground Dice")
        axes.grid(alpha=0.25)
        figure.tight_layout()
        target = lab / "training_curves.png"
        temporary = target.with_name(target.name + f".{os.getpid()}.writing")
        try:
            figure.savefig(temporary, format="png", dpi=160)
            os.replace(temporary, target)
        finally:
            if temporary.is_file() and not temporary.is_symlink():
                temporary.unlink()
    finally:
        plt.close(figure)


def _evaluate(lab: Path, params: dict, variant: str) -> dict:
    config_path, training_lab = _resolved_config(lab, params, variant)
    _validate_cohort_and_gt(lab, config_path)
    _run_logged([
        sys.executable, str(ROOT / "scripts/voxtell_dual/evaluate_group_best.py"),
        "--config", str(config_path), "--lab-dir", str(training_lab), "--gpu", "0",
    ], lab, "evaluate.log")
    marker = _read_json(training_lab / "independent_validation/best_reload.json")
    if marker.get("status") != "complete" or int(marker.get("case_count", 0)) != 44:
        raise ValueError("Independent best-checkpoint replay must cover all Validation44 cases")
    summary = _read_json(Path(marker["metrics_summary_path"]))
    per_case_path = Path(marker["metrics_per_case_path"])
    with per_case_path.open("r", encoding="utf-8", newline="") as stream:
        per_case = list(csv.DictReader(stream))
    if len(per_case) != 44:
        raise ValueError(f"Independent per-case table must retain all 44 cases, got {len(per_case)}")
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    latest_path, best_path = checkpoint_paths(config, training_lab)
    done = _read_json(training_lab / "done.json")
    import torch
    if any(path.is_symlink() or not path.is_file() for path in (best_path, latest_path)):
        raise FileNotFoundError("Independent evaluation requires safe best.ckpt and latest.ckpt files")
    best_payload = torch.load(best_path, map_location="cpu", weights_only=False)
    latest_payload = torch.load(latest_path, map_location="cpu", weights_only=False)
    latest_extra = latest_payload.get("extra", {})
    latest_required = {
        "student_lora_state", "student_trainable_state", "teacher_lora_parameters",
        "optimizer_state", "scheduler_state", "scaler_state", "rng_state", "extra",
    }
    if (best_payload.get("kind") != "best_inference_checkpoint" or
            int(best_payload.get("iteration", -1)) != int(marker["best_iteration"]) or
            int(latest_payload.get("iteration", -1)) != int(done["latest_iteration"]) or
            not latest_required.issubset(latest_payload) or
            int(latest_extra.get("best_iteration", -1)) != int(marker["best_iteration"]) or
            not best_payload.get("student_lora_state") or
            not latest_payload.get("student_lora_state") or
            best_path.stat().st_ino == latest_path.stat().st_ino):
        raise ValueError("Checkpoint pair is incomplete, aliased, or inconsistent with Validation44")
    checkpoint_verification = {
        "status": "verified", "best_step": int(best_payload["iteration"]),
        "best_validation_dice": float(best_payload["best_validation_dice"]),
        "best_path": str(best_path), "best_sha256": _sha256(best_path),
        "latest_step": int(latest_payload["iteration"]),
        "latest_path": str(latest_path), "latest_sha256": _sha256(latest_path),
        "latest_has_optimizer_scheduler_rng_ema_state": True,
        "files_are_distinct": True,
        "independent_validation_cases": int(marker["case_count"]),
    }
    _atomic_json(lab / "checkpoint_verification.json", checkpoint_verification)
    nodes_dir = training_lab / "validation/nodes"
    curve = []
    for path in sorted(nodes_dir.glob("step_*.json")):
        record = _read_json(path)
        if record.get("status") == "committed":
            curve.append({"step": int(record["step"]), "Dice": float(record["mean_dice"])})
    validation = {
        "split": "WCH_MRI145 DWI Validation44",
        "case_count": 44,
        "metric": "Dice", "metric_description": "Mean Foreground Dice",
        "Dice": float(marker["independent_mean_dice"]),
        "best_validation_dice": float(marker["independent_mean_dice"]),
        "median_dice": summary.get("median_dice"),
        "mIoU": summary.get("mean_miou"),
        "precision": marker.get("independent_mean_precision"),
        "recall": marker.get("independent_mean_recall"),
        "hd95": summary.get("mean_hd95"),
        "asd": summary.get("mean_asd"),
        "predicted_to_gt_volume_ratio": summary.get("mean_predicted_to_gt_volume_ratio"),
        "pooled_predicted_to_gt_volume_ratio": summary.get("pooled_predicted_to_gt_volume_ratio"),
        "tp": marker.get("independent_tp"), "fp": marker.get("independent_fp"),
        "fn": marker.get("independent_fn"),
        "empty_prediction_cases": summary.get("empty_prediction_cases"),
        "predicted_voxels": summary.get("predicted_voxels"),
        "ground_truth_voxels": summary.get("ground_truth_voxels"),
        "case_metrics_path": str(per_case_path),
    }
    _atomic_json(lab / "validation_details.json", validation)
    _atomic_json(lab / "validation.json", numeric_validation_metrics(validation))
    training_records = []
    training_log = training_lab / "training.jsonl"
    if training_log.is_file() and not training_log.is_symlink():
        with training_log.open("r", encoding="utf-8") as stream:
            training_records = [json.loads(line) for line in stream if line.strip()]
    route_path = lab / "assets/raw_supervision/case_route.csv"
    with route_path.open("r", encoding="utf-8", newline="") as stream:
        routes = list(csv.DictReader(stream))
    train_routes = [row for row in routes if row.get("split") == "train"]
    validation_routes = {
        row.get("case_id"): row.get("assigned_branch")
        for row in routes if row.get("split") == "validation"
    }
    branch_counts = {
        branch: sum(row.get("assigned_branch") == branch for row in train_routes)
        for branch in ("high", "low")
    }
    validation_by_branch = {branch: [] for branch in ("high", "low")}
    for row in per_case:
        case_id = row.get("case_id", row.get("case", ""))
        branch = validation_routes.get(case_id)
        if branch in validation_by_branch and row.get("dice") not in (None, ""):
            validation_by_branch[branch].append(float(row["dice"]))
    sampled_counts = {
        branch: sum(row.get("sampling_branch") == branch for row in training_records)
        for branch in ("high", "low")
    }
    gradient_values = {branch: [] for branch in ("base", "recovery")}
    for row in training_records:
        for branch, value in (row.get("base_recovery_gradient_norms") or {}).items():
            if branch in gradient_values and value is not None:
                gradient_values[branch].append(float(value))
    reliability_rows = [row.get("prompt_consensus_reliability", {}) for row in training_records]
    dynamic_rows = [row.get("dynamic_foreground_background", {}) for row in training_records]
    spatial_rows = [row.get("spatial_consistency", {}) for row in training_records]
    def finite_mean(values):
        values = [float(value) for value in values if value is not None]
        return sum(values) / len(values) if values else None

    analysis = {
        "actual_config": _actual_config(
            lab, params, variant, _read_json(training_lab / "resolved_config.json")
        ),
        "curve": curve,
        "validation": validation,
        "checkpoints": [
            {"path": str(best_path), "sha256": _sha256(best_path)},
            {"path": str(latest_path), "sha256": _sha256(latest_path)},
        ],
        "checkpoint_verification": checkpoint_verification,
        "sample_metrics": per_case,
        "actual_budget": {
            "max_steps": int(params.get("max_steps", 600)),
            "completed_iterations": int(done.get("step", 0)),
            "optimizer_steps": int(done.get("successful_optimizer_steps", 0)),
            "successful_optimizer_steps": int(done.get("successful_optimizer_steps", 0)),
            "attempted_case_iterations": int(done.get("attempted_case_iterations", 0)),
            "best_iteration": int(done.get("best_iteration", 0)),
        },
        "diagnostics": {
            "stop_reason": done.get("stop_reason"),
            "high_low_route_counts": branch_counts,
            "validation_branch_dice": {
                branch: {"case_count": len(values), "mean_dice": finite_mean(values)}
                for branch, values in validation_by_branch.items()
            },
            "sampled_branch_iterations": sampled_counts,
            "branch_gradient_norm_means": {
                branch: finite_mean(values) for branch, values in gradient_values.items()
            },
            "reliable_foreground_voxels": sum(
                int(row.get("reliable_fg_supervision_voxels", 0)) for row in training_records
            ),
            "reliable_background_voxels": sum(
                int(row.get("reliable_bg_supervision_voxels", 0)) for row in training_records
            ),
            "prompt_consensus_mean_weight": finite_mean(
                row.get("mean_weight") for row in reliability_rows
            ),
            "prompt_consensus_mean_high_loss_scale": finite_mean(
                row.get("mean_high_loss_scale") for row in reliability_rows
            ),
            "prompt_consensus_mean_low_loss_scale": finite_mean(
                row.get("mean_low_loss_scale") for row in reliability_rows
            ),
            "training_diagnostics_path": str(training_log),
            "paired_cache_manifest": str(lab / "assets/raw_pairs/manifest.json"),
            "prompt_consensus_reliability": bool(
                _read_json(training_lab / "resolved_config.json")
                .get("whole_liver_transfer", {}).get("prompt_consensus_reliability", False)
            ),
            "dynamic_foreground_background": {
                "enabled": bool(
                    _read_json(training_lab / "resolved_config.json")
                    .get("whole_liver_transfer", {}).get("dynamic_class_supervision", False)
                ),
                "mean_foreground_weight": finite_mean(
                    row.get("mean_foreground_weight") for row in dynamic_rows
                ),
                "mean_background_weight": finite_mean(
                    row.get("mean_background_weight") for row in dynamic_rows
                ),
                "mean_foreground_agreement": finite_mean(
                    row.get("mean_foreground_agreement") for row in dynamic_rows
                ),
                "mean_background_agreement": finite_mean(
                    row.get("mean_background_agreement") for row in dynamic_rows
                ),
                "mean_foreground_gradient_norm_rms": finite_mean(
                    row.get("foreground_gradient_norm_rms") for row in dynamic_rows
                ),
                "mean_background_gradient_norm_rms": finite_mean(
                    row.get("background_gradient_norm_rms") for row in dynamic_rows
                ),
                "directional_loss_sums": {
                    key: sum(float((row.get("directional_loss_sums") or {}).get(key, 0.0))
                             for row in dynamic_rows)
                    for key in ("high_foreground", "high_background", "low_fn", "low_fp")
                },
                "reliable_foreground_voxels": sum(
                    int(row.get("reliable_foreground_voxels", 0)) for row in dynamic_rows
                ),
                "reliable_background_voxels": sum(
                    int(row.get("reliable_background_voxels", 0)) for row in dynamic_rows
                ),
                "training_records": sum(bool(row.get("enabled")) for row in dynamic_rows),
            },
            "spatial_consistency": {
                "enabled": bool(
                    _read_json(training_lab / "resolved_config.json")
                    .get("whole_liver_transfer", {}).get("spatial_consistency_weighting", False)
                ),
                "mean_weight": finite_mean(
                    row.get("mean_weight") for row in spatial_rows
                ),
                "unstable_voxel_fraction": finite_mean(
                    row.get("unstable_voxel_fraction") for row in spatial_rows
                ),
                "training_records": sum(bool(row.get("enabled")) for row in spatial_rows),
            },
        },
    }
    _atomic_json(lab / "analysis.json", analysis)
    _write_training_curve(lab, curve)
    return analysis


def run(phase: str) -> None:
    lab = _lab_dir()
    job, params = _job(lab)
    variant = str(job.get("variant", params.get("variant", "")))
    try:
        _write_task_docs(lab, variant)
        if phase == "train":
            result = _train(lab, params, variant)
            print(json.dumps({"status": "completed", "variant": variant,
                              "best_validation_dice": result.get("best_validation_dice"),
                              "successful_optimizer_steps": result.get("successful_optimizer_steps")},
                             sort_keys=True))
        elif phase == "evaluate":
            result = _evaluate(lab, params, variant)
            print(json.dumps({"status": "completed", "variant": variant,
                              "best_validation_dice": result["validation"]["best_validation_dice"]},
                             sort_keys=True))
        else:
            raise ValueError(f"Unknown task phase: {phase}")
    except BaseException as error:
        failure_path = lab / "execution_failures.json"
        previous_failures = []
        if failure_path.is_file() and not failure_path.is_symlink():
            try:
                previous_failures = json.loads(failure_path.read_text(encoding="utf-8")).get("failures", [])
            except (OSError, json.JSONDecodeError, AttributeError):
                previous_failures = [{"status": "unreadable_previous_failure_record"}]
        previous_failures.append({
            "phase": phase, "variant": variant,
            "returncode": (int(error.returncode)
                           if isinstance(error, subprocess.CalledProcessError) else None),
            "error": f"{type(error).__name__}: {error}",
            "traceback": traceback.format_exc(),
        })
        _atomic_json(failure_path, {"status": "failed", "failures": previous_failures})
        _atomic_json(lab / "analysis.json", {
            "actual_config": _actual_config(lab, params, variant),
            "curve": [], "validation": {}, "checkpoints": [], "sample_metrics": [],
            "actual_budget": {},
            "diagnostics": {"status": "failed", "error": f"{type(error).__name__}: {error}",
                            "traceback": traceback.format_exc()},
        })
        raise
