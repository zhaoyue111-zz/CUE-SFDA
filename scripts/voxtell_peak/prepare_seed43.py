#!/usr/bin/env python3
"""Prepare an isolated, label-free historical N1 runner for C0 seed 43."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import tarfile
import tempfile
from pathlib import Path

import yaml

from common import BACKUP, LAB, ROOT, atomic_json, sha256_file

COMMIT = "c1d374c2967da90732daebd75d8c48ceeabaa1f2"
BASE = BACKUP / "outputs/ema_self_training/P3a/checkpoints/iteration_000300.pt"
CANDIDATES = BACKUP / "analysis/p3a_refreshed_candidates"
VIEWS = BACKUP / "analysis/p3a_refreshed_views"
SUPERVISION = BACKUP / "outputs/p3a_stage2_low_confidence/shared_supervision"
P3A_MASKS = BACKUP / "outputs/ema_self_training/P3a/fixed_otsu_masks"
SOURCE = LAB / "provenance/historical_c1d374c2967da90732daebd75d8c48ceeabaa1f2"
RUNTIME = LAB / "provenance/seed43_runtime_source"
CONFIG = ROOT / "configs/voxtell_peak/C0_seed43_N1.yaml"
OUT = LAB / "C0/seed43/train"


def digest_tree(root: Path) -> dict[str, str]:
    return {p.relative_to(root).as_posix(): sha256_file(p) for p in sorted(root.rglob("*.py"))}


def extract_source() -> None:
    SOURCE.mkdir(parents=True, exist_ok=True)
    marker = SOURCE / "ARCHIVE_COMMIT"
    if not marker.exists():
        archive = subprocess.run(
            ["git", "archive", "--format=tar", COMMIT, "src", "scripts/run_p3a_refreshed_supervision.py",
             "configs/101_44_fair_rerun/C0_N1_PE_REPRO.yaml"],
            cwd=ROOT, check=True, capture_output=True,
        ).stdout
        with tempfile.NamedTemporaryFile(dir=SOURCE, suffix=".tar", delete=False) as tmp:
            tmp.write(archive)
            tar_path = Path(tmp.name)
        try:
            with tarfile.open(tar_path) as handle:
                handle.extractall(SOURCE, filter="data")
        finally:
            tar_path.unlink(missing_ok=True)
        marker.write_text(COMMIT + "\n", encoding="utf-8")
    if marker.read_text().strip() != COMMIT:
        raise RuntimeError("Historical source archive has another commit identity")
    if not RUNTIME.exists():
        shutil.copytree(SOURCE / "src", RUNTIME / "src")
        (RUNTIME / "scripts").mkdir(parents=True, exist_ok=True)
        shutil.copy2(SOURCE / "scripts/run_p3a_refreshed_supervision.py", RUNTIME / "scripts/")


def patch_runtime() -> None:
    stage = RUNTIME / "src/cue_sfda/engine/p3a_stage2.py"
    text = stage.read_text(encoding="utf-8")
    old = """def _load_stage2_groups(config, train_cases, test_cases):
    if config.get("liver_dice_protocol", {}).get("defer_test_until_locked", False):"""
    replacement = """def _load_stage2_groups(config, train_cases, test_cases):
    # No historical GT-derived CSVs are read during adaptation.
    return {**{case.name: {\"train\"} for case in train_cases},
            **{case.name: {\"validation\"} for case in test_cases}}
    if config.get("liver_dice_protocol", {}).get("defer_test_until_locked", False):"""
    if old in text:
        text = text.replace(old, replacement, 1)
    if "No historical GT-derived CSVs are read during adaptation." not in text:
        raise RuntimeError("Could not install label-free group metadata guard")
    old = """    def evaluate_node(iteration):
        runtime.embedding = experiment.embedding"""
    replacement = """    def evaluate_node(iteration):
        # Validation44 is scored only by the separate post-seal evaluator.
        logger.info(\"EXTERNAL_VALIDATION_REQUIRED iteration=%d\", iteration)
        return {\"mean_dice\": float(\"nan\")}
        runtime.embedding = experiment.embedding"""
    text = text.replace(old, replacement, 1)
    old = """        if start_iteration != configured_start:
            raise ValueError(f\"Expected base checkpoint iteration {configured_start}, got {start_iteration}\")
        training_rows, summary_rows, case_rows = [], [], []"""
    new = """        if start_iteration != configured_start:
            raise ValueError(f\"Expected base checkpoint iteration {configured_start}, got {start_iteration}\")
        # The common P3a@300 state contains seed-42 sampler/view generators.
        # Keep model/EMA/optimizer/scaler counters, then explicitly start a new
        # Stage2 random stream for the registered seed-43 trajectory.
        seed = int(config[\"experiment\"][\"seed\"])
        experiment.generator.manual_seed(seed)
        experiment.views.generator.manual_seed(seed + 1)
        experiment.views.python_generator.seed(seed + 1)
        experiment.prompt_generator.manual_seed(seed + 2_000_300)
        import random
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        training_rows, summary_rows, case_rows = [], [], []"""
    if old in text:
        text = text.replace(old, new, 1)
    if "registered seed-43 trajectory" not in text:
        raise RuntimeError("Could not reset seed-43 Stage2 sampler and augmentation streams")
    old = """            shutil.copy2(checkpoint_dir / f\"iteration_{iteration:06d}.pt\", checkpoint_dir / \"latest.pt\")"""
    new = """            latest_target = checkpoint_dir / \"latest.pt\"
            latest_temp = latest_target.with_name(f\"{latest_target.name}.{os.getpid()}.writing\")
            shutil.copy2(checkpoint_dir / f\"iteration_{iteration:06d}.pt\", latest_temp)
            with latest_temp.open(\"rb\") as stream:
                os.fsync(stream.fileno())
            latest_payload = torch.load(latest_temp, map_location=\"cpu\", weights_only=False)
            if int(latest_payload.get(\"iteration\", -1)) != iteration or not {\"student_lora_state\", \"teacher_lora_parameters\", \"optimizer_state\", \"scaler_state\", \"rng_state\"}.issubset(latest_payload):
                latest_temp.unlink(missing_ok=True)
                raise IOError(f\"Incomplete latest checkpoint: {latest_temp}\")
            os.replace(latest_temp, latest_target)"""
    if old in text:
        text = text.replace(old, new, 1)
    if "Incomplete latest checkpoint" not in text:
        raise RuntimeError("Could not install validated atomic latest checkpoint copy")
    stage.write_text(text, encoding="utf-8")

    runner = RUNTIME / "scripts/run_p3a_refreshed_supervision.py"
    text = runner.read_text(encoding="utf-8")
    text = text.replace("import argparse,csv,hashlib,json,shutil,sys", "import argparse,csv,hashlib,json,shutil,sys,os")
    start = text.find(" if base_iteration==300:\n")
    end = text.find(" checkpoint_sha=sha256_file(checkpoint)", start)
    if start >= 0 and end > start:
        text = text[:start] + text[end:]
    text = text.replace(
        " prompt_cache=ROOT/\"analysis/p3a_single_augmentation_20261201/benchmark/prompt_cache_fp16\"",
        " prompt_cache=Path(os.environ[\"VOXTELL_PEAK_PROMPT_CACHE\"]).resolve()",
    )
    runner.write_text(text, encoding="utf-8")

    ema = RUNTIME / "src/cue_sfda/engine/ema_self_training.py"
    text = ema.read_text(encoding="utf-8")
    old = """        temporary = path.with_suffix(path.suffix + \".tmp\")
        torch.save(payload, temporary)
        temporary.replace(path)
        return path"""
    new = """        temporary = path.with_name(f\"{path.name}.{os.getpid()}.writing\")
        with temporary.open(\"wb\") as stream:
            torch.save(payload, stream)
            stream.flush()
            os.fsync(stream.fileno())
        checked = torch.load(temporary, map_location=\"cpu\", weights_only=False)
        required = {\"iteration\", \"student_lora_state\", \"teacher_lora_parameters\",\n                    \"optimizer_state\", \"scaler_state\", \"successful_optimizer_steps\",\n                    \"ema_update_count\", \"rng_state\", \"config\"}
        if not required.issubset(checked) or int(checked[\"iteration\"]) != int(iteration):
            temporary.unlink(missing_ok=True)
            raise IOError(f\"Incomplete checkpoint write: {temporary}\")
        os.replace(temporary, path)
        return path"""
    if old in text:
        text = text.replace(old, new, 1)
    if "Incomplete checkpoint write" not in text:
        raise RuntimeError("Atomic checkpoint validation patch was not installed")
    ema.write_text(text, encoding="utf-8")

    cfg = yaml.safe_load((SOURCE / "configs/101_44_fair_rerun/C0_N1_PE_REPRO.yaml").read_text())
    cfg["experiment"]["seed"] = 43
    cfg["experiment"]["gpu_id"] = 0
    cfg["experiment"]["output_dir"] = str(OUT.resolve())
    p3a = cfg["p3a_stage2"]
    p3a["base_checkpoint"] = str(BASE.resolve())
    p3a["refreshed_candidate_dir"] = str(CANDIDATES.resolve())
    p3a["refreshed_view_cache_dir"] = str(VIEWS.resolve())
    p3a["supervision_cache_dir"] = str(SUPERVISION.resolve())
    p3a["p3a_mask_dir"] = str(P3A_MASKS.resolve())
    p3a["total_global_iteration"] = 600
    p3a["full_training_iterations"] = 300
    p3a["max_new_iterations"] = 300
    p3a["fixed_partition_csv"] = str((BACKUP / "outputs/ema_self_training/P3a/evaluation_partition_train101.csv").resolve())
    CONFIG.parent.mkdir(parents=True, exist_ok=True)
    CONFIG.write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")

    if sha256_file(BASE) != "c0a26f046eaaa2a1c9e86e9190c27e9213a7405295245d50851794a46a397f77":
        raise RuntimeError("P3a@300 checkpoint fingerprint mismatch")
    if not (CANDIDATES / "manifest.json").is_file() or not (VIEWS / "manifest.json").is_file():
        raise FileNotFoundError("Historical N1 candidate/view cache is incomplete")
    manifest = {
        "schema": "voxtell-peak-seed43-source-v1", "historical_commit": COMMIT,
        "base_checkpoint": str(BASE.resolve()), "base_checkpoint_sha256": sha256_file(BASE),
        "candidate_manifest_sha256": sha256_file(CANDIDATES / "manifest.json"),
        "views_manifest_sha256": sha256_file(VIEWS / "manifest.json"),
        "supervision_dir": str(SUPERVISION.resolve()), "seed": 43,
        "training_label_access": False, "validation_evaluation": "external post-seal only",
        "historical_source_sha256": digest_tree(SOURCE), "runtime_source_sha256": digest_tree(RUNTIME),
        "config_sha256": sha256_file(CONFIG),
    }
    atomic_json(LAB / "provenance/seed43_source_manifest.json", manifest)


def main() -> int:
    for path in (BASE, CANDIDATES / "manifest.json", VIEWS / "manifest.json", SUPERVISION, P3A_MASKS):
        if not path.exists():
            raise FileNotFoundError(path)
    extract_source()
    patch_runtime()
    print(json.dumps({"source": str(RUNTIME), "config": str(CONFIG), "output": str(OUT)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
