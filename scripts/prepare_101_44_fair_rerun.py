#!/usr/bin/env python3
"""Prepare isolated C0/C1/C1a/C2 configs and label-free C1 caches."""
from __future__ import annotations

import copy
import csv
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import yaml
import numpy as np
from cue_sfda.data import load_split
from cue_sfda.engine.otsu_ema_self_training import build_fixed_otsu_masks
from cue_sfda.engine.p3a_stage2 import prepare_stage2_masks
from cue_sfda.engine.p3a_refreshed_supervision import sha256_file


SUITE = ROOT / "outputs/101_44_fair_rerun"
CONFIGS = ROOT / "configs/101_44_fair_rerun"
BASE_CONFIG = ROOT / "configs/p3a_stage2_n1.yaml"
BASE_CHECKPOINT = ROOT / "outputs/ema_self_training/P3a/checkpoints/iteration_000300.pt"
PE_MASKS = ROOT / "outputs/ema_self_training/P3a/fixed_otsu_masks"
PE_SUPERVISION = ROOT / "outputs/p3a_stage2_low_confidence/shared_supervision"
PE_CANDIDATES = ROOT / "analysis/p3a_refreshed_candidates"
PE_VIEWS = ROOT / "analysis/p3a_refreshed_views"
LOCAL_CACHE = ROOT / "analysis/hierarchical_dice_self_training/pixel_caches/local_selected"
QUALITY_ROUTE = ROOT / "analysis/hierarchical_dice_self_training/quality_route_case_names.csv"


def _write_yaml(path: Path, config: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(config, sort_keys=False, allow_unicode=True), encoding="utf-8")


def _global_pairwise_soft_dice(views: np.ndarray) -> float:
    views = np.asarray(views, dtype=np.float32)
    if views.ndim < 2 or views.shape[0] < 2:
        raise ValueError(f"Expected at least two probability views, got {views.shape}")
    scores = []
    for i in range(views.shape[0]):
        p = views[i].reshape(-1).astype(np.float64, copy=False)
        for j in range(i + 1, views.shape[0]):
            q = views[j].reshape(-1).astype(np.float64, copy=False)
            scores.append((2.0 * np.dot(p, q) + 1e-6) / (np.dot(p, p) + np.dot(q, q) + 1e-6))
    return float(np.mean(scores))


def _build_c2_image_quality_route(cases) -> Path:
    out = SUITE / "summary/c2_image_quality_route_image8_prompt2.csv"
    prob_dir = ROOT / "analysis/hierarchical_uncertainty/stage1_image_level/probabilities"
    rows = []
    for case in cases:
        path = prob_dir / f"{case.name[:-7]}.npz"
        with np.load(path, allow_pickle=False) as z:
            image_views = z["image_views"]
            prompt_views = z["prompt_views"]
            original = np.asarray(z["original"]).squeeze()
        cii = _global_pairwise_soft_dice(image_views)
        cpp = _global_pairwise_soft_dice(prompt_views)
        rows.append({"case_id": case.name, "image_consistency": cii, "prompt_consistency": cpp,
                     "quality_score": 0.8 * cii + 0.2 * cpp,
                     "original_prediction_empty": int(not np.any(original >= 0.5))})
    if len(rows) != 101:
        raise RuntimeError(f"C2 image-level route expected 101 cases, found {len(rows)}")
    ordered = sorted(rows, key=lambda r: (int(r["original_prediction_empty"]), -r["quality_score"], r["case_id"]))
    for rank, row in enumerate(ordered, start=1):
        row["quality_rank"] = rank
        row["assigned_branch"] = "high" if rank <= 59 else "low"
    if sum(int(row["original_prediction_empty"]) for row in ordered) > 42:
        raise RuntimeError("More than 42 empty standard-prompt predictions; cannot force all empty cases to Low with High59/Low42")
    if any(int(row["original_prediction_empty"]) and row["assigned_branch"] != "low" for row in ordered):
        raise RuntimeError("C2 route must force every empty standard-prompt prediction to Low")
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(ordered[0]))
        writer.writeheader(); writer.writerows(ordered)
    if out.exists() and out.read_bytes() != tmp.read_bytes():
        tmp.unlink()
        raise RuntimeError("C2 route already exists but differs; refusing overwrite")
    if out.exists():
        tmp.unlink()
    else:
        tmp.replace(out)
    return out


def main() -> None:
    SUITE.mkdir(parents=True, exist_ok=True)
    CONFIGS.mkdir(parents=True, exist_ok=True)
    summary_dir = SUITE / "summary"
    summary_dir.mkdir(parents=True, exist_ok=True)
    if not BASE_CHECKPOINT.is_file():
        raise FileNotFoundError(BASE_CHECKPOINT)
    train, test = load_split("/data/hilab/datasets/WCH_MRI145/DWI/images", "/data/hilab/datasets/WCH_MRI145/DWI/split.json")
    if len(train) != 101 or len(test) != 44 or {c.name for c in train} & {c.name for c in test}:
        raise RuntimeError(f"Expected disjoint Train101/Test44, got {len(train)}/{len(test)}")
    expected_ids = {c.name[:-7] for c in train}
    for name, directory in (("historical PE", PE_MASKS), ("historical PE supervision", PE_SUPERVISION), ("historical N1 candidates", PE_CANDIDATES), ("P3a refreshed views", PE_VIEWS / "probabilities"), ("Local Dice cache", LOCAL_CACHE)):
        if not directory.is_dir():
            raise FileNotFoundError(f"Missing {name} directory: {directory}")
        files = {p.stem for p in directory.glob("*.npz")}
        if files != expected_ids:
            raise RuntimeError(f"{name} case coverage mismatch: {len(files)}/{len(expected_ids)}")
    if not QUALITY_ROUTE.is_file():
        raise FileNotFoundError(QUALITY_ROUTE)

    base = yaml.safe_load(BASE_CONFIG.read_text(encoding="utf-8"))
    base["experiment"]["seed"] = 42
    base["method"]["iterations"] = 600
    base["train"]["validation_every"] = 30
    base["train"]["save_every"] = 30
    base["train"]["early_stopping_patience"] = 0
    base["p3a_stage2"]["base_checkpoint"] = str(BASE_CHECKPOINT)
    base["p3a_stage2"]["full_training_iterations"] = 300
    base["p3a_stage2"]["total_global_iteration"] = 600
    base["p3a_stage2"]["method"] = "N1"
    base["p3a_stage2"]["low_loss_weight"] = 1.0
    base["liver_101_44_protocol"] = {
        "train_cases": 101,
        "test_cases": 44,
        "source_checkpoint": str(BASE_CHECKPOINT),
        "source_checkpoint_sha256": sha256_file(BASE_CHECKPOINT),
        "common_fixed_iteration": 450,
        "legacy_test_selected": True,
        "selection_note": "Report both fixed iteration 450 and legacy maximum Test44 Dice; the latter is test-selected and not held-out performance.",
    }

    c0 = copy.deepcopy(base)
    c0["experiment"]["output_dir"] = str(SUITE / "C0_N1_PE_REPRO")
    c0["otsu_self_training"]["pixel_pe_cache_dir"] = str(ROOT / "analysis/hierarchical_dynamic/fixed_pixel_uncertainty")
    c0["p3a_stage2"]["p3a_mask_dir"] = str(PE_MASKS)
    c0["p3a_stage2"]["supervision_cache_dir"] = str(PE_SUPERVISION)
    c0["p3a_stage2"]["refreshed_candidate_dir"] = str(PE_CANDIDATES)
    c0["p3a_stage2"]["refreshed_view_cache_dir"] = str(PE_VIEWS)
    c0["study_metadata"] = {"experiment": "C0_N1_PE_REPRO", "pixel_metric": "historical PE (0.5 Image entropy + 0.5 Prompt entropy)", "image_level": "off", "high_branch": "historical N1 reliable-region self-training", "low_branch": "historical N1 directional FN/FP correction"}

    c1 = copy.deepcopy(c0)
    c1["experiment"]["output_dir"] = str(SUITE / "C1_NEW_PIXEL_N1")
    c1["otsu_self_training"]["pixel_pe_cache_dir"] = str(LOCAL_CACHE)
    c1["p3a_stage2"]["p3a_mask_dir"] = str(SUITE / "C1_NEW_PIXEL_N1" / "fixed_otsu_masks")
    c1["p3a_stage2"]["supervision_cache_dir"] = str(SUITE / "C1_NEW_PIXEL_N1" / "supervision_cache")
    c1["p3a_stage2"]["refreshed_candidate_dir"] = str(SUITE / "C1_NEW_PIXEL_N1" / "refreshed_candidates")
    c1["p3a_stage2"]["refreshed_view_cache_dir"] = str(PE_VIEWS)
    c1["study_metadata"] = {"experiment": "C1_NEW_PIXEL_N1", "pixel_metric": "Class-aware Local Dice 1x5; Image:Prompt=2:8", "image_level": "off", "high_branch": "historical N1 reliable-region self-training", "low_branch": "historical N1 directional FN/FP correction"}

    c1a = copy.deepcopy(c1)
    c1a["experiment"]["output_dir"] = str(SUITE / "C1a_NEW_PIXEL_HIGH_ONLY")
    c1a["p3a_stage2"]["supervision_cache_dir"] = str(SUITE / "C1_NEW_PIXEL_N1" / "supervision_cache")
    c1a["p3a_stage2"]["refreshed_candidate_dir"] = str(SUITE / "C1_NEW_PIXEL_N1" / "refreshed_candidates")
    c1a["p3a_stage2"]["low_loss_weight"] = 0.0
    c1a["study_metadata"] = {**c1["study_metadata"], "experiment": "C1a_NEW_PIXEL_HIGH_ONLY", "low_branch": "disabled (low_loss_weight=0)"}

    c2_route = _build_c2_image_quality_route(train)
    c2 = copy.deepcopy(c1)
    c2["experiment"]["output_dir"] = str(SUITE / "C2_NEW_PIXEL_IMAGE_N1")
    c2["liver_quality_sampling"] = {
        "enabled": True,
        "mode": "quality_guided",
        "high_probability": 0.75,
        "quality_route_csv": str(c2_route),
        "seed": 42,
        "image_prompt_ratio": "8:2",
        "route_metric": "Global Pairwise Foreground Soft Dice; Image:Prompt=8:2; empty standard-prompt predictions forced low",
    }
    c2["study_metadata"] = {**c1["study_metadata"], "experiment": "C2_NEW_PIXEL_IMAGE_N1", "image_level": "on; High75/Low25; case quality Image:Prompt=8:2"}

    configs = {
        "C0_N1_PE_REPRO.yaml": c0,
        "C1_NEW_PIXEL_N1.yaml": c1,
        "C1a_NEW_PIXEL_HIGH_ONLY.yaml": c1a,
        "C2_NEW_PIXEL_IMAGE_N1.yaml": c2,
    }
    for filename, cfg in configs.items():
        _write_yaml(CONFIGS / filename, cfg)
    # Immutable preparation marker; the runner validates it before spawning C0/C1.
    prepared = {
        "status": "configs_written",
        "train_cases": len(train),
        "test_cases": len(test),
        "source_checkpoint": str(BASE_CHECKPOINT),
        "source_checkpoint_sha256": sha256_file(BASE_CHECKPOINT),
        "historical_candidate_fingerprint": json.loads((PE_CANDIDATES / "manifest.json").read_text())["fingerprint"],
        "local_cache_contract": json.loads((LOCAL_CACHE / "contract.json").read_text()),
        "c2_image_quality_route": str(c2_route),
        "configs": [str(p) for p in sorted(CONFIGS.glob("*.yaml"))],
    }
    manifest = SUITE / "preparation_manifest.json"
    if manifest.exists() and json.loads(manifest.read_text()).get("source_checkpoint_sha256") != prepared["source_checkpoint_sha256"]:
        raise RuntimeError("Existing 101/44 preparation manifest belongs to a different source checkpoint")
    manifest.write_text(json.dumps(prepared, indent=2) + "\n", encoding="utf-8")

    # Generate C1's fixed Local-Dice Otsu masks, N1 R/U cache and candidates exactly once.
    c1_root = SUITE / "C1_NEW_PIXEL_N1"
    mask_dir = c1_root / "fixed_otsu_masks"
    supervision_dir = c1_root / "supervision_cache"
    candidate_dir = c1_root / "refreshed_candidates"
    candidate_manifest = candidate_dir / "manifest.json"
    if candidate_manifest.is_file():
        old = json.loads(candidate_manifest.read_text())
        if old.get("status") != "complete" or int(old.get("case_count", -1)) != 101:
            raise RuntimeError("Existing C1 candidate cache is incomplete; refusing overwrite")
    else:
        if any(mask_dir.glob("*.npz")) or any(supervision_dir.glob("*.npz")) or any(candidate_dir.glob("*.npz")):
            raise RuntimeError("Found partial C1 caches without complete candidate manifest; inspect before recovery")
        cfg = yaml.safe_load((CONFIGS / "C1_NEW_PIXEL_N1.yaml").read_text())
        cfg["experiment"]["gpu_id"] = 0
        build_fixed_otsu_masks(cfg, train, mask_dir)
        prepare_stage2_masks(cfg, train, mask_dir, supervision_dir)
        cmd = [sys.executable, str(ROOT / "scripts/prepare_p3a_refreshed_candidates.py"), "--config", str(CONFIGS / "C1_NEW_PIXEL_N1.yaml"), "--views", str(PE_VIEWS), "--source-mask-dir", str(mask_dir), "--output", str(candidate_dir)]
        subprocess.run(cmd, cwd=ROOT, check=True)
    # Bind caches explicitly to the Local-Dice cache contract and all Train101 mask hashes.
    c1_contract = {
        "schema": "101-44-c1-local-n1-cache-v1",
        "pixel_metric": "Class-aware Local Dice 1x5; Image:Prompt=2:8",
        "pixel_cache_contract_sha256": sha256_file(LOCAL_CACHE / "contract.json"),
        "source_checkpoint_sha256": sha256_file(BASE_CHECKPOINT),
        "views_contract": json.loads((PE_VIEWS / "manifest.json").read_text())["contract"],
        "candidate_fingerprint": json.loads(candidate_manifest.read_text())["fingerprint"],
        "case_count": 101,
        "gt_used": False,
    }
    # Hash the canonical mask manifest and supervision manifest where available.
    for path in (mask_dir.parent / "otsu_thresholds_and_retention.csv", supervision_dir / "mask_manifest.csv"):
        if not path.is_file():
            raise FileNotFoundError(path)
    c1_contract["mask_manifest_sha256"] = sha256_file(mask_dir.parent / "otsu_thresholds_and_retention.csv")
    c1_contract["supervision_manifest_sha256"] = sha256_file(supervision_dir / "mask_manifest.csv")
    cache_contract_path = c1_root / "local_pixel_n1_contract.json"
    if cache_contract_path.exists() and json.loads(cache_contract_path.read_text()) != c1_contract:
        raise RuntimeError("Existing C1 Local-Dice cache contract differs; refusing overwrite")
    cache_contract_path.write_text(json.dumps(c1_contract, indent=2) + "\n", encoding="utf-8")
    prepared.update({"status": "ready", "c1_cache_contract": str(cache_contract_path), "c1_candidate_fingerprint": c1_contract["candidate_fingerprint"]})
    manifest.write_text(json.dumps(prepared, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(prepared, indent=2))


if __name__ == "__main__":
    main()
