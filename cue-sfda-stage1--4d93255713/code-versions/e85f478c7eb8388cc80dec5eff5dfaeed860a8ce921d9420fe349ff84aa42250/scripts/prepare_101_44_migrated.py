#!/usr/bin/env python3
"""Screen legacy positives and prepare fixed-step 101/44 migrated configs/caches."""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import yaml
from cue_sfda.data import load_split
from cue_sfda.engine.p3a_stage2 import prepare_stage2_masks
from cue_sfda.engine.p3a_refreshed_supervision import sha256_file

SUITE = ROOT / "outputs/101_44_fair_rerun"
MIGRATED = SUITE / "migrated_positive"
MIGRATED_CONFIGS = ROOT / "configs/101_44_fair_rerun/migrated"
SOURCE = ROOT / "outputs/hierarchical_dice_self_training"
COMPARISON = ROOT / "analysis/hierarchical_dice_self_training/final_comparison.csv"
QUEUE = ROOT / "analysis/hierarchical_dice_self_training/experiment_queue.json"
ROUTE = ROOT / "analysis/hierarchical_dice_self_training/quality_route_case_names.csv"
BASE_STAGE2 = ROOT / "configs/p3a_stage2_n1.yaml"
BASE_CHECKPOINT = ROOT / "outputs/ema_self_training/P3a/checkpoints/iteration_000300.pt"


def write_yaml(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = yaml.safe_dump(value, sort_keys=False, allow_unicode=True)
    if path.exists():
        existing_text = path.read_text(encoding="utf-8")
        if existing_text == payload:
            return
        existing = yaml.safe_load(existing_text)
        # Permit only this known, additive repair to configs generated before
        # source Dice paths were included; reject every other config drift.
        repaired = dict(existing)
        repaired["foreground_recovery"] = value.get("foreground_recovery")
        if not value.get("foreground_recovery") or repaired != value:
            raise RuntimeError(f"Refusing to overwrite different migrated config: {path}")
        path.write_text(payload, encoding="utf-8")
    else:
        path.write_text(payload, encoding="utf-8")


def generate() -> None:
    MIGRATED.mkdir(parents=True, exist_ok=True)
    MIGRATED_CONFIGS.mkdir(parents=True, exist_ok=True)
    compare = list(csv.DictReader(COMPARISON.open(newline="", encoding="utf-8")))
    scores = {row["task_id"]: float(row["mean_dice_all_cases"]) for row in compare}
    if "E_ref" not in scores:
        raise RuntimeError("E_ref screening row missing from legacy final_comparison.csv")
    ref = scores["E_ref"]
    queue = json.loads(QUEUE.read_text(encoding="utf-8"))
    by_id = {task["task_id"]: task for task in queue["tasks"]}
    selected = {"E0", "E1", "E2", "E3", "S1_E3_H75", "S2_E3_H50", "S3_E1_uniform"}
    descriptions = {
        "E0": "PE 2:8 pixel cache; image-level sampling off (uniform).",
        "E1": "Class-aware Local Dice 1x5, Image:Prompt 2:8; image-level sampling off (uniform).",
        "E2": "PE 2:8 pixel cache plus legacy Image:Prompt 2:8 quality route, High75/Low25.",
        "E3": "Class-aware Local Dice 1x5 plus legacy Image:Prompt 2:8 quality route, High75/Low25.",
        "S1_E3_H75": "E3 to N1 Stage2, High75/Low25; distinct Low FN/FP branch.",
        "S2_E3_H50": "E3 to N1 Stage2, High50/Low50; distinct sampling ablation.",
        "S3_E1_uniform": "E1 to N1 Stage2, uniform sampling.",
    }
    rows = []
    for row in compare:
        key = row["task_id"]
        score = float(row["mean_dice_all_cases"])
        delta = score - ref
        if key == "E_ref":
            disposition, reason = "reference", "Reference row for the prespecified screening rule."
        elif key == "S0_E3":
            disposition, reason = "skip_duplicate", "Same selected E3 checkpoint and same Test44 prediction as E3; S0 best remains its Stage1 start."
        elif key in selected and delta > 0:
            disposition, reason = "rerun_101_44", "Test44 Dice exceeds E_ref; fixed-step migration candidate."
        elif key == "S5_E2_N1_H75":
            disposition, reason = "skip_no_test_result", "No comparable legacy Test44 score; task_old.md says not to run unfinished S5 unless needed for the core claim."
        elif delta <= 0:
            disposition, reason = "skip_below_reference", "Legacy Test44 Dice is not greater than E_ref."
        else:
            disposition, reason = "skip_not_prespecified_candidate", "Outside the prespecified E0-E3/S0-S5 candidate set."
        if key in by_id:
            summ = by_id[key].get("summary", {})
            best = summ.get("best_checkpoint") or ""
            best_iter = summ.get("best_iteration", "")
        else:
            summ = {}; best = ""; best_iter = ""
        rows.append({"experiment": key, "legacy_81_20_44_test_dice": score,
                     "delta_vs_E_ref": delta, "configuration_difference": descriptions.get(key, "See original resolved config and experiment contract."),
                     "legacy_best_checkpoint": best, "legacy_best_iteration": best_iter,
                     "rerun_101_44": disposition, "reason": reason})
    if not any(row["experiment"] == "S5_E2_N1_H75" for row in rows):
        internal = list(csv.DictReader((ROOT / "analysis/hierarchical_dice_self_training/internal_validation_comparison.csv").open(newline="", encoding="utf-8")))
        s5 = next((row for row in internal if row.get("experiment") == "S5_E2_N1_H75"), None)
        if s5:
            rows.append({"experiment": "S5_E2_N1_H75", "legacy_81_20_44_test_dice": "",
                         "delta_vs_E_ref": "", "configuration_difference": "E2 to N1 Stage2, High75/Low25; no Test44 result was produced.",
                         "legacy_best_checkpoint": s5.get("best_checkpoint", ""), "legacy_best_iteration": s5.get("best_iteration", ""),
                         "rerun_101_44": "skip_no_test_result",
                         "reason": "No comparable legacy Test44 score; task_old.md says not to run unfinished S5 unless needed for the core claim."})
    matrix = SUITE / "summary/legacy_candidate_screening.csv"
    matrix.parent.mkdir(parents=True, exist_ok=True)
    with matrix.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)

    # E0-E3 use a shared global iteration 180 and no validation or Test44 selection.
    for name in ("E0", "E1", "E2", "E3"):
        cfg = yaml.safe_load((ROOT / f"configs/hierarchical_dice_self_training/{name}.yaml").read_text(encoding="utf-8"))
        output = MIGRATED / f"{name}_101_44"
        cfg["experiment"]["seed"] = 42
        cfg["experiment"]["output_dir"] = str(output)
        cfg["method"]["iterations"] = 180
        cfg["train"]["validation_every"] = 30
        cfg["train"]["early_stopping_patience"] = 0
        cfg.pop("liver_n1_search", None)
        cfg.pop("liver_n1_protected", None)
        cfg["liver_dice_protocol"] = {"defer_test_until_locked": True, "test_split_size": 44,
                                       "selection_rule": "fixed global iteration 180; Test44 first evaluated after checkpoint lock"}
        cfg["liver_fixed_step_protocol"] = {"enabled": True, "fixed_global_iteration": 180,
                                             "evaluation_every": 30, "test44_deferred": True}
        cfg["foreground_recovery"] = {
            "zero_shot_train_metrics_csv": "outputs/fixed_pairwise_hard_high_only/evaluations/iteration_000000/metrics_per_case.csv",
            "zero_shot_test_metrics_csv": "analysis/hierarchical_dynamic/validation_per_case.csv",
        }
        cfg["study_metadata"] = {"experiment": f"{name}_101_44", "source_experiment": name,
                                 "fixed_global_iteration": 180, "test44_selection": False,
                                 "legacy_candidate_reason": descriptions[name]}
        write_yaml(MIGRATED_CONFIGS / f"{name}_101_44.yaml", cfg)
    plan = {
        "schema": "101-44-migrated-positive-plan-v1", "status": "screened_and_stage1_configs_ready",
        "reference": "E_ref", "reference_legacy_test44_dice": ref,
        "stage1_fixed_global_iteration": 180, "stage2_fixed_global_iteration": 450,
        "test44_used_for_candidate_screening_only": True,
        "candidate_tasks": ["E0", "E1", "E2", "E3", "S1_E3_H75", "S2_E3_H50", "S3_E1_uniform"],
        "stage1_tasks": ["E0", "E1", "E2", "E3"],
        "stage2_tasks": ["S1_E3_H75", "S2_E3_H50", "S3_E1_uniform"],
        "excluded": {"S0_E3": "duplicate selected E3 checkpoint/prediction", "S4_E0_uniform": "not above E_ref",
                      "S_ref_Eref_uniform": "not above E_ref", "S5_E2_N1_H75": "no comparable legacy Test44 result"},
        "screening_csv": str(matrix), "stage1_configs": [str(MIGRATED_CONFIGS / f"{n}_101_44.yaml") for n in ("E0", "E1", "E2", "E3")],
    }
    plan_path = MIGRATED / "migration_plan.json"
    if plan_path.exists() and json.loads(plan_path.read_text()) != plan:
        raise RuntimeError("Existing migration plan differs; inspect before continuing")
    plan_path.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(plan, indent=2))


def prepare_stage2(source_name: str, gpu: int) -> None:
    if source_name not in {"E1", "E3"}:
        raise ValueError("Only E1 and E3 are parents of positive N1 Stage2 candidates")
    train, test = load_split("/data/hilab/datasets/WCH_MRI145/DWI/images", "/data/hilab/datasets/WCH_MRI145/DWI/split.json")
    if len(train) != 101 or len(test) != 44:
        raise RuntimeError(f"Expected Train101/Test44, got {len(train)}/{len(test)}")
    source_out = MIGRATED / f"{source_name}_101_44"
    checkpoint = source_out / "checkpoints/iteration_000180.pt"
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Fixed-step Stage1 checkpoint is not locked: {checkpoint}")
    cfg = yaml.safe_load((MIGRATED_CONFIGS / f"{source_name}_101_44.yaml").read_text(encoding="utf-8"))
    stage2_cfg = yaml.safe_load(BASE_STAGE2.read_text(encoding="utf-8"))
    stage2_cfg["experiment"]["seed"] = 42
    stage2_cfg["experiment"]["gpu_id"] = gpu
    root = source_out / "stage2_shared"
    views_dir = root / "refreshed_views"
    candidates_dir = root / "refreshed_candidates"
    supervision_dir = root / "supervision_cache"
    stage2_cfg["otsu_self_training"]["pixel_pe_cache_dir"] = cfg["otsu_self_training"]["pixel_pe_cache_dir"]
    stage2_cfg["otsu_self_training"]["source_probability_dir"] = cfg["otsu_self_training"]["source_probability_dir"]
    stage2_cfg["p3a_stage2"].update({
        "base_checkpoint": str(checkpoint), "p3a_mask_dir": str(source_out / "fixed_otsu_masks"),
        "supervision_cache_dir": str(supervision_dir), "refreshed_view_cache_dir": str(views_dir),
        "refreshed_candidate_dir": str(candidates_dir), "fixed_partition_csv": str(ROUTE),
        "full_training_iterations": 180, "total_global_iteration": 450, "max_new_iterations": 270,
        "early_stopping": {"patience_evaluations": 0, "min_delta": 0.0, "criterion": "training_loss"},
    })
    stage2_cfg["liver_quality_sampling"] = {"enabled": True, "mode": "uniform", "high_probability": 0.75,
                                             "quality_route_csv": str(ROUTE), "seed": 42}
    # The fixed partition controls descriptive High/Low summaries. Sampling is task-specific below.
    prepare_stage2_masks(stage2_cfg, train, source_out / "fixed_otsu_masks", supervision_dir)
    views_manifest = views_dir / "manifest.json"
    if not views_manifest.is_file():
        command = [sys.executable, str(ROOT / "scripts/prepare_p3a_refreshed_views.py"),
                   "--config", str(BASE_STAGE2), "--checkpoint", str(checkpoint),
                   "--expected-iteration", "180", "--output", str(views_dir), "--gpu-id", str(gpu)]
        subprocess.run(command, cwd=ROOT, check=True)
    manifest = json.loads(views_manifest.read_text())
    if manifest.get("status") != "complete" or manifest.get("expected_train_cases") != 101:
        raise RuntimeError(f"Train101 refreshed views are incomplete: {views_manifest}")
    candidate_manifest = candidates_dir / "manifest.json"
    if not candidate_manifest.is_file():
        command = [sys.executable, str(ROOT / "scripts/prepare_p3a_refreshed_candidates.py"),
                   "--config", str(BASE_STAGE2), "--views", str(views_dir),
                   "--source-mask-dir", str(source_out / "fixed_otsu_masks"), "--output", str(candidates_dir)]
        subprocess.run(command, cwd=ROOT, check=True)
    cmanifest = json.loads(candidate_manifest.read_text())
    if cmanifest.get("status") != "complete" or cmanifest.get("case_count") != 101 or cmanifest.get("views_contract") != manifest.get("contract"):
        raise RuntimeError(f"Train101 N1 candidates are incomplete/mismatched: {candidate_manifest}")
    cache_contract = {"schema": "101-44-migrated-n1-v1", "parent_experiment": source_name,
                      "parent_checkpoint": str(checkpoint), "parent_checkpoint_sha256": sha256_file(checkpoint),
                      "iteration": 180, "pixel_cache": str(Path(cfg["otsu_self_training"]["pixel_pe_cache_dir"]).resolve()),
                      "candidate_fingerprint": cmanifest["fingerprint"], "train_cases": 101, "test_cases": 44,
                      "gt_used_for_training_decisions": False}
    contract_path = root / "cache_contract.json"
    contract_path.parent.mkdir(parents=True, exist_ok=True)
    if contract_path.exists() and json.loads(contract_path.read_text()) != cache_contract:
        raise RuntimeError("Existing migrated N1 cache contract differs")
    contract_path.write_text(json.dumps(cache_contract, indent=2) + "\n")
    for label, mode, highp in (("S1_E3_N1_H75", "quality_guided", 0.75), ("S2_E3_N1_H50", "quality_guided", 0.50)) if source_name == "E3" else (("S3_E1_N1_uniform", "uniform", 0.75),):
        exp_out = MIGRATED / label
        local_cfg = json.loads(json.dumps(stage2_cfg))
        local_cfg["experiment"]["output_dir"] = str(exp_out)
        local_cfg["experiment"]["gpu_id"] = gpu
        local_cfg["liver_quality_sampling"].update({"enabled": True, "mode": mode, "high_probability": highp})
        local_cfg["study_metadata"] = {"experiment": label, "pixel_metric": "inherited from fixed-step parent " + source_name,
                                        "image_level": mode, "fixed_iteration": 450, "legacy_test_selected": False}
        write_yaml(MIGRATED_CONFIGS / f"{label}.yaml", local_cfg)
    print(json.dumps({"status": "ready", "parent": source_name, "base_checkpoint": str(checkpoint),
                      "candidate_fingerprint": cmanifest["fingerprint"], "stage2_configs": [str(p) for p in sorted(MIGRATED_CONFIGS.glob(f"S*_{source_name}*.yaml"))]}, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("generate", "prepare-e1", "prepare-e3"))
    ap.add_argument("--gpu-id", type=int, default=0)
    args = ap.parse_args()
    if args.mode == "generate":
        generate()
    else:
        prepare_stage2("E1" if args.mode == "prepare-e1" else "E3", args.gpu_id)


if __name__ == "__main__":
    main()
