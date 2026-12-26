#!/usr/bin/env python3
"""Synthetic report-generation contract check; creates files only in a temp dir."""
from __future__ import annotations

import csv
import json
import sys
import tempfile
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/voxtell_dual"))

from report_dwi_round2 import build_report  # noqa: E402


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True), encoding="utf-8")


def make_metrics(path: Path, group_index: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["case", "dice", "precision", "recall", "tp", "fp", "fn",
              "frozen_quality_group", "w_initial_empty_prediction", "w_initial_zero_hit", "w_initial_hit"]
    for region in ("R_bg", "U", "R_fg"):
        fields.extend(f"region_{region}_{key}" for key in
                      ("new_fp", "eliminated_fp", "recovered_tp", "lost_tp", "net_prediction_delta"))
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for index in range(44):
            row = {
                "case": f"case-{index:02d}.nii.gz",
                "dice": 0.2 + 0.01 * group_index + index / 10000,
                "precision": 0.3, "recall": 0.4, "tp": 3 + group_index,
                "fp": 5 + group_index, "fn": 7,
                "frozen_quality_group": "high" if index < 23 else "low",
                "w_initial_empty_prediction": int(index < 13),
                "w_initial_zero_hit": int(index < 19), "w_initial_hit": int(index < 25),
            }
            for region in ("R_bg", "U", "R_fg"):
                row.update({
                    f"region_{region}_new_fp": 2 + group_index,
                    f"region_{region}_eliminated_fp": 1,
                    f"region_{region}_recovered_tp": 3,
                    f"region_{region}_lost_tp": 1,
                    f"region_{region}_net_prediction_delta": 4 + group_index,
                })
            writer.writerow(row)


def check() -> dict:
    with tempfile.TemporaryDirectory(prefix="dwi-round2-report-check-") as temporary:
        root = Path(temporary)
        baseline_root = root / "baseline"
        run_root = root / "round2"
        pair_cache = root / "pair_cache"
        near_cache = run_root / "near_cache"
        baseline_path = root / "baseline_report.json"
        write_json(baseline_path, {"run_root": str(baseline_root)})
        write_json(pair_cache / "diagnostics.json", {
            "usable_regions": 24,
            "raw_core_scores": [{"case_id": f"train-{i:02d}.nii.gz"} for i in range(23)],
            "prompt_coverage": {f"region-{i}": (4 if i < 18 else 3) for i in range(24)},
        })
        write_json(pair_cache / "manifest.json", {"schema": "synthetic-pair-cache", "status": "ready"})
        write_json(near_cache / "manifest.json", {"status": "ready", "summary": {"changed_count": 10}})
        groups = ("DWI_J", "DWI_R", "DWI_P", "DWI_Anchor", "DWI_Near")
        for group_index, group in enumerate(groups):
            group_root = baseline_root if group in {"DWI_J", "DWI_R", "DWI_P"} else run_root
            lab = group_root / "experiments" / group / "attempt-001"
            for relative in ("checkpoints/best.ckpt", "checkpoints/latest.ckpt"):
                path = lab / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b"synthetic checkpoint placeholder")
            write_json(lab / "done.json", {
                "status": "completed", "best_iteration": 0,
                "best_checkpoint_sha256": "best", "latest_checkpoint_sha256": "latest",
            })
            write_json(lab / "independent_validation/best_reload.json", {
                "status": "complete", "case_count": 44,
            })
            write_json(lab / "fixed_local_dice.json", {"case_ids": ["case-00.nii.gz"]})
            make_metrics(lab / "validation/best_reload/metrics_per_case.csv", group_index)
            write_json(lab / "validation/nodes/step_0000.json", {
                "step": 0, "status": "committed", "summary": {"mean_dice": 0.2},
            })
            if group in {"DWI_Anchor", "DWI_Near"}:
                with (lab / "training.jsonl").open("w", encoding="utf-8") as stream:
                    stream.write(json.dumps({"paired_auxiliary": {
                        "loss_rec": 0.1, "loss_pair": 0.2,
                        "alpha_by_prompt": [0.4, 0.5], "margin_by_prompt": [0.2, 0.3],
                    }}) + "\n")
        write_json(run_root / "report/p_best_volume_topk.json", {
            "status": "complete", "summary": {
                group: {"mean_topk_dice": 0.2, "mean_topk_precision": 0.3,
                        "mean_topk_recall": 0.4, "tp": 4, "fp": 6, "fn": 7,
                        "tie_cases": 1}
                for group in groups
            },
            "tie_rule": "fixed", "valid_space": "native nonzero crop",
        })
        config_path = root / "config.yaml"
        config_path.write_text(yaml.safe_dump({
            "experiment": {"run_root": str(run_root)},
            "baseline": {"report": str(baseline_path)},
            "paired_training": {"cache_dir": str(pair_cache)},
            "near_weak_cache": {"cache_dir": str(near_cache)},
        }), encoding="utf-8")
        report = build_report(config_path)
        assert report["paired_cache_diagnostics"]["usable_regions"] == 24
        assert report["paired_cache_diagnostics"]["unique_cases"] == 23
        assert report["paired_cache_diagnostics"]["effective_region_prompt_combinations"] == 90
        assert "DWI_Anchor_minus_DWI_R" in report["comparisons"]
        assert "DWI_P_minus_DWI_Anchor" in report["comparisons"]
        assert report["groups"]["DWI_P"]["best_subgroups"]["raw_initial_zero_hit_19"]["case_count"] == 19
        assert report["groups"]["DWI_Anchor"]["region_changes"]["R_bg"]["new_fp"] == 44 * 5
        assert report["variant_training_diagnostics"]["DWI_Near"]["auxiliary_updates"] == 1
        report_path = run_root / "report/dwi_recovery_round2_results.json"
        assert report_path.is_file() and report_path.with_suffix(".md").is_file()
        (run_root / "experiments/DWI_Near/attempt-001/done.json").unlink()
        write_json(near_cache / "manifest.json", {"status": "no_change", "summary": {"changed_count": 0}})
        skipped_report = build_report(config_path)
        assert "DWI_Near" not in skipped_report["groups"]
        assert skipped_report["near_weak_status"] == "no_change"
    return {"synthetic_report_generation": True,
            "separate_pair_and_variant_diagnostics": True,
            "direct_anchor_r_and_p_anchor_comparisons": True,
            "fixed_subgroups_and_region_statistics": True}


if __name__ == "__main__":
    print(json.dumps(check(), sort_keys=True))
