#!/usr/bin/env python3
"""Summarize the two second-round DWI variants beside immutable J/R/P results."""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
GROUPS_BASE = ("DWI_J", "DWI_R", "DWI_P")
GROUPS_NEW = ("DWI_Anchor", "DWI_Near")


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path: Path) -> list[dict]:
    with path.open("r", newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def mean(rows: list[dict], key: str) -> float | None:
    values = [float(row[key]) for row in rows if row.get(key) not in (None, "")]
    return float(sum(values) / len(values)) if values else None


def count(rows: list[dict], predicate) -> int:
    return sum(int(bool(predicate(row))) for row in rows)


def summarize(rows: list[dict]) -> dict:
    if len(rows) != 44 or len({row.get("case") for row in rows}) != 44:
        raise ValueError("Round-two report requires 44 unique Validation44 cases per group")
    groups = {
        "all": rows,
        "high_quality_23": [row for row in rows if row.get("frozen_quality_group") == "high"],
        "low_quality_21": [row for row in rows if row.get("frozen_quality_group") == "low"],
        "raw_initial_empty_13": [row for row in rows if int(float(row.get("w_initial_empty_prediction", 0))) == 1],
        "raw_initial_zero_hit_19": [row for row in rows if int(float(row.get("w_initial_zero_hit", 0))) == 1],
        "raw_initial_hit_25": [row for row in rows if int(float(row.get("w_initial_hit", 0))) == 1],
    }
    expected_counts = {"high_quality_23": 23, "low_quality_21": 21,
                       "raw_initial_empty_13": 13, "raw_initial_zero_hit_19": 19,
                       "raw_initial_hit_25": 25}
    if any(len(groups[name]) != expected for name, expected in expected_counts.items()):
        raise ValueError("Frozen subgroup counts differ from the original DWI report")
    return {
        name: {"case_count": len(subset), "mean_dice": mean(subset, "dice"),
               "mean_precision": mean(subset, "precision"), "mean_recall": mean(subset, "recall"),
               "tp": int(sum(int(float(row.get("tp", 0))) for row in subset)),
               "fp": int(sum(int(float(row.get("fp", 0))) for row in subset)),
               "fn": int(sum(int(float(row.get("fn", 0))) for row in subset)),
               "hit_cases": count(subset, lambda row: float(row.get("tp", 0)) > 0)}
        for name, subset in groups.items()
    }


def summarize_regions(rows: list[dict]) -> dict:
    result = {}
    for region in ("R_bg", "U", "R_fg"):
        fields = ("new_fp", "eliminated_fp", "recovered_tp", "lost_tp", "net_prediction_delta")
        result[region] = {
            field: int(sum(int(float(row.get(f"region_{region}_{field}", 0))) for row in rows))
            for field in fields
        }
    return result


def paired_delta(candidate: list[dict], reference: list[dict]) -> dict:
    left = {row["case"]: row for row in candidate}
    right = {row["case"]: row for row in reference}
    if set(left) != set(right) or len(left) != 44:
        raise ValueError("Paired Validation44 case IDs differ")
    dice_delta = [float(left[key]["dice"]) - float(right[key]["dice"]) for key in sorted(left)]
    fp_delta = [int(float(left[key]["fp"])) - int(float(right[key]["fp"])) for key in sorted(left)]
    tp_delta = [int(float(left[key]["tp"])) - int(float(right[key]["tp"])) for key in sorted(left)]
    return {
        "mean_dice_delta": float(sum(dice_delta) / len(dice_delta)),
        "case_dice_better": sum(value > 1e-12 for value in dice_delta),
        "case_dice_equal": sum(abs(value) <= 1e-12 for value in dice_delta),
        "case_dice_worse": sum(value < -1e-12 for value in dice_delta),
        "delta_tp": int(sum(tp_delta)), "delta_fp": int(sum(fp_delta)),
        "cases_with_fewer_fp": sum(value < 0 for value in fp_delta),
        "cases_with_more_fp": sum(value > 0 for value in fp_delta),
        "cases_with_lost_tp": sum(value < 0 for value in tp_delta),
        "cases_with_gained_tp": sum(value > 0 for value in tp_delta),
    }


def build_report(config_path: Path) -> dict:
    config_path = Path(config_path).resolve()
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    run_root = Path(config["experiment"]["run_root"]).expanduser()
    if not run_root.is_absolute():
        run_root = ROOT / run_root
    run_root = run_root.resolve()
    baseline_path = Path(config["baseline"]["report"]).expanduser()
    if not baseline_path.is_absolute():
        baseline_path = ROOT / baseline_path
    baseline_path = baseline_path.resolve()
    baseline = read_json(baseline_path)
    baseline_root = Path(baseline["run_root"]).expanduser().resolve()
    pair_cache = Path(config["paired_training"]["cache_dir"]).expanduser()
    if not pair_cache.is_absolute():
        pair_cache = ROOT / pair_cache
    pair_cache = pair_cache.resolve()
    pair_cache_diagnostics = read_json(pair_cache / "diagnostics.json")
    groups = list(GROUPS_BASE)
    near_done = run_root / "experiments/DWI_Near/attempt-001/done.json"
    if near_done.is_file() and not near_done.is_symlink() and read_json(near_done).get("status") == "completed":
        groups.extend(GROUPS_NEW)
    else:
        groups.append("DWI_Anchor")
    metrics, done_records, independent_records = {}, {}, {}
    curves, fixed_local_dice = {}, {}
    variant_training_diagnostics = {}
    for group in groups:
        root = baseline_root if group in GROUPS_BASE else run_root
        lab = root / "experiments" / group / "attempt-001"
        for relative in ("done.json", "independent_validation/best_reload.json",
                         "checkpoints/best.ckpt", "checkpoints/latest.ckpt",
                         "validation/best_reload/metrics_per_case.csv", "fixed_local_dice.json"):
            path = lab / relative
            if path.is_symlink() or not path.is_file():
                raise FileNotFoundError(f"Round-two report input missing or unsafe: {path}")
        done = read_json(lab / "done.json")
        independent = read_json(lab / "independent_validation/best_reload.json")
        if done.get("status") != "completed" or independent.get("status") != "complete":
            raise ValueError(f"Group lacks completed best/latest and independent best reload: {group}")
        rows = read_csv(lab / "validation/best_reload/metrics_per_case.csv")
        if int(independent.get("case_count", 0)) != 44:
            raise ValueError(f"Group independent best was not scored on Validation44: {group}")
        metrics[group] = {"rows": rows, "summary": summarize(rows)}
        done_records[group] = done
        independent_records[group] = independent
        fixed_local_dice[group] = read_json(lab / "fixed_local_dice.json")
        metrics[group]["region_changes"] = summarize_regions(rows)
        curve = []
        for path in sorted((lab / "validation/nodes").glob("step_*.json")):
            node = read_json(path)
            if node.get("status") != "committed":
                continue
            summary = node.get("summary", {})
            curve.append({"step": int(node["step"]), "mean_dice": summary.get("mean_dice"),
                          "mean_precision": summary.get("mean_precision"), "mean_recall": summary.get("mean_recall"),
                          "tp": summary.get("tp"), "fp": summary.get("fp"), "fn": summary.get("fn"),
                          "collapse_stop_evidence": node.get("collapse_stop_evidence")})
        curves[group] = curve
        if group in GROUPS_NEW:
            values = []
            with (lab / "training.jsonl").open("r", encoding="utf-8") as stream:
                for line in stream:
                    item = json.loads(line)
                    auxiliary = item.get("paired_auxiliary")
                    if auxiliary:
                        values.append(auxiliary)
            variant_training_diagnostics[group] = {
                "auxiliary_updates": len(values),
                "mean_loss_rec": (sum(float(row["loss_rec"]) for row in values) / len(values) if values else None),
                "mean_loss_pair_component": (sum(float(row["loss_pair"]) for row in values) / len(values) if values else None),
                "mean_alpha_by_prompt": (sum(sum(map(float, row.get("alpha_by_prompt", []))) /
                                               max(len(row.get("alpha_by_prompt", [])), 1)
                                               for row in values) / len(values) if values else None),
                "mean_margin_by_prompt": (sum(sum(map(float, row.get("margin_by_prompt", []))) /
                                                max(len(row.get("margin_by_prompt", [])), 1)
                                                for row in values) / len(values) if values else None),
            }

    comparisons = {}
    direct_pairs = (
        ("DWI_Anchor_minus_DWI_R", "DWI_Anchor", "DWI_R"),
        ("DWI_P_minus_DWI_Anchor", "DWI_P", "DWI_Anchor"),
    )
    for label, candidate, reference in direct_pairs:
        comparisons[label] = paired_delta(metrics[candidate]["rows"], metrics[reference]["rows"])
    for group in groups:
        if group in GROUPS_BASE:
            continue
        for reference in ("DWI_J", "DWI_P"):
            comparisons[f"{group}_minus_{reference}"] = paired_delta(metrics[group]["rows"], metrics[reference]["rows"])
    candidate_screen = {}
    for group in groups:
        if group in GROUPS_BASE:
            continue
        overall = metrics[group]["summary"]["all"]["mean_dice"]
        low = metrics[group]["summary"]["low_quality_21"]["mean_dice"]
        high = metrics[group]["summary"]["high_quality_23"]["mean_dice"]
        j_overall = metrics["DWI_J"]["summary"]["all"]["mean_dice"]
        j_low = metrics["DWI_J"]["summary"]["low_quality_21"]["mean_dice"]
        j_high = metrics["DWI_J"]["summary"]["high_quality_23"]["mean_dice"]
        candidate_screen[group] = {
            "overall_delta_vs_J": overall - j_overall,
            "low_delta_vs_J": low - j_low,
            "high_delta_vs_J": high - j_high,
            "passes_existing_screen": bool(overall - j_overall >= 0.010 and low > j_low and high - j_high >= -0.005),
            "overall_delta_vs_P_0_389366": overall - 0.389366,
            "low_delta_vs_P_0_255147": low - 0.255147,
            "high_delta_vs_P_0_511914": high - 0.511914,
            "initial_empty_hit_cases": metrics[group]["summary"]["raw_initial_empty_13"]["hit_cases"],
            "initial_empty_hit_denominator": 13,
            "initial_empty_hit_reference_P": metrics["DWI_P"]["summary"]["raw_initial_empty_13"]["hit_cases"],
        }
    topk_path = run_root / "report/p_best_volume_topk.json"
    if topk_path.is_symlink() or not topk_path.is_file():
        raise FileNotFoundError(f"P-best-volume offline top-k output missing: {topk_path}")
    topk = read_json(topk_path)
    near_manifest_path = Path(config["near_weak_cache"]["cache_dir"]).expanduser()
    if not near_manifest_path.is_absolute():
        near_manifest_path = ROOT / near_manifest_path
    near_manifest = (read_json(near_manifest_path / "manifest.json")
                     if (near_manifest_path / "manifest.json").is_file() and
                     not (near_manifest_path / "manifest.json").is_symlink() else None)
    report = {
        "schema": "cue-sfda-dwi-recovery-round2-report-v1", "status": "complete",
        "config": str(config_path), "run_root": str(run_root),
        "baseline_report": str(baseline_path), "baseline_report_sha256": __import__("hashlib").sha256(baseline_path.read_bytes()).hexdigest(),
        "groups": {group: {"done": done_records[group], "independent_best": independent_records[group],
                           "best_subgroups": metrics[group]["summary"], "curve": curves[group],
                           "region_changes": metrics[group]["region_changes"],
                           "fixed_local_dice": fixed_local_dice[group]}
                   for group in groups},
        "comparisons": comparisons, "candidate_screen_vs_J": candidate_screen,
        "paired_cache_diagnostics": {
            "usable_regions": int(pair_cache_diagnostics["usable_regions"]),
            "unique_cases": len({row["case_id"] for row in pair_cache_diagnostics["raw_core_scores"]}),
            "effective_region_prompt_combinations": int(sum(pair_cache_diagnostics["prompt_coverage"].values())),
            "prompt_coverage": pair_cache_diagnostics["prompt_coverage"],
            "manifest_sha256": __import__("hashlib").sha256((pair_cache / "manifest.json").read_bytes()).hexdigest(),
        },
        "near_weak_preflight": (near_manifest or {}).get("summary"),
        "near_weak_status": (near_manifest or {}).get("status"),
        "variant_training_diagnostics": variant_training_diagnostics,
        "p_best_volume_topk": {"path": str(topk_path), "summary": topk.get("summary"),
                               "tie_rule": topk.get("tie_rule"),
                               "valid_space": topk.get("valid_space"),
                               "used_for_training_or_model_selection": False},
        "interpretation": {
            "primary_endpoint": "each group's own best Validation44 macro Dice",
            "screen": "relative to J: overall >= +0.010, low group strictly higher, high group no worse than -0.005",
            "false_positive_and_hit_counts_reported_separately": True,
            "single_seed_equivalence_claim": False,
            "near_attribution": "DWI_Near changes weak image intensity and its paired margin together; not an isolated image-strength effect",
        },
    }
    destination = run_root / "report/dwi_recovery_round2_results.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + f".{__import__('os').getpid()}.writing")
    temporary.write_text(json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n",
                         encoding="utf-8")
    temporary.replace(destination)
    lines = ["# DWI 同位置恢复第二轮", "", "## 各自最佳 Validation44", "",
             "| 组别 | Best step | 宏 Dice | Precision | TP | FP | FN | 初始空预测命中 |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for group in groups:
        row = metrics[group]["summary"]["all"]
        lines.append(f"| {group} | {done_records[group]['best_iteration']} | {row['mean_dice']:.6f} | "
                     f"{row['mean_precision']:.6f} | {row['tp']} | {row['fp']} | {row['fn']} | "
                     f"{metrics[group]['summary']['raw_initial_empty_13']['hit_cases']}/13 |")
    lines += ["", "## 对 J 与 P 的变化", "", "| 组别 | 对 J 整体 Dice 差 | 对 J 低组差 | 对 J 高组差 | 对 P 整体 Dice 差 | 对 P 低组差 | 对 P 高组差 | 通过原筛选 |",
              "|---|---:|---:|---:|---:|---:|---:|---|"]
    for group, row in candidate_screen.items():
        lines.append(f"| {group} | {row['overall_delta_vs_J']:+.6f} | {row['low_delta_vs_J']:+.6f} | "
                     f"{row['high_delta_vs_J']:+.6f} | {row['overall_delta_vs_P_0_389366']:+.6f} | "
                     f"{row['low_delta_vs_P_0_255147']:+.6f} | {row['high_delta_vs_P_0_511914']:+.6f} | "
                     f"{'是' if row['passes_existing_screen'] else '否'} |")
    lines += ["", "TP 和 FP 分开报告；Near 同时调整弱图和配套 margin，不能单独归因于图像强度。单种子结果不作等效性结论。",
              "P 最佳点体积 Top-K 是独立排序分析，不参与训练或选模。"]
    lines += ["", "## 固定病例分组", "",
              "| 组别 | 子组 | 病例数 | 宏 Dice | TP | FP | FN | 命中病例 |",
              "|---|---|---:|---:|---:|---:|---:|---:|"]
    for group in groups:
        for subgroup, summary in metrics[group]["summary"].items():
            lines.append(f"| {group} | {subgroup} | {summary['case_count']} | "
                         f"{summary['mean_dice'] if summary['mean_dice'] is not None else float('nan'):.6f} | "
                         f"{summary['tp']} | {summary['fp']} | {summary['fn']} | {summary['hit_cases']} |")
    lines += ["", "## R_bg / U / R_fg 区域变化", "",
              "| 组别 | 区域 | 新增 FP | 消除 FP | 恢复 TP | 丢失 TP | 预测体积净变化 |",
              "|---|---|---:|---:|---:|---:|---:|"]
    for group in groups:
        for region, values in metrics[group]["region_changes"].items():
            lines.append(f"| {group} | {region} | {values['new_fp']} | {values['eliminated_fp']} | "
                         f"{values['recovered_tp']} | {values['lost_tp']} | {values['net_prediction_delta']} |")
    lines += ["", "## P 最佳点体积 Top-K", "",
              "| 组别 | 宏 Dice | Precision | Recall | TP | FP | FN | 同分病例 |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for group, summary in (topk.get("summary") or {}).items():
        lines.append(f"| {group} | {summary['mean_topk_dice']:.6f} | "
                     f"{summary['mean_topk_precision']:.6f} | {summary['mean_topk_recall']:.6f} | "
                     f"{summary['tp']} | {summary['fp']} | {summary['fn']} | {summary['tie_cases']} |")
    md_path = destination.with_suffix(".md")
    md_tmp = md_path.with_name(md_path.name + f".{__import__('os').getpid()}.writing")
    md_tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    md_tmp.replace(md_path)
    report["markdown_path"] = str(md_path)
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    result = build_report(args.config)
    print(json.dumps({"status": result["status"], "report": str(Path(result["run_root"]) / "report/dwi_recovery_round2_results.json"),
                      "groups": list(result["groups"])}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
