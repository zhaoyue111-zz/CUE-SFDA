#!/usr/bin/env python3
"""Create the DWI J/R/P paired-intervention report from sealed validation nodes."""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
GROUPS = ("DWI_J", "DWI_R", "DWI_P")


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path: Path) -> list[dict]:
    with path.open("r", newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def metric_float(row: dict, key: str) -> float | None:
    try:
        value = float(row[key])
    except (KeyError, TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def group_stats(rows: list[dict]) -> dict:
    if not rows:
        return {"case_count": 0, "mean_dice": None, "hit_cases": 0}
    dice = [value for value in (metric_float(row, "dice") for row in rows) if value is not None]
    return {"case_count": len(rows), "mean_dice": (sum(dice) / len(dice) if dice else None),
            "hit_cases": sum(int(float(row.get("tp", 0))) > 0 for row in rows)}


def pairwise_delta(left: list[dict], right: list[dict]) -> dict:
    by_left = {row["case"]: row for row in left}
    by_right = {row["case"]: row for row in right}
    shared = sorted(set(by_left) & set(by_right))
    deltas = [float(by_left[name]["dice"]) - float(by_right[name]["dice"]) for name in shared]
    return {"case_count": len(shared), "mean_dice_delta": (sum(deltas) / len(deltas) if deltas else None),
            "left_better": sum(value > 1e-12 for value in deltas),
            "equal": sum(abs(value) <= 1e-12 for value in deltas),
            "left_worse": sum(value < -1e-12 for value in deltas)}


def summarize_regions(rows: list[dict]) -> dict:
    result = {}
    for region in ("R_bg", "U", "R_fg"):
        fields = ("new_fp", "eliminated_fp", "recovered_tp", "lost_tp", "net_prediction_delta")
        result[region] = {field: sum(int(float(row.get(f"region_{region}_{field}", 0))) for row in rows)
                          for field in fields}
    return result


def build_report(config_path: Path) -> dict:
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    run_root = Path(config["experiment"]["run_root"]).expanduser()
    if not run_root.is_absolute():
        run_root = ROOT / run_root
    run_root = run_root.resolve()
    outputs = {}
    for group in GROUPS:
        lab = run_root / "experiments" / group / "attempt-001"
        for required in (lab / "done.json", lab / "independent_validation" / "best_reload.json",
                         lab / "checkpoints" / "best.ckpt", lab / "checkpoints" / "latest.ckpt"):
            if required.is_symlink() or not required.is_file():
                raise FileNotFoundError(f"Pair report dependency missing or unsafe: {required}")
        done = read_json(lab / "done.json")
        independent = read_json(lab / "independent_validation" / "best_reload.json")
        if done.get("status") != "completed" or independent.get("status") != "complete":
            raise ValueError(f"Pair group is not complete and independently scored: {group}")
        best_rows = read_csv(lab / "validation" / "best_reload" / "metrics_per_case.csv")
        curve = []
        for node_path in sorted((lab / "validation" / "nodes").glob("step_*.json")):
            node = read_json(node_path)
            summary = node.get("summary", {})
            curve.append({"step": int(node["step"]), "mean_dice": summary.get("mean_dice"),
                          "mean_precision": summary.get("mean_precision"),
                          "mean_recall": summary.get("mean_recall"), "tp": summary.get("tp"),
                          "fp": summary.get("fp"), "fn": summary.get("fn"),
                          "student_parameter_sha256": node.get("student_parameter_sha256"),
                          "fixed_local_dice": node.get("fixed_local_dice"),
                          "collapse_stop_evidence": node.get("collapse_stop_evidence")})
        categories = {
            "all": best_rows,
            "high_quality_23": [row for row in best_rows if row.get("frozen_quality_group") == "high"],
            "low_quality_21": [row for row in best_rows if row.get("frozen_quality_group") == "low"],
            "raw_initial_empty_13": [row for row in best_rows if int(float(row.get("w_initial_empty_prediction", 0))) == 1],
            "raw_initial_zero_hit_19": [row for row in best_rows if int(float(row.get("w_initial_zero_hit", 0))) == 1],
            "raw_initial_hit_25": [row for row in best_rows if int(float(row.get("w_initial_hit", 0))) == 1],
        }
        expected_subgroup_counts = {
            "high_quality_23": 23, "low_quality_21": 21,
            "raw_initial_empty_13": 13, "raw_initial_zero_hit_19": 19,
            "raw_initial_hit_25": 25,
        }
        observed_subgroup_counts = {name: len(categories[name]) for name in expected_subgroup_counts}
        if observed_subgroup_counts != expected_subgroup_counts:
            raise ValueError(f"Frozen Validation44 subgroup counts differ for {group}: {observed_subgroup_counts}")
        outputs[group] = {
            "lab_dir": str(lab), "done": done, "independent_best": independent,
            "curve": curve, "best_case_metrics": best_rows,
            "best_subgroups": {name: group_stats(rows) for name, rows in categories.items()},
            "best_region_changes": summarize_regions(best_rows),
            "volume_matched_raw_topk": read_json(lab / "validation" / "best_reload" / "metrics_summary.json").get("volume_matched_w_topk"),
        }

    comparisons = {
        "R_minus_J": pairwise_delta(outputs["DWI_R"]["best_case_metrics"], outputs["DWI_J"]["best_case_metrics"]),
        "P_minus_R": pairwise_delta(outputs["DWI_P"]["best_case_metrics"], outputs["DWI_R"]["best_case_metrics"]),
    }
    pair_cache = Path(config["paired_training"]["cache_dir"]).expanduser()
    if not pair_cache.is_absolute():
        pair_cache = ROOT / pair_cache
    pair_diagnostics = read_json(pair_cache.resolve() / "diagnostics.json")
    fixed_checks = {group: read_json(run_root / "experiments" / group / "attempt-001" / "fixed_local_dice.json")
                    for group in GROUPS}
    durations = {group: outputs[group]["done"].get("total_elapsed_seconds") for group in GROUPS}
    region_pair_effects = {
        group: {"loss_rec": [], "loss_pair": [], "student_xa_mean_logit": [],
                "student_x0_mean_logit": [], "g_weak_mean": [], "g_control_mean": []}
        for group in GROUPS
    }
    for group in GROUPS:
        path = Path(outputs[group]["lab_dir"]) / "training.jsonl"
        with path.open("r", encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                auxiliary = row.get("paired_auxiliary")
                if not auxiliary:
                    continue
                for key in region_pair_effects[group]:
                    value = auxiliary.get(key)
                    if value is not None:
                        region_pair_effects[group][key].append(float(value))
                raw_s0 = auxiliary.get("raw_s0", [])
                raw_sa = auxiliary.get("raw_sa", [])
                if raw_s0 and raw_sa:
                    region_pair_effects[group]["g_control_mean"].append(
                        float(auxiliary["student_x0_mean_logit"]) - sum(map(float, raw_s0)) / len(raw_s0)
                    )
                    region_pair_effects[group]["g_weak_mean"].append(
                        float(auxiliary["student_xa_mean_logit"]) - sum(map(float, raw_sa)) / len(raw_sa)
                    )

    def subgroup_delta(group: str, category: str) -> float | None:
        candidate = outputs[group]["best_subgroups"][category]["mean_dice"]
        baseline = outputs["DWI_J"]["best_subgroups"][category]["mean_dice"]
        return None if candidate is None or baseline is None else float(candidate) - float(baseline)

    candidate_evaluations = {}
    for group in ("DWI_R", "DWI_P"):
        overall_delta = subgroup_delta(group, "all")
        low_delta = subgroup_delta(group, "low_quality_21")
        high_delta = subgroup_delta(group, "high_quality_23")
        candidate_evaluations[group] = {
            "overall_dice_delta_vs_J": overall_delta,
            "low_quality_dice_delta_vs_J": low_delta,
            "high_quality_dice_delta_vs_J": high_delta,
            "passes_screen": bool(overall_delta is not None and low_delta is not None and high_delta is not None
                                   and overall_delta >= 0.01 and low_delta > 0.0 and high_delta >= -0.005),
        }
    recommended = [group for group in ("DWI_P", "DWI_R") if candidate_evaluations[group]["passes_screen"]]

    report = {
        "schema": "cue-sfda-dwi-same-location-report-v1", "status": "complete",
        "config": str(config_path.resolve()), "run_root": str(run_root),
        "reproduction_entrypoint": (
            "python scripts/voxtell_dual/run_suite.py --config "
            "configs/voxtell_dual/dwi_same_location.yaml --protocol paired --gpu0 0 --gpu1 1"
        ),
        "groups": {group: {key: value for key, value in item.items() if key != "best_case_metrics"}
                   for group, item in outputs.items()},
        "comparisons": comparisons, "pair_cache_diagnostics": pair_diagnostics,
        "fixed_local_dice_per_node": fixed_checks, "pair_training_diagnostics": region_pair_effects,
        "training_seconds": durations,
        "update_count_semantics": (
            "one optimizer update is counted per case iteration after all main windows and at most one paired window; "
            "successful_optimizer_steps is not a patch count; paired_update records preclip gradient norm and parameter delta"
        ),
        "candidate_screen": {
            "R_minus_J_threshold": 0.01,
            "P_minus_R_threshold": 0.01,
            "requires_low_group_improvement": True,
            "maximum_high_group_decline": 0.005,
            "decision_type": "development screening, not a significance test",
            "candidate_evaluations_vs_J": candidate_evaluations,
            "recommended_for_multiseed_replication": recommended,
        },
    }
    report_dir = run_root / "report"
    report_dir.mkdir(parents=True, exist_ok=True)
    report_path = report_dir / "same_location_results.json"
    temporary = report_path.with_name(report_path.name + f".{os.getpid()}.writing")
    temporary.write_text(json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n",
                         encoding="utf-8")
    os.replace(temporary, report_path)
    curve_path = report_dir / "validation_curves.csv"
    curve_rows = []
    for group, item in outputs.items():
        for row in item["curve"]:
            curve_rows.append({"group": group, **row})
    fields = ["group", "step", "mean_dice", "mean_precision", "mean_recall", "tp", "fp", "fn",
              "student_parameter_sha256", "fixed_local_dice", "collapse_stop_evidence"]
    with curve_path.with_name(curve_path.name + f".{os.getpid()}.writing").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in curve_rows:
            row["collapse_stop_evidence"] = json.dumps(row.get("collapse_stop_evidence"), ensure_ascii=False, sort_keys=True)
            row["fixed_local_dice"] = json.dumps(row.get("fixed_local_dice"), ensure_ascii=False, sort_keys=True)
            writer.writerow(row)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(curve_path.with_name(curve_path.name + f".{os.getpid()}.writing"), curve_path)
    lines = ["# 同一位置弱病灶恢复实验", "", "本报告使用固定 Validation44 的完整验证节点；按 J→R→P 顺序判读。", "",
             "## 独立 best 复评", "", "| 组别 | Best step | Dice | Precision | Recall | TP | FP | FN | 更新步 | 停止原因 |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
    for group in GROUPS:
        item = outputs[group]
        best = item["independent_best"]
        lines.append(f"| {group} | {best['best_iteration']} | {best['independent_mean_dice']:.6f} | "
                     f"{best['independent_mean_precision']:.6f} | {best['independent_mean_recall']:.6f} | "
                     f"{best['independent_tp']} | {best['independent_fp']} | {best['independent_fn']} | "
                     f"{item['done']['successful_optimizer_steps']} | {item['done']['stop_reason']} |")
    lines += ["", "## 固定病例分层", "", "| 组别 | 子组 | 病例数 | Dice | 命中病例 |", "|---|---|---:|---:|---:|"]
    for group in GROUPS:
        for category, stat in outputs[group]["best_subgroups"].items():
            value = "n/a" if stat["mean_dice"] is None else f"{stat['mean_dice']:.6f}"
            lines.append(f"| {group} | {category} | {stat['case_count']} | {value} | {stat['hit_cases']} |")
    lines += ["", "## 逐例差值", "", "| 比较 | 平均 Dice 差 | 左侧更好 | 相同 | 左侧更低 |", "|---|---:|---:|---:|---:|"]
    for label, row in comparisons.items():
        lines.append(f"| {label} | {row['mean_dice_delta']:.6f} | {row['left_better']} | {row['equal']} | {row['left_worse']} |")
    lines += ["", "## 多种子复验筛选", "",
              "按相对 J 的宏 Dice、Low 组提升和 High 组最大降幅机械应用预设筛选条件：", "",
              "| 组别 | 总体差值 | Low 差值 | High 差值 | 通过 |", "|---|---:|---:|---:|---|"]
    for group in ("DWI_R", "DWI_P"):
        decision = candidate_evaluations[group]
        lines.append(f"| {group} | {decision['overall_dice_delta_vs_J']:.6f} | "
                     f"{decision['low_quality_dice_delta_vs_J']:.6f} | "
                     f"{decision['high_quality_dice_delta_vs_J']:.6f} | "
                     f"{'是' if decision['passes_screen'] else '否'} |")
    lines.append("建议进入多种子复验：" + ("、".join(recommended) if recommended else "无") + "。")
    lines += ["", "## 区域变化", "", "数值为相对 raw 初始模型的 Validation44 汇总。", ""]
    for group in GROUPS:
        lines.append(f"### {group}")
        for region, values in outputs[group]["best_region_changes"].items():
            lines.append(f"- {region}: 新增 FP {values['new_fp']}，消除 FP {values['eliminated_fp']}，"
                         f"恢复 TP {values['recovered_tp']}，丢失 TP {values['lost_tp']}，"
                         f"预测体积净变化 {values['net_prediction_delta']}。")
    lines += ["", "## 缓存与复现", "",
              "- 复现入口：`python scripts/voxtell_dual/run_suite.py --config configs/voxtell_dual/dwi_same_location.yaml --protocol paired --gpu0 0 --gpu1 1`。",
              f"- 可用配对区域：{pair_diagnostics.get('usable_regions', 0)}；假干预等效比例："
              f"{pair_diagnostics.get('placebo_equivalent_fraction')}。",
              f"- 原始 Top-K 只作同预测体积排序诊断：见 `same_location_results.json`。",
              f"- 训练耗时秒：{json.dumps(durations, ensure_ascii=False, sort_keys=True)}。",
              "- 更新计数按病例迭代：每次迭代聚合主分支窗口和至多一个辅助窗口后统一裁剪；成功更新步不是 patch 数。裁剪前范数与实际参数更新量见训练记录。",
              f"- 验证曲线：`{curve_path}`；固定 Local Dice/Otsu、raw reference 哈希和每节点学生参数哈希均在 JSON/节点记录中。",
              "- 候选判断是研发筛选标准，不是显著性检验。", ""]
    md_path = report_dir / "same_location_results.md"
    temp_md = md_path.with_name(md_path.name + f".{os.getpid()}.writing")
    temp_md.write_text("\n".join(lines), encoding="utf-8")
    os.replace(temp_md, md_path)
    return {"json": str(report_path), "markdown": str(md_path), "curve_csv": str(curve_path)}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "configs/voxtell_dual/dwi_same_location.yaml")
    args = parser.parse_args()
    print(json.dumps(build_report(args.config.resolve()), ensure_ascii=False, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
