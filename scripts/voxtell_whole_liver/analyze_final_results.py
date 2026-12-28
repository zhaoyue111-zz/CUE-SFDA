#!/usr/bin/env python3
"""Build an auditable whole-liver experiment report and case-level comparisons."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def write_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def f(value: Any) -> float:
    return float(value)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--adaptation-summary", type=Path, required=True)
    parser.add_argument("--output-stem", default="final_whole_liver_report")
    args = parser.parse_args()
    root = args.run_root.resolve()
    report_dir = root / "report"
    adaptation = json.loads(args.adaptation_summary.resolve().read_text(encoding="utf-8"))
    if adaptation.get("status") != "complete":
        raise ValueError("All planned adaptation groups must be complete before final analysis")
    baseline = json.loads((report_dir / "baseline_prompt_sweep.json").read_text(encoding="utf-8"))
    history = json.loads((report_dir / "history_audit.json").read_text(encoding="utf-8"))
    majority = json.loads((root / "experiments/M1_prompt_majority/attempt-001/metrics_summary.json").read_text(encoding="utf-8"))
    for name in ("per_case_all_adaptation_groups.csv", "per_case_best_vs_raw_prompt.csv",
                 f"{args.output_stem}.md", f"{args.output_stem}.json"):
        path = report_dir / name
        if path.exists() or path.is_symlink():
            raise FileExistsError(f"Refusing to overwrite existing result: {path}")

    result_by_group = {row["group"]: row for row in adaptation["groups"]}
    best_group = adaptation["best_group"]
    best_summary = result_by_group[best_group]
    best_lab = Path(best_summary["lab_dir"])
    best_case_path = best_lab / "independent_best" / "metrics_per_case_enriched.csv"
    best_cases = {row["case"]: row for row in read_rows(best_case_path)}

    baseline_by_prompt = {row["prompt"]: row for row in baseline["prompts"]}
    baseline_cases_by_prompt: dict[str, dict[str, dict[str, str]]] = {}
    for row in baseline["prompts"]:
        p = Path(row["lab_dir"]) / "validation" / "metrics_per_case_enriched.csv"
        baseline_cases_by_prompt[row["prompt"]] = {case["case"]: case for case in read_rows(p)}

    per_case_all: list[dict[str, Any]] = []
    for group in adaptation["groups"]:
        lab = Path(group["lab_dir"])
        case_path = lab / "independent_best" / "metrics_per_case_enriched.csv"
        if not case_path.is_file():
            raise FileNotFoundError(f"Missing independent per-case metrics: {case_path}")
        for case in read_rows(case_path):
            per_case_all.append({"group": group["group"], "prompt": group["prompt"],
                                 "best_step": group["best_step"], **case})

    raw_best_prompt = baseline["best_mean_dice_prompt"]
    raw_best_cases = baseline_cases_by_prompt[raw_best_prompt]
    best_prompt_cases = baseline_cases_by_prompt[best_summary["prompt"]]
    case_deltas: list[dict[str, Any]] = []
    for name, pred in best_cases.items():
        raw_same = best_prompt_cases[name]
        raw_top = raw_best_cases[name]
        case_deltas.append({
            "case": name,
            "selected_group": best_group,
            "selected_prompt": best_summary["prompt"],
            "selected_dice": f(pred["dice"]),
            "selected_precision": f(pred["precision"]),
            "selected_recall": f(pred["recall"]),
            "selected_hd95": f(pred["hd95"]),
            "selected_asd": f(pred["asd"]),
            "selected_predicted_to_gt_volume_ratio": f(pred["predicted_to_gt_volume_ratio"]),
            "same_prompt_raw_dice": f(raw_same["dice"]),
            "delta_vs_same_prompt_raw": f(pred["dice"]) - f(raw_same["dice"]),
            "best_raw_prompt": raw_best_prompt,
            "best_raw_prompt_dice": f(raw_top["dice"]),
            "delta_vs_best_raw_prompt": f(pred["dice"]) - f(raw_top["dice"]),
            "selected_prediction_sha256": pred["prediction_sha256"],
        })
    write_rows(report_dir / "per_case_all_adaptation_groups.csv", per_case_all)
    write_rows(report_dir / "per_case_best_vs_raw_prompt.csv", case_deltas)

    table = [
        "# Whole Liver DWI 适配实验报告",
        "",
        "## 协议",
        "",
        "- 数据：WCH_MRI145 DWI；Train101 无标签适配，Validation44 开发与模型选择。",
        "- 标签：`DWI/liver`，前景标签值 1；二分类。未读取 `DWI/labels` 作为 Whole Liver GT。",
        "- 原始初始化：VoxTell 预训练权重 SHA256 `a3b0f825e358690da1f1d99642933133f05d47dc2572821f3b094fb3cc369470`；每组重新从该原始权重初始化。",
        "- 五个获准 prompt 分别评估：liver、whole liver、entire liver、complete liver、hepatic organ。",
        "- 推理：192³ 滑窗，stride ratio 0.5，Gaussian fusion；同一 Validation44 和空间评价口径。",
        "- 种子 42；每 10 步验证；best 按 Validation44 mean foreground Dice 严格改善更新；latest 保留完整恢复状态。",
        "",
        "## Zero-shot prompt sweep",
        "",
        "| Prompt | Mean Dice | Median Dice | mIoU | Precision | Recall | HD95 | ASD | Pred/GT volume |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in baseline["prompts"]:
        table.append("| {prompt} | {mean_dice:.6f} | {median_dice:.6f} | {mean_miou:.6f} | {mean_precision:.6f} | {mean_recall:.6f} | {mean_hd95:.3f} | {mean_asd:.3f} | {mean_predicted_to_gt_volume_ratio:.4f} |".format(**row))
    table.extend([
        "",
        "## 五提示词多数投票",
        "",
        f"固定 3/5 多数投票（不训练、不调投票阈值）得到 Mean Dice {majority['mean_dice']:.6f}、Median Dice {majority['median_dice']:.6f}、mIoU {majority['mean_miou']:.6f}、Precision {majority['mean_precision']:.6f}、Recall {majority['mean_recall']:.6f}、HD95 {majority['mean_hd95']:.3f}、ASD {majority['mean_asd']:.3f}，Pred/GT volume {majority['mean_predicted_to_gt_volume_ratio']:.4f}；空预测 {majority['empty_prediction_cases']} 例。预测和 44 例指标保存在 `{root / 'experiments/M1_prompt_majority/attempt-001'}`。",
        "",
        "## 适配组独立最佳复评",
        "",
        "| 组 | Prompt | LR | Loss | LoRA 范围 | Teacher / anchor | Best step | Latest step | Mean Dice | Median Dice | mIoU | Precision | Recall | HD95 | ASD | Pred/GT volume |",
        "|---|---|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for row in adaptation["groups"]:
        table.append(
            f"| {row['group']} | {row['prompt']} | {f(row['learning_rate']):.1e} | {row['loss']} | {row['lora_scope']} | {row['teacher']} / {row['anchor_alpha']} | {row['best_step']} | {row['latest_step']} | {f(row['best_validation_dice']):.6f} | {f(row['median_dice']):.6f} | {f(row['mean_miou']):.6f} | {f(row['mean_precision']):.6f} | {f(row['mean_recall']):.6f} | {f(row['mean_hd95']):.3f} | {f(row['mean_asd']):.3f} | {f(row['mean_predicted_to_gt_volume_ratio']):.4f} |"
        )
    table.extend(["", "## 最佳组与病例级结果", ""])
    table.append(f"当前最佳适配组为 **{best_group}**，Validation44 mean foreground Dice **{f(best_summary['best_validation_dice']):.6f}**（step {best_summary['best_step']}）。")
    table.append(f"独立复评文件：`{best_case_path}`；best 权重：`{best_summary['lab_dir']}/checkpoints/best.ckpt`；latest 权重：`{best_summary['lab_dir']}/checkpoints/latest.ckpt`。")
    ranked_low = sorted(case_deltas, key=lambda r: f(r["selected_dice"]))[:8]
    ranked_up = sorted(case_deltas, key=lambda r: f(r["delta_vs_best_raw_prompt"]), reverse=True)[:5]
    ranked_down = sorted(case_deltas, key=lambda r: f(r["delta_vs_best_raw_prompt"]))[:5]
    undersegmented = [r for r in case_deltas if f(r["selected_predicted_to_gt_volume_ratio"]) < 0.5]
    oversegmented = [r for r in case_deltas if f(r["selected_predicted_to_gt_volume_ratio"]) > 2.0]
    table.extend(["", "### 最低 Dice 病例", "", "| Case | Dice | Precision | Recall | Pred/GT volume | HD95 | ASD |", "|---|---:|---:|---:|---:|---:|---:|"])
    for r in ranked_low:
        table.append(f"| {r['case']} | {f(r['selected_dice']):.4f} | {f(r['selected_precision']):.4f} | {f(r['selected_recall']):.4f} | {f(r['selected_predicted_to_gt_volume_ratio']):.3f} | {f(r['selected_hd95']):.2f} | {f(r['selected_asd']):.2f} |")
    table.extend(["", f"相对 raw `{raw_best_prompt}`，Dice 提升病例数：{sum(f(r['delta_vs_best_raw_prompt']) > 0 for r in case_deltas)}/{len(case_deltas)}。", f"预测体积明显偏小（Pred/GT <0.5）的病例：{', '.join(r['case'] for r in undersegmented) or '无'}；明显偏大（Pred/GT >2）的病例：{', '.join(r['case'] for r in oversegmented) or '无'}。", "", "前五个病例级提升：" + ", ".join(f"{r['case']} ({f(r['delta_vs_best_raw_prompt']):+.4f})" for r in ranked_up) + ".", "", "前五个病例级回退：" + ", ".join(f"{r['case']} ({f(r['delta_vs_best_raw_prompt']):+.4f})" for r in ranked_down) + ".", "", "完整病例表见 `per_case_best_vs_raw_prompt.csv`；所有适配组病例结果见 `per_case_all_adaptation_groups.csv`。"])
    table.extend([
        "",
        "## 历史复现边界",
        "",
        f"历史 HCC 最佳来源 commit：`{history['best_liver_cancer_source_commit']}`；历史 Liver Cancer Validation44 Dice {history['best_liver_cancer_result']['validation44_foreground_dice']:.6f}。Whole Liver 只复用该版本代码，未用 HCC adapted checkpoint 初始化。",
        f"历史 Whole Liver raw `liver` / `whole liver` / Anchor 0.5 Dice 分别为 {history['historical_whole_liver']['zero_shot_liver_prompt']['mean_dice']:.6f} / {history['historical_whole_liver']['zero_shot_whole_liver_prompt']['mean_dice']:.6f} / {history['historical_whole_liver']['whole_liver_random_walk_anchor_alpha_0_5']['mean_dice']:.6f}。",
        "复现核对：当前 raw `liver`、`whole liver` 分别与历史 0.732767、0.740082 一致；L1 step 0 Dice 为 0.7400816769678937，与 `whole liver` raw 基线 0.7400816769678936 相差约 1.1e-16；L2 step 0 与 `complete liver` raw 基线精确相同。",
        "历史 anchor checkpoint 和 Dynamic-hard prompt cache 已被既有 retention 清理删除；当前 Anchor 组按获准单 prompt 约束重新独立运行，因此不是已删除多 prompt cache 的逐位复现。",
        "",
        "## 训练曲线和审计产物",
        "",
        "每组的训练损失、Dice/BCE 分量、梯度范数、学习率和训练 patch 体积比保存在对应 `train_metrics.csv`；每 10 步 Validation44 指标、TP/FP/FN 和预测体积保存在 `validation_curve.csv`。按步验证 per-case 指标也保留在各组 `validation/step_*` 下。",
        "汇总训练曲线见 `training_curves.png`；最佳组的最低 Dice、最大/最小预测体积比病例原生空间叠图见 `diagnostic_case_overlays.png`（绿线 GT，红线预测；只用于定性检查，不改变评估）。",
        "7 组 best/latest checkpoint 均已加载复核，step、raw 初始化哈希和独立复评一致；校验结果及权重 SHA256 在 `checkpoint_verification.json`。清理审计在 `cleanup_audit.json` 和各 attempt 的 `cleanup.jsonl`，仅清除孤立 `.writing` 临时文件及本轮生成的脚本、稳定源码 `__pycache__`。",
        "启动、缓存竞争和报告写入错误及其修复记录见 `execution_failures.json`；原日志和失败记录均保留。",
        "运行配置与超参数：`configs/voxtell_whole_liver.yaml`；训练入口：`scripts/voxtell_whole_liver/train_adapt.py`；双 GPU 启动脚本：`scripts/voxtell_whole_liver/run_adaptation_parallel.sh`。",
        "",
        "## 结论",
        "",
        f"本轮目标为 Validation44 Foreground Dice > 0.76。当前最佳结果为 {f(best_summary['best_validation_dice']):.6f}；是否达到目标以该值为准。结果仅使用固定 44 例验证集的统一评价，没有修改标签或筛选病例。",
    ])
    md_path = report_dir / f"{args.output_stem}.md"
    md_path.write_text("\n".join(table) + "\n", encoding="utf-8")
    payload = {
        "status": "complete", "best_group": best_group,
        "best_validation_dice": best_summary["best_validation_dice"],
        "target_gt_0_76_reached": f(best_summary["best_validation_dice"]) > 0.76,
        "case_count": len(case_deltas),
        "cases_improved_vs_best_raw_prompt": sum(f(r["delta_vs_best_raw_prompt"]) > 0 for r in case_deltas),
        "mean_delta_vs_best_raw_prompt": sum(f(r["delta_vs_best_raw_prompt"]) for r in case_deltas) / len(case_deltas),
        "five_prompt_majority_vote_mean_dice": majority["mean_dice"],
        "five_prompt_majority_vote_empty_prediction_cases": majority["empty_prediction_cases"],
        "report_markdown": str(md_path),
        "all_adaptation_case_metrics": str(report_dir / "per_case_all_adaptation_groups.csv"),
        "best_case_comparison": str(report_dir / "per_case_best_vs_raw_prompt.csv"),
        "best_checkpoint": best_summary["lab_dir"] + "/checkpoints/best.ckpt",
        "latest_checkpoint": best_summary["lab_dir"] + "/checkpoints/latest.ckpt",
    }
    (report_dir / f"{args.output_stem}.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
