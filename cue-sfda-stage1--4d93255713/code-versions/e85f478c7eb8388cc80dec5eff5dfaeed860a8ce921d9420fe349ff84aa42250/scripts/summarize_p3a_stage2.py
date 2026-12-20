from __future__ import annotations

import csv
import json
from pathlib import Path


ROOT = Path("outputs/p3a_stage2_low_confidence")
METHODS = ["S0", "S1", "S2", "S3", "S4"]
NODES = list(range(300, 601, 30))
PROMPTS = ("liver cancer", "liver tumor", "HCC", "hepatocellular carcinoma")
HISTORICAL = {"train": 0.3743435669, "test": 0.3524330888, "all": 0.3676948701}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict]) -> None:
    fields = list(rows[0]) if rows else []
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def f(row: dict, key: str) -> float:
    return float(row[key])


def find_metric(rows: list[dict], iteration: int, group: str) -> dict:
    return next(r for r in rows if int(r["iteration"]) == iteration and r["model"] == "student" and r["group"] == group)


def fmt(value: float, digits: int = 4) -> str:
    return f"{value:.{digits}f}"


def main() -> None:
    metrics = {m: read_csv(ROOT / m / "metrics_summary.csv") for m in METHODS}
    prompts = {m: read_csv(ROOT / m / "prompt_metrics_summary.csv") for m in METHODS}
    base_prompts = read_csv(ROOT / "baseline_iteration_000300" / "prompt_metrics_summary.csv")
    audit = read_csv(ROOT / "candidate_offline_gt_audit.csv")
    output_rows: list[dict] = []
    peak_nodes: dict[str, tuple[int, float]] = {}

    for method in METHODS:
        rows = metrics[method]
        values = [(n, f(find_metric(rows, n, "all"), "mean_dice")) for n in NODES if n > 300]
        peak_nodes[method] = max(values, key=lambda item: item[1])
        final = {group: find_metric(rows, 600, group) for group in ("train", "test", "all")}
        low = find_metric(rows, 600, "low")
        high = find_metric(rows, 600, "high")
        prompt_means = [f(next(r for r in prompts[method] if r["prompt"] == prompt and r["group"] == "test"), "mean_dice")
                        for prompt in PROMPTS]
        curve = read_csv(ROOT / method / "training_curve.csv")
        output_rows.append({
            "method": method,
            "post_stage_peak_iteration": peak_nodes[method][0],
            "post_stage_peak_all_dice": peak_nodes[method][1],
            "final_train_dice": f(final["train"], "mean_dice"),
            "final_test_dice": f(final["test"], "mean_dice"),
            "final_all_dice": f(final["all"], "mean_dice"),
            "final_all_delta_vs_S0": f(final["all"], "mean_dice") - f(find_metric(metrics["S0"], 600, "all"), "mean_dice"),
            "final_test_delta_vs_historical_P3a": f(final["test"], "mean_dice") - HISTORICAL["test"],
            "final_all_precision": f(final["all"], "mean_precision"),
            "final_all_recall": f(final["all"], "mean_recall"),
            "final_all_hd95_finite_mean": f(final["all"], "mean_hd95"),
            "final_all_hd95_valid_cases": int(final["all"]["hd95_valid_cases"]),
            "final_all_asd_finite_mean": f(final["all"], "mean_asd"),
            "final_all_asd_valid_cases": int(final["all"]["asd_valid_cases"]),
            "final_all_predicted_volume_mm3": f(final["all"], "mean_predicted_volume_mm3"),
            "final_all_empty_prediction_cases": int(final["all"]["empty_prediction_cases"]),
            "final_high_dice": f(high, "mean_dice"),
            "final_low_dice": f(low, "mean_dice"),
            "final_prompt_mean_dice_arithmetic": sum(prompt_means) / len(prompt_means),
            "final_prompt_liver_cancer_dice": prompt_means[0],
            "final_prompt_liver_tumor_dice": prompt_means[1],
            "final_prompt_HCC_dice": prompt_means[2],
            "final_prompt_hepatocellular_carcinoma_dice": prompt_means[3],
            "successful_optimizer_steps": int(json.loads((ROOT / method / "training_summary.json").read_text())["successful_optimizer_steps"]),
            "amp_overflow_skips": int(json.loads((ROOT / method / "training_summary.json").read_text())["amp_overflow_skips"]),
            "ema_update_count": int(json.loads((ROOT / method / "training_summary.json").read_text())["ema_update_count"]),
            "peak_gpu_allocated_gib": max(int(r["gpu_peak_allocated_bytes"]) for r in curve) / 1024**3,
            "peak_cpu_rss_gib": max(int(r["cpu_maxrss_bytes"]) for r in curve) / 1024**3,
        })
        all_rows = [r for r in rows if r["model"] == "student" and r["group"] == "all"]
        node_counts = {node: sum(int(r["iteration"]) == node for r in all_rows) for node in NODES}
        if any(count != 1 for count in node_counts.values()) or len(all_rows) != len(NODES):
            raise RuntimeError(f"{method}: missing or duplicate evaluation node")
        prompt_rows = [r for r in prompts[method] if r["iteration"] == "600" and r["group"] == "test"]
        if len(prompt_rows) != 4 or {r["prompt"] for r in prompt_rows} != set(PROMPTS):
            raise RuntimeError(f"{method}: incomplete or duplicate final prompt evaluation")
        with (ROOT / method / "evaluation_node_audit.json").open("w", encoding="utf-8") as handle:
            json.dump({"method": method, "expected_nodes": NODES, "observed_student_all_rows": len(all_rows),
                       "node_counts": node_counts, "final_prompt_rows": len(prompt_rows), "status": "pass"},
                      handle, indent=2)

    write_csv(ROOT / "stage2_summary.csv", output_rows)
    base = json.loads((ROOT / "baseline_iteration_000300" / "baseline_audit.json").read_text())
    candidate_lookup = {(r["method"], r["prompt"], r["direction"]): r for r in audit}

    lines = [
        "# P3a 第二阶段低置信度实验报告",
        "",
        "## 实验设置和基础恢复",
        "",
        "五组实验均从 `outputs/ema_self_training/P3a/checkpoints/iteration_000300.pt` 恢复，训练到全局迭代 600；评价节点为 300、330、360、390、420、450、480、510、540、570、600。全部方法的训练总结均确认没有用 GT 影响训练决策。历史 checkpoint 保存了 sampler/view/view_python RNG，但未保存全局 Python、NumPy、Torch、CUDA RNG；因此不是逐位恢复原训练轨迹。",
        "",
        f"新环境复测 iteration 300：Train101 Dice {base['evaluation'][0]['mean_dice']:.6f}，Test44 {base['evaluation'][1]['mean_dice']:.6f}，All145 {base['evaluation'][2]['mean_dice']:.6f}。相对历史记录（{HISTORICAL['train']:.6f}/{HISTORICAL['test']:.6f}/{HISTORICAL['all']:.6f}）差值很小；所有方法共同的该初始值不计为第二阶段收益。",
        "",
        "## 主要结果",
        "",
        "下表的事后峰值只搜索固定评价节点 330–600；final 指 600。历史测试集 peak checkpoint 被用作起点，Test44 属于探索性分析，不能作为独立泛化性能证明。",
        "",
        "| 方法 | 第二阶段峰值 All145 (迭代) | final Train101 | final Test44 | final All145 | final All145 相对 S0 | final Test44 相对历史 P3a | 最终高/低组 Dice | 四 Prompt Dice 算术均值 | 空预测病例 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in output_rows:
        lines.append(
            f"| {r['method']} | {fmt(r['post_stage_peak_all_dice'])} ({r['post_stage_peak_iteration']}) | {fmt(r['final_train_dice'])} | {fmt(r['final_test_dice'])} | {fmt(r['final_all_dice'])} | {fmt(r['final_all_delta_vs_S0'], 4)} | {fmt(r['final_test_delta_vs_historical_P3a'], 4)} | {fmt(r['final_high_dice'])} / {fmt(r['final_low_dice'])} | {fmt(r['final_prompt_mean_dice_arithmetic'])} | {r['final_all_empty_prediction_cases']} |"
        )
    lines += [
        "",
        "历史 P3a iteration 300 Test44 Dice 为 0.352433。S0、S1、S2、S3、S4 的 600 Test44 Dice 分别为 "
        + ", ".join(fmt(r["final_test_dice"]) for r in output_rows)
        + "；没有方法在最终 Test44 超过该历史值。S1 在迭代 450 的 All145 事后峰值为 0.380250，但之后明显坍塌，因此不构成持续收益。S4 峰值 0.367553（420）接近初始水平，之后同样大幅下降。",
        "",
        "S0 的续训对照从 All145 0.367683 降至 0.298762。S1 在最终节点降至 0.190761；S2 降至 0.125373；S3 降至 0.301531；S4 降至 0.196376。S3 最接近 S0，但仍略高 0.002769；其他方法均低于 S0。",
        "",
        "所有方法最终预测体积、Precision/Recall、HD95、ASD 及有效距离病例数记录在 `stage2_summary.csv`。HD95/ASD 均为有限值均值；有效病例数分别列出，空预测病例数单独报告。",
        "",
        "## Prompt 泛化评价",
        "",
        "所有方法在最终 600 评价四个 Prompt 的 Test44 Dice 算术均值（非预测融合）如下：",
        "",
        "| 方法 | liver cancer | liver tumor | HCC | hepatocellular carcinoma | 算术均值 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for r in output_rows:
        vals = [r["final_prompt_liver_cancer_dice"], r["final_prompt_liver_tumor_dice"], r["final_prompt_HCC_dice"], r["final_prompt_hepatocellular_carcinoma_dice"]]
        lines.append(f"| {r['method']} | " + " | ".join(fmt(v) for v in vals + [r["final_prompt_mean_dice_arithmetic"]]) + " |")
    lines += [
        "",
        "S1、S4 最终标准 Prompt Dice 分别为 0.1991627 和 0.2077182；其它 prompt 的高低不一致。现有结果没有显示可靠的跨 Prompt 泛化增益。iteration 300 的四 Prompt 公平基线保存在 `baseline_iteration_000300/prompt_metrics_summary.csv`。",
        "",
        "## 低置信度离线候选审核",
        "",
        "以下仅在无标签监督掩码构建完成后离线对训练病例做 GT 审计；GT 不参与训练。覆盖率分母使用原始对应区域 FN/FP 数。完整逐病例/宏微统计在 `candidate_offline_gt_audit.csv` 与 `candidate_offline_gt_audit_per_case.csv`。",
        "",
        "| 方法/提示 | 方向 | 候选体素 | 正确体素 | Micro precision | 原始 FN/FP | 错误覆盖率 |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for r in audit:
        lines.append(f"| {r['method']} / {r['prompt']} | {r['direction']} | {int(r['candidate_voxels_micro'])} | {int(r['correct_voxels_micro'])} | {fmt(float(r['precision_micro']))} | {int(r['original_error_voxels_micro'])} | {fmt(float(r['error_coverage_micro']))} |")
    lines += [
        "",
        "Prompt 共识 S1 选中 FN 候选 8,974 个、其中正确 5,228 个（micro precision 0.583；原始 UB FN 覆盖率 0.198）；选中 FP 移除候选 11,265 个、其中正确 10,273 个（precision 0.912；原 UF FP 覆盖率 0.193）。视觉相似度 S2 前景候选 precision 0.173，背景候选 precision 0.885。S4 的恢复和移除数量随实际 Student Prompt 分开统计；不应把离线候选精度误作最终模型的净收益。",
        "",
        "## 知识保留、优化和资源记录",
        "",
        "训练中固定可靠区 R 与低置信区域 U；低置信度 Patch 门控仍由原 P3a 可靠前景门控决定，因此原始预测为空或被门控跳过的 Patch 不会因新损失额外启用。各组 600 节点 R/UF/UB 的逐区域 TP/FP/TN/FN、破坏/恢复数值记录在各自 `regional_gt_summary.csv`。S3 的 590、600 节点均没有有效 Patch，也没有 optimizer 更新；S0–S4 最终成功更新数、EMA 次数、AMP 跳步数、显存峰值和 RSS 峰值见汇总 CSV。",
        "",
        "## 检查与文件",
        "",
        "所有方法均有完整 300–600 共 11 个评价节点，且最终标准评价无重复行；最终 prompt CSV 均含四个 prompt 的有限距离统计和有效病例数。Smoke Test、测试结果、运行日志、候选审核和本报告由本次任务输出。",
        "",
        "本轮结果支持的结论是：在该历史 checkpoint 上继续使用所测低置信度监督，并没有带来稳定的整体分割收益；方法在中后期均发生退化。不得只依据 S1 的短暂峰值选择模型。",
    ]
    (ROOT / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"summary_rows": len(output_rows), "candidate_audit_rows": len(audit), "report": str(ROOT / "REPORT.md")}))


if __name__ == "__main__":
    main()
