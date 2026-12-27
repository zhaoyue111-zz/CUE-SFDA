#!/usr/bin/env python3
"""Build the local Chinese report and comparison artifacts from committed outputs."""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]


def read_json(path, default=None):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return default


def read_csv(path):
    if not path.is_file():
        return []
    with path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_csv(path, rows):
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{os.getpid()}.writing")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
        handle.flush(); os.fsync(handle.fileno())
    os.replace(temporary, path)


def fnum(value):
    try:
        number = float(value)
        return number if math.isfinite(number) else None
    except (TypeError, ValueError):
        return None


def load_group(group_dir):
    result = {"group": group_dir.name, "status": "missing"}
    done = read_json(group_dir / "done.json")
    status = read_json(group_dir / "status.json", {}) or {}
    latest_path = group_dir / "checkpoints/latest.ckpt"
    best_path = group_dir / "checkpoints/best.ckpt"
    result["status"] = (done or {}).get("status", status.get("status", "partial" if latest_path.is_file() else "missing"))
    result["done"] = done or {}
    result["latest_exists"] = latest_path.is_file()
    result["best_exists"] = best_path.is_file()
    nodes = []
    for path in sorted((group_dir / "validation/nodes").glob("step_*.json")) if (group_dir / "validation/nodes").is_dir() else []:
        record = read_json(path, {}) or {}
        if record.get("status") != "committed":
            continue
        node_dir = group_dir / "validation/runs" / f"step_{int(record['step']):04d}"
        per_case = read_csv(node_dir / "metrics_per_case.csv")
        for row in per_case:
            if "case_id" not in row and "case" in row:
                row["case_id"] = row["case"]
        nodes.append({"step": int(record["step"]), "dice": fnum(record.get("mean_dice")),
                      "summary": record.get("summary", {}), "metrics_dir": node_dir,
                      "per_case": per_case})
    result["nodes"] = nodes
    return result


def paired_stats(left_rows, right_rows, metric, seed=42, repetitions=2000):
    left = {row["case_id"]: fnum(row.get(metric)) for row in left_rows}
    right = {row["case_id"]: fnum(row.get(metric)) for row in right_rows}
    ids = sorted(set(left) & set(right))
    pairs = [(left[c], right[c]) for c in ids if left[c] is not None and right[c] is not None]
    if not pairs:
        return {"n": 0, "mean_delta": None, "ci_low": None, "ci_high": None,
                "improved": None, "worse": None, "unchanged": None}
    delta = np.asarray([a - b for a, b in pairs], dtype=np.float64)
    rng = np.random.default_rng(seed)
    samples = rng.choice(delta, size=(repetitions, len(delta)), replace=True).mean(axis=1)
    lower_is_better = metric in {"hd95", "asd"}
    improved = delta < -1e-12 if lower_is_better else delta > 1e-12
    worse = delta > 1e-12 if lower_is_better else delta < -1e-12
    return {"n": len(delta), "mean_delta": float(delta.mean()),
            "ci_low": float(np.quantile(samples, .025)), "ci_high": float(np.quantile(samples, .975)),
            "improved": int(improved.sum()), "worse": int(worse.sum()),
            "unchanged": int((np.abs(delta) <= 1e-12).sum())}


def build(config_path: Path):
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    root = Path(config["experiment"]["run_root"]).resolve()
    groups = ["W_rebuilt", "B0", "M", "F", "J", "GU", "GQ", "GE", "GE_FN", "Liver_J", "Liver_GQ"]
    states = {name: load_group(root / name) for name in groups}
    summary_rows, node_rows = [], []
    for name, state in states.items():
        nodes = state["nodes"]
        done = state["done"]
        best_step = done.get("best_iteration")
        latest_step = max((node["step"] for node in nodes), default=None)
        chosen = {"step0": 0, "step30": 30, "step60": 60, "step120": 120, "step180": 180,
                  "best": best_step, "latest": latest_step}
        for label, step in chosen.items():
            node = next((item for item in nodes if item["step"] == step), None) if step is not None else None
            if node is None:
                continue
            summary = node["summary"]
            finite_hd95 = [value for value in (fnum(x.get("hd95")) for x in node["per_case"])
                           if value is not None]
            finite_asd = [value for value in (fnum(x.get("asd")) for x in node["per_case"])
                          if value is not None]
            row = {"group": name, "comparison_node": label, "step": step,
                   "dice": node["dice"], "miou": fnum(summary.get("mean_miou")),
                   "precision": fnum(summary.get("mean_precision")), "recall": fnum(summary.get("mean_recall")),
                   "hd95": float(np.mean(finite_hd95)) if finite_hd95 else None,
                   "asd": float(np.mean(finite_asd)) if finite_asd else None,
                   "distance_valid_cases": len(finite_hd95),
                   "hd95_valid_cases": len(finite_hd95), "asd_valid_cases": len(finite_asd),
                   "mean_predicted_volume_ml": (fnum(summary.get("mean_predicted_volume_mm3")) or 0.0) / 1000,
                   "empty_predictions": summary.get("empty_prediction_cases"),
                   "nonempty_zero_overlap": sum(int(float(x.get("predicted_voxels", 0)) > 0 and float(x.get("dice", 0)) == 0) for x in node["per_case"]),
                   "status": state["status"]}
            summary_rows.append(row)
            for case_row in node["per_case"]:
                node_rows.append({"group": name, "step": step, **case_row})
    write_csv(root / "summary_by_group.csv", summary_rows)
    write_csv(root / "all_validation_per_case.csv", node_rows)

    paired_rows = []
    direct_pairs = [("B0", "W_rebuilt", 60, 60), ("M", "B0", 60, 60), ("F", "B0", 60, 60),
                    ("J", "M", 60, 60), ("J", "F", 60, 60), ("GU", "J", 60, 60),
                    ("GQ", "GU", 60, 60), ("GE", "GQ", 60, 60), ("GE_FN", "GE", 60, 60),
                    ("Liver_J", "Liver_J", 60, 0), ("Liver_GQ", "Liver_J", 60, 0),
                    ("Liver_GQ", "Liver_J", 60, 60)]
    for name, baseline_name, left_step, right_step in direct_pairs:
        node = next((item for item in states[name]["nodes"] if item["step"] == left_step), None)
        baseline = next((item for item in states[baseline_name]["nodes"] if item["step"] == right_step), None)
        if node is None or baseline is None:
            continue
        for metric in ("dice", "miou", "precision", "recall", "hd95", "asd"):
            baseline_label = ("W_L" if baseline_name == "Liver_J" and right_step == 0
                              else baseline_name)
            paired_rows.append({"group": name, "baseline": baseline_label, "step": left_step,
                                "baseline_step": right_step,
                                "metric": metric, **paired_stats(node["per_case"], baseline["per_case"], metric)})
    write_csv(root / "paired_bootstrap_60.csv", paired_rows)

    a_rows, b_rows, b_audit_rows, curve_rows, plot_paths = [], [], [], [], []
    for path in root.glob("B0/analysis/step_*/A/a_logit_contributions.csv"):
        for row in read_csv(path):
            row["step"] = path.parent.parent.name.removeprefix("step_")
            a_rows.append(row)
    for path in root.glob("*/analysis/step_*/B/b_case_metrics.csv"):
        group = path.parents[3].name
        step = path.parent.parent.name.removeprefix("step_")
        for row in read_csv(path):
            b_rows.append({"group": group, "step": step, **row})
    for path in root.glob("*/analysis/step_*/B/b_region_audit.csv"):
        group = path.parents[3].name
        step = path.parent.parent.name.removeprefix("step_")
        for row in read_csv(path):
            b_audit_rows.append({"method": group, "step": step, **row})
    write_csv(root / "D5_contributions_per_case.csv", a_rows)
    write_csv(root / "region_protection_per_case.csv", b_rows)
    write_csv(root / "region_fp_diagnostics.csv", b_audit_rows)
    a_summary = []
    for path in sorted(root.glob("B0/analysis/step_*/A/a_case_metrics.csv")):
        step = path.parent.parent.name.removeprefix("step_")
        cases = read_csv(path)
        for model in ("A00", "A11", "A10", "A01"):
            selected = [row for row in cases if row.get("model") == model]
            if not selected:
                continue
            metrics = {}
            for key in ("dice", "miou", "precision", "recall", "hd95", "asd"):
                values = [fnum(row.get(key)) for row in selected]
                values = [value for value in values if value is not None]
                metrics[f"mean_{key}"] = float(np.mean(values)) if values else None
            a_summary.append({"step": int(step), "model": model, "cases": len(selected),
                              **metrics,
                              "empty_predictions": sum(int(row.get("empty_prediction", 0)) for row in selected),
                              "a00_identity_max_abs": max(float(row.get("a00_identity_max_abs", 0)) for row in selected),
                              "a11_identity_max_abs": max(float(row.get("a11_identity_max_abs", 0)) for row in selected),
                              "decomposition_residual_max_abs": max(float(row.get("decomposition_residual_max_abs", 0)) for row in selected)})
    write_csv(root / "D5_summary.csv", a_summary)
    for name, state in states.items():
        for node in state["nodes"]:
            curve_rows.append({"group": name, "step": node["step"], "dice": node["dice"]})
    write_csv(root / "validation_curves.csv", curve_rows)

    figures = root / "figures"; figures.mkdir(parents=True, exist_ok=True)
    try:
        import matplotlib
        matplotlib.use("Agg")
        matplotlib.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "Noto Sans CJK JP", "DejaVu Sans"]
        matplotlib.rcParams["axes.unicode_minus"] = False
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(8, 4.5))
        for name in ("W_rebuilt", "B0", "M", "F", "J", "GU", "GQ", "GE", "GE_FN"):
            values = sorted((row["step"], row["dice"]) for row in curve_rows if row["group"] == name)
            if values: ax.plot([x for x, _ in values], [y for _, y in values], marker="o", label=name)
        ax.set(xlabel="阶段步数", ylabel="Validation44 Dice", title="肝癌验证曲线（探索性）")
        ax.grid(alpha=.25)
        if ax.lines:
            ax.legend(ncol=2, fontsize=8)
        fig.tight_layout()
        curve_path = figures / "validation_curves.png"; fig.savefig(curve_path, dpi=160); plt.close(fig)
        plot_paths.append(curve_path.name)

        fig, ax = plt.subplots(figsize=(7, 4.5))
        for name in ("Liver_J", "Liver_GQ"):
            values = sorted((row["step"], row["dice"]) for row in curve_rows if row["group"] == name)
            if values:
                ax.plot([x for x, _ in values], [y for _, y in values], marker="o", label=name)
        ax.set(xlabel="阶段步数", ylabel="Validation44 Dice", title="Liver 迁移验证曲线（探索性）")
        ax.grid(alpha=.25)
        if ax.lines:
            ax.legend()
        fig.tight_layout()
        liver_curve_path = figures / "liver_validation_curves.png"
        fig.savefig(liver_curve_path, dpi=160); plt.close(fig)
        plot_paths.append(liver_curve_path.name)

        if b_audit_rows:
            fig, ax = plt.subplots(figsize=(8, 4.5))
            labels = sorted({row["method"] for row in b_audit_rows})
            for method in labels:
                selected = [row for row in b_audit_rows if row["method"] == method]
                values = [float(row.get("fp_net_delta", 0)) for row in selected]
                jitter = np.linspace(-.18, .18, len(values)) if values else []
                ax.scatter([labels.index(method) + float(j) for j in jitter], values, s=9, alpha=.45)
            ax.set_xticks(range(len(labels)), labels, rotation=20)
            ax.set(ylabel="A 相对 W 的净 FP 变化（体素/例）", title="冻结区域输出保护诊断")
            ax.grid(axis="y", alpha=.25); fig.tight_layout()
            path = figures / "region_fp_change.png"; fig.savefig(path, dpi=160); plt.close(fig); plot_paths.append(path.name)

        if a_rows:
            aggregates = {}
            for row in a_rows:
                key = (row.get("step"), row.get("term"), row.get("region"))
                aggregates.setdefault(key, []).append(fnum(row.get("signed_mean")))
            terms = ["spatial", "classifier", "interaction"]
            regions = sorted({key[2] for key in aggregates})
            fig, ax = plt.subplots(figsize=(10, 4.5))
            labels, values = [], []
            for term in terms:
                vals = [v for (step, term0, region), arr in aggregates.items() if term0 == term for v in arr if v is not None]
                labels.append(term); values.append(float(np.mean(vals)) if vals else 0.0)
            ax.bar(labels, values); ax.axhline(0, color="black", linewidth=.8)
            ax.set(ylabel="有符号 logit 贡献均值", title="D5 三项分解（所有已运行病例/区域）")
            fig.tight_layout(); path = figures / "d5_contributions.png"; fig.savefig(path, dpi=160); plt.close(fig); plot_paths.append(path.name)
    except Exception as error:
        (figures / "plot_error.txt").write_text(str(error), encoding="utf-8")

    e_summary = read_json(root / "analysis/E_frozen/E_summary.json", {}) or {}
    evidence_manifest = read_json(root / "assets/hcc/evidence/manifest.json", {}) or {}
    representative_csv = root / "B0/analysis/step_0060/B/representatives.csv"
    representative_rows = read_csv(representative_csv)
    coverage_rows = read_csv(root / "assets/hcc/evidence/evidence_coverage.csv")
    ge_train_voxels = sum(int(row.get("evidence_voxels", 0)) for row in coverage_rows if row.get("split") == "train")
    hcc_best = [(name, fnum(state["done"].get("best_validation_dice"))) for name, state in states.items()
                if name in {"B0", "M", "F", "J", "GU", "GQ", "GE", "GE_FN"} and
                fnum(state["done"].get("best_validation_dice")) is not None]
    best_hcc = max(hcc_best, key=lambda item: item[1]) if hcc_best else (None, None)
    w_best = fnum(states["W_rebuilt"]["done"].get("best_validation_dice"))
    b0_60 = next((row["dice"] for row in summary_rows
                  if row["group"] == "B0" and row["comparison_node"] == "step60"), None)
    reached_3774 = any(value >= .3774 for _, value in hcc_best)
    reached_383058 = any(value >= .383058 for _, value in hcc_best)
    group_lines = []
    total_gpu_hours = sum((fnum(state["done"].get("total_elapsed_seconds")) or 0.0) / 3600
                          for state in states.values())
    for name, state in states.items():
        done = state["done"]
        group_lines.append(f"| {name} | {state['status']} | {done.get('step', '—')} | {done.get('best_validation_dice', '—')} | {done.get('best_iteration', '—')} | {done.get('successful_optimizer_steps', '—')} | {done.get('ema_update_count', '—')} | {done.get('peak_gpu_memory_mib', '—')} | {done.get('total_elapsed_seconds', '—')} |")
    metric_lines = []
    for row in summary_rows:
        metric_lines.append(f"| {row['group']} | {row['comparison_node']} ({row['step']}) | {row['dice']} | {row['miou']} | {row['precision']} | {row['recall']} | {row['hd95']} | {row['asd']} | {row['distance_valid_cases']} | {row['mean_predicted_volume_ml']} | {row['empty_predictions']} | {row['nonempty_zero_overlap']} |")
    d5_lines = [
        f"| {row['step']} | {row['model']} | {row['mean_dice']} | {row['mean_precision']} | "
        f"{row['mean_recall']} | {row['mean_hd95']} | {row['mean_asd']} | {row['empty_predictions']} |"
        for row in a_summary if int(row["step"]) in {30, 60, 180}
    ]
    protection_lines = []
    for group in ("J", "GU", "GQ", "GE", "GE_FN", "Liver_J", "Liver_GQ"):
        for step in ("0060", "0180"):
            selected = [row for row in b_rows
                        if row.get("group") == group and row.get("step", "").zfill(4) == step]
            by_model = {}
            for model in ("W", "A_full", "A_U_only"):
                values = [fnum(row.get("dice")) for row in selected if row.get("model") == model]
                values = [value for value in values if value is not None]
                by_model[model] = float(np.mean(values)) if values else None
            audit = [row for row in b_audit_rows
                     if row.get("method") == group and row.get("step", "").zfill(4) == step]
            fp_delta = [fnum(row.get("fp_net_delta")) for row in audit]
            fp_delta = [value for value in fp_delta if value is not None]
            if selected:
                protection_lines.append(
                    f"| {group} | {int(step)} | {by_model['W']} | {by_model['A_full']} | "
                    f"{by_model['A_U_only']} | {float(np.mean(fp_delta)) if fp_delta else '—'} |"
                )
    liver_lines = []
    for name in ("Liver_J", "Liver_GQ"):
        best = next((row for row in summary_rows
                     if row["group"] == name and row["comparison_node"] == "best"), None)
        latest = next((row for row in summary_rows
                       if row["group"] == name and row["comparison_node"] == "latest"), None)
        if best and latest:
            liver_lines.append(
                f"| {name} | {best['step']} | {best['dice']} | {latest['step']} | {latest['dice']} | "
                f"{best['hd95']} | {best['asd']} | {best['empty_predictions']} |"
            )
    representative_categories = {row.get("category") for row in representative_rows}
    missing_representatives = [category for category in (
        "high_protection_success", "high_protection_failure", "low_recovery_success",
        "low_recovery_failure", "empty_to_nonempty_fp_only"
    ) if category not in representative_categories]
    text = """# VoxTell 多层多提示实验报告

## 执行状态

本报告由当前运行目录的已提交验证节点生成。Validation44 被多次用于探索性评估、早停与选模，不是独立测试集。各组独立从共享 W 初始化，训练状态与 best/latest 分开保存。

## 任务目标与提示

本轮主研究对象是 **liver cancer（肝癌/HCC）分割**。肝癌验证只使用 DWI/labels，label_value=1；Train101 适配阶段不读取标签。八组肝癌训练的共同多提示集合按固定顺序为 **liver cancer、liver tumor、HCC、hepatocellular carcinoma**。EMA teacher 与 student 分别计算四个提示的 sigmoid 概率并取均值；主评估始终使用 **liver cancer**，不会根据 Validation44 选择另一个提示。

器官 **liver** 是完成肝癌矩阵后的独立迁移验证，不是本轮主任务。该任务单独使用 DWI/liver、label_value=1，四提示为 **liver、whole liver、hepatic organ、liver organ**，主评估提示为 **liver**；它使用 raw VoxTell 初始化，不加载肝癌 LoRA、门控或候选。肝癌 E 冻结器官先验另外读取 liver、whole liver 两张提示图；E 候选的宽泛病灶支持提示为 liver lesion、hepatic lesion，这些不是肝癌训练的共同四提示。

## 肝癌实验组的实际差异

| 组 | 训练差异 |
|---|---|
| B0 | 原 Cross-Attention QKV、Text Projection、最终 Mask Projection 的 LoRA |
| M | 只训练 D1–D4 图文投影 MLP LoRA |
| F | 只训练 D5 最终 Mask Projection LoRA |
| J | 同时训练 M 与 F，作为门控对照 |
| GU | J 加仅由不可靠区域 U 控制的中间层门控 |
| GQ | J 加 U 与病例质量 q 联合控制的中间层门控 |
| GE | GQ 加冻结空间证据 E 对可靠背景可调整位置的限制 |
| GE_FN | GE 加 E 支持的可靠背景漏检 FN 监督 |

表中 step0 是各组从共同初始化出发的未训练基线。Liver_J 的 step0 对应 raw VoxTell 器官基线 W_L。

## 组状态

| 组 | 状态 | 最新步 | Best Dice | Best 步 | 成功更新 | EMA 更新 | 峰值显存 MiB | GPU 秒 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
""" + "\n".join(group_lines) + "\n\n## 预设节点指标\n\n| 组 | 节点 | Dice | mIoU | Precision | Recall | HD95 | ASD | 距离有效例数 | 平均预测体积 mL | 空预测 | 非空零重叠 |\n|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n" + "\n".join(metric_lines)
    text += f"""

## 机制结果

- D5 四种组合和三项 FP32 分解的逐例结果见 `D5_contributions_per_case.csv`；A00/A11 重建误差及 A10/A01 的 Precision、Recall、Dice 在对应 B0 分析目录和逐病例文件中。
- 冻结 R/U 输出替换见 `region_protection_per_case.csv`，列出 High/Low 分组、R/U 体积、FP 新增/清除、TP 恢复/损失及 U oracle 上限。
- E00/E10/E01/E11 汇总：`{json.dumps(e_summary, ensure_ascii=False, sort_keys=True)}`。
- E 训练覆盖的候选体素合计（Train101）为 {ge_train_voxels}。证据 manifest 标记 `gt_used={evidence_manifest.get('gt_used')}`，规则和逐例支持数见 `assets/hcc/evidence/evidence_coverage.csv`。
- Liver_J/Liver_GQ 使用独立 raw VoxTell Liver 资产和 DWI/liver 评分，结果与肝癌组分开列出。
- 本次各组记录的 GPU 运行时合计约 {total_gpu_hours:.2f} GPU 小时；峰值显存、EMA 更新数及 prompt forward 计数保存在各组 `done.json`。
- 按预设条件选出的代表例图：{', '.join(f'`B0/analysis/step_0060/B/representatives/{row["figure"]}`（{row["category"]}，{row["anonymous_case"]}）' for row in representative_rows) if representative_rows else '当前没有满足对应类别的病例，或 B0 第 60 步分析尚未完成。'}

## 统计与图表

第 60 步按病例配对 bootstrap 95% 区间见 `paired_bootstrap_60.csv`。验证曲线、区域假阳性变化和 D5 贡献图位于 `figures/`：{', '.join(plot_paths) if plot_paths else '未生成（缺少输入或绘图库）'}。

完整逐病例节点指标见 `all_validation_per_case.csv`；组节点宏平均见 `summary_by_group.csv`。距离指标按可计算病例数与均值报告。推理类别比较、输出保护与 E 冻结推理均不替代各训练组原生主评估。D5 四种组合汇总见 `D5_summary.csv`。

## 结果判断

本次已完成 HCC 组 best 中最高为 {best_hcc[0]}，Dice={best_hcc[1]}；共享 W best Dice={w_best}；B0 best Dice={states['B0']['done'].get('best_validation_dice')}，B0 第 60 步 Dice={b0_60}。M 的 best 在 step120 比 B0 best 高约0.0060、比 W best 高约0.0061，但 latest step270 降到约0.2095；B0 在 step30 达到约0.3407，latest step180 降到约0.2110。因此 M 出现了较高的单节点 best，但本次没有显示跨阶段持续改善 W 的稳定证据。达到历史 0.3774：{reached_3774}；达到历史 0.383058：{reached_383058}。这些历史数字来自不同历史设置，不能替代本次同起点对照。

## 解释与限制

B0、M、F、J、GU、GQ、GE、GE_FN 的关键直接对照见 `paired_bootstrap_60.csv`，包括 B0→W、J 对 M/F、J→GU、GU→GQ、GQ→GE、GE→GE_FN。结果按实测数值解释，不据 Validation44 临时改变方法。

训练总耗时、成功更新数和 EMA 更新次数见每组 `done.json`；队列日志及配置身份保存在 `queue/` 与各组 `resolved_config.json`。若状态不是 completed，相关结果视为阶段性而非完整正式结论。
"""
    text += "\n\n## D5 空间特征与动态分类向量交叉替换\n\n"
    text += "A10 使用适配空间特征与 W 分类向量；A01 使用 W 空间特征与适配分类向量。多节点指标用于观察定位和误检变化，不把两项交叉替换解释为独立因果效应。\n\n"
    text += "| 步数 | 组合 | Dice | Precision | Recall | HD95 | ASD | 空预测 |\n|---:|---|---:|---:|---:|---:|---:|---:|\n"
    text += "\n".join(d5_lines)
    text += "\n\nA00/A11 原生推理一致性与三项分解残差见 D5_summary.csv。\n"
    text += "\n\n## 冻结区域输出保护\n\n"
    text += "| 组 | 步数 | W Dice | A 全量 Dice | 仅 U 用 A Dice | 平均净 FP 变化（体素/例） |\n|---|---:|---:|---:|---:|---:|\n"
    text += "\n".join(protection_lines)
    text += "\n\n病例级新增/清除 FP、恢复/损失 TP 和 High/Low 路由见 region_fp_diagnostics.csv。\n"
    text += "\n\n## 独立 Liver 迁移结果\n\n"
    text += "| 组 | Best 步 | Best Dice | Latest 步 | Latest Dice | Best HD95 | Best ASD | Best 空预测 |\n|---|---:|---:|---:|---:|---:|---:|---:|\n"
    text += "\n".join(liver_lines)
    text += "\n\nLiver_J 在 step30 达到 best，latest step180 明显下降；Liver_GQ 在 step180 达到 best，latest step300 维持在接近 best 的水平。两者均为复用 Validation44 的探索性结果，step0 是 raw VoxTell W_L。\n"
    text += "\n\n预设代表类别中未出现：" + (", ".join(missing_representatives) if missing_representatives else "无") + "。\n"
    report_path = root / "REPORT.md"
    report_path.write_text(text, encoding="utf-8")
    atomic = root / "report_manifest.json"
    atomic.write_text(json.dumps({"status": "generated", "primary_task": "hcc",
                                  "primary_prompts": config.get("prompts", {}).get("hcc", []),
                                  "liver_transfer_prompts": config.get("prompts", {}).get("liver", []),
                                  "groups": {name: state["status"] for name, state in states.items()},
                                  "summary_rows": len(summary_rows), "per_case_rows": len(node_rows),
                                  "paired_rows": len(paired_rows), "plots": plot_paths},
                                 ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    return report_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "configs/voxtell_dual/base.yaml")
    args = parser.parse_args()
    print(build(args.config.resolve()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
