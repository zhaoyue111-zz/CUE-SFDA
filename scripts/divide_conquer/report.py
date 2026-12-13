"""Produce the final report only when all prescribed training and evaluation nodes exist."""

import pandas as pd
from common import CACHE, NAMES, OUT, SUMMARY, read, write
from plots import figures
from tables import build


def table(header, rows):
    def line(values):
        return "| " + " | ".join(map(str, values)) + " |"

    return "\n".join([line(header), line(["---"] * len(header)), *map(line, rows)])


def run():
    for name in NAMES.values():
        d = OUT / name
        assert read(d / "status.json")["phase"] == "completed"
        assert read(d / "training_summary.json")["iterations"] == 600
    data = build()
    totals, selected, chosen, strata, abl, stable, datasets, hist = data
    figures(*data)

    def load(name):
        return pd.read_csv(SUMMARY / (name + ".csv"))

    scores = selected[selected.split == "test"].set_index(["method", "selection"])
    tr = selected[selected.split == "train"].set_index(["method", "selection"])

    def score(m, s="final"):
        return scores.loc[(m, s), "dice"]

    names = sorted(selected.method.unique(), key=lambda m: -score(m))
    peaks = sorted(names, key=lambda m: -score(m, "test_peak"))
    qual = strata[(strata.split == "test") & (strata.selection == "final")].set_index(
        ["method", "stratum", "group"]
    )
    px = load("PIXEL_REGION_RESULTS")
    px = px[(px.split == "test") & (px.iteration == 600)].set_index(
        ["method", "region"]
    )
    st = stable[stable.split == "test"].set_index("method")

    def compare(a, b):
        z = abl[
            (abl.method == a) & (abl.control == b) & (abl.split == "test")
        ].set_index("selection")
        f = z.loc["final"]
        return f"{a} 对 {b} 的固定差为 {f['mean']:+.6f}，中位数为 {f['median']:+.6f}，改善、持平、退化各 {int(f.improved)}、{int(f.unchanged)}、{int(f.degraded)} 例。高组差 {f.high_delta:+.5f}，低组差 {f.low_delta:+.5f}，各自峰值差 {z.loc['test_peak', 'mean']:+.6f}。"

    def verdict(a, b):
        d = score(a) - score(b)
        e = score(a, "test_peak") - score(b, "test_peak")
        if abs(d) <= 1e-5:
            return "固定预算基本持平"
        if d > 0:
            return "固定预算和峰值均提高" if e > 0 else "固定预算提高，峰值未提高"
        return "峰值提高，但固定预算下降" if e > 0 else "固定预算下降，峰值未提高"

    def rule(r):
        return f"{r.dice:.6f} @{int(r.iteration)}"

    def wins(threshold, sel):
        return "、".join(k for k in peaks if score(k, sel) > threshold) or "无"

    grad = load("GRADIENT_STATS").set_index("arm")
    gate = load("GATE_AUDIT")
    meta = read(CACHE / "manifest.json")
    rows = meta["rows"]
    train = rows[:101]
    high = sum(r["group"] == "high" for r in rows[101:])

    def changes(a):
        q = qual.loc[(a, "quality", "high")]
        lo = qual.loc[(a, "quality", "low")]
        return [
            a,
            f"{q.dice:.5f}",
            f"{q.mean_delta:+.5f}",
            f"{q.damage_rate:.1%}",
            f"{lo.dice:.5f}",
            f"{lo.mean_delta:+.5f}",
            f"{lo.improvement_rate:.1%}",
            int(px.loc[(a, "A"), "lost_tp"]),
            int(px.loc[(a, "A"), "lost_tn"]),
        ]

    def gate_line(m, sp):
        x = chosen[
            (chosen.method == m) & (chosen.split == sp) & (chosen.selection == "final")
        ]
        e = x[x.base_empty == 1]
        small = x[x.volume_bin == "small"]
        return [
            m,
            sp,
            len(e),
            int((e["empty"] == 0).sum()),
            int((e.tp > 0).sum()),
            int(e.fp.sum()),
            int(x.lost_tn.sum()),
            len(small),
            f"{small.delta.mean():+.5f}",
        ]

    h = hist[(hist.group == "test") & hist.test_selected].set_index("method")
    histrows = hist[
        (hist.group == "test") & (hist.test_selected | (hist.iteration == 600))
    ]
    gp = grad.loc["D3"]
    lowgate = gate[gate.group == "low"].set_index("arm")

    def stability_row(m):
        r = st.loc[m]
        return [
            m,
            int(r.peak),
            f"{r['drop']:.5f}",
            int(r.longest_nodes),
            f"{r.late_mean:.5f}",
            int(r.late_fp_delta),
            int(r.peak_to_final_fp),
            int(r.fp_final),
        ]

    def quality_delta(a, b):
        return f"高组退化率从 {qual.loc[(b, 'quality', 'high'), 'damage_rate']:.1%} 变为 {qual.loc[(a, 'quality', 'high'), 'damage_rate']:.1%}，A 区新增 FP 从 {int(px.loc[(b, 'A'), 'lost_tn'])} 变为 {int(px.loc[(a, 'A'), 'lost_tn'])}，A 区损失 TP 从 {int(px.loc[(b, 'A'), 'lost_tp'])} 变为 {int(px.loc[(a, 'A'), 'lost_tp'])}。"

    methods = [
        ("D0", "uniform", "病例采样"),
        ("D1", "D0", "基础分治"),
        ("D2a", "D1", "B 区弱监督"),
        ("D2b", "D1", "C 区背景保护"),
        ("D2", "D1", "层级条件监督"),
        ("D2", "D2b", "已有保护时增加弱监督"),
        ("D2", "D2a", "已有弱监督时增加保护"),
        ("gate", "D2", "独立 FN 门控"),
        ("pair", "D2", "配对与有效批量"),
        ("D3", "pair", "梯度投影"),
        ("D4", "D2", "参数隔离与路由"),
        ("capacity", "D2", "单路增容"),
        ("D4", "capacity", "等容量分路"),
        ("D4", "D4.shared", "路由相对仅共享"),
        ("D4", "D4.combined", "路由相对双路常开"),
        ("D5", "D2", "课程学习"),
        ("D6", "D3", "投影上增加课程"),
        ("D6", "D5", "课程上增加配对和投影"),
        ("D6", "D2", "完整组合"),
    ]
    base = totals[(totals.iteration == 0) & (totals.split == "test")].dice
    selection_rows = [
        [
            m,
            rule(tr.loc[(m, "train_peak")]),
            rule(scores.loc[(m, "test_peak")]),
            f"{tr.loc[(m, 'test_peak'), 'dice']:.6f}",
            rule(scores.loc[(m, "unlabeled")]),
            f"{score(m):.6f}",
            f"{score(m) - score(m, 'test_peak'):+.6f}",
        ]
        for m in names
    ]
    text = f"""# VoxTell 分治适应实验报告

## 结论

按第 600 次迭代排序，最高观测方法为 **{names[0]}**，Test44 Dice 为 **{score(names[0]):.6f}**。在所有保存节点中，最高的 **test-selected exploratory peak** 为 **{peaks[0]} {rule(scores.loc[(peaks[0], "test_peak")])}**。Test44 已反复使用，这一峰值带有选择偏差，不能作为独立测试性能。

13 个训练实验均由原始 VoxTell 开始。每个实验保存初始化和 20 个训练节点，原始零点 Test44 Dice 范围为 {base.min():.6f} 至 {base.max():.6f}。D4 的三种输出来自同一训练过程，表中 D4 代表训练集阈值路由。uniform、gate、pair、capacity 分别指 D0 均匀抽样、D2 独立 FN 门控、D3 无投影配对和 D4 等容量单路对照。

{table(["方法", "Train 峰值", "Test 探索峰值", "对应 Train", "无标签选点的 Test", "Test @600", "末次减峰值"], selection_rows)}

无标签选点在 30 至 600 中最大化 Train101 预测与初始多视图软共识二值图的宏平均 Dice，同分取早。固定预算与无标签结果不依赖 GT 选点。最高 Train Dice 仅为事后诊断。峰值结果表的 test_peak 全部属于 test-selected exploratory peak。

## 对照与消融

各差值按前者减后者计算。固定差使用相同的 600 次全局迭代，峰值差比较各自的最高观察值。改善和退化要求绝对变化超过 0.00001。只有一个随机种子，小差异不支持稳定优越性的判断。

{chr(10).join(f"- **{title}**。{verdict(a, b)}。{compare(a, b)}" for a, b, title in methods)}

## 可靠知识保护和纠错

下表为 Test44 固定预算下相对原始模型的变化。损失 TP 和新增 FP 均基于共同初始 A 区，单位为体素。原始正确背景被破坏即新增 FP，原始正确前景被破坏即损失 TP。

{table(["方法", "高组 Dice", "高组 Δ", "高组退化", "低组 Dice", "低组 Δ", "低组改善", "A 损失 TP", "A 新增 FP"], [changes(m) for m in names])}

D3 对照以同一高低样本对和优化预算衡量。有效非零梯度对 {int(gp.pairs)}，冲突 {int(gp.conflicts)} 次，占 {gp.conflict_rate:.2%}。平均余弦 {gp.cosine:.4f}，低组梯度范数均值 {gp.norm_low:.4f}，投影后 {gp.norm_after:.4f}，平均修正 {gp.adjustment:.4f}。{quality_delta("D3", "pair")} 内积约束只限制当前可靠损失的一阶方向，AdamW 动量、弱监督及预测阈值均可改变最终表现。

D4 的共享和纠错分支各 708864 个参数，等容量对照共 1417728 个。共享更新 {int(datasets["D4"].shared_steps.iloc[-1])} 次，纠错更新 {int(datasets["D4"].correction_steps.iloc[-1])} 次。相对 D2，{quality_delta("D4", "D2")} 阈值为 Train 第 59 名的 {meta["threshold"]:.8f}，Test 高低各 {high} 和 {44 - high} 例。双路实测后按病例索引复用相应输出。Test @600 每例推理耗时分别为共享 {scores.loc[("D4.shared", "final"), "seconds"]:.3f} 秒、双路 {scores.loc[("D4.combined", "final"), "seconds"]:.3f} 秒、路由按实际分支计 {scores.loc[("D4", "final"), "seconds"]:.3f} 秒。一次性路由与像素缓存准备在 Test 共用时 {sum(r["seconds"] for r in rows[101:]):.1f} GPU 任务秒，含 I/O 和 CPU 处理。

## 课程与稳定性

稳定区间以距自身最高 Dice 不超过 0.01 的最长连续节点数表示，节点间隔 30 次。末段从 450 至 600。末段 FP 差用 600 减 450，峰后 FP 差用 600 减峰值节点。

{table(["方法", "峰值位置", "峰值减末次", "最长节点数", "末段 Dice 均值", "末段 FP 差", "峰后 FP 差", "末次 FP"], [stability_row(m) for m in names])}

相对 D2，D5 的末段新增 FP 差值为 {int(st.loc["D5", "late_fp_delta"] - st.loc["D2", "late_fp_delta"]):+d}，末段平均 Dice 差 {st.loc["D5", "late_mean"] - st.loc["D2", "late_mean"]:+.6f}，峰值位置移动 {int(st.loc["D5", "peak"] - st.loc["D2", "peak"]):+d} 次。D6 相比 D3 增加课程后的固定差为 {score("D6") - score("D3"):+.6f}。D6 对 D5 同时改变配对与投影，仅能说明组合表现。

## 空预测与小病灶

初始训练空预测 {sum(r["empty"] for r in train)} 例，全视图为空 {sum(r["all_views_empty"] for r in train)} 例，有 FN 候选的初始空预测 {sum(r["empty"] and r["fn"] > 0 for r in train)} 例。D2 到 gate 的低组有效病例从 {int(lowgate.loc["D2", "effective_cases"])} 到 {int(lowgate.loc["gate", "effective_cases"])}，gate 共 {int(lowgate.loc["gate", "fn_only_patches"])} 个 FN-only patch，完全依靠 FN-only 的更新 {int(lowgate.loc["gate", "fn_only_updates"])} 次。只把出现真实 TP 算作恢复。小病灶为 GT 体积低于 10 mL，表中小病灶 Δ 相对零点。

{table(["方法", "集合", "原空", "转非空", "恢复 TP 病例", "原空新增 FP", "所有新增 FP", "小病灶例", "小病灶 Δ"], [gate_line(m, sp) for m in ["D2", "gate"] for sp in ["train", "test"]])}

本次 gate 的 74 个独立 FN patch 分布在 27 次混合更新中，没有单独恢复整次被跳过的优化。Test44 原空预测中两组均有 8 例出现真实 TP，但 gate 多出 45882 个 FP 体素。现有证据不支持采用这一门控。

## 历史比较

{table(["方法", "迭代", "Test Dice", "Precision", "Recall", "空预测"], [[r.method, int(r.iteration), f"{r.mean_dice:.6f}", f"{r.mean_precision:.5f}", f"{r.mean_recall:.5f}", int(r.empty_prediction_cases)] for r in histrows.itertuples()])}

按未舍入的历史数值比较，探索峰值超过 N1 的方法为 {wins(h.loc["N1", "mean_dice"], "test_peak")}。达到或超过 C2 的方法为 {wins(h.loc["C2", "mean_dice"] - 1e-14, "test_peak")}。以固定 600 对照历史峰值，超过 N1 的方法为 {wins(h.loc["N1", "mean_dice"], "final")}，达到或超过 C2 的方法为 {wins(h.loc["C2", "mean_dice"] - 1e-14, "final")}。历史 N1 与 C2 从 P3a@300 接续，初始化和监督链路不同。逐例历史峰值及相同末次节点比较见 PAIRED_ABLATIONS.csv。

## 协议、局限与复核

- WCH DWI 固定 101/44，原始预训练参数冻结，标准提示 liver cancer，随机种子 42。图像 10 视图与提示 4 视图，各自两两计算，Global Pairwise Dice 权重 0.8/0.2，空病例强制低组。类别感知 Local Dice 前景 1³、背景 5³，权重 0.2/0.8，两类独立 Otsu。缓存固定。低组选择性监督在 FN 候选周围排除可靠背景，半径为最小体素间距的五倍，本批 {min(r["radius_mm"] for r in rows):.2f} 至 {max(r["radius_mm"] for r in rows):.2f} mm。
- N1 方向候选使用 U 内另外三提示至少两票加证据 Otsu。保留逐 patch 8 体素前景门槛，按初始教师固定，区别于历史动态门控。软目标由每 100 次实际更新、衰减 0.99 的 EMA 产生。可靠区 Balanced BCE 加 Dice，B 弱监督仅用连续多视图共识。GPU smoke 发现概率饱和截断梯度，统一改用等前向值的稳定 logit 导数。训练不读取标签。有关负例、失败和修复见 FAILURE_LOG.md、BUGFIX_LOG.md。
- AdamW 学习率 1e-5，显式反缩放，病例内有效 patch 梯度平均。配对组每步一高一低，仅投影低组相对 A 的冲突分量，B 独立加回，最后裁剪范数 1。D5、D6 按预定线性及分段课程，实际权重与分支范数见 CURRICULUM_STATS.csv。其他组高低概率 75/25，uniform 均匀，有放回抽样。
- 推理复放各节点学生，192³ 窗、步长比例 0.5、高斯融合、阈值 0.5，无额外后处理。整图指标按病例宏平均，mIoU 为前背景 IoU 均值。HD95、ASD 为双向毫米表面距离，单侧空为无穷，两侧空为 0，有限均值附有效、无穷、无效数。区域审计限制在有效裁剪域。候选准确率与原始错误覆盖率分别以候选、原始错误为分母，分母为零留空。used 表示截至该节点已进入成功更新的去重监督体素，测试集没有训练覆盖。
- 详表见 ALL_RESULTS.csv、BEST_OBSERVED_RESULTS.csv、FIXED_BUDGET_RESULTS.csv、UNLABELED_RESULTS.csv、HIGH_LOW_CASE_RESULTS.csv、PIXEL_REGION_RESULTS.csv 和每个实验的逐例文件。原始 Dice 以 0.1、0.5、0.8 分层，病灶体积以 10、50 mL 分层，仅用于离线分析。病例图取固定预算平均 Dice 最高方法的最大增益、中位附近和最大退化病例，展示 GT 面积最大切片，存在事后选择。复现见 scripts/divide_conquer/README.md。

## 结果解读

D1 在训练后期比 D0 更稳定，但未提高探索峰值。D5 相比 D2 的峰值和末次 Dice 仅有微小改善，峰值同在 180，最长稳定段同为三个节点。峰值到末次的 FP 增量由 441388 减到 428125，仍有明显扩张。D3 减少可靠区新增 FP 的同时损失更多 TP。D4 的双路没有胜过相同总参数量的单路，现有数据不支持把优势归于参数隔离。零点与规范引用的历史值 0.283426 有约 0.000011 的差异，本轮病例变化均相对本轮实测零点计算。

## 方法选择

以固定预算表现为优先，{names[0]} 可进入独立队列复验。{peaks[0]} 的峰值仅作探索线索。以下模块相对指定对照未提高固定预算 Dice，不能据创新性宣称有效。{"、".join(title for a, b, title in methods if score(a) <= score(b) + 1e-5) or "本轮未见"}。建议预先固定无标签选点规则，用独立数据和多种子验证，再决定论文主方案。禁止把本轮 Test44 当作独立验证集。

## 图表

"""
    text = (
        text.replace("方法为 无", "方法为零")
        .replace("超过 N1 的方法为零", "超过 N1 的方法有 0 个")
        .replace("达到或超过 C2 的方法为零", "达到或超过 C2 的方法有 0 个")
    )
    for f in sorted(FIG.glob("*.png")):
        text += f"![{f.stem}](figures/{f.name})\n\n"
    write(SUMMARY / "FINAL_REPORT.md", text)
    write(
        SUMMARY / "PROJECT_STATUS.md",
        "# 分治实验台账\n\n"
        + table(
            ["实验", "迭代", "实际步数", "Git"],
            [
                [
                    k,
                    len(df),
                    int(df.steps.iloc[-1]),
                    (OUT / NAMES[k] / "git_commit.txt").read_text().strip(),
                ]
                for k, df in datasets.items()
            ],
        )
        + "\n\n训练和评估均已结束。数值与文件校验见 verification.json，结论见 FINAL_REPORT.md。\n",
    )


if __name__ == "__main__":
    from plots import FIG

    run()
