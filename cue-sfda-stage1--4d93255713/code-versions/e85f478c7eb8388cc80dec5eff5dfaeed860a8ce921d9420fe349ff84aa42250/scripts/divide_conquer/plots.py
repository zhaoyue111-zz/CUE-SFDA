"""Figures generated solely from complete evaluation tables and original image slices."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from common import OUT, NAMES, SUMMARY
from score import load_case, prediction

FIG = SUMMARY / "figures"
TEAL = "#0e7474"
RED = "#bc482b"
BLUE = "#334e86"
GOLD = "#db9738"
COLORS = [TEAL, RED, BLUE, GOLD]


def finish(fig, name):
    fig.tight_layout(pad=1.4)
    fig.savefig(FIG / f"{name}.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def examples(chosen):
    # Fixed-budget winner by cohort mean. Display the largest gain, median and largest loss.
    final = chosen[(chosen.selection == "final") & (chosen.split == "test")]
    method = final.groupby("method").dice.mean().idxmax()
    x = final[final.method == method].sort_values("delta")
    fig, axes = plt.subplots(3, 3, figsize=(10, 10))
    audit = []
    for row, pos in enumerate([-1, len(x) // 2, 0]):
        item = x.iloc[pos]
        j = int(item["index"])
        img, gt, _, meta, *_ = load_case(j)
        d = OUT / NAMES[item.arm]
        masks = [
            prediction(d, item["mode"], i, j, gt.shape, meta["group"]) for i in [0, 600]
        ]
        k = int(np.argmax(gt.sum(axis=(1, 2))))
        audit.append(dict(method=method, index=j, slice=k, delta=item.delta))
        low, high = np.percentile(img[k], [1, 99.5])
        for col, title in enumerate(
            ["GT", f"Source  {item.base_dice:.3f}", f"{method} @600  {item.dice:.3f}"]
        ):
            ax = axes[row, col]
            ax.imshow(img[k], cmap="gray", vmin=low, vmax=high)
            if gt[k].any():
                ax.contour(gt[k], levels=[0.5], colors=["#26ebbb"], linewidths=1)
            if col and masks[col - 1][k].any():
                ax.contour(
                    masks[col - 1][k], levels=[0.5], colors=["#ff785a"], linewidths=1
                )
            ax.set_title(title)
            ax.set_xticks([])
            ax.set_yticks([])
            if col == 0:
                ax.set_ylabel(f"Test {j - 100}  Δ {item.delta:+.3f}")
    fig.suptitle(
        "Reference in green, prediction in orange   /   volume Dice, largest GT slice"
    )
    finish(fig, "10_examples")
    pd.DataFrame(audit).to_csv(FIG / "slices.csv", index=False)


def figures(totals, selected, chosen, strata, ablation, stable, datasets, hist):
    FIG.mkdir(exist_ok=True)
    plt.rcParams.update(
        {
            "axes.spines.top": False,
            "axes.spines.right": False,
            "font.size": 9,
            "axes.titleweight": "bold",
            "axes.grid": True,
            "grid.alpha": 0.2,
            "axes.axisbelow": True,
            "axes.prop_cycle": plt.cycler(color=COLORS),
        }
    )
    test = totals[totals.split == "test"]
    peak = selected[
        (selected.selection == "test_peak") & (selected.split == "test")
    ].sort_values("dice")
    fig, ax = plt.subplots(figsize=(9, 6))
    bars = ax.barh(peak.method, peak.dice, color=TEAL)
    ax.bar_label(bars, fmt="%.5f", padding=3)
    ax.set_xlim(0, max(0.43, peak.dice.max() + 0.055))
    for n, v, c in [("N1", 0.37742, BLUE), ("C2", 0.383058, RED)]:
        ax.axvline(v, color=c, ls="--", label=n)
    ax.set_title("Test44   /   test-selected exploratory peak")
    ax.legend(loc="lower left")
    finish(fig, "01_peaks")
    fig, axes = plt.subplots(5, 3, figsize=(14, 15), sharex=True, sharey=True)
    for ax, method in zip(axes.flat, peak.method, strict=True):
        y = test[test.method == method]
        for k in ("dice", "precision", "recall"):
            ax.plot(y.iteration, y[k], label=k)
        ax.set_title(method)
        ax.set_ylim(0, 1)
    axes[0, 0].legend(ncol=3, fontsize=8)
    fig.suptitle("Test44   /   student trajectory at every 30 iterations")
    finish(fig, "02_curves")
    sub = strata[(strata.split == "test") & (strata.selection == "final")]
    for k, col, title, name in [
        ("quality", "dice", "Initial quality group", "03_groups"),
        ("initial", "mean_delta", "Initial Dice interval", "04_strata"),
    ]:
        tab = sub[sub.stratum == k].pivot(index="method", columns="group", values=col)
        if k == "initial":
            tab = tab.reindex(columns=["0-.1", ".1-.5", ".5-.8", ".8-1"])
        fig, ax = plt.subplots(figsize=(12, 5))
        tab.plot.bar(ax=ax, color=COLORS, width=0.82, rot=35)
        ax.set_title(f"Test44 @600   /   {title}")
        ax.set_ylabel(col)
        finish(fig, name)
    regions = pd.read_csv(SUMMARY / "PIXEL_REGION_RESULTS.csv")
    r = regions[(regions.split == "test") & (regions.iteration == 600)]
    fig, axes = plt.subplots(2, 2, figsize=(15, 8))
    for ax, key in zip(axes.flat, ["recovered_fn", "removed_fp", "lost_tp", "lost_tn"]):
        r.pivot(index="method", columns="region", values=key).plot.bar(
            ax=ax, stacked=True, color=COLORS, rot=45
        )
        ax.set_title(key + "   /   Test44 @600, voxels")
    finish(fig, "05_changes")
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    q = sub[(sub.stratum == "quality") & (sub.group == "high")].set_index("method")
    for ax, df, key in [
        (axes[0], q, "damage_rate"),
        (axes[1], r[r.region == "A"].set_index("method"), "tp_damage"),
    ]:
        df[key].plot.barh(ax=ax, color=BLUE)
        ax.set_title("High quality @600   /   " + key)
    finish(fig, "06_preservation")
    fig, axes = plt.subplots(2, 2, figsize=(12, 7))
    for k in ["pair", "D3", "D6"]:
        z = datasets[k]
        axes[0, 0].hist(
            z.cosine.dropna(), alpha=0.5, bins=np.linspace(-1, 1, 26), label=k
        )
        axes[0, 1].plot(
            z.iteration,
            z.conflict.cumsum() / z.valid_pair.cumsum().replace(0, np.nan),
            label=k,
        )
        axes[1, 0].plot(z.iteration, z.adjustment.rolling(30).mean(), label=k)
    z = datasets["D3"]
    for v in ("norm_high", "norm_low", "norm_after"):
        axes[1, 1].plot(z.iteration, z[v].rolling(30).mean(), label=v)
    for ax, t in zip(
        axes.flat,
        [
            "Gradient cosine",
            "Conflict rate to date",
            "Mean adjustment, 30 updates",
            "D3 mean norm, 30 updates",
        ],
    ):
        ax.set_title(t)
        ax.legend()
    finish(fig, "07_projection")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for method in ["D4.shared", "D4.combined", "D4", "capacity"]:
        y = test[test.method == method]
        for ax, k in zip(axes, ["dice", "precision"]):
            ax.plot(y.iteration, y[k], label=method)
            ax.set_title("Test44   /   " + k)
            ax.legend()
    finish(fig, "08_adapters")
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    z = datasets["D5"]
    for k in "ABCD":
        axes[0, 0].plot(z.iteration, z["w_" + k], label=k)
    for method in ["D2", "D5", "D6", "D3"]:
        y = test[test.method == method]
        for ax, k in zip(
            list(axes.flat)[1:], ["dice", "predicted_volume_mm3", "precision"]
        ):
            ax.plot(y.iteration, y[k], label=method)
            ax.set_title("Test44   /   " + k)
    axes[0, 0].set_title("Curriculum weights")
    for ax in axes.flat:
        ax.legend()
    finish(fig, "09_curriculum")
    examples(chosen)
