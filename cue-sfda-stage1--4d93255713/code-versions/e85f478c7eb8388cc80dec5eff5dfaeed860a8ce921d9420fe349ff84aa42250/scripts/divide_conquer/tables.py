"""Post hoc analysis. Never imported by the training or inference workers."""

import numpy as np
import pandas as pd
from common import OUT, CACHE, NAMES, SUMMARY, read, write
from score import NODES

TOL = 1e-5
PAIRS = [
    ("D0", "uniform"),
    ("D1", "D0"),
    ("D2a", "D1"),
    ("D2b", "D1"),
    ("D2", "D1"),
    ("D2", "D2a"),
    ("D2", "D2b"),
    ("gate", "D2"),
    ("pair", "D2"),
    ("D3", "pair"),
    ("D3", "D2"),
    ("D4", "capacity"),
    ("capacity", "D2"),
    ("D4", "D2"),
    ("D4", "D4.shared"),
    ("D4", "D4.combined"),
    ("D4.shared", "D2"),
    ("D4.combined", "D2"),
    ("D5", "D2"),
    ("D6", "D3"),
    ("D6", "D5"),
    ("D6", "D2"),
]


def save(name, df):
    write(SUMMARY / (name + ".csv"), df.to_csv(index=False))
    return df


def label(k, m):
    return k if m in ("single", "routed") else f"{k}.{m}"


def collect(file):
    parts = []
    for arm, name in NAMES.items():
        df = pd.read_csv(OUT / name / (file + ".csv"))
        assert set(df.arm) == {arm}
        df["method"] = df["mode"].map(lambda x: label(arm, x))
        parts.append(df)
    return pd.concat(parts, ignore_index=True)


def historical():
    legacy = OUT.parent
    rows = []
    mapping = {r["case_id"]: r["index"] for r in read(CACHE / "manifest.json")["rows"]}
    paired = []
    for method, d in [
        ("N1", legacy / "p3a_stage2_refreshed/N1"),
        ("C2", legacy / "101_44_fair_rerun/C2_NEW_PIXEL_IMAGE_N1"),
    ]:
        x = pd.read_csv(d / "metrics_summary.csv")
        x = x[x.group.isin(["train", "test"])].copy()
        x["method"] = method
        test = x[x.group == "test"]
        i = test.loc[test.mean_dice.idxmax(), "iteration"]
        x["test_selected"] = x.iteration == i
        rows.append(x)
        y = pd.read_csv(d / "metrics_per_case.csv")
        for selection, it in [("test_peak", i), ("final", 600)]:
            z = y[y.iteration == it].copy()
            z["index"] = z.case_id.map(mapping)
            assert z["index"].nunique() == len(z) == 145
            z["selection"] = selection
            z["method"] = method
            paired.append(z[["index", "method", "selection", "dice"]])
    hist = save("HISTORICAL_CURVES", pd.concat(rows, ignore_index=True))
    return hist, pd.concat(paired, ignore_index=True)


def stratify(df):
    rows = []
    for keys, x in df.groupby(["method", "selection", "split"]):
        for kind, col in [
            ("quality", "group"),
            ("initial", "bin"),
            ("volume", "volume_bin"),
            ("original_empty", "base_empty"),
            ("overall", "split"),
        ]:
            for group, y in x.groupby(col):
                delta = y.delta
                rows.append(
                    dict(
                        method=keys[0],
                        selection=keys[1],
                        split=keys[2],
                        stratum=kind,
                        group=group,
                        n=len(y),
                        base_dice=y.base_dice.mean(),
                        dice=y.dice.mean(),
                        mean_delta=delta.mean(),
                        median_delta=delta.median(),
                        improved=int((delta > TOL).sum()),
                        degraded=int((delta < -TOL).sum()),
                        unchanged=int((delta.abs() <= TOL).sum()),
                        improvement_rate=(delta > TOL).mean(),
                        damage_rate=(delta < -TOL).mean(),
                        recovered_foreground=int(
                            ((y.base_empty == 1) & (y.tp > 0)).sum()
                        ),
                        became_nonempty=int(
                            ((y.base_empty == 1) & (y["empty"] == 0)).sum()
                        ),
                        new_fp=int(y.lost_tn.sum()),
                        lost_tp=int(y.lost_tp.sum()),
                        fp=int(y.fp.sum()),
                        recall=y.recall.mean(),
                        precision=y.precision.mean(),
                    )
                )
    return pd.DataFrame(rows)


def summarize_training():
    gate = []
    datasets = {}
    for arm, name in NAMES.items():
        d = OUT / name
        df = pd.read_csv(d / "training_curve.csv")
        datasets[arm] = df
        summary = read(d / "training_summary.json")
        meta = read(CACHE / "manifest.json")["rows"]
        for group in ("high", "low"):
            prefix = group + "_"
            x = df[df[prefix + "index"].notna()]
            success = x[(x.optimizer_step == 1) & (x[prefix + "active"] > 0)]
            ids = set(success[prefix + "index"].astype(int))
            gate.append(
                dict(
                    arm=arm,
                    group=group,
                    draws=len(x),
                    successful_draws=len(success),
                    sampled_cases=x[prefix + "index"].nunique(),
                    effective_cases=len(ids),
                    sampled_empty=sum(
                        meta[int(j)]["empty"] for j in x[prefix + "index"].unique()
                    ),
                    effective_empty=sum(meta[j]["empty"] for j in ids),
                    all_skipped=int((x[prefix + "active"] == 0).sum()),
                    candidates_without_step=int(
                        (
                            (x[prefix + "fn_seen"] + x[prefix + "fp_seen"] > 0)
                            & (x.optimizer_step == 0)
                        ).sum()
                    ),
                    fn_only_patches=int(success[prefix + "fn_only"].sum()),
                    fn_only_updates=int(
                        (
                            (success[prefix + "fn_only"] > 0)
                            & (
                                success[prefix + "fn_only"]
                                == success[prefix + "active"]
                            )
                        ).sum()
                    ),
                    mixed_fn_updates=int((success[prefix + "fn_only"] > 0).sum()),
                    fn_used=success[prefix + "fn_used"].sum(),
                    fp_used=success[prefix + "fp_used"].sum(),
                    steps=summary["steps"],
                    peak_mb=summary["peak_mb"],
                    seconds_per_iteration=df.seconds.mean(),
                    seconds_per_step=df.seconds.sum() / summary["steps"],
                )
            )
    save("GATE_AUDIT", pd.DataFrame(gate))
    grad = []
    for arm in ("pair", "D3", "D6"):
        df = datasets[arm]
        z = df[df.valid_pair == 1]
        grad.append(
            dict(
                arm=arm,
                pairs=len(z),
                conflicts=z.conflict.sum(),
                conflict_rate=z.conflict.mean(),
                projection_count=df.projected.sum(),
                negative_after=int(
                    (z.dot_after < -1e-5 * z.norm_high * z.norm_low).sum()
                ),
                **z[["cosine", "norm_high", "norm_low", "norm_after", "adjustment"]]
                .mean()
                .to_dict(),
            )
        )
    save("GRADIENT_STATS", pd.DataFrame(grad))
    schedule = []
    for arm in ("D5", "D6"):
        x = datasets[arm]
        for a, b in [(1, 60), (61, 300), (301, 450), (451, 600)]:
            z = x[x.iteration.between(a, b)]
            schedule.append(
                dict(
                    arm=arm,
                    start=a,
                    end=b,
                    updates=z.optimizer_step.sum(),
                    **z[["w_A", "w_B", "w_C", "w_D"]].mean().to_dict(),
                    **z[["low_fn_seen", "low_fp_seen", "low_fn_used", "low_fp_used"]]
                    .sum()
                    .to_dict(),
                    **z[["high_grad_A", "high_grad_B", "low_grad_C", "low_grad_D"]]
                    .fillna(0)
                    .mean()
                    .to_dict(),
                )
            )
    save("CURRICULUM_STATS", pd.DataFrame(schedule))
    return datasets


def stability(cases):
    out = []
    for (method, split), x in cases.groupby(["method", "split"]):
        curve = x.groupby("iteration")[
            ["dice", "precision", "recall", "predicted_volume_mm3"]
        ].mean()
        curve["fp"] = x.groupby("iteration").fp.sum()
        near = curve.dice >= curve.dice.max() - 0.01
        longest = near.groupby((~near).cumsum()).sum().max()
        peak = curve.dice.idxmax()
        out.append(
            dict(
                method=method,
                split=split,
                peak=peak,
                peak_dice=curve.dice.max(),
                drop=curve.dice.max() - curve.dice.iloc[-1],
                late_mean=curve.dice.loc[450:].mean(),
                late_min=curve.dice.loc[450:].min(),
                late_fp_delta=curve.fp.loc[600] - curve.fp.loc[450],
                late_mean_fp=curve.fp.loc[450:].mean(),
                fp_peak=curve.fp.loc[peak],
                fp_final=curve.fp.loc[600],
                peak_to_final_fp=curve.fp.loc[600] - curve.fp.loc[peak],
                near_nodes=near.sum(),
                longest_nodes=longest,
                first_below_zero_after_peak=next(
                    (i for i in NODES if i > peak and curve.dice[i] < curve.dice[0]),
                    None,
                ),
            )
        )
    return save("STABILITY", pd.DataFrame(out))


def build():
    hist, hcases = historical()
    totals = collect("metrics_summary")
    cases = collect("metrics_per_case")
    regions = collect("regional_gt_summary")
    selections = []
    for arm, name in NAMES.items():
        for mode, sels in read(OUT / name / "best_observed_checkpoint.json").items():
            for sel, r in sels.items():
                selections.append(
                    dict(
                        method=label(arm, mode),
                        selection=sel,
                        iteration=r["iteration"],
                        checkpoint=r["path"],
                        sha256=r["sha256"],
                        rule=r["selection"],
                    )
                )
    choices = pd.DataFrame(selections)
    join = ["method", "iteration"]
    totals["checkpoint"] = totals.apply(
        lambda r: str(OUT / NAMES[r.arm] / "checkpoints" / f"{r.iteration:04}.pt"),
        axis=1,
    )
    save("ALL_RESULTS", totals)
    selected = totals.drop(columns="checkpoint").merge(choices, on=join)
    save(
        "BEST_OBSERVED_RESULTS",
        selected[selected.selection.isin(["test_peak", "train_peak"])],
    )
    save("FIXED_BUDGET_RESULTS", selected[selected.selection == "final"])
    save("UNLABELED_RESULTS", selected[selected.selection == "unlabeled"])
    save("PIXEL_REGION_RESULTS", regions)
    save("SELECTED_REGIONS", regions.merge(choices, on=join))
    zero = cases[cases.iteration == 0][["method", "index", "dice", "empty"]].rename(
        columns=dict(dice="base_dice", empty="base_empty")
    )
    delta = cases.merge(zero, on=["method", "index"], validate="many_to_one")
    delta["delta"] = delta.dice - delta.base_dice
    delta["bin"] = pd.cut(
        delta.base_dice,
        [-0.01, 0.1, 0.5, 0.8, 1.01],
        right=False,
        labels=["0-.1", ".1-.5", ".5-.8", ".8-1"],
    ).astype(str)
    delta["volume_bin"] = pd.cut(
        delta.gt_volume_mm3,
        [-1, 10000, 50000, np.inf],
        right=False,
        labels=["small", "medium", "large"],
    ).astype(str)
    chosen = delta.merge(choices, on=join)
    save("PAIRED_CASE_DELTAS", chosen)
    strata = save("HIGH_LOW_CASE_RESULTS", stratify(chosen))
    save(
        "QUALITY_CURVES",
        delta.groupby(["method", "split", "group", "iteration"])[
            ["dice", "delta", "lost_tp", "lost_tn"]
        ]
        .mean()
        .reset_index(),
    )
    abl = []
    contrasts = []
    for a, b in PAIRS + [(k, h) for k in choices.method.unique() for h in ("N1", "C2")]:
        historical_control = b in ("N1", "C2")
        left = chosen[chosen.method == a]
        other = hcases if historical_control else chosen
        right = other[other.method == b][["index", "selection", "dice"]].rename(
            columns={"dice": "control_dice"}
        )
        z = left.merge(right, on=["index", "selection"], validate="one_to_one")
        z["control"] = b
        z["difference"] = z.dice - z.control_dice
        contrasts.append(
            z[
                [
                    "method",
                    "control",
                    "selection",
                    "iteration",
                    "split",
                    "index",
                    "group",
                    "dice",
                    "control_dice",
                    "difference",
                ]
            ]
        )
        for (sel, split), x in z.groupby(["selection", "split"]):
            v = x.difference
            abl.append(
                dict(
                    method=a,
                    control=b,
                    selection=sel,
                    split=split,
                    n=len(x),
                    dice=x.dice.mean(),
                    control_dice=x.control_dice.mean(),
                    mean=v.mean(),
                    median=v.median(),
                    improved=(v > TOL).sum(),
                    unchanged=(v.abs() <= TOL).sum(),
                    degraded=(v < -TOL).sum(),
                    high_delta=x[x.group == "high"].difference.mean(),
                    low_delta=x[x.group == "low"].difference.mean(),
                )
            )
    save("PAIRED_ABLATIONS", pd.concat(contrasts, ignore_index=True))
    ablation = save("ABLATION_RESULTS", pd.DataFrame(abl))
    stable = stability(cases)
    datasets = summarize_training()
    return totals, selected, chosen, strata, ablation, stable, datasets, hist
