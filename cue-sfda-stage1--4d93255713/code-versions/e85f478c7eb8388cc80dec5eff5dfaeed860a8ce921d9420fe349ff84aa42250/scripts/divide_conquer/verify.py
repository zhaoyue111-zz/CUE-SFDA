"""Independent execution, artifact and numerical reconciliation checks."""

import numpy as np
import pandas as pd
import torch
import yaml
from PIL import Image
from common import OUT, SUMMARY, CACHE, NAMES, sha, read, write, split
from score import NODES, COUNTS, METRICS
from protocol import settings
from train import plan


def check(arm):
    d = OUT / NAMES[arm]
    assert read(d / "status.json")["phase"] == "completed"
    for f in [
        "command.txt",
        "training.log",
        "git_commit.txt",
        "resolved_config.yaml",
        "training_curve.csv",
        "training_summary.json",
        "experiment_contract.json",
        "best_observed_checkpoint.json",
        "regional_gt_audit.csv",
        "regional_gt_summary.csv",
        "metrics_per_case.csv",
        "metrics_summary.csv",
        "inference.json",
    ]:
        assert (d / f).stat().st_size > 0, (arm, f)
    c = read(d / "experiment_contract.json")
    s = settings(arm)
    assert c == yaml.safe_load((d / "resolved_config.yaml").read_text())
    assert c["intervention"] == s and c["manifest"] == sha(CACHE / "manifest.json")
    curve = pd.read_csv(d / "training_curve.csv")
    summary = read(d / "training_summary.json")
    assert curve.iteration.tolist() == list(range(1, 601))
    assert (
        summary["steps"]
        == curve.optimizer_step.sum()
        == summary["shared_steps"] + summary["correction_steps"]
        > 0
    )
    assert summary["ema"] == summary["steps"] // 100
    assert np.isfinite(curve.gradient_norm).all() and curve.seconds.min() > 0
    meta = read(CACHE / "manifest.json")["rows"]
    batches = plan(split()[0], {m["case_id"]: m["group"] for m in meta[:101]}, s)
    for idx, batch in enumerate(batches):
        for j, k in batch:
            group = meta[j]["group"]
            row = curve.iloc[idx]
            assert (
                row[group + "_index"] == j
                and row[group + "_partner"] == k
                and j < 101
                and k < 101
            )
            trace = row[group + "_gate_trace"]
            assert len(trace) == meta[j]["patches"] and row[group + "_active"] == len(
                trace
            ) - trace.count("S")
            if "F" in trace:
                assert arm == "gate" and group == "low" and meta[j]["fn"] > 0
    if arm == "D4":
        assert (
            summary["correction_steps"] > 0
            and summary["parameters"]["correction"] == summary["parameters"]["shared"]
        )
    if s["projection"]:
        assert (curve.projected == 1).any()
        assert (
            curve.dot_after >= -1e-5 * curve.norm_high * curve.norm_low - 1e-8
        ).all()
    if s["curriculum"]:
        t = np.arange(600) / 599
        assert np.allclose(curve.w_D, np.clip((t - 0.1) / 0.4, 0, 1))
        assert np.allclose(curve.w_B, 0.02 + 0.08 * t) and np.allclose(
            curve.w_C, 0.25 + 0.75 * t
        )
    hashes = {}
    for i in NODES:
        ck = d / "checkpoints" / f"{i:04}.pt"
        hashes[i] = sha(ck)
        assert hashes[i] == ck.with_suffix(".sha256").read_text()
        state = torch.load(ck, map_location="cpu", weights_only=False)
        assert state["contract"] == sha(d / "experiment_contract.json") and state[
            "iteration"
        ] == i == len(state["rows"])
        assert all(torch.isfinite(p).all() for p in state["student"] + state["teacher"])
        if i:
            assert state["rows"][-1]["steps"] == curve.steps.iloc[i - 1]
            assert state["optimizer"]["state"]
        else:
            initial = state["student"]
    assert any(
        not torch.equal(a, b) for a, b in zip(initial, state["student"], strict=True)
    )
    modes = {"shared", "combined", "routed"} if arm == "D4" else {"single"}
    inference = read(d / "inference.json")
    assert {(r["mode"], r["iteration"]) for r in inference} == {
        (m, i) for m in modes for i in NODES
    }
    for record in inference:
        mode = record["mode"]
        if mode == "routed":
            continue
        i = record["iteration"]
        path = d / "predictions" / f"{i:04}_{mode}.npz"
        assert record["checkpoint_sha256"] == hashes[i] and record["sha256"] == sha(
            path
        )
        assert len(record["seconds"]) == 145
        with np.load(path) as z:
            assert set(z.files) == set(map(str, range(145)))
    cases = pd.read_csv(d / "metrics_per_case.csv")
    metrics = pd.read_csv(d / "metrics_summary.csv")
    regions = pd.read_csv(d / "regional_gt_audit.csv")
    pixel = pd.read_csv(d / "regional_gt_summary.csv")
    assert len(cases) == 145 * 21 * len(modes) == len(regions) // 2 and len(
        metrics
    ) == 42 * len(modes)
    assert set(cases["mode"]) == modes and set(cases.iteration) == set(NODES)
    assert not cases.duplicated(["mode", "iteration", "index"]).any()
    assert cases.groupby(["mode", "iteration"])["index"].nunique().eq(145).all()
    assert (cases.split.eq("train") == (cases["index"] < 101)).all()
    assert np.allclose(
        cases.dice,
        np.where(
            cases.gt_voxels == 0,
            cases.predicted_voxels == 0,
            (2 * cases.tp + 1e-7) / (cases.predicted_voxels + cases.gt_voxels + 1e-7),
        ),
    )
    for x in [regions, pixel]:
        assert (x.tp + x.fp + x.tn + x.fn == x["size"]).all()
        assert (x.tp == x.orig_tp + x.recovered_fn - x.lost_tp).all()
        assert (x.fp == x.orig_fp + x.lost_tn - x.removed_fp).all()
        assert (x.used_fn <= x.candidate_fn).all() and (
            x.used_fp <= x.candidate_fp
        ).all()
        assert x[x.split == "test"].supervised.sum() == 0
    keys = ["mode", "iteration", "split", "region"]
    pd.testing.assert_frame_equal(
        regions.groupby(keys)[COUNTS].sum().sort_index(),
        pixel.set_index(keys)[COUNTS].sort_index(),
    )
    best = read(d / "best_observed_checkpoint.json")
    for mode in modes:
        m = metrics[metrics["mode"] == mode]
        for sp, n in [("train", 101), ("test", 44)]:
            x = cases[(cases["mode"] == mode) & (cases.split == sp)]
            y = m[m.split == sp].set_index("iteration").sort_index()
            assert (y.n == n).all() and len(y) == 21
            assert np.allclose(x.groupby("iteration")["empty"].sum(), y["empty"])
            for k in METRICS:
                data = x[k].replace([np.inf, -np.inf], np.nan)
                agg = data.groupby(x.iteration).mean()
                assert np.allclose(agg, y[k], equal_nan=True), (arm, k)
                if k in ("hd95", "asd"):
                    assert np.allclose(
                        data.groupby(x.iteration).count(), y[k + "_valid"]
                    )
                    assert np.allclose(
                        np.isinf(x[k]).groupby(x.iteration).sum(), y[k + "_infinite"]
                    )
                    assert (
                        y[k + "_valid"] + y[k + "_invalid"] + y[k + "_infinite"] == n
                    ).all()
            assert best[mode][sp + "_peak"]["iteration"] == y.dice.idxmax()
            if sp == "train":
                assert (
                    best[mode]["unlabeled"]["iteration"]
                    == y.loc[30:].agreement.idxmax()
                )
        for selected in best[mode].values():
            assert hashes[selected["iteration"]] == selected["sha256"]
    print("verified", arm, len(cases), summary["steps"], flush=True)
    return dict(
        predictions=len(cases),
        iterations=len(curve),
        checkpoints=hashes,
        steps=summary["steps"],
    )


def main():
    out = {k: check(k) for k in NAMES}
    tr = lambda k: pd.read_csv(OUT / NAMES[k] / "training_curve.csv")
    a, b = tr("D3"), tr("pair")
    for k in [
        "high_index",
        "low_index",
        "high_partner",
        "low_partner",
        "optimizer_step",
        "high_active",
        "low_active",
    ]:
        assert np.array_equal(a[k], b[k]), (k, int((a[k] != b[k]).sum()))
    assert (
        read(OUT / NAMES["capacity"] / "training_summary.json")["parameters"]["shared"]
        == 2 * read(OUT / NAMES["D4"] / "training_summary.json")["parameters"]["shared"]
    )
    files = [
        "EXPERIMENT_MATRIX",
        "ALL_RESULTS",
        "BEST_OBSERVED_RESULTS",
        "FIXED_BUDGET_RESULTS",
        "ABLATION_RESULTS",
        "HIGH_LOW_CASE_RESULTS",
        "PIXEL_REGION_RESULTS",
        "PAIRED_CASE_DELTAS",
        "UNLABELED_RESULTS",
    ]
    for file in files:
        table = pd.read_csv(SUMMARY / (file + ".csv"))
        assert len(table) > 0
    assert len(pd.read_csv(SUMMARY / "ALL_RESULTS.csv")) == 15 * 42
    for f in ["FINAL_REPORT", "PROJECT_STATUS", "BUGFIX_LOG", "FAILURE_LOG"]:
        assert (SUMMARY / (f + ".md")).stat().st_size > 0
    figs = list((SUMMARY / "figures").glob("*.png"))
    assert len(figs) == 10
    for path in figs:
        with Image.open(path) as img:
            assert min(img.size) > 400
            img.verify()
    write(
        SUMMARY / "verification.json",
        dict(
            arms=out,
            summary={
                p.name: sha(p) for p in SUMMARY.iterdir() if p.suffix in [".md", ".csv"]
            },
            figures={p.name: sha(p) for p in figs},
        ),
    )
    print("Verified suite", len(out))


if __name__ == "__main__":
    main()
