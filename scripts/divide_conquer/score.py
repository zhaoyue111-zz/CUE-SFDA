"""Offline-only, exact surface distances and fixed-reference regional accounting."""

from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import os
import sys
import time
import numpy as np
import pandas as pd
from scipy.ndimage import binary_erosion
from scipy.spatial import cKDTree
from common import CACHE, OUT, NAMES, read, write, sha, split
from cue_sfda.data import TargetVolumeStore
from nnunetv2.preprocessing.cropping.cropping import crop_to_nonzero
from train import slices

NODES = range(0, 601, 30)
METRICS = [
    "dice",
    "miou",
    "iou",
    "precision",
    "recall",
    "hd95",
    "asd",
    "predicted_voxels",
    "predicted_volume_mm3",
    "agreement",
    "seconds",
]
COUNTS = [
    "size",
    "tp",
    "fp",
    "tn",
    "fn",
    "orig_tp",
    "orig_fp",
    "orig_tn",
    "orig_fn",
    "recovered_fn",
    "removed_fp",
    "lost_tp",
    "lost_tn",
    "candidate_fn",
    "candidate_fp",
    "correct_fn",
    "correct_fp",
    "used_fn",
    "used_fp",
    "used_correct_fn",
    "used_correct_fp",
    "supervised",
    "protected",
]
RATIOS = dict(
    fn_recovery=("recovered_fn", "orig_fn"),
    fp_removal=("removed_fp", "orig_fp"),
    tp_damage=("lost_tp", "orig_tp"),
    tn_damage=("lost_tn", "orig_tn"),
    fn_accuracy=("correct_fn", "candidate_fn"),
    fp_accuracy=("correct_fp", "candidate_fp"),
    fn_coverage=("correct_fn", "orig_fn"),
    fp_coverage=("correct_fp", "orig_fp"),
    used_fn_accuracy=("used_correct_fn", "used_fn"),
    used_fp_accuracy=("used_correct_fp", "used_fp"),
    used_fn_coverage=("used_correct_fn", "orig_fn"),
    used_fp_coverage=("used_correct_fp", "orig_fp"),
    used_share=("supervised", "size"),
)


def rates(df):
    for key, (num, den) in RATIOS.items():
        df[key] = df[num] / df[den].replace(0, np.nan)
    return df


def metrics(p, g, spacing):
    a, b = int(p.sum()), int(g.sum())
    tp = int((p & g).sum())
    tn = p.size - a - b + tp
    eps = 1e-7
    if a and b:
        # Same pooled bidirectional six-connected surface as binary_metrics_full.
        def surface(x):
            return np.argwhere(x ^ binary_erosion(x)) * spacing

        x, y = surface(p), surface(g)
        distances = np.r_[cKDTree(x).query(y)[0], cKDTree(y).query(x)[0]]
        hd = float(np.percentile(distances, 95))
        asd = float(distances.mean())
    else:
        hd = asd = float("inf") if a + b else 0.0
    dice = (2 * tp + eps) / (a + b + eps) if b else float(a == 0)
    iou = (tp + eps) / (a + b - tp + eps) if b else float(a == 0)
    return dict(
        dice=dice,
        iou=iou,
        miou=(iou + (tn + eps) / (p.size - tp + eps)) / 2,
        precision=tp / a if a else float(b == 0),
        recall=(tp + eps) / (b + eps),
        hd95=hd,
        asd=asd,
        predicted_voxels=a,
        predicted_volume_mm3=float(a * np.prod(spacing)),
        gt_voxels=b,
        gt_volume_mm3=float(b * np.prod(spacing)),
        empty=int(a == 0),
        tp=tp,
        fp=a - tp,
        tn=tn,
        fn=b - tp,
    )


def prediction(d, mode, i, j, shape, group):
    if mode == "routed":
        mode = "shared" if group == "high" else "combined"
    with np.load(d / "predictions" / f"{i:04}_{mode}.npz") as z:
        return (
            np.unpackbits(z[str(j)], count=int(np.prod(shape)))
            .reshape(shape)
            .astype(bool)
        )


@lru_cache(None)
def inputs():
    meta = read(CACHE / "manifest.json")["rows"]
    train, test = split()
    return meta, train + test


def load_case(j):
    rows, cases = inputs()
    meta = rows[j]
    c = cases[j]
    store = TargetVolumeStore((192,) * 3)
    image, props = store.reader.read_images([str(c.image_path)])
    path = c.image_path.parent.parent / "labels" / c.name
    gt, gtprops = store.reader.read_seg(str(path))
    assert gt.shape == image.shape and np.allclose(
        gtprops["spacing"], props["spacing"], atol=1e-4
    )
    _, _, bbox = crop_to_nonzero(image, None)
    roi = tuple(slice(a, b) for a, b in bbox)
    return image[0], gt[0] == 1, roi, meta, c, store, sha(path)


@lru_cache(None)
def experiment(arm):
    d = OUT / NAMES[arm]
    rows = pd.read_csv(d / "training_curve.csv").fillna(-1).to_dict("records")
    times = {
        (r["mode"], r["iteration"]): r["seconds"] for r in read(d / "inference.json")
    }
    return d, read(d / "experiment_contract.json")["intervention"], rows, times


def history(j, m, case, store, shape, s, curve):
    # Earliest actual successful step for each training patch and supervision type.
    normal = np.full(shape, 601, "uint16")
    fn = normal.copy()
    fp = normal.copy()
    if j < 101:
        prefix = m["group"] + "_"
        low = m["group"] == "low"
        _, patches = store.sliding_window(case, 0.5)
        for row in curve:
            if not row["optimizer_step"] or row[prefix + "index"] != j:
                continue
            for mode, patch in zip(row[prefix + "gate_trace"], patches, strict=True):
                if mode == "S":
                    continue
                _, sl = slices(patch, m["roi"])
                i = row["iteration"]
                if mode == "N":
                    normal[sl] = np.minimum(normal[sl], i)
                if row["w_D"] > 0 and (low or s["high_directions"]):
                    fn[sl] = np.minimum(fn[sl], i)
                    if mode == "N":
                        fp[sl] = np.minimum(fp[sl], i)
    return normal, fn, fp


def count(x):
    return int(np.count_nonzero(x))


def score_case(item):
    arm, j = item
    d, s, curve, times = experiment(arm)
    _, gt, roi, m, c, store, gt_sha = load_case(j)
    high = m["group"] == "high"
    with np.load(CACHE / f"{j:03}.npz") as z:
        r, fn, fp, protect, soft = [z[k] for k in ("r", "fn", "fp", "protect", "soft")]
    g = gt[roi]
    assert r.shape == g.shape
    reference = soft >= 0.5
    normal, fn_step, fp_step = history(j, m, c, store, r.shape, s, curve)
    if high or not s["low_protect"]:
        protect[:] = False
    eligible = (r & ~protect) | (~r & high & s["high_weak"])
    cases, regions = [], []
    for mode in ["shared", "combined", "routed"] if s["dual"] else ["single"]:
        for i in NODES:
            p = prediction(d, mode, i, j, gt.shape, m["group"])
            z = p[roi]
            if i == 0:
                base = z.copy()
            data = metrics(p, gt, m["spacing"])
            data["agreement"] = (2 * count(z & reference) + 1e-7) / (
                count(z) + count(reference) + 1e-7
            )
            keys = dict(
                arm=arm,
                mode=mode,
                iteration=i,
                split=m["split"],
                group=m["group"],
                index=j,
            )
            cases.append(
                dict(
                    **keys,
                    **data,
                    seconds=times[mode, i][j],
                    gt_sha256=gt_sha,
                    recovered_fn=count(~base & g & z),
                    removed_fp=count(base & ~g & ~z),
                    lost_tp=count(base & g & ~z),
                    lost_tn=count(~base & ~g & z),
                )
            )
            actual_fn = fn & (fn_step <= i)
            actual_fp = fp & (fp_step <= i)
            trained = (eligible & (normal <= i)) | actual_fn | actual_fp
            for region, valid in zip("AB" if high else "CD", (r, ~r)):
                tp = valid & base & g
                tn = valid & ~base & ~g
                oldfn = valid & ~base & g
                oldfp = valid & base & ~g
                values = [
                    valid,
                    valid & z & g,
                    valid & z & ~g,
                    valid & ~z & ~g,
                    valid & ~z & g,
                    tp,
                    oldfp,
                    tn,
                    oldfn,
                    oldfn & z,
                    oldfp & ~z,
                    tp & ~z,
                    tn & z,
                    valid & fn,
                    valid & fp,
                    valid & fn & g,
                    valid & fp & ~g,
                    valid & actual_fn,
                    valid & actual_fp,
                    valid & actual_fn & g,
                    valid & actual_fp & ~g,
                    valid & trained,
                    valid & protect & (normal <= i),
                ]
                regions.append(
                    dict(
                        **keys,
                        region=region,
                        **dict(zip(COUNTS, map(count, values), strict=True)),
                    )
                )
    return cases, regions


def summary(df):
    rows = []
    for keys, x in df.groupby(["arm", "mode", "iteration", "split"]):
        row = dict(zip(["arm", "mode", "iteration", "split"], keys))
        row.update(n=len(x), empty=int(x["empty"].sum()))
        for k in METRICS:
            v = x[k].values
            finite = np.isfinite(v)
            if k in ("hd95", "asd"):
                row.update(
                    {
                        k + "_valid": sum(finite),
                        k + "_infinite": np.isinf(v).sum(),
                        k + "_invalid": np.isnan(v).sum(),
                    }
                )
            row[k] = v[finite].mean() if finite.any() else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def select(summary, d):
    selected = {}
    for mode, t in summary.groupby("mode"):
        train = t[t.split == "train"]
        test = t[t.split == "test"]

        def best(x, key):
            return int(x.loc[x[key].idxmax(), "iteration"])

        choices = dict(
            train_peak=best(train, "dice"),
            test_peak=best(test, "dice"),
            unlabeled=best(train[train.iteration > 0], "agreement"),
            final=600,
        )
        selected[mode] = {}
        for label, i in choices.items():
            ck = d / "checkpoints" / f"{i:04}.pt"
            selected[mode][label] = dict(
                iteration=i,
                path=str(ck),
                sha256=sha(ck),
                selection="test-selected exploratory peak"
                if label == "test_peak"
                else label,
                metrics=__import__("json").loads(
                    t[t.iteration == i].to_json(orient="records", double_precision=15)
                ),
            )
    return selected


def main(arm):
    d = OUT / NAMES[arm]
    for r in read(d / "inference.json"):
        if r["mode"] == "routed":
            continue
        assert (
            sha(d / "predictions" / f"{r['iteration']:04}_{r['mode']}.npz")
            == r["sha256"]
        )
    cases, regions = [], []
    with ProcessPoolExecutor(4) as pool:
        for j, (a, b) in enumerate(
            pool.map(score_case, [(arm, j) for j in range(145)])
        ):
            cases.extend(a)
            regions.extend(b)
            if j % 5 == 0:
                print(time.ctime(), "scored", j + 1, flush=True)
                write(
                    d / "heartbeat.json",
                    dict(
                        pid=os.getpid(),
                        phase="score",
                        case_count=j + 1,
                        time=time.time(),
                    ),
                )
    df = pd.DataFrame(cases)
    regional = pd.DataFrame(regions)
    totals = summary(df)
    assert len(df) == 145 * 21 * (3 if arm == "D4" else 1)
    group = (
        regional.groupby(["arm", "mode", "iteration", "split", "region"])[COUNTS]
        .sum()
        .reset_index()
    )
    for name, x in [
        ("metrics_per_case", df),
        ("metrics_summary", totals),
        ("regional_gt_audit", rates(regional)),
        ("regional_gt_summary", rates(group)),
    ]:
        write(d / (name + ".csv"), x.to_csv(index=False))
    write(d / "best_observed_checkpoint.json", select(totals, d))


if __name__ == "__main__":
    main(sys.argv[1])
