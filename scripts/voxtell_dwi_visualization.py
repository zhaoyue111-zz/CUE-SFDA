#!/usr/bin/env python3
"""Create anonymous, selected-case VoxTell DWI research visualizations.

This is an inference and reporting script only. It loads the frozen historical
checkpoints named below and never constructs an optimizer or starts training.
"""
from __future__ import annotations

import concurrent.futures
import csv
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgba
from matplotlib.cm import ScalarMappable
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
OUT = ROOT / "outputs/voxtell_dwi_20270105_visualization"
DATA = Path("/data/hilab/datasets/WCH_MRI145/DWI")
SAME = ROOT / "outputs/voxtell_dwi_same_location_20261226"
SPLIT = ROOT / "outputs/voxtell_dwi_dual_lora_20261227"
WHOLE = ROOT / "outputs/voxtell_whole_liver_20261228"
PROMPT_LIVER = ROOT / "outputs/voxtell_dwi_liver_prompt_test"
TRANSFER = Path("/home/ubuntu/zy/codex-agent-data/projects/cue-sfda-stage1-whole-liver-transfer--e60b41c827/tasks/voxtell-whole-liver-dual-lora-transfer/20261228-222542--f1165d6c")
RAW_VIEW = SAME / "assets/hcc/raw_views/probabilities"
RAW_SUP = SAME / "assets/hcc/raw/supervision"
MODEL_GROUPS = ["DWI_J", "DWI_R", "DWI_P", "DWI_P_Split"]
HCC_MEANS = {"Raw VoxTell": .2834369891, "J": .3535532121, "R": .3661937641,
             "P": .3893661128, "P-Split": .4011095845}
LIVER_MEANS = {"B0": .7333529086, "B1": .7333682785, "B4": .7329985671}
UNC_VMAX = .10

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9,
                     "axes.titlesize": 10, "figure.facecolor": "white",
                     "savefig.facecolor": "white", "text.color": "black",
                     "axes.labelcolor": "black", "xtick.color": "black",
                     "ytick.color": "black"})


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_csv(path: Path) -> dict[str, dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    key = "case" if rows and "case" in rows[0] else "case_id"
    return {str(r[key]): r for r in rows}


def as_float(row: dict, key: str, default=0.0) -> float:
    try:
        return float(row[key])
    except (KeyError, TypeError, ValueError):
        return float(default)


def dice(pred: np.ndarray, gt: np.ndarray) -> float:
    p, g = np.asarray(pred, bool), np.asarray(gt, bool)
    if p.shape != g.shape:
        raise ValueError(f"Prediction and GT geometry mismatch: {p.shape} vs {g.shape}")
    denom = int(p.sum()) + int(g.sum())
    return (2.0 * int(np.logical_and(p, g).sum()) / denom) if denom else 1.0


def load_case_roi(name: str, label_dir: str = "labels"):
    from nnunetv2.imageio.nibabel_reader_writer import NibabelIOWithReorient
    from nnunetv2.preprocessing.cropping.cropping import crop_to_nonzero
    reader = NibabelIOWithReorient()
    image, props = reader.read_images([str(DATA / "images" / name)])
    gt, gt_props = reader.read_seg(str(DATA / label_dir / name))
    if image.shape != gt.shape or not np.allclose(
            props["nibabel_stuff"]["original_affine"],
            gt_props["nibabel_stuff"]["original_affine"], atol=1e-5):
        raise ValueError("Reoriented DWI and label geometry differs")
    cropped_image, cropped_gt, box = crop_to_nonzero(image, gt)
    return cropped_image[0].astype(np.float32), cropped_gt[0] > 0, props, box


def crop_prediction_to_roi(pred: np.ndarray, box) -> np.ndarray:
    # `box` comes from crop_to_nonzero using the exact same reoriented source DWI.
    spatial = tuple(slice(int(a), int(b)) for a, b in box)
    array = np.asarray(pred, dtype=bool)
    cropped = array[(slice(None), *spatial)] if array.ndim == 4 else array[spatial]
    return np.squeeze(cropped)


def raw_probability(name: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    path = RAW_VIEW / (name[:-7] + ".npz")
    with np.load(path, allow_pickle=False) as z:
        return (z["original"][0].astype(np.float32), z["prompt_views"].astype(np.float32),
                z["image_views"].astype(np.float32))


def raw_stats(name: str, gt: np.ndarray) -> tuple[np.ndarray, dict]:
    prob, _, _ = raw_probability(name)
    pred = prob >= .5
    if pred.shape != gt.shape:
        raise ValueError("Cached raw VoxTell probability is not aligned with Validation44 GT")
    tp = int((pred & gt).sum())
    fp = int((pred & ~gt).sum())
    fn = int((~pred & gt).sum())
    return pred, {"dice": dice(pred, gt), "tp": tp, "fp": fp, "fn": fn,
                  "predicted_voxels": int(pred.sum()), "gt_voxels": int(gt.sum())}


def selected_slice(gt: np.ndarray) -> int:
    area = gt.sum(axis=(1, 2))
    return int(np.argmax(area)) if area.any() else int(gt.shape[0] // 2)


def source_hash_info(path: Path) -> dict:
    cfg = json.loads(path.read_text(encoding="utf-8"))
    return {"config_path": str(path), "config_hash": cfg.get("config_hash"),
            "asset_hash": cfg.get("asset_hash"), "source_snapshot_identity": cfg.get("source_snapshot_identity"),
            "source_snapshot_dir": cfg.get("source_snapshot_dir"),
            "prompt": cfg.get("model", {}).get("prompt"), "group": cfg.get("group"),
            "patch_size": cfg.get("data", {}).get("patch_size"),
            "tile_step_size": cfg.get("evaluation", {}).get("tile_step_size"),
            "threshold": cfg.get("evaluation", {}).get("threshold")}


def run_replay(config: Path, checkpoint: Path, route: Path, alias_to_name: dict[str, str],
               output: Path, gpu: int) -> dict[str, str]:
    work = OUT / ".work"
    if output.is_dir() and not output.is_symlink() and all(
            (output / f"{alias}.npy").is_file() and not (output / f"{alias}.npy").is_symlink()
            for alias in alias_to_name):
        return {alias: str(output / f"{alias}.npy") for alias in alias_to_name}
    request = work / f"request_{output.name}.json"
    request.write_text(json.dumps([{"alias": a, "case": n} for a, n in alias_to_name.items()]),
                       encoding="utf-8")
    cmd = [sys.executable, str(ROOT / "scripts/voxtell_dwi_visualization_worker.py"),
           "--config", str(config), "--checkpoint", str(checkpoint), "--route", str(route),
           "--cases", str(request), "--output", str(output), "--gpu", str(gpu)]
    child_env = os.environ.copy()
    child_env["MKL_THREADING_LAYER"] = "GNU"
    completed = subprocess.run(cmd, cwd=ROOT, env=child_env, text=True,
                               capture_output=True, check=False)
    if completed.returncode:
        # Do not persist raw case names that can appear in dependency tracebacks.
        message = completed.stderr[-6000:]
        for name in alias_to_name.values():
            message = message.replace(name, "ANON_CASE")
        raise RuntimeError(f"Selected frozen-checkpoint inference failed ({output.name}, rc={completed.returncode}):\n{message}")
    result = {}
    for alias in alias_to_name:
        p = output / f"{alias}.npy"
        if not p.is_file() or p.is_symlink():
            raise FileNotFoundError("Inference replay omitted an anonymous selected-case mask")
        result[alias] = str(p)
    return result


def replay_parallel(jobs: list[dict]) -> dict[str, dict[str, str]]:
    result = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        futures = {}
        for index, job in enumerate(jobs):
            gpu = index % 2
            fut = pool.submit(run_replay, job["config"], job["checkpoint"], job["route"],
                              job["alias_to_name"], job["output"], gpu)
            futures[fut] = job["name"]
        for fut in concurrent.futures.as_completed(futures):
            result[futures[fut]] = fut.result()
    return result


def mask_overlay(ax, image, mask, color="#00a6a6", aspect=1.0, alpha=.42, contour=True):
    ax.imshow(image, cmap="gray", vmin=np.percentile(image, 1), vmax=np.percentile(image, 99),
              origin="lower", aspect=aspect)
    if np.asarray(mask).any():
        rgba = np.zeros((*mask.shape, 4), dtype=float)
        rgba[..., :3] = to_rgba(color)[:3]
        rgba[..., 3] = np.asarray(mask, bool) * alpha
        ax.imshow(rgba, origin="lower", aspect=aspect)
        if contour:
            ax.contour(np.asarray(mask, float), levels=[.5], colors=[color], linewidths=.75,
                       origin="lower")
    ax.set_axis_off()


def error_overlay(ax, image, pred, gt, aspect=1.0):
    ax.imshow(image, cmap="gray", vmin=np.percentile(image, 1), vmax=np.percentile(image, 99),
              origin="lower", aspect=aspect)
    tp, fp, fn = np.asarray(pred, bool) & gt, np.asarray(pred, bool) & ~gt, ~np.asarray(pred, bool) & gt
    rgba = np.zeros((*gt.shape, 4), float)
    colors = ((tp, "#11a655"), (fp, "#e31a1c"), (fn, "#2374c6"))
    for region, color in colors:
        rgba[..., :3][region] = to_rgba(color)[:3]
        rgba[..., 3][region] = .82
    ax.imshow(rgba, origin="lower", aspect=aspect)
    ax.set_axis_off()


def region_overlay(ax, image, region, color, aspect=1.0, errors=None):
    mask_overlay(ax, image, region, color=color, alpha=.55, aspect=aspect, contour=True)
    if errors is not None and np.asarray(errors).any():
        ax.contour(np.asarray(errors, float), levels=[.5], colors=["#e31a1c" if color == "#00a6a6" else "#2374c6"],
                   linewidths=1.15, origin="lower")


def save_case_row(path: Path, image, gt, panels: list[tuple[str, str, np.ndarray]],
                  slice_index: int, aspect=1.0, banner: str | None = None, kind="seg"):
    n = 2 + len(panels)
    fig, axes = plt.subplots(1, n, figsize=(2.55 * n, 3.5), constrained_layout=True)
    if banner:
        fig.suptitle(banner, fontsize=13, fontweight="bold")
    im2 = image[slice_index]
    gt2 = gt[slice_index]
    for ax, title, data in zip(axes[:2], ["DWI", f"GT · z={slice_index}"], [None, gt2]):
        if data is None:
            ax.imshow(im2, cmap="gray", vmin=np.percentile(im2, 1), vmax=np.percentile(im2, 99),
                      origin="lower", aspect=aspect)
            ax.set_axis_off()
        else:
            mask_overlay(ax, im2, data, color="#f2bd39", aspect=aspect)
        ax.set_title(title)
    for ax, (title, typ, data) in zip(axes[2:], panels):
        if typ == "error":
            error_overlay(ax, im2, data[0][slice_index], data[1][slice_index], aspect)
        elif typ == "heat":
            ax.imshow(data[slice_index], cmap="magma", vmin=0, vmax=UNC_VMAX,
                      origin="lower", aspect=aspect)
            ax.set_axis_off()
        elif typ == "region":
            region_overlay(ax, im2, data[0][slice_index], data[1], aspect,
                           data[2][slice_index] if len(data) > 2 else None)
        else:
            mask_overlay(ax, im2, data[slice_index], color="#00a6a6", aspect=aspect)
        ax.set_title(title)
    if any(t == "heat" for _, t, _ in panels):
        sm = ScalarMappable(cmap="magma", norm=plt.Normalize(0, 1))
        cbar = fig.colorbar(sm, ax=axes.tolist(), fraction=.012, pad=.012)
        cbar.set_label(f"Uncertainty · shared 0 to {UNC_VMAX:.2f} (clipped)")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def save_montage(path: Path, cases: list[dict], columns: list[str], panel_fn,
                 rows_per_page=None, title=None, dpi=220, heat_vmax=None):
    nrows, ncols = len(cases), len(columns)
    fig, axes = plt.subplots(nrows, ncols, figsize=(2.05 * ncols, 2.15 * nrows),
                             squeeze=False, constrained_layout=True)
    if title:
        fig.suptitle(title, fontsize=15, fontweight="bold")
    for ri, case in enumerate(cases):
        for ci, col in enumerate(columns):
            ax = axes[ri, ci]
            panel_fn(ax, case, col)
            if ri == 0 and col not in {"Raw VoxTell", "J", "R", "P", "P-Split",
                                       "B0", "B1", "B4", "HCC-P-Split→Liver"}:
                ax.set_title(col, fontsize=10, fontweight="bold")
            if ci == 0:
                ax.text(-.08, .5, case["alias"], transform=ax.transAxes, rotation=90,
                        va="center", ha="right", fontsize=10, fontweight="bold")
    if heat_vmax is not None:
        sm = ScalarMappable(cmap="magma", norm=plt.Normalize(0, heat_vmax))
        cbar = fig.colorbar(sm, ax=axes.ravel().tolist(), fraction=.012, pad=.012)
        cbar.set_label(f"Shared uncertainty 0–{heat_vmax:.2f}; upper values clipped")
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def case_auc(pe, local, gt, raw, views):
    union = (raw >= .5) | np.any(views >= .5, axis=0)
    error = (raw >= .5) != gt
    y = error[union].astype(np.uint8)
    if y.size < 2 or y.min() == y.max():
        return None
    p, l = pe[union], local[union]
    return {"pe_auc": float(roc_auc_score(y, p)), "local_auc": float(roc_auc_score(y, l)),
            "pe_ap": float(average_precision_score(y, p)),
            "local_ap": float(average_precision_score(y, l)),
            "positive_voxels": int(y.sum()), "union_voxels": int(y.size),
            "delta_auc": float(roc_auc_score(y, l) - roc_auc_score(y, p)),
            "error_stable_fraction": float(np.mean((p[y > 0] <= np.quantile(p[y == 0], .9)) &
                                                    (l[y > 0] <= np.quantile(l[y == 0], .9))))
                                         if np.any(y) and np.any(y == 0) else 0.0}


def select_uncertainty_cases(validation_names: list[str]):
    from cue_sfda.benchmark.hcdc import normalized_predictive_entropy, pairwise_uncertainty
    rows = []
    for name in validation_names:
        _, gt, _, _ = load_case_roi(name)
        raw, prompt, image_views = raw_probability(name)
        pe = normalized_predictive_entropy(prompt)
        local = pairwise_uncertainty(prompt, "classaware", original=raw, epsilon=1e-6, kernel_size=5)
        metrics = case_auc(pe, local, gt, raw,
                           np.concatenate([image_views, prompt], axis=0))
        if metrics:
            rows.append({"name": name, **metrics})
    # Include metric wins in each direction and near-ties; use the remaining
    # slot for the largest share of FP/FN voxels below both maps' alert cutoffs.
    ordered, tags = [], {}
    roles = (("Local Dice higher AUROC", max(rows, key=lambda r: r["delta_auc"]) if rows else None),
             ("PE higher AUROC", min(rows, key=lambda r: r["delta_auc"]) if rows else None),
             ("near tie", min(rows, key=lambda r: abs(r["delta_auc"])) if rows else None),
             ("both maps miss more errors below the 90% correct-voxel alert cutoff",
              max(rows, key=lambda r: r["error_stable_fraction"]) if rows else None))
    for role, candidate in roles:
        if candidate:
            tags.setdefault(candidate["name"], []).append(role)
            if candidate["name"] not in [x["name"] for x in ordered]:
                ordered.append(candidate)
    for r in sorted(rows, key=lambda x: x["positive_voxels"], reverse=True):
        if len(ordered) >= 6:
            break
        if r["name"] not in [x["name"] for x in ordered]:
            ordered.append(r)
            tags.setdefault(r["name"], []).append("additional error-rich example")
    selected = []
    for score in ordered[:6]:
        name = score["name"]
        image, gt, props, _ = load_case_roi(name)
        raw, prompt, _ = raw_probability(name)
        pe = normalized_predictive_entropy(prompt)
        local = pairwise_uncertainty(prompt, "classaware", original=raw,
                                     epsilon=1e-6, kernel_size=5)
        selected.append({**score, "selection": "; ".join(tags.get(name, [])),
                         "image": image, "gt": gt, "raw": raw, "pred": raw >= .5,
                         "props": props, "pe": pe, "local": local})
    return selected, rows


def hcc_group_files(group: str):
    if group == "DWI_P_Split":
        attempt = SPLIT / "experiments/DWI_P_Split/attempt-001"
        route = SAME / "assets/hcc/raw/case_route.csv"
    else:
        attempt = SAME / f"experiments/{group}/attempt-001"
        route = SAME / "assets/hcc/raw/case_route.csv"
    return (attempt / "resolved_config.json", attempt / "checkpoints/best.ckpt", route,
            attempt / "validation/best_reload/metrics_per_case.csv")


def hcc_select(validation_names: list[str], model_metrics: dict[str, dict[str, dict]]) -> list[dict]:
    data = {}
    for name in validation_names:
        image, gt, props, box = load_case_roi(name)
        raw, _, _ = raw_probability(name)
        pred = raw >= .5
        raw_m = {"dice": dice(pred, gt), "tp": int((pred & gt).sum()),
                 "fp": int((pred & ~gt).sum()), "fn": int((~pred & gt).sum()),
                 "predicted_voxels": int(pred.sum())}
        rows = {}
        for group, by_case in model_metrics.items():
            r = by_case[name]
            rows[group] = {k: as_float(r, k) for k in ("dice", "tp", "fp", "fn", "predicted_voxels", "ground_truth_voxels")}
        data[name] = {"name": name, "image": image, "gt": gt, "props": props, "box": box,
                      "raw_mask": pred, "raw_metrics": raw_m, "model_metrics": rows}
    def best(fn, ordering=True):
        candidates = [x for x in data.values() if fn(x)]
        if not candidates:
            return None
        return sorted(candidates, key=lambda x: score(x), reverse=ordering)[0]
    chosen = []
    tags = {}
    def add(candidate, tag):
        if candidate is not None:
            if candidate["name"] not in tags:
                chosen.append(candidate)
                tags[candidate["name"]] = []
            tags[candidate["name"]].append(tag)
    def score(x):
        return x["model_metrics"]["DWI_P"]["fp"] - x["model_metrics"]["DWI_P_Split"]["fp"]
    add(best(lambda x: x["raw_metrics"]["dice"] >= .45 and
             x["model_metrics"]["DWI_P"]["fp"] > x["raw_metrics"]["fp"] and
             x["model_metrics"]["DWI_P_Split"]["fp"] < x["model_metrics"]["DWI_P"]["fp"]),
        "high-quality / P oversegmentation / P-Split protection")
    add(best(lambda x: x["raw_metrics"]["dice"] < .2 and
             x["model_metrics"]["DWI_P_Split"]["dice"] > x["raw_metrics"]["dice"] + .1),
        "low-quality recovery")
    add(best(lambda x: x["raw_metrics"]["predicted_voxels"] == 0 and
             x["model_metrics"]["DWI_P_Split"]["predicted_voxels"] > 0),
        "empty raw prediction recovered")
    add(best(lambda x: x["model_metrics"]["DWI_R"]["fp"] > x["model_metrics"]["DWI_J"]["fp"]),
        "R recovery with extra FP")
    add(best(lambda x: x["model_metrics"]["DWI_R"]["fp"] > x["model_metrics"]["DWI_P"]["fp"]),
        "P paired constraint reduces expansion")
    add(best(lambda x: x["raw_metrics"]["dice"] < .2 and
             x["model_metrics"]["DWI_P_Split"]["dice"] < .1),
        "persistent P-Split failure")
    add(best(lambda x: x["raw_metrics"]["dice"] > .6 and
             x["model_metrics"]["DWI_P_Split"]["dice"] < x["raw_metrics"]["dice"] - .05),
        "high-quality case worsened")
    for x in sorted(data.values(), key=lambda v: v["raw_metrics"]["dice"]):
        if len(chosen) >= 8:
            break
        add(x, "additional low-quality example")
    return [{**x, "tags": tags[x["name"]]} for x in chosen[:8]]


def load_nifti_prediction(path: Path, name: str, label_dir="liver"):
    from nnunetv2.imageio.nibabel_reader_writer import NibabelIOWithReorient
    from nnunetv2.preprocessing.cropping.cropping import crop_to_nonzero
    reader = NibabelIOWithReorient()
    image, props = reader.read_images([str(DATA / "images" / name)])
    pred, pprops = reader.read_seg(str(path))
    gt, gprops = reader.read_seg(str(DATA / label_dir / name))
    for p in (pprops, gprops):
        if pred.shape != image.shape or not np.allclose(
                props["nibabel_stuff"]["original_affine"],
                p["nibabel_stuff"]["original_affine"], atol=1e-5):
            raise ValueError("Liver prediction/GT is not aligned with the same reoriented DWI geometry")
    imc, gtc, box = crop_to_nonzero(image, gt)
    pc = crop_prediction_to_roi(pred, box)
    return imc[0].astype(np.float32), gtc[0] > 0, pc, props, box


def liver_metric_rows():
    base = {}
    base["Raw"] = read_csv(WHOLE / "experiments/ZS_complete_liver/attempt-001/validation/metrics_per_case.csv")
    for b, exp in (("B0", "b0-retry4"), ("B1", "b1-prompt"), ("B4", "b4-spatial-consistency")):
        attempt = next(TRANSFER.glob(f"experiments/{exp}*/attempt-001"))
        p = attempt / "training/experiments/DWI_P_Split/attempt-001/validation/best_reload/metrics_per_case.csv"
        base[b] = read_csv(p)
    direct = read_csv(PROMPT_LIVER / "metrics_per_case.csv")
    base["HCC-P-Split→Liver"] = direct
    return base


def get_liver_row(rows, model, name):
    r = rows[model][name]
    return as_float(r, "dice" if model != "HCC-P-Split→Liver" else "adapted_dice"), r


def liver_select(validation_names, rows):
    records = []
    for name in validation_names:
        vals = {}
        for model in rows:
            d, r = get_liver_row(rows, model, name)
            vol_key = "predicted_voxels" if "predicted_voxels" in r else "adapted_predicted_liver_voxels"
            vals[model] = {"dice": d, "predicted_voxels": as_float(r, vol_key),
                           "gt_voxels": as_float(r, "ground_truth_voxels", as_float(r, "adapted_ground_truth_liver_voxels"))}
        records.append({"name": name, "values": vals})
    chosen, tags = [], {}
    def add(x, tag):
        if x is None: return
        if x["name"] not in tags:
            chosen.append(x); tags[x["name"]] = []
        tags[x["name"]].append(tag)
    # Largest excess volume among high-quality baseline cases.
    over = [x for x in records if x["values"]["Raw"]["dice"] >= .72 and
            x["values"]["B0"]["predicted_voxels"] > x["values"]["Raw"]["predicted_voxels"]]
    add(max(over, key=lambda x: x["values"]["B0"]["predicted_voxels"]-
            x["values"]["Raw"]["predicted_voxels"]) if over else None,
        "high-quality / boundary expansion")
    low = [x for x in records if x["values"]["Raw"]["dice"] < .70]
    add(max(low, key=lambda x: max(x["values"][b]["dice"]-
                                  x["values"]["Raw"]["dice"] for b in ("B0", "B1", "B4"))) if low else None,
        "lower-quality / best B recovery")
    add(min(records, key=lambda x: x["values"]["Raw"]["dice"]), "largest baseline miss")
    high = [x for x in records if x["values"]["Raw"]["dice"] > .75]
    add(min(high, key=lambda x: x["values"]["B4"]["dice"]-x["values"]["Raw"]["dice"]) if high else None,
        "B4 foreground suppression / possible correct-volume loss")
    add(max(records, key=lambda x: abs(x["values"]["HCC-P-Split→Liver"]["dice"]-
                                     x["values"]["Raw"]["dice"])),
        "HCC model direct Liver prompt contrast")
    for x in sorted(records, key=lambda v: v["values"]["Raw"]["dice"]):
        if len(chosen) >= 6: break
        add(x, "additional case")
    return [{**x, "tags": tags[x["name"]]} for x in chosen[:6]]


def export_csv(path: Path, headers: list[str], rows: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=headers)
        w.writeheader()
        w.writerows(rows)


def main():
    if OUT.exists():
        if OUT.is_symlink() or not (OUT / ".visualization-task-owned").is_file():
            raise FileExistsError(f"Refusing to overwrite an existing output directory: {OUT}")
    else:
        OUT.mkdir(parents=True)
        (OUT / ".visualization-task-owned").write_text("voxtell-dwi-visualization-v1\n", encoding="utf-8")
    for d in ("01_uncertainty_comparison", "02_hcc_segmentation_comparison",
              "03_reliable_region_analysis", "04_liver_segmentation_comparison"):
        target = OUT / d
        if target.is_symlink(): raise RuntimeError("Task output subdirectory cannot be a symlink")
        target.mkdir(exist_ok=True)
    work = OUT / ".work"
    if work.exists():
        if work.is_symlink() or work.resolve().parent != OUT.resolve():
            raise RuntimeError("Existing temporary work directory is unsafe")
    else:
        work.mkdir()

    split = json.loads((DATA / "split.json").read_text(encoding="utf-8"))
    train_names = [Path(x).name for x in split.get("train_cases", split.get("train"))]
    val_names = [Path(x).name for x in split.get("test_cases", split.get("test"))]
    if (len(train_names), len(val_names)) != (101, 44):
        raise ValueError("Expected the historical Train101/Validation44 split")

    # 1. Uncertainty: exact historical Prompt-only PE and k=5 class-aware HCDC.
    unc_cases, unc_all = select_uncertainty_cases(val_names)
    unc_rows = []
    for i, r in enumerate(unc_cases, 1):
        r["alias"] = f"U{i:02d}"
        r["slice"] = selected_slice(r["gt"])
        asp = float(r["props"]["spacing"][1] / r["props"]["spacing"][2])
        pred = r["raw"] >= .5
        panels = [("Raw prediction", "mask", pred),
                  ("FP/FN · red/blue", "error", (pred, r["gt"]))]
        panels += [("Prompt PE · high=uncertain", "heat", r["pe"]),
                   ("Class-aware Local Dice · high=uncertain", "heat", r["local"])]
        save_case_row(OUT / "01_uncertainty_comparison" / f"{r['alias']}.png",
                      r["image"], r["gt"], panels, r["slice"], asp,
                      f"{r['alias']} · {r['positive_voxels']} union-region error voxels")
        unc_rows.append({"alias": r["alias"], "split": "Validation44", "slice_index": r["slice"],
                         "selection": r["selection"],
                         "PE_AUROC": r["pe_auc"], "LocalDice_AUROC": r["local_auc"],
                         "PE_AUPRC": r["pe_ap"], "LocalDice_AUPRC": r["local_ap"],
                         "union_voxels": r["union_voxels"], "errors": r["positive_voxels"],
                         "both_low_error_fraction": r["error_stable_fraction"]})
    unc_columns = ["DWI", "GT", "Raw prediction", "FP/FN", "Prompt PE", "Local Dice"]
    def unc_panel(ax, c, col):
        z, im, gt = c["slice"], c["image"][c["slice"]], c["gt"][c["slice"]]
        asp = float(c["props"]["spacing"][1] / c["props"]["spacing"][2])
        if col == "DWI": ax.imshow(im, cmap="gray", origin="lower", aspect=asp)
        elif col == "GT": mask_overlay(ax, im, gt, "#f2bd39", asp)
        elif col == "Raw prediction": mask_overlay(ax, im, c["pred"][z], "#00a6a6", asp)
        elif col == "FP/FN": error_overlay(ax, im, c["pred"][z], gt, asp)
        elif col == "Prompt PE": ax.imshow(c["pe"][z], cmap="magma", vmin=0, vmax=UNC_VMAX, origin="lower", aspect=asp)
        else: ax.imshow(c["local"][z], cmap="magma", vmin=0, vmax=UNC_VMAX, origin="lower", aspect=asp)
        ax.set_axis_off()
    save_montage(OUT / "01_uncertainty_comparison" / "validation44_montage.png",
                 unc_cases, unc_columns, unc_panel,
                 title="Validation44 · prompt PE vs class-aware Local Dice", heat_vmax=UNC_VMAX)
    export_csv(OUT / "01_uncertainty_comparison/case_metrics.csv",
               list(unc_rows[0]), unc_rows)
    unc_valid = {"evaluated_cases": len(unc_all),
                 "macro_PE_AUROC": float(np.mean([r["pe_auc"] for r in unc_all])),
                 "macro_LocalDice_AUROC": float(np.mean([r["local_auc"] for r in unc_all])),
                 "macro_PE_AUPRC": float(np.mean([r["pe_ap"] for r in unc_all])),
                 "macro_LocalDice_AUPRC": float(np.mean([r["local_ap"] for r in unc_all])),
                 "error_target": "FP/FN of raw original prompt prediction, evaluated inside the union of thresholded cached original/image/prompt views",
                 "uncertainty_value_range": [0, 1], "heatmap_display_range": [0, UNC_VMAX],
                 "heatmap_saturates_above": UNC_VMAX}

    # HCC selected cases from frozen Validation44 per-case records and raw cache.
    hcc_metric = {}
    hcc_configs, hcc_jobs = {}, []
    for group in MODEL_GROUPS:
        cfg, ckpt, route, met = hcc_group_files(group)
        hcc_configs[group] = (cfg, ckpt, route)
        hcc_metric[group] = read_csv(met)
    hcc_cases = hcc_select(val_names, hcc_metric)
    for i, c in enumerate(hcc_cases, 1): c["alias"] = f"H{i:02d}"; c["slice"] = selected_slice(c["gt"])
    hcc_aliases = {c["alias"]: c["name"] for c in hcc_cases}
    for group in MODEL_GROUPS:
        cfg, ckpt, route = hcc_configs[group]
        hcc_jobs.append({"name": group, "config": cfg, "checkpoint": ckpt, "route": route,
                         "alias_to_name": hcc_aliases,
                         "output": work / f"hcc_{group}"})
    hcc_replays = replay_parallel(hcc_jobs)
    hcc_predictions = {g: {a: np.load(p, allow_pickle=False).astype(bool)
                           for a, p in paths.items()} for g, paths in hcc_replays.items()}
    hcc_rows = []
    max_hcc_dice_delta = 0.0
    for c in hcc_cases:
        c["predictions"] = {"Raw VoxTell": c["raw_mask"]}
        m = {"Raw VoxTell": c["raw_metrics"]["dice"]}
        for g, label in (("DWI_J", "J"), ("DWI_R", "R"), ("DWI_P", "P"), ("DWI_P_Split", "P-Split")):
            pred = crop_prediction_to_roi(hcc_predictions[g][c["alias"]], c["box"])
            if pred.shape != c["gt"].shape:
                raise ValueError("Replayed HCC mask geometry differs from the raw cache/GT ROI")
            observed = dice(pred, c["gt"])
            expected = as_float(hcc_metric[g][c["name"]], "dice")
            max_hcc_dice_delta = max(max_hcc_dice_delta, abs(observed - expected))
            if abs(observed - expected) > 2e-3:
                raise ValueError(f"Selected-case replay does not match historical {label} Validation44 Dice")
            c["predictions"][label] = pred; m[label] = observed
        c["dice_by_model"] = m
        aspect = float(c["props"]["spacing"][1] / c["props"]["spacing"][2])
        pred_panels = [(f"{label}\nDice {m[label]:.3f}", "mask", c["predictions"][label]) for label in
                       ("Raw VoxTell", "J", "R", "P", "P-Split")]
        save_case_row(OUT / "02_hcc_segmentation_comparison" / f"{c['alias']}_masks.png",
                      c["image"], c["gt"], pred_panels, c["slice"], aspect,
                      f"{c['alias']} · {', '.join(c['tags'])}")
        error_panels = [(label, "error", (c["predictions"][label], c["gt"])) for label in
                        ("Raw VoxTell", "J", "R", "P", "P-Split")]
        save_case_row(OUT / "02_hcc_segmentation_comparison" / f"{c['alias']}_errors.png",
                      c["image"], c["gt"], error_panels, c["slice"], aspect,
                      f"{c['alias']} · TP green / FP red / FN blue")
        hcc_rows.append({"alias": c["alias"], "split": "Validation44", "slice_index": c["slice"],
                         "phenomena": "; ".join(c["tags"]),
                         **{f"Dice_{k}": v for k, v in m.items()},
                         **{f"HistoryDice_{label}": as_float(hcc_metric[g][c["name"]], "dice")
                            for g, label in (("DWI_J", "J"), ("DWI_R", "R"), ("DWI_P", "P"), ("DWI_P_Split", "P-Split"))},
                         **{f"ReplayDelta_{label}": m[label]-as_float(hcc_metric[g][c["name"]], "dice")
                            for g, label in (("DWI_J", "J"), ("DWI_R", "R"), ("DWI_P", "P"), ("DWI_P_Split", "P-Split"))},
                         **{f"FP_{k}": int((p & ~c["gt"]).sum()) for k, p in c["predictions"].items()},
                         **{f"FN_{k}": int((~p & c["gt"]).sum()) for k, p in c["predictions"].items()}})
    hcols = ["DWI", "GT", "Raw VoxTell", "J", "R", "P", "P-Split"]
    model_names = ["Raw VoxTell", "J", "R", "P", "P-Split"]
    def hcc_panel(ax, c, col):
        z, im, gt = c["slice"], c["image"][c["slice"]], c["gt"][c["slice"]]
        asp = float(c["props"]["spacing"][1]/c["props"]["spacing"][2])
        if col == "DWI": ax.imshow(im, cmap="gray", origin="lower", aspect=asp)
        elif col == "GT": mask_overlay(ax, im, gt, "#f2bd39", asp)
        else:
            key = model_names[hcols.index(col) - 2]
            mask_overlay(ax, im, c["predictions"][key][z], "#00a6a6", asp)
            ax.set_title(f"{key}\nDice {c['dice_by_model'][key]:.3f}", fontsize=8)
        ax.set_axis_off()
    save_montage(OUT / "02_hcc_segmentation_comparison/validation44_mask_montage.png",
                 hcc_cases, hcols, hcc_panel, title="HCC · same Validation44 cases and slice across all checkpoints")
    errcols = ["DWI", "GT"] + model_names
    def hcc_err_panel(ax, c, col):
        z, im, gt = c["slice"], c["image"][c["slice"]], c["gt"][c["slice"]]
        asp = float(c["props"]["spacing"][1]/c["props"]["spacing"][2])
        if col == "DWI": ax.imshow(im, cmap="gray", origin="lower", aspect=asp)
        elif col == "GT": mask_overlay(ax, im, gt, "#f2bd39", asp)
        else:
            error_overlay(ax, im, c["predictions"][col][z], gt, asp)
            ax.set_title(col)
        ax.set_axis_off()
    save_montage(OUT / "02_hcc_segmentation_comparison/validation44_error_montage.png",
                 hcc_cases, errcols, hcc_err_panel, title="HCC errors · TP green / FP red / FN blue")
    export_csv(OUT / "02_hcc_segmentation_comparison/case_metrics.csv", list(hcc_rows[0]), hcc_rows)

    # 3. P-Split reliability partitions compared with actual raw-prediction errors.
    from nnunetv2.preprocessing.cropping.cropping import crop_to_nonzero
    region_candidates = {"high": None, "low": None}
    totals = {b: {"case_count": 0, "fn": 0, "fn_rbg": 0, "fp": 0, "fp_rfg": 0,
                  "case_fn": [], "case_fp": []} for b in ("high", "low")}
    for name in train_names:
        image, gt, props, box = load_case_roi(name)
        raw, _, _ = raw_probability(name); pred = raw >= .5
        sup_path = RAW_SUP / (name[:-7] + ".npz")
        with np.load(sup_path, allow_pickle=False) as z:
            meta = json.loads(str(z["metadata"].item()))
            sl = tuple(slice(int(a), int(b)) for a, b in meta["roi_slicer"])
            rfg, rbg, valid = z["reliable_fg"][sl].astype(bool), z["reliable_bg"][sl].astype(bool), z["valid"][sl].astype(bool)
        if rfg.shape != gt.shape or rbg.shape != gt.shape or pred.shape != gt.shape:
            raise ValueError("P-Split reliable masks are not aligned with source DWI and GT")
        fp, fn = pred & ~gt, ~pred & gt
        branch = meta["assigned_branch"]
        d = totals[branch]
        d["case_count"] += 1
        d["fn"] += int(fn.sum()); d["fn_rbg"] += int((fn & rbg).sum())
        d["fp"] += int(fp.sum()); d["fp_rfg"] += int((fp & rfg).sum())
        if fn.sum(): d["case_fn"].append(float((fn & rbg).sum()/fn.sum()))
        if fp.sum(): d["case_fp"].append(float((fp & rfg).sum()/fp.sum()))
        candidate = {"name": name, "image": image, "gt": gt, "props": props,
                     "raw": pred, "rfg": rfg, "rbg": rbg,
                     "u": valid & ~rfg & ~rbg, "fn": fn, "fp": fp,
                     "fn_rbg": float((fn & rbg).sum()/fn.sum()) if fn.any() else 0,
                     "fp_rfg": float((fp & rfg).sum()/fp.sum()) if fp.any() else 0}
        rank = candidate["fp_rfg"] if branch == "high" else candidate["fn_rbg"]
        if region_candidates[branch] is None or rank > region_candidates[branch]["rank"]:
            region_candidates[branch] = {"rank": rank, "case": candidate}
    rel_rows = []
    rel_cases = []
    for branch in ("high", "low"):
        c = region_candidates[branch]["case"]
        c["alias"] = "R01" if branch == "high" else "R02"
        c["slice"] = selected_slice(c["gt"]); rel_cases.append(c)
        z, asp = c["slice"], float(c["props"]["spacing"][1]/c["props"]["spacing"][2])
        panels = [("Raw prediction", "mask", c["raw"]),
                  ("R_fg · FP red", "region", (c["rfg"], "#00a6a6", c["fp"])),
                  ("R_bg · FN blue", "region", (c["rbg"], "#58a65c", c["fn"])),
                  ("U", "region", (c["u"], "#f2bd39")),
                  ("FN", "region", (c["fn"], "#2374c6"))]
        save_case_row(OUT / "03_reliable_region_analysis" / f"{c['alias']}.png",
                      c["image"], c["gt"], panels, z, asp,
                      f"{c['alias']} · {branch} quality · FN∩R_bg={c['fn_rbg']:.1%} · FP∩R_fg={c['fp_rfg']:.1%}")
        d = totals[branch]
        rel_rows.append({"alias": c["alias"], "split": "Train101", "branch": branch,
                         "slice_index": z, "case_FN_in_R_bg": c["fn_rbg"], "case_FP_in_R_fg": c["fp_rfg"]})
    rel_stats = {}
    for b, d in totals.items():
        rel_stats[b] = {"cases": d["case_count"], "cases_with_FN": len(d["case_fn"]), "cases_with_FP": len(d["case_fp"]),
                        "pooled_FN_in_R_bg": d["fn_rbg"]/d["fn"] if d["fn"] else None,
                        "case_macro_FN_in_R_bg": float(np.mean(d["case_fn"])) if d["case_fn"] else None,
                        "pooled_FP_in_R_fg": d["fp_rfg"]/d["fp"] if d["fp"] else None,
                        "case_macro_FP_in_R_fg": float(np.mean(d["case_fp"])) if d["case_fp"] else None,
                        "FN_voxels": d["fn"], "FP_voxels": d["fp"]}
    save_montage(OUT / "03_reliable_region_analysis/train101_reliable_region_montage.png",
                 rel_cases, ["DWI", "GT", "Raw", "R_fg", "R_bg", "U", "FN"],
                 lambda ax,c,col: region_panel(ax,c,col),
                 title="P-Split reliable regions · Train101 representative high and low cases")
    export_csv(OUT / "03_reliable_region_analysis/case_metrics.csv", list(rel_rows[0]), rel_rows)

    # 4. Liver: Raw and HCC-P-Split→Liver caches plus selected B0/B1/B4 replays.
    liver_rows = liver_metric_rows()
    liver_cases = liver_select(val_names, liver_rows)
    for i, c in enumerate(liver_cases, 1): c["alias"] = f"L{i:02d}"
    liver_aliases = {c["alias"]: c["name"] for c in liver_cases}
    b_jobs = []
    b_meta = {}
    for b, exp in (("B0", "b0-retry4"), ("B1", "b1-prompt"), ("B4", "b4-spatial-consistency")):
        attempt = next(TRANSFER.glob(f"experiments/{exp}*/attempt-001"))
        cfg = attempt / "training/experiments/DWI_P_Split/attempt-001/resolved_config.json"
        ckpt = attempt / "best.ckpt"
        route = attempt / "assets/raw_supervision/case_route.csv"
        b_meta[b] = (cfg, ckpt, route, attempt)
        b_jobs.append({"name": b, "config": cfg, "checkpoint": ckpt, "route": route,
                       "alias_to_name": liver_aliases, "output": work / f"liver_{b}"})
    b_replays = replay_parallel(b_jobs)
    liver_case_records = []
    liver_rows_out = []
    max_liver_dice_delta = 0.0
    for c in liver_cases:
        name, alias = c["name"], c["alias"]
        image, gt, raw, props, box = load_nifti_prediction(
            WHOLE / "experiments/ZS_complete_liver/attempt-001/validation/predictions" / name, name)
        _, _, direct, _, _ = load_nifti_prediction(PROMPT_LIVER / "prediction" / name, name)
        preds = {"Raw": raw, "HCC-P-Split→Liver": direct}
        ds = {k: dice(v, gt) for k, v in preds.items()}
        for b in ("B0", "B1", "B4"):
            pred = crop_prediction_to_roi(np.load(b_replays[b][alias], allow_pickle=False), box)
            if pred.shape != gt.shape: raise ValueError("Liver replay mask geometry differs")
            observed = dice(pred, gt)
            expected = as_float(liver_rows[b][name], "dice")
            max_liver_dice_delta = max(max_liver_dice_delta, abs(observed - expected))
            if abs(observed - expected) > 2e-3:
                raise ValueError(f"Selected-case replay does not match historical {b} Validation44 Dice")
            preds[b] = pred; ds[b] = observed
        for model in ("Raw", "HCC-P-Split→Liver"):
            expected, _ = get_liver_row(liver_rows, model, name)
            max_liver_dice_delta = max(max_liver_dice_delta, abs(ds[model] - expected))
            if abs(ds[model] - expected) > 2e-3:
                raise ValueError(f"Cached liver prediction does not match historical {model} Dice")
        z = selected_slice(gt); aspect = float(props["spacing"][1]/props["spacing"][2])
        c.update({"image": image, "gt": gt, "predictions": preds, "dice_by_model": ds,
                  "props": props, "slice": z})
        labels = ["Raw", "B0", "B1", "B4", "HCC-P-Split→Liver"]
        panels = [(f"{label}\nDice {ds[label]:.3f}", "mask", preds[label]) for label in labels]
        save_case_row(OUT / "04_liver_segmentation_comparison" / f"{alias}_masks.png",
                      image, gt, panels, z, aspect,
                      f"{alias} · {', '.join(c['tags'])}")
        ep = [(label, "error", (preds[label], gt)) for label in labels]
        save_case_row(OUT / "04_liver_segmentation_comparison" / f"{alias}_errors.png",
                      image, gt, ep, z, aspect, f"{alias} · TP green / FP red / FN blue")
        liver_case_records.append(c)
        liver_rows_out.append({"alias": alias, "split": "Validation44", "slice_index": z,
                               "phenomena": "; ".join(c["tags"]),
                               **{f"Dice_{k}": v for k, v in ds.items()},
                               **{f"HistoryDice_{k}": get_liver_row(liver_rows,k,name)[0] for k in ds},
                               **{f"ReplayDelta_{k}": ds[k]-get_liver_row(liver_rows,k,name)[0] for k in ds},
                               **{f"FP_{k}": int((p & ~gt).sum()) for k, p in preds.items()},
                               **{f"FN_{k}": int((~p & gt).sum()) for k, p in preds.items()}})
    lcols = ["DWI", "GT", "Raw", "B0", "B1", "B4", "HCC-P-Split→Liver"]
    def liver_panel(ax, c, col):
        z, im, gt = c["slice"], c["image"][c["slice"]], c["gt"][c["slice"]]
        asp = float(c["props"]["spacing"][1]/c["props"]["spacing"][2])
        if col == "DWI": ax.imshow(im, cmap="gray", origin="lower", aspect=asp)
        elif col == "GT": mask_overlay(ax, im, gt, "#f2bd39", asp)
        else:
            mask_overlay(ax, im, c["predictions"][col][z], "#00a6a6", asp)
            ax.set_title(f"{col}\nDice {c['dice_by_model'][col]:.3f}", fontsize=8)
        ax.set_axis_off()
    save_montage(OUT / "04_liver_segmentation_comparison/validation44_mask_montage.png",
                 liver_case_records, lcols, liver_panel,
                 title="Whole liver · raw initialized transfer vs HCC model directly prompted for Liver")
    def liver_err_panel(ax, c, col):
        z, im, gt = c["slice"], c["image"][c["slice"]], c["gt"][c["slice"]]
        asp = float(c["props"]["spacing"][1]/c["props"]["spacing"][2])
        if col == "DWI": ax.imshow(im, cmap="gray", origin="lower", aspect=asp)
        elif col == "GT": mask_overlay(ax, im, gt, "#f2bd39", asp)
        else:
            error_overlay(ax, im, c["predictions"][col][z], gt, asp)
            ax.set_title(col)
        ax.set_axis_off()
    save_montage(OUT / "04_liver_segmentation_comparison/validation44_error_montage.png",
                 liver_case_records, lcols, liver_err_panel,
                 title="Whole liver errors · TP green / FP red / FN blue")
    export_csv(OUT / "04_liver_segmentation_comparison/case_metrics.csv", list(liver_rows_out[0]), liver_rows_out)

    # Report-safe provenance. The source config/checkpoint paths are local history;
    # only hashes and method identities are written to the deliverable.
    model_manifest = {}
    raw_hcc_cfg = json.loads(hcc_configs["DWI_J"][0].read_text(encoding="utf-8"))
    raw_hcc_checkpoint = Path(raw_hcc_cfg["model"]["model_dir"]) / "checkpoint_final.pth"
    model_manifest["Raw-HCC"] = {"config_path": str(hcc_configs["DWI_J"][0]),
                                 "config_hash": raw_hcc_cfg.get("config_hash"),
                                 "source_snapshot_identity": raw_hcc_cfg.get("source_snapshot_identity"),
                                 "prompt": "liver cancer", "group": "frozen Raw VoxTell prompt prediction cache",
                                 "patch_size": raw_hcc_cfg["data"]["patch_size"],
                                 "tile_step_size": raw_hcc_cfg["evaluation"]["tile_step_size"],
                                 "threshold": raw_hcc_cfg["evaluation"]["threshold"],
                                 "best_checkpoint_sha256": sha(raw_hcc_checkpoint),
                                 "historical_validation_dice": HCC_MEANS["Raw VoxTell"]}
    hcc_mean_key = {"DWI_J": "J", "DWI_R": "R", "DWI_P": "P", "DWI_P_Split": "P-Split"}
    for g, (cfg, ckpt, route) in hcc_configs.items():
        model_manifest[g] = {**source_hash_info(cfg), "best_checkpoint_sha256": sha(ckpt),
                             "historical_validation_dice": HCC_MEANS[hcc_mean_key[g]]}
    for b, (cfg, ckpt, route, attempt) in b_meta.items():
        model_manifest[b] = {**source_hash_info(cfg), "best_checkpoint_sha256": sha(ckpt),
                             "historical_validation_dice": LIVER_MEANS[b],
                             "attempt_identity": attempt.name}
    raw_liver_cfg = WHOLE / "experiments/ZS_complete_liver/attempt-001/input_manifest.json"
    raw_liver_checkpoint = Path(json.loads((hcc_configs["DWI_P_Split"][0]).read_text())
                                ["model"]["model_dir"]) / "checkpoint_final.pth"
    model_manifest["Raw-Liver"] = {"config_path": str(raw_liver_cfg), "prompt": "complete liver",
                                   "config_sha256": sha(raw_liver_cfg) if raw_liver_cfg.exists() else None,
                                   "best_checkpoint_sha256": sha(raw_liver_checkpoint),
                                   "patch_size": [192, 192, 192], "tile_step_size": .5,
                                   "threshold": .5,
                                   "historical_validation_dice": float(np.mean([
                                       as_float(r, "dice") for r in liver_rows["Raw"].values()]))}
    direct_summary = json.loads((PROMPT_LIVER / "metrics_summary.json").read_text(encoding="utf-8"))
    model_manifest["HCC-P-Split→Liver"] = {
        "config_path": str(PROMPT_LIVER / "config_snapshot.yaml"),
        "config_sha256": sha(PROMPT_LIVER / "config_snapshot.yaml"),
        "prompt": "liver", "group": "DWI_P_Split checkpoint, direct liver-prompt inference",
        "patch_size": [192, 192, 192], "tile_step_size": .5, "threshold": .5,
        "best_checkpoint_sha256": sha(hcc_configs["DWI_P_Split"][1]),
        "historical_validation_dice": float(np.mean([
            as_float(row, "adapted_dice") for row in liver_rows["HCC-P-Split→Liver"].values()]))}
    validation = {"split_counts": {"Train": len(train_names), "Validation": len(val_names)},
                  "uncertainty": unc_valid,
                  "hcc_replay_case_count": len(hcc_cases), "hcc_replay_max_abs_dice_delta": max_hcc_dice_delta,
                  "liver_replay_case_count_per_group": len(liver_cases),
                  "liver_replay_max_abs_dice_delta": max_liver_dice_delta,
                  "hcc_replay_dice_tolerance": 2e-3,
                  "liver_replay_dice_tolerance": 2e-3,
                  "reliable_regions_train101": rel_stats,
                  "image_count": sum(1 for p in OUT.rglob("*.png")),
                  "patient_identifiers_written": False}
    (OUT / "validation_checks.json").write_text(json.dumps(validation, indent=2, ensure_ascii=False), encoding="utf-8")
    (OUT / "model_manifest.json").write_text(json.dumps(model_manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    report = make_report(unc_valid, rel_stats, unc_cases, hcc_cases, liver_case_records, model_manifest)
    report += ("\n## 回放偏差核对\n\n"
               f"HCC selected-case 3D Dice 相对历史 per-case 表最大绝对差为 `{max_hcc_dice_delta:.6f}`；"
               f"Liver 为 `{max_liver_dice_delta:.6f}`。逐例值和差值见对应 `case_metrics.csv`。\n")
    (OUT / "REPORT.md").write_text(report, encoding="utf-8")
    # Remove only the temporary replay directory created under this output root.
    if work.is_symlink() or work.resolve().parent != OUT.resolve():
        raise RuntimeError("Temporary work path escaped task output")
    shutil.rmtree(work)
    (OUT / ".visualization-task-owned").unlink()
    print(json.dumps({"output": str(OUT), "png_count": validation["image_count"],
                      "uncertainty_val44": unc_valid,
                      "reliable_train101": rel_stats}, ensure_ascii=False))


def region_panel(ax, c, col):
    z, im, gt = c["slice"], c["image"][c["slice"]], c["gt"][c["slice"]]
    asp = float(c["props"]["spacing"][1]/c["props"]["spacing"][2])
    if col == "DWI": ax.imshow(im, cmap="gray", origin="lower", aspect=asp)
    elif col == "GT": mask_overlay(ax, im, gt, "#f2bd39", asp)
    elif col == "Raw": mask_overlay(ax, im, c["raw"][z], "#00a6a6", asp)
    elif col == "R_fg": region_overlay(ax, im, c["rfg"][z], "#00a6a6", asp, c["fp"][z])
    elif col == "R_bg": region_overlay(ax, im, c["rbg"][z], "#58a65c", asp, c["fn"][z])
    elif col == "U": region_overlay(ax, im, c["u"][z], "#f2bd39", asp)
    elif col == "FN": region_overlay(ax, im, c["fn"][z], "#2374c6", asp)
    ax.set_axis_off()


def make_report(unc, rel_stats, unc_cases, hcc_cases, liver_cases, manifest):
    hist = "**历史静态分析参照（Train101）**：Prompt-only `H_classaware`、local-sum box filter `k=5`、Multi-view union error ROI，case-macro AUROC **0.77996**、AUPRC **0.63663**（有效病例 86/87）。这些数值来自历史 Train101，不是本次 Validation44 结果。"
    lines = ["# VoxTell DWI 定性可视化与病例分析", "",
             "本任务只读取历史缓存和冻结 checkpoint，未训练、未搜索超参数；新恢复的预测只覆盖下文列出的匿名代表病例。所有图均来自实际 DWI、GT、概率缓存或 checkpoint 推理。", "",
             "## 1. 历史实验、配置与 checkpoint", "",
             "| 方法 | 来源与推理设置 | checkpoint SHA-256 | 历史 Validation44 三维 Dice |", "|---|---|---|---:|"]
    for key, row in manifest.items():
        short = key
        prompt = row.get("prompt", "")
        lines.append(f"| {short} | prompt `{prompt}`；patch `{row.get('patch_size')}`；stride `{row.get('tile_step_size')}`；threshold `{row.get('threshold')}`；snapshot `{str(row.get('source_snapshot_identity'))[:12]}` | `{row['best_checkpoint_sha256']}` | {row['historical_validation_dice']:.5f} |")
    lines += ["", "HCC J/R/P 使用各自 `DWI_*` 历史配置与单 LoRA checkpoint；P-Split 使用其双 LoRA checkpoint，并对每个 Validation case 按冻结的 High/Low route 调用 Base 或 Base+Recovery。肝脏 B0/B1/B4 从外部 transfer attempt 的历史配置、route 和 best checkpoint 加载；其 prompt 为 `liver`，权重由原始 VoxTell 初始化后重新训练 Liver。`HCC-P-Split→Liver` 则直接用 HCC P-Split 权重、同一冻结路由和 `liver` prompt 推理，不能与 Liver 重训混为一类。", "",
             "## 2. Pixel-level 不确定性", "", hist, "",
             f"本次 Validation44 补充计算：按历史的 Prompt-only PE（Bernoulli entropy of mean prompt probability）与 `H_classaware` local-sum `k=5`。底层不确定性取值为 `[0,1]`；所有图共同使用 `[0,0.10]` magma 显示范围，超过 0.10 的值饱和，以便显示接近零的不确定性边界，未按病例或指标单独归一化。Pixel error target 是 Raw 原始预测相对 GT 的 FP/FN，评价 ROI 是缓存 original、10 image views、4 prompt views 二值化后的联合区域。Validation44 case-macro PE AUROC/AUPRC={unc['macro_PE_AUROC']:.4f}/{unc['macro_PE_AUPRC']:.4f}；Local Dice={unc['macro_LocalDice_AUROC']:.4f}/{unc['macro_LocalDice_AUPRC']:.4f}，n={unc['evaluated_cases']}。这是本次固定原始预测错误定义下的描述性验证；历史 0.77996/0.63663 用于定位历史版本，不能与它直接当成同一分母/同一 cohort 的复现。", "",
             "每个 `Uxx.png` 和 `validation44_montage.png` 固定同一病例、DWI slice 和坐标。病例按 Local 相对 PE 的 AUROC 增益、PE 相对 Local 的增益、两者接近，以及错误体素落在两张图各自正确体素第 90 百分位阈值以下的比例选择。后一个描述性口径表示两张图同时没有把该错误推到各自较高不确定性段。热图显示局部空间分布，不能证明跨病例普遍优越；低 AUROC/AUPRC 不等同临床风险。", "",
             "## 3. HCC 分割对比", "", "每个 HCC 预测显示 Raw、J、R、P、P-Split 的三维 Dice；掩膜图为半透明真实 mask overlay，误差图为 TP 绿、FP 红、FN 蓝。所有组共享同一 DWI ROI、GT、切片和强度窗。逐例 Dice 与其历史 Validation44 per-case CSV 核对，回放容差 `0.002`；CSV 同时给出历史值和差值。GPU 近阈值数值会造成少量体素变化，不能把回放标成逐体素复现。", ""]
    unc_bullets = [f"- **{c['alias']}**：{c['selection']}；union ROI errors={c['positive_voxels']}；PE/Local AUROC={c['pe_auc']:.3f}/{c['local_auc']:.3f}。" for c in unc_cases]
    lines[lines.index("## 3. HCC 分割对比")-1:lines.index("## 3. HCC 分割对比")] = unc_bullets + [""]
    for c in hcc_cases:
        lines.append(f"- **{c['alias']}**，slice {c['slice']}，现象：{'; '.join(c['tags'])}；Dice=" + ", ".join(f"{m} {d:.3f}" for m, d in c["dice_by_model"].items()) + ".")
    lines += ["", "病例图可支持：R 在所选样例中是否增加 FP、P 是否较 R 减少错误扩张，以及 P-Split 是否在特定高质量样例保护预测并在特定低质量样例恢复病灶。保留的 P-Split 失败例用于展示机制边界。它们不能估计各现象在人群中的发生率，也不能单凭图归因因果。", "",
             "## 4. 可靠区域与实际错误", "", "`R_fg/R_bg/U` 直接来自 P-Split 训练所用区域缓存：class-aware Local Dice，image/prompt/cross 权重 `0.2/0.8/0`，`K_fg=1`、`K_bg=5`、class-wise Otsu。实际 FP/FN 由 raw cached prediction 与真实 GT 逐体素计算，不把缓存内无 GT 的 candidate `fn/fp` 误当作实际错误。统计覆盖 Train101；pooled 比例以该分支所有 FN（或 FP）体素为分母，case-macro 是先逐例求比例、再在存在对应错误的病例上平均。", "",
             "| 冻结分支 | 病例数 | pooled FN 位于 R_bg | case-macro FN 位于 R_bg | pooled FP 位于 R_fg | case-macro FP 位于 R_fg |", "|---|---:|---:|---:|---:|---:|"]
    for b in ("high", "low"):
        d = rel_stats[b]
        lines.append(f"| {b} | {d['cases']} | {d['pooled_FN_in_R_bg']:.2%} | {d['case_macro_FN_in_R_bg']:.2%} | {d['pooled_FP_in_R_fg']:.2%} | {d['case_macro_FP_in_R_fg']:.2%} |")
    lines += ["", "因此‘低质量病例超过 91% 的 FN 在可靠背景’**不受当前 Train101 统计支持**：按体素 pooled 口径为上表实际值，case-macro 也低于 91%。R_bg 中含有不少原始预测漏掉的真病灶，R_fg 中也可能含原始 FP。只在可靠区训练可能把初始漏检当可靠背景、把初始 FP 当可靠前景，形成错误自我强化。直接压低前景更新又可能减少正确 TP；需要让监督信号能区分‘稳定正确前景’与‘高置信错误’，而非只按原始预测类别固定约束。", "",
             "## 5. Liver 分割对比", "", "每个病例对比 Raw complete-liver prompt、B0/B1/B4 Liver 重训 checkpoint，以及 HCC-P-Split 权重直接用 Liver prompt 的结果；后者单独标注，不能解释为从 Raw 初始化后重新训练 Liver。所有列共用同一病例坐标和 DWI slice，显示三维 Dice 与 TP/FP/FN。", ""]
    for c in liver_cases:
        lines.append(f"- **{c['alias']}**，slice {c['slice']}，现象：{'; '.join(c['tags'])}；Dice=" + ", ".join(f"{m} {d:.3f}" for m, d in c["dice_by_model"].items()) + ".")
    lines += ["", "现有 Validation44 总体均值：B0 0.73335、B1 0.73337、B4 0.73300；与 Raw whole-liver 的历史均值接近。所选病例可展示边界外扩、缺损与漏分，也能检查 B4 的低体积是否伴随正确肝实质丢失。少量示例不能证明肝癌病灶恢复机制普遍适用于大器官。", "",
             "## 图片索引与 PPT 建议", "", "- 不确定性：优先 `01_uncertainty_comparison/validation44_montage.png`；Local 优势、PE 优势和并列例分别用 `Uxx.png` 放大。", "- HCC：`02_hcc_segmentation_comparison/validation44_mask_montage.png` 展示真实掩膜；`validation44_error_montage.png` 展示 FP/FN 变化。", "- 可靠区域：`03_reliable_region_analysis/train101_reliable_region_montage.png`；`R01.png` 高质量 FP/可靠前景例，`R02.png` 低质量 FN/可靠背景例。", "- Liver：`04_liver_segmentation_comparison/validation44_mask_montage.png` 和对应 error montage。", "",
             "普遍性结论只限可核验的 cohort-level 历史均值、缓存一致性和本报告的明确 Train101 pooled/macro 统计。图中具体形态、单病例恢复或退化都属于例子。", "",
             "## 下一步最值得解决的问题", "", "优先重做可靠性定义：以训练内交叉验证校准前景/背景错误风险，显式识别高置信 FP/FN；再报告错误覆盖率、正确 TP 保留率和更新后逐例变化。分开评估 HCC 与 whole-liver 的可靠区风险，不把局部病灶结果直接外推到大器官；冻结新策略后再用独立数据验证。", "",
             "## 可复核文件", "", "本目录含匿名 `case_metrics.csv`、`model_manifest.json` 与 `validation_checks.json`；无患者编号、源图像、GT NIfTI 或 checkpoint。图像配准来自共同 reoriented source DWI，display 使用同一切片和固定映射。"]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
