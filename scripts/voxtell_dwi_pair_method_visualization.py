#!/usr/bin/env python3
"""Export exact cached DWI_R / DWI_P / DWI_P-Split training pair examples.

This is a CPU-only visualization/export path. It never loads a model, starts
training, reads segmentation GT, or writes to a historical experiment folder.
The weak input is reconstructed from the immutable pair cache and the exact
normalized training window; the original snapshot pair functions are used to
verify the stored intervention and reliable core.
"""
from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import cm
from matplotlib.patches import Rectangle
import numpy as np
import torch
from scipy import ndimage


ROOT = Path(__file__).resolve().parents[1]
P_SPLIT = ROOT / "outputs/voxtell_dwi_dual_lora_20261227/experiments/DWI_P_Split/attempt-001"
R_RUN = ROOT / "outputs/voxtell_dwi_same_location_20261226/experiments/DWI_R/attempt-001"
P_RUN = ROOT / "outputs/voxtell_dwi_same_location_20261226/experiments/DWI_P/attempt-001"
OUT = ROOT / "outputs/voxtell_dwi_20270105_visualization/05_method_pair_visualization"
SELECTED = [
    ("case_01", "0008877866.nii.gz"),
    ("case_02", "0016377191.nii.gz"),
    ("case_03", "0034092512.nii.gz"),
    ("case_04", "0017484860.nii.gz"),
]

plt.rcParams.update({
    "font.family": "Noto Sans CJK SC",
    "font.size": 9,
    "text.color": "black",
    "axes.labelcolor": "black",
    "axes.edgecolor": "black",
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
})


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_json(path: Path) -> dict:
    if path.is_symlink() or not path.is_file():
        raise FileNotFoundError(f"Missing or unsafe provenance file: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def load_snapshot_modules(config: dict):
    snapshot = Path(config["source_snapshot_dir"]).resolve() / "source"
    paired_path = snapshot / "src/cue_sfda/engine/paired_training.py"
    if not paired_path.is_file():
        raise FileNotFoundError(f"Historical P-Split pair implementation is unavailable: {paired_path}")
    pair_manifest = read_json(Path(config["paired_training"]["cache_dir"]) / "manifest.json")
    expected_hash = pair_manifest["builder_code_hashes"]["src/cue_sfda/engine/paired_training.py"]
    if sha256(paired_path) != expected_hash:
        raise ValueError("P-Split source snapshot does not match the pair-cache builder hash")
    spec = importlib.util.spec_from_file_location("p_split_historical_pairing", paired_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load historical pair module: {paired_path}")
    historical_pairing = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = historical_pairing
    spec.loader.exec_module(historical_pairing)
    dataset_path = ROOT / "src/cue_sfda/dataset_io.py"
    dataset_spec = importlib.util.spec_from_file_location("dwi_visualization_dataset_io", dataset_path)
    if dataset_spec is None or dataset_spec.loader is None:
        raise ImportError(f"Cannot load the project image/split loader: {dataset_path}")
    dataset_io = importlib.util.module_from_spec(dataset_spec)
    sys.modules[dataset_spec.name] = dataset_io
    dataset_spec.loader.exec_module(dataset_io)
    TargetVolumeStore, load_split = dataset_io.TargetVolumeStore, dataset_io.load_split
    return snapshot, historical_pairing, TargetVolumeStore, load_split


def contour(ax, mask: np.ndarray, color: str, width: float = 1.25) -> None:
    if np.asarray(mask, dtype=bool).any():
        ax.contour(np.asarray(mask, dtype=np.float32), levels=[0.5], colors=[color],
                   linewidths=width, origin="lower")


def tint(ax, mask: np.ndarray, color: str, alpha: float = 0.32) -> None:
    mask = np.asarray(mask, dtype=bool)
    if not mask.any():
        return
    rgba = np.zeros((*mask.shape, 4), dtype=np.float32)
    rgb = matplotlib.colors.to_rgb(color)
    rgba[..., :3] = rgb
    rgba[..., 3] = mask.astype(np.float32) * alpha
    ax.imshow(rgba, origin="lower", interpolation="nearest")


def soft_target_overlay(ax, target: np.ndarray, core: np.ndarray) -> None:
    values = np.asarray(target, dtype=np.float32)
    region = np.asarray(core, dtype=bool)
    rgba = cm.magma(np.clip(values, 0.0, 1.0))
    rgba[..., 3] = np.where(region, 0.78, 0.0)
    ax.imshow(rgba, origin="lower", interpolation="nearest")
    contour(ax, region, "#ffdf55", 1.25)


def draw_image(ax, image: np.ndarray, vmin: float, vmax: float, aspect: float,
               overlay: dict | None = None, zoom_rect: tuple[int, int, int, int] | None = None) -> None:
    ax.imshow(image, cmap="gray", vmin=vmin, vmax=vmax, origin="lower", aspect=aspect,
              interpolation="nearest")
    if overlay:
        kind = overlay["kind"]
        if kind == "prediction_core":
            tint(ax, overlay["prediction"], "#e34777", 0.17)
            contour(ax, overlay["prediction"], "#d71f52", 1.05)
            tint(ax, overlay["core"], "#ffd12e", 0.48)
            contour(ax, overlay["core"], "#fff4a3", 1.35)
        elif kind == "core":
            contour(ax, overlay["core"], overlay.get("color", "#ffd12e"), 1.5)
        elif kind == "target":
            soft_target_overlay(ax, overlay["target"], overlay["core"])
        elif kind == "donors":
            tint(ax, overlay["donors"], "#16b6b2", 0.48)
            contour(ax, overlay["donors"], "#067c7b", 0.9)
            contour(ax, overlay["core"], "#ffd12e", 1.25)
        else:
            raise ValueError(f"Unknown overlay kind: {kind}")
    if zoom_rect is not None:
        y0, y1, x0, x1 = zoom_rect
        ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False,
                               edgecolor="#20a7a4", linewidth=1.25))
    ax.set_axis_off()


def local_crop(arr: np.ndarray, crop: tuple[int, int, int, int]) -> np.ndarray:
    y0, y1, x0, x1 = crop
    return np.asarray(arr)[y0:y1, x0:x1]


def crop_overlay(overlay: dict | None, crop: tuple[int, int, int, int]) -> dict | None:
    if overlay is None:
        return None
    result = {"kind": overlay["kind"]}
    for key, value in overlay.items():
        if key == "kind":
            continue
        result[key] = local_crop(value, crop) if isinstance(value, np.ndarray) else value
    return result


def draw_card_axes(fig, grid_cell, card: dict, data: dict, compact: bool = False) -> None:
    inner = grid_cell.subgridspec(3, 1, height_ratios=(0.20, 1.0, 1.0), hspace=0.03)
    ax_title = fig.add_subplot(inner[0, 0])
    ax_full = fig.add_subplot(inner[1, 0])
    ax_zoom = fig.add_subplot(inner[2, 0])
    ax_title.axis("off")
    title_size = 8.4 if compact else 10.4
    note_size = 6.8 if compact else 8.0
    ax_title.text(0.5, 0.88, card["title"], ha="center", va="top", fontsize=title_size,
                  fontweight="bold", transform=ax_title.transAxes)
    ax_title.text(0.5, 0.24, card["note"], ha="center", va="bottom", fontsize=note_size,
                  transform=ax_title.transAxes, wrap=True)
    panel_image = card.get("full_image", data["full_image"])
    draw_image(ax_full, panel_image, data["vmin"], data["vmax"], data["aspect"],
               card.get("full_overlay"), data["crop"])
    draw_image(ax_zoom, local_crop(panel_image, data["crop"]), data["vmin"], data["vmax"],
               data["aspect"], crop_overlay(card.get("full_overlay"), data["crop"]))
    if compact:
        ax_full.text(0.02, 0.96, "完整切片", transform=ax_full.transAxes, fontsize=6.1,
                     color="white", va="top", ha="left",
                     bbox={"facecolor": "black", "alpha": 0.52, "pad": 2, "edgecolor": "none"})
        ax_zoom.text(0.02, 0.96, "病灶放大", transform=ax_zoom.transAxes, fontsize=6.1,
                     color="white", va="top", ha="left",
                     bbox={"facecolor": "black", "alpha": 0.52, "pad": 2, "edgecolor": "none"})
    else:
        ax_full.set_title("完整切片 · 固定窗宽窗位", fontsize=8, pad=2)
        ax_zoom.set_title("病灶局部放大 · 与其他面板同坐标", fontsize=8, pad=2)


def save_panel(path: Path, card: dict, data: dict) -> None:
    fig = plt.figure(figsize=(4.7, 5.8), facecolor="white")
    gs = fig.add_gridspec(1, 1, left=0.08, right=0.92, bottom=0.05, top=0.98)
    draw_card_axes(fig, gs[0, 0], card, data, compact=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=250, facecolor="white")
    plt.close(fig)


def save_composite(path: Path, alias: str, case_meta: dict, data: dict, cards: dict) -> tuple[int, int]:
    fig = plt.figure(figsize=(15.4, 9.8), facecolor="white")
    fig.text(0.5, 0.985, f"DWI-P-Split 同位置弱病灶恢复与背景对照 · {alias}",
             ha="center", va="top", fontsize=15, fontweight="bold")
    fig.text(0.5, 0.957,
             "同一受体、切片、裁剪和灰度窗 · 缓存 raw 软目标 · 不含 GT",
             ha="center", va="top", fontsize=9)
    gs = fig.add_gridspec(2, 4, left=0.025, right=0.975, bottom=0.055, top=0.925,
                          wspace=0.045, hspace=0.11)
    top_names = ["original", "raw_core", "weak", "recovery"]
    bottom_names = ["receiver", "donor", "control", "control_supervision"]
    cells = {}
    for row, names in enumerate((top_names, bottom_names)):
        for col, name in enumerate(names):
            draw_card_axes(fig, gs[row, col], cards[name], data, compact=True)
            cells[(row, col)] = gs[row, col].get_position(fig)

    def arrow(start, end, color="#333333", lw=1.25, connection="arc3"):
        fig.add_artist(matplotlib.patches.FancyArrowPatch(
            start, end, transform=fig.transFigure, arrowstyle="-|>",
            mutation_scale=9, linewidth=lw, color=color,
            connectionstyle=connection, zorder=10,
        ))

    # Main recovery branch.
    for c0, c1 in ((0, 1), (1, 2), (2, 3)):
        a, b = cells[(0, c0)], cells[(0, c1)]
        y = (a.y0 + a.y1) / 2
        arrow((a.x1 + 0.002, y), (b.x0 - 0.002, y))
    # Split from the same raw reliable core to the local background pool, then x0 and its control.
    a, b = cells[(0, 1)], cells[(1, 1)]
    arrow(((a.x0 + a.x1) / 2, a.y0 - 0.002), ((b.x0 + b.x1) / 2, b.y1 + 0.002),
          color="#148582")
    for c0, c1 in ((1, 2), (2, 3)):
        a, b = cells[(1, c0)], cells[(1, c1)]
        y = (a.y0 + a.y1) / 2
        arrow((a.x1 + 0.002, y), (b.x0 - 0.002, y), color="#148582")
    fig.text(0.5, 0.034,
             "金色 = K · 洋红 = 原始预测 · 青色 = 局部 R_bg 池 · 热色 = raw p1 (0–1)",
             ha="center", va="bottom", fontsize=7.8)
    fig.text(0.5, 0.016,
             "恢复：K 上缓存 raw p1 的 BCE。对照：同一 K 上的 raw s0 锚点 + pair margin；没有二值背景标签。",
             ha="center", va="bottom", fontsize=7.8)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=250, facecolor="white")
    size = (int(round(fig.get_figwidth() * 250)), int(round(fig.get_figheight() * 250)))
    plt.close(fig)
    return int(size[0]), int(size[1])


def read_training_pair_uses(training_log: Path) -> dict[tuple[str, int], list[int]]:
    uses: dict[tuple[str, int], list[int]] = {}
    with training_log.open("r", encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            record = json.loads(line)
            paired = record.get("paired_auxiliary")
            if paired:
                key = (str(record["case_id"]), int(paired["sample_id"]))
                uses.setdefault(key, []).append(int(record["step"]))
    return uses


def case_data(alias: str, case_name: str, config: dict, snapshot: Path, pairing,
              TargetVolumeStore, train_by_name: dict, pair_manifest: dict,
              raw_manifest: dict, view_manifest: dict,
              training_uses_by_group: dict[str, dict]) -> tuple[dict, dict]:
    pair_root = Path(config["paired_training"]["cache_dir"]).resolve()
    supervision_root = Path(config["local_dice"]["cache_dir"]).resolve()
    view_root = Path(config["local_dice"]["view_cache_dir"]).resolve()
    cache_id = case_name[:-7]
    pair_path = pair_root / "cases" / f"{cache_id}.npz"
    supervision_path = supervision_root / f"{cache_id}.npz"
    view_path = view_root / f"{cache_id}.npz"
    for path in (pair_path, supervision_path, view_path):
        if path.is_symlink() or not path.is_file():
            raise FileNotFoundError(f"Missing or unsafe selected-case asset: {path}")
    if sha256(pair_path) != pair_manifest["cases"][case_name]["sha256"]:
        raise ValueError(f"Selected pair cache hash mismatch for {case_name}")
    if sha256(supervision_path) != raw_manifest["cases"][case_name]["cache_sha256"]:
        raise ValueError(f"Selected reliable-region cache hash mismatch for {case_name}")
    if sha256(view_path) != view_manifest["probability_files"][cache_id]:
        raise ValueError(f"Selected raw prediction cache hash mismatch for {case_name}")

    with np.load(pair_path, allow_pickle=False) as archive:
        pair_meta = json.loads(str(archive["metadata"].item()))
        sample_rows = pair_meta["samples"]
        if not sample_rows:
            raise ValueError(f"Selected case has no cached pair: {case_name}")
        sample = sample_rows[0]
        sample_id = int(sample["sample_id"])
        suffix = f"{sample_id:03d}"
        x0_cache = archive[f"x0_{suffix}"].astype(np.float32, copy=True)
        core_cache = archive[f"core_{suffix}"].astype(bool, copy=True)
        target_cache = archive[f"target_{suffix}"].astype(np.float32, copy=True)
    if sample_id != 0:
        raise ValueError("Selected first cached sample must have sample_id 0")
    group_steps = {group: uses.get((case_name, sample_id), [])
                   for group, uses in training_uses_by_group.items()}
    if any(not steps for steps in group_steps.values()):
        raise ValueError(f"A historical training log never used selected pair {case_name}/{sample_id}: {group_steps}")
    steps = group_steps["DWI_P_Split"]
    if case_name not in pair_manifest["high_train_cases"]:
        raise ValueError(f"Selected pair is not in the frozen P-Split High Train59 set: {case_name}")
    if pair_meta.get("gt_used") is not False:
        raise ValueError(f"Pair cache is not label-free for {case_name}")

    with np.load(view_path, allow_pickle=False) as archive:
        raw_original = archive["original"].astype(np.float32, copy=False).squeeze()
        prompt_views = archive["prompt_views"].astype(np.float32, copy=False)
        image_views = archive["image_views"].astype(np.float32, copy=False)
        view_meta = json.loads(str(archive["metadata"].item()))
    with np.load(supervision_path, allow_pickle=False) as archive:
        reliable_fg = archive["reliable_fg"].astype(bool, copy=False)
        reliable_bg = archive["reliable_bg"].astype(bool, copy=False)
        valid = archive["valid"].astype(bool, copy=False)
        supervision_meta = json.loads(str(archive["metadata"].item()))
    if view_meta.get("model_identity") != pair_manifest["source_model_identity"]:
        raise ValueError(f"Raw prediction identity differs from pair cache for {case_name}")
    if supervision_meta.get("gt_used") is not False:
        raise ValueError(f"Reliable-region cache used GT for {case_name}")

    roi = tuple(slice(int(a), int(b)) for a, b in supervision_meta["roi_slicer"])
    raw_padded = np.zeros(valid.shape, dtype=np.float32)
    raw_padded[roi] = raw_original
    threshold = float(config["method"]["probability_threshold"])
    components = pairing.supported_core(
        raw_original, prompt_views, image_views, reliable_fg[roi], threshold=threshold,
    )
    region_index = int(sample["region_id"]) - 1
    if region_index < 0 or region_index >= len(components):
        raise ValueError(f"Cached region index is absent from frozen supported-core rule: {case_name}")
    domain_roi, core_roi = components[region_index]
    domain_full = np.zeros(valid.shape, dtype=bool)
    core_full = np.zeros(valid.shape, dtype=bool)
    domain_full[roi] = domain_roi
    core_full[roi] = core_roi
    slicer = tuple(slice(int(a), int(b)) for a, b in sample["window"])
    core_expected = core_full[slicer]
    domain_patch = domain_full[slicer]
    if not np.array_equal(core_expected, core_cache):
        raise ValueError(f"Cached core differs from the exact frozen selection rule for {case_name}")
    if int(domain_patch.sum()) != int(sample["component_voxels_in_window"]):
        raise ValueError(f"Cached domain size differs from frozen component for {case_name}")

    case = train_by_name[case_name]
    store = TargetVolumeStore(tuple(int(v) for v in config["data"]["patch_size"]), cache_size=1)
    volume, slicers, geometry = store.sliding_window_with_geometry(
        case, float(config["data"]["tile_step_size"]),
    )
    if tuple(geometry["padded_shape"]) != tuple(valid.shape) or tuple(geometry["roi_slicer"]) != roi:
        raise ValueError(f"Training patch geometry differs from cached supervision for {case_name}")
    if slicer not in slicers:
        raise ValueError(f"Cached intervention window is not in the exact training grid for {case_name}")
    x1 = volume[(0, *slicer)].detach().cpu().numpy().astype(np.float32, copy=False)
    if x1.shape != x0_cache.shape or core_cache.shape != x0_cache.shape:
        raise ValueError(f"Selected cache and training input patch geometry differ for {case_name}")
    stable_patch = reliable_bg[slicer] & valid[slicer]
    all_predicted_patch = (raw_padded >= threshold)[slicer]
    valid_patch = valid[slicer]
    spacing = tuple(float(value) for value in geometry["spacing"])
    rebuilt_x0, _, edit_meta = pairing.local_background_replacement(
        x1, domain_patch, stable_patch, all_predicted_patch, valid_patch, spacing,
        background_radius_mm=float(config["paired_training"]["background_radius_mm"]),
        feather_width_mm=float(config["paired_training"]["feather_width_mm"]),
        minimum_background_voxels=int(config["paired_training"]["minimum_background_voxels"]),
    )
    if rebuilt_x0 is None:
        raise ValueError(f"Historical background constructor rejects the cached sample for {case_name}")
    x0_error = float(np.max(np.abs(rebuilt_x0 - x0_cache)))
    if x0_error > 1e-6:
        raise ValueError(f"Cached x0 differs from historical constructor by {x0_error:g} for {case_name}")
    alpha = float(sample["alpha"])
    weak = x0_cache + alpha * (x1 - x0_cache)
    torch_x0 = torch.from_numpy(x0_cache.copy())
    torch_x1 = torch.from_numpy(np.ascontiguousarray(x1))
    weak_reference = (torch_x0 + alpha * (torch_x1 - torch_x0)).numpy()
    weak_error = float(np.max(np.abs(weak - weak_reference)))
    if weak_error > 1e-6:
        raise ValueError(f"Reconstructed weak input differs from training formula by {weak_error:g}")
    if target_cache.shape != (len(sample["prompt_indices"]), int(core_cache.sum())):
        raise ValueError(f"Cached recovery target does not align with reliable core for {case_name}")
    if not np.isfinite(target_cache).all():
        raise FloatingPointError(f"Cached recovery target is non-finite for {case_name}")

    # Exact physical-intensity display. The network uses this same image after
    # the training z-score transform; cached x0/weak are inverted only for display.
    from nnunetv2.imageio.nibabel_reader_writer import NibabelIOWithReorient
    from nnunetv2.preprocessing.cropping.cropping import crop_to_nonzero
    image_raw, _properties = NibabelIOWithReorient().read_images([str(case.image_path)])
    raw_crop, _, _ = crop_to_nonzero(image_raw.astype(np.float32, copy=False), None)
    raw_roi = np.asarray(raw_crop[0], dtype=np.float32)
    mean = float(raw_roi.mean())
    std = max(float(raw_roi.std()), 1e-8)
    normalized_roi = (raw_roi - mean) / std
    normalized_ref = np.zeros(valid.shape, dtype=np.float32)
    normalized_ref[roi] = normalized_roi
    x1_match = float(np.max(np.abs(normalized_ref - volume[0].detach().cpu().numpy())))
    if x1_match > 1e-5:
        raise ValueError(f"Raw DWI and training z-score input differ by {x1_match:g} for {case_name}")
    raw_display = np.zeros(valid.shape, dtype=np.float32)
    raw_display[roi] = raw_roi
    weak_display_patch = raw_display[slicer].copy()
    control_display_patch = raw_display[slicer].copy()
    weak_display_patch[valid_patch] = weak[valid_patch] * std + mean
    control_display_patch[valid_patch] = x0_cache[valid_patch] * std + mean
    z_local = int(np.argmax(core_cache.sum(axis=(1, 2))))
    z_global = int(slicer[0].start) + z_local
    full_image = raw_display[z_global].copy()
    full_weak = full_image.copy()
    full_control = full_image.copy()
    ys, xs = slicer[1], slicer[2]
    full_weak[ys, xs] = weak_display_patch[z_local]
    full_control[ys, xs] = control_display_patch[z_local]

    core2 = core_cache[z_local]
    domain2 = domain_patch[z_local]
    # Map the [prompt, K] cache target onto the full 3-D core in C-order.
    target_volume = np.zeros(core_cache.shape, dtype=np.float32)
    target_volume.reshape(-1)[core_cache.reshape(-1)] = target_cache.mean(axis=0)
    target2 = target_volume[z_local]

    labels, _count = ndimage.label((raw_padded >= threshold))
    core_labels = np.unique(labels[core_full & (labels > 0)])
    prediction_full = np.isin(labels, core_labels) if core_labels.size else np.zeros_like(valid)
    prediction2 = prediction_full[z_global]
    core_full_in_window = np.zeros(valid.shape, dtype=bool)
    core_full_in_window[slicer] = core_cache
    core_global2 = core_full_in_window[z_global]
    target_global2 = np.zeros(full_image.shape, dtype=np.float32)
    target_global2[ys, xs] = target2

    outside_distance = ndimage.distance_transform_edt(~domain_patch, sampling=spacing)
    donor_patch = (valid_patch & stable_patch & ~all_predicted_patch &
                   (outside_distance > 0) &
                   (outside_distance <= float(config["paired_training"]["background_radius_mm"])))
    donor_full = np.zeros(valid.shape, dtype=bool)
    donor_full[slicer] = donor_patch
    donor2 = donor_full[z_global]

    # Crop is fixed once from K and reused unchanged in every panel.
    yy, xx = np.where(core2)
    if len(yy) == 0:
        raise ValueError(f"Chosen display slice has no reliable core for {case_name}")
    pad_y = max(18, int(round((yy.max() - yy.min() + 1) * 0.60)))
    pad_x = max(18, int(round((xx.max() - xx.min() + 1) * 0.60)))
    y0 = max(0, int(ys.start) + int(yy.min()) - pad_y)
    y1 = min(full_image.shape[0], int(ys.start) + int(yy.max()) + 1 + pad_y)
    x0c = max(0, int(xs.start) + int(xx.min()) - pad_x)
    x1c = min(full_image.shape[1], int(xs.start) + int(xx.max()) + 1 + pad_x)
    crop = (y0, y1, x0c, x1c)
    intensity_values = raw_roi[np.isfinite(raw_roi)]
    vmin, vmax = (float(value) for value in np.percentile(intensity_values, (1.0, 99.0)))
    if vmax <= vmin:
        raise ValueError(f"Invalid fixed grayscale window for {case_name}")
    target_mean = float(target_cache.mean())
    target_median = float(np.median(target_cache))
    selected_prompt_names = list(sample["prompt_names"])
    prompt_indices = [int(value) for value in sample["prompt_indices"]]
    s1 = np.asarray(sample["raw_s1"], dtype=np.float64)[prompt_indices]
    s0 = np.asarray(sample["raw_s0"], dtype=np.float64)[prompt_indices]
    sa = np.asarray(sample["raw_sa"], dtype=np.float64)[prompt_indices]
    margin = 0.5 * (s1 - sa)
    controls = [
        {"prompt": name, "raw_s1": float(v1), "raw_s0": float(v0),
         "raw_sa": float(va), "pair_margin": float(vm)}
        for name, v1, v0, va, vm in zip(selected_prompt_names, s1, s0, sa, margin)
    ]

    data = {
        "full_image": full_image, "weak_image": full_weak, "control_image": full_control,
        "prediction": prediction2, "core": core_global2, "target": target_global2, "donors": donor2,
        "crop": crop, "vmin": vmin, "vmax": vmax,
        "aspect": float(spacing[1] / spacing[2]), "z_global": z_global,
    }
    details = {
        "alias": alias, "case_id": case_name, "sample_id": sample_id,
        "P_Split_training_steps": steps, "training_steps_by_group": group_steps,
        "display_window": {
            "training_window_zyx": sample["window"], "slice_z_padded": z_global,
            "slice_z_within_training_window": z_local,
            "lesion_zoom_yx_in_full_slice": [[y0, y1], [x0c, x1c]],
        },
        "alpha": alpha, "reliable_core_voxels": int(core_cache.sum()),
        "core_voxels_on_display_slice": int(core2.sum()),
        "component_voxels_in_training_window": int(domain_patch.sum()),
        "local_stable_background_voxels": int(donor_patch.sum()),
        "recovery_target_selected_prompts": selected_prompt_names,
        "recovery_target_mean": target_mean, "recovery_target_median": target_median,
        "control_score_targets": controls,
        "edit_metadata_from_cache": sample["edit"],
        "validation": {
            "pair_cache_sha256_match": True,
            "raw_prediction_cache_sha256_match": True,
            "reliable_cache_sha256_match": True,
            "core_matches_historical_supported_core": True,
            "x0_rebuilt_by_historical_constructor_max_abs_error": x0_error,
            "weak_formula_torch_reference_max_abs_error": weak_error,
            "raw_to_training_zscore_max_abs_error": x1_match,
            "cached_recovery_target_shape": list(target_cache.shape),
            "gt_read": False,
            "model_forward": False,
            "training_started": False,
        },
    }
    return data, details


def make_cards(data: dict, detail: dict) -> dict:
    fmt = lambda value: f"{value:.2f}"
    core_n = detail["reliable_core_voxels"]
    alpha = detail["alpha"]
    prompt_count = len(detail["recovery_target_selected_prompts"])
    s0s = [row["raw_s0"] for row in detail["control_score_targets"]]
    ms = [row["pair_margin"] for row in detail["control_score_targets"]]
    return {
        "original": {
            "title": "1 · 原始 DWI",
            "note": "受体原图；所有面板共用同一切片、灰度窗和放大坐标。",
            "full_overlay": None,
        },
        "raw_core": {
            "title": "2 · 原始预测 + 可靠病灶核心 K",
            "note": f"原始预测轮廓；金色 K = {core_n:,} 个可靠前景体素。",
            "full_overlay": {"kind": "prediction_core", "prediction": data["prediction"],
                             "core": data["core"]},
        },
        "weak": {
            "title": "3 · 弱病灶训练输入 xα",
            "note": f"缓存 α={alpha:g}；亮病灶衰减，K 仍接受前景恢复监督。",
            "full_image": data["weak_image"],
            "full_overlay": {"kind": "core", "core": data["core"], "color": "#ffd12e"},
        },
        "recovery": {
            "title": "4 · 恢复监督",
            "note": f"K 上缓存的 raw p1 软目标；色阶 0–1，均值 {fmt(detail['recovery_target_mean'])}，{prompt_count} 个提示词。",
            "full_image": data["weak_image"],
            "full_overlay": {"kind": "target", "target": data["target"], "core": data["core"]},
        },
        "receiver": {
            "title": "同一受体位置",
            "note": "背景对照不移动病灶坐标；背景样本来自该病例局部 R_bg。",
            "full_overlay": {"kind": "core", "core": data["core"], "color": "#ffd12e"},
        },
        "donor": {
            "title": "5 · 局部可靠背景来源 R_bg",
            "note": f"青色为同病例、距目标 ≤12 mm 的稳定背景采样池；{detail['local_stable_background_voxels']:,} 体素。",
            "full_overlay": {"kind": "donors", "donors": data["donors"], "core": data["core"]},
        },
        "control": {
            "title": "6 · 同位置背景对照输入 x0",
            "note": "K 位置由局部稳定背景场替换，3 mm 余弦羽化。",
            "full_image": data["control_image"],
            "full_overlay": {"kind": "core", "core": data["core"], "color": "#ffd12e"},
        },
        "control_supervision": {
            "title": "7 · 背景响应约束",
            "note": (f"同一 K；raw s0 锚点 {min(s0s):.1f}…{max(s0s):.1f}，"
                     f"margin {min(ms):.1f}…{max(ms):.1f}。不是二值背景标签。"),
            "full_image": data["control_image"],
            "full_overlay": {"kind": "core", "core": data["core"], "color": "#ef6a42"},
        },
    }


def report_text(case_details: list[dict], output: Path, pair_manifest_sha: str,
                snapshot_id: str, split_sha: str, best_dice: float,
                independent_best_dice: float) -> str:
    rows = []
    for d in case_details:
        steps = ", ".join(str(x) for x in d["P_Split_training_steps"])
        r_steps = ", ".join(str(x) for x in d["training_steps_by_group"]["DWI_R"])
        p_steps = ", ".join(str(x) for x in d["training_steps_by_group"]["DWI_P"])
        rows.append(
            f"| {d['alias']} | `{d['case_id']}` | {d['sample_id']} | {d['alpha']:g} | "
            f"{d['reliable_core_voxels']:,} | {r_steps} | {p_steps} | {steps} | "
            f"`{d['alias']}/complete_method_pair.png` |"
        )
    first = case_details[0]
    prompt_rows = []
    for item in first["control_score_targets"]:
        prompt_rows.append(
            f"| {item['prompt']} | {item['raw_s1']:.3f} | {item['raw_sa']:.3f} | "
            f"{item['raw_s0']:.3f} | {item['pair_margin']:.3f} |"
        )
    return f"""# DWI 弱病灶恢复与同位置背景对照：真实训练样本

## 范围和来源

本导出只做方法可视化，没有启动模型前向、正式训练或 GT 评估。图像来自 WCH_MRI145 DWI 的 Train101；每个案例和 `sample_id` 都分别出现在 DWI_R、DWI_P、DWI_P-Split 三组的实际 pair training log 中。既有训练 best Validation44 Dice 为 **{best_dice:.9f}**，best reload 独立评估为 **{independent_best_dice:.9f}**；本任务复用既有记录，不重新评估。

P-Split 实验：`outputs/voxtell_dwi_dual_lora_20261227/experiments/DWI_P_Split/attempt-001/`。DWI_R、DWI_P 和 DWI_P-Split 的配置共同指向 `outputs/voxtell_dwi_same_location_20261226/assets/hcc/raw_pairs/`；训练时没有重新选取可靠病灶。配对缓存清单 SHA-256：`{pair_manifest_sha}`。使用的历史源码快照：`{snapshot_id}`；数据 split SHA-256：`{split_sha}`。

| 图中别名 | Train101 病例 ID | cache sample_id | α | K 体素数 | DWI_R steps | DWI_P steps | P-Split steps | 完整组合图 |
|---|---|---:|---:|---:|---|---|---|---|
{chr(10).join(rows)}

## 代码定义的可靠区域与输入构造

**可靠病灶核心 K。** 冻结 raw VoxTell 主预测按 `p ≥ 0.5` 形成 3D 连通域。可靠前景 `R_fg` 来自原始实验缓存：图像视图和提示词视图的 class-aware local-Dice 不确定性按 0.2/0.8 加权（前景核 1、背景核 5），前景/背景分别以 Otsu 截点选可靠像素。对每个原始预测连通域，再与 `R_fg`、至少 3/4 提示词预测支持以及至少 6/10 图像视图支持相交，得到缓存的 supported core。它是无 GT 的固定区域。

**弱化与恢复目标。** 对受体原始训练输入 patch `x1`，历史构造函数把该连通域 `D` 置换为邻近稳定 `R_bg` 的局部背景场 `x0`：半径 12 mm 内至少 64 个稳定背景体素；按物理空间 `σ=6 mm` 做 normalized-Gaussian 背景估计，以最近 `R_bg` 残差补回匹配纹理，残差缩放限于 0.5–2；目标内权重为 1，外侧 3 mm 使用余弦羽化。弱输入是精确的线性插值 `xα = x0 + α(x1−x0)`。正式缓存从 `{0.75, 0.5, 0.25}` 中按原始响应严格顺序筛选 α 和提示词；本图显示缓存实际 α。恢复目标是在 K 上缓存的冻结 raw 原始预测概率 `p1`，使用 BCE-with-logits。目标不是 GT。

**同位置背景对照。** `x0` 与弱输入使用完全相同的受体 patch、切片和 K 坐标。背景来源是同一病例目标附近的稳定 `R_bg` 池；不存在其他病例或远处供体。该池是高斯场和最近残差的局部来源，不是把一个 donor patch 直接剪贴到目标上。图中青色显示构造函数的局部 R_bg 来源位置。

控制分支在同一个 K 上约束模型响应。对每个选中提示词，代码读取缓存 raw 分数 `s1`（原图）、`sa`（弱图）、`s0`（背景对照），令 `g_a = mean(z_a[K])−sa`、`g_0 = mean(z_0[K])−s0`、`m = 0.5(s1−sa)`；pair loss 为 `ReLU(m−(g_a−g_0)) + 2|g_0|`。因此它是“控制响应保持 raw s0 锚定，并要求弱病灶恢复响应高于背景控制”的同位置约束；**代码没有给 x0 赋一个二值背景伪标签**。

| 第一个导出样本提示词 | raw `s1` | raw 弱输入 `sa` | raw 控制 `s0` | `0.5(s1−sa)` margin |
|---|---:|---:|---:|---:|
{chr(10).join(prompt_rows)}

## DWI_R、DWI_P 与 P-Split 的监督差异

- **DWI_R：** 对 `xα` 在 K 上做 raw `p1` 软目标恢复 BCE；控制输入不形成有梯度的 pair 约束。
- **DWI_P：** 保留同一恢复项，并加入上述 raw 锚定的同位置 pair loss。
- **DWI_P-Split：** 沿用 P 的恢复与 pair 目标，并将配对辅助更新路由到 dual-LoRA 的 low 路由；病例主训练仍按冻结 High/Low route 走相应分支。它不是独立重造一份样本或供体。

恢复项针对漏检恢复，控制项针对同位置背景响应；二者共享 K 和受体坐标。由此图表达的“恢复弱病灶、限制背景扩张”与真实目标一致。对照目标实际是 raw response anchor + pair margin，不应解释成逐像素背景分类监督。

## 图像和文件对应

每个 `case_0N/` 含 7 张独立 PNG 和一张组合图：

1. `01_original_dwi.png`：原始 DWI 受体图。
2. `02_raw_prediction_reliable_core.png`：原始预测连通域轮廓及可靠核心 K。
3. `03_weak_training_input.png`：从缓存 `x0` 和 exact `x1` 按缓存 α 重建的实际弱输入。
4. `04_recovery_soft_target.png`：weak input 上的缓存 raw `p1` 软目标，仅显示 K。
5. `05_local_background_source.png`：同病例局部稳定 `R_bg` 来源位置与 K。
6. `06_same_position_control_input.png`：缓存 `x0` 背景对照输入。
7. `07_control_response_supervision.png`：同一 K 的控制响应锚点和 margin 约束区域。
8. `complete_method_pair.png`：横向双分支组合图，宽度至少 3000 px。

图中的完整切片用于显示受体上下文；弱/控制面板在训练窗口覆盖处放入缓存输入，其外区域保留原始上下文，模型实际训练输入由下方 zoom 及缓存 192³ patch 确定。灰度窗宽/窗位由该病例原始 DWI 非零 ROI 的 1st/99th percentiles 固定一次，full slice 和 lesion zoom 以及所有输入面板共用。弱/控制值为 exact 训练 z-score 输入的线性逆变换，仅为物理 DWI 灰度显示，不改变输入。zoom 方框与完整切片共用受体坐标。图中未使用或展示 GT。

## 一致性校验

`validation_checks.json` 记录每个图的 pair、raw probability 和 reliability cache 哈希检查，冻结 supported-core 规则复算，历史背景构造函数复算 `x0` 的最大绝对误差、weak 线性公式与 Torch 公式差异、DWI 原图到正式训练 z-score 的误差，以及该 `(case_id, sample_id)` 在 P-Split 训练日志中的实际 step。导出中没有做模型 forward，未读取标签 GT。

## PPT 推荐

- `recommended/recommended_01_case_01.png`：α=0.25，完整亮病灶到弱输入的差异直观。
- `recommended/recommended_02_case_03.png`：核心较大且 α=0.5，便于讲解两项监督如何共享同一位置。
"""


def main() -> None:
    if OUT.exists() and any(OUT.iterdir()):
        raise FileExistsError(f"Refusing to overwrite existing visualization output: {OUT}")
    config = read_json(P_SPLIT / "resolved_config.json")
    if config.get("group") != "DWI_P_Split" or config.get("task") != "hcc":
        raise ValueError("Resolved config is not the historical HCC DWI_P_Split run")
    snapshot, pairing, TargetVolumeStore, load_split = load_snapshot_modules(config)
    pair_root = Path(config["paired_training"]["cache_dir"]).resolve()
    raw_root = Path(config["local_dice"]["cache_dir"]).resolve()
    view_root = Path(config["local_dice"]["view_cache_dir"]).resolve()
    pair_manifest_path = pair_root / "manifest.json"
    raw_manifest_path = raw_root.parent / "manifest.json"
    view_manifest_path = view_root.parent / "experiment_manifest.json"
    pair_manifest = read_json(pair_manifest_path)
    raw_manifest = read_json(raw_manifest_path)
    view_manifest = read_json(view_manifest_path)
    expected_builder_hashes = pair_manifest["builder_code_hashes"]
    for rel, digest in expected_builder_hashes.items():
        source_path = snapshot / rel if rel.startswith("src/") or rel.startswith("scripts/") else ROOT / rel
        if not source_path.is_file() or sha256(source_path) != digest:
            raise ValueError(f"Historical pair-cache builder source hash mismatch: {rel}")
    if (pair_manifest.get("gt_used") is not False or raw_manifest.get("gt_used") is not False or
            pair_manifest.get("source_model_identity") != raw_manifest.get("source_model_identity") or
            pair_manifest.get("source_model_identity") != view_manifest.get("model_identity") or
            pair_manifest.get("raw_supervision_manifest_sha256") != sha256(raw_manifest_path) or
            pair_manifest.get("raw_view_manifest_sha256") != sha256(view_manifest_path)):
        raise ValueError("Raw prediction, reliability, and pair cache provenance is not bound")
    train_cases, validation_cases = load_split(config["data"]["image_dir"], config["data"]["split_json"])
    if len(train_cases) != 101 or len(validation_cases) != 44:
        raise ValueError(f"Unexpected historical split size: {len(train_cases)}/{len(validation_cases)}")
    if sha256(Path(config["data"]["split_json"])) != pair_manifest["split_sha256"]:
        raise ValueError("Current split file differs from the cached Train101/Validation44 split")
    train_by_name = {case.name: case for case in train_cases}
    training_uses_by_group = {}
    for group, run in (("DWI_R", R_RUN), ("DWI_P", P_RUN), ("DWI_P_Split", P_SPLIT)):
        historical_config = read_json(run / "resolved_config.json")
        if (historical_config.get("group") != group or
                Path(historical_config["paired_training"]["cache_dir"]).resolve() != pair_root or
                historical_config.get("prompts", {}).get("hcc") != pair_manifest.get("prompts")):
            raise ValueError(f"Historical {group} config does not bind to this pair cache/prompt set")
        training_uses_by_group[group] = read_training_pair_uses(run / "training.jsonl")
    output_cases = []
    checks = {
        "status": "passed",
        "historical_group": "DWI_P_Split",
        "source_snapshot": str(snapshot),
        "pair_manifest_sha256": sha256(pair_manifest_path),
        "raw_supervision_manifest_sha256": sha256(raw_manifest_path),
        "raw_view_manifest_sha256": sha256(view_manifest_path),
        "split_sha256": pair_manifest["split_sha256"],
        "gt_read": False,
        "model_forward": False,
        "training_started": False,
        "cases": [],
    }
    for alias, case_name in SELECTED:
        if case_name not in train_by_name:
            raise ValueError(f"Selected visualization case is outside Train101: {case_name}")
        data, detail = case_data(alias, case_name, config, snapshot, pairing,
                                 TargetVolumeStore, train_by_name, pair_manifest,
                                 raw_manifest, view_manifest, training_uses_by_group)
        cards = make_cards(data, detail)
        case_dir = OUT / alias
        panel_names = [
            ("original", "01_original_dwi.png"),
            ("raw_core", "02_raw_prediction_reliable_core.png"),
            ("weak", "03_weak_training_input.png"),
            ("recovery", "04_recovery_soft_target.png"),
            ("donor", "05_local_background_source.png"),
            ("control", "06_same_position_control_input.png"),
            ("control_supervision", "07_control_response_supervision.png"),
        ]
        for card_key, filename in panel_names:
            card = dict(cards[card_key])
            if "full_image" not in card:
                card["full_image"] = data["full_image"]
            save_panel(case_dir / filename, card, data)
        combo_size = save_composite(case_dir / "complete_method_pair.png", alias, detail, data, cards)
        if combo_size[0] < 3000:
            raise ValueError(f"Combination image is below the required width: {combo_size}")
        detail["complete_method_pair_pixels"] = list(combo_size)
        detail["panel_files"] = [filename for _, filename in panel_names]
        output_cases.append(detail)
        checks["cases"].append({"alias": alias, **detail["validation"],
                                "training_steps_by_group": detail["training_steps_by_group"],
                                "sample_id": detail["sample_id"],
                                "complete_method_pair_pixels": list(combo_size)})

    recommendation_dir = OUT / "recommended"
    recommendation_dir.mkdir(parents=True, exist_ok=True)
    for index, alias in enumerate(("case_01", "case_03"), start=1):
        source = OUT / alias / "complete_method_pair.png"
        destination = recommendation_dir / f"recommended_0{index}_{alias}.png"
        destination.write_bytes(source.read_bytes())
    best_dice = float(read_json(P_SPLIT / "done.json")["best_validation_dice"])
    independent_best_dice = float(read_json(P_SPLIT / "validation/best_reload/metrics_summary.json")["mean_dice"])
    report = report_text(output_cases, OUT, sha256(pair_manifest_path),
                         snapshot.parent.name, pair_manifest["split_sha256"], best_dice,
                         independent_best_dice)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "REPORT.md").write_text(report, encoding="utf-8")
    (OUT / "validation_checks.json").write_text(json.dumps(checks, indent=2, ensure_ascii=False) + "\n",
                                                encoding="utf-8")
    (OUT / "case_mapping.json").write_text(json.dumps(output_cases, indent=2, ensure_ascii=False) + "\n",
                                           encoding="utf-8")
    print(json.dumps({"status": "ok", "output": str(OUT), "case_count": len(output_cases),
                      "pair_manifest_sha256": sha256(pair_manifest_path),
                      "composites": [x["complete_method_pair_pixels"] for x in output_cases]},
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
