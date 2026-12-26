"""CPU-only confidence diagnostics over frozen W predictions and Validation44 labels."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path

import numpy as np


MAP_NAMES = ("S", "H", "BIM", "S_times_H", "S_times_BIM")


def _json_write(path: Path, payload: dict) -> None:
    temporary = path.with_name(path.name + f".{os.getpid()}.writing")
    try:
        with temporary.open("w", encoding="utf-8") as stream:
            json.dump(payload, stream, sort_keys=True, indent=2,
                      ensure_ascii=False, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.is_file() and not temporary.is_symlink():
            released = temporary.stat(follow_symlinks=False).st_size
            try:
                temporary.unlink()
                with (path.parent / "cleanup.jsonl").open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps({"file": temporary.name,
                                             "reason": "uncommitted diagnostic JSON write",
                                             "released_bytes": released}, sort_keys=True) + "\n")
            except OSError:
                pass


def _entropy_confidence(probability: np.ndarray) -> np.ndarray:
    value = np.clip(np.asarray(probability, dtype=np.float32), 0.0, 1.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        left = np.where(value > 0, value * np.log2(np.maximum(value, np.finfo(np.float32).tiny)), 0.0)
        complement = 1.0 - value
        right = np.where(complement > 0,
                         complement * np.log2(np.maximum(complement, np.finfo(np.float32).tiny)), 0.0)
    return np.clip(1.0 + left + right, 0.0, 1.0).astype(np.float32, copy=False)


def _bim_confidence(probability: np.ndarray) -> np.ndarray:
    value = np.clip(np.asarray(probability, dtype=np.float32), 0.0, 1.0)
    low = np.minimum(value, 1.0 - value)
    high = np.maximum(value, 1.0 - value)
    return np.clip(1.0 - low / np.maximum(high, np.finfo(np.float32).tiny), 0.0, 1.0)


def _otsu_threshold(values: np.ndarray, bins: int = 256) -> float:
    histogram, edges = np.histogram(np.clip(values, 0.0, 1.0), bins=bins, range=(0.0, 1.0))
    counts = histogram.astype(np.float64)
    centers = (edges[:-1] + edges[1:]) * 0.5
    total = counts.sum()
    if total <= 0:
        return 1.0
    cumulative = np.cumsum(counts)
    weighted = np.cumsum(counts * centers)
    left = cumulative
    right = total - left
    safe_left = np.maximum(left, 1.0)
    safe_right = np.maximum(right, 1.0)
    mean_left = weighted / safe_left
    mean_right = (weighted[-1] - weighted) / safe_right
    between = left * right * (mean_left - mean_right) ** 2
    between[(left == 0) | (right == 0)] = -1.0
    return float(centers[int(np.argmax(between))])


def _binary_auc(scores: np.ndarray, labels: np.ndarray) -> tuple[float | None, float | None]:
    scores = np.asarray(scores, dtype=np.float64).reshape(-1)
    labels = np.asarray(labels, dtype=bool).reshape(-1)
    positives = int(labels.sum())
    negatives = int(labels.size - positives)
    if positives == 0 or negatives == 0:
        return None, None
    order = np.argsort(scores, kind="mergesort")
    sorted_scores = scores[order]
    ranks = np.empty(scores.size, dtype=np.float64)
    start = 0
    while start < scores.size:
        end = start + 1
        while end < scores.size and sorted_scores[end] == sorted_scores[start]:
            end += 1
        ranks[order[start:end]] = 0.5 * (start + 1 + end)
        start = end
    auc = (float(ranks[labels].sum()) - positives * (positives + 1) / 2.0) / (positives * negatives)
    descending = np.argsort(-scores, kind="mergesort")
    ordered_labels = labels[descending].astype(np.int64)
    true_positive = np.cumsum(ordered_labels)
    precision = true_positive / np.arange(1, labels.size + 1)
    average_precision = float(precision[ordered_labels == 1].sum() / positives)
    return float(auc), average_precision


def _risk_curve(confidence: np.ndarray, error: np.ndarray) -> dict:
    confidence = np.asarray(confidence, dtype=np.float32).reshape(-1)
    error = np.asarray(error, dtype=np.float32).reshape(-1)
    order = np.argsort(-confidence, kind="mergesort")
    sorted_error = error[order]
    cumulative_error = np.cumsum(sorted_error, dtype=np.float64)
    coverages = [float(value) for value in np.linspace(0.05, 1.0, 20)]
    points = []
    risks = []
    for coverage in coverages:
        count = max(1, min(len(error), int(math.ceil(coverage * len(error)))))
        risk = float(cumulative_error[count - 1] / count)
        risks.append(risk)
        points.append({"coverage": coverage, "selected_voxels": count, "error_rate": risk})
    return {"curve": points, "area_under_risk_coverage": float(np.trapezoid(risks, coverages))}


def _retention_summary(confidence: np.ndarray, error: np.ndarray) -> dict:
    confidence = np.asarray(confidence, dtype=np.float32).reshape(-1)
    error = np.asarray(error, dtype=bool).reshape(-1)
    result = {"voxel_count": int(confidence.size), "base_error_rate": float(error.mean()) if error.size else None}
    if confidence.size == 0:
        result["retain_top_confidence"] = {str(percent): None for percent in (25, 50, 75)}
        result["risk_coverage"] = {"curve": [], "area_under_risk_coverage": None}
        return result
    selected = {}
    for percent in (25, 50, 75):
        count = max(1, int(math.ceil(confidence.size * percent / 100.0)))
        indices = np.argpartition(confidence, confidence.size - count)[-count:]
        selected[str(percent)] = {"selected_voxels": count,
                                  "error_rate": float(error[indices].mean())}
    result["retain_top_confidence"] = selected
    result["risk_coverage"] = _risk_curve(confidence, error)
    return result


def _rank(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(values.size, dtype=np.float64)
    start = 0
    while start < values.size:
        end = start + 1
        while end < values.size and values[order[end]] == values[order[start]]:
            end += 1
        ranks[order[start:end]] = 0.5 * (start + 1 + end)
        start = end
    return ranks


def _spearman(left: list[float], right: list[float]) -> float | None:
    x, y = np.asarray(left, dtype=np.float64), np.asarray(right, dtype=np.float64)
    keep = np.isfinite(x) & np.isfinite(y)
    if int(keep.sum()) < 3:
        return None
    a, b = _rank(x[keep]), _rank(y[keep])
    if np.std(a) == 0 or np.std(b) == 0:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def _view_confidence(views: np.ndarray, method: str) -> tuple[float | None, bool]:
    candidate_union = np.any(views >= 0.5, axis=0)
    if not candidate_union.any():
        return None, True
    confidence = _entropy_confidence(views) if method == "H" else _bim_confidence(views)
    return float(confidence[:, candidate_union].mean()), False


def run_confidence_diagnostics(config: dict, out: Path) -> dict:
    """Summarize Validation44 error detection using existing label-free W caches."""
    from nnunetv2.imageio.nibabel_reader_writer import NibabelIOWithReorient
    from nnunetv2.preprocessing.cropping.cropping import crop_to_nonzero

    data = config["data"]
    supervision_root = Path(config["assets"]["w_supervision_dir"]).resolve()
    view_root = Path(config["assets"]["w_view_dir"]).resolve()
    supervision_dir = supervision_root / "supervision"
    view_dir = view_root / "probabilities"
    split_path = Path(data["split_json"]).resolve()
    split = json.loads(split_path.read_text(encoding="utf-8"))
    entries = split.get("validation_cases", split.get("validation", split.get("test_cases", split.get("test"))))
    if not isinstance(entries, list) or len(entries) != 44:
        raise ValueError("confidence diagnostics require the fixed Validation44 split")
    image_root = Path(data["image_dir"]).resolve()
    label_root = Path(config["evaluation"]["gt_path"]).resolve()
    label_value = int(config["evaluation"]["label_value"])
    reader = NibabelIOWithReorient()
    all_confidence = {name: [] for name in MAP_NAMES}
    all_error = []
    all_pseudo_foreground = []
    all_valid = []
    cases = []
    q_rows = []
    missed_candidate_total = 0
    missed_candidate_covered = 0
    ambiguous_total = 0
    ambiguous_counts = {name: 0 for name in MAP_NAMES}
    otsu_counts = {name: 0 for name in MAP_NAMES}
    otsu_class_counts = {name: {"foreground": 0, "background": 0} for name in MAP_NAMES}
    pseudo_class_counts = {"foreground": 0, "background": 0}
    otsu_thresholds = {name: [] for name in MAP_NAMES}
    class_error = {name: {"foreground": [], "background": []} for name in MAP_NAMES}

    for raw_name in entries:
        case_name = Path(raw_name).name
        stem = case_name.removesuffix(".nii.gz")
        supervision_path = supervision_dir / f"{stem}.npz"
        view_path = view_dir / f"{stem}.npz"
        for path in (supervision_path, view_path):
            if path.is_symlink() or not path.is_file():
                raise FileNotFoundError(f"frozen diagnostic cache is missing or unsafe: {path}")
        with np.load(supervision_path, allow_pickle=False) as archive:
            valid_full = archive["valid"].astype(bool, copy=True)
            uncertainty_full = archive["uncertainty"].astype(np.float32, copy=True)
            supervision_meta = json.loads(str(archive["metadata"].item()))
        with np.load(view_path, allow_pickle=False) as archive:
            prompt_views = archive["prompt_views"].astype(np.float32, copy=True)
            image_views = archive["image_views"].astype(np.float32, copy=True)
            original = archive["original"][0].astype(np.float32, copy=True)
            view_meta = json.loads(str(archive["metadata"].item()))
        if (supervision_meta.get("gt_used") is not False or view_meta.get("label_free") is not True or
                supervision_meta.get("case_id") != case_name or
                view_meta.get("case_id") not in {case_name, stem} or
                supervision_meta.get("checkpoint_sha256") != view_meta.get("model_identity") or
                prompt_views.shape[0] != 4 or image_views.shape[0] != 10 or
                tuple(prompt_views.shape[-3:]) != tuple(original.shape) or
                tuple(image_views.shape[-3:]) != tuple(original.shape)):
            raise ValueError(f"frozen W diagnostic binding or prompt/view geometry mismatch: {case_name}")
        roi = tuple(slice(int(start), int(stop)) for start, stop in supervision_meta["roi_slicer"])
        if tuple(int(axis.stop - axis.start) for axis in roi) != tuple(original.shape):
            raise ValueError(f"frozen W uncertainty ROI differs from probability geometry: {case_name}")

        image, _ = reader.read_images([str(image_root / case_name)])
        label, _ = reader.read_seg(str(label_root / case_name))
        if image.shape[-3:] != label.shape[-3:]:
            raise ValueError(f"image/label geometry mismatch for confidence diagnostics: {case_name}")
        _, _, crop_bbox = crop_to_nonzero(image.astype(np.float32, copy=False), None)
        crop_slicer = tuple(slice(int(axis[0]), int(axis[1])) for axis in crop_bbox)
        cropped_label = (np.squeeze(label)[crop_slicer] == label_value)
        if cropped_label.shape != tuple(original.shape):
            raise ValueError(f"W ROI/validation label geometry mismatch: {case_name}")

        valid = valid_full[roi]
        target = prompt_views.mean(axis=0).clip(0.0, 1.0)
        uncertainty = uncertainty_full[roi]
        if target.shape != valid.shape or target.shape != cropped_label.shape:
            raise ValueError(f"diagnostic arrays do not share a common geometry: {case_name}")
        s = np.clip(1.0 - uncertainty, 0.0, 1.0)
        h = _entropy_confidence(target)
        bim = _bim_confidence(target)
        confidence_maps = {"S": s, "H": h, "BIM": bim,
                           "S_times_H": s * h, "S_times_BIM": s * bim}
        pseudo_foreground = target >= 0.5
        error = pseudo_foreground != cropped_label
        valid_values = valid.reshape(-1)
        target_values = target.reshape(-1)
        error_values = error.reshape(-1)
        fg_values = pseudo_foreground.reshape(-1)
        all_error.append(error_values[valid_values])
        all_pseudo_foreground.append(fg_values[valid_values])
        all_valid.append(valid_values[valid_values])
        pseudo_class_counts["foreground"] += int(pseudo_foreground[valid].sum())
        pseudo_class_counts["background"] += int((~pseudo_foreground[valid]).sum())
        ambiguous = valid & (target >= 0.45) & (target <= 0.55)
        ambiguous_total += int(ambiguous.sum())
        candidate_union = np.any(image_views >= 0.5, axis=0) | np.any(prompt_views >= 0.5, axis=0)
        missed = cropped_label & ~pseudo_foreground & valid
        missed_candidate_total += int(missed.sum())
        missed_candidate_covered += int((missed & candidate_union).sum())

        w_prediction = original >= 0.5
        tp = int((w_prediction & cropped_label).sum())
        fp = int((w_prediction & ~cropped_label).sum())
        fn = int((~w_prediction & cropped_label).sum())
        w_dice = 1.0 if tp + fp + fn == 0 else (2.0 * tp / (2 * tp + fp + fn))
        q = float(supervision_meta.get("quality_q", 0.0))
        cases.append({"w_dice": w_dice, "q": q, "gt_volume": int(cropped_label.sum()),
                      "w_volume": int(w_prediction.sum()), "w_fp": fp, "w_fn": fn,
                      "h_image": _view_confidence(image_views, "H")[0],
                      "h_prompt": _view_confidence(prompt_views, "H")[0],
                      "bim_image": _view_confidence(image_views, "BIM")[0],
                      "bim_prompt": _view_confidence(prompt_views, "BIM")[0],
                      "image_empty": _view_confidence(image_views, "H")[1],
                      "prompt_empty": _view_confidence(prompt_views, "H")[1]})
        q_rows.append(q)

        for name, confidence in confidence_maps.items():
            values = confidence[valid].astype(np.float32, copy=False)
            errors = error[valid]
            foreground = pseudo_foreground[valid]
            all_confidence[name].append(values)
            class_error[name]["foreground"].append((values[foreground], errors[foreground]))
            class_error[name]["background"].append((values[~foreground], errors[~foreground]))
            otsu = _otsu_threshold(values)
            otsu_thresholds[name].append(otsu)
            otsu_counts[name] += int((values >= otsu).sum())
            otsu_class_counts[name]["foreground"] += int(((values >= otsu) & foreground).sum())
            otsu_class_counts[name]["background"] += int(((values >= otsu) & ~foreground).sum())
            if int(ambiguous.sum()):
                ambiguous_counts[name] += int((confidence[ambiguous] >= otsu).sum())

    combined_error = np.concatenate(all_error)
    combined_foreground = np.concatenate(all_pseudo_foreground)
    summary = {}
    for name in MAP_NAMES:
        confidence = np.concatenate(all_confidence[name])
        auc, average_precision = _binary_auc(1.0 - confidence, combined_error)
        foreground_confidence = np.concatenate([row[0] for row in class_error[name]["foreground"]])
        foreground_error = np.concatenate([row[1] for row in class_error[name]["foreground"]])
        background_confidence = np.concatenate([row[0] for row in class_error[name]["background"]])
        background_error = np.concatenate([row[1] for row in class_error[name]["background"]])
        foreground_auc, foreground_ap = _binary_auc(1.0 - foreground_confidence, foreground_error)
        background_auc, background_ap = _binary_auc(1.0 - background_confidence, background_error)
        summary[name] = {
            "pseudo_foreground": _retention_summary(foreground_confidence, foreground_error),
            "pseudo_background": _retention_summary(background_confidence, background_error),
            "error_detection": {"AUROC": auc, "AUPRC": average_precision,
                                "error_prevalence": float(combined_error.mean()),
                                "pseudo_foreground_AUROC": foreground_auc,
                                "pseudo_foreground_AUPRC": foreground_ap,
                                "pseudo_background_AUROC": background_auc,
                                "pseudo_background_AUPRC": background_ap},
            "otsu": {"threshold_mean": float(np.mean(otsu_thresholds[name])),
                     "coverage": float(otsu_counts[name] / max(len(confidence), 1)),
                     "pseudo_foreground_coverage": float(
                         otsu_class_counts[name]["foreground"] / max(pseudo_class_counts["foreground"], 1)),
                     "pseudo_background_coverage": float(
                         otsu_class_counts[name]["background"] / max(pseudo_class_counts["background"], 1)),
                     "near_0_45_0_55_voxels_retained": int(ambiguous_counts[name]),
                     "near_0_45_0_55_retained_fraction": (
                         float(ambiguous_counts[name] / ambiguous_total) if ambiguous_total else None)},
        }

    case_scores = {}
    w_dice_values = [row["w_dice"] for row in cases]
    w_volumes = [row["w_volume"] for row in cases]
    volume_ratios = [row["w_volume"] / max(row["gt_volume"], 1) for row in cases]
    for name in ("H", "BIM"):
        image_key, prompt_key = ("h_image", "h_prompt") if name == "H" else ("bim_image", "bim_prompt")
        view_scores, q_weighted = [], []
        for row in cases:
            image_conf, prompt_conf = row[image_key], row[prompt_key]
            if image_conf is None or prompt_conf is None:
                continue
            view_conf = 0.8 * image_conf + 0.2 * prompt_conf
            view_scores.append(view_conf)
            q_weighted.append(row["q"] * view_conf)
        case_scores[name] = {
            "scored_cases": len(q_weighted),
            "empty_image_foreground_union_cases": int(sum(row["image_empty"] for row in cases)),
            "empty_prompt_foreground_union_cases": int(sum(row["prompt_empty"] for row in cases)),
            "view_confidence_mean_0_8_image_0_2_prompt": (
                float(np.mean(view_scores)) if view_scores else None),
            "q_times_view_confidence_mean": float(np.mean(q_weighted)) if q_weighted else None,
            "spearman_q_times_view_confidence_vs_w_dice": _spearman(
                q_weighted, [cases[index]["w_dice"] for index, row in enumerate(cases)
                             if row[image_key] is not None and row[prompt_key] is not None]),
            "spearman_q_times_view_confidence_vs_w_volume": _spearman(
                q_weighted, [cases[index]["w_volume"] for index, row in enumerate(cases)
                             if row[image_key] is not None and row[prompt_key] is not None]),
            "spearman_q_times_view_confidence_vs_w_to_gt_volume_ratio": _spearman(
                q_weighted, [volume_ratios[index] for index, row in enumerate(cases)
                             if row[image_key] is not None and row[prompt_key] is not None]),
        }

    result = {
        "schema": "confidence-softlabel-validation-diagnostics-v1",
        "split": "Validation44",
        "case_count": len(cases),
        "source": "frozen W step-210 label-free prompt/image-view and uncertainty caches",
        "maps": summary,
        "pseudo_foreground_voxels": int(combined_foreground.sum()),
        "pseudo_background_voxels": int((~combined_foreground).sum()),
        "ambiguous_target_interval": {"range": [0.45, 0.55], "inclusive": True,
                                       "voxel_count": int(ambiguous_total),
                                       "by_map_retained_count": ambiguous_counts},
        "missed_detection_candidate_coverage": {
            "missed_foreground_voxels": int(missed_candidate_total),
            "candidate_covered_voxels": int(missed_candidate_covered),
            "coverage": (float(missed_candidate_covered / missed_candidate_total)
                         if missed_candidate_total else None),
        },
        "case_level": {
            "w_dice_mean": float(np.mean(w_dice_values)),
            "w_volume_mean_voxels": float(np.mean(w_volumes)),
            "w_to_gt_volume_ratio_mean": float(np.mean(volume_ratios)),
            "spearman_q_vs_w_dice": _spearman(q_rows, w_dice_values),
            "spearman_q_vs_w_volume": _spearman(q_rows, w_volumes),
            "spearman_q_vs_w_to_gt_volume_ratio": _spearman(q_rows, volume_ratios),
            "confidence_scores": case_scores,
        },
        "label_use": "Validation44 labels used only for offline diagnostics; no test split accessed",
    }
    _json_write(out / "diagnostics.json", result)
    return result
