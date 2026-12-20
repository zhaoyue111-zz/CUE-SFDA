#!/usr/bin/env python3
"""Infer saved VoxTell checkpoints and build per-case comparison tables."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import math
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from cue_sfda.data import CaseRecord, load_split
from cue_sfda.evaluation import evaluate
from cue_sfda.modeling import build_runtime
from cue_sfda.modeling.lora import load_lora_state_dict


PROMPT = "liver cancer"
MODEL_CHECKPOINTS = {
    "zero_shot": ("outputs/ema_self_training/P3a/checkpoints/iteration_000300.pt", 300),
    "p3a": ("outputs/ema_self_training/P3a/checkpoints/iteration_000300.pt", 300),
    "s1": ("outputs/p3a_stage2_low_confidence/S1/checkpoints/iteration_000450.pt", 450),
    "n1": ("outputs/p3a_stage2_refreshed/N1/checkpoints/iteration_000450.pt", 450),
}
EXPECTED_TEST_DICE = {"zero_shot": 0.2834, "p3a": 0.3525, "s1": 0.3628, "n1": 0.3774}
METHODS = ("zero_shot", "p3a", "s1", "n1")
HISTORICAL_PROMPT_CACHE = ROOT / "analysis/p3a_single_augmentation_20261201/benchmark/prompt_cache_fp16"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_case_id(value: str) -> str:
    name = Path(value).name
    return name[:-7] if name.lower().endswith(".nii.gz") else Path(name).stem


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        fieldnames = list(rows[0]) if rows else []
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def configure_logger(path: Path) -> logging.Logger:
    path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("saved_checkpoint_inference")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    file_handler = logging.FileHandler(path, mode="a", encoding="utf-8")
    stream_handler = logging.StreamHandler()
    file_handler.setFormatter(formatter)
    stream_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    logger.addHandler(stream_handler)
    return logger


def load_model_payload(model_name: str) -> tuple[Path, dict[str, Any]]:
    relative_path, expected_iteration = MODEL_CHECKPOINTS[model_name]
    checkpoint_path = (ROOT / relative_path).resolve()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"{model_name} checkpoint not found: {checkpoint_path}")
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    actual_iteration = int(payload.get("iteration", -1))
    if actual_iteration != expected_iteration:
        raise ValueError(
            f"{model_name} checkpoint iteration mismatch: expected {expected_iteration}, "
            f"got {actual_iteration} at {checkpoint_path}"
        )
    config = payload.get("config")
    if not isinstance(config, dict):
        raise ValueError(f"Checkpoint has no embedded config: {checkpoint_path}")
    if str(config.get("model", {}).get("prompt", "")) != PROMPT:
        raise ValueError(f"Expected prompt {PROMPT!r} in {model_name} checkpoint config")
    patch = tuple(int(v) for v in config.get("data", {}).get("patch_size", ()))
    if patch != (192, 192, 192):
        raise ValueError(f"Unexpected patch size in {model_name} checkpoint: {patch}")
    evaluation = config.get("evaluation", {})
    if not math.isclose(float(evaluation.get("tile_step_size", -1)), 0.5):
        raise ValueError(f"Unexpected evaluation tile step for {model_name}")
    if not math.isclose(float(evaluation.get("threshold", -1)), 0.5):
        raise ValueError(f"Unexpected probability threshold for {model_name}")
    if int(evaluation.get("label_value", -1)) != 1:
        raise ValueError(f"Unexpected evaluation label value for {model_name}")
    if model_name != "zero_shot":
        state = payload.get("student_lora_state")
        if not isinstance(state, dict) or not state:
            raise ValueError(f"{model_name} checkpoint has no student_lora_state")
    return checkpoint_path, payload


def validate_geometry(case: CaseRecord, prediction_path: Path) -> None:
    source = nib.load(str(case.image_path))
    prediction = nib.load(str(prediction_path))
    if source.shape != prediction.shape:
        raise RuntimeError(
            f"Prediction shape mismatch for {case.name}: {prediction.shape} vs {source.shape}"
        )
    if not np.allclose(source.affine, prediction.affine, atol=1e-5):
        raise RuntimeError(f"Prediction affine mismatch for {case.name}")
    if not np.allclose(source.header.get_zooms()[:3], prediction.header.get_zooms()[:3], atol=1e-5):
        raise RuntimeError(f"Prediction spacing mismatch for {case.name}")


def summary_rows(rows: list[dict[str, str]], model_name: str) -> dict[str, Any]:
    def floats(key: str) -> list[float]:
        result = []
        for row in rows:
            try:
                value = float(row[key])
            except (KeyError, TypeError, ValueError):
                continue
            if math.isfinite(value):
                result.append(value)
        return result

    summary: dict[str, Any] = {"model": model_name, "num_cases": len(rows)}
    for source, target in (
        ("dice", "mean_dice"),
        ("iou", "mean_iou"),
        ("precision", "mean_precision"),
        ("recall", "mean_recall"),
        ("predicted_volume_mm3", "mean_predicted_volume_mm3"),
        ("ground_truth_volume_mm3", "mean_ground_truth_volume_mm3"),
    ):
        values = floats(source)
        summary[target] = float(np.mean(values)) if values else float("nan")
    for source, target in (("hd95", "hd95"), ("asd", "asd")):
        values = floats(source)
        summary[f"mean_{target}"] = float(np.mean(values)) if values else float("nan")
        summary[f"{target}_valid_cases"] = len(values)
    summary["empty_prediction_cases"] = sum(
        int(str(row.get("empty_prediction", "0")).lower() in {"1", "true"})
        for row in rows
    )
    return summary


def finite_float(value: str | float | int | None) -> float | None:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if math.isfinite(parsed) else None


def recommend_cases(case_rows: dict[str, dict[str, dict[str, str]]]) -> None:
    for methods in case_rows.values():
        methods["_recommendations"] = {}
        dice = {name: finite_float(methods.get(name, {}).get("dice")) for name in METHODS}
        predicted = {
            name: finite_float(methods.get(name, {}).get("predicted_volume_mm3"))
            for name in METHODS
        }
        gt_volume = finite_float(methods.get("n1", {}).get("ground_truth_volume_mm3"))
        tags = []
        if predicted["zero_shot"] == 0 and any(
            (dice[name] or 0) > 0 for name in ("p3a", "n1")
        ):
            tags.append("zero_shot_miss_recovered")
        if dice["p3a"] is not None and dice["s1"] is not None and dice["p3a"] <= 0.2 and dice["s1"] - dice["p3a"] >= 0.15:
            tags.append("p3a_miss_s1_improved")
        if (
            dice["s1"] is not None and dice["n1"] is not None and gt_volume and gt_volume > 0
            and predicted["s1"] is not None and predicted["s1"] > 1.5 * gt_volume
            and dice["n1"] - dice["s1"] >= 0.1
            and predicted["n1"] is not None
            and abs(predicted["n1"] - gt_volume) < abs(predicted["s1"] - gt_volume)
        ):
            tags.append("s1_oversegmentation_n1_improved")
        if dice["zero_shot"] is not None and dice["n1"] is not None and min(dice["zero_shot"], dice["n1"]) >= 0.7:
            tags.append("zero_shot_and_n1_good")
        if dice["n1"] is not None and (
            dice["n1"] < 0.2
            or (dice["s1"] is not None and dice["n1"] - dice["s1"] <= -0.1)
        ):
            tags.append("n1_failure_or_regression")
        methods["_recommendations"] = tags


def write_case_comparison(output_root: Path) -> None:
    merged: dict[str, dict[str, dict[str, str]]] = {}
    case_names: dict[str, str] = {}
    for model in METHODS:
        path = output_root / model / "metrics_per_case.csv"
        for row in read_csv(path):
            case_id = canonical_case_id(row.get("case", row.get("case_id", "")))
            merged.setdefault(case_id, {})[model] = row
            case_names[case_id] = row.get("case", case_id)
    recommend_cases(merged)
    fields = [
        "Case ID", "Zero-shot Dice", "P3a Dice", "S1 Dice", "N1 Dice",
        "P3a vs Zero-shot Dice gain", "S1 vs P3a Dice gain", "N1 vs S1 Dice gain",
        "N1 vs Zero-shot Dice gain", "Zero-shot predicted volume mm3", "P3a predicted volume mm3",
        "S1 predicted volume mm3", "N1 predicted volume mm3", "GT volume mm3",
        "Recommended categories",
    ]
    rows = []
    for case_id, methods in sorted(merged.items()):
        dice = {name: finite_float(methods.get(name, {}).get("dice")) for name in METHODS}
        volumes = {
            name: finite_float(methods.get(name, {}).get("predicted_volume_mm3"))
            for name in METHODS
        }
        gt = next(
            (finite_float(methods.get(name, {}).get("ground_truth_volume_mm3")) for name in METHODS
             if finite_float(methods.get(name, {}).get("ground_truth_volume_mm3")) is not None),
            None,
        )
        def delta(a: str, b: str) -> float | str:
            return dice[a] - dice[b] if dice[a] is not None and dice[b] is not None else ""
        rows.append({
            "Case ID": case_names[case_id],
            "Zero-shot Dice": dice["zero_shot"] if dice["zero_shot"] is not None else "",
            "P3a Dice": dice["p3a"] if dice["p3a"] is not None else "",
            "S1 Dice": dice["s1"] if dice["s1"] is not None else "",
            "N1 Dice": dice["n1"] if dice["n1"] is not None else "",
            "P3a vs Zero-shot Dice gain": delta("p3a", "zero_shot"),
            "S1 vs P3a Dice gain": delta("s1", "p3a"),
            "N1 vs S1 Dice gain": delta("n1", "s1"),
            "N1 vs Zero-shot Dice gain": delta("n1", "zero_shot"),
            "Zero-shot predicted volume mm3": volumes["zero_shot"] if volumes["zero_shot"] is not None else "",
            "P3a predicted volume mm3": volumes["p3a"] if volumes["p3a"] is not None else "",
            "S1 predicted volume mm3": volumes["s1"] if volumes["s1"] is not None else "",
            "N1 predicted volume mm3": volumes["n1"] if volumes["n1"] is not None else "",
            "GT volume mm3": gt if gt is not None else "",
            "Recommended categories": ";".join(methods["_recommendations"]),
        })
    write_csv(output_root / "case_comparison.csv", rows, fields)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", choices=METHODS, default=list(METHODS))
    parser.add_argument("--split", choices=("train", "test", "all"), default="test")
    parser.add_argument("--gpu-id", type=int, default=0)
    parser.add_argument("--case-ids", nargs="+", help="Case IDs or filenames from the selected split")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/checkpoint_inference")
    parser.add_argument("--save-probability", action="store_true")
    parser.add_argument("--skip-existing", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if len(set(args.models)) != len(args.models):
        raise ValueError("--models contains duplicate model names")
    if args.gpu_id < 0:
        raise ValueError("--gpu-id must be nonnegative")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for VoxTell checkpoint inference")
    if args.gpu_id >= torch.cuda.device_count():
        raise ValueError(f"GPU {args.gpu_id} is unavailable; visible count={torch.cuda.device_count()}")
    output_root = args.output_dir.expanduser()
    if not output_root.is_absolute():
        output_root = (ROOT / output_root).resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    logger = configure_logger(output_root / "inference.log")
    torch.cuda.set_device(args.gpu_id)
    loaded: dict[str, tuple[Path, dict[str, Any]]] = {}
    for model in args.models:
        loaded[model] = load_model_payload(model)
        logger.info("verified %s checkpoint=%s sha256=%s", model, loaded[model][0], sha256_file(loaded[model][0]))
    config_model = "p3a" if "p3a" in loaded else args.models[0]
    source_config = loaded[config_model][1]["config"]
    train_cases, test_cases = load_split(
        source_config["data"]["image_dir"], source_config["data"]["split_json"]
    )
    if len(train_cases) != 101 or len(test_cases) != 44:
        raise ValueError(f"Expected original Train101/Test44 split, got {len(train_cases)}/{len(test_cases)}")
    candidates = {"train": train_cases, "test": test_cases, "all": train_cases + test_cases}[args.split]
    if args.case_ids:
        wanted = {canonical_case_id(item) for item in args.case_ids}
        known = {canonical_case_id(case.name) for case in candidates}
        unknown = wanted - known
        if unknown:
            raise ValueError(f"Requested case IDs are not in split={args.split}: {sorted(unknown)}")
        candidates = [case for case in candidates if canonical_case_id(case.name) in wanted]
    if not candidates:
        raise ValueError("No cases selected")
    gt_path = Path("/data/hilab/datasets/WCH_MRI145/DWI/labels")
    for _, payload in loaded.values():
        configured_gt = payload.get("config", {}).get("p3a_stage2", {}).get("gt_path")
        if configured_gt:
            gt_path = Path(configured_gt)
            break
    if not gt_path.is_dir():
        raise FileNotFoundError(f"GT directory not found: {gt_path}")
    if not HISTORICAL_PROMPT_CACHE.is_dir():
        raise FileNotFoundError(f"Historical liver cancer prompt embedding cache not found: {HISTORICAL_PROMPT_CACHE}")
    logger.info("starting inference split=%s cases=%d gpu=%d", args.split, len(candidates), args.gpu_id)

    for model_name in args.models:
        checkpoint_path, payload = loaded[model_name]
        config = json.loads(json.dumps(payload["config"]))
        config["experiment"]["gpu_id"] = args.gpu_id
        config["model"]["prompt"] = PROMPT
        model_output = output_root / model_name
        prediction_dir = model_output / "predictions"
        probability_dir = model_output / "probabilities"
        prediction_dir.mkdir(parents=True, exist_ok=True)
        if args.save_probability:
            probability_dir.mkdir(parents=True, exist_ok=True)
        previous = read_csv(model_output / "metrics_per_case.csv")
        previous_by_id = {canonical_case_id(row.get("case", "")): row for row in previous}
        selected = []
        for case in candidates:
            prediction_exists = (prediction_dir / case.name).is_file()
            probability_exists = (probability_dir / case.name).is_file() if args.save_probability else True
            metrics_exist = canonical_case_id(case.name) in previous_by_id
            if args.skip_existing and prediction_exists and probability_exists and metrics_exist:
                validate_geometry(case, prediction_dir / case.name)
                if args.save_probability:
                    validate_geometry(case, probability_dir / case.name)
                logger.info("skip existing %s %s", model_name, case.name)
                continue
            selected.append(case)
        model_config = {
            "model": model_name,
            "checkpoint": str(checkpoint_path),
            "checkpoint_sha256": sha256_file(checkpoint_path),
            "iteration": int(payload["iteration"]),
            "loaded_weights": "none; source LoRA adapters disabled" if model_name == "zero_shot" else "student_lora_state",
            "split": args.split,
            "case_ids": [case.name for case in candidates],
            "gpu_id": args.gpu_id,
            "prompt": PROMPT,
            "amp": bool(config["model"].get("amp", True)),
            "patch_size": config["data"]["patch_size"],
            "tile_step_size": config["evaluation"]["tile_step_size"],
            "threshold": config["evaluation"]["threshold"],
            "save_probability": bool(args.save_probability),
            "config": config,
        }
        write_json(model_output / "resolved_config.json", model_config)
        if selected:
            runtime = build_runtime(config, HISTORICAL_PROMPT_CACHE)
            if model_name == "zero_shot":
                for module in runtime.model.modules():
                    if hasattr(module, "adapter_enabled"):
                        module.adapter_enabled = False
            else:
                load_lora_state_dict(runtime.model, payload["student_lora_state"])
                for module in runtime.model.modules():
                    if hasattr(module, "adapter_enabled"):
                        module.adapter_enabled = True
            runtime.model.eval()
            with tempfile.TemporaryDirectory(prefix=f"{model_name}_infer_", dir=output_root) as temporary:
                work = Path(temporary)
                evaluate(
                    config,
                    runtime,
                    selected,
                    gt_path,
                    work,
                    logger,
                    save_predictions=True,
                    save_probabilities=args.save_probability,
                )
                for case in selected:
                    source_prediction = work / "predictions" / case.name
                    target_prediction = prediction_dir / case.name
                    target_prediction.parent.mkdir(parents=True, exist_ok=True)
                    source_prediction.replace(target_prediction)
                    validate_geometry(case, target_prediction)
                    if args.save_probability:
                        source_probability = work / "probabilities" / case.name
                        target_probability = probability_dir / case.name
                        target_probability.parent.mkdir(parents=True, exist_ok=True)
                        source_probability.replace(target_probability)
                        validate_geometry(case, target_probability)
                new_rows = read_csv(work / "metrics_per_case.csv")
                for row in new_rows:
                    previous_by_id[canonical_case_id(row["case"])] = row
            del runtime
            torch.cuda.empty_cache()
        merged_rows = [previous_by_id[key] for key in sorted(previous_by_id)]
        write_csv(model_output / "metrics_per_case.csv", merged_rows)
        summary = summary_rows(merged_rows, model_name)
        write_csv(model_output / "metrics_summary.csv", [summary])
        expected = EXPECTED_TEST_DICE[model_name]
        actual = finite_float(summary.get("mean_dice"))
        if args.split == "test" and len(merged_rows) == 44 and actual is not None:
            summary["historical_test_dice_reference"] = expected
            summary["difference_from_historical_reference"] = actual - expected
            if abs(actual - expected) > 0.03:
                logger.warning(
                    "%s mean Dice %.4f differs from historical %.4f by >0.03; inspect checkpoint, Student LoRA, prompt embedding, AMP, sliding window, split and label.",
                    model_name, actual, expected,
                )
            else:
                logger.info("%s mean Dice %.4f is near historical %.4f", model_name, actual, expected)
            write_csv(model_output / "metrics_summary.csv", [summary])
        logger.info(
            "completed %s cases=%d Dice=%s HD95=%s (%d finite) ASD=%s (%d finite) empty=%d",
            model_name,
            len(merged_rows),
            summary["mean_dice"],
            summary["mean_hd95"],
            summary["hd95_valid_cases"],
            summary["mean_asd"],
            summary["asd_valid_cases"],
            summary["empty_prediction_cases"],
        )
        write_case_comparison(output_root)
    write_case_comparison(output_root)
    logger.info("all requested models complete; comparison=%s", output_root / "case_comparison.csv")


if __name__ == "__main__":
    main()
