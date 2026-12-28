from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from cue_sfda.data import CaseRecord
from cue_sfda.engine.trainer import CUETrainer
from cue_sfda.evaluation import evaluate
from cue_sfda.utils import save_json


METRICS = ("dice", "iou", "precision", "recall")


def _canonical_case_id(value: str) -> str:
    name = Path(str(value)).name
    if name.endswith(".nii.gz"):
        name = name[:-7]
    elif "." in name:
        name = name.split(".", 1)[0]
    try:
        return str(int(name))
    except ValueError as error:
        raise ValueError(f"Case ID is not numeric: {value}") from error


def load_pairwise_hard_partition(
    score_csv: str | Path,
    train_cases: list[CaseRecord],
    *,
    prompt_weight: float = 0.6,
) -> tuple[dict[str, str], list[dict[str, str]]]:
    """Load the frozen Top-59 route from the image uncertainty benchmark."""
    path = Path(score_csv).expanduser().resolve()
    with path.open("r", newline="", encoding="utf-8") as handle:
        candidates = [
            row
            for row in csv.DictReader(handle)
            if row.get("metric") == "I1_Pairwise_Hard"
            and row.get("gating") == "gated"
            and np.isclose(float(row.get("alpha", "nan")), prompt_weight)
        ]
    if len(candidates) != 101:
        raise ValueError(
            "Expected 101 Pairwise Hard gated rows at Prompt weight "
            f"{prompt_weight}, got {len(candidates)} from {path}"
        )
    canonical_to_case = {_canonical_case_id(case.name): case.name for case in train_cases}
    if len(canonical_to_case) != len(train_cases):
        raise ValueError("Training split has duplicate canonical case IDs")
    benchmark_ids = [_canonical_case_id(row["case_id"]) for row in candidates]
    duplicates = sorted(key for key, count in Counter(benchmark_ids).items() if count > 1)
    if duplicates:
        raise ValueError(f"Benchmark partition has duplicate case IDs: {duplicates[:5]}")
    expected = set(canonical_to_case)
    actual = set(benchmark_ids)
    if actual != expected:
        raise ValueError(
            "Pairwise Hard benchmark does not match the 101 training cases; "
            f"missing={sorted(expected - actual)[:5]} extra={sorted(actual - expected)[:5]}"
        )

    groups: dict[str, str] = {}
    route_rows: list[dict[str, str]] = []
    for row, canonical_id in zip(candidates, benchmark_ids, strict=True):
        case_name = canonical_to_case[canonical_id]
        is_high = str(row["top59_all101"]).strip().lower() == "true"
        group = "high" if is_high else "low"
        groups[case_name] = group
        route_rows.append(
            {
                "case_id": case_name,
                "assigned_branch": group,
                "metric": "I1_Pairwise_Hard",
                "image_weight": "0.4",
                "prompt_weight": "0.6",
                "gating": "gated",
                "confidence": row["confidence"],
                "rank_all101": row["rank_all101"],
                "empty_prediction": row["empty_prediction"],
            }
        )
    counts = Counter(groups.values())
    if counts != Counter({"high": 59, "low": 42}):
        raise ValueError(f"Expected fixed High=59/Low=42 route, got {dict(counts)}")
    if any(
        row["assigned_branch"] == "high"
        for row in route_rows
        if row["empty_prediction"].strip().lower() == "true"
    ):
        raise ValueError("Gated empty-prediction rule was violated by the benchmark route")
    return groups, route_rows


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"Refusing to write empty CSV: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _read_metrics(path: Path) -> dict[str, dict[str, float | int]]:
    with path.open("r", newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    result: dict[str, dict[str, float | int]] = {}
    for row in rows:
        result[str(row["case"])] = {
            **{metric: float(row[metric]) for metric in METRICS},
            "predicted_voxels": int(row["predicted_voxels"]),
            "predicted_volume_mm3": float(row["predicted_volume_mm3"]),
            "empty_prediction": int(row["empty_prediction"]),
        }
    return result


def _summarize(
    iteration: int,
    values: dict[str, dict[str, float | int]],
    cohort_by_case: dict[str, str],
    baseline: dict[str, dict[str, float | int]] | None,
) -> tuple[list[dict], list[dict]]:
    summary_rows: list[dict] = []
    per_case_rows: list[dict] = []
    group_order = ("high", "low", "all")
    for group in group_order:
        selected = sorted(
            case_id
            for case_id in values
            if group == "all" or cohort_by_case[case_id] == group
        )
        row: dict[str, float | int | str] = {
            "iteration": iteration,
            "group": group,
            "case_count": len(selected),
        }
        for metric in METRICS:
            row[f"mean_{metric}"] = float(
                np.mean([float(values[case_id][metric]) for case_id in selected])
            )
        row["mean_predicted_volume_mm3"] = float(
            np.mean([float(values[case_id]["predicted_volume_mm3"]) for case_id in selected])
        )
        row["mean_predicted_voxels"] = float(
            np.mean([int(values[case_id]["predicted_voxels"]) for case_id in selected])
        )
        row["empty_prediction_cases"] = int(
            sum(int(values[case_id]["empty_prediction"]) for case_id in selected)
        )
        deltas = (
            [0.0]
            if baseline is None
            else [
                float(values[case_id]["dice"]) - float(baseline[case_id]["dice"])
                for case_id in selected
            ]
        )
        row["dice_improved_cases"] = int(sum(delta > 0.0 for delta in deltas))
        row["dice_decreased_cases"] = int(sum(delta < 0.0 for delta in deltas))
        row["dice_unchanged_cases"] = int(len(selected) if baseline is None else sum(delta == 0.0 for delta in deltas))
        summary_rows.append(row)

    for case_id in sorted(values):
        row = {
            "iteration": iteration,
            "case_id": case_id,
            "group": cohort_by_case[case_id],
        }
        for metric in METRICS:
            current = float(values[case_id][metric])
            before = current if baseline is None else float(baseline[case_id][metric])
            row[metric] = current
            row[f"baseline_{metric}"] = before
            row[f"delta_{metric}"] = current - before
        current_volume = float(values[case_id]["predicted_volume_mm3"])
        before_volume = current_volume if baseline is None else float(
            baseline[case_id]["predicted_volume_mm3"]
        )
        current_voxels = int(values[case_id]["predicted_voxels"])
        before_voxels = current_voxels if baseline is None else int(
            baseline[case_id]["predicted_voxels"]
        )
        row.update(
            predicted_voxels=current_voxels,
            baseline_predicted_voxels=before_voxels,
            delta_predicted_voxels=current_voxels - before_voxels,
            predicted_volume_mm3=current_volume,
            baseline_predicted_volume_mm3=before_volume,
            delta_predicted_volume_mm3=current_volume - before_volume,
            empty_prediction=int(values[case_id]["empty_prediction"]),
            baseline_empty_prediction=(
                int(values[case_id]["empty_prediction"])
                if baseline is None
                else int(baseline[case_id]["empty_prediction"])
            ),
        )
        per_case_rows.append(row)
    return summary_rows, per_case_rows


def run_fixed_high_only(
    config: dict,
    runtime,
    train_cases: list[CaseRecord],
    gt_path: str | Path,
    output_dir: str | Path,
    logger,
) -> dict:
    output_root = Path(output_dir).expanduser().resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    schedule = config["fixed_high_only"]
    total_iterations = int(config["method"]["iterations"])
    evaluation_iterations = tuple(int(value) for value in schedule["evaluation_iterations"])
    expected_schedule = tuple(range(0, 961, 60)) + (1000,)
    if total_iterations != 1000 or evaluation_iterations != expected_schedule:
        raise ValueError(
            "Fixed High-only experiment requires 1000 iterations and evaluations at "
            "0,60,...,960,1000"
        )
    if str(config["method"].get("high_pseudo_target", "source")) != "source":
        raise ValueError("Fixed High-only experiment requires frozen source pseudo-labels")
    if str(config["method"].get("high_pseudo_refinement")) != "none":
        raise ValueError("Fixed High-only experiment forbids pseudo-label refinement")
    if str(config.get("dynamic_hard", {}).get("mode", "none")) != "none":
        raise ValueError("Dynamic-hard supervision/cache must be disabled")
    if int(config["train"].get("early_stopping_patience", 0)) != 0:
        raise ValueError("Early stopping must be disabled")
    if int(config.get("gradient_accumulation", {}).get("cases_per_optimizer_step", 1)) != 1:
        raise ValueError("Historical Dynamic-hard uses one case per optimizer step")

    groups, route_rows = load_pairwise_hard_partition(
        schedule["benchmark_scores_csv"], train_cases, prompt_weight=0.6
    )
    high_cases = [case for case in train_cases if groups[case.name] == "high"]
    low_cases = [case for case in train_cases if groups[case.name] == "low"]
    evaluation_cases = list(train_cases)
    if len(high_cases) != 59 or len(low_cases) != 42 or len(evaluation_cases) != 101:
        raise ValueError(
            "Expected High=59, Low=42, All=101; got "
            f"{len(high_cases)}, {len(low_cases)}, {len(evaluation_cases)}"
        )
    cohort_by_case = {case.name: groups[case.name] for case in train_cases}
    _write_csv(output_root / "fixed_partition.csv", route_rows)
    save_json(
        {
            "benchmark_scores_csv": str(Path(schedule["benchmark_scores_csv"]).resolve()),
            "metric": "I1_Pairwise_Hard",
            "image_weight": 0.4,
            "prompt_weight": 0.6,
            "empty_prediction_rule": "gated confidence=0; historical rank/top59 preserved",
            "partition_recomputed_during_training": False,
            "high_count": 59,
            "low_count": 42,
            "evaluation_count": 101,
            "all_count": 101,
            "training_cases": "High only",
            "evaluation_cases": "complete 101-case training split",
        },
        output_root / "split_summary.json",
    )
    with (output_root / "resolved_config.json").open("w", encoding="utf-8") as handle:
        json.dump(config, handle, ensure_ascii=False, indent=2, default=str)

    trainer = CUETrainer(config, runtime, high_cases, output_root, logger)
    trainer.partition.initialize({case.name: 1.0 for case in high_cases})
    trainer.model.train()
    checkpoint_dir = output_root / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    summary_rows: list[dict] = []
    per_case_rows: list[dict] = []
    training_rows: list[dict] = []
    baseline: dict[str, dict[str, float | int]] | None = None

    def evaluate_iteration(iteration: int) -> None:
        nonlocal baseline
        evaluation_dir = output_root / "evaluations" / f"iteration_{iteration:06d}"
        was_training = trainer.model.training
        try:
            evaluate(
                config,
                runtime,
                evaluation_cases,
                gt_path,
                evaluation_dir,
                logger,
                save_predictions=False,
            )
        finally:
            trainer.model.train(was_training)
        values = _read_metrics(evaluation_dir / "metrics_per_case.csv")
        if set(values) != set(cohort_by_case):
            raise ValueError("Evaluation case IDs do not match the fixed 101-case cohort")
        rows, cases = _summarize(iteration, values, cohort_by_case, baseline)
        summary_rows.extend(rows)
        per_case_rows.extend(cases)
        if baseline is None:
            baseline = values
        for row in rows:
            logger.info(
                "iteration=%d group=%s n=%d Dice=%.6f mIoU=%.6f "
                "Precision=%.6f Recall=%.6f volume_mm3=%.3f empty=%d",
                iteration,
                row["group"],
                row["case_count"],
                row["mean_dice"],
                row["mean_iou"],
                row["mean_precision"],
                row["mean_recall"],
                row["mean_predicted_volume_mm3"],
                row["empty_prediction_cases"],
            )
        _write_csv(output_root / "metrics_summary.csv", summary_rows)
        _write_csv(output_root / "metrics_per_case_with_deltas.csv", per_case_rows)

    trainer._save(checkpoint_dir / "iteration_000000.pt", 0)
    evaluate_iteration(0)
    for iteration in range(1, total_iterations + 1):
        trainer.model.train()
        case_index = int(
            torch.randint(len(high_cases), (1,), generator=trainer.generator).item()
        )
        case = high_cases[case_index]
        metrics = trainer._train_step(case, case)
        trainer.last_training_iteration = iteration
        training_rows.append(
            {
                "iteration": iteration,
                "case_id": case.name,
                "loss": float(metrics["loss"]),
                "patches": int(metrics["patches"]),
                "effective_patches": int(metrics["effective_patches"]),
                "skipped_patches": int(metrics["skipped_patches"]),
            }
        )
        if iteration == 1 or iteration % int(config["train"].get("log_every", 10)) == 0:
            logger.info(
                "iteration=%d/%d case=%s loss=%.6f effective_patches=%d/%d",
                iteration,
                total_iterations,
                case.name,
                metrics["loss"],
                metrics["effective_patches"],
                metrics["patches"],
            )
        if iteration in evaluation_iterations[1:]:
            trainer._save(checkpoint_dir / f"iteration_{iteration:06d}.pt", iteration)
            evaluate_iteration(iteration)

    _write_csv(output_root / "training_log.csv", training_rows)
    final_rows = [row for row in per_case_rows if int(row["iteration"]) == total_iterations]
    _write_csv(output_root / "before_after_per_case.csv", final_rows)
    final_summary = [
        row for row in summary_rows if int(row["iteration"]) == total_iterations
    ]
    report = {
        "final_iteration": total_iterations,
        "checkpoint": str(checkpoint_dir / f"iteration_{total_iterations:06d}.pt"),
        "evaluation_iterations": list(evaluation_iterations),
        "final_group_metrics": final_summary,
    }
    save_json(report, output_root / "final_summary.json")
    return report
