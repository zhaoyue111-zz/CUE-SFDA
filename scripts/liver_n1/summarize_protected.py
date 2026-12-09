#!/usr/bin/env python3
"""Summarize protected P3a experiments by Train101 internal validation."""
from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def rows(path):
    with Path(path).open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write(path, data):
    if not data:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(data[0]), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(data)


def finite(value):
    try:
        number = float(value)
        return number if math.isfinite(number) else float("nan")
    except (TypeError, ValueError):
        return float("nan")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT / "outputs/liver_n1_protected")
    parser.add_argument("--baseline-root", type=Path, default=ROOT / "outputs/liver_n1")
    parser.add_argument("--select-phase", choices=("foreground", "volume", "background", "spatial", "stage2"))
    args = parser.parse_args()
    root, baseline = args.root.resolve(), args.baseline_root.resolve()
    curves, rankings = [], []
    exp_dirs = sorted({p.parent for p in root.rglob("training_summary.json")})
    for exp in exp_dirs:
        metrics_path = exp / "metrics_summary.csv"
        summary_path = exp / "training_summary.json"
        if not metrics_path.is_file():
            continue
        summary = json.loads(summary_path.read_text())
        exp_rows = rows(metrics_path)
        for row in exp_rows:
            curves.append({"experiment": exp.name, "experiment_dir": str(exp),
                           "phase": exp.parent.name, **row})
        candidates = [r for r in exp_rows if r.get("model") == "student" and r.get("group") == "validation"]
        if not candidates:
            continue
        best = max(candidates, key=lambda r: finite(r.get("mean_dice")))
        iteration = int(best["iteration"])
        node = next((r for r in exp_rows if r.get("model") == "student" and r.get("group") == "test" and int(r["iteration"]) == iteration), {})
        train = next((r for r in exp_rows if r.get("model") == "student" and r.get("group") == "train" and int(r["iteration"]) == iteration), {})
        all_row = next((r for r in exp_rows if r.get("model") == "student" and r.get("group") == "all" and int(r["iteration"]) == iteration), {})
        rankings.append({
            "phase": exp.parent.name, "experiment": exp.name, "experiment_dir": str(exp),
            "best_iteration_by_validation": iteration,
            "validation_dice": finite(best.get("mean_dice")),
            "validation_precision": finite(best.get("mean_precision")),
            "validation_recall": finite(best.get("mean_recall")),
            "validation_hd95": finite(best.get("mean_hd95")), "validation_asd": finite(best.get("mean_asd")),
            "train_dice": finite(train.get("mean_dice")), "test_dice_at_validation_iteration": finite(node.get("mean_dice")),
            "all_dice": finite(all_row.get("mean_dice")),
            "predicted_volume_mm3": finite(node.get("mean_predicted_volume_mm3")),
            "final_iteration": summary.get("final_iteration"),
            "successful_optimizer_steps": summary.get("successful_optimizer_steps"),
            "early_stop_reason": summary.get("early_stop_reason"),
            "selection_set": "Train101 internal validation",
        })
    historic_curve_path = baseline / "all_evaluation_curves.csv"
    if historic_curve_path.is_file():
        for row in rows(historic_curve_path):
            curves.append({"experiment": row.get("config_id", "historical"),
                           "experiment_dir": row.get("experiment_dir", ""),
                           "phase": f"historical_{row.get('method', 'run')}", **row})
    zero_summary = baseline / "zero_shot/metrics_summary.csv"
    if zero_summary.is_file():
        for row in rows(zero_summary):
            curves.append({"experiment": "zero_shot", "experiment_dir": str(baseline / "zero_shot"),
                           "phase": "historical_zero_shot", **row})
    rankings.sort(key=lambda r: (-r["validation_dice"], r["validation_hd95"] if math.isfinite(r["validation_hd95"]) else math.inf))
    write(root / "all_evaluation_curves.csv", curves)
    write(root / "stage1_ranking.csv", [r for r in rankings if r["phase"] != "stage2"])
    write(root / "stage2_ranking.csv", [r for r in rankings if r["phase"] == "stage2"])
    selected_protected = None
    select_from = [r for r in rankings if args.select_phase is None or r["phase"] == args.select_phase]
    if select_from:
        selected_protected = select_from[0]
        best_dir = root / "best"
        best_dir.mkdir(parents=True, exist_ok=True)
        source_exp = Path(selected_protected["experiment_dir"])
        config_path = source_exp / "resolved_config.json"
        artifact_prefix = "stage2" if selected_protected["phase"] == "stage2" else "stage1"
        if config_path.is_file():
            import yaml
            (best_dir / f"{artifact_prefix}_best_config.yaml").write_text(
                yaml.safe_dump(json.loads(config_path.read_text()), sort_keys=False), encoding="utf-8"
            )
        checkpoint = source_exp / "checkpoints/best.pt"
        if checkpoint.is_file():
            shutil.copy2(checkpoint, best_dir / f"{artifact_prefix}_best.pt")
        (best_dir / "selection.json").write_text(json.dumps(selected_protected, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    comparison = []
    for label, csv_path in (("Zero-shot", baseline / "zero_shot/metrics_summary.csv"),):
        if csv_path.is_file():
            for row in rows(csv_path):
                comparison.append({"method": label, **row})
    if selected_protected:
        top = selected_protected
        selected_rows = rows(Path(top["experiment_dir"]) / "metrics_summary.csv")
        for group in ("train", "validation", "test", "all", "high", "low"):
            row = next((r for r in selected_rows if r.get("model") == "student" and r.get("group") == group and int(r["iteration"]) == top["best_iteration_by_validation"]), None)
            if row:
                label = "Protected N1" if top["phase"] == "stage2" else "Protected P3a"
                comparison.append({"method": f"{label} ({top['phase']}/{top['experiment']})", **row})
    for label, ranking_file in (("P3a-best", baseline / "stage1_ranking.csv"), ("N1-best", baseline / "stage2_ranking.csv")):
        if not ranking_file.is_file():
            continue
        old_rank = rows(ranking_file)
        if not old_rank:
            continue
        old_exp = Path(old_rank[0].get("experiment_dir", ""))
        old_metrics = old_exp / "metrics_summary.csv"
        if old_metrics.is_file():
            old_data = rows(old_metrics)
            old_iteration = int(old_rank[0].get("best_iteration", 0))
            for row in old_data:
                if row.get("model") == "student" and int(row["iteration"]) == old_iteration:
                    comparison.append({"method": label, **row})
    write(root / "final_comparison.csv", comparison)

    regional = []
    candidate = []
    for exp in exp_dirs:
        for name, target in (("regional_gt_summary.csv", regional), ("regional_summary.csv", regional), ("candidate_offline_gt_audit.csv", candidate)):
            path = exp / name
            if path.is_file():
                target.extend({"experiment": exp.name, "experiment_dir": str(exp), **r} for r in rows(path))
        regional_path = exp / "regional_audit" / "regional_summary.csv"
        if regional_path.is_file():
            regional.extend({"experiment": exp.name, "experiment_dir": str(exp), **r} for r in rows(regional_path))
    for path in sorted((root / "stage2").glob("*candidate_offline_gt_audit.csv")):
        candidate.extend({"experiment": path.stem, "experiment_dir": str(path.parent), **r} for r in rows(path))
    write(root / "regional_comparison.csv", regional)
    candidate_summary = []
    buckets = {}
    for row in candidate:
        key = (row.get("experiment", ""), row.get("direction", ""))
        bucket = buckets.setdefault(key, {"candidate_voxels": 0, "candidate_correct": 0,
                                          "residual_errors": 0, "old_candidates": 0,
                                          "intersection": 0, "new_only": 0, "old_only": 0,
                                          "cases": set()})
        bucket["candidate_voxels"] += int(row.get("candidate_voxels", 0))
        bucket["candidate_correct"] += int(row.get("candidate_correct", 0))
        bucket["residual_errors"] += int(row.get("pbest_residual_error_voxels", 0))
        bucket["old_candidates"] += int(row.get("p0_s1_candidate_voxels", 0))
        bucket["intersection"] += int(row.get("candidate_intersection", 0))
        bucket["new_only"] += int(row.get("new_only", 0))
        bucket["old_only"] += int(row.get("p0_only", 0))
        if int(row.get("candidate_voxels", 0)) > 0:
            bucket["cases"].add(row.get("case_id", ""))
    for (name, direction), b in sorted(buckets.items()):
        candidate_summary.append({
            "experiment": name, "direction": direction, "candidate_cases": len(b["cases"]),
            "candidate_voxels": b["candidate_voxels"], "candidate_correct": b["candidate_correct"],
            "candidate_precision": b["candidate_correct"] / b["candidate_voxels"] if b["candidate_voxels"] else float("nan"),
            "pbest_residual_error_voxels": b["residual_errors"],
            "pbest_error_coverage": b["candidate_correct"] / b["residual_errors"] if b["residual_errors"] else float("nan"),
            "p0_s1_candidate_voxels": b["old_candidates"], "candidate_intersection": b["intersection"],
            "new_only": b["new_only"], "p0_only": b["old_only"],
            "gt_role": "offline audit only",
        })
    write(root / "candidate_quality_summary.csv", candidate_summary)

    plots_dir = root / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        for metric, filename in (("mean_dice", "dice.png"), ("mean_precision", "precision.png"),
                                 ("mean_recall", "recall.png"), ("mean_predicted_volume_mm3", "foreground_volume.png")):
            fig, ax = plt.subplots(figsize=(10, 5))
            displayed = []
            for phase in sorted({r["phase"] for r in rankings}):
                displayed.extend([r for r in rankings if r["phase"] == phase][:1])
            for label, ranking_file in (("P3a-best", baseline / "stage1_ranking.csv"), ("N1-best", baseline / "stage2_ranking.csv")):
                if ranking_file.is_file() and rows(ranking_file):
                    old = rows(ranking_file)[0]
                    displayed.append({"experiment_dir": old.get("experiment_dir"), "experiment": label, "phase": f"historical_{label}"})
            zero_summary = baseline / "zero_shot/metrics_summary.csv"
            if zero_summary.is_file():
                displayed.append({"experiment_dir": str(baseline / "zero_shot"), "experiment": "Zero-shot", "phase": "historical_zero_shot"})
            for rank in displayed:
                exp_rows = [r for r in curves if r["experiment_dir"] == rank["experiment_dir"] and r.get("model") == "student" and r.get("group") in {"train", "validation", "test"}]
                for group in ("train", "validation", "test"):
                    series = sorted((r for r in exp_rows if r.get("group") == group), key=lambda r: int(r["iteration"]))
                    if series:
                        ax.plot([int(r["iteration"]) for r in series], [finite(r.get(metric)) for r in series], alpha=0.65, label=f"{rank['experiment']} {group}")
            ax.set_xlabel("Global iteration")
            ax.set_ylabel(metric)
            ax.grid(True, alpha=0.25)
            if rankings:
                ax.legend(fontsize=6, ncol=2)
            fig.tight_layout()
            fig.savefig(plots_dir / filename, dpi=160)
            plt.close(fig)
    except ImportError:
        pass

    best_text = "No protected experiments have complete metrics yet."
    if selected_protected:
        best_text = json.dumps(selected_protected, ensure_ascii=False, indent=2)
    stage2_lines = [
        "| Variant | Best validation iter / Dice | Test Dice at best node* | Final iter | Final validation Dice | Final Test Dice* | Final All Dice | Successful steps |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for rank in [r for r in rankings if r["phase"] == "stage2"]:
        exp = Path(rank["experiment_dir"])
        metric_rows = rows(exp / "metrics_summary.csv")
        training = json.loads((exp / "training_summary.json").read_text())
        final_iteration = int(training.get("final_iteration", rank.get("final_iteration") or 0))

        def metric(group, iteration):
            match = next((r for r in metric_rows if r.get("model") == "student"
                          and r.get("group") == group and int(r.get("iteration", -1)) == int(iteration)), None)
            return finite(match.get("mean_dice")) if match else float("nan")

        stage2_lines.append(
            f"| {rank['experiment']} | {rank['best_iteration_by_validation']} / {rank['validation_dice']:.6f} "
            f"| {rank['test_dice_at_validation_iteration']:.6f} | {final_iteration} "
            f"| {metric('validation', final_iteration):.6f} | {metric('test', final_iteration):.6f} "
            f"| {metric('all', final_iteration):.6f} | {training.get('successful_optimizer_steps', 'NA')} |"
        )
    if len(stage2_lines) == 2:
        stage2_lines.append("No completed N1 runs.")
    report = [
        "# Liver foreground protection experiments", "",
        "Checkpoint selection uses the fixed Train101 internal High/Low-stratified validation split. Test44 is reported for diagnosis only and is not used for selection or early stopping.", "",
        "Patch-local volume regularization is an approximation: each overlapping training patch computes its own Student/P0 soft-volume ratio; no whole-ROI volume guarantee is claimed.", "",
        "## Protected P3a experiments", "", f"Completed metric runs: {len(rankings)}", f"Selection phase: {args.select_phase or 'all'}", "", "Best internal-validation result:", "", "```json", best_text, "```", "",
        "## N1 Stage2 runs", "", *stage2_lines, "",
        "* Test44 values are exploratory and were not used for checkpoint selection. All five variants retained the initial protected P3a checkpoint (iteration 120) as their best Train101 validation node; later nodes did not exceed its validation Dice.",
        "The first N1 launch inherited the historic tumor-label path (`/DWI/labels`) while protected Stage1 used the liver-organ target (`/DWI/liver`). Those interrupted artifacts are retained under `*_wrong_gt_labels` and excluded. The reported N1 runs use the matching `/DWI/liver` evaluation target and their iteration-120 metrics match the protected Stage1 initialization.", "",
        "## Outputs", "", "- `all_evaluation_curves.csv`: complete recorded curves by group.", "- `stage1_ranking.csv` and `stage2_ranking.csv`: separate rankings by internal validation Dice.", "- `final_comparison.csv`: protected results and historical baselines.", "- `regional_comparison.csv` and `candidate_quality_summary.csv`: offline audits when produced.", "- `plots/`: Dice, precision, recall and predicted volume curves.", "",
        "Test44 values are exploratory because this test set has already informed prior experiments. A higher Dice with worse precision/recall balance, HD95 or ASD should be interpreted as a tradeoff rather than an unqualified improvement.",
    ]
    (root / "REPORT.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print(f"Wrote protected report under {root}")


if __name__ == "__main__":
    main()
