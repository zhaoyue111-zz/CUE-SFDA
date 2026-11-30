#!/usr/bin/env python3
"""Update paired, case-level comparisons for C20/C21 against matched C18 nodes."""
import csv
import json
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "outputs/hierarchical_stability"
RUNS = {
    "C20_B3_pe_sqrt_roi_lr_anneal_after500_anchorw0p3_seed44": {
        "label": "C2 source-anchor weight 0.3",
        "control": "C18_B3_pe_sqrt_roi_lr_anneal_after500_seed44",
    },
    "C21_B3_pe_sqrt_roi_lr_anneal_after500_snapshot_refresh_once_seed44": {
        "label": "one Student-snapshot refresh",
        "control": "C18_B3_pe_sqrt_roi_lr_anneal_after500_seed44",
    },
    "C22_B4_pe_sqrt_roi_lr_anneal_after500_snapshot_refresh_once_seed44": {
        "label": "snapshot refresh + dynamic pixel PE",
        "control": "C21_B3_pe_sqrt_roi_lr_anneal_after500_snapshot_refresh_once_seed44",
    },
}
OUT = ROOT / "analysis/hierarchical_stability/C20_C21_paired_nodes.csv"
REPORT = ROOT / "analysis/hierarchical_stability/REPORT.md"
START = "<!-- AUTO_C20_C21_START -->"
END = "<!-- AUTO_C20_C21_END -->"
METRICS = ["dice", "iou", "precision", "recall", "predicted_voxels"]


def read_case(path):
    with path.open(newline="", encoding="utf-8") as handle:
        rows = {row["case"]: row for row in csv.DictReader(handle)}
    return rows


def metric(rows, name):
    return np.asarray([float(rows[k][name]) for k in sorted(rows)], dtype=np.float64)


def summarize(run, iteration):
    folder = f"iteration_{iteration:06d}"
    control_run = RUNS[run]["control"]
    cp = BASE / control_run / "validation" / folder / "metrics_per_case.csv"
    rp = BASE / run / "validation" / folder / "metrics_per_case.csv"
    if not cp.is_file() or not rp.is_file():
        return None
    control, candidate = read_case(cp), read_case(rp)
    if control.keys() != candidate.keys() or len(control) != 44:
        raise RuntimeError(f"case mismatch for {run} @ {iteration}")
    values = {f"control_mean_{m}": float(metric(control, m).mean()) for m in METRICS}
    values.update({f"candidate_mean_{m}": float(metric(candidate, m).mean()) for m in METRICS})
    deltas = {m: metric(candidate, m) - metric(control, m) for m in METRICS}
    delta = deltas["dice"]
    rng = np.random.default_rng(856000 + iteration + (1 if run.startswith("C21") else 0))
    indices = rng.integers(0, len(delta), size=(100_000, len(delta)))
    boot = delta[indices].mean(axis=1)
    ci = np.quantile(boot, [0.025, 0.975])
    values.update({f"delta_{m}": float(v.mean()) for m, v in deltas.items()})
    values.update(control=control_run, delta_dice_ci_low=float(ci[0]), delta_dice_ci_high=float(ci[1]),
                  dice_higher=int((delta > 0).sum()),
                  dice_ties=int((delta == 0).sum()),
                  dice_lower=int((delta < 0).sum()), n_cases=len(delta),
                  bootstrap_resamples=100_000,
                  bootstrap_seed=856000 + iteration + (1 if run.startswith("C21") else 2 if run.startswith("C22") else 0))
    return {"experiment": run, "iteration": iteration, **values}


def refresh_outputs():
    rows = []
    for run in RUNS:
        dirs = BASE / run / "validation"
        if dirs.exists():
            for path in sorted(dirs.glob("iteration_*")):
                try:
                    iteration = int(path.name.split("_")[-1])
                except ValueError:
                    continue
                row = summarize(run, iteration)
                if row is not None:
                    rows.append(row)
    rows.sort(key=lambda r: (r["experiment"], r["iteration"]))
    if rows:
        with OUT.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        table = [START, "## Automated matched-node analysis: matched controls", "",
                 "Paired bootstrap resamples 44 validation cases with replacement (100,000 draws, deterministic node-specific seeds). Each candidate is compared with the matched control named in the table. These repeated-cohort intervals are exploratory.", "",
                 "| Run vs control | Visit | Mean Dice | Δ Dice (95% CI) | Δ Precision | Δ Recall | Δ predicted voxels/case | Higher/tied/lower |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
        for r in rows:
            table.append(
                f"| {RUNS[r['experiment']]['label']} vs {r['control'].split('_')[0]} | {r['iteration']} | {r['candidate_mean_dice']:.6f} | "
                f"{r['delta_dice']:+.6f} [{r['delta_dice_ci_low']:+.6f}, {r['delta_dice_ci_high']:+.6f}] | "
                f"{r['delta_precision']:+.6f} | {r['delta_recall']:+.6f} | "
                f"{r['delta_predicted_voxels']:+.1f} | {r['dice_higher']}/{r['dice_ties']}/{r['dice_lower']} |"
            )
        table += ["", f"Updated {time.strftime('%Y-%m-%d %H:%M %Z')} from saved per-case validation CSVs; no inference was rerun.", END]
        text = REPORT.read_text(encoding="utf-8")
        if START in text and END in text:
            before = text.split(START, 1)[0]
            after = text.split(END, 1)[1]
            text = before + "\n".join(table) + after
        else:
            text += "\n\n" + "\n".join(table) + "\n"
        REPORT.write_text(text, encoding="utf-8")

def main():
    refresh_outputs()
    queue_path = ROOT / "analysis/hierarchical_stability/experiment_queue.json"
    while True:
        try:
            queue = json.loads(queue_path.read_text(encoding="utf-8"))
            ids = {e["id"] for e in queue.get("experiments", [])}
            terminal = {"completed", "stopped_collapse_gate", "stopped_ineffective_gate"}
            if all(i in ids and next(e for e in queue["experiments"] if e["id"] == i)["status"] in terminal for i in RUNS):
                return
        except (OSError, json.JSONDecodeError, StopIteration):
            pass
        refresh_outputs()
        time.sleep(15)


if __name__ == "__main__":
    main()
