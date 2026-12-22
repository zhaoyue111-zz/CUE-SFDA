#!/usr/bin/env python3
"""Offline, case-locked replay of historical C0/C1/C2 routing results.

This reads only archived per-case metrics and W label-free route assets. It does
not claim new inference and never reads validation labels to build a route.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd


GROUPS = {
    "C0": "C0_N1_PE_REPRO",
    "C1": "C1_NEW_PIXEL_N1",
    "C2": "C2_NEW_PIXEL_IMAGE_N1",
}
EXPECTED = {
    ("C0", "450/480"): 0.400857,
    ("C0", "420/480"): 0.405873,
    ("C0", "480/420"): 0.324555,
    ("C1", "450/480"): 0.394688,
    ("C1", "420/480"): 0.400172,
    ("C1", "480/420"): 0.305612,
    ("C2", "450/480"): 0.390286,
    ("C2", "420/480"): 0.391238,
    ("C2", "480/420"): 0.354417,
}


def read_csv(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(path)
    return pd.read_csv(path)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, default=Path("."))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--history", type=Path,
        default=Path("/home/ubuntu/zy/pythoncode/sfda/backup/CUE-SFDA-Stage1/outputs/101_44_fair_rerun"),
    )
    args = parser.parse_args()
    repo = args.repo.resolve()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    route_path = repo / "outputs/voxtell_mlmp_20261221/assets/hcc/W/case_route.csv"
    wview_dir = repo / "outputs/voxtell_mlmp_20261221/assets/hcc/W_views/probabilities"
    route = read_csv(route_path)
    if route.case_id.duplicated().any():
        raise ValueError("W route has duplicate case IDs")
    train_route = route[route.split == "train"].copy()
    val_route = route[route.split == "validation"].copy()
    if len(train_route) != 101 or len(val_route) != 44:
        raise ValueError(f"Unexpected route split sizes: train={len(train_route)} val={len(val_route)}")
    if set(train_route.case_id) & set(val_route.case_id):
        raise ValueError("Train101 and Validation44 overlap")
    if not val_route.assigned_branch.isin(["high", "low"]).all():
        raise ValueError("Unexpected validation route branch")
    quality_error = (0.8 * route.image_quality + 0.2 * route.prompt_quality - route.quality_score).abs()
    if float(quality_error.max()) > 1e-6:
        raise ValueError(f"W quality_score formula mismatch: max residual={quality_error.max()}")
    nonempty_train_quality = train_route.loc[train_route.empty_prediction == 0, "quality_score"].to_numpy(float)
    if nonempty_train_quality.size < 59:
        raise ValueError("W route threshold population has fewer than 59 nonempty Train101 cases")
    w_threshold = float(np.sort(nonempty_train_quality)[::-1][58])
    expected_w = {
        str(row.case_id): ("high" if not int(row.empty_prediction) and float(row.quality_score) >= w_threshold else "low")
        for row in val_route.itertuples(index=False)
    }
    observed_w = dict(zip(val_route.case_id.astype(str), val_route.assigned_branch, strict=True))
    if expected_w != observed_w:
        raise ValueError("W validation route does not follow Train101 nonempty rank-59 threshold and empty-to-Low rule")

    # Recreate image-only, text-only and volume-only thresholds from Train101.
    threshold_meta = {}
    val_branch: dict[str, dict[str, str]] = {
        name: dict(zip(val_route.case_id, val_route.assigned_branch, strict=True))
        for name in ("W",)
    }
    for route_name, column in (("image", "image_quality"), ("prompt", "prompt_quality")):
        population = train_route.loc[train_route.empty_prediction == 0, column].to_numpy(float)
        cutoff = float(np.sort(population)[::-1][58])
        threshold_meta[route_name] = {"column": column, "train_nonempty_n": int(population.size), "rank_59_cutoff": cutoff}
        val_branch[route_name] = {
            str(r.case_id): ("high" if float(getattr(r, column)) >= cutoff and not int(r.empty_prediction) else "low")
            for r in val_route.itertuples(index=False)
        }

    volumes: dict[str, int] = {}
    for row in route.itertuples(index=False):
        path = wview_dir / f"{str(row.case_id).removesuffix('.nii.gz')}.npz"
        if not path.is_file():
            raise FileNotFoundError(f"Missing W view needed for volume route: {path}")
        with np.load(path, allow_pickle=False) as archive:
            original = archive["original"]
            meta = json.loads(str(archive["metadata"].item()))
        if meta.get("case_id") not in (row.case_id, str(row.case_id).removesuffix(".nii.gz")):
            raise ValueError(f"W probability identity mismatch: {row.case_id} vs {meta.get('case_id')}")
        volumes[str(row.case_id)] = int((np.asarray(original).squeeze() >= 0.5).sum())
    nonempty_volumes = np.asarray([volumes[str(r.case_id)] for r in train_route.itertuples(index=False)
                                   if volumes[str(r.case_id)] > 0], dtype=np.int64)
    volume_cutoff = float(np.sort(nonempty_volumes)[::-1][58])
    threshold_meta["volume"] = {"source": "W_views/probabilities/original", "train_nonempty_n": int(nonempty_volumes.size), "rank_59_cutoff_voxels": volume_cutoff}
    val_branch["volume"] = {
        str(r.case_id): ("high" if volumes[str(r.case_id)] >= volume_cutoff and volumes[str(r.case_id)] > 0 else "low")
        for r in val_route.itertuples(index=False)
    }
    val_branch["W_nonempty"] = {
        str(r.case_id): ("high" if not int(r.empty_prediction) else "low")
        for r in val_route.itertuples(index=False)
    }
    val_branch["W_reverse"] = {k: ("low" if v == "high" else "high") for k, v in val_branch["W"].items()}

    summaries, per_case = [], []
    all_metric_rows: dict[str, pd.DataFrame] = {}
    for method, directory in GROUPS.items():
        path = args.history / directory / "metrics_per_case.csv"
        frame = read_csv(path)
        frame = frame[(frame.model == "student") & frame.group.astype(str).str.split(";").apply(lambda x: "test" in x)].copy()
        frame["case_id"] = frame.case_id.astype(str)
        frame["iteration"] = frame.iteration.astype(int)
        frame = frame[frame.iteration.between(300, 600) & (frame.iteration % 30 == 0)]
        expected_ids = set(val_route.case_id.astype(str))
        if set(frame.case_id) != expected_ids:
            raise ValueError(f"{method} test IDs differ from W Validation44 IDs: missing={expected_ids-set(frame.case_id)}, extra={set(frame.case_id)-expected_ids}")
        counts = frame.groupby("iteration").case_id.nunique().to_dict()
        if set(counts) != set(range(300, 601, 30)) or any(v != 44 for v in counts.values()):
            raise ValueError(f"{method} needs exactly 44 records at each 300..600/30 node; got {counts}")
        if frame.duplicated(["iteration", "case_id"]).any():
            raise ValueError(f"{method} duplicate iteration/case records")
        all_metric_rows[method] = frame
        indexed = frame.set_index(["iteration", "case_id"])

        def evaluate(branch: dict[str, str], high_step: int, low_step: int, name: str) -> float:
            selected = []
            for case_id in sorted(expected_ids):
                step = high_step if branch[case_id] == "high" else low_step
                value = indexed.loc[(step, case_id), "dice"]
                if isinstance(value, pd.Series):
                    raise ValueError(f"Ambiguous metric at {method} {step} {case_id}")
                selected.append((case_id, int(step), float(value)))
            mean = float(np.mean([x[2] for x in selected]))
            for case_id, step, dice in selected:
                per_case.append({"method": method, "route": name, "high_step": high_step, "low_step": low_step,
                                 "case_id": case_id, "selected_step": step, "dice": dice,
                                 "assigned_branch": branch[case_id]})
            summaries.append({"method": method, "route": name, "high_step": high_step, "low_step": low_step,
                              "mean_dice": mean, "n_cases": len(selected)})
            return mean

        for high_step, low_step, name in ((450, 480, "450/480"), (420, 480, "420/480"), (480, 420, "480/420")):
            evaluate(val_branch["W"], high_step, low_step, name)
        evaluate(val_branch["W"], 450, 450, "fixed_450")
        evaluate(val_branch["W"], 420, 420, "fixed_420")
        evaluate(val_branch["W"], 480, 480, "fixed_480")
        for route_name in ("W_reverse", "W_nonempty", "image", "prompt", "volume"):
            evaluate(val_branch[route_name], 420, 480, route_name)

        # Fixed-budget 20k size-matched random group control, seed locked.
        ids = np.asarray(sorted(expected_ids))
        dice_by_step = {step: indexed.loc[step].dice.to_dict() for step in range(300, 601, 30)}
        high_count = sum(val_branch["W"][case_id] == "high" for case_id in ids)
        rng = np.random.default_rng(1222)
        draws = np.empty(20_000, dtype=np.float64)
        for draw in range(draws.size):
            selected_high = set(rng.choice(ids, size=high_count, replace=False).tolist())
            values = [dice_by_step[420 if case_id in selected_high else 480][case_id] for case_id in ids]
            draws[draw] = np.mean(values)
        summaries.append({"method": method, "route": "random_size_matched_seed1222_20000", "high_step": 420,
                          "low_step": 480, "mean_dice": float(draws.mean()), "n_cases": 44,
                          "draw_p05": float(np.quantile(draws, .05)), "draw_p95": float(np.quantile(draws, .95)),
                          "high_count": int(high_count)})

        # Leave-one-case-out only for the group-step selection process.
        loo_values = []
        for held_out in sorted(expected_ids):
            held_group = val_branch["W"][held_out]
            choices = {}
            for group_name in ("high", "low"):
                peers = [case_id for case_id in sorted(expected_ids) if case_id != held_out and val_branch["W"][case_id] == group_name]
                if not peers:
                    raise ValueError(f"LOO has no peer cases for group {group_name}")
                # Earlier step wins a tie: argmax over ascending iterations.
                scores = [(float(np.mean([dice_by_step[step][cid] for cid in peers])), step)
                          for step in range(300, 601, 30)]
                choices[group_name] = max(scores, key=lambda item: (item[0], -item[1]))[1]
            chosen = choices[held_group]
            dice = float(dice_by_step[chosen][held_out])
            loo_values.append(dice)
            per_case.append({"method": method, "route": "loo_group_step_selection", "high_step": choices["high"],
                             "low_step": choices["low"], "case_id": held_out, "selected_step": chosen,
                             "dice": dice, "assigned_branch": held_group})
        summaries.append({"method": method, "route": "loo_group_step_selection", "high_step": None,
                          "low_step": None, "mean_dice": float(np.mean(loo_values)), "n_cases": 44})

    result = pd.DataFrame(summaries)
    per_case_frame = pd.DataFrame(per_case)
    result.to_csv(out / "offline_replay_summary.csv", index=False)
    per_case_frame.to_csv(out / "offline_replay_per_case.csv", index=False)
    (out / "offline_replay_manifest.json").write_text(json.dumps({
        "kind": "offline_historical_csv_replay",
        "status": "complete",
        "route_source": str(route_path),
        "history_source": str(args.history.resolve()),
        "validation_case_count": 44,
        "train_case_count": 101,
        "quality_thresholds": threshold_meta,
        "w_route_audit": {
            "formula": "0.8 * image_quality + 0.2 * prompt_quality",
            "formula_max_abs_residual": float(quality_error.max()),
            "global_pairwise_soft_dice_definition": "2 * sum(p_i * p_j) / (sum(p_i^2) + sum(p_j^2) + epsilon), across all aligned ROI voxels and view pairs",
            "threshold_population": "nonempty Train101 only, descending rank 59",
            "rank_59_threshold": w_threshold,
            "validation_high": int((val_route.assigned_branch == "high").sum()),
            "validation_low": int((val_route.assigned_branch == "low").sum()),
            "validation_empty_forced_low": int(val_route.empty_prediction.sum()),
            "all_empty_predictions_are_low": bool((val_route.loc[val_route.empty_prediction.astype(int) == 1, "assigned_branch"] == "low").all()),
        },
        "random_control": {"seed": 1222, "draws": 20000, "high_count_matches": int(sum(v == "high" for v in val_branch["W"].values()))},
        "expected_checkpoints": {f"{m}/{r}": x for (m, r), x in EXPECTED.items()},
        "warning": "Historical metrics replay only; not a new inference result. Validation44 has been repeatedly used for method selection.",
    }, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    checks = []
    for (method, route_name), expected in EXPECTED.items():
        observed = float(result.loc[(result.method == method) & (result.route == route_name), "mean_dice"].iloc[0])
        checks.append({"method": method, "route": route_name, "expected": expected, "observed": observed,
                       "absolute_error": abs(observed - expected), "pass": abs(observed - expected) <= 1e-6})
    pd.DataFrame(checks).to_csv(out / "offline_replay_checks.csv", index=False)
    if not all(x["pass"] for x in checks):
        raise RuntimeError(f"Historical replay checks failed: {checks}")
    print(result[result.route.isin(["450/480", "420/480", "480/420"])].to_string(index=False))
    print("All 9 historical validation checkpoints matched within 1e-6.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
