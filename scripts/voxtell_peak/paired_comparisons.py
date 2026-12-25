#!/usr/bin/env python3
"""Patient-paired 20,000-draw bootstrap summaries for locked comparisons."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd

from common import LAB, atomic_json

BOOTSTRAPS = 20_000


def bootstrap_ci(values: np.ndarray, seed: int) -> tuple[float | None, float | None]:
    if values.size == 0:
        return None, None
    rng = np.random.default_rng(seed)
    means = np.empty(BOOTSTRAPS, dtype=np.float64)
    for start in range(0, BOOTSTRAPS, 500):
        count = min(500, BOOTSTRAPS - start)
        indices = rng.integers(0, values.size, size=(count, values.size))
        means[start:start + count] = values[indices].mean(axis=1)
    return float(np.quantile(means, .025)), float(np.quantile(means, .975))


def comparison_rows(frame: pd.DataFrame, w_routes: dict[str, dict[str, str]]) -> list[dict]:
    rows = []
    keys = ["group", "seed", "step_E", "step_L"]
    groups = {key: sub for key, sub in frame.groupby(keys, dropna=False)}
    route_frame = pd.DataFrame([{"case_id": cid, "w_branch": row["assigned_branch"],
                                 "w_empty": int(row["empty_prediction"])}
                                for cid, row in w_routes["W"].items()])

    def emit(label: str, candidate: pd.DataFrame, baseline: pd.DataFrame,
             group: str, seed: int, early: int, late: int) -> None:
        pair = candidate[["case_id", "dice"]].merge(baseline[["case_id", "dice"]], on="case_id", suffixes=("_cand", "_base"), validate="one_to_one")
        # Subgroup E-self comparisons by the E route and its own empty mask.
        # W-routed comparisons continue to use the frozen W branch and W empties.
        if set(candidate["route_rule"].dropna().astype(str)) == {"E"}:
            candidate_routes = candidate[["case_id", "route", "w_empty"]].drop_duplicates("case_id")
            pair = pair.merge(candidate_routes.rename(columns={"route": "w_branch"}),
                              on="case_id", validate="one_to_one")
        else:
            pair = pair.merge(route_frame, on="case_id", validate="one_to_one")
        pair["delta"] = pair.dice_cand - pair.dice_base
        subsets = {"all": np.ones(len(pair), dtype=bool),
                   "High_W": pair.w_branch.eq("high").to_numpy(),
                   "Low_nonempty_W": (pair.w_branch.eq("low") & pair.w_empty.eq(0)).to_numpy(),
                   "Low_empty_W": (pair.w_branch.eq("low") & pair.w_empty.eq(1)).to_numpy()}
        for subset_name, mask in subsets.items():
            values = pair.loc[mask, "delta"].to_numpy(dtype=np.float64)
            if not values.size:
                continue
            up = int((values > 1e-6).sum()); down = int((values < -1e-6).sum())
            tie = int(values.size - up - down)
            after_drop = values.copy()
            if after_drop.size > 1:
                after_drop = np.delete(after_drop, int(np.argmax(after_drop)))
            low, high = bootstrap_ci(values, 20261222 + seed + early + late + len(label) + len(subset_name))
            rows.append({"comparison": label, "group": group, "seed": int(seed), "step_E": int(early),
                         "step_L": int(late), "subset": subset_name, "n_cases": int(values.size),
                         "mean_dice_delta": float(values.mean()), "median_dice_delta": float(np.median(values)),
                         "wins": up, "ties_at_1e-6": tie, "losses": down,
                         "mean_after_dropping_largest_gain": float(after_drop.mean()),
                         "bootstrap_draws": BOOTSTRAPS, "bootstrap_95_low": low, "bootstrap_95_high": high,
                         "bootstrap_scope": "paired resampling of these reused Validation44 cases"})

    for key, subset in groups.items():
        group, seed, early, late = key
        routed = subset[subset.prediction_kind == "routed"]
        paired = subset[subset.prediction_kind == "pair"]
        base_routed = routed[(routed.variant == "T2_W") & (routed.route_rule == "W")]
        base_pair = paired[(paired.variant == "T2_W") & (paired.route_rule == "W")]
        if base_routed.empty and base_pair.empty:
            continue
        for variant, route_rule, kind in subset[["variant", "route_rule", "prediction_kind"]].drop_duplicates().itertuples(index=False, name=None):
            # T2_W and T2_self are present in both the routed and pair cache.
            # Keep routed rows for end-to-end route comparisons and pair rows
            # as the matched control for decoder/vector ablations.
            if (variant == "T2_W" and route_rule == "W") or (variant == "T2_self" and kind == "pair"):
                continue
            candidate = subset[(subset.variant == variant) & (subset.route_rule == route_rule) &
                               (subset.prediction_kind == kind)]
            baseline = base_routed if kind == "routed" else base_pair
            if variant in {"D2_E", "D3_E", "D4_E", "D5P_E", "D6_E"}:
                alternate = paired[(paired.variant == "T2_self") & (paired.route_rule == "E")]
                if not alternate.empty:
                    baseline = alternate
            if candidate.empty or baseline.empty:
                continue
            emit(f"{variant} - {baseline.variant.iloc[0]}", candidate, baseline,
                 str(group), int(seed), int(early), int(late))

        for partition, d3_variant, route_rule in (("W", "D3", "W"), ("E", "D3_E", "E")):
            d5_variant, d6_variant = f"D5P_{partition}", f"D6_{partition}"
            d5 = paired[(paired.variant == d5_variant) & (paired.route_rule == route_rule)]
            d3 = paired[(paired.variant == d3_variant) & (paired.route_rule == route_rule)]
            d6 = paired[(paired.variant == d6_variant) & (paired.route_rule == route_rule)]
            if not d5.empty and not d3.empty:
                emit(f"{d5_variant} - {d3_variant}", d5, d3, str(group), int(seed), int(early), int(late))
            if not d5.empty and not d6.empty:
                emit(f"{d5_variant} - {d6_variant}", d5, d6, str(group), int(seed), int(early), int(late))

    route_keys = frame[["seed", "step_E", "step_L"]].drop_duplicates()
    for seed, early, late in route_keys.itertuples(index=False, name=None):
        c0 = frame[(frame.group == "C0") & (frame.seed == seed) & (frame.step_E == early) & (frame.step_L == late) &
                   (frame.variant == "T2_W") & (frame.route_rule == "W") & (frame.prediction_kind == "routed")]
        c1 = frame[(frame.group == "C1") & (frame.seed == seed) & (frame.step_E == early) & (frame.step_L == late) &
                   (frame.variant == "T2_W") & (frame.route_rule == "W") & (frame.prediction_kind == "routed")]
        if not c0.empty and not c1.empty:
            emit("C1_T2_W - C0_T2_W", c1, c0, "C1_vs_C0", int(seed), int(early), int(late))

    if {42, 43}.issubset(set(frame.seed.unique())):
        for variant in ("T2_W", "T2_self", "D1", "D3", "D5P_W", "D6_W"):
            kind = "routed" if variant in {"T2_W", "T2_self"} else "pair"
            s42 = frame[(frame.group == "C0") & (frame.seed == 42) & (frame.step_E.isin([420, 450])) &
                        (frame.step_L == 480) & (frame.variant == variant) & (frame.prediction_kind == kind)]
            for early, late in s42[["step_E", "step_L"]].drop_duplicates().itertuples(index=False, name=None):
                s43 = frame[(frame.group == "C0") & (frame.seed == 43) & (frame.step_E == early) &
                            (frame.step_L == late) & (frame.variant == variant) & (frame.prediction_kind == kind)]
                if not s43.empty:
                    emit(f"seed43_{variant} - seed42_{variant}", s43, s42[(s42.step_E == early) & (s42.step_L == late)],
                         "C0_seed43_vs_42", 43, int(early), int(late))

    # Compare each locked route with both (a) the better endpoint and (b) the
    # best node over the full predeclared 300..600/30 grid. In both cases one
    # whole node is selected once for the 44-case group.
    for group, seed in frame[["group", "seed"]].drop_duplicates().itertuples(index=False, name=None):
        native_path = LAB / str(group) / f"seed{int(seed):02d}/metrics/metrics_per_case.csv"
        if not native_path.is_file():
            continue
        native = pd.read_csv(native_path)
        if "model" not in native:
            continue
        native["step"] = native.model.str.extract(r"_i(\d+)$", expand=False).astype(float)
        all_means = native.groupby("step").dice.mean().sort_values(ascending=False, kind="stable")
        if all_means.empty:
            continue
        global_best_step = int(all_means.index[0])
        global_baseline = native[native.step == global_best_step].copy()
        combos = frame[(frame.group == group) & (frame.seed == seed)][["step_E", "step_L"]].drop_duplicates()
        for early, late in combos.itertuples(index=False, name=None):
            candidates = native[native.step.isin([int(early), int(late)])]
            endpoint_baseline = None
            if not candidates.empty:
                means = candidates.groupby("step").dice.mean().sort_values(ascending=False, kind="stable")
                endpoint_step = int(means.index[0])
                endpoint_baseline = candidates[candidates.step == endpoint_step].copy()
            routed = frame[(frame.group == group) & (frame.seed == seed) &
                           (frame.step_E == early) & (frame.step_L == late) &
                           frame.variant.isin(["T2_W", "T2_self"]) & (frame.prediction_kind == "routed")]
            for variant, route_rule in routed[["variant", "route_rule"]].drop_duplicates().itertuples(index=False, name=None):
                candidate = routed[(routed.variant == variant) & (routed.route_rule == route_rule)]
                if endpoint_baseline is not None:
                    emit(f"{variant} - best_fixed_endpoint_i{endpoint_step}", candidate, endpoint_baseline,
                         f"{group}_route_vs_endpoints", int(seed), int(early), int(late))
                emit(f"{variant} - global_best_single_i{global_best_step}", candidate, global_baseline,
                     f"{group}_route_vs_global_peak", int(seed), int(early), int(late))
    return rows


def main() -> int:
    path = LAB / "metrics/composite_metrics_per_case.csv"
    if not path.is_file():
        raise FileNotFoundError("Score routed/crossover predictions before paired comparisons")
    frame = pd.read_csv(path)
    wpath = LAB.parent / "voxtell_mlmp_20261221/assets/hcc/W/case_route.csv"
    with wpath.open(newline="", encoding="utf-8") as stream:
        w_routes = {"W": {row["case_id"]: row for row in csv.DictReader(stream) if row["split"] == "validation"}}
    rows = comparison_rows(frame, w_routes)
    out = LAB / "metrics/paired_comparisons.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    atomic_json(LAB / "metrics/paired_comparisons_manifest.json", {
        "status": "complete", "case_count": 44, "comparison_rows": len(rows),
        "bootstrap_draws_per_row": BOOTSTRAPS, "comparison_sha256": __import__("hashlib").sha256(out.read_bytes()).hexdigest(),
        "pairing": "exact case_id; gain/tie/loss epsilon=1e-6", "subset_route": "frozen W unless method is self-routed; paired comparison strata use W",
        "source_metrics_sha256": __import__("hashlib").sha256(path.read_bytes()).hexdigest(),
        "report_limit": "reused Validation44 is a development set; intervals describe this sample only"})
    print(json.dumps({"event": "paired_comparisons_complete", "rows": len(rows), "bootstrap_draws": BOOTSTRAPS}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
