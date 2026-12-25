#!/usr/bin/env python3
"""Lock Train101-derived case routes before any Validation44 scoring."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd

from common import LAB, V_OLD, atomic_json, load_config, sha256_file


def rank59_route(route: pd.DataFrame, values: dict[str, float], name: str, high_count: int = 59) -> tuple[dict[str, str], dict]:
    population = route[(route.split == "train") & (route.empty_prediction.astype(int) == 0)]
    ordered = sorted(((float(values[str(row.case_id)]), str(row.case_id)) for row in population.itertuples(index=False)),
                     key=lambda item: (-item[0], item[1]))
    if len(ordered) < high_count:
        raise ValueError(f"{name}: only {len(ordered)} nonempty Train101 cases")
    high_train = {case_id for _, case_id in ordered[:high_count]}
    threshold = float(ordered[high_count - 1][0])
    result = {}
    for row in route[route.split == "validation"].itertuples(index=False):
        cid = str(row.case_id)
        result[cid] = "high" if not int(row.empty_prediction) and float(values[cid]) >= threshold else "low"
    metadata = {"name": name, "train_nonempty_cases": len(ordered), "rank_59_threshold": threshold,
                "train_high_count": len(high_train), "validation_high_count": sum(v == "high" for v in result.values()),
                "validation_low_count": sum(v == "low" for v in result.values()),
                "validation_high_case_ids": sorted(k for k, v in result.items() if v == "high")}
    return result, metadata


def main() -> int:
    config = load_config()
    route_path = V_OLD / "assets/hcc/W/case_route.csv"
    route = pd.read_csv(route_path)
    if route.case_id.duplicated().any() or len(route) != 145:
        raise ValueError("W case route is not one row per WCH_MRI145 case")
    route["empty_prediction"] = route.empty_prediction.astype(int)
    if (0.8 * route.image_quality + 0.2 * route.prompt_quality - route.quality_score).abs().max() > 1e-6:
        raise ValueError("W route quality_score does not equal 0.8 image + 0.2 prompt")
    if len(route[route.split == "train"]) != 101 or len(route[route.split == "validation"]) != 44:
        raise ValueError("Train101 / Validation44 route split mismatch")
    if set(route[route.split == "train"].case_id) & set(route[route.split == "validation"].case_id):
        raise ValueError("Route split leaks cases across train and validation")
    val = route[route.split == "validation"]
    if not val.assigned_branch.isin(["high", "low"]).all():
        raise ValueError("Unexpected W route branch")
    routes: dict[str, dict[str, str]] = {
        "W": dict(zip(val.case_id.astype(str), val.assigned_branch, strict=True)),
        "W_reverse": dict(zip(val.case_id.astype(str), val.assigned_branch.map({"high": "low", "low": "high"}), strict=True)),
        "W_nonempty": {str(r.case_id): ("low" if int(r.empty_prediction) else "high") for r in val.itertuples(index=False)},
    }
    metadata: dict[str, dict] = {
        "W": {"source": str(route_path), "quality_formula_max_abs_residual": float((0.8 * route.image_quality + 0.2 * route.prompt_quality - route.quality_score).abs().max()),
              "validation_high_count": int((val.assigned_branch == "high").sum()),
              "validation_low_count": int((val.assigned_branch == "low").sum()),
              "validation_empty_w": int(val.empty_prediction.sum()),
              "train_nonempty_route_threshold": float(route.loc[(route.split == "train") & (route.empty_prediction == 0), "quality_score"].nlargest(59).iloc[-1])},
    }
    for name, column in (("image", "image_quality"), ("prompt", "prompt_quality"), ("quality_combined", "quality_score")):
        values = dict(zip(route.case_id.astype(str), route[column].astype(float), strict=True))
        routes[name], metadata[name] = rank59_route(route, values, name)
    volumes = {}
    probability_dir = V_OLD / "assets/hcc/W_views/probabilities"
    for cid in route.case_id.astype(str):
        path = probability_dir / f"{cid.removesuffix('.nii.gz')}.npz"
        if not path.is_file():
            raise FileNotFoundError(path)
        with np.load(path, allow_pickle=False) as archive:
            volumes[cid] = int((archive["original"].squeeze() >= 0.5).sum())
    routes["volume"] , metadata["volume"] = rank59_route(route, volumes, "volume")
    rows = []
    for cid in sorted(routes["W"]):
        row = {"case_id": cid}
        for name, values in routes.items():
            row[name] = values[cid]
        row["w_empty"] = int(val.loc[val.case_id == cid, "empty_prediction"].iloc[0])
        rows.append(row)
    out = LAB / "routes"
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / "validation_routes.csv", index=False)
    overlap = {}
    for name, branch in routes.items():
        overlap[name] = {"high_overlap_with_w": sum(branch[cid] == "high" and routes["W"][cid] == "high" for cid in routes["W"]),
                         "same_branch_cases": sum(branch[cid] == routes["W"][cid] for cid in routes["W"]),
                         "high_count": sum(v == "high" for v in branch.values()),
                         "low_count": sum(v == "low" for v in branch.values())}
    atomic_json(out / "route_manifest.json", {"schema": "voxtell-peak-routes-v1", "status": "complete",
                "route_source_sha256": sha256_file(route_path), "quality_definition": "0.8 image + 0.2 prompt; squared-denominator global pairwise soft Dice",
                "quality_threshold_population": "Train101 nonempty only, rank 59; empty W prediction is forced Low",
                "routes": metadata, "overlap": overlap, "label_free": True,
                "per_route_predicted_forward_calls": 44, "note": "Forward-call count for one selected route from cached nodes; preparatory node sweep cost is recorded separately."})
    print(json.dumps({"routes": {key: {"high": value["validation_high_count"], "low": value["validation_low_count"]}
                                   for key, value in metadata.items() if "validation_high_count" in value},
                      "overlap": overlap}, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
