#!/usr/bin/env python3
"""Score sealed routed/crossover predictions and audit D5P with integer TP/FP/FN."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd

from cue_sfda.data import TargetVolumeStore, load_split
from common import LAB, atomic_json, load_config, sha256_file
from score_nodes import load_gt, metric_row, summarize_rows


def csv_map(path: Path) -> dict[str, dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    return {row["case_id"]: row for row in rows}


def make_specs(cases: list) -> list[dict]:
    specs = []
    for root in sorted(LAB.glob("C*/seed*/routed_E*_L*")):
        seal_path = root / "sealed_predictions.json"
        if not seal_path.is_file():
            continue
        seal = json.loads(seal_path.read_text())
        if seal.get("status") != "complete" or seal.get("case_count") != len(cases):
            raise ValueError(f"Unsealed route predictions: {root}")
        group, seed = seal["group"], int(seal["seed"])
        route_by_variant = {"T1_logit_average": "W", "T2_W": "W", "T3_reverse": "W_reverse",
                            "T4_image": "image", "T5_volume": "volume", "T2_self": "E"}
        variants = seal.get("variants") or ["T1_logit_average", "T2_W", "T3_reverse", "T4_image", "T5_volume"]
        for variant in variants:
            specs.append({"path": root, "kind": "routed", "group": group, "seed": seed,
                          "variant": variant, "array": variant, "route": route_by_variant[variant],
                          "step": int(seal["early"])})
    for root in sorted(LAB.glob("C*/seed*/pair_420_480")):
        seal_path = root / "sealed_predictions.json"
        if not seal_path.is_file():
            continue
        seal = json.loads(seal_path.read_text())
        if seal.get("status") != "complete" or seal.get("case_count") != len(cases):
            raise ValueError(f"Unsealed pair predictions: {root}")
        group, seed = seal["group"], int(seal["seed"])
        with np.load(next(root.glob("*.npz")), allow_pickle=False) as archive:
            array_names = set(archive.files)
        variants = [name for name in ("EE", "LL", "LE", "EL", "D3", "D1", "D2_W", "T2_W",
                                      "T2_self", "D4_W", "D5P_W", "D6_W")
                    if name in array_names]
        if seal.get("partition_E_manifest_sha256"):
            variants.extend(name for name in ("D4_E", "D5P_E", "D6_E") if name in array_names)
        if (seal.get("partition_E_manifest_sha256") and "T2_self" in array_names
                and {"EE", "LE", "LL"}.issubset(array_names)):
            # D3_E is derived from the saved same-window cross and late logits.
            # This keeps the E route independent of the W-protected D3 array.
            variants.append("D3_E")
        for variant in variants:
            route = "E" if variant.endswith("_E") or variant == "T2_self" else "W"
            specs.append({"path": root, "kind": "pair", "group": group, "seed": seed,
                          "variant": variant, "array": variant, "route": route, "step": 420})
    return specs


def route_for(spec: dict, metadata: dict, cid: str, route_tables: dict) -> dict:
    route_name = spec["route"]
    if spec["kind"] == "routed":
        branch = metadata["routes"][route_name]
    elif route_name == "E":
        branch = metadata.get("e_route", "low")
    else:
        branch = metadata.get("w_route", route_tables["W"][cid]["assigned_branch"])
    if route_name == "E":
        row = route_tables["E"].get((spec["group"], spec["seed"]), {}).get(cid)
        if row is None:
            raise ValueError(f"Missing E-self route row for {spec['group']}/seed{spec['seed']}/{cid}")
    else:
        row = route_tables["W"][cid]
    return {"assigned_branch": branch,
            "empty_prediction": row.get("empty_prediction", route_tables["W"][cid].get("empty_prediction", "0")),
            "quality_score": row.get("quality_score", route_tables["W"][cid].get("quality_score", "nan"))}


def main() -> int:
    config = load_config()
    train, validation = load_split(config["data"]["image_dir"], config["data"]["split_json"])
    cases = sorted(validation, key=lambda case: case.name)
    w_table = csv_map(LAB.parent / "voxtell_mlmp_20261221/assets/hcc/W/case_route.csv")
    route_tables = {"W": w_table, "E": {}}
    for root in sorted(LAB.glob("self_route/*/assets*")):
        path = root / "case_route.csv"
        if path.is_file():
            e_table_by_dir = csv_map(path)
            done_path = root.parent / "done.json"
            if done_path.is_file():
                done = json.loads(done_path.read_text())
                if Path(done.get("assets_dir", "")).resolve() == root.resolve():
                    route_tables["E"][(done["group"], int(done["seed"]))] = e_table_by_dir
    specs = make_specs(cases)
    if not specs:
        raise RuntimeError("No sealed composite predictions found")
    store = TargetVolumeStore(tuple(config["data"]["patch_size"]), cache_size=1)
    per_case: list[dict] = []
    term_case_rows: list[dict] = []
    term_voxel_rows: list[dict] = []
    mask_audit_rows: list[dict] = []
    pair_specs = [s for s in specs if s["kind"] == "pair"]
    term_specs = [s for s in pair_specs if s["group"] == "C0" and s["seed"] == 42]
    for case in cases:
        cid = case.name
        volume, _, geometry = store.sliding_window_with_geometry(case, float(config["evaluation"]["tile_step_size"]))
        del volume
        gt = load_gt(case, store, geometry, Path(config["evaluation"]["gt_path"]), int(config["evaluation"]["label_value"]))
        for spec in specs:
            path = spec["path"] / f"{cid.removesuffix('.nii.gz')}.npz"
            seal = json.loads((spec["path"] / "sealed_predictions.json").read_text())
            if seal["prediction_sha256"].get(path.stem) != sha256_file(path):
                raise ValueError(f"Prediction seal hash mismatch: {path}")
            with np.load(path, allow_pickle=False) as archive:
                metadata = json.loads(str(archive["metadata"].item()))
                if spec["variant"] == "D3_E":
                    d3_unrouted = .5 * (archive["LE"].astype(np.float32, copy=False)
                                        + archive["LL"].astype(np.float32, copy=False))
                    logits = (archive["EE"] if metadata["e_route"] == "high" else d3_unrouted).astype(np.float32, copy=False)
                    if "D3_E" in archive.files:
                        residual = float(np.max(np.abs(archive["D3_E"].astype(np.float32, copy=False) - logits)))
                        if residual > 1e-6:
                            raise ValueError(f"Saved D3_E differs from the E-routed same-window formula: {path} ({residual})")
                else:
                    logits = archive[spec["array"]].astype(np.float32, copy=False)
            if logits.shape != gt.shape:
                raise ValueError(f"Prediction/GT geometry mismatch: {path}")
            selected_route = route_for(spec, metadata, cid, route_tables)
            row = metric_row(cid, f"{spec['group']}_s{spec['seed']}_{spec['variant']}", logits, gt,
                             tuple(geometry["spacing"]), selected_route)
            row.update({"group": spec["group"], "seed": spec["seed"], "variant": spec["variant"],
                        "route_rule": spec["route"], "step_E": metadata.get("early", 420),
                        "step_L": metadata.get("late", 480), "prediction_kind": spec["kind"]})
            per_case.append(row)

        # GT-audit the same-window crossover terms and D5P interventions.
        for pair_root in sorted(LAB.glob("C0/seed*/pair_420_480")):
            pair_seal = pair_root / "sealed_predictions.json"
            pair_file = pair_root / f"{cid.removesuffix('.nii.gz')}.npz"
            if not pair_seal.is_file() or not pair_file.is_file():
                continue
            pair_contract = json.loads(pair_seal.read_text())
            if pair_contract["prediction_sha256"].get(pair_file.stem) != sha256_file(pair_file):
                raise ValueError(f"D5 audit prediction seal hash mismatch: {pair_file}")
            pair_seed = int(pair_contract["seed"])
            with np.load(pair_file, allow_pickle=False) as archive:
                data = {key: archive[key].astype(np.uint8 if key.startswith(("B_", "S_")) else np.float32, copy=False)
                        for key in archive.files if key != "metadata"}
                meta = json.loads(str(archive["metadata"].item()))
            transition = (data["EE"] < 0.0) & (data["LL"] >= 0.0)
            for event, event_mask in (("late_added_fp", transition & ~gt), ("restored_tp", transition & gt)):
                counts = int(event_mask.sum())
                term_case = {"group": "C0", "seed": pair_seed, "case_id": cid,
                             "event": event, "event_voxels": counts}
                for term in ("term_spatial", "term_classifier", "term_interaction"):
                    selected = data[term][event_mask]
                    term_case[f"{term}_mean"] = float(selected.mean()) if counts else None
                    term_case[f"{term}_mean_abs"] = float(np.abs(selected).mean()) if counts else None
                term_case_rows.append(term_case)
                if counts:
                    for term in ("term_spatial", "term_classifier", "term_interaction"):
                        selected = data[term][event_mask]
                        term_voxel_rows.append({"group": "C0", "seed": pair_seed, "case_id": cid,
                                           "event": event, "term": term,
                                           "voxel_sum": float(selected.sum()),
                                           "voxel_abs_sum": float(np.abs(selected).sum()),
                                           "voxel_count": counts})
            for partition in ("W", "E"):
                b_key, s_key, d5_key, d6_key = f"B_{partition}", f"S_{partition}", f"D5P_{partition}", f"D6_{partition}"
                if not {b_key, s_key, d5_key, d6_key}.issubset(data):
                    continue
                route = meta.get("w_route" if partition == "W" else "e_route", "low")
                if route != "low":
                    high_equal = bool(np.array_equal(data[d5_key] >= 0.0, data["EE"] >= 0.0))
                    if not high_equal:
                        raise RuntimeError(f"High route is not bit-identical to EE for {cid} {partition}")
                b = data[b_key].astype(bool); s = data[s_key].astype(bool)
                ll = data["LL"] >= 0.0; d5 = data[d5_key] >= 0.0; d6 = data[d6_key] >= 0.0
                b_pred = b & ll
                b_true_fp = b_pred & ~gt
                low = route == "low"
                changed = (d5 != ll) if low else np.zeros_like(ll)
                changed_d6 = (d6 != ll) if low else np.zeros_like(ll)
                voxel_stats = {"group": "C0", "seed": pair_seed, "case_id": cid,
                               "partition": partition, "route": route,
                               "B_voxels": int(b.sum()), "S_voxels": int(s.sum()),
                               "B_predicted_voxels": int(b_pred.sum()), "B_true_fp_voxels": int(b_true_fp.sum()),
                               "B_true_fp_fraction_of_B": float(b_true_fp.sum() / max(int(b.sum()), 1)),
                               "B_true_fp_fraction_of_B_pred": float(b_true_fp.sum() / max(int(b_pred.sum()), 1)),
                               "D5P_changed_voxels": int(changed.sum()), "D5P_changed_fraction_ROI": float(changed.mean()),
                               "D5P_cleared_fp": int((changed & ll & ~gt & ~d5).sum()),
                               "D5P_harmed_tp": int((changed & ll & gt & ~d5).sum()),
                               "D5P_restored_tp": int((changed & ~ll & gt & d5).sum()),
                               "D5P_added_fp": int((changed & ~ll & ~gt & d5).sum()),
                               "D6_changed_voxels": int(changed_d6.sum()),
                               "D6_cleared_fp": int((changed_d6 & ll & ~gt & ~d6).sum()),
                               "D6_harmed_tp": int((changed_d6 & ll & gt & ~d6).sum()),
                               "D6_restored_tp": int((changed_d6 & ~ll & gt & d6).sum()),
                               "D6_added_fp": int((changed_d6 & ~ll & ~gt & d6).sum())}
                mask_audit_rows.append(voxel_stats)

    out = LAB / "metrics"
    out.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(per_case)
    frame.to_csv(out / "composite_metrics_per_case.csv", index=False)
    summaries = []
    for (group, seed, variant, route_rule, e_step, l_step, prediction_kind), subset in frame.groupby(
            ["group", "seed", "variant", "route_rule", "step_E", "step_L", "prediction_kind"], dropna=False):
        clean = subset.to_dict("records")
        rows = summarize_rows(clean, str(group), int(e_step))
        for item in rows:
            item.update({"seed": int(seed), "variant": variant, "route_rule": route_rule,
                         "step_E": int(e_step), "step_L": int(l_step),
                         "prediction_kind": prediction_kind})
        summaries.extend(rows)
    pd.DataFrame(summaries).to_csv(out / "composite_metrics_summary.csv", index=False)
    pd.DataFrame(term_case_rows).to_csv(out / "d5_crossover_terms_per_case.csv", index=False)
    term_summary = []
    term_groups = sorted({(row["group"], int(row["seed"])) for row in term_case_rows})
    for group, seed in term_groups:
        for event in ("late_added_fp", "restored_tp"):
            for term in ("term_spatial", "term_classifier", "term_interaction"):
                cases_selected = [row for row in term_case_rows if row["group"] == group and int(row["seed"]) == seed and row["event"] == event and row["event_voxels"] > 0]
                voxels_selected = [row for row in term_voxel_rows if row["group"] == group and int(row["seed"]) == seed and row["event"] == event and row["term"] == term]
                voxel_count = sum(int(row["voxel_count"]) for row in voxels_selected)
                term_summary.append({"group": group, "seed": seed, "event": event, "term": term,
                                     "patient_macro_signed_mean": float(np.mean([row[f"{term}_mean"] for row in cases_selected])) if cases_selected else None,
                                     "patient_macro_abs_mean": float(np.mean([row[f"{term}_mean_abs"] for row in cases_selected])) if cases_selected else None,
                                     "patient_count_with_event": len(cases_selected), "voxel_count": voxel_count,
                                     "voxel_micro_signed_mean": sum(float(row["voxel_sum"]) for row in voxels_selected) / voxel_count if voxel_count else None,
                                     "voxel_micro_abs_mean": sum(float(row["voxel_abs_sum"]) for row in voxels_selected) / voxel_count if voxel_count else None})
    pd.DataFrame(term_summary).to_csv(out / "d5_crossover_terms_summary.csv", index=False)
    pd.DataFrame(mask_audit_rows).to_csv(out / "d5_mask_effects_per_case.csv", index=False)
    if mask_audit_rows:
        mask_frame = pd.DataFrame(mask_audit_rows)
        mask_summary = []
        keys = ["group", "seed", "partition", "route"]
        sum_columns = [column for column in mask_frame.select_dtypes(include="number").columns
                       if column not in {"seed", "D5P_changed_fraction_ROI",
                                         "B_true_fp_fraction_of_B", "B_true_fp_fraction_of_B_pred"}]
        for key, subset in mask_frame.groupby(keys, dropna=False):
            item = dict(zip(keys, key))
            for column in sum_columns:
                item[column] = int(subset[column].sum())
            item["case_count"] = int(subset.case_id.nunique())
            item["B_true_fp_fraction_of_B"] = float(
                subset.B_true_fp_voxels.sum() / max(int(subset.B_voxels.sum()), 1))
            item["B_true_fp_fraction_of_B_pred"] = float(
                subset.B_true_fp_voxels.sum() / max(int(subset.B_predicted_voxels.sum()), 1))
            item["D5P_changed_fraction_ROI_patient_mean"] = float(
                subset.D5P_changed_fraction_ROI.mean())
            mask_summary.append(item)
        pd.DataFrame(mask_summary).to_csv(out / "d5_mask_effects_summary.csv", index=False)
    window_frames = []
    for pair_dir in sorted(LAB.glob("C0/seed*/pair_420_480")):
        window_path = pair_dir / "window_diagnostics.csv"
        if window_path.is_file():
            data = pd.read_csv(window_path)
            data["group"] = "C0"
            data["seed"] = int(pair_dir.parent.name.removeprefix("seed"))
            window_frames.append(data)
    if window_frames:
        windows = pd.concat(window_frames, ignore_index=True)
        keys = [key for key in ("group", "seed", "partition", "route", "method", "effective", "reason") if key in windows]
        by_reason = windows.groupby(keys, dropna=False).size().reset_index(name="window_count")
        by_reason.to_csv(out / "d5_window_effectiveness.csv", index=False)
        numeric = [key for key in ("background_voxels", "foreground_voxels", "clip_scale", "relative_vector_change",
                                    "norm_delta", "norm_early", "norm_late", "post_correction_background_residual_abs",
                                    "foreground_orthogonality_a_dot_c") if key in windows]
        windows.groupby(["group", "seed", "partition", "route", "method", "effective"], dropna=False)[numeric].agg(["count", "mean", "median", "min", "max"]).to_csv(out / "d5_vector_change_summary.csv")
    d5_summary = {"status": "complete", "scored_rows": len(frame), "spec_count": len(specs),
                  "cases": len(cases), "route_source_sha256": sha256_file(LAB / "routes/validation_routes.csv"),
                  "label_value": int(config["evaluation"]["label_value"]),
                  "per_case_metrics_sha256": sha256_file(out / "composite_metrics_per_case.csv"),
                  "summary_metrics_sha256": sha256_file(out / "composite_metrics_summary.csv"),
                  "gt_read_after_prediction_seal": True}
    atomic_json(out / "composite_score_manifest.json", d5_summary)
    print(json.dumps({**d5_summary, "candidate_variants": len(specs)}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
