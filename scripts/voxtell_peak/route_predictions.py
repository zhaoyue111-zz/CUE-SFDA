#!/usr/bin/env python3
"""Seal label-free whole-case T1--T5 and T2-self logit combinations."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from cue_sfda.data import load_split
from common import LAB, V_OLD, atomic_json, atomic_npz, checkpoint_path, load_config, sha256_file


def read_routes(path: Path, case_ids: set[str], column: str) -> dict[str, str]:
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    values = {row["case_id"]: row[column] for row in rows
              if row.get("split", "validation") == "validation"}
    if set(values) != case_ids or not set(values.values()) <= {"high", "low"}:
        raise ValueError(f"Invalid/mismatched route {path}:{column}")
    return values


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--group", choices=("C0", "C1", "C2"), required=True)
    parser.add_argument("--seed", type=int, choices=(42, 43), default=42)
    parser.add_argument("--early", type=int, choices=(420, 450), required=True)
    parser.add_argument("--late", type=int, choices=(480,), default=480)
    parser.add_argument("--self-assets", type=Path)
    args = parser.parse_args()
    if args.seed == 43 and args.group != "C0":
        raise ValueError("Only the registered C0/43 trajectory exists")
    config = load_config()
    train, validation = load_split(config["data"]["image_dir"], config["data"]["split_json"])
    cases = sorted(validation, key=lambda case: case.name)
    case_ids = {case.name for case in cases}
    route_csv = LAB / "routes/validation_routes.csv"
    with route_csv.open(newline="", encoding="utf-8") as stream:
        route_rows = {row["case_id"]: row for row in csv.DictReader(stream)}
    if set(route_rows) != case_ids:
        raise ValueError("Frozen route table does not match Validation44")
    routes = {name: {cid: route_rows[cid][name] for cid in case_ids}
              for name in ("W", "image", "prompt", "volume")}
    routes["W_reverse"] = {cid: ("low" if branch == "high" else "high")
                           for cid, branch in routes["W"].items()}
    routes["W_nonempty"] = {cid: ("low" if int(route_rows[cid]["w_empty"]) else "high") for cid in case_ids}
    self_manifest = None
    if args.self_assets:
        self_route_path = args.self_assets / "case_route.csv"
        routes["E"] = read_routes(self_route_path, case_ids, "assigned_branch")
        self_manifest = sha256_file(args.self_assets / "manifest.json")
    out_name = f"routed_E{args.early}_L{args.late}" + ("_self" if args.self_assets else "")
    out = LAB / args.group / f"seed{args.seed:02d}" / out_name
    out.mkdir(parents=True, exist_ok=True)
    early_root = LAB / args.group / f"seed{args.seed:02d}" / "native" / f"step_{args.early:06d}"
    late_root = LAB / args.group / f"seed{args.seed:02d}" / "native" / f"step_{args.late:06d}"
    e_manifest = json.loads((early_root / "sealed_predictions.json").read_text())
    l_manifest = json.loads((late_root / "sealed_predictions.json").read_text())
    if e_manifest.get("status") != "complete" or l_manifest.get("status") != "complete":
        raise RuntimeError("Both whole-case native nodes must be sealed before routing")
    contract = {"schema": "voxtell-peak-routed-predictions-v1", "group": args.group,
                "seed": args.seed, "early": args.early, "late": args.late,
                "early_manifest_sha256": sha256_file(early_root / "sealed_predictions.json"),
                "late_manifest_sha256": sha256_file(late_root / "sealed_predictions.json"),
                "route_table_sha256": sha256_file(route_csv), "self_route_manifest_sha256": self_manifest,
                "candidate_routes": (["E"] if args.self_assets else ["W", "W_reverse", "image", "volume"]),
                "variants": (["T2_self"] if args.self_assets else
                             ["T1_logit_average", "T2_W", "T3_reverse", "T4_image", "T5_volume"]),
                "label_free": True, "cases": sorted(case_ids)}
    contract_path = out / "contract.json"
    if contract_path.is_file() and json.loads(contract_path.read_text()) != contract:
        raise ValueError("Existing routed prediction contract differs")
    if not contract_path.is_file():
        atomic_json(contract_path, contract)
    for case in cases:
        cid = case.name.removesuffix(".nii.gz")
        ep = early_root / f"{cid}.npz"
        lp = late_root / f"{cid}.npz"
        for path, manifest in ((ep, e_manifest), (lp, l_manifest)):
            if manifest["prediction_sha256"].get(path.stem) != sha256_file(path):
                raise ValueError(f"Native case file hash mismatch: {path}")
        with np.load(ep, allow_pickle=False) as archive:
            early = archive["logits"].astype(np.float32, copy=False)
            emeta = json.loads(str(archive["metadata"].item()))
        with np.load(lp, allow_pickle=False) as archive:
            late = archive["logits"].astype(np.float32, copy=False)
            lmeta = json.loads(str(archive["metadata"].item()))
        if early.shape != late.shape or emeta["roi_shape"] != lmeta["roi_shape"]:
            raise ValueError(f"Early/late geometry differs for {case.name}")
        arrays = {}
        if "E" in routes:
            branch = routes["E"][case.name]
            arrays["T2_self"] = (early if branch == "high" else late).astype(np.float32, copy=False)
        else:
            arrays["T1_logit_average"] = (.5 * early + .5 * late).astype(np.float32, copy=False)
            for name, route_name in (("T2_W", "W"), ("T3_reverse", "W_reverse"),
                                     ("T4_image", "image"), ("T5_volume", "volume")):
                branch = routes[route_name][case.name]
                arrays[name] = (early if branch == "high" else late).astype(np.float32, copy=False)
        metadata = {"case_id": case.name, "group": args.group, "seed": args.seed,
                    "early": args.early, "late": args.late, "roi_shape": emeta["roi_shape"],
                    "spacing": emeta["spacing"], "w_route": routes["W"][case.name],
                    "w_empty": int(route_rows[case.name]["w_empty"]),
                    "routes": {name: values[case.name] for name, values in routes.items()},
                    "label_read": False}
        arrays["metadata"] = np.asarray(json.dumps(metadata, sort_keys=True))
        target = out / f"{cid}.npz"
        if target.is_file():
            with np.load(target, allow_pickle=False) as archive:
                old_meta = json.loads(str(archive["metadata"].item()))
            if old_meta != metadata:
                raise ValueError(f"Existing routed prediction belongs to another contract: {target}")
        else:
            atomic_npz(target, **arrays)
    sealed = {**contract, "status": "complete", "case_count": len(cases),
              "prediction_sha256": {path.stem: sha256_file(path) for path in sorted(out.glob("*.npz"))}}
    atomic_json(out / "sealed_predictions.json", sealed)
    print(json.dumps({"event": "routed_predictions_sealed", "group": args.group, "seed": args.seed,
                      "early": args.early, "late": args.late, "cases": len(cases),
                      "variants": ( ["T2_self"] if args.self_assets else
                                    ["T1_logit_average", "T2_W", "T3_reverse", "T4_image", "T5_volume"] )},
                     sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
