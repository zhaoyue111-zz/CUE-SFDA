#!/usr/bin/env python3
"""Rebuild and re-seal the E-routed D3 control from same-window logits."""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np

from common import LAB, atomic_json, atomic_npz, sha256_file


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, choices=(42, 43), required=True)
    args = parser.parse_args()
    root = LAB / "C0" / f"seed{args.seed:02d}" / "pair_420_480"
    seal_path = root / "sealed_predictions.json"
    seal = json.loads(seal_path.read_text())
    if seal.get("status") != "complete" or seal.get("group") != "C0" or int(seal.get("seed", -1)) != args.seed:
        raise ValueError(f"Pair predictions are not sealed for C0/seed{args.seed}: {root}")
    if not seal.get("partition_E_manifest_sha256"):
        raise ValueError("E-self route was not part of the pair contract")
    if seal.get("d3e_derivation"):
        for path in sorted(root.glob("*.npz")):
            if seal["prediction_sha256"].get(path.stem) != sha256_file(path):
                raise ValueError(f"Derived prediction hash mismatch: {path}")
        print(json.dumps({"status": "complete", "already_derived": True,
                          "group": "C0", "seed": args.seed, "case_count": seal["case_count"]}))
        return 0
    archive_path = root / "sealed_predictions_before_d3e.json"
    if not archive_path.exists():
        shutil.copy2(seal_path, archive_path)
    elif json.loads(archive_path.read_text()) != seal:
        raise ValueError("A different prior seal exists; refusing to overwrite D3_E derivation history")
    for path in sorted(root.glob("*.npz")):
        source_file_matches = seal["prediction_sha256"].get(path.stem) == sha256_file(path)
        with np.load(path, allow_pickle=False) as archive:
            arrays = {name: archive[name].copy() for name in archive.files if name != "metadata"}
            metadata = json.loads(str(archive["metadata"].item()))
        if metadata.get("e_route") not in {"high", "low"}:
            raise ValueError(f"Missing E route in {path}")
        d3_unrouted = .5 * (arrays["LE"].astype(np.float32) + arrays["LL"].astype(np.float32))
        expected = (arrays["EE"] if metadata["e_route"] == "high" else d3_unrouted).astype(np.float32)
        if not source_file_matches:
            if "D3_E" not in arrays or float(np.max(np.abs(arrays["D3_E"].astype(np.float32) - expected))) > 1e-6:
                raise ValueError(f"Non-source file is not a valid partial D3_E derivation: {path}")
            continue
        arrays["D3_E"] = expected
        atomic_npz(path, **arrays, metadata=np.asarray(json.dumps(metadata, sort_keys=True)))
    revised = {**seal,
               "prediction_sha256": {p.stem: sha256_file(p) for p in sorted(root.glob("*.npz"))},
               "d3e_derivation": "E route high -> EE; E route low -> 0.5*(LE+LL), derived label-free from sealed same-window logits",
               "pre_derivation_seal_sha256": sha256_file(archive_path),
               "d3e_derivation_runner_sha256": sha256_file(Path(__file__).resolve())}
    atomic_json(seal_path, revised)
    print(json.dumps({"status": "complete", "group": "C0", "seed": args.seed,
                      "case_count": revised["case_count"], "route": "E-self",
                      "seal_sha256": sha256_file(seal_path)}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
