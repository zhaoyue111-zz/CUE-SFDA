#!/usr/bin/env python3
"""Build W-best-bound Local Dice R/U, N1 candidates and fixed case routes."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from cue_sfda.data import load_split
from cue_sfda.engine.otsu_ema_self_training import otsu_threshold
from cue_sfda.engine.p3a_stage2 import _directional_consensus

PROMPTS = ["liver cancer", "liver tumor", "HCC", "hepatocellular carcinoma"]


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def soft_pairwise_consistency(views: np.ndarray, epsilon: float) -> float:
    x = views.reshape(len(views), -1).astype(np.float64)
    sq = np.square(x).sum(1)
    values = [(2 * np.dot(x[i], x[j]) + epsilon) / (sq[i] + sq[j] + epsilon)
              for i in range(len(x)) for j in range(i + 1, len(x))]
    return float(np.mean(values))


def atomic_npz(path: Path, **payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f, **payload)
        f.flush()
    tmp.replace(path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=ROOT / "configs/response_routing_liver_cancer_E.yaml")
    ap.add_argument("--probabilities", type=Path, required=True)
    ap.add_argument("--reliability", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--checkpoint-sha256", required=True)
    ap.add_argument("--train-only", action="store_true")
    a = ap.parse_args()
    import yaml
    cfg = yaml.safe_load(a.config.read_text())
    expected_pixel = cfg["local_dice"]["pixel_reliability"]
    route_aggregation = cfg["local_dice"]["quality_route"]
    pixel_manifest = json.loads((a.reliability / "manifest.json").read_text())
    pixel_aggregation = pixel_manifest.get("aggregation", {})
    pixel_kernel = pixel_manifest.get("neighborhood_zyx", {})
    checks = {
        "algorithm": pixel_manifest.get("algorithm") == expected_pixel["algorithm"],
        "version": str(pixel_manifest.get("algorithm_version")) == str(expected_pixel["algorithm_version"]),
        "epsilon": np.isclose(float(pixel_manifest.get("epsilon", float("nan"))), float(expected_pixel["epsilon"])),
        "foreground_kernel": int(pixel_kernel.get("foreground", -1)) == int(expected_pixel["foreground_kernel"]),
        "background_kernel": int(pixel_kernel.get("background", -1)) == int(expected_pixel["background_kernel"]),
        "lambda_image": np.isclose(float(pixel_aggregation.get("image", float("nan"))), float(expected_pixel["lambda_image"])),
        "lambda_prompt": np.isclose(float(pixel_aggregation.get("prompt", float("nan"))), float(expected_pixel["lambda_prompt"])),
        "lambda_cross": np.isclose(float(pixel_aggregation.get("cross", float("nan"))), float(expected_pixel["lambda_cross"])),
        "confidence_beta": np.isclose(float(pixel_manifest.get("confidence_beta", float("nan"))), float(expected_pixel["confidence_beta"])),
    }
    if not all(checks.values()):
        raise ValueError(f"Reliability cache manifest does not match configured Local Dice protocol: {checks}")
    epsilon = float(pixel_manifest["epsilon"])
    route_image = float(route_aggregation["lambda_image"])
    route_prompt = float(route_aggregation["lambda_prompt"])
    if not np.isclose(route_image + route_prompt, 1.0): raise ValueError("Route weights must sum to one")
    train, val = load_split(cfg["data"]["image_dir"], cfg["data"]["split_json"])
    if len(train) != 101 or len(val) != 44:
        raise ValueError(f"Expected Train101/Validation44, got {len(train)}/{len(val)}")
    a.probabilities = a.probabilities.resolve(); a.reliability = a.reliability.resolve(); a.out.mkdir(parents=True, exist_ok=True)
    rows = []
    records = {}
    source_identities = []
    cases = train if a.train_only else [*train, *val]
    for case in cases:
        cid = case.name.removesuffix(".nii.gz")
        prob_path = a.probabilities / f"{cid}.npz"
        ru_path = a.reliability / f"{cid}.npz"
        prob_sha = sha(prob_path)
        with np.load(prob_path, allow_pickle=False) as z:
            p = z["original"].astype(np.float32).squeeze()
            iv = z["image_views"].astype(np.float32)
            pv = z["prompt_views"].astype(np.float32)
            meta = json.loads(str(z["metadata"].item()))
        if meta.get("prompts") != PROMPTS or iv.shape[0] != 10 or pv.shape[0] != 4:
            raise ValueError(f"View contract mismatch for {case.name}")
        recorded_identity = meta.get("model_checkpoint_sha256") or meta.get("model_checkpoint")
        identity_digest = meta.get("model_checkpoint_sha256") or hashlib.sha256(
            json.dumps(meta.get("model_checkpoint"), sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        if identity_digest != a.checkpoint_sha256:
            raise ValueError(f"View cache checkpoint binding mismatch for {case.name}")
        source_identities.append(recorded_identity)
        with np.load(ru_path, allow_pickle=False) as z:
            ru_meta = json.loads(str(z["metadata"].item()))
            if ru_meta.get("input_probability_sha256") != prob_sha:
                raise ValueError(f"R/U cache input fingerprint mismatch for {case.name}")
            reliable = z["mask"].astype(bool, copy=False)[0]
        if tuple(p.shape) != tuple(meta["roi_shape"]) or reliable.shape != tuple(meta["padded_shape"]):
            raise ValueError(f"Probability/reliability geometry mismatch for {case.name}")
        roi = tuple(slice(int(x[0]), int(x[1])) for x in meta["roi_slicer"])
        valid = np.zeros(meta["padded_shape"], dtype=bool); valid[roi] = True
        r_roi = reliable[roi]
        fg = p >= 0.5
        u_roi = ~r_roi
        fn_roi, _ = _directional_consensus(u_roi & ~fg, pv[1:], True, 2)
        fp_roi, _ = _directional_consensus(u_roi & fg, pv[1:], False, 2)
        fields = {"valid": valid, "reliable": reliable,
                  "reliable_fg": np.zeros_like(valid), "reliable_bg": np.zeros_like(valid),
                  "fn": np.zeros_like(valid), "fp": np.zeros_like(valid),
                  "prompt_views": np.zeros((4, *valid.shape), dtype=np.float32)}
        fields["reliable_fg"][roi] = r_roi & fg
        fields["reliable_bg"][roi] = r_roi & ~fg
        fields["fn"][roi] = fn_roi
        fields["fp"][roi] = fp_roi
        fields["prompt_views"][(slice(None), *roi)] = pv
        payload = {key: value.astype(np.uint8) if value.dtype == bool else value for key, value in fields.items()}
        contract = {"case_id": case.name, "checkpoint_identity": identity_digest,
                    "checkpoint_sha256": meta.get("model_checkpoint_sha256"), "recorded_checkpoint_identity": recorded_identity,
                    "probability_sha256": prob_sha, "reliability_sha256": sha(ru_path),
                    "prompts": PROMPTS, "candidate_votes": 2, "gt_used": False}
        target = a.out / f"{cid}.npz"
        if target.exists():
            with np.load(target, allow_pickle=False) as z:
                old = json.loads(str(z["metadata"].item()))
            if old != contract:
                raise ValueError(f"Shared cache binding changed at {target}; choose a new directory")
        else:
            atomic_npz(target, **payload, metadata=np.asarray(json.dumps(contract, sort_keys=True)))
        iq = soft_pairwise_consistency(iv, epsilon); tq = soft_pairwise_consistency(pv, epsilon)
        rows.append({"case_id": case.name, "split": "train" if case in train else "validation",
                     "image_consistency": iq, "prompt_consistency": tq,
                     "quality_score": route_image * iq + route_prompt * tq,
                     "empty_prediction": int(not np.any(p >= .5)),
                     "fn_candidates": int(fn_roi.sum()), "fp_candidates": int(fp_roi.sum()),
                     "probability_sha256": prob_sha})
        records[cid] = contract
    train_rows = [r for r in rows if r["split"] == "train"]
    ranked = sorted(train_rows, key=lambda r: (r["empty_prediction"], -r["quality_score"], r["case_id"]))
    threshold = ranked[58]["quality_score"]
    for r in rows:
        high = (r["empty_prediction"] == 0 and
                ((r["quality_score"] >= threshold) if r["split"] == "validation" else
                 next(i for i, x in enumerate(ranked, 1) if x["case_id"] == r["case_id"]) <= 59))
        r["assigned_branch"] = "high" if high else "low"
    with (a.out / "case_route.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    if any(identity != source_identities[0] for identity in source_identities):
        raise ValueError("Probability cache mixes checkpoint identities")
    manifest = {"schema": "local-dice-shared-supervision-v1", "status": "complete",
                "checkpoint_sha256": a.checkpoint_sha256 if isinstance(source_identities[0], str) else None,
                "checkpoint_identity": a.checkpoint_sha256,
                "recorded_checkpoint_identity": source_identities[0], "prompts": PROMPTS,
                "train_cases": len(train), "validation_cases": len(val) if not a.train_only else 0,
                "quality": f"{route_image}*global_pairwise_foreground_soft_dice(image_views)+{route_prompt}*...prompt_views; empty standard prediction forced low",
                "pixel_metric": pixel_manifest["algorithm"], "pixel_metric_version": pixel_manifest["algorithm_version"],
                "epsilon": epsilon, "neighborhood_zyx": pixel_kernel,
                "pixel_aggregation": pixel_aggregation, "confidence_beta": pixel_manifest["confidence_beta"],
                "route_aggregation": {"image": route_image, "prompt": route_prompt},
                "cases": records}
    (a.out / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"cases": len(rows), "train_high": sum(r["assigned_branch"] == "high" for r in rows if r["split"] == "train"),
                      "train_low": sum(r["assigned_branch"] == "low" for r in rows if r["split"] == "train"),
                      "validation_high": sum(r["assigned_branch"] == "high" for r in rows if r["split"] == "validation"),
                      "validation_low": sum(r["assigned_branch"] == "low" for r in rows if r["split"] == "validation")}, indent=2))


if __name__ == "__main__":
    main()
