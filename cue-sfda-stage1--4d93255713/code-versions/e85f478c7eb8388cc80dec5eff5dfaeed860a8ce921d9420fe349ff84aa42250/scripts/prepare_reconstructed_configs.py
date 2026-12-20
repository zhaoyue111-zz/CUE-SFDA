#!/usr/bin/env python3
"""Resolve the fresh P3a and reconstructed C2 experiment paths once."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import subprocess

import yaml

ROOT = Path(__file__).resolve().parents[1]
PROMPTS = ["liver cancer", "liver tumor", "HCC", "hepatocellular carcinoma"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    run = args.run_dir.resolve()
    run.mkdir(parents=True, exist_ok=True)
    raw = run / "raw_views"
    pixel = run / "raw_pixel_pe"
    p3a = run / "p3a_300"
    views = run / "p3a_views"
    candidates = run / "n1_candidates"
    supervision = run / "n1_supervision"
    route = run / "c2_quality_8_2.csv"
    with (ROOT / "configs/otsu_p3a_pe.yaml").open(encoding="utf-8") as stream:
        first = yaml.safe_load(stream)
    source_weight = Path(first["model"]["model_dir"]) / "checkpoint_final.pth"
    with source_weight.open("rb") as stream:
        source_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    split = Path(first["data"]["split_json"])
    metadata = {"project": "cue-sfda-dwi-liver-cancer", "run_id": run.name,
                "git_sha": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                "split_sha256": hashlib.sha256(split.read_bytes()).hexdigest(),
                "voxtell_checkpoint": str(source_weight.resolve()), "voxtell_sha256": source_hash,
                "seed": 42, "prompts": PROMPTS, "validation": "44-case validation (Test44 split)"}
    manifest = run / "run_metadata.yaml"
    metadata_yaml = yaml.safe_dump(metadata, sort_keys=False)
    if manifest.exists() and manifest.read_text(encoding="utf-8") != metadata_yaml:
        raise ValueError("Run metadata differs; choose a new experiment ID")
    manifest.write_text(metadata_yaml, encoding="utf-8")
    first["experiment"].update(output_dir=str(p3a), seed=42)
    first["method"]["iterations"] = 300
    first["train"].update(validation_every=30, save_every=30, early_stopping_patience=0)
    first["otsu_self_training"].update(
        source_probability_dir=str(raw / "probabilities"), pixel_pe_cache_dir=str(pixel))
    first["liver_n1_search"] = {"enabled": True}
    first["liver_quality_sampling"] = {"enabled": True, "mode": "uniform",
                                       "high_probability": 0.75,
                                       "quality_route_csv": str(run / "raw_quality_8_2.csv")}
    first["p3a_reproduction"] = {"rolling_checkpoints": True}
    with (ROOT / "configs/p3a_stage2_n1.yaml").open(encoding="utf-8") as stream:
        second = yaml.safe_load(stream)
    second["method"]["iterations"] = 1000
    second["train"].update(validation_every=30, save_every=30)
    second["otsu_self_training"].update(
        source_probability_dir=str(raw / "probabilities"), pixel_pe_cache_dir=str(pixel))
    second["p3a_stage2"].update(
        base_checkpoint=str(p3a / "checkpoints/latest.pt"),
        p3a_mask_dir=str(p3a / "fixed_otsu_masks"),
        supervision_cache_dir=str(supervision),
        refreshed_candidate_dir=str(candidates),
        refreshed_view_cache_dir=str(views),
        fixed_partition_csv=str(route),
        validation_quality_csv=str(run / "validation_quality_8_2.csv"),
        prompts=PROMPTS, full_training_iterations=300,
        total_global_iteration=1000, method="N1", reconstructed_c2=True,
        multi_prompt_target=True,
        early_stopping={"criterion": "test_dice", "patience_evaluations": 100, "min_delta": 0.0})
    second["liver_quality_sampling"] = {"enabled": True, "mode": "quality_guided",
                                        "high_probability": 0.75, "quality_route_csv": str(route)}
    configs = {"p3a.yaml": first}
    for name, weight, end in (("b0.yaml", 0.0, 1000), ("b1_005.yaml", 0.05, 480),
                              ("b1_010.yaml", 0.10, 480), ("removed.yaml", 0.0, 1000)):
        cfg = yaml.safe_load(yaml.safe_dump(second))
        cfg["experiment"].update(output_dir=str(run / name.removesuffix(".yaml")), seed=42)
        cfg["p3a_stage2"].update(anchor_weight=weight,
                                  anchor_cache_dir=str(run / "anchors"),
                                  total_global_iteration=end)
        cfg["study_metadata"] = {"experiment": f"reconstructed C2 {name.removesuffix('.yaml')}",
                                 "quality": "global pairwise image:prompt=8:2",
                                 "target": "mean probability of four fixed prompts"}
        configs[name] = cfg
    for name, cfg in configs.items():
        path = run / name
        body = yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True)
        if path.exists() and path.read_text(encoding="utf-8") != body:
            raise ValueError(f"Existing resolved config differs: {path}")
        path.write_text(body, encoding="utf-8")
    print(run)


if __name__ == "__main__":
    main()
