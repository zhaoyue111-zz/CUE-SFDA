#!/usr/bin/env python3
"""Read-only preflight for the isolated DWI_Anchor/DWI_Near round."""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from cue_sfda.dataset_io import load_split  # noqa: E402
from cue_sfda.engine.paired_training import PAIR_CACHE_SCHEMA  # noqa: E402


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def preflight(config_path: Path) -> dict:
    config_path = Path(config_path).resolve()
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    new_root = Path(config["experiment"]["run_root"]).expanduser()
    if not new_root.is_absolute():
        new_root = ROOT / new_root
    new_root = new_root.resolve()
    baseline_report_path = Path(config["baseline"]["report"]).expanduser()
    if not baseline_report_path.is_absolute():
        baseline_report_path = ROOT / baseline_report_path
    baseline_report_path = baseline_report_path.resolve()
    if baseline_report_path.is_symlink() or not baseline_report_path.is_file():
        raise FileNotFoundError(f"DWI baseline report missing or unsafe: {baseline_report_path}")
    baseline_report = json.loads(baseline_report_path.read_text(encoding="utf-8"))
    old_root = Path(baseline_report["run_root"]).expanduser().resolve()
    if new_root == old_root or new_root in old_root.parents or old_root in new_root.parents:
        raise ValueError("Round-two output root must be isolated from the read-only first-round root")
    split_path = Path(config["data"]["split_json"]).expanduser().resolve()
    train, validation = load_split(config["data"]["image_dir"], str(split_path))
    if len(train) != 101 or len(validation) != 44:
        raise ValueError(f"DWI protocol requires Train101/Validation44, got {len(train)}/{len(validation)}")
    if config["experiment"]["seed"] != 42 or config["experiment"]["max_steps"] != 600:
        raise ValueError("DWI round-two seed/iteration ceiling differs from task.md")
    expected_steps = [0, 5, 10, 20, 30, *range(60, 601, 30)]
    if config["experiment"]["validation_steps"] != expected_steps:
        raise ValueError("DWI round-two validation schedule differs from task.md")
    if config["prompts"]["hcc"] != ["liver cancer", "liver tumor", "HCC", "hepatocellular carcinoma"]:
        raise ValueError("DWI prompt order differs from the fixed original pair cache")
    raw_dir = Path(config["assets"]["raw_supervision_dir"]).expanduser().resolve()
    raw_views = Path(config["assets"]["raw_train_views"]).expanduser().resolve()
    pair_dir = Path(config["paired_training"]["cache_dir"]).expanduser().resolve()
    manifests = {"raw_supervision": raw_dir / "manifest.json",
                 "raw_views": raw_views / "experiment_manifest.json",
                 "pair_cache": pair_dir / "manifest.json"}
    if any(path.is_symlink() or not path.is_file() for path in manifests.values()):
        raise FileNotFoundError("Read-only raw or pair cache manifest is missing/unsafe")
    raw_manifest = json.loads(manifests["raw_supervision"].read_text(encoding="utf-8"))
    view_manifest = json.loads(manifests["raw_views"].read_text(encoding="utf-8"))
    pair_manifest = json.loads(manifests["pair_cache"].read_text(encoding="utf-8"))
    expected_builder_hashes = {
        "scripts/voxtell_dual/assets.py": sha256(ROOT / "scripts/voxtell_dual/assets.py"),
        "src/cue_sfda/engine/paired_training.py": sha256(ROOT / "src/cue_sfda/engine/paired_training.py"),
    }
    if (raw_manifest.get("status") != "complete" or raw_manifest.get("source") != "raw" or
            raw_manifest.get("gt_used") is not False or view_manifest.get("status") != "complete" or
            view_manifest.get("source") != "raw" or pair_manifest.get("schema") != PAIR_CACHE_SCHEMA or
            pair_manifest.get("status") != "ready" or pair_manifest.get("gt_used") is not False or
            pair_manifest.get("builder_code_hashes") != expected_builder_hashes or
            raw_manifest.get("source_model_identity") != view_manifest.get("model_identity") or
            pair_manifest.get("source_model_identity") != raw_manifest.get("source_model_identity") or
            pair_manifest.get("split_sha256") != sha256(split_path) or
            pair_manifest.get("raw_supervision_manifest_sha256") != sha256(manifests["raw_supervision"]) or
            pair_manifest.get("raw_view_manifest_sha256") != sha256(manifests["raw_views"]) or
            pair_manifest.get("prompts") != config["prompts"]["hcc"]):
        raise ValueError("Original raw/paired cache identity or builder hashes failed")
    if len(pair_manifest.get("high_train_cases", [])) != 59:
        raise ValueError("Original pair cache must retain the frozen High Train59 route")
    diag_path = pair_dir / "diagnostics.json"
    diagnostics = json.loads(diag_path.read_text(encoding="utf-8"))
    unique_cases = {row["case_id"] for row in diagnostics.get("raw_core_scores", [])}
    if (int(diagnostics.get("usable_regions", -1)) != 24 or len(unique_cases) != 23 or
            sum(int(value) for value in diagnostics.get("prompt_coverage", {}).values()) != 90):
        raise ValueError("Original fixed 23-case/24-region/90-prompt contract differs")
    step0_hashes = {}
    source_snapshots = {}
    config_hashes = {}
    for group in ("DWI_J", "DWI_R", "DWI_P"):
        lab = old_root / "experiments" / group / "attempt-001"
        for name in ("resolved_config.json", "step0_identity.json", "done.json", "training.jsonl"):
            path = lab / name
            if path.is_symlink() or not path.is_file():
                raise FileNotFoundError(f"Original {group} evidence missing or unsafe: {path}")
        resolved = json.loads((lab / "resolved_config.json").read_text(encoding="utf-8"))
        step0 = json.loads((lab / "step0_identity.json").read_text(encoding="utf-8"))
        done = json.loads((lab / "done.json").read_text(encoding="utf-8"))
        expected_pair_hash = sha256(manifests["pair_cache"])
        if (resolved.get("group") != group or resolved.get("paired_training_manifest_sha256") != expected_pair_hash or
                resolved.get("local_dice", {}).get("raw_model_identity") != pair_manifest["source_model_identity"] or
                resolved.get("local_dice", {}).get("split_sha256") != sha256(split_path) or
                resolved.get("source_snapshot_identity") != "c9213cd3ca4debc4140e9f5f13f6fd13e93853b7d0497d85e3f536e7fd2f5371" or
                done.get("status") != "completed" or done.get("config_hash") != resolved.get("config_hash") or
                done.get("asset_hash") != resolved.get("asset_hash") or
                step0.get("status") != "passed" or step0.get("max_abs_logit_diff") != 0.0):
            raise ValueError(f"Original {group} resolved config/step-0/asset identity mismatch")
        checkpoint = lab / "checkpoints" / "best.ckpt"
        latest = lab / "checkpoints" / "latest.ckpt"
        for path in (checkpoint, latest):
            if path.is_symlink() or not path.is_file():
                raise FileNotFoundError(f"Original {group} checkpoint missing or unsafe: {path}")
        if (sha256(checkpoint) != done.get("best_checkpoint_sha256") or
                sha256(latest) != done.get("latest_checkpoint_sha256")):
            raise ValueError(f"Original {group} best/latest hash differs from done marker")
        step0_hashes[group] = step0["initial_trainable_sha256"]
        source_snapshots[group] = resolved["source_snapshot_identity"]
        config_hashes[group] = resolved["config_hash"]
    if len(set(step0_hashes.values())) != 1:
        raise ValueError("Original J/R/P groups do not share the same seed-42 step-0 LoRA")
    sequences = {}
    logs = {}
    for group in ("DWI_J", "DWI_R", "DWI_P"):
        path = old_root / "experiments" / group / "attempt-001" / "training.jsonl"
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        logs[group] = rows
        sequences[group] = [(row.get("case_id"), row.get("partner_case_id")) for row in rows[:300]]
    if not (sequences["DWI_J"] == sequences["DWI_R"] == sequences["DWI_P"]):
        raise ValueError("Original J/R/P main/partner sampling prefixes differ")
    free = shutil.disk_usage(ROOT).free
    if free < 40 * 1024**3:
        raise OSError(f"Less than 40 GiB free on project filesystem: {free}")
    result = {
        "status": "passed", "config": str(config_path), "new_run_root": str(new_root),
        "baseline_run_root": str(old_root), "old_run_read_only": True,
        "groups": ["DWI_Anchor", "DWI_Near"], "physical_gpus": [0, 1],
        "train_cases": len(train), "validation_cases": len(validation),
        "split_sha256": sha256(split_path),
        "raw_model_identity": pair_manifest["source_model_identity"],
        "raw_view_manifest_sha256": sha256(manifests["raw_views"]),
        "raw_supervision_manifest_sha256": sha256(manifests["raw_supervision"]),
        "pair_manifest_sha256": sha256(manifests["pair_cache"]),
        "pair_regions": int(diagnostics["usable_regions"]), "pair_unique_cases": len(unique_cases),
        "effective_region_prompt_combinations": int(sum(diagnostics["prompt_coverage"].values())),
        "original_config_hashes": config_hashes, "original_source_snapshots": source_snapshots,
        "step0_trainable_sha256": step0_hashes,
        "common_sampling_prefix_case_partner_count": 300,
        "output_free_bytes": free,
        "validation_steps": expected_steps, "gt_opened": False,
    }
    print(json.dumps(result, sort_keys=True, allow_nan=False))
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    preflight(args.config)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
