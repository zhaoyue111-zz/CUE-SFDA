#!/usr/bin/env python3
"""CPU-only contract and cache preflight for the new DWI Insert/Swap pair."""
from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from cue_sfda.dataset_io import load_split  # noqa: E402
from cue_sfda.engine.empty_insert_training import EmptyInsertCache  # noqa: E402
from cue_sfda.engine.paired_training import PAIR_CACHE_SCHEMA  # noqa: E402


def sha256(path: Path) -> str:
    import hashlib
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def preflight(config_path: Path, *, min_free_gib: float = 40.0) -> dict:
    config_path = Path(config_path).resolve()
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if config["experiment"]["seed"] != 42 or int(config["experiment"]["max_steps"]) != 600:
        raise ValueError("Insert/Swap must inherit seed 42 and the 600-step ceiling")
    expected_steps = [0, 5, 10, 20, 30, *range(60, 601, 30)]
    if list(config["experiment"]["validation_steps"]) != expected_steps:
        raise ValueError("Insert/Swap validation grid differs from the original DWI grid")
    if config["prompts"]["hcc"] != ["liver cancer", "liver tumor", "HCC", "hepatocellular carcinoma"]:
        raise ValueError("Insert/Swap HCC prompt order differs from the fixed P cache")
    train, validation = load_split(config["data"]["image_dir"], config["data"]["split_json"])
    if len(train) != 101 or len(validation) != 44:
        raise ValueError("Insert/Swap requires Train101 and Validation44")
    run_root = Path(config["experiment"]["run_root"]).expanduser()
    if not run_root.is_absolute():
        run_root = ROOT / run_root
    run_root = run_root.resolve()
    dual_root = Path(config["comparison"]["dual_lora_run_root"]).expanduser()
    if not dual_root.is_absolute():
        dual_root = ROOT / dual_root
    dual_root = dual_root.resolve()
    if run_root == dual_root or run_root in dual_root.parents or dual_root in run_root.parents:
        raise ValueError("New Insert/Swap output root must be isolated from the finished Split/Isolate run")
    lab_dirs = [run_root / "experiments" / group / "attempt-001"
                for group in ("DWI_Split_Insert", "DWI_Split_Swap")]
    if len(set(lab_dirs)) != 2 or any(run_root not in path.parents for path in lab_dirs):
        raise ValueError("Insert and Swap must use separate LAB_DIRs below the new run root")
    raw_dir = Path(config["assets"]["raw_supervision_dir"]).expanduser().resolve()
    pair_dir = Path(config["paired_training"]["cache_dir"]).expanduser().resolve()
    cache_dir = Path(config["empty_insert"]["cache_dir"]).expanduser()
    if not cache_dir.is_absolute():
        cache_dir = ROOT / cache_dir
    cache_dir = cache_dir.resolve()
    raw_manifest_path, pair_manifest_path = raw_dir / "manifest.json", pair_dir / "manifest.json"
    for path in (raw_manifest_path, pair_manifest_path):
        if path.is_symlink() or not path.is_file():
            raise FileNotFoundError(f"Raw/P cache manifest is missing or unsafe: {path}")
    pair_manifest = json.loads(pair_manifest_path.read_text(encoding="utf-8"))
    if (pair_manifest.get("schema") != PAIR_CACHE_SCHEMA or pair_manifest.get("status") != "ready" or
            pair_manifest.get("gt_used") is not False or
            int(pair_manifest.get("high_case_count", -1)) != 59 or
            pair_manifest.get("split_sha256") != sha256(Path(config["data"]["split_json"]))):
        raise ValueError("Immutable P donor cache failed identity or label-free checks")
    pair_diagnostics = json.loads((pair_dir / "diagnostics.json").read_text(encoding="utf-8"))
    donor_cases = {row["case_id"] for row in pair_diagnostics.get("raw_core_scores", [])}
    if int(pair_diagnostics.get("usable_regions", -1)) != 24 or len(donor_cases) != 23:
        raise ValueError("P donor pool does not contain the required 23 cases/24 regions")
    route_path = raw_dir / "case_route.csv"
    with route_path.open("r", newline="", encoding="utf-8") as stream:
        route_rows = list(csv.DictReader(stream))
    empty_cases = {row["case_id"] for row in route_rows
                   if row.get("split") == "train" and int(row.get("empty_prediction", "-1")) == 1}
    if len(empty_cases) != 20:
        raise ValueError(f"Raw Train101 must contain exactly 20 empty main-prompt predictions; got {len(empty_cases)}")
    cache = EmptyInsertCache(cache_dir, pair_manifest_sha256=sha256(pair_manifest_path),
                             source_model_identity=str(pair_manifest["source_model_identity"]),
                             split_sha256=sha256(Path(config["data"]["split_json"])),
                             prompts=list(config["prompts"]["hcc"]), expected_empty_cases=empty_cases)
    if cache.legal_pair_count <= 0:
        raise ValueError("No legal synthetic pair exists; skip both repeat-training jobs")
    legal_cases, donor_cases_used, donor_samples_used = set(), set(), set()
    for case_id in sorted(empty_cases):
        sample = cache.sample(case_id)
        if sample is None:
            continue
        legal_cases.add(case_id)
        donor_cases_used.add(sample.metadata["donor_case_id"])
        donor_samples_used.add((sample.metadata["donor_case_id"], int(sample.metadata["donor_sample_id"])))
        if not (0 in sample.prompt_indices and sample.alpha in (0.25, 0.5, 0.75)):
            raise ValueError(f"Invalid cached primary prompt or weak strength for {case_id}")
    history_path = (run_root.parent / "voxtell_dwi_dual_lora_20261227" / "experiments" /
                    "DWI_P_Split" / "attempt-001" / "training.jsonl")
    if history_path.is_symlink() or not history_path.is_file():
        raise FileNotFoundError(f"Historical Split sampling sequence is missing or unsafe: {history_path}")
    history_rows = [json.loads(line) for line in history_path.read_text(encoding="utf-8").splitlines()
                    if line.strip()]
    first_300 = [row for row in history_rows if 1 <= int(row.get("step", 0)) <= 300]
    if len(first_300) != 300 or {int(row["step"]) for row in first_300} != set(range(1, 301)):
        raise ValueError("Historical Split log does not contain one row for every step 1 through 300")
    paired_history_steps = [int(row["step"]) for row in first_300
                            if str(row.get("case_id", "")) in legal_cases]
    manifest = json.loads((cache_dir / "manifest.json").read_text(encoding="utf-8"))
    diagnostics = json.loads((cache_dir / "diagnostics.json").read_text(encoding="utf-8"))
    expected_builder_hashes = {
        "scripts/voxtell_dual/dwi_empty_insert_assets.py": sha256(
            ROOT / "scripts/voxtell_dual/dwi_empty_insert_assets.py"),
        "src/cue_sfda/engine/empty_insert_training.py": sha256(
            ROOT / "src/cue_sfda/engine/empty_insert_training.py"),
    }
    raw_view_manifest = Path(config["assets"]["raw_train_manifest"]).expanduser().resolve()
    if (manifest.get("source") != "raw" or manifest.get("task") != "hcc" or
            manifest.get("builder_code_hashes") != expected_builder_hashes or
            manifest.get("raw_supervision_manifest_sha256") != sha256(raw_manifest_path) or
            manifest.get("raw_view_manifest_sha256") != sha256(raw_view_manifest) or
            manifest.get("raw_route_sha256") != sha256(route_path) or
            manifest.get("geometry_contract", {}).get("patch_size") != list(config["data"]["patch_size"]) or
            float(manifest.get("geometry_contract", {}).get("tile_step_size", -1)) !=
            float(config["data"]["tile_step_size"]) or
            manifest.get("geometry_contract", {}).get("window_padding_preserved") is not True):
        raise ValueError("Supplement raw assets, geometry, or builder version differ from this checkout")
    if (manifest.get("gt_used") is not False or diagnostics.get("gt_used") is not False or
            manifest.get("diagnostics_sha256") != sha256(cache_dir / "diagnostics.json") or
            len(manifest.get("cases", {})) != 20):
        raise ValueError("Supplement label-free/diagnostic hashes or case coverage failed")
    free_bytes = shutil.disk_usage(run_root.parent if run_root.parent.exists() else ROOT).free
    required_bytes = int(float(min_free_gib) * 1024**3)
    if free_bytes < required_bytes:
        raise OSError(f"Less than {min_free_gib:.1f} GiB free before two isolated runs: {free_bytes}")
    result = {
        "status": "passed", "config": str(config_path), "run_root": str(run_root),
        "groups": ["DWI_Split_Insert", "DWI_Split_Swap"],
        "lab_dirs": {group: str(path) for group, path in zip(("DWI_Split_Insert", "DWI_Split_Swap"), lab_dirs, strict=True)},
        "split_sha256": sha256(Path(config["data"]["split_json"])),
        "pair_manifest_sha256": sha256(pair_manifest_path),
        "empty_insert_manifest_sha256": cache.asset_hash,
        "train_cases": 101, "validation_cases": 44,
        "raw_empty_train_cases": 20, "legal_pairs": len(legal_cases),
        "legal_pair_coverage": len(legal_cases) / 20,
        "donor_source_cases_regions": [23, 24],
        "donor_used_cases_samples": [len(donor_cases_used), len(donor_samples_used)],
        "historical_split_first_300": {
            "training_log": str(history_path),
            "steps_checked": len(first_300),
            "cached_pair_cases": sorted(legal_cases),
            "expected_insert_auxiliary_updates_per_group": len(paired_history_steps),
            "trigger_steps": paired_history_steps,
        },
        "gt_accessed": False, "gpu_model_forward_run": False,
        "free_bytes": free_bytes, "minimum_free_bytes": required_bytes,
        "placebo_checks": manifest.get("summary", {}).get("placebo_checks", 0),
        "placebo_pass_fraction": manifest.get("summary", {}).get("placebo_pass_fraction"),
    }
    output = run_root / "preflight/dwi_empty_insert_preflight.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + f".{os.getpid()}.writing")
    temporary.write_text(json.dumps(result, sort_keys=True, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temporary, output)
    result["result_path"] = str(output)
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "configs/voxtell_dual/dwi_empty_insert.yaml")
    parser.add_argument("--min-free-gib", type=float, default=40.0)
    args = parser.parse_args()
    result = preflight(args.config, min_free_gib=args.min_free_gib)
    print(json.dumps(result, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
