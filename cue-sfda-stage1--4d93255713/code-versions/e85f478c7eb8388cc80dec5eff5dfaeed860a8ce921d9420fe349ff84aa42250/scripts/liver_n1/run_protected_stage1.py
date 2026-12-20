#!/usr/bin/env python3
"""Generate or run the fixed, validation-selected protected P3a ablations."""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from cue_sfda.utils import save_json  # noqa: E402


def variants(phase: str):
    if phase == "foreground":
        return [(f"fg{w:g}" + ("_unbalanced" if not balanced else ""), w, balanced, None)
                for w, balanced in [(0.5, True), (1.0, True), (2.0, True), (5.0, True), (1.0, False), (2.0, False)]]
    if phase == "volume":
        return [(f"vol_m{m:g}_w{w:g}", None, None, (m, w))
                for m in (0.05, 0.15, 0.30) for w in (0.1, 0.5, 1.0)]
    if phase == "background":
        return [(f"reliable_bg_w{w:g}", None, None, (w,)) for w in (0.1, 0.5, 1.0)]
    if phase == "spatial":
        return [(f"spatial_r{r:g}mm", None, None, (r,)) for r in (10.0, 20.0, 30.0)]
    raise ValueError(phase)


def build_config(base: dict, phase: str, name: str, fg_weight, balanced, parameters):
    cfg = json.loads(json.dumps(base))
    cfg.pop("_config_path", None)
    cfg.setdefault("liver_n1_protected", {}).update({
        "enabled": True,
        "phase": phase,
        "partition_csv": str(ROOT / "analysis/liver_n1/source_views/high_low_partition.csv"),
        "map_dir": str(ROOT / "analysis/liver_n1_protected/source_maps_v4"),
        "validation_high": 12,
        "validation_low": 8,
        "validation_seed": int(cfg["experiment"]["seed"]),
        "volume": {"margin": 0.15, "weight": 0.0, "minimum_source_voxels": 64},
        "reliable_background": {"weight": 0.0, "mode": "multiply selected reliable-background pixels within existing class-normalized BCE by (1 + weight); no additional loss term"},
        "spatial": {"radius_mm": 10.0, "weight": 0.0},
        "volume_approximation": "per-sliding-window-patch ratio; overlaps are not claimed to be a whole-volume integral",
        "selection_group": "internal_train_validation",
    })
    cfg["liver_n1_search"]["enabled"] = True
    cfg["liver_n1_search"]["stage"] = "protected_stage1"
    cfg["train"]["early_stopping_patience"] = 5
    if phase == "foreground":
        cfg["train"]["high_foreground_weight"] = float(fg_weight)
        cfg["train"]["balance_high_bce"] = bool(balanced)
    elif phase == "volume":
        margin, weight = parameters
        cfg["liver_n1_protected"]["volume"].update({"margin": margin, "weight": weight})
    elif phase == "background":
        cfg["liver_n1_protected"]["reliable_background"]["weight"] = parameters[0]
    elif phase == "spatial":
        radius = parameters[0]
        cfg["liver_n1_protected"]["spatial"].update({"radius_mm": radius, "weight": 0.1})
    output = ROOT / "outputs/liver_n1_protected" / phase / name
    cfg["experiment"]["output_dir"] = str(output)
    return cfg, output


def run_one(config_path: Path, output: Path, gpu: str, resume: bool):
    log = output / "run.log"
    summary_path = output / "training_summary.json"
    if summary_path.is_file() and not resume:
        print(f"[{output.name}] already complete; skipping (use --resume to continue)", flush=True)
        return str(output)
    output.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, str(ROOT / "scripts/liver_n1/stage1_train.py"),
               "--config", str(config_path), "--gpu-id", gpu, "--output-dir", str(output)]
    mode = "a" if resume else "w"
    child_env = os.environ.copy()
    # The lab environment exports INTEL, which conflicts with PyTorch's libgomp.
    child_env["MKL_THREADING_LAYER"] = "GNU"
    with log.open(mode, encoding="utf-8") as handle:
        proc = subprocess.Popen(command, cwd=ROOT, env=child_env, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True, bufsize=1)
        assert proc.stdout is not None
        for line in proc.stdout:
            handle.write(line)
            handle.flush()
            print(f"[{output.name}] {line}", end="", flush=True)
        return_code = proc.wait()
    if return_code:
        raise RuntimeError(f"{output.name} failed (exit={return_code}), log={log}")
    return str(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("foreground", "volume", "background", "spatial"), required=True)
    parser.add_argument("--base-config", type=Path, default=ROOT / "outputs/liver_n1/best/stage1_best.yaml")
    parser.add_argument("--config-dir", type=Path, default=ROOT / "configs/liver_n1/protected_generated")
    parser.add_argument("--gpus", default="0,1")
    parser.add_argument("--execute", action="store_true", help="actually launch the configured GPU jobs")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    base_path = args.base_config.expanduser().resolve()
    if not base_path.is_file():
        raise FileNotFoundError(f"Base configuration not found: {base_path}")
    base = yaml.safe_load(base_path.read_text(encoding="utf-8"))
    configs = []
    args.config_dir.mkdir(parents=True, exist_ok=True)
    for item in variants(args.phase):
        name, fg_weight, balanced, parameters = item
        cfg, output = build_config(base, args.phase, name, fg_weight, balanced, parameters)
        path = args.config_dir / f"{args.phase}_{name}.yaml"
        path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
        configs.append((path, output))
        print(f"{name}: {path} -> {output}")
    if not args.execute:
        return
    if args.phase in {"background", "spatial"}:
        manifest = ROOT / "analysis/liver_n1_protected/source_maps_v4/manifest.json"
        if not manifest.is_file() or json.loads(manifest.read_text()).get("status") != "complete":
            raise RuntimeError(f"Protected source maps are not complete: {manifest}")
    gpus = [value.strip() for value in args.gpus.split(",") if value.strip()]
    if not gpus:
        raise ValueError("--gpus must contain at least one device")
    tasks = [(path, output, gpus[index % len(gpus)], args.resume) for index, (path, output) in enumerate(configs)]
    failures = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(gpus)) as pool:
        futures = {pool.submit(run_one, *task): task[1] for task in tasks}
        for future in concurrent.futures.as_completed(futures):
            try:
                print(f"completed {future.result()}", flush=True)
            except Exception as exc:
                failures.append(str(exc))
                print(f"FAILED {exc}", flush=True)
    status_path = ROOT / "outputs/liver_n1_protected" / args.phase / "queue_status.json"
    save_json({"phase": args.phase, "status": "failed" if failures else "complete",
               "failures": failures, "configs": [str(path) for path, _ in configs]}, status_path)
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
