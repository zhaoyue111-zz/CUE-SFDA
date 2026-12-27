#!/usr/bin/env python3
"""Validate the immutable VoxTell MLMP inputs before the persistent queue starts."""
from __future__ import annotations

import hashlib
import importlib
import json
import argparse
import subprocess
import shutil
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "configs/voxtell_dual/base.yaml")
    parser.add_argument("--gpu0", type=int, default=0)
    parser.add_argument("--gpu1", type=int, default=1)
    args = parser.parse_args()
    config_path = args.config.resolve()
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    data, model, assets = config["data"], config["model"], config["assets"]
    failures: list[str] = []
    checks: dict[str, object] = {"config": str(config_path), "root": str(ROOT)}
    selected_gpus = sorted({int(args.gpu0), int(args.gpu1)})
    try:
        listing = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,uuid,name,memory.used,memory.total",
             "--format=csv,noheader,nounits"], check=True, capture_output=True, text=True,
        ).stdout
        gpu_by_index = {}
        for line in listing.splitlines():
            index, uuid, name, used, total = [part.strip() for part in line.split(",", 4)]
            gpu_by_index[int(index)] = {"uuid": uuid, "name": name,
                                        "memory_used_mib": int(used), "memory_total_mib": int(total)}
        missing_gpu_ids = [gpu for gpu in selected_gpus if gpu not in gpu_by_index]
        if missing_gpu_ids:
            failures.append(f"Requested physical GPU IDs are unavailable: {missing_gpu_ids}")
        app_result = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,process_name,used_memory",
             "--format=csv,noheader,nounits"], capture_output=True, text=True,
        )
        active = []
        selected_uuids = {gpu_by_index[gpu]["uuid"] for gpu in selected_gpus if gpu in gpu_by_index}
        for line in app_result.stdout.splitlines():
            columns = [part.strip() for part in line.split(",", 3)]
            if columns and columns[0] in selected_uuids:
                active.append(line.strip())
        if active:
            failures.append("Requested physical GPUs already have compute processes: " + "; ".join(active))
        checks["selected_physical_gpus"] = {str(gpu): gpu_by_index.get(gpu) for gpu in selected_gpus}
        checks["selected_gpu_compute_processes"] = active
    except (OSError, subprocess.CalledProcessError, ValueError) as exc:
        failures.append(f"Cannot verify physical GPU map and occupancy with nvidia-smi: {exc}")

    from cue_sfda.data import load_split

    images = Path(data["image_dir"]).resolve()
    split_path = Path(data["split_json"]).resolve()
    tumor_gt = Path(data["tumor_gt_dir"]).resolve()
    liver_gt = Path(data["liver_gt_dir"]).resolve()
    if not images.is_dir():
        failures.append(f"Missing DWI image directory: {images}")
    if not split_path.is_file():
        failures.append(f"Missing split file: {split_path}")
    if not tumor_gt.is_dir() or tumor_gt.name != "labels":
        failures.append(f"Tumor GT must be the DWI/labels directory: {tumor_gt}")
    if not liver_gt.is_dir() or liver_gt.name != "liver":
        failures.append(f"Independent liver GT must be DWI/liver: {liver_gt}")
    if not failures:
        train, validation = load_split(str(images), str(split_path))
        if (len(train), len(validation)) != (101, 44):
            failures.append(f"Expected Train101/Validation44, got {len(train)}/{len(validation)}")
        if len({case.name for case in [*train, *validation]}) != 145:
            failures.append("Split contains duplicate case identifiers")
        missing_images = [c.name for c in [*train, *validation] if not (images / c.name).is_file()]
        missing_tumor = [c.name for c in validation if not (tumor_gt / c.name).is_file()]
        missing_liver = [c.name for c in validation if not (liver_gt / c.name).is_file()]
        if missing_images:
            failures.append(f"Missing DWI image cases: {missing_images[:8]}")
        if missing_tumor:
            failures.append(f"Missing Validation44 tumor GT cases: {missing_tumor[:8]}")
        if missing_liver:
            failures.append(f"Missing Validation44 liver GT cases: {missing_liver[:8]}")
        checks.update(
            train_cases=len(train),
            validation_cases=len(validation),
            split_sha256=sha256(split_path),
            tumor_gt=str(tumor_gt),
            liver_gt=str(liver_gt),
            validation_gt_files_checked=len(validation),
            train_gt_files_opened=0,
        )

    model_root = Path(model["voxtell_root"]).resolve()
    model_dir = Path(model["model_dir"]).resolve()
    raw_weight = model_dir / "checkpoint_final.pth"
    plans = model_dir / "plans.json"
    text_dir = Path(model["text_encoder"]).resolve()
    for path, description in ((model_root / "voxtell/model/voxtell_model.py", "VoxTell source"),
                              (model_root / "voxtell/model/transformer.py", "VoxTell transformer"),
                              (raw_weight, "raw VoxTell weights"),
                              (plans, "VoxTell plans"),
                              (text_dir / "config.json", "Qwen text model config")):
        if not path.is_file():
            failures.append(f"Missing {description}: {path}")
    if raw_weight.is_file():
        checks["raw_weight_sha256"] = sha256(raw_weight)
        checks["raw_weight_bytes"] = raw_weight.stat().st_size
    if not failures:
        from cue_sfda.modeling.voxtell import _add_voxtell_path

        _add_voxtell_path(model_root)
        voxtell_model = importlib.import_module("voxtell.model.voxtell_model")
        transformer = importlib.import_module("voxtell.model.transformer")
        checks["voxtell_model_module"] = str(Path(voxtell_model.__file__).resolve())
        checks["transformer_module"] = str(Path(transformer.__file__).resolve())
        checks["voxtell_source_sha256"] = sha256(Path(voxtell_model.__file__).resolve())
        checks["transformer_source_sha256"] = sha256(Path(transformer.__file__).resolve())

    raw_cache = Path(assets["raw_train_views"]).resolve()
    raw_manifest = Path(assets["raw_train_manifest"]).resolve()
    if not raw_cache.is_dir() or not raw_manifest.is_file():
        failures.append(f"Missing reusable raw Train101 view cache or manifest: {raw_cache}")
    elif not failures:
        train, _ = load_split(str(images), str(split_path))
        expected = {case.name.removesuffix(".nii.gz") for case in train}
        files = {path.stem: path for path in raw_cache.glob("*.npz")}
        if set(files) != expected:
            failures.append(
                f"Raw view cache must cover exactly Train101; found {len(files)}, expected {len(expected)}"
            )
        checkpoint_stat = raw_weight.stat()
        prompts = list(config["prompts"]["hcc"])
        for case_id in sorted(expected.intersection(files)):
            import numpy as np

            path = files[case_id]
            try:
                with np.load(path, allow_pickle=False) as archive:
                    metadata = json.loads(str(archive["metadata"].item()))
                    original = archive["original"]
                    image_views = archive["image_views"]
                    prompt_views = archive["prompt_views"]
                recorded = metadata.get("model_checkpoint")
                identity_ok = (
                    isinstance(recorded, dict)
                    and Path(recorded.get("path", "")).resolve() == raw_weight.resolve()
                    and int(recorded.get("size", -1)) == checkpoint_stat.st_size
                    and int(recorded.get("mtime_ns", -1)) == checkpoint_stat.st_mtime_ns
                )
                geometry_ok = (
                    metadata.get("case_id") in {case_id, case_id + ".nii.gz"}
                    and tuple(original.shape[-3:]) == tuple(metadata["roi_shape"])
                    and tuple(image_views.shape) == (10, *tuple(metadata["roi_shape"]))
                    and tuple(prompt_views.shape) == (4, *tuple(metadata["roi_shape"]))
                    and tuple(metadata.get("patch_size", [192, 192, 192])) == (192, 192, 192)
                    and len(metadata.get("padded_shape", ())) == 3
                    and metadata.get("prompts") == prompts
                )
                if not identity_ok:
                    failures.append(f"Raw view base model identity mismatch: {case_id}")
                if not geometry_ok:
                    failures.append(f"Raw view prompt or geometry contract mismatch: {case_id}")
            except Exception as exc:
                failures.append(f"Cannot validate raw view cache {path}: {type(exc).__name__}: {exc}")
        checks["raw_view_cache_cases"] = len(files)
        checks["raw_view_cache_source"] = str(raw_cache)
        checks["raw_view_cache_reused_read_only"] = True
        checks["raw_view_manifest_sha256"] = sha256(raw_manifest)

    required_modules = (
        "torch", "numpy", "scipy", "nibabel", "yaml", "nnunetv2", "transformers",
        "einops", "dynamic_network_architectures", "positional_encodings",
    )
    module_versions: dict[str, str] = {}
    for name in required_modules:
        try:
            module = importlib.import_module(name)
            module_versions[name] = str(getattr(module, "__version__", "available"))
        except Exception as exc:
            failures.append(f"Python dependency {name} import failed: {type(exc).__name__}: {exc}")
    checks["dependencies"] = module_versions
    import torch

    checks["python"] = sys.executable
    checks["cuda_available"] = bool(torch.cuda.is_available())
    checks["visible_gpu_count"] = torch.cuda.device_count()
    checks["visible_gpus"] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    if not torch.cuda.is_available() or torch.cuda.device_count() < 1:
        failures.append("CUDA is unavailable to the selected Python environment")
    run_root = (ROOT / config["experiment"]["run_root"]).resolve()
    if shutil.disk_usage(ROOT).free < 40 * 1024**3:
        failures.append(f"Less than 40 GiB free under project filesystem: {shutil.disk_usage(ROOT).free}")
    if run_root.exists() and any(run_root.iterdir()):
        checks["new_run_root_already_has_content"] = True
    checks["run_root"] = str(run_root)
    checks["status"] = "blocked" if failures else "passed"
    checks["failures"] = failures
    print(json.dumps(checks, indent=2, sort_keys=True, allow_nan=False))
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
