from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parents[2]
LAB = ROOT / "outputs/voxtell_peak_20261222"
BACKUP = Path("/home/ubuntu/zy/pythoncode/sfda/backup/CUE-SFDA-Stage1").resolve()
HISTORY = BACKUP / "outputs/101_44_fair_rerun"
V_OLD = ROOT / "outputs/voxtell_mlmp_20261221"
CONFIG_PATH = ROOT / "configs/voxtell_peak/experiment.json"
GROUPS = {
    "C0": "C0_N1_PE_REPRO",
    "C1": "C1_NEW_PIXEL_N1",
    "C2": "C2_NEW_PIXEL_IMAGE_N1",
    "P3a": "P3a",
}
NODES = tuple(range(300, 601, 30))


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path: str | Path, data: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f"{path.name}.{os.getpid()}.writing")
    with temp.open("w", encoding="utf-8") as stream:
        json.dump(data, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temp, path)


def atomic_npz(path: str | Path, **arrays: Any) -> None:
    import numpy as np

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f"{path.name}.{os.getpid()}.writing")
    with temp.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
        stream.flush()
        os.fsync(stream.fileno())
    with np.load(temp, allow_pickle=False) as check:
        if set(arrays) - set(check.files):
            raise IOError(f"Incomplete npz write: {temp}")
    os.replace(temp, path)


def read_json(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_config() -> dict[str, Any]:
    cfg = read_json(CONFIG_PATH)
    cfg["experiment"]["gpu_id"] = 0  # CUDA_VISIBLE_DEVICES selects the physical card.
    cfg["model"]["prompt"] = "liver cancer"
    cfg["model"]["lora_rank"] = int(cfg["model"]["rank"])
    cfg["model"]["lora_alpha"] = float(cfg["model"]["alpha"])
    cfg["model"]["lora_dropout"] = float(cfg["model"]["dropout"])
    cfg["model"]["lora_linear_targets"] = ["text_projection", "final_mask_projection"]
    return cfg


def checkpoint_path(group: str, seed: int, step: int) -> Path:
    if group not in GROUPS:
        raise ValueError(f"Unknown group: {group}")
    if group == "P3a" and seed == 42 and step == 300:
        return BACKUP / "outputs/ema_self_training/P3a/checkpoints/iteration_000300.pt"
    if seed == 42:
        return HISTORY / GROUPS[group] / "checkpoints" / f"iteration_{step:06d}.pt"
    if group == "C0" and seed == 43:
        return LAB / "C0/seed43/train/checkpoints" / f"iteration_{step:06d}.pt"
    raise ValueError(f"No authorized checkpoint mapping for {group}/seed{seed}")


def load_checkpoint_lora(path: Path) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    required = {"iteration", "student_lora_state"}
    if not required.issubset(payload):
        raise ValueError(f"Invalid Stage 2 checkpoint {path}; missing {sorted(required-set(payload))}")
    return payload["student_lora_state"], payload


def build_runtime(config: dict[str, Any], gpu_cache_name: str):
    from cue_sfda.modeling import build_runtime as _build_runtime

    cache = LAB / "prompt_cache" / gpu_cache_name
    cache.mkdir(parents=True, exist_ok=True)
    source_cache = V_OLD / "B0/prompt_cache"
    expected = (
        "liver_cancer_aef3cc625786e0ac.pt",
        "liver_tumor_629b584842cad76a.pt",
        "HCC_009b761c485ca4af.pt",
        "hepatocellular_carcinoma_e381770ee23c4302.pt",
    )
    for name in expected:
        source = source_cache / name
        target = cache / name
        if not source.is_file():
            raise FileNotFoundError(f"Verified prompt cache missing: {source}")
        if not target.exists():
            temp = target.with_name(f"{target.name}.{os.getpid()}.writing")
            import shutil
            shutil.copy2(source, temp)
            os.replace(temp, target)
    config = json.loads(json.dumps(config))
    config["experiment"]["output_dir"] = str(cache)
    runtime = _build_runtime(config, cache)
    runtime.model.eval()
    for parameter in runtime.model.parameters():
        parameter.requires_grad_(False)
    return runtime, cache


def gpu_memory() -> dict[str, int]:
    if not torch.cuda.is_available():
        return {"allocated_bytes": 0, "reserved_bytes": 0, "peak_allocated_bytes": 0}
    return {
        "allocated_bytes": int(torch.cuda.memory_allocated()),
        "reserved_bytes": int(torch.cuda.memory_reserved()),
        "peak_allocated_bytes": int(torch.cuda.max_memory_allocated()),
    }
