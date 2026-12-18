#!/usr/bin/env python3
"""Cache one label-free, four-prompt anchor patch per high-quality case."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import torch

from cue_sfda.config import load_config
from cue_sfda.data import TargetVolumeStore, load_split
from cue_sfda.engine.p3a_stage2 import PROMPTS
from cue_sfda.modeling import build_runtime, load_prompt_embedding
from cue_sfda.modeling.lora import load_lora_state_dict


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gpu-id", type=int, required=True)
    args = parser.parse_args()
    cfg = load_config(args.config)
    cfg["experiment"]["gpu_id"] = args.gpu_id
    if list(cfg["p3a_stage2"]["prompts"]) != PROMPTS:
        raise ValueError("Anchor prompts differ from the fixed C2 prompts")
    train, _ = load_split(cfg["data"]["image_dir"], cfg["data"]["split_json"])
    cases = {case.name: case for case in train}
    with Path(cfg["liver_quality_sampling"]["quality_route_csv"]).open(newline="", encoding="utf-8") as stream:
        high_names = [row["case_id"] for row in csv.DictReader(stream)
                      if row["assigned_branch"] == "high"]
    if len(high_names) != 59 or not set(high_names).issubset(cases):
        raise ValueError("Anchor route must contain 59 Train101 high-quality cases")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    source_sha = sha256(args.checkpoint)
    manifest_path = output / "manifest.json"
    if manifest_path.exists():
        previous = json.loads(manifest_path.read_text())
        if previous["checkpoint_sha256"] != source_sha or previous["prompts"] != PROMPTS:
            raise ValueError("Anchor cache is bound to another checkpoint or prompt order")
    device = torch.device(f"cuda:{args.gpu_id}")
    prompt_cache = args.config.resolve().parent / "raw_views/prompt_cache_fp16"
    embeddings = [load_prompt_embedding(cfg, prompt, prompt_cache, device) for prompt in PROMPTS]
    runtime = build_runtime(cfg, prompt_cache)
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    load_lora_state_dict(runtime.model, state["student_lora_state"])
    runtime.model.eval()
    store = TargetVolumeStore(runtime.patch_size, cache_size=1)
    rows = []
    with torch.inference_mode():
        for name in high_names:
            case = cases[name]
            volume, windows, geometry = store.sliding_window_with_geometry(case, cfg["train"]["tile_step_size"])
            valid_volume = np.zeros(tuple(geometry["padded_shape"]), dtype=bool)
            valid_volume[tuple(geometry["roi_slicer"])] = True
            for patch_index, window in enumerate(windows):
                image = store.extract_patch(volume, window)[None].to(runtime.device)
                valid_patch = valid_volume[window]
                with torch.autocast("cuda", enabled=runtime.device.type == "cuda"):
                    probability = sum(
                        torch.sigmoid(runtime.model(image, embedding).float())
                        for embedding in embeddings
                    ).div(4)[0, 0]
                probability_array = probability.cpu().numpy()
                if int(((probability_array >= 0.5) & valid_patch).sum()) < 8:
                    continue
                filename = f"{name.removesuffix('.nii.gz')}.npz"
                path = output / filename
                if not path.exists():
                    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
                    try:
                        with temporary.open("wb") as stream:
                            np.savez_compressed(stream, probability=probability_array.astype(np.float16),
                                                valid=valid_patch, checkpoint_sha256=np.asarray(source_sha),
                                                case_id=np.asarray(name), patch_index=np.asarray(patch_index))
                        temporary.replace(path)
                    finally:
                        temporary.unlink(missing_ok=True)
                else:
                    with np.load(path, allow_pickle=False) as cached:
                        if (str(cached["checkpoint_sha256"].item()) != source_sha or
                                str(cached["case_id"].item()) != name or
                                int(cached["patch_index"].item()) != patch_index):
                            raise ValueError(f"Existing anchor cache belongs to another target: {path}")
                rows.append({"case_id": name, "patch_index": patch_index,
                             "file": filename, "sha256": sha256(path)})
                break
    if not rows:
        raise RuntimeError("No nonempty high-quality anchor patches were found")
    manifest = {"checkpoint": str(args.checkpoint.resolve()), "checkpoint_sha256": source_sha,
                "prompts": PROMPTS, "rows": rows, "split_sha256": sha256(Path(cfg["data"]["split_json"])),
                "gt_used": False}
    temporary = manifest_path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    temporary.replace(manifest_path)
    print(f"Cached {len(rows)} anchors at {output}")


if __name__ == "__main__":
    main()
