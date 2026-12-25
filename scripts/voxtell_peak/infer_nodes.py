#!/usr/bin/env python3
"""Label-free full sliding-window native-node inference, resumable by case."""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from nnunetv2.inference.sliding_window_prediction import compute_gaussian

from cue_sfda.data import TargetVolumeStore, load_split
from cue_sfda.modeling.lora import load_lora_state_dict
from common import LAB, NODES, ROOT, atomic_json, atomic_npz, build_runtime, checkpoint_path
from common import gpu_memory, load_checkpoint_lora, load_config, sha256_file


@torch.inference_mode()
def infer_case_logits(runtime, store, case, config):
    step_size = float(config["evaluation"]["tile_step_size"])
    volume, slicers, geometry = store.sliding_window_with_geometry(case, step_size)
    amp = bool(config["model"].get("amp", True)) and runtime.device.type == "cuda"
    dtype = torch.float16 if amp else torch.float32
    patch_size = tuple(int(x) for x in config["data"]["patch_size"])
    gaussian = compute_gaussian(patch_size, sigma_scale=1 / 8, value_scaling_factor=10,
                                dtype=dtype, device=runtime.device)
    accum = torch.zeros(tuple(geometry["padded_shape"]), dtype=dtype, device=runtime.device)
    norm = torch.zeros_like(accum)
    runtime.model.clear_forward_context()
    for slicer in slicers:
        patch = store.extract_patch(volume, slicer).unsqueeze(0).to(runtime.device)
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
            logits = runtime.model(patch, runtime.embedding)
        accum[slicer] += logits[0, 0].to(dtype) * gaussian
        norm[slicer] += gaussian
    fused = (accum / norm.clamp_min(1e-6))[tuple(geometry["roi_slicer"])].float()
    values = fused.cpu().numpy().astype(np.float32, copy=False)
    runtime.model.clear_forward_context()
    return values, geometry, len(slicers)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--group", choices=("P3a", "C0", "C1", "C2"), required=True)
    parser.add_argument("--seed", type=int, choices=(42, 43), default=42)
    parser.add_argument("--gpu", type=int, required=True, help="physical id recorded in the manifest")
    parser.add_argument("--nodes", type=int, nargs="*", default=list(NODES))
    args = parser.parse_args()
    if args.seed == 43 and args.group != "C0":
        raise ValueError("Only the pre-registered C0/43 trajectory is allowed")
    if args.group == "P3a" and args.seed != 42:
        raise ValueError("Only the historical P3a/42 baseline checkpoint is registered")
    config = load_config()
    train, validation = load_split(config["data"]["image_dir"], config["data"]["split_json"])
    cases = sorted(validation, key=lambda case: case.name)
    if len(train) != 101 or len(cases) != 44 or set(x.name for x in train) & set(x.name for x in cases):
        raise ValueError("Expected disjoint Train101 and Validation44")
    out_root = LAB / args.group / f"seed{args.seed:02d}" / "native"
    nodes = [300] if args.group == "P3a" and args.nodes == list(NODES) else list(args.nodes)
    if args.group == "P3a" and nodes != [300]:
        raise ValueError("P3a baseline inference is only registered at step 300")
    lock_path = out_root / ".inference.lock"
    out_root.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        status = {"group": args.group, "seed": args.seed, "status": "running", "gpu": args.gpu,
                  "nodes": {}, "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        atomic_json(out_root / "status.json", status)
        runtime, _ = build_runtime(config, f"native_gpu{args.gpu}")
        store = TargetVolumeStore(tuple(config["data"]["patch_size"]), cache_size=1)
        run_contract = {
            "schema": "voxtell-peak-native-inference-v1", "group": args.group, "seed": args.seed,
            "physical_gpu": args.gpu, "image_dir": str(Path(config["data"]["image_dir"]).resolve()),
            "split_json_sha256": sha256_file(config["data"]["split_json"]),
            "cases": [case.name for case in cases], "patch_size": config["data"]["patch_size"],
            "tile_step_size": float(config["evaluation"]["tile_step_size"]),
            "prompt": "liver cancer", "threshold": 0.5, "label_free_inference": True,
            "amp": bool(config["model"].get("amp", True)),
            "code_sha256": {name: sha256_file(ROOT / name) for name in (
                "src/cue_sfda/modeling/voxtell.py", "src/cue_sfda/evaluation.py",
                "src/cue_sfda/data/volumes.py", "scripts/voxtell_peak/infer_nodes.py")},
        }
        for step in nodes:
            weight = checkpoint_path(args.group, args.seed, int(step))
            if not weight.is_file():
                raise FileNotFoundError(weight)
            state, payload = load_checkpoint_lora(weight)
            if int(payload["iteration"]) != int(step):
                raise ValueError(f"Checkpoint step mismatch: {weight}")
            weight_sha = sha256_file(weight)
            load_lora_state_dict(runtime.model, state)
            node_dir = out_root / f"step_{int(step):06d}"
            node_dir.mkdir(parents=True, exist_ok=True)
            contract = {**run_contract, "step": int(step), "checkpoint_path": str(weight),
                        "checkpoint_sha256": weight_sha}
            contract_path = node_dir / "contract.json"
            if contract_path.is_file() and json.loads(contract_path.read_text()) != contract:
                raise ValueError(f"Existing node contract differs, refusing resume: {contract_path}")
            if not contract_path.is_file():
                atomic_json(contract_path, contract)
            progress = {"group": args.group, "seed": args.seed, "step": int(step), "gpu": args.gpu,
                        "completed_cases": 0, "case_count": len(cases), "windows": 0,
                        "checkpoint_sha256": weight_sha}
            atomic_json(node_dir / "progress.json", progress)
            start_time = time.monotonic()
            for index, case in enumerate(cases, start=1):
                path = node_dir / f"{case.name.removesuffix('.nii.gz')}.npz"
                if path.is_file():
                    with np.load(path, allow_pickle=False) as archive:
                        old = json.loads(str(archive["metadata"].item()))
                    expected = {"case_id": case.name, "step": int(step), "group": args.group,
                                "seed": args.seed, "checkpoint_sha256": weight_sha}
                    if any(old.get(k) != v for k, v in expected.items()):
                        raise ValueError(f"Existing prediction belongs to another model: {path}")
                    progress["completed_cases"] = index
                    continue
                logits, geometry, windows = infer_case_logits(runtime, store, case, config)
                metadata = {"case_id": case.name, "step": int(step), "group": args.group, "seed": args.seed,
                            "checkpoint_path": str(weight), "checkpoint_sha256": weight_sha,
                            "roi_shape": list(geometry["roi_shape"]), "padded_shape": list(geometry["padded_shape"]),
                            "roi_slicer": [[int(x.start), int(x.stop)] for x in geometry["roi_slicer"]],
                            "spacing": list(geometry["spacing"]), "window_count": int(windows),
                            "logit_dtype": "float32", "label_read": False}
                atomic_npz(path, logits=logits, metadata=np.asarray(json.dumps(metadata, sort_keys=True)))
                progress.update({"completed_cases": index, "case_id": case.name, "windows": windows,
                                 "elapsed_seconds": time.monotonic() - start_time,
                                 "gpu_memory": gpu_memory()})
                atomic_json(node_dir / "progress.json", progress)
                print(json.dumps({"event": "case_complete", "group": args.group, "seed": args.seed,
                                  "step": int(step), "case": case.name, "case_index": index,
                                  "case_count": len(cases), "windows": windows,
                                  "elapsed_seconds": round(time.monotonic() - start_time, 2)}, sort_keys=True), flush=True)
            node_manifest = {**contract, "status": "complete", "case_count": len(cases),
                             "prediction_sha256": {path.stem: sha256_file(path) for path in sorted(node_dir.glob("*.npz"))},
                             "wall_seconds": time.monotonic() - start_time}
            atomic_json(node_dir / "sealed_predictions.json", node_manifest)
            status["nodes"][str(step)] = {"status": "complete", "case_count": len(cases),
                                          "checkpoint_sha256": weight_sha,
                                          "prediction_manifest_sha256": sha256_file(node_dir / "sealed_predictions.json")}
            atomic_json(out_root / "status.json", status)
            print(json.dumps({"event": "node_complete", "group": args.group, "seed": args.seed,
                              "step": int(step), "case_count": len(cases),
                              "wall_seconds": round(time.monotonic() - start_time, 2)}, sort_keys=True), flush=True)
        done = {"schema": "voxtell-peak-native-done-v1", "group": args.group, "seed": args.seed,
                "nodes": list(nodes), "case_count": len(cases), "status": "complete",
                "run_contract": run_contract,
                "node_manifests": {str(s): sha256_file(out_root / f"step_{int(s):06d}/sealed_predictions.json") for s in nodes}}
        atomic_json(out_root / "done.json", done)
        status.update({"status": "complete", "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
        atomic_json(out_root / "status.json", status)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
