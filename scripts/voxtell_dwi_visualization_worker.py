#!/usr/bin/env python3
"""Selected-case replay using the source snapshot bound to a frozen checkpoint."""
from __future__ import annotations

import argparse
import importlib
import json
import sys
import types
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--route", required=True)
    parser.add_argument("--cases", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--gpu", type=int, required=True)
    args = parser.parse_args()

    import torch
    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    snapshot = Path(config["source_snapshot_dir"]).resolve() / "source"
    if not (snapshot / "src/cue_sfda").is_dir():
        raise FileNotFoundError(f"Checkpoint source snapshot is unavailable: {snapshot}")
    sys.path.insert(0, str(snapshot))
    sys.path.insert(0, str(snapshot / "src"))
    sys.path.insert(0, str(snapshot / "scripts/voxtell_dual"))
    current_src = Path(__file__).resolve().parents[1] / "src"
    sys.path.append(str(current_src))
    import cue_sfda
    current_package = current_src / "cue_sfda"
    snapshot_package = snapshot / "src/cue_sfda"
    cue_sfda.__path__.insert(0, str(snapshot_package))
    # Historical snapshots store source files but omit package initializers.
    # Give each source package an ordered namespace path: historical files win,
    # while absent optional modules fall back to the current workspace.
    for sub in ("engine", "method", "modeling", "benchmark"):
        package = types.ModuleType(f"cue_sfda.{sub}")
        package.__path__ = [str(snapshot_package / sub), str(current_package / sub)]
        sys.modules[f"cue_sfda.{sub}"] = package
        setattr(cue_sfda, sub, package)
    voxtell = importlib.import_module("cue_sfda.modeling.voxtell")
    cue_sfda.modeling.build_runtime = voxtell.build_runtime
    cue_sfda.modeling.load_prompt_embedding = voxtell.load_prompt_embedding
    from scripts.voxtell_single_dice.dispatch import _install_data_compat
    _install_data_compat()

    from cue_sfda.dataset_io import load_split
    from cue_sfda.evaluation import predict_volume
    from cue_sfda.modeling import build_runtime, load_prompt_embedding
    from cue_sfda.modeling.lora import load_lora_state_dict, load_trainable_parameter_state_dict
    from nnunetv2.imageio.nibabel_reader_writer import NibabelIOWithReorient
    from nnunetv2.preprocessing.normalization.default_normalization_schemes import ZScoreNormalization
    from train_group import read_route, select_parameters

    checkpoint_path = Path(args.checkpoint).resolve()
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if (payload.get("kind") != "best_inference_checkpoint" or
            payload.get("config_hash") != config.get("config_hash") or
            payload.get("asset_hash") != config.get("asset_hash")):
        raise ValueError("Frozen checkpoint identity does not match its resolved config")
    torch.cuda.set_device(args.gpu)
    config.setdefault("experiment", {})["gpu_id"] = args.gpu
    prompt_cache = Path(args.output).resolve().parent / f"prompt_cache_{args.gpu}"
    prompt_cache.mkdir(parents=True, exist_ok=True)
    prompt = str(config["model"]["prompt"])
    device = torch.device(f"cuda:{args.gpu}")
    load_prompt_embedding(config, prompt, prompt_cache, device)
    runtime = build_runtime(config, prompt_cache)
    group = str(config["group"])
    runtime._rank = int(config["model"].get("rank", config["model"].get("lora_rank", 8)))
    runtime._alpha = float(config["model"].get("alpha", config["model"].get("lora_alpha", 16)))
    select_parameters(runtime, group)
    load_lora_state_dict(runtime.model, payload["student_lora_state"])
    load_trainable_parameter_state_dict(runtime.model, payload.get("student_trainable_state", {}))
    runtime.model.eval()

    train_cases, validation_cases = load_split(
        config["data"]["image_dir"], config["data"]["split_json"]
    )
    requested = json.loads(Path(args.cases).read_text(encoding="utf-8"))
    wanted = {str(row["case"]): str(row["alias"]) for row in requested}
    selected = [case for case in validation_cases if case.name in wanted]
    if len(selected) != len(wanted):
        raise ValueError("Selected cases do not match the checkpoint Validation44 split")
    route = {}
    if group in {"DWI_P_Split", "DWI_P_Isolate"}:
        from cue_sfda.modeling.lora import configure_lora_route, dual_lora_route_for_case
        route, _ = read_route(Path(args.route), train_cases)
    else:
        configure_lora_route = dual_lora_route_for_case = None
    reader = NibabelIOWithReorient()
    normalizer = ZScoreNormalization(intensityproperties={})
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    threshold = float(config["evaluation"]["threshold"])
    for case in selected:
        if route:
            branch = route.get(case.name)
            if branch not in {"high", "low"}:
                raise ValueError("Frozen P-Split route is missing a selected Validation44 case")
            enabled, trainable = dual_lora_route_for_case(group, branch)
            configure_lora_route(runtime.model, enabled=enabled, trainable=trainable)
        image, props = reader.read_images([str(case.image_path)])
        probability = predict_volume(
            runtime, image, normalizer, config, case=case,
            spacing_mm=tuple(float(v) for v in props.get("spacing", ())),
        )
        npy = output / f"{wanted[case.name]}.npy"
        import numpy as np
        np.save(npy, (probability >= threshold).astype(np.uint8), allow_pickle=False)
        print(f"replayed {wanted[case.name]}", flush=True)


if __name__ == "__main__":
    main()
