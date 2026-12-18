#!/usr/bin/env python3
"""Train one isolated reconstructed C2 or anchor replay arm."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch
import yaml

from cue_sfda.config import load_config
from cue_sfda.data import load_split
from cue_sfda.engine.p3a_stage2 import PROMPTS, run_p3a_stage2
from cue_sfda.engine.p3a_refreshed_supervision import validate_refreshed_cache_binding
from cue_sfda.modeling import build_runtime, load_prompt_embedding
from cue_sfda.utils import configure_logging, seed_everything


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--gpu-id", type=int, required=True)
    parser.add_argument("--end-iteration", type=int)
    args = parser.parse_args()
    cfg = load_config(args.config)
    cfg["experiment"]["gpu_id"] = args.gpu_id
    if args.end_iteration is not None:
        cfg["p3a_stage2"]["total_global_iteration"] = args.end_iteration
    if not cfg["p3a_stage2"].get("reconstructed_c2") or cfg["p3a_stage2"]["prompts"] != PROMPTS:
        raise ValueError("This entry requires the fixed reconstructed four-prompt C2 config")
    train, validation = load_split(cfg["data"]["image_dir"], cfg["data"]["split_json"])
    if len(train) != 101 or len(validation) != 44:
        raise ValueError("Expected Train101/Test44")
    stage = cfg["p3a_stage2"]
    output = Path(cfg["experiment"]["output_dir"]).resolve()
    source = Path(stage["base_checkpoint"])
    views = Path(stage["refreshed_view_cache_dir"])
    candidates = Path(stage["refreshed_candidate_dir"])
    source_sha = sha256(source)
    view_manifest = json.loads((views / "manifest.json").read_text())
    candidate_manifest = json.loads((candidates / "manifest.json").read_text())
    validate_refreshed_cache_binding(source_sha, candidate_manifest, view_manifest,
                                     [case.name for case in train])
    if float(stage.get("anchor_weight", 0.0)) > 0:
        anchor_manifest = json.loads((Path(stage["anchor_cache_dir"]) / "manifest.json").read_text())
        anchor_teacher = Path(anchor_manifest["checkpoint"])
        expected_anchor = output.parent / "b0/checkpoints/best.pt"
        if (anchor_teacher.resolve() != expected_anchor.resolve() or
                anchor_manifest["checkpoint_sha256"] != sha256(anchor_teacher) or
                anchor_manifest["checkpoint_sha256"] != sha256(expected_anchor)):
            raise ValueError("Anchor cache is not bound to the current B0 best checkpoint")
    output.mkdir(parents=True, exist_ok=True)
    metadata_path = output / "job_metadata.json"
    metadata = {"project": "cue-sfda-dwi-liver-cancer", "experiment_id": output.name,
                "git_sha": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                "split_sha256": sha256(Path(cfg["data"]["split_json"])),
                "voxtell_checkpoint": str(Path(cfg["model"]["model_dir"]) / "checkpoint_final.pth"),
                "voxtell_sha256": sha256(Path(cfg["model"]["model_dir"]) / "checkpoint_final.pth"),
                "p3a_checkpoint_sha256": source_sha, "candidate_fingerprint": candidate_manifest["fingerprint"],
                "quality_route_sha256": sha256(Path(cfg["liver_quality_sampling"]["quality_route_csv"])),
                "validation_quality_sha256": sha256(Path(stage["validation_quality_csv"])),
                "seed": 42, "prompts": PROMPTS, "selection_set": "44-case validation",
                "reconstructed_c2_implementation": "four_prompt_mixture_bce_anchor_squared_dice_v1"}
    if metadata_path.exists() and json.loads(metadata_path.read_text()) != metadata:
        raise ValueError("Existing experiment metadata differs")
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    resolved = output / f"resolved_until_{stage['total_global_iteration']}.yaml"
    resolved.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    seed_everything(42)
    prompt_cache = args.config.resolve().parent / "raw_views/prompt_cache_fp16"
    alternate = {prompt: load_prompt_embedding(cfg, prompt, prompt_cache,
                                               torch.device(f"cuda:{args.gpu_id}"))
                 for prompt in PROMPTS[1:]}
    runtime = build_runtime(cfg, prompt_cache)
    embeddings = [runtime.embedding, *(alternate[prompt] for prompt in PROMPTS[1:])]
    if any(not torch.isfinite(value).all() or value.shape != embeddings[0].shape for value in embeddings):
        raise ValueError("A fixed prompt embedding has the wrong shape or nonfinite values")
    if len({hashlib.sha256(value.detach().cpu().numpy().tobytes()).hexdigest() for value in embeddings}) != 4:
        raise ValueError("The four fixed prompts did not produce distinct embeddings")
    if set(runtime.trainable_parameters) != {parameter for parameter in runtime.model.parameters()
                                             if parameter.requires_grad}:
        raise ValueError("Optimizer parameters differ from the trainable LoRA parameters")
    runtime.stage2_prompt_embeddings = alternate
    logger = configure_logging(output)
    report = run_p3a_stage2(cfg, runtime, train, validation, "N1", output, logger)
    logger.info("Reconstructed C2 completed: %s", json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
