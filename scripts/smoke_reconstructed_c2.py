#!/usr/bin/env python3
"""One real C2 optimizer step plus checkpoint/RNG replay; never evaluates Test44."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch

from cue_sfda.config import load_config
from cue_sfda.data import load_split
from cue_sfda.engine.otsu_ema_self_training import _restore_checkpoint
from cue_sfda.engine.p3a_stage2 import PROMPTS, P3aStage2Experiment
from cue_sfda.modeling import build_runtime, load_prompt_embedding
from cue_sfda.modeling.lora import lora_state_dict
from cue_sfda.utils import seed_everything


IMPLEMENTATION = "four_prompt_mixture_bce_anchor_squared_dice_v1"


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "configs/p3a_stage2_n1.yaml")
    parser.add_argument("--gpu-id", type=int, default=0)
    parser.add_argument("--prompt-cache", type=Path)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    config = load_config(args.config)
    config["experiment"].update(gpu_id=args.gpu_id, output_dir="smoke")
    stage = config["p3a_stage2"]
    stage.update(reconstructed_c2=True, multi_prompt_target=True, prompts=PROMPTS, anchor_weight=0.0)
    seed_everything(42)
    train, _ = load_split(config["data"]["image_dir"], config["data"]["split_json"])
    prompt_cache = args.prompt_cache or ROOT / "analysis/p3a_single_augmentation_20261201/benchmark/prompt_cache_fp16"
    runtime = build_runtime(config, prompt_cache)
    alternate = {prompt: load_prompt_embedding(config, prompt, prompt_cache, runtime.device)
                 for prompt in PROMPTS[1:]}
    runtime.stage2_prompt_embeddings = alternate
    embeddings = [runtime.embedding, *(alternate[prompt] for prompt in PROMPTS[1:])]
    if len({hashlib.sha256(value.detach().cpu().numpy().tobytes()).hexdigest()
            for value in embeddings}) != 4:
        raise RuntimeError("The four prompt embeddings are not distinct")
    logger = logging.getLogger("smoke_reconstructed_c2")
    logger.addHandler(logging.StreamHandler())
    logger.setLevel(logging.INFO)

    candidate_manifest = json.loads((Path(stage["refreshed_candidate_dir"]) / "manifest.json").read_text())
    base_checkpoint = Path(stage["base_checkpoint"])
    base_hash = sha256(base_checkpoint)
    experiment = P3aStage2Experiment(
        config, runtime, train, logger, "N1", ROOT / "outputs/smoke", stage["supervision_cache_dir"]
    )
    experiment.checkpoint_binding = {
        "candidate_cache_fingerprint": candidate_manifest["fingerprint"],
        "base_checkpoint_sha256": base_hash,
    }
    if _restore_checkpoint(experiment, base_checkpoint) != int(stage["full_training_iterations"]):
        raise RuntimeError("Smoke base checkpoint iteration differs from configured P3a start")

    with tempfile.TemporaryDirectory(prefix="reconstructed_c2_smoke_", dir=ROOT / "outputs") as temp:
        checkpoint = Path(temp) / "latest.pt"
        selected = None
        with (Path(stage["refreshed_candidate_dir"]) / "candidate_selection.csv").open(
            newline="", encoding="utf-8"
        ) as stream:
            candidate_rows = sorted(csv.DictReader(stream),
                                    key=lambda row: -(int(row["n1_fn"]) + int(row["n1_fp"])))
        by_name = {case.name: case for case in train}
        for row in candidate_rows[:8]:
            case = by_name[row["case_id"]]
            metrics = experiment.train_iteration(case, case)
            if metrics["optimizer_step_executed"]:
                selected = case.name
                break
        if selected is None:
            raise RuntimeError("No real Train101 case produced an effective smoke optimizer step")
        if metrics["teacher_prompt_forwards"] < 4 or metrics["teacher_prompt_forwards"] % 4 or metrics["student_prompt_forwards"] < 4 or metrics["student_prompt_forwards"] % 4:
            raise RuntimeError(f"The smoke did not exercise all four prompt forwards: {metrics}")

        experiment.save_stage2_checkpoint(checkpoint, int(stage["full_training_iterations"]) + 1, {
            "best_iteration": int(stage["full_training_iterations"]),
            "best_test_dice": 0.0,
            "stale_evaluations": 0,
        })
        expected_lora = {key: value.clone() for key, value in lora_state_dict(experiment.model).items()}
        expected_optimizer = experiment.optimizer.state_dict()
        expected_ema = [value.clone() for value in experiment.teacher.teacher_parameters]
        expected_sample = torch.randint(1_000_000, (1,), generator=experiment.generator)
        _restore_checkpoint(experiment, checkpoint)
        actual_sample = torch.randint(1_000_000, (1,), generator=experiment.generator)
        payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
        actual_lora = lora_state_dict(experiment.model)
        if not torch.equal(expected_sample, actual_sample):
            raise RuntimeError("Sampler RNG did not replay from the saved checkpoint")
        if any(not torch.equal(expected_lora[key], actual_lora[key]) for key in expected_lora):
            raise RuntimeError("LoRA state did not restore from the saved checkpoint")
        if payload["optimizer_state"]["state"].keys() != expected_optimizer["state"].keys():
            raise RuntimeError("Optimizer state did not restore")
        if any(not torch.equal(a, b) for a, b in zip(expected_ema, experiment.teacher.teacher_parameters)):
            raise RuntimeError("EMA state did not restore")
        extra = payload["extra"]
        if extra.get("candidate_cache_fingerprint") != candidate_manifest["fingerprint"] or extra.get("base_checkpoint_sha256") != base_hash:
            raise RuntimeError("Checkpoint lost its fixed cache/base binding")
        result = {"case_id": selected, "iteration": payload["iteration"],
                  "optimizer_step": metrics["optimizer_step_executed"],
                  "effective_patches": metrics["effective_patches"],
                  "student_prompt_forwards": metrics["student_prompt_forwards"],
                  "ema_update_count": payload["ema_update_count"],
                  "sampler_rng_replayed": True, "checkpoint_binding_restored": True,
                  "implementation": IMPLEMENTATION}
        if args.report:
            args.report.parent.mkdir(parents=True, exist_ok=True)
            args.report.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
