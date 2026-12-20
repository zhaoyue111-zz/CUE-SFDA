#!/usr/bin/env python3
"""Train one Stage W, B0, E1, B1-control or B1 arm from its bound source."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np
import torch
import yaml
from cue_sfda.data import load_split
from cue_sfda.engine.ema_self_training import _read_evaluation, _evaluation_rows, _write_csv
from cue_sfda.engine.local_dice_training import LocalDiceExperiment
from cue_sfda.engine.otsu_ema_self_training import _restore_checkpoint
from cue_sfda.evaluation import evaluate
from cue_sfda.modeling import build_runtime, load_prompt_embedding
from cue_sfda.modeling.lora import load_lora_state_dict
from cue_sfda.modeling.lora import lora_state_dict
from cue_sfda.utils import configure_logging, save_json, seed_everything
from cue_sfda.engine.hierarchical_sampling import sample_primary_case

PROMPTS = ["liver cancer", "liver tumor", "HCC", "hepatocellular carcinoma"]


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""): h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=ROOT / "configs/local_dice_research/base.yaml")
    ap.add_argument("--stage", choices=("W", "B0", "E1", "B1-control", "B1"), required=True)
    ap.add_argument("--gpu-id", type=int, default=0)
    ap.add_argument("--probabilities", type=Path, required=True)
    ap.add_argument("--pixel-cache", type=Path, required=True)
    ap.add_argument("--shared-cache", type=Path)
    ap.add_argument("--base-checkpoint", type=Path)
    ap.add_argument("--evidence-bank", type=Path)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--lambda", dest="loss_lambda", type=float)
    ap.add_argument("--max-iterations", type=int)
    ap.add_argument("--stop-after", type=int)
    ap.add_argument("--case-list", type=Path)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--restore-only", action="store_true")
    a = ap.parse_args()
    cfg = yaml.safe_load(a.config.read_text()); cfg["experiment"]["gpu_id"] = a.gpu_id
    if "gt_path" not in cfg.get("evaluation", {}):
        raise KeyError("evaluation.gt_path must be explicitly set to the tumor-label directory")
    gt_path = Path(cfg["evaluation"]["gt_path"]).expanduser().resolve()
    if not gt_path.is_dir(): raise FileNotFoundError(f"Tumor-label GT directory does not exist: {gt_path}")
    cfg["otsu_self_training"]["pixel_pe_cache_dir"] = str(a.pixel_cache.resolve())
    cfg["ema_self_training"]["pixel_pe_cache_dir"] = str(a.pixel_cache.resolve())
    if a.stage == "W": cfg["local_dice"]["lambda"] = 0.0
    elif a.stage == "B0": cfg["local_dice"]["lambda"] = 0.0
    elif a.stage == "E1": cfg["local_dice"]["lambda"] = float(cfg["local_dice"]["entropy_lambda"])
    if a.stage != "W": cfg["local_dice"]["max_iterations"] = int(cfg["local_dice"]["post_w_max_iterations"])
    if a.loss_lambda is not None: cfg["local_dice"]["lambda"] = a.loss_lambda
    if a.max_iterations is not None: cfg["local_dice"]["max_iterations"] = a.max_iterations
    if a.smoke: cfg["local_dice"]["evaluation_every"] = 999999
    torch.cuda.set_device(a.gpu_id); seed_everything(42)
    train, validation = load_split(cfg["data"]["image_dir"], cfg["data"]["split_json"])
    if len(train) != 101 or len(validation) != 44: raise ValueError("Expected Train101/Validation44")
    if a.case_list:
        selected = set(x.strip() for x in a.case_list.read_text().splitlines() if x.strip())
        train = [c for c in train if c.name in selected]
    if not train: raise ValueError("No Train101 cases selected")
    output = a.output.resolve(); output.mkdir(parents=True, exist_ok=True)
    base_sha = sha(a.base_checkpoint) if a.base_checkpoint else sha(Path(cfg["model"]["model_dir"]) / "checkpoint_final.pth")
    if a.stage != "W":
        if a.base_checkpoint is None: raise ValueError(f"{a.stage} requires --base-checkpoint W-best")
        base_payload = torch.load(a.base_checkpoint, map_location="cpu", weights_only=False)
        if base_payload.get("extra", {}).get("stage") != "W" or int(base_payload.get("iteration", -1)) != int(base_payload.get("extra", {}).get("best_iteration", -2)):
            raise ValueError("Base checkpoint is not the selected W-best")
    else:
        base_payload = None
    pixel_manifest = json.loads((a.pixel_cache / "manifest.json").read_text())
    if a.shared_cache is None: raise ValueError(f"{a.stage} requires --shared-cache with R/U fields")
    shared_manifest = json.loads((a.shared_cache / "manifest.json").read_text())
    if a.stage == "W":
        if pixel_manifest.get("source_checkpoint_recorded_identity") is None: raise ValueError("Raw Local Dice cache has no recorded probability-source identity")
        if shared_manifest.get("checkpoint_identity") != pixel_manifest.get("source_probability_identity"):
            raise ValueError("Stage W R/U and Local Dice cache are bound to different raw probability sources")
        routes = {c.name: "uniform" for c in train}
    else:
        if pixel_manifest.get("source_checkpoint_recorded_identity") != base_sha:
            raise ValueError("Local Dice cache was not generated from this W-best checkpoint")
        if shared_manifest.get("checkpoint_sha256") != base_sha: raise ValueError("Shared supervision does not match W-best")
        routes = {r["case_id"]: r["assigned_branch"] for r in csv.DictReader((a.shared_cache / "case_route.csv").open())}
    outcfg = dict(cfg); outcfg["local_dice"] = dict(cfg["local_dice"])
    outcfg["local_dice"].update({"stage": a.stage, "base_checkpoint_sha256": base_sha,
                                 "pixel_cache_manifest_sha256": sha(a.pixel_cache / "manifest.json"),
                                 "shared_cache_manifest_sha256": sha(a.shared_cache / "manifest.json") if a.shared_cache else None})
    if a.stage != "W": outcfg["local_dice"]["shared_cache"] = str(a.shared_cache.resolve())
    config_identity = dict(cfg); config_identity["experiment"] = dict(cfg["experiment"]); config_identity["experiment"].pop("gpu_id", None)
    config_sha = hashlib.sha256(json.dumps(config_identity, sort_keys=True, default=str).encode()).hexdigest()
    contract = {"stage": a.stage, "base_checkpoint_sha256": base_sha,
                "pixel_cache_manifest_sha256": outcfg["local_dice"]["pixel_cache_manifest_sha256"],
                "shared_cache_manifest_sha256": outcfg["local_dice"]["shared_cache_manifest_sha256"],
                "lambda": cfg["local_dice"]["lambda"], "resolved_config_sha256": config_sha, "seed": 42,
                "prompts": PROMPTS, "gt_used_for_training_decisions": False}
    cpath = output / "experiment_contract.json"
    if cpath.exists() and json.loads(cpath.read_text()) != contract: raise ValueError("Experiment contract differs; use a new LAB_DIR")
    cpath.write_text(json.dumps(contract, indent=2, sort_keys=True) + "\n")
    (output / "resolved_config.yaml").write_text(yaml.safe_dump(outcfg, sort_keys=False))
    logger = configure_logging(output)
    prompt_dir = output / "prompt_cache"
    runtime = build_runtime(cfg, prompt_dir)
    if base_payload: load_lora_state_dict(runtime.model, base_payload["student_lora_state"])
    prompt_embeddings = [runtime.embedding]
    for prompt in PROMPTS[1:]: prompt_embeddings.append(load_prompt_embedding(cfg, prompt, prompt_dir, runtime.device))
    evidence = None
    if a.stage == "B1":
        if a.evidence_bank is None: raise ValueError("B1 requires --evidence-bank")
        with np.load(a.evidence_bank, allow_pickle=False) as z:
            evidence = {key: {"features": z[f"{key}_features"], "case_names": z[f"{key}_case_names"].astype(str).tolist()}
                        for key in ("positive", "negative")}
        if not evidence["positive"]["case_names"] or not evidence["negative"]["case_names"]:
            raise ValueError("B1 evidence bank needs positive and negative tokens")
    experiment = LocalDiceExperiment(cfg, runtime, train, logger,
                                     a.shared_cache,
                                     PROMPTS, a.stage, evidence)
    experiment.prompt_embeddings = prompt_embeddings
    checkpoint_dir = output / "checkpoints"; checkpoint_dir.mkdir(exist_ok=True)
    curve_path = output / "training_curve.csv"
    rows = list(csv.DictReader(curve_path.open())) if curve_path.exists() else []
    latest = checkpoint_dir / "latest.pt"
    best_path = checkpoint_dir / "best.pt"
    best_dice = float("-inf"); best_iteration = 0; stale = 0; start = 0
    val_curve_path = output / "validation_curve.csv"
    val_rows = list(csv.DictReader(val_curve_path.open())) if val_curve_path.exists() else []
    if latest.exists():
        payload = torch.load(latest, map_location="cpu", weights_only=False)
        for key, value in contract.items():
            if payload.get("extra", {}).get("contract", {}).get(key) != value: raise ValueError("latest checkpoint binding mismatch")
        start = _restore_checkpoint(experiment, latest)
        if a.restore_only:
            def same(left, right):
                if isinstance(left, torch.Tensor) and isinstance(right, torch.Tensor):
                    return torch.equal(left.detach().cpu(), right.detach().cpu())
                if isinstance(left, dict) and isinstance(right, dict):
                    return left.keys() == right.keys() and all(same(left[k], right[k]) for k in left)
                if isinstance(left, (list, tuple)) and isinstance(right, (list, tuple)):
                    return len(left) == len(right) and all(same(x, y) for x, y in zip(left, right, strict=True))
                if isinstance(left, np.ndarray) and isinstance(right, np.ndarray): return np.array_equal(left, right)
                return left == right
            checks = {
                "student_lora": same(lora_state_dict(experiment.model), payload["student_lora_state"]),
                "teacher_ema": same(experiment.teacher.teacher_parameters, payload["teacher_lora_parameters"]),
                "optimizer": same(experiment.optimizer.state_dict(), payload["optimizer_state"]),
                "scaler": same(experiment.scaler.state_dict(), payload["scaler_state"]),
                "sampler_rng": same(experiment.generator.get_state(), payload["rng_state"]["sampler"]),
                "view_rng": same(experiment.views.generator.get_state(), payload["rng_state"]["view"]),
                "view_python_rng": same(experiment.views.python_generator.getstate(), payload["rng_state"]["view_python"]),
                "prompt_rng": same(experiment.prompt_generator.get_state(), payload["rng_state"]["prompt"]),
                "reference_rng": same(experiment.reference_generator.get_state(), payload["rng_state"]["reference"]),
                "python_rng": same(random.getstate(), payload["rng_state"]["python"]),
                "numpy_rng": same(np.random.get_state(), payload["rng_state"]["numpy"]),
                "torch_rng": same(torch.get_rng_state(), payload["rng_state"]["torch"]),
                "cuda_rng": same(torch.cuda.get_rng_state_all(), payload["rng_state"]["cuda"]),
                "iteration": start == int(payload["iteration"]),
            }
            if not all(checks.values()): raise RuntimeError(f"Checkpoint restore smoke failed: {checks}")
            print(json.dumps({"restore_smoke": "passed", "checks": checks, "iteration": start}, indent=2))
            return
        best_dice = float(payload.get("extra", {}).get("best_validation_dice", float("-inf")))
        best_iteration = int(payload.get("extra", {}).get("best_iteration", 0)); stale = int(payload.get("extra", {}).get("stale_evaluations", 0))
    if not a.smoke and start == 0:
        result = evaluate(cfg, runtime, validation, gt_path, output / "evaluations/iteration_000000", logger, save_predictions=False)
        val_dice = float(result["mean_dice"])
        best_dice = val_dice
        experiment.save_checkpoint(best_path, 0, {"stage": a.stage, "best_iteration": 0, "best_validation_dice": val_dice, "contract": contract})
        experiment.save_checkpoint(latest, 0, {"stage": a.stage, "best_iteration": 0,
            "best_validation_dice": val_dice, "stale_evaluations": 0, "contract": contract})
        val_rows.append({"iteration": 0, "validation_mean_dice": val_dice})
    max_iter = int(cfg["local_dice"]["max_iterations"])
    run_until = min(max_iter, int(a.stop_after)) if a.stop_after is not None else max_iter
    if run_until < start: raise ValueError(f"stop-after={run_until} is before restored iteration {start}")
    eval_every = int(cfg["local_dice"]["evaluation_every"]); patience = int(cfg["local_dice"]["patience"])
    early_stop_reason = "max_iterations"
    from cue_sfda.data import CaseRecord
    case_generator = experiment.generator
    for iteration in range(start + 1, run_until + 1):
        if a.stage == "W":
            case = train[int(torch.randint(len(train), (1,), generator=case_generator).item())]; group = "uniform"
        else:
            case, group = sample_primary_case(train, routes, case_generator, mode="quality_guided", high_probability=.75)
        partner = train[int(torch.randint(len(train), (1,), generator=case_generator).item())]
        smoke_parameters = [p.detach().clone() for p in experiment.runtime.trainable_parameters] if a.smoke else None
        metrics = experiment.train_iteration(case, partner)
        rows.append({"iteration": iteration, "stage_step": iteration, "global_iteration": (0 if a.stage == "W" else int(base_payload["iteration"])) + iteration,
                     "primary_case_id": case.name, "partner_case_id": partner.name, "sampled_quality_group": group, **metrics})
        if a.smoke:
            if not metrics["optimizer_step_executed"]: raise RuntimeError("Smoke iteration had no successful optimizer step")
            if metrics["successful_optimizer_steps"] < 1: raise RuntimeError("Trainable LoRA parameters did not update")
            parameter_updated = any(not torch.equal(before, after.detach()) for before, after in zip(
                smoke_parameters, experiment.runtime.trainable_parameters, strict=True))
            if not parameter_updated: raise RuntimeError("No trainable LoRA parameter changed")
            if metrics["teacher_prompt_forwards"] < 4 or metrics["student_prompt_forwards"] < 4:
                raise RuntimeError("Smoke path did not use all four prompts")
            experiment.save_checkpoint(latest, iteration, {"stage": a.stage, "contract": contract,
                "best_iteration": iteration, "best_validation_dice": float("nan"), "stale_evaluations": 0})
            experiment.save_checkpoint(best_path, iteration, {"stage": a.stage, "contract": contract,
                "best_iteration": iteration, "best_validation_dice": float("nan"), "stale_evaluations": 0})
            break
        if iteration % int(cfg["train"].get("log_every", 10)) == 0 or iteration == 1:
            logger.info("stage=%s step=%d/%d group=%s primary=%s updated=%d loss=%.6f", a.stage, iteration, max_iter, group, case.name, metrics["optimizer_step_executed"], metrics["loss_total"])
        if iteration % eval_every == 0 or iteration == run_until:
            _write_csv(curve_path, rows)
            eval_dir = output / "evaluations" / f"iteration_{iteration:06d}"
            result = evaluate(cfg, runtime, validation, gt_path, eval_dir, logger, save_predictions=False)
            score = float(result["mean_dice"])
            improved = score > best_dice
            stale = 0 if improved else stale + 1
            if improved:
                best_dice, best_iteration = score, iteration
                experiment.save_checkpoint(best_path, iteration, {"stage": a.stage, "contract": contract,
                    "best_iteration": iteration, "best_validation_dice": score, "stale_evaluations": stale})
            experiment.save_checkpoint(latest, iteration, {"stage": a.stage, "contract": contract,
                "best_iteration": best_iteration, "best_validation_dice": best_dice, "stale_evaluations": stale})
            val_rows.append({"iteration": iteration, "validation_mean_dice": score})
            _write_csv(val_curve_path, val_rows)
            if stale >= patience:
                early_stop_reason = "patience_exhausted"
                break
    _write_csv(curve_path, rows) if rows else None
    final_iteration = int(rows[-1]["stage_step"]) if rows else start
    if not latest.exists() or int(torch.load(latest, map_location="cpu", weights_only=False)["iteration"]) != final_iteration:
        experiment.save_checkpoint(latest, final_iteration, {"stage": a.stage, "contract": contract,
            "best_iteration": best_iteration, "best_validation_dice": best_dice, "stale_evaluations": stale})
    report = {"stage": a.stage, "final_stage_step": final_iteration, "global_iteration": (0 if a.stage == "W" else int(base_payload["iteration"])) + final_iteration,
              "best_iteration": best_iteration, "best_validation_dice": best_dice,
              "early_stop_reason": early_stop_reason,
              "validation_split": "Validation44", "validation_case_count": len(validation),
              "successful_optimizer_steps": experiment.successful_steps, "ema_update_count": experiment.teacher.update_count,
              "candidate_only_effective_patches": sum(int(row.get("candidate_only_effective_patches", 0) or 0) for row in rows),
              "sampled_quality_groups": {g: sum(row.get("sampled_quality_group") == g for row in rows) for g in ("uniform", "high", "low")},
              "best_checkpoint": str(best_path), "latest_checkpoint": str(latest), "contract": contract}
    save_json(report, output / "training_summary.json")
    print(json.dumps(report, indent=2, default=str))


if __name__ == "__main__": main()
