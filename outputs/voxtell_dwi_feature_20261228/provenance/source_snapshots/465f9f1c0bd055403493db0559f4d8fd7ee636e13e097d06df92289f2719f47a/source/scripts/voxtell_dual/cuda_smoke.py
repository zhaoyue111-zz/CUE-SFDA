#!/usr/bin/env python3
"""One-patch CUDA dispatch and resumable next-step equivalence smoke."""
from __future__ import annotations

import argparse, copy, gc, json, random, shutil, sys, time
from pathlib import Path
import numpy as np
import torch, yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts/voxtell_dual"))
from cue_sfda.data import load_split, TargetVolumeStore
from cue_sfda.engine.local_dice_training import LocalDiceExperiment
from cue_sfda.engine.otsu_ema_self_training import _restore_checkpoint
from cue_sfda.modeling import build_runtime, load_prompt_embedding
from cue_sfda.modeling.lora import lora_state_dict
from train_group import select_parameters
from assets import _prompt_cache_path
from cue_sfda.engine.local_dice_training import finish_local_dice_optimizer_step


def setup_runtime(base, task, group, directory, device=0):
    prompts = list(base["prompts"][task])
    cfg = json.loads(json.dumps(base))
    cfg["experiment"]["gpu_id"] = int(device)
    cfg["experiment"]["output_dir"] = str(directory)
    cfg["model"]["prompt"] = prompts[0]
    cfg["model"]["lora_rank"] = int(base["model"]["rank"])
    cfg["model"]["lora_alpha"] = float(base["model"]["alpha"])
    cfg["model"]["lora_dropout"] = float(base["model"]["dropout"])
    cfg["model"]["lora_linear_targets"] = ["text_projection", "final_mask_projection"]
    cfg["local_dice"]["night_variant"] = group
    cache = directory / "prompt_cache"; cache.mkdir(parents=True, exist_ok=True)
    source_cache = Path(base["assets"]["raw_prompt_cache"])
    for prompt in prompts:
        name = _prompt_cache_path(Path("/unused"), prompt, Path(cfg["model"]["text_encoder"])).name
        src, dst = source_cache / name, cache / name
        if src.is_file() and not dst.exists(): shutil.copy2(src, dst)
        if not dst.is_file(): load_prompt_embedding(cfg, prompt, cache, torch.device("cuda:0"))
    torch.manual_seed(42); random.seed(42); np.random.seed(42); torch.cuda.manual_seed_all(42)
    runtime = build_runtime(cfg, cache)
    runtime._rank = int(base["model"]["rank"]); runtime._alpha = float(base["model"]["alpha"])
    names = select_parameters(runtime, group)
    return cfg, runtime, prompts, names


def build_experiment(base, group, directory, train, route, quality, device=0, reference_state=None):
    task = "liver" if group.startswith("Liver_") else "hcc"
    cfg, runtime, prompts, names = setup_runtime(base, task, group, directory, device)
    current = lora_state_dict(runtime.model)
    w_state = current if reference_state is None else reference_state
    cache_task = "liver" if task == "liver" else "hcc"
    cache_dir = Path(base["experiment"]["run_root"]) / f"assets/{cache_task}/raw/supervision"
    view_dir = Path(base["assets"]["raw_train_views"])
    if (view_dir / "probabilities").is_dir():
        view_dir = view_dir / "probabilities"
    cfg["local_dice"]["cache_dir"] = str(cache_dir)
    cfg["local_dice"]["view_cache_dir"] = str(view_dir)
    if group in {"GE", "GE_FN"}:
        cfg["local_dice"]["evidence_cache_dir"] = str(directory / "smoke_evidence")
    cfg["local_dice"]["quality_q_by_case"] = quality
    experiment = LocalDiceExperiment(cfg, runtime, train, None, cache_dir, prompts,
                                     "W" if group == "W_rebuilt" else "N1")
    experiment.w_reference_state = w_state
    experiment.route_by_case = route
    experiment.quality_q_by_case = quality
    return experiment, names


def install_branch_coverage_evidence(experiment, case, directory):
    """Create a disposable E fixture to exercise GE/GE_FN CUDA dispatch.

    This is a smoke-only mask assembled from the frozen cache's own reliable
    background and FN candidate sets. It is never read by formal runs and is
    not a substitute for the W-derived E11 evidence cache.
    """
    if experiment.night_variant not in {"GE", "GE_FN"}:
        return None
    source = experiment.cache_dir / f"{case.name.removesuffix('.nii.gz')}.npz"
    with np.load(source, allow_pickle=False) as archive:
        reliable_bg = archive["reliable_bg"].astype(bool, copy=True)
        fn = archive["fn"].astype(bool, copy=True)
        metadata = json.loads(str(archive["metadata"].item()))
    evidence_dir = Path(experiment.config["local_dice"]["evidence_cache_dir"])
    evidence_dir.mkdir(parents=True, exist_ok=True)
    target = evidence_dir / f"{case.name.removesuffix('.nii.gz')}.npz"
    smoke_evidence = reliable_bg | fn
    temporary = target.with_suffix(target.suffix + ".writing")
    with temporary.open("wb") as handle:
        np.savez_compressed(handle, evidence=smoke_evidence,
                            metadata=np.asarray(json.dumps({
                                "case_id": case.name,
                                "padded_shape": list(smoke_evidence.shape),
                                "route": metadata["assigned_branch"],
                                "smoke_only": True,
                            }, sort_keys=True)))
    temporary.replace(target)
    return {"case_id": case.name, "fixture_voxels": int(smoke_evidence.sum()),
            "reliable_background_voxels": int(reliable_bg.sum()), "fn_voxels": int(fn.sum())}


def sample(experiment, train, route, seed_generator=None, forced_case=None):
    generator = seed_generator or experiment.generator
    draw = float(torch.rand((), generator=generator).item())
    pool = [case for case in train if route[case.name] == ("high" if draw < .75 else "low")]
    if forced_case is None:
        case = pool[int(torch.randint(len(pool), (1,), generator=generator).item())]
    else:
        case = forced_case
        if case not in pool:
            # Keep the same low branch and consume the case draw so all later
            # sampler state remains a genuine post-step continuation.
            generator_state = generator.get_state()
            generator.set_state(generator_state)
            draw = 0.99 if route[case.name] == "low" else 0.0
            pool = [item for item in train if route[item.name] == ("high" if draw < .75 else "low")]
            _ = torch.randint(len(pool), (1,), generator=generator)
    partners = [item for item in train if item.name != case.name]
    partner = partners[int(torch.randint(len(partners), (1,), generator=generator).item())]
    return case, partner


def augmentation_digest(experiment, case, partner):
    volume, slicers = experiment.store.sliding_window(case, experiment.tile_step_size)
    partner_volume, partner_slicers = experiment.store.sliding_window(partner, experiment.tile_step_size)
    image = experiment._patch(volume, slicers[0])
    partner_image = experiment._patch(partner_volume, partner_slicers[0])
    view = experiment._base_view(image, partner_image, case.name, 0)
    return __import__("hashlib").sha256(view.image.detach().cpu().numpy().tobytes()).hexdigest()


def nested_equal(left, right, atol=1e-7):
    if torch.is_tensor(left) and torch.is_tensor(right):
        return left.shape == right.shape and torch.allclose(left.cpu(), right.cpu(), atol=atol, rtol=0)
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(nested_equal(left[k], right[k], atol) for k in left)
    if isinstance(left, (tuple, list)) and isinstance(right, (tuple, list)):
        return len(left) == len(right) and all(nested_equal(a, b, atol) for a, b in zip(left, right))
    if isinstance(left, (float, int)) and isinstance(right, (float, int)):
        return abs(float(left) - float(right)) <= atol
    return left == right


def amp_overflow_probe(device):
    parameter = torch.nn.Parameter(torch.tensor([1.0], device=device))
    optimizer = torch.optim.SGD([parameter], lr=0.1)
    scaler = torch.amp.GradScaler("cuda", init_scale=128.0, growth_interval=1)
    before_parameter = parameter.detach().clone()
    before_optimizer = copy.deepcopy(optimizer.state_dict())
    before_scale = float(scaler.get_scale())
    loss = parameter.square().sum()  # finite forward loss; overflow is injected only in the scaled gradient
    scaler.scale(loss).backward()
    parameter.grad.fill_(float("inf"))
    scaler.unscale_(optimizer)
    stepped, norm, skipped = finish_local_dice_optimizer_step(
        scaler, optimizer, [parameter], effective_patches=1, max_grad_norm=1.0
    )
    result = {"finite_loss": bool(torch.isfinite(loss)), "optimizer_step": bool(stepped),
              "overflow_skipped": bool(skipped), "scale_before": before_scale,
              "scale_after": float(scaler.get_scale()),
              "parameter_unchanged": bool(torch.equal(before_parameter, parameter.detach())),
              "optimizer_state_unchanged": nested_equal(before_optimizer, optimizer.state_dict()),
              "grad_norm": norm}
    result["passed"] = (result["finite_loss"] and not result["optimizer_step"] and
                        result["overflow_skipped"] and result["scale_after"] < before_scale and
                        result["parameter_unchanged"] and result["optimizer_state_unchanged"])
    if not result["passed"]:
        raise RuntimeError(f"AMP overflow control probe failed: {result}")
    return result


def update_snapshot(experiment):
    return {"model": lora_state_dict(experiment.model),
            "optimizer": copy.deepcopy(experiment.optimizer.state_dict()),
            "ema": [value.detach().cpu().clone() for value in experiment.teacher.teacher_parameters],
            "scaler": copy.deepcopy(experiment.scaler.state_dict()),
            "successful_steps": experiment.successful_steps,
            "ema_updates": experiment.teacher.update_count}


def run_group(base, group, device, output, train, route, quality, parity=False, smoke_case=None):
    directory = output / group
    experiment, names = build_experiment(base, group, directory, train, route, quality, device)
    if parity:
        # Exercise EMA persistence inside this disposable probe only. Formal
        # configuration remains at its fixed 100-successful-update interval.
        experiment.ema_interval = 1
    initial_state = {name: value.detach().cpu().clone() for name, value in lora_state_dict(experiment.model).items()}
    case, partner = sample(experiment, train, route, forced_case=smoke_case)
    evidence_fixture = install_branch_coverage_evidence(experiment, case, directory)
    experiment.set_training_step(0)
    record = experiment.train_iteration(case, partner)
    after = lora_state_dict(experiment.model)
    delta = max(float((after[name] - initial_state[name]).abs().max()) for name in initial_state)
    if not record["optimizer_step_executed"] or record["effective_patches"] < 1 or delta <= 0:
        raise RuntimeError(f"Smoke update did not execute for {group}: {record}, max_delta={delta}")
    result = {"group": group, "dispatch": "passed", "case_id": case.name,
              "partner_case_id": partner.name, "effective_patches": record["effective_patches"],
              "successful_updates": record["successful_optimizer_steps"],
              "ema_updates": record["ema_update_count"], "trainable_parameter_count": sum(p.numel() for p in experiment.runtime.trainable_parameters),
              "trainable_parameter_names": names, "max_parameter_delta": delta,
              "finite_gradient_norm": record["gradient_norm"],
              "evidence_cache_present": bool(evidence_fixture),
              "smoke_evidence_fixture": evidence_fixture}
    if parity:
        checkpoint = directory / "checkpoint_restore_probe.ckpt"
        experiment.save_checkpoint(checkpoint, 1, extra={"smoke": True, "stage": group})
        # The continuous branch is the exact next deterministic queue draw.
        next_case, next_partner = sample(experiment, train, route)
        next_aug = augmentation_digest(experiment, next_case, next_partner)
        experiment.set_training_step(1)
        cont_record = experiment.train_iteration(next_case, next_partner)
        continuous = update_snapshot(experiment)
        del experiment
        gc.collect(); torch.cuda.empty_cache()
        restored, restored_names = build_experiment(base, group, directory / "restore", train, route, quality,
                                                    device, reference_state=initial_state)
        restored.ema_interval = 1
        _restore_checkpoint(restored, checkpoint)
        rest_case, rest_partner = sample(restored, train, route)
        rest_aug = augmentation_digest(restored, rest_case, rest_partner)
        restored.set_training_step(1)
        rest_record = restored.train_iteration(rest_case, rest_partner)
        resumed = update_snapshot(restored)
        parity_result = {
            "same_case": next_case.name == rest_case.name,
            "same_partner": next_partner.name == rest_partner.name,
            "same_augmentation_sha256": next_aug == rest_aug,
            "same_optimizer": nested_equal(continuous["optimizer"], resumed["optimizer"]),
            "same_ema": nested_equal(continuous["ema"], resumed["ema"]),
            "same_scaler": nested_equal(continuous["scaler"], resumed["scaler"]),
            "same_successful_steps": continuous["successful_steps"] == resumed["successful_steps"],
            "same_ema_update_count": continuous["ema_updates"] == resumed["ema_updates"],
            "same_student_lora": nested_equal(continuous["model"], resumed["model"], atol=2e-6),
            "next_case_id": next_case.name, "next_partner_case_id": next_partner.name,
            "next_augmentation_sha256": next_aug,
            "continuous_updates": cont_record["successful_optimizer_steps"],
            "restored_updates": rest_record["successful_optimizer_steps"],
            "smoke_ema_interval_override": 1,
        }
        parity_result["passed"] = all(value for key, value in parity_result.items()
                                       if key.startswith("same_"))
        if not parity_result["passed"]:
            raise RuntimeError(f"Checkpoint next-step parity failed: {parity_result}")
        result["checkpoint_resume_parity"] = parity_result
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "smoke_result.json").write_text(json.dumps(result, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    if parity:
        del restored
    else:
        del experiment
    gc.collect(); torch.cuda.empty_cache()
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "configs/voxtell_dual/base.yaml")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--groups", nargs="+", required=True,
                        choices=("W_rebuilt", "B0", "M", "F", "J", "GU", "GQ", "GE", "GE_FN"))
    parser.add_argument("--parity-group", default=None)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/voxtell_mlmp_20261221/smoke")
    args = parser.parse_args()
    torch.cuda.set_device(int(args.gpu))
    args.output.mkdir(parents=True, exist_ok=True)
    overflow_result = amp_overflow_probe(torch.device("cuda", int(args.gpu)))
    (args.output / f"gpu{args.gpu}" / "amp_overflow_probe.json").parent.mkdir(parents=True, exist_ok=True)
    (args.output / f"gpu{args.gpu}" / "amp_overflow_probe.json").write_text(
        json.dumps(overflow_result, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    base = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    train, _ = load_split(base["data"]["image_dir"], base["data"]["split_json"])
    route = {}; quality = {}
    with (Path(base["experiment"]["run_root"]) / "assets/hcc/raw/case_route.csv").open("r", newline="", encoding="utf-8") as handle:
        import csv
        for row in csv.DictReader(handle):
            if row["split"] == "train":
                route[row["case_id"]] = row["assigned_branch"]; quality[row["case_id"]] = float(row["quality_q"])
    supervision = Path(base["experiment"]["run_root"]) / "assets/hcc/raw/supervision"
    low_candidates = []
    by_name = {case.name: case for case in train}
    for case_id, branch in route.items():
        if branch != "low":
            continue
        with np.load(supervision / f"{case_id.removesuffix('.nii.gz')}.npz", allow_pickle=False) as archive:
            count = int(archive["fn"].sum()) + int(archive["fp"].sum())
        if count:
            low_candidates.append((count, by_name[case_id]))
    if not low_candidates:
        raise RuntimeError("No low-route FN/FP candidate is available for real CUDA branch smoke")
    smoke_case = max(low_candidates, key=lambda item: (item[0], item[1].name))[1]
    results = []
    for group in args.groups:
        result = run_group(base, group, int(args.gpu), args.output / f"gpu{args.gpu}", train, route, quality,
                           parity=(group == args.parity_group), smoke_case=smoke_case)
        results.append(result)
        print(json.dumps({"gpu": args.gpu, "group": group, "status": "passed",
                          "updates": result["successful_updates"], "max_parameter_delta": result["max_parameter_delta"]}), flush=True)
    (args.output / f"gpu{args.gpu}" / "summary.json").write_text(json.dumps(results, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__": raise SystemExit(main())
