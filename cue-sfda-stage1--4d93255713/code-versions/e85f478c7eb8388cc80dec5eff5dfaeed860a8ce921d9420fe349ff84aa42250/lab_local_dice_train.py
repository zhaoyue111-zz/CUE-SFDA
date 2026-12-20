"""LAB_DIR entry for correct-GT local-Dice mechanism comparisons."""
from __future__ import annotations

import atexit
import csv
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

TASK = "local_dice_night_explore"
SUPPORTED = {"B0_control", "I1_interval", "P0_cross_prompt_uniform"}
PROMPTS = ["liver cancer", "liver tumor", "HCC", "hepatocellular carcinoma"]
W_BEST = ROOT / "outputs/local_dice_research_20261219_gt_correct/stage_w/checkpoints/best.pt"
ASSETS = ROOT / "analysis/local_dice_research_20261219_gt_correct/wbest_assets"
SHARED = ASSETS / "shared_cache"
PIXEL = ASSETS / "pixel_cache"
VIEWS = ASSETS / "views/probabilities"
VIEW_MANIFEST = ASSETS / "views/experiment_manifest.json"
CACHE_BINDING = ASSETS / "cache_binding_manifest.json"
PROVENANCE = ROOT / "analysis/local_dice_research_20261219_gt_correct/run_provenance.json"
def _sha(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def method_config_hash(params: dict) -> str:
    """Match research.digest: SHA256 of canonical JSON for the current params."""
    encoded = json.dumps(params, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    return hashlib.sha256(encoded).hexdigest()


def _write_json(directory: Path, name: str, value) -> None:
    temporary = directory / (name + ".writing")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(temporary, directory / name)


def _cleanup(directory: Path, reason: str) -> None:
    names = ("best.ckpt.writing", "latest.ckpt.writing", "analysis.json.writing",
             "validation.json.writing", "resolved_config.json.writing")
    removed = 0
    for name in names:
        path = directory / name
        if path.is_symlink() or not path.is_file():
            continue
        released = path.stat().st_size
        path.unlink()
        removed += 1
        with (directory / "cleanup.jsonl").open("a", encoding="utf-8") as stream:
            print(json.dumps({"file": name, "reason": reason, "released_bytes": released,
                              "retained": ["best.ckpt", "latest.ckpt"]}), file=stream)
    if not removed:
        with (directory / "cleanup.jsonl").open("a", encoding="utf-8") as stream:
            print(json.dumps({"file": None, "reason": reason, "released_bytes": 0,
                              "retained": ["best.ckpt", "latest.ckpt"]}), file=stream)


def _safe_cleanup(directory: Path, reason: str) -> None:
    try:
        _cleanup(directory, reason)
    except Exception as exc:
        print(f"LAB_DIR cleanup failed: {exc}", file=sys.stderr)


def is_job() -> bool:
    folder = os.environ.get("LAB_DIR")
    if not folder:
        return False
    job_path = Path(folder) / "job.json"
    if not job_path.is_file():
        return False
    return json.loads(job_path.read_text(encoding="utf-8"))["params"].get("task") == TASK


def _setup():
    requested = Path(os.environ["LAB_DIR"])
    if requested.is_symlink():
        raise ValueError("LAB_DIR cannot be a symlink")
    directory = requested.resolve(strict=True)
    job = json.loads((directory / "job.json").read_text(encoding="utf-8"))
    spec = job.get("spec", job)
    params = spec.get("params")
    if (not isinstance(params, dict) or set(params) != {"task", "variant", "training_budget", "cache_binding_manifest"}
            or params["task"] != TASK or params["variant"] not in SUPPORTED
            or int(params["training_budget"]) not in (60, 120, 180, 300)):
        raise ValueError("Unsupported local-Dice job parameters")
    route_hash = method_config_hash(params)
    dependencies = spec.get("cache_dependencies", job.get("cache_dependencies", []))
    if int(spec.get("seed", -1)) != 42:
        raise ValueError("This first exploration uses seed 42")
    provenance = json.loads(PROVENANCE.read_text(encoding="utf-8"))
    # These immutable caches were generated from W-best views; bind them to the
    # W stage configuration that produced their checkpoint, not the consuming B0
    # training configuration or this new route's resolved configuration.
    cache_config_hash = provenance["stages"]["stage_w"]["experiment_contract"]["resolved_config_sha256"]
    binding_ref = params["cache_binding_manifest"]
    if (not isinstance(binding_ref, dict) or set(binding_ref) != {"path", "sha256"} or
            Path(binding_ref["path"]).resolve() != CACHE_BINDING.resolve() or
            binding_ref["sha256"] != _sha(CACHE_BINDING)):
        raise ValueError("cache_binding_manifest path or SHA256 is invalid")
    binding_manifest = json.loads(CACHE_BINDING.read_text(encoding="utf-8"))
    bound_dependencies = binding_manifest.get("dependencies")
    if not isinstance(dependencies, list) or not isinstance(bound_dependencies, list):
        raise ValueError("cache_dependencies must be an object array")
    if dependencies and dependencies != bound_dependencies:
        raise ValueError("Job cache dependencies differ from the frozen binding manifest")
    # The task scheduler pins this manifest through params. Use its exact entries
    # when cache_dependencies is empty, avoiding a second unpinned declaration.
    dependencies = dependencies or bound_dependencies
    split = Path(provenance["split"]["path"])
    if _sha(split) != spec.get("dataset_split_hash"):
        raise ValueError("DWI split hash differs from the job")
    source_hash = _sha(W_BEST)
    if source_hash != spec.get("initialization_hash"):
        raise ValueError("Initialization is not the retained W-best checkpoint")
    if source_hash != provenance["stages"]["stage_w"]["checkpoints"]["best.pt"]["sha256"]:
        raise ValueError("W-best checkpoint differs from its run provenance")
    if not all(p.is_file() for p in (W_BEST, SHARED / "manifest.json", PIXEL / "manifest.json",
                                     VIEW_MANIFEST)):
        raise FileNotFoundError("W-best or required Train101 cache is missing")
    shared_manifest = json.loads((SHARED / "manifest.json").read_text(encoding="utf-8"))
    pixel_manifest = json.loads((PIXEL / "manifest.json").read_text(encoding="utf-8"))
    view_manifest = json.loads(VIEW_MANIFEST.read_text(encoding="utf-8"))
    if (shared_manifest.get("checkpoint_sha256") != source_hash or
            pixel_manifest.get("source_checkpoint_recorded_identity") != source_hash or
            view_manifest.get("checkpoint_sha256") != source_hash or
            view_manifest.get("subset") != "train" or view_manifest.get("case_count") != 101):
        raise ValueError("Train101 cache is not bound to this W-best")
    expected_dependencies = {
        str((SHARED / "manifest.json").resolve()): _sha(SHARED / "manifest.json"),
        str((PIXEL / "manifest.json").resolve()): _sha(PIXEL / "manifest.json"),
        str(VIEW_MANIFEST.resolve()): _sha(VIEW_MANIFEST),
    }
    contract = provenance["stages"]["B0"]["experiment_contract"]
    if (expected_dependencies[str((SHARED / "manifest.json").resolve())] != contract["shared_cache_manifest_sha256"] or
            expected_dependencies[str((PIXEL / "manifest.json").resolve())] != contract["pixel_cache_manifest_sha256"] or
            expected_dependencies[str(VIEW_MANIFEST.resolve())] != pixel_manifest.get("source_view_manifest_sha256")):
        raise ValueError("Local Train101 cache manifests differ from retained provenance")
    observed_dependencies = {}
    for dependency in dependencies:
        for required_key in ("checkpoint_hash", "dataset_split_hash", "method_config_hash", "sha256", "path"):
            if required_key not in dependency:
                raise ValueError(f"Cache dependency omits {required_key}")
        if (dependency["checkpoint_hash"] != source_hash or
                dependency["dataset_split_hash"] != spec["dataset_split_hash"] or
                dependency["method_config_hash"] != cache_config_hash):
            raise ValueError("Cache dependency hashes do not match the job contract")
        observed_dependencies[str(Path(dependency["path"]).resolve())] = dependency["sha256"]
    if binding_manifest.get("description") is None:
        raise ValueError("Frozen cache binding manifest is incomplete")
    if dependencies and any(observed_dependencies.get(path) != checksum
                            for path, checksum in expected_dependencies.items()):
        raise ValueError("Cache dependency manifest set is incomplete or has a wrong SHA256")
    for key in list(os.environ):
        if key.lower().endswith("_proxy"):
            del os.environ[key]
    os.environ.update(HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                      HF_HUB_DISABLE_TELEMETRY="1", WANDB_MODE="disabled",
                      XDG_CACHE_HOME=str(directory / "cache"), TMPDIR=str(directory))
    _cleanup(directory, "retry of owned incomplete write")
    atexit.register(_safe_cleanup, directory, "stage exit after incomplete write")
    return (directory, spec, params, source_hash, shared_manifest, pixel_manifest,
            view_manifest, route_hash, cache_config_hash)


def _quality_q():
    from cue_sfda.engine.local_dice_mechanisms import midrank_quality
    with (SHARED / "case_route.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    scores = {row["case_id"]: float(row["quality_score"]) for row in rows}
    empty = {row["case_id"] for row in rows if row["empty_prediction"] == "1"}
    return midrank_quality(scores, empty), {row["case_id"]: row["assigned_branch"] for row in rows}


def _configuration(directory: Path, spec: dict, params: dict, source_hash: str,
                   shared_manifest: dict, pixel_manifest: dict, view_manifest: dict,
                   route_hash: str, cache_config_hash: str):
    import copy
    import yaml
    from cue_sfda.data import load_split

    cfg = yaml.safe_load((ROOT / "configs/local_dice_research/base.yaml").read_text(encoding="utf-8"))
    cfg["experiment"].update(seed=42, gpu_id=0, output_dir=str(directory))
    cfg["model"]["amp_init_scale"] = float(cfg["model"].get("amp_init_scale", 128.0))
    cfg["train"].update(learning_rate=1e-5, tile_step_size=0.5, save_every=15,
                         validation_every=60, early_stopping_patience=10000)
    cfg["evaluation"].update(gt_path="/data/hilab/datasets/WCH_MRI145/DWI/labels",
                              label_value=1, threshold=0.5)
    q_by_case, routes = _quality_q()
    cfg["local_dice"].update(stage="night", night_variant=params["variant"],
                             max_iterations=int(params["training_budget"]),
                             patience=10000, evaluation_every=60,
                             shared_cache=str(SHARED.resolve()),
                             pixel_cache_dir=str(PIXEL.resolve()),
                             view_cache_dir=str(VIEWS.resolve()),
                             quality_q_by_case=q_by_case)
    cfg["local_dice"]["lambda"] = 0.0
    cfg["ema_self_training"].update(variant="P1", ema_decay=0.99,
                                    ema_update_every_successful_steps=100,
                                    pixel_pe_cache_dir=str(PIXEL.resolve()))
    cfg["method"].update(probability_threshold=0.5, min_pseudo_foreground_voxels=8)
    train_cases, validation_cases = load_split(cfg["data"]["image_dir"], cfg["data"]["split_json"])
    if (len(train_cases), len(validation_cases)) != (101, 44):
        raise ValueError("Expected Train101 and Validation44")
    if set(q_by_case) != {case.name for case in train_cases} or set(routes) != set(q_by_case):
        raise ValueError("Train101 fixed quality/route mapping is incomplete")
    cfg["night_experiment"] = {
        "task": TASK, "variant": params["variant"], "seed": 42,
        "training_budget": int(params["training_budget"]),
        "dataset_split_hash": spec["dataset_split_hash"],
        "initialization_hash": source_hash,
        "method_config_hash": route_hash,
        "cache_binding_method_config_hash": cache_config_hash,
        "source_checkpoint": str(W_BEST.resolve()),
        "shared_manifest_sha256": _sha(SHARED / "manifest.json"),
        "pixel_manifest_sha256": _sha(PIXEL / "manifest.json"),
        "view_manifest_sha256": _sha(VIEW_MANIFEST),
        "probability_dir": str(VIEWS.resolve()),
        "quality_mapping": "Train101 raw quality_score midrank ECDF; empty prediction q=0; labels never used",
        "selection_split": "Validation44",
    }
    actual = copy.deepcopy(cfg)
    actual["actual_method"] = spec["method"]
    actual["dataset_split_hash"] = spec["dataset_split_hash"]
    actual["initialization_hash"] = source_hash
    _write_json(directory, "resolved_config.json", actual)
    return cfg, train_cases, validation_cases, routes


def _runtime(cfg, directory, source_hash):
    import torch
    from cue_sfda.modeling import build_runtime, load_prompt_embedding
    from cue_sfda.modeling.lora import load_lora_state_dict

    payload = torch.load(W_BEST, map_location="cpu", weights_only=False)
    extra = payload.get("extra", {})
    if (extra.get("stage") != "W" or int(payload.get("iteration", -1)) != 240 or
            extra.get("best_iteration") != 240 or _sha(W_BEST) != source_hash):
        raise ValueError("Common initialization is not W-best step 240")
    prompt_dir = directory / "prompt_cache"
    prompt_dir.mkdir(exist_ok=True)
    runtime = build_runtime(cfg, prompt_dir)
    load_lora_state_dict(runtime.model, payload["student_lora_state"])
    embeddings = [runtime.embedding]
    for prompt in PROMPTS[1:]:
        embeddings.append(load_prompt_embedding(cfg, prompt, prompt_dir, runtime.device))
    return runtime, embeddings


def _validate_44(runtime, cfg, cases, labels: Path):
    """Exploratory Validation44 metrics with per-metric distance-valid counts."""
    import numpy as np
    import torch
    from cue_sfda.data import TargetVolumeStore
    from cue_sfda.evaluation import binary_metrics_full, predict_volume

    store = TargetVolumeStore(runtime.patch_size, cache_size=1)
    rows = []
    runtime.model.eval()
    with torch.inference_mode():
        for case in cases:
            image, props = store.reader.read_images([str(case.image_path)])
            truth_volume, label_props = store.reader.read_seg(str(labels / case.name))
            spacing = tuple(float(value) for value in props["spacing"])
            if image.shape != truth_volume.shape or not np.allclose(spacing, label_props["spacing"]):
                raise ValueError(f"Validation geometry mismatch: {case.name}")
            probability = predict_volume(runtime, image, store.normalizer, cfg)
            if not np.isfinite(probability).all():
                raise FloatingPointError(f"Nonfinite Validation44 probability: {case.name}")
            prediction = probability >= float(cfg["evaluation"]["threshold"])
            truth = truth_volume[0] == int(cfg["evaluation"]["label_value"])
            overlap = int((prediction & truth).sum())
            predicted_count, truth_count = int(prediction.sum()), int(truth.sum())
            union = int((prediction | truth).sum())
            foreground_iou = overlap / union if union else 1.0
            background_union = prediction.size - overlap
            background_iou = ((prediction.size - union) / background_union
                              if background_union else 1.0)
            distances = binary_metrics_full(prediction, truth, spacing=spacing)
            diagonal = float(np.linalg.norm(np.multiply(prediction.shape, spacing)))
            hd95, asd = float(distances["hd95"]), float(distances["asd"])
            rows.append({"case": case.name,
                         "Dice": 2 * overlap / (predicted_count + truth_count)
                         if predicted_count + truth_count else 1.0,
                         "mIoU": float((foreground_iou + background_iou) / 2),
                         "Precision": overlap / predicted_count if predicted_count else float(not truth_count),
                         "Recall": overlap / truth_count if truth_count else 1.0,
                         "HD95": hd95 if np.isfinite(hd95) else None,
                         "ASD": asd if np.isfinite(asd) else None,
                         "HD95_valid": int(np.isfinite(hd95)),
                         "ASD_valid": int(np.isfinite(asd)),
                         "empty_prediction": int(predicted_count == 0),
                         "predicted_voxels": predicted_count,
                         "predicted_volume_mm3": float(predicted_count * np.prod(spacing)),
                         "ground_truth_voxels": truth_count,
                         "distance_diagonal_mm": diagonal})
    if len(rows) != 44:
        raise ValueError(f"Validation44 returned {len(rows)} cases")
    summary = {metric: float(np.mean([row[metric] for row in rows]))
               for metric in ("Dice", "mIoU", "Precision", "Recall")}
    for metric in ("HD95", "ASD"):
        values = [row[metric] for row in rows if row[f"{metric}_valid"]]
        summary[metric] = float(np.mean(values)) if values else None
        summary[f"{metric}_valid_cases"] = len(values)
        summary[f"{metric}_invalid_cases"] = 44 - len(values)
    summary.update(cases=44, empty_predictions=sum(row["empty_prediction"] for row in rows),
                   mean_predicted_voxels=float(np.mean([row["predicted_voxels"] for row in rows])),
                   mean_predicted_volume_mm3=float(np.mean([row["predicted_volume_mm3"] for row in rows])))
    return summary, rows


def _checkpoint_inventory(directory: Path):
    import torch
    found = {}
    for name in ("best.ckpt", "latest.ckpt"):
        path = directory / name
        if not path.is_file():
            continue
        state = torch.load(path, map_location="cpu", weights_only=False)
        extra = state.get("extra", {})
        found[name] = {"path": str(path), "sha256": _sha(path),
                       "step": int(state["iteration"]),
                       "metric_step": int(extra.get("validation_step", state["iteration"])),
                       "best_step": int(extra.get("best_iteration", state["iteration"])),
                       "Dice": float(extra.get("validation_Dice", float("nan")))}
    return found


def _analysis(directory, cfg, spec, source_hash, curve, validation, rows, exp, step, start_time):
    import torch
    config = dict(cfg)
    config["actual_method"] = spec["method"]
    config["dataset_split_hash"] = spec["dataset_split_hash"]
    config["initialization_hash"] = source_hash
    _write_json(directory, "analysis.json", {
        "actual_config": config, "curve": curve, "validation": validation,
        "checkpoints": _checkpoint_inventory(directory), "sample_metrics": rows,
        "actual_budget": {"completed_stage_step": int(step),
                          "requested_stage_step": int(spec["params"]["training_budget"]),
                          "successful_optimizer_steps": int(exp.successful_steps),
                          "ema_updates": int(exp.teacher.update_count),
                          "teacher_prompt_forwards": int(exp.teacher_prompt_forwards),
                          "student_prompt_forwards": int(exp.student_prompt_forwards),
                          "gpu_training_seconds": float(getattr(exp, "gpu_training_seconds", 0.0)),
                          "validation_wall_seconds": list(getattr(exp, "validation_wall_seconds", [])),
                          "elapsed_seconds": float(getattr(exp, "elapsed_seconds_before", 0.0) +
                                                    time.monotonic() - start_time),
                          "validation_cases": 44},
        "diagnostics": {"selection_split": "Validation44", "adaptation_split": "Train101",
                        "gt_path": cfg["evaluation"]["gt_path"], "label_value": 1,
                        "initialization_sha256": source_hash,
                        "shared_cache_manifest_sha256": cfg["night_experiment"]["shared_manifest_sha256"],
                        "pixel_cache_manifest_sha256": cfg["night_experiment"]["pixel_manifest_sha256"],
                        "view_manifest_sha256": cfg["night_experiment"]["view_manifest_sha256"],
                        "method_config_hash": cfg["night_experiment"]["method_config_hash"],
                        "cache_binding_method_config_hash": cfg["night_experiment"]["cache_binding_method_config_hash"],
                        "successful_optimizer_steps": int(exp.successful_steps),
                        "variant": spec["params"]["variant"],
                        "gt_used_for_training_decisions": False,
                        "P1_shared_model_limitation": spec["params"]["variant"].startswith("P1")},
    })


def run(stage: str) -> None:
    import numpy as np
    import torch
    from cue_sfda.data import load_split
    from cue_sfda.engine.local_dice_training import LocalDiceExperiment
    from cue_sfda.engine.otsu_ema_self_training import _restore_checkpoint
    from cue_sfda.modeling.lora import load_lora_state_dict
    from cue_sfda.utils import configure_logging, seed_everything
    from lab_stop import EarlyStop
    from cue_sfda.engine.hierarchical_sampling import sample_primary_case

    (directory, spec, params, source_hash, shared_manifest, pixel_manifest,
     view_manifest, route_hash, cache_config_hash) = _setup()
    started = time.monotonic()
    cfg, train_cases, validation_cases, routes = _configuration(
        directory, spec, params, source_hash, shared_manifest, pixel_manifest, view_manifest,
        route_hash, cache_config_hash)
    seed_everything(42)
    runtime, embeddings = _runtime(cfg, directory, source_hash)
    labels = Path(cfg["evaluation"]["gt_path"])
    if stage == "evaluate":
        state = torch.load(directory / "best.ckpt", map_location="cpu", weights_only=False)
        if state.get("extra", {}).get("initialization_hash") != source_hash:
            raise ValueError("Selected best checkpoint has a different W-best identity")
        if (state.get("extra", {}).get("method_config_hash") != route_hash or
                state.get("extra", {}).get("variant") != params["variant"]):
            raise ValueError("Selected best checkpoint has a different method configuration")
        load_lora_state_dict(runtime.model, state["student_lora_state"])
        evaluation_started = time.monotonic()
        validation, rows = _validate_44(runtime, cfg, validation_cases, labels)
        evaluation_seconds = time.monotonic() - evaluation_started
        _write_json(directory, "validation.json", validation)
        analysis = json.loads((directory / "analysis.json").read_text(encoding="utf-8"))
        analysis["validation"], analysis["sample_metrics"] = validation, rows
        analysis["checkpoints"] = _checkpoint_inventory(directory)
        analysis["diagnostics"]["independent_evaluation"] = True
        analysis["actual_budget"]["independent_validation_seconds"] = evaluation_seconds
        analysis["actual_budget"]["evaluation_complete_wall_seconds"] = (
            float(analysis["actual_budget"].get("elapsed_seconds", 0.0)) + evaluation_seconds
        )
        _write_json(directory, "analysis.json", analysis)
        _safe_cleanup(directory, "successful independent Validation44 evaluation")
        return
    if stage != "train":
        raise ValueError(f"Unknown local-Dice stage {stage}")

    logger = configure_logging(directory)
    exp = LocalDiceExperiment(cfg, runtime, train_cases, logger, SHARED, PROMPTS, "B0")
    exp.prompt_embeddings = embeddings
    exp.variant = f"local-dice-{params['variant']}"
    exp.gpu_training_seconds = 0.0
    exp.validation_wall_seconds = []
    exp.elapsed_seconds_before = 0.0
    stop = EarlyStop(patient=10000)
    latest = directory / "latest.ckpt"
    curve_path = directory / "validation_curve.jsonl"
    curve = [json.loads(line) for line in curve_path.read_text().splitlines()] if curve_path.is_file() else []
    old_analysis_path = directory / "analysis.json"
    if old_analysis_path.is_file():
        old_budget = json.loads(old_analysis_path.read_text(encoding="utf-8")).get("actual_budget", {})
        exp.gpu_training_seconds = float(old_budget.get("gpu_training_seconds", 0.0))
        exp.validation_wall_seconds = list(old_budget.get("validation_wall_seconds", []))
        exp.elapsed_seconds_before = float(old_budget.get("elapsed_seconds", 0.0))
    start = 0
    best_step = 0
    last_validation = None
    last_rows = []
    if latest.is_file():
        payload = torch.load(latest, map_location="cpu", weights_only=False)
        if payload.get("extra", {}).get("initialization_hash") != source_hash:
            raise ValueError("latest checkpoint belongs to a different initialization")
        if (payload.get("extra", {}).get("method_config_hash") != route_hash or
                payload.get("extra", {}).get("variant") != params["variant"]):
            raise ValueError("latest checkpoint belongs to a different method configuration")
        start = _restore_checkpoint(exp, latest)
        stop.best = float(payload.get("extra", {}).get("best_validation_Dice", float("-inf")))
        stop.stale = int(payload.get("extra", {}).get("stale_validations", 0))
        best_step = int(payload.get("extra", {}).get("best_iteration", 0))
        if curve:
            last_validation = curve[-1].get("metrics")
    else:
        evaluation_started = time.monotonic()
        baseline, baseline_rows = _validate_44(runtime, cfg, validation_cases, labels)
        exp.validation_wall_seconds.append(time.monotonic() - evaluation_started)
        last_validation, last_rows = baseline, baseline_rows
        state_extra = {"stage": "B0", "variant": params["variant"],
                       "initialization_hash": source_hash,
                       "method_config_hash": route_hash,
                       "best_iteration": 0, "validation_step": 0,
                       "best_validation_Dice": baseline["Dice"], "stale_validations": 0,
                       "validation_Dice": baseline["Dice"], "selection_split": "Validation44"}
        exp.save_checkpoint(directory / "best.ckpt", 0, state_extra)
        exp.save_checkpoint(latest, 0, state_extra)
        stop.update(baseline["Dice"], lambda _path: None)
        curve.append({"step": 0, "metrics": baseline})
        with curve_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(curve[-1], allow_nan=False) + "\n")
        _analysis(directory, cfg, spec, source_hash, curve, baseline, baseline_rows, exp, 0, started)

    budget = int(params["training_budget"])
    gpu_event_segment = []
    if budget < start:
        raise ValueError(f"Requested training budget {budget} precedes latest step {start}")
    for iteration in range(start + 1, budget + 1):
        case, _group = sample_primary_case(train_cases, routes, exp.generator,
                                           mode="quality_guided", high_probability=0.75)
        partner = train_cases[int(torch.randint(len(train_cases), (1,), generator=exp.generator).item())]
        exp.set_training_step(iteration - 1)
        if runtime.device.type == "cuda":
            gpu_start = torch.cuda.Event(enable_timing=True)
            gpu_end = torch.cuda.Event(enable_timing=True)
            gpu_start.record()
            metrics = exp.train_iteration(case, partner)
            gpu_end.record()
            gpu_event_segment.append((gpu_start, gpu_end))
        else:
            metrics = exp.train_iteration(case, partner)
        row = {"step": iteration, "case_id": case.name, "partner_case_id": partner.name, **metrics}
        with (directory / "iterations.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
        if iteration % 15 == 0 or iteration == budget:
            if gpu_event_segment:
                torch.cuda.synchronize()
                exp.gpu_training_seconds += sum(
                    start_event.elapsed_time(end_event) for start_event, end_event in gpu_event_segment
                ) / 1000.0
                gpu_event_segment.clear()
            extra = {"stage": "B0", "variant": params["variant"],
                     "initialization_hash": source_hash,
                     "method_config_hash": route_hash,
                     "best_iteration": best_step,
                     "validation_step": int(curve[-1]["step"]),
                     "best_validation_Dice": stop.best, "stale_validations": stop.stale,
                     "validation_Dice": float(last_validation["Dice"]) if last_validation else None,
                     "selection_split": "Validation44"}
            exp.save_checkpoint(latest, iteration, extra)
        if iteration % 60 == 0 or iteration == budget:
            evaluation_started = time.monotonic()
            last_validation, last_rows = _validate_44(runtime, cfg, validation_cases, labels)
            exp.validation_wall_seconds.append(time.monotonic() - evaluation_started)
            snapshot_extra = {"stage": "B0", "variant": params["variant"],
                              "initialization_hash": source_hash,
                              "method_config_hash": route_hash,
                              "best_iteration": best_step,
                              "validation_step": iteration,
                              "best_validation_Dice": max(stop.best, last_validation["Dice"]),
                              "stale_validations": stop.stale,
                              "validation_Dice": last_validation["Dice"],
                              "selection_split": "Validation44"}
            def save_best(path):
                nonlocal best_step
                best_step = iteration
                exp.save_checkpoint(directory / path, iteration,
                                    {**snapshot_extra, "best_iteration": iteration,
                                     "validation_step": iteration,
                                     "best_validation_Dice": last_validation["Dice"],
                                     "stale_validations": 0})
            stopped = stop.update(last_validation["Dice"], save_best)
            snapshot_extra["best_validation_Dice"] = stop.best
            snapshot_extra["stale_validations"] = stop.stale
            snapshot_extra["best_iteration"] = best_step
            exp.save_checkpoint(latest, iteration, snapshot_extra)
            curve.append({"step": iteration, "metrics": last_validation})
            with curve_path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(curve[-1], allow_nan=False) + "\n")
            _analysis(directory, cfg, spec, source_hash, curve, last_validation,
                      last_rows, exp, iteration, started)
            if stopped and budget >= 300:
                break
    completed = int(torch.load(latest, map_location="cpu", weights_only=False)["iteration"])
    if exp.successful_steps <= 0:
        raise RuntimeError("No successful optimizer update; see iterations.jsonl and analysis.json")
    if last_validation is None:
        last_validation, last_rows = _validate_44(runtime, cfg, validation_cases, labels)
    _write_json(directory, "train_validation.json", last_validation)
    _analysis(directory, cfg, spec, source_hash, curve, last_validation,
              last_rows, exp, completed, started)
    print(f"{params['variant']} stage_step={completed} successful_updates={exp.successful_steps}", flush=True)
    _safe_cleanup(directory, "successful training stage")
