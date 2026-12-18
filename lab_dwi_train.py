"""Formal prompt-only diagnostic from the archived common step-180 adapters.

The trainer keeps the source model and step-180 LoRA tensors fixed.  Only the
single liver-cancer text embedding is optimized.  It intentionally uses the
existing P1 teacher target and Dice/BCE path, and is labelled supplemental
because the historical K1 reliable-region cache is unavailable.
"""

from __future__ import annotations

import atexit
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import random
import sys

from lab_dwi_baseline import (ASSETS, _checkpoint_inventory, _cleanup, _safe_cleanup, _resources,
                              _runtime, _sha, _write_json, actual_config, validate_44)


TASK = 'dwi_prompt_p1_diagnostic'
VARIANT = 'prompt_only_p1'


def is_training_job() -> bool:
    directory = os.environ.get('LAB_DIR')
    if not directory:
        return False
    job = Path(directory) / 'job.json'
    return job.is_file() and json.loads(job.read_text())['params'].get('task') == TASK


def _setup():
    requested = Path(os.environ['LAB_DIR'])
    if requested.is_symlink():
        raise ValueError('LAB_DIR cannot be a symlink')
    directory = requested.resolve(strict=True)
    job = json.loads((directory / 'job.json').read_text(encoding='utf-8'))
    spec = job.get('spec', job)
    params = spec['params']
    if (set(params) != {'task', 'variant', 'learning_rate', 'training_budget'} or
            params['task'] != TASK or params['variant'] != VARIANT or
            params['learning_rate'] != 1e-5 or params['training_budget'] != 300):
        raise ValueError('Unexpected prompt training job parameters')
    split = Path('/data/hilab/datasets/WCH_MRI145/DWI/split.json')
    if spec.get('dataset_split_hash') != _sha(split):
        raise ValueError('DWI split hash differs from training job')
    if spec.get('seed') != 42:
        raise ValueError('Prompt diagnostic requires seed 42')
    for key in list(os.environ):
        if key.lower().endswith('_proxy'):
            del os.environ[key]
    os.environ.update(HF_HUB_OFFLINE='1', HF_DATASETS_OFFLINE='1',
                      TRANSFORMERS_OFFLINE='1', HF_HUB_DISABLE_TELEMETRY='1',
                      WANDB_MODE='disabled', XDG_CACHE_HOME=str(directory / 'cache'),
                      TMPDIR=str(directory))
    _cleanup(directory, 'retry of owned incomplete write')
    atexit.register(_safe_cleanup, directory, 'stage exit after incomplete write')
    return directory, spec


def _configuration(directory: Path, job: dict):
    from cue_sfda.data import load_split

    cfg, initial, validation_cases, labels, source_hash = _resources('common_180', job)
    k1_contract = ASSETS / 'historical_K1_180_contract.json'
    k1 = json.loads(k1_contract.read_text(encoding='utf-8'))
    for key in ('data', 'model', 'evaluation'):
        if k1[key] != cfg[key]:
            raise ValueError(f'K1 and common initialization differ in {key} protocol')
    for key in ('train', 'method', 'intervention'):
        cfg[key] = deepcopy(k1[key])
    cfg['method']['probability_threshold'] = 0.5
    cfg['train']['high_bce_weight'] = 1.0
    cfg['train']['high_dice_weight'] = 1.0
    cfg['ema_self_training'] = {'variant': 'P1', 'ema_decay': 0.99,
                                'ema_update_every_successful_steps': 100}
    cfg['dwi_training'] = {
        'method': VARIANT, 'selection_split': 'validation',
        'adaptation_cases': 101, 'validation_cases': 44,
        'start_iteration': 180, 'end_iteration': 480,
        'validation_interval': 30, 'early_stopping_patience': 8, 'seed': 42,
        'quality_rule': '2*count(p>=0.75)/(count(p>=0.5)+count(p>=0.75)); '
                        'count(p>=0.5)>=64; top 59 nonempty cases high',
        'high_sampling_probability': 0.75,
        'changed_parameters': 'single liver cancer soft prompt embedding',
        'source_checkpoint_sha256': source_hash,
        'k1_contract_sha256': _sha(k1_contract),
        'entry_sha256': {name: _sha(Path(__file__).resolve().parent / name)
                         for name in ('train.py', 'evaluate.py', 'lab_dwi_train.py',
                                      'lab_dwi_baseline.py')},
        'python': sys.executable,
    }
    cfg['dwi_training']['code_version'] = hashlib.sha256(json.dumps(
        cfg['dwi_training']['entry_sha256'], sort_keys=True).encode()).hexdigest()
    train_cases, same_validation = load_split(cfg['data']['image_dir'], cfg['data']['split_json'])
    if [x.name for x in same_validation] != [x.name for x in validation_cases]:
        raise ValueError('Validation case order changed')
    _write_json(directory, 'resolved_config.json', cfg)
    return cfg, initial, train_cases, validation_cases, labels, source_hash


def _prompt_runtime(cfg: dict, initial: dict, directory: Path):
    import torch

    runtime = _runtime(cfg, initial, directory)
    frozen = [p.detach().cpu().clone() for p in runtime.trainable_parameters]
    for parameter in runtime.model.parameters():
        parameter.requires_grad_(False)
    runtime.embedding = torch.nn.Parameter(runtime.embedding.detach().clone())
    runtime.trainable_parameters = [runtime.embedding]
    original_train = runtime.model.train

    def keep_frozen_model_in_eval(_mode=True):
        original_train(False)
        return runtime.model

    runtime.model.train = keep_frozen_model_in_eval
    runtime.model.eval()
    if any(p.requires_grad for p in runtime.model.parameters()) or not runtime.embedding.requires_grad:
        raise ValueError('Only the soft prompt may require gradients')
    return runtime, frozen


def _quality_partition(runtime, cfg: dict, train_cases, directory: Path):
    import numpy as np
    import torch
    from cue_sfda.data import TargetVolumeStore
    from cue_sfda.evaluation import predict_volume
    from cue_sfda.method.uncertainty import pseudo_label_quality

    path = directory / 'quality_selection.json'
    if path.is_file():
        payload = json.loads(path.read_text(encoding='utf-8'))
        if payload.get('source_sha256') != cfg['dwi_training']['source_checkpoint_sha256']:
            raise ValueError('Quality selection source mismatch')
        scores = payload['scores']
    else:
        store = TargetVolumeStore(runtime.patch_size, cache_size=1)
        scores = {}
        runtime.model.eval()
        with torch.inference_mode():
            for case in train_cases:
                image, _ = store.reader.read_images([str(case.image_path)])
                probability = predict_volume(runtime, image, store.normalizer, cfg)
                if not np.isfinite(probability).all():
                    raise FloatingPointError(f'Nonfinite quality prediction: {case.name}')
                raw = int((probability >= 0.5).sum())
                filtered = int((probability >= 0.75).sum())
                scores[case.name] = {'raw_foreground': raw,
                                     'high_confidence_foreground': filtered,
                                     'quality': pseudo_label_quality(raw, filtered, 64)}
        _write_json(directory, 'quality_selection.json',
                    {'source_sha256': cfg['dwi_training']['source_checkpoint_sha256'],
                     'gt_used': False, 'scores': scores})
    if set(scores) != {case.name for case in train_cases}:
        raise ValueError('Quality selection does not cover all adaptation cases')
    ranked = sorted(range(len(train_cases)),
                    key=lambda i: (-scores[train_cases[i].name]['quality'], train_cases[i].name))
    high = [i for i in ranked[:59]
            if scores[train_cases[i].name]['raw_foreground'] >= 64
            and scores[train_cases[i].name]['quality'] > 0]
    selected = set(high)
    low = [i for i in range(len(train_cases)) if i not in selected]
    if not high or not low:
        raise ValueError(f'High/low quality sampling is undefined: high={len(high)} low={len(low)}')
    return high, low


def _state(runtime, frozen, exp, cfg, iteration, score, stop, sample_rng):
    import numpy as np
    import torch

    return {'arm': VARIANT, 'iteration': iteration, 'Dice': score,
            'student': [runtime.embedding.detach().cpu().clone()],
            'frozen_adapter': frozen,
            'optimizer': exp.optimizer.state_dict(), 'scheduler': None,
            'teacher': exp.teacher.state_dict(), 'ema_updates': exp.teacher.update_count,
            'amp_scaler': exp.scaler.state_dict(), 'optimizer_steps': exp.successful_steps,
            'seen_patches': exp.seen_patches,
            'effective_patches': exp.effective_patches,
            'sample_rng': sample_rng.getstate(),
            'view_rng': exp.views.generator.get_state(),
            'view_python_rng': exp.views.python_generator.getstate(),
            'numpy_rng': np.random.get_state(), 'python_rng': random.getstate(),
            'torch_rng': torch.get_rng_state(),
            'cuda_rng': torch.cuda.get_rng_state_all() if runtime.device.type == 'cuda' else [],
            'best': stop.best, 'stale': stop.stale, 'config': cfg,
            'initialization_sha256': cfg['dwi_training']['source_checkpoint_sha256']}


REQUIRED = ('arm', 'iteration', 'Dice', 'student', 'frozen_adapter', 'optimizer',
            'scheduler', 'teacher', 'ema_updates', 'amp_scaler', 'optimizer_steps',
            'seen_patches', 'effective_patches',
            'sample_rng', 'view_rng', 'view_python_rng', 'numpy_rng', 'python_rng',
            'torch_rng', 'cuda_rng', 'best', 'stale', 'config', 'initialization_sha256')


def _restore(path, runtime, frozen, exp, stop, sample_rng, source_hash):
    import numpy as np
    import torch

    state = torch.load(path, map_location='cpu', weights_only=False)
    if (not set(REQUIRED).issubset(state) or state['arm'] != VARIANT or
            state['initialization_sha256'] != source_hash or
            not 180 <= state['iteration'] <= 480):
        raise ValueError('Incompatible latest prompt checkpoint')
    if len(state['frozen_adapter']) != len(frozen) or any(
            not torch.equal(a, b) for a, b in zip(state['frozen_adapter'], frozen, strict=True)):
        raise ValueError('Frozen step-180 adapters differ from checkpoint')
    with torch.no_grad():
        runtime.embedding.copy_(state['student'][0])
        for parameter, teacher in zip(exp.teacher.teacher_parameters, state['teacher'], strict=True):
            parameter.copy_(teacher)
    exp.optimizer.load_state_dict(state['optimizer'])
    exp.scaler.load_state_dict(state['amp_scaler'])
    exp.successful_steps = int(state['optimizer_steps'])
    exp.seen_patches = int(state['seen_patches'])
    exp.effective_patches = int(state['effective_patches'])
    exp.teacher.update_count = int(state['ema_updates'])
    sample_rng.setstate(state['sample_rng'])
    exp.views.generator.set_state(state['view_rng'])
    exp.views.python_generator.setstate(state['view_python_rng'])
    np.random.set_state(state['numpy_rng'])
    random.setstate(state['python_rng'])
    torch.set_rng_state(state['torch_rng'])
    if runtime.device.type == 'cuda':
        torch.cuda.set_rng_state_all(state['cuda_rng'])
    stop.best, stop.stale = float(state['best']), int(state['stale'])
    return int(state['iteration'])


def _analysis(directory, cfg, spec, curve, validation, rows, exp, iteration, high, low):
    _write_json(directory, 'analysis.json', {
        'actual_config': actual_config(cfg, spec), 'curve': curve, 'validation': validation,
        'checkpoints': _checkpoint_inventory(directory), 'sample_metrics': rows,
        'actual_budget': {'iteration': iteration, 'planned_end_iteration': 480,
                          'planned_iterations_after_initialization': 300,
                          'optimizer_steps': exp.successful_steps,
                          'effective_updates': exp.successful_steps,
                          'validation_cases': 44},
        'diagnostics': {'selection_split': 'validation', 'quality_gt_used': False,
                        'high_cases': len(high), 'low_cases': len(low),
                        'source_sha256': cfg['dwi_training']['source_checkpoint_sha256'],
                        'seen_patches': exp.seen_patches,
                        'effective_patches': exp.effective_patches,
                        'effective_supervision_fraction': (
                            exp.effective_patches / exp.seen_patches
                            if exp.seen_patches else None),
                        'prompt_only': True,
                        'historical_K1_cache_available': False,
                        'method_limitation': 'P1 diagnostic; not historical K1 A arm'}})


def run_training(stage: str) -> None:
    import numpy as np
    import torch
    from cue_sfda.engine.ema_self_training import EMASelfTrainingExperiment
    from lab_checkpoint import atomic_checkpoint
    from lab_stop import EarlyStop

    directory, job = _setup()
    cfg, initial, train_cases, validation_cases, labels, source_hash = _configuration(directory, job)
    torch.manual_seed(42)
    np.random.seed(42)
    random.seed(42)
    runtime, frozen = _prompt_runtime(cfg, initial, directory)
    initial_prompt = runtime.embedding.detach().clone()
    if stage == 'evaluate':
        best = torch.load(directory / 'best.ckpt', map_location='cpu', weights_only=False)
        if best.get('arm') != VARIANT or best.get('initialization_sha256') != source_hash:
            raise ValueError('Prompt best checkpoint does not match job')
        with torch.no_grad():
            runtime.embedding.copy_(best['student'][0])
        validation, rows = validate_44(runtime, cfg, validation_cases, labels)
        _write_json(directory, 'validation.json', validation)
        analysis = json.loads((directory / 'analysis.json').read_text(encoding='utf-8'))
        analysis['validation'] = validation
        analysis['sample_metrics'] = rows
        analysis['checkpoints'] = _checkpoint_inventory(directory)
        analysis['diagnostics']['independent_evaluation'] = True
        _write_json(directory, 'analysis.json', analysis)
        _safe_cleanup(directory, 'successful independent evaluation')
        return
    if stage != 'train':
        raise ValueError(f'Unknown training stage: {stage}')
    exp = EMASelfTrainingExperiment(cfg, runtime, train_cases, logger=None)
    exp.seen_patches = 0
    exp.effective_patches = 0
    stop = EarlyStop()
    stop.patient = 8
    sample_rng = random.Random(42)
    latest = directory / 'latest.ckpt'
    curve_path = directory / 'validation_curve.jsonl'
    curve = [json.loads(line) for line in curve_path.read_text().splitlines()] if curve_path.is_file() else []
    if latest.is_file():
        completed = _restore(latest, runtime, frozen, exp, stop, sample_rng, source_hash)
        if not (directory / 'best.ckpt').is_file():
            raise FileNotFoundError('Valid latest exists but selected best checkpoint is missing')
        if completed > 180 and not (directory / 'quality_selection.json').is_file():
            raise FileNotFoundError('Fixed quality selection is missing on resume')
        if not curve or curve[-1]['step'] != completed or not (directory / 'analysis.json').is_file():
            validation, rows = validate_44(runtime, cfg, validation_cases, labels)
            if not curve or curve[-1]['step'] != completed:
                curve.append({'step': completed, **validation})
                with curve_path.open('a', encoding='utf-8') as stream:
                    print(json.dumps(curve[-1], allow_nan=False), file=stream)
            _analysis(directory, cfg, job, curve, validation, rows, exp, completed, [], [])
    else:
        completed = 180
        baseline, rows = validate_44(runtime, cfg, validation_cases, labels)
        snapshot = _state(runtime, frozen, exp, cfg, completed, baseline['Dice'], stop, sample_rng)
        snapshot['best'], snapshot['stale'] = baseline['Dice'], 0
        stop.update(baseline['Dice'], lambda path: atomic_checkpoint(directory / path, snapshot, REQUIRED))
        atomic_checkpoint(latest, _state(runtime, frozen, exp, cfg, completed,
                                         baseline['Dice'], stop, sample_rng), REQUIRED)
        curve.append({'step': completed, **baseline})
        with curve_path.open('a', encoding='utf-8') as stream:
            print(json.dumps(curve[-1], allow_nan=False), file=stream)
        _analysis(directory, cfg, job, curve, baseline, rows, exp, completed, [], [])
    if completed >= 480 or stop.stale >= stop.patient:
        _safe_cleanup(directory, 'completed training retry')
        return
    high, low = _quality_partition(runtime, cfg, train_cases, directory)
    for iteration in range(completed + 1, 481):
        group = high if sample_rng.random() < 0.75 else low
        case_index = sample_rng.choice(group)
        partner_index = sample_rng.randrange(len(train_cases))
        row = exp.train_iteration(train_cases[case_index], train_cases[partner_index])
        if exp.successful_steps == 1:
            prompt_delta = float((runtime.embedding.detach() - initial_prompt).norm())
            row['first_prompt_delta_norm'] = prompt_delta
            if not np.isfinite(prompt_delta) or prompt_delta <= 0:
                raise FloatingPointError('First effective update did not change the soft prompt')
        exp.seen_patches += int(row['patches'])
        exp.effective_patches += int(row['effective_patches'])
        row.update(iteration=iteration, sampled_group='high' if group is high else 'low')
        with (directory / 'iterations.jsonl').open('a', encoding='utf-8') as stream:
            print(json.dumps(row, allow_nan=False), file=stream)
        if iteration % 30:
            continue
        validation, rows = validate_44(runtime, cfg, validation_cases, labels)
        snapshot = _state(runtime, frozen, exp, cfg, iteration, validation['Dice'], stop, sample_rng)
        snapshot['best'], snapshot['stale'] = validation['Dice'], 0
        stopped = stop.update(validation['Dice'], lambda path: atomic_checkpoint(
            directory / path, snapshot, REQUIRED))
        atomic_checkpoint(latest, _state(runtime, frozen, exp, cfg, iteration,
                                         validation['Dice'], stop, sample_rng), REQUIRED)
        curve.append({'step': iteration, **validation})
        with curve_path.open('a', encoding='utf-8') as stream:
            print(json.dumps(curve[-1], allow_nan=False), file=stream)
        _analysis(directory, cfg, job, curve, validation, rows, exp, iteration, high, low)
        print(f'{VARIANT} iteration={iteration} Dice={validation["Dice"]:.6f} '
              f'best={stop.best:.6f} updates={exp.successful_steps}', flush=True)
        if stopped:
            break
    if exp.successful_steps == 0:
        raise RuntimeError('No effective soft prompt optimizer updates; see analysis.json')
    _safe_cleanup(directory, 'successful training completion')
