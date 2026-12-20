"""Offline 101/44 validation of archived step-180 DWI checkpoints.

This entry is deliberately limited to zero-update controls.  The archived
checkpoints are retained once as versioned local input assets.  All files
created by this entry stay inside LAB_DIR.
"""

from __future__ import annotations

import atexit
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import sys


SOURCES = {
    'common_180': (
        'common_180',
        'K3_R3',
    ),
    'historical_K1_180': (
        'historical_K1_180',
        'K1',
    ),
}
ASSETS = Path('/home/ubuntu/zy/pythoncode/sfda/CUE-SFDA-Stage1/assets/dwi_reference')
TEMPORARIES = ('best.ckpt.writing', 'latest.ckpt.writing',
               'analysis.json.writing', 'validation.json.writing',
               'train_validation.json.writing', 'resolved_config.json.writing',
               'quality_selection.json.writing')


def is_dwi_job() -> bool:
    directory = os.environ.get('LAB_DIR')
    if not directory:
        return False
    job = Path(directory) / 'job.json'
    return job.is_file() and json.loads(job.read_text())['params'].get('task') == 'dwi_reference_baseline'


def _sha(path: Path) -> str:
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def _write_json(directory: Path, name: str, value: object) -> None:
    temporary = directory / (name + '.writing')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')
    os.replace(temporary, directory / name)


def _cleanup(directory: Path, reason: str) -> None:
    removed = 0
    for name in TEMPORARIES:
        path = directory / name
        if path.is_symlink() or not path.is_file():
            continue
        released = path.stat().st_size
        path.unlink()
        removed += 1
        with (directory / 'cleanup.jsonl').open('a', encoding='utf-8') as stream:
            print(json.dumps({'file': name, 'reason': reason,
                              'released_bytes': released,
                              'retained': ['best.ckpt', 'latest.ckpt']}), file=stream)
    if not removed:
        with (directory / 'cleanup.jsonl').open('a', encoding='utf-8') as stream:
            print(json.dumps({'file': None, 'reason': reason,
                              'released_bytes': 0,
                              'retained': ['best.ckpt', 'latest.ckpt']}), file=stream)


def _safe_cleanup(directory: Path, reason: str) -> None:
    try:
        _cleanup(directory, reason)
    except Exception as exc:
        print(f'Cleanup failed without changing stage result: {exc}', file=sys.stderr)


def _setup():
    requested = Path(os.environ['LAB_DIR'])
    if requested.is_symlink():
        raise ValueError('LAB_DIR cannot be a symlink')
    directory = requested.resolve(strict=True)
    job = json.loads((directory / 'job.json').read_text(encoding='utf-8'))
    spec = job.get('spec', job)
    params = spec['params']
    if (set(params) != {'task', 'source', 'learning_rate', 'training_budget'} or
            params['task'] != 'dwi_reference_baseline' or params['source'] not in SOURCES):
        raise ValueError('Unexpected DWI baseline parameters')
    if params['learning_rate'] != 0 or params['training_budget'] != 0:
        raise ValueError('Zero-update baseline must have zero training budget')
    if spec.get('dataset_split_hash') != _sha(Path('/data/hilab/datasets/WCH_MRI145/DWI/split.json')):
        raise ValueError('DWI split hash differs from job')
    for key in list(os.environ):
        if key.lower().endswith('_proxy'):
            del os.environ[key]
    os.environ.update(HF_HUB_OFFLINE='1', HF_DATASETS_OFFLINE='1',
                      TRANSFORMERS_OFFLINE='1', HF_HUB_DISABLE_TELEMETRY='1',
                      WANDB_MODE='disabled', XDG_CACHE_HOME=str(directory / 'cache'),
                      TMPDIR=str(directory))
    _cleanup(directory, 'retry of owned incomplete write')
    atexit.register(_safe_cleanup, directory, 'stage exit after incomplete write')
    return directory, spec, params['source']


def actual_config(cfg: dict, spec: dict) -> dict:
    """Preserve the resolved model configuration and expose scheduler identity fields."""
    result = deepcopy(cfg)
    result['method_config'] = result.pop('method')
    for key in ('method', 'seed', 'dataset_split_hash', 'initialization_hash'):
        result[key] = spec[key]
    result['learning_rate'] = spec['params']['learning_rate']
    result['training_budget'] = spec['params']['training_budget']
    return result


def _resources(source: str, job: dict):
    import io
    import torch
    from cue_sfda.data import load_split

    basename, expected_arm = SOURCES[source]
    manifest = json.loads((ASSETS / 'manifest.json').read_text(encoding='utf-8'))
    checkpoint = ASSETS / f'{basename}.ckpt'
    contract = ASSETS / f'{basename}_contract.json'
    if not checkpoint.is_file() or not contract.is_file():
        raise FileNotFoundError(f'Missing retained step-180 source: {basename}')
    raw = checkpoint.read_bytes()
    initial_hash = hashlib.sha256(raw).hexdigest()
    if manifest[source]['sha256'] != initial_hash:
        raise ValueError('Retained source does not match its provenance manifest')
    if job.get('initialization_hash') != initial_hash:
        raise ValueError('Initialization hash differs from archived checkpoint')
    initial = torch.load(io.BytesIO(raw), map_location='cpu', weights_only=True)
    if initial.get('arm') != expected_arm or initial.get('iteration') != 180:
        raise ValueError('Archived checkpoint is not the selected step-180 source')
    cfg = json.loads(contract.read_text(encoding='utf-8'))
    cfg = deepcopy(cfg)
    cfg['experiment']['gpu_id'] = 0
    cfg['dwi_baseline'] = {'source': source, 'checkpoint_path': str(checkpoint),
                           'initialization_sha256': initial_hash,
                           'selection_split': 'validation', 'updates': 0}
    if cfg['model']['prompt'] != 'liver cancer':
        raise ValueError('Archived prompt differs from fixed protocol')
    if tuple(cfg['data']['patch_size']) != (192, 192, 192):
        raise ValueError('Archived patch size differs from fixed protocol')
    split = Path(cfg['data']['split_json'])
    train_cases, validation_cases = load_split(cfg['data']['image_dir'], split)
    if (len(train_cases), len(validation_cases)) != (101, 44):
        raise ValueError('Expected 101 adaptation and 44 validation cases')
    labels = Path(cfg['data']['image_dir']).parent / 'labels'
    for case in validation_cases:
        if not (labels / case.name).is_file():
            raise FileNotFoundError(f'Missing validation label: {case.name}')
    model_dir = Path(cfg['model']['model_dir'])
    for name in ('checkpoint_final.pth', 'plans.json'):
        if not (model_dir / name).is_file():
            raise FileNotFoundError(f'Missing local VoxTell resource: {model_dir / name}')
    prompt_cache = ASSETS / 'liver_cancer_embedding.bin'
    if not prompt_cache.is_file():
        raise FileNotFoundError(f'Missing cached fixed prompt embedding: {prompt_cache}')
    if _sha(prompt_cache) != manifest['prompt_embedding']['sha256']:
        raise ValueError('Retained fixed prompt does not match its provenance manifest')
    cfg['dwi_baseline'].update(prompt_cache_path=str(prompt_cache),
                               prompt_cache_sha256=_sha(prompt_cache),
                               pretrained_sha256=_sha(model_dir / 'checkpoint_final.pth'),
                               plans_sha256=_sha(model_dir / 'plans.json'),
                               split_sha256=_sha(split))
    return cfg, initial, validation_cases, labels, initial_hash


def _runtime(cfg: dict, initial: dict, directory: Path):
    import torch
    from cue_sfda.modeling.voxtell import build_runtime, _prompt_cache_path

    cache_dir = directory / 'cache'
    cache_dir.mkdir(exist_ok=True)
    prompt_cache = _prompt_cache_path(cache_dir, 'liver cancer',
                                     Path(cfg['model']['text_encoder']))
    source = Path(cfg['dwi_baseline']['prompt_cache_path'])
    temporary = prompt_cache.with_name(prompt_cache.name + '.writing')
    if prompt_cache.is_symlink() or temporary.is_symlink():
        raise ValueError('Prompt cache cannot be a symlink')
    if prompt_cache.is_file() and _sha(prompt_cache) != cfg['dwi_baseline']['prompt_cache_sha256']:
        raise ValueError('Existing group prompt cache hash mismatch')
    try:
        if not prompt_cache.is_file():
            shutil.copyfile(source, temporary)
            if _sha(temporary) != cfg['dwi_baseline']['prompt_cache_sha256']:
                raise ValueError('Copied prompt cache hash mismatch')
            os.replace(temporary, prompt_cache)
        runtime = build_runtime(cfg, cache_dir)
    finally:
        for path in (temporary, prompt_cache):
            try:
                if path.is_file() and not path.is_symlink():
                    released = path.stat().st_size
                    path.unlink()
                    with (directory / 'cleanup.jsonl').open('a', encoding='utf-8') as stream:
                        print(json.dumps({'file': str(path.relative_to(directory)),
                                          'reason': 'fixed prompt loaded into runtime',
                                          'released_bytes': released,
                                          'retained': ['best.ckpt', 'latest.ckpt']}), file=stream)
            except Exception as exc:
                print(f'Prompt cache cleanup failed without changing stage result: {exc}',
                      file=sys.stderr)
    if len(runtime.trainable_parameters) != len(initial['student']):
        raise ValueError('Archived adapter count differs from current model')
    with torch.no_grad():
        for parameter, saved in zip(runtime.trainable_parameters, initial['student'], strict=True):
            if parameter.shape != saved.shape:
                raise ValueError('Archived adapter tensor shape mismatch')
            parameter.copy_(saved)
    return runtime


def validate_44(runtime, cfg: dict, cases, labels: Path):
    """Use the current VoxTell preprocessing and sliding-window predictor."""
    import numpy as np
    import torch
    from cue_sfda.data import TargetVolumeStore
    from cue_sfda.evaluation import binary_metrics_full, predict_volume

    store = TargetVolumeStore(runtime.patch_size, cache_size=1)
    threshold = float(cfg['evaluation']['threshold'])
    label_value = int(cfg['evaluation']['label_value'])
    rows = []
    runtime.model.eval()
    with torch.inference_mode():
        for case in cases:
            image, props = store.reader.read_images([str(case.image_path)])
            label, label_props = store.reader.read_seg(str(labels / case.name))
            spacing = tuple(float(x) for x in props['spacing'])
            if image.shape != label.shape or not np.allclose(spacing, label_props['spacing']):
                raise ValueError(f'Validation geometry mismatch: {case.name}')
            probability = predict_volume(runtime, image, store.normalizer, cfg)
            if not np.isfinite(probability).all():
                raise FloatingPointError(f'Non-finite prediction: {case.name}')
            predicted = probability >= threshold
            truth = label[0] == label_value
            if predicted.shape != truth.shape:
                raise ValueError(f'Prediction geometry mismatch: {case.name}')
            metrics = binary_metrics_full(predicted, truth, spacing=spacing)
            overlap = int((predicted & truth).sum())
            predicted_count = int(predicted.sum())
            truth_count = int(truth.sum())
            total = predicted_count + truth_count
            foreground_union = int((predicted | truth).sum())
            foreground_iou = overlap / foreground_union if foreground_union else 1.0
            background_union = predicted.size - overlap
            background_iou = ((predicted.size - foreground_union) / background_union
                              if background_union else 1.0)
            diagonal = float(np.linalg.norm(np.multiply(predicted.shape, spacing)))
            rows.append({'case': case.name, 'Dice': 2 * overlap / total if total else 1.0,
                         'mIoU': float((foreground_iou + background_iou) / 2),
                         'Precision': overlap / predicted_count if predicted_count else float(not truth_count),
                         'Recall': overlap / truth_count if truth_count else 1.0,
                         'HD95': float(diagonal if np.isinf(metrics['hd95']) else metrics['hd95']),
                         'ASD': float(diagonal if np.isinf(metrics['asd']) else metrics['asd']),
                         'empty_prediction': int(predicted_count == 0),
                         'predicted_voxels': predicted_count,
                         'predicted_volume_mm3': float(predicted_count * np.prod(spacing))})
    summary = {key: float(np.mean([row[key] for row in rows]))
               for key in ('Dice', 'mIoU', 'Precision', 'Recall', 'HD95', 'ASD')}
    summary.update(cases=len(rows), empty_predictions=sum(row['empty_prediction'] for row in rows),
                   mean_predicted_voxels=float(np.mean([row['predicted_voxels'] for row in rows])),
                   mean_predicted_volume_mm3=float(np.mean([row['predicted_volume_mm3'] for row in rows])))
    return summary, rows


def _checkpoint_state(runtime, cfg: dict, score: float, source_hash: str):
    import numpy as np
    import torch

    optimizer = torch.optim.AdamW(runtime.trainable_parameters,
                                  lr=float(cfg['train']['learning_rate']),
                                  weight_decay=float(cfg['train']['weight_decay']))
    return {'arm': cfg['dwi_baseline']['source'], 'iteration': 180, 'Dice': score,
            'student': [p.detach().cpu().clone() for p in runtime.trainable_parameters],
            'embedding': runtime.embedding.detach().cpu().clone(),
            'optimizer': optimizer.state_dict(), 'scheduler': None,
            'teacher': None, 'ema_updates': 0, 'amp_scaler': None,
            'numpy_rng': np.random.get_state(), 'python_rng': random.getstate(),
            'torch_rng': torch.get_rng_state(),
            'cuda_rng': torch.cuda.get_rng_state_all() if runtime.device.type == 'cuda' else [],
            'best': score, 'stale': 0, 'config': cfg,
            'initialization_sha256': source_hash, 'optimizer_steps': 0}


def _checkpoint_inventory(directory: Path):
    import torch

    inventory = {}
    for name in ('best.ckpt', 'latest.ckpt'):
        path = directory / name
        if not path.is_file():
            continue
        state = torch.load(path, map_location='cpu', weights_only=False)
        inventory[name] = {'path': str(path), 'sha256': _sha(path),
                           'step': int(state['iteration']), 'Dice': float(state['Dice'])}
    return inventory


def run_baseline(stage: str) -> None:
    import torch
    from lab_checkpoint import atomic_checkpoint
    from lab_stop import EarlyStop

    directory, job, source = _setup()
    cfg, initial, cases, labels, source_hash = _resources(source, job)
    cfg['dwi_baseline']['entry_sha256'] = {
        name: _sha(Path(__file__).resolve().parent / name)
        for name in ('train.py', 'evaluate.py', 'lab_dwi_baseline.py')}
    cfg['dwi_baseline']['code_version'] = hashlib.sha256(json.dumps(
        cfg['dwi_baseline']['entry_sha256'], sort_keys=True).encode()).hexdigest()
    cfg['dwi_baseline']['python'] = sys.executable
    _write_json(directory, 'resolved_config.json', cfg)
    runtime = _runtime(cfg, initial, directory)
    if stage == 'train':
        required = ('arm', 'iteration', 'Dice', 'student', 'embedding', 'optimizer',
                    'scheduler', 'teacher', 'numpy_rng', 'python_rng', 'torch_rng',
                    'cuda_rng', 'best', 'stale', 'config', 'initialization_sha256')
        best_path, latest_path = directory / 'best.ckpt', directory / 'latest.ckpt'
        if best_path.is_file() and not latest_path.is_file():
            saved_best = torch.load(best_path, map_location='cpu', weights_only=False)
            if (saved_best.get('initialization_sha256') != source_hash or
                    saved_best.get('arm') != source or saved_best.get('iteration') != 180):
                raise ValueError('Incompatible best checkpoint; preserving existing files')
            atomic_checkpoint(latest_path, saved_best, required)
        previous = None
        if latest_path.is_file():
            previous = torch.load(latest_path, map_location='cpu', weights_only=False)
            if (previous.get('initialization_sha256') != source_hash or
                    previous.get('arm') != source or previous.get('iteration') != 180):
                raise ValueError('Incompatible latest checkpoint; preserving existing files')
            if not best_path.is_file():
                atomic_checkpoint(best_path, previous, required)
            if (directory / 'analysis.json').is_file():
                return
        validation, rows = validate_44(runtime, cfg, cases, labels)
        _write_json(directory, 'train_validation.json', validation)
        stop = EarlyStop()
        if previous is not None:
            stop.best, stop.stale = float(previous['best']), int(previous['stale'])
        snapshot = _checkpoint_state(runtime, cfg, validation['Dice'], source_hash)
        stopped = stop.update(validation['Dice'], lambda path: atomic_checkpoint(
            directory / path, snapshot, required))
        if previous is None and (stopped or stop.best != validation['Dice']):
            raise ValueError('Unexpected zero-update early-stop state')
        snapshot['best'], snapshot['stale'] = stop.best, stop.stale
        atomic_checkpoint(latest_path, snapshot, required)
        analysis = {'actual_config': actual_config(cfg, job),
                    'curve': [{'step': 180, **validation}],
                    'validation': validation, 'checkpoints': _checkpoint_inventory(directory),
                    'sample_metrics': rows,
                    'actual_budget': {'optimizer_steps': 0, 'effective_updates': 0,
                                      'validation_cases': 44,
                                      'source_iteration': 180},
                    'diagnostics': {'selection_split': 'validation',
                                    'adaptation_cases': 101, 'validation_cases': 44,
                                    'archived_source': cfg['dwi_baseline']['checkpoint_path'],
                                    'source_sha256': source_hash,
                                    'no_adaptation_labels_read': True}}
        _write_json(directory, 'analysis.json', analysis)
    elif stage == 'evaluate':
        best = torch.load(directory / 'best.ckpt', map_location='cpu', weights_only=False)
        if (best.get('arm') != source or best.get('initialization_sha256') != source_hash or
                best.get('iteration') != 180):
            raise ValueError('Best checkpoint does not match DWI baseline job')
        with torch.no_grad():
            for parameter, saved in zip(runtime.trainable_parameters, best['student'], strict=True):
                if parameter.shape != saved.shape:
                    raise ValueError('Best adapter shape mismatch')
                parameter.copy_(saved)
        validation, rows = validate_44(runtime, cfg, cases, labels)
        _write_json(directory, 'validation.json', validation)
        analysis_path = directory / 'analysis.json'
        analysis = json.loads(analysis_path.read_text(encoding='utf-8'))
        analysis['validation'] = validation
        analysis['sample_metrics'] = rows
        analysis['checkpoints'] = _checkpoint_inventory(directory)
        analysis['diagnostics']['independent_evaluation'] = True
        _write_json(directory, 'analysis.json', analysis)
    else:
        raise ValueError(f'Unknown DWI baseline stage: {stage}')
    _safe_cleanup(directory, 'successful stage completion')
