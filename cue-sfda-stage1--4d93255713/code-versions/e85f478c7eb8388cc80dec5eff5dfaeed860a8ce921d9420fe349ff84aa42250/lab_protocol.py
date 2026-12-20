import csv
import json
import os
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parent
SPLIT = ROOT / 'analysis/hierarchical_dice_self_training/internal_split.csv'
SHARED = Path('/home/ubuntu/.local/state/codex-lab/projects/4d93255713993ffeaa159efe3dd1f4ee959003ea4e0c6f06f418b336f04fad71/20261216-181259-8d53ae724c/round-002-vv4u62xa/job-1')
# Keep the legacy helper modules (``common``, ``views``) importable while also
# exposing ``divide_conquer`` as a namespace package from the project root.
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT / 'scripts/divide_conquer'))


def setup():
    directory = Path(os.environ['LAB_DIR']).resolve(strict=True)
    for key in list(os.environ):
        if key.lower().endswith('_proxy'):
            del os.environ[key]
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
                      HF_HUB_DISABLE_TELEMETRY='1', WANDB_MODE='disabled',
                      XDG_CACHE_HOME=str(directory / 'cache'),
                      MPLCONFIGDIR=str(directory / 'mpl'), TMPDIR=str(directory))
    params = json.loads((directory / 'job.json').read_text())['params']
    if not isinstance(params, dict) or set(params) - {'arm'}:
        raise ValueError('Expected only arm in job params')
    arm = params.get('arm', 'K0')
    if arm not in ('K3_R2', 'K5_R2', 'K3_R3', 'K5_R3',
                   'K3_R4', 'K5_R4', 'K3_R5', 'K4', 'K5_R5', 'K5_R1',
                   'K6', 'K6_visual_only', 'K1_compute_control'):
        raise ValueError(f'Unsupported arm: {arm}')
    return directory, arm


def partitions():
    with SPLIT.open(newline='') as source:
        rows = list(csv.DictReader(source))
    names = {row['case_id'] for row in rows}
    if len(names) != 101 or len(rows) != 101 or any(
        Path(name).name != name or not name.endswith('.nii.gz') for name in names
    ):
        raise ValueError('Invalid or overlapping internal split')
    fit, validation = [
        sorted(row['case_id'] for row in rows if row['split'] == group)
        for group in ('fit', 'validation')
    ]
    if (len(fit), len(validation)) != (81, 20):
        raise ValueError('Expected Fit81/Validation20')
    return fit, validation


def config(training):
    import common
    from cue_sfda.modeling.voxtell import _prompt_cache_path

    cfg = common.config()
    model = cfg['model']
    prompts = cfg['method']['routing_prompts'] if training else [model['prompt']]
    weights = Path(model['model_dir'])
    files = [weights / 'checkpoint_final.pth', weights / 'plans.json']
    files.extend(_prompt_cache_path(common.EMBED, prompt, Path(model['text_encoder']))
                 for prompt in set(prompts + [model['prompt']]))
    for path in files:
        if not path.is_file():
            raise FileNotFoundError(f'Required local VoxTell resource missing: {path}')
    cfg['intervention'] = dict(dual=False, sampling='high', curriculum=False,
                               high_directions=False, high_weak=False, fn_gate=False)
    cfg['train'].update(iterations=480, warmup=180, extra_every=3, extra_weight=0.5)
    return cfg


def validate(runtime, cfg, full=False, per_case=None):
    import numpy as np
    import torch
    from cue_sfda.data import TargetVolumeStore
    from cue_sfda.evaluation import binary_metrics_full, predict_volume

    store = TargetVolumeStore(runtime.patch_size, cache_size=1)
    images = Path(cfg['data']['image_dir'])
    results = []
    previous = runtime.model.training
    runtime.model.eval()
    try:
        with torch.no_grad():
            for name in partitions()[1]:
                image, props = store.reader.read_images([str(images / name)])
                label, geometry = store.reader.read_seg(str(images.parent / 'labels' / name))
                spacing = tuple(props['spacing'])
                if image.shape != label.shape or not np.allclose(spacing, geometry['spacing']):
                    raise ValueError('Mismatched validation geometry')
                probability = predict_volume(runtime, image, store.normalizer, cfg)
                if not np.isfinite(probability).all():
                    raise FloatingPointError('Invalid validation prediction')
                prediction, truth = probability >= 0.5, label[0] == 1
                if prediction.shape != truth.shape:
                    raise ValueError('Prediction shape mismatch')
                overlap = int((prediction & truth).sum())
                total = int(prediction.sum() + truth.sum())
                row = {'Dice': 2 * overlap / total if total else 1.0}
                if per_case is not None:
                    predicted, actual = int(prediction.sum()), int(truth.sum())
                    per_case.append(dict(index=len(results), Dice=row['Dice'], predicted=predicted,
                                         precision=overlap / predicted if predicted else float(not actual),
                                         recall=overlap / actual if actual else 1.0))
                if full:
                    scores = binary_metrics_full(prediction, truth, spacing=spacing)
                    union = total - overlap
                    background = prediction.size - overlap
                    fg_iou = overlap / union if union else 1.0
                    bg_iou = (prediction.size - union) / background if background else 1.0
                    row['mIoU'] = (fg_iou + bg_iou) / 2
                    diagonal = np.linalg.norm(np.multiply(prediction.shape, spacing))
                    for key in ('HD95', 'ASD'):
                        value = scores[key.lower()]
                        row[key] = diagonal if np.isinf(value) else value
                results.append(row)
    finally:
        runtime.model.train(previous)
    return {key: float(np.mean([row[key] for row in results])) for key in results[0]}
