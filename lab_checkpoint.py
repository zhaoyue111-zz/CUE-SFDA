import json
import os
from pathlib import Path
import random

import numpy as np
import torch


def atomic_checkpoint(path, state, required):
    path = Path(path)
    temporary = path.with_name(path.name + '.writing')
    try:
        torch.save(state, temporary)
        checked = torch.load(temporary, map_location='cpu', weights_only=False)
        if not set(required).issubset(checked) or checked['iteration'] != state['iteration']:
            raise ValueError('Incomplete checkpoint write')
        os.replace(temporary, path)
    finally:
        if temporary.is_file() and not temporary.is_symlink():
            released = temporary.stat().st_size
            temporary.unlink()
            with (path.parent / 'cleanup.jsonl').open('a') as stream:
                print(json.dumps(dict(file=temporary.name, reason='incomplete checkpoint write',
                                      released_bytes=released, retained=['best.ckpt', 'latest.ckpt'])), file=stream)


def cleanup_owned(directory):
    directory = Path(directory)
    for name in ('best.ckpt.writing', 'latest.ckpt.writing', 'checkpoint_status.json.writing'):
        path = directory / name
        if path.is_file() and not path.is_symlink():
            released = path.stat().st_size
            path.unlink()
            with (directory / 'cleanup.jsonl').open('a') as stream:
                print(json.dumps(dict(file=name, reason='stale owned temporary',
                                      released_bytes=released, retained=['best.ckpt', 'latest.ckpt'])), file=stream)
    prediction_dir = directory / 'reference_predictions'
    if prediction_dir.is_dir() and not prediction_dir.is_symlink():
        for path in prediction_dir.iterdir():
            if (path.name.endswith('.npz.writing.npz') and path.is_file()
                    and not path.is_symlink()):
                released = path.stat().st_size
                path.unlink()
                with (directory / 'cleanup.jsonl').open('a') as stream:
                    print(json.dumps(dict(file=str(path.relative_to(directory)),
                                          reason='incomplete owned reference cache',
                                          released_bytes=released,
                                          retained=['best.ckpt', 'latest.ckpt'])), file=stream)


def latest_state(trainer, iteration, score, stop, high_generator, low_generator, contract):
    return dict(arm=trainer.cfg['arm'], iteration=iteration, Dice=score, contract=contract,
                student=[parameter.detach().cpu() for parameter in trainer.rt.trainable_parameters],
                optimizer=trainer.opt.state_dict(), scheduler=None,
                teacher=trainer.teacher.state_dict(), teacher_updates=trainer.teacher.update_count,
                scale=trainer.scale, initial_counts=trainer.initial_counts,
                steps=trainer.steps, shared_steps=trainer.shared_steps,
                correction_steps=trainer.correction_steps,
                high_rng=high_generator.getstate(), low_rng=low_generator.getstate(),
                torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state(),
                numpy_rng=np.random.get_state(), python_rng=random.getstate(),
                best=stop.best, stale=stop.stale)


def restore(path, trainer, stop, high_generator, low_generator, contract):
    state = torch.load(path, map_location='cpu', weights_only=False)
    if state['arm'] != trainer.cfg['arm'] or state['contract'] != contract:
        raise ValueError('Latest checkpoint contract mismatch')
    with torch.no_grad():
        for parameter, saved in zip(trainer.rt.trainable_parameters, state['student'], strict=True):
            if parameter.shape != saved.shape:
                raise ValueError('Latest checkpoint tensor shape mismatch')
            parameter.copy_(saved)
        for parameter, saved in zip(trainer.teacher.teacher_parameters, state['teacher'], strict=True):
            parameter.copy_(saved)
    trainer.opt.load_state_dict(state['optimizer'])
    trainer.teacher.update_count = state['teacher_updates']
    trainer.scale = state['scale']
    trainer.initial_counts = state['initial_counts']
    trainer.steps = state['steps']
    trainer.shared_steps = state['shared_steps']
    trainer.correction_steps = state['correction_steps']
    high_generator.setstate(state['high_rng'])
    low_generator.setstate(state['low_rng'])
    torch.set_rng_state(state['torch_rng'])
    torch.cuda.set_rng_state(state['cuda_rng'])
    np.random.set_state(state['numpy_rng'])
    random.setstate(state['python_rng'])
    stop.best, stop.stale = state['best'], state['stale']
    return state['iteration']


def record(directory, iteration, score, stop):
    path = Path(directory) / 'checkpoint_status.json'
    temporary = path.with_name(path.name + '.writing')
    temporary.write_text(json.dumps(dict(best_step=best_step(directory), best_Dice=stop.best,
                                        best_path='best.ckpt', latest_step=iteration,
                                        latest_Dice=score, latest_path='latest.ckpt'), indent=2))
    os.replace(temporary, path)


def best_step(directory):
    path = Path(directory) / 'best.ckpt'
    return torch.load(path, map_location='cpu', weights_only=True)['iteration'] if path.is_file() else None
