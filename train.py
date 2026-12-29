import hashlib
import atexit
import json
from pathlib import Path
import random
import subprocess
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent / 'src'))


def fit_cohort(cfg, shared=False):
    import common
    from cue_sfda.data import CaseRecord

    fit, validation = partitions()
    if shared:
        raw = subprocess.run(['git', 'show', 'HEAD:outputs/divide_conquer/shared_cache/manifest.json'],
                             check=True, capture_output=True, text=True).stdout
        rows = json.loads(raw)['rows'][:101]
    else:
        rows = [common.read(common.CACHE / f'{index:03}.json') for index in range(101)]
    if {row['case_id'] for row in rows} != set(fit + validation) or any(
        row['split'] != 'train' or row['index'] != index for index, row in enumerate(rows)
    ):
        raise ValueError('Source cache does not match internal split')
    ranked = sorted(rows, key=lambda row: (row['empty'], -row['quality_score'], row['case_id']))
    selected = [dict(row, group='high') for row in ranked[:59]
                if not row['empty'] and row['case_id'] in fit]
    if not selected:
        raise ValueError('Empty high-quality fit cohort')
    if cfg['arm'] not in ('K0', 'K1', 'K1_compute_control'):
        high_names = {row['case_id'] for row in selected}
        selected.extend(dict(row, group='low') for row in rows
                        if row['case_id'] in fit and row['case_id'] not in high_names)
        if len(selected) != 81:
            raise ValueError('Incomplete Fit81 cohort')
    cases = []
    for row in selected:
        name = row['case_id']
        path = Path(cfg['data']['image_dir']) / name
        cache = common.CACHE / f"{row['index']:03}.npz"
        if common.sha(path) != row['image_sha'] or (not shared and common.sha(cache) != row['sha256']):
            raise ValueError('Source image or mask checksum mismatch')
        cases.append(CaseRecord(name, path))
    return cases, selected


def encode_image(model, image):
    return model.encoder(image)


def extract_mask_embedding(model, skips, text):
    selected = skips[model.selected_decoder_layer].permute(0, 3, 4, 2, 1)
    memory = model.project_bottleneck_embed(selected).flatten(1, 3).transpose(0, 1)
    projected = model.project_text_embed(text.squeeze(2).transpose(0, 1))
    query, _ = model.transformer_decoder(tgt=projected, memory=memory,
                                         pos=model.pos_embed, memory_key_padding_mask=None)
    return query.transpose(0, 1)


def decode_with_mask_embedding(model, skips, query):
    if query.shape[1] != 1:
        raise ValueError('Expected a single semantic query')
    embeddings = [projection(query) for projection in model.project_to_decoder_channels]
    return model.decoder(skips, embeddings)[0]


def audit(trainer):
    import common
    import torch

    runtime = trainer.rt
    model = runtime.model.source_model
    volume, windows = trainer.store.sliding_window(trainer.cases[0], 0.5)
    image = trainer.store.extract_patch(volume, windows[0])[None].to(runtime.device)
    runtime.model.eval()
    with torch.no_grad(), torch.autocast('cuda'):
        expected = runtime.model(image, runtime.embedding)
        skips = encode_image(model, image)
        query = extract_mask_embedding(model, skips, runtime.embedding)
        actual = decode_with_mask_embedding(model, skips, query)
        torch.testing.assert_close(actual, expected, atol=1e-3, rtol=1e-3)
        tensors = [runtime.embedding, *skips, model.pos_embed, query,
                   *(projection(query) for projection in model.project_to_decoder_channels), actual]
        common.write(trainer.d / 'architecture.json', dict(
            order='text, encoder skips, position, conditioned query, scale projections, logits',
            tensors=[(list(value.shape), str(value.dtype)) for value in tensors],
            max_error=float((actual.float() - expected.float()).abs().max())))
        projected = model.project_text_embed(runtime.embedding.squeeze(2).transpose(0, 1))
        common.write(trainer.d / 'VOXTELL_ARCHITECTURE.md', '\n'.join([
            '# VoxTell native patch audit',
            'Shapes and dtypes in forward order (B,C,D,H,W for spatial tensors):',
            *[f'- {name}: {tuple(value.shape)} {value.dtype}' for name, value in zip(
                ['Qwen', *[f'encoder {idx}' for idx in range(len(skips))], 'position',
                 'conditioned query', *[f'projection {idx}' for idx, _ in enumerate(model.project_to_decoder_channels)],
                 'output logits'], tensors, strict=True)],
            f'Projected text (prompt only): {tuple(projected.shape)} {projected.dtype}.',
            'Encoder skips are patch-specific and reusable. Scale 4 is projected and flattened in H,W,D order.',
            'The transformer attends to this memory with the registered positional buffer. Its output is patch- and prompt-specific.',
            'Transfer this query before all five projections. The decoder reverses the list and concatenates multi-head fusion maps at intermediate scales.',
            'Final visual features have the first skip shape, depend on the injected query and contract with projection 0 to give logits.',
            f'Self reinjection max absolute error: {float((actual.float()-expected.float()).abs().max())}.',
        ]))
    runtime.model.train()


def refresh(trainer):
    import numpy as np
    import torch
    import views

    runtime = trainer.rt
    runtime.model.eval()
    folder = trainer.d / 'refreshed'
    folder.mkdir(exist_ok=True)
    embeddings = [views.load_prompt_embedding(trainer.cfg, prompt, views.EMBED, runtime.device)
                  for prompt in trainer.cfg['method']['routing_prompts']]
    with torch.no_grad():
        for case, meta in zip(trainer.cases, trainer.meta, strict=True):
            volume, windows, geometry = trainer.store.sliding_window_with_geometry(case, 0.5)
            args = runtime, trainer.store, volume, windows, geometry
            prompts = np.concatenate([views.predict_group(*args, embedding, True, disable_lora=False)
                                      for embedding in embeddings])
            generator = views.StrongViewGenerator(trainer.cfg['method'], meta['seed'])
            images = views.predict_group(*args, embeddings[0], True, views=generator,
                                         view_count=10, disable_lora=False)
            _, masks = views.derive(images, prompts, geometry['spacing'], runtime.device)
            if meta['group'] == 'low':
                masks['self_prob'] = prompts[0]
            np.savez_compressed(folder / f"{meta['index']:03}.npz", **masks)
    trainer.mask_dir = folder
    trainer.initial_counts.clear()
    if trainer.cfg['arm'] == 'K3_R5':
        from lab_reference import prepare_references
        with torch.no_grad():
            prepare_references(trainer, encode_image, extract_mask_embedding, decode_with_mask_embedding)
    runtime.model.train()


def shared_main(directory, arm, cfg):
    import common
    import numpy as np
    import torch
    from lab_checkpoint import atomic_checkpoint, cleanup_owned, latest_state, record, restore
    from lab_low import LabTrainer
    from lab_stop import EarlyStop
    from divide_conquer.train import slices
    from cue_sfda.engine.ema_self_training import SharedBackboneEMATeacher

    cleanup_owned(directory)

    warmup = SHARED / 'student_0180.ckpt'
    masks = SHARED / 'refreshed'
    predictions = (SHARED / 'reference_predictions'
                   if arm.endswith('R5') or arm == 'K4' or arm.startswith('K6')
                   else directory / 'reference_predictions')
    manifest = common.read(SHARED / 'reference_bank' / 'manifest.json')
    if not warmup.is_file() or not masks.is_dir() or not (SHARED / 'reference_bank').is_dir():
        raise FileNotFoundError('Required shared teacher or reference cache is missing')
    teacher_hash = common.sha(warmup)
    if manifest['teacher'] != teacher_hash or manifest['count'] < 8:
        raise ValueError('Shared reference bank does not match the teacher')
    if common.read(SHARED / 'warmup.json')['iteration'] != 180:
        raise ValueError('Shared initialization step mismatch')
    source_manifest = subprocess.run(
        ['git', 'show', 'HEAD:outputs/divide_conquer/shared_cache/manifest.json'],
        check=True, capture_output=True).stdout
    cfg['source_manifest_sha256'] = hashlib.sha256(source_manifest).hexdigest()
    cfg['shared_teacher'] = dict(path=str(warmup), sha256=teacher_hash,
                                 masks=str(masks), predictions=str(predictions))
    cfg['optimizer_reset_at_180'] = True
    cfg['intervention']['high_directions'] = True
    if arm.startswith('K6'):
        cfg['visual_reference'] = dict(temperature=0.1, confidence=0.75,
                                       semantic_weight=0.5, visual_weight=0.5,
                                       symmetric=True, tuned=False)
    common.write(directory / 'experiment_contract.json', cfg)
    contract = common.sha(directory / 'experiment_contract.json')
    trainer = LabTrainer(directory, cohort=fit_cohort(cfg, shared=True))
    trainer.mask_dir = masks
    trainer.reference_dir = predictions
    trainer.teacher_hash = teacher_hash
    for cohort_index, meta in enumerate(trainer.meta):
        filename = f"{meta['index']:03}.npz"
        if not (masks / filename).is_file():
            raise FileNotFoundError(f'Missing shared refresh: {filename}')
        if meta['group'] == 'low':
            if (arm.endswith('R5') or arm == 'K4' or arm.startswith('K6')) and not (
                    predictions / filename).is_file():
                raise FileNotFoundError(f'Missing R5 prediction: {filename}')
            continue
        with np.load(masks / filename) as cached:
            fg = cached['fg']
            reliable = cached['r']
        _, windows, geometry = trainer.store.sliding_window_with_geometry(trainer.cases[cohort_index], 0.5)
        if fg.shape != geometry['roi_shape'] or reliable.shape != fg.shape:
            raise ValueError('Shared high mask geometry mismatch')
        for number, window in enumerate(windows):
            patch, roi = slices(window, meta['roi'])
            trainer.initial_counts[(cohort_index, number)] = (
                int(fg[roi].sum()), int((fg[roi] & reliable[roi]).sum()))
    state = torch.load(warmup, map_location='cpu', weights_only=True)
    if state['iteration'] != 180:
        raise ValueError('Teacher must be fixed at iteration 180')
    with torch.no_grad():
        for parameter, saved in zip(trainer.rt.trainable_parameters, state['student'], strict=True):
            parameter.copy_(saved)
    if arm == 'K5_R1':
        from lab_reference import prepare_general_random
        trainer.rt.model.eval()
        with torch.no_grad():
            trainer.reference_dir = prepare_general_random(
                trainer, encode_image, extract_mask_embedding, decode_with_mask_embedding)
        trainer.rt.model.train()
    elif arm.endswith(('R2', 'R3', 'R4')):
        from lab_reference import prepare_from_shared
        strategy = arm.split('_', 1)[1]
        trainer.rt.model.eval()
        with torch.no_grad():
            prepare_from_shared(trainer, SHARED / 'reference_bank', encode_image,
                                decode_with_mask_embedding, strategy)
        trainer.rt.model.train()
    trainer.teacher = SharedBackboneEMATeacher(trainer.rt, trainer.t['ema_decay'])
    trainer.s['high_directions'] = True
    stop = EarlyStop()
    high_generator = random.Random(42)
    low_generator = random.Random(43)
    high_count = sum(meta['group'] == 'high' for meta in trainer.meta)
    high_indices = range(high_count)
    low_indices = range(high_count, len(trainer.cases))
    latest = directory / 'latest.ckpt'
    if latest.is_file():
        completed = restore(latest, trainer, stop, high_generator, low_generator, contract)
        print(f'Restored latest step {completed}', flush=True)
    else:
        completed = 180
        baseline = dict(arm=arm, iteration=180, Dice=float(common.read(SHARED / 'validation.json')['Dice']),
                        student=state['student'])
        stop.update(baseline['Dice'], lambda path: atomic_checkpoint(directory / path, baseline,
                    ('arm', 'iteration', 'Dice', 'student')))
        atomic_checkpoint(latest, latest_state(trainer, completed, baseline['Dice'], stop,
                          high_generator, low_generator, contract),
                          ('arm', 'iteration', 'student', 'optimizer', 'teacher', 'best', 'stale'))
        record(directory, completed, baseline['Dice'], stop)
    interval = trainer.t['interval']
    for iteration in range(completed + 1, trainer.t['iterations'] + 1):
        batch = [high_generator.sample(high_indices, 2)]
        if (iteration - 180) % trainer.t['extra_every'] == 0:
            if arm == 'K1_compute_control':
                # Match the extra branch frequency and gradient coefficient used by
                # C/D arms without exposing the control to any low-quality case.
                batch.append([low_generator.choice(high_indices),
                              low_generator.choice(high_indices)])
            else:
                batch.append([low_generator.choice(low_indices),
                              low_generator.choice(high_indices)])
        row = trainer.iteration(iteration, batch)
        with (directory / 'iterations.jsonl').open('a') as stream:
            print(json.dumps(row, allow_nan=False), file=stream)
        if iteration % interval:
            continue
        cases = []
        score = validate(trainer.rt, cfg, per_case=cases)['Dice']
        snapshot = dict(arm=arm, iteration=iteration, Dice=score,
                        student=[parameter.detach().cpu() for parameter in trainer.rt.trainable_parameters])
        with (directory / 'validation_curve.jsonl').open('a') as stream:
            print(json.dumps(dict(iteration=iteration, Dice=score, per_case=cases), allow_nan=False), file=stream)
        stopped = stop.update(score, lambda path: atomic_checkpoint(directory / path, snapshot,
                              ('arm', 'iteration', 'Dice', 'student')))
        atomic_checkpoint(latest, latest_state(trainer, iteration, score, stop,
                          high_generator, low_generator, contract),
                          ('arm', 'iteration', 'student', 'optimizer', 'teacher', 'best', 'stale'))
        record(directory, iteration, score, stop)
        print(f'{arm} iteration={iteration} validation Dice={score:.6f} best={stop.best:.6f}', flush=True)
        if stopped:
            break


def main():
    from scripts.voxtell_whole_liver.transfer_entry import is_job as is_whole_liver_transfer_job
    from scripts.voxtell_whole_liver.transfer_entry import run as run_whole_liver_transfer
    if is_whole_liver_transfer_job():
        run_whole_liver_transfer("train")
        return
    from scripts.voxtell_single_dice.dispatch import is_job as is_single_dice_job, run as run_single_dice
    if is_single_dice_job():
        run_single_dice('train')
        return
    from lab_local_dice_train import is_job as is_local_dice_job, run as run_local_dice
    if is_local_dice_job():
        run_local_dice('train')
        return
    from lab_dwi_train import is_training_job, run_training
    if is_training_job():
        run_training('train')
        return
    from lab_dwi_baseline import is_dwi_job, run_baseline
    if is_dwi_job():
        run_baseline('train')
        return
    global SHARED, config, partitions, setup, validate
    from lab_protocol import SHARED, config, partitions, setup, validate
    directory, arm = setup()
    from lab_checkpoint import cleanup_owned
    atexit.register(cleanup_owned, directory)
    import torch

    cfg = config(True)
    cfg['arm'] = arm
    cfg['environment'] = dict(python=sys.version, executable=sys.executable, torch=str(torch.__version__))
    shared_main(directory, arm, cfg)


if __name__ == '__main__':
    main()
