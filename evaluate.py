import sys
import atexit
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent / 'src'))


def main():
    from scripts.voxtell_whole_liver.transfer_entry import is_job as is_whole_liver_transfer_job
    from scripts.voxtell_whole_liver.transfer_entry import run as run_whole_liver_transfer
    if is_whole_liver_transfer_job():
        run_whole_liver_transfer("evaluate")
        return
    from scripts.voxtell_single_dice.dispatch import is_job as is_single_dice_job, run as run_single_dice
    if is_single_dice_job():
        run_single_dice('evaluate')
        return
    from lab_local_dice_train import is_job as is_local_dice_job, run as run_local_dice
    if is_local_dice_job():
        run_local_dice('evaluate')
        return
    from lab_dwi_train import is_training_job, run_training
    if is_training_job():
        run_training('evaluate')
        return
    from lab_dwi_baseline import is_dwi_job, run_baseline
    if is_dwi_job():
        run_baseline('evaluate')
        return
    global config, setup, validate
    from lab_protocol import config, setup, validate
    directory, arm = setup()
    from lab_checkpoint import cleanup_owned
    cleanup_owned(directory)
    atexit.register(cleanup_owned, directory)
    import common
    import torch
    from cue_sfda.modeling.voxtell import build_runtime

    cfg = config(False)
    state = torch.load(directory / 'best.ckpt', map_location='cpu', weights_only=True)
    if state['arm'] != arm:
        raise ValueError('Checkpoint arm does not match job')
    runtime = build_runtime(cfg, common.EMBED)
    with torch.no_grad():
        for parameter, saved in zip(runtime.trainable_parameters, state['student'], strict=True):
            if parameter.shape != saved.shape:
                raise ValueError('LoRA shape mismatch')
            parameter.copy_(saved)
    common.write(directory / 'validation.json', validate(runtime, cfg, full=True))


if __name__ == '__main__':
    main()
