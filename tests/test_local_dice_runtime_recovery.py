import json
import io
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

import lab_local_dice_train as runner
from cue_sfda.engine.local_dice_training import (
    LocalDiceExperiment,
    backward_patch_losses,
)
from cue_sfda.method.augmentations import StrongViewGenerator
from scripts.local_dice_night import queue_runner


class IdentityScaler:
    def scale(self, loss):
        return loss


def test_c0_c1_backward_paths_do_not_revisit_base_graph():
    scaler = IdentityScaler()

    # Reliable foreground: base and independently constructed style graphs each
    # backpropagate once.
    base_weight = torch.tensor(2.0, requires_grad=True)
    style_weight = torch.tensor(3.0, requires_grad=True)
    count = backward_patch_losses(
        scaler, base_weight.square(), base_weight.new_zeros(()),
        base_weight.square(), style_weight.square(), style_variant=True,
        style_graph_built=False, style_scale=0.1, has_legal_supervision=True,
    )
    count += backward_patch_losses(
        scaler, base_weight.square(), base_weight.new_zeros(()),
        base_weight.square(), style_weight.square(), style_variant=True,
        style_graph_built=True, style_scale=0.1, has_legal_supervision=True,
        include_base=False,
    )
    assert count == 2
    assert base_weight.grad.item() == 4.0
    assert style_weight.grad.item() == pytest.approx(0.6)

    # No reliable foreground but an FN/FP candidate: the valid base graph still
    # updates, and the independent log-only zero is never backpropagated.
    candidate_weight = torch.tensor(2.0, requires_grad=True)
    detached_zero = candidate_weight.new_zeros(())
    count = backward_patch_losses(
        scaler, candidate_weight.square(), candidate_weight.square(),
        candidate_weight.square() * 2, detached_zero, style_variant=True,
        style_graph_built=False, style_scale=0.1, has_legal_supervision=True,
    )
    assert count == 1 and candidate_weight.grad.item() == 8.0

    # Protection covers the full ROI: no additional style forward/loss exists.
    protected_weight = torch.tensor(2.0, requires_grad=True)
    count = backward_patch_losses(
        scaler, protected_weight.square(), protected_weight.new_zeros(()),
        protected_weight.square(), protected_weight.new_zeros(()), style_variant=True,
        style_graph_built=False, style_scale=0.1, has_legal_supervision=True,
    )
    assert count == 1 and protected_weight.grad.item() == 4.0

    # No legal supervision is gated before a forward/backward.
    unused = torch.tensor(2.0, requires_grad=True)
    count = backward_patch_losses(
        scaler, unused.square(), unused.new_zeros(()), unused.square(), unused.new_zeros(()),
        style_variant=True, style_graph_built=False, style_scale=0.1,
        has_legal_supervision=False,
    )
    assert count == 0 and unused.grad is None


def test_base_augmentation_is_keyed_by_training_position_and_rng_isolated():
    experiment = object.__new__(LocalDiceExperiment)
    experiment.config = {"experiment": {"seed": 42}}
    experiment.current_training_step = 17
    experiment.views = StrongViewGenerator({
        "num_views": 2, "style_mix_probability": 0.5, "noise_std": 0.1,
        "gamma_range": [0.8, 1.2], "brightness_range": [0.8, 1.2],
        "blur_probability": 0.0,
    }, 43)
    image = torch.linspace(0.1, 1.0, 512).reshape(1, 1, 8, 8, 8)
    partner = torch.flip(image, dims=(4,))
    initial_torch = experiment.views.generator.get_state().clone()
    initial_python = experiment.views.python_generator.getstate()
    first = experiment._base_view(image, partner, "case.nii.gz", 3).image
    # Independent style/reference RNG activity cannot shift this base stream.
    torch.Generator().manual_seed(9001).get_state()
    second = experiment._base_view(image, partner, "case.nii.gz", 3).image
    assert torch.equal(first, second)
    assert torch.equal(experiment.views.generator.get_state(), initial_torch)
    assert experiment.views.python_generator.getstate() == initial_python
    assert not torch.equal(first, experiment._base_view(image, partner, "case.nii.gz", 4).image)


def test_night_schedule_has_one_yaml_source():
    config = runner._read_yaml(runner.ROOT / "configs/local_dice_night/base.yaml")
    schedule = config["local_dice"]
    assert schedule["max_steps"] == 1000
    assert schedule["validation_every"] == 30
    assert schedule["save_every"] == 30
    assert schedule["patience"] == 10
    assert "iterations" not in config["method"]
    assert "save_every" not in config["train"]
    assert "validation_every" not in config["train"]
    assert "early_stopping_patience" not in config["train"]


class JsonCheckpointExperiment:
    def save_checkpoint(self, path: Path, iteration: int, extra: dict):
        runner.atomic_json(path, {"iteration": int(iteration), "extra": extra})


def _validation(step, dice):
    summary = {"step": step, "Dice": dice, "mIoU": dice, "Precision": dice,
               "Recall": dice, "HD95": None, "ASD": None,
               "HD95_valid_cases": 0, "HD95_invalid_cases": 44,
               "ASD_valid_cases": 0, "ASD_invalid_cases": 44,
               "cases": 44, "empty_predictions": 0,
               "mean_predicted_voxels": 1.0, "mean_predicted_volume_mm3": 1.0}
    rows = [{"case": "case.nii.gz", "Dice": dice, "mIoU": dice,
             "Precision": dice, "Recall": dice, "HD95": None, "ASD": None,
             "HD95_valid": 0, "ASD_valid": 0, "empty_prediction": 0,
             "predicted_voxels": 1, "predicted_volume_mm3": 1.0,
             "ground_truth_voxels": 1}]
    return summary, rows


@pytest.mark.parametrize("failure_point", ["metrics_written", "latest_written", "best_written"])
def test_validation_transaction_recovers_at_each_checkpoint_boundary(tmp_path, failure_point):
    latest = tmp_path / "checkpoints/latest.ckpt"
    best = tmp_path / "checkpoints/best.ckpt"
    exp = JsonCheckpointExperiment()
    summary0, rows0 = _validation(0, 0.4)
    extra0 = {"checkpoint_iteration": 0, "best_iteration": 0,
              "best_validation_Dice": 0.4, "validation_step": 0,
              "validation_Dice": 0.4, "stale_validations": 0}
    history = runner._commit_validation(tmp_path, 0, rows0, summary0, [], extra0,
                                        exp, latest, best, True)
    summary30, rows30 = _validation(30, 0.5)
    extra30 = {"checkpoint_iteration": 30, "best_iteration": 30,
               "best_validation_Dice": 0.5, "validation_step": 30,
               "validation_Dice": 0.5, "stale_validations": 0}

    def inject(point):
        if point == failure_point:
            raise RuntimeError("injected boundary exit")

    with pytest.raises(RuntimeError, match="injected"):
        runner._commit_validation(tmp_path, 30, rows30, summary30, history, extra30,
                                  exp, latest, best, True, fault_inject=inject)
    latest_state = json.loads(latest.read_text(encoding="utf-8"))
    if failure_point == "metrics_written":
        assert latest_state["extra"]["validation_step"] == 0
        committed = runner._validate_committed_history(tmp_path, latest_state)
        assert [item["step"] for item in committed] == [0]
        assert "validation_node_not_checkpoint_committed" in (
            tmp_path / "validation_orphans.jsonl").read_text(encoding="utf-8")
        # Replay moves the incomplete record aside and commits one node.
        new_extra = dict(extra30)
        new_history = runner._commit_validation(tmp_path, 30, rows30, summary30, committed,
                                                new_extra, exp, latest, best, True)
        assert [item["step"] for item in new_history] == [0, 30]
        assert list((tmp_path / "evaluations/orphaned").iterdir())
    else:
        assert latest_state["extra"]["validation_step"] == 30
        committed = runner._validate_committed_history(tmp_path, latest_state)
        assert [item["step"] for item in committed] == [0, 30]
        # If interrupted after latest but before best, reconstruct only when
        # latest itself is the committed new-best state.
        best_state = json.loads(best.read_text(encoding="utf-8"))
        if int(best_state["iteration"]) != 30:
            exp.save_checkpoint(best, 30, latest_state["extra"])
        assert json.loads(best.read_text(encoding="utf-8"))["iteration"] == 30


def test_latest_validation_step_mismatch_is_rejected(tmp_path):
    summary, rows = _validation(0, 0.4)
    latest = tmp_path / "latest.ckpt"
    best = tmp_path / "best.ckpt"
    exp = JsonCheckpointExperiment()
    extra = {"checkpoint_iteration": 0, "best_iteration": 0,
             "best_validation_Dice": 0.4, "validation_step": 0,
             "validation_Dice": 0.4}
    runner._commit_validation(tmp_path, 0, rows, summary, [], extra, exp, latest, best, True)
    state = json.loads(latest.read_text(encoding="utf-8"))
    state["extra"]["validation_step"] = 9
    with pytest.raises(ValueError, match="disagrees"):
        runner._validate_committed_history(tmp_path, state)


def test_done_marker_boundary_is_idempotent(tmp_path):
    checkpoints = tmp_path / "checkpoints"
    checkpoints.mkdir()
    best, latest = checkpoints / "best.ckpt", checkpoints / "latest.ckpt"
    best.write_bytes(b"best")
    latest.write_bytes(b"latest")
    marker = {"task": runner.TASK, "variant": "B0_control", "config_sha256": "cfg",
              "initialization_sha256": "src", "best_sha256": runner.sha256(best),
              "latest_sha256": runner.sha256(latest)}

    def fail(point):
        if point == "done_written":
            raise RuntimeError("injected done boundary")

    with pytest.raises(RuntimeError, match="done boundary"):
        runner._write_done_marker(tmp_path, marker, fail)
    assert runner._done_matches(tmp_path, "B0_control", "cfg", "src")


def test_queue_monitor_detects_preflight_training_and_validation_timeouts(tmp_path, monkeypatch):
    for phase, key in (("preflight", "CUE_SFDA_PREFLIGHT_STALL_TIMEOUT"),
                       ("training", "CUE_SFDA_TRAINING_STALL_TIMEOUT"),
                       ("validation", "CUE_SFDA_VALIDATION_STALL_TIMEOUT")):
        monkeypatch.setenv(key, "0.02")
        path = tmp_path / f"{phase}.json"
        path.write_text(json.dumps({"phase": phase, "step": 3,
                                    "updated_at": 1.0, "last_successful_update": 2}),
                        encoding="utf-8")

        class Process:
            pid = 123
            returncode = None

            def poll(self):
                return self.returncode

            def send_signal(self, signum):
                self.returncode = 130

            def wait(self, timeout=None):
                return self.returncode

            def terminate(self):
                self.returncode = -15

            def kill(self):
                self.returncode = -9

        code, reason = queue_runner.monitor_process(
            Process(), path, io.StringIO(), poll_seconds=0.005, grace_seconds=0.02
        )
        assert code == 130
        assert f"during {phase}" in reason


def test_validation_passes_single_gt_path_to_nnunet_reader(monkeypatch, tmp_path):
    import numpy as np
    import cue_sfda.data
    import cue_sfda.evaluation

    seen = []

    class Reader:
        def read_images(self, paths):
            return np.ones((1, 2, 2, 2), dtype=np.float32), {"spacing": (1.0, 1.0, 1.0)}

        def read_seg(self, path):
            assert isinstance(path, str)
            seen.append(path)
            return np.ones((1, 2, 2, 2), dtype=np.uint8), {"spacing": (1.0, 1.0, 1.0)}

    class Store:
        def __init__(self, *args, **kwargs):
            self.reader = Reader()
            self.normalizer = object()

    class Model:
        def eval(self):
            return self

    monkeypatch.setattr(cue_sfda.data, "TargetVolumeStore", Store)
    monkeypatch.setattr(cue_sfda.evaluation, "predict_volume",
                        lambda runtime, image, normalizer, cfg: np.ones((2, 2, 2), dtype=np.float32))
    monkeypatch.setattr(cue_sfda.evaluation, "binary_metrics_full",
                        lambda prediction, truth, spacing: {
                            "dice": 1.0, "miou": 1.0, "precision": 1.0, "recall": 1.0,
                            "hd95": 0.0, "asd": 0.0,
                        })
    cases = [SimpleNamespace(name=f"case_{index}.nii.gz", image_path=tmp_path / f"case_{index}.nii.gz")
             for index in range(44)]
    summary, rows = runner.validate_44(
        SimpleNamespace(model=Model(), patch_size=(2, 2, 2)),
        {"evaluation": {"gt_path": str(tmp_path), "threshold": 0.5}}, cases, 30,
    )
    assert len(rows) == 44 and summary["cases"] == 44
    assert len(seen) == 44
    assert seen[0] == str(tmp_path / "case_0.nii.gz")


def test_iteration_log_after_latest_is_preserved_as_orphaned_and_not_replayed(tmp_path):
    path = tmp_path / "iterations.jsonl"
    path.write_text("".join(json.dumps({"step": step, "case_id": f"c{step}"}) + "\n"
                            for step in range(4)), encoding="utf-8")
    runner._reconcile_iteration_log(tmp_path, committed_step=1)
    kept = [json.loads(line)["step"] for line in path.read_text().splitlines()]
    orphaned_path = tmp_path / "iterations_orphaned.jsonl"
    orphaned = [json.loads(line) for line in orphaned_path.read_text().splitlines()]
    assert kept == [0, 1]
    assert [item["row"]["step"] for item in orphaned] == [2, 3]
    runner._reconcile_iteration_log(tmp_path, committed_step=1)
    assert len(orphaned_path.read_text().splitlines()) == 2
