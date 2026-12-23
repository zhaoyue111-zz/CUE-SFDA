import hashlib
import math
import random
import sys
import tempfile
import types
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cue_sfda.engine.local_dice_training import _CheckpointedModule, finish_local_dice_optimizer_step
from cue_sfda.engine.ema_self_training import EMASelfTrainingExperiment
from cue_sfda.engine.single_dice import guarded_delta, single_student_loss
from cue_sfda.engine.single_dice_guard import (
    ReferenceResponseGuard,
    _d5_logit_decomposition,
    _native_reconstruction_error,
)
from cue_sfda.engine.otsu_ema_self_training import _restore_checkpoint


class SingleDiceTests(unittest.TestCase):
    def test_actual_budget_separates_case_iterations_from_optimizer_updates(self):
        from scripts.voxtell_single_dice.dispatch import _actual_budget_summary

        records = ([{"optimizer_step_executed": True, "effective_patches": 1}] * 175
                   + [{"optimizer_step_executed": False, "effective_patches": 0}] * 5)
        budget = _actual_budget_summary({
            "step": 180,
            "attempted_case_iterations": 180,
            "successful_optimizer_steps": 175,
            "ema_update_count": 1,
            "total_elapsed_seconds": 12.5,
        }, records)

        self.assertTrue(budget["iteration_budget_complete"])
        self.assertEqual(budget["completed_iterations"], 180)
        self.assertEqual(budget["successful_optimizer_steps"], 175)
        self.assertEqual(budget["skipped_for_no_effective_windows"], 5)
        self.assertNotIn("successful_update_budget_complete", budget)

    def test_gradient_conflict_zero_gradient_baseline_keeps_adamw_momentum(self):
        from scripts.voxtell_single_dice.gradient_conflict import _adamw_proposal

        parameter = torch.nn.Parameter(torch.tensor([1.0, -2.0]))
        optimizer = torch.optim.AdamW([parameter], lr=1e-2, weight_decay=1e-4)
        parameter.grad = torch.tensor([0.5, -0.25])
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        before = parameter.detach().clone()
        state_before = {
            name: value.detach().clone() if torch.is_tensor(value) else value
            for name, value in optimizer.state[parameter].items()
        }

        proposal = _adamw_proposal(optimizer, [parameter], [None], force_zero=True)

        self.assertEqual(len(proposal), 1)
        self.assertGreater(float(torch.linalg.vector_norm(proposal[0])), 0.0)
        self.assertTrue(torch.equal(parameter.detach(), before))
        self.assertTrue(torch.equal(optimizer.state[parameter]["exp_avg"], state_before["exp_avg"]))
        self.assertTrue(torch.equal(optimizer.state[parameter]["exp_avg_sq"], state_before["exp_avg_sq"]))

    def test_gradient_conflict_pairing_uses_disjoint_nearest_matches(self):
        from scripts.voxtell_single_dice.gradient_conflict import _greedy_pairs, _pair_cost

        high = [
            {"case_id": "h1", "window_count": 10, "w_foreground_voxels": 100},
            {"case_id": "h2", "window_count": 40, "w_foreground_voxels": 500},
            {"case_id": "h3", "window_count": 12, "w_foreground_voxels": 120},
        ]
        low = [
            {"case_id": "l1", "window_count": 11, "w_foreground_voxels": 105},
            {"case_id": "l2", "window_count": 45, "w_foreground_voxels": 550},
        ]

        pairs = _greedy_pairs(high, low, 2)

        self.assertEqual(len(pairs), 2)
        self.assertEqual(len({item["case_id"] for pair in pairs for item in pair}), 4)
        self.assertLess(_pair_cost(high[0], low[0]), _pair_cost(high[1], low[0]))

    def test_gradient_conflict_roi_window_embedding_preserves_padding(self):
        from scripts.voxtell_single_dice.gradient_conflict import _roi_window

        roi = np.ones((1, 2, 3, 4), dtype=np.float32)
        embedded = _roi_window(
            roi,
            (slice(1, 3), slice(1, 4), slice(2, 6)),
            (slice(0, 4), slice(0, 5), slice(0, 7)),
        )

        self.assertEqual(embedded.shape, (1, 4, 5, 7))
        self.assertEqual(float(embedded.sum()), 24.0)
        self.assertTrue(np.all(embedded[:, 1:3, 1:4, 2:6] == 1.0))

    def test_gradient_conflict_targets_are_step0_frozen_and_selection_bound(self):
        from scripts.voxtell_single_dice.gradient_conflict import (
            _load_fixed_targets,
            _save_fixed_targets,
        )

        with tempfile.TemporaryDirectory() as temporary:
            target_path = Path(temporary) / "gradient_conflict" / "fixed_targets.pt"
            expected = {
                "case.nii.gz": {"window_index": 3, "target": torch.tensor([0.25, 0.75]).half()},
                "empty.nii.gz": {"window_index": 1, "target": None},
            }
            digest = _save_fixed_targets(target_path, 42, "selection-hash", expected)
            loaded = _load_fixed_targets(target_path, 42, "selection-hash")

            self.assertEqual(len(digest), 64)
            self.assertEqual(loaded["case.nii.gz"]["window_index"], 3)
            self.assertTrue(torch.equal(loaded["case.nii.gz"]["target"], expected["case.nii.gz"]["target"]))
            self.assertIsNone(loaded["empty.nii.gz"]["target"])
            with self.assertRaisesRegex(ValueError, "different sample selection"):
                _load_fixed_targets(target_path, 42, "other-selection")

    def test_gradient_conflict_uses_verified_same_seed_reference_bank(self):
        from scripts.voxtell_single_dice.gradient_conflict import _sha256, _shared_reference_bank

        with tempfile.TemporaryDirectory() as temporary:
            task_root = Path(temporary) / "task"
            output = task_root / "experiments/g0-seed42/attempt-001"
            output.mkdir(parents=True)
            candidates = [
                ("g2-seed42-retry2-old", 42),
                ("g2-seed42-retry10-new", 42),
                ("g2-seed43-retry11-other", 43),
            ]
            for name, seed in candidates:
                attempt = task_root / "experiments" / name / "attempt-001"
                attempt.mkdir(parents=True)
                (attempt / "job.json").write_text(
                    __import__("json").dumps({"method": "G2", "seed": seed}), encoding="utf-8"
                )
                bank_path = attempt / "reference_bank.pt"
                torch.save([{"value": torch.tensor([float(seed)])}], bank_path)
                (attempt / "reference_bank_manifest.json").write_text(
                    __import__("json").dumps({
                        "reference_bank_sha256": _sha256(bank_path), "reference_count": 1,
                    }),
                    encoding="utf-8",
                )

            bank, selected = _shared_reference_bank(output, 42)

            self.assertEqual(selected.parent.parent.name, "g2-seed42-retry10-new")
            self.assertEqual(float(bank[0]["value"][0]), 42.0)

    def test_independent_eval_reuses_only_hash_verified_sealed_predictions(self):
        from scripts.voxtell_single_dice.dispatch import _validate_existing_sealed_predictions

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "independent_validation"
            predictions = root / "predictions"
            predictions.mkdir(parents=True)
            prediction = predictions / "case.nii.gz"
            prediction.write_bytes(b"sealed mask bytes")
            digest = hashlib.sha256(prediction.read_bytes()).hexdigest()
            (root / "sealed_predictions.json").write_text(
                __import__("json").dumps({
                    "schema": "voxtell-single-dice-sealed-predictions-v1",
                    "step": 30, "case_count": 1, "config_hash": "config",
                    "asset_hash": "assets", "cases": [{
                        "case_id": "case.nii.gz", "prediction_path": "predictions/case.nii.gz",
                        "sha256": digest,
                    }],
                }),
                encoding="utf-8",
            )
            file_sha256 = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()

            _validate_existing_sealed_predictions(
                root, {"case.nii.gz"}, 30, "config", "assets", file_sha256
            )
            prediction.write_bytes(b"tampered")
            with self.assertRaisesRegex(ValueError, "missing or changed"):
                _validate_existing_sealed_predictions(
                    root, {"case.nii.gz"}, 30, "config", "assets", file_sha256
                )

    def test_fixed_protocol_accepts_steps_as_legacy_training_budget_field(self):
        from scripts.voxtell_single_dice.dispatch import _configuration

        with tempfile.TemporaryDirectory() as temporary:
            job = {
                "method": "G1", "variant": "single_dice_v1_retry4", "seed": 42,
                "params": {
                    "steps": 180,
                    "validation_steps": [0, 30, 60, 90, 120, 150, 180],
                    "learning_rate": 1e-5, "weight_decay": 1e-4, "rank": 8,
                    "alpha": 16.0, "dropout": 0.0, "ema_decay": 0.99,
                    "ema_every": 100, "sampling_high_probability": 0.75,
                    "prompt": "liver cancer",
                    "prompts": ["liver cancer", "liver tumor", "HCC", "hepatocellular carcinoma"],
                },
            }
            config = _configuration(job, Path(temporary))

            self.assertEqual(config["_job"]["training_budget"], 180)
            job["params"]["training_budget"] = 179
            with self.assertRaisesRegex(ValueError, "fixed 180-iteration protocol"):
                _configuration(job, Path(temporary))

    def test_d5_decomposition_exactly_splits_spatial_classifier_and_interaction(self):
        torch.manual_seed(81)
        features_w = torch.randn(7, 5)
        classifier_w = torch.randn(5)
        features_student = features_w + 0.1 * torch.randn(7, 5)
        classifier_student = classifier_w + 0.1 * torch.randn(5)

        result = _d5_logit_decomposition(
            features_w, classifier_w, features_student, classifier_student
        )
        direct_mean_delta = (
            (features_student * classifier_student).sum(dim=1)
            - (features_w * classifier_w).sum(dim=1)
        ).mean()
        component_mean_delta = sum(
            result[f"{name}_mean"] for name in ("spatial", "classifier", "interaction")
        )

        self.assertLess(result["residual_max_abs"], 1e-6)
        self.assertAlmostEqual(component_mean_delta, float(direct_mean_delta), places=6)

    def test_validation_scorer_uses_resolved_single_dice_cache_paths(self):
        from scripts.voxtell_dual.train_group import validation_reference_cache_args
        from scripts.voxtell_single_dice.dispatch import _w_cache_scorer_args
        from scripts.voxtell_single_dice.dispatch import _w_cache_scorer_args

        config = {
            "local_dice": {
                "night_variant": "G2",
                "cache_dir": "/tmp/frozen-w/supervision",
                "view_cache_dir": "/tmp/frozen-w/views",
            },
            "data": {"image_dir": "/tmp/dwi/images"},
        }
        self.assertEqual(
            validation_reference_cache_args(config),
            ["--w-supervision-dir", "/tmp/frozen-w/supervision",
             "--w-view-dir", "/tmp/frozen-w/views",
             "--image-dir", "/tmp/dwi/images"],
        )
        self.assertEqual(
            validation_reference_cache_args({"local_dice": {"night_variant": "B0"}}),
            [],
        )
        self.assertEqual(
            _w_cache_scorer_args({
                "assets": {"w_supervision_dir": "/tmp/frozen-w"},
                "local_dice": {
                    "cache_dir": "/tmp/frozen-w/supervision",
                    "view_cache_dir": "/tmp/frozen-w/views/probabilities",
                },
            }),
            ["--w-supervision-dir", "/tmp/frozen-w/supervision",
             "--w-view-dir", "/tmp/frozen-w/views/probabilities"],
        )
        self.assertEqual(
            _w_cache_scorer_args({
                "local_dice": {
                    "cache_dir": "/tmp/frozen-w/supervision",
                    "view_cache_dir": "/tmp/frozen-w/views/probabilities",
                }
            }),
            ["--w-supervision-dir", "/tmp/frozen-w/supervision",
             "--w-view-dir", "/tmp/frozen-w/views/probabilities"],
        )

    def test_validation_region_delta_counts_track_fp_and_tp_transitions(self):
        from scripts.voxtell_single_dice.score_node import _region_delta_counts

        ground_truth = torch.tensor([1, 0, 1, 0, 1, 0], dtype=torch.bool).numpy().reshape(1, 1, 6)
        w_prediction = torch.tensor([1, 0, 0, 1, 0, 1], dtype=torch.bool).numpy().reshape(1, 1, 6)
        prediction = torch.tensor([0, 1, 1, 0, 1, 0], dtype=torch.bool).numpy().reshape(1, 1, 6)
        valid = torch.ones((1, 1, 6), dtype=torch.bool).numpy()
        reliable = torch.tensor([1, 1, 1, 1, 0, 0], dtype=torch.bool).numpy().reshape(1, 1, 6)
        reliable_bg = torch.tensor([1, 1, 1, 1, 0, 0], dtype=torch.bool).numpy().reshape(1, 1, 6)

        rows = _region_delta_counts(
            prediction, ground_truth, w_prediction, valid, reliable, reliable_bg
        )

        self.assertEqual(rows["region_R_new_fp"], 1)
        self.assertEqual(rows["region_R_eliminated_fp"], 1)
        self.assertEqual(rows["region_R_recovered_tp"], 1)
        self.assertEqual(rows["region_R_lost_tp"], 1)
        self.assertEqual(rows["region_R_net_prediction_delta"], 0)
        self.assertEqual(rows["region_RB_student_fp"], 1)
        self.assertEqual(rows["region_non_reliable_student_tp"], 1)
        self.assertEqual(rows["region_non_reliable_w_fp"], 1)

    def test_validation_region_delta_rejects_misaligned_geometry(self):
        from scripts.voxtell_single_dice.score_node import _region_delta_counts

        arrays = [torch.zeros((1, 1, 4), dtype=torch.bool).numpy() for _ in range(6)]
        arrays[2] = torch.zeros((1, 1, 3), dtype=torch.bool).numpy()
        with self.assertRaisesRegex(ValueError, "share padded geometry"):
            _region_delta_counts(*arrays)

    def test_validation_region_embedding_maps_cropped_full_volume_to_w_padding(self):
        from scripts.voxtell_single_dice.score_node import _embed_cropped_mask

        mask = torch.zeros((4, 5, 6), dtype=torch.bool).numpy()
        crop_slicer = (slice(1, 3), slice(1, 4), slice(2, 5))
        mask[crop_slicer] = True
        padded_slicer = (slice(2, 4), slice(3, 6), slice(1, 4))

        embedded = _embed_cropped_mask(
            mask, crop_slicer, padded_slicer, (6, 7, 8), "prediction"
        )

        self.assertEqual(int(embedded.sum()), 18)
        self.assertTrue(embedded[padded_slicer].all())
        self.assertFalse(embedded[:2].any())

    def test_d5_reconstruction_compares_prompt_free_product_without_spatial_slicing(self):
        logits = torch.tensor([[[[[1.0, 2.0], [3.0, 4.0]]]]])
        reconstructed = logits[:, 0].clone()

        self.assertEqual(_native_reconstruction_error(reconstructed, logits), 0.0)
        self.assertAlmostEqual(
            _native_reconstruction_error(reconstructed + 0.25, logits), 0.25
        )
        with self.assertRaisesRegex(ValueError, "geometry"):
            _native_reconstruction_error(reconstructed[..., :-1], logits)

    def test_single_student_loss_matches_weighted_class_balanced_formula(self):
        logits = torch.tensor([[[[-1.0, 1.0, 2.0, -2.0]]]], requires_grad=True)
        target = torch.tensor([[[[0.0, 1.0, 1.0, 0.0]]]])
        uncertainty = torch.tensor([[[[0.0, 0.5, 0.25, 1.0]]]])
        valid = torch.ones_like(target)

        loss, parts = single_student_loss(logits, target, uncertainty, valid)

        weight = valid * (1 - uncertainty)
        elem = torch.nn.functional.binary_cross_entropy_with_logits(logits, target, reduction="none")
        negative_bce = (elem * weight * (target < 0.5)).sum() / (weight * (target < 0.5)).sum()
        positive_bce = (elem * weight * (target >= 0.5)).sum() / (weight * (target >= 0.5)).sum()
        probability = logits.sigmoid()
        dice_loss = 1 - (2 * (weight * probability * target).sum() + 1e-6) / (
            (weight * probability).sum() + (weight * target).sum() + 1e-6
        )
        expected = (negative_bce + positive_bce) / 2 + dice_loss

        self.assertTrue(torch.allclose(parts["bce"], (negative_bce + positive_bce) / 2))
        self.assertTrue(torch.allclose(parts["dice"], dice_loss))
        self.assertTrue(torch.allclose(loss, expected))
        loss.backward()
        self.assertIsNotNone(logits.grad)
        self.assertTrue(torch.isfinite(logits.grad).all())
        self.assertEqual(logits.grad[..., 3].item(), 0.0)  # U=1 gives zero training weight.


    def test_single_student_loss_with_no_valid_weight_is_differentiable_zero(self):
        logits = torch.randn(1, 1, 1, 3, requires_grad=True)
        target = torch.zeros_like(logits)
        uncertainty = torch.zeros_like(logits)
        valid = torch.zeros_like(logits)

        loss, parts = single_student_loss(logits, target, uncertainty, valid)
        loss.backward()

        self.assertEqual(loss.item(), 0.0)
        self.assertEqual(parts["weight_sum"].item(), 0.0)
        self.assertTrue(torch.equal(logits.grad, torch.zeros_like(logits)))


    def test_guard_projection_removes_only_excess_response_direction(self):
        proposal = [torch.tensor([1.0, 2.0]), torch.tensor([-1.0])]
        gradient = [torch.tensor([1.0, 0.0]), torch.tensor([0.0])]

        safe, record = guarded_delta(proposal, gradient, 0.25, variant="G2")

        self.assertTrue(torch.allclose(safe[0], torch.tensor([0.25, 2.0])))
        self.assertTrue(torch.allclose(safe[1], proposal[1]))
        self.assertIs(record["applied"], True)
        self.assertTrue(math.isclose(record["dot_after"], 0.25, abs_tol=1e-6))
        self.assertLessEqual(record["residual"], 1e-6)


    def test_guard_g3_matches_hypothetical_safe_length_and_keeps_own_direction(self):
        proposal = [torch.tensor([2.0, 1.0])]
        gradient = [torch.tensor([1.0, 0.0])]

        safe_g2, _ = guarded_delta(proposal, gradient, 0.5, variant="G2")
        g3, record = guarded_delta(proposal, gradient, 0.5, variant="G3")

        self.assertTrue(torch.allclose(torch.linalg.vector_norm(g3[0]), torch.linalg.vector_norm(safe_g2[0])))
        self.assertTrue(torch.allclose(g3[0] / torch.linalg.vector_norm(g3[0]), proposal[0] / torch.linalg.vector_norm(proposal[0])))
        self.assertIs(record["applied"], True)


    def test_guard_leaves_nonviolating_or_zero_gradient_proposals_unchanged(self):
        proposal = [torch.tensor([-1.0, 2.0])]
        gradient = [torch.tensor([1.0, 0.0])]
        within_budget, first = guarded_delta(proposal, gradient, 0.0, variant="G1")
        zero_gradient, second = guarded_delta(proposal, [torch.zeros_like(gradient[0])], 0.0, variant="G2")

        self.assertTrue(torch.equal(within_budget[0], proposal[0]))
        self.assertTrue(torch.equal(zero_gradient[0], proposal[0]))
        self.assertEqual(first["reason"], "within_budget")
        self.assertEqual(second["reason"], "near_zero_gradient")


    def test_guard_disabled_update_is_adamw_proposal_and_skip_never_calls_guard(self):
        parameter = torch.nn.Parameter(torch.tensor([1.0, -2.0]))
        optimizer = torch.optim.AdamW([parameter], lr=1e-2, weight_decay=1e-4)
        scaler = torch.amp.GradScaler("cuda", enabled=False)
        calls = []
        (parameter.square().sum() / 2).backward()
        stepped, _, skipped = finish_local_dice_optimizer_step(
            scaler, optimizer, [parameter], 1, 1.0,
            prepare_update=lambda: calls.append("prepare"),
            apply_update=lambda old, context: calls.append("apply"),
        )
        self.assertTrue(stepped)
        self.assertFalse(skipped)
        self.assertEqual(calls, ["prepare", "apply"])

        calls.clear()
        (parameter.square().sum() / 2).backward()
        stepped, _, skipped = finish_local_dice_optimizer_step(
            scaler, optimizer, [parameter], 0, 1.0,
            prepare_update=lambda: calls.append("prepare"),
            apply_update=lambda old, context: calls.append("apply"),
        )
        self.assertFalse(stepped)
        self.assertTrue(skipped)
        self.assertEqual(calls, [])


    def test_g2_zero_budget_never_allows_positive_first_order_response(self):
        proposal = [torch.tensor([0.5, -0.25], dtype=torch.float64)]
        gradient = [torch.tensor([2.0, 1.0], dtype=torch.float64)]
        safe, record = guarded_delta(proposal, gradient, 0.0, variant="G2")
        self.assertLessEqual(record["dot_after"], 1e-12)
        self.assertTrue(torch.allclose(
            safe[0], proposal[0].float() - 0.15 * gradient[0].float()
        ))


    def test_reference_gradient_keeps_dynamic_classifier_graph_and_restores_model_mode(self):
        class TinySource(torch.nn.Module):
            def __init__(self):
                super().__init__()
                projection = torch.nn.Linear(2, 2, bias=False)
                with torch.no_grad():
                    projection.weight.copy_(torch.eye(2))
                self.project_to_decoder_channels = torch.nn.ModuleList([projection])

        class TinyDynamic(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.source_model = TinySource()
                self.mask_embedding = torch.nn.Parameter(torch.tensor([1.0, 2.0]))
                self.features = torch.nn.Parameter(torch.tensor([[[[1.0, 0.5]]], [[[0.25, 1.0]]]]))
                self.clear_forward_context()

            def clear_forward_context(self):
                self._forward_context = {}

            def forward(self, patch, _embedding, return_features=False, return_diagnostics=False):
                features = self.features.unsqueeze(0)
                mask_embedding = self.mask_embedding.reshape(1, 1, 2)
                classifier = self.source_model.project_to_decoder_channels[0](mask_embedding)[:, 0]
                logits = torch.einsum("bcdhw,bc->bdhw", features, classifier).unsqueeze(1)
                diagnostics = {"d5_pre_head": features.unsqueeze(1), "mask_embedding": mask_embedding}
                return logits, diagnostics

        model = TinyDynamic()
        model.train()
        parameters = list(model.parameters())
        for parameter in parameters:
            parameter.grad = torch.full_like(parameter, 3.0)
        old_gradients = [parameter.grad.clone() for parameter in parameters]
        record = {"points": torch.tensor([[0, 0, 0], [0, 0, 1]], dtype=torch.int32),
                  "features_w": torch.tensor([[1.0, 0.0], [0.0, 1.0]]),
                  "classifier_w": torch.tensor([0.5, 0.25]),
                  "score0": 0.0, "case_id": "case", "window_index": 0,
                  "geometry_hash": "fixed"}
        guard = ReferenceResponseGuard([record], [], None, torch.zeros(1), "G2", 42, 0.5)
        patch = torch.zeros(1, 1, 1, 1, 2)

        score, gradient, detail = guard.score_and_gradient(
            model, record, patch, parameters, "G2", with_gradient=True
        )
        score_g1, gradient_g1, _ = guard.score_and_gradient(
            model, record, patch, parameters, "G1", with_gradient=True
        )

        self.assertTrue(math.isfinite(score))
        self.assertTrue(math.isfinite(score_g1))
        self.assertTrue(model.training)
        self.assertGreater(float(torch.linalg.vector_norm(gradient[0])), 0.0)
        feature_index = next(i for i, parameter in enumerate(parameters) if parameter is model.features)
        self.assertEqual(float(torch.linalg.vector_norm(gradient[feature_index])), 0.0)
        self.assertGreater(float(torch.linalg.vector_norm(gradient_g1[feature_index])), 0.0)
        self.assertEqual(float(model.features.grad[0, 0, 0, 0]), 3.0)
        self.assertAlmostEqual(detail["reconstruction_error"], 0.0, places=6)


    def test_eval_reference_path_can_checkpoint_without_changing_eval_mode(self):
        wrapped = _CheckpointedModule(torch.nn.Sequential(
            torch.nn.Linear(3, 4), torch.nn.ReLU(), torch.nn.Linear(4, 1)
        ))
        wrapped.eval()
        wrapped.force_checkpoint = True
        inputs = torch.randn(2, 3)

        wrapped(inputs).sum().backward()

        self.assertFalse(wrapped.training)
        self.assertTrue(all(not module.training for module in wrapped.module.modules()))
        self.assertTrue(torch.isfinite(wrapped.module[0].weight.grad).all())


    def test_amp_overflow_skips_optimizer_and_guard_callbacks(self):
        class OverflowScaler:
            def __init__(self, optimizer):
                self._per_optimizer_states = {
                    id(optimizer): {"found_inf_per_device": {"cpu": torch.tensor(1.0)}}
                }
                self.calls = []

            def is_enabled(self):
                return True

            def step(self, _optimizer):
                self.calls.append("step_skipped")

            def update(self):
                self.calls.append("update")

        parameter = torch.nn.Parameter(torch.tensor([1.0]))
        optimizer = torch.optim.AdamW([parameter], lr=1e-2)
        parameter.grad = torch.tensor([0.5])
        scaler = OverflowScaler(optimizer)
        callbacks = []

        stepped, grad_norm, skipped = finish_local_dice_optimizer_step(
            scaler, optimizer, [parameter], 1, 1.0,
            prepare_update=lambda: callbacks.append("prepare"),
            apply_update=lambda old, context: callbacks.append("apply"),
        )

        self.assertFalse(stepped)
        self.assertTrue(skipped)
        self.assertIsNone(grad_norm)
        self.assertEqual(float(parameter.detach()), 1.0)
        self.assertEqual(scaler.calls, ["step_skipped", "update"])
        self.assertEqual(callbacks, [])


    def test_latest_checkpoint_resume_restores_student_optimizer_ema_and_rng(self):
        class TinyAdapterModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.adapter = torch.nn.Module()
                self.adapter.lora_value = torch.nn.Parameter(torch.tensor([1.0, -2.0]))

        class TinyTeacher:
            def __init__(self, student):
                self.teacher_parameters = [student.detach().clone() + 0.25]
                self.decay = 0.99
                self.update_count = 3

            def state_dict(self):
                return [parameter.detach().cpu() for parameter in self.teacher_parameters]

        def make_experiment():
            experiment = types.SimpleNamespace()
            experiment.variant = "G1"
            experiment.model = TinyAdapterModel()
            parameter = experiment.model.adapter.lora_value
            experiment.teacher = TinyTeacher(parameter)
            experiment.optimizer = torch.optim.AdamW([parameter], lr=1e-2)
            experiment.scheduler = torch.optim.lr_scheduler.StepLR(
                experiment.optimizer, step_size=1, gamma=0.5
            )
            experiment.scaler = torch.amp.GradScaler("cuda", enabled=False)
            experiment.successful_steps = 0
            experiment.teacher_prompt_forwards = 0
            experiment.student_prompt_forwards = 0
            experiment.amp_overflow_count = 0
            experiment.config = {"test": "checkpoint-resume"}
            experiment.generator = torch.Generator().manual_seed(12)
            experiment.views = types.SimpleNamespace(
                generator=torch.Generator().manual_seed(13),
                python_generator=random.Random(14),
            )
            return experiment

        source = make_experiment()
        source.model.adapter.lora_value.grad = torch.ones_like(source.model.adapter.lora_value)
        source.optimizer.step()
        source.scheduler.step()
        source.successful_steps = 7
        source.teacher.update_count = 6
        source.generator.manual_seed(112)
        source.views.generator.manual_seed(113)
        source.views.python_generator.seed(114)
        saved_student = source.model.adapter.lora_value.detach().clone()
        saved_teacher = source.teacher.teacher_parameters[0].clone()
        expected_sampler = source.generator.get_state().clone()
        expected_view = source.views.generator.get_state().clone()
        expected_python = source.views.python_generator.getstate()

        with tempfile.TemporaryDirectory() as temporary:
            checkpoint = Path(temporary) / "latest.ckpt"
            EMASelfTrainingExperiment.save_checkpoint(
                source, checkpoint, 42, extra={"config_hash": "resume-test"}
            )
            restored = make_experiment()
            with torch.no_grad():
                restored.model.adapter.lora_value.fill_(99.0)
            resumed_iteration = _restore_checkpoint(restored, checkpoint)

        self.assertEqual(resumed_iteration, 42)
        self.assertTrue(torch.equal(restored.model.adapter.lora_value, saved_student))
        self.assertTrue(torch.equal(restored.teacher.teacher_parameters[0], saved_teacher))
        self.assertEqual(restored.successful_steps, 7)
        self.assertEqual(restored.teacher.update_count, 6)
        self.assertTrue(torch.equal(restored.generator.get_state(), expected_sampler))
        self.assertTrue(torch.equal(restored.views.generator.get_state(), expected_view))
        self.assertEqual(restored.views.python_generator.getstate(), expected_python)
        self.assertEqual(restored.scheduler.last_epoch, source.scheduler.last_epoch)
        self.assertEqual(
            restored.optimizer.state_dict()["param_groups"][0]["lr"],
            source.optimizer.state_dict()["param_groups"][0]["lr"],
        )


    def test_unconstrained_optimizer_step_matches_plain_adamw(self):
        initial = torch.tensor([1.25, -0.5])
        guarded_parameter = torch.nn.Parameter(initial.clone())
        plain_parameter = torch.nn.Parameter(initial.clone())
        guarded_optimizer = torch.optim.AdamW([guarded_parameter], lr=1e-2, weight_decay=1e-4)
        plain_optimizer = torch.optim.AdamW([plain_parameter], lr=1e-2, weight_decay=1e-4)
        scaler = torch.amp.GradScaler("cuda", enabled=False)
        (guarded_parameter.square().sum() / 2).backward()
        (plain_parameter.square().sum() / 2).backward()
        stepped, _, skipped = finish_local_dice_optimizer_step(
            scaler, guarded_optimizer, [guarded_parameter], 1, 1.0
        )
        plain_optimizer.step()

        self.assertTrue(stepped)
        self.assertFalse(skipped)
        self.assertTrue(torch.equal(guarded_parameter, plain_parameter))


if __name__ == "__main__":
    unittest.main()
