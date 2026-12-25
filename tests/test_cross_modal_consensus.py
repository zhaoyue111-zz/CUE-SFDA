from __future__ import annotations

import torch
from torch import nn
from pathlib import Path
from types import SimpleNamespace

from cue_sfda.evaluation import predict_volume
from cue_sfda.method.augmentations import AugmentedView, StrongViewGenerator
from cue_sfda.modeling.cross_modal_consensus import (
    CrossModalConsensusArchitecture,
)
from scripts.voxtell_single_dice.dispatch import _configuration
from cue_sfda.modeling.voxtell import DynamicVoxTell


class _SourceShape:
    def __init__(self) -> None:
        self.query_dim = 8
        self.project_to_decoder_channels = nn.ModuleList([nn.Linear(8, 12)])
        self.encoder = nn.Module()
        self.encoder.output_channels = [2, 3, 4, 5, 6, 7]


class _FakeEncoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.output_channels = [2, 3, 4, 5, 6, 7]

    def forward(self, image):
        return [image.expand(-1, channels, -1, -1, -1) for channels in self.output_channels]


class _FakeTransformer(nn.Module):
    def forward(self, tgt, memory, pos=None, **_kwargs):
        return tgt + memory.mean(dim=0, keepdim=True), memory.new_zeros((tgt.shape[1], tgt.shape[0], memory.shape[0]))


class _FakeSource(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.query_dim = 8
        self.encoder = _FakeEncoder()
        self.transformer_decoder = _FakeTransformer()
        self.project_to_decoder_channels = nn.ModuleList(
            [nn.Linear(8, 12) for _ in range(5)]
        )

    def forward(self, image, text_embedding, return_decoder_outputs=False,
                return_features=False, return_diagnostics=False):
        skips = self.encoder(image)
        memory = image.mean(dim=1).flatten(1).transpose(0, 1).unsqueeze(-1).expand(-1, -1, 8)
        query, attention = self.transformer_decoder(
            text_embedding.transpose(0, 1), memory, pos=torch.zeros_like(memory)
        )
        query = query.transpose(0, 1)
        projected = [projection(query) for projection in self.project_to_decoder_channels]
        feature = image.expand(-1, 12, -1, -1, -1) + projected[1][:, 0, :, None, None, None]
        w0 = projected[0]
        d5 = torch.einsum("bcdhw,bnc->bndhw", feature, w0)
        d4 = d5 + projected[2].mean(dim=-1)[:, :, None, None, None]
        d3 = d5 + projected[3].mean(dim=-1)[:, :, None, None, None]
        outputs = [d5, d4, d3, d4, d5]
        selected = outputs if return_decoder_outputs else d5
        diagnostics = {
            "mask_embedding": query,
            "cross_attention": attention,
            "d5_pre_head": feature[:, None],
        }
        if return_features or return_diagnostics:
            return selected, diagnostics
        return selected


def test_augmented_view_aligns_model_and_valid_mask_on_native_dhw_grid():
    original = torch.arange(2 * 3 * 4).reshape(1, 1, 2, 3, 4)
    view = AugmentedView(image=torch.flip(original, dims=(2, 4)), flipped_axes=(2, 4))

    assert torch.equal(view.align_model_output(view.image), original)
    assert torch.equal(view.valid_mask_for_model(original), view.image)


def test_strong_view_flips_the_effective_valid_region_with_the_image():
    generator = StrongViewGenerator(
        {
            "num_views": 2,
            "style_mix_probability": 0.0,
            "noise_std": 0.0,
            "gamma_range": [1.0, 1.0],
            "brightness_range": [1.0, 1.0],
            "blur_probability": 0.0,
        },
        seed=7,
    )
    random_values = iter((0.5, 0.5, 0.0, 1.0, 0.0))
    generator._rand = lambda: next(random_values)
    image = torch.zeros(1, 1, 2, 3, 4)
    image[..., 0, 0, 0] = 1.0

    view = generator._strong_view(image, torch.zeros_like(image))

    assert view.flipped_axes == (2, 4)
    assert torch.equal(view.image, torch.flip(image, dims=(2, 4)))


def test_inference_architecture_validity_matches_full_cropped_roi():
    class _IdentityNormalizer:
        def run(self, image, _segmentation):
            return image

    class _ContextModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.architecture = object()
            self.context_masks = []

        def set_forward_context(self, **context):
            self.context_masks.append(context["architecture_valid_mask"].clone())

        def clear_forward_context(self):
            pass

        def forward(self, image, _embedding):
            return torch.zeros(
                image.shape[0], 1, *image.shape[-3:], device=image.device
            )

    image = torch.ones(1, 4, 4, 4, dtype=torch.float32).numpy()
    image[0, 1, 1, 1] = 0.0  # Internal background remains inside the cached ROI.
    model = _ContextModel()
    runtime = SimpleNamespace(
        model=model, device=torch.device("cpu"), embedding=torch.zeros(1, 1, 8)
    )
    config = {
        "data": {"patch_size": [4, 4, 4]},
        "model": {"amp": False},
        "evaluation": {"tile_step_size": 1.0, "threshold": 0.5},
    }

    predict_volume(runtime, image, _IdentityNormalizer(), config)

    assert len(model.context_masks) == 1
    assert torch.equal(model.context_masks[0], torch.ones_like(model.context_masks[0]))


def test_consensus_zero_initialization_preserves_base_logits_and_has_gradient():
    torch.manual_seed(19)
    architecture = CrossModalConsensusArchitecture(_SourceShape(), "A3", rank=3)
    query = torch.randn(1, 1, 8)
    feature = torch.randn(1, 12, 8, 7, 6)
    d3 = torch.randn(1, 1, 4, 4, 3)
    d4 = torch.randn(1, 1, 6, 5, 4)
    skip3 = torch.randn(1, 4, 5, 4, 3)
    skip4 = torch.randn(1, 3, 6, 5, 4)
    image = torch.randn(1, 1, 8, 7, 6)
    valid = torch.ones_like(image)
    valid[..., :2, :, :] = 0

    residual = architecture.reconstruction(
        query, feature, d3, d4, skip3, skip4, image, valid
    )
    assert torch.equal(residual, torch.zeros_like(residual))
    (residual * torch.randn_like(residual)).sum().backward()
    assert architecture.reconstruction.coefficient_body[-1].weight.grad is not None
    assert torch.count_nonzero(architecture.reconstruction.coefficient_body[-1].weight.grad) > 0


def test_a2_and_a3_have_identical_parameter_initialization():
    torch.manual_seed(23)
    a2 = CrossModalConsensusArchitecture(_SourceShape(), "A2", rank=4)
    torch.manual_seed(23)
    a3 = CrossModalConsensusArchitecture(_SourceShape(), "A3", rank=4)

    assert set(a2.state_dict()) == set(a3.state_dict())
    assert all(torch.equal(a2.state_dict()[key], a3.state_dict()[key]) for key in a2.state_dict())
    assert a2.reconstruction.spatial_mode == "global"
    assert a3.reconstruction.spatial_mode == "voxelwise"


def test_residual_attention_is_identity_at_step_zero_and_trainable():
    torch.manual_seed(29)
    architecture = CrossModalConsensusArchitecture(_SourceShape(), "A1", rank=2)
    query = torch.randn(1, 1, 8)
    memory = torch.randn(1, 13, 8)

    adapted = architecture.adapted_query(query, memory)
    assert torch.equal(adapted, query)
    adapted.square().sum().backward()
    assert architecture.adapter.output_projection.weight.grad is not None
    assert torch.count_nonzero(architecture.adapter.output_projection.weight.grad) > 0


def test_dynamic_voxtell_hook_path_preserves_step_zero_logits_and_trains_architecture():
    torch.manual_seed(31)
    source = _FakeSource()
    model = DynamicVoxTell(source, (8, 7, 6), architecture_variant="A2", architecture_rank=2)
    image = torch.randn(1, 1, 8, 7, 6)
    embedding = torch.randn(1, 1, 8)
    valid = torch.ones_like(image)
    valid[..., :2, :, :] = 0

    with torch.no_grad():
        reference = source(image, embedding)
        model.set_forward_context(architecture_valid_mask=valid)
        actual = model(image, embedding)
    assert torch.allclose(actual, reference, atol=1e-6, rtol=0)

    model.set_forward_context(architecture_valid_mask=valid)
    model(image, embedding).sum().backward()
    assert model.architecture.reconstruction.coefficient_body[-1].weight.grad is not None
    assert torch.count_nonzero(model.architecture.reconstruction.coefficient_body[-1].weight.grad) > 0


def test_dispatch_enforces_a2_schedule_and_architecture_without_changing_loss():
    params = {
        "steps": 600,
        "validation_steps": [0, 5, 10, 20, *range(30, 601, 30)],
        "learning_rate": 1e-5,
        "weight_decay": 1e-4,
        "rank": 8,
        "alpha": 16.0,
        "dropout": 0.0,
        "ema_decay": 0.99,
        "ema_every": 100,
        "sampling_high_probability": 0.75,
        "prompt": "liver cancer",
        "prompts": ["liver cancer", "liver tumor", "HCC", "hepatocellular carcinoma"],
        "training_budget": 600,
        "loss": {"voxel_weight": "S", "dice_denominator": "sum_a_times_p_plus_y"},
    }
    resolved = _configuration(
        {"method": "A2", "variant": "cross_modal_consensus_v1", "seed": 42, "params": params},
        Path("/tmp/cue-sfda-a2-test"),
    )

    assert resolved["model"]["architecture_variant"] == "A2"
    assert resolved["experiment"]["max_steps"] == 600
    assert resolved["experiment"]["early_stopping_patience"] == 10
    assert resolved["experiment"]["validation_steps"] == params["validation_steps"]
    assert resolved["_job"]["method"] == "A2"
    assert resolved["train"]["learning_rate"] == 1e-5
