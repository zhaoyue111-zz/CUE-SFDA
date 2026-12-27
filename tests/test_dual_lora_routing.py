from __future__ import annotations

import random
import sys
from types import SimpleNamespace
from pathlib import Path

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from cue_sfda.engine.ema_self_training import SharedBackboneEMATeacher, EMASelfTrainingExperiment
from cue_sfda.engine.otsu_ema_self_training import _restore_checkpoint
from cue_sfda.engine.paired_training import pair_loss, recovery_loss
from cue_sfda.engine.local_dice_training import MLMP_VARIANTS
from cue_sfda.modeling.lora import (
    LoRALinear,
    configure_lora_route,
    inject_recovery_lora,
    dual_lora_route_for_case,
    lora_state_dict,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/voxtell_dual"))
from train_group import stamp_group_identity


class TinyDualLoRA(nn.Module):
    def __init__(self):
        super().__init__()
        self.projection = LoRALinear(nn.Linear(5, 4), rank=2, alpha=4.0)
        inject_recovery_lora(self)

    def forward(self, x):
        return self.projection(x)


def test_dual_groups_are_mlmp_and_group_identity_is_shared():
    for group in ("DWI_P_Split", "DWI_P_Isolate"):
        assert group in MLMP_VARIANTS
        resolved = stamp_group_identity({"local_dice": {"night_variant": "DWI_J"}}, group)
        assert resolved["group"] == group
        assert resolved["local_dice"]["night_variant"] == group


def component_parameters(model, component):
    token = ".recovery_lora_" if component == "recovery" else ".lora_"
    return [(name, parameter) for name, parameter in model.named_parameters() if token in name]


def component_snapshot(model, component):
    return [parameter.detach().clone() for _name, parameter in component_parameters(model, component)]


def changed(model, component, before):
    return any(not torch.equal(parameter.detach(), old)
               for (_name, parameter), old in zip(component_parameters(model, component), before, strict=True))


def test_dual_lora_routing_and_adamw_isolation_with_ema_checkpoint(tmp_path):
    torch.manual_seed(42)
    model = TinyDualLoRA()
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=1e-2, weight_decay=0.2)
    x = torch.randn(2, 9, 5)
    assert dual_lora_route_for_case("DWI_P_Split", "high") == (("base",), ("base",))
    assert dual_lora_route_for_case("DWI_P_Split", "low") == (
        ("base", "recovery"), ("base", "recovery"))
    assert dual_lora_route_for_case("DWI_P_Isolate", "low") == (
        ("base", "recovery"), ("recovery",))
    assert dual_lora_route_for_case("DWI_P_Isolate", "high") == (("base",), ("base",))
    assert dual_lora_route_for_case("DWI_P_Split", "high", paired=True) == (
        ("base", "recovery"), ("recovery",))
    for group in ("DWI_Split_Feature", "DWI_Split_Feature_Conflict"):
        assert dual_lora_route_for_case(group, "high") == (("base",), ("base",))
        assert dual_lora_route_for_case(group, "low") == (
            ("base", "recovery"), ("base", "recovery"))
        assert dual_lora_route_for_case(group, "low", paired=True) == (
            ("base", "recovery"), ("recovery",))

    # High-quality real case: Base receives gradients; Recovery is absent.
    configure_lora_route(model, enabled=("base",), trainable=("base",))
    optimizer.zero_grad(set_to_none=True)
    model(x).square().mean().backward()
    assert any(parameter.grad is not None for _name, parameter in component_parameters(model, "base"))
    assert all(parameter.grad is None for _name, parameter in component_parameters(model, "recovery"))
    recovery_before = component_snapshot(model, "recovery")
    optimizer.step()
    assert not changed(model, "recovery", recovery_before)

    # Low-quality P-Split case: both adapters get gradients and updates.
    configure_lora_route(model, enabled=("base", "recovery"),
                         trainable=("base", "recovery"))
    optimizer.zero_grad(set_to_none=True)
    model(x).square().mean().backward()
    assert all(parameter.grad is not None for _name, parameter in component_parameters(model, "base"))
    assert all(parameter.grad is not None for _name, parameter in component_parameters(model, "recovery"))
    base_before = component_snapshot(model, "base")
    recovery_before = component_snapshot(model, "recovery")
    optimizer.step()
    assert changed(model, "base", base_before)
    assert changed(model, "recovery", recovery_before)

    # Low-quality P-Isolate case: Base contributes to forward and input gradients,
    # but gets no parameter gradients or AdamW momentum/decay update.
    configure_lora_route(model, enabled=("base", "recovery"), trainable=("recovery",))
    optimizer.zero_grad(set_to_none=True)
    base_before = component_snapshot(model, "base")
    recovery_before = component_snapshot(model, "recovery")
    x_isolate = x.detach().clone().requires_grad_(True)
    model(x_isolate).square().mean().backward()
    assert all(parameter.grad is None for _name, parameter in component_parameters(model, "base"))
    assert any(parameter.grad is not None for _name, parameter in component_parameters(model, "recovery"))

    assert x_isolate.grad is not None and torch.isfinite(x_isolate.grad).all()
    optimizer.step()
    assert not changed(model, "base", base_before)
    assert changed(model, "recovery", recovery_before)

    # The real-image feature auxiliary follows the same Recovery-only route.
    from cue_sfda.engine.dwi_feature_training import feature_region_loss
    configure_lora_route(model, enabled=("base", "recovery"), trainable=("recovery",))
    optimizer.zero_grad(set_to_none=True)
    base_before = component_snapshot(model, "base")
    recovery_before = component_snapshot(model, "recovery")
    feature_logits = model(x[:1, :1]).reshape(1, 1, 1, 1, 4)
    positive = torch.tensor([[[[[True, True, False, False]]]]])
    negative = ~positive
    targets = torch.full_like(feature_logits, 0.9)
    negative_targets = torch.full_like(feature_logits, 0.1)
    feature_loss, _ = feature_region_loss(feature_logits, positive, negative,
                                          targets, negative_targets)
    feature_loss.backward()
    assert all(parameter.grad is None for _name, parameter in component_parameters(model, "base"))
    assert any(parameter.grad is not None for _name, parameter in component_parameters(model, "recovery"))
    optimizer.step()
    assert not changed(model, "base", base_before)
    assert changed(model, "recovery", recovery_before)

    # P synthetic weak/control pair: Recovery only is trainable in both groups.
    configure_lora_route(model, enabled=("base", "recovery"), trainable=("recovery",))
    optimizer.zero_grad(set_to_none=True)
    weak = checkpoint(model, x * 0.93, use_reentrant=False).float().reshape(1, -1)
    control = checkpoint(model, x * 0.71, use_reentrant=False).float().reshape(1, -1)
    raw_s1 = torch.tensor([0.8])
    raw_s0 = torch.tensor([-0.2])
    raw_sa = torch.tensor([0.1])
    pair, _ = pair_loss(weak, control, raw_s1, raw_s0, raw_sa)
    recovery = recovery_loss(weak, torch.full_like(weak, 0.6))
    (pair + recovery).backward()
    assert all(parameter.grad is None for _name, parameter in component_parameters(model, "base"))
    assert any(parameter.grad is not None for _name, parameter in component_parameters(model, "recovery"))

    # Accumulation keeps the high-case Base gradient while a later pair adds
    # Recovery-only gradients in the same optimizer accumulation window.
    optimizer.zero_grad(set_to_none=True)
    configure_lora_route(model, enabled=("base",), trainable=("base",))
    model(x).sum().backward()
    base_grad_after_high = [parameter.grad.detach().clone()
                            for _name, parameter in component_parameters(model, "base")]
    configure_lora_route(model, enabled=("base", "recovery"), trainable=("recovery",))
    model(x * 0.8).square().mean().backward()
    assert all(torch.equal(parameter.grad, old)
               for (_name, parameter), old in zip(component_parameters(model, "base"),
                                                  base_grad_after_high, strict=True))
    assert any(parameter.grad is not None for _name, parameter in component_parameters(model, "recovery"))

    runtime = SimpleNamespace(trainable_parameters=parameters)
    teacher = SharedBackboneEMATeacher(SimpleNamespace(model=model, trainable_parameters=parameters), 0.99)
    for parameter in parameters:
        with torch.no_grad():
            parameter.add_(0.01)
    teacher.update()
    assert teacher.update_count == 1
    assert len(teacher.state_dict()) == len(parameters)
    assert any("recovery_lora_" in name for name in lora_state_dict(model))

    views = SimpleNamespace(generator=torch.Generator().manual_seed(1),
                            python_generator=random.Random(1))
    fake = SimpleNamespace(
        variant="dual-lora-test", model=model, runtime=runtime, teacher=teacher,
        optimizer=optimizer,
        scaler=torch.amp.GradScaler("cuda", enabled=False), successful_steps=3,
        config={"test": True}, generator=torch.Generator().manual_seed(2), views=views,
    )
    checkpoint_path = tmp_path / "latest.ckpt"
    EMASelfTrainingExperiment.save_checkpoint(fake, checkpoint_path, 3)
    expected = {name: value.clone() for name, value in lora_state_dict(model).items()}
    with torch.no_grad():
        for _name, parameter in model.named_parameters():
            parameter.add_(1.0)
    restored_iteration = _restore_checkpoint(fake, checkpoint_path)
    assert restored_iteration == 3
    assert all(torch.equal(value, lora_state_dict(model)[name]) for name, value in expected.items())
