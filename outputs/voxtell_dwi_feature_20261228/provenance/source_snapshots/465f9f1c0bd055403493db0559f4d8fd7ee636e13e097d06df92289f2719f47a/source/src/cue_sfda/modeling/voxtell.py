from __future__ import annotations

import gc
import hashlib
import json
import pydoc
import sys
from dataclasses import dataclass
from pathlib import Path

import torch
from einops import rearrange
from torch import nn
import torch.nn.functional as F

from cue_sfda.modeling.lora import (
    freeze_except_lora,
    inject_decoder_qkv_lora,
    inject_linear_lora,
)
from cue_sfda.modeling.cross_modal_consensus import CrossModalConsensusArchitecture
from cue_sfda.modeling.boundary_relocation import BoundaryRelocationHead


_TORCHVISION_NMS_LIBRARY = None


class DynamicVoxTell(nn.Module):
    """VoxTell forward pass with positional encodings derived from patch size."""

    def __init__(
        self,
        source_model: nn.Module,
        native_patch_size: tuple[int, int, int],
        architecture_variant: str | None = None,
        architecture_rank: int = 8,
    ) -> None:
        super().__init__()
        self.source_model = source_model
        self.native_patch_size = tuple(int(value) for value in native_patch_size)
        self.architecture_variant = architecture_variant
        self.architecture = (
            BoundaryRelocationHead(
                int(source_model.project_to_decoder_channels[0][-1].out_features)
                if hasattr(source_model.project_to_decoder_channels[0][-1], "out_features")
                else next(
                    module.out_features
                    for module in reversed(list(source_model.project_to_decoder_channels[0].modules()))
                    if isinstance(module, nn.Linear)
                ),
                architecture_variant,
            )
            if architecture_variant in {"BR0", "BR1", "BR2"}
            else CrossModalConsensusArchitecture(
                source_model, architecture_variant, int(architecture_rank)
            )
            if architecture_variant is not None
            else None
        )
        # The MLMP experiment installs a per-forward context here. Keeping the
        # hooks in the CUE wrapper leaves the external VoxTell checkout read-only.
        self._forward_context: dict[str, object] = {}

    def train(self, mode: bool = True):
        super().train(mode)
        if isinstance(self.architecture, BoundaryRelocationHead):
            # BR0/BR1/BR2 train a small post-head only. Keep every stochastic or
            # stateful layer in the shared W path in inference mode as well.
            self.source_model.eval()
        return self

    def set_forward_context(self, **context: object) -> None:
        """Set input-local attention and decoder-gate context for the next forward.

        The context is deliberately explicit. Callers must replace it before
        every teacher/student prompt pass, which prevents a gate from one patch
        or prompt leaking into a later checkpoint recomputation.
        """
        self._forward_context = dict(context)

    def clear_forward_context(self) -> None:
        self._forward_context = {}

    @staticmethod
    def _replace_lora_subset(model: nn.Module, state: dict[str, torch.Tensor]) -> None:
        current = model.state_dict()
        resolved = {}
        for name, value in state.items():
            key = name if name in current else name.removeprefix("source_model.")
            if key in current:
                resolved[key] = value
            else:
                resolved[name] = value
        missing = sorted(name for name in resolved if name not in current)
        if missing:
            raise RuntimeError(f"W reference contains LoRA keys absent from model: {missing[:5]}")
        with torch.no_grad():
            for name, value in resolved.items():
                current[name].copy_(value.to(device=current[name].device, dtype=current[name].dtype))

    def _call_with_attention_bias(self, image, text_embedding, bias, **kwargs):
        if bias is None:
            return self.source_model(image, text_embedding, **kwargs)
        decoder = self.source_model.transformer_decoder

        def add_bias(_module, args, call_kwargs):
            if "memory_mask" in call_kwargs and call_kwargs["memory_mask"] is not None:
                raise RuntimeError("VoxTell already supplied a memory mask; refusing to combine ambiguously")
            memory = call_kwargs.get("memory", args[1] if len(args) > 1 else None)
            if memory is None:
                raise RuntimeError("Could not locate VoxTell image memory for attention bias")
            call_kwargs["memory_mask"] = bias.to(device=memory.device, dtype=memory.dtype)
            return args, call_kwargs

        handle = decoder.register_forward_pre_hook(add_bias, with_kwargs=True)
        try:
            return self.source_model(image, text_embedding, **kwargs)
        finally:
            handle.remove()

    def _call_with_decoder_gates(self, image, text_embedding, gate, reference_state, **kwargs):
        """Apply G_W + M(G_adapt-G_W) to D1-D4 fusion channels.

        A read-only pre-hook on the next up-convolution sees the 32 appended
        text-guidance channels after the preceding einsum and before they enter
        the next decoder stage. This is exactly the decoder's concatenated
        representation, and avoids editing the installed VoxTell source.
        """
        if gate is None or reference_state is None:
            raise ValueError("Internal gates require both a mask and frozen W LoRA state")
        source = self.source_model
        decoder = source.decoder
        heads = int(decoder.num_heads)
        mask = gate.detach().to(device=image.device, dtype=torch.float32)
        if mask.ndim == 4:
            mask = mask.unsqueeze(1)
        if mask.ndim != 5 or mask.shape[1] != 1:
            raise ValueError(f"Expected gate [B,1,D,H,W], got {tuple(mask.shape)}")

        # The W path is evaluated with all of its learned LoRA state, while the
        # newly added middle adapters retain their zero initialization.
        student_state = {
            name: value.detach().clone()
            for name, value in source.state_dict().items()
            if ".lora_" in name or ".recovery_lora_" in name
        }
        self._replace_lora_subset(source, reference_state)
        references: dict[int, torch.Tensor] = {}
        handles = []
        try:
            for stage_index in range(4):
                def capture(_module, args, index=stage_index):
                    if not args or args[0].shape[1] < heads:
                        raise RuntimeError(f"D{index + 1} fusion channels were not found")
                    references[index] = args[0][:, -heads:].detach().float()
                handles.append(decoder.transpconvs[stage_index + 1].register_forward_pre_hook(capture))
            with torch.no_grad():
                self._call_with_attention_bias(image, text_embedding, None, **kwargs)
        finally:
            for handle in handles:
                handle.remove()
            self._replace_lora_subset(source, student_state)
        if set(references) != set(range(4)):
            raise RuntimeError(f"Incomplete D1-D4 reference capture: {sorted(references)}")

        handles = []
        gate_stats = []
        try:
            for stage_index in range(4):
                reference = references[stage_index]
                def apply(_module, args, index=stage_index, ref=reference):
                    value = args[0]
                    if value.shape[1] < heads:
                        raise RuntimeError(f"D{index + 1} fusion channels were not found")
                    adapted = value[:, -heads:]
                    pooled_num = F.adaptive_avg_pool3d(mask, adapted.shape[-3:])
                    pooled_den = F.adaptive_avg_pool3d(torch.ones_like(mask), adapted.shape[-3:])
                    projected = (pooled_num / pooled_den.clamp_min(1e-6)).clamp_(0.0, 1.0)
                    guided = ref.to(device=value.device, dtype=value.dtype) + projected.to(value.dtype) * (
                        adapted - ref.to(device=value.device, dtype=value.dtype)
                    )
                    output = value.clone()
                    output[:, -heads:] = guided
                    gate_stats.append({
                        "stage": f"D{index + 1}",
                        "mean": float(projected.detach().mean()),
                        "coverage": float((projected.detach() > 0).float().mean()),
                        "change": float((guided.detach().float() - ref.to(value.device).float()).abs().mean()),
                    })
                    return (output, *args[1:])
                handles.append(decoder.transpconvs[stage_index + 1].register_forward_pre_hook(apply))
            result = self._call_with_attention_bias(image, text_embedding, None, **kwargs)
        finally:
            for handle in handles:
                handle.remove()
        self._forward_context["gate_stats"] = gate_stats
        return result

    def _call_with_cross_modal_architecture(
        self,
        image: torch.Tensor,
        text_embedding: torch.Tensor,
        *,
        return_diagnostics: bool = False,
        return_features: bool = False,
    ):
        if self.architecture is None:
            raise RuntimeError("cross-modal architecture was not initialized")
        source = self.source_model
        captured: dict[str, object] = {}

        def capture_skips(_module, _args, output):
            captured["skips"] = output

        def adapt_query(_module, args, call_kwargs, output):
            if not isinstance(output, tuple) or len(output) < 2:
                raise RuntimeError("VoxTell transformer decoder returned an unknown structure")
            memory = call_kwargs.get("memory", args[1] if len(args) > 1 else None)
            position = call_kwargs.get("pos")
            if memory is None:
                raise RuntimeError("VoxTell transformer decoder did not expose image memory")
            if position is not None:
                memory = memory + position
            q0_sequence, attention = output[0], output[1]
            q0 = q0_sequence.transpose(0, 1)
            q_s = self.architecture.adapted_query(q0, memory.transpose(0, 1))
            captured["q0"] = q0
            captured["q_s"] = q_s
            return (q_s.transpose(0, 1), *output[1:])

        def restore_original_query(_module, args):
            q0 = captured.get("q0")
            if q0 is None:
                raise RuntimeError("W text query was not captured before D5 projection")
            return (q0, *args[1:])

        def capture_w0(_module, _args, output):
            captured["w0"] = output

        handles = [
            source.encoder.register_forward_hook(capture_skips),
            source.transformer_decoder.register_forward_hook(
                adapt_query, with_kwargs=True
            ),
            source.project_to_decoder_channels[0].register_forward_pre_hook(
                restore_original_query
            ),
            source.project_to_decoder_channels[0].register_forward_hook(capture_w0),
        ]
        needs_consensus = self.architecture.reconstruction is not None
        try:
            outputs, diagnostics = source(
                image,
                text_embedding,
                return_decoder_outputs=needs_consensus,
                return_features=True,
                return_diagnostics=True,
            )
        finally:
            for handle in handles:
                handle.remove()

        feature = diagnostics["d5_pre_head"][:, 0]
        w0 = captured.get("w0")
        q_s = captured.get("q_s")
        skips = captured.get("skips")
        if w0 is None or q_s is None or skips is None:
            raise RuntimeError("cross-modal forward did not capture query, head, or skips")
        prediction = torch.einsum("bchwd,bnc->bnhwd", feature, w0)
        if needs_consensus:
            if not isinstance(outputs, list) or len(outputs) < 3:
                raise RuntimeError("D3/D4 decoder responses were not returned")
            valid = self._forward_context.get("architecture_valid_mask")
            if valid is None:
                valid = torch.ones(
                    (image.shape[0], 1, *prediction.shape[-3:]),
                    device=image.device,
                    dtype=torch.float32,
                )
            else:
                valid = valid.to(device=image.device, dtype=torch.float32)
            residual = self.architecture.reconstruction(
                q_s,
                feature,
                outputs[2][:, :1],
                outputs[1][:, :1],
                skips[-4],
                skips[-5],
                image,
                valid,
            )
            prediction = prediction + residual

        if return_diagnostics:
            diagnostics = dict(diagnostics)
            diagnostics.update({"q0": captured["q0"], "q_s": q_s, "w0": w0})
            return prediction, diagnostics
        if return_features:
            return prediction, feature
        return prediction

    def _call_with_boundary_relocation(
        self,
        image: torch.Tensor,
        text_embedding: torch.Tensor,
        *,
        return_diagnostics: bool = False,
        return_features: bool = False,
    ):
        """Run the frozen W path and relocate only its final logit field."""
        if not isinstance(self.architecture, BoundaryRelocationHead):
            raise RuntimeError("boundary relocation head was not initialized")
        decoder = self.source_model.decoder
        if len(decoder.transpconvs) < 5 or int(decoder.num_heads) != 32:
            raise ValueError("boundary relocation requires five decoder stages and 32 fusion channels")
        captured: dict[str, torch.Tensor] = {}

        def capture(name: str):
            def hook(_module, args):
                if not args or args[0].ndim != 5 or args[0].shape[1] < 32:
                    raise RuntimeError(f"VoxTell {name} fusion channels were not found")
                captured[name] = args[0][:, -32:].detach().float()
            return hook

        # The next stage's transposed convolution receives the preceding
        # decoder feature concatenated with the 32-channel text fusion.
        handles = [
            decoder.transpconvs[3].register_forward_pre_hook(capture("d3_fusion")),
            decoder.transpconvs[4].register_forward_pre_hook(capture("d4_fusion")),
        ]
        try:
            with torch.no_grad():
                base_logits, diagnostics = self.source_model(
                    image,
                    text_embedding,
                    return_features=True,
                    return_diagnostics=True,
                )
        finally:
            for handle in handles:
                handle.remove()
        if isinstance(base_logits, list):
            if not base_logits:
                raise RuntimeError("frozen VoxTell returned no logits")
            base_logits = base_logits[0]
        if set(captured) != {"d3_fusion", "d4_fusion"}:
            raise RuntimeError(f"incomplete D3/D4 feature capture: {sorted(captured)}")
        d5_feature = diagnostics.get("d5_pre_head")
        if not torch.is_tensor(d5_feature) or d5_feature.ndim != 6 or d5_feature.shape[1] != 1:
            raise RuntimeError("frozen VoxTell did not return a single-prompt D5 pre-head feature")
        d5_feature = d5_feature[:, 0].detach().float()
        spacing = self._forward_context.get("architecture_spacing_mm")
        if spacing is None:
            raise ValueError("boundary relocation requires physical D/H/W voxel spacing")
        valid = self._forward_context.get("architecture_valid_mask")
        if valid is not None:
            valid = valid.to(device=image.device, dtype=torch.float32)
        perturbation = self._forward_context.get("boundary_perturbation_mm")
        if perturbation is not None:
            perturbation = perturbation.to(device=image.device, dtype=torch.float32)
        candidate_logits = base_logits.float()
        if perturbation is not None:
            from cue_sfda.modeling.boundary_relocation import warp_logits_locally

            candidate_logits, _ = warp_logits_locally(candidate_logits, perturbation, spacing, valid)
        prediction, head_diagnostics = self.architecture(
            captured["d3_fusion"],
            captured["d4_fusion"],
            d5_feature,
            candidate_logits,
            spacing,
            valid,
            perturbation,
        )
        self._forward_context["boundary_diagnostics"] = {
            "base_logits": base_logits.detach(),
            "candidate_logits": candidate_logits.detach(),
            "output_logits": prediction,
            "displacement_mm": head_diagnostics["displacement_mm"],
            "gate": head_diagnostics["gate"],
            "safe_sampling_mask": head_diagnostics["safe_sampling_mask"],
            "conditioned_perturbation_mm": head_diagnostics.get("conditioned_perturbation_mm"),
            "synthetic_perturbation_applied": perturbation is not None,
        }
        if return_diagnostics:
            result = dict(diagnostics)
            result.update(head_diagnostics)
            result["base_logits"] = base_logits
            return prediction, result
        if return_features:
            return prediction, d5_feature
        return prediction

    def forward(
        self,
        image: torch.Tensor,
        text_embedding: torch.Tensor,
        return_features: bool = False,
        return_decoder_outputs: bool = False,
        return_diagnostics: bool = False,
    ) -> torch.Tensor | list[torch.Tensor] | tuple[torch.Tensor, torch.Tensor]:
        context = self._forward_context
        attention_bias = context.get("memory_attention_bias")
        gate = context.get("gate")
        reference_state = context.get("w_reference_state")
        call_kwargs = {
            "return_features": return_features,
            "return_decoder_outputs": return_decoder_outputs,
        }
        if return_diagnostics:
            call_kwargs["return_diagnostics"] = True
        if tuple(image.shape[-3:]) == self.native_patch_size:
            if gate is not None:
                if return_features or return_diagnostics:
                    raise ValueError("Gate forwards do not combine with feature diagnostics")
                return self._call_with_decoder_gates(
                    image, text_embedding, gate, reference_state, **call_kwargs
                )
            if self.architecture is not None:
                if attention_bias is not None:
                    raise ValueError("cross-modal architecture cannot combine with memory attention bias")
                if isinstance(self.architecture, BoundaryRelocationHead):
                    return self._call_with_boundary_relocation(
                        image,
                        text_embedding,
                        return_diagnostics=return_diagnostics,
                        return_features=return_features,
                    )
                return self._call_with_cross_modal_architecture(
                    image,
                    text_embedding,
                    return_diagnostics=return_diagnostics,
                    return_features=return_features,
                )
            if return_features or return_diagnostics:
                prediction, diagnostics = self._call_with_attention_bias(
                    image, text_embedding, attention_bias, **call_kwargs
                )
            elif attention_bias is not None:
                return self._call_with_attention_bias(image, text_embedding, attention_bias)
            else:
                return self.source_model(image, text_embedding)
            if return_diagnostics:
                return prediction, diagnostics
            if return_features:
                features = diagnostics["d5_pre_head"]
                if features.shape[1] != 1:
                    raise ValueError(
                        "Training expects exactly one text prompt feature map"
                    )
                return prediction, features[:, 0]
            return prediction

        if return_decoder_outputs or gate is not None or attention_bias is not None:
            raise ValueError(
                "Mechanism contexts require the native VoxTell patch size"
            )

        from positional_encodings.torch_encodings import PositionalEncoding3D

        model = self.source_model
        skips = model.encoder(image)
        selected = skips[model.selected_decoder_layer]
        memory = rearrange(selected, "b c d h w -> b h w d c")
        memory = model.project_bottleneck_embed(memory)
        batch, height, width, depth, channels = memory.shape
        position_module = PositionalEncoding3D(model.query_dim).to(memory.device)
        position_seed = torch.zeros(
            1,
            height,
            width,
            depth,
            channels,
            device=memory.device,
            dtype=memory.dtype,
        )
        position = position_module(position_seed)
        position = rearrange(position, "b h w d c -> (h w d) b c")
        memory = rearrange(memory, "b h w d c -> (h w d) b c")
        text = text_embedding
        if text.ndim == 4 and text.shape[2] == 1:
            text = text.squeeze(2)
        if text.ndim != 3:
            raise ValueError(
                f"Expected text embedding [B,N,C], got {tuple(text.shape)}"
            )
        if text.shape[0] == 1 and batch > 1:
            text = text.expand(batch, -1, -1)
        text = rearrange(text, "b n c -> n b c")
        text = model.project_text_embed(text)
        mask_embedding, _ = model.transformer_decoder(
            tgt=text,
            memory=memory,
            pos=position,
            memory_key_padding_mask=None,
        )
        mask_embedding = rearrange(mask_embedding, "n b c -> b n c")
        mask_embeddings = [
            projection(mask_embedding)
            for projection in model.project_to_decoder_channels
        ]
        result = model.decoder(
            skips,
            mask_embeddings,
            return_features=return_features,
        )
        if return_features:
            outputs, features = result
            return outputs[0], features
        return result[0]


@dataclass
class VoxTellRuntime:
    model: DynamicVoxTell
    embedding: torch.Tensor
    trainable_parameters: list[nn.Parameter]
    patch_size: tuple[int, int, int]
    device: torch.device
    lora_modules: int


def _add_voxtell_path(voxtell_root: str | Path) -> Path:
    root = Path(voxtell_root).expanduser().resolve()
    if not (root / "voxtell").is_dir():
        raise FileNotFoundError(f"Invalid VoxTell root: {root}")
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    return root


def _prompt_cache_path(cache_dir: Path, prompt: str, text_encoder: Path) -> Path:
    payload = f"{prompt}\n{text_encoder.resolve()}".encode("utf-8")
    digest = hashlib.sha256(payload).hexdigest()[:16]
    slug = "".join(character if character.isalnum() else "_" for character in prompt)
    slug = slug.strip("_")
    return cache_dir / f"{slug or 'prompt'}_{digest}.pt"


def _encode_prompt(
    prompt: str,
    text_encoder: Path,
    cache_dir: Path,
    device: torch.device,
    dtype_name: str | None = None,
) -> torch.Tensor:
    cache_path = _prompt_cache_path(cache_dir, prompt, text_encoder)
    if cache_path.is_file():
        payload = torch.load(cache_path, map_location="cpu", weights_only=True)
        embedding = payload["embedding"] if isinstance(payload, dict) else payload
        return embedding.float()
    # Transformers 4.57 imports torchvision while resolving Qwen3Model.
    # Some mixed CUDA installs have a working torch but a torchvision wheel
    # without the compiled torchvision::nms operator. Text embedding does not
    # use torchvision, so register only the missing schema and let the import
    # continue. Keep the Library alive for the process lifetime.
    try:
        import torchvision  # noqa: F401
    except Exception:
        for module_name in list(sys.modules):
            if module_name == "torchvision" or module_name.startswith("torchvision."):
                sys.modules.pop(module_name, None)
        try:
            global _TORCHVISION_NMS_LIBRARY
            _TORCHVISION_NMS_LIBRARY = torch.library.Library("torchvision", "DEF")
            _TORCHVISION_NMS_LIBRARY.define(
                "nms(Tensor boxes, Tensor scores, float iou_threshold) -> Tensor"
            )
        except Exception:
            pass
    from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer
    from voxtell.utils.text_embedding import last_token_pool, wrap_with_instruction

    tokenizer = AutoTokenizer.from_pretrained(
        str(text_encoder),
        padding_side="left",
        local_files_only=True,
    )
    dtype = (
        getattr(torch, str(dtype_name))
        if dtype_name is not None
        else (torch.float16 if device.type == "cuda" else torch.float32)
    )
    try:
        backbone = AutoModel.from_pretrained(
            str(text_encoder),
            local_files_only=True,
            torch_dtype=dtype,
        )
    except (ValueError, KeyError):
        # The local Qwen3-Embedding checkpoint declares Qwen3ForCausalLM.
        # Older Transformers mappings may not expose its base Qwen3Model via
        # AutoModel, while AutoModelForCausalLM supports the saved architecture.
        backbone = AutoModelForCausalLM.from_pretrained(
            str(text_encoder),
            local_files_only=True,
            torch_dtype=dtype,
        )
    backbone = backbone.eval().to(device)
    tokens = tokenizer(
        wrap_with_instruction([prompt]),
        padding=True,
        truncation=True,
        max_length=8192,
        return_tensors="pt",
    )
    tokens = {name: value.to(device) for name, value in tokens.items()}
    with torch.inference_mode():
        outputs = backbone(**tokens, output_hidden_states=True)
        hidden = getattr(outputs, "last_hidden_state", None)
        if hidden is None:
            hidden = outputs.hidden_states[-1]
        embedding = last_token_pool(hidden, tokens["attention_mask"])
        embedding = embedding.reshape(1, 1, -1).float().cpu()
    cache_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"prompt": prompt, "embedding": embedding}, cache_path)
    del backbone
    del tokenizer
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return embedding


def _build_source_model(model_dir: Path) -> tuple[nn.Module, tuple[int, int, int]]:
    from voxtell.model.voxtell_model import VoxTellModel

    plans_path = model_dir / "plans.json"
    checkpoint_path = model_dir / "checkpoint_final.pth"
    with plans_path.open("r", encoding="utf-8") as handle:
        plans = json.load(handle)
    configuration = plans["configurations"]["3d_fullres"]
    architecture = configuration["architecture"]
    kwargs = dict(architecture["arch_kwargs"])
    for key in architecture["_kw_requires_import"]:
        if kwargs[key] is not None:
            kwargs[key] = pydoc.locate(kwargs[key])
    model = VoxTellModel(
        input_channels=1,
        **kwargs,
        decoder_layer=4,
        text_embedding_dim=2560,
        num_maskformer_stages=5,
        num_heads=32,
        query_dim=2048,
        project_to_decoder_hidden_dim=2048,
        deep_supervision=False,
    )
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["network_weights"])
    patch_size = tuple(int(value) for value in configuration["patch_size"])
    return model, patch_size


def load_prompt_embedding(
    config: dict,
    prompt: str,
    cache_dir: str | Path,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Load or encode one fixed prompt without rebuilding the segmentation model."""
    model_config = config["model"]
    _add_voxtell_path(model_config["voxtell_root"])
    if device is None:
        gpu_id = config["experiment"].get("gpu_id")
        device = torch.device(
            model_config.get("device", "cuda:0")
            if gpu_id is None
            else f"cuda:{int(gpu_id)}"
        )
    text_encoder = Path(model_config["text_encoder"]).expanduser().resolve()
    embedding = _encode_prompt(
        str(prompt),
        text_encoder,
        Path(cache_dir),
        device,
        model_config.get("text_encoder_dtype"),
    )
    return embedding.to(device)


def build_runtime(config: dict, cache_dir: str | Path) -> VoxTellRuntime:
    model_config = config["model"]
    _add_voxtell_path(model_config["voxtell_root"])
    gpu_id = config["experiment"].get("gpu_id")
    if gpu_id is None:
        requested_device = torch.device(model_config.get("device", "cuda:0"))
    else:
        requested_device = torch.device(f"cuda:{int(gpu_id)}")
    if requested_device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"CUDA device requested but unavailable: {requested_device}")
    model_dir = Path(model_config["model_dir"]).expanduser().resolve()
    prompt = str(model_config["prompt"])
    embedding = load_prompt_embedding(
        config,
        prompt,
        cache_dir,
        requested_device,
    )
    source_model, source_patch_size = _build_source_model(model_dir)
    configured_patch_size = tuple(
        int(value) for value in config["data"]["patch_size"]
    )
    if configured_patch_size != source_patch_size:
        raise ValueError(
            "data.patch_size must match the VoxTell checkpoint patch size for "
            "baseline-equivalent inference: "
            f"configured={configured_patch_size}, checkpoint={source_patch_size}"
        )
    architecture_variant = model_config.get("architecture_variant")
    dynamic_model = DynamicVoxTell(
        source_model,
        source_patch_size,
        architecture_variant=architecture_variant,
        architecture_rank=int(model_config.get(
            "architecture_rank", model_config.get("lora_rank", model_config.get("rank", 8))
        )),
    )
    count = inject_decoder_qkv_lora(
        source_model.transformer_decoder,
        rank=int(model_config["lora_rank"]),
        alpha=float(model_config["lora_alpha"]),
        dropout=float(model_config.get("lora_dropout", 0.0)),
    )
    linear_targets = tuple(model_config.get("lora_linear_targets", ()))
    if "text_projection" in linear_targets:
        count += inject_linear_lora(
            source_model.project_text_embed,
            rank=int(model_config["lora_rank"]),
            alpha=float(model_config["lora_alpha"]),
        )
    if "final_mask_projection" in linear_targets:
        count += inject_linear_lora(
            source_model.project_to_decoder_channels[0],
            rank=int(model_config["lora_rank"]),
            alpha=float(model_config["lora_alpha"]),
        )
    parameters = freeze_except_lora(dynamic_model)
    if dynamic_model.architecture is not None:
        boundary_frozen = architecture_variant in {"BR0", "BR1", "BR2"}
        if boundary_frozen:
            for parameter in source_model.parameters():
                parameter.requires_grad_(False)
        architecture_parameters = list(dynamic_model.architecture.parameters())
        for parameter in architecture_parameters:
            parameter.requires_grad_(True)
        parameters = architecture_parameters if boundary_frozen else parameters + architecture_parameters
    dynamic_model.to(requested_device)
    embedding = embedding.to(requested_device)
    return VoxTellRuntime(
        model=dynamic_model,
        embedding=embedding,
        trainable_parameters=parameters,
        patch_size=source_patch_size,
        device=requested_device,
        lora_modules=count,
    )
