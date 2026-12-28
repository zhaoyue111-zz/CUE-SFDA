from __future__ import annotations

import json
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
from scipy import ndimage
from nnunetv2.inference.sliding_window_prediction import compute_gaussian

from cue_sfda.benchmark.metrics import pairwise_hard
from cue_sfda.data import CaseRecord, TargetVolumeStore
from cue_sfda.method.augmentations import StrongViewGenerator
from cue_sfda.method.losses import masked_binary_cross_entropy
from cue_sfda.modeling.lora import lora_disabled
from cue_sfda.high_selection.semantic_subspace import (
    fit_subspace,
    relative_subspace_error,
    robust_threshold,
)


def source_checkpoint_signature(model_config: dict) -> dict | None:
    model_dir = model_config.get("model_dir")
    if not model_dir:
        return None
    path = Path(model_dir).expanduser().resolve() / "checkpoint_final.pth"
    if not path.is_file():
        return {"path": str(path), "exists": False}
    stat = path.stat()
    return {
        "path": str(path),
        "exists": True,
        "size": int(stat.st_size),
        "mtime_ns": int(stat.st_mtime_ns),
    }


def _softmax(values: np.ndarray, temperature: float) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    scaled = max(float(temperature), 1e-6)
    weights = np.exp((values - values.max()) / scaled)
    return (weights / weights.sum()).astype(np.float32)


def consensus(
    predictions: np.ndarray, temperature: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fuse views and compute their agreement, matching historical Dynamic-hard."""
    if predictions.ndim != 5:
        raise ValueError(
            f"expected predictions [views, 1, D, H, W], got {predictions.shape}"
        )
    values = predictions[:, 0].astype(np.float32, copy=False)
    center = values.mean(axis=0)
    deviations = np.abs(values - center[None])
    reliability = 1.0 - 2.0 * deviations.reshape(values.shape[0], -1).mean(axis=1)
    reliability = np.clip(reliability, -1.0, 1.0)
    weights = _softmax(reliability, temperature)
    fused = np.tensordot(weights, values, axes=(0, 0)).astype(np.float32)
    confidence = np.clip(
        1.0 - 2.0 * np.tensordot(weights, deviations, axes=(0, 0)), 0.0, 1.0
    )
    return fused[None], confidence[None].astype(np.float32), weights


def reconstruct_cross_modal_consensus(
    image_predictions: np.ndarray,
    prompt_predictions: np.ndarray,
    require_dual_evidence: bool = False,
    return_component_labels: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Reconstruct soft lesions from independent image/prompt evidence.

    Components are proposed by either modality's view-mean foreground. A
    component is retained only when the other modality responds above its
    immediate 3-D shell and either overlaps the proposal after one-voxel
    adjacency or has lower predictive entropy inside than in the shell. With
    ``require_dual_evidence``, both overlap and entropy contrast are required;
    this is used for N3's single memory refresh after the cache audit showed
    poor precision for permissive additions in low/high-quality cases.
    Retained voxels keep the stronger modal probability, avoiding dilution of
    a small but cross-supported response by the background modality. Rejected
    components stay at their averaged probability for N1 diagnostics; N2
    marks them unknown rather than treating them as background.
    """
    image = np.asarray(image_predictions, dtype=np.float32)
    prompt = np.asarray(prompt_predictions, dtype=np.float32)
    if image.ndim != 4 or prompt.ndim != 4 or image.shape[1:] != prompt.shape[1:]:
        raise ValueError("Expected image/prompt probabilities [views,D,H,W] with matching geometry")
    im, pr = image.mean(axis=0), prompt.mean(axis=0)
    ent = lambda p: -(np.clip(p, 1e-6, 1-1e-6)*np.log2(np.clip(p, 1e-6, 1-1e-6)) + (1-np.clip(p, 1e-6, 1-1e-6))*np.log2(1-np.clip(p, 1e-6, 1-1e-6)))
    image_candidate = np.any(image >= .5, axis=0)
    prompt_candidate = np.any(prompt >= .5, axis=0)
    candidate = image_candidate | prompt_candidate
    labels, count = ndimage.label(candidate, structure=ndimage.generate_binary_structure(3, 1))
    fused = .5 * (im + pr)
    reliable_fg = np.zeros(candidate.shape, dtype=bool)
    uncertain = np.zeros(candidate.shape, dtype=bool)
    structure = ndimage.generate_binary_structure(3, 1)
    # These masks do not depend on the component, so compute their 6-neighbor
    # adjacency once. Re-dilating a full 3-D volume for every component made
    # refresh cost scale as O(component_count * volume_voxels).
    image_adjacent = ndimage.binary_dilation(image_candidate, structure=structure)
    prompt_adjacent = ndimage.binary_dilation(prompt_candidate, structure=structure)
    component_slices = ndimage.find_objects(labels, max_label=count)
    for index, component_slice in enumerate(component_slices, start=1):
        if component_slice is None:
            continue
        # Restrict per-component scans to its bounding box. Expand by one voxel
        # so the local shell is exactly the same as a full-volume dilation.
        bounds = tuple(
            slice(max(0, axis.start - 1), min(size, axis.stop + 1))
            for axis, size in zip(component_slice, candidate.shape, strict=True)
        )
        local_labels = labels[bounds]
        component = local_labels == index
        local_candidate = candidate[bounds]
        local_im, local_pr = im[bounds], pr[bounds]
        shell = ndimage.binary_dilation(component, structure=structure) & ~local_candidate
        if not shell.any():
            # This fallback is rare (candidate fills the whole case) and must
            # retain the original global-background definition exactly.
            shell_values = ~candidate
            shell_im, shell_pr = im[shell_values], pr[shell_values]
        else:
            shell_im, shell_pr = local_im[shell], local_pr[shell]
        # Select the modality that generated the stronger local component.
        image_leads = float(local_im[component].mean()) >= float(local_pr[component].mean())
        other = local_pr if image_leads else local_im
        other_component = other[component]
        other_shell = shell_pr if image_leads else shell_im
        adjacent_support = prompt_adjacent if image_leads else image_adjacent
        cross_overlap = bool(np.any(adjacent_support[bounds][component]))
        cross_contrast = float(other_component.mean() - other_shell.mean())
        entropy_contrast = float(ent(other_shell).mean() - ent(other_component).mean())
        entropy_support = entropy_contrast > 0.0
        independent_support = (
            cross_overlap and entropy_support
            if require_dual_evidence
            else cross_overlap or entropy_support
        )
        supported = cross_contrast > 0.0 and independent_support
        if supported:
            local_fused = fused[bounds]
            local_fused[component] = np.maximum(local_im[component], local_pr[component])
            fused[bounds] = local_fused
            reliable_fg[bounds] |= component & (local_fused >= .5)
        else:
            uncertain[bounds] |= component
    # Stable background is defined by both modality means and their per-view
    # entropy; all remaining candidate or uncertain voxels stay unknown.
    background = ~candidate
    image_background_entropy = ent(im)[background]
    prompt_background_entropy = ent(pr)[background]
    stable_bg = background & (ent(im) <= np.median(image_background_entropy)) & (ent(pr) <= np.median(prompt_background_entropy))
    result = (fused[None].astype(np.float32), reliable_fg[None], stable_bg[None])
    if return_component_labels:
        return (*result, labels.astype(np.uint32, copy=False))
    return result


def selectively_evolve_consensus(
    old_probability: np.ndarray,
    old_foreground: np.ndarray,
    old_background: np.ndarray,
    new_probability: np.ndarray,
    new_foreground: np.ndarray,
    new_background: np.ndarray,
    image_confidence: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Update only locally validated memory, preserving unresolved regions."""
    old_p = np.asarray(old_probability, dtype=np.float32)
    new_p = np.asarray(new_probability, dtype=np.float32)
    old_fg = np.asarray(old_foreground, dtype=bool)
    old_bg = np.asarray(old_background, dtype=bool)
    new_fg = np.asarray(new_foreground, dtype=bool)
    new_bg = np.asarray(new_background, dtype=bool)
    if not (old_p.shape == new_p.shape == old_fg.shape == old_bg.shape == new_fg.shape == new_bg.shape):
        raise ValueError("Old/new consensus memory arrays must have identical geometry")
    confidence = float(np.clip(image_confidence, 0.0, 1.0))
    # New foreground is eligible only after cross-modal component validation.
    # Existing foreground survives a conflict, but is removed by reliable
    # opposite evidence. Confidence controls only the magnitude of accepted
    # memory change; it never scales the training gradient.
    retain_old_fg = old_fg & ~new_bg
    accept_new_fg = new_fg & ~old_fg
    update = new_bg & old_bg
    evolved = old_p.copy()
    evolved[update] = (1.0 - confidence) * old_p[update] + confidence * new_p[update]
    confirmed = new_fg & old_fg
    evolved[confirmed] = (1.0 - confidence) * old_p[confirmed] + confidence * new_p[confirmed]
    evolved[accept_new_fg] = confidence * new_p[accept_new_fg] + (1.0 - confidence) * old_p[accept_new_fg]
    # Newly reliable background can erase a prior foreground; uncertain sites
    # remain byte-for-byte from the old memory.
    removed = old_fg & new_bg
    evolved[removed] = new_p[removed]
    foreground = (retain_old_fg | (accept_new_fg & (confidence > 0.0))) & ~removed
    background = (old_bg | new_bg) & ~foreground
    return evolved.astype(np.float32), foreground.astype(np.uint8), background.astype(np.uint8)


def refresh_ready(
    seen_cases: set[str], case_names: set[str], refresh_cycle: int, max_cycles: int
) -> bool:
    return refresh_cycle < max_cycles and seen_cases == case_names


def sample_coverage_index(
    high_indices: list[int],
    low_indices: list[int],
    case_names: list[str],
    seen_cases: set[str],
    high_probability: float,
    generator: torch.Generator,
    coverage_mode: bool = False,
) -> int:
    """Use ordinary stratified sampling or resume-only uniform coverage completion."""
    if coverage_mode:
        unseen = [
            index
            for index in high_indices + low_indices
            if case_names[index] not in seen_cases
        ]
        if unseen:
            selected = int(torch.randint(len(unseen), (1,), generator=generator).item())
            return unseen[selected]
    use_high = bool(torch.rand((), generator=generator) < high_probability)
    selected_branch = high_indices if use_high else low_indices
    other_branch = low_indices if use_high else high_indices
    candidates = selected_branch or other_branch
    selected = int(torch.randint(len(candidates), (1,), generator=generator).item())
    return candidates[selected]


def dynamic_hard_consensus_loss(
    student_probability: torch.Tensor,
    target: torch.Tensor,
    confidence: torch.Tensor,
    confidence_threshold: float = 0.0,
) -> torch.Tensor:
    """Historical Low-branch weighted BCE used by Dynamic-hard."""
    weight = confidence
    if confidence_threshold > 0.0:
        weight = weight * (weight >= confidence_threshold).float()
    return masked_binary_cross_entropy(
        student_probability,
        target.detach(),
        weight.detach().clamp_min(1e-3),
    )


class DynamicHardCache:
    """Versioned, experiment-local cache for joint Dynamic-hard targets."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root).expanduser().resolve()
        self.metadata_path = self.root / "metadata.json"

    def version_dir(self, version: int) -> Path:
        return self.root / f"version_{int(version):04d}"

    def version_cases_dir(self, version: int) -> Path:
        return self.version_dir(version) / "cases"

    def version_metadata_path(self, version: int) -> Path:
        return self.version_dir(version) / "metadata.json"

    def case_path(self, case_name: str, version: int) -> Path:
        return self.version_cases_dir(version) / f"{Path(case_name).name}.npz"

    def has_version(self, version: int, cases: list[CaseRecord]) -> bool:
        return all(self.case_path(case.name, version).is_file() for case in cases)

    def case_confidences(self, version: int) -> dict[str, float]:
        path = self.version_dir(version) / "case_confidences.json"
        if not path.is_file():
            return {}
        payload = json.loads(path.read_text(encoding="utf-8"))
        result = {str(case): float(value) for case, value in payload.items()}
        if any(not np.isfinite(value) or value < 0.0 or value > 1.0 for value in result.values()):
            raise ValueError(f"Invalid case confidence values in {path}")
        return result

    def load_case(
        self, case: CaseRecord, version: int, *, include_views: bool = False
    ) -> dict[str, np.ndarray | dict]:
        path = self.case_path(case.name, version)
        with np.load(path, allow_pickle=False) as payload:
            probability = payload["joint_probability"].astype(np.float32, copy=False)
            confidence = payload["joint_voxel_confidence"].astype(
                np.float32, copy=False
            )
            pixel_weight = (
                payload["pixel_weight"].astype(np.float32, copy=False)
                if "pixel_weight" in payload.files
                else None
            )
            quality_prediction_mask = (
                payload["quality_prediction_mask"].astype(np.uint8, copy=False)
                if "quality_prediction_mask" in payload.files
                else None
            )
            image_views = payload["image_view_probabilities"].astype(np.float32, copy=False) if include_views and "image_view_probabilities" in payload.files else None
            prompt_views = payload["prompt_view_probabilities"].astype(np.float32, copy=False) if include_views and "prompt_view_probabilities" in payload.files else None
            reconstructed_probability = payload["reconstructed_probability"].astype(np.float32, copy=False) if "reconstructed_probability" in payload.files else None
            reliable_foreground = payload["reliable_foreground"].astype(np.uint8, copy=False) if "reliable_foreground" in payload.files else None
            reliable_background = payload["reliable_background"].astype(np.uint8, copy=False) if "reliable_background" in payload.files else None
            component_labels = payload["candidate_component_labels"].astype(np.uint32, copy=False) if "candidate_component_labels" in payload.files else None
            geometry = json.loads(str(payload["geometry_json"].item()))
        if (
            probability.ndim != 4
            or probability.shape[0] != 1
            or confidence.shape != probability.shape
            or geometry.get("padded_shape") != [int(v) for v in probability.shape[-3:]]
            or (pixel_weight is not None and pixel_weight.shape != probability.shape)
            or (
                quality_prediction_mask is not None
                and quality_prediction_mask.shape != probability.shape
            )
        ):
            raise ValueError(f"Dynamic-hard cache array geometry is invalid: {path}")
        if (
            not np.isfinite(probability).all()
            or not np.isfinite(confidence).all()
            or np.any(probability < 0.0)
            or np.any(probability > 1.0)
            or np.any(confidence < 0.0)
            or np.any(confidence > 1.0)
            or (
                quality_prediction_mask is not None
                and np.any((quality_prediction_mask != 0) & (quality_prediction_mask != 1))
            )
            or (
                pixel_weight is not None
                and (
                    not np.isfinite(pixel_weight).all()
                    or np.any(pixel_weight < 0.0)
                    or np.any(pixel_weight > 1.0)
                )
            )
        ):
            raise ValueError(f"Dynamic-hard cache contains invalid values: {path}")
        stat = case.image_path.stat()
        if geometry.get("case_id") != case.name:
            raise ValueError(f"Dynamic-hard cache case mismatch: {path}")
        version = int(path.parent.parent.name.split("_")[-1])
        version_metadata = self.metadata(version)
        if (
            int(geometry.get("cache_version", -1)) != version
            or geometry.get("teacher_type") != version_metadata.get("teacher_type")
            or geometry.get("teacher_iteration")
            != version_metadata.get("teacher_iteration")
        ):
            raise ValueError(f"Dynamic-hard cache version/type mismatch: {path}")
        if (
            geometry.get("image_size") != int(stat.st_size)
            or geometry.get("image_mtime_ns") != int(stat.st_mtime_ns)
        ):
            raise ValueError(f"Dynamic-hard cache image changed: {case.name}")
        result = {
            "joint_probability": probability,
            "joint_voxel_confidence": confidence,
            "geometry": geometry,
        }
        if pixel_weight is not None:
            result["pixel_weight"] = pixel_weight
        if quality_prediction_mask is not None:
            result["quality_prediction_mask"] = quality_prediction_mask
        for key, value in (("image_view_probabilities", image_views), ("prompt_view_probabilities", prompt_views), ("reconstructed_probability", reconstructed_probability), ("reliable_foreground", reliable_foreground), ("reliable_background", reliable_background), ("candidate_component_labels", component_labels)):
            if value is not None:
                result[key] = value
        return result

    def save_case(
        self,
        case: CaseRecord,
        version: int,
        probability: np.ndarray,
        confidence: np.ndarray,
        geometry: dict,
        pixel_weight: np.ndarray | None = None,
        quality_prediction_mask: np.ndarray | None = None,
        image_view_probabilities: np.ndarray | None = None,
        prompt_view_probabilities: np.ndarray | None = None,
        reconstructed_probability: np.ndarray | None = None,
        reliable_foreground: np.ndarray | None = None,
        reliable_background: np.ndarray | None = None,
        candidate_component_labels: np.ndarray | None = None,
    ) -> None:
        target = self.case_path(case.name, version)
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_suffix(".npz.tmp")
        with temporary.open("wb") as handle:
            arrays = {
                "joint_probability": np.asarray(probability, dtype=np.float32),
                "joint_voxel_confidence": np.asarray(confidence, dtype=np.float32),
                "geometry_json": np.asarray(json.dumps(geometry, sort_keys=True)),
            }
            if pixel_weight is not None:
                arrays["pixel_weight"] = np.asarray(pixel_weight, dtype=np.float32)
            if quality_prediction_mask is not None:
                arrays["quality_prediction_mask"] = np.asarray(
                    quality_prediction_mask, dtype=np.uint8
                )
            for key, value in (("image_view_probabilities", image_view_probabilities), ("prompt_view_probabilities", prompt_view_probabilities), ("reconstructed_probability", reconstructed_probability), ("reliable_foreground", reliable_foreground), ("reliable_background", reliable_background), ("candidate_component_labels", candidate_component_labels)):
                if value is not None:
                    dtype = (
                        np.uint32
                        if key == "candidate_component_labels"
                        else np.float32
                        if "probabilities" in key or key == "reconstructed_probability"
                        else np.uint8
                    )
                    arrays[key] = np.asarray(value, dtype=dtype)
            np.savez_compressed(handle, **arrays)
        temporary.replace(target)

    def metadata(self, version: int | None = None) -> dict:
        path = (
            self.metadata_path
            if version is None
            else self.version_metadata_path(version)
        )
        if not path.is_file():
            return {}
        return json.loads(path.read_text(encoding="utf-8"))

    def write_version_metadata(self, version: int, payload: dict) -> None:
        target = self.version_metadata_path(version)
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_suffix(".json.tmp")
        temporary.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True),
            encoding="utf-8",
        )
        temporary.replace(target)

    def activate_version(self, version: int) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        version_metadata = self.metadata(version)
        if not version_metadata:
            raise RuntimeError(f"Cannot activate uncommitted cache version {version}")
        payload = {
            "active_version": int(version),
            "cache_version": int(version),
            "teacher_type": version_metadata["teacher_type"],
            "case_ids": version_metadata["case_ids"],
            "num_views": version_metadata["num_views"],
            "prompts": version_metadata["prompts"],
            "standard_prompt": version_metadata["standard_prompt"],
        }
        if "quality_protocol" in version_metadata:
            payload["quality_protocol"] = version_metadata["quality_protocol"]
        temporary = self.metadata_path.with_suffix(".json.tmp")
        temporary.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True),
            encoding="utf-8",
        )
        temporary.replace(self.metadata_path)


class DynamicHardCacheBuilder:
    def __init__(
        self,
        config: dict,
        runtime,
        store: TargetVolumeStore,
        views: StrongViewGenerator,
        prompt_embeddings: dict[str, torch.Tensor],
        logger,
    ) -> None:
        self.config = config
        self.runtime = runtime
        self.store = store
        self.views = views
        self.prompt_embeddings = prompt_embeddings
        self.logger = logger
        dynamic_config = config["dynamic_hard"]
        self.image_temperature = float(dynamic_config["image_temperature"])
        self.prompt_temperature = float(dynamic_config["prompt_temperature"])
        self.tile_step_size = float(dynamic_config["refresh_tile_step_size"])
        self.quality_protocol = str(
            dynamic_config.get("quality_protocol", "dynamic_hard_consensus")
        )
        self.amp_enabled = bool(config["model"].get("amp", True)) and (
            runtime.device.type == "cuda"
        )
        self.disable_lora = True
        self.teacher_iteration: int | None = None
        self.case_confidence_rows: dict[str, float] = {}

    def _autocast(self):
        if not self.amp_enabled:
            return nullcontext()
        return torch.autocast(device_type="cuda", dtype=torch.float16)

    @staticmethod
    def _stitch(
        patches: list[np.ndarray],
        shape: tuple[int, ...],
        slicers: list[tuple[slice, slice, slice]],
    ) -> np.ndarray:
        result = np.zeros(shape, dtype=np.float32)
        counts = np.zeros(shape, dtype=np.float32)
        for patch, slicer in zip(patches, slicers, strict=True):
            result[slicer] += patch
            counts[slicer] += 1.0
        return result / np.maximum(counts, 1.0)

    def _benchmark_gaussian_predictions(
        self,
        volume: torch.Tensor,
        slicers: list[tuple[slice, slice, slice]],
        embedding: torch.Tensor,
        use_uncertainty_views: bool,
    ) -> list[np.ndarray]:
        view_count = (
            int(self.config["method"]["num_views"]) if use_uncertainty_views else 1
        )
        shape = tuple(int(value) for value in volume.shape[-3:])
        accumulation_dtype = np.float16 if self.amp_enabled else np.float32
        torch_dtype = torch.float16 if self.amp_enabled else torch.float32
        accumulations = [np.zeros(shape, dtype=accumulation_dtype) for _ in range(view_count)]
        normalization = np.zeros(shape, dtype=accumulation_dtype)
        gaussian = compute_gaussian(
            self.runtime.patch_size,
            sigma_scale=1 / 8,
            value_scaling_factor=10,
            dtype=torch_dtype,
            device=self.runtime.device,
        ).cpu().numpy()
        with torch.no_grad():
            for slicer in slicers:
                image = self.store.extract_patch(volume, slicer).unsqueeze(0)
                image = image.to(self.runtime.device)
                views = (
                    self.views.make_uncertainty_views(image)
                    if use_uncertainty_views
                    else None
                )
                for view_index in range(view_count):
                    view_image = image if views is None else views[view_index].image
                    with self._autocast():
                        logits = self.runtime.model(view_image, embedding)[0, 0]
                    if views is not None:
                        logits = views[view_index].align(logits.float())
                    patch_logits = logits.to(dtype=torch_dtype).cpu().numpy()
                    accumulations[view_index][slicer] += patch_logits * gaussian
                normalization[slicer] += gaussian
        denominator = np.maximum(normalization, 1e-6)
        return [
            (1.0 / (1.0 + np.exp(-np.clip(accumulation / denominator, -80.0, 80.0))))
            .astype(np.float32)
            for accumulation in accumulations
        ]

    def _candidate_component_features(
        self,
        case: CaseRecord,
        component_labels: np.ndarray,
        memory_foreground: np.ndarray,
        volume: torch.Tensor,
        slicers: list[tuple[slice, slice, slice]],
        embedding: torch.Tensor,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Describe each proposed region with frozen-source, text-conditioned D5 tokens."""
        limit = int(self.config.get("high_selection", {}).get("tokens_per_case", 256))
        totals: dict[int, np.ndarray] = {}
        counts: dict[int, int] = {}
        seed = int(self.config["experiment"]["seed"]) + sum(case.name.encode("utf-8"))
        was_training = self.runtime.model.training
        self.runtime.model.eval()
        try:
            with torch.no_grad(), lora_disabled(self.runtime.model):
                for patch_index, slicer in enumerate(slicers):
                    local_labels = component_labels[slicer]
                    local_memory = memory_foreground[slicer]
                    if not np.any(local_labels) or not np.any(local_memory):
                        continue
                    image = self.store.extract_patch(volume, slicer).unsqueeze(0).to(self.runtime.device)
                    with self._autocast():
                        _, feature_map = self.runtime.model(image, embedding, return_features=True)
                    feature_map = feature_map[0].float()
                    label_tensor = torch.from_numpy(local_labels.astype(np.float32, copy=False))[None, None].to(self.runtime.device)
                    memory_tensor = torch.from_numpy(local_memory.astype(np.float32, copy=False))[None, None].to(self.runtime.device)
                    if tuple(label_tensor.shape[-3:]) != tuple(feature_map.shape[-3:]):
                        label_tensor = torch.nn.functional.interpolate(
                            label_tensor, size=feature_map.shape[-3:], mode="nearest"
                        )
                        memory_tensor = torch.nn.functional.interpolate(
                            memory_tensor, size=feature_map.shape[-3:], mode="nearest"
                        )
                    label_tensor = label_tensor[0, 0].to(torch.int64)
                    selected_mask = (label_tensor > 0) & memory_tensor[0, 0].bool()
                    coordinates = torch.where(selected_mask)
                    voxel_count = int(coordinates[0].numel())
                    if voxel_count == 0:
                        del feature_map, label_tensor, memory_tensor, image
                        continue
                    component_values = label_tensor[coordinates].detach().cpu().numpy().astype(np.uint32, copy=False)
                    token_values = feature_map[:, coordinates[0], coordinates[1], coordinates[2]].T.detach().cpu().numpy().astype(np.float32, copy=False)
                    unique_ids, inverse, group_counts = np.unique(
                        component_values, return_inverse=True, return_counts=True
                    )
                    # Randomize within each component, then keep at most the
                    # historical CSS token budget without scanning the volume
                    # once for every tiny connected component.
                    rng = np.random.default_rng(seed + patch_index)
                    random_order = rng.random(voxel_count)
                    order = np.lexsort((random_order, inverse))
                    ordered_groups = inverse[order]
                    group_starts = np.cumsum(np.r_[0, group_counts[:-1]])
                    ranks = np.arange(voxel_count) - group_starts[ordered_groups]
                    chosen = order[ranks < limit]
                    chosen_groups = inverse[chosen]
                    sums = np.zeros((len(unique_ids), token_values.shape[1]), dtype=np.float64)
                    np.add.at(sums, chosen_groups, token_values[chosen])
                    sampled_counts = np.bincount(chosen_groups, minlength=len(unique_ids))
                    for row, component_id_value in enumerate(unique_ids):
                        component_id = int(component_id_value)
                        descriptor_sum = sums[row]
                        totals[component_id] = totals.get(component_id, np.zeros_like(descriptor_sum)) + descriptor_sum
                        counts[component_id] = counts.get(component_id, 0) + int(sampled_counts[row])
                    del feature_map, label_tensor, memory_tensor, image, token_values
        finally:
            self.runtime.model.train(was_training)
        component_ids = np.asarray(sorted(totals), dtype=np.uint32)
        if component_ids.size == 0:
            return component_ids, np.empty((0, 0), dtype=np.float32)
        descriptors = np.stack([totals[int(key)] / counts[int(key)] for key in component_ids]).astype(np.float32)
        return component_ids, descriptors

    def _save_component_features(
        self,
        cache: DynamicHardCache,
        case: CaseRecord,
        component_ids: np.ndarray,
        descriptors: np.ndarray,
    ) -> None:
        root = cache.version_dir(1) / "semantic_features"
        root.mkdir(parents=True, exist_ok=True)
        path = root / f"{Path(case.name).name}.npz"
        temporary = path.with_suffix(".npz.tmp")
        with temporary.open("wb") as handle:
            np.savez_compressed(handle, component_ids=component_ids, descriptors=descriptors)
        temporary.replace(path)

    def build_case(
        self,
        case: CaseRecord,
        cache: DynamicHardCache,
        version: int,
        volume: torch.Tensor,
        slicers: list[tuple[slice, slice, slice]],
        case_geometry: dict | None = None,
    ) -> dict:
        image_predictions = []
        was_training = self.runtime.model.training
        self.runtime.model.eval()
        lora_context = (
            lora_disabled(self.runtime.model) if self.disable_lora else nullcontext()
        )
        with torch.no_grad(), lora_context:
            standard_embedding = self.prompt_embeddings[
                str(self.config["dynamic_hard"]["standard_prompt"])
            ]
            if self.quality_protocol == "benchmark_gaussian":
                image_predictions = self._benchmark_gaussian_predictions(
                    volume, slicers, standard_embedding, use_uncertainty_views=True
                )
            else:
                for view_index in range(int(self.config["method"]["num_views"])):
                    patches = []
                    for slicer in slicers:
                        image = self.store.extract_patch(volume, slicer).unsqueeze(0)
                        image = image.to(self.runtime.device)
                        # Match the historical view generator call order exactly.
                        view = self.views.make_uncertainty_views(image)[view_index]
                        with self._autocast():
                            logits = self.runtime.model(view.image, standard_embedding)
                        patches.append(torch.sigmoid(logits.float())[0, 0].cpu().numpy())
                    image_predictions.append(
                        self._stitch(patches, tuple(volume.shape[-3:]), slicers)
                    )

            prompt_predictions = []
            standard_prompt_prediction = None
            for prompt in self.config["dynamic_hard"]["prompts"]:
                if self.quality_protocol == "benchmark_gaussian":
                    stitched = self._benchmark_gaussian_predictions(
                        volume,
                        slicers,
                        self.prompt_embeddings[str(prompt)],
                        use_uncertainty_views=False,
                    )[0]
                else:
                    patches = []
                    for slicer in slicers:
                        image = self.store.extract_patch(volume, slicer).unsqueeze(0)
                        image = image.to(self.runtime.device)
                        with self._autocast():
                            logits = self.runtime.model(
                                image, self.prompt_embeddings[str(prompt)]
                            )
                        patches.append(torch.sigmoid(logits.float())[0, 0].cpu().numpy())
                    stitched = self._stitch(
                        patches, tuple(volume.shape[-3:]), slicers
                    )
                prompt_predictions.append(stitched)
                if str(prompt) == str(self.config["dynamic_hard"]["standard_prompt"]):
                    standard_prompt_prediction = stitched
        self.runtime.model.train(was_training)

        image_probability, image_confidence, _ = consensus(
            np.stack(image_predictions, axis=0)[:, None], self.image_temperature
        )
        prompt_probability, prompt_confidence, _ = consensus(
            np.stack(prompt_predictions, axis=0)[:, None], self.prompt_temperature
        )
        joint_probability = (0.5 * image_probability + 0.5 * prompt_probability).astype(
            np.float32
        )
        joint_confidence = np.sqrt(
            np.clip(image_confidence * prompt_confidence, 0.0, 1.0)
        ).astype(np.float32)
        image_mean = np.mean(np.stack(image_predictions, axis=0), axis=0)
        prompt_mean = np.mean(np.stack(prompt_predictions, axis=0), axis=0)

        def entropy(probability: np.ndarray) -> np.ndarray:
            p = np.clip(probability.astype(np.float32, copy=False), 1e-6, 1.0 - 1e-6)
            return -(p * np.log2(p) + (1.0 - p) * np.log2(1.0 - p))

        pixel_weight = np.clip(
            1.0 - 0.5 * (entropy(image_mean) + entropy(prompt_mean)), 0.0, 1.0
        ).astype(np.float32)
        pixel_weight = pixel_weight[None]
        if standard_prompt_prediction is None:
            raise RuntimeError("Dynamic-hard refresh omitted the standard prompt")
        original_prediction_empty = not bool(
            np.any(standard_prompt_prediction >= float(self.config["method"]["probability_threshold"]))
        )
        image_case_confidence = pairwise_hard(
            np.stack(image_predictions, axis=0)
            >= float(self.config["method"]["probability_threshold"])
        )
        prompt_case_confidence = pairwise_hard(
            np.stack(prompt_predictions, axis=0)
            >= float(self.config["method"]["probability_threshold"])
        )
        case_confidence_raw = (
            0.4 * image_case_confidence + 0.6 * prompt_case_confidence
        )
        case_confidence = (
            0.0 if original_prediction_empty else float(case_confidence_raw)
        )
        stat = case.image_path.stat()
        geometry = {
            "case_id": case.name,
            "image_size": int(stat.st_size),
            "image_mtime_ns": int(stat.st_mtime_ns),
            "padded_shape": [int(value) for value in volume.shape[-3:]],
            "roi_shape": [
                int(value)
                for value in (
                    case_geometry.get("roi_shape", volume.shape[-3:])
                    if case_geometry is not None
                    else volume.shape[-3:]
                )
            ],
            "roi_slicer": [
                [int(axis.start or 0), int(axis.stop or 0), int(axis.step or 1)]
                for axis in (
                    case_geometry.get("roi_slicer", tuple(slice(0, int(v)) for v in volume.shape[-3:]))
                    if case_geometry is not None
                    else tuple(slice(0, int(v)) for v in volume.shape[-3:])
                )
            ],
            "cache_version": int(version),
            "teacher_type": (
                "frozen_source" if self.disable_lora else "student_snapshot"
            ),
            "teacher_iteration": self.teacher_iteration,
            "original_prediction_empty": original_prediction_empty,
            "image_case_confidence": float(image_case_confidence),
            "prompt_case_confidence": float(prompt_case_confidence),
            "case_confidence_raw": float(case_confidence_raw),
            "case_confidence": case_confidence,
            "predicted_voxels": int(
                np.count_nonzero(
                    standard_prompt_prediction
                    >= float(self.config["method"]["probability_threshold"])
                )
            ),
        }
        reconstruction_mode = str(
            self.config.get("consensus_reconstruction", {}).get("mode", "none")
        )
        dual_evidence_refresh = bool(
            version > 0
            and reconstruction_mode in {"N3", "N4"}
            and self.config.get("consensus_reconstruction", {}).get(
                "refresh_requires_dual_evidence", False
            )
        )
        reconstructed_result = reconstruct_cross_modal_consensus(
            np.stack(image_predictions, axis=0),
            np.stack(prompt_predictions, axis=0),
            require_dual_evidence=dual_evidence_refresh,
            return_component_labels=(version > 0 and reconstruction_mode == "N4"),
        )
        candidate_component_labels = None
        if version > 0 and reconstruction_mode == "N4":
            reconstructed, reliable_foreground, reliable_background, candidate_component_labels = reconstructed_result
        else:
            reconstructed, reliable_foreground, reliable_background = reconstructed_result
        if version > 0 and reconstruction_mode in {"N3", "N4"}:
            previous = cache.load_case(case, version - 1)
            old_target = previous.get("reconstructed_probability")
            old_foreground = previous.get("reliable_foreground")
            old_background = previous.get("reliable_background")
            if not all(isinstance(value, np.ndarray) for value in (old_target, old_foreground, old_background)):
                raise ValueError(f"N3 prior cross-modal memory missing for {case.name}")
            reconstructed, reliable_foreground, reliable_background = selectively_evolve_consensus(
                old_target,
                old_foreground,
                old_background,
                reconstructed,
                reliable_foreground,
                reliable_background,
                case_confidence,
            )
        if version > 0 and reconstruction_mode == "N4":
            if candidate_component_labels is None:
                raise RuntimeError("N4 refresh omitted candidate component IDs")
            # Only describe components that the cross-modal evolution actually
            # proposes to retain/update. Thousands of isolated raw-view specks
            # that never enter foreground memory are not semantic candidates.
            memory_foreground = np.asarray(reliable_foreground[0], dtype=bool)
            active_component_ids = np.unique(
                candidate_component_labels[memory_foreground]
            )
            active_component_ids = active_component_ids[active_component_ids > 0]
            if active_component_ids.size:
                candidate_component_labels = np.where(
                    np.isin(candidate_component_labels, active_component_ids),
                    candidate_component_labels,
                    0,
                ).astype(np.uint32, copy=False)
            else:
                candidate_component_labels = np.zeros_like(candidate_component_labels, dtype=np.uint32)
            component_ids, descriptors = self._candidate_component_features(
                case,
                candidate_component_labels,
                memory_foreground,
                volume,
                slicers,
                standard_embedding,
            )
            self._save_component_features(cache, case, component_ids, descriptors)
        cache.save_case(
            case,
            version,
            joint_probability,
            joint_confidence,
            geometry,
            pixel_weight=pixel_weight,
            quality_prediction_mask=(
                standard_prompt_prediction[None]
                >= float(self.config["method"]["probability_threshold"])
            ),
            image_view_probabilities=(
                np.stack(image_predictions, axis=0) if version == 0 else None
            ),
            prompt_view_probabilities=(
                np.stack(prompt_predictions, axis=0) if version == 0 else None
            ),
            reconstructed_probability=reconstructed,
            reliable_foreground=reliable_foreground,
            reliable_background=reliable_background,
            candidate_component_labels=candidate_component_labels,
        )
        self.logger.info(
            "dynamic_hard_cache version=%d case=%s views=%d prompts=%d shape=%s",
            version,
            case.name,
            len(image_predictions),
            len(prompt_predictions),
            tuple(volume.shape[-3:]),
        )
        return geometry

    def build(
        self,
        cases: list[CaseRecord],
        cache: DynamicHardCache,
        version: int,
        teacher_type: str,
        teacher_iteration: int | None = None,
    ) -> None:
        if teacher_type == "frozen_source" and not self.disable_lora:
            raise RuntimeError("Frozen source cache requires LoRA to be disabled")
        if teacher_type == "student_snapshot" and self.disable_lora:
            raise RuntimeError("Student snapshot cache requires LoRA to be enabled")
        self.logger.info(
            "building Dynamic-hard cache version=%d cases=%d teacher=%s",
            version,
            len(cases),
            teacher_type,
        )
        self.teacher_iteration = (
            None if teacher_iteration is None else int(teacher_iteration)
        )
        was_training = self.runtime.model.training
        try:
            for case in cases:
                case_file = cache.case_path(case.name, version)
                if case_file.is_file():
                    try:
                        partial = cache.load_case(case, version)
                        geometry = partial["geometry"]
                        stat = case.image_path.stat()
                        reusable = (
                            geometry.get("case_id") == case.name
                            and geometry.get("cache_version") == int(version)
                            and geometry.get("teacher_type") == teacher_type
                            and geometry.get("teacher_iteration") == self.teacher_iteration
                            and geometry.get("image_size") == int(stat.st_size)
                            and geometry.get("image_mtime_ns") == int(stat.st_mtime_ns)
                        )
                        if reusable:
                            confidence = geometry.get("case_confidence")
                            if confidence is not None:
                                self.case_confidence_rows[case.name] = float(confidence)
                            self.logger.info(
                                "reusing completed Dynamic-hard cache version=%d case=%s",
                                version,
                                case.name,
                            )
                            continue
                    except (OSError, ValueError, KeyError, json.JSONDecodeError):
                        pass
                volume, slicers, case_geometry = self.store.sliding_window_with_geometry(
                    case, self.tile_step_size
                )
                geometry = self.build_case(
                    case, cache, version, volume, slicers, case_geometry
                )
                if "case_confidence" in geometry:
                    self.case_confidence_rows[case.name] = float(
                        geometry["case_confidence"]
                    )
        finally:
            self.runtime.model.train(was_training)
        dynamic = self.config["dynamic_hard"]
        if len(self.case_confidence_rows) == len(cases):
            confidence_path = cache.version_dir(version) / "case_confidences.json"
            temporary = confidence_path.with_suffix(".json.tmp")
            temporary.write_text(
                json.dumps(self.case_confidence_rows, ensure_ascii=False, indent=2, sort_keys=True),
                encoding="utf-8",
            )
            temporary.replace(confidence_path)
        cache.write_version_metadata(
            version,
            {
                "schema_version": 1,
                "cache_version": int(version),
                "teacher_type": teacher_type,
                "num_cases": len(cases),
                "case_ids": sorted(case.name for case in cases),
                "num_views": int(self.config["method"]["num_views"]),
                "prompts": [str(prompt) for prompt in dynamic["prompts"]],
                "standard_prompt": str(dynamic["standard_prompt"]),
                "image_temperature": float(dynamic["image_temperature"]),
                "prompt_temperature": float(dynamic["prompt_temperature"]),
                "refresh_tile_step_size": float(dynamic["refresh_tile_step_size"]),
                "teacher_iteration": self.teacher_iteration,
                "source_checkpoint": source_checkpoint_signature(
                    self.config["model"]
                ),
                "cross_modal_reconstruction": "component_cross_evidence_v1",
                **(
                    {"quality_protocol": self.quality_protocol}
                    if "quality_protocol" in dynamic
                    else {}
                ),
            },
        )
        if version > 0 and str(self.config.get("consensus_reconstruction", {}).get("mode")) == "N4":
            self._apply_n4_semantic_validation(cache, cases, version)

    def _apply_n4_semantic_validation(
        self,
        cache: DynamicHardCache,
        cases: list[CaseRecord],
        version: int,
    ) -> None:
        """Gate component-level memory updates with cross-case frozen-D5 semantics."""
        feature_root = cache.version_dir(version) / "semantic_features"
        case_features: dict[str, np.ndarray] = {}
        component_ids: dict[str, np.ndarray] = {}
        for case in cases:
            path = feature_root / f"{Path(case.name).name}.npz"
            if not path.is_file():
                raise FileNotFoundError(f"N4 component semantic features missing: {path}")
            with np.load(path, allow_pickle=False) as payload:
                ids = payload["component_ids"].astype(np.uint32, copy=False)
                descriptors = payload["descriptors"].astype(np.float32, copy=False)
            if ids.ndim != 1 or descriptors.ndim != 2 or descriptors.shape[0] != len(ids):
                raise ValueError(f"N4 component feature geometry is invalid: {path}")
            if len(ids):
                component_ids[case.name] = ids
                case_features[case.name] = descriptors
        if len(case_features) < 4:
            raise ValueError(
                f"N4 semantic validation requires at least four cases with candidate components; got {len(case_features)}"
            )
        energy = float(self.config.get("high_selection", {}).get("spectral_energy", 0.9))
        multiplier = float(self.config.get("high_selection", {}).get("robust_mad_multiplier", 3.0))
        residuals: dict[str, np.ndarray] = {}
        calibration: list[float] = []
        case_names = sorted(case_features)
        for heldout in case_names:
            references = {name: values for name, values in case_features.items() if name != heldout}
            basis, _, _ = fit_subspace(references, energy)
            values = case_features[heldout]
            scores = np.asarray(
                [relative_subspace_error(value[None], basis) for value in values],
                dtype=np.float64,
            )
            residuals[heldout] = scores
            calibration.append(float(np.median(scores)))
        threshold = robust_threshold(calibration, multiplier)
        summary_rows = []
        accepted_count = rejected_count = 0
        for case in cases:
            ids = component_ids.get(case.name)
            if ids is None:
                summary_rows.append((case.name, 0, 0, 0, float("nan")))
                continue
            scores = residuals[case.name]
            accepted = scores <= threshold
            accepted_ids = ids[accepted]
            rejected_ids = ids[~accepted]
            accepted_count += int(accepted.sum())
            rejected_count += int((~accepted).sum())
            loaded = cache.load_case(case, version)
            labels = loaded.get("candidate_component_labels")
            target = loaded.get("reconstructed_probability")
            foreground = loaded.get("reliable_foreground")
            confidence = loaded.get("joint_voxel_confidence")
            if not all(isinstance(value, np.ndarray) for value in (labels, target, foreground, confidence)):
                raise ValueError(f"N4 memory arrays missing for {case.name}")
            rejected_voxels = np.isin(labels, rejected_ids) if len(rejected_ids) else np.zeros(labels.shape, dtype=bool)
            new_foreground = foreground.copy()
            new_foreground[0][rejected_voxels] = 0
            new_confidence = confidence.copy()
            new_confidence[0][rejected_voxels] = 0.0
            geometry = loaded["geometry"]
            cache.save_case(
                case,
                version,
                loaded["joint_probability"],
                new_confidence,
                geometry,
                pixel_weight=loaded.get("pixel_weight"),
                quality_prediction_mask=loaded.get("quality_prediction_mask"),
                reconstructed_probability=target,
                reliable_foreground=new_foreground,
                reliable_background=loaded.get("reliable_background"),
                candidate_component_labels=labels,
            )
            summary_rows.append((case.name, int(len(ids)), int(accepted.sum()), int((~accepted).sum()), float(np.median(scores))))
        summary = {
            "version": int(version),
            "teacher_iteration": self.teacher_iteration,
            "feature_source": "frozen_source_voxtell_d5_pre_head_text_conditioned",
            "validation_unit": "3d_candidate_component",
            "reference_policy": "leave_one_case_out_cross_case_subspace",
            "spectral_energy": energy,
            "robust_mad_multiplier": multiplier,
            "threshold": float(threshold),
            "calibration_cases": len(calibration),
            "calibration_case_median_residual": float(np.median(calibration)),
            "candidate_components": accepted_count + rejected_count,
            "accepted_components": accepted_count,
            "rejected_components": rejected_count,
        }
        summary_path = cache.version_dir(version) / "semantic_validation.json"
        summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        csv_path = cache.version_dir(version) / "semantic_validation_per_case.csv"
        import csv

        with csv_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["case", "candidate_components", "accepted_components", "rejected_components", "median_residual"])
            writer.writerows(summary_rows)
        self.logger.info(
            "N4 semantic component gate threshold=%.6f accepted=%d rejected=%d calibration_cases=%d",
            threshold,
            accepted_count,
            rejected_count,
            len(calibration),
        )
        cache.activate_version(version)
