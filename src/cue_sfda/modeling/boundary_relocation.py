from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn


def _sampling_grid(
    shape: tuple[int, int, int],
    displacement_mm: torch.Tensor,
    spacing_mm: torch.Tensor,
) -> torch.Tensor:
    """Build an align_corners=False grid from D/H/W displacements in mm."""
    if displacement_mm.ndim != 5 or displacement_mm.shape[1] != 3:
        raise ValueError("displacement must be [B,3,D,H,W] in D/H/W order")
    batch, _, depth, height, width = displacement_mm.shape
    if (depth, height, width) != tuple(shape):
        raise ValueError("displacement and sampling field shapes differ")
    spacing = torch.as_tensor(spacing_mm, device=displacement_mm.device, dtype=torch.float32)
    if spacing.ndim == 1:
        spacing = spacing.unsqueeze(0)
    if spacing.shape != (batch, 3) or not torch.isfinite(spacing).all() or bool((spacing <= 0).any()):
        raise ValueError("spacing_mm must be finite positive [B,3] in D/H/W order")

    offsets = displacement_mm.float() / spacing[:, :, None, None, None]
    d = (2.0 * (torch.arange(depth, device=offsets.device, dtype=torch.float32) + 0.5) / depth - 1.0)
    h = (2.0 * (torch.arange(height, device=offsets.device, dtype=torch.float32) + 0.5) / height - 1.0)
    w = (2.0 * (torch.arange(width, device=offsets.device, dtype=torch.float32) + 0.5) / width - 1.0)
    zz, yy, xx = torch.meshgrid(d, h, w, indexing="ij")
    # grid_sample orders coordinates as x/y/z, while fields are D/H/W.
    gx = xx[None] + 2.0 * offsets[:, 2] / width
    gy = yy[None] + 2.0 * offsets[:, 1] / height
    gz = zz[None] + 2.0 * offsets[:, 0] / depth
    return torch.stack((gx, gy, gz), dim=-1)


def warp_logits_locally(
    logits: torch.Tensor,
    displacement_mm: torch.Tensor,
    spacing_mm: torch.Tensor,
    valid_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Trilinearly sample logits and reject samples that touch padded voxels."""
    if logits.ndim != 5 or logits.shape[1] != 1:
        raise ValueError("logits must be [B,1,D,H,W]")
    grid = _sampling_grid(tuple(int(x) for x in logits.shape[-3:]), displacement_mm, spacing_mm)
    source = logits.float()
    warped = F.grid_sample(source, grid, mode="bilinear", padding_mode="border", align_corners=False)
    # Preserve exact values at zero displacement while retaining the local
    # grid-sample derivative so the zero-initialized head can learn a warp.
    no_shift = displacement_mm.abs().amax(dim=1, keepdim=True) == 0
    exact_identity = warped + (source - warped).detach()
    warped = torch.where(no_shift, exact_identity, warped)
    if valid_mask is None:
        safe = torch.ones_like(warped, dtype=torch.bool)
    else:
        if valid_mask.shape != logits.shape:
            raise ValueError("valid mask must have the same shape as logits")
        sampled_valid = F.grid_sample(
            valid_mask.float(), grid, mode="bilinear", padding_mode="zeros", align_corners=False
        )
        safe = sampled_valid >= 1.0 - 1e-6
        warped = torch.where(safe, warped, source)
    return warped, safe


def overlap_window_consistency_loss(
    current_logits: torch.Tensor,
    reference_logits: torch.Tensor,
    current_slices: tuple[slice, slice, slice],
    reference_slices: tuple[slice, slice, slice],
    contour_support: torch.Tensor,
    valid_mask: torch.Tensor,
    reference_contour_support: torch.Tensor | None = None,
    reference_valid_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, int]:
    """Match a corrected window to frozen logits from a naturally overlapping W window."""
    if current_logits.ndim != 5 or reference_logits.ndim != 5:
        raise ValueError("overlap logits must be five-dimensional")
    if current_logits.shape[:2] != reference_logits.shape[:2] or current_logits.shape[:2] != (1, 1):
        raise ValueError("overlap consistency expects matching single-volume logits")
    if len(current_slices) != 3 or len(reference_slices) != 3:
        raise ValueError("overlap windows must describe three spatial axes")
    current_local = []
    reference_local = []
    for current_axis, reference_axis in zip(current_slices, reference_slices):
        if current_axis.start is None or current_axis.stop is None or reference_axis.start is None or reference_axis.stop is None:
            raise ValueError("overlap window bounds must be explicit")
        start = max(int(current_axis.start), int(reference_axis.start))
        stop = min(int(current_axis.stop), int(reference_axis.stop))
        if stop <= start:
            return current_logits.sum() * 0.0, 0
        current_local.append(slice(start - int(current_axis.start), stop - int(current_axis.start)))
        reference_local.append(slice(start - int(reference_axis.start), stop - int(reference_axis.start)))
    current_crop = (slice(None), slice(None), *current_local)
    reference_crop = (slice(None), slice(None), *reference_local)
    if tuple(current_logits[current_crop].shape[-3:]) != tuple(reference_logits[reference_crop].shape[-3:]):
        raise ValueError("overlap window bounds do not match logit shapes")
    if tuple(contour_support.shape) != tuple(current_logits.shape) or tuple(valid_mask.shape) != tuple(current_logits.shape):
        raise ValueError("overlap masks must match current logits")
    support = (contour_support[current_crop] > 0) & (valid_mask[current_crop] > 0)
    for reference_mask in (reference_contour_support, reference_valid_mask):
        if reference_mask is not None:
            if reference_mask.shape != reference_logits.shape:
                raise ValueError("reference overlap masks must match reference logits")
            support = support & reference_mask[reference_crop].to(device=current_logits.device).bool()
    voxel_count = int(support.sum().item())
    if voxel_count == 0:
        return current_logits.sum() * 0.0, 0
    current_probability = torch.sigmoid(current_logits[current_crop].float())
    reference_probability = torch.sigmoid(
        reference_logits[reference_crop].detach().to(device=current_logits.device, dtype=torch.float32)
    )
    loss = (current_probability - reference_probability).abs()[support].mean()
    return loss, voxel_count


class BoundaryRelocationHead(nn.Module):
    """Predict a bounded local warp and gate for frozen VoxTell logits."""

    def __init__(
        self,
        d5_channels: int,
        variant: str,
        max_displacement_mm: float = 5.0,
    ) -> None:
        super().__init__()
        if variant not in {"BR0", "BR1", "BR2"}:
            raise ValueError(f"unsupported boundary-relocation variant: {variant}")
        if d5_channels <= 0 or max_displacement_mm <= 0:
            raise ValueError("head channels and maximum displacement must be positive")
        self.variant = variant
        self.max_displacement_mm = float(max_displacement_mm)
        self.condition_perturbation = variant == "BR2"
        self.d3_projection = nn.Sequential(nn.Conv3d(32, 8, kernel_size=1), nn.GELU())
        self.d4_projection = nn.Sequential(nn.Conv3d(32, 8, kernel_size=1), nn.GELU())
        self.d5_projection = nn.Sequential(nn.Conv3d(d5_channels, 16, kernel_size=1), nn.GELU())
        body_channels = 36 if self.condition_perturbation else 33
        self.body = nn.Sequential(
            nn.Conv3d(body_channels, 24, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(4, 24),
            nn.GELU(),
            nn.Conv3d(24, 24, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(4, 24),
            nn.GELU(),
        )
        self.output = nn.Conv3d(24, 4, kernel_size=1)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    @staticmethod
    def _resize(value: torch.Tensor, size: tuple[int, int, int]) -> torch.Tensor:
        value = value.float()
        if tuple(value.shape[-3:]) == size:
            return value
        return F.interpolate(value, size=size, mode="trilinear", align_corners=False)

    def forward(
        self,
        d3_fusion: torch.Tensor,
        d4_fusion: torch.Tensor,
        d5_feature: torch.Tensor,
        candidate_logits: torch.Tensor,
        spacing_mm: torch.Tensor,
        valid_mask: torch.Tensor | None = None,
        perturbation_mm: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        if candidate_logits.ndim != 5 or candidate_logits.shape[1] != 1:
            raise ValueError("candidate logits must be [B,1,D,H,W]")
        if d3_fusion.ndim != 5 or d3_fusion.shape[1] != 32:
            raise ValueError("D3 fusion input must contain 32 channels")
        if d4_fusion.ndim != 5 or d4_fusion.shape[1] != 32:
            raise ValueError("D4 fusion input must contain 32 channels")
        size = tuple(max(1, min(48, int(value))) for value in candidate_logits.shape[-3:])
        d5 = self.d5_projection(self._resize(d5_feature, size))
        if self.variant in {"BR1", "BR2"}:
            d3 = self.d3_projection(self._resize(d3_fusion, size))
            d4 = self.d4_projection(self._resize(d4_fusion, size))
        else:
            # Parameter counts and spatial resolution match BR1; only the two
            # D3/D4 feature inputs are ablated.
            d3 = d5.new_zeros((d5.shape[0], 8, *size))
            d4 = d5.new_zeros((d5.shape[0], 8, *size))
        base = self._resize(candidate_logits, size)
        inputs = [d3, d4, d5, base]
        conditioned_perturbation = None
        if self.condition_perturbation:
            if perturbation_mm is None:
                conditioned_perturbation = candidate_logits.new_zeros(
                    (candidate_logits.shape[0], 3, *candidate_logits.shape[-3:])
                )
            else:
                if perturbation_mm.shape != (candidate_logits.shape[0], 3, *candidate_logits.shape[-3:]):
                    raise ValueError("BR2 perturbation input must be [B,3,D,H,W] and match logits")
                conditioned_perturbation = perturbation_mm.to(
                    device=candidate_logits.device, dtype=torch.float32
                )
            inputs.append(self._resize(conditioned_perturbation, size))
        hidden = self.body(torch.cat(inputs, dim=1))
        raw = self._resize(self.output(hidden), tuple(int(value) for value in candidate_logits.shape[-3:]))
        displacement = torch.tanh(raw[:, :3]) * self.max_displacement_mm
        gate = torch.sigmoid(raw[:, 3:4])
        warped, safe = warp_logits_locally(candidate_logits, displacement, spacing_mm, valid_mask)
        gate = gate * safe.to(gate.dtype)
        output = (1.0 - gate) * candidate_logits.float() + gate * warped
        return output, {
            "displacement_mm": displacement,
            "gate": gate,
            "warped_logits": warped,
            "safe_sampling_mask": safe,
            "conditioned_perturbation_mm": conditioned_perturbation,
        }


def boundary_support_from_views(
    prompt_views: torch.Tensor,
    image_views: torch.Tensor,
    valid_mask: torch.Tensor,
    threshold: float = 0.5,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return soft target, stable support, and supported boundary voxels."""
    if prompt_views.ndim != 5 or image_views.ndim != 5 or valid_mask.ndim != 5:
        raise ValueError("view probabilities and validity must be five-dimensional")
    if prompt_views.shape[1] != 4 or image_views.shape[1] != 10:
        raise ValueError("boundary support requires the fixed four prompts and ten image views")
    if prompt_views.shape[0] != image_views.shape[0] or prompt_views.shape[0] != valid_mask.shape[0]:
        raise ValueError("view and validity batch sizes differ")
    prompt_positive = (prompt_views >= float(threshold)).sum(dim=1, keepdim=True)
    image_positive = (image_views >= float(threshold)).sum(dim=1, keepdim=True)
    stable_fg = (prompt_positive >= 3) & (image_positive >= 6) & (valid_mask > 0.5)
    stable_bg = (prompt_positive <= 1) & (image_positive <= 4) & (valid_mask > 0.5)
    stable = stable_fg | stable_bg
    foreground_neighborhood = F.max_pool3d(stable_fg.float(), 3, stride=1, padding=1) > 0
    background_neighborhood = F.max_pool3d(stable_bg.float(), 3, stride=1, padding=1) > 0
    contour = foreground_neighborhood & background_neighborhood & (valid_mask > 0.5)
    target = 0.5 * (prompt_views.float().mean(dim=1, keepdim=True) + image_views.float().mean(dim=1, keepdim=True))
    return target.clamp(0.0, 1.0), stable, contour, stable_fg


def synthetic_boundary_displacement_mm(
    target: torch.Tensor,
    stable_fg: torch.Tensor,
    stable_bg: torch.Tensor,
    spacing_mm: torch.Tensor,
    mode: str,
    max_displacement_mm: float = 4.0,
) -> torch.Tensor:
    """Create a local, smooth inward/outward or nonuniform synthetic warp."""
    if mode not in {"none", "inward", "outward", "nonuniform"}:
        raise ValueError(f"unknown synthetic boundary mode: {mode}")
    if target.ndim != 5 or target.shape[1] != 1:
        raise ValueError("target must be [B,1,D,H,W]")
    if mode == "none":
        return target.new_zeros((target.shape[0], 3, *target.shape[-3:]))
    size = tuple(int(x) for x in target.shape[-3:])
    fg_near = F.max_pool3d(stable_fg.float(), 3, stride=1, padding=1) > 0
    bg_near = F.max_pool3d(stable_bg.float(), 3, stride=1, padding=1) > 0
    contour = (fg_near & bg_near).float()
    soft_band = torch.exp(-torch.abs(target.float() - 0.5) / 0.2)
    amplitude = float(max_displacement_mm) * contour * soft_band

    gradients = []
    for axis, length in enumerate(size):
        if length < 3:
            gradients.append(torch.zeros_like(target[:, 0]))
            continue
        lower = [slice(None)] * 3
        upper = [slice(None)] * 3
        lower[axis] = slice(0, length - 2)
        upper[axis] = slice(2, length)
        difference = (target[(slice(None), slice(None), *upper)] - target[(slice(None), slice(None), *lower)]) * 0.5
        pad = [0, 0, 0, 0, 0, 0]
        pad_start = 2 * (2 - axis)
        pad[pad_start] = 1
        pad[pad_start + 1] = 1
        gradient = F.pad(difference, tuple(pad), mode="replicate")[:, 0]
        gradients.append(gradient)
    normal = torch.stack(gradients, dim=1)
    norm = torch.linalg.vector_norm(normal, dim=1, keepdim=True).clamp_min(1e-6)
    normal = normal / norm
    if mode == "inward":
        sign = -1.0
        modulation = 1.0
    elif mode == "outward":
        sign = 1.0
        modulation = 1.0
    else:
        sign = 1.0
        d, h, w = size
        z = torch.arange(d, device=target.device, dtype=torch.float32)[:, None, None]
        y = torch.arange(h, device=target.device, dtype=torch.float32)[None, :, None]
        x = torch.arange(w, device=target.device, dtype=torch.float32)[None, None, :]
        modulation = 0.5 + 0.5 * torch.sin(2.0 * math.pi * (z / max(d, 1) + 0.61 * y / max(h, 1) - 0.37 * x / max(w, 1)))
        modulation = modulation.unsqueeze(0).unsqueeze(0)
    field = normal * amplitude * modulation * sign
    return field


def boundary_relocation_loss(
    output_logits: torch.Tensor,
    base_logits: torch.Tensor,
    target: torch.Tensor,
    stable_support: torch.Tensor,
    contour_support: torch.Tensor,
    valid_mask: torch.Tensor,
    mode: str,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Supervise deformed logits while protecting stable non-boundary regions."""
    if mode not in {"none", "inward", "outward", "nonuniform"}:
        raise ValueError(f"unknown synthetic boundary mode: {mode}")
    valid = valid_mask.float().clamp(0.0, 1.0)
    stable = stable_support.float() * valid
    contour = contour_support.float() * valid
    probability = torch.sigmoid(output_logits.float())
    target_probability = target.float().clamp(0.0, 1.0)
    base_probability = torch.sigmoid(base_logits.detach().float())
    if mode == "none":
        denominator = valid.sum().clamp_min(1.0)
        neutral = ((output_logits.float() - base_logits.detach().float()).abs() * valid).sum() / denominator
        supervised = output_logits.sum() * 0.0
    else:
        weight = stable * 0.2 + contour
        denominator = weight.sum().clamp_min(1.0)
        bce = F.binary_cross_entropy_with_logits(
            output_logits.float(), target_probability, reduction="none"
        )
        supervised = (bce * weight).sum() / denominator
        p = probability * weight
        y = target_probability * weight
        dice = 1.0 - (2.0 * (p * target_probability).sum() + 1.0) / (
            p.sum() + y.sum() + 1.0
        )
        supervised = supervised + dice
        neutral = output_logits.sum() * 0.0
    outside = (stable - contour).clamp_min(0.0)
    outside_denominator = outside.sum().clamp_min(1.0)
    preserve = ((probability - base_probability).abs() * outside).sum() / outside_denominator
    total = supervised + 0.2 * preserve + 0.5 * neutral
    return total, {"supervised": supervised.detach(), "preserve": preserve.detach(), "neutral": neutral.detach()}
