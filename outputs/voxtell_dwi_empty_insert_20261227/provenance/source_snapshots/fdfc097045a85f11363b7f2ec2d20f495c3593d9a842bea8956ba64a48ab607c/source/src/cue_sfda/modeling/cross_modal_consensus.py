from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn


class ResidualCrossAttentionAdapter(nn.Module):
    """A zero-residual text-to-image attention adapter."""

    def __init__(self, dimension: int) -> None:
        super().__init__()
        self.query_norm = nn.LayerNorm(dimension)
        self.memory_norm = nn.LayerNorm(dimension)
        self.attention = nn.MultiheadAttention(
            dimension, num_heads=1, batch_first=True, dropout=0.0
        )
        self.output_projection = nn.Linear(dimension, dimension)
        nn.init.zeros_(self.output_projection.weight)
        nn.init.zeros_(self.output_projection.bias)

    def forward(self, query: torch.Tensor, image_memory: torch.Tensor) -> torch.Tensor:
        if query.ndim != 3 or image_memory.ndim != 3:
            raise ValueError("cross attention expects [B,N,C] queries and [B,S,C] memory")
        attended, _ = self.attention(
            self.query_norm(query),
            self.memory_norm(image_memory),
            self.memory_norm(image_memory),
            need_weights=False,
        )
        return query + self.output_projection(attended)


class LowRankConsensusReconstruction(nn.Module):
    """Low-rank D5 residual with global or voxelwise spatial coefficients."""

    def __init__(
        self,
        query_dimension: int,
        feature_channels: int,
        skip3_channels: int,
        skip4_channels: int,
        rank: int,
        spatial_mode: str,
    ) -> None:
        super().__init__()
        if rank <= 0:
            raise ValueError("consensus rank must be positive")
        if spatial_mode not in {"global", "voxelwise"}:
            raise ValueError("spatial_mode must be global or voxelwise")
        self.rank = int(rank)
        self.feature_channels = int(feature_channels)
        self.spatial_mode = spatial_mode
        self.basis_projection = nn.Linear(query_dimension, self.rank * feature_channels)
        nn.init.kaiming_uniform_(self.basis_projection.weight, a=math.sqrt(5))
        nn.init.zeros_(self.basis_projection.bias)

        self.skip3_projection = nn.Conv3d(skip3_channels, 4, kernel_size=1)
        self.skip4_projection = nn.Conv3d(skip4_channels, 4, kernel_size=1)
        self.coefficient_body = nn.Sequential(
            nn.Conv3d(11, 8, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv3d(8, self.rank, kernel_size=1),
        )
        final = self.coefficient_body[-1]
        nn.init.zeros_(final.weight)
        nn.init.zeros_(final.bias)

    @staticmethod
    def _resize(value: torch.Tensor, size: tuple[int, int, int]) -> torch.Tensor:
        if tuple(value.shape[-3:]) == size:
            return value.float()
        return F.interpolate(value.float(), size=size, mode="trilinear", align_corners=False)

    def forward(
        self,
        query: torch.Tensor,
        feature: torch.Tensor,
        d3_response: torch.Tensor,
        d4_response: torch.Tensor,
        skip3: torch.Tensor,
        skip4: torch.Tensor,
        image: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> torch.Tensor:
        if feature.ndim != 5 or query.ndim != 3 or query.shape[1] != 1:
            raise ValueError("reconstruction expects [B,C,D,H,W] features and one query")
        batch, channels, dim_d, dim_h, dim_w = feature.shape
        if channels != self.feature_channels:
            raise ValueError(
                f"D5 feature channels changed: expected {self.feature_channels}, got {channels}"
            )
        coarse = tuple(max(1, (int(size) + 3) // 4) for size in (dim_d, dim_h, dim_w))

        response3 = self._resize(d3_response, coarse)
        response4 = self._resize(d4_response, coarse)
        skip3 = self.skip3_projection(self._resize(skip3, coarse))
        skip4 = self.skip4_projection(self._resize(skip4, coarse))

        image_low = F.adaptive_avg_pool3d(image.float(), coarse)
        local_kernel = tuple(3 if size >= 3 else 1 for size in coarse)
        local_mean = F.avg_pool3d(
            image_low,
            kernel_size=local_kernel,
            stride=1,
            padding=tuple(size // 2 for size in local_kernel),
        )
        local_contrast = (image_low - local_mean).abs()
        valid_low = F.adaptive_avg_pool3d(valid_mask.float(), coarse).clamp_(0.0, 1.0)

        evidence = torch.cat(
            (response3, response4, skip3, skip4, local_contrast), dim=1
        )
        coefficients = self.coefficient_body(evidence)
        if self.spatial_mode == "global":
            denominator = valid_low.sum(dim=(-3, -2, -1), keepdim=True).clamp_min(1.0)
            pooled = (coefficients * valid_low).sum(dim=(-3, -2, -1), keepdim=True) / denominator
            coefficients = pooled.expand(-1, -1, *coarse)
        else:
            coefficients = coefficients * (valid_low > 0).to(coefficients.dtype)
        coefficients = F.interpolate(
            coefficients.float(), size=(dim_d, dim_h, dim_w), mode="trilinear", align_corners=False
        )

        basis = self.basis_projection(query[:, 0].float()).view(
            batch, self.rank, self.feature_channels
        )
        residual = feature.new_zeros((batch, 1, dim_d, dim_h, dim_w), dtype=torch.float32)
        feature32 = feature.float()
        for index in range(self.rank):
            response = (feature32 * basis[:, index, :, None, None, None]).sum(
                dim=1, keepdim=True
            )
            residual = residual + coefficients[:, index:index + 1] * response
        return residual


class CrossModalConsensusArchitecture(nn.Module):
    """A1 residual query adapter, with the matched A2/A3 reconstruction head."""

    def __init__(
        self,
        source_model: nn.Module,
        variant: str,
        rank: int,
    ) -> None:
        super().__init__()
        if variant not in {"A1", "A2", "A3"}:
            raise ValueError(f"unsupported cross-modal architecture: {variant}")
        query_dimension = int(source_model.query_dim)
        projection = source_model.project_to_decoder_channels[0]
        feature_channels = next(
            module.out_features
            for module in reversed(list(projection.modules()))
            if isinstance(module, nn.Linear)
        )
        output_channels = list(source_model.encoder.output_channels)
        if len(output_channels) < 5:
            raise ValueError("VoxTell encoder has too few skip levels for D3/D4 consensus")
        self.variant = variant
        self.adapter = ResidualCrossAttentionAdapter(query_dimension)
        self.reconstruction = None
        if variant in {"A2", "A3"}:
            self.reconstruction = LowRankConsensusReconstruction(
                query_dimension,
                feature_channels,
                int(output_channels[-4]),
                int(output_channels[-5]),
                int(rank),
                "global" if variant == "A2" else "voxelwise",
            )

    def adapted_query(self, q0: torch.Tensor, memory: torch.Tensor) -> torch.Tensor:
        return self.adapter(q0, memory)
