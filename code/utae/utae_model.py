"""A compact U-TAE segmentation model for six-band HLS temporal chips.

This follows the canonical U-TAE design: a spatially shared U-Net encoder,
the Lightweight Temporal Attention Encoder at the bottleneck, attention-guided
temporal aggregation of skip features, and a spatial decoder.  The optional
physical branch is intentionally separate from the temporal stack.
"""

from __future__ import annotations

import math
from typing import Iterable

import torch
from torch import nn
import torch.nn.functional as F


def _group_count(channels: int, maximum: int = 8) -> int:
    for groups in range(min(channels, maximum), 0, -1):
        if channels % groups == 0:
            return groups
    return 1


def _norm(channels: int) -> nn.GroupNorm:
    return nn.GroupNorm(_group_count(channels), channels)


class ConvNormAct(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3) -> None:
        super().__init__()
        padding = kernel_size // 2
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size, padding=padding, bias=False),
            _norm(out_channels),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class SharedConvBlock(nn.Module):
    """Apply the same spatial block independently at each timestamp."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.first = ConvNormAct(in_channels, out_channels)
        self.second = ConvNormAct(out_channels, out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, times, channels, height, width = x.shape
        flat = x.reshape(batch * times, channels, height, width)
        output = self.first(flat)
        output = output + self.second(output)
        return output.reshape(batch, times, output.shape[1], height, width)


class SharedDownBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.down = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, kernel_size=4, stride=2, padding=1, bias=False),
            _norm(in_channels),
            nn.GELU(),
        )
        self.first = ConvNormAct(in_channels, out_channels)
        self.second = ConvNormAct(out_channels, out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, times, channels, height, width = x.shape
        flat = x.reshape(batch * times, channels, height, width)
        flat = self.down(flat)
        output = self.first(flat)
        output = output + self.second(output)
        return output.reshape(batch, times, output.shape[1], output.shape[2], output.shape[3])


class UpBlock(nn.Module):
    def __init__(self, in_channels: int, skip_channels: int, out_channels: int) -> None:
        super().__init__()
        self.up = nn.Sequential(
            nn.ConvTranspose2d(in_channels, out_channels, kernel_size=4, stride=2, padding=1, bias=False),
            _norm(out_channels),
            nn.GELU(),
        )
        self.skip = ConvNormAct(skip_channels, out_channels, kernel_size=1)
        self.first = ConvNormAct(2 * out_channels, out_channels)
        self.second = ConvNormAct(out_channels, out_channels)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.up(x)
        if x.shape[-2:] != skip.shape[-2:]:
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        output = self.first(torch.cat([x, self.skip(skip)], dim=1))
        return output + self.second(output)


class LightweightTemporalAttention(nn.Module):
    """Per-pixel multi-head temporal attention used by U-TAE."""

    def __init__(self, in_channels: int, d_model: int, heads: int, d_key: int, dropout: float) -> None:
        super().__init__()
        if d_model % heads:
            raise ValueError("d_model must be divisible by the number of attention heads.")
        self.in_channels = in_channels
        self.d_model = d_model
        self.heads = heads
        self.d_key = d_key
        self.d_value = d_model // heads
        self.input_norm = _norm(in_channels)
        self.input_projection = nn.Linear(in_channels, d_model)
        self.key_projection = nn.Linear(d_model, heads * d_key, bias=False)
        self.query = nn.Parameter(torch.empty(heads, d_key))
        self.output = nn.Sequential(nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, in_channels))
        self.dropout = nn.Dropout(dropout)
        nn.init.normal_(self.query, mean=0.0, std=math.sqrt(2.0 / d_key))

    @staticmethod
    def _position_encoding(positions: torch.Tensor, dimension: int) -> torch.Tensor:
        half = dimension // 2
        scale = torch.exp(
            torch.arange(half, device=positions.device, dtype=positions.dtype)
            * (-math.log(10000.0) / max(half - 1, 1))
        )
        angles = positions[..., None] * scale
        encoded = torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)
        if encoded.shape[-1] < dimension:
            encoded = F.pad(encoded, (0, dimension - encoded.shape[-1]))
        return encoded

    def forward(self, x: torch.Tensor, positions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        batch, times, channels, height, width = x.shape
        normalized = self.input_norm(x.reshape(batch * times, channels, height, width))
        tokens = normalized.reshape(batch, times, channels, height, width)
        tokens = tokens.permute(0, 3, 4, 1, 2).reshape(batch * height * width, times, channels)
        tokens = self.input_projection(tokens)
        position = self._position_encoding(positions, self.d_model)
        position = position[:, None, None].expand(batch, height, width, times, self.d_model)
        tokens = tokens + position.reshape(batch * height * width, times, self.d_model)

        keys = self.key_projection(tokens).reshape(-1, times, self.heads, self.d_key)
        scores = torch.einsum("nthk,hk->nht", keys, self.query) / math.sqrt(self.d_key)
        attention = self.dropout(torch.softmax(scores, dim=-1))
        values = tokens.reshape(-1, times, self.heads, self.d_value).permute(0, 2, 1, 3)
        encoded = torch.einsum("nht,nhtd->nhd", attention, values).reshape(-1, self.d_model)
        encoded = self.output(encoded).reshape(batch, height, width, channels).permute(0, 3, 1, 2)
        attention = attention.reshape(batch, height, width, self.heads, times).permute(0, 3, 4, 1, 2)
        return encoded, attention


def aggregate_skip(features: torch.Tensor, attention: torch.Tensor) -> torch.Tensor:
    """Attention-guided temporal aggregation for an encoder skip feature map."""

    batch, times, channels, height, width = features.shape
    heads = attention.shape[1]
    if channels % heads:
        raise ValueError(f"Skip channels={channels} must be divisible by attention heads={heads}.")
    low_height, low_width = attention.shape[-2:]
    attention = attention.reshape(batch * heads * times, 1, low_height, low_width)
    attention = F.interpolate(attention, size=(height, width), mode="bilinear", align_corners=False)
    attention = attention.reshape(batch, heads, times, height, width)
    grouped = features.reshape(batch, times, heads, channels // heads, height, width)
    pooled = (grouped * attention.permute(0, 2, 1, 3, 4).unsqueeze(3)).sum(dim=1)
    return pooled.reshape(batch, channels, height, width)


class UtaeSegmenter(nn.Module):
    """U-TAE with optional late concatenation of physical change features."""

    def __init__(
        self,
        image_channels: int = 6,
        classes: int = 2,
        widths: Iterable[int] = (32, 64, 96, 128),
        attention_heads: int = 8,
        attention_dim: int = 128,
        attention_key_dim: int = 8,
        attention_dropout: float = 0.1,
        physical_channels: int = 0,
        physical_hidden_channels: int = 32,
    ) -> None:
        super().__init__()
        widths = tuple(int(width) for width in widths)
        if len(widths) != 4:
            raise ValueError("This final control uses four U-TAE spatial scales.")
        if any(width % attention_heads for width in widths):
            raise ValueError("All U-TAE widths must be divisible by attention_heads.")
        self.widths = widths
        self.physical_channels = int(physical_channels)
        self.in_block = SharedConvBlock(image_channels, widths[0])
        self.down_blocks = nn.ModuleList(
            [SharedDownBlock(widths[index], widths[index + 1]) for index in range(len(widths) - 1)]
        )
        self.temporal_attention = LightweightTemporalAttention(
            widths[-1], attention_dim, attention_heads, attention_key_dim, attention_dropout
        )
        self.up_blocks = nn.ModuleList(
            [
                UpBlock(widths[3], widths[2], widths[2]),
                UpBlock(widths[2], widths[1], widths[1]),
                UpBlock(widths[1], widths[0], widths[0]),
            ]
        )
        if self.physical_channels:
            self.physical_branch = nn.Sequential(
                ConvNormAct(self.physical_channels, physical_hidden_channels),
                ConvNormAct(physical_hidden_channels, physical_hidden_channels),
            )
            head_channels = widths[0] + physical_hidden_channels
        else:
            self.physical_branch = None
            head_channels = widths[0]
        self.head = nn.Sequential(
            ConvNormAct(head_channels, widths[0]),
            nn.Dropout2d(0.1),
            nn.Conv2d(widths[0], classes, kernel_size=1),
        )

    def forward(
        self,
        image: torch.Tensor,
        positions: torch.Tensor | None = None,
        physical: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if image.ndim != 5:
            raise ValueError(f"Expected [B,T,C,H,W] image, got {tuple(image.shape)}")
        batch, times, _, _, _ = image.shape
        if positions is None:
            positions = torch.arange(times, device=image.device, dtype=image.dtype).expand(batch, times)
        feature_maps = [self.in_block(image)]
        for block in self.down_blocks:
            feature_maps.append(block(feature_maps[-1]))
        output, attention = self.temporal_attention(feature_maps[-1], positions.to(image.dtype))
        for block, skip in zip(self.up_blocks, reversed(feature_maps[:-1]), strict=True):
            output = block(output, aggregate_skip(skip, attention))
        if self.physical_branch is not None:
            if physical is None:
                raise ValueError("This U-TAE model requires the configured physical feature tensor.")
            output = torch.cat([output, self.physical_branch(physical)], dim=1)
        return self.head(output)


def parameter_count(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
