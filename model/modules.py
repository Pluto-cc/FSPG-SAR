"""Lightweight spatial-frequency modules for FSPG-SAR.

The retained SPG-Lite components are BilinearUpsample, LSM and RRH.  LFPE,
SFFG and FDTRB are the FSPG-SAR additions.  Frequency channels are ordered as
three band energies followed by horizontal/vertical/diagonal direction ratios.
"""

from __future__ import annotations

from typing import Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBNAct(nn.Sequential):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size=3,
        stride=1,
        padding=None,
        groups=1,
        activation=True,
    ):
        if padding is None:
            if isinstance(kernel_size, tuple):
                padding = tuple(value // 2 for value in kernel_size)
            else:
                padding = kernel_size // 2
        layers = [
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size,
                stride=stride,
                padding=padding,
                groups=groups,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
        ]
        if activation:
            layers.append(nn.GELU())
        super().__init__(*layers)


class DepthwiseSeparableConv(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
        super().__init__()
        self.depthwise = ConvBNAct(
            in_channels, in_channels, 3, stride=stride, groups=in_channels
        )
        self.pointwise = ConvBNAct(in_channels, out_channels, 1, padding=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pointwise(self.depthwise(x))


class BilinearUpsample(nn.Module):
    """The original SPG-Lite bilinear upsampling and 1x1 alignment."""

    def __init__(self, in_channels: int, out_channels: int, scale_factor: int = 2):
        super().__init__()
        self.scale_factor = scale_factor
        # Keep the original SPG-Lite attribute name for checkpoint reuse.
        self.conv = nn.Conv2d(in_channels, out_channels, 1)

    def forward(self, x: torch.Tensor, output_size=None) -> torch.Tensor:
        if output_size is None:
            x = F.interpolate(
                x,
                scale_factor=self.scale_factor,
                mode="bilinear",
                align_corners=False,
            )
        else:
            x = F.interpolate(x, size=output_size, mode="bilinear", align_corners=False)
        return self.conv(x)


class LSM(nn.Module):
    """Original SPG-Lite local-supervision head."""

    def __init__(self, in_channels: int, out_channels: int = 1):
        super().__init__()
        # `conv` matches LiteNet.LSM so its weights remain directly reusable.
        self.conv = nn.Sequential(nn.Conv2d(in_channels, out_channels, 3, padding=1), nn.Tanh())

    def forward(self, x: torch.Tensor, output_size: Tuple[int, int]) -> torch.Tensor:
        x = F.interpolate(x, size=output_size, mode="bilinear", align_corners=False)
        return self.conv(x)


class RRH(nn.Module):
    """Original SPG-Lite residual refinement block."""

    def __init__(self, channels: int):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.BatchNorm2d(channels),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.BatchNorm2d(channels),
        )
        self.relu = nn.LeakyReLU(0.2, inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.relu(x + self.conv(x))


class BaseDetailResidualBlock(nn.Module):
    """Local base/detail refinement with a feature-level identity path.

    L = AvgPool3x3(R), H = R - L
    B = GELU(BN(Conv3x3(L))), T = GELU(BN(Conv3x3(H)))
    R_next = GELU(R + B + T)

    Pooling preserves spatial dimensions. Padded zeros are excluded from
    the boundary average, so a constant feature has zero detail at borders.
    """

    def __init__(self, channels: int):
        super().__init__()
        self.pool = nn.AvgPool2d(3, stride=1, padding=1, count_include_pad=False)
        self.base_branch = ConvBNAct(channels, channels, 3)
        self.detail_branch = ConvBNAct(channels, channels, 3)
        self.activation = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base = self.pool(x)
        detail = x - base
        return self.activation(x + self.base_branch(base) + self.detail_branch(detail))


class LFPE(nn.Module):
    """Lightweight Frequency-Prior Encoder producing a four-scale pyramid."""

    def __init__(
        self,
        in_channels: int = 6,
        pyramid_channels: Sequence[int] = (32, 64, 96, 128),
    ):
        super().__init__()
        if len(pyramid_channels) != 4:
            raise ValueError("LFPE requires four pyramid channel values")
        c1, c2, c3, c4 = pyramid_channels
        # Two stride-2 separable convolutions align F1 with ResT S1 at 1/4.
        self.stem = nn.Sequential(
            ConvBNAct(in_channels, c1, 1, padding=0),
            DepthwiseSeparableConv(c1, c1, stride=2),
            DepthwiseSeparableConv(c1, c1, stride=2),
        )
        self.stage2 = DepthwiseSeparableConv(c1, c2, stride=2)
        self.stage3 = DepthwiseSeparableConv(c2, c3, stride=2)
        self.stage4 = DepthwiseSeparableConv(c3, c4, stride=2)

    def forward(self, frequency_input: torch.Tensor):
        if frequency_input.ndim != 4 or frequency_input.shape[1] != 6:
            raise ValueError(
                "frequency_input must have shape [B,6,H,W], got "
                f"{tuple(frequency_input.shape)}"
            )
        f1 = self.stem(frequency_input)
        f2 = self.stage2(f1)
        f3 = self.stage3(f2)
        f4 = self.stage4(f3)
        return f1, f2, f3, f4


class SFFG(nn.Module):
    """Calibrated spatial-frequency fusion without frequency-content leakage.

    The SPG-Lite CAG path is retained.  Decoder/skip features first learn a
    lightweight FCF-style calibration residual.  Frequency features are then
    globally pooled and can only apply a bounded channel-wise modulation; no
    spatial frequency map is projected or added to the reconstruction stream.
    """

    def __init__(
        self,
        decoder_channels: int,
        skip_channels: int,
        frequency_channels: int,
    ):
        super().__init__()
        # Original CAG spatial path (W_g/W_x/psi/relu) is deliberately kept,
        # then extended with an independent frequency-compensation gate.
        hidden = decoder_channels
        self.W_g = nn.Conv2d(decoder_channels, hidden, 1)
        self.W_x = nn.Conv2d(skip_channels, hidden, 1)
        self.psi = nn.Sequential(
            nn.Conv2d(hidden, 1, 1),
            nn.Sigmoid(),
        )
        self.relu = nn.ReLU(inplace=True)
        self.skip_projection = (
            nn.Identity()
            if skip_channels == decoder_channels
            else nn.Conv2d(skip_channels, decoder_channels, 1, bias=False)
        )
        self.calibration = nn.Sequential(
            ConvBNAct(decoder_channels * 2, decoder_channels, 1, padding=0),
            ConvBNAct(decoder_channels, decoder_channels, 3, activation=False),
        )
        self.frequency_gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(frequency_channels, decoder_channels, 1),
            nn.Tanh(),
        )
        self.calibration_gain = nn.Parameter(torch.zeros(()))
        self.frequency_gain = nn.Parameter(torch.zeros(()))
        self.calibration_limit = 0.1

    def forward(
        self,
        decoder: torch.Tensor,
        skip: torch.Tensor,
        frequency: torch.Tensor,
    ) -> torch.Tensor:
        size = decoder.shape[-2:]
        if skip.shape[-2:] != size:
            skip = F.interpolate(skip, size=size, mode="bilinear", align_corners=False)
        spatial_weight = self.psi(self.relu(self.W_g(decoder) + self.W_x(skip)))
        spatial = spatial_weight * self.skip_projection(skip)
        fused = decoder + spatial
        calibration = self.calibration(torch.cat((decoder, spatial), dim=1))
        # Keep the learned spatial correction subordinate to the inherited
        # decoder/skip path.  Without this bound, repeated SFFG stages can
        # spread a compact bright scatterer into a large response blob.
        fused = fused + (
            self.calibration_limit
            * torch.tanh(self.calibration_gain)
            * calibration
        )
        channel_gate = self.frequency_gate(frequency)
        modulation = 0.1 * torch.tanh(self.frequency_gain) * channel_gate
        return fused * (1.0 + modulation)


class FrequencyConditioner(nn.Module):
    """Bounded global frequency conditioning for the deepest ResT feature."""

    def __init__(self, feature_channels: int, frequency_channels: int):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.scale = nn.Conv2d(frequency_channels, feature_channels, 1)
        self.gain = nn.Parameter(torch.zeros(()))
        # ``gain=0`` already makes this block an exact identity at start-up.
        # Keeping the projection trainable at its default initialization avoids
        # the zero-times-zero gradient trap caused by zeroing both tensors.

    def forward(self, feature: torch.Tensor, frequency: torch.Tensor) -> torch.Tensor:
        scale = torch.tanh(self.scale(self.pool(frequency)))
        return feature * (1.0 + 0.1 * torch.tanh(self.gain) * scale)


class LocalSpatialFrequencyModulator(nn.Module):
    """Zero-start, spatially aligned frequency conditioning.

    Unlike the legacy global conditioners, this block never pools the frequency
    map to 1x1.  It predicts local FiLM-like scale and bias fields at the decoder
    resolution.  A bounded scalar gate starts at exactly zero, so inserting the
    block preserves the transferred C2/SPG-Lite output before training.
    """

    def __init__(
        self,
        feature_channels: int,
        frequency_channels: int,
        hidden_channels: Optional[int] = None,
        modulation_limit: float = 0.02,
    ):
        super().__init__()
        hidden = hidden_channels or max(16, min(feature_channels, frequency_channels))
        self.adapter = nn.Sequential(
            nn.Conv2d(frequency_channels, hidden, 3, padding=1, bias=False),
            nn.GroupNorm(1, hidden),
            nn.GELU(),
            nn.Conv2d(hidden, feature_channels * 2, 1),
        )
        self.gain = nn.Parameter(torch.zeros(()))
        self.modulation_limit = float(modulation_limit)

    def forward(
        self, feature: torch.Tensor, frequency: torch.Tensor
    ) -> torch.Tensor:
        if frequency.shape[-2:] != feature.shape[-2:]:
            frequency = F.interpolate(
                frequency,
                size=feature.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )
        scale, bias = self.adapter(frequency).chunk(2, dim=1)
        normalized = F.group_norm(feature, num_groups=1)
        correction = torch.tanh(scale) * normalized + torch.tanh(bias)
        amplitude = self.modulation_limit * torch.tanh(self.gain)
        return feature + amplitude * correction


class FixedHaarDirectional(nn.Module):
    """Parameter-free, stride-one Haar directional responses."""

    def __init__(self):
        super().__init__()
        kernels = torch.tensor(
            (
                ((0.5, -0.5), (0.5, -0.5)),
                ((0.5, 0.5), (-0.5, -0.5)),
                ((0.5, -0.5), (-0.5, 0.5)),
            ),
            dtype=torch.float32,
        )
        self.register_buffer("kernels", kernels[:, None])

    def forward(self, x: torch.Tensor):
        channels = x.shape[1]
        padded = F.pad(x, (0, 1, 0, 1), mode="replicate")
        weight = self.kernels.repeat(channels, 1, 1, 1)
        response = F.conv2d(padded, weight, groups=channels)
        batch, _, height, width = response.shape
        response = response.view(batch, channels, 3, height, width)
        return response[:, :, 0], response[:, :, 1], response[:, :, 2]


class SqueezeExcitation(nn.Module):
    def __init__(self, channels: int, reduction: int = 4):
        super().__init__()
        hidden = max(8, channels // reduction)
        self.body = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, hidden, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.body(x)


class FDTRB(nn.Module):
    """Haar-guided multi-scale local directional texture reconstruction.

    Direction maps are extracted from the current spatial feature itself.
    LFPE features contribute global channel context only, preventing smooth
    sliding-FFT maps from being copied into the reconstructed image.
    """

    def __init__(
        self,
        channels: int,
        frequency_channels: Optional[int],
        expansion: int = 2,
    ):
        super().__init__()
        expanded = channels * expansion
        # The TAAC base keeps its original names and operations.  This allows
        # an SPG-Lite checkpoint to initialize the base while the diagonal and
        # frequency-guided paths remain new FSPG-SAR parameters.
        self.pw1 = nn.Conv2d(channels, expanded, 1)
        self.bn1 = nn.BatchNorm2d(expanded)
        self.dw_h = nn.Conv2d(
            expanded, expanded, (1, 3), padding=(0, 1), groups=expanded
        )
        self.dw_w = nn.Conv2d(
            expanded, expanded, (3, 1), padding=(1, 0), groups=expanded
        )
        self.dw_d = nn.Conv2d(
            expanded, expanded, 3, padding=1, groups=expanded, bias=False
        )
        self.dw_m = nn.Conv2d(
            expanded, expanded, 3, padding=3, dilation=3, groups=expanded, bias=False
        )
        self.dw_l = nn.Conv2d(
            expanded, expanded, 3, padding=5, dilation=5, groups=expanded, bias=False
        )
        self.relation_fuse = nn.Conv2d(expanded * 3, expanded, 1, bias=False)
        self.haar = FixedHaarDirectional()
        self.direction_router = nn.Sequential(
            nn.Conv2d(3, 12, 1),
            nn.GELU(),
            nn.Conv2d(12, 3, 1),
        )
        self.frequency_adapter = None
        if frequency_channels is not None:
            self.frequency_adapter = nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                nn.Conv2d(frequency_channels, expanded, 1, bias=False),
                nn.Tanh(),
            )
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(expanded, max(8, expanded // 4), 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(max(8, expanded // 4), expanded, 1),
            nn.Sigmoid(),
        )
        self.bn2 = nn.BatchNorm2d(expanded)
        self.act = nn.LeakyReLU(0.2, inplace=True)
        self.pw2 = nn.Conv2d(expanded, channels, 1)
        self.direction_gain = nn.Parameter(torch.zeros(()))
        self.texture_gain = nn.Parameter(torch.zeros(()))
        self.residual_limit = 0.1

    def forward(
        self,
        x: torch.Tensor,
        frequency_feature: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        expanded = self.act(self.bn1(self.pw1(x)))
        horizontal = self.dw_h(expanded)
        vertical = self.dw_w(expanded)
        local = self.dw_d(expanded)
        medium = self.dw_m(expanded)
        wide = self.dw_l(expanded)
        relation = self.relation_fuse(torch.cat((local, medium, wide), dim=1))

        haar_h, haar_v, haar_d = self.haar(expanded)
        direction_evidence = torch.cat(
            (
                haar_h.abs().mean(1, keepdim=True),
                haar_v.abs().mean(1, keepdim=True),
                haar_d.abs().mean(1, keepdim=True),
            ),
            dim=1,
        )
        direction_weights = torch.softmax(self.direction_router(direction_evidence), dim=1)
        directional = (
            direction_weights[:, 0:1] * haar_h
            + direction_weights[:, 1:2] * haar_v
            + direction_weights[:, 2:3] * haar_d
        )
        base = horizontal + vertical

        if self.frequency_adapter is not None:
            if frequency_feature is None:
                raise ValueError("frequency_feature is required for this FDTRB stage")
            frequency_context = self.frequency_adapter(frequency_feature)
        else:
            frequency_context = 0.0

        mixed = (
            base
            + self.residual_limit
            * torch.tanh(self.direction_gain)
            * directional
            * (1.0 + 0.1 * frequency_context)
            + self.residual_limit
            * torch.tanh(self.texture_gain)
            * relation
        )
        mixed = self.act(self.bn2(mixed * self.se(mixed)))
        return x + self.pw2(mixed)


class FrequencyReconstructionHead(nn.Module):
    """Training-only head predicting global frequency mean/std statistics."""

    def __init__(self, in_channels: int, out_channels: int = 6):
        super().__init__()
        self.head = nn.Sequential(
            ConvBNAct(in_channels, in_channels, 3, groups=in_channels),
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, out_channels * 2, 1),
        )

    def forward(
        self, feature: torch.Tensor, output_size: Optional[Tuple[int, int]] = None
    ) -> torch.Tensor:
        del output_size
        return self.head(feature).flatten(1)


class LocalFrequencyReconstructionHead(nn.Module):
    """Predict a low-resolution six-channel local frequency descriptor map."""

    def __init__(self, in_channels: int, out_channels: int = 6):
        super().__init__()
        hidden = max(16, in_channels // 2)
        self.head = nn.Sequential(
            nn.Conv2d(in_channels, hidden, 3, padding=1, bias=False),
            nn.GroupNorm(1, hidden),
            nn.GELU(),
            nn.Conv2d(hidden, out_channels, 1),
        )

    def forward(
        self, feature: torch.Tensor, output_size: Optional[Tuple[int, int]] = None
    ) -> torch.Tensor:
        del output_size
        return self.head(feature)


__all__ = [
    "BaseDetailResidualBlock",
    "BilinearUpsample",
    "FDTRB",
    "FixedHaarDirectional",
    "FrequencyConditioner",
    "LocalFrequencyReconstructionHead",
    "LocalSpatialFrequencyModulator",
    "FrequencyReconstructionHead",
    "LFPE",
    "LSM",
    "RRH",
    "SFFG",
]
