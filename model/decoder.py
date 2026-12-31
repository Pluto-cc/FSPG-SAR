"""Progressive spatial-frequency collaborative decoder for FSPG-SAR."""

from __future__ import annotations

from typing import Dict, Sequence, Tuple

import torch
import torch.nn as nn

from modules import (
    BilinearUpsample,
    FDTRB,
    FrequencyConditioner,
    FrequencyReconstructionHead,
    LocalFrequencyReconstructionHead,
    LocalSpatialFrequencyModulator,
    LSM,
    SFFG,
)


class PSFCRDecoder(nn.Module):
    """SPG-Lite hierarchy upgraded with progressive dual-domain interaction.

    ResT scales, bilinear upsampling and local supervision remain inherited.
    Every skip stage uses SFFG and every reconstruction stage uses FDTRB.
    """

    def __init__(
        self,
        encoder_channels: Sequence[int] = (64, 128, 256, 512),
        frequency_channels: Sequence[int] = (32, 64, 96, 128),
        decode_channels: int = 64,
        out_channels: int = 1,
        use_lsm: bool = False,
        use_frequency_head: bool = True,
        architecture_version: str = "legacy",
    ):
        super().__init__()
        if len(encoder_channels) != 4 or len(frequency_channels) != 4:
            raise ValueError("Encoder and frequency pyramids must each contain four scales")
        e1, e2, e3, e4 = encoder_channels
        f1, f2, f3, f4 = frequency_channels
        d1, d2, d3 = decode_channels, decode_channels * 2, decode_channels * 4
        self.use_lsm = bool(use_lsm)
        self.use_frequency_head = bool(use_frequency_head)
        if architecture_version not in {"legacy", "local_v2", "local_v3"}:
            raise ValueError(f"Unknown decoder architecture: {architecture_version!r}")
        self.architecture_version = architecture_version

        self.bottleneck_condition = FrequencyConditioner(e4, f4)

        self.up4 = BilinearUpsample(e4, d3, 2)
        self.fuse3 = SFFG(d3, e3, f3)
        self.reconstruct3 = FDTRB(d3, f3)

        self.up3 = BilinearUpsample(d3, d2, 2)
        self.fuse2 = SFFG(d2, e2, f2)
        self.reconstruct2 = FDTRB(d2, f2)

        self.up2 = BilinearUpsample(d2, d1, 2)
        self.fuse1 = SFFG(d1, e1, f1)
        self.reconstruct1 = FDTRB(d1, f1)

        self.up1 = BilinearUpsample(d1, d1, 4)
        # The full-resolution stage uses local Haar responses only.  Keeping
        # the smooth FFT prior out of this stage prevents visible prior-shaped
        # waves in the final image.
        self.reconstruct0 = FDTRB(d1, None)

        # Keep V2's two-stage topology for its existing checkpoints. V3 adds
        # the paper's third zero-start modulator at stage 1 (1/4 resolution).
        # Neither local architecture injects frequency at full resolution.
        if self.architecture_version in {"local_v2", "local_v3"}:
            self.local_mod3 = LocalSpatialFrequencyModulator(d3, f3)
            self.local_mod2 = LocalSpatialFrequencyModulator(d2, f2)
        # Names are retained from LiteDecoder for output-head weight transfer.
        self.seg = nn.Conv2d(d1, out_channels, 1)
        self.activation = nn.Tanh()

        if self.use_lsm:
            self.lsm3 = LSM(d3, out_channels)
            self.lsm2 = LSM(d2, out_channels)
            self.lsm1 = LSM(d1, out_channels)
        if self.use_frequency_head:
            if self.architecture_version in {"local_v2", "local_v3"}:
                self.frequency_head = LocalFrequencyReconstructionHead(d2, 6)
            else:
                self.frequency_head = FrequencyReconstructionHead(d1, 6)
        if self.architecture_version == "local_v3":
            self.local_mod1 = LocalSpatialFrequencyModulator(d1, f1)

    def forward(
        self,
        spatial_features,
        frequency_features,
        output_size: Tuple[int, int],
    ) -> Dict[str, object]:
        s1, s2, s3, s4 = spatial_features
        f1, f2, f3, f4 = frequency_features
        auxiliary = []
        decoder_features = {}

        if self.architecture_version in {"local_v2", "local_v3"}:
            # The legacy global conditioner is retained in the state dict for
            # checkpoint compatibility, but V2 deliberately preserves the C2
            # bottleneck and performs spatial conditioning at aligned scales.
            x = s4
        else:
            x = self.bottleneck_condition(s4, f4)

        x = self.up4(x, s3.shape[-2:])
        x = self.reconstruct3(x, f3)
        x = self.fuse3(x, s3, f3)
        if self.architecture_version in {"local_v2", "local_v3"}:
            x = self.local_mod3(x, f3)
        decoder_features["decoder_stage_3"] = x
        if self.use_lsm and self.training:
            auxiliary.append(self.lsm3(x, output_size))

        x = self.up3(x, s2.shape[-2:])
        x = self.reconstruct2(x, f2)
        x = self.fuse2(x, s2, f2)
        if self.architecture_version in {"local_v2", "local_v3"}:
            x = self.local_mod2(x, f2)
        decoder_features["decoder_stage_2"] = x
        if self.use_lsm and self.training:
            auxiliary.append(self.lsm2(x, output_size))

        x = self.up2(x, s1.shape[-2:])
        x = self.reconstruct1(x, f1)
        x = self.fuse1(x, s1, f1)
        if self.architecture_version == "local_v3":
            x = self.local_mod1(x, f1)
        decoder_features["decoder_stage_1"] = x
        if self.use_lsm and self.training:
            auxiliary.append(self.lsm1(x, output_size))

        x = self.up1(x, output_size)
        x = self.reconstruct0(x)
        decoder_features["decoder_output"] = x
        coarse = self.activation(self.seg(x))

        auxiliary_output = sum(auxiliary) if auxiliary else None
        frequency_prediction = None
        if self.use_frequency_head and self.training:
            frequency_head_feature = (
                decoder_features["decoder_stage_2"]
                if self.architecture_version in {"local_v2", "local_v3"}
                else x
            )
            frequency_prediction = self.frequency_head(
                frequency_head_feature, output_size
            )

        return {
            "coarse": coarse,
            "auxiliary": auxiliary_output,
            "frequency_prediction": frequency_prediction,
            "features": decoder_features,
        }


__all__ = ["PSFCRDecoder"]
