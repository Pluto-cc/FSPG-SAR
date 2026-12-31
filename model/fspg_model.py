from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from fspg_decoder import PSFCRDecoder
from fspg_modules import (
    BaseDetailResidualBlock,
    FDTRB,
    FrequencyConditioner,
    LFPE,
    LocalSpatialFrequencyModulator,
    RRH,
    SFFG,
)
from fspg_encoder import rest_lite


class ShipPriorAttention(nn.Module):
    """The optional PriorSAR ship-attention path used by later SPG-Lite runs."""

    def __init__(self, in_chans: int = 1, hidden_channels: int = 8, window_size: int = 7):
        super().__init__()
        self.window_size = int(window_size)
        cue_channels = in_chans * 4
        groups = 1 if hidden_channels < 4 else 4
        self.cue_encoder = nn.Sequential(
            nn.Conv2d(cue_channels, hidden_channels, 3, padding=1, bias=False),
            nn.GroupNorm(groups, hidden_channels),
            nn.GELU(),
            nn.Conv2d(hidden_channels, 1, 1),
        )
        self.gain = nn.Parameter(torch.tensor(0.20))

    def forward(self, x: torch.Tensor):
        padding = self.window_size // 2
        local_mean = F.avg_pool2d(x, self.window_size, 1, padding)
        local_max = F.max_pool2d(x, self.window_size, 1, padding)
        cues = torch.cat(
            (
                x,
                (x - local_mean).abs(),
                local_max - local_mean,
                F.relu(x - x.mean(dim=(2, 3), keepdim=True)),
            ),
            dim=1,
        )
        attention = torch.sigmoid(self.cue_encoder(cues))
        enhancement = torch.tanh(self.gain) * attention
        return x * (1.0 + enhancement), attention


class FSPGSAR(nn.Module):
    """Progressive Spatial-Frequency Collaborative Reconstruction network.

    Inputs:
        prior_sar: [B,1,H,W], normalized to [-1,1].
        frequency_input: [B,6,H,W], analytic regional spectral conditions,
            standardized with frequency-input training statistics. The legacy
            PriorSAR-to-FFT input remains supported for older experiments.

    Training/details output is a mapping.  Ordinary evaluation returns only
    the final reconstructed SAR tensor for convenient deployment.

    The explicit combination architecture_version="local_v3" and
    refinement_version="base_detail" enables three local modulators and the
    manuscript's AvgPool-based parallel refinement blocks, respectively.
    """

    def __init__(
        self,
        decode_channels: int = 64,
        frequency_channels=(32, 64, 96, 128),
        pretrained_backbone: bool = False,
        backbone_path: Optional[str] = None,
        use_lsm: bool = False,
        use_frequency_head: bool = True,
        use_ship_attention: bool = False,
        architecture_version: str = "legacy",
        refinement_version: str = "legacy",
    ):
        super().__init__()
        if architecture_version not in {"legacy", "local_v2", "local_v3"}:
            raise ValueError(f"Unknown architecture version: {architecture_version!r}")
        self.architecture_version = architecture_version
        if refinement_version not in {"legacy", "base_detail"}:
            raise ValueError(f"Unknown refinement version: {refinement_version!r}")
        self.refinement_version = refinement_version
        self.use_ship_attention = bool(use_ship_attention)
        self.ship_attention = (
            ShipPriorAttention(in_chans=1) if self.use_ship_attention else None
        )
        self.encoder = rest_lite(
            pretrained=pretrained_backbone,
            weight_path=backbone_path,
            in_chans=1,
        )
        self.frequency_encoder = LFPE(6, frequency_channels)
        self.decoder = PSFCRDecoder(
            encoder_channels=(64, 128, 256, 512),
            frequency_channels=frequency_channels,
            decode_channels=decode_channels,
            out_channels=1,
            use_lsm=use_lsm,
            use_frequency_head=use_frequency_head,
            architecture_version=architecture_version,
        )

        # Preserve the original block for historical checkpoints. The
        # explicit base_detail variant implements the manuscript's two
        # AvgPool-based parallel blocks; its weights are not interchangeable
        # with the sequential RRH weights.
        self.input_proj = nn.Sequential(
            nn.Conv2d(2, 32, 3, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
        )
        refinement_block = BaseDetailResidualBlock if refinement_version == "base_detail" else RRH
        self.refine_layers = nn.Sequential(refinement_block(32), refinement_block(32))
        self.output_proj = nn.Conv2d(32, 1, 3, padding=1)

    @staticmethod
    def _validate_inputs(prior_sar: torch.Tensor, frequency_input: torch.Tensor) -> None:
        if prior_sar.ndim != 4 or prior_sar.shape[1] != 1:
            raise ValueError(f"prior_sar must be [B,1,H,W], got {tuple(prior_sar.shape)}")
        if frequency_input.ndim != 4 or frequency_input.shape[1] != 6:
            raise ValueError(
                "frequency_input must be [B,6,H,W], got "
                f"{tuple(frequency_input.shape)}"
            )
        if prior_sar.shape[0] != frequency_input.shape[0]:
            raise ValueError("PriorSAR and frequency-input batch sizes differ")

    def forward_details(
        self, prior_sar: torch.Tensor, frequency_input: torch.Tensor,
        compute_frequency_prediction: Optional[bool] = None,
    ) -> Dict[str, object]:
        self._validate_inputs(prior_sar, frequency_input)
        output_size = prior_sar.shape[-2:]
        if frequency_input.shape[-2:] != output_size:
            frequency_input = F.interpolate(
                frequency_input, size=output_size, mode="bilinear", align_corners=False
            )

        if self.ship_attention is None:
            encoder_input = prior_sar
            ship_attention = None
        else:
            encoder_input, ship_attention = self.ship_attention(prior_sar)

        spatial_features = self.encoder(encoder_input)
        frequency_features = self.frequency_encoder(frequency_input)
        decoded = self.decoder(
            spatial_features, frequency_features, output_size,
            compute_frequency_prediction=compute_frequency_prediction,
        )
        coarse = decoded["coarse"]

        refine_feature = self.input_proj(torch.cat((coarse, encoder_input), dim=1))
        refine_feature = self.refine_layers(refine_feature)
        # Both variants retain an unscaled image-level residual addition.
        # No activation follows this addition; export handles clipping.
        spatial_residual = self.output_proj(refine_feature)
        final = coarse + spatial_residual

        features = {
            f"encoder_stage_{index + 1}": feature
            for index, feature in enumerate(spatial_features)
        }
        features.update(decoded["features"])
        return {
            "coarse": coarse,
            "final": final,
            "auxiliary": decoded["auxiliary"],
            "frequency_prediction": decoded["frequency_prediction"],
            "residual": spatial_residual,
            "spatial_residual": spatial_residual,
            # Retained as an alias for older diagnostic/inference scripts.
            "raw_residual": spatial_residual,
            "ship_attention": ship_attention,
            "features": features,
        }

    def forward(
        self,
        prior_sar: torch.Tensor,
        frequency_input: torch.Tensor,
        return_details: Optional[bool] = None,
        compute_frequency_prediction: Optional[bool] = None,
    ):
        details = self.forward_details(prior_sar, frequency_input, compute_frequency_prediction)
        if return_details is None:
            return_details = self.training
        return details if return_details else details["final"]

    def disable_frequency_paths(self) -> Dict[str, int]:
        """Disable and freeze frequency paths for a diagnostic intervention.

        The inherited ResT, TAAC base, CAG base, bilinear decoder and RRH stay
        trainable.  Only LFPE and parameters that have no SPG-Lite counterpart
        are frozen.  Scalar residual gates are explicitly reset to zero before
        freezing. SPG-Lite equivalence additionally requires legacy refinement;
        the base_detail blocks retain their own learned spatial processing.
        """

        frozen = 0

        def freeze(module: nn.Module) -> None:
            nonlocal frozen
            for parameter in module.parameters():
                if parameter.requires_grad:
                    parameter.requires_grad = False
                    frozen += parameter.numel()

        freeze(self.frequency_encoder)
        for module in self.modules():
            if isinstance(module, FrequencyConditioner):
                module.gain.data.zero_()
                freeze(module)
            elif isinstance(module, SFFG):
                module.calibration_gain.data.zero_()
                module.frequency_gain.data.zero_()
                freeze(module.calibration)
                freeze(module.frequency_gate)
                module.calibration_gain.requires_grad = False
                module.frequency_gain.requires_grad = False
                frozen += module.calibration_gain.numel() + module.frequency_gain.numel()
            elif isinstance(module, FDTRB):
                module.direction_gain.data.zero_()
                module.texture_gain.data.zero_()
                for name in (
                    "dw_d",
                    "dw_m",
                    "dw_l",
                    "relation_fuse",
                    "direction_router",
                    "frequency_adapter",
                ):
                    branch = getattr(module, name, None)
                    if branch is not None:
                        freeze(branch)
                module.direction_gain.requires_grad = False
                module.texture_gain.requires_grad = False
                frozen += module.direction_gain.numel() + module.texture_gain.numel()
            elif isinstance(module, LocalSpatialFrequencyModulator):
                module.gain.data.zero_()
                freeze(module)
        if getattr(self.decoder, "use_frequency_head", False):
            freeze(self.decoder.frequency_head)
        return {
            "frozen_parameters": frozen,
            "trainable_parameters": sum(
                parameter.numel()
                for parameter in self.parameters()
                if parameter.requires_grad
            ),
        }

    @torch.no_grad()
    def enforce_local_identity_paths(self) -> Dict[str, int]:
        """Freeze legacy extensions for the local V2/V3 architectures.

        The inherited CAG/TAAC base operations remain active.  Only the old
        global conditioning, SFFG calibration/frequency gates and FDTRB
        directional/texture additions are zeroed. Local modulators remain
        trainable and start from their own zero gates.
        """

        if self.architecture_version not in {"local_v2", "local_v3"}:
            raise RuntimeError("Local identity enforcement requires local_v2 or local_v3")
        zeroed = 0
        frozen = 0

        def freeze(module: nn.Module) -> None:
            nonlocal frozen
            for parameter in module.parameters():
                if parameter.requires_grad:
                    parameter.requires_grad = False
                    frozen += parameter.numel()

        for module in self.modules():
            if isinstance(module, FrequencyConditioner):
                module.gain.zero_()
                freeze(module)
                zeroed += 1
            elif isinstance(module, SFFG):
                module.calibration_gain.zero_()
                module.frequency_gain.zero_()
                freeze(module.calibration)
                freeze(module.frequency_gate)
                module.calibration_gain.requires_grad = False
                module.frequency_gain.requires_grad = False
                frozen += module.calibration_gain.numel()
                frozen += module.frequency_gain.numel()
                zeroed += 2
            elif isinstance(module, FDTRB):
                module.direction_gain.zero_()
                module.texture_gain.zero_()
                for name in (
                    "dw_d",
                    "dw_m",
                    "dw_l",
                    "relation_fuse",
                    "direction_router",
                    "frequency_adapter",
                ):
                    branch = getattr(module, name, None)
                    if branch is not None:
                        freeze(branch)
                module.direction_gain.requires_grad = False
                module.texture_gain.requires_grad = False
                frozen += module.direction_gain.numel()
                frozen += module.texture_gain.numel()
                zeroed += 2

        local_count = sum(
            1 for module in self.modules()
            if isinstance(module, LocalSpatialFrequencyModulator)
        )
        expected_count = 3 if self.architecture_version == "local_v3" else 2
        if local_count != expected_count:
            raise RuntimeError(
                f"{self.architecture_version} expected {expected_count} local modulators, "
                f"found {local_count}"
            )
        return {
            "zeroed_legacy_gates": zeroed,
            "frozen_legacy_parameters": frozen,
            "local_modulators": local_count,
        }

    def enforce_local_v2_identity_paths(self) -> Dict[str, int]:
        """Compatibility entry point for existing two-stage experiments."""
        if self.architecture_version != "local_v2":
            raise RuntimeError("Use enforce_local_identity_paths for local_v3")
        return self.enforce_local_identity_paths()

    def load_spglite_checkpoint(self, checkpoint: str) -> Dict[str, int]:
        """Warm-start all shape-compatible SPG-Lite parameters.

        ResT, bilinear upsampling, CAG spatial paths, TAAC base paths, LSM,
        output projection and RRH weights are reused when shapes match.  New
        frequency-specific branches keep their designed initialization.
        """

        if self.refinement_version != "legacy":
            raise ValueError(
                "SPG-Lite warm-start requires legacy refinement. The base_detail "
                "blocks have different parameters; train this revision in a new run."
            )
        path = Path(checkpoint)
        if not path.is_file():
            raise FileNotFoundError(f"SPG-Lite checkpoint does not exist: {path}")
        payload = torch.load(path, map_location="cpu")
        if isinstance(payload, dict):
            for key in ("model_state", "model_state_dict", "state_dict", "model"):
                if key in payload and isinstance(payload[key], dict):
                    payload = payload[key]
                    break
        clean_names = {
            name[7:] if name.startswith("module.") else name for name in payload
        }
        has_ship_attention = any(
            name.startswith("ship_attention.") for name in clean_names
        )
        if has_ship_attention and self.ship_attention is None:
            device = next(self.parameters()).device
            self.ship_attention = ShipPriorAttention(in_chans=1).to(device)
            self.use_ship_attention = True

        current = self.state_dict()
        compatible = {}
        transfer_aliases = {
            "decoder.taac4.": "decoder.reconstruct3.",
            "decoder.taac3.": "decoder.reconstruct2.",
            "decoder.taac2.": "decoder.reconstruct1.",
            "decoder.taac1.": "decoder.reconstruct0.",
            "decoder.cag4.": "decoder.fuse3.",
            "decoder.cag3.": "decoder.fuse2.",
            "decoder.cag2.": "decoder.fuse1.",
        }
        for name, value in payload.items():
            clean = name[7:] if name.startswith("module.") else name
            for old_prefix, new_prefix in transfer_aliases.items():
                if clean.startswith(old_prefix):
                    clean = new_prefix + clean[len(old_prefix) :]
                    break
            if clean in current and current[clean].shape == value.shape:
                compatible[clean] = value
        self.load_state_dict(compatible, strict=False)
        return {
            "loaded": len(compatible),
            "total": len(current),
            "use_ship_attention": self.use_ship_attention,
        }


# Familiar alias for scripts migrated from SPG-Lite.
SARRefinementModel = FSPGSAR


__all__ = ["FSPGSAR", "SARRefinementModel"]
