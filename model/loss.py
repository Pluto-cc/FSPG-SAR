"""SPG-Lite-compatible and frequency-assisted FSPG-SAR losses.

``spglite`` preserves the published student's reconstruction and SGPMamba
distillation objective. ``fspg`` keeps that complete objective and adds weak,
independently weighted frequency/region terms.  The shared FFT descriptor and
teacher forward helper live in :mod:`fspg_loss`.
"""

from __future__ import annotations

from typing import Dict, Mapping, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from fspg_loss import (
    HistogramMatchingLoss,
    LocalFFTDescriptor,
    _frequency_statistics,
    _gradient_loss,
    _laplacian_loss,
    _unpack_teacher,
    forward_sgpmamba_teacher,
)


class PerceptualLoss(nn.Module):
    """Original SPG-Lite VGG16 feature loss for one-channel SAR images."""

    def __init__(self):
        super().__init__()
        try:
            from torchvision import models

            try:
                features = models.vgg16(
                    weights=models.VGG16_Weights.DEFAULT
                ).features
            except AttributeError:
                features = models.vgg16(pretrained=True).features
        except Exception as error:
            raise RuntimeError(
                "SPG-Lite perceptual loss requires a working torchvision "
                "installation and the ImageNet VGG16 weights. Install/cache "
                "them or explicitly set --lambda_perceptual 0 for an ablation."
            ) from error

        self.blocks = nn.ModuleList(
            (
                nn.Sequential(*features[:4]),
                nn.Sequential(*features[4:9]),
                nn.Sequential(*features[9:16]),
            )
        )
        for parameter in self.blocks.parameters():
            parameter.requires_grad = False
        self.register_buffer(
            "mean", torch.tensor((0.485, 0.456, 0.406)).view(1, 3, 1, 1)
        )
        self.register_buffer(
            "std", torch.tensor((0.229, 0.224, 0.225)).view(1, 3, 1, 1)
        )

    def _prepare(self, image: torch.Tensor) -> torch.Tensor:
        if image.shape[1] == 1:
            image = image.repeat(1, 3, 1, 1)
        image = (image + 1.0) * 0.5
        return (image - self.mean) / self.std

    def forward(self, prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        prediction = self._prepare(prediction)
        target = self._prepare(target)
        loss = prediction.new_zeros(())
        for block in self.blocks:
            prediction = block(prediction)
            target = block(target)
            loss = loss + F.mse_loss(prediction, target)
        return loss


def _ssim_loss(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Original SPG-Lite MS-SSIM loss for SAR in ``[-1, 1]``."""

    try:
        from pytorch_msssim import ms_ssim
    except ImportError as error:
        raise RuntimeError(
            "SPG-Lite loss requires pytorch-msssim. Install it with "
            "`pip install pytorch-msssim`."
        ) from error
    return 1.0 - ms_ssim(prediction, target, data_range=2.0, size_average=True)


def _frequency_loss(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Original SPG-Lite refinement-distillation spectrum loss."""

    pred_spectrum = torch.fft.rfft2(prediction.float(), norm="ortho")
    target_spectrum = torch.fft.rfft2(target.float(), norm="ortho")
    return F.l1_loss(
        torch.log1p(pred_spectrum.abs()), torch.log1p(target_spectrum.abs())
    )


def _masked_moments(values: torch.Tensor, mask: torch.Tensor):
    """Compute the original per-sample moments inside a binary mask."""

    count = mask.sum(dim=(-2, -1)).clamp_min(1.0)
    mean = (values * mask).sum(dim=(-2, -1)) / count
    variance = (
        (values - mean[..., None, None]).square() * mask
    ).sum(dim=(-2, -1)) / count
    # sqrt has an unbounded derivative at exactly zero. Empty ship-ring masks
    # produce zero variance, so keep a tiny positive floor for stable backward.
    return mean, (variance.clamp_min(0.0) + 1e-8).sqrt()


def _sea_speckle_loss(
    prediction: torch.Tensor, target: torch.Tensor, sea_mask: torch.Tensor
) -> torch.Tensor:
    """Original single-scale, phase-invariant sea-speckle statistic loss."""

    pred_high = prediction - F.avg_pool2d(prediction, 5, stride=1, padding=2)
    true_high = target - F.avg_pool2d(target, 5, stride=1, padding=2)
    pred_abs_mean, _ = _masked_moments(pred_high.abs(), sea_mask)
    true_abs_mean, _ = _masked_moments(true_high.abs(), sea_mask)
    pred_signed_mean, pred_std = _masked_moments(pred_high, sea_mask)
    true_signed_mean, true_std = _masked_moments(true_high, sea_mask)
    return (
        F.l1_loss(pred_abs_mean, true_abs_mean)
        + F.l1_loss(pred_std, true_std)
        + 0.25 * F.l1_loss(pred_signed_mean, true_signed_mean)
    )


def _dilate_mask(mask: torch.Tensor, radius: int) -> torch.Tensor:
    if radius <= 0:
        return mask
    kernel = 2 * radius + 1
    return F.max_pool2d(mask, kernel, stride=1, padding=radius)


def _masked_l1(
    prediction: torch.Tensor, target: torch.Tensor, mask: torch.Tensor
) -> torch.Tensor:
    channels = prediction.shape[1]
    denominator = mask.sum() * channels
    return ((prediction - target).abs() * mask).sum() / denominator.clamp_min(1.0)


def _ship_core_loss(
    prediction: torch.Tensor, target: torch.Tensor, core_mask: torch.Tensor
) -> torch.Tensor:
    """Preserve compact scattering centres and their local edge structure."""

    return (
        _masked_l1(prediction, target, core_mask)
        + 0.5 * _gradient_loss(prediction, target, core_mask)
        + 0.25 * _laplacian_loss(prediction, target, core_mask)
    )


def _ship_ring_loss(
    prediction: torch.Tensor, target: torch.Tensor, ring_mask: torch.Tensor
) -> torch.Tensor:
    """Prevent a smooth or dark cavity around a reconstructed ship."""

    pred_high = prediction - F.avg_pool2d(prediction, 5, stride=1, padding=2)
    true_high = target - F.avg_pool2d(target, 5, stride=1, padding=2)
    pred_abs_mean, _ = _masked_moments(pred_high.abs(), ring_mask)
    true_abs_mean, _ = _masked_moments(true_high.abs(), ring_mask)
    _, pred_std = _masked_moments(pred_high, ring_mask)
    _, true_std = _masked_moments(true_high, ring_mask)
    return (
        _masked_l1(prediction, target, ring_mask)
        + 0.5 * _masked_l1(pred_high, true_high, ring_mask)
        + 0.5 * F.l1_loss(pred_abs_mean, true_abs_mean)
        + 0.5 * F.l1_loss(pred_std, true_std)
    )


class FSPGLoss(nn.Module):
    """Full SPG-Lite objective plus optional weak FSPG auxiliary terms."""

    def __init__(
        self,
        loss_protocol: str = "spglite",
        frequency_stats: Optional[str] = None,
        lambda_l1: float = 5.0,
        lambda_ssim: float = 15.0,
        lambda_perceptual: float = 2.0,
        lambda_histogram: float = 1.0,
        lambda_auxiliary: float = 1.0,
        lambda_frequency_head: float = 0.0,
        lambda_frequency_consistency: float = 0.0,
        lambda_texture: float = 0.0,
        lambda_sea_speckle: float = 0.0,
        lambda_ship_core: float = 0.0,
        lambda_ship_ring: float = 0.0,
        ship_core_radius: int = 3,
        ship_ring_radius: int = 24,
        lambda_kd_output: float = 1.0,
        lambda_kd_feature: float = 0.5,
        lambda_kd_refinement: float = 0.5,
        fft_window: int = 64,
        fft_stride: int = 16,
    ):
        super().__init__()
        if loss_protocol not in {"spglite", "fspg"}:
            raise ValueError(f"Unknown loss protocol: {loss_protocol!r}")
        self.loss_protocol = loss_protocol
        if loss_protocol == "spglite":
            fspg_only = {
                "lambda_frequency_head": lambda_frequency_head,
                "lambda_frequency_consistency": lambda_frequency_consistency,
                "lambda_texture": lambda_texture,
                "lambda_sea_speckle": lambda_sea_speckle,
                "lambda_ship_core": lambda_ship_core,
                "lambda_ship_ring": lambda_ship_ring,
            }
            active = [name for name, value in fspg_only.items() if value != 0]
            if active:
                raise ValueError(
                    "The spglite protocol forbids FSPG-only losses: "
                    + ", ".join(active)
                )
        self.lambda_l1 = lambda_l1
        self.lambda_ssim = lambda_ssim
        self.lambda_perceptual = lambda_perceptual
        self.lambda_histogram = lambda_histogram
        self.lambda_auxiliary = lambda_auxiliary
        self.lambda_frequency_head = lambda_frequency_head
        self.lambda_frequency_consistency = lambda_frequency_consistency
        self.lambda_texture = lambda_texture
        self.lambda_sea_speckle = lambda_sea_speckle
        self.lambda_ship_core = lambda_ship_core
        self.lambda_ship_ring = lambda_ship_ring
        self.ship_core_radius = int(ship_core_radius)
        self.ship_ring_radius = int(ship_ring_radius)
        if self.ship_core_radius < 0:
            raise ValueError("ship_core_radius must be non-negative")
        if self.ship_ring_radius <= self.ship_core_radius:
            raise ValueError("ship_ring_radius must be larger than ship_core_radius")
        self.lambda_kd_output = lambda_kd_output
        self.lambda_kd_feature = lambda_kd_feature
        self.lambda_kd_refinement = lambda_kd_refinement
        self.histogram = HistogramMatchingLoss()
        self.perceptual = PerceptualLoss() if lambda_perceptual > 0 else None
        self.frequency_descriptor = LocalFFTDescriptor(
            fft_window, fft_stride, normalization_stats=frequency_stats
        )
        self.register_buffer(
            "frequency_channel_weights",
            torch.tensor((0.2, 0.5, 1.0, 0.5, 0.5, 0.5) * 2).view(1, 12),
        )
        self.register_buffer(
            "local_frequency_channel_weights",
            torch.tensor((0.2, 0.5, 1.0, 0.5, 0.5, 0.5)).view(1, 6, 1, 1),
        )

    def _image_loss(self, prediction: torch.Tensor, target: torch.Tensor):
        l1 = self.lambda_l1 * F.l1_loss(prediction, target)
        ssim = self.lambda_ssim * _ssim_loss(prediction, target)
        perceptual = prediction.new_zeros(())
        if self.perceptual is not None:
            perceptual = self.lambda_perceptual * self.perceptual(
                prediction, target
            )
        histogram = (
            self.lambda_histogram * self.histogram(prediction, target)
            if self.lambda_histogram > 0
            else prediction.new_zeros(())
        )
        total = l1 + ssim + perceptual + histogram
        return total, {
            "l1": l1,
            "ssim": ssim,
            "perceptual": perceptual,
            "histogram": histogram,
        }

    def forward(
        self,
        student: Mapping[str, object],
        real_sar: torch.Tensor,
        frequency_target: torch.Tensor,
        region_masks: Optional[torch.Tensor] = None,
        teacher_outputs=None,
        teacher_features: Optional[Mapping[str, torch.Tensor]] = None,
    ) -> Dict[str, torch.Tensor]:
        coarse = student["coarse"]
        final = student["final"]
        base_coarse, coarse_details = self._image_loss(coarse, real_sar)
        base_final, final_details = self._image_loss(final, real_sar)
        base = 0.4 * base_coarse + 0.6 * base_final

        zero = final.new_zeros(())
        auxiliary = zero
        if student.get("auxiliary") is not None:
            auxiliary = self.lambda_auxiliary * F.l1_loss(
                student["auxiliary"], real_sar
            )

        frequency_head = zero
        target_frequency_stats = None
        if (
            self.lambda_frequency_head > 0
            and student.get("frequency_prediction") is not None
        ):
            prediction = student["frequency_prediction"]
            if prediction.ndim == 4:
                # V2 supervises the local six-channel descriptor field instead
                # of reducing it to twelve global moments.
                local_target = F.interpolate(
                    frequency_target,
                    size=prediction.shape[-2:],
                    mode="area",
                )
                difference = F.smooth_l1_loss(
                    prediction, local_target, reduction="none"
                )
                frequency_head = self.lambda_frequency_head * (
                    difference * self.local_frequency_channel_weights
                ).mean()
            else:
                target_frequency_stats = _frequency_statistics(frequency_target)
                difference = F.smooth_l1_loss(
                    prediction,
                    target_frequency_stats,
                    reduction="none",
                )
                frequency_head = self.lambda_frequency_head * (
                    difference * self.frequency_channel_weights
                ).mean()

        frequency_consistency = zero
        if self.lambda_frequency_consistency > 0:
            if target_frequency_stats is None:
                target_frequency_stats = _frequency_statistics(frequency_target)
            student_frequency = self.frequency_descriptor(final)
            student_frequency_stats = _frequency_statistics(student_frequency)
            difference = (student_frequency_stats - target_frequency_stats).abs()
            frequency_consistency = self.lambda_frequency_consistency * (
                difference * self.frequency_channel_weights
            ).mean()

        texture = zero
        if self.lambda_texture > 0 and region_masks is not None:
            land = region_masks[:, 0:1]
            coast = region_masks[:, 3:4]
            texture_weight = (land + 1.5 * coast).clamp(0.0, 2.0)
            texture = self.lambda_texture * (
                _gradient_loss(final, real_sar, texture_weight)
                + 0.5 * _laplacian_loss(final, real_sar, texture_weight)
            )

        sea_speckle = zero
        if self.lambda_sea_speckle > 0 and region_masks is not None:
            sea = region_masks[:, 1:2]
            sea_speckle = self.lambda_sea_speckle * _sea_speckle_loss(
                final, real_sar, sea
            )

        ship_core = zero
        ship_ring = zero
        if region_masks is not None and (
            self.lambda_ship_core > 0 or self.lambda_ship_ring > 0
        ):
            sea = region_masks[:, 1:2]
            ship = region_masks[:, 2:3]
            # Include a narrow neighbourhood containing the target response,
            # then supervise a separate sea-only annulus where halo cavities
            # were observed.  Masks remain empty for ship-free crops.
            core_mask = _dilate_mask(ship, radius=self.ship_core_radius)
            outer_mask = _dilate_mask(ship, radius=self.ship_ring_radius)
            ring_mask = (outer_mask - core_mask).clamp(0.0, 1.0) * sea
            core_valid = core_mask.sum(dim=(1, 2, 3)) > 0
            ring_valid = ring_mask.sum(dim=(1, 2, 3)) > 0
            if self.lambda_ship_core > 0 and bool(core_valid.any()):
                ship_core = self.lambda_ship_core * (
                    0.4
                    * _ship_core_loss(
                        coarse[core_valid], real_sar[core_valid], core_mask[core_valid]
                    )
                    + 0.6
                    * _ship_core_loss(
                        final[core_valid], real_sar[core_valid], core_mask[core_valid]
                    )
                )
            if self.lambda_ship_ring > 0 and bool(ring_valid.any()):
                ship_ring = self.lambda_ship_ring * (
                    0.4
                    * _ship_ring_loss(
                        coarse[ring_valid], real_sar[ring_valid], ring_mask[ring_valid]
                    )
                    + 0.6
                    * _ship_ring_loss(
                        final[ring_valid], real_sar[ring_valid], ring_mask[ring_valid]
                    )
                )

        teacher_coarse, teacher_final = _unpack_teacher(teacher_outputs)
        kd_output = zero
        kd_feature = zero
        kd_refinement = zero
        if teacher_final is not None:
            teacher_coarse = teacher_coarse.detach()
            teacher_final = teacher_final.detach()
            if self.lambda_kd_output > 0:
                coarse_kd = F.l1_loss(coarse, teacher_coarse) + _ssim_loss(
                    coarse, teacher_coarse
                )
                final_kd = F.l1_loss(final, teacher_final) + _ssim_loss(
                    final, teacher_final
                )
                kd_output = self.lambda_kd_output * (
                    0.4 * coarse_kd + 0.6 * final_kd
                )
            if self.lambda_kd_refinement > 0:
                student_residual = final - coarse
                teacher_residual = teacher_final - teacher_coarse
                kd_refinement = self.lambda_kd_refinement * (
                    F.l1_loss(student_residual, teacher_residual)
                    + _gradient_loss(student_residual, teacher_residual)
                    + 0.25 * _frequency_loss(student_residual, teacher_residual)
                )

        student_features = student.get("features", {})
        if self.lambda_kd_feature > 0 and teacher_features:
            common = sorted(set(student_features) & set(teacher_features))
            losses = []
            for name in common:
                student_feature = student_features[name]
                teacher_feature = teacher_features[name].detach()
                if student_feature.shape[-2:] != teacher_feature.shape[-2:]:
                    student_feature = F.interpolate(
                        student_feature,
                        size=teacher_feature.shape[-2:],
                        mode="bilinear",
                        align_corners=False,
                    )
                student_attention = F.normalize(
                    student_feature.square().mean(1).flatten(1), dim=1
                )
                teacher_attention = F.normalize(
                    teacher_feature.square().mean(1).flatten(1), dim=1
                )
                feature_loss = F.mse_loss(student_attention, teacher_attention)
                if student_feature.shape[1] == teacher_feature.shape[1]:
                    student_normalized = F.normalize(
                        student_feature.flatten(2), dim=2
                    )
                    teacher_normalized = F.normalize(
                        teacher_feature.flatten(2), dim=2
                    )
                    feature_loss = feature_loss + F.mse_loss(
                        student_normalized, teacher_normalized
                    )
                losses.append(feature_loss)
            if losses:
                kd_feature = self.lambda_kd_feature * torch.stack(losses).mean()

        total = (
            base
            + auxiliary
            + frequency_head
            + frequency_consistency
            + texture
            + sea_speckle
            + ship_core
            + ship_ring
            + kd_output
            + kd_feature
            + kd_refinement
        )
        return {
            "total_loss": total,
            "base_loss": base,
            "l1_loss": 0.4 * coarse_details["l1"] + 0.6 * final_details["l1"],
            "ssim_loss": 0.4 * coarse_details["ssim"]
            + 0.6 * final_details["ssim"],
            "perceptual_loss": 0.4 * coarse_details["perceptual"]
            + 0.6 * final_details["perceptual"],
            "histogram_loss": 0.4 * coarse_details["histogram"]
            + 0.6 * final_details["histogram"],
            "auxiliary_loss": auxiliary,
            "frequency_head_loss": frequency_head,
            "frequency_consistency_loss": frequency_consistency,
            "texture_loss": texture,
            "sea_speckle_loss": sea_speckle,
            "ship_core_loss": ship_core,
            "ship_ring_loss": ship_ring,
            "kd_output_loss": kd_output,
            "kd_feature_loss": kd_feature,
            "kd_refinement_loss": kd_refinement,
        }


__all__ = ["FSPGLoss", "LocalFFTDescriptor", "forward_sgpmamba_teacher"]
