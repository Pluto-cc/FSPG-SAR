"""Weak frequency reconstruction losses with one spatial SGPMamba teacher."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Mapping, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def _box_blur(image: torch.Tensor, kernel: int) -> torch.Tensor:
    """Stride-one box blur with reflection rather than artificial zero borders."""

    if kernel <= 1:
        return image
    if kernel % 2 == 0:
        raise ValueError("Blur kernel must be odd")
    padding = kernel // 2
    mode = (
        "reflect"
        if image.shape[-2] > padding and image.shape[-1] > padding
        else "replicate"
    )
    image = F.pad(image, (padding, padding, padding, padding), mode=mode)
    return F.avg_pool2d(image, kernel, stride=1)


def _ssim_loss_map(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Return an 11x11 SSIM loss map for single-channel SAR in [-1,1]."""

    kernel = 11
    mu_x = _box_blur(prediction, kernel)
    mu_y = _box_blur(target, kernel)
    sigma_x = _box_blur(prediction * prediction, kernel) - mu_x.square()
    sigma_y = _box_blur(target * target, kernel) - mu_y.square()
    sigma_xy = _box_blur(prediction * target, kernel) - mu_x * mu_y
    c1 = (0.01 * 2.0) ** 2
    c2 = (0.03 * 2.0) ** 2
    score = ((2 * mu_x * mu_y + c1) * (2 * sigma_xy + c2)) / (
        (mu_x.square() + mu_y.square() + c1) * (sigma_x + sigma_y + c2)
    ).clamp_min(1e-8)
    return 1.0 - score


def _ssim_loss(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return _ssim_loss_map(prediction, target).mean()


def _masked_average(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    mask = mask.to(dtype=values.dtype)
    if mask.shape[-2:] != values.shape[-2:]:
        mask = F.interpolate(mask, size=values.shape[-2:], mode="nearest")
    if mask.shape[1] == 1 and values.shape[1] != 1:
        mask = mask.expand(-1, values.shape[1], -1, -1)
    return (values * mask).sum() / mask.sum().clamp_min(1.0)


def _masked_l1(
    prediction: torch.Tensor, target: torch.Tensor, mask: torch.Tensor
) -> torch.Tensor:
    return _masked_average((prediction - target).abs(), mask)


def _masked_ssim_loss(
    prediction: torch.Tensor, target: torch.Tensor, mask: torch.Tensor
) -> torch.Tensor:
    return _masked_average(_ssim_loss_map(prediction, target), mask)


class HistogramMatchingLoss(nn.Module):
    def __init__(self, bins: int = 64, sigma: float = 0.05, pixel_chunk: int = 16384):
        super().__init__()
        self.sigma = sigma
        self.pixel_chunk = int(pixel_chunk)
        if self.pixel_chunk <= 0:
            raise ValueError("pixel_chunk must be positive")
        self.register_buffer("centers", torch.linspace(-1.0, 1.0, bins).view(1, 1, bins))

    def forward(self, prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred = prediction.flatten(1)
        truth = target.flatten(1)
        pred_hist = prediction.new_zeros((prediction.shape[0], self.centers.shape[-1]))
        truth_hist = target.new_zeros((target.shape[0], self.centers.shape[-1]))
        # Chunking avoids materializing [B,H*W,bins] twice for large SAR crops.
        for start in range(0, pred.shape[1], self.pixel_chunk):
            end = min(start + self.pixel_chunk, pred.shape[1])
            pred_values = pred[:, start:end, None]
            truth_values = truth[:, start:end, None]
            pred_hist = pred_hist + torch.exp(
                -0.5 * ((pred_values - self.centers) / self.sigma).square()
            ).sum(1)
            truth_hist = truth_hist + torch.exp(
                -0.5 * ((truth_values - self.centers) / self.sigma).square()
            ).sum(1)
        pred_hist = pred_hist / pred_hist.sum(1, keepdim=True).clamp_min(1e-8)
        truth_hist = truth_hist / truth_hist.sum(1, keepdim=True).clamp_min(1e-8)
        return F.l1_loss(pred_hist.cumsum(1), truth_hist.cumsum(1))


class LocalFFTDescriptor(nn.Module):
    """Differentiable equivalent of the six-channel sliding-window FFT prior."""

    def __init__(
        self,
        window_size: int = 64,
        stride: int = 16,
        low_cut: float = 0.15,
        mid_cut: float = 0.45,
        direction_half_width: float = 22.5,
        normalization_stats: Optional[str] = None,
    ):
        super().__init__()
        self.window_size = int(window_size)
        self.stride = int(stride)
        if self.window_size < 8 or not 0 < self.stride <= self.window_size:
            raise ValueError("Invalid local FFT window/stride")
        hann = torch.hann_window(self.window_size, periodic=False)
        analysis = torch.outer(hann, hann)
        splat = analysis.clamp_min(0.05)
        self.register_buffer("analysis_window", analysis)
        self.register_buffer("splat_window", splat)
        self.register_buffer("window_power", analysis.square().sum().clamp_min(1e-8))

        freq = torch.fft.fftshift(torch.fft.fftfreq(self.window_size))
        grid_y, grid_x = torch.meshgrid(freq, freq, indexing="ij")
        radius = torch.sqrt(grid_x.square() + grid_y.square()) / (0.5 ** 2 + 0.5 ** 2) ** 0.5
        non_dc = radius > 0.5 / self.window_size
        low = non_dc & (radius < low_cut)
        mid = (radius >= low_cut) & (radius < mid_cut)
        high = radius >= mid_cut
        angle = torch.remainder(torch.atan2(grid_y, grid_x), torch.pi)
        half = torch.deg2rad(torch.tensor(direction_half_width))
        directional = radius >= low_cut
        horizontal = directional & ((angle <= half) | (angle >= torch.pi - half))
        vertical = directional & ((angle - torch.pi / 2).abs() <= half)
        diagonal = directional & ~(horizontal | vertical)
        masks = (low, mid, high, horizontal, vertical, diagonal)
        weights = torch.stack(
            [mask.float() / mask.sum().clamp_min(1) for mask in masks], dim=0
        )
        self.register_buffer("frequency_weights", weights)

        mean = torch.zeros(6)
        std = torch.ones(6)
        if normalization_stats:
            with Path(normalization_stats).open("r", encoding="utf-8") as handle:
                payload = json.load(handle)
            expected_names = (
                "energy_low",
                "energy_mid",
                "energy_high",
                "direction_horizontal_ratio",
                "direction_vertical_ratio",
                "direction_diagonal_ratio",
            )
            if tuple(payload.get("channel_names", ())) != expected_names:
                raise ValueError(
                    f"Frequency-statistics channel order is invalid: {normalization_stats}"
                )
            mean = torch.tensor(payload["mean"], dtype=torch.float32)
            std = torch.tensor(payload["std"], dtype=torch.float32)
            if mean.shape != (6,) or std.shape != (6,) or torch.any(std <= 0):
                raise ValueError(f"Invalid frequency statistics: {normalization_stats}")
        self.register_buffer("normalization_mean", mean)
        self.register_buffer("normalization_std", std)

    @torch.cuda.amp.autocast(enabled=False)
    def forward(self, image: torch.Tensor) -> torch.Tensor:
        if image.ndim != 4 or image.shape[1] != 1:
            raise ValueError("LocalFFTDescriptor expects [B,1,H,W]")
        # FFT and overlap-add remain float32 even when the surrounding network
        # uses AMP; this avoids half-precision spectral overflow/underflow.
        image = image.float()
        original_height, original_width = image.shape[-2:]
        pad_h = max(0, self.window_size - original_height)
        pad_w = max(0, self.window_size - original_width)
        padded_height = original_height + pad_h
        padded_width = original_width + pad_w
        remainder_h = (padded_height - self.window_size) % self.stride
        remainder_w = (padded_width - self.window_size) % self.stride
        if remainder_h:
            pad_h += self.stride - remainder_h
        if remainder_w:
            pad_w += self.stride - remainder_w
        if pad_h or pad_w:
            image = F.pad(image, (0, pad_w, 0, pad_h), mode="reflect")
        height, width = image.shape[-2:]

        # Match prior.py: convert [-1,1] pixel intensity to relative dB.
        db = 10.0 * torch.log10(((image + 1.0) * 0.5).clamp_min(1e-6))
        patches = F.unfold(db, self.window_size, stride=self.stride)
        batch, _, patch_count = patches.shape
        patches = patches.transpose(1, 2).reshape(
            batch, patch_count, self.window_size, self.window_size
        )
        patches = patches - patches.mean(dim=(-2, -1), keepdim=True)
        patches = patches * self.analysis_window
        spectrum = torch.fft.fftshift(torch.fft.fft2(patches), dim=(-2, -1))
        power = spectrum.abs().square() / self.window_power
        values = torch.einsum("bnhw,chw->bnc", power, self.frequency_weights)
        energy = torch.log1p(values[..., :3])
        direction = values[..., 3:]
        direction = direction / direction.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        values = torch.cat((energy, direction), dim=-1).transpose(1, 2)

        rows = (height - self.window_size) // self.stride + 1
        columns = (width - self.window_size) // self.stride + 1
        if rows * columns != patch_count:
            raise AssertionError("Unexpected FFT patch-grid shape")

        weighted = values[:, :, None, :] * self.splat_window.flatten()[None, None, :, None]
        weighted = weighted.reshape(batch, 6 * self.window_size ** 2, patch_count)
        numerator = F.fold(
            weighted,
            (height, width),
            self.window_size,
            stride=self.stride,
        )
        denominator_input = self.splat_window.flatten()[None, :, None].expand(
            batch, -1, patch_count
        )
        denominator = F.fold(
            denominator_input,
            (height, width),
            self.window_size,
            stride=self.stride,
        )
        descriptor = numerator / denominator.clamp_min(1e-8)
        descriptor = descriptor[..., :original_height, :original_width]
        return (
            descriptor - self.normalization_mean[None, :, None, None]
        ) / self.normalization_std[None, :, None, None]


def _gradient_loss(
    prediction: torch.Tensor, target: torch.Tensor, weight: Optional[torch.Tensor] = None
) -> torch.Tensor:
    pred_x = prediction[..., :, 1:] - prediction[..., :, :-1]
    true_x = target[..., :, 1:] - target[..., :, :-1]
    pred_y = prediction[..., 1:, :] - prediction[..., :-1, :]
    true_y = target[..., 1:, :] - target[..., :-1, :]
    if weight is None:
        return F.l1_loss(pred_x, true_x) + F.l1_loss(pred_y, true_y)
    weight_x = 0.5 * (weight[..., :, 1:] + weight[..., :, :-1])
    weight_y = 0.5 * (weight[..., 1:, :] + weight[..., :-1, :])
    loss_x = ((pred_x - true_x).abs() * weight_x).sum() / weight_x.sum().clamp_min(1.0)
    loss_y = ((pred_y - true_y).abs() * weight_y).sum() / weight_y.sum().clamp_min(1.0)
    return loss_x + loss_y


def _laplacian_loss(
    prediction: torch.Tensor, target: torch.Tensor, weight: torch.Tensor
) -> torch.Tensor:
    kernel = prediction.new_tensor(((0, 1, 0), (1, -4, 1), (0, 1, 0))).view(1, 1, 3, 3)
    pred = F.conv2d(prediction, kernel, padding=1)
    truth = F.conv2d(target, kernel, padding=1)
    return ((pred - truth).abs() * weight).sum() / weight.sum().clamp_min(1.0)


def _frequency_statistics(frequency: torch.Tensor) -> torch.Tensor:
    """Return per-channel spatial mean and standard deviation."""

    if frequency.ndim != 4 or frequency.shape[1] != 6:
        raise ValueError(
            "frequency tensor must be [B,6,H,W], got "
            f"{tuple(frequency.shape)}"
        )
    mean = frequency.mean(dim=(-2, -1))
    std = frequency.std(dim=(-2, -1), unbiased=False)
    return torch.cat((mean, std), dim=1)


def _erode_mask(mask: torch.Tensor, kernel: int) -> torch.Tensor:
    """Exclude land/ship boundaries from local sea-speckle statistics."""

    inverse = 1.0 - mask.clamp(0.0, 1.0)
    dilated_inverse = F.max_pool2d(
        inverse, kernel, stride=1, padding=kernel // 2
    )
    return mask * (1.0 - dilated_inverse)


def _local_speckle_statistics(
    high_pass: torch.Tensor, local_window: int
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    local_mean = _box_blur(high_pass, local_window)
    local_abs = _box_blur(high_pass.abs(), local_window)
    local_energy = _box_blur(high_pass.square(), local_window)
    local_std = (local_energy - local_mean.square()).clamp_min(1e-8).sqrt()
    # Log compression prevents a few bright scatterers from dominating the
    # sea statistic while retaining gradients at low speckle energy.
    log_energy = torch.log1p(25.0 * local_energy)
    return local_abs, local_std, log_energy


def _sea_speckle_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    sea_mask: torch.Tensor,
    scales: Tuple[int, ...] = (3, 5, 9),
    local_window: int = 31,
) -> torch.Tensor:
    """Phase-invariant, multi-scale local sea-speckle distribution loss."""

    safe_sea = _erode_mask(sea_mask, local_window)
    scale_weights = prediction.new_tensor((0.5, 1.0, 1.5))
    if len(scales) != len(scale_weights):
        raise ValueError("Speckle scale/weight count mismatch")
    losses = []
    for kernel, scale_weight in zip(scales, scale_weights):
        pred_high = prediction - _box_blur(prediction, kernel)
        true_high = target - _box_blur(target, kernel)
        pred_abs, pred_std, pred_energy = _local_speckle_statistics(
            pred_high, local_window
        )
        true_abs, true_std, true_energy = _local_speckle_statistics(
            true_high, local_window
        )
        scale_loss = (
            _masked_l1(pred_abs, true_abs, safe_sea)
            + _masked_l1(pred_std, true_std, safe_sea)
            + 0.5 * _masked_l1(pred_energy, true_energy, safe_sea)
        )
        losses.append(scale_weight * scale_loss)
    return torch.stack(losses).sum() / scale_weights.sum()


def _unpack_teacher(outputs):
    if outputs is None:
        return None, None
    if isinstance(outputs, Mapping):
        return outputs.get("coarse"), outputs.get("final")
    if isinstance(outputs, (tuple, list)):
        if len(outputs) < 2:
            raise ValueError("Teacher output tuple requires coarse and final tensors")
        return outputs[0], outputs[1]
    if torch.is_tensor(outputs):
        return outputs, outputs
    raise TypeError(f"Unsupported teacher output type: {type(outputs)!r}")


class FSPGLoss(nn.Module):
    """Region-decoupled structure/speckle reconstruction with spatial KD."""

    def __init__(
        self,
        frequency_stats: Optional[str] = None,
        lambda_l1: float = 5.0,
        lambda_ssim: float = 3.0,
        lambda_sea_low_l1: float = 2.0,
        lambda_sea_low_ssim: float = 3.0,
        lambda_histogram: float = 0.5,
        lambda_auxiliary: float = 0.5,
        lambda_frequency_head: float = 1.0,
        lambda_frequency_consistency: float = 1.0,
        lambda_texture: float = 1.0,
        lambda_sea_speckle: float = 5.0,
        lambda_kd_output: float = 0.25,
        lambda_kd_feature: float = 0.25,
        lambda_kd_refinement: float = 0.10,
        fft_window: int = 64,
        fft_stride: int = 16,
    ):
        super().__init__()
        self.lambda_l1 = lambda_l1
        self.lambda_ssim = lambda_ssim
        self.lambda_sea_low_l1 = lambda_sea_low_l1
        self.lambda_sea_low_ssim = lambda_sea_low_ssim
        self.lambda_histogram = lambda_histogram
        self.lambda_auxiliary = lambda_auxiliary
        self.lambda_frequency_head = lambda_frequency_head
        self.lambda_frequency_consistency = lambda_frequency_consistency
        self.lambda_texture = lambda_texture
        self.lambda_sea_speckle = lambda_sea_speckle
        self.lambda_kd_output = lambda_kd_output
        self.lambda_kd_feature = lambda_kd_feature
        self.lambda_kd_refinement = lambda_kd_refinement
        self.histogram = HistogramMatchingLoss()
        self.frequency_descriptor = LocalFFTDescriptor(
            fft_window, fft_stride, normalization_stats=frequency_stats
        )
        self.register_buffer(
            "frequency_channel_weights",
            torch.tensor((0.2, 0.5, 1.0, 0.5, 0.5, 0.5) * 2).view(1, 12),
        )

    @staticmethod
    def _region_weights(
        reference: torch.Tensor, region_masks: Optional[torch.Tensor]
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if region_masks is None:
            ones = torch.ones_like(reference)
            zeros = torch.zeros_like(reference)
            return ones, zeros, ones
        if region_masks.ndim != 4 or region_masks.shape[1] < 4:
            raise ValueError(
                "region_masks must be [B,4,H,W], got "
                f"{tuple(region_masks.shape)}"
            )
        land = region_masks[:, 0:1]
        sea = region_masks[:, 1:2]
        ship = region_masks[:, 2:3]
        coast = region_masks[:, 3:4]
        structure = (land + ship + coast).clamp(0.0, 1.0)
        texture = (land + ship + 1.5 * coast).clamp(0.0, 2.0)
        return structure, sea.clamp(0.0, 1.0), texture

    def _image_loss(
        self,
        prediction: torch.Tensor,
        target: torch.Tensor,
        structure: torch.Tensor,
        sea: torch.Tensor,
    ):
        structure_l1 = _masked_l1(prediction, target, structure)
        structure_ssim = _masked_ssim_loss(prediction, target, structure)
        prediction_low = _box_blur(prediction, 9)
        target_low = _box_blur(target, 9)
        sea_low_l1 = _masked_l1(prediction_low, target_low, sea)
        sea_low_ssim = _masked_ssim_loss(prediction_low, target_low, sea)
        histogram = (
            self.histogram(prediction, target)
            if self.lambda_histogram > 0
            else prediction.new_zeros(())
        )
        total = (
            self.lambda_l1 * structure_l1
            + self.lambda_ssim * structure_ssim
            + self.lambda_sea_low_l1 * sea_low_l1
            + self.lambda_sea_low_ssim * sea_low_ssim
            + self.lambda_histogram * histogram
        )
        return {
            "total": total,
            "structure_l1": structure_l1,
            "structure_ssim": structure_ssim,
            "sea_low_l1": sea_low_l1,
            "sea_low_ssim": sea_low_ssim,
            "histogram": histogram,
        }

    @staticmethod
    def _region_distillation(
        student: torch.Tensor,
        teacher: torch.Tensor,
        structure: torch.Tensor,
        sea: torch.Tensor,
    ) -> torch.Tensor:
        return _masked_l1(student, teacher, structure) + _masked_l1(
            _box_blur(student, 9), _box_blur(teacher, 9), sea
        )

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
        structure, sea, texture_weight = self._region_weights(final, region_masks)
        coarse_losses = self._image_loss(
            coarse, real_sar, structure, sea
        )
        final_losses = self._image_loss(
            final, real_sar, structure, sea
        )
        base =  coarse_losses["total"] +  final_losses["total"]

        zero = final.new_zeros(())
        auxiliary = zero
        if student.get("auxiliary") is not None:
            auxiliary_prediction = student["auxiliary"]
            auxiliary = self.lambda_auxiliary * (
                _masked_l1(auxiliary_prediction, real_sar, structure)
                + _masked_l1(
                    _box_blur(auxiliary_prediction, 9),
                    _box_blur(real_sar, 9),
                    sea,
                )
            )

        frequency_head = zero
        target_frequency_stats = _frequency_statistics(frequency_target)
        if student.get("frequency_prediction") is not None:
            difference = F.smooth_l1_loss(
                student["frequency_prediction"],
                target_frequency_stats,
                reduction="none",
            )
            frequency_head = self.lambda_frequency_head * (
                difference * self.frequency_channel_weights
            ).mean()

        frequency_consistency = zero
        if self.lambda_frequency_consistency > 0:
            student_frequency = self.frequency_descriptor(final)
            student_frequency_stats = _frequency_statistics(student_frequency)
            difference = (student_frequency_stats - target_frequency_stats).abs()
            frequency_consistency = self.lambda_frequency_consistency * (
                difference * self.frequency_channel_weights
            ).mean()

        texture = zero
        if self.lambda_texture > 0 and region_masks is not None:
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

        teacher_coarse, teacher_final = _unpack_teacher(teacher_outputs)
        kd_output = zero
        kd_feature = zero
        kd_refinement = zero
        if teacher_final is not None:
            teacher_coarse = teacher_coarse.detach()
            teacher_final = teacher_final.detach()
            kd_output = self.lambda_kd_output * (
                
                * self._region_distillation(
                    coarse, teacher_coarse, structure, sea
                )
                + 
                * self._region_distillation(
                    final, teacher_final, structure, sea
                )
            )
            student_residual = final - coarse
            teacher_residual = teacher_final - teacher_coarse
            kd_refinement = self.lambda_kd_refinement * (
                _masked_l1(student_residual, teacher_residual, structure)
                + _gradient_loss(
                    student_residual, teacher_residual, structure
                )
                + _masked_l1(
                    _box_blur(student_residual, 9),
                    _box_blur(teacher_residual, 9),
                    sea,
                )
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
                losses.append(F.mse_loss(student_attention, teacher_attention))
            if losses:
                kd_feature = self.lambda_kd_feature * torch.stack(losses).mean()

        total = (
            base
            + auxiliary
            + frequency_head
            + frequency_consistency
            + texture
            + sea_speckle
            + kd_output
            + kd_feature
            + kd_refinement
        )
        return {
            "total_loss": total,
            "base_loss": base,
            "l1_loss": final_losses["structure_l1"]
            + final_losses["sea_low_l1"],
            "ssim_loss": final_losses["structure_ssim"]
            + final_losses["sea_low_ssim"],
            "structure_l1_loss": final_losses["structure_l1"],
            "structure_ssim_loss": final_losses["structure_ssim"],
            "sea_low_l1_loss": final_losses["sea_low_l1"],
            "sea_low_ssim_loss": final_losses["sea_low_ssim"],
            "histogram_loss": final_losses["histogram"],
            "auxiliary_loss": auxiliary,
            "frequency_head_loss": frequency_head,
            "frequency_consistency_loss": frequency_consistency,
            "texture_loss": texture,
            "sea_speckle_loss": sea_speckle,
            "kd_output_loss": kd_output,
            "kd_feature_loss": kd_feature,
            "kd_refinement_loss": kd_refinement,
        }


@torch.no_grad()
def forward_sgpmamba_teacher(teacher: nn.Module, prior_sar: torch.Tensor):
    """Expose frozen SGPMamba coarse/final outputs and ResT features."""

    teacher.eval()
    height, width = prior_sar.shape[-2:]
    prepare_input = getattr(teacher, "prepare_ship_input", None)
    if prepare_input is None:
        encoder_input = prior_sar
    else:
        encoder_input, _ = prepare_input(prior_sar)
    spatial_features = teacher.encoder(encoder_input)
    decoded = teacher.decoder(spatial_features, height, width)
    if isinstance(decoded, (tuple, list)):
        coarse = decoded[0]
    else:
        coarse = decoded
    refine = teacher.refine_layers(
        teacher.input_proj(torch.cat((coarse, encoder_input), 1))
    )
    final = coarse + teacher.output_proj(refine)
    features = {
        f"encoder_stage_{index + 1}": feature.detach()
        for index, feature in enumerate(spatial_features)
    }
    return (coarse.detach(), final.detach()), features


__all__ = ["FSPGLoss", "LocalFFTDescriptor", "forward_sgpmamba_teacher"]
