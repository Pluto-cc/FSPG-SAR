from __future__ import annotations

import math
from typing import Mapping, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from fspg_loss_legacy_utils import HistogramMatchingLoss, _unpack_teacher
from fspg_loss_legacy import PerceptualLoss, _ssim_loss


class PaperFSPGLoss(nn.Module):

    def __init__(self, lambda_img: float = 1.0, lambda_f: float = 0.5,
                 lambda_kd: float = 2.0,
                 perceptual_extractor: Optional[nn.Module] = None):
        super().__init__()
        weights = {"lambda_img": lambda_img, "lambda_f": lambda_f, "lambda_kd": lambda_kd}
        if any(not math.isfinite(float(v)) or float(v) < 0 for v in weights.values()):
            raise ValueError(f"Outer loss coefficients must be finite and non-negative: {weights}")
        if not any(float(v) > 0 for v in weights.values()):
            raise ValueError("At least one outer loss coefficient must be positive")
        self.lambda_img, self.lambda_f, self.lambda_kd = (float(v) for v in weights.values())
        self.histogram = HistogramMatchingLoss()
        self.perceptual = None
        if self.lambda_img > 0:
            try:
                self.perceptual = perceptual_extractor if perceptual_extractor is not None else PerceptualLoss()
            except RuntimeError as error:
                raise RuntimeError(
                    "The paper image objective requires frozen pretrained VGG-16 features. "
                    "Install compatible torchvision and cache the VGG-16 weights; the "
                    "perceptual constituent cannot be separately reweighted in this protocol."
                ) from error
            self.perceptual.requires_grad_(False)
            self.perceptual.eval()

    def train(self, mode: bool = True):
        super().train(mode)
        if self.perceptual is not None:
            self.perceptual.eval()
        return self

    def _image_terms(self, prediction, target):
        return {
            "l1_loss": F.l1_loss(prediction, target),
            "ssim_loss": _ssim_loss(prediction, target),
            "perceptual_loss": self.perceptual(prediction, target),
            "histogram_loss": self.histogram(prediction, target),
        }

    @staticmethod
    def _feature_distillation(student_features, teacher_features):
        common = sorted(name for name in set(student_features) & set(teacher_features)
                        if name.startswith("encoder_stage_"))
        if not common:
            raise ValueError("Positive lambda_kd requires corresponding teacher/student encoder features")
        stage_losses = []
        for name in common:
            student = student_features[name].float()
            teacher = teacher_features[name].detach().float()
            if student.shape[-2:] != teacher.shape[-2:]:
                student = F.interpolate(student, size=teacher.shape[-2:], mode="bilinear", align_corners=False)
            student_energy = F.normalize(student.square().mean(1).flatten(1), dim=1)
            teacher_energy = F.normalize(teacher.square().mean(1).flatten(1), dim=1)
            loss = F.mse_loss(student_energy, teacher_energy)
            if student.shape[1] == teacher.shape[1]:
                loss = loss + F.mse_loss(F.normalize(student.flatten(2), dim=2),
                                         F.normalize(teacher.flatten(2), dim=2))
            stage_losses.append(loss)
        return torch.stack(stage_losses).mean()

    @staticmethod
    def _refinement_distillation(student_residual, teacher_residual):
        residual = F.l1_loss(student_residual, teacher_residual)
        gradient_x = F.l1_loss(student_residual[..., 1:] - student_residual[..., :-1],
                               teacher_residual[..., 1:] - teacher_residual[..., :-1])
        gradient_y = F.l1_loss(student_residual[..., 1:, :] - student_residual[..., :-1, :],
                               teacher_residual[..., 1:, :] - teacher_residual[..., :-1, :])
        student_spectrum = torch.log1p(torch.fft.fft2(student_residual.float(), norm="ortho").abs())
        teacher_spectrum = torch.log1p(torch.fft.fft2(teacher_residual.float(), norm="ortho").abs())
        spectrum = F.l1_loss(student_spectrum, teacher_spectrum)
        return residual + gradient_x + gradient_y + spectrum

    def forward(self, student: Mapping[str, object], real_sar: torch.Tensor,
                frequency_target: Optional[torch.Tensor], region_masks=None,
                teacher_outputs=None, teacher_features=None):
        if student.get("auxiliary") is not None:
            raise ValueError("The paper protocol omits LSM; construct the model with use_lsm=False")
        coarse, final = student["coarse"], student["final"]
        if coarse.shape != real_sar.shape or final.shape != real_sar.shape:
            raise ValueError("Coarse, final, and RealSAR tensors must have identical shapes")
        real_sar = real_sar.detach()
        zero = final.new_zeros(())
        image_details = {name: zero for name in ("l1_loss", "ssim_loss", "perceptual_loss", "histogram_loss")}
        image = zero
        if self.lambda_img > 0:
            coarse_details = self._image_terms(coarse, real_sar)
            final_details = self._image_terms(final, real_sar)
            image_details = {name: coarse_details[name] + final_details[name] for name in coarse_details}
            image = sum(image_details.values())

        descriptor = zero
        if self.lambda_f > 0:
            prediction = student.get("frequency_prediction")
            if prediction is None or prediction.ndim != 4 or prediction.shape[1] != 6:
                raise ValueError("Positive lambda_f requires a local [B,6,H,W] frequency prediction")
            if frequency_target is None or frequency_target.ndim != 4 or frequency_target.shape[1] != 6:
                raise ValueError("Positive lambda_f requires a standardized [B,6,H,W] target")
            target = F.interpolate(frequency_target.detach(), size=prediction.shape[-2:], mode="area")
            descriptor = F.smooth_l1_loss(prediction, target, reduction="mean", beta=1.0)

        kd_output = kd_feature = kd_refinement = zero
        if self.lambda_kd > 0:
            teacher_coarse, teacher_final = _unpack_teacher(teacher_outputs)
            if teacher_coarse is None or teacher_final is None:
                raise ValueError("Positive lambda_kd requires teacher coarse and final predictions")
            teacher_coarse, teacher_final = teacher_coarse.detach(), teacher_final.detach()
            if teacher_coarse.shape != coarse.shape or teacher_final.shape != final.shape:
                raise ValueError("Corresponding teacher/student predictions must have identical shapes")
            kd_output = (F.l1_loss(coarse, teacher_coarse) + _ssim_loss(coarse, teacher_coarse)
                         + F.l1_loss(final, teacher_final) + _ssim_loss(final, teacher_final))
            kd_feature = self._feature_distillation(student.get("features", {}), teacher_features or {})
            kd_refinement = self._refinement_distillation(final - coarse, teacher_final - teacher_coarse)
        kd = kd_output + kd_feature + kd_refinement
        weighted_img = self.lambda_img * image
        weighted_fd = self.lambda_f * descriptor
        weighted_kd = self.lambda_kd * kd
        return {
            "total_loss": weighted_img + weighted_fd + weighted_kd,
            "img_loss": image, "fd_loss": descriptor, "kd_loss": kd,
            "weighted_img_loss": weighted_img, "weighted_fd_loss": weighted_fd,
            "weighted_kd_loss": weighted_kd,
            **image_details,
            "kd_output_loss": kd_output, "kd_feature_loss": kd_feature,
            "kd_refinement_loss": kd_refinement,
        }


__all__ = ["PaperFSPGLoss"]
