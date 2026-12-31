"""Unified four-modality Dataset for HRSID, SSDD and RSDD FSPG-SAR data."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from fspg_frequency_augmentation import rotate_direction_channels


IMAGE_EXTENSIONS = frozenset((".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"))
EXPECTED_FREQUENCY_CHANNELS = (
    "energy_low",
    "energy_mid",
    "energy_high",
    "direction_horizontal_ratio",
    "direction_vertical_ratio",
    "direction_diagonal_ratio",
)


def _index_files(root: Path, extensions: Sequence[str], label: str) -> Dict[str, Path]:
    if not root.is_dir():
        raise NotADirectoryError(f"{label} directory does not exist: {root}")
    result = {}
    for path in sorted(root.iterdir()):
        if not path.is_file() or path.suffix.lower() not in extensions:
            continue
        if path.stem in result:
            raise RuntimeError(f"Duplicate {label} stem '{path.stem}' in {root}")
        result[path.stem] = path
    if not result:
        raise RuntimeError(f"No {label} files found in: {root}")
    return result


def _read_gray(path: Path) -> np.ndarray:
    encoded = np.fromfile(str(path), dtype=np.uint8)
    image = cv2.imdecode(encoded, cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise FileNotFoundError(f"Could not decode grayscale image: {path}")
    return image


class FSPGDataset(Dataset):
    """Paired PriorSAR, input/target frequency priors and RealSAR Dataset.

    The same crop, rotation and flip is applied to every spatially aligned
    modality.  A 90-degree rotation also swaps horizontal/vertical direction
    channels in raw descriptor space before destination-channel standardization;
    diagonal combines both diagonals and therefore remains unchanged.
    """

    def __init__(
        self,
        prior_dir,
        frequency_input_dir,
        real_dir,
        frequency_target_dir=None,
        mode: str = "train",
        crop_size: Optional[int] = 256,
        resize_size: Optional[int] = None,
        augment: bool = True,
        require_standardized: bool = True,
        seed: int = 42,
    ):
        super().__init__()
        if mode not in {"train", "val", "test"}:
            raise ValueError("mode must be train, val or test")
        self.mode = mode
        self.crop_size = int(crop_size) if crop_size is not None else None
        self.resize_size = int(resize_size) if resize_size is not None else None
        if self.crop_size is not None and self.crop_size <= 0:
            raise ValueError("crop_size must be positive or None")
        if self.resize_size is not None and self.resize_size <= 0:
            raise ValueError("resize_size must be positive or None")
        self.augment = bool(augment and mode == "train")
        self.require_standardized = bool(require_standardized)
        self.seed = int(seed)
        self.epoch = 0

        self.prior_files = _index_files(Path(prior_dir), IMAGE_EXTENSIONS, "PriorSAR")
        self.real_files = _index_files(Path(real_dir), IMAGE_EXTENSIONS, "RealSAR")
        self.frequency_input_files = _index_files(
            Path(frequency_input_dir), frozenset((".npz",)), "frequency-input"
        )
        target_root = frequency_target_dir or frequency_input_dir
        self.frequency_target_files = _index_files(
            Path(target_root), frozenset((".npz",)), "frequency-target"
        )
        union = (
            set(self.prior_files)
            | set(self.real_files)
            | set(self.frequency_input_files)
            | set(self.frequency_target_files)
        )
        errors = []
        for label, mapping in (
            ("PriorSAR", self.prior_files),
            ("RealSAR", self.real_files),
            ("frequency-input", self.frequency_input_files),
            ("frequency-target", self.frequency_target_files),
        ):
            missing = sorted(union - set(mapping))
            if missing:
                errors.append(f"{label} missing {len(missing)}: {', '.join(missing[:8])}")
        if errors:
            raise RuntimeError("Four-modality stem mismatch:\n  " + "\n  ".join(errors))
        self.stems = sorted(union)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return len(self.stems)

    def _rng(self, index: int) -> np.random.Generator:
        # Deterministic for a sample/epoch and independent of worker scheduling.
        value = (self.seed + self.epoch * 1_000_003 + index * 97_409) & 0xFFFFFFFF
        return np.random.default_rng(value)

    def _load_frequency(self, path: Path, expected_source: str):
        with np.load(path, allow_pickle=False) as archive:
            if "frequency_prior" not in archive:
                raise KeyError(f"frequency_prior missing from {path}")
            frequency = np.asarray(archive["frequency_prior"], dtype=np.float32)
            if "region_masks" in archive:
                regions = np.asarray(archive["region_masks"], dtype=np.uint8)
            else:
                regions = np.zeros((4, *frequency.shape[-2:]), dtype=np.uint8)
            names = tuple(str(value) for value in archive["channel_names"].tolist())
            metadata = json.loads(str(archive["metadata_json"].item()))
            normalization = None
            if (self.augment and
                    metadata.get("normalization", {}).get("state") == "train_set_standardized"):
                if not {"normalization_mean", "normalization_std"}.issubset(archive.files):
                    raise ValueError(f"Rotation of standardized descriptors requires stored mean/std: {path}")
                normalization = (
                    np.asarray(archive["normalization_mean"], dtype=np.float32),
                    np.asarray(archive["normalization_std"], dtype=np.float32),
                )
        if frequency.ndim != 3 or frequency.shape[0] != 6:
            raise ValueError(f"Invalid frequency shape {frequency.shape}: {path}")
        if regions.shape != (4, *frequency.shape[-2:]):
            raise ValueError(f"Invalid region-mask shape {regions.shape}: {path}")
        if names != EXPECTED_FREQUENCY_CHANNELS:
            raise ValueError(f"Unexpected frequency channels in {path}: {names}")
        if not np.all(np.isfinite(frequency)):
            raise ValueError(f"Frequency prior contains NaN or Inf: {path}")
        state = metadata.get("normalization", {}).get("state")
        if self.require_standardized and state != "train_set_standardized":
            raise ValueError(
                f"{path} is '{state}', expected train_set_standardized. "
                "Fit statistics on train only and apply them to all splits first."
            )
        source = str(metadata.get("source", ""))
        if expected_source == "prior" and source not in {
            "prior_sar_relative_db",
            "generated_priorsar_relative_db_ablation",
            "physics_parameter_spectral_prior",
        }:
            raise ValueError(
                f"{path} has source={source!r}; frequency_input must be extracted "
                "from PriorSAR or user physical parameters, never RealSAR."
            )
        if expected_source == "real" and source != "real_sar_relative_db":
            raise ValueError(
                f"{path} has source={source!r}; frequency_target must be extracted "
                "from RealSAR."
            )
        return frequency, regions, normalization

    @staticmethod
    def _pad(
        prior: np.ndarray,
        real: np.ndarray,
        frequency_input: np.ndarray,
        frequency_target: np.ndarray,
        regions: np.ndarray,
        target_height: int,
        target_width: int,
    ):
        height, width = prior.shape
        bottom = max(0, target_height - height)
        right = max(0, target_width - width)
        if not bottom and not right:
            return prior, real, frequency_input, frequency_target, regions
        border = cv2.BORDER_REFLECT_101 if min(height, width) > 1 else cv2.BORDER_REPLICATE
        prior = cv2.copyMakeBorder(prior, 0, bottom, 0, right, border)
        real = cv2.copyMakeBorder(real, 0, bottom, 0, right, border)
        frequency_input = np.pad(
            frequency_input, ((0, 0), (0, bottom), (0, right)), mode="reflect"
        )
        frequency_target = np.pad(
            frequency_target, ((0, 0), (0, bottom), (0, right)), mode="reflect"
        )
        regions = np.pad(regions, ((0, 0), (0, bottom), (0, right)), mode="constant")
        return prior, real, frequency_input, frequency_target, regions

    @staticmethod
    def _resize_chw(array: np.ndarray, size: int, nearest: bool = False) -> np.ndarray:
        interpolation = cv2.INTER_NEAREST if nearest else cv2.INTER_LINEAR
        channels = [cv2.resize(channel, (size, size), interpolation=interpolation) for channel in array]
        return np.stack(channels, axis=0)

    _rotate_direction_channels = staticmethod(rotate_direction_channels)

    def __getitem__(self, index: int):
        stem = self.stems[index]
        prior = _read_gray(self.prior_files[stem])
        real = _read_gray(self.real_files[stem])
        frequency_input, _, input_normalization = self._load_frequency(
            self.frequency_input_files[stem], expected_source="prior"
        )
        frequency_target, regions, target_normalization = self._load_frequency(
            self.frequency_target_files[stem], expected_source="real"
        )
        shapes = (
            prior.shape,
            real.shape,
            tuple(frequency_input.shape[-2:]),
            tuple(frequency_target.shape[-2:]),
        )
        if len(set(shapes)) != 1:
            raise ValueError(
                f"Spatial mismatch for {stem}: prior={prior.shape}, real={real.shape}, "
                f"frequency_input={frequency_input.shape[-2:]}, "
                f"frequency_target={frequency_target.shape[-2:]}"
            )

        if self.resize_size is not None:
            size = self.resize_size
            prior = cv2.resize(prior, (size, size), interpolation=cv2.INTER_AREA)
            real = cv2.resize(real, (size, size), interpolation=cv2.INTER_AREA)
            frequency_input = self._resize_chw(frequency_input, size)
            frequency_target = self._resize_chw(frequency_target, size)
            regions = self._resize_chw(regions, size, nearest=True)
        elif self.mode == "train" and self.crop_size is not None:
            crop = self.crop_size
            prior, real, frequency_input, frequency_target, regions = self._pad(
                prior,
                real,
                frequency_input,
                frequency_target,
                regions,
                crop,
                crop,
            )
            height, width = prior.shape
            rng = self._rng(index)
            top = int(rng.integers(0, height - crop + 1))
            left = int(rng.integers(0, width - crop + 1))
            prior = prior[top : top + crop, left : left + crop]
            real = real[top : top + crop, left : left + crop]
            frequency_input = frequency_input[:, top : top + crop, left : left + crop]
            frequency_target = frequency_target[:, top : top + crop, left : left + crop]
            regions = regions[:, top : top + crop, left : left + crop]
        else:
            height, width = prior.shape
            target_height = (height + 31) // 32 * 32
            target_width = (width + 31) // 32 * 32
            prior, real, frequency_input, frequency_target, regions = self._pad(
                prior,
                real,
                frequency_input,
                frequency_target,
                regions,
                target_height,
                target_width,
            )

        if self.augment:
            rng = self._rng(index)
            if bool(rng.integers(0, 2)):
                prior = np.flip(prior, axis=1)
                real = np.flip(real, axis=1)
                frequency_input = np.flip(frequency_input, axis=2)
                frequency_target = np.flip(frequency_target, axis=2)
                regions = np.flip(regions, axis=2)
            if bool(rng.integers(0, 2)):
                prior = np.flip(prior, axis=0)
                real = np.flip(real, axis=0)
                frequency_input = np.flip(frequency_input, axis=1)
                frequency_target = np.flip(frequency_target, axis=1)
                regions = np.flip(regions, axis=1)
            turns = int(rng.integers(0, 4))
            if turns:
                prior = np.rot90(prior, turns, axes=(0, 1))
                real = np.rot90(real, turns, axes=(0, 1))
                frequency_input = np.rot90(frequency_input, turns, axes=(1, 2))
                frequency_target = np.rot90(frequency_target, turns, axes=(1, 2))
                regions = np.rot90(regions, turns, axes=(1, 2))
                frequency_input = self._rotate_direction_channels(
                    frequency_input, turns, *(input_normalization or (None, None))
                )
                frequency_target = self._rotate_direction_channels(
                    frequency_target, turns, *(target_normalization or (None, None))
                )

        prior_tensor = torch.from_numpy(np.ascontiguousarray(prior[None], dtype=np.float32))
        real_tensor = torch.from_numpy(np.ascontiguousarray(real[None], dtype=np.float32))
        prior_tensor = prior_tensor / 127.5 - 1.0
        real_tensor = real_tensor / 127.5 - 1.0
        frequency_input_tensor = torch.from_numpy(
            np.ascontiguousarray(frequency_input, dtype=np.float32)
        )
        frequency_target_tensor = torch.from_numpy(
            np.ascontiguousarray(frequency_target, dtype=np.float32)
        )
        region_tensor = torch.from_numpy(np.ascontiguousarray(regions > 0, dtype=np.float32))
        return {
            "stem": stem,
            "prior": prior_tensor,
            "frequency_input": frequency_input_tensor,
            "frequency_target": frequency_target_tensor,
            "real": real_tensor,
            "regions": region_tensor,
        }


__all__ = ["EXPECTED_FREQUENCY_CHANNELS", "FSPGDataset"]
