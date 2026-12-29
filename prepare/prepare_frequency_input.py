#!/usr/bin/env python3
"""Build leakage-free frequency inputs from split PriorSAR images.

RealSAR-derived ``frequency_prior`` files remain training targets only.  This
script extracts the same six descriptors from PriorSAR, fits a separate set of
statistics on the PriorSAR training split, and applies it to train/val/test.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
from typing import Dict, Sequence

# Apply conservative native-library defaults before NumPy/OpenCV/prior imports.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

tqdm.monitor_interval = 0

from dataset import IMAGE_EXTENSIONS
FREQUENCY_CHANNELS = (
    "energy_low",
    "energy_mid",
    "energy_high",
    "direction_horizontal_ratio",
    "direction_vertical_ratio",
    "direction_diagonal_ratio",
)
REGION_CHANNELS = ("land", "sea", "ship", "coast")
FREQUENCY_PRODUCT_VERSION = 2


@dataclass(frozen=True)
class SlidingWindowFFTConfig:
    window_size: int = 64
    stride: int = 16
    low_cut: float = 0.15
    mid_cut: float = 0.45
    direction_half_width_deg: float = 22.5
    coast_width: int = 5
    coast_min_component_area: int = 256
    normalization: str = "none"
    remove_patch_mean: bool = True

    def validate(self) -> None:
        if self.window_size < 8:
            raise ValueError("window_size must be at least 8")
        if self.stride <= 0 or self.stride > self.window_size:
            raise ValueError("stride must satisfy 0 < stride <= window_size")
        if not 0 < self.low_cut < self.mid_cut < 1:
            raise ValueError("frequency cuts must satisfy 0 < low < mid < 1")


@dataclass
class FrequencyPriorResult:
    prior: np.ndarray
    raw_features: np.ndarray
    global_spectrum: np.ndarray
    region_masks: np.ndarray
    normalization_mean: np.ndarray
    normalization_std: np.ndarray
    normalization_state: str
    config: SlidingWindowFFTConfig
    source: str


def pixel_to_log_backscatter(image: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    intensity = np.asarray(image, dtype=np.float32) / np.float32(255.0)
    return np.float32(10.0) * np.log10(np.maximum(intensity, np.float32(eps)))


def save_frequency_prior(path: Path, result: FrequencyPriorResult) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    metadata = {
        "version": FREQUENCY_PRODUCT_VERSION,
        "source": result.source,
        "input_domain": "relative_log_backscatter_db",
        "frequency_channels": FREQUENCY_CHANNELS,
        "region_channels": REGION_CHANNELS,
        "orientation_definition": (
            "Fourier wave-vector orientation; spatial structures are orthogonal"
        ),
        "direction_definition": (
            "local directional power divided by horizontal+vertical+diagonal power"
        ),
        "normalization": {
            "state": result.normalization_state,
            "scope": "none",
            "formula": "(x - train_mean) / train_std",
        },
        "prior_shape": list(result.prior.shape),
        "config": asdict(result.config),
    }
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as handle:
        np.savez_compressed(
            handle,
            frequency_prior=result.prior.astype(np.float32),
            raw_frequency_features=result.raw_features.astype(np.float32),
            region_masks=result.region_masks.astype(np.uint8),
            normalization_mean=result.normalization_mean.astype(np.float32),
            normalization_std=result.normalization_std.astype(np.float32),
            channel_names=np.asarray(FREQUENCY_CHANNELS),
            region_names=np.asarray(REGION_CHANNELS),
            metadata_json=np.asarray(json.dumps(metadata, ensure_ascii=False)),
        )
    os.replace(temporary, path)


def grid_starts(length: int, window: int, stride: int) -> Sequence[int]:
    if length <= window:
        return (0,)
    starts = list(range(0, length - window + 1, stride))
    last = length - window
    if starts[-1] != last:
        starts.append(last)
    return tuple(starts)


class TorchSlidingWindowFFTExtractor:
    """PyTorch implementation that avoids long-running NumPy native loops."""

    def __init__(
        self,
        config: SlidingWindowFFTConfig,
        device: torch.device,
        patch_batch: int = 128,
    ):
        config.validate()
        if patch_batch <= 0:
            raise ValueError("patch_batch must be positive")
        self.config = config
        self.device = device
        self.patch_batch = int(patch_batch)
        size = config.window_size
        hann = torch.hann_window(size, periodic=False, dtype=torch.float32)
        self.analysis = torch.outer(hann, hann).to(device)
        self.splat = self.analysis.clamp_min(0.05)
        self.window_power = self.analysis.square().sum().clamp_min(1e-8)

        frequency = torch.fft.fftshift(torch.fft.fftfreq(size))
        grid_y, grid_x = torch.meshgrid(frequency, frequency, indexing="ij")
        radius = torch.sqrt(grid_x.square() + grid_y.square()) / (0.5 ** 2 + 0.5 ** 2) ** 0.5
        non_dc = radius > 0.5 / size
        low = non_dc & (radius < config.low_cut)
        mid = (radius >= config.low_cut) & (radius < config.mid_cut)
        high = radius >= config.mid_cut
        angle = torch.remainder(torch.atan2(grid_y, grid_x), torch.pi)
        half = torch.deg2rad(torch.tensor(config.direction_half_width_deg))
        directional = radius >= config.low_cut
        horizontal = directional & ((angle <= half) | (angle >= torch.pi - half))
        vertical = directional & ((angle - torch.pi / 2).abs() <= half)
        diagonal = directional & ~(horizontal | vertical)
        masks = (low, mid, high, horizontal, vertical, diagonal)
        self.weights = torch.stack(
            [mask.float() / mask.sum().clamp_min(1) for mask in masks]
        ).to(device)

    def _pad(self, image: torch.Tensor):
        height, width = image.shape
        bottom = max(0, self.config.window_size - height)
        right = max(0, self.config.window_size - width)
        if bottom or right:
            mode = (
                "reflect"
                if height > 1 and width > 1 and bottom < height and right < width
                else "replicate"
            )
            image = F.pad(image[None, None], (0, right, 0, bottom), mode=mode)[0, 0]
        return image, (height, width)

    @torch.no_grad()
    def extract(self, image: np.ndarray, regions: np.ndarray) -> FrequencyPriorResult:
        tensor = torch.as_tensor(image, dtype=torch.float32, device=self.device)
        if tensor.ndim != 2 or not bool(torch.isfinite(tensor).all()):
            raise ValueError("FFT input must be a finite two-dimensional image")
        tensor, original_shape = self._pad(tensor)
        size = self.config.window_size
        rows = grid_starts(tensor.shape[0], size, self.config.stride)
        columns = grid_starts(tensor.shape[1], size, self.config.stride)
        positions = [(top, left) for top in rows for left in columns]
        feature_chunks = []
        for start in range(0, len(positions), self.patch_batch):
            batch_positions = positions[start : start + self.patch_batch]
            patches = torch.stack(
                [tensor[t : t + size, l : l + size] for t, l in batch_positions]
            )
            if self.config.remove_patch_mean:
                patches = patches - patches.mean(dim=(-2, -1), keepdim=True)
            spectrum = torch.fft.fftshift(
                torch.fft.fft2(patches * self.analysis), dim=(-2, -1)
            )
            power = spectrum.abs().square() / self.window_power
            values = torch.einsum("nhw,chw->nc", power, self.weights)
            energy = torch.log1p(values[:, :3])
            direction = values[:, 3:]
            direction = direction / direction.sum(1, keepdim=True).clamp_min(1e-12)
            feature_chunks.append(torch.cat((energy, direction), dim=1))
        features = torch.cat(feature_chunks, dim=0)

        height, width = tensor.shape
        regular_rows = tuple(range(0, height - size + 1, self.config.stride))
        regular_columns = tuple(range(0, width - size + 1, self.config.stride))
        if rows == regular_rows and columns == regular_columns:
            feature_grid = features.transpose(0, 1).reshape(
                1, 6, len(rows), len(columns)
            )
            numerator = F.conv_transpose2d(
                feature_grid,
                self.splat[None, None].expand(6, 1, -1, -1),
                stride=self.config.stride,
                groups=6,
            )[0]
            denominator = F.conv_transpose2d(
                torch.ones(
                    (1, 1, len(rows), len(columns)), device=self.device
                ),
                self.splat[None, None],
                stride=self.config.stride,
            )[0, 0]
        else:
            numerator = torch.zeros((6, height, width), device=self.device)
            denominator = torch.zeros((height, width), device=self.device)
            for feature, (top, left) in zip(features, positions):
                numerator[:, top : top + size, left : left + size].add_(
                    feature[:, None, None] * self.splat
                )
                denominator[top : top + size, left : left + size].add_(self.splat)
        raw = numerator / denominator.clamp_min(1e-8)
        original_height, original_width = original_shape
        raw = raw[:, :original_height, :original_width]

        raw_numpy = raw.float().cpu().numpy()
        return FrequencyPriorResult(
            prior=raw_numpy.copy(),
            raw_features=raw_numpy,
            # The input pipeline consumes only the NPZ descriptor. Avoid a
            # second full-image FFT for a preview that is never written.
            global_spectrum=np.zeros(original_shape, dtype=np.uint8),
            region_masks=regions,
            normalization_mean=np.zeros(6, dtype=np.float32),
            normalization_std=np.ones(6, dtype=np.float32),
            normalization_state="raw_unstandardized",
            config=self.config,
            source="prior_sar_relative_db",
        )


def valid_existing_raw(path: Path) -> bool:
    try:
        with np.load(path, allow_pickle=False) as archive:
            raw = archive["raw_frequency_features"]
            names = tuple(str(value) for value in archive["channel_names"].tolist())
            return raw.ndim == 3 and raw.shape[0] == 6 and names == FREQUENCY_CHANNELS
    except Exception:
        return False


def frequency_files(roots: Sequence[Path]):
    files = []
    for root in roots:
        files.extend(sorted(root.glob("*.npz")))
    if not files:
        raise RuntimeError("No frequency-input NPZ files were found")
    return files


def fit_stats_torch(train_root: Path, output_path: Path):
    count = 0
    total = torch.zeros(6, dtype=torch.float64)
    total_square = torch.zeros(6, dtype=torch.float64)
    files = frequency_files((train_root,))
    for path in tqdm(files, desc="Fit train input statistics"):
        with np.load(path, allow_pickle=False) as archive:
            raw = torch.from_numpy(
                np.asarray(archive["raw_frequency_features"], dtype=np.float32)
            ).double()
        pixels = raw.shape[1] * raw.shape[2]
        total += raw.sum(dim=(1, 2))
        total_square += raw.square().sum(dim=(1, 2))
        count += pixels
    mean = total / count
    variance = (total_square / count - mean.square()).clamp_min(0)
    std = variance.sqrt().clamp_min(1e-8)
    payload = {
        "version": FREQUENCY_PRODUCT_VERSION,
        "method": "channel_wise_zscore",
        "fit_scope": "training_set_only",
        "channel_names": list(FREQUENCY_CHANNELS),
        "sample_files": len(files),
        "pixel_count_per_channel": count,
        "mean": mean.tolist(),
        "std": std.tolist(),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)
    return mean.float(), std.float()


def apply_stats_torch(roots: Sequence[Path], stats_path: Path, mean, std) -> int:
    files = frequency_files(roots)
    for path in tqdm(files, desc="Apply train input statistics"):
        with np.load(path, allow_pickle=False) as archive:
            arrays = {key: np.asarray(archive[key]) for key in archive.files}
        raw = torch.from_numpy(
            np.asarray(arrays["raw_frequency_features"], dtype=np.float32)
        )
        arrays["frequency_prior"] = (
            (raw - mean[:, None, None]) / std[:, None, None]
        ).numpy()
        metadata = json.loads(str(arrays["metadata_json"].item()))
        metadata["normalization"] = {
            "state": "train_set_standardized",
            "scope": "training_set",
            "formula": "(x - train_mean) / train_std",
            "statistics_file": stats_path.name,
        }
        arrays["normalization_mean"] = mean.numpy()
        arrays["normalization_std"] = std.numpy()
        arrays["metadata_json"] = np.asarray(json.dumps(metadata, ensure_ascii=False))
        temporary = path.with_name(path.name + ".tmp")
        with temporary.open("wb") as handle:
            np.savez_compressed(handle, **arrays)
        os.replace(temporary, path)
    return len(files)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract train-standardized frequency inputs from PriorSAR."
    )
    parser.add_argument("--dataset_root", required=True)
    parser.add_argument("--prior_name", default="scattering")
    parser.add_argument("--target_name", default="frequency_prior")
    parser.add_argument("--output_name", default="frequency_input")
    parser.add_argument("--stats_output", default=None)
    parser.add_argument("--fft_window", type=int, default=64)
    parser.add_argument("--fft_stride", type=int, default=16)
    parser.add_argument(
        "--device",
        default="cpu",
        help="PyTorch extraction device. Use cuda for faster preprocessing.",
    )
    parser.add_argument("--patch_batch", type=int, default=128)
    parser.add_argument(
        "--splits", nargs="+", default=("train", "val", "test")
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def index_files(root: Path, suffixes: Sequence[str], label: str) -> Dict[str, Path]:
    if not root.is_dir():
        raise NotADirectoryError(f"{label} directory does not exist: {root}")
    files = {
        path.stem: path
        for path in sorted(root.iterdir())
        if path.is_file() and path.suffix.lower() in suffixes
    }
    if not files:
        raise RuntimeError(f"No {label} files found in: {root}")
    return files


def read_gray(path: Path) -> np.ndarray:
    encoded = np.fromfile(str(path), dtype=np.uint8)
    image = cv2.imdecode(encoded, cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise RuntimeError(f"Could not decode PriorSAR image: {path}")
    return image


def load_regions(path: Path, image_shape) -> np.ndarray:
    with np.load(path, allow_pickle=False) as archive:
        if "region_masks" not in archive:
            raise KeyError(f"region_masks is missing from target: {path}")
        regions = np.asarray(archive["region_masks"], dtype=np.uint8)
    expected = (4, *image_shape)
    if regions.shape != expected:
        raise ValueError(
            f"Region-mask shape mismatch in {path}: {regions.shape}, expected {expected}"
        )
    return regions


def main() -> None:
    args = parse_args()
    root = Path(args.dataset_root).expanduser().resolve()
    prior_root = root / args.prior_name
    target_root = root / args.target_name
    output_root = root / args.output_name
    if output_root == target_root:
        raise ValueError("--output_name must differ from the RealSAR target directory")
    if "train" not in args.splits:
        raise ValueError("--splits must include train so input statistics can be fitted")

    config = SlidingWindowFFTConfig(
        window_size=args.fft_window,
        stride=args.fft_stride,
        normalization="none",
    )
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA extraction requested but torch.cuda.is_available() is false")
    extractor = TorchSlidingWindowFFTExtractor(config, device, args.patch_batch)
    print(
        "Frequency-input backend: PyTorch FFT + transposed-convolution overlap-add "
        f"(device={device}, patch_batch={args.patch_batch})",
        flush=True,
    )

    processed = 0
    skipped = 0
    for split in args.splits:
        images = index_files(prior_root / split, IMAGE_EXTENSIONS, f"PriorSAR/{split}")
        targets = index_files(target_root / split, (".npz",), f"frequency target/{split}")
        if set(images) != set(targets):
            missing_targets = sorted(set(images) - set(targets))
            missing_images = sorted(set(targets) - set(images))
            raise RuntimeError(
                f"Stem mismatch in {split}: missing targets={missing_targets[:8]}, "
                f"missing PriorSAR={missing_images[:8]}"
            )
        destination_root = output_root / split
        destination_root.mkdir(parents=True, exist_ok=True)
        for stem, image_path in tqdm(images.items(), desc=f"Extract {split} frequency input"):
            destination = destination_root / f"{stem}.npz"
            if destination.exists() and not args.overwrite and valid_existing_raw(destination):
                skipped += 1
                continue
            image = read_gray(image_path)
            regions = load_regions(targets[stem], image.shape)
            result = extractor.extract(
                pixel_to_log_backscatter(image),
                regions,
            )
            # Regions define spatial losses and must remain identical to the
            # RealSAR target product after all four modalities are paired.
            result.region_masks = regions
            save_frequency_prior(destination, result)
            processed += 1

    stats_path = (
        Path(args.stats_output).expanduser().resolve()
        if args.stats_output
        else root / "frequency_input_stats_train.json"
    )
    mean, std = fit_stats_torch(output_root / "train", stats_path)
    standardized = apply_stats_torch(
        tuple(output_root / split for split in args.splits), stats_path, mean, std
    )
    print("PriorSAR frequency-input preparation complete")
    print(f"  Extracted: {processed}")
    print(f"  Existing raw products reused: {skipped}")
    print(f"  Standardized products: {standardized}")
    print(f"  Output: {output_root}")
    print(f"  Train statistics: {stats_path}")
    print(f"  Extraction device: {device}")


if __name__ == "__main__":
    main()
