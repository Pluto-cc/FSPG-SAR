#!/usr/bin/env python3
"""Evaluate FSPG-SAR with the published SGP-Lite metric protocol.

The implementation follows the supplied manuscript-evaluation script:

* FID uses ``pytorch-fid`` Inception-v3 2048-D activations.
* SAR-FID uses the frozen self-supervised single-channel ResNet-18 encoder
  exported by ``SPG-Lite/SAR-FID_train.py`` and its 128-D pre-projector
  embedding.
* PSNR, grayscale SSIM and LPIPS are calculated on strictly matched pairs.

Current-project inference outputs are matched to RealSAR by case-insensitive
filename stem, so ``P0001.jpg`` correctly pairs with ``P0001.png``.  Names of
the legacy form ``source_2_target.png`` are supported only when no exact
RealSAR stem exists and the suffix identifies an existing target. Only matched
pairs enter either Frechet-distance calculation, and a manifest is saved for
auditability.
"""

from __future__ import annotations

import argparse
import csv
import inspect
import json
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from scipy import linalg
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms
from torchvision.transforms import InterpolationMode
from tqdm import tqdm


IMAGE_EXTENSIONS = frozenset((".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"))
Pair = Tuple[Path, Path]
BILINEAR = getattr(Image, "Resampling", Image).BILINEAR
PROTOCOL_VERSION = "SGP-Lite-SAR-FID-ResNet18-128D-v1"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--real_dir", "--real-dir", type=Path, required=True)
    parser.add_argument("--generated_dir", "--generated-dir", type=Path, required=True)
    parser.add_argument(
        "--sar_fid_checkpoint",
        "--sar-fid-checkpoint",
        "--sar_ckpt",
        type=Path,
        required=True,
        help="Frozen 128-D encoder exported by SPG-Lite/SAR-FID_train.py.",
    )
    parser.add_argument("--output_dir", "--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch_size", "--batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--fid_image_size", "--fid-image-size", type=int, default=299)
    parser.add_argument(
        "--sar_image_size",
        "--sar-image-size",
        type=int,
        default=None,
        help="Override SAR checkpoint metadata input_size (normally 224).",
    )
    parser.add_argument(
        "--lpips_net",
        "--lpips-net",
        choices=("alex", "vgg", "squeeze"),
        default="alex",
    )
    parser.add_argument(
        "--skip_lpips",
        "--skip-lpips",
        action="store_true",
        help="Skip LPIPS only when the lpips package is unavailable.",
    )
    parser.add_argument(
        "--allow_partial",
        "--allow-partial",
        action="store_true",
        help="Evaluate the matched intersection instead of requiring identical stem sets.",
    )
    parser.add_argument(
        "--strict_size",
        "--strict-size",
        action="store_true",
        help="Fail on spatial-size differences instead of resizing generated images.",
    )
    return parser.parse_args()


def list_images(directory: Path) -> List[Path]:
    if not directory.is_dir():
        raise NotADirectoryError(str(directory))
    images = sorted(
        path.resolve()
        for path in directory.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not images:
        raise RuntimeError(f"No images found in: {directory}")
    return images


def target_stem_from_output(path: Path, real_stems: Mapping[str, Path]) -> str:
    """Prefer an exact name; interpret legacy suffixes only for known targets.

    RSDD identifiers such as ``89_2_5`` contain the legacy delimiter as part
    of their actual sample ID, so splitting before checking exact names
    silently merges unrelated samples.
    """

    stem = path.stem.casefold()
    if stem in real_stems:
        return stem
    if "_2_" in stem:
        legacy_target = stem.split("_2_", 1)[1]
        if legacy_target in real_stems:
            return legacy_target
    return stem


def index_by_stem(paths: Sequence[Path], label: str) -> Dict[str, Path]:
    result: Dict[str, Path] = {}
    for path in paths:
        key = path.stem.casefold()
        if key in result:
            raise RuntimeError(
                f"Duplicate {label} stem '{path.stem}': {result[key]} and {path}"
            )
        result[key] = path
    return result


def build_pairs(real_dir: Path, generated_dir: Path, allow_partial: bool) -> List[Pair]:
    real = index_by_stem(list_images(real_dir), "RealSAR")
    generated_paths = list_images(generated_dir)
    generated: Dict[str, Path] = {}
    for path in generated_paths:
        key = target_stem_from_output(path, real)
        if key in generated:
            raise RuntimeError(
                f"Multiple generated images map to target stem '{key}': "
                f"{generated[key]} and {path}"
            )
        generated[key] = path

    missing_generated = sorted(set(real) - set(generated))
    extra_generated = sorted(set(generated) - set(real))
    if (missing_generated or extra_generated) and not allow_partial:
        raise RuntimeError(
            "RealSAR/generated stems differ. "
            f"Missing generated={missing_generated[:10]}, "
            f"extra generated={extra_generated[:10]}. "
            "Use --allow_partial only for an intentional partial evaluation."
        )
    if missing_generated:
        print(f"Warning: {len(missing_generated)} RealSAR images have no generated output")
    if extra_generated:
        print(f"Warning: {len(extra_generated)} generated images have no RealSAR target")

    common = sorted(set(real) & set(generated))
    if len(common) < 2:
        raise RuntimeError("At least two matched image pairs are required")
    return [(real[stem], generated[stem]) for stem in common]


def read_gray(path: Path, size: Optional[Tuple[int, int]] = None) -> np.ndarray:
    with Image.open(path) as source:
        image = source.convert("L")
        if size is not None and image.size != size:
            image = image.resize(size, BILINEAR)
        return np.asarray(image, dtype=np.float32) / 255.0


class PairedLPIPS:
    def __init__(self, device: torch.device, network: str) -> None:
        try:
            import lpips
        except ImportError as error:
            raise RuntimeError("LPIPS requires: pip install lpips") from error
        self.model = lpips.LPIPS(net=network).to(device).eval()
        self.device = device

    @torch.inference_mode()
    def __call__(self, real: np.ndarray, generated: np.ndarray) -> float:
        tensors = []
        for image in (real, generated):
            tensor = torch.from_numpy(image).float()[None, None]
            tensor = tensor.repeat(1, 3, 1, 1).mul(2.0).sub(1.0)
            tensors.append(tensor.to(self.device))
        return float(self.model(tensors[0], tensors[1]).item())


def paired_metrics(
    pairs: Sequence[Pair], strict_size: bool, lpips_metric: Optional[PairedLPIPS]
):
    rows = []
    for real_path, generated_path in tqdm(pairs, desc="PSNR/SSIM/LPIPS"):
        real = read_gray(real_path)
        generated = read_gray(generated_path)
        resized = generated.shape != real.shape
        if resized:
            if strict_size:
                raise ValueError(
                    f"Shape mismatch: real={real.shape}, generated={generated.shape}, "
                    f"pair=({real_path.name}, {generated_path.name})"
                )
            generated = read_gray(
                generated_path, size=(int(real.shape[1]), int(real.shape[0]))
            )
        row = {
            "stem": real_path.stem,
            "real": real_path.name,
            "generated": generated_path.name,
            "resized": int(resized),
            "psnr": float(peak_signal_noise_ratio(real, generated, data_range=1.0)),
            "ssim": float(structural_similarity(real, generated, data_range=1.0)),
        }
        if lpips_metric is not None:
            row["lpips"] = lpips_metric(real, generated)
        rows.append(row)

    summary = {}
    keys = ("psnr", "ssim", "lpips") if lpips_metric is not None else ("psnr", "ssim")
    for key in keys:
        values = np.asarray([row[key] for row in rows], dtype=np.float64)
        summary[key.upper()] = float(values.mean())
        summary[f"{key.upper()}_std"] = (
            float(values.std(ddof=1)) if len(values) > 1 else 0.0
        )
    return summary, rows


def frechet_distance(mu1, sigma1, mu2, sigma2, eps: float = 1e-6) -> float:
    diff = mu1 - mu2
    covariance_mean, _ = linalg.sqrtm(sigma1.dot(sigma2), disp=False)
    if not np.isfinite(covariance_mean).all():
        offset = np.eye(sigma1.shape[0], dtype=np.float64) * eps
        covariance_mean = linalg.sqrtm((sigma1 + offset).dot(sigma2 + offset))
    if np.iscomplexobj(covariance_mean):
        imaginary = np.diagonal(covariance_mean).imag
        if not np.allclose(imaginary, 0.0, atol=1e-3):
            raise ValueError("Frechet covariance product has a large imaginary component")
        covariance_mean = covariance_mean.real
    value = (
        diff.dot(diff)
        + np.trace(sigma1)
        + np.trace(sigma2)
        - 2.0 * np.trace(covariance_mean)
    )
    return float(max(value, 0.0))


def calculate_fid(
    pairs: Sequence[Pair],
    device: torch.device,
    batch_size: int,
    workers: int,
    image_size: int,
) -> float:
    try:
        from pytorch_fid.fid_score import calculate_activation_statistics
        from pytorch_fid.inception import InceptionV3
    except ImportError as error:
        raise RuntimeError("FID requires: pip install pytorch-fid") from error

    if image_size != 299:
        raise ValueError(
            "The SGP-Lite FID protocol uses pytorch-fid's native 299x299 "
            "Inception preprocessing; keep --fid_image_size 299."
        )
    dims = 2048
    model = InceptionV3([InceptionV3.BLOCK_INDEX_BY_DIM[dims]]).to(device).eval()
    parameters = inspect.signature(calculate_activation_statistics).parameters
    kwargs = {"batch_size": batch_size, "dims": dims, "num_workers": workers}
    if "device" in parameters:
        kwargs["device"] = str(device)
    elif "cuda" in parameters:
        kwargs["cuda"] = device.type == "cuda"
    else:
        raise RuntimeError(
            "Unsupported pytorch-fid API: activation statistics accepts neither "
            "device nor cuda"
        )
    real_paths = [str(real) for real, _ in pairs]
    generated_paths = [str(generated) for _, generated in pairs]
    mu_real, sigma_real = calculate_activation_statistics(
        real_paths, model, **kwargs
    )
    mu_generated, sigma_generated = calculate_activation_statistics(
        generated_paths, model, **kwargs
    )
    return frechet_distance(mu_real, sigma_real, mu_generated, sigma_generated)


class SARFIDEncoder(nn.Module):
    """Architecture used by SGP-Lite's frozen 128-D SAR-FID export."""

    def __init__(self, feature_dim: int = 128):
        super().__init__()
        try:
            backbone = models.resnet18(weights=None)
        except TypeError:  # torchvision < 0.13
            backbone = models.resnet18(pretrained=False)
        backbone.conv1 = nn.Conv2d(1, 64, 7, 2, 3, bias=False)
        backbone.fc = nn.Identity()
        self.backbone = backbone
        self.embedding = nn.Linear(512, feature_dim)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.embedding(self.backbone(images))


def extract_checkpoint_state(payload) -> Mapping[str, torch.Tensor]:
    if isinstance(payload, Mapping):
        for key in ("model_state", "model_state_dict", "state_dict", "model"):
            value = payload.get(key)
            if isinstance(value, Mapping):
                return value
        if payload and all(torch.is_tensor(value) for value in payload.values()):
            return payload
    raise TypeError("SAR-FID checkpoint does not contain a state dictionary")


def load_sar_fid_encoder(checkpoint_path: Path, device: torch.device):
    payload = torch.load(checkpoint_path, map_location="cpu")
    metadata = payload.get("metadata", {}) if isinstance(payload, Mapping) else {}
    feature_dim = int(metadata.get("feature_dim", 128))
    if feature_dim != 128:
        raise RuntimeError(
            f"SGP-Lite SAR-FID fixes the embedding at 128-D, found {feature_dim}-D"
        )
    raw_state = extract_checkpoint_state(payload)
    model = SARFIDEncoder(feature_dim)
    expected = set(model.state_dict())

    # Training checkpoints may additionally contain projector.*. SAR-FID uses
    # only backbone + embedding, i.e. the representation before projection.
    state = {}
    for raw_name, value in raw_state.items():
        if not torch.is_tensor(value):
            continue
        name = raw_name[7:] if raw_name.startswith("module.") else raw_name
        if name in expected:
            state[name] = value
    missing = sorted(expected - set(state))
    unexpected_shapes = sorted(
        name
        for name, value in state.items()
        if value.shape != model.state_dict()[name].shape
    )
    if missing or unexpected_shapes:
        raise RuntimeError(
            "Checkpoint is incompatible with SGP-Lite's single-channel "
            "ResNet-18 + 128-D embedding. "
            f"Missing={missing[:8]}, shape_mismatch={unexpected_shapes[:8]}"
        )
    model.load_state_dict(state, strict=True)
    model.to(device).eval()
    return model, metadata


class SARFeatureDataset(Dataset):
    def __init__(self, paths: Sequence[Path], image_size: int):
        self.paths = list(paths)
        self.transform = transforms.Compose(
            [
                transforms.Grayscale(num_output_channels=1),
                transforms.Resize(
                    (image_size, image_size),
                    interpolation=InterpolationMode.BILINEAR,
                ),
                transforms.ToTensor(),
                transforms.Normalize((0.5,), (0.5,)),
            ]
        )

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int) -> torch.Tensor:
        with Image.open(self.paths[index]) as image:
            return self.transform(image.convert("L"))


@torch.inference_mode()
def sar_activations(
    paths: Sequence[Path],
    model: nn.Module,
    image_size: int,
    batch_size: int,
    workers: int,
    device: torch.device,
) -> np.ndarray:
    loader = DataLoader(
        SARFeatureDataset(paths, image_size),
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        pin_memory=device.type == "cuda",
    )
    features = []
    for images in tqdm(loader, desc="SAR-FID features", leave=False):
        features.append(model(images.to(device, non_blocking=True)).cpu().numpy())
    return np.concatenate(features, axis=0).astype(np.float64)


def activation_statistics(features: np.ndarray):
    if len(features) < 2:
        raise ValueError("At least two feature vectors are required")
    return np.mean(features, axis=0), np.cov(features, rowvar=False)


def calculate_sar_fid(
    pairs: Sequence[Pair],
    checkpoint: Path,
    device: torch.device,
    image_size_override: Optional[int],
    batch_size: int,
    workers: int,
):
    model, metadata = load_sar_fid_encoder(checkpoint, device)
    image_size = int(
        image_size_override
        if image_size_override is not None
        else metadata.get("input_size", 224)
    )
    if image_size <= 0:
        raise ValueError(f"Invalid SAR-FID input size: {image_size}")
    real_features = sar_activations(
        [pair[0] for pair in pairs],
        model,
        image_size,
        batch_size,
        workers,
        device,
    )
    generated_features = sar_activations(
        [pair[1] for pair in pairs],
        model,
        image_size,
        batch_size,
        workers,
        device,
    )
    value = frechet_distance(
        *activation_statistics(real_features),
        *activation_statistics(generated_features),
    )
    return value, metadata, image_size


def write_csv(path: Path, rows: Sequence[Mapping[str, object]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    print(f"Metric protocol: {PROTOCOL_VERSION}", flush=True)
    if args.batch_size <= 0 or args.workers < 0:
        raise ValueError("batch size must be positive and workers non-negative")
    if args.fid_image_size <= 0 or (
        args.sar_image_size is not None and args.sar_image_size <= 0
    ):
        raise ValueError("image sizes must be positive")

    real_dir = args.real_dir.expanduser().resolve()
    generated_dir = args.generated_dir.expanduser().resolve()
    checkpoint = args.sar_fid_checkpoint.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(f"SAR-FID checkpoint does not exist: {checkpoint}")
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")

    pairs = build_pairs(real_dir, generated_dir, args.allow_partial)
    manifest = [
        {
            "stem": real.stem,
            "real": str(real),
            "generated": str(generated),
        }
        for real, generated in pairs
    ]
    write_csv(output_dir / "pair_manifest.csv", manifest)
    print(f"Matched pairs: {len(pairs)}")

    lpips_metric = None
    if not args.skip_lpips:
        lpips_metric = PairedLPIPS(device, args.lpips_net)
    pair_summary, pair_rows = paired_metrics(
        pairs, args.strict_size, lpips_metric
    )
    write_csv(output_dir / "paired_metrics.csv", pair_rows)

    print("Calculating FID...")
    fid = calculate_fid(
        pairs,
        device,
        args.batch_size,
        args.workers,
        args.fid_image_size,
    )
    print("Calculating SAR-FID...")
    sar_fid, sar_metadata, sar_image_size = calculate_sar_fid(
        pairs,
        checkpoint,
        device,
        args.sar_image_size,
        args.batch_size,
        args.workers,
    )

    summary = {
        "num_pairs": len(pairs),
        "FID": fid,
        "SAR-FID": sar_fid,
        "PSNR": pair_summary["PSNR"],
        "PSNR_std": pair_summary["PSNR_std"],
        "SSIM": pair_summary["SSIM"],
        "SSIM_std": pair_summary["SSIM_std"],
        **(
            {
                "LPIPS": pair_summary["LPIPS"],
                "LPIPS_std": pair_summary["LPIPS_std"],
            }
            if lpips_metric is not None
            else {}
        ),
        "FID_encoder": "pytorch-fid Inception-v3 2048-D",
        "FID_input_size": args.fid_image_size,
        "SAR-FID_encoder": (
            "SGP-Lite self-supervised single-channel ResNet-18 + "
            "128-D pre-projector embedding"
        ),
        "SAR-FID_feature_dim": 128,
        "SAR-FID_input_size": sar_image_size,
        "SAR-FID_checkpoint": str(checkpoint),
        "SAR-FID_checkpoint_metadata": sar_metadata,
        "LPIPS_network": args.lpips_net if lpips_metric is not None else None,
    }
    with (output_dir / "metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2, default=str)
    with (output_dir / "metrics.txt").open("w", encoding="utf-8") as handle:
        for key, value in summary.items():
            if key != "SAR-FID_checkpoint_metadata":
                handle.write(f"{key}: {value}\n")
    print(json.dumps(summary, ensure_ascii=False, indent=2, default=str))
    print(f"Evaluation complete: {output_dir}")


if __name__ == "__main__":
    main()
