#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Dict, Iterable, Tuple

import numpy as np

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(values, **kwargs):
        del kwargs
        return values


SPLITS = ("train", "val", "test")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
EXPECTED_CHANNELS = (
    "energy_low",
    "energy_mid",
    "energy_high",
    "direction_horizontal_ratio",
    "direction_vertical_ratio",
    "direction_diagonal_ratio",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Check that all train/val/test frequency priors use one training-set "
            "standardization and are paired with PriorSAR and RealSAR by stem."
        )
    )
    parser.add_argument("--dataset_root", required=True)
    parser.add_argument(
        "--stats",
        default=None,
        help="Training statistics JSON; default: DATASET_ROOT/frequency_stats_train.json.",
    )
    parser.add_argument(
        "--prior_name",
        choices=("scattering", "priorSAR"),
        default=None,
        help="Select PriorSAR folder when both names exist.",
    )
    parser.add_argument(
        "--metadata_only",
        action="store_true",
        help="Skip numerical verification of frequency_prior=(raw-mean)/std.",
    )
    parser.add_argument("--atol", type=float, default=2e-5)
    parser.add_argument("--rtol", type=float, default=2e-5)
    parser.add_argument(
        "--max_errors",
        type=int,
        default=20,
        help="Stop after this many errors; default: 20.",
    )
    return parser.parse_args()


def load_stats(path: Path) -> Tuple[np.ndarray, np.ndarray]:
    if not path.is_file():
        raise FileNotFoundError(f"Training-set statistics JSON does not exist: {path}")
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if payload.get("fit_scope") != "training_set_only":
        raise ValueError(
            f"Statistics fit_scope is {payload.get('fit_scope')!r}, expected 'training_set_only'"
        )
    names = tuple(str(value) for value in payload.get("channel_names", ()))
    if names != EXPECTED_CHANNELS:
        raise ValueError(f"Statistics channel order is invalid: {names}")
    mean = np.asarray(payload.get("mean"), dtype=np.float32)
    std = np.asarray(payload.get("std"), dtype=np.float32)
    if mean.shape != (6,) or std.shape != (6,):
        raise ValueError(f"Statistics mean/std must each have shape (6,), got {mean.shape}/{std.shape}")
    if not np.all(np.isfinite(mean)) or not np.all(np.isfinite(std)) or np.any(std <= 0):
        raise ValueError("Statistics contain NaN/Inf or non-positive standard deviations")
    return mean, std


def detect_prior_root(dataset_root: Path, explicit: str) -> Path:
    if explicit:
        result = dataset_root / explicit
        if not result.is_dir():
            raise NotADirectoryError(f"PriorSAR root does not exist: {result}")
        return result
    candidates = [dataset_root / "scattering", dataset_root / "priorSAR"]
    existing = [path for path in candidates if path.is_dir()]
    if len(existing) != 1:
        raise RuntimeError(
            "Expected exactly one scattering/priorSAR directory; use --prior_name to select one."
        )
    return existing[0]


def stems(root: Path, extensions: Iterable[str]) -> set:
    return {
        path.stem
        for path in root.iterdir()
        if path.is_file() and path.suffix.lower() in extensions
    }


def validate_npz(
    path: Path,
    expected_mean: np.ndarray,
    expected_std: np.ndarray,
    numerical: bool,
    atol: float,
    rtol: float,
) -> None:
    with np.load(path, allow_pickle=False) as archive:
        required = {
            "frequency_prior",
            "raw_frequency_features",
            "normalization_mean",
            "normalization_std",
            "channel_names",
            "metadata_json",
        }
        missing = sorted(required - set(archive.files))
        if missing:
            raise KeyError(f"missing keys: {', '.join(missing)}")
        names = tuple(str(value) for value in archive["channel_names"].tolist())
        if names != EXPECTED_CHANNELS:
            raise ValueError(f"wrong channel order: {names}")
        metadata = json.loads(str(archive["metadata_json"].item()))
        normalization = metadata.get("normalization", {})
        if normalization.get("state") != "train_set_standardized":
            raise ValueError(
                f"normalization.state={normalization.get('state')!r}, expected 'train_set_standardized'"
            )
        if normalization.get("scope") != "training_set":
            raise ValueError(
                f"normalization.scope={normalization.get('scope')!r}, expected 'training_set'"
            )
        stored_mean = np.asarray(archive["normalization_mean"], dtype=np.float32)
        stored_std = np.asarray(archive["normalization_std"], dtype=np.float32)
        if not np.allclose(stored_mean, expected_mean, rtol=0, atol=1e-7):
            raise ValueError("stored normalization_mean differs from training statistics")
        if not np.allclose(stored_std, expected_std, rtol=0, atol=1e-7):
            raise ValueError("stored normalization_std differs from training statistics")

        frequency = np.asarray(archive["frequency_prior"], dtype=np.float32)
        if frequency.ndim != 3 or frequency.shape[0] != 6:
            raise ValueError(f"frequency_prior has invalid shape {frequency.shape}")
        if not np.all(np.isfinite(frequency)):
            raise ValueError("frequency_prior contains NaN/Inf")
        if numerical:
            raw = np.asarray(archive["raw_frequency_features"], dtype=np.float32)
            if raw.shape != frequency.shape:
                raise ValueError(
                    f"raw/frequency shape mismatch: {raw.shape} versus {frequency.shape}"
                )
            expected = (raw - expected_mean[:, None, None]) / expected_std[:, None, None]
            if not np.allclose(frequency, expected, rtol=rtol, atol=atol):
                max_difference = float(np.max(np.abs(frequency - expected)))
                raise ValueError(
                    "frequency_prior does not equal (raw-mean)/std; "
                    f"maximum absolute difference={max_difference:.6g}"
                )


def main() -> None:
    args = parse_args()
    if args.max_errors <= 0:
        raise ValueError("--max_errors must be positive")
    dataset_root = Path(args.dataset_root).expanduser().resolve()
    if not dataset_root.is_dir():
        raise NotADirectoryError(f"Dataset root does not exist: {dataset_root}")
    stats_path = (
        Path(args.stats).expanduser().resolve()
        if args.stats
        else dataset_root / "frequency_stats_train.json"
    )
    expected_mean, expected_std = load_stats(stats_path)
    prior_root = detect_prior_root(dataset_root, args.prior_name)
    real_root = dataset_root / "realSAR"
    frequency_root = dataset_root / "frequency_prior"

    errors = []
    split_counts: Dict[str, int] = {}
    for split in SPLITS:
        prior_dir = prior_root / split
        real_dir = real_root / split
        frequency_dir = frequency_root / split
        for label, directory in (
            ("PriorSAR", prior_dir),
            ("RealSAR", real_dir),
            ("frequency prior", frequency_dir),
        ):
            if not directory.is_dir():
                errors.append(f"{split}: missing {label} directory: {directory}")
        if errors:
            break

        prior_stems = stems(prior_dir, IMAGE_EXTENSIONS)
        real_stems = stems(real_dir, IMAGE_EXTENSIONS)
        frequency_stems = stems(frequency_dir, {".npz"})
        split_counts[split] = len(frequency_stems)
        if not frequency_stems:
            errors.append(f"{split}: no frequency-prior NPZ files")
            continue
        if not (prior_stems == real_stems == frequency_stems):
            errors.append(
                f"{split}: three-modality stem mismatch "
                f"(PriorSAR={len(prior_stems)}, RealSAR={len(real_stems)}, "
                f"frequency={len(frequency_stems)})"
            )
            continue

        files = [frequency_dir / f"{stem}.npz" for stem in sorted(frequency_stems)]
        for path in tqdm(files, desc=f"Check {split} frequency priors"):
            try:
                validate_npz(
                    path,
                    expected_mean,
                    expected_std,
                    numerical=not args.metadata_only,
                    atol=args.atol,
                    rtol=args.rtol,
                )
            except Exception as error:
                errors.append(f"{split}/{path.name}: {error}")
                if len(errors) >= args.max_errors:
                    break
        if len(errors) >= args.max_errors:
            break

    print("\nFSPG-SAR frequency-data preflight")
    print(f"  Dataset:   {dataset_root}")
    print(f"  Statistics:{stats_path}")
    print(f"  Mean:      {expected_mean.tolist()}")
    print(f"  Std:       {expected_std.tolist()}")
    print(f"  Counts:    {split_counts}")
    print(f"  Numerical: {'skipped' if args.metadata_only else 'checked for every NPZ'}")
    if errors:
        print(f"\nFAILED: {len(errors)} error(s) found")
        for error in errors:
            print(f"  - {error}")
        print("\nConclusion: the dataset is NOT ready for formal training.")
        sys.exit(1)
    print("\nPASSED: all splits use the same training-set standardization.")
    print("Conclusion: the frequency data is ready for formal FSPG-SAR training.")


if __name__ == "__main__":
    main()
