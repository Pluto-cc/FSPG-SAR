#!/usr/bin/env python3

from __future__ import annotations

import argparse
from contextlib import nullcontext
import json
from pathlib import Path
from typing import Mapping, Optional

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

tqdm.monitor_interval = 0

from fspg_dataset import EXPECTED_FREQUENCY_CHANNELS, IMAGE_EXTENSIONS
from fspg_model import FSPGSAR
from fspg_modules import (
    FDTRB,
    FrequencyConditioner,
    LocalSpatialFrequencyModulator,
    SFFG,
)

@torch.no_grad()
def apply_frequency_ablation(model, mode: str) -> None:
    changed = []

    for name, module in model.named_modules():
        if mode in ("conditioner", "all") and isinstance(
            module, FrequencyConditioner
        ):
            print(
                f"[disable] {name}: conditioner "
                f"gain={module.gain.item():.8f}",
                flush=True,
            )
            module.gain.zero_()
            changed.append(name)

        if mode in ("sffg", "all") and isinstance(module, SFFG):
            print(
                f"[disable] {name}: "
                f"frequency_gain={module.frequency_gain.item():.8f}",
                flush=True,
            )
            module.frequency_gain.zero_()
            changed.append(name)

        if (
            mode in ("fdtrb", "all")
            and isinstance(module, FDTRB)
            and module.frequency_adapter is not None
        ):
            projection = module.frequency_adapter[1]
            print(
                f"[disable] {name}: "
                f"adapter_weight={projection.weight.abs().mean().item():.8f}",
                flush=True,
            )
            projection.weight.zero_()
            changed.append(name)

        if mode in ("all",) and isinstance(
            module, LocalSpatialFrequencyModulator
        ):
            print(
                f"[disable] {name}: local gain={module.gain.item():.8f}",
                flush=True,
            )
            module.gain.zero_()
            changed.append(name)

    local_count = sum(
        isinstance(module, LocalSpatialFrequencyModulator)
        for module in model.modules()
    )
    expected = {
        "conditioner": 1,
        "sffg": 3,
        "fdtrb": 3,
        "all": 7 + local_count,
    }[mode]
    print(
        f"Frequency ablation '{mode}': disabled {len(changed)} modules",
        flush=True,
    )
    if len(changed) != expected:
        raise RuntimeError(
            f"Frequency ablation '{mode}' expected {expected} modules, "
            f"but changed {len(changed)}: {changed}"
        )


@torch.no_grad()
def apply_spatial_ablation(
    model: FSPGSAR,
    disable_fdtrb_spatial: bool,
    disable_sffg_calibration: bool,
) -> None:

    fdtrb_changed = []
    sffg_changed = []
    for name, module in model.named_modules():
        if disable_fdtrb_spatial and isinstance(module, FDTRB):
            print(
                f"[disable] {name}: FDTRB direction_gain="
                f"{module.direction_gain.item():.8f}, texture_gain="
                f"{module.texture_gain.item():.8f}",
                flush=True,
            )
            module.direction_gain.zero_()
            module.texture_gain.zero_()
            fdtrb_changed.append(name)

        if disable_sffg_calibration and isinstance(module, SFFG):
            print(
                f"[disable] {name}: SFFG calibration_gain="
                f"{module.calibration_gain.item():.8f}",
                flush=True,
            )
            module.calibration_gain.zero_()
            sffg_changed.append(name)

    if disable_fdtrb_spatial:
        print(
            f"FDTRB spatial ablation: disabled {len(fdtrb_changed)} modules",
            flush=True,
        )
        if len(fdtrb_changed) != 4:
            raise RuntimeError(
                "FDTRB spatial ablation expected 4 modules, but changed "
                f"{len(fdtrb_changed)}: {fdtrb_changed}"
            )
    if disable_sffg_calibration:
        print(
            f"SFFG calibration ablation: disabled {len(sffg_changed)} modules",
            flush=True,
        )
        if len(sffg_changed) != 3:
            raise RuntimeError(
                "SFFG calibration ablation expected 3 modules, but changed "
                f"{len(sffg_changed)}: {sffg_changed}"
            )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Generate RealSAR using PriorSAR and frequency conditions extracted "
            "from user parameters (or legacy PriorSAR FFT inputs)."
        )
        )
    parser.add_argument(
        "--disable_frequency",
        choices=("none", "conditioner", "sffg", "fdtrb", "all"),
        default="none",
        help="Temporarily disable frequency injection paths during inference.",
        )
    parser.add_argument("--prior_dir", required=True)
    parser.add_argument(
        "--frequency_dir",
        required=True,
        help=(
            "Leakage-free frequency_input split derived from user physical "
            "parameters or PriorSAR; do not pass RealSAR targets."
        ),
    )
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument(
        "--output_component",
        choices=("final", "coarse", "residual"),
        default="final",
        help=(
            "Select the student output to save. Residual is displayed as a "
            "signed map with zero at gray level 128."
        ),
    )
    parser.add_argument(
        "--residual_visualization_gain",
        type=float,
        default=4.0,
        help="Display gain used only when --output_component residual is selected.",
    )
    parser.add_argument(
        "--disable_fdtrb_spatial",
        action="store_true",
        help="Set every FDTRB direction_gain and texture_gain to zero.",
    )
    parser.add_argument(
        "--disable_sffg_calibration",
        action="store_true",
        help="Set every SFFG calibration_gain to zero.",
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--decode_channels", type=int, default=None)
    parser.add_argument(
        "--tile_size",
        type=int,
        default=0,
        help="0 runs a padded full image; otherwise use square overlapping tiles.",
    )
    parser.add_argument("--tile_overlap", type=int, default=64)
    parser.add_argument(
        "--context_pad",
        type=int,
        default=32,
        help=(
            "Reflect-pad all four sides before inference and center-crop the "
            "prediction. Use 0 only for a boundary-artifact ablation."
        ),
    )
    parser.add_argument("--no_amp", action="store_true")
    parser.add_argument("--deterministic", action="store_true")
    parser.add_argument(
        "--disable_cudnn",
        action="store_true",
        help="Use PyTorch CUDA convolution fallbacks on servers with cuDNN segfaults.",
    )
    parser.add_argument("--allow_unstandardized_frequency", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--stem",
        default=None,
        help="Run one exact filename stem, without an extension.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Process only the first N paired samples; 0 processes all samples.",
    )
    return parser.parse_args()


def index_files(root: Path, extensions, label: str):
    if not root.is_dir():
        raise NotADirectoryError(f"{label} directory does not exist: {root}")
    result = {}
    for path in sorted(root.iterdir()):
        if path.is_file() and path.suffix.lower() in extensions:
            if path.stem in result:
                raise RuntimeError(f"Duplicate {label} stem: {path.stem}")
            result[path.stem] = path
    if not result:
        raise RuntimeError(f"No {label} files found in: {root}")
    return result


def read_gray(path: Path) -> np.ndarray:
    image = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise RuntimeError(f"Could not decode PriorSAR image: {path}")
    return image


def read_frequency(path: Path, require_standardized: bool) -> np.ndarray:
    with np.load(path, allow_pickle=False) as archive:
        if "frequency_prior" not in archive:
            raise KeyError(f"frequency_prior is missing from: {path}")
        frequency = np.asarray(archive["frequency_prior"], dtype=np.float32)
        names = tuple(str(value) for value in archive["channel_names"].tolist())
        metadata = json.loads(str(archive["metadata_json"].item()))
    if frequency.ndim != 3 or frequency.shape[0] != 6:
        raise ValueError(f"Invalid frequency shape {frequency.shape}: {path}")
    if names != EXPECTED_FREQUENCY_CHANNELS:
        raise ValueError(f"Unexpected frequency channels in {path}: {names}")
    if not np.all(np.isfinite(frequency)):
        raise ValueError(f"Frequency prior contains NaN/Inf: {path}")
    state = metadata.get("normalization", {}).get("state")
    if require_standardized and state != "train_set_standardized":
        raise ValueError(
            f"{path} is '{state}', expected train_set_standardized. "
            "Apply statistics fitted only on frequency_input/train."
        )
    source = str(metadata.get("source", ""))
    if source not in {
        "prior_sar_relative_db",
        "generated_priorsar_relative_db_ablation",
        "physics_parameter_spectral_prior",
    }:
        raise ValueError(
            f"{path} has source={source!r}. Inference requires a leakage-free "
            "frequency_input derived from PriorSAR or user physical parameters; "
            "passing RealSAR-derived frequency_prior would leak the target."
        )
    return frequency


def extract_state_dict(payload):
    if isinstance(payload, Mapping):
        for key in ("model_state", "model_state_dict", "state_dict", "model"):
            if isinstance(payload.get(key), Mapping):
                return payload[key]
    if isinstance(payload, Mapping) and payload and all(
        torch.is_tensor(value) for value in payload.values()
    ):
        return payload
    raise TypeError("Checkpoint does not contain an FSPG-SAR state dictionary")


def clean_state_dict(state):
    return {
        (name[7:] if name.startswith("module.") else name): value
        for name, value in state.items()
    }


def checkpoint_model_options(payload, decode_override: Optional[int]):
    saved = payload.get("args", {}) if isinstance(payload, Mapping) else {}
    decode_channels = decode_override or int(saved.get("decode_channels", 64))
    use_lsm = bool(saved.get("use_lsm", False))
    state = clean_state_dict(extract_state_dict(payload))
    use_frequency_head = any(
        name.startswith("decoder.frequency_head.") for name in state
    )
    use_ship_attention = bool(saved.get("use_ship_attention", False)) or any(
        name.startswith("ship_attention.") for name in state
    )
    architecture_version = str(saved.get("architecture_version", "legacy"))
    if any(name.startswith("decoder.local_mod1.") for name in state):
        architecture_version = "local_v3"
    elif any(name.startswith("decoder.local_mod") for name in state):
        architecture_version = "local_v2"
    return (
        decode_channels,
        use_lsm,
        use_frequency_head,
        use_ship_attention,
        architecture_version,
    )


def checkpoint_refinement_version(payload):
    state = clean_state_dict(extract_state_dict(payload))
    has_base_detail = any(
        name.startswith("refine_layers.") and
        (".base_branch." in name or ".detail_branch." in name)
        for name in state
    )
    has_legacy = any(
        name.startswith(("refine_layers.0.conv.", "refine_layers.1.conv."))
        for name in state
    )
    if has_base_detail and has_legacy:
        raise ValueError("Checkpoint mixes legacy and base_detail refinement tensors")
    return "base_detail" if has_base_detail else "legacy"


def pad_inputs(prior: torch.Tensor, frequency: torch.Tensor, target_h: int, target_w: int):
    height, width = prior.shape[-2:]
    bottom, right = target_h - height, target_w - width
    if bottom < 0 or right < 0:
        raise ValueError("Padding target is smaller than input")
    if bottom or right:
        mode = "reflect" if height > 1 and width > 1 and bottom < height and right < width else "replicate"
        prior = F.pad(prior, (0, right, 0, bottom), mode=mode)
        frequency = F.pad(frequency, (0, right, 0, bottom), mode=mode)
    return prior, frequency


def context_pad_inputs(
    prior: torch.Tensor, frequency: torch.Tensor, context_pad: int
):
    if context_pad < 0:
        raise ValueError("--context_pad must be non-negative")
    if context_pad == 0:
        return prior, frequency
    height, width = prior.shape[-2:]
    mode = (
        "reflect"
        if height > context_pad and width > context_pad
        else "replicate"
    )
    padding = (context_pad, context_pad, context_pad, context_pad)
    return F.pad(prior, padding, mode=mode), F.pad(frequency, padding, mode=mode)


def starts(length: int, tile: int, stride: int):
    if length <= tile:
        return (0,)
    values = list(range(0, length - tile + 1, stride))
    if values[-1] != length - tile:
        values.append(length - tile)
    return tuple(values)


def infer_tensor(
    model: FSPGSAR,
    prior: torch.Tensor,
    frequency: torch.Tensor,
    tile_size: int,
    overlap: int,
    amp: bool,
    context_pad: int,
    output_component: str,
) -> torch.Tensor:
    original_h, original_w = prior.shape[-2:]
    prior, frequency = context_pad_inputs(prior, frequency, context_pad)
    context_h, context_w = prior.shape[-2:]
    if tile_size <= 0:
        target_h = (context_h + 31) // 32 * 32
        target_w = (context_w + 31) // 32 * 32
        prior, frequency = pad_inputs(prior, frequency, target_h, target_w)
        context = (
            torch.amp.autocast("cuda", enabled=amp)
            if prior.is_cuda
            else nullcontext()
        )
        with context:
            details = model(prior, frequency, return_details=True)
            output = details[output_component]
        return output[
            ...,
            context_pad : context_pad + original_h,
            context_pad : context_pad + original_w,
        ]

    if tile_size < 64 or tile_size % 32:
        raise ValueError("--tile_size must be 0 or a multiple of 32 no smaller than 64")
    if overlap < 0 or overlap >= tile_size:
        raise ValueError("--tile_overlap must satisfy 0 <= overlap < tile_size")
    stride = tile_size - overlap
    target_h = max(tile_size, context_h)
    target_w = max(tile_size, context_w)
    prior, frequency = pad_inputs(prior, frequency, target_h, target_w)
    row_starts = starts(target_h, tile_size, stride)
    col_starts = starts(target_w, tile_size, stride)
    window_1d = torch.hann_window(
        tile_size, periodic=False, dtype=prior.dtype, device=prior.device
    ).clamp_min(0.05)
    window = torch.outer(window_1d, window_1d)[None, None]
    accumulator = torch.zeros_like(prior)
    weight_sum = torch.zeros_like(prior)
    for top in row_starts:
        for left in col_starts:
            prior_tile = prior[..., top : top + tile_size, left : left + tile_size]
            frequency_tile = frequency[..., top : top + tile_size, left : left + tile_size]
            context = (
                torch.amp.autocast("cuda", enabled=amp)
                if prior.is_cuda
                else nullcontext()
            )
            with context:
                details = model(prior_tile, frequency_tile, return_details=True)
                prediction = details[output_component]
            accumulator[..., top : top + tile_size, left : left + tile_size] += prediction * window
            weight_sum[..., top : top + tile_size, left : left + tile_size] += window
    output = accumulator / weight_sum.clamp_min(1e-8)
    return output[
        ...,
        context_pad : context_pad + original_h,
        context_pad : context_pad + original_w,
    ]


def write_png(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode(".png", image)
    if not ok:
        raise RuntimeError(f"Could not encode output image: {path}")
    encoded.tofile(str(path))


def main() -> None:
    args = parse_args()
    if args.limit < 0 or args.context_pad < 0:
        raise ValueError("--limit and --context_pad must be non-negative")
    if args.deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    if args.disable_cudnn:
        torch.backends.cudnn.enabled = False
        torch.backends.cudnn.benchmark = False
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but torch.cuda.is_available() is false")
    prior_files = index_files(
        Path(args.prior_dir).expanduser().resolve(), IMAGE_EXTENSIONS, "PriorSAR"
    )
    frequency_files = index_files(
        Path(args.frequency_dir).expanduser().resolve(), {".npz"}, "frequency-input"
    )
    if set(prior_files) != set(frequency_files):
        missing_frequency = sorted(set(prior_files) - set(frequency_files))
        missing_prior = sorted(set(frequency_files) - set(prior_files))
        raise RuntimeError(
            "PriorSAR/frequency stem mismatch. "
            f"Missing frequency={missing_frequency[:8]}, missing PriorSAR={missing_prior[:8]}"
        )

    checkpoint_path = Path(args.checkpoint).expanduser().resolve()
    payload = torch.load(str(checkpoint_path), map_location="cpu")
    (
        decode_channels,
        use_lsm,
        use_frequency_head,
        use_ship_attention,
        architecture_version,
    ) = checkpoint_model_options(payload, args.decode_channels)
    profile = payload.get("args", {}).get("ablation_profile", "full") if isinstance(payload, Mapping) else "full"
    if profile == "spatial_baseline":
        if args.disable_frequency != "none" or args.disable_fdtrb_spatial or args.disable_sffg_calibration:
            raise ValueError("Spatial baseline already omits those modules; do not add full-model diagnostic switches")
        from fspg_ablation_spatial import SpatialBaseline
        model = SpatialBaseline(decode_channels=decode_channels, use_lsm=use_lsm)
        print("Loading Spatial Baseline checkpoint (no LFPE/M/A/RLH).", flush=True)
    elif profile == "baseline_lfpe_m":
        if args.disable_frequency != "none" or args.disable_fdtrb_spatial or args.disable_sffg_calibration:
            raise ValueError("Use the trained LFPE+M profile without full-model diagnostic switches")
        from fspg_ablation_lfpe_m import LFPEMBaseline
        model = LFPEMBaseline(decode_channels=decode_channels, use_lsm=use_lsm,
                             architecture_version=architecture_version)
        print("Loading Baseline + LFPE + M checkpoint (no A/RLH/frequency head/KD).", flush=True)
    elif profile == "full":
        model = FSPGSAR(
            decode_channels=decode_channels,
            pretrained_backbone=False,
            use_lsm=use_lsm,
            use_frequency_head=use_frequency_head,
            use_ship_attention=use_ship_attention,
            architecture_version=architecture_version,
            refinement_version=checkpoint_refinement_version(payload),
        )
    else:
        raise ValueError(f"Unknown checkpoint ablation profile: {profile!r}")
    model.load_state_dict(clean_state_dict(extract_state_dict(payload)), strict=True)
    print(
        f"Requested frequency ablation: {args.disable_frequency}",
        flush=True,
    )
    if args.disable_frequency != "none":
        apply_frequency_ablation(model, args.disable_frequency)
    apply_spatial_ablation(
        model,
        disable_fdtrb_spatial=args.disable_fdtrb_spatial,
        disable_sffg_calibration=args.disable_sffg_calibration,
    )
    model.to(device).eval()
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    amp = device.type == "cuda" and not args.no_amp

    stems = sorted(prior_files)
    if args.stem is not None:
        if args.stem not in prior_files:
            raise KeyError(f"Requested --stem is not present in the input split: {args.stem}")
        stems = [args.stem]
    elif args.limit:
        stems = stems[: args.limit]
    print(
        f"FSPG-SAR inference: {len(stems)} images, device={device}, "
        f"tile_size={args.tile_size or 'full'}, context_pad={args.context_pad}, "
        f"cuDNN_enabled={torch.backends.cudnn.enabled}"
    )
    with torch.inference_mode():
        for stem in tqdm(stems, desc="FSPG-SAR inference"):
            destination = output_dir / f"{stem}.png"
            if destination.exists() and not args.overwrite:
                continue
            image = read_gray(prior_files[stem])
            frequency = read_frequency(
                frequency_files[stem],
                require_standardized=not args.allow_unstandardized_frequency,
            )
            if image.shape != tuple(frequency.shape[-2:]):
                raise ValueError(
                    f"Spatial mismatch for {stem}: PriorSAR={image.shape}, "
                    f"frequency={frequency.shape[-2:]}"
                )
            prior_tensor = torch.from_numpy(image.astype(np.float32))[None, None]
            prior_tensor = (prior_tensor / 127.5 - 1.0).to(device)
            frequency_tensor = torch.from_numpy(
                np.ascontiguousarray(frequency)
            )[None].to(device)
            prediction = infer_tensor(
                model,
                prior_tensor,
                frequency_tensor,
                args.tile_size,
                args.tile_overlap,
                amp,
                args.context_pad,
                args.output_component,
            )
            result = prediction[0, 0].float().cpu().numpy()
            if args.output_component == "residual":
                result = result * args.residual_visualization_gain
            result = np.rint(np.clip((result + 1.0) * 127.5, 0, 255)).astype(np.uint8)
            write_png(destination, result)
    print(f"Inference complete: {output_dir}")


if __name__ == "__main__":
    main()
