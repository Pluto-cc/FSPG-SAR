#!/usr/bin/env python3
"""Train FSPG-SAR on one synchronously split SAR dataset."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import inspect
import json
import math
import os
from pathlib import Path
import random
from typing import Dict, Mapping, Optional

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

tqdm.monitor_interval = 0

from fspg_dataset import FSPGDataset
from fspg_loss_v2 import FSPGLoss, forward_sgpmamba_teacher
from fspg_model import FSPGSAR
from fspg_teacher import load_sgpmamba_teacher


CHECKPOINT_FORMAT = "FSPG-SAR-v5-local-spatial-frequency"


LOSS_ARGUMENTS = (
    "lambda_l1",
    "lambda_ssim",
    "lambda_perceptual",
    "lambda_histogram",
    "lambda_auxiliary",
    "lambda_frequency_head",
    "lambda_frequency_consistency",
    "lambda_texture",
    "lambda_sea_speckle",
    "lambda_ship_core",
    "lambda_ship_ring",
    "ship_core_radius",
    "ship_ring_radius",
    "lambda_kd_output",
    "lambda_kd_feature",
    "lambda_kd_refinement",
)


LOSS_PRESETS = {
    # Exact weights used by the original SPG-Lite + SGPMamba distillation
    # training.  All newly introduced frequency/region objectives are off.
    "spglite": {
        "lambda_l1": 5.0,
        "lambda_ssim": 15.0,
        "lambda_perceptual": 2.0,
        "lambda_histogram": 1.0,
        "lambda_auxiliary": 1.0,
        "lambda_frequency_head": 0.0,
        "lambda_frequency_consistency": 0.0,
        "lambda_texture": 0.0,
        "lambda_sea_speckle": 0.0,
        "lambda_ship_core": 0.0,
        "lambda_ship_ring": 0.0,
        "lambda_kd_output": 1.0,
        "lambda_kd_feature": 0.5,
        "lambda_kd_refinement": 0.5,
    },
    # The complete SPG-Lite objective remains the anchor.  Only the two weak
    # frequency objectives are enabled initially; region terms are later
    # one-at-a-time ablations rather than hidden defaults.
    "fspg": {
        "lambda_l1": 5.0,
        "lambda_ssim": 15.0,
        "lambda_perceptual": 2.0,
        "lambda_histogram": 1.0,
        "lambda_auxiliary": 1.0,
        # V2 starts with weak local descriptor supervision.  Global output-FFT
        # matching remains off because it previously encouraged prior-shaped
        # waves rather than controllable local texture.
        "lambda_frequency_head": 0.02,
        "lambda_frequency_consistency": 0.0,
        "lambda_texture": 0.0,
        "lambda_sea_speckle": 0.0,
        "lambda_ship_core": 0.0,
        "lambda_ship_ring": 0.0,
        "lambda_kd_output": 1.0,
        "lambda_kd_feature": 0.5,
        "lambda_kd_refinement": 0.5,
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Train the independent FSPG-SAR implementation. DATASET_ROOT must "
            "contain PriorSAR, PriorSAR-derived frequency input, RealSAR-derived "
            "frequency targets and RealSAR splits."
        )
    )
    parser.add_argument("--dataset_root", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--prior_name", default=None, choices=("scattering", "priorSAR"))
    parser.add_argument("--frequency_input_name", default="frequency_input")
    parser.add_argument("--frequency_target_name", default="frequency_prior")
    parser.add_argument(
        "--frequency_stats",
        default=None,
        help="Train-split statistics for the RealSAR-derived frequency target.",
    )
    parser.add_argument("--allow_unstandardized_frequency", action="store_true")

    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--val_batch_size", type=int, default=1)
    parser.add_argument("--crop_size", type=int, default=256)
    parser.add_argument(
        "--val_resize",
        type=int,
        default=None,
        help="Optional square validation resize. By default validation uses full padded images.",
    )
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--learning_rate", type=float, default=2e-4)
    parser.add_argument(
        "--frequency_learning_rate",
        type=float,
        default=None,
        help=(
            "Learning rate for FSPG-only frequency/addition parameters. "
            "Defaults to --learning_rate."
        ),
    )
    parser.add_argument(
        "--gate_learning_rate",
        type=float,
        default=None,
        help=(
            "Learning rate for scalar frequency/calibration/direction/texture "
            "gates. Defaults to --frequency_learning_rate and always uses zero "
            "weight decay."
        ),
    )
    parser.add_argument(
        "--optimization_stage",
        choices=(
            "joint",
            "frequency_only",
            "frequency_guided",
            "local_frequency_only",
        ),
        default="joint",
        help=(
            "joint trains the whole model (optionally with differential learning "
            "rates); frequency_only freezes the inherited SPG-Lite spatial path "
            "and trains all FSPG-specific branches; frequency_guided additionally "
            "keeps the harmful SFFG calibration branch at an exact frozen zero "
            "while training LFPE, direct frequency conditioning and FDTRB; "
            "local_frequency_only freezes the complete C2 path and trains only "
            "LFPE plus the two V2 local frequency modulators."
        ),
    )
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--min_learning_rate", type=float, default=1e-6)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--no_amp", action="store_true")
    parser.add_argument("--deterministic", action="store_true")
    parser.add_argument(
        "--freeze_inherited_bn", action="store_true",
        help="Keep inherited SPG-Lite BatchNorm running statistics fixed; affine parameters remain trainable.",
    )
    parser.add_argument(
        "--validate_before_training", action="store_true",
        help="Validate epoch 0 and include its weights as candidates for best.pth and best_psnr.pth.",
    )
    parser.add_argument(
        "--disable_cudnn",
        action="store_true",
        help=(
            "Disable cuDNN and use PyTorch CUDA convolution fallbacks. This is "
            "slower but avoids native cuDNN segfaults on affected servers."
        ),
    )

    parser.add_argument("--decode_channels", type=int, default=64)
    parser.add_argument(
        "--architecture_version",
        choices=("legacy", "local_v2"),
        default="local_v2",
        help=(
            "local_v2 preserves the C2 spatial path and injects frequency "
            "conditions through two zero-start spatially aligned modulators."
        ),
    )
    parser.add_argument("--use_lsm", action="store_true")
    parser.add_argument(
        "--use_ship_attention",
        action="store_true",
        help=(
            "Enable the optional ship-attention path used by some SPG-Lite "
            "checkpoints. It is detected and enabled automatically on warm start."
        ),
    )
    parser.add_argument("--no_frequency_head", action="store_true")
    parser.add_argument(
        "--frequency_mode",
        choices=("disabled", "enabled"),
        default="enabled",
        help=(
            "disabled freezes every FSPG-only path at an identity for the E1 "
            "SPG-Lite-equivalence experiment; enabled trains the frequency paths."
        ),
    )
    parser.add_argument("--backbone_weights", default=None)
    parser.add_argument(
        "--spglite_checkpoint",
        default=None,
        help="Optional warm start; only name/shape-compatible SPG-Lite tensors are loaded.",
    )
    parser.add_argument("--resume", default=None)
    parser.add_argument(
        "--finetune_checkpoint",
        default=None,
        help=(
            "Load only student model weights and start a fresh optimizer/schedule. "
            "Use this when transferring weights between different loss protocols."
        ),
    )

    parser.add_argument("--teacher_checkpoint", default=None)
    parser.add_argument("--teacher_source_dir", default=None)
    parser.add_argument("--teacher_decode_channels", type=int, default=64)

    parser.add_argument(
        "--loss_protocol",
        choices=("spglite", "fspg"),
        default="spglite",
        help=(
            "spglite exactly preserves the original reconstruction/KD objective; "
            "fspg adds weak frequency terms while retaining that complete base."
        ),
    )
    parser.add_argument("--fft_window", type=int, default=64)
    parser.add_argument("--fft_stride", type=int, default=16)
    parser.add_argument("--lambda_l1", type=float, default=None)
    parser.add_argument("--lambda_ssim", type=float, default=None)
    parser.add_argument("--lambda_perceptual", type=float, default=None)
    parser.add_argument("--lambda_histogram", type=float, default=None)
    parser.add_argument("--lambda_auxiliary", type=float, default=None)
    parser.add_argument("--lambda_frequency_head", type=float, default=None)
    parser.add_argument("--lambda_frequency_consistency", type=float, default=None)
    parser.add_argument("--lambda_texture", type=float, default=None)
    parser.add_argument("--lambda_sea_speckle", type=float, default=None)
    parser.add_argument("--lambda_ship_core", type=float, default=None)
    parser.add_argument("--lambda_ship_ring", type=float, default=None)
    parser.add_argument("--ship_core_radius", type=int, default=3)
    parser.add_argument("--ship_ring_radius", type=int, default=24)
    parser.add_argument("--lambda_kd_output", type=float, default=None)
    parser.add_argument("--lambda_kd_feature", type=float, default=None)
    parser.add_argument("--lambda_kd_refinement", type=float, default=None)
    parser.add_argument("--save_every", type=int, default=25)
    return parser.parse_args()


def resolve_loss_preset(args: argparse.Namespace) -> Dict[str, float]:
    """Fill unspecified loss weights from the selected reproducible protocol."""

    preset = LOSS_PRESETS[args.loss_protocol]
    resolved = {}
    for name in LOSS_ARGUMENTS:
        if name in {"ship_core_radius", "ship_ring_radius"}:
            value = getattr(args, name)
        else:
            value = getattr(args, name)
            if value is None:
                value = preset[name]
                setattr(args, name, value)
            if float(value) < 0:
                raise ValueError(f"{name} must be non-negative")
        resolved[name] = value

    if args.loss_protocol == "spglite":
        forbidden = (
            "lambda_frequency_head",
            "lambda_frequency_consistency",
            "lambda_texture",
            "lambda_sea_speckle",
            "lambda_ship_core",
            "lambda_ship_ring",
        )
        active = [name for name in forbidden if resolved[name] != 0]
        if active:
            raise ValueError(
                "--loss_protocol spglite requires all FSPG-only losses to be "
                "zero; select --loss_protocol fspg to enable: " + ", ".join(active)
            )
    return resolved


def seed_everything(seed: int, deterministic: bool) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    else:
        # Algorithm benchmarking has caused intermittent native convolution
        # crashes on the target server after process restarts. Fixed selection
        # is slightly slower to tune but stable across fresh and resumed runs.
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = False


def seed_worker(worker_id: int) -> None:
    del worker_id
    worker_seed = torch.initial_seed() % (2**32)
    random.seed(worker_seed)
    np.random.seed(worker_seed)


def resolve_device(value: str) -> torch.device:
    if value.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but torch.cuda.is_available() is false")
    return torch.device(value)


def resolve_layout(
    root: Path,
    prior_name: Optional[str],
    frequency_input_name: str,
    frequency_target_name: str,
):
    if not root.is_dir():
        raise NotADirectoryError(f"Dataset root does not exist: {root}")
    if prior_name:
        prior_root = root / prior_name
    else:
        candidates = [root / name for name in ("scattering", "priorSAR")]
        existing = [path for path in candidates if path.is_dir()]
        if len(existing) != 1:
            raise RuntimeError(
                "Expected exactly one of DATASET_ROOT/scattering and "
                "DATASET_ROOT/priorSAR; select one with --prior_name."
            )
        prior_root = existing[0]
    roots = {
        "prior": prior_root,
        "frequency_input": root / frequency_input_name,
        "frequency_target": root / frequency_target_name,
        "real": root / "realSAR",
    }
    for label, path in roots.items():
        for split in ("train", "val"):
            directory = path / split
            if not directory.is_dir():
                raise NotADirectoryError(f"Missing {label}/{split} directory: {directory}")
    return roots


def find_frequency_stats(root: Path, explicit: Optional[str]) -> Optional[Path]:
    if explicit:
        path = Path(explicit).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Frequency statistics file does not exist: {path}")
        return path
    candidates = (
        root / "frequency_stats_train.json",
        root / "frequency_prior" / "frequency_stats_train.json",
    )
    return next((path.resolve() for path in candidates if path.is_file()), None)


def inspect_frequency_state(frequency_train_dir: Path) -> str:
    files = sorted(frequency_train_dir.glob("*.npz"))
    if not files:
        raise RuntimeError(f"No training frequency priors found in: {frequency_train_dir}")
    with np.load(files[0], allow_pickle=False) as archive:
        if "metadata_json" not in archive:
            raise KeyError(f"metadata_json is missing from: {files[0]}")
        metadata = json.loads(str(archive["metadata_json"].item()))
    return str(metadata.get("normalization", {}).get("state"))


def extract_state_dict(payload) -> Mapping[str, torch.Tensor]:
    if isinstance(payload, Mapping):
        for key in ("model_state", "model_state_dict", "state_dict", "model"):
            if isinstance(payload.get(key), Mapping):
                payload = payload[key]
                break
    if not isinstance(payload, Mapping):
        raise TypeError("Checkpoint does not contain a state dictionary")
    return {
        (name[7:] if name.startswith("module.") else name): value
        for name, value in payload.items()
        if torch.is_tensor(value)
    }


def load_finetune_state(
    model: FSPGSAR,
    payload,
    architecture_version: str,
) -> Dict[str, object]:
    """Load a training checkpoint while allowing only V2's new local blocks."""

    state = extract_state_dict(payload)
    if architecture_version == "legacy":
        model.load_state_dict(state, strict=True)
        return {"loaded": len(state), "missing": [], "unexpected": []}

    current = model.state_dict()
    compatible = {
        name: value
        for name, value in state.items()
        if name in current and current[name].shape == value.shape
    }
    unexpected = sorted(name for name in state if name not in compatible)
    result = model.load_state_dict(compatible, strict=False)
    missing = sorted(result.missing_keys)
    allowed_missing_prefixes = (
        "decoder.local_mod3.",
        "decoder.local_mod2.",
        "decoder.frequency_head.",
    )
    forbidden_missing = [
        name for name in missing
        if not name.startswith(allowed_missing_prefixes)
    ]
    # A legacy global frequency head may differ from V2's local head and is
    # training-only.  All reconstruction-path tensors must still transfer.
    allowed_unexpected_prefixes = ("decoder.frequency_head.",)
    forbidden_unexpected = [
        name for name in unexpected
        if not name.startswith(allowed_unexpected_prefixes)
    ]
    if forbidden_missing or forbidden_unexpected:
        raise RuntimeError(
            "C2-to-local_v2 transfer is incomplete. "
            f"forbidden missing={forbidden_missing[:12]}, "
            f"forbidden unexpected={forbidden_unexpected[:12]}"
        )
    return {
        "loaded": len(compatible),
        "missing": missing,
        "unexpected": unexpected,
    }


def atomic_save(payload, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    torch.save(payload, str(temporary))
    os.replace(str(temporary), str(destination))


def autocast_context(enabled: bool):
    if not enabled or not torch.cuda.is_available():
        return nullcontext()
    if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
        return torch.amp.autocast("cuda", enabled=True)
    return torch.cuda.amp.autocast(enabled=True)


def _tensor_diagnostic(name: str, value) -> str:
    if not torch.is_tensor(value):
        return f"{name}=<{type(value).__name__}>"
    detached = value.detach().float()
    finite = torch.isfinite(detached)
    finite_count = int(finite.sum().item())
    total_count = detached.numel()
    nan_count = int(torch.isnan(detached).sum().item())
    inf_count = int(torch.isinf(detached).sum().item())
    if finite_count:
        finite_values = detached[finite]
        minimum = float(finite_values.min().item())
        maximum = float(finite_values.max().item())
        mean = float(finite_values.mean().item())
        summary = f"min={minimum:.6g}, max={maximum:.6g}, mean={mean:.6g}"
    else:
        summary = "no finite values"
    return (
        f"{name}: shape={tuple(value.shape)}, finite={finite_count}/{total_count}, "
        f"nan={nan_count}, inf={inf_count}, {summary}"
    )


def _raise_nonfinite_error(batch, student, teacher_outputs, losses, inputs) -> None:
    stems = ", ".join(batch["stem"])
    lines = [f"Non-finite loss for samples: {stems}", "Inputs:"]
    lines.extend(_tensor_diagnostic(name, value) for name, value in inputs.items())
    lines.append("Student outputs:")
    lines.extend(
        _tensor_diagnostic(name, value)
        for name, value in student.items()
        if torch.is_tensor(value)
    )
    lines.append("Teacher outputs:")
    if isinstance(teacher_outputs, Mapping):
        lines.extend(
            _tensor_diagnostic(name, value)
            for name, value in teacher_outputs.items()
            if torch.is_tensor(value)
        )
    elif isinstance(teacher_outputs, (tuple, list)):
        lines.extend(
            _tensor_diagnostic(f"teacher_{index}", value)
            for index, value in enumerate(teacher_outputs)
            if torch.is_tensor(value)
        )
    elif torch.is_tensor(teacher_outputs):
        lines.append(_tensor_diagnostic("teacher", teacher_outputs))
    else:
        lines.append(f"teacher_outputs=<{type(teacher_outputs).__name__}>")
    lines.append("Loss terms:")
    lines.extend(_tensor_diagnostic(name, value) for name, value in losses.items())
    raise FloatingPointError("\n  ".join(lines))


_FREQUENCY_GATE_NAMES = (
    "decoder.bottleneck_condition.gain",
    "decoder.fuse1.calibration_gain",
    "decoder.fuse1.frequency_gain",
    "decoder.fuse2.calibration_gain",
    "decoder.fuse2.frequency_gain",
    "decoder.fuse3.calibration_gain",
    "decoder.fuse3.frequency_gain",
    "decoder.reconstruct0.direction_gain",
    "decoder.reconstruct0.texture_gain",
    "decoder.reconstruct1.direction_gain",
    "decoder.reconstruct1.texture_gain",
    "decoder.reconstruct2.direction_gain",
    "decoder.reconstruct2.texture_gain",
    "decoder.reconstruct3.direction_gain",
    "decoder.reconstruct3.texture_gain",
)


def _frequency_parameter_role(name: str) -> Optional[str]:
    """Classify parameters added on top of the inherited SPG-Lite path."""

    if name in _FREQUENCY_GATE_NAMES:
        return "frequency_gates"
    if name.startswith("frequency_encoder."):
        return "frequency"
    if name.startswith("decoder.bottleneck_condition."):
        return "frequency"
    if name.startswith("decoder.frequency_head."):
        return "frequency"

    for stage in ("fuse1", "fuse2", "fuse3"):
        prefix = f"decoder.{stage}."
        if name.startswith(prefix + "calibration."):
            return "frequency"
        if name.startswith(prefix + "frequency_gate."):
            return "frequency"

    for stage in ("reconstruct0", "reconstruct1", "reconstruct2", "reconstruct3"):
        prefix = f"decoder.{stage}."
        if any(
            name.startswith(prefix + branch)
            for branch in (
                "dw_d.",
                "dw_m.",
                "dw_l.",
                "relation_fuse.",
                "direction_router.",
                "frequency_adapter.",
            )
        ):
            return "frequency"
    return None


def _is_sffg_calibration_parameter(name: str) -> bool:
    return any(
        name == f"decoder.{stage}.calibration_gain"
        or name.startswith(f"decoder.{stage}.calibration.")
        for stage in ("fuse1", "fuse2", "fuse3")
    )


def _local_v2_parameter_role(name: str) -> Optional[str]:
    if name in {"decoder.local_mod3.gain", "decoder.local_mod2.gain"}:
        return "frequency_gates"
    if name.startswith("frequency_encoder."):
        return "frequency"
    if name.startswith("decoder.local_mod3.adapter."):
        return "frequency"
    if name.startswith("decoder.local_mod2.adapter."):
        return "frequency"
    if name.startswith("decoder.frequency_head."):
        return "frequency"
    return None


def configure_optimizer(
    model: FSPGSAR,
    args: argparse.Namespace,
) -> torch.optim.Optimizer:
    """Build either the legacy optimizer or explicit differential-LR groups."""

    frequency_lr = (
        args.learning_rate
        if args.frequency_learning_rate is None
        else args.frequency_learning_rate
    )
    gate_lr = frequency_lr if args.gate_learning_rate is None else args.gate_learning_rate
    requested_lrs = {
        "learning_rate": args.learning_rate,
        "frequency_learning_rate": frequency_lr,
        "gate_learning_rate": gate_lr,
        "min_learning_rate": args.min_learning_rate,
    }
    if any(value <= 0 for value in requested_lrs.values()):
        raise ValueError(f"All learning rates must be positive, got {requested_lrs}")

    # Preserve the historical one-group optimizer exactly for ordinary joint
    # training when no differential rate was requested.  This also keeps old
    # joint-training checkpoints resumable.
    differential = (
        args.optimization_stage != "joint"
        or args.frequency_learning_rate is not None
        or args.gate_learning_rate is not None
    )
    if not differential:
        trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
        if not trainable:
            raise RuntimeError("The model has no trainable parameters")
        optimizer = torch.optim.AdamW(
            trainable,
            lr=args.learning_rate,
            weight_decay=args.weight_decay,
        )
        optimizer.param_groups[0]["name"] = "all"
        return optimizer

    grouped = {"spatial": [], "frequency": [], "frequency_gates": []}
    frequency_stages = {
        "frequency_only",
        "frequency_guided",
        "local_frequency_only",
    }
    for name, parameter in model.named_parameters():
        # Parameter roles are an architecture property, not an optimization-
        # stage property.  In particular, Local-V2 joint training still needs
        # its local_mod2/local_mod3 scalar gains in the frequency-gate group.
        # Classifying by stage here used the legacy naming table for ``joint``
        # and silently put the Local-V2 adapters into the spatial group while
        # finding no frequency gates at all.
        role = (
            _local_v2_parameter_role(name)
            if args.architecture_version == "local_v2"
            else _frequency_parameter_role(name)
        )
        if args.optimization_stage in frequency_stages:
            parameter.requires_grad = role is not None
        if (
            args.optimization_stage == "frequency_guided"
            and _is_sffg_calibration_parameter(name)
        ):
            parameter.requires_grad = False
            if name.endswith(".calibration_gain"):
                with torch.no_grad():
                    parameter.zero_()
        if not parameter.requires_grad:
            continue
        grouped[role or "spatial"].append(parameter)

    if args.optimization_stage in frequency_stages and grouped["spatial"]:
        raise AssertionError(
            f"Spatial parameters remained trainable in {args.optimization_stage} stage"
        )
    if not grouped["frequency"] or not grouped["frequency_gates"]:
        raise RuntimeError(
            "Could not identify both frequency branches and scalar gates; "
            "the model/train.py naming contract has changed."
        )

    specifications = (
        ("spatial", args.learning_rate, args.weight_decay),
        ("frequency", frequency_lr, args.weight_decay),
        ("frequency_gates", gate_lr, 0.0),
    )
    parameter_groups = [
        {
            "params": grouped[name],
            "lr": learning_rate,
            "weight_decay": weight_decay,
            "name": name,
        }
        for name, learning_rate, weight_decay in specifications
        if grouped[name]
    ]
    smallest_initial_lr = min(group["lr"] for group in parameter_groups)
    if args.min_learning_rate > smallest_initial_lr:
        raise ValueError(
            f"--min_learning_rate ({args.min_learning_rate}) cannot exceed the "
            f"smallest active group learning rate ({smallest_initial_lr})."
        )

    optimizer = torch.optim.AdamW(parameter_groups)
    print(f"Optimization stage: {args.optimization_stage}")
    for group in optimizer.param_groups:
        count = sum(parameter.numel() for parameter in group["params"])
        print(
            f"  optimizer[{group['name']}]: parameters={count:,}, "
            f"lr={group['lr']:.3g}, weight_decay={group['weight_decay']:.3g}"
        )
    frozen = sum(
        parameter.numel() for parameter in model.parameters() if not parameter.requires_grad
    )
    print(f"  frozen parameters: {frozen:,}")
    if args.optimization_stage == "frequency_guided":
        calibration_gains = {
            name: float(parameter.detach())
            for name, parameter in model.named_parameters()
            if name.endswith(".calibration_gain")
        }
        if len(calibration_gains) != 3 or any(calibration_gains.values()):
            raise RuntimeError(
                "frequency_guided requires exactly three zero SFFG calibration "
                f"gates, got {calibration_gains}"
            )
        print(
            "  SFFG calibration: 3 gates fixed at zero; calibration branches frozen"
        )
    if args.optimization_stage == "local_frequency_only":
        if args.architecture_version != "local_v2":
            raise ValueError(
                "--optimization_stage local_frequency_only requires "
                "--architecture_version local_v2"
            )
        local_gains = {
            name: float(parameter.detach())
            for name, parameter in model.named_parameters()
            if name in {"decoder.local_mod3.gain", "decoder.local_mod2.gain"}
        }
        if len(local_gains) != 2:
            raise RuntimeError(f"Expected two V2 local gates, got {local_gains}")
        print(f"  V2 local frequency gates at optimizer start: {local_gains}")
    return optimizer


def _set_trainable_only_mode(model: FSPGSAR) -> None:
    """Keep frozen BN/DropPath modules fixed during frequency-only training."""

    # ``model.train()`` is called first by run_epoch.  A module is then kept in
    # training mode only when its subtree contains an optimizable parameter.
    # Top-level training output remains enabled, while the frozen ResT/SPG-Lite
    # modules do not update buffers or activate stochastic depth.
    for module in model.modules():
        module.training = any(
            parameter.requires_grad for parameter in module.parameters(recurse=True)
        )


def freeze_inherited_batchnorm(model: FSPGSAR):
    """Freeze only inherited running buffers, without freezing BN affine weights.

    requires_grad=False does not freeze BN buffers. This must be reapplied after
    model.train() on every training epoch. Added LFPE/calibration BN stays under
    the existing optimization-stage policy.
    """
    names = []
    for name, module in model.named_modules():
        if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
            if _frequency_parameter_role(name + ".weight") is None:
                module.eval()
                names.append(name)
    if not names:
        raise RuntimeError("No inherited BatchNorm modules found; inspect the model naming contract")
    return names


@torch.no_grad()
def intensity_diagnostics(student, real):
    """Per-image averages in gray units, before PNG clipping/quantization.

    Validation uses dataset tensors, including their padding/resizing. These
    monitors must not be substituted for the final native-size metric protocol.
    """
    prediction = (student["final"].detach().float() + 1) * 127.5
    target = (real.detach().float() + 1) * 127.5
    coarse = (student["coarse"].detach().float() + 1) * 127.5
    pred_flat, target_flat = prediction.flatten(1), target.flatten(1)
    bias = pred_flat.mean(1) - target_flat.mean(1)
    return {
        "pred_gray_mean": pred_flat.mean(),
        "real_gray_mean": target_flat.mean(),
        "coarse_gray_mean": coarse.mean(),
        "gray_mean_bias": bias.mean(),
        "gray_mean_abs_error": bias.abs().mean(),
        "pred_gray_std": pred_flat.std(dim=1, unbiased=False).mean(),
        "real_gray_std": target_flat.std(dim=1, unbiased=False).mean(),
        "gray_mae": (prediction - target).abs().mean(),
        "pred_out_of_range_fraction": ((prediction < 0) | (prediction > 255)).float().mean(),
    }


def run_epoch(
    model: FSPGSAR,
    criterion: FSPGLoss,
    loader: DataLoader,
    device: torch.device,
    optimizer=None,
    scaler=None,
    teacher=None,
    amp: bool = False,
    grad_clip: float = 0.0,
    trainable_only_mode: bool = False,
    freeze_inherited_bn: bool = False,
) -> Dict[str, float]:
    training = optimizer is not None
    model.train(training)
    if training and trainable_only_mode:
        _set_trainable_only_mode(model)
    if training and freeze_inherited_bn:
        freeze_inherited_batchnorm(model)
    totals: Dict[str, float] = {}
    sample_count = 0
    progress = tqdm(loader, desc="train" if training else "val", leave=False)

    for batch in progress:
        prior = batch["prior"].to(device, non_blocking=True)
        frequency_input = batch["frequency_input"].to(device, non_blocking=True)
        frequency_target = batch["frequency_target"].to(device, non_blocking=True)
        real = batch["real"].to(device, non_blocking=True)
        regions = batch["regions"].to(device, non_blocking=True)
        batch_size = prior.shape[0]

        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            with autocast_context(amp):
                student = model(prior, frequency_input, return_details=True)
                teacher_outputs = teacher_features = None
                if teacher is not None:
                    teacher_outputs, teacher_features = forward_sgpmamba_teacher(
                        teacher, prior
                    )
                losses = criterion(
                    student,
                    real,
                    frequency_target,
                    regions,
                    teacher_outputs=teacher_outputs,
                    teacher_features=teacher_features,
                )
                loss = losses["total_loss"]
            if not torch.isfinite(loss):
                _raise_nonfinite_error(
                    batch,
                    student,
                    teacher_outputs,
                    losses,
                    {
                        "prior": prior,
                        "frequency_input": frequency_input,
                        "frequency_target": frequency_target,
                        "real": real,
                        "regions": regions,
                    },
                )
            if training:
                scaler.scale(loss).backward()
                if grad_clip > 0:
                    scaler.unscale_(optimizer)
                    try:
                        torch.nn.utils.clip_grad_norm_(
                            model.parameters(),
                            grad_clip,
                            error_if_nonfinite=True,
                        )
                    except RuntimeError as error:
                        stems = ", ".join(batch["stem"])
                        raise FloatingPointError(
                            "Non-finite student gradient before optimizer step for "
                            f"samples: {stems}"
                        ) from error
                scaler.step(optimizer)
                scaler.update()

        with torch.no_grad():
            mse = torch.mean((student["final"].float() - real.float()).square())
            psnr = 10.0 * torch.log10(real.new_tensor(4.0) / mse.clamp_min(1e-12))
        values = {name: float(value.detach()) for name, value in losses.items()}
        values["psnr"] = float(psnr)
        values.update({name: float(value) for name, value in intensity_diagnostics(student, real).items()})
        for name, value in values.items():
            totals[name] = totals.get(name, 0.0) + value * batch_size
        sample_count += batch_size
        progress.set_postfix(loss=f"{values['total_loss']:.4f}", psnr=f"{values['psnr']:.2f}")

    if sample_count == 0:
        raise RuntimeError("DataLoader produced no samples")
    return {name: value / sample_count for name, value in totals.items()}


def main() -> None:
    args = parse_args()
    if args.epochs <= 0 or args.batch_size <= 0 or args.val_batch_size <= 0:
        raise ValueError("epochs and batch sizes must be positive")
    loss_kwargs = resolve_loss_preset(args)
    if args.no_frequency_head and loss_kwargs["lambda_frequency_head"] > 0:
        raise ValueError(
            "--no_frequency_head conflicts with a positive --lambda_frequency_head"
        )
    if (
        args.frequency_mode == "disabled"
        and args.loss_protocol == "fspg"
    ):
        raise ValueError(
            "--frequency_mode disabled is an SPG-Lite-equivalence ablation; "
            "use --loss_protocol spglite."
        )
    if (
        args.optimization_stage
        in {"frequency_only", "frequency_guided", "local_frequency_only"}
        and args.frequency_mode != "enabled"
    ):
        raise ValueError(
            f"--optimization_stage {args.optimization_stage} requires "
            "--frequency_mode enabled."
        )
    if (
        args.optimization_stage == "local_frequency_only"
        and args.architecture_version != "local_v2"
    ):
        raise ValueError(
            "--optimization_stage local_frequency_only requires "
            "--architecture_version local_v2."
        )
    initializers = (
        bool(args.resume),
        bool(args.finetune_checkpoint),
        bool(args.spglite_checkpoint),
    )
    if sum(initializers) > 1:
        raise ValueError(
            "Select only one of --resume, --finetune_checkpoint and "
            "--spglite_checkpoint."
        )
    seed_everything(args.seed, args.deterministic)
    if args.disable_cudnn:
        torch.backends.cudnn.enabled = False
        torch.backends.cudnn.benchmark = False
    device = resolve_device(args.device)
    root = Path(args.dataset_root).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    if not args.resume and any((output_dir / name).exists() for name in
                               ("training_config.json", "last.pth", "best.pth", "initial.pth")):
        raise FileExistsError(f"New training requires a new output directory: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    roots = resolve_layout(
        root,
        args.prior_name,
        args.frequency_input_name,
        args.frequency_target_name,
    )
    stats_path = find_frequency_stats(root, args.frequency_stats)
    input_frequency_state = inspect_frequency_state(roots["frequency_input"] / "train")
    target_frequency_state = inspect_frequency_state(roots["frequency_target"] / "train")
    if target_frequency_state == "train_set_standardized" and stats_path is None:
        raise FileNotFoundError(
            "Frequency priors are train-set standardized, but their statistics JSON "
            "was not found. Pass --frequency_stats."
        )
    for label, state in (
        ("frequency input", input_frequency_state),
        ("frequency target", target_frequency_state),
    ):
        if state not in {"raw_unstandardized", "train_set_standardized"}:
            raise ValueError(f"Unknown {label} normalization state: {state}")
        if state == "raw_unstandardized" and not args.allow_unstandardized_frequency:
            raise ValueError(
                f"Training {label} files are raw_unstandardized. Fit statistics on "
                "their training split and apply them to train/val/test, or explicitly "
                "select the ablation with --allow_unstandardized_frequency."
            )
    if target_frequency_state == "raw_unstandardized":
        if not args.allow_unstandardized_frequency:
            raise AssertionError("unstandardized target should have been rejected above")
        # Raw targets must be compared with a raw differentiable descriptor.
        stats_path = None

    train_set = FSPGDataset(
        roots["prior"] / "train",
        roots["frequency_input"] / "train",
        roots["real"] / "train",
        frequency_target_dir=roots["frequency_target"] / "train",
        mode="train",
        crop_size=args.crop_size,
        augment=True,
        require_standardized=not args.allow_unstandardized_frequency,
        seed=args.seed,
    )
    val_set = FSPGDataset(
        roots["prior"] / "val",
        roots["frequency_input"] / "val",
        roots["real"] / "val",
        frequency_target_dir=roots["frequency_target"] / "val",
        mode="val",
        crop_size=None,
        resize_size=args.val_resize,
        augment=False,
        require_standardized=not args.allow_unstandardized_frequency,
        seed=args.seed,
    )
    generator = torch.Generator().manual_seed(args.seed)
    loader_options = dict(
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
        worker_init_fn=seed_worker,
        persistent_workers=args.workers > 0,
    )
    train_loader = DataLoader(
        train_set,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=len(train_set) >= args.batch_size,
        generator=generator,
        **loader_options,
    )
    val_loader = DataLoader(
        val_set,
        batch_size=args.val_batch_size,
        shuffle=False,
        drop_last=False,
        **loader_options,
    )

    # Load topology-bearing checkpoints before constructing the model.  A C2
    # warm start may enable ShipPriorAttention automatically; that decision is
    # stored in the resulting full checkpoint and must also be recovered on a
    # later ``--resume``.  Previously resume checkpoints were opened only
    # after model/optimizer construction, so a model without ship_attention
    # was built and strict state loading reported its six tensors as
    # unexpected keys.
    resume_payload = None
    resume_path = None
    if args.resume:
        resume_path = Path(args.resume).expanduser().resolve()
        resume_payload = torch.load(str(resume_path), map_location="cpu")
        if not isinstance(resume_payload, Mapping):
            raise TypeError("Resume requires a full FSPG-SAR training checkpoint")
        if resume_payload.get("format") != CHECKPOINT_FORMAT:
            raise ValueError(
                f"Cannot resume checkpoint format {resume_payload.get('format')!r}; "
                f"this trainer requires {CHECKPOINT_FORMAT!r}. Use "
                "--finetune_checkpoint to load only compatible student weights."
            )
        saved_freeze_bn = bool(resume_payload.get("args", {}).get("freeze_inherited_bn", False))
        if args.freeze_inherited_bn and not saved_freeze_bn:
            raise ValueError("Changing BN policy requires a fresh --finetune_checkpoint run, not --resume")
        # An omitted CLI flag on resume must not silently restart BN updates.
        args.freeze_inherited_bn = saved_freeze_bn
        resume_state = extract_state_dict(resume_payload)
        if any(name.startswith("ship_attention.") for name in resume_state):
            args.use_ship_attention = True

    finetune_payload = None
    finetune_path = None
    if args.finetune_checkpoint:
        finetune_path = Path(args.finetune_checkpoint).expanduser().resolve()
        finetune_payload = torch.load(str(finetune_path), map_location="cpu")
        finetune_state = extract_state_dict(finetune_payload)
        if any(name.startswith("ship_attention.") for name in finetune_state):
            args.use_ship_attention = True

    model = FSPGSAR(
        decode_channels=args.decode_channels,
        pretrained_backbone=args.backbone_weights is not None,
        backbone_path=args.backbone_weights,
        use_lsm=args.use_lsm,
        use_ship_attention=args.use_ship_attention,
        architecture_version=args.architecture_version,
        use_frequency_head=(
            args.frequency_mode == "enabled"
            and
            not args.no_frequency_head
            and loss_kwargs["lambda_frequency_head"] > 0
        ),
    ).to(device)
    print(f"Student model source: {Path(inspect.getfile(FSPGSAR)).resolve()}")
    print(f"Student ResT source: {Path(inspect.getfile(type(model.encoder))).resolve()}")
    print(
        "CUDA convolution runtime: "
        f"cuDNN_enabled={torch.backends.cudnn.enabled}, "
        f"benchmark={torch.backends.cudnn.benchmark}, "
        f"deterministic={torch.backends.cudnn.deterministic}"
    )
    if args.spglite_checkpoint:
        report = model.load_spglite_checkpoint(args.spglite_checkpoint)
        args.use_ship_attention = bool(report["use_ship_attention"])
        print(
            f"SPG-Lite warm start: {report['loaded']}/{report['total']} tensors loaded; "
            f"ship_attention={args.use_ship_attention}"
        )
    if args.finetune_checkpoint:
        transfer_report = load_finetune_state(
            model, finetune_payload, args.architecture_version
        )
        source_epoch = (
            finetune_payload.get("epoch")
            if isinstance(finetune_payload, Mapping)
            else None
        )
        print(
            "Fine-tune student weights loaded"
            f"{f' from epoch {source_epoch}' if source_epoch is not None else ''}: "
            f"{finetune_path}"
        )
        print(
            "Fine-tune transfer: "
            f"loaded={transfer_report['loaded']}, "
            f"new_or_missing={len(transfer_report['missing'])}, "
            f"ignored={len(transfer_report['unexpected'])}"
        )
    if args.architecture_version == "local_v2":
        identity_report = model.enforce_local_v2_identity_paths()
        print(
            "Local-V2 inherited path locked to C2 identity: "
            f"legacy_gates_zeroed={identity_report['zeroed_legacy_gates']}, "
            f"local_modulators={identity_report['local_modulators']}"
        )
    if args.frequency_mode == "disabled":
        frequency_report = model.disable_frequency_paths()
        print(
            "Frequency paths disabled for SPG-Lite equivalence: "
            f"frozen={frequency_report['frozen_parameters']:,}, "
            f"trainable={frequency_report['trainable_parameters']:,}"
        )

    criterion = FSPGLoss(
        loss_protocol=args.loss_protocol,
        frequency_stats=str(stats_path) if stats_path else None,
        fft_window=args.fft_window,
        fft_stride=args.fft_stride,
        **loss_kwargs,
    ).to(device)
    print(
        f"Loss protocol: {args.loss_protocol}; "
        + ", ".join(f"{name}={value}" for name, value in loss_kwargs.items())
    )
    optimizer = configure_optimizer(model, args)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=args.min_learning_rate
    )
    amp = device.type == "cuda" and not args.no_amp
    scaler = torch.cuda.amp.GradScaler(enabled=amp)

    teacher = None
    if args.teacher_checkpoint:
        teacher, report = load_sgpmamba_teacher(
            args.teacher_checkpoint,
            device,
            source_dir=args.teacher_source_dir,
            decode_channels=args.teacher_decode_channels,
        )
        print(f"SGPMamba teacher: {report['loaded']}/{report['total']} tensors loaded")
    elif any(
        getattr(args, name) > 0
        for name in (
            "lambda_kd_output",
            "lambda_kd_feature",
            "lambda_kd_refinement",
        )
    ):
        print("Notice: no teacher checkpoint; all KD terms remain inactive.")

    start_epoch = 1
    best_psnr = -math.inf
    best_val_loss = math.inf
    history = []
    initial_validation = None
    if args.resume:
        checkpoint = resume_payload
        if checkpoint is None or resume_path is None:
            raise AssertionError("Resume checkpoint was not loaded before model creation")
        model.load_state_dict(extract_state_dict(checkpoint), strict=True)
        optimizer.load_state_dict(checkpoint["optimizer_state"])
        scheduler.load_state_dict(checkpoint["scheduler_state"])
        if "scaler_state" in checkpoint:
            scaler.load_state_dict(checkpoint["scaler_state"])
        start_epoch = int(checkpoint["epoch"]) + 1
        best_psnr = float(checkpoint.get("best_psnr", best_psnr))
        best_val_loss = float(checkpoint.get("best_val_loss", best_val_loss))
        history = list(checkpoint.get("history", []))
        initial_validation = checkpoint.get("initial_validation")
        print(f"Resumed from epoch {start_epoch - 1}: {resume_path}")

    if args.freeze_inherited_bn:
        frozen_bn_names = freeze_inherited_batchnorm(model)
        print(f"Inherited BN running statistics frozen: {len(frozen_bn_names)} modules; affine parameters retain their optimizer policy")

    def make_payload(epoch):
        return {
            "format": CHECKPOINT_FORMAT,
            "epoch": epoch,
            "best_psnr": best_psnr,
            "best_val_loss": best_val_loss,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(),
            "scaler_state": scaler.state_dict(),
            "args": vars(args),
            "history": history,
            "initial_validation": initial_validation,
        }

    if args.validate_before_training and not args.resume:
        initial_validation = run_epoch(model, criterion, val_loader, device, teacher=None, amp=amp)
        best_psnr = initial_validation["psnr"]
        best_val_loss = initial_validation["total_loss"]
        initial_payload = make_payload(0)
        for filename in ("initial.pth", "last.pth", "best.pth", "best_psnr.pth"):
            atomic_save(initial_payload, output_dir / filename)
        with (output_dir / "initial_validation.json").open("w", encoding="utf-8") as handle:
            json.dump(initial_validation, handle, ensure_ascii=False, indent=2)
        print(f"Epoch 000 baseline: val_loss={best_val_loss:.5f}, val_PSNR={best_psnr:.3f}, "
              f"pred/real gray={initial_validation['pred_gray_mean']:.3f}/{initial_validation['real_gray_mean']:.3f}")

    config_path = output_dir / "training_config.json"
    with config_path.open("w", encoding="utf-8") as handle:
        json.dump(vars(args), handle, ensure_ascii=False, indent=2)

    print(
        f"FSPG-SAR training: train={len(train_set)}, val={len(val_set)}, "
        f"device={device}, AMP={amp}"
    )
    for epoch in range(start_epoch, args.epochs + 1):
        train_set.set_epoch(epoch)
        train_metrics = run_epoch(
            model,
            criterion,
            train_loader,
            device,
            optimizer=optimizer,
            scaler=scaler,
            teacher=teacher,
            amp=amp,
            grad_clip=args.grad_clip,
            trainable_only_mode=args.optimization_stage
            in {"frequency_only", "frequency_guided", "local_frequency_only"},
            freeze_inherited_bn=args.freeze_inherited_bn,
        )
        val_metrics = run_epoch(
            model, criterion, val_loader, device, teacher=None, amp=amp
        )
        scheduler.step()
        record = {
            "epoch": epoch,
            "learning_rate": optimizer.param_groups[0]["lr"],
            "learning_rates": {
                group.get("name", f"group_{index}"): group["lr"]
                for index, group in enumerate(optimizer.param_groups)
            },
            "train": train_metrics,
            "val": val_metrics,
        }
        history.append(record)
        improved_loss = val_metrics["total_loss"] < best_val_loss
        improved_psnr = val_metrics["psnr"] > best_psnr
        if improved_loss:
            best_val_loss = val_metrics["total_loss"]
        if improved_psnr:
            best_psnr = val_metrics["psnr"]
        payload = make_payload(epoch)
        atomic_save(payload, output_dir / "last.pth")
        if improved_loss:
            atomic_save(payload, output_dir / "best.pth")
        if improved_psnr:
            atomic_save(payload, output_dir / "best_psnr.pth")
        if args.save_every > 0 and epoch % args.save_every == 0:
            atomic_save(payload, output_dir / f"epoch_{epoch:04d}.pth")
        with (output_dir / "history.json").open("w", encoding="utf-8") as handle:
            json.dump(history, handle, ensure_ascii=False, indent=2)
        print(
            f"Epoch {epoch:03d}/{args.epochs}: "
            f"train_loss={train_metrics['total_loss']:.5f}, "
            f"val_loss={val_metrics['total_loss']:.5f}, "
            f"best_val_loss={best_val_loss:.5f}, "
            f"val_PSNR={val_metrics['psnr']:.3f} dB, "
            f"best_PSNR={best_psnr:.3f} dB, "
            f"val_gray_pred/real={val_metrics['pred_gray_mean']:.3f}/{val_metrics['real_gray_mean']:.3f}, "
            f"val_gray_bias={val_metrics['gray_mean_bias']:+.3f}"
        )


if __name__ == "__main__":
    main()
