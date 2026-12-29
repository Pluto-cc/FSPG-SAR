#!/usr/bin/env python3
"""Measure FSPG-SAR parameters, MACs, FLOPs and inference latency.

The default benchmark is the current local_v2 student path with batch size 1 and two
256x256 inputs: one PriorSAR channel and six PriorSAR-derived frequency
channels. Complexity is reported per image with the convention 1 MAC = 2
FLOPs. Counts cover profiler-supported operators. Latency excludes data loading,
frequency extraction, context padding and file I/O.
"""

from __future__ import annotations

import argparse
import csv
import json
from contextlib import nullcontext
from pathlib import Path
import statistics
import time
from typing import Mapping, Optional

import torch

from fspg_model import FSPGSAR


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark FSPG-SAR at a selected dual-input image size.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--height", type=int, default=256)
    parser.add_argument("--width", type=int, default=256)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--decode_channels", type=int, default=None)
    parser.add_argument("--architecture_version", choices=("local_v2", "legacy"), default="local_v2",
                        help="Architecture without a checkpoint; trained checkpoints determine their own topology.")
    parser.add_argument("--use_ship_attention", action="store_true",
                        help="Instantiate optional ship attention when no checkpoint is supplied.")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Optional trained checkpoint; model options are read from checkpoint args.",
    )
    parser.add_argument(
        "--use_lsm",
        action="store_true",
        help="Instantiate LSM parameters when no checkpoint is supplied.",
    )
    parser.add_argument(
        "--no_frequency_head",
        action="store_true",
        help="Omit the training-only frequency prediction head.",
    )
    parser.add_argument(
        "--amp",
        action="store_true",
        help="Measure latency with CUDA automatic mixed precision; operation counts remain FP32.",
    )
    parser.add_argument("--warmup", type=int, default=30)
    parser.add_argument("--timing_iters", type=int, default=100)
    parser.add_argument("--timing_rounds", type=int, default=5)
    parser.add_argument(
        "--deterministic",
        action="store_true",
        help="Use deterministic cuDNN selection; this can change measured latency.",
    )
    parser.add_argument(
        "--disable_cudnn",
        action="store_true",
        help="Disable cuDNN for servers affected by native convolution crashes.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional .json or .csv result file.",
    )
    return parser.parse_args()


def extract_state_dict(payload) -> Mapping[str, torch.Tensor]:
    if isinstance(payload, Mapping):
        for key in ("model_state", "model_state_dict", "state_dict", "model"):
            state = payload.get(key)
            if isinstance(state, Mapping):
                return state
        if payload and all(torch.is_tensor(value) for value in payload.values()):
            return payload
    raise TypeError("Checkpoint does not contain an FSPG-SAR state dictionary")


def clean_state_dict(state: Mapping[str, torch.Tensor]):
    return {
        (name[7:] if name.startswith("module.") else name): value
        for name, value in state.items()
    }


def checkpoint_options(payload, decode_override: Optional[int]):
    saved = payload.get("args", {}) if isinstance(payload, Mapping) else {}
    if not isinstance(saved, Mapping):
        saved = vars(saved) if hasattr(saved, "__dict__") else {}
    state = clean_state_dict(extract_state_dict(payload))
    width = int(state["decoder.seg.weight"].shape[1]) if "decoder.seg.weight" in state else 64
    decode_channels = int(decode_override or saved.get("decode_channels") or width)
    # State keys reflect the actual modules even when saved flags are absent
    # or the loss preset omitted a frequency head despite no_frequency_head=False.
    architecture = saved.get("architecture_version", "legacy")
    if any(name.startswith("decoder.local_mod") for name in state):
        architecture = "local_v2"
    return {
        "decode_channels": decode_channels,
        "use_lsm": any(name.startswith(("decoder.lsm1.", "decoder.lsm2.", "decoder.lsm3.")) for name in state),
        "use_frequency_head": any(name.startswith("decoder.frequency_head.") for name in state),
        "use_ship_attention": any(name.startswith("ship_attention.") for name in state),
        "architecture_version": str(architecture),
    }


def parameter_counts(model):
    """Keep total registered parameters separate from training-only heads.

    Excluding auxiliary heads is not pruning: other registered compatibility
    branches can still be present. requires_grad does not recover training's
    optimizer/freezing policy from a state dict.
    """
    parameters = dict(model.named_parameters())
    heads = ("decoder.lsm1.", "decoder.lsm2.", "decoder.lsm3.", "decoder.frequency_head.")
    total = sum(value.numel() for value in parameters.values())
    auxiliary = sum(value.numel() for name, value in parameters.items() if name.startswith(heads))
    return total, auxiliary, sum(value.numel() for value in parameters.values() if value.requires_grad)


def resolve_device(args: argparse.Namespace) -> torch.device:
    values = (
        args.height,
        args.width,
        args.batch_size,
        args.timing_iters,
        args.timing_rounds,
    )
    if any(value <= 0 for value in values) or args.warmup < 0:
        raise ValueError("Image sizes, batch size and timing counts must be positive")
    if args.height % 32 or args.width % 32:
        raise ValueError("FSPG-SAR benchmark height and width must be multiples of 32")
    device = torch.device(args.device)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but torch.cuda.is_available() is false")
        torch.cuda.set_device(device)
        torch.backends.cudnn.enabled = not args.disable_cudnn
        torch.backends.cudnn.deterministic = bool(args.deterministic)
        torch.backends.cudnn.benchmark = not args.deterministic and not args.disable_cudnn
    elif args.amp:
        raise ValueError("--amp is supported only for CUDA latency measurement")
    return device


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def autocast_context(device: torch.device, enabled: bool):
    if device.type != "cuda" or not enabled:
        return nullcontext()
    if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
        return torch.amp.autocast("cuda", enabled=True)
    return torch.cuda.amp.autocast(enabled=True)


def forward_model(model, prior, frequency):
    return model(prior, frequency, return_details=False)


def count_executed_flops(model, inputs, device: torch.device):
    """Use PyTorch's operator profiler to count executed Conv/Linear/BMM FLOPs."""

    activities = [torch.profiler.ProfilerActivity.CPU]
    if device.type == "cuda":
        activities.append(torch.profiler.ProfilerActivity.CUDA)
    with torch.inference_mode():
        with torch.profiler.profile(
            activities=activities,
            with_flops=True,
            record_shapes=False,
            profile_memory=False,
        ) as profiler:
            forward_model(model, *inputs)
            synchronize(device)
    events = list(profiler.key_averages())
    flops = sum(float(event.flops or 0) for event in events)
    if flops <= 0:
        raise RuntimeError(
            "This PyTorch build did not report operator FLOPs. Install a recent "
            "PyTorch release or run the existing param_calcu.py with THOP."
        )
    counted = [{"operator":event.key, "calls":int(event.count), "flops":float(event.flops)}
               for event in events if event.flops]
    uncounted = sorted({event.key for event in events
                        if str(event.key).startswith("aten::") and not event.flops})
    return flops, counted, uncounted


def measure_latency(
    model,
    inputs,
    device: torch.device,
    warmup: int,
    timing_iters: int,
    timing_rounds: int,
    amp: bool,
):
    batch_size = inputs[0].shape[0]
    timings = []
    with torch.inference_mode():
        for _ in range(warmup):
            with autocast_context(device, amp):
                forward_model(model, *inputs)
        synchronize(device)

        for _ in range(timing_rounds):
            if device.type == "cuda":
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                start.record()
                for _ in range(timing_iters):
                    with autocast_context(device, amp):
                        forward_model(model, *inputs)
                end.record()
                synchronize(device)
                elapsed_ms = start.elapsed_time(end)
            else:
                started = time.perf_counter()
                for _ in range(timing_iters):
                    forward_model(model, *inputs)
                elapsed_ms = (time.perf_counter() - started) * 1000.0
            timings.append(elapsed_ms / timing_iters / batch_size)
    return statistics.mean(timings), statistics.pstdev(timings), timings


def save_result(path: Path, result: Mapping[str, object]) -> None:
    destination = path.expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.suffix.lower() == ".json":
        with destination.open("w", encoding="utf-8") as handle:
            json.dump(result, handle, ensure_ascii=False, indent=2)
    elif destination.suffix.lower() == ".csv":
        flat = {key: value for key, value in result.items()
                if key not in {"latency_rounds_ms", "profile_counted_operators", "profile_uncounted_operators"}}
        with destination.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(flat))
            writer.writeheader()
            writer.writerow(flat)
    else:
        raise ValueError("--output must end with .json or .csv")
    print(f"Result saved to: {destination}")


def main() -> None:
    args = parse_args()
    device = resolve_device(args)

    payload = None
    if args.checkpoint is not None:
        checkpoint = args.checkpoint.expanduser().resolve()
        if not checkpoint.is_file():
            raise FileNotFoundError(f"Checkpoint does not exist: {checkpoint}")
        try:
            payload = torch.load(str(checkpoint), map_location="cpu", weights_only=False)
        except TypeError:
            payload = torch.load(str(checkpoint), map_location="cpu")
        options = checkpoint_options(payload, args.decode_channels)
    else:
        options = dict(decode_channels=args.decode_channels or 64,
                       use_lsm=bool(args.use_lsm), use_frequency_head=not args.no_frequency_head,
                       use_ship_attention=bool(args.use_ship_attention),
                       architecture_version=args.architecture_version)

    model = FSPGSAR(
        pretrained_backbone=False,
        **options,
    )
    if payload is not None:
        model.load_state_dict(clean_state_dict(extract_state_dict(payload)), strict=True)
    model.to(device).eval()

    prior = torch.randn(
        args.batch_size, 1, args.height, args.width, device=device
    )
    frequency = torch.randn(
        args.batch_size, 6, args.height, args.width, device=device
    )
    inputs = (prior, frequency)

    with torch.inference_mode():
        output = forward_model(model, *inputs)
    synchronize(device)
    expected = (args.batch_size, 1, args.height, args.width)
    if tuple(output.shape) != expected:
        raise RuntimeError(f"Unexpected model output {tuple(output.shape)}, expected {expected}")

    total_parameters, auxiliary_parameters, trainable_parameters = parameter_counts(model)
    # Count once in FP32. Operation counts are independent of latency precision.
    total_flops, counted_operators, uncounted_operators = count_executed_flops(model, inputs, device)
    flops_per_image = total_flops / args.batch_size
    macs_per_image = flops_per_image / 2.0
    latency, latency_std, latency_rounds = measure_latency(
        model,
        inputs,
        device,
        args.warmup,
        args.timing_iters,
        args.timing_rounds,
        args.amp,
    )
    precision = "AMP" if args.amp else "FP32"
    device_name = (
        torch.cuda.get_device_name(device) if device.type == "cuda" else str(device)
    )
    result = {
        "model": "FSPG-SAR",
        "input_prior": f"{args.batch_size}x1x{args.height}x{args.width}",
        "input_frequency": f"{args.batch_size}x6x{args.height}x{args.width}",
        "parameters": total_parameters,
        "parameters_m": total_parameters / 1e6,
        "trainable_parameters": trainable_parameters,
        "trainable_parameters_note": "Current requires_grad flags only; checkpoint does not restore training optimizer/freezing policy",
        "training_only_head_parameters": auxiliary_parameters,
        "parameters_excluding_training_heads": total_parameters - auxiliary_parameters,
        "parameters_excluding_training_heads_m": (total_parameters - auxiliary_parameters) / 1e6,
        "macs_per_image": macs_per_image,
        "macs_g_per_image": macs_per_image / 1e9,
        "flops_per_image": flops_per_image,
        "flops_g_per_image": flops_per_image / 1e9,
        "latency_ms_per_image": latency,
        "latency_std_ms": latency_std,
        "fps": 1000.0 / latency,
        "batch_size": args.batch_size,
        "precision": precision,
        "device": device_name,
        "pytorch": torch.__version__,
        **options,
        "context_pad": 0,
        "cudnn_enabled": torch.backends.cudnn.enabled,
        "deterministic_cudnn": torch.backends.cudnn.deterministic,
        "flops_method": "PyTorch profiler-supported operators; MAC-equivalent=FLOPs/2",
        "profile_counted_operators": counted_operators,
        "profile_uncounted_operators": uncounted_operators,
        "checkpoint": str(args.checkpoint.expanduser().resolve()) if args.checkpoint else None,
        "latency_rounds_ms": latency_rounds,
    }

    print("\nFSPG-SAR complexity (deployed student forward)")
    print(f"  PriorSAR input:        {result['input_prior']}")
    print(f"  Frequency input:       {result['input_frequency']}")
    print(f"  Architecture:          {options['architecture_version']}")
    print(f"  Parameters:            {result['parameters_m']:.3f} M ({total_parameters:,})")
    print(f"  Training-only heads:   {auxiliary_parameters / 1e6:.3f} M ({auxiliary_parameters:,})")
    print(f"  Excluding those heads: {result['parameters_excluding_training_heads_m']:.3f} M")
    print(f"  MACs/image:            {result['macs_g_per_image']:.3f} G")
    print(f"  FLOPs/image:           {result['flops_g_per_image']:.3f} G")
    print(f"  Latency:               {latency:.3f} +/- {latency_std:.3f} ms/image")
    print(f"  Throughput:            {result['fps']:.3f} images/s")
    print(f"  Precision:             {precision}")
    print(f"  Device:                {device_name}")
    print("\nMethodology")
    print("  1 MAC = 2 FLOPs.")
    print("  Counts use the eval-mode path and PyTorch operator FLOP profiler.")
    print("  FLOPs cover supported operators; uncounted operator names are saved in JSON.")
    print("  MACs are FLOPs/2 equivalents, not a separate exact count of every operator.")
    print("  Latency excludes FFT-input extraction, image I/O and checkpoint loading.")
    print("  Inputs enter the network directly; context_pad=0 (no 32-pixel border).")
    print("  Training-only LSM/frequency heads count as parameters when instantiated,")
    print("  but are not executed and therefore do not add inference MACs or latency.")

    if args.output is not None:
        save_result(args.output, result)


if __name__ == "__main__":
    main()
