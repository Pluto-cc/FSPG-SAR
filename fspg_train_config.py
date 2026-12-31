#!/usr/bin/env python3

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys

import numpy as np
from PIL import Image

from fspg_check_data import IMAGE_EXTENSIONS, detect_prior_root, load_stats, validate_npz


SOURCE_FILES = (
    "fspg_train_engine.py", "fspg_model.py", "fspg_encoder.py", "fspg_decoder.py",
    "fspg_modules.py", "fspg_dataset.py", "fspg_frequency_augmentation.py",
    "fspg_loss_legacy_utils.py", "fspg_loss_legacy.py", "fspg_teacher.py",
    "fspg_check_data.py", "fspg_train_config.py", "fspg_inference.py",
    "fspg_ablation_spatial.py",
    "fspg_loss.py", "fspg_train.py",
    "teacher/fspg_teacher_model.py", "teacher/fspg_teacher_unet.py",
    "teacher/fspg_teacher_encoder.py", "teacher/fspg_teacher_vmamba.py",
)
EXPECTED_COUNTS = {"train": 1472, "val": 184, "test": 185}
PRIOR_SOURCES = {
    "physics_parameter_spectral_prior", "prior_sar_relative_db",
    "generated_priorsar_relative_db_ablation",
}


def index_files(directory, suffixes):
    if not directory.is_dir():
        raise NotADirectoryError(directory)
    result = {}
    for path in sorted(directory.iterdir()):
        if path.is_file() and path.suffix.lower() in suffixes:
            if path.stem in result:
                raise ValueError(f"Duplicate stem {path.stem}: {directory}")
            result[path.stem] = path
    return result


def check_dataset(root, prior_name=None, expected_counts=None):
    expected_counts = EXPECTED_COUNTS if expected_counts is None else expected_counts
    prior = detect_prior_root(root, prior_name)
    input_stats = load_stats(root / "frequency_input_stats_train.json")
    target_stats = load_stats(root / "frequency_stats_train.json")
    report = {"dataset_root": str(root), "prior_name": prior.name, "splits": {}}
    seen = set()
    for split, expected_count in expected_counts.items():
        maps = {
            "real": index_files(root / "realSAR" / split, IMAGE_EXTENSIONS),
            "prior": index_files(prior / split, IMAGE_EXTENSIONS),
            "input": index_files(root / "frequency_input" / split, {".npz"}),
            "target": index_files(root / "frequency_prior" / split, {".npz"}),
        }
        stems = set(maps["real"])
        if len(stems) != expected_count:
            raise ValueError(f"{root.name} {split}: expected {expected_count}, found {len(stems)}")
        for label, mapping in maps.items():
            if set(mapping) != stems:
                raise ValueError(f"{split}/{label}: stems differ from realSAR")
        if seen & stems:
            raise ValueError(f"Image stems occur across splits: {sorted(seen & stems)[:8]}")
        seen.update(stems)
        if split != "test":
            for index, stem in enumerate(sorted(stems), 1):
                with Image.open(maps["real"][stem]) as image:
                    real_size = image.size
                with Image.open(maps["prior"][stem]) as image:
                    if image.size != real_size:
                        raise ValueError(f"{split}/{stem}: real/prior spatial mismatch")
                for label, statistics, sources in (
                    ("input", input_stats, PRIOR_SOURCES),
                    ("target", target_stats, {"real_sar_relative_db"}),
                ):
                    path = maps[label][stem]
                    validate_npz(path, *statistics, numerical=True, atol=2e-5, rtol=2e-5)
                    with np.load(path, allow_pickle=False) as archive:
                        metadata = json.loads(str(archive["metadata_json"].item()))
                        if metadata.get("source") not in sources:
                            raise ValueError(f"Wrong {label} source: {path}")
                        shape = archive["frequency_prior"].shape
                        if tuple(shape[-2:]) != real_size[::-1]:
                            raise ValueError(f"{split}/{stem}: {label} spatial mismatch")
                if index % 100 == 0 or index == len(stems):
                    print(f"Preflight {split}: {index}/{len(stems)}", flush=True)
        report["splits"][split] = {"count": len(stems), "stems": sorted(stems)}
    report["test_usage"] = "filenames/counts only; no test evaluation or model selection"
    return report


def build_command(args, root, output, teacher, prior_name):
    command = [
        sys.executable, "-X", "faulthandler", str(Path(__file__).with_name("fspg_train_engine.py")),
        "--dataset_root", str(root), "--output_dir", str(output),
        "--prior_name", prior_name,
        "--frequency_input_name", "frequency_input",
        "--frequency_target_name", "frequency_prior",
        "--frequency_stats", str(root / "frequency_stats_train.json"),
        "--architecture_version", getattr(args, "architecture_version", "local_v2"),
        "--refinement_version", getattr(args, "refinement_version", "legacy"),
        "--optimization_stage", "joint",
        "--frequency_mode", "enabled", "--loss_protocol", "fspg",
        "--teacher_checkpoint", str(teacher),
        "--teacher_source_dir", str(Path(__file__).resolve().parent / "teacher"),
        "--epochs", str(args.epochs), "--batch_size", "2", "--val_batch_size", "1",
        "--crop_size", "256", "--workers", "0",
        "--learning_rate", str(args.learning_rate), "--weight_decay", "1e-4",
        "--min_learning_rate", "1e-6", "--grad_clip", "1",
        "--lambda_l1", "5", "--lambda_ssim", "15", "--lambda_perceptual", "2",
        "--lambda_histogram", "1", "--lambda_auxiliary", "1",
        "--lambda_frequency_head", "0.02", "--lambda_frequency_consistency", "0",
        "--lambda_texture", "0", "--lambda_sea_speckle", "0",
        "--lambda_ship_core", "0", "--lambda_ship_ring", "0",
        "--lambda_kd_output", "1", "--lambda_kd_feature", "0.5",
        "--lambda_kd_refinement", "0.5", "--seed", "2026", "--device", "cuda",
        "--use_lsm", "--deterministic", "--no_amp", "--disable_cudnn",
        "--validate_before_training", "--save_every", "0",
    ]
    if getattr(args, "loss_protocol", "fspg") == "paper":
        command[command.index("--loss_protocol") + 1] = "paper"
        for flag in ("--lambda_l1", "--lambda_ssim", "--lambda_perceptual", "--lambda_histogram",
                     "--lambda_auxiliary", "--lambda_frequency_head", "--lambda_frequency_consistency",
                     "--lambda_texture", "--lambda_sea_speckle", "--lambda_ship_core", "--lambda_ship_ring",
                     "--lambda_kd_output", "--lambda_kd_feature", "--lambda_kd_refinement"):
            position = command.index(flag)
            del command[position:position + 2]
        command.remove("--use_lsm")
        for name, default in (("lambda_img", 1.0), ("lambda_f", 0.5), ("lambda_kd", 2.0)):
            command += ["--" + name, str(getattr(args, name, default))]
        if float(getattr(args, "lambda_kd", 2.0)) == 0:
            for flag in ("--teacher_checkpoint", "--teacher_source_dir"):
                position = command.index(flag)
                del command[position:position + 2]
    if getattr(args, "resume", None):
        command += ["--resume", str(args.resume.expanduser().resolve())]
    return command


def main(dataset="HRSID"):
    project = Path(__file__).resolve().parent
    profiles = {
        "HRSID": ("HRSID-OBB", EXPECTED_COUNTS),
        "RSDD": ("RSDD-SAR_aug700", {"train": 500, "val": 100, "test": 100}),
        "SSDD": ("SSDD", {"train": 912, "val": 114, "test": 114}),
    }
    folder, counts = profiles[dataset]
    source_files = SOURCE_FILES + ((f"fspg_train_{dataset.lower()}.py",)
                                   if dataset != "HRSID" else ())
    parser = argparse.ArgumentParser(description=f"{dataset}: random student initialization with a frozen teacher.")
    parser.add_argument("--dataset_root", type=Path, default=project / "datasets" / folder)
    parser.add_argument("--output_dir", type=Path,
                        default=project / f"runs/{dataset}_paper_v1")
    parser.add_argument("--teacher_checkpoint", type=Path,
                        default=(project / "teacherweight/HRSID/sgpmamba_teacher_256_best.pth"
                                 if dataset == "HRSID" else None),
                        help="RSDD/SSDD training requires an explicit teacher trained with the current split.")
    parser.add_argument("--prior_name", choices=("scattering", "priorSAR"), default=None)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--learning_rate", type=float, default=1e-3)
    parser.add_argument("--architecture_version", choices=("local_v2", "local_v3"), default="local_v3",
                        help="local_v3 adds M1; use a new output directory and retrain its metrics.")
    parser.add_argument("--refinement_version", choices=("legacy", "base_detail"), default="base_detail",
                        help="base_detail enables the manuscript's parallel refinement blocks.")
    parser.add_argument("--loss_protocol", choices=("fspg", "paper"), default="paper")
    parser.add_argument("--lambda_img", type=float, default=1.0)
    parser.add_argument("--lambda_f", type=float, default=0.5)
    parser.add_argument("--lambda_kd", type=float, default=2.0)
    parser.add_argument("--preflight_only", action="store_true")
    parser.add_argument("--resume", type=Path, default=None)
    args = parser.parse_args()
    if args.loss_protocol == "paper":
        weights = (args.lambda_img, args.lambda_f, args.lambda_kd)
        if any(not np.isfinite(value) or value < 0 for value in weights) or not any(weights):
            parser.error("Paper coefficients must be finite/non-negative with at least one positive value")
    needs_teacher = args.loss_protocol != "paper" or args.lambda_kd > 0
    if needs_teacher and args.teacher_checkpoint is None and not args.preflight_only:
        parser.error(f"--teacher_checkpoint is required for {dataset}; provide the {dataset} teacher, not the HRSID teacher")
    if args.epochs <= 0 or not np.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error("epochs and learning_rate must be positive and finite")
    root = args.dataset_root.expanduser().resolve()
    output = args.output_dir.expanduser().resolve()
    teacher = (args.teacher_checkpoint.expanduser().resolve()
               if args.teacher_checkpoint else project / f"teacherweight/{dataset}/TEACHER_REQUIRED.pth")
    if not args.preflight_only:
        if args.resume is not None and not args.resume.is_file():
            raise FileNotFoundError(args.resume)
        if args.resume is None and output.exists() and any(output.iterdir()):
            raise FileExistsError(f"Choose a NEW output directory: {output}")
        for path in ((teacher, project / "teacher/fspg_teacher_model.py") if needs_teacher else ()):
            if not path.is_file():
                raise FileNotFoundError(path)
        for name in source_files:
            if not (project / name).is_file():
                raise FileNotFoundError(project / name)
    print("Checking existing splits/priors; dataset files will not be changed.", flush=True)
    report = check_dataset(root, args.prior_name, expected_counts=counts)
    report["dataset"] = dataset
    command = build_command(args, root, output, teacher, report["prior_name"])
    print("Student initialization: RANDOM; frozen SGPMamba teacher: "
          + ("ENABLED" if needs_teacher else "DISABLED (lambda_kd=0)"), flush=True)
    print(shlex.join(command), flush=True)
    if args.preflight_only:
        print("Preflight passed. No training started and no output directory created.")
        return
    output.mkdir(parents=True, exist_ok=True)
    from datetime import datetime
    suffix = ("_resume_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f")) if args.resume else ""
    snapshot = output / ("source_snapshot" + suffix)
    snapshot.mkdir()
    for name in source_files:
        (snapshot / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(project / name, snapshot / name)
    for name in ("frequency_input_stats_train.json", "frequency_stats_train.json"):
        shutil.copy2(root / name, snapshot / name)
    report["source_sha256"] = {
        name: hashlib.sha256((snapshot / name).read_bytes()).hexdigest() for name in source_files
    }
    report["command"] = command
    report["student_initialization"] = "random (including spatial backbone)"
    report["teacher_checkpoint"] = str(teacher) if needs_teacher else None
    with (output / ("restart_manifest" + suffix + ".json")).open("w", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)
    env = os.environ.copy()
    env.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               PYTHONUNBUFFERED="1", PYTHONHASHSEED="2026")
    with (output / "train.log").open("a" if args.resume else "w", encoding="utf-8", buffering=1) as log:
        log.write(shlex.join(command) + "\n")
        with subprocess.Popen(command, cwd=project, env=env, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                              errors="replace", bufsize=1) as process:
            try:
                for line in process.stdout:
                    sys.stdout.write(line)
                    sys.stdout.flush()
                    log.write(line)
                return_code = process.wait()
            except KeyboardInterrupt:
                process.terminate()
                process.wait()
                raise
        if return_code:
            raise SystemExit(return_code)


if __name__ == "__main__":
    main()
