#!/usr/bin/env python3
"""Prepare released, already-split SAR datasets without changing their splits."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import sys

SPLITS = ("train", "val", "test")
COUNTS = {"HRSID": (1472, 184, 185), "SSDD": (912, 114, 114), "RSDD": (500, 100, 100)}
EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
PROJECT = Path(__file__).resolve().parent


def parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--dataset_root", required=True, type=Path)
    p.add_argument("--dataset", choices=(*COUNTS, "custom"), required=True)
    p.add_argument("--land_q", type=float, default=0.5, help="Normalized paper roughness in [0,1].")
    p.add_argument("--sea_q", type=float, default=0.5, help="Normalized paper roughness in [0,1].")
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--skip_glcm", action="store_true", help="Defer train-only GLCM calibration.")
    p.add_argument("--overwrite", action="store_true", help="Regenerate derived products; never modify RealSAR/XML.")
    p.add_argument("--dry_run", action="store_true", help="Validate input inventory and print commands; write nothing.")
    return p


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def inventory(root, dataset):
    """Return immutable input hashes; reject ambiguous or overlapping stems."""
    annotations = root / "Annotations"
    if not annotations.is_dir():
        raise FileNotFoundError(annotations)
    xml = {}
    for path in sorted(annotations.rglob("*")):
        if path.is_file() and path.suffix.lower() == ".xml":
            if path.stem in xml:
                raise ValueError(f"Duplicate annotation stem: {path.stem}")
            xml[path.stem] = path
    hashes, seen, split_counts = {}, set(), {}
    for i, split in enumerate(SPLITS):
        folder = root / "realSAR" / split
        if not folder.is_dir():
            raise FileNotFoundError(folder)
        images = [p for p in sorted(folder.iterdir()) if p.is_file() and p.suffix.lower() in EXTENSIONS]
        names = [p.stem for p in images]
        if len(set(names)) != len(names) or seen.intersection(names):
            raise ValueError(f"Duplicate image stems within/across splits: {split}")
        if not images:
            raise ValueError(f"Empty split: {folder}")
        if dataset in COUNTS and len(images) != COUNTS[dataset][i]:
            raise ValueError(f"{dataset}/{split}: expected {COUNTS[dataset][i]}, found {len(images)}")
        for path in images:
            if path.stem not in xml:
                raise FileNotFoundError(f"No XML for {path.name}")
            for source in (path, xml[path.stem]):
                hashes[source.relative_to(root).as_posix()] = sha256(source)
        seen.update(names)
        split_counts[split] = len(images)
    return {"counts": split_counts, "input_sha256": hashes}


def commands(args, root):
    prior = [sys.executable, str(PROJECT / "fspg_prior.py")]
    generate = prior + ["--img_dir", str(root / "realSAR"), "--xml_dir", str(root / "Annotations"),
        "--output_dir", str(root), "--preserve_split_layout", "--prior_model", "physics_spectral",
        "--frequency_source", "real", "--frequency_normalization", "none", "--roughness_assignment", "fixed",
        "--land_roughness_q", str(args.land_q * 100), "--sea_roughness_q", str(args.sea_q * 100),
        "--fft_window", "64", "--fft_stride", "16", "--seed", str(args.seed)]
    if args.overwrite:
        generate.append("--overwrite")
    result = [("generate", generate)]
    for modality, filename in (("frequency_input", "frequency_input_stats_train.json"),
                               ("frequency_prior", "frequency_stats_train.json")):
        stats = root / filename
        result += [("fit_" + modality, prior + ["--fit_frequency_stats", str(root / modality / "train"),
                                                "--stats_output", str(stats)]),
                   ("apply_" + modality, prior + ["--apply_frequency_stats", str(stats), "--frequency_prior_dirs",
                                                    *[str(root / modality / split) for split in SPLITS]])]
    result.append(("check", [sys.executable, str(PROJECT / "fspg_check_data.py"), "--dataset_root", str(root)]))
    if not args.skip_glcm:
        result.append(("fit_glcm", [sys.executable, str(PROJECT / "fspg_evaluate_sar.py"),
            "--real_dir", str(root / "realSAR/train"), "--xml_dir", str(root / "Annotations"), "--recursive",
            "--forbidden_dir", str(root / "realSAR/val"), "--forbidden_dir", str(root / "realSAR/test"),
            "--fit_glcm_stats", str(root / "glcm_stats_train.json"), "--eval_size", "256",
            "--regions", "land", "sea", "--patch_size", "32", "--patch_stride", "16"]))
    return result


def main():
    p = parser()
    args = p.parse_args()
    if not 0 <= args.land_q <= 1 or not 0 <= args.sea_q <= 1:
        p.error("land_q and sea_q must be finite and in [0,1]")
    if not 0 <= args.seed <= 2**32 - 1:
        p.error("seed must be in [0,2**32-1]")
    root = args.dataset_root.expanduser().resolve()
    inputs = inventory(root, args.dataset)
    plan = commands(args, root)
    config = {"dataset": args.dataset, "land_q": args.land_q, "sea_q": args.sea_q,
              "seed": args.seed, "prior_model": "physics_spectral", "fft_window": 64, "fft_stride": 16}
    config["preparation_code_sha256"] = {name: sha256(PROJECT / name) for name in
        ("fspg_prepare.py", "fspg_prior.py", "fspg_check_data.py", "fspg_evaluate_sar.py")}
    manifest = root / "fspg_preparation.json"
    if manifest.exists() and not args.overwrite:
        saved = json.loads(manifest.read_text(encoding="utf-8"))
        if saved["configuration"] != config or saved["inputs"] != inputs:
            raise ValueError("Inputs/settings changed since preparation. Use a separate dataset copy or explicit --overwrite.")
    elif not args.overwrite:
        for name in ("scattering", "frequency_input", "frequency_prior"):
            path = root / name
            if path.is_dir() and any(path.iterdir()):
                raise FileExistsError(f"Untracked derived products at {path}. Use a clean archive or explicit --overwrite.")
    print(json.dumps({"dataset": args.dataset, "counts": inputs["counts"], "configuration": config}, indent=2))
    for stage, command in plan:
        print(f"[{stage}] {shlex.join(command)}", flush=True)
    if args.dry_run:
        return
    report = {"configuration": config, "inputs": inputs, "status": "running", "completed_stages": [],
              "commands": dict(plan), "statistics_scope": "training_set_only"}
    manifest.write_text(json.dumps(report, indent=2), encoding="utf-8")
    logs = root / "fspg_preparation_logs"
    logs.mkdir(exist_ok=True)
    try:
        for stage, command in plan:
            print(f"Running {stage} (log: {logs / (stage + '.log')})", flush=True)
            with (logs / (stage + ".log")).open("w", encoding="utf-8") as handle:
                result = subprocess.run(command, cwd=PROJECT, stdout=handle, stderr=subprocess.STDOUT)
            if result.returncode:
                raise RuntimeError(f"{stage} exited {result.returncode}; see {logs / (stage + '.log')}")
            report["completed_stages"].append(stage)
            manifest.write_text(json.dumps(report, indent=2), encoding="utf-8")
        if inventory(root, args.dataset) != inputs:
            raise RuntimeError("RealSAR/XML input hashes changed during preparation")
        report["status"] = "complete"
    except BaseException as error:
        report["status"], report["error"] = "interrupted_or_failed", str(error)
        raise
    finally:
        manifest.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Prepared {root}; original images, annotations and split membership preserved.")


if __name__ == "__main__":
    main()
