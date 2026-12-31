#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import cv2
import numpy as np
from PIL import Image

import fspg_evaluate_sar as shared


VERSION = "FSPG-local-ACF-SWD-Haar-directionalPSD-v2"


def keyed_rng(seed, *parts):
    text = json.dumps([int(seed), *parts], separators=(",", ":"), ensure_ascii=True)
    value = int.from_bytes(hashlib.sha256(text.encode("ascii")).digest()[:8], "little")
    return np.random.default_rng(value)


class LocalACF:
    def __init__(self, patch_size=32, max_lag=8, variance_epsilon=1e-12):
        if patch_size < 2 or not 1 <= max_lag < patch_size:
            raise ValueError("ACF requires 1 <= max_lag < patch_size")
        if not math.isfinite(variance_epsilon) or variance_epsilon <= 0:
            raise ValueError("variance_epsilon must be positive and finite")
        self.size = int(patch_size)
        self.lag = int(max_lag)
        self.epsilon = float(variance_epsilon)
        self.offsets = [(dy, dx) for dy in range(-max_lag, max_lag + 1)
                        for dx in range(-max_lag, max_lag + 1) if (dy, dx) != (0, 0)]
        self.indices = tuple(np.asarray(x) + patch_size - 1 for x in zip(*self.offsets))

    def descriptor(self, patch):
        values = np.asarray(patch, dtype=np.float64)
        if values.shape != (self.size, self.size) or not np.isfinite(values).all():
            raise ValueError("ACF patch shape/value mismatch")
        centered = values - values.mean()
        energy = float(np.square(centered).sum())
        variance = energy / values.size
        if variance <= self.epsilon:
            return np.zeros(len(self.offsets), dtype=np.float64), math.sqrt(variance), True
        fft_size = (2 * self.size - 1, 2 * self.size - 1)
        spectrum = np.fft.rfft2(centered, s=fft_size)
        correlation = np.fft.fftshift(np.fft.irfft2(spectrum * spectrum.conj(), s=fft_size))
        return correlation[self.indices] / energy, math.sqrt(variance), False


class HaarStatistics:
    directions = ("high_x", "high_y", "diagonal")
    statistics = ("squared_mean_abs", "variance", "mean_square_energy")

    def __init__(self, patch_size=32, levels=3, power_epsilon=1e-12):
        if (levels < 1 or patch_size % 2**levels or patch_size // 2**levels < 2):
            raise ValueError("Haar needs patch_size divisible by 2**wavelet_levels, coarsest subband >=2")
        if not math.isfinite(power_epsilon) or power_epsilon <= 0:
            raise ValueError("Spectral power epsilon must be positive and finite")
        self.size, self.levels, self.epsilon = int(patch_size), int(levels), float(power_epsilon)

    def decompose(self, patch):
        current = np.asarray(patch, dtype=np.float64)
        if current.shape != (self.size, self.size) or not np.isfinite(current).all():
            raise ValueError("Haar patch shape/value mismatch")
        details = []
        for _ in range(self.levels):
            a, b = current[::2, ::2], current[::2, 1::2]
            c, d = current[1::2, ::2], current[1::2, 1::2]
            details.append(((a-b+c-d)/2, (a+b-c-d)/2, (a-b-c+d)/2))
            current = (a+b+c+d)/2
        return current, details

    def descriptor(self, patch):
        _, details = self.decompose(patch)
        values = np.asarray([[[np.mean(np.abs(band))**2, np.var(band), np.mean(band**2)]
                              for band in scale] for scale in details], dtype=np.float64)
        return 10 * np.log10(values + self.epsilon), values


class DirectionalPSD:
    def __init__(self, patch_size=32, directions=4, edges=(0, 0.125, 0.25, 0.5), power_epsilon=1e-12):
        edges = np.asarray(edges, dtype=np.float64)
        if (patch_size < 8 or directions < 2 or directions > 16
                or len(edges) < 2 or not np.isfinite(edges).all()
                or edges[0] != 0 or edges[-1] != 0.5 or np.any(np.diff(edges) <= 0)):
            raise ValueError("Directional PSD requires 2..16 directions and increasing band edges from 0 to 0.5")
        if not math.isfinite(power_epsilon) or power_epsilon <= 0:
            raise ValueError("Spectral power epsilon must be positive and finite")
        self.size, self.directions, self.edges = int(patch_size), int(directions), edges
        self.epsilon = float(power_epsilon)
        self.window = np.outer(np.hanning(patch_size), np.hanning(patch_size))
        self.window_energy = np.square(self.window).sum()
        frequency = np.fft.fftfreq(patch_size)
        fy, fx = np.meshgrid(frequency, frequency, indexing="ij")
        radius = np.hypot(fx, fy)
        angles = np.mod(np.degrees(np.arctan2(fy, fx)), 180)
        width = 180 / directions
        angular_ids = np.floor((angles + width/2) / width).astype(int) % directions
        radial_ids = np.searchsorted(edges[1:], radius, side="left")
        self.valid = (radius > 0) & (radius <= 0.5)
        self.shape = (len(edges)-1, directions)
        self.ids = (radial_ids[self.valid]*directions + angular_ids[self.valid]).ravel()
        self.counts = np.bincount(self.ids, minlength=int(np.prod(self.shape))).reshape(self.shape)
        if np.any(self.counts == 0):
            raise ValueError("Empty radial/angular PSD cell: increase patch_size or reduce bands/directions")
        self.angle_centers = np.arange(directions, dtype=np.float64)*width

    def descriptor(self, patch):
        patch = np.asarray(patch, dtype=np.float64)
        if patch.shape != (self.size, self.size) or not np.isfinite(patch).all():
            raise ValueError("Directional PSD patch shape/value mismatch")
        spectrum = np.abs(np.fft.fft2((patch-patch.mean())*self.window))**2 / self.window_energy
        sums = np.bincount(self.ids, weights=spectrum[self.valid], minlength=int(np.prod(self.shape)))
        power = sums.reshape(self.shape) / self.counts
        return 10*np.log10(power+self.epsilon), power


def laplacian_pyramid(patch, levels):
    current = np.asarray(patch, dtype=np.float32)
    if current.ndim != 2 or not np.isfinite(current).all() or levels < 1:
        raise ValueError("Invalid pyramid input")
    bands = []
    for _ in range(levels - 1):
        if min(current.shape) < 4 or current.shape[0] % 2 or current.shape[1] % 2:
            raise ValueError("Pyramid input must remain even before downsampling")
        lower = cv2.pyrDown(current, borderType=cv2.BORDER_REFLECT_101)
        expanded = cv2.pyrUp(lower, dstsize=(current.shape[1], current.shape[0]))
        bands.append(current - expanded)
        current = lower
    return bands + [current]


def descriptor_schedule(parents, level, args, region):
    size = args.patch_size // (2**level)
    width = size - args.descriptor_size + 1
    per_parent = min(args.descriptors_per_patch, width * width)
    total = len(parents) * per_parent
    if not total:
        return [], total
    count = min(total, args.max_descriptors) if args.max_descriptors else total
    indices = np.sort(keyed_rng(args.seed, "pool", region, level).choice(total, count, replace=False))
    chosen = {}
    for index in indices:
        parent_id, slot = divmod(int(index), per_parent)
        chosen.setdefault(parent_id, []).append(slot)
    result = []
    for parent_id, slots in chosen.items():
        parent = parents[parent_id]
        coords = keyed_rng(args.seed, "locations", region, level,
                           parent["stem"], parent["y"], parent["x"]).choice(width * width, per_parent, replace=False)
        for slot in slots:
            y, x = divmod(int(coords[slot]), width)
            result.append({"parent_id": parent_id, "y": y, "x": x})
    return result, total


def random_directions(dimension, count, seed, region, level):
    values = keyed_rng(seed, "projections", region, level).normal(size=(dimension, count))
    return values / np.linalg.norm(values, axis=0, keepdims=True)


def sliced_wasserstein(reference, generated, directions, projection_batch=32):
    a, b = np.asarray(reference, dtype=np.float64), np.asarray(generated, dtype=np.float64)
    directions = np.asarray(directions, dtype=np.float64)
    if (a.ndim != 2 or a.shape != b.shape or a.shape[0] < 1 or directions.ndim != 2
            or directions.shape[0] != a.shape[1] or directions.shape[1] < 1
            or projection_batch < 1):
        raise ValueError("SWD needs matching nonempty [N,D] arrays and [D,K] directions")
    if not all(np.isfinite(x).all() for x in (a, b, directions)):
        raise ValueError("SWD inputs contain non-finite values")
    if not np.allclose(np.linalg.norm(directions, axis=0), 1, rtol=1e-6, atol=1e-8):
        raise ValueError("SWD projection directions must be unit L2 vectors")
    differences = []
    for start in range(0, directions.shape[1], projection_batch):
        projection = directions[:, start:start + projection_batch]
        real = np.sort(a @ projection, axis=0)
        fake = np.sort(b @ projection, axis=0)
        differences.extend(np.mean(np.abs(real - fake), axis=0).tolist())
    return float(np.mean(differences)), differences


def parser():
    result = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    def add(name, **kwargs):
        names = ["--" + name]
        if "_" in name:
            names.append("--" + name.replace("_", "-"))
        result.add_argument(*names, **kwargs)
    add("real_dir", type=Path, required=True)
    add("generated_dir", type=Path)
    add("method_name", default="FSPG-SAR")
    add("generated", action="append", type=shared.named_method, metavar="NAME=DIR")
    add("output_dir", type=Path, required=True)
    add("xml_dir", type=Path)
    add("mask_dir", type=Path)
    add("regions", nargs="+", choices=("land", "sea", "all"), default=["land", "sea"])
    add("eval_size", type=int, default=256,
        help="Common square evaluation grid; use 0 to require matching native dimensions.")
    add("patch_size", type=int, default=32)
    add("patch_stride", type=int, default=16)
    add("max_patches", type=int, default=128, help="Per image per region; 0 keeps all pure ROI patches.")
    add("roi_margin", type=int, default=2)
    add("ship_margin", type=int, default=3)
    add("acf_max_lag", type=int, default=8)
    add("variance_epsilon", type=float, default=1e-12)
    add("pyramid_levels", type=int, default=3)
    add("descriptor_size", type=int, default=7)
    add("descriptors_per_patch", type=int, default=4)
    add("max_descriptors", type=int, default=8192, help="Per region per scale; 0 keeps all candidates.")
    add("projections", type=int, default=128)
    add("projection_batch", type=int, default=32)
    add("seed", type=int, default=2026)
    add("wavelet_levels", type=int, default=3, help="Decimated orthonormal Haar detail scales; LL excluded from score.")
    add("psd_directions", type=int, default=4, help="Disjoint wave-vector sectors over 180 degrees.")
    add("psd_band_edges", type=float, nargs="+", default=[0, 0.125, 0.25, 0.5],
        help="Radial frequency edges in cycles/pixel, including 0 and 0.5.")
    add("spectral_epsilon", type=float, default=1e-12)
    add("land_value", type=int, default=180)
    add("sea_value", type=int, default=100)
    add("ship_value", type=int, default=255)
    add("ignore_value", type=int, default=0)
    add("obb_order", choices=("native", "rsdd"), default="native")
    add("angle_unit", choices=("radians", "degrees"), default="radians")
    add("recursive", action="store_true")
    add("legacy_names", action="store_true")
    add("overwrite", action="store_true")
    return result


def validate(args):
    if not (args.generated_dir or args.generated):
        raise ValueError("Provide --generated_dir or --generated NAME=DIR")
    if not args.method_name.strip():
        raise ValueError("method_name must be nonempty")
    if len(set(args.regions)) != len(args.regions) or ("all" in args.regions and len(args.regions) != 1):
        raise ValueError("Use land/sea without duplicates, or all alone")
    if args.regions != ["all"] and not (args.xml_dir or args.mask_dir):
        raise ValueError("Regional metrics require --xml_dir or --mask_dir; otherwise explicitly use --regions all")
    if args.patch_size < 8 or args.patch_stride < 1 or min(args.max_patches, args.max_descriptors) < 0:
        raise ValueError("Invalid patch size/stride or sampling limits")
    if args.pyramid_levels < 1 or args.patch_size % (2**(args.pyramid_levels - 1)):
        raise ValueError("patch_size must be divisible by 2**(pyramid_levels-1)")
    if args.descriptor_size < 3 or args.descriptor_size % 2 != 1:
        raise ValueError("descriptor_size must be an odd integer >=3")
    if args.patch_size // (2**(args.pyramid_levels - 1)) < args.descriptor_size:
        raise ValueError("Coarsest pyramid level is smaller than descriptor_size; use fewer levels or a larger parent patch")
    if min(args.descriptors_per_patch, args.projections, args.projection_batch) < 1:
        raise ValueError("Descriptor and projection counts must be positive")
    if min(args.roi_margin, args.ship_margin) < 0:
        raise ValueError("ROI margins must be nonnegative")
    if args.eval_size and args.eval_size < args.patch_size:
        raise ValueError("eval_size must fit a parent patch, or be 0 for native size")
    if len({args.land_value, args.sea_value, args.ship_value, args.ignore_value}) != 4:
        raise ValueError("Label mask values must be distinct")
    LocalACF(args.patch_size, args.acf_max_lag, args.variance_epsilon)
    HaarStatistics(args.patch_size, args.wavelet_levels, args.spectral_epsilon)
    DirectionalPSD(args.patch_size, args.psd_directions, args.psd_band_edges, args.spectral_epsilon)


def load_reference(path, xml_path, mask_path, args):
    image = shared.resize_gray(shared.read_gray(path), args.eval_size or None)
    masks = {name: np.zeros(image.shape, bool) for name in ("land", "sea", "ship")}
    if xml_path:
        masks, _ = shared.annotation(xml_path, image.shape, args.obb_order, args.angle_unit)
    if mask_path:
        supplied = shared.label_masks(mask_path, image.shape, args)
        supplied["ship"] |= masks["ship"]
        supplied["land"] &= ~supplied["ship"]
        supplied["sea"] &= ~(supplied["ship"] | supplied["land"])
        masks = supplied
    regions = shared.safe_regions(masks, image.shape, args)
    coords = {region: shared.patch_coordinates(mask, args.patch_size, args.patch_stride, args.max_patches)
              for region, mask in regions.items()}
    return image, coords


def write_csv(path, rows, fieldnames=None):
    with Path(path).open("w", encoding="utf-8-sig", newline="") as handle:
        fields = fieldnames or list(rows[0])
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def evaluate(args):
    cv2.setNumThreads(1)
    real = shared.file_index(args.real_dir, shared.EXTENSIONS, args.recursive)
    xml = shared.file_index(args.xml_dir, {".xml"}, args.recursive) if args.xml_dir else {}
    masks = shared.file_index(args.mask_dir, shared.EXTENSIONS, args.recursive) if args.mask_dir else {}
    for label, paths in (("XML", xml), ("mask", masks)):
        if paths and set(real) - set(paths):
            raise ValueError(f"Missing {label} stems: {sorted(set(real)-set(paths))[:8]}")
    methods = list(args.generated or [])
    if args.generated_dir:
        methods.append((args.method_name.strip(), args.generated_dir))
    if len({name for name, _ in methods}) != len(methods):
        raise ValueError("Method names must be unique")
    generated = {name: shared.match_generated(real, shared.file_index(directory, shared.EXTENSIONS, args.recursive), args.legacy_names)
                 for name, directory in methods}
    output = args.output_dir.expanduser().resolve()
    inputs = [args.real_dir, *(directory for _, directory in methods),
              *(path for path in (args.xml_dir, args.mask_dir) if path is not None)]
    if any(output == directory.expanduser().resolve() or output in directory.expanduser().resolve().parents
           or directory.expanduser().resolve() in output.parents for directory in inputs):
        raise ValueError("Keep output outside input directories and their ancestors")
    if output.exists() and any(output.iterdir()) and not args.overwrite:
        raise FileExistsError(f"Output is not empty: {output}; choose a new directory or use --overwrite")
    parents = {region: [] for region in args.regions}
    entries, positions = [], {}
    for stem, path in sorted(real.items()):
        image, coords = load_reference(path, xml.get(stem), masks.get(stem), args)
        positions[stem] = {}
        for region in args.regions:
            positions[stem][region] = []
            for y, x in coords[region]:
                parent_id = len(parents[region])
                parents[region].append({"stem": stem, "y": y, "x": x})
                positions[stem][region].append(parent_id)
        entry = {"stem": stem, "real": str(path), "real_sha256": shared.sha256(path),
                 "shape": list(image.shape), "generated": {}}
        if stem in xml:
            entry.update(xml=str(xml[stem]), xml_sha256=shared.sha256(xml[stem]))
        if stem in masks:
            entry.update(mask=str(masks[stem]), mask_sha256=shared.sha256(masks[stem]))
        entries.append(entry)
    if not any(parents.values()):
        raise ValueError("No pure ROI parent patches. Check region labels/margins; do not interpret missing regions as zero error")
    schedules, selections, descriptor_rows = {}, {}, []
    reference_descriptors = {}
    for region, region_parents in parents.items():
        selections[region] = {}
        for level in range(args.pyramid_levels):
            chosen, total = descriptor_schedule(region_parents, level, args, region)
            schedules[region, level] = {"selected": len(chosen), "candidates": total}
            reference_descriptors[region, level] = np.empty((len(chosen), args.descriptor_size**2), np.float32)
            for descriptor_id, item in enumerate(chosen):
                parent_id = item["parent_id"]
                selections[region].setdefault(parent_id, []).append((level, descriptor_id, item["y"], item["x"]))
                descriptor_rows.append({"region": region, "level": level,
                    "descriptor_id": descriptor_id, **region_parents[parent_id],
                    "descriptor_y": item["y"], "descriptor_x": item["x"], "descriptor_size": args.descriptor_size})
    fake_descriptors = {name: {key: np.empty_like(value) for key, value in reference_descriptors.items()} for name in generated}
    acf = LocalACF(args.patch_size, args.acf_max_lag, args.variance_epsilon)
    wavelet = HaarStatistics(args.patch_size, args.wavelet_levels, args.spectral_epsilon)
    dpsd = DirectionalPSD(args.patch_size, args.psd_directions, args.psd_band_edges, args.spectral_epsilon)
    wavelet_shape = (args.wavelet_levels, 3, 3)
    accum = {(name, region): {"n": 0, "acf_sum": 0.0, "real_std_sum": 0.0, "generated_std_sum": 0.0,
             "wavelet_sum": 0.0, "directional_psd_sum": 0.0,
             "wavelet_abs_diff": np.zeros(wavelet_shape),
             "wavelet_real_power": np.zeros(wavelet_shape), "wavelet_generated_power": np.zeros(wavelet_shape),
             "dpsd_squared_diff": np.zeros(dpsd.shape),
             "dpsd_real_power": np.zeros(dpsd.shape), "dpsd_generated_power": np.zeros(dpsd.shape),
             "flat_real": 0, "flat_generated": 0, "image_stems": set(),
             "real_acf": np.zeros(len(acf.offsets)), "generated_acf": np.zeros(len(acf.offsets)),
             "acf_abs_diff": np.zeros(len(acf.offsets))} for name in generated for region in args.regions}
    per_image = []

    def descriptors_into(patch, region, parent_id, destination):
        locations = selections[region].get(parent_id, [])
        if not locations:
            return
        pyramid = laplacian_pyramid(patch, args.pyramid_levels)
        size = args.descriptor_size
        for level, descriptor_id, y, x in locations:
            destination[region, level][descriptor_id] = pyramid[level][y:y+size, x:x+size].ravel()

    for index, entry in enumerate(entries, 1):
        stem = entry["stem"]
        image = shared.resize_gray(shared.read_gray(real[stem]), args.eval_size or None)
        real_patches = {}
        for region in args.regions:
            values = []
            for parent_id in positions[stem][region]:
                p = parents[region][parent_id]
                patch = image[p["y"]:p["y"]+args.patch_size, p["x"]:p["x"]+args.patch_size]
                values.append((parent_id, acf.descriptor(patch), wavelet.descriptor(patch), dpsd.descriptor(patch)))
                descriptors_into(patch, region, parent_id, reference_descriptors)
            real_patches[region] = values
        for name, paths in generated.items():
            path = paths[stem]
            fake = shared.resize_gray(shared.read_gray(path), args.eval_size or None)
            if fake.shape != image.shape:
                raise ValueError(f"Real/generated shape mismatch for {name}/{stem}; use a common --eval_size")
            entry["generated"][name] = {"path": str(path), "sha256": shared.sha256(path)}
            for region in args.regions:
                stats = accum[name, region]
                distances, real_stds, fake_stds = [], [], []
                wavelet_distances, directional_distances = [], []
                flat_real = flat_fake = 0
                for parent_id, (real_acf, real_std, real_flat), (real_wave_db, real_wave_power), (real_psd_db, real_psd_power) in real_patches[region]:
                    p = parents[region][parent_id]
                    patch = fake[p["y"]:p["y"]+args.patch_size, p["x"]:p["x"]+args.patch_size]
                    fake_acf, fake_std, fake_flat = acf.descriptor(patch)
                    diff = np.abs(fake_acf - real_acf)
                    distances.append(float(diff.mean()))
                    real_stds.append(real_std)
                    fake_stds.append(fake_std)
                    flat_real += int(real_flat)
                    flat_fake += int(fake_flat)
                    stats["real_acf"] += real_acf
                    stats["generated_acf"] += fake_acf
                    stats["acf_abs_diff"] += diff
                    fake_wave_db, fake_wave_power = wavelet.descriptor(patch)
                    wave_diff = np.abs(fake_wave_db - real_wave_db)
                    wavelet_distances.append(float(wave_diff.mean()))
                    stats["wavelet_abs_diff"] += wave_diff
                    stats["wavelet_real_power"] += real_wave_power
                    stats["wavelet_generated_power"] += fake_wave_power
                    fake_psd_db, fake_psd_power = dpsd.descriptor(patch)
                    psd_diff_square = (fake_psd_db-real_psd_db)**2
                    directional_distances.append(float(np.sqrt(psd_diff_square.mean())))
                    stats["dpsd_squared_diff"] += psd_diff_square
                    stats["dpsd_real_power"] += real_psd_power
                    stats["dpsd_generated_power"] += fake_psd_power
                    descriptors_into(patch, region, parent_id, fake_descriptors[name])
                n = len(distances)
                stats["n"] += n
                stats["acf_sum"] += sum(distances)
                stats["wavelet_sum"] += sum(wavelet_distances)
                stats["directional_psd_sum"] += sum(directional_distances)
                stats["real_std_sum"] += sum(real_stds)
                stats["generated_std_sum"] += sum(fake_stds)
                stats["flat_real"] += flat_real
                stats["flat_generated"] += flat_fake
                if n:
                    stats["image_stems"].add(stem)
                per_image.append({"method": name, "stem": stem, "region": region, "num_patches": n,
                    "D_ACF": float(np.mean(distances)) if n else None,
                    "D_Wavelet_db": float(np.mean(wavelet_distances)) if n else None,
                    "D_Directional_PSD_db": float(np.mean(directional_distances)) if n else None,
                    "mean_real_patch_std_01": float(np.mean(real_stds)) if n else None,
                    "mean_generated_patch_std_01": float(np.mean(fake_stds)) if n else None,
                    "flat_real_patches": flat_real, "flat_generated_patches": flat_fake})
        if index % 25 == 0 or index == len(entries):
            print(f"Extract ACF / SWD / Haar / directional PSD: {index}/{len(entries)}", flush=True)
    regional, scale_rows, acf_rows, summaries = [], [], [], []
    wavelet_rows, directional_rows = [], []
    for name in generated:
        for region in args.regions:
            stats = accum[name, region]
            n = stats["n"]
            distances = []
            for level in range(args.pyramid_levels):
                selection = schedules[region, level]
                score = None
                if selection["selected"]:
                    directions = random_directions(args.descriptor_size**2, args.projections, args.seed, region, level)
                    score, _ = sliced_wasserstein(reference_descriptors[region, level], fake_descriptors[name][region, level],
                                                  directions, args.projection_batch)
                    distances.append(score)
                scale_rows.append({"method": name, "region": region, "level": level,
                    "band_type": "coarsest_gaussian" if level == args.pyramid_levels-1 else "laplacian_detail",
                    "level_size": args.patch_size // 2**level,
                    "relative_pixel_spacing": 2**level, "candidate_descriptors": selection["candidates"],
                    "used_descriptors": selection["selected"], "SWD": score,
                    "SWD_x1000": score*1000 if score is not None else None})
            swd = float(np.mean(distances)) if distances else None
            regional.append({"method": name, "region": region, "num_patches": n,
                "num_images_with_patches": len(stats["image_stems"]), "D_ACF": stats["acf_sum"]/n if n else None,
                "MS_SWD": swd, "MS_SWD_x1000": swd*1000 if swd is not None else None,
                "D_Wavelet_db": stats["wavelet_sum"]/n if n else None,
                "D_Directional_PSD_db": stats["directional_psd_sum"]/n if n else None,
                "mean_real_patch_std_01": stats["real_std_sum"]/n if n else None,
                "mean_generated_patch_std_01": stats["generated_std_sum"]/n if n else None,
                "flat_real_patches": stats["flat_real"], "flat_generated_patches": stats["flat_generated"]})
            for k, (dy, dx) in enumerate(acf.offsets):
                acf_rows.append({"method": name, "region": region, "dy": dy, "dx": dx, "num_patches": n,
                    "mean_real_acf": stats["real_acf"][k]/n if n else None,
                    "mean_generated_acf": stats["generated_acf"][k]/n if n else None,
                    "mean_absolute_acf_difference": stats["acf_abs_diff"][k]/n if n else None})
            for level in range(args.wavelet_levels):
                for orientation, direction in enumerate(wavelet.directions):
                    for statistic, label in enumerate(wavelet.statistics):
                        k = (level, orientation, statistic)
                        real_power = stats["wavelet_real_power"][k]/n if n else None
                        fake_power = stats["wavelet_generated_power"][k]/n if n else None
                        wavelet_rows.append({"method": name, "region": region, "num_patches": n,
                            "level": level+1, "subband_size": args.patch_size//2**(level+1),
                            "direction": direction, "statistic": label,
                            "mean_real_power_statistic": real_power, "mean_generated_power_statistic": fake_power,
                            "mean_absolute_db_error": stats["wavelet_abs_diff"][k]/n if n else None,
                            "ratio_of_mean_statistics_db": 10*math.log10((fake_power+args.spectral_epsilon)/(real_power+args.spectral_epsilon)) if n else None})
            for band in range(dpsd.shape[0]):
                for direction in range(dpsd.shape[1]):
                    k = (band, direction)
                    real_power = stats["dpsd_real_power"][k]/n if n else None
                    fake_power = stats["dpsd_generated_power"][k]/n if n else None
                    directional_rows.append({"method": name, "region": region, "num_patches": n,
                        "band": band+1, "radial_lower_exclusive": float(dpsd.edges[band]),
                        "radial_upper_inclusive": float(dpsd.edges[band+1]),
                        "wave_vector_angle_degrees": float(dpsd.angle_centers[direction]),
                        "angle_width_degrees": 180/args.psd_directions,
                        "frequency_cells": int(dpsd.counts[k]),
                        "mean_real_power": real_power, "mean_generated_power": fake_power,
                        "paired_patch_db_rmse": math.sqrt(stats["dpsd_squared_diff"][k]/n) if n else None,
                        "ratio_of_mean_power_db": 10*math.log10((fake_power+args.spectral_epsilon)/(real_power+args.spectral_epsilon)) if n else None})
        selected = [row for row in regional if row["method"] == name and row["num_patches"]]
        total = sum(row["num_patches"] for row in selected)
        global_swd = sum(row["MS_SWD"]*row["num_patches"] for row in selected)/total
        summaries.append({"method": name, "num_pairs": len(real), "num_texture_patches": total,
            "D_ACF": sum(row["D_ACF"]*row["num_patches"] for row in selected)/total,
            "MS_SWD": global_swd, "MS_SWD_x1000": 1000*global_swd,
            "D_Wavelet_db": sum(row["D_Wavelet_db"]*row["num_patches"] for row in selected)/total,
            "D_Directional_PSD_db": sum(row["D_Directional_PSD_db"]*row["num_patches"] for row in selected)/total,
            "flat_real_patches": sum(row["flat_real_patches"] for row in selected),
            "flat_generated_patches": sum(row["flat_generated_patches"] for row in selected)})
    for entry in entries:
        for field in ("real", "xml", "mask"):
            if field in entry and shared.sha256(Path(entry[field])) != entry[field+"_sha256"]:
                raise ValueError(f"Input changed during evaluation: {entry[field]}")
        for info in entry["generated"].values():
            if shared.sha256(Path(info["path"])) != info["sha256"]:
                raise ValueError(f"Generated image changed during evaluation: {info['path']}")
    output.mkdir(parents=True, exist_ok=True)
    patch_rows = [{"region": region, "parent_id": index, **parent, "size": args.patch_size}
                  for region, rows in parents.items() for index, parent in enumerate(rows)]
    write_csv(output / "metrics_summary.csv", summaries)
    write_csv(output / "texture_by_region.csv", regional)
    write_csv(output / "acf_per_image.csv", per_image)
    write_csv(output / "texture_per_image.csv", per_image)
    write_csv(output / "acf_by_lag.csv", acf_rows)
    write_csv(output / "swd_by_scale.csv", scale_rows)
    write_csv(output / "wavelet_by_subband.csv", wavelet_rows)
    write_csv(output / "directional_psd_by_band.csv", directional_rows)
    write_csv(output / "patch_manifest.csv", patch_rows)
    write_csv(output / "descriptor_manifest.csv", descriptor_rows)
    protocol = {"metric_protocol": VERSION, "settings": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items() if k != "generated"},
        "directions": "lower is better for all four metrics; MS_SWD_x1000 is display scaling only",
        "image_preprocessing": "8-bit PIL grayscale /255; common grid uses AREA for downsampling, LINEAR for upsampling; no contrast normalization",
        "acf": {"normalization": "demeaned linear correlation / total centered energy; no circular wrap or overlap correction",
                "distance": "MAE over the full square signed lag grid excluding (0,0); then mean over paired parent patches",
                "flat_patch": "zero sidelags if variance<=variance_epsilon; included and counted",
                "interpretation": "normalized ACF describes correlation shape, not absolute texture amplitude"},
        "ms_swd": {"pyramid": "OpenCV pyrDown/pyrUp, binomial Gaussian, reflected boundaries within each pure ROI parent patch",
                   "levels": "L-1 Laplacian details plus coarsest Gaussian; descriptor_size**2 grayscale coefficients",
                   "normalization": "RAW coefficients; no per-image, per-patch or per-set normalization",
                   "sampling": "reference-geometry-only candidate positions; fixed shared subsample per region/scale",
                   "projection": "unit L2 Gaussian directions, shared across methods",
                   "distance": "mean empirical 1D W1 over projections; equal mean over levels per region",
                   "overall": "parent-patch-count-weighted mean of regional MS_SWD (not pooled-region SWD)",
                   "reference": "Karras et al., Progressive Growing of GANs, ICLR 2018, arXiv:1710.10196",
                   "adaptation": "local grayscale ROI patch pyramids and raw coefficients: NOT a numeric reproduction of the original normalized full-image SWD"},
        "wavelet": {"transform": "orthonormal 2D decimated Haar, no padding; recurse through LL; LL excluded from score",
                    "filters": "LL=(a+b+c+d)/2, high_x=(a-b+c-d)/2, high_y=(a+b-c-d)/2, diagonal=(a-b-c+d)/2; a,b/c,d are even-odd 2x2 entries",
                    "statistics": list(wavelet.statistics),
                    "db": "10log10(power_statistic+spectral_epsilon)",
                    "distance": "mean absolute dB error across levels, three directions, three statistics per paired patch; then average patches",
                    "interpretation": "project-defined subband statistic distance; not full wavelet coefficient distributions or a universal published score"},
        "directional_psd": {"window": "demean then 2D symmetric Hann; abs(FFT2)**2 / sum(window**2)",
                            "cells": "disjoint radial bands and nearest-center angular sectors folded modulo 180deg; include 0<radius<=0.5",
                            "band_assignment": "lower exclusive / upper inclusive, so radial boundary samples appear in the lower band",
                            "angle_assignment": "nearest center with half-sector ties towards increasing angle; row axis increases downwards",
                            "orientation": "Fourier wave-vector angle, perpendicular to corresponding spatial stripe direction",
                            "distance": "RMSE of dB mean cell powers per paired patch, equal weight across cells; then average patches",
                            "normalization": "no total power / contrast normalization; mean cell power rather than sum avoids unequal cell count scaling",
                            "interpretation": "project-defined directional extension of PSD; diagnostic ratios of mean power are not the score"},
        "versions": {"numpy": np.__version__, "opencv": cv2.__version__, "pillow": Image.__version__},
        "source_sha256": {"fspg_evaluate_texture.py": shared.sha256(Path(__file__)), "fspg_evaluate_sar.py": shared.sha256(Path(shared.__file__))},
        "limitations": ["Overlapping patches are not independent images; inspect region image counts.",
            "ACF normalization removes offset and amplitude information; inspect patch std and flat counts.",
            "MS-SWD is a finite-sample local descriptor distribution distance, not a coastline/ship localization metric.",
            "XML boxes define ROI support, not verified pixelwise terrain labels."], "images": entries}
    shared.write_json(output / "metrics_summary.json", {"metric_protocol": VERSION, "results": summaries, "by_region": regional})
    shared.write_json(output / "protocol.json", protocol)
    print(json.dumps(summaries, ensure_ascii=False, indent=2, allow_nan=False))
    for region in args.regions:
        n = len(parents[region])
        print(f"{region}: {n} parent patches from {sum(bool(positions[stem][region]) for stem in positions)} images", flush=True)
    print(f"Saved ACF / MS-SWD / wavelet / directional PSD metrics: {output}", flush=True)
    return summaries, regional


def main(argv=None):
    args = parser().parse_args(argv)
    validate(args)
    return evaluate(args)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, FileNotFoundError, FileExistsError, NotADirectoryError, ET.ParseError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        sys.exit(2)
