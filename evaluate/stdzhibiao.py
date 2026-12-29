#!/usr/bin/env python3
"""Local GLCM/PSD distances and fixed CA-CFAR small-ship detectability.

Requires Python >= 3.9, numpy, Pillow, scipy and opencv-python(-headless).
See README_STDZHIBIAO.md for formulas, calibration and server commands.
This module deliberately does not import the model, torch or prior.py.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import binary_dilation, binary_erosion, uniform_filter


VERSION = "FSPG-local-texture-CACFAR-v2"
TEXTURE_VERSION = "FSPG-local-texture-CACFAR-v1"
EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
FEATURES = ("contrast", "homogeneity", "correlation")
RESAMPLING = getattr(Image, "Resampling", Image)


@dataclass
class Ship:
    mask: np.ndarray
    annotation_area: float


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def file_index(directory: Path, suffixes, recursive=False) -> Dict[str, Path]:
    if not directory.is_dir():
        raise NotADirectoryError(str(directory))
    result = {}
    iterator = directory.rglob("*") if recursive else directory.iterdir()
    for path in sorted(iterator):
        if path.is_file() and path.suffix.lower() in suffixes:
            key = path.stem.casefold()
            if key in result:
                raise ValueError(f"Duplicate stem {key!r}: {result[key]} / {path}")
            result[key] = path.resolve()
    if not result:
        raise ValueError(f"No matching files in {directory}")
    return result


def match_generated(real, generated, legacy_names=False):
    mapped = {}
    for key, path in generated.items():
        # RSDD sample IDs contain '_2_': exact stem always takes priority.
        if legacy_names and key not in real and "_2_" in key:
            candidate = key.split("_2_", 1)[1]
            if candidate in real:
                key = candidate
        if key in mapped:
            raise ValueError(f"Multiple generated images map to {key!r}")
        mapped[key] = path
    if set(real) != set(mapped):
        raise ValueError(
            f"Image sets differ: missing={sorted(set(real)-set(mapped))[:8]}, "
            f"extra={sorted(set(mapped)-set(real))[:8]}"
        )
    return mapped


def read_gray(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        if image.mode in ("I", "F") or image.mode.startswith("I;16"):
            raise ValueError(f"Expected 8-bit display imagery, got {image.mode}: {path}")
        return np.asarray(image.convert("L"), dtype=np.float64) / 255.0


def resize_gray(image: np.ndarray, size: int) -> np.ndarray:
    if size is None or image.shape == (size, size):
        return image
    interpolation = (
        cv2.INTER_AREA if min(image.shape) >= size else cv2.INTER_LINEAR
    )
    return cv2.resize(image, (size, size), interpolation=interpolation)


def annotation(xml_path: Path, shape, obb_order="native", angle_unit="radians"):
    """Rasterize original-coordinate corners before anisotropic scaling.

    Same zero-based HBB convention and OpenCV OBB rasterization as the
    existing SGP-Lite tebiezhibiao.py. Only explicit land/sea annotation
    supports are used for texture ROIs; unlabeled pixels are not guessed.
    """
    root = ET.parse(xml_path).getroot()
    source_w = float(root.findtext("size/width", "0"))
    source_h = float(root.findtext("size/height", "0"))
    if not np.isfinite([source_w, source_h]).all() or min(source_w, source_h) <= 0:
        raise ValueError(f"Missing/invalid XML <size>: {xml_path}")
    height, width = shape
    sx, sy = width / source_w, height / source_h
    masks = {key: np.zeros(shape, bool) for key in ("land", "sea", "ship")}
    ships = []
    for obj in root.findall("object"):
        name = (obj.findtext("name", "") or "").strip().lower()
        name = {"ground": "land"}.get(name, name)
        if name not in masks:
            continue
        rotated, box = obj.find("robndbox"), obj.find("bndbox")
        mask = np.zeros(shape, np.uint8)
        if rotated is not None:
            cx, cy, bw, bh, angle = [
                float(rotated.findtext(key, "0")) for key in ("cx", "cy", "w", "h", "angle")
            ]
            if not np.isfinite([cx, cy, bw, bh, angle]).all() or min(bw, bh) <= 0:
                raise ValueError(f"Invalid rotated box in {xml_path}")
            if obb_order == "rsdd":
                bw, bh = bh, bw
            if angle_unit == "radians":
                angle = math.degrees(angle)
            points = cv2.boxPoints(((cx, cy), (bw, bh), angle)).astype(np.float64)
            points *= (sx, sy)
            cv2.fillPoly(mask, [np.rint(points).astype(np.int32)], 1)
            area = bw * bh
        elif box is not None:
            x0, y0, x1, y1 = [float(box.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax")]
            if not np.isfinite([x0, y0, x1, y1]).all() or x1 <= x0 or y1 <= y0:
                raise ValueError(f"Invalid horizontal box in {xml_path}")
            left, right = np.clip([math.floor(x0 * sx), math.ceil(x1 * sx)], 0, width)
            top, bottom = np.clip([math.floor(y0 * sy), math.ceil(y1 * sy)], 0, height)
            mask[top:bottom, left:right] = 1
            area = (x1 - x0) * (y1 - y0)
        else:
            raise ValueError(f"Recognized object {name!r} has no supported box: {xml_path}")
        if not mask.any():
            raise ValueError(f"Recognized object {name!r} lies outside evaluation grid: {xml_path}")
        mask = mask.astype(bool)
        masks[name] |= mask
        if name == "ship":
            ships.append(Ship(mask, area))
    masks["land"] &= ~masks["ship"]
    masks["sea"] &= ~(masks["land"] | masks["ship"])
    return masks, ships


def label_masks(path: Path, shape, args):
    with Image.open(path) as image:
        array = np.asarray(image)
        if array.ndim == 3:
            if array.shape[2] < 3 or not np.all(array[..., :3] == array[..., :1]):
                raise ValueError(f"Expected grayscale class IDs, not a color mask: {path}")
            array = array[..., 0]
        if array.ndim != 2:
            raise ValueError(f"Invalid label-mask dimensions: {path}")
        allowed = [args.land_value, args.sea_value, args.ship_value, args.ignore_value]
        unknown = np.setdiff1d(np.unique(array), allowed)
        if unknown.size:
            raise ValueError(f"Unknown mask values {unknown[:12].tolist()} in {path}")
        if array.shape != shape:
            array = np.asarray(Image.fromarray(array).resize((shape[1], shape[0]), RESAMPLING.NEAREST))
    return {
        key: array == value for key, value in (
            ("land", args.land_value), ("sea", args.sea_value), ("ship", args.ship_value)
        )
    }


def safe_regions(masks, shape, args):
    margin = args.ship_margin
    ship = masks["ship"]
    if margin:
        ship = binary_dilation(ship, structure=np.ones((2 * margin + 1,) * 2, bool))
    result = {}
    for region in args.regions:
        valid = np.ones(shape, bool) if region == "all" else masks[region].copy()
        valid &= ~ship
        if args.roi_margin:
            valid = binary_erosion(valid, structure=np.ones((2 * args.roi_margin + 1,) * 2, bool))
        result[region] = valid
    return result


def patch_coordinates(mask: np.ndarray, size: int, stride: int, limit: int):
    height, width = mask.shape
    if min(height, width) < size:
        return []
    def starts(length):
        return sorted(set(range(0, length - size + 1, stride)) | {length - size})
    integral = np.pad(mask.astype(np.int64), ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    coordinates = []
    for y in starts(height):
        for x in starts(width):
            total = integral[y + size, x + size] - integral[y, x + size] - integral[y + size, x] + integral[y, x]
            if total == size * size:
                coordinates.append((y, x))
    if limit and len(coordinates) > limit:
        coordinates = [coordinates[i] for i in np.linspace(0, len(coordinates) - 1, limit, dtype=int)]
    return coordinates


def glcm_features(patch, levels, distances, angles):
    """Symmetric, normalized GLCM; average descriptors over offsets."""
    quantized = np.minimum((patch * levels).astype(np.int64), levels - 1)
    height, width = patch.shape
    ii, jj = np.indices((levels, levels), dtype=np.float64)
    features = []
    for distance in distances:
        for angle in angles:
            dy = int(np.rint(distance * math.sin(math.radians(angle))))
            dx = int(np.rint(distance * math.cos(math.radians(angle))))
            y0, y1 = max(0, -dy), min(height, height - dy)
            x0, x1 = max(0, -dx), min(width, width - dx)
            a = quantized[y0:y1, x0:x1]
            b = quantized[y0 + dy:y1 + dy, x0 + dx:x1 + dx]
            if not a.size:
                raise ValueError("GLCM offset does not fit patch")
            counts = np.bincount((a * levels + b).ravel(), minlength=levels * levels).reshape(levels, levels)
            p = (counts + counts.T).astype(np.float64)
            p /= p.sum()
            contrast = np.sum((ii - jj) ** 2 * p)
            homogeneity = np.sum(p / (1.0 + (ii - jj) ** 2))
            mx, my = np.sum(ii * p), np.sum(jj * p)
            vx, vy = np.sum((ii - mx) ** 2 * p), np.sum((jj - my) ** 2 * p)
            correlation = np.sum((ii - mx) * (jj - my) * p) / math.sqrt(vx * vy) if min(vx, vy) > 1e-15 else 1.0
            features.append((contrast, homogeneity, correlation))
    return np.mean(features, axis=0)


class RadialPSD:
    def __init__(self, size, epsilon):
        self.window = np.outer(np.hanning(size), np.hanning(size))
        self.window_energy = np.square(self.window).sum()
        frequencies = np.fft.fftfreq(size)
        fy, fx = np.meshgrid(frequencies, frequencies, indexing="ij")
        radius = np.hypot(fx, fy)
        # Nonzero bins, unit width 1/size cycles/pixel, full circles <= Nyquist.
        bins = np.rint(radius * size).astype(int)
        self.valid = (radius > 0) & (radius <= 0.5) & (bins > 0)
        self.ids = bins[self.valid] - 1
        self.bins = size // 2
        self.counts = np.bincount(self.ids, minlength=self.bins)
        if np.any(self.counts == 0):
            raise ValueError("Empty radial frequency bin; choose a larger patch size")
        self.frequency = np.bincount(self.ids, weights=radius[self.valid], minlength=self.bins) / self.counts
        self.epsilon = epsilon

    def spectrum(self, patch):
        centered = (patch - patch.mean()) * self.window
        power = np.abs(np.fft.fft2(centered)) ** 2 / self.window_energy
        return np.bincount(self.ids, weights=power[self.valid], minlength=self.bins) / self.counts

    def distance(self, reference, generated):
        delta_db = 10.0 * (np.log10(generated + self.epsilon) - np.log10(reference + self.epsilon))
        return float(np.sqrt(np.mean(delta_db ** 2)))


def ca_cfar(image, pfa, guard_radius, training_radius):
    """Same reflect padding and exponential-clutter multiplier as SPG-Lite."""
    outer_size, guard_size = 2 * training_radius + 1, 2 * guard_radius + 1
    cells = outer_size ** 2 - guard_size ** 2
    outer = uniform_filter(image, size=outer_size, mode="reflect") * outer_size ** 2
    guard = uniform_filter(image, size=guard_size, mode="reflect") * guard_size ** 2
    noise = np.maximum((outer - guard) / cells, 1e-12)
    alpha = cells * (pfa ** (-1.0 / cells) - 1.0)
    return image > alpha * noise


def read_pd_gray(path):
    """Keep SPG-Lite's float32 grayscale conversion for detector parity."""
    with Image.open(path) as image:
        if image.mode in ("I", "F") or image.mode.startswith("I;16"):
            raise ValueError(f"Expected 8-bit display imagery, got {image.mode}: {path}")
        return np.asarray(image.convert("L"), dtype=np.float32) / 255.0


def pd_ships(xml_path, shape, obb_order, angle_unit="radians"):
    """Standalone SPG-Lite ship rasterization, including float32 corners.

    Keep this separate from float64 texture ROI geometry. Empty out-of-frame
    boxes are skipped, as in the original detector evaluation.
    """
    root = ET.parse(xml_path).getroot()
    source_w, source_h = float(root.findtext("size/width", "0")), float(root.findtext("size/height", "0"))
    if not np.isfinite([source_w, source_h]).all() or min(source_w, source_h) <= 0:
        raise ValueError(f"Invalid XML size: {xml_path}")
    height, width = shape
    sx, sy = width / source_w, height / source_h
    ships = []
    for obj in root.findall("object"):
        if (obj.findtext("name", "") or "").strip().lower() != "ship":
            continue
        rotated, box = obj.find("robndbox"), obj.find("bndbox")
        mask = np.zeros(shape, np.uint8)
        if rotated is not None:
            cx, cy = float(rotated.findtext("cx")), float(rotated.findtext("cy"))
            bw = float(rotated.findtext("h" if obb_order == "rsdd" else "w"))
            bh = float(rotated.findtext("w" if obb_order == "rsdd" else "h"))
            angle = float(rotated.findtext("angle", "0"))
            if not np.isfinite([cx, cy, bw, bh, angle]).all() or min(bw, bh) <= 0:
                raise ValueError(f"Invalid ship OBB: {xml_path}")
            if angle_unit == "radians":
                angle = math.degrees(angle)
            points = cv2.boxPoints(((cx, cy), (bw, bh), angle))
            points[:, 0] *= sx
            points[:, 1] *= sy
            cv2.fillPoly(mask, [np.rint(points).astype(np.int32)], 1)
            area = bw * bh
        elif box is not None:
            x0, y0, x1, y1 = [float(box.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax")]
            if not np.isfinite([x0, y0, x1, y1]).all():
                raise ValueError(f"Invalid ship HBB: {xml_path}")
            left, right = np.clip([math.floor(x0 * sx), math.ceil(x1 * sx)], 0, width)
            top, bottom = np.clip([math.floor(y0 * sy), math.ceil(y1 * sy)], 0, height)
            if right > left and bottom > top:
                mask[top:bottom, left:right] = 1
            area = abs((x1 - x0) * (y1 - y0))
        else:
            continue
        if mask.any():
            ships.append(Ship(mask.astype(bool), area))
    return ships


def pd_pair(real_path, generated_path, args):
    reference = resize_gray(read_pd_gray(real_path), args.eval_size)
    generated = resize_gray(read_pd_gray(generated_path), args.eval_size)
    if reference.shape != generated.shape:
        if not args.resize_generated_to_real:
            raise ValueError(f"Size mismatch: real={reference.shape}, generated={generated.shape}. "
                             "Specify --eval_size 256 or --resize_generated_to_real consistently for every method.")
        generated = np.asarray(
            Image.fromarray(np.uint8(np.clip(generated, 0, 1) * 255)).resize(
                (reference.shape[1], reference.shape[0]), RESAMPLING.BILINEAR),
            dtype=np.float32) / 255.0
    return reference, generated


def small_ship_hits(detections, ships, max_area, match_radius):
    structure = np.ones((2 * match_radius + 1,) * 2, bool)
    hits = []
    for ship in ships:
        if ship.annotation_area <= max_area:
            support = binary_dilation(ship.mask, structure=structure)
            hits.append(bool(np.any(detections & support)))
    return hits


def texture_config(args):
    return {
        "version": TEXTURE_VERSION, "features": list(FEATURES), "eval_size": args.eval_size,
        "levels": args.glcm_levels, "distances": args.glcm_distances,
        "angles_degrees": args.glcm_angles, "symmetric": True,
        "patch_size": args.patch_size, "patch_stride": args.patch_stride,
        "max_patches_per_region_image": args.max_patches,
        "regions": args.regions, "roi_margin": args.roi_margin,
        "ship_margin": args.ship_margin,
        "region_source": "label_image" if args.mask_dir else "explicit_xml_boxes",
        "mask_values": [args.land_value, args.sea_value, args.ship_value, args.ignore_value] if args.mask_dir else None,
        "obb_order": args.obb_order, "angle_unit": args.angle_unit,
        "glcm_std_floor": args.glcm_std_floor,
    }


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2, allow_nan=False)


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def pd_protocol(args):
    return {
        "implementation": "standalone-SPG-Lite-float32-CACFAR",
        "eval_size": args.eval_size, "obb_order": args.obb_order,
        "angle_unit": args.angle_unit, "numeric_precision": "float32 image and OBB corners",
        "resize_generated_to_real": args.resize_generated_to_real,
        "small_max_area_original_XML_pixels": args.small_max_area,
        "pfa": args.pfa, "guard_radius": args.guard_radius,
        "training_radius": args.training_radius, "match_radius": args.match_radius,
        "border": "reflect", "matching": "any response in dilated annotation box",
    }


def evaluate_pd_only(args):
    """Standalone small-ship evaluation without texture calibration."""
    print("Pd evaluation settings:")
    print(json.dumps(pd_protocol(args), indent=2))
    real = file_index(args.real_dir, EXTENSIONS, args.recursive)
    xml = file_index(args.xml_dir, {".xml"}, args.recursive)
    missing = sorted(set(real) - set(xml))
    if missing:
        raise ValueError(f"Missing XML files: {missing[:8]}")
    methods = list(args.generated or [])
    if args.generated_dir:
        methods.append((args.method_name, args.generated_dir))
    if len({name for name, _ in methods}) != len(methods):
        raise ValueError("Generated method names must be unique")
    candidates = {name: match_generated(real, file_index(path, EXTENSIONS, args.recursive), args.legacy_names)
                  for name, path in methods}
    rows, manifest = [], []
    for i, stem in enumerate(sorted(real), 1):
        entry = {"stem": stem, "real": str(real[stem]), "real_sha256": sha256(real[stem]),
                 "xml": str(xml[stem]), "xml_sha256": sha256(xml[stem]), "generated": {}}
        for method, generated_paths in candidates.items():
            path = generated_paths[stem]
            reference, generated = pd_pair(real[stem], path, args)
            if min(reference.shape) < 2 * args.training_radius + 1:
                raise ValueError(f"Image too small for CFAR window: {real[stem]}")
            ships = pd_ships(xml[stem], reference.shape, args.obb_order, args.angle_unit)
            real_detections = ca_cfar(reference, args.pfa, args.guard_radius, args.training_radius)
            generated_detections = ca_cfar(generated, args.pfa, args.guard_radius, args.training_radius)
            real_hits = small_ship_hits(real_detections, ships, args.small_max_area, args.match_radius)
            generated_hits = small_ship_hits(generated_detections, ships, args.small_max_area, args.match_radius)
            rows.append({"method": method, "stem": stem, "eval_height": reference.shape[0],
                         "eval_width": reference.shape[1], "num_ships": len(ships),
                         "num_small_ships": len(real_hits), "small_detected_real": sum(real_hits),
                         "small_detected_generated": sum(generated_hits)})
            entry["generated"][method] = {"path": str(path), "sha256": sha256(path)}
        manifest.append(entry)
        if i % 25 == 0 or i == len(real):
            print(f"Evaluate small ships: {i}/{len(real)}", flush=True)
    summaries = []
    for method in candidates:
        selected = [row for row in rows if row["method"] == method]
        total = sum(row["num_small_ships"] for row in selected)
        real_found = sum(row["small_detected_real"] for row in selected)
        generated_found = sum(row["small_detected_generated"] for row in selected)
        summaries.append({"method": method, "num_pairs": len(real), "num_small_ships": total,
                          "small_detected_real": real_found, "small_detected_generated": generated_found,
                          "P_d_small_real": real_found / total if total else None,
                          "P_d_small": generated_found / total if total else None})
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir / "pd_small_summary.csv", summaries)
    write_csv(args.output_dir / "pd_small_per_image.csv", rows)
    write_json(args.output_dir / "pd_small_summary.json", {
        "metric_protocol": VERSION, "results": summaries, "settings": pd_protocol(args),
        "images": manifest})
    print(json.dumps(summaries, indent=2, ensure_ascii=False))
    print(f"Saved Pd evaluation: {args.output_dir}")


def make_inputs(args):
    real = file_index(args.real_dir, EXTENSIONS, args.recursive)
    xml = file_index(args.xml_dir, {".xml"}, args.recursive)
    masks = file_index(args.mask_dir, EXTENSIONS, args.recursive) if args.mask_dir else None
    for name, index in (("XML", xml), ("mask", masks)):
        if index is not None:
            missing = sorted(set(real) - set(index))
            if missing:
                raise ValueError(f"Missing {name} files: {missing[:8]}")
    return real, xml, masks


def load_reference(stem, real, xml, mask_paths, args):
    image = resize_gray(read_gray(real[stem]), args.eval_size)
    masks, ships = annotation(xml[stem], image.shape, args.obb_order, args.angle_unit)
    if mask_paths is not None:
        supplied = label_masks(mask_paths[stem], image.shape, args)
        supplied["ship"] |= masks["ship"]
        supplied["land"] &= ~supplied["ship"]
        supplied["sea"] &= ~(supplied["ship"] | supplied["land"])
        masks = supplied
    regions = safe_regions(masks, image.shape, args)
    coordinates = {
        key: patch_coordinates(mask, args.patch_size, args.patch_stride, args.max_patches)
        for key, mask in regions.items()
    }
    return image, masks, ships, regions, coordinates


def image_patches(image, coordinates, size):
    for y, x in coordinates:
        yield image[y:y + size, x:x + size]


def fit_statistics(args):
    real, xml, mask_paths = make_inputs(args)
    config = texture_config(args)
    values, counts, manifest = [], {region: 0 for region in args.regions}, []
    forbidden_hashes, excluded = set(), []
    for directory in args.forbidden_dir or []:
        forbidden_hashes.update(sha256(path) for path in file_index(directory, EXTENSIONS, args.recursive).values())
    for i, stem in enumerate(sorted(real), 1):
        real_hash = sha256(real[stem])
        if real_hash in forbidden_hashes:
            excluded.append({"stem": stem, "real": str(real[stem]), "real_sha256": real_hash})
            continue
        image, _, _, _, coordinates = load_reference(stem, real, xml, mask_paths, args)
        for region, coords in coordinates.items():
            counts[region] += len(coords)
            values.extend(glcm_features(patch, args.glcm_levels, args.glcm_distances, args.glcm_angles)
                          for patch in image_patches(image, coords, args.patch_size))
        entry = {"stem": stem, "real": str(real[stem]), "real_sha256": real_hash,
                 "xml": str(xml[stem]), "xml_sha256": sha256(xml[stem])}
        if mask_paths is not None:
            entry.update(mask=str(mask_paths[stem]), mask_sha256=sha256(mask_paths[stem]))
        manifest.append(entry)
        if i % 25 == 0 or i == len(real):
            print(f"Fit GLCM training statistics: {i}/{len(real)}", flush=True)
    if len(values) < 2:
        raise ValueError("Fewer than two training patches. Check ROI labels, patch size and margins; "
                         "use --regions all only for an explicitly whole-image texture protocol.")
    values = np.asarray(values)
    raw_std = values.std(axis=0, ddof=0)
    record = {
        "protocol": config, "real_dir": str(args.real_dir.resolve()),
        "num_images": len(manifest), "num_input_images": len(real),
        "excluded_forbidden_copies": excluded,
        "forbidden_dirs": [str(path.resolve()) for path in args.forbidden_dir or []],
        "num_patches": len(values), "patches_by_region": counts,
        "mean": values.mean(axis=0).tolist(), "raw_std": raw_std.tolist(),
        "scale": np.maximum(raw_std, args.glcm_std_floor).tolist(),
        "manifest": manifest,
        "formula": "mean_k(abs(h_generated[k]-h_real[k])/max(train_std[k],std_floor))",
    }
    write_json(args.fit_glcm_stats, record)
    print(f"Saved training-only GLCM scales: {args.fit_glcm_stats}", flush=True)
    if excluded:
        print(f"Excluded {len(excluded)} training copies identical to forbidden images (files were not modified).")
    if np.any(raw_std < args.glcm_std_floor):
        print("NOTE: A training feature has near-zero variance; its recorded scale uses --glcm_std_floor.")


def evaluate(args):
    print("Pd evaluation settings:")
    print(json.dumps(pd_protocol(args), indent=2))
    real, xml, mask_paths = make_inputs(args)
    with args.glcm_stats.open(encoding="utf-8") as handle:
        stats = json.load(handle)
    expected = texture_config(args)
    if stats.get("protocol") != expected:
        differing = [key for key in expected if stats.get("protocol", {}).get(key) != expected[key]]
        raise ValueError(f"Training/evaluation texture settings differ: {differing}. Use the same settings.")
    scale = np.asarray(stats["scale"], dtype=np.float64)
    if scale.shape != (3,) or not np.isfinite(scale).all() or np.any(scale <= 0):
        raise ValueError("Invalid GLCM training scales")
    training_hashes = {entry["real_sha256"] for entry in stats["manifest"]}
    methods = list(args.generated or [])
    if args.generated_dir:
        methods.append((args.method_name, args.generated_dir))
    if len({name for name, _ in methods}) != len(methods):
        raise ValueError("Generated method names must be unique")
    candidates = {name: match_generated(real, file_index(path, EXTENSIONS, args.recursive), args.legacy_names)
                  for name, path in methods}
    psd = RadialPSD(args.patch_size, args.psd_epsilon)
    texture_rows, pd_rows, patch_rows, manifest = [], [], [], []
    sums = {(method, region): {"n": 0, "glcm": 0.0, "psd": 0.0,
                              "real_spectrum": np.zeros(psd.bins), "generated_spectrum": np.zeros(psd.bins)}
            for method in candidates for region in args.regions}
    for i, stem in enumerate(sorted(real), 1):
        real_hash = sha256(real[stem])
        if real_hash in training_hashes:
            raise ValueError(f"Evaluation image occurs in GLCM training calibration: {real[stem]}")
        reference, masks, ships, regions, coordinates = load_reference(stem, real, xml, mask_paths, args)
        if min(reference.shape) < 2 * args.training_radius + 1:
            raise ValueError(f"Image too small for CFAR window: {real[stem]}")
        real_pd = resize_gray(read_pd_gray(real[stem]), args.eval_size)
        detector_ships = pd_ships(xml[stem], real_pd.shape, args.obb_order, args.angle_unit)
        real_detections = ca_cfar(real_pd, args.pfa, args.guard_radius, args.training_radius)
        real_hits = small_ship_hits(real_detections, detector_ships, args.small_max_area, args.match_radius)
        real_features = {}
        for region, coords in coordinates.items():
            real_features[region] = [
                (glcm_features(patch, args.glcm_levels, args.glcm_distances, args.glcm_angles), psd.spectrum(patch))
                for patch in image_patches(reference, coords, args.patch_size)
            ]
            patch_rows.extend({"stem": stem, "region": region, "y": y, "x": x,
                               "size": args.patch_size} for y, x in coords)
        entry = {"stem": stem, "real": str(real[stem]), "real_sha256": real_hash,
                 "xml": str(xml[stem]), "xml_sha256": sha256(xml[stem]),
                 "shape": list(reference.shape), "generated": {}}
        if mask_paths is not None:
            entry.update(mask=str(mask_paths[stem]), mask_sha256=sha256(mask_paths[stem]))
        for method, generated_paths in candidates.items():
            path = generated_paths[stem]
            _, generated_pd = pd_pair(real[stem], path, args)
            generated = resize_gray(read_gray(path), args.eval_size)
            if generated.shape != reference.shape:
                generated = generated_pd.astype(np.float64)
            entry["generated"][method] = {"path": str(path), "sha256": sha256(path)}
            for region, coords in coordinates.items():
                glcm_distances, psd_distances = [], []
                accumulated = sums[method, region]
                for patch, (rf, rs) in zip(image_patches(generated, coords, args.patch_size), real_features[region]):
                    gf = glcm_features(patch, args.glcm_levels, args.glcm_distances, args.glcm_angles)
                    gs = psd.spectrum(patch)
                    glcm_distances.append(float(np.mean(np.abs(gf - rf) / scale)))
                    psd_distances.append(psd.distance(rs, gs))
                    accumulated["real_spectrum"] += rs
                    accumulated["generated_spectrum"] += gs
                accumulated["n"] += len(coords)
                accumulated["glcm"] += sum(glcm_distances)
                accumulated["psd"] += sum(psd_distances)
                texture_rows.append({"method": method, "stem": stem, "region": region,
                                     "num_patches": len(coords),
                                     "D_glcm": float(np.mean(glcm_distances)) if coords else None,
                                     "D_psd_db": float(np.mean(psd_distances)) if coords else None})
            detections = ca_cfar(generated_pd, args.pfa, args.guard_radius, args.training_radius)
            generated_hits = small_ship_hits(detections, detector_ships, args.small_max_area, args.match_radius)
            # Nominal CA-CFAR Pfa is not guaranteed on display SAR imagery.
            # Report observed sea alarm pixels as a diagnostic against noise-driven Pd.
            sea = masks["sea"] & ~binary_dilation(masks["ship"], structure=np.ones((2 * args.ship_margin + 1,) * 2, bool))
            pd_rows.append({"method": method, "stem": stem, "num_ships": len(detector_ships),
                            "eval_height": real_pd.shape[0], "eval_width": real_pd.shape[1],
                            "num_small_ships": len(real_hits), "small_detected_real": sum(real_hits),
                            "small_detected_generated": sum(generated_hits),
                            "P_d_small_real": sum(real_hits) / len(real_hits) if real_hits else None,
                            "P_d_small": sum(generated_hits) / len(real_hits) if real_hits else None,
                            "sea_pixels": int(sea.sum()),
                            "sea_alarm_pixels_real": int(np.count_nonzero(real_detections & sea)),
                            "sea_alarm_pixels_generated": int(np.count_nonzero(detections & sea))})
        manifest.append(entry)
        if i % 25 == 0 or i == len(real):
            print(f"Evaluate local texture / small ships: {i}/{len(real)}", flush=True)
    summary, regional, profiles = [], [], []
    for method in candidates:
        total_n = sum(sums[method, region]["n"] for region in args.regions)
        if not total_n:
            raise ValueError("No valid evaluation texture patches. Use matching region labels, a smaller "
                             "patch size (refit training stats too), or explicitly select --regions all.")
        for region in args.regions:
            accumulated = sums[method, region]
            n = accumulated["n"]
            regional.append({"method": method, "region": region, "num_patches": n,
                             "D_glcm": accumulated["glcm"] / n if n else None,
                             "D_psd_db": accumulated["psd"] / n if n else None})
            if not n:
                print(f"NOTE: no {region} patches; region result is null, not zero.")
            for k, freq in enumerate(psd.frequency):
                profiles.append({"method": method, "region": region, "bin": k + 1,
                                 "frequency_cycles_per_pixel": float(freq), "num_patches": n,
                                 "real_mean_power": float(accumulated["real_spectrum"][k] / n) if n else None,
                                 "generated_mean_power": float(accumulated["generated_spectrum"][k] / n) if n else None})
        rows = [row for row in pd_rows if row["method"] == method]
        small_n = sum(row["num_small_ships"] for row in rows)
        sea_n = sum(row["sea_pixels"] for row in rows)
        result = {"method": method, "num_pairs": len(real), "num_texture_patches": total_n,
                  "D_glcm": sum(sums[method, r]["glcm"] for r in args.regions) / total_n,
                  "D_psd_db": sum(sums[method, r]["psd"] for r in args.regions) / total_n,
                  "num_small_ships": small_n,
                  "small_detected_real": sum(row["small_detected_real"] for row in rows),
                  "small_detected_generated": sum(row["small_detected_generated"] for row in rows),
                  "P_d_small_real": sum(row["small_detected_real"] for row in rows) / small_n if small_n else None,
                  "P_d_small": sum(row["small_detected_generated"] for row in rows) / small_n if small_n else None,
                  "cfar_sea_alarm_fraction_real": sum(row["sea_alarm_pixels_real"] for row in rows) / sea_n if sea_n else None,
                  "cfar_sea_alarm_fraction_generated": sum(row["sea_alarm_pixels_generated"] for row in rows) / sea_n if sea_n else None}
        summary.append(result)
    protocol = {
        "texture": expected, "glcm_stats": str(args.glcm_stats.resolve()),
        "glcm_stats_sha256": sha256(args.glcm_stats), "glcm_scale": scale.tolist(),
        "aggregation": "arithmetic mean of patch distances, pooled over images and selected regions",
        "psd": {"window": "2D symmetric Hann", "demean": True,
                "normalization": "sum(window**2)", "radial_bin_width_cycles_per_pixel": 1 / args.patch_size,
                "excluded": "DC and radii greater than 0.5 cycles/pixel", "epsilon": args.psd_epsilon,
                "distance": "RMSE of 10*log10(power+epsilon), then mean over patches"},
        "small_ship": {**pd_protocol(args), "max_box_area_original_XML_pixels": args.small_max_area,
                       "detector": "2D CA-CFAR on [0,1] display grayscale; nominal exponential-clutter Pfa",
                       "pfa": args.pfa, "guard_radius": args.guard_radius, "training_radius": args.training_radius,
                       "border": "reflect", "match_radius": args.match_radius,
                       "match": "any CFAR response inside dilated OBB/HBB; non-exclusive, same as SPG-Lite",
                       "aggregation": "total detected small ships / total annotated small ships"},
        "images": manifest,
        "limitations": ["PSD discards phase and radial averaging discards orientation; not a coastline metric.",
                        "XML land/sea boxes are ROI supports, not verified pixelwise terrain ground truth.",
                        "Nominal CA-CFAR Pfa is not a measured false-alarm guarantee on display grayscale."],
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir / "metrics_summary.csv", summary)
    write_csv(args.output_dir / "texture_by_region.csv", regional)
    write_csv(args.output_dir / "texture_per_image.csv", texture_rows)
    write_csv(args.output_dir / "small_ship_per_image.csv", pd_rows)
    write_csv(args.output_dir / "psd_profiles.csv", profiles)
    if patch_rows:
        write_csv(args.output_dir / "patch_manifest.csv", patch_rows)
    write_json(args.output_dir / "metrics_summary.json", {"metric_protocol": VERSION, "results": summary, "by_region": regional})
    write_json(args.output_dir / "protocol.json", protocol)
    print(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False))
    print(f"Saved evaluation: {args.output_dir}")


def parser():
    result = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    def add(name, **kwargs):
        names = ["--" + name]
        if "_" in name:
            names.append("--" + name.replace("_", "-"))
        return result.add_argument(*names, **kwargs)
    add("real_dir", type=Path, required=True)
    add("xml_dir", type=Path, required=True, help="Annotation folder; supports land/ground, sea, ship VOC XML.")
    add("generated_dir", type=Path)
    add("method_name", default="FSPG-SAR")
    add("generated", action="append", type=named_method, metavar="NAME=DIR", help="Repeat to compare methods in one run.")
    add("output_dir", type=Path)
    add("pd_only", action="store_true", help="Compute only Pd independently; no GLCM calibration required.")
    add("resize_generated_to_real", action="store_true", help="Without --eval_size, resize generated images to real size using the original SPG-Lite path.")
    add("fit_glcm_stats", type=Path, help="Fit scales on real TRAIN data only and write this JSON; no generation required.")
    add("forbidden_dir", type=Path, action="append", help="Fit mode: exclude training copies whose SHA256 occurs here; repeat for val/test.")
    add("glcm_stats", type=Path, help="Training-only calibration JSON from --fit_glcm_stats.")
    add("mask_dir", type=Path, help="Optional grayscale label masks, overriding XML land/sea supports.")
    add("land_value", type=int, default=180)
    add("sea_value", type=int, default=100)
    add("ship_value", type=int, default=255)
    add("ignore_value", type=int, default=0)
    add("regions", nargs="+", choices=("land", "sea", "all"), default=["land", "sea"])
    add("eval_size", type=int, help="Explicit common square grid, e.g. 256; otherwise require equal native sizes.")
    add("patch_size", type=int, default=32)
    add("patch_stride", type=int, default=16)
    add("max_patches", type=int, default=128, help="Per image per region; evenly spaced deterministic subset; 0 means all.")
    add("roi_margin", type=int, default=2)
    add("ship_margin", type=int, default=3)
    add("glcm_levels", type=int, default=32)
    add("glcm_distances", nargs="+", type=int, default=[1, 2, 4])
    add("glcm_angles", nargs="+", type=float, default=[0.0, 45.0, 90.0, 135.0])
    add("glcm_std_floor", type=float, default=1e-6)
    add("psd_epsilon", type=float, default=1e-12)
    add("small_max_area", type=float, default=1024.0, help="Ship OBB/HBB area in ORIGINAL XML coordinates, inclusive.")
    add("pfa", type=float, default=1e-3)
    add("guard_radius", type=int, default=2)
    add("training_radius", type=int, default=8)
    add("match_radius", type=int, default=2)
    add("obb_order", choices=("native", "rsdd"), default="native", help="native uses XML w/h as written; rsdd swaps them like the old SPG-Lite default. Set consistently for all methods.")
    add("angle_unit", choices=("radians", "degrees"), default="radians")
    add("recursive", action="store_true", help="Search image, XML and optional mask folders recursively; reject duplicate stems.")
    add("legacy_names", action="store_true", help="Allow source_2_target only when no exact RealSAR stem exists.")
    return result


def named_method(value):
    if "=" not in value:
        raise argparse.ArgumentTypeError("Expected NAME=DIR")
    name, directory = value.split("=", 1)
    if not name.strip() or not directory.strip():
        raise argparse.ArgumentTypeError("Expected nonempty NAME=DIR")
    return name.strip(), Path(directory)


def validate(args):
    if min(args.guard_radius, args.match_radius) < 0 or args.training_radius <= args.guard_radius:
        raise ValueError("CFAR requires nonnegative guard/match radii and training_radius > guard_radius")
    if not 0 < args.pfa < 1 or not math.isfinite(args.small_max_area) or args.small_max_area <= 0:
        raise ValueError("CFAR requires 0 < pfa < 1 and a positive finite small_max_area")
    if args.eval_size is not None and args.eval_size < 2 * args.training_radius + 1:
        raise ValueError("--eval_size must fit the CFAR window")
    if args.pd_only:
        if not (args.output_dir and (args.generated or args.generated_dir)):
            raise ValueError("--pd_only requires --output_dir and generated images")
        if args.fit_glcm_stats or args.forbidden_dir or args.mask_dir:
            raise ValueError("Pd-only evaluation uses XML without texture calibration or label masks")
        return
    if args.patch_size < 8 or args.patch_size % 2 or args.patch_stride < 1 or args.max_patches < 0:
        raise ValueError("Use even --patch_size >= 8, --patch_stride >= 1, --max_patches >= 0")
    if not 2 <= args.glcm_levels <= 256:
        raise ValueError("--glcm_levels must be in [2,256]")
    if any(d < 1 or d >= args.patch_size for d in args.glcm_distances):
        raise ValueError("GLCM distances must be positive and smaller than patch size")
    if len(args.regions) != len(set(args.regions)) or ("all" in args.regions and len(args.regions) > 1):
        raise ValueError("Select distinct land/sea regions, or all alone")
    if not all(math.isfinite(v) and 0 <= v < 180 for v in args.glcm_angles):
        raise ValueError("GLCM angles must be finite and in [0,180)")
    if len(set(args.glcm_angles)) != len(args.glcm_angles) or len(set(args.glcm_distances)) != len(args.glcm_distances):
        raise ValueError("Repeated GLCM distances/angles would change feature weights")
    if min(args.roi_margin, args.ship_margin, args.guard_radius, args.match_radius) < 0:
        raise ValueError("Margins and radii must be nonnegative")
    if args.training_radius <= args.guard_radius or not 0 < args.pfa < 1:
        raise ValueError("CFAR requires training_radius > guard_radius and 0 < pfa < 1")
    for name in ("glcm_std_floor", "psd_epsilon", "small_max_area"):
        value = getattr(args, name)
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"--{name} must be positive and finite")
    if args.eval_size is not None and args.eval_size < max(args.patch_size, 2 * args.training_radius + 1):
        raise ValueError("--eval_size must fit both patch and CFAR window")
    labels = [args.land_value, args.sea_value, args.ship_value, args.ignore_value]
    if len(set(labels)) != 4:
        raise ValueError("Mask class IDs and ignore ID must be distinct")
    if args.fit_glcm_stats:
        if args.generated or args.generated_dir:
            raise ValueError("Fit mode takes real TRAIN images only, no generated directories")
    else:
        if args.forbidden_dir:
            raise ValueError("--forbidden_dir is for training-calibration mode only")
        if not (args.glcm_stats and args.output_dir and (args.generated or args.generated_dir)):
            raise ValueError("Evaluation requires --glcm_stats, --output_dir and --generated_dir or --generated")


def main(argv=None):
    args = parser().parse_args(argv)
    validate(args)
    cv2.setNumThreads(1)
    if args.pd_only:
        evaluate_pd_only(args)
    elif args.fit_glcm_stats:
        fit_statistics(args)
    else:
        evaluate(args)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, FileNotFoundError, NotADirectoryError, ET.ParseError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        sys.exit(2)
