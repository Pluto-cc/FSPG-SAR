"""Standalone FSPG-SAR spatial and local-frequency prior construction.

The formal ``physics_spectral`` path jointly constructs PriorSAR and a
leakage-free analytic frequency input from user geometry, scattering, sensor,
resolution, isotropic sea statistics and attributed-scattering-center parameters. RealSAR local
FFT features remain a training-only target. The original SGP-Lite PriorSAR and
PriorSAR-to-FFT path is retained as the explicit ``legacy`` ablation.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, replace
import faulthandler
import json
import os
from pathlib import Path
import sys
from typing import Dict, Mapping, Optional, Sequence, Tuple
import zlib
import xml.etree.ElementTree as ET

# Keep CPU-native libraries conservative on headless training servers.  These
# defaults are applied before NumPy/OpenCV are imported and may still be
# overridden explicitly in the shell environment.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import cv2
import numpy as np
from scipy.ndimage import binary_fill_holes, gaussian_filter, label
from skimage import filters
from tqdm import tqdm

cv2.setNumThreads(1)
if hasattr(cv2, "ocl"):
    cv2.ocl.setUseOpenCL(False)

faulthandler.enable(all_threads=True)


# ============================================================================
# Standalone SGP-Lite spatial PriorSAR implementation
# ============================================================================


def azimuth_modulation_factor(theta_deg: float, strength: float = 0.35) -> float:
    """Return the AGSM ship-scattering factor for an image-plane azimuth."""

    theta_rad = np.deg2rad(theta_deg)
    factor = 1.0 + strength * np.cos(2.0 * theta_rad)
    return float(np.clip(factor, 0.6, 1.4))


def pixel_to_log_backscatter(
    pixel_image: np.ndarray, calibration_factor: float = 1.0, eps: float = 1e-6
) -> np.ndarray:
    """Convert an 8-bit intensity product to relative log-backscatter dB."""

    intensity = np.asarray(pixel_image, dtype=np.float64) / 255.0
    relative_sigma0 = calibration_factor * np.clip(intensity, eps, None)
    return 10.0 * np.log10(relative_sigma0)


def log_backscatter_to_pixel(
    log_backscatter_db: np.ndarray, calibration_factor: float = 1.0
) -> np.ndarray:
    """Invert the relative-dB transform and return uint8 model input."""

    relative_sigma0 = np.power(10.0, np.asarray(log_backscatter_db) / 10.0)
    intensity = relative_sigma0 / calibration_factor
    return np.clip(intensity * 255.0, 0.0, 255.0).astype(np.uint8)


class _SPGLiteSARParameterExtractor:
    """Original SGP-Lite mask and regional scattering-parameter extractor."""

    @staticmethod
    def _rotated_box_mask(
        image_shape: Tuple[int, int],
        cx: float,
        cy: float,
        width: float,
        height: float,
        angle_deg: float,
    ) -> np.ndarray:
        rect = ((float(cx), float(cy)), (float(width), float(height)), float(angle_deg))
        points = np.rint(cv2.boxPoints(rect)).astype(np.int32)
        points[:, 0] = np.clip(points[:, 0], 0, image_shape[1] - 1)
        points[:, 1] = np.clip(points[:, 1], 0, image_shape[0] - 1)
        mask = np.zeros(image_shape, dtype=np.uint8)
        cv2.fillPoly(mask, [points], 1)
        return mask.astype(bool)

    def __init__(
        self,
        sar_image_path: os.PathLike,
        sar_xml_path: os.PathLike,
        metadata: Optional[Mapping[str, float]] = None,
        land_mask_mode: str = "envelope",
    ):
        self.sar_image = cv2.imread(os.fspath(sar_image_path), cv2.IMREAD_GRAYSCALE)
        if self.sar_image is None:
            raise FileNotFoundError(f"Cannot read SAR image: {sar_image_path}")
        self.raw_sar_image = self.sar_image.copy()
        self.sar_xml_path = os.fspath(sar_xml_path)
        self.rows, self.cols = self.sar_image.shape
        self.metadata = dict(metadata or {})
        self.calibration_factor = float(self.metadata.get("calibration_factor", 1.0))
        self.intensity_epsilon = float(self.metadata.get("intensity_epsilon", 1e-6))
        self.log_backscatter_db: Optional[np.ndarray] = None

        if land_mask_mode not in {"envelope", "per_box"}:
            raise ValueError("land_mask_mode must be 'envelope' or 'per_box'")
        self.land_mask_mode = land_mask_mode

        empty = np.zeros(self.sar_image.shape, dtype=bool)
        self.mask_all = empty.copy()
        self.mask_ship_label = empty.copy()
        self.mask_land_label = empty.copy()
        self.mask_land_semantic = empty.copy()
        self.mask_sea_label = empty.copy()
        self.ship_azimuth_map = np.full(self.sar_image.shape, np.nan, dtype=np.float64)
        self.ship_azimuths = []
        self.ship_bbox_centers = []
        self.land_exit = False
        self.sea_exit = False
        self.ship_exit = False

        root = ET.parse(self.sar_xml_path).getroot()
        aliases = {"ground": "land", "land": "land", "sea": "sea", "ship": "ship"}
        for obj in root.findall("object"):
            raw_name = (obj.findtext("name", default="") or "").strip().lower()
            class_name = aliases.get(raw_name)
            if class_name is None:
                continue

            robndbox = obj.find("robndbox")
            bbox = obj.find("bndbox")
            angle_deg = 0.0
            center = None
            if robndbox is not None:
                cx = float(robndbox.findtext("cx"))
                cy = float(robndbox.findtext("cy"))
                width = float(robndbox.findtext("w"))
                height = float(robndbox.findtext("h"))
                angle_rad = float(robndbox.findtext("angle", default="0"))
                angle_deg = float(np.rad2deg(angle_rad) % 180.0)
                annotation_mask = self._rotated_box_mask(
                    self.sar_image.shape, cx, cy, width, height, angle_deg
                )
                center = (cx, cy)
            elif bbox is not None:
                xmin = max(0, int(np.floor(float(bbox.findtext("xmin")))))
                ymin = max(0, int(np.floor(float(bbox.findtext("ymin")))))
                xmax = min(self.cols, int(np.ceil(float(bbox.findtext("xmax")))))
                ymax = min(self.rows, int(np.ceil(float(bbox.findtext("ymax")))))
                if xmin >= xmax or ymin >= ymax:
                    continue
                annotation_mask = np.zeros(self.sar_image.shape, dtype=bool)
                annotation_mask[ymin:ymax, xmin:xmax] = True
                center = ((xmin + xmax) / 2.0, (ymin + ymax) / 2.0)
            else:
                continue

            if class_name == "ship":
                values = self.sar_image[annotation_mask]
                if values.size == 0:
                    continue
                if np.ptp(values) > 0:
                    threshold = filters.threshold_otsu(values)
                    local_mask = annotation_mask & (self.sar_image >= threshold)
                else:
                    local_mask = annotation_mask
                if not np.any(local_mask):
                    local_mask = annotation_mask
                self.mask_ship_label |= local_mask
                self.mask_all |= local_mask
                self.ship_azimuth_map[local_mask] = angle_deg
                self.ship_azimuths.append(angle_deg)
                self.ship_bbox_centers.append(center)
                self.ship_exit = True
            elif class_name == "land":
                self.mask_land_label |= annotation_mask
                self.mask_land_semantic |= annotation_mask
                self.mask_all |= annotation_mask
                self.land_exit = True
            elif class_name == "sea":
                self.mask_sea_label |= annotation_mask
                self.mask_all |= annotation_mask
                self.sea_exit = True

        if self.land_exit and self.land_mask_mode == "envelope":
            ys, xs = np.nonzero(self.mask_land_label)
            if xs.size and ys.size:
                envelope = np.zeros(self.sar_image.shape, dtype=bool)
                envelope[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1] = True
                self.mask_land_label = envelope
                self.mask_all |= envelope

        self.masks: Dict[str, np.ndarray] = {}

    def preprocess(self, denoise_sigma: float = 0.6) -> np.ndarray:
        """Apply the original bilateral denoising and relative-dB conversion."""

        diameter = max(5, int(denoise_sigma * 10))
        if diameter % 2 == 0:
            diameter += 1
        self.sar_image = cv2.bilateralFilter(
            self.sar_image.astype(np.float32),
            diameter,
            denoise_sigma * 50.0,
            denoise_sigma * 10.0,
        ).astype(np.uint8)
        self.log_backscatter_db = pixel_to_log_backscatter(
            self.sar_image,
            calibration_factor=self.calibration_factor,
            eps=self.intensity_epsilon,
        )
        return self.log_backscatter_db

    def segment_terrain(
        self,
        block_size: int = 51,
        c_value: float = 5.0,
        land_threshold_mode: str = "global",
    ) -> Dict[str, np.ndarray]:
        if land_threshold_mode not in {"global", "global_local"}:
            raise ValueError("land_threshold_mode must be 'global' or 'global_local'")
        if block_size < 3 or block_size % 2 == 0:
            raise ValueError("block_size must be an odd integer >= 3")

        legacy = gaussian_filter(self.raw_sar_image, sigma=0.6)
        legacy_foreground = legacy > filters.threshold_otsu(legacy)

        final_ship = self.mask_ship_label.copy()
        if land_threshold_mode == "global":
            land_foreground = legacy_foreground
        else:
            # The more expensive local threshold is computed only for the
            # explicit global_local ablation.  Previously it ran even in the
            # default global mode and needlessly exercised another native path.
            _, otsu_image = cv2.threshold(
                self.sar_image, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
            )
            local_threshold = filters.threshold_local(
                self.sar_image, block_size, method="gaussian", offset=c_value
            )
            land_foreground = (otsu_image > 0) & (self.sar_image > local_threshold)
        final_land = land_foreground & self.mask_land_label
        final_land &= ~final_ship
        final_sea = ~(final_land | final_ship)
        if np.any(final_sea):
            self.sea_exit = True

        self.masks = {
            "sea": final_sea,
            "land": final_land,
            "ship": final_ship,
            # The annotation support is deliberately kept separate from the
            # speckle-sensitive land threshold.  Coast extraction must follow
            # this smooth semantic land/sea support, not thousands of tiny
            # threshold components inside the land region.
            # Keep the union of the original rotated land annotations here.
            # mask_land_label may have been expanded to the legacy rectangular
            # envelope for PriorSAR parameter extraction; that envelope is too
            # coarse to represent an actual coastline.
            "semantic_land": self.mask_land_semantic.copy(),
            "all": self.mask_all,
            "ship_azimuth_map": np.where(final_ship, self.ship_azimuth_map, np.nan),
        }
        return self.masks

    def extract_parameters(self) -> Dict[str, object]:
        """Extract sea/land/ship statistics in relative log-backscatter dB."""

        if not self.masks:
            self.segment_terrain()
        if self.log_backscatter_db is None:
            self.log_backscatter_db = pixel_to_log_backscatter(
                self.sar_image,
                calibration_factor=self.calibration_factor,
                eps=self.intensity_epsilon,
            )

        params: Dict[str, object] = {}
        for key in ("sea", "land", "ship"):
            values = self.log_backscatter_db[self.masks[key]]
            if values.size:
                params[key] = {
                    "mean_db": float(np.mean(values)),
                    "std_db": float(np.std(values)),
                    "min_db": float(np.min(values)),
                    "max_db": float(np.max(values)),
                    "count": int(values.size),
                    "unit": "relative_dB",
                }
            else:
                params[key] = {
                    "mean_db": 0.0,
                    "std_db": 0.0,
                    "min_db": 0.0,
                    "max_db": 0.0,
                    "count": 0,
                    "unit": "relative_dB",
                }
        params["ship_azimuths"] = [float(value) for value in self.ship_azimuths]
        params["_meta"] = {
            "domain": "relative_log_backscatter",
            "equation": "x_db = 10 * log10(calibration_factor * DN / 255)",
            "calibration_factor": self.calibration_factor,
            "intensity_epsilon": self.intensity_epsilon,
        }
        self.params = params
        return params

    def save_parameters(self, save_path: os.PathLike) -> None:
        if not hasattr(self, "params"):
            self.extract_parameters()
        output = Path(save_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("w", encoding="utf-8") as handle:
            json.dump(self.params, handle, indent=4, ensure_ascii=False)

    def save_masks(self, save_path: os.PathLike) -> None:
        if not self.masks:
            self.segment_terrain()
        visualization = np.zeros((self.rows, self.cols, 3), dtype=np.uint8)
        visualization[self.masks["sea"]] = (100, 100, 100)
        visualization[self.masks["land"]] = (180, 180, 180)
        visualization[self.masks["ship"]] = (255, 255, 255)
        output = Path(save_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(output), visualization):
            raise RuntimeError(f"Could not write mask image: {output}")

    def visualize_extraction(
        self, generated_image: np.ndarray, save_path: os.PathLike
    ) -> None:
        """Save the same spatial-prior inspection panel used by SGP-Lite."""

        # Import a non-interactive backend lazily.  Loading a GUI backend at
        # module import can crash on headless Linux servers before one sample
        # finishes, producing only "Segmentation fault (core dumped)".
        import matplotlib

        matplotlib.use("Agg", force=True)
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        panels = (
            (self.sar_image, "Real SAR"),
            (self.masks["land"], "Land Mask"),
            (self.masks["ship"], "Ship Mask"),
            (self.masks["sea"], "Sea Mask"),
            (generated_image, "PriorSAR"),
        )
        for axis, (image, title) in zip(axes.flat[:5], panels):
            axis.imshow(image, cmap="gray")
            axis.set_title(title)
            axis.axis("off")
        axes[1, 2].imshow(self.masks["ship"], cmap="gray")
        for center, azimuth in zip(self.ship_bbox_centers, self.ship_azimuths):
            axes[1, 2].plot(center[0], center[1], "ro", markersize=5)
            axes[1, 2].annotate(f"{azimuth:.1f} deg", center, fontsize=8, color="red")
        axes[1, 2].set_title("Ship Azimuths")
        axes[1, 2].axis("off")
        fig.tight_layout()
        output = Path(save_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output, dpi=200, bbox_inches="tight")
        plt.close(fig)


class SARImageGenerator:
    """Original SGP-Lite relative-dB PriorSAR generator with AGSM."""

    def __init__(
        self,
        param_path: os.PathLike,
        masks: Mapping[str, np.ndarray],
        land_exit: bool,
        sea_exit: bool,
        ship_exit: bool,
        image_size: Tuple[int, int] = (800, 800),
        ship_azimuths: Optional[Sequence[float]] = None,
        random_seed: Optional[int] = None,
    ):
        with Path(param_path).open("r", encoding="utf-8") as handle:
            params = json.load(handle)
        self.land_params = params["land"]
        self.sea_params = params["sea"]
        self.ship_params = params["ship"]
        self.masks = dict(masks)
        self.land_exit = bool(land_exit)
        self.sea_exit = bool(sea_exit)
        self.ship_exit = bool(ship_exit)
        self.image_size = tuple(image_size)
        metadata = params.get("_meta", {})
        self.calibration_factor = float(metadata.get("calibration_factor", 1.0))
        self.intensity_epsilon = float(metadata.get("intensity_epsilon", 1e-6))
        self.ship_azimuths = list(ship_azimuths or [])
        self.rng = np.random.default_rng(random_seed)
        self.scene_db = np.zeros(self.image_size, dtype=np.float64)
        self.scene = np.zeros(self.image_size, dtype=np.uint8)

    @staticmethod
    def _region_stats(region_params: Mapping[str, float]) -> Tuple[float, float]:
        if "mean_db" not in region_params or "std_db" not in region_params:
            raise ValueError("Parameter JSON is not in relative log-backscatter format")
        return float(region_params["mean_db"]), float(region_params["std_db"])

    def _sample_log_region(
        self,
        region_params: Mapping[str, float],
        num_pixels: int,
        mean_shift_db: float = 0.0,
    ) -> np.ndarray:
        mean_db, std_db = self._region_stats(region_params)
        return mean_db + mean_shift_db + self.rng.normal(0.0, std_db, int(num_pixels))

    def create_land_sea_mask(self) -> np.ndarray:
        mask = np.logical_or(self.masks["land"], self.masks["sea"])
        self.masks["land_sea"] = mask
        return mask

    def generate_land(self) -> np.ndarray:
        mask = np.asarray(self.masks["land"], dtype=bool)
        if self.land_exit and np.any(mask):
            self.scene_db[mask] = self._sample_log_region(self.land_params, int(mask.sum()))
        return self.scene_db

    def generate_sea(self) -> np.ndarray:
        mask = np.asarray(self.masks["sea"], dtype=bool)
        if self.sea_exit and np.any(mask):
            self.scene_db[mask] = self._sample_log_region(self.sea_params, int(mask.sum()))
        return self.scene_db

    def add_ships(self, num_ships: int = 3) -> np.ndarray:
        del num_ships  # Ship count is determined by connected annotated masks.
        if not self.ship_exit:
            return self.scene_db

        ship_mask = np.asarray(self.masks["ship"], dtype=bool)
        azimuth_map = self.masks.get("ship_azimuth_map")
        labeled_mask, component_count = label(ship_mask)
        for component_index in range(1, component_count + 1):
            component = labeled_mask == component_index
            pixel_count = int(component.sum())
            if pixel_count == 0:
                continue
            values = (
                np.asarray(azimuth_map)[component]
                if azimuth_map is not None
                else np.empty(0, dtype=np.float64)
            )
            values = values[np.isfinite(values)]
            if values.size:
                azimuth_deg = float(np.median(values))
            elif component_index <= len(self.ship_azimuths):
                azimuth_deg = float(self.ship_azimuths[component_index - 1])
            else:
                azimuth_deg = 90.0
            factor = azimuth_modulation_factor(azimuth_deg)
            mean_shift_db = 10.0 * np.log10(factor)
            self.scene_db[component] = self._sample_log_region(
                self.ship_params, pixel_count, mean_shift_db
            )

        linear_scene = np.power(10.0, self.scene_db / 10.0)
        ship_linear = np.zeros_like(linear_scene)
        ship_linear[ship_mask] = linear_scene[ship_mask]
        ship_blurred = gaussian_filter(ship_linear, sigma=1.2)
        kernel = np.ones((3, 3), dtype=np.uint8)
        dilated = cv2.dilate(ship_mask.astype(np.uint8), kernel, iterations=1).astype(bool)
        blended = np.where(
            ship_mask[dilated],
            ship_blurred[dilated],
            0.5 * ship_blurred[dilated] + 0.5 * linear_scene[dilated],
        )
        self.scene_db[dilated] = 10.0 * np.log10(
            np.clip(blended, self.intensity_epsilon, None)
        )
        return self.scene_db

    def add_speckle_noise(self, looks: float = 4.0) -> np.ndarray:
        looks = max(float(looks), self.intensity_epsilon)
        speckle = self.rng.gamma(looks, 1.0 / looks, self.image_size)
        self.scene_db += 10.0 * np.log10(np.clip(speckle, self.intensity_epsilon, None))
        return self.scene_db

    def generate(
        self, num_ships: int = 3, add_extra_speckle: bool = False, looks: float = 4.0
    ) -> np.ndarray:
        self.create_land_sea_mask()
        self.generate_land()
        self.generate_sea()
        self.add_ships(num_ships)
        if add_extra_speckle:
            self.add_speckle_noise(looks)
        self.scene = log_backscatter_to_pixel(
            self.scene_db, calibration_factor=self.calibration_factor
        )
        return self.scene

    def visualize(self, save_path: os.PathLike) -> None:
        output = Path(save_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(output), self.scene):
            raise RuntimeError(f"Could not write PriorSAR image: {output}")


FREQUENCY_CHANNELS: Tuple[str, ...] = (
    "energy_low",
    "energy_mid",
    "energy_high",
    "direction_horizontal_ratio",
    "direction_vertical_ratio",
    "direction_diagonal_ratio",
)

REGION_CHANNELS: Tuple[str, ...] = ("land", "sea", "ship", "coast")
FREQUENCY_PRODUCT_VERSION = 2
ROUGHNESS_Q_MIN = 0.0
ROUGHNESS_Q_MAX = 100.0
ROUGHNESS_Q_DEFAULT_LAND = 50.0
ROUGHNESS_Q_DEFAULT_SEA = 50.0
ROUGHNESS_Q_KNOTS: Tuple[float, ...] = tuple(float(value) for value in range(0, 101, 10))


def _validate_roughness_q(value: float, name: str = "roughness_q") -> float:
    """Validate and return one continuous normalized roughness control."""

    q = float(value)
    if not np.isfinite(q) or not ROUGHNESS_Q_MIN <= q <= ROUGHNESS_Q_MAX:
        raise ValueError(
            f"{name} must be finite and lie in "
            f"[{ROUGHNESS_Q_MIN:g}, {ROUGHNESS_Q_MAX:g}], got {value!r}"
        )
    return q


def _smoothstep01(value: float) -> float:
    value = float(np.clip(value, 0.0, 1.0))
    return value * value * (3.0 - 2.0 * value)


def _roughness_anchor_interpolation(
    q: float,
    smooth_value: float,
    normal_value: float,
    rough_value: float,
    *,
    logarithmic: bool = False,
) -> float:
    """Interpolate continuously through q=0/50/100 anchor values.

    A piecewise smoothstep keeps both the value and first derivative continuous
    at the former ``normal`` operating point. Positive scale-like quantities
    use logarithmic interpolation so that equal slider travel produces a
    proportional rather than additive change.
    """

    q = _validate_roughness_q(q)
    if q <= 50.0:
        start, end = float(smooth_value), float(normal_value)
        weight = _smoothstep01(q / 50.0)
    else:
        start, end = float(normal_value), float(rough_value)
        weight = _smoothstep01((q - 50.0) / 50.0)
    if logarithmic:
        if start <= 0.0 or end <= 0.0:
            raise ValueError("Logarithmic roughness anchors must be positive")
        return float(np.exp((1.0 - weight) * np.log(start) + weight * np.log(end)))
    return float((1.0 - weight) * start + weight * end)


def continuous_roughness_controls(q: float) -> Dict[str, float]:
    """Map the UI slider to hidden continuous spectrum controls.

    ``q`` is a normalized texture roughness index, not a measured RMS surface
    height. Increasing q shortens correlation length, flattens spectral decay,
    strengthens texture variation and tilts energy towards higher frequencies.
    The anchors preserve the former smooth/normal/rough operating points while
    removing their discontinuous three-bin interface.
    """

    q = _validate_roughness_q(q)
    return {
        "roughness_q": q,
        "correlation_scale": _roughness_anchor_interpolation(
            q, 1.65, 1.00, 0.55, logarithmic=True
        ),
        "slope_delta": _roughness_anchor_interpolation(q, 0.45, 0.00, -0.40),
        "texture_scale": _roughness_anchor_interpolation(
            q, 0.70, 1.00, 1.35, logarithmic=True
        ),
        "frequency_tilt": _roughness_anchor_interpolation(q, -5.0, 0.0, 5.0),
    }


@dataclass(frozen=True)
class SlidingWindowFFTConfig:
    """Configuration for the local FFT analysis.

    Frequencies are normalized by the maximum 2-D discrete frequency radius,
    so ``radial_frequency`` lies in [0, 1].  Direction labels refer to the
    orientation of the Fourier wave vector.  A spatial line/edge is orthogonal
    to its dominant Fourier wave vector; this convention is saved in metadata.
    """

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
        if not 0.0 < self.low_cut < self.mid_cut < 1.0:
            raise ValueError("frequency cuts must satisfy 0 < low_cut < mid_cut < 1")
        if not 0.0 < self.direction_half_width_deg < 45.0:
            raise ValueError("direction_half_width_deg must lie in (0, 45)")
        if self.coast_width < 1:
            raise ValueError("coast_width must be positive")
        if self.coast_min_component_area < 0:
            raise ValueError("coast_min_component_area must be non-negative")
        if self.normalization not in {"none", "dataset_standard"}:
            raise ValueError("normalization must be none or dataset_standard")


@dataclass
class FrequencyPriorResult:
    """All frequency-domain products for one SAR image."""

    prior: np.ndarray
    raw_features: np.ndarray
    global_spectrum: np.ndarray
    region_masks: np.ndarray
    normalization_mean: np.ndarray
    normalization_std: np.ndarray
    normalization_state: str
    config: SlidingWindowFFTConfig
    source: str
    metadata_extra: Optional[Mapping[str, object]] = None


def _grid_starts(length: int, window_size: int, stride: int) -> Sequence[int]:
    """Return a deterministic sliding grid that always covers the far edge."""

    if length <= window_size:
        return (0,)
    starts = list(range(0, length - window_size + 1, stride))
    last = length - window_size
    if starts[-1] != last:
        starts.append(last)
    return tuple(starts)


def _robust_uint8(image: np.ndarray, low: float = 1.0, high: float = 99.0) -> np.ndarray:
    finite = np.asarray(image, dtype=np.float32)
    valid = finite[np.isfinite(finite)]
    if valid.size == 0:
        return np.zeros(finite.shape, dtype=np.uint8)
    lo, hi = np.percentile(valid, (low, high))
    if hi <= lo + 1e-8:
        return np.zeros(finite.shape, dtype=np.uint8)
    scaled = np.clip((finite - lo) / (hi - lo), 0.0, 1.0)
    return np.rint(scaled * 255.0).astype(np.uint8)


def _write_image(path: os.PathLike, image: np.ndarray) -> None:
    """Write an image safely even when the path contains non-ASCII text."""

    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    suffix = output.suffix.lower() or ".png"
    ok, encoded = cv2.imencode(suffix, image)
    if not ok:
        raise RuntimeError(f"Could not encode image for: {output}")
    encoded.tofile(str(output))


class SlidingWindowFFTExtractor:
    """Extract a six-channel, spatially aligned local-frequency prior."""

    def __init__(
        self,
        config: Optional[SlidingWindowFFTConfig] = None,
        normalization_stats: Optional[Mapping[str, np.ndarray]] = None,
    ):
        self.config = config or SlidingWindowFFTConfig()
        self.config.validate()
        self._normalization_stats = normalization_stats
        if self.config.normalization == "dataset_standard":
            if normalization_stats is None:
                raise ValueError(
                    "dataset_standard normalization requires training-set statistics"
                )
            for key in ("mean", "std"):
                values = np.asarray(normalization_stats.get(key), dtype=np.float32)
                if values.shape != (len(FREQUENCY_CHANNELS),):
                    raise ValueError(
                        f"Normalization '{key}' must have shape "
                        f"({len(FREQUENCY_CHANNELS)},), got {values.shape}"
                    )
                if not np.all(np.isfinite(values)):
                    raise ValueError(f"Normalization '{key}' contains NaN or Inf")
            if np.any(np.asarray(normalization_stats["std"]) <= 0.0):
                raise ValueError("Normalization standard deviations must be positive")
        self._analysis_window, self._splat_window = self._make_windows()
        self._band_masks, self._direction_masks = self._make_frequency_masks()
        all_masks = self._band_masks + self._direction_masks
        # Convert Boolean masks once into normalized float weights.  Reusing a
        # fixed C-contiguous tensor avoids millions of temporary arrays from
        # expressions such as power[mask] during a full-dataset run.
        self._frequency_weights = np.stack(
            [mask.astype(np.float32) / float(np.count_nonzero(mask)) for mask in all_masks],
            axis=0,
        )
        self._window_power = float(
            np.multiply(self._analysis_window, self._analysis_window).sum(dtype=np.float64)
        ) + 1e-8

    def _make_windows(self) -> Tuple[np.ndarray, np.ndarray]:
        size = self.config.window_size
        hann_1d = np.hanning(size).astype(np.float32)
        analysis = np.outer(hann_1d, hann_1d).astype(np.float32)
        # Exact Hann endpoints are zero.  A small floor ensures border pixels
        # receive valid overlap-add weights when a window touches an image edge.
        splat = np.maximum(analysis, 0.05).astype(np.float32)
        return analysis, splat

    def _make_frequency_masks(self) -> Tuple[Tuple[np.ndarray, ...], Tuple[np.ndarray, ...]]:
        size = self.config.window_size
        fy = np.fft.fftshift(np.fft.fftfreq(size)).astype(np.float32)
        fx = np.fft.fftshift(np.fft.fftfreq(size)).astype(np.float32)
        grid_y, grid_x = np.meshgrid(fy, fx, indexing="ij")

        maximum_radius = np.sqrt(0.5 ** 2 + 0.5 ** 2)
        radius = np.sqrt(grid_x ** 2 + grid_y ** 2) / maximum_radius
        non_dc = radius > (0.5 / size)
        low = non_dc & (radius < self.config.low_cut)
        mid = (radius >= self.config.low_cut) & (radius < self.config.mid_cut)
        high = radius >= self.config.mid_cut

        # Undirected Fourier angle in [0, pi).  Horizontal and vertical are
        # narrow sectors; both diagonal sectors are combined in one channel.
        angle = np.mod(np.arctan2(grid_y, grid_x), np.pi)
        half_width = np.deg2rad(self.config.direction_half_width_deg)
        directional = radius >= self.config.low_cut
        horizontal = directional & ((angle <= half_width) | (angle >= np.pi - half_width))
        vertical = directional & (np.abs(angle - np.pi / 2.0) <= half_width)
        diagonal = directional & ~(horizontal | vertical)

        masks = (low, mid, high, horizontal, vertical, diagonal)
        names = FREQUENCY_CHANNELS
        for name, mask in zip(names, masks):
            if not np.any(mask):
                raise ValueError(
                    f"FFT mask '{name}' is empty; enlarge window_size or adjust frequency cuts"
                )
        return (low, mid, high), (horizontal, vertical, diagonal)

    def _patch_feature(self, patch: np.ndarray, patch_mean: float = 0.0) -> np.ndarray:
        # Sliding slices are generally not C-contiguous because their row
        # stride is the full image width.  Materialize one small contiguous
        # float32 window before passing it to native FFT code.
        patch = np.array(patch, dtype=np.float32, order="C", copy=True)
        if self.config.remove_patch_mean:
            patch -= np.float32(patch_mean)
        windowed = np.multiply(patch, self._analysis_window, dtype=np.float32)
        # Some server SciPy/NumPy binary combinations have segfaulted after
        # repeated small FFT calls. OpenCV DFT keeps the operation in a stable
        # float32 path and never overwrites the caller's input buffer.
        spectrum = cv2.dft(windowed, flags=cv2.DFT_COMPLEX_OUTPUT)
        magnitude = cv2.magnitude(spectrum[..., 0], spectrum[..., 1])
        power = cv2.multiply(magnitude, magnitude)
        power = np.roll(
            power,
            shift=(power.shape[0] // 2, power.shape[1] // 2),
            axis=(0, 1),
        )
        power /= np.float32(self._window_power)

        # Avoid NumPy/BLAS reductions in this long-running inner loop.
        values = np.empty(len(FREQUENCY_CHANNELS), dtype=np.float32)
        for channel, weight in enumerate(self._frequency_weights):
            values[channel] = np.float32(
                cv2.sumElems(cv2.multiply(weight, power))[0]
            )
        # Radial bands retain log-energy.  Directional channels instead encode
        # proportions of directional energy, preventing them from becoming
        # three redundant copies of total local power.  The three ratios sum
        # to one for every FFT patch (up to floating-point precision).
        np.log1p(values[:3], out=values[:3])
        direction_total = float(np.sum(values[3:], dtype=np.float32))
        if direction_total > 1e-12:
            values[3:] /= np.float32(direction_total)
        else:
            values[3:] = np.float32(1.0 / 3.0)
        return values

    @staticmethod
    def _pad_image(image: np.ndarray, size: int) -> Tuple[np.ndarray, Tuple[int, int]]:
        height, width = image.shape
        pad_bottom = max(0, size - height)
        pad_right = max(0, size - width)
        if pad_bottom or pad_right:
            # REFLECT_101 requires an axis length > 1; REPLICATE is the safe
            # fallback for degenerate synthetic inputs.
            border = cv2.BORDER_REFLECT_101 if min(height, width) > 1 else cv2.BORDER_REPLICATE
            image = cv2.copyMakeBorder(image, 0, pad_bottom, 0, pad_right, border)
        return image, (height, width)

    def _normalize(
        self, feature_maps: np.ndarray, valid_mask: Optional[np.ndarray]
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, str]:
        if self.config.normalization == "none":
            zeros = np.zeros(len(FREQUENCY_CHANNELS), dtype=np.float32)
            ones = np.ones(len(FREQUENCY_CHANNELS), dtype=np.float32)
            return feature_maps.astype(np.float32), zeros, ones, "raw_unstandardized"

        mean = np.asarray(self._normalization_stats["mean"], dtype=np.float32)
        std = np.asarray(self._normalization_stats["std"], dtype=np.float32)
        normalized = (feature_maps - mean[:, None, None]) / std[:, None, None]
        return normalized.astype(np.float32), mean, std, "train_set_standardized"

    @staticmethod
    def _region_masks(
        masks: Optional[Mapping[str, np.ndarray]],
        image_shape: Tuple[int, int],
        coast_width: int,
        coast_min_component_area: int,
    ) -> np.ndarray:
        height, width = image_shape
        empty = np.zeros((height, width), dtype=bool)
        if masks is None:
            land = empty.copy()
            sea = np.ones_like(empty)
            ship = empty.copy()
            semantic_land = land.copy()
        else:
            land = np.asarray(masks.get("land", empty), dtype=bool)
            sea = np.asarray(masks.get("sea", empty), dtype=bool)
            ship = np.asarray(masks.get("ship", empty), dtype=bool)
            semantic_land = np.asarray(masks.get("semantic_land", land), dtype=bool)
            for name, region in (
                ("land", land),
                ("sea", sea),
                ("ship", ship),
                ("semantic_land", semantic_land),
            ):
                if region.shape != image_shape:
                    raise ValueError(
                        f"Region mask '{name}' has shape {region.shape}, expected {image_shape}"
                    )

        # Smooth the semantic support and eliminate small isolated components
        # before computing its boundary.  In the normal XML-driven path,
        # semantic_land is the annotation envelope; the fallback cleans the
        # threshold mask for data without land annotations.
        semantic_u8 = semantic_land.astype(np.uint8)
        smooth_size = max(3, 2 * min(coast_width, 3) + 1)
        smooth_kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (smooth_size, smooth_size)
        )
        semantic_u8 = cv2.morphologyEx(
            semantic_u8, cv2.MORPH_CLOSE, smooth_kernel, iterations=1
        )
        semantic_u8 = cv2.morphologyEx(
            semantic_u8, cv2.MORPH_OPEN, smooth_kernel, iterations=1
        )
        if np.any(semantic_u8):
            component_count, component_map, component_stats, _ = cv2.connectedComponentsWithStats(
                semantic_u8, connectivity=8
            )
            clean_semantic = np.zeros_like(semantic_u8)
            component_areas = component_stats[1:, cv2.CC_STAT_AREA]
            for component_id, area in enumerate(component_areas, start=1):
                if int(area) >= coast_min_component_area:
                    clean_semantic[component_map == component_id] = 1
            if not np.any(clean_semantic) and component_areas.size:
                largest_id = int(np.argmax(component_areas)) + 1
                clean_semantic[component_map == largest_id] = 1
            semantic_u8 = binary_fill_holes(clean_semantic.astype(bool)).astype(np.uint8)

        kernel_size = 2 * coast_width + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
        dilated = cv2.dilate(semantic_u8, kernel, iterations=1).astype(bool)
        eroded = cv2.erode(semantic_u8, kernel, iterations=1).astype(bool)
        coast = (dilated ^ eroded) & ~ship
        return np.stack((land, sea, ship, coast), axis=0).astype(np.uint8)

    @staticmethod
    def global_spectrum(image: np.ndarray) -> np.ndarray:
        """Return a centered, display-ready global log-magnitude spectrum."""

        image = np.asarray(image, dtype=np.float32)
        height, width = image.shape
        window = np.outer(np.hanning(height), np.hanning(width)).astype(np.float32)
        centered = cv2.multiply(
            image - np.float32(cv2.mean(image)[0]), window
        )
        spectrum = cv2.dft(centered, flags=cv2.DFT_COMPLEX_OUTPUT)
        magnitude = cv2.magnitude(spectrum[..., 0], spectrum[..., 1])
        magnitude = np.roll(
            magnitude,
            shift=(magnitude.shape[0] // 2, magnitude.shape[1] // 2),
            axis=(0, 1),
        )
        log_magnitude = np.log1p(magnitude)
        return _robust_uint8(log_magnitude, 1.0, 99.8)

    def extract(
        self,
        image: np.ndarray,
        masks: Optional[Mapping[str, np.ndarray]] = None,
        source: str = "real_sar_relative_db",
    ) -> FrequencyPriorResult:
        """Compute local FFT maps and return full-resolution aligned products."""

        image = np.asarray(image, dtype=np.float32)
        if image.ndim != 2:
            raise ValueError(f"Expected a 2-D single-channel SAR image, got {image.shape}")
        if not np.all(np.isfinite(image)):
            raise ValueError("FFT source contains NaN or Inf")

        size = self.config.window_size
        padded, original_shape = self._pad_image(image, size)
        padded_height, padded_width = padded.shape
        accumulator = np.zeros(
            (len(FREQUENCY_CHANNELS), padded_height, padded_width), dtype=np.float32
        )
        weight_sum = np.zeros((padded_height, padded_width), dtype=np.float32)

        row_starts = _grid_starts(padded_height, size, self.config.stride)
        col_starts = _grid_starts(padded_width, size, self.config.stride)
        splat = self._splat_window

        # Patch means are read from an integral image in O(1).  This removes a
        # native np.mean reduction over a non-contiguous slice for every FFT
        # window (the operation implicated by the server faulthandler trace).
        integral = np.zeros((padded_height + 1, padded_width + 1), dtype=np.float64)
        integral[1:, 1:] = np.cumsum(
            np.cumsum(padded, axis=0, dtype=np.float64), axis=1, dtype=np.float64
        )
        patch_area = float(size * size)
        weighted_feature = np.empty(
            (len(FREQUENCY_CHANNELS), size, size), dtype=np.float32
        )

        for top in row_starts:
            bottom = top + size
            for left in col_starts:
                right = left + size
                patch = padded[top : top + size, left : left + size]
                patch_sum = (
                    integral[bottom, right]
                    - integral[top, right]
                    - integral[bottom, left]
                    + integral[top, left]
                )
                feature = self._patch_feature(patch, float(patch_sum / patch_area))
                np.multiply(
                    feature[:, None, None], splat[None, :, :], out=weighted_feature
                )
                # Add on contiguous buffers. The destination slices inherit
                # full-image row strides, and in-place NumPy ufuncs on these
                # non-contiguous views are the reported server segfault site.
                accumulator_region = np.array(
                    accumulator[:, top:bottom, left:right],
                    dtype=np.float32,
                    order="C",
                    copy=True,
                )
                np.add(accumulator_region, weighted_feature, out=accumulator_region)
                accumulator[:, top:bottom, left:right] = accumulator_region
                weight_region = np.array(
                    weight_sum[top:bottom, left:right],
                    dtype=np.float32,
                    order="C",
                    copy=True,
                )
                np.add(weight_region, splat, out=weight_region)
                weight_sum[top:bottom, left:right] = weight_region

        raw = accumulator / np.maximum(weight_sum[None, :, :], 1e-8)
        height, width = original_shape
        raw = raw[:, :height, :width].astype(np.float32)

        regions = self._region_masks(
            masks,
            original_shape,
            self.config.coast_width,
            self.config.coast_min_component_area,
        )
        valid_mask = np.any(regions[:3].astype(bool), axis=0)
        prior, norm_mean, norm_std, norm_state = self._normalize(raw, valid_mask)
        spectrum = self.global_spectrum(image)

        return FrequencyPriorResult(
            prior=prior,
            raw_features=raw,
            global_spectrum=spectrum,
            region_masks=regions,
            normalization_mean=norm_mean,
            normalization_std=norm_std,
            normalization_state=norm_state,
            config=self.config,
            source=source,
        )


@dataclass(frozen=True)
class PhysicalSpectralConfig:
    """UI-level roughness controls plus hidden system spectrum parameters.

    The implementation is a lightweight image-domain approximation, not a raw
    echo simulator.  It follows recent resolution-aware speckle, physics-based
    domain-randomization and attributed-scattering-center ideas while keeping
    the six-channel FSPG-SAR interface unchanged. Normal users select only the
    continuous normalized roughness controls ``land_roughness_q`` and
    ``sea_roughness_q``; the remaining values are fixed by the dataset/system
    profile and are not required UI inputs.
    """

    land_roughness_q: float = ROUGHNESS_Q_DEFAULT_LAND
    sea_roughness_q: float = ROUGHNESS_Q_DEFAULT_SEA
    range_resolution_m: float = 3.0
    azimuth_resolution_m: float = 3.0
    pixel_spacing_m: float = 1.0
    equivalent_looks: float = 4.0
    land_correlation_parallel_px: float = 8.0
    land_correlation_perpendicular_px: float = 3.0
    land_spectral_slope: float = 1.8
    land_texture_strength_db: float = 3.0
    land_direction_deg: float = 0.0
    land_scatterers_per_cell: float = 12.0
    sea_correlation_length_px: float = 4.0
    sea_spectral_slope: float = 2.2
    sea_texture_strength_db: float = 1.2
    sea_scatterers_per_cell: float = 16.0
    ship_scatterers_per_cell: float = 4.0
    ship_scattering_centers: int = 5
    ship_center_gain_db: float = 8.0

    def validate(self) -> None:
        _validate_roughness_q(self.land_roughness_q, "land_roughness_q")
        _validate_roughness_q(self.sea_roughness_q, "sea_roughness_q")
        positive = {
            "range_resolution_m": self.range_resolution_m,
            "azimuth_resolution_m": self.azimuth_resolution_m,
            "pixel_spacing_m": self.pixel_spacing_m,
            "equivalent_looks": self.equivalent_looks,
            "land_correlation_parallel_px": self.land_correlation_parallel_px,
            "land_correlation_perpendicular_px": self.land_correlation_perpendicular_px,
            "land_spectral_slope": self.land_spectral_slope,
            "land_scatterers_per_cell": self.land_scatterers_per_cell,
            "sea_correlation_length_px": self.sea_correlation_length_px,
            "sea_spectral_slope": self.sea_spectral_slope,
            "sea_scatterers_per_cell": self.sea_scatterers_per_cell,
            "ship_scatterers_per_cell": self.ship_scatterers_per_cell,
        }
        invalid = [name for name, value in positive.items() if float(value) <= 0.0]
        if invalid:
            raise ValueError("Physical parameters must be positive: " + ", ".join(invalid))
        if self.land_texture_strength_db < 0.0 or self.sea_texture_strength_db < 0.0:
            raise ValueError("Texture strengths must be non-negative")
        if self.ship_scattering_centers < 1:
            raise ValueError("ship_scattering_centers must be positive")

    def resolved_region_parameters(self, region: str) -> Dict[str, object]:
        """Resolve one continuous UI roughness value into PSD parameters."""

        if region == "land":
            roughness_q = self.land_roughness_q
            parallel = self.land_correlation_parallel_px
            perpendicular = self.land_correlation_perpendicular_px
            slope = self.land_spectral_slope
            strength = self.land_texture_strength_db
            scatterers = self.land_scatterers_per_cell
            direction = self.land_direction_deg
        elif region == "sea":
            roughness_q = self.sea_roughness_q
            parallel = self.sea_correlation_length_px
            perpendicular = self.sea_correlation_length_px
            slope = self.sea_spectral_slope
            strength = self.sea_texture_strength_db
            scatterers = self.sea_scatterers_per_cell
            # Sea texture is isotropic: direction has no effect because both
            # correlation axes are equal.
            direction = 0.0
        else:
            raise ValueError(f"Unsupported roughness-controlled region: {region}")

        controls = continuous_roughness_controls(roughness_q)
        return {
            "roughness_q": float(roughness_q),
            "roughness_definition": "normalized_texture_roughness_index",
            "correlation_parallel_px": parallel * controls["correlation_scale"],
            "correlation_perpendicular_px": perpendicular
            * controls["correlation_scale"],
            "spectral_slope": max(0.5, slope + controls["slope_delta"]),
            "texture_strength_db": strength * controls["texture_scale"],
            "scatterers_per_cell": scatterers,
            "direction_deg": direction,
            "frequency_tilt": controls["frequency_tilt"],
        }


class PhysicalSpectralPriorGenerator:
    """Generate co-registered spatial and analytic spectral priors.

    Radiometric means are read from the regional parameter file.  Spatial
    correlation, direction, speckle and sensor response are independently
    controlled by ``PhysicalSpectralConfig``; consequently two scenes can have
    the same regional mean while retaining different high-frequency content.
    """

    def __init__(
        self,
        param_path: os.PathLike,
        masks: Mapping[str, np.ndarray],
        image_size: Tuple[int, int],
        ship_azimuths: Optional[Sequence[float]],
        physical_config: PhysicalSpectralConfig,
        fft_config: SlidingWindowFFTConfig,
        normalization_stats: Optional[Mapping[str, np.ndarray]] = None,
        roughness_profile: Optional[Mapping[str, object]] = None,
        random_seed: Optional[int] = None,
    ):
        with Path(param_path).open("r", encoding="utf-8") as handle:
            self.params = json.load(handle)
        self.masks = dict(masks)
        self.image_size = tuple(int(value) for value in image_size)
        self.ship_azimuths = tuple(float(value) for value in (ship_azimuths or ()))
        self.config = physical_config
        self.config.validate()
        self.fft_config = fft_config
        self.rng = np.random.default_rng(random_seed)
        metadata = self.params.get("_meta", {})
        self.calibration_factor = float(metadata.get("calibration_factor", 1.0))
        self.epsilon = float(metadata.get("intensity_epsilon", 1e-6))
        self._fft_helper = SlidingWindowFFTExtractor(fft_config)
        self._normalization_stats = normalization_stats
        self._roughness_profile = roughness_profile
        self.scene_db = np.zeros(self.image_size, dtype=np.float64)
        self.scene = np.zeros(self.image_size, dtype=np.uint8)

    @staticmethod
    def _rotated_frequency(
        fx: np.ndarray, fy: np.ndarray, direction_deg: float
    ) -> Tuple[np.ndarray, np.ndarray]:
        angle = np.deg2rad(float(direction_deg))
        parallel = fx * np.cos(angle) + fy * np.sin(angle)
        perpendicular = -fx * np.sin(angle) + fy * np.cos(angle)
        return parallel, perpendicular

    def _region_spectrum(
        self,
        shape: Tuple[int, int],
        correlation_parallel: float,
        correlation_perpendicular: float,
        slope: float,
        direction_deg: float,
        texture_strength_db: float,
        scatterers_per_cell: float,
        frequency_tilt: float = 0.0,
    ) -> np.ndarray:
        fy = np.fft.fftfreq(shape[0]).astype(np.float64)[:, None]
        fx = np.fft.fftfreq(shape[1]).astype(np.float64)[None, :]
        parallel, perpendicular = self._rotated_frequency(fx, fy, direction_deg)
        radial = (
            (2.0 * np.pi * correlation_parallel * parallel) ** 2
            + (2.0 * np.pi * correlation_perpendicular * perpendicular) ** 2
        )
        spectrum = np.asarray((1.0 + radial) ** (-float(slope)), dtype=np.float64)

        # A Gaussian approximation of the range/azimuth modulation-transfer
        # function enforces a sensor-dependent high-frequency cutoff.
        sigma_x = self.config.azimuth_resolution_m / (
            2.355 * self.config.pixel_spacing_m
        )
        sigma_y = self.config.range_resolution_m / (
            2.355 * self.config.pixel_spacing_m
        )
        sensor = np.exp(
            -4.0
            * np.pi**2
            * (sigma_x**2 * fx**2 + sigma_y**2 * fy**2)
        )
        texture_scale = max(float(texture_strength_db), 0.0) ** 2
        # Resolution-aware speckle floor: fewer independent scatterers and
        # fewer looks retain more broad-band energy.
        speckle_floor = 1.0 / (
            max(float(scatterers_per_cell), 1e-6)
            * max(self.config.equivalent_looks, 1e-6)
        )
        observed = sensor * (texture_scale * spectrum + speckle_floor)
        normalized_radius = np.sqrt(fx**2 + fy**2) / np.sqrt(0.5**2 + 0.5**2)
        observed *= np.exp(float(frequency_tilt) * normalized_radius)
        observed[0, 0] = 0.0
        return observed

    def _spectral_random_field(self, power: np.ndarray) -> np.ndarray:
        white = self.rng.normal(size=power.shape)
        shaped = np.fft.ifft2(np.fft.fft2(white) * np.sqrt(np.maximum(power, 0.0))).real
        shaped -= shaped.mean()
        standard_deviation = shaped.std()
        if standard_deviation > 1e-8:
            shaped /= standard_deviation
        return shaped

    def _speckle(self, scatterers_per_cell: float) -> np.ndarray:
        looks = max(float(self.config.equivalent_looks), 1.0)
        if scatterers_per_cell >= 8.0:
            return self.rng.gamma(looks, 1.0 / looks, self.image_size)

        # Non-fully-developed speckle approximation for sparse effective
        # scatterers, inspired by Xu (IEEE GRSL 2022).  It explicitly sums
        # random complex phasors and then averages independent looks.
        count = max(1, int(round(scatterers_per_cell)))
        look_count = max(1, int(round(looks)))
        intensity = np.zeros(self.image_size, dtype=np.float64)
        for _ in range(look_count):
            real = np.zeros(self.image_size, dtype=np.float64)
            imaginary = np.zeros(self.image_size, dtype=np.float64)
            for _ in range(count):
                phase = self.rng.uniform(0.0, 2.0 * np.pi, self.image_size)
                real += np.cos(phase)
                imaginary += np.sin(phase)
            intensity += (real * real + imaginary * imaginary) / float(count)
        return intensity / float(look_count)

    def _region_linear(
        self,
        region: str,
        spectrum: np.ndarray,
        texture_strength_db: float,
        scatterers_per_cell: float,
    ) -> np.ndarray:
        mean_db = float(self.params.get(region, {}).get("mean_db", 0.0))
        texture_db = self._spectral_random_field(spectrum) * float(texture_strength_db)
        reflectivity = np.power(10.0, (mean_db + texture_db) / 10.0)
        return reflectivity * self._speckle(scatterers_per_cell)

    def _add_attributed_ship_centers(self, linear: np.ndarray) -> np.ndarray:
        ship_mask = np.asarray(self.masks.get("ship", np.zeros(self.image_size)), dtype=bool)
        labeled, component_count = label(ship_mask)
        if component_count == 0:
            return linear
        center_gain = np.power(10.0, self.config.ship_center_gain_db / 10.0)
        response = np.zeros(self.image_size, dtype=np.float64)
        for component_index in range(1, component_count + 1):
            component = labeled == component_index
            rows, columns = np.nonzero(component)
            if rows.size == 0:
                continue
            center_y, center_x = float(rows.mean()), float(columns.mean())
            angle_deg = (
                self.ship_azimuths[component_index - 1]
                if component_index <= len(self.ship_azimuths)
                else 90.0
            )
            angle = np.deg2rad(angle_deg)
            span = max(float(np.ptp(columns)), float(np.ptp(rows)), 2.0)
            offsets = np.linspace(-0.35, 0.35, self.config.ship_scattering_centers)
            base = max(float(np.mean(linear[component])), self.epsilon)
            for rank, offset in enumerate(offsets):
                x = int(round(center_x + offset * span * np.cos(angle)))
                y = int(round(center_y + offset * span * np.sin(angle)))
                if 0 <= y < self.image_size[0] and 0 <= x < self.image_size[1]:
                    taper = 1.0 - 0.35 * abs(2.0 * rank / max(len(offsets) - 1, 1) - 1.0)
                    response[y, x] += base * center_gain * taper
        sigma_y = max(
            0.5, self.config.range_resolution_m / (2.355 * self.config.pixel_spacing_m)
        )
        sigma_x = max(
            0.5, self.config.azimuth_resolution_m / (2.355 * self.config.pixel_spacing_m)
        )
        return linear + gaussian_filter(response, sigma=(sigma_y, sigma_x))

    def _radiometric_frequency_gain(self, region: str) -> float:
        """Map user Sigma0/mean dB to a bounded frequency-energy gain.

        Sigma0 controls radiometric brightness and total texture energy, while
        roughness controls how that energy is distributed across frequencies.
        The -10 dB reference keeps typical sea/land values in a stable range.
        """

        mean_db = float(self.params.get(region, {}).get("mean_db", -10.0))
        return float(np.clip(10.0 ** ((mean_db + 10.0) / 20.0), 0.25, 3.0))

    def _descriptor(self, power: np.ndarray, energy_gain: float = 1.0) -> np.ndarray:
        shifted = np.fft.fftshift(power).astype(np.float32)
        values = np.asarray(
            [float(np.sum(shifted * weight)) for weight in self._fft_helper._frequency_weights],
            dtype=np.float32,
        )
        values[:3] *= np.float32(energy_gain)
        np.log1p(values[:3], out=values[:3])
        direction_sum = float(values[3:].sum())
        values[3:] = (
            values[3:] / direction_sum
            if direction_sum > 1e-12
            else np.float32(1.0 / 3.0)
        )
        return values

    def _build_frequency_result(
        self,
        prior_db: np.ndarray,
        spectra: Mapping[str, np.ndarray],
    ) -> FrequencyPriorResult:
        regions = self._fft_helper._region_masks(
            self.masks,
            self.image_size,
            self.fft_config.coast_width,
            self.fft_config.coast_min_component_area,
        )
        raw = np.zeros((6, *self.image_size), dtype=np.float32)
        descriptors = {}
        for name, power in spectra.items():
            # Every q value follows the same analytic route:
            # q -> correlation/slope/strength -> PSD -> six band/direction
            # statistics.  The training profile supplies continuous q labels;
            # it never bypasses the PSD with target-derived templates.
            descriptors[name] = self._descriptor(
                power,
                energy_gain=self._radiometric_frequency_gain(name),
            )
        for index, name in enumerate(("land", "sea", "ship")):
            raw[:, regions[index].astype(bool)] = descriptors[name][:, None]

        coast = regions[3].astype(bool)
        if np.any(coast):
            coast_value = 0.5 * (descriptors["land"] + descriptors["sea"])
            # MLCL-style local contrast enters only at the semantic boundary:
            # a stronger user-specified land/sea scattering contrast predicts
            # more boundary high-frequency energy without copying RealSAR.
            land_db = float(self.params.get("land", {}).get("mean_db", 0.0))
            sea_db = float(self.params.get("sea", {}).get("mean_db", 0.0))
            contrast_gain = 1.0 + np.clip(abs(land_db - sea_db) / 20.0, 0.0, 1.0)
            coast_value[2] *= np.float32(contrast_gain)
            raw[:, coast] = coast_value[:, None]

            # The semantic coast normal supplies a spatially varying direction
            # cue instead of deriving it from random pixel variance.
            semantic = np.asarray(
                self.masks.get("semantic_land", self.masks.get("land")), dtype=np.float32
            )
            grad_x = cv2.Sobel(semantic, cv2.CV_32F, 1, 0, ksize=3)
            grad_y = cv2.Sobel(semantic, cv2.CV_32F, 0, 1, ksize=3)
            horizontal = np.abs(grad_x)
            vertical = np.abs(grad_y)
            diagonal = np.minimum(horizontal, vertical) * np.sqrt(2.0)
            directional = np.stack((horizontal, vertical, diagonal), axis=0)
            directional /= np.maximum(directional.sum(axis=0, keepdims=True), 1e-8)
            valid = coast & (directional.sum(axis=0) > 0)
            raw[3:, valid] = directional[:, valid]

        if self.fft_config.normalization == "dataset_standard":
            if self._normalization_stats is None:
                raise ValueError(
                    "Physical frequency standardization requires training-set statistics"
                )
            norm_mean = np.asarray(self._normalization_stats["mean"], dtype=np.float32)
            norm_std = np.asarray(self._normalization_stats["std"], dtype=np.float32)
            prior = (raw - norm_mean[:, None, None]) / norm_std[:, None, None]
            norm_state = "train_set_standardized"
        else:
            norm_mean = np.zeros(6, dtype=np.float32)
            norm_std = np.ones(6, dtype=np.float32)
            prior = raw.copy()
            norm_state = "raw_unstandardized"
        return FrequencyPriorResult(
            prior=prior.astype(np.float32),
            raw_features=raw,
            global_spectrum=self._fft_helper.global_spectrum(prior_db),
            region_masks=regions,
            normalization_mean=norm_mean,
            normalization_std=norm_std,
            normalization_state=norm_state,
            config=self.fft_config,
            source="physics_parameter_spectral_prior",
            metadata_extra={
                "physical_model": asdict(self.config),
                "ui_controls": {
                    "land_roughness_q": self.config.land_roughness_q,
                    "sea_roughness_q": self.config.sea_roughness_q,
                    "roughness_q_range": [ROUGHNESS_Q_MIN, ROUGHNESS_Q_MAX],
                    "roughness_definition": "normalized_texture_roughness_index",
                    "sigma0_role": "brightness_contrast_and_total_frequency_energy",
                    "roughness_role": (
                        "continuous_control_of_correlation_length_spectral_slope_"
                        "texture_strength_and_band_ratio"
                    ),
                },
                "resolved_spectral_parameters": {
                    "land": self.config.resolved_region_parameters("land"),
                    "sea": self.config.resolved_region_parameters("sea"),
                },
                "roughness_profile": (
                    {
                        "enabled": True,
                        "version": self._roughness_profile.get("version"),
                        "fit_scope": self._roughness_profile.get("fit_scope"),
                        "sample_files": self._roughness_profile.get("sample_files"),
                        "control": self._roughness_profile.get("control"),
                    }
                    if self._roughness_profile is not None
                    else {"enabled": False, "fallback": "analytic_presets"}
                ),
                "model_scope": "lightweight_image_domain_approximation",
                "spatial_prior_model": "unchanged_spg_lite_sar_image_generator",
                "references": {
                    "rough_surface_psd": "10.3390/rs14020311",
                    "resolution_speckle": "10.1109/LGRS.2022.3145996",
                    "physics_randomization": "10.1117/12.2666069",
                    "attributed_scattering_centers": "10.1109/ICSIDP62679.2024.10868336",
                    "multiple_scattering_inspiration": "10.1109/ACCESS.2025.3575702",
                },
                "design_inspirations": {
                    "local_contrast_mlcl": "10.1016/j.infrared.2022.104107",
                    "high_frequency_awareness_msda": "10.1109/TGRS.2025.3612039",
                    "frequency_auxiliary_refinement_fest": "10.1016/j.knosys.2025.114519",
                },
            },
        )

    def _make_region_spectra(
        self, shape: Tuple[int, int]
    ) -> Dict[str, np.ndarray]:
        land_parameters = self.config.resolved_region_parameters("land")
        sea_parameters = self.config.resolved_region_parameters("sea")
        return {
            "land": self._region_spectrum(
                shape,
                float(land_parameters["correlation_parallel_px"]),
                float(land_parameters["correlation_perpendicular_px"]),
                float(land_parameters["spectral_slope"]),
                float(land_parameters["direction_deg"]),
                float(land_parameters["texture_strength_db"]),
                float(land_parameters["scatterers_per_cell"]),
                float(land_parameters["frequency_tilt"]),
            ),
            "sea": self._region_spectrum(
                shape,
                float(sea_parameters["correlation_parallel_px"]),
                float(sea_parameters["correlation_perpendicular_px"]),
                float(sea_parameters["spectral_slope"]),
                float(sea_parameters["direction_deg"]),
                float(sea_parameters["texture_strength_db"]),
                float(sea_parameters["scatterers_per_cell"]),
                float(sea_parameters["frequency_tilt"]),
            ),
            "ship": self._region_spectrum(
                shape,
                2.0,
                1.0,
                1.2,
                float(np.mean(self.ship_azimuths))
                if self.ship_azimuths
                else 90.0,
                max(self.config.land_texture_strength_db, 4.0),
                self.config.ship_scatterers_per_cell,
            ),
        }

    def generate_frequency_input(
        self, spatial_prior_db: np.ndarray
    ) -> FrequencyPriorResult:
        """Generate only the analytic frequency condition.

        ``spatial_prior_db`` is used solely for the diagnostic global-spectrum
        preview. The six conditioning channels come from Sigma0, roughness,
        semantic masks and ship geometry, not from an FFT of PriorSAR.
        """

        reference = np.asarray(spatial_prior_db, dtype=np.float64)
        if reference.shape != self.image_size:
            raise ValueError(
                f"Spatial-prior reference has shape {reference.shape}, "
                f"expected {self.image_size}"
            )
        descriptor_size = int(self.fft_config.window_size)
        descriptor_spectra = self._make_region_spectra(
            (descriptor_size, descriptor_size)
        )
        return self._build_frequency_result(reference, descriptor_spectra)

    def generate(self) -> Tuple[np.ndarray, FrequencyPriorResult]:
        height, width = self.image_size
        land_parameters = self.config.resolved_region_parameters("land")
        sea_parameters = self.config.resolved_region_parameters("sea")

        # Full-resolution spectra shape the spatial random fields. A separate
        # window-sized spectrum is integrated by the same masks as the local
        # FFT target, keeping descriptors valid for arbitrary image sizes.
        spatial_spectra = self._make_region_spectra((height, width))
        descriptor_size = int(self.fft_config.window_size)
        descriptor_spectra = self._make_region_spectra(
            (descriptor_size, descriptor_size)
        )
        linear = np.full(self.image_size, self.epsilon, dtype=np.float64)
        region_specs = (
            (
                "land",
                float(land_parameters["texture_strength_db"]),
                float(land_parameters["scatterers_per_cell"]),
            ),
            (
                "sea",
                float(sea_parameters["texture_strength_db"]),
                float(sea_parameters["scatterers_per_cell"]),
            ),
            (
                "ship",
                max(self.config.land_texture_strength_db, 4.0),
                self.config.ship_scatterers_per_cell,
            ),
        )
        for name, strength, scatterers in region_specs:
            mask = np.asarray(self.masks.get(name, np.zeros(self.image_size)), dtype=bool)
            if np.any(mask):
                region_linear = self._region_linear(
                    name, spatial_spectra[name], strength, scatterers
                )
                linear[mask] = region_linear[mask]
        linear = self._add_attributed_ship_centers(linear)

        sigma_y = max(
            0.0, self.config.range_resolution_m / (2.355 * self.config.pixel_spacing_m)
        )
        sigma_x = max(
            0.0, self.config.azimuth_resolution_m / (2.355 * self.config.pixel_spacing_m)
        )
        if sigma_x > 0.0 or sigma_y > 0.0:
            linear = gaussian_filter(linear, sigma=(sigma_y, sigma_x))
        self.scene_db = 10.0 * np.log10(np.maximum(linear, self.epsilon))
        self.scene = log_backscatter_to_pixel(
            self.scene_db, calibration_factor=self.calibration_factor
        )
        return self.scene, self._build_frequency_result(
            self.scene_db, descriptor_spectra
        )

    def save_parameters(self, path: os.PathLike) -> None:
        payload = dict(self.params)
        payload["physics_spectral"] = asdict(self.config)
        payload["physics_spectral"]["model_scope"] = (
            "lightweight image-domain physical/statistical approximation"
        )
        payload["physics_spectral"]["resolved_spectral_parameters"] = {
            "land": self.config.resolved_region_parameters("land"),
            "sea": self.config.resolved_region_parameters("sea"),
        }
        with Path(path).open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=4, ensure_ascii=False)

    def visualize(self, save_path: os.PathLike) -> None:
        output = Path(save_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        _write_image(output, self.scene)


def save_frequency_prior(path: os.PathLike, result: FrequencyPriorResult) -> None:
    """Atomically save the lossless prior and its extraction metadata.

    Writing directly to the destination leaves a truncated NPZ when a disk
    becomes full. A sibling temporary file is completed first and replaces the
    destination only after the ZIP archive closes successfully.
    """

    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    physical_source = result.source == "physics_parameter_spectral_prior"
    target_source = result.source == "real_sar_relative_db"
    metadata = {
        "version": FREQUENCY_PRODUCT_VERSION,
        "source": result.source,
        "product_role": "training_target" if target_source else "conditional_input",
        "input_domain": (
            "user_geometry_scattering_and_sensor_parameters"
            if physical_source
            else "relative_log_backscatter_db"
        ),
        "frequency_channels": FREQUENCY_CHANNELS,
        "region_channels": REGION_CHANNELS,
        "orientation_definition": "Fourier wave-vector orientation; spatial structures are orthogonal",
        "direction_definition": (
            "local directional power divided by horizontal+vertical+diagonal power"
        ),
        "normalization": {
            "state": result.normalization_state,
            "scope": "training_set" if result.normalization_state == "train_set_standardized" else "none",
            "formula": "(x - train_mean) / train_std",
        },
        "prior_shape": list(result.prior.shape),
        "config": asdict(result.config),
    }
    if result.metadata_extra:
        metadata.update(dict(result.metadata_extra))
    temporary = output.with_name(f".{output.name}.{os.getpid()}.tmp")
    try:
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
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, output)
    except BaseException:
        if temporary.exists():
            temporary.unlink()
        raise


def load_frequency_prior(path: os.PathLike, normalized: bool = True) -> np.ndarray:
    """Load a CHW frequency prior from an FSPG-SAR ``.npz`` product."""

    with np.load(path, allow_pickle=False) as data:
        key = "frequency_prior" if normalized else "raw_frequency_features"
        if not normalized and key not in data and "raw_log_energy" in data:
            # Read compatibility for version-1 products only.  Such products
            # still need regeneration because their directional definition is
            # absolute energy rather than a ratio.
            key = "raw_log_energy"
        if key not in data:
            raise KeyError(f"'{key}' not found in frequency-prior file: {path}")
        prior = np.asarray(data[key], dtype=np.float32)
    if prior.ndim != 3 or prior.shape[0] != len(FREQUENCY_CHANNELS):
        raise ValueError(f"Invalid frequency-prior shape {prior.shape} in: {path}")
    return prior


def _frequency_files(roots: Sequence[os.PathLike]) -> Sequence[Path]:
    files = []
    for root_value in roots:
        root = Path(root_value)
        if root.is_file() and root.suffix.lower() == ".npz":
            files.append(root)
        elif root.is_dir():
            files.extend(sorted(root.rglob("*.npz")))
        else:
            raise FileNotFoundError(f"Frequency-prior path does not exist: {root}")
    unique = sorted(set(path.resolve() for path in files))
    if not unique:
        raise RuntimeError("No frequency-prior .npz files were found")
    return unique


def _load_raw_v2(path: os.PathLike) -> np.ndarray:
    with np.load(path, allow_pickle=False) as data:
        if "raw_frequency_features" not in data:
            raise ValueError(
                f"Version-2 raw_frequency_features not found in {path}; regenerate this sample"
            )
        raw = np.asarray(data["raw_frequency_features"], dtype=np.float32)
        names = tuple(str(value) for value in data["channel_names"].tolist())
    if raw.ndim != 3 or raw.shape[0] != len(FREQUENCY_CHANNELS):
        raise ValueError(f"Invalid raw feature shape {raw.shape} in: {path}")
    if names != FREQUENCY_CHANNELS:
        raise ValueError(f"Frequency channel mismatch in {path}: {names}")
    if not np.all(np.isfinite(raw)):
        raise ValueError(f"Raw frequency features contain NaN or Inf: {path}")
    return raw


def _load_raw_frequency_with_regions(
    path: os.PathLike,
) -> Tuple[np.ndarray, np.ndarray, Mapping[str, object]]:
    with np.load(path, allow_pickle=False) as data:
        raw = np.asarray(data["raw_frequency_features"], dtype=np.float32)
        regions = np.asarray(data["region_masks"], dtype=np.uint8)
        names = tuple(str(value) for value in data["channel_names"].tolist())
        metadata = json.loads(str(data["metadata_json"].item()))
    if raw.ndim != 3 or raw.shape[0] != len(FREQUENCY_CHANNELS):
        raise ValueError(f"Invalid raw feature shape {raw.shape} in: {path}")
    if regions.shape != (len(REGION_CHANNELS), *raw.shape[-2:]):
        raise ValueError(f"Invalid region masks {regions.shape} in: {path}")
    if names != FREQUENCY_CHANNELS:
        raise ValueError(f"Frequency channel mismatch in {path}: {names}")
    if metadata.get("source") != "real_sar_relative_db":
        raise ValueError(
            f"Roughness profiles must be fitted from RealSAR targets, got "
            f"source={metadata.get('source')!r} in {path}"
        )
    if not np.all(np.isfinite(raw)):
        raise ValueError(f"Raw frequency features contain NaN or Inf: {path}")
    return raw, regions, metadata


def fit_roughness_profile(
    roots: Sequence[os.PathLike], output_path: os.PathLike
) -> Mapping[str, object]:
    """Fit continuous train-only roughness labels from RealSAR frequency targets.

    Each image contributes at most one descriptor per semantic region, so large
    regions do not dominate the calibration. A three-band spectral centroid is
    robustly mapped from the training-set 5th/95th percentiles to q in [0, 100].
    The resulting per-stem q values supervise the analytic q->PSD input path;
    validation/test images never receive a target-derived assignment.
    """

    files = _frequency_files(roots)
    samples: Dict[str, list] = {"land": [], "sea": []}
    seen_stems = set()
    for path in tqdm(files, desc="Fit train roughness profile"):
        if path.stem in seen_stems:
            raise RuntimeError(
                f"Duplicate stem {path.stem!r} while fitting roughness profile"
            )
        seen_stems.add(path.stem)
        raw, regions, metadata = _load_raw_frequency_with_regions(path)
        fft_config = metadata.get("config", {})
        low_cut = float(fft_config.get("low_cut", 0.15))
        mid_cut = float(fft_config.get("mid_cut", 0.45))
        if not 0.0 < low_cut < mid_cut < 1.0:
            raise ValueError(f"Invalid frequency cuts in roughness target: {path}")
        band_centers = np.asarray(
            (0.5 * low_cut, 0.5 * (low_cut + mid_cut), 0.5 * (mid_cut + 1.0)),
            dtype=np.float64,
        )
        for region_index, region_name in enumerate(("land", "sea")):
            valid = regions[region_index].astype(bool)
            if not np.any(valid):
                continue
            descriptor = np.mean(raw[:, valid], axis=1, dtype=np.float64)
            band_energy = np.expm1(np.maximum(descriptor[:3], 0.0))
            total = float(np.sum(band_energy))
            score = (
                float(np.dot(band_energy / total, band_centers))
                if total > 1e-12
                else 0.0
            )
            samples[region_name].append((path.stem, descriptor, score))

    profile_regions: Dict[str, object] = {}
    assignments: Dict[str, Dict[str, float]] = {}
    for region_name, region_samples in samples.items():
        if len(region_samples) < 3:
            profile_regions[region_name] = {
                "available": False,
                "reason": "fewer_than_three_training_images",
                "sample_count": len(region_samples),
                "descriptor_knots": [],
            }
            continue
        scores = np.asarray([item[2] for item in region_samples], dtype=np.float64)
        q05, q95 = (float(value) for value in np.quantile(scores, (0.05, 0.95)))
        if q95 - q05 <= 1e-12:
            order = np.argsort(scores, kind="mergesort")
            q_values = np.empty(len(scores), dtype=np.float64)
            q_values[order] = np.linspace(0.0, 100.0, len(scores), dtype=np.float64)
            calibration_method = "rank_percentile_fallback"
        else:
            q_values = 100.0 * np.clip((scores - q05) / (q95 - q05), 0.0, 1.0)
            calibration_method = "train_q05_q95_spectral_centroid"

        descriptors = np.stack([item[1] for item in region_samples], axis=0)
        for (stem, _, _), roughness_q in zip(region_samples, q_values):
            assignments.setdefault(stem, {})[region_name] = float(roughness_q)

        # Diagnostic empirical curve. It is saved for auditing and plotting,
        # but generation always follows the analytic q->PSD route.
        descriptor_knots = []
        bandwidth = 12.5
        for knot in ROUGHNESS_Q_KNOTS:
            weights = np.exp(-0.5 * ((q_values - knot) / bandwidth) ** 2)
            if float(np.sum(weights)) <= 1e-12:
                nearest = int(np.argmin(np.abs(q_values - knot)))
                descriptor = descriptors[nearest].copy()
                effective_count = 1.0
            else:
                descriptor = np.average(descriptors, axis=0, weights=weights)
                effective_count = float(np.sum(weights))
            direction_total = float(np.sum(descriptor[3:]))
            descriptor[3:] = (
                descriptor[3:] / direction_total
                if direction_total > 1e-12
                else np.full(3, 1.0 / 3.0, dtype=np.float64)
            )
            descriptor_knots.append(
                {
                    "q": float(knot),
                    "descriptor": descriptor.tolist(),
                    "effective_sample_weight": effective_count,
                }
            )
        profile_regions[region_name] = {
            "available": True,
            "score": "three_band_normalized_spectral_centroid",
            "calibration_method": calibration_method,
            "score_quantiles": {"q05": q05, "q95": q95},
            "q_summary": {
                "minimum": float(np.min(q_values)),
                "median": float(np.median(q_values)),
                "maximum": float(np.max(q_values)),
            },
            "q_knots": list(ROUGHNESS_Q_KNOTS),
            "descriptor_knots": descriptor_knots,
            "descriptor_role": "diagnostic_only_not_used_as_frequency_input",
            "sample_count": len(region_samples),
        }

    if not any(
        region_profile.get("available", False)
        for region_profile in profile_regions.values()
    ):
        raise RuntimeError(
            "No land or sea region has enough training samples to fit a roughness profile"
        )

    payload: Dict[str, object] = {
        "version": 2,
        "fit_scope": "training_set_only",
        "source": "real_sar_relative_db",
        "control": "continuous_normalized_texture_roughness_index",
        "roughness_q_range": [ROUGHNESS_Q_MIN, ROUGHNESS_Q_MAX],
        "mapping": (
            "q_to_correlation_length_spectral_slope_texture_strength_to_psd_"
            "to_six_channel_frequency_input"
        ),
        "channel_names": list(FREQUENCY_CHANNELS),
        "sample_files": len(files),
        "regions": profile_regions,
        "assignments": assignments,
    }
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)
    return payload


def load_roughness_profile(path: os.PathLike) -> Mapping[str, object]:
    with Path(path).open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if payload.get("fit_scope") != "training_set_only":
        raise ValueError(f"Roughness profile was not fitted on training only: {path}")
    if tuple(payload.get("channel_names", ())) != FREQUENCY_CHANNELS:
        raise ValueError(f"Roughness-profile channel mismatch in: {path}")
    if int(payload.get("version", 0)) != 2:
        raise ValueError(
            f"{path} uses an obsolete discrete roughness profile. Refit it with "
            "the current --fit_roughness_profile implementation."
        )
    if payload.get("control") != "continuous_normalized_texture_roughness_index":
        raise ValueError(f"Continuous roughness control metadata missing from: {path}")
    regions = payload.get("regions")
    if not isinstance(regions, Mapping):
        raise ValueError(f"Roughness-profile regions missing from: {path}")
    for region in ("land", "sea"):
        region_profile = regions.get(region, {})
        if not region_profile.get("available", False):
            continue
        knots = region_profile.get("descriptor_knots", ())
        if len(knots) != len(ROUGHNESS_Q_KNOTS):
            raise ValueError(f"Invalid {region} roughness knots in: {path}")
        for expected_q, knot in zip(ROUGHNESS_Q_KNOTS, knots):
            if not np.isclose(float(knot.get("q", np.nan)), expected_q):
                raise ValueError(f"Invalid {region} roughness-knot coordinate in: {path}")
            descriptor = np.asarray(
                knot.get("descriptor"), dtype=np.float32
            )
            if descriptor.shape != (len(FREQUENCY_CHANNELS),):
                raise ValueError(
                    f"Invalid {region}/q={expected_q:g} descriptor in: {path}"
                )
            if not np.all(np.isfinite(descriptor)):
                raise ValueError(
                    f"Non-finite {region}/q={expected_q:g} descriptor in: {path}"
                )
    assignments = payload.get("assignments", {})
    if not isinstance(assignments, Mapping):
        raise ValueError(f"Roughness-profile assignments missing from: {path}")
    for stem, assignment in assignments.items():
        if not isinstance(assignment, Mapping):
            raise ValueError(f"Invalid roughness assignment for {stem!r} in: {path}")
        for region, q in assignment.items():
            if region not in {"land", "sea"}:
                raise ValueError(f"Unknown assigned region {region!r} in: {path}")
            _validate_roughness_q(q, f"assignments[{stem!r}][{region!r}]")
    return payload


def fit_frequency_standardization(
    roots: Sequence[os.PathLike], output_path: os.PathLike
) -> Dict[str, np.ndarray]:
    """Fit channel-wise mean/std using only frequency products under roots."""

    files = _frequency_files(roots)
    count = 0
    mean = np.zeros(len(FREQUENCY_CHANNELS), dtype=np.float64)
    m2 = np.zeros(len(FREQUENCY_CHANNELS), dtype=np.float64)
    for path in tqdm(files, desc="Fit train frequency statistics"):
        raw = _load_raw_v2(path).astype(np.float64, copy=False)
        batch_count = int(raw.shape[1] * raw.shape[2])
        batch_mean = np.mean(raw, axis=(1, 2), dtype=np.float64)
        centered = raw - batch_mean[:, None, None]
        batch_m2 = np.sum(centered * centered, axis=(1, 2), dtype=np.float64)
        if count == 0:
            mean = batch_mean
            m2 = batch_m2
            count = batch_count
            continue
        delta = batch_mean - mean
        combined = count + batch_count
        mean += delta * (batch_count / combined)
        m2 += batch_m2 + delta * delta * (count * batch_count / combined)
        count = combined

    std = np.sqrt(m2 / max(count, 1))
    std = np.maximum(std, 1e-8)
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
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)
    return {"mean": mean.astype(np.float32), "std": std.astype(np.float32)}


def load_frequency_standardization(path: os.PathLike) -> Dict[str, np.ndarray]:
    with Path(path).open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    names = tuple(payload.get("channel_names", ()))
    if names != FREQUENCY_CHANNELS:
        raise ValueError(f"Statistics channel mismatch in {path}: {names}")
    mean = np.asarray(payload.get("mean"), dtype=np.float32)
    std = np.asarray(payload.get("std"), dtype=np.float32)
    if mean.shape != (len(FREQUENCY_CHANNELS),) or std.shape != mean.shape:
        raise ValueError(f"Invalid normalization-statistics shape in: {path}")
    if not np.all(np.isfinite(mean)) or not np.all(np.isfinite(std)) or np.any(std <= 0):
        raise ValueError(f"Invalid normalization statistics in: {path}")
    return {"mean": mean, "std": std}


def apply_frequency_standardization(
    roots: Sequence[os.PathLike], stats_path: os.PathLike
) -> int:
    """Apply one train-fitted transform to every listed split, in place."""

    stats = load_frequency_standardization(stats_path)
    mean = stats["mean"]
    std = stats["std"]
    files = _frequency_files(roots)
    for path in tqdm(files, desc="Apply train frequency statistics"):
        raw = _load_raw_v2(path)
        standardized = (raw - mean[:, None, None]) / std[:, None, None]
        with np.load(path, allow_pickle=False) as archive:
            arrays = {key: np.asarray(archive[key]) for key in archive.files}
        metadata = json.loads(str(arrays["metadata_json"].item()))
        metadata["normalization"] = {
            "state": "train_set_standardized",
            "scope": "training_set",
            "formula": "(x - train_mean) / train_std",
            "statistics_file": Path(stats_path).name,
        }
        arrays["frequency_prior"] = standardized.astype(np.float32)
        arrays["normalization_mean"] = mean.astype(np.float32)
        arrays["normalization_std"] = std.astype(np.float32)
        arrays["metadata_json"] = np.asarray(json.dumps(metadata, ensure_ascii=False))
        temporary = path.with_name(path.name + ".tmp")
        with temporary.open("wb") as handle:
            np.savez_compressed(handle, **arrays)
        os.replace(temporary, path)

        for ancestor in path.parents:
            if ancestor.name != "frequency_prior":
                continue
            relative = path.relative_to(ancestor).with_suffix(".png")
            preview = ancestor.parent / "frequency_prior_preview" / relative
            _write_image(preview, make_frequency_preview(standardized))
            break
    return len(files)


def make_frequency_preview(prior: np.ndarray) -> np.ndarray:
    """Create a labelled 2x3 colour preview without changing stored data."""

    prior = np.asarray(prior, dtype=np.float32)
    if prior.ndim != 3 or prior.shape[0] != len(FREQUENCY_CHANNELS):
        raise ValueError(f"Expected a 6xHxW prior, got {prior.shape}")

    tiles = []
    for channel, name in zip(prior, FREQUENCY_CHANNELS):
        gray = _robust_uint8(channel) if np.max(channel) > 1.0 or np.min(channel) < 0.0 else np.rint(
            np.clip(channel, 0.0, 1.0) * 255.0
        ).astype(np.uint8)
        tile = cv2.applyColorMap(gray, cv2.COLORMAP_TURBO)
        cv2.rectangle(tile, (0, 0), (min(tile.shape[1], 360), 30), (0, 0, 0), -1)
        cv2.putText(
            tile,
            name,
            (8, 21),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        tiles.append(tile)
    return np.vstack((np.hstack(tiles[:3]), np.hstack(tiles[3:])))


class SARParameterExtractor(_SPGLiteSARParameterExtractor):
    """SGP-Lite parameter extractor with an added local-FFT prior method."""

    def extract_frequency_prior(
        self,
        config: Optional[SlidingWindowFFTConfig] = None,
        source_image: Optional[np.ndarray] = None,
        source_name: str = "real_sar_relative_db",
        normalization_stats: Optional[Mapping[str, np.ndarray]] = None,
    ) -> FrequencyPriorResult:
        if not hasattr(self, "masks") or not isinstance(self.masks, Mapping):
            self.segment_terrain()
        if source_image is None:
            if self.log_backscatter_db is None:
                self.preprocess()
            source_image = self.log_backscatter_db
        result = SlidingWindowFFTExtractor(config, normalization_stats).extract(
            source_image, masks=self.masks, source=source_name
        )
        self.frequency_prior_result = result
        return result


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Generate FSPG-SAR spatial priors, leakage-free frequency inputs, "
            "and RealSAR-derived frequency supervision."
        )
    )
    parser.add_argument(
        "--img_dir",
        default=None,
        help=(
            "Root containing all real SAR images. All supported images below "
            "this directory are processed recursively without train/val/test splitting."
        ),
    )
    parser.add_argument(
        "--xml_dir",
        default=None,
        help="Root containing matching OBB XML files; scanned recursively by filename stem.",
    )
    parser.add_argument(
        "--output_dir",
        default=None,
        help=(
            "Dataset root. Products are written directly to scattering/, "
            "frequency_prior/, spectrum/ and the other artifact directories."
        ),
    )
    parser.add_argument(
        "--split",
        choices=("train", "val", "test"),
        default=None,
        help=argparse.SUPPRESS,
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "--preserve_split_layout",
        action="store_true",
        help=(
            "Mirror relative train/val/test subdirectories from --img_dir into "
            "every generated modality instead of producing a flat corpus."
        ),
    )
    parser.add_argument(
        "--reuse_existing_frequency_target",
        action="store_true",
        help=(
            "Keep an existing RealSAR-derived frequency_prior at the mirrored "
            "destination; useful when only scattering/mask/frequency_input were deleted."
        ),
    )
    parser.add_argument(
        "--land_mask_mode", choices=("envelope", "per_box"), default="envelope"
    )
    parser.add_argument(
        "--land_threshold_mode", choices=("global", "global_local"), default="global"
    )
    parser.add_argument(
        "--prior_model",
        choices=("physics_spectral", "legacy"),
        default="physics_spectral",
        help=(
            "physics_spectral jointly generates PriorSAR and an analytic, "
            "user-parameter-driven frequency_input; legacy preserves the "
            "SGP-Lite PriorSAR and PriorSAR-to-FFT input for ablation."
        ),
    )
    parser.add_argument(
        "--frequency_source",
        choices=("real", "prior"),
        default="real",
        help="Use real SAR for supervision (recommended) or PriorSAR for an ablation.",
    )
    parser.add_argument("--fft_window", type=int, default=64)
    parser.add_argument("--fft_stride", type=int, default=16)
    parser.add_argument("--low_cut", type=float, default=0.15)
    parser.add_argument("--mid_cut", type=float, default=0.45)
    parser.add_argument("--direction_half_width", type=float, default=22.5)
    parser.add_argument("--coast_width", type=int, default=5)
    parser.add_argument(
        "--coast_min_component_area",
        type=int,
        default=256,
        help="Discard smaller semantic-land components before forming the coast boundary.",
    )
    parser.add_argument(
        "--frequency_normalization",
        choices=("none", "dataset_standard"),
        default="none",
        help=(
            "Use raw features (default) or a fixed training-set z-score. "
            "dataset_standard requires --normalization_stats."
        ),
    )
    parser.add_argument(
        "--normalization_stats",
        default=None,
        help="Training-set statistics JSON used during generation with dataset_standard.",
    )
    postprocess = parser.add_mutually_exclusive_group()
    postprocess.add_argument(
        "--fit_frequency_stats",
        nargs="+",
        metavar="TRAIN_FREQUENCY_DIR",
        help="Fit unified channel statistics recursively from train .npz files, then exit.",
    )
    postprocess.add_argument(
        "--apply_frequency_stats",
        metavar="STATS_JSON",
        help="Apply train-fitted statistics in place to --frequency_prior_dirs, then exit.",
    )
    postprocess.add_argument(
        "--fit_roughness_profile",
        nargs="+",
        metavar="TRAIN_FREQUENCY_TARGET_DIR",
        help=(
            "Fit continuous land/sea q assignments and diagnostics from "
            "RealSAR-derived training frequency targets, then exit."
        ),
    )
    parser.add_argument(
        "--stats_output",
        default=None,
        help="Output JSON for --fit_frequency_stats.",
    )
    parser.add_argument(
        "--frequency_prior_dirs",
        nargs="+",
        default=None,
        help="Train/val/test frequency-prior directories for --apply_frequency_stats.",
    )
    parser.add_argument(
        "--roughness_profile_output",
        default=None,
        help="Output JSON required by --fit_roughness_profile.",
    )
    parser.add_argument(
        "--add_extra_speckle",
        action="store_true",
        help="Preserve the optional SGP-Lite linear-domain Gamma speckle path.",
    )
    parser.add_argument("--looks", type=float, default=4.0)
    parser.add_argument(
        "--physical_params_json",
        default=None,
        help=(
            "Optional JSON object (or its physics_spectral field) overriding "
            "hidden system parameters for expert ablation. Normal UI use needs "
            "only a continuous roughness slider for the selected region."
        ),
    )
    parser.add_argument(
        "--land_roughness_q",
        type=float,
        default=None,
        metavar="0_TO_100",
        help=(
            "Continuous normalized land-texture roughness; 0 is smooth, 50 is "
            f"the reference texture and 100 is rough. Default: {ROUGHNESS_Q_DEFAULT_LAND:g}."
        ),
    )
    parser.add_argument(
        "--sea_roughness_q",
        type=float,
        default=None,
        metavar="0_TO_100",
        help=(
            "Continuous normalized isotropic sea-texture roughness; 0 is smooth "
            f"and 100 is rough. Default: {ROUGHNESS_Q_DEFAULT_SEA:g}."
        ),
    )
    # Read compatibility for old preprocessing commands. New UI and scripts
    # must use the continuous *_roughness_q arguments above.
    parser.add_argument(
        "--land_roughness",
        choices=("smooth", "normal", "rough"),
        default=None,
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--sea_roughness",
        choices=("smooth", "normal", "rough"),
        default=None,
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--roughness_profile",
        default=None,
        help=(
            "Optional training-fitted roughness-profile JSON. It supplies the "
            "continuous train-only q assignments and calibration diagnostics."
        ),
    )
    parser.add_argument(
        "--roughness_assignment",
        choices=("fixed", "profile"),
        default="fixed",
        help=(
            "fixed uses the two CLI q values for every sample; profile uses "
            "continuous train-only assignments where available and otherwise "
            "falls back to the fixed q values."
        ),
    )
    # Hidden system-profile parameters. They remain parseable for reproducible
    # ablations and expert JSON overrides, but normal users/UI code should not
    # need to provide them.
    parser.add_argument("--range_resolution_m", type=float, default=3.0, help=argparse.SUPPRESS)
    parser.add_argument("--azimuth_resolution_m", type=float, default=3.0, help=argparse.SUPPRESS)
    parser.add_argument("--pixel_spacing_m", type=float, default=1.0, help=argparse.SUPPRESS)
    parser.add_argument("--equivalent_looks", type=float, default=4.0, help=argparse.SUPPRESS)
    parser.add_argument("--land_corr_parallel_px", type=float, default=8.0, help=argparse.SUPPRESS)
    parser.add_argument("--land_corr_perpendicular_px", type=float, default=3.0, help=argparse.SUPPRESS)
    parser.add_argument("--land_spectral_slope", type=float, default=1.8, help=argparse.SUPPRESS)
    parser.add_argument("--land_texture_strength_db", type=float, default=3.0, help=argparse.SUPPRESS)
    parser.add_argument("--land_direction_deg", type=float, default=0.0, help=argparse.SUPPRESS)
    parser.add_argument("--land_scatterers_per_cell", type=float, default=12.0, help=argparse.SUPPRESS)
    parser.add_argument("--sea_correlation_length_px", type=float, default=4.0, help=argparse.SUPPRESS)
    parser.add_argument("--sea_spectral_slope", type=float, default=2.2, help=argparse.SUPPRESS)
    parser.add_argument("--sea_texture_strength_db", type=float, default=1.2, help=argparse.SUPPRESS)
    parser.add_argument("--sea_scatterers_per_cell", type=float, default=16.0, help=argparse.SUPPRESS)
    parser.add_argument("--ship_scatterers_per_cell", type=float, default=4.0, help=argparse.SUPPRESS)
    parser.add_argument("--ship_scattering_centers", type=int, default=5, help=argparse.SUPPRESS)
    parser.add_argument("--ship_center_gain_db", type=float, default=8.0, help=argparse.SUPPRESS)
    parser.add_argument(
        "--save_spatial_visual",
        action="store_true",
        help=(
            "Also save the large 2x3 RealSAR/mask/PriorSAR diagnostic panel. "
            "Disabled by default for stable, faster headless-server preprocessing."
        ),
    )
    parser.add_argument(
        "--debug_stages",
        action="store_true",
        help="Print each processing stage with flush=True to locate native crashes.",
    )
    parser.add_argument(
        "--opencv_threads",
        type=int,
        default=1,
        help="Number of OpenCV CPU threads; default 1 avoids server OpenMP conflicts.",
    )
    return parser


def _physical_config_from_args(args: argparse.Namespace) -> PhysicalSpectralConfig:
    legacy_to_q = {"smooth": 0.0, "normal": 50.0, "rough": 100.0}
    if args.land_roughness is not None and args.land_roughness_q is not None:
        raise ValueError("Select only --land_roughness_q; do not combine it with legacy --land_roughness")
    if args.sea_roughness is not None and args.sea_roughness_q is not None:
        raise ValueError("Select only --sea_roughness_q; do not combine it with legacy --sea_roughness")
    land_q = (
        legacy_to_q[args.land_roughness]
        if args.land_roughness is not None
        else (
            ROUGHNESS_Q_DEFAULT_LAND
            if args.land_roughness_q is None
            else args.land_roughness_q
        )
    )
    sea_q = (
        legacy_to_q[args.sea_roughness]
        if args.sea_roughness is not None
        else (
            ROUGHNESS_Q_DEFAULT_SEA
            if args.sea_roughness_q is None
            else args.sea_roughness_q
        )
    )
    values = {
        "land_roughness_q": land_q,
        "sea_roughness_q": sea_q,
        "range_resolution_m": args.range_resolution_m,
        "azimuth_resolution_m": args.azimuth_resolution_m,
        "pixel_spacing_m": args.pixel_spacing_m,
        "equivalent_looks": args.equivalent_looks,
        "land_correlation_parallel_px": args.land_corr_parallel_px,
        "land_correlation_perpendicular_px": args.land_corr_perpendicular_px,
        "land_spectral_slope": args.land_spectral_slope,
        "land_texture_strength_db": args.land_texture_strength_db,
        "land_direction_deg": args.land_direction_deg,
        "land_scatterers_per_cell": args.land_scatterers_per_cell,
        "sea_correlation_length_px": args.sea_correlation_length_px,
        "sea_spectral_slope": args.sea_spectral_slope,
        "sea_texture_strength_db": args.sea_texture_strength_db,
        "sea_scatterers_per_cell": args.sea_scatterers_per_cell,
        "ship_scatterers_per_cell": args.ship_scatterers_per_cell,
        "ship_scattering_centers": args.ship_scattering_centers,
        "ship_center_gain_db": args.ship_center_gain_db,
    }
    if args.physical_params_json:
        source = Path(args.physical_params_json)
        with source.open("r", encoding="utf-8") as handle:
            overrides = json.load(handle)
        if "physics_spectral" in overrides:
            overrides = overrides["physics_spectral"]
        if not isinstance(overrides, Mapping):
            raise TypeError("--physical_params_json must contain a JSON object")
        overrides = dict(overrides)
        for region in ("land", "sea"):
            legacy_key = f"{region}_roughness"
            q_key = f"{region}_roughness_q"
            if legacy_key in overrides:
                if q_key in overrides:
                    raise ValueError(
                        f"JSON contains both {legacy_key!r} and {q_key!r}; keep only {q_key!r}"
                    )
                legacy_value = str(overrides.pop(legacy_key))
                if legacy_value not in legacy_to_q:
                    raise ValueError(f"Unknown legacy roughness label: {legacy_value!r}")
                overrides[q_key] = legacy_to_q[legacy_value]
        ignored_metadata = {
            "model_scope",
            "resolved_spectral_parameters",
            "roughness_definition",
        }
        unknown = sorted(set(overrides) - set(values) - ignored_metadata)
        if unknown:
            raise ValueError(
                "Unknown physical parameter(s) in JSON: " + ", ".join(unknown)
            )
        values.update({key: value for key, value in overrides.items() if key in values})
    config = PhysicalSpectralConfig(**values)
    config.validate()
    return config


def _index_unique_files(
    root: Path, extensions: Sequence[str], description: str
) -> Dict[str, Path]:
    """Index files recursively by stem and reject ambiguous duplicate names."""

    allowed = {extension.lower() for extension in extensions}
    index: Dict[str, Path] = {}
    duplicates: Dict[str, list] = {}
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in allowed:
            continue
        stem = path.stem
        if stem in index:
            duplicates.setdefault(stem, [index[stem]]).append(path)
        else:
            index[stem] = path

    if duplicates:
        examples = []
        for stem, paths in list(duplicates.items())[:5]:
            examples.append(f"{stem}: " + ", ".join(str(path) for path in paths))
        raise RuntimeError(
            f"Duplicate {description} filename stems were found. Output filenames "
            "would collide; make the stems unique before preprocessing.\n"
            + "\n".join(examples)
        )
    return index


def _frequency_product_is_current(
    path: Path,
    expected_state: Optional[str] = None,
    expected_source: Optional[str] = None,
) -> bool:
    if not path.is_file():
        return False
    try:
        with np.load(path, allow_pickle=False) as data:
            if "raw_frequency_features" not in data or "metadata_json" not in data:
                return False
            metadata = json.loads(str(data["metadata_json"].item()))
            if int(metadata.get("version", 0)) != FREQUENCY_PRODUCT_VERSION:
                return False
            if tuple(metadata.get("frequency_channels", ())) != FREQUENCY_CHANNELS:
                return False
            state = metadata.get("normalization", {}).get("state")
            source = str(metadata.get("source", ""))
            state_matches = expected_state is None or state == expected_state
            source_matches = expected_source is None or source == expected_source
            schema_matches = True
            if expected_source == "physics_parameter_spectral_prior":
                ui_controls = metadata.get("ui_controls", {})
                schema_matches = (
                    ui_controls.get("roughness_definition")
                    == "normalized_texture_roughness_index"
                    and "land_roughness_q" in ui_controls
                    and "sea_roughness_q" in ui_controls
                )
            return state_matches and source_matches and schema_matches
    except (OSError, ValueError, KeyError, json.JSONDecodeError):
        return False


def _debug_stage(enabled: bool, stem: str, stage: str) -> None:
    if enabled:
        print(f"[debug] {stem}: {stage}", file=sys.stderr, flush=True)


def main() -> None:
    args = _build_parser().parse_args()
    if args.fit_roughness_profile:
        if not args.roughness_profile_output:
            raise ValueError(
                "--fit_roughness_profile requires --roughness_profile_output"
            )
        profile = fit_roughness_profile(
            args.fit_roughness_profile, args.roughness_profile_output
        )
        print("Training-set roughness profile fitted")
        print(f"  Target files: {profile['sample_files']}")
        for region in ("land", "sea"):
            region_profile = profile["regions"][region]
            if not region_profile.get("available", False):
                print(
                    f"  {region}: analytic fallback "
                    f"({region_profile['sample_count']} usable samples)"
                )
                continue
            q_summary = region_profile["q_summary"]
            print(
                f"  {region}: n={region_profile['sample_count']}, "
                f"q_min={q_summary['minimum']:.2f}, "
                f"q_median={q_summary['median']:.2f}, "
                f"q_max={q_summary['maximum']:.2f}"
            )
        print(f"  Saved to: {Path(args.roughness_profile_output).resolve()}")
        return
    if args.fit_frequency_stats:
        if not args.stats_output:
            raise ValueError("--fit_frequency_stats requires --stats_output")
        stats = fit_frequency_standardization(args.fit_frequency_stats, args.stats_output)
        print("Training-set frequency statistics fitted")
        print(f"  Mean: {stats['mean'].tolist()}")
        print(f"  Std: {stats['std'].tolist()}")
        print(f"  Saved to: {Path(args.stats_output).resolve()}")
        return
    if args.apply_frequency_stats:
        if not args.frequency_prior_dirs:
            raise ValueError(
                "--apply_frequency_stats requires --frequency_prior_dirs for all splits"
            )
        applied = apply_frequency_standardization(
            args.frequency_prior_dirs, args.apply_frequency_stats
        )
        print("Training-set frequency statistics applied")
        print(f"  Updated products: {applied}")
        print(f"  Statistics: {Path(args.apply_frequency_stats).resolve()}")
        return

    missing_generation_args = [
        name
        for name in ("img_dir", "xml_dir", "output_dir")
        if getattr(args, name) is None
    ]
    if missing_generation_args:
        raise ValueError(
            "Generation requires: "
            + ", ".join(f"--{name}" for name in missing_generation_args)
        )
    image_root = Path(args.img_dir)
    xml_root = Path(args.xml_dir)
    output_root = Path(args.output_dir)
    if not image_root.is_dir():
        raise NotADirectoryError(f"Image directory does not exist: {image_root}")
    if not xml_root.is_dir():
        raise NotADirectoryError(f"XML directory does not exist: {xml_root}")
    if args.limit is not None and args.limit <= 0:
        raise ValueError("limit must be positive or omitted")
    if args.opencv_threads < 0:
        raise ValueError("opencv_threads must be non-negative")
    if args.reuse_existing_frequency_target and args.frequency_source != "real":
        raise ValueError(
            "--reuse_existing_frequency_target requires --frequency_source real"
        )
    cv2.setNumThreads(args.opencv_threads)
    if hasattr(cv2, "ocl"):
        cv2.ocl.setUseOpenCL(False)
    if args.split is not None:
        print(
            f"[Notice] --split {args.split} is deprecated and ignored. "
            "This preprocessing stage always generates one complete unsplit corpus."
        )

    normalization_stats = None
    if args.frequency_normalization == "dataset_standard":
        if not args.normalization_stats:
            raise ValueError(
                "--frequency_normalization dataset_standard requires --normalization_stats"
            )
        normalization_stats = load_frequency_standardization(args.normalization_stats)
    elif args.normalization_stats:
        raise ValueError(
            "--normalization_stats requires --frequency_normalization dataset_standard"
        )

    config = SlidingWindowFFTConfig(
        window_size=args.fft_window,
        stride=args.fft_stride,
        low_cut=args.low_cut,
        mid_cut=args.mid_cut,
        direction_half_width_deg=args.direction_half_width,
        coast_width=args.coast_width,
        coast_min_component_area=args.coast_min_component_area,
        normalization=args.frequency_normalization,
    )
    config.validate()
    # Input and target statistics are intentionally independent. Generation
    # always writes raw frequency_input; after the synchronized split, fit its
    # own statistics on frequency_input/train only. The target may optionally
    # use pre-fitted RealSAR statistics through ``config``.
    input_config = SlidingWindowFFTConfig(
        window_size=config.window_size,
        stride=config.stride,
        low_cut=config.low_cut,
        mid_cut=config.mid_cut,
        direction_half_width_deg=config.direction_half_width_deg,
        coast_width=config.coast_width,
        coast_min_component_area=config.coast_min_component_area,
        normalization="none",
        remove_patch_mean=config.remove_patch_mean,
    )
    physical_config = (
        _physical_config_from_args(args)
        if args.prior_model == "physics_spectral"
        else None
    )
    roughness_profile = (
        load_roughness_profile(args.roughness_profile)
        if args.roughness_profile
        else None
    )
    if args.roughness_assignment == "profile" and roughness_profile is None:
        raise ValueError(
            "--roughness_assignment profile requires --roughness_profile"
        )
    if args.prior_model == "legacy" and roughness_profile is not None:
        raise ValueError("--roughness_profile is only valid with physics_spectral")

    # This stage always constructs one complete, unsplit corpus.  A separate
    # random-split program must later move/copy paired products consistently.
    directories: Dict[str, Path] = {
        category: output_root / category
        for category in (
            "visual",
            "param",
            "scattering",
            "mask",
            "spectrum",
            "frequency_prior",
            "frequency_prior_preview",
            "frequency_input",
            "frequency_input_preview",
        )
    }
    for directory in directories.values():
        directory.mkdir(parents=True, exist_ok=True)

    image_extensions = (".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp")
    image_index = _index_unique_files(image_root, image_extensions, "real-SAR image")
    xml_index = _index_unique_files(xml_root, (".xml",), "annotation")
    images = [image_index[stem] for stem in sorted(image_index)]
    if args.limit is not None:
        images = images[: args.limit]
    if not images:
        raise RuntimeError(f"No supported SAR images found in: {image_root}")

    missing_xml = []
    processed = 0
    skipped_complete = 0
    profile_assigned = 0
    profile_fallback = 0
    for image_path in tqdm(images, desc="FSPG-SAR prior generation"):
        stem = image_path.stem
        xml_path = xml_index.get(stem)
        if xml_path is None:
            missing_xml.append(stem)
            continue

        relative_parent = (
            image_path.relative_to(image_root).parent
            if args.preserve_split_layout
            else Path()
        )
        prior_path = directories["scattering"] / relative_parent / f"{stem}.jpg"
        frequency_path = (
            directories["frequency_prior"] / relative_parent / f"{stem}.npz"
        )
        frequency_input_path = (
            directories["frequency_input"] / relative_parent / f"{stem}.npz"
        )
        mask_path = directories["mask"] / relative_parent / f"{stem}.png"
        parameter_path = directories["param"] / relative_parent / f"{stem}.json"
        visual_path = directories["visual"] / relative_parent / f"{stem}.png"
        spectrum_path = directories["spectrum"] / relative_parent / f"{stem}.png"
        preview_path = (
            directories["frequency_prior_preview"]
            / relative_parent
            / f"{stem}.png"
        )
        input_preview_path = (
            directories["frequency_input_preview"]
            / relative_parent
            / f"{stem}.png"
        )
        required_outputs = [
            prior_path,
            frequency_path,
            mask_path,
            parameter_path,
            frequency_input_path,
            input_preview_path,
        ]
        if not args.reuse_existing_frequency_target:
            required_outputs.extend((spectrum_path, preview_path))
        if args.save_spatial_visual:
            required_outputs.append(visual_path)
        expected_norm_state = (
            "train_set_standardized"
            if args.frequency_normalization == "dataset_standard"
            else "raw_unstandardized"
        )
        if (
            not args.overwrite
            and all(path.is_file() for path in required_outputs)
            and _frequency_product_is_current(
                frequency_path,
                None if args.reuse_existing_frequency_target else expected_norm_state,
                "real_sar_relative_db"
                if args.frequency_source == "real"
                else "generated_priorsar_relative_db_ablation",
            )
            and _frequency_product_is_current(
                frequency_input_path,
                "raw_unstandardized",
                "physics_parameter_spectral_prior"
                if args.prior_model == "physics_spectral"
                else "prior_sar_relative_db",
            )
        ):
            skipped_complete += 1
            continue

        _debug_stage(args.debug_stages, stem, f"start ({image_path})")
        _debug_stage(args.debug_stages, stem, "parse XML and rasterize annotations")
        extractor = SARParameterExtractor(
            str(image_path), str(xml_path), land_mask_mode=args.land_mask_mode
        )
        _debug_stage(args.debug_stages, stem, "bilateral filter and relative-dB conversion")
        extractor.preprocess(denoise_sigma=0.6)
        _debug_stage(args.debug_stages, stem, "terrain segmentation")
        extractor.segment_terrain(land_threshold_mode=args.land_threshold_mode)

        _debug_stage(args.debug_stages, stem, "save masks and regional parameters")
        extractor.save_masks(str(mask_path))
        extractor.extract_parameters()
        extractor.save_parameters(str(parameter_path))

        _debug_stage(args.debug_stages, stem, "generate spatial PriorSAR")
        sample_seed = (args.seed + zlib.crc32(stem.encode("utf-8"))) & 0xFFFFFFFF
        if args.prior_model == "physics_spectral":
            sample_physical_config = physical_config
            if args.roughness_assignment == "profile":
                assignment = roughness_profile.get("assignments", {}).get(stem, {})
                if assignment:
                    sample_physical_config = replace(
                        physical_config,
                        land_roughness_q=assignment.get(
                            "land", physical_config.land_roughness_q
                        ),
                        sea_roughness_q=assignment.get(
                            "sea", physical_config.sea_roughness_q
                        ),
                    )
                    sample_physical_config.validate()
                    profile_assigned += 1
                else:
                    profile_fallback += 1
            # Keep the spatial PriorSAR exactly on the established SGP-Lite
            # path. Frequency roughness is an auxiliary condition and must not
            # be rendered as a second layer of texture/speckle in scattering.
            generator = SARImageGenerator(
                str(parameter_path),
                extractor.masks,
                extractor.land_exit,
                extractor.sea_exit,
                extractor.ship_exit,
                image_size=extractor.sar_image.shape,
                ship_azimuths=extractor.ship_azimuths,
                random_seed=sample_seed,
            )
            generated_prior = generator.generate(
                num_ships=4,
                add_extra_speckle=args.add_extra_speckle,
                looks=args.looks,
            )
            spatial_prior_db = pixel_to_log_backscatter(
                generated_prior,
                calibration_factor=extractor.calibration_factor,
                eps=extractor.intensity_epsilon,
            )
            frequency_generator = PhysicalSpectralPriorGenerator(
                str(parameter_path),
                extractor.masks,
                image_size=extractor.sar_image.shape,
                ship_azimuths=extractor.ship_azimuths,
                physical_config=sample_physical_config,
                fft_config=input_config,
                normalization_stats=None,
                roughness_profile=roughness_profile,
                random_seed=sample_seed,
            )
            frequency_input_result = frequency_generator.generate_frequency_input(
                spatial_prior_db
            )
            frequency_generator.save_parameters(str(parameter_path))
        else:
            generator = SARImageGenerator(
                str(parameter_path),
                extractor.masks,
                extractor.land_exit,
                extractor.sea_exit,
                extractor.ship_exit,
                image_size=extractor.sar_image.shape,
                ship_azimuths=extractor.ship_azimuths,
                random_seed=sample_seed,
            )
            generated_prior = generator.generate(
                num_ships=4,
                add_extra_speckle=args.add_extra_speckle,
                looks=args.looks,
            )
            legacy_input_db = pixel_to_log_backscatter(
                generated_prior,
                calibration_factor=extractor.calibration_factor,
                eps=extractor.intensity_epsilon,
            )
            frequency_input_result = extractor.extract_frequency_prior(
                config=input_config,
                source_image=legacy_input_db,
                source_name="prior_sar_relative_db",
                normalization_stats=None,
            )
        _debug_stage(args.debug_stages, stem, "save spatial PriorSAR")
        generator.visualize(str(prior_path))
        save_frequency_prior(frequency_input_path, frequency_input_result)
        _write_image(
            input_preview_path,
            make_frequency_preview(frequency_input_result.prior),
        )
        if args.save_spatial_visual:
            _debug_stage(args.debug_stages, stem, "save optional spatial diagnostic panel")
            extractor.visualize_extraction(generated_prior, str(visual_path))

        if args.frequency_source == "real":
            fft_source = extractor.log_backscatter_db
            source_name = "real_sar_relative_db"
        else:
            fft_source = pixel_to_log_backscatter(
                generated_prior,
                calibration_factor=extractor.calibration_factor,
                eps=extractor.intensity_epsilon,
            )
            source_name = "generated_priorsar_relative_db_ablation"

        reuse_target = (
            args.reuse_existing_frequency_target
            and _frequency_product_is_current(
                frequency_path,
                None,
                "real_sar_relative_db",
            )
        )
        if reuse_target:
            _debug_stage(
                args.debug_stages,
                stem,
                "reuse existing RealSAR frequency target",
            )
            frequency_result = None
        else:
            _debug_stage(args.debug_stages, stem, "sliding-window FFT extraction")
            frequency_result = extractor.extract_frequency_prior(
                config=config,
                source_image=fft_source,
                source_name=source_name,
                normalization_stats=normalization_stats,
            )
            _debug_stage(
                args.debug_stages,
                stem,
                "save frequency prior and spectrum products",
            )
            save_frequency_prior(frequency_path, frequency_result)
            _write_image(spectrum_path, frequency_result.global_spectrum)
            _write_image(preview_path, make_frequency_preview(frequency_result.prior))
        _debug_stage(args.debug_stages, stem, "complete")
        processed += 1

    print("FSPG-SAR prior generation complete")
    print(f"  Real SAR images discovered: {len(images)}")
    print(f"  Processed samples: {processed}")
    print(f"  Already complete and skipped: {skipped_complete}")
    print(f"  Frequency channels: {', '.join(FREQUENCY_CHANNELS)}")
    print(f"  Prior model: {args.prior_model}")
    if args.prior_model == "physics_spectral":
        print(
            "  Roughness: "
            f"land_q={physical_config.land_roughness_q:.2f}, "
            f"sea_q={physical_config.sea_roughness_q:.2f}"
        )
        if args.roughness_assignment == "profile":
            print(
                "  Profile assignments: "
                f"matched={profile_assigned}, fixed fallback={profile_fallback}"
            )
    print(f"  Leakage-free input: {directories['frequency_input'].resolve()}")
    print(f"  RealSAR target: {directories['frequency_prior'].resolve()}")
    print(f"  Output root: {output_root.resolve()}")
    if missing_xml:
        print(f"  Missing XML files: {len(missing_xml)}")
        print("  Missing examples: " + ", ".join(missing_xml[:10]))


if __name__ == "__main__":
    main()
