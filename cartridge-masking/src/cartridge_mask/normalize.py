"""Bring every sample to one canonical frame: primer centred, primer radius = 400 px, 1280 x 1280 px.

Photos: grayscale, illumination flat-fielded, CLAHE + fixed mean / standard
        deviation, 8-bit. Saturated highlights are kept and marked in a mask.
x3p:    plane-levelled height map (float32 µm, NaN = no data) resampled to the
        canonical frame, plus a hillshade rendering with a fixed light direction.

The source -> canonical affine transform is kept, so masks computed on the
canonical images can be mapped back to the original files.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from .geometry import Circle
from .io_x3p import X3PSurface
from .preprocess import (
    fill_nan_nearest,
    flat_field,
    hillshade_u8,
    level_plane_ransac,
    normalise_contrast,
    saturation_mask,
    to_gray_float,
)
from .primer import PrimerDetection

TARGET_RADIUS_PX = 400
OUTPUT_SIZE_PX = 1280                 # = 1.6 x primer diameter
FLAT_FIELD_SIGMA = 0.6 * TARGET_RADIUS_PX
HILLSHADE_VERT_EXAG = 2.0
PLANE_THRESHOLD_UM = 2.0


@dataclass
class NormalizedSample:
    image_u8: np.ndarray                 # canonical grayscale (photo) or hillshade (x3p)
    valid: np.ndarray                    # True where the pixel comes from source data
    affine: np.ndarray                   # 2x3 matrix, source pixel -> canonical pixel
    scale: float                         # canonical px per source px
    height_um: np.ndarray | None = None  # x3p only: levelled height, NaN = no data
    pixel_um: float | None = None        # x3p only: canonical pixel size in µm
    saturated: np.ndarray | None = None  # photos only: True where the source pixel was saturated
    stats: dict = field(default_factory=dict)


def canonical_affine(primer: Circle, target_radius: float = TARGET_RADIUS_PX,
                     out_size: int = OUTPUT_SIZE_PX) -> tuple[np.ndarray, float]:
    """Affine matrix that maps the primer centre to the canvas centre and its radius to ``target_radius``."""
    s = target_radius / primer.r
    c = (out_size - 1) / 2.0
    m = np.array([[s, 0.0, c - s * primer.cx],
                  [0.0, s, c - s * primer.cy]], dtype=np.float64)
    return m, s


def source_window(affine: np.ndarray, out_size: int = OUTPUT_SIZE_PX) -> tuple[float, float, float, float]:
    """Source-pixel box (x0, y0, x1, y1) that the canonical canvas covers."""
    s, tx, ty = affine[0, 0], affine[0, 2], affine[1, 2]
    return (-tx / s, -ty / s, (out_size - 1 - tx) / s, (out_size - 1 - ty) / s)


def to_source_frame(label: np.ndarray, affine: np.ndarray, source_shape: tuple[int, int]) -> np.ndarray:
    """Map a canonical label map back to the source image (nearest neighbour, outside = 0)."""
    inverse = cv2.invertAffineTransform(affine)
    h, w = source_shape
    return cv2.warpAffine(label, inverse, (w, h), flags=cv2.INTER_NEAREST,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def _warp(img: np.ndarray, affine: np.ndarray, scale: float, out_size: int, interp: int) -> np.ndarray:
    """Resample with anti-aliasing when shrinking (sigma rule as in skimage.transform.rescale)."""
    src = img
    if scale < 1.0:
        sigma = max(0.0, (1.0 / scale - 1.0) / 2.0)
        if sigma > 0:
            src = cv2.GaussianBlur(img, (0, 0), sigma)
    return cv2.warpAffine(src, affine, (out_size, out_size), flags=interp,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def _warp_valid(valid: np.ndarray, affine: np.ndarray, out_size: int) -> np.ndarray:
    """Resample a validity mask (bilinear, then >= 0.5)."""
    v = cv2.warpAffine(valid.astype(np.float32), affine, (out_size, out_size), flags=cv2.INTER_LINEAR,
                       borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return v >= 0.5


def _primer_disc(out_size: int = OUTPUT_SIZE_PX, radius: float = TARGET_RADIUS_PX) -> np.ndarray:
    c = (out_size - 1) / 2.0
    yy, xx = np.mgrid[0:out_size, 0:out_size]
    return (xx - c) ** 2 + (yy - c) ** 2 <= radius ** 2


def normalize_photo(image: np.ndarray, detection: PrimerDetection,
                    out_size: int = OUTPUT_SIZE_PX) -> NormalizedSample:
    """Canonical 8-bit grayscale image of a photograph (see module docstring)."""
    gray = to_gray_float(image)
    affine, s = canonical_affine(detection.primer, out_size=out_size)
    interp = cv2.INTER_CUBIC if s > 1.0 else cv2.INTER_LINEAR
    g = np.clip(_warp(gray, affine, s, out_size, interp), 0, 1)
    valid = _warp_valid(np.ones(gray.shape, bool), affine, out_size)
    saturated = _warp_valid(saturation_mask(gray), affine, out_size) & valid
    g = flat_field(g, valid, sigma=FLAT_FIELD_SIGMA)
    out = normalise_contrast(g, valid)
    disc = _primer_disc(out_size)
    return NormalizedSample(
        image_u8=out, valid=valid, affine=affine, scale=s, saturated=saturated,
        stats={
            "saturated_fraction": round(float(saturated[valid].mean()), 5),
            "output_valid_fraction": round(float(valid.mean()), 4),
            "primer_disc_valid_fraction": round(float(valid[disc].mean()), 4),
        },
    )


def normalize_x3p(surface: X3PSurface, detection: PrimerDetection,
                  out_size: int = OUTPUT_SIZE_PX) -> NormalizedSample:
    """Canonical levelled height map + hillshade of an x3p scan (see module docstring)."""
    valid = surface.valid_mask
    face = detection.face or detection.primer
    yy, xx = np.mgrid[0:surface.shape[0], 0:surface.shape[1]]
    region = valid & ((xx - face.cx) ** 2 + (yy - face.cy) ** 2 <= (0.95 * face.r) ** 2)
    levelled, plane, inlier_frac = level_plane_ransac(surface.height_um, region, threshold_um=PLANE_THRESHOLD_UM)

    affine, s = canonical_affine(detection.primer, out_size=out_size)
    h = _warp(fill_nan_nearest(levelled).astype(np.float32), affine, s, out_size, cv2.INTER_LINEAR)
    v = _warp_valid(valid, affine, out_size)
    h = h.astype(np.float32)
    h[~v] = np.nan
    pixel_um = surface.dx_um / s
    shade = hillshade_u8(h, pixel_um, valid=v, vert_exag=HILLSHADE_VERT_EXAG)
    disc = _primer_disc(out_size)
    return NormalizedSample(
        image_u8=shade, valid=v, affine=affine, scale=s, height_um=h, pixel_um=pixel_um,
        stats={
            "plane_coefficients_um_per_px": [round(c, 6) for c in plane],
            "plane_inlier_fraction": round(inlier_frac, 4),
            "output_valid_fraction": round(float(v.mean()), 4),
            "primer_disc_valid_fraction": round(float(v[disc].mean()), 4),
        },
    )
