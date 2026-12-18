"""Pre-processing for 3D height maps and 2D photographs.

3D (x3p): NaN filling, robust plane levelling, hillshade rendering.
2D (photos): specular-highlight suppression, illumination flat-fielding, contrast normalisation.
"""

from __future__ import annotations

import cv2
import numpy as np
from matplotlib.colors import LightSource
from scipy import ndimage

# Hillshade light direction shared by all renderings: from the upper left, 45 degrees elevation.
LIGHT_AZIMUTH_DEG = 315.0
LIGHT_ALTITUDE_DEG = 45.0


# --------------------------------------------------------------------------- 3D

def fill_nan_nearest(values: np.ndarray) -> np.ndarray:
    """Replace NaNs by the value of the nearest valid pixel (used only to allow filtering/resampling)."""
    invalid = ~np.isfinite(values)
    if not invalid.any():
        return values.copy()
    if invalid.all():
        return np.zeros_like(values)
    _, (iy, ix) = ndimage.distance_transform_edt(invalid, return_indices=True)
    return values[iy, ix]


def level_plane_ransac(height_um: np.ndarray, region: np.ndarray, threshold_um: float = 2.0,
                       n_iter: int = 300, n_sample: int = 20000, seed: int = 0
                       ) -> tuple[np.ndarray, tuple[float, float, float], float]:
    """Subtract the dominant plane z = a*x + b*y + c found by RANSAC inside ``region``.

    The dominant plane of a primer scan is the breech-face surface; the firing-pin
    impression (much deeper) and the raised flow-back ring are outliers. This
    follows the idea of cmcR::preProcess_ransacLevel (Zemmels et al., R Journal 2023),
    re-implemented in NumPy.

    Returns:
        levelled height (NaN preserved), plane coefficients (a, b, c), inlier fraction.
    """
    rng = np.random.default_rng(seed)
    ys, xs = np.nonzero(region & np.isfinite(height_um))
    if len(xs) < 3:
        return height_um.copy(), (0.0, 0.0, 0.0), 0.0
    if len(xs) > n_sample:
        pick = rng.choice(len(xs), n_sample, replace=False)
        xs, ys = xs[pick], ys[pick]
    zs = height_um[ys, xs].astype(np.float64)
    design = np.column_stack([xs, ys, np.ones_like(xs)]).astype(np.float64)

    best_inliers, best_count = None, -1
    for _ in range(n_iter):
        idx = rng.choice(len(xs), 3, replace=False)
        try:
            coef = np.linalg.solve(design[idx], zs[idx])
        except np.linalg.LinAlgError:
            continue
        inliers = np.abs(design @ coef - zs) < threshold_um
        count = int(inliers.sum())
        if count > best_count:
            best_count, best_inliers = count, inliers
    coef, *_ = np.linalg.lstsq(design[best_inliers], zs[best_inliers], rcond=None)
    a, b, c = (float(v) for v in coef)
    yy, xx = np.mgrid[0:height_um.shape[0], 0:height_um.shape[1]]
    levelled = height_um - (a * xx + b * yy + c)
    return levelled.astype(np.float32), (a, b, c), best_count / len(xs)


def fill_holes_for_display(height_um: np.ndarray, region: np.ndarray, downsample: int = 2) -> np.ndarray:
    """Fill no-data holes inside ``region`` with a smooth biharmonic surface. DISPLAY ONLY.

    Biharmonic inpainting (scikit-image) continues the slopes at the hole border, so
    an unmeasured crater becomes a smooth bowl that follows the measured wall instead
    of a flat lid. The filled values are not measurements; masks and measurements
    always use the original data (DEVLOG #26). Pixels outside ``region`` stay NaN.
    """
    from skimage.restoration import inpaint_biharmonic

    out = height_um.astype(np.float32).copy()
    holes = region & ~np.isfinite(height_um)
    if not holes.any():
        return out
    ys, xs = np.nonzero(region)
    pad = 4 * downsample
    y0, y1 = max(ys.min() - pad, 0), min(ys.max() + pad + 1, height_um.shape[0])
    x0, x1 = max(xs.min() - pad, 0), min(xs.max() + pad + 1, height_um.shape[1])
    crop = fill_nan_nearest(height_um[y0:y1, x0:x1].astype(np.float64)).astype(np.float32)
    hole_crop = holes[y0:y1, x0:x1]
    h, w = crop.shape
    size = (max(1, w // downsample), max(1, h // downsample))
    small = cv2.resize(crop, size, interpolation=cv2.INTER_AREA)
    # A small pixel is a hole if any of its source pixels is a hole (known values stay measured).
    small_hole = cv2.resize(hole_crop.astype(np.float32), size, interpolation=cv2.INTER_AREA) > 0
    filled_small = inpaint_biharmonic(small, small_hole)
    filled = cv2.resize(filled_small.astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
    out[y0:y1, x0:x1][hole_crop] = filled[hole_crop]
    return out


def hillshade_u8(height_um: np.ndarray, pixel_um: float, valid: np.ndarray | None = None,
                 vert_exag: float = 1.0) -> np.ndarray:
    """Render a shaded-relief image (light from the upper left), uint8.

    The shading is contrast-stretched (0.5th-99.5th percentile of the valid
    pixels) because raw hillshade of a nearly flat primer is almost uniformly
    light (DEVLOG #14). Invalid pixels are set to 0; valid pixels are mapped to
    [16, 255] so that "no data" stays distinguishable from deep shadow.
    """
    filled = fill_nan_nearest(height_um.astype(np.float64))
    shade = LightSource(azdeg=LIGHT_AZIMUTH_DEG, altdeg=LIGHT_ALTITUDE_DEG).hillshade(
        filled, vert_exag=vert_exag, dx=pixel_um, dy=pixel_um)
    ref = shade[valid] if valid is not None and valid.any() else shade.ravel()
    lo, hi = np.percentile(ref, [0.5, 99.5])
    stretched = np.clip((shade - lo) / max(hi - lo, 1e-6), 0, 1)
    out = (16 + stretched * 239).astype(np.uint8)
    if valid is not None:
        out[~valid] = 0
    return out


# --------------------------------------------------------------------------- 2D

def to_gray_float(img: np.ndarray) -> np.ndarray:
    """BGR or gray uint8/uint16 image -> float32 gray in [0, 1]."""
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    scale = 65535.0 if img.dtype == np.uint16 else 255.0
    return img.astype(np.float32) / scale


def saturation_mask(gray: np.ndarray, threshold: float = 0.98) -> np.ndarray:
    """Pixels at or near sensor saturation (specular highlights): they carry no surface information.

    Highlights are marked, not inpainted: inpainting followed by flat-fielding and
    CLAHE produced blotchy, dashed artefacts along highlight arcs (DEVLOG #15).
    """
    return gray >= threshold


def masked_gaussian(img: np.ndarray, valid: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian blur that ignores invalid pixels (normalised convolution)."""
    w = valid.astype(np.float32)
    num = cv2.GaussianBlur(img * w, (0, 0), sigma, borderType=cv2.BORDER_CONSTANT)
    den = cv2.GaussianBlur(w, (0, 0), sigma, borderType=cv2.BORDER_CONSTANT)
    return num / np.maximum(den, 1e-6)


def flat_field(gray: np.ndarray, valid: np.ndarray, sigma: float) -> np.ndarray:
    """Divide by a large-scale background estimate to remove uneven illumination."""
    background = masked_gaussian(gray, valid, sigma)
    out = gray / np.maximum(background, 1e-3)
    out[~valid] = 0
    return out


def normalise_contrast(img: np.ndarray, valid: np.ndarray, clip_limit: float = 2.0,
                       tile_grid: int = 8, target_mean: float = 128.0, target_std: float = 48.0
                       ) -> np.ndarray:
    """Robust stretch -> CLAHE -> fixed mean / standard deviation, all inside ``valid``. Returns uint8."""
    v = img[valid]
    lo, hi = np.percentile(v, [0.5, 99.5]) if v.size else (0.0, 1.0)
    stretched = np.clip((img - lo) / max(hi - lo, 1e-6), 0, 1)
    u8 = (stretched * 255).astype(np.uint8)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile_grid, tile_grid))
    eq = clahe.apply(u8).astype(np.float32)
    m, s = eq[valid].mean(), eq[valid].std()
    out = (eq - m) / max(s, 1e-6) * target_std + target_mean
    out = np.clip(out, 0, 255).astype(np.uint8)
    out[~valid] = 0
    return out
