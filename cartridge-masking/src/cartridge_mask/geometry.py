"""Geometry helpers: circles, polar unwrapping, radial profiles and robust circle fitting."""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import cv2
import numpy as np
from skimage.measure import CircleModel, ransac


@dataclass(frozen=True)
class Circle:
    """A circle in pixel coordinates (x = column, y = row; pixel centres are integers)."""

    cx: float
    cy: float
    r: float

    def as_dict(self, prefix: str) -> dict:
        return {f"{prefix}_cx": round(self.cx, 2), f"{prefix}_cy": round(self.cy, 2), f"{prefix}_r": round(self.r, 2)}


def polar_unwrap(img: np.ndarray, centre: tuple[float, float], r_max: float,
                 n_theta: int = 720, n_r: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Unwrap an image around ``centre`` into polar coordinates.

    Returns:
        values: array of shape (n_theta, n_r); row i is angle 2*pi*i/n_theta,
            column j is radius j * r_max / n_r.
        weights: same shape, 1 where the sample lies inside the source image, else 0.

    ``cv2.WARP_FILL_OUTLIERS`` is required: without it, samples outside the
    source image are left uninitialised (see DEVLOG #5).
    """
    n_r = int(round(r_max)) if n_r is None else int(n_r)
    flags = cv2.WARP_POLAR_LINEAR + cv2.WARP_FILL_OUTLIERS + cv2.INTER_LINEAR
    src = np.ascontiguousarray(img, dtype=np.float32)
    values = cv2.warpPolar(src, (n_r, n_theta), (float(centre[0]), float(centre[1])), float(r_max), flags)
    ones = np.ones(img.shape[:2], np.float32)
    weights = cv2.warpPolar(ones, (n_r, n_theta), (float(centre[0]), float(centre[1])), float(r_max), flags)
    # Bilinear sampling at the border gives fractional weights; treat >= 0.999 as inside.
    weights = (weights >= 0.999).astype(np.float32)
    return values, weights


def radial_profile(img: np.ndarray, centre: tuple[float, float], r_max: float, n_theta: int = 720,
                   statistic: str = "median", min_coverage: float = 0.5
                   ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Angular statistic of ``img`` as a function of radius, using only samples inside the image.

    Returns:
        radii (pixels), profile (NaN where coverage < min_coverage), coverage (fraction of angles inside).
    """
    values, weights = polar_unwrap(img, centre, r_max, n_theta)
    coverage = weights.mean(axis=0)
    masked = np.where(weights > 0, values, np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)  # all-NaN columns
        if statistic == "median":
            profile = np.nanmedian(masked, axis=0)
        elif statistic == "mean":
            profile = np.nanmean(masked, axis=0)
        else:
            raise ValueError(f"unknown statistic {statistic!r}")
    profile[coverage < min_coverage] = np.nan
    radii = np.arange(values.shape[1]) * (r_max / values.shape[1])
    return radii, profile, coverage


def closed_path_dp(cost: np.ndarray, max_step: int, step_penalty: float, n_starts: int = 16
                   ) -> tuple[np.ndarray, float]:
    """Minimum-cost closed path through a polar cost image (rows = angles, columns = radii).

    The path picks one radius per angle; between neighbouring angles the radius may change
    by at most ``max_step`` columns, at ``step_penalty`` per column. The path must close:
    the last radius is within ``max_step`` of the first. Dynamic programming is run from
    the ``n_starts`` cheapest first-row radii.
    Returns (radius index per angle, mean cost per angle).
    """
    n_t, n_r = cost.shape
    best_total, best_path = np.inf, np.zeros(n_t, int)
    shifts = range(-max_step, max_step + 1)
    for start in np.argsort(cost[0])[:n_starts]:
        acc = np.full(n_r, np.inf)
        acc[start] = cost[0, start]
        back = np.zeros((n_t, n_r), np.int16)
        for t in range(1, n_t):
            cand = np.full((len(shifts), n_r), np.inf)
            for j, s in enumerate(shifts):
                if s >= 0:
                    cand[j, s:] = acc[:n_r - s]
                else:
                    cand[j, :s] = acc[-s:]
                cand[j] += step_penalty * abs(s)
            choice = np.argmin(cand, axis=0)
            acc = cand[choice, np.arange(n_r)] + cost[t]
            back[t] = choice - max_step
        closing = np.abs(np.arange(n_r) - start) <= max_step
        total = np.where(closing, acc, np.inf)
        end = int(np.argmin(total))
        if total[end] < best_total:
            path = np.zeros(n_t, int)
            path[-1] = end
            for t in range(n_t - 1, 0, -1):
                path[t - 1] = path[t] - back[t, path[t]]
            best_total, best_path = float(total[end]), path
    return best_path, best_total / n_t


def polar_path_mask(radii: np.ndarray, centre: tuple[float, float], shape: tuple[int, int]) -> np.ndarray:
    """Filled star-shaped polygon from one radius per angle (angle i = 360 * i / len(radii) degrees)."""
    theta = np.radians(np.arange(len(radii)) * 360.0 / len(radii))
    poly = np.stack([centre[0] + radii * np.cos(theta), centre[1] + radii * np.sin(theta)], axis=1)
    mask = np.zeros(shape, np.uint8)
    cv2.fillPoly(mask, [np.round(poly).astype(np.int32)], 1)
    return mask > 0


def mask_radius_profile(mask: np.ndarray, centre: tuple[float, float], r_max: float, n_theta: int = 360
                        ) -> np.ndarray:
    """Outermost radius of ``mask`` along each of ``n_theta`` rays from ``centre`` (1 px radial steps)."""
    flags = cv2.WARP_POLAR_LINEAR + cv2.WARP_FILL_OUTLIERS + cv2.INTER_NEAREST
    polar = cv2.warpPolar(mask.astype(np.uint8), (int(round(r_max)), n_theta),
                          (float(centre[0]), float(centre[1])), float(r_max), flags) > 0
    idx = np.arange(polar.shape[1])
    return np.array([idx[row].max() if row.any() else 0 for row in polar], float)


def fit_circle_ransac(x: np.ndarray, y: np.ndarray, residual_threshold: float,
                      max_trials: int = 1000, seed: int = 0) -> tuple[Circle | None, np.ndarray]:
    """Robust circle fit (scikit-image RANSAC + CircleModel), refined by least squares on the inliers.

    Returns (circle, inlier_mask); circle is None if fewer than 3 points or the fit fails.
    """
    pts = np.column_stack([np.asarray(x, float), np.asarray(y, float)])
    if len(pts) < 3:
        return None, np.zeros(len(pts), bool)
    with warnings.catch_warnings():
        # scikit-image 0.26 calls SciPy functions deprecated in SciPy 1.18; harmless (DEVLOG #7).
        warnings.filterwarnings("ignore", category=DeprecationWarning, message=".*minkowski_distance.*")
        model, inliers = ransac(pts, CircleModel, min_samples=3, residual_threshold=residual_threshold,
                                max_trials=max_trials, rng=seed)
        if model is None or inliers is None or inliers.sum() < 3:
            return None, np.zeros(len(pts), bool)
        refined = CircleModel.from_estimate(pts[inliers])
    model = refined if refined else model
    (cx, cy), r = model.center, model.radius
    return Circle(float(cx), float(cy), float(r)), inliers
