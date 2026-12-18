"""3D segmentation in the canonical frame (primer centred, primer radius R px).

Structures on a fired primer, from the centre outwards (Fadul / Ruger P95 example):
    firing-pin impression  - crater; its steep walls are mostly not measured (NaN),
                             possibly with an elongated drag extension;
    flow-back plateau      - primer metal pushed into the firing-pin aperture, raised
                             tens of micrometres above the breech-face level;
    aperture edge          - steep / unmeasured band where the plateau meets the
                             breech face (aperture shear marks lie here);
    breech-face impression - the remaining primer face, at the levelled height ~0.

All sizes are fractions of the primer radius R, so the same parameters apply to
other firearms and calibers after normalisation (calibers.py, DEVLOG #17).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np
from scipy import ndimage

from .geometry import Circle, fit_circle_ransac
from .normalize import TARGET_RADIUS_PX
from .preprocess import fill_nan_nearest

WALL_SLOPE_DEG = 25.0          # crater walls / aperture edge: steeper than this
FP_SEARCH_RADIUS = 0.65        # x R: the impression lies inside this radius
FP_MAX_CENTRE_OFFSET = 0.35    # x R: the impression centroid lies within this radius
WALL_GROWTH = 0.06             # x R: max growth of the crater into measured steep walls


# --------------------------------------------------------------------------- helpers

def _disk(radius_px: float) -> np.ndarray:
    d = max(1, int(round(radius_px)))
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * d + 1, 2 * d + 1))


def _radius_map(shape: tuple[int, int]) -> np.ndarray:
    h, w = shape
    yy, xx = np.mgrid[0:h, 0:w]
    return np.hypot(xx - (w - 1) / 2, yy - (h - 1) / 2)


def _largest_component(mask: np.ndarray) -> np.ndarray:
    lab, n = ndimage.label(mask)
    if n == 0:
        return mask.copy()
    sizes = ndimage.sum(mask, lab, range(1, n + 1))
    return lab == (1 + int(np.argmax(sizes)))


def _geodesic_grow(seed: np.ndarray, allowed: np.ndarray, steps: int) -> np.ndarray:
    """Grow ``seed`` one pixel per step, only into ``allowed`` pixels, for at most ``steps`` steps."""
    k = np.ones((3, 3), np.uint8)
    grown = seed.copy()
    for _ in range(max(0, steps)):
        new = (cv2.dilate(grown.astype(np.uint8), k) > 0) & (allowed | grown)
        if np.array_equal(new, grown):
            break
        grown = new
    return grown


def slope_deg(height_um: np.ndarray, valid: np.ndarray, pixel_um: float, sigma_px: float = 1.5) -> np.ndarray:
    """Surface slope in degrees (NaN where not measured)."""
    h = cv2.GaussianBlur(fill_nan_nearest(height_um).astype(np.float32), (0, 0), sigma_px)
    gy, gx = np.gradient(h, pixel_um)
    s = np.degrees(np.arctan(np.hypot(gx, gy)))
    s[~valid] = np.nan
    return s


def _contour_circle(mask: np.ndarray, threshold: float) -> Circle | None:
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return None
    pts = max(contours, key=cv2.contourArea)[:, 0, :].astype(float)
    circle, _ = fit_circle_ransac(pts[:, 0], pts[:, 1], residual_threshold=threshold)
    return circle


# --------------------------------------------------------------------------- firing-pin impression

@dataclass
class FiringPinImpression:
    mask: np.ndarray                     # whole impression (crater + extension)
    crater_centre: tuple[float, float]   # centre of the largest inscribed circle
    crater_radius: float                 # radius of the largest inscribed circle (px)
    crater_mask: np.ndarray              # round crater part
    extension_mask: np.ndarray           # elongated part beyond the round crater (drag side)
    reasons: list[str] = field(default_factory=list)
    stats: dict = field(default_factory=dict)


def crater_split(mask: np.ndarray, primer_radius_px: float
                 ) -> tuple[tuple[float, float], float, np.ndarray, np.ndarray, float]:
    """Split an impression mask into the round crater and the extension (drag side).

    The largest inscribed circle gives the crater. Crater and extension share one boundary
    (1.05 x inscribed radius), so they tile the impression without a gap (DEVLOG #19);
    thin slivers from a slightly non-circular crater are removed by an opening, and only
    extension pieces that touch the crater and cover >= 1% of the impression are kept.
    Used by both the 3D and the 2D segmentation.

    Returns ((cx, cy), inscribed radius, crater mask, extension mask, max reach from the centre).
    """
    R = primer_radius_px
    dist = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
    iy, ix = np.unravel_index(int(np.argmax(dist)), dist.shape)
    r_ins = float(dist[iy, ix])
    yy, xx = np.mgrid[0:mask.shape[0], 0:mask.shape[1]]
    d_c = np.hypot(xx - ix, yy - iy)
    crater = mask & (d_c <= 1.05 * r_ins)
    extension = mask & ~crater
    extension = cv2.morphologyEx(extension.astype(np.uint8), cv2.MORPH_OPEN, _disk(0.005 * R)) > 0
    touch = cv2.dilate(crater.astype(np.uint8), _disk(0.2 * r_ins)) > 0
    lab, n = ndimage.label(extension)
    keep = np.zeros_like(extension)
    for i in range(1, n + 1):
        comp = lab == i
        if (comp & touch).any() and comp.sum() >= 0.01 * mask.sum():
            keep |= comp
    max_reach = float(d_c[mask].max()) if mask.any() else 0.0
    return (float(ix), float(iy)), r_ins, crater, keep, max_reach


def segment_firing_pin_3d(height_um: np.ndarray, valid: np.ndarray, pixel_um: float,
                          primer_radius_px: float = TARGET_RADIUS_PX,
                          wall_slope_deg: float = WALL_SLOPE_DEG) -> FiringPinImpression:
    """Segment the firing-pin impression in a canonical height map.

    1. Core = the large no-data blob near the centre: the crater walls are too steep
       to be measured. Thin no-data lines (aperture edge) are removed by an opening.
    2. The core grows into **measured** pixels steeper than ``wall_slope_deg`` (the
       measured parts of the crater wall), by at most WALL_GROWTH x R. Growth must not
       pass through no-data pixels, otherwise it leaks into the unmeasured aperture-edge
       band where that band touches the crater (DEVLOG #21).
    3. Holes are filled and the outline is smoothed.
    4. The largest inscribed circle gives the round crater; the rest of the
       impression is the extension (drag side).
    """
    R = primer_radius_px
    reasons: list[str] = []
    r = _radius_map(valid.shape)
    invalid = ~valid & (r < FP_SEARCH_RADIUS * R)

    k_open = _disk(0.01 * R)
    core = cv2.morphologyEx(invalid.astype(np.uint8), cv2.MORPH_OPEN, k_open) > 0
    lab, n = ndimage.label(core)
    best, best_area = None, 0
    c0 = ((valid.shape[1] - 1) / 2, (valid.shape[0] - 1) / 2)
    for i in range(1, n + 1):
        comp = lab == i
        area = int(comp.sum())
        cy, cx = ndimage.center_of_mass(comp)
        if np.hypot(cx - c0[0], cy - c0[1]) <= FP_MAX_CENTRE_OFFSET * R and area > best_area:
            best, best_area = comp, area
    if best is None:
        raise RuntimeError("no firing-pin impression (no central no-data region) found")
    # Give back the border pixels removed by the opening (without re-attaching thin lines).
    blob = (cv2.dilate(best.astype(np.uint8), k_open) > 0) & invalid

    steep = valid & (np.nan_to_num(slope_deg(height_um, valid, pixel_um), nan=0.0) > wall_slope_deg)
    grown = _geodesic_grow(blob, steep, int(round(WALL_GROWTH * R)))
    mask = ndimage.binary_fill_holes(grown)
    mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, _disk(0.0125 * R)) > 0
    mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, _disk(0.0075 * R)) > 0
    mask = ndimage.binary_fill_holes(_largest_component(mask))

    (ix, iy), r_ins, crater, extension, max_reach = crater_split(mask, R)
    area = int(mask.sum())
    nodata_fraction = float((mask & ~valid).sum() / max(area, 1))
    if nodata_fraction < 0.5:
        reasons.append(f"impression mostly measured ({nodata_fraction:.0%} no-data): check the outline")
    return FiringPinImpression(
        mask=mask, crater_centre=(float(ix), float(iy)), crater_radius=r_ins,
        crater_mask=crater, extension_mask=extension, reasons=reasons,
        stats={
            "fp_area_to_primer_area": round(area / (np.pi * R * R), 4),
            "fp_crater_radius_um": round(r_ins * pixel_um, 1),
            "fp_crater_offset_um": round(float(np.hypot(ix - c0[0], iy - c0[1])) * pixel_um, 1),
            "fp_elongation": round(max_reach / max(r_ins, 1e-6), 3),
            "fp_extension_fraction": round(float(extension.sum()) / max(area, 1), 4),
            "fp_nodata_fraction": round(nodata_fraction, 4),
        },
    )


# --------------------------------------------------------------------------- firing-pin drag

DRAG_MIN_PROMINENCE = 0.12     # x crater radius: outline elongation needed to report a drag
DRAG_WEAK_PROMINENCE = 0.08    # between this and the minimum: reported as an uncertain drag
DRAG_MAX_WIDTH_DEG = 120.0     # a drag tail is a localised elongation, not a general widening


@dataclass
class DragResult:
    """Firing-pin drag estimated from the shape of the impression outline.

    Angles are in degrees, counter-clockwise from +x as the image is displayed
    (0 = right, 90 = up). ``angle_image_deg`` is the same direction in array
    coordinates (y down), used internally.
    """

    detected: bool
    angle_deg: float | None
    angle_image_deg: float | None
    start: tuple[float, float]           # crater centre (arrow start)
    tip: tuple[float, float] | None      # farthest impression point along the drag
    prominence: float                    # (peak - median outline excess) / crater radius
    width_deg: float                     # angular width of the elongation at half prominence
    confidence: float
    reasons: list[str] = field(default_factory=list)


def outline_excess(mask: np.ndarray, centre: tuple[float, float], radius: float, n_bins: int = 360) -> np.ndarray:
    """Per-degree radial extent of the mask outline beyond ``radius``, in units of ``radius``.

    Bin i covers image angle [i, i+1) degrees (array coordinates, y down). Empty bins
    are interpolated circularly; the profile is smoothed with a 5-degree circular box.
    """
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    pts = np.vstack([c[:, 0, :] for c in contours]).astype(float)
    dx, dy = pts[:, 0] - centre[0], pts[:, 1] - centre[1]
    idx = (np.degrees(np.arctan2(dy, dx)) % 360 / 360 * n_bins).astype(int) % n_bins
    prof = np.full(n_bins, -np.inf)
    np.maximum.at(prof, idx, np.hypot(dx, dy))
    ok = np.isfinite(prof)
    k = np.arange(n_bins)
    prof = np.interp(k, k[ok], prof[ok], period=n_bins)
    prof = ndimage.uniform_filter1d(prof, size=5, mode="wrap")
    return prof / radius - 1.0


def analyse_drag(fp: FiringPinImpression, min_prominence: float = DRAG_MIN_PROMINENCE,
                 weak_prominence: float = DRAG_WEAK_PROMINENCE,
                 max_width_deg: float = DRAG_MAX_WIDTH_DEG) -> DragResult:
    """Detect a firing-pin drag as a localised elongation of the impression outline.

    The outline's radial excess over the inscribed crater circle is measured per
    degree. A drag is reported when the peak rises at least ``min_prominence``
    crater radii above the median excess (the outline roughness) and is localised
    (width at half prominence <= ``max_width_deg``); defaults are the 3D values, and photos
    use stricter ones (segment2d, DEVLOG #33). The direction is the weighted
    circular mean over the half-prominence span (DEVLOG #22).
    """
    e = outline_excess(fp.mask, fp.crater_centre, fp.crater_radius)
    n = len(e)
    base = float(np.median(e))
    i0 = int(np.argmax(e))
    prominence = float(e[i0] - base)
    half = base + 0.5 * prominence
    left = right = 0
    while left < n // 2 and e[(i0 - left - 1) % n] > half:
        left += 1
    while right < n // 2 and e[(i0 + right + 1) % n] > half:
        right += 1
    span = np.arange(i0 - left, i0 + right + 1) % n
    width = float(len(span) * 360.0 / n)
    w = np.clip(e[span] - half, 0, None) + 1e-9
    a = np.radians((span + 0.5) * 360.0 / n)
    ang_img = float(np.degrees(np.arctan2((w * np.sin(a)).sum(), (w * np.cos(a)).sum())) % 360)

    # Tip: farthest impression pixel within +-10 degrees of the drag direction.
    ys, xs = np.nonzero(fp.mask)
    cx, cy = fp.crater_centre
    pa = np.degrees(np.arctan2(ys - cy, xs - cx)) % 360
    near = np.abs((pa - ang_img + 180) % 360 - 180) <= 10
    tip = None
    if near.any():
        k = int(np.argmax(np.hypot(xs[near] - cx, ys[near] - cy)))
        tip = (float(xs[near][k]), float(ys[near][k]))

    reasons: list[str] = []
    detected = prominence >= min_prominence and width <= max_width_deg and tip is not None
    if not detected and prominence >= weak_prominence:
        reasons.append(f"weak elongation ({prominence:.2f} r) towards {(-ang_img) % 360:.0f} deg: drag uncertain")
    if prominence >= min_prominence and width > max_width_deg:
        reasons.append(f"elongation too wide ({width:.0f} deg) for a drag tail")
    return DragResult(
        detected=bool(detected),
        angle_deg=round((-ang_img) % 360, 1) if detected else None,
        angle_image_deg=round(ang_img, 1) if detected else None,
        start=(float(cx), float(cy)),
        tip=tip if detected else None,
        prominence=round(prominence, 3),
        width_deg=round(width, 1),
        confidence=round(float(np.clip(prominence / (2 * min_prominence), 0, 1)), 3),
        reasons=reasons,
    )


def split_impression(fp: FiringPinImpression, drag: DragResult) -> tuple[np.ndarray, np.ndarray]:
    """Split the impression geometrically into the round crater part and the elongated drag part.

    Without a detected drag the whole impression is the round part. Which layer each
    part is drawn in is decided in compose.firing_pin_regions (DEVLOG #27).
    Returns (round_part, elongated_part), which are disjoint.
    """
    if not drag.detected:
        return fp.mask.copy(), np.zeros_like(fp.mask)
    cx, cy = fp.crater_centre
    h, w = fp.mask.shape
    yy, xx = np.mgrid[0:h, 0:w]
    outside = np.hypot(xx - cx, yy - cy) > 1.05 * fp.crater_radius
    pa = np.degrees(np.arctan2(yy - cy, xx - cx)) % 360
    window = np.abs((pa - drag.angle_image_deg + 180) % 360 - 180) <= drag.width_deg / 2 + 15
    # The drag groove is at most as wide as the firing pin: keep the part within one crater
    # radius of the drag axis (an impression that leaked along the aperture ring otherwise
    # spills light blue around the ring, user review #105, DEVLOG #48).
    a = np.radians(drag.angle_image_deg)
    strip = np.abs(-(xx - cx) * np.sin(a) + (yy - cy) * np.cos(a)) <= fp.crater_radius
    elongated = fp.mask & outside & window & strip
    elongated = cv2.morphologyEx(elongated.astype(np.uint8), cv2.MORPH_OPEN, _disk(0.03 * fp.crater_radius)) > 0
    if elongated.any():
        elongated = _largest_component(elongated)
    return fp.mask & ~elongated, elongated


# --------------------------------------------------------------------------- aperture region

@dataclass
class ApertureRegion:
    mask: np.ndarray            # inside the firing-pin aperture outline: flow-back plateau + impression + edge band
    plateau_mask: np.ndarray    # raised flow-back plateau (measured pixels)
    edge_circle: Circle | None  # circle fitted to the outline (summary only)
    reasons: list[str] = field(default_factory=list)
    stats: dict = field(default_factory=dict)


def _outline_by_rays(breech_like: np.ndarray, inside_seed: np.ndarray, centre: tuple[float, float],
                     r_max: float, min_run: int, n_theta: int = 720, smooth_deg: float = 15.0
                     ) -> tuple[np.ndarray, float]:
    """Star-shaped outline around ``centre``: on every ray, the start of the first run of
    ``min_run`` consecutive breech-face-like samples outside the seed.

    Returns (filled region mask, fraction of rays that found such a run).
    """
    flags = cv2.WARP_POLAR_LINEAR + cv2.WARP_FILL_OUTLIERS + cv2.INTER_NEAREST
    n_r = int(round(r_max))
    bf = cv2.warpPolar(breech_like.astype(np.uint8), (n_r, n_theta), centre, r_max, flags) > 0
    seed = cv2.warpPolar(inside_seed.astype(np.uint8), (n_r, n_theta), centre, r_max, flags) > 0
    edge = np.full(n_theta, np.nan)
    for i in range(n_theta):
        seed_idx = np.nonzero(seed[i])[0]
        start = int(seed_idx.max()) + 1 if len(seed_idx) else 0
        run = 0
        for j in range(start, n_r):
            run = run + 1 if bf[i, j] else 0
            if run >= min_run:
                edge[i] = j - min_run + 1
                break
    found = float(np.isfinite(edge).mean())
    # Rays without a breech-face run: interpolate from the neighbours (circularly).
    idx = np.arange(n_theta)
    ok = np.isfinite(edge)
    if ok.sum() < 3:
        return inside_seed.copy(), found
    edge = np.interp(idx, idx[ok], edge[ok], period=n_theta)
    k = max(3, int(round(smooth_deg / 360 * n_theta)) | 1)
    edge = ndimage.median_filter(edge, size=k, mode="wrap")
    theta = 2 * np.pi * idx / n_theta
    poly = np.stack([centre[0] + edge * np.cos(theta), centre[1] + edge * np.sin(theta)], axis=1)
    region = np.zeros(breech_like.shape, np.uint8)
    cv2.fillPoly(region, [np.round(poly).astype(np.int32)], 1)
    return region > 0, found


def segment_aperture_3d(height_um: np.ndarray, valid: np.ndarray, fp: FiringPinImpression, pixel_um: float,
                        face_radius_px: float, primer_radius_px: float = TARGET_RADIUS_PX,
                        wall_slope_deg: float = WALL_SLOPE_DEG) -> ApertureRegion:
    """Region inside the firing-pin aperture outline: impression + flow-back plateau + edge band.

    Breech-face reference: level h0 and roughness sigma from the outer quarter of the
    measured primer face (radius ``face_radius_px``). A pixel is "breech-face-like" if it
    is measured, within h0 +/- 3 sigma, and not steep. The outline is star-shaped around
    the crater centre: on each ray it starts where a run of 0.04 R breech-face-like pixels
    begins (DEVLOG #20). The raised flow-back plateau (h > h0 + max(4 sigma, 25% of its
    height)) is reported separately.
    """
    R = primer_radius_px
    reasons: list[str] = []
    r = _radius_map(valid.shape)
    h = height_um

    outer = valid & (r >= 0.75 * face_radius_px) & (r <= 0.97 * face_radius_px) & ~fp.mask
    h0 = float(np.median(h[outer]))
    sigma = float(1.4826 * np.median(np.abs(h[outer] - h0)))
    hz = np.nan_to_num(h, nan=np.inf)
    steep = valid & (np.nan_to_num(slope_deg(h, valid, pixel_um), nan=0.0) > wall_slope_deg)
    breech_like = valid & (np.abs(hz - h0) <= 3.0 * sigma) & ~steep

    region, found = _outline_by_rays(breech_like, fp.mask, fp.crater_centre,
                                     r_max=0.97 * face_radius_px, min_run=int(round(0.04 * R)))
    if found < 0.7:
        reasons.append(f"aperture outline found on only {found:.0%} of rays")
    region = ndimage.binary_fill_holes(region | fp.mask)

    inner = valid & region & ~fp.mask
    peak = float(np.percentile(h[inner], 95)) if inner.any() else h0
    thr = h0 + max(4.0 * sigma, 0.25 * (peak - h0))
    plateau = inner & (hz > thr)
    if plateau.sum() < 0.05 * fp.mask.sum():
        reasons.append("no raised flow-back plateau inside the aperture outline")

    edge = _contour_circle(region, threshold=0.01 * R)
    area = float(region.sum())
    return ApertureRegion(
        mask=region, plateau_mask=plateau, edge_circle=edge, reasons=reasons,
        stats={
            "aperture_rays_found": round(found, 3),
            "breech_face_level_um": round(h0, 2),
            "breech_face_roughness_um": round(sigma, 2),
            "plateau_threshold_um": round(thr, 2),
            "plateau_height_um": round(float(np.median(h[plateau]) - h0), 1) if plateau.any() else 0.0,
            "aperture_equiv_radius_um": round(float(np.sqrt(area / np.pi)) * pixel_um, 1),
            "aperture_circle_radius_um": round(edge.r * pixel_um, 1) if edge else None,
            "aperture_area_to_primer_area": round(area / (np.pi * R * R), 4),
        },
    )
