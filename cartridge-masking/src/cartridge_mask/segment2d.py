"""2D segmentation of normalised photographs (canonical frame: primer centred, radius R px).

Photos carry no height, so the structures are found from brightness and texture:

firing-pin impression - a depression. Under head-on lighting its steep walls look
    darker than the flat primer metal around it, while its bottom may show a bright
    specular highlight. The impression is found as a **dark basin** around the
    impression centre: for a sweep of thresholds t, the dark pixels (<= t) connected to
    the centre are collected, and their **convex hull** is taken (this re-includes a
    highlight that touches the rim). The threshold whose hull boundary shows the
    strongest, most consistent "dark inside / bright outside" rim contrast is chosen;
    among near-best candidates the smallest is preferred, the innermost strong rim
    (DEVLOG #30).
aperture region - the firing-pin aperture area around the impression (flow-back of
    primer metal, aperture edge). The aperture edge is a dark groove ring around the
    impression; it is traced as a closed, smooth minimum-cost path through a polar
    "valley" image (darker than both radial neighbours), outside the impression
    (DEVLOG #32). If no consistent ring exists, the outline falls back to where the
    breech-face texture starts on each ray (same ray method as in 3D, DEVLOG #20).

All sizes are fractions of the primer radius R, so the same parameters apply to other
firearms and calibers after normalisation.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np
from scipy import ndimage

from .geometry import closed_path_dp, fit_circle_ransac, mask_radius_profile, polar_path_mask
from .normalize import TARGET_RADIUS_PX
from .primer import find_symmetry_centre
from .segment3d import ApertureRegion, DragResult, FiringPinImpression, _outline_by_rays, crater_split

# Impression search (fractions of R unless noted)
CENTRE_SEARCH_RADIUS = 0.55    # the impression centre is searched on the inner primer only
BASIN_RADIUS = 0.50            # basins are analysed inside this radius around the impression centre
LEAK_EDGE_FRACTION = 0.20      # a basin covering more of that circle's edge has spread into the surroundings
SEED_RADIUS = 0.30             # dark pixels this close to the impression centre seed the basin
MIN_IMPRESSION_RADIUS = 0.15   # smaller dark spots are not a firing-pin impression
MAX_AREA_FRACTION = 0.80       # of the basin circle's area
THRESHOLD_QUANTILES = (0.03, 0.80)
N_THRESHOLDS = 50
NEAR_BEST = 0.85               # candidates within 85% of the best rim score; the smallest one wins
RIM_OFFSET = 6.0               # px at R = 400: sampling distance across the rim
WEAK_RIM_SCORE = 0.08          # flags: weak or inconsistent rim
WEAK_RIM_FRACTION = 0.75

# Aperture region: dark edge ring (primary method)
RING_MAX_RADIUS = 0.78            # x R, from the crater centre
RING_MIN_GAP = 0.06               # x R, the ring lies at least this far outside the impression outline
RING_MAX_GAP = 0.30               # x R, and at most this far (NIST rings 0.26 R; AFTE 0.12-0.19 R, DEVLOG #38)
RING_VALLEY_HALF_WIDTH = 8.0      # px at R = 400: valley = darker than the pixels this far in and out
RING_N_THETA = 360
RING_MAX_STEP = 3                 # px per degree at R = 400
RING_STEP_PENALTY = 0.05
RING_VALLEY_MIN = 0.02            # gray-level depth that counts as a valley at a path point
RING_MIN_FRACTION = 0.68          # fraction of the path on a valley needed to accept the ring

# Aperture region: texture rays (fallback)
TEXTURE_REF_BAND = (0.70, 0.90)   # breech-face reference annulus (x R, around the canvas centre)
BREECH_LIKE_TEXTURE = 0.70        # texture >= 70% of the reference: breech-face-like
APERTURE_MIN_RUN = 0.05           # x R: run of breech-face-like texture that starts the breech face
APERTURE_MAX_RADIUS = 0.85        # x R
APERTURE_SPOKE_OPENING = 0.04     # x R: opening that removes thin ray spokes (DEVLOG #35)
APERTURE_FALLBACK_MARGIN = 0.10   # x R: without a ring, the region stays this close to the impression

# Drag on photos: hull outlines are noisier than 3D outlines, so only pronounced elongations
# are reported (DEVLOG #33, #35): real drags on the AFTE photos have prominence >= 0.41 r,
# hull artefacts from shadows / highlights stay below 0.30 r.
DRAG_MIN_PROMINENCE_2D = 0.30
DRAG_WEAK_PROMINENCE_2D = 0.15
DRAG_MAX_WIDTH_2D = 90.0

# Aperture shear on photos (DEVLOG #34): drawn only opposite a detected drag (no axis search),
# with an evidence-ratio threshold calibrated on the six NIST photo / 3D pairs (shear in 3D:
# photo ratios 2.95-3.82; no shear in 3D: 2.61-2.80).
SHEAR_MIN_RATIO_2D = 2.7        # lowered from 2.9 after the user review (DEVLOG #39)
SHEAR_WEAK_RATIO_2D = 2.5
SHEAR_AXIS_SEARCH_2D = False
SHEAR_ZONE_OUTSIDE_2D = 0.15      # x R: also search just outside the aperture outline (DEVLOG #39)
SHEAR_MIN_COMPONENT_2D = 0.001    # x pi R^2: photo striation pieces are smaller than in 3D

# Drag on photos, second cue: a narrow, black notch at the impression edge (DEVLOG #37).
# A drag channel is deep and narrow; under the NIST microscope's coaxial light its floor
# is not lit and records as black, while the rest of the crater wall stays grey.
DARK_NOTCH_BAND = (0.60, 1.02)    # x the impression outline radius, along each ray
DARK_NOTCH_MIN_DEPTH = 0.90       # (median - min) / median of the angular darkness profile
DARK_NOTCH_MAX_WIDTH = 60.0       # degrees at half depth
DARK_NOTCH_SMOOTH_DEG = 15

# Orientation prior (DEVLOG #48). AFTE and NIST photograph cases in a standard orientation with
# the drag at 3 o'clock: 71 of 74 strong drags (non-revolver, 9mm and other calibers, photos and
# 3D) lie within +-30 deg of "right". A weaker cue is accepted only in that direction.
DRAG_PRIOR_DEG = 0.0               # display convention: 0 = right
DRAG_PRIOR_TOL_DEG = 30.0
DRAG_PRIOR_MIN_PROMINENCE_2D = 0.15
DARK_NOTCH_PRIOR_MIN_DEPTH = 0.50


@dataclass
class ImpressionCandidate:
    threshold: float
    area: float
    hull: np.ndarray
    rim_contrast: float
    rim_fraction: float
    solidity: float

    @property
    def score(self) -> float:
        return self.rim_contrast * self.rim_fraction


def impression_centre(gray: np.ndarray, primer_radius_px: float = TARGET_RADIUS_PX) -> tuple[float, float]:
    """Radial-symmetry centre of the inner primer (outside CENTRE_SEARCH_RADIUS x R masked)."""
    R = primer_radius_px
    h, w = gray.shape
    c = ((w - 1) / 2.0, (h - 1) / 2.0)
    m = int(round(0.6 * R))
    y0, x0 = int(round(c[1])) - m, int(round(c[0])) - m
    sub = gray[y0:y0 + 2 * m, x0:x0 + 2 * m].astype(np.float32).copy()
    yy, xx = np.mgrid[0:2 * m, 0:2 * m]
    outside = np.hypot(xx - m, yy - m) > CENTRE_SEARCH_RADIUS * R
    sub[outside] = float(np.median(sub[~outside]))
    (cx, cy), _ = find_symmetry_centre(sub, search_frac=0.25)
    return cx + x0, cy + y0


def _sample(img: np.ndarray, pts: np.ndarray) -> np.ndarray:
    return cv2.remap(img, pts[:, 0].astype(np.float32).reshape(-1, 1), pts[:, 1].astype(np.float32).reshape(-1, 1),
                     cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).ravel()


def rim_contrast(hull: np.ndarray, img: np.ndarray, offset: float) -> tuple[float, float]:
    """Outward contrast across a closed polygon: (mean positive contrast, fraction with contrast > 0.03).

    Contrast = brightness at ``offset`` px outside minus brightness ``offset`` px inside,
    measured along the outward normal on a densified polygon.
    """
    pts = hull.astype(float)
    dense = []
    for p, q in zip(pts, np.roll(pts, -1, axis=0)):
        n = max(1, int(np.hypot(*(q - p)) // 2))
        dense.append(p + (q - p) * np.linspace(0, 1, n, endpoint=False)[:, None])
    dense = np.vstack(dense)
    centre = dense.mean(axis=0)
    nx, ny = np.gradient(dense[:, 1]), -np.gradient(dense[:, 0])
    norm = np.hypot(nx, ny) + 1e-9
    nx, ny = nx / norm, ny / norm
    sign = np.sign((dense[:, 0] - centre[0]) * nx + (dense[:, 1] - centre[1]) * ny)
    normal = np.stack([nx * sign, ny * sign], axis=1)
    contrast = _sample(img, dense + offset * normal) - _sample(img, dense - offset * normal)
    return float(np.mean(np.clip(contrast, 0, None))), float(np.mean(contrast > 0.03))


def impression_candidates(gray: np.ndarray, valid: np.ndarray, centre: tuple[float, float],
                          primer_radius_px: float = TARGET_RADIUS_PX) -> list[ImpressionCandidate]:
    """Convex hulls of the dark basin around ``centre`` for a sweep of thresholds (see module docstring)."""
    R = primer_radius_px
    k = R / TARGET_RADIUS_PX
    h, w = gray.shape
    c0 = ((w - 1) / 2.0, (h - 1) / 2.0)
    m = int(round(0.65 * R))
    y0, x0 = int(round(c0[1])) - m, int(round(c0[0])) - m
    sub = gray[y0:y0 + 2 * m, x0:x0 + 2 * m].astype(np.float32)
    smooth = cv2.GaussianBlur(sub, (0, 0), 2.0 * k)
    yy, xx = np.mgrid[0:2 * m, 0:2 * m]
    r_canvas = np.hypot(xx - (c0[0] - x0), yy - (c0[1] - y0))
    r_centre = np.hypot(xx - (centre[0] - x0), yy - (centre[1] - y0))
    inside = (r_canvas < 0.62 * R) & (r_centre < BASIN_RADIUS * R) & valid[y0:y0 + 2 * m, x0:x0 + 2 * m]
    edge_ring = (r_centre >= BASIN_RADIUS * R - 3 * k) & (r_centre < BASIN_RADIUS * R) & (r_canvas < 0.62 * R)
    seed_zone = r_centre <= SEED_RADIUS * R
    centre_zone = r_centre <= 0.03 * R
    cx, cy = int(round(centre[0] - x0)), int(round(centre[1] - y0))
    a_min = np.pi * (MIN_IMPRESSION_RADIUS * R) ** 2
    a_max = MAX_AREA_FRACTION * np.pi * (BASIN_RADIUS * R) ** 2
    open_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

    out: list[ImpressionCandidate] = []
    for t in np.quantile(smooth[inside], np.linspace(*THRESHOLD_QUANTILES, N_THRESHOLDS)):
        dark = (smooth <= t) & inside
        filled = ndimage.binary_fill_holes(dark)
        lab, _ = ndimage.label(filled)
        # Seeds: dark pixels near the centre, or a dark ring that encloses the centre (bright centre).
        ids = np.unique(lab[(dark & seed_zone) | (filled & centre_zone)])
        ids = ids[ids > 0]
        if not len(ids):
            continue
        basin = cv2.morphologyEx((np.isin(lab, ids) & dark).astype(np.uint8), cv2.MORPH_OPEN, open_k) > 0
        if (basin & edge_ring).sum() > LEAK_EDGE_FRACTION * edge_ring.sum():
            break                                    # spread into the surroundings; higher thresholds only grow
        contours, _ = cv2.findContours(basin.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        pieces = [cnt[:, 0, :] for cnt in contours if cv2.contourArea(cnt) > 30]
        if not pieces:
            continue
        hull = cv2.convexHull(np.vstack(pieces))[:, 0, :]
        area = cv2.contourArea(hull)
        if not a_min <= area <= a_max:
            continue
        if cv2.pointPolygonTest(hull.astype(np.float32), (float(cx), float(cy)), False) < 0:
            continue                                 # the impression must contain its centre
        contrast, fraction = rim_contrast(hull, smooth, RIM_OFFSET * k)
        out.append(ImpressionCandidate(float(t), float(area), hull + np.array([x0, y0]), contrast, fraction,
                                       float(basin.sum()) / max(area, 1.0)))
    return out


def segment_firing_pin_2d(gray: np.ndarray, valid: np.ndarray,
                          primer_radius_px: float = TARGET_RADIUS_PX, pixel_um: float | None = None
                          ) -> FiringPinImpression | None:
    """Firing-pin impression in a normalised photo (float gray in [0, 1]); None if no candidate.

    ``pixel_um`` (optional) is used only to report sizes in micrometres.
    """
    R = primer_radius_px
    centre = impression_centre(gray, R)
    candidates = impression_candidates(gray, valid, centre, R)
    if not candidates:
        return None
    best = max(c.score for c in candidates)
    pick = min((c for c in candidates if c.score >= NEAR_BEST * best), key=lambda c: c.area)
    mask = np.zeros(gray.shape, np.uint8)
    cv2.fillPoly(mask, [np.round(pick.hull).astype(np.int32)], 1)
    mask = mask > 0

    (ix, iy), r_ins, crater, extension, max_reach = crater_split(mask, R)
    reasons: list[str] = []
    if pick.score < WEAK_RIM_SCORE or pick.rim_fraction < WEAK_RIM_FRACTION:
        reasons.append(f"weak impression rim (contrast {pick.rim_contrast:.2f}, "
                       f"consistent on {pick.rim_fraction:.0%} of the outline): check the outline")
    c0 = ((gray.shape[1] - 1) / 2.0, (gray.shape[0] - 1) / 2.0)
    px = pixel_um or 0.0
    area = int(mask.sum())
    return FiringPinImpression(
        mask=mask, crater_centre=(ix, iy), crater_radius=r_ins, crater_mask=crater, extension_mask=extension,
        reasons=reasons,
        stats={
            "fp_area_to_primer_area": round(area / (np.pi * R * R), 4),
            "fp_crater_radius_um": round(r_ins * px, 1) if px else None,
            "fp_crater_radius_rel": round(r_ins / R, 4),
            "fp_crater_offset_um": round(float(np.hypot(ix - c0[0], iy - c0[1])) * px, 1) if px else None,
            "fp_elongation": round(max_reach / max(r_ins, 1e-6), 3),
            "fp_extension_fraction": round(float(extension.sum()) / max(area, 1), 4),
            "rim_contrast": round(pick.rim_contrast, 4),
            "rim_fraction": round(pick.rim_fraction, 3),
            "basin_solidity": round(pick.solidity, 3),
            "basin_threshold": round(pick.threshold, 4),
            "n_candidates": len(candidates),
        },
    )


def texture_map(gray: np.ndarray, valid: np.ndarray, ignore: np.ndarray | None = None,
                primer_radius_px: float = TARGET_RADIUS_PX) -> np.ndarray:
    """Local texture (RMS of the high-pass image), relative to the breech-face reference annulus."""
    R = primer_radius_px
    k = R / TARGET_RADIUS_PX
    g = gray.astype(np.float32)
    hp = g - cv2.GaussianBlur(g, (0, 0), 3.0 * k)
    texture = np.sqrt(cv2.GaussianBlur(hp * hp, (0, 0), 5.0 * k))
    h, w = gray.shape
    yy, xx = np.mgrid[0:h, 0:w]
    r = np.hypot(xx - (w - 1) / 2.0, yy - (h - 1) / 2.0)
    ref_zone = valid & (r >= TEXTURE_REF_BAND[0] * R) & (r <= TEXTURE_REF_BAND[1] * R)
    if ignore is not None:
        ref_zone &= ~ignore
    ref = float(np.median(texture[ref_zone])) if ref_zone.any() else float(np.median(texture[valid]))
    return texture / max(ref, 1e-9)


def find_aperture_ring(gray: np.ndarray, valid: np.ndarray, fp: FiringPinImpression,
                       primer_radius_px: float = TARGET_RADIUS_PX) -> tuple[np.ndarray | None, float]:
    """Trace the dark aperture-edge ring around the impression (closed polar DP on a valley image).

    Returns (region inside the ring including the impression, or None if the ring is not
    consistent, fraction of the path lying on a valley).
    """
    R = primer_radius_px
    k = R / TARGET_RADIUS_PX
    centre = fp.crater_centre
    r_max = RING_MAX_RADIUS * R
    n_r = int(round(r_max))
    g = cv2.GaussianBlur(gray.astype(np.float32), (0, 0), 2.0 * k)
    flags = cv2.WARP_POLAR_LINEAR + cv2.WARP_FILL_OUTLIERS + cv2.INTER_LINEAR
    polar = cv2.warpPolar(g, (n_r, RING_N_THETA), (float(centre[0]), float(centre[1])), r_max, flags)
    polar_valid = cv2.warpPolar(valid.astype(np.float32), (n_r, RING_N_THETA),
                                (float(centre[0]), float(centre[1])), r_max, flags) > 0.99
    w = max(1, int(round(RING_VALLEY_HALF_WIDTH * k)))
    inner, outer = np.roll(polar, w, axis=1), np.roll(polar, -w, axis=1)
    valley = np.clip(np.minimum(inner, outer) - polar, 0, None)
    valley[:, :w] = 0
    valley[:, -w:] = 0
    valley[~polar_valid] = 0

    r_imp = mask_radius_profile(fp.mask, centre, r_max, RING_N_THETA)
    r = np.arange(n_r)[None, :]
    allowed = ((r >= r_imp[:, None] + RING_MIN_GAP * R) & (r <= r_imp[:, None] + RING_MAX_GAP * R)
               & (r <= r_max - w))
    if not allowed.any(axis=1).all():
        return None, 0.0
    scale = float(np.percentile(valley[allowed], 99)) + 1e-9
    cost = np.where(allowed, -valley / scale, 5.0)
    path, _ = closed_path_dp(cost, max_step=max(1, int(round(RING_MAX_STEP * k))), step_penalty=RING_STEP_PENALTY)
    fraction = float(np.mean(valley[np.arange(RING_N_THETA), path] > RING_VALLEY_MIN))
    if fraction < RING_MIN_FRACTION:
        return None, fraction
    region = polar_path_mask(path.astype(float), centre, gray.shape) | fp.mask
    return region, fraction


def segment_aperture_2d(gray: np.ndarray, valid: np.ndarray, fp: FiringPinImpression,
                        saturated: np.ndarray | None = None,
                        primer_radius_px: float = TARGET_RADIUS_PX, pixel_um: float | None = None
                        ) -> ApertureRegion:
    """Aperture region around the impression: inside the dark aperture-edge ring, or (fallback)
    inside the first run of breech-face-like texture on each ray."""
    R = primer_radius_px
    reasons: list[str] = []
    region, ring_fraction = find_aperture_ring(gray, valid, fp, R)
    method = "aperture ring"
    found = 1.0
    if region is None:
        method = "texture rays"
        reasons.append(f"no consistent aperture ring (on a valley along {ring_fraction:.0%} of the path): "
                       "aperture outline from texture")
        texture = texture_map(gray, valid, saturated, R)
        breech_like = valid & (texture >= BREECH_LIKE_TEXTURE)
        if saturated is not None:
            breech_like &= ~saturated
        region, found = _outline_by_rays(breech_like, fp.mask, fp.crater_centre,
                                         r_max=APERTURE_MAX_RADIUS * R, min_run=int(round(APERTURE_MIN_RUN * R)))
        if found < 0.7:
            reasons.append(f"aperture outline found on only {found:.0%} of rays")
        # Without a ring the aperture edge is unknown: stay close to the impression, so rays that
        # ran through featureless highlights cannot grow large blocks (DEVLOG #35).
        dm = max(1, int(round(APERTURE_FALLBACK_MARGIN * R)))
        region &= cv2.dilate(fp.mask.astype(np.uint8),
                             cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dm + 1, 2 * dm + 1))) > 0
    h, w = gray.shape
    yy, xx = np.mgrid[0:h, 0:w]
    region &= np.hypot(xx - (w - 1) / 2.0, yy - (h - 1) / 2.0) <= APERTURE_MAX_RADIUS * R
    # Remove thin spokes: rays that ran through featureless highlights (no texture) before
    # meeting the breech face (DEVLOG #35).
    d = max(1, int(round(APERTURE_SPOKE_OPENING * R)))
    region = cv2.morphologyEx(region.astype(np.uint8), cv2.MORPH_OPEN,
                              cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * d + 1, 2 * d + 1))) > 0
    region = ndimage.binary_fill_holes(region | fp.mask)

    contours, _ = cv2.findContours(region.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    edge = None
    if contours:
        pts = max(contours, key=cv2.contourArea)[:, 0, :].astype(float)
        edge, _ = fit_circle_ransac(pts[:, 0], pts[:, 1], residual_threshold=0.01 * R)
    area = float(region.sum())
    px = pixel_um or 0.0
    return ApertureRegion(
        mask=region, plateau_mask=np.zeros_like(region), edge_circle=edge, reasons=reasons,
        stats={
            "aperture_method": method,
            "aperture_ring_fraction": round(ring_fraction, 3),
            "aperture_rays_found": round(found, 3),
            "aperture_equiv_radius_rel": round(float(np.sqrt(area / np.pi)) / R, 4),
            "aperture_equiv_radius_um": round(float(np.sqrt(area / np.pi)) * px, 1) if px else None,
            "aperture_area_to_primer_area": round(area / (np.pi * R * R), 4),
        },
    )


def dark_notch_drag(original_gray: np.ndarray, valid: np.ndarray, fp: FiringPinImpression,
                    r_max: float = 0.75 * TARGET_RADIUS_PX, min_depth: float = DARK_NOTCH_MIN_DEPTH
                    ) -> tuple[DragResult, np.ndarray]:
    """Drag from a narrow black notch at the impression edge (second cue for photos, DEVLOG #37).

    ``original_gray`` is the source photo in the canonical frame (float, not contrast-normalised:
    the normalisation flattens the darkest tones, so the notch is only visible in the original).
    Darkness profile: per degree around the crater centre, the 20th percentile of the
    original brightness between 0.60 and 1.02 x the impression outline radius, smoothed over 15
    degrees. A drag is reported when the darkest point is >= 90% darker than the median and
    narrow (width at half depth <= 60 degrees).
    Returns (drag, elongated part = black notch pixels inside the impression within the notch window).
    """
    centre = fp.crater_centre
    n_r = int(round(r_max))
    g = cv2.GaussianBlur(original_gray.astype(np.float32), (0, 0), 2.0)
    ref = float(np.percentile(g[valid], 99)) if valid.any() else 1.0
    g = g / max(ref, 1e-6)
    flags = cv2.WARP_POLAR_LINEAR + cv2.WARP_FILL_OUTLIERS + cv2.INTER_LINEAR
    polar = cv2.warpPolar(g, (n_r, 360), (float(centre[0]), float(centre[1])), r_max, flags)
    r_out = mask_radius_profile(fp.mask, centre, r_max, 360)
    r = np.arange(n_r)[None, :]
    band = (r >= DARK_NOTCH_BAND[0] * r_out[:, None]) & (r <= DARK_NOTCH_BAND[1] * r_out[:, None])
    prof = np.array([np.percentile(polar[i][band[i]], 20) if band[i].any() else np.nan for i in range(360)])
    if np.isnan(prof).all():
        return DragResult(False, None, None, centre, None, 0.0, 0.0, 0.0), np.zeros_like(fp.mask)
    prof = np.where(np.isnan(prof), np.nanmedian(prof), prof)
    k = DARK_NOTCH_SMOOTH_DEG
    prof = np.convolve(np.r_[prof[-(k // 2):], prof, prof[:k // 2]], np.ones(k) / k, "valid")[:360]
    med = float(np.median(prof))
    i0 = int(np.argmin(prof))
    depth = (med - float(prof[i0])) / max(med, 1e-6)
    half = med - 0.5 * (med - float(prof[i0]))
    left = right = 0
    while left < 180 and prof[(i0 - left - 1) % 360] < half:
        left += 1
    while right < 180 and prof[(i0 + right + 1) % 360] < half:
        right += 1
    width = float(left + right + 1)
    detected = depth >= min_depth and width <= DARK_NOTCH_MAX_WIDTH
    reasons = []
    if not detected and depth >= 0.5 and width <= DARK_NOTCH_MAX_WIDTH:
        reasons.append(f"possible dark notch (depth {depth:.2f}) towards {(-i0) % 360:.0f} deg: drag uncertain")
    if not detected:
        return DragResult(False, None, None, centre, None, round(depth, 3), round(width, 1), 0.0, reasons),             np.zeros_like(fp.mask)

    # Notch pixels: inside the impression, within the notch window, darker than half the profile median.
    span = np.arange(i0 - left, i0 + right + 1) % 360
    ang_img = float(np.degrees(np.arctan2(np.sin(np.radians(span + 0.5)).sum(),
                                          np.cos(np.radians(span + 0.5)).sum())) % 360)
    h, w = fp.mask.shape
    yy, xx = np.mgrid[0:h, 0:w]
    pa = np.degrees(np.arctan2(yy - centre[1], xx - centre[0])) % 360
    window = np.abs((pa - ang_img + 180) % 360 - 180) <= width / 2 + 5
    dark = g <= 0.5 * med
    notch = fp.mask & window & dark & (np.hypot(xx - centre[0], yy - centre[1]) >= 0.5 * fp.crater_radius)
    notch = cv2.morphologyEx(notch.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)) > 0
    if notch.any():
        lab, n = ndimage.label(notch)
        sizes = ndimage.sum(notch, lab, range(1, n + 1))
        notch = lab == 1 + int(np.argmax(sizes))
    ys, xs = np.nonzero(fp.mask & window)
    tip = None
    if len(xs):
        kmax = int(np.argmax(np.hypot(xs - centre[0], ys - centre[1])))
        tip = (float(xs[kmax]), float(ys[kmax]))
    drag = DragResult(True, round((-ang_img) % 360, 1), round(ang_img, 1), centre, tip, round(depth, 3),
                      round(width, 1), round(float(np.clip(depth, 0, 1)), 3), [])
    return drag, notch


TAIL_DARK_FRACTION = 0.60     # tail pixels: original brightness <= this x the aperture-zone median
TAIL_WINDOW_MARGIN_DEG = 15.0 # added to half the drag width on each side
TAIL_MAX_REACH = 0.30         # x R beyond the crater radius


FACE_REF_BAND = (0.15, 0.40)  # x R beyond the crater edge: primer-face annulus used as brightness reference


def face_reference(g: np.ndarray, fp: FiringPinImpression, primer_radius_px: float) -> float | None:
    """Median brightness of the primer face around the crater (reference for "dark", DEVLOG #50).

    The annulus right at the crater edge is often itself a dark ring (aperture edge), against
    which a dark tail does not stand out; the primer face further out is the bright reference.
    """
    R = primer_radius_px
    h, w = g.shape
    yy, xx = np.mgrid[0:h, 0:w]
    d = np.hypot(xx - fp.crater_centre[0], yy - fp.crater_centre[1])
    band = ((d >= fp.crater_radius + FACE_REF_BAND[0] * R) & (d <= fp.crater_radius + FACE_REF_BAND[1] * R)
            & (np.hypot(xx - (w - 1) / 2.0, yy - (h - 1) / 2.0) <= 0.95 * R))
    return float(np.median(g[band])) if band.sum() >= 100 else None


def extend_drag_tail(original_gray: np.ndarray, aperture: np.ndarray, fp: FiringPinImpression,
                     drag: DragResult, elongated: np.ndarray,
                     primer_radius_px: float = TARGET_RADIUS_PX, inner_frac: float = 1.05) -> np.ndarray:
    """Grow the light-blue drag part over the whole dark drag tail (user review, DEVLOG #48).

    The drag tail is the dark groove the firing pin leaves while the case moves; on photos it is
    darker than its surroundings and can reach beyond the impression outline. Tail = pixels in the
    drag window, beyond the crater, inside the aperture region (or the impression), within
    TAIL_MAX_REACH x R of the crater edge and darker than TAIL_DARK_FRACTION x the median of the
    aperture zone, connected to the crater edge or to the outline-based elongated part.
    """
    if not drag.detected:
        return elongated
    R = primer_radius_px
    cx, cy = fp.crater_centre
    h, w = fp.mask.shape
    yy, xx = np.mgrid[0:h, 0:w]
    d = np.hypot(xx - cx, yy - cy)
    pa = np.degrees(np.arctan2(yy - cy, xx - cx)) % 360
    window = np.abs((pa - drag.angle_image_deg + 180) % 360 - 180) <= drag.width_deg / 2 + TAIL_WINDOW_MARGIN_DEG
    g = cv2.GaussianBlur(original_gray.astype(np.float32), (0, 0), 2.0)
    ref = face_reference(g, fp, R)
    if ref is None:
        return elongated
    dark = g <= TAIL_DARK_FRACTION * ref
    in_primer = np.hypot(xx - (w - 1) / 2.0, yy - (h - 1) / 2.0) <= 0.95 * R
    # inner_frac < 1: with a round-fit crater the tail starts inside the circle as a dark wedge at
    # the crater edge (#26, #30, #31, DEVLOG #50).
    cand = (window & in_primer & dark & (d > inner_frac * fp.crater_radius)
            & (d <= fp.crater_radius + TAIL_MAX_REACH * R))
    cand = cv2.morphologyEx(cand.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)) > 0
    touch = (d <= 1.12 * fp.crater_radius) | (cv2.dilate(elongated.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)
    lab, n = ndimage.label(cand)
    keep = np.unique(lab[cand & touch])
    tail = np.isin(lab, keep[keep > 0])
    out = elongated | tail
    out = cv2.morphologyEx(out.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8)) > 0
    # Keep the original drag part as it was (a black notch can reach inside the crater radius).
    return (ndimage.binary_fill_holes(out) & (d > inner_frac * fp.crater_radius) & window) | elongated


ROUND_ENLARGE_MIN_RATIO = 1.15   # round crater must be this much larger than the basin crater
ROUND_ENLARGE_MIN_CONTRAST = 0.04  # outside-minus-inside brightness across the round crater edge
ROUND_ENLARGE_MIN_INSIDE = 0.80  # fraction of the basin impression inside the (5% enlarged) round crater
ROUND_ENLARGE_MAX_RADIUS = 0.55  # x R: larger circles were the primer-cup edge (#38 Kriss Vector: 0.58;
                                 # accepted enlargements 0.25-0.51)


def round_edge_contrast(gray: np.ndarray, centre: tuple[float, float], r: float) -> float:
    """Mean brightness just outside minus just inside a circle (smoothed gray)."""
    s = cv2.GaussianBlur(gray.astype(np.float32), (0, 0), 2.0)
    h, w = gray.shape
    yy, xx = np.mgrid[0:h, 0:w]
    d = np.hypot(xx - centre[0], yy - centre[1])
    inner = (d >= 0.85 * r) & (d <= 0.97 * r)
    outer = (d >= 1.03 * r) & (d <= 1.15 * r)
    if not inner.any() or not outer.any():
        return 0.0
    return float(s[outer].mean() - s[inner].mean())


def enlarge_with_round_crater(gray: np.ndarray, valid: np.ndarray, fp: FiringPinImpression,
                              primer_radius_px: float = TARGET_RADIUS_PX, pixel_um: float | None = None
                              ) -> tuple[FiringPinImpression, dict]:
    """Use the round crater edge when the basin stopped inside a large dark crater (DEVLOG #50).

    On many .45 / .40 photos the crater is a large dark disc with a bright ring inside it; the
    threshold sweep stops at the inner ring (the next threshold leaks along the drag tail). When
    the round fit of ``round_impression_2d`` is >= 1.15 x the basin crater radius, is dark inside
    and bright outside, and contains the basin, the impression becomes basin + round disc and
    the round disc is the crater (purple). Otherwise the basin result is kept.
    """
    info = {"round_used": False}
    rf = round_impression_2d(gray, valid, primer_radius_px, pixel_um)
    if rf is None:
        return fp, info
    contrast = round_edge_contrast(gray, rf.crater_centre, rf.crater_radius)
    h, w = gray.shape
    yy, xx = np.mgrid[0:h, 0:w]
    d = np.hypot(xx - rf.crater_centre[0], yy - rf.crater_centre[1])
    inside = float((fp.mask & (d <= 1.05 * rf.crater_radius)).sum()) / max(int(fp.mask.sum()), 1)
    ratio = rf.crater_radius / max(fp.crater_radius, 1e-6)
    info.update(round_radius_rel=round(rf.crater_radius / primer_radius_px, 3), round_ratio=round(ratio, 2),
                round_contrast=round(contrast, 3), round_inside=round(inside, 2))
    if (ratio < ROUND_ENLARGE_MIN_RATIO or contrast < ROUND_ENLARGE_MIN_CONTRAST or inside < ROUND_ENLARGE_MIN_INSIDE
            or rf.crater_radius > ROUND_ENLARGE_MAX_RADIUS * primer_radius_px):
        return fp, info
    disc = d <= rf.crater_radius
    mask = (fp.mask | disc) & valid
    extension = mask & (d > 1.05 * rf.crater_radius)
    extension = cv2.morphologyEx(extension.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)) > 0
    info["round_used"] = True
    stats = dict(fp.stats)
    R = primer_radius_px
    stats.update(fp_area_to_primer_area=round(float(mask.sum()) / (np.pi * R * R), 4),
                 fp_crater_radius_rel=round(rf.crater_radius / R, 4),
                 fp_crater_radius_um=round(rf.crater_radius * pixel_um, 1) if pixel_um else None,
                 method="basin + round crater edge")
    return FiringPinImpression(mask=mask, crater_centre=rf.crater_centre, crater_radius=rf.crater_radius,
                               crater_mask=mask & ~extension, extension_mask=extension,
                               reasons=list(fp.reasons), stats=stats), info


TAIL_CUE_BAND = 0.45          # x R beyond the crater edge: how far a dark tail is followed
TAIL_CUE_MIN_PROMINENCE = 0.12  # x crater radius: tail run beyond the median run (accepted near 3 o'clock only)


def dark_tail_drag(original_gray: np.ndarray, valid: np.ndarray, fp: FiringPinImpression,
                   primer_radius_px: float = TARGET_RADIUS_PX) -> DragResult:
    """Drag from a dark tail running outwards from the crater edge (third cue, DEVLOG #50).

    Per degree, the length of the dark run that starts at the crater edge (original photo,
    darker than TAIL_DARK_FRACTION x the median of the annulus just outside the crater) is
    measured. Drag = the angle where this run is longest, if it exceeds the median run by
    TAIL_CUE_MIN_PROMINENCE x the crater radius. The caller accepts it only near 3 o'clock.
    """
    R = primer_radius_px
    cx, cy = fp.crater_centre
    r0 = fp.crater_radius
    r_max = r0 + TAIL_CUE_BAND * R
    n_r = int(round(r_max))
    g = cv2.GaussianBlur(original_gray.astype(np.float32), (0, 0), 2.0)
    flags = cv2.WARP_POLAR_LINEAR + cv2.WARP_FILL_OUTLIERS + cv2.INTER_LINEAR
    polar = cv2.warpPolar(g, (n_r, 360), (float(cx), float(cy)), r_max, flags)
    pv = cv2.warpPolar(valid.astype(np.float32), (n_r, 360), (float(cx), float(cy)), r_max, flags) > 0.99
    ref = face_reference(g, fp, R)
    if ref is None:
        return DragResult(False, None, None, (cx, cy), None, 0.0, 0.0, 0.0)
    dark = (polar <= TAIL_DARK_FRACTION * ref) & pv
    start = int(round(0.97 * r0))
    run = np.zeros(360)
    for a in range(360):
        row = dark[a, start:]
        stop = np.argmin(row) if not row.all() else len(row)
        run[a] = stop
    k = 9
    run_s = np.convolve(np.r_[run[-(k // 2):], run, run[:k // 2]], np.ones(k) / k, "valid")[:360]
    a_img = int(np.argmax(run_s))
    prom = (float(run_s[a_img]) - float(np.median(run_s))) / max(r0, 1e-6)
    half = np.median(run_s) + 0.5 * (run_s[a_img] - np.median(run_s))
    left = right = 0
    while left < 90 and run_s[(a_img - left - 1) % 360] >= half:
        left += 1
    while right < 90 and run_s[(a_img + right + 1) % 360] >= half:
        right += 1
    width = float(left + right + 1)
    detected = prom >= TAIL_CUE_MIN_PROMINENCE and width <= DRAG_MAX_WIDTH_2D
    if not detected:
        return DragResult(False, None, None, (cx, cy), None, round(prom, 3), width, 0.0)
    ang_img = float(a_img + 0.5 + (right - left) / 2.0) % 360
    reach = r0 + float(run_s[a_img])
    tip = (cx + reach * np.cos(np.radians(ang_img)), cy + reach * np.sin(np.radians(ang_img)))
    return DragResult(True, round((-ang_img) % 360, 1), round(ang_img, 1), (cx, cy), tip, round(prom, 3),
                      width, round(float(np.clip(prom, 0, 1)), 3), [])


ROUND_CRATER_SEARCH = (0.20, 0.65)   # x R: radius range of a round (revolver) crater edge


def round_impression_2d(gray: np.ndarray, valid: np.ndarray,
                        primer_radius_px: float = TARGET_RADIUS_PX, pixel_um: float | None = None
                        ) -> FiringPinImpression | None:
    """Round firing-pin impression (revolver, hemispherical firing pin) as a fitted circle.

    The crater is a dark disc. Its edge is the strongest dark-to-bright step on the mean
    radial profile around the impression centre; that radius is then refined per angle and
    fitted with RANSAC (centre updated, up to 4 passes). Used for revolvers, where the
    threshold sweep of ``segment_firing_pin_2d`` failed on ring-light photos (Kong, DEVLOG #47).
    """
    from .geometry import radial_profile
    from .primer import _refine_ring

    R = primer_radius_px
    s = cv2.GaussianBlur(gray.astype(np.float32), (0, 0), 3.0 * R / TARGET_RADIUS_PX)
    c = impression_centre(gray, R)
    radii, prof, _ = radial_profile(s, c, 0.7 * R, n_theta=360)
    sel = (radii > ROUND_CRATER_SEARCH[0] * R) & (radii < ROUND_CRATER_SEARCH[1] * R)
    if not sel.any():
        return None
    grad = np.gradient(cv2.GaussianBlur(prof.reshape(1, -1).astype(np.float32), (0, 0), 4).ravel())
    r0 = float(radii[sel][int(np.argmax(grad[sel]))])
    circle, support = None, 0.0
    for _ in range(4):
        fit, sup = _refine_ring(1.0 - s, c, r0, mode="drop", half_width=0.2)
        if fit is None:
            break
        circle, support, c, r0 = fit, sup, (fit.cx, fit.cy), fit.r
    if circle is None:
        return None
    h, w = gray.shape
    yy, xx = np.mgrid[0:h, 0:w]
    mask = (np.hypot(xx - circle.cx, yy - circle.cy) <= circle.r) & valid
    reasons = [] if support >= 0.35 else [f"weak round crater edge (support {support:.2f}): check the outline"]
    c0 = ((w - 1) / 2.0, (h - 1) / 2.0)
    px = pixel_um or 0.0
    return FiringPinImpression(
        mask=mask, crater_centre=(circle.cx, circle.cy), crater_radius=circle.r, crater_mask=mask.copy(),
        extension_mask=np.zeros_like(mask), reasons=reasons,
        stats={
            "fp_area_to_primer_area": round(float(mask.sum()) / (np.pi * R * R), 4),
            "fp_crater_radius_um": round(circle.r * px, 1) if px else None,
            "fp_crater_radius_rel": round(circle.r / R, 4),
            "fp_crater_offset_um": round(float(np.hypot(circle.cx - c0[0], circle.cy - c0[1])) * px, 1) if px else None,
            "fp_elongation": 1.0, "fp_extension_fraction": 0.0,
            "rim_contrast": None, "rim_fraction": round(support, 3),
            "method": "round crater (revolver)",
        },
    )
