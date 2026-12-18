"""Aperture shear: striations at the firing-pin aperture edge, parallel to the shear axis.

Physical model. During unlocking, the case head moves relative to the breech face
along one axis. The protruding firing pin drags along that axis (firing-pin drag),
and the edge of the firing-pin aperture scrapes the primer metal that flowed into
the aperture, leaving parallel striations (aperture shear) on the side opposite the
drag. Both reference figures of the specification show this layout: the green band is
opposite the drag arrow, and its striations are parallel to it.

Detection (DEVLOG #23):
1. Zone: inside the aperture outline, within ZONE_WIDTH x R of the outline, away
   from the impression.
2. Line field on a texture image (3D: hillshade with no-data = 0, where unmeasured
   striation flanks appear as dark streaks; 2D: the normalised photo): Hessian
   eigen-analysis gives line strength and direction per pixel.
3. Evidence for axis phi: line strength x cos^2(line - phi) x sin^2(line - tangent),
   smoothed. The tangent term removes lines that run along the ring (the aperture
   edge itself), which are otherwise the strongest lines.
4. Axis and side: from the detected drag (axis = drag axis, side = opposite the
   drag); without a drag, all axes (5-degree steps) and both sides are searched.
5. Decision: band strength (mean of the top 20% evidence in the side sector) over
   the zone median. Detected if >= MIN_RATIO_DETECT; weak (reported, not drawn) if
   >= MIN_RATIO_WEAK.
6. Mask: evidence components merged into a smooth arc band along the outline.

All sizes are relative to the primer radius R (canonical frame, R = 400 px).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np
from scipy import ndimage

from .normalize import TARGET_RADIUS_PX
from .segment3d import DragResult, _disk

ZONE_WIDTH = 0.15            # x R, measured inwards from the aperture outline
SECTOR_HALF_DEG = 60.0       # side sector half-width around the expected band centre
LINE_SIGMA = 1.5             # px at R = 400: scale of the striations
EVIDENCE_SIGMA = 8.0         # px at R = 400: smoothing of the evidence
MIN_RATIO_DETECT = 4.5       # band strength / zone median needed to draw the band
MIN_RATIO_WEAK = 3.0         # reported as weak evidence below MIN_RATIO_DETECT
MIN_COMPONENT_AREA = 0.002   # x pi R^2
ARC_MERGE_GAP_DEG = 45.0     # evidence pieces closer than this along the ring form one band (DEVLOG #24)
AXIS_STEP_DEG = 5


@dataclass
class ApertureShear:
    """Result of the aperture-shear detection.

    Angles use the display convention: degrees counter-clockwise from +x as the
    image is shown (y up). ``axis_deg`` is a striation direction in [0, 180);
    ``side_deg`` is the position angle of the band centre around the aperture.
    """

    mask: np.ndarray
    detected: bool
    axis_deg: float | None
    axis_source: str               # "drag" (from the detected drag) or "search"
    side_deg: float | None
    evidence_ratio: float
    confidence: float
    evidence: np.ndarray           # evidence map for the chosen axis (diagnostics)
    reasons: list[str] = field(default_factory=list)
    stats: dict = field(default_factory=dict)


def line_field(texture: np.ndarray, sigma: float) -> tuple[np.ndarray, np.ndarray]:
    """Line strength and line direction (radians, array coordinates) from the Hessian.

    Strength = |dominant curvature| - |minor curvature| (high for thin dark or
    bright lines); direction = perpendicular to the dominant curvature direction.
    """
    img = texture.astype(np.float64)
    ixx = ndimage.gaussian_filter(img, sigma, order=(0, 2))
    iyy = ndimage.gaussian_filter(img, sigma, order=(2, 0))
    ixy = ndimage.gaussian_filter(img, sigma, order=(1, 1))
    root = np.sqrt((ixx - iyy) ** 2 + 4 * ixy ** 2)
    l1, l2 = (ixx + iyy + root) / 2, (ixx + iyy - root) / 2
    a1 = 0.5 * np.arctan2(2 * ixy, ixx - iyy)          # eigenvector direction of l1
    l1_dominant = np.abs(l1) >= np.abs(l2)
    direction = np.where(l1_dominant, a1, a1 + np.pi / 2) + np.pi / 2
    strength = np.abs(np.where(l1_dominant, l1, l2)) - np.abs(np.where(l1_dominant, l2, l1))
    return strength.astype(np.float32), direction.astype(np.float32)


PATCH_REACH = 0.10            # x R: the patch may extend this far beyond the aperture outline
PATCH_SIDE_HALF_DEG = 80.0    # the patch stays on the side opposite the drag
PATCH_SEED_FRACTION = 0.60    # patch pixels: evidence >= this x the mean evidence in the detected band
PATCH_STRIP_HALF_WIDTH = 1.4  # x impression radius: half-width of the scraped strip across the axis
PATCH_CLOSE = 6.0            # px at R = 400: closing that joins the striations into one patch


def grow_shear_patch(texture: np.ndarray, aperture: np.ndarray, impression: np.ndarray, band: np.ndarray,
                     axis_image_deg: float, side_image_deg: float,
                     primer_radius_px: float = TARGET_RADIUS_PX, reach: float = None) -> np.ndarray:
    """Grow a detected aperture-shear band into the whole patch of parallel striations (DEVLOG #49).

    ``reach`` (x R) overrides PATCH_REACH: on 3D scans the striated plateau lies well outside the
    aperture outline (Lightstone), on photos a small reach avoids lighting and machining marks.

    The detection (``detect_aperture_shear``) decides *whether* there is aperture shear, on a
    narrow zone along the aperture outline. The user review showed that the green layer should
    cover the whole striated patch, which reaches from the impression to beyond the outline.
    Patch = pixels on the side opposite the drag, inside the aperture outline extended by
    PATCH_REACH x R and outside the impression, whose striation evidence along the shear axis
    is at least PATCH_SEED_FRACTION of the band's mean evidence; closed, hole-filled, and kept
    only where connected to the band.
    """
    R = primer_radius_px
    k = R / TARGET_RADIUS_PX
    h, w = aperture.shape
    reach_px = (PATCH_REACH if reach is None else reach) * R
    zone_full = (cv2.dilate(aperture.astype(np.uint8), _disk(reach_px)) > 0) &~(cv2.dilate(impression.astype(np.uint8), _disk(0.01 * R)) > 0)
    if not band.any() or zone_full.sum() < 100:
        return band
    ys, xs = np.nonzero(zone_full)
    m = int(np.ceil(4 * EVIDENCE_SIGMA * k)) + 2
    y0, y1 = max(ys.min() - m, 0), min(ys.max() + m + 1, h)
    x0, x1 = max(xs.min() - m, 0), min(xs.max() + m + 1, w)
    zone = zone_full[y0:y1, x0:x1]
    cy, cx = ndimage.center_of_mass(impression)
    yy, xx = np.mgrid[y0:y1, x0:x1]
    pos = np.arctan2(yy - cy, xx - cx)
    side = np.radians(side_image_deg)
    zone &= np.cos(pos - side) >= np.cos(np.radians(PATCH_SIDE_HALF_DEG))
    # The aperture edge scrapes a strip as wide as the aperture, i.e. about the impression
    # diameter, along the shear axis: limit the patch to that strip (it otherwise leaks into
    # breech-face machining marks parallel to the axis).
    phi = np.radians(axis_image_deg)
    r_imp = float(np.sqrt(impression.sum() / np.pi))
    perp = np.abs(-(xx - cx) * np.sin(phi) + (yy - cy) * np.cos(phi))
    zone &= perp <= PATCH_STRIP_HALF_WIDTH * r_imp

    strength, direction = line_field(texture[y0:y1, x0:x1], LINE_SIGMA * k)
    zf = zone.astype(np.float32)
    weight = np.maximum(cv2.GaussianBlur(zf, (0, 0), EVIDENCE_SIGMA * k), 1e-6)
    e = cv2.GaussianBlur(strength * np.cos(direction - phi) ** 2 * zf, (0, 0), EVIDENCE_SIGMA * k) / weight
    seed = band[y0:y1, x0:x1] & zone
    if seed.sum() < 20:
        return band
    cand = zone & (e >= PATCH_SEED_FRACTION * float(e[seed].mean()))
    cand = cv2.morphologyEx(cand.astype(np.uint8), cv2.MORPH_CLOSE, _disk(PATCH_CLOSE * k)) > 0
    cand = ndimage.binary_fill_holes(cand) & zone
    cand = cv2.morphologyEx(cand.astype(np.uint8), cv2.MORPH_OPEN, _disk(3 * k)) > 0
    lab, n = ndimage.label(cand | seed)
    keep = np.unique(lab[seed])
    patch = np.isin(lab, keep[keep > 0])
    out = band.copy()
    out[y0:y1, x0:x1] |= patch
    return out


def _wrap(a: np.ndarray | float) -> np.ndarray | float:
    """Wrap angles (radians) to (-pi, pi]."""
    return (np.asarray(a) + np.pi) % (2 * np.pi) - np.pi


def detect_aperture_shear(texture: np.ndarray, aperture: np.ndarray, impression: np.ndarray,
                          drag: DragResult, primer_radius_px: float = TARGET_RADIUS_PX,
                          min_ratio: float = MIN_RATIO_DETECT, weak_ratio: float = MIN_RATIO_WEAK,
                          allow_search: bool = True, zone_outside: float = 0.0,
                          min_component: float = MIN_COMPONENT_AREA) -> ApertureShear:
    """Detect the aperture-shear band (see module docstring).

    ``min_ratio`` / ``weak_ratio`` default to the 3D calibration. ``allow_search=False``
    evaluates the band only when the axis is known from a detected drag (used for photos,
    where the axis search locks onto lighting artefacts, DEVLOG #34). ``zone_outside`` (x R)
    extends the search zone beyond the aperture outline: on photos the striated band often lies
    just outside the detected outline (DEVLOG #39).
    """
    R = primer_radius_px
    k = R / TARGET_RADIUS_PX
    line_sigma, sw = LINE_SIGMA * k, EVIDENCE_SIGMA * k
    h, w = aperture.shape
    reasons: list[str] = []

    din = cv2.distanceTransform(aperture.astype(np.uint8), cv2.DIST_L2, 5)
    near_fp = cv2.dilate(impression.astype(np.uint8), _disk(0.03 * R)) > 0
    zone_full = aperture & (din <= ZONE_WIDTH * R) & ~near_fp
    dout = cv2.distanceTransform((~aperture).astype(np.uint8), cv2.DIST_L2, 5)
    signed = din - dout                       # > 0 inside the aperture outline, < 0 outside
    if zone_outside > 0:
        zone_full |= ~aperture & (dout <= zone_outside * R)
    empty = np.zeros_like(aperture)
    if zone_full.sum() < 100:
        return ApertureShear(empty, False, None, "none", None, 0.0, 0.0, np.zeros((h, w), np.float32),
                             ["no aperture edge zone"])

    # Work on the zone's bounding box (plus a margin for the filters).
    ys, xs = np.nonzero(zone_full)
    m = int(np.ceil(4 * sw)) + 2
    y0, y1 = max(ys.min() - m, 0), min(ys.max() + m + 1, h)
    x0, x1 = max(xs.min() - m, 0), min(xs.max() + m + 1, w)
    zone = zone_full[y0:y1, x0:x1]
    cy, cx = ndimage.center_of_mass(aperture)
    cy, cx = cy - y0, cx - x0

    strength, direction = line_field(texture[y0:y1, x0:x1], line_sigma)
    s_ref = max(float(np.percentile(strength[zone], 90)), 1e-12)
    yy, xx = np.mgrid[0:zone.shape[0], 0:zone.shape[1]]
    pos = np.arctan2(yy - cy, xx - cx)                              # position angle (array coords)
    not_tangential = np.sin(direction - (pos + np.pi / 2)) ** 2
    zf = zone.astype(np.float32)
    zone_weight = np.maximum(cv2.GaussianBlur(zf, (0, 0), sw), 1e-6)
    base = strength * not_tangential * zf

    def evidence(phi: float) -> np.ndarray:
        e = cv2.GaussianBlur(base * np.cos(direction - phi) ** 2, (0, 0), sw)
        return e / zone_weight / s_ref

    def band_strength(e: np.ndarray, side: float) -> tuple[float, np.ndarray]:
        sector = zone & (np.cos(pos - side) >= np.cos(np.radians(SECTOR_HALF_DEG)))
        if sector.sum() < 50:
            return 0.0, sector
        vals = np.sort(e[sector])
        return float(vals[-max(1, len(vals) // 5):].mean()), sector

    if drag.detected:
        phi = np.radians(drag.angle_image_deg % 180)
        side = np.radians(drag.angle_image_deg + 180)
        source = "drag"
        e = evidence(phi)
        strength_band, sector = band_strength(e, side)
    elif not allow_search:
        return ApertureShear(empty, False, None, "none", None, 0.0, 0.0, np.zeros((h, w), np.float32),
                             ["no drag: aperture-shear axis unknown (axis search disabled)"])
    else:
        source = "search"
        best = (-1.0, 0.0, 0.0)
        for deg in range(0, 180, AXIS_STEP_DEG):
            ph = np.radians(deg)
            ev = evidence(ph)
            for sd in (ph, ph + np.pi):
                st, _ = band_strength(ev, sd)
                if st > best[0]:
                    best = (st, ph, sd)
        _, phi, side = best
        e = evidence(phi)
        strength_band, sector = band_strength(e, side)

    zone_median = max(float(np.median(e[zone])), 1e-9)
    ratio = strength_band / zone_median
    detected = ratio >= min_ratio
    if not detected:
        reasons.append(f"{'weak' if ratio >= weak_ratio else 'no'} striation evidence "
                       f"(ratio {ratio:.1f} < {min_ratio}): aperture shear not drawn")

    band = np.zeros_like(zone)
    if detected:
        cand = sector & (e >= max(0.5 * strength_band, 3.0 * zone_median))
        cand = cv2.morphologyEx(cand.astype(np.uint8), cv2.MORPH_OPEN, _disk(3 * k)) > 0
        lab, n = ndimage.label(cand)
        arcs, kept = [], np.zeros_like(cand)
        for i in range(1, n + 1):
            comp = lab == i
            if comp.sum() < min_component * np.pi * R * R:
                continue
            kept |= comp
            rel = _wrap(pos[comp] - side)
            arcs.append([float(rel.min()), float(rel.max())])
        if not arcs:
            detected = False
            reasons.append("striation evidence too scattered: aperture shear not drawn")
        else:
            arcs.sort()
            merged = [arcs[0]]
            for a in arcs[1:]:
                if a[0] - merged[-1][1] <= np.radians(ARC_MERGE_GAP_DEG):
                    merged[-1][1] = max(merged[-1][1], a[1])
                else:
                    merged.append(a)
            d = signed[y0:y1, x0:x1][kept]
            d_lo, d_hi = float(np.percentile(d, 5)) - 2 * k, float(np.percentile(d, 95))
            rel_all = _wrap(pos - side)
            in_arc = np.zeros_like(zone)
            for a0, a1 in merged:
                in_arc |= (rel_all >= a0) & (rel_all <= a1)
            dz = signed[y0:y1, x0:x1]
            band = zone & in_arc & (dz >= d_lo) & (dz <= d_hi)
            band = cv2.morphologyEx(band.astype(np.uint8), cv2.MORPH_CLOSE, _disk(4 * k)) > 0
            band &= zone

    mask = np.zeros_like(aperture)
    mask[y0:y1, x0:x1] = band
    e_full = np.zeros((h, w), np.float32)
    e_full[y0:y1, x0:x1] = e
    extent = float(np.degrees(sum(a1 - a0 for a0, a1 in merged))) if detected and arcs else 0.0
    return ApertureShear(
        mask=mask, detected=bool(detected),
        axis_deg=round(float((-np.degrees(phi)) % 180), 1),
        axis_source=source,
        side_deg=round(float((-np.degrees(side)) % 360), 1),
        evidence_ratio=round(float(ratio), 2),
        confidence=round(float(np.clip((ratio - weak_ratio) / (2 * (min_ratio - weak_ratio)), 0, 1)), 3),
        evidence=e_full, reasons=reasons,
        stats={
            "shear_arc_extent_deg": round(extent, 1),
            "shear_area_to_primer_area": round(float(mask.sum()) / (np.pi * R * R), 4),
        },
    )
