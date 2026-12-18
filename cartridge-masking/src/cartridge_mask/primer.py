"""Coarse primer localisation (centre + radius) for photographs and x3p height maps.

The result is used to crop / rescale every sample to a canonical frame
(see normalize.py). A finer, mask-level boundary is computed later.

Physical priors come from the caliber registry (calibers.py); for 9mm Luger
(Small Pistol primer 4.432 mm, case base 9.93 mm) the cup/case ratio is 0.446.

Photo framings:
    "full_head"      - whole (or nearly whole) case head visible (AFTE photos).
                       Primer edge = darkest ring (primer/pocket gap) near
                       caliber.expected_gap_to_rim_ratio x the visible case-rim
                       radius (0.476 for 9mm).
    "primer_closeup" - primer fills the frame, case rim not visible (NIST BF-S photos).
                       Primer edge = darkest ring just outside the bright primer face,
                       expected at about 1.22 x the face radius (ratio of the SAAMI
                       primer radius 2.216 mm to the measurable primer-face radius
                       ~1.82 mm in the 3D scans of the same cases).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np
from scipy import ndimage

from .calibers import Caliber, get_caliber
from .geometry import Circle, fit_circle_ransac, polar_unwrap, radial_profile
from .io_x3p import X3PSurface

# Primer-cup geometry prior for close-ups (not caliber-specific): primer gap radius /
# bright primer-face radius, from SAAMI radius 2.216 mm / measurable face ~1.82 mm in the
# 3D scans of the same cases (measured afterwards on the photos: 1.25-1.28).
GAP_TO_FACE_RATIO = 1.22
# With a known photo scale the gap must lie within +-5 % of the SAAMI primer radius
# (the pocket's outer edge is ~ +10 %, the inner ring ~ -8 %; DEVLOG #41).
SCALE_TOLERANCE = 0.05
# Below this per-angle support the usual case-rim candidate is treated as unreliable (head cut
# off by the image border) and a larger, partly out-of-frame rim is also tried (DEVLOG #43).
RIM_SUPPORT_CUTOFF = 0.5
# Bright primer-face edge / primer gap radius in NIST photos (Kong 0.84-0.89, Lightstone 0.83).
FACE_TO_GAP_PRIOR = 0.85

# Gap search window and plausibility range, relative to the caliber's expected
# gap/rim ratio (for 9mm: window 0.36-0.58, plausible 0.40-0.52 x rim radius).
GAP_WINDOW = (0.36 / 0.46, 0.58 / 0.46)
GAP_PLAUSIBLE = (0.40 / 0.46, 0.52 / 0.46)
# x3p hull-circle RANSAC threshold relative to the primer radius in px (4.0 px for 9mm at 3.125 um/px).
X3P_RANSAC_THRESHOLD = 4.0 / (2216.0 / 3.125)


@dataclass
class PrimerDetection:
    """Result of coarse primer localisation (all values in source-image pixels)."""

    primer: Circle
    method: str
    confidence: float
    case_rim: Circle | None = None
    face: Circle | None = None
    needs_review: bool = False
    reasons: list[str] = field(default_factory=list)
    diagnostics: dict = field(default_factory=dict)


# --------------------------------------------------------------------------- centre search

@dataclass
class _EdgeSet:
    """Strong-edge pixels of a downscaled image: positions, gradient vectors and magnitudes."""

    xs: np.ndarray
    ys: np.ndarray
    gx: np.ndarray
    gy: np.ndarray
    mag: np.ndarray


def _strong_edges(small: np.ndarray, keep_fraction: float = 0.3) -> _EdgeSet:
    gx = cv2.Sobel(small, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(small, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.hypot(gx, gy)
    ys, xs = np.nonzero(mag > np.quantile(mag, 1 - keep_fraction))
    return _EdgeSet(xs.astype(np.float32), ys.astype(np.float32), gx[ys, xs], gy[ys, xs], mag[ys, xs])


def _radial_alignment(edges: _EdgeSet, centre: tuple[float, float], r_min: float, r_max: float) -> float:
    """Magnitude-weighted mean of cos^2(angle between the gradient and the ray from ``centre``).

    Ring edges concentric with ``centre`` have radial gradients (cos^2 = 1); letters,
    scratches and other clutter have random orientations (mean cos^2 = 0.5) for any
    candidate. So the score peaks at the common centre of the rings (case rim, primer
    gap, firing pin). This is the idea behind the fast radial symmetry transform
    (Loy & Zelinsky, 2003). See DEVLOG #8 for why simpler criteria failed.
    """
    dx = edges.xs - centre[0]
    dy = edges.ys - centre[1]
    d2 = dx * dx + dy * dy
    sel = (d2 >= r_min * r_min) & (d2 <= r_max * r_max)
    if sel.sum() < 50:
        return -np.inf
    dot = edges.gx[sel] * dx[sel] + edges.gy[sel] * dy[sel]
    cos2 = dot * dot / (edges.mag[sel] ** 2 * d2[sel])
    w = edges.mag[sel]
    return float((w * cos2).sum() / w.sum())


def find_symmetry_centre(gray: np.ndarray, search_frac: float = 0.3, work_size: int = 256
                         ) -> tuple[tuple[float, float], float]:
    """Find the common centre of the concentric ring structure (case rim, primer, firing pin).

    Coarse-to-fine grid search (4 px, 1 px, 0.25 px on a 256 px working image) of
    the radial-alignment score over the central ``search_frac`` of the image.
    Returns ((cx, cy) in full-resolution pixels, score in [0, 1]).
    """
    h, w = gray.shape
    f = work_size / min(h, w)
    small = cv2.resize(gray, (max(1, round(w * f)), max(1, round(h * f))), interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (0, 0), 2.0)
    edges = _strong_edges(small)
    sh, sw = small.shape
    r_min, r_max = 0.08 * min(sh, sw), 0.5 * min(sh, sw)

    xs = np.arange(sw / 2 - search_frac * sw, sw / 2 + search_frac * sw + 1e-6, 4.0)
    ys = np.arange(sh / 2 - search_frac * sh, sh / 2 + search_frac * sh + 1e-6, 4.0)
    best, best_score = (sw / 2, sh / 2), -np.inf
    for y in ys:
        for x in xs:
            s = _radial_alignment(edges, (x, y), r_min, r_max)
            if s > best_score:
                best, best_score = (x, y), s
    for step, span in ((1.0, 4.0), (0.25, 1.0)):
        cx0, cy0 = best
        for y in np.arange(cy0 - span, cy0 + span + 1e-6, step):
            for x in np.arange(cx0 - span, cx0 + span + 1e-6, step):
                s = _radial_alignment(edges, (x, y), r_min, r_max)
                if s > best_score:
                    best, best_score = (x, y), s
    # Map back to full resolution (pixel-centre convention).
    return ((best[0] + 0.5) / f - 0.5, (best[1] + 0.5) / f - 0.5), best_score


# --------------------------------------------------------------------------- profile analysis

def _smooth(profile: np.ndarray, sigma: float) -> np.ndarray:
    filled = profile.copy()
    nan = ~np.isfinite(filled)
    if nan.any():
        idx = np.arange(len(filled))
        filled[nan] = np.interp(idx[nan], idx[~nan], filled[~nan]) if (~nan).any() else 0.0
    return ndimage.gaussian_filter1d(filled, sigma)


def _strongest_drop(radii: np.ndarray, prof: np.ndarray, lo: float, hi: float,
                    window: float | None = None) -> float | None:
    """Radius of the strongest bright -> dark step (going outward) within [lo, hi].

    window=None: steepest point of the (already smoothed) profile.
    window=w:    largest difference mean(prof[r-w, r]) - mean(prof[r, r+w]). This
                 wide step detector prefers a sustained change of level (the end of
                 the textured primer face) over short local bumps (DEVLOG #9).
    """
    sel = (radii >= lo) & (radii <= hi)
    if not sel.any():
        return None
    if window is None:
        d = np.gradient(prof, radii)
        cand = np.where(sel & np.isfinite(d))[0]
        return float(radii[cand[np.argmin(d[cand])]]) if len(cand) else None
    step = radii[1] - radii[0]
    k = max(1, int(round(window / step)))
    csum = np.concatenate([[0.0], np.cumsum(np.nan_to_num(prof))])
    best_r, best_v = None, -np.inf
    for i in np.where(sel)[0]:
        if i - k < 0 or i + k > len(prof):
            continue
        inner = (csum[i] - csum[i - k]) / k
        outer = (csum[i + k] - csum[i]) / k
        if inner - outer > best_v:
            best_r, best_v = float(radii[i]), inner - outer
    return best_r


def _darkest_with_prior(radii: np.ndarray, prof: np.ndarray, lo: float, hi: float,
                        expected: float, spread: float, weight: float = 0.3) -> tuple[float | None, float]:
    """Darkest radius in [lo, hi], softly pulled towards ``expected``.

    cost(r) = normalised_intensity(r) + weight * ((r - expected) / spread)^2
    Returns (radius, valley_contrast) where contrast = (window median - valley) / window range.
    """
    sel = (radii >= lo) & (radii <= hi) & np.isfinite(prof)
    if sel.sum() < 3:
        return None, 0.0
    r, p = radii[sel], prof[sel]
    rng = max(float(p.max() - p.min()), 1e-6)
    cost = (p - p.min()) / rng + weight * ((r - expected) / spread) ** 2
    i = int(np.argmin(cost))
    contrast = float((np.median(p) - p[i]) / rng)
    return float(r[i]), contrast


def _refine_ring(gray: np.ndarray, centre: tuple[float, float], r0: float, mode: str,
                 half_width: float = 0.12, n_theta: int = 360) -> tuple[Circle | None, float]:
    """Per-angle ring localisation around radius ``r0`` + RANSAC circle fit.

    mode "valley": darkest point along each ray (primer gap).
    mode "drop":   most negative radial derivative along each ray (case rim, primer face edge).
    Returns (circle, inlier_ratio).
    """
    r_lo, r_hi = (1 - half_width) * r0, (1 + half_width) * r0
    values, weights = polar_unwrap(gray, centre, r_hi * 1.02, n_theta)
    n_r = values.shape[1]
    radii = np.arange(n_r) * (r_hi * 1.02 / n_r)
    sel = (radii >= r_lo) & (radii <= r_hi)
    band, wband, rb = values[:, sel], weights[:, sel], radii[sel]
    band = ndimage.gaussian_filter(band, sigma=(1.0, 1.5))
    xs, ys = [], []
    for i in range(n_theta):
        if wband[i].min() < 1:          # ray leaves the image inside the band
            continue
        if mode == "valley":
            j = int(np.argmin(band[i]))
        else:
            j = int(np.argmin(np.gradient(band[i])))
        if j == 0 or j == len(rb) - 1:  # extremum on the window border: no clear ring on this ray
            continue
        theta = 2 * np.pi * i / n_theta
        xs.append(centre[0] + rb[j] * np.cos(theta))
        ys.append(centre[1] + rb[j] * np.sin(theta))
    if len(xs) < 0.2 * n_theta:
        return None, 0.0
    circle, inliers = fit_circle_ransac(np.array(xs), np.array(ys), residual_threshold=max(2.0, 0.015 * r0))
    if circle is None:
        return None, 0.0
    return circle, float(inliers.sum()) / n_theta


def _odd(size: float) -> int:
    """Nearest odd integer >= 3 (kernel sizes)."""
    k = max(3, int(round(size)))
    return k if k % 2 else k + 1


def _disc_coverage(shape: tuple[int, int], circle: Circle) -> float:
    """Fraction of the circle's disc that lies inside the image."""
    h, w = shape
    n = 200
    yy, xx = np.mgrid[0:n, 0:n]
    px = circle.cx + (xx / (n - 1) * 2 - 1) * circle.r
    py = circle.cy + (yy / (n - 1) * 2 - 1) * circle.r
    inside_disc = (xx / (n - 1) * 2 - 1) ** 2 + (yy / (n - 1) * 2 - 1) ** 2 <= 1
    inside_img = (px >= 0) & (px <= w - 1) & (py >= 0) & (py <= h - 1)
    return float((inside_disc & inside_img).sum() / inside_disc.sum())


# --------------------------------------------------------------------------- photos

def detect_primer_photo(gray: np.ndarray, framing: str = "full_head", caliber: str = "9mm",
                        pixel_um: float | None = None) -> PrimerDetection:
    """Locate the primer (centre + radius of the primer/pocket gap) in a 2D photograph.

    Args:
        gray: float32 gray image in [0, 1].
        framing: "full_head" (case head visible) or "primer_closeup" (primer fills the frame).
        caliber: caliber key or spelling understood by calibers.get_caliber.
    """
    if framing not in ("full_head", "primer_closeup"):
        raise ValueError(f"unknown framing {framing!r}")
    cal = get_caliber(caliber)
    h, w = gray.shape
    m = min(h, w)
    reasons: list[str] = []
    sym_centre, sym_score = find_symmetry_centre(gray)

    # Alternate between (a) finding the gap radius on the radial profile around the
    # current centre and (b) re-fitting the gap ring per angle, which also moves the
    # centre. Stop when the centre is stable. Iterating matters when the symmetry
    # centre is pulled towards an off-centre firing-pin impression (DEVLOG #11).
    c = sym_centre
    primer = case_rim = face = None
    inlier_ratio = contrast = 0.0
    r0 = None
    expected = cal.primer_radius_um / pixel_um if pixel_um else None
    for _ in range(6 if pixel_um else 4):
        r0, contrast, case_rim, face, c = _locate_gap(gray, c, framing, m, cal, pixel_um)
        if r0 is None:
            raise RuntimeError("primer gap not found")
        refined, ratio = _refine_ring(gray, c, r0, mode="valley", half_width=0.10)
        if expected and (refined is None or abs(refined.r - expected) > SCALE_TOLERANCE * expected):
            # Known scale: the wide window jumped to the pocket's outer edge or an inner ring;
            # refine again in a narrow band around the expected radius (DEVLOG #41).
            refined, ratio = _refine_ring(gray, c, expected, mode="valley", half_width=SCALE_TOLERANCE)
        if (refined is None or ratio < 0.35) and framing == "full_head":
            # The start centre can be off by more than the +-10 % window (cut-off head whose
            # rim centre is uncertain, user review #38): one wide pass, then narrow passes,
            # accepted only when the ring is clearly supported (DEVLOG #45).
            wide, _ = _refine_ring(gray, c, r0, mode="valley", half_width=0.25)
            wide_support = 0.0
            for _ in range(4):
                if wide is None:
                    break
                wide, wide_support = _refine_ring(gray, (wide.cx, wide.cy), wide.r, mode="valley",
                                                  half_width=0.08)
            if wide is not None and wide_support >= 0.6 and abs(wide.r - r0) <= 0.25 * r0:
                refined, ratio, r0 = wide, wide_support, wide.r
        if refined is None or ratio < 0.35 or abs(refined.r - r0) > 0.15 * r0:
            primer, inlier_ratio = Circle(c[0], c[1], r0), ratio
            reasons.append(f"ring refinement rejected (inliers {ratio:.2f})")
            break
        moved = float(np.hypot(refined.cx - c[0], refined.cy - c[1]))
        primer, inlier_ratio, c = refined, ratio, (refined.cx, refined.cy)
        if moved < 1.0:
            break

    if expected and framing == "primer_closeup":
        # Known scale: centre on the bright primer face edge, the sharpest circular edge in NIST
        # photos, then take the gap radius around that centre. The symmetry/gap centre alone was
        # pulled 40-100 px by the crater and the headstamp on Kong photos (user review, DEVLOG #44).
        cf, face_fit = c, None
        for _ in range(4):
            f, f_support = _refine_ring(gray, cf, FACE_TO_GAP_PRIOR * expected, mode="drop", half_width=0.12)
            if f is None or f_support < 0.3 or not 0.75 <= f.r / expected <= 0.95:
                break
            moved = float(np.hypot(f.cx - cf[0], f.cy - cf[1]))
            cf, face_fit = (f.cx, f.cy), f
            if moved < 1.0:
                break
        if face_fit is not None:
            gap, gap_support = _refine_ring(gray, cf, expected, mode="valley", half_width=SCALE_TOLERANCE)
            r_gap = gap.r if gap is not None else expected
            primer, face = Circle(cf[0], cf[1], r_gap), face_fit
            inlier_ratio = max(gap_support if gap is not None else 0.0, inlier_ratio)

    # Quality checks -> needs_review.
    if inlier_ratio < 0.35:
        reasons.append(f"low ring support (inliers {inlier_ratio:.2f})")
    if contrast < 0.05:
        reasons.append(f"very weak gap contrast ({contrast:.2f})")
    ratio = None
    if framing == "full_head" and case_rim is None:
        reasons.append("case rim not fitted")
    if case_rim is not None:
        ratio = primer.r / case_rim.r
        lo, hi = (k * cal.expected_gap_to_rim_ratio for k in GAP_PLAUSIBLE)
        if not lo <= ratio <= hi:
            reasons.append(f"primer/rim ratio {ratio:.3f} outside {lo:.2f}-{hi:.2f}")
    if face is not None:
        ratio = primer.r / face.r
        if not 1.10 <= ratio <= 1.40:
            reasons.append(f"primer/face ratio {ratio:.3f} outside 1.10-1.40")
    drift = float(np.hypot(primer.cx - sym_centre[0], primer.cy - sym_centre[1]))
    if drift > 0.2 * primer.r:
        reasons.append(f"ring centre {drift:.0f}px from symmetry centre")
    coverage = _disc_coverage(gray.shape, primer)
    if coverage < 0.98:
        reasons.append(f"primer disc only {coverage:.0%} inside image")
    confidence = float(np.clip(inlier_ratio, 0, 1))

    return PrimerDetection(
        primer=primer,
        method=f"symmetry-centre + {framing} gap valley + RANSAC",
        confidence=round(confidence, 3),
        case_rim=case_rim,
        face=face,
        needs_review=bool(reasons),
        reasons=reasons,
        diagnostics={
            "symmetry_score": round(sym_score, 4),
            "initial_centre": (round(float(sym_centre[0]), 1), round(float(sym_centre[1]), 1)),
            "profile_radius": round(float(r0), 1),
            "gap_contrast": round(contrast, 3),
            "ring_inlier_ratio": round(inlier_ratio, 3),
            "primer_to_rim_ratio": round(primer.r / case_rim.r, 4) if case_rim is not None else None,
            "primer_to_face_ratio": round(primer.r / face.r, 4) if face is not None else None,
            "centre_drift_px": round(drift, 1),
            "primer_disc_coverage": round(coverage, 3),
        },
    )


def _locate_gap(gray: np.ndarray, centre: tuple[float, float], framing: str, m: int, cal: Caliber,
                pixel_um: float | None = None) -> tuple[float | None, float, Circle | None, Circle | None, tuple]:
    """Find the primer-gap radius on the radial profile around ``centre``.

    The case-rim search window (0.36-0.56 of the short image side) describes how
    head-on photos are framed and is caliber-independent; the gap window and prior
    are relative to the caliber's expected gap/rim ratio.
    Returns (gap radius, valley contrast, case-rim circle or None, primer-face circle or None,
    centre the gap radius refers to).
    """
    radii, prof, _ = radial_profile(gray, centre, 0.62 * m, n_theta=720)
    prof_s = _smooth(prof, sigma=0.003 * m)
    case_rim = face = None
    if framing == "full_head":
        # Case-rim candidates: the usual framing (whole head in view, rim at 0.36-0.56 of the short
        # side), plus a larger rim that is partly cut off by the image border (DEVLOG #43); the
        # rim circle is then fitted on the in-frame arcs only.
        rim_candidates = []
        r_rim0 = _strongest_drop(radii, prof_s, 0.36 * m, 0.56 * m)
        normal_support = 0.0
        if r_rim0 is not None:
            rim_candidates.append(r_rim0)
            normal_support = _refine_ring(gray, centre, r_rim0, mode="drop", half_width=0.06)[1]
        radii_w, prof_w, _ = radial_profile(gray, centre, 0.95 * m, n_theta=720, min_coverage=0.2)
        prof_ws = _smooth(prof_w, sigma=0.003 * m)
        # Only when the usual rim is poorly supported (all 23 approved 9mm photos: >= 0.54;
        # cut-off heads: 0.29-0.45) is a larger, partly cut-off rim considered.
        if normal_support < RIM_SUPPORT_CUTOFF:
            r_big = _strongest_drop(radii_w, prof_ws, 0.58 * m, 0.90 * m)
            if r_big is not None:
                rim_candidates.append(r_big)
        if not rim_candidates:
            return None, 0.0, None, None, centre
        # One gap candidate per (rim candidate, primer size the caliber is loaded with: .45 Auto
        # large or small). With several, keep the one whose gap ring has the most per-angle
        # support (DEVLOG #41, #43). With a single candidate the old behaviour is unchanged.
        options = []
        for k, r_rim_c in enumerate(rim_candidates):
            rim_c, _ = _refine_ring(gray, centre, r_rim_c, mode="drop", half_width=0.06)
            r_rim = rim_c.r if rim_c is not None else r_rim_c
            # For a cut-off head the symmetry centre is pulled towards the visible part, so the
            # gap is searched around the centre of the rim fitted on the in-frame arcs (the primer
            # is concentric with the case head).
            c_gap, rr, pp = centre, radii, prof_s
            if k > 0 and rim_c is not None:
                c_gap = (rim_c.cx, rim_c.cy)
                rr, pr, _ = radial_profile(gray, c_gap, 0.62 * m, n_theta=720, min_coverage=0.2)
                pp = _smooth(pr, sigma=0.003 * m)
            for ratio in cal.expected_gap_to_rim_ratios:
                expected = ratio * r_rim
                r_c, contrast_c = _darkest_with_prior(rr, pp, GAP_WINDOW[0] * expected,
                                                      GAP_WINDOW[1] * expected, expected, 0.10 * r_rim)
                if r_c is not None:
                    options.append((r_c, contrast_c, rim_c, c_gap))
        if not options:
            return None, 0.0, None, None, centre
        if len(options) > 1:
            scored = [(o, _refine_ring(gray, o[3], o[0], mode="valley", half_width=0.10)[1]) for o in options]
            best = max(scored, key=lambda t: t[1])[0]
        else:
            best = options[0]
        r0, contrast, case_rim, centre = best
    else:
        r_face0 = _strongest_drop(radii, prof_s, 0.25 * m, 0.42 * m, window=0.04 * m)
        if r_face0 is None:
            return None, 0.0, None, None, centre
        face, _ = _refine_ring(gray, centre, r_face0, mode="drop", half_width=0.06)
        r_face = face.r if face is not None else r_face0
        if pixel_um:
            # Known photo scale: the gap lies at the SAAMI primer radius; search only +-8 % around it.
            # Needed when a wide dark pocket band holds two valleys of similar depth (DEVLOG #41).
            expected = cal.primer_radius_um / pixel_um
            r0, contrast = _darkest_with_prior(radii, prof_s, (1 - SCALE_TOLERANCE) * expected,
                                               (1 + SCALE_TOLERANCE) * expected, expected, 0.04 * expected)
        else:
            r0, contrast = _darkest_with_prior(radii, prof_s, 1.08 * r_face, 1.45 * r_face,
                                               GAP_TO_FACE_RATIO * r_face, 0.10 * r_face)
    return r0, contrast, case_rim, face, centre


# --------------------------------------------------------------------------- x3p

def detect_primer_x3p(surface: X3PSurface, caliber: str = "9mm") -> PrimerDetection:
    """Locate the primer in an x3p height map.

    The primer edge is outside the measurable area (DEVLOG #3), so:
    centre = centre of a circle fitted to the convex hull of the valid primer-face disc;
    radius = physical SAAMI primer radius / pixel size.
    """
    valid = surface.valid_mask
    reasons: list[str] = []
    radius_px = get_caliber(caliber).primer_radius_um / surface.dx_um
    # Morphology sizes relative to the primer radius (31 / 21 px for 9mm at 3.125 um/px).
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (_odd(0.044 * radius_px),) * 2)
    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (_odd(0.030 * radius_px),) * 2)
    disc = cv2.morphologyEx(valid.astype(np.uint8), cv2.MORPH_CLOSE, k_close)
    disc = ndimage.binary_fill_holes(disc).astype(np.uint8)
    disc = cv2.morphologyEx(disc, cv2.MORPH_OPEN, k_open)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(disc, connectivity=8)
    if n < 2:
        raise RuntimeError("no valid region in x3p")
    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    comp = (labels == largest).astype(np.uint8)

    contours, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    hull = cv2.convexHull(max(contours, key=cv2.contourArea))[:, 0, :].astype(float)
    # Densify hull edges so long straight hull segments do not dominate the fit.
    pts = []
    for p, q in zip(hull, np.roll(hull, -1, axis=0)):
        steps = max(1, int(np.hypot(*(q - p)) // 3))
        pts.append(p + (q - p) * np.linspace(0, 1, steps, endpoint=False)[:, None])
    pts = np.vstack(pts)
    face, inliers = fit_circle_ransac(pts[:, 0], pts[:, 1], residual_threshold=X3P_RANSAC_THRESHOLD * radius_px)
    if face is None:
        raise RuntimeError("could not fit the primer-face circle")
    inlier_ratio = float(inliers.mean())

    primer = Circle(face.cx, face.cy, radius_px)
    face_ratio = face.r / radius_px
    if not 0.70 <= face_ratio <= 0.95:
        reasons.append(f"valid-face/primer radius ratio {face_ratio:.3f} outside 0.70-0.95")
    if inlier_ratio < 0.6:
        reasons.append(f"ragged valid boundary (inliers {inlier_ratio:.2f})")
    if abs(surface.dx_um - surface.dy_um) > 1e-6:
        reasons.append("non-square pixels")

    return PrimerDetection(
        primer=primer,
        method="x3p valid-disc hull circle + SAAMI radius",
        confidence=round(float(np.clip(inlier_ratio, 0, 1)), 3),
        face=face,
        needs_review=bool(reasons),
        reasons=reasons,
        diagnostics={
            "face_radius_um": round(face.r * surface.dx_um, 1),
            "face_to_primer_ratio": round(face_ratio, 4),
            "hull_inlier_ratio": round(inlier_ratio, 3),
            "valid_fraction": round(float(valid.mean()), 4),
        },
    )
