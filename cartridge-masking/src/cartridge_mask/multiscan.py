"""Multi-scan fusion: one cartridge case, several scans (BF-S photo, BF-R photo, 3D x3p).

Every scan is first masked on its own (M2 / M3) in its canonical frame (primer centred,
primer radius R). The canonical frames already agree in position and scale, but the
scans come from different instruments, so a small rotation and a residual shift remain.

1. Registration: each scan is aligned to a reference scan (the 3D scan if the case has
   one, otherwise BF-S) with a rigid transform (rotation about the canvas centre + shift).
   - BF-S -> 3D (``register_photo_to_3d``): the 3D surface is rendered under the photo's
     lighting (hillshade from 8 azimuths, or negative slope for ring light); the rendering
     with the best score at zero rotation is kept; then a rotation grid search with an FFT
     shift search on band-passed brightness. A rotation is kept only if it beats the best
     zero-rotation score by ROTATION_MIN_GAIN (DEVLOG #53, #54).
   - BF-R -> BF-S (``same_camera_transform``): same camera position, so the transform is
     exact from the two normalisation affines. The image registration of the pair
     (``register`` with edge-orientation fields) reproduces it to 0.5 px (median), which
     validates the registration method (DEVLOG #54).
2. Fusion (``fuse_case``): every layer is taken from the most reliable scan that
   covers it (M4 evaluation: 3D breech face 0.998, crater 1.000, drag part 1.000 against
   photos 0.92 / 0.76 / 0.43). Inside the 3D coverage the 3D labels are used; outside
   it (the 3D field of view ends inside the primer edge) the photo labels are used,
   where both photos agree, or the BF-S label otherwise. The drag comes from the 3D
   scan if it has one, otherwise from the photos if they agree.
3. Back-projection: the fused label map is mapped into every scan's frame, so all
   scans of one case carry the same masks.

All sizes are fractions of the primer radius R.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from .normalize import OUTPUT_SIZE_PX, TARGET_RADIUS_PX

REG_ZONE_RADIUS = 0.85        # x R: registration zone (breech face measured by both scans)
REG_ERODE = 0.015             # x R: erosion of the valid masks (no-data borders are not features)
REG_MAX_ANGLE = 12.0          # degrees searched on each side of 0
REG_COARSE_STEP = 1.0
REG_FINE_STEP = 0.25
REG_WORK_SCALE = 0.5          # registration runs at half resolution
REG_MAX_SHIFT = 0.10          # x R: shift search window (the canonical frames are close; DEVLOG #53)
REG_MIN_NCC = 0.10            # below this the registration is not trusted (identity is kept)
ROTATION_MIN_GAIN = 0.06      # a rotation is used only if it beats the best zero-rotation score by this much
                              # (photo -> 3D gains split into <= 0.050 and >= 0.074; DEVLOG #54)
PAIR_MAX_ANGLE_DIFF = 2.0     # degrees: BF-S and BF-R registrations must agree within this
PAIR_MAX_SHIFT_DIFF = 0.015   # x R
DRAG_AGREE_DEG = 25.0         # photo drags must agree within this to be fused


@dataclass
class Registration:
    """Rigid transform that maps a scan's canonical frame onto the reference canonical frame.

    ``angle_deg`` is counter-clockwise as displayed; ``shift`` is (dx, dy) in px; the
    rotation is about the canvas centre and is applied before the shift.
    """

    angle_deg: float = 0.0
    shift: tuple[float, float] = (0.0, 0.0)
    ncc: float = 1.0
    identity_ncc: float = 1.0
    zero_rotation_score: float = 1.0
    trusted: bool = True
    reasons: list[str] = field(default_factory=list)

    def matrix(self, size: int = OUTPUT_SIZE_PX) -> np.ndarray:
        return rigid_matrix(self.angle_deg, self.shift, size)


def rigid_matrix(angle_deg: float, shift: tuple[float, float], size: int = OUTPUT_SIZE_PX) -> np.ndarray:
    c = (size - 1) / 2.0
    m = cv2.getRotationMatrix2D((c, c), angle_deg, 1.0)
    m[0, 2] += shift[0]
    m[1, 2] += shift[1]
    return m


def invert(m: np.ndarray) -> np.ndarray:
    return cv2.invertAffineTransform(m)


def map_points(m: np.ndarray, pts) -> list[tuple[float, float]] | None:
    if pts is None:
        return None
    arr = np.asarray(pts, float).reshape(-1, 2)
    out = arr @ m[:, :2].T + m[:, 2]
    return [tuple(map(float, p)) for p in out]


def same_camera_transform(affine_moving: np.ndarray, affine_reference: np.ndarray) -> np.ndarray:
    """Exact transform between the canonical frames of two photos taken from the same camera position.

    BF-S and BF-R of one case share their source pixel grid, so canonical(moving) -> source ->
    canonical(reference) is A_reference @ inv(A_moving), with A the normalisation affines.
    """
    def h(a):
        return np.vstack([np.asarray(a, float), [0.0, 0.0, 1.0]])

    return (h(affine_reference) @ np.linalg.inv(h(affine_moving)))[:2]


def point_error(m1: np.ndarray, m2: np.ndarray, radius: float = TARGET_RADIUS_PX,
                size: int = OUTPUT_SIZE_PX) -> float:
    """Largest distance between two transforms over the primer (centre and 8 points on its edge), px."""
    c = (size - 1) / 2.0
    angles = np.radians(np.arange(0, 360, 45))
    pts = np.vstack([[c, c], np.stack([c + radius * np.cos(angles), c + radius * np.sin(angles)], axis=1)])
    a = pts @ np.asarray(m1)[:, :2].T + np.asarray(m1)[:, 2]
    b = pts @ np.asarray(m2)[:, :2].T + np.asarray(m2)[:, 2]
    return float(np.hypot(*(a - b).T).max())


def describe(m: np.ndarray, size: int = OUTPUT_SIZE_PX) -> tuple[float, tuple[float, float], float]:
    """(rotation in degrees counter-clockwise as displayed, shift of the canvas centre, scale) of a 2x3 transform."""
    c = (size - 1) / 2.0
    angle = float(np.degrees(np.arctan2(-m[1, 0], m[0, 0])))
    centre = m[:, :2] @ np.array([c, c]) + m[:, 2]
    return angle, (float(centre[0] - c), float(centre[1] - c)), float(np.hypot(m[0, 0], m[1, 0]))


def warp_label(label: np.ndarray, m: np.ndarray, size: int = OUTPUT_SIZE_PX) -> np.ndarray:
    return cv2.warpAffine(label, m, (size, size), flags=cv2.INTER_NEAREST,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def warp_mask(mask: np.ndarray, m: np.ndarray, size: int = OUTPUT_SIZE_PX) -> np.ndarray:
    return warp_label(mask.astype(np.uint8), m, size) > 0


def disc(radius: float, size: int = OUTPUT_SIZE_PX) -> np.ndarray:
    c = (size - 1) / 2.0
    yy, xx = np.mgrid[0:size, 0:size]
    return np.hypot(xx - c, yy - c) <= radius


def orientation_field(gray: np.ndarray, valid: np.ndarray, zone: np.ndarray,
                      primer_radius_px: float = TARGET_RADIUS_PX) -> np.ndarray:
    """Doubled-angle edge-orientation field ``w * exp(2i * theta)`` inside ``zone``.

    theta is the gradient direction, w the gradient magnitude clipped at its 95th
    percentile (so a few strong edges do not dominate). The doubled angle makes the field
    invariant to contrast reversal, so a photo (brightness edges) and a 3D hillshade
    (slope edges) of the same surface give similar fields (DEVLOG #53). Pixels near
    no-data borders (eroded ``valid``) are zero, because those borders are not surface
    features.
    """
    k = primer_radius_px / TARGET_RADIUS_PX
    g = cv2.GaussianBlur(gray.astype(np.float32), (0, 0), 2.0 * k)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.magnitude(gx, gy)
    d = max(1, int(round(REG_ERODE * primer_radius_px)))
    inner = cv2.erode(valid.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * d + 1, 2 * d + 1))) > 0
    keep = inner & zone
    if not keep.any():
        return np.zeros(gray.shape, np.complex64)
    w = np.clip(mag / (np.percentile(mag[keep], 95) + 1e-9), 0, 1)
    w[~keep] = 0
    return (w * np.exp(2j * np.arctan2(gy, gx))).astype(np.complex64)


def _best_shift(ref_fft: np.ndarray, ref_energy: float, mov: np.ndarray, max_shift: int
                ) -> tuple[float, tuple[float, float]]:
    """Best translation of ``mov`` onto the reference by FFT cross-correlation of complex fields.

    Score = Re(sum ref(x) * conj(mov(x - t))) / sqrt(energy_ref * energy_mov), i.e. the mean
    cos(2 * angle difference) weighted by both magnitudes; only |t| <= max_shift is searched.
    Returns (score, (dx, dy)) where shifting ``mov`` by (dx, dy) aligns it with the reference.
    """
    energy = float((np.abs(mov) ** 2).sum())
    if energy <= 0 or ref_energy <= 0:
        return -1.0, (0, 0)
    corr = np.real(np.fft.ifft2(ref_fft * np.conj(np.fft.fft2(mov))))
    corr /= np.sqrt(ref_energy * energy)
    n = corr.shape[0]
    idx = np.r_[0:max_shift + 1, n - max_shift:n]
    window = corr[np.ix_(idx, idx)]
    iy, ix = np.unravel_index(int(np.argmax(window)), window.shape)
    py, px = int(idx[iy]), int(idx[ix])

    def parabola(m1: float, c0: float, p1: float) -> float:
        den = m1 - 2 * c0 + p1
        return 0.0 if den >= 0 else float(np.clip(0.5 * (m1 - p1) / den, -0.5, 0.5))

    # Sub-pixel refinement: parabola through the peak and its neighbours (circular indexing).
    sub_y = parabola(corr[(py - 1) % n, px], corr[py, px], corr[(py + 1) % n, px])
    sub_x = parabola(corr[py, (px - 1) % n], corr[py, px], corr[py, (px + 1) % n])
    dy, dx = (py - n if py > n // 2 else py) + sub_y, (px - n if px > n // 2 else px) + sub_x
    return float(window[iy, ix]), (dx, dy)


def bandpass_field(gray: np.ndarray, valid: np.ndarray, zone: np.ndarray,
                   primer_radius_px: float = TARGET_RADIUS_PX) -> np.ndarray:
    """Band-passed brightness (difference of Gaussians), z-scored inside ``zone`` and the eroded
    valid area, zero elsewhere. Used to compare a photo with a 3D rendering under the same
    lighting (DEVLOG #53)."""
    k = primer_radius_px / TARGET_RADIUS_PX
    g = gray.astype(np.float32)
    hp = cv2.GaussianBlur(g, (0, 0), 2.0 * k) - cv2.GaussianBlur(g, (0, 0), 12.0 * k)
    d = max(1, int(round(REG_ERODE * primer_radius_px)))
    inner = cv2.erode(valid.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * d + 1, 2 * d + 1))) > 0
    keep = inner & zone
    out = np.zeros(gray.shape, np.complex64)
    if keep.sum() > 100:
        v = hp[keep]
        out[keep] = (v - v.mean()) / (v.std() + 1e-9)
    return out


def photo_renderings(height_um: np.ndarray, pixel_um: float) -> dict[str, np.ndarray]:
    """3D renderings that a photo may resemble: hillshade from 8 light azimuths, and the negative
    slope (steep = dark, as under a ring / coaxial light)."""
    from matplotlib.colors import LightSource

    from .preprocess import fill_nan_nearest

    h = fill_nan_nearest(height_um).astype(np.float64)
    out = {f"hillshade_az{az}": LightSource(azdeg=az, altdeg=45).hillshade(h, vert_exag=2.0, dx=pixel_um, dy=pixel_um)
           for az in range(0, 360, 45)}
    gy, gx = np.gradient(cv2.GaussianBlur(h, (0, 0), 1.5), pixel_um)
    out["negative_slope"] = -np.hypot(gx, gy)
    return {k: v.astype(np.float32) for k, v in out.items()}


def register(ref_gray: np.ndarray, ref_valid: np.ndarray, mov_gray: np.ndarray, mov_valid: np.ndarray,
             primer_radius_px: float = TARGET_RADIUS_PX, mode: str = "orientation",
             max_angle: float = REG_MAX_ANGLE) -> Registration:
    """Rigid registration of a moving scan onto the reference scan (see module docstring).

    mode "orientation": doubled-angle edge-orientation fields (two photos of the same case);
    mode "intensity": band-passed brightness (a photo against a 3D rendering under matching light).
    For each candidate rotation the moving image is rotated, its field is computed, and the
    best shift is found by FFT cross-correlation with the reference field. Coarse 1-degree
    grid, then 0.25-degree refinement around the best angle.
    """
    R = primer_radius_px
    s = REG_WORK_SCALE
    n = int(round(ref_gray.shape[0] * s))
    c = (n - 1) / 2.0
    field_fn = orientation_field if mode == "orientation" else bandpass_field

    def small(img, interp=cv2.INTER_AREA):
        return cv2.resize(img.astype(np.float32), (n, n), interpolation=interp)

    zone = disc(REG_ZONE_RADIUS * R * s, n)
    ref_v = small(ref_valid.astype(np.float32), cv2.INTER_NEAREST) > 0.5
    ref_z = field_fn(small(ref_gray), ref_v, zone, R * s)
    ref_fft = np.fft.fft2(ref_z)
    ref_energy = float((np.abs(ref_z) ** 2).sum())
    mov_g = small(mov_gray)
    mov_v = small(mov_valid.astype(np.float32), cv2.INTER_NEAREST) > 0.5
    # Restrict the moving field to the reference zone as well (only jointly measured surface counts).
    mov_zone = zone & ref_v
    max_shift = max(1, int(round(REG_MAX_SHIFT * R * s)))

    def evaluate(angle: float) -> tuple[float, tuple[float, float]]:
        rot = cv2.getRotationMatrix2D((c, c), angle, 1.0)
        g = cv2.warpAffine(mov_g, rot, (n, n), flags=cv2.INTER_LINEAR)
        v = cv2.warpAffine(mov_v.astype(np.uint8), rot, (n, n), flags=cv2.INTER_NEAREST) > 0
        score, (dx, dy) = _best_shift(ref_fft, ref_energy, field_fn(g, v, mov_zone, R * s), max_shift)
        return score, (dx / s, dy / s)

    identity_score, _ = _best_shift(ref_fft, ref_energy, field_fn(mov_g, mov_v, mov_zone, R * s), 0)
    best = (-np.inf, 0.0, (0.0, 0.0))
    for angle in np.arange(-max_angle, max_angle + 1e-9, REG_COARSE_STEP):
        score, shift = evaluate(float(angle))
        if score > best[0]:
            best = (score, float(angle), shift)
    if max_angle > 0:
        centre_angle = best[1]
        for angle in np.arange(centre_angle - REG_COARSE_STEP, centre_angle + REG_COARSE_STEP + 1e-9, REG_FINE_STEP):
            score, shift = evaluate(float(angle))
            if score > best[0]:
                best = (score, float(angle), shift)
    score, angle, shift = best
    reasons: list[str] = []
    zero_score, zero_shift = evaluate(0.0)
    if angle != 0.0 and score - zero_score < ROTATION_MIN_GAIN:
        # The score landscape over the angle is flat: keep zero rotation (DEVLOG #54).
        reasons.append(f"rotation {angle:+.2f} deg not significant (score {score:.3f} vs {zero_score:.3f} at 0 deg)")
        score, angle, shift = zero_score, 0.0, zero_shift
    trusted = score >= REG_MIN_NCC
    if not trusted:
        reasons.append(f"low registration score ({score:.2f}): identity kept")
    if max_angle > 0 and abs(angle) >= max_angle - 1e-6:
        trusted = False
        reasons.append(f"rotation at the search limit ({angle:.1f} deg): identity kept")
    if not trusted:
        # Keep the raw best score for diagnostics; the transform falls back to identity.
        return Registration(0.0, (0.0, 0.0), round(score, 4), round(identity_score, 4), round(zero_score, 4), False,
                            reasons)
    # OpenCV's positive angle is counter-clockwise as displayed; the shift is applied after the rotation.
    return Registration(round(angle, 2), (round(shift[0], 2), round(shift[1], 2)), round(score, 4),
                        round(identity_score, 4), round(zero_score, 4), True, reasons)


def register_photo_to_3d(photo: np.ndarray, photo_valid: np.ndarray, height_um: np.ndarray,
                         pixel_um: float, primer_radius_px: float = TARGET_RADIUS_PX
                         ) -> tuple[Registration, str]:
    """Register a photo onto a 3D scan by rendering the 3D surface under the photo's lighting.

    The rendering is chosen first (best score at zero rotation, free shift), then the full
    rotation + shift search runs on it. Returns (registration, rendering name).
    """
    valid = np.isfinite(height_um)
    renders = photo_renderings(height_um, pixel_um)
    scores = {name: register(img, valid, photo, photo_valid, primer_radius_px, mode="intensity", max_angle=0.0).ncc
              for name, img in renders.items()}
    best_name = max(scores, key=scores.get)
    return register(renders[best_name], valid, photo, photo_valid, primer_radius_px, mode="intensity"), best_name


@dataclass
class ScanMasks:
    """One scan of a case: its own label map and drag, in its own canonical frame."""

    name: str
    kind: str                       # "x3p", "bfs" or "bfr"
    label: np.ndarray               # uint8 0-4
    coverage: np.ndarray            # where this scan decides the labels
    drag: dict | None               # result.json "drag" entry
    crater_radius: float = 0.0


@dataclass
class FusedCase:
    label: np.ndarray               # fused label map in the reference frame
    source: np.ndarray              # per pixel: 0 none, 1 3D, 2 photos agree, 3 BF-S only (photos disagree), 4 one photo
    drag: dict | None               # fused drag in the reference frame (start, tip, angle_deg, source)
    stats: dict


def _layer_iou(a: np.ndarray, b: np.ndarray, zone: np.ndarray, values: tuple[int, ...]) -> float | None:
    x, y = np.isin(a, values) & zone, np.isin(b, values) & zone
    u = (x | y).sum()
    return round(float((x & y).sum() / u), 4) if u else None


LAYER_GROUPS = {"breech_face": (1,), "aperture_shear": (2,), "impression": (3, 4), "drag_part": (4,),
                "all_layers": (1, 2, 3, 4)}


def agreement(a: np.ndarray, b: np.ndarray, zone: np.ndarray) -> dict:
    """IoU per layer group between two label maps inside ``zone``."""
    return {f"iou_{k}": _layer_iou(a, b, zone, v) for k, v in LAYER_GROUPS.items()}


def _angle_diff(a: float, b: float) -> float:
    return abs((a - b + 180.0) % 360.0 - 180.0)


def fuse_case(ref: ScanMasks, others: list[ScanMasks], to_ref: dict[str, np.ndarray]) -> FusedCase:
    """Fuse the scans of one case in the reference frame (see module docstring).

    ``to_ref`` maps scan name -> 2x3 transform into the reference frame (identity for ref).
    """
    scans = [ref] + others
    warped = {s.name: (warp_label(s.label, to_ref[s.name]), warp_mask(s.coverage, to_ref[s.name])) for s in scans}
    size = ref.label.shape[0]
    fused = np.zeros((size, size), np.uint8)
    source = np.zeros((size, size), np.uint8)

    photos = [s for s in scans if s.kind in ("bfs", "bfr")]
    photos.sort(key=lambda s: 0 if s.kind == "bfs" else 1)          # BF-S first
    if photos:
        l0, c0 = warped[photos[0].name]
        fused[c0] = l0[c0]
        source[c0] = 4
        if len(photos) > 1:
            l1, c1 = warped[photos[1].name]
            only1 = c1 & ~c0
            fused[only1] = l1[only1]
            source[only1] = 4
            both = c0 & c1
            source[both & (l0 == l1)] = 2
            source[both & (l0 != l1)] = 3                           # BF-S label kept
    threed = [s for s in scans if s.kind == "x3p"]
    if threed:
        l3, c3 = warped[threed[0].name]
        fused[c3] = l3[c3]
        source[c3] = 1

    # Drag: 3D first, otherwise photos that agree.
    drag = None
    if threed and threed[0].drag and threed[0].drag.get("detected"):
        d = threed[0].drag
        pts = map_points(to_ref[threed[0].name], [d["start"], d["tip"]])
        drag = {"start": pts[0], "tip": pts[1], "source": "3D"}
    elif photos:
        found = [(s, s.drag) for s in photos if s.drag and s.drag.get("detected")]
        if found:
            mapped = []
            for s, d in found:
                p = map_points(to_ref[s.name], [d["start"], d["tip"]])
                mapped.append((p[0], p[1], float(np.degrees(np.arctan2(-(p[1][1] - p[0][1]), p[1][0] - p[0][0]))) % 360))
            if len(mapped) == 1 or all(_angle_diff(m[2], mapped[0][2]) <= DRAG_AGREE_DEG for m in mapped[1:]):
                s0, t0, _ = mapped[0]
                drag = {"start": s0, "tip": t0, "source": "photos" if len(mapped) > 1 else "one photo"}
    if drag is not None:
        (sx, sy), (tx, ty) = drag["start"], drag["tip"]
        drag["angle_deg"] = round(float(np.degrees(np.arctan2(-(ty - sy), tx - sx))) % 360, 1)
        drag["detected"] = True

    primer = disc(TARGET_RADIUS_PX, size)
    stats = {
        "coverage_fused": round(float((source > 0)[primer].mean()), 4),
        "coverage_3d": round(float((source == 1)[primer].mean()), 4),
        "photo_disagreement": round(float((source == 3).sum() / max(int((source >= 2).sum()), 1)), 4),
        "drag_source": drag["source"] if drag else "none",
    }
    return FusedCase(fused, source, drag, stats)
