"""Tests for the 2D (photo) segmentation on a synthetic normalised photo, and for the polar DP solver."""

import numpy as np
import pytest
from scipy import ndimage

from cartridge_mask.geometry import closed_path_dp, polar_path_mask
from cartridge_mask.segment2d import (
    DRAG_MAX_WIDTH_2D,
    DRAG_MIN_PROMINENCE_2D,
    DRAG_WEAK_PROMINENCE_2D,
    segment_aperture_2d,
    segment_firing_pin_2d,
)
from cartridge_mask.segment3d import analyse_drag

N = 1280
C = (N - 1) / 2


def synthetic_photo(seed: int = 0):
    """Canonical photo: textured breech face, dark primer gap (r=400), dark aperture groove (r=230),
    bright smooth plateau, dark crater (r<=120) with a specular highlight, and a dark drag wedge to the right."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:N, 0:N]
    r = np.hypot(xx - C, yy - C)
    angle = np.degrees(np.arctan2(yy - C, xx - C))
    texture = ndimage.gaussian_filter(rng.normal(0, 1, (N, N)), 1.5)
    img = 0.55 + 0.10 * texture / texture.std()                     # breech face
    img[np.abs(r - 400) <= 8] = 0.10                                 # primer / pocket gap
    img[r <= 226] = 0.80 + 0.01 * rng.normal(0, 1, (N, N))[r <= 226]  # flow-back plateau (smooth, bright)
    img[np.abs(r - 230) <= 4] = 0.20                                 # aperture edge groove
    crater = r <= 120
    tail = (r > 100) & (r <= 170) & (np.abs(angle) <= 14) & (r * np.cos(np.radians(angle)) >= 100)
    img[crater | tail] = 0.25
    highlight = np.hypot(xx - (C + 10), yy - (C + 45)) <= 22         # crater-floor highlight touching nothing
    img[highlight] = 0.97
    valid = np.ones((N, N), bool)
    return np.clip(img, 0, 1).astype(np.float32), valid, crater | tail


def test_photo_impression_hull_includes_highlight_and_drag_tail():
    gray, valid, truth = synthetic_photo()
    fp = segment_firing_pin_2d(gray, valid)
    assert fp is not None
    iou = (fp.mask & truth).sum() / (fp.mask | truth).sum()
    assert iou > 0.8, iou
    assert np.hypot(fp.crater_centre[0] - C, fp.crater_centre[1] - C) < 15
    drag = analyse_drag(fp, DRAG_MIN_PROMINENCE_2D, DRAG_WEAK_PROMINENCE_2D, DRAG_MAX_WIDTH_2D)
    assert drag.detected and min(drag.angle_deg, 360 - drag.angle_deg) < 10


def test_photo_aperture_ring_is_traced():
    gray, valid, _ = synthetic_photo()
    fp = segment_firing_pin_2d(gray, valid)
    ap = segment_aperture_2d(gray, valid, fp)
    assert ap.stats["aperture_method"] == "aperture ring"
    equiv_r = np.sqrt(ap.mask.sum() / np.pi)
    assert equiv_r == pytest.approx(230, abs=10)
    assert not ap.reasons


def test_photo_without_groove_still_bounds_the_plateau():
    """Without a visible groove no ring may be invented (DEVLOG #36, #38): with the ring kept within
    0.30 R of the impression, the texture path is rejected and the conservative fallback is used."""
    gray, valid, _ = synthetic_photo()
    yy, xx = np.mgrid[0:N, 0:N]
    r = np.hypot(xx - C, yy - C)
    gray[np.abs(r - 230) <= 4] = 0.80                                # no aperture groove any more
    fp = segment_firing_pin_2d(gray, valid)
    ap = segment_aperture_2d(gray, valid, fp)
    assert ap.stats["aperture_method"] == "texture rays"
    assert r[ap.mask].max() <= 290


def test_texture_fallback_stays_close_to_the_impression(monkeypatch):
    import cartridge_mask.segment2d as s2
    monkeypatch.setattr(s2, "RING_MIN_FRACTION", 1.01)              # force the texture-ray fallback
    gray, valid, _ = synthetic_photo()
    fp = s2.segment_firing_pin_2d(gray, valid)
    ap = s2.segment_aperture_2d(gray, valid, fp)
    assert ap.stats["aperture_method"] == "texture rays"
    dist_out = ndimage.distance_transform_edt(~fp.mask)
    assert dist_out[ap.mask].max() <= s2.APERTURE_FALLBACK_MARGIN * 400 + 2


def test_closed_path_dp_recovers_a_smooth_ring():
    n_t, n_r = 360, 300
    theta = np.radians(np.arange(n_t))
    true_r = 150 + 20 * np.cos(theta) + 10 * np.sin(2 * theta)
    cost = np.abs(np.arange(n_r)[None, :] - true_r[:, None]) / 50.0
    cost += np.random.default_rng(0).normal(0, 0.01, cost.shape)       # noise ~ 0.5 px of cost slope
    path, mean_cost = closed_path_dp(cost, max_step=3, step_penalty=0.01)
    assert np.max(np.abs(path - true_r)) <= 3
    assert abs(path[0] - path[-1]) <= 3                              # closed
    mask = polar_path_mask(path.astype(float), (200.0, 200.0), (400, 400))
    assert mask[200, 200] and not mask[0, 0]
