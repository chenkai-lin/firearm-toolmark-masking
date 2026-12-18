"""Tests for primer localisation and the canonical transform on synthetic images."""

import numpy as np
import pytest

from cartridge_mask.geometry import Circle, fit_circle_ransac
from cartridge_mask.normalize import OUTPUT_SIZE_PX, TARGET_RADIUS_PX, canonical_affine, source_window
from cartridge_mask.primer import detect_primer_photo


def synthetic_case_head(cx=410.0, cy=385.0, rim=300.0, gap=138.0, shape=(800, 860), seed=0):
    """Gray image: dark background, case head, bright primer face, dark primer/pocket gap ring."""
    h, w = shape
    yy, xx = np.mgrid[0:h, 0:w]
    r = np.hypot(xx - cx, yy - cy)
    img = np.full(shape, 0.08)                         # background
    img[r <= rim] = 0.55                               # case head
    img[r <= gap + 12] = 0.15                          # pocket chamfer + gap (dark band)
    img[r <= gap - 18] = 0.80                          # primer face
    img[np.abs(r - gap) <= 4] = 0.03                   # darkest: the gap itself
    img[r <= 25] = 0.35                                # firing-pin crater
    img += np.random.default_rng(seed).normal(0, 0.03, shape)
    return np.clip(img, 0, 1).astype(np.float32)


def test_detects_primer_gap_and_case_rim():
    det = detect_primer_photo(synthetic_case_head(), framing="full_head")
    assert det.primer.cx == pytest.approx(410, abs=2) and det.primer.cy == pytest.approx(385, abs=2)
    assert det.primer.r == pytest.approx(138, abs=3)
    assert det.case_rim is not None and det.case_rim.r == pytest.approx(300, abs=4)
    assert not det.needs_review, det.reasons


def test_canonical_affine_maps_primer_to_reference_circle():
    primer = Circle(512.3, 498.7, 250.0)
    m, s = canonical_affine(primer)
    centre = m @ np.array([primer.cx, primer.cy, 1.0])
    edge = m @ np.array([primer.cx + primer.r, primer.cy, 1.0])
    c = (OUTPUT_SIZE_PX - 1) / 2
    np.testing.assert_allclose(centre, [c, c])
    assert edge[0] - centre[0] == pytest.approx(TARGET_RADIUS_PX)
    x0, y0, x1, y1 = source_window(m)
    assert (x1 - x0) * s == pytest.approx(OUTPUT_SIZE_PX - 1)


def test_ransac_circle_ignores_outliers():
    t = np.linspace(0, 2 * np.pi, 200, endpoint=False)
    x, y = 100 + 50 * np.cos(t), 80 + 50 * np.sin(t)
    x[:40] += np.random.default_rng(1).normal(0, 30, 40)
    circle, inliers = fit_circle_ransac(x, y, residual_threshold=2.0)
    assert circle.cx == pytest.approx(100, abs=0.5) and circle.r == pytest.approx(50, abs=0.5)
    assert inliers.sum() >= 160
