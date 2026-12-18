"""Tests for the 3D segmentation on a synthetic primer height map (canonical frame)."""

import numpy as np
import pytest

from cartridge_mask.segment3d import segment_aperture_3d, segment_firing_pin_3d

PIXEL_UM = 5.54
N = 1280
C = (N - 1) / 2


def synthetic_primer(seed: int = 0):
    """Breech face (0 um) out to r=336, raised plateau (+40 um) inside r=200, an unmeasured
    aperture-edge line at 200-206, and an unmeasured crater r<=120 with a drag tail to the right."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:N, 0:N]
    r = np.hypot(xx - C, yy - C)
    h = rng.normal(0.0, 1.0, (N, N)).astype(np.float32)
    h[r <= 200] += 40.0
    valid = r <= 336
    valid &= ~((r > 200) & (r <= 206))
    tail = (xx - C >= 0) & (xx - C <= 160) & (np.abs(yy - C) <= 40) & (r <= 165)
    valid &= ~((r <= 120) | tail)
    h[~valid] = np.nan
    return h, valid


def test_firing_pin_impression_crater_and_drag_side():
    h, valid = synthetic_primer()
    fp = segment_firing_pin_3d(h, valid, PIXEL_UM)
    assert fp.crater_radius == pytest.approx(120, abs=4)
    assert np.hypot(fp.crater_centre[0] - C, fp.crater_centre[1] - C) < 6
    # The impression covers the crater and the tail, nothing beyond the plateau.
    assert fp.mask.sum() == pytest.approx(np.pi * 120 ** 2 + 45 * 80, rel=0.08)
    ys, xs = np.nonzero(fp.extension_mask)
    assert len(xs) > 0 and xs.mean() > C + 100          # extension lies on the drag (right) side
    assert not fp.reasons


def test_aperture_region_outline():
    h, valid = synthetic_primer()
    fp = segment_firing_pin_3d(h, valid, PIXEL_UM)
    ap = segment_aperture_3d(h, valid, fp, PIXEL_UM, face_radius_px=336)
    equiv_r = np.sqrt(ap.mask.sum() / np.pi)
    assert equiv_r == pytest.approx(206, abs=6)          # outline just outside the edge line
    assert ap.stats["plateau_height_um"] == pytest.approx(40, abs=3)
    assert ap.stats["aperture_rays_found"] > 0.95
    assert not ap.reasons
