"""Tests for M2: drag analysis, impression split, aperture shear and layer composition (synthetic data)."""

import numpy as np
import pytest

from cartridge_mask import compose
from cartridge_mask.segment3d import DragResult, analyse_drag, segment_firing_pin_3d, split_impression
from cartridge_mask.shear import detect_aperture_shear
from test_segment3d import PIXEL_UM, synthetic_primer

N = 1280
C = (N - 1) / 2


def test_drag_detected_towards_the_tail():
    h, valid = synthetic_primer()                       # tail points right (+x)
    drag = analyse_drag(segment_firing_pin_3d(h, valid, PIXEL_UM))
    assert drag.detected and drag.prominence > 0.2
    assert min(drag.angle_deg, 360 - drag.angle_deg) < 5
    assert drag.tip[0] > C + 140


def test_drag_angle_follows_rotation():
    h, valid = synthetic_primer()
    h, valid = np.rot90(h).copy(), np.rot90(valid).copy()   # tail now points up as displayed
    drag = analyse_drag(segment_firing_pin_3d(h, valid, PIXEL_UM))
    assert drag.detected and drag.angle_deg == pytest.approx(90, abs=5)


def test_round_impression_has_no_drag_and_is_one_part():
    h, valid = synthetic_primer()
    yy, xx = np.mgrid[0:N, 0:N]
    tail = (np.hypot(xx - C, yy - C) > 120) & ~valid & (np.hypot(xx - C, yy - C) <= 170)
    valid = valid | tail                                # measured again: no tail
    h = np.where(tail, 40.0, h).astype(np.float32)
    fp = segment_firing_pin_3d(h, valid, PIXEL_UM)
    drag = analyse_drag(fp)
    assert not drag.detected
    round_part, elongated = split_impression(fp, drag)
    assert np.array_equal(round_part, fp.mask) and not elongated.any()


def test_split_is_disjoint_and_complete():
    h, valid = synthetic_primer()
    fp = segment_firing_pin_3d(h, valid, PIXEL_UM)
    round_part, elongated = split_impression(fp, analyse_drag(fp))
    assert not (round_part & elongated).any()
    assert np.array_equal(round_part | elongated, fp.mask)
    ys, xs = np.nonzero(elongated)
    assert len(xs) > 0 and xs.min() > C + 100


def striated_aperture(seed: int = 0):
    """Texture: aperture of radius 200 with a dark edge circle, and horizontal striations on its left side."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:N, 0:N]
    r = np.hypot(xx - C, yy - C)
    tex = 0.6 + rng.normal(0, 0.03, (N, N))
    tex[np.abs(r - 200) <= 2] = 0.05                     # aperture edge line (tangential everywhere)
    band = (r > 145) & (r < 198) & (xx < C - 120) & (np.abs(yy - C) < 100)
    tex[band & ((yy.astype(int) % 6) < 2)] = 0.1          # horizontal striations, 6 px period
    aperture = r <= 201
    impression = r <= 110
    return tex.astype(np.float32), aperture, impression


def drag_result(detected: bool, angle: float = 0.0) -> DragResult:
    return DragResult(detected=detected, angle_deg=angle if detected else None,
                      angle_image_deg=(-angle) % 360 if detected else None, start=(C, C),
                      tip=(C + 150, C) if detected else None, prominence=0.3 if detected else 0.0,
                      width_deg=40.0, confidence=1.0 if detected else 0.0)


@pytest.mark.parametrize("detected", [True, False])
def test_aperture_shear_found_opposite_the_drag(detected):
    tex, aperture, impression = striated_aperture()
    shear = detect_aperture_shear(tex, aperture, impression, drag_result(detected))
    assert shear.detected, shear.reasons
    assert shear.axis_source == ("drag" if detected else "search")
    assert min(shear.axis_deg, 180 - shear.axis_deg) <= 10          # horizontal striations
    assert shear.side_deg == pytest.approx(180, abs=15)            # left side
    ys, xs = np.nonzero(shear.mask)
    assert len(xs) > 500 and np.mean(xs < C - 100) > 0.95


def test_no_striations_no_shear():
    tex, aperture, impression = striated_aperture()
    tex = np.full_like(tex, 0.6) + np.random.default_rng(1).normal(0, 0.03, tex.shape).astype(np.float32)
    yy, xx = np.mgrid[0:N, 0:N]
    tex[np.abs(np.hypot(xx - C, yy - C) - 200) <= 2] = 0.05        # only the edge line
    shear = detect_aperture_shear(tex, aperture, impression, drag_result(True))
    assert not shear.detected and not shear.mask.any()


def test_firing_pin_layer_assignment():
    round_part = np.zeros((10, 10), bool); round_part[2:6, 2:6] = True
    elongated = np.zeros((10, 10), bool); elongated[3:5, 6:9] = True
    with_drag = compose.firing_pin_regions(round_part, elongated, drag_detected=True)
    assert np.array_equal(with_drag["firing_pin_shear"], round_part)          # layer 3, purple
    assert np.array_equal(with_drag["firing_pin_impression"], elongated)      # layer 4, light blue
    no_drag = compose.firing_pin_regions(round_part, np.zeros_like(round_part), drag_detected=False)
    assert np.array_equal(no_drag["firing_pin_shear"], round_part)            # whole impression is layer 3
    assert not no_drag["firing_pin_impression"].any()


def test_compose_order_and_disjoint_layers():
    a = np.zeros((10, 10), bool); a[:, :6] = True
    b = np.zeros((10, 10), bool); b[:, 4:8] = True
    label = compose.compose_label_map({"breech_face": a, "aperture_shear": b,
                                       "firing_pin_shear": np.zeros_like(a),
                                       "firing_pin_impression": np.zeros_like(a)})
    assert set(np.unique(label)) <= {0, 1, 2}
    assert (label[:, 4:8] == 2).all() and (label[:, :4] == 1).all()   # later layer overwrites
    masks = compose.layer_masks(label)
    total = sum(m.astype(int) for m in masks.values())
    assert total.max() <= 1
