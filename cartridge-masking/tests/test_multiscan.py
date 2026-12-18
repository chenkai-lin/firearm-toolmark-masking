"""Tests for the multi-scan fusion: registration, the exact same-camera transform and fusion."""

import cv2
import numpy as np
import pytest

from cartridge_mask.multiscan import (
    ScanMasks,
    describe,
    disc,
    fuse_case,
    point_error,
    register,
    rigid_matrix,
    same_camera_transform,
)

N = 1280
C = (N - 1) / 2


def textured_primer(seed: int = 0):
    rng = np.random.default_rng(seed)
    img = cv2.GaussianBlur(rng.random((N, N)).astype(np.float32), (0, 0), 3)
    return img, disc(380)


@pytest.mark.parametrize("mode", ["orientation", "intensity"])
def test_register_recovers_a_rigid_transform(mode):
    ref, valid = textured_primer()
    truth = rigid_matrix(2.5, (7.0, -4.0))                 # moving = ref warped by this
    mov = cv2.warpAffine(ref, truth, (N, N))
    if mode == "intensity":
        mov = 0.3 + 0.5 * mov                              # other modality: different gain / offset
    mov_valid = cv2.warpAffine(valid.astype(np.uint8), truth, (N, N)) > 0
    reg = register(ref, valid, mov, mov_valid, mode=mode)
    assert reg.trusted
    assert point_error(reg.matrix(), cv2.invertAffineTransform(truth)) < 1.5


def test_flat_rotation_landscape_keeps_zero_rotation():
    """Concentric rings carry no rotation information: only the shift is estimated."""
    yy, xx = np.mgrid[0:N, 0:N]
    rings = (np.sin(np.hypot(xx - C, yy - C) / 6.0) * 0.5 + 0.5).astype(np.float32)
    valid = disc(380)
    shift = rigid_matrix(0.0, (5.0, 3.0))
    mov = cv2.warpAffine(rings, shift, (N, N))
    reg = register(rings, valid, mov, cv2.warpAffine(valid.astype(np.uint8), shift, (N, N)) > 0)
    assert reg.angle_deg == 0.0
    assert reg.shift == pytest.approx((-5.0, -3.0), abs=1.0)


def test_same_camera_transform_is_exact():
    # Two canonical frames of one source image (different detected primer circles).
    a_bfs = np.array([[0.92, 0, 40.0], [0, 0.92, -12.0]])
    a_bfr = np.array([[0.93, 0, 35.0], [0, 0.93, -20.0]])
    m = same_camera_transform(a_bfr, a_bfs)              # BF-R canonical -> BF-S canonical
    src = np.array([[700.0, 500.0], [100.0, 900.0]])
    in_bfr = src @ a_bfr[:, :2].T + a_bfr[:, 2]
    in_bfs = src @ a_bfs[:, :2].T + a_bfs[:, 2]
    np.testing.assert_allclose(in_bfr @ m[:, :2].T + m[:, 2], in_bfs, atol=1e-9)
    angle, _, scale = describe(m)
    assert angle == pytest.approx(0.0) and scale == pytest.approx(0.92 / 0.93)
    assert point_error(m, m) == 0.0


def test_fusion_takes_3d_inside_its_coverage_and_photos_outside():
    impression = disc(100)
    label_3d = np.where(disc(300), 1, 0).astype(np.uint8)
    label_3d[impression] = 3
    label_3d[(np.abs(np.mgrid[0:N, 0:N][1] - C) < 20) & disc(250) & ~impression] = 2   # a green band
    cov_3d = disc(300)
    label_photo = np.where(disc(384), 1, 0).astype(np.uint8)
    label_photo[disc(120)] = 3                           # photos see a larger crater
    cov_photo = disc(384)
    ref = ScanMasks("x3p", "x3p", label_3d, cov_3d, {"detected": True, "start": [C, C], "tip": [C + 150, C]})
    bfs = ScanMasks("bfs", "bfs", label_photo, cov_photo, None)
    bfr = ScanMasks("bfr", "bfr", label_photo.copy(), cov_photo, None)
    eye = np.float32([[1, 0, 0], [0, 1, 0]])
    fused = fuse_case(ref, [bfs, bfr], {"x3p": eye, "bfs": eye, "bfr": eye})
    assert np.array_equal(fused.label[cov_3d], label_3d[cov_3d])                    # 3D inside
    outside = cov_photo & ~cov_3d
    assert (fused.label[outside] == 1).all() and (fused.source[outside] == 2).all()  # photos agree outside
    assert fused.drag["source"] == "3D" and fused.drag["angle_deg"] == pytest.approx(0.0, abs=0.1)
    assert fused.stats["coverage_fused"] > fused.stats["coverage_3d"]
