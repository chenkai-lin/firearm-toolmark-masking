"""Headless smoke test for scripts/annotate.py (napari window is created offscreen, the event loop is skipped)."""

import json
import os
import sys
from pathlib import Path

import cv2
import pytest

ROOT = Path(__file__).resolve().parents[1]
napari = pytest.importorskip("napari")
pytestmark = pytest.mark.skipif(not (ROOT / "outputs/review/review_index.csv").exists()
                                or not (ROOT.parent / "cartridge-9mm-normalized").exists(),
                                reason="review index / normalised data not available")


def test_annotate_prefill_saves_label_map(tmp_path, monkeypatch):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    monkeypatch.setattr(napari, "run", lambda *a, **k: None)
    monkeypatch.chdir(ROOT)
    sys.path.insert(0, str(ROOT / "scripts"))
    import annotate
    monkeypatch.setattr(sys, "argv", ["annotate.py", "--sample", "30", "--prefill", "--out", str(tmp_path)])
    try:
        annotate.main()
    except Exception as exc:                       # offscreen Qt without OpenGL cannot create the canvas
        if "GLError" in type(exc).__name__ or "OpenGL" in repr(exc):
            pytest.skip(f"no OpenGL in this environment: {exc!r:.80}")
        raise
    name = "nist-fadul_ruger-p95_fadul-2-1_x3p"
    gt = cv2.imread(str(tmp_path / f"{name}_gt.png"), cv2.IMREAD_UNCHANGED)
    pred = cv2.imread(str(ROOT / "outputs/m2" / name / "label.png"), cv2.IMREAD_UNCHANGED)
    assert gt.shape == pred.shape and (gt == pred).all()
    meta = json.loads((tmp_path / f"{name}_gt.json").read_text(encoding="utf-8"))
    assert meta["initialised_from"] == "algorithm" and meta["number"] == 30
    for viewer in list(napari.Viewer._instances):
        viewer.close()
