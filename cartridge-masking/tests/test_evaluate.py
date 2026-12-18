"""Smoke test for scripts/evaluate.py with a synthetic annotation folder."""

import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
NORMALIZED = ROOT.parent / "cartridge-9mm-normalized"
SAMPLE = "nist-fadul_ruger-p95_fadul-2-1_x3p"

pytestmark = pytest.mark.skipif(not (NORMALIZED.exists() and (ROOT / "outputs/m2" / SAMPLE).exists()),
                                reason="normalised data / M2 outputs not available")


def test_evaluate_scores_identical_and_shifted_annotations(tmp_path):
    pred = cv2.imread(str(ROOT / "outputs/m2" / SAMPLE / "label.png"), cv2.IMREAD_UNCHANGED)
    ann = tmp_path / "annotations"
    ann.mkdir()
    cv2.imwrite(str(ann / f"{SAMPLE}_gt.png"), pred)                      # perfect annotation
    result = json.loads((ROOT / "outputs/m2" / SAMPLE / "result.json").read_text(encoding="utf-8"))
    sx, sy = result["drag"]["start"]
    tx, ty = result["drag"]["tip"]
    (ann / f"{SAMPLE}_gt.json").write_text(json.dumps({"number": 30, "drag_line": [[sx, sy], [tx, ty]],
                                                      "initialised_from": "test"}), encoding="utf-8")
    out = tmp_path / "m4"
    subprocess.run([sys.executable, str(ROOT / "scripts/evaluate.py"), "--annotations", str(ann),
                    "--normalized", str(NORMALIZED), "--results", str(ROOT / "outputs"), "--out", str(out)],
                   check=True, cwd=ROOT)
    df = pd.read_csv(out / "metrics_per_sample.csv")
    assert df.primer_total_iou.iloc[0] == pytest.approx(1.0)
    assert df.breech_face_impression_iou.iloc[0] == pytest.approx(1.0)
    assert df.drag_presence_ok.iloc[0]
    assert df.drag_angle_error_deg.iloc[0] < 8          # arrow = weighted mean direction, tip = farthest point

    shifted = np.roll(pred, 20, axis=1)                                     # 20 px shift: IoU must drop
    cv2.imwrite(str(ann / f"{SAMPLE}_gt.png"), shifted)
    subprocess.run([sys.executable, str(ROOT / "scripts/evaluate.py"), "--annotations", str(ann),
                    "--normalized", str(NORMALIZED), "--results", str(ROOT / "outputs"), "--out", str(out)],
                   check=True, cwd=ROOT)
    df = pd.read_csv(out / "metrics_per_sample.csv")
    assert 0.5 < df.primer_total_iou.iloc[0] < 1.0
    assert (out / f"{SAMPLE}_eval.png").exists()
