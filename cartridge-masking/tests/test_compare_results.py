"""Tests for scripts/compare_results.py, the check that start_here.py runs after every pipeline run."""

import importlib.util
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest

_spec = importlib.util.spec_from_file_location(
    "compare_results", Path(__file__).resolve().parents[1] / "scripts" / "compare_results.py")
cr = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cr)


def _result(folder: Path, label: np.ndarray, drag: dict) -> Path:
    folder.mkdir(parents=True)
    cv2.imwrite(str(folder / "label.png"), label)
    (folder / "result.json").write_text(json.dumps({"drag": drag}), encoding="utf-8")
    return folder


def test_sample_status(tmp_path):
    label = np.zeros((100, 100), np.uint8)
    label[20:80, 20:80] = 3
    ref = _result(tmp_path / "ref", label, {"detected": True, "angle_deg": 10.0})
    same = _result(tmp_path / "same", label, {"detected": True, "angle_deg": 10.0})
    assert cr.compare_sample(same, ref)["status"] == "IDENTICAL"
    near_label = label.copy()
    near_label[20, 20:30] = 0                              # 10 of 10 000 pixels differ
    near = _result(tmp_path / "near", near_label, {"detected": True, "angle_deg": 10.5})
    assert cr.compare_sample(near, ref)["status"] == "PASS"
    no_drag = _result(tmp_path / "no_drag", label, {"detected": False, "angle_deg": None})
    assert cr.compare_sample(no_drag, ref)["status"] == "DIFFERENT"


def test_tables_with_true_false_and_text_columns(tmp_path):
    """True/false columns are compared for equality, not subtracted (bug found in the full run, DEVLOG #56)."""
    table = pd.DataFrame({"case": ["x", "y"], "scan": ["s", "s"], "angle_deg": [1.0, 2.0],
                          "trusted": [True, False], "reasons": ["", "low score"]})
    table.to_csv(tmp_path / "ref.csv", index=False)
    table.to_csv(tmp_path / "same.csv", index=False)
    keys = ["case", "scan"]
    assert cr.compare_tables(tmp_path / "same.csv", tmp_path / "ref.csv", keys) == 0.0
    flipped = table.copy()
    flipped.loc[1, "trusted"] = True
    flipped.to_csv(tmp_path / "flipped.csv", index=False)
    assert cr.compare_tables(tmp_path / "flipped.csv", tmp_path / "ref.csv", keys) == float("inf")
    shifted = table.copy()
    shifted.loc[0, "angle_deg"] = 1.25
    shifted.to_csv(tmp_path / "shifted.csv", index=False)
    assert cr.compare_tables(tmp_path / "shifted.csv", tmp_path / "ref.csv", keys) == pytest.approx(0.25)
    assert cr.compare_tables(tmp_path / "missing.csv", tmp_path / "ref.csv", keys) is None
