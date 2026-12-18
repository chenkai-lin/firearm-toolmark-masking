"""Regression test: primer circles must stay as approved at the M0 review (2026-11-20).

The reference values in tests/data/m0_approved_primers.csv were checked visually
by the user. This test re-runs detection on a subset of samples, including the four
nickel cases whose double dark ring makes the gap choice sensitive to the prior
(DEVLOG #18), and fails if any circle moves by more than 1 px.

Skipped automatically when the baseline dataset is not next to this project.

The second test runs the dataset script itself (``normalize_dataset.process``) with the
9mm setting ``--nist-photo-scale ignore`` on the six NIST photos. The detector test above
calls ``detect_primer_photo`` without a photo scale, so it did not cover the script path,
which passes the known NIST scale by default (DEVLOG #55).
"""

import importlib.util
from pathlib import Path

import cv2
import pandas as pd
import pytest

from cartridge_mask.io_x3p import read_x3p
from cartridge_mask.preprocess import to_gray_float
from cartridge_mask.primer import detect_primer_photo, detect_primer_x3p

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT.parent / "cartridge-9mm-baseline"
APPROVED = pd.read_csv(Path(__file__).with_name("data") / "m0_approved_primers.csv")
SUBSET = [
    "afte_glock-48_559", "afte_polymer-80-pf940c_570", "afte_ruger-security-9_584", "afte_girsan-mc28-sa_586",
    "afte_benelli-b76_110", "afte_norinco-77b_289", "afte_ruger-speed-six_307",
    "nist-fadul_ruger-p95_fadul-2-1_photo", "nist-fadul_ruger-p95_fadul-5-1_photo",
] + [n for n in APPROVED.name if n.endswith("_x3p")]

pytestmark = [
    pytest.mark.dataset,
    pytest.mark.skipif(not DATASET.exists(), reason="baseline dataset not available"),
]


def _source(ref) -> Path:
    """Path of the sample's source file; skip if this package does not include it (e.g. a checkout with sample data only)."""
    path = DATASET / ref.source_path
    if not path.is_file():
        pytest.skip(f"{ref.source_path} is not included in this package")
    return path


@pytest.mark.parametrize("name", SUBSET)
def test_primer_circle_unchanged(name):
    ref = APPROVED.set_index("name").loc[name]
    path = _source(ref)
    if ref.framing == "x3p":
        det = detect_primer_x3p(read_x3p(path), caliber=ref.caliber)
    else:
        det = detect_primer_photo(to_gray_float(cv2.imread(str(path))), ref.framing, caliber=ref.caliber)
    assert det.primer.cx == pytest.approx(ref.primer_cx, abs=1.0)
    assert det.primer.cy == pytest.approx(ref.primer_cy, abs=1.0)
    assert det.primer.r == pytest.approx(ref.primer_r, abs=1.0)


def _load_normalize_script():
    spec = importlib.util.spec_from_file_location("normalize_dataset", ROOT / "scripts" / "normalize_dataset.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


NIST_PHOTOS = [n for n in APPROVED.name if n.startswith("nist-") and n.endswith("_photo")]


@pytest.mark.parametrize("name", NIST_PHOTOS)
def test_dataset_script_reproduces_approved_nist_photo(name, tmp_path):
    """The 9mm command (--nist-photo-scale ignore) gives the approved circle, which fixes the transform."""
    ref = APPROVED.set_index("name").loc[name]
    _source(ref)
    row = next(r for r in pd.read_csv(DATASET / "inventory.csv").itertuples() if r.path == ref.source_path)
    record, _, _ = _load_normalize_script().process(row, DATASET, tmp_path, use_photo_scale=False)
    assert record["name"] == name
    assert (record["primer_cx"], record["primer_cy"], record["primer_r"]) == pytest.approx(
        (ref.primer_cx, ref.primer_cy, ref.primer_r), abs=0.01)
