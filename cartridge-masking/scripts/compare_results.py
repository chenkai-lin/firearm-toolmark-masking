"""Compare a new run of the pipeline with the author's results.

For every sample of the new run (``<actual>/m2/<name>`` for 3D scans, ``<actual>/m3/<name>``
for photos) the label map is compared pixel by pixel with the author's ``label.png``, and the
firing-pin drag direction with the author's ``result.json``. When present, the evaluation
against the hand labels (``m4/metrics_summary.csv``) and the multi-scan registration table are
compared as well.

Status per sample:
    IDENTICAL   every label pixel and the drag direction are the same
    PASS        at least 99.5 % of the label pixels are the same and the drag direction is
                within 1 degree (small numerical differences, e.g. another operating system)
    DIFFERENT   anything else

Usage (start_here.py calls this for you):
    python scripts/compare_results.py --actual ../my_results/9mm --expected-m2 outputs/m2 \
        --expected-m3 outputs/m3 --expected-m4 outputs/m4 --out ../my_results/9mm/comparison.csv
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

PASS_PIXELS = 0.995
PASS_DRAG_DEG = 1.0


def drag_of(folder: Path) -> tuple[bool, float | None]:
    drag = json.loads((folder / "result.json").read_text(encoding="utf-8")).get("drag") or {}
    return bool(drag.get("detected")), drag.get("angle_deg")


def compare_sample(actual: Path, expected: Path) -> dict:
    a = cv2.imread(str(actual / "label.png"), cv2.IMREAD_UNCHANGED)
    b = cv2.imread(str(expected / "label.png"), cv2.IMREAD_UNCHANGED)
    same = float((a == b).mean()) if a is not None and b is not None and a.shape == b.shape else 0.0
    (found_a, angle_a), (found_b, angle_b) = drag_of(actual), drag_of(expected)
    if found_a and found_b:
        drag_diff = abs((angle_a - angle_b + 180.0) % 360.0 - 180.0)
    else:
        drag_diff = 0.0 if found_a == found_b else None
    if same == 1.0 and drag_diff == 0.0:
        status = "IDENTICAL"
    elif same >= PASS_PIXELS and drag_diff is not None and drag_diff <= PASS_DRAG_DEG:
        status = "PASS"
    else:
        status = "DIFFERENT"
    fmt = lambda found, angle: f"{angle:.1f}" if found else "none"
    return {"pixels_identical_pct": round(100 * same, 3), "drag_this_run_deg": fmt(found_a, angle_a),
            "drag_author_deg": fmt(found_b, angle_b),
            "drag_difference_deg": None if drag_diff is None else round(drag_diff, 2), "status": status}


def compare_tables(actual: Path, expected: Path, key_columns: list[str]) -> float | None:
    """Largest absolute difference between the numeric columns of two tables (None if one is missing).

    Text and true/false columns must be equal; otherwise the difference is reported as infinite.
    """
    if not (actual.is_file() and expected.is_file()):
        return None
    a = pd.read_csv(actual).set_index(key_columns).sort_index()
    b = pd.read_csv(expected).set_index(key_columns).sort_index()
    if not a.index.equals(b.index):
        return float("inf")
    common = [c for c in a.columns if c in b.columns]
    is_number = lambda s: pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s)
    numeric = [c for c in common if is_number(a[c]) and is_number(b[c])]
    for c in (c for c in common if c not in numeric):
        if not a[c].fillna("").astype(str).equals(b[c].fillna("").astype(str)):
            return float("inf")
    diff = (a[numeric] - b[numeric]).abs().to_numpy(dtype=float)
    return float(np.nanmax(diff)) if diff.size and not np.isnan(diff).all() else 0.0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--actual", type=Path, required=True, help="output folder of the new run (contains m2/, m3/)")
    ap.add_argument("--expected-m2", type=Path, help="author's 3D results")
    ap.add_argument("--expected-m3", type=Path, help="author's photo results")
    ap.add_argument("--expected-m4", type=Path, help="author's evaluation against the hand labels")
    ap.add_argument("--expected-multiscan", type=Path, help="author's multi-scan results")
    ap.add_argument("--out", type=Path, required=True, help="CSV file for the per-sample comparison")
    args = ap.parse_args()

    rows = []
    for step, expected_dir in (("m2", args.expected_m2), ("m3", args.expected_m3)):
        actual_dir = args.actual / step
        if not actual_dir.is_dir():
            continue
        for sample in sorted(p for p in actual_dir.iterdir() if (p / "label.png").is_file()):
            row = {"sample": sample.name, "scan": "3D" if step == "m2" else "photo"}
            expected = expected_dir / sample.name if expected_dir else None
            if expected is None or not (expected / "label.png").is_file():
                row["status"] = "NO REFERENCE"
            else:
                row.update(compare_sample(sample, expected))
            rows.append(row)
    table = pd.DataFrame(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out, index=False)

    if len(table):
        with pd.option_context("display.width", 200, "display.max_colwidth", 70, "display.max_rows", 500):
            print(table.to_string(index=False))
        counts = table.status.value_counts().to_dict()
        print("\nSUMMARY " + ", ".join(f"{counts.get(s, 0)} {s.lower()}"
                                        for s in ("IDENTICAL", "PASS", "DIFFERENT", "NO REFERENCE")))
    checks = []
    if args.expected_m4:
        d = compare_tables(args.actual / "m4" / "metrics_summary.csv", args.expected_m4 / "metrics_summary.csv",
                           ["modality", "metric"])
        if d is not None:
            checks.append(("evaluation against the hand labels (m4/metrics_summary.csv)", d))
    if args.expected_multiscan:
        d = compare_tables(args.actual / "multiscan" / "multiscan_registration.csv",
                           args.expected_multiscan / "multiscan_registration.csv", ["case", "scan"])
        if d is not None:
            checks.append(("multi-scan registration (multiscan_registration.csv)", d))
    for what, d in checks:
        verdict = "IDENTICAL" if d == 0 else ("PASS" if d <= 1e-3 else "DIFFERENT")
        print(f"TABLE {verdict}: {what}, largest difference {d:.6g}")


if __name__ == "__main__":
    main()
