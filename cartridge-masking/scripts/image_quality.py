"""Image-quality measures for every sample, used to explain the known issues.

Per sample (169 in total) the table gives:
    primer_radius_source_px  primer radius in the original image (resolution of the primer)
    upsampling               > 1 when the original was enlarged to the canonical radius of 400 px
    bits_per_pixel           file size per pixel (low for strongly compressed JPEG photos)
    sharpness                variance of the Laplacian on the breech face (0.5-0.95 R) of the
                             normalised photo; low = blurred or flat
    specular_fraction        share of saturated (over-exposed) pixels, e.g. reflections
    measured_fraction        3D only: share of the primer disc the scanner measured
    ring_support, gap_contrast  how clearly the primer edge was found
    program_flag, reasons    the program's own needs_review flag for the masks

Usage:
    python scripts/image_quality.py           -> docs/image_quality.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SETS = [
    {"key": "9mm", "data": ROOT.parent / "cartridge-9mm-baseline", "norm": ROOT.parent / "cartridge-9mm-normalized",
     "index": ROOT / "outputs/review/review_index.csv", "m2": ROOT / "outputs/m2", "m3": ROOT / "outputs/m3"},
    {"key": "other", "data": ROOT.parent / "cartridge-images-v2-other", "norm": ROOT.parent / "cartridge-other-normalized",
     "index": ROOT / "outputs/m5/review/review_index.csv", "m2": ROOT / "outputs/m5/m2", "m3": ROOT / "outputs/m5/m3"},
]
SCAN_TYPES = {"photo": "AFTE photo", "2d-photo-BF-S": "NIST photo BF-S", "2d-photo-BF-R": "NIST photo BF-R",
              "3d-topography-x3p": "NIST 3D x3p"}
R, SIZE = 400, 1280


def scan_type(r) -> str:
    """Scan type from the log; the approved 9mm log (M0) has no photo_category column."""
    if isinstance(getattr(r, "photo_category", None), str):
        return SCAN_TYPES.get(r.photo_category, r.photo_category)
    if r.modality == "x3p":
        return SCAN_TYPES["3d-topography-x3p"]
    if r.source == "afte":
        return SCAN_TYPES["photo"]
    return SCAN_TYPES["2d-photo-BF-R" if r.name.endswith("_photo-bfr") else "2d-photo-BF-S"]


def sharpness(norm_png: Path) -> float:
    img = cv2.imread(str(norm_png), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return float("nan")
    yy, xx = np.mgrid[0:SIZE, 0:SIZE]
    r = np.hypot(xx - (SIZE - 1) / 2, yy - (SIZE - 1) / 2)
    ring = (r >= 0.5 * R) & (r <= 0.95 * R) & (img > 0)
    lap = cv2.Laplacian(img.astype(np.float32), cv2.CV_32F, ksize=3)
    return float(lap[ring].var()) if ring.any() else float("nan")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=ROOT / "docs" / "image_quality.csv")
    args = ap.parse_args()
    rows = []
    for s in SETS:
        log = pd.read_csv(s["norm"] / "normalization_log.csv")
        numbers = pd.read_csv(s["index"]).set_index("sample")["number"].to_dict()
        summaries = pd.concat([pd.read_csv(s["m2"] / "m2_summary.csv"), pd.read_csv(s["m3"] / "m3_summary.csv")])
        summaries = summaries.set_index("name")
        for r in log.itertuples():
            src = s["data"] / r.source_path
            is_3d = r.modality == "x3p"
            summ = summaries.loc[r.name] if r.name in summaries.index else None
            rows.append({
                "set": s["key"], "number": numbers.get(r.name), "sample": r.name,
                "scan_type": scan_type(r), "caliber": r.caliber,
                "firearm": r.firearm, "format": src.suffix.lower().lstrip("."),
                "size_kb": round(src.stat().st_size / 1024),
                "source_width": r.source_width, "source_height": r.source_height,
                "primer_radius_source_px": round(R / r.scale, 1),
                "upsampling": round(r.scale, 2) if r.scale > 1 else 1.0,
                "bits_per_pixel": None if is_3d else round(src.stat().st_size * 8 / (r.source_width * r.source_height), 2),
                "sharpness": None if is_3d else round(sharpness(s["norm"] / r.output_image), 1),
                "specular_fraction": None if is_3d else r.saturated_fraction,
                "measured_fraction": r.primer_disc_valid_fraction if is_3d else None,
                "ring_support": r.ring_inlier_ratio, "gap_contrast": r.gap_contrast,
                "program_flag": bool(summ["needs_review"]) if summ is not None else None,
                "program_reasons": summ["review_reasons"] if summ is not None else None,
                "drag_detected": bool(summ["drag_detected"]) if summ is not None else None,
                "shear_detected": bool(summ["shear_detected"]) if summ is not None else None,
            })
    table = pd.DataFrame(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out, index=False)
    cols = ["primer_radius_source_px", "upsampling", "bits_per_pixel", "sharpness", "specular_fraction",
            "measured_fraction"]
    print(table.groupby("scan_type")[cols].median().round(3).to_string())
    print(f"{len(table)} samples -> {args.out}")


if __name__ == "__main__":
    main()
