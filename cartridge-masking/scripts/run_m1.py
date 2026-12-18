"""Milestone M1: firing-pin impression and firing-pin aperture region on the 3D scans.

Works on the normalised dataset produced by normalize_dataset.py (canonical frame,
primer radius 400 px).

Usage:
    python scripts/run_m1.py --normalized ../cartridge-9mm-normalized --out outputs/m1

Outputs (in --out):
    masks/<name>_fp.png, _fp_crater.png, _fp_extension.png, _aperture.png, _plateau.png
    overlays/<name>_m1.png      hillshade with all outlines (centre crop)
    m1_contact_sheet.png        all overlays
    m1_summary.csv              per-scan measurements and flags
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from cartridge_mask import viz
from cartridge_mask.geometry import Circle
from cartridge_mask.normalize import OUTPUT_SIZE_PX, TARGET_RADIUS_PX
from cartridge_mask.segment3d import segment_aperture_3d, segment_firing_pin_3d

# BGR colours of the M1 overlays (the final layer colours are applied in M2).
C_FP = (255, 255, 0)          # cyan: firing-pin impression outline
C_CRATER = (255, 0, 0)        # blue: inscribed crater circle
C_EXT = (255, 0, 255)         # magenta: extension (drag side)
C_APERTURE = (0, 140, 255)    # orange: aperture region outline
C_FACE = (0, 220, 255)        # yellow: limit of the measured primer face
C_PRIMER = (0, 220, 0)        # green: primer edge (r = 400 px)


def outline(img: np.ndarray, mask: np.ndarray, colour, thickness: int = 2) -> None:
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(img, contours, -1, colour, thickness, cv2.LINE_AA)


def tint(img: np.ndarray, mask: np.ndarray, colour, alpha: float = 0.35) -> None:
    img[mask] = (img[mask] * (1 - alpha) + np.array(colour) * alpha).astype(np.uint8)


def overlay(hillshade: np.ndarray, fp, ap, face_r: float, name: str, lines: list[str], crop: int = 430) -> np.ndarray:
    img = viz.to_bgr(hillshade)
    tint(img, fp.extension_mask, C_EXT)
    tint(img, fp.crater_mask, C_FP, 0.25)
    outline(img, ap.mask, C_APERTURE)
    outline(img, fp.mask, C_FP)
    c = (OUTPUT_SIZE_PX - 1) / 2
    viz.draw_circle(img, Circle(c, c, TARGET_RADIUS_PX), C_PRIMER, 2, centre_mark=False)
    viz.draw_circle(img, Circle(c, c, face_r), C_FACE, 1, centre_mark=False)
    viz.draw_circle(img, Circle(*fp.crater_centre, fp.crater_radius), C_CRATER, 2)
    m = OUTPUT_SIZE_PX // 2
    img = img[m - crop:m + crop, m - crop:m + crop].copy()
    viz.put_lines(img, [(name, viz.COLOUR_TEXT)] + [(s, viz.COLOUR_TEXT) for s in lines], scale=0.6)
    legend = [("cyan: firing-pin impression", C_FP), ("blue: crater (inscribed circle)", C_CRATER),
              ("magenta: extension (drag side)", C_EXT), ("orange: aperture region", C_APERTURE),
              ("yellow: measured face limit", C_FACE), ("green: primer edge r=400", C_PRIMER)]
    viz.put_lines(img, legend, origin=(8, img.shape[0] - 26 * len(legend) + 10), scale=0.55)
    return img


def main() -> None:
    ap_ = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap_.add_argument("--normalized", type=Path, required=True)
    ap_.add_argument("--out", type=Path, default=Path("outputs/m1"))
    args = ap_.parse_args()

    log = pd.read_csv(args.normalized / "normalization_log.csv")
    scans = log[log.modality == "x3p"]
    (args.out / "masks").mkdir(parents=True, exist_ok=True)
    (args.out / "overlays").mkdir(parents=True, exist_ok=True)
    rows, panels = [], []
    for row in scans.itertuples():
        height = cv2.imread(str(args.normalized / row.output_height), cv2.IMREAD_UNCHANGED)
        valid = cv2.imread(str(args.normalized / row.output_valid_mask), cv2.IMREAD_GRAYSCALE) > 0
        hill = cv2.imread(str(args.normalized / row.output_image), cv2.IMREAD_GRAYSCALE)
        face_r = row.face_r * row.scale                  # measured face radius in canonical px
        fp = segment_firing_pin_3d(height, valid, row.canonical_pixel_um)
        ap = segment_aperture_3d(height, valid, fp, row.canonical_pixel_um, face_radius_px=face_r)
        for suffix, m in (("fp", fp.mask), ("fp_crater", fp.crater_mask), ("fp_extension", fp.extension_mask),
                          ("aperture", ap.mask), ("plateau", ap.plateau_mask)):
            cv2.imwrite(str(args.out / "masks" / f"{row.name}_{suffix}.png"), (m * 255).astype(np.uint8))
        reasons = fp.reasons + ap.reasons
        record = {"name": row.name, "specimen": row.specimen, **fp.stats, **ap.stats,
                  "needs_review": bool(reasons), "review_reasons": "; ".join(reasons)}
        rows.append(record)
        lines = [f"FP/primer area {fp.stats['fp_area_to_primer_area']:.3f}, crater r {fp.stats['fp_crater_radius_um']:.0f} um",
                 f"aperture r~{ap.stats['aperture_equiv_radius_um']:.0f} um, plateau +{ap.stats['plateau_height_um']:.0f} um"]
        panel = overlay(hill, fp, ap, face_r, row.name, lines)
        cv2.imwrite(str(args.out / "overlays" / f"{row.name}_m1.png"), panel)
        panels.append(panel)
        print(f"{row.name:40s} " + " ".join(f"{k}={v}" for k, v in record.items() if k not in ("name", "specimen")))

    df = pd.DataFrame(rows)
    df.to_csv(args.out / "m1_summary.csv", index=False)
    cv2.imwrite(str(args.out / "m1_contact_sheet.png"), viz.contact_sheet(panels, columns=3, cell_height=560))
    keys = ["fp_area_to_primer_area", "fp_crater_radius_um", "fp_elongation",
            "aperture_equiv_radius_um", "plateau_height_um"]
    print("\nConsistency over the same firearm (Ruger P95, n=%d):" % len(df))
    for k in keys:
        v = df[k].astype(float)
        print(f"  {k:28s} mean {v.mean():9.3f}  SD {v.std():8.3f}  CV {v.std() / v.mean():6.1%}")


if __name__ == "__main__":
    main()
