"""Comparison figure: 3D scans displayed with and without interpolated no-data holes.

The NIST Fadul scans have no data on the steep crater walls and along the aperture
edge (black). For display only, the holes inside the measured primer face can be
filled with a smooth biharmonic surface. This script shows both versions, plain and
with the M2 masks, so the user can choose. The masks are the same in both versions.

Usage:
    python scripts/compare_display_fill.py --normalized ../cartridge-9mm-normalized --m2 outputs/m2 --out outputs/display_fill_comparison.png
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from cartridge_mask import compose, viz
from cartridge_mask.normalize import OUTPUT_SIZE_PX
from cartridge_mask.preprocess import fill_holes_for_display, hillshade_u8
from cartridge_mask.segment3d import DragResult

CROP = 360
VERT_EXAG = 2.0


def crop(img: np.ndarray) -> np.ndarray:
    c = OUTPUT_SIZE_PX // 2
    return img[c - CROP:c + CROP, c - CROP:c + CROP].copy()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--normalized", type=Path, required=True)
    ap.add_argument("--m2", type=Path, default=Path("outputs/m2"))
    ap.add_argument("--specimens", nargs="+", default=["Fadul-2-1", "Fadul-F", "Fadul-Y"])
    ap.add_argument("--out", type=Path, default=Path("outputs/display_fill_comparison.png"))
    args = ap.parse_args()

    log = pd.read_csv(args.normalized / "normalization_log.csv").set_index("specimen")
    rows = []
    for spec in args.specimens:
        row = log[log.modality == "x3p"].loc[spec]
        height = cv2.imread(str(args.normalized / row.output_height), cv2.IMREAD_UNCHANGED)
        valid = cv2.imread(str(args.normalized / row.output_valid_mask), cv2.IMREAD_GRAYSCALE) > 0
        result = json.loads((args.m2 / row["name"] / "result.json").read_text(encoding="utf-8"))
        label = cv2.imread(str(args.m2 / row["name"] / "label.png"), cv2.IMREAD_UNCHANGED)
        drag = DragResult(**{k: (tuple(v) if isinstance(v, list) else v) for k, v in result["drag"].items()})
        r_crater = result["firing_pin_impression"]["crater_radius_px"]

        yy, xx = np.mgrid[0:OUTPUT_SIZE_PX, 0:OUTPUT_SIZE_PX]
        c = (OUTPUT_SIZE_PX - 1) / 2
        region = np.hypot(xx - c, yy - c) <= 0.97 * row.face_r * row.scale
        t0 = time.time()
        filled = fill_holes_for_display(height, region)
        seconds = time.time() - t0
        shown = valid | region

        plain_raw = hillshade_u8(height, row.canonical_pixel_um, valid, vert_exag=VERT_EXAG)
        plain_fill = hillshade_u8(filled, row.canonical_pixel_um, shown, vert_exag=VERT_EXAG)
        masks_raw = compose.render_overlay(plain_raw, label, drag, r_crater, nodata=~valid)
        masks_fill = compose.render_overlay(plain_fill, label, drag, r_crater, nodata=~shown)
        tiles = [viz.fit_height(viz.to_bgr(crop(t)), 420) for t in (plain_raw, plain_fill, masks_raw, masks_fill)]
        captions = ["no interpolation (black = no data)", f"interpolated holes (display only, {seconds:.1f} s)",
                    "no interpolation + masks", "interpolated + masks"]
        for t, cap in zip(tiles, captions):
            viz.put_lines(t, [(f"{spec}: {cap}", viz.COLOUR_TEXT)], scale=0.5)
        gap = np.full((420, 6, 3), 255, np.uint8)
        rows.append(np.hstack([tiles[0], gap, tiles[1], gap, tiles[2], gap, tiles[3]]))
        print(f"{spec}: filled {int((region & ~valid).sum())} px in {seconds:.1f} s")
    sheet = np.vstack([np.vstack([r, np.full((6, r.shape[1], 3), 255, np.uint8)]) for r in rows])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(args.out), np.vstack([sheet, compose.legend(sheet.shape[1], True)]))


if __name__ == "__main__":
    main()
