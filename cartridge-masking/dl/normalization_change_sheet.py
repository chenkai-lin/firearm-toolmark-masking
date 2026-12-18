"""Numbered sheets of the photos whose primer circle changed between two normalisation runs.

Used after the band centring (DEVLOG #67): the author checks only what changed.
Each tile: the original photo with the old circle (red) and the new circle (green), next to the
new normalised image with the reference circle (green, r = 400 px). The numbers are the ones of
the new run's review sheets (review_sheets/index.csv), so problems can be reported by number.

Usage (from cartridge-masking):
    python dl/normalization_change_sheet.py --old ../dl-data/external/dundee/nist_normalized_v1_face \\
        --new ../dl-data/external/dundee/nist_normalized_v2 --photos ../dl-data/external/dundee/nist_photos
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from normalization_sheet import sheet  # noqa: E402

TILE_H = 300
PER_SHEET = 24
OLD, NEW = (60, 60, 255), (0, 220, 0)


def changes(old_log: pd.DataFrame, new_log: pd.DataFrame, index: pd.DataFrame) -> pd.DataFrame:
    """One row per sample in both runs: centre shift (px and fraction of the new radius), radii."""
    m = new_log.merge(old_log[["name", "primer_cx", "primer_cy", "primer_r", "needs_review"]], on="name",
                      suffixes=("", "_old")).merge(index[["number", "name"]], on="name")
    m["shift_px"] = np.hypot(m.primer_cx - m.primer_cx_old, m.primer_cy - m.primer_cy_old)
    m["shift_rel"] = m.shift_px / m.primer_r
    m["radius_change"] = m.primer_r / m.primer_r_old - 1
    return m.sort_values("number").reset_index(drop=True)


def tile(row, photos: Path, new_dir: Path) -> np.ndarray:
    img = cv2.imread(str(photos / row.source_path), cv2.IMREAD_COLOR)
    k = TILE_H / img.shape[0]
    left = cv2.resize(img, (round(img.shape[1] * k), TILE_H), interpolation=cv2.INTER_AREA)
    for cx, cy, r, colour in ((row.primer_cx_old, row.primer_cy_old, row.primer_r_old, OLD),
                              (row.primer_cx, row.primer_cy, row.primer_r, NEW)):
        c = (round(cx * k), round(cy * k))
        cv2.circle(left, c, round(r * k), colour, 2, cv2.LINE_AA)
        cv2.drawMarker(left, c, colour, cv2.MARKER_CROSS, 14, 2)
    norm = cv2.imread(str(new_dir / row.output_image), cv2.IMREAD_COLOR)
    right = cv2.resize(norm, (TILE_H, TILE_H), interpolation=cv2.INTER_AREA)
    s = TILE_H / norm.shape[0]
    cv2.circle(right, (round((norm.shape[1] - 1) / 2 * s), round((norm.shape[0] - 1) / 2 * s)), round(400 * s), NEW, 1,
               cv2.LINE_AA)
    t = np.hstack([left, np.full((TILE_H, 4, 3), 255, np.uint8), right])
    text = str(int(row.number))
    (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 1.3, 3)
    cv2.rectangle(t, (0, 0), (w + 16, h + 16), (0, 220, 255), -1)
    cv2.putText(t, text, (8, h + 8), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 0, 0), 3, cv2.LINE_AA)
    t[-22:] = (t[-22:] * 0.3).astype(np.uint8)
    caption = f"moved {row.shift_px:.0f} px; r {row.primer_r_old:.0f} -> {row.primer_r:.0f}; {row.study}"
    cv2.putText(t, caption[:80], (6, TILE_H - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    return t


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--old", type=Path, required=True, help="normalised folder of the earlier run")
    ap.add_argument("--new", type=Path, required=True, help="normalised folder of the new run (with review_sheets/)")
    ap.add_argument("--photos", type=Path, required=True, help="folder of the original photos (inventory paths)")
    ap.add_argument("--min-shift", type=float, default=0.02, help="show samples whose centre moved more than this "
                    "fraction of the primer radius (default 0.02, about 18 px at full NIST size)")
    ap.add_argument("--out", type=Path, help="default: <new>/change_sheets")
    args = ap.parse_args()
    out = args.out or args.new / "change_sheets"
    out.mkdir(parents=True, exist_ok=True)
    m = changes(pd.read_csv(args.old / "normalization_log.csv"), pd.read_csv(args.new / "normalization_log.csv"),
                pd.read_csv(args.new / "review_sheets" / "index.csv"))
    m.to_csv(out / "changes.csv", index=False, columns=[
        "number", "name", "study", "photo_category", "primer_cx_old", "primer_cy_old", "primer_r_old", "primer_cx",
        "primer_cy", "primer_r", "shift_px", "shift_rel", "radius_change", "needs_review", "review_reasons"])
    shown = m[m.shift_rel > args.min_shift]
    for old in out.glob("changed_*.png"):
        old.unlink()
    for k in range(0, len(shown), PER_SHEET):
        part = shown.iloc[k:k + PER_SHEET]
        name = f"changed_{int(part.number.iloc[0])}-{int(part.number.iloc[-1])}.png"
        cv2.imwrite(str(out / name), sheet([tile(r, args.photos, args.new) for r in part.itertuples()]))
    print(f"{len(m)} samples; centre moved > {args.min_shift:.0%} of r: {len(shown)}; "
          f"median shift {m.shift_px.median():.1f} px -> {out}")


if __name__ == "__main__":
    main()
