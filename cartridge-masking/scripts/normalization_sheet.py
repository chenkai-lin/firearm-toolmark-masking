"""Numbered review sheets for a normalised dataset (primer detection check).

Each sample's review panel (original + detected circles | normalised image with the
reference primer circle, written by normalize_dataset.py) gets a large number badge.
Sheets are split by group (AFTE photos per caliber, NIST photos, 3D scans) and the
number-to-sample index is written as CSV, so problems can be reported by number.

Usage:
    python scripts/normalization_sheet.py --normalized ../cartridge-other-normalized --out ../cartridge-other-normalized/review_sheets
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

TILE_H = 300
COLUMNS = 4


def badge(img: np.ndarray, number: int, warn: bool) -> None:
    text = str(number)
    (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 1.3, 3)
    colour = (60, 60, 255) if warn else (0, 220, 255)
    cv2.rectangle(img, (0, 0), (w + 16, h + 16), colour, -1)
    cv2.putText(img, text, (8, h + 8), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 0, 0), 3, cv2.LINE_AA)


def tile(panel: np.ndarray, number: int, caption: str, warn: bool) -> np.ndarray:
    t = cv2.resize(panel, (int(panel.shape[1] * TILE_H / panel.shape[0]), TILE_H), interpolation=cv2.INTER_AREA)
    badge(t, number, warn)
    t[-22:] = (t[-22:] * 0.3).astype(np.uint8)
    cv2.putText(t, caption[:70], (6, TILE_H - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    return t


def sheet(tiles: list[np.ndarray]) -> np.ndarray:
    w = max(t.shape[1] for t in tiles)
    tiles = [cv2.copyMakeBorder(t, 0, 0, 0, w - t.shape[1], cv2.BORDER_CONSTANT, value=(0, 0, 0)) for t in tiles]
    while len(tiles) % COLUMNS:
        tiles.append(np.zeros_like(tiles[0]))
    gap_v = np.full((TILE_H, 10, 3), 255, np.uint8)
    rows = []
    for i in range(0, len(tiles), COLUMNS):
        row = []
        for t in tiles[i:i + COLUMNS]:
            row += [t, gap_v]
        rows.append(np.hstack(row[:-1]))
    gap_h = np.full((10, rows[0].shape[1], 3), 255, np.uint8)
    out = []
    for r in rows:
        out += [r, gap_h]
    return np.vstack(out[:-1])


def group_of(row) -> str:
    if row.modality == "x3p":
        return "3d"
    if row.source == "afte":
        return f"afte_{row.caliber}"
    return "nist_photo"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--normalized", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    log = pd.read_csv(args.normalized / "normalization_log.csv")
    log["group"] = [group_of(r) for r in log.itertuples()]
    order = ["afte_40sw", "afte_45acp", "afte_380acp", "nist_photo", "3d"]
    log["group_rank"] = log.group.map({g: i for i, g in enumerate(order)})
    log = log.sort_values(["group_rank", "study", "specimen", "photo_category", "name"]).reset_index(drop=True)
    log["number"] = np.arange(1, len(log) + 1)

    for group, sub in log.groupby("group", sort=False):
        tiles = []
        for r in sub.itertuples():
            panel = cv2.imread(str(args.normalized / "review" / f"{r.name}_review.png"))
            light = {"2d-photo-BF-S": " BF-S", "2d-photo-BF-R": " BF-R (same case, ring light)"}.get(r.photo_category, "")
            caption = f"{r.caliber} {r.firearm} {r.specimen if isinstance(r.specimen, str) else ''}{light}"
            tiles.append(tile(panel, int(r.number), caption, bool(r.needs_review)))
        for k in range(0, len(tiles), 24):                     # at most 24 per sheet
            part = sub.number.iloc[k:k + 24]
            cv2.imwrite(str(args.out / f"{group}_{part.min()}-{part.max()}.png"), sheet(tiles[k:k + 24]))
    log[["number", "group", "name", "caliber", "firearm", "specimen", "photo_category", "needs_review",
         "review_reasons"]].to_csv(args.out / "index.csv", index=False)
    print(log.groupby("group", sort=False).number.agg(["min", "max", "count"]).to_string())


if __name__ == "__main__":
    main()
