"""Numbered review sheet: before (original) and after (masks) side by side for every sample.

Each sample gets a number (1-23 AFTE photos, 24-29 NIST photos, 30-35 NIST 3D scans)
printed as a large badge on both panels, so problems can be reported by number.
The number-to-sample index is written next to the sheets as CSV.

Usage:
    python scripts/review_sheet.py --normalized ../cartridge-9mm-normalized --dataset ../cartridge-9mm-baseline \
        --m2 outputs/m2 --m3 outputs/m3 --out outputs/review
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

CANVAS = 1280
CROP = 430
TILE = 330
PAIRS_PER_SHEET = 18


def crop(img: np.ndarray) -> np.ndarray:
    c = CANVAS // 2
    return img[c - CROP:c + CROP, c - CROP:c + CROP]


def badge(img: np.ndarray, number: int) -> None:
    text = str(number)
    font, scale, thick = cv2.FONT_HERSHEY_SIMPLEX, 1.6, 4
    (w, h), _ = cv2.getTextSize(text, font, scale, thick)
    cv2.rectangle(img, (0, 0), (w + 20, h + 20), (0, 220, 255), -1)
    cv2.putText(img, text, (10, h + 10), font, scale, (0, 0, 0), thick, cv2.LINE_AA)


def caption(img: np.ndarray, text: str) -> None:
    h = img.shape[0]
    img[h - 26:h] = (img[h - 26:h] * 0.3).astype(np.uint8)
    cv2.putText(img, text, (6, h - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)


def pair(before: np.ndarray, after: np.ndarray, number: int, name: str) -> np.ndarray:
    tiles = []
    for img, label in ((before, "before"), (after, "after")):
        t = cv2.resize(crop(img), (TILE, TILE), interpolation=cv2.INTER_AREA)
        badge(t, number)
        caption(t, f"{label}: {name[:30]}")
        tiles.append(t)
    return np.hstack([tiles[0], np.full((TILE, 4, 3), 255, np.uint8), tiles[1]])


def sheet(pairs: list[np.ndarray], columns: int) -> np.ndarray:
    blank = np.zeros_like(pairs[0])
    while len(pairs) % columns:
        pairs.append(blank)
    gap_v = np.full((pairs[0].shape[0], 16, 3), 255, np.uint8)
    rows = []
    for i in range(0, len(pairs), columns):
        row = []
        for p in pairs[i:i + columns]:
            row += [p, gap_v]
        rows.append(np.hstack(row[:-1]))
    gap_h = np.full((16, rows[0].shape[1], 3), 255, np.uint8)
    out = []
    for r in rows:
        out += [r, gap_h]
    return np.vstack(out[:-1])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--normalized", type=Path, required=True)
    ap.add_argument("--dataset", type=Path, required=True)
    ap.add_argument("--m2", type=Path, default=Path("outputs/m2"))
    ap.add_argument("--m3", type=Path, default=Path("outputs/m3"))
    ap.add_argument("--out", type=Path, default=Path("outputs/review"))
    ap.add_argument("--index", type=Path, default=None,
                    help="index.csv from normalization_sheet.py: reuse its numbers and groups")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    log = pd.read_csv(args.normalized / "normalization_log.csv")
    if args.index is not None:
        # Same numbers as the normalisation review sheets (other calibers, DEVLOG #46).
        idx = pd.read_csv(args.index)
        ordered = [(r.group, int(r.number), log[log.name == r.name].iloc[0]) for r in idx.itertuples()]
    else:
        afte = log[log.source == "afte"]
        nist_photo = log[(log.source != "afte") & (log.modality == "photo")]
        nist_x3p = log[log.modality == "x3p"]
        ordered, n = [], 0
        for group, rows in (("afte", afte), ("nist", nist_photo), ("nist", nist_x3p)):
            for _, row in rows.iterrows():
                n += 1
                ordered.append((group, n, row))

    index, groups = [], {}
    for group, n, row in ordered:
        results = args.m2 if row.modality == "x3p" else args.m3
        if not (results / row["name"] / "overlay.png").exists():
            print(f"missing result for #{n} {row['name']}")
            continue
        after = cv2.imread(str(results / row["name"] / "overlay.png"))
        if row.modality == "photo":
            original = cv2.imread(str(args.dataset / row.source_path), cv2.IMREAD_COLOR)
            before = cv2.warpAffine(original, np.array(json.loads(row.affine)), (CANVAS, CANVAS),
                                    flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
            kind = "BF-R" if "BF-R" in str(row.get("photo_category", "")) else "photo"
            name = row.firearm if row.source == "afte" else f"{row.specimen} {kind}"
        else:
            before = cv2.cvtColor(cv2.imread(str(args.normalized / row.output_image), cv2.IMREAD_GRAYSCALE),
                                  cv2.COLOR_GRAY2BGR)
            name = f"{row.specimen} 3D"
        result = json.loads((results / row["name"] / "result.json").read_text(encoding="utf-8"))
        groups.setdefault(group, []).append((n, pair(before, after, n, name)))
        index.append({"number": n, "sample": row["name"], "firearm": row.firearm, "specimen": row.specimen,
                      "modality": row.modality, "needs_review": result.get("needs_review"),
                      "review_reasons": "; ".join(result.get("review_reasons", []))})

    for group, items in groups.items():
        per_sheet = PAIRS_PER_SHEET if args.index is not None else len(items)   # 9mm: one sheet per group
        for i in range(0, len(items), per_sheet):
            chunk = items[i:i + per_sheet]
            out = args.out / f"review_{group}_{chunk[0][0]}-{chunk[-1][0]}.png"
            cv2.imwrite(str(out), sheet([p for _, p in chunk], 3))
    pd.DataFrame(index).to_csv(args.out / "review_index.csv", index=False)
    print(pd.DataFrame(index)[["number", "firearm", "specimen", "modality", "needs_review"]].to_string(index=False))


if __name__ == "__main__":
    main()
