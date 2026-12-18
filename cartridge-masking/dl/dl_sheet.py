"""Numbered sheets: original | classical program | U-Net, with the numbers of the review sheets.

For a visual check of the U-Net colouring next to the classical program. The U-Net colouring
comes from dl/run_dl.py: use the cross-validation colouring (--oof, each image coloured by a
model that never saw its cartridge case) to judge the quality; the final model has seen these
169 images in training.

Usage (from cartridge-masking; default paths in dl/dl_paths.py):
    python dl/dl_sheet.py                          # ../dl-data/colour/oof -> ../dl-data/colour/sheets_oof
    python dl/dl_sheet.py --colour ../dl-data/colour/final --out ../dl-data/colour/sheets_final --label "U-Net (final model)"

Output: <out>/<set>_dl_<first>-<last>.jpg, 12 samples per sheet (2 per row).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))   # classical program: annotate
sys.path.insert(0, str(Path(__file__).resolve().parent))
from annotate import SETS, scan_image  # noqa: E402
from dl_paths import COLOUR, DATASET  # noqa: E402
from reviewed_sheet import TILE, tile  # noqa: E402

PER_ROW, ROWS = 2, 6


def blank(text: str = "") -> np.ndarray:
    t = np.full((TILE, TILE, 3), 40, np.uint8)
    cv2.putText(t, text, (10, TILE // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (220, 220, 220), 1, cv2.LINE_AA)
    return t


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--colour", type=Path, default=COLOUR / "oof", help="run_dl.py output, per set")
    ap.add_argument("--out", type=Path, default=COLOUR / "sheets_oof")
    ap.add_argument("--label", default="U-Net (cross-validation)")
    ap.add_argument("--set", choices=sorted(SETS), action="append", help="default: both sets")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    meta = pd.read_csv(DATASET / "meta.csv")
    corrected = set(meta.loc[meta.label_source.str.startswith("review"), "sample"])
    gap_v = np.full((TILE, 4, 3), 255, np.uint8)
    for set_name in args.set or sorted(SETS):
        cfg = SETS[set_name]
        index = pd.read_csv(cfg["index"]).sort_values("number")
        log = pd.read_csv(Path(cfg["normalized"]) / "normalization_log.csv").set_index("name")
        blocks = []
        for e in index.itertuples():
            row = log.loc[e.sample]
            res = Path(cfg["results"]) / ("m3" if row.modality == "photo" else "m2") / e.sample / "overlay.png"
            dl = args.colour / set_name / e.sample / "overlay.png"
            original = cv2.cvtColor(scan_image(row, Path(cfg["normalized"]), Path(cfg["dataset"])), cv2.COLOR_RGB2BGR)
            name = row.firearm if row.source == "afte" else f"{row.specimen} {'3D' if row.modality == 'x3p' else 'photo'}"
            note = "classical (you corrected it)" if e.sample in corrected else "classical (accepted)"
            tiles = [tile(original, str(name)[:34], int(e.number)),
                     tile(cv2.imread(str(res)), note) if res.is_file() else blank("no classical result"),
                     tile(cv2.imread(str(dl)), args.label) if dl.is_file() else blank("no U-Net result")]
            blocks.append((int(e.number), np.hstack([tiles[0], gap_v, tiles[1], gap_v, tiles[2]])))
        width = blocks[0][1].shape[1]
        gap_b = np.full((TILE, 16, 3), 255, np.uint8)
        per_sheet = PER_ROW * ROWS
        for i in range(0, len(blocks), per_sheet):
            chunk = blocks[i:i + per_sheet]
            rows = []
            for j in range(0, len(chunk), PER_ROW):
                pair = [b for _, b in chunk[j:j + PER_ROW]]
                while len(pair) < PER_ROW:
                    pair.append(np.full((TILE, width, 3), 255, np.uint8))
                parts = []
                for p in pair:
                    parts += [p, gap_b]
                rows += [np.hstack(parts[:-1]), np.full((12, PER_ROW * width + 16 * (PER_ROW - 1), 3), 255, np.uint8)]
            out = args.out / f"{set_name}_dl_{chunk[0][0]}-{chunk[-1][0]}.jpg"
            cv2.imwrite(str(out), np.vstack(rows[:-1]), [cv2.IMWRITE_JPEG_QUALITY, 88])
        print(f"{set_name}: {len(blocks)} samples -> {args.out}")


if __name__ == "__main__":
    main()
