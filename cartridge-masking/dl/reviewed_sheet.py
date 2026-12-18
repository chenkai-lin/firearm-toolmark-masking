"""Check sheets for the reviewed labels: original | program | reviewed | changes, per corrected sample.

For a second look at the napari corrections (deep-learning route) before the training set is
built. Every row shows the sample number of the review sheets, the original image, the
classical program's result, the reviewed label with its arrow, and the changed pixels (white)
on the darkened image.

Usage (from cartridge-masking):
    python dl/reviewed_sheet.py                      # all corrected samples of both sets
    python dl/reviewed_sheet.py --set other --all    # also the accepted ones (equal to the program)

Output: ../dl-data/labels-reviewed/check_sheets/<set>_check_<first>-<last>.jpg
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))   # classical program: annotate
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from annotate import CANVAS, REVIEW_OUT, SETS, scan_image  # noqa: E402
from cartridge_mask import compose  # noqa: E402
from cartridge_mask.segment3d import DragResult  # noqa: E402

CROP = 430
TILE = 300
ROWS_PER_SHEET = 8
CAPTIONS = ("original", "program", "reviewed", "changes")


def crop(img: np.ndarray) -> np.ndarray:
    c = CANVAS // 2
    return img[c - CROP:c + CROP, c - CROP:c + CROP]


def drag_from_line(line) -> DragResult | None:
    if not line:
        return None
    (x0, y0), (x1, y1) = line
    angle_image = math.degrees(math.atan2(y1 - y0, x1 - x0)) % 360
    return DragResult(True, round((360 - angle_image) % 360, 1), round(angle_image, 1), (x0, y0), (x1, y1),
                      0.0, 0.0, 1.0, [])


def tile(img: np.ndarray, text: str, number: int | None = None) -> np.ndarray:
    t = cv2.resize(crop(img), (TILE, TILE), interpolation=cv2.INTER_AREA)
    t[TILE - 24:] = (t[TILE - 24:] * 0.3).astype(np.uint8)
    cv2.putText(t, text, (6, TILE - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    if number is not None:
        s = str(number)
        (w, h), _ = cv2.getTextSize(s, cv2.FONT_HERSHEY_SIMPLEX, 1.3, 3)
        cv2.rectangle(t, (0, 0), (w + 16, h + 16), (0, 220, 255), -1)
        cv2.putText(t, s, (8, h + 8), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 0, 0), 3, cv2.LINE_AA)
    return t


def sample_row(entry, row, cfg: dict, record: dict, label: np.ndarray) -> np.ndarray:
    norm = Path(cfg["normalized"])
    res = Path(cfg["results"]) / ("m3" if row.modality == "photo" else "m2") / entry["sample"]
    original = cv2.cvtColor(scan_image(row, norm, Path(cfg["dataset"])), cv2.COLOR_RGB2BGR)
    program_overlay = cv2.imread(str(res / "overlay.png"))
    program = cv2.imread(str(res / "label.png"), cv2.IMREAD_UNCHANGED).astype(np.uint8)
    gray = cv2.imread(str(norm / row.output_image), cv2.IMREAD_GRAYSCALE)
    valid = cv2.imread(str(norm / row.output_valid_mask), cv2.IMREAD_GRAYSCALE) > 0
    crater_r = math.sqrt(max(int((label == 3).sum()), 1) / math.pi)
    reviewed = compose.render_overlay(gray, label, drag_from_line(record.get("drag_line")), crater_r, nodata=~valid)
    changed = label != program
    diff = (cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR) * 0.35).astype(np.uint8)
    diff[changed] = (255, 255, 255)
    name = row.firearm if row.source == "afte" else f"{row.specimen} {'3D' if row.modality == 'x3p' else 'photo'}"
    texts = (f"{name}"[:34], "program", f"reviewed: {record['status']}",
             f"{int(changed.sum())} px" + (", arrow changed" if record.get("drag_changed") else ""))
    tiles = [tile(img, txt, int(entry.number) if i == 0 else None)
             for i, (img, txt) in enumerate(zip((original, program_overlay, reviewed, diff), texts))]
    gap = np.full((TILE, 4, 3), 255, np.uint8)
    return np.hstack([tiles[0], gap, tiles[1], gap, tiles[2], gap, tiles[3]])


def header(width: int) -> np.ndarray:
    h = np.full((30, width, 3), 255, np.uint8)
    for i, text in enumerate(CAPTIONS):
        cv2.putText(h, text, (i * (TILE + 4) + 8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 1, cv2.LINE_AA)
    return h


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", choices=sorted(SETS), action="append", help="default: both sets")
    ap.add_argument("--all", action="store_true", help="include the accepted samples too")
    ap.add_argument("--out", type=Path, default=REVIEW_OUT.parent / "check_sheets")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for set_name in args.set or sorted(SETS):
        cfg = SETS[set_name]
        index = pd.read_csv(cfg["index"]).sort_values("number")
        log = pd.read_csv(Path(cfg["normalized"]) / "normalization_log.csv").set_index("name")
        rows = []
        for entry in index.itertuples():
            js = REVIEW_OUT / set_name / f"{entry.sample}.json"
            if not js.exists():
                continue
            record = json.loads(js.read_text(encoding="utf-8"))
            if record["status"] == "accepted" and not args.all:
                continue
            label = cv2.imread(str(js.with_suffix(".png")), cv2.IMREAD_UNCHANGED).astype(np.uint8)
            rows.append((int(entry.number), sample_row(pd.Series(entry._asdict()),
                                                        log.loc[entry.sample], cfg, record, label)))
        for i in range(0, len(rows), ROWS_PER_SHEET):
            chunk = rows[i:i + ROWS_PER_SHEET]
            width = chunk[0][1].shape[1]
            parts = [header(width)]
            for _, r in chunk:
                parts += [r, np.full((10, width, 3), 255, np.uint8)]
            out = args.out / f"{set_name}_check_{chunk[0][0]}-{chunk[-1][0]}.jpg"
            cv2.imwrite(str(out), np.vstack(parts[:-1]), [cv2.IMWRITE_JPEG_QUALITY, 90])
            print(out)
        print(f"{set_name}: {len(rows)} samples")


if __name__ == "__main__":
    main()
