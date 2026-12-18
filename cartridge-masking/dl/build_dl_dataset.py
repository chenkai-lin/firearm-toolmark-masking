"""Build the training dataset for the deep-learning route (upload to Kaggle as a private dataset).

For every one of the 169 samples it takes the label the reviewer approved:
  - corrected in napari (``annotate.py --review``): ../dl-data/labels-reviewed/labels/<set>/<sample>.png;
  - otherwise the program's own label, when the review decision is "ok" or empty (accepted on the
    numbered review sheet);
  - samples marked "exclude", marked "fix" but not corrected yet, or "uncertain" are left out.
Coloured parts smaller than 0.1 % of the primer area (about 500 px: brush leftovers and specks) are
merged into the colour around them; the reviewed files themselves are not changed.

Output (default ../dl-data/dataset, zipped to ../dl-data/cartridge-dl-dataset.zip; see dl/dl_paths.py):
    images/<sample>.png    normalised input image (canonical frame 1280 x 1280, primer radius 400 px)
    labels/<sample>.png    label map 0-4 (0 background, 1 breech face, 2 aperture shear,
                           3 firing-pin shear, 4 firing-pin impression)
    meta.csv               one row per sample: set, number, scan type, caliber, firearm, case group,
                           fold (5 folds grouped by cartridge case), label source, drag angle
    code/train_unet.py     the training script
    weights/resnet34-b627a593.pth   torchvision ImageNet weights (so no internet is needed)
    README.md              this dataset's description

Usage (from cartridge-masking):
    python dl/build_dl_dataset.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import subprocess
import time
import urllib.request
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from dl_paths import CACHE, CODE, DATASET, DATASET_ZIP, LABELS_REVIEWED, REPO

PRIMER_RADIUS_PX = 400                       # canonical frame (cartridge_mask.normalize.TARGET_RADIUS_PX)
SPECK_FRACTION = 0.001                       # parts below 0.1 % of the primer area are leftovers
MIN_PART_PX = round(SPECK_FRACTION * math.pi * PRIMER_RADIUS_PX ** 2)    # 503 px
REVIEWED = LABELS_REVIEWED
SETS = {
    "9mm": {"norm": REPO / "cartridge-9mm-normalized", "m2": CODE / "outputs/m2", "m3": CODE / "outputs/m3",
            "index": CODE / "outputs/review/review_index.csv"},
    "other": {"norm": REPO / "cartridge-other-normalized", "m2": CODE / "outputs/m5/m2", "m3": CODE / "outputs/m5/m3",
              "index": CODE / "outputs/m5/review/review_index.csv"},
}
WEIGHTS_URL = "https://download.pytorch.org/models/resnet34-b627a593.pth"
N_FOLDS = 5


def scan_type(r) -> str:
    if r.modality == "x3p":
        return "3D x3p"
    if r.source == "afte":
        return "AFTE photo"
    return "NIST photo BF-R" if r.name.endswith("_photo-bfr") else "NIST photo BF-S"


def drag_angle(line) -> float | None:
    if not line:
        return None
    (x0, y0), (x1, y1) = line
    return round(math.degrees(math.atan2(-(y1 - y0), x1 - x0)) % 360, 1)


def clean_specks(label: np.ndarray, min_px: int = MIN_PART_PX) -> tuple[np.ndarray, int, int]:
    """Merge coloured parts (classes 1-4) smaller than ``min_px`` into the colour around them.

    Each small 8-connected part takes the most common class on its one-pixel border (0 if the
    border is background). Returns (cleaned label, number of parts merged, pixels changed).
    """
    out = label.copy()
    parts = pixels = 0
    kernel = np.ones((3, 3), np.uint8)
    for _ in range(3):                                   # a merge can leave a new small part; repeat
        merged = 0
        for value in range(1, 5):
            k, cc, stats, _ = cv2.connectedComponentsWithStats((out == value).astype(np.uint8), connectivity=8)
            for i in range(1, k):
                x, y, w, h, area = (int(v) for v in stats[i])
                if area >= min_px:
                    continue
                y0, y1, x0, x1 = max(y - 1, 0), min(y + h + 1, out.shape[0]), max(x - 1, 0), min(x + w + 1, out.shape[1])
                window = out[y0:y1, x0:x1]                # a view: writing to it changes ``out``
                part = cc[y0:y1, x0:x1] == i
                ring = cv2.dilate(part.astype(np.uint8), kernel).astype(bool) & ~part
                around = window[ring]
                window[part] = np.bincount(around, minlength=5).argmax() if around.size else 0
                merged += 1
                pixels += area
        parts += merged
        if not merged:
            break
    return out, parts, pixels


def assign_folds(table: pd.DataFrame, n: int, seed: int = 0) -> pd.Series:
    """Whole cartridge cases go to one fold; folds are balanced per scan type and in size."""
    groups = table.groupby("group").agg(size=("sample", "size"), types=("scan_type", lambda s: tuple(sorted(set(s)))))
    groups = groups.sample(frac=1, random_state=seed).sort_values("size", ascending=False, kind="stable")
    count = {f: {} for f in range(n)}
    total = {f: 0 for f in range(n)}
    fold_of = {}
    for g, r in groups.iterrows():
        f = min(range(n), key=lambda k: (sum(count[k].get(t, 0) for t in r.types), total[k], k))
        fold_of[g] = f
        total[f] += r["size"]
        for t in r.types:
            count[f][t] = count[f].get(t, 0) + 1
    return table.group.map(fold_of)


def weights_file(cache: Path) -> Path:
    path = cache / "resnet34-b627a593.pth"
    if not path.is_file():
        cache.mkdir(parents=True, exist_ok=True)
        print(f"downloading {WEIGHTS_URL}")
        urllib.request.urlretrieve(WEIGHTS_URL, path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if not digest.startswith("b627a593"):
        raise SystemExit(f"unexpected checksum for {path}: {digest}")
    return path


def git_version() -> str:
    try:
        return subprocess.run(["git", "describe", "--always", "--dirty"], cwd=REPO, capture_output=True,
                              text=True, check=True).stdout.strip()
    except Exception:
        return "unknown"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=DATASET)
    ap.add_argument("--zip", type=Path, default=DATASET_ZIP)
    ap.add_argument("--decisions", type=Path, default=REVIEWED / "review_index.csv")
    args = ap.parse_args()
    decisions = pd.read_csv(args.decisions, encoding="utf-8-sig") if args.decisions.is_file() else pd.DataFrame()
    decide = {(r.set, int(r.number)): str(r.decision).strip().lower() if isinstance(r.decision, str) else ""
              for r in decisions.itertuples()} if len(decisions) else {}

    if args.out.exists():
        shutil.rmtree(args.out)
    for sub in ("images", "labels", "code", "weights"):
        (args.out / sub).mkdir(parents=True)
    rows, skipped = [], []
    for set_key, s in SETS.items():
        log = pd.read_csv(s["norm"] / "normalization_log.csv").set_index("name")
        index = pd.read_csv(s["index"])
        for e in index.itertuples():
            name, number = e.sample, int(e.number)
            r = log.loc[name]
            decision = decide.get((set_key, number), "")
            res_dir = (s["m3"] if r.modality == "photo" else s["m2"]) / name
            corrected = REVIEWED / "labels" / set_key / f"{name}.png"
            corrected_json = corrected.with_suffix(".json")
            meta_c = json.loads(corrected_json.read_text(encoding="utf-8")) if corrected_json.is_file() else None
            if decision == "exclude":
                skipped.append((set_key, number, name, "excluded by the reviewer"))
                continue
            if meta_c is not None:
                if meta_c.get("status") == "uncertain":
                    skipped.append((set_key, number, name, "marked uncertain in review"))
                    continue
                label_src, source = corrected, f"review: {meta_c.get('status')}"
                angle = drag_angle(meta_c.get("drag_line"))
            elif decision == "fix":
                skipped.append((set_key, number, name, "marked fix but not corrected yet"))
                continue
            else:
                label_src, source = res_dir / "label.png", "program, accepted on the review sheet"
                drag = json.loads((res_dir / "result.json").read_text(encoding="utf-8"))["drag"]
                angle = drag_angle([drag["start"], drag["tip"]]) if drag.get("detected") else None
            shutil.copy2(s["norm"] / r.output_image, args.out / "images" / f"{name}.png")
            label, merged, merged_px = clean_specks(cv2.imread(str(label_src), cv2.IMREAD_UNCHANGED).astype(np.uint8))
            cv2.imwrite(str(args.out / "labels" / f"{name}.png"), label)
            has_drag_part = bool((label == 4).any())
            if has_drag_part != (angle is not None):
                print(f"warning: {set_key} #{number} {name}: "
                      + ("light blue but no drag arrow" if has_drag_part else "drag arrow but no light blue"))
            specimen = r.specimen if isinstance(r.specimen, str) and r.specimen else ""
            group = f"{set_key}:{r.study}:{specimen}" if specimen else f"{set_key}:{name}"
            rows.append({"sample": name, "set": set_key, "number": number, "scan_type": scan_type(r),
                         "caliber": r.caliber, "firearm": r.firearm, "specimen": specimen, "group": group,
                         "label_source": source, "drag_angle_deg": angle, "use": True,
                         "image": f"images/{name}.png", "label": f"labels/{name}.png",
                         "specks_merged": merged, "specks_merged_px": merged_px})
    table = pd.DataFrame(rows)
    table["fold"] = assign_folds(table, N_FOLDS)
    table.to_csv(args.out / "meta.csv", index=False)
    shutil.copy2(CODE / "dl" / "train_unet.py", args.out / "code" / "train_unet.py")
    shutil.copy2(weights_file(CACHE), args.out / "weights" / "resnet34-b627a593.pth")
    counts = table.groupby(["fold", "scan_type"]).size().unstack(fill_value=0)
    (args.out / "README.md").write_text(README.format(
        n=len(table), version=git_version(), min_px=MIN_PART_PX, date=time.strftime("%Y-%m-%d"),
        sources=table.label_source.value_counts().to_string(), folds=counts.to_string(),
        skipped="\n".join(f"  {s} {n} {name}: {why}" for s, n, name, why in skipped) or "  none"), encoding="utf-8")

    args.zip.unlink(missing_ok=True)
    with zipfile.ZipFile(args.zip, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for f in sorted(p for p in args.out.rglob("*") if p.is_file()):
            z.write(f, f"cartridge-dl-dataset/{f.relative_to(args.out).as_posix()}")
    print(f"{len(table)} samples ({len(skipped)} left out) -> {args.zip} ({args.zip.stat().st_size / 2**20:.0f} MB)")
    print(table.label_source.value_counts().to_string())
    print(f"specks merged (parts < {MIN_PART_PX} px): {table.specks_merged.sum()} parts, "
          f"{table.specks_merged_px.sum()} px in {(table.specks_merged > 0).sum()} labels")
    print(counts.to_string())


README = """# Cartridge-case primer labels for training (private)

{n} samples, built {date} from program version {version}.

Each sample: `images/<sample>.png` (normalised image in the canonical frame: 1280 x 1280 px,
primer centred, primer radius 400 px) and `labels/<sample>.png` (one class per pixel:
0 background, 1 breech-face impression, 2 aperture shear, 3 firing-pin shear = round crater,
4 firing-pin impression = dragged part of the crater). The drag direction is in
`meta.csv` (`drag_angle_deg`, degrees counter-clockwise from +x, y up; empty = no drag).

Label sources (the reviewer checked every sample on numbered review sheets):
{sources}

The labels start from the classical program's output, so a comparison against them favours
the classical method; see the project's DEVLOG.

Coloured parts smaller than 0.1 % of the primer area ({min_px} px; brush leftovers and specks)
were merged into the colour around them (`specks_merged`, `specks_merged_px` in `meta.csv`).

Folds: 5, grouped by cartridge case (all scans of one case are in the same fold), balanced by
scan type:
{folds}

Left out:
{skipped}

Data sources: NIST Ballistics Toolmark Research Database (open access) and the AFTE Class
Characteristic file (AFTE's content). Keep this dataset PRIVATE: it is for private study only.

`code/train_unet.py` trains the U-Net; `weights/` holds torchvision's ImageNet ResNet-34 weights.
"""


if __name__ == "__main__":
    main()
