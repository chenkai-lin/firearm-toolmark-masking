"""Unseen firearms: the classical program and the U-Net against the Dundee masks and published models.

The photos: NIST photos from 10 studies that neither of our methods ever saw (Hamby Hi-Point C9,
Weller P95, Cary Ruger P89, DeKinder Sig P226, NBIDE, and the FBI PopStat Colt, Glock, Ruger,
S&W and Sig Sauer collections). They are the Dundee test photos of these studies
(dl/download_nist_photos.py).

Pipeline:
  dl/nist_unseen_inventory.py -> scripts/normalize_dataset.py -> scripts/run_m3.py (classical)
  and dl/run_dl.py --model (U-Net, final model) -> this script.

Reference: the Dundee firing-pin circle, drawn by hand around the round crater (Mookiah et al.
2025, CC BY 4.0). It is compared with our class 3, as in compare_dl.py comparison 8.

Also scored, on the same photos: the published predictions of the paper's UNet, Dense UNet and
DeepLabv3+, both raw and post-processed (DOI 10.15132/10000268).

Every mask (512 x 512 for the whole photo) is stretched back to the photo and moved into our
canonical frame with the photo's normalisation transform. Then all methods are scored in one
frame with one measure. The scores of the published models are also given in their own frame
(the whole photo at 512 px), to show that the change of frame does not change them.

Caveat: Dundee split its data per image. Their models were trained on other photos of the same
studies and firearms (often the other lighting of the same case). Our methods saw none of these
studies, so the comparison favours the published models.

Usage (from cartridge-masking):
    python dl/compare_unseen.py
Outputs (default ../dl-data/unseen/compare): per_photo.csv (with the review-sheet numbers),
summary.md, examples.png (one photo per study), sheets/unseen_<first>-<last>.jpg (every photo,
numbered as in the normalisation review sheets).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare_dl import bootstrap_ci, centroid, markdown  # noqa: E402
from dl_paths import COMPARE, DUNDEE, UNSEEN  # noqa: E402
from dundee import CITATION, PREDICTIONS, mask_index, name_key  # noqa: E402
from normalization_sheet import badge  # noqa: E402

CANVAS = 1280
TILE, CROP = 300, 430                  # sheet tiles: the centre 860 px of the canonical frame, at 300 px
PER_SHEET, PER_ROW = 12, 2
WHITE, CRATER_TINT = (255, 255, 255), (216, 86, 186)
LOW_IOU = 0.5
OURS = {"classical": "classical", "U-Net (ours)": "unet"}
PUBLISHED = {"Deeplabv3Plus": "DeepLabv3+", "Dense UNet": "Dense UNet", "UNet": "UNet"}
KINDS = {"FPA_Post-processing": "post-processed", "FPA": "raw"}


def prediction_index(root: Path) -> dict[tuple[str, str], Path]:
    """(method label, name key) -> published firing-pin prediction file."""
    out = {}
    for folder, model in PUBLISHED.items():
        for kind, kind_label in KINDS.items():
            for f in (root / folder / kind).glob("*.png"):
                stem = re.sub(r"^FPA(_Post-processin[g]?)?_", "", f.stem)
                if stem:
                    out[(f"{model} ({kind_label}, published)", name_key(stem))] = f
    return out


def to_canonical(mask_file: Path, w: int, h: int, affine: np.ndarray) -> np.ndarray:
    m = cv2.resize(cv2.imread(str(mask_file), cv2.IMREAD_GRAYSCALE), (w, h), interpolation=cv2.INTER_NEAREST)
    return cv2.warpAffine(m, affine, (CANVAS, CANVAS), flags=cv2.INTER_NEAREST) > 127


def iou(a: np.ndarray, b: np.ndarray) -> float:
    u = int((a | b).sum())
    return float((a & b).sum() / u) if u else float("nan")


def score(pred: np.ndarray, ref: np.ndarray) -> dict:
    (px, py), (rx, ry) = centroid(pred), centroid(ref)
    return {"crater_iou": iou(pred, ref), "detected": bool(pred.any()),
            "centre_offset_px": float(np.hypot(px - rx, py - ry)) if pred.any() else float("nan"),
            "radius_ratio": float(np.sqrt(pred.sum() / ref.sum())) if ref.any() else float("nan")}


def reference_level() -> str:
    """Mean crater IoU of each method against the Dundee circles on our own 49 NIST photos (compare_dl.py)."""
    f = COMPARE / "dundee_crater.csv"
    if not f.is_file():
        return "(run dl/compare_dl.py first)"
    d = pd.read_csv(f).groupby("method").crater_iou.mean()
    return ", ".join(f"{m} {v:.3f}" for m, v in d.items())


def table(df: pd.DataFrame, by: str | None, methods: list[str]) -> pd.DataFrame:
    rows = []
    for m in methods:
        part = df[df.method == m]
        groups = [(k, g) for k, g in part.groupby(by)] if by else []
        for name, g in groups + [("all", part)]:
            lo, hi = bootstrap_ci(g, "crater_iou")
            rows.append({"method": m, by or "subset": name, "n": len(g), "crater IoU": g.crater_iou.mean(),
                         "95% CI": f"{lo:.3f}-{hi:.3f}" if not np.isnan(lo) else "",
                         "IoU >= 0.8": (g.crater_iou >= 0.8).mean(), "missed (no crater)": int((~g.detected).sum()),
                         "median centre offset (px)": g.centre_offset_px.median()})
    return pd.DataFrame(rows)


def wide(df: pd.DataFrame, by: str, methods: list[str]) -> pd.DataFrame:
    t = df[df.method.isin(methods)].pivot_table(index=by, columns="method", values="crater_iou", aggfunc="mean")
    t.insert(0, "n photos", df[df.method == methods[0]].groupby(by).size())
    return t[["n photos"] + [m for m in methods if m in t]].reset_index()


def paired(df: pd.DataFrame, pairs: list[tuple[str, str]]) -> pd.DataFrame:
    out = []
    for a, b in pairs:
        w = df.pivot_table(index=["photo", "group"], columns="method", values="crater_iou").dropna(subset=[a, b]).reset_index()
        w["d"] = w[a] - w[b]
        lo, hi = bootstrap_ci(w, "d")
        out.append({"A": a, "B": b, "n": len(w), "mean A": w[a].mean(), "mean B": w[b].mean(),
                    "A minus B": w.d.mean(), "95% CI": f"{lo:+.3f} to {hi:+.3f}",
                    "A better (> 0.02)": str(int((w.d > 0.02).sum())), "B better (> 0.02)": str(int((w.d < -0.02).sum()))})
    return pd.DataFrame(out)


def low_scores(df: pd.DataFrame, methods: list[str], numbered: bool) -> pd.DataFrame:
    """Photos where the U-Net or the classical program (methods[:2]) scores below LOW_IOU."""
    key = "number" if numbered else "photo"
    w = df[df.method.isin(methods)].pivot_table(index=[key, "study_key", "lighting"], columns="method",
                                                values="crater_iou").reset_index()
    low = w[(w[methods[:2]] < LOW_IOU).any(axis=1)].sort_values(key)
    if numbered:
        low[key] = low[key].astype(int)
    return low[[key, "study_key", "lighting"] + [m for m in methods if m in low]]


def self_flags(df: pd.DataFrame, m3_summary: Path) -> str:
    """How many of the classical program's low scores it flagged for review itself (run_m3.py needs_review)."""
    if not m3_summary.is_file():
        return ""
    flags = pd.read_csv(m3_summary).set_index("name").needs_review.astype(bool)
    iou_ = df[df.method == "classical"].set_index("photo").crater_iou
    low = iou_[iou_ < LOW_IOU].index
    return (f"The classical program flagged {int(flags.reindex(low, fill_value=False).sum())} of its {len(low)} "
            f"photos below {LOW_IOU} for review itself; it flags {flags.mean():.0%} of all photos.")


def framed(img: np.ndarray, text: str) -> np.ndarray:
    """Centre of a canonical image (out to 1.075 primer radii) as a tile with a caption bar."""
    c = CANVAS // 2
    t = cv2.resize(img[c - CROP:c + CROP, c - CROP:c + CROP], (TILE, TILE), interpolation=cv2.INTER_AREA)
    t[TILE - 24:] = (t[TILE - 24:] * 0.3).astype(np.uint8)
    cv2.putText(t, text, (6, TILE - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.45, WHITE, 1, cv2.LINE_AA)
    return t


def outlined(img: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """The Dundee firing-pin circle drawn as a white outline."""
    out = img.copy()
    cnts, _ = cv2.findContours(ref.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(out, cnts, -1, WHITE, 3)
    return out


def tinted(img: np.ndarray, mask: np.ndarray) -> np.ndarray:
    tint = img.copy()
    tint[mask] = CRATER_TINT
    return cv2.addWeighted(img, 0.55, tint, 0.45, 0)


def hstack(tiles: list[np.ndarray], gap: int = 4) -> np.ndarray:
    out = []
    for t in tiles:
        out += [t, np.full((t.shape[0], gap, 3), 255, np.uint8)]
    return np.hstack(out[:-1])


def examples(per: pd.DataFrame, log: pd.DataFrame, norm_dir: Path, out: Path, deeplab: str) -> None:
    """Per study the photo where the U-Net and the classical program differ most: four panels."""
    shown = ["classical", "U-Net (ours)", deeplab]
    piv = per.pivot_table(index=["photo", "study_key"], columns="method", values="crater_iou").reset_index()
    if not all(m in piv for m in shown):
        return
    piv = piv.dropna(subset=shown)                # photos scored by all three
    piv["gap"] = (piv["U-Net (ours)"] - piv["classical"]).abs()
    picks = piv.sort_values("gap", ascending=False).drop_duplicates("study_key").sort_values("study_key")
    rows = []
    for p in picks.itertuples():
        row = log.loc[p.photo]
        base = cv2.cvtColor(cv2.imread(str(norm_dir / row.output_image), cv2.IMREAD_GRAYSCALE), cv2.COLOR_GRAY2BGR)
        ref = np.load(out / "_masks" / f"{p.photo}.npz")
        tiles = [framed(base, f"{p.study_key}: {row.specimen}"[:36])]
        for label, key in (("classical", "classical"), ("U-Net (ours)", "unet"), (deeplab, "deeplab")):
            score_ = per[(per.photo == p.photo) & (per.method == label)].crater_iou.iloc[0]
            tiles.append(framed(outlined(tinted(base, ref[key]), ref["gt"]), f"{label.split(' (')[0]} {score_:.2f}"))
        rows += [hstack(tiles), np.full((8, 4 * TILE + 12, 3), 255, np.uint8)]
    if rows:
        cv2.imwrite(str(out / "examples.png"), np.vstack(rows[:-1]))


def numbered_sheets(per: pd.DataFrame, log: pd.DataFrame, norm_dir: Path, ours: dict[str, Path], out: Path,
                    deeplab: str, index: pd.DataFrame) -> int:
    """Every photo in the order of the review sheets, with their numbers (red badge: normalisation flagged).

    Panels: the normalised photo | classical program | U-Net (both with all their layers) |
    published DeepLabv3+ crater (tinted). The white outline is the Dundee firing-pin circle; the
    captions give the crater IoU against it.
    """
    folder = out / "sheets"
    folder.mkdir(exist_ok=True)
    for old in folder.glob("unseen_*.jpg"):
        old.unlink()
    iou_of = per.set_index(["photo", "method"]).crater_iou
    strips = []
    for e in index.sort_values("number").itertuples():
        f = out / "_masks" / f"{e.name}.npz"
        if not f.is_file():
            continue
        row, ref = log.loc[e.name], np.load(f)
        meta = per[per.photo == e.name].iloc[0]
        base = cv2.cvtColor(cv2.imread(str(norm_dir / row.output_image), cv2.IMREAD_GRAYSCALE), cv2.COLOR_GRAY2BGR)
        first = framed(outlined(base, ref["gt"]), f"{meta.study_key} {meta.lighting}"[:36])
        badge(first, int(e.number), bool(row.needs_review))
        tiles = [first]
        for label, key in (("classical", "classical"), ("U-Net (ours)", "unet")):
            f = ours[key] / e.name / "overlay.png"
            overlay = cv2.imread(str(f), cv2.IMREAD_COLOR) if f.is_file() else None
            if overlay is None or (e.name, label) not in iou_of:
                tiles.append(framed(np.full((CANVAS, CANVAS, 3), 40, np.uint8), f"{label}: no result"))
                continue
            tiles.append(framed(outlined(overlay, ref["gt"]), f"{label.split(' (')[0]} {iou_of[(e.name, label)]:.2f}"))
        if "deeplab" in ref.files and (e.name, deeplab) in iou_of:
            tiles.append(framed(outlined(tinted(base, ref["deeplab"]), ref["gt"]),
                                f"DeepLabv3+ (published) {iou_of[(e.name, deeplab)]:.2f}"))
        else:
            tiles.append(framed(base.copy(), "DeepLabv3+: no prediction"))
        strips.append((int(e.number), hstack(tiles)))
    blank = np.zeros_like(strips[0][1]) if strips else None
    for k in range(0, len(strips), PER_SHEET):
        part = strips[k:k + PER_SHEET]
        imgs = [s for _, s in part] + [blank] * (-len(part) % PER_ROW)
        rows = [hstack(imgs[i:i + PER_ROW], gap=12) for i in range(0, len(imgs), PER_ROW)]
        gap = np.full((12, rows[0].shape[1], 3), 255, np.uint8)
        sheet = np.vstack([x for r in rows for x in (r, gap)][:-1])
        cv2.imwrite(str(folder / f"unseen_{part[0][0]}-{part[-1][0]}.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 90])
    return len(strips)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--normalized", type=Path, default=DUNDEE / "nist_normalized")
    ap.add_argument("--photos", type=Path, default=DUNDEE / "nist_photos", help="with inventory.csv")
    ap.add_argument("--classical", type=Path, default=UNSEEN / "classical", help="run_m3.py output")
    ap.add_argument("--unet", type=Path, default=UNSEEN / "unet", help="run_dl.py --model output")
    ap.add_argument("--out", type=Path, default=UNSEEN / "compare")
    ap.add_argument("--index", type=Path, help="numbers of the normalisation review sheets "
                    "(default: <normalized>/review_sheets/index.csv)")
    args = ap.parse_args()
    (args.out / "_masks").mkdir(parents=True, exist_ok=True)
    log = pd.read_csv(args.normalized / "normalization_log.csv").set_index("name")
    index_file = args.index or args.normalized / "review_sheets" / "index.csv"
    index = pd.read_csv(index_file)[["number", "name"]] if index_file.is_file() else None
    inv = pd.read_csv(args.photos / "inventory.csv").set_index("path")
    gt_index = {name_key(n): f for (n, kind), (f, _) in mask_index().items() if kind == "FiringPin"}
    pred_index = prediction_index(PREDICTIONS)
    pub_methods = sorted({m for m, _ in pred_index})
    deeplab = "DeepLabv3+ (post-processed, published)"

    rows, skipped = [], []
    for name, row in log.iterrows():
        meta = inv.loc[row.source_path]
        key = name_key(meta.dundee_name)
        if key not in gt_index:
            skipped.append((name, "no Dundee firing-pin mask"))
            continue
        affine = np.array(json.loads(row.affine))
        w, h = int(meta.width), int(meta.height)
        gt = to_canonical(gt_index[key], w, h, affine)
        base = {"photo": name, "group": meta.cartridge_id, "study_key": meta.study_key,
                "lighting": "BF-R" if "BF-R" in row.photo_category else "BF-S",
                "firearm": meta.firearm_model, "caliber": meta.caliber, "firing_pin_class": meta.firing_pin_class,
                "normalisation": "flagged" if row.needs_review else "ok", "dundee_name": meta.dundee_name}
        masks = {"gt": gt}
        for label, folder in OURS.items():
            f = getattr(args, folder) / name / "label.png"                # args.classical, args.unet
            if not f.is_file():
                skipped.append((name, f"no {label} result"))
                continue
            pred = cv2.imread(str(f), cv2.IMREAD_UNCHANGED) == 3
            masks[folder] = pred
            rows.append({**base, "method": label, "frame": "canonical", **score(pred, gt)})
        for m in pub_methods:
            if (m, key) not in pred_index:
                continue
            pred = to_canonical(pred_index[(m, key)], w, h, affine)
            if m == deeplab:
                masks["deeplab"] = pred
            rows.append({**base, "method": m, "frame": "canonical", **score(pred, gt)})
            native_pred = cv2.imread(str(pred_index[(m, key)]), cv2.IMREAD_GRAYSCALE) > 127
            native_gt = cv2.imread(str(gt_index[key]), cv2.IMREAD_GRAYSCALE) > 127
            rows.append({**base, "method": m, "frame": "native 512 px", **score(native_pred, native_gt)})
        np.savez_compressed(args.out / "_masks" / f"{name}.npz", **{k: v for k, v in masks.items()})
    per = pd.DataFrame(rows)
    if index is not None:
        per.insert(0, "number", per.photo.map(index.set_index("name").number))
    per.to_csv(args.out / "per_photo.csv", index=False)
    can = per[per.frame == "canonical"]
    methods = ["U-Net (ours)", "classical"] + [m for m in pub_methods if "post-processed" in m] + \
              [m for m in pub_methods if "raw" in m]
    headline = ["U-Net (ours)", "classical", deeplab]

    text = ["# Unseen firearms: crater against the Dundee firing-pin circles", "",
            f"Reference: {CITATION}.", "",
            f"Photos: {can.photo.nunique()} NIST photos from {can.study_key.nunique()} studies that our methods "
            "never saw; cartridge cases: " + str(can.group.nunique()) + ". Crater IoU in our canonical frame; "
            "95 % CI from a bootstrap over cartridge cases.", "",
            "Caveat: Dundee split its data per image, so the published models were trained on other photos of the "
            "same studies and firearms (often the other lighting of the same case). Our methods saw none of these "
            "studies, so the comparison favours the published models.", "",
            "Reference level for our methods: they follow our labelling convention (class 3 = the round crater), "
            "not Dundee's circle. On our own NIST photos (seen firearms), our reviewed labels agree with the Dundee "
            "circles at " + reference_level() + " (dl/compare_dl.py, comparison 8). A score near that level on "
            "unseen firearms means the method generalises as well as a second annotator agrees.", "",
            "## 1 All photos", "", markdown(table(can, None, methods).round(3)),
            "## 2 Paired differences on the same photos", "",
            markdown(paired(can, [("U-Net (ours)", "classical"), ("U-Net (ours)", deeplab), ("classical", deeplab)]).round(3)),
            "U-Net minus classical, by lighting:", "",
            markdown(pd.concat([paired(g, [("U-Net (ours)", "classical")]).drop(columns=["A", "B"]).assign(lighting=k)
                                for k, g in can.groupby("lighting")]).set_index("lighting").reset_index().round(3)),
            "## 3 Mean crater IoU by study", "", markdown(wide(can, "study_key", methods[:5]).round(3)),
            "## 4 By lighting", "", markdown(wide(can, "lighting", methods[:5]).round(3)),
            "## 5 By NIST firing-pin class", "", markdown(wide(can, "firing_pin_class", methods[:5]).round(3)),
            "## 6 By normalisation result (primer detection flagged for review or not)", "",
            markdown(wide(can, "normalisation", methods[:5]).round(3)),
            "## 7 Published models in their own frame (whole photo, 512 px) vs our frame", "",
            markdown(per[per.method.isin(pub_methods)].pivot_table(index="method", columns="frame", values="crater_iou",
                                                                  aggfunc="mean").round(3).reset_index()),
            f"## 8 Photos where one of our methods scores below {LOW_IOU} (numbers of the review sheets)", "",
            markdown(low_scores(can, headline, index is not None)),
            self_flags(can, args.classical / "m3_summary.csv"), "",
            "Photos left out: " + (", ".join(f"{p} ({why})" for p, why in skipped) or "none")]
    (args.out / "summary.md").write_text("\n".join(text) + "\n", encoding="utf-8")
    examples(can, log, args.normalized, args.out, deeplab)
    if index is not None:
        n = numbered_sheets(can, log, args.normalized, {k: getattr(args, k) for k in OURS.values()}, args.out,
                            deeplab, index)
        print(f"numbered sheets: {n} photos -> {args.out / 'sheets'}")
    print("\n".join(text[:8]))
    print(table(can, None, headline)[["method", "n", "crater IoU", "95% CI", "IoU >= 0.8", "missed (no crater)"]]
          .round(3).to_string(index=False))
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
