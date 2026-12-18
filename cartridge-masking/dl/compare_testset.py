"""Held-out test pack (AMCC/cartridge-test-set): the classical program and the U-Net, every colour.

NIST part: 90 cartridge cases of 9 studies, each with a BF-S photo, a BF-R photo and an x3p scan.
  1. Every colour of each photo against the 3D scan of the same case.
     - The classical program's 3D result (run_m2.py) is mapped into the photo with the
       registration of the multi-scan fusion (run_multiscan.py: BF-S to 3D by rendering the surface under
       the photo's light, BF-R through BF-S; only trusted registrations are used).
     - As in dl/compare_dl.py (comparison 7) the maps are compared where both scans decide the
       labels: the 3D scan inside its measured face, the photo up to the primer gap.
     - Per photo and method: IoU per colour, mean IoU of the colours present, pixel accuracy,
       and the drag arrow (present in both; angle between the photo arrow and the 3D arrow).
  2. The crater against the Dundee firing-pin circle, for the photos Dundee drew (Mookiah et al.
     2025, CC BY 4.0), as in dl/compare_unseen.py.
AFTE part (--afte): no reference; numbered sheets (photo | classical | U-Net) to look at.

Caveats (repeated in summary.md):
  - The 3D reference is the classical program's own 3D result. The author checks it on the 3D
    sheets; --exclude drops the cases whose 3D result the author rejects (numbers of the review
    sheets). It follows the conventions of the classical program, and its aperture shear is the
    weakest layer of the 3D method (DEVLOG #62).
  - 29 of the 90 cases are also in the unseen-firearm test (33 identical photos): results are
    given with and without them.
  - Some cases are of firearm models seen in training (other guns of the same model), marked
    model_in_training.

Usage (from cartridge-masking; default paths in dl/dl_paths.py):
    python dl/compare_testset.py                     # NIST: scores, summary.md, numbered sheets
    python dl/compare_testset.py --exclude 190 214   # without the cases of these 3D results
    python dl/compare_testset.py --afte              # AFTE: numbered sheets only
Outputs (default ../dl-data/testset/compare): per_photo.csv, summary.md, sheets/, sheets_3d/,
and with --afte sheets_afte/.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "scripts"))
sys.path.insert(0, str(HERE.parent / "src"))
sys.path.insert(0, str(HERE))
from cartridge_mask.multiscan import invert, map_points, warp_label, warp_mask  # noqa: E402
from compare_dl import HEAD, angle_diff, bootstrap_ci, ious, markdown, photo_to_3d, read_label  # noqa: E402
from compare_unseen import CANVAS, framed, hstack, outlined, score, tinted, to_canonical  # noqa: E402
from dl_paths import TESTSET, TESTSET_PACK  # noqa: E402
from dundee import CITATION, mask_index, name_key  # noqa: E402
from normalization_sheet import badge  # noqa: E402
from run_dl import primer_disc  # noqa: E402
from run_multiscan import kind_of, scan_coverage  # noqa: E402

METHODS = {"U-Net (ours)": "unet", "classical": "classical"}
COLOURS = {"iou_breech_face": "red: breech face", "iou_aperture_shear": "green: aperture shear",
           "iou_firing_pin_shear": "purple: crater", "iou_firing_pin_impression": "light blue: dragged part"}
LABEL_OF = {"iou_breech_face": 1, "iou_aperture_shear": 2, "iou_firing_pin_shear": 3, "iou_firing_pin_impression": 4}
PER_SHEET, PER_ROW = 12, 2
ANGLE_OK = 15.0


# ----------------------------------------------------------------------------- scoring

def registrations(multiscan: Path) -> pd.DataFrame:
    """run_multiscan.py's registration table (one output folder), or an empty table."""
    f = multiscan / "multiscan_registration.csv"
    return pd.read_csv(f) if f.is_file() else pd.DataFrame()


def arrow(result_file: Path):
    """(start, tip) of the drag arrow in the canonical frame, or None."""
    if not result_file.is_file():
        return None
    d = json.loads(result_file.read_text(encoding="utf-8")).get("drag") or {}
    if not d.get("detected") or d.get("tip") is None or d.get("start") is None:
        return None
    return tuple(d["start"]), tuple(d["tip"])


def angle_of(points) -> float:
    """Direction of an arrow in degrees, counter-clockwise from +x with y up (as in result.json)."""
    (sx, sy), (tx, ty) = points
    return float(np.degrees(np.arctan2(-(ty - sy), tx - sx)))


def score_photos(log: pd.DataFrame, inv: pd.DataFrame, args, exclude_cases: set) -> tuple[pd.DataFrame, list]:
    norm, m2, m3 = args.normalized, args.classical / "m2", args.classical / "m3"
    dirs = {"classical": m3, "unet": args.unet}
    reg = registrations(args.multiscan)
    disc = primer_disc()
    gt_index = {name_key(n): f for (n, kind), (f, _) in mask_index().items() if kind == "FiringPin"}
    scans_3d = {(r.study, r.specimen): r for r in log[log.modality == "x3p"].itertuples()}
    meta = inv.set_index("path")
    rows, skipped = [], []
    for p in log[log.modality == "photo"].itertuples():
        m = meta.loc[p.source_path]
        base = {"photo": p.name, "number": p.number, "group": m.cartridge_id, "study_key": m.study_key,
                "lighting": p.photo_category.replace("2d-photo-", ""), "firearm": p.firearm,
                "firing_pin_class": m.firing_pin_class, "case_in_unseen_test": bool(m.case_in_unseen_test),
                "model_in_training": bool(m.model_in_training), "normalisation": "flagged" if p.needs_review else "ok"}
        preds = {}
        for label, key in METHODS.items():
            f = dirs[key] / p.name / "label.png"
            if f.is_file():
                preds[label] = (read_label(f, disc), arrow(dirs[key] / p.name / "result.json"))
            else:
                skipped.append((p.name, f"no {label} result"))
        # 1 against the 3D scan of the same case
        x = scans_3d.get((p.study, p.specimen))
        m_, why = (photo_to_3d(reg, p.name) if len(reg) else (None, "no multi-scan registration")) if x is not None \
            else (None, "no 3D scan of this case")
        if x is not None and x.number in exclude_cases:
            m_, why = None, f"3D result #{x.number} rejected by the author"
        if m_ is None:
            skipped.append((p.name, why))
        else:
            back = invert(m_)                                  # 3D frame -> photo frame
            label_3d = read_label(m2 / x.name / "label.png", disc)
            ref = warp_label(label_3d, back)
            valid_3d = cv2.imread(str(norm / x.output_valid_mask), cv2.IMREAD_GRAYSCALE) > 0
            valid_photo = cv2.imread(str(norm / p.output_valid_mask), cv2.IMREAD_GRAYSCALE) > 0
            zone = (warp_mask(scan_coverage("x3p", x, valid_3d, label_3d), back)
                    & scan_coverage(kind_of(p.name), p, valid_photo, None))
            a3 = arrow(m2 / x.name / "result.json")
            a3 = tuple(map_points(back, list(a3))) if a3 else None
            for label, (pred, a) in preds.items():
                rows.append({**base, "reference": "3D scan", "method": label, "scan_3d": x.name, "number_3d": x.number,
                             "coverage": round(float(zone.sum() / disc.sum()), 3),
                             **ious(pred, ref, zone), **{f"ref_has_{k[4:]}": bool(((ref == v) & zone).any())
                                                         for k, v in LABEL_OF.items()},
                             "drag_photo": a is not None, "drag_3d": a3 is not None,
                             "drag_angle_diff": angle_diff(angle_of(a), angle_of(a3)) if a and a3 else float("nan")})
        # 2 crater against the Dundee circle
        key = name_key(m.dundee_name) if isinstance(m.dundee_name, str) and m.dundee_name else ""
        if key in gt_index:
            gt = to_canonical(gt_index[key], int(p.source_width), int(p.source_height), np.array(json.loads(p.affine)))
            for label, (pred, _) in preds.items():
                rows.append({**base, "reference": "Dundee circle", "method": label, "dundee_split": m.dundee_split,
                             **score(pred == 3, gt)})
    return pd.DataFrame(rows), skipped


# ----------------------------------------------------------------------------- tables

def overall(df: pd.DataFrame, by: str | None = None) -> pd.DataFrame:
    rows = []
    for method in METHODS:
        part = df[df.method == method]
        for name, g in ([(k, g) for k, g in part.groupby(by)] if by else []) + [("all", part)]:
            lo, hi = bootstrap_ci(g, "miou")
            both = g[g.drag_photo & g.drag_3d]
            rows.append({"method": method, by or "subset": name, "n photos": len(g), "mean IoU": g.miou.mean(),
                         "95% CI": f"{lo:.3f}-{hi:.3f}" if not np.isnan(lo) else "",
                         "pixel accuracy": g.pixel_acc.mean(),
                         **{c: g[c].mean() for c in COLOURS},
                         "drag present / absent agrees": (g.drag_photo == g.drag_3d).mean(),
                         "both arrows": len(both), "median angle diff": both.drag_angle_diff.median(),
                         f"within {ANGLE_OK:.0f} deg": (both.drag_angle_diff <= ANGLE_OK).mean() if len(both) else np.nan})
    return pd.DataFrame(rows).rename(columns={c: COLOURS[c] for c in COLOURS})


def colour_pairs(df: pd.DataFrame) -> pd.DataFrame:
    """Per colour, on the photos whose 3D reference has it: U-Net vs classical, and extra colour elsewhere."""
    rows = []
    a, b = list(METHODS)
    for col, name in {"miou": "mean IoU", **COLOURS}.items():
        need = df if col == "miou" else df[df[f"ref_has_{col[4:]}"]]
        w = need.pivot_table(index=["photo", "group"], columns="method", values=col).reset_index()
        w = w.dropna(subset=[a, b]) if {a, b} <= set(w.columns) else pd.DataFrame(columns=["photo", "group", a, b])
        w["d"] = w[a].astype(float) - w[b].astype(float)
        lo, hi = bootstrap_ci(w, "d")
        row = {"colour": name, "n photos": len(w), a: w[a].mean(), b: w[b].mean(), "U-Net minus classical": w.d.mean(),
               "95% CI": f"{lo:+.3f} to {hi:+.3f}" if not np.isnan(lo) else ""}
        if col != "miou":                                           # colour drawn where the 3D reference has none
            none = df[~df[f"ref_has_{col[4:]}"]]
            for method in METHODS:
                g = none[none.method == method]
                row[f"{method}: drawn where 3D has none"] = f"{int((g[col] == 0).sum())} of {len(g)}"
        rows.append(row)
    return pd.DataFrame(rows)


def wide(df: pd.DataFrame, by: str, value: str = "miou") -> pd.DataFrame:
    t = df.pivot_table(index=by, columns="method", values=value, aggfunc="mean")
    t.insert(0, "n photos", df[df.method == list(METHODS)[0]].groupby(by).size())
    return t.reset_index()


def crater_table(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for method in METHODS:
        g = df[df.method == method]
        lo, hi = bootstrap_ci(g, "crater_iou")
        rows.append({"method": method, "n photos": len(g), "crater IoU": g.crater_iou.mean(),
                     "95% CI": f"{lo:.3f}-{hi:.3f}" if not np.isnan(lo) else "", "IoU >= 0.8": (g.crater_iou >= 0.8).mean(),
                     "IoU < 0.5": int((g.crater_iou < 0.5).sum())})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- sheets

def write_sheets(strips: list[tuple[int, np.ndarray]], folder: Path, prefix: str) -> int:
    """Sheets of PER_SHEET strips (PER_ROW per row), and every strip alone in strips/ (for phone-sized views)."""
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "strips").mkdir(exist_ok=True)
    for old in list(folder.glob(f"{prefix}_*.jpg")) + list((folder / "strips").glob(f"{prefix}_*.jpg")):
        old.unlink()
    if not strips:
        return 0
    for number, strip in strips:
        cv2.imwrite(str(folder / "strips" / f"{prefix}_{number}.jpg"), strip, [cv2.IMWRITE_JPEG_QUALITY, 90])
    blank = np.zeros_like(strips[0][1])
    for k in range(0, len(strips), PER_SHEET):
        part = strips[k:k + PER_SHEET]
        imgs = [s for _, s in part] + [blank] * (-len(part) % PER_ROW)
        rows = [hstack(imgs[i:i + PER_ROW], gap=12) for i in range(0, len(imgs), PER_ROW)]
        gap = np.full((12, rows[0].shape[1], 3), 255, np.uint8)
        sheet = np.vstack([x for r in rows for x in (r, gap)][:-1])
        cv2.imwrite(str(folder / f"{prefix}_{part[0][0]}-{part[-1][0]}.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 90])
    return len(strips)


def gray_of(norm: Path, row) -> np.ndarray:
    return cv2.cvtColor(cv2.imread(str(norm / row.output_image), cv2.IMREAD_GRAYSCALE), cv2.COLOR_GRAY2BGR)


def overlay_of(folder: Path, name: str) -> np.ndarray | None:
    f = folder / name / "overlay.png"
    return cv2.imread(str(f), cv2.IMREAD_COLOR) if f.is_file() else None


def nist_sheets(per: pd.DataFrame, log: pd.DataFrame, args) -> tuple[int, int]:
    """Photos: photo | classical | U-Net | 3D result mapped into the photo. 3D: hillshade | 3D result."""
    norm, m2 = args.normalized, args.classical / "m2"
    reg = registrations(args.multiscan)
    three = per[per.reference == "3D scan"].set_index(["photo", "method"])
    crater = per[per.reference == "Dundee circle"].set_index(["photo", "method"]).crater_iou
    scans_3d = {(r.study, r.specimen): r for r in log[log.modality == "x3p"].itertuples()}
    strips = []
    for p in log[log.modality == "photo"].sort_values("number").itertuples():
        base = gray_of(norm, p)
        first = framed(base, f"{p.firearm} {p.photo_category.replace('2d-photo-', '')}"[:36])
        badge(first, int(p.number), bool(p.needs_review))
        tiles = [first]
        for label, key in METHODS.items():
            ov = overlay_of(args.unet if key == "unet" else args.classical / "m3", p.name)
            text = label.split(" (")[0]
            if (p.name, label) in three.index:
                text += f" mIoU {three.loc[(p.name, label)].miou:.2f}"
            if (p.name, label) in crater.index:
                text += f" crater {crater.loc[(p.name, label)]:.2f}"
            tiles.append(framed(ov if ov is not None else np.full((CANVAS, CANVAS, 3), 40, np.uint8), text[:40]))
        x = scans_3d.get((p.study, p.specimen))
        m_, why = photo_to_3d(reg, p.name) if (x is not None and len(reg)) else (None, "no 3D")
        ov3 = overlay_of(m2, x.name) if x is not None else None
        if m_ is not None and ov3 is not None:
            tiles.append(framed(warp_label(ov3, invert(m_)), f"3D result #{x.number}, turned to the photo"))
        else:
            tiles.append(framed(np.full((CANVAS, CANVAS, 3), 40, np.uint8), f"3D: {why}"[:40]))
        strips.append((int(p.number), hstack(tiles)))
    n_photo = write_sheets(strips, args.out / "sheets", "photos")
    strips = []
    for x in log[log.modality == "x3p"].sort_values("number").itertuples():
        first = framed(gray_of(norm, x), f"{x.firearm} 3D"[:36])
        badge(first, int(x.number), bool(x.needs_review))
        ov3 = overlay_of(m2, x.name)
        strips.append((int(x.number), hstack([first, framed(ov3 if ov3 is not None else
                                                             np.full((CANVAS, CANVAS, 3), 40, np.uint8),
                                                             "classical 3D result (the reference)")])))
    # two 3D results per strip pair: keep the same layout (PER_ROW strips per row)
    n_3d = write_sheets(strips, args.out / "sheets_3d", "3d")
    return n_photo, n_3d


def afte_sheets(args) -> int:
    norm = args.afte_normalized
    log = pd.read_csv(norm / "normalization_log.csv").merge(
        pd.read_csv(norm / "review_sheets" / "index.csv")[["name", "number"]], on="name")
    strips = []
    for p in log.sort_values("number").itertuples():
        first = framed(gray_of(norm, p), f"{p.caliber} {p.firearm}"[:36])
        badge(first, int(p.number), bool(p.needs_review))
        tiles = [first]
        for label, folder in (("classical", args.afte_classical), ("U-Net", args.afte_unet)):
            ov = overlay_of(folder, p.name)
            tiles.append(framed(ov if ov is not None else np.full((CANVAS, CANVAS, 3), 40, np.uint8), label))
        strips.append((int(p.number), hstack(tiles)))
    return write_sheets(strips, args.out / "sheets_afte", "afte")


# ----------------------------------------------------------------------------- main

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pack", type=Path, default=TESTSET_PACK, help="with inventory_nist.csv (dl/testset_inventory.py)")
    ap.add_argument("--normalized", type=Path, default=TESTSET / "nist_normalized")
    ap.add_argument("--classical", type=Path, default=TESTSET / "classical", help="with m2/ (3D) and m3/ (photos)")
    ap.add_argument("--unet", type=Path, default=TESTSET / "unet")
    ap.add_argument("--multiscan", type=Path, default=TESTSET / "multiscan", help="run_multiscan.py output")
    ap.add_argument("--exclude", type=int, nargs="*", default=[], help="numbers of 3D results the author rejected")
    ap.add_argument("--afte", action="store_true", help="only the AFTE sheets")
    ap.add_argument("--afte-normalized", type=Path, default=TESTSET / "afte_normalized")
    ap.add_argument("--afte-classical", type=Path, default=TESTSET / "afte_classical")
    ap.add_argument("--afte-unet", type=Path, default=TESTSET / "afte_unet")
    ap.add_argument("--out", type=Path, default=TESTSET / "compare")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.afte:
        print(f"AFTE sheets: {afte_sheets(args)} photos -> {args.out / 'sheets_afte'}")
        return

    log = pd.read_csv(args.normalized / "normalization_log.csv").merge(
        pd.read_csv(args.normalized / "review_sheets" / "index.csv")[["name", "number"]], on="name")
    inv = pd.read_csv(args.pack / "inventory_nist.csv")
    per, skipped = score_photos(log, inv, args, set(args.exclude))
    per.to_csv(args.out / "per_photo.csv", index=False)
    d3 = per[per.reference == "3D scan"].copy()
    flags = [c for c in d3.columns if c.startswith("ref_has_")] + ["drag_photo", "drag_3d"]
    d3[flags] = d3[flags].astype(bool)                 # the Dundee rows left NaN in these columns
    dd = per[per.reference == "Dundee circle"].copy()
    new_only = d3[~d3.case_in_unseen_test]

    head = lambda t: markdown(t.round(3))                                             # noqa: E731
    text = ["# Held-out test pack: every colour against the 3D scan of the same case", "",
            f"NIST photos with a trusted registration to the 3D scan of their case: {d3.photo.nunique()} "
            f"of {int((log.modality == 'photo').sum())} ({d3.group.nunique()} cases, 9 studies). "
            "Mean IoU over the colours present; 95 % CI from a bootstrap over cartridge cases.", "",
            "Reference: the classical program's 3D result of the same case, mapped into the photo with the "
            "multi-scan registration and compared where both scans decide the labels. Caveats: it follows the "
            "classical program's conventions, so it favours the classical photo result; its aperture shear "
            "is the weakest layer of the 3D method (DEVLOG #62)"
            + (f"; 3D results rejected by the author and left out: {sorted(args.exclude)}" if args.exclude else
               "; not yet checked by the author") + ".", "",
            "## 1 All photos against the 3D scan", "", head(overall(d3)),
            "## 2 Per colour, on the photos whose 3D reference has that colour", "",
            "The last two columns count photos where the method draws the colour although the 3D reference "
            "has none of it in the compared zone.", "", head(colour_pairs(d3)),
            "## 3 By lighting", "", head(overall(d3, "lighting")),
            "## 4 Without the 29 cases that are also in the unseen-firearm test", "", head(overall(new_only)),
            "## 5 Mean IoU by study", "", head(wide(d3, "study_key")),
            "## 6 Mean IoU by firearm model seen in training (other guns of the same model)", "",
            head(wide(d3, "model_in_training")),
            "## 7 Crater against the Dundee firing-pin circles", "", f"Reference: {CITATION}.", "",
            head(crater_table(dd)) if len(dd) else "_no data_\n",
            "Photos left out of comparison 1: " + (", ".join(f"{p} ({w})" for p, w in skipped) or "none")]
    (args.out / "summary.md").write_text("\n".join(text) + "\n", encoding="utf-8")
    n_photo, n_3d = nist_sheets(per, log, args)
    print("\n".join(text[:4]))
    print(overall(d3)[["method", "n photos", "mean IoU", "95% CI"] + list(COLOURS.values())].round(3).to_string(index=False))
    print(f"sheets: {n_photo} photos, {n_3d} 3D results -> {args.out}")


if __name__ == "__main__":
    main()
