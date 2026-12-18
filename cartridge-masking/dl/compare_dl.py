"""Compare the U-Net (deep-learning route) with the classical program.

Two comparisons (dl/README.md, sections "Evaluation" and "Limits to state with the results"):

1. **Against the reviewed labels**, with the out-of-fold predictions: each sample is predicted by
   the fold model that did not see its cartridge case.
   - The reviewed label of an accepted sample *is* the program's output, so the classical program
     is scored on the corrected samples only (where the reviewer changed its result).
   - On the accepted samples the U-Net is scored for agreement with the accepted output.
   - Results per scan type, calibre and firearm model seen / unseen in training. Each table gives a
     95 % confidence interval (bootstrap over cartridge cases) and the spread over the folds.
2. **NIST photos against the 3D scan of the same cartridge case.**
   - The reviewed 3D label is mapped into the photo with the registration of the multi-scan fusion
     (`outputs/multiscan`, DEVLOG #53). It is compared where both scans decide the labels, as in
     the multi-scan fusion: the 3D scan inside its measured face, the photo up to the primer gap.
   - This reference does not come from the photo, so it also scores the reviewed photo labels.

3. **NIST photos against the Dundee masks** (Mookiah et al. 2025, CC BY 4.0; dl/dundee.py).
   - These are manual masks drawn by another team, independent of our program and our review.
   - Their firing-pin circle is compared with our round crater (class 3).
   - Their breech-face ring follows another convention, so it is not scored.

All methods are scored the same way: inside the primer (radius 400 px of the canonical frame),
with every label map clipped to the primer as in run_dl.py.

Usage (from cartridge-masking; default paths in dl/dl_paths.py):
    python dl/compare_dl.py                            # ../dl-data/kaggle-results -> ../dl-data/compare
    python dl/compare_dl.py --results ../dl-data/kaggle-results --out ../dl-data/compare

Outputs (in --out):
    per_sample.csv     one row per sample and method: IoU per layer, drag direction
    photo_vs_3d.csv    one row per NIST photo and method: IoU inside the 3D coverage
    dundee_crater.csv  one row per NIST photo and method: crater vs the Dundee firing-pin circle
    summary.md         all tables
    examples.png       corrected samples where the two methods differ most: image | reviewed | program | U-Net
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
sys.path.insert(0, str(HERE.parent / "scripts"))                 # classical program: run_multiscan
sys.path.insert(0, str(HERE.parent / "src"))
sys.path.insert(0, str(HERE))
from build_dl_dataset import CODE, REPO, SETS, drag_angle  # noqa: E402
from cartridge_mask import compose  # noqa: E402
from cartridge_mask.multiscan import invert, warp_label, warp_mask  # noqa: E402
from cartridge_mask.normalize import OUTPUT_SIZE_PX  # noqa: E402
from dundee import CITATION as DUNDEE_CITATION, MASKS as DUNDEE_MASKS, mask_index, name_key  # noqa: E402
from run_dl import drag_of, primer_disc  # noqa: E402
from dl_paths import COMPARE, DATASET, RESULTS  # noqa: E402
from run_multiscan import kind_of, scan_coverage  # noqa: E402

SOURCE_ROOTS = {"9mm": REPO / "cartridge-9mm-baseline", "other": REPO / "cartridge-images-v2-other"}

CLASSES = ("breech_face", "aperture_shear", "firing_pin_shear", "firing_pin_impression")      # labels 1-4
LAYERS = {**{k: (v,) for v, k in enumerate(CLASSES, 1)}, "crater": (3, 4), "primer": (1, 2, 3, 4)}
# Headline: mean IoU over the four colours, and the share of primer pixels with the right colour.
# ("primer", any colour vs none, ignores a wrong colour and stays in per_sample.csv only.)
METRICS = ["miou", "pixel_acc"] + [f"iou_{k}" for k in (*CLASSES, "crater")]
HEAD = {"miou": "mean IoU", "pixel_acc": "pixel accuracy", "iou_breech_face": "breech face",
        "iou_aperture_shear": "aperture shear", "iou_firing_pin_shear": "FP shear (crater)",
        "iou_firing_pin_impression": "dragged part", "iou_crater": "crater 3+4"}
DL, PROGRAM, REVIEWED = "U-Net", "classical", "reviewed photo label"
BOOTSTRAP = 2000


def ious(pred: np.ndarray, ref: np.ndarray, zone: np.ndarray) -> dict[str, float]:
    """IoU per layer inside ``zone`` (NaN where the layer is in neither map), their mean, pixel accuracy."""
    out = {}
    for name, values in LAYERS.items():
        p, r = np.isin(pred, values) & zone, np.isin(ref, values) & zone
        union = int((p | r).sum())
        out[f"iou_{name}"] = float((p & r).sum() / union) if union else float("nan")
    per_class = [out[f"iou_{k}"] for k in CLASSES if not np.isnan(out[f"iou_{k}"])]
    out["miou"] = float(np.mean(per_class)) if per_class else float("nan")
    n = int(zone.sum())
    out["pixel_acc"] = float(((pred == ref) & zone).sum() / n) if n else float("nan")
    return out


def angle_diff(a, b) -> float:
    if a is None or b is None or pd.isna(a) or pd.isna(b):
        return float("nan")
    return abs((float(a) - float(b) + 180.0) % 360.0 - 180.0)


def similarity(angle_deg: float, dx: float, dy: float, scale: float = 1.0, size: int = OUTPUT_SIZE_PX) -> np.ndarray:
    """2x3 transform from multiscan.describe() values: rotation and scale about the centre, then shift."""
    c = (size - 1) / 2.0
    m = cv2.getRotationMatrix2D((c, c), float(angle_deg), float(scale))
    m[0, 2] += float(dx)
    m[1, 2] += float(dy)
    return m


def then(second: np.ndarray, first: np.ndarray) -> np.ndarray:
    """The transform that applies ``first`` and then ``second``."""
    return (np.vstack([second, [0, 0, 1]]) @ np.vstack([first, [0, 0, 1]]))[:2]


def bootstrap_ci(df: pd.DataFrame, col: str, n: int = BOOTSTRAP, seed: int = 0) -> tuple[float, float]:
    """95 % interval of the mean of ``col`` when whole cartridge cases (``group``) are resampled."""
    g = df.groupby("group")[col].agg(["sum", "count"])
    g = g[g["count"] > 0]
    if len(g) < 2:
        return float("nan"), float("nan")
    idx = np.random.default_rng(seed).integers(0, len(g), size=(n, len(g)))
    means = g["sum"].to_numpy()[idx].sum(1) / g["count"].to_numpy()[idx].sum(1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


def load_meta(dataset: Path) -> pd.DataFrame:
    meta = pd.read_csv(dataset / "meta.csv")
    meta["firearm"] = meta.firearm.fillna("")
    meta["corrected"] = meta.label_source.astype(str).str.startswith("review")
    meta["firearm_seen"] = [bool(((meta.firearm == r.firearm) & (meta.fold != r.fold)).any()) for r in meta.itertuples()]
    return meta


def program_dir(r) -> Path:
    s = SETS[r.set]
    return (s["m2"] if r.scan_type == "3D x3p" else s["m3"]) / r.sample


def read_label(path: Path, disc: np.ndarray) -> np.ndarray:
    lab = cv2.imread(str(path), cv2.IMREAD_UNCHANGED).astype(np.uint8)
    lab[~disc] = 0
    return lab


def score_samples(meta: pd.DataFrame, dataset: Path, results: Path) -> pd.DataFrame:
    disc = primer_disc()
    rows = []
    for r in meta.itertuples():
        ref = read_label(dataset / r.label, disc)
        ref_angle = None if pd.isna(r.drag_angle_deg) else float(r.drag_angle_deg)
        base = {"sample": r.sample, "set": r.set, "number": r.number, "scan_type": r.scan_type, "caliber": r.caliber,
                "firearm": r.firearm, "group": r.group, "fold": r.fold, "corrected": r.corrected,
                "firearm_seen": r.firearm_seen, "drag_ref_deg": ref_angle}
        candidates = []
        oof = results / "oof" / f"{r.sample}.png"
        if oof.is_file():
            pred = read_label(oof, disc)
            drag, _ = drag_of(pred)
            candidates.append((DL, pred, drag.angle_deg if drag.detected else None))
        pdir = program_dir(r)
        pred = read_label(pdir / "label.png", disc)
        d = json.loads((pdir / "result.json").read_text(encoding="utf-8"))["drag"]
        candidates.append((PROGRAM, pred, drag_angle([d["start"], d["tip"]]) if d.get("detected") else None))
        for method, pred, angle in candidates:
            rows.append({**base, "method": method, **ious(pred, ref, disc), "drag_pred_deg": angle,
                         "drag_presence_ok": (angle is None) == (ref_angle is None),
                         "drag_error_deg": angle_diff(angle, ref_angle)})
    return pd.DataFrame(rows)


def registrations(multiscan: Path) -> pd.DataFrame:
    tables = [pd.read_csv(f) for f in sorted(multiscan.glob("*/multiscan_registration.csv"))]
    return pd.concat(tables, ignore_index=True) if tables else pd.DataFrame()


def photo_to_3d(reg: pd.DataFrame, sample: str) -> tuple[np.ndarray | None, str]:
    """Transform photo frame -> 3D frame from the multi-scan registration, or (None, reason)."""
    hit = reg[reg["scan"] == sample]
    if hit.empty:
        return None, "not registered in the multi-scan fusion"
    g = hit.iloc[0]
    m, trusted = similarity(g["angle_deg"], g["dx"], g["dy"], g["scale"]), bool(g["trusted"])
    if g["to"] == "bfs":                                 # BF-R -> BF-S (same camera) -> 3D
        bfs = reg[(reg["case"] == g["case"]) & (reg["kind"] == "bfs") & (reg["to"] == "x3p")]
        if bfs.empty:
            return None, "no BF-S to 3D registration in this case"
        b = bfs.iloc[0]
        m = then(similarity(b["angle_deg"], b["dx"], b["dy"], b["scale"]), m)
        trusted = trusted and bool(b["trusted"])
    elif g["to"] != "x3p":
        return None, f"registered to {g['to']}, not to a 3D scan"
    return (m, "") if trusted else (None, "registration not trusted (multi-scan flag)")


def score_photo_vs_3d(meta: pd.DataFrame, dataset: Path, results: Path, multiscan: Path) -> tuple[pd.DataFrame, list]:
    reg = registrations(multiscan)
    disc = primer_disc()
    logs = {k: pd.read_csv(s["norm"] / "normalization_log.csv") for k, s in SETS.items()}

    def log_row(set_key: str, sample: str):
        log = logs[set_key]
        return next(log[log["name"] == sample].itertuples())

    def valid_of(set_key: str, row) -> np.ndarray:
        return cv2.imread(str(SETS[set_key]["norm"] / row.output_valid_mask), cv2.IMREAD_GRAYSCALE) > 0

    scans_3d = {r.group: r for r in meta[meta.scan_type == "3D x3p"].itertuples()}
    rows, skipped = [], []
    for r in meta[meta.scan_type.str.startswith("NIST photo")].itertuples():
        x = scans_3d.get(r.group)
        if x is None:
            skipped.append((r.sample, "no 3D scan of this cartridge case"))
            continue
        m, why = photo_to_3d(reg, r.sample) if len(reg) else (None, "no multi-scan results")
        if m is None:
            skipped.append((r.sample, why))
            continue
        back = invert(m)                                   # 3D frame -> photo frame
        row_3d, row_photo = log_row(x.set, x.sample), log_row(r.set, r.sample)
        label_3d = read_label(dataset / x.label, disc)
        ref = warp_label(label_3d, back)
        # where both scans decide the labels, as in the multi-scan fusion: the 3D scan inside its measured
        # face, the photo up to the primer gap (run_multiscan.scan_coverage)
        zone = (warp_mask(scan_coverage("x3p", row_3d, valid_of(x.set, row_3d), label_3d), back)
                & scan_coverage(kind_of(r.sample), row_photo, valid_of(r.set, row_photo), None))
        maps = [(REVIEWED, read_label(dataset / r.label, disc)), (PROGRAM, read_label(program_dir(r) / "label.png", disc))]
        oof = results / "oof" / f"{r.sample}.png"
        if oof.is_file():
            maps.insert(0, (DL, read_label(oof, disc)))
        for method, pred in maps:
            rows.append({"sample": r.sample, "scan_type": r.scan_type, "group": r.group, "fold": r.fold,
                         "scan_3d": x.sample, "coverage": round(float(zone.sum() / disc.sum()), 3), "method": method,
                         **ious(pred, ref, zone)})
    return pd.DataFrame(rows), skipped


def centroid(mask: np.ndarray) -> tuple[float, float]:
    ys, xs = np.nonzero(mask)
    return (float(xs.mean()), float(ys.mean())) if len(xs) else (float("nan"), float("nan"))


def score_dundee(meta: pd.DataFrame, dataset: Path, results: Path, masks_root: Path) -> tuple[pd.DataFrame, list]:
    """NIST photos vs the Dundee firing-pin circles: an independent, manual reference (dl/dundee.py).

    A Dundee mask covers the whole NIST photo at 512 x 512 px. It is stretched back to the photo's
    size and moved into the canonical frame with the photo's normalisation transform. The circle
    marks the round crater, so it is compared with our class 3 (the dragged part lies outside it).
    """
    index = mask_index(masks_root)
    by_key = {name_key(n): n for n, _ in index}
    logs = {k: pd.read_csv(s["norm"] / "normalization_log.csv").set_index("name") for k, s in SETS.items()}
    disc = primer_disc()
    rows, skipped = [], []
    for r in meta[meta.scan_type.str.startswith("NIST photo")].itertuples():
        row = logs[r.set].loc[r.sample]
        name = by_key.get(name_key(Path(str(row.source_path)).name))
        if name is None or (name, "FiringPin") not in index:
            skipped.append((r.sample, "no Dundee firing-pin mask"))
            continue
        mask_file, split = index[(name, "FiringPin")]
        h, w = cv2.imread(str(SOURCE_ROOTS[r.set] / row.source_path), cv2.IMREAD_GRAYSCALE).shape
        circle = cv2.resize(cv2.imread(str(mask_file), cv2.IMREAD_GRAYSCALE), (w, h), interpolation=cv2.INTER_NEAREST)
        fp = (cv2.warpAffine(circle, np.array(json.loads(row.affine)), (OUTPUT_SIZE_PX, OUTPUT_SIZE_PX),
                             flags=cv2.INTER_NEAREST) > 127) & disc
        maps = [(REVIEWED, read_label(dataset / r.label, disc)), (PROGRAM, read_label(program_dir(r) / "label.png", disc))]
        oof = results / "oof" / f"{r.sample}.png"
        if oof.is_file():
            maps.insert(0, (DL, read_label(oof, disc)))
        cx, cy = centroid(fp)
        for method, lab in maps:
            crater = lab == 3
            union = int((crater | fp).sum())
            px, py = centroid(crater)
            rows.append({"sample": r.sample, "scan_type": r.scan_type, "group": r.group, "fold": r.fold,
                         "dundee_name": name, "dundee_split": split, "method": method,
                         "crater_iou": float((crater & fp).sum() / union) if union else float("nan"),
                         "centre_offset_px": float(np.hypot(px - cx, py - cy)),
                         "radius_ratio": float(np.sqrt(crater.sum() / fp.sum())) if fp.sum() else float("nan")})
    return pd.DataFrame(rows), skipped


def dundee_table(df: pd.DataFrame) -> pd.DataFrame:
    out = []
    for method in (DL, PROGRAM, REVIEWED):
        part = df[df.method == method]
        for name, g in [*part.groupby("scan_type"), ("all", part)]:
            if g.empty:
                continue
            lo, hi = bootstrap_ci(g, "crater_iou")
            out.append({"method": method, "scan_type": name, "n": len(g), "crater IoU": g.crater_iou.mean(),
                        "crater IoU 95% CI": f"{lo:.3f}-{hi:.3f}" if not np.isnan(lo) else "",
                        "median centre offset (px)": g.centre_offset_px.median(),
                        "median radius ratio (ours / Dundee)": g.radius_ratio.median()})
    return pd.DataFrame(out)


def summary_table(df: pd.DataFrame, by: str | None, ci_col: str = "miou") -> pd.DataFrame:
    parts = ([(k, g) for k, g in df.groupby(by)] if by else []) + [("all", df)]
    out = []
    for name, g in parts:
        row = {by or "subset": name, "n": len(g), **{c: g[c].mean() for c in METRICS}}
        lo, hi = bootstrap_ci(g, ci_col)
        row["mean IoU 95% CI"] = f"{lo:.3f}-{hi:.3f}" if not np.isnan(lo) else ""
        per_fold = g.groupby("fold")[ci_col].mean()
        row["mean IoU fold sd"] = per_fold.std(ddof=1) if len(per_fold) > 1 else float("nan")
        out.append(row)
    return pd.DataFrame(out)


def drag_table(df: pd.DataFrame, by: str) -> pd.DataFrame:
    out = []
    for name, g in [*df.groupby(by), ("all", df)]:
        both = g.dropna(subset=["drag_error_deg"])
        out.append({by: name, "n": len(g), "drag present / absent agrees": g.drag_presence_ok.mean(),
                    "n with both arrows": len(both),
                    "median angle error (deg)": both.drag_error_deg.median() if len(both) else float("nan"),
                    "within 15 deg": (both.drag_error_deg <= 15).mean() if len(both) else float("nan")})
    return pd.DataFrame(out)


def paired(per: pd.DataFrame) -> pd.DataFrame:
    """Corrected samples scored by both methods: U-Net minus classical (mean IoU), per scan type."""
    wide = per[per.corrected].pivot_table(index=["sample", "scan_type", "group"], columns="method",
                                         values="miou").dropna().reset_index()
    if wide.empty or DL not in wide or PROGRAM not in wide:
        return pd.DataFrame()
    wide["diff"] = wide[DL] - wide[PROGRAM]
    out = []
    for name, g in [*wide.groupby("scan_type"), ("all", wide)]:
        lo, hi = bootstrap_ci(g, "diff")
        out.append({"scan_type": name, "n": len(g), "U-Net mean IoU": g[DL].mean(),
                    "classical mean IoU": g[PROGRAM].mean(), "difference": g["diff"].mean(),
                    "difference 95% CI": f"{lo:+.3f} to {hi:+.3f}" if not np.isnan(lo) else "",
                    "U-Net better": int((g["diff"] > 0.01).sum()), "classical better": int((g["diff"] < -0.01).sum()),
                    "about equal": int((g["diff"].abs() <= 0.01).sum())})
    return pd.DataFrame(out)


def paired_methods(df: pd.DataFrame, value: str, pairs: list[tuple[str, str]]) -> pd.DataFrame:
    """Per pair of methods: mean difference on the same samples, 95 % CI over cartridge cases, wins."""
    out = []
    for a, b in pairs:
        if df.empty or not {a, b} <= set(df.method):
            continue
        w = df.pivot_table(index=["sample", "group"], columns="method", values=value).dropna(subset=[a, b]).reset_index()
        w["d"] = w[a] - w[b]
        lo, hi = bootstrap_ci(w, "d")
        out.append({"A": a, "B": b, "n": len(w), "mean A": w[a].mean(), "mean B": w[b].mean(),
                    "A minus B": w["d"].mean(), "95% CI": f"{lo:+.3f} to {hi:+.3f}",
                    "A better (> 0.01)": str(int((w["d"] > 0.01).sum())),
                    "B better (> 0.01)": str(int((w["d"] < -0.01).sum()))})
    return pd.DataFrame(out)


def seen_table(dl: pd.DataFrame) -> pd.DataFrame:
    """U-Net by scan type and by whether its firearm model is in the training folds."""
    out = []
    for (scan, seen), g in dl.groupby(["scan_type", "firearm_seen"]):
        lo, hi = bootstrap_ci(g, "miou")
        out.append({"scan_type": scan, "firearm model": "seen in training" if seen else "unseen", "n": len(g),
                    "mean IoU": g.miou.mean(), "mean IoU 95% CI": f"{lo:.3f}-{hi:.3f}" if not np.isnan(lo) else ""})
    return pd.DataFrame(out)


def markdown(df: pd.DataFrame) -> str:
    if df is None or df.empty:
        return "_no data_\n"
    cols = list(df.columns)

    def fmt(v):
        if isinstance(v, (float, np.floating)):
            return "" if np.isnan(v) else f"{v:.3f}"
        return str(v)
    lines = ["| " + " | ".join(HEAD.get(c, c) for c in cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(fmt(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines) + "\n"


def examples(per: pd.DataFrame, meta: pd.DataFrame, dataset: Path, results: Path, out: Path, k: int = 3) -> None:
    wide = per[per.corrected].pivot_table(index="sample", columns="method", values="miou").dropna()
    if wide.empty or DL not in wide or PROGRAM not in wide:
        return
    diff = (wide[DL] - wide[PROGRAM]).sort_values()
    picks = list(dict.fromkeys(list(diff.index[-k:][::-1]) + list(diff.index[:k])))
    disc, crop, tile = primer_disc(), 430, 300
    c = OUTPUT_SIZE_PX // 2
    rows = []
    for s in picks:
        r = next(meta[meta["sample"] == s].itertuples())          # a row tuple: r.sample is the name
        gray = cv2.imread(str(dataset / r.image), cv2.IMREAD_GRAYSCALE)
        maps = [("reviewed", read_label(dataset / r.label, disc)),
                (f"classical {wide.loc[s, PROGRAM]:.2f}", read_label(program_dir(r) / "label.png", disc)),
                (f"U-Net {wide.loc[s, DL]:.2f}", read_label(results / "oof" / f"{s}.png", disc))]
        tiles = [cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)] + [compose.render_overlay(gray, m, None, 0.0) for _, m in maps]
        texts = [f"{r.set} #{r.number} {r.scan_type}"] + [t for t, _ in maps]
        row = []
        for img, text in zip(tiles, texts):
            t = cv2.resize(img[c - crop:c + crop, c - crop:c + crop], (tile, tile), interpolation=cv2.INTER_AREA)
            t[tile - 24:] = (t[tile - 24:] * 0.3).astype(np.uint8)
            cv2.putText(t, text[:38], (6, tile - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
            row += [t, np.full((tile, 4, 3), 255, np.uint8)]
        rows += [np.hstack(row[:-1]), np.full((8, 4 * tile + 12, 3), 255, np.uint8)]
    cv2.imwrite(str(out / "examples.png"), np.vstack(rows[:-1]))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", type=Path, default=RESULTS, help="unpacked results.zip of the Kaggle run (with oof/)")
    ap.add_argument("--dataset", type=Path, default=DATASET, help="the training set (meta.csv, labels/)")
    ap.add_argument("--multiscan", type=Path, default=CODE / "outputs" / "multiscan")
    ap.add_argument("--dundee", type=Path, default=DUNDEE_MASKS, help="unpacked Dundee masks (dl/dundee.py)")
    ap.add_argument("--out", type=Path, default=COMPARE)
    args = ap.parse_args()
    if not (args.results / "oof").is_dir():
        raise SystemExit(f"no out-of-fold predictions in {args.results / 'oof'}: unpack results.zip there first")
    args.out.mkdir(parents=True, exist_ok=True)
    meta = load_meta(args.dataset)

    per = score_samples(meta, args.dataset, args.results)
    per.to_csv(args.out / "per_sample.csv", index=False)
    dl = per[per.method == DL]
    prog_corr = per[(per.method == PROGRAM) & per.corrected]
    photo, skipped = score_photo_vs_3d(meta, args.dataset, args.results, args.multiscan)
    photo.to_csv(args.out / "photo_vs_3d.csv", index=False)
    if args.dundee.is_dir():
        dund, dund_skipped = score_dundee(meta, args.dataset, args.results, args.dundee)
        dund.to_csv(args.out / "dundee_crater.csv", index=False)
    else:
        dund, dund_skipped = pd.DataFrame(), [("all", f"no Dundee masks in {args.dundee}")]
    examples(per, meta, args.dataset, args.results, args.out)

    run_info = args.results / "run_info.json"
    info = json.loads(run_info.read_text(encoding="utf-8")) if run_info.is_file() else {}
    sections = [
        ("1 U-Net out-of-fold vs the reviewed labels, all samples, by scan type", summary_table(dl, "scan_type")),
        ("2 Corrected samples only: U-Net vs classical program, by scan type", None),
        ("2a U-Net", summary_table(dl[dl.corrected], "scan_type")),
        ("2b classical program", summary_table(prog_corr, "scan_type")),
        ("2c paired difference (U-Net minus classical, mean IoU)", paired(per)),
        ("3 Accepted samples: U-Net agreement with the accepted program output", summary_table(dl[~dl.corrected], "scan_type")),
        ("4 U-Net by calibre", summary_table(dl, "caliber")),
        ("5 U-Net by firearm model seen / unseen in the training folds", summary_table(dl.assign(
            firearm_model=np.where(dl.firearm_seen, "seen in training", "unseen")), "firearm_model")),
        ("5b the same split by scan type",
         "In this data set the unseen firearm models are AFTE photos and every NIST sample comes from a "
         "firearm seen in training, so table 5 cannot separate a new firearm from the photo source. "
         "NIST photos of firearms outside our data (Dundee masks, dl/dundee_nist_links.py) would.\n"),
        ("5c U-Net by scan type and firearm seen / unseen", seen_table(dl)),
        ("6a Drag direction, U-Net, all samples", drag_table(dl, "scan_type")),
        ("6b Drag direction, corrected samples: U-Net", drag_table(dl[dl.corrected], "scan_type")),
        ("6c Drag direction, corrected samples: classical program", drag_table(prog_corr, "scan_type")),
        ("7 NIST photos vs the 3D scan of the same case (inside the 3D coverage)", None),
    ]
    for letter, method in zip("abc", (DL, PROGRAM, REVIEWED)):
        part = photo[photo.method == method] if len(photo) else photo
        sections.append((f"7{letter} {method}", summary_table(part, "scan_type") if len(part) else pd.DataFrame()))
    sections.append(("7d paired differences on the same photos (mean IoU)",
                     paired_methods(photo, "miou", [(DL, PROGRAM), (DL, REVIEWED), (REVIEWED, PROGRAM)])))
    sections += [
        ("8 NIST photos vs the Dundee firing-pin circles (independent manual masks)",
         "Reference: " + DUNDEE_CITATION + ". Their firing-pin mask is a circle drawn around the round "
         "crater; it is compared with our class 3 (the dragged part lies outside the circle). Their "
         "breech-face mask is not scored: it is a ring out to about 0.86 of the primer radius that "
         "also covers the aperture shear, the dragged part and the gap around the crater, so it "
         "measures a different area. Two manual annotations (Dundee and our review) give an "
         "idea of the agreement a method can reach.\n"),
        ("8a firing-pin crater, by method and scan type", dundee_table(dund) if len(dund) else pd.DataFrame()),
        ("8b paired differences on the same photos (crater IoU)",
         paired_methods(dund, "crater_iou", [(DL, PROGRAM), (DL, REVIEWED)]) if len(dund) else pd.DataFrame()),
    ]

    run = info.get("args", {})
    text = ["# U-Net vs classical program", "",
            f"Results: `{args.results}`" + (f" ({run.get('epochs', '?')} epochs at {run.get('size', '?')} px"
                                            f"{', QUICK test run' if str(run.get('quick')) == 'True' else ''}; "
                                            f"GPU {info.get('gpu') or 'none'}; {info.get('minutes', '?')} min)"
                                            if info else ""),
            f"Samples with an out-of-fold prediction: {len(dl)} of {len(meta)} "
            f"({int(dl.corrected.sum())} corrected, {int((~dl.corrected).sum())} accepted).", "",
            "Scored inside the primer and averaged over samples. Mean IoU: the mean of the IoUs of the four "
            "colours present (breech face, aperture shear, firing-pin shear, dragged part). Pixel accuracy: "
            "the share of primer pixels with the right colour (0 = uncoloured counts as a colour). "
            f"95 % CI: bootstrap over cartridge cases ({BOOTSTRAP} resamples). Fold sd: the standard "
            "deviation of the fold means.",
            "The classical program is scored on the corrected samples only: on the accepted samples the "
            "reference is its own output. Report these figures with the limits in `cartridge-masking/dl/README.md`.", ""]
    for title, table in sections:
        text.append(f"## {title}" if title[1] == " " else f"### {title}")
        text.append("")
        if isinstance(table, str):
            text.append(table)
        elif table is not None:
            text.append(markdown(table.round(3) if len(table) else table))
    text.append("Photos left out of comparison 7: " + (", ".join(f"{s} ({why})" for s, why in skipped) or "none"))
    text.append("")
    text.append("Photos left out of comparison 8: " + (", ".join(f"{s} ({why})" for s, why in dund_skipped) or "none"))
    (args.out / "summary.md").write_text("\n".join(text) + "\n", encoding="utf-8")

    print("\n".join(text[:6]))
    show = ["scan_type", "n", "miou", "pixel_acc", "mean IoU 95% CI"]
    print("\n1 U-Net vs reviewed labels\n" + summary_table(dl, "scan_type")[show].round(3).to_string(index=False))
    pairs = paired(per)
    if len(pairs):
        print("\n2c corrected samples, U-Net minus classical (mean IoU)\n" + pairs.round(3).to_string(index=False))
    if len(photo):
        print("\n7 NIST photos vs 3D (mean IoU): "
              + ", ".join(f"{m} {photo[photo.method == m].miou.mean():.3f}" for m in (DL, PROGRAM, REVIEWED)
                          if (photo.method == m).any()) + f"  ({photo['sample'].nunique()} photos, {len(skipped)} left out)")
    if len(dund):
        print("8 NIST photos vs Dundee firing-pin circles (crater IoU): "
              + ", ".join(f"{m} {dund[dund.method == m].crater_iou.mean():.3f}" for m in (DL, PROGRAM, REVIEWED)
                          if (dund.method == m).any()) + f"  ({dund['sample'].nunique()} photos)")
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
