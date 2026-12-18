"""Milestone M0: normalise the 9mm baseline dataset into one canonical frame.

Every sample is centred on its primer and rescaled so that the primer radius is
400 px on a 1280 x 1280 canvas. Photos get uniform lighting and contrast; x3p
scans are plane-levelled and rendered as hillshade with a fixed light direction.

Usage:
    # 9mm baseline: reproduces the approved normalisation (NIST photo scale not used, DEVLOG #55)
    python scripts/normalize_dataset.py --input ../cartridge-9mm-baseline --out ../cartridge-9mm-normalized --nist-photo-scale ignore
    # other calibers (M5): the known NIST photo scale guides the primer detection (DEVLOG #41, #44)
    python scripts/normalize_dataset.py --input ../cartridge-images-v2-other --out ../cartridge-other-normalized

Outputs (in --out):
    afte/, nist_fadul_photo/, nist_fadul_x3p/{hillshade,height}/   normalised images + valid masks
    review/<name>_review.png                 original + detection | normalised + reference circle
    contact_sheet_original_vs_normalized.png all review panels on one sheet
    fadul_photo_vs_x3p.png                   orientation check: photo | x3p as stored | x3p flipped
    normalization_log.csv, needs_review.csv  per-sample parameters and flags
    README.md                                description of the folder
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import re
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from cartridge_mask import viz
from cartridge_mask.io_x3p import read_x3p
from cartridge_mask.normalize import (
    FLAT_FIELD_SIGMA,
    HILLSHADE_VERT_EXAG,
    OUTPUT_SIZE_PX,
    PLANE_THRESHOLD_UM,
    TARGET_RADIUS_PX,
    normalize_photo,
    normalize_x3p,
    source_window,
)
from cartridge_mask.preprocess import LIGHT_ALTITUDE_DEG, LIGHT_AZIMUTH_DEG, hillshade_u8, to_gray_float
from cartridge_mask.calibers import get_caliber
from cartridge_mask.primer import GAP_TO_FACE_RATIO, detect_primer_photo, detect_primer_x3p

# inventory photo_category -> (kind, photo framing). Other categories (e.g. NIST 3DVM renderings,
# which are NIST's own renderings of the x3p data, not measurements) are skipped.
# BF-S and BF-R are two 2D photos of the SAME case under different lighting (side light / ring light).
CATEGORIES = {
    "photo": ("afte", "full_head"),
    "2d-photo-BF-S": ("photo", "primer_closeup"),
    "2d-photo-BF-R": ("photo-bfr", "primer_closeup"),
    "3d-topography-x3p": ("x3p", None),
}


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", str(text).lower()).strip("-")


# NIST NRBTD BF-S / BF-R photos share one scale: 2.547 um/px at full resolution (2592 px wide).
# Derived from the Fadul half-resolution photos (primer gap r = 435 px <-> SAAMI 2.216 mm) and
# confirmed on Lightstone (BF-S gap r = 875-882 px) and on Kong (user-confirmed gap ~877 px), DEVLOG #41.
NIST_PHOTO_UM_PER_PX_FULL = 2216.0 / 870.0
NIST_PHOTO_FULL_WIDTH = 2592


def study_slug(study: str) -> str:
    """Short study name: Fadul2011 -> fadul, Lightstone_2010 -> lightstone, CTS_15-526 -> cts."""
    return slug(re.sub(r"\d+$", "", re.split(r"[_ ]", str(study))[0])) or slug(study)


def output_folder(row) -> str:
    """Output folder per source / caliber / study (9mm layout unchanged: afte/, nist_fadul_photo/, nist_fadul_x3p/)."""
    kind = CATEGORIES[row.photo_category][0]
    if row.source == "afte":
        cal = get_caliber(row.caliber).key
        return "afte" if cal == "9mm" else f"afte_{cal}"
    return f"nist_{study_slug(row.study)}_{kind.replace('-', '_')}"


def sample_name(row) -> str:
    """<source>_<firearm>_<specimen>[_<modality>] in lower-case ASCII."""
    if row.source == "afte":
        card = re.search(r"(\d+)_sectioned", row.filename)
        return f"afte_{slug(row.firearm_model)}_{card.group(1) if card else slug(Path(row.filename).stem)}"
    kind = CATEGORIES[row.photo_category][0]                 # photo / photo-bfr / x3p
    return f"nist-{study_slug(row.study)}_{slug(row.firearm_model)}_{slug(row.specimen)}_{kind}"


def write_png(path: Path, img: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), img):
        raise OSError(f"could not write {path}")


def process(row, in_dir: Path, out_dir: Path, override=None,
            use_photo_scale: bool = True) -> tuple[dict, np.ndarray, dict]:
    """Detect, normalise and write one sample. Returns (log record, review panel, extra images).

    ``use_photo_scale``: pass the known NIST photo scale to the primer detection of NIST close-up
    photos (M5 behaviour: narrow gap search #41, face-edge centring #44). False detects the primer
    from the image alone, which is how the approved 9mm normalisation was made (DEVLOG #55).
    """
    t0 = time.time()
    kind, framing = CATEGORIES[row.photo_category]
    folder = output_folder(row)
    name = sample_name(row)
    src = in_dir / row.path
    extra: dict = {}

    caliber = get_caliber(row.caliber)
    if row.photo_category == "3d-topography-x3p":
        surface = read_x3p(src)
        det = detect_primer_x3p(surface, caliber=caliber.key)
        norm = normalize_x3p(surface, det)
        rel_img = Path(folder) / "hillshade" / f"{name}_norm.png"
        rel_valid = Path(folder) / "hillshade" / f"{name}_valid.png"
        rel_height = Path(folder) / "height" / f"{name}_height.tif"
        (out_dir / rel_height).parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(out_dir / rel_height), norm.height_um.astype(np.float32)):
            raise OSError(f"could not write {rel_height}")
        original_vis = hillshade_u8(surface.height_um, surface.dx_um, surface.valid_mask)
        src_h, src_w = surface.shape
        modality = "x3p"
        info = [f"pixel {norm.pixel_um:.3f} um (source {surface.dx_um:.3f} um)",
                f"measurable face r = {det.diagnostics['face_radius_um']:.0f} um",
                f"plane inliers {norm.stats['plane_inlier_fraction']:.2f}"]
        extra["x3p"] = norm.image_u8
    else:
        image = cv2.imread(str(src), cv2.IMREAD_COLOR)
        pixel_um = None
        if use_photo_scale and row.source == "nist_nrbtd" and framing == "primer_closeup":
            pixel_um = NIST_PHOTO_UM_PER_PX_FULL * NIST_PHOTO_FULL_WIDTH / image.shape[1]
        det = override if override is not None else \
            detect_primer_photo(to_gray_float(image), framing, caliber=caliber.key, pixel_um=pixel_um)
        norm = normalize_photo(image, det)
        rel_img = Path(folder) / f"{name}_norm.png"
        rel_valid = Path(folder) / f"{name}_valid.png"
        rel_height = None
        write_png(out_dir / folder / f"{name}_saturated.png", (norm.saturated * 255).astype(np.uint8))
        original_vis = image
        src_h, src_w = image.shape[:2]
        modality = "photo"
        ratio = det.diagnostics.get("primer_to_rim_ratio") or det.diagnostics.get("primer_to_face_ratio")
        ratio_name = "primer/rim" if framing == "full_head" else "primer/face"
        info = [f"primer r = {det.primer.r:.1f} px, scale x{norm.scale:.3f}",
                f"{ratio_name} {'n/a' if ratio is None else f'{ratio:.3f}'}, ring inliers {det.diagnostics['ring_inlier_ratio']:.2f}"]
        if kind == "photo" and framing == "primer_closeup":
            extra["photo"] = norm.image_u8

    write_png(out_dir / rel_img, norm.image_u8)
    write_png(out_dir / rel_valid, (norm.valid * 255).astype(np.uint8))

    reasons = list(det.reasons)
    if modality == "photo" and norm.stats["primer_disc_valid_fraction"] < 0.98:
        reasons.append(f"primer disc only {norm.stats['primer_disc_valid_fraction']:.0%} covered by source")
    x0, y0, x1, y1 = source_window(norm.affine)
    d = det.diagnostics
    record = {
        "name": name,
        "source": row.source,
        "study": row.study,
        "caliber": caliber.key,
        "firearm": row.firearm_model,
        "specimen": row.specimen if isinstance(row.specimen, str) else "",
        "photo_category": row.photo_category,      # BF-S / BF-R = same case, side light / ring light
        "modality": modality,
        "framing": framing or "x3p",
        "source_path": row.path,
        "source_width": src_w,
        "source_height": src_h,
        "primer_cx": round(det.primer.cx, 2),
        "primer_cy": round(det.primer.cy, 2),
        "primer_r": round(det.primer.r, 2),
        "case_rim_r": round(det.case_rim.r, 2) if det.case_rim else None,
        "face_r": round(det.face.r, 2) if det.face else None,
        "primer_to_rim_ratio": d.get("primer_to_rim_ratio"),
        "primer_to_face_ratio": d.get("primer_to_face_ratio") if modality == "photo" else d.get("face_to_primer_ratio"),
        "ring_inlier_ratio": d.get("ring_inlier_ratio", d.get("hull_inlier_ratio")),
        "gap_contrast": d.get("gap_contrast"),
        "centre_drift_px": d.get("centre_drift_px"),
        "method": det.method,
        "confidence": det.confidence,
        "scale": round(norm.scale, 5),
        "affine": json.dumps(np.round(norm.affine, 6).tolist()),
        "source_window_x0": round(x0, 1),
        "source_window_y0": round(y0, 1),
        "source_window_x1": round(x1, 1),
        "source_window_y1": round(y1, 1),
        "canonical_pixel_um": round(norm.pixel_um, 4) if norm.pixel_um else None,
        "output_valid_fraction": norm.stats["output_valid_fraction"],
        "primer_disc_valid_fraction": norm.stats["primer_disc_valid_fraction"],
        "saturated_fraction": norm.stats.get("saturated_fraction"),
        "plane_inlier_fraction": norm.stats.get("plane_inlier_fraction"),
        "needs_review": bool(reasons),
        "review_reasons": "; ".join(reasons),
        "output_image": rel_img.as_posix(),
        "output_valid_mask": rel_valid.as_posix(),
        "output_height": rel_height.as_posix() if rel_height else "",
        "seconds": round(time.time() - t0, 2),
    }
    panel = viz.review_panel(original_vis, det.primer, det.case_rim, det.face, norm.image_u8,
                             TARGET_RADIUS_PX, title=name, info=info, warnings=reasons)
    write_png(out_dir / "review" / f"{name}_review.png", panel)
    extra["_detection"] = det
    return record, panel, extra


def resolve_lighting_pairs(results: dict, in_dir: Path, out_dir: Path, tol: float = 0.03,
                           use_photo_scale: bool = True) -> list[str]:
    """Cross-check BF-S / BF-R photos of the same NIST case (DEVLOG #42).

    Both photos show the same case in the same position, only the lighting differs, so their
    primer circles must coincide. If the centres differ by more than ``tol`` x radius, the
    detection with the higher per-angle ring support is used for both photos (the other is
    re-normalised with it) and both are flagged for review. ``results`` maps
    (study, specimen) -> {category: (row, record, panel, extra)}; it is updated in place.
    Returns a log of the decisions.
    """
    notes = []
    for key, by_cat in results.items():
        if not {"2d-photo-BF-S", "2d-photo-BF-R"} <= set(by_cat):
            continue
        a, b = by_cat["2d-photo-BF-S"], by_cat["2d-photo-BF-R"]
        da, db = a[3]["_detection"], b[3]["_detection"]
        diff = float(np.hypot(da.primer.cx - db.primer.cx, da.primer.cy - db.primer.cy))
        if diff <= tol * max(da.primer.r, db.primer.r):
            continue
        support = lambda d: d.diagnostics.get("ring_inlier_ratio", 0.0)
        keep, redo, keep_cat, redo_cat = (a, b, "BF-S", "BF-R") if support(da) >= support(db) else (b, a, "BF-R", "BF-S")
        dk = keep[3]["_detection"]
        note = (f"BF-S/BF-R centres differed by {diff:.0f}px; used the {keep_cat} detection "
                f"(ring support {support(dk):.2f} vs {support(redo[3]['_detection']):.2f})")
        override = dataclasses.replace(dk, reasons=list(dk.reasons) + [note], needs_review=True)
        redo_cat_full = "2d-photo-" + redo_cat
        by_cat[redo_cat_full] = (redo[0],) + process(redo[0], in_dir, out_dir, override=override,
                                                     use_photo_scale=use_photo_scale)
        rec_keep = keep[1]
        rec_keep["needs_review"] = True
        rec_keep["review_reasons"] = "; ".join(r for r in [rec_keep["review_reasons"], note] if r)
        notes.append(f"{key}: {note}")
    return notes


def orientation_panel(pairs: dict, crop: int = 440) -> np.ndarray:
    """Per Fadul specimen: normalised photo | x3p in image orientation | x3p flipped again (centre crop).

    The middle column is what the pipeline uses (file rows flipped, DEVLOG #13);
    the right column is the raw file row order, shown for comparison.
    """
    c = OUTPUT_SIZE_PX // 2
    rows = []
    for spec in sorted(pairs):
        p = pairs[spec]
        if "photo" not in p or "x3p" not in p:
            continue
        tiles = [p["photo"], p["x3p"], cv2.flip(p["x3p"], 0)]
        tiles = [viz.to_bgr(t[c - crop:c + crop, c - crop:c + crop]) for t in tiles]
        for t, label in zip(tiles, ["photo (BF-S)", "x3p used (image orientation)", "x3p raw file row order"]):
            viz.put_lines(t, [(f"{spec}: {label}", viz.COLOUR_TEXT)], scale=0.8)
        rows.append(np.hstack([viz.fit_height(t, 420) for t in tiles]))
    return np.vstack(rows)


README_TEMPLATE = """# cartridge-9mm-normalized

Normalized (pre-masking) images of the 9mm baseline pack
(`../cartridge-9mm-baseline`). Generated by
`cartridge-masking/scripts/normalize_dataset.py` on {date}. Do not edit by hand:
re-run the script instead.

## What "normalized" means here

Every sample is placed in the same canonical frame:

| Property | Value |
|---|---|
| Canvas | {size} x {size} px, 8-bit grayscale PNG |
| Primer centre | canvas centre ({c:.1f}, {c:.1f}) |
| Primer radius | {r} px (green circle in the review panels) |
| Field of view | 1.6 x primer diameter |
| Physical scale (x3p) | SAAMI primer radius / {r} px ({px_note}) |

The primer edge is defined as the **primer/pocket gap** (the dark ring around the
primer cup). This is the physical primer cup edge (SAAMI Small Pistol primer
4.432 mm, Large Pistol 5.334 mm). Caliber-specific values come from
`cartridge-masking/src/cartridge_mask/calibers.py`. Calibers in this folder:
{calibers}.

### Photos (AFTE `afte/`, NIST BF-S `nist_fadul_photo/`)
1. Primer centre: radial-symmetry search (gradient alignment), then a per-angle
   fit of the gap ring (RANSAC circle), iterated until stable.
   - AFTE (whole case head visible): the gap is the darkest ring near the
     caliber's expected gap/rim ratio x the case-rim radius ({rim_note}).
   - NIST BF-S (primer close-up): the gap is the darkest ring near
     {face_ratio} x the bright primer-face radius.
   - Known NIST photo scale: {photo_scale_note}.
2. Crop + rescale with the affine transform (cubic up-sampling, anti-aliased
   down-sampling). Areas outside the source photo are black, and their
   `_valid.png` value is 0.
3. Lighting: flat-field division by a Gaussian background (sigma {ff_sigma:.0f} px);
   CLAHE (clip 2.0, 8 x 8 tiles); fixed mean 128 / SD 48. Saturated specular
   highlights (source gray >= 0.98) are **kept**, not inpainted (inpainting left
   dashed artefacts), and are marked in `<name>_saturated.png` so that later steps
   can ignore them.

### 3D scans (`nist_fadul_x3p/`)
The x3p field of view (about 3.76 mm) is smaller than the primer (4.43 mm), so
the primer edge is not measured.
1. Centre: circle fitted to the measured primer-face disc. Radius: physical
   SAAMI primer radius (2.216 mm).
2. Levelling: RANSAC plane (threshold {plane_thr} um) on the primer face; the
   breech-face plane becomes height 0.
3. Resampled to the canonical frame: `height/<name>_height.tif` (float32, um,
   NaN = not measured).
4. `hillshade/<name>_norm.png`: shaded relief, light azimuth {az:.0f} deg (upper
   left), altitude {alt:.0f} deg, vertical exaggeration {vx}. 0 = no data.

## Files

| Path | Content |
|---|---|
| `afte/<name>_norm.png`, `_valid.png`, `_saturated.png` | 23 AFTE photos |
| `nist_fadul_photo/<name>_norm.png`, `_valid.png`, `_saturated.png` | 6 NIST BF-S photos |
| `nist_fadul_x3p/hillshade/<name>_norm.png`, `_valid.png` | 6 x3p hillshade renderings |
| `nist_fadul_x3p/height/<name>_height.tif` | 6 levelled height maps (float32 um) |
| `review/<name>_review.png` | original + detected circles, next to the normalized image + reference circle |
| `contact_sheet_original_vs_normalized.png` | all review panels on one sheet |
| `fadul_photo_vs_x3p.png` | orientation check for the same 6 cases: photo, x3p as used (image orientation), x3p in raw file row order |
| `normalization_log.csv` | one row per sample (detection, transform, quality); `affine` maps source px to canonical px |
| `needs_review.csv` | samples flagged for manual review (empty if none) |

Naming: `<source>_<firearm>_<specimen>[_<modality>]`, for example
`afte_glock-48_559`, `nist-fadul_ruger-p95_fadul-2-1_x3p`.

## Review checklist

1. In each review panel, does the green circle on the **left** sit on the dark
   primer/pocket gap?
2. On the **right**, is the primer centred, and does the green r = 400 px circle
   coincide with the gap?
3. Is the lighting even across the canvas, with no strong one-sided gradient?
4. In `fadul_photo_vs_x3p.png`, does the middle column (x3p as used) show the
   same layout as the photo, for example the position of the striated
   aperture-shear marks and of the breaks in the aperture ring? The pipeline
   flips x3p rows into image orientation (ISO 5436-2 has Y pointing up). This
   was chosen from a rotation-invariant correlation test; see DEVLOG #13 in
   `cartridge-masking/docs/DEVLOG.md`.

## 3D scans: what to expect

The x3p images look smaller than the photos. This is correct: the scans only
measure the primer face out to a radius of about 1.8 mm (r ≈ 330 px here). The
primer edge (r = 400 px, the green circle) lies outside the measured area.
"""


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", type=Path, required=True, help="baseline pack folder (contains inventory.csv)")
    ap.add_argument("--out", type=Path, required=True, help="output folder for the normalized dataset")
    ap.add_argument("--inventory", default="inventory.csv", help="inventory file name inside --input")
    ap.add_argument("--files", nargs="*", help="only these file names (default: all)")
    ap.add_argument("--nist-photo-scale", choices=("use", "ignore"), default="use",
                    help="NIST close-up photos: 'use' the known photo scale to guide the primer detection "
                         "(default, DEVLOG #41, #44) or 'ignore' it and detect from the image alone, as in "
                         "the approved 9mm normalisation (DEVLOG #55)")
    args = ap.parse_args()
    use_scale = args.nist_photo_scale == "use"

    inv = pd.read_csv(args.input / args.inventory)
    skipped = inv[~inv.photo_category.isin(CATEGORIES)]
    if len(skipped):
        print(f"skipping {len(skipped)} files of categories {sorted(skipped.photo_category.unique())} "
              "(not measurements)")
    inv = inv[inv.photo_category.isin(CATEGORIES)]
    if args.files:
        inv = inv[inv.filename.isin(args.files)]
    args.out.mkdir(parents=True, exist_ok=True)
    results, failures = {}, []                     # (study, specimen or path) -> {category: (row, record, panel, extra)}
    for row in inv.itertuples():
        try:
            out = process(row, args.input, args.out, use_photo_scale=use_scale)
        except Exception as exc:                       # one bad sample must not stop the batch
            failures.append({"path": row.path, "error": repr(exc)})
            print(f"FAILED {row.path}: {exc!r}")
            continue
        key = (row.study, row.specimen) if isinstance(row.specimen, str) else (row.study, row.path)
        results.setdefault(key, {})[row.photo_category] = (row,) + out
        record = out[0]
        flag = f"REVIEW: {record['review_reasons']}" if record["needs_review"] else "ok"
        print(f"{record['name']:58s} r={record['primer_r']:7.1f} scale={record['scale']:.3f} "
              f"[{record['seconds']:.1f}s] {flag}")
    for note in resolve_lighting_pairs(results, args.input, args.out, use_photo_scale=use_scale):
        print("PAIR", note)

    records, panels, labels, colours, pairs = [], [], [], [], {}
    for by_cat in results.values():
        for _, record, panel, extra in by_cat.values():
            records.append(record)
            panels.append(panel)
            labels.append(record["name"] + ("  [REVIEW]" if record["needs_review"] else ""))
            colours.append(viz.COLOUR_WARN if record["needs_review"] else viz.COLOUR_TEXT)
            images = {k: v for k, v in extra.items() if not k.startswith("_")}
            if images:
                pairs.setdefault(record["specimen"], {}).update(images)

    log = pd.DataFrame(records)
    log.to_csv(args.out / "normalization_log.csv", index=False)
    log[log.needs_review].to_csv(args.out / "needs_review.csv", index=False)
    write_png(args.out / "contact_sheet_original_vs_normalized.png",
              viz.contact_sheet(panels, columns=5, cell_height=300, labels=labels, label_colours=colours))
    if any("photo" in p and "x3p" in p for p in pairs.values()):
        write_png(args.out / "fadul_photo_vs_x3p.png", orientation_panel(pairs))
    pd.DataFrame(failures, columns=["path", "error"]).to_csv(args.out / "failures.csv", index=False)
    cals = [get_caliber(c) for c in sorted(inv.caliber.astype(str).unique())]
    (args.out / "README.md").write_text(README_TEMPLATE.format(
        date=time.strftime("%Y-%m-%d"), size=OUTPUT_SIZE_PX, c=(OUTPUT_SIZE_PX - 1) / 2, r=TARGET_RADIUS_PX,
        calibers=", ".join(c.name for c in cals),
        px_note="; ".join(f"{c.key}: {c.primer_radius_um:.0f} um / {TARGET_RADIUS_PX} px = "
                          f"{c.primer_radius_um / TARGET_RADIUS_PX:.3f} um per px" for c in cals),
        rim_note="; ".join(f"{c.key}: {c.expected_gap_to_rim_ratio:.3f}" for c in cals),
        face_ratio=GAP_TO_FACE_RATIO,
        photo_scale_note=("used to guide the primer detection (`--nist-photo-scale use`, DEVLOG #41, #44)"
                          if use_scale else "not used; the primer is detected from the image alone "
                          "(`--nist-photo-scale ignore`), as in the approved 9mm normalisation (DEVLOG #55)"),
        ff_sigma=FLAT_FIELD_SIGMA, plane_thr=PLANE_THRESHOLD_UM, az=LIGHT_AZIMUTH_DEG,
        alt=LIGHT_ALTITUDE_DEG, vx=HILLSHADE_VERT_EXAG), encoding="utf-8")
    print(f"\n{len(log)} samples, {int(log.needs_review.sum())} flagged for review -> {args.out}")


if __name__ == "__main__":
    main()
