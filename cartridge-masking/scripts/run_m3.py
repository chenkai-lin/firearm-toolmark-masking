"""Milestone M3: the five layers on 2D photographs (23 AFTE + 6 NIST BF-S).

Works on the normalised dataset (canonical frame, primer radius 400 px). For the six
NIST Fadul photos, the result is compared with the 3D result of the same cartridge
case (M2), which serves as a reference.

Usage:
    python scripts/run_m3.py --normalized ../cartridge-9mm-normalized --dataset ../cartridge-9mm-baseline \
        --m2 outputs/m2 --out outputs/m3

Outputs (in --out), per photo <name>/: label.png, one mask per layer, overlay.png,
side_by_side.png (original | masks on scan | label map), label_source.png and
overlay_source.png (original photo frame), result.json.
Overall: m3_overview_afte.png, m3_overview_nist.png, m3_photo_vs_3d.png,
m3_summary.csv, m3_photo_vs_3d.csv.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from cartridge_mask import compose, viz
from cartridge_mask.calibers import get_caliber
from cartridge_mask.firearms import is_revolver
from cartridge_mask.segment2d import round_impression_2d
from cartridge_mask.normalize import OUTPUT_SIZE_PX, TARGET_RADIUS_PX, to_source_frame
from cartridge_mask.segment2d import (
    DRAG_MAX_WIDTH_2D,
    DRAG_MIN_PROMINENCE_2D,
    DRAG_WEAK_PROMINENCE_2D,
    SHEAR_AXIS_SEARCH_2D,
    SHEAR_MIN_RATIO_2D,
    SHEAR_MIN_COMPONENT_2D,
    SHEAR_WEAK_RATIO_2D,
    SHEAR_ZONE_OUTSIDE_2D,
    DARK_NOTCH_PRIOR_MIN_DEPTH,
    DRAG_PRIOR_DEG,
    DRAG_PRIOR_MIN_PROMINENCE_2D,
    DRAG_PRIOR_TOL_DEG,
    dark_tail_drag,
    enlarge_with_round_crater,
    extend_drag_tail,
    segment_aperture_2d,
    dark_notch_drag,
    segment_firing_pin_2d,
)
from cartridge_mask.segment3d import DragResult, analyse_drag, split_impression
from cartridge_mask.shear import detect_aperture_shear, grow_shear_patch

CROP = 430
BREECH_FACE_OUTER = 0.96     # x R: red stops just inside the primer/pocket gap (at R)
COMPARE_RADIUS = 0.78        # x R: photo vs 3D comparison inside the measured 3D area


def jsonable(obj):
    if isinstance(obj, dict):
        return {k: jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [jsonable(v) for v in obj]
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return round(float(obj), 4)
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


def crop(img: np.ndarray) -> np.ndarray:
    c = OUTPUT_SIZE_PX // 2
    return img[c - CROP:c + CROP, c - CROP:c + CROP].copy()


def drag_along_tail(drag: DragResult, tail: np.ndarray, centre) -> DragResult:
    """Arrow from the crater centre through the centroid of the light-blue drag part (DEVLOG #48).

    The outline peak can sit on one flank of a wide tail (arrow 30 deg off on #99, user review);
    the centroid follows the tail itself. The tip is the farthest tail pixel along that direction.
    """
    ys, xs = np.nonzero(tail)
    if len(xs) < 20:
        return drag
    ang_img = float(np.degrees(np.arctan2(ys.mean() - centre[1], xs.mean() - centre[0])) % 360)
    u = np.array([np.cos(np.radians(ang_img)), np.sin(np.radians(ang_img))])
    proj = (xs - centre[0]) * u[0] + (ys - centre[1]) * u[1]
    reach = float(proj.max())
    tip = (float(centre[0] + reach * u[0]), float(centre[1] + reach * u[1]))
    return dataclasses.replace(drag, angle_deg=round((-ang_img) % 360, 1), angle_image_deg=round(ang_img, 1), tip=tip)


DRAG_OFF_PRIOR_MIN_PROMINENCE = 0.50   # 9mm off-prior drags confirmed by the user: 0.56 and 1.09


def find_drag(fp, original_gray: np.ndarray, valid: np.ndarray, R: float, prior_cues_only: bool = False):
    """Drag cues in order of strength. Returns (drag, source, round part, elongated part).

    1. outline elongation >= DRAG_MIN_PROMINENCE_2D (any direction);
    2. black notch, depth >= 0.9 (any direction, DEVLOG #37);
    3. towards 3 o'clock only (orientation prior, DEVLOG #48, #50): weak outline elongation
       (>= 0.15), shallower black notch (depth >= 0.5), dark tail beyond the crater edge.
    ``prior_cues_only`` runs only the cues of step 3.
    """
    drag = analyse_drag(fp, min_prominence=DRAG_MIN_PROMINENCE_2D, weak_prominence=DRAG_WEAK_PROMINENCE_2D,
                        max_width_deg=DRAG_MAX_WIDTH_2D)
    notch_reasons: list[str] = []
    if not prior_cues_only:
        if drag.detected:
            return (drag, "outline") + split_impression(fp, drag)
        notch_drag, notch = dark_notch_drag(original_gray, valid, fp)
        if notch_drag.detected:
            return notch_drag, "black notch", fp.mask & ~notch, notch
        notch_reasons = notch_drag.reasons
    weak = analyse_drag(fp, min_prominence=DRAG_PRIOR_MIN_PROMINENCE_2D,
                        weak_prominence=DRAG_PRIOR_MIN_PROMINENCE_2D, max_width_deg=DRAG_MAX_WIDTH_2D)
    if weak.detected and near_prior(weak.angle_deg):
        return (weak, "outline + orientation prior") + split_impression(fp, weak)
    weak_notch, weak_notch_px = dark_notch_drag(original_gray, valid, fp, min_depth=DARK_NOTCH_PRIOR_MIN_DEPTH)
    if weak_notch.detected and near_prior(weak_notch.angle_deg):
        return weak_notch, "black notch + orientation prior", fp.mask & ~weak_notch_px, weak_notch_px
    tail = dark_tail_drag(original_gray, valid, fp, R)
    if tail.detected and near_prior(tail.angle_deg):
        return (tail, "dark tail + orientation prior") + split_impression(fp, tail)
    none = no_drag() if prior_cues_only else dataclasses.replace(drag, detected=False,
                                                                  reasons=drag.reasons + notch_reasons)
    return none, "none", fp.mask.copy(), np.zeros_like(fp.mask)


def near_prior(angle_deg: float | None) -> bool:
    """True if a drag direction lies within the orientation-prior window around 3 o'clock."""
    if angle_deg is None:
        return False
    return abs((angle_deg - DRAG_PRIOR_DEG + 180) % 360 - 180) <= DRAG_PRIOR_TOL_DEG


def photo_kind(row) -> str:
    """'AFTE photo', 'NIST BF-S photo' or 'NIST BF-R photo' (BF-R: same case, ring light)."""
    if row.source == "afte":
        return "AFTE photo"
    return "NIST BF-R photo" if "BF-R" in str(getattr(row, "photo_category", "")) else "NIST BF-S photo"


def disc(radius: float) -> np.ndarray:
    c = (OUTPUT_SIZE_PX - 1) / 2.0
    yy, xx = np.mgrid[0:OUTPUT_SIZE_PX, 0:OUTPUT_SIZE_PX]
    return np.hypot(xx - c, yy - c) <= radius


def no_drag() -> DragResult:
    return DragResult(False, None, None, (0.0, 0.0), None, 0.0, 0.0, 0.0)


def map_point(affine_inv: np.ndarray, p):
    return None if p is None else tuple(float(v) for v in affine_inv @ np.array([p[0], p[1], 1.0]))


def process(row, norm_dir: Path, dataset: Path, out_dir: Path) -> tuple[dict, np.ndarray, np.ndarray]:
    R = TARGET_RADIUS_PX
    gray_u8 = cv2.imread(str(norm_dir / row.output_image), cv2.IMREAD_GRAYSCALE)
    gray = gray_u8.astype(np.float32) / 255.0
    valid = cv2.imread(str(norm_dir / row.output_valid_mask), cv2.IMREAD_GRAYSCALE) > 0
    sat_path = norm_dir / row.output_image.replace("_norm.png", "_saturated.png")
    saturated = cv2.imread(str(sat_path), cv2.IMREAD_GRAYSCALE) > 0 if sat_path.exists() else np.zeros_like(valid)
    caliber = get_caliber(row.caliber)
    px_est = caliber.primer_radius_um / R            # estimated scale: SAAMI primer radius = R

    # Original photo in the canonical frame: true colours for the figure, true darkness for the notch cue.
    affine = np.array(json.loads(row.affine))
    original = cv2.imread(str(dataset / row.source_path), cv2.IMREAD_COLOR)
    original_canon = cv2.warpAffine(original, affine, (OUTPUT_SIZE_PX, OUTPUT_SIZE_PX), flags=cv2.INTER_LINEAR,
                                    borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    original_gray = cv2.cvtColor(original_canon, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0

    review: list[str] = []
    drag_source = "none"
    round_info: dict = {}
    # Revolver: round crater only, no drag and no aperture shear (DEVLOG #47).
    revolver = is_revolver(row.firearm)
    fp = round_impression_2d(gray, valid, R, pixel_um=px_est) if revolver else None
    if fp is None:
        fp = segment_firing_pin_2d(gray, valid, R, pixel_um=px_est)
    if fp is None and not revolver:
        # No dark basin around the centre (whole crater dark, #26): fall back to the round crater edge.
        fp = round_impression_2d(gray, valid, R, pixel_um=px_est)
        if fp is not None:
            round_info = {"round_used": True, "fallback": True}
            review.append("impression from the round crater fit only (no dark basin found): check")
    if fp is not None and revolver:
        drag, drag_source = no_drag(), "none (revolver)"
        ap = segment_aperture_2d(gray, valid, fp, saturated, R, pixel_um=px_est)
        regions_fp = compose.firing_pin_regions(fp.mask, np.zeros_like(fp.mask), False)
        shear = None
        ap_mask, crater_r = ap.mask, fp.crater_radius
        review += fp.reasons + ap.reasons
        ap_stats, fp_stats = ap.stats, fp.stats
    elif fp is None:
        review.append("no firing-pin impression found")
        drag, ap_mask = no_drag(), np.zeros_like(valid)
        regions_fp = {"firing_pin_shear": np.zeros_like(valid), "firing_pin_impression": np.zeros_like(valid)}
        shear = None
        crater_r = 0.0
        ap_stats, fp_stats = {}, {}
    else:
        drag, drag_source, round_part, elongated = find_drag(fp, original_gray, valid, R)
        # Large dark crater around a bright inner ring: use its round edge as the crater, after the
        # drag was found on the basin outline (enlarging first hides the elongation, DEVLOG #50).
        # Only when the basin shows no clear drag: a strongly elongated basin already holds the
        # whole impression, and the round fit then lands on the aperture ring (9mm Glock 48, P89,
        # H&K P95, Polymer80 in the M4 evaluation).
        weak_basin = drag_source == "none" or "prior" in drag_source
        if not round_info.get("fallback") and weak_basin:
            fp_big, round_info = enlarge_with_round_crater(gray, valid, fp, R, px_est)
            if round_info.get("round_used"):
                fp = fp_big
        if round_info.get("round_used"):
            if not drag.detected:
                drag, drag_source, _, _ = find_drag(fp, original_gray, valid, R, prior_cues_only=True)
            h_, w_ = fp.mask.shape
            yy_, xx_ = np.mgrid[0:h_, 0:w_]
            outside = np.hypot(xx_ - fp.crater_centre[0], yy_ - fp.crater_centre[1]) > 1.05 * fp.crater_radius
            if drag.detected:
                drag = dataclasses.replace(drag, start=fp.crater_centre)
                elongated = (elongated | split_impression(fp, drag)[1]) & outside
            else:
                elongated = np.zeros_like(fp.mask)
            round_part = fp.mask & ~elongated
        # A drag away from 3 o'clock needs a strong outline (orientation prior, DEVLOG #50).
        if drag.detected and not near_prior(drag.angle_deg) and drag.prominence < DRAG_OFF_PRIOR_MIN_PROMINENCE:
            review.append(f"elongation towards {drag.angle_deg:.0f} deg (prominence {drag.prominence:.2f}) "
                          "away from 3 o'clock: not drawn as drag")
            drag, drag_source = no_drag(), "none"
            round_part, elongated = fp.mask.copy(), np.zeros_like(fp.mask)
        if drag.detected and "prior" in drag_source:
            review.append(f"drag from a weak cue ({drag_source}): check")
        ap = segment_aperture_2d(gray, valid, fp, saturated, R, pixel_um=px_est)
        if drag.detected:                                # whole dark drag tail (DEVLOG #48)
            elongated = extend_drag_tail(original_gray, ap.mask, fp, drag, elongated, R,
                                         inner_frac=0.8 if round_info.get("round_used") else 1.05)
            round_part = round_part & ~elongated
            drag = drag_along_tail(drag, elongated, fp.crater_centre)
        regions_fp = compose.firing_pin_regions(round_part, elongated, drag.detected)
        # Evaluate the band inside the aperture outline and in a zone extended outwards; keep the
        # one with the stronger evidence (the striations lie on either side of the outline, DEVLOG #39).
        shear = max((detect_aperture_shear(gray, ap.mask, fp.mask, drag, min_ratio=SHEAR_MIN_RATIO_2D,
                                           weak_ratio=SHEAR_WEAK_RATIO_2D, allow_search=SHEAR_AXIS_SEARCH_2D,
                                           zone_outside=zo, min_component=SHEAR_MIN_COMPONENT_2D) for zo in (0.0, SHEAR_ZONE_OUTSIDE_2D)),
                    key=lambda sh: (sh.detected, sh.evidence_ratio))
        if shear.detected:                               # whole striated patch (DEVLOG #49)
            shear = dataclasses.replace(shear, mask=grow_shear_patch(
                gray, ap.mask, fp.mask, shear.mask, -shear.axis_deg, -shear.side_deg, R))
        ap_mask, crater_r = ap.mask, fp.crater_radius
        review += fp.reasons + ap.reasons + drag.reasons + [r for r in shear.reasons if r.startswith("weak")]
        ap_stats, fp_stats = ap.stats, fp.stats

    regions = {
        "breech_face": disc(BREECH_FACE_OUTER * R) & valid & ~ap_mask,
        "aperture_shear": shear.mask if shear is not None and shear.detected else np.zeros_like(valid),
        **regions_fp,
    }
    label = compose.compose_label_map(regions)

    sample_dir = out_dir / row.name
    sample_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(sample_dir / "label.png"), label)
    for key, m in compose.layer_masks(label).items():
        cv2.imwrite(str(sample_dir / f"{key}.png"), (m * 255).astype(np.uint8))
    overlay = compose.render_overlay(gray_u8, label, drag, crater_r, nodata=~valid)
    cv2.imwrite(str(sample_dir / "overlay.png"), overlay)

    label_img = compose.render_label(label, drag, crater_r, valid=valid)
    drag_txt = (f"drag {drag.angle_deg:.0f} deg ({drag_source}, {drag.prominence:.2f})" if drag.detected
                else f"no drag (prominence {drag.prominence:.2f} r)")
    if shear is None:
        shear_txt = "aperture shear: not evaluated"
    elif shear.detected:
        shear_txt = (f"aperture shear: axis {shear.axis_deg:.0f} deg ({shear.axis_source}), band at "
                     f"{shear.side_deg:.0f} deg, evidence ratio {shear.evidence_ratio:.1f}")
    else:
        shear_txt = f"aperture shear not drawn (evidence ratio {shear.evidence_ratio:.1f})"
    fp_txt = (f"impression {fp_stats['fp_area_to_primer_area']:.3f} of primer area, crater r ~"
              f"{fp_stats['fp_crater_radius_um']:.0f} um (est.)" if fp_stats else "no impression")
    title_src = photo_kind(row)
    figure = compose.side_by_side(crop(original_canon), crop(overlay), crop(label_img),
                                  title=f"{row.name}  ({title_src}, {row.caliber})",
                                  info=[f"{drag_txt}; {fp_txt}", shear_txt], warnings=review,
                                  drag_detected=drag.detected)
    cv2.imwrite(str(sample_dir / "side_by_side.png"), figure)

    # Source-frame copies.
    inv = cv2.invertAffineTransform(affine)
    label_src = to_source_frame(label, affine, original.shape[:2])
    drag_src = dataclasses.replace(drag, start=map_point(inv, drag.start), tip=map_point(inv, drag.tip)) \
        if drag.detected else drag
    cv2.imwrite(str(sample_dir / "label_source.png"), label_src)
    cv2.imwrite(str(sample_dir / "overlay_source.png"),
                compose.render_overlay(cv2.cvtColor(original, cv2.COLOR_BGR2GRAY), label_src, drag_src,
                                       crater_r / row.scale))

    primer_area = np.pi * R * R
    masks = compose.layer_masks(label)
    result = {
        "name": row.name, "source": row.source, "firearm": row.firearm, "specimen": row.specimen,
        "modality": "photo", "caliber": row.caliber,
        "estimated_pixel_um": round(px_est, 3), "primer_radius_px": R,
        "layers": {l.key: {"name": l.name, "region": l.region, "area_px": int(masks[l.key].sum()),
                           "area_to_primer_area": round(float(masks[l.key].sum()) / primer_area, 4)}
                   for l in compose.LAYERS},
        "firing_pin_impression": ({"crater_centre": [round(v, 2) for v in fp.crater_centre],
                                   "crater_radius_px": round(fp.crater_radius, 2), **fp_stats} if fp else None),
        "drag": dataclasses.asdict(drag),
        "aperture_shear": ({"detected": shear.detected, "axis_deg": shear.axis_deg, "axis_source": shear.axis_source,
                            "side_deg": shear.side_deg, "evidence_ratio": shear.evidence_ratio,
                            "confidence": shear.confidence, **shear.stats} if shear is not None else None),
        "aperture_region": ap_stats,
        "round_crater": round_info,
        "drag_source": drag_source,
        "needs_review": bool(review), "review_reasons": review,
        "angle_convention": "degrees counter-clockwise from +x as displayed (y up)",
        "scale_note": "micrometre values are estimates: primer radius assumed to be the SAAMI value",
    }
    (sample_dir / "result.json").write_text(json.dumps(jsonable(result), indent=2), encoding="utf-8")

    summary = {
        "name": row.name, "source": row.source, "firearm": row.firearm, "specimen": row.specimen,
        "impression_found": fp is not None,
        "impression_area_frac": fp_stats.get("fp_area_to_primer_area"),
        "rim_contrast": fp_stats.get("rim_contrast"), "rim_fraction": fp_stats.get("rim_fraction"),
        "drag_detected": drag.detected, "drag_angle_deg": drag.angle_deg, "drag_prominence": drag.prominence,
        "drag_width_deg": drag.width_deg, "drag_source": drag_source, "aperture_method": ap_stats.get("aperture_method"),
        "aperture_area_frac": ap_stats.get("aperture_area_to_primer_area"),
        "shear_detected": bool(shear is not None and shear.detected),
        "shear_evidence_ratio": shear.evidence_ratio if shear is not None else None,
        "needs_review": bool(review), "review_reasons": "; ".join(review),
    }
    tile = crop(overlay)
    label_name = row.firearm if row.source == "afte" else f"{row.specimen} ({photo_kind(row)[5:]})"
    viz.put_lines(tile, [(label_name, viz.COLOUR_TEXT), (drag_txt, viz.COLOUR_TEXT)]
                  + [("REVIEW: " + review[0][:48], viz.COLOUR_WARN)] if review else
                  [(label_name, viz.COLOUR_TEXT), (drag_txt, viz.COLOUR_TEXT)], scale=0.6)
    return summary, tile, label


def compare_with_3d(photo_label: np.ndarray, label_3d: np.ndarray) -> dict:
    """IoU of photo vs 3D layers inside the measured 3D area (same canonical frame)."""
    common = disc(COMPARE_RADIUS * TARGET_RADIUS_PX)

    def iou(a, b):
        a, b = a & common, b & common
        u = (a | b).sum()
        return round(float((a & b).sum() / u), 3) if u else None

    return {
        "iou_impression": iou(np.isin(photo_label, (3, 4)), np.isin(label_3d, (3, 4))),
        "iou_breech_face": iou(photo_label == 1, label_3d == 1),
        "iou_aperture_shear": iou(photo_label == 2, label_3d == 2),
    }


def main() -> None:
    ap_ = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap_.add_argument("--normalized", type=Path, required=True)
    ap_.add_argument("--dataset", type=Path, required=True)
    ap_.add_argument("--m2", type=Path, default=Path("outputs/m2"))
    ap_.add_argument("--out", type=Path, default=Path("outputs/m3"))
    ap_.add_argument("--match", default=None, help="regex on sample names: process only these")
    args = ap_.parse_args()

    log = pd.read_csv(args.normalized / "normalization_log.csv")
    photos = log[log.modality == "photo"]
    if args.match:
        photos = photos[photos.name.str.contains(args.match, regex=True)]
    rows, tiles_afte, tiles_nist, compare_rows, compare_tiles = [], [], [], [], []
    failures = []
    for row in photos.itertuples():
        try:
            summary, tile, label = process(row, args.normalized, args.dataset, args.out)
        except Exception as exc:                       # one bad sample must not stop the batch
            failures.append({"name": row.name, "error": repr(exc)})
            print(f"FAILED {row.name}: {exc!r}")
            continue
        rows.append(summary)
        (tiles_afte if row.source == "afte" else tiles_nist).append(tile)
        msg = f"{summary['name']:52s} fp={summary['impression_found']!s:5s} drag={summary['drag_detected']!s:5s} " \
              f"shear={summary['shear_detected']!s:5s} review={summary['needs_review']}"
        x3 = log[(log.specimen == row.specimen) & (log.modality == "x3p")] if row.source != "afte" else log.iloc[:0]
        if len(x3) and (args.m2 / x3.iloc[0]["name"] / "label.png").exists():
            d3 = args.m2 / x3.iloc[0]["name"]
            label_3d = cv2.imread(str(d3 / "label.png"), cv2.IMREAD_UNCHANGED)
            cmp = {"specimen": row.specimen, "photo": photo_kind(row), **compare_with_3d(label, label_3d)}
            r3 = json.loads((d3 / "result.json").read_text(encoding="utf-8"))
            r2 = json.loads((args.out / row.name / "result.json").read_text(encoding="utf-8"))
            cmp["drag_3d"] = r3["drag"]["angle_deg"]
            cmp["drag_photo"] = r2["drag"]["angle_deg"]
            cmp["shear_3d"] = r3["aperture_shear"]["detected"]
            cmp["shear_photo"] = bool(r2["aperture_shear"] and r2["aperture_shear"]["detected"])
            compare_rows.append(cmp)
            msg += f" | vs 3D: IoU impression {cmp['iou_impression']}, breech face {cmp['iou_breech_face']}"
            tile_3d = crop(cv2.imread(str(d3 / "overlay.png")))
            viz.put_lines(tile_3d, [(f"{row.specimen} (3D, M2)", viz.COLOUR_TEXT)], scale=0.6)
            compare_tiles += [tile, tile_3d]
        print(msg)

    pd.DataFrame(rows).to_csv(args.out / "m3_summary.csv", index=False)
    if failures:
        pd.DataFrame(failures).to_csv(args.out / "failures.csv", index=False)
    pd.DataFrame(compare_rows).to_csv(args.out / "m3_photo_vs_3d.csv", index=False)
    for name, tiles, cols in (("m3_overview_afte.png", tiles_afte, 6), ("m3_overview_nist.png", tiles_nist, 3),
                              ("m3_photo_vs_3d.png", compare_tiles, 4)):
        if tiles:
            sheet = viz.contact_sheet(tiles, columns=cols, cell_height=420)
            cv2.imwrite(str(args.out / name), np.vstack([sheet, compose.legend(sheet.shape[1], True)]))


if __name__ == "__main__":
    main()
