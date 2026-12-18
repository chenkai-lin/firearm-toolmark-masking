"""Milestone M2: all five layers on the 3D scans (canonical frame), plus source-frame copies.

Usage:
    python scripts/run_m2.py --normalized ../cartridge-9mm-normalized --dataset ../cartridge-9mm-baseline --out outputs/m2

Outputs (in --out):
    <name>/label.png               uint8 label map, 0 = background, 1-4 = layers (layer order)
    <name>/<layer>.png             one binary mask per layer
    <name>/overlay.png             layers on the hillshade, with the drag arrow
    <name>/side_by_side.png        summary figure: original | masks on scan | label map
    <name>/label_source.png        label map mapped back to the original x3p frame (if --dataset)
    <name>/overlay_source.png      overlay in the original x3p frame (if --dataset)
    <name>/result.json             geometry, drag, aperture shear, areas, flags
    m2_overview.png                overlays of all scans
    m2_summary.csv                 one row per scan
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
from cartridge_mask.firearms import is_revolver
from cartridge_mask.io_x3p import read_x3p
from cartridge_mask.normalize import OUTPUT_SIZE_PX, TARGET_RADIUS_PX, to_source_frame
from cartridge_mask.preprocess import hillshade_u8
from cartridge_mask.segment3d import (
    _disk,
    analyse_drag,
    segment_aperture_3d,
    segment_firing_pin_3d,
    split_impression,
)
from cartridge_mask.shear import detect_aperture_shear, grow_shear_patch

SHEAR_ZONE_OUTSIDE_3D = 0.15   # x R: also search / grow outside the aperture outline (DEVLOG #49)
SHEAR_OUTSIDE_GAIN_3D = 0.85   # grow outwards if outer-zone evidence >= 0.85 x inner (Lightstone 0.93-0.99, Fadul 0.64-0.76)
CROP = 430         # half-size of the figure crop around the canvas centre (primer edge at 400)


def jsonable(obj):
    if isinstance(obj, dict):
        return {k: jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [jsonable(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return round(float(obj), 4)
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


def crop(img: np.ndarray) -> np.ndarray:
    c = OUTPUT_SIZE_PX // 2
    return img[c - CROP:c + CROP, c - CROP:c + CROP].copy()


def map_point(affine_inv: np.ndarray, p):
    return None if p is None else tuple(float(v) for v in affine_inv @ np.array([p[0], p[1], 1.0]))


def process(row, norm_dir: Path, dataset: Path | None, out_dir: Path) -> tuple[dict, np.ndarray]:
    height = cv2.imread(str(norm_dir / row.output_height), cv2.IMREAD_UNCHANGED)
    valid = cv2.imread(str(norm_dir / row.output_valid_mask), cv2.IMREAD_GRAYSCALE) > 0
    hill = cv2.imread(str(norm_dir / row.output_image), cv2.IMREAD_GRAYSCALE)
    px = row.canonical_pixel_um
    face_r = row.face_r * row.scale
    R = TARGET_RADIUS_PX

    fp = segment_firing_pin_3d(height, valid, px)
    drag = analyse_drag(fp)
    ap = segment_aperture_3d(height, valid, fp, px, face_radius_px=face_r)
    revolver = is_revolver(row.firearm)
    if revolver:                                   # no drag, no aperture shear (DEVLOG #47)
        drag = dataclasses.replace(drag, detected=False, reasons=["revolver: no drag by rule"])
    round_part, elongated_part = split_impression(fp, drag)
    texture = hill.astype(np.float32) / 255.0
    # Inside the aperture outline, and in a zone extended outwards: the striated plateau can lie
    # outside the outline (Lightstone, user review; same as photos, DEVLOG #39, #49).
    # Only when no band is found inside the outline: on Fadul the band lies inside and the
    # user-confirmed labels are the narrow band (M4 evaluation: growing it lowered IoU 0.86 -> 0.66).
    shear = detect_aperture_shear(texture, ap.mask, fp.mask, drag)
    outside = detect_aperture_shear(texture, ap.mask, fp.mask, drag, zone_outside=SHEAR_ZONE_OUTSIDE_3D)
    shear_outside_ratio = outside.evidence_ratio
    # Grow outwards when the striations are stronger with the outer zone included (Lightstone
    # crescent, user review #128/#132/#134), or when only the outer zone shows them.
    if outside.detected and (not shear.detected or outside.evidence_ratio > shear.evidence_ratio * SHEAR_OUTSIDE_GAIN_3D):
        grown = grow_shear_patch(texture, ap.mask, fp.mask, outside.mask, -outside.axis_deg, -outside.side_deg, R,
                                 reach=SHEAR_ZONE_OUTSIDE_3D)
        base = shear.mask if shear.detected else np.zeros_like(grown)
        shear = dataclasses.replace(outside, mask=grown | base,
                                    reasons=outside.reasons + ["band grown outside the aperture outline"])
    if revolver:
        shear = dataclasses.replace(shear, detected=False, mask=np.zeros_like(shear.mask),
                                    reasons=["revolver: no aperture shear by rule"])

    yy, xx = np.mgrid[0:OUTPUT_SIZE_PX, 0:OUTPUT_SIZE_PX]
    c = (OUTPUT_SIZE_PX - 1) / 2
    face_disc = np.hypot(xx - c, yy - c) <= 0.97 * face_r
    valid_closed = cv2.morphologyEx(valid.astype(np.uint8), cv2.MORPH_CLOSE, _disk(0.01 * R)) > 0
    regions = {
        "breech_face": face_disc & ~ap.mask & valid_closed,
        "aperture_shear": shear.mask,
        **compose.firing_pin_regions(round_part, elongated_part, drag.detected),
    }
    label = compose.compose_label_map(regions)

    sample_dir = out_dir / row.name
    sample_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(sample_dir / "label.png"), label)
    for key, m in compose.layer_masks(label).items():
        cv2.imwrite(str(sample_dir / f"{key}.png"), (m * 255).astype(np.uint8))
    overlay = compose.render_overlay(hill, label, drag, fp.crater_radius, nodata=~valid)
    label_img = compose.render_label(label, drag, fp.crater_radius, valid=valid)
    cv2.imwrite(str(sample_dir / "overlay.png"), overlay)

    # Review flags (need a human) vs notes (informational).
    review = fp.reasons + ap.reasons + drag.reasons + [r for r in shear.reasons if r.startswith("weak")]
    notes = [r for r in shear.reasons if not r.startswith("weak")]
    drag_txt = (f"drag {drag.angle_deg:.0f} deg (prominence {drag.prominence:.2f} r)" if drag.detected
                else f"no drag (prominence {drag.prominence:.2f} r)")
    shear_txt = (f"aperture shear: axis {shear.axis_deg:.0f} deg ({shear.axis_source}), band at {shear.side_deg:.0f} deg, "
                 f"evidence ratio {shear.evidence_ratio:.1f}" if shear.detected
                 else f"aperture shear not drawn (evidence ratio {shear.evidence_ratio:.1f})")
    info = [f"{drag_txt}; crater r {fp.stats['fp_crater_radius_um']:.0f} um; "
            f"impression {fp.stats['fp_area_to_primer_area']:.3f} of primer area", shear_txt]
    figure = compose.side_by_side(crop(hill), crop(overlay), crop(label_img),
                                  title=f"{row.name}  (NIST Fadul, 3D, {px:.2f} um/px)",
                                  info=info, warnings=review, drag_detected=drag.detected)
    cv2.imwrite(str(sample_dir / "side_by_side.png"), figure)

    if dataset is not None:
        surface = read_x3p(dataset / row.source_path)
        affine = np.array(json.loads(row.affine))
        inv = cv2.invertAffineTransform(affine)
        label_src = to_source_frame(label, affine, surface.shape)
        drag_src = dataclasses.replace(drag, start=map_point(inv, drag.start), tip=map_point(inv, drag.tip))
        src_hill = hillshade_u8(surface.height_um, surface.dx_um, surface.valid_mask, vert_exag=2.0)
        cv2.imwrite(str(sample_dir / "label_source.png"), label_src)
        cv2.imwrite(str(sample_dir / "overlay_source.png"),
                    compose.render_overlay(src_hill, label_src, drag_src, fp.crater_radius / row.scale,
                                           nodata=~surface.valid_mask))

    primer_area = np.pi * R * R
    masks = compose.layer_masks(label)
    result = {
        "name": row.name, "specimen": row.specimen, "modality": row.modality, "caliber": row.caliber,
        "canonical_pixel_um": px, "primer_radius_px": R,
        "layers": {l.key: {"name": l.name, "colour_bgr": l.colour, "region": l.region,
                           "area_px": int(masks[l.key].sum()),
                           "area_to_primer_area": round(float(masks[l.key].sum()) / primer_area, 4)}
                   for l in compose.LAYERS},
        "firing_pin_impression": {"crater_centre": [round(v, 2) for v in fp.crater_centre],
                                  "crater_radius_px": round(fp.crater_radius, 2), **fp.stats},
        "drag": {k: v for k, v in dataclasses.asdict(drag).items()},
        "aperture_shear": {"detected": shear.detected, "axis_deg": shear.axis_deg, "axis_source": shear.axis_source,
                           "side_deg": shear.side_deg, "evidence_ratio": shear.evidence_ratio,
                           "confidence": shear.confidence, "outer_zone_evidence_ratio": shear_outside_ratio,
                           **shear.stats},
        "aperture_region": ap.stats,
        "needs_review": bool(review), "review_reasons": review, "notes": notes,
        "angle_convention": "degrees counter-clockwise from +x as displayed (y up)",
    }
    (sample_dir / "result.json").write_text(json.dumps(jsonable(result), indent=2), encoding="utf-8")

    summary = {
        "name": row.name, "specimen": row.specimen,
        "drag_detected": drag.detected, "drag_angle_deg": drag.angle_deg, "drag_prominence": drag.prominence,
        "shear_detected": shear.detected, "shear_axis_deg": shear.axis_deg, "shear_axis_source": shear.axis_source,
        "shear_side_deg": shear.side_deg, "shear_evidence_ratio": shear.evidence_ratio,
        "shear_confidence": shear.confidence,
        **{f"{k}_area_frac": v["area_to_primer_area"] for k, v in result["layers"].items()},
        "fp_crater_radius_um": fp.stats["fp_crater_radius_um"],
        "aperture_equiv_radius_um": ap.stats["aperture_equiv_radius_um"],
        "needs_review": bool(review), "review_reasons": "; ".join(review), "notes": "; ".join(notes),
    }
    tile = crop(overlay)
    viz.put_lines(tile, [(row.specimen, viz.COLOUR_TEXT), (drag_txt, viz.COLOUR_TEXT),
                         ("shear: " + (f"{shear.side_deg:.0f} deg, ratio {shear.evidence_ratio:.1f}" if shear.detected
                                       else f"not drawn (ratio {shear.evidence_ratio:.1f})"), viz.COLOUR_TEXT)],
                  scale=0.65)
    return summary, tile


def main() -> None:
    ap_ = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap_.add_argument("--normalized", type=Path, required=True)
    ap_.add_argument("--dataset", type=Path, default=None, help="baseline folder, for source-frame outputs")
    ap_.add_argument("--out", type=Path, default=Path("outputs/m2"))
    ap_.add_argument("--match", default=None, help="regex on sample names: process only these")
    args = ap_.parse_args()

    log = pd.read_csv(args.normalized / "normalization_log.csv")
    rows, tiles = [], []
    todo = log[log.modality == "x3p"]
    if args.match:
        todo = todo[todo.name.str.contains(args.match, regex=True)]
    for row in todo.itertuples():
        summary, tile = process(row, args.normalized, args.dataset, args.out)
        rows.append(summary)
        tiles.append(tile)
        print(" | ".join(f"{k}={v}" for k, v in summary.items() if k in (
            "specimen", "drag_detected", "drag_angle_deg", "drag_prominence", "shear_detected", "shear_axis_deg",
            "shear_axis_source", "shear_side_deg", "shear_evidence_ratio", "needs_review", "review_reasons")))
    pd.DataFrame(rows).to_csv(args.out / "m2_summary.csv", index=False)
    sheet = viz.contact_sheet(tiles, columns=3, cell_height=520)
    cv2.imwrite(str(args.out / "m2_overview.png"), np.vstack([sheet, compose.legend(sheet.shape[1], True)]))


if __name__ == "__main__":
    main()
