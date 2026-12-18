"""Material for the multi-scan fusion: comparison table and step figure.

Re-runs the registration and fusion of run_multiscan.py for every case (same functions, same
inputs), checks that the fused label maps equal the saved ones, and writes:

    outputs/multiscan/multiscan_comparison.csv
        per case: primer area covered and coloured per layer by each scan alone and by the
        fused masks, where the fused labels come from (3D scan / photos), and whether the
        aperture shear and the drag were found
    outputs/multiscan/figure/<case>_<step>.png
        tiles of the step figure for one case: the three normalised scans, the registration
        check (3D rendering and registered photo as a checkerboard), the source map and the
        fused masks with the outline of the 3D area

Usage (from cartridge-masking/):
    python scripts/multiscan_report.py [--figure-case lightstone-2010-lightstone-sw-1-1]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from cartridge_mask import compose
from cartridge_mask.multiscan import (
    disc,
    fuse_case,
    invert,
    map_points,
    photo_renderings,
    register_photo_to_3d,
    same_camera_transform,
    warp_label,
)
from cartridge_mask.normalize import OUTPUT_SIZE_PX, TARGET_RADIUS_PX
from cartridge_mask.segment3d import DragResult
from run_multiscan import case_key, crop, kind_of, load_scan

CODE = Path(__file__).resolve().parents[1]
SETS = (  # normalised scans, 3D results, photo results, multi-scan outputs
    (CODE.parent / "cartridge-9mm-normalized", CODE / "outputs/m2", CODE / "outputs/m3", CODE / "outputs/multiscan/9mm"),
    (CODE.parent / "cartridge-other-normalized", CODE / "outputs/m5/m2", CODE / "outputs/m5/m3",
     CODE / "outputs/multiscan/other"),
)
OUT = CODE / "outputs/multiscan"
LAYER_NAMES = {1: "breech_face", 2: "aperture_shear", 3: "fp_shear", 4: "fp_impression"}
# Source map colours (BGR), chosen apart from the layer colours: 3D scan, photos agree,
# photos disagree (BF-S kept), one photo only.
SOURCE_COLOURS = {1: (40, 140, 235), 2: (225, 225, 225), 3: (255, 0, 255), 4: (150, 150, 150)}
TILE = 640
CHECKER = 64            # px in the canonical frame (R = 400 px)


def register_case(scans: dict) -> tuple[str, dict, str | None]:
    """The registration chain of run_multiscan.process_case: reference kind, transforms into
    the reference frame, and the 3D rendering chosen for the BF-S photo."""
    ref_kind = "x3p" if "x3p" in scans else "bfs"
    ref = scans[ref_kind]
    identity = np.float32([[1, 0, 0], [0, 1, 0]])
    to_ref = {ref["masks"].name: identity}
    rendering = None
    if ref_kind == "x3p" and "bfs" in scans:
        s = scans["bfs"]
        reg, rendering = register_photo_to_3d(s["gray"].astype(np.float32) / 255, s["valid"], ref["height"],
                                              float(ref["row"].canonical_pixel_um))
        to_ref[s["masks"].name] = reg.matrix()
    if "bfr" in scans:
        b = scans["bfr"]
        if "bfs" in scans:
            s = scans["bfs"]
            exact = same_camera_transform(json.loads(b["row"].affine), json.loads(s["row"].affine))
            bfs_to_ref = to_ref.get(s["masks"].name, identity)
            to_ref[b["masks"].name] = (np.vstack([bfs_to_ref, [0, 0, 1]]) @ np.vstack([exact, [0, 0, 1]]))[:2]
        elif ref_kind == "x3p":
            reg, _ = register_photo_to_3d(b["gray"].astype(np.float32) / 255, b["valid"], ref["height"],
                                          float(ref["row"].canonical_pixel_um))
            to_ref[b["masks"].name] = reg.matrix()
    return ref_kind, to_ref, rendering


def shares(label: np.ndarray, primer: np.ndarray, prefix: str) -> dict:
    out = {f"{prefix}_coloured": round(float((label > 0)[primer].mean()), 4)}
    for v, name in LAYER_NAMES.items():
        out[f"{prefix}_{name}"] = round(float((label == v)[primer].mean()), 4)
    return out


def stretch(img: np.ndarray, zone: np.ndarray) -> np.ndarray:
    lo, hi = np.percentile(img[zone], (2, 98))
    return np.clip((img.astype(np.float32) - lo) / max(hi - lo, 1e-6) * 255, 0, 255).astype(np.uint8)


def tile(img: np.ndarray) -> np.ndarray:
    return cv2.resize(crop(img), (TILE, TILE), interpolation=cv2.INTER_AREA)


def figure(key: str, scans: dict, ref_kind: str, to_ref: dict, rendering: str, fused, out_dir: Path) -> dict:
    """Tiles of the step figure for one case with a BF-S photo and a 3D reference."""
    out_dir.mkdir(parents=True, exist_ok=True)
    ref, s = scans[ref_kind], scans["bfs"]
    size = OUTPUT_SIZE_PX
    m_bfs = to_ref[s["masks"].name]
    gray_bfs = cv2.warpAffine(s["gray"], m_bfs, (size, size), flags=cv2.INTER_LINEAR)
    valid_bfs = warp_label(s["valid"].astype(np.uint8), m_bfs) > 0
    valid_3d = np.isfinite(ref["height"])
    primer = disc(TARGET_RADIUS_PX)
    for kind in ("bfs", "bfr", "x3p"):
        if kind in scans:
            cv2.imwrite(str(out_dir / f"{key}_1_{kind}.png"), tile(scans[kind]["gray"]))

    # Registration check: checkerboard of the 3D rendering chosen for the photo and the photo
    # mapped into the 3D frame; outside the measured area only the (dimmed) photo is shown.
    render = photo_renderings(ref["height"], float(ref["row"].canonical_pixel_um))[rendering]
    both = valid_3d & valid_bfs & primer
    a, b = stretch(render, both), stretch(gray_bfs, both)
    yy, xx = np.mgrid[0:size, 0:size]
    checker = ((yy // CHECKER + xx // CHECKER) % 2 == 0)
    reg = np.where(both & checker, a, b)
    reg = np.where(both, reg, (b * 0.45).astype(np.uint8))
    cv2.imwrite(str(out_dir / f"{key}_2_registered.png"), tile(reg))

    # Source map: flat colours with a trace of the registered photo; elsewhere the dimmed photo.
    photo = cv2.cvtColor(gray_bfs, cv2.COLOR_GRAY2BGR).astype(np.float32)
    base = 0.45 * photo
    for v, colour in SOURCE_COLOURS.items():
        m = fused.source == v
        base[m] = 0.25 * photo[m] + 0.75 * np.float32(colour)
    cv2.imwrite(str(out_dir / f"{key}_3_source.png"), tile(np.clip(base, 0, 255).astype(np.uint8)))

    # Fused masks on the BF-S photo, with the outline of the area the 3D scan decided.
    back = invert(m_bfs)
    label_here = warp_label(fused.label, back)
    drag_here = None
    if fused.drag:
        pts = map_points(back, [fused.drag["start"], fused.drag["tip"]])
        drag_here = DragResult(True, fused.drag["angle_deg"], None, pts[0], pts[1], 0.0, 0.0, 1.0)
    crater_r = max(sc["masks"].crater_radius for sc in scans.values())
    overlay = compose.render_overlay(s["gray"], label_here, drag_here, crater_r)
    area_3d = warp_label((fused.source == 1).astype(np.uint8), back)
    contours, _ = cv2.findContours(area_3d, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    contours = [max(contours, key=cv2.contourArea)] if contours else []
    cv2.drawContours(overlay, contours, -1, (255, 255, 255), 7, cv2.LINE_AA)
    cv2.drawContours(overlay, contours, -1, SOURCE_COLOURS[1], 4, cv2.LINE_AA)
    cv2.imwrite(str(out_dir / f"{key}_4_fused.png"), tile(overlay))
    return {"rendering": rendering}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--figure-case", default="lightstone-2010-lightstone-sw-1-1")
    args = ap.parse_args()
    primer = disc(TARGET_RADIUS_PX)
    rows, mismatches = [], []
    for norm_dir, m2, m3, ms_dir in SETS:
        log = pd.read_csv(norm_dir / "normalization_log.csv")
        log = log[log.source != "afte"]
        groups: dict[str, list] = {}
        for row in log.itertuples():
            if kind_of(row.name):
                groups.setdefault(case_key(row), []).append(row)
        for key in sorted(k for k, v in groups.items() if len({kind_of(r.name) for r in v}) >= 2):
            scans = {kind_of(r.name): load_scan(r, norm_dir, m2 if kind_of(r.name) == "x3p" else m3)
                     for r in groups[key]}
            ref_kind, to_ref, rendering = register_case(scans)
            others = [sc["masks"] for k, sc in scans.items() if k != ref_kind]
            fused = fuse_case(scans[ref_kind]["masks"], others, to_ref)
            saved = cv2.imread(str(ms_dir / key / "fused_label_reference.png"), cv2.IMREAD_UNCHANGED)
            if saved is None or not np.array_equal(saved, fused.label):
                mismatches.append(key)
            row = {"case": key, "firearm": key.split("-")[0], "scans": "+".join(sorted(scans)),
                   "reference": ref_kind, "drag_source": fused.stats["drag_source"]}
            for kind, sc in scans.items():
                masks = sc["masks"]
                row[f"{kind}_covered"] = round(float(masks.coverage[primer].mean()), 4)
                row.update(shares(masks.label, primer, kind))
                row[f"{kind}_drag"] = bool(masks.drag and masks.drag.get("detected"))
            row["fused_covered"] = round(float((fused.source > 0)[primer].mean()), 4)
            row.update(shares(fused.label, primer, "fused"))
            for v, name in ((1, "3d"), (2, "photos_agree"), (3, "photos_disagree"), (4, "one_photo")):
                row[f"source_{name}"] = round(float((fused.source == v)[primer].mean()), 4)
            for v, name in LAYER_NAMES.items():
                layer = fused.label == v
                row[f"{name}_from_3d"] = (round(float((layer & (fused.source == 1)).sum() / layer.sum()), 4)
                                          if layer.any() else None)
            rows.append(row)
            if key == args.figure_case:
                figure(key, scans, ref_kind, to_ref, rendering, fused, OUT / "figure")
            print(f"{key:44s} fused == saved: {key not in mismatches}")
    pd.DataFrame(rows).to_csv(OUT / "multiscan_comparison.csv", index=False)
    print(f"{len(rows)} cases -> {OUT / 'multiscan_comparison.csv'}")
    if mismatches:
        raise SystemExit(f"fused labels differ from the saved ones: {mismatches}")


if __name__ == "__main__":
    main()
