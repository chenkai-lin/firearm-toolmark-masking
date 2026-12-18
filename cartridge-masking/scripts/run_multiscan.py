"""Multi-scan fusion: mask one cartridge case that has several scans (BF-S photo, BF-R photo, 3D x3p).

For every case with at least two scans, the per-scan results of run_m2 (3D) and run_m3
(photos) are registered to one reference frame, fused into one set of masks, and the
fused masks are mapped back into every scan (see src/cartridge_mask/multiscan.py).

Registration chain (DEVLOG #53):
    BF-S -> 3D   the 3D surface is rendered under the photo's lighting (8 hillshade azimuths
                 or negative slope); rotation + shift by band-passed brightness correlation
    BF-R -> BF-S same camera position: exact transform from the two normalisation affines
                 (the image registration of the pair is run as a check, DEVLOG #54)
    BF-R -> 3D   composed through BF-S (a direct ring-light-to-3D match was unreliable)
    Without a 3D scan, BF-S is the reference.

Usage:
    python scripts/run_multiscan.py --normalized ../cartridge-9mm-normalized --m2 outputs/m2 --m3 outputs/m3 \
        --out outputs/multiscan/9mm
    python scripts/run_multiscan.py --normalized ../cartridge-other-normalized --m2 outputs/m5/m2 --m3 outputs/m5/m3 \
        --out outputs/multiscan/other

Outputs (in --out):
    <case>/case.png                  per scan: own masks (top) and fused masks (bottom)
    <case>/<scan>_fused_label.png    fused label map in that scan's canonical frame (0-4)
    <case>/<scan>_fused_overlay.png  fused masks on that scan
    <case>/fused_label_reference.png fused label map in the reference frame
    multiscan_overview.png           every case: BF-S with the fused masks
    multiscan_registration.csv       per scan: method, rendering, rotation, shift, score, trusted
    multiscan_agreement.csv          per pair of scans: IoU per layer, before and after registration
    multiscan_cases.csv              per case: coverage, photo disagreement, drag source, flags
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from cartridge_mask import compose, viz
from cartridge_mask.multiscan import (
    ScanMasks,
    agreement,
    describe,
    disc,
    fuse_case,
    invert,
    map_points,
    point_error,
    register,
    register_photo_to_3d,
    same_camera_transform,
    warp_label,
    warp_mask,
)
from cartridge_mask.normalize import OUTPUT_SIZE_PX, TARGET_RADIUS_PX
from cartridge_mask.segment3d import DragResult

CROP = 430
PHOTO_COVERAGE = 0.96        # x R: photos decide the labels up to the primer gap (run_m3 BREECH_FACE_OUTER)
FACE_COVERAGE_3D = 0.97      # x measured face radius: the 3D scan decides inside (run_m2)
KIND_BY_SUFFIX = (("_photo-bfr", "bfr"), ("_photo", "bfs"), ("_x3p", "x3p"))
KIND_TITLE = {"bfs": "BF-S photo", "bfr": "BF-R photo", "x3p": "3D (x3p)"}


def kind_of(name: str) -> str | None:
    for suffix, kind in KIND_BY_SUFFIX:
        if name.endswith(suffix):
            return kind
    return None


def crop(img: np.ndarray) -> np.ndarray:
    c = OUTPUT_SIZE_PX // 2
    return img[c - CROP:c + CROP, c - CROP:c + CROP].copy()


def drag_result(d: dict | None) -> DragResult | None:
    if not d or not d.get("detected") or d.get("tip") is None:
        return None
    start, tip = tuple(d["start"]), tuple(d["tip"])
    return DragResult(True, d.get("angle_deg"), None, start, tip, 0.0, 0.0, 1.0)


def load_scan(row, norm_dir: Path, results_dir: Path) -> dict:
    res_dir = results_dir / row.name
    result = json.loads((res_dir / "result.json").read_text(encoding="utf-8"))
    label = cv2.imread(str(res_dir / "label.png"), cv2.IMREAD_UNCHANGED)
    gray = cv2.imread(str(norm_dir / row.output_image), cv2.IMREAD_GRAYSCALE)
    valid = cv2.imread(str(norm_dir / row.output_valid_mask), cv2.IMREAD_GRAYSCALE) > 0
    kind = kind_of(row.name)
    if kind == "x3p":
        # The 3D scan decides only where it measured (closed valid area inside the measured face,
        # as in run_m2), plus everything it labelled. Unmeasured spots and the ragged edge of the
        # measured disc are left to the photos, so the fused map has no holes (DEVLOG #54).
        face_r = float(row.face_r) * float(row.scale)
        d = max(1, int(round(0.01 * TARGET_RADIUS_PX)))
        closed = cv2.morphologyEx(valid.astype(np.uint8), cv2.MORPH_CLOSE,
                                  cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * d + 1, 2 * d + 1))) > 0
        coverage = (closed & disc(FACE_COVERAGE_3D * face_r)) | (label > 0)
        height = cv2.imread(str(norm_dir / row.output_height), cv2.IMREAD_UNCHANGED)
    else:
        coverage = valid & disc(PHOTO_COVERAGE * TARGET_RADIUS_PX)
        height = None
    fpi = result.get("firing_pin_impression") or {}
    return {
        "row": row, "kind": kind, "gray": gray, "valid": valid, "height": height,
        "own_overlay": cv2.imread(str(res_dir / "overlay.png")),
        "masks": ScanMasks(row.name, kind, label, coverage, result.get("drag"), float(fpi.get("crater_radius_px") or 0.0)),
    }


def case_key(row) -> str:
    return re.sub(r"[^a-z0-9]+", "-", f"{row.study} {row.specimen}".lower()).strip("-")


def process_case(key: str, rows: list, norm_dir: Path, m2: Path, m3: Path, out: Path):
    scans = {}
    for row in rows:
        kind = kind_of(row.name)
        scans[kind] = load_scan(row, norm_dir, m2 if kind == "x3p" else m3)
    ref_kind = "x3p" if "x3p" in scans else "bfs"
    ref = scans[ref_kind]
    identity = np.float32([[1, 0, 0], [0, 1, 0]])
    to_ref = {ref["masks"].name: identity}
    reg_rows, flags = [], []

    def record(kind, method, matrix, score=None, trusted=True, reasons=(), rendering="", target="", **extra):
        angle, shift, scale = describe(matrix)
        reg_rows.append({"case": key, "scan": scans[kind]["masks"].name, "kind": kind, "to": target or ref_kind,
                         "method": method, "rendering": rendering, "angle_deg": round(angle, 2),
                         "dx": round(shift[0], 2), "dy": round(shift[1], 2), "scale": round(scale, 4),
                         "score": score, "trusted": trusted, "reasons": "; ".join(reasons), **extra})
        if not trusted:
            flags.append(f"{KIND_TITLE[kind]}: {'; '.join(reasons)}")

    if ref_kind == "x3p" and "bfs" in scans:
        s = scans["bfs"]
        reg, rendering = register_photo_to_3d(s["gray"].astype(np.float32) / 255, s["valid"], ref["height"],
                                              float(ref["row"].canonical_pixel_um))
        record("bfs", "photo -> 3D rendering", reg.matrix(), reg.ncc, reg.trusted, reg.reasons, rendering,
               zero_rotation_score=reg.zero_rotation_score)
        to_ref[s["masks"].name] = reg.matrix()
    if "bfr" in scans:
        b = scans["bfr"]
        if "bfs" in scans:
            s = scans["bfs"]
            exact = same_camera_transform(json.loads(b["row"].affine), json.loads(s["row"].affine))
            check = register(s["gray"].astype(np.float32) / 255, s["valid"], b["gray"].astype(np.float32) / 255,
                             b["valid"])
            record("bfr", "same camera as BF-S (exact)", exact, target="bfs",
                   image_registration_error_px=round(point_error(exact, check.matrix()), 2),
                   image_registration_score=check.ncc)
            bfs_to_ref = to_ref.get(s["masks"].name, identity)
            to_ref[b["masks"].name] = (np.vstack([bfs_to_ref, [0, 0, 1]]) @ np.vstack([exact, [0, 0, 1]]))[:2]
        elif ref_kind == "x3p":
            reg, rendering = register_photo_to_3d(b["gray"].astype(np.float32) / 255, b["valid"], ref["height"],
                                                  float(ref["row"].canonical_pixel_um))
            record("bfr", "photo -> 3D rendering", reg.matrix(), reg.ncc, reg.trusted, reg.reasons, rendering,
                   zero_rotation_score=reg.zero_rotation_score)
            to_ref[b["masks"].name] = reg.matrix()

    # Agreement between every pair of scans, before (identity) and after registration.
    agree_rows = []
    kinds = list(scans)
    for i in range(len(kinds)):
        for j in range(i + 1, len(kinds)):
            a, b = scans[kinds[i]]["masks"], scans[kinds[j]]["masks"]
            for transform in ("identity", "registered"):
                ma = identity if transform == "identity" else to_ref[a.name]
                mb = identity if transform == "identity" else to_ref[b.name]
                la, ca = warp_label(a.label, ma), warp_mask(a.coverage, ma)
                lb, cb = warp_label(b.label, mb), warp_mask(b.coverage, mb)
                agree_rows.append({"case": key, "pair": f"{a.kind}-{b.kind}", "transform": transform,
                                   **agreement(la, lb, ca & cb)})

    others = [scans[k]["masks"] for k in kinds if k != ref_kind]
    fused = fuse_case(ref["masks"], others, to_ref)

    case_dir = out / key
    case_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(case_dir / "fused_label_reference.png"), fused.label)
    tops, bottoms, bfs_tile = [], [], None
    for kind in ("bfs", "bfr", "x3p"):
        if kind not in scans:
            continue
        sc = scans[kind]
        back = invert(to_ref[sc["masks"].name])
        label_here = warp_label(fused.label, back)
        drag_here = None
        if fused.drag:
            pts = map_points(back, [fused.drag["start"], fused.drag["tip"]])
            drag_here = DragResult(True, fused.drag["angle_deg"], None, pts[0], pts[1], 0.0, 0.0, 1.0)
        crater_r = max(s["masks"].crater_radius for s in scans.values())
        nodata = ~sc["valid"] if kind == "x3p" else None
        overlay = compose.render_overlay(sc["gray"], label_here, drag_here, crater_r, nodata=nodata)
        cv2.imwrite(str(case_dir / f"{sc['masks'].name}_fused_label.png"), label_here)
        cv2.imwrite(str(case_dir / f"{sc['masks'].name}_fused_overlay.png"), overlay)
        top, bottom = crop(sc["own_overlay"]), crop(overlay)
        viz.put_lines(top, [(f"{KIND_TITLE[kind]}: own masks", viz.COLOUR_TEXT)], scale=0.7)
        viz.put_lines(bottom, [(f"{KIND_TITLE[kind]}: fused masks", viz.COLOUR_TEXT)], scale=0.7)
        tops.append(viz.fit_height(top, 420))
        bottoms.append(viz.fit_height(bottom, 420))
        if kind == "bfs":
            bfs_tile = crop(overlay)
    gap = np.full((420, 8, 3), 255, np.uint8)
    body = np.vstack([np.hstack(sum([[t, gap] for t in tops], [])[:-1]),
                      np.full((8, sum(t.shape[1] for t in tops) + 8 * (len(tops) - 1), 3), 255, np.uint8),
                      np.hstack(sum([[t, gap] for t in bottoms], [])[:-1])])
    regs = [f"{r['kind']} -> {r['to']} ({r['method']}): {r['angle_deg']:+.2f} deg, "
            f"shift ({r['dx']:+.1f}, {r['dy']:+.1f}) px"
            + (f", score {r['score']:.2f}" if r['score'] is not None else "")
            + ("" if r['trusted'] else " (identity kept)") for r in reg_rows]
    head = np.full((34 + 24 * (len(regs) + len(flags)), body.shape[1], 3), 255, np.uint8)
    cv2.putText(head, f"{ref['row'].study}  {ref['row'].specimen}  ({ref['row'].caliber}): {len(scans)} scans, "
                      f"reference {KIND_TITLE[ref_kind]}, drag from {fused.stats['drag_source']}",
                (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 0, 0), 1, cv2.LINE_AA)
    y = 50
    for line, colour in [(r, (60, 60, 60)) for r in regs] + [(f, (0, 0, 200)) for f in flags]:
        cv2.putText(head, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, colour, 1, cv2.LINE_AA)
        y += 24
    cv2.imwrite(str(case_dir / "case.png"), np.vstack([head, body, compose.legend(body.shape[1], fused.drag is not None)]))

    case_row = {"case": key, "study": ref["row"].study, "specimen": ref["row"].specimen, "caliber": ref["row"].caliber,
                "scans": "+".join(kinds), "reference": ref_kind, **fused.stats,
                "fused_drag_angle_deg": fused.drag["angle_deg"] if fused.drag else None,
                "registration_flags": "; ".join(flags)}
    if bfs_tile is None:
        bfs_tile = crop(compose.render_overlay(ref["gray"], fused.label, None, 0.0))
    viz.put_lines(bfs_tile, [(f"{ref['row'].specimen}: fused masks (on BF-S)", viz.COLOUR_TEXT)], scale=0.7)
    return reg_rows, agree_rows, case_row, bfs_tile


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--normalized", type=Path, required=True)
    ap.add_argument("--m2", type=Path, required=True, help="3D results (run_m2 output)")
    ap.add_argument("--m3", type=Path, required=True, help="photo results (run_m3 output)")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    log = pd.read_csv(args.normalized / "normalization_log.csv")
    log = log[log.source != "afte"].copy()
    log["kind"] = log.name.map(kind_of)
    log = log[log.kind.notna()]
    groups = {}
    for row in log.itertuples():
        groups.setdefault(case_key(row), []).append(row)
    groups = {k: v for k, v in groups.items() if len({kind_of(r.name) for r in v}) >= 2}
    args.out.mkdir(parents=True, exist_ok=True)
    regs, agrees, cases, tiles = [], [], [], []
    for key in sorted(groups):
        r, a, c, tile = process_case(key, groups[key], args.normalized, args.m2, args.m3, args.out)
        regs += r
        agrees += a
        cases.append(c)
        tiles.append(tile)
        print(f"{key:48s} {c['scans']:14s} drag {c['drag_source']:9s} coverage {c['coverage_fused']:.2f} "
              f"(3D {c['coverage_3d']:.2f}) | " + " | ".join(
                  f"{x['kind']}->{x['to']} {x['angle_deg']:+.2f} deg ({x['dx']:+.1f},{x['dy']:+.1f})"
                  + (f" s={x['score']:.2f}" if x['score'] is not None else " exact")
                  + ("" if x['trusted'] else " X") for x in r))
    pd.DataFrame(regs).to_csv(args.out / "multiscan_registration.csv", index=False)
    pd.DataFrame(agrees).to_csv(args.out / "multiscan_agreement.csv", index=False)
    pd.DataFrame(cases).to_csv(args.out / "multiscan_cases.csv", index=False)
    if tiles:
        sheet = viz.contact_sheet(tiles, columns=5, cell_height=380)
        cv2.imwrite(str(args.out / "multiscan_overview.png"), np.vstack([sheet, compose.legend(sheet.shape[1], True)]))
    print(f"{len(cases)} cases -> {args.out}")


if __name__ == "__main__":
    main()
