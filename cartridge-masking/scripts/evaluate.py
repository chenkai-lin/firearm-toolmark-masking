"""Milestone M4: evaluate the algorithm against hand-labelled ground truth.

For every annotations/<sample>_gt.png (made with scripts/annotate.py), compares the
algorithm's label map (outputs/m2 for 3D scans, outputs/m3 for photos) per layer:
  - IoU and Dice for layers 1-4 (only where the layer exists in the ground truth or the prediction);
  - "primer total": all layers 1-4 together (where the masks are, regardless of class);
  - drag: angle error (degrees) between the drawn line and the algorithm's arrow,
    and whether presence agrees.

Outputs (in --out): metrics_per_sample.csv, metrics_summary.csv, and one comparison figure
per sample (scan | ground truth | algorithm | disagreement).

Usage:
    python scripts/evaluate.py --annotations annotations --out outputs/m4
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from cartridge_mask import compose

CANVAS = 1280
CROP = 430


def iou_dice(gt: np.ndarray, pred: np.ndarray) -> tuple[float | None, float | None]:
    union = (gt | pred).sum()
    if union == 0:
        return None, None
    inter = (gt & pred).sum()
    return round(float(inter / union), 4), round(float(2 * inter / (gt.sum() + pred.sum())), 4)


def angle_from_line(line) -> float:
    (x0, y0), (x1, y1) = line
    return float(np.degrees(np.arctan2(-(y1 - y0), x1 - x0)) % 360)      # display convention (y up)


def colour_labels(label: np.ndarray) -> np.ndarray:
    out = np.zeros(label.shape + (3,), np.uint8)
    for layer in compose.LAYERS:
        out[label == layer.value] = layer.colour
    return out


def crop(img: np.ndarray) -> np.ndarray:
    c = CANVAS // 2
    return img[c - CROP:c + CROP, c - CROP:c + CROP]


def figure(scan: np.ndarray, gt: np.ndarray, pred: np.ndarray, title: str) -> np.ndarray:
    agree = (gt == pred) & ((gt > 0) | (pred > 0))
    diff = np.zeros(gt.shape + (3,), np.uint8)
    diff[agree] = (90, 90, 90)
    diff[(gt > 0) & (pred != gt)] = (0, 0, 230)       # missed / wrong class (red)
    diff[(gt == 0) & (pred > 0)] = (0, 200, 255)      # extra (orange)
    tiles = [crop(scan), crop(colour_labels(gt)), crop(colour_labels(pred)), crop(diff)]
    tiles = [cv2.resize(t, (360, 360), interpolation=cv2.INTER_AREA) for t in tiles]
    for t, cap in zip(tiles, ("scan", "ground truth", "algorithm", "grey ok / red missed / orange extra")):
        cv2.putText(t, cap, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    head = np.full((28, 4 * 360 + 18, 3), 255, np.uint8)
    cv2.putText(head, title, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
    gap = np.full((360, 6, 3), 255, np.uint8)
    return np.vstack([head, np.hstack([tiles[0], gap, tiles[1], gap, tiles[2], gap, tiles[3]])])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--annotations", type=Path, default=Path("annotations"))
    ap.add_argument("--normalized", type=Path, default=Path("../cartridge-9mm-normalized"))
    ap.add_argument("--dataset", type=Path, default=Path("../cartridge-9mm-baseline"))
    ap.add_argument("--results", type=Path, default=Path("outputs"))
    ap.add_argument("--out", type=Path, default=Path("outputs/m4"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    log = pd.read_csv(args.normalized / "normalization_log.csv").set_index("name")

    rows = []
    for gt_path in sorted(args.annotations.glob("*_gt.png")):
        name = gt_path.name[:-len("_gt.png")]
        meta_path = gt_path.with_suffix(".json")
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
        row = log.loc[name]
        res_dir = args.results / ("m3" if row.modality == "photo" else "m2") / name
        gt = cv2.imread(str(gt_path), cv2.IMREAD_UNCHANGED)
        pred = cv2.imread(str(res_dir / "label.png"), cv2.IMREAD_UNCHANGED)
        result = json.loads((res_dir / "result.json").read_text(encoding="utf-8"))

        rec = {"number": meta.get("number"), "sample": name, "modality": row.modality,
               "initialised_from": meta.get("initialised_from", "unknown")}
        for layer in compose.LAYERS:
            rec[f"{layer.key}_iou"], rec[f"{layer.key}_dice"] = iou_dice(gt == layer.value, pred == layer.value)
        rec["primer_total_iou"], rec["primer_total_dice"] = iou_dice(gt > 0, pred > 0)
        rec["impression_total_iou"], _ = iou_dice(np.isin(gt, (3, 4)), np.isin(pred, (3, 4)))

        gt_drag = meta.get("drag_line")
        pred_drag = result["drag"]
        rec["drag_gt"] = gt_drag is not None
        rec["drag_pred"] = bool(pred_drag["detected"])
        rec["drag_presence_ok"] = rec["drag_gt"] == rec["drag_pred"]
        if gt_drag is not None and pred_drag["detected"]:
            err = abs((angle_from_line(gt_drag) - pred_drag["angle_deg"] + 180) % 360 - 180)
            rec["drag_angle_error_deg"] = round(float(err), 1)
        else:
            rec["drag_angle_error_deg"] = None
        rows.append(rec)

        if row.modality == "photo":
            bgr = cv2.imread(str(args.dataset / row.source_path), cv2.IMREAD_COLOR)
            scan = cv2.warpAffine(bgr, np.array(json.loads(row.affine)), (CANVAS, CANVAS))
        else:
            scan = cv2.cvtColor(cv2.imread(str(args.normalized / row.output_image), cv2.IMREAD_GRAYSCALE),
                                cv2.COLOR_GRAY2BGR)
        title = f"#{rec['number']} {name}  primer IoU {rec['primer_total_iou']}  impression IoU {rec['impression_total_iou']}"
        cv2.imwrite(str(args.out / f"{name}_eval.png"), figure(scan, gt, pred, title))
        print(title)

    if not rows:
        raise SystemExit(f"no annotations found in {args.annotations}")
    df = pd.DataFrame(rows)
    df.to_csv(args.out / "metrics_per_sample.csv", index=False)
    metric_cols = [c for c in df.columns if c.endswith("_iou") or c.endswith("_dice") or c == "drag_angle_error_deg"]
    summary = []
    for modality, sub in [("all", df)] + list(df.groupby("modality")):
        for col in metric_cols:
            v = pd.to_numeric(sub[col], errors="coerce").dropna()
            summary.append({"modality": modality, "metric": col, "n": len(v),
                            "mean": round(v.mean(), 4) if len(v) else None,
                            "median": round(v.median(), 4) if len(v) else None,
                            "min": round(v.min(), 4) if len(v) else None})
        summary.append({"modality": modality, "metric": "drag_presence_accuracy", "n": len(sub),
                        "mean": round(float(sub.drag_presence_ok.mean()), 4), "median": None, "min": None})
    pd.DataFrame(summary).to_csv(args.out / "metrics_summary.csv", index=False)
    print(pd.DataFrame(summary).query("modality == 'all'").to_string(index=False))


if __name__ == "__main__":
    main()
