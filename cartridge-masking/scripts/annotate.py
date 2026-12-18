"""Milestone M4: hand-label ground truth for one sample in napari.

Opens the sample in the canonical frame (1280 x 1280, primer radius 400 px) with:
  - "scan":          the original colour photo (photos) or the hillshade (3D scans);
  - "ground_truth":  a Labels layer with values 1-4 in the layer colours
                     (1 breech face red, 2 aperture shear green, 3 firing-pin shear purple,
                     4 firing-pin impression light blue);
  - "drag":          a Shapes layer: draw ONE line from the crater centre to the drag tip
                     (leave empty if there is no drag).
Paint with the brush / fill / polygon tools of the Labels layer (press 1-4 to pick a label
with the layer selected). Close the window to save:
  annotations/<sample>_gt.png  (uint8 label map, 0-4)
  annotations/<sample>_gt.json (drag line, annotator, initialisation, timestamp)

By default the label layer starts EMPTY, so the evaluation is not biased towards the
algorithm. --prefill starts from the algorithm's label map (faster, but biased); this is
recorded in the JSON and reported by evaluate.py.

Usage:
    python scripts/annotate.py --sample 11            # number from outputs/review/review_index.csv
    python scripts/annotate.py --sample afte_glock-48_559 --prefill
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))   # this checkout's package first
from cartridge_mask import compose  # noqa: E402

CANVAS = 1280


def resolve(sample: str, index: pd.DataFrame) -> pd.Series:
    if sample.isdigit():
        hit = index[index.number == int(sample)]
    else:
        hit = index[index["sample"] == sample]
    if hit.empty:
        raise SystemExit(f"unknown sample {sample!r}; see outputs/review/review_index.csv")
    return hit.iloc[0]


def scan_image(row: pd.Series, norm_dir: Path, dataset: Path) -> np.ndarray:
    """RGB image in the canonical frame: colour photo, or hillshade for 3D scans."""
    if row.modality == "photo":
        bgr = cv2.imread(str(dataset / row.source_path), cv2.IMREAD_COLOR)
        bgr = cv2.warpAffine(bgr, np.array(json.loads(row.affine)), (CANVAS, CANVAS), flags=cv2.INTER_LINEAR)
    else:
        bgr = cv2.cvtColor(cv2.imread(str(norm_dir / row.output_image), cv2.IMREAD_GRAYSCALE), cv2.COLOR_GRAY2BGR)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def label_colormap():
    from napari.utils.colormaps import DirectLabelColormap
    colours = {None: (0, 0, 0, 0), 0: (0, 0, 0, 0)}
    for layer in compose.LAYERS:
        b, g, r = layer.colour
        colours[layer.value] = (r / 255, g / 255, b / 255, 1.0)
    return DirectLabelColormap(color_dict=colours)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sample", required=True, help="review number (1-35) or sample name")
    ap.add_argument("--normalized", type=Path, default=Path("../cartridge-9mm-normalized"))
    ap.add_argument("--dataset", type=Path, default=Path("../cartridge-9mm-baseline"))
    ap.add_argument("--results", type=Path, default=Path("outputs"), help="folder with m2/ and m3/")
    ap.add_argument("--index", type=Path, default=Path("outputs/review/review_index.csv"))
    ap.add_argument("--out", type=Path, default=Path("annotations"))
    ap.add_argument("--prefill", action="store_true", help="start from the algorithm's labels (biased)")
    ap.add_argument("--annotator", default="user")
    ap.add_argument("--drag-verdict", choices=["algorithm-correct", "none", "direction"],
                    help="no window: record the drag ground truth from the annotator's verbal verdict "
                         "('algorithm-correct' = the algorithm's arrow is right, 'none' = there is no drag, "
                         "'direction' = a drag towards --drag-angle)")
    ap.add_argument("--drag-angle", type=float,
                    help="with --drag-verdict direction: drag direction in degrees (0 right, 90 up, 180 left)")
    args = ap.parse_args()

    index = pd.read_csv(args.index)
    entry = resolve(args.sample, index)
    log = pd.read_csv(args.normalized / "normalization_log.csv").set_index("name")
    row = log.loc[entry["sample"]]
    name = entry["sample"]
    args.out.mkdir(parents=True, exist_ok=True)
    gt_png, gt_json = args.out / f"{name}_gt.png", args.out / f"{name}_gt.json"

    if args.drag_verdict:
        if not gt_json.exists():
            raise SystemExit(f"annotate the labels of {name} first")
        meta = json.loads(gt_json.read_text(encoding="utf-8"))
        line = None
        if args.drag_verdict == "algorithm-correct":
            results = args.results / ("m3" if row.modality == "photo" else "m2")
            drag = json.loads((results / name / "result.json").read_text(encoding="utf-8"))["drag"]
            if not drag["detected"]:
                raise SystemExit(f"the algorithm found no drag on {name}; use --drag-verdict none")
            line = [list(drag["start"]), list(drag["tip"])]
        elif args.drag_verdict == "direction":
            if args.drag_angle is None:
                raise SystemExit("--drag-verdict direction needs --drag-angle")
            results = args.results / ("m3" if row.modality == "photo" else "m2")
            fpi = json.loads((results / name / "result.json").read_text(encoding="utf-8"))["firing_pin_impression"]
            (cx, cy), r = fpi["crater_centre"], fpi["crater_radius_px"]
            a = np.radians(args.drag_angle)
            line = [[cx, cy], [round(cx + 1.5 * r * np.cos(a), 1), round(cy - 1.5 * r * np.sin(a), 1)]]
        meta.update(drag_line=line, drag_source=f"verbal verdict: {args.drag_verdict}"
                    + (f" {args.drag_angle:g} deg" if args.drag_verdict == "direction" else ""))
        gt_json.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        print(f"{name}: drag ground truth = {line}")
        return

    import napari

    if gt_png.exists():
        labels = cv2.imread(str(gt_png), cv2.IMREAD_UNCHANGED).astype(np.uint8)
        init = json.loads(gt_json.read_text(encoding="utf-8")).get("initialised_from", "unknown") \
            if gt_json.exists() else "unknown"
        print(f"continuing existing annotation {gt_png}")
    elif args.prefill:
        results = args.results / ("m3" if row.modality == "photo" else "m2")
        labels = cv2.imread(str(results / name / "label.png"), cv2.IMREAD_UNCHANGED).astype(np.uint8)
        init = "algorithm"
    else:
        labels = np.zeros((CANVAS, CANVAS), np.uint8)
        init = "empty"

    viewer = napari.Viewer(title=f"#{entry.number} {name} - paint 1-4, draw drag line, close to save")
    viewer.add_image(scan_image(row, args.normalized, args.dataset), name="scan", rgb=True)
    results = args.results / ("m3" if row.modality == "photo" else "m2")
    algo_drag = json.loads((results / name / "result.json").read_text(encoding="utf-8"))["drag"]
    if algo_drag["detected"]:                                            # reference only, not saved
        ref = np.array([algo_drag["start"], algo_drag["tip"]])[:, ::-1]
        viewer.add_shapes([ref], shape_type="line", name="algorithm drag (reference)", edge_color="cyan",
                          edge_width=6, opacity=0.8)
        viewer.layers["algorithm drag (reference)"].editable = False
    lab_layer = viewer.add_labels(labels, name="ground_truth", colormap=label_colormap(), opacity=0.45)
    drag_layer = viewer.add_shapes(name="drag", shape_type="line", edge_color="blue", edge_width=4)
    if gt_json.exists():
        line = json.loads(gt_json.read_text(encoding="utf-8")).get("drag_line")
        if line:
            drag_layer.add_lines(np.array(line)[:, ::-1])          # stored as (x, y); napari uses (row, col)
    lab_layer.selected_label = 1
    viewer.layers.selection.active = lab_layer
    napari.run()

    data = np.asarray(lab_layer.data).astype(np.uint8)
    lines = list(drag_layer.data)          # any shape counts: first vertex = start, last vertex = tip
    drag_line = None
    if lines:
        pts = np.asarray(lines[-1])[[0, -1]][:, ::-1]               # first and last point, (x, y)
        drag_line = pts.round(1).tolist()
    cv2.imwrite(str(gt_png), data)
    gt_json.write_text(json.dumps({
        "sample": name, "number": int(entry.number), "modality": row.modality,
        "drag_line": drag_line, "annotator": args.annotator, "initialised_from": init,
        "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "label_counts": {int(v): int((data == v).sum()) for v in range(5)},
    }, indent=2), encoding="utf-8")
    print(f"saved {gt_png} ({', '.join(f'{v}:{int((data == v).sum())}' for v in range(1, 5))} px), drag {drag_line}")


if __name__ == "__main__":
    main()
