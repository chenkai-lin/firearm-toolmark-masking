"""Colour samples with the trained U-Net (deep-learning route); same outputs as run_m2 / run_m3.

The model (model.onnx + config.json from the Kaggle run, dl/train_unet.py) predicts one class per
pixel on the normalised image; the drag arrow is then drawn from the round crater (purple)
through the dragged part (light blue), as in the classical pipeline. Runs on the CPU with
onnxruntime (Microsoft); PyTorch is not needed.

Usage (from cartridge-masking):
    python dl/run_dl.py --model ../dl-data/kaggle-results/final --normalized ../cartridge-9mm-normalized \\
        --dataset ../cartridge-9mm-baseline --out ../dl-data/colour/final/9mm
    # evaluation: the out-of-fold predictions of the cross-validation instead of the final model
    python dl/run_dl.py --oof ../dl-data/kaggle-results/oof --normalized ... --dataset ... --out ../dl-data/colour/oof/9mm

Outputs (in --out): <sample>/label.png, overlay.png, side_by_side.png, result.json; dl_summary.csv
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cartridge_mask import compose  # noqa: E402
from cartridge_mask.normalize import OUTPUT_SIZE_PX, TARGET_RADIUS_PX  # noqa: E402
from cartridge_mask.segment3d import DragResult  # noqa: E402

CROP = 430
MIN_PX = 200                    # smallest crater / dragged part that counts (pixels at 1280 px)


def radius_channel(size: int) -> np.ndarray:
    c = (size - 1) / 2.0
    yy, xx = np.mgrid[0:size, 0:size]
    r = np.hypot(xx - c, yy - c) / (TARGET_RADIUS_PX * size / OUTPUT_SIZE_PX)
    return (np.clip(r, 0, 2) / 2).astype(np.float32)


class Model:
    """The exported U-Net; input as in dl/train_unet.py (3 x grey + radius channel)."""

    def __init__(self, folder: Path):
        import onnxruntime as ort
        self.config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
        self.size = int(self.config["input_size"])
        self.mean, self.std = self.config["imagenet_mean"], self.config["imagenet_std"]
        self.session = ort.InferenceSession(str(folder / "model.onnx"), providers=["CPUExecutionProvider"])
        self.radius = radius_channel(self.size)

    def _input(self, gray: np.ndarray) -> np.ndarray:
        g = gray.astype(np.float32) / 255.0
        return np.stack([(g - self.mean[i]) / self.std[i] for i in range(3)] + [self.radius]).astype(np.float32)

    def predict(self, gray_1280: np.ndarray) -> np.ndarray:
        small = cv2.resize(gray_1280, (self.size, self.size), interpolation=cv2.INTER_AREA)
        x = np.stack([self._input(small), self._input(small[:, ::-1].copy())])
        logits = self.session.run(None, {"input": x})[0]
        e = np.exp(logits - logits.max(1, keepdims=True))
        p = e / e.sum(1, keepdims=True)
        prob = (p[0] + p[1][:, :, ::-1]) / 2                          # test-time augmentation: flip
        full = cv2.resize(prob.transpose(1, 2, 0), (OUTPUT_SIZE_PX, OUTPUT_SIZE_PX), interpolation=cv2.INTER_LINEAR)
        return full.argmax(2).astype(np.uint8)


def primer_disc() -> np.ndarray:
    c = (OUTPUT_SIZE_PX - 1) / 2.0
    yy, xx = np.mgrid[0:OUTPUT_SIZE_PX, 0:OUTPUT_SIZE_PX]
    return np.hypot(xx - c, yy - c) <= TARGET_RADIUS_PX


def drag_of(label: np.ndarray) -> tuple[DragResult, float]:
    """Arrow from the round crater (3) through the dragged part (4); returns (drag, crater radius)."""
    ys, xs = np.nonzero(label == 3)
    crater_r = math.sqrt(max(len(xs), 1) / math.pi)
    ys4, xs4 = np.nonzero(label == 4)
    if len(xs) < MIN_PX or len(xs4) < MIN_PX:
        start = (float(xs.mean()), float(ys.mean())) if len(xs) else (OUTPUT_SIZE_PX / 2, OUTPUT_SIZE_PX / 2)
        return DragResult(False, None, None, start, None, 0.0, 0.0, 0.0, ["no dragged part predicted"]), crater_r
    cx, cy = float(xs.mean()), float(ys.mean())
    dx, dy = float(xs4.mean()) - cx, float(ys4.mean()) - cy
    norm = math.hypot(dx, dy) or 1.0
    ux, uy = dx / norm, dy / norm
    reach = float(((xs4 - cx) * ux + (ys4 - cy) * uy).max())        # farthest light-blue pixel along the axis
    tip = (cx + ux * reach, cy + uy * reach)
    angle_image = math.degrees(math.atan2(dy, dx)) % 360
    return DragResult(True, round((360 - angle_image) % 360, 1), round(angle_image, 1), (cx, cy), tip,
                      0.0, 0.0, 1.0, []), crater_r


def original_canonical(row, norm_dir: Path, dataset: Path) -> np.ndarray:
    if row.modality == "photo":
        bgr = cv2.imread(str(dataset / row.source_path), cv2.IMREAD_COLOR)
        return cv2.warpAffine(bgr, np.array(json.loads(row.affine)), (OUTPUT_SIZE_PX, OUTPUT_SIZE_PX),
                              flags=cv2.INTER_LINEAR)
    return cv2.cvtColor(cv2.imread(str(norm_dir / row.output_image), cv2.IMREAD_GRAYSCALE), cv2.COLOR_GRAY2BGR)


def crop(img: np.ndarray) -> np.ndarray:
    c = OUTPUT_SIZE_PX // 2
    return img[c - CROP:c + CROP, c - CROP:c + CROP].copy()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", type=Path, help="folder with model.onnx and config.json")
    ap.add_argument("--oof", type=Path, help="folder with out-of-fold label maps (<sample>.png) instead of a model")
    ap.add_argument("--normalized", type=Path, required=True)
    ap.add_argument("--dataset", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--match", default=None, help="regex on sample names: process only these")
    args = ap.parse_args()
    if (args.model is None) == (args.oof is None):
        raise SystemExit("give either --model or --oof")
    model = Model(args.model) if args.model else None
    method = (f"U-Net (deep learning), model {args.model.name}" if model else
              "U-Net (deep learning), out-of-fold prediction of the cross-validation")
    log = pd.read_csv(args.normalized / "normalization_log.csv")
    if args.match:
        log = log[log.name.str.contains(args.match, regex=True)]
    disc = primer_disc()
    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for row in log.itertuples():
        t0 = time.time()
        gray = cv2.imread(str(args.normalized / row.output_image), cv2.IMREAD_GRAYSCALE)
        valid = cv2.imread(str(args.normalized / row.output_valid_mask), cv2.IMREAD_GRAYSCALE) > 0
        if model:
            label = model.predict(gray)
        else:
            path = args.oof / f"{row.name}.png"
            if not path.is_file():
                continue
            label = cv2.imread(str(path), cv2.IMREAD_UNCHANGED).astype(np.uint8)
        label[~disc] = 0
        drag, crater_r = drag_of(label)
        d = args.out / row.name
        d.mkdir(exist_ok=True)
        cv2.imwrite(str(d / "label.png"), label)
        overlay = compose.render_overlay(gray, label, drag, crater_r, nodata=~valid)
        cv2.imwrite(str(d / "overlay.png"), overlay)
        label_img = compose.render_label(label, drag, crater_r, valid=valid)
        drag_txt = f"drag {drag.angle_deg:.0f} deg (from the predicted light-blue part)" if drag.detected else "no drag"
        figure = compose.side_by_side(crop(original_canonical(row, args.normalized, args.dataset)), crop(overlay),
                                      crop(label_img), title=f"{row.name}  (deep learning: U-Net)",
                                      info=[drag_txt, method], warnings=[], drag_detected=drag.detected)
        cv2.imwrite(str(d / "side_by_side.png"), figure)
        areas = {layer.key: int((label == layer.value).sum()) for layer in compose.LAYERS}
        result = {"name": row.name, "method": method, "modality": row.modality,
                  "drag": {"detected": drag.detected, "angle_deg": drag.angle_deg, "start": list(drag.start),
                           "tip": list(drag.tip) if drag.tip else None},
                  "layer_pixels": areas, "angle_convention": "degrees counter-clockwise from +x as displayed (y up)",
                  "seconds": round(time.time() - t0, 2)}
        if model:
            result["model_config"] = model.config
        (d / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        rows.append({"name": row.name, "modality": row.modality, "drag_detected": drag.detected,
                     "drag_angle_deg": drag.angle_deg, **areas, "seconds": result["seconds"]})
        print(f"{row.name:60s} drag={'%5.1f' % drag.angle_deg if drag.detected else ' none'} "
              f"[{result['seconds']:.1f}s]", flush=True)
    pd.DataFrame(rows).to_csv(args.out / "dl_summary.csv", index=False)
    print(f"{len(rows)} samples -> {args.out}")


if __name__ == "__main__":
    main()
