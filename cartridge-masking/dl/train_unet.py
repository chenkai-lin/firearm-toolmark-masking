"""Train a U-Net to colour the primer: one class per pixel, from the normalised image.

Classes: 0 background, 1 breech-face impression, 2 aperture shear, 3 firing-pin shear (round
crater), 4 firing-pin impression (dragged part). The drag arrow (layer 5) is derived from
classes 3 and 4 afterwards, as in the classical pipeline.

Model: U-Net whose encoder is torchvision's ResNet-34 with ImageNet weights (PyTorch, official).
Input: 4 channels at --size px: the normalised grey image three times (ImageNet normalisation)
plus a radius channel (distance from the canvas centre / primer radius), which tells the network
where the primer edge is in the canonical frame (primer radius 400 px on 1280 px).

Validation: k-fold cross-validation with the folds of meta.csv (grouped by cartridge case, so all
scans of one case are in the same fold). Every sample is predicted by a model that did not see it
(out-of-fold). A final model is then trained on all samples and exported for local use.

Runs on Kaggle (GPU) or on a laptop (CPU, --quick, for a smoke test):
    python train_unet.py --data /kaggle/input/<dataset> --out /kaggle/working
    python train_unet.py --data <dataset folder> --out <folder> --quick

Outputs (in --out):
    folds/fold<k>/best.pt, folds/fold<k>/history.csv     per fold
    oof/<sample>.png                                       out-of-fold label map, 1280 x 1280
    oof_metrics.csv, cv_summary.csv                        per-sample and summary metrics vs the labels
    final/model.onnx, final/model.pt, final/config.json    model trained on all samples
    examples.png                                           predictions next to the labels
    run_info.json                                          settings, versions, times
"""

from __future__ import annotations

import argparse
import inspect
import json
import math
import random
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

CANVAS, PRIMER_R = 1280, 400
N_CLASSES = 5
CLASS_NAMES = {1: "breech_face", 2: "aperture_shear", 3: "firing_pin_shear", 4: "firing_pin_impression"}
COLOURS_BGR = {1: (25, 31, 216), 2: (86, 216, 86), 3: (216, 86, 186), 4: (216, 216, 86)}   # as compose.py
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
RESNET34_FILE = "resnet34-b627a593.pth"          # torchvision ImageNet weights (IMAGENET1K_V1)


# ----------------------------------------------------------------------------- data

def radius_channel(size: int) -> np.ndarray:
    c = (size - 1) / 2.0
    yy, xx = np.mgrid[0:size, 0:size]
    r = np.hypot(xx - c, yy - c) / (PRIMER_R * size / CANVAS)
    return (np.clip(r, 0, 2) / 2).astype(np.float32)


def load_samples(data: Path, size: int, limit: int | None) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    meta = pd.read_csv(data / "meta.csv")
    meta = meta[meta.use.astype(bool)].reset_index(drop=True)
    if limit:
        meta = meta.groupby("fold", group_keys=False).head(max(1, limit // meta.fold.nunique())).reset_index(drop=True)
    images, labels = [], []
    for r in meta.itertuples():
        img = cv2.imread(str(data / r.image), cv2.IMREAD_GRAYSCALE)
        lab = cv2.imread(str(data / r.label), cv2.IMREAD_UNCHANGED)
        images.append(cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA))
        labels.append(cv2.resize(lab, (size, size), interpolation=cv2.INTER_NEAREST))
    return meta, np.stack(images), np.stack(labels)


def augment(img: np.ndarray, lab: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Rotation about the canvas centre (any angle), small scale change, flip, lighting, blur, JPEG, noise."""
    size = img.shape[0]
    c = (size - 1) / 2.0
    m = cv2.getRotationMatrix2D((c, c), float(rng.uniform(0, 360)), float(rng.uniform(0.95, 1.05)))
    img = cv2.warpAffine(img, m, (size, size), flags=cv2.INTER_LINEAR, borderValue=0)
    lab = cv2.warpAffine(lab, m, (size, size), flags=cv2.INTER_NEAREST, borderValue=0)
    if rng.random() < 0.5:
        img, lab = img[:, ::-1].copy(), lab[:, ::-1].copy()
    x = img.astype(np.float32) / 255.0
    if rng.random() < 0.8:
        x = np.clip((x - 0.5) * rng.uniform(0.8, 1.2) + 0.5 + rng.uniform(-0.12, 0.12), 0, 1)
        x = x ** rng.uniform(0.8, 1.25)
    if rng.random() < 0.3:
        x = cv2.GaussianBlur(x, (0, 0), float(rng.uniform(0.3, 1.2)))
    if rng.random() < 0.3:
        ok, buf = cv2.imencode(".jpg", (x * 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(30, 90))])
        x = cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255.0
    if rng.random() < 0.3:
        x = np.clip(x + rng.normal(0, rng.uniform(0.005, 0.03), x.shape).astype(np.float32), 0, 1)
    return (x * 255).astype(np.uint8), lab


def to_input(gray_u8: np.ndarray, radius: np.ndarray) -> np.ndarray:
    """(4, H, W) float32: three ImageNet-normalised grey channels and the radius channel."""
    g = gray_u8.astype(np.float32) / 255.0
    return np.stack([(g - MEAN[i]) / STD[i] for i in range(3)] + [radius]).astype(np.float32)


class CartridgeSet(torch.utils.data.Dataset):
    def __init__(self, images: np.ndarray, labels: np.ndarray, train: bool, seed: int):
        self.images, self.labels, self.train, self.seed = images, labels, train, seed
        self.radius = radius_channel(images.shape[1])
        self.epoch = 0

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, i: int):
        img, lab = self.images[i], self.labels[i]
        if self.train:
            rng = np.random.default_rng([self.seed, self.epoch, i])
            img, lab = augment(img, lab, rng)
        return torch.from_numpy(to_input(img, self.radius)), torch.from_numpy(lab.astype(np.int64))


# ----------------------------------------------------------------------------- model

class Block(nn.Module):
    def __init__(self, cin: int, cout: int):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(True),
                                 nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(True))

    def forward(self, x):
        return self.net(x)


class UNetResNet34(nn.Module):
    """U-Net decoder on torchvision's ResNet-34 encoder; 4 input channels, 5 classes."""

    def __init__(self, weights_file: Path | None = None, pretrained: bool = True):
        super().__init__()
        enc = torchvision.models.resnet34(weights=None)
        if pretrained:
            if weights_file is not None and weights_file.is_file():
                enc.load_state_dict(torch.load(weights_file, map_location="cpu"))
            else:
                enc = torchvision.models.resnet34(weights=torchvision.models.ResNet34_Weights.IMAGENET1K_V1)
        w = enc.conv1.weight.data
        enc.conv1 = nn.Conv2d(4, 64, 7, 2, 3, bias=False)
        enc.conv1.weight.data = torch.cat([w, torch.zeros_like(w[:, :1])], 1)   # radius channel starts at 0
        self.stem = nn.Sequential(enc.conv1, enc.bn1, enc.relu)                  # 64, /2
        self.pool = enc.maxpool
        self.e1, self.e2, self.e3, self.e4 = enc.layer1, enc.layer2, enc.layer3, enc.layer4
        self.d4, self.d3 = Block(512 + 256, 256), Block(256 + 128, 128)
        self.d2, self.d1, self.d0 = Block(128 + 64, 64), Block(64 + 64, 32), Block(32, 16)
        self.head = nn.Conv2d(16, N_CLASSES, 1)

    def forward(self, x):
        up = lambda t: F.interpolate(t, scale_factor=2, mode="nearest")
        s0 = self.stem(x)
        s1 = self.e1(self.pool(s0))
        s2 = self.e2(s1)
        s3 = self.e3(s2)
        s4 = self.e4(s3)
        d = self.d4(torch.cat([up(s4), s3], 1))
        d = self.d3(torch.cat([up(d), s2], 1))
        d = self.d2(torch.cat([up(d), s1], 1))
        d = self.d1(torch.cat([up(d), s0], 1))
        return self.head(self.d0(up(d)))


def loss_fn(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Cross-entropy plus soft Dice over the four layers (small layers count as much as large ones)."""
    ce = F.cross_entropy(logits, target)
    prob = logits.float().softmax(1)
    onehot = F.one_hot(target, N_CLASSES).permute(0, 3, 1, 2).float()
    inter = (prob * onehot).sum((0, 2, 3))
    denom = prob.sum((0, 2, 3)) + onehot.sum((0, 2, 3))
    dice = (2 * inter + 1) / (denom + 1)
    return ce + (1 - dice[1:]).mean()


# ----------------------------------------------------------------------------- metrics

def iou_per_class(pred: np.ndarray, gt: np.ndarray) -> dict[str, float]:
    out = {}
    for c, name in CLASS_NAMES.items():
        p, g = pred == c, gt == c
        union = (p | g).sum()
        out[f"iou_{name}"] = float((p & g).sum() / union) if union else float("nan")
    for name, classes in (("crater", (3, 4)), ("primer", (1, 2, 3, 4))):
        p, g = np.isin(pred, classes), np.isin(gt, classes)
        union = (p | g).sum()
        out[f"iou_{name}"] = float((p & g).sum() / union) if union else float("nan")
    return out


def drag_from_label(label: np.ndarray, min_px: int = 200) -> tuple[float | None, list | None]:
    """Drag direction (degrees counter-clockwise from +x, y up) from the round crater (3) to the dragged part (4)."""
    ys, xs = np.nonzero(label == 3)
    ys4, xs4 = np.nonzero(label == 4)
    if len(xs) < min_px or len(xs4) < min_px:
        return None, None
    cx, cy, tx, ty = xs.mean(), ys.mean(), xs4.mean(), ys4.mean()
    angle = math.degrees(math.atan2(-(ty - cy), tx - cx)) % 360
    return round(angle, 1), [[round(float(cx), 1), round(float(cy), 1)], [round(float(tx), 1), round(float(ty), 1)]]


def angle_diff(a: float | None, b: float | None) -> float | None:
    if a is None or b is None or (isinstance(a, float) and math.isnan(a)) or (isinstance(b, float) and math.isnan(b)):
        return None
    return abs((a - b + 180) % 360 - 180)


# ----------------------------------------------------------------------------- training

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def make_scaler(enabled: bool):
    try:
        return torch.amp.GradScaler("cuda", enabled=enabled)
    except (AttributeError, TypeError):
        return torch.cuda.amp.GradScaler(enabled=enabled)


@torch.no_grad()
def predict_probs(model: nn.Module, images: np.ndarray, device: str, amp: bool) -> np.ndarray:
    """Class probabilities (N, C, S, S); test-time augmentation: original + horizontal flip."""
    model.eval()
    radius = radius_channel(images.shape[1])
    out = []
    for img in images:
        x = torch.from_numpy(np.stack([to_input(img, radius), to_input(img[:, ::-1].copy(), radius)])).to(device)
        with torch.autocast(device_type="cuda" if device == "cuda" else "cpu", enabled=amp):
            p = model(x).float().softmax(1)
        out.append(((p[0] + p[1].flip(-1)) / 2).cpu().numpy())
    return np.stack(out)


def train_one(images, labels, args, device, tag: str, val=None) -> tuple[nn.Module, list[dict]]:
    """Train one model; with ``val`` = (images, labels) keep the epoch with the best validation IoU."""
    set_seed(args.seed)
    model = UNetResNet34(Path(args.data) / "weights" / RESNET34_FILE, pretrained=not args.no_pretrained).to(device)
    ds = CartridgeSet(images, labels, train=True, seed=args.seed)
    loader = torch.utils.data.DataLoader(ds, batch_size=args.batch, shuffle=True, num_workers=args.workers,
                                         drop_last=len(ds) > args.batch, generator=torch.Generator().manual_seed(args.seed),
                                         persistent_workers=False)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    steps = max(1, args.epochs * len(loader))
    warm = max(1, min(3 * len(loader), steps // 10))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm))))
    amp = device == "cuda" and not args.no_amp
    scaler = make_scaler(amp)
    history, best, best_state = [], -1.0, None
    for epoch in range(args.epochs):
        ds.epoch = epoch
        model.train()
        t0, total, n = time.time(), 0.0, 0
        for x, y in loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda" if device == "cuda" else "cpu", enabled=amp):
                loss = loss_fn(model(x), y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            total, n = total + loss.detach().item() * len(x), n + len(x)
        row = {"epoch": epoch + 1, "loss": round(total / max(1, n), 4), "seconds": round(time.time() - t0, 1)}
        last = epoch + 1 == args.epochs
        if val is not None and ((epoch + 1) % args.val_every == 0 or last):
            pred = predict_probs(model, val[0], device, amp).argmax(1)
            ious = [np.nanmean([iou_per_class(p, g)[f"iou_{k}"] for p, g in zip(pred, val[1])]) for k in CLASS_NAMES.values()]
            row["val_mean_iou"] = round(float(np.nanmean(ious)), 4)
            if row["val_mean_iou"] > best:
                best, best_state = row["val_mean_iou"], {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        history.append(row)
        print(f"[{tag}] epoch {epoch + 1}/{args.epochs} loss {row['loss']:.4f}"
              + (f" val mIoU {row['val_mean_iou']:.4f}" if "val_mean_iou" in row else "") + f" ({row['seconds']} s)",
              flush=True)
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history


def colour(label: np.ndarray) -> np.ndarray:
    out = np.zeros(label.shape + (3,), np.uint8)
    for c, bgr in COLOURS_BGR.items():
        out[label == c] = bgr
    return out


def export_onnx(model: nn.Module, size: int, path: Path) -> str:
    model = model.cpu().eval()
    dummy = torch.zeros(1, 4, size, size)
    kwargs = dict(input_names=["input"], output_names=["logits"], opset_version=17,
                  dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}})
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        kwargs["dynamo"] = False
    try:
        torch.onnx.export(model, dummy, str(path), **kwargs)
        return "onnx"
    except Exception as exc:                                  # keep the run; local use can load model.pt
        print(f"ONNX export failed ({exc!r}); model.pt can still be used with PyTorch", flush=True)
        return f"failed: {exc!r}"[:300]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True, help="dataset folder with meta.csv")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--quick", action="store_true", help="smoke test: few samples, small size, 2 epochs, 1 fold")
    ap.add_argument("--size", type=int, default=768)
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--val-every", type=int, default=5)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--folds", type=str, default="all", help="'all' or a comma list, e.g. 0,1")
    ap.add_argument("--no-final", action="store_true", help="skip the final model on all samples")
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--limit", type=int, default=None, help="use only about this many samples")
    args = ap.parse_args()
    if args.quick:
        args.size, args.epochs, args.val_every = min(args.size, 256), 2, 1
        args.folds = args.folds if args.folds != "all" else "0"
        args.limit = args.limit or 20
    device = "cuda" if torch.cuda.is_available() else "cpu"
    t_start = time.time()
    args.out.mkdir(parents=True, exist_ok=True)
    print(f"device {device}" + (f" ({torch.cuda.get_device_name(0)})" if device == "cuda" else "")
          + f", torch {torch.__version__}, torchvision {torchvision.__version__}", flush=True)

    meta, images, labels = load_samples(args.data, args.size, args.limit)
    print(f"{len(meta)} samples at {args.size} px; folds {sorted(int(f) for f in meta.fold.unique())}", flush=True)
    folds = sorted(meta.fold.unique()) if args.folds == "all" else [int(f) for f in args.folds.split(",")]

    oof_dir = args.out / "oof"
    oof_dir.mkdir(exist_ok=True)
    rows = []
    for k in folds:
        tr, va = (meta.fold != k).to_numpy(), (meta.fold == k).to_numpy()
        model, hist = train_one(images[tr], labels[tr], args, device, f"fold {k}", val=(images[va], labels[va]))
        fdir = args.out / "folds" / f"fold{k}"
        fdir.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), fdir / "best.pt")
        pd.DataFrame(hist).to_csv(fdir / "history.csv", index=False)
        probs = predict_probs(model, images[va], device, device == "cuda" and not args.no_amp)
        for r, p in zip(meta[va].itertuples(), probs):
            full = cv2.resize(p.transpose(1, 2, 0), (CANVAS, CANVAS), interpolation=cv2.INTER_LINEAR).argmax(2)
            full = full.astype(np.uint8)
            cv2.imwrite(str(oof_dir / f"{r.sample}.png"), full)
            gt = cv2.imread(str(args.data / r.label), cv2.IMREAD_UNCHANGED)
            angle, line = drag_from_label(full)
            gt_angle = None if pd.isna(r.drag_angle_deg) else float(r.drag_angle_deg)
            rows.append({"sample": r.sample, "set": r.set, "number": r.number, "scan_type": r.scan_type,
                         "fold": k, **iou_per_class(full, gt), "drag_pred_deg": angle, "drag_label_deg": gt_angle,
                         "drag_presence_ok": (angle is None) == (gt_angle is None),
                         "drag_error_deg": angle_diff(angle, gt_angle)})
        del model
        if device == "cuda":
            torch.cuda.empty_cache()

    metrics = pd.DataFrame(rows)
    metrics.to_csv(args.out / "oof_metrics.csv", index=False)
    iou_cols = [c for c in metrics.columns if c.startswith("iou_")]
    summary = metrics.groupby("scan_type")[iou_cols + ["drag_error_deg"]].mean(numeric_only=True)
    summary.loc["all"] = metrics[iou_cols + ["drag_error_deg"]].mean(numeric_only=True)
    summary["n"] = metrics.groupby("scan_type").size().reindex(summary.index).fillna(len(metrics)).astype(int)
    summary["drag_presence_ok"] = metrics.groupby("scan_type").drag_presence_ok.mean().reindex(summary.index)
    summary.loc["all", "drag_presence_ok"] = metrics.drag_presence_ok.mean()
    summary.round(4).to_csv(args.out / "cv_summary.csv")
    print("\nOUT-OF-FOLD RESULTS vs the reviewed labels (mean IoU per layer)\n" + summary.round(3).to_string(), flush=True)

    tiles = []
    for r in metrics.sort_values("iou_primer").head(3).itertuples():      # the hardest cases first
        m = meta[meta["sample"] == r.sample].iloc[0]
        img = cv2.cvtColor(cv2.resize(cv2.imread(str(args.data / m.image), cv2.IMREAD_GRAYSCALE), (384, 384)), cv2.COLOR_GRAY2BGR)
        gt = cv2.resize(cv2.imread(str(args.data / m.label), cv2.IMREAD_UNCHANGED), (384, 384), interpolation=cv2.INTER_NEAREST)
        pr = cv2.resize(cv2.imread(str(oof_dir / f"{r.sample}.png"), cv2.IMREAD_UNCHANGED), (384, 384),
                        interpolation=cv2.INTER_NEAREST)
        tiles.append(np.hstack([img, colour(gt), colour(pr)]))
    if tiles:
        cv2.imwrite(str(args.out / "examples.png"), np.vstack(tiles))

    export = "skipped"
    if not args.no_final:
        model, hist = train_one(images, labels, args, device, "final")
        fin = args.out / "final"
        fin.mkdir(exist_ok=True)
        torch.save(model.state_dict(), fin / "model.pt")
        pd.DataFrame(hist).to_csv(fin / "history.csv", index=False)
        export = export_onnx(model, args.size, fin / "model.onnx")
        (fin / "config.json").write_text(json.dumps({
            "architecture": "U-Net, torchvision ResNet-34 encoder (ImageNet), 4 input channels",
            "input_size": args.size, "input": "3 x grey (ImageNet mean/std) + radius channel clip(r/R, 0, 2)/2",
            "imagenet_mean": MEAN, "imagenet_std": STD, "canvas": CANVAS, "primer_radius_px": PRIMER_R,
            "classes": {0: "background", **CLASS_NAMES}, "output": "logits (1, 5, size, size)",
            "test_time_augmentation": "original + horizontal flip, probabilities averaged",
            "trained_on": len(meta), "epochs": args.epochs, "seed": args.seed}, indent=2), encoding="utf-8")

    (args.out / "run_info.json").write_text(json.dumps({
        "args": {k: str(v) for k, v in vars(args).items()}, "device": device,
        "gpu": torch.cuda.get_device_name(0) if device == "cuda" else None,
        "torch": torch.__version__, "torchvision": torchvision.__version__, "opencv": cv2.__version__,
        "samples": len(meta), "folds": [int(f) for f in folds], "onnx_export": export,
        "minutes": round((time.time() - t_start) / 60, 1)}, indent=2), encoding="utf-8")
    print(f"\nDONE in {(time.time() - t_start) / 60:.1f} min -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
