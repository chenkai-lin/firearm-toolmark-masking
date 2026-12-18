"""Make docs/figures/layer_guide.png: what the five layers are, on a NIST 3D scan.

Run `python start_here.py` first (it writes my_results/), then from the repository root:
    .venv/Scripts/python docs/figures/make_layer_guide.py      (Linux/macOS: .venv/bin/python)
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
NAME = "nist-lightstone_smith-wesson-40ve-sigma_lightstone-sw-4-1_x3p"
RUN = ROOT / "my_results" / "other"
SCAN = RUN / "normalized" / "nist_lightstone_x3p" / "hillshade" / f"{NAME}_norm.png"
M2 = RUN / "m2" / NAME
OUT = Path(__file__).with_name("layer_guide.png")

CROP = (150, 1130)          # canonical frame: primer centre (640, 640), primer radius 400 px
LAYERS = {                  # label value -> (number, name, what it is)
    1: ("1", "Breech-face impression", "the primer surface pressed against the breech face (red)"),
    2: ("2", "Aperture shear", "striations scraped by the edge of the firing-pin hole (green)"),
    3: ("3", "Firing-pin shear", "the round crater where the firing pin struck (purple)"),
    4: ("4", "Firing-pin impression", "the part of the crater the pin dragged (light blue)"),
}
DRAG = ("5", "Firing-pin drag", "direction the pin was dragged as the action unlocked (blue arrow)")
# callout box positions (crop coordinates) for each number
BOX = {"1": (95, 120), "2": (60, 560), "3": (430, 905), "4": (720, 905), "5": (905, 700)}


def inner_point(mask: np.ndarray) -> tuple[float, float]:
    """The point deepest inside a mask (maximum of the distance transform)."""
    dist = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
    y, x = np.unravel_index(np.argmax(dist), dist.shape)
    return float(x), float(y)


def main() -> None:
    a, b = CROP
    scan = cv2.imread(str(SCAN), cv2.IMREAD_GRAYSCALE)[a:b, a:b]
    overlay = cv2.cvtColor(cv2.imread(str(M2 / "overlay.png")), cv2.COLOR_BGR2RGB)[a:b, a:b]
    label = cv2.imread(str(M2 / "label.png"), cv2.IMREAD_GRAYSCALE)[a:b, a:b]
    drag = json.loads((M2 / "result.json").read_text(encoding="utf-8"))["drag"]

    targets = {LAYERS[v][0]: inner_point(label == v) for v in LAYERS if (label == v).any()}
    if drag.get("detected"):
        s, t = np.array(drag["start"]) - a, np.array(drag["tip"]) - a
        targets["5"] = tuple(s + 0.6 * (t - s))

    fig, axes = plt.subplots(1, 2, figsize=(12, 6.5), dpi=130)
    axes[0].imshow(scan, cmap="gray", vmin=0, vmax=255)
    axes[0].set_title("Before: 3D scan of a fired primer (hillshade)", fontsize=12)
    axes[1].imshow(overlay)
    axes[1].set_title("After: the five layers", fontsize=12)
    for num, (x, y) in targets.items():
        bx, by = BOX[num]
        axes[1].annotate(num, xy=(x, y), xytext=(bx, by), fontsize=13, color="white", weight="bold",
                         ha="center", va="center",
                         bbox=dict(boxstyle="square,pad=0.35", fc="#3a6fc4", ec="#1f3f78"),
                         arrowprops=dict(arrowstyle="-", color="#3a6fc4", lw=2))
    for ax in axes:
        ax.set_xticks([]), ax.set_yticks([])
    rows = [LAYERS[v] for v in sorted(LAYERS)] + [DRAG]
    text = "\n".join(f"{n}  {name}: {what}" for n, name, what in rows)
    fig.text(0.06, 0.02, text, fontsize=10.5, va="bottom", family="DejaVu Sans")
    fig.suptitle("NIST Lightstone SW 4-1 (.40 S&W), 3D topography scan", fontsize=13, y=0.98)
    fig.subplots_adjust(left=0.02, right=0.98, top=0.9, bottom=0.21, wspace=0.04)
    fig.savefig(OUT)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
