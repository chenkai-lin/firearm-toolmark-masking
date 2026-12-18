"""Compose the five layers into one label map and render it.

Order of masking (layer specification):
    1. breech-face impression (red)      2. aperture shear (green)
    3. firing-pin shear (purple)         4. firing-pin impression (light blue)
    5. firing-pin drag (blue arrow)

Layers 1-4 are written into a label map in this order (a later layer overwrites an
earlier one where they meet); layer 5 is a vector arrow drawn on top.

Which part of the firing-pin mark goes into layers 3 and 4 is decided only in
``firing_pin_regions`` (DEVLOG #28, docs/pdf_reference_comparison/README.md): as in
both reference figures, the round crater (where the arrow starts) is always layer 3, and
only the elongated part towards the arrow tip is layer 4.

Colours and blending follow the reference figure (page 2), measured in HSV (DEVLOG #25):
each layer replaces hue and saturation but keeps the brightness of the scan, so the
surface texture stays visible under the colour ("shading-like" tint).
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from . import viz
from .segment3d import DragResult

NODATA_TINT_VALUE = 0.62   # brightness used under a tint where the scan has no data


@dataclass(frozen=True)
class Layer:
    value: int          # value in the label map
    key: str            # machine name (file names, JSON)
    name: str           # specification wording
    region: str         # geometric region drawn for this layer
    hue_deg: float      # tint hue, measured on the reference figure
    saturation: float   # tint saturation, measured on the reference figure
    value_gain: float   # brightness of the tinted scan relative to the untinted scan (reference figure)

    @property
    def colour(self) -> tuple:
        """Flat BGR colour (legend, label image): the tint at 85% brightness."""
        return hsv_to_bgr(self.hue_deg, self.saturation if self.saturation > 0.6 else 0.6, 0.85)


def hsv_to_bgr(hue_deg: float, saturation: float, value: float) -> tuple:
    px = np.array([[[hue_deg / 2.0, saturation * 255.0, value * 255.0]]], np.float32)
    bgr = cv2.cvtColor(px.astype(np.uint8), cv2.COLOR_HSV2BGR)[0, 0]
    return tuple(int(c) for c in bgr)


# Hue / saturation / brightness of each layer in the reference figure (page 2, ref image 750 x 735).
LAYERS = (
    Layer(1, "breech_face_impression", "Breech-face impression", "breech_face", 2.0, 0.89, 1.00),
    Layer(2, "aperture_shear", "Aperture shear", "aperture_shear", 120.0, 0.32, 0.80),
    Layer(3, "firing_pin_shear", "Firing-pin shear", "firing_pin_shear", 286.0, 0.33, 0.90),
    Layer(4, "firing_pin_impression", "Firing-pin impression", "firing_pin_impression", 180.0, 0.55, 1.00),
)
DRAG_COLOUR = (240, 10, 4)       # reference arrow blue (BGR), drawn solid
DRAG_NAME = "Firing-pin drag"


def firing_pin_regions(round_part: np.ndarray, elongated_part: np.ndarray,
                       drag_detected: bool) -> dict[str, np.ndarray]:
    """Assign the parts of the firing-pin mark to layers 3 and 4 (user decision, DEVLOG #28).

    One geometric rule for every scan, as drawn in both reference figures:
    round crater, where the drag arrow starts -> layer 3 "firing-pin shear" (purple);
    elongated part towards the arrow tip -> layer 4 "firing-pin impression" (light blue).
    Without a drag there is no elongated part, so the whole impression is layer 3.
    """
    if drag_detected:
        return {"firing_pin_shear": round_part, "firing_pin_impression": elongated_part}
    return {"firing_pin_shear": round_part | elongated_part, "firing_pin_impression": np.zeros_like(round_part)}


def compose_label_map(regions: dict[str, np.ndarray]) -> np.ndarray:
    """uint8 label map: 0 = background, 1-4 = layers in layer order (later overwrite earlier)."""
    shape = next(iter(regions.values())).shape
    label = np.zeros(shape, np.uint8)
    for layer in LAYERS:
        mask = regions.get(layer.region)
        if mask is not None:
            label[mask] = layer.value
    return label


def layer_masks(label: np.ndarray) -> dict[str, np.ndarray]:
    """Per-layer boolean masks from a label map (after overwriting, so they are disjoint)."""
    return {layer.key: label == layer.value for layer in LAYERS}


def draw_drag(img: np.ndarray, drag: DragResult | None, crater_radius: float, thickness: int = 4) -> None:
    """Layer 5: hollow circle at the crater centre and an arrow along the drag, to just past the tip."""
    if drag is None or not drag.detected or drag.tip is None:
        return
    sx, sy = drag.start
    tx, ty = drag.tip
    length = float(np.hypot(tx - sx, ty - sy))
    ux, uy = (tx - sx) / max(length, 1e-6), (ty - sy) / max(length, 1e-6)
    end = (int(round(tx + 0.12 * crater_radius * ux)), int(round(ty + 0.12 * crater_radius * uy)))
    r = max(4, int(round(0.18 * crater_radius)))
    cv2.circle(img, (int(round(sx)), int(round(sy))), r, DRAG_COLOUR, thickness, cv2.LINE_AA)
    start = (int(round(sx + r * ux)), int(round(sy + r * uy)))
    tip_len = min(0.35, 0.25 * crater_radius / max(length, 1.0))
    cv2.arrowedLine(img, start, end, DRAG_COLOUR, thickness, cv2.LINE_AA, tipLength=tip_len)


def render_overlay(base: np.ndarray, label: np.ndarray, drag: DragResult | None, crater_radius: float,
                   nodata: np.ndarray | None = None) -> np.ndarray:
    """Layer tints on the (grayscale) scan, plus the drag arrow.

    Inside a layer, hue and saturation come from the layer and the brightness from the
    scan (times the layer's value gain), so ridges, striations and shadows stay visible.
    Pixels without data (``nodata``) get a fixed mid brightness so that the layer
    still shows there.
    """
    gray = base if base.ndim == 2 else cv2.cvtColor(base, cv2.COLOR_BGR2GRAY)
    v_scan = gray.astype(np.float32) / 255.0
    out = viz.to_bgr(gray)
    for layer in LAYERS:
        m = label == layer.value
        if not m.any():
            continue
        v = np.clip(v_scan * layer.value_gain, 0, 1)
        if nodata is not None:
            v[nodata] = NODATA_TINT_VALUE
        hsv = np.empty(gray.shape + (3,), np.uint8)
        hsv[..., 0] = int(round(layer.hue_deg / 2.0)) % 180
        hsv[..., 1] = int(round(layer.saturation * 255))
        hsv[..., 2] = (v * 255).astype(np.uint8)
        out[m] = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[m]
    draw_drag(out, drag, crater_radius)
    return out


def render_label(label: np.ndarray, drag: DragResult | None, crater_radius: float,
                 valid: np.ndarray | None = None) -> np.ndarray:
    """Flat-colour label image (no-data dark grey, background black)."""
    out = np.zeros(label.shape + (3,), np.uint8)
    if valid is not None:
        out[valid] = (60, 60, 60)
    for layer in LAYERS:
        out[label == layer.value] = layer.colour
    draw_drag(out, drag, crater_radius)
    return out


def legend(width: int, drag_detected: bool, height: int = 34) -> np.ndarray:
    """One-row legend strip with the five layers in layer order."""
    strip = np.full((height, width, 3), 255, np.uint8)
    x = 10
    items = [(f"{l.value} {l.name}", l.colour) for l in LAYERS]
    items.append((f"5 {DRAG_NAME}" + ("" if drag_detected else " (none)"), DRAG_COLOUR))
    for text, colour in items:
        cv2.rectangle(strip, (x, 9), (x + 16, height - 9), colour, -1)
        cv2.putText(strip, text, (x + 22, height - 11), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (30, 30, 30), 1, cv2.LINE_AA)
        x += 32 + cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)[0][0]
    return strip


def side_by_side(original: np.ndarray, overlay: np.ndarray, label_img: np.ndarray, title: str,
                 info: list[str], warnings: list[str], drag_detected: bool, height: int = 560) -> np.ndarray:
    """Summary figure: original scan | masks on the scan | label map, with title and legend."""
    panels = [viz.fit_height(viz.to_bgr(p), height) for p in (original, overlay, label_img)]
    for p, cap in zip(panels, ("original", "masks on scan", "label map")):
        viz.put_lines(p, [(cap, viz.COLOUR_TEXT)], scale=0.6)
    gap = np.full((height, 8, 3), 255, np.uint8)
    body = np.hstack([panels[0], gap, panels[1], gap, panels[2]])
    head = np.full((30 + 24 * (len(info) + len(warnings)), body.shape[1], 3), 255, np.uint8)
    cv2.putText(head, title, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 1, cv2.LINE_AA)
    y = 46
    for line, colour in [(s, (60, 60, 60)) for s in info] + [(s, (0, 0, 200)) for s in warnings]:
        cv2.putText(head, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, colour, 1, cv2.LINE_AA)
        y += 24
    return np.vstack([head, body, legend(body.shape[1], drag_detected)])
