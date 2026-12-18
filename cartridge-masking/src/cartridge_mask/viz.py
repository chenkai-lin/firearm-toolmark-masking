"""Figures for visual review: overlays, side-by-side panels and contact sheets."""

from __future__ import annotations

import cv2
import numpy as np

from .geometry import Circle

# BGR colours used consistently in all review figures.
COLOUR_PRIMER = (0, 220, 0)        # green: detected primer gap circle
COLOUR_CASE_RIM = (255, 140, 0)    # blue: case-head rim
COLOUR_FACE = (255, 0, 255)        # magenta: primer face / measurable 3D area (yellow was invisible on brass, user review)
COLOUR_REFERENCE = (0, 220, 0)     # green: canonical primer circle (r = 400 px)
COLOUR_TEXT = (255, 255, 255)
COLOUR_WARN = (60, 60, 255)


def to_bgr(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) if img.ndim == 2 else img.copy()


def draw_circle(img: np.ndarray, circle: Circle | None, colour, thickness: int, centre_mark: bool = True) -> None:
    if circle is None:
        return
    c = (int(round(circle.cx)), int(round(circle.cy)))
    cv2.circle(img, c, int(round(circle.r)), colour, thickness, cv2.LINE_AA)
    if centre_mark:
        cv2.drawMarker(img, c, colour, cv2.MARKER_CROSS, max(12, int(circle.r * 0.08)), thickness, cv2.LINE_AA)


def fit_height(img: np.ndarray, height: int) -> np.ndarray:
    s = height / img.shape[0]
    interp = cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR
    return cv2.resize(img, (max(1, int(round(img.shape[1] * s))), height), interpolation=interp)


def put_lines(img: np.ndarray, lines: list[tuple[str, tuple]], origin=(8, 22), scale: float = 0.55) -> None:
    """Draw text lines on a darkened box so they stay legible on bright, textured images (DEVLOG #16)."""
    if not lines:
        return
    font = cv2.FONT_HERSHEY_SIMPLEX
    x, y = origin
    step = int(26 * scale / 0.55)
    width = max(cv2.getTextSize(text, font, scale, 1)[0][0] for text, _ in lines)
    text_h = cv2.getTextSize("Ag", font, scale, 1)[0][1]
    x0, y0 = max(0, x - 6), max(0, y - text_h - 6)
    x1 = min(img.shape[1], x + width + 6)
    y1 = min(img.shape[0], y + step * (len(lines) - 1) + 8)
    img[y0:y1, x0:x1] = (img[y0:y1, x0:x1] * 0.3).astype(img.dtype)
    for text, colour in lines:
        cv2.putText(img, text, (x, y), font, scale, colour, 1, cv2.LINE_AA)
        y += step


def review_panel(original_bgr: np.ndarray, primer: Circle, case_rim: Circle | None, face: Circle | None,
                 normalized_u8: np.ndarray, reference_radius: float, title: str, info: list[str],
                 warnings: list[str], height: int = 640) -> np.ndarray:
    """Original with detected circles | canonical image with the reference primer circle."""
    left = to_bgr(original_bgr)
    t = max(2, int(round(min(left.shape[:2]) / 300)))
    draw_circle(left, case_rim, COLOUR_CASE_RIM, t)
    draw_circle(left, face, COLOUR_FACE, 2 * t, centre_mark=False)
    draw_circle(left, primer, COLOUR_PRIMER, t)
    right = to_bgr(normalized_u8)
    n = right.shape[0]
    draw_circle(right, Circle((n - 1) / 2, (n - 1) / 2, reference_radius), COLOUR_REFERENCE,
                2 * max(2, n // 400))
    left, right = fit_height(left, height), fit_height(right, height)
    put_lines(left, [(title, COLOUR_TEXT), ("original + detection", COLOUR_TEXT)])
    put_lines(right, [("normalized (green = r 400 px)", COLOUR_TEXT)]
              + [(s, COLOUR_TEXT) for s in info] + [(s, COLOUR_WARN) for s in warnings])
    gap = np.zeros((height, 8, 3), np.uint8)
    return np.hstack([left, gap, right])


def contact_sheet(panels: list[np.ndarray], columns: int, cell_height: int, labels: list[str] | None = None,
                  label_colours: list[tuple] | None = None) -> np.ndarray:
    """Grid of panels scaled to the same height (padded to the same width)."""
    scaled = [fit_height(p, cell_height) for p in panels]
    width = max(p.shape[1] for p in scaled)
    cells = []
    for i, p in enumerate(scaled):
        cell = np.zeros((cell_height + 28, width + 10, 3), np.uint8)
        cell[:cell_height, :p.shape[1]] = p
        if labels:
            colour = label_colours[i] if label_colours else COLOUR_TEXT
            cv2.putText(cell, labels[i], (4, cell_height + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, colour, 1, cv2.LINE_AA)
        cells.append(cell)
    while len(cells) % columns:
        cells.append(np.zeros_like(cells[0]))
    rows = [np.hstack(cells[i:i + columns]) for i in range(0, len(cells), columns)]
    return np.vstack(rows)
