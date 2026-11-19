"""Rasterize ink to images (for recognizers and progress previews).

Vector output (PDF) lives elsewhere; this module only makes bitmaps.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from PIL import Image, ImageDraw

from .ink import Stroke

_SUPERSAMPLE = 3


def smooth_stroke(stroke: Stroke, subdivisions: int = 4) -> np.ndarray:
    """Catmull-Rom interpolation through the points of a stroke.

    Generated ink is a coarse polyline; this rounds the corners the way a pen
    would. Strokes with fewer than three points are returned unchanged.
    """
    pts = np.asarray(stroke, dtype=np.float64)
    if len(pts) < 3 or subdivisions <= 1:
        return pts
    padded = np.concatenate([pts[:1], pts, pts[-1:]], axis=0)
    p0, p1, p2, p3 = padded[:-3], padded[1:-2], padded[2:-1], padded[3:]
    t = (np.arange(subdivisions) / subdivisions)[None, :, None]
    p0, p1, p2, p3 = (p[:, None, :] for p in (p0, p1, p2, p3))
    curve = 0.5 * (
        2 * p1
        + (-p0 + p2) * t
        + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t**2
        + (-p0 + 3 * p1 - 3 * p2 + p3) * t**3
    )
    return np.concatenate([curve.reshape(-1, 2), pts[-1:]], axis=0)


def rasterize(
    strokes: Sequence[Stroke],
    *,
    height: int = 128,
    max_width: int | None = None,
    padding: float = 0.12,
    line_width: float | None = None,
    smooth: bool = True,
) -> Image.Image:
    """Draw strokes in black on a white ``L`` image of the given height.

    The ink is scaled uniformly to fit ``height`` (minus padding); the width
    follows from the aspect ratio. If ``max_width`` is given and exceeded, the
    ink is scaled down further and vertically centred.
    ``line_width`` is in output pixels; the default scales with the height.
    """
    strokes = [np.asarray(s, dtype=np.float64) for s in strokes if len(s) > 0]
    pad = int(round(height * padding))
    if not strokes:
        return Image.new("L", (height, height), 255)

    pts = np.concatenate(strokes, axis=0)
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    extent = np.maximum(hi - lo, 1e-6)
    inner_h = height - 2 * pad
    scale = inner_h / extent[1]
    # Very flat inks (a lone minus sign) must not explode horizontally.
    scale = min(scale, inner_h * 8 / extent[0])
    width = int(np.ceil(extent[0] * scale)) + 2 * pad
    if max_width is not None and width > max_width:
        scale *= (max_width - 2 * pad) / (width - 2 * pad)
        width = max_width
    width = max(width, height // 2)

    if line_width is None:
        line_width = max(1.5, height / 48)

    ss = _SUPERSAMPLE
    image = Image.new("L", (width * ss, height * ss), 255)
    draw = ImageDraw.Draw(image)
    offset = np.array(
        [
            (width - extent[0] * scale) / 2 - lo[0] * scale,
            (height - extent[1] * scale) / 2 - lo[1] * scale,
        ]
    )
    w = max(1, int(round(line_width * ss)))
    radius = w / 2
    for stroke in strokes:
        if smooth:
            stroke = smooth_stroke(stroke)
        xy = (stroke * scale + offset) * ss
        if len(xy) == 1:
            x, y = xy[0]
            draw.ellipse([x - radius, y - radius, x + radius, y + radius], fill=0)
            continue
        draw.line([tuple(p) for p in xy], fill=0, width=w, joint="curve")
        for x, y in (xy[0], xy[-1]):  # round caps
            draw.ellipse([x - radius, y - radius, x + radius, y + radius], fill=0)
    return image.resize((width, height), Image.LANCZOS)
