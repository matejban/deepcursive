"""Procedurally generated "hand-drawn" strokes.

Used for everything that is not a symbol from the bank: fraction bars, the
radical sign with its overline, underlines, diacritic marks and a few simple
punctuation marks. All functions are deterministic given the ``rng``.

Coordinates follow the package convention: ``y`` grows downwards.
"""

from __future__ import annotations

import numpy as np

from .ink import Stroke


def wobbly_line(
    p0: tuple[float, float],
    p1: tuple[float, float],
    rng: np.random.Generator,
    *,
    wobble: float = 0.012,
    max_wobble: float | None = None,
    step: float | None = None,
) -> Stroke:
    """A straight line as a person draws it: slightly bent, slightly tilted.

    ``wobble`` is the perpendicular amplitude as a fraction of the line
    length, optionally capped at ``max_wobble`` (absolute units).
    """
    a = np.asarray(p0, dtype=np.float64)
    b = np.asarray(p1, dtype=np.float64)
    d = b - a
    length = float(np.hypot(d[0], d[1]))
    if length < 1e-9:
        return a.reshape(1, 2).astype(np.float32)
    if step is None:
        step = length / 12.0
    n = int(np.clip(np.ceil(length / step) + 1, 4, 200))
    t = np.linspace(0.0, 1.0, n)
    amp = wobble * length
    if max_wobble is not None:
        amp = min(amp, max_wobble)
    # Low-frequency bend (a bow plus an S-shape) that vanishes at both ends,
    # plus an independent tilt of the far end.
    bow = rng.normal(0.0, 1.0) * np.sin(np.pi * t)
    s_shape = rng.normal(0.0, 0.6) * np.sin(2.0 * np.pi * t + rng.uniform(-0.5, 0.5))
    s_shape -= s_shape[0] + (s_shape[-1] - s_shape[0]) * t
    tilt = rng.normal(0.0, 0.8) * (t - 0.5)
    offset = amp * (bow + s_shape + tilt)
    normal = np.array([-d[1], d[0]]) / length
    pts = a + np.outer(t, d) + np.outer(offset, normal)
    return pts.astype(np.float32)


def polyline(
    points: list[tuple[float, float]],
    rng: np.random.Generator,
    *,
    wobble: float = 0.02,
    max_wobble: float | None = None,
) -> Stroke:
    """One continuous stroke through ``points`` with wobbly segments."""
    parts = []
    for i in range(len(points) - 1):
        seg = wobbly_line(points[i], points[i + 1], rng, wobble=wobble, max_wobble=max_wobble)
        parts.append(seg if i == 0 else seg[1:])
    return np.concatenate(parts, axis=0).astype(np.float32)


def dot(center: tuple[float, float], size: float, rng: np.random.Generator) -> Stroke:
    """A pen dot: a very short stroke (round caps make it a dot)."""
    cx, cy = center
    angle = rng.uniform(0.0, np.pi)
    r = 0.5 * size * rng.uniform(0.3, 1.0)
    dx, dy = r * np.cos(angle), r * np.sin(angle)
    return np.asarray([[cx - dx, cy - dy], [cx + dx, cy + dy]], dtype=np.float32)


def radical(
    left: float,
    right: float,
    top: float,
    bottom: float,
    overline_end: float | None,
    rng: np.random.Generator,
    *,
    unit: float,
) -> Stroke:
    """Square-root sign written in one go: tick, down, up, then the overline.

    ``left/right/top/bottom`` is the box of the radical glyph; the overline
    continues at ``top`` to ``overline_end`` (``None`` for a bare radical).
    ``unit`` is the local font size and scales the random offsets.
    """
    w = right - left
    h = bottom - top
    j = lambda s: float(rng.normal(0.0, s * unit))  # noqa: E731
    tick = min(0.22 * w, 0.2 * unit)
    pts = [
        (left + j(0.01), top + 0.60 * h + j(0.015)),
        (left + tick + j(0.01), top + 0.52 * h + j(0.015)),
        (left + 0.48 * w + j(0.012), bottom + j(0.012)),
        (right + j(0.012), top + j(0.008)),
    ]
    if overline_end is not None and overline_end > right:
        sag = j(0.012)
        pts.append((overline_end + j(0.015), top + sag))
    return polyline(pts, rng, wobble=0.012, max_wobble=0.02 * unit)


def brace(x0: float, x1: float, y_end: float, y_tip: float, rng: np.random.Generator, *,
          unit: float) -> Stroke:
    """A horizontal curly brace in one stroke, from ``x0`` to ``x1``.

    The ends are at height ``y_end`` and the middle tip at ``y_tip`` (below
    the ends for an underbrace, above them for an overbrace).
    """
    h = y_tip - y_end
    ym = y_end + 0.5 * h
    mid = 0.5 * (x0 + x1) + float(rng.normal(0.0, 0.01 * unit))
    r = min(0.5 * abs(h), 0.25 * (x1 - x0))
    sgn = 1.0 if h >= 0 else -1.0

    def arc(cx: float, cy: float, a0: float, a1: float, n: int = 6) -> np.ndarray:
        t = np.linspace(a0, a1, n)
        return np.stack([cx + r * np.cos(t), cy + sgn * r * np.sin(t)], axis=1)

    left = np.concatenate([
        arc(x0 + r, y_end, np.pi, 0.5 * np.pi),         # end curls toward the bar
        arc(mid - r, ym + sgn * r, 1.5 * np.pi, 2.0 * np.pi)[1:],  # bar curls into the tip
    ])
    right = np.concatenate([
        arc(mid + r, ym + sgn * r, np.pi, 1.5 * np.pi),
        arc(x1 - r, y_end, 0.5 * np.pi, 0.0)[1:],
    ])
    pts = np.concatenate([left, right[1:]])
    jitter = rng.normal(0.0, 0.006 * unit, size=pts.shape)
    jitter[[0, -1]] = 0.0
    return (pts + jitter).astype(np.float32)


def box(x0: float, y0: float, x1: float, y1: float, rng: np.random.Generator, *, unit: float) -> Stroke:
    """A rectangle drawn in one stroke, the end slightly overshooting the start."""
    j = lambda s: float(rng.normal(0.0, s * unit))  # noqa: E731
    pts = [(x0 + j(0.01), y0 + j(0.01)), (x1 + j(0.012), y0 + j(0.01)), (x1 + j(0.01), y1 + j(0.012)),
           (x0 + j(0.012), y1 + j(0.01)), (x0 + j(0.01), y0 + 0.08 * unit + j(0.01)),
           (x0 + 0.12 * unit + j(0.01), y0 - 0.02 * unit + j(0.01))]
    return polyline(pts, rng, wobble=0.006, max_wobble=0.02 * unit)


# --------------------------------------------------------------------------
# Simple shapes drawn into a box (xmin, ymin, xmax, ymax), y down
# --------------------------------------------------------------------------

Box = tuple[float, float, float, float]


def _at(box: Box, u: float, v: float) -> tuple[float, float]:
    x0, y0, x1, y1 = box
    return (x0 + u * (x1 - x0), y0 + v * (y1 - y0))


def shape(name: str, box: Box, rng: np.random.Generator, *, unit: float) -> list[Stroke]:
    """Draw the procedural shape ``name`` inside ``box``.

    ``unit`` is the local font size (used for dot sizes and jitter).
    """
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    dot_size = 0.03 * unit
    j = lambda s: float(rng.normal(0.0, s * unit))  # noqa: E731

    if name == "hline":
        y = 0.5 * (y0 + y1)
        return [wobbly_line((x0, y + j(0.006)), (x1, y + j(0.006)), rng, max_wobble=0.02 * unit)]
    if name == "vline":
        x = 0.5 * (x0 + x1)
        return [wobbly_line((x + j(0.006), y0), (x + j(0.006), y1), rng, max_wobble=0.02 * unit)]
    if name == "slash":
        return [wobbly_line(_at(box, 0.0, 1.0), _at(box, 1.0, 0.0), rng)]
    if name == "dot":
        return [dot(_at(box, 0.5, 0.5), dot_size, rng)]
    if name == "dots2":  # diaeresis
        return [dot(_at(box, 0.15, 0.5), dot_size, rng), dot(_at(box, 0.85, 0.5), dot_size, rng)]
    if name == "dots2v":  # colon
        return [dot(_at(box, 0.5, 0.1), dot_size, rng), dot(_at(box, 0.5, 0.9), dot_size, rng)]
    if name == "dots3":
        return [dot((x0 + u * w + j(0.004), 0.5 * (y0 + y1) + j(0.006)), dot_size, rng) for u in (0.1, 0.5, 0.9)]
    if name == "dots3v":
        return [dot((0.5 * (x0 + x1) + j(0.006), y0 + v * h), dot_size, rng) for v in (0.1, 0.5, 0.9)]
    if name == "dots3diag":
        return [dot((x0 + u * w, y0 + u * h), dot_size, rng) for u in (0.1, 0.5, 0.9)]
    if name == "tick":  # apostrophe, acute accent, comma: short stroke leaning right
        return [wobbly_line(_at(box, 0.85, 0.0), _at(box, 0.15, 1.0), rng, wobble=0.05)]
    if name == "backtick":
        return [wobbly_line(_at(box, 0.15, 0.0), _at(box, 0.85, 1.0), rng, wobble=0.05)]
    if name == "ticks2":  # double quote
        left = (x0, y0, x0 + 0.4 * w, y1)
        right = (x0 + 0.6 * w, y0, x1, y1)
        return shape("tick", left, rng, unit=unit) + shape("tick", right, rng, unit=unit)
    if name == "caron":
        pts = [_at(box, 0.0, 0.0), (x0 + 0.5 * w + j(0.01), y1), _at(box, 1.0, 0.0)]
        return [polyline(pts, rng, wobble=0.04)]
    if name == "circumflex":
        pts = [_at(box, 0.0, 1.0), (x0 + 0.5 * w + j(0.01), y0), _at(box, 1.0, 1.0)]
        return [polyline(pts, rng, wobble=0.04)]
    if name == "tilde":
        t = np.linspace(0.0, 1.0, 14)
        ys = 0.5 * (y0 + y1) - 0.5 * h * np.sin(2.0 * np.pi * t) * rng.uniform(0.8, 1.0)
        return [np.stack([x0 + t * w, ys], axis=1).astype(np.float32)]
    if name == "ring":
        t = np.linspace(0.0, 2.0 * np.pi * rng.uniform(1.0, 1.08), 16) + rng.uniform(0, 1)
        r = 0.5 * min(w, h)
        cx, cy = _at(box, 0.5, 0.5)
        return [np.stack([cx + r * np.cos(t), cy + r * np.sin(t)], axis=1).astype(np.float32)]
    raise KeyError(name)


SHAPES = frozenset(
    {
        "hline", "vline", "slash", "dot", "dots2", "dots2v", "dots3", "dots3v",
        "dots3diag", "tick", "backtick", "ticks2", "caron", "circumflex", "tilde", "ring",
    }
)
