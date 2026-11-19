"""Minimal vector PDF writer: pages of pen strokes, nothing else.

The output mimics a reMarkable export: every stroke is a stroked path with a
constant width and round caps and joins. There are no fonts, no images and no
metadata that changes between runs, so the same strokes always give the same
bytes.

Page coordinates are in points with the origin at the **top-left** corner and
``y`` growing downwards; the writer flips them for PDF.
"""

from __future__ import annotations

import zlib
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .ink import Stroke

#: reMarkable page in points (1404 x 1872 px).
PAGE_WIDTH = 445.0
PAGE_HEIGHT = 594.0
#: Pen width of a reMarkable export, in points.
STROKE_WIDTH = 1.27
#: Pitch of the squared-paper template (52 px), in points.
GRID_PITCH = 16.49


@dataclass
class Page:
    """Strokes of one page, in points, origin top-left, ``y`` down."""

    strokes: list[Stroke] = field(default_factory=list)


def _num(value: float) -> str:
    text = f"{value:.2f}".rstrip("0").rstrip(".")
    return "0" if text in ("-0", "") else text


def _thin(stroke: np.ndarray, min_dist: float) -> np.ndarray:
    """Drop points closer than ``min_dist`` to the previously kept one."""
    if len(stroke) < 3:
        return stroke
    keep = [0]
    last = stroke[0]
    for i in range(1, len(stroke) - 1):
        d = stroke[i] - last
        if d[0] * d[0] + d[1] * d[1] >= min_dist * min_dist:
            keep.append(i)
            last = stroke[i]
    keep.append(len(stroke) - 1)
    return stroke[keep]


def stroke_ops(strokes: Sequence[Stroke], page_height: float, min_dist: float = 0.12) -> str:
    """PDF path operators (``m``/``l``/``S``) for a list of strokes."""
    out: list[str] = []
    for stroke in strokes:
        pts = np.asarray(stroke, dtype=np.float64)
        if pts.ndim != 2 or len(pts) == 0:
            continue
        pts = _thin(pts, min_dist)
        x, y = pts[0]
        out.append(f"{_num(x)} {_num(page_height - y)} m")
        if len(pts) == 1:
            # A zero-length segment with round caps renders as a dot.
            out.append(f"{_num(x)} {_num(page_height - y)} l")
        for x, y in pts[1:]:
            out.append(f"{_num(x)} {_num(page_height - y)} l")
        out.append("S")
    return "\n".join(out)


def grid_ops(width: float, height: float, pitch: float) -> str:
    """Faint squared-paper grid (thin gray lines), like the tablet template."""
    out = ["q", "0.3 w", "0.78 G", "0 J"]
    n_x = int(width / pitch)
    n_y = int(height / pitch)
    for i in range(1, n_x + 1):
        x = _num(i * pitch)
        out.append(f"{x} 0 m {x} {_num(height)} l S")
    for i in range(1, n_y + 1):
        y = _num(height - i * pitch)
        out.append(f"0 {y} m {_num(width)} {y} l S")
    out.append("Q")
    return "\n".join(out)


def render_pdf(
    pages: Sequence[Page],
    *,
    width: float = PAGE_WIDTH,
    height: float = PAGE_HEIGHT,
    stroke_width: float = STROKE_WIDTH,
    grid: float | None = None,
) -> bytes:
    """Serialize pages to PDF bytes. ``grid`` is a grid pitch or ``None``."""
    if not pages:
        pages = [Page()]
    objects: list[bytes] = []  # object i+1 at index i

    def add(body: bytes) -> int:
        objects.append(body)
        return len(objects)

    catalog = add(b"")  # filled in below
    pages_id = add(b"")
    media_box = f"[0 0 {_num(width)} {_num(height)}]"
    kids = []
    for page in pages:
        parts = []
        if grid:
            parts.append(grid_ops(width, height, grid))
        parts.append(f"1 J 1 j {_num(stroke_width)} w 0 G")
        parts.append(stroke_ops(page.strokes, height))
        raw = ("\n".join(parts) + "\n").encode("ascii")
        data = zlib.compress(raw, 9)
        content = add(
            b"<< /Length %d /Filter /FlateDecode >>\nstream\n" % len(data) + data + b"\nendstream"
        )
        page_id = add(
            (
                f"<< /Type /Page /Parent {pages_id} 0 R /MediaBox {media_box} "
                f"/Resources << >> /Contents {content} 0 R >>"
            ).encode("ascii")
        )
        kids.append(page_id)
    objects[catalog - 1] = f"<< /Type /Catalog /Pages {pages_id} 0 R >>".encode("ascii")
    objects[pages_id - 1] = (
        f"<< /Type /Pages /Kids [{' '.join(f'{k} 0 R' for k in kids)}] /Count {len(kids)} >>"
    ).encode("ascii")
    info = add(b"<< /Producer (DeepCursive) >>")

    out = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets = []
    for i, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += b"%d 0 obj\n" % i + body + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 %d\n" % (len(objects) + 1)
    out += b"0000000000 65535 f \n"
    for offset in offsets:
        out += b"%010d 00000 n \n" % offset
    out += (
        f"trailer\n<< /Size {len(objects) + 1} /Root {catalog} 0 R /Info {info} 0 R >>\n"
        f"startxref\n{xref}\n%%EOF\n"
    ).encode("ascii")
    return bytes(out)


def write_pdf(path: str | Path, pages: Sequence[Page], **kwargs) -> None:
    """Write pages of strokes to a PDF file (see :func:`render_pdf`)."""
    Path(path).write_bytes(render_pdf(pages, **kwargs))
