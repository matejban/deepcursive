"""Segment handwritten lecture notes into chunks of formula, text and diagram.

Input are the pen strokes of one page of a reMarkable export
(:func:`deepcursive.remarkable.extract_strokes`), in writing order, in
points with ``y`` down. The writer of the notes this was made for writes
formulas with separate strokes per symbol and ordinary text in connected
cursive, and draws diagrams (boxes, arrows across the page) in between.

The segmentation is deliberately simple and conservative:

1. :func:`estimate_unit` finds the typical symbol height ``u`` of the page.
2. :func:`chunk_strokes` cuts the stroke sequence (writing order) into
   *chunks*: a stroke continues the current chunk when it is written close to
   it (a formula, a phrase of text). Long strokes (arrows, frames, curves of
   a plot) start a chunk of their own.
3. :func:`classify_chunk` labels a chunk ``text`` (cursive: few, long
   strokes), ``formula`` (many short, separate strokes), ``diagram`` (long
   strokes, frames) or ``dot`` (stray specks).
4. :func:`group_lines` puts chunks that share a writing line together, left
   to right.

Nothing here guesses: whatever is unclear is ``diagram`` (excluded) or is
left for the formula recognizer and the stroke-to-symbol alignment
(:mod:`deepcursive.symbol_mining`) to reject.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from .remarkable import PenStroke

#: Chunk kinds.
TEXT = "text"
FORMULA = "formula"
DIAGRAM = "diagram"
DOT = "dot"


def _pts(s) -> np.ndarray:
    return s.points if isinstance(s, PenStroke) else np.asarray(s, dtype=np.float64)


def stroke_boxes(strokes: Sequence) -> np.ndarray:
    """``(N, 4)`` boxes ``x0, y0, x1, y1`` of strokes."""
    out = np.zeros((len(strokes), 4))
    for i, s in enumerate(strokes):
        p = _pts(s)
        out[i, :2] = p.min(axis=0)
        out[i, 2:] = p.max(axis=0)
    return out


def stroke_lengths(strokes: Sequence) -> np.ndarray:
    out = np.zeros(len(strokes))
    for i, s in enumerate(strokes):
        p = _pts(s)
        if len(p) > 1:
            out[i] = float(np.hypot(*np.diff(p, axis=0).T).sum())
    return out


def estimate_unit(strokes: Sequence, default: float = 8.0) -> float:
    """Typical height of a written symbol on the page (points).

    The median height of the strokes that are not specks (dots, accents) and
    not flat (dashes, bars), which is close to the x-height of the cursive
    and the height of small formula symbols.
    """
    if not len(strokes):
        return default
    b = stroke_boxes(strokes)
    h = b[:, 3] - b[:, 1]
    w = b[:, 2] - b[:, 0]
    ext = np.maximum(h, w)
    keep = (ext > 2.0) & (h > 0.35 * ext)
    if keep.sum() < 5:
        return default
    return float(np.clip(np.median(h[keep]), 3.0, 40.0))


@dataclass
class Chunk:
    """Consecutive strokes (writing order) written as one piece."""

    page: int
    strokes: list[int]  # indices into the page's strokes
    bbox: tuple[float, float, float, float]
    kind: str = ""
    features: dict = field(default_factory=dict)

    @property
    def width(self) -> float:
        return self.bbox[2] - self.bbox[0]

    @property
    def height(self) -> float:
        return self.bbox[3] - self.bbox[1]


def _union(a, b):
    return (min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3]))


def is_long(box, length: float, unit: float) -> bool:
    """A diagram stroke: taller than any symbol (frame, axis, plot curve), or
    long and nearly straight (arrow, connecting line, long bar).

    A cursive word is often one long stroke too, but it goes up and down all
    the time: its length is several times its extent.
    """
    w, h = box[2] - box[0], box[3] - box[1]
    ext = max(w, h)
    if h > 4.5 * unit:
        return True
    return ext > 5.0 * unit and length < 1.7 * ext


def is_flat(box, unit: float) -> bool:
    w, h = box[2] - box[0], box[3] - box[1]
    return h < 0.3 * unit and w > 2.5 * max(h, 0.2)


def is_radical_stroke(box, length: float, unit: float, points: np.ndarray | None = None) -> bool:
    """A wide one-stroke square-root sign (left hook + top overline of formula width)."""
    w, h = box[2] - box[0], box[3] - box[1]
    if not (w <= 12.0 * unit and 0.3 * unit <= h <= 2.5 * unit and w >= 2.0 * h):
        return False
    if length < w + 0.6 * h:
        return False
    if points is None:
        return True
    p = _pts(points)
    if len(p) < 3:
        return False
    left = p[p[:, 0] <= box[0] + 0.35 * w]
    right = p[p[:, 0] >= box[0] + 0.35 * w]
    if not len(left) or not len(right):
        return False
    # Left hook drops near the bottom of the box; right overline runs along the top.
    return bool(left[:, 1].max() >= box[1] + 0.65 * h and right[:, 1].max() <= box[1] + 0.4 * h)


def is_diagram_stroke(box, length: float, unit: float, points: np.ndarray | None = None) -> bool:
    """:func:`is_long`, except a flat fraction bar or a wide radical of formula width."""
    if not is_long(box, length, unit):
        return False
    if is_flat(box, unit) and box[2] - box[0] <= 12.0 * unit:
        return False
    return not is_radical_stroke(box, length, unit, points)


def chunk_strokes(
    strokes: Sequence,
    *,
    unit: float | None = None,
    page: int = 0,
    max_dx: float = 1.8,
    max_dy: float = 0.9,
    recent_strokes: int = 3,
) -> list[Chunk]:
    """Cut strokes (writing order) into chunks by proximity.

    A stroke joins the current chunk when the horizontal gap to the box of
    the chunk's last ``recent_strokes`` strokes is at most ``max_dx * unit``
    and the vertical gap at most ``max_dy * unit``; a long stroke (:func:`is_long`) that is not a flat
    bar ends the chunk and forms its own (a diagram element).
    """
    if unit is None:
        unit = estimate_unit(strokes)
    boxes = stroke_boxes(strokes)
    lengths = stroke_lengths(strokes)
    chunks: list[Chunk] = []
    cur: Chunk | None = None
    cur_long = False
    for i in range(len(strokes)):
        box = tuple(float(v) for v in boxes[i])
        long_ = is_diagram_stroke(box, lengths[i], unit, strokes[i])
        if cur is not None and not long_ and not cur_long:
            # Near the last few strokes written, not just the chunk: a new
            # line that starts back at the margin is below the chunk's box
            # but far from where the pen just was.
            recent = boxes[cur.strokes[-recent_strokes:]]
            x0, y0 = recent[:, 0].min(), recent[:, 1].min()
            x1, y1 = recent[:, 2].max(), recent[:, 3].max()
            dx = max(0.0, box[0] - x1, x0 - box[2])
            dy = max(0.0, box[1] - y1, y0 - box[3])
            # A carriage return: the pen goes down a line and back to the left.
            prev = np.asarray(_pts(strokes[cur.strokes[-1]]))
            start = np.asarray(_pts(strokes[i]))[0]
            new_line = (0.5 * (box[1] + box[3]) - 0.5 * (y0 + y1) > 1.3 * unit
                        and start[0] < prev[-1, 0] - 3.0 * unit)
            if dx <= max_dx * unit and dy <= max_dy * unit and not new_line:
                cur.strokes.append(i)
                cur.bbox = _union(cur.bbox, box)
                continue
        if cur is not None and cur_long and not long_:
            # An arrow head (or a tick) drawn at the end of a diagram stroke.
            last = np.asarray(_pts(strokes[cur.strokes[-1]]))
            ends = np.stack([last[0], last[-1]])
            near = (ends[:, 0] >= box[0] - 0.6 * unit) & (ends[:, 0] <= box[2] + 0.6 * unit) & \
                   (ends[:, 1] >= box[1] - 0.6 * unit) & (ends[:, 1] <= box[3] + 0.6 * unit)
            if near.any() and max(box[2] - box[0], box[3] - box[1]) < 1.5 * unit:
                cur.strokes.append(i)
                cur.bbox = _union(cur.bbox, box)
                continue
        cur = Chunk(page, [i], box)
        cur_long = long_
        chunks.append(cur)
    return chunks


def chunk_features(chunk: Chunk, strokes: Sequence, unit: float) -> dict:
    idx = chunk.strokes
    sub = [strokes[i] for i in idx]
    boxes = stroke_boxes(sub)
    lengths = stroke_lengths(sub)
    ext = np.maximum(boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1])
    real = ext > 0.25 * unit  # not dots
    total = float(lengths.sum()) + 1e-9
    long_ink = float(lengths[lengths > 3.5 * unit].sum())
    n_real = int(real.sum())
    width_u = max(chunk.width / unit, 0.5)
    # Strokes that are long relative to their own box: wiggly cursive.
    diag = np.hypot(boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1]) + 1e-9
    wiggle = float(np.median(lengths[real] / diag[real])) if n_real else 0.0
    n_long = int(sum(is_diagram_stroke(tuple(b), l, unit, s) for b, l, s in zip(boxes, lengths, sub)))
    return {
        "strokes": len(idx),
        "real_strokes": n_real,
        "width_u": round(width_u, 3),
        "height_u": round(chunk.height / unit, 3),
        "long_ink": round(long_ink / total, 3),
        "strokes_per_u": round(n_real / width_u, 3),
        "ink_per_stroke_u": round(total / max(n_real, 1) / unit, 3),
        "wiggle": round(wiggle, 3),
        "long_strokes": n_long,
    }


def classify_chunk(features: dict) -> str:
    """``text`` / ``formula`` / ``diagram`` / ``dot`` from :func:`chunk_features`."""
    f = features
    if f["real_strokes"] == 0:
        return DOT
    if f["long_strokes"] > 0:
        return DIAGRAM
    if f["height_u"] > 6.0:
        return DIAGRAM
    # Cursive: most ink in long connected strokes, few strokes per width.
    if f["long_ink"] >= 0.45 and f["strokes_per_u"] < 1.0 and f["ink_per_stroke_u"] >= 3.0:
        return TEXT
    return FORMULA


def segment_page(strokes: Sequence, *, page: int = 0, unit: float | None = None) -> tuple[list[Chunk], float]:
    """Chunks of one page, classified. Returns ``(chunks, unit)``."""
    if unit is None:
        unit = estimate_unit(strokes)
    chunks = chunk_strokes(strokes, unit=unit, page=page)
    for c in chunks:
        c.features = chunk_features(c, strokes, unit)
        c.kind = classify_chunk(c.features)
    return chunks, unit


@dataclass
class Line:
    """Chunks on one writing line, left to right."""

    page: int
    chunks: list[Chunk]

    @property
    def bbox(self) -> tuple[float, float, float, float]:
        b = self.chunks[0].bbox
        for c in self.chunks[1:]:
            b = _union(b, c.bbox)
        return b


def group_lines(chunks: Sequence[Chunk], unit: float) -> list[Line]:
    """Put chunks whose vertical extents overlap enough on one line.

    Two chunks share a line when their vertical overlap is at least half of
    the smaller one's height (ignoring ``0.15 * unit`` of each edge) and they
    do not overlap horizontally. Diagrams and dots never join a line.
    """
    items = [c for c in chunks if c.kind in (TEXT, FORMULA)]
    items.sort(key=lambda c: (0.5 * (c.bbox[1] + c.bbox[3]), c.bbox[0]))
    lines: list[list[Chunk]] = []
    for c in items:
        y0, y1 = c.bbox[1] + 0.15 * unit, c.bbox[3] - 0.15 * unit
        best = None
        for li, line in enumerate(lines):
            ly0 = min(x.bbox[1] for x in line) + 0.15 * unit
            ly1 = max(x.bbox[3] for x in line) - 0.15 * unit
            ov = min(y1, ly1) - max(y0, ly0)
            need = 0.5 * max(min(y1 - y0, ly1 - ly0), 0.2 * unit)
            if ov < need:
                continue
            clash = any(min(c.bbox[2], x.bbox[2]) - max(c.bbox[0], x.bbox[0]) > 0.3 * unit for x in line)
            if clash:
                continue
            if best is None or ov > best[0]:
                best = (ov, li)
        if best is None:
            lines.append([c])
        else:
            lines[best[1]].append(c)
    out = [Line(line[0].page, sorted(line, key=lambda c: c.bbox[0])) for line in lines]
    out.sort(key=lambda ln: (ln.bbox[1], ln.bbox[0]))
    return out


# ==========================================================================
# Text lines (training data for a cursive model)
# ==========================================================================

LINES_FORMAT = "deepcursive-text-lines"


def baseline_fit(strokes: Sequence, unit: float) -> tuple[float, float, float]:
    """``(y_at_x0, slope, core_height)`` of a written line (``y`` down).

    The baseline is a straight line through the lower edge of the writing's
    body, sampled in ``unit``-wide columns; descenders (``g j p y``) and
    ascenders are ignored as outliers of the lower and upper edges.
    """
    pts = np.concatenate([_pts(s) for s in strokes], axis=0)
    x0 = float(pts[:, 0].min())
    edges = np.arange(x0, float(pts[:, 0].max()) + unit, unit)
    xs, lows, highs = [], [], []
    for a in edges:
        col = pts[(pts[:, 0] >= a) & (pts[:, 0] < a + unit), 1]
        if len(col) < 3:
            continue
        xs.append(a + 0.5 * unit)
        lows.append(float(np.percentile(col, 85)))
        highs.append(float(np.percentile(col, 15)))
    if len(xs) < 2:
        y0, y1 = float(pts[:, 1].min()), float(pts[:, 1].max())
        return y1, 0.0, max(y1 - y0, 1e-3)
    xs, lows, highs = np.asarray(xs), np.asarray(lows), np.asarray(highs)
    keep = np.abs(lows - np.median(lows)) <= 0.45 * unit
    if keep.sum() < 2:
        keep[:] = True
    k, b = np.polyfit(xs[keep] - x0, lows[keep], 1) if np.ptp(xs[keep]) > 0 else (0.0, float(np.median(lows)))
    k = float(np.clip(k, -0.25, 0.25))
    base_at = lambda x: b + k * (x - x0)  # noqa: E731
    tops = base_at(xs) - highs
    core = float(np.median(tops[np.abs(tops - np.median(tops)) <= 0.5 * unit])) if len(tops) else unit
    return float(b), k, max(core, 0.3 * unit)


def normalize_line(strokes: Sequence, unit: float) -> tuple[list[np.ndarray], dict]:
    """Strokes with the baseline on ``y = 0`` (de-skewed), start at ``x = 0``, core height 1."""
    pts = np.concatenate([_pts(s) for s in strokes], axis=0)
    x0 = float(pts[:, 0].min())
    y_base, slope, core = baseline_fit(strokes, unit)
    out = []
    for s in strokes:
        p = np.asarray(_pts(s), dtype=np.float64)
        q = np.empty_like(p)
        q[:, 0] = (p[:, 0] - x0) / core
        q[:, 1] = (p[:, 1] - (y_base + slope * (p[:, 0] - x0))) / core
        out.append(q)
    return out, {"x0": round(x0, 3), "baseline_y": round(y_base, 3), "slope": round(slope, 5),
                 "core_height_pt": round(core, 3)}


def text_line_records(page_strokes: dict[int, Sequence], segments: Sequence[dict]) -> list[dict]:
    """One record per written line that contains cursive text.

    ``segments`` are the chunk records of ``mine_notes.py`` (``page`` 1-based,
    ``chunk``, ``kind``, ``strokes``, ``bbox``, ``unit``). Formula chunks on a
    text line stay in the record, marked per stroke (``kinds``) and in the
    flags; diagrams are never part of a line.
    """
    by_page: dict[int, list[dict]] = {}
    for r in segments:
        by_page.setdefault(r["page"], []).append(r)
    out = []
    for page in sorted(by_page):
        recs = by_page[page]
        strokes = page_strokes[page - 1]
        unit = float(recs[0]["unit"]) if recs else 8.0
        chunks = []
        for r in recs:
            c = Chunk(page, list(r["strokes"]), tuple(r["bbox"]), r["kind"], r.get("features", {}))
            chunks.append(c)
        n_line = 0
        for line in group_lines(chunks, unit):
            text = [c for c in line.chunks if c.kind == TEXT]
            if not text:
                continue
            text_w = sum(c.width for c in text)
            all_w = sum(c.width for c in line.chunks)
            idx = sorted(i for c in line.chunks for i in c.strokes)
            kind_of = {i: c.kind for c in line.chunks for i in c.strokes}
            sts = [np.asarray(strokes[i], dtype=np.float64) for i in idx]
            norm, tf = normalize_line(sts, unit)
            flags = []
            if any(c.kind == FORMULA for c in line.chunks):
                flags.append("formula")
            if text_w < 0.6 * all_w:
                flags.append("mostly_not_text")
            if line.bbox[2] - line.bbox[0] < 4 * unit:
                flags.append("short")
            lengths = stroke_lengths(sts)
            boxes = stroke_boxes(sts)
            if any(is_flat(tuple(b), unit) and (b[2] - b[0]) > 3 * unit for b in boxes):
                flags.append("long_bar")  # underline or crossing-out
            n_line += 1
            out.append({
                "id": f"p{page:02d}-l{n_line:02d}",
                "page": page,
                "bbox": [round(v, 2) for v in line.bbox],
                "unit_pt": round(unit, 3),
                "stroke_ids": idx,
                "kinds": [kind_of[i] for i in idx],
                "strokes": [np.round(s, 2).tolist() for s in sts],
                "strokes_norm": [np.round(s, 4).tolist() for s in norm],
                "normalization": tf,
                "flags": flags,
                "clean": not flags,
                "ink_pt": round(float(lengths.sum()), 1),
            })
    return out


def write_text_lines(page_strokes: dict[int, Sequence], segments: Sequence[dict], out_dir,
                     *, image_height: int = 96) -> list[dict]:
    """``lines.jsonl`` and ``<id>.png`` for every text line (see :func:`text_line_records`)."""
    import json
    from pathlib import Path

    from .raster import rasterize

    out_dir = Path(out_dir)
    (out_dir / "img").mkdir(parents=True, exist_ok=True)
    records = text_line_records(page_strokes, segments)
    with (out_dir / "lines.jsonl").open("w", encoding="utf-8") as fh:
        for r in records:
            fh.write(json.dumps({"format": LINES_FORMAT, **r}, ensure_ascii=False) + "\n")
            img = rasterize([np.asarray(s) for s in r["strokes"]], height=image_height, padding=0.08,
                            line_width=1.6)
            img.save(out_dir / "img" / f"{r['id']}.png")
    return records


__all__ = [
    "LINES_FORMAT", "baseline_fit", "normalize_line", "text_line_records", "write_text_lines",
    "Chunk", "Line", "TEXT", "FORMULA", "DIAGRAM", "DOT", "estimate_unit", "chunk_strokes",
    "chunk_features", "classify_chunk", "segment_page", "group_lines", "stroke_boxes",
    "stroke_lengths", "is_long", "is_flat", "is_diagram_stroke",
]
