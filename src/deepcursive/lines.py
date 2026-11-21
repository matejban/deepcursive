"""Cut handwritten pages into line segments in reading order.

Generalizes the line-cutting heuristic originally developed for reMarkable
notes so that it works across arbitrary page sizes, coordinate units, and
input formats (:mod:`deepcursive.inkio`). All geometric thresholds can be
passed explicitly via :class:`LineOptions` or are estimated automatically
from the median stroke height of the page/document.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .inkio import Document, InkPage, InkStroke
from .remarkable import PenStroke, group_words


@dataclass
class LineOptions:
    """Parameters controlling line segmentation.

    Any ``None`` field is estimated automatically from the document/page
    median stroke height ``scale`` so the algorithm is invariant to units
    (points, pixels, millimeters, or unitless InkML coordinates).
    """

    #: Horizontal gap between words that starts a new segment (default: ``max_gap_ratio * scale``).
    max_gap: float | None = None
    max_gap_ratio: float = 4.0

    #: Horizontal gap used to group consecutive strokes into words (default: ``word_gap_ratio * all_med_h``).
    word_gap: float | None = None
    word_gap_ratio: float = 0.6

    #: Strokes taller than this are separated as drawings (braces, arrows, boxes).
    #: ``None`` estimates from ``drawing_height_ratio * scale`` (with a floor when in points).
    max_stroke_height: float | None = None
    drawing_height_ratio: float = 6.0
    #: Do not filter out tall strokes when a page has fewer strokes than this
    #: (avoids dropping integral signs or tall brackets in isolated formulas).
    min_strokes_for_drawing_filter: int = 8
    filter_drawings: bool = True

    #: Minimum vertical band height for overlap checks (default: ``0.85 * scale``).
    min_band_height: float | None = None
    min_band_ratio: float = 0.85

    #: Vertical inset fraction removed from top and bottom of a word/segment band.
    band_inset: float = 0.2

    #: Small-mark height threshold and vertical tolerance around a neighboring segment.
    small_mark_height: float | None = None
    small_mark_margin: float | None = None
    small_mark_margin_ratio: float = 0.28

    #: Vertical quantization bucket for reading-order sorting (default: ``row_bucket_ratio * scale``).
    row_bucket: float | None = None
    row_bucket_ratio: float = 1.7

    #: Minimum stroke width when filtering strokes (``None`` keeps all ``is_ink()`` strokes).
    min_width: float | None = None


@dataclass
class Line:
    """One handwritten line segment cut from a page."""

    id: str
    page: int  # 1-based page number
    index: int  # 1-based line number on the page
    bbox: tuple[float, float, float, float]
    strokes: list[np.ndarray]  # list of (N, 2) float64 arrays
    source: str = ""
    format: str = ""
    unit: str = "pt"
    annotations: dict[str, str] = field(default_factory=dict)
    #: Optional transcription (filled from ``--transcriptions``; empty when unknown).
    text: str = ""

    @property
    def num_strokes(self) -> int:
        return len(self.strokes)

    @property
    def num_points(self) -> int:
        return int(sum(len(s) for s in self.strokes))

    def to_record(self, *, precision: int = 2) -> dict[str, Any]:
        rec: dict[str, Any] = {
            "id": self.id,
            "source": self.source,
            "format": self.format,
            "page": self.page,
            "index": self.index,
            "unit": self.unit,
            "bbox": [round(float(v), precision) for v in self.bbox],
            "strokes": [np.round(p, precision).tolist() for p in self.strokes],
        }
        if self.text:
            rec["text"] = self.text
        if self.annotations:
            rec["annotations"] = dict(self.annotations)
        return rec

    @classmethod
    def from_record(cls, rec: dict[str, Any]) -> Line:
        return cls(
            id=str(rec["id"]),
            page=int(rec["page"]),
            index=int(rec.get("index", rec.get("n", 1))),
            bbox=tuple(float(v) for v in rec["bbox"]),  # type: ignore[arg-type]
            strokes=[np.asarray(s, dtype=np.float64) for s in rec["strokes"]],
            source=str(rec.get("source", "")),
            format=str(rec.get("format", "")),
            unit=str(rec.get("unit", "pt")),
            annotations=dict(rec.get("annotations", {})),
            text=str(rec.get("text", "")),
        )


@dataclass
class PageLines:
    """Segmentation output for one page, including separated drawing strokes."""

    page: int  # 1-based
    lines: list[Line]
    drawings: list[np.ndarray] = field(default_factory=list)
    scale: float = 0.0


def _bbox(pts_list: Sequence[np.ndarray]) -> tuple[float, float, float, float]:
    allp = np.concatenate(pts_list, axis=0)
    (x0, y0), (x1, y1) = allp.min(axis=0), allp.max(axis=0)
    return float(x0), float(y0), float(x1), float(y1)


def _stroke_points(strokes: Sequence[PenStroke | InkStroke | np.ndarray], min_width: float | None = None) -> list[np.ndarray]:
    out: list[np.ndarray] = []
    for s in strokes:
        if isinstance(s, PenStroke):
            if not s.is_ink():
                continue
            if min_width is not None and s.width < min_width - 1e-9:
                continue
            pts = np.asarray(s.points, dtype=np.float64)
        else:
            pts = np.asarray(s, dtype=np.float64)
        if pts.ndim == 2 and pts.shape[1] == 2 and len(pts) > 0:
            out.append(pts)
    return out


def estimate_stroke_scale(pts_list: Sequence[np.ndarray], *, fallback: float | None = None) -> float:
    """Estimate typical character stroke height from a sequence of strokes.

    Filters out tiny dots/dashes (below 15% of the non-zero median height) so
    punctuation does not skew the scale downward. The result is in the units
    of the input coordinates; ``fallback`` is only used when no stroke has any
    extent at all (default ``1.0``, i.e. unit-less).
    """
    if fallback is None:
        fallback = 1.0
    if not pts_list:
        return fallback
    hs = np.array([float(np.ptp(p[:, 1])) for p in pts_list], dtype=np.float64)
    pos = hs[hs > 1e-6]
    if len(pos) == 0:
        # Horizontal-only strokes (e.g. pure dashes): fall back to stroke width.
        ws = np.array([float(np.ptp(p[:, 0])) for p in pts_list], dtype=np.float64)
        wpos = ws[ws > 1e-6]
        return float(np.median(wpos)) if len(wpos) else fallback
    raw_med = float(np.median(pos))
    significant = pos[pos > 0.15 * raw_med]
    return float(np.median(significant)) if len(significant) else raw_med


def cut_page_lines(
    page: InkPage | Sequence[PenStroke | np.ndarray],
    *,
    options: LineOptions | None = None,
    page_number: int | None = None,
    source: str = "",
    fmt: str = "",
    doc_scale: float | None = None,
) -> PageLines:
    """Cut a single page of strokes into :class:`Line` segments in reading order."""
    opts = options or LineOptions()
    if isinstance(page, InkPage):
        pno = page_number if page_number is not None else page.index + 1
        allpts = _stroke_points(page.strokes, min_width=opts.min_width)
        unit = page.unit
        page_ann = dict(page.annotations)
    else:
        pno = page_number if page_number is not None else 1
        allpts = _stroke_points(page, min_width=opts.min_width)
        unit = "pt"
        page_ann = {}

    if not allpts:
        return PageLines(page=pno, lines=[], drawings=[], scale=doc_scale or 0.0)

    # Estimate scale from this page for drawing separation, and use document-wide
    # scale (when available) for line geometry so sparse or heading-heavy pages
    # keep consistent gaps and row buckets.
    page_scale = estimate_stroke_scale(allpts, fallback=doc_scale)
    draw_scale = page_scale if (len(allpts) >= opts.min_strokes_for_drawing_filter or doc_scale is None) else doc_scale
    scale = doc_scale if doc_scale is not None else page_scale

    # Separate tall drawing strokes (braces, arrows, boxes) from writing.
    hs = np.array([float(np.ptp(p[:, 1])) for p in allpts], dtype=np.float64)
    draw_set: set[int] = set()
    if opts.filter_drawings and len(allpts) >= opts.min_strokes_for_drawing_filter:
        if opts.max_stroke_height is not None:
            tall_thresh = opts.max_stroke_height
        else:
            # Estimated from the handwriting itself (median letter height), never from the
            # page size, so it also works for raw / offset InkML coordinates.
            tall_thresh = opts.drawing_height_ratio * draw_scale
        draw_set = {i for i, h in enumerate(hs) if h > tall_thresh}

    drawings = [allpts[i] for i in range(len(allpts)) if i in draw_set]
    pts = [allpts[i] for i in range(len(allpts)) if i not in draw_set]
    if not pts:
        return PageLines(page=pno, lines=[], drawings=drawings, scale=scale)

    # Scale-adaptive word gap (no absolute floor: the unit may be points, pixels or raw device units).
    if opts.word_gap is not None:
        wgap = opts.word_gap
    else:
        text_hs = sorted(float(np.ptp(p[:, 1])) for p in pts)
        all_med_h = text_hs[len(text_hs) // 2]
        base_h = all_med_h if all_med_h > 1e-6 else scale
        wgap = max(1e-6, opts.word_gap_ratio * base_h)

    words = group_words(pts, gap=wgap)
    wboxes = [_bbox([pts[i] for i in w]) for w in words]

    jump = opts.max_gap if opts.max_gap is not None else opts.max_gap_ratio * scale
    min_band = opts.min_band_height if opts.min_band_height is not None else opts.min_band_ratio * scale
    small_h = opts.small_mark_height if opts.small_mark_height is not None else min_band
    small_margin = opts.small_mark_margin if opts.small_mark_margin is not None else opts.small_mark_margin_ratio * scale
    row_bucket = opts.row_bucket if opts.row_bucket is not None else opts.row_bucket_ratio * scale
    row_bucket = max(row_bucket, 1e-6)

    def band(b: tuple[float, float, float, float]) -> tuple[float, float]:
        h = max(b[3] - b[1], min_band)
        return b[1] + opts.band_inset * h, b[3] - opts.band_inset * h

    def joinable(b: tuple[float, float, float, float], c: tuple[float, float, float, float]) -> bool:
        (b0, b1), (c0, c1) = band(b), band(c)
        bh, ch = b[3] - b[1], c[3] - c[1]
        small = min(bh, ch) < small_h
        cy = 0.5 * (c[1] + c[3]) if ch < bh else 0.5 * (b[1] + b[3])
        big_b = b if bh >= ch else c
        overlap = (min(b1, c1) - max(b0, c0) > 0.0) or (
            small and (big_b[1] - small_margin <= cy <= big_b[3] + small_margin)
        )
        gap = max(c[0] - b[2], b[0] - c[2])
        return overlap and gap <= jump

    def seg_box(seg: Sequence[int]) -> tuple[float, float, float, float]:
        x0 = min(wboxes[j][0] for j in seg)
        y0 = min(wboxes[j][1] for j in seg)
        x1 = max(wboxes[j][2] for j in seg)
        y1 = max(wboxes[j][3] for j in seg)
        return x0, y0, x1, y1

    # 1) Group consecutive words in writing order.
    segs: list[list[int]] = []
    seg_boxes: list[tuple[float, float, float, float]] = []
    for wi, b in enumerate(wboxes):
        if segs and joinable(seg_boxes[-1], b):
            segs[-1].append(wi)
            sb = seg_boxes[-1]
            seg_boxes[-1] = (min(sb[0], b[0]), min(sb[1], b[1]), max(sb[2], b[2]), max(sb[3], b[3]))
        else:
            segs.append([wi])
            seg_boxes.append(b)

    # 2) Merge non-consecutive segments that lie on the same line within jump.
    merged = True
    while merged:
        merged = False
        for x in range(len(segs)):
            bx = seg_boxes[x]
            for y in range(x + 1, len(segs)):
                by = seg_boxes[y]
                if joinable(bx, by):
                    segs[x] = sorted(segs[x] + segs[y], key=lambda j: wboxes[j][0])
                    seg_boxes[x] = (min(bx[0], by[0]), min(bx[1], by[1]), max(bx[2], by[2]), max(bx[3], by[3]))
                    del segs[y]
                    del seg_boxes[y]
                    merged = True
                    break
            if merged:
                break

    # 3) Reading order: top-to-bottom by vertical band, then left-to-right.
    order = sorted(
        range(len(segs)),
        key=lambda k: (round(seg_boxes[k][3] / row_bucket), wboxes[segs[k][0]][0]),
    )

    # Line IDs embed the source file stem (``<stem>:pNN-NNN``) so they stay unique across files.
    id_prefix = f"{Path(source).stem}:" if source else ""
    lines: list[Line] = []
    for si, k in enumerate(order, 1):
        seg = segs[k]
        sp = [pts[i] for j in seg for i in words[j]]
        b = seg_boxes[k]
        lines.append(
            Line(
                id=f"{id_prefix}p{pno:02d}-{si:03d}",
                page=pno,
                index=si,
                bbox=b,
                strokes=sp,
                source=source,
                format=fmt,
                unit=unit,
                annotations=dict(page_ann),
            )
        )
    return PageLines(page=pno, lines=lines, drawings=drawings, scale=scale)


def parse_page_range(spec: str | None, total_pages: int) -> list[int]:
    """Parse a 1-based page specification like ``"1-5"`` or ``"1,3,5-8"`` into 0-based indices."""
    if spec is None or spec.strip() == "":
        return list(range(total_pages))
    if total_pages <= 0:
        return []
    indices: list[int] = []
    seen: set[int] = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            pieces = part.split("-", 1)
            try:
                lo = int(pieces[0]) if pieces[0].strip() else 1
                hi = int(pieces[1]) if pieces[1].strip() else total_pages
            except ValueError:
                raise ValueError(f"invalid page range {part!r}") from None
            if lo < 1 or hi < lo:
                raise ValueError(f"invalid page range {part!r}")
            for p in range(lo, min(hi, total_pages) + 1):
                if p - 1 not in seen:
                    seen.add(p - 1)
                    indices.append(p - 1)
        else:
            try:
                p = int(part)
            except ValueError:
                raise ValueError(f"invalid page number {part!r}") from None
            if p < 1:
                raise ValueError(f"page number must be >= 1, got {p}")
            if p <= total_pages and p - 1 not in seen:
                seen.add(p - 1)
                indices.append(p - 1)
    return indices


def cut_lines(
    document: Document,
    *,
    options: LineOptions | None = None,
    pages: Sequence[int] | str | None = None,
    return_pages: bool = False,
) -> list[Line] | list[PageLines]:
    """Cut all (or selected) pages of a :class:`Document` into :class:`Line` segments.

    ``pages`` may be ``None`` (all pages), a 1-based page-range string like
    ``"1-5,8"``, or a sequence of 0-based page indices.
    """
    opts = options or LineOptions()
    if isinstance(pages, str):
        selected_idx = parse_page_range(pages, len(document.pages))
    elif pages is None:
        selected_idx = list(range(len(document.pages)))
    else:
        selected_idx = [i for i in pages if 0 <= i < len(document.pages)]

    # Document-wide median scale for sparse pages (only if document shares one unit).
    all_doc_pts = [
        p
        for idx in selected_idx
        for p in _stroke_points(document.pages[idx].strokes, min_width=opts.min_width)
    ]
    doc_scale = estimate_stroke_scale(all_doc_pts) if all_doc_pts else None

    page_results: list[PageLines] = []
    all_lines: list[Line] = []
    for idx in selected_idx:
        pg = document.pages[idx]
        res = cut_page_lines(
            pg,
            options=opts,
            page_number=pg.index + 1,
            source=document.source,
            fmt=document.format,
            doc_scale=doc_scale,
        )
        page_results.append(res)
        all_lines.extend(res.lines)

    return page_results if return_pages else all_lines


def write_lines_jsonl(path: str | Path, lines: Sequence[Line], *, append: bool = False, precision: int = 2) -> None:
    """Write :class:`Line` records to a JSON Lines file."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    mode = "a" if append else "w"
    with out.open(mode, encoding="utf-8") as f:
        for line in lines:
            f.write(json.dumps(line.to_record(precision=precision), ensure_ascii=False) + "\n")


def read_lines_jsonl(path: str | Path) -> list[Line]:
    """Read :class:`Line` records back from a JSON Lines file."""
    lines: list[Line] = []
    with Path(path).open(encoding="utf-8") as f:
        for raw in f:
            raw = raw.strip()
            if not raw:
                continue
            lines.append(Line.from_record(json.loads(raw)))
    return lines


def load_transcriptions(path: str | Path) -> dict[str, str]:
    """Load a ``line id -> text`` mapping from JSON or JSONL.

    Accepted shapes: ``{"lines": {"p01-001": "text", ...}, "skip": [...]}``, a flat
    ``{"p01-001": "text"}`` dict, or ``.jsonl`` with ``{"id": ..., "text": ...}`` per row
    (this is also the shape of ``lines.jsonl`` itself). A top-level ``"source"`` /
    ``"document"`` string prefixes unprefixed keys with ``<stem of source>:``.
    """
    p = Path(path)
    if p.suffix.lower() == ".jsonl":
        out: dict[str, str] = {}
        with p.open(encoding="utf-8") as fh:
            for raw in fh:
                raw = raw.strip()
                if not raw:
                    continue
                obj = json.loads(raw)
                if isinstance(obj, dict) and "id" in obj and obj.get("text"):
                    out[str(obj["id"])] = str(obj["text"])
        return out
    data = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"unsupported transcription file format in {p}")
    doc_src = data.get("source") or data.get("document")
    prefix = f"{Path(str(doc_src)).stem}:" if isinstance(doc_src, str) and doc_src.strip() else ""
    raw_map = data["lines"] if isinstance(data.get("lines"), dict) else data
    result: dict[str, str] = {}
    for k, v in raw_map.items():
        if not isinstance(v, str) or k in ("source", "document"):
            continue
        ks = str(k)
        result[f"{prefix}{ks}" if prefix and ":" not in ks else ks] = v
    return result


def apply_transcriptions(
    lines: Sequence[Line],
    mapping: dict[str, str],
    *,
    allow_unprefixed: bool = False,
) -> int:
    """Set ``Line.text`` from ``mapping`` (keyed by line id); return the number of lines matched.

    A line ``<stem>:pNN-NNN`` is matched by its full id; with ``allow_unprefixed=True``
    (use only when all lines come from one document) also by the bare ``pNN-NNN``.
    Lines that already have text are left unchanged.
    """
    n = 0
    for ln in lines:
        if ln.text:
            continue
        text = mapping.get(ln.id)
        if text is None and allow_unprefixed and ":" in ln.id:
            text = mapping.get(ln.id.split(":", 1)[1])
        if text is not None:
            ln.text = text
            n += 1
    return n


__all__ = [
    "Line",
    "LineOptions",
    "PageLines",
    "apply_transcriptions",
    "cut_lines",
    "cut_page_lines",
    "estimate_stroke_scale",
    "load_transcriptions",
    "parse_page_range",
    "read_lines_jsonl",
    "write_lines_jsonl",
]
