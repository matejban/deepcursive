"""Pure metric functions for whole-document evaluation.

Metric groups (from ``odluke/2026-11-20-eval-dokumenta.md``):

* Group 1 (Content): ``--strict`` issue counts and table cell preservation.
* Group 2 (Formula readability): placeholder in Phase 1 (not measured).
* Group 3 (Text readability): placeholder in Phase 1 (not measured).
* Group 4 (Layout): ink outside margins, inter-block bbox overlaps (> 1 pt),
  and line baseline deviation from the squared-paper grid.
* Group 5 (Appearance): stroke-only statistics that work identically on
  rendered :class:`~deepcursive.pdf.Page` objects and reMarkable
  :class:`~deepcursive.remarkable.PdfPage` exports.
* Group 6 (Reproducibility & speed): byte-identical PDFs for identical seeds
  and seconds per rendered page.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..document import Issue
from ..layout import LayoutInfo, LayoutOptions, LineBaseline, PlacedBlock
from ..pdf import GRID_PITCH, PAGE_HEIGHT, PAGE_WIDTH, STROKE_WIDTH, Page
from ..remarkable import DEFAULT_MIN_WIDTH, PdfPage, PenStroke
from ..render import RenderResult
from ..symbols import resample

# --------------------------------------------------------------------------
# Group 1: Content
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class ContentMetrics:
    lost: int
    unknown: int
    raw: int
    scaled: int
    placeholder: int
    strict_failures: int
    unsupported_formulas: int
    table_cells_source: int
    table_cells_rendered: int
    table_cells_diff: int
    issue_samples: tuple[str, ...] = ()


def measure_content(
    issues: Sequence[Issue],
    table_cells_source: int,
    table_cells_rendered: int,
    *,
    unsupported_formulas: int = 0,
) -> ContentMetrics:
    """Compute Group 1 content metrics from layout issues and table cell counts."""
    counts = {"lost": 0, "unknown": 0, "raw": 0, "scaled": 0, "placeholder": 0}
    strict_count = 0
    samples: list[str] = []
    for issue in issues:
        if issue.kind in counts:
            counts[issue.kind] += 1
        if issue.kind in Issue.STRICT:
            strict_count += 1
            if len(samples) < 20:
                samples.append(f"page {issue.page or '?'}: {issue.kind}: {issue.reason}")
    return ContentMetrics(
        lost=counts["lost"],
        unknown=counts["unknown"],
        raw=counts["raw"],
        scaled=counts["scaled"],
        placeholder=counts["placeholder"],
        strict_failures=strict_count,
        unsupported_formulas=int(unsupported_formulas),
        table_cells_source=int(table_cells_source),
        table_cells_rendered=int(table_cells_rendered),
        table_cells_diff=abs(int(table_cells_source) - int(table_cells_rendered)),
        issue_samples=tuple(samples),
    )


def content_from_result(result: RenderResult) -> ContentMetrics:
    """Compute Group 1 metrics directly from a :class:`RenderResult`."""
    src_cells = result.layout.table_cells_source if result.layout is not None else 0
    ren_cells = result.layout.table_cells_rendered if result.layout is not None else 0
    return measure_content(
        result.issues,
        src_cells,
        ren_cells,
        unsupported_formulas=len(result.unsupported),
    )


# --------------------------------------------------------------------------
# Groups 2 & 3: Unmeasured placeholders (Phase 2 / 3)
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class UnmeasuredGroup:
    group: int
    key: str
    name: str
    status: str = "not_measured"
    label: str = "nije mjereno"
    note: str = ""


# --------------------------------------------------------------------------
# Group 4: Layout geometry
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class MarginMetrics:
    out_of_margin: int
    left_violations: int
    right_violations: int
    top_violations: int
    bottom_violations: int
    outside_page: int
    max_overshoot_pt: float
    max_left_overshoot_pt: float
    max_right_overshoot_pt: float
    max_top_overshoot_pt: float
    max_bottom_overshoot_pt: float
    tolerance_pt: float = 0.0


@dataclass(frozen=True)
class OverlapEvent:
    page: int  # 1-based for human readability
    kind_a: str
    kind_b: str
    overlap_x: float
    overlap_y: float
    bbox_a: tuple[float, float, float, float]
    bbox_b: tuple[float, float, float, float]


@dataclass(frozen=True)
class OverlapMetrics:
    count: int
    max_overlap_pt: float
    min_overlap_pt: float
    events: tuple[OverlapEvent, ...] = ()


@dataclass(frozen=True)
class BaselineMetrics:
    line_count: int
    within_limit_count: int
    within_limit_share: float
    median_deviation_ratio: float
    p99_deviation_ratio: float
    max_deviation_ratio: float
    max_deviation_limit: float = 0.15


@dataclass(frozen=True)
class LayoutMetrics:
    margins: MarginMetrics
    overlaps: OverlapMetrics
    baselines: BaselineMetrics


def margin_bounds(options: LayoutOptions, tolerance_pt: float = 0.0) -> tuple[float, float, float, float]:
    """Allowed ``(left, top, right, bottom)`` ink box derived from :class:`LayoutOptions`.

    Horizontal limits are ``[text_left, text_right]``; vertical limits match
    the invariants enforced by :class:`~deepcursive.layout.PageBuilder`:
    ``(first_row - 1.2) * pitch`` at the top and ``page_height - 0.5 * pitch``
    at the bottom.
    """
    tol = float(tolerance_pt)
    left = options.text_left - tol
    right = options.text_right + tol
    top = (options.first_row - 1.2) * options.pitch - tol
    bottom = options.page_height - 0.5 * options.pitch + tol
    return left, top, right, bottom


_MARGIN_EPS = 1e-4  # float32 coordinate rounding epsilon (pt), not a margin allowance


def measure_margins(
    pages: Sequence[Page] | Sequence[Sequence[np.ndarray]],
    options: LayoutOptions,
    *,
    tolerance_pt: float = 0.0,
) -> MarginMetrics:
    """Count strokes whose ink extends outside the page margins."""
    left, top, right, bottom = margin_bounds(options, tolerance_pt)
    out_total = 0
    v_left = v_right = v_top = v_bottom = 0
    outside_page = 0
    max_l = max_r = max_t = max_b = 0.0

    for page in pages:
        strokes = page.strokes if isinstance(page, Page) else page
        for stroke in strokes:
            pts = np.asarray(stroke, dtype=np.float64)
            if pts.ndim != 2 or len(pts) == 0:
                continue
            x0, y0 = float(pts[:, 0].min()), float(pts[:, 1].min())
            x1, y1 = float(pts[:, 0].max()), float(pts[:, 1].max())

            dl = max(0.0, left - x0)
            dr = max(0.0, x1 - right)
            dt = max(0.0, top - y0)
            db = max(0.0, y1 - bottom)
            if dl > _MARGIN_EPS:
                v_left += 1
                max_l = max(max_l, dl)
            if dr > _MARGIN_EPS:
                v_right += 1
                max_r = max(max_r, dr)
            if dt > _MARGIN_EPS:
                v_top += 1
                max_t = max(max_t, dt)
            if db > _MARGIN_EPS:
                v_bottom += 1
                max_b = max(max_b, db)
            if dl > _MARGIN_EPS or dr > _MARGIN_EPS or dt > _MARGIN_EPS or db > _MARGIN_EPS:
                out_total += 1
            if (x0 < -_MARGIN_EPS or x1 > options.page_width + _MARGIN_EPS
                    or y0 < -_MARGIN_EPS or y1 > options.page_height + _MARGIN_EPS):
                outside_page += 1

    return MarginMetrics(
        out_of_margin=out_total,
        left_violations=v_left,
        right_violations=v_right,
        top_violations=v_top,
        bottom_violations=v_bottom,
        outside_page=outside_page,
        max_overshoot_pt=max(max_l, max_r, max_t, max_b),
        max_left_overshoot_pt=max_l,
        max_right_overshoot_pt=max_r,
        max_top_overshoot_pt=max_t,
        max_bottom_overshoot_pt=max_b,
        tolerance_pt=float(tolerance_pt),
    )


def measure_overlaps(
    blocks: Sequence[PlacedBlock],
    *,
    min_overlap_pt: float = 1.0,
) -> OverlapMetrics:
    """Find pairs of distinct blocks on the same page overlapping by > ``min_overlap_pt``."""
    by_page: dict[int, list[PlacedBlock]] = {}
    for blk in blocks:
        by_page.setdefault(blk.page, []).append(blk)

    events: list[OverlapEvent] = []
    max_ov = 0.0
    for page_idx in sorted(by_page):
        page_blocks = by_page[page_idx]
        n = len(page_blocks)
        for i in range(n):
            a = page_blocks[i]
            ax0, ay0, ax1, ay1 = a.bbox
            for j in range(i + 1, n):
                b = page_blocks[j]
                bx0, by0, bx1, by1 = b.bbox
                ox = min(ax1, bx1) - max(ax0, bx0)
                oy = min(ay1, by1) - max(ay0, by0)
                if ox > min_overlap_pt and oy > min_overlap_pt:
                    depth = min(ox, oy)
                    max_ov = max(max_ov, depth)
                    events.append(
                        OverlapEvent(
                            page=page_idx + 1,
                            kind_a=a.kind,
                            kind_b=b.kind,
                            overlap_x=float(ox),
                            overlap_y=float(oy),
                            bbox_a=a.bbox,
                            bbox_b=b.bbox,
                        )
                    )
    return OverlapMetrics(
        count=len(events),
        max_overlap_pt=float(max_ov),
        min_overlap_pt=float(min_overlap_pt),
        events=tuple(events),
    )


def measure_baselines(
    baselines: Sequence[LineBaseline] | Sequence[float],
    pitch: float,
    *,
    max_deviation_ratio: float = 0.15,
) -> BaselineMetrics:
    """Measure line baseline deviations relative to the squared-paper grid."""
    if pitch <= 0.0:
        raise ValueError(f"grid pitch must be positive, got {pitch}")
    ys = [float(b.y) if isinstance(b, LineBaseline) else float(b) for b in baselines]
    if not ys:
        return BaselineMetrics(
            line_count=0,
            within_limit_count=0,
            within_limit_share=1.0,
            median_deviation_ratio=0.0,
            p99_deviation_ratio=0.0,
            max_deviation_ratio=0.0,
            max_deviation_limit=float(max_deviation_ratio),
        )
    arr = np.asarray(ys, dtype=np.float64)
    nearest = np.round(arr / pitch) * pitch
    devs = np.abs(arr - nearest) / pitch
    within = int(np.count_nonzero(devs <= max_deviation_ratio + 1e-12))
    return BaselineMetrics(
        line_count=len(ys),
        within_limit_count=within,
        within_limit_share=within / len(ys),
        median_deviation_ratio=float(np.median(devs)),
        p99_deviation_ratio=float(np.percentile(devs, 99)),
        max_deviation_ratio=float(np.max(devs)),
        max_deviation_limit=float(max_deviation_ratio),
    )


def measure_layout(
    pages: Sequence[Page],
    layout_info: LayoutInfo,
    *,
    margin_tolerance_pt: float = 0.0,
    min_overlap_pt: float = 1.0,
    max_baseline_deviation_ratio: float = 0.15,
) -> LayoutMetrics:
    """Compute all Group 4 layout geometry metrics."""
    return LayoutMetrics(
        margins=measure_margins(pages, layout_info.options, tolerance_pt=margin_tolerance_pt),
        overlaps=measure_overlaps(layout_info.blocks, min_overlap_pt=min_overlap_pt),
        baselines=measure_baselines(
            layout_info.baselines,
            layout_info.options.pitch,
            max_deviation_ratio=max_baseline_deviation_ratio,
        ),
    )


# --------------------------------------------------------------------------
# Group 5: Appearance statistics (stroke-only; works on Page and PdfPage)
# --------------------------------------------------------------------------

APPEARANCE_KEYS: tuple[str, ...] = (
    "slant_deg",
    "x_height_ratio",
    "line_fill",
    "ink_density",
    "word_gap_ratio",
    "blank_line_ratio",
)


@dataclass(frozen=True)
class PageAppearance:
    """Appearance statistics for a single page (computed purely from strokes)."""

    slant_deg: float
    x_height_ratio: float
    line_fill: float
    ink_density: float
    word_gap_ratio: float
    blank_line_ratio: float
    detected_lines: int
    stroke_count: int

    def as_metric_dict(self) -> dict[str, float]:
        return {
            "slant_deg": self.slant_deg,
            "x_height_ratio": self.x_height_ratio,
            "line_fill": self.line_fill,
            "ink_density": self.ink_density,
            "word_gap_ratio": self.word_gap_ratio,
            "blank_line_ratio": self.blank_line_ratio,
        }


@dataclass(frozen=True)
class AppearanceSummary:
    """Document-level appearance summary (median across pages) + per-page stats."""

    metrics: dict[str, float]
    per_page: tuple[PageAppearance, ...]


@dataclass(frozen=True)
class ReferenceDistance:
    key: str
    value: float
    ref_median: float
    ref_range: float
    distance_ranges: float
    max_ranges: float
    passed: bool


def extract_page_strokes(
    page_or_strokes: Page | PdfPage | Sequence[PenStroke] | Sequence[np.ndarray],
    *,
    min_width: float = DEFAULT_MIN_WIDTH,
    default_width: float = PAGE_WIDTH,
    default_height: float = PAGE_HEIGHT,
) -> tuple[list[np.ndarray], float, float]:
    """Extract ``(stroke_arrays, page_width, page_height)`` from any page representation.

    Accepts a rendered :class:`~deepcursive.pdf.Page`, a reMarkable
    :class:`~deepcursive.remarkable.PdfPage` (filtering non-ink/grid lines via
    ``pen_strokes(min_width)``), or a raw sequence of strokes.
    """
    if isinstance(page_or_strokes, PdfPage):
        pen = page_or_strokes.pen_strokes(min_width)
        arrs = [np.asarray(s.points, dtype=np.float64) for s in pen if len(s.points) > 0]
        return arrs, float(page_or_strokes.width), float(page_or_strokes.height)
    if isinstance(page_or_strokes, Page):
        arrs = [np.asarray(s, dtype=np.float64) for s in page_or_strokes.strokes if len(s) > 0]
        return arrs, float(default_width), float(default_height)
    arrs = []
    for item in page_or_strokes:
        pts = item.points if isinstance(item, PenStroke) else item
        arr = np.asarray(pts, dtype=np.float64)
        if arr.ndim == 2 and len(arr) > 0:
            arrs.append(arr)
    return arrs, float(default_width), float(default_height)


def _stroke_length(pts: np.ndarray) -> float:
    if len(pts) < 2:
        return 0.0
    d = np.diff(pts, axis=0)
    return float(np.hypot(d[:, 0], d[:, 1]).sum())


def _is_long_rule(pts: np.ndarray, pitch: float) -> bool:
    w = float(pts[:, 0].max() - pts[:, 0].min())
    h = float(pts[:, 1].max() - pts[:, 1].min())
    return (w > 3.0 * pitch and h < 0.3 * pitch) or (h > 3.0 * pitch and w < 0.3 * pitch)


def _detect_line_peaks(occ: np.ndarray, pitch: float) -> list[int]:
    """Locate y-positions of horizontal writing lines from a 1 pt y-occupancy histogram."""
    if not (occ > 0).any():
        return []
    kernel = np.array([0.1, 0.2, 0.4, 0.2, 0.1], dtype=np.float64)
    smooth = np.convolve(occ, kernel, mode="same")
    pos = smooth[smooth > 0]
    thresh = max(1.5, 0.08 * float(np.percentile(pos, 75))) if len(pos) else 1.5
    min_sep = max(1, int(round(0.65 * pitch)))
    peaks: list[int] = []
    for idx in np.argsort(smooth)[::-1]:
        if smooth[idx] < thresh:
            break
        if all(abs(int(idx) - p) >= min_sep for p in peaks):
            peaks.append(int(idx))
    peaks.sort()
    return peaks


def page_appearance_stats(
    page_or_strokes: Page | PdfPage | Sequence[PenStroke] | Sequence[np.ndarray],
    *,
    page_width: float | None = None,
    page_height: float | None = None,
    pitch: float = GRID_PITCH,
    stroke_width: float = STROKE_WIDTH,
    options: LayoutOptions | None = None,
    min_width: float = DEFAULT_MIN_WIDTH,
) -> PageAppearance:
    """Compute Group 5 appearance statistics for one page purely from strokes.

    All point-based quantities resample polylines to a uniform 1 pt arc-length
    step so that rendered pages and flattened reMarkable Bezier exports are
    measured identically.
    """
    opt_w = options.page_width if options is not None else PAGE_WIDTH
    opt_h = options.page_height if options is not None else PAGE_HEIGHT
    strokes, w_det, h_det = extract_page_strokes(
        page_or_strokes,
        min_width=min_width,
        default_width=opt_w if page_width is None else page_width,
        default_height=opt_h if page_height is None else page_height,
    )
    width = w_det if page_width is None else float(page_width)
    height = h_det if page_height is None else float(page_height)
    pitch = options.pitch if options is not None else float(pitch)

    if not strokes or width <= 0 or height <= 0 or pitch <= 0:
        return PageAppearance(
            slant_deg=0.0,
            x_height_ratio=0.0,
            line_fill=0.0,
            ink_density=0.0,
            word_gap_ratio=0.0,
            blank_line_ratio=1.0,
            detected_lines=0,
            stroke_count=len(strokes),
        )

    opt = options or LayoutOptions(page_width=width, page_height=height, pitch=pitch)
    total_len = 0.0
    letter_items: list[tuple[float, float, float, float, np.ndarray, float]] = []
    for s in strokes:
        length = _stroke_length(s)
        total_len += length
        if _is_long_rule(s, pitch):
            continue
        x0, y0 = float(s[:, 0].min()), float(s[:, 1].min())
        x1, y1 = float(s[:, 0].max()), float(s[:, 1].max())
        rs = resample(s, 1.0) if len(s) >= 2 and length > 1e-6 else s
        letter_items.append((x0, y0, x1, y1, rs, length))

    # 1. Ink density (covered area fraction)
    ink_density = (total_len * stroke_width) / (width * height)

    # 2. Slant: median angle (degrees) of near-vertical resampled segments (+ = leans right)
    angles: list[np.ndarray] = []
    for _, _, _, _, rs, _ in letter_items:
        if len(rs) < 2:
            continue
        d = np.diff(rs, axis=0)
        dx, dy = d[:, 0], d[:, 1]
        seg_len = np.hypot(dx, dy)
        vert = (np.abs(dy) > 1.5 * np.abs(dx)) & (seg_len > 0.3)
        if vert.any():
            # y grows downwards: right-leaning stems move right as y decreases.
            ang = np.degrees(np.arctan2(-dx[vert] * np.sign(dy[vert]), np.abs(dy[vert])))
            angles.append(ang)
    slant_deg = float(np.median(np.concatenate(angles))) if angles else 0.0

    # 3. 1 pt y-occupancy profile (density-invariant via 1 pt resampling)
    h_bins = max(1, int(math.ceil(height)))
    occ = np.zeros(h_bins, dtype=np.float64)
    for _, y0, _, y1, rs, _ in letter_items:
        if y1 - y0 > 2.5 * pitch:
            continue
        ys = np.clip(np.floor(rs[:, 1]).astype(int), 0, h_bins - 1)
        np.add.at(occ, ys, 1.0)

    # 4. Blank line ratio over writable grid rows [first_row .. last_row]
    first_r, last_r = opt.first_row, opt.last_row
    n_rows = max(1, last_r - first_r + 1)
    occupied_rows = 0
    for r in range(first_r, last_r + 1):
        y_lo = max(0, int(round((r - 0.75) * pitch)))
        y_hi = min(h_bins, int(round((r + 0.25) * pitch)))
        if occ[y_lo:y_hi].sum() >= 4.0:
            occupied_rows += 1
    blank_line_ratio = 1.0 - occupied_rows / n_rows

    # 5. Segment strokes into horizontal lines
    peaks = _detect_line_peaks(occ, pitch)
    raw_lines: list[list[tuple[float, float, float, float, np.ndarray, float]]] = [[] for _ in peaks]
    for item in letter_items:
        x0, y0, x1, y1, _, _ = item
        if y1 - y0 > 2.5 * pitch or not peaks:
            continue
        cy = 0.5 * (y0 + y1)
        dists = [abs(cy - p) for p in peaks]
        best = int(np.argmin(dists))
        if dists[best] <= 0.65 * pitch:
            raw_lines[best].append(item)
    lines = [ln for ln in raw_lines if sum(it[5] for it in ln) >= 4.0]

    # 6. Lowercase x-height relative to grid pitch (detrended per-line core y-span [q15, q85])
    line_heights: list[float] = []
    for ln in lines:
        pts = np.concatenate([it[4] for it in ln], axis=0)
        if len(pts) < 2:
            continue
        xs = pts[:, 0]
        ys = pts[:, 1]
        if len(pts) >= 4 and float(xs.max() - xs.min()) > 5.0:
            xc = xs - float(xs.mean())
            var_x = float(np.dot(xc, xc))
            if var_x > 1e-6:
                slope = float(np.clip(np.dot(xc, ys - float(ys.mean())) / var_x, -0.15, 0.15))
                ys = ys - slope * xc
        q15, q85 = np.percentile(ys, [15, 85])
        span = float(q85 - q15)
        if span > 0.5:
            line_heights.append(span)
    x_height = float(np.median(line_heights)) if line_heights else 0.0
    x_height_ratio = x_height / pitch

    # 7. Line fill: median horizontal span relative to available text width
    text_width = max(opt.text_width, 1.0)
    fills = [(max(it[2] for it in ln) - min(it[0] for it in ln)) / text_width for ln in lines]
    line_fill = float(np.median(fills)) if fills else 0.0

    # 8. Word gap relative to letter x-height
    ref_h = x_height if x_height > 1.0 else 0.4 * pitch
    merge_gap = 0.45 * ref_h
    word_gaps: list[float] = []
    for ln in lines:
        sboxes = sorted(ln, key=lambda it: it[0])
        words: list[list[float]] = []
        for x0, _, x1, _, _, _ in sboxes:
            if not words:
                words.append([x0, x1])
            elif x0 <= words[-1][1] + merge_gap:
                words[-1][1] = max(words[-1][1], x1)
            else:
                words.append([x0, x1])
        for a, b in zip(words, words[1:]):
            gap = b[0] - a[1]
            if merge_gap < gap < 5.0 * ref_h:
                word_gaps.append(gap)
    word_gap_ratio = float(np.median(word_gaps) / ref_h) if word_gaps else 0.0

    return PageAppearance(
        slant_deg=slant_deg,
        x_height_ratio=x_height_ratio,
        line_fill=line_fill,
        ink_density=ink_density,
        word_gap_ratio=word_gap_ratio,
        blank_line_ratio=blank_line_ratio,
        detected_lines=len(lines),
        stroke_count=len(strokes),
    )


def document_appearance_stats(
    pages: Sequence[Page] | Sequence[PdfPage] | Sequence[Sequence[np.ndarray]],
    *,
    options: LayoutOptions | None = None,
    pitch: float = GRID_PITCH,
    stroke_width: float = STROKE_WIDTH,
    min_width: float = DEFAULT_MIN_WIDTH,
) -> AppearanceSummary:
    """Compute Group 5 statistics per page and aggregate via median across pages."""
    per_page = [
        page_appearance_stats(
            page,
            options=options,
            pitch=pitch,
            stroke_width=stroke_width,
            min_width=min_width,
        )
        for page in pages
    ]
    non_empty = [p for p in per_page if p.stroke_count > 0]
    source = non_empty if non_empty else per_page
    if not source:
        summary = {k: 0.0 for k in APPEARANCE_KEYS}
    else:
        summary = {
            k: float(np.median([p.as_metric_dict()[k] for p in source]))
            for k in APPEARANCE_KEYS
        }
    return AppearanceSummary(metrics=summary, per_page=tuple(per_page))


def compute_reference_stats(
    pages: Sequence[Page] | Sequence[PdfPage] | Sequence[Sequence[np.ndarray]],
    *,
    options: LayoutOptions | None = None,
    pitch: float = GRID_PITCH,
    stroke_width: float = STROKE_WIDTH,
    min_width: float = DEFAULT_MIN_WIDTH,
) -> dict[str, Any]:
    """Build the JSON payload expected by ``--reference-stats`` from reference pages."""
    agg = document_appearance_stats(
        pages,
        options=options,
        pitch=pitch,
        stroke_width=stroke_width,
        min_width=min_width,
    )
    non_empty = [p for p in agg.per_page if p.stroke_count > 0]
    metrics_out: dict[str, dict[str, float]] = {}
    for k in APPEARANCE_KEYS:
        vals = [p.as_metric_dict()[k] for p in non_empty]
        if not vals:
            metrics_out[k] = {"median": 0.0, "range": 0.0, "min": 0.0, "max": 0.0}
        else:
            lo = float(min(vals))
            hi = float(max(vals))
            metrics_out[k] = {
                "median": float(np.median(vals)),
                "range": hi - lo,
                "min": lo,
                "max": hi,
            }
    return {
        "format": "deepcursive-reference-stats",
        "version": 1,
        "pages": len(non_empty),
        "metrics": metrics_out,
    }


def compare_with_reference(
    summary: AppearanceSummary | Mapping[str, float],
    reference: Mapping[str, Any],
    *,
    max_ranges: float = 2.0,
) -> dict[str, ReferenceDistance]:
    """Compare Group 5 summary statistics against reference median and spread (range)."""
    values = summary.metrics if isinstance(summary, AppearanceSummary) else summary
    ref_metrics = reference.get("metrics", reference)
    if not isinstance(ref_metrics, Mapping):
        raise ValueError("reference stats JSON must map metric names to {'median', 'range'}")
    out: dict[str, ReferenceDistance] = {}
    for key in APPEARANCE_KEYS:
        if key not in ref_metrics:
            continue
        entry = ref_metrics[key]
        if not isinstance(entry, Mapping) or "median" not in entry:
            continue
        ref_med = float(entry["median"])
        if "range" in entry:
            ref_range = float(entry["range"])
        elif "min" in entry and "max" in entry:
            ref_range = float(entry["max"]) - float(entry["min"])
        else:
            ref_range = 0.0
        val = float(values.get(key, 0.0))
        if ref_range > 1e-12:
            dist = abs(val - ref_med) / ref_range
        else:
            dist = 0.0 if abs(val - ref_med) <= 1e-12 else float("inf")
        out[key] = ReferenceDistance(
            key=key,
            value=val,
            ref_median=ref_med,
            ref_range=ref_range,
            distance_ranges=dist,
            max_ranges=float(max_ranges),
            passed=dist <= max_ranges + 1e-12,
        )
    return out


# --------------------------------------------------------------------------
# Group 6: Reproducibility & speed
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class ReproSpeedMetrics:
    byte_identical: bool
    render_seconds: float
    pages: int
    seconds_per_page: float
    pdf_bytes: int


def measure_reproducibility_and_speed(
    pdf_first: bytes,
    pdf_second: bytes,
    render_seconds: float,
    pages: int,
) -> ReproSpeedMetrics:
    """Compute Group 6 reproducibility and rendering speed metrics."""
    n_pages = max(int(pages), 1)
    secs = max(float(render_seconds), 0.0)
    return ReproSpeedMetrics(
        byte_identical=(pdf_first == pdf_second),
        render_seconds=secs,
        pages=int(pages),
        seconds_per_page=secs / n_pages,
        pdf_bytes=len(pdf_first),
    )
