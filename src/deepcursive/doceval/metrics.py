"""Pure metric functions for whole-document evaluation.

Metric groups (from ``odluke/2026-11-20-eval-dokumenta.md``):

* Group 1 (Content): ``--strict`` issue counts and table cell preservation.
* Group 2 (Formula readability): placeholder in Phase 1 (not measured).
* Group 3 (Text readability): placeholder in Phase 1 (not measured).
* Group 4 (Layout): ink outside margins, true inter-block ink overlaps
  (min stroke distance < 0.5 pt with intentional exceptions), informative
  bbox overlaps (> 1 pt), and line-start baseline deviation + line slope.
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
class MarginViolation:
    """One placed block that violates the hard margin or page-edge boundary."""

    page: int  # 1-based for human readability
    block_index: int  # 0-based index in LayoutInfo.blocks
    page_block_index: int  # 1-based block index on that page
    kind: str
    role: str
    stroke_count: int
    sides: tuple[str, ...]
    max_overshoot_pt: float  # beyond expanded/clamped hard margin
    nominal_overshoot_pt: float  # beyond nominal margin (without expansion)
    min_page_edge_distance_pt: float
    bbox: tuple[float, float, float, float]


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
    tolerance_pt: float = 1.0
    margin_jitter_pt: float = 0.0
    effective_tolerance_pt: float = 1.0
    min_page_edge_pt: float = 6.0
    page_edge_violations: int = 0
    min_page_edge_distance_pt: float = math.inf
    nominal_out_of_margin: int = 0
    nominal_max_overshoot_pt: float = 0.0
    nominal_max_left_overshoot_pt: float = 0.0
    nominal_max_right_overshoot_pt: float = 0.0
    nominal_max_top_overshoot_pt: float = 0.0
    nominal_max_bottom_overshoot_pt: float = 0.0
    nominal_out_of_margin_ink_length_pt: float = 0.0
    total_ink_length_pt: float = 0.0
    nominal_out_of_margin_ink_share: float = 0.0
    violations: tuple[MarginViolation, ...] = ()


@dataclass(frozen=True)
class InkOverlapPair:
    page: int  # 1-based for human readability
    kind_a: str
    kind_b: str
    distance_pt: float
    bbox_a: tuple[float, float, float, float]
    bbox_b: tuple[float, float, float, float]


@dataclass(frozen=True)
class InkOverlapMetrics:
    count: int
    min_distance_pt: float  # math.inf if fewer than two non-exempt ink blocks on any page
    threshold_pt: float = 0.5
    worst_pairs: tuple[InkOverlapPair, ...] = ()
    violations: tuple[InkOverlapPair, ...] = ()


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
    median_abs_slope_deg: float = 0.0
    p95_abs_slope_deg: float = 0.0
    max_abs_slope_deg: float = 0.0
    std_slope_deg: float = 0.0
    max_abs_slope_rad: float = 0.0


@dataclass(frozen=True)
class LayoutMetrics:
    margins: MarginMetrics
    ink_overlaps: InkOverlapMetrics
    overlaps: OverlapMetrics
    baselines: BaselineMetrics


def effective_margin_tolerance(
    options: LayoutOptions,
    tolerance_pt: float = 1.0,
    *,
    include_margin_jitter: bool = True,
) -> float:
    """Return total margin expansion in pt: ``(|options.margin_jitter| if enabled) + tolerance_pt``."""
    jitter = abs(float(getattr(options, "margin_jitter", 0.0))) if include_margin_jitter else 0.0
    return jitter + float(tolerance_pt)


def margin_bounds(
    options: LayoutOptions,
    tolerance_pt: float = 0.0,
    *,
    include_margin_jitter: bool = False,
    min_page_edge_pt: float = 0.0,
) -> tuple[float, float, float, float]:
    """Allowed ``(left, top, right, bottom)`` ink box derived from :class:`LayoutOptions`.

    Horizontal nominal limits are ``[text_left, text_right]``; vertical nominal
    limits match the invariants enforced by :class:`~deepcursive.layout.PageBuilder`:
    ``(first_row - 1.2) * pitch`` at the top and ``page_height - 0.5 * pitch``
    at the bottom. When ``include_margin_jitter`` is True, ``options.margin_jitter``
    is added to ``tolerance_pt``; when ``min_page_edge_pt > 0``, the box is clamped
    so no boundary comes closer than ``min_page_edge_pt`` to the page edges.
    """
    tol = effective_margin_tolerance(options, tolerance_pt, include_margin_jitter=include_margin_jitter)
    left = options.text_left - tol
    right = options.text_right + tol
    top = (options.first_row - 1.2) * options.pitch - tol
    bottom = options.page_height - 0.5 * options.pitch + tol
    edge = max(0.0, float(min_page_edge_pt))
    if edge > 0.0:
        left = max(left, edge)
        top = max(top, edge)
        right = min(right, options.page_width - edge)
        bottom = min(bottom, options.page_height - edge)
    return left, top, right, bottom


_MARGIN_EPS = 1e-4  # float32 coordinate rounding epsilon (pt), not a margin allowance


def _segments_outside_box_length(
    pts: np.ndarray,
    left: float,
    top: float,
    right: float,
    bottom: float,
) -> tuple[float, float]:
    """Return ``(total_length_pt, outside_length_pt)`` of polyline ``pts`` relative to ``[left, right] x [top, bottom]``."""
    if len(pts) < 2:
        return 0.0, 0.0
    p0 = pts[:-1]
    p1 = pts[1:]
    dx = p1[:, 0] - p0[:, 0]
    dy = p1[:, 1] - p0[:, 1]
    seg_len = np.hypot(dx, dy)
    total_len = float(seg_len.sum())
    if total_len <= 0.0:
        return 0.0, 0.0

    # Liang-Barsky parametric clipping of each segment p0 + u*(p1 - p0), u in [0, 1].
    u0 = np.zeros(len(seg_len), dtype=np.float64)
    u1 = np.ones(len(seg_len), dtype=np.float64)
    planes = (
        (-dx, p0[:, 0] - left),
        (dx, right - p0[:, 0]),
        (-dy, p0[:, 1] - top),
        (dy, bottom - p0[:, 1]),
    )
    for p, q in planes:
        parallel_out = (np.abs(p) <= 1e-15) & (q < -_MARGIN_EPS)
        u0 = np.where(parallel_out, 1.0, u0)
        u1 = np.where(parallel_out, 0.0, u1)
        safe_p = np.where(np.abs(p) > 1e-15, p, 1.0)
        ratio = q / safe_p
        u0 = np.where(p < -1e-15, np.maximum(u0, ratio), u0)
        u1 = np.where(p > 1e-15, np.minimum(u1, ratio), u1)

    inside_frac = np.clip(u1 - u0, 0.0, 1.0)
    outside_len = float(np.dot(seg_len, 1.0 - inside_frac))
    return total_len, outside_len


def measure_margins(
    pages: Sequence[Page] | Sequence[Sequence[np.ndarray]],
    options: LayoutOptions,
    *,
    tolerance_pt: float = 1.0,
    include_margin_jitter: bool = True,
    min_page_edge_pt: float = 6.0,
    blocks: Sequence[PlacedBlock] | None = None,
) -> MarginMetrics:
    """Measure hard and soft margin metrics across all pages.

    Hard threshold:
        No stroke outside the nominal margin expanded by
        ``(|options.margin_jitter| if include_margin_jitter else 0) + tolerance_pt``,
        and never closer than ``min_page_edge_pt`` to any page edge.

    Soft threshold:
        Share of total stroke arc-length lying outside the unexpanded nominal
        margin box, plus the maximum nominal overshoot in points.
    """
    nom_left, nom_top, nom_right, nom_bottom = margin_bounds(options, 0.0)
    left, top, right, bottom = margin_bounds(
        options,
        tolerance_pt,
        include_margin_jitter=include_margin_jitter,
        min_page_edge_pt=min_page_edge_pt,
    )
    jitter_pt = abs(float(getattr(options, "margin_jitter", 0.0))) if include_margin_jitter else 0.0
    eff_tol = effective_margin_tolerance(
        options, tolerance_pt, include_margin_jitter=include_margin_jitter
    )
    edge_lim = max(0.0, float(min_page_edge_pt))

    out_total = 0
    v_left = v_right = v_top = v_bottom = 0
    page_edge_violations = 0
    outside_page = 0
    max_l = max_r = max_t = max_b = 0.0
    min_edge_dist = math.inf

    nom_out_total = 0
    nom_max_l = nom_max_r = nom_max_t = nom_max_b = 0.0
    total_ink_len = 0.0
    nom_out_ink_len = 0.0

    for page in pages:
        strokes = page.strokes if isinstance(page, Page) else page
        for stroke in strokes:
            pts = np.asarray(stroke, dtype=np.float64)
            if pts.ndim != 2 or len(pts) == 0:
                continue
            x0, y0 = float(pts[:, 0].min()), float(pts[:, 1].min())
            x1, y1 = float(pts[:, 0].max()), float(pts[:, 1].max())

            # Nominal margin checks (no expansion)
            ndl = max(0.0, nom_left - x0)
            ndr = max(0.0, x1 - nom_right)
            ndt = max(0.0, nom_top - y0)
            ndb = max(0.0, y1 - nom_bottom)
            is_nom_out = (
                ndl > _MARGIN_EPS or ndr > _MARGIN_EPS or ndt > _MARGIN_EPS or ndb > _MARGIN_EPS
            )
            if ndl > _MARGIN_EPS:
                nom_max_l = max(nom_max_l, ndl)
            if ndr > _MARGIN_EPS:
                nom_max_r = max(nom_max_r, ndr)
            if ndt > _MARGIN_EPS:
                nom_max_t = max(nom_max_t, ndt)
            if ndb > _MARGIN_EPS:
                nom_max_b = max(nom_max_b, ndb)
            if is_nom_out:
                nom_out_total += 1
                s_tot, s_out = _segments_outside_box_length(
                    pts, nom_left, nom_top, nom_right, nom_bottom
                )
                total_ink_len += s_tot
                nom_out_ink_len += s_out
            else:
                total_ink_len += _stroke_length(pts)

            # Distance to page edges [0, page_width] x [0, page_height]
            edge_dist = min(x0, options.page_width - x1, y0, options.page_height - y1)
            min_edge_dist = min(min_edge_dist, edge_dist)
            is_edge_viol = edge_lim > 0.0 and edge_dist < edge_lim - _MARGIN_EPS
            if is_edge_viol:
                page_edge_violations += 1

            # Hard margin checks (expanded by margin_jitter + tolerance_pt, clamped to min_page_edge_pt)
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
            if (
                dl > _MARGIN_EPS
                or dr > _MARGIN_EPS
                or dt > _MARGIN_EPS
                or db > _MARGIN_EPS
                or is_edge_viol
            ):
                out_total += 1
            if (
                x0 < -_MARGIN_EPS
                or x1 > options.page_width + _MARGIN_EPS
                or y0 < -_MARGIN_EPS
                or y1 > options.page_height + _MARGIN_EPS
            ):
                outside_page += 1

    violations: list[MarginViolation] = []
    if blocks:
        page_counters: dict[int, int] = {}
        for blk_idx, blk in enumerate(blocks):
            p_num = blk.page + 1
            p_blk_idx = page_counters.get(p_num, 0) + 1
            page_counters[p_num] = p_blk_idx
            if not blk.strokes:
                continue
            b_viol_strokes = 0
            b_sides: set[str] = set()
            b_max_ov = 0.0
            b_nom_ov = 0.0
            b_min_edge = math.inf
            for stroke in blk.strokes:
                pts = np.asarray(stroke, dtype=np.float64)
                if pts.ndim != 2 or len(pts) == 0:
                    continue
                x0, y0 = float(pts[:, 0].min()), float(pts[:, 1].min())
                x1, y1 = float(pts[:, 0].max()), float(pts[:, 1].max())
                dl = max(0.0, left - x0)
                dr = max(0.0, x1 - right)
                dt = max(0.0, top - y0)
                db = max(0.0, y1 - bottom)
                edge_dist = min(x0, options.page_width - x1, y0, options.page_height - y1)
                is_edge_viol = edge_lim > 0.0 and edge_dist < edge_lim - _MARGIN_EPS
                if (
                    dl > _MARGIN_EPS
                    or dr > _MARGIN_EPS
                    or dt > _MARGIN_EPS
                    or db > _MARGIN_EPS
                    or is_edge_viol
                ):
                    b_viol_strokes += 1
                    if dl > _MARGIN_EPS:
                        b_sides.add("left")
                    if dr > _MARGIN_EPS:
                        b_sides.add("right")
                    if dt > _MARGIN_EPS:
                        b_sides.add("top")
                    if db > _MARGIN_EPS:
                        b_sides.add("bottom")
                    if is_edge_viol:
                        b_sides.add("page_edge")
                    b_max_ov = max(b_max_ov, dl, dr, dt, db)
                    ndl = max(0.0, nom_left - x0)
                    ndr = max(0.0, x1 - nom_right)
                    ndt = max(0.0, nom_top - y0)
                    ndb = max(0.0, y1 - nom_bottom)
                    b_nom_ov = max(b_nom_ov, ndl, ndr, ndt, ndb)
                    b_min_edge = min(b_min_edge, edge_dist)
            if b_viol_strokes > 0:
                ordered_sides = tuple(
                    s for s in ("left", "right", "top", "bottom", "page_edge") if s in b_sides
                )
                violations.append(
                    MarginViolation(
                        page=p_num,
                        block_index=blk_idx,
                        page_block_index=p_blk_idx,
                        kind=blk.kind,
                        role=blk.role,
                        stroke_count=b_viol_strokes,
                        sides=ordered_sides,
                        max_overshoot_pt=b_max_ov,
                        nominal_overshoot_pt=b_nom_ov,
                        min_page_edge_distance_pt=b_min_edge,
                        bbox=blk.bbox,
                    )
                )

    nom_share = nom_out_ink_len / total_ink_len if total_ink_len > 0.0 else 0.0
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
        margin_jitter_pt=jitter_pt,
        effective_tolerance_pt=eff_tol,
        min_page_edge_pt=edge_lim,
        page_edge_violations=page_edge_violations,
        min_page_edge_distance_pt=min_edge_dist,
        nominal_out_of_margin=nom_out_total,
        nominal_max_overshoot_pt=max(nom_max_l, nom_max_r, nom_max_t, nom_max_b),
        nominal_max_left_overshoot_pt=nom_max_l,
        nominal_max_right_overshoot_pt=nom_max_r,
        nominal_max_top_overshoot_pt=nom_max_t,
        nominal_max_bottom_overshoot_pt=nom_max_b,
        nominal_out_of_margin_ink_length_pt=nom_out_ink_len,
        total_ink_length_pt=total_ink_len,
        nominal_out_of_margin_ink_share=nom_share,
        violations=tuple(violations),
    )


def _block_tag(blk: PlacedBlock) -> str:
    return blk.role or blk.kind


def is_intentional_overlap(a: PlacedBlock, b: PlacedBlock) -> bool:
    """Return True for pairs whose strokes are intentionally allowed to meet or overlap.

    Covers:
    * table rules and table cells (and crossing table rules of the same table)
    * heading underline and its heading/line
    * ``\\boxed`` frame and its content
    * footnote separator rule and footnotes
    """
    if a.group != b.group:
        return False
    pair = {_block_tag(a), _block_tag(b)}
    if "table_rule" in pair and pair <= {"table_rule", "cell"}:
        return True
    if "heading_underline" in pair and (pair - {"heading_underline"}) <= {"line", "heading"}:
        return True
    if "boxed_frame" in pair and (pair - {"boxed_frame"}) <= {"formula", "line", "cell", "footnote", "code"}:
        return True
    if "footnote_rule" in pair and (pair - {"footnote_rule"}) <= {"footnote"}:
        return True
    return False


def _bbox_distance(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    dx = max(0.0, a[0] - b[2], b[0] - a[2])
    dy = max(0.0, a[1] - b[3], b[1] - a[3])
    return math.hypot(dx, dy)


def _strokes_to_segments(strokes: Sequence[np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert polylines into segment endpoints ``(p0, p1, seg_bboxes)``.

    Single-point strokes become degenerate zero-length segments ``(p, p)``.
    """
    p0_list: list[np.ndarray] = []
    p1_list: list[np.ndarray] = []
    for s in strokes:
        pts = np.asarray(s, dtype=np.float64)
        if pts.ndim != 2 or len(pts) == 0:
            continue
        if len(pts) == 1:
            p0_list.append(pts)
            p1_list.append(pts)
        else:
            p0_list.append(pts[:-1])
            p1_list.append(pts[1:])
    if not p0_list:
        empty_pts = np.zeros((0, 2), dtype=np.float64)
        empty_box = np.zeros((0, 4), dtype=np.float64)
        return empty_pts, empty_pts, empty_box
    p0 = np.concatenate(p0_list, axis=0)
    p1 = np.concatenate(p1_list, axis=0)
    seg_bboxes = np.column_stack([
        np.minimum(p0[:, 0], p1[:, 0]),
        np.minimum(p0[:, 1], p1[:, 1]),
        np.maximum(p0[:, 0], p1[:, 0]),
        np.maximum(p0[:, 1], p1[:, 1]),
    ])
    return p0, p1, seg_bboxes


def _pt_seg_dist_sq(
    px: np.ndarray,
    py: np.ndarray,
    ax: np.ndarray,
    ay: np.ndarray,
    bx: np.ndarray,
    by: np.ndarray,
) -> np.ndarray:
    dx = bx - ax
    dy = by - ay
    l2 = dx * dx + dy * dy
    safe_l2 = np.where(l2 > 1e-30, l2, 1.0)
    t = np.where(l2 > 1e-30, ((px - ax) * dx + (py - ay) * dy) / safe_l2, 0.0)
    t = np.clip(t, 0.0, 1.0)
    cx = ax + t * dx - px
    cy = ay + t * dy - py
    return cx * cx + cy * cy


def _segments_distance_sq(a0: np.ndarray, a1: np.ndarray, b0: np.ndarray, b1: np.ndarray) -> np.ndarray:
    """Exact squared Euclidean distance between paired 2D segments ``(a0->a1, b0->b1)``."""
    ax, ay = a0[:, 0], a0[:, 1]
    bx, by = a1[:, 0], a1[:, 1]
    cx, cy = b0[:, 0], b0[:, 1]
    dx, dy = b1[:, 0], b1[:, 1]

    ux, uy = bx - ax, by - ay
    vx, vy = dx - cx, dy - cy
    c1 = (cx - ax) * uy - (cy - ay) * ux
    c2 = (dx - ax) * uy - (dy - ay) * ux
    c3 = (ax - cx) * vy - (ay - cy) * vx
    c4 = (bx - cx) * vy - (by - cy) * vx
    intersects = ((c1 * c2) < 0.0) & ((c3 * c4) < 0.0)

    d2 = _pt_seg_dist_sq(ax, ay, cx, cy, dx, dy)
    d2 = np.minimum(d2, _pt_seg_dist_sq(bx, by, cx, cy, dx, dy))
    d2 = np.minimum(d2, _pt_seg_dist_sq(cx, cy, ax, ay, bx, by))
    d2 = np.minimum(d2, _pt_seg_dist_sq(dx, dy, ax, ay, bx, by))
    return np.where(intersects, 0.0, d2)


def _min_block_ink_distance(
    segs_a: tuple[np.ndarray, np.ndarray, np.ndarray],
    bbox_a: tuple[float, float, float, float],
    segs_b: tuple[np.ndarray, np.ndarray, np.ndarray],
    bbox_b: tuple[float, float, float, float],
    cutoff: float = math.inf,
) -> float:
    """Exact minimum Euclidean distance between two blocks' strokes, pruned by ``cutoff``."""
    a0, a1, ba = segs_a
    b0, b1, bb = segs_b
    if len(a0) == 0 or len(b0) == 0:
        return math.inf

    # Filter segments to those whose bbox is within cutoff of the partner block's bbox.
    if math.isfinite(cutoff):
        ax0, ay0, ax1, ay1 = bbox_a
        bx0, by0, bx1, by1 = bbox_b
        mask_a = (
            (ba[:, 2] >= bx0 - cutoff) & (ba[:, 0] <= bx1 + cutoff)
            & (ba[:, 3] >= by0 - cutoff) & (ba[:, 1] <= by1 + cutoff)
        )
        mask_b = (
            (bb[:, 2] >= ax0 - cutoff) & (bb[:, 0] <= ax1 + cutoff)
            & (bb[:, 3] >= ay0 - cutoff) & (bb[:, 1] <= ay1 + cutoff)
        )
        if not mask_a.any() or not mask_b.any():
            return cutoff
        a0, a1, ba = a0[mask_a], a1[mask_a], ba[mask_a]
        b0, b1, bb = b0[mask_b], b1[mask_b], bb[mask_b]

    best_sq = cutoff * cutoff if math.isfinite(cutoff) else math.inf
    chunk = 256
    na = len(a0)
    for start in range(0, na, chunk):
        end = min(na, start + chunk)
        ba_c = ba[start:end]
        dx = np.maximum(0.0, np.maximum(ba_c[:, 0:1] - bb[None, :, 2], bb[None, :, 0] - ba_c[:, 2:3]))
        dy = np.maximum(0.0, np.maximum(ba_c[:, 1:2] - bb[None, :, 3], bb[None, :, 1] - ba_c[:, 3:4]))
        lb2 = dx * dx + dy * dy

        if not math.isfinite(best_sq):
            flat_idx = int(np.argmin(lb2))
            i0, j0 = divmod(flat_idx, lb2.shape[1])
            d0 = float(_segments_distance_sq(
                a0[start + i0 : start + i0 + 1],
                a1[start + i0 : start + i0 + 1],
                b0[j0 : j0 + 1],
                b1[j0 : j0 + 1],
            )[0])
            best_sq = d0
            if best_sq <= 0.0:
                return 0.0

        ii, jj = np.nonzero(lb2 < best_sq)
        if len(ii) == 0:
            continue
        d2 = _segments_distance_sq(a0[start + ii], a1[start + ii], b0[jj], b1[jj])
        cur = float(d2.min())
        if cur < best_sq:
            best_sq = cur
            if best_sq <= 0.0:
                return 0.0

    return math.sqrt(best_sq) if math.isfinite(best_sq) else math.inf


def measure_ink_overlaps(
    blocks: Sequence[PlacedBlock],
    *,
    min_distance_pt: float = 0.5,
    worst_k: int = 5,
) -> InkOverlapMetrics:
    """Measure true ink-to-ink overlaps between distinct non-exempt blocks on each page.

    Computes the exact minimum Euclidean distance between strokes (segments) of
    every non-exempt pair of blocks on the same page, counts pairs strictly below
    ``min_distance_pt``, and reports the global minimum distance plus the
    ``worst_k`` closest pairs.
    """
    by_page: dict[int, list[PlacedBlock]] = {}
    for blk in blocks:
        if blk.strokes:
            by_page.setdefault(blk.page, []).append(blk)

    # Collect all non-exempt same-page pairs with their exact bbox lower bound.
    candidates: list[tuple[float, int, PlacedBlock, PlacedBlock]] = []
    for page_idx in sorted(by_page):
        page_blocks = by_page[page_idx]
        n = len(page_blocks)
        for i in range(n):
            a = page_blocks[i]
            for j in range(i + 1, n):
                b = page_blocks[j]
                if is_intentional_overlap(a, b):
                    continue
                lb = _bbox_distance(a.bbox, b.bbox)
                candidates.append((lb, page_idx, a, b))

    if not candidates:
        return InkOverlapMetrics(
            count=0,
            min_distance_pt=math.inf,
            threshold_pt=float(min_distance_pt),
            worst_pairs=(),
            violations=(),
        )

    candidates.sort(key=lambda item: item[0])
    seg_cache: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    def get_segs(blk: PlacedBlock) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        key = id(blk)
        cached = seg_cache.get(key)
        if cached is None:
            cached = _strokes_to_segments(blk.strokes)
            seg_cache[key] = cached
        return cached

    evaluated: list[InkOverlapPair] = []
    k_keep = max(int(worst_k), 1)
    thresh = float(min_distance_pt)
    kth_dist = math.inf

    for lb, page_idx, a, b in candidates:
        cutoff = max(thresh, kth_dist)
        if len(evaluated) >= k_keep and lb >= cutoff + 1e-12:
            break
        segs_a = get_segs(a)
        segs_b = get_segs(b)
        if len(segs_a[0]) == 0 or len(segs_b[0]) == 0:
            continue
        dist = _min_block_ink_distance(
            segs_a, a.bbox, segs_b, b.bbox,
            cutoff=cutoff + 1e-9 if math.isfinite(cutoff) else math.inf,
        )
        if not math.isfinite(dist):
            continue
        # Only keep pairs that either violate the threshold or improve the top-k worst list.
        if dist < thresh or len(evaluated) < k_keep or dist < kth_dist:
            evaluated.append(
                InkOverlapPair(
                    page=page_idx + 1,
                    kind_a=_block_tag(a),
                    kind_b=_block_tag(b),
                    distance_pt=float(dist),
                    bbox_a=a.bbox,
                    bbox_b=b.bbox,
                )
            )
            evaluated.sort(key=lambda p: (p.distance_pt, p.page, p.kind_a, p.kind_b))
            if len(evaluated) >= k_keep:
                kth_dist = evaluated[k_keep - 1].distance_pt

    violations = tuple(p for p in evaluated if p.distance_pt < thresh - 1e-12)
    worst = tuple(evaluated[:k_keep])
    min_dist = worst[0].distance_pt if worst else math.inf
    return InkOverlapMetrics(
        count=len(violations),
        min_distance_pt=float(min_dist),
        threshold_pt=thresh,
        worst_pairs=worst,
        violations=violations,
    )


def measure_overlaps(
    blocks: Sequence[PlacedBlock],
    *,
    min_overlap_pt: float = 1.0,
) -> OverlapMetrics:
    """Find pairs of distinct non-exempt blocks on the same page with bbox overlap > ``min_overlap_pt``."""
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
                if is_intentional_overlap(a, b):
                    continue
                bx0, by0, bx1, by1 = b.bbox
                ox = min(ax1, bx1) - max(ax0, bx0)
                oy = min(ay1, by1) - max(ay0, by0)
                if ox > min_overlap_pt and oy > min_overlap_pt:
                    depth = min(ox, oy)
                    max_ov = max(max_ov, depth)
                    events.append(
                        OverlapEvent(
                            page=page_idx + 1,
                            kind_a=_block_tag(a),
                            kind_b=_block_tag(b),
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
    """Measure line-start baseline grid deviations and line slopes separately."""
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

    slopes_rad = np.asarray(
        [float(b.slope) if isinstance(b, LineBaseline) else 0.0 for b in baselines],
        dtype=np.float64,
    )
    slopes_deg = np.degrees(np.arctan(slopes_rad))
    abs_deg = np.abs(slopes_deg)
    return BaselineMetrics(
        line_count=len(ys),
        within_limit_count=within,
        within_limit_share=within / len(ys),
        median_deviation_ratio=float(np.median(devs)),
        p99_deviation_ratio=float(np.percentile(devs, 99)),
        max_deviation_ratio=float(np.max(devs)),
        max_deviation_limit=float(max_deviation_ratio),
        median_abs_slope_deg=float(np.median(abs_deg)),
        p95_abs_slope_deg=float(np.percentile(abs_deg, 95)),
        max_abs_slope_deg=float(np.max(abs_deg)),
        std_slope_deg=float(np.std(slopes_deg)),
        max_abs_slope_rad=float(np.max(np.abs(slopes_rad))),
    )


def measure_layout(
    pages: Sequence[Page],
    layout_info: LayoutInfo,
    *,
    margin_tolerance_pt: float = 1.0,
    include_margin_jitter: bool = True,
    min_page_edge_pt: float = 6.0,
    min_ink_distance_pt: float = 0.5,
    min_overlap_pt: float = 1.0,
    max_baseline_deviation_ratio: float = 0.15,
) -> LayoutMetrics:
    """Compute all Group 4 layout geometry metrics."""
    return LayoutMetrics(
        margins=measure_margins(
            pages,
            layout_info.options,
            tolerance_pt=margin_tolerance_pt,
            include_margin_jitter=include_margin_jitter,
            min_page_edge_pt=min_page_edge_pt,
            blocks=layout_info.blocks,
        ),
        ink_overlaps=measure_ink_overlaps(layout_info.blocks, min_distance_pt=min_ink_distance_pt),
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
