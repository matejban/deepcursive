"""Personal style packs: from a filled-in template to a symbol bank.

``deepcursive build-style filled.pdf --template template.json --name NAME``:

1. reads the pen strokes of the reMarkable export (:mod:`deepcursive.remarkable`);
2. finds the registration marks of every page, which give the page number,
   check the template id and map the export back onto template coordinates
   (any scaling/offset of the tablet is undone);
3. gives every stroke to the cell that contains most of its length (strokes
   outside every cell are reported as stray);
4. normalizes the ink of every cell exactly like the generic bank normalizes
   MathWriting symbols (:func:`deepcursive.symbols.normalize_ink`);
5. writes ``<data>/styles/NAME/`` (``bank.npz`` + ``meta.json``, the format
   of the generic bank) with ``report.json`` and ``variants.json``.

A pack is used with ``render --style NAME``; symbols the pack lacks come from
the generic bank (:func:`load_style`).
"""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from .glyphs import GlyphWriter, Jitter
from .ink import Ink
from .paths import data_dir
from .remarkable import DEFAULT_MIN_WIDTH, FillShape, PdfPage, luminance, read_pdf
from .symbols import (
    BANK_VERSION,
    Symbol,
    SymbolBank,
    SymbolBankUnavailable,
    default_bank,
    normalize_ink,
    resample,
    shape_descriptor,
    style_dir,
)
from .template import (
    TEMPLATE_VERSION,
    VERSION_BIT,
    Cell,
    Template,
    TemplateError,
    decode_page_code,
    load_template,
)

GENERIC = "generic"
NUM_GENERIC_STYLES = 5
GENERIC_STYLES: tuple[str, ...] = tuple(f"generic-{i}" for i in range(1, NUM_GENERIC_STYLES + 1))
MIN_GENERIC_VARIANTS = 4
MAX_GENERIC_VARIANTS = 6
RESERVED = frozenset({"generic", "generic-excerpt", *GENERIC_STYLES})
_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")

# A cell's ink is "touching the border" closer than this to an edge (pt).
_BORDER_MARGIN = 0.8


class StyleError(RuntimeError):
    """A style pack cannot be built or loaded."""


# ==========================================================================
# Registration
# ==========================================================================

Affine = np.ndarray  # 2 x 3: [x', y'] = A @ [x, y, 1]


def fit_affine(src: np.ndarray, dst: np.ndarray) -> Affine:
    """Least-squares affine map ``src -> dst`` (both ``(N, 2)``, N >= 3)."""
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    X = np.concatenate([src, np.ones((len(src), 1))], axis=1)
    sol, *_ = np.linalg.lstsq(X, dst, rcond=None)
    return sol.T


def apply_affine(A: Affine, pts: np.ndarray) -> np.ndarray:
    pts = np.asarray(pts, dtype=np.float64)
    return pts @ A[:, :2].T + A[:, 2]


def invert_affine(A: Affine) -> Affine:
    M = np.linalg.inv(A[:, :2])
    return np.concatenate([M, -(M @ A[:, 2])[:, None]], axis=1)


@dataclass
class _Square:
    cx: float
    cy: float
    size: float


def _squares(fills: Sequence[FillShape], page_w: float, page_h: float) -> list[_Square]:
    """Dark filled squares small enough to be registration marks.

    A page background (often a white page-sized ``re f``) or any other large
    or light rectangle is not a mark.
    """
    limit = 0.05 * max(page_w, page_h)
    out = []
    for f in fills:
        if not f.is_rectangle() or luminance(f.color) > 0.5:
            continue
        x0, y0, x1, y1 = f.bbox()
        w, h = x1 - x0, y1 - y0
        if w <= 0 or h <= 0 or not (0.75 <= w / h <= 1.33):
            continue
        size = float(np.sqrt(w * h))
        if size > limit:
            continue
        out.append(_Square(0.5 * (x0 + x1), 0.5 * (y0 + y1), size))
    return out


# Template corner marks (Mark.index: 0 TL, 1 TR, 2 BL, 3 BR) in clockwise order.
_CLOCKWISE = (0, 1, 3, 2)


def _page_corners(squares: Sequence[_Square], W: float, H: float) -> dict[int, _Square]:
    """Corner marks of an export page by page corner (0 TL, 1 TR, 2 BR, 3 BL).

    In each quarter of the page the square nearest the page corner is a
    corner mark only if it is about as large as the largest of the four:
    row marks and code bits are 3/5 of a corner mark, so a cropped corner is
    reported missing instead of being replaced by a smaller mark.
    """
    nearest: dict[int, _Square] = {}
    for k, (tx, ty) in enumerate(((0.0, 0.0), (W, 0.0), (W, H), (0.0, H))):
        quarter = [s for s in squares if (s.cx < 0.5 * W) == (tx == 0.0) and (s.cy < 0.5 * H) == (ty == 0.0)]
        if quarter:
            nearest[k] = min(quarter, key=lambda s: (s.cx - tx) ** 2 + (s.cy - ty) ** 2)
    if not nearest:
        return {}
    big = max(s.size for s in nearest.values())
    return {k: s for k, s in nearest.items() if s.size >= 0.8 * big}


def _similarity_like(A: Affine, max_aniso: float = 1.06) -> bool:
    """Uniform scale + rotation (+ shift), no mirror: what a tablet can do."""
    M = A[:, :2]
    if np.linalg.det(M) <= 0:
        return False
    sv = np.linalg.svd(M, compute_uv=False)
    return bool(sv[1] > 0 and sv[0] / sv[1] <= max_aniso and 0.2 < float(np.sqrt(sv[0] * sv[1])) < 5.0)


@dataclass
class PageRegistration:
    export_page: int
    template_page: int
    to_template: Affine  # export coordinates -> template coordinates
    marks_found: int
    registered: bool  # False: no marks, page order and identity assumed
    residual: float = 0.0  # RMS error of the mark fit (pt)
    rotation: int = 0  # how the template is turned on the export page (degrees, clockwise)
    repaired_bit: int = -1  # a missing/extra page-code mark that the check repaired


def _read_code(A: Affine, squares: Sequence[_Square], tpl: Template):
    """Bits of the page code under the map ``A`` (template -> export)."""
    g = tpl.geometry
    scale = float(np.sqrt(abs(np.linalg.det(A[:, :2]))))
    tol = 0.45 * g.code_pitch * scale

    def present(center, size):
        p = apply_affine(A, np.array([center]))[0]
        best, best_d = None, tol
        for s in squares:
            d = float(np.hypot(s.cx - p[0], s.cy - p[1]))
            if d < best_d and 0.5 * size * scale <= s.size <= 1.6 * size * scale:
                best, best_d = s, d
        return best

    value = 0
    matched: list[tuple[tuple[float, float], tuple[float, float]]] = []
    for bit in range(g.code_bits):
        x = g.code_left + bit * g.code_pitch + 0.5 * g.code_mark
        y = g.code_top + 0.5 * g.code_mark
        s = present((x, y), g.code_mark)
        if s is not None:
            value |= 1 << bit
            matched.append(((x, y), (s.cx, s.cy)))
    return value, matched, present


def register_page(page: PdfPage, tpl: Template) -> PageRegistration | None:
    """Locate the template page in an export page from its marks.

    The template may be turned by any multiple of 90 degrees on the export
    page (content rotated with or without a matching ``/Rotate``): every
    rotation whose corner map is a similarity is tried and the one whose page
    code decodes (with its check) is used.

    Returns ``None`` if the page has no registration marks (fewer than three
    corner marks). Raises :class:`TemplateError` if the marks say the page
    belongs to another template, or if the page code cannot be read.
    """
    W, H = page.width, page.height
    squares = _squares(page.fills, W, H)
    corners = _page_corners(squares, W, H)
    if len(corners) < 3:
        return None
    tcorner = {m.index: m.center for m in tpl.marks_on(0, "corner")}  # same on every page
    found = []  # (rotation, A, corner pairs, decoded, code matches, present)
    for rot in range(4):
        src, dst = [], []
        for k in range(4):
            q = (k + rot) % 4
            if q in corners:
                src.append(tcorner[_CLOCKWISE[k]])
                dst.append((corners[q].cx, corners[q].cy))
        A = fit_affine(np.array(src), np.array(dst))
        if not _similarity_like(A):
            continue
        fit = apply_affine(A, np.array(src)) - np.array(dst)
        if float(np.abs(fit).max()) > 0.02 * max(W, H):
            continue  # four squares that are not the corners of the template
        value, matched, present = _read_code(A, squares, tpl)
        found.append((rot, A, (src, dst), decode_page_code(value), matched, present, value))
    if not found:
        return None
    # A repaired code is only believed if it names this template and one of
    # its pages: with 5 check bits most random strips are one bit away from
    # some code.
    good = [f for f in found if f[3] is not None and f[3][1] == tpl.id_bits and f[3][0] < tpl.num_pages]
    if not good:
        other = [f[3] for f in found if f[3] is not None and f[3][2] < 0]
        if other:
            raise TemplateError(
                f"page {page.index + 1} of the filled PDF was printed from another template or an older "
                f"template version (its marks encode template bits {other[0][1]:#05x}, {tpl.id} has "
                f"{tpl.id_bits:#05x}); use the template.json that was generated together with the "
                "filled-in PDF, or print a new template with 'deepcursive template'"
            )
        if not any(f[6] >> VERSION_BIT & 1 for f in found):
            raise TemplateError(
                f"page {page.index + 1} of the filled PDF was printed from an older template version "
                f"(its page code has no version mark; this DeepCursive reads template version "
                f"{TEMPLATE_VERSION}); print a new template with 'deepcursive template' and fill that in"
            )
        raise TemplateError(
            f"the page code of page {page.index + 1} of the filled PDF cannot be read: several of its "
            "marks are missing, or the page is from another template; use the template.json made "
            "with the filled-in PDF"
        )
    # Intact codes before repaired ones (an upside-down page reads no code).
    rot, A, (src, dst), (page_no, _, repaired), matched, present, _ = min(good, key=lambda f: f[3][2] >= 0)
    matched_src = list(src) + [a for a, _ in matched]
    matched_dst = list(dst) + [b for _, b in matched]
    if repaired >= 0:  # an extra square at a code position is not a mark
        g = tpl.geometry
        xr = g.code_left + repaired * g.code_pitch + 0.5 * g.code_mark
        keep = [i for i, p in enumerate(matched_src) if i < len(src) or abs(p[0] - xr) > 1e-6]
        matched_src = [matched_src[i] for i in keep]
        matched_dst = [matched_dst[i] for i in keep]
    for m in tpl.marks_on(page_no, "row"):
        s = present(m.center, m.x1 - m.x0)
        if s is not None:
            matched_src.append(m.center)
            matched_dst.append((s.cx, s.cy))
    A = fit_affine(np.array(matched_src), np.array(matched_dst))
    resid = apply_affine(A, np.array(matched_src)) - np.array(matched_dst)
    rms = float(np.sqrt((resid**2).sum(axis=1).mean()))
    return PageRegistration(page.index, page_no, invert_affine(A), len(matched_src), True, rms,
                            90 * rot, repaired)


# ==========================================================================
# Assignment of strokes to cells
# ==========================================================================


def _samples(points: np.ndarray, step: float = 0.5) -> tuple[np.ndarray, np.ndarray]:
    """Points along a polyline and the length each one stands for."""
    if len(points) == 1:
        return points.copy(), np.ones(1)
    seg = np.diff(points, axis=0)
    seglen = np.hypot(seg[:, 0], seg[:, 1])
    if seglen.sum() < 1e-9:
        return points[:1].copy(), np.ones(1)
    out, w = [], []
    for p, d, L in zip(points[:-1], seg, seglen):
        if L < 1e-12:
            continue
        n = max(1, int(np.ceil(L / step)))
        t = (np.arange(n) + 0.5) / n
        out.append(p + t[:, None] * d)
        w.append(np.full(n, L / n))
    return np.concatenate(out), np.concatenate(w)


@dataclass
class CellInk:
    cell: Cell
    strokes: list[np.ndarray] = field(default_factory=list)  # template coordinates
    flags: list[str] = field(default_factory=list)

    @property
    def empty(self) -> bool:
        return not self.strokes


@dataclass
class StrayStroke:
    export_page: int
    bbox: tuple[float, float, float, float]  # template coordinates


def assign_strokes(
    strokes: Sequence[np.ndarray], cells: Sequence[Cell]
) -> tuple[dict[int, list[int]], list[int]]:
    """Stroke index lists per cell index, and stray strokes.

    ``strokes`` are in writing order. A stroke belongs to the cell that
    holds most of its length, if at least half of its length is inside the
    cells (a scribble in the margin that grazes a cell is stray). A short
    stroke just above a cell's top border (the dot of i, the accent of Č
    written high) or reaching into it from the cell beside is that cell's if
    the cell's other ink is nearer to it than the ink of the cell it is in.
    """
    boxes = np.array([c.box for c in cells], dtype=np.float64).reshape(-1, 4)
    owner: list[int] = []
    shares: list[np.ndarray] = []
    for pts in strokes:
        if len(boxes) == 0:
            owner.append(-1)
            continue
        smp, w = _samples(np.asarray(pts, dtype=np.float64))
        inside = (
            (smp[:, None, 0] >= boxes[None, :, 0]) & (smp[:, None, 0] < boxes[None, :, 2])
            & (smp[:, None, 1] >= boxes[None, :, 1]) & (smp[:, None, 1] < boxes[None, :, 3])
        )
        score = (inside * w[:, None]).sum(axis=0) / max(float(w.sum()), 1e-12)
        best = int(np.argmax(score))
        owner.append(best if score.sum() >= 0.5 and score[best] > 0.0 else -1)
        shares.append(score)
    # Dots and accents that went over a border of their cell. When a short
    # stroke shares its cell with other ink, compare its distance to the ink of
    # the cell below (near the top border) or beside (when crossing the border)
    # against its own cell's other ink. When it is the ONLY stroke of its cell
    # (or stray above row 0), distinguish a standalone short symbol (comma,
    # period, dash, c, o) from an accent/dot belonging to a neighbour's body:
    # move down only when it sits below the upper baseline near the lower top
    # border and within 2*x_height of the lower ink, and move sideways only
    # when a substantial share crosses into the neighbour (or <50% is in its
    # own cell) within x_height of the neighbour's ink.
    pts_all = [np.asarray(p, dtype=np.float64) for p in strokes]
    members: dict[int, list[int]] = {}
    for i, o in enumerate(owner):
        if o >= 0:
            members.setdefault(o, []).append(i)
    index = {(c.page, c.row, c.col): i for i, c in enumerate(cells)}
    top_cells = [i for i, c in enumerate(cells) if (c.page, c.row - 1, c.col) not in index]

    def gap(i: int, j: int) -> float:
        others = [pts_all[k] for k in members.get(j, []) if k != i]
        if not others:
            return float("inf")
        other = np.concatenate(others)
        d = np.hypot(*(pts_all[i][:, None, :] - other[None, :, :]).transpose(2, 0, 1))
        return float(d.min())

    moved = list(owner)
    for i, pts in enumerate(pts_all):
        if len(pts) == 0:
            continue
        ext = float(np.ptp(pts, axis=0).max())
        (x0, y0), (x1, y1) = pts.min(axis=0), pts.max(axis=0)
        cx = 0.5 * (x0 + x1)
        o = owner[i]
        if o < 0:
            best_j, best_g = -1, float("inf")
            for j in top_cells:
                d = cells[j]
                if ext > 0.8 * d.x_height or not (d.x0 <= cx < d.x1):
                    continue
                if d.y0 - 0.5 * d.x_height <= y1 <= d.y0 + 0.5 * d.x_height:
                    g = gap(i, j)
                    if g < best_g and g <= 2.0 * d.x_height:
                        best_j, best_g = j, g
            if best_j >= 0:
                moved[i] = best_j
            continue
        c = cells[o]
        if ext > 0.8 * c.x_height:
            continue
        has_other = len(members.get(o, [])) > 1
        best_j = o
        best_g = gap(i, o) if has_other else float("inf")
        j = index.get((c.page, c.row + 1, c.col))
        if j is not None:
            d = cells[j]
            if d.x0 <= cx < d.x1:
                if has_other:
                    near_top = d.y0 - 0.2 * (d.y1 - d.y0) <= y1 <= d.y0 + 0.5 * d.x_height
                    max_g = float("inf")
                else:
                    near_top = y0 > c.baseline and d.y0 - 0.5 * d.x_height <= y1 <= d.y0 + 0.5 * d.x_height
                    max_g = 2.0 * d.x_height
                if near_top:
                    g = gap(i, j)
                    if g < best_g and g <= max_g:
                        best_j, best_g = j, g
        for dc in (-1, 1):
            j = index.get((c.page, c.row, c.col + dc))
            if j is None or shares[i][j] <= 0.0:
                continue
            if has_other:
                max_g = float("inf")
            elif shares[i][j] >= 0.2 or shares[i][o] < 0.5:
                max_g = cells[j].x_height
            else:
                continue
            g = gap(i, j)
            if g < best_g and g <= max_g:
                best_j, best_g = j, g
        moved[i] = best_j
    owner = moved
    per_cell: dict[int, list[int]] = {}
    stray: list[int] = []
    for i, o in enumerate(owner):
        if o < 0:
            stray.append(i)
        else:
            per_cell.setdefault(o, []).append(i)
    return per_cell, stray


# ==========================================================================
# Build
# ==========================================================================


@dataclass
class BuildReport:
    name: str
    template_id: str
    source: str
    pages_in_pdf: int
    template_pages: int
    missing_pages: list[int]  # template pages (1-based) absent from the PDF
    unregistered_pages: list[int]  # export pages (1-based) without marks
    symbols_total: int
    symbols_found: int
    variants: dict[str, int]  # label -> variants in the bank
    empty_cells: list[str]
    suspicious: list[dict]  # {"cell", "label", "reasons", "excluded"}
    stray_strokes: list[dict]
    missing_symbols: list[str]
    habits: dict[str, int]
    cells_total: int
    cells_filled: int
    warnings: list[str] = field(default_factory=list)
    merged_symbols: int | None = None
    merged_variants: int | None = None

    def to_json(self) -> dict:
        return asdict(self)

    def summary(self) -> str:
        lines = [
            f"style '{self.name}' from {self.source} (template {self.template_id})",
            f"  symbols: {self.symbols_found} of {self.symbols_total} found, "
            f"{sum(self.variants.values())} variants "
            f"(cells: {self.cells_filled} filled of {self.cells_total})",
        ]
        if self.merged_symbols is not None and self.merged_variants is not None:
            lines.append(f"  merged total: {self.merged_symbols} symbols, {self.merged_variants} variants")
        if self.missing_pages:
            lines.append(f"  missing template pages: {', '.join(map(str, self.missing_pages))}")
        if self.unregistered_pages:
            lines.append("  pages without registration marks (assumed in order, unscaled): "
                         + ", ".join(map(str, self.unregistered_pages)))
        few = {k: v for k, v in self.variants.items() if v < 8}
        if few:
            lines.append("  symbols with fewer than 8 variants: "
                         + " ".join(f"{k}:{v}" for k, v in sorted(few.items())))
        if self.missing_symbols:
            lines.append(f"  symbols without any ink (the generic hand is used): {' '.join(self.missing_symbols)}")
        if self.habits:
            lines.append("  habit variants added: " + ", ".join(f"{k} ({v})" for k, v in self.habits.items()))
        lines.append(f"  empty cells: {len(self.empty_cells)}")
        if self.suspicious:
            lines.append(f"  suspicious cells: {len(self.suspicious)}")
            for s in self.suspicious:
                ex = " [left out]" if s["excluded"] else ""
                lines.append(f"    {s['cell']} {s['label']!r}: {', '.join(s['reasons'])}{ex}")
        if self.stray_strokes:
            lines.append(f"  strokes outside every cell (ignored): {len(self.stray_strokes)}")
        for w in self.warnings:
            lines.append(f"  warning: {w}")
        return "\n".join(lines)


def check_style_name(name: str) -> None:
    if not _NAME_RE.match(name or ""):
        raise StyleError(f"invalid style name {name!r}: use letters, digits, '-', '_' or '.'")
    if name in RESERVED:
        raise StyleError(f"'{name}' is reserved for the generic style")


def _flag_cells(inks: list[CellInk]) -> None:
    """Mark suspicious cells: ink at the border, odd stroke counts."""
    by_label: dict[tuple[str, str], list[CellInk]] = {}
    for ci in inks:
        if not ci.empty:
            by_label.setdefault((ci.cell.label, ci.cell.habit), []).append(ci)
    for ci in inks:
        if ci.empty:
            continue
        x0, y0, x1, y1 = ci.cell.box
        pts = np.concatenate(ci.strokes, axis=0)
        (px0, py0), (px1, py1) = pts.min(axis=0), pts.max(axis=0)
        out = max(x0 - px0, y0 - py0, px1 - x1, py1 - y1)
        if out > 0.3:
            ci.flags.append("ink crosses the cell border")
        elif out > -_BORDER_MARGIN:
            ci.flags.append("ink touches the cell border")
    for group in by_label.values():
        counts = [len(ci.strokes) for ci in group]
        median = float(np.median(counts))
        for ci in group:
            n = len(ci.strokes)
            if n >= 2 * median + 3:  # e.g. a crossed-out attempt: left out
                ci.flags.append(f"far too many strokes ({n}, usual {median:g})")
            elif n >= median + max(2.0, median):
                ci.flags.append(f"too many strokes ({n}, usual {median:g})")
            elif median >= 2 and n <= median / 2:
                ci.flags.append(f"too few strokes ({n}, usual {median:g})")


def build_style(
    filled_pdf: str | Path | bytes,
    template: Template | str | Path,
    name: str,
    *,
    out_dir: str | Path | None = None,
    min_width: float = DEFAULT_MIN_WIDTH,
    overwrite: bool = False,
    merge: bool = False,
    keep_suspicious: bool = False,
) -> tuple[SymbolBank, BuildReport]:
    """Build (or extend with ``merge=True``) a personal style pack from a filled-in template."""
    check_style_name(name)
    if overwrite and merge:
        raise StyleError("cannot use both --force and --merge")
    tpl = template if isinstance(template, Template) else load_template(template)
    out = Path(out_dir) if out_dir is not None else style_dir(name)
    if merge:
        if not (out / "bank.npz").is_file():
            raise StyleError(f"style '{name}' does not exist in {out}; omit --merge to create it")
    elif (out / "bank.npz").exists() and not overwrite:
        raise StyleError(f"style '{name}' already exists in {out}; use --force to replace it or --merge to add to it")
    pages = read_pdf(filled_pdf)
    source_name = "<bytes>" if isinstance(filled_pdf, (bytes, bytearray)) else Path(filled_pdf).name
    warnings: list[str] = []

    # 1. Registration: which template page is each export page.
    regs: list[PageRegistration] = []
    unregistered: list[PdfPage] = []
    for page in pages:
        reg = register_page(page, tpl)
        if reg is None:
            unregistered.append(page)
        else:
            regs.append(reg)
    if regs and unregistered:
        warnings.append(f"{len(unregistered)} page(s) without registration marks were ignored")
    elif unregistered:
        # No marks anywhere (e.g. the background was flattened): assume the
        # pages are the template pages in order and only scaled.
        g = tpl.geometry
        for page in unregistered[: tpl.num_pages]:
            sx, sy = g.page_width / max(page.width, 1e-6), g.page_height / max(page.height, 1e-6)
            if abs(sx / sy - 1.0) > 0.03:
                raise StyleError(f"page {page.index + 1} has no registration marks and a different "
                                 "shape than the template; cannot place its cells")
            A = np.array([[sx, 0.0, 0.0], [0.0, sy, 0.0]])
            regs.append(PageRegistration(page.index, page.index, A, 0, False))
        if len(pages) > tpl.num_pages:
            warnings.append(f"the PDF has {len(pages)} pages, the template {tpl.num_pages}; extra pages ignored")
        warnings.append("no registration marks found: pages assumed to be the template pages in order")
    for reg in regs:
        if reg.repaired_bit >= 0:
            warnings.append(f"page {reg.export_page + 1}: one mark of the page code was missing or extra "
                            f"(bit {reg.repaired_bit}); repaired by the check bits")
    seen: dict[int, PageRegistration] = {}
    for reg in regs:
        if reg.template_page in seen:
            warnings.append(f"template page {reg.template_page + 1} appears twice in the PDF "
                            f"(pages {seen[reg.template_page].export_page + 1} and {reg.export_page + 1}); "
                            "the first one is used")
            continue
        seen[reg.template_page] = reg
    missing_pages = [p + 1 for p in range(tpl.num_pages) if p not in seen]

    # 2. Strokes -> cells.
    inks: dict[tuple[int, int, int], CellInk] = {
        (c.page, c.row, c.col): CellInk(c) for c in tpl.cells
    }
    stray: list[dict] = []
    for tpage, reg in sorted(seen.items()):
        page = pages[reg.export_page]
        # Never the template's own lines, whatever --min-width says.
        scale = 1.0 / float(np.sqrt(abs(np.linalg.det(reg.to_template[:, :2]))))
        pen = page.pen_strokes(max(min_width, 1.25 * tpl.geometry.hairline * scale))
        strokes = [apply_affine(reg.to_template, s.points) for s in pen]
        cells = tpl.cells_on(tpage)
        per_cell, stray_idx = assign_strokes(strokes, cells)
        for ci, idx in per_cell.items():
            c = cells[ci]
            inks[(c.page, c.row, c.col)].strokes.extend(strokes[i] for i in idx)
        for i in stray_idx:
            (x0, y0), (x1, y1) = strokes[i].min(axis=0), strokes[i].max(axis=0)
            stray.append({"page": reg.export_page + 1,
                          "bbox": [round(float(v), 2) for v in (x0, y0, x1, y1)]})

    all_inks = list(inks.values())
    _flag_cells(all_inks)

    # 3. Normalize into a bank.
    symbols: dict[str, list[Symbol]] = {}
    variant_info: list[dict] = []
    suspicious: list[dict] = []
    empty_cells: list[str] = []
    habits: Counter = Counter()
    filled = 0
    for ci in all_inks:
        c = ci.cell
        if c.page + 1 in missing_pages:
            continue
        if ci.empty:
            empty_cells.append(c.key)
            continue
        filled += 1
        exclude = any(f.startswith("far too many") for f in ci.flags) and not keep_suspicious
        if ci.flags:
            suspicious.append({"cell": c.key, "label": c.label, "reasons": list(ci.flags), "excluded": exclude})
        if exclude:
            continue
        key = f"{tpl.id}-{c.key}" if merge else c.key
        source = f"{key}" + (f":{c.habit}" if c.habit else "")
        sym = normalize_ink(Ink([s.astype(np.float32) for s in ci.strokes]), c.label, source=source)
        if sym is None:
            continue
        symbols.setdefault(c.label, []).append(sym)
        if c.habit:
            habits[c.habit] += 1
        pts = np.concatenate(ci.strokes, axis=0)
        (xmin, ymin), (xmax, ymax) = pts.min(axis=0), pts.max(axis=0)
        size = max(float(xmax - xmin), float(ymax - ymin), 1e-6)
        variant_info.append({
            "label": c.label, "source": source, "cell": c.key, "strokes": len(ci.strokes),
            "size_pt": round(size, 3),
            # Where the guides are, in the normalized frame of the symbol.
            "baseline": round((c.baseline - float(ymin)) / size, 4),
            "x_height": round(c.x_height / size, 4),
        })

    bank = SymbolBank(symbols, name=name)
    labels_in_template = list(dict.fromkeys(s.label for s in tpl.symbols if not s.optional))
    report = BuildReport(
        name=name,
        template_id=tpl.id,
        source=source_name,
        pages_in_pdf=len(pages),
        template_pages=tpl.num_pages,
        missing_pages=missing_pages,
        unregistered_pages=[p.index + 1 for p in unregistered],
        symbols_total=len(labels_in_template),
        symbols_found=sum(1 for lab in labels_in_template if lab in bank),
        variants={lab: len(bank.variants(lab)) for lab in bank.labels()},
        empty_cells=empty_cells,
        suspicious=suspicious,
        stray_strokes=stray,
        missing_symbols=[lab for lab in labels_in_template if lab not in bank],
        habits=dict(habits),
        cells_total=len(tpl.cells),
        cells_filled=filled,
        warnings=warnings,
    )
    if len(bank) == 0:
        raise StyleError("no handwriting found in any template cell; is this the filled-in export?\n"
                         + report.summary())

    # 4. Write (or merge into) the pack.
    if merge:
        old_bank = SymbolBank.load(out / "bank.npz", name=name)
        old_variants = (
            json.loads((out / "variants.json").read_text(encoding="utf-8"))
            if (out / "variants.json").is_file()
            else []
        )
        old_meta = (
            json.loads((out / "meta.json").read_text(encoding="utf-8"))
            if (out / "meta.json").is_file()
            else {}
        )
        old_rep = (
            json.loads((out / "report.json").read_text(encoding="utf-8"))
            if (out / "report.json").is_file()
            else {}
        )
        merged_symbols: dict[str, list[Symbol]] = {
            lab: list(old_bank.variants(lab)) for lab in old_bank.labels()
        }
        existing_sources = {v.source for vs in merged_symbols.values() for v in vs}
        max_num: dict[str, int] = {}
        for v in old_variants:
            lab = v.get("label", "")
            max_num[lab] = max(max_num.get(lab, 0), int(v.get("number", 0)))
        for lab, new_vs in symbols.items():
            dst = merged_symbols.setdefault(lab, [])
            for sym in new_vs:
                if sym.source not in existing_sources:
                    dst.append(sym)
                    existing_sources.add(sym.source)
        merged_variants = list(old_variants)
        seen_vsrc = {v.get("source") for v in old_variants}
        for v in variant_info:
            if v["source"] in seen_vsrc:
                continue
            lab = v["label"]
            max_num[lab] = max_num.get(lab, 0) + 1
            merged_variants.append({
                **v,
                "number": max_num[lab],
                "flags": [],
                "reasons": [],
            })
            seen_vsrc.add(v["source"])
        bank = SymbolBank(merged_symbols, name=name)
        report.merged_symbols = len(bank.labels())
        report.merged_variants = len(bank)
        bank.save(out / "bank.npz")
        meta = {
            **old_meta,
            "version": BANK_VERSION,
            "kind": "personal",
            "name": name,
            "symbols": len(bank.labels()),
            "variants": len(bank),
            "source_size_unit": "pt",
            "license": "personal handwriting of the pack's author; not derived from MathWriting",
        }
        merged_templates = list(old_meta.get("merged_templates", []))
        if tpl.id not in merged_templates:
            merged_templates.append(tpl.id)
        meta["merged_templates"] = merged_templates
        rep_out = {
            **old_rep,
            "name": name,
            "symbols": len(bank.labels()),
            "variants": len(bank),
            "per_symbol": {lab: len(bank.variants(lab)) for lab in bank.labels()},
            "pruned": old_rep.get("pruned", []),
            "merged": list(old_rep.get("merged", [])) + [report.to_json()],
        }
        (out / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        (out / "report.json").write_text(json.dumps(rep_out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        (out / "variants.json").write_text(json.dumps(merged_variants, indent=1, ensure_ascii=False) + "\n",
                                           encoding="utf-8")
        return bank, report

    if out.exists() and overwrite:
        for fname in ("bank.npz", "meta.json", "report.json", "variants.json"):
            (out / fname).unlink(missing_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    bank.save(out / "bank.npz")
    meta = {
        "version": BANK_VERSION,
        "kind": "personal",
        "name": name,
        "template_id": tpl.id,
        "source": source_name,
        "symbols": len(bank.labels()),
        "variants": len(bank),
        "source_size_unit": "pt",
        "license": "personal handwriting of the pack's author; not derived from MathWriting",
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (out / "report.json").write_text(json.dumps(report.to_json(), indent=1, ensure_ascii=False) + "\n",
                                     encoding="utf-8")
    (out / "variants.json").write_text(json.dumps(variant_info, indent=1, ensure_ascii=False) + "\n",
                                       encoding="utf-8")
    return bank, report


# ==========================================================================
# Clustered generic styles (generic-1 .. generic-N)
# ==========================================================================

_FEATURE_WEIGHTS = np.array([1.5, 1.3, 1.1, 0.7, 0.7], dtype=np.float64)
_CLOSED_LOOP_LABELS = frozenset({"o", "O", "0"})
_MIN_ASPECT: dict[str, float] = {"l": 0.25}


def symbol_roundness(symbol: Symbol) -> float:
    """Mean smooth turning angle per unit arc length along resampled strokes."""
    turn = 0.0
    length = 0.0
    for stroke in symbol.strokes:
        pts = resample(stroke, 0.04)
        if len(pts) < 3:
            continue
        seg = np.diff(pts, axis=0)
        seglen = np.hypot(seg[:, 0], seg[:, 1])
        keep = seglen > 1e-6
        if int(np.sum(keep)) < 2:
            continue
        seg = seg[keep]
        seglen = seglen[keep]
        u = seg[:-1] / seglen[:-1, None]
        v = seg[1:] / seglen[1:, None]
        angles = np.arccos(np.clip(np.sum(u * v, axis=1), -1.0, 1.0))
        turn += float(np.sum(np.minimum(angles, 1.2)))
        length += float(np.sum(seglen))
    return turn / length if length > 1e-6 else 0.0


def symbol_features(variants: Sequence[Symbol]) -> np.ndarray:
    """Raw 5D shape features ``(slant, aspect, roundness, strokes, size)``."""
    if not variants:
        return np.zeros((0, 5), dtype=np.float64)
    rows = [
        (
            float(v.slant),
            float(v.aspect),
            symbol_roundness(v),
            float(len(v.strokes)),
            float(v.source_size) if v.source_size > 0.0 else float(v.num_points),
        )
        for v in variants
    ]
    return np.asarray(rows, dtype=np.float64)


def _robust_z(x: np.ndarray) -> np.ndarray:
    if len(x) <= 1 or float(np.ptp(x)) <= 1e-9:
        return np.zeros_like(x, dtype=np.float64)
    med = float(np.median(x))
    mad = float(np.median(np.abs(x - med))) * 1.4826
    std = float(np.std(x))
    scale = mad if mad > 0.15 * std and mad > 1e-3 else max(mad, 0.5 * std, 1e-3)
    return (x - med) / scale


def standardized_features(variants: Sequence[Symbol]) -> np.ndarray:
    """Per-symbol standardized 5D shape features for cross-symbol clustering."""
    raw = symbol_features(variants)
    if len(raw) == 0:
        return raw
    slants = raw[:, 0]
    log_aspects = np.log(np.maximum(raw[:, 1], 1e-3))
    rounds = raw[:, 2]
    strokes = raw[:, 3]
    log_sizes = np.log(np.maximum(raw[:, 4], 1.0))

    z_slant = 0.5 * ((slants - 0.05) / 0.14) + 0.5 * _robust_z(slants)
    z_aspect = _robust_z(log_aspects)
    z_round = _robust_z(rounds)
    z_stroke = _robust_z(strokes)
    z_size = _robust_z(log_sizes)
    return np.stack([z_slant, z_aspect, z_round, z_stroke, z_size], axis=1)


def _loop_gap(symbol: Symbol) -> float:
    if symbol.label not in _CLOSED_LOOP_LABELS or not symbol.strokes:
        return 0.0
    s = symbol.strokes[0]
    if len(s) < 4:
        return 1.0
    head = s[: max(2, len(s) // 4)]
    return float(np.min(np.hypot(head[:, 0] - s[-1, 0], head[:, 1] - s[-1, 1])))


def describe_generic_center(center: Sequence[float]) -> str:
    """Human-readable Croatian description of a 5D generic style center."""
    z_slant, z_aspect, z_round, z_stroke, z_size = (float(v) for v in center)
    if z_slant <= -0.55:
        slant_desc = "ulijevo nagnut"
    elif z_slant <= 0.10:
        slant_desc = "uspravan"
    elif z_slant < 0.65:
        slant_desc = "blago nagnut"
    else:
        slant_desc = "udesno nagnut"

    parts = [slant_desc]
    if z_round >= 0.55:
        if z_aspect <= -0.45:
            parts.append("uzak")
        parts.append("okrugao")
    else:
        if z_aspect <= -0.35:
            parts.append("uzak")
        elif z_aspect >= 0.25:
            parts.append("širok")
        else:
            parts.append("srednje širine")
        if z_round <= -0.35:
            parts.append("uglat")
        elif z_round >= 0.35:
            parts.append("okrugao")

    if abs(z_stroke) >= 0.45:
        parts.append("više poteza" if z_stroke > 0 else "jedan potez")
    elif abs(z_size) >= 0.45 and len(parts) < 3:
        parts.append("krupniji" if z_size > 0 else "sitniji")
    return ", ".join(parts)


def _default_slant_for_center(center: Sequence[float]) -> float:
    """Default layout slant (degrees) matching a generic style center."""
    z_slant = float(center[0])
    if z_slant <= -0.55:
        return -5.0
    if z_slant <= 0.10:
        return 0.0
    if z_slant < 0.65:
        return 3.5
    return 10.5


_ARCHETYPE_SEEDS = np.array(
    [
        [-1.15, -0.50, -0.10, 0.00, 0.10],  # ulijevo nagnut, uzak
        [-0.25, +0.60, -0.60, +0.05, -0.05],  # uspravan, širok, uglat
        [-0.15, +0.45, +1.00, -0.05, -0.20],  # uspravan, okrugao
        [+0.20, -0.95, +0.05, +0.00, +0.15],  # blago nagnut, uzak
        [+1.20, +0.35, -0.05, +0.00, -0.05],  # udesno nagnut, širok
    ],
    dtype=np.float64,
)


def _fit_style_centers(
    per_label_feats: dict[str, np.ndarray], num_styles: int
) -> np.ndarray:
    """Deterministic k-means centers in weighted 5D shape space."""
    rows = []
    for F in per_label_feats.values():
        if len(F) == 0:
            continue
        inlier = np.max(np.abs(F), axis=1) <= 2.2
        sub = F[inlier] if np.any(inlier) else F
        rows.append(np.clip(sub, -2.2, 2.2) * _FEATURE_WEIGHTS)
    if not rows:
        return np.zeros((num_styles, 5), dtype=np.float64)
    X = np.concatenate(rows, axis=0)
    if num_styles == len(_ARCHETYPE_SEEDS):
        C = _ARCHETYPE_SEEDS * _FEATURE_WEIGHTS
    else:
        centers = [X[int(np.argmin(np.linalg.norm(X, axis=1)))].copy()]
        for _ in range(1, num_styles):
            d2 = np.min([np.sum((X - c) ** 2, axis=1) for c in centers], axis=0)
            centers.append(X[int(np.argmax(d2))].copy())
        C = np.stack(centers, axis=0)
    for _ in range(50):
        dists = np.linalg.norm(X[:, None, :] - C[None, :, :], axis=2)
        assign = np.argmin(dists, axis=1)
        new_C = C.copy()
        for j in range(num_styles):
            members = X[assign == j]
            if len(members) > 0:
                new_C[j] = members.mean(axis=0)
        if np.allclose(C, new_C, atol=1e-6):
            break
        C = new_C
    order = np.lexsort((C[:, 1], C[:, 0]))
    return C[order]


_GENERIC_STYLE_CACHE: dict[tuple[str, int, int, int, int], dict[str, SymbolBank]] = {}
_GENERIC_STYLE_META: dict[tuple[str, str], dict] = {}


def build_generic_styles(
    bank: SymbolBank | None = None,
    *,
    num_styles: int = NUM_GENERIC_STYLES,
    min_variants: int = MIN_GENERIC_VARIANTS,
    max_variants: int = MAX_GENERIC_VARIANTS,
    force: bool = False,
) -> dict[str, SymbolBank]:
    """Build or load ``generic-1 .. generic-N`` clustered by symbol shape.

    Each variant is described by 5 shape features (slant, aspect ratio,
    roundness/curvature, stroke count, relative size) standardized per symbol.
    For every symbol, variants are assigned to the style whose center is
    nearest, with at least ``min_variants`` variants per symbol (topped up
    from the nearest style when a cluster has fewer).
    """
    use_disk = bank is None
    base = bank if bank is not None else default_bank()
    names = tuple(f"generic-{i}" for i in range(1, num_styles + 1))
    data_key = str(data_dir())
    cache_key = (data_key, len(base), num_styles, min_variants, max_variants)
    if use_disk and not force and cache_key in _GENERIC_STYLE_CACHE:
        cached = _GENERIC_STYLE_CACHE[cache_key]
        if all((style_dir(n) / "bank.npz").is_file() for n in names):
            return cached

    if use_disk and not force:
        loaded: dict[str, SymbolBank] = {}
        loaded_meta: dict[str, dict] = {}
        ok = True
        for name in names:
            bpath = style_dir(name) / "bank.npz"
            mpath = style_dir(name) / "meta.json"
            if not (bpath.is_file() and mpath.is_file()):
                ok = False
                break
            try:
                meta = json.loads(mpath.read_text(encoding="utf-8"))
                if (
                    meta.get("version") != BANK_VERSION
                    or meta.get("source_variants") != len(base)
                    or meta.get("min_variants") != min_variants
                    or meta.get("max_variants") != max_variants
                ):
                    ok = False
                    break
                loaded[name] = SymbolBank.load(bpath, name=name)
                loaded_meta[name] = meta
            except (OSError, ValueError, KeyError):
                ok = False
                break
        if ok and len(loaded) == num_styles:
            for name, meta in loaded_meta.items():
                _GENERIC_STYLE_META[(data_key, name)] = meta
            _GENERIC_STYLE_CACHE[cache_key] = loaded
            return loaded

    per_label_feats = {label: standardized_features(base.variants(label)) for label in base.labels()}
    C = _fit_style_centers(per_label_feats, num_styles)
    unweighted_centers = C / _FEATURE_WEIGHTS

    descriptions = [describe_generic_center(c) for c in unweighted_centers]
    # Disambiguate if a small synthetic bank yields duplicate descriptions.
    seen_desc: Counter = Counter()
    for i, d in enumerate(descriptions):
        seen_desc[d] += 1
        if seen_desc[d] > 1:
            descriptions[i] = f"{d} ({seen_desc[d]})"

    style_symbols: list[dict[str, list[Symbol]]] = [{} for _ in range(num_styles)]
    for label in base.labels():
        vs = base.variants(label)
        n = len(vs)
        if n == 0:
            continue
        raw_F = per_label_feats[label]
        F = np.clip(raw_F, -2.2, 2.2) * _FEATURE_WEIGHTS
        outlier_pen = (
            np.maximum(0.0, np.abs(raw_F[:, 1]) - 1.75) * 6.0
            + np.maximum(0.0, np.max(np.abs(raw_F), axis=1) - 2.2) * 8.0
        )
        if n > 2:
            desc = np.stack([shape_descriptor(v) for v in vs])
            sdist = np.sqrt(np.maximum(2.0 - 2.0 * desc @ desc.T, 0.0))
            np.fill_diagonal(sdist, np.inf)
            kk = min(6, max(1, n // max(num_styles, 1)), n - 1)
            dens = np.sort(sdist, axis=1)[:, :kk].mean(axis=1)
            dens = dens / max(float(np.median(dens)), 1e-6)
            dens_pen = 1.4 * dens + 8.0 * np.maximum(0.0, dens - 1.15)
        else:
            sdist = np.zeros((n, n), dtype=np.float64)
            dens_pen = np.zeros(n, dtype=np.float64)

        min_aspect = _MIN_ASPECT.get(label, 0.0)
        if not any(v.aspect >= min_aspect for v in vs):
            min_aspect = 0.0
        mode = base.stroke_count_mode(label)
        has_hooked_l = label == "l" and any(v.aspect >= min_aspect and symbol_roundness(v) >= 1.2 for v in vs)
        qual_pen = np.array(
            [
                5.0 * (v.aspect < min_aspect)
                + (3.0 * (symbol_roundness(v) < 1.2) if has_hooked_l else 0.0)
                + 0.8 * (0.0 < v.source_size < 24.0)
                + 4.0 * (_loop_gap(v) > 0.30)
                + 3.5 * (len(v.strokes) < mode)
                + 0.6 * (len(v.strokes) > mode)
                for v in vs
            ],
            dtype=np.float64,
        )
        pen = outlier_pen + dens_pen + qual_pen
        cdists = np.linalg.norm(F[:, None, :] - C[None, :, :], axis=2)
        dists = cdists + pen[:, None]
        nearest = np.argmin(dists, axis=1)
        buckets: list[list[int]] = []
        for s in range(num_styles):
            idx = [i for i in range(n) if int(nearest[i]) == s and pen[i] < 5.5]
            idx.sort(key=lambda i: float(dists[i, s]))
            buckets.append(idx)
        target = min(min_variants, n)
        for s in range(num_styles):
            chosen = list(buckets[s])
            if len(chosen) < target:
                other_styles = sorted(
                    [j for j in range(num_styles) if j != s],
                    key=lambda j: float(np.linalg.norm(C[j] - C[s])),
                )
                for j in other_styles:
                    extra = sorted([i for i in buckets[j] if i not in chosen], key=lambda i: float(dists[i, s]))
                    for i in extra:
                        chosen.append(i)
                        if len(chosen) >= target:
                            break
                    if len(chosen) >= target:
                        break
            if len(chosen) < target:
                for i in np.argsort(dists[:, s], kind="stable"):
                    ii = int(i)
                    if ii not in chosen:
                        chosen.append(ii)
                        if len(chosen) >= target:
                            break
            if not chosen:
                continue
            anchor = chosen[0]
            rest = sorted(
                chosen[1:],
                key=lambda i: float(0.6 * dists[i, s] + 1.5 * (sdist[anchor, i] if n > 2 else 0.0)),
            )
            final_idx = ([anchor] + rest)[: max(target, max_variants)]
            style_symbols[s][label] = [vs[i] for i in final_idx]

    out_banks: dict[str, SymbolBank] = {}
    for s, name in enumerate(names):
        sbank = SymbolBank(style_symbols[s], name=name)
        out_banks[name] = sbank
        center_list = [round(float(v), 4) for v in unweighted_centers[s]]
        slant_deg = _default_slant_for_center(unweighted_centers[s])
        meta = {
            "version": BANK_VERSION,
            "kind": "generic",
            "name": name,
            "description": descriptions[s],
            "default_slant": slant_deg,
            "center": center_list,
            "symbols": len(sbank.labels()),
            "variants": len(sbank),
            "min_variants": min_variants,
            "max_variants": max_variants,
            "source_variants": len(base),
            "license": "CC BY-NC-SA 4.0 (derived from Google MathWriting); non-commercial use only",
        }
        if use_disk:
            _GENERIC_STYLE_META[(data_key, name)] = meta
            out = style_dir(name)
            try:
                out.mkdir(parents=True, exist_ok=True)
                sbank.save(out / "bank.npz")
                (out / "meta.json").write_text(
                    json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
                )
            except OSError:
                pass
    if use_disk:
        _GENERIC_STYLE_CACHE[cache_key] = out_banks
    return out_banks


def style_consistency(bank: SymbolBank) -> dict[str, float]:
    """Within-symbol dispersion of slant, aspect ratio and roundness across a bank."""
    from .glyphs import is_letter_label

    slant_stds, aspect_stds, log_aspect_stds, round_stds = [], [], [], []
    letter_slants, letter_aspects = [], []
    for label in bank.labels():
        vs = bank.variants(label)
        if len(vs) > 1:
            slants = np.array([v.slant for v in vs], dtype=np.float64)
            aspects = np.array([v.aspect for v in vs], dtype=np.float64)
            rounds = np.array([symbol_roundness(v) for v in vs], dtype=np.float64)
            slant_stds.append(float(np.std(slants)))
            aspect_stds.append(float(np.std(aspects)))
            log_aspect_stds.append(float(np.std(np.log(np.maximum(aspects, 1e-3)))))
            round_stds.append(float(np.std(rounds)))
        if vs and is_letter_label(label):
            letter_slants.append(float(np.mean([v.slant for v in vs])))
            letter_aspects.append(float(np.mean([v.aspect for v in vs])))
    return {
        "slant_std": float(np.mean(slant_stds)) if slant_stds else 0.0,
        "aspect_std": float(np.mean(aspect_stds)) if aspect_stds else 0.0,
        "log_aspect_std": float(np.mean(log_aspect_stds)) if log_aspect_stds else 0.0,
        "roundness_std": float(np.mean(round_stds)) if round_stds else 0.0,
        "letter_slant_mean": float(np.mean(letter_slants)) if letter_slants else 0.0,
        "letter_aspect_mean": float(np.mean(letter_aspects)) if letter_aspects else 0.0,
    }


# ==========================================================================
# Using a pack
# ==========================================================================

GENERIC_DESCRIPTION = "mješoviti rukopis (MathWriting)"


@dataclass
class StyleInfo:
    name: str
    kind: str
    symbols: int
    variants: int
    path: Path
    lines: int = 0
    description: str = ""


def _count_jsonl_lines(path: Path) -> int:
    try:
        with path.open(encoding="utf-8") as f:
            return sum(1 for row in f if row.strip())
    except OSError:
        return 0


def _default_description(name: str, kind: str) -> str:
    if name in ("generic", "generic-excerpt"):
        return GENERIC_DESCRIPTION
    meta = _GENERIC_STYLE_META.get((str(data_dir()), name))
    if meta:
        return str(meta.get("description", ""))
    return "osobni rukopis" if kind == "personal" else ""


def list_styles() -> list[StyleInfo]:
    """Installed style packs (symbol banks and/or reference line sets) under ``<data>/styles``."""
    root = data_dir() / "styles"
    out = []
    if root.is_dir():
        for d in sorted(root.iterdir()):
            if not d.is_dir():
                continue
            bank = d / "bank.npz"
            lines_file = d / "lines.jsonl"
            has_bank = bank.is_file()
            has_lines = lines_file.is_file()
            if not has_bank and not has_lines:
                continue
            try:
                meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
            except (OSError, ValueError):
                meta = {}
            default_kind = "generic" if d.name in RESERVED else ("personal" if has_bank else "lines")
            kind = meta.get("kind") or default_kind
            symbols = meta.get("symbols") if has_bank else 0
            variants = meta.get("variants") if has_bank else 0
            if has_bank and (symbols is None or variants is None):
                try:
                    b = SymbolBank.load(bank)
                    symbols, variants = len(b.labels()), len(b)
                except (OSError, ValueError, KeyError):
                    symbols = variants = 0
            n_lines = meta.get("lines") if has_lines else 0
            if has_lines and n_lines is None:
                n_lines = _count_jsonl_lines(lines_file)
            desc = str(meta.get("description") or _default_description(d.name, kind))
            out.append(
                StyleInfo(d.name, kind, int(symbols or 0), int(variants or 0), d, int(n_lines or 0), desc)
            )
    return out


@dataclass
class StyleLinesSummary:
    """Summary returned by :func:`add_style_lines`."""

    name: str
    path: Path
    sources: list[str]
    formats: list[str]
    pages: int
    lines: int
    strokes: int
    drawings_skipped: int = 0
    total_lines: int = 0
    transcribed: int = 0
    #: The lines written by this call (ids unique within the style), for follow-up builders.
    new_lines: list = field(default_factory=list)

    def summary(self) -> str:
        fmt_str = ", ".join(self.formats) if self.formats else "unknown"
        base = (
            f"style '{self.name}' ({fmt_str}): "
            f"{self.pages} page{'s' if self.pages != 1 else ''}, "
            f"{self.lines} line{'s' if self.lines != 1 else ''}, "
            f"{self.strokes} stroke{'s' if self.strokes != 1 else ''}"
        )
        if self.drawings_skipped:
            base += f" ({self.drawings_skipped} drawing stroke{'s' if self.drawings_skipped != 1 else ''} skipped)"
        if self.total_lines and self.total_lines != self.lines:
            base += f" [total stored: {self.total_lines} lines]"
        if self.transcribed:
            base += f", {self.transcribed} with transcription"
        return base + f"\n  wrote {self.path}"


_INK_SUFFIXES = {".pdf", ".rm", ".rmdoc", ".inkml", ".xopp", ".xoj"}


def _expand_ink_inputs(inputs: Sequence[str | Path]) -> list[Path]:
    files: list[Path] = []
    for raw in inputs:
        p = Path(raw)
        if p.is_file():
            files.append(p)
        elif p.is_dir():
            found = sorted(
                c for c in p.rglob("*")
                if c.is_file() and (c.suffix.lower() in _INK_SUFFIXES or c.name.lower().endswith(".inkml.gz"))
            )
            if not found:
                raise StyleError(f"no supported ink files found in directory {p}")
            files.extend(found)
        else:
            raise StyleError(f"{p} does not exist")
    return files


def add_style_lines(
    inputs: str | Path | Sequence[str | Path],
    name: str,
    *,
    pages: str | Sequence[int] | None = None,
    out_dir: str | Path | None = None,
    overwrite: bool = False,
    append: bool = False,
    min_width: float | None = None,
    max_gap: float | None = None,
    filter_drawings: bool = True,
    transcriptions: Mapping[str, str] | str | Path | Sequence[str | Path] | None = None,
    max_refs: int | None = None,
) -> StyleLinesSummary:
    """Read strokes from any supported format, cut lines, and store ``lines.jsonl``.

    Line ids are ``<source stem>:pNN-NNN``; when the stem is already used in the style (another
    file with the same name, or ``--append`` of the same file) it becomes ``<stem>~2``, ``~3`` ...
    so ids are unique across the whole file. ``transcriptions`` (mapping or JSON/JSONL path(s))
    fills ``Line.text``. ``max_refs`` is stored in ``meta.json`` for text-style builders
    (see ``deepcursive.cli_style``); it does not change how lines are cut.
    """
    from .inkio import InkFormatError, read_ink
    from .lines import Line, LineOptions, apply_transcriptions, cut_lines, load_transcriptions, read_lines_jsonl, write_lines_jsonl

    check_style_name(name)
    raw_list: Sequence[str | Path] = [inputs] if isinstance(inputs, (str, Path)) else list(inputs)
    if not raw_list:
        raise StyleError("at least one input file or directory is required")
    files = _expand_ink_inputs(raw_list)

    out = Path(out_dir) if out_dir is not None else style_dir(name)
    lines_path = out / "lines.jsonl"
    if lines_path.exists() and not overwrite and not append:
        raise StyleError(
            f"style '{name}' already has lines in {lines_path}; use --force to replace or --append to add"
        )
    if not overwrite and not append:
        existing = [f for f in ("text_style.json", "profile.json") if (out / f).exists()]
        if existing:
            raise StyleError(
                f"style '{name}' already exists in {out} ({', '.join(existing)}); "
                "use --force to replace or --append to add"
            )

    tr_map: dict[str, str] = {}
    if isinstance(transcriptions, Mapping):
        tr_map = {str(k): str(v) for k, v in transcriptions.items()}
    elif isinstance(transcriptions, (str, Path)):
        tr_map = load_transcriptions(transcriptions)
    elif transcriptions is not None:
        for tp in transcriptions:
            tr_map.update(load_transcriptions(tp))

    used_prefixes: set[str] = set()
    if append and lines_path.is_file():
        used_prefixes = {ln.id.split(":", 1)[0] for ln in read_lines_jsonl(lines_path) if ":" in ln.id}

    opts = LineOptions(max_gap=max_gap, filter_drawings=filter_drawings)
    all_lines: list[Line] = []
    total_pages = 0
    total_drawings = 0
    formats_seen: list[str] = []
    sources: list[str] = []

    for fpath in files:
        try:
            doc = read_ink(fpath, min_width=min_width)
        except InkFormatError as exc:
            raise StyleError(f"{fpath}: {exc}") from None
        if doc.format not in formats_seen:
            formats_seen.append(doc.format)
        sources.append(fpath.name)
        try:
            page_results = cut_lines(doc, options=opts, pages=pages, return_pages=True)
        except ValueError as exc:
            raise StyleError(str(exc)) from None
        total_pages += len(page_results)
        stem = Path(fpath.name).stem
        prefix, n_dup = stem, 1
        while prefix in used_prefixes:
            n_dup += 1
            prefix = f"{stem}~{n_dup}"
        used_prefixes.add(prefix)
        file_lines: list[Line] = []
        for pr in page_results:
            total_drawings += len(pr.drawings)
            file_lines.extend(pr.lines)
        for ln in file_lines:
            if prefix != stem and ln.id.startswith(f"{stem}:"):
                ln.id = f"{prefix}:{ln.id[len(stem) + 1:]}"
        all_lines.extend(file_lines)

    if not all_lines:
        raise StyleError("no handwritten lines found in the given input(s)")

    transcribed = apply_transcriptions(all_lines, tr_map, allow_unprefixed=len(files) == 1) if tr_map else 0

    out.mkdir(parents=True, exist_ok=True)
    write_lines_jsonl(lines_path, all_lines, append=append)

    # Update or create meta.json without clobbering existing symbol-bank metadata.
    meta_path = out / "meta.json"
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
    except (OSError, ValueError):
        meta = {}

    stored_lines = _count_jsonl_lines(lines_path)
    total_strokes = sum(ln.num_strokes for ln in all_lines)
    if not meta:
        meta = {
            "version": 1,
            "kind": "lines",
            "name": name,
        }
    else:
        meta.setdefault("name", name)
        meta.setdefault("kind", "personal" if (out / "bank.npz").is_file() else "lines")

    prev_sources = list(meta.get("lines_sources", [])) if append else []
    merged_sources = list(dict.fromkeys(prev_sources + sources))
    meta["lines"] = stored_lines
    meta["lines_pages"] = (int(meta.get("lines_pages", 0)) if append else 0) + total_pages
    meta["lines_strokes"] = (int(meta.get("lines_strokes", 0)) if append else 0) + total_strokes
    meta["lines_formats"] = list(dict.fromkeys((meta.get("lines_formats", []) if append else []) + formats_seen))
    meta["lines_sources"] = merged_sources[:50]
    if max_refs is not None:
        meta["max_refs"] = int(max_refs)
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    return StyleLinesSummary(
        name=name,
        path=lines_path,
        sources=sources,
        formats=formats_seen,
        pages=total_pages,
        lines=len(all_lines),
        strokes=total_strokes,
        drawings_skipped=total_drawings,
        total_lines=stored_lines,
        transcribed=transcribed,
        new_lines=all_lines,
    )


def load_pack(name: str) -> SymbolBank:
    if not _NAME_RE.match(name or "") or name in ("generic", "generic-excerpt"):
        check_style_name(name)
    path = style_dir(name) / "bank.npz"
    if not path.is_file() and name in GENERIC_STYLES:
        try:
            banks = build_generic_styles()
        except SymbolBankUnavailable:
            pass
        else:
            if name in banks:
                return banks[name]
    if not path.is_file():
        have = ", ".join(s.name for s in list_styles()) or "none"
        raise StyleError(f"style '{name}' not found in {style_dir(name).parent} (installed: {have})")
    try:
        return SymbolBank.load(path, name=name)
    except (OSError, ValueError, KeyError) as exc:
        raise StyleError(f"style '{name}' cannot be read: {exc}") from None


def merge_banks(personal: SymbolBank, generic: SymbolBank | None) -> tuple[SymbolBank, dict[str, str]]:
    """Personal symbols, the generic ones for every label the pack lacks."""
    symbols: dict[str, list[Symbol]] = {}
    origin: dict[str, str] = {}
    if generic is not None:
        for label in generic.labels():
            symbols[label] = generic.variants(label)
            origin[label] = generic.name
    for label in personal.labels():
        symbols[label] = personal.variants(label)
        origin[label] = personal.name
    return SymbolBank(symbols, name=personal.name), origin


class StyleWriter(GlyphWriter):
    """A :class:`GlyphWriter` that knows which symbols are the style's own.

    For the user's personal symbols the pool is every variant except clear
    outliers (up to ``personal_pool``), most typical first: they are all one
    hand, so there is no need to pick a consistent subset as for the generic
    bank. Habit variants (an optional row of the template, e.g. a slashed zero)
    are another way of writing the same symbol, not outliers: each habit is
    filtered on its own and gets places in the pool in proportion to how
    often it was written (at least one).

    For clustered generic styles (``ordered=True``), the variants in the pack
    are already ordered by closeness to the style's cluster center, so the
    pool keeps the top variants in cluster-center order (with ``style_seed``
    selecting among the top cluster variants).
    """

    def __init__(
        self,
        bank: SymbolBank,
        origin: dict[str, str],
        personal: str,
        *,
        style_seed: int = 0,
        jitter: Jitter | None = None,
        personal_pool: int = 6,
        ordered: bool = False,
        default_slant: float | None = None,
        glyph_source=None,
    ):
        super().__init__(bank, style_seed=style_seed, jitter=jitter, glyph_source=glyph_source)
        self.origin = origin
        self.personal = personal
        self.personal_pool = personal_pool
        self.ordered = ordered
        self.default_slant = default_slant

    def pool(self, label: str) -> list[Symbol]:
        if self.origin.get(label) != self.personal:
            return super().pool(label)
        cached = self._pools.get(label)
        if cached is not None:
            return cached
        variants = self.bank.variants(label)
        if self.ordered:
            n = len(variants)
            if n <= self.personal_pool:
                pool = list(variants)
            elif self.style_seed == 0:
                pool = list(variants[: self.personal_pool])
            else:
                import zlib

                rng = np.random.default_rng([self.style_seed, zlib.crc32(label.encode("utf-8"))])
                # Bias toward the variants closest to the style center (index 0).
                scores = 0.45 * np.arange(n, dtype=np.float64) + rng.uniform(0.0, 0.55, size=n)
                order = np.argsort(scores, kind="stable")
                pool = [variants[int(i)] for i in order[: self.personal_pool]]
            self._pools[label] = pool
            return pool
        groups: dict[str, list[Symbol]] = {}
        for v in variants:
            habit = v.source.split(":", 1)[1] if ":" in v.source else ""
            groups.setdefault(habit, []).append(v)
        size = max(self.personal_pool, len(groups))
        typical = {h: _typical(vs) for h, vs in groups.items()}
        # Places per group: proportional to the variants written, at least one.
        places = {h: max(1, round(size * len(vs) / len(variants))) for h, vs in groups.items()}
        while sum(places.values()) > size:
            h = max(places, key=lambda k: (places[k], k == ""))
            places[h] -= 1
        pool = []
        for h in sorted(groups, key=lambda k: (k != "", k)):
            pool += typical[h][: places[h]]
        self._pools[label] = pool
        return pool

    def origin_of(self, label: str) -> str:
        if label in self._source_origins:
            return self._source_origins[label]
        return self.origin.get(label, "")


def _typical(variants: Sequence[Symbol]) -> list[Symbol]:
    """``variants`` without clear outliers, most typical first."""
    if len(variants) <= 2:
        return list(variants)
    desc = np.stack([shape_descriptor(v) for v in variants])
    dist = np.sqrt(np.maximum(2.0 - 2.0 * desc @ desc.T, 0.0))
    np.fill_diagonal(dist, np.nan)
    typical = np.nanmedian(dist, axis=1)
    limit = 1.5 * float(np.median(typical)) + 1e-6
    order = np.argsort(typical, kind="stable")
    return [variants[int(i)] for i in order if typical[int(i)] <= limit] or [variants[int(order[0])]]


def _style_meta(name: str) -> dict:
    key = (str(data_dir()), name)
    mpath = style_dir(name) / "meta.json"
    if mpath.is_file():
        try:
            meta = json.loads(mpath.read_text(encoding="utf-8"))
            _GENERIC_STYLE_META[key] = meta
            return meta
        except (OSError, ValueError):
            pass
    return _GENERIC_STYLE_META.get(key, {})


def load_style(
    name: str,
    *,
    seed: int = 0,
    jitter: Jitter | None = None,
    warn=None,
    glyph_source=None,
    allow_text_only: bool = False,
) -> StyleWriter | None:
    """Writer for style ``name`` (``None`` for the generic style).

    Symbols missing from the pack come from ``glyph_source`` (when provided and
    supported) and otherwise from the generic bank when MathWriting data is
    available; otherwise only the pack is used (with a warning) and missing
    glyphs fall back to composition / procedural shapes / font outlines.
    When ``allow_text_only`` is ``True`` (e.g. ``--text-engine model``) or
    ``glyph_source`` is provided, a text-only style directory containing
    ``text_style.json`` without ``bank.npz`` is accepted and falls back to the
    generic bank / glyph source for non-cursive glyphs.
    """
    if name in (None, "", GENERIC):
        return None
    try:
        personal = load_pack(name)
    except StyleError:
        if (
            (glyph_source is not None or allow_text_only)
            and _NAME_RE.match(name or "")
            and name not in RESERVED
            and not (style_dir(name) / "bank.npz").is_file()
            and (style_dir(name) / "text_style.json").is_file()
        ):
            personal = SymbolBank({}, name=name)
            if warn is not None:
                warn(
                    f"style '{name}' has no symbol pack; formulas and symbols the text model "
                    "does not write come from the generic bank, not from your handwriting"
                )
        else:
            raise
    if name in GENERIC_STYLES:
        meta = _style_meta(name)
        default_slant = meta.get("default_slant")
        if default_slant is not None:
            default_slant = float(default_slant)
        origin = {label: personal.name for label in personal.labels()}
        return StyleWriter(
            personal,
            origin,
            personal.name,
            style_seed=seed,
            jitter=jitter,
            personal_pool=2,
            ordered=True,
            default_slant=default_slant,
            glyph_source=glyph_source,
        )
    try:
        generic = default_bank()
    except SymbolBankUnavailable:
        generic = None
        if warn is not None:
            warn(
                "generic bank unavailable (no MathWriting data); symbols missing from "
                f"style '{name}' are composed, drawn procedurally or traced from the font"
            )
    bank, origin = merge_banks(personal, generic)
    return StyleWriter(
        bank,
        origin,
        personal.name,
        style_seed=seed,
        jitter=jitter,
        glyph_source=glyph_source,
    )


PREVIEW_SENTENCE = "Entropija diskretnog izvora i očekivana duljina koda:"
PREVIEW_FORMULA = r"H(X) = -\sum_{i=1}^{n} p(x_i) \log_2 p(x_i) \leq \log_2 n"


def _split_preview_strokes(strokes: Sequence[np.ndarray]) -> tuple[list[np.ndarray], np.ndarray]:
    """Split page strokes into polylines and dot centers for matplotlib preview.

    Checks the full bounding-box span (``np.ptp``) rather than endpoint
    distance so closed loops (e.g. ``o`` or font-outline fallbacks) are never
    collapsed to dots. Single-point and tiny strokes are returned separately so
    they can be drawn as round dots without disappearing under Agg pixel
    snapping.
    """
    lines: list[np.ndarray] = []
    dot_centers: list[np.ndarray] = []
    for s in strokes:
        arr = np.asarray(s, dtype=np.float64)
        if arr.ndim != 2 or len(arr) == 0:
            continue
        span = float(np.hypot(*np.ptp(arr, axis=0))) if len(arr) > 1 else 0.0
        if len(arr) == 1 or span < 0.25:
            dot_centers.append(arr.mean(axis=0))
        else:
            lines.append(arr)
    dots = np.asarray(dot_centers, dtype=np.float64) if dot_centers else np.zeros((0, 2), dtype=np.float64)
    return lines, dots


def preview_styles(
    out_dir: str | Path,
    *,
    seed: int = 0,
    sentence: str = PREVIEW_SENTENCE,
    formula: str = PREVIEW_FORMULA,
) -> list[Path]:
    """Render a PNG preview (same sentence and formula) for every available style."""
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection

    from .layout import layout_preset
    from .render import parse, render_document

    try:
        build_generic_styles()
    except SymbolBankUnavailable:
        pass

    installed = list_styles()
    by_name = {s.name: s for s in installed}
    try:
        gen_bank = default_bank()
    except SymbolBankUnavailable:
        gen_bank = None

    preview_items: list[tuple[str, str, StyleWriter | None]] = []
    if "generic" in by_name or gen_bank is not None:
        preview_items.append(("generic", GENERIC_DESCRIPTION, None))
    for gname in GENERIC_STYLES:
        if gname in by_name or gen_bank is not None:
            try:
                w = load_style(gname, seed=seed)
            except StyleError:
                continue
            desc = by_name[gname].description if gname in by_name else _default_description(gname, "generic")
            preview_items.append((gname, desc, w))
    for s in installed:
        if s.name not in ("generic", "generic-excerpt", *GENERIC_STYLES) and (s.path / "bank.npz").is_file():
            w = load_style(s.name, seed=seed, warn=lambda _: None)
            preview_items.append((s.name, s.description, w))

    if not preview_items:
        raise StyleError("no styles available to preview")

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    source = f"{sentence}\n\n$${formula}$$\n" if formula else f"{sentence}\n"
    doc = parse(source, "markdown")
    written: list[Path] = []
    for name, desc, writer in preview_items:
        slant = getattr(writer, "default_slant", None) if writer is not None else None
        options = layout_preset("airy", slant=slant)
        res = render_document(doc, seed=seed, writer=writer, options=options, bank=gen_bank)
        strokes = res.pages[0].strokes if res.pages else []
        lines, dots = _split_preview_strokes(strokes)
        fig, ax = plt.subplots(figsize=(7.5, 2.7), dpi=150)
        fig.patch.set_facecolor("white")
        ax.set_facecolor("white")
        all_pts = list(lines)
        if len(dots):
            all_pts.append(dots)
        if all_pts:
            pts = np.concatenate(all_pts, axis=0)
            y_top = float(pts[:, 1].min()) - 10.0
            if lines:
                lc = LineCollection(
                    lines,
                    colors="#1a1a1a",
                    linewidths=1.4,
                    capstyle="round",
                    joinstyle="round",
                    snap=False,
                )
                ax.add_collection(lc)
            if len(dots):
                ax.scatter(
                    dots[:, 0],
                    dots[:, 1],
                    s=1.6**2,
                    c="#1a1a1a",
                    linewidths=0,
                    zorder=3,
                )
        else:
            y_top = 20.0
        ax.set_xlim(20.0, 425.0)
        ax.set_ylim(y_top + 135.0, y_top)
        ax.set_aspect("equal")
        title = f"{name} — {desc}" if desc else name
        ax.set_title(title, loc="left", fontsize=10, fontweight="bold", color="#222222")
        ax.axis("off")
        fig.tight_layout()
        png_path = out / f"{name}.png"
        fig.savefig(png_path, dpi=150, facecolor="white")
        plt.close(fig)
        written.append(png_path)
    return written


def origin_report(writer: GlyphWriter, coverage) -> str:
    """Which glyphs of a render came from the style pack and which from elsewhere."""
    from .glyphs import _show  # local: private helper of the coverage report

    origin = getattr(writer, "origin", {})
    personal = getattr(writer, "personal", None)
    groups: dict[str, list[int]] = {}
    for cp in sorted(coverage.how):
        kind, detail = coverage.how[cp]
        if kind in ("dataset", "substitute"):
            src = writer.origin_of(detail) if hasattr(writer, "origin_of") else origin.get(detail, writer.bank.name)
            key = (
                f"from style '{personal}'"
                if (personal is not None and src == personal)
                else f"from '{src or writer.bank.name}'"
            )
            if kind == "substitute":
                key += " (look-alike)"
        elif kind == "composed":
            base = detail.split("+", 1)[0]
            base_src = writer.origin_of(base) if hasattr(writer, "origin_of") else origin.get(base, "")
            if personal is not None and base_src == personal:
                key = "composed (base letter from the style)"
            elif base_src == "scrawler":
                key = "composed (base letter from 'scrawler')"
            else:
                key = "composed"
        else:
            key = kind
        groups.setdefault(key, []).append(cp)
    lines = ["symbol sources:"]
    for key in sorted(groups, key=lambda k: (not k.startswith("from style"), k)):
        cps = groups[key]
        occ = sum(int(coverage.counts.get(cp, 1)) for cp in cps)
        shown = " ".join(_show(cp) for cp in cps)
        lines.append(f"  {key}: {len(cps)} distinct ({occ} total): {shown}")
    return "\n".join(lines)


__all__ = [
    "BuildReport",
    "GENERIC_DESCRIPTION",
    "GENERIC_STYLES",
    "MAX_GENERIC_VARIANTS",
    "MIN_GENERIC_VARIANTS",
    "NUM_GENERIC_STYLES",
    "StyleError",
    "StyleInfo",
    "StyleLinesSummary",
    "StyleWriter",
    "add_style_lines",
    "assign_strokes",
    "build_generic_styles",
    "build_style",
    "describe_generic_center",
    "list_styles",
    "load_pack",
    "load_style",
    "merge_banks",
    "origin_report",
    "preview_styles",
    "register_page",
    "standardized_features",
    "style_consistency",
    "symbol_features",
    "symbol_roundness",
]
