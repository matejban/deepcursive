"""Page layout: document blocks -> pages of handwritten strokes.

Text is written letter by letter with the same :class:`GlyphWriter` (and so
the same "hand") as the formulas. Letters are spaced by their *ink* boxes, not
by the font advance, because handwritten symbols are often wider or narrower
than the font glyph they replace.

Vertical layout follows the squared paper of the reMarkable: every baseline
sits on a grid line (pitch :data:`deepcursive.pdf.GRID_PITCH`). A line of text
takes one grid row; lines with tall content (fractions, display formulas,
headings) take as many rows as they need.

Units are points, origin at the top-left corner of the page, ``y`` down.
"""

from __future__ import annotations

import math
import re
import sys
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from . import handdrawn
from .document import (
    CodeBlock,
    DisplayMath,
    Document,
    Heading,
    Inline,
    ListBlock,
    Math,
    Paragraph,
    Rule,
    Text,
)
from .engines.base import FormulaEngine, UnsupportedFormula
from .glyphs import TEXT_FONT, GlyphWriter, glyph_metrics
from .ink import FormulaInk, Stroke
from .pdf import GRID_PITCH, PAGE_HEIGHT, PAGE_WIDTH, Page


@dataclass(frozen=True)
class LayoutOptions:
    page_width: float = PAGE_WIDTH
    page_height: float = PAGE_HEIGHT
    pitch: float = GRID_PITCH
    #: Left/right margins and top/bottom limits, in grid rows/columns.
    margin_left: float = 2.0
    margin_right: float = 1.5
    first_row: int = 3  # first baseline (grid line index from the top)
    bottom_margin: float = 1.6  # rows kept free below the last baseline
    #: Size of an em of body text, in points.
    font_size: float = 12.5
    heading_scale: tuple[float, float, float] = (1.55, 1.25, 1.05)
    display_scale: float = 1.15  # display formulas vs body text
    code_scale: float = 0.95
    #: Imperfection of the hand (0 disables the corresponding effect).
    line_slant: float = 0.006  # std of the line slope (radians)
    baseline_wobble: float = 0.35  # amplitude of the baseline wave (pt)
    margin_jitter: float = 0.8  # std of the line start (pt)
    letter_gap: float = 0.13  # em, closest approach of neighbouring letters
    word_gap: float = 0.68  # em, between the ink boxes of words

    @property
    def text_left(self) -> float:
        return self.margin_left * self.pitch

    @property
    def text_right(self) -> float:
        return self.page_width - self.margin_right * self.pitch

    @property
    def text_width(self) -> float:
        return self.text_right - self.text_left

    @property
    def last_row(self) -> int:
        return int(math.floor(self.page_height / self.pitch - self.bottom_margin))


# --------------------------------------------------------------------------
# Ink boxes
# --------------------------------------------------------------------------


@dataclass
class InkBox:
    """Strokes relative to ``(left end of the box, baseline)``, in points."""

    strokes: list[Stroke]
    width: float
    ascent: float  # above the baseline (>= 0)
    descent: float  # below the baseline (>= 0)

    def points(self, size: float) -> np.ndarray:
        """Densified ink points (cached), for profile spacing."""
        cached = getattr(self, "_points", None)
        if cached is None:
            cached = _densify(self.strokes, 0.04 * size) if self.strokes else np.zeros((0, 2), np.float32)
            self._points = cached
        return cached

    def shifted(self, dx: float, dy: float) -> list[Stroke]:
        off = np.array([dx, dy], dtype=np.float32)
        return [s + off for s in self.strokes]


def _hcat(parts: list[InkBox], gaps: list[float]) -> InkBox:
    """Concatenate boxes left to right; ``gaps[i]`` goes before ``parts[i + 1]``."""
    strokes: list[Stroke] = []
    x = 0.0
    ascent = descent = 0.0
    for i, part in enumerate(parts):
        if i:
            x += gaps[i - 1]
        strokes.extend(part.shifted(x, 0.0))
        x += part.width
        ascent = max(ascent, part.ascent)
        descent = max(descent, part.descent)
    return InkBox(strokes, x, ascent, descent)


def formula_box(ink: FormulaInk, size: float) -> InkBox:
    """Scale a :class:`FormulaInk` (em units) to points.

    Handwritten symbols may stick out of the layout box; the box is widened
    (and the ink moved right) so that nothing overlaps its neighbours.
    """
    k = np.float32(size)
    strokes = [np.asarray(s, dtype=np.float32) * k for s in ink.strokes]
    width, ascent, descent = ink.width * size, ink.height * size, ink.depth * size
    if strokes:
        pts = np.concatenate(strokes, axis=0)
        left = min(0.0, float(pts[:, 0].min()))
        if left < 0.0:
            off = np.array([-left, 0.0], dtype=np.float32)
            strokes = [s + off for s in strokes]
        width = max(width - left, float(pts[:, 0].max()) - left)
        ascent = max(ascent, float(-pts[:, 1].min()))
        descent = max(descent, float(pts[:, 1].max()))
    return InkBox(strokes, width, ascent, descent)


def _box_of(strokes: list[Stroke], size: float) -> InkBox:
    """Box of strokes whose left edge is moved to ``x = 0``."""
    pts = np.concatenate(strokes, axis=0)
    left = float(pts[:, 0].min())
    off = np.array([-left, 0.0], dtype=np.float32)
    return InkBox([s + off for s in strokes], float(pts[:, 0].max()) - left,
                  max(0.76 * size, float(-pts[:, 1].min())), max(0.24 * size, float(pts[:, 1].max())))


def _densify(strokes: list[Stroke], step: float) -> np.ndarray:
    """All points of the strokes, with long segments subdivided."""
    out = []
    for s in strokes:
        s = np.asarray(s, dtype=np.float32)
        out.append(s)
        if len(s) > 1:
            d = np.diff(s, axis=0)
            n = np.ceil(np.hypot(d[:, 0], d[:, 1]) / step).astype(int)
            for i in np.nonzero(n > 1)[0]:
                t = np.linspace(0.0, 1.0, n[i] + 1, dtype=np.float32)[1:-1, None]
                out.append(s[i] + t * d[i])
    return np.concatenate(out, axis=0)


def _kern(prev: np.ndarray, cur: np.ndarray, gap: float, size: float) -> float:
    """Horizontal shift of ``cur`` so that it follows ``prev`` at ``gap``."""
    edges = np.linspace(-1.05 * size, 0.45 * size, 9)
    bp = np.digitize(prev[:, 1], edges)
    bc = np.digitize(cur[:, 1], edges)
    closest = None
    for b in np.intersect1d(np.unique(bp), np.unique(bc)):
        d = float(cur[bc == b, 0].min() - prev[bp == b, 0].max())
        closest = d if closest is None else min(closest, d)
    bbox_d = float(cur[:, 0].min() - prev[:, 0].max())
    if closest is None:  # nothing at the same height (e.g. a quote after a comma)
        closest = bbox_d
    # Tuck in, but never so far that the letter boxes interleave a lot.
    return max(gap - closest, -bbox_d - 0.12 * size)


def _scaled(box: InkBox, factor: float) -> InkBox:
    k = np.float32(factor)
    return InkBox([s * k for s in box.strokes], box.width * factor, box.ascent * factor,
                  box.descent * factor)


# --------------------------------------------------------------------------
# Text and formulas -> ink boxes
# --------------------------------------------------------------------------


class InkSetter:
    """Turns words and formulas into :class:`InkBox` es with one hand."""

    def __init__(
        self,
        writer: GlyphWriter,
        engine: FormulaEngine,
        fallback: FormulaEngine | None,
        options: LayoutOptions,
        rng: np.random.Generator,
        warn: Callable[[str], None] | None = None,
    ):
        self.writer = writer
        self.engine = engine
        self.fallback = fallback
        self.opt = options
        self.rng = rng
        self.warn = warn or (lambda msg: print(f"warning: {msg}", file=sys.stderr))
        self.unsupported: list[str] = []  # formulas written out as source text
        self.engine_fallbacks: list[str] = []  # formulas the main engine refused

    # -- text --------------------------------------------------------------

    def word(self, text: str, size: float) -> InkBox:
        """One word (no spaces), letter by letter.

        Letters are spaced by their ink *profiles* (closest approach within
        horizontal bands), so that e.g. an ``o`` may tuck under the bar of a
        ``T`` while wide handwritten letters never run into each other.
        """
        strokes: list[Stroke] = []
        rng = self.rng
        prev: np.ndarray | None = None  # densified points of the last letter
        right = 0.0
        for ch in text:
            cp = ord(ch)
            if ch.isspace():
                right += self.opt.word_gap * size
                continue
            metrics = glyph_metrics(TEXT_FONT, cp)
            xmin = metrics.xmin if metrics is not None else 0.0
            placed = self.writer.write(cp, TEXT_FONT, size, -xmin * size, 0.0, rng)
            if placed.bbox is None:
                right += (metrics.advance if metrics is not None else 0.5) * size
                continue
            pts = _densify(placed.strokes, 0.04 * size)
            gap = self.opt.letter_gap * size * float(np.exp(rng.normal(0.0, 0.15)))
            if prev is None:
                shift = right - float(pts[:, 0].min())
            else:
                shift = _kern(prev, pts, gap, size)
            off = np.array([shift, 0.0], dtype=np.float32)
            strokes.extend(s + off for s in placed.strokes)
            prev = pts + off
            right = max(right, float(prev[:, 0].max()))
        if not strokes:
            return InkBox([], right, 0.76 * size, 0.24 * size)
        return _box_of(strokes, size)

    def monospace(self, line: str, size: float, advance: float) -> InkBox:
        """A line of code: every character centered in a fixed-width cell."""
        strokes: list[Stroke] = []
        for i, ch in enumerate(line):
            if ch.isspace():
                continue
            cp = ord(ch)
            metrics = glyph_metrics(TEXT_FONT, cp)
            mid = 0.5 * (metrics.xmin + metrics.xmax) if metrics is not None else 0.3
            ox = (i + 0.5) * advance - mid * size
            strokes.extend(self.writer.write(cp, TEXT_FONT, size, ox, 0.0, self.rng).strokes)
        return InkBox(strokes, len(line.rstrip()) * advance, 0.76 * size, 0.24 * size)

    # -- formulas ----------------------------------------------------------

    def _render(self, engine: FormulaEngine, latex: str, inline: bool) -> FormulaInk:
        if getattr(engine, "supports_inline", False):
            return engine.render(latex, self.rng, inline=inline)  # type: ignore[call-arg]
        return engine.render(latex, self.rng)

    def formula(self, latex: str, size: float, *, inline: bool) -> InkBox:
        """A formula as ink; source text when no engine can lay it out."""
        try:
            return formula_box(self._render(self.engine, latex, inline), size)
        except UnsupportedFormula:
            pass
        except Exception as exc:  # noqa: BLE001 - a broken optional engine must not kill the render
            if self.fallback is None:
                raise
            self.warn(f"engine '{getattr(self.engine, 'name', '?')}' failed on {latex!r}: {exc}")
        if self.fallback is not None and self.fallback is not self.engine:
            try:
                box = formula_box(self._render(self.fallback, latex, inline), size)
            except UnsupportedFormula:
                pass
            else:
                self.engine_fallbacks.append(latex)  # only when the fallback did it
                return box
        self.unsupported.append(latex)
        self.warn(f"cannot lay out formula {latex!r}; writing its source instead")
        words = [self.word(w, size) for w in latex.split()]
        return _hcat(words, [self.opt.word_gap * size] * len(words)) if words else InkBox([], 0, 0, 0)


# --------------------------------------------------------------------------
# Line breaking
# --------------------------------------------------------------------------


@dataclass
class _Word:
    box: InkBox
    space_before: bool  # whitespace separates it from the previous word


def inline_words(inlines: list[Inline], setter: InkSetter, size: float, *, caps: bool = False) -> list[_Word]:
    """Turn inline items into unbreakable words.

    Text and formulas not separated by whitespace (``$x$,``) stay one word.
    """
    words: list[_Word] = []
    pending: list[InkBox] = []
    pending_space = False
    gap = setter.opt.letter_gap * size

    def flush() -> None:
        nonlocal pending, pending_space
        if pending:
            words.append(_Word(_hcat(pending, [gap] * (len(pending) - 1)), pending_space))
        pending = []

    space = True
    for item in inlines:
        if isinstance(item, Math):
            if space:
                flush()
                pending_space = True
            pending.append(setter.formula(item.latex, size, inline=True))
            space = False
            continue
        text = item.text.upper() if caps else item.text
        for token in re.split(r"(\s+)", text):
            if not token:
                continue
            if token.isspace():
                space = True
                continue
            if space:
                flush()
                pending_space = True
            pending.append(setter.word(token, size))
            space = False
    flush()
    if words:
        words[0].space_before = False
    return words


def break_lines(words: list[_Word], first_width: float, width: float, space: float) -> list[list[_Word]]:
    """Greedy line breaking (good enough for handwriting)."""
    lines: list[list[_Word]] = []
    current: list[_Word] = []
    used = 0.0
    limit = first_width
    for word in words:
        add = word.box.width + (space if current and word.space_before else 0.0)
        if current and used + add > limit and word.space_before:
            lines.append(current)
            current, used, limit = [], 0.0, width
            add = word.box.width
        current.append(word)
        used += add
    if current:
        lines.append(current)
    return lines


# --------------------------------------------------------------------------
# Pages
# --------------------------------------------------------------------------


class PageBuilder:
    """Places lines on grid rows and starts new pages when needed.

    The next baseline is the first grid line at which the new line's ink
    keeps a small clearance from all the ink above it on the page, compared
    column by column (a superscript only matters where it is, not over the
    whole line; a tall formula is remembered below the lines next to it).
    """

    #: Width of the columns of the ink profiles (pt).
    BIN = 3.0
    #: Vertical clearance between the ink of consecutive lines (pt).
    CLEARANCE = 2.6

    def __init__(self, options: LayoutOptions, rng: np.random.Generator):
        self.opt = options
        self.rng = rng
        self.pages: list[Page] = [Page()]
        self.row = 0
        self.pending_rows = 0
        self._nbins = int(math.ceil(options.page_width / self.BIN)) + 2
        self._bottom = np.full(self._nbins, -np.inf)  # lowest ink per column (page y)

    @property
    def at_page_top(self) -> bool:
        return self.row == 0

    def skip(self, rows: int) -> None:
        """Leave ``rows`` blank rows before the next line (not at a page top)."""
        if not self.at_page_top:
            self.pending_rows = max(self.pending_rows, rows)

    def keep_rows(self, rows: int) -> None:
        """Start a new page unless ``rows`` more lines fit on this one."""
        if not self.at_page_top and self.row + self.pending_rows + rows > self.opt.last_row:
            self.new_page()

    def new_page(self) -> None:
        self.pages.append(Page())
        self.row = 0
        self.pending_rows = 0
        self._bottom[:] = -np.inf

    def _columns(self, strokes: list[Stroke]) -> tuple[np.ndarray, np.ndarray]:
        pts = _densify(strokes, 0.5 * self.BIN)
        cols = np.clip((pts[:, 0] / self.BIN).astype(int) + 1, 0, self._nbins - 1)
        return cols, pts[:, 1]

    def _top_profile(self, strokes: list[Stroke]) -> np.ndarray:
        top = np.full(self._nbins, np.inf)
        if strokes:
            cols, ys = self._columns(strokes)
            np.minimum.at(top, cols, ys)
            # Keep some clearance sideways too (two columns each way).
            for _ in range(2):
                left = np.concatenate([top[1:], [np.inf]])
                right = np.concatenate([[np.inf], top[:-1]])
                top = np.minimum(top, np.minimum(left, right))
        return top

    def _choose_row(self, strokes: list[Stroke], ascent: float, descent: float) -> int | None:
        """Baseline row for a line whose strokes are relative to its baseline."""
        p = self.opt.pitch
        if self.at_page_top:
            row = self.opt.first_row
            # Tall content at the top of a page: move the baseline down.
            while row * p - ascent < (self.opt.first_row - 1.2) * p:
                row += 1
        else:
            row = self.row + 1 + self.pending_rows
            top = self._top_profile(strokes)
            both = np.isfinite(top) & np.isfinite(self._bottom)
            if both.any():
                need = float(np.max(self._bottom[both] - top[both])) + self.CLEARANCE
                row = max(row, int(math.ceil(need / p - 1e-6)))
        if row > self.opt.last_row or row * p + descent > self.opt.page_height - 0.5 * p:
            return None
        return row

    def place(self, box: InkBox, x: float, *, wobble: bool = True) -> tuple[float, float]:
        """Put a line on the next free baseline; returns ``(x, baseline_y)``."""
        strokes = box.shifted(x, 0.0)
        if wobble:
            strokes = self._imperfect(strokes, x)
        row = self._choose_row(strokes, box.ascent, box.descent)
        if row is None:
            self.new_page()
            row = self._choose_row(strokes, box.ascent, box.descent)
            if row is None:  # taller than a page: put it at the top anyway
                row = self.opt.first_row
        y = row * self.opt.pitch
        off = np.array([0.0, y], dtype=np.float32)
        strokes = [s + off for s in strokes]
        self.row = row
        self.pending_rows = 0
        self.add_strokes(strokes)
        return x, y

    def _imperfect(self, strokes: list[Stroke], x0: float) -> list[Stroke]:
        """Slant the line slightly and let its baseline wave."""
        o = self.opt
        rng = self.rng
        slope = float(rng.normal(0.0, o.line_slant)) if o.line_slant else 0.0
        amp = float(rng.uniform(0.4, 1.0)) * o.baseline_wobble
        period = float(rng.uniform(140.0, 260.0))
        phase = float(rng.uniform(0.0, 2.0 * np.pi))
        out = []
        for s in strokes:
            dx = s[:, 0] - x0
            dy = slope * dx + amp * np.sin(2.0 * np.pi * dx / period + phase)
            out.append(np.stack([s[:, 0], s[:, 1] + dy.astype(np.float32)], axis=1))
        return out

    @property
    def page(self) -> Page:
        """The page lines are placed on now."""
        return self.pages[-1]

    def add_strokes(self, strokes: list[Stroke], page: Page | None = None) -> None:
        """Add ink to ``page`` (default: the current one).

        Ink on the current page counts for the spacing of the lines below it;
        ink added to an earlier page (a list marker beside a line that ended
        up before a page break) does not.
        """
        if page is not None and page is not self.pages[-1]:
            page.strokes.extend(strokes)
            return
        self.pages[-1].strokes.extend(strokes)
        if strokes:
            cols, ys = self._columns(strokes)
            np.maximum.at(self._bottom, cols, ys)


# --------------------------------------------------------------------------
# Document layout
# --------------------------------------------------------------------------


class DocumentLayout:
    def __init__(self, setter: InkSetter, options: LayoutOptions, rng: np.random.Generator):
        self.setter = setter
        self.opt = options
        self.rng = rng
        self.pages = PageBuilder(options, rng)

    def _jitter_x(self) -> float:
        return float(self.rng.normal(0.0, self.opt.margin_jitter)) if self.opt.margin_jitter else 0.0

    def _line_box(self, line: list[_Word], space: float, size: float) -> InkBox:
        """Words of a line, spaced by their ink profiles (like letters)."""
        strokes: list[Stroke] = []
        ascent = descent = 0.0
        prev: np.ndarray | None = None
        right = 0.0
        for w in line:
            box = w.box
            if prev is None:
                shift = 0.0
            else:
                if w.space_before:
                    gap = space * float(np.exp(self.rng.normal(0.0, 0.12)))
                else:
                    gap = self.opt.letter_gap * size
                pts = box.points(size)
                if len(pts) and len(prev):
                    # Profile distance, but at least a third of the gap between boxes.
                    shift = max(_kern(prev, pts, gap, size), right + gap / 3.0)
                else:
                    shift = right + gap
            off = np.array([shift, 0.0], dtype=np.float32)
            strokes.extend(s + off for s in box.strokes)
            pts = box.points(size)
            if len(pts):
                prev = pts + off
            right = shift + box.width
            ascent = max(ascent, box.ascent)
            descent = max(descent, box.descent)
        return InkBox(strokes, right, ascent, descent)

    def paragraph(self, inlines: list[Inline], size: float, left: float, *, caps: bool = False,
                  first_left: float | None = None) -> list[tuple[float, float, InkBox, Page]]:
        """Write inline content as wrapped lines; returns ``(x, baseline, box, page)`` per line."""
        words = inline_words(inlines, self.setter, size, caps=caps)
        right = self.opt.text_right
        first_left = left if first_left is None else first_left
        space = self.opt.word_gap * size
        placed = []
        for i, line in enumerate(break_lines(words, right - first_left, right - left, space)):
            box = self._line_box(line, space, size)
            x0 = first_left if i == 0 else left
            avail = right - x0
            if box.width > avail > 0.0:  # a single word/formula wider than the line
                box = _scaled(box, avail / box.width)
            x, y = self.pages.place(box, x0 + self._jitter_x())
            placed.append((x, y, box, self.pages.page))
        return placed

    # -- blocks ------------------------------------------------------------

    def heading(self, block: Heading) -> None:
        o = self.opt
        level = max(1, min(block.level, 3))
        size = o.font_size * o.heading_scale[level - 1]
        self.pages.skip(2 if level == 1 else 1)
        self.pages.keep_rows(4)  # never leave a heading alone at the bottom
        lines = self.paragraph(block.inlines, size, o.text_left, caps=True)
        if level == 1 and lines:
            x, y, box, _ = lines[-1]
            uy = y + box.descent * 0.6 + 2.0
            self.pages.add_strokes([
                handdrawn.wobbly_line((x - 2.0, uy + float(self.rng.normal(0, 0.6))),
                                      (x + box.width + 4.0, uy + float(self.rng.normal(0, 0.8))),
                                      self.rng, wobble=0.004, max_wobble=1.2)
            ])

    def para(self, block: Paragraph) -> None:
        self.pages.skip(1)
        self.paragraph(block.inlines, self.opt.font_size, self.opt.text_left)

    def list_block(self, block: ListBlock) -> None:
        o = self.opt
        size = o.font_size
        self.pages.skip(1)
        for item in block.items:
            marker_x = o.text_left + item.level * o.pitch
            inlines = item.inlines
            first_left = None
            marker = None
            text_x = marker_x + o.pitch
            if item.marker not in ("-", ""):
                marker = self.setter.word(item.marker, size)
                indent = max(o.pitch, math.ceil((marker.width + 0.3 * size) / (0.5 * o.pitch)) * 0.5 * o.pitch)
                if indent <= 0.4 * (o.text_right - marker_x):
                    text_x = marker_x + indent
                else:
                    # A long label (description list): write it as the start of the
                    # item's first line instead of hanging it in the margin.
                    inlines = [Text(item.marker + " "), *inlines]
                    first_left = marker_x
                    marker = None
            lines = self.paragraph(inlines, size, text_x, first_left=first_left)
            if not lines or first_left is not None or not item.marker:
                continue  # no marker: a label written inline, or the item goes on
            _, y, _, page = lines[0]  # the first line may be on the page before the last one
            if marker is None:
                cx = marker_x + 0.35 * o.pitch + float(self.rng.normal(0, 0.4))
                cy = y - 0.3 * size + float(self.rng.normal(0, 0.3))
                self.pages.add_strokes(_bullet((cx, cy), 0.16 * size, self.rng), page)
            else:
                self.pages.add_strokes(marker.shifted(marker_x + self._jitter_x(), y), page)

    def display(self, block: DisplayMath) -> None:
        o = self.opt
        size = o.font_size * o.display_scale
        box = self.setter.formula(block.latex, size, inline=False)
        if box.width > o.text_width:
            box = _scaled(box, o.text_width / box.width)
        self.pages.skip(1)
        x = o.text_left + 0.5 * (o.text_width - box.width) + float(self.rng.normal(0, 3.0))
        x = min(max(x, o.text_left), o.text_right - box.width)
        self.pages.place(box, x, wobble=False)

    def code(self, block: CodeBlock) -> None:
        o = self.opt
        size = o.font_size * o.code_scale
        left = o.text_left + o.pitch
        longest = max((len(line.rstrip()) for line in block.lines), default=0)
        advance = 0.62 * size
        if longest * advance > o.text_right - left:
            advance = (o.text_right - left) / longest
        self.pages.skip(1)
        for line in block.lines:
            if not line.strip():
                self.pages.skip(1)
                continue
            self.pages.place(self.setter.monospace(line, size, advance), left + self._jitter_x())

    def rule(self, block: Rule) -> None:
        o = self.opt
        self.pages.skip(1)
        box = InkBox([handdrawn.wobbly_line((0.0, -0.3 * o.pitch), (o.text_width * 0.6, -0.3 * o.pitch),
                                            self.rng, wobble=0.004, max_wobble=1.0)],
                     o.text_width * 0.6, 0.3 * o.pitch, 0.0)
        self.pages.place(box, o.text_left + 0.2 * o.text_width, wobble=False)

    def run(self, doc: Document) -> list[Page]:
        handlers = {
            Heading: self.heading,
            Paragraph: self.para,
            ListBlock: self.list_block,
            DisplayMath: self.display,
            CodeBlock: self.code,
            Rule: self.rule,
        }
        for block in doc.blocks:
            handler = handlers.get(type(block))
            if handler is None:
                raise TypeError(f"unknown block {type(block).__name__}")
            handler(block)
        return self.pages.pages


def _bullet(center: tuple[float, float], size: float, rng: np.random.Generator) -> list[Stroke]:
    """A small filled-in pen dot: a tight spiral."""
    cx, cy = center
    t = np.linspace(0.0, 2.6 * np.pi, 18) + rng.uniform(0, 2 * np.pi)
    r = np.linspace(0.5 * size, 0.1 * size, len(t))
    return [np.stack([cx + r * np.cos(t), cy + r * np.sin(t)], axis=1).astype(np.float32)]


def layout_document(
    doc: Document,
    setter: InkSetter,
    options: LayoutOptions | None = None,
    rng: np.random.Generator | None = None,
) -> list[Page]:
    """Lay out a document into pages of strokes."""
    options = options or setter.opt
    rng = rng if rng is not None else setter.rng
    return DocumentLayout(setter, options, rng).run(doc)
