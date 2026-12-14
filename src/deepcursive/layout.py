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

import dataclasses
import math
import re
import sys
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import handdrawn, inkprobe
from .document import (
    CodeBlock,
    DisplayMath,
    Document,
    Figure,
    Footnote,
    Heading,
    Inline,
    Issue,
    LineBreak,
    ListBlock,
    Math,
    MathRows,
    Note,
    PageBreak,
    Paragraph,
    Rule,
    Space,
    Table,
    Text,
    VSpace,
    plain_text,
)
from .engines.base import FormulaEngine, UnsupportedFormula
from .glyphs import TEXT_FONT, GlyphWriter, glyph_metrics
from .ink import FormulaInk, Stroke
from .pdf import GRID_PITCH, PAGE_HEIGHT, PAGE_WIDTH, STROKE_WIDTH, Page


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
    #: Lean of the handwriting (degrees, + = right; 0 = upright). Text is
    #: sheared around its baseline letter by letter, inline formulas lean
    #: ``inline_slant`` times as much, display formulas stay upright, and
    #: the symbol variants that lean this way are preferred.
    slant: float = 0.0
    inline_slant: float = 0.5
    #: Vertical clearance between the ink of consecutive lines (pt).
    clearance: float = 2.6
    #: Smallest distance of consecutive baselines, in rows (lines with
    #: little ink may otherwise follow each other on the next row).
    min_line_rows: int = 1
    #: Footnote text size relative to body text.
    note_scale: float = 0.82
    #: Blank rows added to every gap between blocks.
    extra_skip: int = 0
    #: Headings in capitals (``False``: as written).
    heading_caps: bool = True
    #: A blank row between list items (on top of the normal line spacing).
    blank_before_item: bool = False

    def readable_scale(self, minimum: float, *, display: bool = False) -> float:
        """Smallest scale of content that is still readable.

        ``minimum`` is the readable minimum of the original (compact) look; a
        layout with bigger letters may scale further, down to the same size
        of the smallest letters. ``display``: for display formulas, else for
        text and tables.
        """
        base = LayoutOptions()
        if display:
            ratio = (base.font_size * base.display_scale) / (self.font_size * self.display_scale)
        else:
            ratio = base.font_size / self.font_size
        return minimum * min(1.0, ratio)

    @property
    def shear(self) -> float:
        """The slant as a shear factor (tan of the angle)."""
        return math.tan(math.radians(self.slant)) if self.slant else 0.0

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


#: The look of the notes. ``compact`` is the original dense, upright print
#: (matching earlier output except for multi-line table cells, tall footnotes,
#: and tall tables split across pages with footnotes, where spacing prevents
#: ink overlap); ``airy`` is closer to real lecture notes:
#: bigger letters, more space between lines and blocks, headings in mixed case,
#: a blank row before every list item and text leaning right.
LAYOUT_PRESETS: dict[str, LayoutOptions] = {
    "airy": LayoutOptions(
        font_size=16.0,
        heading_scale=(1.7, 1.4, 1.2),
        display_scale=1.05,
        word_gap=0.75,
        slant=8.5,
        clearance=6.0,
        min_line_rows=2,
        note_scale=0.72,
        extra_skip=1,
        heading_caps=False,
        blank_before_item=True,
    ),
    "compact": LayoutOptions(),
}
DEFAULT_LAYOUT = "airy"


def layout_preset(name: str = DEFAULT_LAYOUT, *, slant: float | None = None) -> LayoutOptions:
    """The options of preset ``name``; ``slant`` (degrees) overrides its slant."""
    try:
        options = LAYOUT_PRESETS[name]
    except KeyError:
        raise ValueError(f"unknown layout {name!r}; expected one of {sorted(LAYOUT_PRESETS)}") from None
    return options if slant is None else dataclasses.replace(options, slant=float(slant))


# --------------------------------------------------------------------------
# Ink boxes
# --------------------------------------------------------------------------


def shear(strokes: list[Stroke], k: float) -> list[Stroke]:
    """Lean strokes right by ``k`` (tan of the angle) around the baseline ``y = 0``.

    ``y`` grows downward, so a point ``h`` above the baseline moves ``k * h``
    to the right and points on the baseline stay where they are.
    """
    if not k:
        return strokes
    kk = np.float32(k)
    return [np.stack([s[:, 0] - kk * s[:, 1], s[:, 1]], axis=1).astype(np.float32) for s in strokes]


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
        text_engine=None,
    ):
        self.writer = writer
        self.engine = engine
        self.fallback = fallback
        self.opt = options
        self.rng = rng
        self.warn = warn or (lambda msg: print(f"warning: {msg}", file=sys.stderr))
        self.text_engine = text_engine
        self.unsupported: list[str] = []  # formulas written out as source text
        self.engine_fallbacks: list[str] = []  # formulas the main engine refused
        #: Problems found while setting ink (the layout adds the page).
        self.issues: list[Issue] = []

    # -- text --------------------------------------------------------------

    def word(self, text: str, size: float, style: str = "") -> InkBox:
        """One word (no spaces), letter by letter.

        Letters are spaced by their ink *profiles* (closest approach within
        horizontal bands), so that e.g. an ``o`` may tuck under the bar of a
        ``T`` while wide handwritten letters never run into each other.
        Bold (``"b"`` in ``style``) is written with a second, slightly offset
        pass of the pen.
        """
        box = self._word(text, size)
        if "b" in style and box.strokes:
            dx, dy = 0.032 * size, -0.018 * size
            off = np.array([dx, dy], dtype=np.float32)
            box = InkBox(box.strokes + [s + off for s in box.strokes], box.width + dx, box.ascent, box.descent)
        if inkprobe.active() is not None and box.strokes:
            box = InkBox(inkprobe.tag_strokes(box.strokes, "word", text), box.width, box.ascent, box.descent)
        return box

    def _word(self, text: str, size: float) -> InkBox:
        strokes: list[Stroke] = []
        rng = self.rng
        prev: np.ndarray | None = None  # densified points of the last letter
        right = 0.0
        for ch in text:
            cp = ord(ch)
            if ch.isspace():
                # A no-break space inside a token: the next letter starts a
                # word gap after the ink so far (not kerned against it).
                right += self.opt.word_gap * size
                prev = None
                continue
            metrics = glyph_metrics(TEXT_FONT, cp)
            xmin = metrics.xmin if metrics is not None else 0.0
            placed = self.writer.write(cp, TEXT_FONT, size, -xmin * size, 0.0, rng)
            if placed.bbox is None:
                right += (metrics.advance if metrics is not None else 0.5) * size
                continue
            letter = shear(placed.strokes, self.opt.shear)
            pts = _densify(letter, 0.04 * size)
            gap = self.opt.letter_gap * size * float(np.exp(rng.normal(0.0, 0.15)))
            if prev is None:
                shift = right - float(pts[:, 0].min())
            else:
                shift = _kern(prev, pts, gap, size)
            off = np.array([shift, 0.0], dtype=np.float32)
            strokes.extend(s + off for s in letter)
            prev = pts + off
            right = max(right, float(prev[:, 0].max()))
        if not strokes:
            return InkBox([], right, 0.76 * size, 0.24 * size)
        return _box_of(strokes, size)

    def monospace(self, line: str, size: float, advance: float) -> InkBox:
        """A line of code: every character centered in a fixed-width cell."""
        k = self.opt.shear
        pad_l = max(0.0, -k * 0.9 * size, k * 0.4 * size) if k else 0.0
        strokes: list[Stroke] = []
        for i, ch in enumerate(line):
            if ch.isspace():
                continue
            cp = ord(ch)
            metrics = glyph_metrics(TEXT_FONT, cp)
            mid = 0.5 * (metrics.xmin + metrics.xmax) if metrics is not None else 0.3
            ox = pad_l + (i + 0.5) * advance - mid * size
            strokes.extend(self.writer.write(cp, TEXT_FONT, size, ox, 0.0, self.rng).strokes)
        if not k:
            return InkBox(strokes, len(line.rstrip()) * advance, 0.76 * size, 0.24 * size)
        sheared = shear(strokes, k)
        width = pad_l + len(line.rstrip()) * advance
        ascent, descent = 0.76 * size, 0.24 * size
        if sheared:
            pts = np.concatenate(sheared, axis=0)
            min_x = float(pts[:, 0].min())
            if min_x < 0.0:
                off = np.array([-min_x, 0.0], dtype=np.float32)
                sheared = [s + off for s in sheared]
                width -= min_x
            width = max(width, float(pts[:, 0].max()) - min(0.0, min_x))
            ascent = max(ascent, float(-pts[:, 1].min()))
            descent = max(descent, float(pts[:, 1].max()))
        return InkBox(sheared, width, ascent, descent)

    # -- formulas ----------------------------------------------------------

    def _render(self, engine: FormulaEngine, latex: str, inline: bool) -> FormulaInk:
        if getattr(engine, "supports_inline", False):
            ink = engine.render(latex, self.rng, inline=inline)  # type: ignore[call-arg]
        else:
            ink = engine.render(latex, self.rng)
        k = self.opt.shear * self.opt.inline_slant if inline else 0.0
        if k and ink.strokes:
            ink = dataclasses.replace(ink, strokes=shear(ink.strokes, k))
        return ink

    def formula(self, latex: str, size: float, *, inline: bool) -> InkBox:
        """A formula as ink; source text when no engine can lay it out."""
        refused = len(self.unsupported)
        box = self._formula(latex, size, inline=inline)
        if inkprobe.active() is not None and box.strokes:
            raw = len(self.unsupported) > refused
            box = InkBox(inkprobe.tag_strokes(box.strokes, "formula", latex, raw=raw),
                         box.width, box.ascent, box.descent)
        return box

    def _formula(self, latex: str, size: float, *, inline: bool) -> InkBox:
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
        self.issues.append(Issue("raw", latex, "formula the engine cannot lay out, written as source"))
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
    #: ``(x0, x1, style)`` of the styled parts of the word (underlines).
    parts: tuple = ()
    #: Footnotes whose number is in this word.
    footnotes: tuple = ()
    #: A forced line break (``\\``): ends the line, has no ink.
    newline: bool = False
    #: Gap to the previous word when both are on one line (pieces of a
    #: formula broken at a relation); ``None``: the normal space.
    glue: float | None = None


#: Inline formulas wider than this fraction of the line may be broken at
#: their top-level relations and binary operators.
BREAK_INLINE_MATH = 0.5


def _math_pieces(latex: str) -> list[str]:
    """Pieces of an inline formula, broken after relations and binary operators (as TeX does)."""
    from .displaymath import top_level_breaks

    cuts = [b.end for b in top_level_breaks(latex) if b.kind in ("relation", "binary")]
    pieces = []
    start = 0
    for cut in cuts:
        piece = latex[start:cut].strip()
        if piece:
            pieces.append(piece)
            start = cut
    rest = latex[start:].strip()
    if rest:
        pieces.append(rest)
    return pieces if len(pieces) > 1 else [latex]


def inline_words(inlines: list[Inline], setter: InkSetter, size: float, *, caps: bool = False,
                 max_width: float | None = None) -> list[_Word]:
    """Turn inline items into unbreakable words.

    Text and formulas not separated by whitespace (``$x$,``) stay one word.
    An inline formula wider than :data:`BREAK_INLINE_MATH` of ``max_width``
    is cut after its top-level relations and operators, so that it can be
    broken across lines.
    """
    words: list[_Word] = []
    pending: list[tuple[InkBox, str]] = []
    pending_notes: list[Footnote] = []
    pending_space = False
    pending_glue: float | None = None
    gap = setter.opt.letter_gap * size

    def flush() -> None:
        nonlocal pending, pending_space, pending_notes, pending_glue
        if pending:
            boxes = [b for b, _ in pending]
            parts = []
            x = 0.0
            for k, (b, style) in enumerate(pending):
                if k:
                    x += gap
                if style:
                    parts.append((x, x + b.width, style))
                x += b.width
            words.append(_Word(_hcat(boxes, [gap] * (len(boxes) - 1)), pending_space, tuple(parts),
                               tuple(pending_notes), glue=pending_glue))
        pending = []
        pending_notes = []
        pending_glue = None

    space = True
    for item in inlines:
        if isinstance(item, Math):
            if space:
                flush()
                pending_space = True
            refused = len(setter.unsupported)
            box = setter.formula(item.latex, size, inline=True)
            laid_out = len(setter.unsupported) == refused
            if laid_out and max_width and box.width > BREAK_INLINE_MATH * max_width:
                pieces = _math_pieces(item.latex)
                if len(pieces) > 1:
                    for k, piece in enumerate(pieces):
                        if k:
                            flush()
                            pending_space = True
                            pending_glue = 0.3 * size
                        pending.append((setter.formula(piece, size, inline=True), ""))
                    space = False
                    continue
            pending.append((box, ""))
            space = False
            continue
        if isinstance(item, Footnote):
            mark = setter.word(str(item.number), 0.62 * size)
            raised = InkBox([s + np.array([0.0, -0.42 * size], dtype=np.float32) for s in mark.strokes],
                            mark.width, mark.ascent + 0.42 * size, 0.0)
            pending.append((raised, ""))
            pending_notes.append(item)
            space = False
            continue
        if isinstance(item, LineBreak):
            flush()
            words.append(_Word(InkBox([], 0.0, 0.0, 0.0), False, newline=True))
            space = True
            continue
        if isinstance(item, Space):
            flush()
            width = max(0.0, item.em * size - setter.opt.word_gap * size)
            words.append(_Word(InkBox([], width, 0.0, 0.0), True))
            space = True
            continue
        text = item.text.upper() if caps else item.text
        style = item.style
        for token in re.split(r"([ \t\r\n]+)", text):
            if not token:
                continue
            if token.isspace() and "\u00a0" not in token:
                space = True
                continue
            if space:
                flush()
                pending_space = True
            pending.append((setter.word(token, size, style), style.replace("b", "")))
            space = False
    flush()
    if words:
        words[0].space_before = False
    return words


def break_lines(words: list[_Word], first_width: float, width: float, space: float) -> list[list[_Word]]:
    """Greedy line breaking (good enough for handwriting).

    A forced break (``_Word.newline``) ends the line; two in a row leave an
    empty line.
    """
    lines: list[list[_Word]] = []
    current: list[_Word] = []
    used = 0.0
    limit = first_width
    for word in words:
        if getattr(word, "newline", False):
            lines.append(current)
            current, used, limit = [], 0.0, width
            continue
        glue = getattr(word, "glue", None)
        gap = glue if glue is not None else space
        add = word.box.width + (gap if current and word.space_before else 0.0)
        if current and used + add > limit and word.space_before:
            lines.append(current)
            current, used, limit = [], 0.0, width
            add = word.box.width
        current.append(word)
        used += add
    if current:
        lines.append(current)
    # A break at the very end of a paragraph leaves no empty line.
    while lines and not lines[-1]:
        lines.pop()
    return lines


# --------------------------------------------------------------------------
# Layout metadata (read-only accounting for inspection / evaluation)
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class PlacedBlock:
    """Ink bounding box and strokes of one placed visual unit on a page (in points)."""

    page: int  # 0-based page index
    kind: str  # "line" | "formula" | "cell" | "code" | "footnote" | "figure" | "rule" | "marker"
    bbox: tuple[float, float, float, float]  # (x0, y0, x1, y1)
    baseline: float | None = None  # effective baseline y at line start (includes wobble)
    nominal_baseline: float | None = None  # grid baseline y before wobble/slant
    strokes: tuple[Stroke, ...] = ()  # page-space strokes of this block
    role: str = ""  # optional sub-role: "table_rule" | "footnote_rule" | "heading_underline" | "boxed_frame"
    group: str | None = None  # optional grouping id for intentional exceptions


@dataclass(frozen=True)
class LineBaseline:
    """Baseline of one laid-out line on a page (for grid-alignment checks)."""

    page: int  # 0-based page index
    kind: str  # "line" | "formula" | "cell" | "code" | "footnote"
    y: float  # effective baseline y at line start in page pt
    nominal_y: float  # grid baseline y before wobble/slant
    slope: float = 0.0  # line slope dy/dx (radians approx.; + slopes downward)


@dataclass
class LayoutInfo:
    """Read-only geometry and accounting collected during layout."""

    options: LayoutOptions
    blocks: list[PlacedBlock] = field(default_factory=list)
    baselines: list[LineBaseline] = field(default_factory=list)
    table_cells_source: int = 0
    table_cells_rendered: int = 0


def _strokes_bbox(strokes: list[Stroke]) -> tuple[float, float, float, float] | None:
    if not strokes:
        return None
    pts = np.concatenate(strokes, axis=0)
    if len(pts) == 0:
        return None
    return (float(pts[:, 0].min()), float(pts[:, 1].min()),
            float(pts[:, 0].max()), float(pts[:, 1].max()))


# --------------------------------------------------------------------------
# Pages
# --------------------------------------------------------------------------


class PageBuilder:
    """Places lines on grid rows and starts new pages when needed.

    The next baseline is the first grid line at which the new line's ink
    keeps a small clearance from all the ink above it on the page, compared
    column by column (a superscript only matters where it is, not over the
    whole line; a tall formula is remembered below the lines next to it).
    A contact over only a few columns (a descender meeting an accent or a
    tall letter of the next line) does not cost a whole grid row as long
    as the ink does not actually overlap.

    Footnotes are kept at the bottom of the page of the line that refers to
    them: their rows are reserved when that line is placed and written when
    the page is finished.
    """

    #: Width of the columns of the ink profiles (pt).
    BIN = 3.0
    #: Vertical clearance between the ink of consecutive lines (pt).
    CLEARANCE = 2.6
    #: Columns (of the dilated profile) that may stay below the clearance.
    CONTACT_COLUMNS = 4
    #: Smallest gap between the pen centerlines of such a contact (pt).
    CONTACT_GAP = 0.3

    def __init__(self, options: LayoutOptions, rng: np.random.Generator):
        self.opt = options
        self.rng = rng
        if options.clearance != LayoutOptions.clearance:
            self.CLEARANCE = options.clearance
            if options.clearance > LayoutOptions.clearance:
                # Spacious layouts keep the full clearance instead of squeezing past the pen width.
                self.CONTACT_GAP = max(STROKE_WIDTH + 1.5, 0.5 * self.CLEARANCE)
                self.CONTACT_COLUMNS = 0
        self._airy = (
            options.clearance != LayoutOptions.clearance
            or options.extra_skip != LayoutOptions.extra_skip
            or options.min_line_rows != LayoutOptions.min_line_rows
        )
        self.pages: list[Page] = [Page()]
        #: Called with no arguments after a line was placed.
        self.on_place: Callable[[], None] | None = None
        self.row = 0
        self.pending_rows = 0
        #: Rows added on top of what the clearance needs (see :meth:`loosen`).
        self.loose_rows = 0
        self._nbins = int(math.ceil(options.page_width / self.BIN)) + 2
        self._bottom = np.full(self._nbins, -np.inf)  # lowest ink per column (page y)
        #: Footnote lines waiting for the bottom of the current page.
        self._notes: list[InkBox] = []
        self._finished: set[int] = set()
        #: Read-only geometry recorded for evaluation (never affects layout/RNG).
        self.blocks: list[PlacedBlock] = []
        self.baselines: list[LineBaseline] = []
        self.table_cells_source: int = 0
        self.table_cells_rendered: int = 0
        self._group_seq: int = 0
        self._place_kind: str = "line"
        self._place_record: bool = True

    @contextmanager
    def placing(self, *, kind: str = "line", record: bool = True):
        """Temporarily set passive LayoutInfo metadata for :meth:`place` calls."""
        prev = (self._place_kind, self._place_record)
        self._place_kind = kind
        self._place_record = record
        try:
            yield
        finally:
            self._place_kind, self._place_record = prev

    def next_group_id(self, prefix: str = "group") -> str:
        self._group_seq += 1
        return f"{prefix}:{self._group_seq}"

    def record_bbox(
        self,
        page: int,
        kind: str,
        bbox: tuple[float, float, float, float],
        *,
        baseline: float | None = None,
        nominal_baseline: float | None = None,
        slope: float = 0.0,
        strokes: tuple[Stroke, ...] = (),
        role: str = "",
        group: str | None = None,
        record_baseline: bool = False,
    ) -> None:
        self.blocks.append(
            PlacedBlock(page, kind, bbox, baseline, nominal_baseline, strokes, role, group)
        )
        if record_baseline and baseline is not None:
            nom = baseline if nominal_baseline is None else nominal_baseline
            self.baselines.append(LineBaseline(page, kind, baseline, nom, slope))

    def record_block(
        self,
        page: int,
        kind: str,
        strokes: list[Stroke],
        *,
        baseline: float | None = None,
        nominal_baseline: float | None = None,
        slope: float = 0.0,
        role: str = "",
        group: str | None = None,
        record_baseline: bool = False,
    ) -> None:
        bbox = _strokes_bbox(strokes)
        if bbox is not None:
            self.record_bbox(
                page,
                kind,
                bbox,
                baseline=baseline,
                nominal_baseline=nominal_baseline,
                slope=slope,
                strokes=tuple(strokes),
                role=role,
                group=group,
                record_baseline=record_baseline,
            )

    def record_baseline(
        self,
        page: int,
        kind: str,
        y: float,
        nominal_y: float,
        *,
        slope: float = 0.0,
    ) -> None:
        self.baselines.append(LineBaseline(page, kind, y, nominal_y, slope))

    def extend_last_block(self, strokes: list[Stroke]) -> None:
        """Merge decoration strokes (e.g. heading underline) into the last block."""
        bbox = _strokes_bbox(strokes)
        if bbox is None or not self.blocks:
            return
        last = self.blocks[-1]
        if last.page != len(self.pages) - 1:
            return
        a = last.bbox
        merged = (min(a[0], bbox[0]), min(a[1], bbox[1]), max(a[2], bbox[2]), max(a[3], bbox[3]))
        self.blocks[-1] = PlacedBlock(
            last.page,
            last.kind,
            merged,
            last.baseline,
            last.nominal_baseline,
            last.strokes + tuple(strokes),
            last.role,
            last.group,
        )

    @property
    def at_page_top(self) -> bool:
        return self.row == 0

    @property
    def last_row(self) -> int:
        """Last baseline row of the current page (footnotes take rows away)."""
        return self.opt.last_row - self._note_rows(self._notes)

    def _note_layout(self, notes: list[InkBox]) -> tuple[int, float | None, list[float]]:
        """Reserved rows, rule ``y`` and grid-aligned baselines for ``notes``."""
        if not notes:
            return 0, None, []
        p = self.opt.pitch
        gap = min(self.CLEARANCE, 4.0)
        extents = []
        for box in notes:
            if box.strokes:
                pts = np.concatenate(box.strokes, axis=0)
                extents.append((max(0.0, float(-pts[:, 1].min())), max(0.0, float(pts[:, 1].max()))))
            else:
                extents.append((box.ascent, box.descent))
        offsets = [0]
        for k in range(1, len(notes)):
            prev_desc = extents[k - 1][1]
            cur_asc = extents[k][0]
            step = 1
            while step * p - cur_asc - prev_desc < gap:
                step += 1
            offsets.append(offsets[-1] + step)
        first = self.opt.last_row - offsets[-1]
        ys = [(first + off) * p for off in offsets]
        y_rule = min((first - 0.75) * p, first * p - extents[0][0] - gap)
        last = min(first - 2, int(math.floor(y_rule / p - 1.25 + 1e-6)))
        return self.opt.last_row - last, y_rule, ys

    def _note_rows(self, notes: list[InkBox]) -> int:
        return self._note_layout(notes)[0]

    def skip(self, rows: int, *, extra: bool = True) -> None:
        """Leave ``rows`` blank rows before the next line (not at a page top).

        ``extra``: add the layout's :attr:`LayoutOptions.extra_skip` (the
        gap between blocks); ``False`` for an exact number of rows.
        """
        if not self.at_page_top:
            self.pending_rows = max(self.pending_rows, rows + (self.opt.extra_skip if extra else 0))

    def loosen(self, rows: int) -> None:
        """Leave ``rows`` more rows than the next line needs anyway (not at a page top).

        Unlike :meth:`skip`, which is absorbed when the clearance already
        asks for that many rows, this always shows as a gap.
        """
        if not self.at_page_top:
            self.loose_rows = max(self.loose_rows, rows)

    @property
    def ink_row(self) -> int:
        """The row of the lowest ink on the page (a tall block ends below its baseline row)."""
        finite = self._bottom[np.isfinite(self._bottom)]
        low = int(float(finite.max()) // self.opt.pitch) if finite.size else 0
        return max(self.row, low)

    def keep_rows(self, rows: int) -> None:
        """Start a new page unless ``rows`` more lines fit on this one (below all the ink)."""
        if not self.at_page_top and self.ink_row + self.pending_rows + rows > self.last_row:
            self.new_page()

    def new_page(self) -> None:
        self._write_notes()
        self.pages.append(Page())
        self.row = 0
        self.pending_rows = 0
        self.loose_rows = 0
        self._bottom[:] = -np.inf

    def finish(self) -> list[Page]:
        """Write the footnotes of the last page; returns the pages."""
        self._write_notes()
        return self.pages

    def _write_notes(self) -> None:
        if not self._notes:
            return
        o = self.opt
        _, y_rule, ys = self._note_layout(self._notes)
        assert y_rule is not None
        x0 = o.text_left
        rule = handdrawn.wobbly_line((x0, y_rule + float(self.rng.normal(0, 0.3))),
                                     (x0 + 0.3 * o.text_width, y_rule + float(self.rng.normal(0, 0.4))),
                                     self.rng, wobble=0.004, max_wobble=0.8)
        page = self.pages[-1]
        page_idx = len(self.pages) - 1
        fn_group = self.next_group_id("footnotes")
        page.strokes.append(rule)
        self.record_block(page_idx, "rule", [rule], role="footnote_rule", group=fn_group)
        for box, y in zip(self._notes, ys):
            shifted = box.shifted(x0 + getattr(box, "indent", 0.0), y)
            page.strokes.extend(shifted)
            if shifted:
                self.record_block(page_idx, "footnote", shifted, baseline=float(y),
                                  nominal_baseline=float(y), group=fn_group, record_baseline=True)
        self._notes = []

    def _columns(self, strokes: list[Stroke]) -> tuple[np.ndarray, np.ndarray]:
        pts = _densify(strokes, 0.5 * self.BIN)
        cols = np.clip((pts[:, 0] / self.BIN).astype(int) + 1, 0, self._nbins - 1)
        return cols, pts[:, 1]

    def _top_profile(self, strokes: list[Stroke], dilate: int = 2) -> np.ndarray:
        top = np.full(self._nbins, np.inf)
        if strokes:
            cols, ys = self._columns(strokes)
            np.minimum.at(top, cols, ys)
            # Keep some clearance sideways too (two columns each way).
            for _ in range(dilate):
                left = np.concatenate([top[1:], [np.inf]])
                right = np.concatenate([[np.inf], top[:-1]])
                top = np.minimum(top, np.minimum(left, right))
        return top

    def _choose_row(self, strokes: list[Stroke], ascent: float, descent: float, extra_rows: int = 0,
                    *, note_limit: float | None = None) -> int | None:
        """Baseline row for a line whose strokes are relative to its baseline."""
        p = self.opt.pitch
        note_rows = self._note_rows(self._notes) + extra_rows
        last = self.opt.last_row - note_rows
        if self.at_page_top:
            row = self.opt.first_row
            # Tall content at the top of a page: move the baseline down.
            while row * p - ascent < (self.opt.first_row - 1.2) * p:
                row += 1
        else:
            row = self.row + max(1 + self.pending_rows, self.opt.min_line_rows)
            top = self._top_profile(strokes)
            both = np.isfinite(top) & np.isfinite(self._bottom)
            if both.any():
                diff = self._bottom[both] - top[both]
                need = float(np.max(diff)) + self.CLEARANCE
                full = max(row, int(math.ceil(need / p - 1e-6)))
                # A hairline contact over a few columns does not cost a row.
                raw = self._top_profile(strokes, dilate=0)
                both_raw = np.isfinite(raw) & np.isfinite(self._bottom)
                touch = full
                if both_raw.any():
                    overlap = float(np.max(self._bottom[both_raw] - raw[both_raw])) + self.CONTACT_GAP
                    touch = max(row, int(math.ceil(overlap / p - 1e-6)))
                if touch < full:
                    tight = int(np.count_nonzero(diff + self.CLEARANCE > touch * p))
                    row = touch if tight <= self.CONTACT_COLUMNS else full
                else:
                    row = full
            row += self.loose_rows
        y_limit = (
            min(self.opt.page_height - 0.5 * p, (last + 1.0) * p)
            if note_rows
            else self.opt.page_height - 0.5 * p
        )
        if note_limit is not None:
            y_limit = min(y_limit, note_limit)
        if row > last or row * p + descent > y_limit:
            return None
        return row

    def place(self, box: InkBox, x: float, *, wobble: bool = True,
              notes: list[InkBox] | None = None, block: bool = False,
              kind: str | None = None, record: bool | None = None) -> tuple[float, float]:
        """Put a line on the next free baseline; returns ``(x, baseline_y)``.

        ``notes`` are footnote lines that must end up on the same page.
        ``block``: the box is a block (table, figure, display formula) that
        nothing may be written beside: the next line goes below its lowest
        ink over the whole width of the page.
        """
        unwobbled = box.shifted(x, 0.0)
        if wobble:
            strokes, dy_start, slope = self._imperfect_with_meta(unwobbled, x)
        else:
            strokes, dy_start, slope = unwobbled, 0.0, 0.0
        saved_bottom = None
        if block and self._airy and not self.at_page_top:
            finite = self._bottom[np.isfinite(self._bottom)]
            if finite.size:
                saved_bottom = self._bottom
                self._bottom = np.maximum(self._bottom, float(finite.max()))
        notes = notes or []
        cur_rows = self._note_rows(self._notes)
        combined_rows, y_rule, _ = self._note_layout(self._notes + notes)
        extra = combined_rows - cur_rows
        note_limit = (y_rule - self.CLEARANCE) if y_rule is not None else None
        row = self._choose_row(strokes, box.ascent, box.descent, extra, note_limit=note_limit)
        if row is None:
            if not self.at_page_top:
                self.new_page()
                combined_rows, y_rule, _ = self._note_layout(notes)
                note_limit = (y_rule - self.CLEARANCE) if y_rule is not None else None
                row = self._choose_row(strokes, box.ascent, box.descent, combined_rows, note_limit=note_limit)
            if row is None:  # taller than a page: put it at the top anyway
                row = self.opt.first_row
                while row * self.opt.pitch - box.ascent < (self.opt.first_row - 1.2) * self.opt.pitch:
                    row += 1
        elif saved_bottom is not None and not strokes:
            self._bottom = saved_bottom
        y = row * self.opt.pitch
        off = np.array([0.0, y], dtype=np.float32)
        placed = [s + off for s in strokes]
        self.row = row
        self.pending_rows = 0
        self.loose_rows = 0
        self.add_strokes(placed)
        self._notes.extend(notes)
        if self.on_place is not None:
            self.on_place()
        if block and placed:
            low = max(float(s[:, 1].max()) for s in placed)
            self._bottom = np.maximum(self._bottom, low)
            if self._airy:
                self.row = max(self.row, self.ink_row)
        eff_record = self._place_record if record is None else record
        if eff_record and placed:
            eff_kind = self._place_kind if kind is None else kind
            has_baseline = eff_kind in ("line", "code", "formula", "footnote", "cell")
            eff_y: float | None = None
            nom_y: float | None = None
            if has_baseline:
                nom_y = float(y)
                eff_y = float(y + dy_start) if wobble else nom_y
            self.record_block(
                len(self.pages) - 1,
                eff_kind,
                placed,
                baseline=eff_y,
                nominal_baseline=nom_y,
                slope=slope if wobble else 0.0,
                record_baseline=has_baseline,
            )
        return x, y

    def _imperfect_with_meta(self, strokes: list[Stroke], x0: float) -> tuple[list[Stroke], float, float]:
        """Slant the line slightly and let its baseline wave; also return ``(dy_at_x0, slope)``."""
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
            out.append(inkprobe.carry(np.stack([s[:, 0], s[:, 1] + dy.astype(np.float32)], axis=1), s))
        dy_start = float(amp * math.sin(phase))
        return out, dy_start, slope

    def _imperfect(self, strokes: list[Stroke], x0: float) -> list[Stroke]:
        """Slant the line slightly and let its baseline wave."""
        return self._imperfect_with_meta(strokes, x0)[0]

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
    def __init__(
        self,
        setter: InkSetter,
        options: LayoutOptions,
        rng: np.random.Generator,
        *,
        base_dir: Path | None = None,
    ):
        self.setter = setter
        self.opt = options
        self.rng = rng
        self.base_dir = Path(base_dir).resolve() if base_dir is not None else None
        self.pages = PageBuilder(options, rng)
        self.pages.on_place = self._place_waiting
        #: Issues with the page they are on.
        self.issues: list[Issue] = []
        #: Issues of the source (``Note`` blocks) that get the page of the
        #: next line placed.
        self._waiting: list[Issue] = []

    def _place_waiting(self) -> None:
        while self._waiting:
            self.report(self._waiting.pop(0))

    def report(self, issue: Issue) -> None:
        """Record ``issue`` on the current page."""
        issue.page = len(self.pages.pages)
        self.issues.append(issue)

    def _collect_setter_issues(self) -> None:
        while self.setter.issues:
            self.report(self.setter.issues.pop(0))

    def _jitter_x(self) -> float:
        return float(self.rng.normal(0.0, self.opt.margin_jitter)) if self.opt.margin_jitter else 0.0

    def _line_box(self, line: list[_Word], space: float, size: float) -> InkBox:
        """Words of a line, spaced by their ink profiles (like letters).

        Emphasized parts (``i``/``u`` style) are underlined; neighbouring
        underlined words share one stroke.
        """
        strokes: list[Stroke] = []
        ascent = descent = 0.0
        prev: np.ndarray | None = None
        right = 0.0
        spans: list[list[float]] = []  # underline runs [x0, x1]
        for w in line:
            box = w.box
            glue = getattr(w, "glue", None)
            if prev is None:
                shift = right if not box.strokes and right else 0.0
                if not strokes and not spans:
                    shift = right
            else:
                if glue is not None:
                    gap = glue
                elif w.space_before:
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
            for x0, x1, style in getattr(w, "parts", ()):
                if "u" in style or "i" in style:
                    a, b = shift + x0, shift + x1
                    if spans and a - spans[-1][1] < 1.6 * space:
                        spans[-1][1] = b
                    else:
                        spans.append([a, b])
            right = shift + box.width
            ascent = max(ascent, box.ascent)
            descent = max(descent, box.descent)
        for a, b in spans:
            y = 0.17 * size + float(self.rng.normal(0.0, 0.25))
            strokes.append(handdrawn.wobbly_line((a - 0.6, y), (b + 0.8, y + float(self.rng.normal(0.0, 0.35))),
                                                 self.rng, wobble=0.004, max_wobble=0.7))
            descent = max(descent, y + 1.0)
        return InkBox(strokes, right, ascent, descent)

    def _note_lines(self, notes: tuple, size: float) -> list[InkBox]:
        """Footnote lines: number, then the text wrapped to the text width."""
        o = self.opt
        nsize = o.note_scale * size
        out: list[InkBox] = []
        space = o.word_gap * nsize
        for note in notes:
            mark = self.setter.word(f"{note.number}", 0.62 * nsize)
            mark = InkBox([s + np.array([0.0, -0.4 * nsize], dtype=np.float32) for s in mark.strokes],
                          mark.width, mark.ascent + 0.4 * nsize, 0.0)
            indent = mark.width + 0.35 * nsize
            words = inline_words(list(note.inlines), self.setter, nsize, max_width=o.text_width - indent)
            lines = break_lines(words, o.text_width - indent, o.text_width - indent, space) or [[]]
            for k, line in enumerate(lines):
                box = self._line_box(line, space, nsize) if line else InkBox([], 0.0, 0.0, 0.0)
                if box.width > o.text_width - indent:
                    box = _scaled(box, (o.text_width - indent) / box.width)
                shifted = InkBox(
                    box.shifted(indent, 0.0) + (mark.strokes if k == 0 else []),
                    box.width + indent,
                    max(box.ascent, mark.ascent) if k == 0 else box.ascent,
                    box.descent,
                )
                out.append(shifted)
        self._collect_setter_issues()
        return out

    def paragraph(self, inlines: list[Inline], size: float, left: float, *, caps: bool = False,
                  first_left: float | None = None, right: float | None = None,
                  align: str = "left") -> list[tuple[float, float, InkBox, Page]]:
        """Write inline content as wrapped lines; returns ``(x, baseline, box, page)`` per line."""
        if self.setter.text_engine is not None:
            return self.setter.text_engine.layout_paragraph(
                self,
                inlines,
                size,
                left,
                caps=caps,
                first_left=first_left,
                right=right,
                align=align,
            )
        right = self.opt.text_right if right is None else right
        first_left = left if first_left is None else first_left
        words = inline_words(inlines, self.setter, size, caps=caps, max_width=right - left)
        self._collect_setter_issues()
        space = self.opt.word_gap * size
        placed = []
        for i, line in enumerate(break_lines(words, right - first_left, right - left, space)):
            if not line:  # an empty line from two forced breaks
                self.pages.skip(1)
                continue
            box = self._line_box(line, space, size)
            x0 = first_left if i == 0 else left
            avail = right - x0
            if box.width > avail > 0.0:  # a single word/formula wider than the line
                self._report_scale(avail / box.width, plain_text(inlines))
                box = _scaled(box, avail / box.width)
            if align == "center":
                x0 += 0.5 * (avail - box.width)
            notes = [n for w in line for n in getattr(w, "footnotes", ())]
            note_lines = self._note_lines(tuple(notes), size) if notes else None
            x, y = self.pages.place(box, x0 + self._jitter_x(), notes=note_lines)
            placed.append((x, y, box, self.pages.page))
        return placed

    def _report_scale(self, factor: float, source: str, minimum: float | None = None) -> None:
        """Report a line that had to be scaled below the readable minimum."""
        from .displaymath import MIN_DISPLAY_SCALE

        if factor < self.opt.readable_scale(MIN_DISPLAY_SCALE if minimum is None else minimum):
            self.report(Issue("scaled", source,
                              f"line scaled to {factor:.0%} to fit the width"))

    def caption(self, inlines: list[Inline]) -> None:
        """A caption under/over a table or figure: centered when it fits on one line."""
        o = self.opt
        size = o.font_size * 0.95
        self.pages.skip(0)
        self.paragraph(inlines, size, o.text_left + o.pitch, right=o.text_right - o.pitch, align="center")

    # -- blocks ------------------------------------------------------------

    def heading(self, block: Heading) -> None:
        o = self.opt
        level = max(1, min(block.level, 3))
        size = o.font_size * o.heading_scale[level - 1]
        self.pages.skip(2 if level == 1 else 1)
        keep = max(4, 1 + max(2 + o.extra_skip, o.min_line_rows) + o.min_line_rows
                   + (1 if level == 1 and size > 1.4 * o.pitch else 0))
        self.pages.keep_rows(keep)  # never leave a heading alone at the bottom
        lines = self.paragraph(block.inlines, size, o.text_left, caps=o.heading_caps)
        if level == 1 and lines:
            x, y, box, page = lines[-1]
            uy = y + box.descent * 0.6 + 2.0
            if not o.heading_caps and box.strokes:
                actual_low = max(float(s[:, 1].max()) for s in page.strokes[-len(box.strokes):])
                uy = max(uy, actual_low + 3.5)
            underline = [
                handdrawn.wobbly_line((x - 2.0, uy + float(self.rng.normal(0, 0.6))),
                                      (x + box.width + 4.0, uy + float(self.rng.normal(0, 0.8))),
                                      self.rng, wobble=0.004, max_wobble=1.2)
            ]
            self.pages.add_strokes(underline)
            self.pages.extend_last_block(underline)

    def para(self, block: Paragraph) -> None:
        o = self.opt
        self.pages.skip(1)
        indent = getattr(block, "indent", 0) * o.pitch
        self.paragraph(block.inlines, o.font_size, o.text_left + indent, right=o.text_right - indent,
                       align=getattr(block, "align", "left"))

    def list_block(self, block: ListBlock) -> None:
        o = self.opt
        size = o.font_size
        self.pages.skip(1)
        for n, item in enumerate(block.items):
            if o.blank_before_item and n and item.marker:
                self.pages.loosen(1)  # a blank row between items, not inside one
            marker_x = o.text_left + item.level * o.pitch
            inlines = item.inlines
            first_left = None
            marker = None
            text_x = marker_x + o.pitch
            label = getattr(item, "label", None) or [Text(item.marker)]
            if getattr(item, "kind", "") == "description":
                # Bold label at the start of the first line, the rest indented.
                bold = [Text(x.text, "".join(sorted(set(x.style + "b")))) if isinstance(x, Text) else x
                        for x in label]
                inlines = [*bold, Text(" "), *inlines]
                first_left = marker_x
                text_x = marker_x + 1.5 * o.pitch
                self.paragraph(inlines, size, text_x, first_left=first_left)
                continue
            if item.marker not in ("-", ""):
                if getattr(item, "label", None):
                    words = inline_words(label, self.setter, size)
                    self._collect_setter_issues()
                    marker = self._line_box(words, o.word_gap * size, size)
                else:
                    marker = self.setter.word(item.marker, size)
                indent = max(o.pitch, math.ceil((marker.width + 0.3 * size) / (0.5 * o.pitch)) * 0.5 * o.pitch)
                if indent <= 0.4 * (o.text_right - marker_x):
                    text_x = marker_x + indent
                else:
                    # A long label: write it as the start of the item's first
                    # line instead of hanging it in the margin.
                    inlines = [*label, Text(" "), *inlines]
                    first_left = marker_x
                    marker = None
            lines = self.paragraph(inlines, size, text_x, first_left=first_left)
            if not lines or first_left is not None or not item.marker:
                continue  # no marker: a label written inline, or the item goes on
            _, y, _, page = lines[0]  # the first line may be on the page before the last one
            page_idx = next(i for i, p in enumerate(self.pages.pages) if p is page)
            if marker is None:
                cx = marker_x + 0.35 * o.pitch + float(self.rng.normal(0, 0.4))
                cy = y - 0.3 * size + float(self.rng.normal(0, 0.3))
                mstrokes = _bullet((cx, cy), 0.16 * size, self.rng)
                self.pages.add_strokes(mstrokes, page)
                self.pages.record_block(page_idx, "marker", mstrokes)
            else:
                mstrokes = marker.shifted(marker_x + self._jitter_x(), y)
                self.pages.add_strokes(mstrokes, page)
                self.pages.record_block(page_idx, "marker", mstrokes)

    def display(self, block: DisplayMath) -> None:
        from .displaymath import layout_display

        layout_display(self, block)
        self._collect_setter_issues()

    def math_rows(self, block: MathRows) -> None:
        from .displaymath import layout_rows

        layout_rows(self, block)
        self._collect_setter_issues()

    def table(self, block: Table) -> None:
        from .tables import layout_table

        layout_table(self, block)
        self._collect_setter_issues()

    def figure(self, block: Figure) -> None:
        from .tables import layout_figure

        layout_figure(self, block)
        self._collect_setter_issues()

    def code(self, block: CodeBlock) -> None:
        o = self.opt
        size = o.font_size * o.code_scale
        left = o.text_left + o.pitch
        longest = max((len(line.rstrip()) for line in block.lines), default=0)
        advance = 0.62 * size
        k = o.shear
        avail = o.text_right - left
        if k:
            pad_l = max(0.0, -k * 0.9 * size, k * 0.4 * size)
            pad_r = max(0.0, k * 0.9 * size, -k * 0.4 * size)
            fit_width = max(1.0, avail - pad_l - pad_r)
        else:
            fit_width = avail
        if longest * advance > fit_width:
            advance = fit_width / longest
        self.pages.skip(1)
        for line in block.lines:
            if not line.strip():
                self.pages.skip(1)
                continue
            box = self.setter.monospace(line, size, advance)
            if self.setter.text_engine is not None:
                self.setter.text_engine.stats.non_prose_glyphs += 1
            if k and box.width > avail > 0.0:
                box = _scaled(box, avail / box.width)
            with self.pages.placing(kind="code"):
                self.pages.place(box, left + self._jitter_x())

    def rule(self, block: Rule) -> None:
        o = self.opt
        self.pages.skip(1)
        box = InkBox([handdrawn.wobbly_line((0.0, -0.3 * o.pitch), (o.text_width * 0.6, -0.3 * o.pitch),
                                            self.rng, wobble=0.004, max_wobble=1.0)],
                     o.text_width * 0.6, 0.3 * o.pitch, 0.0)
        with self.pages.placing(kind="rule"):
            self.pages.place(box, o.text_left + 0.2 * o.text_width, wobble=False)

    def vspace(self, block: VSpace) -> None:
        self.pages.skip(max(0, block.rows) + 1)

    def page_break(self, block: PageBreak) -> None:
        if not self.pages.at_page_top:
            self.pages.new_page()

    def note(self, block: Note) -> None:
        # The content the note is about follows it; it may start a new page.
        self._waiting.append(block.issue)

    def run(self, doc: Document) -> list[Page]:
        if self.setter.text_engine is not None and hasattr(self.setter.text_engine, "prefetch_document"):
            self.setter.text_engine.prefetch_document(self, doc)
        handlers = {
            Heading: self.heading,
            Paragraph: self.para,
            ListBlock: self.list_block,
            DisplayMath: self.display,
            MathRows: self.math_rows,
            CodeBlock: self.code,
            Rule: self.rule,
            Table: self.table,
            Figure: self.figure,
            VSpace: self.vspace,
            PageBreak: self.page_break,
            Note: self.note,
        }
        for block in doc.blocks:
            handler = handlers.get(type(block))
            if handler is None:
                raise TypeError(f"unknown block {type(block).__name__}")
            handler(block)
        self._collect_setter_issues()
        self._place_waiting()
        pages = self.pages.finish()
        self.layout_info = LayoutInfo(
            options=self.opt,
            blocks=list(self.pages.blocks),
            baselines=list(self.pages.baselines),
            table_cells_source=self.pages.table_cells_source,
            table_cells_rendered=self.pages.table_cells_rendered,
        )
        return pages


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
    *,
    base_dir: str | Path | None = None,
) -> list[Page]:
    """Lay out a document into pages of strokes."""
    options = options or setter.opt
    rng = rng if rng is not None else setter.rng
    layout = DocumentLayout(setter, options, rng, base_dir=Path(base_dir) if base_dir is not None else None)
    pages = layout.run(doc)
    setter.layout_issues = layout.issues
    setter.layout_info = layout.layout_info
    return pages
