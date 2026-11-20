"""Formula engine: matplotlib mathtext layout + handwritten symbols.

mathtext (fontset ``dejavusans``) turns LaTeX into positioned font glyphs and
rule rectangles. Every glyph is then replaced by a handwritten symbol from the
bank, scaled to the box of the glyph; rules (fraction bars, overlines) become
slightly wobbly hand-drawn lines and the radical sign is drawn in one stroke
together with its overline.

The engine also accepts the *normalized* LaTeX of MathWriting labels as far as
mathtext can lay it out (``\\le``, ``\\ne``, ``\\lt``, ``\\limits``... are
translated). Anything mathtext cannot parse (matrices, ``\\underbrace``,
multi-line formulas) raises :class:`UnsupportedFormula`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import matplotlib
import numpy as np
from matplotlib.font_manager import FontProperties
from matplotlib.mathtext import MathTextParser

from .. import handdrawn
from ..glyphs import PUA_ALIASES, GlyphWriter, Jitter, glyph_metrics
from ..ink import FormulaInk, Stroke
from ..symbols import SymbolBank, default_bank
from .base import UnsupportedFormula

# mathtext is laid out at this size and divided back to em units; a large
# value keeps mathtext's rounding of the box height negligible.
_LAYOUT_SIZE = 1000.0

_RADICAL = 0x221A

# Control words mathtext does not know -> equivalent it does.
_ALIASES: dict[str, str] = {
    "le": r"\leq",
    "ge": r"\geq",
    "ne": r"\neq",
    "lt": "<",
    "gt": ">",
    "iff": r"\Leftrightarrow",
    "implies": r"\Rightarrow",
    "impliedby": r"\Leftarrow",
    "land": r"\wedge",
    "lor": r"\vee",
    "lnot": r"\neg",
    "gets": r"\leftarrow",
    "tfrac": r"\frac",
    "cfrac": r"\dfrac",
    "stackrel": r"\overset",
    "lvert": "|",
    "rvert": "|",
    "lVert": r"\|",
    "rVert": r"\|",
    "mbox": r"\text",
    "textrm": r"\text",
    "textnormal": r"\text",
    "textbf": r"\mathbf",
    "textit": r"\mathit",
    "bm": r"\boldsymbol",
    "dotsc": r"\ldots",
    "dotsb": r"\cdots",
    "dotsm": r"\cdots",
    "square": r"\boxdot",
    "mathds": r"\mathbb",
    # No calligraphic/fraktur hand in the bank: write the plain letter.
    "mathcal": r"\mathit",
    "mathscr": r"\mathit",
    "mathfrak": r"\mathit",
    "R": r"\mathbb{R}",
    "N": r"\mathbb{N}",
    "Z": r"\mathbb{Z}",
    "Q": r"\mathbb{Q}",
    "C": r"\mathbb{C}",
}

# Control words that only tune TeX's layout: dropped.
_DROPPED = frozenset(
    "limits nolimits displaystyle textstyle scriptstyle scriptscriptstyle "
    "big Big bigg Bigg bigl bigr bigm Bigl Bigr Bigm biggl biggr biggm Biggl Biggr Biggm "
    "nonumber notag middle".split()
)

# Control words taking one braced argument that is dropped with them.
_DROPPED_WITH_ARG = ("label", "tag")

# Constructs that need a layout mathtext does not have.
_UNSUPPORTED = re.compile(r"\\(begin|end|hline|cline|multicolumn|underbrace|overbrace|over|choose|atop)\b")

# Matrix-like environments: name -> (left delimiter, right delimiter).
_MATRIX_ENVS: dict[str, tuple[str, str]] = {
    "matrix": ("", ""),
    "smallmatrix": ("", ""),
    "array": ("", ""),
    "pmatrix": ("(", ")"),
    "bmatrix": ("[", "]"),
    "Bmatrix": (r"\{", r"\}"),
    "vmatrix": ("|", "|"),
    "Vmatrix": (r"\|", r"\|"),
    "cases": (r"\{", "."),
}
_INNER_ENV = re.compile(
    # Only ``array`` has a column spec (``\begin{array}{lcr}``); in the other
    # environments a leading brace group is the first cell.
    r"\\begin\{(%s)\*?\}(?:(?<=\{array\})\s*\{([^{}]*)\})?((?:(?!\\begin\{|\\end\{).)*?)\\end\{\1\*?\}"
    % "|".join(_MATRIX_ENVS),
    re.DOTALL,
)
_DELIM_PAIRS = {"(": ")", "[": "]", "|": "|", r"\{": r"\}", r"\|": r"\|", r"\langle": r"\rangle"}

_CONTROL_WORD = re.compile(r"\\([A-Za-z]+)\*?")
_BIG_OPERATOR = re.compile(
    r"\\(sum|prod|coprod|bigcup|bigcap|bigoplus|bigotimes|bigvee|bigwedge|"
    r"lim|limsup|liminf|max|min|sup|inf|argmax|argmin)(?![A-Za-z])(?=\s*[_^])"
)


def _stack_rows(cells: list[str]) -> str:
    """Stack cells vertically with nested rule-less fractions (balanced tree)."""
    if len(cells) == 1:
        return "{%s}" % (cells[0] or r"\,")
    mid = (len(cells) + 1) // 2
    return r"{\genfrac{}{}{0}{0}%s%s}" % (_stack_rows(cells[:mid]), _stack_rows(cells[mid:]))


_HSPACE_UNIT: float | None = None


def _hspace_unit() -> float:
    """Width (em) of mathtext's ``\\hspace{1}``."""
    global _HSPACE_UNIT
    if _HSPACE_UNIT is None:
        _HSPACE_UNIT = _layout_cached(r"a\hspace{1}").width - _layout_cached("a").width
    return _HSPACE_UNIT


def _cell_width(cell: str, inline: bool) -> float:
    """Width (em) of a matrix cell laid out on its own."""
    if not cell.strip():
        return 0.0
    prepared = normalize_latex(cell, inline=inline)
    try:
        return _layout_cached(prepared).width
    except Exception as exc:  # mathtext raises ValueError with a pyparsing message
        reason = str(exc).strip().splitlines()
        raise UnsupportedFormula(reason[-1] if reason else type(exc).__name__) from None


def _matrix_body(env: str, body: str, spec: str | None = None, inline: bool = False) -> str:
    """Rows of a matrix stacked with rule-less fractions.

    Each row is laid out as one line, so the cells of a row always share a
    baseline. Columns line up because every cell is padded (``\\hspace``) to
    the measured width of the widest cell of its column.
    """
    body = re.sub(r"\\(hline|cline\{[^{}]*\})", " ", body)
    rows = re.split(r"\\\\(?:\s*\[[^\]]*\])?", body)
    while rows and not rows[-1].strip():
        rows.pop()
    if not rows:
        return r"\,"
    table = [[c.strip() for c in re.split(r"(?<!\\)&", row)] for row in rows]
    if env == "cases":
        table = [[r" \quad ".join(c for c in row if c)] for row in table]
    ncols = max(len(row) for row in table)
    table = [row + [""] * (ncols - len(row)) for row in table]
    align = [c for c in (spec or "") if c in "lcr"]
    if env == "cases":
        align = ["l"]
    align += ["c"] * (ncols - len(align))
    widths = [[_cell_width(cell, inline) for cell in row] for row in table]
    col_width = [max(w[c] for w in widths) for c in range(ncols)]
    unit = _hspace_unit()
    lines = []
    for row, row_widths in zip(table, widths):
        cells = []
        for c, (cell, w) in enumerate(zip(row, row_widths)):
            pad = (col_width[c] - w) / unit
            left = {"l": 0.0, "c": 0.5 * pad, "r": pad}[align[c]]
            parts = []
            if left > 1e-4:
                parts.append(r"\hspace{%.4f}" % left)
            if cell:
                parts.append("{%s}" % cell)
            if pad - left > 1e-4:
                parts.append(r"\hspace{%.4f}" % (pad - left))
            cells.append("".join(parts) or r"\,")
        lines.append(r"\quad ".join(cells))
    return _stack_rows(lines)


def _rewrite_matrices(text: str, inline: bool = False) -> str:
    """Rewrite matrix environments (innermost first) into mathtext constructs.

    mathtext has no tabular layout. The matrix becomes a stack of rule-less
    fractions (``\\genfrac{}{}{0}{0}``) of whole rows, cells are separated by
    ``\\quad`` and delimiters written around the environment are made to stretch.
    """
    while True:
        match = _INNER_ENV.search(text)
        if match is None:
            return text
        env = match.group(1)
        inner = _matrix_body(env, match.group(3), match.group(2), inline)
        start, end = match.start(), match.end()
        before = text[:start].rstrip()
        after = text[end:].lstrip()
        left, right = _MATRIX_ENVS[env]
        if not left:
            for opener in sorted(_DELIM_PAIRS, key=len, reverse=True):
                closer = _DELIM_PAIRS[opener]
                if (
                    before.endswith(opener)
                    and not re.search(r"\\(left|big|Big|bigg|Bigg)l?\s*\\?$", before[: len(before) - len(opener)])
                    and after.startswith(closer)
                ):
                    left, right = opener, closer
                    start = len(before) - len(opener)
                    end = len(text) - len(after) + len(closer)
                    break
        if left:
            replacement = r"{\left%s %s \right%s}" % (left, inner, right)
        else:
            replacement = "{%s}" % inner
        text = text[:start] + replacement + text[end:]


def normalize_latex(latex: str, *, inline: bool = False) -> str:
    """Translate (MathWriting-normalized) LaTeX to what mathtext accepts.

    Raises :class:`UnsupportedFormula` for constructs known to be impossible.
    """
    text = latex.strip()
    if not text:
        raise UnsupportedFormula("empty formula")
    if re.search(r"(?<!\\)\$", text):
        raise UnsupportedFormula("stray $")
    for name in _DROPPED_WITH_ARG:
        text = re.sub(r"\\%s\*?\s*\{[^{}]*\}" % name, "", text)
    text = _rewrite_matrices(text, inline)
    match = _UNSUPPORTED.search(text)
    if match:
        raise UnsupportedFormula(f"unsupported construct \\{match.group(1)}")
    # Outside of a matrix, MathWriting labels use "\\" for the set minus
    # (a backslash written by hand), not for a line break.
    text = text.replace("\\\\", r"\backslash ")
    if re.search(r"(?<!\\)&", text):
        raise UnsupportedFormula("alignment tab outside of a supported environment")
    text = re.sub(r"\\sqrt\s*\[\s*\]", r"\\sqrt", text)  # empty root index
    text = text.replace(r"\not\in", r"\notin").replace(r"\not=", r"\neq")
    text = text.replace(r"\&", r"\text{&}")

    def replace(match: re.Match) -> str:
        name = match.group(1)
        if name in _DROPPED:
            return " "
        if name == "frac":
            return r"\dfrac"  # people write fractions full size, also inline
        if name in _ALIASES:
            alias = _ALIASES[name]
            # Keep a separator so that "\le x" does not become "\leqx".
            return alias + " " if alias[-1].isalpha() else alias
        return match.group(0).rstrip("*") if name == "operatorname" else match.group(0)

    text = _CONTROL_WORD.sub(replace, text)
    if inline:
        # In running text, limits go beside big operators, as TeX does in text
        # style (mathtext only places them over/under a bare operator).
        text = _BIG_OPERATOR.sub(r"{\\\1}", text)
    if not text.strip():
        raise UnsupportedFormula("empty formula")
    return text


@dataclass(frozen=True)
class LaidGlyph:
    """A font glyph of the layout. ``(x, y)`` is its origin; em units, y down."""

    codepoint: int
    font_path: str
    fontsize: float  # em (1.0 = base size, 0.7 = first script level...)
    x: float
    y: float

    def box(self) -> tuple[float, float, float, float] | None:
        """Ink box ``(xmin, ymin, xmax, ymax)`` of the font glyph, y down."""
        m = glyph_metrics(self.font_path, self.codepoint)
        if m is None:
            return None
        return (
            self.x + m.xmin * self.fontsize,
            self.y - m.ymax * self.fontsize,
            self.x + m.xmax * self.fontsize,
            self.y - m.ymin * self.fontsize,
        )


@dataclass(frozen=True)
class FormulaLayout:
    """mathtext layout in em units, origin at the left end of the baseline."""

    glyphs: tuple[LaidGlyph, ...]
    rules: tuple[tuple[float, float, float, float], ...]  # xmin, ymin, xmax, ymax
    width: float
    height: float  # above the baseline
    depth: float  # below the baseline


_PARSER: MathTextParser | None = None
_PUA_DONE = False


def _parse(prepared: str):
    global _PARSER
    if _PARSER is None:
        _PARSER = MathTextParser("path")
    prop = FontProperties(size=_LAYOUT_SIZE, math_fontfamily="dejavusans")
    with matplotlib.rc_context({"mathtext.default": "it", "mathtext.fallback": "cm"}):
        return _PARSER.parse(f"${prepared}$", dpi=72, prop=prop)


def _register_pua_aliases() -> None:
    """Learn which private-use glyphs mathtext uses for ``\\mathbb`` letters.

    With italic as the default style, mathtext draws e.g. ``\\mathbb{E}`` with
    a private-use glyph of STIX; map it back to U+1D53C so that the symbol
    bank (``\\mathbb{E}``) or the plain letter can be used.
    """
    global _PUA_DONE
    if _PUA_DONE:
        return
    _PUA_DONE = True
    import string
    import unicodedata

    for ch in string.ascii_letters + string.digits:
        kind = "CAPITAL" if ch.isupper() else ("SMALL" if ch.islower() else "DIGIT")
        name = f"MATHEMATICAL DOUBLE-STRUCK {kind} {ch.upper() if kind != 'DIGIT' else unicodedata.name(ch).split()[-1]}"
        try:
            target = ord(unicodedata.lookup(name))
        except KeyError:
            continue
        try:
            glyphs = _parse(r"\mathbb{%s}" % ch).glyphs
        except Exception:  # noqa: BLE001
            continue
        for item in glyphs:
            code = int(item[2])
            if 0xE000 <= code <= 0xF8FF:
                PUA_ALIASES[(Path(str(item[0].fname)).name, code)] = target


@lru_cache(maxsize=2048)
def _layout_cached(prepared: str) -> FormulaLayout:
    parsed = _parse(prepared)
    k = 1.0 / _LAYOUT_SIZE
    glyphs = []
    for item in parsed.glyphs:
        # (font, fontsize, codepoint, [glyph index,] x, y); y is up from the baseline.
        font, fontsize, codepoint = item[0], item[1], item[2]
        if 0xE000 <= int(codepoint) <= 0xF8FF:
            _register_pua_aliases()
        ox, oy = item[-2], item[-1]
        glyphs.append(
            LaidGlyph(int(codepoint), str(font.fname), float(fontsize) * k, float(ox) * k, -float(oy) * k)
        )
    rules = []
    for x, y, w, h in parsed.rects:
        rules.append((float(x) * k, -float(y + h) * k, float(x + w) * k, -float(y) * k))
    depth = float(parsed.depth) * k
    return FormulaLayout(
        glyphs=tuple(glyphs),
        rules=tuple(rules),
        width=float(parsed.width) * k,
        height=float(parsed.height) * k - depth,
        depth=depth,
    )


def layout_formula(latex: str, *, inline: bool = False) -> FormulaLayout:
    """Lay out LaTeX with mathtext. Raises :class:`UnsupportedFormula`."""
    prepared = normalize_latex(latex, inline=inline)
    try:
        layout = _layout_cached(prepared)
    except UnsupportedFormula:
        raise
    except Exception as exc:  # mathtext raises ValueError with a pyparsing message
        reason = str(exc).strip().splitlines()
        raise UnsupportedFormula(reason[-1] if reason else type(exc).__name__) from None
    if not layout.glyphs and not layout.rules:
        raise UnsupportedFormula("formula has no visible content")
    return layout


class MathtextEngine:
    """``FormulaEngine`` that needs no training: layout + symbol bank.

    ``MathtextEngine()`` loads the generic bank built from MathWriting on first
    use. ``style_seed`` selects the "hand" (which variants of each symbol are
    used); the ``rng`` given to :meth:`render` drives everything else.
    """

    name = "mathtext"
    #: ``render`` accepts ``inline=True`` (text-style fractions).
    supports_inline = True

    def __init__(
        self,
        bank: SymbolBank | None = None,
        *,
        style_seed: int = 0,
        pool_size: int | None = 2,
        jitter: Jitter | None = None,
        writer: GlyphWriter | None = None,
    ):
        self._bank = bank
        self._style_seed = style_seed
        self._pool_size = pool_size
        self._jitter = jitter
        self._writer = writer

    @property
    def writer(self) -> GlyphWriter:
        if self._writer is None:
            bank = self._bank if self._bank is not None else default_bank()
            self._writer = GlyphWriter(
                bank, style_seed=self._style_seed, pool_size=self._pool_size, jitter=self._jitter
            )
        return self._writer

    def supports(self, latex: str, *, inline: bool = False) -> bool:
        """Whether :meth:`render` can lay out ``latex`` (needs no symbol bank)."""
        try:
            layout_formula(latex, inline=inline)
        except UnsupportedFormula:
            return False
        return True

    def layout(self, latex: str, *, inline: bool = False) -> FormulaLayout:
        return layout_formula(latex, inline=inline)

    def render(self, latex: str, rng: np.random.Generator, *, inline: bool = False) -> FormulaInk:
        layout = layout_formula(latex, inline=inline)
        writer = self.writer
        strokes: list[Stroke] = []
        used_rules: set[int] = set()
        for glyph in layout.glyphs:
            if glyph.codepoint == _RADICAL:
                strokes.append(self._radical(glyph, layout, used_rules, rng))
                writer.coverage.record(_RADICAL, "procedural", "radical")
                continue
            if not writer.can_write(glyph.codepoint, glyph.font_path):
                if chr(glyph.codepoint).isspace():
                    continue
                raise UnsupportedFormula(f"no way to write U+{glyph.codepoint:04X}")
            placed = writer.write(glyph.codepoint, glyph.font_path, glyph.fontsize, glyph.x, glyph.y, rng)
            strokes.extend(placed.strokes)
        for i, (x0, y0, x1, y1) in enumerate(layout.rules):
            if i in used_rules:
                continue
            if (x1 - x0) >= (y1 - y0):
                y = 0.5 * (y0 + y1)
                strokes.append(
                    handdrawn.wobbly_line(
                        (x0 + float(rng.normal(-0.005, 0.01)), y + float(rng.normal(0.0, 0.006))),
                        (x1 + float(rng.normal(0.01, 0.012)), y + float(rng.normal(0.0, 0.006))),
                        rng,
                        wobble=0.01,
                        max_wobble=0.018,
                    )
                )
            else:
                x = 0.5 * (x0 + x1)
                strokes.append(handdrawn.wobbly_line((x, y0), (x, y1), rng, wobble=0.01, max_wobble=0.018))
        return FormulaInk(strokes=strokes, width=layout.width, height=layout.height, depth=layout.depth)

    @staticmethod
    def _radical(
        glyph: LaidGlyph, layout: FormulaLayout, used_rules: set[int], rng: np.random.Generator
    ) -> Stroke:
        """Radical sign and its overline (the rule that starts at its top right)."""
        box = glyph.box()
        if box is None:
            box = (glyph.x, glyph.y - 0.8 * glyph.fontsize, glyph.x + 0.6 * glyph.fontsize, glyph.y)
        left, top, right, bottom = box
        tol = 0.12 * glyph.fontsize
        best = None
        for i, (x0, y0, x1, y1) in enumerate(layout.rules):
            if i in used_rules or (x1 - x0) < (y1 - y0):
                continue
            # The overline starts where the radical ends and sits on top of it.
            if abs(x0 - right) <= tol and abs(y1 - top) <= tol:
                miss = abs(x0 - right) + abs(y1 - top)
                if best is None or miss < best[0]:
                    best = (miss, i)
        end = None
        if best is not None:
            used_rules.add(best[1])
            x0, y0, x1, y1 = layout.rules[best[1]]
            top = 0.5 * (y0 + y1)
            end = x1
        return handdrawn.radical(left, right, top, bottom, end, rng, unit=glyph.fontsize)
