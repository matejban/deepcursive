"""Formula engine: matplotlib mathtext layout + handwritten symbols.

mathtext (fontset ``dejavusans``) turns LaTeX into positioned font glyphs and
rule rectangles. Every glyph is then replaced by a handwritten symbol from the
bank, scaled to the box of the glyph; rules (fraction bars, overlines) become
slightly wobbly hand-drawn lines and the radical sign is drawn in one stroke
together with its overline.

The engine also accepts the *normalized* LaTeX of MathWriting labels as far as
mathtext can lay it out (``\\le``, ``\\ne``, ``\\lt``, ``\\limits``... are
translated). Anything mathtext cannot parse (multi-line formulas, unknown
commands) raises :class:`UnsupportedFormula`.

Decorations mathtext does not have (``\\boxed``, ``\\cancel``,
``\\bcancel``, ``\\xcancel``, ``\\underbrace``, ``\\overbrace``) are laid
out as their content between invisible zero-height *marker* glyphs; after
the layout the markers tell where the content is, and the box, the strike
or the brace is drawn by hand around it. Matrix rows carry markers too, so
that their baselines can be spaced evenly.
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
from ..lengths import skip_row_spacing
from ..symbols import SymbolBank, default_bank
from .base import UnsupportedFormula

# mathtext is laid out at this size and divided back to em units; a large
# value keeps mathtext's rounding of the box height negligible.
_LAYOUT_SIZE = 1000.0

_RADICAL = 0x221A

# Control words mathtext does not know -> equivalent it does.
_ALIASES: dict[str, str] = {
    "coloneqq": ":=",
    "eqqcolon": "=:",
    "bmod": r"\mathrm{mod}",
    "dotsi": r"\cdots",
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
    "limits nolimits displaystyle textstyle scriptstyle scriptscriptstyle mathstrut strut "
    "big Big bigg Bigg bigl bigr bigm Bigl Bigr Bigm biggl biggr biggm Biggl Biggr Biggm "
    "nonumber notag middle".split()
)

# Control words taking one braced argument that is dropped with them.
_DROPPED_WITH_ARG = ("label", "tag", "vphantom", "color")

# Constructs that need a layout mathtext does not have.
_UNSUPPORTED = re.compile(r"\\(begin|end|hline|cline|multicolumn|over|choose|atop)\b")

# --------------------------------------------------------------------------
# Markers: invisible glyphs of zero height that mathtext lays out like any
# other character. A pair of them around a group tells where the group ended
# up; the advance of the space-like ones is cancelled with \hspace.
# --------------------------------------------------------------------------

DECORATIONS = ("boxed", "cancel", "bcancel", "xcancel", "underbrace", "overbrace", "matrix", "label")
# Zero-width format characters first, then spaces (their advance is cancelled).
_MARK_CODES = (0x2061, 0x2062, 0x2063, 0x2064, 0x2060, 0x206A, 0x206B, 0x2028,
               0x2029, 0x200B, 0x200C, 0x200D, 0x2000, 0x2001, 0x2002, 0x2003)
_ZERO_WIDTH = frozenset(_MARK_CODES[:12])
#: kind -> (open code, close code)
_MARK_PAIRS = {kind: (_MARK_CODES[2 * k], _MARK_CODES[2 * k + 1]) for k, kind in enumerate(DECORATIONS)}
_MARK_OPEN = {o: kind for kind, (o, c) in _MARK_PAIRS.items()}
_MARK_CLOSE = {c: kind for kind, (o, c) in _MARK_PAIRS.items()}
_ROW_MARK = 0x2800
MARKERS = frozenset(_MARK_CODES) | {_ROW_MARK}
_MARKER_CHARS = re.compile("[%s]" % "".join(chr(c) for c in MARKERS))
_DECORATION_CMD = re.compile(r"\\(boxed|fbox|cancel|bcancel|xcancel|underbrace|overbrace)\s*(?=\{)")
#: Room between a box and its content, em.
BOX_PAD = 0.32


def _marker(code: int) -> str:
    """A marker glyph whose advance is cancelled (net width zero)."""
    width = _layout_cached(chr(code)).width if code not in _ZERO_WIDTH else 0.0
    if width <= 0.0:
        return "{%s}" % chr(code)
    return r"{%s}\hspace{-%.4f}" % (chr(code), width / _hspace_unit())


def _brace_group(text: str, start: int) -> tuple[str, int] | None:
    """``{...}`` at ``text[start]`` (after spaces): content and index after it."""
    i = start
    while i < len(text) and text[i] == " ":
        i += 1
    if i >= len(text) or text[i] != "{":
        return None
    depth = 0
    j = i
    while j < len(text):
        c = text[j]
        if c == "\\":
            j += 2
            continue
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return text[i + 1 : j], j + 1
        j += 1
    return None


def _script_arg(text: str, start: int, sign: str) -> tuple[str, int] | None:
    """``_{...}``/``_x`` (or ``^``) at ``text[start]``: the argument and the index after it."""
    i = start
    while i < len(text) and text[i] == " ":
        i += 1
    if i >= len(text) or text[i] != sign:
        return None
    grp = _brace_group(text, i + 1)
    if grp is not None:
        return grp
    m = re.match(r"\s*(\\[A-Za-z]+|\S)", text[i + 1 :])
    return (m.group(1), i + 1 + m.end()) if m else None


def _rewrite_decorations(text: str) -> str:
    """Replace decorations by their content between markers (innermost first)."""
    out: list[str] = []
    i = 0
    while True:
        m = _DECORATION_CMD.search(text, i)
        if m is None:
            out.append(text[i:])
            return "".join(out)
        grp = _brace_group(text, m.end())
        if grp is None:
            out.append(text[i : m.end()])
            i = m.end()
            continue
        out.append(text[i : m.start()])
        kind = "boxed" if m.group(1) == "fbox" else m.group(1)
        content = _rewrite_decorations(grp[0]) if m.group(1) != "fbox" else r"\text{%s}" % grp[0]
        o, c = _MARK_PAIRS[kind]
        core = "%s%s%s" % (_marker(o), content, _marker(c))
        j = grp[1]
        if kind == "boxed":
            pad = BOX_PAD / _hspace_unit()
            rep = r"{\hspace{%.4f}{%s}\hspace{%.4f}}" % (pad, core, pad)
        elif kind in ("underbrace", "overbrace"):
            arg = _script_arg(text, j, "_" if kind == "underbrace" else "^")
            if arg is not None:
                lo, lc = _MARK_PAIRS["label"]
                label = _marker(lo) + _rewrite_decorations(arg[0]) + _marker(lc)
                j = arg[1]
                # A phantom parenthesis lifts the label off the content: room for the brace.
                cmd = r"\underset" if kind == "underbrace" else r"\overset"
                strut = r"\phantom{(}" if kind == "underbrace" else r"\phantom{y}"
                rep = r"{%s{%s%s}{%s}}" % (cmd, strut, label, core)
            else:
                rep = r"{%s{\phantom{(}}{%s}}" % (r"\underset" if kind == "underbrace" else r"\overset", core)
        else:
            rep = "{%s}" % core
        out.append(rep)
        i = j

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
    r"\\begin\{(%s)\*?\}(?:(?<=\{array\})\s*(?:\[[tbc]\]\s*)?\{([^{}]*)\})?((?:(?!\\begin\{|\\end\{).)*?)\\end\{\1\*?\}"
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
    rows = []
    start = 0
    for m in re.finditer(r"\\\\", body):
        if m.start() < start:
            continue
        rows.append(body[start : m.start()])
        start = skip_row_spacing(body, m.end())
    rows.append(body[start:])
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
        lines.append(_marker(_ROW_MARK) + r"\quad ".join(cells))
    o, c = _MARK_PAIRS["matrix"]
    return "{%s%s%s}" % (_marker(o), _stack_rows(lines), _marker(c))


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
    text = _MARKER_CHARS.sub("", text)
    for name in _DROPPED_WITH_ARG:
        text = re.sub(r"\\%s\*?\s*\{[^{}]*\}" % name, "", text)
    text = re.sub(r"\\(smash|textcolor\s*\{[^{}]*\})\s*(?=\{)", "", text)  # keep the argument
    # Three dots over a letter (mathtext has no \dddot).
    text = re.sub(r"\\dddot\s*(\{[^{}]*\}|\\[A-Za-z]+|[^\s{}\\])",
                  lambda m: r"\overset{\cdot\cdot\cdot}{%s}" % m.group(1).strip("{}"), text)
    text = re.sub(r"\\pmod\s*\{([^{}]*)\}", r"\\quad(\\mathrm{mod}\\ \1)", text)
    text = re.sub(r"\\x(right|left)arrow\s*\{([^{}]*)\}", r"\\overset{\2}{\\long\1arrow}", text)
    text = re.sub(r"\\(eqref|ref)\s*\{[^{}]*\}", r"\\text{(?)}", text)
    # Handwritten letters are wider than the font's: words inside \text need a
    # wider space to stay apart (two spaces are about a handwritten word gap).
    text = re.sub(r"\\(text|textrm|textnormal|mbox|textit|textbf)\s*\{([^{}]*)\}",
                  lambda m: "\\%s{%s}" % (m.group(1), re.sub(r" +", "  ", m.group(2))), text)
    text = _rewrite_decorations(text)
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
        glyph_source=None,
    ):
        self._bank = bank
        self._style_seed = style_seed
        self._pool_size = pool_size
        self._jitter = jitter
        self._writer = writer
        self._glyph_source = glyph_source

    @property
    def writer(self) -> GlyphWriter:
        if self._writer is None:
            bank = self._bank if self._bank is not None else default_bank()
            self._writer = GlyphWriter(
                bank,
                style_seed=self._style_seed,
                pool_size=self._pool_size,
                jitter=self._jitter,
                glyph_source=self._glyph_source,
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
        decorations: list[_Decoration] = []
        if any(g.codepoint in MARKERS for g in layout.glyphs):
            glyphs, rules = _even_matrix_rows(list(layout.glyphs), list(layout.rules))
            decorations = _find_decorations(glyphs, rules)
            _make_room_for_braces(glyphs, decorations, rules)
            layout = FormulaLayout(tuple(glyphs), tuple(rules), layout.width, layout.height, layout.depth)
        writer = self.writer
        glyph_ink: dict[int, list[Stroke]] = {}
        rule_ink: dict[int, Stroke] = {}
        used_rules: set[int] = set()
        for i, glyph in enumerate(layout.glyphs):
            if glyph.codepoint in MARKERS:
                continue
            if glyph.codepoint == _RADICAL:
                glyph_ink[i] = [self._radical(glyph, layout, used_rules, rng)]
                writer.coverage.record(_RADICAL, "procedural", "radical")
                continue
            if not writer.can_write(glyph.codepoint, glyph.font_path):
                if chr(glyph.codepoint).isspace():
                    continue
                raise UnsupportedFormula(f"no way to write U+{glyph.codepoint:04X}")
            placed = writer.write(glyph.codepoint, glyph.font_path, glyph.fontsize, glyph.x, glyph.y, rng)
            glyph_ink[i] = list(placed.strokes)
        for i, (x0, y0, x1, y1) in enumerate(layout.rules):
            if i in used_rules:
                continue
            if (x1 - x0) >= (y1 - y0):
                y = 0.5 * (y0 + y1)
                rule_ink[i] = handdrawn.wobbly_line(
                    (x0 + float(rng.normal(-0.005, 0.01)), y + float(rng.normal(0.0, 0.006))),
                    (x1 + float(rng.normal(0.01, 0.012)), y + float(rng.normal(0.0, 0.006))),
                    rng,
                    wobble=0.01,
                    max_wobble=0.018,
                )
            else:
                x = 0.5 * (x0 + x1)
                rule_ink[i] = handdrawn.wobbly_line((x, y0), (x, y1), rng, wobble=0.01, max_wobble=0.018)
        strokes: list[Stroke] = [s for i in sorted(glyph_ink) for s in glyph_ink[i]]
        strokes += [rule_ink[i] for i in sorted(rule_ink)]
        for deco in decorations:
            strokes.extend(_decoration_strokes(deco, glyph_ink, rule_ink, rng))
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


# --------------------------------------------------------------------------
# Marker post-processing: even matrix rows, decorations
# --------------------------------------------------------------------------


def _content_box(glyphs: list[LaidGlyph], rules: list, lo: int, hi: int, x_lo: float, x_hi: float):
    """Ink box of the glyphs ``glyphs[lo:hi]`` (markers excluded) and the rules among them."""
    boxes = [g.box() for g in glyphs[lo:hi] if g.codepoint not in MARKERS]
    boxes = [b for b in boxes if b is not None]
    if not boxes:
        return None
    x0 = min(b[0] for b in boxes)
    y0 = min(b[1] for b in boxes)
    x1 = max(b[2] for b in boxes)
    y1 = max(b[3] for b in boxes)
    for rx0, ry0, rx1, ry1 in rules:
        cx, cy = 0.5 * (rx0 + rx1), 0.5 * (ry0 + ry1)
        if x_lo - 1e-3 <= cx <= x_hi + 1e-3 and y0 - 0.2 <= cy <= y1 + 0.2:
            x0, x1 = min(x0, rx0), max(x1, rx1)
            y0, y1 = min(y0, ry0), max(y1, ry1)
    return x0, y0, x1, y1


def _even_matrix_rows(glyphs: list[LaidGlyph], rules: list) -> tuple[list[LaidGlyph], list]:
    """Space the rows of every matrix evenly.

    mathtext stacks the rows as a tree of rule-less fractions, which leaves
    uneven gaps from three rows on. Every row is at least as tall as a strut
    (an ordinary line of letters) and the gaps between consecutive rows are
    made equal, so rows of letters get equal baseline distances and a tall
    row (a fraction) gets the room it needs. The first and the last row stay
    where they are, so the delimiters still fit.
    """
    o_code, c_code = _MARK_PAIRS["matrix"]
    stack: list[dict] = []
    matrices: list[dict] = []
    for i, g in enumerate(glyphs):
        if g.codepoint == o_code:
            stack.append({"open": i, "rows": []})
        elif g.codepoint == c_code and stack:
            m = stack.pop()
            m["close"] = i
            matrices.append(m)
        elif g.codepoint == _ROW_MARK and stack:
            stack[-1]["rows"].append(i)
    for m in matrices:  # inner matrices close first
        rows = m["rows"]
        if len(rows) < 3:
            continue
        x_lo = glyphs[m["open"]].x
        x_hi = glyphs[m["close"]].x
        bounds = rows + [m["close"]]
        info = []
        for k in range(len(rows)):
            base = glyphs[rows[k]].y
            fs = glyphs[rows[k]].fontsize
            box = _content_box(glyphs, [], rows[k] + 1, bounds[k + 1], x_lo, x_hi)
            asc = base - box[1] if box else 0.6 * fs
            desc = box[3] - base if box else 0.2 * fs
            # A strut (TeX-like): rows of ordinary letters all count as equally tall.
            info.append((base, max(asc, 0.76 * fs), max(desc, 0.24 * fs)))
        span = info[-1][0] - info[0][0]
        n = len(info)
        need = sum(info[k][2] + info[k + 1][1] for k in range(n - 1))
        gap = (span - need) / (n - 1)
        if gap <= 0.05:
            continue
        targets = [info[0][0]]
        for k in range(1, n):
            targets.append(targets[-1] + info[k - 1][2] + gap + info[k][1])
        shifts = [t - b for t, (b, _, _) in zip(targets, info)]
        if max(abs(d) for d in shifts) < 1e-4:
            continue
        # Rules (fraction bars in cells) move with the row they belong to.
        for r_i, (rx0, ry0, rx1, ry1) in enumerate(rules):
            cx, cy = 0.5 * (rx0 + rx1), 0.5 * (ry0 + ry1)
            if not (x_lo <= cx <= x_hi):
                continue
            for k, (base, asc, desc) in enumerate(info):
                if base - asc - 0.05 <= cy <= base + desc + 0.05:
                    d = shifts[k]
                    rules[r_i] = (rx0, ry0 + d, rx1, ry1 + d)
                    break
        for k in range(len(rows)):
            d = shifts[k]
            for i in range(rows[k], bounds[k + 1]):
                g = glyphs[i]
                glyphs[i] = LaidGlyph(g.codepoint, g.font_path, g.fontsize, g.x, g.y + d)
    return glyphs, rules


@dataclass
class _Decoration:
    kind: str
    glyphs: list[int]  # content glyph indices
    rules: list[int]  # content rule indices
    label: list[int]  # glyph indices of a brace label
    unit: float  # font size at the decoration (em)
    box: tuple[float, float, float, float]  # font-metric box of the content


def _find_decorations(glyphs: list[LaidGlyph], rules: list) -> list[_Decoration]:
    """Decorations from their marker pairs (nested pairs of one kind match like brackets)."""
    out = []
    stack: list[tuple[str, int]] = []
    for i, g in enumerate(glyphs):
        if g.codepoint in _MARK_OPEN and _MARK_OPEN[g.codepoint] not in ("matrix", "label"):
            stack.append((_MARK_OPEN[g.codepoint], i))
        elif g.codepoint in _MARK_CLOSE and _MARK_CLOSE[g.codepoint] not in ("matrix", "label"):
            kind = _MARK_CLOSE[g.codepoint]
            for k in range(len(stack) - 1, -1, -1):
                if stack[k][0] == kind:
                    _, start = stack.pop(k)
                    break
            else:
                continue
            x_lo, x_hi = glyphs[start].x, g.x
            box = _content_box(glyphs, rules, start + 1, i, x_lo, x_hi)
            if box is None:
                continue
            content = [j for j in range(start + 1, i) if glyphs[j].codepoint not in MARKERS]
            content_rules = []
            for r, (rx0, ry0, rx1, ry1) in enumerate(rules):
                cx, cy = 0.5 * (rx0 + rx1), 0.5 * (ry0 + ry1)
                if x_lo - 1e-3 <= cx <= x_hi + 1e-3 and box[1] - 1e-3 <= cy <= box[3] + 1e-3:
                    content_rules.append(r)
            label = _brace_label(glyphs, start, i) if kind in ("underbrace", "overbrace") else []
            out.append(_Decoration(kind, content, content_rules, label, glyphs[start].fontsize, box))
    return out


def _brace_label(glyphs: list[LaidGlyph], start: int, end: int) -> list[int]:
    """Glyph indices of the label of the brace whose content markers are at ``start``/``end``.

    The label is wrapped in its own marker pair, laid out next to the
    content (mathtext emits an \\underset label after the content and an
    \\overset label before it); the nearest pair on either side is taken.
    """
    lo, lc = _MARK_PAIRS["label"]
    # After the content (underset).
    j = end + 1
    if j < len(glyphs) and glyphs[j].codepoint == lo:
        k = next((m for m in range(j + 1, len(glyphs)) if glyphs[m].codepoint == lc), None)
        if k is not None:
            return [m for m in range(j + 1, k) if glyphs[m].codepoint not in MARKERS]
    # Before the content (overset).
    j = start - 1
    if j >= 0 and glyphs[j].codepoint == lc:
        k = next((m for m in range(j - 1, -1, -1) if glyphs[m].codepoint == lo), None)
        if k is not None:
            return [m for m in range(k + 1, j) if glyphs[m].codepoint not in MARKERS]
    return []


#: Vertical room for a brace between its content and its label (em of the content).
BRACE_ROOM = 0.6


def _make_room_for_braces(glyphs: list[LaidGlyph], decorations: list[_Decoration], rules: list | None = None) -> None:
    """Move brace labels away from their content so that the brace fits between them.

    Rules inside the label (a fraction bar) move with its glyphs.
    """
    rules = rules if rules is not None else []
    for d in decorations:
        if not d.label:
            continue
        boxes = [glyphs[j].box() for j in d.label]
        boxes = [b for b in boxes if b is not None]
        if not boxes:
            continue
        if d.kind == "underbrace":
            gap = min(b[1] for b in boxes) - d.box[3]
            shift = max(0.0, BRACE_ROOM * d.unit - gap)
        else:
            gap = d.box[1] - max(b[3] for b in boxes)
            shift = -max(0.0, BRACE_ROOM * d.unit - gap)
        if shift:
            x0 = min(b[0] for b in boxes) - 0.05 * d.unit
            x1 = max(b[2] for b in boxes) + 0.05 * d.unit
            y0 = min(b[1] for b in boxes)
            y1 = max(b[3] for b in boxes)
            for r, (rx0, ry0, rx1, ry1) in enumerate(rules):
                if r in d.rules:
                    continue
                cx, cy = 0.5 * (rx0 + rx1), 0.5 * (ry0 + ry1)
                if x0 <= cx <= x1 and y0 <= cy <= y1:
                    rules[r] = (rx0, ry0 + shift, rx1, ry1 + shift)
            for j in d.label:
                g = glyphs[j]
                glyphs[j] = LaidGlyph(g.codepoint, g.font_path, g.fontsize, g.x, g.y + shift)


def _ink_box(strokes: list[Stroke]) -> tuple[float, float, float, float] | None:
    if not strokes:
        return None
    pts = np.concatenate(strokes, axis=0)
    return float(pts[:, 0].min()), float(pts[:, 1].min()), float(pts[:, 0].max()), float(pts[:, 1].max())


def _decoration_strokes(d: _Decoration, glyph_ink: dict, rule_ink: dict, rng: np.random.Generator) -> list[Stroke]:
    """Box, strike or brace around the *handwritten* ink of the content."""
    unit = d.unit
    content = [s for j in d.glyphs for s in glyph_ink.get(j, [])] + [rule_ink[r] for r in d.rules if r in rule_ink]
    box = _ink_box(content) or d.box
    x0, y0, x1, y1 = box
    j = lambda s: float(rng.normal(0.0, s * unit))  # noqa: E731
    if d.kind == "boxed":
        # Handwritten letters have no side bearings: more air left and right.
        px, py = 0.24 * unit, 0.12 * unit
        return [handdrawn.box(x0 - px, y0 - py, x1 + px, y1 + py, rng, unit=unit)]
    if d.kind in ("cancel", "xcancel", "bcancel"):
        lines = []
        if d.kind in ("cancel", "xcancel"):
            lines.append(handdrawn.wobbly_line((x0 - 0.04 * unit + j(0.01), y1 + 0.05 * unit + j(0.01)),
                                               (x1 + 0.05 * unit + j(0.01), y0 - 0.05 * unit + j(0.01)),
                                               rng, wobble=0.01, max_wobble=0.02 * unit))
        if d.kind in ("bcancel", "xcancel"):
            lines.append(handdrawn.wobbly_line((x0 - 0.04 * unit + j(0.01), y0 - 0.05 * unit + j(0.01)),
                                               (x1 + 0.05 * unit + j(0.01), y1 + 0.05 * unit + j(0.01)),
                                               rng, wobble=0.01, max_wobble=0.02 * unit))
        return lines
    label = _ink_box([s for k in d.label for s in glyph_ink.get(k, [])])
    if d.kind == "underbrace":
        top = y1 + 0.07 * unit
        bottom = top + 0.4 * unit
        if label is not None:
            bottom = max(top + 0.15 * unit, min(bottom, label[1] - 0.08 * unit))
        return [handdrawn.brace(x0, x1, top, bottom, rng, unit=unit)]
    if d.kind == "overbrace":
        bottom = y0 - 0.07 * unit
        top = bottom - 0.4 * unit
        if label is not None:
            top = min(bottom - 0.15 * unit, max(top, label[3] + 0.08 * unit))
        return [handdrawn.brace(x0, x1, bottom, top, rng, unit=unit)]
    return []
