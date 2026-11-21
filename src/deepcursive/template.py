"""Symbol template: the sheet a user fills in by hand on a reMarkable tablet.

``deepcursive template -o template.pdf`` writes a PDF of 445 x 594 pt pages
(the reMarkable page) and a JSON description of it. Every symbol gets one
row: a small typeset label of what to write (a filled vector outline, never
mistaken for ink) and 8 cells, each with a faint baseline and x-height guide.

Everything printed on the template is either *filled* (labels, registration
marks) or drawn with hairlines far thinner than the 1.27 pt pen, so the
strokes extracted from the filled-in export are only the user's handwriting.

Registration: filled squares in the four page corners, one small square at
the left end of every row (on its baseline), and a strip of 22 bit squares
at the bottom that encodes the page number (6 bits), the template id
(10 bits), a 5-bit check and a version mark (:func:`decode_page_code`). ``build-style``
uses them to undo any scaling, offset or 90-degree turn the tablet applied,
to recognise pages even when some are missing or reordered, and to refuse a
filled template that does not belong to the JSON it is given.

The list of symbols is what the renderer asks the symbol bank for (see
:func:`deepcursive.glyphs.exact_labels`): letters, digits, punctuation,
Croatian letters, Greek, operators, relations, delimiters and big operators.
Rows are ordered by importance: a fixed priority order for punctuation and
mathematical symbols (from how often they occur in MathWriting labels, see
``scripts/symbol_frequencies.py``; no counts are shipped) and letter
frequencies of ordinary Croatian text.
"""

from __future__ import annotations

import hashlib
import json
import zlib
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

from .glyphs import FONT_DIR, glyph_metrics, glyph_outline

TEMPLATE_FORMAT = "deepcursive-template"
TEMPLATE_VERSION = 2

# Page code at the bottom of every page: page number, template id bits and a
# CRC-5 (x^5 + x^2 + 1; Hamming distance 3 for up to 26 data bits, so any one
# missing or extra mark is detected and can be repaired). The check is XORed
# with a constant chosen so that every code has at least two marks: an empty
# strip (e.g. read upside down) is neither valid nor one repair from valid.
# The last mark is always printed: version 1 templates had no mark there, so
# a page printed from one is recognised as such.
PAGE_BITS = 6
ID_BITS = 10
CHECK_BITS = 5
VERSION_BIT = PAGE_BITS + ID_BITS + CHECK_BITS
CODE_BITS = VERSION_BIT + 1
_CRC5_POLY = 0b100101
_CHECK_XOR = 0b10110


def _crc5(data: int, nbits: int = PAGE_BITS + ID_BITS) -> int:
    reg = 0
    for i in range(nbits):  # least significant bit first
        reg = (reg << 1) | ((data >> i) & 1)
        if reg & 0b100000:
            reg ^= _CRC5_POLY
    for _ in range(CHECK_BITS):
        reg <<= 1
        if reg & 0b100000:
            reg ^= _CRC5_POLY
    return reg & 0b11111


def encode_page_code(page: int, id_bits: int) -> int:
    data = (page & ((1 << PAGE_BITS) - 1)) | ((id_bits & ((1 << ID_BITS) - 1)) << PAGE_BITS)
    return data | ((_crc5(data) ^ _CHECK_XOR) << (PAGE_BITS + ID_BITS)) | (1 << VERSION_BIT)


def _code_ok(value: int) -> bool:
    data = value & ((1 << (PAGE_BITS + ID_BITS)) - 1)
    return value >> (PAGE_BITS + ID_BITS) == _crc5(data) ^ _CHECK_XOR


def decode_page_code(value: int) -> tuple[int, int, int] | None:
    """``(page, id_bits, repaired_bit)`` of a code read off a page.

    ``repaired_bit`` is -1 if the code was intact, else the one bit that was
    missing or extra. ``None`` if the code cannot be read (two or more errors,
    no version mark, or no code at all).
    """
    if not value >> VERSION_BIT & 1:
        return None
    value &= (1 << VERSION_BIT) - 1
    fixes = [-1] if _code_ok(value) else [b for b in range(VERSION_BIT) if _code_ok(value ^ (1 << b))]
    if len(fixes) != 1:
        return None
    if fixes[0] >= 0:
        value ^= 1 << fixes[0]
    data = value & ((1 << (PAGE_BITS + ID_BITS)) - 1)
    return data & ((1 << PAGE_BITS) - 1), data >> PAGE_BITS, fixes[0]

SERIF = str(FONT_DIR / "DejaVuSerif.ttf")
SANS = str(FONT_DIR / "DejaVuSans.ttf")
SANS_BOLD = str(FONT_DIR / "DejaVuSans-Bold.ttf")
STIX = str(FONT_DIR / "STIXGeneral.ttf")


class TemplateError(ValueError):
    """A template description that cannot be used."""


# ==========================================================================
# Symbols
# ==========================================================================

#: Approximate letter frequencies of ordinary Croatian text (% of letters).
CROATIAN_LETTER_FREQ: dict[str, float] = {
    "a": 11.5, "i": 9.8, "o": 9.0, "e": 8.4, "n": 6.6, "r": 5.1, "j": 5.0, "s": 5.0,
    "t": 4.8, "u": 4.3, "k": 3.6, "v": 3.4, "d": 3.3, "m": 3.1, "l": 3.0, "p": 2.9,
    "z": 1.8, "g": 1.6, "b": 1.5, "c": 1.1, "č": 1.1, "š": 1.0, "h": 0.8, "ž": 0.7,
    "ć": 0.6, "f": 0.3, "đ": 0.2, "y": 0.02, "x": 0.02, "w": 0.02, "q": 0.01,
}


@dataclass(frozen=True)
class TemplateSymbol:
    """One row of the template."""

    label: str  # symbol bank label (what the renderer looks up)
    char: str  # what the printed label shows
    name: str  # short description that tells look-alikes apart
    group: str
    hr_freq: float = 0.0
    optional: bool = False
    habit: str = ""  # optional rows: a personal way of writing the symbol

    @property
    def codepoint(self) -> int:
        return ord(self.char)


_GREEK_LOWER = [
    ("mu", "μ"), ("alpha", "α"), ("pi", "π"), ("lambda", "λ"), ("theta", "θ"),
    ("sigma", "σ"), ("omega", "ω"), ("rho", "ρ"), ("beta", "β"), ("gamma", "γ"),
    ("epsilon", "ε"), ("phi", "ϕ"), ("varphi", "φ"), ("delta", "δ"), ("psi", "ψ"),
    ("nu", "ν"), ("tau", "τ"), ("chi", "χ"), ("eta", "η"), ("xi", "ξ"), ("zeta", "ζ"),
    ("kappa", "κ"),
]
_GREEK_UPPER = [
    ("Delta", "Δ"), ("Omega", "Ω"), ("Phi", "Φ"), ("Psi", "Ψ"), ("Sigma", "Σ"),
    ("Gamma", "Γ"), ("Lambda", "Λ"), ("Pi", "Π"), ("Theta", "Θ"),
]
# (label, char, name) of punctuation, operators, relations..., most important
# first: a fixed priority order, from how often each symbol occurs in the
# labels of MathWriting's ``valid`` split (``scripts/symbol_frequencies.py``
# counts them and checks this order; the counts are not shipped). Pairs of
# delimiters stay together.
_BASIC = [
    (")", ")", "right paren"), ("(", "(", "left paren"), ("=", "=", "equals"),
    ("-", "−", "minus / hyphen"), (",", ",", "comma"), ("+", "+", "plus"),
    ("|", "|", "vertical bar"), ("]", "]", "right bracket"), ("[", "[", "left bracket"),
    (".", ".", "full stop"), ("/", "/", "slash"), (r"\prime", "′", "prime (f′)"),
    (r"\}", "}", "right brace"), (r"\{", "{", "left brace"), ("*", "*", "asterisk"),
    ("<", "<", "less than"), (":", ":", "colon"), (">", ">", "greater than"),
    ("!", "!", "exclamation"), (";", ";", "semicolon"), (r"\#", "#", "hash"),
    (r"\%", "%", "percent"), ("?", "?", "question mark"), (r"\|", "‖", "double bar (norm)"),
    (r"\&", "&", "ampersand"),
]
_MATH = [
    (r"\int", "∫", "integral"), (r"\partial", "∂", "partial d"),
    (r"\cdot", "⋅", "centred dot (times)"), (r"\in", "∈", "element of"),
    (r"\sum", "∑", "sum sign (big)"), (r"\prod", "∏", "product sign (big)"),
    (r"\infty", "∞", "infinity"), (r"\rangle", "⟩", "right angle bracket"),
    (r"\rightarrow", "→", "arrow right"), (r"\le", "≤", "less or equal"),
    (r"\notin", "∉", "not element of"), (r"\langle", "⟨", "left angle bracket"),
    (r"\times", "×", "times (cross)"), (r"\pm", "±", "plus-minus"),
    (r"\approx", "≈", "approximately"), (r"\nabla", "∇", "nabla"),
    (r"\ge", "≥", "greater or equal"), (r"\sim", "∼", "tilde / similar"),
    (r"\circ", "∘", "ring (compose)"), (r"\ne", "≠", "not equal"),
    (r"\forall", "∀", "for all"), (r"\mapsto", "↦", "maps to"),
    (r"\otimes", "⊗", "circled times"), (r"\cup", "∪", "union"),
    (r"\equiv", "≡", "identical"), (r"\oplus", "⊕", "circled plus"),
    (r"\subset", "⊂", "subset"), (r"\cap", "∩", "intersection"),
    (r"\bigcup", "⋃", "big union"), (r"\subseteq", "⊆", "subset or equal"),
    (r"\wedge", "∧", "logical and"), (r"\neg", "¬", "logical not"),
    (r"\Rightarrow", "⇒", "implies"), (r"\emptyset", "∅", "empty set"),
    (r"\backslash", "\\", "backslash"), (r"\vee", "∨", "logical or"),
    (r"\leftarrow", "←", "arrow left"), (r"\bigcap", "⋂", "big intersection"),
    (r"\exists", "∃", "exists"), (r"\leftrightarrow", "↔", "arrow left-right"),
    (r"\supseteq", "⊇", "superset or equal"), (r"\Leftrightarrow", "⇔", "if and only if"),
    (r"\supset", "⊃", "superset"), (r"\Leftarrow", "⇐", "is implied by"),
    (r"\mathbb{R}", "ℝ", "real numbers"), (r"\mathbb{N}", "ℕ", "natural numbers"),
    (r"\mathbb{Z}", "ℤ", "integers"), (r"\mathbb{C}", "ℂ", "complex numbers"),
    (r"\mathbb{Q}", "ℚ", "rational numbers"), (r"\mathbb{E}", "𝔼", "expectation"),
]
_LOOKALIKE_NAMES = {
    "l": "small L", "I": "capital i", "1": "digit one", "0": "digit zero",
    "O": "capital o", "o": "small o", "x": "small x", "v": "small v", "p": "small p",
    "k": "small k", "u": "small u", "n": "small n", "e": "small e", "s": "small s",
    "S": "capital S", "X": "capital X", "Z": "capital Z", "z": "small z", "2": "digit two",
    "5": "digit five", "9": "digit nine", "g": "small g", "q": "small q", "t": "small t",
}


def template_symbols(*, habits: bool = True) -> list[TemplateSymbol]:
    """Rows of the default template, most important first."""
    hr = CROATIAN_LETTER_FREQ
    rows: list[TemplateSymbol] = []

    def add(label, char, name, group, **kw):
        rows.append(TemplateSymbol(label, char, name, group, hr.get(char, 0.0), **kw))

    for ch in "abcdefghijklmnopqrstuvwxyz":
        add(ch, ch, _LOOKALIKE_NAMES.get(ch, f"small {ch}"), "lowercase")
    for ch in "čćšžđ":
        add(ch, ch, f"small {ch}", "croatian")
    for ch in "0123456789":
        add(ch, ch, _LOOKALIKE_NAMES.get(ch, f"digit {ch}"), "digits")
    for label, ch, name in _BASIC:
        add(label, ch, name, "punctuation")
    for name, ch in _GREEK_LOWER:
        label = "\\" + name
        add(label, ch, f"Greek {name}", "greek")
    for ch in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
        add(ch, ch, _LOOKALIKE_NAMES.get(ch, f"capital {ch}"), "uppercase")
    for ch in "ČĆŠŽĐ":
        add(ch, ch, f"capital {ch}", "croatian")
    for label, ch, name in _MATH:
        add(label, ch, name, "math")
    for name, ch in _GREEK_UPPER:
        add("\\" + name, ch, f"capital {name}", "greek")
    if habits:
        add("0", "Ø", "zero, slashed", "habits", optional=True, habit="slashed-zero")
        add("1", "1", "one, Λ-like flag", "habits", optional=True, habit="flagged-one")
    # Alphabets and digits in their usual order (easier to fill in); the
    # other groups in their priority order.
    ordered: list[TemplateSymbol] = []
    for group in ("lowercase", "croatian-lower", "digits", "punctuation", "greek-lower",
                  "uppercase", "croatian-upper", "math", "greek-upper", "habits"):
        if group == "croatian-lower":
            ordered += [r for r in rows if r.group == "croatian" and r.char.islower()]
        elif group == "croatian-upper":
            ordered += [r for r in rows if r.group == "croatian" and r.char.isupper()]
        elif group == "greek-lower":
            ordered += [r for r in rows if r.group == "greek" and r.char.islower()]
        elif group == "greek-upper":
            ordered += [r for r in rows if r.group == "greek" and r.char.isupper()]
        else:
            ordered += [r for r in rows if r.group == group]
    assert len(ordered) == len(rows)
    return ordered


_MISSING_PRIORITY: dict[str, int] = {
    lab: idx for idx, lab in enumerate((
        "=", "+", "-", "(", ")", ",", ".", "[", "]", "|", "/", r"\cdot", r"\le", r"\ge", r"\ne",
        r"\rightarrow", r"\Rightarrow", r"\in", r"\sum", r"\int", r"\infty", r"\times", r"\pm",
        r"\approx", r"\sim", r"\partial", r"\emptyset", r"\{", r"\}", "<", ">", ":", r"\prime",
        "x", "y", "n", "t", "i", "k", "a", "b", "c", "d", "f", "g", "p", "q", "r", "s", "u", "v", "z", "m",
        "0", "1", "2", "3", "4", "5", "6", "7", "8", "9",
        r"\alpha", r"\beta", r"\gamma", r"\delta", r"\epsilon", r"\theta", r"\lambda", r"\mu",
        r"\pi", r"\rho", r"\sigma", r"\tau", r"\phi", r"\varphi", r"\omega", r"\Delta", r"\Sigma", r"\Omega",
        "A", "B", "C", "D", "E", "F", "G", "H", "I", "K", "L", "M", "N", "P", "R", "S", "T", "U", "V", "W", "X", "Y", "Z",
    ))
}


def missing_symbols(
    bank,
    *,
    min_variants: int = 4,
    max_rows: int | None = None,
    symbols: Sequence[TemplateSymbol] | None = None,
) -> list[TemplateSymbol]:
    """Template rows whose label has fewer than ``min_variants`` variants in ``bank``.

    Absent (0-variant) symbols come first, ordered by general math/text priority,
    followed by rare (1..``min_variants``-1) symbols.
    """
    base = list(symbols) if symbols is not None else template_symbols(habits=False)
    fallback = len(_MISSING_PRIORITY)
    picked = []
    for idx, sym in enumerate(base):
        if sym.optional:
            continue
        count = len(bank.variants(sym.label))
        if count < min_variants:
            picked.append((count > 0, _MISSING_PRIORITY.get(sym.label, fallback), idx, sym))
    picked.sort(key=lambda t: (t[0], t[1], t[2]))
    out = [t[3] for t in picked]
    if max_rows is not None and max_rows > 0:
        out = out[:max_rows]
    return out


# ==========================================================================
# Layout
# ==========================================================================


@dataclass(frozen=True)
class Geometry:
    """Page layout of the template, in points (origin top-left, ``y`` down)."""

    page_width: float = 445.0
    page_height: float = 594.0
    cells_per_row: int = 8
    rows_per_page: int = 13
    first_row_top: float = 44.0
    row_height: float = 40.0
    label_left: float = 18.0
    cells_left: float = 70.0
    cell_width: float = 44.5
    baseline_from_top: float = 26.0  # inside a cell
    x_height: float = 8.5
    corner_mark: float = 5.0
    corner_inset: float = 6.0
    row_mark: float = 3.0
    row_mark_left: float = 10.0
    code_bits: int = CODE_BITS
    code_left: float = 60.0
    code_pitch: float = 10.0
    code_mark: float = 3.0
    code_top: float = 584.0
    label_size: float = 15.0  # em of the printed symbol label
    name_size: float = 5.0
    hairline: float = 0.25  # every printed line: cell borders and guides (the pen is 1.27 pt)

    @property
    def cells_right(self) -> float:
        return self.cells_left + self.cells_per_row * self.cell_width


@dataclass(frozen=True)
class Cell:
    page: int
    row: int  # row on the page
    col: int  # = variant index of the symbol
    label: str
    char: str
    x0: float
    y0: float
    x1: float
    y1: float
    baseline: float  # y of the baseline guide
    x_height: float  # distance from the baseline up to the x-height guide
    optional: bool = False
    habit: str = ""

    @property
    def variant(self) -> int:
        return self.col

    @property
    def box(self) -> tuple[float, float, float, float]:
        return (self.x0, self.y0, self.x1, self.y1)

    @property
    def key(self) -> str:
        return f"p{self.page + 1}r{self.row + 1}c{self.col + 1}"


@dataclass(frozen=True)
class Mark:
    """A filled registration square."""

    page: int
    kind: str  # corner | row | bit
    x0: float
    y0: float
    x1: float
    y1: float
    index: int = 0  # corner 0..3 (TL, TR, BL, BR), row number, or bit number

    @property
    def center(self) -> tuple[float, float]:
        return (0.5 * (self.x0 + self.x1), 0.5 * (self.y0 + self.y1))


@dataclass
class Template:
    id: str
    geometry: Geometry
    symbols: list[TemplateSymbol]
    cells: list[Cell]
    marks: list[Mark]
    num_pages: int
    version: int = TEMPLATE_VERSION

    # -- page codes ---------------------------------------------------------

    @property
    def id_bits(self) -> int:
        return int(self.id[:8], 16) & 0x3FF

    def page_code(self, page: int) -> list[int]:
        """Bits of the bottom strip: page number, template id bits, check."""
        value = encode_page_code(page, self.id_bits)
        return [(value >> i) & 1 for i in range(self.geometry.code_bits)]

    def cells_on(self, page: int) -> list[Cell]:
        return [c for c in self.cells if c.page == page]

    def marks_on(self, page: int, kind: str | None = None) -> list[Mark]:
        return [m for m in self.marks if m.page == page and (kind is None or m.kind == kind)]

    # -- JSON -----------------------------------------------------------------

    def to_json(self) -> dict:
        return {
            "format": TEMPLATE_FORMAT,
            "version": self.version,
            "id": self.id,
            "num_pages": self.num_pages,
            "unit": "pt",
            "origin": "top-left",
            "y_axis": "down",
            "geometry": asdict(self.geometry),
            "symbols": [asdict(s) for s in self.symbols],
            "cells": [asdict(c) for c in self.cells],
            "marks": [asdict(m) for m in self.marks],
        }

    @classmethod
    def from_json(cls, data: dict) -> Template:
        if not isinstance(data, dict) or data.get("format") != TEMPLATE_FORMAT:
            raise TemplateError("not a DeepCursive template description (format field missing or wrong)")
        version = data.get("version")
        if version != TEMPLATE_VERSION:
            raise TemplateError(
                f"template version {version!r} is not supported by this DeepCursive "
                f"(expected {TEMPLATE_VERSION}); regenerate the template with "
                "'deepcursive template' or use the DeepCursive version that made it"
            )
        try:
            geometry = Geometry(**data["geometry"])
            symbols = [TemplateSymbol(**s) for s in data["symbols"]]
            cells = [Cell(**c) for c in data["cells"]]
            marks = [Mark(**m) for m in data["marks"]]
            tpl = cls(str(data["id"]), geometry, symbols, cells, marks, int(data["num_pages"]), version)
        except (KeyError, TypeError, ValueError) as exc:
            raise TemplateError(f"template description is incomplete or corrupt: {exc}") from None
        if tpl.id != _template_id(geometry, symbols):
            raise TemplateError("template description was modified (its id does not match its content)")
        return tpl


def _template_id(geometry: Geometry, symbols: Sequence[TemplateSymbol]) -> str:
    payload = json.dumps(
        {"version": TEMPLATE_VERSION, "geometry": asdict(geometry),
         "symbols": [[s.label, s.char, s.optional, s.habit] for s in symbols]},
        sort_keys=True, ensure_ascii=True,
    )
    return hashlib.sha1(payload.encode("ascii")).hexdigest()[:12]


def build_template(
    symbols: Sequence[TemplateSymbol] | None = None,
    geometry: Geometry | None = None,
) -> Template:
    """Lay out the template (no PDF yet)."""
    g = geometry or Geometry()
    symbols = list(symbols) if symbols is not None else template_symbols()
    if not symbols:
        raise TemplateError("a template needs at least one symbol")
    cells: list[Cell] = []
    marks: list[Mark] = []
    num_pages = (len(symbols) + g.rows_per_page - 1) // g.rows_per_page
    for i, sym in enumerate(symbols):
        page, row = divmod(i, g.rows_per_page)
        top = g.first_row_top + row * g.row_height
        baseline = top + g.baseline_from_top
        for col in range(g.cells_per_row):
            x0 = g.cells_left + col * g.cell_width
            cells.append(Cell(page, row, col, sym.label, sym.char, x0, top, x0 + g.cell_width,
                              top + g.row_height, baseline, g.x_height, sym.optional, sym.habit))
        s = g.row_mark
        marks.append(Mark(page, "row", g.row_mark_left, baseline - s, g.row_mark_left + s, baseline, row))
    tpl = Template(_template_id(g, symbols), g, symbols, cells, [], num_pages)
    for page in range(num_pages):
        c, k = g.corner_mark, g.corner_inset
        W, H = g.page_width, g.page_height
        corners = [(k, k), (W - k - c, k), (k, H - k - c), (W - k - c, H - k - c)]
        page_marks = [Mark(page, "corner", x, y, x + c, y + c, j) for j, (x, y) in enumerate(corners)]
        for bit, on in enumerate(tpl.page_code(page)):
            if on:
                x = g.code_left + bit * g.code_pitch
                page_marks.append(Mark(page, "bit", x, g.code_top, x + g.code_mark, g.code_top + g.code_mark, bit))
        page_marks += [m for m in marks if m.page == page]
        tpl.marks.extend(page_marks)
    return tpl


# ==========================================================================
# PDF
# ==========================================================================


def _n(v: float) -> str:
    t = f"{v:.3f}".rstrip("0").rstrip(".")
    return "0" if t in ("-0", "") else t


def _font_for(ch: str, preferred: str) -> str:
    for path in (preferred, SERIF, SANS, STIX):
        m = glyph_metrics(path, ord(ch))
        if m is not None:
            return path
    return preferred


def text_width(text: str, size: float, font: str = SANS) -> float:
    w = 0.0
    for ch in text:
        m = glyph_metrics(_font_for(ch, font), ord(ch))
        w += (m.advance if m else 0.5) * size
    return w


def text_ops(text: str, x: float, baseline: float, size: float, font: str = SANS, page_h: float = 594.0) -> list[str]:
    """Filled glyph outlines of ``text`` (PDF coordinates, ``y`` up)."""
    ops: list[str] = []
    for ch in text:
        path = _font_for(ch, font)
        m = glyph_metrics(path, ord(ch))
        if not ch.isspace():
            contours = glyph_outline(path, ord(ch))
            parts = []
            for c in contours:
                if len(c) < 3:
                    continue
                pts = [(x + px * size, page_h - (baseline - py * size)) for px, py in c]
                parts.append(f"{_n(pts[0][0])} {_n(pts[0][1])} m")
                parts.extend(f"{_n(px)} {_n(py)} l" for px, py in pts[1:])
                parts.append("h")
            if parts:
                ops.append(" ".join(parts) + " f")
        x += (m.advance if m else 0.5) * size
    return ops


#: Instructions printed at the top of every page. The pen matters: the
#: reMarkable exports the Fineliner as stroked paths (what build-style reads);
#: some other pens come out as filled outlines and would be lost.
HEADER_PEN = "Pen: the black Fineliner (other pens may be exported as filled shapes that cannot be read)."
HEADER_HOW = (
    "Write each symbol 8 times, one per cell, the way you write it in your notes. Sit on the solid "
    "baseline; the dashed line is the x-height. Leave a cell empty rather than crowding it. "
    "Optional rows: only if you sometimes write the symbol that way."
)
HEADER = f"{HEADER_PEN} {HEADER_HOW}"
HEADER_SIZE = 5.6


def wrap_text(text: str, max_width: float, size: float, font: str = SANS) -> list[str]:
    """Greedy word wrap to ``max_width``."""
    lines: list[str] = []
    cur = ""
    for word in text.split():
        cand = f"{cur} {word}" if cur else word
        if cur and text_width(cand, size, font) > max_width:
            lines.append(cur)
            cur = word
        else:
            cur = cand
    if cur:
        lines.append(cur)
    return lines


def _name_text(sym: TemplateSymbol) -> str:
    return f"{sym.name} (optional)" if sym.optional else sym.name


def name_layout(sym: TemplateSymbol, cell: Cell, g: Geometry) -> tuple[list[str], float, float, float]:
    """How the name of a row is printed: ``(lines, size, first baseline, bottom of the symbol)``.

    One line if it fits (shrinking down to 4.2 pt), else two. The name sits
    under the printed symbol (its capitals clear the symbol's descender) and
    its last line, descenders included, stays inside the row.
    """
    width = g.cells_left - g.label_left - 4.0
    m = glyph_metrics(_font_for(sym.char, SERIF), ord(sym.char))
    glyph_bottom = cell.baseline - (min(m.ymin, 0.0) if m else 0.0) * g.label_size
    text = _name_text(sym)
    size = g.name_size
    while True:
        one = text_width(text, size) <= width
        if one or size <= 4.2 + 1e-9:
            break
        size = round(size - 0.2, 2)
    if one:
        lines = [text]
    else:
        size = g.name_size
        while True:
            lines = wrap_text(text, width, size)
            if len(lines) <= 2 or size <= 4.0 + 1e-9:
                break
            size = round(size - 0.2, 2)
    while True:
        step = size + 0.6
        last_max = cell.y1 - 0.4 - 0.25 * size
        first_min = glyph_bottom + 0.6 + 0.75 * size
        first = min(cell.baseline + 9.0, last_max - (len(lines) - 1) * step)
        if first >= first_min or size <= 4.0 + 1e-9:
            return lines, size, max(first, first_min), glyph_bottom
        size = round(size - 0.2, 2)
        if len(lines) > 1:
            lines = wrap_text(text, width, size)[:2]


def _page_ops(tpl: Template, page: int) -> str:
    g = tpl.geometry
    H = g.page_height
    out: list[str] = []
    # Hairlines: cell borders, baselines, x-height guides.
    out.append(f"q {_n(g.hairline)} w 0 J 0.65 G")
    for cell in tpl.cells_on(page):
        out.append(f"{_n(cell.x0)} {_n(H - cell.y1)} {_n(cell.x1 - cell.x0)} {_n(cell.y1 - cell.y0)} re S")
    out.append("Q")
    out.append(f"q {_n(g.hairline)} w 0 J 0.5 G")
    rows = {(c.row): c for c in tpl.cells_on(page) if c.col == 0}
    for row, c in sorted(rows.items()):
        for col in range(g.cells_per_row):
            x0 = g.cells_left + col * g.cell_width + 3.0
            x1 = x0 + g.cell_width - 6.0
            out.append(f"{_n(x0)} {_n(H - c.baseline)} m {_n(x1)} {_n(H - c.baseline)} l S")
    out.append("Q")
    out.append(f"q {_n(g.hairline)} w 0 J 0.7 G [1.2 1.8] 0 d")
    for row, c in sorted(rows.items()):
        y = H - (c.baseline - c.x_height)
        for col in range(g.cells_per_row):
            x0 = g.cells_left + col * g.cell_width + 3.0
            x1 = x0 + g.cell_width - 6.0
            out.append(f"{_n(x0)} {_n(y)} m {_n(x1)} {_n(y)} l S")
    out.append("Q")
    # Labels: typeset symbol (serif tells l / I / 1 / | apart) and its name.
    out.append("q 0 g")
    by_row = {s_i % g.rows_per_page: tpl.symbols[s_i] for s_i in range(len(tpl.symbols))
              if s_i // g.rows_per_page == page}
    for row, sym in sorted(by_row.items()):
        c = rows[row]
        out.extend(text_ops(sym.char, g.label_left + 2.0, c.baseline, g.label_size, SERIF, H))
        lines, size, y, _ = name_layout(sym, c, g)
        for line in lines:
            out.extend(text_ops(line, g.label_left, y, size, SANS, H))
            y += size + 0.6
    out.append("Q")
    # Header: which pen, how to write.
    width = g.cells_right - g.cells_left
    lines = [(line, SANS_BOLD) for line in wrap_text(HEADER_PEN, width, HEADER_SIZE, SANS_BOLD)]
    lines += [(line, SANS) for line in wrap_text(HEADER_HOW, width, HEADER_SIZE)]
    step = HEADER_SIZE + 1.3
    y = g.first_row_top - 3.0 - 0.25 * HEADER_SIZE - (len(lines) - 1) * step
    out.append("q 0.2 g")
    for line, font in lines:
        out.extend(text_ops(line, g.cells_left, y, HEADER_SIZE, font, H))
        y += step
    out.append("Q q 0 g")
    out.extend(text_ops("DeepCursive", g.label_left, 20.0, 7.0, SANS_BOLD, H))
    out.extend(text_ops(f"page {page + 1}/{tpl.num_pages}", g.label_left, 28.0, 5.6, SANS, H))
    footer = f"symbol template v{tpl.version} · id {tpl.id}"
    out.extend(text_ops(footer, g.page_width - 18.0 - text_width(footer, 5.0), g.code_top + 3.0, 5.0, SANS, H))
    # Registration marks.
    for m in tpl.marks_on(page):
        out.append(f"{_n(m.x0)} {_n(H - m.y1)} {_n(m.x1 - m.x0)} {_n(m.y1 - m.y0)} re f")
    out.append("Q")
    return "\n".join(out) + "\n"


def template_pdf(tpl: Template) -> bytes:
    """The template as PDF bytes (deterministic)."""
    g = tpl.geometry
    objects: list[bytes] = [b"", b""]
    kids = []
    for page in range(tpl.num_pages):
        data = zlib.compress(_page_ops(tpl, page).encode("ascii"), 9)
        objects.append(b"<< /Length %d /Filter /FlateDecode >>\nstream\n" % len(data) + data + b"\nendstream")
        content = len(objects)
        objects.append(
            (f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {_n(g.page_width)} {_n(g.page_height)}] "
             f"/Resources << >> /Contents {content} 0 R >>").encode("ascii")
        )
        kids.append(len(objects))
    objects[0] = b"<< /Type /Catalog /Pages 2 0 R >>"
    objects[1] = (f"<< /Type /Pages /Kids [{' '.join(f'{k} 0 R' for k in kids)}] /Count {len(kids)} >>").encode("ascii")
    objects.append(f"<< /Title (DeepCursive symbol template {tpl.id}) /Producer (DeepCursive) >>".encode("ascii"))
    info = len(objects)
    out = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets = []
    for i, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += b"%d 0 obj\n" % i + body + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1)
    for off in offsets:
        out += b"%010d 00000 n \n" % off
    out += (f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R /Info {info} 0 R >>\n"
            f"startxref\n{xref}\n%%EOF\n").encode("ascii")
    return bytes(out)


def write_template(pdf_path: str | Path, json_path: str | Path | None = None,
                   tpl: Template | None = None) -> Template:
    """Write ``template.pdf`` and its ``template.json`` (next to it by default)."""
    tpl = tpl or build_template()
    pdf_path = Path(pdf_path)
    json_path = Path(json_path) if json_path is not None else pdf_path.with_suffix(".json")
    for p in (pdf_path, json_path):
        p.parent.mkdir(parents=True, exist_ok=True)
    pdf_path.write_bytes(template_pdf(tpl))
    json_path.write_text(json.dumps(tpl.to_json(), indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return tpl


def load_template(path: str | Path) -> Template:
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise TemplateError(f"{path} is not valid JSON: {exc}") from None
    return Template.from_json(data)


@dataclass
class TemplateStats:
    pages: int
    symbols: int
    optional_rows: int
    cells: int


def stats(tpl: Template) -> TemplateStats:
    return TemplateStats(tpl.num_pages, len({s.label for s in tpl.symbols}),
                         sum(s.optional for s in tpl.symbols), len(tpl.cells))


__all__ = [
    "Cell", "Geometry", "Mark", "Template", "TemplateError", "TemplateSymbol",
    "build_template", "load_template", "missing_symbols", "template_pdf", "template_symbols", "write_template",
]
