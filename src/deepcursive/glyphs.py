"""Replace font glyphs by handwritten symbols.

The layout (of a formula or of a line of text) is expressed as *font glyphs*:
a code point of a DejaVu/STIX font at a position and size. :class:`GlyphWriter`
turns each of them into strokes:

1. the code point is mapped to a label of the symbol bank (``α`` → ``\\alpha``),
2. one of a few mutually similar variants of that symbol is picked,
3. the variant is scaled to the ink box of the font glyph. How it is scaled
   depends on the kind of symbol (see :func:`placement_mode`): letters keep
   their height, thin symbols such as ``=`` and ``−`` are scaled by width,
   delimiters stretch.

Glyphs without a symbol in the bank fall back to: composition (base letter +
diacritic mark, e.g. ``č``), a procedural shape (quotes, dashes, dots), and
finally the jittered outline of the font glyph. Every request is recorded in
:class:`Coverage`.

Coordinates: ``x`` to the right, ``y`` **down**, same unit as the font size.
"""

from __future__ import annotations

import unicodedata
import zlib
from collections import Counter
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING

import matplotlib
import numpy as np
from matplotlib import ft2font

from . import handdrawn
from .ink import Stroke
from .symbols import Symbol, SymbolBank, shape_descriptor

if TYPE_CHECKING:
    from .scrawler_glyphs import GlyphSource

try:  # matplotlib >= 3.10
    _NO_HINTING = ft2font.LoadFlags.NO_HINTING
except AttributeError:  # pragma: no cover - older matplotlib
    _NO_HINTING = ft2font.LOAD_NO_HINTING

FONT_DIR = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
#: Font whose metrics drive the layout of running text.
TEXT_FONT = str(FONT_DIR / "DejaVuSans.ttf")

_METRIC_SIZE = 1000.0


# --------------------------------------------------------------------------
# Font metrics
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class GlyphMetrics:
    """Ink box of a font glyph relative to its origin, in em, ``y`` **up**."""

    xmin: float
    ymin: float
    xmax: float
    ymax: float
    advance: float

    @property
    def width(self) -> float:
        return self.xmax - self.xmin

    @property
    def height(self) -> float:
        return self.ymax - self.ymin

    @property
    def empty(self) -> bool:
        return self.width <= 0.0 and self.height <= 0.0


@lru_cache(maxsize=None)
def _font(path: str) -> ft2font.FT2Font:
    # Our own instance: matplotlib's cached fonts change size under our feet.
    font = ft2font.FT2Font(path)
    font.set_size(_METRIC_SIZE, 72)
    return font


@lru_cache(maxsize=None)
def glyph_metrics(font_path: str, codepoint: int) -> GlyphMetrics | None:
    """Metrics of ``codepoint`` in the font, ``None`` if the font lacks it."""
    font = _font(font_path)
    if font.get_char_index(codepoint) == 0:
        return None
    glyph = font.load_char(codepoint, flags=_NO_HINTING)
    xmin, ymin, xmax, ymax = (v / 64.0 / _METRIC_SIZE for v in glyph.bbox)
    return GlyphMetrics(xmin, ymin, xmax, ymax, glyph.horiAdvance / 64.0 / _METRIC_SIZE)


@lru_cache(maxsize=4096)
def glyph_outline(font_path: str, codepoint: int) -> tuple[np.ndarray, ...]:
    """Outline contours of a font glyph as polylines (em, ``y`` up)."""
    font = _font(font_path)
    if font.get_char_index(codepoint) == 0:
        return ()
    font.load_char(codepoint, flags=_NO_HINTING)
    verts, codes = font.get_path()
    verts = np.asarray(verts, dtype=np.float64) / _METRIC_SIZE
    contours: list[list[np.ndarray]] = []
    current: list[np.ndarray] = []
    i = 0
    n = len(codes)
    while i < n:
        code = int(codes[i])
        if code == 1:  # MOVETO
            if len(current) > 1:
                contours.append(current)
            current = [verts[i]]
            i += 1
        elif code == 2:  # LINETO
            current.append(verts[i])
            i += 1
        elif code == 3 and i + 1 < n and current:  # quadratic Bezier
            p0, c, p1 = current[-1], verts[i], verts[i + 1]
            for t in np.linspace(0.0, 1.0, 6)[1:]:
                current.append((1 - t) ** 2 * p0 + 2 * (1 - t) * t * c + t**2 * p1)
            i += 2
        elif code == 4 and i + 2 < n and current:  # cubic Bezier
            p0, c1, c2, p1 = current[-1], verts[i], verts[i + 1], verts[i + 2]
            for t in np.linspace(0.0, 1.0, 8)[1:]:
                current.append(
                    (1 - t) ** 3 * p0
                    + 3 * (1 - t) ** 2 * t * c1
                    + 3 * (1 - t) * t**2 * c2
                    + t**3 * p1
                )
            i += 3
        else:  # CLOSEPOLY or anything unexpected
            if current:
                current.append(current[0])
            i += 1
    if len(current) > 1:
        contours.append(current)
    return tuple(np.asarray(c, dtype=np.float32) for c in contours)


# --------------------------------------------------------------------------
# Code point -> bank label
# --------------------------------------------------------------------------


def _build_uni2tex() -> dict[int, tuple[str, ...]]:
    try:
        from matplotlib._mathtext_data import tex2uni
    except ImportError:  # pragma: no cover - private module moved
        return {}
    inverse: dict[int, list[str]] = {}
    for name, code in tex2uni.items():
        inverse.setdefault(code, []).append(name)
    return {code: tuple(sorted(names)) for code, names in inverse.items()}


_UNI2TEX = _build_uni2tex()

# Code points whose bank label is not their own character or TeX name.
_DIRECT: dict[int, tuple[str, ...]] = {
    0x2212: ("-",),  # minus sign
    0x007B: (r"\{",),
    0x007D: (r"\}",),
    0x0023: (r"\#",),
    0x0025: (r"\%",),
    0x0026: (r"\&",),
    0x005C: (r"\backslash",),
    0x2016: (r"\|",),
    0x2264: (r"\le",),
    0x2265: (r"\ge",),
    0x2260: (r"\ne",),
    0x21D4: (r"\iff", r"\Leftrightarrow"),
    0x2032: (r"\prime",),
    0x2217: ("*",),  # mathtext turns * into the asterisk operator
    0x27C2: (r"\perp",),
    0x22A5: (r"\perp",),
    0x0302: (r"\hat",),
    0x0303: (r"\tilde",),
    0x20D7: (r"\vec",),
    0x0307: (r"\dot",),
    0x2205: (r"\emptyset",),
}

# Look-alikes: used when the glyph itself has no symbol in the bank.
_LOOKALIKE: dict[int, tuple[str, ...]] = {
    0x2010: ("-",),
    0x2011: ("-",),
    0x2012: ("-",),
    0x2013: ("-",),  # en dash
    0x2014: ("-",),  # em dash
    0x2015: ("-",),
    0x2216: (r"\backslash",),
    0x2225: (r"\|",),
    0x2A7D: (r"\le",),
    0x2A7E: (r"\ge",),
    0x27FA: (r"\iff", r"\Leftrightarrow"),
    0x27F9: (r"\Rightarrow",),
    0x27F6: (r"\rightarrow",),
    0x27F5: (r"\leftarrow",),
    0x27F7: (r"\leftrightarrow",),
    0x22C6: ("*",),
    0x2223: ("|",),
    0x2236: (":",),
    0x00B7: (r"\cdot",),
    0x2113: ("l",),
    0x03F5: (r"\epsilon",),
    0x025B: (r"\epsilon",),
    0x03D5: (r"\phi",),
    0x03F1: (r"\rho",),
    0x2329: (r"\langle",),
    0x232A: (r"\rangle",),
    0x005E: (r"\hat",),
    0x02C6: (r"\hat",),
    0x02DC: (r"\tilde",),
    0x007E: (r"\sim", r"\tilde"),
    0x00D8: (r"\emptyset",),
}

# Greek capitals that look like Latin ones (the bank has only the others).
_GREEK_AS_LATIN = {
    0x0391: "A", 0x0392: "B", 0x0395: "E", 0x0396: "Z", 0x0397: "H", 0x0399: "I",
    0x039A: "K", 0x039C: "M", 0x039D: "N", 0x039F: "O", 0x03A1: "P", 0x03A4: "T",
    0x03A7: "X", 0x03BF: "o",
}

# Procedural shape used when the bank has no symbol.
_SHAPES: dict[int, str] = {
    0x0027: "tick", 0x2019: "tick", 0x2018: "tick", 0x00B4: "tick", 0x0301: "tick",
    0x0060: "backtick", 0x0300: "backtick",
    0x0022: "ticks2", 0x201C: "ticks2", 0x201D: "ticks2", 0x201E: "ticks2",
    0x00AB: "ticks2", 0x00BB: "ticks2",
    0x005F: "hline", 0x002D: "hline", 0x2212: "hline", 0x2013: "hline", 0x2014: "hline",
    0x0304: "hline", 0x0305: "hline", 0x00AF: "hline",
    0x2026: "dots3", 0x22EF: "dots3", 0x22EE: "dots3v", 0x22F1: "dots3diag",
    0x0308: "dots2", 0x00A8: "dots2",
    0x002E: "dot", 0x00B7: "dot", 0x22C5: "dot", 0x0307: "dot",
    0x002C: "tick", 0x003A: "dots2v",
    0x030C: "caron", 0x02C7: "caron",
    0x0302: "circumflex", 0x0303: "tilde", 0x030A: "ring",
    0x0338: "slash", 0x002F: "slash", 0x007C: "vline",
}

# Diacritic marks (combining code point -> mark name) used for composition.
_MARKS: dict[int, str] = {
    0x030C: "caron", 0x0301: "acute", 0x0300: "grave", 0x0302: "circumflex",
    0x0308: "diaeresis", 0x0303: "tilde", 0x0307: "dotabove", 0x0304: "macron",
    0x030A: "ring",
}

# Letters with a stroke have no Unicode decomposition.
_STROKED: dict[int, tuple[int, str]] = {
    0x0111: (ord("d"), "dstroke"),
    0x0110: (ord("D"), "Dstroke"),
    0x00D0: (ord("D"), "Dstroke"),
}

_STRETCH_LABELS = frozenset(
    ["(", ")", "[", "]", "|", r"\{", r"\}", r"\|", r"\langle", r"\rangle",
     r"\lfloor", r"\rfloor", r"\lceil", r"\rceil"]
)
_TALL_LABELS = frozenset(
    ["/", r"\backslash", "!", "?", r"\int", r"\iint", r"\oint", r"\sum", r"\prod",
     r"\bigcap", r"\bigcup", r"\bigoplus", r"\bigvee", r"\bigwedge", r"\dagger", ";", ":"]
)


def _dedupe(labels: list[str]) -> list[str]:
    seen: set[str] = set()
    return [x for x in labels if not (x in seen or seen.add(x))]


#: Private-use glyphs of math fonts -> the Unicode character they draw,
#: keyed by ``(font file name, code point)``. Filled by formula engines.
PUA_ALIASES: dict[tuple[str, int], int] = {}


def exact_labels(codepoint: int, font_path: str = "") -> list[str]:
    """Bank labels that name exactly this font glyph, best first."""
    if codepoint == 0x30 and Path(font_path).name.startswith("cmsy"):
        return [r"\prime"]  # mathtext takes the prime from Computer Modern
    alias = PUA_ALIASES.get((Path(font_path).name, codepoint))
    if alias is not None:
        return exact_labels(alias)
    out: list[str] = list(_DIRECT.get(codepoint, ()))
    ch = chr(codepoint)
    if ch.isascii() and ch.isprintable() and not ch.isspace():
        out.append(ch)
    out.extend("\\" + name for name in _UNI2TEX.get(codepoint, ()))
    if not ch.isascii() and unicodedata.category(ch) in ("Lu", "Ll"):
        out.append(ch)  # a letter as itself, e.g. the "č" of a personal style
    name = unicodedata.name(ch, "")
    if name.startswith(("DOUBLE-STRUCK CAPITAL ", "MATHEMATICAL DOUBLE-STRUCK CAPITAL ")):
        out.append(r"\mathbb{%s}" % name[-1])
    return _dedupe(out)


def lookalike_labels(codepoint: int, font_path: str = "") -> list[str]:
    """Labels of similar-looking symbols, used when there is no exact one."""
    alias = PUA_ALIASES.get((Path(font_path).name, codepoint))
    if alias is not None:
        return lookalike_labels(alias)
    out: list[str] = list(_LOOKALIKE.get(codepoint, ()))
    if codepoint in _GREEK_AS_LATIN:
        out.append(_GREEK_AS_LATIN[codepoint])
    # Styled letters (bold, italic, fullwidth...) fall back to the plain one.
    ch = chr(codepoint)
    plain = unicodedata.normalize("NFKD", ch)
    if len(plain) == 1 and plain != ch:
        out.extend(exact_labels(ord(plain)))
        out.extend(lookalike_labels(ord(plain)))
    return _dedupe(out)


def is_letter_label(label: str) -> bool:
    """Letters, digits, Greek and blackboard letters: sized by their height."""
    if len(label) == 1:
        return label.isalnum()
    if label.startswith(r"\mathbb{"):
        return True
    name = label[1:]
    return name.lower() in _GREEK_NAMES or name in _LETTER_LIKE


_GREEK_NAMES = frozenset(
    "alpha beta gamma delta epsilon varepsilon zeta eta theta vartheta iota kappa "
    "lambda mu nu xi pi varpi rho varrho sigma varsigma tau upsilon phi varphi chi "
    "psi omega".split()
)
_LETTER_LIKE = frozenset(
    "aleph hbar partial nabla forall exists emptyset infty ell".split()
)
#: Symbols that a bare straight stroke makes ambiguous ("l" reads as "1" or
#: "|"): the pool prefers variants with a hook or loop, i.e. with at least this
#: ink width relative to the height, when the bank has some.
_MIN_ASPECT: dict[str, float] = {"l": 0.25}


def placement_mode(label: str, box_w: float, box_h: float) -> str:
    """How a symbol is fitted to a font box: ``height``, ``width`` or ``stretch``."""
    if label in _STRETCH_LABELS:
        return "stretch"
    if is_letter_label(label) or label in _TALL_LABELS:
        return "height"
    if box_h > 1.6 * box_w:
        return "height"
    return "width"


# --------------------------------------------------------------------------
# Coverage report
# --------------------------------------------------------------------------


@dataclass
class Coverage:
    """Which glyphs were requested and how each was produced."""

    counts: Counter = field(default_factory=Counter)
    how: dict[int, tuple[str, str]] = field(default_factory=dict)

    def record(self, codepoint: int, kind: str, detail: str) -> None:
        self.counts[codepoint] += 1
        self.how[codepoint] = (kind, detail)

    def by_kind(self) -> dict[str, list[int]]:
        out: dict[str, list[int]] = {}
        for cp in sorted(self.how):
            out.setdefault(self.how[cp][0], []).append(cp)
        return out

    def summary(self) -> str:
        kinds = self.by_kind()
        total = len(self.how)
        lines = [f"glyph coverage: {total} distinct glyphs requested"]
        for kind in ("dataset", "substitute", "composed", "procedural", "outline", "missing"):
            cps = kinds.get(kind, [])
            if not cps:
                continue
            shown = " ".join(_show(cp) for cp in cps)
            if kind == "dataset":
                lines.append(f"  {kind:<10} {len(cps):>3}")
            else:
                lines.append(f"  {kind:<10} {len(cps):>3}: {shown}")
        return "\n".join(lines)


def _show(codepoint: int) -> str:
    ch = chr(codepoint)
    if ch.isprintable() and not unicodedata.combining(ch):
        return f"{ch}(U+{codepoint:04X})"
    return f"U+{codepoint:04X}"


# --------------------------------------------------------------------------
# Writer
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Jitter:
    """Per-glyph imperfection (standard deviations)."""

    size: float = 0.04  # relative size
    rotation: float = 2.5  # degrees
    offset: float = 0.012  # em

    @classmethod
    def none(cls) -> Jitter:
        return cls(0.0, 0.0, 0.0)


@dataclass(frozen=True)
class _Recipe:
    kind: str  # dataset | substitute | composed | procedural | outline | missing | blank
    label: str = ""  # bank label or shape name
    base: int = 0  # composed: base code point
    marks: tuple[str, ...] = ()


@dataclass
class PlacedGlyph:
    strokes: list[Stroke]
    bbox: tuple[float, float, float, float] | None  # xmin, ymin, xmax, ymax (y down)


def _bbox(strokes: list[Stroke]) -> tuple[float, float, float, float] | None:
    if not strokes:
        return None
    pts = np.concatenate(strokes, axis=0)
    (x0, y0), (x1, y1) = pts.min(axis=0), pts.max(axis=0)
    return (float(x0), float(y0), float(x1), float(y1))


class GlyphWriter:
    """Writes font glyphs as handwritten strokes from a :class:`SymbolBank`.

    ``style_seed`` fixes the "hand": for every symbol a small pool of mutually
    similar variants (``pool_size``) is chosen once, so a document does not
    look like a ransom note made of many writers. ``pool_size=None`` uses
    every variant.
    """

    def __init__(
        self,
        bank: SymbolBank,
        *,
        style_seed: int = 0,
        pool_size: int | None = 2,
        jitter: Jitter | None = None,
        glyph_source: GlyphSource | None = None,
    ):
        self.bank = bank
        self.style_seed = int(style_seed)
        self.pool_size = pool_size
        self.jitter = jitter if jitter is not None else Jitter()
        self.glyph_source = glyph_source
        self.coverage = Coverage()
        self._pools: dict[str, list[Symbol]] = {}
        self._source_origins: dict[str, str] = {}
        self._recipes: dict[tuple[int, str], _Recipe] = {}
        style_rng = np.random.default_rng([self.style_seed, 0x5791E])
        # Lean of the hand for this style (tan of the angle, + = right).
        self.target_slant = float(style_rng.normal(0.06, 0.05))
        #: Variants should lean at least this much (``None``: no preference).
        self.min_slant: float | None = None

    def origin_of(self, label: str) -> str:
        """Name of the source that supplied ``label`` (e.g. ``'scrawler'`` or bank name)."""
        if label in self._source_origins:
            return self._source_origins[label]
        if label in self.bank:
            return self.bank.name
        return ""

    def _has_symbol(self, label: str) -> bool:
        if label in self.bank:
            return True
        if self.glyph_source is not None and self.glyph_source.supports(label):
            return bool(self.glyph_source.variants(label))
        return False

    def prefer_slant(self, slant: float | None) -> None:
        """Prefer variants leaning in the direction of ``slant`` (tan of the angle).

        Positive leans right, negative leans left; ``None`` or ``0`` keeps the
        style's own lean. Pools already chosen are chosen again.
        """
        slant = float(slant) if slant else None
        if slant != self.min_slant:
            self.min_slant = slant
            self._pools.clear()

    @property
    def effective_slant(self) -> float:
        """The lean the variants of the pools are chosen for."""
        if self.min_slant is None:
            return self.target_slant
        if self.min_slant < 0.0:
            return min(self.target_slant, self.min_slant)
        return max(self.target_slant, self.min_slant)

    # -- variant selection -------------------------------------------------

    def pool(self, label: str) -> list[Symbol]:
        """The variants of ``label`` this style uses.

        The pool is one *typical* variant (many other writers drew the symbol
        the same way; its lean matches the style) plus the variants most
        similar to it. Odd shapes and extraction errors of the dataset are
        thereby left out, and repeated symbols look like one hand.
        """
        cached = self._pools.get(label)
        if cached is not None:
            return cached
        if self.glyph_source is not None and self.glyph_source.supports(label):
            src_variants = self.glyph_source.variants(label)
            if src_variants:
                pool = list(src_variants)
                self._pools[label] = pool
                self._source_origins[label] = self.glyph_source.name
                return pool
        variants = self.bank.variants(label)
        n = len(variants)
        if self.pool_size is None or n <= self.pool_size:
            pool = list(variants)
        else:
            desc = np.stack([shape_descriptor(v) for v in variants])
            dist = np.sqrt(np.maximum(2.0 - 2.0 * desc @ desc.T, 0.0))
            np.fill_diagonal(dist, np.inf)
            k = min(6, n - 1)
            # Mean distance to the nearest neighbours: small = common shape.
            density = np.sort(dist, axis=1)[:, :k].mean(axis=1)
            density = density / max(float(np.median(density)), 1e-6)
            mode = self.bank.stroke_count_mode(label)
            rng = np.random.default_rng([self.style_seed, zlib.crc32(label.encode("utf-8"))])
            noise = rng.uniform(0.0, 0.12, size=n)
            score = density + noise
            target_slant = self.effective_slant
            min_aspect = _MIN_ASPECT.get(label, 0.0)
            if not any(v.aspect >= min_aspect for v in variants):
                min_aspect = 0.0
            for i, v in enumerate(variants):
                score[i] += 1.0 * (v.aspect < min_aspect)
                score[i] += 0.8 * min(abs(v.slant - target_slant), 0.6)
                score[i] += 0.25 * (len(v.strokes) != mode)
                score[i] += 0.3 * (v.source_size < 24.0)  # tiny inks are coarse
            anchor = int(np.argmin(score))
            near = dist[anchor] + 0.5 * score
            near[anchor] = -np.inf
            order = np.argsort(near, kind="stable")
            pool = [variants[int(i)] for i in order[: self.pool_size]]
        self._pools[label] = pool
        return pool

    # -- recipes -----------------------------------------------------------

    def _resolve(self, codepoint: int, font_path: str) -> _Recipe:
        key = (codepoint, font_path)
        recipe = self._recipes.get(key)
        if recipe is None:
            recipe = self._resolve_uncached(codepoint, font_path)
            self._recipes[key] = recipe
        return recipe

    def _resolve_uncached(self, codepoint: int, font_path: str) -> _Recipe:
        ch = chr(codepoint)
        if ch.isspace():
            return _Recipe("blank")
        for label in exact_labels(codepoint, font_path):
            if self._has_symbol(label):
                return _Recipe("dataset", label)
        for label in lookalike_labels(codepoint, font_path):
            if self._has_symbol(label):
                return _Recipe("substitute", label)
        if codepoint in _STROKED:
            base, mark = _STROKED[codepoint]
            if self._resolve(base, font_path).kind in ("dataset", "substitute"):
                return _Recipe("composed", base=base, marks=(mark,))
        decomposed = unicodedata.normalize("NFD", ch)
        if len(decomposed) > 1 and all(ord(c) in _MARKS for c in decomposed[1:]):
            base = ord(decomposed[0])
            if self._resolve(base, font_path).kind in ("dataset", "substitute"):
                return _Recipe("composed", base=base, marks=tuple(_MARKS[ord(c)] for c in decomposed[1:]))
        if codepoint in _SHAPES:
            return _Recipe("procedural", _SHAPES[codepoint])
        metrics = glyph_metrics(font_path, codepoint) if font_path else None
        if metrics is not None and not metrics.empty:
            return _Recipe("outline")
        metrics = glyph_metrics(TEXT_FONT, codepoint)
        if metrics is not None and not metrics.empty:
            return _Recipe("outline")
        return _Recipe("missing")

    def can_write(self, codepoint: int, font_path: str = TEXT_FONT) -> bool:
        return self._resolve(codepoint, font_path).kind not in ("missing", "blank")

    # -- writing -----------------------------------------------------------

    def write(
        self,
        codepoint: int,
        font_path: str,
        fontsize: float,
        ox: float,
        oy: float,
        rng: np.random.Generator,
    ) -> PlacedGlyph:
        """Write one font glyph.

        ``(ox, oy)`` is the glyph origin on the baseline (``y`` down) and
        ``fontsize`` the size of an em in output units.
        """
        recipe = self._resolve(codepoint, font_path)
        if recipe.kind == "blank":
            return PlacedGlyph([], None)
        detail = recipe.label or (chr(recipe.base) + "+" + "+".join(recipe.marks) if recipe.base else "")
        self.coverage.record(codepoint, recipe.kind, detail)
        if recipe.kind == "missing":
            return PlacedGlyph([], None)

        metrics = glyph_metrics(font_path, codepoint) if font_path else None
        if metrics is None or metrics.empty:
            font_path = TEXT_FONT
            metrics = glyph_metrics(TEXT_FONT, codepoint)

        if recipe.kind == "composed":
            base = self._resolve(recipe.base, font_path)
            base_metrics = glyph_metrics(font_path, recipe.base) or glyph_metrics(TEXT_FONT, recipe.base)
            strokes = self._write_symbol(base.label, base_metrics, fontsize, ox, oy, rng)
            box = _bbox(strokes)
            for mark in recipe.marks:
                strokes.extend(self._mark(mark, box, fontsize, rng))
            return PlacedGlyph(strokes, _bbox(strokes))

        if metrics is None or metrics.empty:
            # Nothing to size the symbol by (should not happen for real fonts).
            metrics = GlyphMetrics(0.05, 0.0, 0.55, 0.55, 0.6)

        if recipe.kind in ("dataset", "substitute"):
            strokes = self._write_symbol(recipe.label, metrics, fontsize, ox, oy, rng)
        elif recipe.kind == "procedural":
            box = _font_box(metrics, fontsize, ox, oy)
            strokes = handdrawn.shape(recipe.label, box, rng, unit=fontsize)
        else:  # outline
            strokes = self._write_outline(codepoint, font_path, fontsize, ox, oy, rng)
        return PlacedGlyph(strokes, _bbox(strokes))

    def _write_symbol(
        self,
        label: str,
        metrics: GlyphMetrics,
        fontsize: float,
        ox: float,
        oy: float,
        rng: np.random.Generator,
    ) -> list[Stroke]:
        pool = self.pool(label)
        sym = pool[int(rng.integers(len(pool)))]
        x0, y0, x1, y1 = _font_box(metrics, fontsize, ox, oy)
        bw, bh = x1 - x0, y1 - y0
        cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        if sym.width <= 0.0 and sym.height <= 0.0:
            return [handdrawn.dot((cx, cy), 0.03 * fontsize, rng)]

        mode = placement_mode(label, bw, bh)
        iw, ih = max(sym.width, 1e-3), max(sym.height, 1e-3)
        anchor = "center"
        if mode == "stretch":
            sy = bh / ih
            # Font delimiters are very narrow; a handwritten "(" squeezed to
            # that width reads as "|". Keep it at least ~0.3 of a normal
            # delimiter height wide (tall delimiters need not grow wider).
            min_w = 0.3 * min(bh, 1.25 * fontsize) if label not in ("|", r"\|") else 0.0
            sx = float(np.clip(max(bw, min_w) / iw, 0.35 * sy, sy))
        elif mode == "height":
            sy = bh / ih
            sx = sy
            # Narrow glyphs (I, l, 1) may be written wider than the font draws
            # them; squeezing them into the font box would shrink them.
            max_w = max(1.2 * bw + 0.05 * fontsize, 0.45 * bh)
            if iw * sx > max_w:
                sx = max_w / iw
                if sx < 0.72 * sy:  # too wide even when squeezed: shrink it
                    sy = sx / 0.72
                    # Letters with a descender hang from the top of the body,
                    # everything else sits on the baseline.
                    anchor = "top" if metrics.ymin < -0.08 else "bottom"
        else:  # width: thin symbols such as = and - have no reliable height
            sx = bw / iw
            sy = sx
            max_h = max(1.25 * bh, 0.4 * bw)
            if ih * sy > max_h:
                sy = max_h / ih
                if sy < 0.72 * sx:
                    sx = sy / 0.72

        j = self.jitter
        scale = float(np.exp(rng.normal(0.0, j.size))) if j.size else 1.0
        angle = float(np.deg2rad(rng.normal(0.0, j.rotation))) if j.rotation else 0.0
        if mode == "stretch":
            angle *= 0.4
        dx = float(rng.normal(0.0, j.offset * fontsize)) if j.offset else 0.0
        dy = float(rng.normal(0.0, j.offset * fontsize)) if j.offset else 0.0

        w, h = sym.width * sx, sym.height * sy
        if anchor == "top":
            cy = y0 + 0.5 * h
        elif anchor == "bottom":
            cy = y1 - 0.5 * h
        cos, sin = np.cos(angle) * scale, np.sin(angle) * scale
        out = []
        for s in sym.strokes:
            px = s[:, 0].astype(np.float64) * sx - 0.5 * w
            py = s[:, 1].astype(np.float64) * sy - 0.5 * h
            x = cx + dx + cos * px - sin * py
            y = cy + dy + sin * px + cos * py
            out.append(np.stack([x, y], axis=1).astype(np.float32))
        return out

    def _write_outline(
        self,
        codepoint: int,
        font_path: str,
        fontsize: float,
        ox: float,
        oy: float,
        rng: np.random.Generator,
    ) -> list[Stroke]:
        contours = glyph_outline(font_path, codepoint)
        j = self.jitter
        scale = float(np.exp(rng.normal(0.0, j.size))) if j.size else 1.0
        angle = float(np.deg2rad(rng.normal(0.0, j.rotation))) if j.rotation else 0.0
        cos, sin = np.cos(angle) * scale, np.sin(angle) * scale
        out = []
        for c in contours:
            px = c[:, 0].astype(np.float64) * fontsize
            py = -c[:, 1].astype(np.float64) * fontsize
            wob = rng.normal(0.0, 0.006 * fontsize, size=2) if j.offset else np.zeros(2)
            x = ox + cos * px - sin * py + wob[0]
            y = oy + sin * px + cos * py + wob[1]
            out.append(np.stack([x, y], axis=1).astype(np.float32))
        return out

    def _mark(
        self,
        mark: str,
        base: tuple[float, float, float, float] | None,
        unit: float,
        rng: np.random.Generator,
    ) -> list[Stroke]:
        """Diacritic mark placed relative to the ink box of its base letter."""
        if base is None:
            return []
        x0, y0, x1, y1 = base
        w, h = x1 - x0, y1 - y0
        cx = 0.5 * (x0 + x1) + float(rng.normal(0.02, 0.012)) * unit
        gap = (0.16 + float(rng.normal(0.0, 0.012))) * unit  # visible gap despite the pen width
        top = y0 - gap

        def above(width: float, height: float, shift: float = 0.0) -> handdrawn.Box:
            return (cx + (shift - 0.5 * width) * unit, top - height * unit,
                    cx + (shift + 0.5 * width) * unit, top)

        if mark == "caron":
            return handdrawn.shape("caron", above(0.32, 0.17), rng, unit=unit)
        if mark == "circumflex":
            return handdrawn.shape("circumflex", above(0.30, 0.15), rng, unit=unit)
        if mark == "acute":
            return handdrawn.shape("tick", above(0.17, 0.19, 0.03), rng, unit=unit)
        if mark == "grave":
            return handdrawn.shape("backtick", above(0.17, 0.19, -0.03), rng, unit=unit)
        if mark == "tilde":
            return handdrawn.shape("tilde", above(0.34, 0.09), rng, unit=unit)
        if mark == "diaeresis":
            return handdrawn.shape("dots2", above(0.26, 0.06), rng, unit=unit)
        if mark == "dotabove":
            return handdrawn.shape("dot", above(0.06, 0.06), rng, unit=unit)
        if mark == "macron":
            return handdrawn.shape("hline", above(0.32, 0.04), rng, unit=unit)
        if mark == "ring":
            return handdrawn.shape("ring", above(0.17, 0.17), rng, unit=unit)
        if mark == "dstroke":  # bar through the ascender of d (the stem is on the right)
            bx = x1 - 0.10 * w
            by = y0 + 0.20 * h + float(rng.normal(0.0, 0.01)) * unit
            half = 0.16 * unit
            return [handdrawn.wobbly_line((bx - half, by + 0.02 * unit), (bx + half, by - 0.02 * unit), rng)]
        if mark == "Dstroke":  # bar through the left stem of D
            bx = x0 + 0.10 * w
            by = y0 + 0.50 * h + float(rng.normal(0.0, 0.012)) * unit
            half = 0.16 * unit
            return [handdrawn.wobbly_line((bx - half, by + 0.01 * unit), (bx + half, by - 0.01 * unit), rng)]
        return []


def _font_box(metrics: GlyphMetrics, fontsize: float, ox: float, oy: float) -> handdrawn.Box:
    """Ink box of a font glyph at an origin, converted to ``y`` down."""
    return (
        ox + metrics.xmin * fontsize,
        oy - metrics.ymax * fontsize,
        ox + metrics.xmax * fontsize,
        oy - metrics.ymin * fontsize,
    )
