"""Symbol bank: normalized handwritten symbols grouped by label.

The generic bank is built from the *isolated symbols* of Google MathWriting
(``symbols/*.inkml``, CC BY-NC-SA 4.0). The built bank is a derived work of
that dataset, so it is cached under the local data directory
(``<data>/styles/<name>/``) and must never be committed or shipped under the
code license.

A :class:`Symbol` is stored in *normalized* coordinates: the bounding box
starts at ``(0, 0)`` and its longer side has length 1 (``y`` grows downwards).
MathWriting inks carry no baseline or scale information, so the vertical
placement of a symbol is decided later, from the box of the font glyph it
replaces (see :mod:`deepcursive.glyphs`).
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import mathwriting
from .ink import Ink, Stroke
from .paths import data_dir, mathwriting_dir

BANK_VERSION = 2
EXCERPT_DIRNAME = "mathwriting-2024-excerpt"

# Arc-length step (normalized units) used when resampling raw strokes.
_RESAMPLE_STEP = 0.02
# Ramer-Douglas-Peucker tolerance (normalized units).
_SIMPLIFY_EPS = 0.004


@dataclass(frozen=True)
class Symbol:
    """One handwritten variant of a symbol, in normalized coordinates."""

    label: str
    strokes: tuple[Stroke, ...]
    width: float  # in (0, 1]; max(width, height) == 1 unless degenerate
    height: float
    slant: float  # tan of the lean of near-vertical segments (+ = right)
    source: str = ""  # sample id, for debugging
    source_size: float = 0.0  # longer bbox side of the raw ink (device px)

    @property
    def aspect(self) -> float:
        return max(self.width, 1e-3) / max(self.height, 1e-3)

    @property
    def num_points(self) -> int:
        return int(sum(len(s) for s in self.strokes))


# --------------------------------------------------------------------------
# Stroke clean-up
# --------------------------------------------------------------------------


def resample(stroke: Stroke, step: float) -> Stroke:
    """Resample a polyline at (roughly) uniform arc-length ``step``."""
    stroke = np.asarray(stroke, dtype=np.float64)
    if len(stroke) < 2:
        return stroke.copy()
    seg = np.hypot(*np.diff(stroke, axis=0).T)
    keep = np.concatenate([[True], seg > 1e-9])
    stroke = stroke[keep]
    if len(stroke) < 2:
        return stroke.copy()
    seg = np.hypot(*np.diff(stroke, axis=0).T)
    dist = np.concatenate([[0.0], np.cumsum(seg)])
    total = dist[-1]
    n = max(2, int(np.ceil(total / step)) + 1)
    targets = np.linspace(0.0, total, n)
    return np.stack(
        [np.interp(targets, dist, stroke[:, 0]), np.interp(targets, dist, stroke[:, 1])],
        axis=1,
    )


def smooth(stroke: Stroke, passes: int = 1) -> Stroke:
    """Light ``[1, 2, 1] / 4`` smoothing that keeps the end points fixed."""
    stroke = np.asarray(stroke, dtype=np.float64)
    for _ in range(passes):
        if len(stroke) < 3:
            break
        inner = (stroke[:-2] + 2.0 * stroke[1:-1] + stroke[2:]) / 4.0
        stroke = np.concatenate([stroke[:1], inner, stroke[-1:]])
    return stroke


def simplify(stroke: Stroke, eps: float) -> Stroke:
    """Ramer-Douglas-Peucker simplification (iterative, deterministic)."""
    stroke = np.asarray(stroke)
    n = len(stroke)
    if n < 3:
        return stroke.copy()
    keep = np.zeros(n, dtype=bool)
    keep[0] = keep[-1] = True
    stack = [(0, n - 1)]
    while stack:
        a, b = stack.pop()
        if b - a < 2:
            continue
        p0, p1 = stroke[a], stroke[b]
        d = p1 - p0
        norm = float(np.hypot(d[0], d[1]))
        pts = stroke[a + 1 : b] - p0
        if norm < 1e-12:
            dist = np.hypot(pts[:, 0], pts[:, 1])
        else:
            dist = np.abs(pts[:, 0] * d[1] - pts[:, 1] * d[0]) / norm
        i = int(np.argmax(dist))
        if dist[i] > eps:
            mid = a + 1 + i
            keep[mid] = True
            stack.append((a, mid))
            stack.append((mid, b))
    return stroke[keep]


def estimate_slant(strokes: Iterable[Stroke]) -> float:
    """Average lean of near-vertical segments as ``dx / dy`` (+ = leans right)."""
    num = 0.0
    den = 0.0
    for stroke in strokes:
        if len(stroke) < 2:
            continue
        d = np.diff(np.asarray(stroke, dtype=np.float64), axis=0)
        dx, dy = d[:, 0], d[:, 1]
        vertical = np.abs(dy) > 1.5 * np.abs(dx)
        if not vertical.any():
            continue
        # y grows downwards: a right-leaning stroke moves right while going up.
        num += float(np.sum(-dx[vertical] * np.sign(dy[vertical])))
        den += float(np.sum(np.abs(dy[vertical])))
    return num / den if den > 1e-9 else 0.0


def normalize_ink(ink: Ink, label: str, source: str = "") -> Symbol | None:
    """Turn a raw ink into a normalized :class:`Symbol` (``None`` if empty)."""
    strokes = [np.asarray(s, dtype=np.float64) for s in ink.strokes if len(s) > 0]
    if not strokes:
        return None
    pts = np.concatenate(strokes, axis=0)
    (xmin, ymin), (xmax, ymax) = pts.min(axis=0), pts.max(axis=0)
    w, h = float(xmax - xmin), float(ymax - ymin)
    size = max(w, h)
    if size < 1e-6:
        # A single dot.
        dot = np.zeros((1, 2), dtype=np.float32)
        return Symbol(label, (dot,), 0.0, 0.0, 0.0, source, 0.0)
    out = []
    for s in strokes:
        s = (s - (xmin, ymin)) / size
        s = resample(s, _RESAMPLE_STEP)
        s = smooth(s, passes=2)
        s = simplify(s, _SIMPLIFY_EPS)
        out.append(s.astype(np.float32))
    return Symbol(
        label=label,
        strokes=tuple(out),
        width=w / size,
        height=h / size,
        slant=estimate_slant(out),
        source=source,
        source_size=size,
    )


def shape_descriptor(symbol: Symbol, grid: int = 12) -> np.ndarray:
    """Small blurred raster of a symbol, for comparing variants of one label.

    The symbol is centered in the unit square (its longer side fills it), so
    the descriptor also reflects the aspect ratio. Returned flattened and
    L2-normalized.
    """
    image = np.zeros((grid + 2, grid + 2), dtype=np.float64)
    ox = 0.5 * (1.0 - symbol.width)
    oy = 0.5 * (1.0 - symbol.height)
    for stroke in symbol.strokes:
        pts = resample(stroke, 0.25 / grid) if len(stroke) > 1 else np.asarray(stroke, dtype=np.float64)
        col = np.clip(((pts[:, 0] + ox) * grid).astype(int), 0, grid - 1) + 1
        row = np.clip(((pts[:, 1] + oy) * grid).astype(int), 0, grid - 1) + 1
        np.add.at(image, (row, col), 1.0)
    image = np.minimum(image, 3.0)  # ink that crosses itself should not dominate
    for _ in range(2):  # separable [1, 2, 1] blur: tolerate small misalignments
        image[1:-1, :] = (image[:-2, :] + 2.0 * image[1:-1, :] + image[2:, :]) / 4.0
        image[:, 1:-1] = (image[:, :-2] + 2.0 * image[:, 1:-1] + image[:, 2:]) / 4.0
    flat = image[1:-1, 1:-1].ravel()
    norm = float(np.linalg.norm(flat))
    return flat / norm if norm > 0 else flat


# --------------------------------------------------------------------------
# Bank
# --------------------------------------------------------------------------


class SymbolBank:
    """Handwritten variants of every known label."""

    def __init__(self, symbols: Mapping[str, list[Symbol]], name: str = "custom"):
        # Sorted so that iteration order never depends on build order.
        self._symbols = {label: list(symbols[label]) for label in sorted(symbols)}
        self.name = name

    # -- construction ------------------------------------------------------

    @classmethod
    def from_inks(cls, inks: Mapping[str, Iterable[Ink]], name: str = "custom") -> SymbolBank:
        """Build a bank from ``{label: [Ink, ...]}`` (used by tests and templates)."""
        symbols: dict[str, list[Symbol]] = {}
        for label, variants in inks.items():
            for i, ink in enumerate(variants):
                sym = normalize_ink(ink, label, source=f"{label}#{i}")
                if sym is not None:
                    symbols.setdefault(label, []).append(sym)
        return cls(symbols, name=name)

    @classmethod
    def from_mathwriting(cls, symbols_dir: Path, name: str = "generic") -> SymbolBank:
        """Build a bank from a directory of MathWriting isolated-symbol InkML files."""
        symbols: dict[str, list[Symbol]] = {}
        for path in sorted(Path(symbols_dir).glob("*.inkml")):
            ink = mathwriting.read_inkml(path)
            label = mathwriting.label_of(ink)
            if not label:
                continue
            sym = normalize_ink(ink, label, source=path.stem)
            if sym is not None:
                symbols.setdefault(label, []).append(sym)
        return cls(symbols, name=name)

    # -- persistence -------------------------------------------------------

    def save(self, path: Path) -> None:
        """Write the bank as one ``.npz`` file (no pickling)."""
        labels, sources, sizes, slants, src_sizes = [], [], [], [], []
        stroke_counts, stroke_lengths, points = [], [], []
        for label, variants in self._symbols.items():
            for sym in variants:
                labels.append(label)
                sources.append(sym.source)
                sizes.append((sym.width, sym.height))
                slants.append(sym.slant)
                src_sizes.append(sym.source_size)
                stroke_counts.append(len(sym.strokes))
                for s in sym.strokes:
                    stroke_lengths.append(len(s))
                    points.append(s)
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            version=np.int32(BANK_VERSION),
            labels=np.asarray(labels, dtype=np.str_),
            sources=np.asarray(sources, dtype=np.str_),
            sizes=np.asarray(sizes, dtype=np.float32).reshape(-1, 2),
            slants=np.asarray(slants, dtype=np.float32),
            source_sizes=np.asarray(src_sizes, dtype=np.float32),
            stroke_counts=np.asarray(stroke_counts, dtype=np.int32),
            stroke_lengths=np.asarray(stroke_lengths, dtype=np.int32),
            points=(
                np.concatenate(points, axis=0).astype(np.float32)
                if points
                else np.zeros((0, 2), dtype=np.float32)
            ),
        )

    @classmethod
    def load(cls, path: Path, name: str = "generic") -> SymbolBank:
        with np.load(Path(path), allow_pickle=False) as z:
            if int(z["version"]) != BANK_VERSION:
                raise ValueError("symbol bank was built by another version")
            labels = z["labels"]
            sources = z["sources"]
            sizes = z["sizes"]
            slants = z["slants"]
            src_sizes = z["source_sizes"]
            stroke_counts = z["stroke_counts"]
            stroke_lengths = z["stroke_lengths"]
            points = z["points"]
        symbols: dict[str, list[Symbol]] = {}
        si = 0
        pi = 0
        for i, label in enumerate(labels):
            strokes = []
            for _ in range(int(stroke_counts[i])):
                n = int(stroke_lengths[si])
                strokes.append(points[pi : pi + n].copy())
                si += 1
                pi += n
            symbols.setdefault(str(label), []).append(
                Symbol(
                    label=str(label),
                    strokes=tuple(strokes),
                    width=float(sizes[i, 0]),
                    height=float(sizes[i, 1]),
                    slant=float(slants[i]),
                    source=str(sources[i]),
                    source_size=float(src_sizes[i]),
                )
            )
        return cls(symbols, name=name)

    # -- access ------------------------------------------------------------

    def __contains__(self, label: str) -> bool:
        return label in self._symbols

    def __len__(self) -> int:
        return sum(len(v) for v in self._symbols.values())

    def labels(self) -> list[str]:
        return list(self._symbols)

    def variants(self, label: str) -> list[Symbol]:
        return self._symbols.get(label, [])

    def stroke_count_mode(self, label: str) -> int:
        counts = Counter(len(s.strokes) for s in self.variants(label))
        if not counts:
            return 0
        best = max(counts.values())
        return min(n for n, c in counts.items() if c == best)


# --------------------------------------------------------------------------
# Default (generic) bank with an on-disk cache
# --------------------------------------------------------------------------


def find_symbols_dir() -> Path | None:
    """Directory with isolated-symbol InkML files: full dataset, else excerpt."""
    for root in (mathwriting_dir(), data_dir() / EXCERPT_DIRNAME):
        candidate = root / "symbols"
        if candidate.is_dir() and any(candidate.glob("*.inkml")):
            return candidate
    return None


def style_dir(name: str) -> Path:
    return data_dir() / "styles" / name


class SymbolBankUnavailable(RuntimeError):
    """No MathWriting symbols were found under the data directory."""


def prebuilt_generic_bank_path() -> Path | None:
    """Return ``<data>/styles/generic/bank.npz`` if a pre-built generic bank exists."""
    candidate = style_dir("generic") / "bank.npz"
    return candidate if candidate.is_file() else None


def build_generic_bank(symbols_dir: Path | None = None, *, force: bool = False) -> SymbolBank:
    """Load the generic bank, (re)building its cache when the source changed.

    The cache lives in ``<data>/styles/generic`` (full dataset) or
    ``<data>/styles/generic-excerpt`` (100-symbol excerpt). When no raw
    MathWriting directory is present, a pre-built ``<data>/styles/generic/bank.npz``
    (e.g. from ``deepcursive download-models --symbols``) is loaded directly.
    """
    explicit_source = symbols_dir is not None
    symbols_dir = Path(symbols_dir) if explicit_source else find_symbols_dir()
    if symbols_dir is None:
        if not force:
            prebuilt = prebuilt_generic_bank_path()
            if prebuilt is not None:
                try:
                    return SymbolBank.load(prebuilt, name="generic")
                except (ValueError, OSError, KeyError):
                    pass
        raise SymbolBankUnavailable(
            "MathWriting symbols not found; run 'deepcursive download-models --symbols' "
            f"or 'scripts/download_mathwriting.py' (looked under {data_dir()})"
        )
    name = "generic-excerpt" if symbols_dir.parent.name == EXCERPT_DIRNAME else "generic"
    cache = style_dir(name)
    bank_path = cache / "bank.npz"
    meta_path = cache / "meta.json"
    n_files = sum(1 for _ in symbols_dir.glob("*.inkml"))
    meta = {
        "version": BANK_VERSION,
        "source": str(symbols_dir),
        "files": n_files,
        "license": "CC BY-NC-SA 4.0 (derived from Google MathWriting); non-commercial use only",
    }
    if not force and bank_path.is_file() and meta_path.is_file():
        try:
            if json.loads(meta_path.read_text(encoding="utf-8")) == meta:
                return SymbolBank.load(bank_path, name=name)
        except (ValueError, OSError, KeyError):
            pass  # stale or corrupt cache: rebuild below
    bank = SymbolBank.from_mathwriting(symbols_dir, name=name)
    try:
        bank.save(bank_path)
        meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    except OSError:
        pass  # read-only data dir: keep working without a cache
    return bank


_DEFAULT_BANK: SymbolBank | None = None
_DEFAULT_BANK_KEY: str | None = None


def default_bank() -> SymbolBank:
    """Process-wide generic bank (built lazily on first use)."""
    global _DEFAULT_BANK, _DEFAULT_BANK_KEY
    key = str(data_dir())
    if _DEFAULT_BANK is None or _DEFAULT_BANK_KEY != key:
        _DEFAULT_BANK = build_generic_bank()
        _DEFAULT_BANK_KEY = key
    return _DEFAULT_BANK


def __getattr__(name: str):
    if name in ("GlyphSource", "ScrawlerGlyphSource", "scrawler_glyph_cache_dir"):
        from . import scrawler_glyphs

        return getattr(scrawler_glyphs, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
