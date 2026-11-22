"""Scrawler diffusion glyph source for DeepCursive's symbol bank.

Generates single formula symbols conditioned on a writer's Scrawler style
vector (encoded from a single reference line via ``StyleNet``) using
``Scrawler-open``'s ``GlyphModel`` and ``GlyphPicker``, optionally verified by
a formula-recognition judge (TexTeller) in a short carrier formula so illegible
or misclassified glyphs fall back to the generic symbol bank.

Generated variants are normalized into DeepCursive's :class:`Symbol` format
(unit longer side, ``y`` growing downwards, identical clean-up to MathWriting
symbols) and persisted under ``$DEEPCURSIVE_DATA/cache/glyph-scrawler/<fp>/``
so each symbol is generated and verified once per writer style.

Environment & RNG notes:
- ``SCRAWLER_DEVICE`` and ``sys.path`` are configured only transiently around
  the ``scrawler`` import and restored immediately afterward (upstream
  ``scrawler.common.DEVICE`` is evaluated once on first import per process).
- Global NumPy and PyTorch RNG states are saved and restored around model
  loading and batch generation so callers' RNG streams are unaffected.

Scrawler's weights are non-commercial (CC BY-NC); cached glyphs live strictly
under the local data directory and must never be committed to the repository.
"""

from __future__ import annotations

import collections
from collections.abc import Iterable, Mapping, Sequence
import hashlib
import json
import os
from pathlib import Path
import re
import time
from typing import Any, Protocol, runtime_checkable

import numpy as np

from .ink import Ink
from .paths import data_dir
from .symbols import Symbol, SymbolBank, SymbolBankUnavailable, normalize_ink, shape_descriptor

CACHE_VERSION = 3
DEFAULT_NUM_VARIANTS = 4
DEFAULT_CANDIDATES = 12
DEFAULT_RETRIES = 16
DEFAULT_SEED = 0
# Scale raw Scrawler coordinates (~0.2..1.5) before normalize_ink so source_size
# is comparable to pixel/pt inks (normalized coordinates are invariant to scale).
_RAW_SCALE = 100.0

# Marks that Scrawler's FormulaWriter explicitly avoids generating with the
# diffusion glyph model (dots draw as rings, vertical bars as /()7, arrows and
# accents as scribbles). These fall back to the generic bank or procedural ink.
SCRAWLER_EXCLUDED_CLASSES: frozenset[str] = frozenset(
    {
        "BAR",
        "VEC",
        "√",
        "→",
        "←",
        "↑",
        "↓",
        "↔",
        "↘",
        "⇒",
        "⇐",
        "⇔",
        "⟶",
        "⟹",
        "/",
        "\\",
        "∖",
        "|",
        "∥",
        "∣",
        ".",
        "⋅",
        ":",
        ";",
        "!",
        "%",
        "^",
        "~",
        " ̄",
        " ̇",
        " ̈",
        " ̃",
        "–",
        "⎞",
    }
)

# Classes present in Scrawler's GlyphModel (not in GlyphPicker) that are
# visually reliable and high-frequency in formulas. Filtered by modal stroke
# count, shape typicality, and (when enabled) the formula judge.
VETTED_NON_PICKER_CLASSES: frozenset[str] = frozenset(
    {"W", "Z", "[", "]", "≥", "⊂", "∩", "∪"}
)

# Donor mappings from Scrawler's FormulaWriter where the donor class IS in
# GlyphPicker and matches the visual shape of the target symbol (plus 'o' -> '0'
# since Scrawler's 'o' class has only 9 training samples and draws double loops).
SCRAWLER_DONORS: dict[str, str] = {
    "O": "0",
    "o": "0",
    "κ": "k",
    "Σ": "∑",
    "Θ": "θ",
}

# Explicit DeepCursive bank label -> Scrawler Unicode class name.
_LABEL_TO_SCRAWLER_SPECIAL: dict[str, str] = {
    "-": "−",
    "*": "∗",
    r"\{": "{",
    r"\}": "}",
    r"\le": "≤",
    r"\leq": "≤",
    r"\ge": "≥",
    r"\geq": "≥",
    r"\ne": "≠",
    r"\neq": "≠",
    r"\pm": "±",
    r"\times": "×",
    r"\hbar": "ħ",
    r"\Delta": "Δ",
    r"\Omega": "Ω",
    r"\Sigma": "∑",
    r"\Theta": "θ",
    r"\alpha": "α",
    r"\beta": "β",
    r"\gamma": "γ",
    r"\delta": "δ",
    r"\epsilon": "ε",
    r"\varepsilon": "ε",
    r"\theta": "θ",
    r"\vartheta": "θ",
    r"\kappa": "k",
    r"\lambda": "λ",
    r"\mu": "μ",
    r"\xi": "ξ",
    r"\pi": "π",
    r"\rho": "ρ",
    r"\varrho": "ρ",
    r"\sigma": "σ",
    r"\tau": "τ",
    r"\phi": "φ",
    r"\varphi": "φ",
    r"\psi": "ψ",
    r"\omega": "ω",
    r"\prime": "′",
    r"\forall": "∀",
    r"\partial": "∂",
    r"\exists": "∃",
    r"\in": "∈",
    r"\sum": "∑",
    r"\infty": "∞",
    r"\int": "∫",
    r"\sim": "∼",
    r"\approx": "≈",
    r"\perp": "⊥",
    r"\bot": "⊥",
    r"\langle": "⟨",
    r"\rangle": "⟩",
    r"\subset": "⊂",
    r"\cap": "∩",
    r"\cup": "∪",
}

# Expected GlyphPicker classes (minus excluded marks), so supports() can answer
# cheaply before loading PyTorch / checkpoints.
_KNOWN_PICKER_CLASSES: frozenset[str] = frozenset(
    {
        "(", ")", "+", ",", "0", "1", "2", "3", "4", "5", "6", "7", "8", "9",
        "<", "=", ">", "?",
        "A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L", "M",
        "N", "P", "Q", "R", "S", "T", "U", "V", "X", "Y",
        "a", "b", "c", "d", "e", "f", "g", "h", "i", "j", "k", "l", "m",
        "n", "o", "p", "q", "r", "s", "t", "u", "v", "w", "x", "y", "z",
        "{", "}",
        "±", "×", "ħ", "Δ", "Ω",
        "α", "β", "γ", "δ", "ε", "θ", "λ", "μ", "ξ", "π", "ρ", "σ", "τ",
        "φ", "ψ", "ω",
        "′", "∀", "∂", "∃", "∈", "∑", "−", "∗", "∞", "∫", "∼", "≈", "≠",
        "≤", "⊥", "⟨", "⟩",
    }
)

DEFAULT_ALLOWED_CLASSES: frozenset[str] = _KNOWN_PICKER_CLASSES | VETTED_NON_PICKER_CLASSES

# Bank-label alias groups so carrier rendering overrides the exact label
# GlyphWriter resolves from matplotlib mathtext glyphs.
_LABEL_ALIAS_GROUPS: tuple[frozenset[str], ...] = (
    frozenset({r"\le", r"\leq"}),
    frozenset({r"\ge", r"\geq"}),
    frozenset({r"\ne", r"\neq"}),
    frozenset({r"\epsilon", r"\varepsilon"}),
    frozenset({r"\theta", r"\vartheta"}),
    frozenset({r"\rho", r"\varrho"}),
    frozenset({r"\phi", r"\varphi"}),
    frozenset({r"\perp", r"\bot"}),
    frozenset({"{", r"\{"}),
    frozenset({"}", r"\}"}),
)

# Short carrier formulas for judge verification (matching bench/symbols.tsv).
_EXPLICIT_CARRIERS: dict[str, tuple[str, str]] = {
    "0": ("0", "x = 10 - y"),
    "+": ("+", "a + b"),
    "-": ("-", "a - b"),
    "*": ("*", "a * b"),
    "=": ("=", "a = b"),
    "<": ("<", "a < b"),
    ">": (">", "a > b"),
    ",": (",", "f ( x , y )"),
    "?": ("?", "x = ?"),
    "(": ("(", "( a + b )"),
    ")": (")", "( a + b )"),
    "[": ("[", "[ a , b ]"),
    "]": ("]", "[ a , b ]"),
    "{": (r"\{", r"\{ a , b \}"),
    "}": (r"\}", r"\{ a , b \}"),
    r"\{": (r"\{", r"\{ a , b \}"),
    r"\}": (r"\}", r"\{ a , b \}"),
    r"\pm": (r"\pm", r"a \pm b"),
    r"\times": (r"\times", r"a \times b"),
    r"\cap": (r"\cap", r"a \cap b"),
    r"\cup": (r"\cup", r"a \cup b"),
    r"\le": (r"\le", r"a \le b"),
    r"\leq": (r"\leq", r"a \leq b"),
    r"\ge": (r"\ge", r"a \ge b"),
    r"\geq": (r"\geq", r"a \geq b"),
    r"\ne": (r"\ne", r"a \ne b"),
    r"\neq": (r"\neq", r"a \neq b"),
    r"\sim": (r"\sim", r"a \sim b"),
    r"\approx": (r"\approx", r"a \approx b"),
    r"\perp": (r"\perp", r"a \perp b"),
    r"\bot": (r"\bot", r"a \bot b"),
    r"\in": (r"\in", r"x \in A"),
    r"\subset": (r"\subset", r"A \subset B"),
    r"\langle": (r"\langle", r"\langle x , y \rangle"),
    r"\rangle": (r"\rangle", r"\langle x , y \rangle"),
    r"\sum": (r"\sum", r"\sum_{i=1}^{n} a_{i}"),
    r"\int": (r"\int", r"\int_{0}^{1} f ( x ) d x"),
    r"\forall": (r"\forall", r"\forall x P"),
    r"\exists": (r"\exists", r"\exists x P"),
    r"\partial": (r"\partial", r"\partial f / \partial x"),
    r"\infty": (r"\infty", r"x \to \infty"),
    r"\hbar": (r"\hbar", r"E = \hbar \omega"),
    r"\prime": (r"\prime", r"f^{\prime} ( x )"),
}

_TEX2UNI_CACHE: dict[str, int] | None = None


def _tex2uni() -> dict[str, int]:
    global _TEX2UNI_CACHE
    if _TEX2UNI_CACHE is None:
        try:
            from matplotlib._mathtext_data import tex2uni

            _TEX2UNI_CACHE = dict(tex2uni)
        except ImportError:  # pragma: no cover
            _TEX2UNI_CACHE = {}
    return _TEX2UNI_CACHE


def label_to_scrawler_class(
    label: str,
    *,
    allowed_classes: frozenset[str] | set[str] | None = None,
) -> str | None:
    """Map a DeepCursive bank label to a Scrawler glyph class, or ``None``.

    Returns ``None`` for symbols excluded from the diffusion glyph model
    (dots, vertical bars, arrows, slashes, accents) or classes not in
    ``allowed_classes``.
    """
    if not label:
        return None
    allowed = DEFAULT_ALLOWED_CLASSES if allowed_classes is None else allowed_classes

    cls: str | None = _LABEL_TO_SCRAWLER_SPECIAL.get(label)
    if cls is None:
        if len(label) == 1:
            cls = label
        elif label.startswith("\\"):
            cp = _tex2uni().get(label[1:])
            if cp is not None:
                cls = chr(cp)
    if cls is None:
        return None

    cls = SCRAWLER_DONORS.get(cls, cls)
    if cls in SCRAWLER_EXCLUDED_CLASSES:
        return None
    if cls not in allowed:
        return None
    return cls


def carrier_for_label(label: str) -> tuple[str, str]:
    """Return ``(target_latex, carrier_latex)`` used to judge candidate variants of ``label``."""
    explicit = _EXPLICIT_CARRIERS.get(label)
    if explicit is not None:
        return explicit
    if len(label) == 1 and label.isdigit():
        return (label, f"x = {label} + y")
    if len(label) == 1 and label.isalpha():
        return (label, f"2 {label} + 1")
    if label.startswith("\\"):
        return (label, f"2 {label} + 1")
    return (label, label)


def _aliases_for_label(label: str) -> frozenset[str]:
    for group in _LABEL_ALIAS_GROUPS:
        if label in group:
            return group
    return frozenset({label})


class _SingleLabelOverrideSource:
    """Tiny :class:`GlyphSource` overriding one symbol (and its bank aliases) during carrier verification."""

    name = "scrawler-candidate"
    available = True

    def __init__(self, label: str, symbol: Symbol) -> None:
        self._labels = _aliases_for_label(label)
        self._symbol = symbol

    def supports(self, label: str) -> bool:
        return label in self._labels

    def variants(self, label: str) -> list[Symbol]:
        return [self._symbol] if label in self._labels else []


def _relative_height_for_class(cls: str) -> float:
    """Approximate font-box height (in [0.1, 1.0]) for ``GlyphPicker``.

    Uppercase letters, ascenders, and descenders get larger values (~0.70-0.85)
    than x-height lowercase letters (~0.50-0.55), helping ``GlyphPicker``
    distinguish case pairs (C/c, S/s, U/u, P/p, X/x) and descenders (p, g, y).
    """
    if len(cls) != 1:
        return 0.55
    try:
        from .glyphs import TEXT_FONT, glyph_metrics

        m = glyph_metrics(TEXT_FONT, ord(cls))
        if m is not None and not m.empty:
            return float(np.clip(m.height, 0.1, 1.0))
    except Exception:  # pragma: no cover
        pass
    if cls.isupper() or cls.isdigit():
        return 0.73
    if cls in "bdfhklpgqyj":
        return 0.76
    return 0.55


@runtime_checkable
class GlyphSource(Protocol):
    """Dynamic provider of normalized :class:`Symbol` variants for a bank label."""

    name: str
    available: bool

    def supports(self, label: str) -> bool:
        """Whether this source can provide variants for ``label``."""
        ...

    def variants(self, label: str) -> list[Symbol]:
        """Return normalized variants for ``label`` (empty list if unavailable)."""
        ...


def scrawler_glyph_cache_dir() -> Path:
    """Default on-disk cache root: ``$DEEPCURSIVE_DATA/cache/glyph-scrawler``."""
    return data_dir() / "cache" / "glyph-scrawler"


def _sanitize_tag(tag: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", tag.strip()).strip("._-")
    return cleaned[:32] if cleaned else "style"


def style_fingerprint(
    reference: np.ndarray,
    *,
    ref_label: str = "",
    num_variants: int = DEFAULT_NUM_VARIANTS,
    candidates: int = DEFAULT_CANDIDATES,
    retries: int = DEFAULT_RETRIES,
    seed: int = DEFAULT_SEED,
    judge_tag: str = "none",
) -> str:
    """Stable directory key for caching generated Scrawler glyphs for one style."""
    arr = np.ascontiguousarray(np.asarray(reference, dtype=np.float32))
    h = hashlib.sha256()
    h.update(
        f"v{CACHE_VERSION}|nv={num_variants}|k={candidates}|r={retries}|s={seed}|j={judge_tag}|".encode("ascii")
    )
    h.update(f"shape={arr.shape}|".encode("ascii"))
    h.update(arr.tobytes())
    digest = h.hexdigest()[:16]
    if ref_label:
        stem = Path(ref_label).stem if ("/" in ref_label or ref_label.endswith(".npy")) else ref_label
        stem = stem.removeprefix("style:")
        return f"{_sanitize_tag(stem)}-{digest}"
    return digest


def scrawler_strokes_to_symbol(
    raw_strokes: Sequence[Sequence[Sequence[float]]],
    label: str,
    *,
    source: str = "",
) -> Symbol | None:
    """Convert raw Scrawler glyph strokes ``[[x, y, ...], ...]`` into a :class:`Symbol`.

    Uses :func:`deepcursive.symbols.normalize_ink` so height/width bounds,
    resampling, smoothing, simplification, and slant match MathWriting symbols
    identically. Vertical placement (baseline, descenders, uppercase height) is
    then handled by :class:`deepcursive.glyphs.GlyphWriter` from the font box.
    """
    converted: list[np.ndarray] = []
    for stroke in raw_strokes:
        arr = np.asarray(stroke, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] < 2:
            continue
        xy = arr[:, :2]
        if not np.all(np.isfinite(xy)):
            return None
        converted.append((xy * _RAW_SCALE).astype(np.float32))
    if not converted:
        return None
    return normalize_ink(Ink(converted), label, source=source)


def _is_drawn(variant: Mapping[str, Any]) -> bool:
    strokes = variant.get("strokes")
    return bool(strokes) and sum(len(s) for s in strokes) >= 2


def _typical_indices(symbols: Sequence[Symbol], limit: int) -> list[int]:
    """Select up to ``limit`` most mutually typical normalized symbols."""
    n = len(symbols)
    if n <= 1:
        return list(range(n))
    desc = np.stack([shape_descriptor(s) for s in symbols])
    dist = np.sqrt(np.maximum(2.0 - 2.0 * desc @ desc.T, 0.0))
    np.fill_diagonal(dist, np.nan)
    med = np.nanmedian(dist, axis=1)
    order = np.argsort(med, kind="stable")
    return [int(i) for i in order[: min(n, limit)]]


def _pick_scrawler_variants(
    variants: Sequence[Mapping[str, Any]],
    cls: str,
    label: str,
    picker: Any,
    *,
    num_variants: int | None,
    rel_height: float,
    stats: collections.Counter[str],
    allow_force: bool = True,
) -> list[Symbol]:
    """Select and normalize up to ``num_variants`` (or all if ``None``) best drawn variants."""
    drawn = [v for v in variants if _is_drawn(v)]
    if not drawn:
        return []
    limit = len(drawn) if num_variants is None else max(1, int(num_variants))

    picker_index = getattr(picker, "index", {}) or {}
    if cls in picker_index:
        chosen_raw: list[Mapping[str, Any]] = []
        remaining = list(drawn)
        while remaining and len(chosen_raw) < limit:
            k = picker.pick(remaining, cls, rel_height, force=False)
            if k is None:
                break
            chosen_raw.append(remaining.pop(int(k)))
            stats["picker_selected"] += 1

        if not chosen_raw and allow_force:
            k = picker.pick(drawn, cls, rel_height, force=True)
            if k is not None:
                chosen_raw.append(drawn[int(k)])
                stats["picker_forced"] += 1

        out: list[Symbol] = []
        for idx, raw in enumerate(chosen_raw):
            sym = scrawler_strokes_to_symbol(
                raw["strokes"], label, source=f"scrawler:{cls}#{idx}"
            )
            if sym is not None:
                out.append(sym)
        return out

    # Vetted non-picker class: filter by modal stroke count (if known), then
    # order by mutual shape typicality.
    stroke_counts = getattr(picker, "stroke_counts", {}) or {}
    counts = stroke_counts.get(cls)
    filtered = drawn
    if counts:
        total = sum(counts.values())
        if total > 0:
            modal_n = max(counts, key=lambda n_s: (counts[n_s], -int(n_s)))
            modal = [v for v in drawn if len(v["strokes"]) == int(modal_n)]
            if modal:
                filtered = modal

    normalized: list[Symbol] = []
    for idx, raw in enumerate(filtered):
        sym = scrawler_strokes_to_symbol(
            raw["strokes"], label, source=f"scrawler:{cls}#{idx}"
        )
        if sym is not None:
            normalized.append(sym)
    if not normalized:
        return []
    keep = _typical_indices(normalized, limit)
    stats["picker_unscored"] += len(keep)
    return [normalized[i] for i in keep]


def _render_candidate_for_judge(
    label: str,
    sym: Symbol,
    carrier_latex: str,
    *,
    carrier_bank: SymbolBank | None,
    raster_cfg: Mapping[str, Any],
) -> tuple[Any, bool]:
    """Render candidate ``sym`` in its carrier formula (or isolated if no bank)."""
    from .raster import rasterize

    if carrier_bank is not None:
        from .engines.base import UnsupportedFormula
        from .engines.mathtext import MathtextEngine
        from .glyphs import GlyphWriter, Jitter

        override = _SingleLabelOverrideSource(label, sym)
        writer = GlyphWriter(
            carrier_bank,
            style_seed=0,
            jitter=Jitter.none(),
            glyph_source=override,
        )
        engine = MathtextEngine(carrier_bank, writer=writer)
        try:
            ink = engine.render(carrier_latex, np.random.default_rng(0))
            if ink is not None and ink.strokes:
                return rasterize(list(ink.strokes), **raster_cfg), False
        except UnsupportedFormula:
            pass
    return rasterize(list(sym.strokes), **raster_cfg), True


def _judge_accepts_candidate(
    target_latex: str,
    carrier_latex: str,
    pred_latex: str,
    *,
    isolated: bool,
) -> bool:
    """Return True iff the judge recognized the candidate strictly as ``target_latex``."""
    from .bench import bench_canonicalize, symbol_matched_in_carrier
    from .model.latex_tokens import tokenize

    pred_clean = pred_latex.strip()
    if not pred_clean:
        return False
    if isolated:
        return bench_canonicalize(pred_clean).strip() == bench_canonicalize(target_latex).strip()

    if not symbol_matched_in_carrier(target_latex, carrier_latex, pred_clean):
        return False
    ref_toks = tokenize(bench_canonicalize(carrier_latex))
    pred_toks = tokenize(bench_canonicalize(pred_clean))
    if not pred_toks:
        return False
    # Guard against scribbled strokes that inject multiple spurious tokens around a matched target.
    return len(pred_toks) <= len(ref_toks) + 1


class ScrawlerGlyphSource:
    """Cached per-writer Scrawler diffusion glyph source.

    When all requested symbols are already in the disk cache under
    ``$DEEPCURSIVE_DATA/cache/glyph-scrawler/<fingerprint>/``, Scrawler's
    PyTorch models and the formula judge are never loaded. On a cache miss,
    ``K`` variants are sampled from ``GlyphModel``, filtered by ``GlyphPicker``,
    verified by the formula judge (TexTeller in a short carrier formula when
    enabled), normalized into :class:`Symbol` objects, and persisted atomically
    to disk. If no candidate passes verification, the label falls back cleanly
    to the generic symbol bank.

    Pass ``glyph_model``, ``glyph_picker``, and ``style_row`` in unit tests to
    exercise the full pipeline without Scrawler weights or MathWriting data.
    """

    name = "scrawler"

    def __init__(
        self,
        ref: str | Path | np.ndarray | None = None,
        *,
        scrawler_dir: str | Path | None = None,
        device: str = "auto",
        cache_dir: Path | None = None,
        num_variants: int = DEFAULT_NUM_VARIANTS,
        candidates: int = DEFAULT_CANDIDATES,
        retries: int = DEFAULT_RETRIES,
        seed: int = DEFAULT_SEED,
        verify_with_judge: bool | str = "auto",
        judge: Any | None = None,
        carrier_bank: SymbolBank | None = None,
        # Test doubles (bypass Scrawler checkpoint loading when provided)
        glyph_model: Any | None = None,
        glyph_picker: Any | None = None,
        style_row: np.ndarray | None = None,
        ref_label: str | None = None,
        allowed_classes: frozenset[str] | set[str] | None = None,
    ) -> None:
        self.num_variants = max(1, int(num_variants))
        self.candidates = max(self.num_variants, int(candidates))
        self.retries = max(0, int(retries))
        self.seed = int(seed)
        self.device = device
        self._scrawler_dir = Path(scrawler_dir).expanduser() if scrawler_dir is not None else None
        self._cache_root = Path(cache_dir) if cache_dir is not None else None
        self._glyph_model: Any | None = glyph_model
        self._glyph_picker: Any | None = glyph_picker
        self._style_row: np.ndarray | None = (
            np.asarray(style_row, dtype=np.float32).reshape(-1) if style_row is not None else None
        )
        self._reference: np.ndarray | None = None
        self.ref_label: str = ref_label or (str(ref) if isinstance(ref, (str, Path)) else "default")
        self.fingerprint: str = ""
        self.cache_path: Path | None = None
        self.available: bool = False
        self.unavailable_reason: str | None = None
        self._allowed_classes: frozenset[str] = (
            frozenset(allowed_classes) if allowed_classes is not None else DEFAULT_ALLOWED_CLASSES
        )
        self._symbols: dict[str, list[Symbol]] = {}
        self._empty_labels: set[str] = set()
        self.stats: collections.Counter[str] = collections.Counter()
        self.timing: dict[str, float] = {
            "model_load_seconds": 0.0,
            "generation_seconds": 0.0,
            "judge_seconds": 0.0,
        }

        self._carrier_bank: SymbolBank | None = carrier_bank
        self._carrier_bank_loaded: bool = carrier_bank is not None
        self._raster_cfg: dict[str, Any] | None = None
        self._owns_judge: bool = False
        self._judge: Any | None = None

        using_test_doubles = glyph_model is not None and glyph_picker is not None
        if judge is not None:
            self._verify_with_judge = verify_with_judge is not False
            if self._verify_with_judge:
                self._judge = judge
                self._judge_tag = _sanitize_tag(str(getattr(judge, "name", "judge")))
            else:
                self._judge_tag = "none"
        elif verify_with_judge is False:
            self._verify_with_judge = False
            self._judge_tag = "none"
        elif using_test_doubles and verify_with_judge == "auto":
            self._verify_with_judge = False
            self._judge_tag = "none"
        else:
            from .eval.judges import eval_env_available

            if verify_with_judge is True or eval_env_available():
                self._verify_with_judge = True
                self._judge_tag = "texteller"
            else:
                self._verify_with_judge = False
                self._judge_tag = "none"

        if using_test_doubles:
            if self._style_row is None:
                self._style_row = np.zeros(256, dtype=np.float32)
            ref_arr = (
                np.asarray(ref, dtype=np.float32)
                if isinstance(ref, np.ndarray)
                else self._style_row.reshape(-1, 1)
            )
            self._reference = ref_arr
            self.fingerprint = style_fingerprint(
                ref_arr,
                ref_label=self.ref_label,
                num_variants=self.num_variants,
                candidates=self.candidates,
                retries=self.retries,
                seed=self.seed,
                judge_tag=self._judge_tag,
            )
            model_classes = getattr(glyph_model, "classes", None)
            if model_classes is not None and allowed_classes is None:
                picker_idx = set(getattr(glyph_picker, "index", {}).keys())
                self._allowed_classes = (
                    (frozenset(model_classes) & (picker_idx | VETTED_NON_PICKER_CLASSES))
                    - SCRAWLER_EXCLUDED_CLASSES
                )
            self.available = True
            self._init_disk_cache()
            return

        # Real Scrawler-open backend: verify directory and reference without
        # importing torch until an actual cache miss requires generation.
        from .eval.systems import load_scrawler_reference
        from .textmodel.backend import default_scrawler_dir

        sdir = self._scrawler_dir if self._scrawler_dir is not None else default_scrawler_dir()
        self._scrawler_dir = sdir
        if not sdir.is_dir():
            self.available = False
            self.unavailable_reason = f"Scrawler-open directory not found: {sdir}"
            return

        try:
            reference, resolved_label = load_scrawler_reference(ref, scrawler_dir=sdir)
        except Exception as exc:
            self.available = False
            self.unavailable_reason = f"Failed to load Scrawler reference: {exc}"
            return

        self._reference = reference
        self.ref_label = ref_label or resolved_label
        self.fingerprint = style_fingerprint(
            reference,
            ref_label=self.ref_label,
            num_variants=self.num_variants,
            candidates=self.candidates,
            retries=self.retries,
            seed=self.seed,
            judge_tag=self._judge_tag,
        )
        self.available = True
        self._init_disk_cache()

    @property
    def judge_tag(self) -> str:
        return self._judge_tag

    def attach_judge(self, judge: Any | None) -> bool:
        """Attach an already-running judge matching ``self.judge_tag`` to avoid spawning a second worker."""
        if not self._verify_with_judge or self._judge is not None or judge is None:
            return False
        j_tag = _sanitize_tag(str(getattr(judge, "name", "")))
        if j_tag != self._judge_tag:
            return False
        self._judge = judge
        self._owns_judge = False
        return True

    def detach_judge(self, judge: Any | None) -> None:
        """Detach a previously attached external judge without closing it."""
        if not self._owns_judge and self._judge is judge:
            self._judge = None

    def close(self) -> None:
        """Shut down any lazily-created judge subprocess owned by this source."""
        if self._owns_judge and self._judge is not None:
            if hasattr(self._judge, "close"):
                self._judge.close()
            self._judge = None
            self._owns_judge = False

    def __enter__(self) -> ScrawlerGlyphSource:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def _cache_dir(self) -> Path:
        root = self._cache_root if self._cache_root is not None else scrawler_glyph_cache_dir()
        return root / self.fingerprint

    def _init_disk_cache(self) -> None:
        cdir = self._cache_dir()
        self.cache_path = cdir
        bank_path = cdir / "bank.npz"
        meta_path = cdir / "meta.json"
        if not (bank_path.is_file() and meta_path.is_file()):
            return
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if (
                meta.get("version") != CACHE_VERSION
                or meta.get("fingerprint") != self.fingerprint
                or meta.get("judge_tag", "none") != self._judge_tag
            ):
                return
            bank = SymbolBank.load(bank_path, name=self.name)
            for label in bank.labels():
                self._symbols[label] = list(bank.variants(label))
            for label in meta.get("empty_labels", []):
                self._empty_labels.add(str(label))
        except (OSError, ValueError, KeyError, TypeError):
            self._symbols.clear()
            self._empty_labels.clear()

    def _save_disk_cache(self) -> None:
        if not self.fingerprint:
            return
        cdir = self._cache_dir()
        try:
            cdir.mkdir(parents=True, exist_ok=True)
            bank = SymbolBank(self._symbols, name=self.name)
            tmp_bank = cdir / f"bank.{os.getpid()}.tmp.npz"
            bank.save(tmp_bank)
            os.replace(tmp_bank, cdir / "bank.npz")
            meta = {
                "version": CACHE_VERSION,
                "fingerprint": self.fingerprint,
                "ref_label": self.ref_label,
                "judge_tag": self._judge_tag,
                "num_variants": self.num_variants,
                "candidates": self.candidates,
                "retries": self.retries,
                "seed": self.seed,
                "symbols": len(self._symbols),
                "variants": len(bank),
                "empty_labels": sorted(self._empty_labels),
                "license": "CC BY-NC (derived from Scrawler-open weights); non-commercial research only",
            }
            tmp_meta = cdir / f"meta.{os.getpid()}.tmp.json"
            tmp_meta.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            os.replace(tmp_meta, cdir / "meta.json")
        except OSError:
            pass  # read-only or nonexistent data dir: keep working in-memory

    def _ensure_models(self) -> bool:
        if self._glyph_model is not None and self._glyph_picker is not None and self._style_row is not None:
            return True
        if not self.available or self._reference is None or self._scrawler_dir is None:
            return False

        t0 = time.monotonic()
        try:
            from .eval.systems import _pick_scrawler_device, _scrawler_import_env, preserve_global_rng

            resolved_device = _pick_scrawler_device(self.device)
            with preserve_global_rng(), _scrawler_import_env(self._scrawler_dir, resolved_device):
                from scrawler import common as scrawler_common
                from scrawler.glyph_model import GlyphModel, GlyphPicker
                from scrawler.style_encoder import load_style_net, style_vector

                style_net = load_style_net()
                semb = style_vector(style_net, self._reference)
                self._style_row = semb[0].detach().cpu().numpy().astype(np.float32).reshape(-1)
                self._glyph_model = GlyphModel(self.stats)
                self._glyph_picker = GlyphPicker(self.stats)
                self.device = str(scrawler_common.DEVICE)
            model_classes = frozenset(self._glyph_model.classes)
            picker_classes = frozenset(self._glyph_picker.index.keys())
            self._allowed_classes = (
                (model_classes & (picker_classes | VETTED_NON_PICKER_CLASSES))
                - SCRAWLER_EXCLUDED_CLASSES
            )
        except (SystemExit, Exception) as exc:
            self.available = False
            self.unavailable_reason = (
                f"Failed to initialize Scrawler GlyphModel: {type(exc).__name__}: {exc}"
            )
            return False
        finally:
            self.timing["model_load_seconds"] += time.monotonic() - t0
        return True

    def _ensure_judge(self) -> Any | None:
        if not self._verify_with_judge:
            return None
        if self._judge is not None:
            return self._judge
        from .eval.judges import TexTellerJudge

        self._judge = TexTellerJudge(device="cpu", batch_size=8)
        self._owns_judge = True
        return self._judge

    def _get_carrier_bank(self) -> SymbolBank | None:
        if not self._carrier_bank_loaded:
            self._carrier_bank_loaded = True
            try:
                from .symbols import default_bank

                self._carrier_bank = default_bank()
            except SymbolBankUnavailable:
                self._carrier_bank = None
        return self._carrier_bank

    def _get_raster_cfg(self) -> dict[str, Any]:
        if self._raster_cfg is None:
            from .eval.runner import DEFAULT_RASTER_CONFIG, load_raster_config

            try:
                self._raster_cfg = load_raster_config()
            except OSError:
                self._raster_cfg = dict(DEFAULT_RASTER_CONFIG)
        return self._raster_cfg

    def _filter_candidates_with_judge(
        self,
        candidates_by_label: Mapping[str, list[Symbol]],
    ) -> dict[str, list[Symbol]]:
        """Batch-verify candidate variants for multiple labels with the active judge."""
        judge = self._ensure_judge()
        if judge is None:
            return {lab: cands[: self.num_variants] for lab, cands in candidates_by_label.items()}

        carrier_bank = self._get_carrier_bank()
        raster_cfg = self._get_raster_cfg()
        jobs: list[tuple[str, Symbol, str, str, bool]] = []
        images: list[Any] = []

        for label, syms in candidates_by_label.items():
            if not syms:
                continue
            target_latex, carrier_latex = carrier_for_label(label)
            for sym in syms:
                img, isolated = _render_candidate_for_judge(
                    label,
                    sym,
                    carrier_latex,
                    carrier_bank=carrier_bank,
                    raster_cfg=raster_cfg,
                )
                jobs.append((label, sym, target_latex, carrier_latex, isolated))
                images.append(img)

        accepted: dict[str, list[Symbol]] = {lab: [] for lab in candidates_by_label}
        if not images:
            return accepted

        t_j = time.monotonic()
        preds = judge.read(images)
        self.timing["judge_seconds"] += time.monotonic() - t_j

        for (label, sym, target_latex, carrier_latex, isolated), pred in zip(jobs, preds):
            self.stats["judge_candidates_checked"] += 1
            if _judge_accepts_candidate(target_latex, carrier_latex, pred, isolated=isolated):
                self.stats["judge_candidates_passed"] += 1
                if len(accepted[label]) < self.num_variants:
                    accepted[label].append(sym)
            else:
                self.stats["judge_candidates_rejected"] += 1

        return accepted

    def supports(self, label: str) -> bool:
        if not self.available:
            return False
        if label in self._empty_labels:
            return False
        return label_to_scrawler_class(label, allowed_classes=self._allowed_classes) is not None

    def _label_rng(self, label: str, attempt: int = 0) -> np.random.Generator:
        h = hashlib.sha256(f"{self.seed}|{label}|{attempt}".encode("utf-8")).digest()
        seed_int = int.from_bytes(h[:8], "little")
        return np.random.default_rng(seed_int)

    def _generate_batch(self, labels: Sequence[str]) -> None:
        """Generate, filter, verify, and cache all uncached labels in ``labels``."""
        todo: list[tuple[str, str]] = []
        seen: set[str] = set()
        for label in labels:
            if label in seen or label in self._symbols or label in self._empty_labels:
                continue
            cls = label_to_scrawler_class(label, allowed_classes=self._allowed_classes)
            if cls is None:
                continue
            seen.add(label)
            todo.append((label, cls))
        if not todo:
            return
        if not self._ensure_models():
            return

        assert self._glyph_model is not None
        assert self._glyph_picker is not None
        assert self._style_row is not None

        from .eval.systems import preserve_global_rng

        t0 = time.monotonic()
        chunk_size = 32
        changed = False
        picker_index = getattr(self._glyph_picker, "index", {}) or {}
        use_judge = self._verify_with_judge

        with preserve_global_rng():
            for start in range(0, len(todo), chunk_size):
                chunk = todo[start : start + chunk_size]
                n = len(chunk)
                batch_classes = [cls for _, cls in chunk] * self.candidates
                rng = (
                    self._label_rng(chunk[0][0], attempt=0)
                    if n == 1
                    else self._label_rng("|".join(lab for lab, _ in chunk), attempt=0)
                )
                raw_all = self._glyph_model.sample(batch_classes, self._style_row, rng)

                round1_picked: dict[str, list[Symbol]] = {}
                raw_by_label: dict[str, list[Mapping[str, Any]]] = {}
                rel_h_by_label: dict[str, float] = {}

                for i, (label, cls) in enumerate(chunk):
                    variants_i = [raw_all[k * n + i] for k in range(self.candidates)]
                    rel_h = _relative_height_for_class(cls)
                    raw_by_label[label] = variants_i
                    rel_h_by_label[label] = rel_h
                    picked = _pick_scrawler_variants(
                        variants_i,
                        cls,
                        label,
                        self._glyph_picker,
                        num_variants=None if use_judge else self.num_variants,
                        rel_height=rel_h,
                        stats=self.stats,
                        allow_force=False,
                    )
                    round1_picked[label] = picked

                if use_judge:
                    verified = self._filter_candidates_with_judge(round1_picked)
                else:
                    verified = round1_picked

                # Retry labels that failed to produce any accepted variant
                retry_candidates: dict[str, list[Symbol]] = {}
                if self.retries > 0:
                    for label, cls in chunk:
                        if verified.get(label):
                            continue
                        if not use_judge and cls not in picker_index:
                            continue
                        retry_rng = self._label_rng(label, attempt=1)
                        more = self._glyph_model.sample([cls] * self.retries, self._style_row, retry_rng)
                        self.stats["retries"] += 1
                        retry_pool = list(more) if use_judge else (list(more) + list(raw_by_label[label]))
                        picked_retry = _pick_scrawler_variants(
                            retry_pool,
                            cls,
                            label,
                            self._glyph_picker,
                            num_variants=None if use_judge else self.num_variants,
                            rel_height=rel_h_by_label[label],
                            stats=self.stats,
                            allow_force=False,
                        )
                        if picked_retry:
                            retry_candidates[label] = picked_retry

                if retry_candidates:
                    if use_judge:
                        retry_verified = self._filter_candidates_with_judge(retry_candidates)
                    else:
                        retry_verified = retry_candidates
                    for label, syms in retry_verified.items():
                        if syms:
                            verified[label] = syms[: self.num_variants]

                for label, _ in chunk:
                    final_syms = verified.get(label, [])[: self.num_variants]
                    if final_syms:
                        self._symbols[label] = final_syms
                        self.stats["generated_labels"] += 1
                        if use_judge:
                            self.stats["judge_labels_passed"] += 1
                    else:
                        self._empty_labels.add(label)
                        self.stats["rejected_empty"] += 1
                        if use_judge:
                            self.stats["judge_labels_rejected"] += 1
                    changed = True

        self.timing["generation_seconds"] += time.monotonic() - t0
        if changed:
            self._save_disk_cache()

    def prefetch(self, labels: Iterable[str]) -> None:
        """Batch-generate and cache any uncached supported labels."""
        if not self.available:
            return
        self._generate_batch(list(labels))

    def variants(self, label: str) -> list[Symbol]:
        """Return normalized Scrawler variants for ``label`` (cached per style)."""
        if not self.available or label in self._empty_labels:
            return []
        cached = self._symbols.get(label)
        if cached is not None:
            self.stats["cache_hits"] += 1
            return list(cached)
        if label_to_scrawler_class(label, allowed_classes=self._allowed_classes) is None:
            return []
        self.stats["cache_misses"] += 1
        self._generate_batch([label])
        return list(self._symbols.get(label, []))

    def summary_stats(self) -> dict[str, Any]:
        gen_n = int(self.stats.get("generated_labels", 0))
        gen_s = float(self.timing["generation_seconds"])
        return {
            "ref_label": self.ref_label,
            "fingerprint": self.fingerprint,
            "judge_tag": self._judge_tag,
            "device": self.device,
            "cached_labels": len(self._symbols),
            "empty_labels": len(self._empty_labels),
            "rejected_labels": sorted(self._empty_labels),
            "generated_labels": gen_n,
            "cache_hits": int(self.stats.get("cache_hits", 0)),
            "cache_misses": int(self.stats.get("cache_misses", 0)),
            "retries": int(self.stats.get("retries", 0)),
            "picker_selected": int(self.stats.get("picker_selected", 0)),
            "picker_forced": int(self.stats.get("picker_forced", 0)),
            "picker_unscored": int(self.stats.get("picker_unscored", 0)),
            "judge_candidates_checked": int(self.stats.get("judge_candidates_checked", 0)),
            "judge_candidates_passed": int(self.stats.get("judge_candidates_passed", 0)),
            "judge_candidates_rejected": int(self.stats.get("judge_candidates_rejected", 0)),
            "judge_labels_passed": int(self.stats.get("judge_labels_passed", 0)),
            "judge_labels_rejected": int(self.stats.get("judge_labels_rejected", 0)),
            "model_load_seconds": round(float(self.timing["model_load_seconds"]), 3),
            "generation_seconds": round(gen_s, 3),
            "judge_seconds": round(float(self.timing["judge_seconds"]), 3),
            "seconds_per_generated_label": round(gen_s / gen_n, 4) if gen_n > 0 else None,
        }


__all__ = [
    "CACHE_VERSION",
    "DEFAULT_ALLOWED_CLASSES",
    "DEFAULT_CANDIDATES",
    "DEFAULT_NUM_VARIANTS",
    "DEFAULT_RETRIES",
    "DEFAULT_SEED",
    "GlyphSource",
    "SCRAWLER_DONORS",
    "SCRAWLER_EXCLUDED_CLASSES",
    "ScrawlerGlyphSource",
    "VETTED_NON_PICKER_CLASSES",
    "carrier_for_label",
    "label_to_scrawler_class",
    "scrawler_glyph_cache_dir",
    "scrawler_strokes_to_symbol",
    "style_fingerprint",
]
