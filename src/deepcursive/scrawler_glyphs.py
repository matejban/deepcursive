"""Scrawler diffusion glyph source for DeepCursive's symbol bank.

Generates single formula symbols conditioned on a writer's Scrawler style
vector (encoded from a single reference line via ``StyleNet``) using
``Scrawler-open``'s ``GlyphModel`` and ``GlyphPicker``.

Generated variants are normalized into DeepCursive's :class:`Symbol` format
(unit longer side, ``y`` growing downwards, identical clean-up to MathWriting
symbols) and persisted under ``$DEEPCURSIVE_DATA/cache/glyph-scrawler/<fp>/``
so each symbol is generated once per writer style.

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
import sys
import time
from typing import Any, Protocol, runtime_checkable

import numpy as np

from .ink import Ink
from .paths import data_dir
from .symbols import Symbol, SymbolBank, normalize_ink, shape_descriptor

CACHE_VERSION = 2
DEFAULT_NUM_VARIANTS = 4
DEFAULT_CANDIDATES = 8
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
# count and shape typicality rather than the CNN classifier.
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
) -> str:
    """Stable directory key for caching generated Scrawler glyphs for one style."""
    arr = np.ascontiguousarray(np.asarray(reference, dtype=np.float32))
    h = hashlib.sha256()
    h.update(f"v{CACHE_VERSION}|nv={num_variants}|k={candidates}|r={retries}|s={seed}|".encode("ascii"))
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
    if n <= limit:
        return list(range(n))
    desc = np.stack([shape_descriptor(s) for s in symbols])
    dist = np.sqrt(np.maximum(2.0 - 2.0 * desc @ desc.T, 0.0))
    np.fill_diagonal(dist, np.nan)
    med = np.nanmedian(dist, axis=1)
    order = np.argsort(med, kind="stable")
    return [int(i) for i in order[:limit]]


def _pick_scrawler_variants(
    variants: Sequence[Mapping[str, Any]],
    cls: str,
    label: str,
    picker: Any,
    *,
    num_variants: int,
    rel_height: float,
    stats: collections.Counter[str],
    allow_force: bool = True,
) -> list[Symbol]:
    """Select and normalize up to ``num_variants`` best drawn variants for ``cls``."""
    drawn = [v for v in variants if _is_drawn(v)]
    if not drawn:
        return []

    picker_index = getattr(picker, "index", {}) or {}
    if cls in picker_index:
        chosen_raw: list[Mapping[str, Any]] = []
        remaining = list(drawn)
        while remaining and len(chosen_raw) < num_variants:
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
    # pick the most mutually typical shapes.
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
    keep = _typical_indices(normalized, num_variants)
    stats["picker_unscored"] += len(keep)
    return [normalized[i] for i in keep]


class ScrawlerGlyphSource:
    """Cached per-writer Scrawler diffusion glyph source.

    When all requested symbols are already in the disk cache under
    ``$DEEPCURSIVE_DATA/cache/glyph-scrawler/<fingerprint>/``, Scrawler's
    PyTorch models are never even loaded. On a cache miss, ``K`` variants are
    sampled from ``GlyphModel``, selected via ``GlyphPicker``, normalized into
    :class:`Symbol` objects, and persisted atomically to disk.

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
        }

        if glyph_model is not None and glyph_picker is not None:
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
            )
            # Restrict allowed classes to what the injected fake model knows if exposed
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
        )
        self.available = True
        self._init_disk_cache()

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
            from .eval.systems import _pick_scrawler_device

            resolved_device = _pick_scrawler_device(self.device)
            os.environ["SCRAWLER_DEVICE"] = resolved_device
            s_dir_str = str(self._scrawler_dir)
            if s_dir_str not in sys.path:
                sys.path.insert(0, s_dir_str)

            from scrawler import common as scrawler_common
            from scrawler.glyph_model import GlyphModel, GlyphPicker
            from scrawler.style_encoder import load_style_net, style_vector

            style_net = load_style_net()
            semb = style_vector(style_net, self._reference)
            self._style_row = semb[0].detach().cpu().numpy().astype(np.float32).reshape(-1)
            self._glyph_model = GlyphModel(self.stats)
            self._glyph_picker = GlyphPicker(self.stats)
            self.device = str(scrawler_common.DEVICE)
            # Intersect allowed classes with what the loaded model actually knows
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
        """Generate and cache all uncached labels in ``labels`` in batched calls."""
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

        t0 = time.monotonic()
        # Generate in chunks so batched GPU/MPS inference stays fast and memory-safe.
        chunk_size = 32
        changed = False
        picker_index = getattr(self._glyph_picker, "index", {}) or {}

        for start in range(0, len(todo), chunk_size):
            chunk = todo[start : start + chunk_size]
            n = len(chunk)
            batch_classes = [cls for _, cls in chunk] * self.candidates
            # Use a deterministic per-chunk seed when batching multiple labels,
            # or the exact per-label seed for single-label lazy calls.
            rng = (
                self._label_rng(chunk[0][0], attempt=0)
                if n == 1
                else self._label_rng("|".join(lab for lab, _ in chunk), attempt=0)
            )
            raw_all = self._glyph_model.sample(batch_classes, self._style_row, rng)

            for i, (label, cls) in enumerate(chunk):
                variants_i = [raw_all[k * n + i] for k in range(self.candidates)]
                rel_h = _relative_height_for_class(cls)
                picked = _pick_scrawler_variants(
                    variants_i,
                    cls,
                    label,
                    self._glyph_picker,
                    num_variants=self.num_variants,
                    rel_height=rel_h,
                    stats=self.stats,
                    allow_force=False,
                )
                if not picked and cls in picker_index and self.retries > 0:
                    retry_rng = self._label_rng(label, attempt=1)
                    more = self._glyph_model.sample([cls] * self.retries, self._style_row, retry_rng)
                    self.stats["retries"] += 1
                    picked = _pick_scrawler_variants(
                        list(more) + list(variants_i),
                        cls,
                        label,
                        self._glyph_picker,
                        num_variants=self.num_variants,
                        rel_height=rel_h,
                        stats=self.stats,
                        allow_force=False,
                    )

                if picked:
                    self._symbols[label] = picked
                    self.stats["generated_labels"] += 1
                else:
                    self._empty_labels.add(label)
                    self.stats["rejected_empty"] += 1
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
            "device": self.device,
            "cached_labels": len(self._symbols),
            "empty_labels": len(self._empty_labels),
            "generated_labels": gen_n,
            "cache_hits": int(self.stats.get("cache_hits", 0)),
            "cache_misses": int(self.stats.get("cache_misses", 0)),
            "retries": int(self.stats.get("retries", 0)),
            "picker_selected": int(self.stats.get("picker_selected", 0)),
            "picker_forced": int(self.stats.get("picker_forced", 0)),
            "picker_unscored": int(self.stats.get("picker_unscored", 0)),
            "model_load_seconds": round(float(self.timing["model_load_seconds"]), 3),
            "generation_seconds": round(gen_s, 3),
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
    "label_to_scrawler_class",
    "scrawler_glyph_cache_dir",
    "scrawler_strokes_to_symbol",
    "style_fingerprint",
]
