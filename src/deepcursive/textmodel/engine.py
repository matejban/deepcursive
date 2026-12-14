"""Cursive text rendering engine for ``deepcursive render --text-engine model``.

Integrates :mod:`deepcursive.textmodel` into :mod:`deepcursive.layout` with:
- deterministic disk caching under ``$DEEPCURSIVE_DATA/cache/text-model/``
  (disabled silently when the data directory does not exist),
- character-set filtering (unknown characters and non-prose symbols fall back
  to the ``glyphs`` writer without silently dropping any content),
- CTC CER + word-count quality gating (rejected runs fall back to ``glyphs``),
- adaptive best-of-N retries and length-bucketed CPU batching,
- estimate -> generate -> measure -> reflow line breaking so lines stay within
  the right margin (allowing at most mild <= 5% fit scaling),
- layout-consistent x-height, baseline alignment (for mixed text + inline
  formulas), and slant matching.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import sys
import tempfile
import time
import zipfile
import zlib
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from ..document import (
    Document,
    Figure,
    Footnote,
    Heading,
    Inline,
    LineBreak,
    ListBlock,
    Math,
    Paragraph,
    Space,
    Table,
    Text,
    plain_text,
)
from ..ink import Stroke
from ..paths import data_dir
from .backend import (
    AMBIGUOUS_CASE_CHARS,
    RawGeneration,
    ScrawlerBackend,
    TextBackend,
    WriteResult,
    _delta_slant_deg,
    _style_score,
    check_ambiguous_case_geometry,
    edit_distance_rate,
    fold_ambiguous_case,
    write_line,
)
from .diacritics import (
    DIACRITICS_CODE_VERSION,
    HR_BASE_MAP,
    apply_diacritic_overlay,
    ascii_fold_text,
    check_diacritic_overlay_geometry,
    check_diacritic_text_alignment,
    fold_croatian,
    has_croatian_diacritics,
)
from .strokes import deltas_to_strokes, resample_stroke
from .style_store import TextStyle, TextStyleError, list_text_styles, load_text_style

if TYPE_CHECKING:  # pragma: no cover
    from ..layout import DocumentLayout, InkBox, InkSetter, LayoutOptions, _Word
    from ..pdf import Page

CACHE_FORMAT_VERSION = 3

#: Allowed values for ``render --second-reader``.
SECOND_READER_CHOICES: tuple[str, ...] = ("off", "auto", "vision", "qwen")
DEFAULT_SECOND_READER = "auto"

#: Second-reader CER thresholds calibrated on Dataset B (FA/FR < 50% FR).
DEFAULT_VISION_MAX_CER = 0.08
DEFAULT_QWEN_MAX_CER = 0.05

#: Minimum character count (excluding outer whitespace) to invoke the second reader.
SECOND_READER_MIN_CHARS = 5

#: Default maximum normalized CTC Character Error Rate (0.0 = strict content equality).
DEFAULT_MAX_CER = 0.0

#: Default attempts per mini-batch (2 enables style selection among passing candidates with early exit).
DEFAULT_ATTEMPTS = 2

#: Default retry rounds for full runs (3 rounds x 2 attempts = 6 max attempts).
DEFAULT_RETRY_ROUNDS = 3

#: Max attempts for split multi-word runs, split single words, and sub-word chunks.
SPLIT_MULTI_MAX_ATTEMPTS = 3
SPLIT_SINGLE_MAX_ATTEMPTS = 2
SUBWORD_MAX_ATTEMPTS = 4

#: Maximum mini-batch size when adaptive early exit is enabled.
DEFAULT_MINI_BATCH = 2

#: Maximum mild horizontal scale-down allowed to fit a line without reflow (5%).
MAX_FIT_OVERFLOW = 0.05

#: Target line fill fraction for initial estimate-based line breaking.
DEFAULT_FILL_TARGET = 0.93

#: Underfill threshold below which we attempt pulling the next cluster onto the line.
UNDERFILL_PULL_THRESHOLD = 0.76

#: Lowercase x-height of DejaVuSans in em (matches ``glyphs`` text sizing).
TARGET_X_HEIGHT_EM = 0.547

#: Conservative point budget below Scrawler's hard ``MAX_POINTS = 1200`` limit.
SAFE_MAX_POINTS = 1120

#: Conservative character cap per single cursive run when planner is unavailable.
SAFE_MAX_RUN_CHARS = 60

#: Minimum alphanumeric characters in a standalone prose run to invoke the line model.
#: Short runs (1-2 chars) and punctuation adjacent to formulas are attached to
#: neighboring prose runs whenever possible; truly isolated 1-2 char runs fall
#: back to glyphs because Scrawler's line CTC wraps them in spurious symbols.
MIN_MODEL_RUN_ALNUM = 3

#: Default sample batch budgets (items * attempts) for CPU vs Apple Silicon MPS.
DEFAULT_BATCH_SIZE = 4
DEFAULT_MPS_BATCH_SIZE = 16

#: Style cosine floor below which a first-round passing candidate gets one style-upgrade retry.
MIN_STYLE_COS = 0.40

#: Default normalized model x-height calibration bounds for real cursive models.
DEFAULT_STYLE_X_HEIGHT = 0.255
DEFAULT_X_HEIGHT_BOUNDS: tuple[float, float] = (0.20, 0.34)

#: Characters whose top and bottom define lowercase x-height.
_X_HEIGHT_CHARS = frozenset("acemnorsuvwxz")

#: Characters whose bottom sits on the baseline (no descenders).
_BASELINE_CHARS = frozenset("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789") - frozenset("fgjpqyQ")

_RETRY_SEED_OFFSET = 1_000_003


# --------------------------------------------------------------------------
# Accounting & reporting
# --------------------------------------------------------------------------


class SecondReaderUnavailableError(RuntimeError):
    """Raised when an explicitly requested second reader (``vision`` or ``qwen``) is unavailable."""


@dataclass
class TextEngineStats:
    """Per-render accounting for ``--text-engine model`` (reported with ``-v``)."""

    style_name: str = ""
    model_version: str = ""
    max_cer: float = DEFAULT_MAX_CER
    model_runs: int = 0
    split_model_runs: int = 0
    subword_model_words: int = 0
    model_words: int = 0
    model_chars: int = 0
    fallback_chars: int = 0
    cache_hits: int = 0
    cache_misses: int = 0
    reflows: int = 0
    mild_scales: int = 0
    fallback_cer: int = 0
    fallback_content: int = 0
    fallback_word_count: int = 0
    fallback_unknown_chars: int = 0
    fallback_symbols: int = 0
    fallback_error: int = 0
    non_prose_glyphs: int = 0
    second_reader_mode: str = DEFAULT_SECOND_READER
    second_reader_active: str = "off"
    second_reader_disabled: list[str] = field(default_factory=list)
    second_reader_checked: int = 0
    second_reader_rejected: int = 0
    second_reader_cache_hits: int = 0
    accepted_without_second_reader: int = 0
    cer_values: list[float] = field(default_factory=list)
    rejected_samples: list[str] = field(default_factory=list)

    @property
    def total_fallback_runs(self) -> int:
        return (
            self.fallback_cer
            + self.fallback_content
            + self.fallback_word_count
            + self.fallback_unknown_chars
            + self.fallback_symbols
            + self.fallback_error
        )

    @property
    def total_prose_runs(self) -> int:
        return self.model_runs + self.split_model_runs + self.total_fallback_runs

    @property
    def model_share(self) -> float:
        total = self.total_prose_runs
        return ((self.model_runs + self.split_model_runs) / total) if total else 1.0

    @property
    def total_prose_chars(self) -> int:
        return self.model_chars + self.fallback_chars

    @property
    def model_char_share(self) -> float:
        total = self.total_prose_chars
        return (self.model_chars / total) if total else 1.0

    def record_rejection(self, reason: str, text: str, cer: float | None = None, hyp: str | None = None) -> None:
        if len(self.rejected_samples) >= 20:
            return
        snippet = text if len(text) <= 45 else text[:42] + "..."
        detail = f"{reason}"
        if cer is not None:
            detail += f" cer={cer:.3f}"
        if hyp is not None:
            h_snip = hyp if len(hyp) <= 35 else hyp[:32] + "..."
            detail += f" hyp={h_snip!r}"
        self.rejected_samples.append(f"{detail}: {snippet!r}")

    def summary(self) -> str:
        total = self.total_prose_runs
        pct = 100.0 * self.model_share if total else 100.0
        char_pct = 100.0 * self.model_char_share
        mean_cer = float(np.mean(self.cer_values)) if self.cer_values else 0.0
        max_cer_seen = float(np.max(self.cer_values)) if self.cer_values else 0.0
        split_note = f"+{self.split_model_runs} split" if self.split_model_runs else ""
        sub_note = f", {self.subword_model_words} subword" if self.subword_model_words else ""
        disabled_note = (
            f", disabled={'+'.join(self.second_reader_disabled)}"
            if self.second_reader_disabled
            else ""
        )
        unverified_note = (
            f", {self.accepted_without_second_reader} accepted_without_second_reader"
            if self.accepted_without_second_reader
            else ""
        )
        lines = [
            f"text engine: model (style={self.style_name!r}, {self.model_version}, max_cer={self.max_cer:.2f}, "
            f"second_reader={self.second_reader_active}{disabled_note})",
            f"  model runs: {self.model_runs}{split_note}/{total} ({pct:.1f}%, {self.model_words} words{sub_note}, "
            f"chars {self.model_chars}/{self.total_prose_chars} = {char_pct:.1f}%, "
            f"mean CER {mean_cer:.3f}, max CER {max_cer_seen:.3f})",
            f"  cache: {self.cache_hits} hits, {self.cache_misses} misses; "
            f"second_reader: {self.second_reader_checked} checked ({self.second_reader_cache_hits} cached), "
            f"{self.second_reader_rejected} rejected{unverified_note}; reflows: {self.reflows}, mild fit-scales: {self.mild_scales}",
            f"  glyphs fallbacks: {self.total_fallback_runs} "
            f"(cer={self.fallback_cer}, content={self.fallback_content}, word_count={self.fallback_word_count}, "
            f"unknown_chars={self.fallback_unknown_chars}, symbols={self.fallback_symbols}, "
            f"error={self.fallback_error}); non-prose glyphs: {self.non_prose_glyphs}",
        ]
        for sample in self.rejected_samples[:8]:
            lines.append(f"    fallback: {sample}")
        return "\n".join(lines)


# --------------------------------------------------------------------------
# Style resolution & error guidance
# --------------------------------------------------------------------------


def resolve_text_style(
    text_style: str | Path | TextStyle | None,
    *,
    pack_style_name: str | None = None,
) -> TextStyle:
    """Resolve the :class:`TextStyle` for ``--text-engine model``.

    1. If ``text_style`` is explicitly supplied, load it (or return if already a
       :class:`TextStyle`).
    2. Otherwise, if ``pack_style_name`` (from ``--style``) has an installed
       text style of the same name, load that.
    3. Otherwise raise :class:`TextStyleError` with actionable instructions.
    """
    if isinstance(text_style, TextStyle):
        return text_style
    if text_style is not None:
        try:
            return load_text_style(text_style)
        except TextStyleError as exc:
            raise TextStyleError(_missing_style_help(str(text_style), str(exc))) from None

    if pack_style_name:
        try:
            return load_text_style(pack_style_name)
        except TextStyleError:
            pass

    hint_name = pack_style_name if (pack_style_name and pack_style_name != "generic") else "myhand"
    raise TextStyleError(_missing_style_help(pack_style_name, f"no text style found for --style {pack_style_name!r}" if pack_style_name else "no text style specified", example_name=hint_name))


def _missing_style_help(requested: str | None, reason: str, *, example_name: str = "myhand") -> str:
    installed = [ts.name for ts in list_text_styles()]
    parts = [reason]
    if installed:
        parts.append(f"installed text styles: {', '.join(installed)} (pass --text-style NAME)")
    parts.append(
        f"to create a text style from a handwriting sample, run: "
        f"deepcursive style add <sample.pdf|.rm|.inkml> --name {example_name}"
    )
    return "; ".join(parts)


# --------------------------------------------------------------------------
# Disk cache ($DEEPCURSIVE_DATA/cache/text-model/)
# --------------------------------------------------------------------------


def style_fingerprint(style: TextStyle) -> str:
    """Stable SHA-256 fingerprint of a :class:`TextStyle`'s ink, text, and marks."""
    h = hashlib.sha256()
    h.update(style.name.encode("utf-8"))
    h.update(b"\0")
    h.update(f"{style.step:.6f}".encode("ascii"))
    h.update(b"\0")
    h.update(style.primary_line.text.encode("utf-8"))
    h.update(b"\0")
    deltas = np.ascontiguousarray(style.primary_deltas(), dtype=np.float32)
    h.update(deltas.tobytes())
    for kind in sorted(style.diacritic_marks):
        h.update(b"\x01")
        h.update(kind.encode("utf-8"))
        for stroke in style.diacritic_marks[kind]:
            arr = np.ascontiguousarray(stroke, dtype=np.float32)[:, :2]
            h.update(arr.shape[0].to_bytes(4, "little", signed=False))
            h.update(arr.tobytes())
    return h.hexdigest()[:32]


def backend_model_version(backend: TextBackend) -> str:
    ver = getattr(backend, "model_version", None)
    if isinstance(ver, str) and ver:
        return ver
    return type(backend).__name__


class TextRunCache:
    """Atomic disk cache for :class:`WriteResult` under ``$DEEPCURSIVE_DATA/cache/text-model/``.

    Disabled automatically when ``$DEEPCURSIVE_DATA`` does not exist on disk.
    """

    def __init__(self, root: Path | None = None, *, enabled: bool = True) -> None:
        self._dir: Path | None = None
        if not enabled:
            return
        if root is not None:
            if root.parent.is_dir() or root.is_dir():
                self._dir = root
                if self._dir.is_dir():
                    self.cleanup_stale_temps()
            return
        ddir = data_dir()
        if ddir.is_dir():
            self._dir = ddir / "cache" / "text-model"
            if self._dir.is_dir():
                self.cleanup_stale_temps()

    def cleanup_stale_temps(self, *, max_age_seconds: float = 600.0) -> int:
        """Remove leftover ``.tmp-*.npz`` files left behind by interrupted writes."""
        if self._dir is None or not self._dir.is_dir():
            return 0
        now = time.time()
        removed = 0
        try:
            for tmp in self._dir.rglob(".tmp-*.npz"):
                try:
                    age = now - tmp.stat().st_mtime
                    if age >= max_age_seconds:
                        tmp.unlink(missing_ok=True)
                        removed += 1
                except OSError:
                    continue
        except OSError:
            return removed
        return removed

    @property
    def enabled(self) -> bool:
        return self._dir is not None

    @property
    def cache_dir(self) -> Path | None:
        return self._dir

    def make_key(
        self,
        *,
        text: str,
        style_fp: str,
        seed: int,
        params: dict[str, object],
        model_version: str,
    ) -> str:
        payload = json.dumps(
            {
                "v": CACHE_FORMAT_VERSION,
                "text": text,
                "style": style_fp,
                "seed": int(seed),
                "params": params,
                "model": model_version,
            },
            sort_keys=True,
            ensure_ascii=False,
            separators=(",", ":"),
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def _entry_path(self, key: str) -> Path:
        assert self._dir is not None
        return self._dir / key[:2] / f"{key}.npz"

    def get(self, key: str) -> WriteResult | None:
        if self._dir is None:
            return None
        path = self._entry_path(key)
        if not path.is_file():
            return None
        try:
            with np.load(path, allow_pickle=False) as data:
                meta = json.loads(str(data["meta_json"].item()))
                deltas = np.array(data["deltas"], dtype=np.float32)
                durations = [int(v) for v in data["durations"].tolist()]
                lengths = [int(v) for v in data["stroke_lengths"].tolist()]
                pts = np.array(data["stroke_points"], dtype=np.float32)
                if deltas.ndim != 2 or deltas.shape[1] != 3 or not np.isfinite(deltas).all():
                    return None
                if pts.ndim != 2 or pts.shape[1] != 2 or not np.isfinite(pts).all():
                    return None
                if any(n < 0 for n in lengths) or sum(lengths) != len(pts):
                    return None
                strokes: list[Stroke] = []
                pos = 0
                for n in lengths:
                    strokes.append(pts[pos : pos + n].copy())
                    pos += n
            raw_sr = meta.get("second_reader_reads")
            sr_reads = (
                {str(k): str(v) for k, v in raw_sr.items()}
                if isinstance(raw_sr, dict)
                else {}
            )
            return WriteResult(
                strokes=strokes,
                deltas=deltas,
                text=str(meta["text"]),
                rendered_text=str(meta["rendered_text"]),
                durations=durations,
                cer=meta.get("cer"),
                cos=meta.get("cos"),
                attempt_cers=list(meta.get("attempt_cers", [])),
                attempt_cos=list(meta.get("attempt_cos", [])),
                diacritics_applied=int(meta.get("diacritics_applied", 0)),
                recognized_text=meta.get("recognized_text"),
                second_reader_reads=sr_reads,
            )
        except (
            OSError,
            ValueError,
            KeyError,
            TypeError,
            IndexError,
            EOFError,
            zipfile.BadZipFile,
            zlib.error,
            json.JSONDecodeError,
            Exception,
        ):
            # Any corrupt, empty, or truncated cache file is treated as a miss.
            return None

    def put(self, key: str, result: WriteResult) -> None:
        if self._dir is None:
            return
        path = self._entry_path(key)
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            valid_strokes = [np.asarray(s, dtype=np.float32)[:, :2] for s in result.strokes if len(s) > 0]
            lengths = np.array([len(s) for s in valid_strokes], dtype=np.int32)
            pts = (
                np.concatenate(valid_strokes, axis=0).astype(np.float32)
                if valid_strokes
                else np.zeros((0, 2), dtype=np.float32)
            )
            meta = {
                "text": result.text,
                "rendered_text": result.rendered_text,
                "cer": result.cer,
                "cos": result.cos,
                "attempt_cers": list(result.attempt_cers),
                "attempt_cos": list(result.attempt_cos),
                "diacritics_applied": int(result.diacritics_applied),
                "recognized_text": result.recognized_text,
                "second_reader_reads": dict(getattr(result, "second_reader_reads", {}) or {}),
            }
            fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=".tmp-", suffix=".npz")
            os.close(fd)
            tmp_path = Path(tmp_name)
            try:
                with tmp_path.open("wb") as fh:
                    np.savez(
                        fh,
                        deltas=np.asarray(result.deltas, dtype=np.float32),
                        durations=np.asarray(result.durations, dtype=np.int32),
                        stroke_lengths=lengths,
                        stroke_points=pts,
                        meta_json=np.array(json.dumps(meta, ensure_ascii=False)),
                    )
                os.replace(tmp_path, path)
            except Exception:
                tmp_path.unlink(missing_ok=True)
                raise
        except OSError:
            return


# --------------------------------------------------------------------------
# Quality verification, character eligibility, and geometry conversion
# --------------------------------------------------------------------------


def is_model_char(ch: str, known_chars: set[str], *, diacritics: str = "overlay") -> bool:
    """Return ``True`` if ``ch`` can be rendered by the text model without loss."""
    # Em-dash and en-dash are frequently rendered as '-' by Scrawler, causing strict punct rejections.
    if ch in ("\u2014", "\u2013"):
        return False
    if ch == "\u00a0":
        return " " in known_chars
    if ch in known_chars:
        return True
    if diacritics in ("overlay", "ascii") and ch in HR_BASE_MAP:
        return HR_BASE_MAP[ch][0] in known_chars
    return False


def is_model_token(token: str, known_chars: set[str], *, diacritics: str = "overlay") -> tuple[bool, str]:
    """Check whether a whitespace-free token should go to the cursive text model.

    Returns ``(ok, fallback_reason)`` where ``fallback_reason`` is ``""``,
    ``"unknown_chars"`` (contains a character outside ``known_chars`` / Croatian
    overlay), or ``"symbols"`` (known punctuation/symbols with no alphanumerics).
    """
    if not token:
        return False, "symbols"
    for ch in token:
        if not is_model_char(ch, known_chars, diacritics=diacritics):
            return False, "unknown_chars"
    if not any(ch.isalnum() for ch in token):
        return False, "symbols"
    return True, ""


def extract_digits_and_punct(text: str) -> str:
    """Extract the exact sequence of digits and punctuation/symbols (zero tolerance)."""
    return "".join(ch for ch in text if ch.isdigit() or (not ch.isalpha() and not ch.isspace()))


def normalize_for_content_check(
    text: str,
    *,
    recognizer_known_chars: set[str] | None = None,
    case_sensitive: bool = True,
    allow_ambiguous_case: bool = True,
) -> str:
    """Normalize text for content verification.

    Collapses whitespace, folds Croatian diacritics ONLY when the recognizer
    does not know them, and preserves letter case by default except for
    same-shape handwritten letters (``c o s v w x z č ć š ž``) when
    ``allow_ambiguous_case=True`` (which are verified geometrically instead).
    """
    collapsed = " ".join(text.replace("\u00a0", " ").split())
    folded, _ = fold_croatian(collapsed, known_chars=recognizer_known_chars)
    if not case_sensitive:
        return folded.lower()
    return fold_ambiguous_case(folded) if allow_ambiguous_case else folded


def _recognizer_known_chars(backend: TextBackend | None, known_chars: set[str]) -> set[str]:
    rec_known = getattr(backend, "recognizer_known_chars", None)
    if rec_known is not None:
        return set(rec_known)
    return known_chars


def check_write_result(
    result: WriteResult,
    target_text: str,
    *,
    known_chars: set[str],
    diacritics: str = "overlay",
    max_cer: float = DEFAULT_MAX_CER,
    case_sensitive: bool = True,
    allow_ambiguous_case: bool = True,
    style_x_height: float | None = None,
    backend: TextBackend | None = None,
) -> tuple[bool, str]:
    """Verify legibility and content fidelity of a generated cursive segment.

    Returns ``(accepted, reason)``. A segment is accepted only if:
    - strokes are non-empty, finite, with positive width and height,
    - no character was dropped by the backend,
    - recognized word count equals the target word count,
    - the sequence of digits and punctuation matches the target with zero tolerance,
    - under the default strict threshold (``max_cer <= 0.0``), normalized
      recognized text equals normalized target text (diacritics folded only when
      absent from the recognizer's vocabulary; case-sensitive for all letters
      except same-shape ``c o s v w x z č ć š ž``),
    - when ``case_sensitive`` and ``allow_ambiguous_case`` are enabled, same-shape
      ambiguous letters pass :func:`check_ambiguous_case_geometry` (an uppercase
      target rises at least ``AMBIGUOUS_UPPER_MIN_RATIO`` body heights above the
      baseline, a lowercase one at most ``AMBIGUOUS_LOWER_MAX_RATIO``; short
      segments lean on the backend's ``case_body_height``),
    - effective CER is finite and ``<= max_cer``.
    """
    valid = [np.asarray(s, dtype=np.float32) for s in result.strokes if len(s) > 0]
    if not valid:
        return False, "empty"
    pts = np.concatenate(valid, axis=0)
    if not np.isfinite(pts).all():
        return False, "empty"
    if float(pts[:, 0].max() - pts[:, 0].min()) <= 1e-4 or float(pts[:, 1].max() - pts[:, 1].min()) <= 1e-4:
        return False, "empty"

    if diacritics == "drop":
        expected_model_text = target_text
    else:
        expected_model_text, _ = fold_croatian(target_text, known_chars=known_chars)
    if result.rendered_text != expected_model_text:
        return False, "dropped_chars"

    expected_words = len(ascii_fold_text(target_text.replace("\u00a0", " ")).split())
    hyp = result.recognized_text
    if hyp is None and backend is not None and hasattr(backend, "read"):
        try:
            hyp = str(backend.read(result.deltas))
            result.recognized_text = hyp
        except Exception:  # noqa: BLE001
            hyp = None

    if hyp is not None:
        if len(hyp.split()) != expected_words:
            return False, "word_count"
        if extract_digits_and_punct(expected_model_text) != extract_digits_and_punct(hyp):
            return False, "digits_punct"
    else:
        if len(result.rendered_text.split()) != expected_words:
            return False, "word_count"

    if result.cer is None or not math.isfinite(result.cer):
        return False, "cer"

    if hyp is None:
        if max_cer <= 0.0:
            return False, "content_mismatch"
        if result.cer > max_cer:
            return False, "cer"
        return True, ""

    rec_known = _recognizer_known_chars(backend, known_chars)
    norm_target = normalize_for_content_check(
        target_text,
        recognizer_known_chars=rec_known,
        case_sensitive=case_sensitive,
        allow_ambiguous_case=allow_ambiguous_case,
    )
    norm_hyp = normalize_for_content_check(
        hyp,
        recognizer_known_chars=rec_known,
        case_sensitive=case_sensitive,
        allow_ambiguous_case=allow_ambiguous_case,
    )
    norm_cer = edit_distance_rate(norm_target, norm_hyp)
    raw_hyp_cer = edit_distance_rate(expected_model_text, hyp)
    if abs(float(result.cer) - raw_hyp_cer) <= 1e-4:
        effective_cer = norm_cer
    else:
        effective_cer = max(float(result.cer), norm_cer)

    if max_cer <= 0.0:
        if norm_hyp != norm_target:
            return False, "content_mismatch"
        if effective_cer > 0.0:
            return False, "cer"
    elif effective_cer > max_cer:
        return False, "cer"

    if case_sensitive and allow_ambiguous_case:
        eff_style_xh = (
            float(style_x_height)
            if style_x_height is not None
            else float(getattr(backend, "default_x_height", DEFAULT_STYLE_X_HEIGHT))
        )
        geom_ok, geom_reason = check_ambiguous_case_geometry(
            result.deltas,
            result.rendered_text,
            result.durations,
            target_text,
            hyp,
            recognizer_known_chars=rec_known,
            style_x_height=eff_style_xh,
            body_prior=getattr(backend, "case_body_height", None),
        )
        if not geom_ok:
            return False, geom_reason

    return True, ""


def _measure_slant_deg(
    strokes: Sequence[Stroke],
    min_seg: float,
    *,
    resample_step: float | None = None,
) -> float | None:
    """Median slant angle (degrees, + = right lean) of near-vertical segments."""
    angles: list[np.ndarray] = []
    for s in strokes:
        if len(s) < 2:
            continue
        pts = resample_stroke(s, step=resample_step) if (resample_step is not None and resample_step > 0) else s
        if len(pts) < 2:
            continue
        d = np.diff(pts, axis=0)
        dx, dy = d[:, 0], d[:, 1]
        seg = np.hypot(dx, dy)
        vert = (np.abs(dy) > 1.5 * np.abs(dx)) & (seg > min_seg)
        if vert.any():
            ang = np.degrees(np.arctan2(-dx[vert] * np.sign(dy[vert]), np.abs(dy[vert])))
            angles.append(ang)
    if not angles:
        return None
    cat = np.concatenate(angles)
    if len(cat) < 4:
        return None
    return float(np.median(cat))


def _align_strokes_slant(
    strokes: list[Stroke],
    options: LayoutOptions,
    *,
    max_total_deg: float = 22.0,
) -> list[Stroke]:
    """Iteratively shear ``strokes`` so their 1 pt resampled stem slant matches ``options.slant``."""
    from ..layout import shear

    cur = _measure_slant_deg(strokes, min_seg=0.3, resample_step=1.0)
    if cur is None:
        return shear(strokes, options.shear) if abs(options.shear) > 1e-4 else strokes

    applied_deg = 0.0
    out = strokes
    for _ in range(2):
        cur_val = _measure_slant_deg(out, min_seg=0.3, resample_step=1.0)
        if cur_val is None:
            break
        cur_clamped = float(np.clip(cur_val, -24.0, 24.0))
        needed = float(options.slant) - cur_clamped
        if abs(needed) <= 0.35:
            break
        rem_lo = -max_total_deg - applied_deg
        rem_hi = max_total_deg - applied_deg
        delta = float(np.clip(needed, rem_lo, rem_hi))
        if abs(delta) <= 0.25:
            break
        eff_shear = math.tan(math.radians(cur_clamped + delta)) - math.tan(math.radians(cur_clamped))
        if abs(eff_shear) <= 1e-4:
            break
        out = shear(out, eff_shear)
        applied_deg += delta
    return out


def _estimate_baseline_xheight_detail(
    result: WriteResult,
    default_x_height: float,
) -> tuple[float, float | None, int]:
    """Estimate ``(y_baseline, measured_x_height, n_x_height_chars)`` in model coordinates."""
    deltas = np.asarray(result.deltas, dtype=np.float32)
    pts = np.cumsum(deltas[:, :2], axis=0) if len(deltas) else np.zeros((0, 2), dtype=np.float32)
    if len(pts) == 0:
        return 0.0, None, 0

    x_tops: list[float] = []
    x_heights: list[float] = []
    base_bots: list[float] = []

    if result.durations and result.rendered_text and len(result.durations) == len(result.rendered_text):
        starts = np.cumsum([0] + [max(1, int(d)) for d in result.durations])
        for i, ch in enumerate(result.rendered_text):
            p0 = int(starts[i])
            p1 = min(int(starts[i + 1]), len(pts))
            if p1 <= p0:
                continue
            ys = pts[p0:p1, 1]
            if ch in _X_HEIGHT_CHARS and len(ys) >= 2:
                lo = float(np.percentile(ys, 5))
                hi = float(np.percentile(ys, 95))
                if hi > lo:
                    x_tops.append(lo)
                    x_heights.append(hi - lo)
            if ch in _BASELINE_CHARS:
                base_bots.append(float(np.percentile(ys, 92)))

    if base_bots:
        y_base = float(np.median(base_bots))
    elif x_tops:
        y_base = float(np.median(x_tops)) + (float(np.median(x_heights)) if x_heights else default_x_height)
    else:
        y_base = float(np.percentile(pts[:, 1], 80))

    measured_xh: float | None = None
    if x_heights:
        vals = sorted(x_heights)
        if len(vals) >= 6:
            trim = max(1, len(vals) // 6)
            vals = vals[trim:-trim]
        med_char = float(np.median(vals))
        if len(x_tops) >= 3 and base_bots:
            body_span = y_base - float(np.median(x_tops))
            if 0.12 <= body_span <= 0.85:
                cand = 0.5 * (med_char + body_span)
            else:
                cand = med_char
        else:
            cand = med_char
        if 0.12 <= cand <= 0.85:
            measured_xh = cand

    return y_base, measured_xh, len(x_heights)


def _estimate_baseline_and_xheight(
    result: WriteResult,
    default_x_height: float,
) -> tuple[float, float | None]:
    """Estimate ``(y_baseline, measured_x_height)`` in model coordinates from ``durations``."""
    y_base, measured_xh, _ = _estimate_baseline_xheight_detail(result, default_x_height)
    return y_base, measured_xh


def write_result_to_inkbox(
    result: WriteResult,
    size: float,
    options: LayoutOptions,
    *,
    style_x_height: float,
    text_style: str = "",
    normalize_x_height: bool = True,
) -> InkBox:
    """Convert a model :class:`WriteResult` to a baseline-aligned, x-height-normalized :class:`InkBox`."""
    from ..layout import InkBox

    y_base, measured_xh, n_xh = _estimate_baseline_xheight_detail(result, style_x_height)
    if normalize_x_height and measured_xh is not None:
        if n_xh >= 4:
            eff_xh = measured_xh
        else:
            w = n_xh / (n_xh + 2.0)
            eff_xh = w * measured_xh + (1.0 - w) * style_x_height
    else:
        eff_xh = style_x_height
    eff_xh = float(np.clip(eff_xh, 0.14, 0.75))
    scale = (TARGET_X_HEIGHT_EM * size) / eff_xh

    raw_strokes = [np.asarray(s, dtype=np.float32)[:, :2] for s in result.strokes if len(s) > 0]
    if not raw_strokes:
        return InkBox([], 0.0, 0.76 * size, 0.24 * size)

    # Guard against degenerate vertical explosions while preserving natural ascender/descender proportions.
    all_raw = np.concatenate(raw_strokes, axis=0)
    raw_h = float(all_raw[:, 1].max() - all_raw[:, 1].min())
    if raw_h * scale > 3.5 * size:
        scale = (3.5 * size) / raw_h

    k_scale = np.float32(scale)
    y_off = np.float32(y_base)
    strokes = [
        np.stack([s[:, 0] * k_scale, (s[:, 1] - y_off) * k_scale], axis=1).astype(np.float32)
        for s in raw_strokes
    ]

    # Match layout slant accurately without double-slanting already-slanted cursive ink.
    strokes = _align_strokes_slant(strokes, options)

    pts = np.concatenate(strokes, axis=0)
    left = float(pts[:, 0].min())
    off = np.array([-left, 0.0], dtype=np.float32)
    strokes = [s + off for s in strokes]
    width = float(pts[:, 0].max()) - left
    ascent = max(0.76 * size, float(-pts[:, 1].min()))
    descent = max(0.24 * size, float(pts[:, 1].max()))

    if "b" in text_style and strokes:
        dx, dy = 0.032 * size, -0.018 * size
        boff = np.array([dx, dy], dtype=np.float32)
        strokes = strokes + [s + boff for s in strokes]
        width += dx

    return InkBox(strokes, width, ascent, descent)


def _probe_tag(box: InkBox, text: str) -> InkBox:
    """Tag model-written prose ink with its text for page-level evaluation (no-op unless probing)."""
    from .. import inkprobe
    from ..layout import InkBox as _InkBox

    if inkprobe.active() is None or not box.strokes:
        return box
    return _InkBox(inkprobe.tag_strokes(box.strokes, "word", text), box.width, box.ascent, box.descent)


# --------------------------------------------------------------------------
# Sub-word syllable / 3-5 char splitting and same-baseline stitching
# --------------------------------------------------------------------------

_SYLLABLE_VOWELS = frozenset("aeiouAEIOU")
_SYLLABLE_ONSET2 = frozenset({
    "st", "sp", "sk", "pr", "tr", "kr", "br", "dr", "gr", "fr", "vr",
    "pl", "kl", "bl", "gl", "fl", "sl", "zl", "nj", "lj", "dz", "ch",
    "sh", "th", "ph", "št", "šp", "šk", "čl", "žl", "dž",
})
_SYLLABLE_DIGRAPHS = frozenset({"lj", "nj", "dž", "ch", "sh", "th", "ck", "ng"})


def _is_syllable_vowel(core: str, idx: int) -> bool:
    ch = core[idx]
    if ch in _SYLLABLE_VOWELS:
        return True
    if ch in "rR":
        prev_v = idx > 0 and core[idx - 1] in _SYLLABLE_VOWELS
        next_v = idx + 1 < len(core) and core[idx + 1] in _SYLLABLE_VOWELS
        if not prev_v and not next_v and (idx + 1 < len(core) or idx > 0):
            return True
    return False


def _syllable_boundaries(core: str) -> set[int]:
    """Return preferred Croatian/European syllable cut indices in ``core``."""
    n = len(core)
    vpos = [i for i in range(n) if _is_syllable_vowel(core, i)]
    bounds: set[int] = set()
    for a, b in zip(vpos, vpos[1:]):
        gap = b - a - 1
        if gap == 0:
            bounds.add(b)
        elif gap == 1:
            bounds.add(a + 1)
        else:
            if gap >= 2 and core[b - 2 : b].lower() in _SYLLABLE_ONSET2:
                cut = b - 2
            elif gap >= 2 and core[a + 1 : a + 3].lower() in ("ck", "ng"):
                cut = a + 3
            else:
                cut = a + 2
            if a < cut < b:
                bounds.add(cut)
    return bounds


def split_word_chunks(word: str, *, min_len: int = 3, max_len: int = 5) -> list[str]:
    """Split a word into 3-5 letter chunks preferring natural syllable boundaries.

    Preserves leading and trailing punctuation on the outer chunks. Returns
    ``[word]`` unchanged if the alphanumeric core has fewer than ``2 * min_len``
    characters.
    """
    m = re.match(r"^([^0-9A-Za-zčćšžđČĆŠŽĐ]*)(.*?)([^0-9A-Za-zčćšžđČĆŠŽĐ]*)$", word)
    if not m:
        return [word]
    prefix, core, suffix = m.groups()
    n = len(core)
    if n < 2 * min_len:
        return [word]

    bounds = _syllable_boundaries(core)
    inf = 1e9
    dp = [inf] * (n + 1)
    prev = [-1] * (n + 1)
    dp[0] = 0.0
    len_pen = {3: 0.12, 4: 0.0, 5: 0.35}

    for end in range(min_len, n + 1):
        for seg_len in range(min_len, max_len + 1):
            start = end - seg_len
            if start < 0 or dp[start] >= inf:
                continue
            cost = dp[start] + len_pen.get(seg_len, 0.5)
            if end < n:
                if end not in bounds:
                    cost += 1.2
                else:
                    # Slight preference for breaking after a closed-syllable coda consonant.
                    if not _is_syllable_vowel(core, end - 1):
                        cost -= 0.12
                if core[end - 1 : end + 1].lower() in _SYLLABLE_DIGRAPHS:
                    cost += 0.9
            if cost < dp[end]:
                dp[end] = cost
                prev[end] = start

    if prev[n] < 0:
        return [word]

    chunks: list[str] = []
    cur = n
    while cur > 0:
        st = prev[cur]
        chunks.append(core[st:cur])
        cur = st
    chunks.reverse()
    chunks[0] = prefix + chunks[0]
    chunks[-1] = chunks[-1] + suffix
    return chunks


def stitch_subword_results(
    results: Sequence[WriteResult],
    size: float,
    options: LayoutOptions,
    *,
    style_x_height: float,
    text_style: str = "",
) -> InkBox:
    """Join verified sub-word :class:`WriteResult` chunks onto one shared baseline and scale."""
    from ..layout import InkBox, _kern

    details = [_estimate_baseline_xheight_detail(r, style_x_height) for r in results]
    valid_xhs = [xh for _, xh, _ in details if xh is not None]
    if valid_xhs:
        eff_xh = float(np.clip(float(np.median(valid_xhs)), 0.14, 0.75))
    else:
        eff_xh = float(np.clip(style_x_height, 0.14, 0.75))
    scale = (TARGET_X_HEIGHT_EM * size) / eff_xh

    # Normalize each chunk to shared baseline y=0 and shared x-height scale, then align slant.
    chunk_boxes: list[InkBox] = []
    for res, (y_base, _, _) in zip(results, details):
        raw_strokes = [np.asarray(s, dtype=np.float32)[:, :2] for s in res.strokes if len(s) > 0]
        if not raw_strokes:
            continue
        all_raw = np.concatenate(raw_strokes, axis=0)
        raw_h = float(all_raw[:, 1].max() - all_raw[:, 1].min())
        c_scale = min(scale, (3.5 * size) / raw_h) if raw_h * scale > 3.5 * size else scale
        k_s = np.float32(c_scale)
        y_off = np.float32(y_base)
        stks = [
            np.stack([s[:, 0] * k_s, (s[:, 1] - y_off) * k_s], axis=1).astype(np.float32)
            for s in raw_strokes
        ]
        stks = _align_strokes_slant(stks, options)
        pts = np.concatenate(stks, axis=0)
        left = float(pts[:, 0].min())
        off = np.array([-left, 0.0], dtype=np.float32)
        stks = [s + off for s in stks]
        w = float(pts[:, 0].max()) - left
        asc = max(0.76 * size, float(-pts[:, 1].min()))
        desc = max(0.24 * size, float(pts[:, 1].max()))
        chunk_boxes.append(InkBox(stks, w, asc, desc))

    if not chunk_boxes:
        return InkBox([], 0.0, 0.76 * size, 0.24 * size)

    # Join chunks horizontally with tight intra-word letter spacing (not a word space).
    intra_gap = max(0.35, 0.045 * size)
    joined: list[Stroke] = []
    prev_pts: np.ndarray | None = None
    right_edge = 0.0
    ascent = 0.76 * size
    descent = 0.24 * size
    for cbox in chunk_boxes:
        cpts = cbox.points(size)
        if prev_pts is None:
            shift = 0.0
        elif len(cpts) and len(prev_pts):
            shift = max(_kern(prev_pts, cpts, intra_gap, size), right_edge + 0.25 * intra_gap)
        else:
            shift = right_edge + intra_gap
        off = np.array([shift, 0.0], dtype=np.float32)
        joined.extend(s + off for s in cbox.strokes)
        if len(cpts):
            prev_pts = cpts + off
        right_edge = shift + cbox.width
        ascent = max(ascent, cbox.ascent)
        descent = max(descent, cbox.descent)

    if "b" in text_style and joined:
        dx, dy = 0.032 * size, -0.018 * size
        boff = np.array([dx, dy], dtype=np.float32)
        joined = joined + [s + boff for s in joined]
        right_edge += dx

    return InkBox(joined, right_edge, ascent, descent)


# --------------------------------------------------------------------------
# Inline tokenization & paragraph line breaking
# --------------------------------------------------------------------------


@dataclass
class _ProseToken:
    text: str  # raw text (NBSP normalized to space when sent to model)
    style: str = ""  # subset of "b", "i", "u"
    is_punct: bool = False  # pure punctuation with all chars in known_chars


@dataclass
class _FixedToken:
    box: InkBox
    style: str = ""  # underline/italic style (without "b")


@dataclass
class _Cluster:
    """Unbreakable sequence of adjacent tokens (e.g. ``$x$,`` or ``word^1``)."""

    tokens: list[_ProseToken | _FixedToken]
    space_before: bool
    footnotes: tuple[Footnote, ...] = ()
    newline: bool = False
    glue: float | None = None


def _nonspace_len(text: str) -> int:
    return sum(1 for ch in text if not ch.isspace())


def _run_seed(base_seed: int, text: str, occurrence: int) -> int:
    digest = hashlib.blake2b(
        f"{int(base_seed)}:{int(occurrence)}:{text}".encode("utf-8"),
        digest_size=4,
    ).digest()
    return int.from_bytes(digest, "little") & 0x7FFFFFFF


def _group_run_word_units(
    run_items: Sequence[tuple[str, bool, str]],
) -> list[list[tuple[str, bool, str]]]:
    """Partition run token items into word units split only at word spaces."""
    units: list[list[tuple[str, bool, str]]] = []
    for idx, item in enumerate(run_items):
        tok_text, sp_before, tok_style = item
        if idx == 0 or sp_before:
            units.append([(tok_text, sp_before, tok_style)])
        else:
            units[-1].append((tok_text, sp_before, tok_style))
    # Avoid leaving leading pure-punctuation (e.g. "," from ", a jednakost") isolated.
    if len(units) > 1 and sum(ch.isalnum() for t, _, _ in units[0] for ch in t) == 0:
        units[1] = units[0] + units[1]
        units.pop(0)
    # Avoid leaving trailing pure-punctuation isolated when splitting.
    if len(units) > 1 and sum(ch.isalnum() for t, _, _ in units[-1] for ch in t) == 0:
        units[-2] = units[-2] + units[-1]
        units.pop()
    return units


def _join_word_units(units: Sequence[Sequence[tuple[str, bool, str]]]) -> str:
    parts: list[str] = []
    first = True
    for unit in units:
        for tok_text, sp_before, _ in unit:
            if not first and sp_before:
                parts.append(" ")
            parts.append(tok_text)
            first = False
    return "".join(parts)


class CursiveTextEngine:
    """Stateful per-document cursive text engine plugged into :class:`InkSetter`."""

    def __init__(
        self,
        style: TextStyle,
        *,
        backend: TextBackend | None = None,
        seed: int = 0,
        attempts: int = DEFAULT_ATTEMPTS,
        retry_rounds: int = DEFAULT_RETRY_ROUNDS,
        max_cer: float = DEFAULT_MAX_CER,
        diacritics: str = "overlay",
        adaptive: bool = True,
        use_cache: bool = True,
        cache_dir: Path | None = None,
        batch_size: int | None = None,
        device: str = "auto",
        doc_prefetch: bool = True,
        style_select: bool = True,
        subword_fallback: bool = True,
        target_slant: float | None = None,
        x_height_bounds: tuple[float, float] | None = None,
        second_reader: str = DEFAULT_SECOND_READER,
        second_reader_judge: Any | None = None,
        qwen_judge: Any | None = None,
        vision_max_cer: float = DEFAULT_VISION_MAX_CER,
        qwen_max_cer: float = DEFAULT_QWEN_MAX_CER,
        warn: Callable[[str], None] | None = None,
    ) -> None:
        if second_reader not in SECOND_READER_CHOICES:
            raise ValueError(
                f"second_reader must be one of {SECOND_READER_CHOICES}, got {second_reader!r}"
            )
        self.style = style
        if backend is None:
            ckpt = style.checkpoint if (style.checkpoint and style.checkpoint.is_file()) else None
            backend = ScrawlerBackend(device=device, checkpoint=ckpt)
        self.backend = backend
        self.seed = int(seed)
        self.attempts = max(1, int(attempts))
        self.retry_rounds = max(1, int(retry_rounds))
        self.max_cer = float(max_cer)
        self.diacritics = diacritics
        self.adaptive = bool(adaptive)
        self._device = str(getattr(backend, "device", device))
        if batch_size is None:
            self.batch_size = DEFAULT_MPS_BATCH_SIZE if self._device == "mps" else DEFAULT_BATCH_SIZE
        else:
            self.batch_size = max(1, int(batch_size))
        self.doc_prefetch = bool(doc_prefetch)
        self.style_select = bool(style_select)
        self.subword_fallback = bool(subword_fallback)
        self._target_slant = float(target_slant) if target_slant is not None else None
        self.known_chars = set(backend.known_chars)
        self.model_version = backend_model_version(backend)
        self._style_fp = style_fingerprint(style)
        self._ref_deltas = style.primary_deltas()
        self._ref_text = style.primary_line.text
        self.cache = TextRunCache(root=cache_dir, enabled=use_cache)
        self.second_reader_mode = second_reader
        self.vision_max_cer = float(vision_max_cer)
        self.qwen_max_cer = float(qwen_max_cer)
        self._warn = warn
        self._warned_second_readers: set[str] = set()

        # Second-reader state (lazy subprocess initialization so warm cache hits stay instant).
        self._vision_enabled = False
        self._qwen_enabled = False
        self._vision_failed = False
        self._qwen_failed = False
        self._vision_judge: Any | None = None
        self._qwen_judge: Any | None = None
        self._owns_vision_judge = False
        self._owns_qwen_judge = False
        self._vision_cache_key = ""
        self._qwen_cache_key = ""
        self._accepted_without_sr_ids: set[int] = set()
        self._accepted_without_sr_refs: list[WriteResult] = []
        self._init_second_readers(second_reader_judge=second_reader_judge, qwen_judge=qwen_judge)

        self._second_reader_active = "off"
        self.stats = TextEngineStats(
            style_name=style.name,
            model_version=self.model_version,
            max_cer=self.max_cer,
            second_reader_mode=self.second_reader_mode,
            second_reader_active="off",
        )
        self._refresh_second_reader_active()

        # Style vertical and horizontal calibration (in normalized model units).
        if x_height_bounds is not None:
            lo_xh, hi_xh = float(x_height_bounds[0]), float(x_height_bounds[1])
        else:
            b_bounds = getattr(backend, "x_height_bounds", DEFAULT_X_HEIGHT_BOUNDS)
            lo_xh, hi_xh = float(b_bounds[0]), float(b_bounds[1])
        self._x_height_bounds: tuple[float, float] = (lo_xh, hi_xh)
        self._style_x_height = float(getattr(backend, "default_x_height", DEFAULT_STYLE_X_HEIGHT))
        self._units_per_char = self._initial_units_per_char()
        self._width_ratio = 1.0
        self._occ_counter: dict[str, int] = {}
        self._mem_cache: dict[tuple[str, int, str, int], WriteResult | None] = {}
        self._doc_prefetched: dict[tuple[str, int], WriteResult | None] = {}
        self._prefetched_plans: dict[
            tuple[float, float, float, float, bool, str],
            deque[tuple[list[_Cluster], list[list[_Cluster]], list[list[list[_Cluster]]], list[list[list[int]]]]],
        ] = {}

    def _warn_second_reader_once(self, reader_key: str, msg: str) -> None:
        if reader_key in self._warned_second_readers:
            return
        self._warned_second_readers.add(reader_key)
        if self._warn is not None:
            self._warn(msg)
        else:
            print(f"warning: {msg}", file=sys.stderr)

    def _refresh_second_reader_active(self) -> None:
        active_parts: list[str] = []
        if self._vision_enabled:
            active_parts.append("vision")
        if self._qwen_enabled:
            active_parts.append("qwen")
        self._second_reader_active = "+".join(active_parts) if active_parts else "off"
        if hasattr(self, "stats"):
            self.stats.second_reader_active = self._second_reader_active

    def _disable_second_reader(self, kind: str, msg: str) -> None:
        if kind == "vision":
            self._vision_enabled = False
            self._vision_failed = True
        elif kind == "qwen":
            self._qwen_enabled = False
            self._qwen_failed = True
        if hasattr(self, "stats") and kind not in self.stats.second_reader_disabled:
            self.stats.second_reader_disabled.append(kind)
        self._refresh_second_reader_active()
        self._warn_second_reader_once(kind, msg)

    def _was_skipped_due_to_disabled_reader(self, text: str) -> bool:
        collapsed = " ".join(text.replace("\u00a0", " ").split())
        if len(collapsed) < SECOND_READER_MIN_CHARS:
            return False
        mode = self.second_reader_mode
        if mode == "vision":
            return self._vision_failed and not self._vision_enabled
        if mode == "qwen":
            return self._qwen_failed and not self._qwen_enabled
        if mode == "auto":
            return (self._vision_failed or self._qwen_failed) and not self._vision_enabled and not self._qwen_enabled
        return False

    def _record_accepted_without_second_reader(self, res: WriteResult) -> None:
        rid = id(res)
        if rid not in self._accepted_without_sr_ids:
            self._accepted_without_sr_ids.add(rid)
            self._accepted_without_sr_refs.append(res)
            self.stats.accepted_without_second_reader += 1

    def _init_second_readers(
        self,
        *,
        second_reader_judge: Any | None = None,
        qwen_judge: Any | None = None,
    ) -> None:
        from ..eval.text_judges import (
            QWEN_RASTER_CFG,
            QWEN_RASTER_NAME,
            VISION_RASTER_CFG,
            VISION_RASTER_NAME,
            apple_vision_available,
            qwen_vl_available,
            raster_cfg_fingerprint,
        )

        mode = self.second_reader_mode
        if mode == "off":
            return

        vision_raster_tag = f"{VISION_RASTER_NAME}:{raster_cfg_fingerprint(VISION_RASTER_CFG)}"
        qwen_raster_tag = f"{QWEN_RASTER_NAME}:{raster_cfg_fingerprint(QWEN_RASTER_CFG)}"

        if second_reader_judge is not None or qwen_judge is not None:
            if mode == "qwen":
                j = qwen_judge if qwen_judge is not None else second_reader_judge
                if j is not None:
                    self._qwen_judge = j
                    self._qwen_enabled = True
                    vtag = str(getattr(j, "version_tag", getattr(j, "name", "qwen")))
                    self._qwen_cache_key = f"{vtag}|raster={qwen_raster_tag}"
            elif mode == "vision":
                if second_reader_judge is not None:
                    self._vision_judge = second_reader_judge
                    self._vision_enabled = True
                    vtag = str(getattr(second_reader_judge, "version_tag", getattr(second_reader_judge, "name", "vision")))
                    self._vision_cache_key = f"{vtag}|raster={vision_raster_tag}"
            else:  # auto
                if second_reader_judge is not None:
                    self._vision_judge = second_reader_judge
                    self._vision_enabled = True
                    vtag = str(getattr(second_reader_judge, "version_tag", getattr(second_reader_judge, "name", "vision")))
                    self._vision_cache_key = f"{vtag}|raster={vision_raster_tag}"
                if qwen_judge is not None:
                    self._qwen_judge = qwen_judge
                    self._qwen_enabled = True
                    vtag = str(getattr(qwen_judge, "version_tag", getattr(qwen_judge, "name", "qwen")))
                    self._qwen_cache_key = f"{vtag}|raster={qwen_raster_tag}"
            if mode == "vision" and not self._vision_enabled:
                raise SecondReaderUnavailableError(
                    "Apple Vision second reader requested (--second-reader vision) but no Vision judge was provided"
                )
            if mode == "qwen" and not self._qwen_enabled:
                raise SecondReaderUnavailableError(
                    "Qwen3-VL second reader requested (--second-reader qwen) but no Qwen judge was provided"
                )
            return

        if mode == "auto" and not getattr(self.backend, "supports_second_reader", True):
            return

        want_vision = mode in ("auto", "vision")
        want_qwen = mode in ("auto", "qwen")
        if want_vision and apple_vision_available():
            self._vision_enabled = True
            self._vision_cache_key = f"apple-vision:langs=cs-CZ:corr=1|raster={vision_raster_tag}"
        if want_qwen and qwen_vl_available():
            self._qwen_enabled = True
            self._qwen_cache_key = f"qwen3vl:model=Qwen/Qwen3-VL-2B-Instruct:mode=line|raster={qwen_raster_tag}"

        if mode == "auto" and not self._vision_enabled and not self._qwen_enabled:
            self._warn_second_reader_once(
                "auto",
                "second reader unavailable (neither Apple Vision on macOS nor Qwen3-VL in "
                "$DEEPCURSIVE_DATA/ext/venv-reader found); continuing with Scrawler recognizer only",
            )
        elif mode == "vision" and not self._vision_enabled:
            raise SecondReaderUnavailableError(
                "Apple Vision second reader requested (--second-reader vision) but is unavailable "
                "(requires macOS + pyobjc-framework-Vision); pass --second-reader auto or off to continue without it"
            )
        elif mode == "qwen" and not self._qwen_enabled:
            raise SecondReaderUnavailableError(
                "Qwen3-VL second reader requested (--second-reader qwen) but is unavailable "
                "(install Qwen/Qwen3-VL-2B-Instruct in $DEEPCURSIVE_DATA/ext/venv-reader); "
                "pass --second-reader auto or off to continue without it"
            )

    def _get_vision_judge(self) -> Any | None:
        if not self._vision_enabled:
            return None
        if self._vision_judge is None:
            from ..eval.text_judges import AppleVisionTextJudge

            try:
                self._vision_judge = AppleVisionTextJudge(
                    languages=("cs-CZ",),
                    uses_language_correction=True,
                )
                self._owns_vision_judge = True
            except Exception as exc:  # noqa: BLE001
                self._disable_second_reader(
                    "vision",
                    f"Apple Vision second reader failed to initialize ({exc}); continuing without it",
                )
                return None
        return self._vision_judge

    def _get_qwen_judge(self) -> Any | None:
        if not self._qwen_enabled:
            return None
        if self._qwen_judge is None:
            from ..eval.text_judges import QwenVLTextJudge

            try:
                self._qwen_judge = QwenVLTextJudge(mode="line", local_files_only=True)
                self._owns_qwen_judge = True
            except Exception as exc:  # noqa: BLE001
                self._disable_second_reader(
                    "qwen",
                    f"Qwen3-VL second reader failed to initialize ({exc}); continuing without it",
                )
                return None
        return self._qwen_judge

    def close(self) -> None:
        """Close any subprocess second-reader workers owned by this engine."""
        if self._owns_vision_judge and self._vision_judge is not None:
            if hasattr(self._vision_judge, "close"):
                self._vision_judge.close()
            self._vision_judge = None
            self._owns_vision_judge = False
        if self._owns_qwen_judge and self._qwen_judge is not None:
            if hasattr(self._qwen_judge, "close"):
                self._qwen_judge.close()
            self._qwen_judge = None
            self._owns_qwen_judge = False

    def __enter__(self) -> CursiveTextEngine:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def _select_second_reader_kind(self, text: str) -> str | None:
        """Choose ``'qwen'``, ``'vision'``, or ``None`` for ``text``."""
        collapsed = " ".join(text.replace("\u00a0", " ").split())
        if len(collapsed) < SECOND_READER_MIN_CHARS:
            return None
        mode = self.second_reader_mode
        if mode == "off":
            return None
        if mode == "qwen":
            return "qwen" if self._qwen_enabled else None
        if mode == "vision":
            return "vision" if self._vision_enabled else None
        # mode == "auto"
        if has_croatian_diacritics(text) and self._qwen_enabled:
            return "qwen"
        if self._vision_enabled:
            return "vision"
        if self._qwen_enabled:
            return "qwen"
        return None

    def _check_diacritic_geom_if_needed(self, res: WriteResult, text: str, used_qwen: bool) -> tuple[bool, str]:
        if used_qwen or self.diacritics != "overlay" or not has_croatian_diacritics(text):
            return True, ""
        return check_diacritic_overlay_geometry(
            res.strokes,
            res.deltas,
            res.durations,
            text,
            res.rendered_text,
            known_chars=self.known_chars,
            diacritics_applied=res.diacritics_applied,
        )

    def _evaluate_second_reader_pred(self, kind: str, target_text: str, pred: str) -> tuple[bool, str]:
        from ..eval.text_judges import text_cer

        if kind == "qwen":
            cer = text_cer(target_text, pred, fold_diacritics=False)
            if cer > self.qwen_max_cer:
                return False, "second_reader"
            if has_croatian_diacritics(target_text):
                ok_d, reason_d = check_diacritic_text_alignment(target_text, pred)
                if not ok_d:
                    return False, reason_d
            return True, ""
        # vision: ASCII-folded CER (diacritics checked geometrically when Qwen is not used)
        cer = text_cer(target_text, pred, fold_diacritics=True)
        if cer > self.vision_max_cer:
            return False, "second_reader"
        return True, ""

    def _verify_candidates_batch(
        self,
        items: Sequence[tuple[str, WriteResult | None]],
    ) -> list[tuple[bool, str]]:
        """Run primary Scrawler + case/geometry + batched second-reader verification."""
        from ..eval.text_judges import QWEN_RASTER_CFG, VISION_RASTER_CFG
        from ..raster import rasterize

        outcomes: list[tuple[bool, str]] = [(False, "error")] * len(items)
        need_vision: list[tuple[int, str, WriteResult]] = []
        need_qwen: list[tuple[int, str, WriteResult]] = []
        pending_second: list[tuple[int, str, WriteResult, str, str]] = []

        for idx, (text, res) in enumerate(items):
            if res is None:
                outcomes[idx] = (False, "error")
                continue
            ok, reason = check_write_result(
                res,
                text,
                known_chars=self.known_chars,
                diacritics=self.diacritics,
                max_cer=self.max_cer,
                style_x_height=self._style_x_height,
                backend=self.backend,
            )
            if not ok:
                outcomes[idx] = (False, reason)
                continue

            kind = self._select_second_reader_kind(text)
            if kind is None:
                ok_d, reason_d = self._check_diacritic_geom_if_needed(res, text, used_qwen=False)
                if ok_d and self._was_skipped_due_to_disabled_reader(text):
                    self._record_accepted_without_second_reader(res)
                outcomes[idx] = (ok_d, reason_d)
                continue

            rkey = self._qwen_cache_key if kind == "qwen" else self._vision_cache_key
            reads = getattr(res, "second_reader_reads", None)
            if isinstance(reads, dict) and rkey in reads:
                self.stats.second_reader_checked += 1
                self.stats.second_reader_cache_hits += 1
                ok_sr, reason_sr = self._evaluate_second_reader_pred(kind, text, reads[rkey])
                if not ok_sr:
                    self.stats.second_reader_rejected += 1
                    outcomes[idx] = (False, reason_sr)
                else:
                    ok_d, reason_d = self._check_diacritic_geom_if_needed(res, text, used_qwen=(kind == "qwen"))
                    outcomes[idx] = (ok_d, reason_d)
            else:
                pending_second.append((idx, text, res, kind, rkey))
                if kind == "qwen":
                    need_qwen.append((idx, text, res))
                else:
                    need_vision.append((idx, text, res))

        pred_by_idx: dict[int, str | None] = {}
        if need_vision:
            judge = self._get_vision_judge()
            if judge is not None:
                imgs = [rasterize(res.strokes, **VISION_RASTER_CFG) for _, _, res in need_vision]
                try:
                    preds = list(judge.read(imgs))
                    if len(preds) != len(imgs):
                        raise RuntimeError(
                            f"Apple Vision second reader returned {len(preds)} predictions for {len(imgs)} images"
                        )
                    for (idx, _, res), p in zip(need_vision, preds, strict=True):
                        res.second_reader_reads[self._vision_cache_key] = p
                        pred_by_idx[idx] = p
                except Exception as exc:  # noqa: BLE001
                    self._disable_second_reader(
                        "vision",
                        f"Apple Vision second reader failed ({exc}); continuing without it",
                    )
        if need_qwen:
            judge = self._get_qwen_judge()
            if judge is not None:
                imgs = [rasterize(res.strokes, **QWEN_RASTER_CFG) for _, _, res in need_qwen]
                try:
                    preds = list(judge.read(imgs))
                    if len(preds) != len(imgs):
                        raise RuntimeError(
                            f"Qwen3-VL second reader returned {len(preds)} predictions for {len(imgs)} images"
                        )
                    for (idx, _, res), p in zip(need_qwen, preds, strict=True):
                        res.second_reader_reads[self._qwen_cache_key] = p
                        pred_by_idx[idx] = p
                except Exception as exc:  # noqa: BLE001
                    self._disable_second_reader(
                        "qwen",
                        f"Qwen3-VL second reader failed ({exc}); continuing without it",
                    )

        for idx, text, res, kind, _ in pending_second:
            pred = pred_by_idx.get(idx)
            if pred is None:
                # Reader became unavailable at runtime: fall back cleanly to geometry check,
                # and record accepted segments so reports and --strict catch unverified acceptance.
                ok_d, reason_d = self._check_diacritic_geom_if_needed(res, text, used_qwen=False)
                if ok_d:
                    self._record_accepted_without_second_reader(res)
                outcomes[idx] = (ok_d, reason_d)
                continue
            self.stats.second_reader_checked += 1
            ok_sr, reason_sr = self._evaluate_second_reader_pred(kind, text, pred)
            if not ok_sr:
                self.stats.second_reader_rejected += 1
                outcomes[idx] = (False, reason_sr)
            else:
                ok_d, reason_d = self._check_diacritic_geom_if_needed(res, text, used_qwen=(kind == "qwen"))
                outcomes[idx] = (ok_d, reason_d)

        return outcomes

    def _verify_result(self, res: WriteResult | None, text: str) -> tuple[bool, str]:
        return self._verify_candidates_batch([(text, res)])[0]

    def _initial_units_per_char(self) -> float:
        backend_upc = getattr(self.backend, "default_units_per_char", None)
        if backend_upc is not None:
            return float(backend_upc)
        ref_txt = self.style.primary_line.text.strip()
        if ref_txt:
            x0, y0, x1, y1 = self.style.primary_line.computed_bbox()
            h = max(y1 - y0, 1e-3)
            w = max(x1 - x0, 1e-3)
            # Scrawler produces slightly wider output than compact cursive refs (~1.15x).
            return float(np.clip((w / h) / len(ref_txt) * 1.15, 0.28, 0.48))
        return 0.34

    def _unit_to_pt(self, size: float) -> float:
        return (TARGET_X_HEIGHT_EM * size) / max(self._style_x_height, 0.14)

    def _plan_points(self, text: str) -> int | None:
        if hasattr(self.backend, "plan_durations"):
            model_text, _ = (
                (text, []) if self.diacritics == "drop" else fold_croatian(text, known_chars=self.known_chars)
            )
            try:
                _, durs = self.backend.plan_durations(model_text, self._ref_deltas, self._ref_text)
                return sum(durs)
            except Exception:  # noqa: BLE001
                return None
        return None

    def estimate_width(self, text: str, size: float) -> float:
        """Estimate rendered width in points of a prose string at ``size``."""
        scale = self._unit_to_pt(size)
        if hasattr(self.backend, "estimate_model_width"):
            return float(self.backend.estimate_model_width(text)) * scale * self._width_ratio  # type: ignore[attr-defined]
        pts = self._plan_points(text)
        if pts is not None and pts > 0:
            # Empirically calibrated on Scrawler bilingual (~0.0205 model units per point).
            return pts * 0.0205 * scale * self._width_ratio
        return len(text) * self._units_per_char * scale * self._width_ratio

    def _next_seed(self, text: str) -> int:
        occ = self._occ_counter.get(text, 0)
        self._occ_counter[text] = occ + 1
        return _run_seed(self.seed, text, occ)

    def _cache_params(self, *, gen_path: str, retry_rounds: int | None = None) -> dict[str, object]:
        return {
            "attempts": self.attempts,
            "retry_rounds": self.retry_rounds if retry_rounds is None else int(retry_rounds),
            "adaptive": self.adaptive,
            "max_cer": self.max_cer,
            "diacritics": self.diacritics,
            "diacritics_version": DIACRITICS_CODE_VERSION,
            "case_rules": "ambig_geom_v2",
            "second_reader": {
                "mode": self.second_reader_mode,
                "vision": self._vision_cache_key if self._vision_enabled else None,
                "qwen": self._qwen_cache_key if self._qwen_enabled else None,
                "vision_max_cer": round(self.vision_max_cer, 4),
                "qwen_max_cer": round(self.qwen_max_cer, 4),
            },
            "gen_path": gen_path,
            "device": self._device,
            "style_select": self.style_select,
            "target_slant": round(self._target_slant, 2) if (self.style_select and self._target_slant is not None) else None,
        }

    def _apply_overlay(self, text: str, raw: RawGeneration, seed: int) -> WriteResult:
        strokes = deltas_to_strokes(raw.deltas)
        if self.diacritics == "drop":
            model_text, specs = text, []
        else:
            model_text, specs = fold_croatian(text, known_chars=self.known_chars)
        applied = 0
        if self.diacritics == "overlay" and specs:
            kept_map: dict[int, int] = {}
            out_i = 0
            for in_i, ch in enumerate(model_text):
                if out_i < len(raw.rendered_text) and raw.rendered_text[out_i] == ch:
                    kept_map[in_i] = out_i
                    out_i += 1
            remapped = [
                type(s)(
                    char_index=kept_map[s.char_index],
                    original_char=s.original_char,
                    base_char=s.base_char,
                    kind=s.kind,
                    is_upper=s.is_upper,
                )
                for s in specs
                if s.char_index in kept_map
            ]
            strokes = apply_diacritic_overlay(
                strokes,
                raw.deltas,
                raw.durations,
                remapped,
                writer_marks=self.style.diacritic_marks or None,
                seed=seed,
            )
            applied = len(remapped)
        return WriteResult(
            strokes=strokes,
            deltas=raw.deltas,
            text=text,
            rendered_text=raw.rendered_text,
            durations=raw.durations,
            cer=raw.cer,
            cos=raw.cos,
            attempt_cers=raw.attempt_cers,
            attempt_cos=raw.attempt_cos,
            diacritics_applied=applied,
            recognized_text=raw.recognized_text,
        )

    def _build_retry_schedule(
        self,
        rounds: int,
        *,
        max_attempts: int | None = None,
    ) -> list[tuple[int, int]]:
        """Build ``[(attempts_in_call, seed_offset), ...]`` using small mini-batches with early exit."""
        rounds = max(1, int(rounds))
        total = max(1, int(max_attempts)) if max_attempts is not None else max(1, self.attempts * rounds)
        if not self.adaptive:
            return [(self.attempts, r * _RETRY_SEED_OFFSET) for r in range(rounds)]
        step = max(1, min(DEFAULT_MINI_BATCH, self.attempts))
        schedule: list[tuple[int, int]] = []
        done = 0
        idx = 0
        while done < total:
            cur = min(step, total - done)
            schedule.append((cur, idx * _RETRY_SEED_OFFSET))
            done += cur
            idx += 1
        return schedule

    def _generate_many(
        self,
        requests: Sequence[tuple[str, int]],
        *,
        retry_rounds: int | None = None,
        max_attempts: int | None = None,
    ) -> dict[tuple[str, int], WriteResult | None]:
        """Resolve a batch of ``(text, seed)`` requests using cache + batched backend."""
        rounds = self.retry_rounds if retry_rounds is None else max(1, int(retry_rounds))
        eff_max_att = max(1, int(max_attempts)) if max_attempts is not None else max(1, self.attempts * rounds)
        unique_reqs: list[tuple[str, int]] = []
        seen_req: set[tuple[str, int]] = set()
        for req in requests:
            if req not in seen_req:
                seen_req.add(req)
                unique_reqs.append(req)
        if not unique_reqs:
            return {}

        can_batch = hasattr(self.backend, "generate_batch") and self.batch_size > 1
        lookup_path = "batch" if (can_batch and len(unique_reqs) > 1) else "single"
        lookup_params = self._cache_params(gen_path=lookup_path, retry_rounds=eff_max_att)

        out: dict[tuple[str, int], WriteResult | None] = {}
        missing: list[tuple[str, int, str]] = []  # (text, seed, cache_key)

        for req in unique_reqs:
            text, seed = req
            mkey = (text, seed, lookup_path, eff_max_att)
            if mkey in self._mem_cache:
                out[req] = self._mem_cache[mkey]
                continue
            key = self.cache.make_key(
                text=text,
                style_fp=self._style_fp,
                seed=seed,
                params=lookup_params,
                model_version=self.model_version,
            )
            cached = self.cache.get(key)
            if cached is not None:
                self.stats.cache_hits += 1
                self._mem_cache[mkey] = cached
                out[req] = cached
            else:
                missing.append((text, seed, key))

        if not missing:
            return out

        # If batch lookup left only 1 missing item, execution will take the "single" path:
        # check the "single" cache entry too and store under "single" so cache keys always
        # match the actual generation path.
        exec_path = "batch" if (can_batch and len(missing) > 1) else "single"
        if exec_path != lookup_path:
            exec_params = self._cache_params(gen_path=exec_path, retry_rounds=eff_max_att)
            still_missing: list[tuple[str, int, str]] = []
            for text, seed, _ in missing:
                mkey = (text, seed, exec_path, eff_max_att)
                if mkey in self._mem_cache:
                    out[(text, seed)] = self._mem_cache[mkey]
                    continue
                ekey = self.cache.make_key(
                    text=text,
                    style_fp=self._style_fp,
                    seed=seed,
                    params=exec_params,
                    model_version=self.model_version,
                )
                cached = self.cache.get(ekey)
                if cached is not None:
                    self.stats.cache_hits += 1
                    self._mem_cache[mkey] = cached
                    out[(text, seed)] = cached
                else:
                    still_missing.append((text, seed, ekey))
            missing = still_missing
            if not missing:
                return out

        self.stats.cache_misses += len(missing)
        schedule = self._build_retry_schedule(rounds, max_attempts=eff_max_att)
        active: list[tuple[str, int, str]] = list(missing)
        best: dict[tuple[str, int], tuple[WriteResult | None, str]] = {}
        best_passing: dict[tuple[str, int], tuple[WriteResult, str, float]] = {}
        style_retried: set[tuple[str, int]] = set()
        eff_slant = self._target_slant if self.style_select else None

        def _commit_item(text: str, seed: int, key: str, chosen: WriteResult | None, upath: str) -> None:
            store_path = exec_path if upath == exec_path else upath
            store_key = (
                key
                if store_path == exec_path
                else self.cache.make_key(
                    text=text,
                    style_fp=self._style_fp,
                    seed=seed,
                    params=self._cache_params(gen_path=store_path, retry_rounds=eff_max_att),
                    model_version=self.model_version,
                )
            )
            if chosen is not None and id(chosen) not in self._accepted_without_sr_ids:
                self.cache.put(store_key, chosen)
            self._mem_cache[(text, seed, store_path, eff_max_att)] = chosen
            self._mem_cache[(text, seed, lookup_path, eff_max_att)] = chosen
            out[(text, seed)] = chosen

        for step_idx, (r_att, s_off) in enumerate(schedule):
            if not active:
                break
            has_more_steps = step_idx + 1 < len(schedule)
            round_reqs = [(t, (s + s_off) & 0x7FFFFFFF) for t, s, _ in active]
            round_results, used_paths = self._run_backend_batch(round_reqs, attempts=r_att)
            round_checks = self._verify_candidates_batch(
                [(text, res) for (text, _, _), res in zip(active, round_results)]
            )
            next_active: list[tuple[str, int, str]] = []
            for (text, seed, key), res, upath, (ok, _) in zip(active, round_results, used_paths, round_checks):
                req = (text, seed)
                if ok and res is not None:
                    sc = _style_score(
                        float(res.cos) if res.cos is not None else 0.0,
                        res.deltas,
                        eff_slant,
                        is_exact=(res.cer is not None and float(res.cer) == 0.0),
                    )
                    prev_pass = best_passing.get(req)
                    if prev_pass is None or sc > prev_pass[2]:
                        best_passing[req] = (res, upath, sc)
                    cur_best_res, cur_best_path, _ = best_passing[req]
                    # If first-round passing candidate has very low style similarity, allow one
                    # extra mini-batch to seek a closer style match without losing model coverage.
                    needs_style_upgrade = (
                        self.style_select
                        and has_more_steps
                        and eff_max_att >= 4
                        and req not in style_retried
                        and cur_best_res.cos is not None
                        and float(cur_best_res.cos) < MIN_STYLE_COS
                    )
                    if needs_style_upgrade:
                        style_retried.add(req)
                        next_active.append((text, seed, key))
                    else:
                        _commit_item(text, seed, key, cur_best_res, cur_best_path)
                elif req in best_passing:
                    # Style-upgrade retry failed verification -> commit our already-passing candidate.
                    cur_best_res, cur_best_path, _ = best_passing[req]
                    _commit_item(text, seed, key, cur_best_res, cur_best_path)
                else:
                    prev_res, _ = best.get(req, (None, exec_path))
                    if res is not None:
                        if prev_res is None:
                            best[req] = (res, upath)
                        else:
                            c_prev = prev_res.cer if prev_res.cer is not None else math.inf
                            c_cur = res.cer if res.cer is not None else math.inf
                            if c_cur < c_prev:
                                best[req] = (res, upath)
                    next_active.append((text, seed, key))
            active = next_active

        for text, seed, key in active:
            req = (text, seed)
            if req in best_passing:
                chosen, upath, _ = best_passing[req]
            else:
                chosen, upath = best.get(req, (None, exec_path))
            _commit_item(text, seed, key, chosen, upath)

        return out

    def _run_backend_batch(
        self,
        items: Sequence[tuple[str, int]],
        *,
        attempts: int,
    ) -> tuple[list[WriteResult | None], list[str]]:
        """Call ``backend.generate_batch`` (length-bucketed by planned points) or ``write_line``."""
        if not items:
            return [], []

        eff_slant = self._target_slant if self.style_select else None
        if hasattr(self.backend, "generate_batch") and self.batch_size > 1 and len(items) > 1:
            folded_items: list[tuple[int, str, str, int, int]] = []
            for idx, (text, seed) in enumerate(items):
                m_txt, _ = (
                    (text, []) if self.diacritics == "drop" else fold_croatian(text, known_chars=self.known_chars)
                )
                est_pts = self._plan_points(text)
                sort_len = est_pts if est_pts is not None else len(m_txt) * 16
                folded_items.append((idx, text, m_txt, seed, sort_len))
            # Sort by planned point count to minimize padding waste inside each batch.
            order = sorted(folded_items, key=lambda row: (row[4], row[0]))
            results: list[WriteResult | None] = [None] * len(items)
            paths: list[str] = ["single"] * len(items)
            # Keep total samples per denoiser pass (items * attempts) within self.batch_size.
            items_per_chunk = max(1, self.batch_size // max(1, int(attempts)))
            for start in range(0, len(order), items_per_chunk):
                chunk = order[start : start + items_per_chunk]
                if len(chunk) == 1:
                    row = chunk[0]
                    results[row[0]] = self._run_single(row[1], row[3], attempts=attempts)
                    paths[row[0]] = "single"
                    continue
                try:
                    gb_kwargs: dict[str, object] = {
                        "ref_text": self._ref_text,
                        "attempts": attempts,
                    }
                    if eff_slant is not None and isinstance(self.backend, ScrawlerBackend):
                        gb_kwargs["target_slant"] = eff_slant
                    raws = self.backend.generate_batch(
                        [(row[2], row[3]) for row in chunk],
                        self._ref_deltas,
                        **gb_kwargs,  # type: ignore[arg-type]
                    )
                    for row, raw in zip(chunk, raws):
                        results[row[0]] = self._apply_overlay(row[1], raw, row[3])
                        paths[row[0]] = "batch"
                except Exception:  # noqa: BLE001 - isolate individual failing item
                    for row in chunk:
                        results[row[0]] = self._run_single(row[1], row[3], attempts=attempts)
                        paths[row[0]] = "single"
            return results, paths

        return (
            [self._run_single(text, seed, attempts=attempts) for text, seed in items],
            ["single"] * len(items),
        )

    def _run_single(self, text: str, seed: int, *, attempts: int) -> WriteResult | None:
        try:
            res = write_line(
                text,
                self.style,
                backend=self.backend,
                attempts=attempts,
                seed=seed,
                diacritics=self.diacritics,
                target_slant=self._target_slant if self.style_select else None,
                return_result=True,
            )
            assert isinstance(res, WriteResult)
            return res
        except Exception:  # noqa: BLE001
            return None

    # -- tokenization ------------------------------------------------------

    def _tokenize(
        self,
        inlines: list[Inline],
        setter: InkSetter,
        size: float,
        *,
        caps: bool = False,
        max_width: float | None = None,
    ) -> list[_Cluster]:
        from ..layout import BREAK_INLINE_MATH, InkBox, _math_pieces

        clusters: list[_Cluster] = []
        pending_tokens: list[_ProseToken | _FixedToken] = []
        pending_notes: list[Footnote] = []
        pending_space = False
        pending_glue: float | None = None

        def flush() -> None:
            nonlocal pending_tokens, pending_space, pending_notes, pending_glue
            if pending_tokens:
                clusters.append(
                    _Cluster(
                        tokens=pending_tokens,
                        space_before=pending_space,
                        footnotes=tuple(pending_notes),
                        glue=pending_glue,
                    )
                )
            pending_tokens = []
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
                            pending_tokens.append(_FixedToken(setter.formula(piece, size, inline=True), ""))
                        space = False
                        continue
                pending_tokens.append(_FixedToken(box, ""))
                space = False
                continue

            if isinstance(item, Footnote):
                mark = setter.word(str(item.number), 0.62 * size)
                self.stats.non_prose_glyphs += 1
                raised = InkBox(
                    [s + np.array([0.0, -0.42 * size], dtype=np.float32) for s in mark.strokes],
                    mark.width,
                    mark.ascent + 0.42 * size,
                    0.0,
                )
                pending_tokens.append(_FixedToken(raised, ""))
                pending_notes.append(item)
                space = False
                continue

            if isinstance(item, LineBreak):
                flush()
                clusters.append(_Cluster([], False, newline=True))
                space = True
                continue

            if isinstance(item, Space):
                flush()
                width = max(0.0, item.em * size - setter.opt.word_gap * size)
                clusters.append(_Cluster([_FixedToken(InkBox([], width, 0.0, 0.0), "")], True))
                space = True
                continue

            assert isinstance(item, Text)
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
                ok, reason = is_model_token(token, self.known_chars, diacritics=self.diacritics)
                if ok:
                    pending_tokens.append(_ProseToken(token.replace("\u00a0", " "), style, is_punct=False))
                elif reason == "symbols" and all(
                    is_model_char(ch, self.known_chars, diacritics=self.diacritics) for ch in token
                ):
                    # Keep model-supported punctuation attachable to adjacent prose runs.
                    pending_tokens.append(_ProseToken(token.replace("\u00a0", " "), style, is_punct=True))
                else:
                    if reason == "unknown_chars":
                        self.stats.fallback_unknown_chars += 1
                    else:
                        self.stats.fallback_symbols += 1
                    self.stats.fallback_chars += _nonspace_len(token)
                    pending_tokens.append(_FixedToken(setter.word(token, size, style), style.replace("b", "")))
                space = False

        flush()
        if clusters:
            clusters[0].space_before = False
        return clusters

    def _cluster_est_width(self, cluster: _Cluster, size: float, letter_gap: float) -> float:
        if not cluster.tokens:
            return 0.0
        total = 0.0
        for idx, tok in enumerate(cluster.tokens):
            if idx:
                total += letter_gap
            if isinstance(tok, _FixedToken):
                total += tok.box.width
            else:
                total += self.estimate_width(tok.text, size)
        return total

    def _line_est_width(
        self,
        line_clusters: list[_Cluster],
        size: float,
        space: float,
        letter_gap: float,
    ) -> float:
        """Estimate total width (pt) of ``line_clusters`` as merged prose runs + fixed boxes."""
        grouped = self._split_runs_on_line(line_clusters)
        total = 0.0
        for idx, (kind, payload, sb, glue, _) in enumerate(grouped):
            if idx:
                if glue is not None:
                    total += glue
                elif sb:
                    total += space
                else:
                    total += letter_gap
            if kind == "fixed":
                ftok = payload
                assert isinstance(ftok, _FixedToken)
                total += ftok.box.width
            else:
                run_text = payload[0]  # type: ignore[index]
                total += self.estimate_width(run_text, size)
        return total

    def _split_runs_on_line(
        self,
        line_clusters: list[_Cluster],
    ) -> list[tuple[str, object, bool, float | None, tuple[Footnote, ...]]]:
        """Group consecutive prose tokens (and attachable punctuation) on one line into runs.

        Returns a list of items, each ``(kind, payload, space_before, glue, footnotes)``:
        - ``kind == "prose"``: ``payload`` is ``(run_text, style, run_items)``
          where ``run_items`` is ``list[(tok_text, space_before_in_run, tok_style)]``
        - ``kind == "fixed"``: ``payload`` is ``_FixedToken``
        """
        flat: list[tuple[_ProseToken | _FixedToken, bool, float | None, tuple[Footnote, ...]]] = []
        for ci, cluster in enumerate(line_clusters):
            for ti, tok in enumerate(cluster.tokens):
                sb = (cluster.space_before if ci > 0 else False) if ti == 0 else False
                glue = cluster.glue if (ti == 0 and ci > 0) else None
                fns = cluster.footnotes if ti == len(cluster.tokens) - 1 else ()
                flat.append((tok, sb, glue, fns))

        grouped: list[tuple[str, object, bool, float | None, tuple[Footnote, ...]]] = []
        i = 0
        while i < len(flat):
            tok, sb, glue, fns = flat[i]
            if isinstance(tok, _FixedToken):
                grouped.append(("fixed", tok, sb, glue, fns))
                i += 1
                continue

            # Start a prose run; merge subsequent prose tokens (and adjacent punctuation)
            # when style is compatible and within point/char budget.
            run_style = tok.style
            run_all_punct = tok.is_punct
            run_items: list[tuple[str, bool, str]] = [(tok.text, False, tok.style)]
            run_text = tok.text
            run_sb = sb
            run_glue = glue
            run_fns = list(fns)
            j = i + 1
            while j < len(flat):
                ntok, nsb, nglue, nfns = flat[j]
                if not isinstance(ntok, _ProseToken) or nglue is not None:
                    break
                same_style = ntok.style == run_style
                punct_attach = (ntok.is_punct and not nsb) or (run_all_punct and not ntok.is_punct)
                if not (same_style or punct_attach):
                    break
                # Non-punct tokens without a space only merge with punctuation (or same style).
                if not nsb and not (ntok.is_punct or run_all_punct):
                    break
                sep = " " if nsb else ""
                cand_text = run_text + sep + ntok.text
                if len(cand_text) > SAFE_MAX_RUN_CHARS:
                    break
                pts = self._plan_points(cand_text)
                if pts is not None and pts > SAFE_MAX_POINTS:
                    break
                run_text = cand_text
                run_items.append((ntok.text, nsb, ntok.style))
                if run_all_punct and not ntok.is_punct:
                    run_style = ntok.style
                    run_all_punct = False
                run_fns.extend(nfns)
                j += 1

            grouped.append(("prose", (run_text, run_style, run_items), run_sb, run_glue, tuple(run_fns)))
            i = j

        return grouped

    def _emit_glyphs_items(
        self,
        items: Sequence[tuple[str, bool, str]],
        *,
        setter: InkSetter,
        size: float,
        first_sb: bool,
        first_glue: float | None,
        fns: tuple[Footnote, ...],
        words_out: list[_Word],
    ) -> None:
        from ..layout import _Word

        for wi, (wtxt, wsp, wstyle) in enumerate(items):
            wbox = setter.word(wtxt, size, wstyle)
            u_style = wstyle.replace("b", "")
            wparts = ((0.0, wbox.width, u_style),) if u_style else ()
            wfns = fns if wi == len(items) - 1 else ()
            words_out.append(
                _Word(
                    wbox,
                    first_sb if wi == 0 else wsp,
                    wparts,
                    wfns,
                    glue=first_glue if wi == 0 else None,
                )
            )

    def _record_fallback_reason(
        self,
        pending: dict[str, object],
        reason: str,
        text: str,
        res: WriteResult | None,
    ) -> None:
        if reason == "cer":
            pending["fallback_cer"] = int(pending["fallback_cer"]) + 1
        elif reason in (
            "content_mismatch",
            "digits_punct",
            "case_geometry",
            "diacritic_geometry",
            "diacritic_mismatch",
            "second_reader",
        ):
            pending["fallback_content"] = int(pending["fallback_content"]) + 1
        elif reason == "word_count":
            pending["fallback_word_count"] = int(pending["fallback_word_count"]) + 1
        else:
            pending["fallback_error"] = int(pending["fallback_error"]) + 1
        pending["fallback_chars"] = int(pending["fallback_chars"]) + _nonspace_len(text)
        pending["rejections"].append(  # type: ignore[union-attr]
            (reason, text, res.cer if res is not None else None, res.recognized_text if res is not None else None)
        )

    def _try_subword_fallback(
        self,
        word_text: str,
        *,
        parent_seed: int,
        run_style: str,
        options: LayoutOptions,
        size: float,
    ) -> tuple[InkBox, list[float], list[float]] | None:
        """Attempt to render a failed single word by splitting into 3-5 letter syllable chunks.

        Returns ``(stitched_box, chunk_cers, chunk_xhs)`` only if every chunk passes
        strict verification; otherwise returns ``None`` so the whole word falls back to glyphs.
        """
        if not self.subword_fallback:
            return None
        chunks = split_word_chunks(word_text)
        if len(chunks) < 2:
            return None
        if any(sum(ch.isalnum() for ch in c) < MIN_MODEL_RUN_ALNUM for c in chunks):
            return None

        reqs = [
            (c, _run_seed(parent_seed, f"subword:{idx}:{c}", 0))
            for idx, c in enumerate(chunks)
        ]
        fetched: dict[tuple[str, int], WriteResult | None] = {}
        missing_reqs: list[tuple[str, int]] = []
        for req in reqs:
            if req in self._doc_prefetched:
                fetched[req] = self._doc_prefetched[req]
            else:
                missing_reqs.append(req)
        if missing_reqs:
            fetched.update(self._generate_many(missing_reqs, max_attempts=SUBWORD_MAX_ATTEMPTS))

        chunk_results: list[WriteResult] = []
        chunk_cers: list[float] = []
        chunk_xhs: list[float] = []
        for req in reqs:
            res = fetched.get(req)
            if res is None:
                return None
            ok, _ = self._verify_result(res, req[0])
            if not ok:
                return None
            chunk_results.append(res)
            if res.cer is not None:
                chunk_cers.append(float(res.cer))
            _, mxh = _estimate_baseline_and_xheight(res, self._style_x_height)
            if mxh is not None:
                chunk_xhs.append(mxh)

        box = stitch_subword_results(
            chunk_results,
            size,
            options,
            style_x_height=self._style_x_height,
            text_style=run_style,
        )
        return box, chunk_cers, chunk_xhs

    def _resolve_split_nodes(
        self,
        initial_nodes: list[dict[str, object]],
        *,
        update_doc_prefetch: bool = False,
    ) -> list[dict[str, object]]:
        """Breadth-first binary word splitting shared by ``prefetch_document`` and ``_resolve_split_run``.

        Each node carries ``units``, ``depth``, ``path``, and ``parent_seed``.
        Returns leaf nodes in original left-to-right order, each tagged with
        ``done`` in ``{"model", "glyphs_symbol", "glyphs_fail"}``.
        """
        nodes: list[dict[str, object]] = list(initial_nodes)
        while True:
            reqs_multi: list[tuple[str, int]] = []
            reqs_single: list[tuple[str, int]] = []
            for node in nodes:
                if "done" in node:
                    continue
                sub_units: list[list[tuple[str, bool, str]]] = node["units"]  # type: ignore[assignment]
                sub_text = _join_word_units(sub_units)
                parent_seed = int(node["parent_seed"])  # type: ignore[arg-type]
                sub_seed = _run_seed(parent_seed, f"split:{node['depth']}:{node['path']}:{sub_text}", 0)
                node["text"] = sub_text
                node["seed"] = sub_seed
                if sum(ch.isalnum() for ch in sub_text) < MIN_MODEL_RUN_ALNUM:
                    node["done"] = "glyphs_symbol"
                    continue
                if len(sub_units) == 1:
                    reqs_single.append((sub_text, sub_seed))
                else:
                    reqs_multi.append((sub_text, sub_seed))

            if not reqs_multi and not reqs_single:
                break

            fetched: dict[tuple[str, int], WriteResult | None] = {}
            miss_multi = [r for r in reqs_multi if r not in self._doc_prefetched]
            miss_single = [r for r in reqs_single if r not in self._doc_prefetched]
            for r in reqs_multi + reqs_single:
                if r in self._doc_prefetched:
                    fetched[r] = self._doc_prefetched[r]
            if miss_multi:
                gen_multi = self._generate_many(miss_multi, max_attempts=SPLIT_MULTI_MAX_ATTEMPTS)
                fetched.update(gen_multi)
                if update_doc_prefetch:
                    self._doc_prefetched.update(gen_multi)
            if miss_single:
                gen_single = self._generate_many(miss_single, max_attempts=SPLIT_SINGLE_MAX_ATTEMPTS)
                fetched.update(gen_single)
                if update_doc_prefetch:
                    self._doc_prefetched.update(gen_single)

            pending_indices: list[int] = []
            pending_pairs: list[tuple[str, WriteResult | None]] = []
            for idx, node in enumerate(nodes):
                if "done" in node:
                    continue
                sub_text = str(node["text"])
                sub_seed = int(node["seed"])  # type: ignore[arg-type]
                pending_indices.append(idx)
                pending_pairs.append((sub_text, fetched.get((sub_text, sub_seed))))
            check_map = {
                idx: outcome
                for idx, outcome in zip(pending_indices, self._verify_candidates_batch(pending_pairs))
            }

            new_nodes: list[dict[str, object]] = []
            for idx, node in enumerate(nodes):
                if "done" in node:
                    new_nodes.append(node)
                    continue
                sub_text = str(node["text"])
                sub_seed = int(node["seed"])  # type: ignore[arg-type]
                sub_units = node["units"]  # type: ignore[assignment]
                res = fetched.get((sub_text, sub_seed))
                ok, reason = check_map[idx]

                if ok and res is not None:
                    node["done"] = "model"
                    node["res"] = res
                    new_nodes.append(node)
                elif len(sub_units) > 1:
                    mid = len(sub_units) // 2
                    d = int(node["depth"]) + 1  # type: ignore[arg-type]
                    p = str(node["path"])
                    ps = node["parent_seed"]
                    new_nodes.append({"units": sub_units[:mid], "depth": d, "path": p + "L", "parent_seed": ps})
                    new_nodes.append({"units": sub_units[mid:], "depth": d, "path": p + "R", "parent_seed": ps})
                else:
                    node["done"] = "glyphs_fail"
                    node["reason"] = reason
                    node["res"] = res
                    new_nodes.append(node)
            nodes = new_nodes
        return nodes

    def _resolve_split_run(
        self,
        units: list[list[tuple[str, bool, str]]],
        *,
        parent_seed: int,
        run_style: str,
        first_sb: bool,
        first_glue: float | None,
        fns: tuple[Footnote, ...],
        setter: InkSetter,
        options: LayoutOptions,
        size: float,
        pending: dict[str, object],
        words_out: list[_Word],
    ) -> tuple[float, float, list[float]]:
        """Binary-split a failed multi-word run by words; only failing single words go to glyphs."""
        from ..layout import _Word

        mid = len(units) // 2
        nodes = self._resolve_split_nodes(
            [
                {"units": units[:mid], "depth": 1, "path": "L", "parent_seed": parent_seed},
                {"units": units[mid:], "depth": 1, "path": "R", "parent_seed": parent_seed},
            ],
            update_doc_prefetch=False,
        )

        actual_w = 0.0
        est_w = 0.0
        measured_xhs: list[float] = []
        for nidx, node in enumerate(nodes):
            is_first = nidx == 0
            is_last = nidx == len(nodes) - 1
            nfns = fns if is_last else ()
            nsb = first_sb if is_first else True
            nglue = first_glue if is_first else None
            sub_units = node["units"]  # type: ignore[assignment]
            flat_items = [item for unit in sub_units for item in unit]
            sub_text = str(node.get("text", _join_word_units(sub_units)))
            status = str(node["done"])

            if status == "model":
                res = node["res"]
                assert isinstance(res, WriteResult)
                ew = self.estimate_width(sub_text, size)
                _, mxh = _estimate_baseline_and_xheight(res, self._style_x_height)
                if mxh is not None:
                    measured_xhs.append(mxh)
                box = _probe_tag(write_result_to_inkbox(
                    res,
                    size,
                    options,
                    style_x_height=self._style_x_height,
                    text_style=run_style,
                ), sub_text)
                pending["split_model_runs"] = int(pending["split_model_runs"]) + 1
                pending["model_words"] = int(pending["model_words"]) + len(sub_units)
                pending["model_chars"] = int(pending["model_chars"]) + _nonspace_len(sub_text)
                if res.cer is not None:
                    pending["cers"].append(float(res.cer))  # type: ignore[union-attr]
                actual_w += box.width
                est_w += ew
                u_style = run_style.replace("b", "")
                parts = ((0.0, box.width, u_style),) if u_style else ()
                words_out.append(_Word(box, nsb, parts, nfns, glue=nglue))
            elif status == "glyphs_symbol":
                pending["fallback_symbols"] = int(pending.get("fallback_symbols", 0)) + 1
                pending["fallback_chars"] = int(pending["fallback_chars"]) + _nonspace_len(sub_text)
                self._emit_glyphs_items(
                    flat_items,
                    setter=setter,
                    size=size,
                    first_sb=nsb,
                    first_glue=nglue,
                    fns=nfns,
                    words_out=words_out,
                )
            else:
                sub_seed = int(node.get("seed", parent_seed))  # type: ignore[arg-type]
                sub_res = self._try_subword_fallback(
                    sub_text,
                    parent_seed=sub_seed,
                    run_style=run_style,
                    options=options,
                    size=size,
                )
                if sub_res is not None:
                    box, c_cers, c_xhs = sub_res
                    ew = self.estimate_width(sub_text, size)
                    measured_xhs.extend(c_xhs)
                    pending["split_model_runs"] = int(pending["split_model_runs"]) + 1
                    pending["subword_model_words"] = int(pending.get("subword_model_words", 0)) + 1
                    pending["model_words"] = int(pending["model_words"]) + len(sub_units)
                    pending["model_chars"] = int(pending["model_chars"]) + _nonspace_len(sub_text)
                    pending["cers"].extend(c_cers)  # type: ignore[union-attr]
                    actual_w += box.width
                    est_w += ew
                    u_style = run_style.replace("b", "")
                    parts = ((0.0, box.width, u_style),) if u_style else ()
                    words_out.append(_Word(box, nsb, parts, nfns, glue=nglue))
                else:
                    reason = str(node.get("reason", "error"))
                    res = node.get("res")
                    self._record_fallback_reason(pending, reason, sub_text, res if isinstance(res, WriteResult) else None)
                    self._emit_glyphs_items(
                        flat_items,
                        setter=setter,
                        size=size,
                        first_sb=nsb,
                        first_glue=nglue,
                        fns=nfns,
                        words_out=words_out,
                    )

        return actual_w, est_w, measured_xhs

    def _materialize_line(
        self,
        line_clusters: list[_Cluster],
        setter: InkSetter,
        options: LayoutOptions,
        size: float,
        prefetched: dict[tuple[str, int], WriteResult | None] | None = None,
        run_seeds: list[int] | None = None,
    ) -> tuple[list[_Word], float, float, dict[str, object]]:
        """Turn one candidate line of clusters into ``_Word`` items ready for ``_line_box``.

        Returns ``(words, actual_prose_width, est_prose_width, pending_stats)``.
        ``pending_stats`` is committed to :attr:`stats` only after the line is
        accepted (not reflowed/discarded), avoiding double-counting.
        """
        from ..layout import _Word

        grouped = self._split_runs_on_line(line_clusters)
        prose_indices: list[int] = []
        short_indices: set[int] = set()
        for idx, g in enumerate(grouped):
            if g[0] != "prose":
                continue
            run_text = g[1][0]  # type: ignore[index]
            if sum(ch.isalnum() for ch in run_text) < MIN_MODEL_RUN_ALNUM:
                short_indices.add(idx)
            else:
                prose_indices.append(idx)
        seeds: dict[int, int] = {}
        reqs_normal: list[tuple[str, int]] = []
        reqs_tiny: list[tuple[str, int]] = []
        for k, gidx in enumerate(prose_indices):
            run_text = grouped[gidx][1][0]  # type: ignore[index]
            s = run_seeds[k] if (run_seeds is not None and k < len(run_seeds)) else self._next_seed(run_text)
            seeds[gidx] = s
            if prefetched is None or (run_text, s) not in prefetched:
                if sum(ch.isalnum() for ch in run_text) < 3:
                    reqs_tiny.append((run_text, s))
                else:
                    reqs_normal.append((run_text, s))

        fetched = dict(prefetched) if prefetched is not None else {}
        if reqs_normal:
            fetched.update(self._generate_many(reqs_normal))
        if reqs_tiny:
            fetched.update(self._generate_many(reqs_tiny, retry_rounds=1))

        words: list[_Word] = []
        actual_prose_w = 0.0
        est_prose_w = 0.0
        measured_xhs: list[float] = []
        pending: dict[str, object] = {
            "model_runs": 0,
            "split_model_runs": 0,
            "subword_model_words": 0,
            "model_words": 0,
            "model_chars": 0,
            "fallback_chars": 0,
            "fallback_cer": 0,
            "fallback_content": 0,
            "fallback_word_count": 0,
            "fallback_symbols": 0,
            "fallback_error": 0,
            "cers": [],
            "rejections": [],
            "measured_xhs": measured_xhs,
        }
        for gidx, (kind, payload, sb, glue, fns) in enumerate(grouped):
            if kind == "fixed":
                ftok = payload
                assert isinstance(ftok, _FixedToken)
                parts = ((0.0, ftok.box.width, ftok.style),) if ftok.style else ()
                words.append(_Word(ftok.box, sb, parts, fns, glue=glue))
                continue

            run_text, run_style, run_items = payload  # type: ignore[misc]
            if gidx in short_indices:
                pending["fallback_symbols"] = int(pending["fallback_symbols"]) + 1
                pending["fallback_chars"] = int(pending["fallback_chars"]) + _nonspace_len(run_text)
                self._emit_glyphs_items(
                    run_items,
                    setter=setter,
                    size=size,
                    first_sb=sb,
                    first_glue=glue,
                    fns=fns,
                    words_out=words,
                )
                continue

            s = seeds[gidx]
            res = fetched.get((run_text, s))
            ok, reason = self._verify_result(res, run_text)

            units = _group_run_word_units(run_items)
            if ok and res is not None:
                est_w = self.estimate_width(run_text, size)
                _, mxh = _estimate_baseline_and_xheight(res, self._style_x_height)
                if mxh is not None:
                    measured_xhs.append(mxh)
                box = _probe_tag(write_result_to_inkbox(
                    res,
                    size,
                    options,
                    style_x_height=self._style_x_height,
                    text_style=run_style,
                ), run_text)
                pending["model_runs"] = int(pending["model_runs"]) + 1
                pending["model_words"] = int(pending["model_words"]) + len(units)
                pending["model_chars"] = int(pending["model_chars"]) + _nonspace_len(run_text)
                if res.cer is not None:
                    pending["cers"].append(float(res.cer))  # type: ignore[union-attr]
                actual_prose_w += box.width
                est_prose_w += est_w
                u_style = run_style.replace("b", "")
                parts = ((0.0, box.width, u_style),) if u_style else ()
                words.append(_Word(box, sb, parts, fns, glue=glue))
            elif len(units) > 1:
                aw, ew, sub_xhs = self._resolve_split_run(
                    units,
                    parent_seed=s,
                    run_style=run_style,
                    first_sb=sb,
                    first_glue=glue,
                    fns=fns,
                    setter=setter,
                    options=options,
                    size=size,
                    pending=pending,
                    words_out=words,
                )
                actual_prose_w += aw
                est_prose_w += ew
                measured_xhs.extend(sub_xhs)
            else:
                sub_res = self._try_subword_fallback(
                    run_text,
                    parent_seed=s,
                    run_style=run_style,
                    options=options,
                    size=size,
                )
                if sub_res is not None:
                    box, c_cers, c_xhs = sub_res
                    est_w = self.estimate_width(run_text, size)
                    measured_xhs.extend(c_xhs)
                    pending["split_model_runs"] = int(pending["split_model_runs"]) + 1
                    pending["subword_model_words"] = int(pending.get("subword_model_words", 0)) + 1
                    pending["model_words"] = int(pending["model_words"]) + len(units)
                    pending["model_chars"] = int(pending["model_chars"]) + _nonspace_len(run_text)
                    pending["cers"].extend(c_cers)  # type: ignore[union-attr]
                    actual_prose_w += box.width
                    est_prose_w += est_w
                    u_style = run_style.replace("b", "")
                    parts = ((0.0, box.width, u_style),) if u_style else ()
                    words.append(_Word(box, sb, parts, fns, glue=glue))
                else:
                    self._record_fallback_reason(pending, reason, run_text, res)
                    self._emit_glyphs_items(
                        run_items,
                        setter=setter,
                        size=size,
                        first_sb=sb,
                        first_glue=glue,
                        fns=fns,
                        words_out=words,
                    )

        return words, actual_prose_w, est_prose_w, pending

    def _commit_line_stats(self, pending: dict[str, object]) -> None:
        self.stats.model_runs += int(pending["model_runs"])
        self.stats.split_model_runs += int(pending.get("split_model_runs", 0))
        self.stats.subword_model_words += int(pending.get("subword_model_words", 0))
        self.stats.model_words += int(pending["model_words"])
        self.stats.model_chars += int(pending.get("model_chars", 0))
        self.stats.fallback_chars += int(pending.get("fallback_chars", 0))
        self.stats.fallback_cer += int(pending["fallback_cer"])
        self.stats.fallback_content += int(pending.get("fallback_content", 0))
        self.stats.fallback_word_count += int(pending["fallback_word_count"])
        self.stats.fallback_symbols += int(pending.get("fallback_symbols", 0))
        self.stats.fallback_error += int(pending["fallback_error"])
        self.stats.cer_values.extend(pending["cers"])  # type: ignore[arg-type]
        for reason, text, cer, hyp in pending["rejections"]:  # type: ignore[misc]
            self.stats.record_rejection(reason, text, cer=cer, hyp=hyp)

    @staticmethod
    def _is_short_prose_cluster(cl: _Cluster) -> bool:
        if not cl.tokens or not all(isinstance(t, _ProseToken) for t in cl.tokens):
            return False
        alnum = sum(ch.isalnum() for t in cl.tokens if isinstance(t, _ProseToken) for ch in t.text)
        return 0 < alnum < 3

    def _greedy_partition(
        self,
        clusters: list[_Cluster],
        first_width: float,
        width: float,
        space: float,
        size: float,
        letter_gap: float,
        *,
        fill_target: float = DEFAULT_FILL_TARGET,
    ) -> list[list[_Cluster]]:
        lines: list[list[_Cluster]] = []
        current: list[_Cluster] = []
        limit = first_width * fill_target
        for cl in clusters:
            if not current:
                current.append(cl)
                continue
            cand = current + [cl]
            if cl.space_before and self._line_est_width(cand, size, space, letter_gap) > limit:
                # Avoid stranding a short (1-2 char) prose cluster right after a formula at line end
                # when the next cluster starts with prose: move it so it merges into the next prose run.
                if (
                    len(current) >= 2
                    and current[-1].space_before
                    and self._is_short_prose_cluster(current[-1])
                    and current[-2].tokens
                    and isinstance(current[-2].tokens[-1], _FixedToken)
                    and cl.tokens
                    and isinstance(cl.tokens[0], _ProseToken)
                ):
                    stranded = current.pop()
                    lines.append(current)
                    current = [stranded, cl]
                else:
                    lines.append(current)
                    current = [cl]
                limit = width * fill_target
            else:
                current = cand
        if current:
            lines.append(current)
        return lines

    def _plan_paragraph(
        self,
        dl: DocumentLayout,
        inlines: list[Inline],
        size: float,
        left: float,
        first_left: float,
        right: float,
        *,
        caps: bool = False,
    ) -> tuple[
        list[_Cluster],
        list[list[_Cluster]],
        list[list[list[_Cluster]]],
        list[list[list[int]]],
        list[tuple[str, int, list[tuple[str, bool, str]]]],
    ]:
        """Tokenize one paragraph and build initial estimate-based line partitions + run seeds."""
        space = dl.opt.word_gap * size
        letter_gap = dl.opt.letter_gap * size

        clusters = self._tokenize(inlines, dl.setter, size, caps=caps, max_width=right - left)
        dl._collect_setter_issues()
        if not clusters:
            return [], [], [], [], []

        segments: list[list[_Cluster]] = []
        cur_seg: list[_Cluster] = []
        for cl in clusters:
            if cl.newline:
                segments.append(cur_seg)
                cur_seg = []
            else:
                cur_seg.append(cl)
        if cur_seg:
            segments.append(cur_seg)
        while segments and not segments[-1]:
            segments.pop()
        if not segments:
            return clusters, [], [], [], []

        seg_lines: list[list[list[_Cluster]]] = []
        seg_seeds: list[list[list[int]]] = []
        planned_runs: list[tuple[str, int, list[tuple[str, bool, str]]]] = []
        is_first_line = True
        for seg in segments:
            if not seg:
                seg_lines.append([])
                seg_seeds.append([])
                continue
            w0 = (right - first_left) if is_first_line else (right - left)
            plines = self._greedy_partition(seg, w0, right - left, space, size, letter_gap)
            is_first_line = False
            s_list: list[list[int]] = []
            for line_cls in plines:
                lseeds: list[int] = []
                for kind, payload, _, _, _ in self._split_runs_on_line(line_cls):
                    if kind == "prose":
                        run_text, _, run_items = payload  # type: ignore[misc]
                        if sum(ch.isalnum() for ch in run_text) < MIN_MODEL_RUN_ALNUM:
                            continue
                        s = self._next_seed(run_text)
                        lseeds.append(s)
                        planned_runs.append((run_text, s, run_items))
                s_list.append(lseeds)
            seg_lines.append(plines)
            seg_seeds.append(s_list)
        return clusters, segments, seg_lines, seg_seeds, planned_runs

    @staticmethod
    def _plan_key(
        inlines: list[Inline],
        size: float,
        left: float,
        first_left: float,
        right: float,
        caps: bool,
    ) -> tuple[float, float, float, float, bool, str]:
        return (round(size, 3), round(left, 2), round(first_left, 2), round(right, 2), bool(caps), plain_text(inlines))

    def prefetch_document(self, dl: DocumentLayout, doc: Document) -> None:
        """Batch-generate prose runs across the entire document sorted by planned length.

        Collects initial runs from all headings, paragraphs, list items, and captions,
        generates them in length-bucketed batches, then also batches binary-split
        sub-runs and sub-word chunks for any initially failing runs across the whole
        document.
        """
        if not self.doc_prefetch:
            return
        if self._target_slant is None:
            self._target_slant = float(dl.opt.slant)

        from ..layout import inline_words

        o = dl.opt
        para_specs: list[tuple[list[Inline], float, float, float, float, bool]] = []
        for block in doc.blocks:
            if isinstance(block, Heading):
                level = max(1, min(block.level, 3))
                sz = o.font_size * o.heading_scale[level - 1]
                para_specs.append((block.inlines, sz, o.text_left, o.text_left, o.text_right, o.heading_caps))
            elif isinstance(block, Paragraph):
                indent = getattr(block, "indent", 0) * o.pitch
                para_specs.append((block.inlines, o.font_size, o.text_left + indent, o.text_left + indent, o.text_right - indent, False))
            elif isinstance(block, ListBlock):
                sz = o.font_size
                for item in block.items:
                    marker_x = o.text_left + item.level * o.pitch
                    inlines = item.inlines
                    first_left = None
                    text_x = marker_x + o.pitch
                    label = getattr(item, "label", None) or [Text(item.marker)]
                    if getattr(item, "kind", "") == "description":
                        bold = [
                            Text(x.text, "".join(sorted(set(x.style + "b")))) if isinstance(x, Text) else x
                            for x in label
                        ]
                        inlines = [*bold, Text(" "), *inlines]
                        first_left = marker_x
                        text_x = marker_x + 1.5 * o.pitch
                    elif item.marker not in ("-", ""):
                        if getattr(item, "label", None):
                            words = inline_words(label, dl.setter, sz)
                            marker = dl._line_box(words, o.word_gap * sz, sz)
                        else:
                            marker = dl.setter.word(item.marker, sz)
                        ind = max(o.pitch, math.ceil((marker.width + 0.3 * sz) / (0.5 * o.pitch)) * 0.5 * o.pitch)
                        if ind <= 0.4 * (o.text_right - marker_x):
                            text_x = marker_x + ind
                        else:
                            inlines = [*label, Text(" "), *inlines]
                            first_left = marker_x
                    fl = text_x if first_left is None else first_left
                    para_specs.append((inlines, sz, text_x, fl, o.text_right, False))
            elif isinstance(block, (Table, Figure)) and block.caption:
                para_specs.append((block.caption, o.font_size * 0.95, o.text_left + o.pitch, o.text_left + o.pitch, o.text_right - o.pitch, False))

        if not para_specs:
            return

        all_planned_runs: list[tuple[str, int, list[tuple[str, bool, str]]]] = []
        for inlines, sz, left, first_left, right, caps in para_specs:
            clusters, segments, seg_lines, seg_seeds, planned_runs = self._plan_paragraph(
                dl, inlines, sz, left, first_left, right, caps=caps
            )
            key = self._plan_key(inlines, sz, left, first_left, right, caps)
            self._prefetched_plans.setdefault(key, deque()).append((clusters, segments, seg_lines, seg_seeds))
            all_planned_runs.extend(planned_runs)

        if not all_planned_runs:
            return

        # Pass 1: document-wide length-bucketed batching for all initial prose runs.
        init_reqs = [(rtxt, sd) for rtxt, sd, _ in all_planned_runs]
        self._doc_prefetched.update(self._generate_many(init_reqs))

        # Pass 2: document-wide breadth-first batching of binary-split sub-runs for failed runs.
        split_nodes: list[dict[str, object]] = []
        failed_single_words: list[tuple[str, int]] = []
        init_checks = self._verify_candidates_batch(
            [(rtxt, self._doc_prefetched.get((rtxt, sd))) for rtxt, sd, _ in all_planned_runs]
        )
        for (rtxt, sd, ritems), (ok, _) in zip(all_planned_runs, init_checks):
            if ok:
                continue
            units = _group_run_word_units(ritems)
            if len(units) > 1:
                mid = len(units) // 2
                split_nodes.append({"units": units[:mid], "depth": 1, "path": "L", "parent_seed": sd})
                split_nodes.append({"units": units[mid:], "depth": 1, "path": "R", "parent_seed": sd})
            else:
                failed_single_words.append((rtxt, sd))

        if split_nodes:
            resolved_nodes = self._resolve_split_nodes(split_nodes, update_doc_prefetch=True)
            for node in resolved_nodes:
                if node.get("done") == "glyphs_fail":
                    failed_single_words.append((str(node["text"]), int(node["seed"])))  # type: ignore[arg-type]

        # Pass 3: document-wide batching of sub-word (3-5 char syllable) chunks for failed single words.
        if self.subword_fallback and failed_single_words:
            sub_reqs: list[tuple[str, int]] = []
            for wtxt, wseed in failed_single_words:
                chunks = split_word_chunks(wtxt)
                if len(chunks) < 2 or any(sum(ch.isalnum() for ch in c) < MIN_MODEL_RUN_ALNUM for c in chunks):
                    continue
                for idx, chunk in enumerate(chunks):
                    sub_reqs.append((chunk, _run_seed(wseed, f"subword:{idx}:{chunk}", 0)))
            if sub_reqs:
                self._doc_prefetched.update(self._generate_many(sub_reqs, max_attempts=SUBWORD_MAX_ATTEMPTS))

    def layout_paragraph(
        self,
        dl: DocumentLayout,
        inlines: list[Inline],
        size: float,
        left: float,
        *,
        caps: bool = False,
        first_left: float | None = None,
        right: float | None = None,
        align: str = "left",
    ) -> list[tuple[float, float, InkBox, Page]]:
        """Lay out a paragraph using the cursive text model with estimate->measure->reflow."""
        from ..layout import _scaled

        if self._target_slant is None:
            self._target_slant = float(dl.opt.slant)

        right = dl.opt.text_right if right is None else right
        first_left = left if first_left is None else first_left
        space = dl.opt.word_gap * size
        letter_gap = dl.opt.letter_gap * size

        pkey = self._plan_key(inlines, size, left, first_left, right, caps)
        q = self._prefetched_plans.get(pkey)
        if q:
            clusters, segments, seg_lines, seg_seeds = q.popleft()
            if not clusters or not segments:
                return []
            prefetched: dict[tuple[str, int], WriteResult | None] = dict(self._doc_prefetched)
            missing_reqs: list[tuple[str, int]] = []
            for plines, s_list in zip(seg_lines, seg_seeds):
                for line_cls, lseeds in zip(plines, s_list):
                    k = 0
                    for kind, payload, _, _, _ in self._split_runs_on_line(line_cls):
                        if kind == "prose":
                            run_text = payload[0]  # type: ignore[index]
                            if sum(ch.isalnum() for ch in run_text) < MIN_MODEL_RUN_ALNUM:
                                continue
                            s = lseeds[k]
                            k += 1
                            if (run_text, s) not in prefetched:
                                missing_reqs.append((run_text, s))
            if missing_reqs:
                prefetched.update(self._generate_many(missing_reqs))
        else:
            clusters, segments, seg_lines, seg_seeds, planned_runs = self._plan_paragraph(
                dl, inlines, size, left, first_left, right, caps=caps
            )
            if not clusters or not segments:
                return []
            prefetched = dict(self._doc_prefetched)
            missing_reqs = [(rtxt, sd) for rtxt, sd, _ in planned_runs if (rtxt, sd) not in prefetched]
            if missing_reqs:
                prefetched.update(self._generate_many(missing_reqs))

        # Step 2: walk each segment independently; verify ink width; reflow or pull forward.
        placed: list[tuple[float, float, InkBox, Page]] = []
        line_idx = 0
        for plines, s_list in zip(seg_lines, seg_seeds):
            if not plines:
                dl.pages.skip(1)
                continue
            carry: list[_Cluster] = []
            src_idx = 0
            while src_idx < len(plines) or carry:
                x0 = first_left if line_idx == 0 else left
                avail = max(1.0, right - x0)

                if not carry:
                    cand = list(plines[src_idx])
                    cand_seeds: list[int] | None = s_list[src_idx]
                    src_idx += 1
                else:
                    pool: list[_Cluster] = list(carry)
                    carry = []
                    while src_idx < len(plines):
                        pool.extend(plines[src_idx])
                        src_idx += 1
                    repacked = self._greedy_partition(pool, avail, right - left, space, size, letter_gap)
                    if not repacked:
                        continue
                    cand = repacked[0]
                    for extra_line in repacked[1:]:
                        carry.extend(extra_line)
                    cand_seeds = None

                pulled_once = False
                # Reflow loop: guaranteed to terminate (at most one pull-forward, then cand
                # shrinks by >= 1 on every overflow iteration).
                while True:
                    line_words, actual_pw, est_pw, pending_stats = self._materialize_line(
                        cand,
                        dl.setter,
                        dl.opt,
                        size,
                        prefetched=prefetched,
                        run_seeds=cand_seeds,
                    )
                    prev_ratio = self._width_ratio
                    if actual_pw > 0.0 and est_pw > 0.0:
                        ratio = float(np.clip(actual_pw / est_pw, 0.65, 1.55))
                        self._width_ratio = 0.7 * self._width_ratio + 0.3 * ratio
                    mxhs: list[float] = pending_stats.get("measured_xhs", [])  # type: ignore[assignment]
                    if mxhs:
                        med_xh = float(np.median(mxhs))
                        lo_xh, hi_xh = self._x_height_bounds
                        self._style_x_height = float(
                            np.clip(0.85 * self._style_x_height + 0.15 * med_xh, lo_xh, hi_xh)
                        )

                    box = dl._line_box(line_words, space, size)
                    if box.width <= avail:
                        # Underfill pull-forward: peek at upcoming clusters without discarding
                        # prefetched lines/seeds unless at least one cluster actually fits.
                        if not pulled_once and box.width < avail * UNDERFILL_PULL_THRESHOLD:
                            peek_pool: list[_Cluster] = (
                                list(carry)
                                if carry
                                else [cl for pl in plines[src_idx:] for cl in pl]
                            )
                            if peek_pool and peek_pool[0].space_before:
                                extra_count = 0
                                proj_w = box.width
                                for nxt in peek_pool:
                                    if not nxt.space_before and extra_count == 0:
                                        break
                                    add_w = self._cluster_est_width(nxt, size, letter_gap)
                                    gap_w = space if nxt.space_before else letter_gap
                                    if proj_w + gap_w + add_w <= avail * DEFAULT_FILL_TARGET:
                                        extra_count += 1
                                        proj_w += gap_w + add_w
                                    else:
                                        break
                                if extra_count > 0:
                                    if not carry and src_idx < len(plines):
                                        carry = peek_pool
                                        src_idx = len(plines)
                                    extra = carry[:extra_count]
                                    carry = carry[extra_count:]
                                    cand = cand + extra
                                    cand_seeds = None
                                    pulled_once = True
                                    continue
                        # If width calibration shifted substantially, repack remaining lines in segment.
                        if not carry and src_idx < len(plines) and abs(self._width_ratio - prev_ratio) > 0.18:
                            while src_idx < len(plines):
                                carry.extend(plines[src_idx])
                                src_idx += 1
                        break

                    if box.width <= avail * (1.0 + MAX_FIT_OVERFLOW):
                        box = _scaled(box, avail / box.width)
                        self.stats.mild_scales += 1
                        break

                    split_at = None
                    for k in range(len(cand) - 1, 0, -1):
                        if cand[k].space_before:
                            split_at = k
                            break
                    if split_at is None:
                        dl._report_scale(avail / box.width, plain_text(inlines))
                        box = _scaled(box, avail / box.width)
                        break

                    self.stats.reflows += 1
                    popped = cand[split_at:]
                    cand = cand[:split_at]
                    carry = popped + carry
                    cand_seeds = None
                    pulled_once = True

                self._commit_line_stats(pending_stats)
                if align == "center":
                    x0 += 0.5 * (avail - box.width)
                notes = [n for w in line_words for n in getattr(w, "footnotes", ())]
                note_lines = dl._note_lines(tuple(notes), size) if notes else None
                jx = dl._jitter_x()
                if x0 + jx + box.width > right:
                    jx = min(jx, right - x0 - box.width)
                x, y = dl.pages.place(box, x0 + jx, notes=note_lines)
                placed.append((x, y, box, dl.pages.page))
                line_idx += 1

        return placed
