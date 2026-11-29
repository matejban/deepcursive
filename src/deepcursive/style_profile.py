"""Writer profile: one directory per writer, described by ``profile.json``.

A style created by ``deepcursive style add`` lives in ``$DEEPCURSIVE_DATA/styles/<name>/``
and, next to the files written by the line cutter and the text-style builder
(``lines.jsonl``, ``meta.json``, ``text_style.json``, ``ref_*``), gets a
``profile.json`` that says what the style has and how to render with it:

- ``text_style``: reference lines for a cursive text model (when the builder ran);
- ``glyph_reference``: the line Scrawler's glyph model reads the writer's hand
  from (``glyph_ref.npy``; a clean prose line with the most distinct letters,
  chosen by its transcription when there is one, else by its shape);
- ``own_symbols``: a bank of symbols cut from the writer's own notes and whether
  a person reviewed it (unreviewed banks are not used);
- ``scrawler_glyphs``: the judge-verified Scrawler glyph cache for this writer
  (fingerprint, judge, weights, how many symbols, which were rejected);
- ``traits``: slant, x-height, word and line spacing measured from the lines;
- ``render``: the defaults ``render --style NAME`` derives from the traits.

``render --style NAME`` for a style with a profile picks the glyph sources by
itself (own reviewed symbols, then Scrawler glyphs in the writer's hand, then
the generic hand; see :func:`plan_render`). Styles without ``profile.json``
(``generic``, ``generic-N``, packs built from a template, older styles) are
rendered exactly as before: nothing in this module is used for them.
"""

from __future__ import annotations

import contextlib
import dataclasses
import json
import math
import os
import re
import sys
import tempfile
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .layout import DEFAULT_LAYOUT, LayoutOptions, layout_preset
from .symbols import style_dir

PROFILE_VERSION = 1
PROFILE_FILE = "profile.json"
GLYPH_REF_FILE = "glyph_ref.npy"

#: x-height of the text font (DejaVu Sans ``x``) per em: rendered letters are
#: fitted to the font's boxes, so a body size of ``f`` pt gives ``0.547 f`` pt
#: high small letters.
TEXT_X_HEIGHT_EM = 0.547
#: How far the measured size may move the layout's body size (factor range).
FONT_SCALE_RANGE = (0.8, 1.25)
WORD_GAP_RANGE = (0.5, 1.2)

#: Symbols prepared by ``style add --prepare-glyphs`` and on the first render:
#: letters, digits and the most frequent formula operators.
CORE_FORMULA_LABELS: tuple[str, ...] = (
    "a", "b", "c", "d", "e", "f", "g", "h", "i", "j", "k", "l", "m",
    "n", "o", "p", "q", "r", "s", "t", "u", "v", "w", "x", "y", "z",
    "0", "1", "2", "3", "4", "5", "6", "7", "8", "9",
    "+", "-", "=", "(", ")", r"\alpha", r"\beta", r"\gamma", r"\pi",
    r"\sum", r"\int", r"\le", r"\ge", r"\ne",
)
#: Rough cost of generating and judging one symbol when nothing was measured on
#: this machine yet (seconds; updated from the measured rate after each run).
DEFAULT_SECONDS_PER_GLYPH = 6.0

#: Names a source has in the ``-v`` report and in :func:`source_counts`.
SOURCE_OWN = "own"
SOURCE_SCRAWLER = "scrawler"
SOURCE_GENERIC = "generic"
SOURCE_OTHER = "other"

Progress = Callable[[str], None]


class ProfileError(RuntimeError):
    """``profile.json`` cannot be read or has an unsupported version."""


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


# --------------------------------------------------------------------------
# Storage
# --------------------------------------------------------------------------


_STYLE_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")


def _checked_style_dir(name: str) -> Path:
    """Directory of style ``name``; refuses anything that is not a plain style name."""
    if not isinstance(name, str) or not _STYLE_NAME_RE.match(name) or ".." in name:
        raise ProfileError(f"{name!r} is not a style name (letters, digits, '-', '_' or '.'; no paths)")
    root = style_dir("").resolve()
    target = style_dir(name).resolve()
    if target.parent != root:
        raise ProfileError(f"style {name!r} resolves outside the styles directory")
    return style_dir(name)


def profile_path(name: str) -> Path:
    return _checked_style_dir(name) / PROFILE_FILE


@contextlib.contextmanager
def _profile_lock(name: str):
    """Exclusive per-style lock for read-modify-write of profile.json (best effort off POSIX)."""
    sdir = _checked_style_dir(name)
    sdir.mkdir(parents=True, exist_ok=True)
    try:
        import fcntl
    except ImportError:  # pragma: no cover - Windows
        yield
        return
    with open(sdir / ".profile.lock", "w") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


def _store_scrawler_status(name: str, profile: dict[str, Any], status: dict[str, Any]) -> None:
    """Write only ``scrawler_glyphs`` into the profile currently on disk.

    Preparing glyphs can take minutes; other fields (``own_symbols.reviewed``, a
    rebuilt profile) may have changed meanwhile and must not be overwritten.
    """
    profile["scrawler_glyphs"] = status
    with _profile_lock(name):
        fresh = load_profile(name)
        if fresh is None:
            save_profile(name, profile)
            return
        fresh["scrawler_glyphs"] = status
        save_profile(name, fresh)


def has_profile(name: str | None) -> bool:
    if not name or name == "generic":
        return False
    try:
        return profile_path(name).is_file()
    except (OSError, ValueError, ProfileError):
        return False


def load_profile(name: str) -> dict[str, Any] | None:
    """``profile.json`` of style ``name`` (``None`` when the style has none)."""
    path = profile_path(name)
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ProfileError(f"{path} cannot be read: {exc}") from None
    if not isinstance(data, dict):
        raise ProfileError(f"{path} is not a JSON object")
    version = data.get("version")
    if isinstance(version, bool) or not isinstance(version, int) or version < 1 or version > PROFILE_VERSION:
        raise ProfileError(
            f"{path} has version {version!r}; this build reads up to version {PROFILE_VERSION}"
        )
    return data


def save_profile(name: str, profile: Mapping[str, Any]) -> Path:
    path = profile_path(name)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=PROFILE_FILE + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(profile, indent=2, ensure_ascii=False) + "\n")
        os.replace(tmp_name, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp_name)
        raise
    return path


# --------------------------------------------------------------------------
# Measured traits
# --------------------------------------------------------------------------


def _resample(stroke: np.ndarray, step: float) -> np.ndarray:
    p = np.asarray(stroke, dtype=np.float64)[:, :2]
    if len(p) < 2:
        return p
    seg = np.hypot(*np.diff(p, axis=0).T)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    total = float(cum[-1])
    if total <= step:
        return p
    u = np.arange(0.0, total, step)
    return np.stack([np.interp(u, cum, p[:, 0]), np.interp(u, cum, p[:, 1])], axis=1)


def _line_points(strokes: Sequence[np.ndarray], step: float) -> np.ndarray:
    pts = [_resample(s, step) for s in strokes if len(s) > 0]
    return np.concatenate(pts, axis=0) if pts else np.zeros((0, 2))


def line_x_height(strokes: Sequence[np.ndarray]) -> float | None:
    """Height of the dense middle band of a line (the small letters), or ``None``.

    The horizontal ink projection of a line of handwriting has a plateau
    between the baseline and the top of the small letters; ascenders and
    descenders are thin tails above and below it. The band where the
    projection is at least half its peak is that plateau.
    """
    raw = [np.asarray(s, dtype=np.float64)[:, :2] for s in strokes if len(s) > 0]
    if not raw:
        return None
    allp = np.concatenate(raw, axis=0)
    height = float(np.ptp(allp[:, 1]))
    if height <= 1e-6:
        return None
    pts = _line_points(raw, max(height / 200.0, 1e-3))
    if len(pts) < 20:
        return None
    nbins = 40
    hist, edges = np.histogram(pts[:, 1], bins=nbins)
    if hist.max() <= 0:
        return None
    smooth = np.convolve(hist.astype(np.float64), np.ones(3) / 3.0, mode="same")
    peak = int(np.argmax(smooth))
    level = 0.5 * float(smooth[peak])
    lo = peak
    while lo > 0 and smooth[lo - 1] >= level:
        lo -= 1
    hi = peak
    while hi < nbins - 1 and smooth[hi + 1] >= level:
        hi += 1
    return float(edges[hi + 1] - edges[lo])


def _slant_samples(strokes: Sequence[np.ndarray], step: float) -> tuple[np.ndarray, np.ndarray]:
    """Angles (degrees, + = leans right) and lengths of near-vertical stroke pieces."""
    angles: list[np.ndarray] = []
    weights: list[np.ndarray] = []
    for s in strokes:
        p = _resample(s, step)
        if len(p) < 3:
            continue
        # Chords over two steps: robust against the jitter of single points.
        d = p[2:] - p[:-2]
        dx, dy = d[:, 0], d[:, 1]
        length = np.hypot(dx, dy)
        vertical = (np.abs(dy) > 1.2 * np.abs(dx)) & (length > 1e-9)
        if not vertical.any():
            continue
        # Orient downwards (y grows down); a right lean then moves left.
        sgn = np.sign(dy[vertical])
        ang = np.degrees(np.arctan2(-dx[vertical] * sgn, np.abs(dy[vertical])))
        angles.append(ang)
        weights.append(length[vertical])
    if not angles:
        return np.zeros(0), np.zeros(0)
    return np.concatenate(angles), np.concatenate(weights)


def _weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    order = np.argsort(values)
    v, w = values[order], weights[order]
    cum = np.cumsum(w)
    return float(v[int(np.searchsorted(cum, 0.5 * cum[-1]))])


def _word_gaps(strokes: Sequence[np.ndarray], x_height: float) -> list[float]:
    """Horizontal gaps between ink groups of a line wider than ``0.6 x_height``."""
    spans = []
    for s in strokes:
        if len(s) == 0:
            continue
        a = np.asarray(s, dtype=np.float64)
        spans.append((float(a[:, 0].min()), float(a[:, 0].max())))
    if len(spans) < 2:
        return []
    spans.sort()
    merged = [list(spans[0])]
    tol = 0.15 * x_height
    for x0, x1 in spans[1:]:
        if x0 <= merged[-1][1] + tol:
            merged[-1][1] = max(merged[-1][1], x1)
        else:
            merged.append([x0, x1])
    gaps = [b[0] - a[1] for a, b in zip(merged, merged[1:])]
    return [g for g in gaps if g > 0.6 * x_height]


def _round(v: float | None, nd: int = 2) -> float | None:
    return None if v is None or not math.isfinite(v) else round(float(v), nd)


SLANT_MAX_SPREAD_DEG = 15.0  # weighted median absolute deviation of the stroke angles


def measure_traits(lines: Sequence[Any]) -> dict[str, Any]:
    """Slant, x-height, word gap and line spacing of handwritten lines.

    ``lines`` are :class:`deepcursive.lines.Line`-like objects (``strokes``,
    ``bbox``, ``page``, ``source``, ``unit``). Lengths are in the lines' unit
    (``pt`` for reMarkable, Xournal++ and InkML with known units); the ratios
    to the x-height do not depend on the unit. Every value is ``None`` when
    there is too little ink to measure it.
    """
    xh: list[float] = []
    all_angles: list[np.ndarray] = []
    all_weights: list[np.ndarray] = []
    units = {str(getattr(ln, "unit", "") or "") for ln in lines}
    for ln in lines:
        h = line_x_height(ln.strokes)
        if h is not None and h > 0:
            xh.append(h)
    x_height = float(np.median(xh)) if xh else None
    step = (x_height / 8.0) if x_height else 0.5
    gaps: list[float] = []
    for ln in lines:
        a, w = _slant_samples(ln.strokes, step)
        if len(a):
            all_angles.append(a)
            all_weights.append(w)
        if x_height:
            gaps.extend(_word_gaps(ln.strokes, x_height))
    slant = None
    n_slant = 0
    if all_angles:
        ang = np.concatenate(all_angles)
        wts = np.concatenate(all_weights)
        n_slant = int(len(ang))
        if n_slant >= 20:
            med = _weighted_median(ang, wts)
            # Too scattered angles (scribbles, drawings) do not describe a slant.
            mad = _weighted_median(np.abs(ang - med), wts)
            if mad <= SLANT_MAX_SPREAD_DEG:
                slant = med
    word_gap = float(np.median(gaps)) if len(gaps) >= 3 else None

    # Line spacing: distance of consecutive line centres on the same page.
    spacing: list[float] = []
    by_page: dict[tuple[str, int], list[float]] = {}
    for ln in lines:
        x0, y0, x1, y1 = (float(v) for v in ln.bbox)
        key = (str(getattr(ln, "source", "")), int(getattr(ln, "page", 0)))
        by_page.setdefault(key, []).append(0.5 * (y0 + y1))
    for centres in by_page.values():
        c = np.sort(np.asarray(centres))
        d = np.diff(c)
        if x_height:
            d = d[(d > 1.5 * x_height) & (d < 12.0 * x_height)]
        spacing.extend(float(v) for v in d if v > 0)
    line_spacing = float(np.median(spacing)) if len(spacing) >= 2 else None

    unit = units.pop() if len(units) == 1 else ("mixed" if units else "")
    return {
        "unit": unit or "unknown",
        "slant_deg": _round(slant, 1),
        "x_height": _round(x_height),
        "word_gap": _round(word_gap),
        "line_spacing": _round(line_spacing),
        "word_gap_per_x_height": _round(word_gap / x_height if (word_gap and x_height) else None),
        "line_spacing_per_x_height": _round(line_spacing / x_height if (line_spacing and x_height) else None),
        "samples": {
            "lines": len(lines),
            "x_height_lines": len(xh),
            "slant_segments": n_slant,
            "word_gaps": len(gaps),
            "line_pairs": len(spacing),
        },
    }


def render_defaults(traits: Mapping[str, Any], *, layout: str = DEFAULT_LAYOUT) -> dict[str, Any]:
    """Layout overrides derived from measured traits (only what was measured).

    The body size follows the x-height only when lengths are in points (the
    page of a reMarkable export and of the rendered PDF have the same size),
    limited to :data:`FONT_SCALE_RANGE` of the layout's own size so the page
    grid still fits.
    """
    base = layout_preset(layout)
    out: dict[str, Any] = {"layout": layout}
    slant = traits.get("slant_deg")
    if slant is not None:
        out["slant"] = round(max(-30.0, min(30.0, float(slant))), 1)
    xh = traits.get("x_height")
    if xh and traits.get("unit") == "pt":
        lo, hi = FONT_SCALE_RANGE
        size = float(xh) / TEXT_X_HEIGHT_EM
        out["font_size"] = round(max(lo * base.font_size, min(hi * base.font_size, size)), 2)
    gap_ratio = traits.get("word_gap_per_x_height")
    if gap_ratio:
        # word_gap is in em of the body size; the x-height is TEXT_X_HEIGHT_EM em.
        lo, hi = WORD_GAP_RANGE
        out["word_gap"] = round(max(lo, min(hi, float(gap_ratio) * TEXT_X_HEIGHT_EM)), 3)
    return out


# --------------------------------------------------------------------------
# Reference line for formula glyphs
# --------------------------------------------------------------------------

_MATH_CHARS = set("=+<>^_\\{}[]|/*∑∫√≤≥≠±×·∞")


def _is_clean_prose(text: str) -> bool:
    t = (text or "").strip()
    if not (15 <= len(t) <= 70):
        return False
    if any(ch.isdigit() or ch in _MATH_CHARS for ch in t):
        return False
    letters = [c for c in t if c.isalpha()]
    if len(letters) < 8:
        return False
    return sum(c.islower() for c in letters) / len(letters) >= 0.7


def _shape_score(ln: Any, x_height: float | None = None) -> float:
    """How much a line looks like one line of running small-letter prose.

    Without a transcription the content is unknown, so the shape decides:
    a wide line with a normal amount of ink, whose own x-height matches the
    writer's (not a heading written bigger), whose height is 2-4 times its
    x-height (ascenders and descenders; all capitals give about 1-1.6, two
    lines cut as one give more than 4), and whose ink is mostly long strokes
    (connected writing, not printed capitals, digits or formulas).
    """
    x0, y0, x1, y1 = (float(v) for v in ln.bbox)
    h = max(y1 - y0, 1e-3)
    aspect = (x1 - x0) / h
    npts = int(sum(len(s) for s in ln.strokes))
    if aspect < 4.0 or aspect > 25.0 or npts < 80 or npts > 4000:
        return -1e9
    score = -abs(aspect - 10.5) * 0.5 - abs(npts - 900) / 400.0 + min(len(ln.strokes), 40) * 0.05
    own = line_x_height(ln.strokes)
    if own is None or own <= 0:
        return -1e9
    ratio = h / own
    if ratio < 1.8 or ratio > 4.0:
        return -1e9
    score -= 2.0 * abs(ratio - 2.8)
    # Connected small letters are written in long strokes (a word or more);
    # printed capitals, digits and formulas in short ones.
    lengths = [float(np.hypot(*np.diff(np.asarray(s, dtype=np.float64)[:, :2], axis=0).T).sum())
               for s in ln.strokes if len(s) > 1]
    if not lengths:
        return -1e9
    long_ink = sum(v for v in lengths if v > 6.0 * own) / max(sum(lengths), 1e-9)
    if long_ink < 0.5:
        return -1e9
    score += 4.0 * long_ink
    if x_height:
        rel = own / x_height
        if rel < 0.75 or rel > 1.33:
            return -1e9
        score -= 6.0 * abs(rel - 1.0)
    return score


def choose_glyph_reference(
    lines: Sequence[Any], *, x_height: float | None = None
) -> tuple[Any | None, dict[str, Any]]:
    """The line Scrawler reads the writer's hand from, and why it was chosen.

    With transcriptions: the clean prose line (no digits or math, mostly small
    letters, 15-70 characters) with the most distinct letters. Without: the line
    whose shape looks most like one line of connected small-letter prose (see
    :func:`_shape_score`); ``x_height`` is the writer's median x-height.
    """
    prose = [ln for ln in lines if ln.strokes and _is_clean_prose(getattr(ln, "text", ""))]
    if prose:
        def key(ln: Any) -> tuple[int, float]:
            letters = {c.lower() for c in ln.text if c.isalpha()}
            return (len(letters), _shape_score(ln, x_height))

        best = max(prose, key=key)
        return best, {
            "line_id": best.id,
            "text": best.text,
            "distinct_letters": len({c.lower() for c in best.text if c.isalpha()}),
            "chosen_by": "transcription",
            "candidates": len(prose),
        }
    scored = [(ln, _shape_score(ln, x_height)) for ln in lines if ln.strokes]
    shaped = [(ln, sc) for ln, sc in scored if sc > -1e9]
    if not shaped:
        return None, {"chosen_by": None, "candidates": 0,
                      "reason": "no line looks like one line of prose (too short, too tall, all capitals "
                                "or too little ink)"}
    best = max(shaped, key=lambda t: t[1])[0]
    return best, {
        "line_id": best.id,
        "text": getattr(best, "text", "") or "",
        "distinct_letters": None,
        "chosen_by": "shape",
        "candidates": len(shaped),
    }


def _write_glyph_reference(name: str, line: Any) -> int:
    """Store Scrawler's ``(N, 3)`` reference deltas of ``line``; returns N."""
    from .textmodel.strokes import DEFAULT_STEP, strokes_to_deltas

    deltas = strokes_to_deltas([np.asarray(s, dtype=np.float32)[:, :2] for s in line.strokes],
                               step=DEFAULT_STEP, height_norm=True)
    path = style_dir(name) / GLYPH_REF_FILE
    tmp = path.with_suffix(".tmp.npy")
    np.save(tmp, deltas.astype(np.float32))
    tmp.replace(path)
    return int(len(deltas))


# --------------------------------------------------------------------------
# Capabilities (never imports torch)
# --------------------------------------------------------------------------


def scrawler_capability() -> dict[str, Any]:
    """What is installed for Scrawler glyphs: weights, torch, and the formula judge."""
    import importlib.util

    from .eval.judges import eval_env_available
    from .scrawler_glyphs import _SCRAWLER_GLYPH_WEIGHT_FILES
    from .textmodel.backend import default_scrawler_dir

    sdir = default_scrawler_dir()
    dir_exists = sdir.is_dir()
    missing = [rel for rel in _SCRAWLER_GLYPH_WEIGHT_FILES if not (sdir / rel).is_file()] if dir_exists \
        else list(_SCRAWLER_GLYPH_WEIGHT_FILES)
    has_torch = importlib.util.find_spec("torch") is not None
    weights_ok = dir_exists and not missing
    installed = weights_ok and has_torch
    judge_ok = eval_env_available()
    return {
        "dostupno": installed,
        "spremno_za_generiranje": installed and judge_ok,
        "putanja": str(sdir) if dir_exists else None,
        "tezine_prisutne": weights_ok,
        "nedostaju_datoteke": missing if dir_exists else [],
        "torch_instaliran": has_torch,
        "sudac_dostupan": judge_ok,
        "sto_dobivas": (
            "Znakovi formula u vlastitom rukopisu iz jednog retka bilješki "
            "(Scrawler diffusion glyph model; generiranje novih znakova traži i suca iz --with-model)."
        ),
        "naredba": "./scripts/setup.sh --with-scrawler --with-model",
    }


def missing_for_scrawler(cap: Mapping[str, Any]) -> list[str]:
    """Human-readable list of what is missing to generate Scrawler glyphs."""
    out = []
    if not cap.get("putanja"):
        out.append("Scrawler-open (directory $SCRAWLER_DIR or $DEEPCURSIVE_DATA/ext/Scrawler-open)")
    elif not cap.get("tezine_prisutne"):
        out.append("Scrawler weights: " + ", ".join(cap.get("nedostaju_datoteke") or []))
    if not cap.get("torch_instaliran"):
        out.append("PyTorch")
    if not cap.get("sudac_dostupan"):
        out.append("the formula judge (TexTeller in .venv-eval or $DEEPCURSIVE_EVAL_PYTHON)")
    return out


#: Code and weight files that ``SiteModel('bilingual')`` loads (each missing one makes it exit).
_TEXT_MODEL_WEIGHT_FILES: tuple[str, ...] = (
    "scrawler/site_model.py",
    "ckpt_dl/u4s2/fp16/step020000_fp16.pt",
    "ckpt_semb4/best.pt",
    "ckpt_ctc6/ctc_fp16.pt",
    "ckpt_dl/planner7/best.pt",
    "ckpt_ctc4/ctc_fp16.pt",
    "ckpt_stylecls/embed_fp16.pt",
)


def text_model_missing() -> str | None:
    """What is missing for the connected-text model, or ``None`` when it is installed.

    Cheap file checks only (nothing is imported or loaded).
    """
    import importlib.util

    from .textmodel.backend import default_scrawler_dir

    sdir = default_scrawler_dir()
    if not sdir.is_dir():
        return "the Scrawler checkout ($SCRAWLER_DIR or $DEEPCURSIVE_DATA/ext/Scrawler-open)"
    absent = [rel for rel in _TEXT_MODEL_WEIGHT_FILES if not (sdir / rel).is_file()]
    if absent:
        return "Scrawler text-model weights (" + ", ".join(absent) + ")"
    if importlib.util.find_spec("torch") is None:
        return "PyTorch"
    return None


def text_engine_for(profile: Mapping[str, Any], requested: str | None = None) -> tuple[str | None, str]:
    """Text engine for a profile style and why.

    ``requested`` is what the user asked for: ``None``/``"auto"`` lets the style
    decide, ``"glyphs"`` always wins, ``"model"`` forces the connected-text engine.
    Automatically a style with a text style (reference lines) renders its text with
    ``'model'`` when the text model is installed; otherwise the text is written with
    symbol glyphs and the reason starts with ``"connected text unavailable"`` (the
    callers print that one line). ``None`` as engine means symbol glyphs.
    """
    import inspect

    from .render import render_document

    mode = (requested or "auto").strip().lower()
    if mode not in ("auto", "glyphs", "model"):
        raise ValueError(f"unknown text engine {requested!r} (use auto, glyphs or model)")
    if mode == "glyphs":
        return None, "text uses symbol glyphs (requested)"
    if "text_engine" not in inspect.signature(render_document).parameters:
        return None, "connected text is not in this build; text uses symbol glyphs"
    if mode == "model":
        return "model", "connected text (requested)"
    has_text_style = bool((profile.get("text_style") or {}).get("present"))
    if not has_text_style:
        return None, "no text style (no reference lines); text uses symbol glyphs"
    missing = text_model_missing()
    if missing:
        return None, (f"connected text unavailable (missing: {missing}); "
                      "text uses symbol glyphs (install with './scripts/setup.sh --with-scrawler --with-model')")
    return "model", "connected text from the style's reference lines"


# --------------------------------------------------------------------------
# Building the profile
# --------------------------------------------------------------------------


def _own_symbols_info(name: str, previous: Mapping[str, Any] | None) -> dict[str, Any]:
    sdir = style_dir(name)
    bank = sdir / "bank.npz"
    prev = dict(previous or {})
    if not bank.is_file():
        return {"present": False, "symbols": 0, "variants": 0, "reviewed": False}
    symbols = variants = 0
    readable = True
    try:
        from .symbols import SymbolBank

        b = SymbolBank.load(bank, name=name)
        symbols, variants = len(b.labels()), len(b)
    except Exception:  # noqa: BLE001 - any unreadable bank is reported, never raised
        readable = False
    try:
        st = bank.stat()
        bank_id = f"{st.st_size}:{st.st_mtime_ns}"
    except OSError:
        bank_id = ""
    reviewed = bool(prev.get("reviewed")) and prev.get("bank_id") == bank_id
    out: dict[str, Any] = {
        "present": True,
        "symbols": symbols,
        "variants": variants,
        "reviewed": reviewed,
        "bank_id": bank_id,
    }
    if not readable:
        out["error"] = "bank.npz cannot be read"
    if reviewed:
        out["reviewed_at"] = prev.get("reviewed_at")
    return out


def _text_style_info(name: str) -> dict[str, Any]:
    path = style_dir(name) / "text_style.json"
    if not path.is_file():
        return {"present": False}
    try:
        meta = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"present": False, "error": "text_style.json cannot be read"}
    return {
        "present": True,
        "reference_lines": int(meta.get("num_refs") or 0),
        "fine_tuned": bool(meta.get("checkpoint")),
        "diacritics": dict(meta.get("diacritic_counts") or {}),
    }


def build_profile(name: str, *, lines: Sequence[Any] | None = None) -> dict[str, Any]:
    """Create or update ``profile.json`` of style ``name`` from its stored lines.

    Keeps what a person decided (``own_symbols.reviewed``) and the Scrawler
    cache status while the reference line stays the same.
    """
    from .lines import read_lines_jsonl

    sdir = style_dir(name)
    try:
        previous = load_profile(name) or {}
    except ProfileError:
        previous = {}
    if lines is None:
        lp = sdir / "lines.jsonl"
        lines = read_lines_jsonl(lp) if lp.is_file() else []
    traits = measure_traits(lines) if lines else {"unit": "unknown", "samples": {"lines": 0}}

    ref_line, ref_info = choose_glyph_reference(lines, x_height=traits.get("x_height"))
    if ref_line is not None:
        try:
            ref_info["points"] = _write_glyph_reference(name, ref_line)
            ref_info["file"] = GLYPH_REF_FILE
        except Exception as exc:  # noqa: BLE001 - reported in the profile and the summary
            ref_info = {"chosen_by": None, "reason": f"reference line could not be stored: {exc}"}
    else:
        stale = sdir / GLYPH_REF_FILE
        if stale.is_file():
            stale.unlink()

    prev_glyphs = dict(previous.get("scrawler_glyphs") or {})
    prev_ref = previous.get("glyph_reference") or {}
    same_ref = prev_ref.get("line_id") == ref_info.get("line_id") and prev_ref.get("points") == ref_info.get("points")
    glyphs = prev_glyphs if (same_ref and prev_glyphs) else {"status": "not_prepared"}
    if ref_line is None:
        glyphs = {"status": "no_reference", "reason": ref_info.get("reason")}

    sources = []
    meta_path = sdir / "meta.json"
    if meta_path.is_file():
        try:
            sources = list(json.loads(meta_path.read_text(encoding="utf-8")).get("lines_sources") or [])
        except (OSError, ValueError):
            sources = []

    profile = {
        "version": PROFILE_VERSION,
        "name": name,
        "created": previous.get("created") or _now(),
        "updated": _now(),
        "sources": sources,
        "lines": len(lines),
        "text_style": _text_style_info(name),
        "glyph_reference": ref_info,
        "own_symbols": _own_symbols_info(name, previous.get("own_symbols")),
        "scrawler_glyphs": glyphs,
        "traits": traits,
        "render": render_defaults(traits),
        "license_note": (
            "Scrawler glyphs and weights are CC BY-NC (non-commercial research only); "
            "they stay in the local data directory."
        ),
    }
    save_profile(name, profile)
    return profile


def set_symbols_reviewed(name: str, reviewed: bool) -> dict[str, Any]:
    """Record that a person reviewed (or un-reviewed) the style's own symbol bank."""
    with _profile_lock(name):
        profile = load_profile(name)
        if profile is None:
            raise ProfileError(f"style '{name}' has no {PROFILE_FILE} (create it with 'deepcursive style add')")
        own = _own_symbols_info(name, None)
        if not own["present"]:
            raise ProfileError(f"style '{name}' has no own symbol bank (bank.npz) to review")
        own["reviewed"] = bool(reviewed)
        if reviewed:
            own["reviewed_at"] = _now()
        profile["own_symbols"] = own
        profile["updated"] = _now()
        save_profile(name, profile)
    return profile


# --------------------------------------------------------------------------
# Scrawler glyphs of a profile style
# --------------------------------------------------------------------------


def glyph_reference_path(name: str, profile: Mapping[str, Any] | None = None) -> Path | None:
    p = style_dir(name) / GLYPH_REF_FILE
    if profile is not None and not (profile.get("glyph_reference") or {}).get("file"):
        return None
    return p if p.is_file() else None


def make_glyph_source(
    name: str,
    profile: Mapping[str, Any] | None = None,
    *,
    ref: str | Path | None = None,
    warn: Callable[[str], None] | None = None,
    **kwargs: Any,
):
    """The Scrawler glyph source for style ``name`` (reads ``glyph_ref.npy``).

    ``ref`` overrides the reference (``--scrawler-ref``). Styles without a
    profile use the style name as before (the text style's primary line).
    """
    from .scrawler_glyphs import ScrawlerGlyphSource

    if ref is None:
        path = glyph_reference_path(name, profile) if profile is not None else None
        if path is not None:
            return ScrawlerGlyphSource(ref=str(path), ref_label=name, warn=warn, **kwargs)
        ref = name
    return ScrawlerGlyphSource(ref=ref, warn=warn, **kwargs)


def _median_glyph_slant(source: Any) -> float | None:
    symbols = getattr(source, "_symbols", None) or {}
    # Only the small letters of the core set: they are all prepared before the first
    # render, so the value does not drift as the cache grows (same input, same PDF).
    core = {lb for lb in CORE_FORMULA_LABELS if len(lb) == 1 and "a" <= lb <= "z"}
    vals = [float(v.slant) for label, vs in symbols.items() if label in core for v in vs]
    if len(vals) < 5:
        return None
    return round(math.degrees(math.atan(float(np.median(vals)))), 1)


def _supported_core(source: Any, labels: Sequence[str] = CORE_FORMULA_LABELS) -> list[str]:
    """``labels`` Scrawler's glyph model can draw (others always come from the generic hand)."""
    from .scrawler_glyphs import label_to_scrawler_class

    allowed = getattr(source, "_allowed_classes", None)
    return [lb for lb in labels if label_to_scrawler_class(lb, allowed_classes=allowed) is not None]


def _glyph_status_from_source(source: Any, *, previous: Mapping[str, Any] | None = None) -> dict[str, Any]:
    st = source.summary_stats() if hasattr(source, "summary_stats") else {}
    prev = dict(previous or {})
    cached = int(st.get("cached_labels", 0))
    rejected = list(st.get("rejected_labels", []))
    core = _supported_core(source)
    core_done = sum(1 for lb in core if lb in getattr(source, "_symbols", {}) or lb in rejected)
    status = "ready" if core_done >= len(core) else ("partial" if cached else "not_prepared")
    out = {
        "status": status,
        "cache": st.get("fingerprint") or getattr(source, "fingerprint", ""),
        "judge": st.get("judge_tag"),
        "judge_verified": True,
        "weights": st.get("weights_tag"),
        "device": st.get("device"),
        "symbols": cached,
        "core_done": core_done,
        "core_total": len(core),
        "rejected": rejected,
        "updated": _now(),
    }
    slant = _median_glyph_slant(source)
    if slant is not None:
        out["median_slant_deg"] = slant
    for key in ("seconds_per_glyph", "last_prepare_seconds", "prepared_at"):
        if key in prev:
            out[key] = prev[key]
    return out


def refresh_glyph_status(name: str, profile: dict[str, Any] | None = None, *, save: bool = True) -> dict[str, Any]:
    """Re-read the Scrawler cache of a profile style without loading any model."""
    profile = profile if profile is not None else load_profile(name)
    if profile is None:
        raise ProfileError(f"style '{name}' has no {PROFILE_FILE}")
    prev = dict(profile.get("scrawler_glyphs") or {})
    if glyph_reference_path(name, profile) is None:
        status = {"status": "no_reference", "reason": (profile.get("glyph_reference") or {}).get("reason")}
    else:
        cap = scrawler_capability()
        if not cap["putanja"]:
            status = dict(prev)
            status.update({"status": "unavailable", "reason": "Scrawler-open is not installed"})
        else:
            src = make_glyph_source(name, profile, verify_with_judge=False, warn=lambda _m: None)
            try:
                if src.fingerprint:
                    status = _glyph_status_from_source(src, previous=prev)
                    if not cap["spremno_za_generiranje"]:
                        status["can_generate"] = False
                else:
                    status = dict(prev)
                    status.update({"status": "unavailable", "reason": src.unavailable_reason})
            finally:
                src.close()
    profile["scrawler_glyphs"] = status
    if save:
        _store_scrawler_status(name, profile, status)
    return status


def estimate_seconds(profile: Mapping[str, Any], n_labels: int) -> float:
    rate = (profile.get("scrawler_glyphs") or {}).get("seconds_per_glyph") or DEFAULT_SECONDS_PER_GLYPH
    return float(rate) * max(0, n_labels)


def _fmt_duration(seconds: float) -> str:
    if seconds < 90:
        return f"{seconds:.0f} s"
    return f"{seconds / 60:.0f} min"


def prepare_glyphs(
    name: str,
    *,
    labels: Sequence[str] = CORE_FORMULA_LABELS,
    progress: Progress | None = None,
    source: Any | None = None,
) -> dict[str, Any]:
    """Generate and judge-verify Scrawler glyphs of ``labels`` for style ``name``.

    Returns the new ``scrawler_glyphs`` status (also saved in ``profile.json``).
    Never generates without a judge: when the judge or Scrawler is missing the
    status says what is missing and nothing is generated.
    """
    say = progress or (lambda msg: print(msg, file=sys.stderr))
    profile = load_profile(name)
    if profile is None:
        raise ProfileError(f"style '{name}' has no {PROFILE_FILE}")
    prev = dict(profile.get("scrawler_glyphs") or {})
    if glyph_reference_path(name, profile) is None and source is None:
        status = {"status": "no_reference", "reason": (profile.get("glyph_reference") or {}).get("reason")}
        _store_scrawler_status(name, profile, status)
        return status
    owns = source is None
    if source is None:
        cap = scrawler_capability()
        if not cap["spremno_za_generiranje"]:
            status = refresh_glyph_status(name, profile, save=False)
            status["status"] = status.get("status") if status.get("symbols") else "unavailable"
            status["missing"] = missing_for_scrawler(cap)
            _store_scrawler_status(name, profile, status)
            return status
        source = make_glyph_source(name, profile, warn=lambda m: say(f"warning: {m}"))
    try:
        if not getattr(source, "available", False):
            status = dict(prev)
            status.update({"status": "unavailable", "reason": getattr(source, "unavailable_reason", None)})
            _store_scrawler_status(name, profile, status)
            return status
        cached = set(getattr(source, "_symbols", {})) | set(getattr(source, "_empty_labels", set()))
        todo = [lb for lb in _supported_core(source, labels) if lb not in cached]
        if todo:
            say(f"preparing {len(todo)} formula glyph(s) in the hand of '{name}' "
                f"(Scrawler + judge, about {_fmt_duration(estimate_seconds(profile, len(todo)))}; "
                "done once, then cached)")
        t0 = time.monotonic()
        if todo and hasattr(source, "prefetch"):
            source.prefetch(todo)
        elapsed = time.monotonic() - t0
        status = _glyph_status_from_source(source, previous=prev)
        generated = int(source.summary_stats().get("generated_labels", 0)) if hasattr(source, "summary_stats") else 0
        if generated:
            status["seconds_per_glyph"] = round(elapsed / generated, 2)
            status["last_prepare_seconds"] = round(elapsed, 1)
            status["prepared_at"] = _now()
        if getattr(source, "runtime_failure", False):
            status["status"] = "failed" if not status.get("symbols") else "partial"
            status["reason"] = getattr(source, "unavailable_reason", None)
        if todo:
            say(f"formula glyphs: {status.get('symbols', 0)} ready, {len(status.get('rejected', []))} "
                f"rejected by the judge ({elapsed:.0f} s)")
    finally:
        if owns and hasattr(source, "close"):
            source.close()
    _store_scrawler_status(name, profile, status)
    return status


# --------------------------------------------------------------------------
# Summary
# --------------------------------------------------------------------------


def describe(profile: Mapping[str, Any], cap: Mapping[str, Any] | None = None) -> list[str]:
    """What the style has, what it lacks and what that gives (English lines for the CLI)."""
    cap = cap if cap is not None else scrawler_capability()
    name = profile.get("name", "?")
    out = [f"style '{name}' ({profile.get('lines', 0)} lines from {len(profile.get('sources') or [])} file(s)):"]
    ts = profile.get("text_style") or {}
    if ts.get("present"):
        out.append(f"  + text style: {ts.get('reference_lines', 0)} reference line(s)"
                   + (f", diacritics {ts.get('diacritics')}" if ts.get("diacritics") else ""))
    else:
        out.append("  - text style: none (" + (ts.get("error") or "no text-style builder ran") + ")")
    ref = profile.get("glyph_reference") or {}
    if ref.get("file"):
        how = ("by its transcription, " + str(ref.get("distinct_letters")) + " distinct letters"
               if ref.get("chosen_by") == "transcription"
               else "by shape only (no transcription; it may contain formulas or crossed-out words)")
        text = f" \"{ref.get('text')}\"" if ref.get("text") else ""
        out.append(f"  + reference line for formula glyphs: {ref.get('line_id')}{text} ({how})")
    else:
        out.append(f"  - reference line for formula glyphs: none ({ref.get('reason', 'no suitable line')})")
    own = profile.get("own_symbols") or {}
    if own.get("present"):
        state = "reviewed, used first" if own.get("reviewed") else (
            "NOT reviewed, so not used (after checking them: deepcursive style show "
            f"{name} --symbols-reviewed yes)")
        out.append(f"  + own symbols: {own.get('symbols', 0)} symbols, {own.get('variants', 0)} variants ({state})")
    else:
        out.append("  - own symbols: none (optional; scripts/mine_notes.py or 'deepcursive template' + "
                   "'build-style')")
    g = profile.get("scrawler_glyphs") or {}
    status = g.get("status")
    if status in ("ready", "partial"):
        out.append(f"  + Scrawler glyphs in this hand: {g.get('symbols', 0)} symbols verified by judge "
                   f"'{g.get('judge')}' ({len(g.get('rejected') or [])} rejected; cache {g.get('cache')})"
                   + ("" if status == "ready" else
                      f"; {g.get('core_total', 0) - g.get('core_done', 0)} core symbols still to prepare"))
    elif status == "failed":
        out.append(f"  - Scrawler glyphs: failed ({g.get('reason') or 'unknown reason'}); "
                   "formula symbols are written in the generic hand")
    elif not ref.get("file"):
        out.append("  - Scrawler glyphs: not possible without a line of prose to read the hand from; "
                   "formula symbols are written in the generic hand (add a page of running text, or "
                   f"render with --scrawler-ref FILE.npy)")
    elif cap.get("spremno_za_generiranje"):
        n = len(CORE_FORMULA_LABELS)
        out.append(f"  - Scrawler glyphs: not prepared yet; generated on the first 'render --style {name}' "
                   f"or now with 'style add ... --prepare-glyphs' (about "
                   f"{_fmt_duration(estimate_seconds(profile, n))} for {n} core symbols, once)")
    else:
        missing = missing_for_scrawler(cap) or [str(g.get("reason") or "unknown")]
        out.append("  - Scrawler glyphs: unavailable; missing " + "; ".join(missing)
                   + ". Formula symbols are written in the generic hand ("
                   + str(cap.get("naredba")) + ")")
    tr = profile.get("traits") or {}
    unit = tr.get("unit")
    parts = []
    if tr.get("slant_deg") is not None:
        parts.append(f"slant {tr['slant_deg']:+.1f} deg")
    if tr.get("x_height") is not None:
        parts.append(f"x-height {tr['x_height']:.2f} {unit}")
    if tr.get("word_gap") is not None:
        parts.append(f"word gap {tr['word_gap']:.2f} {unit} ({tr.get('word_gap_per_x_height')} x-height)")
    if tr.get("line_spacing") is not None:
        parts.append(f"line spacing {tr['line_spacing']:.2f} {unit}")
    out.append("  measured: " + (", ".join(parts) if parts else "nothing (too little ink)"))
    rd = profile.get("render") or {}
    used = [f"{k} {v}" for k, v in rd.items() if k != "layout"]
    out.append("  render --style " + str(name) + " uses: "
               + (", ".join(used) if used else "the layout defaults")
               + "; glyphs: " + " -> ".join(planned_sources(profile, cap)))
    tengine, why = text_engine_for(profile)
    out.append(f"  text: {why}" + ("" if tengine is None else
               f" (render --style {name} uses the connected-text engine; --text-engine glyphs overrides)"))
    return out


def planned_sources(profile: Mapping[str, Any], cap: Mapping[str, Any] | None = None) -> list[str]:
    cap = cap if cap is not None else scrawler_capability()
    out = []
    own = profile.get("own_symbols") or {}
    if own.get("present") and own.get("reviewed"):
        out.append("own symbols")
    g = profile.get("scrawler_glyphs") or {}
    if (profile.get("glyph_reference") or {}).get("file") and (
        cap.get("spremno_za_generiranje") or (cap.get("dostupno") and g.get("symbols"))
    ):
        out.append("Scrawler in this hand")
    out.append("generic hand")
    return out


# --------------------------------------------------------------------------
# One pipeline for `deepcursive style add` and MCP `dodaj_stil`
# --------------------------------------------------------------------------


@dataclass
class AddStyleResult:
    name: str
    lines_summary: Any = None
    text_style: Any = None
    text_style_error: str | None = None
    profile: dict[str, Any] = field(default_factory=dict)
    profile_error: str | None = None
    messages: list[str] = field(default_factory=list)

    def describe(self, cap: Mapping[str, Any] | None = None) -> list[str]:
        if not self.profile:
            return [f"style '{self.name}': no profile ({self.profile_error})"]
        return describe(self.profile, cap)


def finish_style(
    name: str,
    *,
    prepare: bool = False,
    progress: Progress | None = None,
) -> tuple[dict[str, Any] | None, str | None]:
    """Profile + optional glyph preparation after lines/text style were stored."""
    try:
        profile = build_profile(name)
    except Exception as exc:  # noqa: BLE001 - reported to the caller, the lines stay stored
        return None, f"{type(exc).__name__}: {exc}"
    try:
        if prepare:
            prepare_glyphs(name, progress=progress)
        else:
            refresh_glyph_status(name, profile)
        profile = load_profile(name) or profile
    except Exception as exc:  # noqa: BLE001
        profile = load_profile(name) or profile
        return profile, f"formula glyphs: {type(exc).__name__}: {exc}"
    return profile, None


# --------------------------------------------------------------------------
# Rendering with a profile style
# --------------------------------------------------------------------------


@dataclass
class RenderPlan:
    """What ``render --style NAME`` uses for a style with a profile."""

    writer: Any
    options: LayoutOptions
    glyph_source: Any | None = None
    owns_glyph_source: bool = False
    #: Sources in the order they are tried (for the summary).
    sources: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    #: Problems with a source the user asked for explicitly (``--strict`` fails on them).
    explicit_failures: list[str] = field(default_factory=list)
    text_engine: str | None = None
    profile: dict[str, Any] = field(default_factory=dict)
    glyph_mode: str = "bank"

    def close(self) -> None:
        if self.owns_glyph_source and self.glyph_source is not None and hasattr(self.glyph_source, "close"):
            self.glyph_source.close()


def plan_render(
    name: str,
    profile: dict[str, Any],
    *,
    seed: int = 0,
    glyph_source: str | None = None,
    scrawler_ref: str | Path | None = None,
    slant: float | None = None,
    layout: str | None = None,
    bank: Any | None = None,
    glyph_source_obj: Any | None = None,
    prepare: bool = True,
    warn: Callable[[str], None] | None = None,
    progress: Progress | None = None,
    text_engine: str | None = None,
) -> RenderPlan:
    """Writer, glyph source and layout for a style with a profile.

    Order of sources: the style's own symbols when present and reviewed, then
    Scrawler glyphs in the writer's hand (judge-verified, cached; generated on
    first use when Scrawler and the judge are installed), then the generic hand.
    ``glyph_source='bank'`` skips Scrawler, ``'scrawler'`` (or a
    ``scrawler_ref``) requires it; failures of an explicit request are listed in
    :attr:`RenderPlan.explicit_failures`. ``slant``/``layout`` given by the user
    win over the profile's measured slant and size.
    """
    from . import render as render_mod
    from .styles import StyleWriter, load_pack, merge_banks
    from .symbols import SymbolBank, SymbolBankUnavailable

    say_warn = warn or (lambda msg: print(f"warning: {msg}", file=sys.stderr))
    say = progress or (lambda msg: print(msg, file=sys.stderr))
    notes: list[str] = []
    explicit_failures: list[str] = []
    sources: list[str] = []

    # 1. Own symbols (only when reviewed).
    # The stored flag is only trusted while bank.npz is the one that was reviewed.
    own = _own_symbols_info(name, profile.get("own_symbols"))
    personal = SymbolBank({}, name=name)
    if own.get("present"):
        if own.get("reviewed"):
            try:
                personal = load_pack(name)
                sources.append(SOURCE_OWN)
            except Exception as exc:  # noqa: BLE001
                notes.append(f"own symbols of '{name}' cannot be read ({exc}); not used")
        else:
            notes.append(f"own symbols of '{name}' are not reviewed and are not used "
                         f"(deepcursive style show {name} --symbols-reviewed yes)")

    # 2. Scrawler glyphs in the writer's hand.
    want_scrawler = glyph_source != "bank"
    explicit_scrawler = glyph_source == "scrawler" or scrawler_ref is not None
    src = glyph_source_obj
    owns = False
    if src is None and want_scrawler:
        cap = scrawler_capability()
        has_ref = scrawler_ref is not None or glyph_reference_path(name, profile) is not None
        if not has_ref:
            msg = f"style '{name}' has no reference line for formula glyphs"
            (explicit_failures if explicit_scrawler else notes).append(msg + "; formulas use the generic hand")
        elif not cap["dostupno"] and not explicit_scrawler:
            notes.append("Scrawler is not installed (missing " + "; ".join(missing_for_scrawler(cap))
                         + "); formula symbols use the generic hand (" + str(cap["naredba"]) + ")")
        else:
            src = make_glyph_source(name, profile, ref=scrawler_ref, warn=say_warn)
            owns = True
            if not src.available:
                reason = src.unavailable_reason or "unavailable"
                msg = f"Scrawler glyphs unavailable ({reason}); formula symbols use the generic hand"
                (explicit_failures if explicit_scrawler else notes).append(msg)
                src.close()
                src, owns = None, False
            elif src.cache_only:
                notes.append("formula judge not installed: only already verified Scrawler glyphs are used "
                             f"({len(getattr(src, '_symbols', {}))} symbols), the rest from the generic hand")
            elif prepare and scrawler_ref is None:
                g = profile.get("scrawler_glyphs") or {}
                if g.get("status") != "ready" or g.get("cache") != src.fingerprint:
                    prepare_glyphs(name, progress=say, source=src)
                    profile.update(load_profile(name) or {})
                notes.append("symbols missing from the cache are generated while rendering "
                             f"(about {estimate_seconds(profile, 1):.0f} s each, once)")
    elif src is not None:
        explicit_scrawler = True
    if src is not None:
        sources.append(SOURCE_SCRAWLER)
    sources.append(SOURCE_GENERIC)

    # 3. Generic hand.
    try:
        generic = bank if bank is not None else render_mod.default_bank()
    except SymbolBankUnavailable:
        generic = None
        notes.append("generic bank unavailable (no MathWriting data); missing symbols are composed, "
                     "drawn procedurally or traced from the font")
    merged, origin = merge_banks(personal, generic)
    writer = StyleWriter(merged, origin, personal.name, style_seed=seed, glyph_source=src)

    # Layout: measured traits unless the user chose.
    rd = dict(profile.get("render") or {})
    layout_name = layout or DEFAULT_LAYOUT
    options = layout_preset(layout_name)
    if layout is None:
        repl: dict[str, Any] = {}
        if rd.get("font_size"):
            repl["font_size"] = float(rd["font_size"])
        if rd.get("word_gap"):
            repl["word_gap"] = float(rd["word_gap"])
        if repl:
            options = dataclasses.replace(options, **repl)
    if slant is not None:
        options = dataclasses.replace(options, slant=float(slant))
    elif layout is None and rd.get("slant") is not None:
        options = dataclasses.replace(options, slant=round(max(-30.0, min(30.0, float(rd["slant"]))), 1))
    if src is not None:
        # Scrawler glyphs already lean like the writer: the global slant (text, generic
        # fallback letters, glyph-variant choice) stays the measured one and formulas
        # get no extra shear on top of the glyphs' own lean.
        options = dataclasses.replace(options, inline_slant=0.0)

    text_engine, why = text_engine_for(profile, text_engine)
    # "text:" notes are quiet (the CLI shows them with -v); a missing text model is said once, always.
    notes.append(why if why.startswith("connected text unavailable") else f"text: {why}")
    return RenderPlan(
        writer=writer,
        options=options,
        glyph_source=src,
        owns_glyph_source=owns,
        sources=sources,
        notes=notes,
        explicit_failures=explicit_failures,
        text_engine=text_engine,
        profile=profile,
        glyph_mode="scrawler" if src is not None else "bank",
    )


def source_counts(writer: Any, coverage: Any) -> dict[str, tuple[int, int]]:
    """Distinct glyphs and uses per source (own / scrawler / generic / other)."""
    personal = getattr(writer, "personal", None)
    out: dict[str, list[int]] = {SOURCE_OWN: [0, 0], SOURCE_SCRAWLER: [0, 0],
                                 SOURCE_GENERIC: [0, 0], SOURCE_OTHER: [0, 0]}
    for cp, (kind, detail) in coverage.how.items():
        uses = int(coverage.counts.get(cp, 1))
        if kind in ("dataset", "substitute"):
            src = writer.origin_of(detail) if hasattr(writer, "origin_of") else ""
        elif kind == "composed":
            base = detail.split("+", 1)[0]
            src = writer.origin_of(base) if hasattr(writer, "origin_of") else ""
        else:
            src = None
        if src is None:
            key = SOURCE_OTHER
        elif personal is not None and src == personal:
            key = SOURCE_OWN
        elif src == "scrawler":
            key = SOURCE_SCRAWLER
        else:
            key = SOURCE_GENERIC
        out[key][0] += 1
        out[key][1] += uses
    return {k: (v[0], v[1]) for k, v in out.items()}


def format_source_counts(counts: Mapping[str, tuple[int, int]]) -> str:
    total = sum(v[1] for v in counts.values()) or 1
    parts = [f"{k} {d} distinct / {u} uses ({100.0 * u / total:.0f} %)" for k, (d, u) in counts.items()]
    return "glyph sources: " + ", ".join(parts)


def iter_profile_styles() -> Iterable[str]:
    from .paths import data_dir

    root = data_dir() / "styles"
    if root.is_dir():
        for d in sorted(root.iterdir()):
            if (d / PROFILE_FILE).is_file():
                yield d.name


__all__ = [
    "AddStyleResult",
    "CORE_FORMULA_LABELS",
    "GLYPH_REF_FILE",
    "PROFILE_FILE",
    "PROFILE_VERSION",
    "ProfileError",
    "RenderPlan",
    "build_profile",
    "choose_glyph_reference",
    "describe",
    "finish_style",
    "format_source_counts",
    "has_profile",
    "line_x_height",
    "load_profile",
    "make_glyph_source",
    "measure_traits",
    "plan_render",
    "prepare_glyphs",
    "refresh_glyph_status",
    "render_defaults",
    "save_profile",
    "scrawler_capability",
    "set_symbols_reviewed",
    "source_counts",
    "text_engine_for",
    "text_model_missing",
]
