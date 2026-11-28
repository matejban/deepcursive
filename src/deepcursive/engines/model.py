"""Neural formula engine: autoregressive LaTeX -> ink model with judge verification.

Each formula is sampled in a single batch of ``samples`` (default 8) candidates
on CPU by default (configurable via ``--device`` or ``DEEPCURSIVE_FORMULA_DEVICE``)
using :func:`deepcursive.model.train.sample_formulas`. To stop runaway samples
early without retraining:

* The per-formula ink token cap is derived from the LaTeX token length:
  ``min(max_ink_len, 16 * len(latex_tokens) + 64)``. On ``data/prepared/v2``,
  this covers 99.996% of ``train`` (229,863 formulas), 99.994% of ``valid``,
  and 100.0% of ``test`` while cutting the ceiling 3-12x for short formulas.
* During autoregressive decoding (for :class:`InkTransformer`) and again before
  judge verification, any candidate with a single stroke wider than 1.5x the
  mathtext reference width (with a short-formula floor) or ink escaping far
  outside the mathtext bounding box is aborted/rejected and never sent to the
  judge.

When verification is enabled (default ``"on"``), a persistent formula-recognition
judge (TexTeller in ``.venv-eval``) reads rasterized candidates in batches of 4
and stops as soon as a batch yields a candidate with CER <= ``cer_threshold``
(default ``0.0``). Among passing candidates tied for lowest CER, style selection
picks the candidate whose slant and placed symbol size/width are closest to the
page target slant and mathtext reference geometry (breaking ties by candidate
index).

Optionally (``split_long="on"``), formulas that fail as a whole or exceed the
reliable whole-formula length can be split at top-level relations, binary
operators, and wide spaces into pieces of up to ~20 tokens, each rendered and
verified independently with mathtext fallback per piece, then stitched onto a
shared baseline using mathtext ink-to-ink spacing.

Any formula that cannot be rendered reliably raises :class:`UnsupportedFormula`
so the layout falls back to :class:`MathtextEngine` cleanly.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

from ..bench import rewrite_for_model
from ..displaymath import top_level_breaks
from ..eval.continuation import slant_deg
from ..eval.judges import Judge, JudgeError, TexTellerJudge, eval_env_available
from ..eval.metrics import score_formula
from ..eval.runner import DEFAULT_RASTER_CONFIG, load_raster_config
from ..eval.systems import _TrackingCodec
from ..ink import FormulaInk, Stroke
from ..model.inkcode import InkCodec, stroke_scale
from ..model.latex_tokens import LatexVocab, tokenize
from ..paths import data_dir
from ..raster import rasterize
from .base import FormulaEngine, UnsupportedFormula
from .mathtext import MARKERS, layout_formula

ENV_CHECKPOINT = "DEEPCURSIVE_FORMULA_CHECKPOINT"
ENV_DEVICE = "DEEPCURSIVE_FORMULA_DEVICE"
DEFAULT_DEVICE = "cpu"
DEFAULT_SAMPLES = 8
DEFAULT_CHECKPOINT_REL = Path("runs") / "full-v2-s" / "last.pt"
# Best measured model first (1,000 MathWriting formulas, TexTeller judge):
# M without synthetic data CER 0.029 / 0 unfinished, S without synthetic 0.038.
BEST_CHECKPOINT_REL = Path("runs") / "full-v2-m-nosynth" / "last.pt"
# Same weights as BEST_CHECKPOINT_REL, published on Hugging Face (``deepcursive download-models``).
HUB_CHECKPOINT_REL = Path("models") / "formula-m-nosynth" / "model.safetensors"
PREFERRED_CHECKPOINT_REL = Path("runs") / "abl-s-nosynth" / "last.pt"
FALLBACK_M_CHECKPOINT_REL = Path("runs") / "full-v2-m" / "last.pt"
DEFAULT_CACHE_REL = Path("cache") / "formula-model"

# Dynamic ink token cap: min(max_ink_len, INK_TOKENS_PER_LATEX * L + INK_TOKENS_BASE).
# Calibrated on data/prepared/v2: covers 99.996% train, 99.994% valid, 100.0% test.
INK_TOKENS_PER_LATEX = 16
INK_TOKENS_BASE = 64

# Experimental top-level splitting defaults.
DEFAULT_SPLIT_MAX_TOKENS = 20
DEFAULT_SPLIT_DIRECT_MAX_TOKENS = 80

# Canonical fallback reason keys reported in verbose summaries and tests.
REASON_OUT_OF_VOCAB = "out_of_vocab"
REASON_TOO_LONG = "too_long"
REASON_NO_CANDIDATE_PASSED = "no_candidate_passed"
REASON_JUDGE_UNAVAILABLE = "judge_unavailable"

_CACHE_VERSION = 2
_GEOM_VERSION = 2


@dataclass(frozen=True)
class CandidateBounds:
    """Geometry limits in model units (1 unit ~= 1 median symbol size) for runaway rejection."""

    max_stroke_x: float
    max_stroke_diag: float
    max_stroke_arc: float
    max_ink_w: float
    max_ink_h: float

    def as_tuple(self) -> tuple[float, float, float, float, float]:
        return (
            self.max_stroke_x,
            self.max_stroke_diag,
            self.max_stroke_arc,
            self.max_ink_w,
            self.max_ink_h,
        )


def resolve_checkpoint_path(checkpoint: str | Path | None = None) -> Path:
    """Resolve the model checkpoint path from argument, env var, or data dir.

    Order of precedence:
    1. explicit ``checkpoint`` argument
    2. ``DEEPCURSIVE_FORMULA_CHECKPOINT`` environment variable
    3. ``$DEEPCURSIVE_DATA/runs/full-v2-m-nosynth/last.pt`` if it exists (best)
    4. ``$DEEPCURSIVE_DATA/models/formula-m-nosynth/model.safetensors`` if it
       exists (the same model from Hugging Face, ``deepcursive download-models``)
    5. ``$DEEPCURSIVE_DATA/runs/abl-s-nosynth/last.pt`` if it exists
    6. ``$DEEPCURSIVE_DATA/runs/full-v2-s/last.pt`` if it exists
    7. ``$DEEPCURSIVE_DATA/runs/full-v2-m/last.pt`` if it exists
    8. ``$DEEPCURSIVE_DATA/runs/full-v2-s/last.pt`` (default path)
    """
    if checkpoint is not None:
        return Path(checkpoint).expanduser()
    env = os.environ.get(ENV_CHECKPOINT, "").strip()
    if env:
        return Path(env).expanduser()
    root = data_dir()
    best = root / BEST_CHECKPOINT_REL
    if best.is_file():
        return best
    hub = root / HUB_CHECKPOINT_REL
    if hub.is_file() and (hub.parent / "config.json").is_file():
        return hub
    preferred = root / PREFERRED_CHECKPOINT_REL
    if preferred.is_file():
        return preferred
    default = root / DEFAULT_CHECKPOINT_REL
    if default.is_file():
        return default
    fallback_m = root / FALLBACK_M_CHECKPOINT_REL
    if fallback_m.is_file():
        return fallback_m
    return default


def resolve_device(device: str | None = None) -> str:
    """Resolve torch device: explicit arg > ``DEEPCURSIVE_FORMULA_DEVICE`` > ``'cpu'``."""
    if device is not None and str(device).strip():
        return str(device).strip()
    env = os.environ.get(ENV_DEVICE, "").strip()
    if env:
        return env
    return DEFAULT_DEVICE


def dynamic_max_ink_len(model_latex: str, ceiling: int = 1024) -> int:
    """Upper bound on generated ink tokens derived from LaTeX token length."""
    n_tok = max(1, len(tokenize(model_latex)))
    return max(2, min(int(ceiling), INK_TOKENS_PER_LATEX * n_tok + INK_TOKENS_BASE))


def _file_fingerprint(path: Path) -> str:
    """Short SHA-256 content digest of a checkpoint file."""
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()[:16]


def _default_cache_dir() -> Path | None:
    """Return ``$DEEPCURSIVE_DATA/cache/formula-model`` iff ``$DEEPCURSIVE_DATA`` exists."""
    root = data_dir()
    if not root.is_dir():
        return None
    return root / DEFAULT_CACHE_REL


def _safe_load_raster_config() -> dict[str, Any]:
    try:
        return load_raster_config()
    except OSError:
        return dict(DEFAULT_RASTER_CONFIG)


def _reference_geometry(
    latex: str,
) -> tuple[tuple[float, float, float, float], float | None] | None:
    """Visible glyph + rule ink bbox and median symbol size from mathtext layout (em, y down).

    Uses ``inline=False`` because the formula model was trained on MathWriting
    formulas where big operators and fractions follow display-style layout.
    """
    try:
        layout = layout_formula(latex, inline=False)
    except UnsupportedFormula:
        return None
    boxes: list[tuple[float, float, float, float]] = []
    sym_sizes: list[float] = []
    for glyph in layout.glyphs:
        if glyph.codepoint in MARKERS:
            continue
        box = glyph.box()
        if box is not None:
            boxes.append(box)
            sz = max(box[2] - box[0], box[3] - box[1])
            if sz >= 0.25:
                sym_sizes.append(sz)
    boxes.extend(layout.rules)
    if not boxes:
        return None
    bbox = (
        min(b[0] for b in boxes),
        min(b[1] for b in boxes),
        max(b[2] for b in boxes),
        max(b[3] for b in boxes),
    )
    med_sym = float(np.median(sym_sizes)) if sym_sizes else None
    return bbox, med_sym


def compute_candidate_bounds(
    ref_geom: tuple[tuple[float, float, float, float], float | None] | None,
) -> CandidateBounds | None:
    """Derive model-unit runaway rejection bounds from mathtext reference geometry.

    In model units, 1 unit corresponds to one median symbol size (``ref_sym``
    in mathtext em units, falling back to 0.65 em). A candidate is rejected if:

    * any single stroke's horizontal span exceeds ``1.5 * W_ref`` (floor 3.0 u
      for tiny 1-2 character formulas), or its diagonal exceeds
      ``1.5 * max(W_ref, H_ref)`` (floor 3.0 u), or its arc length exceeds
      ``2.5 * max(W_ref, H_ref)`` (floor 6.0 u); or
    * the total ink bounding box escapes far beyond mathtext's reference box
      (width > ``max(2.5 * W_ref, W_ref + 3.0, 4.0)`` or
      height > ``max(3.0 * H_ref, H_ref + 3.0, 4.0)``).
    """
    if ref_geom is None:
        return None
    (r_xmin, r_ymin, r_xmax, r_ymax), ref_sym = ref_geom
    r_w = max(0.0, r_xmax - r_xmin)
    r_h = max(0.0, r_ymax - r_ymin)
    if r_w < 0.05 and r_h < 0.05:
        return None
    unit_sym = ref_sym if (ref_sym is not None and ref_sym > 0.20) else 0.65
    w_ref = r_w / unit_sym
    h_ref = r_h / unit_sym
    max_dim = max(w_ref, h_ref)
    return CandidateBounds(
        max_stroke_x=max(1.5 * w_ref, 3.0),
        max_stroke_diag=max(1.5 * max_dim, 3.0),
        max_stroke_arc=max(2.5 * max_dim, 6.0),
        max_ink_w=max(2.5 * w_ref, w_ref + 3.0, 4.0),
        max_ink_h=max(3.0 * h_ref, h_ref + 3.0, 4.0),
    )


def is_runaway_strokes(strokes: Sequence[Stroke], bounds: CandidateBounds | None) -> bool:
    """Return True if decoded model-unit ``strokes`` violate runaway ``bounds``."""
    if bounds is None:
        return False
    clean = [np.asarray(s, dtype=np.float64) for s in strokes if len(s) > 0]
    if not clean:
        return True
    pts = np.concatenate(clean, axis=0)
    ink_w = float(pts[:, 0].max() - pts[:, 0].min())
    ink_h = float(pts[:, 1].max() - pts[:, 1].min())
    if ink_w > bounds.max_ink_w or ink_h > bounds.max_ink_h:
        return True
    for s in clean:
        dx = float(s[:, 0].max() - s[:, 0].min())
        dy = float(s[:, 1].max() - s[:, 1].min())
        if dx > bounds.max_stroke_x:
            return True
        if math.hypot(dx, dy) > bounds.max_stroke_diag:
            return True
        if len(s) > 1:
            arc = float(np.hypot(*np.diff(s, axis=0).T).sum())
            if arc > bounds.max_stroke_arc:
                return True
    return False


def place_model_ink(
    strokes: Sequence[Stroke],
    latex: str,
    *,
    ref_geom: tuple[tuple[float, float, float, float], float | None] | None = None,
    _ref_provided: bool = False,
) -> FormulaInk:
    """Scale and baseline-align model-unit strokes into em-unit :class:`FormulaInk`.

    Uses the visible ink bounding box of mathtext's layout of ``latex`` as the
    primary height and baseline-proportion reference, clamped softly against
    the ratio of mathtext's median glyph size to the model's filtered median
    stroke size (:func:`stroke_scale`). This prevents tall descenders from
    shrinking inline formulas and prevents compact handwritten fractions from
    blowing up surrounding letters, while keeping single-line symbols,
    subscripts, superscripts, and fractions on the baseline (``y = 0``).

    Flat formulas (reference height < 0.30 em or model aspect < 0.05) scale by
    width instead of height and center vertically on the reference midpoint.
    If mathtext cannot lay out ``latex``, falls back to scaling by
    ``stroke_scale`` centered on the math axis.
    """
    clean = [np.asarray(s, dtype=np.float32) for s in strokes if len(s) > 0]
    if not clean:
        return FormulaInk(strokes=[], width=0.0, height=0.0, depth=0.0)

    pts = np.concatenate(clean, axis=0)
    m_xmin, m_ymin = float(pts[:, 0].min()), float(pts[:, 1].min())
    m_xmax, m_ymax = float(pts[:, 0].max()), float(pts[:, 1].max())
    m_w = max(0.0, m_xmax - m_xmin)
    m_h = max(0.0, m_ymax - m_ymin)
    model_sym = stroke_scale(clean)

    if not _ref_provided:
        ref_geom = _reference_geometry(latex)
    if ref_geom is not None:
        (r_xmin, r_ymin, r_xmax, r_ymax), ref_sym = ref_geom
        r_w = max(0.0, r_xmax - r_xmin)
        r_h = max(0.0, r_ymax - r_ymin)
        is_flat = r_h < 0.30 or m_h <= 1e-4 or (m_w > 1e-4 and m_h < 0.05 * m_w)
        if is_flat:
            if r_w > 1e-4 and m_w > 1e-4:
                scale = r_w / m_w
            else:
                scale = 0.65 / model_sym if model_sym > 1e-4 else 0.65
            y_off = 0.5 * (r_ymin + r_ymax) - scale * 0.5 * (m_ymin + m_ymax)
        else:
            scale = r_h / m_h
            if len(clean) >= 3 and ref_sym is not None and ref_sym > 0.20 and model_sym > 1e-4:
                scale_sym = ref_sym / model_sym
                scale = max(0.80 * scale_sym, min(1.20 * scale_sym, scale))
            if r_ymin <= 0.0 <= r_ymax:
                frac_above = -r_ymin / r_h
                y_off = -scale * (m_ymin + frac_above * m_h)
            else:
                y_off = 0.5 * (r_ymin + r_ymax) - scale * 0.5 * (m_ymin + m_ymax)
    else:
        scale = 0.65 / model_sym if model_sym > 1e-4 else 0.65
        # Center on typical math axis (-0.32 em above baseline).
        y_off = -0.32 - scale * 0.5 * (m_ymin + m_ymax)

    x_off = -scale * m_xmin
    k = np.float32(scale)
    shift = np.array([x_off, y_off], dtype=np.float32)
    placed = [(s * k + shift).astype(np.float32) for s in clean]

    p_pts = np.concatenate(placed, axis=0)
    width = max(0.0, float(p_pts[:, 0].max()))
    height = max(0.0, float(-p_pts[:, 1].min()))
    depth = max(0.0, float(p_pts[:, 1].max()))
    return FormulaInk(strokes=placed, width=width, height=height, depth=depth)


def candidate_style_cost(
    strokes: Sequence[Stroke],
    latex: str,
    *,
    target_slant: float | None = None,
    ref_geom: tuple[tuple[float, float, float, float], float | None] | None = None,
) -> tuple[float, FormulaInk]:
    """Score how well a candidate matches target slant and mathtext symbol size/width.

    Lower is better. Returns ``(cost, placed_ink)``.
    """
    placed = place_model_ink(strokes, latex, ref_geom=ref_geom, _ref_provided=True)
    slant_cost = 0.0
    if target_slant is not None:
        sl = slant_deg(strokes)
        if math.isfinite(sl):
            # 10 deg deviation ~= 1.0 unit of cost (comparable to ~e^1 size mismatch).
            slant_cost = abs(sl - target_slant) / 10.0
        else:
            # Penalize unmeasurable slant relative to a measured match; ties when all are NaN.
            slant_cost = 1.0

    size_cost = 0.0
    if ref_geom is not None and placed.strokes:
        (r_xmin, _, r_xmax, _), ref_sym = ref_geom
        r_w = max(0.0, r_xmax - r_xmin)
        placed_sym = stroke_scale(placed.strokes)
        if ref_sym is not None and ref_sym > 0.20 and placed_sym > 1e-4:
            size_cost += abs(math.log(placed_sym / ref_sym))
        if r_w > 0.15 and placed.width > 1e-4:
            size_cost += 0.5 * abs(math.log(placed.width / r_w))

    return slant_cost + size_cost, placed


# -- Top-level formula splitting & horizontal stitching --------------------

_BREAK_PRIORITY = {"space": 0, "relation": 1, "binary": 2}


def _model_token_len(latex: str) -> int:
    return len(tokenize(rewrite_for_model(latex)))


def _ends_with_dangling_script(latex: str) -> bool:
    """Return True if ``latex`` ends with an unescaped ``_`` or ``^``."""
    stripped = latex.rstrip()
    if not stripped or stripped[-1] not in ("_", "^"):
        return False
    backslashes = 0
    idx = len(stripped) - 2
    while idx >= 0 and stripped[idx] == "\\":
        backslashes += 1
        idx -= 1
    return (backslashes % 2) == 0


def split_formula_latex(
    latex: str,
    *,
    max_tokens: int = DEFAULT_SPLIT_MAX_TOKENS,
    force_split: bool = False,
) -> list[tuple[str, str]]:
    """Split ``latex`` at top-level spaces, relations, and binary operators.

    Never cuts inside braces, ``\\left...\\right``, parentheses, environments,
    command arguments (via :func:`deepcursive.displaymath.top_level_breaks`),
    or immediately after a subscript/superscript operator (``_`` / ``^``).
    Returns a list of ``(piece_latex, sep_before)`` pairs where ``sep_before``
    is ``""`` for operator splits (operator kept at the start of the right
    piece) or the wide-space command (``\\quad`` / ``\\qquad``) dropped between
    pieces.
    """
    text = latex.strip()
    if not text:
        return []
    total_toks = _model_token_len(text)
    if not force_split and total_toks <= max_tokens:
        return [(text, "")]

    breaks = [b for b in top_level_breaks(text) if b.kind in _BREAK_PRIORITY]
    if not breaks:
        return [(text, "")]

    # Score candidate split points: prefer space > relation > binary, then
    # balance left/right token counts closest to the midpoint.
    best_choice: tuple[int, int, str, str, str] | None = None
    for br in breaks:
        if br.kind == "space":
            left = text[: br.start].strip()
            right = text[br.end :].strip()
            sep = text[br.start : br.end].strip()
        else:
            left = text[: br.start].strip()
            right = text[br.start :].strip()
            sep = ""
        if not left or not right or _ends_with_dangling_script(left):
            continue
        l_toks = _model_token_len(left)
        r_toks = _model_token_len(right)
        if l_toks == 0 or r_toks == 0:
            continue
        balance = abs(l_toks - r_toks)
        key = (_BREAK_PRIORITY[br.kind], balance)
        if best_choice is None or key < (best_choice[0], best_choice[1]):
            best_choice = (key[0], key[1], left, right, sep)

    if best_choice is None:
        return [(text, "")]

    _, _, left, right, sep = best_choice
    left_parts = split_formula_latex(left, max_tokens=max_tokens, force_split=False)
    right_parts = split_formula_latex(right, max_tokens=max_tokens, force_split=False)
    if right_parts and sep:
        first_r, _ = right_parts[0]
        right_parts[0] = (first_r, sep)
    return left_parts + right_parts


def _mathtext_ink_span(latex: str) -> tuple[float, float] | None:
    """Visible ``(xmin, xmax)`` in em units from mathtext layout, or ``None``."""
    ref = _reference_geometry(latex)
    if ref is None:
        return None
    (xmin, _, xmax, _), _ = ref
    return xmin, xmax


def _piece_gap_em(left_latex: str, right_latex: str, sep_latex: str = "") -> float:
    """Ink-to-ink horizontal gap (em) between adjacent pieces from mathtext layout."""
    default_gap = 2.0 if sep_latex == r"\qquad" else (1.0 if sep_latex == r"\quad" else 0.30)
    min_gap = 1.6 if sep_latex == r"\qquad" else (0.8 if sep_latex == r"\quad" else 0.14)
    l_span = _mathtext_ink_span(left_latex)
    r_span = _mathtext_ink_span(right_latex)
    combined = f"{left_latex} {sep_latex} {right_latex}" if sep_latex else f"{left_latex} {right_latex}"
    c_span = _mathtext_ink_span(combined)
    if l_span is None or r_span is None or c_span is None:
        return default_gap
    l_w = l_span[1] - l_span[0]
    r_w = r_span[1] - r_span[0]
    c_w = c_span[1] - c_span[0]
    gap = c_w - l_w - r_w
    if not math.isfinite(gap):
        return default_gap
    return max(min_gap, min(gap, 3.5))


def stitch_formula_pieces(
    piece_inks: Sequence[FormulaInk],
    piece_specs: Sequence[tuple[str, str]],
) -> FormulaInk:
    """Place pieces horizontally on the shared baseline ``y = 0`` with mathtext gaps."""
    all_strokes: list[Stroke] = []
    cursor_x = 0.0
    prev_latex: str | None = None
    for ink, (piece_latex, sep_before) in zip(piece_inks, piece_specs):
        clean = [np.asarray(s, dtype=np.float32) for s in ink.strokes if len(s) > 0]
        if prev_latex is not None:
            cursor_x += _piece_gap_em(prev_latex, piece_latex, sep_before)
        if clean:
            pts = np.concatenate(clean, axis=0)
            xmin = float(pts[:, 0].min())
            xmax = float(pts[:, 0].max())
            shift = np.array([cursor_x - xmin, 0.0], dtype=np.float32)
            for s in clean:
                all_strokes.append((s + shift).astype(np.float32))
            cursor_x += max(0.0, xmax - xmin)
        else:
            cursor_x += max(0.0, float(ink.width))
        prev_latex = piece_latex

    if not all_strokes:
        return FormulaInk(strokes=[], width=0.0, height=0.0, depth=0.0)
    pts = np.concatenate(all_strokes, axis=0)
    width = max(0.0, float(pts[:, 0].max()))
    height = max(0.0, float(-pts[:, 1].min()))
    depth = max(0.0, float(pts[:, 1].max()))
    return FormulaInk(strokes=all_strokes, width=width, height=height, depth=depth)


def _supports_abort_bounds(model: Any) -> bool:
    """Return True if ``model.generate`` accepts an ``abort_bounds`` keyword argument."""
    try:
        sig = inspect.signature(model.generate)
    except (TypeError, ValueError):
        return False
    return "abort_bounds" in sig.parameters


def _is_finite_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val)


def _validate_cached_strokes(raw_strokes: Any) -> list[np.ndarray] | None:
    """Validate and convert cached JSON strokes into non-empty finite float32 arrays."""
    if not isinstance(raw_strokes, list) or not raw_strokes:
        return None
    out: list[np.ndarray] = []
    for raw_stroke in raw_strokes:
        if not isinstance(raw_stroke, list) or not raw_stroke:
            return None
        for pt in raw_stroke:
            if not isinstance(pt, list) or len(pt) != 2:
                return None
            if not (_is_finite_number(pt[0]) and _is_finite_number(pt[1])):
                return None
        arr = np.asarray(raw_stroke, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[0] < 1 or arr.shape[1] != 2 or not np.all(np.isfinite(arr)):
            return None
        out.append(arr)
    return out


def _extract_judge_identity(judge: Any) -> dict[str, Any]:
    """Return a deterministic, JSON-serializable identity dict for a judge."""
    ident: dict[str, Any] = {
        "name": str(getattr(judge, "name", None) or type(judge).__name__),
    }
    backend = getattr(judge, "backend", None)
    if backend is not None:
        ident["backend"] = str(backend)

    for attr in ("version", "model_id", "model_path", "checkpoint", "checkpoint_path"):
        val = getattr(judge, attr, None)
        if val is not None:
            ident[attr] = str(val)

    extra_args = getattr(judge, "_extra_args", None)
    if isinstance(extra_args, Sequence) and not isinstance(extra_args, (str, bytes)):
        args_list = [str(a) for a in extra_args]
        if "model_id" not in ident:
            for i, arg in enumerate(args_list):
                if arg == "--model-id" and i + 1 < len(args_list):
                    ident["model_id"] = args_list[i + 1]
                    break
                if arg.startswith("--model-id="):
                    ident["model_id"] = arg.split("=", 1)[1]
                    break
        filtered: list[str] = []
        skip_next = False
        for arg in args_list:
            if skip_next:
                skip_next = False
                continue
            if arg == "--device":
                skip_next = True
                continue
            if arg.startswith("--device=") or arg == "--local-files-only":
                continue
            filtered.append(arg)
        if filtered:
            ident["args"] = filtered

    custom_cmd = getattr(judge, "_custom_command", None)
    if isinstance(custom_cmd, Sequence) and not isinstance(custom_cmd, (str, bytes)):
        ident["command"] = [str(c) for c in custom_cmd]

    return ident


def _default_judge_identity() -> dict[str, Any]:
    """Identity matching the lazily constructed default ``TexTellerJudge(device='cpu')``."""
    sig = inspect.signature(TexTellerJudge.__init__)
    model_id = str(sig.parameters["model_id"].default)
    max_new_tokens = int(sig.parameters["max_new_tokens"].default)
    use_onnx = bool(sig.parameters["use_onnx"].default)
    trim_border = bool(sig.parameters["trim_border"].default)
    remove_style = bool(sig.parameters["remove_style"].default)
    strip_delimiters = bool(sig.parameters["strip_delimiters"].default)
    args = ["--model-id", model_id, "--max-new-tokens", str(max_new_tokens)]
    if not use_onnx:
        args.append("--no-onnx")
    if not trim_border:
        args.append("--no-trim-border")
    if not remove_style:
        args.append("--keep-style")
    if not strip_delimiters:
        args.append("--keep-delimiters")
    return {
        "name": "texteller",
        "backend": "texteller",
        "model_id": model_id,
        "args": args,
    }


class ModelEngine:
    """``FormulaEngine`` backed by a trained LaTeX -> ink transformer and judge."""

    name = "model"
    supports_inline = True

    def __init__(
        self,
        checkpoint: str | Path | None = None,
        *,
        samples: int = DEFAULT_SAMPLES,
        verify: str = "on",
        cer_threshold: float = 0.0,
        temperature: float = 0.7,
        top_p: float = 0.95,
        max_ink_len: int = 1024,
        dynamic_ink_cap: bool = True,
        bounds_guard: bool = True,
        device: str | None = None,
        judge: Judge | None = None,
        judge_factory: Callable[[], Judge] | None = None,
        cache_dir: str | Path | None = None,
        use_cache: bool = True,
        raster_config: Mapping[str, Any] | None = None,
        warn: Callable[[str], None] | None = None,
        target_slant: float | None = None,
        inline_slant_factor: float = 0.0,
        style_select: bool = True,
        split_long: str = "off",
        split_max_tokens: int = DEFAULT_SPLIT_MAX_TOKENS,
        split_direct_max_tokens: int = DEFAULT_SPLIT_DIRECT_MAX_TOKENS,
        fallback_engine: FormulaEngine | None = None,
        # Optional pre-loaded components (used in unit tests without weights).
        model: Any | None = None,
        codec: InkCodec | None = None,
        vocab: LatexVocab | None = None,
        checkpoint_id: str | None = None,
    ) -> None:
        if samples < 1:
            raise ValueError(f"samples must be >= 1, got {samples}")
        if verify not in ("on", "off"):
            raise ValueError(f"verify must be 'on' or 'off', got {verify!r}")
        if cer_threshold < 0.0:
            raise ValueError(f"cer_threshold must be >= 0.0, got {cer_threshold}")
        if split_long not in ("on", "off"):
            raise ValueError(f"split_long must be 'on' or 'off', got {split_long!r}")
        if split_max_tokens < 2:
            raise ValueError(f"split_max_tokens must be >= 2, got {split_max_tokens}")

        self.samples = int(samples)
        self.verify = verify
        self.cer_threshold = float(cer_threshold)
        self.temperature = float(temperature)
        self.top_p = float(top_p)
        self.max_ink_len = int(max_ink_len)
        self.dynamic_ink_cap = bool(dynamic_ink_cap)
        self.bounds_guard = bool(bounds_guard)
        self.target_slant = float(target_slant) if target_slant is not None else None
        self.inline_slant_factor = float(inline_slant_factor)
        self.style_select = bool(style_select)
        self.split_long = split_long
        self.split_max_tokens = int(split_max_tokens)
        self.split_direct_max_tokens = int(split_direct_max_tokens)
        self.fallback_engine = fallback_engine
        self.warn = warn or (lambda msg: print(f"warning: {msg}", file=sys.stderr))
        self.raster_config = dict(raster_config) if raster_config is not None else _safe_load_raster_config()

        resolved_device = resolve_device(device)
        if model is not None and codec is not None and vocab is not None:
            self.checkpoint_path: Path | None = Path(checkpoint) if checkpoint is not None else None
            self.model = model
            self.codec = codec
            self.vocab = vocab
            self.device_name = resolved_device
            self.checkpoint_fingerprint = checkpoint_id or "in-memory"
        else:
            from ..model.train import load_checkpoint_model, pick_device

            ckpt_path = resolve_checkpoint_path(checkpoint)
            if ckpt_path.is_dir() and (ckpt_path / "model.safetensors").is_file():
                ckpt_path = ckpt_path / "model.safetensors"
            if not ckpt_path.is_file():
                raise FileNotFoundError(
                    f"formula model checkpoint not found: {ckpt_path} "
                    "(run 'deepcursive download-models' to fetch it from Hugging Face)"
                )
            torch_device = pick_device(resolved_device)
            loaded_model, loaded_codec, loaded_vocab, _ = load_checkpoint_model(ckpt_path, device=torch_device)
            self.checkpoint_path = ckpt_path
            self.model = loaded_model
            self.codec = loaded_codec
            self.vocab = loaded_vocab
            self.device_name = torch_device.type
            self.checkpoint_fingerprint = checkpoint_id or _file_fingerprint(ckpt_path)

        self._model_supports_abort_bounds = _supports_abort_bounds(self.model)

        self._judge: Judge | None = judge
        self._owns_judge: bool = False
        self._judge_factory = judge_factory
        self._judge_from_factory: bool = judge is None and judge_factory is not None
        self._judge_unavailable: bool = False
        self._judge_warned: bool = False

        if not use_cache:
            self.cache_dir: Path | None = None
        elif cache_dir is not None:
            self.cache_dir = Path(cache_dir)
        else:
            self.cache_dir = _default_cache_dir()

        # Per-engine accounting and timing statistics.
        self.model_count: int = 0
        self.model_split_count: int = 0
        self.split_pieces_model: int = 0
        self.split_pieces_total: int = 0
        self.cache_hits: int = 0
        self.fallback_reasons: Counter[str] = Counter()
        self.sample_seconds: float = 0.0
        self.judge_seconds: float = 0.0
        self.sampled_formulas: int = 0
        self.judge_batches: int = 0
        self.judge_images: int = 0
        self.geometry_rejected: int = 0
        self.unfinished_rejected: int = 0

    def stats_summary(self) -> dict[str, Any]:
        """Return formula counts, timing, judge calls, and fallback reasons."""
        return {
            "model": self.model_count,
            "model_split": self.model_split_count,
            "split_pieces_model": self.split_pieces_model,
            "split_pieces_total": self.split_pieces_total,
            "mathtext": sum(self.fallback_reasons.values()),
            "cache_hits": self.cache_hits,
            "reasons": dict(self.fallback_reasons),
            "sample_seconds": round(self.sample_seconds, 4),
            "judge_seconds": round(self.judge_seconds, 4),
            "sampled_formulas": self.sampled_formulas,
            "judge_batches": self.judge_batches,
            "judge_images": self.judge_images,
            "geometry_rejected": self.geometry_rejected,
            "unfinished_rejected": self.unfinished_rejected,
        }

    def close(self) -> None:
        """Close the persistent judge worker if owned by this engine."""
        if self._owns_judge and self._judge is not None and hasattr(self._judge, "close"):
            try:
                self._judge.close()  # type: ignore[attr-defined]
            finally:
                self._judge = None
                self._owns_judge = False

    def __enter__(self) -> ModelEngine:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    # -- Style target & LaTeX preparation ----------------------------------

    def _effective_target_slant(self, *, inline: bool) -> float | None:
        if self.target_slant is None:
            return None
        if inline and self.inline_slant_factor and self.target_slant != 0.0:
            # Layout shears inline formulas by ``tan(target_slant) * inline_slant_factor``
            # after engine.render(); aim for the pre-shear angle so placed ink matches.
            added = math.degrees(math.atan(math.tan(math.radians(self.target_slant)) * self.inline_slant_factor))
            return self.target_slant - added
        return self.target_slant

    def _prepare_latex(self, latex: str) -> tuple[str | None, str | None]:
        """Return ``(model_latex, failure_reason)`` for ``latex``."""
        rewritten = rewrite_for_model(latex)
        rew_toks = tokenize(rewritten)
        if rew_toks and not self.vocab.unknown_tokens(rewritten):
            chosen = rewritten
        else:
            raw_toks = tokenize(latex)
            if raw_toks and not self.vocab.unknown_tokens(latex):
                chosen = latex
            else:
                return None, REASON_OUT_OF_VOCAB

        encoded = self.vocab.encode(chosen)
        max_latex_len = int(self.model.config.max_latex_len)
        if len(encoded) > max_latex_len:
            return None, REASON_TOO_LONG
        return chosen, None

    def _ink_max_len(self, model_latex: str) -> int:
        if self.dynamic_ink_cap:
            return dynamic_max_ink_len(model_latex, ceiling=self.max_ink_len)
        return self.max_ink_len

    def _judge_identity(self) -> dict[str, Any] | None:
        if self.verify == "off":
            return None
        if self._judge_from_factory:
            # Keep key stable across lazy factory initialization so warm-cache
            # runs never need to instantiate the judge factory.
            return {"name": "factory"}
        if self._judge is not None:
            return _extract_judge_identity(self._judge)
        return _default_judge_identity()

    def _cache_path(
        self,
        latex: str,
        model_latex: str,
        formula_seed: int,
        *,
        inline: bool = False,
        split_mode: str = "off",
    ) -> Path | None:
        if self.cache_dir is None:
            return None
        eff_slant = self._effective_target_slant(inline=inline) if self.style_select else None
        payload = {
            "v": _CACHE_VERSION,
            "geom_v": _GEOM_VERSION,
            "checkpoint": self.checkpoint_fingerprint,
            "latex": latex,
            "model_latex": model_latex,
            "seed": formula_seed,
            "samples": self.samples,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "max_ink_len": self.max_ink_len,
            "dynamic_ink_cap": self.dynamic_ink_cap,
            "bounds_guard": self.bounds_guard,
            "verify": self.verify,
            "cer_threshold": self.cer_threshold,
            "judge": self._judge_identity(),
            "raster_config": dict(self.raster_config),
            "device": self.device_name,
            "style_select": self.style_select,
            "target_slant": None if eff_slant is None else round(eff_slant, 4),
            "split_mode": split_mode,
            "split_max_tokens": self.split_max_tokens if split_mode == "on" else None,
        }
        digest = hashlib.sha256(
            json.dumps(
                payload,
                sort_keys=True,
                ensure_ascii=False,
                separators=(",", ":"),
                default=str,
            ).encode("utf-8")
        ).hexdigest()
        return self.cache_dir / f"{digest[:32]}.json"

    def _read_cache(self, path: Path | None, *, allow_split: bool = False) -> dict[str, Any] | None:
        if path is None or not path.is_file():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError, UnicodeDecodeError):
            return None
        if not isinstance(data, dict):
            return None
        status = data.get("status")
        allowed = ("ok", "ok_split", "fallback") if allow_split else ("ok", "fallback")
        if status not in allowed:
            return None
        if status == "fallback":
            reason = data.get("reason")
            if not isinstance(reason, str) or not reason.strip():
                return None
            return {"status": "fallback", "reason": reason}

        for key in ("width", "height", "depth"):
            if key not in data or not _is_finite_number(data[key]) or float(data[key]) < 0.0:
                return None
        strokes = _validate_cached_strokes(data.get("strokes"))
        if strokes is None:
            return None
        parsed: dict[str, Any] = {
            "status": status,
            "strokes": strokes,
            "width": float(data["width"]),
            "height": float(data["height"]),
            "depth": float(data["depth"]),
        }
        if status == "ok_split":
            for key in ("split_pieces_model", "split_pieces_total"):
                val = data.get(key)
                if not isinstance(val, int) or isinstance(val, bool) or val < 0:
                    return None
                parsed[key] = val
        return parsed

    def _write_cache(self, path: Path | None, payload: dict[str, Any]) -> None:
        if path is None:
            return
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
            tmp.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
            os.replace(tmp, path)
        except OSError:
            pass

    # -- Judge lifecycle ---------------------------------------------------

    def _mark_judge_unavailable(self, detail: str) -> None:
        self._judge_unavailable = True
        if self._owns_judge and self._judge is not None and hasattr(self._judge, "close"):
            try:
                self._judge.close()  # type: ignore[attr-defined]
            except Exception:  # noqa: BLE001
                pass
            self._judge = None
            self._owns_judge = False
        if not self._judge_warned:
            self._judge_warned = True
            self.warn(
                f"formula judge is unavailable ({detail}); falling back to 'mathtext' "
                "(use --verify off to skip verification)"
            )

    def _get_judge(self) -> Judge | None:
        if self._judge_unavailable:
            return None
        if self._judge is not None:
            return self._judge
        if self._judge_factory is not None:
            try:
                self._judge = self._judge_factory()
                self._owns_judge = True
                return self._judge
            except Exception as exc:  # noqa: BLE001
                self._mark_judge_unavailable(str(exc) or type(exc).__name__)
                return None
        if not eval_env_available():
            self._mark_judge_unavailable("eval environment .venv-eval not found")
            return None
        self._judge = TexTellerJudge(device="cpu")
        self._owns_judge = True
        return self._judge

    # -- Sampling & verification -------------------------------------------

    def _sample_batch(
        self,
        model_latex: str,
        formula_seed: int,
        *,
        bounds: CandidateBounds | None = None,
    ) -> list[tuple[list[np.ndarray], bool]]:
        from ..model.train import sample_formulas

        tracker = _TrackingCodec(self.codec)
        ink_cap = self._ink_max_len(model_latex)
        abort_tuple = bounds.as_tuple() if (bounds is not None and self._model_supports_abort_bounds) else None
        t0 = time.monotonic()
        inks = sample_formulas(
            self.model,
            tracker,  # type: ignore[arg-type]
            self.vocab,
            [model_latex] * self.samples,
            seed=formula_seed,
            temperature=self.temperature,
            top_p=self.top_p,
            max_len=ink_cap,
            abort_bounds=abort_tuple,
        )
        self.sample_seconds += time.monotonic() - t0
        self.sampled_formulas += 1
        return list(zip(inks, tracker.finished))

    def _select_candidate_ink(
        self,
        passing: list[tuple[float, int, list[np.ndarray]]],
        latex: str,
        *,
        inline: bool,
        ref_geom: tuple[tuple[float, float, float, float], float | None] | None,
    ) -> FormulaInk:
        min_cer = min(item[0] for item in passing)
        tied = [(cand_idx, strokes) for cer, cand_idx, strokes in passing if cer <= min_cer + 1e-12]
        if not self.style_select or len(tied) == 1:
            tied.sort(key=lambda item: item[0])
            return place_model_ink(tied[0][1], latex, ref_geom=ref_geom, _ref_provided=True)

        eff_slant = self._effective_target_slant(inline=inline)
        best_key: tuple[float, int] | None = None
        best_ink: FormulaInk | None = None
        for cand_idx, strokes in tied:
            cost, placed = candidate_style_cost(
                strokes,
                latex,
                target_slant=eff_slant,
                ref_geom=ref_geom,
            )
            key = (round(cost, 9), cand_idx)
            if best_key is None or key < best_key:
                best_key = key
                best_ink = placed
        assert best_ink is not None
        return best_ink

    def _render_single(
        self,
        latex: str,
        formula_seed: int,
        *,
        inline: bool = False,
        count_cache_hit: bool = True,
    ) -> tuple[FormulaInk | None, str | None, str | None]:
        """Attempt to render one formula/piece directly with the neural model.

        Returns ``(ink, failure_reason, detail)``.
        """
        model_latex, prep_err = self._prepare_latex(latex)
        if prep_err is not None or model_latex is None:
            return None, prep_err or REASON_OUT_OF_VOCAB, None

        cache_path = self._cache_path(latex, model_latex, formula_seed, inline=inline, split_mode="off")
        cached = self._read_cache(cache_path)
        if cached is not None:
            if count_cache_hit:
                self.cache_hits += 1
            if cached["status"] == "ok":
                return (
                    FormulaInk(
                        strokes=cached["strokes"],
                        width=cached["width"],
                        height=cached["height"],
                        depth=cached["depth"],
                    ),
                    None,
                    None,
                )
            return None, cached["reason"], None

        judge: Judge | None = None
        if self.verify == "on":
            judge = self._get_judge()
            if judge is None:
                # Never cache judge_unavailable: the judge may become available later.
                return None, REASON_JUDGE_UNAVAILABLE, None

        ref_geom = _reference_geometry(latex)
        bounds = compute_candidate_bounds(ref_geom) if self.bounds_guard else None
        candidates = self._sample_batch(model_latex, formula_seed, bounds=bounds)

        valid_candidates: list[tuple[int, list[np.ndarray]]] = []
        for idx, (strokes, is_done) in enumerate(candidates):
            if not is_done or not any(len(s) > 0 for s in strokes):
                self.unfinished_rejected += 1
                continue
            if bounds is not None and is_runaway_strokes(strokes, bounds):
                self.geometry_rejected += 1
                continue
            valid_candidates.append((idx, strokes))

        if not valid_candidates:
            self._write_cache(cache_path, {"status": "fallback", "reason": REASON_NO_CANDIDATE_PASSED})
            return None, REASON_NO_CANDIDATE_PASSED, "no valid candidate finished with EOS"

        if self.verify == "off":
            passing = [(0.0, idx, strokes) for idx, strokes in valid_candidates]
            ink = self._select_candidate_ink(passing, latex, inline=inline, ref_geom=ref_geom)
        else:
            assert judge is not None
            chunk_size = int(getattr(judge, "batch_size", 0) or len(valid_candidates))
            chunk_size = max(1, min(chunk_size, len(valid_candidates)))
            passing = []
            for start in range(0, len(valid_candidates), chunk_size):
                chunk = valid_candidates[start : start + chunk_size]
                images = [rasterize(strokes, **self.raster_config) for _, strokes in chunk]
                t0 = time.monotonic()
                try:
                    predictions = judge.read(images)
                    if (
                        isinstance(predictions, (str, bytes))
                        or not isinstance(predictions, Sequence)
                        or len(predictions) != len(images)
                    ):
                        got = (
                            len(predictions)
                            if isinstance(predictions, Sequence) and not isinstance(predictions, (str, bytes))
                            else type(predictions).__name__
                        )
                        raise JudgeError(f"judge returned {got} predictions for {len(images)} images")
                except (JudgeError, Exception) as exc:  # noqa: BLE001
                    self._mark_judge_unavailable(str(exc).splitlines()[0] if str(exc) else type(exc).__name__)
                    return None, REASON_JUDGE_UNAVAILABLE, None
                self.judge_seconds += time.monotonic() - t0
                self.judge_batches += 1
                self.judge_images += len(chunk)
                for (cand_idx, strokes), pred in zip(chunk, predictions, strict=True):
                    sc = score_formula("", "", latex, pred)
                    if sc.cer <= self.cer_threshold + 1e-12:
                        passing.append((sc.cer, cand_idx, strokes))
                # Stop as soon as a batch yields a CER-0 match; style selection
                # chooses among all passing candidates already read in this batch.
                if passing and self.cer_threshold <= 0.0:
                    break
            if not passing:
                self._write_cache(cache_path, {"status": "fallback", "reason": REASON_NO_CANDIDATE_PASSED})
                return None, REASON_NO_CANDIDATE_PASSED, "no candidate passed judge verification"
            ink = self._select_candidate_ink(passing, latex, inline=inline, ref_geom=ref_geom)

        self._write_cache(
            cache_path,
            {
                "status": "ok",
                "strokes": [s.tolist() for s in ink.strokes],
                "width": ink.width,
                "height": ink.height,
                "depth": ink.depth,
            },
        )
        return ink, None, None

    def _render_split(
        self,
        latex: str,
        formula_seed: int,
        *,
        inline: bool,
    ) -> tuple[FormulaInk | None, int, int, str | None]:
        """Try splitting ``latex`` into top-level pieces and stitching them horizontally.

        Returns ``(stitched_ink, model_pieces, total_pieces, hard_error)``.
        ``hard_error`` is set only for ``REASON_JUDGE_UNAVAILABLE``.
        """
        pieces = split_formula_latex(latex, max_tokens=self.split_max_tokens, force_split=True)
        if len(pieces) < 2:
            return None, 0, 0, None

        piece_inks: list[FormulaInk] = []
        model_pieces = 0
        for idx, (piece_latex, _) in enumerate(pieces):
            piece_seed = (formula_seed + 100003 * (idx + 1)) & 0x7FFFFFFF
            ink, err, _ = self._render_single(piece_latex, piece_seed, inline=inline, count_cache_hit=False)
            if err == REASON_JUDGE_UNAVAILABLE:
                return None, 0, len(pieces), REASON_JUDGE_UNAVAILABLE
            if ink is not None:
                piece_inks.append(ink)
                model_pieces += 1
                continue
            if self.fallback_engine is None:
                return None, 0, len(pieces), None
            piece_rng = np.random.default_rng([formula_seed, idx + 1])
            try:
                if getattr(self.fallback_engine, "supports_inline", False):
                    fb_ink = self.fallback_engine.render(piece_latex, piece_rng, inline=False)  # type: ignore[call-arg]
                else:
                    fb_ink = self.fallback_engine.render(piece_latex, piece_rng)
            except UnsupportedFormula:
                return None, 0, len(pieces), None
            piece_inks.append(fb_ink)

        if model_pieces == 0:
            return None, 0, len(pieces), None

        stitched = stitch_formula_pieces(piece_inks, pieces)
        return stitched, model_pieces, len(pieces), None

    def _record_fallback(self, reason: str, detail: str | None = None) -> None:
        self.fallback_reasons[reason] += 1
        raise UnsupportedFormula(detail or reason)

    def render(self, latex: str, rng: np.random.Generator, *, inline: bool = False) -> FormulaInk:
        """Render ``latex`` with the neural model or raise :class:`UnsupportedFormula`."""
        # Always advance rng by one integer so cached and uncached runs keep
        # identical RNG state for the rest of the document.
        formula_seed = int(rng.integers(0, 2**31 - 1))

        if self.split_long == "off":
            ink, err, detail = self._render_single(latex, formula_seed, inline=inline)
            if ink is not None:
                self.model_count += 1
                return ink
            self._record_fallback(err or REASON_NO_CANDIDATE_PASSED, detail)

        # Split-long mode: check split-level cache first so warm runs are instant.
        split_cache_path = self._cache_path(latex, latex, formula_seed, inline=inline, split_mode="on")
        cached = self._read_cache(split_cache_path, allow_split=True)
        if cached is not None:
            self.cache_hits += 1
            if cached["status"] == "ok":
                self.model_count += 1
                return FormulaInk(
                    strokes=cached["strokes"],
                    width=cached["width"],
                    height=cached["height"],
                    depth=cached["depth"],
                )
            if cached["status"] == "ok_split":
                self.model_split_count += 1
                self.split_pieces_model += cached["split_pieces_model"]
                self.split_pieces_total += cached["split_pieces_total"]
                return FormulaInk(
                    strokes=cached["strokes"],
                    width=cached["width"],
                    height=cached["height"],
                    depth=cached["depth"],
                )
            self._record_fallback(cached["reason"])

        # Try whole formula first when within reliable whole-formula token length.
        tok_len = _model_token_len(latex)
        whole_err: str | None = None
        whole_detail: str | None = None
        if tok_len <= self.split_direct_max_tokens:
            ink, whole_err, whole_detail = self._render_single(
                latex, formula_seed, inline=inline, count_cache_hit=False
            )
            if ink is not None:
                self._write_cache(
                    split_cache_path,
                    {
                        "status": "ok",
                        "strokes": [s.tolist() for s in ink.strokes],
                        "width": ink.width,
                        "height": ink.height,
                        "depth": ink.depth,
                    },
                )
                self.model_count += 1
                return ink
            if whole_err == REASON_JUDGE_UNAVAILABLE:
                self._record_fallback(REASON_JUDGE_UNAVAILABLE)
        else:
            _, prep_err = self._prepare_latex(latex)
            whole_err = prep_err or REASON_TOO_LONG

        # Fall back to splitting long/failed formula at top-level operators.
        stitched, pm, pt, hard_err = self._render_split(latex, formula_seed, inline=inline)
        if hard_err == REASON_JUDGE_UNAVAILABLE:
            self._record_fallback(REASON_JUDGE_UNAVAILABLE)
        if stitched is not None:
            self._write_cache(
                split_cache_path,
                {
                    "status": "ok_split",
                    "strokes": [s.tolist() for s in stitched.strokes],
                    "width": stitched.width,
                    "height": stitched.height,
                    "depth": stitched.depth,
                    "split_pieces_model": pm,
                    "split_pieces_total": pt,
                },
            )
            self.model_split_count += 1
            self.split_pieces_model += pm
            self.split_pieces_total += pt
            return stitched

        # If we skipped whole attempt only because of split_direct_max_tokens and
        # the formula couldn't be split (e.g. giant single fraction), try whole
        # once if it actually fits inside the model's max_latex_len.
        if tok_len > self.split_direct_max_tokens and pt == 0:
            ink, whole_err, whole_detail = self._render_single(
                latex, formula_seed, inline=inline, count_cache_hit=False
            )
            if ink is not None:
                self._write_cache(
                    split_cache_path,
                    {
                        "status": "ok",
                        "strokes": [s.tolist() for s in ink.strokes],
                        "width": ink.width,
                        "height": ink.height,
                        "depth": ink.depth,
                    },
                )
                self.model_count += 1
                return ink
            if whole_err == REASON_JUDGE_UNAVAILABLE:
                self._record_fallback(REASON_JUDGE_UNAVAILABLE)

        reason = whole_err or REASON_NO_CANDIDATE_PASSED
        self._write_cache(split_cache_path, {"status": "fallback", "reason": reason})
        self._record_fallback(reason, whole_detail)
