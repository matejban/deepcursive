"""Croatian diacritic handling: zero-training overlay and vocabulary expansion.

Scrawler-open's ``bilingual`` checkpoint (362 tokens) supports ASCII Latin and
Cyrillic, plus ``é`` and ``ó``, but lacks Croatian ``č ć š ž đ Č Ć Š Ž Đ``.
Calling ``SiteModel.clean()`` silently drops those letters.

This module provides two complementary paths:
1. **Zero-training workaround (works for any new writer immediately):**
   Fold Croatian letters to their ASCII base letters (``č→c``, ``ć→c``,
   ``š→s``, ``ž→z``, ``đ→d``), generate the line, and then use Scrawler's
   per-character ``durations`` array to locate the exact point slice of each
   base letter and add the writer's own mined (or fallback parametric) caron,
   acute, or crossbar stroke on top.
2. **Vocabulary expansion metadata (for fine-tuning / general diacritics):**
   Canonical list of 10 Croatian tokens and their base-letter parents used to
   initialize new embedding rows in ``SiteDenoiser`` (``ec``, ``ep``, ``en``)
   and ``Planner`` (``emb``).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import difflib
import hashlib
from pathlib import Path

import numpy as np

from ..ink import Stroke

DIACRITICS_FORMAT_VERSION = 1


def _compute_diacritics_code_version() -> str:
    try:
        digest = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:12]
        return f"v{DIACRITICS_FORMAT_VERSION}-{digest}"
    except OSError:
        return f"v{DIACRITICS_FORMAT_VERSION}"


#: Content-addressed version tag of ``diacritics.py`` included in text cache keys.
DIACRITICS_CODE_VERSION: str = _compute_diacritics_code_version()

HR_EXTRA_TOKENS: tuple[str, ...] = ("č", "ć", "š", "ž", "đ", "Č", "Ć", "Š", "Ž", "Đ")

#: Maps each Croatian diacritic letter to ``(ascii_base, mark_kind, is_upper)``.
HR_BASE_MAP: dict[str, tuple[str, str, bool]] = {
    "č": ("c", "caron", False),
    "ć": ("c", "acute", False),
    "š": ("s", "caron", False),
    "ž": ("z", "caron", False),
    "đ": ("d", "bar", False),
    "Č": ("C", "caron", True),
    "Ć": ("C", "acute", True),
    "Š": ("S", "caron", True),
    "Ž": ("Z", "caron", True),
    "Đ": ("D", "bar", True),
}

#: Reverse lookup from base character to diacritic characters (for init / stats).
HR_INIT_PARENT: dict[str, str] = {ch: base for ch, (base, _, _) in HR_BASE_MAP.items()}


@dataclass(frozen=True)
class DiacriticSpec:
    """One diacritic mark to overlay onto a generated character slot."""

    char_index: int  # index in the folded text sent to the model
    original_char: str
    base_char: str
    kind: str  # "caron" | "acute" | "bar"
    is_upper: bool


def fold_croatian(
    text: str,
    known_chars: set[str] | Mapping[str, object] | None = None,
) -> tuple[str, list[DiacriticSpec]]:
    """Replace Croatian diacritic characters absent from ``known_chars`` with
    their ASCII base letters and return the overlay specifications.

    If ``known_chars`` is ``None``, all 10 Croatian diacritic letters are
    folded (the default for stock Scrawler checkpoints). If a fine-tuned model
    already includes ``č`` etc. in ``known_chars``, those letters are left
    native and not folded.
    """
    out_chars: list[str] = []
    specs: list[DiacriticSpec] = []
    for ch in text:
        if ch in HR_BASE_MAP and (known_chars is None or ch not in known_chars):
            base, kind, is_upper = HR_BASE_MAP[ch]
            specs.append(
                DiacriticSpec(
                    char_index=len(out_chars),
                    original_char=ch,
                    base_char=base,
                    kind=kind,
                    is_upper=is_upper,
                )
            )
            out_chars.append(base)
        else:
            out_chars.append(ch)
    return "".join(out_chars), specs


def ascii_fold_text(text: str) -> str:
    """Fold Croatian diacritics to ASCII base letters (e.g. for ASCII CTC CER)."""
    folded, _ = fold_croatian(text, known_chars=None)
    return folded


def has_croatian_diacritics(text: str) -> bool:
    """Return True iff ``text`` contains any Croatian diacritic character."""
    return any(ch in HR_BASE_MAP for ch in text)


_AMBIGUOUS_HR_DIACRITICS: frozenset[str] = frozenset("čćšžČĆŠŽ")


def check_diacritic_text_alignment(target_text: str, hyp_text: str) -> tuple[bool, str]:
    """Verify that ``hyp_text`` has the exact same Croatian diacritics at the same positions as ``target_text``.

    Catches caron/acute placed on the wrong letter (e.g. ``kočnica`` read as
    ``kocniča``), caron vs acute swaps (``č`` vs ``ć``), and missing diacritics
    (``đ`` read as ``d``).
    """
    ref = " ".join(
        target_text.replace("\u00a0", " ").replace("–", "-").replace("—", "-").replace("−", "-").split()
    )
    hyp = " ".join(
        hyp_text.replace("\u00a0", " ").replace("–", "-").replace("—", "-").replace("−", "-").split()
    )
    ref_fold = ascii_fold_text(ref).lower()
    hyp_fold = ascii_fold_text(hyp).lower()

    matcher = difflib.SequenceMatcher(None, ref_fold, hyp_fold, autojunk=False)
    matched_ref: dict[int, int] = {}
    matched_hyp: dict[int, int] = {}
    for block in matcher.get_matching_blocks():
        for k in range(block.size):
            matched_ref[block.a + k] = block.b + k
            matched_hyp[block.b + k] = block.a + k

    def _same_hr_letter(a: str, b: str) -> bool:
        if a not in HR_BASE_MAP or b not in HR_BASE_MAP:
            return False
        if a in _AMBIGUOUS_HR_DIACRITICS:
            return a.lower() == b.lower()
        return a == b

    for i, ch in enumerate(ref):
        if ch in HR_BASE_MAP:
            j = matched_ref.get(i)
            if j is None or not _same_hr_letter(ch, hyp[j]):
                return False, "diacritic_mismatch"

    for j, ch in enumerate(hyp):
        if ch in HR_BASE_MAP:
            i = matched_hyp.get(j)
            if i is None or not _same_hr_letter(ref[i], ch):
                return False, "diacritic_mismatch"

    return True, ""


def check_diacritic_overlay_geometry(
    strokes: Sequence[Stroke],
    deltas: np.ndarray,
    durations: Sequence[int],
    target_text: str,
    rendered_text: str,
    *,
    known_chars: set[str] | Mapping[str, object] | None = None,
    diacritics_applied: int = 0,
) -> tuple[bool, str]:
    """Verify geometrically that each overlaid diacritic sits horizontally inside its base letter's span."""
    model_text, specs = fold_croatian(target_text, known_chars=known_chars)
    if not specs:
        return True, ""

    kept_map: dict[int, int] = {}
    out_i = 0
    for in_i, ch in enumerate(model_text):
        if out_i < len(rendered_text) and rendered_text[out_i] == ch:
            kept_map[in_i] = out_i
            out_i += 1
    remapped = [
        DiacriticSpec(
            char_index=kept_map[s.char_index],
            original_char=s.original_char,
            base_char=s.base_char,
            kind=s.kind,
            is_upper=s.is_upper,
        )
        for s in specs
        if s.char_index in kept_map
    ]
    if not remapped:
        return True, ""

    n_marks = len(remapped)
    if diacritics_applied < n_marks or len(strokes) < n_marks:
        return False, "diacritic_geometry"

    arr = np.asarray(deltas, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] < 2:
        return False, "diacritic_geometry"
    if not durations or len(durations) != len(rendered_text):
        return False, "diacritic_geometry"

    pts = np.cumsum(arr[:, :2], axis=0)
    starts = np.cumsum([0] + [max(1, int(d)) for d in durations])
    mark_strokes = list(strokes)[-n_marks:]

    for spec, mark in zip(remapped, mark_strokes):
        idx = spec.char_index
        if idx < 0 or idx >= len(durations):
            return False, "diacritic_geometry"
        p0 = int(starts[idx])
        p1 = min(int(starts[idx + 1]), len(pts))
        if p1 <= p0:
            return False, "diacritic_geometry"
        seg = pts[p0:p1]
        cx0 = float(seg[:, 0].min())
        cx1 = float(seg[:, 0].max())
        mark_arr = np.asarray(mark, dtype=np.float32)
        if mark_arr.ndim != 2 or mark_arr.shape[0] == 0 or mark_arr.shape[1] < 2:
            return False, "diacritic_geometry"
        if not np.isfinite(mark_arr[:, :2]).all():
            return False, "diacritic_geometry"
        mx_center = 0.5 * (float(mark_arr[:, 0].min()) + float(mark_arr[:, 0].max()))
        if not (cx0 - 1e-4 <= mx_center <= cx1 + 1e-4):
            return False, "diacritic_geometry"

    return True, ""


def _default_mark_stroke(kind: str, width: float, height: float) -> Stroke:
    """Clean, natural hand-like fallback stroke centered at ``(0, 0)``."""
    w = max(width, 0.14)
    h = max(height, 0.10)
    if kind == "caron":
        pts = np.array(
            [
                [-0.50 * w, -0.45 * h],
                [-0.18 * w, 0.15 * h],
                [0.00 * w, 0.48 * h],
                [0.20 * w, 0.10 * h],
                [0.52 * w, -0.50 * h],
            ],
            dtype=np.float32,
        )
    elif kind == "acute":
        pts = np.array(
            [
                [0.42 * w, -0.55 * h],
                [0.10 * w, -0.08 * h],
                [-0.36 * w, 0.50 * h],
            ],
            dtype=np.float32,
        )
    elif kind == "bar":
        pts = np.array(
            [
                [-0.55 * w, 0.08 * h],
                [0.00 * w, -0.02 * h],
                [0.58 * w, -0.08 * h],
            ],
            dtype=np.float32,
        )
    else:
        raise ValueError(f"unknown diacritic kind: {kind!r}")
    return pts


def _pick_mark_stroke(
    kind: str,
    writer_marks: Mapping[str, Sequence[Stroke]] | None,
    rng: np.random.Generator,
    target_w: float,
    target_h: float,
) -> Stroke:
    if writer_marks and writer_marks.get(kind):
        bank = writer_marks[kind]
        chosen = np.asarray(bank[int(rng.integers(0, len(bank)))], dtype=np.float32)[:, :2]
        # Rescale gently so mined marks stay proportional to the current letter box.
        (x0, y0), (x1, y1) = chosen.min(axis=0), chosen.max(axis=0)
        cur_w = max(float(x1 - x0), 1e-3)
        cur_h = max(float(y1 - y0), 1e-3)
        scale = float(np.clip(target_w / cur_w, 0.55, 1.55))
        if cur_h * scale > 2.2 * target_h:
            scale = (1.8 * target_h) / cur_h
        centered = chosen - chosen.mean(axis=0, keepdims=True)
        return (centered * scale).astype(np.float32)
    return _default_mark_stroke(kind, target_w, target_h)


def apply_diacritic_overlay(
    strokes: Sequence[Stroke],
    deltas: np.ndarray,
    durations: Sequence[int],
    specs: Sequence[DiacriticSpec],
    *,
    writer_marks: Mapping[str, Sequence[Stroke]] | None = None,
    seed: int = 0,
) -> list[Stroke]:
    """Place diacritic strokes onto a generated line using exact per-character
    point slices from ``durations``.

    ``deltas`` is the ``(N, 3)`` array returned by Scrawler (whose cumulative
    sum matches ``strokes``). ``durations[i]`` is the number of points produced
    for character ``i`` of the folded text.
    """
    out = [np.asarray(s, dtype=np.float32)[:, :2].copy() for s in strokes if len(s) > 0]
    if not specs or len(deltas) == 0 or not durations:
        return out

    pts = np.cumsum(np.asarray(deltas, dtype=np.float32)[:, :2], axis=0)
    line_y0 = float(pts[:, 1].min())
    line_y1 = float(pts[:, 1].max())
    line_h = max(line_y1 - line_y0, 0.25)

    # Prefix sums of durations -> [start, end) point indices per character.
    starts = np.cumsum([0] + [max(1, int(d)) for d in durations])
    rng = np.random.default_rng(seed)

    for spec in specs:
        idx = spec.char_index
        if idx < 0 or idx >= len(durations):
            continue
        p0 = int(starts[idx])
        p1 = min(int(starts[idx + 1]), len(pts))
        if p1 <= p0:
            continue
        seg = pts[p0:p1]
        cx0, cy0 = float(seg[:, 0].min()), float(seg[:, 1].min())
        cx1, cy1 = float(seg[:, 0].max()), float(seg[:, 1].max())
        cw = max(cx1 - cx0, 0.14 * line_h)
        ch = max(cy1 - cy0, 0.16 * line_h)

        if spec.kind in ("caron", "acute"):
            target_w = float(np.clip(0.68 * cw, 0.14 * line_h, 0.34 * line_h))
            target_h = float(np.clip(0.16 * line_h, 0.10 * line_h, 0.24 * line_h))
            mark = _pick_mark_stroke(spec.kind, writer_marks, rng, target_w, target_h)
            # Center horizontally over the letter body and place cleanly above cy0.
            tx = 0.5 * (cx0 + cx1)
            gap = 0.10 * line_h if not spec.is_upper else 0.08 * line_h
            mark_bottom = float(mark[:, 1].max())
            ty = cy0 - gap - mark_bottom
            placed = mark + np.array([[tx, ty]], dtype=np.float32)
        elif spec.kind == "bar":
            # Crossbar across the ascender stem of 'd' (upper-right side) or left stem of 'D'.
            target_w = float(np.clip(0.70 * cw, 0.18 * line_h, 0.42 * line_h))
            target_h = float(0.08 * line_h)
            mark = _pick_mark_stroke("bar", writer_marks, rng, target_w, target_h)
            if spec.is_upper:
                # Capital Đ: horizontal bar across the left vertical stem at mid-height.
                tx = cx0 + 0.22 * cw
                ty = cy0 + 0.48 * ch
            else:
                # Lowercase đ: locate the highest points (ascender stem of 'd').
                top_cutoff = cy0 + 0.35 * ch
                top_pts = seg[seg[:, 1] <= top_cutoff]
                stem_x = float(np.median(top_pts[:, 0])) if len(top_pts) > 0 else (cx0 + 0.72 * cw)
                tx = stem_x
                ty = cy0 + 0.24 * ch
            placed = mark + np.array([[tx, ty]], dtype=np.float32)
        else:
            continue

        out.append(placed.astype(np.float32))

    return out
