"""Stroke conversions, normalization, diacritic mark mining, and line rendering.

All functions in this module are pure NumPy (plus optional Pillow for PNG
export) and work with any writer's strokes, without requiring PyTorch or
external model weights.

Conventions:
- Input strokes are lists of ``float32`` arrays of shape ``(K, 2)`` in any
  units, with ``y`` growing downwards, in writing order.
- Model-ready line arrays have shape ``(N, 3)`` ``float32`` holding
  ``(dx, dy, pen_up)`` normalized to unit line height and resampled at
  uniform arc-length ``step`` (default ``0.05``), matching Scrawler-open.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..ink import Stroke

DEFAULT_STEP = 0.05


@dataclass
class TextLine:
    """One handwritten line of text with optional transcription and metadata."""

    strokes: list[Stroke]
    text: str = ""
    id: str = ""
    source: str = ""
    page: int = 0
    writer_id: str = ""
    bbox: tuple[float, float, float, float] | None = None
    extra: dict[str, object] = field(default_factory=dict)
    kind: str = ""

    def num_points(self) -> int:
        return int(sum(len(s) for s in self.strokes))

    def computed_bbox(self) -> tuple[float, float, float, float]:
        if self.bbox is not None:
            return self.bbox
        valid = [np.asarray(s, dtype=np.float32) for s in self.strokes if len(s) > 0]
        if not valid:
            return (0.0, 0.0, 0.0, 0.0)
        pts = np.concatenate(valid, axis=0)
        (x0, y0), (x1, y1) = pts.min(axis=0), pts.max(axis=0)
        return (float(x0), float(y0), float(x1), float(y1))


def normalize_line_strokes(
    strokes: Sequence[Stroke],
    *,
    min_height: float = 1e-6,
) -> list[Stroke]:
    """Translate strokes to origin ``(0, 0)`` and scale so total height is 1.0."""
    clean = [np.asarray(s, dtype=np.float64)[:, :2] for s in strokes if len(s) > 0]
    if not clean:
        raise ValueError("no strokes in line")
    all_pts = np.concatenate(clean, axis=0)
    origin = all_pts.min(axis=0)
    height = float(all_pts[:, 1].max() - origin[1])
    if height <= min_height:
        raise ValueError(f"degenerate line height ({height:.6g})")
    return [((s - origin) / height).astype(np.float32) for s in clean]


def resample_stroke(stroke: Stroke, step: float = DEFAULT_STEP) -> Stroke:
    """Resample a single stroke at uniform arc-length ``step``."""
    p = np.asarray(stroke, dtype=np.float64)[:, :2]
    if len(p) <= 1:
        return p.astype(np.float32)
    seg = np.hypot(*np.diff(p, axis=0).T)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    total = float(cum[-1])
    if total <= 1e-6:
        return p[[0, -1]].astype(np.float32)
    u = np.arange(0.0, total, step, dtype=np.float64)
    if len(u) == 0 or u[-1] < total - 1e-9:
        u = np.append(u, total)
    out = np.stack([np.interp(u, cum, p[:, 0]), np.interp(u, cum, p[:, 1])], axis=1)
    return out.astype(np.float32)


def strokes_to_deltas(
    strokes: Sequence[Stroke],
    *,
    step: float = DEFAULT_STEP,
    height_norm: bool = True,
) -> np.ndarray:
    """Convert pen strokes to Scrawler's ``(N, 3)`` ``(dx, dy, pen_up)`` array.

    Matches ``make_ref.py`` / ``scrawler.site_model.to_reference``:
    - normalizes bounding-box height to 1.0 (when ``height_norm=True``),
    - resamples each stroke every ``step`` units along arc length,
    - sets ``pen_up = 1.0`` on the last point of each stroke and ``0.0`` elsewhere,
    - stores deltas ``(dx, dy)`` with ``deltas[0, :2] = (0, 0)``.
    """
    if step <= 0:
        raise ValueError(f"step must be positive, got {step}")
    if height_norm:
        norm = normalize_line_strokes(strokes)
    else:
        norm = [np.asarray(s, dtype=np.float32)[:, :2] for s in strokes if len(s) > 0]
        if not norm:
            raise ValueError("no strokes in line")

    parts: list[np.ndarray] = []
    for s in norm:
        rs = resample_stroke(s, step=step)
        pen = np.zeros((len(rs), 1), dtype=np.float32)
        pen[-1, 0] = 1.0
        parts.append(np.concatenate([rs, pen], axis=1))

    absolute = np.concatenate(parts, axis=0)
    deltas = np.zeros_like(absolute, dtype=np.float32)
    deltas[1:, :2] = absolute[1:, :2] - absolute[:-1, :2]
    deltas[:, 2] = absolute[:, 2]
    return deltas


def deltas_to_strokes(deltas: np.ndarray) -> list[Stroke]:
    """Convert a ``(N, 3)`` ``(dx, dy, pen_up)`` array back to absolute strokes."""
    arr = np.asarray(deltas, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] < 3:
        raise ValueError(f"expected shape (N, 3), got {arr.shape}")
    if len(arr) == 0:
        return []
    pts = np.cumsum(arr[:, :2], axis=0)
    strokes: list[Stroke] = []
    start = 0
    for idx in np.flatnonzero(arr[:, 2] > 0.5):
        strokes.append(pts[start : int(idx) + 1].astype(np.float32))
        start = int(idx) + 1
    if start < len(pts):
        strokes.append(pts[start:].astype(np.float32))
    return strokes


def resample_deltas(deltas: np.ndarray, *, step: float = DEFAULT_STEP) -> np.ndarray:
    """Resample an existing ``(N, 3)`` delta sequence at arc-length ``step``."""
    return strokes_to_deltas(deltas_to_strokes(deltas), step=step, height_norm=False)


def reorder_delayed_diacritics(
    strokes: Sequence[Stroke],
    *,
    max_height_ratio: float = 0.38,
    max_width_ratio: float = 0.85,
) -> list[Stroke]:
    """Move delayed small floating marks (dots, carons, acutes, crossbars)
    immediately after the base stroke they horizontally overlap.

    Scrawler's fixed per-character duration plan (``_plan``) assumes pen points
    progress roughly monotonically left-to-right per character. Writers often
    write an entire word cursively and then go back to add dots/carons/t-bars.
    Reordering those short marks next to their base stroke improves CTC forced
    alignment and fine-tuning stability.
    """
    clean = [np.asarray(s, dtype=np.float32)[:, :2] for s in strokes if len(s) > 0]
    if len(clean) <= 1:
        return clean

    all_pts = np.concatenate(clean, axis=0)
    line_h = float(all_pts[:, 1].max() - all_pts[:, 1].min())
    if line_h <= 1e-6:
        return clean

    boxes = []
    for s in clean:
        (x0, y0), (x1, y1) = s.min(axis=0), s.max(axis=0)
        boxes.append((float(x0), float(y0), float(x1), float(y1)))

    base_indices: list[int] = []
    delayed: list[tuple[int, float]] = []

    for i, (x0, y0, x1, y1) in enumerate(boxes):
        w = x1 - x0
        h = y1 - y0
        cx = 0.5 * (x0 + x1)
        is_small = h <= max_height_ratio * line_h and w <= max_width_ratio * line_h
        if is_small and base_indices:
            prev_x1 = boxes[base_indices[-1]][2]
            # Mark is delayed if its center lies significantly left of the end of the previous base stroke.
            if cx < prev_x1 - 0.15 * line_h:
                delayed.append((i, cx))
                continue
        base_indices.append(i)

    if not delayed:
        return clean

    # Attach each delayed mark right after the base stroke whose x-range contains cx
    # (or the closest base stroke center if none strictly contains it).
    attached: dict[int, list[int]] = {bi: [] for bi in base_indices}
    for mi, cx in delayed:
        containing = [
            bi for bi in base_indices if boxes[bi][0] - 0.1 * line_h <= cx <= boxes[bi][2] + 0.1 * line_h
        ]
        if containing:
            target = min(containing, key=lambda bi: abs(0.5 * (boxes[bi][0] + boxes[bi][2]) - cx))
        else:
            target = min(base_indices, key=lambda bi: abs(0.5 * (boxes[bi][0] + boxes[bi][2]) - cx))
        attached[target].append(mi)

    ordered: list[Stroke] = []
    for bi in base_indices:
        ordered.append(clean[bi])
        for mi in attached[bi]:
            ordered.append(clean[mi])
    return ordered


def _stroke_bbox(s: np.ndarray) -> tuple[float, float, float, float]:
    (x0, y0), (x1, y1) = s.min(axis=0), s.max(axis=0)
    return (float(x0), float(y0), float(x1), float(y1))


def extract_diacritic_marks(
    lines: Sequence[TextLine],
    *,
    max_per_kind: int = 24,
    durations_by_id: Mapping[str, Sequence[int]] | None = None,
) -> dict[str, list[Stroke]]:
    """Mine writer-specific Croatian diacritic strokes (``caron``, ``acute``, ``bar``)
    from transcribed lines.

    Each returned stroke is normalized so its centroid is at ``(0, 0)`` and
    its scale is relative to line height ``1.0`` (so it can be directly placed
    onto Scrawler's unit-height output lines).

    Character localization:
    - When per-character ``durations`` (e.g. from CTC forced alignment during
      fine-tuning, passed via ``durations_by_id`` or ``line.extra["durations"]``)
      are available, the target character's exact point slice ``[p0:p1]`` on the
      resampled line gives its horizontal position ``est_x``.
    - Limitation in zero-dependency mode (no CTC model loaded): when ``durations``
      are absent, character horizontal position is estimated linearly from
      ``(char_idx + 0.5) / len(text)`` across the line span, and candidate marks
      for ``caron``/``acute`` reject flat horizontal strokes (such as *t*-bars).
    """
    found: dict[str, list[Stroke]] = {"caron": [], "acute": [], "bar": []}
    char_to_kind = {
        "č": "caron", "Č": "caron",
        "š": "caron", "Š": "caron",
        "ž": "caron", "Ž": "caron",
        "ć": "acute", "Ć": "acute",
        "đ": "bar", "Đ": "bar",
    }

    for line in lines:
        if not line.text or not line.strokes:
            continue
        targets = [(idx, char_to_kind[ch]) for idx, ch in enumerate(line.text) if ch in char_to_kind]
        if not targets:
            continue
        try:
            norm = normalize_line_strokes(line.strokes)
        except ValueError:
            continue

        all_pts = np.concatenate(norm, axis=0)
        x_min, x_max = float(all_pts[:, 0].min()), float(all_pts[:, 0].max())
        x_span = max(x_max - x_min, 1e-3)
        n_chars = max(len(line.text), 1)
        y_med = float(np.median(all_pts[:, 1]))

        # Optional per-character aligned point slices when CTC durations are provided.
        durs: Sequence[int] | None = None
        if durations_by_id is not None and line.id in durations_by_id:
            durs = durations_by_id[line.id]
        elif isinstance(line.extra.get("durations"), Sequence):
            durs = line.extra["durations"]  # type: ignore[assignment]

        aligned_pts: np.ndarray | None = None
        aligned_starts: np.ndarray | None = None
        if durs is not None and len(durs) == len(line.text):
            try:
                reord = reorder_delayed_diacritics(line.strokes)
                reord_norm = normalize_line_strokes(reord)
                deltas = strokes_to_deltas(reord_norm, step=DEFAULT_STEP, height_norm=False)
                if len(deltas) == sum(int(d) for d in durs):
                    aligned_pts = np.cumsum(deltas[:, :2], axis=0) + reord_norm[0][0, :2]
                    aligned_starts = np.cumsum([0] + [max(1, int(d)) for d in durs])
            except ValueError:
                aligned_pts = None

        # Candidate small strokes in normalized line coordinates (line height = 1.0).
        small_candidates: list[tuple[np.ndarray, float, float, float, float]] = []
        for s in norm:
            x0, y0, x1, y1 = _stroke_bbox(s)
            w, h = x1 - x0, y1 - y0
            cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
            # Exclude single-point dots (i/j dots) and huge strokes.
            arc = float(np.sum(np.hypot(*np.diff(s, axis=0).T))) if len(s) > 1 else 0.0
            if 0.08 <= arc <= 0.85 and w <= 0.65 and h <= 0.35 and w >= 0.04:
                small_candidates.append((s, cx, cy, w, h))

        for char_idx, kind in targets:
            if len(found[kind]) >= max_per_kind:
                continue
            if aligned_pts is not None and aligned_starts is not None:
                p0 = int(aligned_starts[char_idx])
                p1 = min(int(aligned_starts[char_idx + 1]), len(aligned_pts))
                seg = aligned_pts[p0:p1] if p1 > p0 else aligned_pts
                est_x = float(np.median(seg[:, 0]))
            else:
                est_x = x_min + ((char_idx + 0.5) / n_chars) * x_span
            best: np.ndarray | None = None
            best_dist = 0.14 * x_span  # search window around estimated char x
            for s, cx, cy, w, h in small_candidates:
                dist = abs(cx - est_x)
                if dist >= best_dist:
                    continue
                if kind in ("caron", "acute"):
                    # Should sit in the upper half of the line (above body median)
                    # and have real vertical extent (reject flat horizontal t-crossbars).
                    if cy > y_med or h < 0.04 or w > 3.2 * max(h, 1e-3):
                        continue
                elif kind == "bar":
                    # Horizontal-ish stroke across stem of d/D (upper-middle region).
                    if w < 1.3 * max(h, 1e-3) or cy > y_med + 0.15:
                        continue
                best_dist = dist
                best = s
            if best is not None:
                center = best.mean(axis=0, keepdims=True)
                found[kind].append((best - center).astype(np.float32))

    return found


def render_lines_png(
    items: Sequence[tuple[str, Sequence[Stroke]]],
    out_path: Path | str,
    *,
    line_height_px: int = 96,
    margin_px: int = 36,
    gap_px: int = 44,
    pen_width: int = 3,
    show_labels: bool = True,
) -> Path:
    """Render one or more ``(label, strokes)`` rows to a crisp PNG image.

    Uses Pillow if installed; raises ``RuntimeError`` otherwise.
    """
    from PIL import Image, ImageDraw, ImageFont

    placed: list[tuple[str, list[np.ndarray], float, float]] = []
    max_w = 400.0
    label_h = 22 if show_labels else 0

    for label, raw_strokes in items:
        valid = [np.asarray(s, dtype=np.float64)[:, :2] for s in raw_strokes if len(s) > 0]
        if not valid:
            placed.append((label, [], 100.0, float(line_height_px)))
            continue
        pts = np.concatenate(valid, axis=0)
        x0, y0 = pts.min(axis=0)
        x1, y1 = pts.max(axis=0)
        h = max(float(y1 - y0), 1e-3)
        scale = line_height_px / h
        scaled = [((s - [x0, y0]) * scale) for s in valid]
        w = max(float((x1 - x0) * scale), 20.0)
        max_w = max(max_w, w)
        placed.append((label, scaled, w, float(line_height_px)))

    total_w = int(np.ceil(max_w + 2 * margin_px))
    total_h = int(
        np.ceil(
            margin_px * 2
            + sum(h + label_h + gap_px for _, _, _, h in placed)
            - (gap_px if placed else 0)
        )
    )
    img = Image.new("RGB", (max(total_w, 64), max(total_h, 64)), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 15)
    except OSError:
        font = ImageFont.load_default()

    y = float(margin_px)
    for label, strokes, _, h in placed:
        if show_labels and label:
            draw.text((margin_px, y), label, fill=(90, 90, 110), font=font)
            y += label_h
        for s in strokes:
            coords = [(float(p[0] + margin_px), float(p[1] + y)) for p in s]
            if len(coords) == 1:
                cx, cy = coords[0]
                r = pen_width * 0.6
                draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(20, 20, 25))
            else:
                draw.line(coords, fill=(20, 20, 25), width=pen_width, joint="curve")
        y += h + gap_px

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    img.save(out)
    return out
