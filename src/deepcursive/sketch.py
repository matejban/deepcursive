"""Hand-drawn sketches of plots and simple drawings, in the writer's ink.

A figure whose source ends in ``.sketch.json`` (``\\includegraphics{zad1.sketch.json}``
or ``![caption](zad1.sketch.json)``) is resolved relative to the document's
directory and drawn from that description instead of an empty frame: axes with
arrow heads, clipped curves from data points, dashed or dotted helper lines,
marked points and labels written with the same hand (and formula engine) as the
text.

The description (all coordinates in data units unless said otherwise)::

    {
      "width": 0.8,                 # fraction of text width (default: fig.width or 0.75)
      "rows": 9,                    # height in grid rows (clamped to 3..24, default 8)
      "xlim": [0, 1], "ylim": [0.8, 2.9],
      "axes": true,                 # draw x and y axes (default true)
      "origin": [0, 0.8],           # axis intersection in data coords (default [xlim[0], ylim[0]])
      "xlabel": "$x$", "ylabel": "$y$",
      "xticks": [[0, "0"], [1, "1"]], "yticks": [[1, "1"], [2, "2"]],
      "label_scale": 0.78,          # label font size relative to body text
      "tremor": 0.55,               # curve sideways wobble amplitude in pt
      "pad_left": ..., "pad_right": ..., "pad_top": ..., "pad_bottom": ...,
      "series": [{"points": [[x, y], ...], "dash": "solid|dash|dot",
                  "label": "$y_0 = e^x$", "label_at": [x, y],
                  "align": "left|center|right", "dx": 0, "dy": 0}],
      "lines":  [{"points": [[x, y], ...], "dash": "solid|dash|dot"}],
      "points": [{"at": [x, y], "label": "$y(0)=2$",
                  "align": "left|center|right", "dx": 4, "dy": 4}],
      "texts":  [{"at": [x, y], "text": "lijevi sloj",
                  "align": "left|center|right", "dx": 0, "dy": 0}],
      "arrows": [{"from": [x, y], "to": [x, y], "both": true}]
    }

Labels may mix words and ``$...$`` / ``\\(...\\)`` math (parsed with the same
inline parser as markdown text, so ``\\$`` stays a literal dollar sign).
``dx``/``dy`` shift a label in points (``dy`` up). Labels are placed with their
left end at the anchor unless ``"align": "right"`` or ``"center"``.

Written by @claude and hardened by @gemini for DeepCursive.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from . import handdrawn

Stroke = np.ndarray

SKETCH_SUFFIX = ".sketch.json"
MAX_SKETCH_BYTES = 1_048_576  # 1 MiB
MIN_ROWS = 3
MAX_ROWS = 24
MAX_INPUT_POINTS = 100_000
MAX_RESAMPLED_POINTS_PER_CURVE = 10_000
MAX_TOTAL_RESAMPLED_POINTS = 50_000
VALID_DASHES = frozenset({"solid", "dash", "dot"})
VALID_ALIGNS = frozenset({"left", "center", "right"})


class SketchError(ValueError):
    """Raised when a sketch reference cannot be loaded or validated."""


def is_sketch_name(what: str) -> bool:
    """Pure lexical check: whether ``what`` names a ``*.sketch.json`` figure."""
    if not isinstance(what, str):
        return False
    s = what.strip()
    return bool(s) and "\x00" not in s and s.endswith(SKETCH_SUFFIX)


def resolve_sketch_path(what: str, base_dir: str | Path | None) -> Path:
    """Resolve a sketch reference strictly inside ``base_dir``.

    Rejects missing ``base_dir``, absolute paths, ``..`` traversal, symlinks
    escaping ``base_dir``, non-files, and files larger than
    :data:`MAX_SKETCH_BYTES`.
    """
    if not is_sketch_name(what):
        raise SketchError(f"not a {SKETCH_SUFFIX} path: {what!r}")
    if base_dir is None:
        raise SketchError("sketch files require a document directory (base_dir)")
    rel_text = what.strip()
    rel = Path(rel_text)
    if rel.is_absolute():
        raise SketchError(f"absolute sketch path is not allowed: {rel_text!r}")
    if ".." in rel.parts:
        raise SketchError(f"path traversal ('..') is not allowed in sketch path: {rel_text!r}")
    root = Path(base_dir).resolve()
    try:
        target = (root / rel).resolve()
    except OSError as exc:
        raise SketchError(f"cannot resolve sketch path {rel_text!r}: {exc}") from None
    try:
        target.relative_to(root)
    except ValueError:
        raise SketchError(f"sketch path resolves outside document directory: {rel_text!r}") from None
    if not target.is_file():
        raise SketchError(f"sketch file not found: {rel_text!r}")
    try:
        size = target.stat().st_size
    except OSError as exc:
        raise SketchError(f"cannot stat sketch file {rel_text!r}: {exc}") from None
    if size > MAX_SKETCH_BYTES:
        raise SketchError(f"sketch file too large ({size} bytes > {MAX_SKETCH_BYTES}): {rel_text!r}")
    return target


def _reject_json_constant(token: str) -> Any:
    raise SketchError(f"non-finite JSON constant {token!r} is not allowed")


def _finite_float(value: Any, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise SketchError(f"{field} must be a finite number, got {type(value).__name__}")
    out = float(value)
    if not math.isfinite(out):
        raise SketchError(f"{field} must be finite, got {value!r}")
    return out


def _finite_int(value: Any, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise SketchError(f"{field} must be an integer, got {type(value).__name__}")
    return int(value)


def _bool_field(value: Any, field: str) -> bool:
    if not isinstance(value, bool):
        raise SketchError(f"{field} must be a boolean, got {type(value).__name__}")
    return value


def _str_field(value: Any, field: str) -> str:
    if not isinstance(value, str):
        raise SketchError(f"{field} must be a string, got {type(value).__name__}")
    return value


def _point2(value: Any, field: str) -> tuple[float, float]:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise SketchError(f"{field} must be a [x, y] pair")
    return (_finite_float(value[0], f"{field}[0]"), _finite_float(value[1], f"{field}[1]"))


def _limits(value: Any, field: str) -> tuple[float, float]:
    a, b = _point2(value, field)
    if a == b:
        raise SketchError(f"{field} endpoints must differ, got [{a}, {b}]")
    return (a, b)


def _choice(value: Any, allowed: frozenset[str], field: str) -> str:
    s = _str_field(value, field)
    if s not in allowed:
        raise SketchError(f"{field} must be one of {sorted(allowed)}, got {s!r}")
    return s


def _validate_ticks(raw: Any, field: str) -> list[tuple[float, str]]:
    if not isinstance(raw, list):
        raise SketchError(f"{field} must be a list of [value, label] pairs")
    out: list[tuple[float, str]] = []
    for idx, item in enumerate(raw):
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            raise SketchError(f"{field}[{idx}] must be a [value, label] pair")
        v = _finite_float(item[0], f"{field}[{idx}][0]")
        lbl = _str_field(item[1], f"{field}[{idx}][1]")
        out.append((v, lbl))
    return out


def validate_spec(raw: Any) -> dict[str, Any]:
    """Validate and normalize a sketch description; raises :class:`SketchError` on bad input."""
    if not isinstance(raw, dict):
        raise SketchError(f"sketch root must be a JSON object, got {type(raw).__name__}")

    out: dict[str, Any] = {}
    if "width" in raw and raw["width"] is not None:
        w = _finite_float(raw["width"], "width")
        if w <= 0.0:
            raise SketchError("width must be positive")
        out["width"] = max(0.2, min(1.0, w))

    if "rows" in raw and raw["rows"] is not None:
        rows = _finite_int(raw["rows"], "rows")
        if rows <= 0:
            raise SketchError(f"rows must be positive, got {rows}")
        out["rows"] = max(MIN_ROWS, min(MAX_ROWS, rows))
    else:
        out["rows"] = 8

    out["xlim"] = _limits(raw["xlim"], "xlim") if "xlim" in raw and raw["xlim"] is not None else (0.0, 1.0)
    out["ylim"] = _limits(raw["ylim"], "ylim") if "ylim" in raw and raw["ylim"] is not None else (0.0, 1.0)
    out["axes"] = _bool_field(raw["axes"], "axes") if "axes" in raw and raw["axes"] is not None else True

    if "origin" in raw and raw["origin"] is not None:
        out["origin"] = _point2(raw["origin"], "origin")
    else:
        out["origin"] = (out["xlim"][0], out["ylim"][0])

    if "label_scale" in raw and raw["label_scale"] is not None:
        ls = _finite_float(raw["label_scale"], "label_scale")
        if ls <= 0.0:
            raise SketchError("label_scale must be positive")
        out["label_scale"] = max(0.3, min(2.0, ls))
    else:
        out["label_scale"] = 0.78

    if "tremor" in raw and raw["tremor"] is not None:
        tr = _finite_float(raw["tremor"], "tremor")
        if tr < 0.0:
            raise SketchError("tremor must be non-negative")
        out["tremor"] = max(0.0, min(5.0, tr))
    else:
        out["tremor"] = 0.55

    for pad_key in ("pad_left", "pad_right", "pad_top", "pad_bottom"):
        if pad_key in raw and raw[pad_key] is not None:
            pv = _finite_float(raw[pad_key], pad_key)
            if pv < 0.0:
                raise SketchError(f"{pad_key} must be non-negative")
            out[pad_key] = pv

    for lbl_key in ("xlabel", "ylabel"):
        if lbl_key in raw and raw[lbl_key] is not None:
            out[lbl_key] = _str_field(raw[lbl_key], lbl_key)

    out["xticks"] = _validate_ticks(raw["xticks"], "xticks") if "xticks" in raw and raw["xticks"] is not None else []
    out["yticks"] = _validate_ticks(raw["yticks"], "yticks") if "yticks" in raw and raw["yticks"] is not None else []

    total_points = 0

    def _add_points(n: int) -> None:
        nonlocal total_points
        total_points += n
        if total_points > MAX_INPUT_POINTS:
            raise SketchError(f"sketch exceeds maximum point count ({MAX_INPUT_POINTS})")

    lines_out: list[dict[str, Any]] = []
    if "lines" in raw and raw["lines"] is not None:
        if not isinstance(raw["lines"], list):
            raise SketchError("lines must be a list")
        for idx, item in enumerate(raw["lines"]):
            if not isinstance(item, dict):
                raise SketchError(f"lines[{idx}] must be an object")
            if "points" not in item or not isinstance(item["points"], list) or len(item["points"]) < 2:
                raise SketchError(f"lines[{idx}].points must be a list of at least 2 [x, y] pairs")
            _add_points(len(item["points"]))
            pts = [_point2(p, f"lines[{idx}].points[{j}]") for j, p in enumerate(item["points"])]
            dash = _choice(item["dash"], VALID_DASHES, f"lines[{idx}].dash") if "dash" in item and item["dash"] is not None else "solid"
            lines_out.append({"points": pts, "dash": dash})
    out["lines"] = lines_out

    series_out: list[dict[str, Any]] = []
    if "series" in raw and raw["series"] is not None:
        if not isinstance(raw["series"], list):
            raise SketchError("series must be a list")
        for idx, item in enumerate(raw["series"]):
            if not isinstance(item, dict):
                raise SketchError(f"series[{idx}] must be an object")
            if "points" not in item or not isinstance(item["points"], list) or len(item["points"]) < 1:
                raise SketchError(f"series[{idx}].points must be a non-empty list of [x, y] pairs")
            _add_points(len(item["points"]))
            pts = [_point2(p, f"series[{idx}].points[{j}]") for j, p in enumerate(item["points"])]
            dash = _choice(item["dash"], VALID_DASHES, f"series[{idx}].dash") if "dash" in item and item["dash"] is not None else "solid"
            entry: dict[str, Any] = {"points": pts, "dash": dash}
            if "label" in item and item["label"] is not None:
                entry["label"] = _str_field(item["label"], f"series[{idx}].label")
            if "label_at" in item and item["label_at"] is not None:
                entry["label_at"] = _point2(item["label_at"], f"series[{idx}].label_at")
            entry["align"] = (
                _choice(item["align"], VALID_ALIGNS, f"series[{idx}].align")
                if "align" in item and item["align"] is not None
                else "left"
            )
            entry["dx"] = _finite_float(item["dx"], f"series[{idx}].dx") if "dx" in item and item["dx"] is not None else 0.0
            entry["dy"] = _finite_float(item["dy"], f"series[{idx}].dy") if "dy" in item and item["dy"] is not None else 0.0
            series_out.append(entry)
    out["series"] = series_out

    arrows_out: list[dict[str, Any]] = []
    if "arrows" in raw and raw["arrows"] is not None:
        if not isinstance(raw["arrows"], list):
            raise SketchError("arrows must be a list")
        for idx, item in enumerate(raw["arrows"]):
            if not isinstance(item, dict):
                raise SketchError(f"arrows[{idx}] must be an object")
            if "from" not in item or "to" not in item:
                raise SketchError(f"arrows[{idx}] must have 'from' and 'to'")
            _add_points(2)
            arrows_out.append(
                {
                    "from": _point2(item["from"], f"arrows[{idx}].from"),
                    "to": _point2(item["to"], f"arrows[{idx}].to"),
                    "both": _bool_field(item["both"], f"arrows[{idx}].both")
                    if "both" in item and item["both"] is not None
                    else False,
                }
            )
    out["arrows"] = arrows_out

    points_out: list[dict[str, Any]] = []
    if "points" in raw and raw["points"] is not None:
        if not isinstance(raw["points"], list):
            raise SketchError("points must be a list")
        for idx, item in enumerate(raw["points"]):
            if not isinstance(item, dict):
                raise SketchError(f"points[{idx}] must be an object")
            if "at" not in item:
                raise SketchError(f"points[{idx}] must have 'at'")
            _add_points(1)
            entry = {"at": _point2(item["at"], f"points[{idx}].at")}
            if "label" in item and item["label"] is not None:
                entry["label"] = _str_field(item["label"], f"points[{idx}].label")
            entry["align"] = (
                _choice(item["align"], VALID_ALIGNS, f"points[{idx}].align")
                if "align" in item and item["align"] is not None
                else "left"
            )
            if "dx" in item and item["dx"] is not None:
                entry["dx"] = _finite_float(item["dx"], f"points[{idx}].dx")
            if "dy" in item and item["dy"] is not None:
                entry["dy"] = _finite_float(item["dy"], f"points[{idx}].dy")
            points_out.append(entry)
    out["points"] = points_out

    texts_out: list[dict[str, Any]] = []
    if "texts" in raw and raw["texts"] is not None:
        if not isinstance(raw["texts"], list):
            raise SketchError("texts must be a list")
        for idx, item in enumerate(raw["texts"]):
            if not isinstance(item, dict):
                raise SketchError(f"texts[{idx}] must be an object")
            if "at" not in item or "text" not in item:
                raise SketchError(f"texts[{idx}] must have 'at' and 'text'")
            texts_out.append(
                {
                    "at": _point2(item["at"], f"texts[{idx}].at"),
                    "text": _str_field(item["text"], f"texts[{idx}].text"),
                    "align": _choice(item["align"], VALID_ALIGNS, f"texts[{idx}].align")
                    if "align" in item and item["align"] is not None
                    else "left",
                    "dx": _finite_float(item["dx"], f"texts[{idx}].dx") if "dx" in item and item["dx"] is not None else 0.0,
                    "dy": _finite_float(item["dy"], f"texts[{idx}].dy") if "dy" in item and item["dy"] is not None else 0.0,
                }
            )
    out["texts"] = texts_out

    return out


def load_sketch(what: str, base_dir: str | Path | None) -> dict[str, Any]:
    """Resolve, read, parse, and validate a sketch JSON file."""
    path = resolve_sketch_path(what, base_dir)
    try:
        raw_text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise SketchError(f"cannot read sketch file {what!r}: {exc}") from None
    try:
        parsed = json.loads(raw_text, parse_constant=_reject_json_constant)
    except json.JSONDecodeError as exc:
        raise SketchError(f"invalid JSON in sketch file {what!r}: {exc.msg}") from None
    return validate_spec(parsed)


def _in_rect(x: float, y: float, xmin: float, xmax: float, ymin: float, ymax: float) -> bool:
    ex = 1e-9 * max(1.0, xmax - xmin)
    ey = 1e-9 * max(1.0, ymax - ymin)
    return (xmin - ex) <= x <= (xmax + ex) and (ymin - ey) <= y <= (ymax + ey)


def _clip_segment(
    p0: tuple[float, float],
    p1: tuple[float, float],
    xmin: float,
    xmax: float,
    ymin: float,
    ymax: float,
) -> tuple[tuple[float, float], tuple[float, float], bool, bool] | None:
    """Liang-Barsky clip of segment ``p0->p1`` against ``[xmin, xmax] x [ymin, ymax]``."""
    x0, y0 = p0
    x1, y1 = p1
    dx = x1 - x0
    dy = y1 - y0
    t0 = 0.0
    t1 = 1.0
    for p, q in ((-dx, x0 - xmin), (dx, xmax - x0), (-dy, y0 - ymin), (dy, ymax - y0)):
        if p == 0.0:
            if q < 0.0:
                return None
        else:
            t = q / p
            if p < 0.0:
                if t > t1:
                    return None
                if t > t0:
                    t0 = t
            else:
                if t < t0:
                    return None
                if t < t1:
                    t1 = t
    q0 = (x0 + t0 * dx, y0 + t0 * dy)
    q1 = (x0 + t1 * dx, y0 + t1 * dy)
    return q0, q1, t0 > 0.0, t1 < 1.0


def _clip_polyline(
    pts: list[tuple[float, float]],
    xmin: float,
    xmax: float,
    ymin: float,
    ymax: float,
) -> list[list[tuple[float, float]]]:
    """Clip a polyline to ``[xmin, xmax] x [ymin, ymax]``, splitting on exits."""
    if not pts:
        return []
    if len(pts) == 1:
        return [pts] if _in_rect(pts[0][0], pts[0][1], xmin, xmax, ymin, ymax) else []
    runs: list[list[tuple[float, float]]] = []
    cur: list[tuple[float, float]] = []
    for a, b in zip(pts, pts[1:]):
        clipped = _clip_segment(a, b, xmin, xmax, ymin, ymax)
        if clipped is None:
            if cur:
                runs.append(cur)
                cur = []
            continue
        q0, q1, clip_start, clip_end = clipped
        if not cur or clip_start:
            if cur:
                runs.append(cur)
            cur = [q0, q1]
        else:
            cur.append(q1)
        if clip_end:
            runs.append(cur)
            cur = []
    if cur:
        runs.append(cur)
    return runs


def _resample(pts: np.ndarray, step: float, *, max_points: int = MAX_RESAMPLED_POINTS_PER_CURVE) -> np.ndarray:
    if len(pts) < 2:
        return pts
    seg = np.hypot(*np.diff(pts, axis=0).T)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    if s[-1] < 1e-9 or not np.isfinite(s[-1]):
        return pts
    n = min(max(2, max_points), max(2, int(np.ceil(s[-1] / step)) + 1))
    t = np.linspace(0.0, s[-1], n)
    return np.stack([np.interp(t, s, pts[:, 0]), np.interp(t, s, pts[:, 1])], axis=1)


def _hand_curve(
    pts: np.ndarray,
    rng: np.random.Generator,
    amp: float,
    *,
    max_points: int = MAX_RESAMPLED_POINTS_PER_CURVE,
    bounds: tuple[float, float, float, float] | None = None,
) -> np.ndarray:
    """A curve through ``pts`` with a slow, small sideways tremor."""
    p = _resample(pts, 1.2, max_points=max_points)
    if len(p) < 3 or amp <= 0.0:
        out = p.astype(np.float32)
    else:
        noise = rng.normal(0.0, 1.0, len(p))
        k = max(3, len(p) // 25)
        kernel = np.hanning(2 * k + 1)
        kernel /= kernel.sum()
        noise = np.convolve(np.pad(noise, k, mode="edge"), kernel, mode="valid")[: len(p)]
        noise *= amp / (np.abs(noise).max() + 1e-9)
        d = np.gradient(p, axis=0)
        nrm = np.stack([-d[:, 1], d[:, 0]], axis=1)
        nrm /= np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-9
        out = (p + nrm * noise[:, None]).astype(np.float32)
    if bounds is not None and len(out):
        bx0, bx1, by0, by1 = bounds
        out[:, 0] = np.clip(out[:, 0], bx0, bx1)
        out[:, 1] = np.clip(out[:, 1], by0, by1)
    return out


def _dashes(curve: np.ndarray, on: float, off: float) -> list[Stroke]:
    if len(curve) < 2:
        return [curve]
    seg = np.hypot(*np.diff(curve, axis=0).T)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    if s[-1] < 1e-9:
        return [curve]
    out = []
    a = 0.0
    while a < s[-1]:
        b = min(a + on, s[-1])
        idx = np.flatnonzero((s >= a) & (s <= b))
        if len(idx) >= 2:
            out.append(curve[idx])
        elif len(idx) == 1:
            out.append(curve[[idx[0], min(idx[0] + 1, len(curve) - 1)]])
        a = b + off
    return out


def _styled(curve: np.ndarray, dash: str, *, max_points: int = MAX_RESAMPLED_POINTS_PER_CURVE) -> list[Stroke]:
    if dash in ("dash", "dot"):
        curve = _resample(np.asarray(curve, dtype=np.float64), 0.5, max_points=max_points).astype(np.float32)
    if dash == "dash":
        return _dashes(curve, 5.0, 3.2)
    if dash == "dot":
        return _dashes(curve, 0.9, 2.6)
    return [curve]


def _arrow_head(tip: np.ndarray, direction: np.ndarray, rng: np.random.Generator, size: float) -> list[Stroke]:
    d = direction / (np.linalg.norm(direction) + 1e-9)
    out = []
    for ang in (0.42, -0.42):
        c, s = np.cos(ang), np.sin(ang)
        back = -np.array([c * d[0] - s * d[1], s * d[0] + c * d[1]])
        end = tip + back * size * rng.uniform(0.9, 1.1)
        out.append(handdrawn.wobbly_line(tuple(end), tuple(tip), rng, wobble=0.02, max_wobble=0.4))
    return out


class _Labeler:
    def __init__(self, setter, size: float):
        self.setter = setter
        self.size = size

    def box(self, text: str):
        from .document import Math, Text
        from .layout import InkBox, _hcat
        from .markdown import parse_inline

        if not text or not text.strip():
            return InkBox([], 0.0, 0.0, 0.0)
        parts = []
        for item in parse_inline(text):
            if isinstance(item, Math):
                if item.latex.strip():
                    parts.append(self.setter.formula(item.latex.strip(), self.size, inline=True))
            elif isinstance(item, Text):
                for w in item.text.split():
                    parts.append(self.setter.word(w, self.size, style=item.style))
        if not parts:
            return InkBox([], 0.0, 0.0, 0.0)
        return _hcat(parts, [0.33 * self.size] * (len(parts) - 1))


def sketch_box(dl, raw_spec: dict[str, Any], rng: np.random.Generator, *, default_width: float = 0.75):
    """Build the sketch as an :class:`InkBox` and its width.

    Stroke coordinates follow :class:`~deepcursive.layout.InkBox`: x to the
    right, y *down*, the box spans ``y`` from ``-height`` (top) to ``0``.
    """
    from .layout import InkBox, _scaled

    spec = validate_spec(raw_spec)
    o = dl.opt
    width_frac = spec.get("width", max(0.2, min(1.0, float(default_width))))
    width = max(0.2, min(1.0, float(width_frac))) * o.text_width
    rows = int(spec["rows"])
    height = rows * o.pitch - 0.5 * o.pitch
    size = float(spec["label_scale"]) * o.font_size
    lab = _Labeler(dl.setter, size)
    strokes: list[Stroke] = []

    has_axes = bool(spec["axes"])
    xlabel_text = spec.get("xlabel", "")
    ylabel_text = spec.get("ylabel", "")
    xlabel_box = lab.box(xlabel_text) if (has_axes and xlabel_text) else None
    ylabel_box = lab.box(ylabel_text) if (has_axes and ylabel_text) else None

    # Reserve room for axes, ticks and axis labels so ink stays inside [0, width] x [-height, 0].
    default_right = 1.2 * size
    if xlabel_box is not None and xlabel_box.strokes:
        max_xlab_w = max(1.0, 0.35 * width)
        if xlabel_box.width > max_xlab_w:
            xlabel_box = _scaled(xlabel_box, max_xlab_w / xlabel_box.width)
        default_right = max(default_right, 0.85 * size + xlabel_box.width + 0.25 * size)
    default_top = 0.95 * size if (ylabel_box is not None and ylabel_box.strokes) else 0.6 * size

    left = float(spec.get("pad_left", 2.6 * size if has_axes else 0.3 * size))
    bottom = float(spec.get("pad_bottom", 2.4 * size if has_axes else 0.3 * size))
    right = float(spec.get("pad_right", default_right))
    top = float(spec.get("pad_top", default_top))
    x0, x1 = left, width - right
    y0, y1 = -bottom, -height + top  # bottom and top of the plot area (y down)
    if x1 - x0 < 10.0 or y0 - y1 < 10.0:
        raise SketchError("sketch plot area is too small for the requested padding and size")

    (xa, xb), (ya, yb) = spec["xlim"], spec["ylim"]
    xmin, xmax = min(xa, xb), max(xa, xb)
    ymin, ymax = min(ya, yb), max(ya, yb)
    plot_bounds = (min(x0, x1), max(x0, x1), min(y0, y1), max(y0, y1))

    def tx(x: float, y: float) -> tuple[float, float]:
        return (
            x0 + (x - xa) / (xb - xa) * (x1 - x0),
            y0 + (y - ya) / (yb - ya) * (y1 - y0),
        )

    def place_box(box, anchor: tuple[float, float], *, align: str = "left", dx: float = 0.0, dy: float = 0.0,
                  vcenter: bool = True, clamp_x: bool = True) -> None:
        if not box.strokes:
            return
        ax, ay = anchor
        bx = ax + dx - (box.width if align == "right" else 0.5 * box.width if align == "center" else 0.0)
        by = ay - dy + (0.35 * size if vcenter else 0.0)
        if clamp_x:
            if box.width <= width:
                bx = max(0.0, min(width - box.width, bx))
            else:
                bx = 0.0
        by = max(-height + box.ascent, min(-box.descent, by))
        strokes.extend(box.shifted(bx, by))

    def put(text: str, anchor: tuple[float, float], align: str = "left", dx: float = 0.0, dy: float = 0.0,
            vcenter: bool = True) -> None:
        place_box(lab.box(text), anchor, align=align, dx=dx, dy=dy, vcenter=vcenter)

    if has_axes:
        ox_d = min(max(spec["origin"][0], xmin), xmax)
        oy_d = min(max(spec["origin"][1], ymin), ymax)
        ox, oy = tx(ox_d, oy_d)
        xend = (x1 + 0.6 * size, oy)
        yend = (ox, y1 - 0.3 * size)
        strokes.append(handdrawn.wobbly_line((x0 - 0.2 * size, oy), xend, rng, wobble=0.004, max_wobble=0.9))
        strokes += _arrow_head(np.array(xend), np.array([1.0, 0.0]), rng, 0.45 * size)
        strokes.append(handdrawn.wobbly_line((ox, y0 + 0.2 * size), yend, rng, wobble=0.004, max_wobble=0.9))
        strokes += _arrow_head(np.array(yend), np.array([0.0, -1.0]), rng, 0.45 * size)
        for xv, text in spec["xticks"]:
            if not (xmin <= xv <= xmax):
                continue
            px, _ = tx(xv, oy_d)
            strokes.append(handdrawn.wobbly_line((px, oy - 0.22 * size), (px, oy + 0.22 * size), rng, wobble=0.02))
            put(text, (px, oy + 1.25 * size), align="center", vcenter=False)
        for yv, text in spec["yticks"]:
            if not (ymin <= yv <= ymax):
                continue
            _, py = tx(ox_d, yv)
            strokes.append(handdrawn.wobbly_line((ox - 0.22 * size, py), (ox + 0.22 * size, py), rng, wobble=0.02))
            put(text, (ox - 0.45 * size, py), align="right")
        if xlabel_box is not None and xlabel_box.strokes:
            # Place to the right of the x-axis arrow, vertically aligned with the axis,
            # so it never collides with x-ticks below the axis or overflows the frame.
            place_box(xlabel_box, (xend[0] + 0.25 * size, oy), align="left", vcenter=True)
        if ylabel_box is not None and ylabel_box.strokes:
            place_box(ylabel_box, (ox + 0.45 * size, yend[1] + 0.2 * size), align="left", vcenter=True)

    tremor = float(spec["tremor"])
    point_budget = MAX_TOTAL_RESAMPLED_POINTS

    def _curve_cap() -> int:
        return min(MAX_RESAMPLED_POINTS_PER_CURVE, max(2, point_budget))

    def _spend(new_strokes: list[Stroke]) -> None:
        nonlocal point_budget
        used = sum(len(s) for s in new_strokes)
        point_budget = max(0, point_budget - used)

    for line in spec["lines"]:
        for run in _clip_polyline(line["points"], xmin, xmax, ymin, ymax):
            if len(run) < 2 or point_budget < 2:
                continue
            pts = np.array([tx(x, y) for x, y in run], dtype=np.float64)
            cap = _curve_cap()
            if len(pts) == 2:
                curve = handdrawn.wobbly_line(tuple(pts[0]), tuple(pts[1]), rng, wobble=0.006, max_wobble=0.8)
            else:
                curve = _hand_curve(pts, rng, tremor, max_points=cap, bounds=plot_bounds)
            styled = _styled(np.asarray(curve, dtype=np.float32), line["dash"], max_points=cap)
            _spend(styled)
            strokes += styled

    for ser in spec["series"]:
        runs = _clip_polyline(ser["points"], xmin, xmax, ymin, ymax)
        for run in runs:
            if point_budget < 2:
                break
            pts = np.array([tx(x, y) for x, y in run], dtype=np.float64)
            cap = _curve_cap()
            curve = _hand_curve(pts, rng, tremor, max_points=cap, bounds=plot_bounds)
            styled = _styled(curve, ser["dash"], max_points=cap)
            _spend(styled)
            strokes += styled
        if ser.get("label"):
            at = ser.get("label_at")
            if at is None:
                if runs:
                    at = runs[-1][-1]
                elif _in_rect(ser["points"][-1][0], ser["points"][-1][1], xmin, xmax, ymin, ymax):
                    at = ser["points"][-1]
            if at is not None and _in_rect(at[0], at[1], xmin, xmax, ymin, ymax):
                put(ser["label"], tx(at[0], at[1]), align=ser["align"], dx=ser["dx"], dy=ser["dy"])

    for ar in spec["arrows"]:
        clipped = _clip_segment(ar["from"], ar["to"], xmin, xmax, ymin, ymax)
        if clipped is None:
            continue
        q0, q1, clip_start, clip_end = clipped
        a = np.array(tx(*q0), dtype=np.float64)
        b = np.array(tx(*q1), dtype=np.float64)
        strokes.append(handdrawn.wobbly_line(tuple(a), tuple(b), rng, wobble=0.01, max_wobble=0.6))
        if not clip_end:
            strokes += _arrow_head(b, b - a, rng, 0.4 * size)
        if ar["both"] and not clip_start:
            strokes += _arrow_head(a, a - b, rng, 0.4 * size)

    for pt in spec["points"]:
        px_d, py_d = pt["at"]
        if not _in_rect(px_d, py_d, xmin, xmax, ymin, ymax):
            continue
        c = tx(px_d, py_d)
        for _ in range(3):  # a filled-in blob: a few short overlapping strokes
            strokes.append(handdrawn.dot(c, 0.42 * size, rng))
        if pt.get("label"):
            put(
                pt["label"],
                c,
                align=pt["align"],
                dx=float(pt.get("dx", 0.35 * size)),
                dy=float(pt.get("dy", 0.35 * size)),
            )

    for t in spec["texts"]:
        tx_d, ty_d = t["at"]
        if not _in_rect(tx_d, ty_d, xmin, xmax, ymin, ymax):
            continue
        put(t["text"], tx(tx_d, ty_d), align=t["align"], dx=t["dx"], dy=t["dy"])

    return InkBox(strokes, width, height + 1.0, 1.0), width


__all__ = [
    "MAX_ROWS",
    "MAX_SKETCH_BYTES",
    "MIN_ROWS",
    "SKETCH_SUFFIX",
    "SketchError",
    "is_sketch_name",
    "load_sketch",
    "resolve_sketch_path",
    "sketch_box",
    "validate_spec",
]
