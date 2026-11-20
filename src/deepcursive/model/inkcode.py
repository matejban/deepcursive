"""Ink <-> discrete token codec for the formula model.

An ink becomes a sequence of integer tokens:

    BOS  JX JY  S S S ...  JX JY  S S ...  EOS

* ``JX``/``JY`` (pen up): a jump from the current pen position to the start
  of the next stroke, each axis quantized on a companded grid (fine near
  zero, coarser for long jumps).
* ``S`` (pen down): one step of fixed length in one of ``n_dirs`` directions.
  Straight parts may use longer steps (``levels``) to keep sequences short.

A stroke with no step tokens is a dot. The encoder is a feedback quantizer:
each token is aimed from the *reconstructed* pen position at the true path,
so quantization errors do not accumulate.

Coordinates are normalized first: 1 unit = filtered median stroke size
(roughly one symbol, see ``stroke_scale``), origin at the first point of the
first stroke, y down.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass

import numpy as np

from ..ink import Stroke

PAD, BOS, EOS = 0, 1, 2
N_SPECIAL = 3


# Scale estimator (``stroke_scale``): which strokes count as "symbol-sized".
DOT_FRACTION = 0.25  # strokes smaller than this x the 90th percentile of sizes are dots
BAR_ASPECT = 3.5  # width > this x height ...
BAR_MEDIAN = 1.5  # ... and width > this x the plain median: a long horizontal bar


def stroke_scale(strokes: Sequence[np.ndarray]) -> float:
    """Filtered median of stroke sizes (size = max(width, height)).

    Dots and long horizontal bars (fraction bars, overlines, minus signs in a
    long row) do not say how big the symbols are, and their share varies a lot
    between formulas, so they are left out. On 3,000 synthetic inks (constant
    true font size) this cuts the p95/p5 spread of the estimate from 1.95
    (plain median) to 1.81; see ``scripts/measure_codec.py scale``.
    """
    wh = np.array([np.ptp(s, axis=0) for s in strokes], dtype=np.float64).reshape(-1, 2)
    width, height = wh[:, 0], wh[:, 1]
    sizes = wh.max(axis=1)
    plain = float(np.median(sizes))
    keep = ~((width > BAR_ASPECT * height) & (width > BAR_MEDIAN * plain))
    if not keep.any():
        return plain
    # Bars are dropped before the dot threshold is set: otherwise a formula
    # with several fraction bars puts its 90th percentile on a bar and the
    # threshold then removes the symbols as well.
    keep &= sizes >= DOT_FRACTION * float(np.percentile(sizes[keep], 90))
    return float(np.median(sizes[keep])) if keep.any() else plain


def normalize(strokes: Sequence[Stroke]) -> tuple[list[np.ndarray], float]:
    """Scale and shift an ink into model units. Returns ``(strokes, unit)``.

    ``unit`` (``stroke_scale``) is the size of one model unit in the input's
    coordinates. The origin is the first point of the first stroke, so the
    first jump is (0, 0) and the model never has to guess the height of the
    whole formula before it starts writing.
    """
    strokes = [np.asarray(s, dtype=np.float64) for s in strokes if len(s) > 0]
    if not strokes:
        return [], 1.0
    pts = np.concatenate(strokes, axis=0)
    diag = float(np.hypot(*np.ptp(pts, axis=0)))
    unit = stroke_scale(strokes)
    # Inks made mostly of dots/short dashes: fall back to the largest stroke.
    if unit < 0.02 * diag or unit <= 0:
        largest = max(float(np.ptp(s, axis=0).max()) for s in strokes)
        unit = largest if largest > 0 else max(diag, 1.0)
    origin = strokes[0][0].copy()
    return [(s - origin) / unit for s in strokes], unit


@dataclass(frozen=True)
class InkCodec:
    step: float = 0.05
    levels: tuple[int, ...] = (1, 2, 4, 8)
    n_dirs: int = 96
    chord_tol: float = 0.02
    jump_lin: float = 0.05
    jump_lin_bins: int = 120  # linear bins up to +-6 units ...
    jump_growth: float = 1.02  # ... then geometric up to +-jump_max
    jump_max: float = 60.0

    # ---- vocabulary layout -------------------------------------------------
    @property
    def n_step(self) -> int:
        return self.n_dirs * len(self.levels)

    @property
    def jump_values(self) -> np.ndarray:
        """Sorted bin centres for one jump axis (symmetric around zero)."""
        pos = [self.jump_lin * k for k in range(1, self.jump_lin_bins + 1)]
        while pos[-1] < self.jump_max:
            pos.append(pos[-1] * self.jump_growth)
        pos = np.array(pos)
        return np.concatenate([-pos[::-1], [0.0], pos])

    @property
    def n_jump(self) -> int:
        return len(self.jump_values)

    @property
    def step_offset(self) -> int:
        return N_SPECIAL

    @property
    def jx_offset(self) -> int:
        return N_SPECIAL + self.n_step

    @property
    def jy_offset(self) -> int:
        return self.jx_offset + self.n_jump

    @property
    def vocab_size(self) -> int:
        return self.jy_offset + self.n_jump

    def to_config(self) -> dict:
        return asdict(self)

    @classmethod
    def from_config(cls, config: dict) -> "InkCodec":
        config = dict(config)
        config["levels"] = tuple(config["levels"])
        return cls(**config)

    def delta_table(self) -> np.ndarray:
        """``(vocab_size, 2)`` pen displacement caused by each token."""
        table = np.zeros((self.vocab_size, 2), dtype=np.float32)
        angles = 2 * math.pi * np.arange(self.n_dirs) / self.n_dirs
        for li, level in enumerate(self.levels):
            lo = self.step_offset + li * self.n_dirs
            table[lo : lo + self.n_dirs, 0] = np.cos(angles) * self.step * level
            table[lo : lo + self.n_dirs, 1] = np.sin(angles) * self.step * level
        table[self.jx_offset : self.jx_offset + self.n_jump, 0] = self.jump_values
        table[self.jy_offset : self.jy_offset + self.n_jump, 1] = self.jump_values
        return table

    def token_kinds(self) -> np.ndarray:
        """Kind of each token: 0 special, 1 step, 2 jump-x, 3 jump-y."""
        kinds = np.zeros(self.vocab_size, dtype=np.int64)
        kinds[self.step_offset : self.jx_offset] = 1
        kinds[self.jx_offset : self.jy_offset] = 2
        kinds[self.jy_offset :] = 3
        return kinds

    # ---- encoding ----------------------------------------------------------
    def _quantize_jump(self, values: np.ndarray, target: float) -> int:
        i = int(np.searchsorted(values, target))
        if i <= 0:
            return 0
        if i >= len(values):
            return len(values) - 1
        return i if values[i] - target < target - values[i - 1] else i - 1

    def encode(self, strokes: Sequence[Stroke]) -> np.ndarray:
        """Tokens for strokes that are already in model units (see ``normalize``)."""
        jump_values = self.jump_values
        step, n_dirs, levels = self.step, self.n_dirs, self.levels
        dir_scale = n_dirs / (2 * math.pi)
        tol = self.chord_tol
        tokens = [BOS]
        px = py = 0.0
        for stroke in strokes:
            pts = np.asarray(stroke, dtype=np.float64)
            if len(pts) == 0:
                continue
            # pen-up jump to the stroke start
            jx = self._quantize_jump(jump_values, pts[0, 0] - px)
            px += float(jump_values[jx])
            jy = self._quantize_jump(jump_values, pts[0, 1] - py)
            py += float(jump_values[jy])
            tokens += [self.jx_offset + jx, self.jy_offset + jy]

            seg = np.hypot(*np.diff(pts, axis=0).T) if len(pts) > 1 else np.zeros(0)
            total = float(seg.sum())
            n = int(round(total / step))
            if n == 0:
                continue  # dot
            arc = np.concatenate([[0.0], np.cumsum(seg)])
            at = np.linspace(0.0, total, n + 1)
            xs = np.interp(at, arc, pts[:, 0]).tolist()
            ys = np.interp(at, arc, pts[:, 1]).tolist()
            k = 0
            while k < n:
                chosen = 0
                for li in range(len(levels) - 1, 0, -1):
                    level = levels[li]
                    if k + level > n:
                        continue
                    # accept a long step only where the path is straight enough
                    ax, ay = xs[k], ys[k]
                    bx, by = xs[k + level] - ax, ys[k + level] - ay
                    norm = math.hypot(bx, by)
                    if norm < 0.8 * level * step:
                        continue
                    ok = True
                    for j in range(k + 1, k + level):
                        if abs((xs[j] - ax) * by - (ys[j] - ay) * bx) > tol * norm:
                            ok = False
                            break
                    if ok:
                        chosen = li
                        break
                level = levels[chosen]
                angle = math.atan2(ys[k + level] - py, xs[k + level] - px)
                d = int(round(angle * dir_scale)) % n_dirs
                theta = d / dir_scale
                px += math.cos(theta) * step * level
                py += math.sin(theta) * step * level
                tokens.append(self.step_offset + chosen * n_dirs + d)
                k += level
        tokens.append(EOS)
        return np.asarray(tokens, dtype=np.int16)

    # ---- decoding ----------------------------------------------------------
    def decode(self, tokens: Sequence[int]) -> list[np.ndarray]:
        """Strokes in model units. Tolerates malformed sequences."""
        table = self.delta_table()
        jx_lo, jy_lo, step_lo = self.jx_offset, self.jy_offset, self.step_offset
        strokes: list[list[tuple[float, float]]] = []
        current: list[tuple[float, float]] | None = None
        px = py = 0.0
        pending_jump = False
        for token in tokens:
            token = int(token)
            if token == EOS:
                break
            if token < N_SPECIAL:
                continue
            dx, dy = table[token]
            px += float(dx)
            py += float(dy)
            if token >= jx_lo:  # pen-up
                if current is not None:
                    strokes.append(current)
                    current = None
                pending_jump = True
                if token >= jy_lo:  # stroke starts once both axes are set
                    current = [(px, py)]
                    pending_jump = False
            elif token >= step_lo:
                if current is None:  # step without a complete jump
                    current = [(px - float(dx), py - float(dy))]
                    pending_jump = False
                current.append((px, py))
        if current is not None:
            strokes.append(current)
        elif pending_jump:
            strokes.append([(px, py)])
        return [np.asarray(s, dtype=np.float32) for s in strokes]
