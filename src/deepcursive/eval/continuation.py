"""Style continuation experiment: does the model continue an ink in its style?

A human writes the first strokes of a formula (the *prefix*); the model is
forced through those ink tokens and then samples the rest. If the rest follows
the slant and size of the prefix, style conditioning by prompting is viable.

Conventions (same as :mod:`deepcursive.model.inkcode`): model units, y down.
Slant is measured in degrees from vertical, **positive = leaning right** (the
top of a downstroke is to the right of its bottom). :func:`shear_strokes` uses
the same sign: ``shear_strokes(s, +15)`` makes the ink lean 15 degrees more to
the right, i.e. ``x' = x - tan(angle) * y`` with y pointing down.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
import torch
import torch.nn.functional as F

from ..model.inkcode import BOS, EOS, PAD, InkCodec

SLANT_WINDOW_DEG = 35.0  # segments within this angle of vertical count for slant
SLANT_CHORD = 0.2  # chord length (model units) for slant segments
SIZE_MIN_HEIGHT = 0.15  # strokes lower than this (model units) do not count for size


# ---- prefix-forced sampling -------------------------------------------------
@torch.no_grad()
def generate_with_prefix(
    model,
    latex: torch.Tensor,
    prefixes: Sequence[Sequence[int]],
    source: torch.Tensor | None = None,
    max_len: int = 1024,
    temperature: float = 0.7,
    top_p: float = 0.95,
    generator: torch.Generator | None = None,
) -> list[list[int]]:
    """Like ``InkTransformer.generate``, but row ``i`` is forced through
    ``prefixes[i]`` (ink tokens starting with BOS, without EOS) before it
    samples freely.

    The loop mirrors ``generate`` step by step: the pen position fed to the
    decoder is the running sum of the token deltas of everything fed so far
    (forced or sampled), the grammar mask and top-p filter are the same, and a
    multinomial draw is made for the whole batch at every step, forced or not.
    So the RNG stream is consumed exactly as in ``generate`` and with prefixes
    that are just ``[BOS]`` the output is identical to ``generate`` for the
    same generator. Forced positions simply overwrite the draw.
    """
    was_training = model.training
    model.eval()
    device = latex.device
    batch = latex.shape[0]
    if len(prefixes) != batch:
        raise ValueError("one prefix per LaTeX row")
    for prefix in prefixes:
        if not prefix or int(prefix[0]) != BOS or EOS in [int(t) for t in prefix]:
            raise ValueError("a prefix starts with BOS and contains no EOS")
    if source is None:
        source = torch.zeros(batch, dtype=torch.long, device=device)
    lengths = torch.tensor([len(p) for p in prefixes], device=device)
    longest = int(lengths.max())
    forced = torch.full((batch, max(longest, 1)), PAD, dtype=torch.long, device=device)
    for i, prefix in enumerate(prefixes):
        forced[i, : len(prefix)] = torch.tensor([int(t) for t in prefix], device=device)

    memory, cross_mask = model.encode(latex, source)
    cross_kvs = [layer.cross_attn.keys_values(memory) for layer in model.decoder]
    caches: list = [None] * len(model.decoder)

    tokens = torch.full((batch, 1), BOS, dtype=torch.long, device=device)
    pen = torch.zeros(batch, 2, device=device)
    done = torch.zeros(batch, dtype=torch.bool, device=device)
    for t in range(1, max_len):  # t = index of the token chosen in this step
        current = tokens[:, -1]
        pen = pen + model.delta_table[current]
        x = model._embed_ink(current[:, None], pen[:, None, :], source)
        for i, layer in enumerate(model.decoder):
            x, caches[i] = layer.step(x, caches[i], cross_kvs[i], cross_mask)
        logits = model.head(model.dec_norm(x))[:, 0].float()
        logits = logits.masked_fill(~model._grammar_mask(current), float("-inf"))
        if temperature <= 0:
            choice = logits.argmax(dim=-1)
        else:
            probs = F.softmax(logits / temperature, dim=-1)
            if top_p < 1.0:
                sorted_probs, order = probs.sort(dim=-1, descending=True)
                keep = sorted_probs.cumsum(dim=-1) - sorted_probs < top_p
                sorted_probs = sorted_probs * keep
                probs = torch.zeros_like(probs).scatter(1, order, sorted_probs)
                probs = probs / probs.sum(dim=-1, keepdim=True)
            choice = torch.multinomial(probs.cpu(), 1, generator=generator)[:, 0].to(device)
        if t < longest:
            in_prefix = lengths > t
            choice = torch.where(in_prefix, forced[:, t], choice)
        choice = torch.where(done, torch.full_like(choice, PAD), choice)
        tokens = torch.cat([tokens, choice[:, None]], dim=1)
        done = done | (choice == EOS)
        if bool(done.all()):
            break
    if was_training:
        model.train()
    out = []
    for row in tokens.tolist():
        if EOS in row:
            row = row[: row.index(EOS) + 1]
        out.append([t for t in row if t != PAD])
    return out


# ---- ink manipulation -------------------------------------------------------
def shear_strokes(strokes: Sequence[np.ndarray], angle_deg: float) -> list[np.ndarray]:
    """Horizontal shear about the origin; positive angle leans right (y down)."""
    k = -math.tan(math.radians(angle_deg))
    out = []
    for s in strokes:
        s = np.asarray(s, dtype=np.float64).copy()
        s[:, 0] = s[:, 0] + k * s[:, 1]
        out.append(s)
    return out


def scale_strokes(strokes: Sequence[np.ndarray], factor: float) -> list[np.ndarray]:
    """Scale about the bounding-box centre of ``strokes``, then translate so the
    first point is back at the origin (as ``normalize`` guarantees). The
    translation does not change any size, so this equals scaling about the
    first point."""
    pts = np.concatenate([np.asarray(s, dtype=np.float64) for s in strokes], axis=0)
    centre = (pts.min(axis=0) + pts.max(axis=0)) / 2
    scaled = [(np.asarray(s, dtype=np.float64) - centre) * factor + centre for s in strokes]
    origin = scaled[0][0].copy()
    return [s - origin for s in scaled]


def stroke_starts(tokens: Sequence[int], codec: InkCodec) -> list[int]:
    """Indices of the jump-x tokens (one per stroke)."""
    lo, hi = codec.jx_offset, codec.jy_offset
    return [i for i, t in enumerate(tokens) if lo <= int(t) < hi]


def half_cut(tokens: Sequence[int], codec: InkCodec) -> int:
    """Number of strokes in the first half: the pen-up boundary closest to 50 %
    of the ink tokens (BOS/EOS excluded), with at least one stroke on each side.
    Returns 0 for inks with fewer than two strokes."""
    starts = stroke_starts(tokens, codec)
    if len(starts) < 2:
        return 0
    n_ink = sum(1 for t in tokens if int(t) not in (BOS, EOS, PAD))
    middle = 1 + n_ink / 2  # position of the token at 50 % (BOS is at 0)
    # boundary before stroke k (k = 1 .. n-1) sits at token index starts[k]
    best = min(range(1, len(starts)), key=lambda k: (abs(starts[k] - middle), k))
    return best


def prefix_tokens(strokes: Sequence[np.ndarray], codec: InkCodec) -> list[int]:
    """Ink tokens of ``strokes`` as a forced prefix (BOS, no EOS).

    The encoder aims every token from the reconstructed pen position, so these
    are exactly the first tokens of the encoding of any longer ink that starts
    with the same strokes."""
    return [int(t) for t in codec.encode(strokes)[:-1]]


# ---- style measures ---------------------------------------------------------
def _weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    order = np.argsort(values)
    v, w = values[order], weights[order]
    cum = np.cumsum(w)
    return float(v[np.searchsorted(cum, 0.5 * cum[-1])])


def _resample(stroke: np.ndarray, spacing: float) -> np.ndarray:
    """Points every ``spacing`` along the arc (end points kept)."""
    seg = np.hypot(*np.diff(stroke, axis=0).T)
    total = float(seg.sum())
    if total <= 0:
        return stroke[:1]
    n = max(1, int(round(total / spacing)))
    arc = np.concatenate([[0.0], np.cumsum(seg)])
    at = np.linspace(0.0, total, n + 1)
    return np.stack([np.interp(at, arc, stroke[:, 0]), np.interp(at, arc, stroke[:, 1])], axis=1)


def slant_deg(strokes: Sequence[np.ndarray], window: float = SLANT_WINDOW_DEG, chord: float = SLANT_CHORD) -> float:
    """Length-weighted median angle from vertical of near-vertical segments.

    Segments are chords of about ``chord`` model units along each stroke, so
    the codec's direction quantization (one step = 0.05 units, 3.75 degrees
    apart) is averaged out instead of making the median jump between
    quantized directions. Degrees, positive = leaning right; NaN if no segment
    qualifies."""
    angles, weights = [], []
    for s in strokes:
        s = np.asarray(s, dtype=np.float64)
        if len(s) < 2:
            continue
        s = _resample(s, chord)
        if len(s) < 2:
            continue
        d = np.diff(s, axis=0)
        length = np.hypot(d[:, 0], d[:, 1])
        ok = length > 0
        d, length = d[ok], length[ok]
        # orient every segment downwards (dy >= 0); leaning right = dx < 0 then
        sign = np.where(d[:, 1] < 0, -1.0, 1.0)
        dx, dy = d[:, 0] * sign, d[:, 1] * sign
        angle = np.degrees(np.arctan2(-dx, dy))
        near = np.abs(angle) <= window
        angles.append(angle[near])
        weights.append(length[near])
    if not angles:
        return float("nan")
    a, w = np.concatenate(angles), np.concatenate(weights)
    if len(a) == 0 or w.sum() <= 0:
        return float("nan")
    return _weighted_median(a, w)


def size_units(strokes: Sequence[np.ndarray], min_height: float = SIZE_MIN_HEIGHT) -> float:
    """Median bounding-box height of strokes taller than ``min_height``."""
    heights = [float(np.ptp(np.asarray(s)[:, 1])) for s in strokes if len(s) > 0]
    heights = [h for h in heights if h > min_height]
    return float(np.median(heights)) if heights else float("nan")


# ---- statistics -------------------------------------------------------------
def _ranks(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x), dtype=np.float64)
    ranks[order] = np.arange(len(x), dtype=np.float64)
    for value in np.unique(x):  # average ranks of ties
        tied = x == value
        if tied.sum() > 1:
            ranks[tied] = ranks[tied].mean()
    return ranks


def spearman(x: Sequence[float], y: Sequence[float]) -> tuple[float, int]:
    """Spearman rho over pairs where both are finite; returns ``(rho, n)``."""
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    ok = np.isfinite(x) & np.isfinite(y)
    n = int(ok.sum())
    if n < 3:
        return float("nan"), n
    rx, ry = _ranks(x[ok]), _ranks(y[ok])
    if rx.std() == 0 or ry.std() == 0:
        return float("nan"), n
    return float(np.corrcoef(rx, ry)[0, 1]), n


def bootstrap_ci(values: Sequence[float], stat=np.mean, n_boot: int = 2000, seed: int = 0) -> tuple[float, float]:
    """Percentile 95 % interval of ``stat`` over resampled items."""
    v = np.asarray(values, dtype=np.float64)
    if len(v) < 2:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(v), size=(n_boot, len(v)))
    stats = np.array([stat(v[row]) for row in idx])
    return float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))


def shear_slope(applied: Sequence[float], measured: Sequence[float]) -> float:
    """Least-squares slope of ``measured`` against ``applied`` (finite pairs)."""
    a, m = np.asarray(applied, dtype=np.float64), np.asarray(measured, dtype=np.float64)
    ok = np.isfinite(a) & np.isfinite(m)
    a, m = a[ok], m[ok]
    if len(a) < 2 or np.ptp(a) == 0:
        return float("nan")
    a0 = a - a.mean()
    return float((a0 * (m - m.mean())).sum() / (a0 * a0).sum())
