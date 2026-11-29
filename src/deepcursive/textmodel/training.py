"""Fine-tuning engine for Scrawler-open (``SiteDenoiser`` + ``Planner``).

Implements:
- CTC Viterbi forced alignment (:func:`ctc_forced_align`) using ``ckpt_ctc6``
  to obtain per-character ``durations`` for arbitrary writer lines.
- Vocabulary expansion (:func:`expand_scrawler_vocab`) adding Croatian
  diacritics ``č ć š ž đ Č Ć Š Ž Đ`` to ``ec``, ``ep``, ``en`` (keeping
  ``null_token`` at the last index) and ``planner.emb``, initialized from their
  ASCII base letters.
- DDPM ``x0``-prediction training loop matching ``scrawler/site_model.py``
  constants (``NOISE_STEPS=100``, ``ADVANCE=0.017``, ``SCALE_X=0.6``,
  ``SCALE_Y=0.25``), with self-conditioning (50%), CFG dropout (15%), EMA
  weights, cosine LR schedule, multi-writer replay mixing (BRUSH or JSONL),
  optional selective-freeze/adapter modes, checkpoint resume, JSONL loss
  logging, and periodic PNG snapshots of 6 fixed Croatian sentences.
"""

from __future__ import annotations

import copy
import json
import math
import pickle
import random
import time
import weakref
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .dataset import load_dataset, select_reference_lines
from .diacritics import HR_EXTRA_TOKENS, HR_INIT_PARENT, ascii_fold_text
from .strokes import (
    DEFAULT_STEP,
    TextLine,
    deltas_to_strokes,
    extract_diacritic_marks,
    render_lines_png,
    reorder_delayed_diacritics,
    strokes_to_deltas,
)
from .style_store import save_text_style

# Verified Scrawler constants (matching scrawler/text_model.py).
ADVANCE = 0.017
SCALE_X = 0.6
SCALE_Y = 0.25
NOISE_STEPS = 100
MAX_POINTS = 1200

DEFAULT_SAMPLE_SENTENCES: tuple[str, ...] = (
    "Šećer, đak, žaba, čvor, ćup",
    "Čovjek piše zadaću brže i ljepše.",
    "Nužan i dovoljan uvjet za rješenje.",
    "Rođendan je slađi uz svježi kolač.",
    "Teorija informacije mjeri entropiju.",
    "Đaci često traže lakše objašnjenje.",
)


def deltas_to_x0(deltas: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Convert ``(N, 3)`` ``(dx, dy, pen_up)`` into Scrawler's diffusion target
    ``x0`` of shape ``(N, 3)`` and binary ``pen_up`` target of shape ``(N,)``.

    Matches ``site_model.py`` inverse:
    ``points = [x0[:, 0] * SCALE_X + ADVANCE * idx, x0[:, 1] * SCALE_Y]``
    with ``pts = cumsum(deltas[:, :2])`` (``pts[0] == (0, 0)``) and
    ``x0[:, 2] = 2 * pen_up - 1`` (matching ``tanh(pen / 2)`` in ``[-1, 1]``).
    """
    arr = np.asarray(deltas, dtype=np.float32)
    n = len(arr)
    pts = np.cumsum(arr[:, :2], axis=0)
    idx = np.arange(n, dtype=np.float32)
    x_res = (pts[:, 0] - ADVANCE * idx) / SCALE_X
    y_res = pts[:, 1] / SCALE_Y
    pen_bin = (arr[:, 2] > 0.5).astype(np.float32)
    pen_x0 = 2.0 * pen_bin - 1.0
    x0 = np.stack([x_res, y_res, pen_x0], axis=1).astype(np.float32)
    return x0, pen_bin


def proportional_durations(total_points: int, num_chars: int) -> list[int]:
    """Fallback uniform/proportional durations summing strictly to ``total_points``."""
    if num_chars <= 0:
        return []
    if total_points <= num_chars:
        return [1] * num_chars
    base = total_points // num_chars
    rem = total_points - base * num_chars
    return [base + (1 if i < rem else 0) for i in range(num_chars)]


def ctc_forced_align(log_probs: np.ndarray, token_ids: Sequence[int], blank_id: int = 0) -> list[int]:
    """Viterbi CTC forced alignment returning per-character durations summing to ``T``.

    Parameters
    ----------
    log_probs:
        Array of shape ``(T, V)`` containing log-probabilities per time step.
    token_ids:
        Sequence of ``L`` non-blank target token IDs.
    blank_id:
        Index of the CTC blank token (0 in Scrawler's ``ckpt_ctc6``).
    """
    lp = np.asarray(log_probs, dtype=np.float64)
    T = lp.shape[0]
    L = len(token_ids)
    if L == 0:
        return []
    if T < L:
        return proportional_durations(T, L)

    # Extended CTC state sequence: [blank, c_0, blank, c_1, ..., c_{L-1}, blank]
    S = 2 * L + 1
    states = np.full(S, blank_id, dtype=np.int64)
    states[1::2] = np.asarray(token_ids, dtype=np.int64)

    neg_inf = -1e18
    dp = np.full((T, S), neg_inf, dtype=np.float64)
    bp = np.zeros((T, S), dtype=np.int32)

    dp[0, 0] = lp[0, states[0]]
    dp[0, 1] = lp[0, states[1]]

    # Vectorized over states S at each time step t.
    can_skip = np.zeros(S, dtype=bool)
    for s in range(2, S):
        if states[s] != blank_id and states[s] != states[s - 2]:
            can_skip[s] = True

    idx_s = np.arange(S)
    prev1 = np.maximum(idx_s - 1, 0)
    prev2 = np.maximum(idx_s - 2, 0)

    for t in range(1, T):
        emit = lp[t, states]
        v0 = dp[t - 1]
        v1 = np.where(idx_s >= 1, dp[t - 1, prev1], neg_inf)
        v2 = np.where(can_skip, dp[t - 1, prev2], neg_inf)

        best_val = v0.copy()
        best_src = idx_s.copy()

        m1 = v1 > best_val
        best_val = np.where(m1, v1, best_val)
        best_src = np.where(m1, prev1, best_src)

        m2 = v2 > best_val
        best_val = np.where(m2, v2, best_val)
        best_src = np.where(m2, prev2, best_src)

        dp[t] = best_val + emit
        bp[t] = best_src

    # Backtrack from the better of the final two valid CTC states (S-1 or S-2).
    end_s = S - 1 if dp[T - 1, S - 1] >= dp[T - 1, S - 2] else S - 2
    if dp[T - 1, end_s] <= neg_inf * 0.5:
        return proportional_durations(T, L)

    path = np.empty(T, dtype=np.int32)
    cur = end_s
    for t in range(T - 1, -1, -1):
        path[t] = cur
        cur = int(bp[t, cur])

    # Assign each frame t to the character index c in [0, L-1].
    # The recogniser fires its (short) CTC spike at the END of a character: on
    # lines generated by Scrawler itself, where the true per-character point
    # counts are known, the first spike frame sits at a median of 90% of the
    # character. The blank run in state 2*k (between the spikes of char k-1 and
    # char k) is therefore the body of char k and belongs to it, not to char
    # k-1. Assigning it to k-1 shifts every boundary about one character late
    # (18.6 points on average vs 1.7 with this rule) and trains the denoiser on
    # conditioning that never occurs at inference, where the planner's
    # durations are used. Trailing blanks (state 2*L) go to the last character.
    char_at_t = np.clip(path // 2, 0, L - 1)
    counts = np.bincount(char_at_t, minlength=L).astype(int)

    # Guarantee every character gets at least 1 point while keeping sum == T.
    while (counts == 0).any():
        z = int(np.argmax(counts == 0))
        donor = int(np.argmax(counts))
        if counts[donor] <= 1:
            return proportional_durations(T, L)
        counts[donor] -= 1
        counts[z] += 1

    return [int(c) for c in counts]


ALIGNMENTS: tuple[str, ...] = ("scrawler", "ctc")
SNAP_WINDOW = 4


def snap_alignment_to_pen_lifts(
    durations: Sequence[int],
    text: str,
    pen_up: Sequence[float] | np.ndarray,
    x: Sequence[float] | np.ndarray | None = None,
    *,
    window: int = SNAP_WINDOW,
) -> list[int]:
    """Move CTC character boundaries to the convention of the released Scrawler model.

    Measured on lines the released model writes (where the planner's per-character point
    counts are known exactly):

    - A space always gets exactly one point, and that point is the FIRST point of the next
      word: the point before it is the pen lift that ends the previous word.
    - When the pen lifts at the end of a character, the lift is the character's last point.

    CTC forced alignment instead gives a space about three points taken from the ink of its
    neighbours and puts letter boundaries a few points away from the lifts. This function
    rewrites the boundaries (pure numpy, no model needed):

    1. Every run of spaces gets one point per space, starting at the point after the pen
       lift that separates the words. Among the lifts inside the spans of the character
       before the run, the run itself and the character after it, the one with the largest
       rightward jump ``x[j + 1] - x[j]`` is chosen, preferring those whose next point lies
       right of everything written so far in the word; lifts that are not a finite jump to the
       right (the bar of a ``t``, the dot of an ``i``) are never taken (without ``x``: the lift
       closest to the run's CTC start). The previous character ends on the lift and the next character starts
       right after the space point(s). If there is no usable lift (or the next character
       would lose all its points), the spaces still get one point each at their CTC start.
    2. A boundary between two non-space characters moves to the nearest lift if the lift is
       within ``min(window, shorter neighbour // 3)`` points of it, so the lift becomes the
       last point of the left character.

    ``pen_up[i]`` is 1 on the last point of a stroke (Scrawler's ``(dx, dy, pen_up)``
    convention). The result sums to ``len(pen_up)`` and every duration is at least 1.
    """
    durs = [int(d) for d in durations]
    pen = np.asarray(pen_up, dtype=np.float64).reshape(-1) > 0.5
    n = len(pen)
    L = len(text)
    if L != len(durs):
        raise ValueError(f"{len(durs)} durations for {L} characters")
    if L == 0:
        return []
    if sum(durs) != n or min(durs) < 1:
        raise ValueError("durations must be >= 1 and sum to the number of points")
    xs = None if x is None else np.asarray(x, dtype=np.float64).reshape(-1)
    if xs is not None and len(xs) != n:
        raise ValueError("x must have one value per point")

    # bounds[k] is the first point of character k; bounds[L] == n.
    bounds = [0]
    for d in durs:
        bounds.append(bounds[-1] + d)

    # 1. Runs of spaces.
    k = 0
    while k < L:
        if text[k] != " ":
            k += 1
            continue
        m = k
        while m + 1 < L and text[m + 1] == " ":
            m += 1
        r = m - k + 1  # spaces in the run: characters k..m
        has_prev, has_next = k > 0, m + 1 < L
        if not has_prev and not has_next:
            break  # the text is only spaces: nothing to move
        placed = False
        if has_prev and has_next:
            lo = bounds[k - 1]  # previous character keeps >= 1 point: lift j >= lo
            hi = bounds[m + 2]  # next character keeps >= 1 point: j + r + 1 <= hi - 1
            best, best_key = None, None
            for j in range(lo, hi - r - 1):
                if not pen[j]:
                    continue
                if xs is not None:
                    dx = xs[j + 1] - xs[j]
                    if not (np.isfinite(dx) and dx > 0.0):
                        continue  # a backward or undefined jump is inside a letter, not a word gap
                    seen = xs[lo : j + 1]
                    seen = seen[np.isfinite(seen)]
                    fresh = 1.0 if seen.size == 0 or xs[j + 1] > seen.max() else 0.0
                    key = (fresh, dx, -abs(j + 1 - bounds[k]))
                else:
                    key = (-abs(j + 1 - bounds[k]),)
                if best_key is None or key > best_key:
                    best, best_key = j, key
            if best is not None:
                for i in range(r):
                    bounds[k + i] = best + 1 + i
                bounds[m + 1] = best + 1 + r
                placed = True
        if not placed:
            if has_next:
                # One point per space from the run's CTC start; the next character takes the rest.
                start = bounds[k]
            else:
                # Run at the end of the line: the last r points; the previous character takes the rest.
                start = n - r
            for i in range(r):
                bounds[k + i] = start + i
            bounds[m + 1] = start + r
        k = m + 1

    # 2. Boundaries between two non-space characters.
    for k in range(1, L):
        if text[k - 1] == " " or text[k] == " ":
            continue
        b = bounds[k]
        if pen[b - 1]:
            continue  # already ends on a lift
        left, right = b - bounds[k - 1], bounds[k + 1] - b
        w = min(int(window), min(left, right) // 3)
        if w <= 0:
            continue
        best = None
        for off in range(1, w + 1):
            for nb in (b - off, b + off):  # equal distance: prefer the earlier lift
                if bounds[k - 1] < nb < bounds[k + 1] and pen[nb - 1]:
                    best = nb
                    break
            if best is not None:
                break
        if best is not None:
            bounds[k] = best

    out = [bounds[i + 1] - bounds[i] for i in range(L)]
    if sum(out) != n or min(out) < 1:  # defensive: never hand out a broken alignment
        raise AssertionError(f"snap produced invalid durations {out}")
    return out


_CPU_RECOGNISERS: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()


def _cpu_if_mps(module):
    """A frozen CPU copy of ``module`` when it lives on MPS, else ``module`` itself.

    The recogniser's LSTM leaks about 35 MB of MPS driver memory per distinct line length,
    so aligning a few thousand lines on MPS runs out of memory before training starts.
    """
    try:
        dev = next(module.parameters()).device
    except (StopIteration, AttributeError):
        return module
    if dev.type != "mps":
        return module
    cpu = _CPU_RECOGNISERS.get(module)
    if cpu is None:
        cpu = copy.deepcopy(module).to("cpu").eval()
        _CPU_RECOGNISERS[module] = cpu
    return cpu


def align_line(
    site_model,
    deltas: np.ndarray,
    text: str,
    *,
    alignment: str = "scrawler",
    recogniser=None,
) -> list[int]:
    """Per-character point counts for ``text`` written as ``deltas`` (``(N, 3)``, line height 1).

    ``alignment="ctc"``: CTC Viterbi forced alignment with the model's recogniser.
    ``alignment="scrawler"``: the same, then :func:`snap_alignment_to_pen_lifts` (the convention of
    the released model's planner). ``text`` must only contain tokens of ``site_model.stoi``.
    """
    import torch
    import torch.nn.functional as F

    if alignment not in ALIGNMENTS:
        raise ValueError(f"alignment must be one of {ALIGNMENTS}, got {alignment!r}")
    deltas = np.asarray(deltas, dtype=np.float32)
    rec = _cpu_if_mps(recogniser if recogniser is not None else site_model.recognisers["any"])
    first_param = next(rec.parameters(), None)
    device = first_param.device if first_param is not None else torch.device("cpu")
    # Fold HR diacritics to ASCII base letters for ckpt_ctc6 forced alignment.
    folded_text = ascii_fold_text(text)
    ctc_ids = [site_model.stoi.get(c, site_model.stoi.get(" ", 1)) for c in folded_text]
    with torch.no_grad():
        feat = np.stack(
            [deltas[:, 0] * 20.0, deltas[:, 1] * 20.0, deltas[:, 2], np.cumsum(deltas[:, 1])],
            axis=1,
        ).astype(np.float32)
        logits = rec(torch.from_numpy(feat[None]).to(device))[0]
        log_probs = F.log_softmax(logits.float(), dim=-1).cpu().numpy()
    durations = ctc_forced_align(log_probs, ctc_ids, blank_id=0)
    if sum(durations) != len(deltas) or len(durations) != len(text):
        durations = proportional_durations(len(deltas), len(text))
    if alignment == "scrawler" and len(deltas) >= len(text):
        durations = snap_alignment_to_pen_lifts(
            durations, text, deltas[:, 2], np.cumsum(deltas[:, 0])
        )
    return durations


def load_brush_replay_dir(
    brush_dir: Path | str,
    *,
    max_samples: int = 2000,
    max_per_writer: int = 40,
    seed: int = 0,
) -> list[TextLine]:
    """Load multi-writer replay lines from an unpacked BRUSH dataset folder.

    Expected layout (from ``brownvc/decoupled-style-descriptors``):
    ``<brush_dir>/<writer_id>/<drawing_id>`` containing pickled
    ``[sentence, drawing(N, 3), label(N, M)]`` (non-commercial research only).
    """
    root = Path(brush_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"BRUSH directory not found: {root}")

    rng = random.Random(seed)
    writer_dirs = sorted(d for d in root.iterdir() if d.is_dir())
    lines: list[TextLine] = []

    for wdir in writer_dirs:
        files = [
            f
            for f in sorted(wdir.iterdir())
            if f.is_file() and not f.name.startswith(".") and "_resample" not in f.name
        ]
        rng.shuffle(files)
        taken = 0
        for f in files:
            if taken >= max_per_writer or len(lines) >= max_samples:
                break
            try:
                with f.open("rb") as fh:
                    obj = pickle.load(fh)
                if not (isinstance(obj, (list, tuple)) and len(obj) >= 2):
                    continue
                sentence, drawing = str(obj[0]).strip(), np.asarray(obj[1], dtype=np.float32)
                if not sentence or drawing.ndim != 2 or drawing.shape[1] < 3 or len(drawing) < 10:
                    continue
                # BRUSH drawing is absolute (x, y, eos).
                strokes: list[np.ndarray] = []
                start = 0
                for idx in np.flatnonzero(drawing[:, 2] > 0.5):
                    strokes.append(drawing[start : int(idx) + 1, :2].copy())
                    start = int(idx) + 1
                if start < len(drawing):
                    strokes.append(drawing[start:, :2].copy())
                if not strokes:
                    continue
                lines.append(
                    TextLine(
                        strokes=strokes,
                        text=sentence,
                        id=f"brush-{wdir.name}-{f.name}",
                        source=f"BRUSH/{wdir.name}",
                        writer_id=f"brush_{wdir.name}",
                    )
                )
                taken += 1
            except Exception:
                continue
        if len(lines) >= max_samples:
            break
    return lines


@dataclass
class FinetuneConfig:
    """Configuration for Scrawler fine-tuning."""

    style_name: str
    steps: int = 2000
    batch_size: int = 4
    grad_accum: int = 4
    lr: float = 1e-4
    new_token_lr_mult: float = 3.0
    weight_decay: float = 1e-2
    warmup_steps: int = 50
    ema_decay: float = 0.995
    cfg_drop_prob: float = 0.15
    self_cond_prob: float = 0.50
    pen_loss_weight: float = 1.0
    grad_clip: float = 1.0
    expand_hr_vocab: bool = True
    train_mode: str = "full"  # "full" | "adapter" | "embeddings"
    replay_ratio: float = 0.0
    planner_steps: int = 0
    planner_lr: float = 2e-4
    sample_every: int = 250
    save_every: int = 250
    seed: int = 0
    device: str = "cpu"
    reorder_diacritics: bool = True
    max_points: int = MAX_POINTS
    alignment: str = "scrawler"  # "scrawler" (CTC snapped to the released model's convention) | "ctc"
    sample_sentences: tuple[str, ...] = DEFAULT_SAMPLE_SENTENCES


def expand_scrawler_vocab(
    site_model,
    extra_tokens: Sequence[str] = HR_EXTRA_TOKENS,
    *,
    init_noise: float = 1e-3,
    seed: int = 0,
) -> list[int]:
    """Expand ``site_model.net`` (``ec``, ``ep``, ``en``) and ``site_model.planner.emb``
    to include ``extra_tokens``, initializing each new token from its ASCII base letter.

    Preserves ``null_token`` at the last row of ``ec``, ``ep``, ``en``.
    Returns the list of newly added token indices.
    """
    import torch
    import torch.nn as nn

    to_add = [tok for tok in extra_tokens if tok not in site_model.stoi]
    if not to_add:
        return []

    old_vocab = len(site_model.itos)
    new_itos = list(site_model.itos) + list(to_add)
    new_stoi = {s: i for i, s in enumerate(new_itos)}
    new_vocab = len(new_itos)
    device = next(site_model.net.parameters()).device
    gen = torch.Generator().manual_seed(seed)

    def _expand_emb_with_null(old_emb: nn.Embedding) -> nn.Embedding:
        dim = old_emb.embedding_dim
        new_emb = nn.Embedding(new_vocab + 1, dim, device=device, dtype=old_emb.weight.dtype)
        with torch.no_grad():
            new_emb.weight[:old_vocab].copy_(old_emb.weight[:old_vocab])
            # Move old null_token row (index old_vocab) to new_vocab.
            new_emb.weight[new_vocab].copy_(old_emb.weight[old_vocab])
            for tok in to_add:
                idx = new_stoi[tok]
                parent = HR_INIT_PARENT.get(tok)
                if parent and parent in new_stoi:
                    base_vec = old_emb.weight[new_stoi[parent]]
                else:
                    base_vec = old_emb.weight[:old_vocab].mean(dim=0)
                noise = torch.randn(dim, generator=gen).to(device=device, dtype=old_emb.weight.dtype) * init_noise
                new_emb.weight[idx].copy_(base_vec + noise)
        return new_emb

    site_model.net.ec = _expand_emb_with_null(site_model.net.ec)
    site_model.net.ep = _expand_emb_with_null(site_model.net.ep)
    site_model.net.en = _expand_emb_with_null(site_model.net.en)

    # Expand planner.emb if needed (planner has no null_token row, vocab >= old_vocab).
    p_old = site_model.planner.emb
    if p_old.num_embeddings < new_vocab:
        p_dim = p_old.embedding_dim
        p_new = nn.Embedding(new_vocab, p_dim, device=device, dtype=p_old.weight.dtype)
        with torch.no_grad():
            p_new.weight[: p_old.num_embeddings].copy_(p_old.weight)
            for tok in to_add:
                idx = new_stoi[tok]
                if idx < p_old.num_embeddings:
                    continue
                parent = HR_INIT_PARENT.get(tok)
                if parent and parent in new_stoi and new_stoi[parent] < p_old.num_embeddings:
                    base_vec = p_old.weight[new_stoi[parent]]
                else:
                    base_vec = p_old.weight.mean(dim=0)
                noise = torch.randn(p_dim, generator=gen).to(device=device, dtype=p_old.weight.dtype) * init_noise
                p_new.weight[idx].copy_(base_vec + noise)
        site_model.planner.emb = p_new

    site_model.itos = new_itos
    site_model.stoi = new_stoi
    site_model.null_token = new_vocab
    return [new_stoi[tok] for tok in to_add]


@dataclass
class PreparedSample:
    id: str
    writer_id: str
    text: str
    deltas: np.ndarray  # (N, 3)
    x0: np.ndarray  # (N, 3)
    pen_bin: np.ndarray  # (N,)
    char_ids: list[int]
    durations: list[int]
    semb: np.ndarray  # (256,) float32
    is_replay: bool = False


def prepare_samples(
    lines: Sequence[TextLine],
    site_model,
    *,
    is_replay: bool = False,
    reorder_diacritics: bool = True,
    max_points: int = MAX_POINTS,
    alignment: str = "scrawler",
) -> list[PreparedSample]:
    """Convert raw ``TextLine`` items into aligned, normalized training samples.

    ``alignment`` selects how per-character point counts are found (see :func:`align_line`):
    ``"scrawler"`` (default) snaps the CTC alignment to the released model's convention,
    ``"ctc"`` keeps the raw CTC forced alignment (the behaviour before the snap was added).
    """
    import torch
    from scrawler.style_encoder import style_vector

    if alignment not in ALIGNMENTS:
        raise ValueError(f"alignment must be one of {ALIGNMENTS}, got {alignment!r}")
    recogniser = site_model.recognisers["any"]
    samples: list[PreparedSample] = []

    for ln in lines:
        raw_text = ln.text.strip()
        if not raw_text or not ln.strokes:
            continue
        # Keep characters present in the (possibly HR-expanded) model vocabulary; fold
        # the others (e.g. Croatian letters without --expand-hr) to their base letters
        # instead of dropping them, since their ink stays in the line and must be
        # aligned to some character.
        clean_text = "".join(
            c if c in site_model.stoi else "".join(f for f in ascii_fold_text(c) if f in site_model.stoi)
            for c in raw_text
        )
        if len(clean_text) < 2:
            continue

        strokes = reorder_delayed_diacritics(ln.strokes) if reorder_diacritics else ln.strokes
        try:
            deltas = strokes_to_deltas(strokes, step=DEFAULT_STEP, height_norm=True)
        except ValueError:
            continue
        if len(deltas) < len(clean_text) or len(deltas) > max_points:
            continue

        char_ids = [site_model.stoi[c] for c in clean_text]
        durations = align_line(site_model, deltas, clean_text, alignment=alignment, recogniser=recogniser)
        with torch.no_grad():
            semb = style_vector(site_model.style_net, deltas)[0].cpu().numpy().astype(np.float32)

        if sum(durations) != len(deltas):
            durations = proportional_durations(len(deltas), len(char_ids))

        x0, pen_bin = deltas_to_x0(deltas)
        samples.append(
            PreparedSample(
                id=ln.id,
                writer_id=ln.writer_id or "writer_0",
                text=clean_text,
                deltas=deltas,
                x0=x0,
                pen_bin=pen_bin,
                char_ids=char_ids,
                durations=durations,
                semb=semb,
                is_replay=is_replay,
            )
        )
    return samples


def _configure_trainable_params(
    net,
    train_mode: str,
    new_token_ids: Sequence[int],
    lr: float,
    new_token_lr_mult: float,
) -> list[dict]:
    """Configure ``requires_grad`` and optimizer param groups according to ``train_mode``."""
    for p in net.parameters():
        p.requires_grad = False

    if train_mode == "full":
        for p in net.parameters():
            p.requires_grad = True
    elif train_mode == "adapter":
        # Train conditioning projections, reference cross-attention, character embeddings, and output head;
        # keep the heavy ConvNeXt + BiGRU backbone frozen to prevent catastrophic forgetting.
        trainable_prefixes = ("ec.", "ep.", "en.", "eph.", "semb_proj.", "sin.", "xatt.", "xln.", "oln.", "head.", "src_emb")
        for name, p in net.named_parameters():
            if name.startswith(trainable_prefixes) or name in ("src_emb", "null_style"):
                p.requires_grad = True
    elif train_mode == "embeddings":
        # Minimal adaptation: character embeddings + output head only.
        for name, p in net.named_parameters():
            if name.startswith(("ec.", "ep.", "en.", "oln.", "head.")):
                p.requires_grad = True
    else:
        raise ValueError(f"unknown train_mode {train_mode!r} (expected full, adapter, or embeddings)")

    emb_params, other_params = [], []
    for name, p in net.named_parameters():
        if not p.requires_grad:
            continue
        if new_token_ids and name.startswith(("ec.", "ep.", "en.")):
            emb_params.append(p)
        else:
            other_params.append(p)

    groups = []
    if other_params:
        groups.append({"params": other_params, "lr": lr})
    if emb_params:
        groups.append({"params": emb_params, "lr": lr * new_token_lr_mult})
    return groups


def _collate_batch(batch: Sequence[PreparedSample], ref_deltas_list: Sequence[np.ndarray], device: str, _plan_fn):
    import torch

    B = len(batch)
    lengths = [len(s.deltas) for s in batch]
    max_len = max(lengths)

    x0 = torch.zeros(B, max_len, 3, dtype=torch.float32, device=device)
    pen_bin = torch.zeros(B, max_len, dtype=torch.float32, device=device)
    cond = {k: torch.zeros(B, max_len, dtype=torch.long, device=device) for k in ("char", "prev", "next", "phase")}
    cond["progress"] = torch.zeros(B, max_len, dtype=torch.float32, device=device)
    cond["duration"] = torch.zeros(B, max_len, dtype=torch.float32, device=device)
    cond["mask"] = torch.zeros(B, max_len, dtype=torch.float32, device=device)
    semb = torch.stack([torch.from_numpy(s.semb) for s in batch], dim=0).to(device)

    for b, s in enumerate(batch):
        n = lengths[b]
        x0[b, :n] = torch.from_numpy(s.x0)
        pen_bin[b, :n] = torch.from_numpy(s.pen_bin)
        plan = _plan_fn(s.char_ids, s.durations)
        for key, vals in zip(("char", "prev", "next", "phase", "progress", "duration"), plan):
            cond[key][b, :n] = torch.tensor(vals[:n], dtype=cond[key].dtype, device=device)
        cond["mask"][b, :n] = 1.0

    return x0, pen_bin, cond, semb, ref_deltas_list


def _encode_ref_keys_batch(net, ref_deltas_list: Sequence[np.ndarray], device: str):
    """Encode variable-length reference lines via ``net.enc`` and pad to a batch tensor."""
    import torch

    key_list = [net.enc(torch.from_numpy(r[:MAX_POINTS]).to(device))[0] for r in ref_deltas_list]
    max_k = max(k.size(0) for k in key_list)
    dim = key_list[0].size(1)
    keys = torch.zeros(len(key_list), max_k, dim, dtype=key_list[0].dtype, device=device)
    for b, k in enumerate(key_list):
        keys[b, : k.size(0)] = k
    return keys


@torch.no_grad() if False else (lambda f: f)
def _render_snapshot(
    site_model,
    ema_state: Mapping,
    ref_line: TextLine,
    sentences: Sequence[str],
    out_png: Path,
    step: int,
    seed: int = 0,
) -> None:
    """Render ``sentences`` using the EMA weights into ``out_png`` (1 attempt for speed)."""
    import torch

    orig_state = {k: v.detach().cpu().clone() for k, v in site_model.net.state_dict().items()}
    device = next(site_model.net.parameters()).device
    was_training = site_model.net.training
    try:
        site_model.net.load_state_dict({k: v.to(device) for k, v in ema_state.items()})
        site_model.net.eval()
        ref_deltas = strokes_to_deltas(ref_line.strokes, step=DEFAULT_STEP, height_norm=True)
        ref_text = ascii_fold_text(ref_line.text) if ref_line.text else site_model.read(ref_deltas)
        ref = site_model.reference(ref_deltas, ref_text)

        items = []
        for idx, text in enumerate(sentences):
            # If the model has HR tokens natively, pass directly; otherwise fold.
            known = set(site_model.stoi.keys())
            use_text = "".join(c if c in known else ascii_fold_text(c) for c in text)
            use_text = site_model.clean(use_text)
            if not use_text:
                continue
            with torch.no_grad():
                res = site_model.write(use_text, ref, attempts=1, seed=seed + idx)
            strokes = deltas_to_strokes(res["lines"][0])
            cer_val = float(res["cer"][0])
            cos_val = float(res["cos"][0])
            items.append((f"step {step} | {text} [CTC CER={cer_val:.2f}, cos={cos_val:.2f}]", strokes))
        if items:
            render_lines_png(items, out_png)
    finally:
        site_model.net.load_state_dict({k: v.to(device) for k, v in orig_state.items()})
        if was_training:
            site_model.net.train()


def finetune_scrawler(
    target_lines: Sequence[TextLine],
    config: FinetuneConfig,
    *,
    replay_lines: Sequence[TextLine] = (),
    scrawler_dir: Path | str | None = None,
    resume: bool = False,
    output_dir: Path | str | None = None,
    update_style: bool = True,
) -> dict:
    """Fine-tune Scrawler-open ``bilingual`` on ``target_lines`` (plus optional ``replay_lines``).

    Saves checkpoints, ``loss.jsonl``, and periodic PNG samples under
    ``$DEEPCURSIVE_DATA/styles/<style_name>/`` (or ``output_dir`` if given).
    """
    import os
    import sys

    os.environ["SCRAWLER_DEVICE"] = config.device
    from .backend import default_scrawler_dir

    s_dir = Path(scrawler_dir) if scrawler_dir is not None else default_scrawler_dir()
    if str(s_dir) not in sys.path:
        sys.path.insert(0, str(s_dir))

    import torch
    import torch.nn.functional as F
    from scrawler.site_model import SiteModel
    from scrawler.text_model import ALPHA_BAR, _plan

    from ..symbols import style_dir as _style_dir

    out_root = Path(output_dir) if output_dir is not None else _style_dir(config.style_name)
    out_root.mkdir(parents=True, exist_ok=True)
    samples_dir = out_root / "samples"
    samples_dir.mkdir(parents=True, exist_ok=True)
    loss_log_path = out_root / "loss.jsonl"
    train_state_path = out_root / "train_state.pt"
    ckpt_out_path = out_root / "text_ckpt.pt"

    torch.manual_seed(config.seed)
    rng = random.Random(config.seed)
    np.random.seed(config.seed)

    site_model = SiteModel("bilingual")
    device = config.device
    alpha_bar = ALPHA_BAR.to(device)

    # Freeze style_net & recognisers (never fine-tuned here).
    for p in site_model.style_net.parameters():
        p.requires_grad = False
    for rec in site_model.recognisers.values():
        for p in rec.parameters():
            p.requires_grad = False

    new_token_ids: list[int] = []
    if config.expand_hr_vocab:
        new_token_ids = expand_scrawler_vocab(site_model, HR_EXTRA_TOKENS, seed=config.seed)

    # Prepare aligned training datasets.
    t_prep = time.perf_counter()
    target_samples = prepare_samples(
        target_lines,
        site_model,
        is_replay=False,
        reorder_diacritics=config.reorder_diacritics,
        max_points=config.max_points,
        alignment=config.alignment,
    )
    if not target_samples:
        raise ValueError("no valid aligned training samples produced from target_lines")

    replay_samples: list[PreparedSample] = []
    if replay_lines and config.replay_ratio > 0:
        replay_samples = prepare_samples(
            replay_lines,
            site_model,
            is_replay=True,
            reorder_diacritics=False,
            max_points=config.max_points,
            alignment=config.alignment,
        )
    prep_s = time.perf_counter() - t_prep

    # Group samples by writer_id so each sample's reference line comes from the SAME writer.
    by_writer: dict[str, list[PreparedSample]] = {}
    for s in list(target_samples) + list(replay_samples):
        by_writer.setdefault(s.writer_id, []).append(s)

    # Save / update text style metadata + reference lines + mined diacritics.
    refs = select_reference_lines(target_lines, max_refs=5)
    if not refs:
        refs = [target_lines[0]]
    primary_ref = refs[0]
    aligned_durs = {s.id: s.durations for s in target_samples if len(s.durations) == len(s.text)}
    mined_marks = extract_diacritic_marks(target_lines, durations_by_id=aligned_durs)
    non_empty_marks = {k: v for k, v in mined_marks.items() if v}

    param_groups = _configure_trainable_params(
        site_model.net,
        config.train_mode,
        new_token_ids,
        config.lr,
        config.new_token_lr_mult,
    )
    n_trainable = sum(p.numel() for g in param_groups for p in g["params"])
    n_total = sum(p.numel() for p in site_model.net.parameters())

    optimizer = torch.optim.AdamW(param_groups, weight_decay=config.weight_decay)

    def lr_lambda(step: int) -> float:
        if config.warmup_steps > 0 and step < config.warmup_steps:
            return float(step + 1) / float(config.warmup_steps)
        denom = max(1, config.steps - config.warmup_steps)
        prog = min(1.0, max(0.0, (step - config.warmup_steps) / denom))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
    ema_state = {k: v.detach().cpu().clone() for k, v in site_model.net.state_dict().items()}

    start_step = 0
    planner_steps_done = 0
    if resume:
        if not train_state_path.is_file():
            raise FileNotFoundError(f"cannot resume: training state not found at {train_state_path}")
        saved = torch.load(str(train_state_path), map_location=device, weights_only=False)
        if list(saved.get("itos", [])) != list(site_model.itos):
            raise ValueError("cannot resume: vocabulary mismatch between checkpoint and current config")
        saved_alignment = (saved.get("config") or {}).get("alignment", "ctc")
        if saved_alignment != config.alignment:
            raise ValueError(
                f"cannot resume: checkpoint was trained with alignment={saved_alignment!r}, "
                f"requested alignment={config.alignment!r}"
            )
        site_model.net.load_state_dict(saved["model"])
        ema_state = {k: v.cpu().clone() for k, v in saved["ema"].items()}
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        start_step = int(saved["step"])
        planner_steps_done = int(saved.get("planner_steps_done", 0))
        if "planner" in saved and saved["planner"] is not None:
            site_model.planner.load_state_dict({k: v.to(device).float() for k, v in saved["planner"].items()})
        if "rng_state" in saved:
            rng.setstate(saved["rng_state"])
        if "torch_rng_state" in saved and saved["torch_rng_state"] is not None:
            t_rng = saved["torch_rng_state"]
            if isinstance(t_rng, torch.Tensor):
                torch.set_rng_state(t_rng.cpu().to(torch.uint8))
        if "np_rng_state" in saved and saved["np_rng_state"] is not None:
            np.random.set_state(saved["np_rng_state"])
        # Trim any uncheckpointed steps (> start_step) from loss.jsonl to avoid duplicate step entries.
        if loss_log_path.is_file():
            kept_rows: list[str] = []
            for raw_line in loss_log_path.read_text(encoding="utf-8").splitlines():
                raw_line = raw_line.strip()
                if not raw_line:
                    continue
                try:
                    row_obj = json.loads(raw_line)
                    if int(row_obj.get("step", 0)) <= start_step:
                        kept_rows.append(raw_line)
                except Exception:
                    continue
            loss_log_path.write_text(("\n".join(kept_rows) + "\n") if kept_rows else "", encoding="utf-8")
    else:
        # Fresh run: start a clean loss.jsonl so previous runs do not cause duplicate steps.
        loss_log_path.write_text("", encoding="utf-8")

    def _save_checkpoints(step: int) -> None:
        # 1. Inference-ready checkpoint (fp32/fp16 compatible with ScrawlerBackend.load_finetuned).
        infer_payload = {
            "e": {k: v.half() if v.is_floating_point() else v for k, v in ema_state.items()},
            "itos": list(site_model.itos),
            "planner": {k: v.detach().cpu().half() if v.is_floating_point() else v.detach().cpu() for k, v in site_model.planner.state_dict().items()},
            "planner_vocab_size": site_model.planner.emb.num_embeddings,
            "step": step,
            "style_name": config.style_name,
            "train_mode": config.train_mode,
        }
        tmp_ckpt = ckpt_out_path.with_suffix(".pt.tmp")
        torch.save(infer_payload, str(tmp_ckpt))
        tmp_ckpt.replace(ckpt_out_path)

        # 2. Full resumable training state (including planner weights and torch/numpy/python RNG state).
        state_payload = {
            "step": step,
            "model": {k: v.detach().cpu() for k, v in site_model.net.state_dict().items()},
            "ema": ema_state,
            "planner": {k: v.detach().cpu() for k, v in site_model.planner.state_dict().items()},
            "planner_vocab_size": site_model.planner.emb.num_embeddings,
            "planner_steps_done": planner_steps_done,
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "itos": list(site_model.itos),
            "rng_state": rng.getstate(),
            "torch_rng_state": torch.get_rng_state(),
            "np_rng_state": np.random.get_state(),
            "config": {k: (list(v) if isinstance(v, tuple) else v) for k, v in config.__dict__.items()},
        }
        tmp_state = train_state_path.with_suffix(".pt.tmp")
        torch.save(state_payload, str(tmp_state))
        tmp_state.replace(train_state_path)

        # 3. Update text_style.json so `write_line(..., style_name)` picks up the checkpoint automatically.
        if update_style:
            save_text_style(
                name=config.style_name,
                ref_lines=refs,
                diacritic_marks=non_empty_marks or None,
                checkpoint=ckpt_out_path,
                overwrite=True,
            )

    site_model.net.train()
    step_times: list[float] = []
    losses: list[float] = []
    snapshots_written: list[str] = []

    for step in range(start_step + 1, config.steps + 1):
        t0 = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        accum_loss = 0.0
        accum_xy = 0.0
        accum_pen = 0.0
        total_pts = 0
        replay_count = 0
        micro_total = 0

        for _ in range(config.grad_accum):
            batch: list[PreparedSample] = []
            ref_deltas_list: list[np.ndarray] = []
            for _b in range(config.batch_size):
                use_replay = bool(replay_samples) and (rng.random() < config.replay_ratio)
                pool = replay_samples if use_replay else target_samples
                s = rng.choice(pool)
                if use_replay:
                    replay_count += 1
                micro_total += 1
                w_pool = by_writer[s.writer_id]
                if len(w_pool) > 1:
                    r = rng.choice(w_pool)
                    while r is s:
                        r = rng.choice(w_pool)
                else:
                    r = s
                batch.append(s)
                ref_deltas_list.append(r.deltas)

            x0, pen_bin, cond, semb, r_list = _collate_batch(batch, ref_deltas_list, device, _plan)
            B, L, _ = x0.shape
            total_pts += int(cond["mask"].sum().item())

            # Classifier-free guidance dropout (15% of items drop char/prev/next to null_token).
            if config.cfg_drop_prob > 0:
                drop_mask = torch.rand(B, device=device) < config.cfg_drop_prob
                if drop_mask.any():
                    for key in ("char", "prev", "next"):
                        cond[key] = torch.where(drop_mask[:, None], torch.full_like(cond[key], site_model.null_token), cond[key])

            # Diffusion forward noising at random timestep t in [0, NOISE_STEPS-1].
            t_idx = torch.randint(0, NOISE_STEPS, (B,), device=device, dtype=torch.long)
            a_bar = alpha_bar[t_idx][:, None, None]
            noise = torch.randn_like(x0)
            mask3 = cond["mask"][..., None]
            z = (a_bar.sqrt() * x0 + (1.0 - a_bar).sqrt() * noise) * mask3

            style_vec = site_model.net.semb_proj(semb) + site_model.net.src_emb[0][None]
            keys = _encode_ref_keys_batch(site_model.net, r_list, device)

            # 50% self-conditioning (detached 1-step x0 estimate).
            self_cond = torch.zeros_like(z)
            if config.self_cond_prob > 0 and rng.random() < config.self_cond_prob:
                with torch.no_grad():
                    xy_sc, pen_sc = site_model.net(z, t_idx, cond, style_vec, self_cond, keys)
                    self_cond = torch.cat([xy_sc, torch.tanh(pen_sc / 2.0)[..., None]], dim=-1) * mask3

            xy_pred, pen_logits = site_model.net(z, t_idx, cond, style_vec, self_cond, keys)

            mask_sum = cond["mask"].sum().clamp(min=1.0)
            loss_xy = (F.smooth_l1_loss(xy_pred, x0[..., :2], reduction="none", beta=0.1).sum(-1) * cond["mask"]).sum() / mask_sum
            loss_pen = (F.binary_cross_entropy_with_logits(pen_logits, pen_bin, reduction="none") * cond["mask"]).sum() / mask_sum
            loss = (loss_xy + config.pen_loss_weight * loss_pen) / config.grad_accum
            loss.backward()

            accum_loss += float((loss_xy + config.pen_loss_weight * loss_pen).item()) / config.grad_accum
            accum_xy += float(loss_xy.item()) / config.grad_accum
            accum_pen += float(loss_pen.item()) / config.grad_accum

        if config.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(
                [p for g in param_groups for p in g["params"]],
                config.grad_clip,
            )
        optimizer.step()
        scheduler.step()

        # EMA update.
        with torch.no_grad():
            d = config.ema_decay
            for k, v in site_model.net.state_dict().items():
                if v.is_floating_point():
                    ema_state[k].mul_(d).add_(v.detach().cpu(), alpha=1.0 - d)
                else:
                    ema_state[k].copy_(v.detach().cpu())

        dt = time.perf_counter() - t0
        step_times.append(dt)
        losses.append(accum_loss)
        cur_lr = float(optimizer.param_groups[0]["lr"])
        rec = {
            "step": step,
            "loss": round(accum_loss, 5),
            "loss_xy": round(accum_xy, 5),
            "loss_pen": round(accum_pen, 5),
            "lr": cur_lr,
            "dt_s": round(dt, 3),
            "batch_pts": total_pts,
            "replay_frac": round(replay_count / max(1, micro_total), 3),
        }
        with loss_log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n")

        if config.sample_every > 0 and (step % config.sample_every == 0 or step == config.steps):
            snap_path = samples_dir / f"step_{step:06d}.png"
            _render_snapshot(
                site_model,
                ema_state,
                primary_ref,
                config.sample_sentences,
                snap_path,
                step=step,
                seed=config.seed,
            )
            snapshots_written.append(str(snap_path))

        if config.save_every > 0 and (step % config.save_every == 0 or step == config.steps):
            _save_checkpoints(step)

    # Optional short planner fine-tuning on aligned durations.
    planner_losses: list[float] = []
    remaining_planner_steps = max(0, config.planner_steps - planner_steps_done)
    if remaining_planner_steps > 0:
        site_model.planner.train()
        p_opt = torch.optim.AdamW(site_model.planner.parameters(), lr=config.planner_lr, weight_decay=1e-2)
        for _ps in range(remaining_planner_steps):
            p_opt.zero_grad(set_to_none=True)
            s = rng.choice(target_samples)
            ids = [1] + s.char_ids + [2]
            tok = torch.tensor([ids], dtype=torch.long, device=device)
            tmask = torch.ones(1, len(ids), dtype=torch.float32, device=device)
            sv = torch.from_numpy(s.semb[None]).to(device)
            pred = site_model.planner(tok, tmask, sv)[0, 1:-1]
            tgt = torch.log1p(torch.tensor(s.durations, dtype=torch.float32, device=device))
            ploss = F.smooth_l1_loss(pred, tgt)
            ploss.backward()
            p_opt.step()
            planner_losses.append(float(ploss.item()))
            planner_steps_done += 1
        site_model.planner.eval()
        _save_checkpoints(max(start_step, config.steps))

    return {
        "style_name": config.style_name,
        "output_dir": str(out_root),
        "checkpoint": str(ckpt_out_path),
        "train_state": str(train_state_path),
        "loss_log": str(loss_log_path),
        "start_step": start_step,
        "end_step": config.steps,
        "target_samples": len(target_samples),
        "replay_samples": len(replay_samples),
        "prep_s": round(prep_s, 2),
        "vocab_size": len(site_model.itos),
        "new_tokens": [site_model.itos[i] for i in new_token_ids],
        "trainable_params": n_trainable,
        "total_params": n_total,
        "mean_step_s": round(float(np.mean(step_times)) if step_times else 0.0, 3),
        "first_loss": round(losses[0], 5) if losses else None,
        "last_loss": round(losses[-1], 5) if losses else None,
        "planner_last_loss": round(planner_losses[-1], 5) if planner_losses else None,
        "snapshots": snapshots_written,
    }
