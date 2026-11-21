"""Align the strokes of a handwritten formula with the symbols of its LaTeX.

Given the strokes of one formula (writing order, points, ``y`` down) and the
LaTeX a recognizer read from it, find which strokes write which symbol, so
that the symbols can be put into a personal style pack.

Method (precision over recall):

1. **Expected symbols.** The LaTeX is laid out with mathtext
   (:func:`deepcursive.engines.mathtext.layout_formula`); every visible glyph
   gives an *item* with its box and bank label, every rule (fraction bar,
   radical overline) an unlabelled item that must be matched but is never
   banked.
2. **Written symbols.** :func:`cluster_symbols` groups consecutive strokes
   that belong to one symbol: strokes that overlap or cross (``x``, ``+``,
   ``H``, ``\\pi``), two parallel bars (``=``), a dot over a stem (``i``).
   A long flat stroke (fraction bar) joins nothing but its twin.
3. **Matching.** Items and clusters are put into one frame (the layout box
   mapped onto the ink box), matched one to one by cost (centre distance,
   size), and the frame is refined from the matches (monotone piecewise
   linear in ``x``, affine in ``y``), a few times.
4. **Acceptance.** A match is kept only when it is unambiguous: low cost, its
   position agrees with the frame fitted *without* it (leave-one-out), the
   next-best cluster is clearly worse, the size is plausible, and the number
   of strokes is one the symbol is written with (from the reference bank).
   A formula whose items and clusters do not match up almost completely is
   rejected as a whole.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from .engines.base import UnsupportedFormula
from .engines.mathtext import MARKERS, layout_formula
from .glyphs import exact_labels, glyph_metrics
from .ink import Ink
from .notes import estimate_unit, stroke_boxes, stroke_lengths
from .symbols import Symbol, SymbolBank, normalize_ink, shape_descriptor

_RADICAL = 0x221A

# Acceptance thresholds (cost and residuals in em of the mapped layout).
MATCH_COST = 1.0  # a pair counts as matched below this cost
ACCEPT_COST = 0.6  # a banked pair needs at most this cost
ACCEPT_LOO = 0.45  # ... and at most this leave-one-out position residual
ACCEPT_MARGIN = 0.35  # ... and the runner-up must be at least this much worse
SIZE_RATIO = (0.45, 2.4)  # plausible ink size / layout size
FULL_SHARE = 0.85  # share of items and of clusters that must be matched
DOT_LABELS = frozenset({".", "\\cdot", "\\dot"})
DOT_MAX_EM = 0.18  # dots may be zero-width taps, never longer than this share of em
SINGLE_EM_PER_UNIT = 1.8  # fallback em/unit scale when a chunk has only one symbol


# ==========================================================================
# Layout items
# ==========================================================================


@dataclass
class Item:
    """One expected symbol of the layout (em units, ``y`` down)."""

    label: str  # bank label ("" for rules and the radical)
    kind: str  # glyph | rule | radical
    box: tuple[float, float, float, float]
    baseline: float = 0.0  # glyph origin y
    fontsize: float = 1.0

    @property
    def center(self) -> tuple[float, float]:
        return 0.5 * (self.box[0] + self.box[2]), 0.5 * (self.box[1] + self.box[3])


def bank_label(codepoint: int, font_path: str, reference: SymbolBank | None) -> str:
    """The label the renderer looks up for this glyph (first exact one it has)."""
    labels = exact_labels(codepoint, font_path)
    if not labels:
        return ""
    if reference is not None:
        for lab in labels:
            if lab in reference:
                return lab
    return labels[0]


def layout_items(latex: str, reference: SymbolBank | None = None) -> list[Item]:
    """Expected symbols of ``latex``. Raises :class:`UnsupportedFormula`."""
    layout = layout_formula(latex)
    items: list[Item] = []
    radical_rules: set[int] = set()
    for g in layout.glyphs:
        if g.codepoint in MARKERS or chr(g.codepoint).isspace():
            continue
        box = g.box()
        if box is None:
            continue
        if g.codepoint == _RADICAL:
            # The handwritten radical includes its overline (one stroke).
            x0, y0, x1, y1 = box
            for i, (rx0, ry0, rx1, ry1) in enumerate(layout.rules):
                if abs(rx0 - x1) <= 0.12 * g.fontsize and abs(ry1 - y0) <= 0.12 * g.fontsize:
                    radical_rules.add(i)
                    box = (x0, min(y0, ry0), max(x1, rx1), y1)
                    break
            items.append(Item("", "radical", box, g.y, g.fontsize))
            continue
        m = glyph_metrics(g.font_path, g.codepoint)
        if m is None or m.empty:
            continue
        items.append(Item(bank_label(g.codepoint, g.font_path, reference), "glyph", box, g.y, g.fontsize))
    for i, r in enumerate(layout.rules):
        if i not in radical_rules:
            items.append(Item("", "rule", tuple(float(v) for v in r)))
    return items


# ==========================================================================
# Clusters of strokes
# ==========================================================================


def _overlap_1d(a0, a1, b0, b1) -> float:
    return min(a1, b1) - max(a0, b0)


def _flat(box, unit) -> bool:
    w, h = box[2] - box[0], box[3] - box[1]
    return w > 2.5 * max(h, 0.05 * unit) and h < 0.35 * unit


def _tiny(box, unit) -> bool:
    return max(box[2] - box[0], box[3] - box[1]) < 0.3 * unit


def _belongs(box, cbox, cflat: bool, unit: float) -> bool:
    """Does a stroke with ``box`` continue the symbol with box ``cbox``?"""
    sflat = _flat(box, unit)
    ox = _overlap_1d(box[0], box[2], cbox[0], cbox[2])
    oy = _overlap_1d(box[1], box[3], cbox[1], cbox[3])
    narrow = min(box[2] - box[0], cbox[2] - cbox[0])
    if sflat and cflat:
        # Two parallel bars of similar length close together: "=".
        wa, wb = box[2] - box[0], cbox[2] - cbox[0]
        similar = 0.55 <= wa / max(wb, 1e-6) <= 1.8
        return similar and ox > 0.6 * min(wa, wb) and -oy < 0.6 * unit
    if _tiny(box, unit) and not sflat:
        # A dot right above (i, j) or below the symbol.
        return ox > -0.15 * unit and -oy < 0.7 * unit and (box[3] <= cbox[1] + 0.3 * unit)
    if sflat or cflat:
        # A bar crossing the other stroke (+, t-like plus, pi top bar, H bar).
        return ox > 0.2 * narrow and oy > -0.12 * unit
    # Strokes that overlap a lot (x, k, 4, H legs joined later).
    if ox <= 0 or oy <= 0:
        return False
    a = (box[2] - box[0]) * (box[3] - box[1])
    b = (cbox[2] - cbox[0]) * (cbox[3] - cbox[1])
    inter = ox * oy
    return inter > 0.3 * max(min(a, b), 1e-6)


def cluster_symbols(strokes: Sequence, unit: float | None = None) -> list[list[int]]:
    """Group consecutive strokes (writing order) into written symbols.

    A stroke is compared with the last two clusters; if it belongs to both
    (the bar of an ``H`` written after both legs) they are merged.
    """
    if unit is None:
        unit = estimate_unit(strokes)
    boxes = [tuple(float(v) for v in b) for b in stroke_boxes(strokes)]
    clusters: list[list[int]] = []
    cboxes: list[tuple] = []
    for i, box in enumerate(boxes):
        hits = []
        for k in (len(clusters) - 1, len(clusters) - 2):
            if k < 0:
                continue
            cflat = all(_flat(boxes[j], unit) for j in clusters[k])
            if _belongs(box, cboxes[k], cflat, unit):
                hits.append(k)
        if not hits:
            clusters.append([i])
            cboxes.append(box)
            continue
        if len(hits) == 2 and not _flat(box, unit):
            hits = [hits[0]]  # only a bar may tie two clusters together
        k = min(hits)
        for other in sorted(hits, reverse=True):
            if other != k:
                clusters[k].extend(clusters.pop(other))
                b = cboxes.pop(other)
                cboxes[k] = (min(cboxes[k][0], b[0]), min(cboxes[k][1], b[1]),
                             max(cboxes[k][2], b[2]), max(cboxes[k][3], b[3]))
        clusters[k].append(i)
        clusters[k].sort()
        cboxes[k] = (min(cboxes[k][0], box[0]), min(cboxes[k][1], box[1]),
                     max(cboxes[k][2], box[2]), max(cboxes[k][3], box[3]))
    return clusters


# ==========================================================================
# Matching
# ==========================================================================


@dataclass
class Match:
    item: int
    cluster: int
    label: str
    kind: str
    strokes: list[int]
    cost: float
    loo: float = 0.0  # leave-one-out position residual (em)
    margin: float = 0.0  # cost of the runner-up minus cost
    size_ratio: float = 1.0
    accepted: bool = False
    reasons: list[str] = field(default_factory=list)
    baseline_y: float = 0.0  # glyph baseline in ink coordinates


@dataclass
class Alignment:
    latex: str
    status: str  # full | partial | rejected
    reason: str = ""
    items: list[Item] = field(default_factory=list)
    clusters: list[list[int]] = field(default_factory=list)
    matches: list[Match] = field(default_factory=list)
    em: float = 0.0  # one em of the layout in points

    @property
    def accepted(self) -> list[Match]:
        return [m for m in self.matches if m.accepted]


class _Frame:
    """Layout (em) -> ink (pt): monotone piecewise linear x, affine y."""

    def __init__(self, ax: float, bx: float, ay: float, by: float):
        self.ax, self.bx, self.ay, self.by = ax, bx, ay, by
        self.knots: tuple[np.ndarray, np.ndarray] | None = None

    def x(self, v):
        v = np.asarray(v, dtype=np.float64)
        lin = self.ax * v + self.bx
        if self.knots is None:
            return lin
        kx, ky = self.knots
        inside = np.interp(v, kx, ky)
        left = ky[0] + self.ax * (v - kx[0])
        right = ky[-1] + self.ax * (v - kx[-1])
        return np.where(v < kx[0], left, np.where(v > kx[-1], right, inside))

    def y(self, v):
        return self.ay * np.asarray(v, dtype=np.float64) + self.by


def _monotone(xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    """Indices (into the x-sorted arrays) of a longest increasing subsequence of ``ys``."""
    n = len(xs)
    if n == 0:
        return np.zeros(0, dtype=int)
    best = [1] * n
    prev = [-1] * n
    for i in range(n):
        for j in range(i):
            if ys[j] < ys[i] and xs[j] < xs[i] and best[j] + 1 > best[i]:
                best[i], prev[i] = best[j] + 1, j
    i = int(np.argmax(best))
    out = []
    while i >= 0:
        out.append(i)
        i = prev[i]
    return np.asarray(out[::-1], dtype=int)


def _x_knots(pairs_x: list[tuple[float, float]], min_dx: float = 0.25):
    if len(pairs_x) < 2:
        return None
    arr = sorted(pairs_x)
    # Group nearly co-vertical layout x values (stacked symbols: fractions, limits)
    # so small handwriting shifts between numerator and denominator cannot create steep local slopes.
    groups: list[list[tuple[float, float]]] = []
    for x, y in arr:
        if groups and abs(x - groups[-1][0][0]) < min_dx:
            groups[-1].append((x, y))
        else:
            groups.append([(x, y)])
    kx = np.array([sum(p[0] for p in g) / len(g) for g in groups], dtype=np.float64)
    ky = np.array([sum(p[1] for p in g) / len(g) for g in groups], dtype=np.float64)
    keep = _monotone(kx, ky)
    if len(keep) < 2:
        return None
    return kx[keep], ky[keep]


def _greedy(cost: np.ndarray, limit: float) -> list[tuple[int, int]]:
    pairs = []
    if cost.size == 0:
        return pairs
    used_i, used_j = set(), set()
    for flat in np.argsort(cost, axis=None, kind="stable"):
        i, j = divmod(int(flat), cost.shape[1])
        if cost[i, j] > limit:
            break
        if i in used_i or j in used_j:
            continue
        used_i.add(i)
        used_j.add(j)
        pairs.append((i, j))
    return pairs


def _item_dims(item: Item, frame: _Frame) -> tuple[float, float, float, float]:
    x0, y0, x1, y1 = item.box
    cx = float(frame.x(0.5 * (x0 + x1)))
    cy = float(frame.y(0.5 * (y0 + y1)))
    return cx, cy, abs(frame.ax * (x1 - x0)), abs(frame.ay * (y1 - y0))


def _cost_matrix(items, cl_boxes, frame: _Frame, em: float) -> np.ndarray:
    cost = np.zeros((len(items), len(cl_boxes)))
    floor = 0.12 * em
    for i, it in enumerate(items):
        cx, cy, w, h = _item_dims(it, frame)
        for j, b in enumerate(cl_boxes):
            bx, by = 0.5 * (b[0] + b[2]), 0.5 * (b[1] + b[3])
            bw, bh = b[2] - b[0], b[3] - b[1]
            d = np.hypot((bx - cx) / em, 1.3 * (by - cy) / em)
            size = abs(np.log(max(bw, floor) / max(w, floor))) + abs(np.log(max(bh, floor) / max(h, floor)))
            cost[i, j] = d + 0.3 * size
    return cost


def allowed_stroke_counts(label: str, reference: SymbolBank | None, min_share: float = 0.05) -> set[int]:
    """Stroke counts the reference writers use for ``label`` (at least 5 % of them)."""
    if reference is None or label not in reference:
        return {1, 2, 3}
    counts = Counter(len(v.strokes) for v in reference.variants(label))
    total = sum(counts.values())
    out = {n for n, c in counts.items() if c >= min_share * total}
    out.add(reference.stroke_count_mode(label))
    return out


def align_formula(
    strokes: Sequence[np.ndarray],
    latex: str,
    *,
    reference: SymbolBank | None = None,
    unit: float | None = None,
    iterations: int = 5,
) -> Alignment:
    """Align ``strokes`` (one formula) with ``latex``. See the module docstring."""
    strokes = [np.asarray(s, dtype=np.float64) for s in strokes]
    try:
        items = layout_items(latex, reference)
    except UnsupportedFormula as exc:
        return Alignment(latex, "rejected", f"layout: {exc}")
    except Exception as exc:  # noqa: BLE001 - any layout failure rejects
        return Alignment(latex, "rejected", f"layout: {type(exc).__name__}")
    if not items or not strokes:
        return Alignment(latex, "rejected", "empty")
    if unit is None:
        unit = estimate_unit(strokes)
    clusters = cluster_symbols(strokes, unit)
    sb = stroke_boxes(strokes)
    cl_boxes = []
    for c in clusters:
        b = sb[c]
        cl_boxes.append((b[:, 0].min(), b[:, 1].min(), b[:, 2].max(), b[:, 3].max()))
    out = Alignment(latex, "rejected", items=items, clusters=clusters)
    n_i, n_c = len(items), len(clusters)
    if not (0.75 <= n_c / n_i <= 1.33):
        out.reason = f"{n_c} written symbols for {n_i} expected"
        return out

    # Initial frame: layout box onto ink box (anchored to unit for single-symbol chunks).
    lb = np.array([it.box for it in items])
    lx0, ly0, lx1, ly1 = lb[:, 0].min(), lb[:, 1].min(), lb[:, 2].max(), lb[:, 3].max()
    ib = np.array(cl_boxes)
    ix0, iy0, ix1, iy1 = ib[:, 0].min(), ib[:, 1].min(), ib[:, 2].max(), ib[:, 3].max()
    if n_i == 1:
        ax = ay = SINGLE_EM_PER_UNIT * unit
        frame = _Frame(ax, 0.5 * (ix0 + ix1) - ax * 0.5 * (lx0 + lx1),
                       ay, 0.5 * (iy0 + iy1) - ay * 0.5 * (ly0 + ly1))
    else:
        ax = (ix1 - ix0) / max(lx1 - lx0, 1e-6)
        ay = (iy1 - iy0) / max(ly1 - ly0, 1e-6)
        frame = _Frame(ax, ix0 - ax * lx0, ay, iy0 - ay * ly0)
    em = float(np.sqrt(max(ax * ay, 1e-9)))
    out.em = em

    pairs: list[tuple[int, int]] = []
    for _ in range(iterations):
        cost = _cost_matrix(items, cl_boxes, frame, em)
        pairs = _greedy(cost, MATCH_COST)
        if len(pairs) < 2:
            break
        # Refit y (affine) and x (monotone piecewise linear) from the matches.
        ly = np.array([items[i].center[1] for i, _ in pairs])
        iy = np.array([0.5 * (cl_boxes[j][1] + cl_boxes[j][3]) for _, j in pairs])
        if np.ptp(ly) > 1e-6:
            A = np.stack([ly, np.ones_like(ly)], axis=1)
            (a, b), *_ = np.linalg.lstsq(A, iy, rcond=None)
            if 0.4 * ay < a < 2.5 * ay:
                frame.ay, frame.by = float(a), float(b)
        lxs = np.array([items[i].center[0] for i, _ in pairs])
        ixs = np.array([0.5 * (cl_boxes[j][0] + cl_boxes[j][2]) for _, j in pairs])
        if np.ptp(lxs) > 1e-6:
            A = np.stack([lxs, np.ones_like(lxs)], axis=1)
            (a, b), *_ = np.linalg.lstsq(A, ixs, rcond=None)
            if a > 0:
                frame.ax, frame.bx = float(a), float(b)
        frame.knots = _x_knots(list(zip(lxs.tolist(), ixs.tolist())))
        em = float(np.sqrt(max(frame.ax * frame.ay, 1e-9)))
        out.em = em

    cost = _cost_matrix(items, cl_boxes, frame, em)
    pairs = _greedy(cost, MATCH_COST)
    matched_items = {i for i, _ in pairs}
    matched_clusters = {j for _, j in pairs}
    lengths = stroke_lengths(strokes) + 0.3 * unit  # dots count a little
    ink_total = float(lengths.sum())
    ink_matched = float(sum(lengths[k] for j in matched_clusters for k in clusters[j]))
    share_items = len(matched_items) / n_i
    share_ink = ink_matched / max(ink_total, 1e-9)
    if n_i >= 2 and share_items >= 0.999 and len(matched_clusters) == n_c:
        out.status = "full"
    elif share_items >= FULL_SHARE and share_ink >= FULL_SHARE:
        out.status = "partial"
    else:
        out.status = "rejected"
        out.reason = f"matched {len(matched_items)}/{n_i} symbols, {share_ink:.0%} of the ink"

    # Per-match checks.
    for i, j in pairs:
        it = items[i]
        cx, cy, w, h = _item_dims(it, frame)
        b = cl_boxes[j]
        bw, bh = b[2] - b[0], b[3] - b[1]
        if it.kind == "glyph" and (h > 1.6 * w or len(it.label) == 1 and it.label.isalnum()):
            ratio = max(bh, 0.05 * em) / max(h, 0.05 * em)
        else:
            ratio = max(bw, 0.05 * em) / max(w, 0.05 * em)
        others_i = np.delete(cost[i], j)
        others_j = np.delete(cost[:, j], i)
        runner = min(others_i.min() if others_i.size else 9.0, others_j.min() if others_j.size else 9.0)
        m = Match(i, j, it.label, it.kind, list(clusters[j]), float(cost[i, j]),
                  margin=float(runner - cost[i, j]), size_ratio=float(ratio),
                  baseline_y=float(frame.y(it.baseline)))
        # Leave-one-out x position: the frame from the other matches only.
        others = [(items[a].center[0], 0.5 * (cl_boxes[c][0] + cl_boxes[c][2]))
                  for a, c in pairs if a != i]
        knots = _x_knots(others)
        if knots is not None:
            f2 = _Frame(frame.ax, frame.bx, frame.ay, frame.by)
            f2.knots = knots
            pred = float(f2.x(it.center[0]))
            m.loo = abs(pred - 0.5 * (b[0] + b[2])) / em
        out.matches.append(m)
        if out.status == "rejected" or it.kind != "glyph" or not it.label:
            continue
        reasons = m.reasons
        limit = ACCEPT_COST if out.status == "full" else 0.8 * ACCEPT_COST
        if m.cost > limit:
            reasons.append(f"cost {m.cost:.2f}")
        if m.loo > ACCEPT_LOO:
            reasons.append(f"position {m.loo:.2f} em off")
        if m.margin < ACCEPT_MARGIN:
            reasons.append(f"ambiguous (margin {m.margin:.2f})")
        if it.label in DOT_LABELS:
            if max(bw, bh) > DOT_MAX_EM * em:
                reasons.append(f"too large for a dot ({max(bw, bh) / em:.2f} em)")
        elif not SIZE_RATIO[0] <= ratio <= SIZE_RATIO[1]:
            reasons.append(f"size x{ratio:.2f}")
        if len(m.strokes) not in allowed_stroke_counts(it.label, reference):
            reasons.append(f"{len(m.strokes)} strokes")
        m.accepted = not reasons
    # Ink no symbol was matched with may be a missing part of a neighbour
    # (a stroke of an "H" clustered apart): such neighbours are not banked.
    for j in set(range(n_c)) - matched_clusters:
        u = cl_boxes[j]
        for m in out.matches:
            if not m.accepted:
                continue
            b = cl_boxes[m.cluster]
            gap = max(u[0] - b[2], b[0] - u[2], u[1] - b[3], b[1] - u[3])
            if gap < 0.3 * em:
                m.accepted = False
                m.reasons.append("unmatched ink next to it")
    out.matches.sort(key=lambda m: m.item)
    return out


# ==========================================================================
# Shape check against a reference bank
# ==========================================================================


class ShapeReference:
    """Nearest-label ranks of a symbol's shape among the reference writers."""

    def __init__(self, bank: SymbolBank, labels: Sequence[str] | None = None, per_label: int = 60):
        self.labels: list[str] = []
        rows, owners = [], []
        for lab in labels if labels is not None else bank.labels():
            vs = bank.variants(lab)[:per_label]
            if not vs:
                continue
            self.labels.append(lab)
            for v in vs:
                rows.append(shape_descriptor(v))
                owners.append(len(self.labels) - 1)
        self.desc = np.stack(rows) if rows else np.zeros((0, 144))
        self.owner = np.asarray(owners, dtype=int)

    def rank(self, symbol: Symbol, label: str, k: int = 3) -> tuple[int, list[str]]:
        """Rank (1 = best) of ``label`` among all labels, and the top labels."""
        if label not in self.labels or not len(self.desc):
            return 0, []
        d = np.sqrt(np.maximum(2.0 - 2.0 * self.desc @ shape_descriptor(symbol), 0.0))
        scores = np.full(len(self.labels), np.inf)
        for li in range(len(self.labels)):
            dl = np.sort(d[self.owner == li])[:k]
            scores[li] = float(dl.mean())
        order = np.argsort(scores, kind="stable")
        top = [self.labels[int(i)] for i in order[:5]]
        rank = int(np.nonzero(order == self.labels.index(label))[0][0]) + 1
        return rank, top


def symbol_from_strokes(strokes: Sequence[np.ndarray], label: str, source: str = "") -> Symbol | None:
    return normalize_ink(Ink([np.asarray(s, dtype=np.float32) for s in strokes]), label, source=source)


__all__ = [
    "Alignment", "DOT_LABELS", "DOT_MAX_EM", "Item", "Match", "ShapeReference", "align_formula",
    "allowed_stroke_counts", "bank_label", "cluster_symbols", "layout_items", "symbol_from_strokes",
]
