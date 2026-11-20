"""Test helper: synthetic handwritten notes with known ground truth.

A formula is laid out with mathtext and every glyph is written with a symbol
from a bank (the synthetic font-outline bank of ``conftest``), then perturbed
like handwriting: per-symbol offsets and size changes, uneven spacing, a
global slant and scale, and placement on a page in points (``y`` down).
Strokes come out in writing order (symbol by symbol, left to right; rules
after the symbols above them), with the label of the symbol each belongs to.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from deepcursive.engines.mathtext import MARKERS, layout_formula
from deepcursive.glyphs import GlyphWriter, Jitter
from deepcursive.symbol_mining import bank_label
from deepcursive.symbols import SymbolBank


@dataclass
class SimFormula:
    latex: str
    strokes: list[np.ndarray]  # points, y down
    labels: list[str]  # per stroke: bank label, "" for rules
    symbol_of: list[int]  # per stroke: index of the written symbol


def write_formula(latex: str, bank: SymbolBank, rng: np.random.Generator, *, size: float = 22.0,
                  origin=(40.0, 100.0), spacing_noise: float = 0.06, slant: float = 0.08,
                  open_contours: bool = False) -> SimFormula:
    layout = layout_formula(latex)
    writer = GlyphWriter(bank, style_seed=int(rng.integers(1000)), pool_size=None, jitter=Jitter.none())
    pieces = []  # (x_key, strokes, label)
    for g in layout.glyphs:
        if g.codepoint in MARKERS or chr(g.codepoint).isspace():
            continue
        placed = writer.write(g.codepoint, g.font_path, g.fontsize, g.x, g.y, rng)
        if not placed.strokes:
            continue
        sts = [np.asarray(s, dtype=np.float64) for s in placed.strokes]
        if open_contours:  # a pen line, not a font outline: about half the ink per stroke
            sts = [s[: max(2, (len(s) * 3) // 5)] for s in sts]
        pieces.append((g.x, sts,
                       bank_label(g.codepoint, g.font_path, bank)))
    for x0, y0, x1, y1 in layout.rules:
        y = 0.5 * (y0 + y1)
        line = np.stack([np.linspace(x0, x1, 12), np.full(12, y)], axis=1)
        pieces.append((x0 + 1e-3, [line], ""))
    pieces.sort(key=lambda p: p[0])
    strokes, labels, symbol_of = [], [], []
    shift = 0.0
    for k, (_, sts, lab) in enumerate(pieces):
        shift += float(rng.normal(0.0, spacing_noise))
        dy = float(rng.normal(0.0, 0.03))
        scale = float(np.exp(rng.normal(0.0, 0.05)))
        allp = np.concatenate(sts)
        c = allp.mean(axis=0)
        for s in sts:
            s = (s - c) * scale + c + (shift, dy)
            s = s.copy()
            s[:, 0] -= slant * (s[:, 1])  # y down: lean right
            pts = s * size + origin
            strokes.append(pts)
            labels.append(lab)
            symbol_of.append(k)
    return SimFormula(latex, strokes, labels, symbol_of)


def cursive_word(x: float, baseline: float, width: float, unit: float, rng: np.random.Generator,
                 slope: float = 0.0) -> np.ndarray:
    """One connected 'cursive' stroke: up-and-down loops along the baseline."""
    n = max(40, int(width / unit * 30))
    t = np.linspace(0.0, 1.0, n)
    humps = max(2, int(width / (0.55 * unit)))
    xs = x + t * width + 0.25 * unit * np.sin(2 * np.pi * humps * t)
    ys = baseline - unit * (0.5 + 0.5 * np.cos(2 * np.pi * humps * t)) + rng.normal(0, 0.03 * unit, n)
    ys += slope * (xs - x)
    return np.stack([xs, ys], axis=1)


def frame(x0: float, y0: float, x1: float, y1: float) -> np.ndarray:
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0 + 0.5]], dtype=np.float64)


def arrow(x0: float, x1: float, y: float) -> list[np.ndarray]:
    shaft = np.stack([np.linspace(x0, x1, 20), np.full(20, y) + np.linspace(0, 0.8, 20)], axis=1)
    head = np.array([[x1 - 4, y - 3], [x1, y], [x1 - 4, y + 3]], dtype=np.float64)
    return [shaft, head]


@dataclass
class SimPage:
    strokes: list[np.ndarray]
    kinds: list[str]  # per stroke: text | formula | diagram
    line_of: list[int]  # per stroke: writing line (-1 for diagrams)
    formulas: list[SimFormula]


def note_page(bank: SymbolBank, rng: np.random.Generator, *, unit: float = 8.0) -> SimPage:
    """A page of notes: a text line, a formula line, a framed diagram, a mixed line."""
    strokes, kinds, line_of, formulas = [], [], [], []

    def add(sts, kind, line):
        for s in sts:
            strokes.append(np.asarray(s, dtype=np.float64))
            kinds.append(kind)
            line_of.append(line)

    # Line 0: three cursive words.
    x = 40.0
    for w in (60.0, 45.0, 80.0):
        add([cursive_word(x, 60.0, w, unit, rng)], "text", 0)
        x += w + 1.6 * unit
    # Line 1: a formula.
    f = write_formula(r"H(x)=-\sum_{i=1}^{n}p_i", bank, rng, size=2.2 * unit, origin=(40.0, 120.0),
                      open_contours=True)
    add(f.strokes, "formula", 1)
    formulas.append(f)
    # A diagram: a frame and an arrow across the page.
    add([frame(60.0, 170.0, 160.0, 230.0)], "diagram", -1)
    add(arrow(170.0, 380.0, 200.0), "diagram", -1)
    # Line 2: cursive word, then a short formula on the same line.
    add([cursive_word(40.0, 290.0, 70.0, unit, rng)], "text", 2)
    f2 = write_formula(r"x_i=1", bank, rng, size=2.2 * unit, origin=(150.0, 290.0), open_contours=True)
    add(f2.strokes, "formula", 2)
    formulas.append(f2)
    return SimPage(strokes, kinds, line_of, formulas)
