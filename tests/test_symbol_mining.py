"""Stroke-to-symbol alignment on synthetic formulas with known truth."""

from __future__ import annotations

import numpy as np
import pytest

from deepcursive.symbol_mining import (
    ShapeReference,
    align_formula,
    allowed_stroke_counts,
    cluster_symbols,
    layout_items,
    symbol_from_strokes,
)
from notes_sim import write_formula

FORMULAS = [
    r"x_i=\frac{a+b}{2}", r"H(x)=-\sum_{i=1}^{n}p_i", r"y=ax^2+bx+c", r"[p(x)]=[1,1-p]",
    r"\pi r^2 \le 4", r"X=\{x_1,x_2\}", r"\alpha+\beta=\sigma", r"C=1-\frac{1}{2}",
]


def _truth_ok(sim, m) -> bool:
    """The match holds exactly the strokes of one written symbol with that label."""
    symbols = {sim.symbol_of[k] for k in m.strokes}
    if len(symbols) != 1:
        return False
    sid = symbols.pop()
    whole = [k for k in range(len(sim.strokes)) if sim.symbol_of[k] == sid]
    return sorted(m.strokes) == whole and sim.labels[whole[0]] == m.label


def test_layout_items_labels_and_rules(synthetic_bank):
    items = layout_items(r"\frac{a}{b}=\sqrt{x}", synthetic_bank)
    kinds = sorted(i.kind for i in items)
    assert kinds == ["glyph", "glyph", "glyph", "glyph", "radical", "rule"]  # overline is in the radical
    assert sorted(i.label for i in items if i.kind == "glyph") == ["=", "a", "b", "x"]
    # Labels are the ones the renderer looks up: "\le" (the bank's), not "\leq".
    (le,) = [i.label for i in layout_items(r"a \leq b", synthetic_bank) if i.label not in ("a", "b")]
    assert le == r"\le"


def test_cluster_symbols_multi_stroke_symbols():
    u = 10.0
    bar = lambda x0, x1, y: np.array([[x0, y], [x1, y + 0.2]])  # noqa: E731
    vline = lambda x, y0, y1: np.array([[x, y0], [x + 0.3, y1]])  # noqa: E731
    strokes = [
        bar(0, 8, 0), bar(0, 8, 4),  # "=": two parallel bars
        vline(14, -8, 0), np.array([[14, -11], [14.2, -11.2]]),  # "i": stem, dot
        vline(20, -10, 0), vline(27, -10, 0), bar(19, 28, -5),  # "H": two legs, then the bar
        vline(34, -10, 0), bar(31, 37, -5),  # "+"-like cross
        vline(44, -12, -6), bar(41, 50, -4), vline(45, -2, 4),  # "1 over 1": three symbols
    ]
    clusters = cluster_symbols(strokes, unit=u)
    assert clusters == [[0, 1], [2, 3], [4, 5, 6], [7, 8], [9], [10], [11]]


@pytest.mark.parametrize("seed", range(4))
def test_alignment_is_correct_on_synthetic_formulas(synthetic_bank, seed):
    rng = np.random.default_rng(seed)
    accepted = total = 0
    for latex in FORMULAS:
        sim = write_formula(latex, synthetic_bank, rng)
        al = align_formula(sim.strokes, latex, reference=synthetic_bank)
        glyphs = [m for m in al.matches if m.kind == "glyph" and m.label]
        total += len([i for i in al.items if i.kind == "glyph"])
        for m in al.accepted:
            assert _truth_ok(sim, m), (latex, m.label, m.strokes)
            accepted += 1
        assert all(m.accepted == (not m.reasons) for m in glyphs)
    assert accepted >= 0.8 * total  # and none of them wrong


def test_wrong_reading_is_rejected(synthetic_bank):
    rng = np.random.default_rng(7)
    sim = write_formula(r"y=ax^2+bx+c", synthetic_bank, rng)
    # A reading with several symbols too many, or a different formula, does not align.
    for wrong in (r"y=ax^2+bx+c+d+e+f", r"\frac{1}{2}", r"\sum_{k=0}^{\infty}k^{2}"):
        al = align_formula(sim.strokes, wrong, reference=synthetic_bank)
        assert al.status == "rejected" and not al.accepted, (wrong, al.status)


def test_unparseable_reading_is_rejected(synthetic_bank):
    sim = write_formula(r"a+b", synthetic_bank, np.random.default_rng(0))
    al = align_formula(sim.strokes, r"\frac{a", reference=synthetic_bank)
    assert al.status == "rejected" and al.reason.startswith("layout")


def test_one_symbol_misread_keeps_only_unambiguous_matches(synthetic_bank):
    rng = np.random.default_rng(3)
    sim = write_formula(r"p(x)=a+b", synthetic_bank, rng)
    al = align_formula(sim.strokes, r"p(x)=a+bc", reference=synthetic_bank)  # one symbol too many
    for m in al.accepted:
        assert _truth_ok(sim, m)
    assert "c" not in {m.label for m in al.accepted}


def test_split_symbol_is_not_banked(synthetic_bank):
    """Ink of a symbol that clustered apart blocks the neighbour (no half symbols)."""
    rng = np.random.default_rng(5)
    sim = write_formula(r"a+H+b", synthetic_bank, rng)
    # Write the H with its legs far apart in time: the bar after "b".
    h = [k for k, lab in enumerate(sim.labels) if lab == "H"]
    order = [k for k in range(len(sim.strokes)) if k not in h[1:]] + h[1:]
    strokes = [sim.strokes[k] for k in order]
    al = align_formula(strokes, r"a+H+b", reference=synthetic_bank)
    for m in al.accepted:
        assert m.label != "H" or len(m.strokes) == len(h)


def test_swapped_reading_is_caught_by_the_shape_check(synthetic_bank):
    """Geometry cannot tell "ab" from "ba"; the shape reference can."""
    ref = ShapeReference(synthetic_bank)
    sim = write_formula(r"a\beta", synthetic_bank, np.random.default_rng(2))
    al = align_formula(sim.strokes, r"\beta a", reference=synthetic_bank)
    ranks = []
    for m in al.accepted:
        sym = symbol_from_strokes([sim.strokes[k] for k in m.strokes], m.label)
        ranks.append(ref.rank(sym, m.label)[0])
    assert ranks and all(r > 1 for r in ranks)
    good = align_formula(sim.strokes, r"a\beta", reference=synthetic_bank)
    for m in good.accepted:
        sym = symbol_from_strokes([sim.strokes[k] for k in m.strokes], m.label)
        assert ref.rank(sym, m.label)[0] == 1


def test_allowed_stroke_counts(synthetic_bank):
    assert allowed_stroke_counts("=", synthetic_bank) == {2}
    assert allowed_stroke_counts("unknown", synthetic_bank) == {1, 2, 3}
    assert allowed_stroke_counts("x", None) == {1, 2, 3}
