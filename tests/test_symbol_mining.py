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


def test_single_symbol_is_not_tautologically_accepted(synthetic_bank):
    # A long horizontal line misread as \cdot must be rejected, not given em=88 pt and cost=0.
    al = align_formula([np.array([[0.0, 0.0], [100.0, 1.0]])], r"\cdot", reference=synthetic_bank)
    assert al.status == "rejected" and not al.accepted

    # A tall thin bracket-like stroke misread as C must not be accepted.
    bracket = np.array([[3.0, 0.0], [0.0, 0.0], [0.0, 18.0], [3.0, 18.0]])
    al_c = align_formula([bracket], "C", reference=synthetic_bank, unit=10.0)
    assert not al_c.accepted

    # Even a well-proportioned single symbol cannot get status="full" (no context / LOO).
    sim = write_formula("x", synthetic_bank, np.random.default_rng(0), size=18.0)
    al_x = align_formula(sim.strokes, "x", reference=synthetic_bank, unit=10.0)
    assert al_x.status != "full"


def test_clean_dots_are_accepted_and_dashes_rejected_as_dot(synthetic_bank):
    rng = np.random.default_rng(1)
    for latex, dot_lab in ((r"a\cdot b", r"\cdot"), ("1.2", ".")):
        sim = write_formula(latex, synthetic_bank, rng, size=22.0)
        # Replace the font dot with a realistic zero-extent pen tap at its centre.
        strokes = list(sim.strokes)
        dot_idx = [k for k, lab in enumerate(sim.labels) if lab == dot_lab]
        assert len(dot_idx) == 1
        c = strokes[dot_idx[0]].mean(axis=0)
        strokes[dot_idx[0]] = np.array([c, c + [0.05, 0.05]])
        al = align_formula(strokes, latex, reference=synthetic_bank)
        assert dot_lab in {m.label for m in al.accepted}, (latex, al.matches)

        # A wide dash in the dot's place must be rejected as too large for a dot.
        strokes_dash = list(sim.strokes)
        strokes_dash[dot_idx[0]] = np.array([c - [6.0, 0.0], c + [6.0, 0.0]])
        al_dash = align_formula(strokes_dash, latex, reference=synthetic_bank)
        assert dot_lab not in {m.label for m in al_dash.accepted}


def test_stacked_x_knots_do_not_distort_item_width():
    from deepcursive.symbol_mining import Item, _Frame, _item_dims, _x_knots

    # Stacked numerator/denominator centres 0.02 em apart shifted by 12 pt in ink.
    knots = _x_knots([(0.0, 0.0), (1.00, 100.0), (1.02, 112.0), (2.0, 200.0)])
    assert knots is not None
    kx, _ = knots
    assert len(kx) == 3  # 1.00 and 1.02 merged into one knot

    frame = _Frame(ax=20.0, bx=0.0, ay=20.0, by=0.0)
    frame.knots = (np.array([0.0, 1.00, 1.02, 2.0]), np.array([0.0, 100.0, 112.0, 200.0]))
    it = Item("a", "glyph", (0.95, 0.0, 1.10, 0.5))
    _, _, w, h = _item_dims(it, frame)
    assert w == pytest.approx(20.0 * 0.15, rel=1e-6)
    assert h == pytest.approx(20.0 * 0.50, rel=1e-6)


def test_cluster_symbols_radicals_fractions_subscripts_and_multistroke():
    u = 10.0
    # 1. Radical must not swallow symbols under its roof.
    rad = np.array([[0.0, 8.0], [2.0, 12.0], [5.0, 0.0], [22.0, 0.0]])
    x1 = np.array([[8.0, 3.0], [16.0, 11.0]])
    x2 = np.array([[16.0, 3.0], [8.0, 11.0]])
    assert cluster_symbols([rad, x1, x2], unit=u) == [[0], [1, 2]]

    # 2. Close fraction bar must not merge with numerator or denominator.
    num = np.array([[4.0, 0.0], [5.0, 7.0]])
    fbar = np.array([[0.0, 8.0], [10.0, 8.0]])
    den = np.array([[3.0, 10.0], [7.0, 17.0]])
    assert cluster_symbols([num, fbar, den], unit=u) == [[0], [1], [2]]

    # 3. Subscript overlapping the corner of a wide base's bbox without touching stays separate.
    base_p = np.array([[0.0, 0.0], [0.0, 16.0], [0.0, 2.0], [8.0, 2.0], [8.0, 8.0], [0.0, 8.0]])
    sub_i = np.array([[5.5, 11.0], [5.5, 15.5]])
    sub_dot = np.array([[5.5, 9.5], [5.6, 9.6]])
    assert cluster_symbols([base_p, sub_i, sub_dot], unit=u) == [[0], [1, 2]]

    # 4. Two-stroke K (vertical stem + touching right arm) stays together.
    k_stem = np.array([[0.0, 0.0], [0.5, 12.0]])
    k_arm = np.array([[7.0, 1.0], [0.4, 6.0], [8.0, 12.0]])
    assert cluster_symbols([k_stem, k_arm], unit=u) == [[0, 1]]

    # 5. <= with normal vertical gap (0.25 * unit) stays together.
    lt = np.array([[7.0, 0.0], [0.0, 4.0], [7.0, 8.0]])
    under = np.array([[0.0, 10.5], [7.5, 10.5]])
    assert cluster_symbols([lt, under], unit=u) == [[0, 1]]

    # 6. \pi with strictly vertical legs (w=0) stays together in both stroke orders.
    top = np.array([[0.0, 0.0], [10.0, 0.0]])
    leg1 = np.array([[3.0, 1.3], [3.0, 9.5]])
    leg2 = np.array([[7.0, 1.3], [7.0, 9.5]])
    assert cluster_symbols([top, leg1, leg2], unit=u) == [[0, 1, 2]]
    assert cluster_symbols([leg1, leg2, top], unit=u) == [[0, 1, 2]]

    # 7. \Rightarrow (= + > at right tip) stays together.
    eq1 = np.array([[0.0, 3.0], [10.0, 3.0]])
    eq2 = np.array([[0.0, 7.0], [10.0, 7.0]])
    head = np.array([[9.5, 1.0], [14.0, 5.0], [9.5, 9.0]])
    assert cluster_symbols([eq1, eq2, head], unit=u) == [[0, 1, 2]]

    # 8. Slightly tilted "=" bars stay together.
    teq1 = np.array([[0.0, 0.0], [10.0, 3.6]])
    teq2 = np.array([[0.0, 4.5], [10.0, 8.1]])
    assert cluster_symbols([teq1, teq2], unit=u) == [[0, 1]]


def test_align_formula_with_radical_keeps_inner_symbol(synthetic_bank):
    rng = np.random.default_rng(4)
    sim = write_formula(r"y=\sqrt{x}", synthetic_bank, rng, size=22.0)
    # Build a single-stroke handwritten radical over the simulated x so the roof wraps x.
    y_st = [s for s, lab in zip(sim.strokes, sim.labels) if lab == "y"]
    eq_st = [s for s, lab in zip(sim.strokes, sim.labels) if lab == "="]
    x_st = [s for s, lab in zip(sim.strokes, sim.labels) if lab == "x"]
    x_pts = np.concatenate(x_st)
    xx0, xy0 = x_pts.min(axis=0)
    xx1, xy1 = x_pts.max(axis=0)
    rad = np.array([
        [xx0 - 11.0, xy0 + 0.5 * (xy1 - xy0)],
        [xx0 - 8.0, xy1 + 1.0],
        [xx0 - 4.0, xy0 - 4.5],
        [xx1 + 2.0, xy0 - 4.5],
    ])
    al = align_formula(y_st + eq_st + [rad] + x_st, r"y=\sqrt{x}", reference=synthetic_bank)
    assert al.status == "full"
    assert {"y", "=", "x"} <= {m.label for m in al.accepted}
