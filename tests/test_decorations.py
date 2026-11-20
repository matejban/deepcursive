"""Math constructs drawn by hand around mathtext's layout: boxes, strikes,
braces; even matrix rows; text and operators inside formulas."""

import numpy as np
import pytest

from deepcursive.engines.mathtext import MARKERS, MathtextEngine, layout_formula, normalize_latex


def _engine(bank):
    from deepcursive.glyphs import GlyphWriter, Jitter

    return MathtextEngine(bank, writer=GlyphWriter(bank, jitter=Jitter.none()))


def _extent(strokes):
    pts = np.concatenate(strokes)
    return pts.min(axis=0), pts.max(axis=0)


@pytest.mark.parametrize("latex", [
    r"\boxed{x^2}", r"a+\cancel{b}", r"\bcancel{ab}", r"\xcancel{x}", r"\underbrace{a+b}_{n}",
    r"\overbrace{a+b}^{k}", r"\underbrace{a+b}", r"\underline{a+b}", r"\text{za } x>0",
    r"\operatorname{sgn} x", r"\mathrm{d}x", r"a \coloneqq b", r"a \pmod{p}", r"A \xrightarrow{f} B",
    r"\tfrac{1}{2}", r"\dfrac{1}{2}", r"\sum\limits_{k} \displaystyle x", r"x \label{a} \tag{3}",
    r"a\quad b\qquad c\,d\;e\!f", r"\frac{\cancel{2} a}{\cancel{2} b}", r"\boxed{\boxed{x}}",
])
def test_constructs_are_supported(latex):
    assert MathtextEngine(bank=None).supports(latex), latex


def test_markers_take_no_room():
    plain = layout_formula("a+b+c")
    for latex in (r"a+\cancel{b}+c", r"\underbrace{a+b+c}_{n}"):
        lay = layout_formula(latex)
        assert lay.width == pytest.approx(plain.width, abs=0.03)
        assert lay.height == pytest.approx(plain.height, abs=0.03)
    assert any(g.codepoint in MARKERS for g in layout_formula(r"\cancel{b}").glyphs)


def test_box_encloses_the_written_content(synthetic_bank):
    eng = _engine(synthetic_bank)
    rng = np.random.default_rng(0)
    plain = eng.render(r"\frac{a}{b}", rng)
    boxed = eng.render(r"\boxed{\frac{a}{b}}", np.random.default_rng(0))
    assert len(boxed.strokes) == len(plain.strokes) + 1
    frame = boxed.strokes[-1]
    (fx0, fy0), (fx1, fy1) = frame.min(axis=0), frame.max(axis=0)
    (cx0, cy0), (cx1, cy1) = _extent(boxed.strokes[:-1])
    assert fx0 < cx0 and fy0 < cy0 and fx1 > cx1 and fy1 > cy1
    assert boxed.width > plain.width  # room on both sides


def test_cancel_strokes_go_across_the_content(synthetic_bank):
    eng = _engine(synthetic_bank)
    for latex, n in ((r"\cancel{b}", 1), (r"\bcancel{b}", 1), (r"\xcancel{b}", 2)):
        ink = eng.render(latex, np.random.default_rng(0))
        strikes = ink.strokes[-n:]
        (cx0, cy0), (cx1, cy1) = _extent(ink.strokes[:-n])
        for s in strikes:
            assert s[:, 0].min() < cx0 + 0.1 and s[:, 0].max() > cx1 - 0.1
            assert s[:, 1].min() < cy0 + 0.1 and s[:, 1].max() > cy1 - 0.1
        start, end = strikes[0][0], strikes[0][-1]
        if latex.startswith(r"\cancel"):
            assert start[1] > end[1]  # from bottom left up to top right
        if latex.startswith(r"\bcancel"):
            assert start[1] < end[1]


def test_underbrace_sits_between_content_and_label(synthetic_bank):
    eng = _engine(synthetic_bank)
    ink = eng.render(r"\underbrace{a+b+c}_{n}", np.random.default_rng(0))
    # Strokes in writing order: content glyphs, label "n", then the brace.
    brace = ink.strokes[-1]
    content_bottom = max(float(s[:, 1].max()) for s in ink.strokes[:-1] if s[:, 1].max() < 0.3)
    label_top = min(float(s[:, 1].min()) for s in ink.strokes[:-1] if s[:, 1].min() > 0.3)
    assert content_bottom < brace[:, 1].min() and brace[:, 1].max() < label_top
    assert np.ptp(brace[:, 0]) > 2.0  # as wide as a+b+c
    over = eng.render(r"\overbrace{a+b+c}^{k}", np.random.default_rng(0))
    brace = over.strokes[-1]
    assert brace[:, 1].max() < 0  # above the baseline
    # Strictly between the label "k" above it and the content below it.
    content_top = min(float(s[:, 1].min()) for s in over.strokes[:-1] if s[:, 1].max() > -0.2)
    label_bottom = max(float(s[:, 1].max()) for s in over.strokes[:-1] if s[:, 1].max() <= -0.2)
    assert label_bottom < brace[:, 1].min() and brace[:, 1].max() < content_top
    assert np.ptp(brace[:, 0]) > 2.0


def test_matrix_rows_are_evenly_spaced():
    from deepcursive.engines.mathtext import _even_matrix_rows

    for latex in (r"\begin{pmatrix}0&1&1\\1&-1&1\\0&0&-2\end{pmatrix}",
                  r"\begin{pmatrix}a\\b\\c\\d\\e\end{pmatrix}"):
        lay = layout_formula(latex)
        glyphs, _ = _even_matrix_rows(list(lay.glyphs), list(lay.rules))
        rows = sorted({round(g.y, 3) for g in glyphs if g.codepoint == 0x2800})
        gaps = np.diff(rows)
        assert len(rows) >= 3 and np.ptp(gaps) < 0.02, (latex, rows)


def test_text_inside_math_keeps_word_spaces():
    assert r"\text{za  sve}" in normalize_latex(r"\text{za sve}")


def test_unresolved_reference_in_math_is_a_question_mark():
    assert r"\text{(?)}" in normalize_latex(r"x \eqref{nema}")


def test_matrix_with_a_tall_row_keeps_equal_ink_gaps():
    from deepcursive.engines.mathtext import _content_box, _even_matrix_rows

    lay = layout_formula(r"\begin{pmatrix}a\\\dfrac{1}{2}\\c\end{pmatrix}")
    glyphs, rules = _even_matrix_rows(list(lay.glyphs), list(lay.rules))
    rows = [i for i, g in enumerate(glyphs) if g.codepoint == 0x2800]
    close = max(i for i, g in enumerate(glyphs) if g.codepoint in MARKERS)
    bounds = rows + [close]
    boxes = [_content_box(glyphs, rules, bounds[k] + 1, bounds[k + 1], -9, 9) for k in range(3)]
    gap1 = boxes[1][1] - boxes[0][3]
    gap2 = boxes[2][1] - boxes[1][3]
    assert gap1 > 0.05 and gap2 > 0.05 and abs(gap1 - gap2) < 0.05


def test_box_leaves_air_left_and_right_of_the_ink(synthetic_bank):
    eng = _engine(synthetic_bank)
    boxed = eng.render(r"\boxed{v = 1}", np.random.default_rng(0))
    frame = boxed.strokes[-1]
    (cx0, _), (cx1, _) = _extent(boxed.strokes[:-1])
    assert frame[:, 0].min() < cx0 - 0.15 and frame[:, 0].max() > cx1 + 0.15
