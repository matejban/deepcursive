import numpy as np
import pytest

from deepcursive.engines.base import FormulaEngine, UnsupportedFormula
from deepcursive.engines.mathtext import MathtextEngine, layout_formula, normalize_latex
from deepcursive.ink import FormulaInk


def _glyph(layout, char):
    return next(g for g in layout.glyphs if g.codepoint == ord(char))


def test_mathwriting_aliases_are_translated():
    assert normalize_latex(r"a\le b\ge c\ne d").replace(" ", "") == r"a\leqb\geqc\neqd"
    assert r"\dfrac" in normalize_latex(r"\frac{a}{b}")
    assert normalize_latex(r"\mathcal{X}").replace(" ", "") == r"\mathit{X}"


def test_sub_and_superscripts_sit_right():
    layout = layout_formula("x_{i}^{2}")
    x, i, two = _glyph(layout, "x"), _glyph(layout, "i"), _glyph(layout, "2")
    assert i.fontsize < x.fontsize and two.fontsize < x.fontsize
    assert i.y > x.y > two.y  # y grows downwards: subscript lower, superscript higher
    assert i.x > x.x and two.x > x.x


def test_fraction_bar_spans_numerator_and_denominator():
    layout = layout_formula(r"\frac{a+b}{c}")
    assert len(layout.rules) == 1
    x0, y0, x1, y1 = layout.rules[0]
    a, c = _glyph(layout, "a"), _glyph(layout, "c")
    assert a.y < y0 and c.y > y1  # numerator above, denominator below the bar
    assert x0 <= a.box()[0] and x1 >= c.box()[2]
    assert layout.height > 0 and layout.depth > 0


@pytest.mark.parametrize(
    "latex",
    [
        r"\frac{a}{b}", r"x_{i}^{2}", r"\sqrt{x}", r"\sqrt[3]{x}", r"\sum_{i=0}^{n}", r"\int_0^1 f",
        r"\overline{x}", r"\hat{x}", r"\alpha\beta\Gamma", r"a\le b", r"a\ge b", r"a\rightarrow b",
        r"\mathbb{R}", r"log(x)+sin(y)", r"\lim_{n\rightarrow\infty}", r"\binom{n}{k}",
        r"\left(\frac{a}{b}\right)", r"\vec{v}", r"(\begin{matrix}a&b\\ c&d\end{matrix})",
        r"\begin{pmatrix}1\\2\\3\end{pmatrix}", r"f=\begin{cases}1&x>0\\0&x\le0\end{cases}",
        r"A\\ B", r"\{\begin{matrix}3\\ 5\end{matrix}\}",
    ],
)
def test_supported_mathwriting_constructs(latex):
    engine = MathtextEngine(bank=None)
    assert engine.supports(latex), latex


@pytest.mark.parametrize("latex", ["", "   ", r"\frac{a}", r"\begin{tabular}{c}a\end{tabular}", "a & b", "x^"])
def test_unsupported_formulas_raise(latex):
    with pytest.raises(UnsupportedFormula):
        layout_formula(latex)
    assert not MathtextEngine(bank=None).supports(latex)


def test_matrix_rows_and_columns_are_laid_out():
    layout = layout_formula(r"(\begin{matrix}a&b\\ c&d\end{matrix})")
    a, b, c, d = (_glyph(layout, ch) for ch in "abcd")
    assert abs(a.y - b.y) < 0.05 and abs(c.y - d.y) < 0.05  # rows share a baseline
    assert c.y - a.y > 0.8  # second row clearly below the first
    assert b.x - a.x > 0.8 and d.x - c.x > 0.8  # columns apart
    parens = [g for g in layout.glyphs if g.codepoint in (ord("("), ord(")"))]
    assert len(parens) == 2
    box = parens[0].box()
    assert box[3] - box[1] > 1.6  # the delimiters stretch around both rows


def test_render_produces_formula_ink(synthetic_bank):
    engine = MathtextEngine(synthetic_bank)
    assert isinstance(engine, FormulaEngine)
    ink = engine.render(r"\frac{\alpha}{\sqrt{x^2+1}}", np.random.default_rng(0))
    assert isinstance(ink, FormulaInk)
    assert ink.strokes and ink.width > 0 and ink.height > 0 and ink.depth > 0
    pts = np.concatenate(ink.strokes)
    # Every stroke stays near the layout box.
    assert pts[:, 0].min() > -0.3 and pts[:, 0].max() < ink.width + 0.3
    assert pts[:, 1].min() > -ink.height - 0.3 and pts[:, 1].max() < ink.depth + 0.3


def test_render_is_deterministic(synthetic_bank):
    a = MathtextEngine(synthetic_bank).render("x_{i}^{2}+y", np.random.default_rng(5))
    b = MathtextEngine(synthetic_bank).render("x_{i}^{2}+y", np.random.default_rng(5))
    assert len(a.strokes) == len(b.strokes)
    for sa, sb in zip(a.strokes, b.strokes):
        np.testing.assert_array_equal(sa, sb)


def test_render_raises_for_unsupported(synthetic_bank):
    with pytest.raises(UnsupportedFormula):
        MathtextEngine(synthetic_bank).render(r"\begin{tabular}{c}a\end{tabular}", np.random.default_rng(0))


def test_empty_root_index_and_blackboard_letters(synthetic_bank):
    assert MathtextEngine(bank=None).supports(r"t=\sqrt[]{x}")
    engine = MathtextEngine(synthetic_bank)
    engine.render(r"\mathbb{E}[X]", np.random.default_rng(0))
    kinds = {kind for kind, _ in engine.writer.coverage.how.values()}
    assert "outline" not in kinds  # the private-use STIX glyph maps back to a letter


def test_inline_limits_go_beside_big_operators():
    display = layout_formula(r"\sum_{i=1}^{n} x_i")
    inline = layout_formula(r"\sum_{i=1}^{n} x_i", inline=True)
    assert inline.height + inline.depth < display.height + display.depth
    s, i = _glyph(inline, "∑"), _glyph(inline, "i")
    assert i.x > s.box()[2] - 0.05  # the lower limit is to the right of the sum


def test_braced_first_cell_of_a_matrix_is_kept():
    layout = layout_formula(r"\begin{pmatrix}{a+b} & c \\ d & e\end{pmatrix}")
    chars = {chr(g.codepoint) for g in layout.glyphs}
    assert {"a", "+", "b", "c", "d", "e"} <= chars


def test_array_column_spec_is_not_written():
    layout = layout_formula(r"\left(\begin{array}{cc}a & b \\ c & d\end{array}\right)")
    assert sorted(chr(g.codepoint) for g in layout.glyphs if chr(g.codepoint).isalpha()) == list("abcd")


@pytest.mark.parametrize(
    "latex",
    [
        r"\begin{pmatrix}\frac{a}{b} & c \\ d & \frac{e}{f}\end{pmatrix}",  # cell heights differ
        r"\begin{bmatrix}\dfrac{x}{y} & u \\ v & w \\ p & q\end{bmatrix}",  # three rows
        r"\begin{pmatrix}a & \sum_{i=0}^{n} b \\ c & d \\ e & f\end{pmatrix}",
    ],
)
def test_matrix_cells_of_a_row_share_a_baseline(latex):
    layout = layout_formula(latex)
    rows = [r.split("&") for r in latex.split("}", 1)[1].rsplit(r"\end", 1)[0].split(r"\\")]
    # The baseline of a simple-letter cell in each column must agree within the row.
    for row in rows:
        ys = []
        for cell in row:
            letters = [ch for ch in cell if ch in "cdpquvwf" and "frac" not in cell and "sum" not in cell]
            if letters:
                ys.append(_glyph(layout, letters[-1]).y)
        if len(ys) > 1:
            assert max(ys) - min(ys) < 0.05, (row, ys)
