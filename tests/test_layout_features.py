"""Layout of tables, figures, footnotes, emphasis, numbered and broken display math."""

import numpy as np

from deepcursive.displaymath import break_formula, measure, top_level_breaks
from deepcursive.document import (
    DisplayMath,
    Document,
    Figure,
    Footnote,
    MathRows,
    Paragraph,
    Table,
    TableCell,
    Text,
)
from deepcursive.engines.mathtext import MathtextEngine
from deepcursive.glyphs import GlyphWriter, Jitter
from deepcursive.latex import parse_latex
from deepcursive.layout import DocumentLayout, InkSetter, LayoutOptions, layout_document

QUIET = dict(line_slant=0.0, baseline_wobble=0.0, margin_jitter=0.0)


def _setter(bank, **opts):
    writer = GlyphWriter(bank, jitter=Jitter.none())
    mathtext = MathtextEngine(bank, writer=writer)
    return InkSetter(writer, mathtext, mathtext, LayoutOptions(**{**QUIET, **opts}), np.random.default_rng(0),
                     warn=lambda m: None)


def _layout(bank, blocks, **opts):
    setter = _setter(bank, **opts)
    layout = DocumentLayout(setter, setter.opt, setter.rng)
    pages = layout.run(Document(blocks))
    return pages, layout, setter


def _cell(text):
    return TableCell([Text(text)])


def _table(rows, **kw):
    ncols = len(rows[0])
    kw.setdefault("align", ["l"] * ncols)
    kw.setdefault("vrules", [1] * (ncols + 1))
    kw.setdefault("hrules", [1] * (len(rows) + 1))
    return Table([[_cell(c) for c in row] for row in rows], **kw)


def test_table_is_drawn_inside_the_text_width_with_rules(synthetic_bank):
    table = _table([["a", "b"], ["ccc", "d"]])
    pages, layout, setter = _layout(synthetic_bank, [table])
    o = setter.opt
    pts = np.concatenate(pages[0].strokes)
    assert pts[:, 0].min() >= o.text_left - 2 and pts[:, 0].max() <= o.text_right + 2
    # Long nearly straight strokes: 3 horizontal and 3 vertical rules.
    long = [s for s in pages[0].strokes if np.ptp(s[:, 0]) > 20 or np.ptp(s[:, 1]) > 20]
    horizontal = [s for s in long if np.ptp(s[:, 0]) > np.ptp(s[:, 1])]
    assert len(horizontal) == 3 and len(long) - len(horizontal) == 3


def test_wide_table_wraps_text_columns_and_stays_in_the_text_width(synthetic_bank):
    words = "riječ " * 30
    table = _table([[words, words, "x"]], align=["l", "l", "r"])
    pages, _, setter = _layout(synthetic_bank, [table])
    o = setter.opt
    pts = np.concatenate(pages[0].strokes)
    assert pts[:, 0].min() >= o.text_left - 2 and pts[:, 0].max() <= o.text_right + 2
    assert np.ptp(pts[:, 1]) > 3 * o.pitch  # wrapped into several lines


def test_table_is_not_split_across_pages(synthetic_bank):
    filler = [Paragraph([Text("riječ " * 40)]) for _ in range(9)]
    table = _table([[str(i), "vrijednost"] for i in range(8)])
    pages, _, setter = _layout(synthetic_bank, filler + [table])
    assert len(pages) == 2
    # All the table ink (its rules) is on one page.
    long_first = [s for s in pages[0].strokes if np.ptp(s[:, 1]) > 40]
    long_second = [s for s in pages[1].strokes if np.ptp(s[:, 1]) > 40]
    assert not long_first and long_second


def test_text_after_a_table_goes_below_it(synthetic_bank):
    table = _table([["a"], ["b"], ["c"]])
    pages, _, setter = _layout(synthetic_bank, [table, Paragraph([Text("tekst")])])
    rules = [s for s in pages[0].strokes if np.ptp(s[:, 0]) > 15 and np.ptp(s[:, 1]) < 3]
    table_bottom = max(float(s[:, 1].max()) for s in rules)
    text = pages[0].strokes[-1]  # the last stroke belongs to "tekst"
    assert float(text[:, 1].min()) > table_bottom


def test_multicolumn_cell_interrupts_the_vertical_rule(synthetic_bank):
    table = Table([[TableCell([Text("zaglavlje")], span=2)], [_cell("a"), _cell("b")]],
                  ["c", "c"], [None, None], [1, 1, 1], [1, 1, 1], {})
    pages, _, _ = _layout(synthetic_bank, [table])
    vertical = [s for s in pages[0].strokes if np.ptp(s[:, 1]) > 14 and np.ptp(s[:, 0]) < 3]
    # Outer rules span both rows; the middle one only the second row.
    heights = sorted(np.ptp(s[:, 1]) for s in vertical)
    assert len(vertical) == 3 and heights[0] < 0.7 * heights[-1]


def test_markdown_style_table_caption_and_figure(synthetic_bank):
    table = _table([["a", "b"]])
    table.caption = [Text("Tablica 1: Opis")]
    fig = Figure([Text("Slika 1: Krug")], "krug.png", 0.5)
    pages, _, setter = _layout(synthetic_bank, [table, fig])
    assert len(pages) == 1 and len(pages[0].strokes) > 20


def test_footnote_goes_to_the_bottom_of_the_same_page(synthetic_bank):
    para = Paragraph([Text("tekst"), Footnote(1, (Text("bilješka"),)), Text(" dalje")])
    pages, _, setter = _layout(synthetic_bank, [para, Paragraph([Text("drugi odlomak")])])
    o = setter.opt
    assert len(pages) == 1
    ys = sorted(float(s[:, 1].max()) for s in pages[0].strokes)
    # The note is written on the last baseline rows of the page, below a short rule.
    assert ys[-1] > (o.last_row - 1) * o.pitch
    assert ys[-1] <= o.last_row * o.pitch + 0.3 * o.font_size


def test_footnote_rows_are_reserved(synthetic_bank):
    long = [Paragraph([Text("riječ " * 40)]) for _ in range(12)]
    long[0] = Paragraph([Text("riječ " * 40), Footnote(1, (Text("bilješka " * 30),))])
    pages, layout, setter = _layout(synthetic_bank, long)
    o = setter.opt
    page = pages[0]
    assert len(pages) > 1  # the body goes on on the next page
    note_lines = layout._note_lines(long[0].inlines[1:], o.font_size)
    assert len(note_lines) >= 2
    # The short rule above the notes: a flat stroke starting at the left margin.
    first = o.last_row - len(note_lines) + 1
    rule_y = (first - 0.75) * o.pitch
    rule = [s for s in page.strokes if abs(float(s[0, 0]) - o.text_left) < 1.0
            and np.ptp(s[:, 0]) > 0.25 * o.text_width and abs(float(s[:, 1].mean()) - rule_y) < 2.0]
    assert len(rule) == 1
    above = [s for s in page.strokes if float(s[:, 1].max()) < rule_y - 1.0]
    below = [s for s in page.strokes if float(s[:, 1].min()) > rule_y + 1.0]
    # Every stroke is either body text above the rule or note text below it ...
    assert len(above) + len(below) + 1 == len(page.strokes)
    # ... and below the rule there is nothing but the note.
    assert len(below) == sum(len(b.strokes) for b in note_lines)
    assert above and max(float(s[:, 1].max()) for s in above) < rule_y - 0.25 * o.pitch


def test_emphasis_is_underlined_and_bold_is_heavier(synthetic_bank):
    setter = _setter(synthetic_bank)
    plain = setter.word("abc", 12.0)
    bold = setter.word("abc", 12.0, "b")
    assert len(bold.strokes) == 2 * len(plain.strokes)
    pages, _, _ = _layout(synthetic_bank, [Paragraph([Text("riječ", "i")])])
    pages2, _, _ = _layout(synthetic_bank, [Paragraph([Text("riječ")])])
    assert len(pages[0].strokes) == len(pages2[0].strokes) + 1


def test_equation_number_is_at_the_right_margin(synthetic_bank):
    pages, _, setter = _layout(synthetic_bank, [DisplayMath("a = b", "(7)")])
    o = setter.opt
    pts = np.concatenate(pages[0].strokes)
    assert o.text_right - 15 < pts[:, 0].max() <= o.text_right + 2


def test_align_rows_line_up_at_the_relation(synthetic_bank):
    rows = MathRows([["a", "= b"], ["xxxxx", "= c"]], "align", [None, None])
    pages, _, setter = _layout(synthetic_bank, [rows])
    strokes = pages[0].strokes
    o = setter.opt
    # "=" is the widest flat symbol in each row; their left ends coincide.
    flat = [s for s in strokes if np.ptp(s[:, 1]) < 0.15 * o.font_size and np.ptp(s[:, 0]) > 0.3 * o.font_size]
    lefts = sorted(round(float(s[:, 0].min())) for s in flat)
    assert len(lefts) >= 2 and abs(lefts[0] - lefts[-1]) <= 2


def test_breaks_are_never_inside_groups_or_delimiters():
    bps = top_level_breaks(r"a = \frac{b+c}{d} + \left( e - f \right) - g(h+i)")
    ops = [(r"a = \frac{b+c}{d} + \left( e - f \right) - g(h+i)"[b.start : b.end], b.kind) for b in bps]
    assert ops == [("=", "relation"), ("+", "binary"), ("-", "binary")]


def test_long_formula_breaks_at_relations_then_operators():
    latex = r"y = a + b + c + d + e + f + g + h = x + y"
    lines = break_formula(latex, limit=6.0)
    assert len(lines) > 2
    assert lines[0].latex.startswith("y =")
    assert any(line.latex.startswith("=") for line in lines[1:])
    assert any(line.latex.startswith("+") for line in lines[1:])
    assert all(measure(line.latex) <= 6.0 + 1e-6 for line in lines)
    assert all(line.indent > 0 for line in lines[1:])
    # Nothing is lost.
    assert "".join(line.latex for line in lines).replace(" ", "") == latex.replace(" ", "")


def test_conditions_after_quad_go_on_their_own_line():
    lines = break_formula(r"a + b = c, \qquad x(0) = 1", limit=5.0)
    assert [line.latex for line in lines] == ["a + b = c,", "x(0) = 1"]


def test_long_display_formula_is_broken_not_shrunk(synthetic_bank):
    latex = " + ".join(rf"\frac{{a_{k}}}{{b_{k}}}" for k in range(14))
    pages, layout, setter = _layout(synthetic_bank, [DisplayMath("S = " + latex)])
    o = setter.opt
    pts = np.concatenate(pages[0].strokes)
    assert pts[:, 0].max() <= o.text_right + 2 and pts[:, 0].min() >= o.text_left - 2
    assert np.ptp(pts[:, 1]) > 2.5 * o.pitch  # several lines
    assert not [i for i in layout.issues if i.kind == "scaled"]


def test_long_inline_formula_can_break_across_lines(synthetic_bank):
    latex = " + ".join(f"x_{{{k}}}" for k in range(40))
    pages, layout, setter = _layout(synthetic_bank, [Paragraph([Text("Zbroj "), Math_(latex)])])
    o = setter.opt
    pts = np.concatenate(pages[0].strokes)
    assert pts[:, 0].max() <= o.text_right + 2
    assert np.ptp(pts[:, 1]) > o.pitch  # more than one line


def Math_(latex):
    from deepcursive.document import Math

    return Math(latex)


def test_descender_touching_a_tall_letter_does_not_waste_a_row(synthetic_bank):
    setter = _setter(synthetic_bank)
    o = setter.opt
    layout = DocumentLayout(setter, o, setter.rng)
    # The descender of "g" comes within a hair of the caron of "Ž" below it.
    layout.paragraph([Text("g")], o.font_size, o.text_left)
    first = layout.pages.row
    layout.paragraph([Text("Ž")], o.font_size, o.text_left)
    assert layout.pages.row == first + 1


def test_a_real_overlap_still_moves_the_line_down(synthetic_bank):
    setter = _setter(synthetic_bank)
    o = setter.opt
    layout = DocumentLayout(setter, o, setter.rng)
    layout.paragraph([Math_(r"\sum_{k=1}^{n}")], o.font_size, o.text_left)
    first = layout.pages.row
    layout.paragraph([Math_(r"\sum_{k=1}^{n}")], o.font_size, o.text_left)
    assert layout.pages.row >= first + 2


def test_document_from_latex_lays_out_all_new_blocks(synthetic_bank):
    src = r"""\documentclass{article}\begin{document}
\section{A} Tekst\footnote{bilješka} \emph{važno}.
\begin{tabular}{|c|c|}\hline a & b \\ \hline\end{tabular}
\begin{align} a &= b \\ &= c \end{align}
\begin{figure}\includegraphics{x.png}\caption{Slika}\end{figure}
\end{document}"""
    setter = _setter(synthetic_bank)
    pages = layout_document(parse_latex(src), setter)
    assert pages and sum(len(p.strokes) for p in pages) > 50
    assert [i.kind for i in setter.layout_issues] == ["placeholder"]


def test_non_breaking_space_inside_a_word_keeps_its_width(synthetic_bank):
    # "a~b" is one token with a no-break space; it must be as wide as "a b".
    setter = _setter(synthetic_bank)
    tied = setter.word("a b", 10.0)
    a, b = setter.word("a", 10.0), setter.word("b", 10.0)
    assert tied.width >= a.width + b.width + 0.5 * setter.opt.word_gap * 10.0
