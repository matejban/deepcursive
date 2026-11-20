"""Regression tests for the findings of the second review of the renderer
(content lost or distorted without a report, formula breaking, macros)."""

import numpy as np

from deepcursive.document import Document, Footnote, Note, Paragraph, Table, TableCell, Text, plain_text
from deepcursive.engines.mathtext import MathtextEngine
from deepcursive.glyphs import GlyphWriter, Jitter
from deepcursive.latex import parse_latex
from deepcursive.layout import DocumentLayout, InkSetter, LayoutOptions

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


def _body(src: str, preamble: str = "") -> list:
    return parse_latex(preamble + "\\begin{document}\n" + src + "\n\\end{document}").blocks


def _content(blocks):
    return [b for b in blocks if not isinstance(b, Note)]


def _notes(blocks):
    return [b.issue for b in blocks if isinstance(b, Note)]


# -- 1. footnotes in tables ---------------------------------------------------


def test_footnote_in_a_table_cell_is_written_at_the_page_bottom(synthetic_bank):
    cell = TableCell([Text("masa"), Footnote(1, (Text("Mjeri se u kilogramima."),))])
    table = Table([[cell, TableCell([Text("osnovna")])]], ["l", "l"], [None, None], [1, 1, 1], [1, 1])
    pages, layout, setter = _layout(synthetic_bank, [table])
    o = setter.opt
    assert len(pages) == 1
    note_strokes = [s for s in pages[0].strokes if float(s[:, 1].max()) > (o.last_row - 2) * o.pitch]
    # The rule above the notes and the note text ("Mjeri se u kilogramima.").
    assert len(note_strokes) > 10


# -- 2. square brackets after \\ ------------------------------------------------


def test_brackets_after_a_line_break_are_text_unless_they_are_a_length():
    from deepcursive.document import LineBreak

    para = _content(_body("Prvi redak.\\\\\n[Važna napomena] Drugi.\\\\[2pt] Treći.\\\\*[1ex] Četvrti."))[0]
    assert plain_text(para.inlines) == "Prvi redak.\n[Važna napomena] Drugi.\nTreći.\nČetvrti."
    assert sum(isinstance(x, LineBreak) for x in para.inlines) == 3


def test_brackets_after_a_row_break_in_align_and_tables_are_kept():
    from deepcursive.displaymath import split_rows

    assert split_rows(r"x &= 1 \\ [0, 1] &\subset R") == ["x &= 1 ", " [0, 1] &\\subset R"]
    assert split_rows(r"a \\[2pt] b \\[\baselineskip] c \\[-1.5mm] d") == ["a ", " b ", " c ", " d"]
    rows = _content(_body(r"\begin{align} x &= 1 \\ [0, 1] &\subset \mathbb{R} \end{align}"))[0].rows
    assert rows[1] == ["[0, 1]", r"\subset \mathbb{R}"]
    table = _content(_body("\\begin{tabular}{ll} a & b \\\\\n[x] & y \\end{tabular}"))[0]
    assert plain_text(table.rows[1][0].inlines) == "[x]"


def test_brackets_after_a_matrix_row_break_are_kept():
    from deepcursive.engines.mathtext import _matrix_body

    assert "[0, 1]" in _matrix_body("pmatrix", r"a \\ [0, 1]")
    assert "[2pt]" not in _matrix_body("pmatrix", r"a \\[2pt] b")


# -- 3. macro expansion ---------------------------------------------------------


def test_argument_letters_stay_apart_from_control_words_of_the_body():
    from deepcursive.macros import expand_macros

    text, _ = expand_macros(r"\newcommand{\a}{\alpha}\newcommand{\b}[1]{\a#1} $\b{x}$")
    assert r"\alpha x" in text
    text, _ = expand_macros(r"\newcommand{\eval}[1]{#1t} $\eval{\omega}$")
    assert r"\omega t" in text
    text, _ = expand_macros(r"\newcommand{\p}[1]{#1_1} $\p{x}$ $\p{\beta}$")
    assert "$x_1$" in text and r"$\beta_1$" in text


def test_let_to_a_primitive_keeps_the_old_meaning():
    from deepcursive.macros import expand_macros

    text, issues = expand_macros(r"\let\oldphi\phi \renewcommand{\phi}{\varphi} $\oldphi \neq \phi$")
    assert not issues
    assert r"\phi" in text.replace(r"\varphi", "") and r"\varphi" in text
    text, issues = expand_macros(r"\let\oldsum\sum \renewcommand{\sum}{\oldsum\limits} $\sum_i$")
    assert not issues
    assert text.split() == ["$\\sum", "\\limits_i$"]


def test_recursive_macro_is_cut_off_quickly_and_leaves_no_tail():
    import time

    from deepcursive.macros import expand_macros

    t = time.perf_counter()
    text, issues = expand_macros(r"Prije \def\a{x\a} \a kraj")
    assert time.perf_counter() - t < 0.5
    assert len(issues) == 1 and issues[0].kind == "lost"
    assert "x" not in text and text.split() == ["Prije", "kraj"]


def test_def_with_spaces_before_the_parameters():
    from deepcursive.macros import expand_macros

    text, issues = expand_macros(r"\def\foo #1#2{(#2,#1)} \foo ab")
    assert not issues and text.strip() == "(b,a)"


# -- 4. breaking formulas ---------------------------------------------------------


def test_overset_relation_is_one_break_point_with_its_arguments():
    from deepcursive.displaymath import measure, top_level_breaks
    from deepcursive.layout import _math_pieces

    latex = r"a+b+c+d+e+f+g \overset{!}{=} h+i+j+k+l+m+n"
    rel = [b for b in top_level_breaks(latex) if b.kind == "relation"]
    assert len(rel) == 1 and latex[rel[0].start : rel[0].end] == r"\overset{!}{=}"
    pieces = _math_pieces(latex)
    assert any(p.endswith(r"\overset{!}{=}") for p in pieces)
    assert all(measure(p) is not None for p in pieces)
    stack = r"x \stackrel{\text{def}}{=} y"
    assert [latex_ for latex_ in (b.kind for b in top_level_breaks(stack))] == ["relation"]
    # \overset over something that is not a relation is an ordinary atom.
    assert all(b.kind != "relation" for b in top_level_breaks(r"\overset{\circ}{A} + B"))


def test_inline_formula_with_overset_is_broken_without_raw_source(synthetic_bank):
    para = Paragraph([Text("Duga formula"), *_body_inlines(
        r"$a+b+c+d+e+f+g \overset{!}{=} h+i+j+k+l+m+n+o+p+q+r+s+t+u$ i još teksta.")])
    pages, layout, setter = _layout(synthetic_bank, [para])
    assert not setter.unsupported
    assert not [i for i in layout.issues if i.kind == "raw"]


def _body_inlines(src):
    return _content(_body(src))[0].inlines


def test_no_break_between_an_unbraced_command_and_its_arguments():
    from deepcursive.displaymath import _cut, measure, top_level_breaks

    latex = r"x \sqrt a \frac 1 2 \hat x \sqrt[3] b \mathbf v y"
    points = top_level_breaks(latex)
    pieces = _cut(latex, points)
    assert r"\frac 1 2" in pieces and r"\sqrt a" in pieces and r"\hat x" in pieces
    assert r"\sqrt[3] b" in pieces and r"\mathbf v" in pieces
    assert measure(r"\hat x") is not None and measure(r"\frac{1}{2}") is not None


def test_long_equation_without_sums_breaks_at_the_relation():
    from deepcursive.displaymath import break_formula, measure

    latex = r"\frac{a_1+\dots+a_{11}}{c} = \frac{b_1+\dots+b_{11}}{d}"
    total = measure(latex)
    lines = break_formula(latex, 0.6 * total)
    assert [ln.latex.split()[0] for ln in lines][1:] == ["="]
    assert len(lines) == 2
    assert all(measure(ln.latex) + ln.indent <= 0.6 * total + 1e-6 for ln in lines)


# -- 5. references in math, longtable captions, list labels, pipe tables -----------


def test_unknown_reference_in_a_formula_is_reported():
    for src in (r"\[ x = \eqref{nema} \]", r"Tekst $\ref{nema_je}$.",
                r"\begin{align} a &= \ref{nema} \end{align}"):
        notes = _notes(_body(src))
        assert [n.kind for n in notes] == ["unknown"], src
    # A known one is resolved without a report.
    blocks = _body(r"\begin{equation} a = 1 \label{eq:a} \end{equation} \[ b = \eqref{eq:a} \]")
    assert not _notes(blocks)
    assert _content(blocks)[1].latex == r"b = \text{(1)}"


def test_longtable_caption_is_kept():
    src = (r"\begin{longtable}{|l|l|} \caption{Rezultati}\\ \hline U & I \\ \hline 1 & 2 \\ \hline"
           r"\end{longtable}")
    table = _content(_body(src))[0]
    assert plain_text(table.caption) == "Table 1: Rezultati"
    assert table.caption_above
    assert [[plain_text(c.inlines) for c in row] for row in table.rows] == [["U", "I"], ["1", "2"]]


def test_list_labels_keep_their_math():
    from deepcursive.document import Math

    blocks = _content(_body(r"\begin{description}\item[$\alpha$-član] x\end{description}"
                            r"\begin{itemize}\item[$\beta$)] y\end{itemize}"))
    first, second = blocks[0].items[0], blocks[1].items[0]
    assert first.label is not None and Math(r"\alpha") in first.label
    assert second.label is not None and Math(r"\beta") in second.label


def test_list_label_with_math_is_written_as_a_formula(synthetic_bank):
    from deepcursive.document import ListBlock, ListItem, Math

    for kind, marker in (("description", r"$\alpha$"), ("", r"$\alpha$)")):
        label = [Math(r"\alpha")] + ([Text(")")] if not kind else [])
        item = ListItem([Text("x")], marker=marker, kind=kind, label=label)
        setter = _setter(synthetic_bank)
        formulas, words = [], []
        real_formula, real_word = setter.formula, setter.word
        setter.formula = lambda latex, *a, **k: formulas.append(latex) or real_formula(latex, *a, **k)
        setter.word = lambda text, *a, **k: words.append(text) or real_word(text, *a, **k)
        layout = DocumentLayout(setter, setter.opt, setter.rng)
        layout.run(Document([ListBlock([item])]))
        assert not setter.unsupported and not layout.issues
        # The label is the formula alpha, not the letters of "$\alpha$".
        assert formulas == [r"\alpha"], kind
        assert not any("$" in w or "alpha" in w for w in words), kind


def test_pipe_table_keeps_bars_inside_math_and_reports_extra_cells():
    from deepcursive.markdown import parse_markdown

    md = "| a | b |\n|---|---|\n| $|x|$ | $\\|v\\|$ |\n| 1 | 2 | 3 |\n"
    doc = parse_markdown(md)
    table = _content(doc.blocks)[0]
    cells = [[plain_text(c.inlines) for c in row] for row in table.rows]
    assert cells[1] == ["$|x|$", "$\\|v\\|$"]
    assert [n.kind for n in _notes(doc.blocks)] == ["lost"]
    # A plain escaped bar outside math is a literal bar (GFM).
    doc = parse_markdown("| a |\n|---|\n| x \\| y |\n")
    assert plain_text(_content(doc.blocks)[0].rows[1][0].inlines) == "x | y"


# -- extra snippets of the review that lost content silently ------------------------


def test_superscript_subscript_and_frame_in_text_become_formulas():
    from deepcursive.document import Math

    para = _content(_body(r"10\textsuperscript{3} m, H\textsubscript{2}O, \fbox{okvir} i \framebox[2cm]{x $y$}"))[0]
    items = para.inlines
    assert Math(r"{}^{\text{3}}") in items and Math(r"{}_{\text{2}}") in items
    assert Math(r"\boxed{\text{okvir}}") in items
    assert Math(r"\boxed{\text{x }y}") in items
    # "10" and the raised 3 stay one word (no space between them).
    k = items.index(Math(r"{}^{\text{3}}"))
    assert isinstance(items[k - 1], Text) and items[k - 1].text.endswith("10")


def test_superscript_that_cannot_be_a_formula_is_reported():
    blocks = _body(r"x\textsuperscript{\footnote{a}}")
    assert [n.kind for n in _notes(blocks)] == ["lost"]


def test_dddot_is_not_written_as_a_double_dot():
    from deepcursive.engines.mathtext import normalize_latex

    out = normalize_latex(r"\dddot{x} + \dddot y")
    assert r"\ddot" not in out
    assert out.count(r"\cdot") == 6


def test_textcolor_with_a_colour_model_keeps_only_the_text():
    para = _content(_body(r"\textcolor[RGB]{200,0,0}{tekst} i \textcolor{red}{crveno}"))[0]
    assert plain_text(para.inlines) == "tekst i crveno"


def test_hrulefill_is_not_a_rule_followed_by_fill():
    blocks = _body(r"Ime: \hrulefill")
    assert "fill" not in " ".join(plain_text(b.inlines) for b in _content(blocks) if hasattr(b, "inlines"))
    assert [n.kind for n in _notes(blocks)] == ["unknown"]


# -- 6. brace labels with a fraction ---------------------------------------------------


def test_fraction_bar_of_a_brace_label_moves_with_the_label():
    from deepcursive.engines.mathtext import (
        _even_matrix_rows,
        _find_decorations,
        _make_room_for_braces,
        layout_formula,
    )

    for latex, sign in ((r"\underbrace{a+b}_{\frac{1}{2}}", 1), (r"\overbrace{a+b}^{\frac{1}{2}}", -1)):
        lay = layout_formula(latex)
        glyphs, rules = _even_matrix_rows(list(lay.glyphs), list(lay.rules))
        decorations = _find_decorations(glyphs, rules)
        before = list(rules)
        _make_room_for_braces(glyphs, decorations, rules)
        one = next(g.box() for g in glyphs if g.codepoint == ord("1"))
        two = next(g.box() for g in glyphs if g.codepoint == ord("2"))
        moved = [r for r, b in zip(rules, before) if r != b]
        assert len(moved) == 1, latex
        bar_y = 0.5 * (moved[0][1] + moved[0][3])
        assert one[3] < bar_y < two[1], latex  # between numerator and denominator


# -- 7. orphaned heading, wide tags, align numbering ------------------------------------


def test_heading_after_a_tall_table_is_not_left_alone_at_the_page_bottom(synthetic_bank):
    rows = "\n".join(f"{k} & a \\\\ \\hline" for k in range(30))
    table = "\\begin{tabular}{|l|l|}\\hline " + rows + "\\end{tabular}\n"
    alone, _, _ = _layout(synthetic_bank, _body(table))
    pages, _, setter = _layout(synthetic_bank, _body(table + "\\section{Siroče} Tekst."))
    assert len(alone) == 1 and len(pages) == 2
    # Nothing but the table on the first page: the heading went on with its text.
    assert len(pages[0].strokes) == len(alone[0].strokes)


def test_block_moves_the_current_row_to_its_bottom(synthetic_bank):
    from deepcursive.layout import InkBox

    pages, layout, setter = _layout(synthetic_bank, [])
    o = setter.opt
    tall = InkBox([np.array([[0.0, -5.0], [10.0, 10.5 * o.pitch]], dtype=np.float32)], 10.0, 5.0, 10.5 * o.pitch)
    layout.pages.place(tall, o.text_left, wobble=False, block=True)
    top_row = round(float(layout.pages.pages[-1].strokes[0][0, 1] + 5.0) / o.pitch)
    assert layout.pages.row >= top_row + 10


def test_wide_equation_tag_stays_on_the_page(synthetic_bank):
    src = (r"\begin{equation} a+b+c+d+e+f+g+h+i+j+k+l+m+n = 0 \tag{Vrlo duga oznaka jednadžbe koja je duga}"
           r"\end{equation}")
    pages, layout, setter = _layout(synthetic_bank, _body(src))
    o = setter.opt
    pts = np.concatenate(pages[0].strokes)
    assert pts[:, 0].max() <= o.text_right + 2.0
    assert pts[:, 0].min() >= o.text_left - 2.0


def test_empty_align_row_takes_no_number_and_tag_parentheses_are_kept():
    from deepcursive.document import MathRows

    blocks = _body(r"\begin{align} a &= 1 \\ & \\ b &= 2 \label{eq:b} \end{align} \eqref{eq:b}"
                   r"\begin{equation} c = 3 \tag{1(a)} \label{eq:c} \end{equation} \eqref{eq:c}")
    rows = [b for b in _content(blocks) if isinstance(b, MathRows)][0]
    assert rows.tags == ["(1)", "(2)"]
    text = " ".join(plain_text(b.inlines) for b in _content(blocks) if hasattr(b, "inlines"))
    assert text == "(2) (1(a))"


def test_aligned_position_option_is_not_written():
    from deepcursive.document import MathRows

    block = _content(_body(r"\[ x = \begin{aligned}[t] a &= 1 \\ b &= 2 \end{aligned} \]"))[0]
    assert isinstance(block, MathRows)
    assert "[t]" not in " ".join(c for row in block.rows for c in row)
