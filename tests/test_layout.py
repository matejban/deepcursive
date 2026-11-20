import numpy as np

from deepcursive.document import DisplayMath, Document, Heading, Math, Paragraph, Text
from deepcursive.engines.base import UnsupportedFormula
from deepcursive.engines.mathtext import MathtextEngine
from deepcursive.glyphs import GlyphWriter, Jitter
from deepcursive.layout import DocumentLayout, InkSetter, LayoutOptions, break_lines, inline_words, layout_document
from deepcursive.markdown import parse_inline

QUIET = dict(line_slant=0.0, baseline_wobble=0.0, margin_jitter=0.0)


def _setter(bank, engine=None, fallback=None, **opts):
    writer = GlyphWriter(bank, jitter=Jitter.none())
    mathtext = MathtextEngine(bank, writer=writer)
    warnings = []
    setter = InkSetter(writer, engine or mathtext, fallback or mathtext, LayoutOptions(**opts),
                       np.random.default_rng(0), warn=warnings.append)
    return setter, warnings


def test_words_keep_attached_punctuation_and_formulas(synthetic_bank):
    setter, _ = _setter(synthetic_bank)
    words = inline_words(parse_inline("vrijedi $x$, a ne $y$."), setter, 12.0)
    assert [w.space_before for w in words] == [False, True, True, True, True]
    assert len(words) == 5  # "vrijedi" "x," "a" "ne" "y."


def test_word_wrap_respects_text_width(synthetic_bank):
    setter, _ = _setter(synthetic_bank, **QUIET)
    opt = setter.opt
    text = "riječ " * 80
    pages = layout_document(Document([Paragraph([Text(text)])]), setter)
    pts = np.concatenate(pages[0].strokes)
    assert pts[:, 0].min() >= opt.text_left - 2.0
    assert pts[:, 0].max() <= opt.text_right + 2.0
    assert len(pages) == 1


def test_break_lines_greedy():
    class B:
        def __init__(self, w):
            self.width = w

    class W:
        def __init__(self, w):
            self.box, self.space_before = B(w), True

    lines = break_lines([W(40), W(40), W(40), W(40)], 100, 100, 10)
    assert [len(line) for line in lines] == [2, 2]


def test_baselines_sit_on_the_grid(synthetic_bank):
    setter, _ = _setter(synthetic_bank, **QUIET)
    opt = setter.opt
    doc = Document([Paragraph([Text("ab " * 200)])])
    page = layout_document(doc, setter)[0]
    # The bottom of "a" / "b" (no descenders) is the baseline: a multiple of the pitch.
    bottoms = sorted({round(float(s[:, 1].max()), 0) for s in page.strokes})
    rows = [b / opt.pitch for b in bottoms]
    for r in rows:
        assert abs(r - round(r)) < 0.08, rows


def test_pagination_starts_new_pages(synthetic_bank):
    setter, _ = _setter(synthetic_bank, **QUIET)
    doc = Document([Paragraph([Text("riječ " * 60)]) for _ in range(20)])
    pages = layout_document(doc, setter)
    assert len(pages) > 1
    opt = setter.opt
    for page in pages:
        pts = np.concatenate(page.strokes)
        assert pts[:, 1].max() < opt.page_height - 0.4 * opt.pitch
        assert pts[:, 1].min() > 0


def test_heading_is_not_left_alone_at_the_bottom(synthetic_bank):
    setter, _ = _setter(synthetic_bank, **QUIET)
    opt = setter.opt
    # Fill the page so that only two rows are left, then add a heading.
    n_fill = opt.last_row - opt.first_row - 2
    layout = DocumentLayout(setter, opt, setter.rng)
    for _ in range(n_fill):
        layout.pages.place(layout.setter.word("riječ", opt.font_size), opt.text_left)
    assert len(layout.pages.pages) == 1
    layout.heading(Heading(2, [Text("naslov")]))
    assert len(layout.pages.pages) == 2  # moved to the next page with its text
    assert layout.pages.row == opt.first_row


def test_wide_display_formula_is_scaled_to_the_text_width(synthetic_bank):
    setter, _ = _setter(synthetic_bank, **QUIET)
    latex = "+".join(f"x_{{{i}}}" for i in range(40))
    page = layout_document(Document([DisplayMath(latex)]), setter)[0]
    pts = np.concatenate(page.strokes)
    assert pts[:, 0].min() >= setter.opt.text_left - 1.0
    assert pts[:, 0].max() <= setter.opt.text_right + 1.0


def test_unlayoutable_formula_is_written_as_source(synthetic_bank):
    setter, warnings = _setter(synthetic_bank)
    pages = layout_document(Document([Paragraph([Math(r"\begin{tabular}a\end{tabular}")])]), setter)
    assert pages[0].strokes
    assert setter.unsupported == [r"\begin{tabular}a\end{tabular}"]
    assert warnings


class _PickyEngine:
    """Stand-in for the model engine: refuses everything with a '+'."""

    name = "model"

    def __init__(self, bank):
        self.inner = MathtextEngine(bank)
        self.calls = 0

    def render(self, latex, rng):
        self.calls += 1
        if "+" in latex:
            raise UnsupportedFormula("too hard")
        return self.inner.render(latex, rng)


def test_formula_falls_back_to_mathtext_when_engine_refuses(synthetic_bank):
    picky = _PickyEngine(synthetic_bank)
    setter, warnings = _setter(synthetic_bank, engine=picky)
    doc = Document([Paragraph([Math("a"), Text(" i "), Math("a+b")])])
    layout_document(doc, setter)
    assert picky.calls == 2
    assert setter.engine_fallbacks == ["a+b"]
    assert setter.unsupported == [] and warnings == []


def test_superscript_line_packs_by_ink_not_by_box(synthetic_bank):
    """Plain text after a line with a tall formula in its middle still fits the next row
    when the tall part is elsewhere horizontally."""
    setter, _ = _setter(synthetic_bank, **QUIET)
    opt = setter.opt
    layout = DocumentLayout(setter, opt, setter.rng)
    tall = layout.setter.formula(r"\frac{a}{b}", opt.font_size, inline=True)
    layout.pages.place(tall, opt.text_right - tall.width)  # tall ink at the right edge
    first = layout.pages.row
    layout.pages.place(layout.setter.word("riječ", opt.font_size), opt.text_left)
    assert layout.pages.row == first + 1
    layout.pages.place(tall, opt.text_left)
    third = layout.pages.row
    layout.pages.place(layout.setter.word("riječ", opt.font_size), opt.text_left)
    assert layout.pages.row >= third + 2  # directly below the fraction: needs another row


def _fill_to(layout, rows_left: int) -> None:
    """Place one-word lines until ``rows_left`` free rows remain on the page."""
    opt = layout.opt
    for _ in range(opt.last_row - opt.first_row + 1 - rows_left):
        layout.pages.place(layout.setter.word("riječ", opt.font_size), opt.text_left)


def test_list_marker_stays_with_first_line_across_a_page_break(synthetic_bank):
    from deepcursive.document import ListBlock, ListItem

    setter, _ = _setter(synthetic_bank, **QUIET)
    opt = setter.opt
    layout = DocumentLayout(setter, opt, setter.rng)
    # list_block leaves one blank row first: two rows left -> the first line of the item
    # goes on the last row, the rest on the next page.
    _fill_to(layout, 2)
    for marker in ("-", "1."):
        layout = DocumentLayout(setter, opt, setter.rng)
        _fill_to(layout, 2)
        n_before = len(layout.pages.pages[0].strokes)
        layout.list_block(ListBlock([ListItem([Text("riječ " * 40)], marker=marker)]))
        first, second = layout.pages.pages[0], layout.pages.pages[1]
        text_x = opt.text_left + opt.pitch
        # The marker is drawn beside the first line, on the first page...
        added = np.concatenate(first.strokes[n_before:])
        assert added[:, 0].min() < text_x - 2.0, marker
        marker_pts = added[added[:, 0] < text_x - 2.0]
        assert abs(marker_pts[:, 1].mean() - opt.last_row * opt.pitch) < opt.pitch, marker
        # ...and the second page has no marker.
        assert np.concatenate(second.strokes)[:, 0].min() > text_x - 2.0, marker


def test_over_long_list_marker_does_not_mirror_the_text(synthetic_bank):
    from deepcursive.document import ListBlock, ListItem

    setter, _ = _setter(synthetic_bank, **QUIET)
    opt = setter.opt
    label = "dugačka oznaka opisa " * 3
    doc = Document([ListBlock([ListItem([Text("tekst stavke " * 5)], marker=label)])])
    pages = layout_document(doc, setter)
    pts = np.concatenate(pages[0].strokes)
    assert pts[:, 0].min() >= opt.text_left - 2.0
    assert pts[:, 0].max() <= opt.text_right + 2.0
    # The item text is written (not scaled to nothing) below or beside the marker.
    assert len(pages[0].strokes) > 60


def test_tall_ink_is_remembered_beyond_the_next_line(synthetic_bank):
    """A formula hanging down two rows on the right is not overwritten by the line
    after a short one."""
    setter, _ = _setter(synthetic_bank, **QUIET)
    opt = setter.opt
    layout = DocumentLayout(setter, opt, setter.rng)
    deep = layout.setter.formula(r"\frac{abcdef}{\frac{bcdefg}{\frac{cdefgh}{\frac{defghi}{efghij}}}}", opt.font_size, inline=False)
    assert deep.descent > 2.0 * opt.pitch
    x = opt.text_right - deep.width
    layout.pages.place(deep, x)
    bottom = max(float(s[:, 1].max()) for s in layout.pages.pages[0].strokes)
    layout.pages.place(layout.setter.word("a", opt.font_size), opt.text_left)  # short line
    n = len(layout.pages.pages[0].strokes)
    layout.paragraph([Text("riječ " * 12)], opt.font_size, opt.text_left)
    pts = np.concatenate(layout.pages.pages[-1].strokes[n:])
    under = pts[pts[:, 0] > x]
    assert under[:, 1].min() > bottom + 1.0


def test_ink_profile_does_not_wrap_around_the_page_edges(synthetic_bank):
    from deepcursive.layout import PageBuilder

    setter, _ = _setter(synthetic_bank, **QUIET)
    pages = PageBuilder(setter.opt, setter.rng)
    stroke = np.array([[0.5, 0.0], [1.0, -5.0]], dtype=np.float32)  # in the first column
    top = pages._top_profile([stroke])
    assert np.isfinite(top[:3]).all()
    assert np.isinf(top[-2:]).all()


def test_continuation_list_item_has_no_marker(synthetic_bank):
    from deepcursive.document import ListBlock, ListItem

    setter, _ = _setter(synthetic_bank, **QUIET)
    opt = setter.opt
    doc = Document([ListBlock([ListItem([Text("nastavak")], marker="")])])
    pts = np.concatenate(layout_document(doc, setter)[0].strokes)
    assert pts[:, 0].min() > opt.text_left + opt.pitch - 2.0  # only the text, at the item indent


def test_formula_refused_by_both_engines_is_only_reported_as_unsupported(synthetic_bank):
    picky = _PickyEngine(synthetic_bank)
    setter, warnings = _setter(synthetic_bank, engine=picky)
    bad = r"a+\begin{tabular}a\end{tabular}"
    layout_document(Document([Paragraph([Math(bad)])]), setter)
    assert setter.engine_fallbacks == []
    assert setter.unsupported == [bad]
