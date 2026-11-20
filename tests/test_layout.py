import numpy as np
import pytest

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
