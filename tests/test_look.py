"""The look of the notes: slant, variant preference and layout presets."""

from __future__ import annotations

import hashlib
import io
import json
import math
import zipfile
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from deepcursive import cli, rm
from deepcursive.document import (
    CodeBlock,
    DisplayMath,
    Document,
    Figure,
    Footnote,
    Heading,
    Issue,
    LineBreak,
    ListBlock,
    ListItem,
    Math,
    Note,
    PageBreak,
    Paragraph,
    Table,
    TableCell,
    Text,
)
from deepcursive.engines.mathtext import MathtextEngine
from deepcursive.glyphs import TEXT_FONT, GlyphWriter, Jitter, glyph_outline
from deepcursive.ink import Ink
from deepcursive.layout import (
    DEFAULT_LAYOUT,
    LAYOUT_PRESETS,
    DocumentLayout,
    InkSetter,
    LayoutOptions,
    _densify,
    layout_document,
    layout_preset,
    shear,
)
from deepcursive.pdf import STROKE_WIDTH
from deepcursive.render import kind_of, parse, render_document
from deepcursive.symbols import SymbolBank

ROOT = Path(__file__).resolve().parents[1]
QUIET = dict(line_slant=0.0, baseline_wobble=0.0, margin_jitter=0.0)


def _setter(bank, options: LayoutOptions, seed: int = 0) -> InkSetter:
    writer = GlyphWriter(bank, jitter=Jitter.none())
    mathtext = MathtextEngine(bank, writer=writer)
    return InkSetter(writer, mathtext, mathtext, options, np.random.default_rng(seed), warn=lambda m: None)


def _pts(strokes) -> np.ndarray:
    return np.concatenate(strokes, axis=0).astype(np.float64)


# -- shear geometry ----------------------------------------------------------


def test_shear_keeps_the_baseline_and_moves_points_by_their_height():
    s = np.array([[0.0, 0.0], [1.0, -10.0], [2.0, 4.0]], dtype=np.float32)
    (out,) = shear([s], 0.2)
    assert out.dtype == np.float32
    assert out[0].tolist() == [0.0, 0.0]  # on the baseline: does not move
    assert out[1, 0] == pytest.approx(1.0 + 2.0)  # 10 above: 2 to the right
    assert out[2, 0] == pytest.approx(2.0 - 0.8)  # below: to the left
    assert out[:, 1].tolist() == s[:, 1].tolist()
    assert shear([s], 0.0)[0] is s


def _shift_vs_height(slanted: np.ndarray, upright: np.ndarray, k: float) -> np.ndarray:
    """``x_slanted - x_upright - k * height``: constant when the shear is ``k``."""
    assert np.allclose(slanted[:, 1], upright[:, 1], atol=1e-3)  # nothing moves vertically
    return slanted[:, 0] - upright[:, 0] - k * (-upright[:, 1])


def test_text_is_sheared_around_its_baseline(synthetic_bank):
    upright = _setter(synthetic_bank, LayoutOptions(**QUIET)).word("l", 12.0)
    slanted = _setter(synthetic_bank, LayoutOptions(slant=10.0, **QUIET)).word("l", 12.0)
    k = math.tan(math.radians(10.0))
    rest = _shift_vs_height(_pts(slanted.strokes), _pts(upright.strokes), k)
    assert np.ptp(rest) < 1e-3  # the x shift is proportional to the height above the baseline
    assert slanted.width > upright.width  # the box sees the final geometry


def test_slanted_words_are_measured_after_the_shear(synthetic_bank):
    """Line breaking and kerning see the leaning letters: nothing overlaps."""
    box = _setter(synthetic_bank, LayoutOptions(slant=20.0, **QUIET)).word("lfl", 12.0)
    pts = _pts(box.strokes)
    assert pts[:, 0].min() == pytest.approx(0.0, abs=1e-3)
    assert pts[:, 0].max() == pytest.approx(box.width, abs=1e-3)


def test_display_formulas_stay_upright(synthetic_bank):
    a = _setter(synthetic_bank, LayoutOptions(**QUIET)).formula(r"\frac{x}{y} + l", 12.0, inline=False)
    b = _setter(synthetic_bank, LayoutOptions(slant=10.0, **QUIET)).formula(r"\frac{x}{y} + l", 12.0,
                                                                              inline=False)
    assert np.array_equal(_pts(a.strokes), _pts(b.strokes))
    assert a.width == b.width


def test_inline_formulas_lean_half_as_much_as_text(synthetic_bank):
    a = _setter(synthetic_bank, LayoutOptions(**QUIET)).formula("l^2", 12.0, inline=True)
    b = _setter(synthetic_bank, LayoutOptions(slant=10.0, **QUIET)).formula("l^2", 12.0, inline=True)
    k = 0.5 * math.tan(math.radians(10.0))
    rest = _shift_vs_height(_pts(b.strokes), _pts(a.strokes), k)
    assert np.ptp(rest) < 1e-3


def test_slanted_paragraph_stays_inside_the_text_width(synthetic_bank):
    opt = LayoutOptions(slant=15.0, **QUIET)
    setter = _setter(synthetic_bank, opt)
    pages = layout_document(Document([Paragraph([Text("Llama fill " * 60)])]), setter)
    pts = np.concatenate([s for p in pages for s in p.strokes])
    assert pts[:, 0].min() >= opt.text_left - 2.0
    assert pts[:, 0].max() <= opt.text_right + 2.0


# -- variant preference --------------------------------------------------------


def _leaning_bank(leans: list[float]) -> SymbolBank:
    """Label ``h`` drawn with the given right leans (tan), plus ``o``."""

    def ink(ch: str, k: float) -> Ink:
        strokes = []
        for c in glyph_outline(TEXT_FONT, ord(ch)):
            pts = np.asarray(c, dtype=np.float32) * 100.0
            pts[:, 1] *= -1.0
            strokes.append(pts)
        return Ink(strokes=shear(strokes, k))

    return SymbolBank.from_inks({"h": [ink("h", k) for k in leans], "o": [ink("o", 0.0)]}, name="leaning")


def test_right_leaning_variants_are_preferred():
    bank = _leaning_bank([-0.05, 0.0, 0.03, 0.30, 0.32, 0.35])
    slants = sorted(v.slant for v in bank.variants("h"))
    assert slants[-1] > 0.2 > slants[2]  # the bank sees the leans
    writer = GlyphWriter(bank, style_seed=0, pool_size=2)
    writer.target_slant = 0.0
    assert all(v.slant < 0.15 for v in writer.pool("h"))
    writer.prefer_slant(0.3)
    assert writer.effective_slant == pytest.approx(0.3)
    assert all(v.slant > 0.2 for v in writer.pool("h"))  # pools are chosen again
    writer.prefer_slant(None)
    assert all(v.slant < 0.15 for v in writer.pool("h"))


def test_preference_never_straightens_a_hand_that_leans_more():
    writer = GlyphWriter(_leaning_bank([0.0, 0.3]), style_seed=0)
    writer.target_slant = 0.4
    writer.prefer_slant(0.15)
    assert writer.effective_slant == pytest.approx(0.4)


def test_render_prefers_variants_that_lean_with_the_text(synthetic_bank):
    writer = GlyphWriter(synthetic_bank, style_seed=1)
    seen: list[float | None] = []
    orig_write = writer.write

    def spy_write(*a, **kw):
        seen.append(writer.min_slant)
        return orig_write(*a, **kw)

    writer.write = spy_write  # type: ignore[method-assign]
    render_document(parse("ab", "markdown"), writer=writer, options=layout_preset("airy"))
    assert seen and seen[0] == pytest.approx(math.tan(math.radians(8.5)))
    seen.clear()
    render_document(parse("ab", "markdown"), writer=writer, options=layout_preset("compact"))
    assert seen and seen[0] is None


# -- presets -----------------------------------------------------------------


def test_presets_have_the_numbers_of_the_two_looks():
    assert DEFAULT_LAYOUT == "airy"
    assert LAYOUT_PRESETS["compact"] == LayoutOptions()  # the original look
    compact = LAYOUT_PRESETS["compact"]
    assert (compact.font_size, compact.slant, compact.clearance, compact.extra_skip) == (12.5, 0.0, 2.6, 0)
    assert compact.heading_caps and not compact.blank_before_item
    airy = LAYOUT_PRESETS["airy"]
    assert airy.font_size == 16.0
    assert airy.heading_scale == (1.7, 1.4, 1.2)
    assert airy.display_scale == 1.05
    assert airy.word_gap == 0.75
    assert airy.slant == 8.5 and airy.inline_slant == 0.5
    assert airy.shear == pytest.approx(0.1495, abs=1e-3)
    assert airy.clearance == 6.0 and airy.extra_skip == 1
    assert (compact.min_line_rows, compact.note_scale) == (1, 0.82)
    assert (airy.min_line_rows, airy.note_scale) == (2, 0.72)
    assert not airy.heading_caps and airy.blank_before_item


def test_layout_preset_overrides_the_slant_and_rejects_unknown_names():
    assert layout_preset("compact", slant=8.5) == replace(LayoutOptions(), slant=8.5)
    assert layout_preset("airy", slant=0).slant == 0.0
    assert layout_preset("airy", slant=0).shear == 0.0
    assert layout_preset() is LAYOUT_PRESETS["airy"]
    with pytest.raises(ValueError, match="unknown layout"):
        layout_preset("cramped")


def test_default_render_uses_the_airy_preset(synthetic_bank):
    doc = parse("Riječ $x$ i tekst.", "markdown")
    default = render_document(doc, seed=4, bank=synthetic_bank).pdf
    assert default == render_document(doc, seed=4, bank=synthetic_bank, options=layout_preset("airy")).pdf
    assert default != render_document(doc, seed=4, bank=synthetic_bank, options=layout_preset("compact")).pdf


def test_clearance_comes_from_the_options(synthetic_bank):
    setter = _setter(synthetic_bank, LayoutOptions(clearance=6.0))
    assert DocumentLayout(setter, setter.opt, setter.rng).pages.CLEARANCE == 6.0
    setter = _setter(synthetic_bank, LayoutOptions())
    assert DocumentLayout(setter, setter.opt, setter.rng).pages.CLEARANCE == 2.6


def test_extra_skip_adds_rows_between_blocks(synthetic_bank):
    def second_baseline(opt):
        setter = _setter(synthetic_bank, opt)
        pages = layout_document(Document([Paragraph([Text("a")]), Paragraph([Text("o")])]), setter)
        return max(float(s[:, 1].max()) for s in pages[0].strokes)

    base = LayoutOptions(**QUIET)
    assert second_baseline(replace(base, extra_skip=1)) - second_baseline(base) == pytest.approx(base.pitch,
                                                                                                abs=1e-3)


def _caps_of_heading(bank, opt) -> bool:
    setter = _setter(bank, opt)
    dl = DocumentLayout(setter, opt, setter.rng)
    seen = []
    orig = dl.paragraph

    def spy(inlines, size, left, **kw):
        seen.append(kw.get("caps"))
        return orig(inlines, size, left, **kw)

    dl.paragraph = spy
    dl.heading(Heading(1, [Text("Prvi zadatak")]))
    return seen[0]


def test_headings_keep_their_case_in_the_airy_layout(synthetic_bank):
    assert _caps_of_heading(synthetic_bank, LAYOUT_PRESETS["compact"]) is True
    assert _caps_of_heading(synthetic_bank, LAYOUT_PRESETS["airy"]) is False


def _item_baselines(bank, opt) -> list[float]:
    setter = _setter(bank, opt)
    dl = DocumentLayout(setter, opt, setter.rng)
    ys = []
    orig = dl.paragraph

    def spy(*a, **kw):
        lines = orig(*a, **kw)
        ys.append(lines[0][1])
        return lines

    dl.paragraph = spy
    dl.para(Paragraph([Text("uvod")]))
    dl.list_block(ListBlock([ListItem([Text(w)], "-", 0) for w in ("Lgl", "hjp", "bgy")]))
    return ys[1:]


@pytest.mark.parametrize("preset", ["compact", "airy"])
def test_blank_row_before_every_list_item(synthetic_bank, preset):
    # Also in the airy layout, whose clearance already spaces lines by more than a row.
    base = replace(LAYOUT_PRESETS[preset], blank_before_item=False, extra_skip=0, **QUIET)
    tight = np.diff(_item_baselines(synthetic_bank, base))
    airy = np.diff(_item_baselines(synthetic_bank, replace(base, blank_before_item=True)))
    assert np.allclose(airy - tight, base.pitch)
    # With the extra gap between blocks, still exactly one blank row per item.
    both = np.diff(_item_baselines(synthetic_bank, replace(base, blank_before_item=True, extra_skip=1)))
    assert np.allclose(both, airy)


# -- command line ------------------------------------------------------------


def test_cli_passes_layout_and_slant(monkeypatch, tmp_path):
    seen = {}

    def fake_render_file(inp, out, **kw):
        seen.update(kw)
        raise SystemExit(0)

    monkeypatch.setattr("deepcursive.render.render_file", fake_render_file)
    src = tmp_path / "a.md"
    src.write_text("a")
    with pytest.raises(SystemExit):
        cli.render_main([str(src), "-o", str(tmp_path / "a.pdf")])
    assert seen["options"] == LAYOUT_PRESETS["airy"]
    with pytest.raises(SystemExit):
        cli.render_main([str(src), "-o", str(tmp_path / "a.pdf"), "--layout", "compact"])
    assert seen["options"] == LayoutOptions()
    with pytest.raises(SystemExit):
        cli.render_main([str(src), "--layout", "compact", "--slant", "8.5"])
    assert seen["options"] == replace(LayoutOptions(), slant=8.5)


@pytest.mark.parametrize("bad", ["abc", "45", "-31"])
def test_cli_rejects_bad_slant(bad, capsys):
    with pytest.raises(SystemExit) as exc:
        cli.render_main(["a.md", "--slant", bad])
    assert exc.value.code == 2


# -- readable minimum ----------------------------------------------------------


def test_readable_minimum_keeps_the_smallest_letters_of_the_compact_look():
    compact, airy = LAYOUT_PRESETS["compact"], LAYOUT_PRESETS["airy"]
    assert compact.readable_scale(0.72) == 0.72
    assert compact.readable_scale(0.72, display=True) == 0.72
    # Display formulas: 16 * 1.05 pt instead of 12.5 * 1.15 pt.
    assert airy.readable_scale(0.72, display=True) * 16.0 * 1.05 == pytest.approx(0.72 * 12.5 * 1.15)
    assert airy.readable_scale(0.6) * 16.0 == pytest.approx(0.6 * 12.5)
    small = replace(compact, font_size=10.0)
    assert small.readable_scale(0.72) == 0.72  # smaller letters never relax it


def test_wide_display_formula_report_uses_the_letter_size(synthetic_bank):
    from deepcursive.displaymath import MIN_DISPLAY_SCALE, _fit
    from deepcursive.layout import InkBox

    for opt, reported in ((LAYOUT_PRESETS["compact"], True), (LAYOUT_PRESETS["airy"], False)):
        setter = _setter(synthetic_bank, opt)
        dl = DocumentLayout(setter, opt, setter.rng)
        _fit(dl, InkBox([], 100.0, 1.0, 1.0), 0.66 * 100.0, "x")
        assert bool(dl.issues) is reported
    assert MIN_DISPLAY_SCALE == 0.72


# -- spacing of lines, table rows and footnotes ----------------------------------


def _baselines(bank, opt, doc) -> list[float]:
    setter = _setter(bank, opt)
    dl = DocumentLayout(setter, opt, setter.rng)
    ys = []
    orig = dl.pages.place

    def spy(*a, **kw):
        res = orig(*a, **kw)
        ys.append(res[1])
        return res

    dl.pages.place = spy
    dl.run(doc)
    return ys


def test_lines_with_little_ink_keep_the_minimum_line_distance(synthetic_bank):
    doc = Document([Paragraph([Text("ooo " * 60)])])  # no ascenders or descenders
    base = LayoutOptions(**QUIET)
    assert set(np.round(np.diff(_baselines(synthetic_bank, base, doc)) / base.pitch)) == {1.0}
    two = replace(base, min_line_rows=2)
    assert set(np.round(np.diff(_baselines(synthetic_bank, two, doc)) / base.pitch)) == {2.0}


def test_minimum_line_distance_does_not_add_to_block_gaps(synthetic_bank):
    doc = Document([Paragraph([Text("ooo")]), Paragraph([Text("ooo")])])
    base = LayoutOptions(**QUIET)
    gap = np.diff(_baselines(synthetic_bank, base, doc))
    assert np.allclose(np.diff(_baselines(synthetic_bank, replace(base, min_line_rows=2), doc)), gap)


def test_footnote_size_comes_from_the_options(synthetic_bank):
    from deepcursive.document import Footnote

    note = Footnote(1, [Text("lll")])
    heights = []
    for scale in (0.82, 0.5):
        opt = LayoutOptions(note_scale=scale, **QUIET)
        setter = _setter(synthetic_bank, opt)
        (line,) = DocumentLayout(setter, opt, setter.rng)._note_lines((note,), 16.0)
        pts = _pts(line.strokes)
        heights.append(float(np.ptp(pts[:, 1])))
    assert heights[1] / heights[0] == pytest.approx(0.5 / 0.82, rel=0.05)


def test_table_rows_without_a_rule_keep_the_layout_clearance(synthetic_bank):
    doc = parse(r"\begin{tabular}{ll} a & b \\ lll & ggg \\ lll & ggg \end{tabular}", "latex")
    spans = []
    for clearance in (2.6, 12.0):
        setter = _setter(synthetic_bank, LayoutOptions(clearance=clearance, **QUIET))
        pages = layout_document(doc, setter)
        pts = _pts(pages[0].strokes)
        spans.append(float(np.ptp(pts[:, 1])))
    assert spans[1] > spans[0]


# -- compact layout byte-identity with main (examples without overlap fixes) --
# ``--layout compact`` matches ``main`` before ``feat/izgled`` byte-for-byte
# except for multi-line table cells, footnotes with tall content (e.g.
# fractions), and tall tables split across pages with footnotes, where spacing
# intentionally keeps ink from overlapping. Those paths are verified by
# ink-clearance tests below and in ``tests/test_footnote_ink.py``.

_COMPACT_SYN_SHA256 = {
    ("primjer.md", 0): "e8230f21b64dea80f1c12c162085f73d404c7f48713cf22365f0aeb493940dc8",
    ("primjer.md", 3): "2870c44714e529f8ea028356323614898d9a88adff929280d002a5f7ab505ff2",
    ("primjer.tex", 0): "5965b42155480110c008d0aad68f5a1dfd48fee71aaecdaea3b8c81781afcd9b",
    ("primjer.tex", 3): "bdcec71c3c03dae688ef405c9ac459545ccbc7665c10a85526fc4bed28ba379d",
    ("zadaca.tex", 0): "fcc50898377e4902a661340d30c1f57df9aa27161c94f479d3a402506215e551",
    ("zadaca.tex", 3): "24c55bb555d0d958bf3ba6af904f953160fbebcda02bf11daed6e913d7da99d0",
}

_COMPACT_DATA_SHA256 = {
    ("primjer.md", 0): "da8a24be6788490580b92aaeb888a4e378dc1c25bc2e12813b415c6a2715d2b9",
    ("primjer.md", 3): "ee5245338141fa4aca466338b6a27048b935287919d240e55c49fefe83b4101c",
    ("primjer.tex", 0): "01273d22c1a0995f6e1b06f8ce84af16708a3d28f7cdeb9f4fcece98e45f5450",
    ("primjer.tex", 3): "839377766316a009d9263acb8d7b3d691a8a179a187dba07f903568c064ffbb1",
    ("zadaca.tex", 0): "72fee332d3e3e352efe1bebeb837a6fae69e006534afae96a74e6761fdc02d76",
    ("zadaca.tex", 3): "80e680c368383d7752a2f94ff33ff1ca29ca643ca0cdd29c66779a82b23cc18a",
}


@pytest.mark.parametrize(("name", "seed"), sorted(_COMPACT_SYN_SHA256))
def test_compact_layout_matches_main_bytes_synthetic(synthetic_bank, name, seed):
    """Example documents (without multi-line table cells, tall footnotes, or split footnote tables) stay byte-identical."""
    path = ROOT / "examples" / name
    doc = parse(path.read_text(encoding="utf-8"), kind_of(path))
    pdf = render_document(doc, seed=seed, bank=synthetic_bank, options=layout_preset("compact")).pdf
    assert hashlib.sha256(pdf).hexdigest() == _COMPACT_SYN_SHA256[(name, seed)]


@pytest.mark.data
@pytest.mark.parametrize(("name", "seed"), sorted(_COMPACT_DATA_SHA256))
def test_compact_layout_matches_main_bytes_with_data(name, seed):
    """Example documents (without multi-line table cells, tall footnotes, or split footnote tables) stay byte-identical."""
    path = ROOT / "examples" / name
    doc = parse(path.read_text(encoding="utf-8"), kind_of(path))
    pdf = render_document(doc, seed=seed, options=layout_preset("compact")).pdf
    assert hashlib.sha256(pdf).hexdigest() == _COMPACT_DATA_SHA256[(name, seed)]


@pytest.mark.parametrize("layout_name", ["compact", "airy"])
def test_multiline_table_cell_with_fraction_has_no_ink_touch(synthetic_bank, layout_name):
    """Synthetic document: multi-line table cells with fractions keep lines and rules clear in both layouts."""
    src = (
        "\\begin{document}\n"
        "\\begin{tabular}{|l|p{5.5cm}|}\n"
        "\\hline\n"
        r"$L$ & Faradayev zakon: $U_L = L\frac{di}{dt} \implies [L] = [U]\mathsf{T}/[i]$ "
        "i nastavak teksta u istom polju tablice \\\\\n"
        "\\hline\n"
        r"$C$ & Kondenzator: $i = C\frac{dU_C}{dt} \implies [C] = [i]\mathsf{T}/[U]$ "
        "i drugi redak teksta u polju tablice \\\\\n"
        "\\hline\n"
        "\\end{tabular}\n"
        "\\end{document}\n"
    )
    doc = parse(src, "latex")
    opt = layout_preset(layout_name)
    writer = GlyphWriter(synthetic_bank, style_seed=0)
    writer.prefer_slant(opt.shear or None)
    eng = MathtextEngine(synthetic_bank, writer=writer)
    rng = np.random.default_rng([0, 0xD0C])
    setter = InkSetter(writer, eng, eng, opt, rng, warn=lambda m: None)
    dl = DocumentLayout(setter, opt, rng)
    line_counts: list[int] = []
    orig_line_box = dl._line_box

    def spy_line_box(*a, **kw):
        box = orig_line_box(*a, **kw)
        line_counts.append(len(box.strokes))
        return box

    dl._line_box = spy_line_box  # type: ignore[method-assign]
    pages = dl.run(doc)
    assert len(pages) == 1
    # 2x2 table with wrapped second-column cells must produce strictly more than 4 cell lines.
    assert len(line_counts) >= 6
    strokes = pages[0].strokes
    cell_lines: list[list[np.ndarray]] = []
    off = 0
    for count in line_counts:
        cell_lines.append(strokes[off : off + count])
        off += count
    rules = strokes[off:]
    assert rules
    for i in range(len(cell_lines)):
        for j in range(i + 1, len(cell_lines)):
            assert _min_stroke_distance(cell_lines[i], cell_lines[j]) > STROKE_WIDTH, (layout_name, i, j)
        assert _min_stroke_distance(cell_lines[i], rules) > STROKE_WIDTH, (layout_name, i)


@pytest.mark.parametrize("layout_name", ["compact", "airy"])
def test_two_fraction_footnotes_after_30_lines_have_no_ink_touch(synthetic_bank, layout_name):
    """Synthetic document: ~30 lines followed by a line with two fraction footnotes stays clear in both layouts."""
    body_lines = "\n".join(f"Redak teksta broj {i} za provjeru prijeloma.\\\\" for i in range(1, 31))
    src = (
        "\\begin{document}\n"
        + body_lines
        + "\n"
        + r"Završni redak s prvom\footnote{Prva fusnota s razlomkom $\frac{a+b}{c+d}$ i opisom.}"
        + r" i drugom\footnote{Druga fusnota s razlomkom $\frac{x^2+1}{y^2+1}$ i nastavkom.} fusnotom."
        + "\n\\end{document}\n"
    )
    doc = parse(src, "latex")
    opt = layout_preset(layout_name)
    writer = GlyphWriter(synthetic_bank, style_seed=0)
    writer.prefer_slant(opt.shear or None)
    eng = MathtextEngine(synthetic_bank, writer=writer)
    rng = np.random.default_rng([0, 0xD0C])
    setter = InkSetter(writer, eng, eng, opt, rng, warn=lambda m: None)
    dl = DocumentLayout(setter, opt, rng)
    recorded: list[tuple[int, int, list[int]]] = []
    orig_write_notes = dl.pages._write_notes

    def spy_write_notes():
        if dl.pages._notes:
            recorded.append((
                len(dl.pages.pages) - 1,
                len(dl.pages.pages[-1].strokes),
                [len(b.strokes) for b in dl.pages._notes],
            ))
        orig_write_notes()

    dl.pages._write_notes = spy_write_notes  # type: ignore[method-assign]
    pages = dl.run(doc)
    assert any(len(nc) >= 2 for _, _, nc in recorded)
    for page_idx, body_end, note_counts in recorded:
        strokes = pages[page_idx].strokes
        body = strokes[:body_end]
        rule = [strokes[body_end]]
        assert body
        fn_lines: list[list[np.ndarray]] = []
        off = body_end + 1
        for count in note_counts:
            fn_lines.append(strokes[off : off + count])
            off += count
        assert off == len(strokes)
        body_bot = max(float(s[:, 1].max()) for s in body)
        rule_top = float(rule[0][:, 1].min())
        rule_bot = float(rule[0][:, 1].max())
        assert rule_top - body_bot > STROKE_WIDTH, (layout_name, page_idx, body_bot, rule_top)
        assert _min_stroke_distance(body, rule) > STROKE_WIDTH, (layout_name, page_idx)
        fn0_top = min(float(s[:, 1].min()) for s in fn_lines[0])
        assert fn0_top - rule_bot > STROKE_WIDTH, (layout_name, page_idx, rule_bot, fn0_top)
        assert _min_stroke_distance(rule, fn_lines[0]) > STROKE_WIDTH, (layout_name, page_idx)
        for k in range(len(fn_lines) - 1):
            prev_bot = max(float(s[:, 1].max()) for s in fn_lines[k])
            next_top = min(float(s[:, 1].min()) for s in fn_lines[k + 1])
            assert next_top - prev_bot > STROKE_WIDTH, (layout_name, page_idx, k, prev_bot, next_top)
            assert _min_stroke_distance(fn_lines[k], fn_lines[k + 1]) > STROKE_WIDTH, (layout_name, page_idx, k)


# -- review regressions -------------------------------------------------------


@pytest.mark.parametrize(("n_chars", "expect_scaled"), [(9, False), (10, False), (11, False), (13, True)])
def test_airy_table_in_readable_scale_zone_stays_inside_margins(synthetic_bank, n_chars, expect_scaled):
    """Tables scaled into [readable_scale(MIN_SCALE), MIN_SCALE) must fit inside text_width."""
    opt = replace(LAYOUT_PRESETS["airy"], **QUIET)
    table = Table(
        [[TableCell([Text("M" * n_chars)]) for _ in range(5)]],
        ["l"] * 5,
        [None] * 5,
        [1] * 6,
        [1, 1],
        {},
    )
    setter = _setter(synthetic_bank, opt)
    dl = DocumentLayout(setter, opt, setter.rng)
    pages = dl.run(Document([table]))
    pts = _pts(pages[0].strokes)
    assert pts[:, 0].min() >= opt.text_left - 2.0
    assert pts[:, 0].max() <= opt.text_right + 2.0
    scaled = [i for i in dl.issues if i.kind == "scaled"]
    assert bool(scaled) is expect_scaled


def _min_stroke_distance(strokes_a, strokes_b) -> float:
    """Closest Euclidean distance (pt) between two sets of pen centerlines."""
    pa = _densify(strokes_a, 0.5).astype(np.float64)
    pb = _densify(strokes_b, 0.5).astype(np.float64)
    # Bounding-box pre-filter is unnecessary for single lines (~few hundred pts).
    d2 = ((pa[:, None, :] - pb[None, :, :]) ** 2).sum(axis=2)
    return float(np.sqrt(d2.min()))


def test_airy_inline_fraction_does_not_overlap_line_below(synthetic_bank):
    """A narrow inline fraction denominator must not collide with ink below in airy."""
    opt = replace(LAYOUT_PRESETS["airy"], **QUIET)
    setter = _setter(synthetic_bank, opt)
    dl = DocumentLayout(setter, opt, setter.rng)
    # Narrow fraction denominator over a tall accented letter triggers the <=4-column contact path.
    dl.paragraph([Math(r"\frac{1}{g}")], opt.font_size, opt.text_left)
    split = len(dl.pages.page.strokes)
    dl.paragraph([Text("Č")], opt.font_size, opt.text_left)
    line1 = dl.pages.page.strokes[:split]
    line2 = dl.pages.page.strokes[split:]
    dist = _min_stroke_distance(line1, line2)
    assert dist > STROKE_WIDTH + 1.5  # physical ink edges stay clearly separated


@pytest.mark.data
def test_zadaca_airy_has_no_line_ink_overlap():
    """Every placed line in examples/zadaca.tex (airy) stays physically clear of the ink above it."""
    from deepcursive.symbols import default_bank

    doc = parse((ROOT / "examples" / "zadaca.tex").read_text(encoding="utf-8"), "latex")
    opt = layout_preset("airy")
    bank = default_bank()
    writer = GlyphWriter(bank, style_seed=0)
    writer.prefer_slant(opt.shear or None)
    eng = MathtextEngine(bank, writer=writer)
    rng = np.random.default_rng([0, 0xD0C])
    setter = InkSetter(writer, eng, eng, opt, rng, warn=lambda m: None)
    dl = DocumentLayout(setter, opt, rng)
    orig_place = dl.pages.place
    min_gap = float("inf")

    def spy_place(box, x, *, wobble=True, notes=None, block=False):
        nonlocal min_gap
        pre_pg = len(dl.pages.pages)
        pre_bottom = dl.pages._bottom.copy()
        pre_count = len(dl.pages.page.strokes)
        res = orig_place(box, x, wobble=wobble, notes=notes, block=block)
        if len(dl.pages.pages) == pre_pg and box.strokes:
            new_strokes = dl.pages.page.strokes[pre_count:]
            if new_strokes:
                raw = dl.pages._top_profile(new_strokes, dilate=0)
                both = np.isfinite(raw) & np.isfinite(pre_bottom)
                if both.any():
                    min_gap = min(min_gap, float(np.min(raw[both] - pre_bottom[both])))
        return res

    dl.pages.place = spy_place
    dl.run(doc)
    assert min_gap > STROKE_WIDTH + 1.5


def test_airy_multiline_table_cell_keeps_lines_clear_of_each_other(synthetic_bank):
    """Lines inside a multi-line table cell must not overlap (diacritics or inline fractions)."""
    opt = replace(LAYOUT_PRESETS["airy"], **QUIET)
    cell_inlines = [Text("gpyqj"), LineBreak(), Math(r"\frac{a+b}{c+d}"), LineBreak(), Text("ČŠŽ")]
    table = Table([[TableCell(cell_inlines)]], ["l"], [None], [0, 0], [0, 0], {})
    setter = _setter(synthetic_bank, opt)
    dl = DocumentLayout(setter, opt, setter.rng)
    # Record how many strokes each cell line produces so we slice the actual rendered ink.
    line_counts: list[int] = []
    orig_line_box = dl._line_box

    def spy_line_box(*a, **kw):
        box = orig_line_box(*a, **kw)
        line_counts.append(len(box.strokes))
        return box

    dl._line_box = spy_line_box
    pages = dl.run(Document([table]))
    assert len(line_counts) == 3
    strokes = pages[0].strokes
    s0 = strokes[: line_counts[0]]
    s1 = strokes[line_counts[0] : line_counts[0] + line_counts[1]]
    s2 = strokes[line_counts[0] + line_counts[1] : sum(line_counts)]
    y0_bot = max(float(s[:, 1].max()) for s in s0)
    y1_top = min(float(s[:, 1].min()) for s in s1)
    y1_bot = max(float(s[:, 1].max()) for s in s1)
    y2_top = min(float(s[:, 1].min()) for s in s2)
    assert y1_top - y0_bot >= opt.clearance - 0.5
    assert y2_top - y1_bot >= opt.clearance - 0.5


def test_airy_unruled_table_rows_respect_min_line_rows(synthetic_bank):
    """Unruled table rows without ascenders stay at min_line_rows in airy."""
    opt = replace(LAYOUT_PRESETS["airy"], **QUIET)
    table = Table(
        [[TableCell([Text("ooo")])], [TableCell([Text("ooo")])], [TableCell([Text("ooo")])]],
        ["l"],
        [None],
        [0, 0],
        [0, 0, 0, 0],
        {},
    )
    setter = _setter(synthetic_bank, opt)
    pages = layout_document(Document([table]), setter)
    pts = _pts(pages[0].strokes)
    # 3 rows spaced by min_line_rows=2 pitches -> ink span > 4 * pitch.
    assert float(np.ptp(pts[:, 1])) > 4.0 * opt.pitch


def test_airy_table_bottom_rule_clears_descenders(synthetic_bank):
    """The bottom rule of an airy table stays clearly below descenders."""
    opt = replace(LAYOUT_PRESETS["airy"], **QUIET)
    table = Table([[TableCell([Text("izmjenjuje")])]], ["l"], [None], [1, 1], [1, 1], {})
    setter = _setter(synthetic_bank, opt)
    pages = layout_document(Document([table]), setter)
    hrules = [s for s in pages[0].strokes if np.ptp(s[:, 0]) > 40 and np.ptp(s[:, 1]) < 4]
    vrules = [s for s in pages[0].strokes if np.ptp(s[:, 1]) > 15 and np.ptp(s[:, 0]) < 4]
    rule_ids = {id(s) for s in hrules + vrules}
    text_strokes = [s for s in pages[0].strokes if id(s) not in rule_ids]
    bot_rule = max(hrules, key=lambda s: float(s[:, 1].mean()))
    text_bot = max(float(s[:, 1].max()) for s in text_strokes)
    assert float(bot_rule[:, 1].min()) - text_bot >= 3.5


def test_airy_block_figure_goes_below_preceding_short_line(synthetic_bank):
    """A centered figure block must sit strictly below a short preceding line, never beside it."""
    opt = replace(LAYOUT_PRESETS["airy"], **QUIET)
    # Full line followed by a very short last line on the left (x < figure_left), then a centered figure.
    para = Paragraph([Text("tekst " * 10), LineBreak(), Text("x.")])
    fig = Figure([], "rc_krug.pdf", 0.55)
    setter = _setter(synthetic_bank, opt)
    pages = layout_document(Document([para, fig]), setter)
    assert len(pages) == 1
    strokes = pages[0].strokes
    # The figure frame is a closed polyline spanning > 150 pt horizontally and > 50 pt vertically.
    fig_idx = next(i for i, s in enumerate(strokes) if np.ptp(s[:, 0]) > 150 and np.ptp(s[:, 1]) > 50)
    para_bot = max(float(s[:, 1].max()) for s in strokes[:fig_idx])
    fig_top = min(float(s[:, 1].min()) for s in strokes[fig_idx:])
    assert fig_top - para_bot >= opt.clearance - 0.5


def test_airy_block_after_table_keeps_extra_skip_gap(synthetic_bank):
    """A heading after a multi-row table in airy must keep its blank-row gap (not just clearance)."""
    opt = replace(LAYOUT_PRESETS["airy"], **QUIET)
    table = Table([[TableCell([Text(f"r{i}")])] for i in range(4)], ["l"], [None], [1, 1], [1] * 5, {})
    setter = _setter(synthetic_bank, opt)
    pages = layout_document(Document([table, Heading(3, [Text("Podnaslov")])]), setter)
    assert len(pages) == 1
    strokes = pages[0].strokes
    vrules = [i for i, s in enumerate(strokes) if np.ptp(s[:, 1]) > 30 and np.ptp(s[:, 0]) < 4]
    last_table_idx = max(vrules)
    tbl_bot = max(float(s[:, 1].max()) for s in strokes[: last_table_idx + 1])
    head_top = min(float(s[:, 1].min()) for s in strokes[last_table_idx + 1 :])
    # With extra_skip=1, the gap below the table bottom rule exceeds one grid pitch.
    assert head_top - tbl_bot > opt.pitch


def _footnote_rule_index(strokes, opt: LayoutOptions) -> int:
    """Index of the short horizontal footnote rule at the bottom of a page."""
    matches = [
        i
        for i, s in enumerate(strokes)
        if abs(float(s[0, 0]) - opt.text_left) < 1.5
        and 0.25 * opt.text_width < np.ptp(s[:, 0]) < 0.4 * opt.text_width
        and np.ptp(s[:, 1]) < 3.0
    ]
    assert len(matches) == 1
    return matches[0]


def test_airy_footnote_fraction_stays_below_footnote_rule(synthetic_bank):
    """A fraction in the first footnote must not intersect the footnote rule."""
    opt = replace(LAYOUT_PRESETS["airy"], **QUIET)
    para = Paragraph([Text("tekst"), Footnote(1, (Text("Uzimamo "), Math(r"\frac{1}{2}"), Text(" ovdje.")))])
    setter = _setter(synthetic_bank, opt)
    pages = layout_document(Document([para]), setter)
    assert len(pages) == 1
    ri = _footnote_rule_index(pages[0].strokes, opt)
    rule_bot = float(pages[0].strokes[ri][:, 1].max())
    note_top = min(float(s[:, 1].min()) for s in pages[0].strokes[ri + 1 :])
    assert note_top - rule_bot > STROKE_WIDTH + 1.0


def test_airy_multiline_footnote_with_fraction_does_not_overlap(synthetic_bank):
    """A fraction on a later line of a footnote must stay clear of the footnote line above it."""
    opt = replace(LAYOUT_PRESETS["airy"], **QUIET)
    note = Footnote(1, (Text("prvi redak"), LineBreak(), Text("drugi "), Math(r"\frac{a+b}{c+d}")))
    setter = _setter(synthetic_bank, opt)
    dl = DocumentLayout(setter, opt, setter.rng)
    nl = dl._note_lines((note,), opt.font_size)
    assert len(nl) == 2
    n0 = len(nl[0].strokes)
    # Re-run on a fresh layout so RNG is clean.
    setter2 = _setter(synthetic_bank, opt)
    pages = layout_document(Document([Paragraph([Text("tekst"), note])]), setter2)
    ri = _footnote_rule_index(pages[0].strokes, opt)
    line0 = pages[0].strokes[ri + 1 : ri + 1 + n0]
    line1 = pages[0].strokes[ri + 1 + n0 :]
    line0_bot = max(float(s[:, 1].max()) for s in line0)
    line1_top = min(float(s[:, 1].min()) for s in line1)
    assert line1_top - line0_bot > STROKE_WIDTH + 1.0


def test_airy_deep_body_line_with_footnote_does_not_cross_footnote_rule(synthetic_bank):
    """A line with a tall descent and an incoming footnote must break to the next page instead of crossing the rule."""
    opt = replace(LAYOUT_PRESETS["airy"], **QUIET)
    inlines = []
    for _ in range(14):
        inlines.extend([Text("redak"), LineBreak()])
    inlines.extend([Text("f "), Math(r"\frac{1}{\frac{a}{b} + \frac{c}{\frac{d}{e}}}"), Footnote(1, (Text("fusnota"),))])
    setter = _setter(synthetic_bank, opt)
    pages = layout_document(Document([Paragraph(inlines)]), setter)
    # On whichever page the footnote lands, every body stroke must stay strictly above the rule.
    for page in pages:
        rules = [
            i
            for i, s in enumerate(page.strokes)
            if abs(float(s[0, 0]) - opt.text_left) < 1.5
            and 0.25 * opt.text_width < np.ptp(s[:, 0]) < 0.4 * opt.text_width
            and np.ptp(s[:, 1]) < 3.0
        ]
        if rules:
            ri = rules[-1]
            body_bot = max(float(s[:, 1].max()) for s in page.strokes[:ri])
            rule_top = float(page.strokes[ri][:, 1].min())
            assert rule_top - body_bot > STROKE_WIDTH + 2.0


def test_airy_level1_heading_underline_clears_descenders(synthetic_bank):
    """The underline of a mixed-case level-1 heading must sit strictly below descender ink."""
    for opt in (replace(LAYOUT_PRESETS["airy"], **QUIET), LAYOUT_PRESETS["airy"]):
        setter = _setter(synthetic_bank, opt)
        pages = layout_document(Document([Heading(1, [Text("rješenja gpyqj")])]), setter)
        assert len(pages) == 1
        underline = pages[0].strokes[-1]
        letters = pages[0].strokes[:-1]
        letters_bot = max(float(s[:, 1].max()) for s in letters)
        underline_top = float(underline[:, 1].min())
        assert underline_top - letters_bot > STROKE_WIDTH + 0.5


def test_airy_level1_heading_does_not_become_an_orphan(synthetic_bank):
    """A level-1 heading near the bottom of an airy page moves to the next page with its body."""
    opt = replace(LAYOUT_PRESETS["airy"], **QUIET)
    blocks = (
        [Paragraph([Text("redak")]) for _ in range(9)]
        + [Heading(1, [Text("Dugački naslov prvog poglavlja")]), Paragraph([Text("sljedeći tekst")])]
    )
    setter = _setter(synthetic_bank, opt)
    pages = layout_document(Document(blocks), setter)
    assert len(pages) == 2
    # The heading underline must be on page 2 together with the following paragraph, never stranded on page 1.
    has_ul_p0 = any(np.ptp(s[:, 0]) > 50 and np.ptp(s[:, 1]) < 4 for s in pages[0].strokes)
    has_ul_p1 = any(np.ptp(s[:, 0]) > 50 and np.ptp(s[:, 1]) < 4 for s in pages[1].strokes)
    assert not has_ul_p0 and has_ul_p1


@pytest.mark.parametrize("slant", [30.0, -30.0])
def test_slanted_code_block_stays_inside_margins(synthetic_bank, slant):
    """A full-width code block at extreme positive or negative slant stays inside [code_left, text_right]."""
    opt = replace(LAYOUT_PRESETS["airy"], slant=slant, **QUIET)
    code_left = opt.text_left + opt.pitch
    setter = _setter(synthetic_bank, opt)
    pages = layout_document(Document([CodeBlock(["Lg" * 26, "  " + "Lg" * 24])]), setter)
    assert len(pages) == 1
    pts = _pts(pages[0].strokes)
    assert pts[:, 0].min() >= code_left - 0.5
    assert pts[:, 0].max() <= opt.text_right + 0.5


@pytest.mark.parametrize("slant", [30.0, -30.0])
def test_monospace_box_width_and_left_edge_reflect_shear(synthetic_bank, slant):
    """InkSetter.monospace accounts for horizontal shear overhang in both box bounds and ink."""
    opt = replace(LAYOUT_PRESETS["airy"], slant=slant, **QUIET)
    box = _setter(synthetic_bank, opt).monospace("LgLg", 15.0, 9.0)
    pts = _pts(box.strokes)
    assert pts[:, 0].min() >= -1e-2
    assert pts[:, 0].max() <= box.width + 1e-2


def test_negative_slant_prefers_left_leaning_variants():
    """Negative prefer_slant chooses left-leaning variants and never straightens a stronger left lean."""
    bank = _leaning_bank([-0.35, -0.32, -0.30, 0.0, 0.03, 0.30, 0.32, 0.35])
    writer = GlyphWriter(bank, style_seed=0, pool_size=2)
    writer.target_slant = 0.06
    writer.prefer_slant(-0.3)
    assert writer.effective_slant == pytest.approx(-0.3)
    assert all(v.slant < -0.2 for v in writer.pool("h"))
    # Never straighten a hand that already leans further left.
    writer.target_slant = -0.4
    writer.prefer_slant(-0.15)
    assert writer.effective_slant == pytest.approx(-0.4)


def test_airy_table_caption_above_stays_with_table_across_page_break(synthetic_bank):
    """A table caption placed above the table must not be stranded alone at the bottom of a page."""
    opt = replace(LAYOUT_PRESETS["airy"], **QUIET)
    table = Table(
        [[TableCell([Text(f"r{i}")])] for i in range(4)],
        ["l"],
        [None],
        [1, 1],
        [1] * 5,
        {},
        caption=[Text("Tablica 1: Opis")],
        caption_above=True,
    )
    blocks = [Paragraph([Text("redak")]) for _ in range(9)] + [table]
    setter = _setter(synthetic_bank, opt)
    pages = layout_document(Document(blocks), setter)
    assert len(pages) == 2
    # Table is on page 2, and the caption strokes appear above its top horizontal rule on page 2.
    h1 = [s for s in pages[1].strokes if np.ptp(s[:, 0]) > 20 and np.ptp(s[:, 1]) < 4]
    assert h1
    top_rule = min(float(s[:, 1].min()) for s in h1)
    caption_on_p1 = [s for s in pages[1].strokes if float(s[:, 1].max()) < top_rule - 2.0]
    assert len(caption_on_p1) > 5


def test_render_document_does_not_mutate_passed_writer_slant():
    """render_document uses the layout's slant preference during layout and restores writer.min_slant afterward."""
    bank = _leaning_bank([-0.35, -0.32, -0.30, 0.0, 0.03, 0.30, 0.32, 0.35])
    writer = GlyphWriter(bank, style_seed=0, pool_size=2, jitter=Jitter.none())
    writer.target_slant = 0.0
    seen: list[float | None] = []
    orig_pool = writer.pool

    def spy_pool(label: str):
        if label == "h":
            seen.append(writer.min_slant)
        return orig_pool(label)

    writer.pool = spy_pool  # type: ignore[method-assign]
    render_document(parse("h", "markdown"), writer=writer, options=layout_preset("airy"))
    assert seen and seen[0] == pytest.approx(math.tan(math.radians(8.5)))
    assert writer.min_slant is None
    # Negative slant also selects left-leaning variants and restores a pre-existing preference.
    writer.prefer_slant(0.2)
    seen.clear()
    render_document(parse("h", "markdown"), writer=writer, options=layout_preset("airy", slant=-15.0))
    assert seen and seen[0] == pytest.approx(math.tan(math.radians(-15.0)))
    assert writer.min_slant == pytest.approx(0.2)


def test_note_before_page_break_gets_following_content_page(synthetic_bank):
    """A Note block placed before a page break reports the page of the content that follows it (b4f982c)."""
    opt = replace(LAYOUT_PRESETS["airy"], **QUIET)
    issue_mid = Issue("unknown", r"\foo", "unknown command before break")
    issue_end = Issue("unknown", r"\bar", "trailing issue")
    doc = Document([
        Paragraph([Text("prva stranica")]),
        Note(issue_mid),
        PageBreak(),
        Paragraph([Text("druga stranica")]),
        Note(issue_end),
    ])
    res = render_document(doc, seed=0, bank=synthetic_bank, options=opt, jitter=Jitter.none())
    assert len(res.pages) == 2
    assert [(i.source, i.page) for i in res.issues] == [(r"\foo", 2), (r"\bar", 2)]


def test_display_formula_stays_unsheared_through_render_document(synthetic_bank):
    """render_document keeps display formulas upright even when the layout slants text."""
    doc = Document([DisplayMath(r"\frac{x}{y} + l")])
    opt0 = replace(LAYOUT_PRESETS["airy"], slant=0.0, **QUIET)
    opt10 = replace(LAYOUT_PRESETS["airy"], slant=10.0, **QUIET)
    r0 = render_document(doc, seed=0, bank=synthetic_bank, options=opt0, jitter=Jitter.none())
    r10 = render_document(doc, seed=0, bank=synthetic_bank, options=opt10, jitter=Jitter.none())
    assert np.array_equal(_pts(r0.pages[0].strokes), _pts(r10.pages[0].strokes))


def test_style_writer_with_slant_keeps_personal_pool_and_leans_generic_fallback():
    """StyleWriter preserves the author's own variants while preferring slanted generic fallbacks."""
    from deepcursive.styles import StyleWriter, merge_banks

    personal = SymbolBank({"o": _leaning_bank([0.0]).variants("o")}, name="me")
    generic = _leaning_bank([-0.30, 0.0, 0.02, 0.30, 0.32, 0.35])
    merged, origin = merge_banks(personal, generic)
    sw = StyleWriter(merged, origin, "me", style_seed=0, jitter=Jitter.none())
    sw.target_slant = 0.0
    seen_pools: dict[str, list[float]] = {}
    orig_pool = sw.pool

    def spy_pool(label: str):
        pool = orig_pool(label)
        seen_pools[label] = [v.slant for v in pool]
        return pool

    sw.pool = spy_pool  # type: ignore[method-assign]
    opt_upright = replace(LAYOUT_PRESETS["airy"], slant=0.0, **QUIET)
    opt_slanted = replace(LAYOUT_PRESETS["airy"], slant=20.0, **QUIET)
    r0 = render_document(parse("oh", "markdown"), writer=sw, options=opt_upright)
    r20 = render_document(parse("oh", "markdown"), writer=sw, options=opt_slanted)
    assert all(s > 0.2 for s in seen_pools["h"])  # generic fallback chose right-leaning variants
    assert len(seen_pools["o"]) == 1  # personal symbol kept its personal pool
    assert not np.array_equal(_pts(r0.pages[0].strokes), _pts(r20.pages[0].strokes))


@pytest.mark.parametrize("slant", [8.5, 30.0, -30.0])
def test_rmdoc_export_with_slant_roundtrips_inside_canvas(synthetic_bank, slant):
    """Slanted airy pages export cleanly to .rmdoc and stay inside the reMarkable canvas."""
    pytest.importorskip("rmscene")
    opt = replace(LAYOUT_PRESETS["airy"], slant=slant, **QUIET)
    doc = Document([
        Heading(1, [Text("Naslov gpyqj")]),
        Paragraph([Text("Tekst s formulom "), Math(r"\frac{x}{y}"), Text(" i čćšžđ.")]),
        CodeBlock(["Lg" * 20]),
    ])
    res = render_document(doc, seed=0, bank=synthetic_bank, options=opt, jitter=Jitter.none())
    archive = rm.render_rmdoc(res.pages, name="slanted")
    with zipfile.ZipFile(io.BytesIO(archive)) as zf:
        content_name = [n for n in zf.namelist() if n.endswith(".content")][0]
        doc_id = content_name.removesuffix(".content")
        pages_meta = json.loads(zf.read(content_name))["cPages"]["pages"]
        assert len(pages_meta) == len(res.pages)
        for page, pmeta in zip(res.pages, pages_meta, strict=True):
            back = rm.read_rm_page(zf.read(f"{doc_id}/{pmeta['id']}.rm"))
            non_empty = [s for s in page.strokes if len(s) > 0]
            assert len(back) == len(non_empty)
            for orig, got in zip(non_empty, back, strict=True):
                assert float(np.max(np.abs(got - orig))) < 0.05
            rm_pts = rm.pt_to_rm(np.concatenate(back, axis=0))
            assert float(rm_pts[:, 0].min()) >= -702.0
            assert float(rm_pts[:, 0].max()) <= 702.0
            assert float(rm_pts[:, 1].min()) >= 0.0
            assert float(rm_pts[:, 1].max()) <= 1872.0
