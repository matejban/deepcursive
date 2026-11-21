"""Personal style loop on a simulated person and a simulated reMarkable export:
template -> fill -> export -> build-style -> render with the style."""

from __future__ import annotations

import hashlib
import json
import re
import zlib
from pathlib import Path

import numpy as np
import pytest
import rm_sim

from deepcursive import render as render_mod
from deepcursive import styles
from deepcursive.glyphs import Jitter
from deepcursive.ink import Ink
from deepcursive.remarkable import read_pdf
from deepcursive.layout import layout_preset
from deepcursive.render import parse, render_document
from deepcursive.styles import (
    StyleError,
    StyleWriter,
    assign_strokes,
    build_style,
    list_styles,
    load_style,
    merge_banks,
)
from deepcursive.symbols import SymbolBank, normalize_ink, resample
from deepcursive.template import (
    SERIF,
    VERSION_BIT,
    TemplateError,
    build_template,
    template_pdf,
    template_symbols,
)

# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------


def _cloud(strokes) -> np.ndarray:
    pts = [resample(np.asarray(s, dtype=np.float64), 0.01) for s in strokes]
    return np.concatenate(pts, axis=0)


def ink_distance(a, b) -> float:
    """Symmetric mean nearest-point distance of two normalized inks."""
    pa, pb = _cloud(a), _cloud(b)
    d = np.hypot(*(pa[:, None, :] - pb[None, :, :]).transpose(2, 0, 1))
    return float(0.5 * (d.min(axis=1).mean() + d.min(axis=0).mean()))


def normalized(strokes, label="?"):
    return normalize_ink(Ink([np.asarray(s, dtype=np.float32) for s in strokes]), label)


@pytest.fixture
def data_tmp(tmp_path, monkeypatch):
    """Style packs go to a temporary data directory (no generic bank there)."""
    monkeypatch.setenv("DEEPCURSIVE_DATA", str(tmp_path / "data"))
    return tmp_path / "data"


@pytest.fixture(scope="module")
def full():
    """The full template, filled in by a person who writes like DejaVu Serif."""
    tpl = build_template()
    pdf = template_pdf(tpl)
    person = rm_sim.outline_bank(tpl.symbols, SERIF)
    filled = rm_sim.fill_template(tpl, person, seed=3, empty=0.04, skip_labels=("q",))
    export = rm_sim.export_pdf(tpl, pdf, filled, display=(0.97, 6.0, 8.0))
    return tpl, pdf, person, filled, export


@pytest.fixture(scope="module")
def small():
    tpl = build_template(template_symbols()[:20])  # two pages
    return tpl, template_pdf(tpl), rm_sim.outline_bank(tpl.symbols, SERIF)


# --------------------------------------------------------------------------
# end to end
# --------------------------------------------------------------------------


def test_build_style_recovers_every_drawn_symbol(full, data_tmp):
    tpl, _, _, filled, export = full
    bank, rep = build_style(export, tpl, "me")
    assert (data_tmp / "styles" / "me" / "bank.npz").is_file()
    # Report counts match the ground truth.
    assert rep.cells_filled == len(filled.cells)
    assert len(rep.empty_cells) == len(tpl.cells) - len(filled.cells)
    assert set(rep.empty_cells) == {c.key for c in tpl.cells} - set(filled.cells)
    assert rep.missing_pages == [] and rep.unregistered_pages == []
    assert rep.suspicious == [] and rep.stray_strokes == []
    drawn_labels = {filled.labels[k] for k in filled.cells}
    plain = {s.label for s in tpl.symbols if not s.optional}
    assert rep.symbols_found == len(plain & drawn_labels)
    assert rep.missing_symbols == ["q"]
    assert sum(rep.variants.values()) == len(filled.cells)
    habit_cells = [c for c in tpl.cells if c.habit and c.key in filled.cells]
    assert sum(rep.habits.values()) == len(habit_cells)
    # Every variant is the ink drawn into its cell (same geometry after the
    # same normalization), even though the export was scaled and offset.
    by_source = {v.source.split(":")[0]: v for lab in bank.labels() for v in bank.variants(lab)}
    worst = 0.0
    for key, strokes in filled.cells.items():
        got = by_source[key]
        want = normalized(strokes)
        assert got.label == filled.labels[key]
        assert len(got.strokes) == len(want.strokes)
        assert got.width == pytest.approx(want.width, abs=0.01)
        assert got.height == pytest.approx(want.height, abs=0.01)
        worst = max(worst, ink_distance(got.strokes, want.strokes))
    assert worst < 0.01
    # The pack has the format of the generic bank, plus the report.
    meta = json.loads((data_tmp / "styles" / "me" / "meta.json").read_text())
    assert meta["kind"] == "personal" and meta["template_id"] == tpl.id
    loaded = SymbolBank.load(data_tmp / "styles" / "me" / "bank.npz")
    assert loaded.labels() == bank.labels() and len(loaded) == len(bank)
    report = json.loads((data_tmp / "styles" / "me" / "report.json").read_text())
    assert report["cells_filled"] == rep.cells_filled
    variants = json.loads((data_tmp / "styles" / "me" / "variants.json").read_text())
    # x sits on the baseline (the median over its variants: the simulated
    # hand puts each one up to a point above or below it).
    xs = [v["baseline"] for v in variants if v["label"] == "x"]
    assert len(xs) >= 6
    assert float(np.median(xs)) == pytest.approx(1.0, abs=0.12)


def test_render_style_without_generic_bank(full, data_tmp):
    tpl, _, _, _, export = full
    build_style(export, tpl, "solo")
    warnings = []
    writer = load_style("solo", warn=warnings.append)
    assert warnings and "generic bank unavailable" in warnings[0]
    result = render_document(parse("a q ž", "markdown"), writer=writer)
    assert result.coverage.how[ord("a")] == ("dataset", "a")
    assert result.coverage.how[ord("q")][0] == "outline"  # nothing to fall back to


# --------------------------------------------------------------------------
# robustness
# --------------------------------------------------------------------------


def test_empty_cells_crossing_ink_and_stray_strokes(small, tmp_path):
    tpl, pdf, person = small
    filled = rm_sim.fill_template(tpl, person, seed=5, empty=0.15, crossing=3, stray=2)
    export = rm_sim.export_pdf(tpl, pdf, filled, display=(1.02, -3.0, -5.0))
    bank, rep = build_style(export, tpl, "x", out_dir=tmp_path / "x")
    assert len(rep.stray_strokes) == 2
    assert set(rep.empty_cells) <= {c.key for c in tpl.cells} - set(filled.cells) | _neighbours(filled.crossing)
    flagged = {s["cell"]: s["reasons"] for s in rep.suspicious}
    assert filled.crossing, "the simulation drew across borders"
    for key in filled.crossing:
        assert any("border" in r for r in flagged[key]), (key, flagged.get(key))
    # A crossing symbol still belongs to its own cell (most of its length).
    by_source = {v.source.split(":")[0]: v for lab in bank.labels() for v in bank.variants(lab)}
    for key in filled.crossing:
        assert by_source[key].label == filled.labels[key]


def _streams(pdf: bytes) -> list[bytes]:
    """Every content stream of a simulated export, decompressed if needed."""
    out = []
    for raw in re.findall(rb"stream\r?\n(.*?)\r?\nendstream", pdf, re.S):
        try:
            out.append(zlib.decompress(raw))
        except zlib.error:
            out.append(raw)
    return out


def _neighbours(keys):
    out = set()
    for k in keys:
        p, rest = k[1:].split("r")
        r, c = rest.split("c")
        for dc in (-1, 1):
            out.add(f"p{p}r{r}c{int(c) + dc}")
    return out


def test_assignment_by_most_length():
    from deepcursive.template import Cell

    a = Cell(0, 0, 0, "a", "a", 0, 0, 10, 10, 8, 4)
    b = Cell(0, 0, 1, "b", "b", 10, 0, 20, 10, 8, 4)
    strokes = [np.array([[2.0, 5], [12, 5]]),  # 8 in a, 2 in b
               np.array([[8.0, 5], [19, 5]]),  # 2 in a, 9 in b
               np.array([[30.0, 5], [40, 5]]),  # outside
               np.array([[5.0, 5]])]  # a dot
    per_cell, stray = assign_strokes(strokes, [a, b])
    assert per_cell == {0: [0, 3], 1: [1]}
    assert stray == [2]


def test_missing_and_reordered_pages(small, tmp_path):
    tpl, pdf, person = small
    filled = rm_sim.fill_template(tpl, person, seed=6, empty=0.0)
    export = rm_sim.export_pdf(tpl, pdf, filled, drop_pages=(0,))
    bank, rep = build_style(export, tpl, "x", out_dir=tmp_path / "a")
    assert rep.missing_pages == [1]
    page2 = {c.label for c in tpl.cells_on(1)}
    assert set(bank.labels()) == page2
    assert not any(k.startswith("p1") for k in rep.empty_cells)  # missing, not empty
    # Pages in reverse order are recognised by their marks.
    export = rm_sim.export_pdf(tpl, pdf, filled, reverse=True)
    bank, rep = build_style(export, tpl, "x", out_dir=tmp_path / "b")
    by_source = {v.source: v.label for lab in bank.labels() for v in bank.variants(lab)}
    for key, label in filled.labels.items():
        assert by_source[key] == label


def test_export_without_marks_falls_back_to_page_order(small, tmp_path):
    tpl, pdf, person = small
    filled = rm_sim.fill_template(tpl, person, seed=8, empty=0.0)
    export = rm_sim.export_pdf(tpl, pdf, filled, display=(1.0, 0.0, 0.0), marks=False)
    assert not any(f.is_rectangle() for p in read_pdf(export) for f in p.fills)
    bank, rep = build_style(export, tpl, "x", out_dir=tmp_path / "x")
    assert rep.unregistered_pages == [1, 2]
    assert any("no registration marks" in w for w in rep.warnings)
    assert rep.cells_filled == len(filled.cells)


def test_too_many_strokes_are_left_out(small, tmp_path):
    tpl, pdf, person = small
    filled = rm_sim.fill_template(tpl, person, seed=9, empty=0.0)
    key = next(k for k in filled.cells if filled.labels[k] == "a")
    cell = next(c for c in tpl.cells if c.key == key)
    # Scribbles over one cell (e.g. a crossed-out attempt).
    extra = [np.array([[cell.x0 + 5 + i, cell.y0 + 8], [cell.x0 + 9 + i, cell.y0 + 30]]) for i in range(0, 30, 3)]
    filled.order.extend((cell.page, s, False) for s in extra)
    export = rm_sim.export_pdf(tpl, pdf, filled)
    bank, rep = build_style(export, tpl, "x", out_dir=tmp_path / "x")
    sus = next(s for s in rep.suspicious if s["cell"] == key)
    assert any("far too many strokes" in r for r in sus["reasons"]) and sus["excluded"]
    assert key not in {v.source for v in bank.variants("a")}
    bank, rep = build_style(export, tpl, "x", out_dir=tmp_path / "x", overwrite=True, keep_suspicious=True)
    assert key in {v.source for v in bank.variants("a")}


def test_no_ink_and_bad_names(small, tmp_path):
    tpl, pdf, _ = small
    export = rm_sim.export_pdf(tpl, pdf, rm_sim.Filled())
    with pytest.raises(StyleError, match="no handwriting"):
        build_style(export, tpl, "x", out_dir=tmp_path / "x")
    for bad in ("generic", "../up", "", "a b"):
        with pytest.raises(StyleError):
            build_style(export, tpl, bad, out_dir=tmp_path / "y")


def test_list_and_merge(data_tmp, synthetic_bank):
    assert list_styles() == []
    personal = SymbolBank({"a": synthetic_bank.variants("b")}, name="me")
    merged, origin = merge_banks(personal, synthetic_bank)
    assert merged.variants("a") == synthetic_bank.variants("b")
    assert origin["a"] == "me" and origin["b"] == "synthetic"
    with pytest.raises(StyleError, match="not found"):
        load_style("nobody")
    assert load_style("generic") is None


def test_render_document_accepts_a_writer(synthetic_bank, monkeypatch):
    # The default path is unchanged: no writer -> default bank.
    monkeypatch.setattr(render_mod, "default_bank", lambda: synthetic_bank)
    a = render_document(parse("ab", "markdown"), seed=2).pdf
    from deepcursive.glyphs import GlyphWriter

    b = render_document(parse("ab", "markdown"), seed=2, writer=GlyphWriter(synthetic_bank, style_seed=2)).pdf
    assert a == b


@pytest.mark.data
def test_mathwriting_person_end_to_end(tmp_path):
    """A person whose symbols are real MathWriting inks (multi-stroke, dots)."""
    from deepcursive.symbols import default_bank

    generic = default_bank()
    tpl = build_template()
    pdf = template_pdf(tpl)
    filled = rm_sim.fill_template(tpl, generic, seed=11, empty=0.03)
    export = rm_sim.export_pdf(tpl, pdf, filled)
    bank, rep = build_style(export, tpl, "mw", out_dir=tmp_path / "mw")
    assert rep.cells_filled == len(filled.cells)
    assert rep.stray_strokes == []
    by_source = {v.source.split(":")[0]: v for lab in bank.labels() for v in bank.variants(lab)}
    excluded = {s["cell"] for s in rep.suspicious if s["excluded"]}
    assert len(by_source) == len(filled.cells) - len(excluded)
    assert len(excluded) <= 0.01 * len(filled.cells)
    for key, strokes in filled.cells.items():
        if key in excluded:
            continue
        want = normalized(strokes)
        got = by_source[key]
        assert len(got.strokes) == len(want.strokes)
        assert ink_distance(got.strokes, want.strokes) < 0.01, key
    merged, origin = merge_banks(bank, generic)
    writer = StyleWriter(merged, origin, "mw", jitter=Jitter.none())
    result = render_document(parse("x $\\alpha + \\beta$", "markdown"), writer=writer)
    for ch in "xα+β":
        kind, label = result.coverage.how[ord(ch)]
        assert kind == "dataset" and origin[label] == "mw", ch


def test_render_with_style_uses_the_persons_symbols(full, data_tmp, synthetic_bank, monkeypatch):
    tpl, _, person, _, export = full
    build_style(export, tpl, "me")
    monkeypatch.setattr(styles, "default_bank", lambda: synthetic_bank)
    writer = load_style("me", seed=1, jitter=Jitter.none())
    assert isinstance(writer, StyleWriter)
    personal = SymbolBank.load(data_tmp / "styles" / "me" / "bank.npz")
    for text, label in (("a", "a"), ("g", "g"), ("č", "č"), ("$\\Sigma$", r"\Sigma"), ("$\\sum x$", r"\sum")):
        doc = parse(text, "markdown")
        # Upright, so that the ink can be compared with the person's symbols.
        result = render_document(doc, writer=StyleWriter(writer.bank, writer.origin, "me", jitter=Jitter.none()),
                                 options=layout_preset(slant=0))
        (page,) = read_pdf(result.pdf)
        strokes = [s.points for s in page.strokes]
        if label == r"\sum":  # keep the big operator, drop the x after it
            xs = [s[:, 0].min() for s in strokes]
            strokes = [s for s, x in zip(strokes, xs) if x < min(xs) + 3]
        got = normalized(strokes)
        mine = min(ink_distance(got.strokes, v.strokes) for v in personal.variants(label))
        assert mine < 0.02, (label, mine)
        if label in synthetic_bank:
            generic = min(ink_distance(got.strokes, v.strokes) for v in synthetic_bank.variants(label))
            assert generic > 2 * mine, (label, mine, generic)
    # A symbol the person did not write comes from the generic bank.
    result = render_document(parse("q", "markdown"), writer=load_style("me"))
    assert result.coverage.how[ord("q")] == ("dataset", "q")
    assert writer.origin_of("q") == "synthetic" and writer.origin_of("a") == "me"
    report = styles.origin_report(writer, render_document(parse("aq č $\\int$", "markdown"), writer=writer).coverage)
    assert "from style 'me'" in report and "from 'synthetic'" in report


def test_wrong_template(small, tmp_path):
    tpl, pdf, person = small
    filled = rm_sim.fill_template(tpl, person, seed=7)
    export = rm_sim.export_pdf(tpl, pdf, filled)
    other = build_template(template_symbols()[1:21])
    assert other.id != tpl.id
    with pytest.raises(TemplateError, match="another template"):
        build_style(export, other, "x", out_dir=tmp_path / "x")


def test_export_that_restores_the_ctm_before_stroking(small, tmp_path):
    """``q <cm> <path> Q <w> S``: the path keeps the CTM it was built under."""
    tpl, pdf, person = small
    filled = rm_sim.fill_template(tpl, person, seed=12, empty=0.0)
    export = rm_sim.export_pdf(tpl, pdf, filled, pen="restore")
    assert any(b"Q 1.270 w S" in s for s in _streams(export))
    bank, rep = build_style(export, tpl, "x", out_dir=tmp_path / "x")
    assert rep.cells_filled == len(filled.cells) and rep.stray_strokes == [] and rep.suspicious == []
    by_source = {v.source: v for lab in bank.labels() for v in bank.variants(lab)}
    for key, strokes in filled.cells.items():
        assert ink_distance(by_source[key].strokes, normalized(strokes).strokes) < 0.01, key


# --------------------------------------------------------------------------
# registration
# --------------------------------------------------------------------------


def _assert_recovered(bank, filled, tol=0.01):
    by_source = {v.source.split(":")[0]: v for lab in bank.labels() for v in bank.variants(lab)}
    assert set(by_source) == set(filled.cells)
    for key, strokes in filled.cells.items():
        assert by_source[key].label == filled.labels[key]
        assert ink_distance(by_source[key].strokes, normalized(strokes).strokes) < tol, key


def test_white_page_background_does_not_hide_the_marks(small, tmp_path):
    tpl, pdf, person = small
    filled = rm_sim.fill_template(tpl, person, seed=13, empty=0.0)
    export = rm_sim.export_pdf(tpl, pdf, filled, background=True)
    page = read_pdf(export)[0]
    assert page.fills[0].bbox() == pytest.approx((0, 0, 445, 1872 * rm_sim.RM_SCALE), abs=0.01) and page.fills[0].color == (1,)
    reg = styles.register_page(page, tpl)
    assert reg is not None and reg.registered and reg.marks_found >= 4 + 13
    bank, rep = build_style(export, tpl, "x", out_dir=tmp_path / "x")
    assert rep.unregistered_pages == [] and rep.warnings == []
    _assert_recovered(bank, filled)


@pytest.mark.parametrize("corner", [0, 1, 2, 3])
def test_a_missing_corner_mark_is_not_replaced_by_a_smaller_mark(small, tmp_path, corner):
    tpl, pdf, person = small
    filled = rm_sim.fill_template(tpl, person, seed=14, empty=0.0)
    export = rm_sim.export_pdf(tpl, pdf, filled, drop_corner=corner, display=(0.95, 9.0, 4.0))
    for page in read_pdf(export):
        reg = styles.register_page(page, tpl)
        # Three corners still fix the map; it is exact (no mark taken for another).
        assert reg is not None and reg.residual < 0.01, reg
    bank, rep = build_style(export, tpl, "x", out_dir=tmp_path / "x")
    _assert_recovered(bank, filled)


@pytest.mark.parametrize("rotate,page_rotate", [
    (90, 0), (180, 0), (270, 0),  # content turned, no /Rotate: the page shows it turned
    (90, 90), (180, 180), (270, 270),  # /Rotate undoes it: upright
    (0, 90), (0, 270),  # upright content, the page turned by /Rotate
])
def test_rotated_content_with_and_without_rotate(small, tmp_path, rotate, page_rotate):
    tpl, pdf, person = small
    filled = rm_sim.fill_template(tpl, person, seed=15, empty=0.0)
    export = rm_sim.export_pdf(tpl, pdf, filled, rotate=rotate, page_rotate=page_rotate,
                               display=(0.96, 5.0, 7.0))
    pages = read_pdf(export)
    for page in pages:
        reg = styles.register_page(page, tpl)
        assert reg is not None, (rotate, page_rotate)
        assert reg.rotation == (page_rotate - rotate) % 360
        assert reg.residual < 0.01
    bank, rep = build_style(export, tpl, "x", out_dir=tmp_path / "x")
    assert rep.unregistered_pages == [] and rep.stray_strokes == []
    _assert_recovered(bank, filled)


def test_page_code_detects_and_repairs_a_missing_bit(small, tmp_path):
    """One missing code mark must not move the page to another template page."""
    tpl, pdf, person = small
    filled = rm_sim.fill_template(tpl, person, seed=16, empty=0.0)
    on = {m.index for m in tpl.marks_on(1, "bit")} & {m.index for m in tpl.marks_on(0, "bit")}
    page_bit = min(i for i in range(6) if tpl.page_code(1)[i])  # page 2 has bit 0 set
    for drop in (page_bit, max(b for b in on if b < VERSION_BIT)):  # a page bit, a check or id bit
        export = rm_sim.export_pdf(tpl, pdf, filled, drop_bits=(drop,))
        regs = [styles.register_page(p, tpl) for p in read_pdf(export)]
        assert [r.template_page for r in regs] == [0, 1], drop
        bank, rep = build_style(export, tpl, "x", out_dir=tmp_path / f"x{drop}")
        _assert_recovered(bank, filled)
        assert any("code" in w and "repaired" in w for w in rep.warnings), rep.warnings


def test_filled_template_of_an_older_version_is_refused(small, tmp_path):
    """A page printed from a version 1 template (16-bit code without check)."""
    import dataclasses

    from deepcursive.template import Mark

    tpl, _, person = small
    g = tpl.geometry
    marks = [m for m in tpl.marks if m.kind != "bit"]
    for page in range(tpl.num_pages):
        value = (page & 0x3F) | (tpl.id_bits << 6)  # the version 1 page code
        for bit in range(16):
            if value >> bit & 1:
                x = g.code_left + bit * g.code_pitch
                marks.append(Mark(page, "bit", x, g.code_top, x + g.code_mark, g.code_top + g.code_mark, bit))
    old = dataclasses.replace(tpl, marks=marks, version=1)
    filled = rm_sim.fill_template(tpl, person, seed=17, empty=0.0)
    export = rm_sim.export_pdf(old, template_pdf(old), filled)
    with pytest.raises(TemplateError, match="older template version"):
        build_style(export, tpl, "x", out_dir=tmp_path / "x")


def test_low_min_width_never_takes_the_template_lines(small, tmp_path):
    tpl, pdf, person = small
    filled = rm_sim.fill_template(tpl, person, seed=18, empty=0.0)
    for scale in (1.0, 0.9):
        export = rm_sim.export_pdf(tpl, pdf, filled, display=(scale, 4.0, 4.0))
        bank, rep = build_style(export, tpl, "x", out_dir=tmp_path / f"x{scale}", min_width=0.25)
        assert rep.stray_strokes == [] and rep.suspicious == [], rep.summary()
        _assert_recovered(bank, filled)


def test_highlighter_and_white_pen_are_not_handwriting(small, tmp_path):
    tpl, pdf, person = small
    filled = rm_sim.fill_template(tpl, person, seed=19, empty=0.0)
    export = rm_sim.export_pdf(tpl, pdf, filled, other_pens=True)
    wide = [s for p in read_pdf(export) for s in p.strokes if s.width >= 1.0]
    assert len(wide) == sum(len(st) for st in filled.cells.values()) + 2 * tpl.num_pages
    bank, rep = build_style(export, tpl, "x", out_dir=tmp_path / "x")
    assert rep.stray_strokes == [] and rep.suspicious == []
    _assert_recovered(bank, filled)


# --------------------------------------------------------------------------
# assignment at the borders, habits
# --------------------------------------------------------------------------


def test_a_stroke_grazing_a_cell_is_stray():
    from deepcursive.template import Cell

    a = Cell(0, 0, 0, "a", "a", 0, 0, 10, 10, 8, 4)
    strokes = [np.array([[9.0, 5], [30, 5]]),  # 1 of 21 inside: stray
               np.array([[4.0, 5], [14, 5]]),  # 6 of 10 inside: the cell's
               np.array([[2.0, 5], [8, 5]])]
    per_cell, stray = assign_strokes(strokes, [a])
    assert per_cell == {0: [1, 2]} and stray == [0]


@pytest.mark.parametrize("seed", [21, 22, 23])
def test_grazing_strokes_and_dots_above(small, tmp_path, seed):
    tpl, pdf, person = small
    filled = rm_sim.fill_template(tpl, person, seed=seed, empty=0.1, stray=2, grazing=3, high_marks=4)
    assert len(filled.high_marks) == 4 and len(filled.stray) == 5
    export = rm_sim.export_pdf(tpl, pdf, filled, display=(1.02, -3.0, -5.0))
    bank, rep = build_style(export, tpl, "x", out_dir=tmp_path / "x")
    assert len(rep.stray_strokes) == 5
    # Every cell has exactly the ink written for it: grazing scribbles stay
    # out, a dot or accent in the row above goes with its letter.
    assert set(rep.empty_cells) == {c.key for c in tpl.cells} - set(filled.cells)
    _assert_recovered(bank, filled)
    flagged = {s["cell"] for s in rep.suspicious}
    assert filled.high_marks <= flagged  # still worth a look


def test_habit_variants_stay_in_the_pool(full, data_tmp):
    tpl, _, person, filled, export = full
    assert "0:slashed-zero" in person
    bank, rep = build_style(export, tpl, "me")
    slashed = [v for v in bank.variants("0") if v.source.endswith(":slashed-zero")]
    assert len(slashed) == rep.habits["slashed-zero"] >= 6
    writer = load_style("me", jitter=Jitter.none())
    pool = writer.pool("0")
    assert any(v.source.endswith(":slashed-zero") for v in pool)
    assert any(":" not in v.source for v in pool)
    # Roughly in proportion to how often each way was written.
    share = sum(v.source.endswith(":slashed-zero") for v in pool) / len(pool)
    assert 0.1 <= share <= 0.6


def test_accents_of_croatian_letters_written_high(tmp_path):
    rows = [s for s in template_symbols() if s.group == "croatian"]
    tpl = build_template(rows)
    person = rm_sim.outline_bank(tpl.symbols, SERIF)
    filled = rm_sim.fill_template(tpl, person, seed=24, empty=0.0, high_marks=40)
    assert {k.split("c")[0] for k in filled.high_marks} >= {"p1r2", "p1r3", "p1r7", "p1r8"}  # ć, š, Ć, Š
    export = rm_sim.export_pdf(tpl, template_pdf(tpl), filled)
    bank, rep = build_style(export, tpl, "x", out_dir=tmp_path / "x")
    assert rep.stray_strokes == [] and rep.empty_cells == []
    _assert_recovered(bank, filled)


def test_export_with_19_byte_xref_rows(small, tmp_path, monkeypatch):
    from deepcursive import remarkable

    tpl, pdf, person = small
    filled = rm_sim.fill_template(tpl, person, seed=25, empty=0.0)
    export = rm_sim.export_pdf(tpl, pdf, filled, xref_eol=b"\n", pen="restore", background=True)
    monkeypatch.setattr(remarkable.PdfDocument, "_scan_objects",
                        lambda self: pytest.fail("xref table not read"))
    bank, rep = build_style(export, tpl, "x", out_dir=tmp_path / "x")
    _assert_recovered(bank, filled)


def test_single_stroke_short_symbols_stay_in_their_cell():
    tpl = build_template()
    cells_p4 = tpl.cells_on(3)  # page 4: row 7 is ',', row 8 is '+'
    assert cells_p4[48].label == "," and cells_p4[56].label == "+"
    # Repro 1: comma reaching baseline + 6.2 pt (still well inside its own cell) above '+'
    comma = np.array([[90.0, 310.0], [89.0, 316.2]])
    plus = np.array([[85.0, 346.0], [95.0, 346.0]])
    per_cell, stray = assign_strokes([comma, plus], cells_p4)
    assert per_cell == {48: [0], 56: [1]} and stray == []

    # Period, small 'c' and small 'o' as single-stroke short symbols in cell 48 also stay put.
    for sym in (
        np.array([[90.0, 316.5]]),
        np.array([[92.0, 311.5], [88.0, 313.5], [92.0, 316.5]]),
        np.array([[90.0, 311.5], [87.5, 314.0], [90.0, 316.5], [92.5, 314.0], [90.0, 311.5]]),
    ):
        per_cell, stray = assign_strokes([sym, plus], cells_p4)
        assert per_cell == {48: [0], 56: [1]} and stray == []

    # Repro 2: 1-stroke dash 95% in col 0 and 5% in col 1 must stay in col 0.
    c0, c1 = cells_p4[0], cells_p4[1]
    dash = np.array([[c0.x1 - 5.7, c0.baseline - 3.0], [c0.x1 + 0.3, c0.baseline - 3.0]])
    neighbour_far = np.array([[c1.x0 + 15.0, c1.baseline - 3.0], [c1.x0 + 25.0, c1.baseline - 3.0]])
    neighbour_near = np.array([[c1.x0 + 2.0, c1.baseline - 3.0], [c1.x0 + 10.0, c1.baseline - 3.0]])
    for nb in (neighbour_far, neighbour_near):
        per_cell, stray = assign_strokes([dash, nb], [c0, c1])
        assert per_cell == {0: [0], 1: [1]} and stray == []


def test_caron_above_row_zero_attaches_to_cell_below():
    tpl = build_template()
    # Repro 3: caron written just above y0=44 of row 0 ('č' on page 3, 'Ž' on page 10)
    # with realistic letter heights (capital top at baseline - 17 = 53 pt).
    for page_idx, expected_label, top_offset in ((2, "č", 14.0), (9, "Ž", 17.0)):
        cells = tpl.cells_on(page_idx)
        c0 = cells[0]
        assert c0.row == 0 and c0.label == expected_label
        cx = 0.5 * (c0.x0 + c0.x1)
        caron = np.array([[cx - 2.0, 42.5], [cx, 43.8], [cx + 2.0, 42.5]])
        base = np.array([[cx - 4.0, c0.baseline - top_offset], [cx + 4.0, c0.baseline - top_offset],
                         [cx - 4.0, c0.baseline], [cx + 4.0, c0.baseline]])
        per_cell, stray = assign_strokes([caron, base], cells)
        assert per_cell == {0: [0, 1]} and stray == []

        # A stray scribble in the top margin far from the cell ink (or above an empty cell) stays stray.
        far_mark = np.array([[cx - 2.0, 38.0], [cx, 39.5]])
        low_base = np.array([[cx - 2.0, 62.0], [cx + 2.0, 70.0]])
        per_cell, stray = assign_strokes([far_mark, low_base], cells)
        assert per_cell == {0: [1]} and stray == [0]
        per_cell, stray = assign_strokes([caron], cells)
        assert per_cell == {} and stray == [0]


def _border_case(name: str):
    """Build (cells, strokes, expected_per_cell, expected_stray) for assign_strokes table tests."""
    tpl = build_template()
    if name in ("comma_low_above_plus", "comma_low_above_tall_glyph", "period_low_above_plus"):
        cells = tpl.cells_on(3)  # page 4: cell 48 is ',', cell 56 is '+'
        assert cells[48].label == "," and cells[56].label == "+"
        if name == "comma_low_above_plus":
            s0 = np.array([[90.0, 310.0], [89.0, 316.2]])
            s1 = np.array([[85.0, 346.0], [95.0, 346.0]])
        elif name == "comma_low_above_tall_glyph":
            s0 = np.array([[90.0, 310.0], [89.0, 316.2]])
            s1 = np.array([[90.0, 326.5], [90.0, 350.0]])
        else:
            s0 = np.array([[90.0, 316.5]])
            s1 = np.array([[85.0, 346.0], [95.0, 346.0]])
        return cells, [s0, s1], {48: [0], 56: [1]}, []

    if name in ("dash_95_5_far_neighbour", "dash_95_5_near_neighbour"):
        cells_p4 = tpl.cells_on(3)
        c0, c1 = cells_p4[0], cells_p4[1]
        dash = np.array([[c0.x1 - 5.7, c0.baseline - 3.0], [c0.x1 + 0.3, c0.baseline - 3.0]])
        if name == "dash_95_5_far_neighbour":
            nb = np.array([[c1.x0 + 15.0, c1.baseline - 3.0], [c1.x0 + 25.0, c1.baseline - 3.0]])
        else:
            nb = np.array([[c1.x0 + 2.0, c1.baseline - 3.0], [c1.x0 + 10.0, c1.baseline - 3.0]])
        return [c0, c1], [dash, nb], {0: [0], 1: [1]}, []

    if name in (
        "caron_high_above_C_filled_upper_Z",
        "caron_high_above_C_wholly_in_upper_Z",
        "caron_high_above_C_empty_upper",
        "caron_high_wholly_in_empty_upper",
    ):
        cells = tpl.cells_on(8)  # page 9: cell 72 is 'Z', cell 80 is 'Č'
        u, d = cells[72], cells[80]
        assert u.label == "Z" and d.label == "Č"
        cx = 0.5 * (d.x0 + d.x1)
        z_body = np.array([[cx - 5.0, u.baseline - 17.0], [cx + 5.0, u.baseline - 17.0],
                           [cx - 5.0, u.baseline], [cx + 5.0, u.baseline]])
        if "wholly" in name:
            caron = np.array([[cx - 2.0, d.y0 - 2.5], [cx, d.y0 - 0.5], [cx + 2.0, d.y0 - 2.5]])
            c_body = np.array([[cx, d.baseline - 17.0], [cx - 5.0, d.baseline - 8.5], [cx + 4.0, d.baseline]])
        else:
            caron = np.array([[cx - 2.0, d.y0 - 1.5], [cx, d.y0 + 0.8], [cx + 2.0, d.y0 - 1.5]])
            c_body = np.array([[cx + 4.0, d.baseline - 17.0], [cx - 4.0, d.baseline - 8.5], [cx + 4.0, d.baseline]])
        if "empty" in name:
            return cells, [caron, c_body], {80: [0, 1]}, []
        return cells, [z_body, caron, c_body], {72: [0], 80: [1, 2]}, []

    if name in ("i_dot_30_70_empty_neighbour", "i_dot_30_70_filled_neighbour"):
        cells_p1 = tpl.cells_on(0)  # page 1: row 8 is 'i' (cells 64, 65)
        c0, c1 = cells_p1[64], cells_p1[65]
        assert c0.label == "i" and c1.label == "i"
        stem = np.array([[c0.x1 - 2.5, c0.baseline - 8.5], [c0.x1 - 2.5, c0.baseline]])
        dot = np.array([[c0.x1 - 0.9, c0.baseline - 11.0], [c0.x1 + 2.1, c0.baseline - 11.0]])  # 30% c0, 70% c1
        if name == "i_dot_30_70_empty_neighbour":
            return [c0, c1], [stem, dot], {0: [0, 1]}, []
        stem_c1 = np.array([[c1.x0 + 22.0, c1.baseline - 8.5], [c1.x0 + 22.0, c1.baseline]])
        return [c0, c1], [stem, dot, stem_c1], {0: [0, 1], 1: [2]}, []

    if name in ("caron_above_row0_Z_cap_height", "caron_above_row0_c_lower",
                "stray_margin_far_above_row0", "caron_above_empty_row0"):
        page_idx = 2 if name == "caron_above_row0_c_lower" else 9
        cells = tpl.cells_on(page_idx)
        c0 = cells[0]
        cx = 0.5 * (c0.x0 + c0.x1)
        caron = np.array([[cx - 2.0, 42.5], [cx, 43.8], [cx + 2.0, 42.5]])
        if name == "caron_above_row0_Z_cap_height":
            body = np.array([[cx - 5.0, c0.baseline - 17.0], [cx + 5.0, c0.baseline - 17.0],
                             [cx - 5.0, c0.baseline], [cx + 5.0, c0.baseline]])
            return cells, [caron, body], {0: [0, 1]}, []
        if name == "caron_above_row0_c_lower":
            body = np.array([[cx + 3.0, c0.baseline - 14.0], [cx - 3.0, c0.baseline - 7.0],
                             [cx + 3.0, c0.baseline]])
            return cells, [caron, body], {0: [0, 1]}, []
        if name == "stray_margin_far_above_row0":
            far = np.array([[cx - 2.0, 38.0], [cx, 39.5]])
            low = np.array([[cx - 2.0, 62.0], [cx + 2.0, 70.0]])
            return cells, [far, low], {0: [1]}, [0]
        return cells, [caron], {}, [0]

    raise ValueError(name)


ASSIGN_STROKES_CASE_NAMES = [
    "comma_low_above_plus",
    "comma_low_above_tall_glyph",
    "period_low_above_plus",
    "dash_95_5_far_neighbour",
    "dash_95_5_near_neighbour",
    "caron_high_above_C_filled_upper_Z",
    "caron_high_above_C_wholly_in_upper_Z",
    "caron_high_above_C_empty_upper",
    "caron_high_wholly_in_empty_upper",
    "i_dot_30_70_empty_neighbour",
    "i_dot_30_70_filled_neighbour",
    "caron_above_row0_Z_cap_height",
    "caron_above_row0_c_lower",
    "stray_margin_far_above_row0",
    "caron_above_empty_row0",
]


@pytest.mark.parametrize("case_name", ASSIGN_STROKES_CASE_NAMES)
def test_assign_strokes_border_cases(case_name):
    cells, strokes, want_per_cell, want_stray = _border_case(case_name)
    per_cell, stray = assign_strokes(strokes, cells)
    assert per_cell == want_per_cell and stray == want_stray


# --------------------------------------------------------------------------
# multiple generic styles (generic-1 .. generic-5)
# --------------------------------------------------------------------------


def _diverse_synthetic_bank() -> SymbolBank:
    """Synthetic bank with 20 distinct shape variants per symbol (5 clusters x 4 variants)."""
    inks: dict[str, list[Ink]] = {}
    base_clusters = [
        (-0.22, 0.72, 0.1, 1, 42.0),
        (-0.02, 1.28, 0.1, 1, 72.0),
        (0.00, 1.12, 1.0, 1, 62.0),
        (0.06, 0.54, 0.2, 1, 82.0),
        (0.26, 0.98, 0.1, 2, 56.0),
    ]
    profiles = []
    for slant, aspect, roundness, n_strokes, scale in base_clusters:
        for k in range(4):
            d = (k - 1.5) * 0.01
            profiles.append((slant + d, aspect + d, roundness, n_strokes, scale + k))
    for label in ("a", "b", "x", "0", "+"):
        variants: list[Ink] = []
        for slant, aspect, roundness, n_strokes, scale in profiles:
            if roundness > 0.5:
                t = np.linspace(0.0, 1.8 * np.pi, 24, dtype=np.float32)
                x = 0.5 * aspect * (1.0 + np.cos(t))
                y = 0.5 * (1.0 + np.sin(t))
            else:
                x = np.array([0.0, aspect, aspect, 0.0, 0.0], dtype=np.float32)
                y = np.array([0.0, 0.0, 1.0, 1.0, 0.0], dtype=np.float32)
            x = (x + slant * (1.0 - y)) * scale
            y = y * scale
            pts = np.stack([x, y], axis=1)
            strokes = [pts]
            if n_strokes > 1:
                strokes.append(np.array([[0.1 * scale, 0.5 * scale], [0.8 * aspect * scale, 0.5 * scale]], dtype=np.float32))
            variants.append(Ink(strokes=strokes))
        inks[label] = variants
    # Also one symbol with only 2 variants to exercise nearest-style top-up.
    inks["q"] = inks["a"][:2]
    return SymbolBank.from_inks(inks, name="diverse")


def test_shape_features_and_generic_clustering(data_tmp, monkeypatch):
    bank = _diverse_synthetic_bank()
    monkeypatch.setattr(styles, "default_bank", lambda: bank)
    feats = styles.symbol_features(bank.variants("a"))
    assert feats.shape == (20, 5)
    # Rounded variants (cluster 2, index 8) have higher roundness than angular rectangle variants (cluster 1, index 4).
    assert feats[8, 2] > feats[4, 2]
    zfeats = styles.standardized_features(bank.variants("a"))
    assert zfeats.shape == (20, 5)

    packs = styles.build_generic_styles(min_variants=4)
    assert tuple(packs) == styles.GENERIC_STYLES
    gen_stats = styles.style_consistency(bank)
    for name, sbank in packs.items():
        assert set(sbank.labels()) == set(bank.labels())
        for label in bank.labels():
            want_min = min(4, len(bank.variants(label)))
            assert len(sbank.variants(label)) >= want_min
        st = styles.style_consistency(sbank)
        assert st["slant_std"] < gen_stats["slant_std"]
        assert st["log_aspect_std"] < gen_stats["log_aspect_std"]
        assert (data_tmp / "styles" / name / "bank.npz").is_file()
        meta = json.loads((data_tmp / "styles" / name / "meta.json").read_text(encoding="utf-8"))
        assert meta["kind"] == "generic" and meta["description"]
        assert "CC BY-NC-SA" in meta["license"]

    info = {s.name: s for s in list_styles()}
    assert set(styles.GENERIC_STYLES) <= set(info)
    assert all(info[n].description for n in styles.GENERIC_STYLES)


def test_generic_remains_byte_identical_and_generic_styles_differ(data_tmp, tmp_path, synthetic_bank, monkeypatch):
    from deepcursive import cli
    from deepcursive.glyphs import GlyphWriter

    monkeypatch.setattr(render_mod, "default_bank", lambda: synthetic_bank)
    monkeypatch.setattr(styles, "default_bank", lambda: _diverse_synthetic_bank())
    src = "a b x $a + b = x$\n"
    doc = parse(src, "markdown")
    md = tmp_path / "doc.md"
    md.write_text(src, encoding="utf-8")
    for seed in (0, 3):
        # Baseline: explicit GlyphWriter + default layout_preset(), no styles module involvement.
        baseline = render_document(
            doc,
            seed=seed,
            writer=GlyphWriter(synthetic_bank, style_seed=seed),
            options=layout_preset(),
        ).pdf
        assert load_style("generic", seed=seed) is None
        out_pdf = tmp_path / f"generic_{seed}.pdf"
        assert cli.main(["render", str(md), "-o", str(out_pdf), "--style", "generic", "--seed", str(seed)]) == 0
        assert out_pdf.read_bytes() == baseline
        assert render_document(doc, seed=seed, writer=load_style("generic", seed=seed)).pdf == baseline
    pdfs = {}
    for name in styles.GENERIC_STYLES:
        w = load_style(name, seed=0)
        assert w is not None
        pdf = render_document(doc, seed=0, writer=w).pdf
        # Same seed and style is byte-identical across runs.
        assert pdf == render_document(doc, seed=0, writer=load_style(name, seed=0)).pdf
        pdfs[name] = pdf
    assert len(set(pdfs.values())) == len(styles.GENERIC_STYLES)


def test_generic_style_meta_isolation_and_max_variants(tmp_path, monkeypatch):
    # Disk-backed styles in dir A.
    dir_a = tmp_path / "data_a"
    dir_b = tmp_path / "data_b"
    bank_a = _diverse_synthetic_bank()
    monkeypatch.setenv("DEEPCURSIVE_DATA", str(dir_a))
    monkeypatch.setattr(styles, "default_bank", lambda: bank_a)

    packs_a = styles.build_generic_styles(min_variants=2, max_variants=3)
    assert all(len(b.variants("a")) <= 3 for b in packs_a.values())
    meta_a1 = json.loads((dir_a / "styles" / "generic-1" / "meta.json").read_text(encoding="utf-8"))
    assert meta_a1["max_variants"] == 3

    # Changing max_variants must invalidate both memory cache and disk meta.json.
    packs_a5 = styles.build_generic_styles(min_variants=2, max_variants=5)
    assert any(len(b.variants("a")) > 3 for b in packs_a5.values())
    meta_a1_5 = json.loads((dir_a / "styles" / "generic-1" / "meta.json").read_text(encoding="utf-8"))
    assert meta_a1_5["max_variants"] == 5

    # Give dir A a custom description & slant on disk, then run an in-memory build on another bank:
    # the in-memory build must not pollute _GENERIC_STYLE_META, load_style, or list_styles.
    meta_path = dir_a / "styles" / "generic-1" / "meta.json"
    custom = json.loads(meta_path.read_text(encoding="utf-8"))
    custom["description"] = "custom-dir-a"
    custom["default_slant"] = 7.25
    meta_path.write_text(json.dumps(custom), encoding="utf-8")

    # Build an in-memory bank with completely different slant/shape profile.
    other_inks = {
        "a": [
            Ink([np.array([[0.0, 0.0], [10.0, 20.0]], dtype=np.float32) + k])
            for k in range(10)
        ]
    }
    other_bank = SymbolBank.from_inks(other_inks, name="other")
    styles.build_generic_styles(other_bank, min_variants=1, max_variants=2)
    # min_variants=0 with an empty cluster must not raise IndexError.
    styles.build_generic_styles(other_bank, min_variants=0, max_variants=2)

    w_a = load_style("generic-1", seed=0)
    assert w_a is not None and w_a.default_slant == 7.25
    info_a = {s.name: s for s in list_styles()}
    assert info_a["generic-1"].description == "custom-dir-a"

    # Switching DEEPCURSIVE_DATA to dir_b must not leak dir_a metadata.
    monkeypatch.setenv("DEEPCURSIVE_DATA", str(dir_b))
    assert styles._style_meta("generic-1") == {}
    assert styles._default_description("generic-1", "generic") == ""


def test_preview_styles_preserves_closed_loops_and_renders_single_point_dots(data_tmp, tmp_path, monkeypatch):
    from PIL import Image

    # 1. Closed loops (e.g. font-outline fallback for "O a" on an empty bank) must not collapse to dots.
    empty_bank = SymbolBank({}, name="empty")
    doc_oa = parse("O a\n", "markdown")
    res_oa = render_document(doc_oa, seed=0, bank=empty_bank)
    raw_strokes = res_oa.pages[0].strokes
    assert len(raw_strokes) >= 4
    lines, dots = styles._split_preview_strokes(raw_strokes)
    assert len(lines) == len(raw_strokes)
    assert len(dots) == 0

    monkeypatch.setattr(styles, "default_bank", lambda: empty_bank)
    monkeypatch.setattr(render_mod, "default_bank", lambda: empty_bank)
    out_loops = tmp_path / "loops"
    written = styles.preview_styles(out_loops, sentence="O a", formula="")
    assert (out_loops / "generic.png") in written
    im_loops = np.asarray(Image.open(out_loops / "generic.png"))
    # Body area below the title must contain substantial ink from the 4 closed contours (far more than 4 dots).
    assert int((im_loops[65:, :, 0] < 180).sum()) > 150

    # 2. Single-point strokes (dots and colons) must be visibly drawn in preview PNGs.
    dot_inks = {
        ".": [Ink([np.array([[0.0, 0.0]], dtype=np.float32)]) for _ in range(5)],
        ":": [
            Ink([
                np.array([[0.0, 0.0]], dtype=np.float32),
                np.array([[0.0, 10.0]], dtype=np.float32),
            ])
            for _ in range(5)
        ],
    }
    dot_bank = SymbolBank.from_inks(dot_inks, name="dots")
    monkeypatch.setattr(styles, "default_bank", lambda: dot_bank)
    monkeypatch.setattr(render_mod, "default_bank", lambda: dot_bank)
    out_dots = tmp_path / "dots"
    styles.preview_styles(out_dots, sentence=": : :", formula="")
    im_dots = np.asarray(Image.open(out_dots / "generic-5.png"))
    body = im_dots[65:, :, 0]
    dark_y, dark_x = np.where(body < 180)
    # Three colons = 6 single-point dots -> clearly visible dark pixels in the body.
    assert len(dark_x) >= 30


# Reference SHA-256 of examples/primjer.md rendered with seed=0 on clean main
# (commit 895b9a20d4b7b1833eac31ee2ea4560b899f41a5), computed from a temporary
# `git archive main` checkout in /tmp with DEEPCURSIVE_DATA pointing to the
# MathWriting data directory.
_MAIN_PRIMJER_SEED0_SHA256 = "c336b453c3d8bba13b7fcad693e67eeffadc9acfdb89236a9c9d60ad899f39d3"


@pytest.mark.data
def test_mathwriting_generic_styles_consistency_and_byte_identity(tmp_path, monkeypatch):
    from deepcursive.symbols import default_bank

    # Real byte-identity check: generic style must match current main byte-for-byte.
    primjer_path = Path(__file__).resolve().parents[1] / "examples" / "primjer.md"
    primjer_doc = parse(primjer_path.read_text(encoding="utf-8"), "markdown")
    generic_pdf = render_document(primjer_doc, seed=0, writer=load_style("generic", seed=0)).pdf
    assert hashlib.sha256(generic_pdf).hexdigest() == _MAIN_PRIMJER_SEED0_SHA256

    base = default_bank()
    monkeypatch.setenv("DEEPCURSIVE_DATA", str(tmp_path / "data"))
    monkeypatch.setattr(styles, "default_bank", lambda: base)
    packs = styles.build_generic_styles(min_variants=4)
    assert len(packs) == 5
    gen_stats = styles.style_consistency(base)
    descriptions = []
    for name, sbank in packs.items():
        assert len(sbank.labels()) == len(base.labels())
        for label in base.labels():
            assert len(sbank.variants(label)) >= min(4, len(base.variants(label)))
        st = styles.style_consistency(sbank)
        assert st["slant_std"] < 0.65 * gen_stats["slant_std"], (name, st, gen_stats)
        assert st["aspect_std"] < 0.25 * gen_stats["aspect_std"], (name, st, gen_stats)
        assert st["log_aspect_std"] < 0.60 * gen_stats["log_aspect_std"], (name, st, gen_stats)
        meta = styles._style_meta(name)
        descriptions.append(meta.get("description", ""))
    assert any("uspravan" in d and "okrugao" in d for d in descriptions), descriptions

    doc = parse("Entropija $H(X) = -\\sum p_i \\log_2 p_i$ i čćšžđ.", "markdown")
    style_pdfs = {
        name: render_document(
            doc,
            seed=0,
            writer=load_style(name, seed=0),
        ).pdf
        for name in packs
    }
    assert len(set(style_pdfs.values())) == 5
    assert render_document(doc, seed=0, bank=base).pdf not in style_pdfs.values()
