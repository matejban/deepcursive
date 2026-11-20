"""The symbol template: content, layout, JSON, and what the parser sees in it."""

from __future__ import annotations

import json
import unicodedata

import pytest

from deepcursive.glyphs import GlyphWriter, exact_labels
from deepcursive.remarkable import DEFAULT_MIN_WIDTH, read_pdf
from deepcursive.symbols import SymbolBank
from deepcursive.template import (
    TEMPLATE_VERSION,
    Template,
    TemplateError,
    build_template,
    load_template,
    template_pdf,
    template_symbols,
    write_template,
)


@pytest.fixture(scope="module")
def tpl() -> Template:
    return build_template()


@pytest.fixture(scope="module")
def tpl_pages(tpl):
    return read_pdf(template_pdf(tpl))


def test_symbol_list_covers_what_the_renderer_asks_for(tpl):
    labels = {s.label for s in tpl.symbols}
    assert set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789") <= labels
    assert set("čćšžđČĆŠŽĐ") <= labels
    assert {"(", ")", "=", "+", "-", ",", ".", r"\{", r"\}", "|"} <= labels
    assert {r"\alpha", r"\pi", r"\Sigma", r"\sum", r"\int", r"\prod", r"\le", r"\in",
            r"\infty", r"\partial", r"\langle", r"\rightarrow"} <= labels
    # Also the less frequent ones the renderer asks for (logic, sets, arrows,
    # number sets, escaped specials).
    assert {r"\oplus", r"\neg", r"\vee", r"\Leftrightarrow", r"\|", r"\backslash", r"\leftarrow",
            r"\leftrightarrow", r"\Leftarrow", r"\bigcap", r"\supset", r"\supseteq", r"\mathbb{C}",
            r"\mathbb{Q}", r"\mathbb{E}", r"\%", r"\&", r"\#"} <= labels
    plain = [s for s in tpl.symbols if not s.optional]
    assert len(plain) == 178
    assert len({s.label for s in plain}) == len(plain)  # one row per symbol
    habits = [s for s in tpl.symbols if s.optional]
    assert {(s.label, s.habit) for s in habits} == {("0", "slashed-zero"), ("1", "flagged-one")}


def test_every_label_is_what_the_writer_resolves(tpl):
    # A bank with only that label: the writer must find it for the printed char.
    for sym in tpl.symbols:
        if sym.optional:
            continue
        assert sym.label in exact_labels(sym.codepoint), sym
        writer = GlyphWriter(SymbolBank({sym.label: [_dummy(sym.label)]}))
        recipe = writer._resolve(sym.codepoint, "")
        assert (recipe.kind, recipe.label) == ("dataset", sym.label), sym


def _dummy(label):
    import numpy as np

    from deepcursive.symbols import Symbol

    return Symbol(label, (np.zeros((2, 2), dtype=np.float32) + [[0, 0], [1, 1]],), 1.0, 1.0, 0.0)


def test_order_by_importance(tpl):
    groups = [s.group for s in tpl.symbols]
    assert groups[:26] == ["lowercase"] * 26
    assert [s.char for s in tpl.symbols[26:31]] == list("čćšžđ")
    assert groups[-2:] == ["habits", "habits"]
    from deepcursive.template import _BASIC, _MATH

    # Punctuation and math in their fixed priority order (checked against
    # the dataset by test_priority_order_matches_the_dataset).
    assert [s.label for s in tpl.symbols if s.group == "punctuation"] == [r[0] for r in _BASIC]
    assert [s.label for s in tpl.symbols if s.group == "math"] == [r[0] for r in _MATH]
    assert [s.label for s in tpl.symbols if s.group == "punctuation"][:3] == [")", "(", "="]
    assert all(s.hr_freq > 0 for s in tpl.symbols if s.char in "aeioučšž")


def test_lookalikes_have_distinct_descriptions(tpl):
    names = {s.label: s.name for s in tpl.symbols if not s.optional}
    groups = [("l", "I", "1", "|"), ("0", "O", "o"), ("x", r"\times", r"\chi"), ("v", r"\nu"),
              ("p", r"\rho"), (r"\epsilon", r"\in"), (r"\Sigma", r"\sum"), (r"\Pi", r"\prod"),
              (r"\wedge", r"\Lambda"), ("k", r"\kappa"), ("-", r"\sim")]
    for group in groups:
        texts = [names[label] for label in group]
        assert len(set(texts)) == len(texts), group
    assert names["l"] == "small L" and names["I"] == "capital i"
    # The printed glyphs are distinct characters too.
    chars = {s.label: s.char for s in tpl.symbols}
    assert len({chars[k] for k in ("l", "I", "1", "|")}) == 4
    assert unicodedata.name(chars[r"\sum"]) == "N-ARY SUMMATION"
    assert unicodedata.name(chars[r"\Sigma"]) == "GREEK CAPITAL LETTER SIGMA"


def test_layout_cells_and_marks(tpl):
    g = tpl.geometry
    assert (g.page_width, g.page_height) == (445.0, 594.0)
    assert len(tpl.cells) == 8 * len(tpl.symbols)
    assert tpl.num_pages == -(-len(tpl.symbols) // g.rows_per_page)
    for c in tpl.cells:
        assert 0 <= c.x0 < c.x1 <= g.page_width and 0 <= c.y0 < c.y1 <= g.page_height
        assert c.y0 < c.baseline - c.x_height < c.baseline < c.y1
        # Room for natural writing: ascenders, descenders, wide symbols.
        assert c.x1 - c.x0 >= 40 and c.y1 - c.y0 >= 36
        assert c.baseline - c.y0 >= 2.5 * c.x_height and c.y1 - c.baseline >= 1.5 * c.x_height
    # Cells of a page do not overlap.
    for page in range(tpl.num_pages):
        cells = tpl.cells_on(page)
        for a in cells:
            for b in cells:
                if a is not b:
                    assert a.x1 <= b.x0 or b.x1 <= a.x0 or a.y1 <= b.y0 or b.y1 <= a.y0
        assert len(tpl.marks_on(page, "corner")) == 4
        assert len(tpl.marks_on(page, "row")) == len({c.row for c in cells})
    # Page codes differ between pages and carry the template id.
    codes = {tuple(tpl.page_code(p)) for p in range(tpl.num_pages)}
    assert len(codes) == tpl.num_pages


def test_template_pdf_has_no_pen_strokes(tpl, tpl_pages):
    assert len(tpl_pages) == tpl.num_pages
    for page in tpl_pages:
        assert (page.width, page.height) == (445.0, 594.0)
        assert page.strokes, "guides are drawn"
        assert max(s.width for s in page.strokes) <= DEFAULT_MIN_WIDTH / 2
        assert page.pen_strokes() == []
        assert page.fills  # labels and marks are filled outlines
    # The marks are where the JSON says.
    squares = [f.bbox() for f in tpl_pages[0].fills if f.is_rectangle()]
    for m in tpl.marks_on(0):
        assert any(abs(b[0] - m.x0) < 1e-3 and abs(b[1] - m.y0) < 1e-3 and abs(b[2] - m.x1) < 1e-3
                   for b in squares), m


def test_template_is_deterministic():
    a = template_pdf(build_template())
    b = template_pdf(build_template())
    assert a == b


def test_habit_symbols_can_be_turned_off():
    rows = template_symbols(habits=False)
    assert not any(s.optional for s in rows)


def test_json_round_trip_and_version_errors(tmp_path, tpl):
    pdf = tmp_path / "t.pdf"
    write_template(pdf, tpl=tpl)
    loaded = load_template(tmp_path / "t.json")
    assert loaded.id == tpl.id and loaded.cells == tpl.cells and loaded.marks == tpl.marks
    data = json.loads((tmp_path / "t.json").read_text())
    cell = data["cells"][0]
    assert {"page", "label", "col", "x0", "y0", "x1", "y1", "baseline", "x_height"} <= set(cell)

    data["version"] = TEMPLATE_VERSION + 1
    (tmp_path / "new.json").write_text(json.dumps(data))
    with pytest.raises(TemplateError, match="version"):
        load_template(tmp_path / "new.json")
    data["version"] = TEMPLATE_VERSION
    data["symbols"][0]["label"] = "z"
    (tmp_path / "edited.json").write_text(json.dumps(data))
    with pytest.raises(TemplateError, match="modified"):
        load_template(tmp_path / "edited.json")
    (tmp_path / "other.json").write_text(json.dumps({"format": "something-else"}))
    with pytest.raises(TemplateError, match="not a DeepCursive template"):
        load_template(tmp_path / "other.json")
    (tmp_path / "broken.json").write_text("{")
    with pytest.raises(TemplateError, match="not valid JSON"):
        load_template(tmp_path / "broken.json")


@pytest.mark.data
def test_priority_order_matches_the_dataset():
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "scripts" / "symbol_frequencies.py"
    spec = importlib.util.spec_from_file_location("symbol_frequencies", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    counts = mod.count_symbols("valid")
    assert counts[")"] > 1000  # the dataset is there
    assert mod.order_violations(counts) == []
    # The check does catch a wrong order.
    swapped = counts.copy()
    swapped[r"\exists"] = 10 * swapped[r"\int"]
    assert any(r"\exists" in v for v in mod.order_violations(swapped))


def test_page_code_check_bits():
    from deepcursive.template import VERSION_BIT, decode_page_code, encode_page_code

    words = [encode_page_code(p, i) for p in range(64) for i in range(1024)]
    assert len(set(words)) == len(words)
    # Minimum distance 3 (linear code shifted by a constant): every one
    # missing or extra mark is repaired to the right page, never to another.
    base = encode_page_code(0, 0)
    assert min(bin(w ^ base).count("1") for w in words if w != base) >= 3
    for p, i in ((0, 0), (5, 0x2A5), (63, 0x3FF), (1, 0x155)):
        w = encode_page_code(p, i)
        assert decode_page_code(w) == (p, i, -1)
        for b in range(VERSION_BIT):
            assert decode_page_code(w ^ (1 << b)) == (p, i, b)
        assert decode_page_code(w ^ (1 << VERSION_BIT)) is None  # a version 1 strip
    # No marks at all (e.g. the strip read upside down) is not a code.
    assert decode_page_code(0) is None
    assert min(bin(w).count("1") for w in words) >= 3  # two + the version mark


def test_no_dataset_counts_in_the_package(tpl):
    """Only a fixed priority order is shipped; counting MathWriting labels
    (CC BY-NC-SA) stays in scripts/symbol_frequencies.py."""
    import dataclasses
    import re
    from pathlib import Path

    import deepcursive.template as template_mod

    assert not hasattr(template_mod, "MATHWRITING_VALID_COUNTS")
    assert "mw_count" not in {f.name for f in dataclasses.fields(template_mod.TemplateSymbol)}
    assert "mw_count" not in json.dumps(tpl.to_json())
    src = Path(template_mod.__file__).read_text(encoding="utf-8")
    assert not re.search(r'"[^"]{1,12}": \d{3,5},', src)  # no label -> count table


def test_printed_text_stays_in_its_place(tpl, tpl_pages):
    """Header inside the width of the table and above it; every row's label
    and name inside the row and left of the cells, the name below the
    printed symbol; nothing printed over a cell."""
    g = tpl.geometry
    marks = {(round(m.x0, 2), round(m.y0, 2)) for m in tpl.marks}
    for page, pdf_page in enumerate(tpl_pages):
        rows = {c.row: c for c in tpl.cells_on(page) if c.col == 0}
        for f in pdf_page.fills:
            x0, y0, x1, y1 = f.bbox()
            if (round(x0, 2), round(y0, 2)) in marks:
                continue
            if y1 <= g.first_row_top:  # header
                assert x1 <= g.cells_right + 0.01 and x0 >= g.label_left - 0.01, (page, f.bbox())
                continue
            if y0 >= g.code_top - 6:  # footer
                assert x0 >= g.code_left + g.code_bits * g.code_pitch, (page, f.bbox())
                continue
            row = [c for c in rows.values() if c.y0 - 1e-6 <= 0.5 * (y0 + y1) < c.y1]
            assert row, (page, f.bbox())
            c = row[0]
            assert c.y0 <= y0 and y1 <= c.y1 - 0.2, (page, c.row, f.bbox())
            assert x1 <= g.cells_left - 1.0, (page, c.row, f.bbox())


def test_names_do_not_touch_the_printed_symbol(tpl, tpl_pages):
    from deepcursive.template import name_layout

    g = tpl.geometry
    for i, sym in enumerate(tpl.symbols):
        page, row = divmod(i, g.rows_per_page)
        c = next(c for c in tpl.cells_on(page) if c.row == row and c.col == 0)
        lines, size, first_baseline, glyph_bottom = name_layout(sym, c, g)
        assert 1 <= len(lines) <= 2 and size >= 4.0
        assert first_baseline - 0.75 * size >= glyph_bottom + 0.5, sym  # caps clear the symbol
        last = first_baseline + (len(lines) - 1) * (size + 0.6)
        assert last + 0.25 * size <= c.y1 - 0.2, sym  # descenders stay in the row


def test_template_says_which_pen_to_use(tpl):
    from deepcursive.template import HEADER

    assert "Fineliner" in HEADER and "black" in HEADER
