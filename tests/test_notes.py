"""Segmentation of notes into chunks and lines, on simulated pages (known truth)."""

from __future__ import annotations

import json
from collections import Counter

import numpy as np
import pytest

from deepcursive.notes import (
    DIAGRAM,
    FORMULA,
    TEXT,
    baseline_fit,
    chunk_features,
    chunk_strokes,
    classify_chunk,
    group_lines,
    normalize_line,
    segment_page,
    text_line_records,
    write_text_lines,
)
from notes_sim import cursive_word, note_page


@pytest.fixture(scope="module")
def pages(synthetic_bank):
    return [note_page(synthetic_bank, np.random.default_rng(seed)) for seed in range(4)]


def _majority(page, chunk):
    return Counter(page.kinds[i] for i in chunk.strokes).most_common(1)[0][0]


def test_chunks_never_mix_kinds_and_are_classified(pages):
    for page in pages:
        chunks, unit = segment_page(page.strokes)
        assert 7.0 < unit < 12.0
        covered = sorted(i for c in chunks for i in c.strokes)
        assert covered == list(range(len(page.strokes)))  # every stroke in exactly one chunk
        for c in chunks:
            truth = {page.kinds[i] for i in c.strokes}
            assert len(truth) == 1, f"chunk mixes {truth}"
            assert c.kind == _majority(page, c), (c.kind, truth, c.features)


def test_arrow_head_stays_with_its_arrow(pages):
    page = pages[0]
    chunks, _ = segment_page(page.strokes)
    diagrams = [c for c in chunks if c.kind == DIAGRAM]
    assert sorted(len(c.strokes) for c in diagrams) == [1, 2]  # the frame; the arrow with its head


def test_lines_follow_the_writing_lines(pages):
    for page in pages:
        chunks, unit = segment_page(page.strokes)
        lines = group_lines(chunks, unit)
        got = [sorted({page.line_of[i] for c in ln.chunks for i in c.strokes}) for ln in lines]
        assert got == [[0], [1], [2]]
        # Left to right inside a line; the mixed line has text, then formula.
        assert [c.kind for c in lines[2].chunks] == [TEXT, FORMULA]


def test_a_new_line_at_the_margin_starts_a_new_chunk():
    rng = np.random.default_rng(0)
    unit = 8.0
    # Two lines close together (descenders almost touch the next line).
    strokes = [cursive_word(40, 60, 200, unit, rng), cursive_word(40, 60 + 1.6 * unit, 60, unit, rng)]
    chunks = chunk_strokes(strokes, unit=unit)
    assert [c.strokes for c in chunks] == [[0], [1]]


def test_classification_rules():
    base = {"real_strokes": 5, "long_strokes": 0, "height_u": 1.5, "long_ink": 0.9,
            "strokes_per_u": 0.5, "ink_per_stroke_u": 6.0}
    assert classify_chunk(base) == TEXT
    assert classify_chunk({**base, "long_ink": 0.1, "strokes_per_u": 1.6, "ink_per_stroke_u": 2.0}) == FORMULA
    assert classify_chunk({**base, "long_strokes": 1}) == DIAGRAM
    assert classify_chunk({**base, "height_u": 8.0}) == DIAGRAM
    assert classify_chunk({**base, "real_strokes": 0}) == "dot"


def test_features_of_cursive_and_formula(pages):
    page = pages[1]
    chunks, unit = segment_page(page.strokes)
    feats = {c.kind: chunk_features(c, page.strokes, unit) for c in chunks}
    assert feats[TEXT]["ink_per_stroke_u"] > 2 * feats[FORMULA]["ink_per_stroke_u"]
    assert feats[TEXT]["strokes_per_u"] < feats[FORMULA]["strokes_per_u"]


@pytest.mark.parametrize("slope", [0.0, 0.04, -0.03])
def test_baseline_fit_and_normalization(slope):
    rng = np.random.default_rng(1)
    unit = 8.0
    strokes = [cursive_word(30 + k * 70, 100.0 + slope * k * 70, 60, unit, rng, slope=slope) for k in range(3)]
    y0, k, core = baseline_fit(strokes, unit)
    assert k == pytest.approx(slope, abs=0.01)
    assert y0 == pytest.approx(100.0, abs=1.0)
    assert core == pytest.approx(unit, rel=0.2)
    norm, tf = normalize_line(strokes, unit)
    pts = np.concatenate(norm)
    assert pts[:, 0].min() == pytest.approx(0.0, abs=1e-9)
    assert np.percentile(pts[:, 1], 90) == pytest.approx(0.0, abs=0.15)  # baseline at y=0
    assert np.percentile(pts[:, 1], 10) == pytest.approx(-1.0, abs=0.2)  # core height 1 (y down)
    assert tf["core_height_pt"] == pytest.approx(core, abs=1e-3)


def _segments(page, page_no=1):
    chunks, unit = segment_page(page.strokes, page=page_no - 1)
    return [{"page": page_no, "chunk": k, "kind": c.kind, "strokes": c.strokes, "bbox": list(c.bbox),
             "unit": unit, "features": c.features} for k, c in enumerate(chunks)]


def test_text_line_records(pages):
    page = pages[2]
    recs = text_line_records({0: page.strokes}, _segments(page))
    assert [r["id"] for r in recs] == ["p01-l01", "p01-l02"]  # the formula-only line is not text
    first, mixed = recs
    assert first["clean"] and first["flags"] == []
    assert "formula" in mixed["flags"] and not mixed["clean"]
    assert mixed["kinds"].count(FORMULA) == len(page.formulas[1].strokes)
    # Writing order is kept and strokes are the page's own.
    assert mixed["stroke_ids"] == sorted(mixed["stroke_ids"])
    np.testing.assert_allclose(mixed["strokes"][0], np.round(page.strokes[mixed["stroke_ids"][0]], 2))
    assert len(mixed["strokes_norm"]) == len(mixed["strokes"])


def test_write_text_lines_jsonl_and_png(pages, tmp_path):
    page = pages[3]
    recs = write_text_lines({0: page.strokes}, _segments(page), tmp_path)
    lines = (tmp_path / "lines.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == len(recs) == 2
    for line in lines:
        rec = json.loads(line)
        assert rec["format"] == "deepcursive-text-lines"
        assert set(rec) >= {"id", "page", "bbox", "strokes", "strokes_norm", "flags", "clean",
                            "normalization", "kinds", "stroke_ids"}
        assert (tmp_path / "img" / f"{rec['id']}.png").is_file()


def test_wide_radical_is_not_cut_as_diagram(synthetic_bank):
    from deepcursive.notes import is_diagram_stroke
    from notes_sim import write_formula

    u = 10.0
    # Wide radical \sqrt{a+b+c}: width 6u, height 1.2u, hook + overline length ~72.
    assert not is_diagram_stroke((0.0, 0.0, 60.0, 12.0), 72.0, u)
    # Straight diagonal line of the same box has length ~61.2 < w + 0.6*h -> still a diagram stroke.
    diag = np.array([[0.0, 0.0], [60.0, 12.0]])
    assert is_diagram_stroke((0.0, 0.0, 60.0, 12.0), float(np.hypot(60.0, 12.0)), u, points=diag)
    # Very wide stroke (> 12u) is still a diagram stroke.
    assert is_diagram_stroke((0.0, 0.0, 140.0, 12.0), 155.0, u)

    # Full page segmentation: a wide single-stroke radical over "a+b+c" stays in the FORMULA chunk.
    sim = write_formula("a+b+c", synthetic_bank, np.random.default_rng(0), size=16.0, origin=(50.0, 100.0))
    pts = np.concatenate(sim.strokes)
    x0, y0 = pts.min(axis=0)
    x1, y1 = pts.max(axis=0)
    rad = np.array([[x0 - 12.0, 0.5 * (y0 + y1)], [x0 - 8.0, y1 + 1.0], [x0 - 4.0, y0 - 4.0], [x1 + 3.0, y0 - 4.0]])
    chunks, _ = segment_page([rad] + list(sim.strokes), unit=u)
    assert len(chunks) == 1 and chunks[0].kind == FORMULA
