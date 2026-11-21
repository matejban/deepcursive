"""Tests for deepcursive.lines: synthetic ground-truth line segmentation and scale invariance."""

from __future__ import annotations

import json

import numpy as np
import pytest

from deepcursive.inkio import Document, InkPage, InkStroke, read_ink
from deepcursive.lines import (
    LineOptions,
    cut_lines,
    cut_page_lines,
    parse_page_range,
    read_lines_jsonl,
    write_lines_jsonl,
)
from deepcursive.paths import data_dir


def _word_strokes(x0: float, y0: float, n_letters: int = 4, h: float = 8.0, step: float = 5.0) -> list[InkStroke]:
    """Build synthetic strokes forming one horizontal word starting at ``(x0, y0)``."""
    out: list[InkStroke] = []
    x = x0
    for i in range(n_letters):
        pts = np.array(
            [
                [x, y0 + h],
                [x + 0.4 * step, y0],
                [x + 0.8 * step, y0 + h],
            ],
            dtype=np.float64,
        )
        out.append(InkStroke(points=pts, width=1.27))
        x += step
    return out


def _make_synthetic_page(scale: float = 1.0) -> InkPage:
    """Three lines + two-column split on line 2 + tall drawing box + i-dot."""
    strokes: list[InkStroke] = []
    # Line 1 (y=30..38): two words separated by a normal word space (gap=10)
    strokes += _word_strokes(20 * scale, 30 * scale, 4, h=8 * scale, step=5 * scale)
    strokes += _word_strokes(50 * scale, 30 * scale, 3, h=8 * scale, step=5 * scale)
    # Small dot above line 1, written right after word 2
    strokes.append(
        InkStroke(
            points=np.array([[55 * scale, 28.5 * scale], [55.5 * scale, 28.5 * scale]]),
            width=1.27 * scale,
        )
    )
    # Line 2 left column (y=60..68) and right column (x=200, large horizontal jump > 4*h)
    strokes += _word_strokes(20 * scale, 60 * scale, 4, h=8 * scale, step=5 * scale)
    strokes += _word_strokes(200 * scale, 60 * scale, 4, h=8 * scale, step=5 * scale)
    # Line 3 (y=90..98)
    strokes += _word_strokes(20 * scale, 90 * scale, 5, h=8 * scale, step=5 * scale)
    # Tall vertical brace/border drawing (height=120*scale >> 6*8*scale)
    strokes.append(
        InkStroke(
            points=np.array([[10 * scale, 20 * scale], [10 * scale, 140 * scale]]),
            width=1.27 * scale,
        )
    )
    return InkPage(index=0, width=445.0 * scale, height=594.0 * scale, strokes=strokes, unit="pt" if scale == 1.0 else "dev")


def test_cut_lines_ground_truth_and_reading_order():
    pg = _make_synthetic_page(scale=1.0)
    res = cut_page_lines(pg, source="syn.pdf", fmt="pdf")
    # Expect 4 segments: line 1 (2 words + dot), line 2 left, line 2 right, line 3.
    # Tall vertical brace separated into res.drawings.
    assert len(res.drawings) == 1
    assert len(res.lines) == 4

    # Reading order: top-to-bottom, then left-to-right.
    bboxes = [ln.bbox for ln in res.lines]
    assert bboxes[0][1] < bboxes[1][1] < bboxes[3][1]
    assert bboxes[1][0] < bboxes[2][0]  # left column before right column on line 2
    assert res.lines[0].num_strokes == 8  # 4 + 3 + dot
    assert res.lines[1].num_strokes == 4
    assert res.lines[2].num_strokes == 4
    assert res.lines[3].num_strokes == 5
    assert [ln.id for ln in res.lines] == ["syn:p01-001", "syn:p01-002", "syn:p01-003", "syn:p01-004"]


def test_cut_lines_drawing_filter_in_offset_raw_units_and_tiny_pt_scale():
    # Finding 4a: InkML / raw coordinates shifted to large y (y ~ 5000) so page.height = 5100.
    # A 0.067 * page_height floor (341.7) would disable drawing separation for a 35-unit tall brace
    # when letters are 4 units tall. Thresholds estimated from letter height & line spacing must catch it.
    base_pg = _make_synthetic_page(scale=0.5)  # letter height = 4.0, tall brace height = 60.0
    shifted_strokes = [
        InkStroke(points=s.points + np.array([2000.0, 5000.0]), width=s.width)
        for s in base_pg.strokes
    ]
    shifted_pg = InkPage(index=0, width=2300.0, height=5100.0, strokes=shifted_strokes, unit="unknown")
    res = cut_page_lines(shifted_pg, source="offset.inkml", fmt="inkml")
    assert len(res.drawings) == 1
    assert len(res.lines) == 4

    # Finding 4b: tiny scale (0.05 -> letter height 0.4 pt) even when unit="pt" must not use a hardcoded 1.5 pt word gap.
    tiny_pt_pg = _make_synthetic_page(scale=0.05)
    tiny_pt_pg.unit = "pt"
    res_tiny = cut_page_lines(tiny_pt_pg, source="tiny.pdf", fmt="pdf")
    assert len(res_tiny.drawings) == 1
    assert len(res_tiny.lines) == 4


@pytest.mark.parametrize("scale", [0.05, 1.0, 10.0, 50.0])
def test_cut_lines_is_scale_invariant(scale):
    pg = _make_synthetic_page(scale=scale)
    doc = Document(pages=[pg], format="inkml", source=f"s{scale}.inkml")
    lines = cut_lines(doc)
    assert len(lines) == 4
    # Relative bounding boxes match across all coordinate scales.
    expected_x0 = [20.0, 20.0, 200.0, 20.0]
    for ln, ex in zip(lines, expected_x0, strict=True):
        assert ln.bbox[0] / scale == pytest.approx(ex, rel=0.02)


def test_cut_lines_written_out_of_order_still_merges_and_sorts():
    # Write line 3 first, then line 1 word 2, then line 1 word 1 (reversed writing order).
    strokes = (
        _word_strokes(20, 90, 4)
        + _word_strokes(50, 30, 3)
        + _word_strokes(20, 30, 4)
    )
    doc = Document(pages=[InkPage(0, 300, 200, strokes)], format="xopp", source="ooo.xopp")
    lines = cut_lines(doc)
    assert len(lines) == 2
    # Line 1 comes before Line 3 in reading order, and both words on Line 1 merged.
    assert lines[0].bbox[1] == pytest.approx(30.0)
    assert lines[0].num_strokes == 7
    assert lines[1].bbox[1] == pytest.approx(90.0)
    assert lines[1].num_strokes == 4


def test_cut_lines_empty_page_and_page_selection():
    p0 = _make_synthetic_page(1.0)
    p1 = InkPage(index=1, width=445.0, height=594.0, strokes=[])
    p2 = InkPage(index=2, width=445.0, height=594.0, strokes=_word_strokes(20, 40, 4))
    doc = Document(pages=[p0, p1, p2], format="pdf", source="multi.pdf")

    all_lines = cut_lines(doc)
    assert [ln.page for ln in all_lines] == [1, 1, 1, 1, 3]

    sel = cut_lines(doc, pages="3")
    assert len(sel) == 1 and sel[0].page == 3

    assert parse_page_range("1-2,4", 5) == [0, 1, 3]
    assert parse_page_range("2-", 4) == [1, 2, 3]
    assert parse_page_range(None, 3) == [0, 1, 2]
    with pytest.raises(ValueError):
        parse_page_range("5-2", 10)
    with pytest.raises(ValueError):
        parse_page_range("0", 10)


def test_jsonl_roundtrip(tmp_path):
    doc = Document(pages=[_make_synthetic_page(1.0)], format="pdf", source="notes.pdf")
    lines = cut_lines(doc)
    out = tmp_path / "lines.jsonl"
    write_lines_jsonl(out, lines)
    loaded = read_lines_jsonl(out)
    assert len(loaded) == len(lines)
    for a, b in zip(lines, loaded, strict=True):
        assert a.id == b.id and a.page == b.page and a.source == b.source
        np.testing.assert_allclose(a.bbox, b.bbox, atol=0.02)
        assert len(a.strokes) == len(b.strokes)


def test_tinf_pdf_matches_reference_retci_json():
    tinf_pdf = data_dir() / "raw" / "tinf.pdf"
    retci_json = data_dir() / "tinf" / "retci.json"
    if not tinf_pdf.is_file() or not retci_json.is_file():
        pytest.skip("tinf.pdf / retci.json not available under $DEEPCURSIVE_DATA")
    doc = read_ink(tinf_pdf)
    lines = cut_lines(doc)
    ref = json.loads(retci_json.read_text(encoding="utf-8"))
    # Automatic scale-estimated cut_lines should stay very close to the original tinf_retci output.
    assert abs(len(lines) - len(ref)) <= 20
    # And with explicit original thresholds, nearly every single box matches verbatim.
    opts = LineOptions(max_gap=28.0, min_band_height=6.0, small_mark_margin=2.0, row_bucket=12.0)
    exact = cut_lines(doc, options=opts)
    by_p: dict[int, list] = {}
    for ln in exact:
        by_p.setdefault(ln.page, []).append(ln.bbox)
    matched = sum(
        1
        for r in ref
        if any(max(abs(r["bbox"][i] - b[i]) for i in range(4)) <= 0.1 for b in by_p.get(r["page"], []))
    )
    assert matched / len(ref) >= 0.99
