"""Tests for whole-document evaluation (deepcursive.doceval and scripts/eval.py)."""

from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from deepcursive import render
from deepcursive.doceval.config import (
    DEFAULT_DOCS_DIR,
    DEFAULT_TARGETS_PATH,
    EvalTargets,
    load_doc_manifest,
    load_local_manifest,
    load_targets,
    parse_yaml_text,
)
from deepcursive.doceval.metrics import (
    APPEARANCE_KEYS,
    compare_with_reference,
    compute_reference_stats,
    document_appearance_stats,
    is_intentional_overlap,
    measure_baselines,
    measure_content,
    measure_ink_overlaps,
    measure_margins,
    measure_overlaps,
    measure_reproducibility_and_speed,
    page_appearance_stats,
)
from deepcursive.doceval.report import render_markdown, report_to_dict, write_reports
from deepcursive.doceval.runner import (
    evaluate_document,
    evaluate_seed_metrics,
    evaluate_suite,
    resolve_inputs,
)
from deepcursive.document import Issue
from deepcursive.layout import LayoutOptions, LineBaseline, PlacedBlock, layout_preset
from deepcursive.pdf import GRID_PITCH, PAGE_HEIGHT, PAGE_WIDTH, STROKE_WIDTH, Page, render_pdf
from deepcursive.remarkable import extract_strokes
from deepcursive.render import kind_of, parse, render_document

REPO_ROOT = Path(__file__).resolve().parents[1]
EVAL_SCRIPT_PATH = REPO_ROOT / "scripts" / "eval.py"


def _load_eval_script():
    spec = importlib.util.spec_from_file_location("deepcursive_eval_script", EVAL_SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def fake_default_bank(monkeypatch, synthetic_bank):
    monkeypatch.setattr(render, "default_bank", lambda: synthetic_bank)
    return synthetic_bank


# --------------------------------------------------------------------------
# Config / YAML parsing
# --------------------------------------------------------------------------


def test_parse_yaml_subset_and_repo_configs(tmp_path):
    parsed = parse_yaml_text(
        """
# comment
version: 1
seeds:
  - 0
  - 1
hard:
  content.lost:
    max: 0
  reproducibility.byte_identical:
    equals: true
documents:
  - path: dokumenti/a.tex
    name: a
  - plain.md
"""
    )
    assert parsed["version"] == 1
    assert parsed["seeds"] == [0, 1]
    assert parsed["hard"]["content.lost"]["max"] == 0
    assert parsed["hard"]["reproducibility.byte_identical"]["equals"] is True
    assert parsed["documents"] == [{"path": "dokumenti/a.tex", "name": "a"}, "plain.md"]

    targets = load_targets(DEFAULT_TARGETS_PATH)
    assert targets.seeds == (0, 1)
    assert targets.max_lost == 0
    assert targets.max_unknown == 0
    assert targets.max_raw == 0
    assert targets.max_scaled == 0
    assert targets.max_table_cells_diff == 0
    assert targets.max_page_edge_violations == 0
    assert targets.min_page_edge_pt == pytest.approx(6.0)
    assert targets.max_out_of_nominal_margin_ink_share == pytest.approx(0.02)
    assert targets.max_out_of_nominal_margin_max_pt is None
    assert targets.max_ink_overlaps == 0
    assert targets.min_ink_distance_pt == pytest.approx(0.5)
    assert targets.max_block_overlaps is None
    assert targets.min_overlap_pt == pytest.approx(1.0)
    assert targets.min_baseline_within_limit_share == pytest.approx(0.99)
    assert targets.max_baseline_deviation_ratio == pytest.approx(0.15)
    assert targets.max_appearance_distance_ranges == pytest.approx(2.0)
    assert targets.require_byte_identical is True
    assert targets.max_seconds_per_page == pytest.approx(2.0)

    # eval/docs/ holds no duplicate .md/.tex copies; public.yaml points to examples/.
    assert [p for p in DEFAULT_DOCS_DIR.iterdir() if p.suffix.lower() in (".md", ".tex")] == []
    pub = load_doc_manifest(DEFAULT_DOCS_DIR / "public.yaml")
    assert pub.base == "repo"
    assert [e.rel_path for e in pub.documents] == ["examples/primjer.md", "examples/zadaca.tex"]

    # eval/docs/local.yaml stores no personal filenames and delegates to $DEEPCURSIVE_DATA/eval-docs.yaml.
    local_manifest = load_doc_manifest(DEFAULT_DOCS_DIR / "local.yaml")
    assert local_manifest.base == "data"
    assert local_manifest.data_manifest == "eval-docs.yaml"
    assert local_manifest.documents == ()
    assert load_local_manifest(DEFAULT_DOCS_DIR / "local.yaml", data_root=tmp_path) == []

    resolved_no_local, skipped_no_local = resolve_inputs([DEFAULT_DOCS_DIR], data_root=tmp_path)
    assert [d.path for d in resolved_no_local] == [
        REPO_ROOT / "examples" / "primjer.md",
        REPO_ROOT / "examples" / "zadaca.tex",
    ]
    assert skipped_no_local == []

    # When $DEEPCURSIVE_DATA/eval-docs.yaml exists, local entries are loaded from it.
    (tmp_path / "eval-docs.yaml").write_text(
        "documents:\n  - path: dokumenti/fiktivni.tex\n    name: fiktivni\n",
        encoding="utf-8",
    )
    loaded = load_local_manifest(DEFAULT_DOCS_DIR / "local.yaml", data_root=tmp_path)
    assert [e.rel_path for e in loaded] == ["dokumenti/fiktivni.tex"]
    resolved_with_missing, skipped_with_missing = resolve_inputs([DEFAULT_DOCS_DIR], data_root=tmp_path)
    assert len(resolved_with_missing) == 2
    assert [s.rel_path for s in skipped_with_missing] == ["dokumenti/fiktivni.tex"]

    local_doc = tmp_path / "dokumenti" / "fiktivni.tex"
    local_doc.parent.mkdir(parents=True)
    local_doc.write_text(r"\documentclass{article}\begin{document}Test.\end{document}", encoding="utf-8")
    resolved_with_local, skipped_after = resolve_inputs([DEFAULT_DOCS_DIR], data_root=tmp_path)
    assert len(resolved_with_local) == 3
    assert resolved_with_local[2].path == local_doc and resolved_with_local[2].is_local is True
    assert skipped_after == []


# --------------------------------------------------------------------------
# Renderer byte-identity & LayoutInfo exposure
# --------------------------------------------------------------------------

_SAMPLE_TEX = r"""\documentclass{article}\begin{document}
\section{Naslov}
Tekst s formulom $x^2 + y^2 = 1$ i bilješkom\footnote{Fusnota}.
\begin{itemize}\item Prva\item Druga\end{itemize}
\begin{equation} a = \frac{1}{2} \end{equation}
\begin{align} x &= 1 \\ y &= 2 \end{align}
\begin{tabular}{|c|c|}\hline A & B \\ \hline 1 & 2 \\ \hline\end{tabular}
\begin{figure}\includegraphics{f.png}\caption{Slika}\end{figure}
\begin{verbatim}
x = 1
\end{verbatim}
\end{document}"""


def test_layout_instrumentation_keeps_pdf_byte_identical(synthetic_bank):
    """Adding LayoutInfo must not alter any stroke, RNG draw, or PDF byte in airy or compact layouts."""
    expected_sha256 = {
        ("airy", 0): "6f43b07989f32011c1152dfbd11e3d205797ae02c3cefd7e6f761fde6c4199d1",
        ("airy", 1): "dd42d933623737ccd5d01e224de377d2014fe9b9abf92403cd62ae5ac34d1edd",
        ("compact", 0): "ec3b3be2c919113ec3c972ec3d75d1ba1cd85f961515b305e628f9cc3470aec0",
        ("compact", 1): "bbd89033466c8538a19a03b7229c40451e55095a8c920eb6f877538a9e922d4f",
    }
    doc = parse(_SAMPLE_TEX, "latex")
    for (preset, seed), expected in expected_sha256.items():
        res = render_document(doc, seed=seed, bank=synthetic_bank, options=layout_preset(preset))
        assert hashlib.sha256(res.pdf).hexdigest() == expected
        if preset == "airy":
            res_default = render_document(doc, seed=seed, bank=synthetic_bank)
            assert res_default.pdf == res.pdf
        assert res.layout is not None
        assert res.layout.table_cells_source == 4
        assert res.layout.table_cells_rendered == 4
        kinds = {b.kind for b in res.layout.blocks}
        assert {"line", "formula", "cell", "footnote", "figure", "code", "marker", "rule"} <= kinds
        roles = {b.role for b in res.layout.blocks}
        assert {"table_rule", "footnote_rule"} <= roles
        assert all(len(b.strokes) > 0 for b in res.layout.blocks)
        assert len(res.layout.baselines) >= 10
        # Every rendered page stroke is accounted for in LayoutInfo.blocks.
        for p_idx, page in enumerate(res.pages):
            recorded = sum(len(b.strokes) for b in res.layout.blocks if b.page == p_idx)
            assert recorded == len(page.strokes)


def test_layout_info_records_airy_paths(synthetic_bank):
    """LayoutInfo passively records geometry for airy-specific layout paths."""
    tex = r"""\documentclass{article}\begin{document}
\section{Poglavlje s g i y}
Odlomak s prvom bilješkom\footnote{Prva kratka bilješka.} i drugom\footnote{Druga bilješka s razlomkom $\frac{a+b}{c+d}$.}.
\begin{itemize}\item Prva stavka\item Druga stavka\end{itemize}
\begin{tabular}{|p{4cm}|p{4cm}|}
\hline
Dugi tekst u prvoj ćeliji koji se mora prelomiti u više redaka & Kratko \\
\hline
\end{tabular}
\begin{verbatim}
very_long_monospaced_identifier_name_that_triggers_sheared_fit_scaling = 1234567890
\end{verbatim}
\end{document}"""
    doc = parse(tex, "latex")
    opt = layout_preset("airy")
    res = render_document(doc, seed=0, bank=synthetic_bank, options=opt)
    assert res.layout is not None

    # Every stroke on every page is captured in LayoutInfo.blocks.
    for p_idx, page in enumerate(res.pages):
        recorded = sum(len(b.strokes) for b in res.layout.blocks if b.page == p_idx)
        assert recorded == len(page.strokes)

    # Tall footnotes use _note_layout non-uniform grid baselines.
    fn_baselines = [b.y for b in res.layout.baselines if b.kind == "footnote"]
    assert len(fn_baselines) >= 2
    assert any((b - a) > opt.pitch + 1e-3 for a, b in zip(fn_baselines, fn_baselines[1:]))

    # Multi-line table cells in airy layout record per-line baselines using ys (>= 2 rows when unscaled).
    cell_baselines = [b.y for b in res.layout.baselines if b.kind == "cell"]
    assert len(cell_baselines) >= 3
    assert any((b - a) >= 2.0 * opt.pitch - 1e-3 for a, b in zip(cell_baselines, cell_baselines[1:]))
    assert res.layout.table_cells_source == res.layout.table_cells_rendered == 2

    # Sheared/scaled code line is recorded as kind="code".
    code_blocks = [b for b in res.layout.blocks if b.kind == "code"]
    assert len(code_blocks) == 1 and len(code_blocks[0].strokes) > 0


@pytest.mark.data
def test_layout_instrumentation_keeps_real_docs_byte_identical():
    """PDF bytes match main byte-for-byte for public docs, seeds 0 & 1, airy & compact."""
    expected = {
        ("examples/primjer.md", "airy", 0): "c336b453c3d8bba13b7fcad693e67eeffadc9acfdb89236a9c9d60ad899f39d3",
        ("examples/primjer.md", "airy", 1): "4370ef42042be1923d9a8d5b5937ad63f6cab8cbfe1fadbc23501fe6dc7ce26e",
        ("examples/primjer.md", "compact", 0): "da8a24be6788490580b92aaeb888a4e378dc1c25bc2e12813b415c6a2715d2b9",
        ("examples/primjer.md", "compact", 1): "c0cd4f52df17b6e704686be7d16093cef35ae666006a24f823a6c699acf94e00",
        ("examples/zadaca.tex", "airy", 0): "cb6cdff85e303b9cc3f37719a2d39b97f23a222ec186840d3041bbbaddcb3c64",
        ("examples/zadaca.tex", "airy", 1): "d2afa90bab4575581bc1cb092c2e60919e79154a7299840407d28170caddd805",
        ("examples/zadaca.tex", "compact", 0): "72fee332d3e3e352efe1bebeb837a6fae69e006534afae96a74e6761fdc02d76",
        ("examples/zadaca.tex", "compact", 1): "c72db9408a81483c0c7c162c89088cd659ab6bcc4e7d911fbbf0a0232f1fa6fc",
    }
    docs = {
        rel: parse((REPO_ROOT / rel).read_text(encoding="utf-8"), kind_of(REPO_ROOT / rel))
        for rel in ("examples/primjer.md", "examples/zadaca.tex")
    }
    for (rel, preset, seed), sha in expected.items():
        res = render_document(docs[rel], seed=seed, options=layout_preset(preset))
        assert hashlib.sha256(res.pdf).hexdigest() == sha, f"{rel} {preset} seed={seed}"
        assert res.layout is not None
        for p_idx, page in enumerate(res.pages):
            recorded = sum(len(b.strokes) for b in res.layout.blocks if b.page == p_idx)
            assert recorded == len(page.strokes), f"{rel} {preset} seed={seed} page={p_idx}"


# --------------------------------------------------------------------------
# Pure metric tests on hand-crafted layouts with known exact answers
# --------------------------------------------------------------------------


def test_group1_content_metrics_known_answers():
    clean = measure_content([], table_cells_source=6, table_cells_rendered=6)
    assert (clean.lost, clean.unknown, clean.raw, clean.scaled, clean.table_cells_diff) == (0, 0, 0, 0, 0)
    assert clean.strict_failures == 0

    issues = [
        Issue("lost", "a", "dropped", page=1),
        Issue("unknown", r"\foo", "unknown cmd", page=1),
        Issue("raw", r"\bad", "raw formula", page=2),
        Issue("scaled", "wide", "scaled to 50%", page=2),
        Issue("placeholder", "fig.png", "figure frame", page=2),
    ]
    dirty = measure_content(issues, table_cells_source=6, table_cells_rendered=5, unsupported_formulas=1)
    assert dirty.lost == 1
    assert dirty.unknown == 1
    assert dirty.raw == 1
    assert dirty.scaled == 1
    assert dirty.placeholder == 1
    assert dirty.strict_failures == 4  # placeholder is not strict
    assert dirty.table_cells_source == 6
    assert dirty.table_cells_rendered == 5
    assert dirty.table_cells_diff == 1


def test_group1_layout_table_detects_dropped_cell(synthetic_bank):
    """A table row with more cells than columns drops the extra cell; LayoutInfo detects it."""
    from deepcursive.doceval.metrics import content_from_result
    from deepcursive.document import Document, Table, TableCell, Text

    table = Table(
        rows=[[TableCell([Text("a")]), TableCell([Text("b")]), TableCell([Text("extra")])]],
        align=["l", "l"],
        widths=[None, None],
        vrules=[0, 0, 0],
        hrules=[0, 0],
        clines={},
    )
    res = render_document(Document([table]), seed=0, bank=synthetic_bank)
    cm = content_from_result(res)
    assert cm.table_cells_source == 3
    assert cm.table_cells_rendered == 2
    assert cm.table_cells_diff == 1


def test_group4_margin_violations_known_answers():
    from deepcursive.doceval.metrics import LayoutMetrics

    opt = LayoutOptions()
    top = (opt.first_row - 1.2) * opt.pitch
    bottom = opt.page_height - 0.5 * opt.pitch

    # 1. Strictly inside nominal margins -> 0 page-edge violations, 0% outside nominal margin.
    inside = np.array([[opt.text_left + 5.0, top + 10.0], [opt.text_right - 5.0, bottom - 10.0]])
    ok = measure_margins([Page([inside])], opt)
    assert ok.page_edge_violations == 0
    assert ok.outside_page == 0
    assert ok.min_page_edge_distance_pt >= 6.0
    assert ok.nominal_out_of_margin == 0
    assert ok.nominal_max_overshoot_pt == pytest.approx(0.0)
    assert ok.nominal_out_of_margin_ink_share == pytest.approx(0.0)

    # 2. Outside nominal margin (3.5 pt left of text_left), but well >= 6 pt from the page edge:
    #    passes hard threshold (page_edge_violations == 0); measured by soft nominal share & max overshoot.
    nom_out = np.array([[opt.text_left - 3.5, 100.0], [opt.text_left + 346.5, 100.0]])
    m_nom = measure_margins([Page([nom_out])], opt)
    assert m_nom.page_edge_violations == 0
    assert m_nom.outside_page == 0
    assert m_nom.min_page_edge_distance_pt == pytest.approx(opt.text_left - 3.5)
    assert m_nom.nominal_out_of_margin == 1
    assert m_nom.nominal_left_violations == 1
    assert m_nom.nominal_max_overshoot_pt == pytest.approx(3.5)
    assert m_nom.nominal_out_of_margin_ink_length_pt == pytest.approx(3.5)
    assert m_nom.total_ink_length_pt == pytest.approx(350.0)
    assert m_nom.nominal_out_of_margin_ink_share == pytest.approx(0.01)

    # 3. Closer than 6 pt to any PAGE edge (or outside page) -> hard violation on all 4 sides,
    #    and reports violating page and block when blocks are supplied.
    left_edge = np.array([[-1.0, 100.0], [50.0, 100.0]])  # also outside page (< 0)
    right_edge = np.array([[opt.page_width - 50.0, 100.0], [opt.page_width - 4.0, 100.0]])
    top_edge = np.array([[100.0, 3.0], [120.0, 25.0]])
    bot_edge = np.array([[100.0, opt.page_height - 25.0], [120.0, opt.page_height - 5.0]])
    blk_ok = _mk_block(0, "line", [[(opt.text_left - 3.5, 80.0), (opt.text_left + 50.0, 80.0)]])
    blk_bad = _mk_block(1, "line", [[(4.5, 100.0), (80.0, 100.0)]])

    m_edge = measure_margins(
        [Page([inside, left_edge, right_edge, top_edge, bot_edge])],
        opt,
        blocks=[blk_ok, blk_bad],
    )
    assert m_edge.page_edge_violations == 4
    assert m_edge.left_edge_violations == 1
    assert m_edge.right_edge_violations == 1
    assert m_edge.top_edge_violations == 1
    assert m_edge.bottom_edge_violations == 1
    assert m_edge.outside_page == 1
    assert m_edge.min_page_edge_distance_pt == pytest.approx(-1.0)
    assert m_edge.max_page_edge_intrusion_pt == pytest.approx(7.0)
    assert len(m_edge.violations) == 1
    assert (m_edge.violations[0].page, m_edge.violations[0].page_block_index, m_edge.violations[0].kind) == (2, 1, "line")
    assert m_edge.violations[0].sides == ("left",)
    assert m_edge.violations[0].min_page_edge_distance_pt == pytest.approx(4.5)
    assert m_edge.violations[0].max_intrusion_pt == pytest.approx(1.5)

    # 4. Soft threshold (> 2% of total ink outside nominal margin, still >= 6 pt from page edge)
    #    fails soft_passed while hard_passed remains True (never fails exit code).
    p_ref, _ = _synthetic_handwriting_page()
    short_heavy_out = np.array([[opt.text_left - 3.0, 100.0], [opt.text_left + 27.0, 100.0]])  # 3/30 = 10% > 2%
    m_soft_fail = measure_margins([Page([short_heavy_out])], opt)
    assert m_soft_fail.page_edge_violations == 0
    assert m_soft_fail.nominal_out_of_margin_ink_share == pytest.approx(0.10)
    assert m_soft_fail.nominal_max_overshoot_pt == pytest.approx(3.0)
    sr_soft_fail = evaluate_seed_metrics(
        seed=0,
        pages=1,
        content=measure_content([], 0, 0),
        layout=LayoutMetrics(
            margins=m_soft_fail,
            ink_overlaps=measure_ink_overlaps([]),
            overlaps=measure_overlaps([]),
            baselines=measure_baselines([3 * opt.pitch], opt.pitch),
        ),
        appearance=document_appearance_stats([p_ref], options=opt),
        repro_speed=measure_reproducibility_and_speed(b"a", b"a", 0.1, 1),
        targets=EvalTargets(),
    )
    assert sr_soft_fail.hard_passed is True
    assert sr_soft_fail.soft_passed is False

    # 5. Page-edge violation (< 6 pt from page edge) fails hard_passed.
    sr_hard_fail = evaluate_seed_metrics(
        seed=0,
        pages=1,
        content=measure_content([], 0, 0),
        layout=LayoutMetrics(
            margins=m_edge,
            ink_overlaps=measure_ink_overlaps([]),
            overlaps=measure_overlaps([]),
            baselines=measure_baselines([3 * opt.pitch], opt.pitch),
        ),
        appearance=document_appearance_stats([p_ref], options=opt),
        repro_speed=measure_reproducibility_and_speed(b"a", b"a", 0.1, 1),
        targets=EvalTargets(),
    )
    assert sr_hard_fail.hard_passed is False


def _mk_block(
    page: int,
    kind: str,
    strokes: list[list[tuple[float, float]]],
    *,
    role: str = "",
    group: str | None = None,
) -> PlacedBlock:
    arrs = tuple(np.asarray(s, dtype=np.float32) for s in strokes)
    pts = np.concatenate(arrs, axis=0)
    bbox = (float(pts[:, 0].min()), float(pts[:, 1].min()), float(pts[:, 0].max()), float(pts[:, 1].max()))
    return PlacedBlock(page, kind, bbox, strokes=arrs, role=role, group=group)


def test_group4_block_overlaps_known_answers():
    blocks = [
        PlacedBlock(0, "line", (40.0, 50.0, 200.0, 62.0)),
        PlacedBlock(0, "formula", (100.0, 58.0, 220.0, 80.0)),  # overlaps line by 100 x 4 pt -> HIT
        PlacedBlock(0, "cell", (200.0, 100.0, 250.0, 120.0)),
        PlacedBlock(0, "cell", (249.2, 100.0, 300.0, 120.0)),  # overlaps by 0.8 pt <= 1.0 pt -> OK
        PlacedBlock(1, "line", (40.0, 50.0, 200.0, 62.0)),  # different page -> OK
    ]
    ov = measure_overlaps(blocks, min_overlap_pt=1.0)
    assert ov.count == 1
    assert ov.max_overlap_pt == pytest.approx(4.0)
    ev = ov.events[0]
    assert ev.page == 1
    assert (ev.kind_a, ev.kind_b) == ("line", "formula")
    assert ev.overlap_x == pytest.approx(100.0)
    assert ev.overlap_y == pytest.approx(4.0)


def test_group4_ink_overlaps_touching_and_crossing():
    blocks = [
        # Pair 1: crossing segments (endpoints far apart, true intersection distance = 0.0 pt)
        _mk_block(0, "line", [[(10.0, 50.0), (50.0, 50.0)]]),
        _mk_block(0, "formula", [[(30.0, 40.0), (30.0, 60.0)]]),
        # Pair 2: parallel strokes 0.3 pt apart (< 0.5 pt -> violation)
        _mk_block(0, "cell", [[(100.0, 100.0), (140.0, 100.0)]]),
        _mk_block(0, "cell", [[(100.0, 100.3), (140.0, 100.3)]]),
        # Pair 3: strokes 0.8 pt apart (>= 0.5 pt -> OK)
        _mk_block(0, "footnote", [[(200.0, 200.0), (240.0, 200.0)]]),
        _mk_block(0, "figure", [[(200.0, 200.8), (240.0, 200.8)]]),
        # Different page -> never paired with page 0
        _mk_block(1, "line", [[(10.0, 50.0), (50.0, 50.0)]]),
    ]
    ink = measure_ink_overlaps(blocks, min_distance_pt=0.5, worst_k=5)
    assert ink.count == 2
    assert ink.min_distance_pt == pytest.approx(0.0, abs=1e-6)
    assert len(ink.violations) == 2
    assert (ink.violations[0].page, ink.violations[0].kind_a, ink.violations[0].kind_b) == (1, "line", "formula")
    assert ink.violations[0].distance_pt == pytest.approx(0.0, abs=1e-6)
    assert (ink.violations[1].kind_a, ink.violations[1].kind_b) == ("cell", "cell")
    assert ink.violations[1].distance_pt == pytest.approx(0.3, abs=1e-4)
    # Worst 5 is sorted ascending and includes the non-violating 0.8 pt pair third.
    assert len(ink.worst_pairs) == 5
    assert [p.distance_pt for p in ink.worst_pairs[:3]] == pytest.approx([0.0, 0.3, 0.8], abs=1e-4)
    assert all(ink.worst_pairs[i].distance_pt <= ink.worst_pairs[i + 1].distance_pt + 1e-9 for i in range(4))


def test_group4_bbox_overlap_without_ink_contact():
    """Lines packed by ink profile: bboxes overlap heavily, but strokes stay well apart."""
    # Line 1: body at y=50..56 with a left descender down to y=66 at x=20.
    line1 = _mk_block(0, "line", [[(20.0, 50.0), (20.0, 66.0)], [(20.0, 54.0), (200.0, 54.0)]])
    # Line 2: body at y=70 with a right ascender up to y=60 at x=180.
    # Bboxes overlap on x in [20, 200] (180 pt) and y in [60, 66] (6 pt),
    # while true minimum ink distance is between (20, 66) and (20, 70) = 4.0 pt!
    line2 = _mk_block(0, "line", [[(20.0, 70.0), (200.0, 70.0)], [(180.0, 60.0), (180.0, 74.0)]])

    bbox_ov = measure_overlaps([line1, line2], min_overlap_pt=1.0)
    assert bbox_ov.count == 1
    assert bbox_ov.max_overlap_pt == pytest.approx(6.0)

    ink_ov = measure_ink_overlaps([line1, line2], min_distance_pt=0.5)
    assert ink_ov.count == 0
    assert ink_ov.min_distance_pt == pytest.approx(4.0, abs=1e-4)

    # Hard threshold checks ink overlaps, so bbox-only overlap still passes hard & soft!
    opt = LayoutOptions()
    p, _ = _synthetic_handwriting_page()
    from deepcursive.doceval.metrics import LayoutMetrics

    sr = evaluate_seed_metrics(
        seed=0,
        pages=1,
        content=measure_content([], 0, 0),
        layout=LayoutMetrics(
            margins=measure_margins([Page()], opt),
            ink_overlaps=ink_ov,
            overlaps=bbox_ov,
            baselines=measure_baselines([3 * opt.pitch], opt.pitch),
        ),
        appearance=document_appearance_stats([p], options=opt),
        repro_speed=measure_reproducibility_and_speed(b"a", b"a", 0.1, 1),
        targets=EvalTargets(),
    )
    assert sr.hard_passed is True
    assert sr.soft_passed is True


def test_group4_ink_overlaps_intentional_exceptions():
    """Intentional pairs are exempted; unrelated collisions are still caught."""
    # 1. Table rule crossing a cell of the same table -> exempted.
    tbl_rule = _mk_block(0, "rule", [[(10.0, 20.0), (90.0, 20.0)]], role="table_rule", group="table:1")
    tbl_cell = _mk_block(0, "cell", [[(20.0, 15.0), (20.0, 25.0)]], group="table:1")
    # 2. Heading underline touching its heading line -> exempted.
    hdr_line = _mk_block(0, "line", [[(10.0, 50.0), (90.0, 50.0)]], group="heading:1")
    hdr_under = _mk_block(0, "rule", [[(10.0, 50.2), (90.0, 50.2)]], role="heading_underline", group="heading:1")
    # 3. \boxed frame touching its formula -> exempted.
    box_frame = _mk_block(0, "rule", [[(10.0, 80.0), (60.0, 80.0)]], role="boxed_frame", group="box:1")
    box_math = _mk_block(0, "formula", [[(30.0, 79.8), (30.0, 85.0)]], group="box:1")
    # 4. Footnote rule touching its footnote -> exempted.
    fn_rule = _mk_block(0, "rule", [[(10.0, 120.0), (80.0, 120.0)]], role="footnote_rule", group="fn:1")
    fn_text = _mk_block(0, "footnote", [[(15.0, 120.1), (40.0, 120.1)]], group="fn:1")

    assert is_intentional_overlap(tbl_rule, tbl_cell) is True
    assert is_intentional_overlap(hdr_line, hdr_under) is True
    assert is_intentional_overlap(box_frame, box_math) is True
    assert is_intentional_overlap(fn_rule, fn_text) is True

    exempt_only = measure_ink_overlaps(
        [tbl_rule, tbl_cell, hdr_line, hdr_under, box_frame, box_math, fn_rule, fn_text],
        min_distance_pt=0.5,
    )
    assert exempt_only.count == 0
    assert exempt_only.min_distance_pt > 20.0

    # Non-exempt collisions placed at separate x-ranges so each hits only its target rule:
    bad_line_tbl = _mk_block(0, "line", [[(40.0, 20.1), (55.0, 20.1)]])
    bad_line_fn = _mk_block(0, "line", [[(60.0, 119.9), (75.0, 119.9)]])
    assert is_intentional_overlap(tbl_rule, bad_line_tbl) is False
    assert is_intentional_overlap(fn_rule, bad_line_fn) is False
    # Different tables must NOT be exempted from each other.
    other_cell = _mk_block(0, "cell", [[(75.0, 18.0), (75.0, 22.0)]], group="table:2")
    assert is_intentional_overlap(tbl_rule, other_cell) is False

    flagged = measure_ink_overlaps(
        [tbl_rule, tbl_cell, bad_line_tbl, fn_rule, fn_text, bad_line_fn, other_cell],
        min_distance_pt=0.5,
    )
    assert flagged.count == 3


def test_group4_baseline_grid_deviation_known_answers(synthetic_bank):
    p = GRID_PITCH
    on_grid = [LineBaseline(0, "line", r * p, r * p, slope=0.01) for r in range(3, 13)]
    m_ok = measure_baselines(on_grid, p, max_deviation_ratio=0.15)
    assert m_ok.line_count == 10
    assert m_ok.within_limit_share == pytest.approx(1.0)
    assert m_ok.max_deviation_ratio == pytest.approx(0.0)
    assert m_ok.median_abs_slope_deg == pytest.approx(np.degrees(np.arctan(0.01)), abs=1e-4)
    assert m_ok.max_abs_slope_deg == pytest.approx(np.degrees(np.arctan(0.01)), abs=1e-4)

    shifted = [
        LineBaseline(0, "line", 3.0 * p, 3.0 * p, slope=0.0),
        LineBaseline(0, "line", 4.0 * p, 4.0 * p, slope=-0.005),
        LineBaseline(0, "line", 5.0 * p, 5.0 * p, slope=0.01),
        LineBaseline(0, "line", 6.25 * p, 6.0 * p, slope=0.02),
    ]
    m_bad = measure_baselines(shifted, p, max_deviation_ratio=0.15)
    assert m_bad.line_count == 4
    assert m_bad.within_limit_count == 3
    assert m_bad.within_limit_share == pytest.approx(0.75)
    assert m_bad.max_deviation_ratio == pytest.approx(0.25)
    assert m_bad.max_abs_slope_deg == pytest.approx(np.degrees(np.arctan(0.02)), abs=1e-4)

    # Slanted lines with zero baseline wobble must stay at 0 deviation at line start,
    # while line slope is reported separately.
    from deepcursive.document import Document, Paragraph, Text

    doc = Document([Paragraph([Text("Dugi redak teksta za provjeru nagiba i osnovne crte na početku retka. " * 4)])])
    opt = LayoutOptions(line_slant=0.02, baseline_wobble=0.0, margin_jitter=0.0)
    res = render_document(doc, seed=0, bank=synthetic_bank, options=opt)
    assert res.layout is not None
    bl = measure_baselines(res.layout.baselines, opt.pitch, max_deviation_ratio=0.15)
    assert bl.line_count >= 2
    assert bl.max_deviation_ratio == pytest.approx(0.0, abs=1e-9)
    assert bl.max_abs_slope_deg > 0.05


def _synthetic_handwriting_page(
    *,
    slant_deg: float = 15.0,
    letter_h: float = 8.0,
    letter_w: float = 4.0,
    letter_gap: float = 1.5,
    word_gap: float = 12.0,
    rows: tuple[int, ...] = (4, 6, 8, 10),
    words_per_line: int = 3,
    letters_per_word: int = 3,
) -> tuple[Page, float]:
    """Build a synthetic page of slanted rectangular glyphs with exact known geometry."""
    opt = LayoutOptions()
    p = opt.pitch
    dx_slant = letter_h * np.tan(np.deg2rad(slant_deg))
    strokes: list[np.ndarray] = []
    total_len = 0.0
    for r in rows:
        base_y = r * p
        x = opt.text_left + 10.0
        for w_idx in range(words_per_line):
            for l_idx in range(letters_per_word):
                # Slanted rectangle: bottom-left (x, base_y), top-left (x + dx_slant, base_y - letter_h)
                bl = np.array([x, base_y], dtype=np.float32)
                tl = np.array([x + dx_slant, base_y - letter_h], dtype=np.float32)
                tr = np.array([x + dx_slant + letter_w, base_y - letter_h], dtype=np.float32)
                br = np.array([x + letter_w, base_y], dtype=np.float32)
                # Two slanted vertical stems + top/bottom bars
                for seg in (np.vstack([tl, bl]), np.vstack([tr, br]), np.vstack([tl, tr]), np.vstack([bl, br])):
                    strokes.append(seg)
                    total_len += float(np.hypot(*(seg[1] - seg[0])))
                x += letter_w + letter_gap
            x -= letter_gap
            if w_idx < words_per_line - 1:
                x += word_gap
    return Page(strokes), total_len


def test_group5_appearance_stats_known_geometry_and_remarkable_roundtrip():
    page, total_len = _synthetic_handwriting_page(slant_deg=15.0, letter_h=8.0, word_gap=12.0, rows=(4, 6, 8, 10))
    opt = LayoutOptions()
    stats = page_appearance_stats(page, options=opt)

    assert stats.detected_lines == 4
    assert stats.slant_deg == pytest.approx(15.0, abs=1.0)
    assert stats.x_height_ratio == pytest.approx(8.0 / opt.pitch, abs=0.05)
    assert stats.ink_density == pytest.approx(
        total_len * STROKE_WIDTH / (PAGE_WIDTH * PAGE_HEIGHT), rel=1e-3
    )
    assert stats.word_gap_ratio == pytest.approx(12.0 / 8.0, abs=0.35)
    n_writable = opt.last_row - opt.first_row + 1
    assert stats.blank_line_ratio == pytest.approx(1.0 - 4 / n_writable, abs=1e-6)
    assert 0.1 < stats.line_fill < 0.8

    # Check opposite slant sign (-12 deg leans left).
    left_page, _ = _synthetic_handwriting_page(slant_deg=-12.0)
    left_stats = page_appearance_stats(left_page, options=opt)
    assert left_stats.slant_deg == pytest.approx(-12.0, abs=1.0)

    # Round-trip through PDF with faint grid + deepcursive.remarkable.extract_strokes:
    # the exact same Group 5 functions must work identically on PdfPage exports!
    pdf_bytes = render_pdf([page], width=PAGE_WIDTH, height=PAGE_HEIGHT, grid=GRID_PITCH)
    rm_pages = extract_strokes(pdf_bytes)
    assert len(rm_pages) == 1
    rm_stats = page_appearance_stats(rm_pages[0], options=opt)
    for key in APPEARANCE_KEYS:
        assert rm_stats.as_metric_dict()[key] == pytest.approx(
            stats.as_metric_dict()[key], abs=0.03, rel=0.03
        ), key


def test_group5_reference_stats_and_distances():
    p1, _ = _synthetic_handwriting_page(slant_deg=5.0, letter_h=7.0, rows=(4, 6, 8))
    p2, _ = _synthetic_handwriting_page(slant_deg=10.0, letter_h=8.0, rows=(4, 6, 8, 10))
    p3, _ = _synthetic_handwriting_page(slant_deg=15.0, letter_h=9.0, rows=(4, 6, 8, 10, 12))
    ref = compute_reference_stats([p1, p2, p3])
    assert ref["format"] == "deepcursive-reference-stats"
    assert ref["pages"] == 3
    assert ref["metrics"]["slant_deg"]["median"] == pytest.approx(10.0, abs=1.0)
    assert ref["metrics"]["slant_deg"]["range"] == pytest.approx(10.0, abs=1.5)

    # Page matching median -> distance ~0 (passes <= 2 ranges).
    near = compare_with_reference(document_appearance_stats([p2]), ref, max_ranges=2.0)
    assert near["slant_deg"].distance_ranges < 0.1
    assert near["slant_deg"].passed is True

    # Slant far outside (> 2 ranges away: 10 + 2.5 * 10 = 35 deg) -> fails soft threshold.
    far_metrics = {k: ref["metrics"][k]["median"] for k in APPEARANCE_KEYS}
    far_metrics["slant_deg"] = ref["metrics"]["slant_deg"]["median"] + 2.5 * ref["metrics"]["slant_deg"]["range"]
    far = compare_with_reference(far_metrics, ref, max_ranges=2.0)
    assert far["slant_deg"].distance_ranges == pytest.approx(2.5)
    assert far["slant_deg"].passed is False


def test_group6_reproducibility_speed_and_unmeasured_placeholders():
    same = measure_reproducibility_and_speed(b"%PDF-abc", b"%PDF-abc", render_seconds=1.5, pages=3)
    assert same.byte_identical is True
    assert same.seconds_per_page == pytest.approx(0.5)

    diff = measure_reproducibility_and_speed(b"%PDF-abc", b"%PDF-abd", render_seconds=5.0, pages=2)
    assert diff.byte_identical is False
    assert diff.seconds_per_page == pytest.approx(2.5)

    # Groups 2 & 3 are reported as "nije mjereno" and never fail hard_passed.
    opt = LayoutOptions()
    p, _ = _synthetic_handwriting_page()
    sr = evaluate_seed_metrics(
        seed=0,
        pages=1,
        content=measure_content([], 0, 0),
        layout=render_dummy_layout(opt),
        appearance=document_appearance_stats([p], options=opt),
        repro_speed=same,
        targets=EvalTargets(),
    )
    assert sr.hard_passed is True
    unmeasured_checks = [c for c in sr.checks if c.group in (2, 3)]
    assert len(unmeasured_checks) == 2
    assert all(c.value == "nije mjereno" and c.kind == "unmeasured" and c.passed is None for c in unmeasured_checks)


def render_dummy_layout(opt: LayoutOptions):
    from deepcursive.doceval.metrics import LayoutMetrics

    return LayoutMetrics(
        margins=measure_margins([Page()], opt),
        ink_overlaps=measure_ink_overlaps([]),
        overlaps=measure_overlaps([]),
        baselines=measure_baselines([3 * opt.pitch], opt.pitch),
    )


# --------------------------------------------------------------------------
# Anti-overfitting / invariance test (normal settings, real public doc)
# --------------------------------------------------------------------------


def test_invariance_to_filename_and_paragraph_order(tmp_path, synthetic_bank):
    """Under NORMAL LayoutOptions (slant, baseline wobble, margin jitter enabled),
    renaming a real public document yields identical metrics across Groups 1, 4, 5, and 6,
    and reordering its sections keeps all hard checks passing with matching Groups 1, 4, and 6.
    """
    orig_path = REPO_ROOT / "examples" / "primjer.md"
    orig_text = orig_path.read_text(encoding="utf-8")

    # 1. Exact copy of real public document under an unrelated filename, normal LayoutOptions.
    renamed_path = tmp_path / "nepoznati_dokument_8472.md"
    renamed_path.write_text(orig_text, encoding="utf-8")

    # 2. Reordered sections of the real public document, normal LayoutOptions.
    parts = orig_text.split("\n## ")
    assert len(parts) >= 4  # title + >= 3 sections
    reordered_text = parts[0] + "\n## " + "\n## ".join([parts[3], parts[1], parts[2], *parts[4:]])
    reordered_path = tmp_path / "permutirani_dokument_8472.md"
    reordered_path.write_text(reordered_text, encoding="utf-8")

    targets = load_targets(DEFAULT_TARGETS_PATH)
    rep_orig = evaluate_document(orig_path, targets=targets, seeds=(0, 1), bank=synthetic_bank)
    rep_renamed = evaluate_document(renamed_path, targets=targets, seeds=(0, 1), bank=synthetic_bank)
    rep_reordered = evaluate_document(reordered_path, targets=targets, seeds=(0, 1), bank=synthetic_bank)

    assert rep_orig.hard_passed is True
    assert rep_renamed.hard_passed is True
    assert rep_reordered.hard_passed is True

    for so, sr, sp in zip(rep_orig.seeds, rep_renamed.seeds, rep_reordered.seeds):
        # Verify normal LayoutOptions really exercised slant and margin jitter (not quiet mode).
        assert so.layout.baselines.max_abs_slope_deg > 0.01

        # Renamed real public document must be strictly identical across Groups 1, 4, 5, 6.
        assert so.hard_passed == sr.hard_passed is True
        assert so.soft_passed == sr.soft_passed
        assert (so.content.lost, so.content.unknown, so.content.raw, so.content.scaled, so.content.table_cells_diff) == (
            sr.content.lost, sr.content.unknown, sr.content.raw, sr.content.scaled, sr.content.table_cells_diff,
        )
        assert so.layout.margins.page_edge_violations == sr.layout.margins.page_edge_violations == 0
        assert so.layout.margins.nominal_out_of_margin_ink_share == pytest.approx(
            sr.layout.margins.nominal_out_of_margin_ink_share
        )
        assert so.layout.margins.nominal_max_overshoot_pt == pytest.approx(
            sr.layout.margins.nominal_max_overshoot_pt
        )
        assert so.layout.ink_overlaps.count == sr.layout.ink_overlaps.count == 0
        assert so.layout.overlaps.count == sr.layout.overlaps.count
        assert so.layout.baselines.within_limit_share == pytest.approx(sr.layout.baselines.within_limit_share)
        assert so.layout.baselines.max_abs_slope_deg == pytest.approx(sr.layout.baselines.max_abs_slope_deg)
        for key in APPEARANCE_KEYS:
            assert so.appearance.metrics[key] == pytest.approx(sr.appearance.metrics[key])
        assert so.repro_speed.byte_identical == sr.repro_speed.byte_identical is True
        assert so.repro_speed.pdf_bytes == sr.repro_speed.pdf_bytes

        # Reordered sections of the real public document under normal settings: Groups 1, 4, 6 pass equally.
        assert (sp.content.lost, sp.content.unknown, sp.content.raw, sp.content.scaled, sp.content.table_cells_diff) == (
            0, 0, 0, 0, 0,
        )
        assert sp.layout.margins.page_edge_violations == 0
        assert sp.layout.margins.outside_page == 0
        assert sp.layout.ink_overlaps.count == 0
        assert sp.layout.baselines.within_limit_share >= targets.min_baseline_within_limit_share
        assert sp.repro_speed.byte_identical is True
        assert sp.hard_passed is True


# --------------------------------------------------------------------------
# End-to-end scripts/eval.py CLI tests
# --------------------------------------------------------------------------


def test_eval_cli_pass_fail_reports_and_reference_stats(tmp_path, fake_default_bank):
    eval_mod = _load_eval_script()

    # Normal document with heading, paragraphs, inline/display math, diacritics, and table under normal settings.
    clean_md = tmp_path / "clean.md"
    clean_md.write_text(
        "# Primjer bilješke\n\n"
        "Normalan odlomak teksta s formulom $x + y = z$ i hrvatskim slovima č ć š ž đ.\n\n"
        "$$a = b + c$$\n\n"
        "| A | B |\n|---|---|\n| 1 | 2 |\n",
        encoding="utf-8",
    )
    out_clean = tmp_path / "out_clean"

    # Build a synthetic reference stats JSON
    ref_page, _ = _synthetic_handwriting_page()
    ref_json = tmp_path / "ref.json"
    ref_json.write_text(json.dumps(compute_reference_stats([ref_page])), encoding="utf-8")

    code = eval_mod.main([
        str(clean_md),
        "--targets", str(DEFAULT_TARGETS_PATH),
        "--out", str(out_clean),
        "--seeds", "0", "1",
        "--reference-stats", str(ref_json),
    ])
    assert code == 0
    report_json = out_clean / "report.json"
    report_md = out_clean / "report.md"
    assert report_json.is_file() and report_md.is_file()

    data = json.loads(report_json.read_text(encoding="utf-8"))
    assert data["hard_passed"] is True
    assert data["exit_code"] == 0
    assert len(data["documents"]) == 1
    assert [s["seed"] for s in data["documents"][0]["seeds"]] == [0, 1]
    s0 = data["documents"][0]["seeds"][0]
    assert s0["groups"]["2_formula_readability"]["label"] == "nije mjereno"
    assert s0["groups"]["3_text_readability"]["label"] == "nije mjereno"
    assert s0["groups"]["4_layout"]["margins"]["page_edge_violations"] == 0
    assert set(s0["groups"]["5_appearance"]["reference_distances"]) == set(APPEARANCE_KEYS)
    check_keys = {c["key"] for c in s0["checks"]}
    assert {
        "layout.page_edge_violations",
        "layout.out_of_nominal_margin_ink_share",
        "layout.out_of_nominal_margin_max_pt",
    } <= check_keys

    md_text = report_md.read_text(encoding="utf-8")
    assert "Evaluacija dokumenta" in md_text
    assert "PROLAZ" in md_text
    assert "nije mjereno" in md_text
    assert "| Skupina | Metrika | Vrijednost | Prag | Vrsta | Prolaz |" in md_text
    assert "tvrdi" in md_text and "meki" in md_text

    # Document with an unknown LaTeX command -> hard failure -> exit code 1.
    broken_tex = tmp_path / "broken.tex"
    broken_tex.write_text(r"\documentclass{article}\begin{document} Tekst \nepoznato{x}. \end{document}", encoding="utf-8")
    out_broken = tmp_path / "out_broken"
    code_bad = eval_mod.main([
        str(broken_tex),
        "--targets", str(DEFAULT_TARGETS_PATH),
        "--out", str(out_broken),
        "--seeds", "0",
    ])
    assert code_bad == 1
    bad_data = json.loads((out_broken / "report.json").read_text(encoding="utf-8"))
    assert bad_data["hard_passed"] is False
    assert bad_data["documents"][0]["seeds"][0]["groups"]["1_content"]["unknown"] == 1


def test_eval_cli_local_manifest_skip_and_require_all(tmp_path, fake_default_bank, monkeypatch, capsys):
    eval_mod = _load_eval_script()
    data_dir = tmp_path / "fake_data"
    data_dir.mkdir()
    monkeypatch.setenv("DEEPCURSIVE_DATA", str(data_dir))

    # 1. Repo eval/docs/local.yaml with absent $DEEPCURSIVE_DATA/eval-docs.yaml: 0 skipped, exit 0.
    out_empty = tmp_path / "out_empty"
    assert eval_mod.main([str(DEFAULT_DOCS_DIR / "local.yaml"), "--out", str(out_empty), "--seeds", "0"]) == 0
    assert json.loads((out_empty / "report.json").read_text(encoding="utf-8"))["skipped"] == []

    # 2. Repo eval/docs/local.yaml reads $DEEPCURSIVE_DATA/eval-docs.yaml when present.
    (data_dir / "eval-docs.yaml").write_text(
        "documents:\n  - path: dokumenti/does-not-exist.tex\n    name: missing-doc\n",
        encoding="utf-8",
    )

    # Without --require-all: missing local document is skipped with a message, exit 0.
    out_skip = tmp_path / "out_skip"
    code_skip = eval_mod.main([str(DEFAULT_DOCS_DIR / "local.yaml"), "--out", str(out_skip), "--seeds", "0"])
    assert code_skip == 0
    err = capsys.readouterr().err
    assert "preskočeno" in err and "does-not-exist.tex" in err

    # With --require-all: missing local document fails with exit code 1.
    out_req = tmp_path / "out_req"
    code_req = eval_mod.main([str(DEFAULT_DOCS_DIR / "local.yaml"), "--out", str(out_req), "--seeds", "0", "--require-all"])
    assert code_req == 1
    req_data = json.loads((out_req / "report.json").read_text(encoding="utf-8"))
    assert req_data["hard_passed"] is False
    assert len(req_data["skipped"]) == 1


def test_eval_cli_missing_explicit_file_returns_2(tmp_path, capsys):
    eval_mod = _load_eval_script()
    code = eval_mod.main([str(tmp_path / "no_such_file.md"), "--out", str(tmp_path / "out")])
    assert code == 2
    assert "error:" in capsys.readouterr().err


# --------------------------------------------------------------------------
# Dataset integration tests (@pytest.mark.data)
# --------------------------------------------------------------------------


@pytest.mark.data
def test_eval_public_reference_docs_with_dataset(tmp_path):
    """Both public reference documents pass all hard thresholds and exit code 0 for seeds 0 and 1 under normal settings."""
    eval_mod = _load_eval_script()
    out_dir = tmp_path / "public_cli"
    code = eval_mod.main([
        str(REPO_ROOT / "examples" / "zadaca.tex"),
        str(REPO_ROOT / "examples" / "primjer.md"),
        "--targets", str(DEFAULT_TARGETS_PATH),
        "--out", str(out_dir),
        "--seeds", "0", "1",
    ])
    assert code == 0

    json_path = out_dir / "report.json"
    md_path = out_dir / "report.md"
    assert json_path.is_file() and md_path.is_file()
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["hard_passed"] is True
    assert payload["exit_code"] == 0
    assert len(payload["documents"]) == 2
    for doc in payload["documents"]:
        assert doc["hard_passed"] is True
        assert [s["seed"] for s in doc["seeds"]] == [0, 1]
        for sr in doc["seeds"]:
            assert sr["hard_passed"] is True
            assert sr["groups"]["1_content"]["strict_failures"] == 0
            assert sr["groups"]["1_content"]["table_cells_diff"] == 0
            assert sr["groups"]["4_layout"]["margins"]["page_edge_violations"] == 0
            assert sr["groups"]["4_layout"]["margins"]["outside_page"] == 0
            assert sr["groups"]["4_layout"]["ink_overlaps"]["count"] == 0
            assert sr["groups"]["6_reproducibility_and_speed"]["byte_identical"] is True
            assert sr["groups"]["5_appearance"]["summary"]["ink_density"] > 0.0
            assert sr["groups"]["5_appearance"]["summary"]["x_height_ratio"] > 0.0
    assert "Evaluacija dokumenta" in md_path.read_text(encoding="utf-8")


@pytest.mark.data
def test_invariance_real_public_doc_renamed_with_dataset(tmp_path):
    """Renaming examples/primjer.md with real dataset and normal settings gives identical metrics and hard_passed=True."""
    orig = REPO_ROOT / "examples" / "primjer.md"
    renamed = tmp_path / "drugo_ime_dokumenta_42.md"
    renamed.write_text(orig.read_text(encoding="utf-8"), encoding="utf-8")

    targets = load_targets(DEFAULT_TARGETS_PATH)
    rep_a = evaluate_document(orig, targets=targets, seeds=(0, 1))
    rep_b = evaluate_document(renamed, targets=targets, seeds=(0, 1))
    assert rep_a.hard_passed is True
    assert rep_b.hard_passed is True
    for sa, sb in zip(rep_a.seeds, rep_b.seeds):
        assert sa.hard_passed == sb.hard_passed is True
        assert sa.layout.margins.page_edge_violations == sb.layout.margins.page_edge_violations == 0
        assert sa.layout.margins.nominal_out_of_margin_ink_share == pytest.approx(
            sb.layout.margins.nominal_out_of_margin_ink_share
        )
        assert sa.layout.margins.nominal_max_overshoot_pt == pytest.approx(
            sb.layout.margins.nominal_max_overshoot_pt
        )
        assert sa.layout.ink_overlaps.count == sb.layout.ink_overlaps.count == 0
        assert sa.repro_speed.pdf_bytes == sb.repro_speed.pdf_bytes
        for key in APPEARANCE_KEYS:
            assert sa.appearance.metrics[key] == pytest.approx(sb.appearance.metrics[key])
