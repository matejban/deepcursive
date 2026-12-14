"""Tests for hand-drawn *.sketch.json figures (validation, clipping, security, layout)."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest

from deepcursive.glyphs import GlyphWriter
from deepcursive.latex import parse_latex
from deepcursive.markdown import parse_markdown
from deepcursive.render import render_document, render_file
from deepcursive.sketch import (
    MAX_ROWS,
    MAX_SKETCH_BYTES,
    MIN_ROWS,
    SketchError,
    is_sketch_name,
    load_sketch,
    resolve_sketch_path,
    validate_spec,
)


def _sample_spec(**overrides) -> dict:
    spec = {
        "width": 0.8,
        "rows": 9,
        "xlim": [0, 1],
        "ylim": [0.8, 2.9],
        "xlabel": "$x$",
        "ylabel": "$y$",
        "xticks": [[0, "0"], [1, "1"]],
        "yticks": [[1, "1"], [2, "2"]],
        "series": [
            {
                "points": [[0.0, 1.0], [0.5, 1.65], [1.0, 2.72]],
                "dash": "solid",
                "label": "$y_0 = e^x$",
                "label_at": [0.55, 2.1],
            }
        ],
        "lines": [{"points": [[0.0, 2.0], [1.0, 2.0]], "dash": "dot"}],
        "points": [{"at": [0.0, 1.0], "label": "$y(0)=1$", "dx": 4, "dy": 4}],
        "texts": [{"at": [0.2, 2.5], "text": "gornji sloj"}],
        "arrows": [{"from": [0.2, 1.2], "to": [0.4, 1.5], "both": True}],
    }
    spec.update(overrides)
    return spec


def _writer(bank, seed: int = 0) -> GlyphWriter:
    return GlyphWriter(bank, style_seed=seed)


def _page_bounds(pages) -> tuple[float, float, float, float]:
    xs: list[np.ndarray] = []
    ys: list[np.ndarray] = []
    for p in pages:
        for s in p.strokes:
            if len(s):
                xs.append(s[:, 0])
                ys.append(s[:, 1])
    ax = np.concatenate(xs)
    ay = np.concatenate(ys)
    return float(ax.min()), float(ax.max()), float(ay.min()), float(ay.max())


def test_latex_sketch_draws_without_placeholder_and_is_deterministic(tmp_path: Path, synthetic_bank) -> None:
    (tmp_path / "plot.sketch.json").write_text(json.dumps(_sample_spec()), encoding="utf-8")
    tex = tmp_path / "doc.tex"
    tex.write_text(
        r"\begin{figure}\includegraphics{plot.sketch.json}\caption{Skica}\end{figure}",
        encoding="utf-8",
    )
    out1 = tmp_path / "out1.pdf"
    out2 = tmp_path / "out2.pdf"
    out3 = tmp_path / "out3.pdf"

    r1 = render_file(tex, out1, seed=0, writer=_writer(synthetic_bank, 0))
    r2 = render_file(tex, out2, seed=0, writer=_writer(synthetic_bank, 0))
    r3 = render_file(tex, out3, seed=7, writer=_writer(synthetic_bank, 7))

    assert r1.issues == []
    assert r1.strict_failures == []
    assert r1.pdf == r2.pdf
    assert r1.pdf != r3.pdf
    # Sketch produces many more strokes than the 3-stroke empty frame.
    assert len(r1.pages[0].strokes) > 30


def test_markdown_sketch_draws_without_placeholder_issue(tmp_path: Path, synthetic_bank) -> None:
    (tmp_path / "fig.sketch.json").write_text(json.dumps(_sample_spec()), encoding="utf-8")
    md = tmp_path / "doc.md"
    md.write_text("# Naslov\n\n![Skica grafa](fig.sketch.json)\n", encoding="utf-8")

    doc = parse_markdown(md.read_text(encoding="utf-8"))
    assert not any(getattr(b, "issue", None) for b in doc.blocks)

    res = render_file(md, tmp_path / "doc.pdf", seed=0, writer=_writer(synthetic_bank, 0))
    assert res.issues == []
    assert res.strict_failures == []
    assert len(res.pages[0].strokes) > 30


def test_non_sketch_image_keeps_placeholder_behavior(tmp_path: Path, synthetic_bank) -> None:
    tex = tmp_path / "doc.tex"
    tex.write_text(r"\begin{figure}\includegraphics{plain.png}\caption{Slika}\end{figure}", encoding="utf-8")
    res = render_file(tex, tmp_path / "doc.pdf", seed=0, writer=_writer(synthetic_bank, 0))
    assert [i.kind for i in res.issues] == ["placeholder"]
    assert res.strict_failures == []


def test_missing_sketch_reports_lost_and_fails_strict(tmp_path: Path, synthetic_bank) -> None:
    tex = tmp_path / "doc.tex"
    tex.write_text(r"\begin{figure}\includegraphics{missing.sketch.json}\end{figure}", encoding="utf-8")
    res = render_file(tex, tmp_path / "doc.pdf", seed=0, writer=_writer(synthetic_bank, 0))
    assert [i.kind for i in res.issues] == ["lost"]
    assert len(res.strict_failures) == 1
    assert "missing.sketch.json" in res.issues[0].source


def test_sketch_resolved_relative_to_document_not_cwd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, synthetic_bank
) -> None:
    doc_dir = tmp_path / "subdir"
    other_dir = tmp_path / "elsewhere"
    doc_dir.mkdir()
    other_dir.mkdir()
    (doc_dir / "rel.sketch.json").write_text(json.dumps(_sample_spec()), encoding="utf-8")
    tex = doc_dir / "hw.tex"
    tex.write_text(r"\begin{figure}\includegraphics{rel.sketch.json}\end{figure}", encoding="utf-8")

    # Change cwd away from doc_dir: parser stays pure, layout resolves relative to tex.parent.
    monkeypatch.chdir(other_dir)
    res = render_file(tex, tmp_path / "hw.pdf", seed=0, writer=_writer(synthetic_bank, 0))
    assert res.issues == []
    assert len(res.pages[0].strokes) > 30


def test_parser_is_pure_and_cwd_change_cannot_cause_silent_loss(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, synthetic_bank
) -> None:
    (tmp_path / "s.sketch.json").write_text(json.dumps(_sample_spec()), encoding="utf-8")
    other = tmp_path / "other"
    other.mkdir()

    monkeypatch.chdir(tmp_path)
    doc = parse_latex(r"\begin{figure}\includegraphics{s.sketch.json}\end{figure}")
    monkeypatch.chdir(other)

    # Without base_dir, sketch cannot read from disk and must report lost (never silent!).
    res_no_base = render_document(doc, seed=0, writer=_writer(synthetic_bank, 0))
    assert [i.kind for i in res_no_base.issues] == ["lost"]
    assert len(res_no_base.strict_failures) == 1

    # With explicit base_dir, sketch renders cleanly regardless of cwd.
    res_with_base = render_document(doc, seed=0, writer=_writer(synthetic_bank, 0), base_dir=tmp_path)
    assert res_with_base.issues == []


def test_path_traversal_absolute_and_symlink_escape_rejected(tmp_path: Path, synthetic_bank) -> None:
    outside = tmp_path / "outside"
    inside = tmp_path / "inside"
    outside.mkdir()
    inside.mkdir()
    secret = outside / "secret.sketch.json"
    secret.write_text(json.dumps(_sample_spec()), encoding="utf-8")

    with pytest.raises(SketchError, match="absolute"):
        resolve_sketch_path(str(secret), inside)
    with pytest.raises(SketchError, match="traversal"):
        resolve_sketch_path("../outside/secret.sketch.json", inside)
    with pytest.raises(SketchError, match="base_dir"):
        resolve_sketch_path("secret.sketch.json", None)

    link = inside / "escape.sketch.json"
    os.symlink(secret, link)
    with pytest.raises(SketchError, match="outside"):
        resolve_sketch_path("escape.sketch.json", inside)

    # End-to-end: traversal in document text fails cleanly with Issue("lost"), no crash.
    tex = inside / "doc.tex"
    tex.write_text(
        r"\begin{figure}\includegraphics{../outside/secret.sketch.json}\end{figure}",
        encoding="utf-8",
    )
    res = render_file(tex, inside / "doc.pdf", seed=0, writer=_writer(synthetic_bank, 0))
    assert [i.kind for i in res.issues] == ["lost"]
    assert len(res.strict_failures) == 1


def test_oversized_sketch_file_rejected(tmp_path: Path) -> None:
    big = tmp_path / "big.sketch.json"
    big.write_bytes(b" " * (MAX_SKETCH_BYTES + 16))
    with pytest.raises(SketchError, match="too large"):
        resolve_sketch_path("big.sketch.json", tmp_path)


@pytest.mark.parametrize(
    "raw_text",
    [
        "",
        "{not valid json",
        "[1, 2, 3]",
        json.dumps({"xlim": [1, 1]}),
        json.dumps({"ylim": [2, 2]}),
        json.dumps({"xlim": "ab"}),
        json.dumps({"series": [{"points": []}]}),
        json.dumps({"series": [{}]}),
        '{"series": [{"points": [[0, NaN], [1, 1]]}]}',
        '{"series": [{"points": [[0, Infinity], [1, 1]]}]}',
        json.dumps({"xticks": [0, 1]}),
        json.dumps({"rows": "nine"}),
        json.dumps({"rows": 0}),
        json.dumps({"rows": -4}),
        json.dumps({"texts": [{"at": [0.5, 0.5], "text": 5}]}),
        json.dumps({"lines": [{"points": [[0, 0]]}]}),
        json.dumps({"arrows": [{"from": [0, 0]}]}),
        json.dumps({"points": [{}]}),
        json.dumps({"width": -0.5}),
        json.dumps({"axes": "yes"}),
    ],
)
def test_malformed_sketches_never_crash_render_and_report_lost(
    tmp_path: Path, raw_text: str, synthetic_bank
) -> None:
    (tmp_path / "bad.sketch.json").write_text(raw_text, encoding="utf-8")
    tex = tmp_path / "doc.tex"
    tex.write_text(r"\begin{figure}\includegraphics{bad.sketch.json}\end{figure}", encoding="utf-8")

    res = render_file(tex, tmp_path / "doc.pdf", seed=0, writer=_writer(synthetic_bank, 0))
    assert len(res.pages) == 1
    assert [i.kind for i in res.issues] == ["lost"]
    assert len(res.strict_failures) == 1


def test_out_of_bounds_series_and_giant_values_are_clipped(tmp_path: Path, synthetic_bank) -> None:
    spec = {
        "width": 0.8,
        "rows": 8,
        "xlim": [0, 1],
        "ylim": [0.8, 2.9],
        "series": [
            {"points": [[0.0, 1.0], [1.0, 60.0]]},
            {"points": [[0.0, 1.0], [0.5, 20000.0], [1.0, 1.5]]},
        ],
        "lines": [{"points": [[-50.0, 1.5], [50.0, 1.5]], "dash": "dash"}],
        "arrows": [{"from": [0.5, 1.5], "to": [0.5, 500.0]}],
        "points": [{"at": [0.5, 99.0], "label": "outside"}],
    }
    (tmp_path / "clipped.sketch.json").write_text(json.dumps(spec), encoding="utf-8")
    tex = tmp_path / "doc.tex"
    tex.write_text(r"\begin{figure}\includegraphics{clipped.sketch.json}\end{figure}", encoding="utf-8")

    res = render_file(tex, tmp_path / "doc.pdf", seed=0, writer=_writer(synthetic_bank, 0))
    assert res.issues == []
    assert len(res.pages) == 1
    assert len(res.pdf) < 100_000  # bounded, never a multi-MB explosion
    xmin, xmax, ymin, ymax = _page_bounds(res.pages)
    assert xmin >= 0.0 and xmax <= 445.0
    assert ymin >= 0.0 and ymax <= 594.0


def test_rows_clamped_to_valid_range_and_fits_single_page(tmp_path: Path, synthetic_bank) -> None:
    spec = _sample_spec(rows=200)
    validated = validate_spec(spec)
    assert validated["rows"] == MAX_ROWS
    assert validate_spec(_sample_spec(rows=1))["rows"] == MIN_ROWS

    (tmp_path / "tall.sketch.json").write_text(json.dumps(spec), encoding="utf-8")
    tex = tmp_path / "doc.tex"
    tex.write_text(r"\begin{figure}\includegraphics{tall.sketch.json}\end{figure}", encoding="utf-8")
    res = render_file(tex, tmp_path / "doc.pdf", seed=0, writer=_writer(synthetic_bank, 0))
    assert len(res.pages) == 1
    _, _, ymin, ymax = _page_bounds(res.pages)
    assert ymin >= 0.0 and ymax <= 594.0


def test_xlabel_does_not_overflow_right_margin_or_collide_with_last_xtick(tmp_path: Path, synthetic_bank) -> None:
    spec = {
        "width": 1.0,
        "rows": 8,
        "xlim": [0, 100],
        "ylim": [0, 10],
        "xlabel": "$t$ [s]",
        "ylabel": "$y$",
        "xticks": [[0, "0"], [50, "50"], [100, "100"]],
        "yticks": [[0, "0"], [10, "10"]],
        "series": [{"points": [[0, 1], [100, 9]]}],
    }
    (tmp_path / "edge.sketch.json").write_text(json.dumps(spec), encoding="utf-8")
    tex = tmp_path / "doc.tex"
    tex.write_text(r"\begin{figure}\includegraphics{edge.sketch.json}\end{figure}", encoding="utf-8")
    res = render_file(tex, tmp_path / "doc.pdf", seed=0, writer=_writer(synthetic_bank, 0))
    assert res.issues == []
    opt = res.layout.options
    xmin, xmax, _, _ = _page_bounds(res.pages)
    assert xmin >= opt.text_left - 2.0
    assert xmax <= opt.text_right + 2.0


def test_origin_centered_axes_fig_width_fallback_and_escaped_dollar_labels(tmp_path: Path, synthetic_bank) -> None:
    spec = {
        "rows": 8,
        "xlim": [-2, 2],
        "ylim": [-2, 2],
        "origin": [0, 0],
        "xlabel": "$x$",
        "ylabel": "$y$",
        "xticks": [[-2, "-2"], [2, "2"]],
        "yticks": [[-2, "-2"], [2, "2"]],
        "series": [{"points": [[-2, -1], [0, 0], [2, 1]]}],
        "texts": [
            {"at": [-1, 1], "text": r"cijena 5\$ i $a+b$"},
            {"at": [0.5, -1], "text": "neparan $ znak"},
        ],
    }
    (tmp_path / "origin.sketch.json").write_text(json.dumps(spec), encoding="utf-8")
    tex = tmp_path / "doc.tex"
    tex.write_text(
        r"\begin{figure}\includegraphics[width=0.5\textwidth]{origin.sketch.json}\end{figure}",
        encoding="utf-8",
    )
    res = render_file(tex, tmp_path / "doc.pdf", seed=0, writer=_writer(synthetic_bank, 0))
    assert res.issues == []
    # Width from \includegraphics[width=0.5\textwidth] respected when spec omits "width".
    opt = res.layout.options
    xmin, xmax, _, _ = _page_bounds(res.pages)
    assert (xmax - xmin) <= 0.55 * opt.text_width + 4.0


def test_mcp_raw_dokument_cannot_read_sketch_files_from_disk(tmp_path: Path, synthetic_bank) -> None:
    from deepcursive import mcp_tools

    outside = tmp_path / "outside"
    inside = tmp_path / "inside"
    outside.mkdir()
    inside.mkdir()
    (inside / "s.sketch.json").write_text(json.dumps(_sample_spec()), encoding="utf-8")
    (outside / "secret.sketch.json").write_text(json.dumps(_sample_spec()), encoding="utf-8")

    # Raw dokument without a file path must not read *.sketch.json off disk; fails strict_ok.
    res = mcp_tools.napisi(
        dokument=f"![S]({inside / 's.sketch.json'})",
        izlaz=str(inside / "raw.pdf"),
        stil="generic",
        allowed_dirs=[str(inside)],
        output_dir=str(inside),
        bank=synthetic_bank,
    )
    assert Path(res["putanja"]).is_file()
    assert res["strict_ok"] is False

    # File-based putanja inside allowed_dirs CAN draw a sibling sketch cleanly.
    md_ok = inside / "ok.md"
    md_ok.write_text("![S](s.sketch.json)\n", encoding="utf-8")
    res_ok = mcp_tools.napisi(
        putanja=str(md_ok),
        izlaz=str(inside / "ok.pdf"),
        stil="generic",
        allowed_dirs=[str(inside)],
        output_dir=str(inside),
        bank=synthetic_bank,
    )
    assert res_ok["strict_ok"] is True
    assert res_ok["potezi"] > 30

    # File-based putanja trying '../outside/secret.sketch.json' is blocked (strict_ok False).
    md_esc = inside / "esc.md"
    md_esc.write_text("![S](../outside/secret.sketch.json)\n", encoding="utf-8")
    res_esc = mcp_tools.napisi(
        putanja=str(md_esc),
        izlaz=str(inside / "esc.pdf"),
        stil="generic",
        allowed_dirs=[str(inside)],
        output_dir=str(inside),
        bank=synthetic_bank,
    )
    assert res_esc["strict_ok"] is False


def test_is_sketch_name_handles_edge_inputs() -> None:
    assert is_sketch_name("a.sketch.json")
    assert is_sketch_name("sub/a.sketch.json")
    assert not is_sketch_name("")
    assert not is_sketch_name("a.png")
    assert not is_sketch_name("a\x00.sketch.json")
    assert not is_sketch_name("x" * 5000)


def test_load_sketch_rejects_non_finite_programmatically() -> None:
    with pytest.raises(SketchError):
        validate_spec({"series": [{"points": [[0.0, float("nan")]]}]})
    with pytest.raises(SketchError):
        validate_spec({"series": [{"points": [[0.0, float("inf")]]}]})
    with pytest.raises(SketchError):
        validate_spec({"rows": True})
    assert load_sketch is not None
