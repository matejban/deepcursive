"""Tests for native reMarkable v6 (.rm) and .rmdoc export."""

from __future__ import annotations

import io
import json
import re
import sys
import xml.etree.ElementTree as ET
import zipfile
import zlib
from pathlib import Path
from uuid import UUID

import numpy as np
import pytest

from deepcursive import cli, render, rm
from deepcursive.pdf import PAGE_HEIGHT, PAGE_WIDTH, STROKE_WIDTH, Page, render_pdf
from deepcursive.render import parse, render_document

MD_SAMPLE = """# Naslov

Entropija $H(X) = -\\sum_{x} p(x) \\log_2 p(x)$ i čćšžđ.

$$C = B \\log_2\\left(1 + \\frac{S}{N}\\right)$$

- jedan
- dva
"""


@pytest.fixture
def fake_default_bank(monkeypatch, synthetic_bank):
    monkeypatch.setattr(render, "default_bank", lambda: synthetic_bank)
    return synthetic_bank


# --------------------------------------------------------------------------
# Coordinate and width conversion (no rmscene required)
# --------------------------------------------------------------------------


def test_coordinate_conversion_corners_and_inverse():
    pts = np.array(
        [
            [0.0, 0.0],
            [PAGE_WIDTH / 2.0, 0.0],
            [PAGE_WIDTH / 2.0, PAGE_HEIGHT / 2.0],
            [PAGE_WIDTH, PAGE_HEIGHT],
            [37.25, 118.4],
        ],
        dtype=np.float32,
    )
    rm_pts = rm.pt_to_rm(pts)
    assert rm_pts.dtype == np.float32
    np.testing.assert_allclose(rm_pts[0], [-702.0, 0.0], atol=1e-4)
    np.testing.assert_allclose(rm_pts[1], [0.0, 0.0], atol=1e-4)
    np.testing.assert_allclose(rm_pts[2], [0.0, 936.0], atol=1e-4)
    np.testing.assert_allclose(rm_pts[3], [702.0, 1872.0], atol=1e-4)

    back = rm.rm_to_pt(rm_pts)
    assert np.max(np.abs(back - pts)) < 1e-4


def test_stroke_width_matches_fineliner_medium_preset():
    thickness_scale, point_width = rm.stroke_width_to_rm(STROKE_WIDTH)
    assert thickness_scale == 2.0
    assert point_width == 16


# --------------------------------------------------------------------------
# Round-trip .rm v6 tests via rmscene
# --------------------------------------------------------------------------


def test_rm_page_roundtrip_order_layer_and_attributes():
    rmscene = pytest.importorskip("rmscene")
    from rmscene import scene_items as si

    strokes = [
        np.array([[10.0, 20.0], [30.5, 40.25], [80.0, 22.0]], dtype=np.float32),
        np.array([[222.5, 297.0], [250.0, 310.0]], dtype=np.float32),
        np.array([[400.0, 550.0]], dtype=np.float32),  # single-point dot
        np.empty((0, 2), dtype=np.float32),            # empty stroke skipped
        np.array([[445.0, 594.0], [0.0, 0.0]], dtype=np.float32),
    ]
    data = rm.render_rm_page(Page(strokes))
    assert data.startswith(b"reMarkable .lines file, version=6          ")

    blocks = list(rmscene.read_blocks(io.BytesIO(data)))
    assert all(not isinstance(b, rmscene.UnreadableBlock) for b in blocks)
    assert all(not b.extra_data for b in blocks)

    tree = rmscene.read_tree(io.BytesIO(data))
    layers = list(tree.root.children.values())
    assert len(layers) == 1
    assert isinstance(layers[0], si.Group)
    assert layers[0].label.value == "DeepCursive"

    lines = [item for item in tree.walk() if isinstance(item, si.Line)]
    assert len(lines) == 4  # empty stroke skipped

    for line in lines:
        assert line.tool == si.Pen.FINELINER_2
        assert line.color == si.PenColor.BLACK
        assert line.thickness_scale == pytest.approx(2.0)
        assert line.starting_length == 0.0
        for pt in line.points:
            assert pt.speed == rm.DEFAULT_SPEED
            assert pt.direction == rm.DEFAULT_DIRECTION
            assert pt.width == 16
            assert pt.pressure == rm.DEFAULT_PRESSURE

    # Compare coordinates and writing order after round-trip (< 0.05 pt tolerance).
    got = rm.read_rm_page(data)
    expected = [s for s in strokes if len(s) > 0]
    assert len(got) == len(expected)
    for orig, back in zip(expected, got, strict=True):
        if len(orig) == 1:
            assert len(back) == 2
            assert np.max(np.abs(back - orig[0])) < 0.05
        else:
            assert back.shape == orig.shape
            assert np.max(np.abs(back - orig)) < 0.05


def test_rendered_document_roundtrip_within_tolerance(synthetic_bank):
    pytest.importorskip("rmscene")

    result = render_document(parse(MD_SAMPLE, "markdown"), seed=5, bank=synthetic_bank)
    assert len(result.pages) >= 1
    for page in result.pages:
        rm_bytes = rm.render_rm_page(page)
        back_strokes = rm.read_rm_page(rm_bytes)
        non_empty = [s for s in page.strokes if len(s) > 0]
        assert len(back_strokes) == len(non_empty)
        max_err = 0.0
        for orig, back in zip(non_empty, back_strokes, strict=True):
            if len(orig) == 1:
                assert len(back) == 2
                err = float(np.max(np.abs(back - orig[0])))
            else:
                assert back.shape == orig.shape
                err = float(np.max(np.abs(back - orig)))
            max_err = max(max_err, err)
        assert max_err < 0.05


# --------------------------------------------------------------------------
# Empty page & multi-page .rmdoc structure
# --------------------------------------------------------------------------


def test_empty_page_rm_and_rmdoc():
    rmscene = pytest.importorskip("rmscene")
    from rmscene import scene_items as si

    rm_bytes = rm.render_rm_page(Page([]))
    tree = rmscene.read_tree(io.BytesIO(rm_bytes))
    layers = list(tree.root.children.values())
    assert len(layers) == 1 and layers[0].label.value == "DeepCursive"
    assert [item for item in tree.walk() if isinstance(item, si.Line)] == []
    assert rm.read_rm_page(rm_bytes) == []

    for pages in ([], [Page()]):
        archive = rm.render_rmdoc(pages, name="Empty")
        with zipfile.ZipFile(io.BytesIO(archive)) as zf:
            names = zf.namelist()
            content_files = [n for n in names if n.endswith(".content")]
            assert len(content_files) == 1
            doc_id = content_files[0].removesuffix(".content")
            content = json.loads(zf.read(f"{doc_id}.content"))
            assert content["pageCount"] == 1
            assert len(content["cPages"]["pages"]) == 1
            pid = content["cPages"]["pages"][0]["id"]
            assert f"{doc_id}/{pid}.rm" in names
            assert rm.read_rm_page(zf.read(f"{doc_id}/{pid}.rm")) == []


def test_multipage_rmdoc_archive_structure_and_determinism():
    pytest.importorskip("rmscene")

    p1 = Page([np.array([[10.0, 20.0], [50.0, 60.0]], dtype=np.float32)])
    p2 = Page([])  # empty middle page
    p3 = Page([np.array([[100.0, 120.0], [200.0, 220.0]], dtype=np.float32)])

    doc_id = "11111111-1111-4111-8111-111111111111"
    page_ids = [
        "22222222-2222-4222-8222-222222222221",
        "22222222-2222-4222-8222-222222222222",
        "22222222-2222-4222-8222-222222222223",
    ]
    author = UUID("33333333-3333-4333-8333-333333333333")
    kwargs = dict(
        name="Biljeske",
        grid=True,
        doc_id=doc_id,
        page_ids=page_ids,
        author_id=author,
        timestamp_ms=1700000000000,
    )
    a = rm.render_rmdoc([p1, p2, p3], **kwargs)
    b = rm.render_rmdoc([p1, p2, p3], **kwargs)
    assert a == b

    with zipfile.ZipFile(io.BytesIO(a)) as zf:
        expected_entries = {
            f"{doc_id}.content",
            f"{doc_id}.metadata",
            *(f"{doc_id}/{pid}.rm" for pid in page_ids),
        }
        assert set(zf.namelist()) == expected_entries

        content = json.loads(zf.read(f"{doc_id}.content"))
        metadata = json.loads(zf.read(f"{doc_id}.metadata"))

        assert content["formatVersion"] == 2
        assert content["fileType"] == "notebook"
        assert content["orientation"] == "portrait"
        assert content["pageCount"] == 3
        assert content["customZoomPageWidth"] == rm.RM_WIDTH
        assert content["customZoomPageHeight"] == rm.RM_HEIGHT
        assert content["cPages"]["lastOpened"]["value"] == page_ids[0]
        assert content["cPages"]["original"]["value"] == -1
        assert content["cPages"]["uuids"] == [{"first": str(author), "second": 1}]

        cpages = content["cPages"]["pages"]
        assert [p["id"] for p in cpages] == page_ids
        assert [p["idx"]["value"] for p in cpages] == ["ba", "bb", "bc"]
        assert all(p["template"]["value"] == "P Grid small" for p in cpages)

        rm_total = sum(len(zf.read(f"{doc_id}/{pid}.rm")) for pid in page_ids)
        assert content["sizeInBytes"] == str(rm_total)

        assert metadata == {
            "createdTime": "1700000000000",
            "lastModified": "1700000000000",
            "lastOpened": "1700000000000",
            "lastOpenedPage": 0,
            "parent": "",
            "pinned": False,
            "type": "DocumentType",
            "visibleName": "Biljeske",
        }

        assert len(rm.read_rm_page(zf.read(f"{doc_id}/{page_ids[0]}.rm"))) == 1
        assert len(rm.read_rm_page(zf.read(f"{doc_id}/{page_ids[1]}.rm"))) == 0
        assert len(rm.read_rm_page(zf.read(f"{doc_id}/{page_ids[2]}.rm"))) == 1


def test_rmdoc_zip_timestamps_are_deterministic_and_clamped_to_1980(monkeypatch):
    import time

    pytest.importorskip("rmscene")

    p1 = Page([np.array([[10.0, 20.0], [50.0, 60.0]], dtype=np.float32)])
    kwargs = dict(
        name="Determinism",
        doc_id="11111111-1111-4111-8111-111111111111",
        page_ids=["22222222-2222-4222-8222-222222222221"],
        author_id=UUID("33333333-3333-4333-8333-333333333333"),
        timestamp_ms=1700000000000,  # 2023-11-14 22:13:20 UTC
    )
    monkeypatch.setattr(time, "localtime", lambda *_a: time.struct_time((2024, 1, 2, 3, 4, 6, 1, 2, 0)))
    a = rm.render_rmdoc([p1], **kwargs)
    monkeypatch.setattr(time, "localtime", lambda *_a: time.struct_time((2026, 11, 20, 16, 5, 34, 4, 324, 0)))
    b = rm.render_rmdoc([p1], **kwargs)
    assert a == b
    with zipfile.ZipFile(io.BytesIO(a)) as zf:
        for info in zf.infolist():
            assert info.date_time == (2023, 11, 14, 22, 13, 20)
            assert info.compress_type == zipfile.ZIP_DEFLATED

    # Pre-1980 timestamps are clamped to 1980-01-01 00:00:00 UTC instead of raising ValueError.
    for old_ts in (0, -1_000_000):
        old_arch = rm.render_rmdoc([p1], **{**kwargs, "timestamp_ms": old_ts})
        with zipfile.ZipFile(io.BytesIO(old_arch)) as zf:
            for info in zf.infolist():
                assert info.date_time == (1980, 1, 1, 0, 0, 0)


def test_page_order_keys_strictly_increasing_past_650():
    keys = rm._page_order_keys(700)
    assert len(keys) == 700
    assert keys == sorted(keys)
    assert len(set(keys)) == 700


# --------------------------------------------------------------------------
# Missing optional dependency behavior
# --------------------------------------------------------------------------


def test_missing_rmscene_gives_clear_error_and_pdf_still_works(
    tmp_path, fake_default_bank, monkeypatch, capsys
):
    monkeypatch.setitem(sys.modules, "rmscene", None)
    monkeypatch.setitem(sys.modules, "rmscene.scene_items", None)
    monkeypatch.setitem(sys.modules, "rmscene.crdt_sequence", None)

    # Pure coordinate helpers must still work without rmscene.
    np.testing.assert_allclose(rm.pt_to_rm(np.array([[222.5, 0.0]])), [[0.0, 0.0]], atol=1e-4)

    with pytest.raises(rm.RmSceneUnavailable, match=r"deepcursive\[remarkable\]"):
        rm.render_rm_page(Page([]))
    with pytest.raises(rm.RmSceneUnavailable, match=r"deepcursive\[remarkable\]"):
        rm.render_rmdoc([Page([])])

    src = tmp_path / "notes.md"
    src.write_text("# Test\n\nTekst $x^2$.\n", encoding="utf-8")

    # PDF export still succeeds when rmscene is unavailable.
    pdf_out = tmp_path / "notes.pdf"
    assert cli.render_main([str(src), "-o", str(pdf_out)]) == 0
    assert pdf_out.read_bytes().startswith(b"%PDF")
    capsys.readouterr()

    # -o out.rmdoc fails cleanly with code 1.
    rm_out = tmp_path / "notes.rmdoc"
    assert cli.render_main([str(src), "-o", str(rm_out)]) == 1
    assert not rm_out.exists()
    err = capsys.readouterr().err
    assert "rmscene" in err and "deepcursive[remarkable]" in err

    # -o out.pdf --rmdoc out.rmdoc fails before writing a partial PDF.
    pdf_out2 = tmp_path / "notes2.pdf"
    assert cli.render_main([str(src), "-o", str(pdf_out2), "--rmdoc", str(rm_out)]) == 1
    assert not pdf_out2.exists()
    assert not rm_out.exists()
    assert "rmscene" in capsys.readouterr().err


# --------------------------------------------------------------------------
# CLI integration
# --------------------------------------------------------------------------


def test_cli_rmdoc_by_extension_and_alongside_pdf(tmp_path, fake_default_bank, capsys):
    pytest.importorskip("rmscene")

    src = tmp_path / "notes.md"
    src.write_text(MD_SAMPLE, encoding="utf-8")

    # Format chosen by .rmdoc extension alone.
    rm_only = tmp_path / "out" / "notes.rmdoc"
    assert cli.render_main([str(src), "-o", str(rm_only), "--seed", "2"]) == 0
    assert zipfile.is_zipfile(rm_only)
    err = capsys.readouterr().err
    assert str(rm_only) in err

    # PDF + --rmdoc together.
    pdf_out = tmp_path / "both.pdf"
    rm_both = tmp_path / "both.rmdoc"
    assert cli.main(["render", str(src), "-o", str(pdf_out), "--rmdoc", str(rm_both), "--seed", "2"]) == 0
    assert pdf_out.read_bytes().startswith(b"%PDF")
    assert zipfile.is_zipfile(rm_both)
    err = capsys.readouterr().err
    assert str(pdf_out) in err and str(rm_both) in err

    with zipfile.ZipFile(rm_both) as zf:
        content_name = [n for n in zf.namelist() if n.endswith(".content")][0]
        doc_id = content_name.removesuffix(".content")
        content = json.loads(zf.read(content_name))
        meta = json.loads(zf.read(f"{doc_id}.metadata"))
        assert meta["visibleName"] == "both"
        assert content["cPages"]["pages"][0]["template"]["value"] == "Blank"
        pid = content["cPages"]["pages"][0]["id"]
        assert len(rm.read_rm_page(zf.read(f"{doc_id}/{pid}.rm"))) > 10

    # Same path for -o and --rmdoc writes once cleanly.
    dup = tmp_path / "dup.rmdoc"
    assert cli.render_main([str(src), "-o", str(dup), "--rmdoc", str(dup)]) == 0
    assert capsys.readouterr().err.count("wrote ") == 1


def test_cli_rejects_identical_pdf_and_rmdoc_paths(tmp_path, fake_default_bank, capsys):
    src = tmp_path / "notes.md"
    src.write_text("# Test\n\nTekst.\n", encoding="utf-8")

    same = tmp_path / "same.pdf"
    assert cli.render_main([str(src), "-o", str(same), "--rmdoc", str(same)]) == 2
    assert not same.exists()
    err = capsys.readouterr().err
    assert "error:" in err and "--rmdoc" in err

    # Implicit default PDF output colliding with --rmdoc is also rejected.
    default_pdf = tmp_path / "notes.pdf"
    assert cli.render_main([str(src), "--rmdoc", str(default_pdf)]) == 2
    assert not default_pdf.exists()
    assert "--rmdoc" in capsys.readouterr().err


# --------------------------------------------------------------------------
# Geometry cross-check: rmc SVG conversion vs DeepCursive PDF streams
# --------------------------------------------------------------------------


def _pdf_strokes_per_page(pdf: bytes, page_height: float = PAGE_HEIGHT) -> list[list[np.ndarray]]:
    """Extract stroked polylines (in top-down pt coordinates) from DeepCursive PDF bytes."""
    pages: list[list[np.ndarray]] = []
    for match in re.finditer(rb"/Length (\d+) /Filter /FlateDecode >>\nstream\n", pdf):
        raw = zlib.decompress(pdf[match.end() : match.end() + int(match.group(1))]).decode("ascii")
        strokes: list[np.ndarray] = []
        current: list[tuple[float, float]] = []
        for line in raw.splitlines():
            parts = line.split()
            if len(parts) == 3 and parts[2] in ("m", "l"):
                current.append((float(parts[0]), page_height - float(parts[1])))
            elif line == "S" and current:
                strokes.append(np.array(current, dtype=np.float64))
                current = []
        pages.append(strokes)
    return pages


def _rmc_svg_strokes(rm_bytes: bytes) -> list[np.ndarray]:
    """Convert .rm bytes to SVG with rmc and map polyline coordinates back to DeepCursive pt."""
    import rmscene
    from rmc.exporters import svg as rmc_svg

    tree = rmscene.read_tree(io.BytesIO(rm_bytes))
    buf = io.StringIO()
    rmc_svg.tree_to_svg(tree, buf)
    root = ET.fromstring(buf.getvalue())
    ns = {"svg": "http://www.w3.org/2000/svg"}

    strokes: list[np.ndarray] = []
    for poly in root.findall(".//svg:polyline", ns):
        raw_pts = poly.attrib.get("points", "").strip().split()
        if not raw_pts:
            continue
        # rmc scales rm screen px by 72 / SCREEN_DPI; invert rmc's scale to screen px,
        # then map screen px back to DeepCursive page points.
        svg_xy = np.array([[float(c) for c in pair.split(",")] for pair in raw_pts], dtype=np.float64)
        rm_xy = svg_xy / rmc_svg.SCALE
        strokes.append(rm.rm_to_pt(rm_xy))
    return strokes


def test_rmc_svg_geometry_matches_pdf(synthetic_bank):
    pytest.importorskip("rmc")

    doc = parse(MD_SAMPLE, "markdown")
    result = render_document(doc, seed=3, bank=synthetic_bank)
    pdf_pages = _pdf_strokes_per_page(result.pdf)
    assert len(pdf_pages) == len(result.pages)

    for page, pdf_strokes in zip(result.pages, pdf_pages, strict=True):
        rm_bytes = rm.render_rm_page(page)
        svg_strokes = _rmc_svg_strokes(rm_bytes)
        assert len(svg_strokes) == len(pdf_strokes)

        # Overall bounding box comparison.
        pdf_all = np.concatenate(pdf_strokes, axis=0)
        svg_all = np.concatenate(svg_strokes, axis=0)
        np.testing.assert_allclose(svg_all.min(axis=0), pdf_all.min(axis=0), atol=0.05)
        np.testing.assert_allclose(svg_all.max(axis=0), pdf_all.max(axis=0), atol=0.05)

        # Compare start, midpoint, and end of every stroke (PDF thins points < 0.12 pt,
        # while endpoints are always kept; midpoints match within PDF thinning tolerance).
        for p_stroke, s_stroke in zip(pdf_strokes, svg_strokes, strict=True):
            np.testing.assert_allclose(s_stroke[0], p_stroke[0], atol=0.05)
            np.testing.assert_allclose(s_stroke[-1], p_stroke[-1], atol=0.05)
            p_mid = p_stroke[len(p_stroke) // 2]
            s_mid = s_stroke[len(s_stroke) // 2]
            # Nearest point on the unthinned SVG stroke to PDF midpoint is within 0.05 pt.
            dists = np.linalg.norm(s_stroke - p_mid, axis=1)
            assert float(dists.min()) < 0.05
            # And vice versa for SVG midpoint on PDF polyline vertices/segments.
            dists_rev = np.linalg.norm(p_stroke - s_mid, axis=1)
            assert float(dists_rev.min()) < 0.15


@pytest.mark.data
def test_primjer_md_rmdoc_roundtrip_and_rmc_geometry():
    pytest.importorskip("rmc")

    primjer = Path(__file__).resolve().parents[1] / "examples" / "primjer.md"
    result = render_document(parse(primjer.read_text(encoding="utf-8"), "markdown"), seed=0)
    archive = rm.render_rmdoc(result.pages, name="primjer")
    pdf_pages = _pdf_strokes_per_page(result.pdf)

    with zipfile.ZipFile(io.BytesIO(archive)) as zf:
        content_name = [n for n in zf.namelist() if n.endswith(".content")][0]
        doc_id = content_name.removesuffix(".content")
        content = json.loads(zf.read(content_name))
        pages_meta = content["cPages"]["pages"]
        assert len(pages_meta) == len(result.pages)

        for page, pmeta, pdf_strokes in zip(result.pages, pages_meta, pdf_pages, strict=True):
            rm_bytes = zf.read(f"{doc_id}/{pmeta['id']}.rm")
            back = rm.read_rm_page(rm_bytes)
            non_empty = [s for s in page.strokes if len(s) > 0]
            assert len(back) == len(non_empty)
            for orig, got in zip(non_empty, back, strict=True):
                if len(orig) == 1:
                    assert np.max(np.abs(got - orig[0])) < 0.05
                else:
                    assert np.max(np.abs(got - orig)) < 0.05

            svg_strokes = _rmc_svg_strokes(rm_bytes)
            assert len(svg_strokes) == len(pdf_strokes)
            pdf_all = np.concatenate(pdf_strokes, axis=0)
            svg_all = np.concatenate(svg_strokes, axis=0)
            np.testing.assert_allclose(svg_all.min(axis=0), pdf_all.min(axis=0), atol=0.05)
            np.testing.assert_allclose(svg_all.max(axis=0), pdf_all.max(axis=0), atol=0.05)
