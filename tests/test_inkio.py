"""Tests for deepcursive.inkio: content detection and readers for PDF, .rm, .rmdoc, InkML, .xopp."""

from __future__ import annotations

import gzip
import io
import json
import struct
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest

from deepcursive import inkio, mathwriting
from deepcursive.inkio import (
    Document,
    InkFormatError,
    InkStroke,
    detect_format,
    read_ink,
    read_ink_bytes,
)
from deepcursive.paths import data_dir
from deepcursive.remarkable import PenStroke
from deepcursive.rm import RmSceneUnavailable

DATA_DIR = Path(__file__).resolve().parent / "data"


# --------------------------------------------------------------------------
# Content-based format detection (independent of file extension)
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "filename,expected",
    [
        ("sample_remarkable.pdf", "pdf"),
        ("sample_w3c.inkml", "inkml"),
        ("sample_notes.xopp", "xopp"),
        ("sample_page.rm", "rm"),
        ("sample_notebook.rmdoc", "rmdoc"),
    ],
)
def test_detect_format_by_content_ignoring_extension(filename, expected, tmp_path):
    raw = (DATA_DIR / filename).read_bytes()
    assert detect_format(raw) == expected

    # Copy with a misleading .bin extension; read_ink must still detect by content.
    renamed = tmp_path / "mystery.bin"
    renamed.write_bytes(raw)
    if expected in ("rm", "rmdoc"):
        pytest.importorskip("rmscene")
    doc = read_ink(renamed)
    assert isinstance(doc, Document)
    assert doc.format == expected
    assert doc.num_strokes > 0


def test_detect_format_errors_and_gzipped_inkml():
    with pytest.raises(InkFormatError):
        detect_format(b"")
    with pytest.raises(InkFormatError):
        detect_format(b"plain text not ink")

    # Random ZIP that is not an .rmdoc archive.
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("hello.txt", "world")
    with pytest.raises(InkFormatError):
        detect_format(buf.getvalue())

    # Gzipped InkML is detected as inkml and parsed transparently.
    gz_inkml = gzip.compress((DATA_DIR / "sample_w3c.inkml").read_bytes())
    assert detect_format(gz_inkml) == "inkml"
    doc = read_ink_bytes(gz_inkml)
    assert doc.format == "inkml" and doc.num_strokes == 3

    # Uncompressed Xournal XML is also detected as xopp.
    plain_xopp = gzip.decompress((DATA_DIR / "sample_notes.xopp").read_bytes())
    assert detect_format(plain_xopp) == "xopp"
    doc2 = read_ink_bytes(plain_xopp)
    assert doc2.format == "xopp" and len(doc2.pages) == 2


# --------------------------------------------------------------------------
# 1. reMarkable vector PDF
# --------------------------------------------------------------------------


def test_read_pdf_fixture():
    doc = read_ink(DATA_DIR / "sample_remarkable.pdf")
    assert doc.format == "pdf"
    assert len(doc.pages) == 1
    pg = doc.pages[0]
    assert pg.unit == "pt"
    assert (pg.width, pg.height) == (200.0, 100.0)
    # 3 pen strokes kept; 2 thin grid lines (0.3 pt) and 1 translucent highlighter dropped.
    assert len(pg.strokes) == 3
    assert all(isinstance(s, InkStroke) and isinstance(s, PenStroke) for s in pg.strokes)
    assert all(s.is_ink() for s in pg.strokes)
    # y flipped from PDF bottom-up (80 -> 20, 70 -> 30).
    np.testing.assert_allclose(pg.strokes[0].points, [[10, 20], [20, 20], [20, 30]])

    # With min_width=0 and only_ink=False, grid and highlighter are retained with metadata.
    doc_all = read_ink(DATA_DIR / "sample_remarkable.pdf", min_width=0.0, only_ink=False)
    assert doc_all.num_strokes == 6
    hl = [s for s in doc_all.all_strokes() if s.tool == "highlighter"]
    assert len(hl) == 1 and not hl[0].is_ink() and hl[0].alpha == pytest.approx(0.3)


# --------------------------------------------------------------------------
# 2. General W3C InkML 1.0
# --------------------------------------------------------------------------


def test_read_w3c_inkml_fixture():
    doc = read_ink(DATA_DIR / "sample_w3c.inkml")
    assert doc.format == "inkml"
    assert doc.annotations["writer"] == "synthetic-w1"
    assert doc.annotations["truth"] == "a + b"
    assert len(doc.pages) == 1
    pg = doc.pages[0]
    assert pg.unit == "pt"  # converted from mm -> pt
    # t0 (pen), t2, t3 (inside traceGroup '+'); t1 (transparency=0.7) filtered by only_ink=True.
    assert len(pg.strokes) == 3

    mm_to_pt = 72.0 / 25.4
    s0 = pg.strokes[0]
    # t0: "0 10 20 512, '10 '2 '0 !768, * '2 '1 *" -> T=[0, 10, 20] ms, X=[10, 12, 14] mm, Y=[20, 20, 21] mm
    np.testing.assert_allclose(
        s0.points,
        np.array([[10.0, 20.0], [12.0, 20.0], [14.0, 21.0]]) * mm_to_pt,
        atol=1e-6,
    )
    np.testing.assert_allclose(s0.timestamps, [0.0, 0.01, 0.02], atol=1e-9)
    np.testing.assert_allclose(s0.pressure, [0.5, 0.75, 0.75], atol=1e-6)
    assert s0.color == pytest.approx((0.0, 0.0, 1.0))
    assert s0.width == pytest.approx(0.5 * mm_to_pt)
    # Linked via <traceView traceDataRef="#t0"/>
    assert s0.group == "a"
    assert s0.annotations["truth"] == "a"

    # t2 and t3 inherit <traceGroup xml:id="g_plus"> truth='+'
    assert pg.strokes[1].group == "+"
    assert pg.strokes[2].group == "+"
    np.testing.assert_allclose(pg.strokes[1].points[0], [72.0, 20.0 * mm_to_pt], atol=1e-5)

    # With only_ink=False, the semi-transparent yellow highlighter stroke is included.
    doc_all = read_ink(DATA_DIR / "sample_w3c.inkml", only_ink=False)
    assert doc_all.num_strokes == 4
    t1 = doc_all.pages[0].strokes[1]
    assert t1.alpha == pytest.approx(0.3)
    assert not t1.is_ink()


def test_inkml_second_difference_and_negative_y_orientation():
    xml = b"""<ink xmlns="http://www.w3.org/2003/InkML">
      <traceFormat>
        <channel name="X" type="decimal" units="in"/>
        <channel name="Y" type="decimal" units="in" orientation="-ve"/>
      </traceFormat>
      <trace>1 2, '0.5 '0.25, "0.5 "0.25, * *</trace>
    </ink>"""
    doc = read_ink_bytes(xml)
    (s,) = doc.pages[0].strokes
    # X: 1, 1.5 (v=0.5), 2.5 (a=0.5 -> v=1.0), 4.0 (repeat a=0.5 -> v=1.5)
    # Y (raw): 2, 2.25 (v=0.25), 2.75 (a=0.25 -> v=0.5), 3.5 (repeat a=0.25 -> v=0.75); negated by orientation="-ve"
    expected_in = np.array([[1.0, -2.0], [1.5, -2.25], [2.5, -2.75], [4.0, -3.5]])
    np.testing.assert_allclose(s.points, expected_in * 72.0, atol=1e-6)
    assert doc.pages[0].unit == "pt"
    assert doc.pages[0].width == pytest.approx(3.0 * 72.0)
    assert doc.pages[0].height == pytest.approx(1.5 * 72.0)


def test_inkml_missing_x_or_y_channel_raises():
    # Finding 1: traceFormat without Y (e.g. X, T) or without X must raise InkFormatError,
    # never silently alias T or F as X/Y.
    xml_no_y = b"""<ink xmlns="http://www.w3.org/2003/InkML">
      <traceFormat>
        <channel name="X" type="decimal" units="pt"/>
        <channel name="T" type="decimal" units="s"/>
      </traceFormat>
      <trace>1 5, 2 6</trace>
    </ink>"""
    with pytest.raises(InkFormatError, match="X and Y"):
        read_ink_bytes(xml_no_y)

    xml_no_x = b"""<ink xmlns="http://www.w3.org/2003/InkML">
      <traceFormat>
        <channel name="Y" type="decimal" units="pt"/>
        <channel name="F" type="decimal"/>
      </traceFormat>
      <trace>1 5, 2 6</trace>
    </ink>"""
    with pytest.raises(InkFormatError, match="X and Y"):
        read_ink_bytes(xml_no_x)


def test_inkml_himetric_resolution_canvas_transform_and_unknown_unit_warning():
    # Finding 2a: himetric (0.01 mm = 72/2540 pt -> 2540 himetric = 72 pt).
    xml_himetric = b"""<ink xmlns="http://www.w3.org/2003/InkML">
      <traceFormat>
        <channel name="X" type="integer" units="himetric"/>
        <channel name="Y" type="integer" units="himetric"/>
      </traceFormat>
      <trace>2540 5080, 1270 2540</trace>
    </ink>"""
    doc_hi = read_ink_bytes(xml_himetric)
    assert doc_hi.pages[0].unit == "pt"
    np.testing.assert_allclose(doc_hi.pages[0].strokes[0].points, [[72.0, 144.0], [36.0, 72.0]], atol=1e-5)

    # Finding 2b: dev units with <channelProperty name="resolution" .../>.
    xml_res = b"""<ink xmlns="http://www.w3.org/2003/InkML">
      <traceFormat>
        <channel name="X" type="integer" units="dev">
          <channelProperty name="resolution" value="100" units="1/mm"/>
        </channel>
        <channel name="Y" type="integer" units="dev">
          <channelProperty name="resolution" value="1000" units="1/in"/>
        </channel>
      </traceFormat>
      <trace>2540 1000, 5080 2000</trace>
    </ink>"""
    doc_res = read_ink_bytes(xml_res)
    assert doc_res.pages[0].unit == "pt"
    np.testing.assert_allclose(doc_res.pages[0].strokes[0].points, [[72.0, 72.0], [144.0, 144.0]], atol=1e-5)

    # Finding 2c: <canvasTransform> with affine <matrix>.
    xml_ct = b"""<ink xmlns="http://www.w3.org/2003/InkML">
      <traceFormat>
        <channel name="X" type="decimal" units="dev"/>
        <channel name="Y" type="decimal" units="dev"/>
      </traceFormat>
      <canvasTransform xml:id="ct1">
        <mapping type="affine">
          <matrix>0.5 0 10, 0 0.25 20</matrix>
        </mapping>
      </canvasTransform>
      <trace>100 200, 200 400</trace>
    </ink>"""
    doc_ct = read_ink_bytes(xml_ct)
    assert doc_ct.pages[0].unit == "pt"
    np.testing.assert_allclose(doc_ct.pages[0].strokes[0].points, [[60.0, 70.0], [110.0, 120.0]], atol=1e-5)

    # Finding 2d: unknown units must warn and not silently claim unit="pt".
    xml_unk = b"""<ink xmlns="http://www.w3.org/2003/InkML">
      <traceFormat>
        <channel name="X" type="decimal" units="furlongs"/>
        <channel name="Y" type="decimal" units="furlongs"/>
      </traceFormat>
      <trace>1 2, 3 4</trace>
    </ink>"""
    with pytest.warns(UserWarning, match="furlongs"):
        doc_unk = read_ink_bytes(xml_unk)
    assert doc_unk.pages[0].unit == "furlongs"

    # Finding 2e: <canvasTransform> declared before <traceFormat> and referenced via contextRef on <traceGroup>.
    xml_ct_ctx = b"""<ink xmlns="http://www.w3.org/2003/InkML">
      <definitions>
        <canvasTransform xml:id="ct_scale">
          <mapping type="affine"><matrix>2 0 5, 0 3 1</matrix></mapping>
        </canvasTransform>
        <context xml:id="ctx_scaled" canvasTransformRef="#ct_scale"/>
      </definitions>
      <canvasTransform xml:id="ct_root">
        <mapping type="affine"><matrix>1 0 10, 0 1 20</matrix></mapping>
      </canvasTransform>
      <traceFormat>
        <channel name="X" type="decimal" units="dev"/>
        <channel name="Y" type="decimal" units="dev"/>
      </traceFormat>
      <trace>1 2, 3 4</trace>
      <traceGroup contextRef="#ctx_scaled">
        <trace>1 2, 3 4</trace>
      </traceGroup>
    </ink>"""
    doc_ctx = read_ink_bytes(xml_ct_ctx)
    assert len(doc_ctx.pages[0].strokes) == 2
    np.testing.assert_allclose(doc_ctx.pages[0].strokes[0].points, [[11.0, 22.0], [13.0, 24.0]], atol=1e-5)
    np.testing.assert_allclose(doc_ctx.pages[0].strokes[1].points, [[7.0, 7.0], [11.0, 13.0]], atol=1e-5)


# --------------------------------------------------------------------------
# 3. Xournal++ .xopp
# --------------------------------------------------------------------------


def test_read_xopp_fixture():
    doc = read_ink(DATA_DIR / "sample_notes.xopp")
    assert doc.format == "xopp"
    assert doc.annotations["title"] == "Synthetic Notes"
    assert doc.annotations["creator"] == "DeepCursive synthetic"
    assert len(doc.pages) == 2

    p0, p1 = doc.pages
    assert (p0.width, p0.height) == (445.0, 594.0)
    # Page 0 has 3 pen strokes (2 on Writing + 1 on Notes); highlighter & eraser filtered out.
    assert len(p0.strokes) == 3
    np.testing.assert_allclose(p0.strokes[0].points, [[20, 40], [30, 40], [30, 50]])
    assert p0.strokes[0].annotations["layer"] == "Writing"
    assert p0.strokes[0].pressure is None

    # Stroke 1 has variable pressure widths "2.0 1.0 2.0 1.5" -> base=2.0, normalized=[0.5, 1.0, 0.75]
    assert p0.strokes[1].width == pytest.approx(2.0)
    assert p0.strokes[1].color == pytest.approx((0.0, 0.0, 1.0))
    np.testing.assert_allclose(p0.strokes[1].pressure, [0.5, 1.0, 0.75], atol=1e-6)

    # Stroke 2 on Notes layer has named color "red"
    assert p0.strokes[2].color == pytest.approx((1.0, 0.0, 0.0))
    assert p0.strokes[2].annotations["layer"] == "Notes"

    # Page 1 has 1 pen stroke.
    assert len(p1.strokes) == 1

    # With only_ink=False, highlighter and eraser are preserved as non-ink.
    doc_all = read_ink(DATA_DIR / "sample_notes.xopp", only_ink=False)
    assert len(doc_all.pages[0].strokes) == 5
    tools = [s.tool for s in doc_all.pages[0].strokes]
    assert tools == ["pen", "pen", "highlighter", "eraser", "pen"]
    assert not doc_all.pages[0].strokes[2].is_ink()
    assert not doc_all.pages[0].strokes[3].is_ink()


def test_xopp_skips_hidden_layer():
    # Finding 6: layer with visible="false" must be ignored.
    xml = b"""<?xml version="1.0" standalone="no"?>
    <xournal creator="test" fileversion="4">
      <page width="445" height="594">
        <layer name="Hidden" visible="false">
          <stroke tool="pen" color="black" width="1.5">10 10 20 20</stroke>
        </layer>
        <layer name="Shown" visible="true">
          <stroke tool="pen" color="black" width="1.5">30 40 50 60</stroke>
        </layer>
      </page>
    </xournal>"""
    doc = read_ink_bytes(xml)
    assert len(doc.pages) == 1
    assert len(doc.pages[0].strokes) == 1
    np.testing.assert_allclose(doc.pages[0].strokes[0].points, [[30.0, 40.0], [50.0, 60.0]])


# --------------------------------------------------------------------------
# 4. reMarkable .rm and .rmdoc
# --------------------------------------------------------------------------


def test_read_rm_and_rmdoc_fixtures():
    pytest.importorskip("rmscene")

    doc_rm = read_ink(DATA_DIR / "sample_page.rm")
    assert doc_rm.format == "rm"
    assert len(doc_rm.pages) == 1
    assert len(doc_rm.pages[0].strokes) == 3
    np.testing.assert_allclose(doc_rm.pages[0].strokes[0].points, [[20, 40], [35, 40], [35, 50]], atol=0.05)
    assert doc_rm.pages[0].strokes[0].pressure is not None
    assert doc_rm.pages[0].strokes[0].annotations.get("layer") == "DeepCursive"

    doc_rmdoc = read_ink(DATA_DIR / "sample_notebook.rmdoc")
    assert doc_rmdoc.format == "rmdoc"
    assert doc_rmdoc.annotations.get("title") == "Synthetic Notebook"
    assert len(doc_rmdoc.pages) == 2
    assert len(doc_rmdoc.pages[0].strokes) == 3
    assert len(doc_rmdoc.pages[1].strokes) == 1
    np.testing.assert_allclose(doc_rmdoc.pages[1].strokes[0].points, [[30, 60], [60, 60], [60, 72]], atol=0.05)


def test_read_rm_legacy_v5_without_rmscene(monkeypatch):
    # Legacy v5 binary .rm works even when rmscene is unavailable.
    monkeypatch.setitem(sys.modules, "rmscene", None)
    header = b"reMarkable .lines file, version=5          "
    assert len(header) == 43
    buf = bytearray(header)
    buf += struct.pack("<i", 1)  # 1 layer
    buf += struct.pack("<i", 1)  # 1 stroke
    buf += struct.pack("<iiifii", 4, 0, 0, 2.0, 0, 2)  # fineliner, black, width 2, 2 points
    buf += struct.pack("<ffffff", 140.4, 187.2, 1.0, 0.0, 4.0, 0.5)
    buf += struct.pack("<ffffff", 280.8, 374.4, 1.0, 0.0, 4.0, 0.8)

    doc = read_ink_bytes(bytes(buf))
    assert doc.format == "rm"
    assert len(doc.pages) == 1 and len(doc.pages[0].strokes) == 1
    s = doc.pages[0].strokes[0]
    np.testing.assert_allclose(s.points, [[44.5, 59.4], [89.0, 118.8]], atol=1e-3)
    np.testing.assert_allclose(s.pressure, [0.5, 0.8], atol=1e-5)


def test_read_rm_v6_missing_rmscene_gives_clear_error(monkeypatch):
    monkeypatch.setitem(sys.modules, "rmscene", None)
    monkeypatch.setitem(sys.modules, "rmscene.scene_items", None)
    monkeypatch.setitem(sys.modules, "rmscene.crdt_sequence", None)

    with pytest.raises(RmSceneUnavailable, match=r"deepcursive\[remarkable\]"):
        read_ink(DATA_DIR / "sample_page.rm")
    with pytest.raises(RmSceneUnavailable, match=r"deepcursive\[remarkable\]"):
        read_ink(DATA_DIR / "sample_notebook.rmdoc")


def test_rmdoc_respects_page_order_and_skips_deleted_pages():
    pytest.importorskip("rmscene")

    raw_rm = (DATA_DIR / "sample_page.rm").read_bytes()
    doc_id = "dddddddd-dddd-4ddd-8ddd-dddddddddddd"
    content = {
        "cPages": {
            "pages": [
                {"id": "p_second", "idx": {"value": "bb"}},
                {"id": "p_deleted", "idx": {"value": "bc"}, "deleted": {"value": 1}},
                {"id": "p_first", "idx": {"value": "ba"}},
            ]
        },
        "orientation": "portrait",
    }
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr(f"{doc_id}.content", json.dumps(content))
        zf.writestr(f"{doc_id}/p_second.rm", raw_rm)
        zf.writestr(f"{doc_id}/p_deleted.rm", raw_rm)
        # p_first has no .rm file -> empty page
    doc = read_ink_bytes(buf.getvalue())
    assert doc.format == "rmdoc"
    assert len(doc.pages) == 2
    assert len(doc.pages[0].strokes) == 0  # p_first ("ba")
    assert len(doc.pages[1].strokes) == 3  # p_second ("bb")


def test_rmdoc_landscape_rotates_points_and_paper_pro_dimensions():
    pytest.importorskip("rmscene")
    from deepcursive import rm
    from deepcursive.pdf import Page

    # 1. Landscape rotation: draw a 40x40 pt square in portrait coordinates [100..140, 200..240].
    square_pt = np.array([[100.0, 200.0], [140.0, 200.0], [140.0, 240.0], [100.0, 240.0]], dtype=np.float32)
    rm_bytes = rm.render_rm_page(Page([square_pt]))

    doc_id = "eeeeeeee-eeee-4eee-8eee-eeeeeeeeeeee"
    content_landscape = {
        "cPages": {"pages": [{"id": "p1", "idx": {"value": "ba"}}]},
        "orientation": "landscape",
        "customZoomPageWidth": 1404,
        "customZoomPageHeight": 1872,
    }
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr(f"{doc_id}.content", json.dumps(content_landscape))
        zf.writestr(f"{doc_id}/p1.rm", rm_bytes)

    doc_land = read_ink_bytes(buf.getvalue())
    pg = doc_land.pages[0]
    assert (pg.width, pg.height) == (594.0, 445.0)
    pts_land = pg.strokes[0].points
    # Must remain a 40x40 square (isotropic rotation, no 4:3 / 3:4 anisotropic stretch).
    assert np.ptp(pts_land[:, 0]) == pytest.approx(40.0, abs=0.05)
    assert np.ptp(pts_land[:, 1]) == pytest.approx(40.0, abs=0.05)
    # 90-degree rotation: x_land = y_port, y_land = W_port - x_port.
    expected_land = np.column_stack([square_pt[:, 1], 445.0 - square_pt[:, 0]])
    np.testing.assert_allclose(pts_land, expected_land, atol=0.05)

    # 2. Paper Pro (1620 x 2160) dimensions in .content:
    # Build a legacy v5 .rm with points at Paper Pro corners (0, 0) and (1620, 2160).
    header = b"reMarkable .lines file, version=5          "
    rm_pp = bytearray(header)
    rm_pp += struct.pack("<i", 1)
    rm_pp += struct.pack("<i", 1)
    rm_pp += struct.pack("<iiifii", 4, 0, 0, 2.0, 0, 2)
    rm_pp += struct.pack("<ffffff", 0.0, 0.0, 1.0, 0.0, 4.0, 0.5)
    rm_pp += struct.pack("<ffffff", 1620.0, 2160.0, 1.0, 0.0, 4.0, 0.5)

    content_pp = {
        "cPages": {"pages": [{"id": "p1", "idx": {"value": "ba"}}]},
        "orientation": "portrait",
        "customZoomPageWidth": 1620,
        "customZoomPageHeight": 2160,
    }
    buf_pp = io.BytesIO()
    with zipfile.ZipFile(buf_pp, "w") as zf:
        zf.writestr(f"{doc_id}.content", json.dumps(content_pp))
        zf.writestr(f"{doc_id}/p1.rm", bytes(rm_pp))

    doc_pp = read_ink_bytes(buf_pp.getvalue())
    np.testing.assert_allclose(doc_pp.pages[0].strokes[0].points, [[0.0, 0.0], [445.0, 594.0]], atol=1e-3)

    # 3. Missing device dimensions in both .content and .rm emits a clear warning.
    content_no_dims = {
        "cPages": {"pages": [{"id": "p1", "idx": {"value": "ba"}}]},
        "orientation": "portrait",
    }
    buf_warn = io.BytesIO()
    with zipfile.ZipFile(buf_warn, "w") as zf:
        zf.writestr(f"{doc_id}.content", json.dumps(content_no_dims))
        zf.writestr(f"{doc_id}/p1.rm", rm_bytes)
    with pytest.warns(UserWarning, match="1404"):
        read_ink_bytes(buf_warn.getvalue())


# --------------------------------------------------------------------------
# Public sample tests (skipped cleanly when external datasets are absent)
# --------------------------------------------------------------------------


def test_public_crohme_inkml_samples():
    crohme_root = data_dir() / "crohme" / "TC11_CROHME23" / "INKML"
    if not crohme_root.is_dir():
        pytest.skip("CROHME dataset not available under $DEEPCURSIVE_DATA/crohme")
    samples = sorted(crohme_root.rglob("*.inkml"))[:25]
    assert len(samples) >= 10
    saw_writer = False
    saw_group = False
    for path in samples:
        doc = read_ink(path)
        assert doc.format == "inkml"
        assert len(doc.pages) == 1
        assert doc.num_strokes > 0
        if doc.annotations.get("writer"):
            saw_writer = True
        if any(s.group for s in doc.all_strokes()):
            saw_group = True
    assert saw_writer or saw_group


@pytest.mark.data
def test_public_mathwriting_inkml_sample():
    sample_path = mathwriting.list_split("valid")[0]
    doc = read_ink(sample_path)
    assert doc.format == "inkml"
    assert doc.num_strokes > 0
    assert doc.annotations.get("label") or doc.annotations.get("normalizedLabel")
    # Matches the legacy MathWriting reader's stroke count and coordinates.
    legacy = mathwriting.read_inkml(sample_path)
    assert doc.num_strokes == len(legacy.strokes)
    for new_s, old_s in zip(doc.all_strokes(), legacy.strokes, strict=True):
        np.testing.assert_allclose(new_s.points, old_s, atol=1e-4)
