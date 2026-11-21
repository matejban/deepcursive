"""PDF stroke extraction, against hand-assembled PDFs with known coordinates."""

from __future__ import annotations

import zlib

import numpy as np
import pytest

from deepcursive.remarkable import (
    PdfError,
    extract_strokes,
    group_words,
    read_pdf,
    strokes_to_json,
)


def make_pdf(pages: list[dict], *, xref: bool = True, extra: dict[int, bytes] | None = None,
             eol: bytes = b" \n") -> bytes:
    """Assemble a PDF from raw objects.

    ``pages``: dicts with ``contents`` (list of (bytes, compress)) and optional
    ``attrs`` (extra page dictionary text), ``resources`` (text). ``eol``
    ends the 20-byte xref rows (``b" \n"``, ``b"\r\n"``); 19-byte rows
    (``b"\n"``) are a common writer bug.
    """
    objects: dict[int, bytes] = {}
    nid = 3
    kids = []
    for page in pages:
        content_refs = []
        for data, compress in page["contents"]:
            if compress:
                body = zlib.compress(data)
                objects[nid] = b"<< /Length %d /Filter /FlateDecode >>\nstream\n" % len(body) + body + b"\nendstream"
            else:
                objects[nid] = b"<< /Length %d >>\nstream\n" % len(data) + data + b"\nendstream"
            content_refs.append(nid)
            nid += 1
        contents = (" ".join(f"{r} 0 R" for r in content_refs))
        if len(content_refs) > 1:
            contents = f"[{contents}]"
        objects[nid] = (f"<< /Type /Page /Parent 2 0 R /Contents {contents} "
                        f"{page.get('attrs', '')} /Resources << {page.get('resources', '')} >> >>").encode()
        kids.append(nid)
        nid += 1
    objects[1] = b"<< /Type /Catalog /Pages 2 0 R >>"
    objects[2] = (f"<< /Type /Pages /MediaBox [0 0 200 100] /Kids [{' '.join(f'{k} 0 R' for k in kids)}] "
                  f"/Count {len(kids)} >>").encode()
    objects.update(extra or {})
    out = bytearray(b"%PDF-1.4\n")
    offsets = {}
    for i in sorted(objects):
        offsets[i] = len(out)
        out += b"%d 0 obj\n" % i + objects[i] + b"\nendobj\n"
    if xref:
        start = len(out)
        size = max(objects) + 1
        out += b"xref\n0 %d\n" % size
        for i in range(size):
            out += (b"%010d 00000 n" % offsets[i] if i in offsets else b"0000000000 65535 f") + eol
        out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (size, start)
    else:
        out += b"trailer\n<< /Root 1 0 R >>\n%%EOF\n"
    return bytes(out)


def test_nested_q_cm_and_line_width():
    content = b"""
    2 w
    10 20 m 30 20 l S
    q 2 0 0 2 10 10 cm
      1 w 0 0 m 5 0 l S
      q 1 0 0 1 5 5 cm 0 0 m 0 5 l S Q
      0 0 m 0 1 l S
    Q
    10 90 m 20 90 l S
    """
    (page,) = read_pdf(make_pdf([{"contents": [(content, False)]}]))
    assert (page.width, page.height) == (200.0, 100.0)
    pts = [s.points for s in page.strokes]
    widths = [s.width for s in page.strokes]
    # y flipped: PDF y=20 -> 80 from the top.
    np.testing.assert_allclose(pts[0], [[10, 80], [30, 80]])
    assert widths[0] == pytest.approx(2.0)
    # Inside "2 0 0 2 10 10 cm": (0,0)-(5,0) -> (10,10)-(20,10) -> y down 90.
    np.testing.assert_allclose(pts[1], [[10, 90], [20, 90]])
    assert widths[1] == pytest.approx(2.0)  # 1 w scaled by 2
    # Nested cm: (0,0)+(5,5) then x2 +10 -> (20,20) .. (20,30) -> y down 80 .. 70.
    np.testing.assert_allclose(pts[2], [[20, 80], [20, 70]])
    # After the inner Q: outer cm only.
    np.testing.assert_allclose(pts[3], [[10, 90], [10, 88]])
    # After the outer Q the line width is 2 again and no cm.
    np.testing.assert_allclose(pts[4], [[10, 10], [20, 10]])
    assert widths[4] == pytest.approx(2.0)


def test_re_fill_and_close_operators():
    content = b"""
    1 w 10 10 20 30 re S
    5 5 m 15 5 l 15 15 l h S
    0.5 w 50 50 m 60 50 l s
    100 10 5 5 re f
    1.5 w 150 10 m 160 10 l 160 20 l b
    0 0 m 1 1 l n
    """
    (page,) = read_pdf(make_pdf([{"contents": [(content, False)]}]))
    rect = page.strokes[0].points
    # re (10,10,20,30) -> corners (10,90)(30,90)(30,60)(10,60) and closed.
    np.testing.assert_allclose(rect[:4], [[10, 90], [30, 90], [30, 60], [10, 60]])
    np.testing.assert_allclose(rect[-1], rect[0])
    tri = page.strokes[1].points
    assert len(tri) == 4 and np.allclose(tri[0], tri[-1])  # h closes
    assert page.strokes[2].closed and page.strokes[2].width == pytest.approx(0.5)
    assert len(page.strokes) == 4  # 'n' paints nothing; 'f' is not a stroke
    assert page.strokes[3].width == pytest.approx(1.5)  # 'b' strokes and fills
    assert len(page.fills) == 2
    assert page.fills[0].is_rectangle()
    assert page.fills[0].bbox() == pytest.approx((100, 85, 105, 90))


def test_bezier_is_flattened_within_tolerance():
    content = b"1 w 0 0 m 0 100 100 100 100 0 c S"
    (page,) = read_pdf(make_pdf([{"contents": [(content, False)]}]), tolerance=0.02)
    pts = page.strokes[0].points
    assert len(pts) > 20
    # Exact curve, y flipped (page height 100).
    t = np.linspace(0, 1, 40001)
    bx = 3 * (1 - t) * t**2 * 100 + t**3 * 100
    by = 3 * (1 - t) ** 2 * t * 100 + 3 * (1 - t) * t**2 * 100
    curve = np.stack([bx, 100 - by], axis=1)
    # Every flattened point is on the curve, and every curve point is close
    # to the polyline (sampled densely along the segments).
    d = np.min(np.hypot(*(pts[:, None, :] - curve[None]).transpose(2, 0, 1)), axis=1)
    assert d.max() < 0.01  # flattened points lie on the curve
    a, b = pts[:-1], pts[1:]
    ab = b - a
    t2 = np.clip(((curve[:, None, :] - a[None]) * ab[None]).sum(-1) / (ab**2).sum(-1)[None], 0, 1)
    proj = a[None] + t2[..., None] * ab[None]
    d2 = np.hypot(*(curve[:, None, :] - proj).transpose(2, 0, 1)).min(axis=1)
    assert d2.max() <= 0.02  # the requested tolerance
    # v and y shorthands.
    content = b"1 w 0 0 m 50 50 100 0 v S 0 0 m 50 50 100 0 y S"
    (page,) = read_pdf(make_pdf([{"contents": [(content, False)]}]))
    assert len(page.strokes) == 2
    for s in page.strokes:
        np.testing.assert_allclose(s.points[0], [0, 100])
        np.testing.assert_allclose(s.points[-1], [100, 100])
        assert s.points[:, 1].min() < 80  # the curve bulges up


def test_multiple_streams_split_mid_operator_and_compression():
    a = b"q 1 0 0 1 10 0 cm 3 w 0 50 m"
    b = b"20 50 l S Q 1 w 0 0 m 1 1 l S"
    (page,) = read_pdf(make_pdf([{"contents": [(a, True), (b, False)]}]))
    np.testing.assert_allclose(page.strokes[0].points, [[10, 50], [30, 50]])
    assert page.strokes[0].width == 3
    assert len(page.strokes) == 2


def test_form_xobject_gs_line_width_inherited_rotate_and_mediabox():
    form = b"0 0 m 10 0 l S"
    extra = {
        50: b"<< /Type /XObject /Subtype /Form /BBox [0 0 50 50] /Matrix [2 0 0 2 0 0] /Length %d >>\nstream\n"
        % len(form) + form + b"\nendstream",
        51: b"<< /Type /ExtGState /LW 1.27 >>",
    }
    content = b"/GS0 gs q 1 0 0 1 5 5 cm /Fm0 Do Q BT /F1 12 Tf (ignored text) Tj ET"
    pdf = make_pdf(
        [{"contents": [(content, False)], "resources": "/XObject << /Fm0 50 0 R >> /ExtGState << /GS0 51 0 R >>"},
         {"contents": [(b"1 w 0 0 m 10 0 l S", False)], "attrs": "/Rotate 90 /MediaBox [0 0 300 150]"}],
        extra=extra,
    )
    p1, p2 = read_pdf(pdf)
    # Form matrix x2 then cm +5: (0,0)-(10,0) -> (5,5)-(25,5) -> y down 95.
    np.testing.assert_allclose(p1.strokes[0].points, [[5, 95], [25, 95]])
    assert p1.strokes[0].width == pytest.approx(2.54)  # /LW 1.27 scaled by the form matrix
    # Rotated page: 150 x 300, the bottom-left corner goes to the top-left.
    assert (p2.width, p2.height) == (150.0, 300.0)
    np.testing.assert_allclose(p2.strokes[0].points, [[0, 0], [0, 10]], atol=1e-9)


def test_broken_xref_and_object_stream():
    # Page objects inside an object stream, no xref table at all.
    page_obj = b"<< /Type /Page /Parent 2 0 R /Contents 3 0 R >>"
    pages_obj = b"<< /Type /Pages /MediaBox [0 0 100 100] /Kids [4 0 R] /Count 1 >>"
    header = b"4 0 2 %d " % len(page_obj + b" ")
    body = page_obj + b" " + pages_obj
    objstm = zlib.compress(header + body)
    content = b"2 w 10 10 m 20 20 l S"
    pdf = (b"%PDF-1.5\n"
           b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n"
           b"3 0 obj << /Length " + str(len(content)).encode() + b" >>\nstream\n" + content + b"\nendstream endobj\n"
           b"9 0 obj << /Type /ObjStm /N 2 /First " + str(len(header)).encode() + b" /Filter /FlateDecode /Length "
           + str(len(objstm)).encode() + b" >>\nstream\n" + objstm + b"\nendstream endobj\n"
           b"startxref\n999999\n%%EOF\n")
    (page,) = read_pdf(pdf)
    np.testing.assert_allclose(page.strokes[0].points, [[10, 90], [20, 80]])


def test_xref_stream_with_png_predictor():
    content = b"1.27 w 1 2 m 3 4 l S"
    objs = {
        1: b"<< /Type /Catalog /Pages 2 0 R >>",
        2: b"<< /Type /Pages /Kids [3 0 R] /Count 1 /MediaBox [0 0 10 10] >>",
        3: b"<< /Type /Page /Parent 2 0 R /Contents 4 0 R >>",
        4: b"<< /Length %d >>\nstream\n" % len(content) + content + b"\nendstream",
    }
    out = bytearray(b"%PDF-1.5\n")
    offs = {}
    for i in sorted(objs):
        offs[i] = len(out)
        out += b"%d 0 obj\n" % i + objs[i] + b"\nendobj\n"
    xref_pos = len(out)
    rows = [bytes([0, 0, 0, 0])] + [bytes([1]) + offs[i].to_bytes(2, "big") + b"\x00" for i in range(1, 5)]
    rows.append(bytes([1]) + xref_pos.to_bytes(2, "big") + b"\x00")
    # PNG "Up" predictor on every row.
    raw = bytearray()
    prev = bytes(4)
    for r in rows:
        raw += b"\x02" + bytes((a - b) & 0xFF for a, b in zip(r, prev))
        prev = r
    data = zlib.compress(bytes(raw))
    out += (b"5 0 obj\n<< /Type /XRef /Size 6 /W [1 2 1] /Root 1 0 R /Filter /FlateDecode "
            b"/DecodeParms << /Predictor 12 /Columns 4 >> /Length %d >>\nstream\n" % len(data)
            + data + b"\nendstream\nendobj\n")
    out += b"startxref\n%d\n%%%%EOF\n" % xref_pos
    (page,) = read_pdf(bytes(out))
    np.testing.assert_allclose(page.strokes[0].points, [[1, 8], [3, 6]])
    assert page.strokes[0].width == pytest.approx(1.27)


def test_inline_image_and_strings_are_skipped():
    content = (b"BI /W 2 /H 1 /BPC 8 /CS /G ID \x00S\xff EI\n"
               b"BT (a ) S paren \\) m) Tj ET 1 w 0 0 m 5 5 l S")
    (page,) = read_pdf(make_pdf([{"contents": [(content, False)]}]))
    assert len(page.strokes) == 1


def test_not_a_pdf():
    with pytest.raises(PdfError):
        read_pdf(b"hello")


def test_width_filter_drops_grid():
    grid = b"q 0.3 w 0 10 m 200 10 l S 10 0 m 10 100 l S Q"
    pen = b"q 0.316952 0 0 -0.316952 0 100 cm 4.007 w 10 10 m 50 50 l S Q"
    (page,) = extract_strokes(make_pdf([{"contents": [(grid, False), (pen, True)]}]))
    assert len(page.strokes) == 1
    assert page.strokes[0].width == pytest.approx(1.27, abs=0.01)
    # Device pixels, y down under the flip matrix -> page points, y down.
    np.testing.assert_allclose(page.strokes[0].points, [[3.16952, 3.16952], [15.8476, 15.8476]], atol=1e-4)


def _word(x0: float, y: float, n: int, rng) -> list[np.ndarray]:
    out = []
    x = x0
    for _ in range(n):
        t = np.linspace(0, 1, 10)
        out.append(np.stack([x + 4 * t, y - 6 * np.sin(np.pi * t)], axis=1))
        x += 4.5 + rng.uniform(0, 0.8)
    # A dot written right after the word, above its middle.
    out.append(np.array([[x0 + 2.0 * n, y - 11.0]]))
    return out


def test_group_words():
    rng = np.random.default_rng(0)
    strokes = _word(10, 50, 4, rng) + _word(45, 50, 3, rng) + _word(10, 80, 5, rng)
    words = group_words(strokes)
    assert [len(w) for w in words] == [5, 4, 6]
    assert words[0] == [0, 1, 2, 3, 4]


def test_strokes_json(tmp_path):
    pen = b"1.27 w 10 10 m 50 50 l S 150 10 m 151 10 l S"
    pdf = tmp_path / "notes.pdf"
    pdf.write_bytes(make_pdf([{"contents": [(pen, False)]}] * 2))
    doc = strokes_to_json(extract_strokes(pdf), source="notes.pdf", words=True)
    assert doc["format"] == "deepcursive-strokes" and len(doc["pages"]) == 2
    assert doc["y_axis"] == "down"
    first = doc["pages"][0]["strokes"][0]
    assert first["width"] == pytest.approx(1.27)
    assert first["points"] == [[10.0, 90.0], [50.0, 50.0]]
    assert doc["pages"][0]["words"] == [[0], [1]]


# --------------------------------------------------------------------------
# The current path is in device space (ISO 32000-1 8.5.2), not in the gstate
# --------------------------------------------------------------------------


def test_path_built_under_cm_then_restored_before_stroke():
    # The common export pattern: build the path in pixel space, restore the
    # graphics state so that the line width is not scaled, then stroke.
    content = b"q 0.5 0 0 0.5 10 20 cm 0 0 m 100 0 l 100 40 l Q 2 w S"
    (page,) = read_pdf(make_pdf([{"contents": [(content, False)]}]))
    (s,) = page.strokes
    # (0,0) -> (10,20), (100,0) -> (60,20), (100,40) -> (60,40); y down: 100 - y.
    np.testing.assert_allclose(s.points, [[10, 80], [60, 80], [60, 60]])
    assert s.width == pytest.approx(2.0)  # the width uses the CTM at paint time


def test_cm_changed_in_the_middle_of_a_path():
    content = b"0 0 m 10 0 l 2 0 0 2 0 0 cm 10 10 l 1 w S"
    (page,) = read_pdf(make_pdf([{"contents": [(content, False)]}]))
    (s,) = page.strokes
    # The first two points keep the identity CTM, the third is doubled.
    np.testing.assert_allclose(s.points, [[0, 100], [10, 100], [20, 80]])
    assert s.width == pytest.approx(2.0)


def test_curve_and_re_built_under_cm_then_restored():
    content = (b"q 2 0 0 2 0 0 cm 5 5 10 10 re 0 0 m 0 5 5 5 5 0 c Q 1 w S "
               b"q 3 0 0 3 0 0 cm 10 10 2 2 re Q f")
    (page,) = read_pdf(make_pdf([{"contents": [(content, False)]}]))
    rect, curve = page.strokes
    np.testing.assert_allclose(rect.points[:4], [[10, 90], [30, 90], [30, 70], [10, 70]])
    assert curve.points[-1] == pytest.approx([10, 100])
    assert curve.points[:, 1].min() >= 100 - 10 * 0.75 - 1e-6  # bulges up to ~7.5 (x2 of 3.75)
    assert curve.width == pytest.approx(1.0)
    assert page.fills[0].bbox() == pytest.approx((30, 64, 36, 70))


def test_white_and_translucent_strokes_are_not_ink():
    content = b"""
    1 J 1.27 w
    0 0 0 RG 10 10 m 50 10 l S
    1 G 10 20 m 50 20 l S
    1 1 1 RG 10 30 m 50 30 l S
    0 0 0 0 K 10 40 m 50 40 l S
    q /HL gs 1 1 0 RG 12 w 10 50 m 50 50 l S Q
    q /Half gs 0 G 10 60 m 50 60 l S Q
    0.5 G 10 70 m 50 70 l S
    0 0 1 RG 10 80 m 50 80 l S
    """
    pdf = make_pdf([{"contents": [(content, False)], "resources": "/ExtGState << /HL 9 0 R /Half 10 0 R >>"}],
                   extra={9: b"<< /Type /ExtGState /CA 0.3 >>", 10: b"<< /CA 0.5 /LW 1.27 >>"})
    (page,) = read_pdf(pdf)
    assert len(page.strokes) == 8  # read_pdf keeps everything
    assert [s.alpha for s in page.strokes] == [1, 1, 1, 1, 0.3, 0.5, 1, 1]
    ys = [float(s.points[0, 1]) for s in page.pen_strokes()]
    # black, gray and blue pens are ink; white, invisible and translucent (highlighter) are not.
    assert ys == [90.0, 30.0, 20.0]


def test_a_moveto_without_segments_paints_nothing():
    content = b"1.27 w 1 J 10 10 m S 20 20 m 30 20 l S 40 40 m 50 50 m 60 50 l S 70 70 m 70 70 l S"
    (page,) = read_pdf(make_pdf([{"contents": [(content, False)]}]))
    got = [s.points.tolist() for s in page.strokes]
    assert got == [[[20, 80], [30, 80]], [[50, 50], [60, 50]], [[70, 30], [70, 30]]]  # a dot is kept


@pytest.mark.parametrize("eol", [b" \n", b"\r\n", b" \r", b"\n", b"\r"])
def test_xref_rows_of_20_and_19_bytes(eol, monkeypatch):
    from deepcursive import remarkable

    def no_scan(self):
        raise AssertionError("the xref table should have been read, not rebuilt by scanning")

    monkeypatch.setattr(remarkable.PdfDocument, "_scan_objects", no_scan)
    content = b"1.27 w 10 10 m 50 50 l S"
    pdf = make_pdf([{"contents": [(content, False)]}] * 3, eol=eol)
    pages = read_pdf(pdf)
    assert len(pages) == 3
    np.testing.assert_allclose(pages[2].strokes[0].points, [[10, 90], [50, 50]])


def test_layout_of_a_real_export_page():
    """The structure of a real reMarkable export (checked against a tablet PDF).

    The grid is drawn in device pixels (``0.317 0 0 -0.317 0 594 cm``) as
    0.5 px gray lines set with ``SCN`` in a named RGB colour space; the ink is
    under a second, nested ``cm`` (3.15 px per unit, y flipped), with an
    ``ExtGState`` and a line width of 1.2687 units, and every stroke path
    starts with a lone ``0 0 m`` before its real ``m``. Expected: the grid is
    gray and 0.159 pt wide (dropped by the width filter), the ink is 1.269 pt
    wide, black, and the lone moveto paints nothing.
    """
    content = b"""
    /GSa gs /CSp cs /CSp CS
    0.317180616 0 0 -0.317180616 0 594 cm
    q q Q Q q
    q 1 0 0 1 0 52 cm /CSp CS 0.752941191 0.752941191 0.752941191 SCN
      0.500000000 w 2 J 2 j []0  d 0 0 m 1404 0 l S Q
    q 1 0 0 1 702 0 cm /CSp CS 0.752941191 0.752941191 0.752941191 SCN
      0.500000000 w 2 J 2 j []0  d 0 0 m 0 1872 l S Q
    q 1 0 0 1 702 0 cm /CSp CS 0 0 0 SCN 1 w 2 J 2 j []0  d Q Q
    q
    3.1527779 0 0 -3.1527779 0 1872.75 cm
    0 0 0 RG 0 0 0 rg 1 w 0 J 0 j
    /FXE1 gs q 0 0 0 rg 0 0 0 RG 1.26872241 w 1 J 1 j 0 0 m 40.0 570.0 m 42.0 566.0 l 45.0 568.0 l S Q
    q 0 0 0 rg 0 0 0 RG 1.26872241 w 1 J 1 j 0 0 m 50.0 560.0 m 50.0 560.0 l S Q
    Q
    """
    resources = ("/ColorSpace << /CSp /DeviceRGB >> /ExtGState << /GSa << /Type /ExtGState >> "
                 "/FXE1 << /Type /ExtGState >> >>")
    pdf = make_pdf([{"contents": [(content, True)], "resources": resources,
                     "attrs": "/MediaBox [0 0 445 594]"}])
    (page,) = read_pdf(pdf)
    assert (page.width, page.height) == (445.0, 594.0)
    grid = [s for s in page.strokes if s.width < 0.5]
    ink = [s for s in page.strokes if s.width >= 0.5]
    assert len(grid) == 2 and len(ink) == 2  # the lone "0 0 m" painted nothing
    assert all(s.width == pytest.approx(0.1586, abs=1e-3) for s in grid)
    assert all(s.color == pytest.approx((0.7529, 0.7529, 0.7529), abs=1e-3) for s in grid)
    assert all(s.width == pytest.approx(1.2687, abs=1e-3) and s.is_ink() for s in ink)
    # Device-to-page: x * 3.1528 * 0.31718 pt, y flipped twice -> y down in points.
    k = 3.1527779 * 0.317180616
    np.testing.assert_allclose(ink[0].points[0], [40.0 * k, (1872.75 - 570.0 * 3.1527779) * 0.317180616],
                               atol=1e-3)
    (pen,) = extract_strokes(pdf)
    assert len(pen.strokes) == 2  # the grid is gone
