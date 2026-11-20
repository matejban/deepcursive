import re
import zlib

import numpy as np

from deepcursive.pdf import GRID_PITCH, PAGE_HEIGHT, PAGE_WIDTH, STROKE_WIDTH, Page, render_pdf


def _streams(pdf: bytes) -> list[bytes]:
    out = []
    for m in re.finditer(rb"/Length (\d+) /Filter /FlateDecode >>\nstream\n", pdf):
        n = int(m.group(1))
        out.append(zlib.decompress(pdf[m.end() : m.end() + n]))
    return out


def test_pdf_structure_and_strokes():
    stroke = np.array([[10, 20], [30, 40], [50, 20]], dtype=np.float32)
    pdf = render_pdf([Page([stroke]), Page([stroke + 5])])
    assert pdf.startswith(b"%PDF-1.")
    assert pdf.rstrip().endswith(b"%%EOF")
    assert pdf.count(b"/Type /Page ") == 2
    assert b"/MediaBox [0 0 445 594]" in pdf
    assert b"/Image" not in pdf and b"/XObject" not in pdf and b"/Font" not in pdf
    content = _streams(pdf)[0].decode()
    assert f"1 J 1 j {STROKE_WIDTH} w" in content  # round caps and joins, reMarkable pen width
    assert "10 574 m" in content  # y is flipped: 594 - 20
    assert content.count(" l\n") >= 2 and content.strip().endswith("S")
    # xref offsets point at the objects
    xref = int(re.search(rb"startxref\n(\d+)", pdf).group(1))
    assert pdf[xref:].startswith(b"xref")
    offsets = [int(x) for x in re.findall(rb"(\d{10}) 00000 n", pdf)]
    for i, off in enumerate(offsets, start=1):
        assert pdf[off:].startswith(b"%d 0 obj" % i)


def test_grid_is_optional_and_faint():
    plain = _streams(render_pdf([Page()]))[0].decode()
    gridded = _streams(render_pdf([Page()], grid=GRID_PITCH))[0].decode()
    assert "0.78 G" not in plain
    assert "0.78 G" in gridded and "0.3 w" in gridded
    assert PAGE_WIDTH == 445 and PAGE_HEIGHT == 594


def test_single_point_stroke_becomes_a_dot():
    content = _streams(render_pdf([Page([np.array([[1.0, 2.0]], dtype=np.float32)])]))[0].decode()
    assert "1 592 m\n1 592 l\nS" in content
