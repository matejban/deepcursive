"""Test helper: a person filling in the symbol template, exported like a reMarkable.

``fill_template`` "writes" symbols from a bank into the template cells the
way a person would (size from the x-height guide, jitter in size, position
and slant, a random but plausible order). ``export_pdf`` writes the result as
a PDF that imitates a reMarkable export:

* the template page is embedded as a form XObject (placed with a slight
  scale and offset, like the tablet fitting a PDF to the screen);
* a squared grid every 16.49 pt drawn as thin lines;
* the pen strokes in device pixels (1404 x 1872 px page) under a
  ``q 0.316952 0 0 -0.316952 0 594 cm`` matrix, line width 4.007 px
  (= 1.27 pt), some strokes as ``c`` curves (Catmull-Rom), nested ``q``/``Q``;
* several content streams per page (one uncompressed), a two-level page tree
  with inherited ``MediaBox``, an indirect ``/Length``.

Variants that the parser must not take for granted (``export_pdf`` options):
every stroke as ``q <cm> <path> Q <w> S`` (``pen="restore"``), a white
page background in pixels, a cropped corner mark, missing code marks,
content turned by 90/180/270 degrees with or without ``/Rotate``, a
highlighter and a white pen, 19-byte xref rows. ``fill_template`` can add
margin scribbles that graze a cell, letters written so high that the dot or
accent is in the cell above, and habit rows with their own shape.

The writer is deliberately independent of ``deepcursive.remarkable`` and of
``deepcursive.pdf`` so that the parser is not only tested against its own
conventions.
"""

from __future__ import annotations

import re
import zlib
from dataclasses import dataclass, field

import numpy as np

from deepcursive.glyphs import TEXT_FONT, glyph_metrics
from deepcursive.symbols import SymbolBank
from deepcursive.template import Cell, Template

RM_SCALE = 445.0 / 1404.0  # points per device pixel
PEN_PX = 1.27 / RM_SCALE


@dataclass
class Filled:
    """Ground truth of a simulated fill (template coordinates, points)."""

    cells: dict[str, list[np.ndarray]] = field(default_factory=dict)  # cell key -> strokes
    labels: dict[str, str] = field(default_factory=dict)  # cell key -> label
    # Writing order: (page, points, as_curve). Strokes written as curves go
    # into the PDF as Catmull-Rom Bezier segments through ``points``; their
    # ground truth in ``cells`` is the sampled curve.
    order: list[tuple[int, np.ndarray, bool]] = field(default_factory=list)
    stray: list[tuple[int, np.ndarray]] = field(default_factory=list)
    crossing: set[str] = field(default_factory=set)  # cells whose ink crosses the border
    high_marks: set[str] = field(default_factory=set)  # cells whose dot/accent is in the row above


def _x_height_em() -> float:
    return glyph_metrics(TEXT_FONT, ord("x")).ymax


def symbol_strokes(cell: Cell, bank: SymbolBank, variant: int, rng: np.random.Generator,
                   *, oversize: float = 1.0, slant: float = 0.12) -> list[np.ndarray] | None:
    """Ink of one hand-written symbol placed in a cell, in template points."""
    variants = bank.variants(f"{cell.label}:{cell.habit}") if cell.habit else []
    variants = variants or bank.variants(cell.label)
    if not variants:
        return None
    sym = variants[variant % len(variants)]
    em = cell.x_height / _x_height_em()
    m = glyph_metrics(TEXT_FONT, ord(cell.char)) or glyph_metrics(TEXT_FONT, ord("x"))
    bw, bh = max(m.width, 0.05) * em, max(m.height, 0.05) * em
    if sym.height >= 0.35:
        s = bh / max(sym.height, 1e-3)
    else:
        s = bw / max(sym.width, 1e-3)
    s *= float(np.exp(rng.normal(0.0, 0.07))) * oversize
    w, h = sym.width * s, sym.height * s
    if oversize <= 1.0:
        lim = min((cell.x1 - cell.x0 - 8.0) / max(w, 1e-6), (cell.y1 - cell.y0 - 8.0) / max(h, 1e-6), 1.0)
        s *= lim
        w, h = sym.width * s, sym.height * s
    cx = 0.5 * (cell.x0 + cell.x1) + rng.normal(0.0, 1.5)
    bottom = cell.baseline - m.ymin * em + rng.normal(0.0, 0.8)  # bottom of the ink box
    top = bottom - h
    if oversize <= 1.0:
        top = float(np.clip(top, cell.y0 + 3.0, cell.y1 - 3.0 - h))
    lean = slant + rng.normal(0.0, 0.05)
    out = []
    for st in sym.strokes:
        pts = np.asarray(st, dtype=np.float64) * s
        x = cx - 0.5 * w + pts[:, 0]
        y = top + pts[:, 1]
        x = x + lean * ((top + 0.5 * h) - y)
        out.append(np.stack([x, y], axis=1))
    return out


def fill_template(
    tpl: Template,
    bank: SymbolBank,
    *,
    seed: int = 0,
    empty: float = 0.05,
    skip_optional: bool = False,
    crossing: int = 0,
    stray: int = 0,
    skip_labels: tuple[str, ...] = (),
    grazing: int = 0,
    high_marks: int = 0,
) -> Filled:
    """Write symbols of ``bank`` into the cells of ``tpl``.

    ``grazing``: scribbles in the right margin that reach 1 pt into the last
    cell of a row (on the first page). ``high_marks``: in that many cells
    (not in the first row) the symbol is written so high that its short
    stroke (the dot of i or j, the accent of č, ...) is in the bottom of the
    cell above.
    """
    rng = np.random.default_rng(seed)
    filled = Filled()
    keys_by_page: dict[int, list[Cell]] = {}
    for c in tpl.cells:
        if skip_optional and c.optional:
            continue
        if c.label not in bank or c.label in skip_labels:
            continue
        if rng.random() < empty:
            continue
        keys_by_page.setdefault(c.page, []).append(c)
    candidates = [c for cells in keys_by_page.values() for c in cells if 0 < c.col < 7]
    def short_part(c: Cell) -> bool:
        if c.row == 0 or c.label not in bank:
            return False
        sym = bank.variants(c.label)[0]
        return len(sym.strokes) >= 2 and min(np.ptp(np.asarray(st), axis=0).max() for st in sym.strokes) < 0.45 * max(sym.width, sym.height)

    high = set()
    if high_marks:
        pool = [c for cells in keys_by_page.values() for c in cells if short_part(c)]
        for i in rng.choice(len(pool), size=min(high_marks, len(pool)), replace=False):
            high.add(pool[int(i)].key)
    cross = set()
    if crossing:
        for i in rng.choice(len(candidates), size=min(crossing, len(candidates)), replace=False):
            cross.add(candidates[int(i)].key)
    for page, cells in sorted(keys_by_page.items()):
        # Mostly row by row, left to right; on some rows the person goes
        # back to finish cells later, sometimes a row is done right to left.
        rows: dict[int, list[Cell]] = {}
        for c in cells:
            rows.setdefault(c.row, []).append(c)
        order: list[Cell] = []
        later: list[Cell] = []
        for row in sorted(rows):
            rc = sorted(rows[row], key=lambda c: c.col)
            if rng.random() < 0.2:
                rc.reverse()
            if rng.random() < 0.2 and len(rc) > 3:
                k = int(rng.integers(1, len(rc) - 1))
                later.extend(rc[k:])
                rc = rc[:k]
            order.extend(rc)
        order.extend(later)
        for c in order:
            if c.key in cross:
                strokes = symbol_strokes(c, bank, c.col, rng, oversize=1.0)
                # Push the symbol sideways so that a part of it is outside.
                shift = np.array([0.42 * (c.x1 - c.x0) * (1 if rng.random() < 0.5 else -1), 0.0])
                strokes = [s + shift for s in strokes]
                filled.crossing.add(c.key)
            else:
                strokes = symbol_strokes(c, bank, c.col, rng)
            if not strokes:
                continue
            if c.key in high:
                # The symbol is written so high that its short stroke (dot,
                # accent) is entirely in the cell above, 0.5 pt over the border.
                k = min(range(len(strokes)), key=lambda i: np.ptp(strokes[i], axis=0).max())
                up = np.array([0.0, (c.y0 - 0.5) - strokes[k][:, 1].max()])
                strokes = [st + up for st in strokes]
                filled.high_marks.add(c.key)
            truth = []
            for st in strokes:
                curve = len(st) > 2 and rng.random() < 0.35
                filled.order.append((page, st, curve))
                truth.append(catmull_rom(st) if curve else st)
            filled.cells[c.key] = truth
            filled.labels[c.key] = c.label
        for _ in range(stray if page == min(keys_by_page) else 0):
            # A scribble in the left margin, outside every cell.
            x = 30.0 + rng.uniform(0, 10)
            y = 60.0 + rng.uniform(0, 400)
            t = np.linspace(0, 1, 12)
            s = np.stack([x + 6 * t, y + 3 * np.sin(6 * t)], axis=1)
            filled.stray.append((page, s))
            filled.order.append((page, s, False))
        rows_here = sorted({c.row for c in cells})
        for j in range(grazing if page == min(keys_by_page) else 0):
            # A scribble in the right margin whose end is 1 pt inside a cell.
            last = next(c for c in tpl.cells_on(page) if c.row == rows_here[j % len(rows_here)] and c.col == 7)
            t = np.linspace(0, 1, 16)
            s = np.stack([last.x1 - 1.0 + 14.0 * t, last.y0 + 12.0 + 8.0 * t + 2.0 * np.sin(9 * t)], axis=1)
            filled.stray.append((page, s))
            filled.order.append((page, s, False))
    return filled


# ----------------------------------------------------------------------------
# reMarkable-like PDF
# ----------------------------------------------------------------------------


def template_page_streams(template_pdf: bytes) -> list[bytes]:
    """Content streams of the template PDF, one per page (decompressed)."""
    out = []
    for m in re.finditer(rb"stream\n(.*?)\nendstream", template_pdf, re.S):
        out.append(zlib.decompress(m.group(1)))
    return out


def _f(v: float) -> str:
    return f"{v:.3f}"


def _g(v: float) -> str:
    """A number the way the template writer prints it."""
    t = f"{v:.3f}".rstrip("0").rstrip(".")
    return "0" if t in ("-0", "") else t


def _cr_controls(px: np.ndarray):
    n = len(px)
    for i in range(n - 1):
        p0 = px[max(i - 1, 0)]
        p1, p2 = px[i], px[i + 1]
        p3 = px[min(i + 2, n - 1)]
        yield p1, p1 + (p2 - p0) / 6.0, p2 - (p3 - p1) / 6.0, p2


def catmull_rom(points: np.ndarray, samples: int = 24) -> np.ndarray:
    """The Catmull-Rom curve through ``points``, densely sampled."""
    out = [points[:1]]
    t = np.linspace(0.0, 1.0, samples + 1)[1:, None]
    for p1, c1, c2, p2 in _cr_controls(np.asarray(points, dtype=np.float64)):
        out.append((1 - t) ** 3 * p1 + 3 * (1 - t) ** 2 * t * c1 + 3 * (1 - t) * t**2 * c2 + t**3 * p2)
    return np.concatenate(out)


def _catmull_rom_ops(px: np.ndarray) -> list[str]:
    ops = [f"{_f(px[0, 0])} {_f(px[0, 1])} m"]
    n = len(px)
    if n == 1:
        ops.append(f"{_f(px[0, 0])} {_f(px[0, 1])} l")
        return ops
    for _, c1, c2, p2 in _cr_controls(px):
        ops.append(f"{_f(c1[0])} {_f(c1[1])} {_f(c2[0])} {_f(c2[1])} {_f(p2[0])} {_f(p2[1])} c")
    return ops


def export_pdf(
    tpl: Template,
    template_pdf: bytes,
    filled: Filled,
    *,
    display: tuple[float, float, float] = (0.97, 6.0, 8.0),
    drop_pages: tuple[int, ...] = (),
    seed: int = 0,
    marks: bool = True,
    reverse: bool = False,
    pen: str = "nested",
    background: bool = False,
    drop_corner: int | None = None,
    rotate: int = 0,
    page_rotate: int = 0,
    drop_bits: tuple[int, ...] = (),
    other_pens: bool = False,
    xref_eol: bytes = b"\r\n",
) -> bytes:
    """reMarkable-like export of the filled template.

    ``display = (scale, dx, dy)`` places the template page on the export
    page (the person writes into the cells where they are displayed).

    ``pen`` is how the strokes are written:

    * ``"nested"``: one ``q <px->pt cm>`` around all strokes, the width in
      pixels, ``S`` inside the same ``q``/``Q``;
    * ``"restore"``: every stroke is built as ``q <cm> <path> Q`` and stroked
      after the ``Q`` with the width in points, so the path coordinates must
      be taken under the CTM of construction (ISO 32000-1 8.5.2).

    ``background`` paints a white page-sized ``re f`` (in pixels) under everything (an
    opaque page background, as many exporters write). ``drop_corner`` (0..3:
    TL, TR, BL, BR) leaves that corner mark out, like a cropped export;
    ``drop_bits`` leaves out those bits of the page code (if printed).

    ``rotate`` (0, 90, 180, 270) turns the whole page content counter-
    clockwise in user space (the MediaBox becomes landscape for 90/270);
    ``page_rotate`` is the page's ``/Rotate`` (clockwise when displayed). The
    template looks upright when both are equal.

    ``other_pens`` adds, on every page, a translucent yellow highlighter
    stroke across the first row of cells and a white-pen stroke through the
    middle of the second row (neither is handwriting).

    ``xref_eol`` ends the cross-reference rows (``b"\n"``: 19-byte rows).
    """
    rng = np.random.default_rng(seed + 1)
    W, H = 445.0, 594.0
    scale, dx, dy = display
    streams = template_page_streams(template_pdf)
    if not marks:
        # Background flattened: drop every filled path (labels and marks).
        streams = [re.sub(rb"[^\n]* f\n", b"", s) for s in streams]

    if drop_bits:
        out_streams = []
        for page, st in enumerate(streams):
            for m in tpl.marks_on(page, "bit"):
                if m.index in drop_bits:
                    line = f"{_g(m.x0)} {_g(H - m.y1)} {_g(m.x1 - m.x0)} {_g(m.y1 - m.y0)} re f\n".encode()
                    assert line in st, line
                    st = st.replace(line, b"", 1)
            out_streams.append(st)
        streams = out_streams
    if drop_corner is not None:
        out_streams = []
        for page, st in enumerate(streams):
            (m,) = [m for m in tpl.marks_on(page, "corner") if m.index == drop_corner]
            line = f"{_g(m.x0)} {_g(H - m.y1)} {_g(m.x1 - m.x0)} {_g(m.y1 - m.y0)} re f\n".encode()
            assert line in st, line
            out_streams.append(st.replace(line, b"", 1))
        streams = out_streams

    def to_export(pts: np.ndarray) -> np.ndarray:
        return pts * scale + np.array([dx, dy])

    objects: dict[int, bytes] = {}
    next_id = [10]

    def new(body: bytes) -> int:
        i = next_id[0]
        next_id[0] += 1
        objects[i] = body
        return i

    page_ids = []
    for page in range(tpl.num_pages):
        if page in drop_pages:
            continue
        form = streams[page]
        form_id = new(b"<< /Type /XObject /Subtype /Form /BBox [0 0 445 594] /Matrix [1 0 0 1 0 0] "
                      b"/Resources << >> /Length %d >>\nstream\n" % len(form) + form + b"\nendstream")
        # Stream 1 (uncompressed): grid + template, the template scaled into
        # place: user space y-up, so the y offset is measured from the bottom.
        e, f = dx, H - (scale * H + dy)
        # The background in device pixels (1404 x 1872: aspect exactly 0.75).
        grid = [f"q {RM_SCALE:.6f} 0 0 {-RM_SCALE:.6f} 0 {H:.0f} cm 1 g 0 0 1404 1872 re f Q"] if background else []
        grid.append("q 0.25 w 0.8 0.8 0.8 RG")
        x = 16.49
        while x < W:
            grid.append(f"{_f(x)} 0 m {_f(x)} {_f(H)} l S")
            x += 16.49
        y = 16.49
        while y < H:
            grid.append(f"0 {_f(y)} m {_f(W)} {_f(y)} l S")
            y += 16.49
        grid.append("Q")
        s1 = ("\n".join(grid) + f"\nq {scale:.5f} 0 0 {scale:.5f} {_f(e)} {_f(f)} cm /Tpl Do Q\n").encode("ascii")
        s1_id = new(b"<< /Length %d >>\nstream\n" % len(s1) + s1 + b"\nendstream")
        # Stream 2 (compressed): the pen, in device pixels, y down.
        cm = f"{RM_SCALE:.6f} 0 0 {-RM_SCALE:.6f} 0 {H:.0f} cm"
        if pen == "nested":
            ink = [f"q {cm}", "1 J 1 j 0 0 0 RG", f"{PEN_PX:.3f} w"]
        elif pen == "restore":
            ink = ["1 J 1 j 0 0 0 RG"]
        else:
            raise ValueError(pen)
        k = 0
        for p, stroke, curve in filled.order:
            if p != page:
                continue
            px = to_export(stroke) / RM_SCALE
            if pen == "nested" and k % 5 == 0:
                ink.append("q")
            if pen == "restore":
                ink.append(f"q {cm}")
            if curve:
                ink.extend(_catmull_rom_ops(px))
            else:
                ink.append(f"{_f(px[0, 0])} {_f(px[0, 1])} m")
                ink.extend(f"{_f(a)} {_f(b)} l" for a, b in px[1:])
                if len(px) == 1:
                    ink.append(f"{_f(px[0, 0])} {_f(px[0, 1])} l")
            if pen == "restore":
                ink.append(f"Q {PEN_PX * RM_SCALE:.3f} w S")
            else:
                ink.append("S")
            if pen == "nested" and k % 5 == 4:
                ink.append("Q")
            k += 1
        if pen == "nested":
            if k % 5 != 0:
                ink.append("Q")
            ink.append("Q")
        if other_pens:
            rows = sorted({(c.row, c.baseline, c.y0, c.y1) for c in tpl.cells_on(page)})
            c0, c1 = tpl.geometry.cells_left, tpl.geometry.cells_right
            (_, b0, _, _), (_, _, t1, u1) = rows[0], rows[1]
            for (x0, y0), (x1, y1), pen_ops in (((c0, b0 - 4), (c1, b0 - 4), "/HL gs 1 1 0 RG 12 w"),
                                                ((c0 + 3, 0.5 * (t1 + u1)), (c1 - 3, 0.5 * (t1 + u1)), "1 G 1.27 w")):
                (ax, ay), (bx, by) = to_export(np.array([[x0, y0], [x1, y1]]))
                ink.append(f"q {pen_ops} {_f(ax)} {_f(H - ay)} m {_f(bx)} {_f(H - by)} l S Q")
        s2 = zlib.compress(("\n".join(ink) + "\n").encode("ascii"))
        len_id = new(b"%d" % len(s2))
        s2_id = new(b"<< /Length %d 0 R /Filter /FlateDecode >>\nstream\n" % len_id + s2 + b"\nendstream")
        rot_cm = {0: None, 90: (0, 1, -1, 0, H, 0), 180: (-1, 0, 0, -1, W, H), 270: (0, -1, 1, 0, 0, W)}[rotate]
        if rot_cm is not None:
            pre = new(b"<< /Length %d >>\nstream\n" % 0 + b"\nendstream")
            body = ("q " + " ".join(f"{v:g}" for v in rot_cm) + " cm\n").encode("ascii")
            objects[pre] = b"<< /Length %d >>\nstream\n" % len(body) + body + b"\nendstream"
            post = new(b"<< /Length 2 >>\nstream\nQ\n\nendstream")
            s1_id = (pre, s1_id)
            s2_id = (s2_id, post)
        page_ids.append((page, s1_id, s2_id, form_id))
    if reverse:
        page_ids.reverse()
    # Page tree: root -> two intermediate nodes -> pages; MediaBox inherited.
    half = (len(page_ids) + 1) // 2
    groups = [page_ids[:half], page_ids[half:]]
    node_ids = []
    root_id = 2
    for grp in groups:
        node_id = next_id[0]
        next_id[0] += 1
        kids = []
        for page, s1_id, s2_id, form_id in grp:
            refs = [r for part in (s1_id, s2_id) for r in (part if isinstance(part, tuple) else (part,))]
            extra = " /MediaBox [0 0 594 445]" if rotate in (90, 270) else ""
            extra += f" /Rotate {page_rotate}" if page_rotate else ""
            pid = new(f"<< /Type /Page /Parent {node_id} 0 R /Contents [{' '.join(f'{r} 0 R' for r in refs)}]"
                      f"{extra} /Resources << /XObject << /Tpl {form_id} 0 R >> "
                      f"/ExtGState << /HL << /CA 0.35 >> >> >> >>".encode("ascii"))
            kids.append(pid)
        objects[node_id] = (f"<< /Type /Pages /Parent {root_id} 0 R /MediaBox [0 0 445 594] "
                            f"/Kids [{' '.join(f'{k} 0 R' for k in kids)}] /Count {len(kids)} >>").encode("ascii")
        node_ids.append((node_id, len(kids)))
    objects[root_id] = (f"<< /Type /Pages /Kids [{' '.join(f'{n} 0 R' for n, _ in node_ids)}] "
                        f"/Count {sum(c for _, c in node_ids)} >>").encode("ascii")
    objects[1] = f"<< /Type /Catalog /Pages {root_id} 0 R >>".encode("ascii")
    # Objects in shuffled order, as an incremental writer might leave them.
    ids = sorted(objects)
    order = list(ids)
    rng.shuffle(order)
    out = bytearray(b"%PDF-1.7\r\n%\xb5\xed\xae\xfb\r\n")
    offsets = {}
    for i in order:
        offsets[i] = len(out)
        out += b"%d 0 obj\r\n" % i + objects[i] + b"\r\nendobj\r\n"
    xref = len(out)
    size = max(ids) + 1
    out += b"xref\r\n0 %d\r\n" % size
    for i in range(size):
        if i in offsets:
            out += b"%010d 00000 n" % offsets[i] + xref_eol
        else:
            out += b"0000000000 65535 f" + xref_eol
    out += b"trailer\r\n<< /Size %d /Root 1 0 R >>\r\nstartxref\r\n%d\r\n%%%%EOF\r\n" % (size, xref)
    return bytes(out)


def outline_bank(symbols, font: str, *, name: str = "person", variants: int = 3) -> SymbolBank:
    """A "person" whose handwriting is the outline of ``font``: one bank label
    per template symbol, a few variants that lean differently."""
    from deepcursive.glyphs import glyph_outline
    from deepcursive.ink import Ink
    from deepcursive.template import _font_for

    inks: dict[str, list[Ink]] = {}
    for sym in symbols:
        # Habit rows share the label of the plain row: their own shape (the
        # printed char, e.g. a slashed zero) is under "label:habit".
        key = f"{sym.label}:{sym.habit}" if sym.optional else sym.label
        path = _font_for(sym.char, font)
        contours = glyph_outline(path, ord(sym.char))
        if not contours:
            continue
        for v in range(variants):
            strokes = []
            for c in contours:
                pts = np.asarray(c, dtype=np.float32) * 100.0
                pts[:, 1] *= -1.0
                pts[:, 0] += (0.05 * v - 0.05) * pts[:, 1]
                strokes.append(pts)
            inks.setdefault(key, []).append(Ink(strokes))
    return SymbolBank.from_inks(inks, name=name)
