"""Tables (``tabular``, markdown pipe tables) and figure placeholders.

Parsing: :func:`parse_tabular` (LaTeX) and :func:`parse_pipe_table`
(markdown) build a :class:`~deepcursive.document.Table`.

Layout: :func:`layout_table` writes the cells with the same hand as the
text and draws the rules as slightly wobbly lines. Column widths follow the
content; a table wider than the text first wraps its text columns, then is
scaled down; below :data:`MIN_SCALE` it is reported as ``scaled`` (which
fails ``--strict``). Baselines stay on the grid: a row
takes one grid row, or two when a rule between rows needs the room. A table
is not split across pages unless it is taller than a page.
:func:`layout_figure` draws ``*.sketch.json`` descriptions in the writer's ink
and falls back to an empty hand-drawn frame for other or invalid figures.
"""

from __future__ import annotations

import math
import re
from typing import TYPE_CHECKING, Callable

import numpy as np

from . import handdrawn
from .displaymath import split_cells, split_rows
from .document import Figure, Inline, Issue, Table, TableCell

if TYPE_CHECKING:  # pragma: no cover
    from .layout import DocumentLayout

#: Readable minimum scale of a table (and of a cell line): below it the
#: table is still written, scaled, and reported.
MIN_SCALE = 0.6
#: Text size in tables, relative to body text.
TABLE_SCALE = 0.95

# --------------------------------------------------------------------------
# Parsing
# --------------------------------------------------------------------------

_RULE_CMD = re.compile(
    r"\s*\\(hline|toprule|midrule|bottomrule|cline\s*\{\s*(\d+)\s*-\s*(\d+)\s*\}|cmidrule\s*(\([^)]*\))?\s*\{\s*(\d+)\s*-\s*(\d+)\s*\}|"
    r"hhline\s*\{[^{}]*\}|specialrule\s*\{[^{}]*\}\s*\{[^{}]*\}\s*\{[^{}]*\}|addlinespace(\[[^\]]*\])?|noalign\s*\{[^{}]*\})"
)


def _group(text: str, i: int) -> tuple[str, int] | None:
    while i < len(text) and text[i] in " \t\n":
        i += 1
    if i >= len(text) or text[i] != "{":
        return None
    depth = 0
    j = i
    while j < len(text):
        c = text[j]
        if c == "\\":
            j += 2
            continue
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return text[i + 1 : j], j + 1
        j += 1
    return None


def parse_colspec(spec: str) -> tuple[list[str], list[float | None], list[int]]:
    """``l|c|p{3cm}`` -> alignments, widths (fraction of the text width), vertical rules."""
    from .latex import TEXTWIDTH_EM, length_em

    # Expand *{n}{...}
    for _ in range(10):
        m = re.search(r"\*\s*\{\s*(\d+)\s*\}\s*\{", spec)
        if m is None:
            break
        grp = _group(spec, m.end() - 1)
        if grp is None:
            break
        spec = spec[: m.start()] + grp[0] * int(m.group(1)) + spec[grp[1] :]
    align: list[str] = []
    widths: list[float | None] = []
    vrules = [0]
    i = 0
    while i < len(spec):
        c = spec[i]
        if c in "lcrS":
            align.append("c" if c == "S" else c)
            widths.append(None)
            vrules.append(0)
            i += 1
        elif c in "pmbX":
            if c == "X":
                align.append("p")
                widths.append(-1.0)  # share of the remaining width
                vrules.append(0)
                i += 1
                continue
            grp = _group(spec, i + 1)
            em = length_em(grp[0]) if grp else None
            align.append("p")
            widths.append(None if em is None else max(0.05, min(1.0, em / TEXTWIDTH_EM)))
            vrules.append(0)
            i = grp[1] if grp else i + 1
        elif c == "|":
            vrules[-1] += 1
            i += 1
        elif c in "@!><":
            grp = _group(spec, i + 1)
            i = grp[1] if grp else i + 1
        else:
            i += 1
    return align, widths, vrules


def parse_tabular(env: str, body: str, inline: Callable[[str], list[Inline]],
                  issues: list[Issue]) -> Table | None:
    """A ``tabular``-like environment body -> :class:`Table`."""
    text = body
    text = re.sub(r"^\s*\[[^\]]*\]", "", text)  # [t]
    if env in ("tabularx", "tabulary"):
        grp = _group(text, 0)
        if grp is not None:
            text = text[grp[1] :]
    grp = _group(text, 0)
    if grp is None:
        issues.append(Issue("raw", f"\\begin{{{env}}}" + body[:40], "table without a column spec"))
        return None
    align, widths, vrules = parse_colspec(grp[0])
    text = text[grp[1] :]
    # longtable heads (\endhead...) are just rows.
    text = re.sub(r"\\(endhead|endfirsthead|endfoot|endlastfoot)\b", "", text)

    rows: list[list[TableCell]] = []
    hrules: list[int] = []
    clines: dict[int, list[tuple[int, int]]] = {}
    pending_h = 0
    pending_c: list[tuple[int, int]] = []
    for raw in split_rows(text):
        # Rule commands at the start of the row.
        pos = 0
        while True:
            m = _RULE_CMD.match(raw, pos)
            if m is None:
                break
            cmd = m.group(1)
            if cmd.startswith(("hline", "toprule", "midrule", "bottomrule", "specialrule", "hhline")):
                pending_h += 1
            elif cmd.startswith("cline"):
                pending_c.append((int(m.group(2)) - 1, int(m.group(3)) - 1))
            elif cmd.startswith("cmidrule"):
                pending_c.append((int(m.group(5)) - 1, int(m.group(6)) - 1))
            pos = m.end()
        content = raw[pos:]
        if not content.strip():
            continue
        cells: list[TableCell] = []
        for cell_src in split_cells(content):
            cell_src = cell_src.strip()
            span, cell_align = 1, None
            m = re.match(r"\\multicolumn\s*\{\s*(\d+)\s*\}\s*", cell_src)
            if m:
                spec = _group(cell_src, m.end())
                inner = _group(cell_src, spec[1]) if spec else None
                if spec and inner:
                    span = max(1, int(m.group(1)))
                    a, _, _ = parse_colspec(spec[0])
                    cell_align = a[0] if a else None
                    if cell_align == "p":
                        cell_align = "l"
                    cell_src = inner[0] + cell_src[inner[1] :]
            m = re.match(r"\\multirow\s*\{[^{}]*\}\s*(\[[^\]]*\])?\s*\{[^{}]*\}\s*", cell_src)
            if m:
                inner = _group(cell_src, m.end())
                if inner:
                    cell_src = inner[0] + cell_src[inner[1] :]
            cells.append(TableCell(inline(cell_src), span, cell_align))
        rows.append(cells)
        hrules.append(pending_h)
        if pending_c:
            clines[len(rows) - 1] = pending_c
        pending_h, pending_c = 0, []
    if not rows:
        return None
    hrules.append(pending_h)
    if pending_c:
        clines[len(rows)] = pending_c
    ncols = max(len(align), max(sum(c.span for c in row) for row in rows))
    while len(align) < ncols:
        align.append("l")
        widths.append(None)
        vrules.append(0)
    return Table(rows, align, widths, vrules, hrules, clines)


_PIPE_ROW = re.compile(r"^\s*\|?(.*?)\|?\s*$")
_PIPE_SEP = re.compile(r"^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?\s*$")


def is_pipe_separator(line: str) -> bool:
    return bool(_PIPE_SEP.match(line)) and ("|" in line or line.count("-") >= 3)


def _pipe_cells(line: str) -> list[str]:
    """Cells of a pipe-table row.

    A ``|`` inside inline math (``$|x|$``) or a code span does not end a
    cell; ``\\|`` is a literal bar outside math and stays ``\\|`` (a norm)
    inside it.
    """
    body = _PIPE_ROW.match(line).group(1)
    cells, buf, k = [], [], 0
    math = False  # inside $...$
    code = ""  # the backtick run that opened a code span
    while k < len(body):
        ch = body[k]
        if code:
            if body.startswith(code, k):
                buf.append(code)
                k += len(code)
                code = ""
                continue
            buf.append(ch)
            k += 1
            continue
        if ch == "\\" and k + 1 < len(body):
            nxt = body[k + 1]
            buf.append(nxt if nxt == "|" and not math else ch + nxt)
            k += 2
            continue
        if ch == "`":
            run = re.match(r"`+", body[k:]).group(0)
            if body.find(run, k + len(run)) >= 0:
                code = run
            buf.append(run)
            k += len(run)
            continue
        if ch == "$":
            math = not math
        if ch == "|" and not math:
            cells.append("".join(buf).strip())
            buf = []
        else:
            buf.append(ch)
        k += 1
    cells.append("".join(buf).strip())
    return cells


def parse_pipe_table(lines: list[str], inline: Callable[[str], list[Inline]],
                     issues: list[Issue] | None = None) -> Table:
    """Markdown pipe table: header row, ``---`` separator row, body rows.

    Cells beyond the number of columns are left out (as in GFM) and
    reported in ``issues``.
    """
    header = _pipe_cells(lines[0])
    seps = _pipe_cells(lines[1])
    align = []
    for s in seps:
        s = s.strip()
        if s.startswith(":") and s.endswith(":"):
            align.append("c")
        elif s.endswith(":"):
            align.append("r")
        else:
            align.append("l")
    ncols = max(len(header), len(align))
    rows = [header] + [_pipe_cells(line) for line in lines[2:]]
    out = []
    for row in rows:
        extra = [c for c in row[ncols:] if c]
        if extra and issues is not None:
            issues.append(Issue("lost", " | ".join(row), f"table row has more cells than the {ncols} columns"))
        row = (row + [""] * ncols)[:ncols]
        out.append([TableCell(inline(c)) for c in row])
    align = (align + ["l"] * ncols)[:ncols]
    hrules = [0, 1] + [0] * (len(out) - 1)
    return Table(out, align, [None] * ncols, [0] * (ncols + 1), hrules, {})


# --------------------------------------------------------------------------
# Layout
# --------------------------------------------------------------------------


def _ink_extent(box) -> tuple[float, float]:
    """True ascent/descent of the ink of a box (not the text-line minimum)."""
    if not box.strokes:
        return 0.0, 0.0
    pts = np.concatenate(box.strokes, axis=0)
    return max(0.0, float(-pts[:, 1].min())), max(0.0, float(pts[:, 1].max()))


def _line(p0, p1, rng, length_hint: float) -> np.ndarray:
    return handdrawn.wobbly_line(p0, p1, rng, wobble=0.004, max_wobble=min(1.2, 0.01 * length_hint + 0.4))


def layout_table(dl: DocumentLayout, table: Table) -> None:
    from .layout import _scaled, break_lines, inline_words, InkBox

    o = dl.opt
    rng = dl.rng
    setter = dl.setter
    size = o.font_size * TABLE_SCALE
    ncols = len(table.align)
    pad = 0.6 * size
    space = o.word_gap * size

    dl.pages.table_cells_source += sum(len(row) for row in table.rows)

    # Words of every cell, laid out once.
    grid: list[list[tuple[TableCell, int, list]]] = []  # (cell, first column, words)
    for row in table.rows:
        col = 0
        items = []
        for cell in row:
            if col >= ncols:
                break
            span = min(cell.span, ncols - col)
            words = inline_words(cell.inlines, setter, size)
            items.append((cell, col, span, words))
            col += span
        grid.append(items)

    def natural(words) -> float:
        lines = break_lines(words, 1e9, 1e9, space)
        width = 0.0
        for line in lines:
            width = max(width, sum(w.box.width for w in line) + space * sum(1 for w in line[1:] if w.space_before))
        return width

    def minimum(words) -> float:
        return max((w.box.width for w in words), default=0.0)

    nat = [0.0] * ncols
    mins = [0.0] * ncols
    for items in grid:
        for cell, col, span, words in items:
            if span == 1:
                nat[col] = max(nat[col], natural(words))
                mins[col] = max(mins[col], minimum(words))
    widths = list(nat)
    text_width = o.text_width
    for c, w in enumerate(table.widths):
        if w is not None and w > 0:
            widths[c] = max(mins[c], w * text_width - 2 * pad)
    # Spanning cells widen their columns when needed.
    for items in grid:
        for cell, col, span, words in items:
            if span > 1:
                need = natural(words) - (sum(widths[col : col + span]) + 2 * pad * (span - 1))
                if need > 0:
                    for c in range(col, col + span):
                        widths[c] += need / span
    rule_gap = 1.5
    total = sum(widths) + 2 * pad * ncols + rule_gap * sum(table.vrules)
    # X columns share the remaining width.
    xcols = [c for c, w in enumerate(table.widths) if w is not None and w < 0]
    if xcols and total < text_width:
        extra = (text_width - total) / len(xcols)
        for c in xcols:
            widths[c] += extra
        total = text_width
    # Too wide: wrap the columns that can wrap (water-filling down to their longest word).
    if total > text_width:
        over = total - text_width
        wrappable = [c for c in range(ncols) if widths[c] > mins[c] + 1.0]
        lo, hi = 0.0, max(widths)
        if wrappable:
            def shrunk(cap):
                return sum(max(mins[c], min(widths[c], cap)) if c in wrappable else widths[c]
                           for c in range(ncols))
            base = sum(widths)
            for _ in range(40):
                mid = 0.5 * (lo + hi)
                if base - shrunk(mid) >= over:
                    lo = mid
                else:
                    hi = mid
            cap = lo
            widths = [max(mins[c], min(widths[c], cap)) if c in wrappable else widths[c] for c in range(ncols)]
            total = sum(widths) + 2 * pad * ncols + rule_gap * sum(table.vrules)
    scale = 1.0
    if total > text_width:
        scale = text_width / total
        if scale < dl.opt.readable_scale(MIN_SCALE):
            dl.report(Issue("scaled", _table_source(table), "table wider than the text even at the smallest size"))

    # Column x positions (relative to the table's left edge, unscaled).
    xs = []
    x = 0.0
    for c in range(ncols):
        x += rule_gap * table.vrules[c]
        xs.append(x)
        x += widths[c] + 2 * pad
    right_edge = x + rule_gap * table.vrules[ncols]
    col_left = [x for x in xs]
    col_right = [xs[c] + widths[c] + 2 * pad for c in range(ncols)]
    vrule_x = []  # (x, count) at each boundary
    for c in range(ncols + 1):
        if c == 0:
            bx = 0.0
        elif c == ncols:
            bx = right_edge
        else:
            bx = 0.5 * (col_right[c - 1] + col_left[c])
        vrule_x.append(bx)

    # Lines of every cell.
    pitch = o.pitch / scale  # unscaled units: after scaling, rows land on the grid
    cell_clearance = o.clearance / scale
    line_step = o.min_line_rows * pitch if scale >= 0.85 else pitch
    rows_out = []  # per row: (cells_out, last_y, asc, row_bottom)
    for items in grid:
        cells_out = []
        for cell, col, span, words in items:
            left = col_left[col] + pad
            right = col_right[col + span - 1] - pad
            width = max(1.0, right - left)
            lines = break_lines(words, width + 0.5, width + 0.5, space) if words else []
            boxes = [dl._line_box(line, space, size) for line in lines]
            for b in boxes:
                if b.width > width + 0.5:
                    dl._report_scale(scale * width / b.width, _table_source(table), MIN_SCALE)
            boxes = [(_scaled(b, width / b.width) if b.width > width + 0.5 else b) for b in boxes]
            a = cell.align or table.align[col]
            if span > 1 and cell.align is None:
                a = "c"
            ys: list[float] = []
            prev_desc = 0.0
            for k, b in enumerate(boxes):
                b_asc, b_desc = _ink_extent(b)
                if k == 0:
                    cy = 0.0
                else:
                    cy = ys[-1] + line_step
                    while (cy - b_asc) - (ys[-1] + prev_desc) < cell_clearance:
                        cy += pitch
                ys.append(cy)
                prev_desc = b_desc
            cells_out.append((left, width, a, boxes, ys))
        # Ink extents of the first line and lowest point of the row.
        first_asc = 0.0
        last_y = 0.0
        row_bottom = 0.0
        for left, width, a, boxes, ys in cells_out:
            if boxes:
                first_asc = max(first_asc, _ink_extent(boxes[0])[0])
                last_y = max(last_y, ys[-1])
                for b, cy in zip(boxes, ys):
                    row_bottom = max(row_bottom, cy + _ink_extent(b)[1])
        asc = max(first_asc, 0.5 * size)
        row_bottom = max(last_y, row_bottom)
        rows_out.append((cells_out, last_y, asc, row_bottom))

    # Vertical positions: baselines on (scaled) grid rows.
    clearance = max(3.0, 0.75 * o.clearance) / scale
    baselines = []
    rule_y: dict[int, float] = {}
    y = 0.0
    for r, (cells_out, last_y, asc, row_bottom) in enumerate(rows_out):
        if r == 0:
            y = 0.0
            if table.hrules[0] or 0 in table.clines:
                rule_y[0] = -asc - clearance
        else:
            _, prev_last_y, _, prev_row_bottom = rows_out[r - 1]
            prev_bottom = baselines[-1] + prev_row_bottom
            has_rule = table.hrules[r] > 0 or r in table.clines
            need = (2 * clearance + 0.8 * (table.hrules[r] > 1) * 2.5) if has_rule else cell_clearance
            y = baselines[-1] + prev_last_y + (pitch if has_rule else line_step)
            while (y - asc) - prev_bottom < need:
                y += pitch
            if has_rule:
                rule_y[r] = 0.5 * (prev_bottom + (y - asc))
        baselines.append(y)
    last = len(rows_out) - 1
    bottom = baselines[last] + rows_out[last][3]
    if table.hrules[-1] or len(rows_out) in table.clines:
        rule_y[len(rows_out)] = bottom + clearance

    # Pre-lay out per-row footnote lines so chunking accounts for the rows they take.
    row_notes = []
    for row_items in grid:
        notes = [n for _, _, _, words in row_items for w in words for n in w.footnotes]
        row_notes.append(dl._note_lines(tuple(notes), o.font_size) if notes else [])

    # Split into chunks that fit on a page (only for tables taller than a page).
    page_rows = (o.last_row - o.first_row) * o.pitch / scale
    chunks = []
    start = 0
    while start < len(rows_out):
        end = start + 1
        top = baselines[start] - rows_out[start][2] - 2 * clearance
        chunk_notes = list(row_notes[start])
        chunk_top = min(baselines[start] - rows_out[start][2] - clearance,
                        rule_y.get(start, baselines[start]))
        chunk_asc = (baselines[start] - chunk_top + 1.5) * scale
        start_row = o.first_row
        while start_row * o.pitch - chunk_asc < (o.first_row - 1.2) * o.pitch:
            start_row += 1
        while end < len(rows_out):
            cand = chunk_notes + row_notes[end]
            # The rows the footnotes really take: tall footnote lines (fractions)
            # need more than one row each, so count them like the page does.
            note_rows, y_rule, _ = dl.pages._note_layout(cand)
            r_bottom = baselines[end] + rows_out[end][3]
            if r_bottom - top > page_rows - note_rows * o.pitch / scale:
                break
            chunk_bot = max(
                r_bottom + clearance,
                rule_y.get(end + 1, r_bottom + clearance)
                + (2.5 * max(0, table.hrules[end + 1] - 1) if end + 1 == len(rows_out) else 0.0),
            )
            limit_y = o.page_height - 0.5 * o.pitch
            if note_rows:
                if start_row > o.last_row - note_rows:
                    break
                limit_y = min(limit_y, (o.last_row - note_rows + 1.0) * o.pitch)
                if y_rule is not None:
                    limit_y = min(limit_y, y_rule - dl.pages.CLEARANCE)
            if start_row * o.pitch + (chunk_bot - baselines[start] + 1.5) * scale > limit_y:
                break
            chunk_notes = cand
            end += 1
        chunks.append((start, end))
        start = end

    if table.caption and table.caption_above:
        if chunks:
            s0, e0 = chunks[0]
            top0 = rule_y.get(s0, baselines[s0] - rows_out[s0][2] - clearance)
            bot0 = rule_y.get(e0, baselines[e0 - 1] + rows_out[e0 - 1][3] + clearance)
            table_rows = int(math.ceil((bot0 - top0) * scale / o.pitch))
            cap_rows = max(1 + o.extra_skip, o.min_line_rows) + 1 + o.extra_skip
            dl.pages.keep_rows(min(o.last_row - o.first_row, cap_rows + table_rows))
        dl.caption(table.caption)
    dl.pages.skip(1)
    for start, end in chunks:
        origin = baselines[start]
        strokes = []
        cell_ranges = []
        for r in range(start, end):
            cells_out, last_y, asc, row_bottom = rows_out[r]
            for (cell, _, _, _), (left, width, a, boxes, ys) in zip(grid[r], cells_out):
                s0 = len(strokes)
                line_ys = []
                for box, cy in zip(boxes, ys):
                    if a == "r":
                        bx = left + width - box.width
                    elif a == "c":
                        bx = left + 0.5 * (width - box.width)
                    else:
                        bx = left
                    by = baselines[r] - origin + cy
                    strokes.extend(box.shifted(bx, by))
                    if box.strokes:
                        line_ys.append(by)
                cell_ranges.append((cell, s0, len(strokes), baselines[r] - origin, line_ys))
        rules_start = len(strokes)
        # Horizontal rules.
        top_y = None
        bot_y = None
        for r in range(start, end + 1):
            if r not in rule_y:
                continue
            if r == end and end != len(rows_out):
                continue  # drawn at the top of the next chunk
            yy = rule_y[r] - origin
            top_y = yy if top_y is None else min(top_y, yy)
            bot_y = yy if bot_y is None else max(bot_y, yy)
            for k in range(max(1, table.hrules[r]) if table.hrules[r] else 0):
                off = k * 2.5
                strokes.append(_line((0.0 + float(rng.normal(0, 0.5)), yy + off),
                                     (right_edge + float(rng.normal(0, 0.5)), yy + off), rng, right_edge))
            for c0, c1 in table.clines.get(r, []):
                c0, c1 = max(0, c0), min(ncols - 1, c1)
                strokes.append(_line((col_left[c0] + 1.0, yy), (col_right[c1] - 1.0, yy), rng,
                                     col_right[c1] - col_left[c0]))
        # Vertical rules: per boundary, runs of rows in which no cell spans across it.
        bands = []
        for r in range(start, end):
            top = rule_y.get(r)
            if top is None:
                top = (baselines[r] - rows_out[r][2] - clearance) if r == start else \
                    0.5 * (baselines[r - 1] + rows_out[r - 1][3]
                           + baselines[r] - rows_out[r][2])
            bot = rule_y.get(r + 1)
            if bot is None:
                bot = (baselines[r] + rows_out[r][3] + clearance) \
                    if r == end - 1 else \
                    0.5 * (baselines[r] + rows_out[r][3]
                           + baselines[r + 1] - rows_out[r + 1][2])
            covered = set()
            for cell, col, span, words in grid[r]:
                covered.update(range(col + 1, col + span))
            bands.append((top - origin, bot - origin, covered))
        for c, count in enumerate(table.vrules):
            if not count:
                continue
            runs = []
            for top, bot, covered in bands:
                if c in covered:
                    runs.append(None)
                elif runs and runs[-1] is not None:
                    runs[-1][1] = bot
                else:
                    runs.append([top, bot])
            for run in runs:
                if run is None:
                    continue
                v_top, v_bot = run
                for k in range(count):
                    vx = vrule_x[c] + (k - 0.5 * (count - 1)) * rule_gap
                    strokes.append(_line((vx + float(rng.normal(0, 0.3)), v_top - 0.5),
                                         (vx + float(rng.normal(0, 0.3)), v_bot + 0.5), rng, v_bot - v_top))
        if not strokes:
            continue
        k = np.float32(scale)
        strokes = [s * k for s in strokes]
        pts = np.concatenate(strokes, axis=0)
        box = InkBox(strokes, right_edge * scale, max(0.0, float(-pts[:, 1].min())),
                     max(0.0, float(pts[:, 1].max())))
        x0 = o.text_left + 0.5 * (o.text_width - box.width)
        x0 = max(o.text_left - 0.5 * o.pitch, x0)
        # Footnotes of the cells go to the bottom of the page this part is on.
        note_lines = [line for r in range(start, end) for line in row_notes[r]] or None
        with dl.pages.placing(record=False):
            px, py = dl.pages.place(box, x0, wobble=False, block=True, notes=note_lines)
        page_idx = len(dl.pages.pages) - 1
        placed_table_strokes = dl.pages.pages[page_idx].strokes[-len(strokes):]
        table_group = dl.pages.next_group_id("table")
        for cell, s0, s1, row_y, line_ys in cell_ranges:
            cstrokes = placed_table_strokes[s0:s1]
            if cstrokes or not cell.inlines:
                dl.pages.table_cells_rendered += 1
            if cstrokes:
                row_base = float(py + row_y * scale)
                dl.pages.record_block(
                    page_idx,
                    "cell",
                    cstrokes,
                    baseline=row_base,
                    nominal_baseline=row_base,
                    group=table_group,
                    record_baseline=False,
                )
                for by in line_ys:
                    ly = float(py + by * scale)
                    dl.pages.record_baseline(page_idx, "cell", ly, ly)
        rule_strokes = placed_table_strokes[rules_start:]
        if rule_strokes:
            dl.pages.record_block(
                page_idx,
                "rule",
                rule_strokes,
                role="table_rule",
                group=table_group,
                record_baseline=False,
            )
    if table.caption and not table.caption_above:
        dl.caption(table.caption)


def _table_source(table: Table) -> str:
    from .document import plain_text

    first = table.rows[0] if table.rows else []
    return "table: " + " | ".join(plain_text(c.inlines) for c in first)


def layout_figure(dl: DocumentLayout, fig: Figure) -> None:
    """Draw a ``*.sketch.json`` plot or an empty hand-drawn frame, plus caption."""
    o = dl.opt
    rng = dl.rng
    from . import sketch

    sketch_error: str | None = None
    if sketch.is_sketch_name(fig.what):
        try:
            spec = sketch.load_sketch(fig.what, dl.base_dir)
            box, width = sketch.sketch_box(dl, spec, rng, default_width=fig.width)
        except sketch.SketchError as exc:
            sketch_error = str(exc)
        else:
            dl.pages.skip(1)
            x0 = o.text_left + 0.5 * (o.text_width - width)
            with dl.pages.placing(kind="figure"):
                dl.pages.place(box, x0, wobble=False, block=True)
            if fig.caption:
                dl.caption(fig.caption)
            return
    width = max(0.2, min(1.0, fig.width)) * o.text_width
    rows = max(3, min(10, int(round(width * 0.55 / o.pitch))))
    height = rows * o.pitch - 0.5 * o.pitch
    j = lambda s: float(rng.normal(0.0, s))  # noqa: E731
    corners = [(j(0.8), -height + j(0.8)), (width + j(0.8), -height + j(0.8)),
               (width + j(0.8), j(0.8)), (j(0.8), j(0.8))]
    strokes = [handdrawn.polyline(corners + [corners[0]], rng, wobble=0.004, max_wobble=1.2)]
    # Two light diagonals: the usual mark of "a picture goes here".
    strokes.append(handdrawn.wobbly_line((0.12 * width, -0.15 * height), (0.88 * width, -0.85 * height), rng,
                                         wobble=0.003, max_wobble=1.0))
    strokes.append(handdrawn.wobbly_line((0.12 * width, -0.85 * height), (0.88 * width, -0.15 * height), rng,
                                         wobble=0.003, max_wobble=1.0))
    label = fig.what.rsplit("/", 1)[-1] if fig.what else ""
    if label:
        size = 0.8 * o.font_size
        word = dl.setter.word(label, size)
        if word.width > 0.8 * width:
            from .layout import _scaled

            word = _scaled(word, 0.8 * width / word.width)
        # Clear the middle of the cross for the label.
        strokes = strokes[:1] + [s for s in strokes[1:]]
        lx = 0.5 * (width - word.width)
        ly = -0.5 * height + 0.3 * size
        mid_strokes = []
        for s in strokes[1:]:
            keep = ~((np.abs(s[:, 0] - 0.5 * width) < 0.5 * word.width + 4.0)
                     & (np.abs(s[:, 1] + 0.5 * height) < 0.6 * size + 3.0))
            # Split the diagonal where it crosses the label.
            idx = np.flatnonzero(np.diff(np.concatenate([[0], keep.astype(int), [0]])))
            for a, b in zip(idx[::2], idx[1::2]):
                if b - a > 1:
                    mid_strokes.append(s[a:b])
        strokes = strokes[:1] + mid_strokes + word.shifted(lx, ly)
    from .layout import InkBox

    box = InkBox(strokes, width, height + 1.0, 1.0)
    dl.pages.skip(1)
    x0 = o.text_left + 0.5 * (o.text_width - width)
    with dl.pages.placing(kind="figure"):
        dl.pages.place(box, x0, wobble=False, block=True)
    if sketch_error is not None:
        from .document import Issue

        dl.report(Issue("lost", fig.what, f"sketch not drawn: {sketch_error}"))
    if fig.caption:
        dl.caption(fig.caption)


__all__ = ["layout_figure", "layout_table", "parse_colspec", "parse_pipe_table", "parse_tabular",
           "is_pipe_separator"]
