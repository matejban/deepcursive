"""Display math: environments -> blocks, and top-level splitting of formulas.

:func:`parse_display` turns the body of a display environment (``equation``,
``align``, ``gather``, ``\\[...\\]``...) into :class:`DisplayMath` or
:class:`MathRows` blocks, with equation numbers and ``\\label`` targets.

:func:`top_level_breaks` finds the places where a long formula may be broken
(relations, binary ``+``/``-``, wide spaces), never inside braces, ``\\left``
... ``\\right``, parentheses or environments. The layout uses it to break
display formulas that are wider than the text and long inline formulas.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from . import inkprobe
from .document import Block, DisplayMath, MathRows
from .lengths import skip_row_spacing

# Environments laid out as rows (numbered unless starred).
ROW_ENVS = {
    "align": "align", "flalign": "align", "alignat": "align", "eqnarray": "eqnarray",
    "gather": "gather", "multline": "multline",
}
# Environments with one formula (numbered unless starred).
SINGLE_ENVS = ("equation",)
# Never numbered.
UNNUMBERED_ENVS = ("displaymath", "math")
# Row environments that may appear inside a formula.
INNER_ROW_ENVS = {"aligned": "align", "alignedat": "align", "split": "align", "gathered": "gather"}

DISPLAY_ENVS = (*ROW_ENVS, *SINGLE_ENVS, *UNNUMBERED_ENVS)


@dataclass
class Numbering:
    """Equation counter and the label table shared with the front end."""

    equation: int = 0
    labels: dict[str, str] = field(default_factory=dict)

    def next(self) -> str:
        self.equation += 1
        return str(self.equation)


_LABEL = re.compile(r"\\label\s*\{([^{}]*)\}")
_TAG = re.compile(r"\\tag(\*?)\s*\{([^{}]*)\}")
_NONUMBER = re.compile(r"\\(nonumber|notag)\b")


def _depth_scan(text: str):
    """Yield ``(index, depth)``; depth counts braces and ``\\begin``/``\\end``."""
    depth = 0
    i = 0
    n = len(text)
    while i < n:
        c = text[i]
        if c == "\\":
            if text.startswith(r"\begin", i):
                depth += 1
                yield i, depth - 1
                i += 6
                continue
            if text.startswith(r"\end", i):
                depth = max(0, depth - 1)
                yield i, depth
                i += 4
                continue
            yield i, depth
            i += 2  # the escaped character (\{, \\, \&) is not structure
            continue
        if c == "{":
            depth += 1
            yield i, depth - 1
        elif c == "}":
            depth = max(0, depth - 1)
            yield i, depth
        else:
            yield i, depth
        i += 1


def split_rows(text: str) -> list[str]:
    """Split at top-level ``\\\\`` (a ``[2pt]`` spacing after it is dropped, other brackets are kept)."""
    rows: list[str] = []
    start = 0
    skip_to = -1
    for i, depth in _depth_scan(text):
        if i < skip_to:
            continue
        if depth == 0 and text.startswith("\\\\", i):
            rows.append(text[start:i])
            start = skip_to = skip_row_spacing(text, i + 2)
    rows.append(text[start:])
    return rows


def split_cells(row: str) -> list[str]:
    """Split a row at top-level ``&``."""
    cells: list[str] = []
    start = 0
    for i, depth in _depth_scan(row):
        if depth == 0 and row[i] == "&":
            cells.append(row[start:i])
            start = i + 1
    cells.append(row[start:])
    return cells


def _clean(text: str) -> str:
    return " ".join(text.split())


def _row_meta(row: str) -> tuple[str, list[str], str | None, bool]:
    """Remove ``\\label``/``\\tag``/``\\nonumber`` from a row."""
    labels = _LABEL.findall(row)
    row = _LABEL.sub(" ", row)
    tag = None
    m = _TAG.search(row)
    if m:
        tag = m.group(2).strip() if m.group(1) else f"({m.group(2).strip()})"
        row = _TAG.sub(" ", row)
    nonumber = bool(_NONUMBER.search(row))
    row = _NONUMBER.sub(" ", row)
    return row, labels, tag, nonumber


def _tag_value(tag: str | None) -> str:
    """What ``\\ref`` writes for an equation tag: without its outer parentheses only."""
    if not tag:
        return "?"
    return tag[1:-1] if tag.startswith("(") and tag.endswith(")") else tag


def _inner_rows_env(body: str) -> tuple[str, str, str, str] | None:
    """``(before, kind, content, after)`` when the formula holds one inner row environment."""
    m = re.search(r"\\begin\{(%s)\}(\s*\[[^\]]*\])?(\{[^{}]*\})?" % "|".join(INNER_ROW_ENVS), body)
    if m is None:
        return None
    name = m.group(1)
    end = body.rfind(r"\end{%s}" % name)
    if end < 0:
        return None
    return body[: m.start()], INNER_ROW_ENVS[name], body[m.end() : end], body[end + len(name) + 6 :]


def parse_display(body: str, env: str | None, numbering: Numbering) -> list[Block]:
    """Blocks for display math.

    ``env`` is the environment name (with ``*`` when starred) or ``None``
    for ``\\[...\\]``/``$$...$$``.
    """
    starred = bool(env and env.endswith("*"))
    name = (env or "").rstrip("*")
    if name == "alignat":
        body = re.sub(r"^\s*\{[^{}]*\}", "", body)
    numbered = bool(name) and name not in UNNUMBERED_ENVS and not starred

    if name in ROW_ENVS:
        kind = ROW_ENVS[name]
        raw_rows = [r for r in split_rows(body)]
        while raw_rows and not raw_rows[-1].strip():
            raw_rows.pop()
        rows: list[list[str]] = []
        tags: list[str | None] = []
        for k, raw in enumerate(raw_rows):
            row, labels, tag, nonumber = _row_meta(raw)
            cells = [_clean(c) for c in split_cells(row)]
            if kind in ("gather", "multline"):
                cells = [" ".join(c for c in cells if c)]
            if kind == "multline":
                last = k == len(raw_rows) - 1
                if tag is None and numbered and not nonumber and last:
                    tag = f"({numbering.next()})"
            elif tag is None and numbered and not nonumber and any(cells):
                tag = f"({numbering.next()})"
            for label in labels:
                numbering.labels[label] = _tag_value(tag)
            if any(cells):
                rows.append(cells)
                tags.append(tag)
            elif tag is not None and tags:
                tags[-1] = tags[-1] or tag
        if not rows:
            return []
        return [MathRows(rows, kind, tags)]

    # One formula (equation, \[...\]): may hold aligned/split/gathered.
    row, labels, tag, nonumber = _row_meta(body)
    block_tag = tag
    if block_tag is None and numbered and not nonumber:
        block_tag = f"({numbering.next()})"
    for label in labels:
        numbering.labels[label] = _tag_value(block_tag)
    inner = _inner_rows_env(row)
    if inner is not None:
        before, kind, content, after = inner
        rows = []
        for raw in split_rows(content):
            r, more_labels, _, _ = _row_meta(raw)
            for label in more_labels:
                numbering.labels[label] = _tag_value(block_tag)
            cells = [_clean(c) for c in split_cells(r)]
            if kind == "gather":
                cells = [" ".join(c for c in cells if c)]
            if any(cells):
                rows.append(cells)
        if rows:
            if _clean(before):
                rows[0][0] = _clean(before + " " + rows[0][0])
            if _clean(after):
                rows[-1][-1] = _clean(rows[-1][-1] + " " + after)
            if len(rows) == 1 and len(rows[0]) == 1:
                return [DisplayMath(rows[0][0], block_tag)]
            return [MathRows(rows, kind, [None] * len(rows), block_tag)]
        return []
    rows_raw = [r for r in split_rows(row) if r.strip()]
    if len(rows_raw) > 1:  # "\\" in a single-formula environment: one formula per row
        return [MathRows([[_clean(" ".join(split_cells(r)))] for r in rows_raw], "gather",
                         [None] * len(rows_raw), block_tag)]
    latex = _clean(" ".join(split_cells(row)))
    if not latex:
        return []
    return [DisplayMath(latex, block_tag)]


# --------------------------------------------------------------------------
# Break points of a formula
# --------------------------------------------------------------------------

RELATIONS = frozenset(
    "= < > \\le \\leq \\ge \\geq \\ne \\neq \\approx \\equiv \\sim \\simeq \\cong \\propto "
    "\\ll \\gg \\to \\rightarrow \\Rightarrow \\implies \\iff \\Leftrightarrow \\Longrightarrow "
    "\\Longleftrightarrow \\longrightarrow \\mapsto \\leftarrow \\Leftarrow \\impliedby "
    "\\subset \\subseteq \\supset \\supseteq \\in \\notin \\leqslant \\geqslant \\doteq "
    "\\coloneqq".split()
)
BINARY = frozenset("+ - \\pm \\mp \\cdot \\times".split())
WIDE_SPACES = frozenset("\\quad \\qquad".split())
_OPERATOR_WORD = re.compile(
    r"\\(sum|prod|int|iint|iiint|oint|lim|limsup|liminf|max|min|sup|inf|sin|cos|tan|cot|sec|csc|"
    r"arcsin|arccos|arctan|sinh|cosh|tanh|log|ln|lg|exp|det|arg|deg|dim|gcd|operatorname|mathrm)$"
)
_OPENERS = "([{"
_CLOSERS = ")]}"


@dataclass(frozen=True)
class BreakPoint:
    """A place where a formula may be broken.

    ``start``/``end`` delimit the operator (a relation, ``+``, ``\\quad``...)
    in the source; ``kind`` is ``"space"``, ``"relation"``, ``"binary"`` or
    ``"atom"`` (between two top-level atoms, the last resort).
    """

    start: int
    end: int
    kind: str


# Commands whose arguments belong to them: never broken apart (``\\frac 1 2``
# and ``\\sqrt a`` are one atom, ``\\overset{!}{=}`` one relation).
_ARG_COMMANDS = {
    **dict.fromkeys("frac dfrac tfrac cfrac binom dbinom tbinom overset underset stackrel".split(), 2),
    **dict.fromkeys(
        "sqrt hat widehat bar overline underline vec dot ddot dddot tilde widetilde check breve acute "
        "grave mathring mathbf mathrm mathit mathbb mathcal mathsf mathtt mathfrak mathscr mathds "
        "boldsymbol bm text textrm textbf textit textnormal mbox operatorname boxed fbox cancel bcancel "
        "xcancel underbrace overbrace overrightarrow overleftarrow xrightarrow xleftarrow pmod".split(), 1),
}
# Of these, an optional [..] first.
_OPTIONAL_FIRST = ("sqrt", "xrightarrow", "xleftarrow")


def _arg_end(latex: str, i: int) -> tuple[int, str]:
    """End of one argument at ``latex[i]`` (spaces skipped) and its text."""
    n = len(latex)
    while i < n and latex[i].isspace():
        i += 1
    if i >= n:
        return i, ""
    if latex[i] == "{":
        depth = 0
        j = i
        while j < n:
            c = latex[j]
            if c == "\\":
                j += 2
                continue
            if c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
                if depth == 0:
                    return j + 1, latex[i + 1 : j]
            j += 1
        return n, latex[i + 1 :]
    m = re.match(r"\\([A-Za-z]+|.)", latex[i:])
    if m:
        return i + m.end(), m.group(0)
    return i + 1, latex[i]


def _with_arguments(latex: str, word: str, end: int) -> tuple[int, str | None]:
    """End of command ``word`` with its arguments; for ``\\overset`` and friends
    over a relation also that relation (the token then counts as it)."""
    k = end
    if word in _OPTIONAL_FIRST:
        m = re.match(r"\s*\[[^\]]*\]", latex[k:])
        if m:
            k += m.end()
    arg = ""
    for _ in range(_ARG_COMMANDS[word]):
        k, arg = _arg_end(latex, k)
    if word in ("overset", "underset", "stackrel"):
        base = arg.strip()
        return k, base if base in RELATIONS else None
    return k, None


def _tokens(latex: str):
    """Top-level tokens ``(start, end, text, depth)`` of a formula."""
    depth = 0  # braces, \left..\right, \begin..\end, ( [ \{
    i = 0
    n = len(latex)
    while i < n:
        c = latex[i]
        if c.isspace():
            i += 1
            continue
        if c == "\\":
            m = re.match(r"\\([A-Za-z]+)\*?|\\.", latex[i:])
            tok = m.group(0)
            word = m.group(1)
            end = i + m.end()
            if word in ("left", "begin"):
                yield i, end, tok, depth
                depth += 1
                if word == "left":  # the delimiter belongs to \left
                    d = re.match(r"\s*(\\[A-Za-z]+|\\.|.)", latex[end:])
                    end += d.end() if d else 0
                i = end
                continue
            if word in ("right", "end"):
                depth = max(0, depth - 1)
                if word == "right":
                    d = re.match(r"\s*(\\[A-Za-z]+|\\.|.)", latex[end:])
                    end += d.end() if d else 0
                yield i, end, tok, depth
                i = end
                continue
            if tok in (r"\{", r"\lbrace", r"\langle"):
                yield i, end, tok, depth
                depth += 1
                i = end
                continue
            if tok in (r"\}", r"\rbrace", r"\rangle"):
                depth = max(0, depth - 1)
                yield i, end, tok, depth
                i = end
                continue
            if word in _ARG_COMMANDS:
                end, relation = _with_arguments(latex, word, end)
                yield i, end, relation or tok, depth
                i = end
                continue
            if tok == r"\not":  # \not= is one relation
                m2 = re.match(r"\s*(\\[A-Za-z]+|.)", latex[end:])
                if m2:
                    end += m2.end()
                    tok = r"\neq"
            yield i, end, tok, depth
            i = end
            continue
        if c in _OPENERS:
            yield i, i + 1, c, depth
            depth += 1
            i += 1
            continue
        if c in _CLOSERS:
            depth = max(0, depth - 1)
            yield i, i + 1, c, depth
            i += 1
            continue
        yield i, i + 1, c, depth
        i += 1


def top_level_breaks(latex: str) -> list[BreakPoint]:
    """Break points of ``latex`` at the top level, in source order."""
    out: list[BreakPoint] = []
    operators = RELATIONS | BINARY | WIDE_SPACES
    prev: str | None = None  # previous top-level token
    operand = False  # inside the operand of \sum, \int, \sin...: no atom breaks
    for start, end, tok, depth in _tokens(latex):
        if depth > 0:
            continue
        if tok in operators:
            operand = False
        elif _OPERATOR_WORD.match(tok):
            operand = True
        if tok in WIDE_SPACES:
            out.append(BreakPoint(start, end, "space"))
        elif tok in RELATIONS:
            if prev is not None and prev not in RELATIONS:
                out.append(BreakPoint(start, end, "relation"))
        elif tok in BINARY:
            # Binary only after an operand: not at the start, not after a relation.
            if prev is not None and prev not in operators and prev not in ("^", "_", ",", ";"):
                out.append(BreakPoint(start, end, "binary"))
        elif not operand and prev is not None and prev not in operators and prev not in ("^", "_") \
                and not (prev.isdigit() and tok.isdigit()) and not (prev.isalpha() and len(prev) == 1
                                                                    and tok.isdigit()) \
                and (tok[0].isalnum() or (tok == "(" and prev in (")", "}", "]"))
                     or re.match(r"\\[A-Za-z]", tok)) \
                and not re.match(r"\\(right|end|limits|nolimits|prime)\b", tok):
            out.append(BreakPoint(start, start, "atom"))
        prev = tok
    return out


# --------------------------------------------------------------------------
# Layout
# --------------------------------------------------------------------------

#: Readable minimum: a formula (or a line of text) that only fits when
#: scaled below this fraction of its size is written so and reported as
#: ``scaled``, which fails ``--strict``. It is the minimum of the compact
#: layout; layouts with bigger letters allow the same smallest letters
#: (:meth:`deepcursive.layout.LayoutOptions.readable_scale`).
MIN_DISPLAY_SCALE = 0.72
#: Continuation lines of a broken formula are indented by this many ems.
CONTINUATION_INDENT = 2.0


def measure(latex: str) -> float | None:
    """Width of a formula in ems (mathtext layout), ``None`` if it cannot be laid out."""
    from .engines.base import UnsupportedFormula
    from .engines.mathtext import layout_formula

    try:
        return layout_formula(latex).width
    except UnsupportedFormula:
        return None
    except Exception:  # noqa: BLE001 - measuring must never break the render
        return None


@dataclass
class FormulaLine:
    latex: str
    #: Offset of the line from the left edge of the block, in ems.
    indent: float = 0.0


def _cut(latex: str, points: list[BreakPoint]) -> list[str]:
    """Pieces of ``latex`` cut before every break point (the operator starts the next piece)."""
    pieces = []
    start = 0
    for bp in points:
        if bp.start > start:
            pieces.append(latex[start : bp.start].strip())
            start = bp.start
    pieces.append(latex[start:].strip())
    return [p for p in pieces if p]


def _pack(pieces: list[str], limit: float, width) -> list[str]:
    """Join pieces greedily into lines no wider than ``limit`` ems."""
    lines: list[str] = []
    for piece in pieces:
        if lines:
            joined = lines[-1] + " " + piece
            w = width(joined)
            if w is not None and w <= limit:
                lines[-1] = joined
                continue
        lines.append(piece)
    return lines


def break_formula(latex: str, limit: float, width=measure) -> list[FormulaLine] | None:
    """Break a display formula into lines no wider than ``limit`` ems.

    Order of preference: at wide spaces (``\\quad``: the parts go on lines of
    their own), at top-level relations (continuation lines start with the
    relation and line up under the first one), at top-level ``+``/``-``
    (continuation lines start with the operator, indented further) and,
    last, between top-level factors. Returns ``None`` when the formula
    cannot be measured. Lines may still be wider than ``limit`` when there is
    no place left to break; the caller scales those.
    """
    total = width(latex)
    if total is None:
        return None
    if total <= limit:
        return [FormulaLine(latex)]
    out: list[FormulaLine] = []
    bps = top_level_breaks(latex)
    spaces = [b for b in bps if b.kind == "space"]
    if spaces:
        chunks = []
        start = 0
        for b in spaces:
            chunk = latex[start : b.start].strip()
            if chunk:
                chunks.append(chunk)
            start = b.end
        rest = latex[start:].strip()
        if rest:
            chunks.append(rest)
        packed = []
        for chunk in chunks:
            if packed:
                joined = packed[-1] + r" \quad " + chunk
                w = width(joined)
                if w is not None and w <= limit:
                    packed[-1] = joined
                    continue
            packed.append(chunk)
        for chunk in packed:
            sub = break_formula(chunk, limit, width)
            out.extend(sub or [FormulaLine(chunk)])
        return out
    rel = [b for b in bps if b.kind == "relation"]
    if rel:
        pieces = _cut(latex, rel)
        lhs_w = width(pieces[0]) if len(pieces) > 1 else None
        # The first line keeps the left side and the first relation when they
        # fit together or the left side and the first term of the right side
        # fit before its own + and -; otherwise the relation starts the next line.
        first, rest = pieces[0], pieces[1:]
        if rest:
            w = width(first + " " + rest[0])
            bins = [b for b in top_level_breaks(rest[0]) if b.kind == "binary"]
            head_w = width(first + " " + rest[0][: bins[0].start].strip()) if bins else None
            if (w is not None and w <= limit) or (head_w is not None and head_w <= limit):
                first, rest = first + " " + rest[0], rest[1:]
        lines = _pack([first] + rest, limit, width)
        align = lhs_w if lhs_w is not None and lhs_w <= 0.45 * limit else CONTINUATION_INDENT
        for k, line in enumerate(lines):
            indent = 0.0 if k == 0 else align
            w = width(line)
            if w is not None and w + indent > limit:
                if k > 0 and indent > CONTINUATION_INDENT and w + CONTINUATION_INDENT <= limit:
                    out.append(FormulaLine(line, CONTINUATION_INDENT))
                    continue
                if k > 0 and w <= limit:  # fits with less indentation
                    out.append(FormulaLine(line, limit - w))
                    continue
                # Continuation of a side: indented past the relations.
                base = indent if k > 0 else 0.0
                more = max(0.0, align + 1.0 - CONTINUATION_INDENT) if k == 0 and align + 1.0 < 0.5 * limit else 0.0
                for j, sub in enumerate(_break_sum(line, limit - base - more, width)):
                    out.append(FormulaLine(sub.latex, base + sub.indent + (more if j else 0.0)))
            else:
                out.append(FormulaLine(line, indent))
        return out
    return _break_sum(latex, limit, width)


def _break_sum(latex: str, limit: float, width) -> list[FormulaLine]:
    """Break at top-level ``+``/``-`` (then between factors); continuation lines indented."""
    bps = top_level_breaks(latex)
    for kind in ("binary", "atom"):
        points = [b for b in bps if b.kind == kind]
        if not points:
            continue
        lines: list[str] = []
        for piece in _cut(latex, points):
            if lines:
                joined = lines[-1] + " " + piece
                w = width(joined)
                lim = limit if len(lines) == 1 else limit - CONTINUATION_INDENT
                if w is not None and w <= lim:
                    lines[-1] = joined
                    continue
            lines.append(piece)
        if len(lines) > 1:
            out = []
            for k, line in enumerate(lines):
                indent = 0.0 if k == 0 else CONTINUATION_INDENT
                w = width(line)
                if kind == "binary" and w is not None and w + indent > limit:
                    for sub in _break_sum_atoms(line, limit - indent, width):
                        out.append(FormulaLine(sub.latex, indent + sub.indent))
                else:
                    out.append(FormulaLine(line, indent))
            return out
    return [FormulaLine(latex)]


def _break_sum_atoms(latex: str, limit: float, width) -> list[FormulaLine]:
    points = [b for b in top_level_breaks(latex) if b.kind == "atom"]
    if not points:
        return [FormulaLine(latex)]
    lines = _pack(_cut(latex, points), limit - CONTINUATION_INDENT, width)
    return [FormulaLine(line, 0.0 if k == 0 else CONTINUATION_INDENT) for k, line in enumerate(lines)]


def _tag_box(dl, tag: str, size: float):
    return dl.setter.word(tag, size)


def _fit(dl, box, avail: float, latex: str):
    """Scale ``box`` down to ``avail``; report when that goes below the readable minimum."""
    from .document import Issue
    from .layout import _scaled

    if box.width <= avail or box.width <= 0:
        return box
    factor = avail / box.width
    if factor < dl.opt.readable_scale(MIN_DISPLAY_SCALE, display=True):
        dl.report(Issue("scaled", latex, f"formula scaled to {factor:.0%} to fit the text width"))
    return _scaled(box, factor)


def layout_display(dl, block: DisplayMath) -> None:
    """A display formula, centered; broken into lines when wider than the text."""
    from .layout import _hcat

    o = dl.opt
    size = o.font_size * o.display_scale
    tag_box = _tag_box(dl, block.tag, o.font_size) if block.tag else None
    tag_room = (tag_box.width + 1.2 * size) if tag_box is not None else 0.0
    if tag_room > 0.4 * o.text_width:
        # A tag too wide to share the line goes on its own line at the right
        # margin, under the formula (as LaTeX does when they do not fit).
        layout_display(dl, DisplayMath(block.latex, None))
        if tag_box.width > o.text_width:
            tag_box = _fit(dl, tag_box, o.text_width, block.tag)
        with dl.pages.placing(kind="formula"):
            dl.pages.place(tag_box, o.text_right - tag_box.width, wobble=False, block=True)
        return
    avail = o.text_width - 2.0 * tag_room if tag_box is not None else o.text_width
    if avail < 0.6 * o.text_width:
        avail = o.text_width - tag_room
    box = dl.setter.formula(block.latex, size, inline=False)
    dl.pages.skip(1)
    if box.width <= avail:
        _place_centered(dl, box, avail, tag_box, size)
        return
    # Too wide: break it (measured in ems at this size, with some room for the hand).
    limit = 0.94 * avail / size
    lines = break_formula(block.latex, limit)
    if lines is None or len(lines) == 1:
        box = _fit(dl, box, avail, block.latex)
        _place_centered(dl, box, avail, tag_box, size)
        return
    boxes = [dl.setter.formula(line.latex, size, inline=False) for line in lines]
    indents = [line.indent * size for line in lines]
    # Each line fits the available width (scaled down when it cannot be broken further).
    boxes = [_fit(dl, b, avail - ind, ln.latex) for b, ind, ln in zip(boxes, indents, lines)]
    block_width = max(ind + b.width for b, ind in zip(boxes, indents))
    left = o.text_left + max(0.0, 0.5 * (avail - block_width))
    if tag_box is not None:
        left = o.text_left + max(0.0, min(0.5 * (o.text_width - block_width), avail - block_width))
    for k, (b, ind) in enumerate(zip(boxes, indents)):
        if tag_box is not None and k == len(boxes) - 1:
            gap = o.text_right - tag_box.width - (left + ind + b.width)
            b = _hcat([b, tag_box], [max(gap, 0.8 * size)])
        with dl.pages.placing(kind="formula"):
            dl.pages.place(b, left + ind, wobble=False, block=True)


def _place_centered(dl, box, avail: float, tag_box, size: float) -> None:
    from .layout import _hcat

    o = dl.opt
    x = o.text_left + 0.5 * (o.text_width - box.width) + float(dl.rng.normal(0, 3.0))
    if tag_box is not None:
        x = min(x, o.text_right - tag_box.width - 1.0 * size - box.width)
    x = min(max(x, o.text_left), o.text_right - box.width)
    if tag_box is not None:
        gap = o.text_right - tag_box.width - (x + box.width)
        box = _hcat([box, tag_box], [max(gap, 0.8 * size)])
    with dl.pages.placing(kind="formula"):
        dl.pages.place(box, x, wobble=False, block=True)


def _row_source(row: list[str]) -> str:
    """One row's cells as a single formula source: alignment markers dropped (``a &= b`` -> ``a = b``)."""
    return " ".join(" ".join(c.split()) for c in row if c.strip())


def layout_rows(dl, block: MathRows) -> None:
    """``align``-like rows: cells line up in columns, equation numbers at the right."""
    from .layout import InkBox, _scaled

    o = dl.opt
    size = o.font_size * o.display_scale
    setter = dl.setter
    rows = block.rows
    ncols = max(len(r) for r in rows)
    kind = block.kind
    tags = list(block.tags) + [None] * (len(rows) - len(block.tags))
    if block.block_tag:
        tags[(len(rows) - 1) // 2] = block.block_tag
    tag_boxes = [_tag_box(dl, t, o.font_size) if t else None for t in tags]
    tag_room = max((t.width for t in tag_boxes if t is not None), default=0.0)
    tag_room = tag_room + 1.2 * size if tag_room else 0.0
    avail = o.text_width - tag_room

    def col_align(c: int) -> str:
        if kind == "eqnarray":
            return "rcl"[c] if c < 3 else "l"
        if kind in ("gather", "multline"):
            return "c"
        return "r" if c % 2 == 0 else "l"

    # Cells as ink; an empty cell is a zero-width box. A cell starting with a
    # relation gets a leading empty group so that the relation keeps its spacing.
    def cell_latex(c: int, text: str) -> str:
        if kind == "align" and c % 2 == 1 and text and not text.startswith("{}"):
            return "{}" + text
        if kind == "eqnarray" and c == 1 and text:
            return "{}" + text + "{}"
        return text

    # For the evaluation probe an align row is ONE formula: the ink of all its
    # cells (and continuation lines) shares a tag whose source is the row with
    # the alignment markers removed. No-op (tags None) outside inkprobe.probing().
    row_tags = [inkprobe.new_group("formula", _row_source(r)) for r in rows]

    grid = []
    for ri, row in enumerate(rows):
        boxes = []
        for c in range(ncols):
            text = row[c] if c < len(row) else ""
            if text.strip():
                with inkprobe.joined(row_tags[ri]):
                    boxes.append(setter.formula(cell_latex(c, text), size, inline=False))
            else:
                boxes.append(InkBox([], 0.0, 0.0, 0.0))
        grid.append(boxes)

    # Too wide: break the widest cells (the right-hand sides) into more lines.
    gap_pair = 2.0 * size  # between column pairs of align
    def widths_of(g):
        return [max(r[c].width for r in g) for c in range(ncols)]

    def total_of(ws):
        t = sum(ws)
        if kind == "align":
            t += gap_pair * max(0, (ncols - 1) // 2)
        elif kind == "eqnarray":
            t += 0.6 * size * max(0, ncols - 1)
        return t

    col_w = widths_of(grid)
    physical = []  # (row index, boxes, continuation)
    if kind in ("gather", "multline"):
        for r, boxes in enumerate(grid):
            text = rows[r][0] if rows[r] else ""
            b = boxes[0]
            if b.width > avail and text:
                lines = break_formula(text, 0.94 * avail / size)
                if lines and len(lines) > 1:
                    for k, line in enumerate(lines):
                        with inkprobe.joined(row_tags[r]):
                            raw_lb = setter.formula(line.latex, size, inline=False)
                        lb = _fit(dl, raw_lb, avail - line.indent * size, line.latex)
                        physical.append((r, [lb], k > 0, line.indent * size))
                    continue
                b = _fit(dl, b, avail, text)
            physical.append((r, [b], False, 0.0))
    else:
        total = total_of(col_w)
        for r, boxes in enumerate(grid):
            last = len(rows[r]) - 1
            if total > avail and last >= 1 and boxes[last].width > 0:
                room = avail - (total - col_w[last]) if last == ncols - 1 else avail
                room = max(room, 0.35 * avail)
                text = cell_latex(last, rows[r][last])
                if boxes[last].width > room:
                    lines = break_formula(text, 0.94 * room / size)
                    if lines and len(lines) > 1:
                        for k, line in enumerate(lines):
                            with inkprobe.joined(row_tags[r]):
                                lb = setter.formula(line.latex, size, inline=False)
                            lb = _fit(dl, lb, room - line.indent * size, line.latex)
                            if k == 0:
                                physical.append((r, boxes[:last] + [lb], False, 0.0))
                            else:
                                cont = [InkBox([], 0.0, 0.0, 0.0)] * last + [lb]
                                physical.append((r, cont, True, CONTINUATION_INDENT * size))
                        continue
            physical.append((r, boxes, False, 0.0))
        col_w = [max((p[1][c].width + (p[3] if c == len(p[1]) - 1 else 0.0))
                     for p in physical if c < len(p[1])) for c in range(ncols)]
    total = total_of(col_w) if kind not in ("gather", "multline") else max(p[1][0].width + p[3] for p in physical)
    scale = 1.0
    if total > avail:
        scale = avail / total
        if scale < o.readable_scale(MIN_DISPLAY_SCALE, display=True):
            from .document import Issue

            dl.report(Issue("scaled", " \\\\ ".join(" & ".join(r) for r in rows),
                            f"aligned formulas scaled to {scale:.0%} to fit the text width"))
    left = o.text_left + max(0.0, 0.5 * (avail - total * scale))
    if tag_room == 0.0:
        left = o.text_left + max(0.0, 0.5 * (o.text_width - total * scale))
    # Column x offsets.
    xs = []
    x = 0.0
    for c in range(ncols):
        xs.append(x)
        x += col_w[c]
        if kind == "align" and c % 2 == 1:
            x += gap_pair
        elif kind == "eqnarray":
            x += 0.6 * size
    dl.pages.skip(1)
    last_row_of = {}
    for k, p in enumerate(physical):
        last_row_of[p[0]] = k
    for k, (r, boxes, cont, extra) in enumerate(physical):
        strokes = []
        asc = desc = 0.0
        right_end = 0.0
        for c, b in enumerate(boxes):
            if not b.strokes and b.width == 0:
                continue
            a = col_align(c)
            if kind == "gather":
                bx = 0.5 * (total - b.width)
            elif kind == "multline":
                n = len(rows)
                bx = 0.0 if r == 0 and n > 1 else (total - b.width if r == n - 1 and n > 1 else 0.5 * (total - b.width))
                bx += extra if r == 0 else 0.0
            elif a == "r":
                bx = xs[c] + col_w[c] - b.width
            elif a == "c":
                bx = xs[c] + 0.5 * (col_w[c] - b.width)
            else:
                bx = xs[c] + (extra if cont and c == len(boxes) - 1 else 0.0)
            strokes.extend(b.shifted(bx, 0.0))
            asc, desc = max(asc, b.ascent), max(desc, b.descent)
            right_end = max(right_end, bx + b.width)
        line = InkBox(strokes, max(total, right_end), asc, desc)
        if scale < 1.0:
            line = _scaled(line, scale)
        tag = tag_boxes[r] if k == last_row_of[r] else None
        if tag is not None:
            tx = o.text_right - tag.width - left
            line = InkBox(line.strokes + tag.shifted(tx, 0.0), tx + tag.width,
                          max(line.ascent, tag.ascent), max(line.descent, tag.descent))
        if line.strokes:
            with dl.pages.placing(kind="formula"):
                dl.pages.place(line, left, wobble=False, block=True)
