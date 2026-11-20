"""Document model shared by the markdown and LaTeX front ends.

A document is a flat list of blocks; the text of a block is a list of inline
items (plain text or inline math). Formulas are kept as LaTeX source and only
turned into ink by a formula engine during layout.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Text:
    text: str
    #: Emphasis as a set of letters: ``b`` bold (\textbf, ``**``), ``i``
    #: italic/emphasis (\emph, ``*``), ``u`` underline. Empty for plain text.
    style: str = ""


@dataclass(frozen=True)
class Math:
    """Inline formula; ``latex`` is math-mode content without delimiters."""

    latex: str


@dataclass(frozen=True)
class Footnote:
    """Footnote: a raised number in the text, the note at the page bottom."""

    number: int
    inlines: tuple  # tuple[Inline, ...]


@dataclass(frozen=True)
class LineBreak:
    """Forced line break inside a paragraph (``\\\\``, ``\\newline``)."""


@dataclass(frozen=True)
class Space:
    """Horizontal space of ``em`` ems (``\\hspace``, ``\\quad`` in text)."""

    em: float


Inline = Text | Math | Footnote | LineBreak | Space


@dataclass
class Heading:
    level: int  # 1..3
    inlines: list[Inline]


@dataclass
class Paragraph:
    inlines: list[Inline]
    #: Extra indentation on both sides, in grid columns (``quote``: 2).
    indent: int = 0
    #: ``"left"`` or ``"center"`` (``center`` environment, captions).
    align: str = "left"


@dataclass
class ListItem:
    inlines: list[Inline]
    #: "-" for a bullet, "" for no marker (the item goes on after display math
    #: or a nested list), otherwise the literal label ("1.").
    marker: str = "-"
    level: int = 0
    #: ``"description"``: the marker is a bold label written at the start of
    #: the first line, the following lines are indented.
    kind: str = ""


@dataclass
class ListBlock:
    items: list[ListItem] = field(default_factory=list)


@dataclass
class DisplayMath:
    latex: str
    #: Equation number written at the right margin (without parentheses).
    tag: str | None = None


@dataclass
class MathRows:
    """Multi-line display math (``align``, ``gather``, ``multline``...).

    ``rows`` holds the cells of every row (split at ``&``). ``kind`` decides
    how the cells line up: ``"align"`` (columns alternately right- and
    left-aligned, ``align``/``aligned``/``split``/``alignat``), ``"eqnarray"``
    (right, center, left), ``"gather"`` (each row centered) and
    ``"multline"`` (first row left, last right, the others centered).
    ``tags`` has one equation number (or ``None``) per row; ``block_tag`` is
    a single number for the whole block (``equation`` around ``split``).
    """

    rows: list[list[str]]
    kind: str = "align"
    tags: list[str | None] = field(default_factory=list)
    block_tag: str | None = None


@dataclass
class CodeBlock:
    lines: list[str]


@dataclass
class Rule:
    """Horizontal rule (``---`` in markdown)."""


@dataclass
class TableCell:
    inlines: list[Inline]
    #: Number of columns the cell spans (``\multicolumn``).
    span: int = 1
    #: Alignment override (``l``/``c``/``r``) of a ``\multicolumn`` cell.
    align: str | None = None


@dataclass
class Table:
    """A text table (``tabular``/``array`` in text, markdown pipe table).

    ``align`` has one of ``l``/``c``/``r``/``p`` per column and ``widths``
    the requested width of ``p{..}`` columns (as a fraction of the text
    width, ``None`` for the others). ``vrules[i]`` is the number of vertical
    rules before column ``i`` (``len == columns + 1``); ``hrules[i]`` the
    number of ``\\hline`` above row ``i`` (``len == rows + 1``) and
    ``clines[i]`` the ``(first, last)`` column ranges (0-based, inclusive) of
    ``\\cline`` above row ``i``.
    """

    rows: list[list[TableCell]]
    align: list[str]
    widths: list[float | None] = field(default_factory=list)
    vrules: list[int] = field(default_factory=list)
    hrules: list[int] = field(default_factory=list)
    clines: dict[int, list[tuple[int, int]]] = field(default_factory=dict)
    caption: list[Inline] | None = None
    caption_above: bool = False
    #: Cells hold math (``array`` in a formula): written as formulas.
    math: bool = False


@dataclass
class Figure:
    """A figure that cannot be drawn: an empty hand-drawn frame and its caption."""

    caption: list[Inline] | None = None
    #: What was there (file name of ``\includegraphics``, ``tikzpicture``...).
    what: str = ""
    #: Requested width as a fraction of the text width.
    width: float = 0.6


@dataclass
class VSpace:
    """Vertical space of ``rows`` grid rows (``\\vspace``, ``\\bigskip``)."""

    rows: int = 1


@dataclass
class PageBreak:
    """``\\newpage``/``\\clearpage``."""


@dataclass
class Issue:
    """Content that could not be laid out as intended.

    ``kind`` is ``"raw"`` (written as its source text), ``"lost"`` (left out),
    ``"unknown"`` (an unknown command: only the text of its arguments was
    kept), ``"placeholder"`` (a figure replaced by an empty frame) or
    ``"scaled"`` (a formula scaled below the readable minimum). ``page`` is
    filled in by the layout (1-based).
    """

    kind: str
    source: str
    reason: str
    page: int | None = None

    #: Kinds after which ``--strict`` fails.
    STRICT = ("raw", "lost", "unknown")

    def describe(self) -> str:
        where = f"page {self.page}" if self.page is not None else "page ?"
        src = " ".join(self.source.split())
        if len(src) > 70:
            src = src[:67] + "..."
        return f"{where}: {self.kind}: {self.reason}: {src}"


@dataclass
class Note:
    """Zero-height block carrying an :class:`Issue` found by a front end.

    The layout records the page it is on; nothing is drawn.
    """

    issue: Issue


Block = (Heading | Paragraph | ListBlock | DisplayMath | MathRows | CodeBlock | Rule | Table | Figure
         | VSpace | PageBreak | Note)


@dataclass
class Document:
    blocks: list[Block] = field(default_factory=list)


_ALIGN_ENVS = (
    "aligned", "align", "alignat", "gathered", "gather", "split", "multline",
    "equation", "eqnarray", "displaymath", "flalign",
)
_ENV_WRAPPER = re.compile(r"\\(begin|end)\{(%s)\*?\}(\{\d+\})?" % "|".join(_ALIGN_ENVS))


def split_display(latex: str) -> list[str]:
    """Split display math into one formula per row.

    Alignment environments (``align*``, ``aligned``...) and ``\\\\`` row breaks
    are not laid out as a grid: each row becomes a formula of its own and the
    alignment tabs are dropped. Rows inside other environments (``matrix``,
    ``cases``) are left alone.
    """
    text = _ENV_WRAPPER.sub(" ", latex)
    rows: list[str] = []
    depth = 0  # nesting of \begin..\end that we do not split
    current: list[str] = []
    i = 0
    while i < len(text):
        if text.startswith(r"\begin{", i):
            depth += 1
        elif text.startswith(r"\end{", i):
            depth = max(0, depth - 1)
        if depth == 0 and text.startswith("\\\\", i):
            rows.append("".join(current))
            current = []
            i += 2
            # Optional spacing argument: \\[2pt]
            match = re.match(r"\s*\[[^\]]*\]", text[i:])
            if match:
                i += match.end()
            continue
        if depth == 0 and text[i] == "&" and (i == 0 or text[i - 1] != "\\"):
            current.append(" ")
            i += 1
            continue
        current.append(text[i])
        i += 1
    rows.append("".join(current))
    out = []
    for row in rows:
        row = re.sub(r"\\(label|tag)\*?\s*\{[^{}]*\}", "", row)
        row = re.sub(r"\\(nonumber|notag)\b", "", row)
        row = " ".join(row.split())
        if row:
            out.append(row)
    return out


def merge_text(inlines: list[Inline]) -> list[Inline]:
    """Join neighbouring text items of the same style and drop empty ones."""
    out: list[Inline] = []
    for item in inlines:
        if isinstance(item, Text):
            if not item.text:
                continue
            if out and isinstance(out[-1], Text) and out[-1].style == item.style:
                out[-1] = Text(out[-1].text + item.text, item.style)
                continue
        out.append(item)
    return out


def plain_text(inlines) -> str:
    """Text of inline items (formulas as their source), for reports and tests."""
    out = []
    for item in inlines:
        if isinstance(item, Text):
            out.append(item.text)
        elif isinstance(item, Math):
            out.append(f"${item.latex}$")
        elif isinstance(item, LineBreak):
            out.append("\n")
        elif isinstance(item, Space):
            out.append(" ")
    return "".join(out)
