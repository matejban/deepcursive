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


@dataclass(frozen=True)
class Math:
    """Inline formula; ``latex`` is math-mode content without delimiters."""

    latex: str


Inline = Text | Math


@dataclass
class Heading:
    level: int  # 1..3
    inlines: list[Inline]


@dataclass
class Paragraph:
    inlines: list[Inline]


@dataclass
class ListItem:
    inlines: list[Inline]
    #: "-" for a bullet, "" for no marker (the item goes on after display math
    #: or a nested list), otherwise the literal label ("1.").
    marker: str = "-"
    level: int = 0


@dataclass
class ListBlock:
    items: list[ListItem] = field(default_factory=list)


@dataclass
class DisplayMath:
    latex: str


@dataclass
class CodeBlock:
    lines: list[str]


@dataclass
class Rule:
    """Horizontal rule (``---`` in markdown)."""


Block = Heading | Paragraph | ListBlock | DisplayMath | CodeBlock | Rule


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
    """Join neighbouring text items and drop empty ones."""
    out: list[Inline] = []
    for item in inlines:
        if isinstance(item, Text):
            if not item.text:
                continue
            if out and isinstance(out[-1], Text):
                out[-1] = Text(out[-1].text + item.text)
                continue
        out.append(item)
    return out
