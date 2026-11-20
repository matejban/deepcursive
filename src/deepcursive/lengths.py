"""LaTeX lengths (``2cm``, ``0.5\\textwidth``, ``\\baselineskip``) in ems.

Shared by the front end (``\\hspace``, ``p{3cm}`` columns) and by the row
splitting of tables and display math, where the optional spacing after
``\\\\`` (``\\\\[2pt]``) is only dropped when it really is a length: text in
square brackets that happens to follow a line break (``\\\\ [0, 1]``) is
content.
"""

from __future__ import annotations

import re

# Length units in ems of 10 pt text (LaTeX article: \textwidth = 345 pt).
_UNITS = {"em": 1.0, "ex": 0.43, "pt": 0.1, "bp": 0.1, "mm": 0.2845, "cm": 2.845, "in": 7.227,
          "pc": 1.2, "dd": 0.107, "cc": 1.28, "sp": 0.1 / 65536, "mu": 1.0 / 18}
TEXTWIDTH_EM = 34.5
# Length registers (in ems) that appear in row spacing and \vspace.
_REGISTERS = {"baselineskip": 1.2, "normalbaselineskip": 1.2, "jot": 0.3, "parskip": 0.0,
              "smallskipamount": 0.3, "medskipamount": 0.6, "bigskipamount": 1.2,
              "lineskip": 0.1, "itemsep": 0.4, "parindent": 1.5, "fill": 0.0, "stretch": 0.0}


def length_em(spec: str) -> float | None:
    """A LaTeX length in ems, or ``None`` when ``spec`` is not a length."""
    spec = spec.strip()
    m = re.fullmatch(r"(-?[\d.]*)\s*\\(textwidth|linewidth|columnwidth|hsize)", spec)
    if m:
        return float(m.group(1) or 1.0) * TEXTWIDTH_EM if m.group(1) not in ("-", ".") else None
    m = re.fullmatch(r"(-?[\d.]*)\s*\\([A-Za-z]+)", spec)
    if m and m.group(2) in _REGISTERS and m.group(1) not in ("-", "."):
        return float(m.group(1) or 1.0) * _REGISTERS[m.group(2)]
    m = re.fullmatch(r"(-?\d*\.?\d+|-?\d+\.)\s*([a-z]{2})(\s*(plus|minus).*)?", spec)
    if m and m.group(2) in _UNITS:
        return float(m.group(1)) * _UNITS[m.group(2)]
    return None


_ROW_SPACING = re.compile(r"\*?[ \t]*(\n[ \t]*)?\[([^\]\n]*)\]")


def skip_row_spacing(text: str, j: int) -> int:
    """Index after the ``*`` and the ``[length]`` that may follow ``\\\\`` at ``text[j]``.

    The bracket is only taken when its content is a length (as for LaTeX,
    on the same line or the next one); otherwise it stays in the text.
    """
    m = _ROW_SPACING.match(text, j)
    if m is not None and length_em(m.group(2)) is not None:
        return m.end()
    return j + 1 if text.startswith("*", j) else j
