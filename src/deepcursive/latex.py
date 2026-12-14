"""LaTeX front end (the subset used for homework and lecture notes).

Supported:

* user macros (``\\newcommand``, ``\\def``, ``\\DeclareMathOperator``...,
  see :mod:`deepcursive.macros`), expanded before parsing;
* the title block (``\\title``, ``\\author``, ``\\date``, ``\\maketitle``);
  the rest of the preamble is ignored (``babel`` with ``croatian`` switches
  the names "Tablica", "Slika"... to Croatian);
* numbered and starred ``\\section``/``\\subsection``/``\\subsubsection``,
  run-in ``\\paragraph``;
* paragraphs with ``\\textbf``/``\\textit``/``\\emph``/``\\underline``,
  ``\\footnote``, ``\\\\`` and ``\\newline``, ``\\hspace``, ``~``, dashes,
  quotes, accents and escaped characters; ``\\ref``/``\\eqref``/``\\cite``
  are resolved (``(?)`` when the label is unknown);
* inline math ``$...$`` and ``\\(...\\)``; display math ``\\[...\\]``,
  ``$$...$$`` and the ``equation``/``align``/``gather``/``multline``/
  ``eqnarray`` family with equation numbers, ``\\tag`` and ``\\label``;
* ``itemize``/``enumerate``/``description`` (nested), ``verbatim``,
  ``quote``, ``center``, theorem-like environments (also ``\\newtheorem``),
  ``thebibliography``;
* tables (``tabular``/``array`` with ``\\hline``, ``\\cline``,
  ``\\multicolumn`` and ``\\caption``) and figures (an empty frame with the
  caption, :mod:`deepcursive.tables`);
* ``\\vspace``/``\\bigskip``, ``\\newpage``/``\\clearpage``.

What is not understood is never dropped silently: it is reported as an
:class:`~deepcursive.document.Issue` (the layout lists them with the page).
"""

from __future__ import annotations

import datetime
import re
import unicodedata
from dataclasses import dataclass, field

from .displaymath import DISPLAY_ENVS, Numbering, parse_display
from .sketch import is_sketch_name
from .document import (
    Block,
    CodeBlock,
    DisplayMath,
    Document,
    Figure,
    Footnote,
    Heading,
    Inline,
    Issue,
    LineBreak,
    ListBlock,
    ListItem,
    Math,
    MathRows,
    Note,
    PageBreak,
    Paragraph,
    Rule,
    Space,
    Table,
    Text,
    VSpace,
    merge_text,
    plain_text,
)
from .lengths import TEXTWIDTH_EM, length_em, skip_row_spacing
from .macros import expand_macros
from .tables import parse_tabular

_LIST_ENVS = ("itemize", "enumerate", "description")
_VERBATIM_ENVS = ("verbatim", "lstlisting", "minted")
_TABULAR_ENVS = ("tabular", "tabularx", "tabulary", "longtable", "array", "supertabular")
_PICTURE_ENVS = ("tikzpicture", "picture", "pgfpicture", "circuitikz", "axis")
_SECTION_LEVELS = {
    "part": 1, "chapter": 1, "section": 1, "subsection": 2, "subsubsection": 3,
}
_THEOREMS = {
    # env: (Croatian, English, numbered)
    "theorem": ("Teorem", "Theorem", True), "teorem": ("Teorem", "Theorem", True),
    "lemma": ("Lema", "Lemma", True), "corollary": ("Korolar", "Corollary", True),
    "proposition": ("Propozicija", "Proposition", True),
    "definition": ("Definicija", "Definition", True), "definicija": ("Definicija", "Definition", True),
    "example": ("Primjer", "Example", True), "primjer": ("Primjer", "Example", True),
    "remark": ("Napomena", "Remark", True), "napomena": ("Napomena", "Remark", True),
    "exercise": ("Zadatak", "Exercise", True), "zadatak": ("Zadatak", "Exercise", True),
    "solution": ("Rješenje", "Solution", False), "rjesenje": ("Rješenje", "Solution", False),
    "proof": ("Dokaz", "Proof", False), "dokaz": ("Dokaz", "Proof", False),
}
_NAMES = {
    "table": ("Tablica", "Table"), "figure": ("Slika", "Figure"),
    "abstract": ("Sažetak", "Abstract"), "references": ("Literatura", "References"),
}
_MONTHS_HR = ("siječnja", "veljače", "ožujka", "travnja", "svibnja", "lipnja", "srpnja",
              "kolovoza", "rujna", "listopada", "studenoga", "prosinca")

# Commands that produce nothing (layout tuning, font switches...).
_DROP = frozenset(
    "noindent centering raggedright raggedleft linebreak nolinebreak indent hfill vfill hfil "
    "small large Large LARGE huge Huge normalsize footnotesize scriptsize tiny bfseries itshape "
    "mdseries rmfamily sffamily ttfamily upshape normalfont slshape scshape em bf it rm sf tt sl sc "
    "item protect relax smallskip medskip bigskip par strut displaystyle textstyle "
    "maketitle tableofcontents listoffigures listoftables appendix frenchspacing sloppy fussy "
    "null leavevmode allowbreak break nobreak onecolumn twocolumn selectfont nopagebreak "
    "printbibliography hline".split()
)
# Commands whose arguments are dropped with them (all braced arguments that follow).
_DROP_WITH_ARGS = {
    "vspace": 1, "vskip": 0, "hskip": 0, "setlength": 2, "addtolength": 2, "setcounter": 2,
    "addtocounter": 2, "pagestyle": 1, "thispagestyle": 1, "pagenumbering": 1, "bibliographystyle": 1,
    "color": 1, "phantom": 1, "vphantom": 1, "hyphenation": 1, "geometry": 1, "graphicspath": 1,
    "usetikzlibrary": 1, "linespread": 1, "fontsize": 2, "enlargethispage": 1, "nocite": 1,
    "newtheorem": 2, "theoremstyle": 1, "numberwithin": 2, "captionsetup": 1, "hypersetup": 1,
    "newcounter": 1, "renewcommand": 0, "usepackage": 1, "documentclass": 1, "label": 1,
}
_STYLE_CMDS = {"textbf": "b", "textit": "i", "emph": "i", "textsl": "i", "underline": "u", "uline": "u"}
_PLAIN_CMDS = frozenset(
    "texttt textrm textsf textup textnormal mbox text textsc textmd hbox "
    "makebox ensuremath".split()
)
_DECLARATIONS = {"bfseries": "b", "bf": "b", "itshape": "i", "it": "i", "em": "i", "slshape": "i",
                 "sl": "i"}
_ACCENTS = {
    ("v", "c"): "č", ("v", "C"): "Č", ("v", "s"): "š", ("v", "S"): "Š",
    ("v", "z"): "ž", ("v", "Z"): "Ž", ("'", "c"): "ć", ("'", "C"): "Ć",
    ("'", "e"): "é", ("'", "a"): "á", ("'", "o"): "ó", ("`", "e"): "è",
    ('"', "a"): "ä", ('"', "o"): "ö", ('"', "u"): "ü",
}
# Accent commands -> Unicode combining characters (composed with NFC).
_COMBINING = {"v": "\u030c", "'": "\u0301", "`": "\u0300", '"': "\u0308", "^": "\u0302", "~": "\u0303",
              "c": "\u0327", "u": "\u0306", "H": "\u030b", "=": "\u0304", ".": "\u0307", "k": "\u0328",
              "r": "\u030a", "d": "\u0323", "b": "\u0331"}
_SYMBOLS = {
    "dj": "đ", "DJ": "Đ", "ss": "ß", "ldots": "...", "dots": "...", "textellipsis": "...",
    "LaTeX": "LaTeX", "TeX": "TeX", "textendash": "–", "textemdash": "—", "%": "%", "&": "&",
    "$": "$", "#": "#", "_": "_", "{": "{", "}": "}", "textbackslash": "\\", "S": "§",
    "copyright": "©", "textdegree": "°", "degree": "°", "euro": "€", "texteuro": "€",
    "textasciitilde": "~", "textasciicircum": "^", "textbar": "|", "textless": "<",
    "textgreater": ">", "-": "", "/": "", "@": "", "checkmark": "✓", "textbullet": "•",
    "glqq": "„", "grqq": "“", "quotedblbase": "„", "textquotedblleft": "“",
    "textquotedblright": "”", "aa": "å", "o": "ø", "O": "Ø", "l": "ł", "L": "Ł", "i": "i",
}
_TEXT_SPACES = {" ": 0.33, ",": 0.17, ";": 0.28, ":": 0.22, "!": 0.0, "quad": 1.0, "qquad": 2.0,
                "enspace": 0.5, "thinspace": 0.17, "enskip": 0.5, "space": 0.33}

# Verbatim material in which "%" is not a comment.
_VERBATIM_SPAN = re.compile(
    r"\\begin\{(%s)\*?\}.*?\\end\{\1\*?\}|\\verb\*?([^A-Za-z\s*]).*?\2" % "|".join(_VERBATIM_ENVS),
    re.DOTALL,
)
# "%" not escaped by a backslash (an even number of backslashes before it is a line break).
_COMMENT = re.compile(r"(?<!\\)((?:\\\\)*)%.*")


def strip_comments(source: str) -> str:
    out = []
    pos = 0
    for m in _VERBATIM_SPAN.finditer(source):
        out.append(_COMMENT.sub(r"\1", source[pos : m.start()]))
        out.append(m.group(0))
        pos = m.end()
    out.append(_COMMENT.sub(r"\1", source[pos:]))
    return "".join(out)


def _braced(text: str, start: int) -> tuple[str, int] | None:
    """Content of the ``{...}`` group starting at ``text[start]`` and the end index."""
    if start >= len(text) or text[start] != "{":
        return None
    depth = 0
    i = start
    while i < len(text):
        c = text[i]
        if c == "\\":
            i += 2
            continue
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return text[start + 1 : i], i + 1
        i += 1
    return text[start + 1 :], len(text)


def _skip_ws(text: str, i: int) -> int:
    while i < len(text) and text[i] in " \t\n":
        i += 1
    return i


def _arg(text: str, i: int) -> tuple[str, int] | None:
    """Braced argument after optional whitespace."""
    j = _skip_ws(text, i)
    return _braced(text, j)


def _opt(text: str, i: int) -> tuple[str | None, int]:
    """Optional ``[...]`` argument after optional whitespace."""
    j = _skip_ws(text, i)
    if j < len(text) and text[j] == "[":
        depth = 0
        k = j + 1
        while k < len(text):
            if text[k] == "{":
                depth += 1
            elif text[k] == "}":
                depth -= 1
            elif text[k] == "]" and depth == 0:
                return text[j + 1 : k], k + 1
            k += 1
    return None, i


@dataclass
class _State:
    """Document-wide state shared by nested parsers."""

    croatian: bool = False
    numbering: Numbering = field(default_factory=Numbering)
    sections: list[int] = field(default_factory=lambda: [0, 0, 0])
    tables: int = 0
    figures: int = 0
    footnotes: int = 0
    #: Depth of nested enumerate lists (for their labels).
    enum_depth: int = 0
    theorems: dict[str, int] = field(default_factory=dict)
    theorem_names: dict[str, tuple[str, bool]] = field(default_factory=dict)
    citations: dict[str, str] = field(default_factory=dict)
    #: What ``\label`` refers to at this point (section, table... number).
    current_label: str = "?"
    #: Labels known from the first pass (forward references).
    known: dict[str, str] = field(default_factory=dict)
    #: Title, author and date from the preamble.
    meta: dict = field(default_factory=dict)
    #: 1 when the title takes the top heading level.
    section_offset: int = 0

    def name(self, key: str) -> str:
        hr, en = _NAMES[key]
        return hr if self.croatian else en

    def ref(self, key: str) -> str | None:
        key = key.strip()
        return self.numbering.labels.get(key) or self.known.get(key)


# \( ... \), an escaped character (skipped: "\$" is a dollar, "\\" a line
# break), or $ ... $.
_INLINE_MATH = re.compile(r"\\\((.+?)\\\)|\\.|\$((?:\\.|[^$\\])+?)\$", re.DOTALL)


class _InlineParser:
    """Text with inline math -> inline items."""

    def __init__(self, state: _State, issues: list[Issue]):
        self.state = state
        self.issues = issues

    def issue(self, kind: str, source: str, reason: str) -> None:
        self.issues.append(Issue(kind, source, reason))

    def math(self, latex: str) -> str:
        """Resolve references and drop labels inside a formula."""
        st = self.state

        def ref(m: re.Match) -> str:
            value = st.ref(m.group(2))
            if value is None:
                self.issue("unknown", m.group(0), "reference to an unknown label")
                return r"\text{(?)}"
            return r"\text{(%s)}" % value if m.group(1) == "eqref" else r"\text{%s}" % value

        latex = re.sub(r"\\(eqref|ref|autoref|cref)\s*\{([^{}]*)\}", ref, latex)
        latex = re.sub(r"\\label\s*\{[^{}]*\}", " ", latex)
        return " ".join(latex.split())

    def parse(self, text: str, style: str = "") -> list[Inline]:
        out = self._scan(text, style)
        return _tidy(out)

    def _scan(self, text: str, style: str) -> list[Inline]:
        out: list[Inline] = []
        buf: list[str] = []

        def flush() -> None:
            if buf:
                out.append(Text("".join(buf), style))
                buf.clear()

        i = 0
        n = len(text)
        while i < n:
            c = text[i]
            if c == "$" or text.startswith(r"\(", i):
                m = _INLINE_MATH.match(text, i)
                if m and (m.group(1) is not None or m.group(2) is not None):
                    flush()
                    latex = self.math((m.group(1) or m.group(2) or "").strip())
                    if latex:
                        out.append(Math(latex))
                    i = m.end()
                    continue
                if c == "$":
                    self.issue("raw", text[i : i + 30], "unmatched $")
                    buf.append("$")
                    i += 1
                    continue
            if c == "\\":
                i = self._command(text, i, style, out, buf, flush)
                continue
            if c == "{":
                grp = _braced(text, i)
                content, end = grp if grp else (text[i + 1 :], n)
                dm = re.match(r"\s*\\([A-Za-z]+)\b\s*", content)
                inner = style
                if dm and dm.group(1) in _DECLARATIONS:
                    inner = _add_style(style, _DECLARATIONS[dm.group(1)])
                    content = content[dm.end() :]
                flush()
                out.extend(self._scan(content, inner))
                i = end
                continue
            if c == "}":
                i += 1
                continue
            if c == "~":
                buf.append("\u00a0")
                i += 1
                continue
            if text.startswith("---", i):
                buf.append("—")
                i += 3
                continue
            if text.startswith("--", i):
                buf.append("–")
                i += 2
                continue
            if text.startswith("``", i):
                buf.append("“")
                i += 2
                continue
            if text.startswith("''", i):
                buf.append("”")
                i += 2
                continue
            if text.startswith(",,", i):
                buf.append("„")
                i += 2
                continue
            if c == "&":  # alignment tab outside a table: a space
                buf.append(" ")
                i += 1
                continue
            buf.append(c)
            i += 1
        flush()
        return out

    def _command(self, text, i, style, out, buf, flush) -> int:
        n = len(text)
        st = self.state
        if text.startswith("\\\\", i):
            flush()
            out.append(LineBreak())
            return skip_row_spacing(text, i + 2)
        m = re.match(r"\\([A-Za-z]+|.)(\*?)", text[i:])
        if m is None:
            return i + 1
        name = m.group(1)
        j = i + m.end()
        # Accents: \v{c}, \v c, \'c, \'{c}
        if name in _COMBINING:
            k = j
            while k < n and text[k] == " " and name.isalpha():
                k += 1
            grp = _braced(text, k)
            letter, end = (grp[0].strip(), grp[1]) if grp else (text[k : k + 1], k + 1)
            if (name, letter) in _ACCENTS:
                buf.append(_ACCENTS[(name, letter)])
                return end
            if letter in ("i", "\\i", "j", "\\j"):  # dotless i/j under an accent
                letter = letter[-1]
            composed = unicodedata.normalize("NFC", letter + _COMBINING[name]) if len(letter) == 1 else ""
            if len(composed) == 1:
                buf.append(composed)
                return end
            if letter and (name in "'\"`^~=." or len(letter) == 1):
                self.issue("lost", m.group(0) + letter, "accent not available on this letter; written without it")
                buf.append(letter)
                return end
        if name in _TEXT_SPACES:
            flush()
            em = _TEXT_SPACES[name]
            if name in (" ", ",", ";", ":", "space"):
                buf.append(" " if em >= 0.3 else "\u00a0")
            elif em > 0:
                out.append(Space(em))
            return _after_word(text, j) if name.isalpha() else j
        if name in _SYMBOLS:
            buf.append(_SYMBOLS[name])
            return _after_word(text, j) if name.isalpha() else j
        if name == "today":
            d = datetime.date.today()
            buf.append(f"{d.day}. {_MONTHS_HR[d.month - 1]} {d.year}." if st.croatian
                       else d.strftime("%B %-d, %Y"))
            return _after_word(text, j)
        if name == "newline":
            flush()
            out.append(LineBreak())
            return _after_word(text, j)
        if name in _RAISED_OR_FRAMED:
            if name == "framebox":
                _, j = _opt(text, j)
                _, j = _opt(text, j)
            grp = _arg(text, j)
            if grp is None:
                return j
            flush()
            items = self._scan(grp[0], style)
            latex = _as_math(items)
            if latex is None:
                self.issue("lost", m.group(0) + "{" + grp[0] + "}",
                           f"\\{name} of this content is not supported; only its text is kept")
                out.extend(items)
            elif latex:
                out.append(Math(_RAISED_OR_FRAMED[name] % latex))
            return grp[1]
        if name == "textcolor":  # the ink has one colour: only the text is kept
            _, j = _opt(text, j)
        if name in _STYLE_CMDS or name in _PLAIN_CMDS:
            _, j = _opt(text, j)
            if name in ("makebox", "framebox"):
                _, j = _opt(text, j)
            grp = _arg(text, j)
            if grp is None:
                return j
            flush()
            inner = _add_style(style, _STYLE_CMDS[name]) if name in _STYLE_CMDS else style
            if name == "ensuremath":
                out.append(Math(self.math(grp[0])))
            else:
                out.extend(self._scan(grp[0], inner))
            return grp[1]
        if name in ("footnote", "thanks"):
            number, j = _opt(text, j)
            grp = _arg(text, j)
            if grp is None:
                return j
            flush()
            if number is not None and number.strip().isdigit():
                st.footnotes = int(number.strip())  # \footnote[7]{..} sets the counter
            else:
                st.footnotes += 1
            out.append(Footnote(st.footnotes, tuple(self.parse(grp[0]))))
            return grp[1]
        if name in ("ref", "pageref", "autoref", "cref", "Cref", "eqref"):
            grp = _arg(text, j)
            if grp is None:
                return j
            value = st.ref(grp[0])
            if value is None:
                buf.append("(?)")
                self.issue("unknown", m.group(0) + "{" + grp[0] + "}", "reference to an unknown label")
            elif name == "eqref":
                buf.append(f"({value})")
            else:
                buf.append(value)
            return grp[1]
        if name == "cite":
            note, j = _opt(text, j)
            grp = _arg(text, j)
            if grp is None:
                return j
            keys = [k.strip() for k in grp[0].split(",")]
            nums = []
            for k in keys:
                if k in st.citations:
                    nums.append(st.citations[k])
                else:
                    nums.append("?")
                    self.issue("unknown", r"\cite{%s}" % k, "citation of an unknown key")
            if note:
                note = plain_text(self.parse(note))
            buf.append("[" + ", ".join(nums) + (f", {note}" if note else "") + "]")
            return grp[1]
        if name == "label":
            grp = _arg(text, j)
            if grp is None:
                return j
            st.numbering.labels[grp[0].strip()] = st.current_label
            return grp[1]
        if name == "url" or name == "path":
            grp = _arg(text, j)
            if grp is None:
                return j
            buf.append(grp[0])
            return grp[1]
        if name == "href":
            grp = _arg(text, j)
            grp2 = _arg(text, grp[1]) if grp else None
            if grp2 is None:
                return j
            flush()
            out.extend(self._scan(grp2[0], style))
            return grp2[1]
        if name == "textcolor":
            grp = _arg(text, j)
            grp2 = _arg(text, grp[1]) if grp else None
            if grp2 is None:
                return j
            flush()
            out.extend(self._scan(grp2[0], style))
            return grp2[1]
        if name in ("hspace", "hspace*"):
            grp = _arg(text, j)
            if grp is None:
                return j
            em = length_em(grp[0])
            flush()
            if em is not None and em > 0.4:
                out.append(Space(min(em, 20.0)))
            elif em is None or em > 0:
                buf.append(" ")
            return grp[1]
        if name in ("input", "include", "bibliography", "includepdf"):
            grp = _arg(text, j)
            self.issue("lost", m.group(0) + ("{%s}" % grp[0] if grp else ""), "external file not included")
            return grp[1] if grp else j
        if name in _DROP_WITH_ARGS:
            k = j
            for _ in range(max(1, _DROP_WITH_ARGS[name])):
                _, k = _opt(text, k)
                grp = _arg(text, k)
                if grp is None:
                    break
                k = grp[1]
            return k
        if name in _DROP:
            if name in ("linebreak", "nolinebreak", "pagebreak", "nopagebreak", "allowbreak"):
                _, j = _opt(text, j)  # \linebreak[4]: the priority is not text
            return _after_word(text, j) if name.isalpha() else j
        if name == "item":
            return j
        # Unknown command: keep the text of its arguments, report it.
        self.issue("unknown", m.group(0), "unknown command; the text of its arguments is kept")
        k = j
        while True:
            opt, k2 = _opt(text, k)
            if opt is None:
                break
            k = k2
        flush()
        while True:
            grp = _braced(text, k) if k < n and text[k] == "{" else None
            if grp is None:
                break
            out.extend(self._scan(grp[0], style))
            k = grp[1]
        return k if k > j else _after_word(text, j) if name.isalpha() else j


# Text commands written as formulas: raised/lowered text and framed text.
_RAISED_OR_FRAMED = {"textsuperscript": "{}^{%s}", "textsubscript": "{}_{%s}",
                     "fbox": r"\boxed{%s}", "framebox": r"\boxed{%s}"}


def _as_math(items: list[Inline]) -> str | None:
    """Math source of text and inline formulas (``\\text{..}`` around the text).

    ``None`` when the items hold something a formula cannot (a footnote, a
    line break) or text with characters that are special in math.
    """
    parts = []
    for item in items:
        if isinstance(item, Text):
            if re.search(r"[\\{}$^_#%&~]", item.text):
                return None
            parts.append(r"\text{%s}" % item.text.replace("\u00a0", " ") if item.text.strip() else " ")
        elif isinstance(item, Math):
            parts.append(item.latex)
        else:
            return None
    return "".join(parts).strip()


def _after_word(text: str, j: int) -> int:
    """A control word swallows the spaces after it (and an empty ``{}``)."""
    while j < len(text) and text[j] in " \t\n":
        j += 1
    if text.startswith("{}", j):
        j += 2
    return j


def _add_style(style: str, letter: str) -> str:
    return style if letter in style else "".join(sorted(style + letter))


def _tidy(items: list[Inline]) -> list[Inline]:
    """Collapse whitespace, merge text runs, trim both ends and around line breaks."""
    out: list[Inline] = []
    for item in items:
        if isinstance(item, Text):
            text = re.sub(r"[ \t\r\n]+", " ", item.text)
            item = Text(text, item.style)
        out.append(item)
    out = merge_text(out)
    # No double spaces across style changes.
    for k in range(1, len(out)):
        a, b = out[k - 1], out[k]
        if isinstance(a, Text) and isinstance(b, Text) and a.text.endswith(" ") and b.text.startswith(" "):
            out[k] = Text(b.text[1:], b.style)
    # Trim at both ends and next to forced line breaks.
    for k, item in enumerate(out):
        if not isinstance(item, Text):
            continue
        if k == 0 or isinstance(out[k - 1], LineBreak):
            item = Text(item.text.lstrip(" "), item.style)
        if k == len(out) - 1 or isinstance(out[k + 1], LineBreak):
            item = Text(item.text.rstrip(" "), item.style)
        out[k] = item
    out = merge_text(out)
    while out and isinstance(out[0], (LineBreak, Space)):
        out.pop(0)
    while out and isinstance(out[-1], (LineBreak, Space)):
        out.pop()
    return out


def latex_to_text(text: str) -> str:
    """Plain text of a run of LaTeX text (math is kept as ``$...$``)."""
    items = _InlineParser(_State(), []).parse(text)
    return plain_text(items).replace("\\n", " ").replace("\u00a0", " ")


def parse_inline(text: str) -> list[Inline]:
    return _InlineParser(_State(), []).parse(text)


def _env_end(text: str, name: str, start: int) -> tuple[int, int]:
    """Index of the matching ``\\end{name}`` (handles nesting) and the index after it."""
    pattern = re.compile(r"\\(begin|end)\{%s\}" % re.escape(name))
    depth = 1
    for m in pattern.finditer(text, start):
        depth += 1 if m.group(1) == "begin" else -1
        if depth == 0:
            return m.start(), m.end()
    return len(text), len(text)


def _split_items(body: str, command: str = "item") -> tuple[str, list[tuple[str | None, str]]]:
    """Text before the first item and the top-level ``\\item [label]`` pieces of a list body."""
    items: list[tuple[str | None, str]] = []
    depth = 0
    pos = None
    label = None
    before = body
    pattern = r"\\(begin|end)\{[^}]*\}|\\%s\b" % command
    if command == "bibitem":
        pattern = r"\\(begin|end)\{[^}]*\}|\\bibitem\b(\s*\[[^\]]*\])?\s*\{([^{}]*)\}"
    skip_to = 0
    for m in re.finditer(pattern, body):
        if m.start() < skip_to:
            continue
        token = m.group(0)
        if token.startswith(r"\begin"):
            depth += 1
        elif token.startswith(r"\end"):
            depth -= 1
        elif depth == 0:
            if pos is not None:
                items.append((label, body[pos : m.start()]))
            else:
                before = body[: m.start()]
            if command == "bibitem":
                pos, label = m.end(), m.group(3)
            else:
                label, pos = _opt(body, m.end())
            skip_to = pos
    if pos is not None:
        items.append((label, body[pos:]))
    return (before, items) if items else (body, [])


# Labels of enumerate by depth (LaTeX defaults): prefix, counter style, suffix.
_ENUM_DEFAULT = (("", "1", "."), ("(", "a", ")"), ("", "i", "."), ("", "A", "."))
_ENUM_STYLES = {r"\arabic": "1", r"\alph": "a", r"\Alph": "A", r"\roman": "i", r"\Roman": "I"}
# enumitem keys that only change the spacing or the look.
_LIST_LAYOUT_KEYS = frozenset(
    "leftmargin rightmargin labelsep itemsep topsep parsep partopsep noitemsep nosep labelwidth "
    "labelindent itemindent align wide widest before after font format listparindent "
    "beginpenalty endpenalty midpenalty ref".split()
)


def _roman(n: int) -> str:
    out = ""
    for value, digits in ((1000, "m"), (900, "cm"), (500, "d"), (400, "cd"), (100, "c"), (90, "xc"),
                          (50, "l"), (40, "xl"), (10, "x"), (9, "ix"), (5, "v"), (4, "iv"), (1, "i")):
        while n >= value:
            out += digits
            n -= value
    return out


def _counter(n: int, style: str) -> str:
    if style == "a":
        return chr(ord("a") + (n - 1) % 26)
    if style == "A":
        return chr(ord("A") + (n - 1) % 26)
    if style == "i":
        return _roman(n)
    if style == "I":
        return _roman(n).upper()
    return str(n)


def _list_options(env: str, opt: str) -> tuple[tuple[str, str, str] | None, str | None, int, list[str]]:
    """Options of a list environment: ``(enumerate label, itemize marker, start, not understood)``.

    Understood: the ``enumerate`` package short form (``[(a)]``, ``[i.]``,
    ``[A)]``) and the enumitem keys ``label=`` and ``start=``; keys that only
    change the spacing are ignored.
    """
    label = None
    marker = None
    start = 1
    unknown: list[str] = []
    if "=" not in opt and env == "enumerate":
        text = opt.replace("{", "").replace("}", "")
        m = re.search(r"[aAiI1]", text)
        if m:
            return (text[: m.start()], m.group(0), text[m.end() :]), None, 1, []
        return None, None, 1, [opt]
    for part in _split_top(opt, ","):
        key, _, value = part.partition("=")
        key, value = key.strip(), value.strip()
        if not key:
            continue
        if key in ("label", "label*"):
            if value.startswith("{") and value.endswith("}"):
                value = value[1:-1]
            m = re.search(r"(\\arabic|\\alph|\\Alph|\\roman|\\Roman)\*", value)
            if m and env == "enumerate":
                label = (value[: m.start()], _ENUM_STYLES[m.group(1)], value[m.end() :])
            elif not m and env == "itemize":
                marker = value
            else:
                unknown.append(part)
        elif key == "start" and value.isdigit():
            start = int(value)
        elif key not in _LIST_LAYOUT_KEYS:
            unknown.append(part)
    return label, marker, start, unknown


def _split_top(text: str, sep: str) -> list[str]:
    """Split at ``sep`` outside braces."""
    parts, depth, cur = [], 0, []
    for ch in text:
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
        if ch == sep and depth == 0:
            parts.append("".join(cur))
            cur = []
        else:
            cur.append(ch)
    parts.append("".join(cur))
    return parts


class _Caption:
    """Internal block: a ``\\caption`` found inside a float."""

    def __init__(self, inlines: list[Inline], number: str):
        self.inlines = inlines
        self.number = number


class _Parser:
    def __init__(self, state: _State, list_level: int = 0, *, align: str = "left", indent: int = 0,
                 float_kind: str | None = None) -> None:
        self.state = state
        self.blocks: list = []
        self.paragraph: list[str] = []
        self.list_level = list_level  # level of a list started here
        self.align = align
        self.indent = indent
        self.float_kind = float_kind  # "table"/"figure" inside a float

    # -- helpers -----------------------------------------------------------

    def inline(self, text: str, style: str = "") -> list[Inline]:
        issues: list[Issue] = []
        items = _InlineParser(self.state, issues).parse(text, style)
        self.notes(issues)
        return items

    def notes(self, issues: list[Issue]) -> None:
        for issue in issues:
            self.blocks.append(Note(issue))

    def issue(self, kind: str, source: str, reason: str) -> None:
        self.blocks.append(Note(Issue(kind, source, reason)))

    def flush(self) -> None:
        text = "".join(self.paragraph)
        self.paragraph = []
        for chunk in re.split(r"\n[ \t]*\n", text):
            if chunk.strip():
                inlines = self.inline(chunk)
                if inlines and any(not isinstance(x, Text) or x.text.strip() for x in inlines):
                    self.blocks.append(Paragraph(inlines, self.indent, self.align))

    def display(self, body: str, env: str | None) -> None:
        self.flush()
        st = self.state
        blocks = parse_display(body, env, st.numbering)
        issues: list[Issue] = []
        inline = _InlineParser(st, issues)
        for block in blocks:
            if isinstance(block, DisplayMath):
                block.latex = inline.math(block.latex)
            elif isinstance(block, MathRows):
                block.rows = [[inline.math(c) for c in row] for row in block.rows]
        self.notes(issues)
        self.blocks.extend(blocks)

    # -- lists ---------------------------------------------------------------

    def parse_list(self, env: str, body: str, level: int) -> list[Block]:
        """Blocks of a list environment.

        The body of every item is parsed like the document body. Its first
        paragraph is the item; later paragraphs (text after display math or a
        nested list) become continuation items without a marker (``""``).
        Display math and code inside an item go between the parts of the list.
        """
        out: list[Block] = []
        notes: list[Block] = []

        def add(item: ListItem) -> None:
            if not item.inlines:
                return
            if not out or not isinstance(out[-1], ListBlock):
                out.append(ListBlock())
            out[-1].items.append(item)

        st = self.state
        enum_label = _ENUM_DEFAULT[min(st.enum_depth, 3)]
        item_marker = None
        counter = 1
        if env != "thebibliography":
            opt, j = _opt(body, 0)
            if opt is not None:
                body = body[j:]
                label_opt, item_marker, counter, unknown = _list_options(env, opt)
                enum_label = label_opt or enum_label
                for part in unknown:
                    self.issue("unknown", "\\begin{%s}[%s]" % (env, part), "list option not understood")
        command = "bibitem" if env == "thebibliography" else "item"
        before, items = _split_items(body, command)
        if before.strip():
            # Text before the first \item (LaTeX would stop here): kept as text.
            sub = _Parser(st, list_level=level)
            sub.run(before)
            out.extend(sub.blocks)
        if env == "enumerate":
            st.enum_depth += 1
        for n, (label, content) in enumerate(items, start=1):
            kind = ""
            label_inlines = None
            if env == "thebibliography":
                marker = f"[{n}]"
                if label is not None:
                    self.state.citations[label.strip()] = str(n)
            elif label is not None:
                label_inlines = self.inline(label)
                marker = plain_text(label_inlines).strip()
                if env == "description":
                    kind = "description"
                if not marker:  # \item[]: no label at all
                    marker, label_inlines = " ", None
            elif env == "enumerate":
                pre, style, post = enum_label
                marker = pre + _counter(counter, style) + post
                st.current_label = _counter(counter, style)
                counter += 1
            elif item_marker is not None:
                label_inlines = self.inline(item_marker)
                marker = plain_text(label_inlines).strip() or "-"
            else:
                marker = "-"
            sub = _Parser(self.state, list_level=level + 1)
            sub.run(content)
            first = True
            for block in sub.blocks:
                if isinstance(block, Note):
                    notes.append(block)
                    continue
                if isinstance(block, Paragraph):
                    add(ListItem(block.inlines, marker=marker if first else "", level=min(level, 3),
                                 kind=kind if first else "", label=label_inlines if first else None))
                elif isinstance(block, ListBlock):
                    for item in block.items:
                        add(item)
                else:
                    out.append(block)
                first = False
            if first and kind == "description":  # a label without text
                add(ListItem([Text("")], marker=marker, level=min(level, 3), kind=kind, label=label_inlines))
        if env == "enumerate":
            st.enum_depth -= 1
        return notes + out

    # -- floats ----------------------------------------------------------------

    def float_env(self, kind: str, body: str) -> None:
        """``table``/``figure``: the caption goes to the table or figure inside."""
        self.flush()
        sub = _Parser(self.state, self.list_level, align="center", float_kind=kind)
        sub.run(body)
        blocks = sub.blocks
        targets = [b for b in blocks if isinstance(b, (Table, Figure))]
        captions = [b for b in blocks if isinstance(b, _Caption)]
        if kind == "figure" and not targets:
            # A figure without \includegraphics (e.g. only a caption): still a frame.
            fig = Figure(None, "figure")
            blocks.insert(0, fig)
            targets = [fig]
        out = []
        for b in blocks:
            if isinstance(b, _Caption):
                label = f"{self.state.name(kind)} {b.number}: "
                cap = [Text(label), *b.inlines]
                if len(targets) == 1 and isinstance(targets[0], (Table, Figure)) and targets[0].caption is None:
                    t = targets[0]
                    t.caption = merge_text(cap)
                    if isinstance(t, Table):
                        t.caption_above = blocks.index(b) < blocks.index(t)
                else:
                    out.append(Paragraph(merge_text(cap), 0, "center"))
                continue
            out.append(b)
        del captions
        self.blocks.extend(out)

    def caption(self, text: str) -> None:
        self.flush()
        st = self.state
        kind = self.float_kind or "figure"
        if kind == "table":
            st.tables += 1
            number = str(st.tables)
        else:
            st.figures += 1
            number = str(st.figures)
        st.current_label = number
        self.blocks.append(_Caption(self.inline(text), number))

    # -- headings ----------------------------------------------------------------

    def heading(self, cmd: str, starred: bool, arg: str) -> None:
        self.flush()
        st = self.state
        level = _SECTION_LEVELS[cmd]
        prefix = ""
        if cmd in ("section", "subsection", "subsubsection") and not starred:
            idx = level - 1
            st.sections[idx] += 1
            for k in range(idx + 1, 3):
                st.sections[k] = 0
            number = ".".join(str(x) for x in st.sections[: idx + 1])
            st.current_label = number
            prefix = number + ". "
        inlines = self.inline(arg)
        if inlines:
            if prefix:
                inlines = merge_text([Text(prefix), *inlines])
            self.blocks.append(Heading(min(level + st_offset(st), 3), inlines))

    def theorem(self, env: str, body: str) -> None:
        self.flush()
        st = self.state
        title, numbered = st.theorem_names.get(env, (None, False))
        if title is None:
            hr, en, numbered = _THEOREMS[env]
            title = hr if st.croatian else en
        opt, j = _opt(body, 0)
        body = body[j:] if opt is not None else body
        label = title
        if numbered:
            st.theorems[env] = st.theorems.get(env, 0) + 1
            label += f" {st.theorems[env]}"
            st.current_label = str(st.theorems[env])
        head: list[Inline] = [Text(label + ("" if opt else ". "), "b")]
        if opt:
            head += [Text(" (", "b"), *self.inline(opt, "b"), Text("). ", "b")]
        sub = _Parser(st, self.list_level, align=self.align, indent=self.indent)
        sub.run(body)
        style_body = env in ("proof", "dokaz")
        if style_body:
            # \begin{proof}[Dokaz tvrdnje] replaces the word "Proof".
            head = [*self.inline(opt, "i"), Text(". ", "i")] if opt else [Text(title + ". ", "i")]
        if sub.blocks and isinstance(sub.blocks[0], Paragraph):
            sub.blocks[0].inlines = merge_text(head + sub.blocks[0].inlines)
        else:
            sub.blocks.insert(0, Paragraph(merge_text(head)))
        self.blocks.extend(sub.blocks)

    # -- main loop -----------------------------------------------------------------

    def run(self, text: str) -> None:
        i = 0
        n = len(text)
        st = self.state
        while i < n:
            if text.startswith(r"\[", i):
                end = text.find(r"\]", i + 2)
                end = n if end < 0 else end
                self.display(text[i + 2 : end], None)
                i = end + 2
                continue
            if text.startswith("$$", i):
                end = text.find("$$", i + 2)
                end = n if end < 0 else end
                self.display(text[i + 2 : end], None)
                i = end + 2
                continue
            if text.startswith("\\", i):
                j = self.command(text, i)
                if j is not None:
                    i = j
                    continue
                # Inline material (including \( ... \)) stays in the paragraph.
                m = re.match(r"\\\(.*?\\\)|\\.[A-Za-z]*", text[i:], re.DOTALL)
                if m is None:  # a lone backslash at the very end
                    i += 1
                    continue
                self.paragraph.append(m.group(0))
                i += m.end()
                continue
            if text[i] == "$":
                m = _INLINE_MATH.match(text, i)
                if m and m.group(2) is not None:
                    self.paragraph.append(m.group(0))
                    i = m.end()
                    continue
            if text[i] == "{":
                # Keep groups whole so that a block command inside ({\bf ...}) stays inline.
                grp = _braced(text, i)
                if grp is not None and not re.search(r"\\begin\{|\n[ \t]*\n", grp[0]):
                    self.paragraph.append(text[i : grp[1]])
                    i = grp[1]
                    continue
            self.paragraph.append(text[i])
            i += 1
        self.flush()

    def command(self, text: str, i: int) -> int | None:
        """Handle a block-level command at ``text[i]``; ``None`` if it is inline material."""
        st = self.state
        m = re.match(r"\\begin\{([A-Za-z@]+)(\*?)\}", text[i:])
        if m:
            name, star = m.group(1), m.group(2)
            start = i + m.end()
            end, after = _env_end(text, name + star, start)
            body = text[start:end]
            self.environment(name, star, body)
            return after
        m = re.match(r"\\(part|chapter|section|subsection|subsubsection)(\*?)\s*(\[[^\]]*\])?\s*", text[i:])
        if m:
            arg = _braced(text, i + m.end())
            if arg is not None:
                self.heading(m.group(1), bool(m.group(2)), arg[0])
                return arg[1]
        m = re.match(r"\\(paragraph|subparagraph)\*?\s*(\[[^\]]*\])?\s*", text[i:])
        if m:
            arg = _braced(text, i + m.end())
            if arg is not None:
                self.flush()
                # Run-in heading: bold text at the start of the paragraph.
                self.paragraph.append(r"\textbf{%s} " % arg[0])
                return arg[1]
        if text.startswith(r"\maketitle", i):
            self.flush()
            self.blocks.extend(st_title_blocks(st, self))
            return i + len(r"\maketitle")
        m = re.match(r"\\caption\*?\s*(\[[^\]]*\])?\s*", text[i:])
        if m:
            arg = _braced(text, i + m.end())
            if arg is not None:
                self.caption(arg[0])
                return arg[1]
        m = re.match(r"\\includegraphics\*?\s*(\[([^\]]*)\])?\s*", text[i:])
        if m:
            arg = _braced(text, i + m.end())
            if arg is not None:
                self.flush()
                width = 0.6
                w = re.search(r"width\s*=\s*([^,\]]+)", m.group(2) or "")
                if w:
                    em = length_em(w.group(1))
                    if em is not None:
                        width = max(0.15, min(1.0, em / TEXTWIDTH_EM))
                target = arg[0].strip()
                self.blocks.append(Figure(None, target, width))
                if not is_sketch_name(target):
                    self.blocks.append(Note(Issue("placeholder", r"\includegraphics{%s}" % target,
                                                  "figure drawn as an empty frame")))
                return arg[1]
        if re.match(r"\\(hrule|rule)\b", text[i:]):
            self.flush()
            self.blocks.append(Rule())
            m = re.match(r"\\hrule|\\rule(\[[^\]]*\])?(\{[^}]*\}){0,2}", text[i:])
            return i + (m.end() if m else 1)
        m = re.match(r"\\(newpage|clearpage|cleardoublepage|pagebreak)\b", text[i:])
        if m:
            self.flush()
            self.blocks.append(PageBreak())
            _, j = _opt(text, i + m.end())  # \pagebreak[2]
            return j
        m = re.match(r"\\(par)\b", text[i:])
        if m:
            self.paragraph.append("\n\n")
            return i + m.end()
        m = re.match(r"\\(bigskip|medskip|smallskip)\b", text[i:])
        if m:
            self.flush()
            self.blocks.append(VSpace({"bigskip": 1, "medskip": 1, "smallskip": 0}[m.group(1)]))
            return i + m.end()
        m = re.match(r"\\vspace\*?\s*", text[i:])
        if m:
            arg = _braced(text, i + m.end())
            if arg is not None:
                self.flush()
                em = length_em(arg[0])
                rows = int(round((em or 1.0) * 10.0 / 16.0)) if em is None or em > 0 else 0
                if rows > 0:
                    self.blocks.append(VSpace(min(rows, 10)))
                return arg[1]
        return None

    def environment(self, name: str, star: str, body: str) -> None:
        st = self.state
        if name in DISPLAY_ENVS:
            self.display(body, name + star)
        elif name in _LIST_ENVS or name == "thebibliography":
            self.flush()
            if name == "thebibliography":
                body = re.sub(r"^\s*\{[^{}]*\}", "", body)
                self.blocks.append(Heading(min(1 + st_offset(st), 3), [Text(st.name("references"))]))
            self.blocks.extend(self.parse_list(name, body, self.list_level))
        elif name in _VERBATIM_ENVS:
            self.flush()
            body = re.sub(r"^\[[^\]\n]*\]", "", body)  # lstlisting options
            if name == "minted":
                body = re.sub(r"^\s*\{[^{}]*\}", "", body)
            lines = body.strip("\n").split("\n")
            self.blocks.append(CodeBlock([ln.rstrip() for ln in lines]))
        elif name in _TABULAR_ENVS:
            self.flush()
            caption = None
            if name in ("longtable", "supertabular"):
                body, caption = self._table_caption(body)
            issues: list[Issue] = []
            table = parse_tabular(name, body, self.inline_cell(issues), issues)
            self.notes(issues)
            if table is not None:
                if caption is not None:
                    table.caption, table.caption_above = caption
                self.blocks.append(table)
        elif name in ("table", "figure", "wrapfigure", "wraptable", "subfigure"):
            kind = "table" if "table" in name else "figure"
            body = re.sub(r"^\s*\[[^\]]*\]", "", body)
            if name.startswith("wrap"):
                body = re.sub(r"^\s*\{[^{}]*\}(\{[^{}]*\})?", "", body)
            if name == "subfigure":
                body = re.sub(r"^\s*\{[^{}]*\}", "", body)
            self.float_env(kind, body)
        elif name in _PICTURE_ENVS:
            self.flush()
            self.blocks.append(Figure(None, name, 0.6))
            self.issue("lost", "\\begin{%s}%s" % (name, body[:40]), "drawing replaced by an empty frame")
        elif name in ("center", "flushleft", "flushright"):
            self.flush()
            align = "center" if name == "center" else self.align
            sub = _Parser(st, self.list_level, align=align, indent=self.indent, float_kind=self.float_kind)
            sub.run(body)
            self.blocks.extend(sub.blocks)
        elif name in ("quote", "quotation", "verse"):
            self.flush()
            sub = _Parser(st, self.list_level, align=self.align, indent=self.indent + 2,
                          float_kind=self.float_kind)
            sub.run(body)
            self.blocks.extend(sub.blocks)
        elif name == "abstract":
            self.flush()
            self.blocks.append(Heading(min(2 + st_offset(st), 3), [Text(st.name("abstract"))]))
            self.run_sub(body)
        elif name in st.theorem_names or name in _THEOREMS:
            self.theorem(name, body)
        elif name in ("minipage",):
            body = re.sub(r"^\s*(\[[^\]]*\])*\s*\{[^{}]*\}", "", body)
            self.run_sub(body)
        elif name in ("document", "small", "footnotesize", "large", "multicols", "spacing",
                      "singlespace", "onehalfspace", "doublespace", "frame", "samepage", "sloppypar"):
            if name in ("multicols", "spacing"):
                body = re.sub(r"^\s*\{[^{}]*\}", "", body)
            self.run_sub(body)
        else:
            self.issue("unknown", "\\begin{%s}" % name, "unknown environment; its content is kept")
            self.run_sub(body)

    def _table_caption(self, body: str) -> tuple[str, tuple[list[Inline], bool] | None]:
        """Take the ``\\caption`` (and its ``\\label``) out of a ``longtable`` body.

        Returns the body without them and ``(caption, above)``: the caption
        inlines with "Table N: " and whether it came before the first row.
        """
        m = re.search(r"\\caption\*?\s*(\[[^\]]*\])?\s*(?=\{)", body)
        grp = _braced(body, m.end()) if m else None
        if grp is None:
            return body, None
        end = grp[1]
        lab = re.match(r"\s*\\label\s*\{([^{}]*)\}", body[end:])
        st = self.state
        st.tables += 1
        number = str(st.tables)
        st.current_label = number
        if lab:
            st.numbering.labels[lab.group(1).strip()] = number
            end += lab.end()
        row_end = re.match(r"\s*\\\\", body[end:])
        if row_end:
            end += row_end.end()
        before = body[: m.start()]
        spec = _arg(before, 0)
        if spec is not None:
            before = before[spec[1] :]
        before = re.sub(r"\\(hline|toprule|midrule|bottomrule|endhead|endfirsthead)\b", "", before)
        above = not before.strip()
        issues: list[Issue] = []
        inlines = merge_text([Text(f"{st.name('table')} {number}: "),
                              *_InlineParser(st, issues).parse(grp[0])])
        self.notes(issues)
        return body[: m.start()] + body[end:], (inlines, above)

    def run_sub(self, body: str) -> None:
        """Parse ``body`` with the same settings (paragraph boundaries around it)."""
        self.flush()
        sub = _Parser(self.state, self.list_level, align=self.align, indent=self.indent,
                      float_kind=self.float_kind)
        sub.run(body)
        self.blocks.extend(sub.blocks)

    def inline_cell(self, issues: list[Issue]):
        st = self.state

        def parse(text: str) -> list[Inline]:
            return _InlineParser(st, issues).parse(text)

        return parse


def st_offset(st: _State) -> int:
    return st.section_offset


def st_title_blocks(st: _State, parser: _Parser) -> list[Block]:
    meta = st.meta
    blocks: list[Block] = []
    if meta.get("title"):
        blocks.append(Heading(1, parser.inline(meta["title"])))
    for key in ("author", "date"):
        value = meta.get(key)
        if value is None:
            continue
        value = re.sub(r"\s*\\and\b\s*", ", ", value)
        inlines = parser.inline(value)
        if inlines:
            blocks.append(Paragraph(inlines))
    return blocks


def _preamble(text: str, st: _State) -> dict:
    """Title, author, date and settings from the whole source."""
    meta: dict[str, str | None] = {}
    for key in ("title", "author", "date"):
        m = re.search(r"\\%s\s*(\[[^\]]*\])?\s*\{" % key, text)
        if m:
            arg = _braced(text, m.end() - 1)
            if arg:
                meta[key] = arg[0]
    for m in re.finditer(r"\\usepackage\s*\[([^\]]*)\]\s*\{babel\}", text):
        if re.search(r"croatian|hrvatski", m.group(1)):
            st.croatian = True
    if re.search(r"\\babelprovide.*croatian|\\setmainlanguage\{croatian\}", text):
        st.croatian = True
    for m in re.finditer(r"\\newtheorem(\*?)\s*\{([^{}]*)\}\s*(\[[^\]]*\])?\s*\{([^{}]*)\}", text):
        st.theorem_names[m.group(2).strip()] = (m.group(4).strip(), not m.group(1))
    return meta


def _parse_pass(text: str, meta: dict, known: dict[str, str], base: _State) -> tuple[list[Block], _State]:
    st = _State(croatian=base.croatian, theorem_names=dict(base.theorem_names), known=known,
                citations=dict(base.citations), meta=meta)
    st.section_offset = 1 if meta.get("title") and re.search(r"\\maketitle\b", text) else 0
    parser = _Parser(st)
    parser.run(text)
    return parser.blocks, st


def parse_latex(source: str) -> Document:
    text = strip_comments(source.replace("\r\n", "\n").replace("\r", "\n"))
    text, macro_issues = expand_macros(text)
    base = _State()
    meta = _preamble(text, base)
    begin = re.search(r"\\begin\{document\}", text)
    if begin:
        end = re.search(r"\\end\{document\}", text)
        text = text[begin.end() : end.start() if end else len(text)]
    elif re.search(r"\\documentclass", text):
        # A preamble without a body: nothing to write, but say so.
        macro_issues.append(Issue("lost", text.strip()[:60], "no \\begin{document}: the document has no body"))
        text = ""
    # Two passes: the first one only collects labels and bibliography keys
    # (\ref may come before \label).
    _, first = _parse_pass(text, meta, {}, base)
    base.citations = first.citations
    blocks, _ = _parse_pass(text, meta, dict(first.numbering.labels), base)
    # A \caption outside a float: written as a centered line.
    blocks = [Paragraph(b.inlines, 0, "center") if isinstance(b, _Caption) else b for b in blocks]
    notes: list[Block] = [Note(issue) for issue in macro_issues]
    return Document(notes + blocks)
