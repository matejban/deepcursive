"""Minimal LaTeX front end (the subset used for lecture notes).

Supported: the preamble is ignored (``\\title`` is written by ``\\maketitle``),
``\\section``/``\\subsection``/``\\subsubsection`` (also starred),
paragraphs, inline math ``$...$`` and ``\\(...\\)``, display math ``\\[...\\]``,
``$$...$$`` and the ``equation``/``align``/``gather``/``multline`` family (one
formula per row), ``itemize``/``enumerate`` with ``\\item`` (nested),
``verbatim``. Text formatting commands keep their argument (``\\textbf{x}``
-> ``x``), Croatian accent commands become letters (``\\v{c}`` -> ``č``), and
other environments are unwrapped.
"""

from __future__ import annotations

import re

from .document import (
    Block,
    CodeBlock,
    DisplayMath,
    Document,
    Heading,
    Inline,
    ListBlock,
    ListItem,
    Math,
    Paragraph,
    Rule,
    Text,
    merge_text,
    split_display,
)

_DISPLAY_ENVS = (
    "equation", "align", "alignat", "gather", "multline", "flalign", "eqnarray",
    "displaymath", "math",
)
_LIST_ENVS = ("itemize", "enumerate", "description")
_VERBATIM_ENVS = ("verbatim", "lstlisting", "minted")
_SECTION_LEVELS = {
    "part": 1, "chapter": 1, "section": 1, "subsection": 2, "subsubsection": 3,
    "paragraph": 3, "subparagraph": 3,
}

# Commands whose (single, braced) argument is dropped together with them.
_DROP_WITH_ARG = frozenset(
    "label ref eqref cite pageref vspace hspace vskip hskip includegraphics "
    "footnote thanks url bibliography bibliographystyle input include "
    "setlength addtolength pagestyle thispagestyle newcommand renewcommand "
    "usepackage documentclass".split()
)
# Commands that produce nothing.
_DROP = frozenset(
    "maketitle tableofcontents noindent centering raggedright raggedleft newline "
    "linebreak par smallskip medskip bigskip indent clearpage newpage pagebreak "
    "hfill vfill quad qquad small large Large LARGE huge Huge normalsize "
    "footnotesize scriptsize tiny bfseries itshape mdseries rmfamily sffamily "
    "ttfamily upshape normalfont item".split()
)
_ACCENTS = {
    ("v", "c"): "č", ("v", "C"): "Č", ("v", "s"): "š", ("v", "S"): "Š",
    ("v", "z"): "ž", ("v", "Z"): "Ž", ("'", "c"): "ć", ("'", "C"): "Ć",
    ("'", "e"): "é", ("'", "a"): "á", ("'", "o"): "ó", ("`", "e"): "è",
    ('"', "a"): "ä", ('"', "o"): "ö", ('"', "u"): "ü",
}
_SYMBOLS = {
    "dj": "đ", "DJ": "Đ", "ss": "ß", "ldots": "...", "dots": "...", "LaTeX": "LaTeX",
    "TeX": "TeX", "textendash": "–", "textemdash": "—", "%": "%", "&": "&", "$": "$",
    "#": "#", "_": "_", "{": "{", "}": "}", " ": " ", ",": " ", ";": " ", "!": "",
    "textbackslash": "\\", "S": "§",
}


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
    for i in range(start, len(text)):
        c = text[i]
        if c == "\\":
            continue
        if c == "{" and (i == 0 or text[i - 1] != "\\"):
            depth += 1
        elif c == "}" and text[i - 1] != "\\":
            depth -= 1
            if depth == 0:
                return text[start + 1 : i], i + 1
    return text[start + 1 :], len(text)


def latex_to_text(text: str) -> str:
    """Plain text of a run of LaTeX text (no math inside)."""
    out: list[str] = []
    i = 0
    n = len(text)
    while i < n:
        c = text[i]
        if c == "\\":
            if i + 1 < n and text[i + 1] == "\\":
                out.append(" ")
                i += 2
                continue
            m = re.match(r"\\([A-Za-z]+|.)\*?", text[i:])
            if m is None:
                i += 1
                continue
            name = m.group(1)
            j = i + m.end()
            # Accents: \v{c}, \v c, \'c, \'{c}
            if name in ("v", "'", "`", '"', "^", "~", "c", "u", "H"):
                k = j
                while k < n and text[k] == " " and name.isalpha():
                    k += 1
                arg = _braced(text, k)
                letter, end = (arg[0].strip(), arg[1]) if arg else (text[k : k + 1], k + 1)
                if (name, letter) in _ACCENTS:
                    out.append(_ACCENTS[(name, letter)])
                    i = end
                    continue
                if name in "'\"`^~" and letter:
                    out.append(letter)
                    i = end
                    continue
            if name in _SYMBOLS:
                out.append(_SYMBOLS[name])
                if name.isalpha():  # a control word swallows the spaces after it
                    while j < n and text[j] in " \t":
                        j += 1
                    if text.startswith("{}", j):
                        j += 2
                i = j
                continue
            while j < n and text[j] == "[":  # optional arguments
                close = text.find("]", j)
                j = close + 1 if close >= 0 else n
            if name in _DROP_WITH_ARG:
                arg = _braced(text, j)
                i = arg[1] if arg else j
                continue
            if name in _DROP:
                i = j
                continue
            # Any other command: keep the text of its arguments.
            i = j
            continue
        if c in "{}":
            i += 1
            continue
        if c == "~":
            out.append(" ")
            i += 1
            continue
        if text.startswith("---", i):
            out.append("—")
            i += 3
            continue
        if text.startswith("--", i):
            out.append("–")
            i += 2
            continue
        if text.startswith("``", i) or text.startswith("''", i):
            out.append('"')
            i += 2
            continue
        out.append(c)
        i += 1
    return re.sub(r"[ \t\r\n]+", " ", "".join(out))


# \( ... \), an escaped character (skipped: "\$" is a dollar, "\\" a line
# break), or $ ... $.
_INLINE_MATH = re.compile(r"\\\((.+?)\\\)|\\.|\$((?:\\.|[^$\\])+?)\$", re.DOTALL)


def parse_inline(text: str) -> list[Inline]:
    out: list[Inline] = []
    pos = 0
    for m in _INLINE_MATH.finditer(text):
        if m.group(1) is None and m.group(2) is None:
            continue  # an escape: stays in the text
        if m.start() > pos:
            out.append(Text(latex_to_text(text[pos : m.start()])))
        latex = (m.group(1) or m.group(2) or "").strip()
        if latex:
            out.append(Math(" ".join(latex.split())))
        pos = m.end()
    if pos < len(text):
        out.append(Text(latex_to_text(text[pos:])))
    inlines = merge_text(out)
    # Trim the whitespace at both ends of the paragraph.
    if inlines and isinstance(inlines[0], Text):
        inlines[0] = Text(inlines[0].text.lstrip())
    if inlines and isinstance(inlines[-1], Text):
        inlines[-1] = Text(inlines[-1].text.rstrip())
    return merge_text(inlines)


def _env_end(text: str, name: str, start: int) -> tuple[int, int]:
    """Index of the matching ``\\end{name}`` (handles nesting) and the index after it."""
    pattern = re.compile(r"\\(begin|end)\{%s\}" % re.escape(name))
    depth = 1
    for m in pattern.finditer(text, start):
        depth += 1 if m.group(1) == "begin" else -1
        if depth == 0:
            return m.start(), m.end()
    return len(text), len(text)


def _split_items(body: str) -> list[tuple[str | None, str]]:
    """Top-level ``\\item [label]`` pieces of a list environment body."""
    items: list[tuple[str | None, str]] = []
    depth = 0
    pos = None
    label = None
    for m in re.finditer(r"\\(begin|end)\{[^}]*\}|\\item\b(\s*\[([^\]]*)\])?", body):
        token = m.group(0)
        if token.startswith(r"\begin"):
            depth += 1
        elif token.startswith(r"\end"):
            depth -= 1
        elif depth == 0:
            if pos is not None:
                items.append((label, body[pos : m.start()]))
            pos = m.end()
            label = m.group(3)
    if pos is not None:
        items.append((label, body[pos:]))
    return items


class _Parser:
    def __init__(self, list_level: int = 0) -> None:
        self.blocks: list[Block] = []
        self.paragraph: list[str] = []
        self.title: str | None = None
        self.section_offset = 0  # 1 when a title takes the top heading level
        self.list_level = list_level  # level of a list started here

    def flush(self) -> None:
        text = "".join(self.paragraph)
        self.paragraph = []
        for chunk in re.split(r"\n[ \t]*\n", text):
            if chunk.strip():
                inlines = parse_inline(chunk)
                if inlines and any(not isinstance(x, Text) or x.text.strip() for x in inlines):
                    self.blocks.append(Paragraph(inlines))

    def display(self, latex: str) -> None:
        self.flush()
        for row in split_display(latex):
            self.blocks.append(DisplayMath(row))

    def parse_list(self, env: str, body: str, level: int) -> list[Block]:
        """Blocks of a list environment.

        The body of every item is parsed like the document body. Its first
        paragraph is the item; later paragraphs (text after display math or a
        nested list) become continuation items without a marker (``""``).
        Display math and code inside an item go between the parts of the list.
        """
        out: list[Block] = []

        def add(item: ListItem) -> None:
            if not item.inlines:
                return
            if not out or not isinstance(out[-1], ListBlock):
                out.append(ListBlock())
            out[-1].items.append(item)

        for n, (label, content) in enumerate(_split_items(body), start=1):
            if label is not None:
                marker = latex_to_text(label).strip() or "-"
            else:
                marker = f"{n}." if env == "enumerate" else "-"
            sub = _Parser(list_level=level + 1)
            sub.run(content)
            first = True
            for block in sub.blocks:
                if isinstance(block, Paragraph):
                    add(ListItem(block.inlines, marker=marker if first else "", level=min(level, 3)))
                elif isinstance(block, ListBlock):
                    for item in block.items:
                        add(item)
                else:
                    out.append(block)
                first = False
        return out

    def run(self, text: str) -> None:
        i = 0
        n = len(text)
        while i < n:
            if text.startswith(r"\[", i):
                end = text.find(r"\]", i + 2)
                end = n if end < 0 else end
                self.display(text[i + 2 : end])
                i = end + 2
                continue
            if text.startswith("$$", i):
                end = text.find("$$", i + 2)
                end = n if end < 0 else end
                self.display(text[i + 2 : end])
                i = end + 2
                continue
            if text.startswith("\\", i):
                m = re.match(r"\\begin\{([A-Za-z]+)(\*?)\}", text[i:])
                if m:
                    name = m.group(1)
                    start = i + m.end()
                    end, after = _env_end(text, name + m.group(2), start)
                    body = text[start:end]
                    if name in _DISPLAY_ENVS:
                        body = re.sub(r"^\s*\{[^{}]*\}", "", body) if name == "alignat" else body
                        self.display(body)
                    elif name in _LIST_ENVS:
                        self.flush()
                        self.blocks.extend(self.parse_list(name, body, self.list_level))
                    elif name in _VERBATIM_ENVS:
                        self.flush()
                        lines = body.strip("\n").split("\n")
                        self.blocks.append(CodeBlock([ln.rstrip() for ln in lines]))
                    elif name in ("figure", "table", "tabular", "thebibliography", "tikzpicture"):
                        pass  # not representable in handwriting
                    else:
                        self.run(body)  # center, quote, abstract, theorem...: unwrap
                    i = after
                    continue
                m = re.match(r"\\(part|chapter|section|subsection|subsubsection|paragraph|subparagraph)\*?\s*(\[[^\]]*\])?\s*", text[i:])
                if m:
                    arg = _braced(text, i + m.end())
                    if arg is not None:
                        self.flush()
                        level = min(_SECTION_LEVELS[m.group(1)] + self.section_offset, 3)
                        inlines = parse_inline(arg[0])
                        if inlines:
                            self.blocks.append(Heading(level, inlines))
                        i = arg[1]
                        continue
                if text.startswith(r"\maketitle", i):
                    if self.title:
                        self.flush()
                        self.blocks.append(Heading(1, parse_inline(self.title)))
                    i += len(r"\maketitle")
                    continue
                if re.match(r"\\(hrule|rule\b)", text[i:]):
                    self.flush()
                    self.blocks.append(Rule())
                    m = re.match(r"\\hrule|\\rule(\{[^}]*\}){0,2}", text[i:])
                    i += m.end() if m else 1
                    continue
                if re.match(r"\\(newpage|clearpage|par)\b", text[i:]):
                    self.paragraph.append("\n\n")
                    i += len(re.match(r"\\[a-z]+", text[i:]).group(0))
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
            self.paragraph.append(text[i])
            i += 1
        self.flush()


def parse_latex(source: str) -> Document:
    text = strip_comments(source.replace("\r\n", "\n").replace("\r", "\n"))
    parser = _Parser()
    title = re.search(r"\\title\s*(\[[^\]]*\])?\s*\{", text)
    if title:
        arg = _braced(text, title.end() - 1)
        if arg:
            parser.title = arg[0]
    begin = re.search(r"\\begin\{document\}", text)
    if begin:
        end = re.search(r"\\end\{document\}", text)
        text = text[begin.end() : end.start() if end else len(text)]
    elif re.search(r"\\documentclass", text):
        text = ""  # a preamble without a body
    if parser.title and re.search(r"\\maketitle\b", text):
        parser.section_offset = 1
    parser.run(text)
    return Document(parser.blocks)
