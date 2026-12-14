"""Minimal markdown front end (the subset used for lecture notes).

Supported: ``#``/``##``/``###`` headings, paragraphs, ``-``/``*``/``+`` and
``1.`` lists (nested by indentation), inline math ``$...$`` and ``\\(...\\)``,
display math ``$$...$$`` and ``\\[...\\]`` (also with ``align``/``aligned``
inside: rows line up, numbered environments get numbers), pipe tables
(``| a | b |`` with a ``|---|:---:|`` row), fenced code blocks, ``---``
rules, setext headings (``===``/``---`` under a line), hard line breaks
(two trailing spaces, a trailing ``\\``, ``<br>``) and display
environments (``\\begin{align}``...) without ``$$`` around them.
``**bold**`` is written with a heavier pen, ``*italic*`` is underlined;
links are reduced to their text. An image on its own line becomes an empty
frame with its alt text as the caption (reported); images inside text and
``~~strikethrough~~`` are reported as not drawn. Inline code (`` `code` ``) is
written literally: no math or emphasis is looked for inside it.
"""

from __future__ import annotations

import re

from .displaymath import DISPLAY_ENVS, Numbering, parse_display
from .sketch import is_sketch_name
from .document import (
    Block,
    CodeBlock,
    Document,
    Figure,
    Heading,
    Inline,
    Issue,
    LineBreak,
    ListBlock,
    ListItem,
    Math,
    Note,
    Paragraph,
    Rule,
    Text,
    merge_text,
)
from .tables import is_pipe_separator, parse_pipe_table

_HEADING = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$")
_LIST_ITEM = re.compile(r"^(\s*)([-*+]|\d+[.)])\s+(.*)$")
_FENCE = re.compile(r"^\s*(```|~~~)")
_RULE = re.compile(r"^\s*([-*_])\s*(\1\s*){2,}$")

# Inline math: $...$ (no space right inside the dollars) or \( ... \).
_INLINE_MATH = re.compile(
    r"(?<!\\)\$\$(.+?)(?<!\\)\$\$"
    r"|(?<![\\$])\$(?!\s)((?:\\.|[^$\\])+?)(?<![\s\\])\$(?!\d)"
    r"|\\\((.+?)\\\)"
    r"|\\\[(.+?)\\\]"
)

# Inline code: a run of backticks up to the same run (CommonMark).
_CODE_SPAN = re.compile(r"(?<![`\\])(`+)(?!`)(.+?)(?<!`)\1(?!`)", re.DOTALL)
_PLACEHOLDER_BASE = 0xE000  # code spans are replaced by private-use characters
_PLACEHOLDER = re.compile("[-]")


def _protect_code(text: str) -> tuple[str, list[tuple[str, str]]]:
    """Replace code spans by placeholders; returns the text and ``(raw, content)`` per span."""
    spans: list[tuple[str, str]] = []

    def sub(match: re.Match) -> str:
        content = match.group(2)
        if len(content) > 2 and content[0] == content[-1] == " " and content.strip():
            content = content[1:-1]
        spans.append((match.group(0), content))
        return chr(_PLACEHOLDER_BASE + len(spans) - 1)

    return _CODE_SPAN.sub(sub, text), spans


def _restore_code(text: str, spans: list[tuple[str, str]], *, raw: bool = False) -> str:
    def sub(match: re.Match) -> str:
        i = ord(match.group(0)) - _PLACEHOLDER_BASE
        return spans[i][0 if raw else 1] if i < len(spans) else match.group(0)

    return _PLACEHOLDER.sub(sub, text) if spans else text


# Emphasis is marked with characters outside the code-span placeholders.
_BOLD_ON, _BOLD_OFF, _EM_ON, _EM_OFF = (chr(0xF0000 + k) for k in range(4))
_STYLE_MARKS = re.compile("[%s%s%s%s]" % (_BOLD_ON, _BOLD_OFF, _EM_ON, _EM_OFF))


def strip_emphasis(text: str) -> str:
    """Remove markdown inline markup from plain text (code spans stay literal)."""
    text, spans = _protect_code(text)
    return _restore_code(_STYLE_MARKS.sub("", _strip_markup(text)), spans)


def _strip_markup(text: str) -> str:
    """Links to their text, escapes resolved; emphasis replaced by style marks."""
    text = re.sub(r"!\[([^\]]*)\]\([^)]*\)", r"\1", text)  # images -> alt text
    text = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", text)  # links -> text
    text = re.sub(r"(\*\*|__)(?=\S)(.+?)(?<=\S)\1", _BOLD_ON + r"\2" + _BOLD_OFF, text)
    text = re.sub(r"(?<![\w*])\*(?=\S)([^*]+?)(?<=\S)\*(?![\w*])", _EM_ON + r"\1" + _EM_OFF, text)
    text = re.sub(r"(?<!\w)_(?=\S)([^_]+?)(?<=\S)_(?!\w)", _EM_ON + r"\1" + _EM_OFF, text)
    text = re.sub(r"~~(.+?)~~", r"\1", text)
    text = re.sub(r"\\([\\`*_{}\[\]()#+\-.!$>|~])", r"\1", text)  # backslash escapes
    return text


def _styled(text: str, spans) -> list[Inline]:
    """Text with style marks -> styled :class:`Text` items."""
    out: list[Inline] = []
    bold = em = 0
    for piece in re.split("(%s)" % _STYLE_MARKS.pattern, text):
        if piece == _BOLD_ON:
            bold += 1
        elif piece == _BOLD_OFF:
            bold = max(0, bold - 1)
        elif piece == _EM_ON:
            em += 1
        elif piece == _EM_OFF:
            em = max(0, em - 1)
        elif piece:
            style = ("b" if bold else "") + ("i" if em else "")
            out.append(Text(_restore_code(piece, spans), style))
    return out


# A hard line break (two trailing spaces, a trailing backslash, <br>).
_BR = chr(0xF0010)
_IMAGE = re.compile(r"!\[([^\]]*)\]\(([^)]*)\)")


def _line_breaks(items: list[Inline]) -> list[Inline]:
    out: list[Inline] = []
    for item in items:
        if isinstance(item, Text) and _BR in item.text:
            parts = item.text.split(_BR)
            for k, piece in enumerate(parts):
                if k:
                    out.append(LineBreak())
                    piece = piece.lstrip(" ")
                if k < len(parts) - 1:
                    piece = piece.rstrip(" ")
                if piece:
                    out.append(Text(piece, item.style))
        elif isinstance(item, Math) and _BR in item.latex:
            out.append(Math(item.latex.replace(_BR, " ")))
        else:
            out.append(item)
    while out and isinstance(out[-1], LineBreak):
        out.pop()
    return out


def inline_issues(text: str) -> list[Issue]:
    """What markdown inline text holds that is not drawn (images, strikethrough)."""
    text, _ = _protect_code(text)
    issues = [Issue("placeholder" if m.start() == 0 and m.end() == len(text.strip()) else "lost", m.group(0),
                    "image not drawn; its alt text is written") for m in _IMAGE.finditer(text.strip())]
    issues += [Issue("lost", m.group(0), "strikethrough is not drawn") for m in re.finditer(r"~~(.+?)~~", text)]
    return issues


def parse_inline(text: str) -> list[Inline]:
    """Split a run of markdown text into plain text and inline math."""
    text = re.sub(r"\s*<!--.*?-->", "", text, flags=re.DOTALL).strip(" ")  # HTML comments
    text = re.sub(r"<br\s*/?>", _BR, text, flags=re.IGNORECASE)
    text, spans = _protect_code(text)
    out: list[Inline] = []
    pos = 0
    for match in _INLINE_MATH.finditer(text):
        if match.start() > pos:
            out.extend(_styled(_strip_markup(text[pos : match.start()]), spans))
        latex = next(g for g in match.groups() if g is not None).strip()
        if latex:
            out.append(Math(_restore_code(latex, spans, raw=True)))
        pos = match.end()
    if pos < len(text):
        out.extend(_styled(_strip_markup(text[pos:]), spans))
    return _line_breaks(merge_text(out))


def _display_blocks(body: str, numbering: Numbering) -> list[Block]:
    """Display math, also when it is one ``align``/``equation``... environment."""
    m = re.fullmatch(r"\s*\\begin\{([A-Za-z]+\*?)\}(.*)\\end\{\1\}\s*", body, re.DOTALL)
    if m and m.group(1).rstrip("*") in DISPLAY_ENVS:
        return parse_display(m.group(2), m.group(1), numbering)
    return parse_display(body, None, numbering)


def parse_markdown(source: str) -> Document:
    lines = source.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    blocks: list[Block] = []
    paragraph: list[str] = []
    current_list: ListBlock | None = None
    item_text: list[str] | None = None  # lines of the list item being read
    numbering = Numbering()

    def flush_paragraph() -> None:
        if paragraph:
            text = " ".join(paragraph)
            image = _IMAGE.fullmatch(text.strip())
            if image:  # a picture on its own: sketch if *.sketch.json, else an empty frame
                caption = parse_inline(image.group(1))
                target = image.group(2).split()[0] if image.group(2).split() else ""
                blocks.append(Figure(caption or None, target))
                if not is_sketch_name(target):
                    blocks.extend(Note(issue) for issue in inline_issues(text))
            else:
                inlines = parse_inline(text)
                if inlines:
                    blocks.append(Paragraph(inlines))
                blocks.extend(Note(issue) for issue in inline_issues(text))
            paragraph.clear()

    def flush_item() -> None:
        nonlocal item_text
        if current_list is not None and item_text is not None:
            text = " ".join(item_text)
            current_list.items[-1].inlines = parse_inline(text)
            blocks.extend(Note(issue) for issue in inline_issues(text))
        item_text = None

    def end_list() -> None:
        nonlocal current_list
        flush_item()
        if current_list is not None:
            current_list.items = [it for it in current_list.items if it.inlines]
            if current_list.items:
                blocks.append(current_list)
        current_list = None

    def end_all() -> None:
        flush_paragraph()
        end_list()

    i = 0
    n = len(lines)
    while i < n:
        line = lines[i]
        stripped = line.strip()

        fence = _FENCE.match(line)
        if fence:
            end_all()
            marker = fence.group(1)
            code: list[str] = []
            i += 1
            while i < n and not lines[i].strip().startswith(marker):
                code.append(lines[i].rstrip())
                i += 1
            i += 1  # closing fence (or end of file)
            blocks.append(CodeBlock(code))
            continue

        opener = "$$" if stripped.startswith("$$") else (r"\[" if stripped.startswith(r"\[") else None)
        if opener:
            closer = "$$" if opener == "$$" else r"\]"
            rest = stripped[len(opener) :]
            body: list[str] = []
            if closer in rest:
                body.append(rest[: rest.index(closer)])
                trailing = rest[rest.index(closer) + len(closer) :].strip()
            else:
                body.append(rest)
                trailing = ""
                i += 1
                while i < n:
                    if closer in lines[i]:
                        cut = lines[i].index(closer)
                        body.append(lines[i][:cut])
                        trailing = lines[i][cut + len(closer) :].strip()
                        break
                    body.append(lines[i])
                    i += 1
            end_all()
            blocks.extend(_display_blocks("\n".join(body), numbering))
            if trailing:
                paragraph.append(trailing)
            i += 1
            continue

        if not stripped:
            flush_paragraph()
            # A blank line ends a list unless the list goes on after it.
            if current_list is not None:
                j = i + 1
                while j < n and not lines[j].strip():
                    j += 1
                if j >= n or not _LIST_ITEM.match(lines[j]):
                    end_list()
                else:
                    flush_item()
            i += 1
            continue

        if "|" in stripped and i + 1 < n and is_pipe_separator(lines[i + 1]) and "|" in lines[i + 1]:
            end_all()
            table_lines = [line, lines[i + 1]]
            i += 2
            while i < n and "|" in lines[i] and lines[i].strip():
                table_lines.append(lines[i])
                i += 1
            table_issues: list[Issue] = []
            blocks.append(parse_pipe_table(table_lines, parse_inline, table_issues))
            blocks.extend(Note(issue) for issue in table_issues)
            continue

        setext = re.fullmatch(r"(=+|-+)", stripped)
        if setext and paragraph and current_list is None:
            # Setext heading: the paragraph lines above a === or --- underline.
            inlines = parse_inline(" ".join(paragraph))
            paragraph.clear()
            if inlines:
                blocks.append(Heading(1 if stripped[0] == "=" else 2, inlines))
            i += 1
            continue

        env = re.match(r"\\begin\{([A-Za-z]+)(\*?)\}", stripped)
        if env and env.group(1) in DISPLAY_ENVS:
            # A display environment written without $$ around it.
            end_all()
            closer = "\\end{%s%s}" % (env.group(1), env.group(2))
            body = [line]
            while closer not in lines[i] and i + 1 < n:
                i += 1
                body.append(lines[i])
            text = "\n".join(body)
            cut = text.find(closer)
            trailing = text[cut + len(closer) :].strip() if cut >= 0 else ""
            blocks.extend(_display_blocks(text[: cut + len(closer)] if cut >= 0 else text, numbering))
            if trailing:
                paragraph.append(trailing)
            i += 1
            continue

        heading = _HEADING.match(stripped)
        if heading:
            end_all()
            level = min(len(heading.group(1)), 3)
            inlines = parse_inline(heading.group(2))
            if inlines:
                blocks.append(Heading(level, inlines))
            i += 1
            continue

        if _RULE.match(line) and not paragraph:
            end_all()
            blocks.append(Rule())
            i += 1
            continue

        # A hard line break at the end of this line (not at the end of the block).
        hard = _BR if (line.endswith("  ") or re.search(r"(?<!\\)\\$", stripped)) and i + 1 < n \
            and lines[i + 1].strip() else ""
        if hard and stripped.endswith("\\"):
            stripped = stripped[:-1].rstrip()
        item = _LIST_ITEM.match(line)
        if item:
            flush_paragraph()
            flush_item()
            indent = len(item.group(1).replace("\t", "    "))
            marker = item.group(2)
            if current_list is not None and indent < 2 and current_list.items:
                # A top-level switch between bullets and numbers starts a new list.
                last = next((it for it in reversed(current_list.items) if it.level == 0), None)
                if last is not None and (last.marker == "-") != (marker in "-*+"):
                    end_list()
            if current_list is None:
                current_list = ListBlock()
            current_list.items.append(
                ListItem([], marker="-" if marker in "-*+" else marker, level=min(indent // 2, 3))
            )
            item_text = [item.group(3).rstrip("\\").strip() + hard if hard else item.group(3)]
            i += 1
            continue

        if current_list is not None and item_text is not None:
            item_text.append(stripped + hard)  # continuation line of the list item
            i += 1
            continue

        if stripped.startswith(">"):
            stripped = stripped.lstrip("> ").strip()
        paragraph.append(stripped + hard)
        i += 1

    end_all()
    return Document(blocks)
