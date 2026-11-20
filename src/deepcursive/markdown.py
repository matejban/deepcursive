"""Minimal markdown front end (the subset used for lecture notes).

Supported: ``#``/``##``/``###`` headings, paragraphs, ``-``/``*``/``+`` and
``1.`` lists (nested by indentation), inline math ``$...$`` and ``\\(...\\)``,
display math ``$$...$$`` and ``\\[...\\]``, fenced code blocks, ``---`` rules.
Emphasis markers (``**bold**``, ``*italic*``) are stripped and links are
reduced to their text: handwriting has no bold. Inline code (`` `code` ``)
is written literally: no math or emphasis is looked for inside it.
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


def strip_emphasis(text: str) -> str:
    """Remove markdown inline markup from plain text (code spans stay literal)."""
    text, spans = _protect_code(text)
    return _restore_code(_strip_markup(text), spans)


def _strip_markup(text: str) -> str:
    text = re.sub(r"!\[([^\]]*)\]\([^)]*\)", r"\1", text)  # images -> alt text
    text = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", text)  # links -> text
    text = re.sub(r"(\*\*|__)(?=\S)(.+?)(?<=\S)\1", r"\2", text)
    text = re.sub(r"(?<![\w*])\*(?=\S)([^*]+?)(?<=\S)\*(?![\w*])", r"\1", text)
    text = re.sub(r"(?<!\w)_(?=\S)([^_]+?)(?<=\S)_(?!\w)", r"\1", text)
    text = re.sub(r"~~(.+?)~~", r"\1", text)
    text = re.sub(r"\\([\\`*_{}\[\]()#+\-.!$>|~])", r"\1", text)  # backslash escapes
    return text


def parse_inline(text: str) -> list[Inline]:
    """Split a run of markdown text into plain text and inline math."""
    text, spans = _protect_code(text)
    out: list[Inline] = []
    pos = 0
    for match in _INLINE_MATH.finditer(text):
        if match.start() > pos:
            out.append(Text(_restore_code(_strip_markup(text[pos : match.start()]), spans)))
        latex = next(g for g in match.groups() if g is not None).strip()
        if latex:
            out.append(Math(_restore_code(latex, spans, raw=True)))
        pos = match.end()
    if pos < len(text):
        out.append(Text(_restore_code(_strip_markup(text[pos:]), spans)))
    return merge_text(out)


def parse_markdown(source: str) -> Document:
    lines = source.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    blocks: list[Block] = []
    paragraph: list[str] = []
    current_list: ListBlock | None = None
    item_text: list[str] | None = None  # lines of the list item being read

    def flush_paragraph() -> None:
        if paragraph:
            inlines = parse_inline(" ".join(paragraph))
            if inlines:
                blocks.append(Paragraph(inlines))
            paragraph.clear()

    def flush_item() -> None:
        nonlocal item_text
        if current_list is not None and item_text is not None:
            current_list.items[-1].inlines = parse_inline(" ".join(item_text))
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
            for formula in split_display("\n".join(body)):
                blocks.append(DisplayMath(formula))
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
            item_text = [item.group(3)]
            i += 1
            continue

        if current_list is not None and item_text is not None:
            item_text.append(stripped)  # continuation line of the list item
            i += 1
            continue

        if stripped.startswith(">"):
            stripped = stripped.lstrip("> ").strip()
        paragraph.append(stripped)
        i += 1

    end_all()
    return Document(blocks)
