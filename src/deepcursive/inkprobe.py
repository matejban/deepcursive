"""Passive provenance tags on strokes, for evaluating ink taken from the page.

Whole-document evaluation (``scripts/eval.py``, Groups 2 and 3) needs to know
which strokes on a rendered page belong to which formula and which text word,
*after* layout has shifted, scaled, sheared and wobbled them. Threading that
bookkeeping through every layout path would touch dozens of call sites, so
strokes are tagged instead:

* while a :func:`probing` context is active, :class:`~deepcursive.layout.InkSetter`
  wraps the strokes of every formula and word it sets as :class:`TaggedStroke`
  (a zero-copy ``numpy`` view subclass carrying an integer tag);
* numpy arithmetic (``s + off``, ``s * k``, ``astype``, ``copy``) keeps the
  subclass and the tag; the few layout steps that rebuild arrays with
  ``np.stack`` call :func:`carry` to copy the tag over;
* after rendering, :func:`page_items` groups the strokes of each page by tag.

Outside :func:`probing` every function here is a no-op that returns its input
unchanged, so normal rendering is unaffected (values and bytes are identical
either way, because a view shares the data of the original array).
"""

from __future__ import annotations

import contextlib
import contextvars
import dataclasses
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field

import numpy as np


class TaggedStroke(np.ndarray):
    """A stroke array that remembers which formula or word it came from."""

    ink_tag: int | None

    def __array_finalize__(self, obj: object) -> None:
        self.ink_tag = getattr(obj, "ink_tag", None)


@dataclass(frozen=True)
class ProbeItem:
    """One tagged unit of ink: a formula (``latex``) or a text word (``text``)."""

    tag: int
    kind: str  # "formula" | "word"
    source: str
    raw: bool = False  # formula written out as source text (engine refused it)


@dataclass
class InkProbe:
    """Registry of tags created during one render."""

    items: dict[int, ProbeItem] = field(default_factory=dict)

    def new(self, kind: str, source: str, *, raw: bool = False) -> int:
        tag = len(self.items) + 1
        self.items[tag] = ProbeItem(tag, kind, source, raw)
        return tag


_ACTIVE: contextvars.ContextVar[InkProbe | None] = contextvars.ContextVar("deepcursive_ink_probe", default=None)


@contextlib.contextmanager
def probing() -> Iterator[InkProbe]:
    """Tag formula and word strokes set inside this block; yields the registry."""
    probe = InkProbe()
    token = _ACTIVE.set(probe)
    try:
        yield probe
    finally:
        _ACTIVE.reset(token)


def active() -> InkProbe | None:
    return _ACTIVE.get()


_JOINED: contextvars.ContextVar[int | None] = contextvars.ContextVar("deepcursive_ink_joined", default=None)


def new_group(kind: str, source: str) -> int | None:
    """Register one tag for several pieces of ink (e.g. all cells of an ``align`` row).

    Returns ``None`` outside :func:`probing`.
    """
    probe = _ACTIVE.get()
    return None if probe is None else probe.new(kind, source)


@contextlib.contextmanager
def joined(tag: int | None) -> Iterator[None]:
    """Formula strokes set inside this block share ``tag`` instead of getting their own tag."""
    token = _JOINED.set(tag)
    try:
        yield
    finally:
        _JOINED.reset(token)


def _tagged(stroke: np.ndarray, tag: int) -> np.ndarray:
    view = np.asarray(stroke).view(TaggedStroke)
    view.ink_tag = tag
    return view


def tag_strokes(strokes: list, kind: str, source: str, *, raw: bool = False) -> list:
    """Tag ``strokes`` (all of them, one new tag) when probing; else return them as they are."""
    probe = _ACTIVE.get()
    if probe is None or not strokes:
        return strokes
    joined_tag = _JOINED.get()
    if joined_tag is not None and kind == "formula" and joined_tag in probe.items:
        tag = joined_tag
        if raw and not probe.items[tag].raw:
            probe.items[tag] = dataclasses.replace(probe.items[tag], raw=True)
    else:
        tag = probe.new(kind, source, raw=raw)
    return [_tagged(s, tag) for s in strokes]


def carry(new: np.ndarray, old: object) -> np.ndarray:
    """Give ``new`` (rebuilt from ``old``) the tag of ``old``, if it has one."""
    tag = getattr(old, "ink_tag", None)
    if tag is None:
        return new
    return _tagged(new, tag)


def tag_of(stroke: object) -> int | None:
    return getattr(stroke, "ink_tag", None)


@dataclass(frozen=True)
class PageInk:
    """Ink of one tagged unit as it appears on one page (page-space strokes, in pt)."""

    page: int
    item: ProbeItem
    strokes: tuple[np.ndarray, ...]
    order: int  # index of its first stroke on the page (reading order of placement)


def page_items(pages: Sequence[Sequence[np.ndarray]], probe: InkProbe) -> list[PageInk]:
    """Group each page's strokes by tag (in order of first appearance)."""
    out: list[PageInk] = []
    for p_idx, strokes in enumerate(pages):
        groups: dict[int, list[np.ndarray]] = {}
        first: dict[int, int] = {}
        for i, s in enumerate(strokes):
            tag = tag_of(s)
            if tag is None or tag not in probe.items:
                continue
            groups.setdefault(tag, []).append(np.asarray(s, dtype=np.float32))
            first.setdefault(tag, i)
        for tag in sorted(groups, key=lambda t: first[t]):
            out.append(PageInk(p_idx, probe.items[tag], tuple(groups[tag]), first[tag]))
    return out


def text_runs(pages: Sequence[Sequence[np.ndarray]], probe: InkProbe) -> list[tuple[int, str, list[np.ndarray]]]:
    """Maximal runs of consecutive text words on each page, broken by formulas.

    Strokes are visited in page order (the order lines were placed, left to
    right within a line). A run ends at a formula stroke, at a word whose ink
    starts left of the previous word's start (a new line), or at a vertical
    jump of more than one line height. Untagged strokes (underlines, rules,
    list bullets) are skipped. Returns ``(page, text, strokes)`` per run.
    """
    runs: list[tuple[int, str, list[np.ndarray]]] = []
    for p_idx, strokes in enumerate(pages):
        words: list[tuple[int, list[np.ndarray]]] = []  # (tag, strokes) in first-appearance order
        index: dict[int, int] = {}
        sequence: list[int | None] = []  # per stroke: word tag, or None for a formula break
        for s in strokes:
            tag = tag_of(s)
            if tag is None or tag not in probe.items:
                continue
            item = probe.items[tag]
            if item.kind != "word":
                sequence.append(None)
                continue
            if tag not in index:
                index[tag] = len(words)
                words.append((tag, []))
                sequence.append(tag)
            words[index[tag]][1].append(np.asarray(s, dtype=np.float32))

        current: list[tuple[int, list[np.ndarray]]] = []

        def flush() -> None:
            if current:
                text = " ".join(probe.items[t].source for t, _ in current)
                ink = [s for _, ss in current for s in ss]
                runs.append((p_idx, text, ink))
            current.clear()

        prev_box: tuple[float, float, float, float] | None = None
        for entry in sequence:
            if entry is None:
                flush()
                prev_box = None
                continue
            ink = words[index[entry]][1]
            pts = np.concatenate(ink, axis=0)
            box = (float(pts[:, 0].min()), float(pts[:, 1].min()), float(pts[:, 0].max()), float(pts[:, 1].max()))
            if prev_box is not None:
                height = max(prev_box[3] - prev_box[1], box[3] - box[1], 1.0)
                new_line = box[0] < prev_box[0] or abs(0.5 * (box[1] + box[3]) - 0.5 * (prev_box[1] + prev_box[3])) > height
                if new_line:
                    flush()
            current.append((entry, ink))
            prev_box = box
        flush()
    return runs
