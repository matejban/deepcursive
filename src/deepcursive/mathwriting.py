"""Reader for the Google MathWriting dataset (InkML files + LaTeX labels).

Dataset: https://github.com/google-research/google-research/tree/master/mathwriting
License of the data: CC BY-NC-SA 4.0. Nothing derived from it may be shipped
under the code license; see the project notes.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from xml.etree import ElementTree

import numpy as np

from .ink import Ink
from .paths import mathwriting_dir

_NS = "{http://www.w3.org/2003/InkML}"

SPLITS = ("train", "valid", "test", "symbols", "synthetic")


def parse_inkml(text: str | bytes) -> Ink:
    """Parse the content of one MathWriting InkML file.

    Timestamps are dropped: nothing downstream uses them. Traces with no
    parsable points are skipped.
    """
    root = ElementTree.fromstring(text)
    strokes: list[np.ndarray] = []
    annotations: dict[str, str] = {}
    for element in root:
        tag = element.tag.removeprefix(_NS)
        if tag == "annotation":
            key = element.attrib.get("type")
            if key is not None:
                annotations[key] = element.text or ""
        elif tag == "trace":
            points = []
            for point in (element.text or "").split(","):
                fields = point.split()
                if len(fields) >= 2:
                    points.append((float(fields[0]), float(fields[1])))
            if points:
                strokes.append(np.asarray(points, dtype=np.float32))
    return Ink(strokes=strokes, annotations=annotations)


def read_inkml(path: str | Path) -> Ink:
    return parse_inkml(Path(path).read_bytes())


def label_of(ink: Ink) -> str:
    """Normalized LaTeX label if present, else the raw label."""
    return ink.annotations.get("normalizedLabel") or ink.annotations.get("label", "")


def split_dir(split: str, root: Path | None = None) -> Path:
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}, expected one of {SPLITS}")
    return (root or mathwriting_dir()) / split


def list_split(split: str, root: Path | None = None) -> list[Path]:
    """All InkML files of a split, sorted by name so the order is stable."""
    return sorted(split_dir(split, root).glob("*.inkml"))


def iter_split(split: str, root: Path | None = None) -> Iterator[tuple[str, Ink]]:
    """Yield ``(sample_id, ink)`` for every file of a split."""
    for path in list_split(split, root):
        yield path.stem, read_inkml(path)


@dataclass(frozen=True)
class SymbolRef:
    """One entry of ``symbols.jsonl``: an isolated symbol cut from an ink."""

    source_sample_id: str
    stroke_indices: tuple[int, ...]
    label: str


def read_symbol_refs(root: Path | None = None) -> list[SymbolRef]:
    path = (root or mathwriting_dir()) / "symbols.jsonl"
    refs = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            refs.append(
                SymbolRef(
                    source_sample_id=row["sourceSampleId"],
                    stroke_indices=tuple(row["strokeIndices"]),
                    label=row["label"],
                )
            )
    return refs


def is_available(root: Path | None = None) -> bool:
    root = root or mathwriting_dir()
    return (root / "train").is_dir() and (root / "symbols").is_dir()
