"""Storage for personal cursive text styles under ``$DEEPCURSIVE_DATA/styles/<name>/``.

Coexists with symbol-bank style packs (``bank.npz`` + ``meta.json``) in the same
style directory. A text style stores:
- ``text_style.json``: metadata (name, sources, primary ref index, checkpoint path if fine-tuned)
- ``ref_lines.jsonl``: selected reference lines (strokes + optional transcription)
- ``ref_primary.npy``: Scrawler-ready ``(N, 3)`` delta array of the primary reference line
- ``diacritics.json``: optional writer-mined Croatian diacritic strokes (caron/acute/bar)
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..ink import Stroke
from ..paths import data_dir
from ..symbols import style_dir
from .dataset import load_dataset, select_reference_lines
from .strokes import DEFAULT_STEP, TextLine, extract_diacritic_marks, strokes_to_deltas

TEXT_STYLE_VERSION = 1
_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")
_RESERVED = frozenset({"generic", "generic-excerpt"})


class TextStyleError(RuntimeError):
    """A text style cannot be created, saved, or loaded."""


def validate_style_name(name: str) -> str:
    if not name or name in _RESERVED or not _NAME_RE.match(name):
        raise TextStyleError(
            f"invalid style name {name!r} (use letters, digits, '_', '-', '.'; cannot be 'generic')"
        )
    return name


@dataclass
class TextStyle:
    """Loaded text style: reference lines, primary reference deltas, optional diacritics and checkpoint."""

    name: str
    ref_lines: list[TextLine]
    primary_index: int = 0
    path: Path | None = None
    checkpoint: Path | None = None
    diacritic_marks: dict[str, list[Stroke]] = field(default_factory=dict)
    sources: list[str] = field(default_factory=list)
    step: float = DEFAULT_STEP

    @property
    def primary_line(self) -> TextLine:
        if not self.ref_lines:
            raise TextStyleError(f"text style {self.name!r} has no reference lines")
        idx = min(max(self.primary_index, 0), len(self.ref_lines) - 1)
        return self.ref_lines[idx]

    def primary_deltas(self) -> np.ndarray:
        return strokes_to_deltas(self.primary_line.strokes, step=self.step, height_norm=True)


def _write_ref_lines_jsonl(path: Path, lines: Sequence[TextLine]) -> None:
    with path.open("w", encoding="utf-8") as fh:
        for ln in lines:
            rec = {
                "id": ln.id,
                "text": ln.text,
                "source": ln.source,
                "page": ln.page,
                "writer_id": ln.writer_id,
                "bbox": list(ln.computed_bbox()),
                "strokes": [np.round(np.asarray(s, dtype=np.float32), 3).tolist() for s in ln.strokes],
            }
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")


def _read_ref_lines_jsonl(path: Path) -> list[TextLine]:
    out: list[TextLine] = []
    with path.open(encoding="utf-8") as fh:
        for raw in fh:
            raw = raw.strip()
            if not raw:
                continue
            obj = json.loads(raw)
            strokes = [np.asarray(s, dtype=np.float32)[:, :2] for s in obj.get("strokes", []) if s]
            if not strokes:
                continue
            raw_box = obj.get("bbox")
            box = tuple(float(v) for v in raw_box[:4]) if raw_box and len(raw_box) >= 4 else None
            out.append(
                TextLine(
                    strokes=strokes,
                    text=str(obj.get("text", "")),
                    id=str(obj.get("id", "")),
                    source=str(obj.get("source", "")),
                    page=int(obj.get("page", 0)),
                    writer_id=str(obj.get("writer_id", "")),
                    bbox=box,
                )
            )
    return out


def save_text_style(
    name: str,
    ref_lines: Sequence[TextLine],
    *,
    diacritic_marks: Mapping[str, Sequence[Stroke]] | None = None,
    checkpoint: Path | str | None = None,
    sources: Sequence[str] = (),
    primary_index: int = 0,
    step: float = DEFAULT_STEP,
    overwrite: bool = False,
) -> TextStyle:
    """Persist a text style under ``$DEEPCURSIVE_DATA/styles/<name>/``."""
    validate_style_name(name)
    valid_refs = [ln for ln in ref_lines if ln.strokes]
    if not valid_refs:
        raise TextStyleError("at least one non-empty reference line is required")

    target = style_dir(name)
    meta_path = target / "text_style.json"
    if meta_path.exists() and not overwrite:
        raise TextStyleError(f"text style '{name}' already exists at {target} (pass --force to replace)")

    target.mkdir(parents=True, exist_ok=True)
    refs_path = target / "ref_lines.jsonl"
    _write_ref_lines_jsonl(refs_path, valid_refs)

    p_idx = min(max(primary_index, 0), len(valid_refs) - 1)
    primary_deltas = strokes_to_deltas(valid_refs[p_idx].strokes, step=step, height_norm=True)
    np.save(target / "ref_primary.npy", primary_deltas)

    marks_dict: dict[str, list[Stroke]] = {}
    if diacritic_marks:
        for k, v in diacritic_marks.items():
            marks_dict[k] = [np.asarray(s, dtype=np.float32)[:, :2] for s in v if len(s) > 0]
        serial = {k: [np.round(s, 4).tolist() for s in v] for k, v in marks_dict.items()}
        (target / "diacritics.json").write_text(
            json.dumps(serial, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    ckpt_rel: str | None = None
    ckpt_path: Path | None = None
    if checkpoint is not None:
        ckpt_path = Path(checkpoint)
        try:
            ckpt_rel = str(ckpt_path.relative_to(target))
        except ValueError:
            ckpt_rel = str(ckpt_path)

    src_list = list(dict.fromkeys(list(sources) + [ln.source for ln in valid_refs if ln.source]))
    meta = {
        "version": TEXT_STYLE_VERSION,
        "name": name,
        "kind": "text",
        "num_refs": len(valid_refs),
        "primary_index": p_idx,
        "primary_id": valid_refs[p_idx].id,
        "primary_text": valid_refs[p_idx].text,
        "primary_points": int(len(primary_deltas)),
        "step": step,
        "sources": src_list,
        "checkpoint": ckpt_rel,
        "diacritic_counts": {k: len(v) for k, v in marks_dict.items()},
    }
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    return TextStyle(
        name=name,
        ref_lines=list(valid_refs),
        primary_index=p_idx,
        path=target,
        checkpoint=ckpt_path,
        diacritic_marks=marks_dict,
        sources=src_list,
        step=step,
    )


def load_text_style(name_or_path: str | Path) -> TextStyle:
    """Load a saved text style by name (under ``$DEEPCURSIVE_DATA/styles/``) or directory path."""
    p = Path(name_or_path)
    if p.is_dir() and (p / "text_style.json").is_file():
        target = p
    else:
        target = style_dir(str(name_or_path))
    meta_path = target / "text_style.json"
    if not meta_path.is_file():
        raise TextStyleError(f"text style {str(name_or_path)!r} not found (expected {meta_path})")

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    refs_path = target / "ref_lines.jsonl"
    if not refs_path.is_file():
        raise TextStyleError(f"text style {str(name_or_path)!r} is missing {refs_path.name}")
    ref_lines = _read_ref_lines_jsonl(refs_path)
    if not ref_lines:
        raise TextStyleError(f"text style {str(name_or_path)!r} contains no valid reference lines")

    marks: dict[str, list[Stroke]] = {}
    marks_path = target / "diacritics.json"
    if marks_path.is_file():
        raw_marks = json.loads(marks_path.read_text(encoding="utf-8"))
        for k, items in raw_marks.items():
            marks[k] = [np.asarray(s, dtype=np.float32)[:, :2] for s in items if s]

    ckpt: Path | None = None
    if meta.get("checkpoint"):
        c = Path(meta["checkpoint"])
        ckpt = c if c.is_absolute() else (target / c)

    return TextStyle(
        name=str(meta.get("name", target.name)),
        ref_lines=ref_lines,
        primary_index=int(meta.get("primary_index", 0)),
        path=target,
        checkpoint=ckpt,
        diacritic_marks=marks,
        sources=list(meta.get("sources", [])),
        step=float(meta.get("step", DEFAULT_STEP)),
    )


def list_text_styles() -> list[TextStyle]:
    """List all installed text styles under ``$DEEPCURSIVE_DATA/styles/``."""
    root = data_dir() / "styles"
    if not root.is_dir():
        return []
    found: list[TextStyle] = []
    for entry in sorted(root.iterdir()):
        if entry.is_dir() and (entry / "text_style.json").is_file():
            try:
                found.append(load_text_style(entry))
            except (TextStyleError, OSError, ValueError):
                continue
    return found


def add_style_from_file(
    inputs: Path | str | Sequence[Path | str],
    name: str,
    *,
    transcriptions: Mapping[str, str] | Path | str | Sequence[Path | str] | None = None,
    max_refs: int = 5,
    overwrite: bool = False,
) -> tuple[TextStyle, int]:
    """Extract/load lines from one or more input files, select reference lines,
    mine any diacritic marks, and save the text style under ``styles/<name>/``.

    Returns ``(style, total_lines_found)``.
    """
    validate_style_name(name)
    all_lines = load_dataset(inputs, transcriptions=transcriptions, writer_id=name)
    if not all_lines:
        raise TextStyleError("no handwritten lines could be extracted from input")
    refs = select_reference_lines(all_lines, max_refs=max_refs)
    if not refs:
        raise TextStyleError("no suitable reference lines found")
    marks = extract_diacritic_marks(all_lines)
    non_empty_marks = {k: v for k, v in marks.items() if v}
    src_paths = [str(inputs)] if isinstance(inputs, (str, Path)) else [str(p) for p in inputs]
    style = save_text_style(
        name=name,
        ref_lines=refs,
        diacritic_marks=non_empty_marks or None,
        sources=[Path(s).name for s in src_paths],
        overwrite=overwrite,
    )
    return style, len(all_lines)
