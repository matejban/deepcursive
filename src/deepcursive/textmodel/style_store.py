"""Storage for personal cursive text styles under ``$DEEPCURSIVE_DATA/styles/<name>/``.

Coexists with symbol-bank style packs (``bank.npz`` + ``meta.json``) in the same
style directory. A text style stores:
- ``lines.jsonl``: every line cut by ``deepcursive style add`` (the shared line format, below)
- ``text_style.json``: metadata (name, sources, primary ref index, checkpoint path if fine-tuned)
- ``ref_lines.jsonl``: the selected reference lines, same record format as ``lines.jsonl``
- ``ref_primary.npy``: Scrawler-ready ``(N, 3)`` delta array of the primary reference line
- ``diacritics.json``: optional writer-mined Croatian diacritic strokes (caron/acute/bar)

``lines.jsonl`` is shared with the symbol-bank/ink-import side of ``deepcursive style add``
(``deepcursive.lines.Line.to_record``): one JSON object per line with ``id`` (``<source stem>:pPP-NNN``),
``source``, ``format``, ``page``, ``index`` (1-based on the page), ``unit``, ``bbox``
``[x0, y0, x1, y1]``, ``strokes`` (lists of ``[x, y]`` points, y down) and optional
``annotations``; this module adds the optional top-level ``text`` (transcription).
"""

from __future__ import annotations

import json
import os
import re
import shutil
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..ink import Stroke
from ..paths import data_dir
from ..symbols import style_dir
from .dataset import DEFAULT_LINE_JUMP_PT, load_dataset, select_reference_lines
from .strokes import DEFAULT_STEP, TextLine, extract_diacritic_marks, strokes_to_deltas

TEXT_STYLE_VERSION = 1
_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")
_RESERVED = frozenset({"generic", "generic-excerpt"})


class TextStyleError(RuntimeError):
    """A text style cannot be created, saved, or loaded."""


def validate_style_name(name: str) -> str:
    if name in _RESERVED:
        raise TextStyleError(f"style name {name!r} is reserved")
    if not name or not _NAME_RE.match(name):
        raise TextStyleError(
            f"invalid style name {name!r} (use letters, digits, '_', '-', '.')"
        )
    return name


def check_style_overwrite(name: str, *, overwrite: bool = False) -> Path:
    """Validate ``name`` and raise :class:`TextStyleError` if the style exists without ``overwrite``."""
    validate_style_name(name)
    target = style_dir(name)
    meta_path = target / "text_style.json"
    if meta_path.exists() and not overwrite:
        raise TextStyleError(f"text style '{name}' already exists at {target} (pass --force to replace)")
    return target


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

    def __str__(self) -> str:
        marks_count = sum(len(v) for v in self.diacritic_marks.values())
        return (
            f"text style '{self.name}': {len(self.ref_lines)} reference line"
            f"{'s' if len(self.ref_lines) != 1 else ''}, {marks_count} diacritic mark"
            f"{'s' if marks_count != 1 else ''}"
        )

    @property
    def primary_line(self) -> TextLine:
        if not self.ref_lines:
            raise TextStyleError(f"text style {self.name!r} has no reference lines")
        idx = min(max(self.primary_index, 0), len(self.ref_lines) - 1)
        return self.ref_lines[idx]

    def primary_deltas(self) -> np.ndarray:
        return strokes_to_deltas(self.primary_line.strokes, step=self.step, height_norm=True)


_INDEX_RE = re.compile(r"-(\d+)$")


def line_to_record(ln: TextLine, *, precision: int = 2) -> dict[str, object]:
    """Serialise a line in the shared ``lines.jsonl`` record format (plus optional ``text``)."""
    index = ln.extra.get("index")
    if not isinstance(index, int):
        m = _INDEX_RE.search(ln.id)
        index = int(m.group(1)) if m else 1
    rec: dict[str, object] = {
        "id": ln.id,
        "source": ln.source,
        "format": str(ln.extra.get("format", "")),
        "page": ln.page,
        "index": index,
        "unit": str(ln.extra.get("unit", "pt")),
        "bbox": [round(float(v), precision) for v in ln.computed_bbox()],
        "strokes": [np.round(np.asarray(s, dtype=np.float64), precision).tolist() for s in ln.strokes],
    }
    if ln.text:
        rec["text"] = ln.text
    annotations = ln.extra.get("annotations")
    if isinstance(annotations, dict) and annotations:
        rec["annotations"] = dict(annotations)
    return rec


def write_lines_jsonl(path: Path, lines: Sequence[TextLine], *, append: bool = False, precision: int = 2) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a" if append else "w", encoding="utf-8") as fh:
        for ln in lines:
            fh.write(json.dumps(line_to_record(ln, precision=precision), ensure_ascii=False) + "\n")


def read_lines_jsonl(path: Path, *, writer_id: str = "") -> list[TextLine]:
    """Read shared-format line records (also tolerates the older ``ref_lines.jsonl`` rows)."""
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
            annotations = obj.get("annotations") if isinstance(obj.get("annotations"), dict) else {}
            extra: dict[str, object] = {"format": str(obj.get("format", "")), "unit": str(obj.get("unit", "pt"))}
            if "index" in obj:
                extra["index"] = int(obj["index"])
            if annotations:
                extra["annotations"] = dict(annotations)
            out.append(
                TextLine(
                    strokes=strokes,
                    text=str(obj.get("text", annotations.get("text", ""))),
                    id=str(obj.get("id", "")),
                    source=str(obj.get("source", "")),
                    page=int(obj.get("page", 0)),
                    writer_id=str(obj.get("writer_id", writer_id)),
                    bbox=box,
                    extra=extra,
                )
            )
    return out


def _write_ref_lines_jsonl(path: Path, lines: Sequence[TextLine]) -> None:
    write_lines_jsonl(path, lines, precision=3)


def _read_ref_lines_jsonl(path: Path) -> list[TextLine]:
    return read_lines_jsonl(path)


# Optional files a style may contain; removed on replacement when the new style lacks them.
_OPTIONAL_STYLE_FILES = ("diacritics.json", "text_ckpt.pt")


def save_text_style(
    name: str,
    ref_lines: Sequence[TextLine],
    *,
    diacritic_marks: Mapping[str, Sequence[Stroke]] | None = None,
    checkpoint: Path | str | None = None,
    stage_checkpoint: Path | str | None = None,
    extra_meta: Mapping[str, object] | None = None,
    extra_files: Mapping[str, Path] | None = None,
    sources: Sequence[str] = (),
    primary_index: int = 0,
    step: float = DEFAULT_STEP,
    overwrite: bool = False,
) -> TextStyle:
    """Persist a text style atomically under ``$DEEPCURSIVE_DATA/styles/<name>/``.

    All style files (including an optional staged ``text_ckpt.pt`` and ``extra_meta``)
    are written into a sibling temporary directory first and committed via rename/replace
    so a failure never leaves a new checkpoint paired with stale metadata.
    """
    if checkpoint is not None and stage_checkpoint is not None:
        raise ValueError("pass either checkpoint or stage_checkpoint, not both")

    target = check_style_overwrite(name, overwrite=overwrite)
    valid_refs = [ln for ln in ref_lines if ln.strokes]
    if not valid_refs:
        raise TextStyleError("at least one non-empty reference line is required")

    stage_ckpt_src: Path | None = None
    if stage_checkpoint is not None:
        stage_ckpt_src = Path(stage_checkpoint)
        if not stage_ckpt_src.is_file():
            raise TextStyleError(f"staged checkpoint not found: {stage_ckpt_src}")

    p_idx = min(max(primary_index, 0), len(valid_refs) - 1)
    primary_deltas = strokes_to_deltas(valid_refs[p_idx].strokes, step=step, height_norm=True)

    marks_dict: dict[str, list[Stroke]] = {}
    if diacritic_marks:
        for k, v in diacritic_marks.items():
            marks_dict[k] = [np.asarray(s, dtype=np.float32)[:, :2] for s in v if len(s) > 0]

    ckpt_rel: str | None = None
    ckpt_path: Path | None = None
    if stage_ckpt_src is not None:
        ckpt_rel = "text_ckpt.pt"
        ckpt_path = target / "text_ckpt.pt"
    elif checkpoint is not None:
        ckpt_path = Path(checkpoint)
        try:
            ckpt_rel = str(ckpt_path.relative_to(target))
        except ValueError:
            ckpt_rel = str(ckpt_path)

    src_list = list(dict.fromkeys(list(sources) + [ln.source for ln in valid_refs if ln.source]))
    meta: dict[str, object] = {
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
    if extra_meta:
        for mk, mv in extra_meta.items():
            meta[str(mk)] = mv
    meta_json = json.dumps(meta, ensure_ascii=False, indent=2) + "\n"

    target.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=f".{name}.tmp-", dir=target.parent))
    try:
        _write_ref_lines_jsonl(stage / "ref_lines.jsonl", valid_refs)
        np.save(stage / "ref_primary.npy", primary_deltas)
        if marks_dict:
            serial = {k: [np.round(s, 4).tolist() for s in v] for k, v in marks_dict.items()}
            (stage / "diacritics.json").write_text(
                json.dumps(serial, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
        if stage_ckpt_src is not None:
            shutil.copy2(stage_ckpt_src, stage / "text_ckpt.pt")
        if extra_files:
            for fname, src_f in extra_files.items():
                src_p = Path(src_f)
                if not src_p.is_file():
                    continue
                dst_existing = target / fname
                if dst_existing.exists() and src_p.resolve() == dst_existing.resolve():
                    continue
                shutil.copy2(src_p, stage / fname)
        (stage / "text_style.json").write_text(meta_json, encoding="utf-8")

        if not target.exists():
            stage.rename(target)
        else:
            # Re-verify overwrite guard right before committing into an existing directory.
            if (target / "text_style.json").exists() and not overwrite:
                raise TextStyleError(
                    f"text style '{name}' already exists at {target} (pass --force to replace)"
                )
            staged_files = sorted(
                (p for p in stage.iterdir() if p.is_file()),
                key=lambda p: (p.name == "text_style.json", p.name),
            )
            backup_dir = stage / ".backup"
            backup_dir.mkdir(exist_ok=True)
            replaced: list[tuple[Path, Path | None]] = []
            # Known optional style files the new style does not contain must not survive
            # the replacement (a stale diacritics.json would be drawn by the new style).
            kept_names = {p.name for p in staged_files}
            if ckpt_path is not None and ckpt_path.parent == target:
                kept_names.add(ckpt_path.name)
            stale = [
                target / fname
                for fname in _OPTIONAL_STYLE_FILES
                if fname not in kept_names and (target / fname).is_file()
            ]
            try:
                for dst in stale:
                    bak = backup_dir / dst.name
                    try:
                        os.link(dst, bak)
                    except OSError:
                        shutil.copy2(dst, bak)
                    dst.unlink()
                    replaced.append((dst, bak))
                for src in staged_files:
                    dst = target / src.name
                    bak: Path | None = None
                    if dst.exists():
                        bak = backup_dir / src.name
                        try:
                            os.link(dst, bak)
                        except OSError:
                            shutil.copy2(dst, bak)
                    os.replace(src, dst)
                    replaced.append((dst, bak))
            except BaseException:
                for dst, bak in reversed(replaced):
                    if bak is not None and bak.exists():
                        os.replace(bak, dst)
                    elif dst.exists():
                        dst.unlink(missing_ok=True)
                raise
    finally:
        if stage.exists():
            shutil.rmtree(stage, ignore_errors=True)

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
        try:
            inside = ckpt.resolve().is_relative_to(target.resolve())
        except OSError:
            inside = False
        if not inside:
            raise TextStyleError(
                f"text style {str(name_or_path)!r}: checkpoint {str(meta['checkpoint'])!r} "
                "points outside the style directory"
            )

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


def _unique_ids(new: Sequence[TextLine], taken: set[str]) -> None:
    """Make ``new`` line ids unique against ``taken`` (and each other).

    Uses ``<stem>~2:<rest>`` when the id has a ``<stem>:<rest>`` prefix (matching
    ``feat/alpha1-ink`` and preserving the ``pPP-NNN`` suffix), or ``<id>~2`` otherwise.
    """
    for ln in new:
        base, n = ln.id, 1
        while ln.id in taken:
            n += 1
            if ":" in base:
                prefix, rest = base.split(":", 1)
                ln.id = f"{prefix}~{n}:{rest}"
            else:
                ln.id = f"{base}~{n}"
        taken.add(ln.id)


def _update_lines_meta(
    target: Path,
    name: str,
    new: Sequence[TextLine],
    total: int,
    *,
    append: bool,
    max_refs: int | None = None,
) -> None:
    """Record the line set in ``meta.json`` without clobbering symbol-bank metadata."""
    meta_path = target / "meta.json"
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
    except (OSError, ValueError):
        meta = {}
    if not meta:
        meta = {"version": 1, "kind": "lines", "name": name}
    else:
        meta.setdefault("name", name)
        meta.setdefault("kind", "personal" if (target / "bank.npz").is_file() else "lines")
    formats = [str(ln.extra.get("format", "")) for ln in new if ln.extra.get("format")]
    sources = [ln.source for ln in new if ln.source]
    pages = len({(ln.source, ln.page) for ln in new})
    strokes = sum(len(ln.strokes) for ln in new)
    meta["lines"] = total
    meta["lines_pages"] = (int(meta.get("lines_pages", 0)) if append else 0) + pages
    meta["lines_strokes"] = (int(meta.get("lines_strokes", 0)) if append else 0) + strokes
    meta["lines_formats"] = list(dict.fromkeys((meta.get("lines_formats", []) if append else []) + formats))
    meta["lines_sources"] = list(dict.fromkeys((list(meta.get("lines_sources", [])) if append else []) + sources))[:50]
    if max_refs is not None:
        meta["max_refs"] = int(max_refs)
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _coerce_text_line(item: object, *, writer_id: str = "") -> TextLine | None:
    """Accept a :class:`TextLine` or a duck-typed ``deepcursive.lines.Line`` object."""
    if isinstance(item, TextLine):
        return item if item.strokes else None
    raw_strokes = getattr(item, "strokes", None)
    if not raw_strokes:
        return None
    strokes = [np.asarray(s, dtype=np.float32)[:, :2] for s in raw_strokes if len(s) > 0]
    if not strokes:
        return None
    raw_box = getattr(item, "bbox", None)
    box = tuple(float(v) for v in raw_box[:4]) if raw_box and len(raw_box) >= 4 else None
    extra: dict[str, object] = {
        "format": str(getattr(item, "format", "")),
        "unit": str(getattr(item, "unit", "pt")),
    }
    idx = getattr(item, "index", None)
    if isinstance(idx, int):
        extra["index"] = idx
    ann = getattr(item, "annotations", None)
    if isinstance(ann, dict) and ann:
        extra["annotations"] = dict(ann)
    return TextLine(
        strokes=strokes,
        text=str(getattr(item, "text", "")),
        id=str(getattr(item, "id", "")),
        source=str(getattr(item, "source", "")),
        page=int(getattr(item, "page", 0)),
        writer_id=str(getattr(item, "writer_id", writer_id) or writer_id),
        bbox=box,
        extra=extra,
    )


def add_style_from_lines(
    lines: Sequence[object],
    name: str,
    *,
    max_refs: int = 5,
    overwrite: bool = False,
    append: bool = False,
) -> TextStyle:
    """Build and save a text style from already-cut lines (``TextLine`` or ``deepcursive.lines.Line``).

    Extension point called by ``deepcursive.cli_style._build_text_style`` on branch
    ``feat/alpha1-ink`` right after ``add_style_lines`` writes ``lines.jsonl``.
    """
    validate_style_name(name)
    converted = [tl for item in lines if (tl := _coerce_text_line(item, writer_id=name)) is not None]
    pool = list(converted)
    if append:
        lines_path = style_dir(name) / "lines.jsonl"
        if lines_path.is_file():
            seen = {ln.id for ln in pool if ln.id}
            existing = [ln for ln in read_lines_jsonl(lines_path, writer_id=name) if not ln.id or ln.id not in seen]
            pool = existing + pool
    if not pool:
        raise TextStyleError("no handwritten lines available to build text style")
    refs = select_reference_lines(pool, max_refs=max_refs)
    if not refs:
        raise TextStyleError("no suitable reference lines found")
    marks = extract_diacritic_marks(pool)
    non_empty_marks = {k: v for k, v in marks.items() if v}
    sources = list(dict.fromkeys(ln.source for ln in pool if ln.source))
    return save_text_style(
        name=name,
        ref_lines=refs,
        diacritic_marks=non_empty_marks or None,
        sources=sources,
        overwrite=overwrite or append,
    )


def add_style_from_file(
    inputs: Path | str | Sequence[Path | str],
    name: str,
    *,
    transcriptions: Mapping[str, str] | Path | str | Sequence[Path | str] | None = None,
    max_refs: int | None = None,
    overwrite: bool = False,
    append: bool = False,
    pages: str | None = None,
    min_width: float | None = None,
    max_gap: float | None = None,
    filter_drawings: bool = True,
) -> tuple[TextStyle, int]:
    """Cut lines from one or more ink files, store them as ``lines.jsonl``, select
    reference lines, mine any diacritic marks, and save the text style under ``styles/<name>/``.

    ``overwrite`` replaces an existing style's lines, ``append`` adds to them (the reference
    lines are then re-selected from all stored lines); without either an existing style is an error.
    Returns ``(style, total_lines_stored)``.
    """
    validate_style_name(name)
    if overwrite and append:
        raise TextStyleError("overwrite and append cannot be combined")
    target = style_dir(name)
    lines_path = target / "lines.jsonl"
    if (lines_path.exists() or (target / "text_style.json").exists()) and not overwrite and not append:
        raise TextStyleError(
            f"style '{name}' already has lines in {target}; pass --force to replace or --append to add"
        )
    new_lines = load_dataset(
        inputs,
        transcriptions=transcriptions,
        writer_id=name,
        pages=pages,
        min_width=min_width,
        jump_pt=max_gap,
        filter_drawings=filter_drawings,
    )
    if not new_lines:
        raise TextStyleError("no handwritten lines could be extracted from input")
    existing = read_lines_jsonl(lines_path, writer_id=name) if (append and lines_path.is_file()) else []
    _unique_ids(new_lines, {ln.id for ln in existing})
    all_lines = existing + new_lines
    eff_max_refs = 5 if max_refs is None else max_refs
    refs = select_reference_lines(all_lines, max_refs=eff_max_refs)
    if not refs:
        raise TextStyleError("no suitable reference lines found")
    marks = extract_diacritic_marks(all_lines)
    non_empty_marks = {k: v for k, v in marks.items() if v}
    src_paths = [str(inputs)] if isinstance(inputs, (str, Path)) else [str(p) for p in inputs]

    write_lines_jsonl(lines_path, new_lines, append=bool(existing))
    _update_lines_meta(target, name, new_lines, len(all_lines), append=bool(existing), max_refs=max_refs)
    style = save_text_style(
        name=name,
        ref_lines=refs,
        diacritic_marks=non_empty_marks or None,
        sources=[Path(s).name for s in src_paths],
        overwrite=True,
    )
    return style, len(all_lines)
