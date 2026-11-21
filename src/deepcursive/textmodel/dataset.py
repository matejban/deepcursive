"""Generic loading, line-cutting, filtering, and reference selection for text lines.

Designed to work with **any writer** and **one or many documents** (reMarkable
vector PDF exports, JSON line lists, ``deepcursive extract``
``.strokes.json`` files, JSONL files, or directories containing multiple
documents). Nothing in this module assumes a specific file or dataset.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

import numpy as np

from ..ink import Stroke
from ..remarkable import DEFAULT_MIN_WIDTH, PdfPage, extract_strokes, group_words
from .strokes import TextLine

DEFAULT_LINE_JUMP_PT = 28.0
_MATH_RE = re.compile(r"[\$\\=→←↔∅∀∃∑∫≤≥≠±×÷∞]")


def _parse_page_spec(spec: str | None, total_pages: int) -> list[int]:
    """Parse 1-based page specification like ``'1-5,8,10-12'`` into 0-based indices."""
    if spec is None or spec.strip() == "":
        return list(range(total_pages))
    if total_pages <= 0:
        return []
    indices: list[int] = []
    seen: set[int] = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo_s, hi_s = part.split("-", 1)
            try:
                lo = int(lo_s) if lo_s.strip() else 1
                hi = int(hi_s) if hi_s.strip() else total_pages
            except ValueError:
                raise ValueError(f"invalid page range {part!r}") from None
            if lo < 1 or hi < lo:
                raise ValueError(f"invalid page range {part!r}")
            for p in range(lo, min(hi, total_pages) + 1):
                if p - 1 not in seen:
                    seen.add(p - 1)
                    indices.append(p - 1)
        else:
            try:
                p = int(part)
            except ValueError:
                raise ValueError(f"invalid page number {part!r}") from None
            if p < 1:
                raise ValueError(f"page number must be >= 1, got {p}")
            if p <= total_pages and p - 1 not in seen:
                seen.add(p - 1)
                indices.append(p - 1)
    return indices


def _strokes_bbox(pts_list: Sequence[np.ndarray]) -> tuple[float, float, float, float]:
    all_pts = np.concatenate(pts_list, axis=0)
    (x0, y0), (x1, y1) = all_pts.min(axis=0), all_pts.max(axis=0)
    return (float(x0), float(y0), float(x1), float(y1))


def cut_lines_from_pages(
    pages: Sequence[PdfPage],
    *,
    source: str = "",
    jump_pt: float = DEFAULT_LINE_JUMP_PT,
    writer_id: str = "",
    filter_drawings: bool = True,
    fmt: str = "pdf",
) -> list[TextLine]:
    """Cut handwritten pages into line segments in reading order.

    Filters tall drawing strokes (braces, boxes, long arrows) adaptively from
    each page's median stroke height, groups strokes into words, joins words on
    the same horizontal band within ``jump_pt``, and orders segments
    top-to-bottom then left-to-right.
    """
    out: list[TextLine] = []
    for page in pages:
        pno = page.index + 1
        ink_strokes = [s for s in page.strokes if s.is_ink()]
        if not ink_strokes:
            continue
        allpts = [np.asarray(s.points, dtype=np.float32) for s in ink_strokes if len(s.points) > 0]
        if not allpts:
            continue

        hs = np.array([float(np.ptp(p[:, 1])) for p in allpts], dtype=np.float64)
        tall_ref = hs[hs > 1.0]
        big_thresh = max(float(np.median(tall_ref)) * 6.0 if len(tall_ref) else 1e9, 40.0)
        if not filter_drawings:
            big_thresh = float("inf")
        pts = [p for p, h in zip(allpts, hs) if h <= big_thresh]
        if not pts:
            continue

        words = group_words(pts)
        wboxes = [_strokes_bbox([pts[i] for i in w]) for w in words]

        def band(b: tuple[float, float, float, float]) -> tuple[float, float]:
            h = max(b[3] - b[1], 6.0)
            return b[1] + 0.2 * h, b[3] - 0.2 * h

        def joinable(
            b: tuple[float, float, float, float],
            c: tuple[float, float, float, float],
        ) -> bool:
            (b0, b1), (c0, c1) = band(b), band(c)
            bh, ch = b[3] - b[1], c[3] - c[1]
            small = min(bh, ch) < 6.0
            cy = 0.5 * (c[1] + c[3]) if ch < bh else 0.5 * (b[1] + b[3])
            big_b = b if bh >= ch else c
            overlap = (min(b1, c1) - max(b0, c0) > 0) or (
                small and (big_b[1] - 2.0 <= cy <= big_b[3] + 2.0)
            )
            gap = max(c[0] - b[2], b[0] - c[2])
            return overlap and gap <= jump_pt

        segs: list[list[int]] = []
        for wi, b in enumerate(wboxes):
            if segs:
                last_box = _strokes_bbox([pts[i] for j in segs[-1] for i in words[j]])
                if joinable(last_box, b):
                    segs[-1].append(wi)
                    continue
            segs.append([wi])

        merged = True
        while merged:
            merged = False
            for x in range(len(segs)):
                bx = _strokes_bbox([pts[i] for j in segs[x] for i in words[j]])
                for y in range(x + 1, len(segs)):
                    by = _strokes_bbox([pts[i] for j in segs[y] for i in words[j]])
                    if joinable(bx, by):
                        segs[x] = sorted(segs[x] + segs[y], key=lambda j: wboxes[j][0])
                        del segs[y]
                        merged = True
                        break
                if merged:
                    break

        segs.sort(
            key=lambda s: (
                round(_strokes_bbox([pts[i] for j in s for i in words[j]])[3] / 12.0),
                wboxes[s[0]][0],
            )
        )

        for si, seg in enumerate(segs, 1):
            sp = [pts[i] for j in seg for i in words[j]]
            box = _strokes_bbox(sp)
            prefix = f"{Path(source).stem}:" if source else ""
            out.append(
                TextLine(
                    strokes=sp,
                    text="",
                    id=f"{prefix}p{pno:02d}-{si:03d}",
                    source=source,
                    page=pno,
                    writer_id=writer_id,
                    bbox=box,
                    extra={"index": si, "format": fmt, "unit": "pt"},
                )
            )
    return out


def _is_transcription_json_data(data: object) -> bool:
    """Return True if parsed JSON ``data`` is a transcription mapping rather than stroke data."""
    if not isinstance(data, dict):
        return False
    if "pages" in data or "strokes" in data:
        return False
    if "lines" in data and isinstance(data["lines"], dict):
        return all(isinstance(k, str) and isinstance(v, str) for k, v in data["lines"].items())
    str_pairs = [isinstance(k, str) and isinstance(v, str) for k, v in data.items() if k not in ("skip", "source", "document")]
    return bool(str_pairs) and all(str_pairs)


def load_transcriptions(path: Path | str) -> dict[str, str]:
    """Load line ID -> transcription mapping from JSON or JSONL.

    Supports:
    - ``{"lines": {"p01-001": "...", ...}, "skip": [...]}``
    - flat dict ``{"p01-001": "...", ...}``
    - ``.jsonl`` with ``{"id": "...", "text": "..."}`` per row
    """
    p = Path(path)
    if p.suffix.lower() == ".jsonl":
        out: dict[str, str] = {}
        with p.open(encoding="utf-8") as fh:
            for raw in fh:
                raw = raw.strip()
                if not raw:
                    continue
                obj = json.loads(raw)
                if "id" in obj and "text" in obj:
                    out[str(obj["id"])] = str(obj["text"])
        return out

    data = json.loads(p.read_text(encoding="utf-8"))
    if isinstance(data, dict):
        doc_src = data.get("source") or data.get("document")
        prefix = f"{Path(str(doc_src)).stem}:" if isinstance(doc_src, str) and doc_src.strip() else ""
        raw_map = data["lines"] if ("lines" in data and isinstance(data["lines"], dict)) else data
        out_map: dict[str, str] = {}
        for k, v in raw_map.items():
            if not isinstance(v, str) or k in ("source", "document"):
                continue
            ks = str(k)
            if prefix and ":" not in ks:
                out_map[f"{prefix}{ks}"] = v
            else:
                out_map[ks] = v
        return out_map
    raise ValueError(f"unsupported transcription file format in {p}")


def line_id_matches(line: TextLine | str, target_ids: Iterable[str]) -> bool:
    """Return True if ``line`` matches any ID in ``target_ids`` (exact or unprefixed suffix)."""
    targets = target_ids if isinstance(target_ids, (set, frozenset)) else set(target_ids)
    if not targets:
        return False
    if isinstance(line, TextLine):
        lid = line.id
        stem = Path(line.source).stem if line.source else ""
    else:
        lid = str(line)
        stem = ""
    if lid in targets:
        return True
    if ":" in lid and lid.split(":", 1)[1] in targets:
        return True
    if stem and f"{stem}:{lid}" in targets:
        return True
    return False


def _to_stroke_list(raw_strokes: Sequence) -> list[Stroke]:
    out: list[Stroke] = []
    for s in raw_strokes:
        if isinstance(s, dict) and "points" in s:
            arr = np.asarray(s["points"], dtype=np.float32)
        else:
            arr = np.asarray(s, dtype=np.float32)
        if arr.ndim == 2 and arr.shape[0] > 0 and arr.shape[1] >= 2:
            out.append(arr[:, :2].copy())
    return out


def _line_from_dict(
    obj: Mapping,
    *,
    default_source: str,
    default_id: str,
    writer_id: str,
    default_format: str = "",
) -> TextLine | None:
    strokes = _to_stroke_list(obj.get("strokes", []))
    if not strokes:
        return None
    raw_box = obj.get("bbox")
    box = tuple(float(v) for v in raw_box[:4]) if isinstance(raw_box, (list, tuple)) and len(raw_box) >= 4 else None
    annotations = obj.get("annotations") if isinstance(obj.get("annotations"), dict) else {}
    extra: dict[str, object] = {
        "format": str(obj.get("format", default_format)),
        "unit": str(obj.get("unit", "pt")),
    }
    if "index" in obj:
        extra["index"] = int(obj["index"])
    if annotations:
        extra["annotations"] = dict(annotations)
    return TextLine(
        strokes=strokes,
        text=str(obj.get("text", annotations.get("text", ""))),
        id=str(obj.get("id", default_id)),
        source=str(obj.get("source", default_source)),
        page=int(obj.get("page", 0)),
        writer_id=str(obj.get("writer_id", writer_id)),
        bbox=box,
        extra=extra,
    )


_INKIO_SUFFIXES = (".rm", ".rmdoc", ".inkml", ".inkml.gz", ".xopp", ".xoj")


def _is_inkio_input(path: Path) -> bool:
    return path.name.lower().endswith(_INKIO_SUFFIXES)


def _is_supported_input(path: Path) -> bool:
    return path.suffix.lower() in {".pdf", ".json", ".jsonl"} or _is_inkio_input(path)


def _load_lines_via_inkio(
    path: Path,
    *,
    pages: str | None,
    min_width: float | None,
    max_gap: float | None,
    filter_drawings: bool,
    writer_id: str,
) -> list[TextLine]:
    """Read non-PDF ink files with the shared ``inkio`` readers and ``lines.cut_lines``."""
    try:
        from ..inkio import InkFormatError, read_ink
        from ..lines import LineOptions, cut_lines
    except ImportError as exc:
        raise ValueError(
            f"{path.name}: reading {path.suffix or 'this'} files needs deepcursive.inkio and "
            "deepcursive.lines (branch feat/alpha1-ink)"
        ) from exc
    try:
        doc = read_ink(path, min_width=min_width)
        results = cut_lines(
            doc,
            options=LineOptions(max_gap=max_gap, filter_drawings=filter_drawings),
            pages=pages,
            return_pages=True,
        )
    except (InkFormatError, RuntimeError) as exc:
        raise ValueError(f"{path}: {exc}") from exc
    out: list[TextLine] = []
    for pr in results:
        for ln in pr.lines:
            strokes = [np.asarray(s, dtype=np.float32)[:, :2] for s in ln.strokes if len(s)]
            if not strokes:
                continue
            extra: dict[str, object] = {"index": ln.index, "format": ln.format, "unit": ln.unit}
            if ln.annotations:
                extra["annotations"] = dict(ln.annotations)
            out.append(
                TextLine(
                    strokes=strokes,
                    text=str(getattr(ln, "text", "")),
                    id=ln.id,
                    source=ln.source or path.name,
                    page=ln.page,
                    writer_id=writer_id,
                    bbox=tuple(float(v) for v in ln.bbox),
                    extra=extra,
                )
            )
    return out


def load_lines_from_file(
    path: Path | str,
    *,
    transcriptions: Mapping[str, str] | Path | str | None = None,
    pages: str | None = None,
    min_width: float | None = None,
    jump_pt: float | None = None,
    writer_id: str = "",
    filter_drawings: bool = True,
    _allow_suffix_match: bool = True,
) -> list[TextLine]:
    """Load handwritten lines from a PDF, JSON, JSONL, other ink file, or directory.

    ``.rm``, ``.rmdoc``, ``.inkml``, ``.xopp`` inputs are read through
    :mod:`deepcursive.inkio` and :mod:`deepcursive.lines` (branch ``feat/alpha1-ink``);
    without them these formats raise ``ValueError``. ``jump_pt`` is the maximum
    horizontal gap between words on one line (``style add --max-gap``).

    If ``path`` is a directory, loads all supported stroke files inside it
    (sorted), skipping any transcription-only JSON files in the folder so
    multi-document corpora work transparently without crashing.
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"input path does not exist: {p}")

    tr_map: dict[str, str] = {}
    if isinstance(transcriptions, (str, Path)):
        tr_map = dict(load_transcriptions(transcriptions))
    elif transcriptions is not None:
        tr_map = {str(k): str(v) for k, v in transcriptions.items()}

    if p.is_dir():
        candidates = sorted(f for f in p.rglob("*") if f.is_file() and _is_supported_input(f))
        doc_files: list[Path] = []
        dir_tr_files: list[Path] = []
        for f in candidates:
            if f.suffix.lower() == ".json":
                try:
                    parsed = json.loads(f.read_text(encoding="utf-8"))
                except Exception:
                    doc_files.append(f)
                    continue
                if _is_transcription_json_data(parsed):
                    dir_tr_files.append(f)
                    continue
            doc_files.append(f)

        if not tr_map and dir_tr_files:
            if len(doc_files) == len(dir_tr_files):
                for df, tf in zip(doc_files, dir_tr_files):
                    stem = df.stem
                    for k, v in load_transcriptions(tf).items():
                        tr_map[k if ":" in k else f"{stem}:{k}"] = v
            elif len(dir_tr_files) == 1 and len(doc_files) == 1:
                tr_map.update(load_transcriptions(dir_tr_files[0]))
            else:
                for tf in dir_tr_files:
                    for k, v in load_transcriptions(tf).items():
                        if ":" in k:
                            tr_map[k] = v

        allow_suffix = _allow_suffix_match and (len(doc_files) == 1)
        all_lines: list[TextLine] = []
        for f in doc_files:
            all_lines.extend(
                load_lines_from_file(
                    f,
                    transcriptions=tr_map or None,
                    pages=pages,
                    min_width=min_width,
                    jump_pt=jump_pt,
                    writer_id=writer_id,
                    filter_drawings=filter_drawings,
                    _allow_suffix_match=allow_suffix,
                )
            )
        return all_lines

    eff_min_width = DEFAULT_MIN_WIDTH if min_width is None else min_width
    eff_jump_pt = DEFAULT_LINE_JUMP_PT if jump_pt is None else jump_pt
    suffix = p.suffix.lower()
    lines: list[TextLine] = []
    if suffix == ".pdf":
        pdf_pages = extract_strokes(p, min_width=eff_min_width)
        selected_idx = _parse_page_spec(pages, len(pdf_pages))
        selected = [pdf_pages[i] for i in selected_idx]
        lines = cut_lines_from_pages(
            selected, source=p.name, jump_pt=eff_jump_pt, writer_id=writer_id, filter_drawings=filter_drawings
        )
    elif _is_inkio_input(p):
        lines = _load_lines_via_inkio(
            p,
            pages=pages,
            min_width=min_width,
            max_gap=jump_pt,
            filter_drawings=filter_drawings,
            writer_id=writer_id,
        )
    elif suffix == ".jsonl":
        with p.open(encoding="utf-8") as fh:
            for idx, raw in enumerate(fh, 1):
                raw = raw.strip()
                if not raw:
                    continue
                obj = json.loads(raw)
                line = _line_from_dict(
                    obj, default_source=p.name, default_id=f"{p.stem}-{idx:04d}", writer_id=writer_id, default_format="jsonl"
                )
                if line is not None:
                    lines.append(line)
    elif suffix == ".json":
        data = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(data, dict) and "pages" in data:
            # deepcursive extract `.strokes.json` format
            from ..remarkable import PenStroke

            fake_pages: list[PdfPage] = []
            for pg in data["pages"]:
                p_strokes = [
                    PenStroke(
                        points=np.asarray(st["points"], dtype=np.float32),
                        width=float(st.get("width", 1.27)),
                        color=tuple(st.get("color", (0.0, 0.0, 0.0))),
                        alpha=float(st.get("alpha", 1.0)),
                    )
                    for st in pg.get("strokes", [])
                    if st.get("points")
                ]
                fake_pages.append(
                    PdfPage(
                        index=int(pg.get("index", len(fake_pages))),
                        width=float(pg.get("width", 445.0)),
                        height=float(pg.get("height", 594.0)),
                        strokes=p_strokes,
                    )
                )
            selected_idx = _parse_page_spec(pages, len(fake_pages))
            lines = cut_lines_from_pages(
                [fake_pages[i] for i in selected_idx],
                source=str(data.get("source", p.name)),
                jump_pt=eff_jump_pt,
                writer_id=writer_id,
                filter_drawings=filter_drawings,
                fmt="json",
            )
        elif isinstance(data, dict) and "strokes" in data:
            line = _line_from_dict(data, default_source=p.name, default_id=p.stem, writer_id=writer_id, default_format="json")
            if line is not None:
                lines.append(line)
        elif isinstance(data, list):
            if data and isinstance(data[0], dict):
                for idx, obj in enumerate(data, 1):
                    line = _line_from_dict(
                        obj, default_source=p.name, default_id=f"{p.stem}-{idx:04d}", writer_id=writer_id, default_format="json"
                    )
                    if line is not None:
                        lines.append(line)
            elif data and isinstance(data[0], list):
                # Could be a single line (list of strokes) or a list of lines.
                if data[0] and isinstance(data[0][0], (list, tuple)) and data[0][0] and isinstance(data[0][0][0], (int, float)):
                    # Single line: list of strokes [[[x,y], ...], ...]
                    strokes = _to_stroke_list(data)
                    if strokes:
                        lines.append(TextLine(strokes=strokes, id=p.stem, source=p.name, writer_id=writer_id))
                else:
                    # List of lines: [[stroke, ...], ...]
                    for idx, item in enumerate(data, 1):
                        strokes = _to_stroke_list(item)
                        if strokes:
                            lines.append(TextLine(strokes=strokes, id=f"{p.stem}-{idx:04d}", source=p.name, writer_id=writer_id))
        elif _is_transcription_json_data(data):
            return []
        else:
            raise ValueError(f"unrecognized JSON structure in {p}")
    else:
        raise ValueError(
            f"unsupported file extension {suffix!r} "
            "(expected .pdf, .json, .jsonl, .rm, .rmdoc, .inkml, .xopp)"
        )

    if tr_map:
        stem_prefix = f"{p.stem}:"
        for line in lines:
            if not line.text:
                if line.id in tr_map:
                    line.text = tr_map[line.id]
                elif f"{stem_prefix}{line.id}" in tr_map:
                    line.text = tr_map[f"{stem_prefix}{line.id}"]
                elif _allow_suffix_match and ":" in line.id and line.id.split(":", 1)[1] in tr_map:
                    line.text = tr_map[line.id.split(":", 1)[1]]

    return lines


def is_clean_prose(
    text: str,
    *,
    min_letters: int = 8,
    min_lowercase_ratio: float = 0.6,
    exclude_math: bool = True,
) -> bool:
    """Return True if ``text`` looks like clean cursive prose suitable for text models."""
    if not text or not text.strip():
        return False
    if exclude_math and _MATH_RE.search(text):
        return False
    letters = [c for c in text if c.isalpha()]
    if len(letters) < min_letters:
        return False
    lower = sum(1 for c in letters if c.islower())
    return (lower / len(letters)) >= min_lowercase_ratio


def load_dataset(
    inputs: Path | str | Sequence[Path | str],
    transcriptions: Mapping[str, str] | Path | str | Sequence[Path | str] | None = None,
    *,
    prose_only: bool = False,
    require_text: bool = False,
    min_letters: int = 8,
    min_lowercase_ratio: float = 0.6,
    exclude_math: bool = True,
    writer_id: str = "",
    pages: str | None = None,
    min_width: float | None = None,
    jump_pt: float | None = None,
    filter_drawings: bool = True,
) -> list[TextLine]:
    """Load lines across one or multiple documents / files / directories.

    ``pages``, ``min_width``, ``jump_pt`` and ``filter_drawings`` are the cutting options
    of ``deepcursive style add`` (``--pages``, ``--min-width``, ``--max-gap``, ``--keep-drawings``).
    """
    cut = {
        "pages": pages,
        "min_width": min_width,
        "jump_pt": jump_pt,
        "filter_drawings": filter_drawings,
    }
    paths = [Path(inputs)] if isinstance(inputs, (str, Path)) else [Path(p) for p in inputs]

    tr_maps: list[dict[str, str]] = []
    if isinstance(transcriptions, Mapping):
        tr_maps.append({str(k): str(v) for k, v in transcriptions.items()})
    elif isinstance(transcriptions, (str, Path)):
        tr_maps.append(load_transcriptions(transcriptions))
    elif transcriptions is not None:
        for tr_path in transcriptions:
            tr_maps.append(load_transcriptions(tr_path))

    lines: list[TextLine] = []
    # When multiple input files are paired 1-to-1 with multiple transcription files,
    # match each input against its corresponding transcription map (plus any globally
    # prefixed keys like "doc2:p01-001") so unprefixed keys like "p01-001" never bleed
    # across documents.
    if len(paths) > 1 and len(paths) == len(tr_maps) and all(not p.is_dir() for p in paths):
        global_prefixed: dict[str, str] = {}
        for tm in tr_maps:
            for k, v in tm.items():
                if ":" in k:
                    global_prefixed[k] = v
        for p, tm in zip(paths, tr_maps):
            local_tr = dict(global_prefixed)
            local_tr.update(tm)
            lines.extend(
                load_lines_from_file(
                    p,
                    transcriptions=local_tr or None,
                    writer_id=writer_id,
                    _allow_suffix_match=True,
                    **cut,
                )
            )
    else:
        merged_tr: dict[str, str] = {}
        for tm in tr_maps:
            merged_tr.update(tm)
        allow_suffix = len(paths) == 1 and not paths[0].is_dir()
        for p in paths:
            lines.extend(
                load_lines_from_file(
                    p,
                    transcriptions=merged_tr or None,
                    writer_id=writer_id,
                    _allow_suffix_match=allow_suffix,
                    **cut,
                )
            )

    if require_text:
        lines = [ln for ln in lines if ln.text.strip()]
    if prose_only:
        lines = [
            ln
            for ln in lines
            if is_clean_prose(
                ln.text,
                min_letters=min_letters,
                min_lowercase_ratio=min_lowercase_ratio,
                exclude_math=exclude_math,
            )
        ]
    return lines


def select_reference_lines(
    lines: Sequence[TextLine],
    *,
    max_refs: int = 5,
    min_chars: int = 20,
    max_chars: int = 60,
    exclude_ids: Iterable[str] = (),
) -> list[TextLine]:
    """Select up to ``max_refs`` clean, readable reference lines covering as many
    distinct letters as possible (greedy maximum-coverage selection).

    Works both when transcriptions are present (optimizing unique letter coverage
    on clean cursive prose) and when transcriptions are absent (ranking by healthy
    line width/height aspect ratio and stroke count so untitled PDFs work too).
    """
    excluded = set(exclude_ids)
    eligible = [ln for ln in lines if not line_id_matches(ln, excluded) and ln.strokes]
    if not eligible:
        return []

    transcribed = [
        ln
        for ln in eligible
        if is_clean_prose(ln.text, min_letters=max(8, min_chars // 2), min_lowercase_ratio=0.7)
        and min_chars <= len(ln.text.strip()) <= max_chars
        and not any(ch.isdigit() for ch in ln.text)
    ]

    if transcribed:
        # Greedy set cover on lowercase letters, breaking ties by reasonable length & aspect ratio.
        covered: set[str] = set()
        chosen: list[TextLine] = []
        pool = list(transcribed)
        while pool and len(chosen) < max_refs:
            def score(ln: TextLine) -> tuple[int, int, float]:
                letters = {c.lower() for c in ln.text if c.isalpha()}
                gain = len(letters - covered)
                x0, y0, x1, y1 = ln.computed_bbox()
                aspect = (x1 - x0) / max(y1 - y0, 1e-3)
                # Prefer natural horizontal line aspect (6..16) and moderate length (~35-50 chars).
                aspect_bonus = -abs(aspect - 11.0)
                len_bonus = -abs(len(ln.text) - 42) * 0.1
                return (gain, len(letters), aspect_bonus + len_bonus)

            best_idx = max(range(len(pool)), key=lambda i: score(pool[i]))
            best = pool.pop(best_idx)
            chosen.append(best)
            covered.update(c.lower() for c in best.text if c.isalpha())
        return chosen

    # Fallback without transcriptions: pick lines with good horizontal aspect ratio and plenty of ink.
    def geometry_score(ln: TextLine) -> float:
        x0, y0, x1, y1 = ln.computed_bbox()
        h = max(y1 - y0, 1e-3)
        w = x1 - x0
        aspect = w / h
        if aspect < 3.0 or aspect > 25.0:
            return -100.0 + min(aspect, 3.0)
        npts = ln.num_points()
        if npts < 80 or npts > 3000:
            return -50.0
        return -abs(aspect - 10.5) - abs(npts - 900) / 400.0 + min(len(ln.strokes), 40) * 0.1

    ranked = sorted(eligible, key=geometry_score, reverse=True)
    return ranked[:max_refs]
