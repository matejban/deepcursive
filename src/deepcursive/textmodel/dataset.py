"""Generic loading, line-cutting, filtering, and reference selection for text lines.

Designed to work with **any writer** and **one or many documents** (reMarkable
vector PDF exports, JSON line lists, ``deepcursive extract``
``.strokes.json`` files, JSONL files, or directories containing multiple
documents). Nothing in this module assumes a specific file or dataset.
"""

from __future__ import annotations

import json
import re
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..ink import Stroke
from ..remarkable import DEFAULT_MIN_WIDTH, PdfPage, extract_strokes, group_words
from .strokes import TextLine

DEFAULT_LINE_JUMP_PT = 28.0
DEFAULT_LINE_KIND = "prose"
_MATH_RE = re.compile(r"[\$\\=→←↔∅∀∃∑∫≤≥≠±×÷∞]")
_GENERIC_STEMS = frozenset({"retci", "lines", "strokes"})


@dataclass
class KindCounts:
    """Per-kind line counts across dataset filtering stages."""

    kept: int = 0
    dropped_kind: int = 0
    dropped_non_prose: int = 0
    dropped_holdout: int = 0

    @property
    def dropped(self) -> int:
        return self.dropped_kind + self.dropped_non_prose + self.dropped_holdout

    @property
    def total(self) -> int:
        return self.kept + self.dropped


@dataclass
class DocumentStats:
    """Per-document line counts across dataset filtering stages."""

    document: str
    raw: int = 0
    kept: int = 0
    dropped_no_text: int = 0
    dropped_kind: int = 0
    dropped_non_prose: int = 0
    dropped_holdout: int = 0
    by_kind: dict[str, KindCounts] = field(default_factory=dict)

    @property
    def dropped(self) -> int:
        return self.dropped_no_text + self.dropped_kind + self.dropped_non_prose + self.dropped_holdout


@dataclass
class DatasetStats:
    """Summary of kept and discarded lines by kind and by document."""

    by_kind: dict[str, KindCounts] = field(default_factory=dict)
    by_document: dict[str, DocumentStats] = field(default_factory=dict)
    raw: int = 0
    kept: int = 0
    dropped_no_text: int = 0
    dropped_kind: int = 0
    dropped_non_prose: int = 0
    dropped_holdout: int = 0

    @property
    def dropped(self) -> int:
        return self.dropped_no_text + self.dropped_kind + self.dropped_non_prose + self.dropped_holdout

    def format_summary(self) -> str:
        """Render a human-readable summary of kept and dropped lines by kind and by document."""
        out = [
            f"Dataset lines: kept={self.kept}, dropped={self.dropped} "
            f"(raw={self.raw}, no_text={self.dropped_no_text}, "
            f"kind={self.dropped_kind}, non_prose={self.dropped_non_prose}, "
            f"holdout={self.dropped_holdout})"
        ]
        if self.by_kind:
            out.append("  By kind:")
            for kind, kc in self.by_kind.items():
                out.append(
                    f"    {kind}: kept={kc.kept}, dropped={kc.dropped} "
                    f"(kind={kc.dropped_kind}, non_prose={kc.dropped_non_prose}, "
                    f"holdout={kc.dropped_holdout})"
                )
        if self.by_document:
            out.append("  By document:")
            for doc, ds in self.by_document.items():
                kind_bits = "; ".join(
                    f"{k}: kept={kc.kept}, dropped={kc.dropped}"
                    for k, kc in ds.by_kind.items()
                )
                suffix = f" | {kind_bits}" if kind_bits else ""
                out.append(
                    f"    {doc}: kept={ds.kept}, dropped={ds.dropped} "
                    f"(no_text={ds.dropped_no_text}, kind={ds.dropped_kind}, "
                    f"non_prose={ds.dropped_non_prose}, holdout={ds.dropped_holdout}){suffix}"
                )
        return "\n".join(out)


def _derive_doc_labels(paths: Sequence[Path]) -> list[str]:
    """Derive unique, human-readable document labels for a sequence of input file paths.

    Uses ``path.stem`` unless the filename is generic (e.g. ``retci.json``,
    ``lines.jsonl``) or multiple inputs share the same stem, in which case parent
    directory name(s) are used (e.g. ``data/baze/retci.json`` -> ``baze``).
    """
    if not paths:
        return []

    stems = [p.stem for p in paths]
    stem_counts: dict[str, int] = {}
    for s in stems:
        stem_counts[s] = stem_counts.get(s, 0) + 1

    labels: list[str] = []
    used_parent: list[bool] = []
    for p, s in zip(paths, stems):
        parent_name = p.parent.name
        is_generic = s.lower() in _GENERIC_STEMS
        collides = stem_counts[s] > 1
        if (is_generic or collides) and parent_name and parent_name not in (".", ".."):
            labels.append(parent_name)
            used_parent.append(True)
        else:
            labels.append(s)
            used_parent.append(False)

    if len(set(labels)) < len(labels):
        counts: dict[str, int] = {}
        for lb in labels:
            counts[lb] = counts.get(lb, 0) + 1
        new_labels = list(labels)
        for i, (p, lb) in enumerate(zip(paths, labels)):
            if counts[lb] <= 1:
                continue
            parts = [part for part in p.parent.parts if part not in ("", "/", "\\", ".")]
            if len(parts) >= 2 and used_parent[i]:
                cand = f"{parts[-2]}/{parts[-1]}"
                if cand != lb:
                    new_labels[i] = cand
                    continue
            if used_parent[i] and p.stem.lower() not in _GENERIC_STEMS:
                new_labels[i] = f"{lb}/{p.stem}"
            else:
                new_labels[i] = p.name
        labels = new_labels

    if len(set(labels)) < len(labels):
        seen: dict[str, int] = {}
        unique: list[str] = []
        for lb in labels:
            n = seen.get(lb, 0) + 1
            seen[lb] = n
            unique.append(lb if n == 1 else f"{lb}~{n}")
        labels = unique

    return labels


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
    id_prefix: str | None = None,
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
            prefix = f"{id_prefix}:" if id_prefix else (f"{Path(source).stem}:" if source else "")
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
        return all(
            isinstance(k, str)
            and (isinstance(v, str) or (isinstance(v, dict) and isinstance(v.get("text"), str)))
            for k, v in data["lines"].items()
        )
    meta_keys = ("skip", "source", "document", "kind", "confidence", "unsure")
    str_pairs = [isinstance(k, str) and isinstance(v, str) for k, v in data.items() if k not in meta_keys]
    return bool(str_pairs) and all(str_pairs)


def load_transcriptions_with_kinds(path: Path | str) -> tuple[dict[str, str], dict[str, str]]:
    """Load ``(id -> text, id -> kind)`` mappings from JSON or JSONL.

    Supports:
    - ``{"lines": {"p01-001": "...", ...}, "kind": {"p01-001": "prose"|"code", ...}, "skip": [...]}``
    - ``{"lines": {"p01-001": {"text": "...", "kind": "code"}, ...}}``
    - flat dict ``{"p01-001": "...", ...}`` (with optional ``"kind"`` dict)
    - ``.jsonl`` with ``{"id": "...", "text": "...", "kind": "..."}`` per row
    """
    p = Path(path)
    if p.suffix.lower() == ".jsonl":
        texts: dict[str, str] = {}
        kinds: dict[str, str] = {}
        with p.open(encoding="utf-8") as fh:
            for raw in fh:
                raw = raw.strip()
                if not raw:
                    continue
                obj = json.loads(raw)
                if not isinstance(obj, dict) or "id" not in obj:
                    continue
                lid = str(obj["id"])
                if "text" in obj and isinstance(obj["text"], str):
                    texts[lid] = obj["text"]
                raw_kind = obj.get("kind")
                if isinstance(raw_kind, str) and raw_kind.strip():
                    kinds[lid] = raw_kind.strip().lower()
        return texts, kinds

    data = json.loads(p.read_text(encoding="utf-8"))
    if isinstance(data, dict):
        doc_src = data.get("source") or data.get("document")
        prefix = f"{Path(str(doc_src)).stem}:" if isinstance(doc_src, str) and doc_src.strip() else ""

        def _qualify(k: str) -> str:
            return f"{prefix}{k}" if (prefix and ":" not in k) else k

        texts = {}
        kinds = {}
        raw_kinds = data.get("kind")
        if isinstance(raw_kinds, dict):
            for k, v in raw_kinds.items():
                if isinstance(v, str) and v.strip():
                    kinds[_qualify(str(k))] = v.strip().lower()

        raw_map = data["lines"] if ("lines" in data and isinstance(data["lines"], dict)) else data
        meta_keys = ("source", "document", "skip", "kind", "confidence", "unsure")
        for k, v in raw_map.items():
            if raw_map is data and k in meta_keys:
                continue
            ks = _qualify(str(k))
            if isinstance(v, str):
                texts[ks] = v
            elif isinstance(v, dict) and isinstance(v.get("text"), str):
                texts[ks] = v["text"]
                rk = v.get("kind")
                if isinstance(rk, str) and rk.strip():
                    kinds[ks] = rk.strip().lower()
        return texts, kinds
    raise ValueError(f"unsupported transcription file format in {p}")


def load_transcriptions(path: Path | str) -> dict[str, str]:
    """Load line ID -> transcription mapping from JSON or JSONL.

    Supports:
    - ``{"lines": {"p01-001": "...", ...}, "skip": [...]}``
    - flat dict ``{"p01-001": "...", ...}``
    - ``.jsonl`` with ``{"id": "...", "text": "..."}`` per row
    """
    texts, _ = load_transcriptions_with_kinds(path)
    return texts


def line_id_matches(line: TextLine | str, target_ids: Iterable[str]) -> bool:
    """Return True if ``line`` matches any ID in ``target_ids`` (exact or unprefixed suffix)."""
    targets = target_ids if isinstance(target_ids, (set, frozenset)) else set(target_ids)
    if not targets:
        return False
    if isinstance(line, TextLine):
        lid = line.id
        stem = Path(line.source).stem if line.source else ""
        doc = str(line.extra.get("doc", "")) or stem
    else:
        lid = str(line)
        stem = ""
        doc = ""
    if lid in targets:
        return True
    if ":" in lid and lid.split(":", 1)[1] in targets:
        return True
    if stem and f"{stem}:{lid}" in targets:
        return True
    if doc and f"{doc}:{lid}" in targets:
        return True
    return False


def resolve_holdout_ids(lines: Sequence[TextLine], holdout_ids: Iterable[str]) -> set[str]:
    """Resolve ``holdout_ids`` against ``lines`` to exact ``line.id`` values.

    Accepts prefixed IDs (``<document>:<id>``) and, when unambiguous (e.g. a
    single document), unprefixed IDs (``<id>``). Raises :class:`ValueError` if an
    unprefixed ID matches more than one distinct line ID across the dataset or if
    any requested ID does not match any line.
    """
    raw_targets = [str(h).strip() for h in holdout_ids if str(h).strip()]
    if not raw_targets:
        return set()

    by_exact: set[str] = set()
    by_suffix: dict[str, set[str]] = {}
    by_doc_prefixed: dict[str, set[str]] = {}

    for ln in lines:
        by_exact.add(ln.id)
        if ":" in ln.id:
            suffix = ln.id.split(":", 1)[1]
            by_suffix.setdefault(suffix, set()).add(ln.id)
        else:
            by_suffix.setdefault(ln.id, set()).add(ln.id)
            doc = str(ln.extra.get("doc", "")) or (Path(ln.source).stem if ln.source else "")
            if doc:
                by_doc_prefixed.setdefault(f"{doc}:{ln.id}", set()).add(ln.id)

    resolved: set[str] = set()
    missing: list[str] = []
    for hid in raw_targets:
        if ":" in hid:
            if hid in by_exact:
                resolved.add(hid)
            elif hid in by_doc_prefixed:
                resolved.update(by_doc_prefixed[hid])
            elif hid not in missing:
                missing.append(hid)
        else:
            matches: set[str] = set()
            if hid in by_exact:
                matches.add(hid)
            matches.update(by_suffix.get(hid, ()))
            if len(matches) > 1:
                opts = ", ".join(sorted(matches))
                raise ValueError(
                    f"ambiguous holdout ID {hid!r} without document prefix matches multiple lines: "
                    f"{opts}; specify the full '<document>:{hid}' ID"
                )
            if len(matches) == 1:
                resolved.update(matches)
            elif hid not in missing:
                missing.append(hid)

    if missing:
        listed = ", ".join(repr(m) for m in missing)
        raise ValueError(f"unknown holdout ID(s) not found in dataset: {listed}")
    return resolved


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
    raw_kind = obj.get("kind", annotations.get("kind", ""))
    kind = str(raw_kind).strip().lower() if isinstance(raw_kind, str) else ""
    return TextLine(
        strokes=strokes,
        text=str(obj.get("text", annotations.get("text", ""))),
        id=str(obj.get("id", default_id)),
        source=str(obj.get("source", default_source)),
        page=int(obj.get("page", 0)),
        writer_id=str(obj.get("writer_id", writer_id)),
        bbox=box,
        extra=extra,
        kind=kind,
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


def _expand_dir(directory: Path) -> tuple[list[Path], list[Path]]:
    """Split supported files under ``directory`` into ``(doc_files, transcription_files)``."""
    candidates = sorted(f for f in directory.rglob("*") if f.is_file() and _is_supported_input(f))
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
    return doc_files, dir_tr_files


def _pair_transcriptions_to_docs(
    doc_paths: Sequence[Path],
    doc_labels: Sequence[str],
    tr_sources: Sequence[tuple[Path | None, Mapping[str, str], Mapping[str, str]]],
) -> list[tuple[dict[str, str], dict[str, str], bool]]:
    """Pair transcription text/kind mappings to each document without cross-document suffix bleed.

    Returns ``(text_map, kind_map, allow_suffix_match)`` aligned with ``doc_paths``.
    """
    global_text: dict[str, str] = {}
    global_kind: dict[str, str] = {}
    for _, tm, km in tr_sources:
        for k, v in tm.items():
            if ":" in k:
                global_text[k] = v
        for k, v in km.items():
            if ":" in k:
                global_kind[k] = v

    assigned: list[list[tuple[Mapping[str, str], Mapping[str, str]]]] = [[] for _ in doc_paths]
    if tr_sources:
        dir_to_docs: dict[Path, list[int]] = {}
        for idx, dp in enumerate(doc_paths):
            dir_to_docs.setdefault(dp.resolve().parent, []).append(idx)
        dir_to_trs: dict[Path, list[int]] = {}
        for ti, (tp, _, _) in enumerate(tr_sources):
            if tp is not None:
                dir_to_trs.setdefault(tp.resolve().parent, []).append(ti)

        matched_by_dir: dict[int, int] = {}
        for ti, (tp, _, _) in enumerate(tr_sources):
            if tp is not None:
                parent = tp.resolve().parent
                docs_in_dir = dir_to_docs.get(parent, [])
                trs_in_dir = dir_to_trs.get(parent, [])
                if len(docs_in_dir) == 1 and len(trs_in_dir) == 1:
                    matched_by_dir[ti] = docs_in_dir[0]

        if len(doc_paths) == 1:
            for _, tm, km in tr_sources:
                assigned[0].append((tm, km))
        elif len(matched_by_dir) == len(tr_sources):
            for ti, doc_idx in matched_by_dir.items():
                _, tm, km = tr_sources[ti]
                assigned[doc_idx].append((tm, km))
        elif not matched_by_dir and len(doc_paths) == len(tr_sources):
            for idx, (_, tm, km) in enumerate(tr_sources):
                assigned[idx].append((tm, km))
        else:
            for ti, doc_idx in matched_by_dir.items():
                _, tm, km = tr_sources[ti]
                assigned[doc_idx].append((tm, km))

    result: list[tuple[dict[str, str], dict[str, str], bool]] = []
    for label, pairs in zip(doc_labels, assigned):
        local_text = dict(global_text)
        local_kind = dict(global_kind)
        for tm, km in pairs:
            for k, v in tm.items():
                local_text[k] = v
                if ":" not in k and label:
                    local_text[f"{label}:{k}"] = v
            for k, v in km.items():
                local_kind[k] = v
                if ":" not in k and label:
                    local_kind[f"{label}:{k}"] = v
        result.append((local_text, local_kind, bool(pairs)))
    return result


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
    _kind_map: Mapping[str, str] | None = None,
    _doc_label: str | None = None,
    _prefix_ids: bool = False,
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
    kind_map: dict[str, str] = {}
    if isinstance(transcriptions, (str, Path)):
        tr_map, kind_map = load_transcriptions_with_kinds(transcriptions)
    elif transcriptions is not None:
        tr_map = {str(k): str(v) for k, v in transcriptions.items()}
    if _kind_map is not None:
        kind_map.update({str(k): str(v).strip().lower() for k, v in _kind_map.items() if str(v).strip()})

    if p.is_dir():
        doc_files, dir_tr_files = _expand_dir(p)
        if not doc_files:
            return []
        doc_labels = _derive_doc_labels(doc_files)
        tr_sources: list[tuple[Path | None, Mapping[str, str], Mapping[str, str]]] = []
        if tr_map or kind_map:
            tr_sources.append((None, tr_map, kind_map))
        elif dir_tr_files:
            for tf in dir_tr_files:
                tm, km = load_transcriptions_with_kinds(tf)
                tr_sources.append((tf, tm, km))
        paired = _pair_transcriptions_to_docs(doc_files, doc_labels, tr_sources)
        is_multidoc = len(doc_files) > 1
        all_lines: list[TextLine] = []
        for f, label, (local_tr, local_kind, allow_suf) in zip(doc_files, doc_labels, paired):
            all_lines.extend(
                load_lines_from_file(
                    f,
                    transcriptions=local_tr or None,
                    pages=pages,
                    min_width=min_width,
                    jump_pt=jump_pt,
                    writer_id=writer_id,
                    filter_drawings=filter_drawings,
                    _allow_suffix_match=_allow_suffix_match and allow_suf,
                    _kind_map=local_kind or None,
                    _doc_label=label,
                    _prefix_ids=_prefix_ids or is_multidoc,
                )
            )
        return all_lines

    eff_doc_label = _doc_label or _derive_doc_labels([p])[0]
    default_source = eff_doc_label if eff_doc_label != p.stem else p.name
    eff_min_width = DEFAULT_MIN_WIDTH if min_width is None else min_width
    eff_jump_pt = DEFAULT_LINE_JUMP_PT if jump_pt is None else jump_pt
    suffix = p.suffix.lower()
    lines: list[TextLine] = []
    if suffix == ".pdf":
        pdf_pages = extract_strokes(p, min_width=eff_min_width)
        selected_idx = _parse_page_spec(pages, len(pdf_pages))
        selected = [pdf_pages[i] for i in selected_idx]
        lines = cut_lines_from_pages(
            selected,
            source=default_source,
            jump_pt=eff_jump_pt,
            writer_id=writer_id,
            filter_drawings=filter_drawings,
            id_prefix=eff_doc_label,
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
                    obj,
                    default_source=default_source,
                    default_id=f"{eff_doc_label}-{idx:04d}",
                    writer_id=writer_id,
                    default_format="jsonl",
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
                source=str(data.get("source", default_source)),
                jump_pt=eff_jump_pt,
                writer_id=writer_id,
                filter_drawings=filter_drawings,
                fmt="json",
                id_prefix=eff_doc_label if _prefix_ids else None,
            )
        elif isinstance(data, dict) and "strokes" in data:
            line = _line_from_dict(
                data,
                default_source=default_source,
                default_id=eff_doc_label,
                writer_id=writer_id,
                default_format="json",
            )
            if line is not None:
                lines.append(line)
        elif isinstance(data, list):
            if data and isinstance(data[0], dict):
                for idx, obj in enumerate(data, 1):
                    line = _line_from_dict(
                        obj,
                        default_source=default_source,
                        default_id=f"{eff_doc_label}-{idx:04d}",
                        writer_id=writer_id,
                        default_format="json",
                    )
                    if line is not None:
                        lines.append(line)
            elif data and isinstance(data[0], list):
                # Could be a single line (list of strokes) or a list of lines.
                if data[0] and isinstance(data[0][0], (list, tuple)) and data[0][0] and isinstance(data[0][0][0], (int, float)):
                    # Single line: list of strokes [[[x,y], ...], ...]
                    strokes = _to_stroke_list(data)
                    if strokes:
                        lines.append(TextLine(strokes=strokes, id=eff_doc_label, source=default_source, writer_id=writer_id))
                else:
                    # List of lines: [[stroke, ...], ...]
                    for idx, item in enumerate(data, 1):
                        strokes = _to_stroke_list(item)
                        if strokes:
                            lines.append(
                                TextLine(
                                    strokes=strokes,
                                    id=f"{eff_doc_label}-{idx:04d}",
                                    source=default_source,
                                    writer_id=writer_id,
                                )
                            )
        elif _is_transcription_json_data(data):
            return []
        else:
            raise ValueError(f"unrecognized JSON structure in {p}")
    else:
        raise ValueError(
            f"unsupported file extension {suffix!r} "
            "(expected .pdf, .json, .jsonl, .rm, .rmdoc, .inkml, .xopp)"
        )

    for line in lines:
        line.extra["doc"] = eff_doc_label
        if _prefix_ids and eff_doc_label and ":" not in line.id:
            line.id = f"{eff_doc_label}:{line.id}"

    if tr_map or kind_map:
        doc_prefix = f"{eff_doc_label}:" if eff_doc_label else ""
        stem_prefix = f"{p.stem}:"
        for line in lines:
            lookup_keys = [line.id]
            if ":" not in line.id:
                if doc_prefix:
                    lookup_keys.append(f"{doc_prefix}{line.id}")
                if stem_prefix and stem_prefix != doc_prefix:
                    lookup_keys.append(f"{stem_prefix}{line.id}")
            elif _allow_suffix_match:
                lookup_keys.append(line.id.split(":", 1)[1])

            if tr_map and not line.text:
                for key in lookup_keys:
                    if key in tr_map:
                        line.text = tr_map[key]
                        break
            if kind_map and not line.kind:
                for key in lookup_keys:
                    if key in kind_map:
                        line.kind = kind_map[key]
                        break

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
    kinds: Collection[str] | None = None,
    holdout_ids: Iterable[str] = (),
    min_letters: int = 8,
    min_lowercase_ratio: float = 0.6,
    exclude_math: bool = True,
    writer_id: str = "",
    pages: str | None = None,
    min_width: float | None = None,
    jump_pt: float | None = None,
    filter_drawings: bool = True,
    stats: DatasetStats | None = None,
) -> list[TextLine]:
    """Load lines across one or multiple documents / files / directories.

    ``pages``, ``min_width``, ``jump_pt`` and ``filter_drawings`` are the cutting options
    of ``deepcursive style add`` (``--pages``, ``--min-width``, ``--max-gap``, ``--keep-drawings``).

    When multiple files are loaded, unprefixed line IDs receive a unique
    ``<document>:`` prefix (e.g. ``baze:p01-001``) and transcriptions are joined
    per document so identical ``pPP-NNN`` IDs never collide across documents.

    ``kinds`` restricts lines by their transcription ``kind`` (lines without a
    ``kind`` default to ``"prose"``). When ``kinds`` is ``None`` and
    ``prose_only=True``, only ``"prose"`` lines are kept.

    ``holdout_ids`` excludes matching line IDs (prefixed ``<document>:pPP-NNN``
    or unambiguous unprefixed ``pPP-NNN``); an ambiguous unprefixed ID or an ID
    matching no line raises :class:`ValueError`. If ``stats`` is provided, it is
    populated with per-kind and per-document kept/dropped counts.
    """
    cut = {
        "pages": pages,
        "min_width": min_width,
        "jump_pt": jump_pt,
        "filter_drawings": filter_drawings,
    }
    raw_paths = [Path(inputs)] if isinstance(inputs, (str, Path)) else [Path(p) for p in inputs]
    doc_files: list[Path] = []
    auto_tr_files: list[Path] = []
    for p in raw_paths:
        if not p.exists():
            raise FileNotFoundError(f"input path does not exist: {p}")
        if p.is_dir():
            df, tf = _expand_dir(p)
            doc_files.extend(df)
            auto_tr_files.extend(tf)
        else:
            doc_files.append(p)

    tr_sources: list[tuple[Path | None, Mapping[str, str], Mapping[str, str]]] = []
    if isinstance(transcriptions, Mapping):
        tr_sources.append((None, {str(k): str(v) for k, v in transcriptions.items()}, {}))
    elif isinstance(transcriptions, (str, Path)):
        tp = Path(transcriptions)
        tm, km = load_transcriptions_with_kinds(tp)
        tr_sources.append((tp, tm, km))
    elif transcriptions is not None:
        for tr_path in transcriptions:
            tp = Path(tr_path)
            tm, km = load_transcriptions_with_kinds(tp)
            tr_sources.append((tp, tm, km))
    elif auto_tr_files:
        for tp in auto_tr_files:
            tm, km = load_transcriptions_with_kinds(tp)
            tr_sources.append((tp, tm, km))

    doc_labels = _derive_doc_labels(doc_files)
    is_multidoc = len(doc_files) > 1
    paired = _pair_transcriptions_to_docs(doc_files, doc_labels, tr_sources)

    raw_lines: list[TextLine] = []
    seen_ids: set[str] = set()
    for p, label, (local_tr, local_kind, allow_suf) in zip(doc_files, doc_labels, paired):
        loaded = load_lines_from_file(
            p,
            transcriptions=local_tr or None,
            writer_id=writer_id,
            _allow_suffix_match=allow_suf,
            _kind_map=local_kind or None,
            _doc_label=label,
            _prefix_ids=is_multidoc,
            **cut,
        )
        if is_multidoc:
            for ln in loaded:
                if ln.id in seen_ids:
                    suffix = ln.id.split(":", 1)[1] if ":" in ln.id else ln.id
                    cand = f"{label}:{suffix}"
                    n = 1
                    while cand in seen_ids:
                        n += 1
                        cand = f"{label}~{n}:{suffix}"
                    ln.id = cand
                seen_ids.add(ln.id)
        raw_lines.extend(loaded)

    resolved_holdout = resolve_holdout_ids(raw_lines, holdout_ids)

    allowed_kinds: set[str] | None = None
    if kinds is not None:
        allowed_kinds = {str(k).strip().lower() for k in kinds if str(k).strip()}
    elif prose_only:
        allowed_kinds = {DEFAULT_LINE_KIND}

    kept: list[TextLine] = []
    for ln in raw_lines:
        doc = str(ln.extra.get("doc", "")) or (Path(ln.source).stem if ln.source else "unknown")
        if stats is not None:
            ds = stats.by_document.setdefault(doc, DocumentStats(document=doc))
            stats.raw += 1
            ds.raw += 1
        else:
            ds = None

        if require_text and not ln.text.strip():
            if stats is not None and ds is not None:
                stats.dropped_no_text += 1
                ds.dropped_no_text += 1
            continue

        eff_kind = (ln.kind or DEFAULT_LINE_KIND).strip().lower() or DEFAULT_LINE_KIND
        if stats is not None and ds is not None:
            kc_global = stats.by_kind.setdefault(eff_kind, KindCounts())
            kc_doc = ds.by_kind.setdefault(eff_kind, KindCounts())
        else:
            kc_global = kc_doc = None

        if allowed_kinds is not None and eff_kind not in allowed_kinds:
            if stats is not None and ds is not None and kc_global is not None and kc_doc is not None:
                stats.dropped_kind += 1
                ds.dropped_kind += 1
                kc_global.dropped_kind += 1
                kc_doc.dropped_kind += 1
            continue

        if prose_only and not is_clean_prose(
            ln.text,
            min_letters=min_letters,
            min_lowercase_ratio=min_lowercase_ratio,
            exclude_math=exclude_math,
        ):
            if stats is not None and ds is not None and kc_global is not None and kc_doc is not None:
                stats.dropped_non_prose += 1
                ds.dropped_non_prose += 1
                kc_global.dropped_non_prose += 1
                kc_doc.dropped_non_prose += 1
            continue

        if ln.id in resolved_holdout:
            if stats is not None and ds is not None and kc_global is not None and kc_doc is not None:
                stats.dropped_holdout += 1
                ds.dropped_holdout += 1
                kc_global.dropped_holdout += 1
                kc_doc.dropped_holdout += 1
            continue

        if stats is not None and ds is not None and kc_global is not None and kc_doc is not None:
            stats.kept += 1
            ds.kept += 1
            kc_global.kept += 1
            kc_doc.kept += 1
        kept.append(ln)

    return kept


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
