"""A style pack from symbols mined out of real notes, and its review loop.

* :func:`mine_alignments` aligns every recognized formula
  (:func:`deepcursive.symbol_mining.align_formula`) and writes the accepted
  symbols to ``mined.jsonl`` (strokes in page points, with where they came
  from and how well they matched).
* :func:`build_mined_pack` turns ``mined.jsonl`` into a style pack in the
  format of ``build-style`` (``bank.npz``, ``meta.json``, ``report.json``,
  ``variants.json`` under ``<data>/styles/NAME``). Variants of one symbol
  are sorted most typical first; suspicious ones are flagged and sorted last,
  clear outliers are left out (and listed in the report).
* :func:`write_review` writes contact sheets (``<symbol>.png``: every variant
  in a numbered grid), ``index.html`` and an empty ``reject.txt``.
* :func:`prune_style` (``deepcursive style-prune NAME --reject reject.txt``)
  removes the variants the owner listed as ``symbol:number``. Numbers are
  stable: they are stored with each variant and never reused, so pruning
  twice with the same list is harmless.
"""

from __future__ import annotations

import html
import json
import math
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from .symbols import BANK_VERSION, Symbol, SymbolBank, shape_descriptor, style_dir
from .symbol_mining import DOT_LABELS, DOT_MAX_EM, ShapeReference, align_formula, symbol_from_strokes

MINED_FORMAT = "deepcursive-mined-symbols"


# ==========================================================================
# Mining
# ==========================================================================


def _reference():
    from .symbols import SymbolBankUnavailable, default_bank

    try:
        return default_bank()
    except SymbolBankUnavailable:
        return None


def mine_alignments(formulas: Sequence[dict], out_dir: Path, *, reference=None, judge_name: str = "texteller",
                    shape_reference: ShapeReference | None = None) -> dict:
    """Align recognized formulas and write ``mined.jsonl`` and ``alignment.json``.

    ``formulas``: dicts with ``id``, ``page``, ``bbox``, ``latex`` and
    ``strokes`` (point arrays, writing order) and optionally ``unit``.
    """
    from .latexnorm import canonicalize

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if reference is None:
        reference = _reference()
    if shape_reference is None and reference is not None:
        shape_reference = ShapeReference(reference)
    summary = []
    status = Counter()
    n_sym = 0
    with (out_dir / "mined.jsonl").open("w", encoding="utf-8") as fh:
        for f in formulas:
            latex = (f["latex"] or "").strip()
            try:
                canon = canonicalize(latex)
            except Exception:  # noqa: BLE001 - recognizer garbage
                canon = ""
            al = None
            for candidate in dict.fromkeys(x for x in (latex, canon) if x):
                al = align_formula(f["strokes"], candidate, reference=reference, unit=f.get("unit"))
                if al.status != "rejected" or "layout" not in al.reason:
                    break
            if al is None:
                summary.append({"id": f["id"], "latex": latex, "status": "rejected", "reason": "nothing read"})
                status["rejected"] += 1
                continue
            status[al.status] += 1
            acc = al.accepted
            summary.append({"id": f["id"], "page": f["page"], "latex": latex, "canonical": canon,
                            "status": al.status, "reason": al.reason, "items": len(al.items),
                            "written": len(al.clusters), "accepted": len(acc),
                            "dropped": [{"label": m.label, "why": m.reasons} for m in al.matches
                                        if m.kind == "glyph" and m.label and not m.accepted]})
            for m in acc:
                strokes = [np.asarray(f["strokes"][k], dtype=np.float64) for k in m.strokes]
                rec = {
                    "id": f"{f['id']}-s{m.item:02d}",
                    "formula": f["id"], "page": f["page"], "label": m.label, "latex": latex,
                    "status": al.status, "cost": round(m.cost, 3), "loo": round(m.loo, 3),
                    "margin": round(m.margin, 3), "size_ratio": round(m.size_ratio, 3),
                    "em_pt": round(al.em, 3), "baseline_y": round(m.baseline_y, 2),
                    "strokes": [np.round(s, 2).tolist() for s in strokes], "judge": judge_name,
                }
                if shape_reference is not None:
                    sym = symbol_from_strokes(strokes, m.label)
                    if sym is not None:
                        rank, top = shape_reference.rank(sym, m.label)
                        rec["shape_rank"], rec["shape_top"] = rank, top
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                n_sym += 1
    result = {"formulas": len(formulas), "status": dict(status), "symbols": n_sym}
    (out_dir / "alignment.json").write_text(
        json.dumps({"summary": result, "formulas": summary}, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return result


# ==========================================================================
# Cross-check with a human transcription
# ==========================================================================

# Unicode a transcriber may type instead of the LaTeX command.
_UNICODE_OF = {
    "\\rightarrow": "\u2192", "\\to": "\u2192", "\\leftarrow": "\u2190", "\\gets": "\u2190",
    "\\Rightarrow": "\u21d2", "\\Leftarrow": "\u21d0", "\\Leftrightarrow": "\u21d4", "\\iff": "\u21d4",
    "\\ne": "\u2260", "\\neq": "\u2260", "\\le": "\u2264", "\\leq": "\u2264",
    "\\ge": "\u2265", "\\geq": "\u2265", "\\infty": "\u221e",
    "\\cdot": "\u00b7\u22c5", "\\times": "\u00d7", "\\in": "\u2208", "\\sum": "\u2211",
    "\\int": "\u222b", "\\emptyset": "\u2205", "\\varnothing": "\u2205",
    "\\epsilon": "\u03b5\u03f5", "\\varepsilon": "\u03b5\u03f5",
    "\\phi": "\u03c6\u03d5", "\\varphi": "\u03c6\u03d5",
    "-": "\u2212\u2013",
}

_SYNONYM_GROUPS: tuple[tuple[str, ...], ...] = (
    ("\\le", "\\leq"),
    ("\\ge", "\\geq"),
    ("\\ne", "\\neq"),
    ("\\rightarrow", "\\to"),
    ("\\leftarrow", "\\gets"),
    ("\\Leftrightarrow", "\\iff"),
    ("\\epsilon", "\\varepsilon"),
    ("\\phi", "\\varphi"),
    ("\\rho", "\\varrho"),
    ("\\theta", "\\vartheta"),
    ("\\sigma", "\\varsigma"),
    ("\\emptyset", "\\varnothing"),
    ("\\wedge", "\\land"),
    ("\\vee", "\\lor"),
    ("\\neg", "\\lnot"),
    ("\\backslash", "\\setminus"),
    ("|", "\\vert"),
    ("\\|", "\\Vert"),
)
_SYNONYMS: dict[str, tuple[str, ...]] = {
    item: group for group in _SYNONYM_GROUPS for item in group
}

_MATH_SPAN_RE = None


def extract_math_spans(text: str) -> list[str]:
    """Return LaTeX math spans (``$$...$$``, ``$...$``, ``\\(...\\)``, ``\\[...\\]``) in ``text``."""
    global _MATH_SPAN_RE
    if _MATH_SPAN_RE is None:
        import re

        _MATH_SPAN_RE = re.compile(r"\$\$(.+?)\$\$|\$([^$]+)\$|\\\((.+?)\\\)|\\\[(.+?)\\\]", re.DOTALL)
    return [next(g for g in m.groups() if g is not None) for m in _MATH_SPAN_RE.finditer(text)]


def _strip_math_prose(expr: str) -> str:
    """Remove environment names, text-mode arguments and command names from a LaTeX math span."""
    import re

    out = re.sub(r"\\(?:begin|end)\s*\{[^}]*\}", " ", expr)
    for _ in range(3):
        nxt = re.sub(r"\\(?:text|textbf|textit|textrm|textsf|texttt|mathrm|mbox|hbox)\s*\{[^{}]*\}", " ", out)
        if nxt == out:
            break
        out = nxt
    out = re.sub(r"\\(?:left|right)\.", " ", out)
    return re.sub(r"\\[a-zA-Z]+", " ", out)


def label_in_text(label: str, text: str, *, math_only: bool = False) -> bool:
    """Whether a transcription ``text`` (plain text with ``$...$`` / ``$$...$$`` LaTeX) contains ``label``.

    Recognizes equivalent LaTeX commands (e.g. ``\\le``/``\\leq``, ``\\ne``/``\\neq``,
    ``\\rightarrow``/``\\to``) and Unicode symbols. A Latin letter must occur inside
    math spans (outside command names, environment names and ``\\text{...}``/``\\mathrm{...}``)
    whenever the line has formulas. When ``math_only`` is true, lines with no math
    delimiters always return ``False`` and all checks are restricted to math spans.
    """
    import re

    spans = extract_math_spans(text)
    if math_only:
        if not spans:
            return False
        scope = "\n".join(spans)
    else:
        scope = text

    syns = _SYNONYMS.get(label, (label,))
    for syn in syns:
        if any(ch in scope for ch in _UNICODE_OF.get(syn, "")):
            return True
    for syn in syns:
        if syn.startswith("\\") and syn[1:].isalpha():
            if re.search(re.escape(syn) + r"(?![a-zA-Z])", scope):
                return True
            # Greek letters may be typed as Unicode.
            name = syn[1:]
            try:
                ch = unicodedata.lookup(("GREEK CAPITAL LETTER " if name[0].isupper() else "GREEK SMALL LETTER ")
                                        + name.upper())
            except KeyError:
                continue
            if ch in scope:
                return True
    if label.startswith("\\") and label[1:].isalpha():
        return False
    if label in ("\\{", "\\}"):
        return label in scope or label[1] in scope
    if label.isascii() and label.isalpha():
        if spans:
            return any(label in _strip_math_prose(m) for m in spans)
        return label in scope
    if spans and math_only:
        return any(any(syn in _strip_math_prose(m) for syn in syns) for m in spans)
    return any(syn in scope for syn in syns)


def _overlap(a: Sequence[float], b: Sequence[float]) -> float:
    """Intersection over the smaller box."""
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    smaller = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return w * h / max(smaller, 1e-9)


def check_with_transcription(records: Sequence[dict], lines: Sequence[dict], texts: dict[str, str],
                             skipped: Sequence[str] = (), *, min_overlap: float = 0.5,
                             require_math: bool | None = None) -> tuple[list[dict], dict]:
    """Drop mined symbols that a human transcription of their line contradicts.

    ``lines`` are written lines (``id``, ``page``, ``bbox`` in page points),
    ``texts`` their transcriptions by line id and ``skipped`` the ids the
    transcriber left out (crossed out, diagram). A symbol is dropped when the
    line it lies in was skipped, or when its label does not occur in the
    line's transcription; symbols in lines that were not transcribed are
    kept. When ``require_math`` is true (or by default when the transcription
    uses math delimiters like ``$...$``), lines without any math delimiter are
    treated as prose/headings and dropped. Returns the kept records and counts.
    """
    by_page: dict[int, list[dict]] = defaultdict(list)
    for ln in lines:
        by_page[int(ln["page"])].append(ln)
    skipped = set(skipped)
    math_only = any(extract_math_spans(t) for t in texts.values()) if require_math is None else bool(require_math)
    kept, stats = [], Counter()
    for r in records:
        pts = np.concatenate([np.asarray(st, dtype=float) for st in r["strokes"]])
        box = [float(pts[:, 0].min()), float(pts[:, 1].min()), float(pts[:, 0].max()), float(pts[:, 1].max())]
        cands = [(_overlap(box, ln["bbox"]), ln["id"]) for ln in by_page.get(int(r["page"]), [])]
        best = max(cands, default=(0.0, ""))
        if best[0] < min_overlap:
            stats["no line"] += 1
            kept.append(r)
        elif best[1] in skipped:
            stats["line skipped"] += 1
        elif best[1] not in texts:
            stats["not transcribed"] += 1
            kept.append(r)
        elif math_only and not extract_math_spans(texts[best[1]]):
            stats["prose line"] += 1
        elif label_in_text(r["label"], texts[best[1]], math_only=math_only):
            stats["confirmed"] += 1
            kept.append({**r, "transcribed": best[1]})
        else:
            stats["contradicted"] += 1
    return kept, dict(stats)


def _stroke_signature(page: int, strokes: Sequence) -> str:
    """Stable content hash of a symbol's strokes on ``page`` for deduplication."""
    import hashlib

    parts = []
    for s in strokes:
        arr = np.round(np.asarray(s, dtype=np.float64), 2) + 0.0
        parts.append(arr.tobytes())
    parts.sort()
    h = hashlib.sha1(f"{int(page)}:".encode("ascii"))
    for p in parts:
        h.update(p)
        h.update(b"|")
    return h.hexdigest()[:20]


def _transcription_candidates(text: str) -> list[str]:
    """Candidate LaTeX expressions from a line's transcription (spans + matrix/cases cells)."""
    import re

    cands: list[str] = []
    for span in extract_math_spans(text):
        expr = span.strip()
        if not expr:
            continue
        cands.append(expr)
        for m in re.finditer(r"\\begin\{[^}]+\}(.+?)\\end\{[^}]+\}", expr, re.DOTALL):
            body = m.group(1)
            for row in re.split(r"\\\\", body):
                for cell in row.split("&"):
                    cleaned = re.sub(
                        r"\\(?:text|textbf|textit|textrm|mbox|hbox)\s*\{[^{}]*\}", "", cell
                    ).strip(" ,;.")
                    if cleaned:
                        cands.append(cleaned)
    return list(dict.fromkeys(cands))


def load_transcriptions(
    path: Path | str,
    lines_path: Path | str | None = None,
    segments: Sequence[dict] | None = None,
) -> tuple[list[dict], dict[str, str], list[str]]:
    """Load human transcriptions from a generic JSON file.

    Accepts either:
    * a JSON list of self-contained line dicts ``[{"id", "page", "bbox", "text", ...}]``
      (optional ``"skip": true``), or
    * a JSON object ``{"lines": {id: text_or_dict}, "skip": [id, ...]}``, paired with
      ``lines_path`` (a JSON list of ``{"id", "page", "bbox"}``), inline ``page``/``bbox``
      in each line dict, or line boxes derived from ``segments``.
    """
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(raw, list):
        lines, texts, skipped = [], {}, []
        for entry in raw:
            lid = str(entry["id"])
            lines.append({"id": lid, "page": int(entry["page"]), "bbox": list(entry["bbox"])})
            if entry.get("skip"):
                skipped.append(lid)
            elif "text" in entry and entry["text"] is not None:
                texts[lid] = str(entry["text"])
        return lines, texts, skipped

    skipped = [str(x) for x in raw.get("skip", [])]
    raw_lines = raw.get("lines", {})
    texts = {}
    inline_boxes = []
    for lid, val in raw_lines.items():
        if isinstance(val, dict):
            if "text" in val and val["text"] is not None:
                texts[str(lid)] = str(val["text"])
            if "page" in val and "bbox" in val:
                inline_boxes.append({"id": str(lid), "page": int(val["page"]), "bbox": list(val["bbox"])})
        elif val is not None:
            texts[str(lid)] = str(val)

    if lines_path is not None:
        lines = json.loads(Path(lines_path).read_text(encoding="utf-8"))
    elif inline_boxes:
        lines = inline_boxes
    elif segments is not None:
        from .notes import Chunk, group_lines

        by_page: dict[int, list[dict]] = defaultdict(list)
        for r in segments:
            by_page[int(r["page"])].append(r)
        lines = []
        for page in sorted(by_page):
            recs = by_page[page]
            unit = float(recs[0]["unit"]) if recs else 8.0
            chunks = [Chunk(page, list(r["strokes"]), tuple(r["bbox"]), r["kind"], r.get("features", {}))
                      for r in recs]
            for li, ln in enumerate(group_lines(chunks, unit), start=1):
                lines.append({"id": f"p{page:02d}-l{li:02d}", "page": page, "bbox": list(ln.bbox)})
    else:
        lines = []
    return lines, texts, skipped


def mine_from_transcriptions(
    page_strokes: dict[int, Sequence],
    segments: Sequence[dict],
    lines: Sequence[dict],
    texts: dict[str, str],
    skipped: Sequence[str] = (),
    *,
    existing: Sequence[dict] = (),
    reference=None,
    shape_reference: ShapeReference | None = None,
    min_overlap: float = 0.5,
) -> tuple[list[dict], dict]:
    """Align formula chunks directly with LaTeX spans from human transcriptions.

    Recovers symbols that an automated formula recognizer missed or misread
    (including formulas split across multiple chunks on a line and expressions
    inside matrices/cases), skipping any stroke set already present in ``existing``.
    """
    from .latexnorm import canonicalize
    from .notes import DIAGRAM, DOT, FORMULA

    if reference is None:
        reference = _reference()
    if shape_reference is None and reference is not None:
        shape_reference = ShapeReference(reference)

    seen_sigs = {_stroke_signature(int(r["page"]), r["strokes"]) for r in existing}
    skip_set = set(skipped)
    chunks_by_page: dict[int, list[dict]] = defaultdict(list)
    for seg in segments:
        if seg.get("kind") not in (DIAGRAM, DOT):
            chunks_by_page[int(seg["page"])].append(seg)

    added: list[dict] = []
    stats = Counter()
    for ln in lines:
        lid = str(ln["id"])
        if lid in skip_set or lid not in texts:
            continue
        text = texts[lid]
        cands = _transcription_candidates(text)
        if not cands:
            continue
        page = int(ln["page"])
        if (page - 1) not in page_strokes:
            continue
        p_strokes = page_strokes[page - 1]
        line_chunks = [c for c in chunks_by_page.get(page, []) if _overlap(c["bbox"], ln["bbox"]) >= min_overlap]
        line_chunks.sort(key=lambda c: c["bbox"][0])
        formula_chunks = [c for c in line_chunks if c.get("kind") == FORMULA]
        if not formula_chunks:
            continue
        spans = extract_math_spans(text)

        # Targets: individual formula chunks, plus merged formula chunks on a single-formula line
        # (and adjacent pairs when a formula was split across a wide operator space).
        targets: list[tuple[str, list[int], float]] = []
        for c in formula_chunks:
            targets.append((f"p{page:02d}-c{c['chunk']:03d}", list(c["strokes"]), float(c["unit"])))
        if len(formula_chunks) >= 2 and len(spans) == 1:
            merged_idx = sorted(i for c in formula_chunks for i in c["strokes"])
            targets.append((f"{lid}-merged", merged_idx, float(formula_chunks[0]["unit"])))
        elif len(formula_chunks) >= 2:
            for k in range(len(formula_chunks) - 1):
                merged_idx = sorted(formula_chunks[k]["strokes"] + formula_chunks[k + 1]["strokes"])
                targets.append((f"{lid}-pair{k}", merged_idx, float(formula_chunks[k]["unit"])))

        allow_single = len(line_chunks) == 1 and len(spans) == 1
        for tid, s_idx, unit in targets:
            strokes = [np.asarray(p_strokes[i], dtype=np.float64) for i in s_idx]
            best = None  # (score_tuple, latex, Alignment)
            for cand in cands:
                try:
                    canon = canonicalize(cand)
                except Exception:  # noqa: BLE001 - malformed transcription LaTeX
                    canon = ""
                for expr in dict.fromkeys(x for x in (cand, canon) if x):
                    al = align_formula(strokes, expr, reference=reference, unit=unit)
                    if al.status == "rejected" or not al.accepted:
                        continue
                    if len(al.items) < 2 and not allow_single:
                        continue
                    mean_cost = sum(m.cost for m in al.accepted) / len(al.accepted)
                    key = (1 if al.status == "full" else 0, len(al.accepted), -mean_cost)
                    if best is None or key > best[0]:
                        best = (key, expr, al)
                    if al.status == "full":
                        break
            if best is None:
                continue
            _, expr, al = best
            stats["aligned"] += 1
            for m in al.accepted:
                if not label_in_text(m.label, text, math_only=True):
                    continue
                m_strokes = [strokes[k] for k in m.strokes]
                sig = _stroke_signature(page, m_strokes)
                if sig in seen_sigs:
                    stats["duplicate"] += 1
                    continue
                seen_sigs.add(sig)
                rec = {
                    "id": f"tr-{tid}-s{m.item:02d}",
                    "formula": tid, "page": page, "label": m.label, "latex": expr,
                    "status": al.status, "cost": round(m.cost, 3), "loo": round(m.loo, 3),
                    "margin": round(m.margin, 3), "size_ratio": round(m.size_ratio, 3),
                    "em_pt": round(al.em, 3), "baseline_y": round(m.baseline_y, 2),
                    "strokes": [np.round(s, 2).tolist() for s in m_strokes],
                    "judge": "transcription", "transcribed": lid,
                }
                if shape_reference is not None:
                    sym = symbol_from_strokes(m_strokes, m.label)
                    if sym is not None:
                        rank, top = shape_reference.rank(sym, m.label)
                        rec["shape_rank"], rec["shape_top"] = rank, top
                added.append(rec)
                stats["symbols"] += 1
    return added, dict(stats)


# ==========================================================================
# Pack
# ==========================================================================


def read_mined(path: Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def _typicality(symbols: Sequence[Symbol]) -> tuple[np.ndarray, np.ndarray]:
    """``(relative, raw)`` median shape distance to the other variants."""
    n = len(symbols)
    if n < 3:
        return np.ones(n), np.ones(n)
    desc = np.stack([shape_descriptor(s) for s in symbols])
    dist = np.sqrt(np.maximum(2.0 - 2.0 * desc @ desc.T, 0.0))
    np.fill_diagonal(dist, np.nan)
    med = np.nanmedian(dist, axis=1)
    return med / max(float(np.median(med)), 0.15), med


# Empirical thresholds calibrated on handwritten lecture notes: above
# EXCLUDE_SCORE nearly every variant is a mis-cut or misread symbol; between
# FLAG_SCORE and EXCLUDE_SCORE variants warrant a look. Labels with fewer than
# FEW_VARIANTS candidates cannot be judged against their siblings alone, so
# there the shape must also agree with other writers (rank <= FEW_MAX_RANK, or
# <= FEW_MAX_RANK_CONFIRMED when a full alignment is backed by a human
# transcription); a label the reference does not know (rank 0) cannot be
# checked and is dropped (unless it is a dot, where a 12x12 raster has no
# discriminative power).
EXCLUDE_SCORE = 2.2
FLAG_SCORE = 1.7
FEW_VARIANTS = 8
FEW_MAX_RANK = 5
FEW_MAX_RANK_CONFIRMED = 15


def rank_variants(records: Sequence[dict], symbols: Sequence[Symbol]) -> list[dict]:
    """Score, flags and exclusion of every variant of one label (``records`` aligned with ``symbols``).

    ``flags`` is non-empty only for variants worth a second look (score at least
    ``FLAG_SCORE``, or at most two surviving variants); ``reasons`` always lists
    what raised the score.
    """
    n = len(records)
    typ, raw_med = _typicality(symbols)
    counts = Counter(len(s.strokes) for s in symbols)
    mode = counts.most_common(1)[0][0] if counts else 0
    sizes = np.array([s.source_size for s in symbols])
    med_size = float(np.median(sizes)) if n else 0.0
    out = []
    for k in range(n):
        r, s = records[k], symbols[k]
        is_dot = r.get("label") in DOT_LABELS
        consistent_habit = (
            n >= 4 and r.get("status") != "partial" and typ[k] <= 1.25 and raw_med[k] <= 0.72
        )
        reasons, score = [], float(typ[k])
        if n >= 4 and typ[k] > 1.5:
            reasons.append(f"unlike the others (x{typ[k]:.1f})")
            score += 1.0
        rank = r.get("shape_rank")
        if not is_dot and rank and rank > 5:
            # A tight personal cluster reflects a consistent personal habit rather than an outlier.
            if consistent_habit:
                score += 0.3
            else:
                reasons.append(f"shape closer to {', '.join(r.get('shape_top', [])[:3])}")
                score += 0.8
        if r.get("status") == "partial":
            reasons.append("formula only partly matched")
            score += 0.3
        if n >= 4 and len(s.strokes) != mode and counts[len(s.strokes)] <= max(1, 0.2 * n):
            reasons.append(f"{len(s.strokes)} strokes (usual {mode})")
            score += 0.4
        if n >= 4 and med_size > 0:
            size_ratio = s.source_size / med_size
            too_small = (not is_dot) and size_ratio < 0.5
            too_large = size_ratio > 2.0
            if too_small or too_large:
                reasons.append(f"size x{size_ratio:.1f}")
                score += 0.6
        excluded = score > EXCLUDE_SCORE
        # Unlike its own siblings AND unlike the label among other writers.
        excluded |= (not is_dot) and n >= 4 and typ[k] > 1.8 and bool(rank and rank > 10)
        if not is_dot and n < FEW_VARIANTS and rank is not None:
            # With 4..FEW_VARIANTS-1 variants, a genuinely tight personal cluster is
            # self-corroborated and should not be dropped for differing from generic writers.
            if not consistent_habit:
                confirmed = bool(r.get("transcribed")) and r.get("status") == "full"
                max_rank = FEW_MAX_RANK_CONFIRMED if confirmed else FEW_MAX_RANK
                if rank == 0 or rank > max_rank:
                    excluded = True
                    if rank == 0:
                        reasons.append("no reference shape to check against")
        em = r.get("em_pt") or 0.0
        if is_dot and em > 0 and s.source_size / em > DOT_MAX_EM:
            excluded = True
            reasons.append(f"too large for a dot ({s.source_size / em:.2f} em)")
        flags = list(reasons) if score >= FLAG_SCORE else []
        out.append({"score": round(score, 3), "flags": flags, "reasons": reasons, "excluded": bool(excluded)})
    # Flag rare labels based on the number of *surviving* variants after exclusion.
    n_kept = sum(1 for item in out if not item["excluded"])
    if 0 < n_kept <= 2:
        note = f"only {n_kept} variant{'s' if n_kept > 1 else ''}"
        for item in out:
            if not item["excluded"]:
                item["flags"] = list(item["reasons"]) + [note]
    return out


def label_slug(label: str) -> str:
    """File name for a label, safe on case-insensitive file systems."""
    if label.startswith("\\") and label[1:].isalpha():
        name = label[1:]
        return ("cap-" + name) if name[0].isupper() else name
    if len(label) == 1:
        ch = label
        if ch.isascii() and ch.isalpha():
            return ("cap-" + ch) if ch.isupper() else ch
        if ch.isdigit():
            return "digit-" + ch
        name = unicodedata.name(ch, f"U+{ord(ch):04X}").lower()
        return "".join(c if c.isalnum() else "-" for c in name)
    safe = "".join(c if c.isalnum() else "-" for c in label.strip("\\"))
    return "sym-" + safe.strip("-") + f"-{sum(map(ord, label)) % 997}"


def build_mined_pack(mined: Path | Sequence[dict], name: str, *, out_dir: Path | None = None,
                     report_dir: Path | None = None, overwrite: bool = True, min_variants: int = 1) -> dict:
    """Write the style pack ``name`` from mined symbols. Returns the report."""
    from .styles import StyleError, check_style_name

    check_style_name(name)
    records = read_mined(mined) if isinstance(mined, (str, Path)) else list(mined)
    out = Path(out_dir) if out_dir is not None else style_dir(name)
    if (out / "bank.npz").exists() and not overwrite:
        raise StyleError(f"style '{name}' already exists in {out}")
    by_label: dict[str, list[tuple[dict, Symbol]]] = defaultdict(list)
    for r in records:
        sym = symbol_from_strokes([np.asarray(s) for s in r["strokes"]], r["label"], source=r["id"])
        if sym is not None:
            by_label[r["label"]].append((r, sym))
    symbols: dict[str, list[Symbol]] = {}
    variant_info, excluded = [], []
    for label in sorted(by_label):
        pairs = by_label[label]
        ranks = rank_variants([p[0] for p in pairs], [p[1] for p in pairs])
        order = sorted(range(len(pairs)), key=lambda k: (bool(ranks[k]["flags"]), ranks[k]["score"]))
        number = 0
        kept = []
        for k in order:
            r, sym = pairs[k]
            info = ranks[k]
            if info["excluded"]:
                excluded.append({"label": label, "source": r["id"], "score": info["score"],
                                 "reasons": info["reasons"]})
                continue
            number += 1
            kept.append(sym)
            pts = np.concatenate([np.asarray(s) for s in r["strokes"]])
            ymin = float(pts[:, 1].min())
            size = max(sym.source_size, 1e-6)
            variant_info.append({
                "label": label, "number": number, "source": r["id"], "strokes": len(sym.strokes),
                "size_pt": round(size, 3), "baseline": round((r["baseline_y"] - ymin) / size, 4),
                "em_pt": r.get("em_pt"), "page": r["page"], "latex": r["latex"], "status": r["status"],
                "score": info["score"], "flags": info["flags"], "reasons": info["reasons"],
            })
        if len(kept) >= min_variants:
            symbols[label] = kept
        else:
            variant_info = [v for v in variant_info if v["label"] != label]
    bank = SymbolBank(symbols, name=name)
    out.mkdir(parents=True, exist_ok=True)
    bank.save(out / "bank.npz")
    meta = {
        "version": BANK_VERSION, "kind": "personal", "name": name, "source": "mined from notes",
        "symbols": len(bank.labels()), "variants": len(bank),
        "source_size_unit": "pt",
        "license": "personal handwriting of the pack's author; not derived from MathWriting",
    }
    report = {
        "name": name, "symbols": len(bank.labels()), "variants": len(bank),
        "per_symbol": {lab: len(bank.variants(lab)) for lab in bank.labels()},
        "flagged": sum(1 for v in variant_info if v["flags"]),
        "excluded": excluded, "pruned": [],
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (out / "report.json").write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    (out / "variants.json").write_text(json.dumps(variant_info, indent=1, ensure_ascii=False) + "\n",
                                       encoding="utf-8")
    if report_dir is not None:
        Path(report_dir).mkdir(parents=True, exist_ok=True)
        (Path(report_dir) / "pack_report.json").write_text(
            json.dumps(report, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


# ==========================================================================
# Review
# ==========================================================================


def _load_variants(name: str) -> tuple[Path, SymbolBank, list[dict]]:
    from .styles import load_pack

    d = style_dir(name)
    bank = load_pack(name)
    info = json.loads((d / "variants.json").read_text(encoding="utf-8"))
    return d, bank, info


def _draw_symbol(sym: Symbol, size: int):
    from PIL import Image, ImageDraw

    im = Image.new("L", (size, size), 255)
    d = ImageDraw.Draw(im)
    pad = 0.12 * size
    scale = size - 2 * pad
    ox = pad + 0.5 * (1 - sym.width) * scale
    oy = pad + 0.5 * (1 - sym.height) * scale
    for s in sym.strokes:
        pts = [(ox + float(x) * scale, oy + float(y) * scale) for x, y in s]
        if len(pts) == 1:
            x, y = pts[0]
            d.ellipse([x - 2, y - 2, x + 2, y + 2], fill=0)
        else:
            d.line(pts, fill=0, width=max(2, size // 40), joint="curve")
    return im


def contact_sheet(variants: Sequence[tuple[int, Symbol, list[str]]], title: str, *, cell: int = 96,
                  cols: int = 10):
    """Numbered grid of variants; flagged ones get an orange frame."""
    from PIL import Image, ImageDraw

    rows = max(1, math.ceil(len(variants) / cols))
    head = 26
    sheet = Image.new("RGB", (cols * cell, head + rows * (cell + 16)), "white")
    d = ImageDraw.Draw(sheet)
    d.text((6, 6), title, fill=(0, 0, 0))
    for k, (number, sym, flags) in enumerate(variants):
        r, c = divmod(k, cols)
        x, y = c * cell, head + r * (cell + 16)
        sheet.paste(_draw_symbol(sym, cell - 6).convert("RGB"), (x + 3, y + 3))
        color = (230, 120, 0) if flags else (200, 200, 200)
        d.rectangle([x + 1, y + 1, x + cell - 2, y + cell - 2], outline=color, width=3 if flags else 1)
        d.text((x + 4, y + cell + 1), f"{number}" + (" !" if flags else ""), fill=color if flags else (0, 0, 0))
    return sheet


_REJECT_HELP = """\
# Variants to drop from the style pack, one per line as  symbol:number
# (symbol exactly as in the title of its contact sheet, number under the picture), e.g.
#   x:12
#   \\alpha:3
#   ::2          (the colon symbol, variant 2)
# Lines starting with # are ignored. Then run:
#   deepcursive style-prune {name} --reject {path}
"""


def write_review(name: str, out_dir: Path, *, cell: int = 96) -> Path:
    """Contact sheets, ``index.html`` and ``reject.txt`` for pack ``name``."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    _, bank, info = _load_variants(name)
    by_source = {}
    for lab in bank.labels():
        for v in bank.variants(lab):
            by_source[v.source] = v
    groups: dict[str, list[dict]] = defaultdict(list)
    for v in info:
        if v["source"] in by_source:
            groups[v["label"]].append(v)
    entries = []
    previous = (out_dir / "index.html").exists()  # a review written here before: its sheets are ours
    for label in sorted(groups, key=lambda lab: (-len(groups[lab]), lab)):
        vs = sorted(groups[label], key=lambda v: v["number"])
        slug = label_slug(label)
        sheet = contact_sheet([(v["number"], by_source[v["source"]], v["flags"]) for v in vs],
                              f"{label}   ({len(vs)} variants, flagged: {sum(1 for v in vs if v['flags'])})",
                              cell=cell)
        sheet.save(out_dir / f"{slug}.png")
        entries.append((label, slug, vs))
    if previous:  # sheets of labels the pack no longer has
        current = {slug for _, slug, _ in entries}
        for old in out_dir.glob("*.png"):
            if old.stem not in current:
                old.unlink()
    reject = out_dir / "reject.txt"
    if not reject.exists():
        reject.write_text(_REJECT_HELP.format(name=name, path=reject), encoding="utf-8")
    parts = [
        "<!doctype html><meta charset='utf-8'><title>Style review: %s</title>" % html.escape(name),
        "<style>body{font-family:sans-serif;margin:20px} h2{margin:28px 0 4px} "
        "img{max-width:100%;border:1px solid #ddd} .f{color:#c60;font-size:12px}</style>",
        f"<h1>Style '{html.escape(name)}': {len(bank.labels())} symbols, {len(bank)} variants</h1>",
        "<p>Every symbol has a numbered grid of the variants found in the notes, most typical first. "
        "Orange frames and <b>!</b> mark variants flagged automatically (they come last). "
        "Write every wrong one into <code>reject.txt</code> as <code>symbol:number</code> "
        "(e.g. <code>x:12</code>), then run <code>deepcursive style-prune %s --reject %s</code>.</p>"
        % (html.escape(name), html.escape(str(reject))),
        "<p>" + " ".join(f"<a href='#{html.escape(s)}'>{html.escape(lab)}</a>" for lab, s, _ in entries) + "</p>",
    ]
    for label, slug, vs in entries:
        flagged = [v for v in vs if v["flags"]]
        parts.append(f"<h2 id='{html.escape(slug)}'>{html.escape(label)} "
                     f"<small>({len(vs)})</small></h2><img src='{html.escape(slug)}.png'>")
        if flagged:
            parts.append("<div class='f'>" + "<br>".join(
                f"{v['number']}: {html.escape('; '.join(v['flags']))}" for v in flagged) + "</div>")
    (out_dir / "index.html").write_text("\n".join(parts) + "\n", encoding="utf-8")
    return out_dir / "index.html"


# ==========================================================================
# Prune
# ==========================================================================


def parse_reject(text: str) -> list[tuple[str, int]]:
    """``symbol:number`` pairs (``#`` comments and blank lines ignored)."""
    out = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        label, sep, num = line.rpartition(":")
        if not sep or not label or not num.strip().isdigit():
            raise ValueError(f"bad line in reject list: {raw!r} (expected symbol:number)")
        out.append((label.strip(), int(num)))
    return out


def prune_style(name: str, reject: Path | str) -> dict:
    """Drop the variants listed in the file ``reject`` from pack ``name``."""
    from .styles import StyleError

    try:
        pairs = parse_reject(Path(reject).read_text(encoding="utf-8"))
    except ValueError as exc:
        raise StyleError(str(exc)) from None
    return prune_variants(name, pairs)


def prune_variants(name: str, pairs: Sequence[tuple[str, int]]) -> dict:
    """Drop ``(label, number)`` variants from pack ``name``. Returns what was done."""
    d, bank, info = _load_variants(name)
    wanted = set(pairs)
    known = {(v["label"], v["number"]): v["source"] for v in info}
    drop_sources = {known[p] for p in wanted if p in known}
    unknown = sorted(f"{lab}:{n}" for lab, n in wanted if (lab, n) not in known)
    symbols = {}
    for lab in bank.labels():
        kept = [v for v in bank.variants(lab) if v.source not in drop_sources]
        if kept:
            symbols[lab] = kept
    new_bank = SymbolBank(symbols, name=name)
    new_bank.save(d / "bank.npz")
    removed = [v for v in info if v["source"] in drop_sources]
    info = [v for v in info if v["source"] not in drop_sources]
    (d / "variants.json").write_text(json.dumps(info, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
    meta["symbols"], meta["variants"] = len(new_bank.labels()), len(new_bank)
    (d / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    rep_path = d / "report.json"
    rep = json.loads(rep_path.read_text(encoding="utf-8")) if rep_path.is_file() else {}
    rep.setdefault("pruned", []).extend({"label": v["label"], "number": v["number"], "source": v["source"]}
                                        for v in removed)
    rep["symbols"], rep["variants"] = len(new_bank.labels()), len(new_bank)
    rep["per_symbol"] = {lab: len(new_bank.variants(lab)) for lab in new_bank.labels()}
    rep_path.write_text(json.dumps(rep, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return {"removed": len(removed), "unknown": unknown, "symbols": len(new_bank.labels()),
            "variants": len(new_bank)}


__all__ = [
    "MINED_FORMAT", "build_mined_pack", "check_with_transcription", "contact_sheet",
    "extract_math_spans", "label_in_text", "label_slug", "load_transcriptions",
    "mine_alignments", "mine_from_transcriptions", "parse_reject", "prune_style",
    "prune_variants", "rank_variants", "read_mined", "write_review",
]
