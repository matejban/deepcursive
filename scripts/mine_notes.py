#!/usr/bin/env python
"""Mine a handwritten PDF export of notes: formula symbols and optional text lines.

    python scripts/mine_notes.py --pdf notes.pdf --name myhand [--out data/myhand] [--transcriptions tr.json]

Stages (each writes into ``--out``, default ``<DEEPCURSIVE_DATA>/NAME``; the
judge's readings are cached, so a rerun only reads new chunks):

1. ``segments.json``: chunks of every page (text / formula / diagram / dot);
2. ``judge.jsonl``: LaTeX read by TexTeller (CPU, ``.venv-eval``) for every
   formula chunk (add ``--include-text`` to also send cursive text chunks);
3. ``mined.jsonl``: aligned symbols (:mod:`deepcursive.symbol_mining`) and
   ``alignment.json`` (per formula: status and reason); when ``--transcriptions``
   is given, also aligns chunks directly against LaTeX spans in the human
   transcription to recover symbols the recognizer missed;
4. ``pack`` / ``review``: cross-checks with ``--transcriptions`` if given, builds
   the style pack ``<data>/styles/NAME`` and writes review sheets ``review/``;
5. only with ``--stages ...,lines``: ``lines/lines.jsonl`` and a PNG per text
   line (:mod:`deepcursive.notes`).

Everything written here is personal data: keep ``--out`` under the
git-ignored data directory.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from deepcursive.notes import FORMULA, TEXT, segment_page  # noqa: E402
from deepcursive.paths import data_dir  # noqa: E402
from deepcursive.raster import rasterize  # noqa: E402
from deepcursive.remarkable import extract_strokes  # noqa: E402


def chunk_key(strokes: list[np.ndarray]) -> str:
    h = hashlib.sha1()
    for s in strokes:
        h.update(np.round(s, 2).astype(np.float32).tobytes())
    return h.hexdigest()[:16]


def load_cache(path: Path) -> dict[str, str]:
    out = {}
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                out[rec["key"]] = rec["latex"]
    return out


def judge_chunks(jobs, cache_path: Path, args) -> dict[str, str]:
    cache = load_cache(cache_path)
    todo = [(k, st) for k, st in jobs if k not in cache]
    print(f"judge: {len(jobs)} formula chunks, {len(todo)} not read yet", file=sys.stderr)
    if not todo:
        return cache
    from deepcursive.eval.judges import TexTellerJudge

    judge = TexTellerJudge(python_executable=args.eval_python, local_files_only=True,
                           max_new_tokens=args.max_tokens, batch_size=4)
    t0 = time.time()
    try:
        with cache_path.open("a", encoding="utf-8") as fh:
            step = 16
            for start in range(0, len(todo), step):
                part = todo[start:start + step]
                images = [rasterize(st, height=192) for _, st in part]
                for (k, _), latex in zip(part, judge.read(images)):
                    cache[k] = latex
                    fh.write(json.dumps({"key": k, "latex": latex}, ensure_ascii=False) + "\n")
                fh.flush()
                done = start + len(part)
                rate = done / max(time.time() - t0, 1e-6)
                print(f"  {done}/{len(todo)} ({rate:.2f}/s)", file=sys.stderr)
    finally:
        judge.close()
    return cache


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pdf", type=Path, required=True, help="handwritten notes PDF export")
    ap.add_argument("--name", default=None, help="style pack name (default: PDF stem)")
    ap.add_argument("--out", type=Path, default=None,
                    help="working directory for intermediates (default: <DEEPCURSIVE_DATA>/NAME)")
    ap.add_argument("--pages", default="", help="e.g. 1-5,9 (default: all)")
    ap.add_argument("--eval-python", default=None, help="python of .venv-eval (default: DEEPCURSIVE_EVAL_PYTHON)")
    ap.add_argument("--max-tokens", type=int, default=200)
    ap.add_argument("--no-judge", action="store_true", help="only use cached readings")
    ap.add_argument("--include-text", action="store_true",
                    help="also send cursive text chunks to the formula judge (off by default)")
    ap.add_argument("--lines", type=Path, default=None,
                    help="written lines JSON list of {id, page, bbox} (optional when --transcriptions is self-contained)")
    ap.add_argument("--transcriptions", "--transcription", dest="transcriptions", type=Path, default=None,
                    help="human transcriptions JSON (self-contained list or {lines: {id: text}, skip: [id]})")
    ap.add_argument("--stages", default="segment,judge,align,pack,review",
                    help="comma list; add 'lines' to also cut text lines (off by default)")
    args = ap.parse_args(argv)
    stages = set(args.stages.split(","))
    name = args.name or args.pdf.stem
    out = args.out if args.out is not None else data_dir() / name
    out.mkdir(parents=True, exist_ok=True)
    judge_kinds = (FORMULA, TEXT) if args.include_text else (FORMULA,)

    pages = extract_strokes(args.pdf)
    wanted = set(range(len(pages)))
    if args.pages:
        wanted = set()
        for part in args.pages.split(","):
            a, _, b = part.partition("-")
            wanted.update(range(int(a) - 1, int(b or a)))
    n_strokes = sum(len(p.strokes) for p in pages)
    print(f"{args.pdf.name}: {len(pages)} pages, {n_strokes} pen strokes", file=sys.stderr)

    # 1. Segmentation.
    seg = []
    jobs = []
    page_strokes = {}
    for p in pages:
        if p.index not in wanted:
            continue
        st = [s.points for s in p.strokes]
        page_strokes[p.index] = st
        chunks, unit = segment_page(st, page=p.index)
        for ci, c in enumerate(chunks):
            rec = {"page": p.index + 1, "chunk": ci, "kind": c.kind, "strokes": c.strokes,
                   "bbox": [round(v, 2) for v in c.bbox], "unit": round(unit, 3), "features": c.features}
            if c.kind in judge_kinds:
                cst = [st[i] for i in c.strokes]
                rec["key"] = chunk_key(cst)
                jobs.append((rec["key"], cst))
            seg.append(rec)
    (out / "segments.json").write_text(json.dumps({"pages": len(pages), "strokes": n_strokes, "chunks": seg}),
                                       encoding="utf-8")
    kinds = {}
    for r in seg:
        kinds[r["kind"]] = kinds.get(r["kind"], 0) + 1
    print(f"chunks: {kinds}", file=sys.stderr)

    # 2. Judge.
    cache_path = out / "judge.jsonl"
    if "judge" in stages and not args.no_judge:
        readings = judge_chunks(jobs, cache_path, args)
    else:
        readings = load_cache(cache_path)

    tr_data = None
    if args.transcriptions is not None and args.transcriptions.is_file():
        from deepcursive.mined_style import load_transcriptions

        tr_data = load_transcriptions(args.transcriptions, args.lines, segments=seg)

    # 3. Alignment.
    if "align" in stages:
        from deepcursive.mined_style import mine_alignments, mine_from_transcriptions, read_mined

        formulas = []
        for r in seg:
            if r["kind"] in judge_kinds and r.get("key") in readings:
                st = page_strokes[r["page"] - 1]
                formulas.append({
                    "id": f"p{r['page']:02d}-c{r['chunk']:03d}",
                    "page": r["page"], "bbox": r["bbox"], "unit": r["unit"], "kind": r["kind"],
                    "latex": readings[r["key"]],
                    "strokes": [st[i] for i in r["strokes"]],
                })
        mine_alignments(formulas, out)
        if tr_data is not None:
            tr_lines, tr_texts, tr_skip = tr_data
            existing = read_mined(out / "mined.jsonl")
            added, tr_stats = mine_from_transcriptions(
                page_strokes, seg, tr_lines, tr_texts, tr_skip, existing=existing,
            )
            if added:
                with (out / "mined.jsonl").open("a", encoding="utf-8") as fh:
                    for rec in added:
                        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            print(f"transcription alignment ({args.transcriptions.name}): {tr_stats}", file=sys.stderr)

    # 4./5. Pack and review sheets.
    if "pack" in stages or "review" in stages:
        from deepcursive.mined_style import build_mined_pack, write_review

        if "pack" in stages:
            from deepcursive.mined_style import check_with_transcription, read_mined

            mined_path = out / "mined.jsonl"
            if (
                "align" not in stages
                and cache_path.is_file()
                and mined_path.is_file()
                and cache_path.stat().st_mtime > mined_path.stat().st_mtime
            ):
                print(
                    f"warning: {cache_path.name} is newer than {mined_path.name}; "
                    "re-run with 'align' in --stages to include new judge readings",
                    file=sys.stderr,
                )
            records = read_mined(mined_path)
            checked = None
            if tr_data is not None:
                tr_lines, tr_texts, tr_skip = tr_data
                if tr_lines:
                    records, checked = check_with_transcription(records, tr_lines, tr_texts, tr_skip)
                    print(f"transcription check ({args.transcriptions.name}): {checked}", file=sys.stderr)
            report = build_mined_pack(records, name, report_dir=out)
            if checked is not None:
                report["transcription_check"] = checked
                (out / "pack_report.json").write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n",
                                                      encoding="utf-8")
        if "review" in stages:
            write_review(name, out / "review")

    # 6. Text lines.
    if "lines" in stages:
        from deepcursive.notes import write_text_lines

        write_text_lines(page_strokes, seg, out / "lines")
    return 0


if __name__ == "__main__":
    sys.exit(main())
