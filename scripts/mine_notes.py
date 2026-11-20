#!/usr/bin/env python
"""Mine a reMarkable export of lecture notes: formula symbols and text lines.

    python scripts/mine_notes.py --pdf data/raw/tinf.pdf --out data/tinf [--name tinf]

Stages (each writes into ``--out``; the judge's readings are cached, so a
rerun only reads new chunks):

1. ``segments.json``: chunks of every page (text / formula / diagram / dot);
2. ``judge.jsonl``: LaTeX read by TexTeller (CPU, ``.venv-eval``) for every
   formula chunk;
3. ``mined.jsonl``: aligned symbols (:mod:`deepcursive.symbol_mining`) and
   ``alignment.json`` (per formula: status and reason);
4. (optional) symbols a human transcription of their line contradicts are
   dropped (``--transcription``, ``--lines``);
   the style pack ``<data>/styles/NAME`` and the review sheets
   ``review/`` (:mod:`deepcursive.mined_style`);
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

from deepcursive.latexnorm import canonicalize  # noqa: E402
from deepcursive.notes import FORMULA, TEXT, segment_page  # noqa: E402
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
    ap.add_argument("--pdf", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--name", default="tinf", help="style pack name")
    ap.add_argument("--pages", default="", help="e.g. 1-5,9 (default: all)")
    ap.add_argument("--eval-python", default=None, help="python of .venv-eval (default: DEEPCURSIVE_EVAL_PYTHON)")
    ap.add_argument("--max-tokens", type=int, default=200)
    ap.add_argument("--no-judge", action="store_true", help="only use cached readings")
    ap.add_argument("--lines", type=Path, default=None,
                    help="written lines (JSON list of id/page/bbox) for the transcription check "
                         "(default: OUT/retci.json if it exists)")
    ap.add_argument("--transcription", type=Path, default=None,
                    help="human transcription {lines: {id: text}, skip: [id]}: symbols it contradicts are "
                         "dropped (default: OUT/transkripcija.json if it exists)")
    ap.add_argument("--stages", default="segment,judge,align,pack,review",
                    help="comma list; add 'lines' to also cut text lines (off by default)")
    args = ap.parse_args(argv)
    stages = set(args.stages.split(","))
    out = args.out
    out.mkdir(parents=True, exist_ok=True)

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
            if c.kind in (FORMULA, TEXT):  # text too: the judge is a second opinion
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

    # 3. Alignment.
    if "align" in stages:
        from deepcursive.mined_style import mine_alignments

        formulas = []
        for r in seg:
            if r["kind"] in (FORMULA, TEXT) and r.get("key") in readings:
                st = page_strokes[r["page"] - 1]
                formulas.append({
                    "id": f"p{r['page']:02d}-c{r['chunk']:03d}",
                    "page": r["page"], "bbox": r["bbox"], "unit": r["unit"], "kind": r["kind"],
                    "latex": readings[r["key"]],
                    "strokes": [st[i] for i in r["strokes"]],
                })
        mine_alignments(formulas, out)

    # 4./5. Pack and review sheets.
    if "pack" in stages or "review" in stages:
        from deepcursive.mined_style import build_mined_pack, write_review

        if "pack" in stages:
            from deepcursive.mined_style import check_with_transcription, read_mined

            records = read_mined(out / "mined.jsonl")
            lines_path = args.lines or out / "retci.json"
            tr_path = args.transcription or out / "transkripcija.json"
            checked = None
            if lines_path.is_file() and tr_path.is_file():
                tr = json.loads(tr_path.read_text(encoding="utf-8"))
                lines = json.loads(lines_path.read_text(encoding="utf-8"))
                records, checked = check_with_transcription(records, lines, tr.get("lines", {}), tr.get("skip", []))
                print(f"transcription check ({tr_path.name}): {checked}", file=sys.stderr)
            report = build_mined_pack(records, args.name, report_dir=out)
            if checked is not None:
                report["transcription_check"] = checked
                (out / "pack_report.json").write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n",
                                                      encoding="utf-8")
        if "review" in stages:
            write_review(args.name, out / "review")

    # 6. Text lines.
    if "lines" in stages:
        from deepcursive.notes import write_text_lines

        write_text_lines(page_strokes, seg, out / "lines")
    return 0


if __name__ == "__main__":
    sys.exit(main())
