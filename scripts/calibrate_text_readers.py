#!/usr/bin/env python3
"""Calibrate handwritten-text readers for Group 3 on real, transcribed lines.

Reads the owner's segmented lines (``retci.json``: strokes per line) and their
checked transcriptions (``transkripcija.json``: ``{"lines": {id: text},
"skip": [...]}``) from ``$DEEPCURSIVE_DATA`` (``tinf/`` and every
``biljeske/<doc>/``; duplicated folders are read once), keeps the *prose*
lines (no formula symbols, mostly letters), rasterizes them with each
reader's calibrated settings, and reports character CER and errors on
``č ć đ š ž`` per reader and for the combination "Vision for the line, Qwen
for the diacritics".

A reader is usable for Group 3 when its CER is at most ``--usable-cer``
(decision 2026-11-20-eval-dokumenta: 0.15).

Nothing read here leaves the machine; results go to ``--out`` (default
``outputs/doc-eval/calibration``), which is outside git.

Example:
    DEEPCURSIVE_DATA=.../data .venv/bin/python scripts/calibrate_text_readers.py \
        --per-doc 50 --readers vision qwen
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import time
from pathlib import Path

import numpy as np

_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from deepcursive.doceval.readability import (  # noqa: E402
    aggregate_text,
    build_text_reader,
    merge_diacritics,
    score_text,
)
from deepcursive.paths import REPO_ROOT, data_dir  # noqa: E402

MATH_CHARS = frozenset("=^_\\{}<>|∑∫√≤≥≠→←·×÷∈∀∃∞")
USABLE_CER = 0.15


def is_prose(text: str) -> bool:
    letters = sum(ch.isalpha() for ch in text)
    visible = sum(not ch.isspace() for ch in text)
    return letters >= 4 and not (set(text) & MATH_CHARS) and letters / max(1, visible) >= 0.7


def discover_docs(root: Path) -> dict[str, Path]:
    """``{name: folder}`` of folders holding ``retci.json`` + ``transkripcija.json`` (deduplicated by content)."""
    cands = [root / "tinf"] + sorted(p for p in (root / "biljeske").glob("*") if p.is_dir())
    seen: set[str] = set()
    out: dict[str, Path] = {}
    for folder in cands:
        r, t = folder / "retci.json", folder / "transkripcija.json"
        if not (r.is_file() and t.is_file()):
            continue
        digest = hashlib.sha256(r.read_bytes()).hexdigest()
        if digest in seen:
            continue
        seen.add(digest)
        out[folder.name] = folder
    return out


def load_prose_lines(folder: Path) -> list[dict]:
    lines = {x["id"]: x for x in json.loads((folder / "retci.json").read_text(encoding="utf-8"))}
    tr = json.loads((folder / "transkripcija.json").read_text(encoding="utf-8"))
    texts = tr.get("lines", {})
    skip = set(tr.get("skip", []))
    out = []
    for lid, text in texts.items():
        text = str(text).replace("$", "")  # inline-math markers are not ink
        if lid in skip or lid not in lines or not is_prose(text):
            continue
        strokes = [np.asarray(s, dtype=np.float32)[:, :2] for s in lines[lid]["strokes"] if len(s) > 0]
        if strokes:
            out.append({"id": lid, "text": text, "strokes": strokes})
    return out


def summarize(name: str, refs: list[str], preds: list[str]) -> dict:
    agg = aggregate_text([score_text(r, p) for r, p in zip(refs, preds)])
    return {
        "reader": name,
        "lines": agg.count,
        "chars": agg.ref_chars,
        "cer": agg.cer,
        "mean_cer": agg.mean_cer,
        "exact": agg.exact,
        "diacritics": agg.diacritics,
        "diacritic_errors": agg.diacritic_errors,
        "diacritic_error_rate": agg.diacritic_error_rate,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--per-doc", type=int, default=50, help="random prose lines per document (0 = all)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--readers", nargs="+", default=["vision", "qwen"], choices=["vision", "qwen"])
    ap.add_argument("--usable-cer", type=float, default=USABLE_CER)
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "outputs" / "doc-eval" / "calibration")
    args = ap.parse_args(argv)

    root = data_dir()
    docs = discover_docs(root)
    if not docs:
        print(f"error: no transcribed lines under {root}", file=sys.stderr)
        return 2
    rng = random.Random(args.seed)
    sample: list[dict] = []
    for name, folder in docs.items():
        lines = load_prose_lines(folder)
        rng.shuffle(lines)
        chosen = lines if args.per_doc <= 0 else lines[: args.per_doc]
        for ln in chosen:
            ln["doc"] = name
        sample.extend(chosen)
        print(f"{name}: {len(lines)} prose lines, using {len(chosen)}")
    refs = [ln["text"] for ln in sample]
    items = [ln["strokes"] for ln in sample]

    preds: dict[str, list[str]] = {}
    timing: dict[str, float] = {}
    for rname in args.readers:
        reader, reason = build_text_reader(rname)
        if reader is None:
            print(f"{rname}: unavailable — {reason}", file=sys.stderr)
            continue
        t0 = time.monotonic()
        try:
            preds[reader.name] = reader.read_strokes(items)
        finally:
            close = getattr(reader, "close", None)
            if callable(close):
                close()
        timing[reader.name] = (time.monotonic() - t0) / max(1, len(items))
        print(f"{reader.name}: {timing[reader.name]:.2f} s/line")
    if "vision-cs" in preds and "qwen3vl" in preds:
        preds["vision-cs+qwen3vl"] = [merge_diacritics(v, q) for v, q in zip(preds["vision-cs"], preds["qwen3vl"])]

    results = {"usable_cer": args.usable_cer, "seed": args.seed, "per_doc": args.per_doc,
               "docs": {n: sum(1 for ln in sample if ln["doc"] == n) for n in docs},
               "readers": {}, "seconds_per_line": timing}
    for rname, pr in preds.items():
        overall = summarize(rname, refs, pr)
        per_doc = {
            n: summarize(rname, [r for r, ln in zip(refs, sample) if ln["doc"] == n],
                         [p for p, ln in zip(pr, sample) if ln["doc"] == n])
            for n in docs
        }
        overall["usable"] = overall["cer"] is not None and overall["cer"] <= args.usable_cer
        results["readers"][rname] = {"overall": overall, "per_doc": per_doc}

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "calibration.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    (args.out / "predictions.jsonl").write_text(
        "".join(json.dumps({"doc": ln["doc"], "id": ln["id"], "ref": ln["text"],
                            **{k: v[i] for k, v in preds.items()}}, ensure_ascii=False) + "\n"
                for i, ln in enumerate(sample)),
        encoding="utf-8",
    )
    print("\n| čitač | redaka | CER | srednji CER | greške č ć đ š ž | upotrebljiv (≤ %.2f) |" % args.usable_cer)
    print("|---|---|---|---|---|---|")
    for rname, res in results["readers"].items():
        o = res["overall"]
        dr = "—" if o["diacritic_error_rate"] is None else f"{o['diacritic_errors']}/{o['diacritics']} ({o['diacritic_error_rate']:.3f})"
        print(f"| {rname} | {o['lines']} | {o['cer']:.4f} | {o['mean_cer']:.4f} | {dr} | {'da' if o['usable'] else 'ne'} |")
    for rname, res in results["readers"].items():
        print(f"{rname} po dokumentu: " + ", ".join(
            f"{n} {v['cer']:.3f}" for n, v in res["per_doc"].items() if v["cer"] is not None))
    print(f"\nWrote {args.out / 'calibration.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
