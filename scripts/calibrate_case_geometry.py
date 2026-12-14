#!/usr/bin/env python3
"""Calibrate the case-geometry check for same-shape letters (``c o s v w x z č ć š ž``).

Lets the connected-text model (Scrawler) write a few hundred short segments
that contain the ambiguous letters in both cases in realistic positions
(word-initial and mid-word lowercase, sentence-initial uppercase, uppercase in
names and abbreviations; Croatian and English) and saves the raw ink
(``raw.json``). Then, for every sample the model's own recogniser reads
correctly (ignoring case for the ambiguous letters), it measures every
ambiguous letter with ``measure_ambiguous_letters`` and reports:

* the body height of segments with >= 3 reference letters by segment length
  (the backend's ``case_body_height`` prior should match the short ones),
* percentiles, AUC and a threshold sweep of ``rise`` (the measure the check
  uses) and ``full`` (the measure used before calibration), separately for
  segments with >= 3 and < 3 reference letters,
* false-rejection and flip-catch rates of the active rule
  (``AMBIGUOUS_LOWER_MAX_RATIO``, ``AMBIGUOUS_UPPER_MIN_RATIO``) and per letter.

Requires Scrawler and its weights plus an installed text style
(``$DEEPCURSIVE_DATA/styles/<style>``) unless ``--from-raw`` re-measures saved
ink. Nothing personal leaves the machine; ``--out`` should be outside git.

Example:
    .venv/bin/python scripts/calibrate_case_geometry.py --style zebornito \\
        --segments 600 --samples 2 --out outputs/text-render/case-geometry
    .venv/bin/python scripts/calibrate_case_geometry.py \\
        --from-raw outputs/text-render/case-geometry/raw.json --out outputs/text-render/case-geometry
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np

_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from deepcursive.textmodel.backend import (  # noqa: E402
    AMBIGUOUS_LOWER_MAX_RATIO,
    AMBIGUOUS_UPPER_MIN_RATIO,
    SCRAWLER_CASE_BODY_HEIGHT,
    fold_ambiguous_case,
    measure_ambiguous_letters,
)
from deepcursive.textmodel.diacritics import fold_croatian  # noqa: E402

MEASURES = ("rise", "full")
PERCENTILES = (1, 5, 25, 50, 75, 95, 99)

# Lowercase words with the ambiguous letters word-initially and mid-word.
HR_LOWER = """
samo suma šuma žaba čovjek ćelija zvuk vrijedi varijable desnoj strani postiže nezavisne pojasa
prosječnu signal šum cilj opća osnova stvar svaki zbroj zrak vrijeme voda vidjeti ocjena odnos
sustav snaga sloboda sredina kanal nesigurnost razdiobom informacija entropija znakova vjerojatnost
ćuk šuštanje žarulja čvor ćošak šiljak željezo začuđen cesta cijena zatim zato sve sva svih
vrlo ovo ono kroz koji koja koje iznos broj nizovi ocjenjivati izvor zbog uzorak uvijek
""".split()
EN_LOWER = """
cost zero vector wave voice noise scale source system signal science score value variance
cross zone vision wise show cover cycle voice zebra crisp swift unwise
""".split()
# Words starting with an uppercase ambiguous letter (sentence-initial) and names.
HR_UPPER = """
Samo Šuma Žaba Čovjek Ćelija Zvuk Vrijedi Sustav Signal Šum Ocjena Cilj Zbroj Vrijeme Čvor Željko Ćiro
Zagreb Čakovec Šibenik Split Zadar Osijek Slavonija Varaždin Vukovar Ćuk Šime Žarko Ćorić Sanja Vlado
Zoran Vesna Cvita Olga Ozalj Zrinski Čavle Šolta Žabar
""".split()
EN_UPPER = """
Shannon Wiener Cover Zero Voice Scale Signal Source Cost Vector Wave Noise Xavier Wolfram Victor Oslo
Cambridge Zurich Stockholm Oxford Vienna Warsaw Scrawler Cox
""".split()
ABBREV = "SNR AWGN CSS OSI SVD WSS ZOH XOR CRC SOS OCR VCO WOZ ČSŠ ŽŠ CŽ".split()
LOWER_FILLER = """
je u i se na da je za od ili ako kada nije jedna svaka ima ta ovaj vrlo mali velik
a an the of and is on in to as at an are with
""".split()


def build_segments(n: int, seed: int) -> list[str]:
    """Random 1-4 word segments; every ambiguous word is seen in several contexts."""
    rng = random.Random(seed)
    lower = HR_LOWER + EN_LOWER
    upper = HR_UPPER + EN_UPPER
    segs: list[str] = []
    for w in lower:
        segs.append(w)
    for w in upper:
        segs.append(w)
    for w in ABBREV:
        segs.append(w)
    while len(segs) < n:
        kind = rng.random()
        parts: list[str] = []
        if kind < 0.45:  # lowercase in context
            parts = [rng.choice(lower) for _ in range(rng.randint(2, 4))]
        elif kind < 0.75:  # sentence-initial / name followed by lowercase
            parts = [rng.choice(upper)] + [rng.choice(lower + LOWER_FILLER) for _ in range(rng.randint(1, 3))]
        elif kind < 0.9:  # lowercase then name (uppercase mid-segment)
            parts = [rng.choice(lower + LOWER_FILLER) for _ in range(rng.randint(1, 2))] + [rng.choice(upper)]
        else:  # abbreviation in a sentence
            parts = [rng.choice(LOWER_FILLER), rng.choice(ABBREV), rng.choice(lower)]
        segs.append(" ".join(parts))
    rng.shuffle(segs)
    return segs[:n] if len(segs) > n else segs


def percentiles(vals: list[float]) -> list[float]:
    return [float(np.percentile(vals, p)) for p in PERCENTILES] if vals else [float("nan")] * len(PERCENTILES)


def separation(low: list[float], up: list[float]) -> dict:
    """AUC (P(upper > lower)) and the threshold with the lowest balanced error."""
    lo = np.asarray(low)
    hi = np.asarray(up)
    best = (1.0, float("nan"))
    for t in np.unique(np.concatenate([lo, hi])):
        balanced = 0.5 * (np.mean(lo >= t) + np.mean(hi < t))
        if balanced < best[0]:
            best = (float(balanced), float(t))
    auc = float(np.mean([(h > lo).mean() + 0.5 * (h == lo).mean() for h in hi]))
    return {"auc": auc, "best_balanced_error": best[0], "best_threshold": best[1]}


def rule_rates(low: list[float], up: list[float], lower_max: float, upper_min: float) -> dict:
    """Per-letter rates of a rule.

    ``*_rejected`` are false rejections of correctly labelled letters; a case
    flip makes a letter of one case look like the other, so ``*_flip_caught``
    is the share of the *other* case's distribution that the rule rejects.
    """
    lo = np.asarray(low)
    hi = np.asarray(up)
    return {
        "lower_rejected": float(np.mean(lo > lower_max)) if len(lo) else float("nan"),
        "upper_rejected": float(np.mean(hi < upper_min)) if len(hi) else float("nan"),
        "upper_flip_caught": float(np.mean(hi > lower_max)) if len(hi) else float("nan"),
        "lower_flip_caught": float(np.mean(lo < upper_min)) if len(lo) else float("nan"),
    }


def measure_samples(samples: list[dict], rec_known: set[str] | None, body_prior: float) -> tuple[list[dict], int]:
    """Rows for every ambiguous letter of every sample the recogniser read correctly (case aside)."""
    rows: list[dict] = []
    read_ok = 0
    for s in samples:
        seg, hyp = s["segment"], s["hyp"]
        folded_target, _ = fold_croatian(seg, known_chars=rec_known)
        # same content test as the engine, but ambiguous letters ignore case
        if fold_ambiguous_case(" ".join(hyp.split())) != fold_ambiguous_case(" ".join(folded_target.split())):
            continue
        read_ok += 1
        ms = measure_ambiguous_letters(
            np.asarray(s["deltas"], dtype=np.float32),
            s["rendered_text"],
            s["durations"],
            seg,
            recognizer_known_chars=rec_known,
            body_prior=body_prior,
        )
        hyp_c = " ".join(hyp.split())
        for m in ms or []:
            hc = hyp_c[m.index] if m.index < len(hyp_c) else ""
            rows.append(
                {
                    "segment": seg,
                    "seed": s["seed"],
                    "index": m.index,
                    "char": m.char,
                    "is_upper": m.is_upper,
                    "rise": m.rise,
                    "full": m.full,
                    "n_ref": m.n_ref,
                    "body": m.body,
                    "length": len(" ".join(s["rendered_text"].split())),
                    # the recogniser's own case reading: a weak label, used only to show label noise
                    "hyp_agrees": hc.isupper() == m.is_upper if hc else None,
                }
            )
    return rows, read_ok


def histogram_png(rows: list[dict], out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    subsets = (("n_ref >= 3", [r for r in rows if r["n_ref"] >= 3]), ("n_ref < 3", [r for r in rows if r["n_ref"] < 3]))
    fig, axes = plt.subplots(len(subsets), len(MEASURES), figsize=(5 * len(MEASURES), 3.6 * len(subsets)))
    for row_axes, (name, sub) in zip(axes, subsets):
        for ax, m in zip(row_axes, MEASURES):
            low = [r[m] for r in sub if not r["is_upper"]]
            up = [r[m] for r in sub if r["is_upper"]]
            if not low or not up:
                continue
            hi = max(float(np.percentile(low + up, 99.5)), 1.0)
            bins = np.linspace(0, hi, 60)
            ax.hist(low, bins=bins, alpha=0.6, label=f"lowercase (n={len(low)})", color="tab:blue", density=True)
            ax.hist(up, bins=bins, alpha=0.6, label=f"uppercase (n={len(up)})", color="tab:red", density=True)
            if m == "rise":
                ax.axvline(AMBIGUOUS_LOWER_MAX_RATIO, color="tab:blue", ls="--")
                ax.axvline(AMBIGUOUS_UPPER_MIN_RATIO, color="tab:red", ls="--")
            ax.set_title(f"{m}, {name}")
            ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    plt.close(fig)


def write_report(rows: list[dict], meta: dict, out: Path) -> None:
    lo_max, up_min = AMBIGUOUS_LOWER_MAX_RATIO, AMBIGUOUS_UPPER_MIN_RATIO
    lines = [
        "# Case geometry calibration",
        "",
        f"- style: `{meta['style']}`, model: `{meta['model']}`, seed {meta['seed']}",
        f"- segments written: {meta['segments']}, samples: {meta['samples']}, "
        f"read correctly by the recogniser (case-insensitive for ambiguous letters): {meta['read_ok']}",
        f"- ambiguous letters measured: {len(rows)} "
        f"({sum(not r['is_upper'] for r in rows)} lowercase, {sum(r['is_upper'] for r in rows)} uppercase), "
        f"{sum(r['n_ref'] < 3 for r in rows)} of them in segments with < 3 reference letters",
        f"- body prior: {meta['body_prior']:.3f} model units; active rule: lowercase rise <= {lo_max:.2f}, "
        f"uppercase rise >= {up_min:.2f}",
        "- labels are the *requested* case; the model sometimes writes the other case, so both tails "
        "contain real case errors (column `hyp agrees` = recogniser read the requested case)",
        "",
    ]
    seg_bodies = {(r["segment"], r["seed"]): (r["length"], r["body"]) for r in rows if r["n_ref"] >= 3}
    if seg_bodies:
        lines += [
            "## Body height by segment length (segments with >= 3 reference letters, model units)",
            "",
            "The model writes short segments larger. The prior only matters for segments with < 3 reference",
            "letters, which are short, so it should match the short buckets here (and the `< 3` distributions",
            "below should match the `>= 3` ones).",
            "",
            "| characters | segments | p25 | p50 | p75 |",
            "|---|---|---|---|---|",
        ]
        for lo, hi in ((1, 9), (9, 13), (13, 20), (20, 1000)):
            v = [b for n, b in seg_bodies.values() if lo <= n < hi]
            if v:
                lines.append(
                    f"| {lo}-{hi - 1 if hi < 1000 else ''} | {len(v)} | {np.percentile(v, 25):.3f} "
                    f"| {np.median(v):.3f} | {np.percentile(v, 75):.3f} |"
                )
        allv = [b for _, b in seg_bodies.values()]
        lines += ["", f"Coefficient of variation over all segments: {np.std(allv) / np.mean(allv):.2f}.", ""]
    subsets = (
        ("all letters", rows),
        ("segments with >= 3 reference letters", [r for r in rows if r["n_ref"] >= 3]),
        ("segments with < 3 reference letters", [r for r in rows if r["n_ref"] < 3]),
    )
    for name, sub in subsets:
        lines += [f"## {name}", ""]
        for m in MEASURES:
            low = [r[m] for r in sub if not r["is_upper"]]
            up = [r[m] for r in sub if r["is_upper"]]
            if not low or not up:
                continue
            st = separation(low, up)
            lines += [
                f"### {m} (lowercase n={len(low)}, uppercase n={len(up)})",
                "",
                "| target | " + " | ".join(f"p{p}" for p in PERCENTILES) + " |",
                "|---|" + "---|" * len(PERCENTILES),
                "| lowercase | " + " | ".join(f"{v:.2f}" for v in percentiles(low)) + " |",
                "| uppercase | " + " | ".join(f"{v:.2f}" for v in percentiles(up)) + " |",
                "",
                f"- AUC {st['auc']:.4f}; best single threshold {st['best_threshold']:.2f} "
                f"(balanced error {100 * st['best_balanced_error']:.1f} %)",
            ]
            if m == "rise":
                rr = rule_rates(low, up, lo_max, up_min)
                clean_lo = [r[m] for r in sub if not r["is_upper"] and r["hyp_agrees"]]
                clean_up = [r[m] for r in sub if r["is_upper"] and r["hyp_agrees"]]
                cr = rule_rates(clean_lo, clean_up, lo_max, up_min)
                lo_rows = [r for r in sub if not r["is_upper"]]
                tie = float(
                    np.mean([r[m] > lo_max or (r["hyp_agrees"] is False and r[m] > up_min) for r in lo_rows])
                )
                lines += [
                    f"- active rule: lowercase falsely rejected {100 * rr['lower_rejected']:.1f} % "
                    f"({100 * cr['lower_rejected']:.1f} % where the recogniser agrees), uppercase falsely rejected "
                    f"{100 * rr['upper_rejected']:.1f} % ({100 * cr['upper_rejected']:.1f} %); a lowercase target "
                    f"written like a capital is caught {100 * cr['upper_flip_caught']:.1f} %, a capital written "
                    f"like lowercase {100 * cr['lower_flip_caught']:.1f} %",
                    f"- with the recogniser tie-break (lowercase above {up_min:.2f} read as a capital is rejected): "
                    f"lowercase falsely rejected {100 * tie:.1f} %",
                ]
            lines.append("")
        if sub:
            lines += [
                "Threshold sweep on `rise` (per-letter rates, all labels):",
                "",
                "| lowercase max | lowercase falsely rejected | capital-sized letters caught "
                "| uppercase min | uppercase falsely rejected | lowercase-sized letters caught |",
                "|---|---|---|---|---|---|",
            ]
            low = [r["rise"] for r in sub if not r["is_upper"]]
            up = [r["rise"] for r in sub if r["is_upper"]]
            for lm, um in zip((1.5, 1.55, 1.6, 1.65, 1.7, 1.75, 1.8), (1.2, 1.25, 1.3, 1.35, 1.4, 1.45, 1.5)):
                rr = rule_rates(low, up, lm, um)
                lines.append(
                    f"| {lm:.2f} | {100 * rr['lower_rejected']:.1f} % | {100 * rr['upper_flip_caught']:.1f} % "
                    f"| {um:.2f} | {100 * rr['upper_rejected']:.1f} % | {100 * rr['lower_flip_caught']:.1f} % |"
                )
            lines.append("")
    lines += ["## Per letter (`rise`, segments with >= 3 reference letters)", ""]
    lines += ["| letter | n | p5 | p50 | p95 | p99 | rejected by the active rule |", "|---|---|---|---|---|---|---|"]
    ref_rows = [r for r in rows if r["n_ref"] >= 3]
    for ch in sorted({r["char"] for r in ref_rows}):
        v = np.asarray([r["rise"] for r in ref_rows if r["char"] == ch])
        rej = np.mean(v < up_min) if ch.isupper() else np.mean(v > lo_max)
        lines.append(
            f"| {ch} | {len(v)} | {np.percentile(v, 5):.2f} | {np.median(v):.2f} | {np.percentile(v, 95):.2f} "
            f"| {np.percentile(v, 99):.2f} | {100 * rej:.1f} % |"
        )
    lines += ["", "Histogram: `calibration.png`; rows: `calibration.json`; raw ink: `raw.json`.", ""]
    out.write_text("\n".join(lines), encoding="utf-8")


def generate(args: argparse.Namespace) -> dict:
    """Write the calibration segments with Scrawler and return the raw samples."""
    from deepcursive.textmodel.backend import ScrawlerBackend
    from deepcursive.textmodel.style_store import load_text_style

    style = load_text_style(args.style)
    ckpt = style.checkpoint if (style.checkpoint and style.checkpoint.is_file()) else None
    backend = ScrawlerBackend(device=args.device, checkpoint=ckpt)
    ref_line = style.primary_line
    ref_deltas = style.primary_deltas()
    known = backend.known_chars

    segs = build_segments(args.segments, args.seed)
    items = [(seg, args.seed * 100_003 + 17 * i + k) for i, seg in enumerate(segs) for k in range(args.samples)]
    samples: list[dict] = []
    t0 = time.time()
    for b in range(0, len(items), args.batch):
        chunk = items[b : b + args.batch]
        model_items = [(fold_croatian(seg, known_chars=known)[0], seed) for seg, seed in chunk]
        try:
            raws = backend.generate_batch(model_items, ref_deltas, ref_line.text, attempts=1)
        except ValueError as exc:
            print(f"skip batch {b}: {exc}", flush=True)
            continue
        for (seg, seed), raw in zip(chunk, raws):
            samples.append(
                {
                    "segment": seg,
                    "seed": seed,
                    "hyp": raw.recognized_text or "",
                    "rendered_text": raw.rendered_text,
                    "durations": [int(d) for d in raw.durations],
                    "deltas": np.round(np.asarray(raw.deltas, dtype=np.float64), 5).tolist(),
                }
            )
        print(f"{min(b + args.batch, len(items))}/{len(items)} samples, {time.time() - t0:.0f} s", flush=True)
    rec_known = backend.recognizer_known_chars
    meta = {
        "style": args.style,
        "model": backend.model_version,
        "seed": args.seed,
        "segments": len(segs),
        "samples": len(items),
        "seconds": time.time() - t0,
        "recognizer_known_chars": sorted(rec_known) if rec_known is not None else None,
        "body_prior": float(getattr(backend, "case_body_height", SCRAWLER_CASE_BODY_HEIGHT)),
    }
    return {"meta": meta, "samples": samples}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--style", default="zebornito")
    ap.add_argument("--segments", type=int, default=400)
    ap.add_argument("--samples", type=int, default=2, help="independent samples (seeds) per segment")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--from-raw", type=Path, default=None, help="re-measure a saved raw.json instead of generating")
    ap.add_argument("--body-prior", type=float, default=None, help="override the body prior (model units)")
    ap.add_argument("--out", type=Path, default=Path("outputs/text-render/case-geometry"))
    args = ap.parse_args()

    out: Path = args.out
    out.mkdir(parents=True, exist_ok=True)
    if args.from_raw is not None:
        raw = json.loads(args.from_raw.read_text(encoding="utf-8"))
    else:
        raw = generate(args)
        (out / "raw.json").write_text(json.dumps(raw, ensure_ascii=False), encoding="utf-8")
    meta = dict(raw["meta"])
    rk = meta.get("recognizer_known_chars")
    rec_known = set(rk) if rk is not None else None
    meta["body_prior"] = float(args.body_prior if args.body_prior is not None else meta.get("body_prior", SCRAWLER_CASE_BODY_HEIGHT))
    rows, meta["read_ok"] = measure_samples(raw["samples"], rec_known, meta["body_prior"])
    (out / "calibration.json").write_text(json.dumps({"meta": meta, "rows": rows}, ensure_ascii=False), encoding="utf-8")
    write_report(rows, meta, out / "calibration.md")
    histogram_png(rows, out / "calibration.png")
    print(f"wrote {out / 'calibration.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
