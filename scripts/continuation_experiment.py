"""Style continuation experiment: does the model continue a human prefix in its style?

For each dev-set formula with at least 4 strokes the human ink is normalized
and encoded with the checkpoint's own codec, cut at the pen-up boundary
closest to 50 % of its ink tokens, and the model is forced through the first
half and samples the rest. Conditions:

    own        human prefix as is
    shear-15   whole ink sheared to lean 15 deg LEFT, then cut
    shear+15   whole ink sheared to lean 15 deg RIGHT, then cut
               (x' = x - tan(angle) * y, y down, after normalization)
    scale0.75  prefix strokes scaled x0.75 about their centre (after normalization)
    scale1.33  same, x1.33
    unprimed   no prefix (plain sampling)

Slant (deg from vertical, + = right) and size (median stroke height, model
units) are measured on the continuation only. Everything is measured on
codec-decoded strokes, the human halves included, so quantization affects
all of them alike. If the model extends the last prefix stroke instead of
starting a new one, that extension is not counted as continuation.

Usage::

    DEEPCURSIVE_DATA=... .venv/bin/python scripts/continuation_experiment.py \\
        --checkpoint data/runs/<run>/best.pt --out outputs/continuation/<run>

Runs on CPU by default. Never runs a recognition judge.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

# Allow direct execution without an editable install or PYTHONPATH=src.
_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from deepcursive.eval.continuation import (
    BOS,
    bootstrap_ci,
    generate_with_prefix,
    half_cut,
    prefix_tokens,
    scale_strokes,
    shear_slope,
    shear_strokes,
    size_units,
    slant_deg,
    spearman,
    stroke_starts,
)
from deepcursive.eval.runner import load_eval_formulas
from deepcursive.eval.sets import load_eval_set
from deepcursive.model.inkcode import EOS, normalize
from deepcursive.model.train import load_checkpoint_model

SHEAR = 15.0
SCALES = (0.75, 1.33)
CONDITIONS = ("own", "shear-15", "shear+15", "scale0.75", "scale1.33", "unprimed")
MIN_STROKES = 4


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True, type=Path)
    p.add_argument("--set", default="eval/formula_devset.txt", type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--limit", type=int, default=None, help="use only the first N set items")
    p.add_argument("--device", default="cpu")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--max-len", type=int, default=1024)
    p.add_argument("--no-seen-split", action="store_true", help="skip the seen/unseen-in-train breakdown")
    return p.parse_args()


def finite(x: float) -> bool:
    return x is not None and math.isfinite(x)


def nan_to_none(obj):
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: nan_to_none(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [nan_to_none(v) for v in obj]
    return obj


def prepare_items(formulas, codec, vocab, model, max_len):
    """Normalized strokes, cut and prefixes per usable formula; skip reasons."""
    items, skipped = [], {}
    max_latex = int(model.config.max_latex_len)
    for f in formulas:
        reason = None
        strokes, _ = normalize(f.strokes)
        if len(strokes) < MIN_STROKES:
            reason = "fewer_than_4_strokes"
        elif vocab.unknown_tokens(f.label):
            reason = "unknown_latex_tokens"
        elif len(vocab.encode(f.label)) > max_latex:
            reason = "latex_too_long"
        if reason is None:
            own = [int(t) for t in codec.encode(strokes)]
            k = half_cut(own, codec)
            if k < 1:
                reason = "no_cut"
        if reason is None:
            prefixes = {
                "own": prefix_tokens(strokes[:k], codec),
                "shear-15": prefix_tokens(shear_strokes(strokes, -SHEAR)[:k], codec),
                "shear+15": prefix_tokens(shear_strokes(strokes, SHEAR)[:k], codec),
                "scale0.75": prefix_tokens(scale_strokes(strokes[:k], SCALES[0]), codec),
                "scale1.33": prefix_tokens(scale_strokes(strokes[:k], SCALES[1]), codec),
                "unprimed": [BOS],
            }
            if max(len(p) for p in prefixes.values()) >= max_len - 1:
                reason = "prefix_too_long"
        if reason is not None:
            skipped[reason] = skipped.get(reason, 0) + 1
            continue
        items.append(
            {"sample_id": f.sample_id, "quartile": f.quartile, "label": f.label, "own_tokens": own, "k": k, "prefixes": prefixes}
        )
    return items, skipped


def split_decoded(tokens, prefix, codec):
    """(prefix strokes, continuation strokes) of a full token row."""
    head = codec.decode(prefix)
    full = codec.decode(tokens)
    return head, full[len(head):]


def unprimed_halves(tokens, codec):
    """Cut a free sample with the same 50 % rule; (first, second) halves."""
    k = half_cut(tokens, codec)
    if k < 1:
        return codec.decode(tokens), []
    cut = stroke_starts(tokens, codec)[k]
    return split_decoded(tokens, tokens[:cut], codec)


def run_generation(model, vocab, items, args):
    """Token rows per condition per item, plus wall time."""
    out = {c: [None] * len(items) for c in CONDITIONS}
    device = next(model.parameters()).device
    t0 = time.perf_counter()
    for ci, cond in enumerate(CONDITIONS):
        for bi, start in enumerate(range(0, len(items), args.batch_size)):
            chunk = items[start : start + args.batch_size]
            rows = [vocab.encode(it["label"]) for it in chunk]
            latex = torch.zeros(len(rows), max(map(len, rows)), dtype=torch.long)
            for i, row in enumerate(rows):
                latex[i, : len(row)] = torch.tensor(row)
            gen = torch.Generator().manual_seed(args.seed + ci * 100003 + bi)
            tokens = generate_with_prefix(
                model,
                latex.to(device),
                [it["prefixes"][cond] for it in chunk],
                max_len=args.max_len,
                temperature=args.temperature,
                top_p=args.top_p,
                generator=gen,
            )
            for i, row in enumerate(tokens):
                out[cond][start + i] = row
        print(f"  {cond}: done ({time.perf_counter() - t0:.0f}s)", flush=True)
    return out, time.perf_counter() - t0


def measure(items, generated, codec):
    rows = []
    for idx, it in enumerate(items):
        row = {"sample_id": it["sample_id"], "quartile": it["quartile"], "label": it["label"], "prefix_strokes": it["k"]}
        own_head, own_tail = split_decoded(it["own_tokens"], it["prefixes"]["own"], codec)
        row["human_first"] = {"slant": slant_deg(own_head), "size": size_units(own_head)}
        row["human_second"] = {"slant": slant_deg(own_tail), "size": size_units(own_tail)}
        for cond in CONDITIONS:
            tokens = generated[cond][idx]
            finished = EOS in tokens
            if cond == "unprimed":
                head, tail = unprimed_halves(tokens, codec)
            else:
                head, tail = split_decoded(tokens, it["prefixes"][cond], codec)
            row[cond] = {
                "eos": finished,
                "n_tokens": len(tokens),
                "prefix_tokens": len(it["prefixes"][cond]),
                "prefix_slant": slant_deg(head),
                "prefix_size": size_units(head),
                "cont_strokes": len(tail),
                "slant": slant_deg(tail),
                "size": size_units(tail),
            }
        rows.append(row)
    return rows


def mean_ci(values, seed):
    v = [x for x in values if finite(x)]
    if not v:
        return {"mean": float("nan"), "ci95": [float("nan"), float("nan")], "n": 0}
    return {"mean": float(np.mean(v)), "ci95": list(bootstrap_ci(v, seed=seed)), "n": len(v)}


def summarize(rows, seed):
    applied = (-SHEAR, 0.0, SHEAR)
    conds = ("shear-15", "own", "shear+15")
    shear_rows = [r for r in rows if all(finite(r[c]["slant"]) for c in conds)]
    cont_slopes = [shear_slope(applied, [r[c]["slant"] for c in conds]) for r in shear_rows]
    prefix_slopes = [shear_slope(applied, [r[c]["prefix_slant"] for c in conds]) for r in shear_rows]
    shear = {
        "n": len(shear_rows),
        "mean_cont_slant": {c: float(np.mean([r[c]["slant"] for r in shear_rows])) if shear_rows else float("nan") for c in conds},
        "slope": mean_ci(cont_slopes, seed),
        "prefix_slope_reference": mean_ci(prefix_slopes, seed + 1),
    }

    lo, hi = "scale0.75", "scale1.33"
    scale_rows = [r for r in rows if finite(r[lo]["size"]) and finite(r[hi]["size"]) and r[lo]["size"] > 0]
    log_ratio = [math.log(r[hi]["size"] / r[lo]["size"]) for r in scale_rows]
    log_prefix = [
        math.log(r[hi]["prefix_size"] / r[lo]["prefix_size"])
        for r in scale_rows
        if finite(r[hi]["prefix_size"]) and finite(r[lo]["prefix_size"]) and r[lo]["prefix_size"] > 0
    ]

    def geo(values, s):
        if not values:
            return {"ratio": float("nan"), "ci95": [float("nan"), float("nan")], "n": 0}
        a, b = bootstrap_ci(values, seed=s)
        return {"ratio": math.exp(float(np.mean(values))), "ci95": [math.exp(a), math.exp(b)], "n": len(values)}

    scale = {
        "n": len(scale_rows),
        "mean_cont_size": {c: float(np.mean([r[c]["size"] for r in scale_rows])) if scale_rows else float("nan") for c in (lo, "own", hi)},
        "ratio_1.33_vs_0.75": geo(log_ratio, seed + 2),
        "prefix_ratio_reference": geo(log_prefix, seed + 3),
        "full_transfer": SCALES[1] / SCALES[0],
    }

    natural = {}
    for measure_name in ("slant", "size"):
        first = [r["human_first"][measure_name] for r in rows]
        res = {}
        for name, values in (
            ("model_own", [r["own"][measure_name] for r in rows]),
            ("human_second", [r["human_second"][measure_name] for r in rows]),
            ("unprimed_second", [r["unprimed"][measure_name] for r in rows]),
        ):
            rho, n = spearman(first, values)
            res[name] = {"rho": rho, "n": n}
        natural[measure_name] = res

    eos = {c: float(np.mean([r[c]["eos"] for r in rows])) if rows else float("nan") for c in CONDITIONS}
    return {"n_formulas": len(rows), "shear": shear, "scale": scale, "natural": natural, "eos_share": eos}


def seen_split(rows):
    """Canonical labels seen in MathWriting train (cached index), or a reason."""
    try:
        from deepcursive.eval.controls import load_or_build_train_index
        from deepcursive.latexnorm import canonicalize
    except Exception as exc:  # pragma: no cover
        return None, f"import failed: {exc}"
    index = load_or_build_train_index()
    if not index.available:
        return None, index.reason
    return {r["sample_id"]: canonicalize(r["label"]) in index.canonical_labels for r in rows}, None


def fmt(x, digits=2):
    return "–" if not finite(x) else f"{x:.{digits}f}"


def ci(c, digits=2):
    return f"[{fmt(c[0], digits)}, {fmt(c[1], digits)}]"


def summary_md(s, title):
    sh, sc, nat = s["shear"], s["scale"], s["natural"]
    lines = [f"### {title} (n = {s['n_formulas']})", ""]
    lines += [
        "**Prijenos nagiba** (nagib nastavka u °, + = udesno)",
        "",
        "| | −15° | 0° (own) | +15° | nagib pravca | 95 % CI | n |",
        "|---|---|---|---|---|---|---|",
        f"| nastavak modela | {fmt(sh['mean_cont_slant']['shear-15'], 1)} | {fmt(sh['mean_cont_slant']['own'], 1)} | "
        f"{fmt(sh['mean_cont_slant']['shear+15'], 1)} | {fmt(sh['slope']['mean'])} | {ci(sh['slope']['ci95'])} | {sh['n']} |",
        f"| prefiks (referenca) | | | | {fmt(sh['prefix_slope_reference']['mean'])} | {ci(sh['prefix_slope_reference']['ci95'])} | "
        f"{sh['prefix_slope_reference']['n']} |",
        "",
        "1,0 = nastavak potpuno prati prefiks, 0 = ignorira ga. Red \"prefiks\" je ista mjera na samom nametnutom prefiksu, "
        "dakle praktični maksimum koji mjera može pokazati.",
        "",
        "**Prijenos veličine** (medijan visine poteza nastavka, jedinice kodeka)",
        "",
        "| | ×0,75 | own | ×1,33 | omjer 1,33/0,75 | 95 % CI | n |",
        "|---|---|---|---|---|---|---|",
        f"| nastavak modela | {fmt(sc['mean_cont_size']['scale0.75'])} | {fmt(sc['mean_cont_size']['own'])} | "
        f"{fmt(sc['mean_cont_size']['scale1.33'])} | {fmt(sc['ratio_1.33_vs_0.75']['ratio'])} | {ci(sc['ratio_1.33_vs_0.75']['ci95'])} | "
        f"{sc['ratio_1.33_vs_0.75']['n']} |",
        f"| prefiks (referenca) | | | | {fmt(sc['prefix_ratio_reference']['ratio'])} | {ci(sc['prefix_ratio_reference']['ci95'])} | "
        f"{sc['prefix_ratio_reference']['n']} |",
        "",
        "1,77 = nastavak potpuno prati prefiks, 1,0 = ignorira ga (geometrijska sredina omjera); red \"prefiks\" je praktični maksimum mjere.",
        "",
        "**Prirodni stil** (Spearman ρ između ljudske prve polovice i …)",
        "",
        "| mjera | nastavak modela (own) | ljudska druga polovica (gornja granica) | druga polovica bez prefiksa (bazna linija) |",
        "|---|---|---|---|",
    ]
    for m, name in (("slant", "nagib"), ("size", "veličina")):
        r = nat[m]
        lines.append(
            f"| {name} | {fmt(r['model_own']['rho'])} (n={r['model_own']['n']}) | {fmt(r['human_second']['rho'])} "
            f"(n={r['human_second']['n']}) | {fmt(r['unprimed_second']['rho'])} (n={r['unprimed_second']['n']}) |"
        )
    lines += ["", "**Udio uzoraka koji dođu do EOS**", "", "| " + " | ".join(CONDITIONS) + " |", "|" + "---|" * len(CONDITIONS)]
    lines.append("| " + " | ".join(fmt(s["eos_share"][c]) for c in CONDITIONS) + " |")
    return lines


def interpretation(s):
    sh, sc = s["shear"]["slope"], s["scale"]["ratio_1.33_vs_0.75"]
    if not (finite(sh["mean"]) and finite(sc["ratio"])):
        return "Premalo valjanih formula za tumačenje."
    full = s["scale"]["full_transfer"]
    return (
        f"Uz nametnuti nagib prefiksa od ±15° nagib nastavka mijenja se u prosjeku {fmt(sh['mean'])}° po stupnju "
        f"(95 % CI {ci(sh['ci95'])}; na samom prefiksu ista mjera daje {fmt(s['shear']['prefix_slope_reference']['mean'])}, 0 = nikakav prijenos), a uz prefiks uvećan ×1,33 naspram ×0,75 "
        f"nastavak je {fmt(sc['ratio'])}× veći (CI {ci(sc['ci95'])}; prefiks {fmt(s['scale']['prefix_ratio_reference']['ratio'])}, nominalno {fmt(full)}, 1 = nikakav prijenos). "
        f"Brojke govore samo o ovom checkpointu, ovom skupu i jednom uzorku po formuli (seed {s.get('seed', 0)}), "
        "ne o tome koliko je nastavak čitljiv."
    )


def draw_examples(items, generated, rows, codec, path: Path, n=8):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    picks = list(range(min(n, len(items))))
    cols = ("shear-15", "own", "shear+15")
    titles = ("shear −15° (ulijevo)", "own", "shear +15° (udesno)")
    fig, axes = plt.subplots(len(picks), 3, figsize=(12, 1.6 * max(len(picks), 1)), squeeze=False)
    for r, idx in enumerate(picks):
        it = items[idx]
        panels = []
        for cond in cols:
            head, tail = split_decoded(generated[cond][idx], it["prefixes"][cond], codec)
            panels.append((head, tail))
        pts = [s for head, tail in panels for s in head + tail if len(s)]
        allp = np.concatenate(pts, axis=0) if pts else np.zeros((1, 2))
        lo, hi = allp.min(axis=0) - 0.2, allp.max(axis=0) + 0.2
        for c, (head, tail) in enumerate(panels):
            ax = axes[r][c]
            for s, color in [(s, "black") for s in head] + [(s, "tab:blue") for s in tail]:
                s = np.asarray(s)
                if len(s) == 1:
                    ax.plot(s[:, 0], s[:, 1], ".", color=color, markersize=2)
                else:
                    ax.plot(s[:, 0], s[:, 1], "-", color=color, linewidth=0.9)
            ax.set_xlim(lo[0], hi[0])
            ax.set_ylim(hi[1], lo[1])  # y down
            ax.set_aspect("equal")
            ax.set_xticks([])
            ax.set_yticks([])
            if r == 0:
                ax.set_title(titles[c], fontsize=9)
            if c == 0:
                ax.set_ylabel(it["sample_id"][:10], fontsize=7)
            eos = rows[idx][cols[c]]["eos"]
            if not eos:
                ax.text(0.99, 0.02, "bez EOS", transform=ax.transAxes, ha="right", fontsize=6, color="red")
    fig.suptitle("crno = prefiks (forsiran), plavo = nastavak modela", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    if args.device != "cpu":
        print(f"warning: running on {args.device}")
    args.out.mkdir(parents=True, exist_ok=True)
    model, codec, vocab, ckpt = load_checkpoint_model(args.checkpoint, device=args.device)
    eval_set = load_eval_set(args.set)
    split, formulas = load_eval_formulas(eval_set, limit=args.limit)
    items, skipped = prepare_items(formulas, codec, vocab, model, args.max_len)
    print(f"{len(items)} formulas usable of {len(formulas)}; skipped {skipped}", flush=True)
    if not items:
        raise SystemExit("no usable formulas")

    generated, seconds = run_generation(model, vocab, items, args)
    rows = measure(items, generated, codec)
    summary = summarize(rows, args.seed)
    summary["seed"] = args.seed

    seen, seen_reason = (None, "disabled by --no-seen-split") if args.no_seen_split else seen_split(rows)
    unseen_summary = None
    if seen is not None:
        for r in rows:
            r["seen_in_train"] = seen[r["sample_id"]]
        unseen_rows = [r for r in rows if not r["seen_in_train"]]
        unseen_summary = summarize(unseen_rows, args.seed) if unseen_rows else None
        if unseen_summary:
            unseen_summary["seed"] = args.seed

    result = {
        "checkpoint": str(args.checkpoint),
        "checkpoint_step": ckpt.get("state", {}).get("step"),
        "codec": codec.to_config(),
        "set": str(args.set),
        "split": split,
        "limit": args.limit,
        "device": args.device,
        "sampling": {"temperature": args.temperature, "top_p": args.top_p, "max_len": args.max_len, "seed": args.seed},
        "conventions": {
            "slant": "deg from vertical, + = leaning right; length-weighted median of segments within 35 deg of vertical",
            "shear": "x' = x - tan(angle)*y, y down, after normalization; + = leaning right",
            "scale": "prefix strokes scaled about their bbox centre after normalization",
            "size": "median stroke bbox height over strokes taller than 0.15 model units",
        },
        "skipped": skipped,
        "runtime_s": seconds,
        "runtime_s_per_formula": seconds / len(items),
        "summary": summary,
        "summary_unseen": unseen_summary,
        "seen_split_reason": seen_reason,
        "rows": rows,
    }
    (args.out / "continuation.json").write_text(json.dumps(nan_to_none(result), indent=1, ensure_ascii=False), encoding="utf-8")

    md = [
        "# Nastavak formule u stilu prefiksa",
        "",
        f"Checkpoint: `{args.checkpoint}` (korak {result['checkpoint_step']}), skup `{args.set}`"
        + (f" (prvih {args.limit})" if args.limit else "")
        + f", uređaj {args.device}, T={args.temperature}, top-p={args.top_p}, seed {args.seed}.",
        f"Preskočeno: {skipped or 'ništa'}. Vrijeme generiranja: {seconds:.0f} s ({seconds / len(items):.1f} s po formuli, 6 uvjeta).",
        "",
        "Smjer: shear +15° naginje tekst udesno (x' = x − tan(kut)·y, y prema dolje).",
        "",
    ]
    md += summary_md(summary, "Sve formule")
    md.append("")
    if unseen_summary:
        md += summary_md(unseen_summary, "Samo formule čija oznaka nije u train")
    else:
        md.append(f"Podjela viđeno/neviđeno: nije napravljena ({seen_reason or 'nema neviđenih formula'}).")
    md += ["", "## Tumačenje", "", interpretation(summary), ""]
    (args.out / "continuation.md").write_text("\n".join(md), encoding="utf-8")

    draw_examples(items, generated, rows, codec, args.out / "examples.png")
    print(f"wrote {args.out}/continuation.json, continuation.md, examples.png")
    print("\n".join(summary_md(summary, "Sve formule")))


if __name__ == "__main__":
    main()
