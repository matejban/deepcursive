#!/usr/bin/env python
"""Generira grafove napretka DeepCursive modela za javni README.

Pokretanje (iz korijena repozitorija):
    PYTHONPATH=src .venv/bin/python scripts/make_progress_charts.py

Treba lokalne izvjestaje i checkpointe iz glavnog radnog direktorija
(DEEPCURSIVE_MAIN_ROOT, zadano ~/projekti/deepcursive) i worktreeja
(DEEPCURSIVE_WT_ROOT, zadano ~/projekti/deepcursive-wt); bez njih se ne moze pokrenuti.

Izlaz: docs/gallery/progress/*.png (150 dpi, 1200 px sirine).

Brojke se citaju iz lokalnih izvjestaja (putanje su dolje u konstantama).
Nista iz data/ se ne kopira u repozitorij osim ovdje renderiranih slika.
Slika 5 (rešetka uzoraka) ucitava lokalne checkpointe i preskace one kojih nema.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HOME = Path.home()
DC = Path(os.environ.get("DEEPCURSIVE_MAIN_ROOT", HOME / "projekti" / "deepcursive"))
WT = Path(os.environ.get("DEEPCURSIVE_WT_ROOT", HOME / "projekti" / "deepcursive-wt"))
RUNS = DC / "data" / "runs"
KAGGLE = DC / "outputs" / "kaggle"
EVALSET = WT / "evalset" / "outputs"
OUT = Path(__file__).resolve().parents[1] / "docs" / "gallery" / "progress"

# --- stil -------------------------------------------------------------------
INK = "#1F2937"
MUTED = "#6B7280"
GRID = "#E5E7EB"
C_S_SYN = "#8DA2C9"    # S, sa sintetikom
C_M_SYN = "#2F4B9A"    # M, sa sintetikom
C_S_NOS = "#F0B35E"    # S, bez sintetike
C_M_NOS = "#D9480F"    # M, bez sintetike (trenutno najbolji) = akcent
C_REF = "#0F766E"      # ljudski rukopis (referenca)
C_AUX = "#9CA3AF"

plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 150,
    "font.family": "DejaVu Sans", "font.size": 10,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "axes.titlecolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlesize": 13, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.axisbelow": True, "figure.facecolor": "white", "axes.facecolor": "white",
    "legend.frameon": False,
})
W = 8.0  # inch * 150 dpi = 1200 px


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, facecolor="white")
    plt.close(fig)
    print("napisano", OUT / name)


# --- ucitavanje podataka ----------------------------------------------------
def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def val_curve(path):
    rows = read_jsonl(path)
    return np.array([r["step"] for r in rows]), np.array([r["val_loss"] for r in rows])


def val_curve_m():
    """M: koraci 1000-20000 iz Colab loga (prije prekida), 21000-60000 iz Kaggle metrics.jsonl."""
    log = DC / "outputs" / "colab" / "results" / "small" / "train-m.log"
    early = {}
    for m in re.finditer(r"eval step (\d+): val ([\d.]+)", log.read_text()):
        early[int(m.group(1))] = float(m.group(2))
    steps, vals = val_curve(KAGGLE / "output-m" / "runs" / "full-v2-m" / "metrics.jsonl")
    late = {int(s): float(v) for s, v in zip(steps, vals) if s > max(early)}
    both = {**early, **late}
    ks = sorted(both)
    return np.array(ks), np.array([both[k] for k in ks])


def eval_row(summary_md, system, row_name):
    """Iz summary.md vraca (CER, ExpRate%) za sustav i redak ('All' / 'Short (q1+q2)')."""
    lines = Path(summary_md).read_text().splitlines()
    header = next(l for l in lines if l.startswith("| Subset |"))
    cols = [c.strip() for c in header.strip("|").split("|")]
    idx = next(i for i, c in enumerate(cols) if c == f"`{system}` CER")
    row = next(l for l in lines if l.startswith(f"| {row_name} |"))
    cells = [c.strip() for c in row.strip("|").split("|")]
    return float(cells[idx]), float(cells[idx + 2].rstrip("%"))


def coverage_formulas(report_md):
    """Pokrivenost % za 'Formule (razine 1-4)' iz izvjestaja benchmarka."""
    line = next(l for l in Path(report_md).read_text().splitlines() if l.startswith("| Formule (razine 1"))
    cells = [c.strip() for c in line.strip("|").split("|")]
    return float(cells[8].replace("%", "").replace(",", ".").strip())


def hrnum(x, d=3):
    return f"{x:.{d}f}".replace(".", ",")


# --- 1. validacijski gubitak ------------------------------------------------
def chart_val_loss():
    runs = [
        ("S, sa sintetikom", val_curve(RUNS / "full-v2-s" / "metrics.jsonl"), C_S_SYN, "-"),
        ("M, sa sintetikom", val_curve_m(), C_M_SYN, "-"),
        ("S, bez sintetike", val_curve(KAGGLE / "output-abl/runs/abl-s-nosynth/metrics.jsonl"), C_S_NOS, "-"),
        ("M, bez sintetike", val_curve(KAGGLE / "output-nosynth/runs/full-v2-m-nosynth/metrics.jsonl"), C_M_NOS, "-"),
    ]
    pilot = val_curve(RUNS / "pilot-v2" / "metrics.jsonl")
    fig, ax = plt.subplots(figsize=(W, 4.8))
    ax.plot(pilot[0] / 1000, pilot[1], color=C_AUX, lw=1.4, ls="--", label="pilot v2 (12k koraka)")
    for label, (s, v), col, ls in runs:
        ax.plot(s / 1000, v, color=col, lw=2.2 if "M, bez" in label else 1.8, ls=ls,
                label=f"{label}  ({hrnum(v[-1])})", zorder=3 if "M, bez" in label else 2)
    ax.set_xlim(3, 61)
    ax.set_ylim(3.25, 3.62)
    ax.set_xlabel("korak treninga (tisuće)")
    ax.set_ylabel("validacijski gubitak")
    ax.set_title("Validacijski gubitak tijekom treninga")
    ax.legend(loc="upper right", fontsize=9, title="u zagradi: gubitak na kraju", title_fontsize=8.5)
    fig.text(0.01, 0.01,
             "Svi modeli završe unutar 3,28 do 3,32, a razlike u čitljivosti (CER) su veće: gubitak sam nije dobra mjera.",
             fontsize=8.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    save(fig, "01-validacijski-gubitak.png")


# --- 2. CER / ExpRate po modelu --------------------------------------------
def chart_cer_exprate():
    E = EVALSET / "eval"
    models = [  # (oznaka, mapa, boja)
        ("S, sa sintetikom", "full-v2-s-val1000", C_S_SYN),
        ("M, sa sintetikom", "full-v2-m-val1000", C_M_SYN),
        ("S, bez šuma (ablacija)", "abl-s-nonoise-val1000", C_AUX),
        ("S, 15 % sintetike", "s-synth15-val1000", "#B7C3DD"),
        ("S, bez sintetike", "abl-s-nosynth-val1000", C_S_NOS),
        ("M, bez sintetike", "full-v2-m-nosynth-val1000", C_M_NOS),
    ]
    data = []
    for label, d, col in models:
        f = E / d / "summary.md"
        data.append((label, col, *eval_row(f, "model", "All"), *eval_row(f, "model", "Short (q1+q2)")))
    f_h = E / "full-v2-s-val1000" / "summary.md"
    h_cer, h_exp = eval_row(f_h, "human", "All")
    r_cer, r_exp = eval_row(E / "mathtext-val1000" / "summary.md", "mathtext", "All")

    fig, axes = plt.subplots(1, 2, figsize=(W, 4.6), sharey=True)
    n = len(data)
    y = np.arange(n)[::-1]
    for ax, which, title, ref, refr, xlim in (
        (axes[0], "cer", "CER (niže je bolje)", h_cer, r_cer, (0, 0.095)),
        (axes[1], "exp", "ExpRate, % (više je bolje)", h_exp, r_exp, (70, 87)),
    ):
        vals = [d[2] if which == "cer" else d[3] for d in data]
        shortv = [d[4] if which == "cer" else d[5] for d in data]
        for yi, v, sv, d in zip(y, vals, shortv, data):
            ax.plot([sv, v], [yi, yi], color=d[1], lw=3, alpha=0.5, zorder=2, solid_capstyle="round")
        ax.scatter(vals, y, color=[d[1] for d in data], s=120, zorder=4, edgecolor="white", lw=1.5)
        ax.scatter(shortv, y, facecolor="white", edgecolor=[d[1] for d in data], s=55, zorder=4, lw=2)
        for yi, v in zip(y, vals):
            txt = hrnum(v) if which == "cer" else f"{v:.1f}".replace(".", ",")
            ax.text(v, yi + 0.34, txt, ha="center", va="bottom", fontsize=8.5, fontweight="bold")
        ax.axvline(ref, color=C_REF, lw=1.6, ls="--", zorder=1)
        ax.axvline(refr, color=C_AUX, lw=1.2, ls=":", zorder=1)
        ax.set_xlim(*xlim)
        ax.set_ylim(-0.7, n + 0.9)
        ax.set_title(title, fontsize=11)
        ax.grid(axis="y", visible=False)
        sw = (xlim[1] - xlim[0]) * 0.008
        left_first = which == "cer"  # CER: ljudski desno od crte, renderer lijevo; ExpRate obrnuto
        ax.text(ref + (sw if left_first else -sw), n + 0.1, "ljudski\nrukopis", color=C_REF,
                ha="left" if left_first else "right", va="bottom", fontsize=8)
        ax.text(refr + (-sw if left_first else sw), n + 0.1, "renderer s\nrasporedom", color=MUTED,
                ha="right" if left_first else "left", va="bottom", fontsize=8)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([d[0] for d in data], fontsize=9)
    fig.suptitle("Čitljivost formula po generaciji modela", x=0.01, ha="left", fontsize=13, fontweight="bold")
    fig.text(0.01, 0.012,
             "1000 formula, sudac TexTeller. Puni krug: sve formule; prazni krug: samo kratke (q1+q2). "
             "Referentne crte: sve formule.",
             fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, 0.035, 1, 0.93))
    save(fig, "02-citljivost-po-modelu.png")
    return data, (h_cer, h_exp), (r_cer, r_exp)


# --- 3. pokrivenost -----------------------------------------------------------
def chart_coverage():
    B = EVALSET / "bench"
    items = [
        ("pilot v2", WT / "bench/outputs/bench/pilot-v2/report.md", C_AUX),
        ("S, sa sintetikom", WT / "bench/outputs/bench/full-v2-s/report.md", C_S_SYN),
        ("S, 15 % sintetike", B / "s-synth15/report.md", "#B7C3DD"),
        ("M, sa sintetikom", B / "full-v2-m/report.md", C_M_SYN),
        ("S, bez sintetike", B / "abl-s-nosynth/report.md", C_S_NOS),
        ("M, bez sintetike", B / "full-v2-m-nosynth/report.md", C_M_NOS),
        ("Scrawler (formule)", WT / "eval-scrawler/outputs/bench/scrawler-tinf/report.md", "#7C3AED"),
        ("naš raspored\n+ Scrawler glifovi", DC / "outputs/bench/print+scrawler-tinf-review2/report.md", C_REF),
    ]
    vals = [(l, coverage_formulas(p), c) for l, p, c in items]
    fig, ax = plt.subplots(figsize=(W, 5.0))
    y = np.arange(len(vals))[::-1]
    ax.barh(y, [v[1] for v in vals], color=[v[2] for v in vals], height=0.66, zorder=3)
    for yi, (_, v, _) in zip(y, vals):
        ax.text(v + 0.8, yi, f"{v:.1f} %".replace(".", ","), va="center", fontsize=9.5, fontweight="bold")
    ax.set_yticks(y)
    ax.set_yticklabels([v[0] for v in vals], fontsize=9.5)
    ax.set_xlim(0, 86)
    ax.set_xlabel("pokrivenost, % formula (razine 1 do 4) koje prepoznavač pouzdano pročita")
    ax.grid(axis="y", visible=False)
    ax.set_title("Benchmark pokrivenosti: formule")
    ax.axhline(y[5] - 0.5 - 0.0, color=GRID, lw=1, zorder=1)
    fig.text(0.01, 0.01, "262 formule, 2 sjemena (pouzdano = oba pogotka). Prva šest: DeepCursive modeli, sami (bez rezervnog renderera).",
             fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    save(fig, "03-pokrivenost-benchmark.png")
    return vals


# --- 4. personalizacija teksta -------------------------------------------------
def chart_personalization():
    D = KAGGLE / "output-learn"
    pat = re.compile(r"^(\S+) (zero-shot|\d+) mean CER ([\d.]+) style cos ([\d.]+)")
    series = {}
    zero = None
    for f in sorted(D.glob("learn-*-score.log")):
        name = f.name.replace("-score.log", "")
        for line in f.read_text().splitlines():
            m = pat.match(line)
            if not m:
                continue
            cer, cos = float(m.group(3)), float(m.group(4))
            if m.group(2) == "zero-shot":
                zero = (cer, cos)
            else:
                series.setdefault(name, []).append((int(m.group(2)), cer, cos))
    styles = {
        "learn-emb-lr1e-4": ("samo ugradnja stila", "#2F4B9A"),
        "learn-adapter-lr1e-4": ("adapter", "#0F766E"),
        "learn-full-lr2e-5-early": ("cijeli model, rano", "#D9480F"),
        "learn-full-lr2e-5-norep": ("cijeli model, bez replaya", "#F0B35E"),
    }
    # oznacene tocke: (serija, korak, tekst, pomak)
    marks = [
        ("learn-emb-lr1e-4", 250, "ugradnja\nkorak 250", (8, -8)),
        ("learn-adapter-lr1e-4", 750, "adapter\nkorak 750", (8, -22)),
        ("learn-full-lr2e-5-early", 1000, "cijeli model\nkorak 1000", (-8, 12)),
        ("learn-full-lr2e-5-norep", 500, "bez replaya\nkorak 500", (8, 8)),
    ]
    # Jasnija verzija: obje osi u %, "bolje" je gore-desno, po jedna istaknuta tocka po metodi.
    def pct(cer, cos):
        return (1.0 - cer) * 100.0, cos * 100.0

    fig, ax = plt.subplots(figsize=(W, 5.9))
    ax.set_xlim(72, 101)
    ax.set_ylim(54, 77)
    # ciljni kut: citljivo kao bez treniranja i slicno kao najjace dotreniranje
    ax.add_patch(plt.Rectangle((97, 72), 4, 5, color="#0F766E", alpha=0.10, zorder=0, lw=0))
    ax.text(100.6, 76.4, "cilj:\nčitljivo i\nnalik rukopisu", ha="right", va="top", fontsize=8.5,
            color="#0F766E", fontweight="bold")
    # sve kontrolne tocke, blijedo
    for name, pts in series.items():
        xs, ys = zip(*(pct(p[1], p[2]) for p in pts))
        ax.scatter(xs, ys, color=C_AUX, s=14, alpha=0.45, zorder=2, lw=0)
    ax.scatter([], [], color=C_AUX, s=14, alpha=0.6, label="ostale kontrolne točke treninga")
    # istaknute tocke: kratka objasnjenja
    picks = [
        (None, None, "bez treniranja (zadano)", INK, "D", (-12, 0)),
        ("learn-emb-lr1e-4", 250, "lagano: uči se samo\nvektor stila", "#2F4B9A", "o", (10, -2)),
        ("learn-adapter-lr1e-4", 750, "srednje: mali adapter", "#0F766E", "o", (10, -4)),
        ("learn-full-lr2e-5-early", 1000, "jako: dotreniran\ncijeli model", "#D9480F", "o", (10, -6)),
    ]
    pts_xy = []
    for name, step, text, col, mk, off in picks:
        if name is None:
            cer, cos = zero
        else:
            q = next(q for q in series[name] if q[0] == step)
            cer, cos = q[1], q[2]
        x, y = pct(cer, cos)
        pts_xy.append((x, y))
        ax.scatter([x], [y], color=col, s=120 if mk == "D" else 95, marker=mk, edgecolor="white", lw=1.5, zorder=5)
        ax.annotate(f"{text}\n{x:.1f} % čitljivo · {y:.0f} % slično", (x, y), xytext=off,
                    textcoords="offset points", fontsize=8.5, color=INK,
                    ha="right" if off[0] < 0 else "left", va="center",
                    bbox=dict(fc="white", ec="none", pad=1.5, alpha=0.85), zorder=6)
    # put kompromisa
    xs, ys = zip(*pts_xy)
    ax.plot(xs, ys, color=INK, lw=1.2, ls="--", alpha=0.5, zorder=3)
    ax.annotate("", xy=pts_xy[-1], xytext=pts_xy[0],
                arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=0, alpha=0))

    ax.set_xlabel("čitljivost: % znakova koje prepoznavač točno pročita  (desno = bolje)")
    ax.set_ylabel("sličnost tvom rukopisu, %  (gore = bolje)")
    ax.set_title("Pisanje teksta tvojim rukopisom: čitljivost ili sličnost", pad=30)
    ax.text(0, 1.02, "Što se model više uči na tvom rukopisu, stil mu je sličniji, ali sve češće griješi slova.\n"
            "Nijedna metoda ne ulazi u zeleni kut, zato je zadano pisanje bez treniranja.",
            transform=ax.transAxes, fontsize=9, color=MUTED, va="bottom")
    ax.legend(loc="lower left", fontsize=8)
    fig.text(0.01, 0.01, "Scrawler, isti testni retci. Sličnost = kosinus stilskih vektora; čitljivost = 1 − CER.",
             fontsize=7.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    save(fig, "04-personalizacija-teksta.png")
    return zero, series


# --- 5. isti izraz kroz generacije --------------------------------------------
def chart_sample_grid(cer_by_label):
    import torch  # noqa: F401  (potreban za modele)
    from deepcursive.model.train import load_checkpoint_model, sample_formulas

    label_tex = r"x_{1,2}=\frac{-b\pm\sqrt{b^{2}-4ac}}{2a}"
    cks = [
        ("pilot v2 (S, 12k koraka)", RUNS / "pilot-v2" / "last.pt", None),
        ("S, sa sintetikom", RUNS / "full-v2-s" / "last.pt", "S, sa sintetikom"),
        ("M, sa sintetikom", RUNS / "full-v2-m" / "last.pt", "M, sa sintetikom"),
        ("S, bez sintetike", RUNS / "abl-s-nosynth" / "last.pt", "S, bez sintetike"),
        ("M, bez sintetike (najbolji)", RUNS / "full-v2-m-nosynth" / "last.pt", "M, bez sintetike"),
    ]
    cks = [c for c in cks if c[1].exists()]
    seeds = range(10)
    cache = []
    for name, path, key in cks:
        model, codec, vocab, _ = load_checkpoint_model(path)
        per_seed = {sd: sample_formulas(model, codec, vocab, [label_tex], seed=sd)[0] for sd in seeds}
        cache.append((name, per_seed, key))
        del model

    def sane(strokes):
        pts = np.concatenate(strokes)
        w, h = np.ptp(pts[:, 0]), np.ptp(pts[:, 1])
        return w / max(h, 1e-6) < 7

    # prva sjemenka (0..9) za koju je izlaz svih modela razuman; ostale se otkrivaju u izvjestaju
    seed = next(sd for sd in seeds if all(sane(c[1][sd]) for c in cache))
    fails = {c[0]: [sd for sd in seeds if not sane(c[1][sd])] for c in cache}
    print("rešetka: sjemenka", seed, "| neispravni izlazi po modelu (sjemenke 0-9):", fails)
    results = [(name, per[seed], key) for name, per, key in cache]

    allp = [np.concatenate(r[1]) for r in results]
    Wmax = max(np.ptp(p[:, 0]) for p in allp)
    Hmax = max(np.ptp(p[:, 1]) for p in allp)
    lw_, lh_ = Wmax * 1.25, Hmax * 1.12
    n = len(results)
    row_h = W * 0.94 * lh_ / lw_
    fig, axes = plt.subplots(n, 1, figsize=(W, (row_h + 0.38) * n + 0.7))
    for ax, (name, strokes, key), pts in zip(np.atleast_1d(axes), results, allp):
        cx = (pts[:, 0].min() + pts[:, 0].max()) / 2
        cy = (pts[:, 1].min() + pts[:, 1].max()) / 2
        for st in strokes:
            ax.plot(st[:, 0], st[:, 1], color=INK, lw=1.7, solid_capstyle="round", solid_joinstyle="round")
        ax.set_xlim(cx - lw_ / 2, cx + lw_ / 2)
        ax.set_ylim(cy + lh_ / 2, cy - lh_ / 2)  # y dolje
        ax.set_aspect("equal", adjustable="box", anchor="W")
        ax.axis("off")
        sub = f"   CER {hrnum(cer_by_label[key])}" if key in cer_by_label else ""
        ax.set_title(name + sub, fontsize=9.5, loc="left", pad=3, fontweight="normal")
    fig.suptitle("Isti izraz, ista sjemenka, različite generacije", x=0.01, ha="left", fontsize=13, fontweight="bold")
    fig.text(0.01, 0.006,
             f"Izraz: x_{{1,2}} = (-b ± sqrt(b² - 4ac)) / 2a. Sjemenka {seed}, isto mjerilo. CER: 1000 formula, sudac TexTeller.",
             fontsize=7.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.02, 1, 0.95))
    save(fig, "05-isti-izraz-kroz-generacije.png")
    return [r[0] for r in results]


def main():
    chart_val_loss()
    data, human, rend = chart_cer_exprate()
    cer_by_label = {d[0]: d[2] for d in data}
    chart_coverage()
    chart_personalization()
    try:
        chart_sample_grid(cer_by_label)
    except Exception as exc:  # noqa: BLE001
        print("rešetka uzoraka preskočena:", exc)


if __name__ == "__main__":
    main()
