#!/usr/bin/env python3
"""Check our per-character alignment against the convention of the released Scrawler model.

1. The released model writes N lines. For its own output the true per-character point counts
   are known (the planner's durations times the writer's spread), so our alignment run on
   that ink can be scored exactly, for the raw CTC alignment ("ctc") and the snapped one
   ("scrawler"):
   - spaces: share of spaces that get exactly 1 point at the true position,
   - boundary error: mean |our boundary - true boundary| in points over all character boundaries,
   - lifts inside letters: share of ordinary letters (lower-case words of 3+ letters, not
     i/j/t/x, not the last letter of a word) whose span has a pen lift before its last point.
2. The same letter statistic on BRUSH lines (read from the zip with a restricted unpickler,
   because the archive comes from the internet), plus the planner/ours point-count ratio.

Targets: spaces >= 95 %, boundary error < 1 point, lifts inside letters close to the model's own.
Needs Scrawler-open with weights; uses no personal data.

    PYTHONPATH=src data/ext/venv-text/bin/python scripts/check_text_alignment.py \
        --lines 40 --brush-zip data/brush/zip/BRUSH.zip --brush-lines 120
"""

from __future__ import annotations

import argparse
import collections
import io
import json
import pickle
import sys
import zipfile
from pathlib import Path

import numpy as np

_REPO_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_REPO_SRC) not in sys.path:
    sys.path.insert(0, str(_REPO_SRC))

from deepcursive.textmodel.backend import default_scrawler_dir  # noqa: E402
from deepcursive.textmodel.strokes import TextLine  # noqa: E402

TEXTS = (
    "The quick brown fox jumps over the lazy dog.",
    "Tomorrow we are going home early.",
    "your pig jumped quickly over it",
    "but all of them agree on one thing",
    "Lightly, the day begins again.",
    "money never came in summer to us",
    "Have you seen it at all?",
    "little hill tall ball in a hall",
    "we go to the sea and back",
    "an old man and a red car",
    "she wrote a long letter to her brother",
    "people often forget where they park",
    "Several hundred birds flew south.",
    "a warm breeze moved over the garden",
    "numbers and letters on every page",
    "Please close the door when you leave.",
    "Rain fell softly on the roof all night.",
    "every morning he reads the paper",
    "The market opens before sunrise.",
    "good ideas grow slowly over time",
)
ALIGNMENTS = ("ctc", "scrawler")

_ALLOWED = {
    ("numpy.core.multiarray", "_reconstruct"),
    ("numpy._core.multiarray", "_reconstruct"),
    ("numpy", "ndarray"),
    ("numpy", "dtype"),
    ("numpy.core.multiarray", "scalar"),
    ("numpy._core.multiarray", "scalar"),
    ("_codecs", "encode"),
}


class _SafeUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) not in _ALLOWED:
            raise pickle.UnpicklingError(f"blocked {module}.{name}")
        return super().find_class(module, name)


def _mean(values, fn=np.mean):
    """Mean (or ``fn``) of a list, 0.0 for an empty list instead of NaN."""
    return float(fn(values)) if len(values) else 0.0


def read_brush_zip(path: Path, writers: int, per_writer: int) -> list[TextLine]:
    by_writer: dict[str, list[str]] = collections.defaultdict(list)
    lines = []
    with zipfile.ZipFile(path) as zf:
        for name in zf.namelist():
            parts = name.strip("/").split("/")
            if len(parts) >= 3 and not name.endswith("/") and "_resample" not in parts[-1] and not parts[-1].startswith("."):
                by_writer[parts[-2]].append(name)
        for w in sorted(by_writer)[:writers]:
            for name in sorted(by_writer[w])[:per_writer]:
                try:
                    obj = _SafeUnpickler(io.BytesIO(zf.read(name)), encoding="latin1").load()
                    sentence, drawing = str(obj[0]).strip(), np.asarray(obj[1], np.float32)
                    if drawing.ndim != 2 or drawing.shape[1] < 3:
                        raise ValueError(f"unexpected drawing shape {drawing.shape}")
                except Exception as exc:  # noqa: BLE001
                    print("skip", name, exc, file=sys.stderr)
                    continue
                strokes, start = [], 0
                for idx in np.flatnonzero(drawing[:, 2] > 0.5):
                    strokes.append(drawing[start : int(idx) + 1, :2].copy())
                    start = int(idx) + 1
                if start < len(drawing):
                    strokes.append(drawing[start:, :2].copy())
                lines.append(TextLine(strokes=strokes, text=sentence, id=name, source="BRUSH", writer_id=w))
    return lines


def ordinary_letter_lifts(text: str, durations, pen_up) -> list[int]:
    """For each ordinary letter: 1 if its span has a pen lift before its last point."""
    pen = np.asarray(pen_up) > 0.5
    bounds = np.r_[0, np.cumsum(durations)]
    out, start = [], 0
    for i, c in enumerate(text + " "):
        if c != " ":
            continue
        a, b = start, i
        start = i + 1
        word = text[a:b]
        if len(word) < 3 or not word.isalpha() or not word.islower():
            continue
        for k in range(a, b - 1):  # not the last letter of the word
            if text[k] in "ijtx":
                continue
            out.append(int(pen[bounds[k] : bounds[k + 1] - 1].any()))
    return out


def score_against_truth(text: str, ours, truth) -> dict:
    b_ours, b_true = np.cumsum(ours)[:-1], np.cumsum(truth)[:-1]
    starts_ours, starts_true = np.r_[0, b_ours], np.r_[0, b_true]
    spaces = [
        int(ours[k] == 1 and starts_ours[k] == starts_true[k]) for k, c in enumerate(text) if c == " "
    ]
    return {"spaces": spaces, "err": list(np.abs(b_ours - b_true).astype(float))}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--lines", type=int, default=40, help="lines the released model writes")
    ap.add_argument("--attempts", type=int, default=2)
    ap.add_argument("--brush-zip", type=Path, default=None)
    ap.add_argument("--brush-lines", type=int, default=120)
    ap.add_argument("--scrawler-dir", type=Path, default=None)
    ap.add_argument("--json", type=Path, default=None, help="optional path for the numbers as JSON")
    args = ap.parse_args(argv)

    s_dir = args.scrawler_dir or default_scrawler_dir()
    sys.path.insert(0, str(s_dir))
    from scrawler.common import DEFAULT_REF
    from scrawler.site_model import SiteModel
    from scrawler.style_encoder import style_vector

    from deepcursive.textmodel.training import align_line, prepare_samples

    site = SiteModel("bilingual")
    brush = read_brush_zip(args.brush_zip, 12, args.brush_lines // 12 + 1)[: args.brush_lines] if args.brush_zip else []
    refs = [(np.load(DEFAULT_REF), "")]
    for s in prepare_samples(brush[::10][:6], site, is_replay=True, reorder_diacritics=False, alignment="ctc"):
        refs.append((s.deltas, s.text))
    refs = [site.reference(line, text) for line, text in refs]

    report: dict = {}
    acc = {a: collections.defaultdict(list) for a in ALIGNMENTS}
    truth_lifts: list[int] = []
    n_lines = 0
    for k in range(args.lines):
        text = TEXTS[k % len(TEXTS)]
        ref = refs[k % len(refs)]
        out = site.write(text, ref, attempts=args.attempts, seed=k)
        clean, truth = out["text"], list(out["durations"])
        for line in out["lines"]:
            if sum(truth) != len(line):
                continue
            n_lines += 1
            truth_lifts += ordinary_letter_lifts(clean, truth, line[:, 2])
            for a in ALIGNMENTS:
                ours = align_line(site, line, clean, alignment=a)
                sc = score_against_truth(clean, ours, truth)
                acc[a]["spaces"] += sc["spaces"]
                acc[a]["err"] += sc["err"]
                acc[a]["lifts"] += ordinary_letter_lifts(clean, ours, line[:, 2])
    print(f"\n1. released model output: {n_lines} lines (true durations known)")
    print(f"   true alignment: ordinary letters with a lift inside {_mean(truth_lifts):.3f} (n={len(truth_lifts)})")
    report["model"] = {"lines": n_lines, "truth_lifts_inside": _mean(truth_lifts)}
    for a in ALIGNMENTS:
        r = {
            "spaces_exact": _mean(acc[a]["spaces"]),
            "boundary_err": _mean(acc[a]["err"]),
            "boundary_err_median": _mean(acc[a]["err"], np.median),
            "lifts_inside": _mean(acc[a]["lifts"]),
        }
        report["model"][a] = r
        print(
            f"   {a:8s}: spaces with 1 point at the right place {r['spaces_exact']:.3f} (n={len(acc[a]['spaces'])}) | "
            f"boundary error mean {r['boundary_err']:.2f} median {r['boundary_err_median']:.1f} points | "
            f"lifts inside ordinary letters {r['lifts_inside']:.3f}"
        )

    if brush:
        print(f"\n2. BRUSH: {len(brush)} lines")
        report["brush"] = {"lines": len(brush)}
        for a in ALIGNMENTS:
            samples = prepare_samples(brush, site, is_replay=True, reorder_diacritics=False, alignment=a)
            lifts, space_pts, ratio = [], [], []
            for s in samples:
                lifts += ordinary_letter_lifts(s.text, s.durations, s.deltas[:, 2])
                space_pts += [d for d, c in zip(s.durations, s.text) if c == " "]
                if a == "ctc":
                    plan = site._durations(s.text, style_vector(site.style_net, s.deltas))
                    ratio.append(len(s.deltas) / max(1, sum(plan)))
            r = {"samples": len(samples), "lifts_inside": float(np.mean(lifts)), "space_points": float(np.mean(space_pts))}
            if ratio:
                r["ours_over_planner_points"] = float(np.mean(ratio))
                r["ours_over_planner_sd"] = float(np.std(ratio))
            report["brush"][a] = r
            extra = f" | points ours/planner {r['ours_over_planner_points']:.3f} (sd {r['ours_over_planner_sd']:.3f})" if ratio else ""
            print(
                f"   {a:8s}: {len(samples)} lines | lifts inside ordinary letters {r['lifts_inside']:.3f} (n={len(lifts)}) | "
                f"mean points per space {r['space_points']:.2f}{extra}"
            )
    if args.json:
        args.json.write_text(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
