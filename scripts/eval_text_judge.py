#!/usr/bin/env python3
"""Benchmark local independent text and glyph readers on Datasets A, B, and C.

Datasets (all strictly local; nothing from ``data/`` leaves the machine):
  A. 200 random (seed 0) real owner prose lines with clean transcriptions from
     ``outputs/colab/stage3/data/*/retci.json`` + ``transkripcija.json``.
  B. 60 zero-shot lines generated in the owner's style (``tinf``) via
     ``deepcursive.textmodel.write_line(..., attempts=1)`` for the first 60
     texts of A, alongside Scrawler's recognizer predictions and CER.
  C. Single glyph variants from ``$DEEPCURSIVE_DATA/cache/glyph-scrawler/``
     (style ``tinf``): all variants of suspicious symbols
     (``b, i, \\ge, \\mu, U, u, o, 0, O, l, 1, ,``) plus 20 random extra
     symbols, evaluated isolated, in a carrier formula, and (for letters) in
     a short 3-letter word.

Each reader is evaluated across a 2x2 raster grid (two image heights x two
stroke thicknesses) using :func:`deepcursive.raster.rasterize`.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from collections.abc import Mapping, Sequence
import json
from pathlib import Path
import random
import sys
import time
from typing import Any

import numpy as np

from deepcursive.eval.text_judges import (
    TextJudge,
    build_text_judge,
    normalize_for_cer,
    text_cer,
)
from deepcursive.paths import REPO_ROOT, data_dir
from deepcursive.raster import rasterize

RASTER_GRID: dict[str, dict[str, Any]] = {
    "h96_thin": {"height": 96, "line_width": 2.0, "padding": 0.12, "smooth": True},
    "h96_thick": {"height": 96, "line_width": 4.0, "padding": 0.12, "smooth": True},
    "h192_thin": {"height": 192, "line_width": 4.0, "padding": 0.12, "smooth": True},
    "h192_thick": {"height": 192, "line_width": 7.5, "padding": 0.12, "smooth": True},
}

SUSPICIOUS_GLYPHS: tuple[str, ...] = (
    "b",
    "i",
    r"\ge",
    r"\mu",
    "U",
    "u",
    "o",
    "0",
    "O",
    "l",
    "1",
    ",",
)


def score_line_predictions(
    references: Sequence[str],
    predictions: Sequence[str],
    *,
    elapsed_seconds: float | None = None,
) -> dict[str, Any]:
    """Compute raw and ASCII-folded CER, exact match counts, and timing."""
    if len(references) != len(predictions):
        raise ValueError(
            f"references ({len(references)}) and predictions ({len(predictions)}) length mismatch"
        )
    n = len(references)
    if n == 0:
        return {
            "count": 0,
            "cer_raw": 0.0,
            "cer_fold": 0.0,
            "exact_raw": 0,
            "exact_fold": 0,
            "exact_raw_rate": 0.0,
            "exact_fold_rate": 0.0,
            "s_per_line": 0.0,
        }
    cer_raw = sum(text_cer(r, p, fold_diacritics=False) for r, p in zip(references, predictions)) / n
    cer_fold = sum(text_cer(r, p, fold_diacritics=True) for r, p in zip(references, predictions)) / n
    exact_raw = sum(
        1
        for r, p in zip(references, predictions)
        if normalize_for_cer(r, fold_diacritics=False) == normalize_for_cer(p, fold_diacritics=False)
    )
    exact_fold = sum(
        1
        for r, p in zip(references, predictions)
        if normalize_for_cer(r, fold_diacritics=True) == normalize_for_cer(p, fold_diacritics=True)
    )
    return {
        "count": n,
        "cer_raw": round(cer_raw, 4),
        "cer_fold": round(cer_fold, 4),
        "exact_raw": exact_raw,
        "exact_fold": exact_fold,
        "exact_raw_rate": round(exact_raw / n, 4),
        "exact_fold_rate": round(exact_fold / n, 4),
        "s_per_line": round(elapsed_seconds / n, 4) if elapsed_seconds is not None else 0.0,
    }


def complementarity_with_primary(
    references: Sequence[str],
    primary_preds: Sequence[str],
    secondary_preds: Sequence[str],
    *,
    threshold: float = 0.05,
    fold_diacritics: bool = True,
) -> dict[str, int]:
    """Count where secondary succeeds when primary errs and vice versa."""
    both_ok = only_secondary = only_primary = neither = exact_agree = exact_agree_true = 0
    for ref, p_pred, s_pred in zip(references, primary_preds, secondary_preds):
        p_ok = text_cer(ref, p_pred, fold_diacritics=fold_diacritics) <= threshold
        s_ok = text_cer(ref, s_pred, fold_diacritics=fold_diacritics) <= threshold
        if p_ok and s_ok:
            both_ok += 1
        elif s_ok:
            only_secondary += 1
        elif p_ok:
            only_primary += 1
        else:
            neither += 1
        np_ref = normalize_for_cer(ref, fold_diacritics=fold_diacritics)
        np_p = normalize_for_cer(p_pred, fold_diacritics=fold_diacritics)
        np_s = normalize_for_cer(s_pred, fold_diacritics=fold_diacritics)
        if np_p == np_s:
            exact_agree += 1
            if np_p == np_ref:
                exact_agree_true += 1
    return {
        "both_ok": both_ok,
        "only_secondary": only_secondary,
        "only_primary": only_primary,
        "neither": neither,
        "exact_agree": exact_agree,
        "exact_agree_true": exact_agree_true,
    }


def summarize_glyph_confusions(
    records: Sequence[Mapping[str, Any]],
) -> dict[str, dict[str, list[str]]]:
    """Group isolated, carrier, and word predictions per target glyph label."""
    grouped: dict[str, dict[str, list[str]]] = defaultdict(
        lambda: {"isolated": [], "carrier": [], "word": []}
    )
    for rec in records:
        lbl = str(rec["label"])
        grouped[lbl]["isolated"].append(str(rec.get("pred_iso", "")))
        grouped[lbl]["carrier"].append(str(rec.get("pred_car", "")))
        if rec.get("pred_word") is not None:
            grouped[lbl]["word"].append(str(rec["pred_word"]))
    return dict(grouped)


def evaluate_lines_dataset(
    judge: TextJudge,
    records: Sequence[Mapping[str, Any]],
    *,
    raster_configs: Mapping[str, Mapping[str, Any]] = RASTER_GRID,
) -> dict[str, Any]:
    """Run ``judge`` across all ``raster_configs`` on a line dataset."""
    refs = [str(r["text"]) for r in records]
    primary = [str(r["scrawler_pred"]) for r in records] if records and "scrawler_pred" in records[0] else None
    by_raster: dict[str, Any] = {}
    predictions: dict[str, list[str]] = {}
    for cfg_name, rcfg in raster_configs.items():
        imgs = [
            rasterize([np.asarray(s, dtype=np.float32) for s in r["strokes"]], **rcfg)
            for r in records
        ]
        t0 = time.perf_counter()
        preds = judge.read(imgs)
        dt = time.perf_counter() - t0
        entry = score_line_predictions(refs, preds, elapsed_seconds=dt)
        if primary is not None:
            entry["complementarity_005"] = complementarity_with_primary(
                refs, primary, preds, threshold=0.05, fold_diacritics=True
            )
            entry["complementarity_010"] = complementarity_with_primary(
                refs, primary, preds, threshold=0.10, fold_diacritics=True
            )
        by_raster[cfg_name] = entry
        predictions[cfg_name] = preds
    best_cfg = min(by_raster, key=lambda c: by_raster[c]["cer_raw"]) if by_raster else ""
    return {"best_raster": best_cfg, "by_raster": by_raster, "predictions": predictions}


def evaluate_glyph_dataset(
    judge: TextJudge,
    items: Sequence[Mapping[str, Any]],
    *,
    raster_cfg: Mapping[str, Any],
) -> dict[str, Any]:
    """Run ``judge`` on Dataset C (isolated, carrier formula, and short word)."""
    iso_imgs = [
        rasterize([np.asarray(s, dtype=np.float32) for s in it["isolated_strokes"]], **raster_cfg)
        for it in items
    ]
    car_imgs = [
        rasterize(
            [np.asarray(s, dtype=np.float32) for s in (it.get("carrier_strokes") or it["isolated_strokes"])],
            **raster_cfg,
        )
        for it in items
    ]
    word_indices = [i for i, it in enumerate(items) if it.get("word_strokes")]
    word_imgs = [
        rasterize([np.asarray(s, dtype=np.float32) for s in items[i]["word_strokes"]], **raster_cfg)
        for i in word_indices
    ]

    t0 = time.perf_counter()
    iso_preds = judge.read(iso_imgs)
    dt_iso = time.perf_counter() - t0

    t1 = time.perf_counter()
    car_preds = judge.read(car_imgs)
    dt_car = time.perf_counter() - t1

    word_map: dict[int, str] = {}
    if word_imgs:
        w_preds = judge.read(word_imgs)
        word_map = {idx: p for idx, p in zip(word_indices, w_preds)}

    evaluated: list[dict[str, Any]] = []
    for idx, it in enumerate(items):
        evaluated.append(
            {
                "id": it["id"],
                "label": it["label"],
                "is_target": bool(it.get("is_target", False)),
                "carrier_latex": it.get("carrier_latex", ""),
                "word_text": it.get("word_text"),
                "pred_iso": iso_preds[idx],
                "pred_car": car_preds[idx],
                "pred_word": word_map.get(idx),
            }
        )
    target_recs = [r for r in evaluated if r["is_target"]]
    n = max(1, len(items))
    return {
        "timing": {"iso_s_per_item": round(dt_iso / n, 4), "car_s_per_item": round(dt_car / n, 4)},
        "target_confusions": summarize_glyph_confusions(target_recs),
        "items": evaluated,
    }


def load_or_build_dataset_a(
    stage3_dir: Path,
    *,
    count: int = 200,
    seed: int = 0,
    cache_path: Path | None = None,
) -> list[dict[str, Any]]:
    """Load cached Dataset A or sample ``count`` clean prose lines from ``stage3_dir``."""
    if cache_path is not None and cache_path.is_file():
        return json.loads(cache_path.read_text(encoding="utf-8"))
    from deepcursive.textmodel import load_dataset

    lines = load_dataset([stage3_dir], prose_only=True, require_text=True)
    clean = sorted(
        [ln for ln in lines if "[F]" not in ln.text and "[?]" not in ln.text and ln.strokes],
        key=lambda ln: ln.id,
    )
    sample = random.Random(seed).sample(clean, min(count, len(clean)))
    records = [
        {
            "id": ln.id,
            "source": ln.source,
            "text": ln.text,
            "strokes": [np.asarray(s, dtype=np.float32).tolist() for s in ln.strokes],
        }
        for ln in sample
    ]
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(records, ensure_ascii=False), encoding="utf-8")
    return records


def load_or_build_dataset_c(
    bank_path: Path,
    *,
    extra_count: int = 20,
    seed: int = 0,
    cache_path: Path | None = None,
) -> dict[str, Any]:
    """Load cached Dataset C or sample target + extra glyph variants from ``bank_path``."""
    if cache_path is not None and cache_path.is_file():
        return json.loads(cache_path.read_text(encoding="utf-8"))
    from deepcursive.engines.mathtext import MathtextEngine
    from deepcursive.glyphs import GlyphWriter, Jitter
    from deepcursive.scrawler_glyphs import _SingleLabelOverrideSource, carrier_for_label
    from deepcursive.styles import default_bank
    from deepcursive.symbols import SymbolBank

    glyph_bank = SymbolBank.load(bank_path)
    carrier_bank = default_bank()
    remaining = sorted(set(glyph_bank.labels()) - set(SUSPICIOUS_GLYPHS))
    extra = random.Random(seed).sample(remaining, min(extra_count, len(remaining)))
    all_labels = list(SUSPICIOUS_GLYPHS) + extra

    items: list[dict[str, Any]] = []
    missing: list[str] = []
    for lbl in all_labels:
        variants = glyph_bank.variants(lbl)
        if not variants:
            missing.append(lbl)
            continue
        target_latex, carrier_latex = carrier_for_label(lbl)
        for vi, sym in enumerate(variants):
            override = _SingleLabelOverrideSource(lbl, sym)
            writer = GlyphWriter(carrier_bank, style_seed=0, jitter=Jitter.none(), glyph_source=override)
            engine = MathtextEngine(carrier_bank, writer=writer)
            car_strokes = None
            try:
                ink = engine.render(carrier_latex, np.random.default_rng(0))
                if ink is not None and ink.strokes:
                    car_strokes = [np.asarray(s, dtype=np.float32).tolist() for s in ink.strokes]
            except Exception:
                car_strokes = None
            word_text = None
            word_strokes = None
            if len(lbl) == 1 and lbl.isalpha():
                word_text = f"a{lbl}a" if lbl.islower() else f"{lbl}a"
                try:
                    ink = engine.render(word_text, np.random.default_rng(0))
                    if ink is not None and ink.strokes:
                        word_strokes = [np.asarray(s, dtype=np.float32).tolist() for s in ink.strokes]
                except Exception:
                    word_strokes = None
            items.append(
                {
                    "id": f"{lbl}#{vi}",
                    "label": lbl,
                    "is_target": lbl in SUSPICIOUS_GLYPHS,
                    "variant_index": vi,
                    "target_latex": target_latex,
                    "carrier_latex": carrier_latex,
                    "isolated_strokes": [np.asarray(s, dtype=np.float32).tolist() for s in sym.strokes],
                    "carrier_strokes": car_strokes,
                    "word_text": word_text,
                    "word_strokes": word_strokes,
                }
            )
    payload = {
        "meta": {
            "target_labels": list(SUSPICIOUS_GLYPHS),
            "missing_target_labels": missing,
            "extra_labels": extra,
            "total_variants": len(items),
        },
        "items": items,
    }
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return payload


def _find_tinf_glyph_bank() -> Path:
    cache_root = data_dir() / "cache" / "glyph-scrawler"
    matches = sorted(cache_root.glob("tinf-*/bank.npz"))
    if not matches:
        raise FileNotFoundError(f"No tinf glyph-scrawler cache bank.npz under {cache_root}")
    return matches[0]


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate local second-reader candidates on A, B, and C.")
    p.add_argument(
        "--readers",
        nargs="+",
        default=["apple-vision", "qwen3vl", "trocr", "easyocr"],
        help="Reader names to benchmark (apple-vision, qwen3vl, trocr, easyocr, fake).",
    )
    p.add_argument(
        "--sets",
        nargs="+",
        default=["A", "B", "C"],
        choices=["A", "B", "C"],
        help="Which evaluation sets to run.",
    )
    p.add_argument(
        "--rasters",
        nargs="+",
        default=list(RASTER_GRID.keys()),
        choices=list(RASTER_GRID.keys()),
        help="Subset of raster configurations to evaluate.",
    )
    p.add_argument(
        "--stage3-dir",
        type=Path,
        default=REPO_ROOT / "outputs" / "colab" / "stage3" / "data",
        help="Directory holding stage3 retci.json + transkripcija.json subdirs.",
    )
    p.add_argument(
        "--dataset-dir",
        type=Path,
        default=REPO_ROOT / "outputs" / "second_reader" / "datasets",
        help="Directory for cached dataset_a.json / dataset_b.json / dataset_c.json.",
    )
    p.add_argument(
        "--out",
        type=Path,
        default=REPO_ROOT / "outputs" / "second_reader" / "eval_report.json",
        help="Output JSON report path (must stay under outputs/, never git).",
    )
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--limit-a", type=int, default=200)
    p.add_argument("--local-files-only", action="store_true")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    selected_rasters = {k: RASTER_GRID[k] for k in args.rasters}
    report: dict[str, Any] = {"rasters": selected_rasters, "readers": {}}

    ds_a = None
    ds_b = None
    ds_c = None
    if "A" in args.sets:
        ds_a = load_or_build_dataset_a(
            args.stage3_dir,
            count=args.limit_a,
            seed=args.seed,
            cache_path=args.dataset_dir / "dataset_a.json",
        )
    if "B" in args.sets:
        b_path = args.dataset_dir / "dataset_b.json"
        if not b_path.is_file():
            print(
                f"Dataset B cache not found at {b_path}. Generate it using venv-text with "
                "deepcursive.textmodel.write_line(..., 'tinf', attempts=1).",
                file=sys.stderr,
            )
            return 2
        ds_b = json.loads(b_path.read_text(encoding="utf-8"))
    if "C" in args.sets:
        c_path = args.dataset_dir / "dataset_c.json"
        bank_path = _find_tinf_glyph_bank() if not c_path.is_file() else Path()
        ds_c = load_or_build_dataset_c(bank_path, seed=args.seed, cache_path=c_path)

    for reader_name in args.readers:
        kwargs: dict[str, Any] = {}
        if reader_name in ("qwen3vl", "trocr") and args.local_files_only:
            kwargs["local_files_only"] = True
        reader_out: dict[str, Any] = {}
        with build_text_judge(reader_name, **kwargs) as judge:  # type: ignore[attr-defined]
            if ds_a is not None:
                res_a = evaluate_lines_dataset(judge, ds_a, raster_configs=selected_rasters)
                reader_out["A"] = res_a["by_raster"]
                reader_out["A_best_raster"] = res_a["best_raster"]
                best = res_a["by_raster"][res_a["best_raster"]]
                print(
                    f"[{reader_name}] A ({res_a['best_raster']}): "
                    f"CER_raw={best['cer_raw']:.4f} CER_fold={best['cer_fold']:.4f} "
                    f"exact={best['exact_raw']}/{best['exact_fold']}/{best['count']} "
                    f"({best['s_per_line']:.4f}s/l)"
                )
            if ds_b is not None:
                res_b = evaluate_lines_dataset(judge, ds_b, raster_configs=selected_rasters)
                reader_out["B"] = res_b["by_raster"]
                reader_out["B_best_raster"] = res_b["best_raster"]
                best = res_b["by_raster"][res_b["best_raster"]]
                print(
                    f"[{reader_name}] B ({res_b['best_raster']}): "
                    f"CER_raw={best['cer_raw']:.4f} CER_fold={best['cer_fold']:.4f} "
                    f"exact={best['exact_raw']}/{best['exact_fold']}/{best['count']} "
                    f"({best['s_per_line']:.4f}s/l)"
                )
        if ds_c is not None:
            c_kwargs = dict(kwargs)
            if reader_name == "qwen3vl":
                c_kwargs["mode"] = "glyph"
            c_raster = selected_rasters.get("h192_thin") or next(iter(selected_rasters.values()))
            with build_text_judge(reader_name, **c_kwargs) as c_judge:  # type: ignore[attr-defined]
                res_c = evaluate_glyph_dataset(c_judge, ds_c["items"], raster_cfg=c_raster)
                reader_out["C"] = {
                    "timing": res_c["timing"],
                    "target_confusions": res_c["target_confusions"],
                }
                print(f"[{reader_name}] C: iso={res_c['timing']['iso_s_per_item']:.4f}s/item")
        report["readers"][reader_name] = reader_out

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
