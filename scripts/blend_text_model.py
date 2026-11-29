#!/usr/bin/env python3
"""Blend a fine-tuned Scrawler text model with the published bilingual weights and pick alpha.

Evaluates blend weights (default: 0, 0.25, 0.5, 0.75, 1.0) on:
  (a) 20 Croatian sentences (10 existing + 10 new with č ć š ž đ and digits),
      reporting Scrawler CTC CER (best-of-2 and best-of-4) and optional Apple
      Vision (cs-CZ) second-reader CER;
  (b) Style similarity (Scrawler writer-classifier cosine + slant, letter
      height/width ratio, word spacing) against real owner lines from locked
      test pages (``statistika_i_podjela.json``) and/or training holdout lines.

Selects the largest alpha with CER <= ``--max-cer`` (default 0.05, best-of-4),
optionally saves the chosen blended checkpoint as a text style under
``$DEEPCURSIVE_DATA/styles/<NAME>/``, and renders a side-by-side comparison
sheet (PNG + vector PDF).
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys
import tempfile
import time
from typing import Any

import numpy as np

_REPO_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_REPO_SRC) not in sys.path:
    sys.path.insert(0, str(_REPO_SRC))

from deepcursive.paths import data_dir
from deepcursive.textmodel.backend import ScrawlerBackend, default_scrawler_dir, enable_mps_fallback_for_process
from deepcursive.textmodel.blend import (
    DEFAULT_BLEND_ALPHAS,
    DEFAULT_EVAL_SENTENCES,
    EXISTING_EVAL_SENTENCES,
    NEW_CROATIAN_EVAL_SENTENCES,
    BlendAlphaResult,
    ComparisonCell,
    LineGeometry,
    blend_checkpoints,
    evaluate_backend_on_sentences,
    load_locked_test_lines,
    mean_pairwise_style_similarity,
    measure_line_geometry,
    render_comparison_sheet,
    select_blend_alpha,
    summarize_geometries,
)
from deepcursive.textmodel.dataset import load_dataset
from deepcursive.textmodel.strokes import TextLine, strokes_to_deltas
from deepcursive.textmodel.style_store import (
    TextStyle,
    TextStyleError,
    check_style_overwrite,
    load_text_style,
    save_text_style,
)

# Indices into DEFAULT_EVAL_SENTENCES (0..19) used for the 8-row comparison sheet:
# 5 real holdout sentences (indices 5..9, where real owner strokes exist)
# + 3 new Croatian + digits sentences (indices 10, 11, 13).
DEFAULT_COMPARISON_INDICES: tuple[int, ...] = (5, 6, 7, 8, 9, 10, 11, 13)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Sweep weight blends between published and fine-tuned Scrawler text models.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument("--checkpoint", type=Path, required=True, help="fine-tuned Scrawler checkpoint (.pt)")
    ap.add_argument(
        "--style",
        required=True,
        help="base writer text style name or path (provides reference line and diacritic marks)",
    )
    ap.add_argument(
        "--alphas",
        nargs="+",
        type=float,
        default=list(DEFAULT_BLEND_ALPHAS),
        help="fine-tuned blend weights in [0, 1] to evaluate",
    )
    ap.add_argument("--attempts", type=int, default=4, help="diffusion attempts per sentence (best-of-N)")
    ap.add_argument("--max-cer", type=float, default=0.05, help="maximum allowed mean CER (best-of-N) for selection")
    ap.add_argument(
        "--vocab-mode",
        choices=("base", "expanded"),
        default="base",
        help="'base' aligns null_token back into 362-token vocab so diacritic overlays remain active; "
        "'expanded' keeps fine-tuned expanded vocab",
    )
    ap.add_argument("--device", default="cpu", choices=("cpu", "mps", "cuda"), help="inference device")
    ap.add_argument("--scrawler-dir", type=Path, default=None, help="Scrawler-open checkout path")
    ap.add_argument("--seed", type=int, default=0, help="base random seed")
    ap.add_argument("--vision", action="store_true", help="also evaluate with Apple Vision (cs-CZ) if available")
    ap.add_argument("--vision-python", type=Path, default=None, help="override venv-reader python for Apple Vision")

    # Locked test pages and holdout prose lines
    ap.add_argument("--split-json", type=Path, default=None, help="path to statistika_i_podjela.json (read-only)")
    ap.add_argument("--biljeske-dir", type=Path, default=None, help="path to data/biljeske directory (read-only)")
    ap.add_argument("--locked-max", type=int, default=30, help="number of real locked test-page lines to compare")
    ap.add_argument("--holdout-lines", nargs="*", type=Path, default=None, help="line JSON/JSONL files for holdout matching")
    ap.add_argument("--holdout-transcriptions", nargs="*", type=Path, default=None, help="transcription JSON files for holdout")
    ap.add_argument("--holdout-ids", nargs="*", default=(), help="holdout line IDs excluded from training")

    # Outputs
    ap.add_argument("--save-style", default=None, help="save selected blended model as text style NAME under data/styles/")
    ap.add_argument("--force", action="store_true", help="overwrite --save-style if it already exists")
    ap.add_argument("--out-json", type=Path, default=None, help="write full JSON report to this path")
    ap.add_argument(
        "--comparison-out",
        type=Path,
        default=None,
        help="output path stem for owner comparison sheet (writes <stem>.png and <stem>.pdf)",
    )
    return ap


def _find_holdout_lines(
    line_paths: list[Path] | None,
    trans_paths: list[Path] | None,
    holdout_ids: list[str],
) -> list[TextLine]:
    if not line_paths:
        return []
    all_prose = load_dataset(line_paths, transcriptions=trans_paths or None, prose_only=True, require_text=True)
    if not holdout_ids:
        return all_prose
    found: list[TextLine] = []
    unmatched: list[str] = []
    for hid in holdout_ids:
        doc_part, _, short_part = hid.partition(":")
        matched = False
        for ln in all_prose:
            if ln.id == hid or (short_part and ln.id.endswith(short_part) and doc_part in ln.id):
                found.append(ln)
                matched = True
                break
        if not matched:
            unmatched.append(hid)
    if unmatched:
        print(
            f"warning: {len(unmatched)} of {len(holdout_ids)} --holdout-ids did not match any line: "
            + ", ".join(unmatched),
            file=sys.stderr,
        )
    return found


def _format_table(rows: list[BlendAlphaResult], chosen_alpha: float) -> str:
    header = (
        f"{'alpha':>6} | {'CER(4)':>7} | {'CER(2)':>7} | {'VisCER':>7} | {'refCos':>6} | "
        f"{'hldCos':>6} | {'tstCos':>6} | {'slant':>6} | {'aspect':>6} | {'wspace':>6}"
    )
    sep = "-" * len(header)
    lines = [header, sep]
    for r in rows:
        mark = "*" if abs(r.alpha - chosen_alpha) < 1e-9 else " "
        vc = f"{r.vision_cer_best4:.3f}" if r.vision_cer_best4 is not None else "  n/a"
        hc = f"{r.holdout_cos:.3f}" if r.holdout_cos is not None else "  n/a"
        tc = f"{r.locked_test_cos:.3f}" if r.locked_test_cos is not None else "  n/a"
        sl = f"{r.geom_gen.slant_deg:+.1f}" if r.geom_gen is not None else "  n/a"
        asp = f"{r.geom_gen.letter_aspect:.2f}" if r.geom_gen is not None else "  n/a"
        ws = f"{r.geom_gen.word_spacing:.2f}" if r.geom_gen is not None else "  n/a"
        lines.append(
            f"{r.alpha:5.2f}{mark} | {r.cer_best4:7.3f} | {r.cer_best2:7.3f} | {vc:>7} | "
            f"{r.ref_cos_best4:6.3f} | {hc:>6} | {tc:>6} | {sl:>6} | {asp:>6} | {ws:>6}"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if not args.checkpoint.is_file():
        print(f"error: checkpoint not found: {args.checkpoint}", file=sys.stderr)
        return 2
    if args.save_style:
        try:
            check_style_overwrite(args.save_style, overwrite=args.force)
        except TextStyleError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2

    if args.device == "mps":
        enable_mps_fallback_for_process(args.device)

    t_start = time.perf_counter()
    style = load_text_style(args.style)
    scr_dir = args.scrawler_dir or default_scrawler_dir()

    # Load holdout lines (paired same-text evaluation).
    holdout_lines = _find_holdout_lines(args.holdout_lines, args.holdout_transcriptions, list(args.holdout_ids))
    # Map holdout text -> real TextLine for paired similarity & comparison sheet.
    holdout_by_text: dict[str, TextLine] = {ln.text: ln for ln in holdout_lines if ln.text}

    # Build 20-sentence evaluation list: 5 fixed + up to 5 real holdout sentences (or fallback) + 10 new Croatian/digit sentences.
    holdout_texts = [ln.text for ln in holdout_lines if ln.text and ln.id != style.primary_line.id][:5]
    if len(holdout_texts) < 5:
        fallback_five = list(EXISTING_EVAL_SENTENCES[5:10])
        holdout_texts = (holdout_texts + [s for s in fallback_five if s not in holdout_texts])[:5]
    eval_sentences: list[str] = list(EXISTING_EVAL_SENTENCES[:5]) + holdout_texts + list(NEW_CROATIAN_EVAL_SENTENCES)

    # Load locked test-page lines (strictly read-only).
    split_json = args.split_json
    biljeske_dir = args.biljeske_dir
    locked_lines: list[TextLine] = []
    locked_transcribed = 0
    if split_json is not None and biljeske_dir is not None and split_json.is_file() and biljeske_dir.is_dir():
        locked_lines, locked_transcribed = load_locked_test_lines(
            split_json, biljeske_dir, max_lines=args.locked_max, seed=args.seed
        )

    # Real line geometry baselines.
    paired_holdout_reals = [holdout_by_text[s] for s in eval_sentences if s in holdout_by_text]
    paired_holdout_indices = [i for i, s in enumerate(eval_sentences) if s in holdout_by_text]
    geom_holdout_real = (
        summarize_geometries([measure_line_geometry(ln.strokes, text=ln.text) for ln in paired_holdout_reals])
        if paired_holdout_reals
        else None
    )
    geom_locked_real = (
        summarize_geometries([measure_line_geometry(ln.strokes, text=ln.text) for ln in locked_lines])
        if locked_lines
        else None
    )

    print(
        f"Style={style.name} | checkpoint={args.checkpoint.name} | vocab_mode={args.vocab_mode} | "
        f"sentences={len(eval_sentences)} | attempts={args.attempts} | "
        f"paired_holdout={len(paired_holdout_reals)} | locked_test={len(locked_lines)} "
        f"(transcribed={locked_transcribed})",
        flush=True,
    )

    results: list[BlendAlphaResult] = []
    per_alpha_eval: dict[float, dict[str, Any]] = {}
    blended_by_alpha: dict[float, Path] = {}
    alphas_sorted = sorted(dict.fromkeys(float(a) for a in args.alphas))

    with tempfile.TemporaryDirectory(prefix="dc_blend_") as tmpdir:
        tmp = Path(tmpdir)
        for alpha in alphas_sorted:
            t_a = time.perf_counter()
            if alpha == 0.0:
                ckpt_for_alpha: Path | None = None
            else:
                ckpt_for_alpha = tmp / f"blend_{alpha:.3f}.pt"
                blend_checkpoints(
                    args.checkpoint,
                    alpha,
                    scrawler_dir=scr_dir,
                    vocab_mode=args.vocab_mode,
                    out_path=ckpt_for_alpha,
                )
                blended_by_alpha[alpha] = ckpt_for_alpha

            backend = ScrawlerBackend(scrawler_dir=scr_dir, device=args.device, checkpoint=ckpt_for_alpha)
            ev = evaluate_backend_on_sentences(
                backend,
                style,
                eval_sentences,
                attempts=args.attempts,
                seed_offset=args.seed,
                use_vision=args.vision,
                vision_python=args.vision_python,
            )

            # Same-text paired style similarity on holdout lines.
            holdout_cos: float | None = None
            if paired_holdout_reals:
                gen_holdout_deltas = [ev["deltas"][i] for i in paired_holdout_indices]
                holdout_cos = mean_pairwise_style_similarity(
                    backend, gen_holdout_deltas, paired_holdout_reals, paired=True
                )

            # Style similarity against real locked test-page lines.
            locked_cos: float | None = None
            if locked_lines:
                locked_cos = mean_pairwise_style_similarity(
                    backend, ev["deltas"], locked_lines, paired=False
                )

            # Geometry measured on the same holdout sentences (text-aware) and text-free for locked-test comparison.
            geom_gen_holdout = (
                summarize_geometries(
                    [measure_line_geometry(ev["strokes"][i], text=eval_sentences[i]) for i in paired_holdout_indices]
                )
                if paired_holdout_indices
                else None
            )
            geom_gen_textfree = summarize_geometries(
                [measure_line_geometry(st, text="") for st in ev["strokes"]]
            )
            row = BlendAlphaResult(
                alpha=alpha,
                cer_best4=ev["mean_cer_best4"],
                cer_best2=ev["mean_cer_best2"],
                cer_raw_best4=ev["mean_cer_raw_best4"],
                vision_cer_best4=ev["mean_vision_cer"],
                vision_cer_folded_best4=ev["mean_vision_cer_folded"],
                ref_cos_best4=ev["mean_cos"],
                holdout_cos=holdout_cos,
                locked_test_cos=locked_cos,
                geom_gen=ev["mean_geometry"],
                geom_gen_holdout=geom_gen_holdout,
                geom_gen_textfree=geom_gen_textfree,
                geom_holdout_real=geom_holdout_real,
                geom_locked_real=geom_locked_real,
            )
            results.append(row)
            per_alpha_eval[alpha] = ev
            dt = time.perf_counter() - t_a
            print(
                f"  alpha={alpha:.2f} done in {dt:.1f}s | CER(4)={row.cer_best4:.3f} "
                f"CER(2)={row.cer_best2:.3f} vis={row.vision_cer_best4} "
                f"refCos={row.ref_cos_best4:.3f} hldCos={row.holdout_cos} tstCos={row.locked_test_cos}",
                flush=True,
            )

        chosen, threshold_met = select_blend_alpha(results, max_cer=args.max_cer, cer_attr="cer_best4")
        print("\n" + _format_table(results, chosen.alpha), flush=True)
        if geom_holdout_real is not None:
            print(
                f"Real holdout geometry (n={len(paired_holdout_reals)}): "
                f"slant={geom_holdout_real.slant_deg:+.1f} deg, "
                f"aspect={geom_holdout_real.letter_aspect:.2f}, "
                f"word_spacing={geom_holdout_real.word_spacing:.2f}",
                flush=True,
            )
        if geom_locked_real is not None:
            print(
                f"Real locked-test geometry (n={len(locked_lines)}, text-free): "
                f"slant={geom_locked_real.slant_deg:+.1f} deg, "
                f"aspect={geom_locked_real.letter_aspect:.2f}, "
                f"word_spacing={geom_locked_real.word_spacing:.2f}",
                flush=True,
            )
        status_msg = "meets" if threshold_met else "FALLBACK (exceeds)"
        print(
            f"\nSelected alpha={chosen.alpha:.2f} ({status_msg} max_cer={args.max_cer:.3f}; "
            f"CER(4)={chosen.cer_best4:.3f}, refCos={chosen.ref_cos_best4:.3f})",
            flush=True,
        )
        if not threshold_met:
            print(
                f"warning: no blend alpha met max_cer={args.max_cer:.3f}; "
                f"fell back to alpha={chosen.alpha:.2f} (CER={chosen.cer_best4:.3f}).",
                file=sys.stderr,
            )

        # Save chosen blended style atomically if requested.
        saved_style_dir: Path | None = None
        if args.save_style:
            target = check_style_overwrite(args.save_style, overwrite=args.force)
            staged_ckpt: Path | None = None
            if chosen.alpha > 0.0:
                staged_ckpt = blended_by_alpha.get(chosen.alpha)
                if staged_ckpt is None or not staged_ckpt.is_file():
                    staged_ckpt = tmp / "chosen_text_ckpt.pt"
                    blend_checkpoints(
                        args.checkpoint,
                        chosen.alpha,
                        scrawler_dir=scr_dir,
                        vocab_mode=args.vocab_mode,
                        out_path=staged_ckpt,
                    )
            extra_files: dict[str, Path] = {}
            if style.path is not None:
                for extra_file in ("bank.npz", "meta.json", "LICENSE.txt", "README.txt"):
                    src_f = style.path / extra_file
                    dst_f = target / extra_file
                    if src_f.is_file() and (args.force or not dst_f.exists()):
                        extra_files[extra_file] = src_f
            blend_meta = {
                "alpha": chosen.alpha,
                "max_cer": args.max_cer,
                "threshold_met": threshold_met,
                "vocab_mode": args.vocab_mode,
                "source_checkpoint": args.checkpoint.name,
                "cer_best4": round(chosen.cer_best4, 4),
                "ref_cos_best4": round(chosen.ref_cos_best4, 4),
                "holdout_cos": round(chosen.holdout_cos, 4) if chosen.holdout_cos is not None else None,
                "locked_test_cos": round(chosen.locked_test_cos, 4) if chosen.locked_test_cos is not None else None,
            }
            save_text_style(
                name=args.save_style,
                ref_lines=style.ref_lines,
                diacritic_marks=style.diacritic_marks or None,
                stage_checkpoint=staged_ckpt,
                extra_meta={"blend": blend_meta},
                extra_files=extra_files or None,
                sources=list(style.sources) + [f"blend:{args.checkpoint.name}@alpha={chosen.alpha:.2f}"],
                primary_index=style.primary_index,
                step=style.step,
                overwrite=args.force,
            )
            saved_style_dir = target
            print(f"Saved blended text style '{args.save_style}' to {target}", flush=True)

        # Render comparison sheet if requested.
        comp_png: Path | None = None
        comp_pdf: Path | None = None
        if args.comparison_out is not None:
            comp_indices = [i for i in DEFAULT_COMPARISON_INDICES if i < len(eval_sentences)]
            comp_sents = [eval_sentences[i] for i in comp_indices]

            # Build real owner column.
            real_cells: list[ComparisonCell] = []
            for s in comp_sents:
                rl = holdout_by_text.get(s)
                if rl is not None:
                    real_cells.append(ComparisonCell(strokes=rl.strokes, note=rl.id))
                else:
                    real_cells.append(ComparisonCell(strokes=None, note="— (nova rečenica)"))

            def _col_for_alpha(a: float, label: str) -> tuple[str, list[ComparisonCell]]:
                # Match closest evaluated alpha.
                matched = min(per_alpha_eval.keys(), key=lambda k: abs(k - a))
                ev_a = per_alpha_eval[matched]
                cells: list[ComparisonCell] = []
                for idx in comp_indices:
                    item = ev_a["per_line"][idx]
                    cells.append(
                        ComparisonCell(
                            strokes=ev_a["strokes"][idx],
                            cer=item["cer_best4"],
                            vision_cer=item.get("vision_cer"),
                            cos=item["cos"],
                        )
                    )
                return label, cells

            columns: list[tuple[str, list[ComparisonCell]]] = [
                ("Stvarni redak", real_cells),
                _col_for_alpha(0.0, "Bez treniranja (α=0)"),
                _col_for_alpha(0.25, "Mješavina α=0,25"),
                _col_for_alpha(0.5, "Mješavina α=0,50"),
                _col_for_alpha(chosen.alpha, f"Odabrana (α={chosen.alpha:.2f})"),
                _col_for_alpha(1.0, "Potpuno dotrenirano (α=1)"),
            ]
            stem = args.comparison_out
            comp_png, comp_pdf = render_comparison_sheet(
                comp_sents,
                columns,
                out_png=stem.with_suffix(".png"),
                out_pdf=stem.with_suffix(".pdf"),
                title=f"DeepCursive learn — {args.checkpoint.name} (odabrano α={chosen.alpha:.2f}, prag CER ≤ {args.max_cer:.2f})",
            )
            print(f"Wrote comparison sheet: {comp_png} and {comp_pdf}", flush=True)

        # Write full JSON report if requested.
        if args.out_json is not None:
            args.out_json.parent.mkdir(parents=True, exist_ok=True)
            report = {
                "checkpoint": str(args.checkpoint),
                "style": style.name,
                "vocab_mode": args.vocab_mode,
                "attempts": args.attempts,
                "max_cer": args.max_cer,
                "selected_alpha": chosen.alpha,
                "threshold_met": threshold_met,
                "locked_test_count": len(locked_lines),
                "locked_test_transcribed": locked_transcribed,
                "holdout_paired_count": len(paired_holdout_reals),
                "holdout_ids_used": [ln.id for ln in paired_holdout_reals],
                "elapsed_s": round(time.perf_counter() - t_start, 2),
                "saved_style_dir": str(saved_style_dir) if saved_style_dir else None,
                "comparison_png": str(comp_png) if comp_png else None,
                "comparison_pdf": str(comp_pdf) if comp_pdf else None,
                "results": [r.to_dict() for r in results],
                "sentences": list(eval_sentences),
                "per_alpha_lines": {
                    f"{a:.2f}": per_alpha_eval[a]["per_line"] for a in alphas_sorted
                },
            }
            args.out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            print(f"Wrote report JSON: {args.out_json}", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
