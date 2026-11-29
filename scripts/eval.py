#!/usr/bin/env python
"""Evaluate rendered handwritten documents against hard and soft targets.

Usage:
    python scripts/eval.py <document> [--targets eval/targets.yaml]
        [--out outputs/eval-doc/<name>] [--seeds 0 1] [--style NAME]
        [--reference-stats PATH.json] [--require-all]
        [--formula-judge auto|texteller|none] [--text-reader none|vision|qwen|vision+qwen]

Group 2 (formula readability on the page) uses the TexTeller judge when it is
installed (``--formula-judge auto``, the default); otherwise it is skipped with
a message, and ``--require-all`` turns that into a failure. Group 3 (text
readability per line) is informative until a usable reader exists (see
``eval/targets.yaml``) and runs only with ``--text-reader``.

Exit codes:
    0  all hard thresholds pass for every evaluated document and seed
    1  at least one hard threshold failed, a required local document is
       missing (--require-all), or the symbol bank is unavailable
    2  invalid arguments, missing input file, or malformed config/reference
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from deepcursive.doceval.config import DEFAULT_DOCS_DIR, DEFAULT_TARGETS_PATH, load_targets  # noqa: E402
from deepcursive.doceval.readability import build_formula_reader, build_text_reader  # noqa: E402
from deepcursive.doceval.report import write_reports  # noqa: E402
from deepcursive.doceval.runner import EvalSuiteReport, evaluate_suite  # noqa: E402
from deepcursive.engines.registry import ENGINE_NAMES  # noqa: E402
from deepcursive.paths import REPO_ROOT  # noqa: E402
from deepcursive.render import TEXT_ENGINE_NAMES  # noqa: E402
from deepcursive.styles import StyleError  # noqa: E402
from deepcursive.symbols import SymbolBankUnavailable  # noqa: E402
from deepcursive.textmodel.style_store import TextStyleError  # noqa: E402


def _nonneg_int(value: str) -> int:
    try:
        num = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"seed must be an integer, got {value!r}") from None
    if num < 0:
        raise argparse.ArgumentTypeError(f"seed must be 0 or greater, got {num}")
    return num


def _default_out_dir(inputs: list[Path]) -> Path:
    if len(inputs) == 1:
        p = inputs[0]
        name = p.stem if p.is_file() or p.suffix else (p.name or "all")
    else:
        name = "all"
    return REPO_ROOT / "outputs" / "eval-doc" / name


def _print_console_summary(suite: EvalSuiteReport, json_path: Path, md_path: Path) -> None:
    for sk in suite.skipped:
        prefix = "greška (nedostaje uz --require-all)" if suite.require_all else "preskočeno"
        print(f"{prefix}: {sk.rel_path} (traženo: {sk.expected_path})", file=sys.stderr)
    for m in suite.missing_groups:
        print(f"greška (nemjereno uz --require-all): {m}", file=sys.stderr)
    for doc in suite.documents:
        status = "PROLAZ" if doc.hard_passed else "PAD"
        failed_keys = sorted({
            c.key for sr in doc.seeds for c in sr.checks if c.kind == "hard" and not c.passed
        })
        extra = f" — pali tvrdi: {', '.join(failed_keys)}" if failed_keys else ""
        print(f"{doc.name}: {status} (sjemena: {','.join(str(sr.seed) for sr in doc.seeds)}){extra}")
        for sr in doc.seeds:
            fr, tr = sr.formula_readability, sr.text_readability
            parts = []
            if fr is not None and fr.status == "measured" and fr.cer is not None:
                parts.append(f"formule CER {fr.cer:.4f}, ExpRate {fr.exprate:.3f} ({fr.judged} formula)")
            if tr is not None and tr.status == "measured" and tr.cer is not None:
                diac = f", č ć đ š ž {tr.diacritic_errors}/{tr.diacritics}" if tr.diacritics else ""
                parts.append(f"tekst CER {tr.cer:.4f} ({tr.runs} redaka{diac})")
            if parts:
                print(f"  sjeme {sr.seed}: " + "; ".join(parts))
    overall = "PROLAZ" if suite.hard_passed else "PAD"
    print(f"Ukupno: {overall} (izlazni kod {suite.exit_code})")
    print(f"Izvještaji: {json_path} i {md_path}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate rendered DeepCursive documents.")
    parser.add_argument(
        "documents",
        nargs="*",
        type=Path,
        help="document (.md/.tex), directory (e.g. eval/docs), or YAML manifest "
             "(public.yaml, local.yaml, or $DEEPCURSIVE_DATA/eval-docs.yaml; default: eval/docs)",
    )
    parser.add_argument(
        "--targets",
        type=Path,
        default=DEFAULT_TARGETS_PATH,
        help="YAML file with hard and soft thresholds (default: eval/targets.yaml)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="output directory for report.json and report.md (default: outputs/eval-doc/<name>)",
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=_nonneg_int,
        default=None,
        help="seeds to evaluate (default: from targets.yaml, typically 0 1)",
    )
    parser.add_argument(
        "--style",
        default="generic",
        help="style pack name (default: generic)",
    )
    parser.add_argument(
        "--engine",
        choices=ENGINE_NAMES,
        default="mathtext",
        help="formula engine (default: mathtext)",
    )
    parser.add_argument(
        "--text-engine",
        choices=TEXT_ENGINE_NAMES,
        default="glyphs",
        help="text engine (default: glyphs; 'model' writes cursive prose via Scrawler)",
    )
    parser.add_argument(
        "--text-style",
        default=None,
        metavar="NAME",
        help="text style for --text-engine model (default: same as --style if it has one)",
    )
    parser.add_argument(
        "--text-device",
        choices=("cpu", "mps", "auto"),
        default="auto",
        help="torch device for --text-engine model (default: auto)",
    )
    parser.add_argument(
        "--reference-stats",
        type=Path,
        default=None,
        help="optional JSON with Group 5 reference median/range statistics "
        "(default: the appearance_reference section of the targets file, if present)",
    )
    parser.add_argument(
        "--require-all",
        action="store_true",
        help="fail with exit code 1 if any local document from local.yaml / $DEEPCURSIVE_DATA/eval-docs.yaml "
             "is missing, or if Group 2 (or a hard Group 3) cannot be measured",
    )
    parser.add_argument(
        "--formula-judge",
        choices=("auto", "texteller", "fake", "none"),
        default="auto",
        help="Group 2 judge (default: auto = TexTeller if installed, else skipped with a message)",
    )
    parser.add_argument(
        "--text-reader",
        choices=("none", "vision", "qwen", "vision+qwen"),
        default="none",
        help="Group 3 reader (default: none; vision+qwen = Apple Vision cs-CZ for lines, Qwen3-VL-2B for diacritics)",
    )
    args = parser.parse_args(argv)

    inputs = list(args.documents) if args.documents else [DEFAULT_DOCS_DIR]

    try:
        targets = load_targets(args.targets)
    except (OSError, ValueError) as exc:
        print(f"error: cannot load targets {args.targets}: {exc}", file=sys.stderr)
        return 2

    ref_stats = None
    if args.reference_stats is not None:
        try:
            ref_stats = json.loads(args.reference_stats.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            print(f"error: cannot load reference stats {args.reference_stats}: {exc}", file=sys.stderr)
            return 2

    judge_name = "texteller" if args.formula_judge == "auto" else args.formula_judge
    formula_reader, formula_reason = build_formula_reader(judge_name)
    if formula_reader is None and args.formula_judge != "none":
        print(f"skupina 2 se preskače: {formula_reason}", file=sys.stderr)
    text_reader, text_reason = build_text_reader(args.text_reader)
    if text_reader is None and args.text_reader != "none":
        print(f"skupina 3 se preskače: {text_reason}", file=sys.stderr)

    try:
        suite = evaluate_suite(
            inputs,
            targets=targets,
            targets_path=args.targets,
            seeds=args.seeds,
            style=args.style,
            engine=args.engine,
            text_engine=args.text_engine,
            text_style=args.text_style,
            text_device=args.text_device,
            reference_stats=ref_stats,
            reference_stats_path=args.reference_stats,
            require_all=args.require_all,
            warn=lambda msg: print(f"warning: {msg}", file=sys.stderr),
            formula_reader=formula_reader,
            text_reader=text_reader,
            formula_skip_reason=formula_reason or None,
            text_skip_reason=text_reason or None,
        )
    except (FileNotFoundError, ValueError, StyleError, TextStyleError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except SymbolBankUnavailable as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    finally:
        for reader in (formula_reader, text_reader):
            close = getattr(reader, "close", None)
            if callable(close):
                close()

    out_dir = args.out if args.out is not None else _default_out_dir(inputs)
    json_path, md_path = write_reports(suite, out_dir)
    _print_console_summary(suite, json_path, md_path)
    return suite.exit_code


if __name__ == "__main__":
    sys.exit(main())
