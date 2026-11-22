#!/usr/bin/env python3
"""Measure formula legibility (CER, ExpRate) on a fixed MathWriting eval set.

Example (pilot continuation gate after training):
    .venv/bin/python scripts/eval_legibility.py \
        --set eval/formula_devset.txt \
        --systems human mathtext model \
        --checkpoint data/runs/pilot-s/last.pt \
        --judge texteller \
        --out outputs/eval/pilot-s \
        --gate
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

# Allow direct execution without an editable install or PYTHONPATH=src.
_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from deepcursive.eval.judges import Judge
from deepcursive.eval.runner import (
    DEFAULT_RASTER_CONFIG_PATH,
    build_systems,
    run_evaluation,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate formula legibility (CER / ExpRate) on a fixed eval set."
    )
    parser.add_argument(
        "--set",
        dest="set_path",
        type=Path,
        required=True,
        help="Path to stratified eval ID list (e.g. eval/formula_devset.txt).",
    )
    parser.add_argument(
        "--split",
        default=None,
        choices=["train", "valid", "test", "symbols", "synthetic"],
        help="Override MathWriting split name (default: read from --set header).",
    )
    parser.add_argument(
        "--systems",
        nargs="+",
        default=["human"],
        choices=["human", "mathtext", "mathtext+scrawler", "model", "scrawler"],
        help="Systems to evaluate (default: human).",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Path to model checkpoint (last.pt / best.pt / snapshot); required if 'model' is selected.",
    )
    parser.add_argument(
        "--scrawler-ref",
        default=None,
        help="Writer reference for 'scrawler': .npy path or saved text style name (default: Scrawler examples/ref_hwr200.npy).",
    )
    parser.add_argument(
        "--judge",
        default="texteller",
        choices=["texteller", "pix2text", "fake"],
        help="Formula recognizer backend (default: texteller, always on CPU).",
    )
    parser.add_argument(
        "--out",
        dest="out_dir",
        type=Path,
        required=True,
        help="Output directory for results.json and summary.md.",
    )
    parser.add_argument(
        "--raster-config",
        type=Path,
        default=DEFAULT_RASTER_CONFIG_PATH,
        help=f"Rasterization settings JSON (default: {DEFAULT_RASTER_CONFIG_PATH}).",
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=None,
        help="MathWriting root directory (default: $DEEPCURSIVE_DATA/mathwriting-2024).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Evaluate only the first N formulas from the set (for quick smoke checks).",
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=1,
        help="Number of model samples per formula for best-of-N (default: 1; N>1 also reports N=1).",
    )
    parser.add_argument("--temperature", type=float, default=0.7, help="Model sampling temperature.")
    parser.add_argument("--top-p", type=float, default=0.95, help="Model nucleus sampling top-p.")
    parser.add_argument("--seed", type=int, default=0, help="Sampling random seed (default: 0).")
    parser.add_argument("--max-ink-len", type=int, default=1024, help="Max ink tokens generated per formula.")
    parser.add_argument("--device", default="auto", help="Torch device for 'model'/'scrawler' systems (default: auto).")
    parser.add_argument("--model-batch-size", type=int, default=16, help="Batch size for model sampling.")
    parser.add_argument(
        "--judge-batch-size",
        type=int,
        default=None,
        help="Override judge image batch size (default: backend default, 4 for texteller).",
    )
    parser.add_argument(
        "--local-files-only",
        action="store_true",
        help="Refuse HuggingFace downloads and load judge weights from local cache only.",
    )
    parser.add_argument(
        "--gate",
        action="store_true",
        help="Return exit code 0 ONLY if the pilot continuation gate passes (human + model required).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None, *, judge: Judge | None = None) -> int:
    args = parse_args(argv)
    if args.limit is not None and args.limit < 1:
        print("--limit must be >= 1", file=sys.stderr)
        return 2
    if args.samples < 1:
        print("--samples must be >= 1", file=sys.stderr)
        return 2

    try:
        systems = build_systems(
            args.systems,
            checkpoint=args.checkpoint,
            device=args.device,
            temperature=args.temperature,
            top_p=args.top_p,
            max_ink_len=args.max_ink_len,
            model_batch_size=args.model_batch_size,
            scrawler_ref=args.scrawler_ref,
        )
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    results, gate = run_evaluation(
        set_path=args.set_path,
        systems=systems,
        out_dir=args.out_dir,
        judge=judge,
        judge_name=args.judge,
        judge_batch_size=args.judge_batch_size,
        local_files_only=args.local_files_only,
        split=args.split,
        data_root=args.data_root,
        raster_config_path=args.raster_config,
        limit=args.limit,
        num_samples=args.samples,
        seed=args.seed,
        temperature=args.temperature,
        top_p=args.top_p,
    )

    print(f"\nWrote {args.out_dir / 'results.json'} and {args.out_dir / 'summary.md'}")

    if gate is not None:
        u_str = "n/a" if gate.human_short_cer is None else f"{gate.human_short_cer:.4f}"
        m_str = "n/a" if gate.model_short_cer is None else f"{gate.model_short_cer:.4f}"
        f_str = "n/a" if gate.short_finished_rate is None else f"{100 * gate.short_finished_rate:.1f}%"
        r_str = "n/a" if gate.shuffled_ratio is None else f"{gate.shuffled_ratio:.4f}"
        print(
            f"PILOT GATE: {gate.outcome_hr} ({gate.outcome}) | "
            f"U={u_str}, model_short={m_str}, finished_short={f_str}, "
            f"shuffled_ratio={r_str} — {gate.reason}"
        )
    elif args.gate:
        print(
            "PILOT GATE: cannot evaluate (both 'human' and 'model' systems must be present and available).",
            file=sys.stderr,
        )
        return 1

    if args.gate:
        return 0 if (gate is not None and gate.passed) else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
