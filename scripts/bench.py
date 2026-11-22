#!/usr/bin/env python3
"""Run the DeepCursive coverage benchmark (symbols, formulas, text).

Examples:
    .venv/bin/python scripts/bench.py --system print --parts symbols,formulas,text --out outputs/bench/print
    .venv/bin/python scripts/bench.py --system style:IME --parts symbols,formulas,text --out outputs/bench/IME
    .venv/bin/python scripts/bench.py --system model:data/runs/pilot-v2/last.pt --parts symbols,formulas --out outputs/bench/pilot-v2 --device cpu
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from deepcursive.bench import (  # noqa: E402
    DEFAULT_BENCH_DIR,
    TextJudge,
    parse_parts_spec,
    parse_system_spec,
    run_benchmark,
)
from deepcursive.eval.judges import Judge  # noqa: E402
from deepcursive.eval.runner import DEFAULT_RASTER_CONFIG_PATH  # noqa: E402
from deepcursive.eval.systems import ScrawlerSystem  # noqa: E402
from deepcursive.scrawler_glyphs import GlyphSource  # noqa: E402
from deepcursive.symbols import SymbolBank  # noqa: E402


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the DeepCursive coverage benchmark (symbols, formulas, text)."
    )
    parser.add_argument(
        "--system",
        required=True,
        help="System to evaluate: 'print', 'print+scrawler[:REF]', 'style:IME[+scrawler[:REF]]', 'model:CHECKPOINT', or 'scrawler:REF'.",
    )
    parser.add_argument(
        "--parts",
        nargs="+",
        default=["symbols,formulas"],
        help="Comma-separated or space-separated parts: symbols, formulas, text (or text_hr, text_en).",
    )
    parser.add_argument(
        "--out",
        dest="out_dir",
        type=Path,
        required=True,
        help="Output directory for report.md and report.json.",
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=[0, 1, 2, 3, 4],
        help="Random seeds to evaluate per item (default: 0 1 2 3 4).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Evaluate only the first N items per part (for quick checks and tests).",
    )
    parser.add_argument(
        "--device",
        default="auto",
        help="Torch device for 'model:CHECKPOINT' or 'scrawler:REF' (default: auto; cpu for model if auto).",
    )
    parser.add_argument(
        "--judge",
        default="texteller",
        choices=["texteller", "pix2text", "fake"],
        help="Formula recognizer backend (default: texteller).",
    )
    parser.add_argument(
        "--judge-batch-size",
        type=int,
        default=8,
        help="Judge image batch size (default: 8).",
    )
    parser.add_argument(
        "--local-files-only",
        action="store_true",
        help="Load judge weights from local cache only.",
    )
    parser.add_argument(
        "--bench-dir",
        type=Path,
        default=DEFAULT_BENCH_DIR,
        help=f"Directory with benchmark TSV files (default: {DEFAULT_BENCH_DIR}).",
    )
    parser.add_argument(
        "--raster-config",
        type=Path,
        default=DEFAULT_RASTER_CONFIG_PATH,
        help=f"Rasterization settings JSON (default: {DEFAULT_RASTER_CONFIG_PATH}).",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Disable persistent image-hash judge cache.",
    )
    return parser.parse_args(argv)


def main(
    argv: list[str] | None = None,
    *,
    judge: Judge | None = None,
    bank: SymbolBank | None = None,
    scrawler_sys: ScrawlerSystem | None = None,
    glyph_source: GlyphSource | None = None,
    local_text_judge: TextJudge | None = None,
    vlm_text_judge: TextJudge | None = None,
    cache_dir: Path | None = None,
) -> int:
    args = parse_args(argv)
    try:
        spec = parse_system_spec(args.system)
        parse_parts_spec(args.parts)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    if args.limit is not None and args.limit < 1:
        print("Error: --limit must be >= 1", file=sys.stderr)
        return 2

    effective_device = "cpu" if (args.device == "auto" and spec.kind == "model") else args.device

    try:
        run_benchmark(
            system=args.system,
            parts=args.parts,
            out_dir=args.out_dir,
            seeds=args.seeds,
            limit=args.limit,
            device=effective_device,
            judge=judge,
            judge_name=args.judge,
            judge_batch_size=args.judge_batch_size,
            local_files_only=args.local_files_only,
            bench_dir=args.bench_dir,
            raster_config_path=args.raster_config,
            bank=bank,
            scrawler_sys=scrawler_sys,
            glyph_source=glyph_source,
            local_text_judge=local_text_judge,
            vlm_text_judge=vlm_text_judge,
            use_judge_cache=not args.no_cache,
            cache_dir=cache_dir,
        )
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
