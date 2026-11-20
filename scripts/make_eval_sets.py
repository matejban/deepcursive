#!/usr/bin/env python3
"""Generate fixed length-stratified MathWriting evaluation sets.

Writes only sample IDs and length-quartile labels (no InkML or LaTeX data):
  - ``eval/formula_devset.txt``: 200 formulas from ``valid`` (50 per quartile, seed 0)
  - ``eval/formula_testset.txt``: 500 formulas from ``test`` (125 per quartile, seed 0)
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from deepcursive.eval.sets import build_eval_set, format_eval_set, write_eval_set
from deepcursive.paths import REPO_ROOT


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build fixed MathWriting evaluation ID lists.")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "eval",
        help="Directory for formula_devset.txt and formula_testset.txt (default: eval/).",
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=None,
        help="MathWriting root directory (default: $DEEPCURSIVE_DATA/mathwriting-2024).",
    )
    parser.add_argument("--seed", type=int, default=0, help="Random seed (default: 0).")
    parser.add_argument(
        "--dev-per-quartile",
        type=int,
        default=50,
        help="Samples per quartile in formula_devset.txt (default: 50 -> 200 total).",
    )
    parser.add_argument(
        "--test-per-quartile",
        type=int,
        default=125,
        help="Samples per quartile in formula_testset.txt (default: 125 -> 500 total).",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify existing files match newly generated output without overwriting.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    targets = [
        ("valid", args.dev_per_quartile, args.out_dir / "formula_devset.txt"),
        ("test", args.test_per_quartile, args.out_dir / "formula_testset.txt"),
    ]
    for split, per_q, path in targets:
        eval_set = build_eval_set(
            split, per_quartile=per_q, seed=args.seed, root=args.data_root
        )
        rendered = format_eval_set(eval_set)
        if args.check:
            if not path.is_file():
                print(f"MISSING: {path}", file=sys.stderr)
                return 1
            existing = path.read_text(encoding="utf-8")
            if existing != rendered:
                print(f"MISMATCH: {path} differs from regenerated set", file=sys.stderr)
                return 1
            print(f"OK: {path} ({len(eval_set)} samples)")
        else:
            write_eval_set(eval_set, path)
            print(f"Wrote {path} ({len(eval_set)} samples from {split}, mode={eval_set.quartile_mode})")
            for spec in eval_set.quartiles:
                print(
                    f"  {spec.quartile}: tokens {spec.min_tokens}..{spec.max_tokens} "
                    f"(pool={spec.pool_size}, selected={spec.selected})"
                )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
