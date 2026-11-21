#!/usr/bin/env python3
"""Generate fixed length-stratified MathWriting evaluation sets.

Writes only sample IDs and length-quartile labels (no InkML or LaTeX data):
  - ``eval/formula_devset.txt``: 200 formulas from ``valid`` (50 per quartile, seed 0)
  - ``eval/formula_valset_1000.txt``: 1000 formulas from ``valid`` (250 per quartile,
    seed 1, disjoint from ``formula_devset.txt`` with identical quartile boundaries)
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
        help=(
            "Directory for formula_devset.txt, formula_valset_1000.txt, "
            "and formula_testset.txt (default: eval/)."
        ),
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=None,
        help="MathWriting root directory (default: $DEEPCURSIVE_DATA/mathwriting-2024).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Random seed for devset and testset (default: 0).",
    )
    parser.add_argument(
        "--val-seed",
        type=int,
        default=1,
        help="Random seed for formula_valset_1000.txt (default: 1).",
    )
    parser.add_argument(
        "--dev-per-quartile",
        type=int,
        default=50,
        help="Samples per quartile in formula_devset.txt (default: 50 -> 200 total).",
    )
    parser.add_argument(
        "--val-per-quartile",
        type=int,
        default=250,
        help="Samples per quartile in formula_valset_1000.txt (default: 250 -> 1000 total).",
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
    dev_set = build_eval_set(
        "valid", per_quartile=args.dev_per_quartile, seed=args.seed, root=args.data_root
    )
    dev_ids = {item.sample_id for item in dev_set.items}
    val_set = build_eval_set(
        "valid",
        per_quartile=args.val_per_quartile,
        seed=args.val_seed,
        root=args.data_root,
        exclude_ids=dev_ids,
    )
    test_set = build_eval_set(
        "test", per_quartile=args.test_per_quartile, seed=args.seed, root=args.data_root
    )

    outputs = [
        ("valid", dev_set, args.out_dir / "formula_devset.txt"),
        ("valid", val_set, args.out_dir / "formula_valset_1000.txt"),
        ("test", test_set, args.out_dir / "formula_testset.txt"),
    ]
    for split, eval_set, path in outputs:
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
