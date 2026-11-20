#!/usr/bin/env python
"""Report which share of MathWriting labels MathtextEngine can lay out.

Usage: python scripts/mathtext_support.py [--split valid] [--limit 2000] [--show 20]

Needs only the dataset (no symbol bank): ``MathtextEngine.supports`` checks
whether mathtext can lay the label out. Rejected labels are grouped by reason.
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from deepcursive import mathwriting  # noqa: E402
from deepcursive.engines.base import UnsupportedFormula  # noqa: E402
from deepcursive.engines.mathtext import layout_formula  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--split", default="valid", choices=mathwriting.SPLITS)
    parser.add_argument("--limit", type=int, default=2000, help="first N files of the split (0 = all)")
    parser.add_argument("--show", type=int, default=20, help="rejected labels to print")
    args = parser.parse_args(argv)
    if not mathwriting.is_available():
        print("MathWriting not found; set DEEPCURSIVE_DATA", file=sys.stderr)
        return 1
    paths = mathwriting.list_split(args.split)
    if args.limit:
        paths = paths[: args.limit]
    reasons: Counter[str] = Counter()
    rejected: list[tuple[str, str]] = []
    for path in paths:
        label = mathwriting.label_of(mathwriting.read_inkml(path))
        try:
            layout_formula(label)
        except UnsupportedFormula as exc:
            reason = str(exc)[:70]
            reasons[reason] += 1
            rejected.append((label, reason))
    n = len(paths)
    ok = n - len(rejected)
    print(f"{args.split}: {ok}/{n} labels supported ({100.0 * ok / max(n, 1):.2f} %)")
    for reason, count in reasons.most_common(10):
        print(f"  {count:5d}  {reason}")
    for label, reason in rejected[: args.show]:
        print(f"  {label}    [{reason}]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
