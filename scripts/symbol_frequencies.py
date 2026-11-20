"""Count how often each symbol occurs in MathWriting labels.

The counts decide the fixed priority order of the punctuation and math rows
of the symbol template (``_BASIC`` and ``_MATH`` in
``deepcursive/template.py``). Only the order is shipped; the counts (derived
from MathWriting, CC BY-NC-SA 4.0) stay here. Usage::

    python scripts/symbol_frequencies.py            # valid split, top 250
    python scripts/symbol_frequencies.py --check    # is the template order still right?

Needs the dataset under ``$DEEPCURSIVE_DATA`` (see scripts/download_mathwriting.py).
"""

from __future__ import annotations

import argparse
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from deepcursive import mathwriting  # noqa: E402

_TOKEN = re.compile(r"\\[a-zA-Z]+|\\.|\S")
_LABEL = re.compile(r'type="normalizedLabel">(.*?)</annotation>', re.S)


def count_symbols(split: str = "valid", root: Path | None = None) -> Counter:
    counts: Counter = Counter()
    for path in mathwriting.list_split(split, root):
        m = _LABEL.search(path.read_text(encoding="utf-8"))
        if not m:
            continue
        label = m.group(1).replace("&lt;", "<").replace("&gt;", ">").replace("&amp;", "&")
        counts.update(_TOKEN.findall(label))
    return counts


# Rows whose order may differ from the counts: delimiter pairs stay together
# (the closing one may be counted a few times more or less).
_PAIRS = {(")", "("), ("]", "["), (r"\}", r"\{"), (r"\rangle", r"\langle")}


def token_of(label: str) -> str:
    r"""The token a template label is counted as (``\mathbb{R}`` -> ``\mathbb``)."""
    m = _TOKEN.match(label)
    return m.group(0) if m else label


def order_violations(counts: Counter, groups: tuple[str, ...] = ("punctuation", "math")) -> list[str]:
    r"""Rows of the template whose fixed order disagrees with ``counts``.

    Within a group a row must not be counted clearly more often (by more
    than 10 %) than a row before it; rows whose label is not a single token
    (``\mathbb{R}``) or that never occur are only required to come after
    every row that does occur.
    """
    from deepcursive.template import template_symbols

    out = []
    for group in groups:
        rows = [s for s in template_symbols(habits=False) if s.group == group]
        seen_zero = None
        for i, row in enumerate(rows):
            tok = token_of(row.label)
            n = counts.get(tok, 0) if tok == row.label else 0
            if n == 0:
                seen_zero = seen_zero or row.label
                continue
            if seen_zero:
                out.append(f"{group}: {row.label!r} ({n}) comes after {seen_zero!r}, which never occurs")
            for prev in rows[:i]:
                p = counts.get(prev.label, 0) if token_of(prev.label) == prev.label else 0
                if p and n > 1.1 * p and (row.label, prev.label) not in _PAIRS and (prev.label, row.label) not in _PAIRS:
                    out.append(f"{group}: {row.label!r} ({n}) comes after {prev.label!r} ({p})")
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--split", default="valid")
    parser.add_argument("--top", type=int, default=250)
    parser.add_argument("--check", action="store_true", help="check the template's priority order")
    args = parser.parse_args(argv)
    counts = count_symbols(args.split)
    if not counts:
        print("no labels found; is DEEPCURSIVE_DATA set?", file=sys.stderr)
        return 1
    if args.check:
        bad = order_violations(counts)
        for line in bad:
            print(line)
        return 1 if bad else 0
    for token, n in counts.most_common(args.top):
        print(f"{token!r}: {n},")
    return 0


if __name__ == "__main__":
    sys.exit(main())
