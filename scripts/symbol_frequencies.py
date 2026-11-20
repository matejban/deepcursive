"""Count how often each symbol occurs in MathWriting labels.

The counts order the rows of the symbol template
(``deepcursive.template.MATHWRITING_VALID_COUNTS``). Usage::

    python scripts/symbol_frequencies.py            # valid split, top 250
    python scripts/symbol_frequencies.py --check    # compare with the table in template.py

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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--split", default="valid")
    parser.add_argument("--top", type=int, default=250)
    parser.add_argument("--check", action="store_true", help="compare with template.py")
    args = parser.parse_args(argv)
    counts = count_symbols(args.split)
    if not counts:
        print("no labels found; is DEEPCURSIVE_DATA set?", file=sys.stderr)
        return 1
    if args.check:
        from deepcursive.template import MATHWRITING_VALID_COUNTS

        bad = {k: (v, counts.get(k, 0)) for k, v in MATHWRITING_VALID_COUNTS.items() if counts.get(k, 0) != v}
        for k, (old, new) in sorted(bad.items()):
            print(f"{k!r}: table {old}, dataset {new}")
        return 1 if bad else 0
    for token, n in counts.most_common(args.top):
        print(f"{token!r}: {n},")
    return 0


if __name__ == "__main__":
    sys.exit(main())
