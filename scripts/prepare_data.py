#!/usr/bin/env python3
"""Tokenize MathWriting into compact arrays for training the formula model.

Usage:
    .venv/bin/python scripts/prepare_data.py                  # all splits
    .venv/bin/python scripts/prepare_data.py --limit 2000     # quick subset

Output goes to ``<data>/prepared/<name>/`` (derived from MathWriting, so it
stays out of the repository).
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from deepcursive.model.data import prepare_all  # noqa: E402
from deepcursive.model.inkcode import InkCodec  # noqa: E402
from deepcursive.paths import data_dir, mathwriting_dir  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=None, help="MathWriting directory (default: data dir)")
    parser.add_argument("--out", type=Path, default=None, help="output directory (default: <data>/prepared/v1)")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    parser.add_argument("--limit", type=int, default=None, help="only the first N files per split")
    parser.add_argument("--step", type=float, default=InkCodec.step, help="pen step length in model units")
    parser.add_argument("--max-ink-tokens", type=int, default=1024)
    args = parser.parse_args()

    root = args.root or mathwriting_dir()
    out = args.out or data_dir() / "prepared" / "v1"
    started = time.monotonic()
    meta = prepare_all(
        out,
        codec=InkCodec(step=args.step),
        root=root,
        workers=args.workers,
        max_ink_tokens=args.max_ink_tokens,
        limit=args.limit,
    )
    total = sum(c["ink_tokens"] for c in meta["counts"].values())
    print(
        f"done in {(time.monotonic() - started) / 60:.1f} min: {out}, "
        f"{total / 1e6:.1f}M ink tokens, LaTeX vocabulary {len(meta['latex_vocab'])}"
    )


if __name__ == "__main__":
    main()
