#!/usr/bin/env python3
"""Measure training speed of the formula model on this machine (no data needed).

Usage:
    .venv/bin/python scripts/benchmark.py --presets s m --epochs 30
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from deepcursive.model.benchmark import estimate_hours, measure  # noqa: E402
from deepcursive.model.train import pick_device  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--presets", nargs="+", default=["s", "m"])
    parser.add_argument("--device", default="auto")
    parser.add_argument("--amp", nargs="+", default=None, choices=["on", "off"], help="default: both where it makes sense")
    parser.add_argument("--max-tokens", type=int, default=16384)
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--epochs", type=float, default=30, help="epochs to estimate total time for")
    parser.add_argument("--json", type=Path, default=None, help="also write results to this file")
    args = parser.parse_args()

    device = pick_device(args.device)
    amp_modes = args.amp or (["on", "off"] if device.type in ("cuda", "mps") else ["off"])
    results = []
    for name in args.presets:
        for amp in amp_modes:
            try:
                row = measure(name, device, amp == "on", max_tokens=args.max_tokens, steps=args.steps)
            except Exception as error:  # e.g. fp16 unsupported on this backend
                print(f"{name} amp={amp}: failed ({type(error).__name__}: {error})")
                continue
            row.update(estimate_hours(row["tokens_per_s"], args.epochs))
            results.append(row)
            print(
                f"{name} ({row['parameters_m']}M) on {row['device']} amp={amp}: "
                f"{row['tokens_per_s'] / 1e3:.1f}k tokens/s, {row['minutes_per_epoch']} min/epoch, "
                f"{row['hours_total']} h for {args.epochs:g} epochs"
                + ("" if row["finite_loss"] else "  [non-finite loss!]")
            )
    if args.json:
        args.json.write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
