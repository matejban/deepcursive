#!/usr/bin/env python3
"""Measure training speed of the formula model on this machine.

Usage:
    .venv/bin/python scripts/benchmark.py --presets s m --json benchmarks/m4.json   # data/prepared/v2 if present
    .venv/bin/python scripts/benchmark.py --presets s m --table   # no data: lengths from the embedded table

Batches are cut by the trainer's BatchSampler (same max_tokens, max_batch and
synthetic share), so tokens/s and hours for N optimizer steps match training.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from deepcursive.model.benchmark import (  # noqa: E402
    command_line,
    epoch_stats,
    estimate_hours,
    load_data,
    measure,
)
from deepcursive.model.data import BatchSampler  # noqa: E402
from deepcursive.model.train import TrainConfig, pick_device, resolve_max_memory_gb  # noqa: E402
from deepcursive.paths import data_dir  # noqa: E402


def main() -> None:
    d = TrainConfig(prepared_dir="", run_dir="")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--presets", nargs="+", default=["s", "m"])
    parser.add_argument("--device", default="auto")
    parser.add_argument("--amp", nargs="+", default=None, choices=["on", "off"], help="default: both where it makes sense")
    parser.add_argument(
        "--prepared", type=Path, default=None, help="prepared data dir (default: <data>/prepared/v2 if it exists)"
    )
    parser.add_argument("--table", action="store_true", help="ignore prepared data; use the embedded length table")
    parser.add_argument("--synthetic-fraction", type=float, default=d.synthetic_fraction)
    parser.add_argument("--no-synthetic", action="store_true", help="human inks only")
    parser.add_argument("--max-tokens", type=int, default=d.max_tokens)
    parser.add_argument("--max-batch", type=int, default=d.max_batch)
    parser.add_argument("--max-attention", type=int, default=d.max_attention, help="rows * longest**2 per batch")
    parser.add_argument("--max-memory-gb", type=float, default=None, help="stop a row above this (default: 16 on MPS; 0 = off)")
    parser.add_argument("--empty-cache-every", type=int, default=d.empty_cache_every, help="MPS: release cached blocks every N steps")
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--total-steps", type=int, default=d.total_steps, help="optimizer steps to estimate time for")
    parser.add_argument("--epochs", type=float, default=None, help="also estimate time for this many epochs")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--json", type=Path, default=None, help="also write results to this file")
    args = parser.parse_args()

    if args.table:
        args.prepared = None
    elif args.prepared is None and (data_dir() / "prepared" / "v2" / "meta.json").exists():
        args.prepared = data_dir() / "prepared" / "v2"
    device = pick_device(args.device)
    amp_modes = args.amp or (["on", "off"] if device.type in ("cuda", "mps") else ["off"])
    fraction = None if args.no_synthetic else args.synthetic_fraction
    data, latex_vocab, is_table = load_data(args.prepared, use_synthetic=not args.no_synthetic, seed=args.seed)
    max_memory_gb = resolve_max_memory_gb(args.max_memory_gb, device)
    sampler = BatchSampler(
        data, args.max_tokens, args.max_batch, seed=args.seed, synthetic_fraction=fraction, max_attention=args.max_attention
    )
    stats = epoch_stats(data, sampler, scale_to_full=is_table)
    print(
        f"data: {'embedded length table' if is_table else args.prepared}; per epoch "
        f"{stats['tokens_per_epoch_human_m']}M human + {stats['tokens_per_epoch_synthetic_m']}M synthetic tokens, "
        f"{stats['tokens_per_step']} tokens/step"
    )
    common = {
        "command": command_line(),
        "date": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "data": "table" if is_table else str(args.prepared),
        **stats,
    }
    results = []
    for name in args.presets:
        for amp in amp_modes:
            try:
                row = measure(
                    name,
                    device,
                    amp == "on",
                    data,
                    latex_vocab,
                    max_tokens=args.max_tokens,
                    max_batch=args.max_batch,
                    synthetic_fraction=fraction,
                    steps=args.steps,
                    warmup=args.warmup,
                    seed=args.seed,
                    max_attention=args.max_attention,
                    max_memory_gb=max_memory_gb,
                    empty_cache_every=args.empty_cache_every,
                )
            except Exception as error:  # e.g. fp16 unsupported on this backend
                print(f"{name} amp={amp}: failed ({type(error).__name__}: {error})")
                continue
            row = {**common, **row}
            if row.get("stopped"):
                print(f"{name} amp={amp}: stopped ({row['stopped']}) after {row['steps']} steps, peak {row['peak_memory_gb']} GB")
            elif row["steps"]:
                row.update(
                    estimate_hours(
                        row["tokens_per_s"], stats["tokens_per_epoch_m"], stats["tokens_per_step"], args.total_steps, args.epochs
                    )
                )
            results.append(row)
            if "hours_for_steps" in row:
                print(
                    f"{name} ({row['parameters_m']}M) on {row['device_name']} amp={amp}: "
                    f"{row['tokens_per_s'] / 1e3:.1f}k tokens/s, peak {row['peak_memory_gb']} GB, {row['minutes_per_epoch']} min/epoch, "
                    f"{row['hours_for_steps']} h for {args.total_steps} steps ({row['epochs_for_steps']} epochs)"
                    + (f", {row['hours_for_epochs']} h for {args.epochs:g} epochs" if args.epochs else "")
                    + ("" if row["finite_loss"] else "  [non-finite loss!]"),
                    flush=True,
                )
            if args.json:  # after every row: a killed run keeps what it measured
                args.json.parent.mkdir(parents=True, exist_ok=True)
                args.json.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
