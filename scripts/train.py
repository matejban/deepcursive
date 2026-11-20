#!/usr/bin/env python3
"""Train (or continue training) the LaTeX -> ink formula model.

Local run in the background, surviving the terminal:

    nohup .venv/bin/python scripts/train.py --run-name m4-s --preset s --notify \
        > data/runs/m4-s/train.log 2>&1 &

Running the same command again continues from ``<run-dir>/last.pt``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from deepcursive.model.train import TrainConfig, train  # noqa: E402
from deepcursive.paths import data_dir  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    d = TrainConfig(prepared_dir="", run_dir="")
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--run-name", default="run")
    p.add_argument("--run-dir", type=Path, default=None, help="default: <data>/runs/<run-name>")
    p.add_argument("--prepared", type=Path, default=None, help="default: <data>/prepared/v2")
    p.add_argument("--preset", default=d.preset, choices=["s", "m", "l"])
    p.add_argument("--total-steps", type=int, default=d.total_steps)
    p.add_argument("--max-hours", type=float, default=None, help="stop cleanly after this many hours")
    p.add_argument("--stop-after-steps", type=int, default=None, help="stop cleanly after this many steps")
    p.add_argument("--snapshot-every", type=int, default=d.snapshot_every, help="permanent snapshot interval (0 = off)")
    p.add_argument("--max-tokens", type=int, default=d.max_tokens, help="padded ink tokens per batch")
    p.add_argument("--max-attention", type=int, default=d.max_attention, help="rows * longest**2 per batch (default: no limit)")
    p.add_argument("--max-memory-gb", type=float, default=None, help="stop cleanly above this (default: 16 on MPS; 0 = off)")
    p.add_argument("--empty-cache-every", type=int, default=d.empty_cache_every, help="MPS: release cached blocks every N steps")
    p.add_argument("--lr", type=float, default=d.lr)
    p.add_argument("--warmup-steps", type=int, default=d.warmup_steps)
    p.add_argument("--dropout", type=float, default=d.dropout)
    p.add_argument("--neighbor-smoothing", type=float, default=d.neighbor_smoothing, help="target mass on neighbouring bins")
    p.add_argument("--input-noise", type=float, default=d.input_noise, help="P(input step -> adjacent direction)")
    p.add_argument("--no-synthetic", action="store_true", help="train on human inks only")
    p.add_argument("--no-augment", action="store_true", help="ignore the stored augmented variants")
    p.add_argument("--synthetic-fraction", type=float, default=d.synthetic_fraction)
    p.add_argument("--eval-every", type=int, default=d.eval_every)
    p.add_argument("--checkpoint-every", type=int, default=d.checkpoint_every)
    p.add_argument("--val-samples", type=int, default=d.val_samples)
    p.add_argument("--device", default="auto")
    p.add_argument("--amp", default="auto", choices=["auto", "on", "off"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--notify", action="store_true", help="macOS notifications at milestones")
    p.add_argument("--notes", type=Path, default=None, help="Markdown note to mirror progress into")
    p.add_argument("--notes-attachments", type=Path, default=None, help="folder for the mirrored preview images")
    return p


def main() -> None:
    args = build_parser().parse_args()
    run_dir = args.run_dir or data_dir() / "runs" / args.run_name
    config = TrainConfig(
        prepared_dir=str(args.prepared or data_dir() / "prepared" / "v2"),
        run_dir=str(run_dir),
        run_name=args.run_name,
        preset=args.preset,
        dropout=args.dropout,
        neighbor_smoothing=args.neighbor_smoothing,
        input_noise=args.input_noise,
        use_synthetic=not args.no_synthetic,
        augment=not args.no_augment,
        synthetic_fraction=args.synthetic_fraction,
        max_tokens=args.max_tokens,
        max_attention=args.max_attention,
        max_memory_gb=args.max_memory_gb,
        empty_cache_every=args.empty_cache_every,
        lr=args.lr,
        warmup_steps=args.warmup_steps,
        total_steps=args.total_steps,
        eval_every=args.eval_every,
        checkpoint_every=args.checkpoint_every,
        val_samples=args.val_samples,
        max_hours=args.max_hours,
        stop_after_steps=args.stop_after_steps,
        snapshot_every=args.snapshot_every,
        device=args.device,
        amp=args.amp,
        seed=args.seed,
        notify=args.notify,
        notes_path=str(args.notes) if args.notes else None,
        notes_attachments=str(args.notes_attachments) if args.notes_attachments else None,
    )
    summary = train(config, log=lambda message: print(message, flush=True))
    print(summary, flush=True)


if __name__ == "__main__":
    main()
