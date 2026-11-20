#!/usr/bin/env python3
"""Memory diagnostic: train a few hundred steps on real batches and log
memory, batch shape and time per step to ``<out>/steps.jsonl``.

    .venv/bin/python scripts/diag_memory.py --out data/runs/diag-base --steps 300

The step is the trainer's step (AdamW groups, warmup LR, grad clipping,
autocast), so the loss column can also compare AMP on/off from one seed.
Stops by itself when the process footprint passes ``--max-memory-gb``.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from deepcursive.model.data import BatchSampler, TokenSet, collate, load_meta  # noqa: E402
from deepcursive.model.memory import GB, memory_snapshot  # noqa: E402
from deepcursive.model.net import InkTransformer, preset  # noqa: E402
from deepcursive.model.train import TrainConfig, _to_device, lr_at, pick_device  # noqa: E402
from deepcursive.paths import data_dir  # noqa: E402


def main() -> None:
    d = TrainConfig(prepared_dir="", run_dir="")
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--prepared", type=Path, default=None)
    p.add_argument("--preset", default="s")
    p.add_argument("--steps", type=int, default=300)
    p.add_argument("--amp", choices=["on", "off"], default="off")
    p.add_argument("--no-synthetic", action="store_true")
    p.add_argument("--max-tokens", type=int, default=d.max_tokens)
    p.add_argument("--max-batch", type=int, default=d.max_batch)
    p.add_argument("--sampler-kwargs", type=json.loads, default={}, help="extra BatchSampler arguments as JSON")
    p.add_argument("--order", choices=["sampler", "longest-first", "fixed"], default="sampler",
                   help="longest-first: the largest batches first; fixed: repeat the first batch")
    p.add_argument("--empty-cache-every", type=int, default=0)
    p.add_argument("--max-memory-gb", type=float, default=14.0)
    p.add_argument("--warmup-steps", type=int, default=d.warmup_steps)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    prepared = args.prepared or data_dir() / "prepared" / "v1"
    codec, vocab, _ = load_meta(prepared)
    splits = ("train", "symbols") if args.no_synthetic else ("train", "symbols", "synthetic")
    data = TokenSet.load(prepared, splits)
    sampler = BatchSampler(
        data,
        max_tokens=args.max_tokens,
        max_batch=args.max_batch,
        seed=args.seed,
        synthetic_fraction=None if args.no_synthetic else d.synthetic_fraction,
        **args.sampler_kwargs,
    )
    batches = sampler.epoch_batches(0)
    lengths = data.ink_lengths()
    if args.order == "longest-first":
        batches = sorted(batches, key=lambda b: -int(lengths[b].max()) ** 2 * len(b))
    elif args.order == "fixed":
        batches = [batches[0]] * args.steps

    device = pick_device("auto")
    torch.manual_seed(args.seed)
    model = InkTransformer(preset(args.preset, codec.vocab_size, len(vocab), dropout=d.dropout), codec).to(device)
    decay = [q for q in model.parameters() if q.dim() >= 2]
    no_decay = [q for q in model.parameters() if q.dim() < 2]
    optimizer = torch.optim.AdamW(
        [{"params": decay, "weight_decay": d.weight_decay}, {"params": no_decay, "weight_decay": 0.0}],
        lr=d.lr, betas=(0.9, 0.98),
    )
    config = TrainConfig(prepared_dir="", run_dir="", warmup_steps=args.warmup_steps)
    use_amp = args.amp == "on"

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "args.json").write_text(json.dumps({k: str(v) for k, v in vars(args).items()}, indent=2))
    shapes: set[tuple[int, int, int]] = set()
    model.train()
    with open(args.out / "steps.jsonl", "w") as log:
        for step in range(args.steps):
            batch_np = collate([data.get(i) for i in batches[step % len(batches)]])
            shape = (*batch_np["ink"].shape, batch_np["latex"].shape[1])
            new_shape = shape not in shapes
            shapes.add(shape)
            t0 = time.perf_counter()
            batch = _to_device(batch_np, device)
            for group in optimizer.param_groups:
                group["lr"] = lr_at(step, config)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                loss = model.loss(batch["latex"], batch["source"], batch["ink"], smoothing=config.neighbor_smoothing)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            loss_value = float(loss.detach())  # syncs
            if device.type == "mps":
                torch.mps.synchronize()
            seconds = time.perf_counter() - t0
            mem = memory_snapshot(device)  # before emptying: with an empty pool this is the step's working set
            if args.empty_cache_every and (step + 1) % args.empty_cache_every == 0 and device.type == "mps":
                torch.mps.empty_cache()
            row = {
                "step": step,
                "rows": shape[0],
                "T": shape[1],
                "L": shape[2],
                "cost": shape[0] * shape[1] ** 2,
                "real_tokens": int((batch_np["ink"] != 0).sum()),
                "new_shape": new_shape,
                "distinct_shapes": len(shapes),
                "loss": loss_value,
                "seconds": round(seconds, 4),
                **{k + "_gb": round(v / GB, 3) for k, v in mem.items()},
            }
            log.write(json.dumps(row) + "\n")
            log.flush()
            if step % 25 == 0:
                print(
                    f"step {step} rows {shape[0]} T {shape[1]} L {shape[2]} loss {loss_value:.3f} "
                    f"{seconds:.2f}s alloc {row['allocated_gb']:.2f} driver {row['driver_gb']:.2f} "
                    f"footprint {row['footprint_gb']:.2f} rss {row['rss_gb']:.2f} shapes {len(shapes)}",
                    flush=True,
                )
            if max(mem.values()) / GB > args.max_memory_gb:
                print(f"STOP: memory {max(mem.values()) / GB:.1f} GB > {args.max_memory_gb} GB at step {step}", flush=True)
                break


if __name__ == "__main__":
    main()
