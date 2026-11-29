#!/usr/bin/env python3
"""Fine-tune Scrawler-open (bilingual) on a writer's handwritten lines.

Accepts one or multiple documents (reMarkable vector PDFs, JSON line lists,
JSONL files, or directories) plus one or multiple transcription files,
optionally mixes multi-writer replay data (e.g. BRUSH) to learn Croatian
diacritics (č ć š ž đ) generally without degrading other letters, and writes
an inference-ready checkpoint + resumable training state + loss log + periodic
6-sentence PNG snapshots under ``$DEEPCURSIVE_DATA/styles/<NAME>/``.

Example (smoke test on CPU):
    SCRAWLER_DEVICE=cpu PYTHONPATH=src data/ext/venv-text/bin/python \\
        scripts/finetune_text.py \\
        --name writer-smoke \\
        --lines path/to/notes.pdf \\
        --transcriptions path/to/transcriptions.json \\
        --max-lines 32 --steps 20 --batch-size 2 --grad-accum 1 \\
        --sample-every 10 --save-every 10 --device cpu

Example (full M4 MPS run once GPU is free):
    PYTHONPATH=src data/ext/venv-text/bin/python scripts/finetune_text.py \\
        --name my-hand \\
        --lines path/to/notes.pdf \\
        --transcriptions path/to/transcriptions.json \\
        --steps 2000 --batch-size 4 --grad-accum 4 \\
        --planner-steps 300 --sample-every 250 --save-every 250 --device mps
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Allow running directly from the repo root without installing the package.
_REPO_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_REPO_SRC) not in sys.path:
    sys.path.insert(0, str(_REPO_SRC))

from deepcursive.textmodel.dataset import DatasetStats, load_dataset
from deepcursive.textmodel.training import (
    DEFAULT_SAMPLE_SENTENCES,
    FinetuneConfig,
    finetune_scrawler,
    load_brush_replay_dir,
)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Fine-tune Scrawler-open cursive text model on one or more handwritten documents.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument("--name", required=True, help="style name under $DEEPCURSIVE_DATA/styles/<NAME>/")
    ap.add_argument(
        "--lines",
        nargs="+",
        type=Path,
        required=True,
        help="one or more stroke line files (.json, .jsonl, .pdf) or directories",
    )
    ap.add_argument(
        "--transcriptions",
        nargs="*",
        type=Path,
        default=None,
        help="one or more transcription files (.json, .jsonl)",
    )
    ap.add_argument(
        "--kinds",
        nargs="+",
        choices=("prose", "code"),
        default=["prose"],
        help="transcription line kinds to include (lines without a kind default to 'prose'); "
        "always applied independently of --all-lines",
    )
    ap.add_argument(
        "--all-lines",
        action="store_true",
        help="disable the clean-prose line filter (short/uppercase/math-symbol lines); "
        "line kinds are still selected by --kinds (pass --kinds prose code to include code)",
    )
    ap.add_argument("--max-lines", type=int, default=0, help="limit target dataset to first N lines (0 = all)")
    ap.add_argument(
        "--holdout-ids",
        nargs="*",
        default=(),
        help="line IDs to exclude from training (prefixed '<document>:pPP-NNN' or unprefixed when unambiguous)",
    )

    # Replay / general diacritics (Step 8)
    ap.add_argument("--replay-lines", nargs="*", type=Path, default=None, help="optional multi-writer replay JSON/JSONL files")
    ap.add_argument("--replay-transcriptions", nargs="*", type=Path, default=None, help="optional transcriptions for replay files")
    ap.add_argument("--brush-dir", type=Path, default=None, help="optional unpacked BRUSH dataset directory for multi-writer replay")
    ap.add_argument("--brush-max", type=int, default=2000, help="max BRUSH replay samples to load")
    ap.add_argument("--replay-ratio", type=float, default=0.0, help="fraction of batch items drawn from replay pool (e.g. 0.5)")

    # Training hyperparameters
    ap.add_argument("--steps", type=int, default=2000, help="total optimizer steps")
    ap.add_argument("--batch-size", type=int, default=4, help="micro-batch size")
    ap.add_argument("--grad-accum", type=int, default=4, help="gradient accumulation steps")
    ap.add_argument("--lr", type=float, default=1e-4, help="base learning rate (AdamW)")
    ap.add_argument("--new-token-lr-mult", type=float, default=3.0, help="LR multiplier for character embeddings when expanding vocab")
    ap.add_argument("--warmup-steps", type=int, default=50, help="linear LR warmup steps")
    ap.add_argument("--ema-decay", type=float, default=0.995, help="EMA weight decay")
    ap.add_argument("--train-mode", choices=("full", "adapter", "embeddings"), default="full", help="which parameters to update")
    ap.add_argument("--no-expand-hr", action="store_true", help="do not expand vocabulary with Croatian diacritics")
    ap.add_argument("--no-reorder-diacritics", action="store_true", help="do not reorder delayed diacritic strokes")
    ap.add_argument(
        "--alignment",
        choices=("scrawler", "ctc"),
        default="scrawler",
        help="per-character alignment of training lines: 'scrawler' snaps CTC boundaries to pen lifts "
        "(one point per space, as the released model's planner expects); 'ctc' is the raw CTC alignment",
    )
    ap.add_argument("--planner-steps", type=int, default=0, help="optional Planner duration fine-tuning steps")

    # Checkpointing, logging, snapshots
    ap.add_argument("--sample-every", type=int, default=250, help="render 6-sentence PNG snapshot every N steps (0 = disable)")
    ap.add_argument("--save-every", type=int, default=250, help="save checkpoint & resume state every N steps")
    ap.add_argument("--resume", action="store_true", help="resume from existing train_state.pt in style directory")
    ap.add_argument("--output-dir", type=Path, default=None, help="override output directory (default: $DEEPCURSIVE_DATA/styles/<NAME>/)")
    ap.add_argument("--scrawler-dir", type=Path, default=None, help="path to Scrawler-open checkout")
    ap.add_argument("--device", default="cpu", choices=("cpu", "mps", "cuda"), help="compute device")
    ap.add_argument("--seed", type=int, default=0, help="random seed")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    stats = DatasetStats()
    try:
        target_lines = load_dataset(
            args.lines,
            transcriptions=args.transcriptions,
            prose_only=not args.all_lines,
            require_text=True,
            kinds=args.kinds,
            holdout_ids=args.holdout_ids,
            writer_id=args.name,
            stats=stats,
        )
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    selected_kinds = ", ".join(args.kinds)
    clean_filter = "off (--all-lines)" if args.all_lines else "on (clean prose only)"
    print(
        f"Dataset filter: kinds=[{selected_kinds}], clean_prose_filter={clean_filter}",
        flush=True,
    )
    print(stats.format_summary(), flush=True)
    if args.max_lines > 0:
        target_lines = target_lines[: args.max_lines]

    if not target_lines:
        print("error: no usable transcribed lines found in --lines", file=sys.stderr)
        return 1

    replay_lines = []
    if args.replay_lines:
        replay_lines.extend(
            load_dataset(
                args.replay_lines,
                transcriptions=args.replay_transcriptions,
                prose_only=False,
                require_text=True,
            )
        )
    if args.brush_dir is not None:
        replay_lines.extend(load_brush_replay_dir(args.brush_dir, max_samples=args.brush_max, seed=args.seed))

    cfg = FinetuneConfig(
        style_name=args.name,
        steps=args.steps,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        lr=args.lr,
        new_token_lr_mult=args.new_token_lr_mult,
        warmup_steps=args.warmup_steps,
        ema_decay=args.ema_decay,
        expand_hr_vocab=not args.no_expand_hr,
        train_mode=args.train_mode,
        replay_ratio=args.replay_ratio if replay_lines else 0.0,
        planner_steps=args.planner_steps,
        sample_every=args.sample_every,
        save_every=args.save_every,
        seed=args.seed,
        device=args.device,
        reorder_diacritics=not args.no_reorder_diacritics,
        alignment=args.alignment,
        sample_sentences=DEFAULT_SAMPLE_SENTENCES,
    )

    print(
        f"Fine-tuning '{cfg.style_name}' on {len(target_lines)} target lines "
        f"(+{len(replay_lines)} replay lines, ratio={cfg.replay_ratio:.2f}) | "
        f"mode={cfg.train_mode} alignment={cfg.alignment} steps={cfg.steps} device={cfg.device} resume={args.resume}",
        flush=True,
    )
    summary = finetune_scrawler(
        target_lines,
        cfg,
        replay_lines=replay_lines,
        scrawler_dir=args.scrawler_dir,
        resume=args.resume,
        output_dir=args.output_dir,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
