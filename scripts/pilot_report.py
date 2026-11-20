#!/usr/bin/env python3
"""Generate pilot evaluation report (controls, bootstrap CIs, overlap, step table, A7 gate).

Reads one or more saved ``results.json`` files produced by ``scripts/eval_legibility.py``
and writes ``pilot_report.md`` (Croatian tables) and ``pilot_report.json`` to ``--out``.
Never invokes a recognizer judge or neural model.

Examples:
    # Single final results.json with extended pilot gate:
    .venv/bin/python scripts/pilot_report.py \
        --final outputs/eval/pilot-s/results.json \
        --out outputs/eval/pilot-s-report \
        --gate

    # Step progression table across checkpoints:
    .venv/bin/python scripts/pilot_report.py \
        --step 5000=outputs/eval/step-5000/results.json \
        --step 10000=outputs/eval/step-10000/results.json \
        --step 12000=outputs/eval/step-12000/results.json \
        --out outputs/eval/pilot-steps
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

# Allow direct execution without an editable install or PYTHONPATH=src.
_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from deepcursive.eval.controls import (
    build_pilot_report,
    format_pilot_report_markdown,
)


def _parse_step_spec(spec: str) -> tuple[int, Path]:
    if "=" not in spec:
        raise ValueError(f"Invalid --step value {spec!r}: expected STEP=PATH")
    step_str, path_str = spec.split("=", 1)
    step_str = step_str.strip()
    path_str = path_str.strip()
    if not step_str or not path_str:
        raise ValueError(f"Invalid --step value {spec!r}: expected STEP=PATH")
    try:
        step = int(step_str)
    except ValueError as exc:
        raise ValueError(f"Invalid step number {step_str!r} in --step {spec!r}: expected integer") from exc
    return step, Path(path_str)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build pilot report (shuffled control, bootstrap CIs, train/synthetic checks, step table, A7 gate)."
    )
    parser.add_argument(
        "--final",
        dest="final_path",
        type=Path,
        default=None,
        help="Path to final eval_legibility.py results.json for full analysis and optional --gate.",
    )
    parser.add_argument(
        "--human",
        dest="human_path",
        type=Path,
        default=None,
        help="Optional separate results.json providing the 'human' reference system.",
    )
    parser.add_argument(
        "--step",
        dest="step_specs",
        action="append",
        default=[],
        metavar="STEP=PATH",
        help="Training step results.json (repeatable, e.g. --step 5000=path/results.json).",
    )
    parser.add_argument(
        "--system",
        dest="step_system",
        default="model",
        help="System key to read from --step files (default: model).",
    )
    parser.add_argument(
        "--out",
        dest="out_dir",
        type=Path,
        required=True,
        help="Output directory for pilot_report.md and pilot_report.json.",
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=None,
        help="MathWriting root directory (default: $DEEPCURSIVE_DATA/mathwriting-2024).",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        help="Cache directory for derived train/synthetic sets (default: $DEEPCURSIVE_DATA/cache).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="RNG seed for shuffled-label derangement and bootstrap (default: 0).",
    )
    parser.add_argument(
        "--bootstrap",
        type=int,
        default=2000,
        help="Number of formula-level bootstrap replicates (default: 2000).",
    )
    parser.add_argument(
        "--gate",
        action="store_true",
        help="Return exit code 0 ONLY if the extended A7 pilot gate on --final passes.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    if args.final_path is None and not args.step_specs:
        print("Error: specify --final PATH and/or at least one --step STEP=PATH.", file=sys.stderr)
        return 2
    if args.gate and args.final_path is None:
        print("Error: --gate requires --final PATH.", file=sys.stderr)
        return 2
    if args.bootstrap < 1:
        print("Error: --bootstrap must be >= 1.", file=sys.stderr)
        return 2

    parsed_steps: list[tuple[int, Path]] = []
    seen_steps: set[int] = set()
    for spec in args.step_specs:
        try:
            step, path = _parse_step_spec(spec)
        except ValueError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 2
        if step in seen_steps:
            print(f"Error: duplicate --step {step}.", file=sys.stderr)
            return 2
        seen_steps.add(step)
        parsed_steps.append((step, path))

    try:
        report, gate = build_pilot_report(
            final_path=args.final_path,
            human_path=args.human_path,
            steps=parsed_steps,
            step_system=args.step_system,
            data_root=args.data_root,
            cache_dir=args.cache_dir,
            seed=args.seed,
            n_boot=args.bootstrap,
        )
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    markdown = format_pilot_report_markdown(report)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    md_path = out_dir / "pilot_report.md"
    json_path = out_dir / "pilot_report.json"
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    md_path.write_text(markdown, encoding="utf-8")

    print(f"Wrote {md_path} and {json_path}")

    if report["steps"]:
        print("\nKoraci:")
        for row in report["steps"]:
            s_cer = "—" if row["short_cer"] is None else f"{row['short_cer']:.4f}"
            a_cer = "—" if row["all_cer"] is None else f"{row['all_cer']:.4f}"
            s_fin = "—" if row["short_finished_rate"] is None else f"{100.0 * row['short_finished_rate']:.1f}%"
            a_exp = "—" if row["all_exprate"] is None else f"{100.0 * row['all_exprate']:.1f}%"
            sup_pct = f"{100.0 * row['support_rate']:.1f}%" if row.get("total") else "—"
            print(
                f"  step={row['step']}: podržano={row['supported']}/{row['total']} ({sup_pct}), "
                f"CER(kratke)={s_cer}, CER(sve)={a_cer}, "
                f"završenost(kratke)={s_fin}, ExpRate(sve)={a_exp}"
            )

    if gate is not None:
        u_str = "n/a" if gate.human_short_cer is None else f"{gate.human_short_cer:.4f}"
        m_str = "n/a" if gate.model_short_cer is None else f"{gate.model_short_cer:.4f}"
        f_str = "n/a" if gate.short_finished_rate is None else f"{100.0 * gate.short_finished_rate:.1f}%"
        r_str = "n/a" if gate.shuffled_ratio is None else f"{gate.shuffled_ratio:.4f}"
        print(
            f"PILOT GATE (A7): {gate.outcome_hr} ({gate.outcome}) | "
            f"U={u_str}, model_short={m_str}, finished_short={f_str}, "
            f"shuffled_ratio={r_str} — {gate.reason_hr}"
        )
    elif args.gate:
        print(
            "PILOT GATE (A7): cannot evaluate (both 'human' and 'model' systems must be available).",
            file=sys.stderr,
        )
        return 1

    if args.gate:
        return 0 if (gate is not None and gate.passed) else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
