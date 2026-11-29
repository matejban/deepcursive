"""End-to-end ``deepcursive learn`` workflow: prepare lines, train (local or Kaggle), blend, and save style.

Implements the coordinator's alpha1 recipe:
  1. Cut and filter lines from writer notes or line directories (same loader as
     ``scripts/finetune_text.py``), requiring real transcriptions (never fabricates
     automatic transcriptions in this round).
  2. Train full Scrawler denoiser (default ``lr=2e-5``, ``replay_ratio=0.4``,
     ``steps=1000``, ``planner_steps=300``) either locally (``--where local``,
     with explicit duration warnings on CPU/MPS) or by staging a private Kaggle
     dataset + kernel bundle (``--where kaggle``; executed only when ``--run``
     is explicitly passed).
  3. Sweep weight blends ``alpha in (0, 0.25, 0.5, 0.75, 1.0)`` between the
     published Scrawler checkpoint and the fine-tuned checkpoint on held-out
     writer lines + evaluation sentences, select the largest ``alpha`` whose
     best-of-4 CER stays within ``--max-cer`` (default ``0.05``), and save the
     resulting text style under ``$DEEPCURSIVE_DATA/styles/<NAME>/``.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import textwrap
from typing import Any

from ..paths import data_dir
from .backend import ScrawlerBackend, TextBackend, default_scrawler_dir, enable_mps_fallback_for_process
from .blend import (
    DEFAULT_BLEND_ALPHAS,
    DEFAULT_EVAL_SENTENCES,
    BlendAlphaResult,
    blend_checkpoints,
    evaluate_backend_on_sentences,
    mean_pairwise_style_similarity,
    measure_line_geometry,
    select_blend_alpha,
    summarize_geometries,
)
from .dataset import DatasetStats, load_dataset, select_reference_lines
from .strokes import TextLine, extract_diacritic_marks
from .style_store import (
    TextStyle,
    TextStyleError,
    check_style_overwrite,
    save_text_style,
    validate_style_name,
    write_lines_jsonl,
)
from .training import ALIGNMENTS, FinetuneConfig, finetune_scrawler, load_brush_replay_dir

EXIT_CODE_FALLBACK = 3
_KAGGLE_USER_PLACEHOLDER = "<YOUR_KAGGLE_USER>"
_KAGGLE_USER_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]*$")
_KAGGLE_DATASET_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]*/[A-Za-z0-9][A-Za-z0-9_-]*$")


class LearnError(RuntimeError):
    """Raised when ``deepcursive learn`` cannot proceed due to missing inputs or configuration."""


@dataclass
class PreparedLearnData:
    """Prepared dataset split into training lines and held-out evaluation lines."""

    all_lines: list[TextLine]
    train_lines: list[TextLine]
    holdout_lines: list[TextLine]
    ref_lines: list[TextLine]
    stats: DatasetStats
    discovered_transcriptions: list[Path] = field(default_factory=list)


@dataclass
class KaggleBundle:
    """Staged private Kaggle dataset and training kernel for ``--where kaggle``."""

    bundle_dir: Path
    dataset_dir: Path
    kernel_dir: Path
    dataset_slug: str
    kernel_slug: str
    commands: list[list[str]]
    followup_command: str


def _slugify(name: str) -> str:
    slug = re.sub(r"[^a-z0-9-]+", "-", name.lower()).strip("-")
    return slug or "writer"


def _discover_inputs_and_transcriptions(
    inputs: Sequence[Path],
    transcriptions: Sequence[Path] | None,
) -> tuple[list[Path], list[Path]]:
    """Expand directories that contain ``retci.json``/``lines.jsonl`` and sibling transcription files."""
    resolved_inputs: list[Path] = []
    discovered_trans: list[Path] = list(transcriptions or [])
    seen_trans = {p.resolve() for p in discovered_trans if p.exists()}

    def _maybe_add_trans(candidate: Path) -> None:
        if candidate.is_file() and candidate.resolve() not in seen_trans:
            discovered_trans.append(candidate)
            seen_trans.add(candidate.resolve())

    for inp in inputs:
        p = Path(inp)
        if not p.exists():
            raise LearnError(f"input path does not exist: {p}")
        if p.is_dir():
            # Check for standard line files in the directory or one level down.
            direct_line_files = [
                f for f in (p / "retci.json", p / "lines.jsonl") if f.is_file()
            ]
            if direct_line_files:
                resolved_inputs.extend(direct_line_files)
                for tn in ("transkripcija.json", "transkripcija.jsonl", "transcriptions.json", "transcriptions.jsonl"):
                    _maybe_add_trans(p / tn)
            else:
                sub_found = False
                for sub in sorted(p.iterdir()):
                    if sub.is_dir():
                        sub_lines = [f for f in (sub / "retci.json", sub / "lines.jsonl") if f.is_file()]
                        if sub_lines:
                            sub_found = True
                            resolved_inputs.extend(sub_lines)
                            for tn in ("transkripcija.json", "transkripcija.jsonl", "transcriptions.json"):
                                _maybe_add_trans(sub / tn)
                if not sub_found:
                    resolved_inputs.append(p)
        else:
            resolved_inputs.append(p)
            if p.name in ("retci.json", "lines.jsonl"):
                for tn in ("transkripcija.json", "transkripcija.jsonl", "transcriptions.json"):
                    _maybe_add_trans(p.parent / tn)

    return resolved_inputs, discovered_trans


def select_holdout_lines(
    lines: Sequence[TextLine],
    *,
    holdout_ids: Sequence[str] = (),
    holdout_count: int = 6,
) -> tuple[list[TextLine], list[TextLine]]:
    """Split ``lines`` into ``(train_lines, holdout_lines)`` deterministically."""
    items = list(lines)
    if len(items) < 2:
        return items, []

    if holdout_ids:
        held: list[TextLine] = []
        held_keys: set[int] = set()
        unmatched: list[str] = []
        for hid in holdout_ids:
            doc_part, _, short_part = hid.partition(":")
            matched = False
            for idx, ln in enumerate(items):
                if idx in held_keys:
                    continue
                if ln.id == hid or (short_part and ln.id.endswith(short_part) and doc_part in ln.id):
                    held.append(ln)
                    held_keys.add(idx)
                    matched = True
                    break
            if not matched:
                unmatched.append(hid)
        if unmatched:
            print(
                f"warning: {len(unmatched)} of {len(holdout_ids)} --holdout-ids did not match any line: "
                + ", ".join(unmatched),
                file=sys.stderr,
            )
        train = [ln for idx, ln in enumerate(items) if idx not in held_keys]
        if train and held:
            return train, held
        if not held:
            print(
                "warning: none of the requested --holdout-ids matched; falling back to automatic holdout selection.",
                file=sys.stderr,
            )
        else:
            print(
                "warning: --holdout-ids matched all lines leaving 0 training lines; "
                "falling back to automatic holdout selection.",
                file=sys.stderr,
            )

    n_hold = min(max(1, int(holdout_count)), max(1, len(items) // 5))
    n_hold = min(n_hold, len(items) - 1)
    # Pick evenly spaced indices across sorted line IDs for broad document coverage.
    ordered = sorted(range(len(items)), key=lambda i: (items[i].source, items[i].page, items[i].id, i))
    step = len(ordered) / float(n_hold)
    hold_pos = {ordered[int((k + 0.5) * step) % len(ordered)] for k in range(n_hold)}
    held = [items[i] for i in sorted(hold_pos)]
    train = [items[i] for i in range(len(items)) if i not in hold_pos]
    return train, held


def prepare_learn_dataset(
    inputs: Sequence[Path | str],
    name: str,
    *,
    transcriptions: Sequence[Path | str] | None = None,
    kinds: Sequence[str] = ("prose",),
    all_lines: bool = False,
    holdout_ids: Sequence[str] = (),
    holdout_count: int = 6,
    max_lines: int = 0,
) -> PreparedLearnData:
    """Cut lines from ``inputs``, verify transcriptions exist, and split train/holdout."""
    validate_style_name(name)
    in_paths = [Path(p) for p in inputs]
    tr_paths = [Path(p) for p in transcriptions] if transcriptions else None
    resolved_inputs, discovered_trans = _discover_inputs_and_transcriptions(in_paths, tr_paths)

    # First check raw lines (without requiring text) so we can give an exact count when text is missing.
    raw_lines = load_dataset(
        resolved_inputs,
        transcriptions=discovered_trans or None,
        prose_only=False,
        require_text=False,
        writer_id=name,
    )
    if not raw_lines:
        raise LearnError(f"no handwritten lines could be extracted from {[str(p) for p in in_paths]}")

    stats = DatasetStats()
    usable = load_dataset(
        resolved_inputs,
        transcriptions=discovered_trans or None,
        prose_only=not all_lines,
        require_text=True,
        kinds=kinds,
        writer_id=name,
        stats=stats,
    )
    if not usable:
        n_with_text = sum(1 for ln in raw_lines if ln.text.strip())
        if n_with_text == 0:
            raise LearnError(
                f"Cut {len(raw_lines)} line(s), but none have transcriptions. "
                "Fine-tuning requires transcribed lines: pass --transcriptions FILE.json "
                "(or provide 'text' fields in lines.jsonl), or transcribe the cut lines "
                "first with a second reader (e.g. Apple Vision / Qwen-VL). "
                "Automatic transcription is intentionally not performed by 'deepcursive learn'."
            )
        raise LearnError(
            f"Found {n_with_text} transcribed line(s), but 0 passed the prose filter "
            "(try passing --all-lines or --kinds prose code)."
        )

    if max_lines > 0:
        usable = usable[:max_lines]
    if len(usable) < 2:
        raise LearnError(
            f"Need at least 2 transcribed prose lines for training + holdout evaluation, got {len(usable)}."
        )

    train_lines, holdout_lines = select_holdout_lines(
        usable,
        holdout_ids=holdout_ids,
        holdout_count=holdout_count,
    )
    ref_lines = select_reference_lines(train_lines, max_refs=5) or train_lines[:1]
    return PreparedLearnData(
        all_lines=usable,
        train_lines=train_lines,
        holdout_lines=holdout_lines,
        ref_lines=ref_lines,
        stats=stats,
        discovered_transcriptions=discovered_trans,
    )


def stage_kaggle_learn_bundle(
    prepared: PreparedLearnData,
    name: str,
    *,
    bundle_dir: Path | str | None = None,
    kaggle_user: str = _KAGGLE_USER_PLACEHOLDER,
    code_dataset: str | None = None,
    kinds: Sequence[str] = ("prose",),
    all_lines: bool = False,
    steps: int = 1000,
    lr: float = 2e-5,
    replay_ratio: float = 0.4,
    planner_steps: int = 300,
    save_every: int = 250,
    batch_size: int = 8,
    grad_accum: int = 2,
    brush_max: int = 4000,
    alignment: str = "scrawler",
) -> KaggleBundle:
    """Create a private Kaggle dataset + GPU training kernel modeled on ``outputs/kaggle/kernel-learn/``.

    Never uploads or starts a Kaggle job by itself; callers must pass ``--run`` explicitly.
    """
    validate_style_name(name)
    if alignment not in ALIGNMENTS:
        raise ValueError(f"alignment must be one of {ALIGNMENTS}, got {alignment!r}")
    slug = _slugify(name)
    root = Path(bundle_dir) if bundle_dir is not None else (data_dir() / "learn-kaggle" / name)
    dataset_dir = root / "dataset"
    kernel_dir = root / "kernel"
    dataset_dir.mkdir(parents=True, exist_ok=True)
    kernel_dir.mkdir(parents=True, exist_ok=True)

    dataset_slug = f"{kaggle_user}/deepcursive-learn-data-{slug}"
    kernel_slug = f"{kaggle_user}/deepcursive-learn-{slug}"

    # 1. Private dataset payload: lines.jsonl + holdout_ids.json + dataset-metadata.json
    write_lines_jsonl(dataset_dir / "lines.jsonl", prepared.all_lines, precision=3)
    holdout_ids = [ln.id for ln in prepared.holdout_lines]
    (dataset_dir / "holdout_ids.json").write_text(
        json.dumps(holdout_ids, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (dataset_dir / "manifest.json").write_text(
        json.dumps(
            {
                "style_name": name,
                "total_lines": len(prepared.all_lines),
                "train_lines": len(prepared.train_lines),
                "holdout_lines": len(prepared.holdout_lines),
                "holdout_ids": holdout_ids,
                "filter": {
                    "kinds": [str(k) for k in kinds],
                    "all_lines": bool(all_lines),
                },
                "recipe": {
                    "train_mode": "full",
                    "alignment": alignment,
                    "lr": lr,
                    "replay_ratio": replay_ratio,
                    "steps": steps,
                    "planner_steps": planner_steps,
                    "save_every": save_every,
                },
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    (dataset_dir / "dataset-metadata.json").write_text(
        json.dumps(
            {
                "title": f"DeepCursive learn data ({name})",
                "id": dataset_slug,
                "licenses": [{"name": "other"}],
                "isPrivate": True,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    # 2. Private GPU kernel modeled on outputs/kaggle/kernel-learn/train_learn.py
    dataset_sources = [dataset_slug]
    if code_dataset:
        dataset_sources.append(code_dataset)
    (kernel_dir / "kernel-metadata.json").write_text(
        json.dumps(
            {
                "id": kernel_slug,
                "title": f"DeepCursive learn ({name})",
                "code_file": "train_learn.py",
                "language": "python",
                "kernel_type": "script",
                "is_private": True,
                "enable_gpu": True,
                "enable_internet": False,
                "dataset_sources": dataset_sources,
                "competition_sources": [],
                "kernel_sources": [],
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    extra_filter_args: list[str] = []
    kinds_list = [str(k) for k in kinds]
    if kinds_list:
        extra_filter_args.extend(["--kinds", *kinds_list])
    if all_lines:
        extra_filter_args.append("--all-lines")
    extra_filter_literal = ", ".join(repr(arg) for arg in extra_filter_args)
    extra_filter_line = f"            {extra_filter_literal},\n" if extra_filter_literal else ""

    train_script = textwrap.dedent(
        f'''\
        """Kaggle GPU training job generated by `deepcursive learn --where kaggle` for style {name!r}.

        Recipe: full Scrawler denoiser fine-tuning (lr={lr}, replay_ratio={replay_ratio},
        steps={steps}, planner_steps={planner_steps}), keeping periodic checkpoint copies.
        """
        import glob, json, os, shutil, subprocess, sys, threading, time, zipfile
        import torch

        WORK = "/kaggle/working"
        IN = "/kaggle/input"
        STYLE_NAME = {name!r}

        def find(pattern):
            hits = sorted(glob.glob(f"{{IN}}/**/{{pattern}}", recursive=True), key=len)
            assert hits, f"{{pattern}} not found under {{IN}}"
            return hits[0]

        CODE = os.path.dirname(os.path.dirname(find("scripts/finetune_text.py")))
        LINES_FILE = find("lines.jsonl")
        HOLDOUT_FILE = find("holdout_ids.json")
        HOLDOUT = json.load(open(HOLDOUT_FILE, encoding="utf-8"))

        SCR = f"{{WORK}}/Scrawler-open"
        if not os.path.isdir(SCR):
            shutil.copytree(os.path.dirname(find("Scrawler-open/write_line.py")), SCR)

        BRUSH_DIR = None
        zips = glob.glob(f"{{IN}}/**/BRUSH.zip", recursive=True)
        if zips:
            brush_root = f"{{WORK}}/brush"
            if not os.path.isdir(brush_root):
                with zipfile.ZipFile(zips[0]) as z:
                    z.extractall(brush_root, members=[m for m in z.namelist() if "_resample" not in m])
            best, best_n = None, 0
            for d, subdirs, _files in os.walk(brush_root):
                n = sum(1 for s in subdirs if s.isdigit())
                if n > best_n:
                    best, best_n = d, n
            BRUSH_DIR = best

        OUT = f"{{WORK}}/out/{{STYLE_NAME}}"
        os.makedirs(OUT, exist_ok=True)
        SAVE = {int(save_every)}

        def copy_checkpoints(stop):
            seen = 0.0
            while True:
                state, ckpt, log = f"{{OUT}}/train_state.pt", f"{{OUT}}/text_ckpt.pt", f"{{OUT}}/loss.jsonl"
                try:
                    if os.path.isfile(state) and os.path.isfile(ckpt):
                        m = os.path.getmtime(state)
                        if m > seen:
                            step = json.loads(open(log).read().strip().splitlines()[-1])["step"]
                            step = (step // SAVE) * SAVE
                            if step > 0:
                                shutil.copy2(ckpt, f"{{OUT}}/ckpt_step{{step:05d}}.pt")
                            seen = m
                except Exception as exc:
                    print("copy skipped:", exc, flush=True)
                if stop.is_set():
                    return
                time.sleep(20)

        env = dict(os.environ, DEEPCURSIVE_DATA=f"{{WORK}}/out", SCRAWLER_DEVICE="cuda", PYTHONPATH=f"{{CODE}}/src")
        cmd = [
            sys.executable, f"{{CODE}}/scripts/finetune_text.py",
            "--name", STYLE_NAME,
            "--lines", LINES_FILE,
            "--holdout-ids", *HOLDOUT,
{extra_filter_line}            "--train-mode", "full",
            "--alignment", {str(alignment)!r},
            "--lr", {str(lr)!r},
            "--steps", {str(int(steps))!r},
            "--batch-size", {str(int(batch_size))!r},
            "--grad-accum", {str(int(grad_accum))!r},
            "--planner-steps", {str(int(planner_steps))!r},
            "--sample-every", str(SAVE),
            "--save-every", str(SAVE),
            "--scrawler-dir", SCR,
            "--output-dir", OUT,
            "--device", "cuda",
        ]
        if BRUSH_DIR:
            cmd += ["--brush-dir", BRUSH_DIR, "--brush-max", {str(int(brush_max))!r}, "--replay-ratio", {str(replay_ratio)!r}]

        stop = threading.Event()
        threading.Thread(target=copy_checkpoints, args=(stop,), daemon=True).start()
        code = subprocess.run(cmd, cwd=CODE, env=env).returncode
        stop.set()
        time.sleep(25)
        shutil.rmtree(SCR, ignore_errors=True)
        shutil.rmtree(f"{{WORK}}/brush", ignore_errors=True)
        raise SystemExit(code)
        '''
    )
    (kernel_dir / "train_learn.py").write_text(train_script, encoding="utf-8")

    commands = [
        ["kaggle", "datasets", "create", "-p", str(dataset_dir)],
        ["kaggle", "kernels", "push", "-p", str(kernel_dir)],
    ]
    followup = (
        f"kaggle kernels output {kernel_slug} -p {root / 'output'} "
        f'--file-pattern "(ckpt_step.*pt|text_ckpt\\.pt|\\.log)$"\n'
        f"deepcursive learn {dataset_dir / 'lines.jsonl'} --name {name} "
        f"--checkpoint {root / 'output' / 'out' / name / f'ckpt_step{int(steps):05d}.pt'} --force"
    )
    return KaggleBundle(
        bundle_dir=root,
        dataset_dir=dataset_dir,
        kernel_dir=kernel_dir,
        dataset_slug=dataset_slug,
        kernel_slug=kernel_slug,
        commands=commands,
        followup_command=followup,
    )


def select_and_save_blended_style(
    prepared: PreparedLearnData,
    name: str,
    checkpoint: Path | str,
    *,
    alphas: Sequence[float] = DEFAULT_BLEND_ALPHAS,
    max_cer: float = 0.05,
    attempts: int = 4,
    vocab_mode: str = "base",
    device: str = "cpu",
    scrawler_dir: Path | str | None = None,
    use_vision: bool = False,
    overwrite: bool = False,
    seed: int = 0,
    backend_factory: Callable[[float, Path | None], TextBackend] | None = None,
    blend_fn: Callable[[Path | str, float, Path], Any] | None = None,
) -> tuple[TextStyle, list[BlendAlphaResult], BlendAlphaResult, bool]:
    """Run blend sweep on the writer's held-out lines, pick optimal alpha, and save style atomically."""
    check_style_overwrite(name, overwrite=overwrite)
    ckpt_path = Path(checkpoint)
    if not ckpt_path.is_file():
        raise LearnError(f"fine-tuned checkpoint not found: {ckpt_path}")

    marks = extract_diacritic_marks(prepared.all_lines)
    non_empty_marks = {k: v for k, v in marks.items() if v}
    temp_style = TextStyle(
        name=name,
        ref_lines=list(prepared.ref_lines),
        diacritic_marks=non_empty_marks,
    )

    # Evaluate on the writer's held-out lines + fixed Croatian/digit sentences.
    holdout_texts = [ln.text for ln in prepared.holdout_lines if ln.text.strip()]
    eval_sentences = list(dict.fromkeys(holdout_texts + list(DEFAULT_EVAL_SENTENCES)))[:20]
    holdout_by_text = {ln.text: ln for ln in prepared.holdout_lines if ln.text.strip()}
    paired_indices = [i for i, s in enumerate(eval_sentences) if s in holdout_by_text]
    paired_reals = [holdout_by_text[eval_sentences[i]] for i in paired_indices]
    geom_real = (
        summarize_geometries([measure_line_geometry(ln.strokes, text=ln.text) for ln in paired_reals])
        if paired_reals
        else None
    )

    scr_dir = scrawler_dir or default_scrawler_dir()
    alphas_sorted = sorted(dict.fromkeys(float(a) for a in alphas))
    results: list[BlendAlphaResult] = []
    blended_by_alpha: dict[float, Path] = {}

    with tempfile.TemporaryDirectory(prefix="dc_learn_blend_") as tmpdir:
        tmp = Path(tmpdir)
        for alpha in alphas_sorted:
            blended_path: Path | None = None
            if alpha > 0.0:
                blended_path = tmp / f"blend_{alpha:.3f}.pt"
                if blend_fn is not None:
                    blend_fn(ckpt_path, alpha, blended_path)
                else:
                    blend_checkpoints(
                        ckpt_path,
                        alpha,
                        scrawler_dir=scr_dir,
                        vocab_mode=vocab_mode,
                        out_path=blended_path,
                    )
                blended_by_alpha[alpha] = blended_path

            if backend_factory is not None:
                backend = backend_factory(alpha, blended_path)
            else:
                backend = ScrawlerBackend(scrawler_dir=scr_dir, device=device, checkpoint=blended_path)

            ev = evaluate_backend_on_sentences(
                backend,
                temp_style,
                eval_sentences,
                attempts=attempts,
                seed_offset=seed,
                use_vision=use_vision,
            )
            holdout_cos: float | None = None
            if paired_reals and isinstance(backend, ScrawlerBackend):
                gen_h = [ev["deltas"][i] for i in paired_indices]
                holdout_cos = mean_pairwise_style_similarity(backend, gen_h, paired_reals, paired=True)
            results.append(
                BlendAlphaResult(
                    alpha=alpha,
                    cer_best4=ev["mean_cer_best4"],
                    cer_best2=ev["mean_cer_best2"],
                    cer_raw_best4=ev["mean_cer_raw_best4"],
                    vision_cer_best4=ev["mean_vision_cer"],
                    vision_cer_folded_best4=ev["mean_vision_cer_folded"],
                    ref_cos_best4=ev["mean_cos"],
                    holdout_cos=holdout_cos,
                    geom_gen=ev["mean_geometry"],
                    geom_holdout_real=geom_real,
                )
            )

        chosen, threshold_met = select_blend_alpha(results, max_cer=max_cer, cer_attr="cer_best4")

        staged_ckpt: Path | None = None
        if chosen.alpha > 0.0:
            staged_ckpt = blended_by_alpha.get(chosen.alpha)
            if staged_ckpt is None or not staged_ckpt.is_file():
                staged_ckpt = tmp / "chosen_text_ckpt.pt"
                if blend_fn is not None:
                    blend_fn(ckpt_path, chosen.alpha, staged_ckpt)
                else:
                    blend_checkpoints(
                        ckpt_path,
                        chosen.alpha,
                        scrawler_dir=scr_dir,
                        vocab_mode=vocab_mode,
                        out_path=staged_ckpt,
                    )

        blend_meta = {
            "alpha": chosen.alpha,
            "max_cer": max_cer,
            "threshold_met": threshold_met,
            "vocab_mode": vocab_mode,
            "source_checkpoint": ckpt_path.name,
            "cer_best4": round(chosen.cer_best4, 4),
            "ref_cos_best4": round(chosen.ref_cos_best4, 4),
            "holdout_cos": round(chosen.holdout_cos, 4) if chosen.holdout_cos is not None else None,
        }
        style = save_text_style(
            name=name,
            ref_lines=prepared.ref_lines,
            diacritic_marks=non_empty_marks or None,
            stage_checkpoint=staged_ckpt,
            extra_meta={"blend": blend_meta},
            sources=list(dict.fromkeys(ln.source for ln in prepared.all_lines if ln.source)),
            overwrite=overwrite,
        )

    return style, results, chosen, threshold_met


def format_blend_table(rows: Sequence[BlendAlphaResult], chosen_alpha: float) -> str:
    header = (
        f"{'alpha':>6} | {'CER(4)':>7} | {'CER(2)':>7} | {'VisCER':>7} | "
        f"{'refCos':>6} | {'hldCos':>6} | {'slant':>6} | {'aspect':>6} | {'wspace':>6}"
    )
    lines = [header, "-" * len(header)]
    for r in rows:
        mark = "*" if abs(r.alpha - chosen_alpha) < 1e-9 else " "
        vc = f"{r.vision_cer_best4:.3f}" if r.vision_cer_best4 is not None else "  n/a"
        hc = f"{r.holdout_cos:.3f}" if r.holdout_cos is not None else "  n/a"
        sl = f"{r.geom_gen.slant_deg:+.1f}" if r.geom_gen is not None else "  n/a"
        asp = f"{r.geom_gen.letter_aspect:.2f}" if r.geom_gen is not None else "  n/a"
        ws = f"{r.geom_gen.word_spacing:.2f}" if r.geom_gen is not None else "  n/a"
        lines.append(
            f"{r.alpha:5.2f}{mark} | {r.cer_best4:7.3f} | {r.cer_best2:7.3f} | {vc:>7} | "
            f"{r.ref_cos_best4:6.3f} | {hc:>6} | {sl:>6} | {asp:>6} | {ws:>6}"
        )
    return "\n".join(lines)


def _duration_warning(device: str, steps: int) -> str:
    if device == "cpu":
        return (
            f"warning: local fine-tuning for {steps} steps on CPU is very slow (many hours). "
            "Consider --where kaggle (free GPU) or --device mps on Apple Silicon."
        )
    if device == "mps":
        return (
            f"warning: local fine-tuning for {steps} steps on MPS typically takes 45-90 minutes; "
            "avoid running other GPU/MPS workloads concurrently."
        )
    return f"info: running local fine-tuning for {steps} steps on device={device}."


def add_cli_command(sub) -> None:
    """Register the ``deepcursive learn`` subcommand."""
    p = sub.add_parser(
        "learn",
        help="fine-tune the cursive text model on a writer's transcribed notes and select weight blend",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "inputs",
        nargs="+",
        type=Path,
        help="notes file(s) (.pdf, .rm, .rmdoc, .json, .jsonl) or directory of cut lines",
    )
    p.add_argument("--name", required=True, help="style name under $DEEPCURSIVE_DATA/styles/NAME")
    p.add_argument(
        "--transcriptions",
        nargs="*",
        type=Path,
        default=None,
        help="transcription file(s) (.json / .jsonl) mapping line id -> text",
    )
    p.add_argument("--kinds", nargs="+", choices=("prose", "code"), default=["prose"], help="line kinds to include")
    p.add_argument("--all-lines", action="store_true", help="disable the clean-prose filter")
    p.add_argument("--max-lines", type=int, default=0, help="cap dataset size (0 = all)")
    p.add_argument("--holdout-ids", nargs="*", default=(), help="explicit held-out line IDs")
    p.add_argument("--holdout-count", type=int, default=6, help="number of writer lines held out for blend eval")

    p.add_argument(
        "--where",
        choices=("local", "kaggle"),
        default="local",
        help="train locally (MPS/CPU) or stage a private Kaggle dataset + GPU kernel",
    )
    p.add_argument(
        "--run",
        action="store_true",
        help="with --where kaggle: actually upload the private dataset and push the Kaggle kernel "
        "(without --run, only stages files and prints the commands)",
    )
    p.add_argument("--kaggle-user", default="<YOUR_KAGGLE_USER>", help="Kaggle username for metadata slugs")
    p.add_argument("--kaggle-code-dataset", default=None, help="optional Kaggle dataset slug containing code/Scrawler/BRUSH")
    p.add_argument("--kaggle-out", type=Path, default=None, help="staging directory for --where kaggle")

    # Coordinator default recipe: full model, lr=2e-5, replay=0.4, steps=1000, planner_steps=300
    p.add_argument("--steps", type=int, default=1000, help="fine-tuning optimizer steps")
    p.add_argument("--lr", type=float, default=2e-5, help="AdamW learning rate")
    p.add_argument("--replay-ratio", type=float, default=0.4, help="multi-writer replay fraction (when --brush-dir is given)")
    p.add_argument("--brush-dir", type=Path, default=None, help="unpacked BRUSH directory for multi-writer replay")
    p.add_argument("--brush-max", type=int, default=4000, help="max BRUSH replay samples")
    p.add_argument("--batch-size", type=int, default=4, help="micro-batch size (local)")
    p.add_argument("--grad-accum", type=int, default=4, help="gradient accumulation steps (local)")
    p.add_argument("--planner-steps", type=int, default=300, help="planner duration fine-tuning steps")
    p.add_argument("--save-every", type=int, default=250, help="checkpoint interval in steps")
    p.add_argument(
        "--alignment",
        choices=ALIGNMENTS,
        default="scrawler",
        help="per-character alignment convention for training lines ('scrawler' snaps CTC to pen lifts; 'ctc' is raw CTC)",
    )
    p.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu", help="device for local training/eval")

    # Post-training blend selection
    p.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="skip training and run blend selection + style save directly from an existing fine-tuned checkpoint",
    )
    p.add_argument("--alphas", nargs="+", type=float, default=list(DEFAULT_BLEND_ALPHAS), help="blend weights to sweep")
    p.add_argument("--max-cer", type=float, default=0.05, help="max allowed mean CER (best-of-4) for blend selection")
    p.add_argument("--attempts", type=int, default=4, help="diffusion attempts per sentence during blend eval")
    p.add_argument("--vocab-mode", choices=("base", "expanded"), default="base", help="embedding alignment mode for blending")
    p.add_argument("--vision", action="store_true", help="also report Apple Vision (cs-CZ) CER if available")
    p.add_argument("--skip-blend", action="store_true", help="skip post-training weight blend sweep; the raw checkpoint stays in "
        "data/learn-runs/<name>, which is not overwritten without --force")
    p.add_argument("--scrawler-dir", type=Path, default=None, help="Scrawler-open checkout path")
    p.add_argument("--force", action="store_true", help="overwrite an existing text style")
    p.add_argument("--seed", type=int, default=0, help="random seed")


def _validate_kaggle_run_prereqs(kaggle_user: str | None, code_dataset: str | None) -> None:
    user = (kaggle_user or "").strip()
    if not user or user == _KAGGLE_USER_PLACEHOLDER or not _KAGGLE_USER_RE.match(user):
        raise LearnError(
            "--where kaggle --run requires a valid --kaggle-user (not the placeholder "
            f"{_KAGGLE_USER_PLACEHOLDER!r})"
        )
    ds = (code_dataset or "").strip()
    if not ds or not _KAGGLE_DATASET_RE.match(ds):
        raise LearnError(
            "--where kaggle --run requires --kaggle-code-dataset OWNER/SLUG pointing to the "
            "Kaggle dataset containing DeepCursive code and Scrawler-open"
        )


def _report_blend_outcome(
    rows: Sequence[BlendAlphaResult],
    chosen: BlendAlphaResult,
    met: bool,
    max_cer: float,
    style: TextStyle,
) -> int:
    print(format_blend_table(rows, chosen.alpha))
    status = "meets" if met else "FALLBACK (exceeds)"
    print(
        f"Selected alpha={chosen.alpha:.2f} ({status} max_cer={max_cer:.3f}); "
        f"saved style '{style.name}' to {style.path}",
        file=sys.stderr,
    )
    if not met:
        if chosen.alpha == 0.0:
            print(
                f"warning: no blend alpha met max_cer={max_cer:.3f} (best CER={chosen.cer_best4:.3f}); "
                "saved style fell back to alpha=0.00 (base Scrawler weights without a fine-tuned checkpoint).",
                file=sys.stderr,
            )
        else:
            print(
                f"warning: no blend alpha met max_cer={max_cer:.3f}; "
                f"fell back to lowest-CER alpha={chosen.alpha:.2f} (CER={chosen.cer_best4:.3f}).",
                file=sys.stderr,
            )
        return EXIT_CODE_FALLBACK
    return 0


def run_cli_learn(args: argparse.Namespace) -> int:
    """Execute ``deepcursive learn``."""
    try:
        prepared = prepare_learn_dataset(
            args.inputs,
            args.name,
            transcriptions=args.transcriptions,
            kinds=args.kinds,
            all_lines=args.all_lines,
            holdout_ids=args.holdout_ids,
            holdout_count=args.holdout_count,
            max_lines=args.max_lines,
        )
    except (LearnError, TextStyleError, ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    print(
        f"Prepared '{args.name}': {len(prepared.train_lines)} train line(s), "
        f"{len(prepared.holdout_lines)} held-out line(s), {len(prepared.ref_lines)} reference line(s).",
        file=sys.stderr,
    )

    # Shortcut: evaluate & blend an existing fine-tuned checkpoint directly (e.g. after Kaggle).
    if args.checkpoint is not None:
        if args.device == "mps":
            enable_mps_fallback_for_process(args.device)
        try:
            style, rows, chosen, met = select_and_save_blended_style(
                prepared,
                args.name,
                args.checkpoint,
                alphas=args.alphas,
                max_cer=args.max_cer,
                attempts=args.attempts,
                vocab_mode=args.vocab_mode,
                device=args.device,
                scrawler_dir=args.scrawler_dir,
                use_vision=args.vision,
                overwrite=args.force,
                seed=args.seed,
            )
        except TextStyleError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        except (LearnError, RuntimeError, OSError, ValueError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
        return _report_blend_outcome(rows, chosen, met, args.max_cer, style)

    if args.where == "kaggle":
        if args.run:
            try:
                _validate_kaggle_run_prereqs(args.kaggle_user, args.kaggle_code_dataset)
            except LearnError as exc:
                print(f"error: {exc}", file=sys.stderr)
                return 2
        bundle = stage_kaggle_learn_bundle(
            prepared,
            args.name,
            bundle_dir=args.kaggle_out,
            kaggle_user=args.kaggle_user,
            code_dataset=args.kaggle_code_dataset,
            kinds=args.kinds,
            all_lines=args.all_lines,
            steps=args.steps,
            lr=args.lr,
            replay_ratio=args.replay_ratio,
            planner_steps=args.planner_steps,
            save_every=args.save_every,
            brush_max=args.brush_max,
            alignment=args.alignment,
        )
        print(f"Staged private Kaggle bundle under {bundle.bundle_dir}", file=sys.stderr)
        print("Commands to run on Kaggle:")
        for cmd in bundle.commands:
            print("  " + " ".join(cmd))
        print("After Kaggle completes, download checkpoints and run blend selection:")
        for line in bundle.followup_command.splitlines():
            print("  " + line)

        if args.run:
            kaggle_bin = shutil.which("kaggle")
            if not kaggle_bin:
                alt = data_dir() / "ext" / "venv-kaggle" / "bin" / "kaggle"
                kaggle_bin = str(alt) if alt.is_file() else None
            if not kaggle_bin:
                print("error: 'kaggle' CLI not found on PATH or under data/ext/venv-kaggle", file=sys.stderr)
                return 1
            for idx, cmd in enumerate(bundle.commands):
                if idx == 1:
                    print(
                        "note: Kaggle may take a few seconds to finish processing a newly created dataset; "
                        "if 'kernels push' fails with a missing dataset error, wait briefly and re-run it.",
                        file=sys.stderr,
                    )
                full_cmd = [kaggle_bin, *cmd[1:]]
                print(f"Running: {' '.join(full_cmd)}", file=sys.stderr)
                res = subprocess.run(full_cmd, check=False)
                if res.returncode != 0:
                    print(f"error: command failed with exit code {res.returncode}", file=sys.stderr)
                    return res.returncode
        return 0

    # --where local
    if not args.skip_blend:
        try:
            check_style_overwrite(args.name, overwrite=args.force)
        except TextStyleError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
    else:
        try:
            validate_style_name(args.name)
        except TextStyleError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        prev_run = data_dir() / "learn-runs" / args.name
        if not args.force and prev_run.is_dir() and any(prev_run.iterdir()):
            print(
                f"error: raw run {prev_run} from a previous invocation already exists "
                "(pass --force to overwrite it)",
                file=sys.stderr,
            )
            return 2

    if args.device == "mps":
        enable_mps_fallback_for_process(args.device)
    print(_duration_warning(args.device, args.steps), file=sys.stderr)
    replay_lines: list[TextLine] = []
    if args.brush_dir is not None:
        try:
            replay_lines = load_brush_replay_dir(args.brush_dir, max_samples=args.brush_max, seed=args.seed)
        except OSError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1

    raw_out = data_dir() / "learn-runs" / args.name
    cfg = FinetuneConfig(
        style_name=args.name,
        steps=args.steps,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        lr=args.lr,
        train_mode="full",
        replay_ratio=args.replay_ratio if replay_lines else 0.0,
        planner_steps=args.planner_steps,
        sample_every=args.save_every,
        save_every=args.save_every,
        seed=args.seed,
        device=args.device,
        alignment=args.alignment,
    )
    try:
        summary = finetune_scrawler(
            prepared.train_lines,
            cfg,
            replay_lines=replay_lines,
            scrawler_dir=args.scrawler_dir,
            output_dir=raw_out,
            update_style=False,
        )
    except Exception as exc:
        print(f"error: local training failed: {exc}", file=sys.stderr)
        return 1

    ckpt_path = Path(summary["checkpoint"])
    if args.skip_blend:
        print(f"Training finished (skip-blend): checkpoint at {ckpt_path}", file=sys.stderr)
        return 0

    try:
        style, rows, chosen, met = select_and_save_blended_style(
            prepared,
            args.name,
            ckpt_path,
            alphas=args.alphas,
            max_cer=args.max_cer,
            attempts=args.attempts,
            vocab_mode=args.vocab_mode,
            device=args.device,
            scrawler_dir=args.scrawler_dir,
            use_vision=args.vision,
            overwrite=args.force,
            seed=args.seed,
        )
    except TextStyleError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except (LearnError, RuntimeError, OSError, ValueError) as exc:
        print(f"error: blend selection failed: {exc}", file=sys.stderr)
        return 1

    return _report_blend_outcome(rows, chosen, met, args.max_cer, style)
