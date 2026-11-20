"""Progress artefacts of a training run: preview sheets, metrics, notifications.

A run directory contains

    metrics.jsonl             one JSON object per evaluation
    progress/step_000500.png  the same test formulas, sampled with a fixed seed

``mirror_to_notes`` renders those into a Markdown note with embedded images
(Obsidian syntax), so a run on any machine can be followed from the notes.
"""

from __future__ import annotations

import json
import platform
import shutil
import subprocess
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ..raster import rasterize

# Fixed preview formulas (MathWriting-normalized LaTeX). Never change these
# during a run: the point is to watch the same formulas improve.
PREVIEW_FORMULAS = (
    r"H(X)=-\sum_{x}p(x)log_{2}p(x)",
    r"C=Blog_{2}(1+\frac{S}{N})",
    r"\int_{0}^{\infty}e^{-x^{2}}dx=\frac{\sqrt{\pi}}{2}",
    r"I(X;Y)=H(X)-H(X|Y)",
    r"x_{1,2}=\frac{-b\pm\sqrt{b^{2}-4ac}}{2a}",
    r"lim_{n\rightarrow\infty}(1+\frac{1}{n})^{n}=e",  # MathWriting writes lim, log, sin without a backslash
)


def _font(size: int) -> ImageFont.ImageFont:
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # very old Pillow
        return ImageFont.load_default()


def preview_sheet(
    labels: Sequence[str],
    inks: Sequence[Sequence[np.ndarray]],
    title: str = "",
    row_height: int = 120,
    width: int = 1000,
) -> Image.Image:
    """One row per formula: the LaTeX source above the generated ink."""
    font, small = _font(18), _font(13)
    caption = 22
    header = 34 if title else 0
    sheet = Image.new("L", (width, header + len(labels) * (row_height + caption) + 8), 255)
    draw = ImageDraw.Draw(sheet)
    if title:
        draw.text((10, 8), title, fill=0, font=font)
    y = header
    for label, strokes in zip(labels, inks):
        draw.text((10, y + 3), label, fill=90, font=small)
        y += caption
        if strokes:
            image = rasterize(strokes, height=row_height, max_width=width - 20)
            sheet.paste(image, (10, y))
        else:
            draw.text((10, y + row_height // 3), "(no ink)", fill=150, font=small)
        y += row_height
    return sheet


def append_metrics(run_dir: Path, record: dict) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    with (run_dir / "metrics.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


def truncate_metrics(run_dir: Path, last_step: int) -> int:
    """Drop metrics rows after ``last_step`` (and lines cut off by a crash).
    Returns the number of rows dropped."""
    path = run_dir / "metrics.jsonl"
    if not path.exists():
        return 0
    lines = path.read_text(encoding="utf-8").splitlines()
    kept = [r for r in read_metrics(run_dir) if r.get("step", 0) <= last_step]
    if len(kept) == len(lines):
        return 0
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text("".join(json.dumps(r) + "\n" for r in kept), encoding="utf-8")
    tmp.replace(path)
    return len(lines) - len(kept)


def read_metrics(run_dir: Path) -> list[dict]:
    path = run_dir / "metrics.jsonl"
    if not path.exists():
        return []
    records = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:  # a line cut off by a crash
            continue
    return records


def notify(title: str, message: str) -> bool:
    """Desktop notification on macOS; a no-op elsewhere. Never raises."""
    if platform.system() != "Darwin":
        return False
    script = f"display notification {json.dumps(message)} with title {json.dumps(title)}"
    try:
        subprocess.run(["osascript", "-e", script], check=False, timeout=10, capture_output=True)
        return True
    except (OSError, subprocess.SubprocessError):
        return False


def _fmt(value, digits: int = 3) -> str:
    return "–" if value is None else f"{value:.{digits}f}".replace(".", ",")


def mirror_to_notes(
    run_dir: Path,
    note_path: Path,
    attachments_dir: Path,
    run_name: str,
    max_images: int = 12,
) -> int:
    """Rewrite the section of ``note_path`` that belongs to ``run_name``.

    Copies preview images into ``attachments_dir`` (prefixed with the run
    name) and writes a metrics table plus the latest previews. Idempotent.
    Returns the number of evaluations written.
    """
    records = read_metrics(run_dir)
    attachments_dir.mkdir(parents=True, exist_ok=True)
    note_path.parent.mkdir(parents=True, exist_ok=True)

    images = []
    for record in records:
        source = run_dir / "progress" / f"step_{record['step']:06d}.png"
        if source.exists():
            target = attachments_dir / f"dc-{run_name}-step_{record['step']:06d}.png"
            if not target.exists() or target.stat().st_size != source.stat().st_size:
                shutil.copyfile(source, target)
            images.append((record["step"], target.name))

    lines = [f"## Trening `{run_name}`", ""]
    if records:
        last = records[-1]
        lines += [
            f"Zadnje stanje: korak **{last['step']}**, {_fmt(last.get('hours'), 1)} h, "
            f"validacijski gubitak **{_fmt(last.get('val_loss'))}**"
            + (f", najbolji {_fmt(last.get('best_val_loss'))}" if last.get("best_val_loss") is not None else "")
            + ".",
            "",
            "| korak | sati | gubitak (trening) | gubitak (validacija) | tokena/s | CER |",
            "|---:|---:|---:|---:|---:|---:|",
        ]
        for r in records:
            lines.append(
                f"| {r['step']} | {_fmt(r.get('hours'), 1)} | {_fmt(r.get('train_loss'))} | "
                f"{_fmt(r.get('val_loss'))} | {_fmt(r.get('tokens_per_s'), 0)} | {_fmt(r.get('cer'), 3)} |"
            )
        lines.append("")
    # Evenly spaced previews, always including the latest one.
    if len(images) > max_images:
        picks = sorted({int(round(i)) for i in np.linspace(0, len(images) - 1, max_images)})
        images = [images[i] for i in picks]
    for step, name in reversed(images):
        lines += [f"### Korak {step}", f"![[{name}]]", ""]

    begin, end = f"<!-- run:{run_name}:begin -->", f"<!-- run:{run_name}:end -->"
    block = "\n".join([begin, *lines, end])
    if note_path.exists():
        text = note_path.read_text(encoding="utf-8")
    else:
        text = (
            "---\ntags:\n  - deepcursive\n  - istrazivanje\n---\n"
            "# Napredak treninga modela formula\n\n"
            "Automatski zapis: iste testne formule i metrike kroz trening. "
            "Odjeljke između oznaka `run:` prepisuje skripta, ostalo se ne dira.\n"
        )
    if begin in text and end in text:
        head, rest = text.split(begin, 1)
        _, tail = rest.split(end, 1)
        text = head + block + tail
    else:
        text = text.rstrip("\n") + "\n\n" + block + "\n"
    note_path.write_text(text, encoding="utf-8")
    return len(records)
