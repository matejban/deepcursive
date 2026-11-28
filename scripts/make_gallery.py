#!/usr/bin/env python3
"""Reproducibly build and optimize the DeepCursive README showcase gallery.

Reads ``docs/gallery/manifest.json`` (the single table of gallery items) and
generates vector PDFs, reMarkable ``.rmdoc`` archives, and optimized PNG page
previews under ``docs/gallery/``.

Usage:
    .venv/bin/python scripts/make_gallery.py
    .venv/bin/python scripts/make_gallery.py --only primjer-md zadaca-tex
    .venv/bin/python scripts/make_gallery.py --check
    .venv/bin/python scripts/make_gallery.py --dry-run
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from typing import Any

from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MANIFEST = REPO_ROOT / "docs" / "gallery" / "manifest.json"
DEFAULT_OUT_DIR = REPO_ROOT / "docs" / "gallery"
DEFAULT_WIDTH = 1100
MAX_FILE_BYTES = 3 * 1024 * 1024
MAX_TOTAL_BYTES = 40 * 1024 * 1024


def _subprocess_env() -> dict[str, str]:
    env = os.environ.copy()
    src_str = str(REPO_ROOT / "src")
    prev = env.get("PYTHONPATH", "")
    parts = [p for p in prev.split(os.pathsep) if p]
    if src_str not in parts:
        env["PYTHONPATH"] = os.pathsep.join([src_str, *parts])
    return env


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        "/System/Library/Fonts/Helvetica.ttc",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    for cand in candidates:
        if Path(cand).is_file():
            try:
                return ImageFont.truetype(cand, size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def optimize_png(
    src_img: Image.Image,
    dest: Path,
    *,
    width: int | None = None,
    grayscale: bool = True,
    colors: int = 48,
) -> Path:
    """Resize (if wider than ``width``) and save an optimized PNG to ``dest``."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    im = src_img
    if width is not None and im.width > width:
        new_h = max(1, round(im.height * (width / im.width)))
        im = im.resize((width, new_h), Image.Resampling.LANCZOS)

    if grayscale:
        # Convert to RGB first so RGBA transparency composites over white cleanly.
        if im.mode == "RGBA":
            bg = Image.new("RGB", im.size, (255, 255, 255))
            bg.paste(im, mask=im.split()[-1])
            im = bg
        gray = im.convert("L")
        # Build a clean palette image with uniform/adaptive grayscale levels for small crisp PNGs.
        pal = gray.convert("RGB").quantize(
            colors=colors,
            method=Image.Quantize.MEDIANCUT,
            dither=Image.Dither.NONE,
        )
        pal.save(dest, format="PNG", optimize=True, compress_level=9)
    else:
        if im.mode == "RGBA":
            bg = Image.new("RGB", im.size, (255, 255, 255))
            bg.paste(im, mask=im.split()[-1])
            im = bg
        elif im.mode not in ("RGB", "P"):
            im = im.convert("RGB")
        im.save(dest, format="PNG", optimize=True, compress_level=9)

    # Optionally run external PNG optimizers when installed on the host.
    if shutil.which("oxipng"):
        subprocess.run(
            ["oxipng", "-o", "3", "--strip", "safe", "--quiet", str(dest)],
            check=False,
        )
    elif shutil.which("pngquant") and not grayscale:
        subprocess.run(
            ["pngquant", "--force", "--skip-if-larger", "--output", str(dest), "256", str(dest)],
            check=False,
        )
    return dest


def rasterize_pdf_page(pdf_path: Path, page_num: int, out_png: Path, *, width: int, grayscale: bool = True) -> Path:
    """Render 1-based ``page_num`` of ``pdf_path`` to an optimized PNG of target ``width``."""
    if not shutil.which("pdftoppm"):
        raise RuntimeError("pdftoppm is required to rasterize PDF pages (install poppler)")
    with tempfile.TemporaryDirectory(prefix="dc-gal-") as tmp:
        prefix = Path(tmp) / "page"
        cmd = [
            "pdftoppm",
            "-png",
            "-f",
            str(page_num),
            "-l",
            str(page_num),
            "-scale-to-x",
            str(width),
            "-scale-to-y",
            "-1",
            str(pdf_path),
            str(prefix),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"pdftoppm failed for {pdf_path} page {page_num}: {proc.stderr.strip()}")
        produced = sorted(Path(tmp).glob("page*.png"))
        if not produced:
            raise RuntimeError(f"pdftoppm produced no PNG for {pdf_path} page {page_num}")
        with Image.open(produced[0]) as im:
            im.load()
            return optimize_png(im, out_png, width=width, grayscale=grayscale)


def _resolve_input_path(rel_or_abs: str) -> Path:
    p = Path(rel_or_abs).expanduser()
    if p.is_absolute():
        return p
    # Allow data/... paths to resolve under $DEEPCURSIVE_DATA when present.
    if rel_or_abs.startswith("data/") and os.environ.get("DEEPCURSIVE_DATA"):
        alt = Path(os.environ["DEEPCURSIVE_DATA"]).expanduser() / rel_or_abs[len("data/"):]
        if alt.exists():
            return alt
    return REPO_ROOT / rel_or_abs


def _run_render_cli(input_path: Path, out_path: Path, extra_args: Sequence[str]) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        "-m",
        "deepcursive.cli",
        "render",
        str(input_path),
        "-o",
        str(out_path),
        *extra_args,
    ]
    proc = subprocess.run(cmd, cwd=str(REPO_ROOT), env=_subprocess_env(), capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(
            f"render failed ({proc.returncode}) for {' '.join(cmd)}:\n"
            f"stdout: {proc.stdout}\nstderr: {proc.stderr}"
        )


def build_render_entry(entry: dict[str, Any], out_dir: Path, default_width: int, *, dry_run: bool) -> None:
    input_spec = entry["input"]
    input_path = _resolve_input_path(input_spec)
    out_pdf = out_dir / entry["pdf"]
    extra_args = [str(a) for a in entry.get("args", [])]
    pages = [int(p) for p in entry.get("pages", [])]
    images = [str(x) for x in entry.get("images", [])]
    width = int(entry.get("width", default_width))
    grayscale = bool(entry.get("grayscale", True))

    if len(pages) != len(images):
        raise ValueError(f"entry {entry['id']!r}: pages ({len(pages)}) != images ({len(images)})")

    if not input_path.is_file():
        if entry.get("optional_input") and out_pdf.is_file() and all((out_dir / im).is_file() for im in images):
            print(f"[skip] {entry['id']}: optional local input {input_spec!r} missing; keeping existing outputs")
            return
        raise FileNotFoundError(f"entry {entry['id']!r}: input not found: {input_path}")

    if dry_run:
        print(f"[dry-run] render {entry['id']}: {input_path} -> {out_pdf} (pages {pages})")
        return

    print(f"[render] {entry['id']} -> {out_pdf.name} (args: {' '.join(extra_args)})")
    _run_render_cli(input_path, out_pdf, extra_args)
    for page_num, img_rel in zip(pages, images, strict=True):
        out_png = out_dir / img_rel
        rasterize_pdf_page(out_pdf, page_num, out_png, width=width, grayscale=grayscale)


def build_rmdoc_entry(entry: dict[str, Any], out_dir: Path, default_width: int, *, dry_run: bool) -> None:
    """Render an editable reMarkable ``.rmdoc`` and rasterize it by round-tripping its strokes."""
    input_path = _resolve_input_path(entry["input"])
    out_rmdoc = out_dir / entry["rmdoc"]
    extra_args = [str(a) for a in entry.get("args", [])]
    images = [str(x) for x in entry.get("images", [])]
    pages = [int(p) for p in entry.get("pages", [1])]
    width = int(entry.get("width", default_width))

    if dry_run:
        print(f"[dry-run] rmdoc {entry['id']}: {input_path} -> {out_rmdoc}")
        return

    print(f"[rmdoc] {entry['id']} -> {out_rmdoc.name}")
    _run_render_cli(input_path, out_rmdoc, extra_args)

    # Read strokes back from the written .rmdoc archive to prove round-trip fidelity.
    src_str = str(REPO_ROOT / "src")
    if src_str not in sys.path:
        sys.path.insert(0, src_str)
    from deepcursive.inkio import read_rmdoc_ink
    from deepcursive.pdf import GRID_PITCH, Page, write_pdf

    doc = read_rmdoc_ink(out_rmdoc.read_bytes(), source=out_rmdoc.name)
    pdf_pages = [
        Page(strokes=[s.points for s in pg.strokes])
        for pg in doc.pages
    ]
    with tempfile.TemporaryDirectory(prefix="dc-rmdoc-") as tmp:
        roundtrip_pdf = Path(tmp) / "roundtrip.pdf"
        write_pdf(roundtrip_pdf, pdf_pages, grid=(GRID_PITCH if "--grid" in extra_args else None))
        for page_num, img_rel in zip(pages, images, strict=True):
            rasterize_pdf_page(roundtrip_pdf, page_num, out_dir / img_rel, width=width, grayscale=True)


def build_montage_entry(entry: dict[str, Any], out_dir: Path, default_width: int, *, dry_run: bool) -> None:
    kind = entry["kind"]
    images = [str(x) for x in entry["images"]]
    if len(images) != 1:
        raise ValueError(f"montage entry {entry['id']!r} must specify exactly 1 output image")
    out_png = out_dir / images[0]
    width = int(entry.get("width", default_width))

    if dry_run:
        print(f"[dry-run] montage ({kind}) {entry['id']} -> {out_png}")
        return

    print(f"[montage] {entry['id']} ({kind}) -> {out_png.name}")
    if kind == "side_by_side":
        panels = entry["panels"]
        gap = 18
        header_h = 38
        panel_w = (width - gap * (len(panels) + 1)) // len(panels)
        rendered: list[tuple[str, Image.Image]] = []
        for p in panels:
            src_path = out_dir / p["image"]
            with Image.open(src_path) as raw:
                im = raw.convert("RGB")
                crop_box = p.get("crop_frac")
                if crop_box:
                    x0, y0, x1, y1 = crop_box
                    im = im.crop((
                        int(im.width * x0),
                        int(im.height * y0),
                        int(im.width * x1),
                        int(im.height * y1),
                    ))
                new_h = max(1, round(im.height * (panel_w / im.width)))
                im = im.resize((panel_w, new_h), Image.Resampling.LANCZOS)
                rendered.append((str(p["label"]), im))

        max_h = max(im.height for _, im in rendered)
        total_h = header_h + max_h + gap
        canvas = Image.new("RGB", (width, total_h), (248, 248, 248))
        draw = ImageDraw.Draw(canvas)
        font = _load_font(20)
        for idx, (label, im) in enumerate(rendered):
            x = gap + idx * (panel_w + gap)
            y = header_h
            draw.text((x + 4, 9), label, fill=(30, 30, 30), font=font)
            canvas.paste(im, (x, y))
            draw.rectangle([x, y, x + panel_w - 1, y + im.height - 1], outline=(195, 195, 195), width=2)
        optimize_png(canvas, out_png, width=width, grayscale=True)

    elif kind == "strip_stack":
        panels = entry["panels"]
        pad = 14
        label_h = 30
        inner_w = width - 2 * pad
        strips: list[tuple[str, Image.Image]] = []
        with tempfile.TemporaryDirectory(prefix="dc-strip-") as tmp:
            for idx, p in enumerate(panels):
                pdf_path = out_dir / p["pdf"]
                page_num = int(p.get("page", 1))
                tmp_png = Path(tmp) / f"p{idx}.png"
                rasterize_pdf_page(pdf_path, page_num, tmp_png, width=inner_w, grayscale=True)
                with Image.open(tmp_png) as raw:
                    im = raw.convert("RGB")
                    x0, y0, x1, y1 = p.get("crop_frac", [0.03, 0.14, 0.97, 0.45])
                    cropped = im.crop((
                        int(im.width * x0),
                        int(im.height * y0),
                        int(im.width * x1),
                        int(im.height * y1),
                    ))
                    new_h = max(1, round(cropped.height * (inner_w / cropped.width)))
                    cropped = cropped.resize((inner_w, new_h), Image.Resampling.LANCZOS)
                    strips.append((str(p["label"]), cropped))

        total_h = pad + sum(label_h + im.height + pad for _, im in strips)
        canvas = Image.new("RGB", (width, total_h), (248, 248, 248))
        draw = ImageDraw.Draw(canvas)
        font = _load_font(19)
        y = pad
        for label, im in strips:
            draw.rectangle([pad, y, pad + inner_w - 1, y + label_h + im.height], fill=(255, 255, 255), outline=(195, 195, 195), width=2)
            draw.rectangle([pad + 1, y + 1, pad + inner_w - 2, y + label_h], fill=(238, 238, 238))
            draw.text((pad + 10, y + 5), label, fill=(25, 25, 25), font=font)
            canvas.paste(im, (pad, y + label_h))
            y += label_h + im.height + pad
        optimize_png(canvas, out_png, width=width, grayscale=True)

    else:
        raise ValueError(f"unsupported montage kind {kind!r} in entry {entry['id']!r}")


def build_static_entry(entry: dict[str, Any], out_dir: Path, default_width: int, *, dry_run: bool) -> None:
    width = int(entry.get("width", default_width))
    grayscale = bool(entry.get("grayscale", True))

    pdf_rel = entry.get("pdf")
    pdf_src = entry.get("source_pdf")
    if pdf_rel and pdf_src:
        src = Path(pdf_src).expanduser()
        dst = out_dir / pdf_rel
        if src.is_file():
            if dry_run:
                print(f"[dry-run] copy static PDF {src} -> {dst}")
            else:
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)
                print(f"[static] copied {dst.name}")
        elif dst.is_file():
            print(f"[skip] {entry['id']}: static PDF source missing ({src}); keeping {dst.name}")
        else:
            raise FileNotFoundError(f"static PDF source missing and no committed copy: {src}")

    img_rels = [str(x) for x in entry.get("images", [])]
    img_srcs = [str(x) for x in entry.get("source_images", [])]
    if len(img_rels) != len(img_srcs):
        raise ValueError(f"static entry {entry['id']!r}: images vs source_images count mismatch")

    for img_rel, img_src in zip(img_rels, img_srcs, strict=True):
        src = Path(img_src).expanduser()
        dst = out_dir / img_rel
        if src.is_file():
            if dry_run:
                print(f"[dry-run] optimize static PNG {src} -> {dst}")
            else:
                with Image.open(src) as im:
                    im.load()
                    optimize_png(im, dst, width=width, grayscale=grayscale)
                print(f"[static] optimized {dst.name}")
        elif dst.is_file():
            print(f"[skip] {entry['id']}: static PNG source missing ({src}); keeping {dst.name}")
        else:
            raise FileNotFoundError(f"static PNG source missing and no committed copy: {src}")


def manifest_expected_files(manifest: dict[str, Any]) -> set[str]:
    expected: set[str] = set()
    for entry in manifest.get("examples", []):
        for key in ("pdf", "rmdoc"):
            val = entry.get(key)
            if val:
                expected.add(str(val))
        for img in entry.get("images", []):
            expected.add(str(img))
    return expected


def check_gallery(manifest_path: Path, out_dir: Path) -> int:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected = manifest_expected_files(manifest)
    missing = [rel for rel in sorted(expected) if not (out_dir / rel).is_file()]
    actual = {
        p.relative_to(out_dir).as_posix()
        for p in out_dir.rglob("*")
        if p.is_file() and p.name != manifest_path.name
    }
    extra = sorted(actual - expected)
    oversized: list[tuple[str, int]] = []
    total_bytes = 0
    for rel in sorted(actual):
        sz = (out_dir / rel).stat().st_size
        total_bytes += sz
        if sz > MAX_FILE_BYTES:
            oversized.append((rel, sz))

    ok = True
    if missing:
        print(f"ERROR: missing gallery files: {missing}", file=sys.stderr)
        ok = False
    if extra:
        print(f"ERROR: unlisted gallery files: {extra}", file=sys.stderr)
        ok = False
    if oversized:
        print(f"ERROR: gallery files > {MAX_FILE_BYTES} bytes: {oversized}", file=sys.stderr)
        ok = False
    if total_bytes > MAX_TOTAL_BYTES:
        print(f"ERROR: total gallery size {total_bytes} > {MAX_TOTAL_BYTES} bytes", file=sys.stderr)
        ok = False

    print(
        f"Gallery check: {len(expected)} expected files, {len(actual)} on disk, "
        f"total {total_bytes / (1024 * 1024):.2f} MB — {'OK' if ok else 'FAILED'}"
    )
    return 0 if ok else 1


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build and optimize DeepCursive README showcase gallery.")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST, help="Path to manifest.json")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Output gallery directory")
    parser.add_argument("--width", type=int, default=DEFAULT_WIDTH, help="Default PNG width in px")
    parser.add_argument("--only", nargs="+", default=None, help="Build only specific example IDs")
    parser.add_argument("--dry-run", action="store_true", help="Show planned work without writing")
    parser.add_argument("--check", action="store_true", help="Verify manifest matches files on disk and size limits")
    args = parser.parse_args(argv)

    if args.check:
        return check_gallery(args.manifest, args.out_dir)

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    entries = manifest.get("examples", [])
    selected_ids = set(args.only) if args.only else None

    if selected_ids is not None:
        known = {e["id"] for e in entries}
        unknown = sorted(selected_ids - known)
        if unknown:
            print(f"error: unknown example id(s): {unknown}", file=sys.stderr)
            return 2

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for entry in entries:
        if selected_ids is not None and entry["id"] not in selected_ids:
            continue
        mode = entry["mode"]
        if mode == "render":
            build_render_entry(entry, args.out_dir, args.width, dry_run=args.dry_run)
        elif mode == "rmdoc":
            build_rmdoc_entry(entry, args.out_dir, args.width, dry_run=args.dry_run)
        elif mode == "montage":
            build_montage_entry(entry, args.out_dir, args.width, dry_run=args.dry_run)
        elif mode == "static":
            build_static_entry(entry, args.out_dir, args.width, dry_run=args.dry_run)
        else:
            raise ValueError(f"unsupported mode {mode!r} in entry {entry['id']!r}")

    if not args.dry_run and selected_ids is None:
        return check_gallery(args.manifest, args.out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
