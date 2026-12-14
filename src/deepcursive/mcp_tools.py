"""Local MCP tools and thin stdio server wrapper around the DeepCursive renderer.

The core functions (:func:`napisi`, :func:`popis_stilova`, :func:`dodaj_stil`,
:func:`stanje_stila`, :func:`stanje`) are pure Python callables that do not
depend on the optional ``mcp`` package, so they can be imported and tested in
any environment. :func:`create_mcp_server` and :func:`run_mcp_server` lazily
import ``mcp`` and expose these functions over stdio without any network access.
"""

from __future__ import annotations

import argparse
import base64
import contextlib
import importlib.util
import inspect
import io
import json
import os
import platform
import re
import sys
import threading
import time
import unicodedata
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from . import __version__
from .layout import DEFAULT_LAYOUT, LAYOUT_PRESETS, LayoutOptions, layout_preset
from .paths import REPO_ROOT, data_dir
from .pdf import GRID_PITCH, STROKE_WIDTH, Page
from .render import RenderResult, kind_of, parse, render_document
from .rm import write_rmdoc
from .styles import StyleError, add_style_lines, check_style_name, list_styles, load_style
from .symbols import SymbolBank, find_symbols_dir, prebuilt_generic_bank_path, style_dir
from .textmodel import (
    TextLine,
    TextStyle,
    TextStyleError,
    add_style_from_lines,
    deltas_to_strokes,
    list_text_styles,
    load_text_style,
    save_text_style,
)

DEFAULT_OUTPUT_SUBDIR = Path("outputs") / "mcp"
SUPPORTED_FORMATS = ("pdf", "rmdoc")
SUPPORTED_LAYOUTS = tuple(sorted(LAYOUT_PRESETS))
SUPPORTED_ENGINES = ("mathtext", "model")
SUPPORTED_GLYPH_SOURCES = ("bank", "scrawler", "auto")
SUPPORTED_TEXT_ENGINES = ("auto", "bank", "model")
ALLOWED_SETTING_KEYS = frozenset({
    "layout",
    "izgled",
    "slant",
    "nagib",
    "seed",
    "sjeme",
    "grid",
    "mreza",
    "format",
    "engine",
    "formule",
    "glyph_source",
    "znakovi",
    "scrawler_ref",
    "text_engine",
    "tekst",
    "output",
    "izlaz",
    "kind",
    "input_format",
})
_FORBIDDEN_DIR_NAMES = frozenset({".git", ".venv", ".venv-eval", "node_modules", "__pycache__"})
_LATEX_HINT_RE = re.compile(
    r"\\(?:documentclass|begin\{document\}|section\*?|subsection\*?|subsubsection\*?"
    r"|maketitle|begin\{(?:align|equation|gather|multline|itemize|enumerate|description|tabular)\*?)"
)

# Core symbols prefetched when background Scrawler glyph generation is requested
# (shared with `deepcursive style add --prepare-glyphs`).
from .style_profile import CORE_FORMULA_LABELS as _CORE_SCRAWLER_PREFETCH  # noqa: E402

_STYLE_JOBS_LOCK = threading.Lock()
_STYLE_JOBS: dict[str, dict[str, Any]] = {}


class McpUnavailable(ImportError):
    """Raised when ``deepcursive mcp`` is invoked without the optional ``mcp`` SDK."""


def require_mcp() -> Any:
    """Lazily import and return the MCP server class (supports ``mcp`` 1.x and 2.x)."""
    try:
        from mcp.server.mcpserver import MCPServer

        return MCPServer
    except ImportError:
        pass
    try:
        from mcp.server.fastmcp import FastMCP

        return FastMCP
    except ImportError as exc:
        raise McpUnavailable(
            "The local MCP server requires the optional 'mcp' package. "
            "Install it with: ./scripts/setup.sh --with-mcp (or: pip install -e '.[mcp]')"
        ) from exc


def _is_real_mcp_server_class(server_cls: Any) -> bool:
    mod = getattr(server_cls, "__module__", "")
    return isinstance(mod, str) and (mod == "mcp" or mod.startswith("mcp."))


def _make_mcp_result(
    payload: Any,
    *,
    image_png: bytes | None = None,
    is_error: bool = False,
) -> Any:
    """Build an MCP ``CallToolResult`` with JSON text and optional PNG ``ImageContent``."""
    from mcp import types

    text = payload if isinstance(payload, str) else json.dumps(payload, indent=2, ensure_ascii=False)
    content: list[Any] = [types.TextContent(type="text", text=text)]
    if image_png:
        b64 = base64.b64encode(image_png).decode("ascii")
        content.append(types.ImageContent(type="image", data=b64, mimeType="image/png"))
    return types.CallToolResult(content=content, isError=is_error)


def _format_mcp_error(exc: Exception) -> dict[str, Any]:
    return {
        "ok": False,
        "greska": str(exc),
        "tip": type(exc).__name__,
    }


# --------------------------------------------------------------------------
# Path validation & sandboxing
# --------------------------------------------------------------------------


def _is_fs_root(path: Path) -> bool:
    return path == path.parent


def _resolve_dir_entry(raw: str | Path, label: str) -> Path:
    p = _check_no_traversal(raw, label)
    candidate = p if p.is_absolute() else (Path.cwd() / p)
    resolved = candidate.resolve()
    if _is_fs_root(resolved):
        raise ValueError(f"filesystem root is not allowed as {label}: {raw}")
    return resolved


def _default_allowed_roots(extra: Sequence[str | Path] | None = None) -> tuple[Path, ...]:
    candidates: list[Path] = [
        Path.cwd().resolve(),
        REPO_ROOT.resolve(),
        data_dir().resolve(),
    ]
    roots: list[Path] = [r for r in candidates if not _is_fs_root(r)]
    if extra:
        for item in extra:
            roots.append(_resolve_dir_entry(item, "allowed directory"))
    unique: list[Path] = []
    for r in roots:
        if r not in unique:
            unique.append(r)
    return tuple(unique)


def _explicit_allowed_roots(allowed_dirs: Sequence[str | Path]) -> tuple[Path, ...]:
    unique: list[Path] = []
    for d in allowed_dirs:
        resolved = _resolve_dir_entry(d, "allowed directory")
        if resolved not in unique:
            unique.append(resolved)
    return tuple(unique)


def _check_no_traversal(raw: str | Path, label: str = "path") -> Path:
    text = str(raw).strip()
    if not text:
        raise ValueError(f"{label} must not be empty")
    if "\x00" in text:
        raise ValueError(f"null byte is not allowed in {label}")
    p = Path(text)
    if ".." in p.parts:
        raise ValueError(f"path traversal ('..') is not allowed in {label}: {raw}")
    return p


def _norm_parts(path: Path, *, fold_case: bool = False) -> tuple[str, ...]:
    parts = [unicodedata.normalize("NFC", part) for part in path.parts]
    if fold_case:
        parts = [part.casefold() for part in parts]
    return tuple(parts)


def _is_within(target: Path, root: Path, *, fold_case: bool = False) -> bool:
    t_parts = _norm_parts(target, fold_case=fold_case)
    r_parts = _norm_parts(root, fold_case=fold_case)
    return len(t_parts) >= len(r_parts) and t_parts[: len(r_parts)] == r_parts


def _is_within_any(target: Path, roots: Sequence[Path]) -> bool:
    return any(_is_within(target, r) for r in roots)


def _check_protected_output_path(path: Path) -> None:
    folded_parts = _norm_parts(path, fold_case=True)
    for raw_part, folded_part in zip(path.parts, folded_parts):
        if folded_part in _FORBIDDEN_DIR_NAMES:
            raise ValueError(f"refusing to write into protected directory {raw_part!r}")
    src_root = (REPO_ROOT / "src").resolve()
    if _is_within(path, src_root, fold_case=True):
        raise ValueError("refusing to write outputs inside package source directory")


def _validate_readable_file(raw: str | Path, allowed_roots: Sequence[Path], *, label: str = "input path") -> Path:
    p = _check_no_traversal(raw, label)
    candidate = p if p.is_absolute() else (Path.cwd() / p)
    resolved = candidate.resolve()
    if not _is_within_any(resolved, allowed_roots):
        allowed_str = ", ".join(str(r) for r in allowed_roots)
        raise ValueError(f"{label} {raw!r} resolves outside allowed directories ({allowed_str})")
    if not resolved.is_file():
        raise FileNotFoundError(f"input file does not exist: {raw}")
    return resolved


_STYLE_REF_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")


def _check_style_ref_name(name: str, label: str) -> None:
    """A style name used to *read* a style (render): same shape as stored style
    names, never a path. Unlike ``check_style_name`` it accepts the reserved
    built-in names (``generic-1`` ...), which are valid to render with."""
    if not _STYLE_REF_NAME_RE.match(name or "") or ".." in name:
        raise ValueError(f"{label} {name!r} is not a style name (letters, digits, '-', '_' or '.'; no paths)")


def _validate_scrawler_ref(ref: str, allowed_roots: Sequence[Path]) -> str:
    """``scrawler_ref`` is either an installed style name or a reference file
    inside the allowed directories; anything else is refused."""
    raw = str(ref).strip()
    looks_like_file = raw.lower().endswith((".npy", ".json"))
    if not looks_like_file and _STYLE_REF_NAME_RE.match(raw) and ".." not in raw:
        return raw
    return str(_validate_readable_file(raw, allowed_roots, label="scrawler_ref"))


def _validate_input_path(raw: str | Path, allowed_roots: Sequence[Path]) -> Path:
    p = _check_no_traversal(raw, "input path")
    candidate = p if p.is_absolute() else (Path.cwd() / p)
    resolved = candidate.resolve()
    if not _is_within_any(resolved, allowed_roots):
        allowed_str = ", ".join(str(r) for r in allowed_roots)
        raise ValueError(f"input path {raw!r} resolves outside allowed directories ({allowed_str})")
    kind_of(resolved)
    if not resolved.is_file():
        raise FileNotFoundError(f"input file does not exist: {raw}")
    return resolved


def _resolve_output_dir(
    output_dir: str | Path | None,
    allowed_roots: Sequence[Path],
) -> Path:
    if output_dir is None:
        cwd = Path.cwd().resolve()
        anchor = REPO_ROOT.resolve() if _is_fs_root(cwd) else cwd
        base = (anchor / DEFAULT_OUTPUT_SUBDIR).resolve()
    else:
        base = _resolve_dir_entry(output_dir, "output directory")
    if not _is_within_any(base, allowed_roots):
        allowed_str = ", ".join(str(r) for r in allowed_roots)
        raise ValueError(
            f"output directory {str(output_dir or DEFAULT_OUTPUT_SUBDIR)!r} resolves outside "
            f"allowed directories ({allowed_str})"
        )
    _check_protected_output_path(base)
    return base


def _resolve_sandbox(
    output_dir: str | Path | None,
    allowed_dirs: Sequence[str | Path] | None,
) -> tuple[tuple[Path, ...], Path]:
    if allowed_dirs is None:
        extra_roots: list[str | Path] = []
        if output_dir is not None:
            _resolve_dir_entry(output_dir, "output directory")
            extra_roots.append(output_dir)
        roots = _default_allowed_roots(extra_roots)
    else:
        roots = _explicit_allowed_roots(allowed_dirs)
    base_out = _resolve_output_dir(output_dir, roots)
    return roots, base_out


def _resolve_output_path(
    izlaz: str | Path | None,
    *,
    base_output_dir: Path,
    allowed_roots: Sequence[Path],
    default_stem: str,
    fmt: str,
) -> Path:
    ext = f".{fmt}"
    if izlaz is None:
        target = base_output_dir / f"{default_stem}{ext}"
    else:
        raw_text = str(izlaz).strip()
        p = _check_no_traversal(raw_text, "output path")
        trailing_sep = raw_text.endswith(("/", "\\"))
        candidate = p if p.is_absolute() else (base_output_dir / p)
        cand_resolved = candidate.resolve()
        if not _is_within(cand_resolved, base_output_dir):
            raise ValueError(
                f"output path {str(izlaz)!r} escapes the allowed output directory {str(base_output_dir)!r}"
            )
        if not _is_within_any(cand_resolved, allowed_roots):
            raise ValueError(f"output path {str(izlaz)!r} resolves outside allowed directories")
        _check_protected_output_path(cand_resolved)
        if trailing_sep or cand_resolved.is_dir() or _norm_parts(cand_resolved) == _norm_parts(base_output_dir):
            target = cand_resolved / f"{default_stem}{ext}"
        elif candidate.suffix:
            suf = candidate.suffix.lower()
            if suf not in (".pdf", ".rmdoc"):
                raise ValueError(f"unsupported output extension {candidate.suffix!r}; expected '.pdf' or '.rmdoc'")
            target = candidate.with_suffix(ext) if suf != ext else candidate
        else:
            target = candidate.with_suffix(ext)
    resolved = target.resolve()
    if not _is_within(resolved, base_output_dir) or _norm_parts(resolved) == _norm_parts(base_output_dir):
        raise ValueError(
            f"output path {str(izlaz)!r} escapes the allowed output directory {str(base_output_dir)!r}"
        )
    if not _is_within_any(resolved, allowed_roots):
        raise ValueError(f"output path {str(izlaz)!r} resolves outside allowed directories")
    _check_protected_output_path(resolved)
    if resolved.is_dir():
        raise ValueError(f"output path {str(izlaz)!r} points to a directory")
    return resolved


# --------------------------------------------------------------------------
# Preview image rendering (pure Pillow, no external PDF rasterizer needed)
# --------------------------------------------------------------------------


def render_page_preview_png(
    page: Page,
    *,
    width: float,
    height: float,
    grid: float | None = None,
    max_height: int = 900,
) -> bytes:
    """Render one handwritten :class:`Page` directly to a compact PNG preview."""
    page_w = max(1.0, float(width))
    page_h = max(1.0, float(height))
    out_h = min(max_height, max(320, int(round(page_h * 1.5))))
    out_w = max(200, int(round(out_h * (page_w / page_h))))
    ss = 2
    img = Image.new("L", (out_w * ss, out_h * ss), 255)
    draw = ImageDraw.Draw(img)

    sx = (out_w * ss) / page_w
    sy = (out_h * ss) / page_h

    if grid and grid > 0:
        grid_color = 215
        n_x = int(page_w / grid)
        n_y = int(page_h / grid)
        for i in range(1, n_x + 1):
            x = int(round(i * grid * sx))
            draw.line([(x, 0), (x, out_h * ss)], fill=grid_color, width=1)
        for i in range(1, n_y + 1):
            y = int(round(i * grid * sy))
            draw.line([(0, y), (out_w * ss, y)], fill=grid_color, width=1)

    stroke_px = max(2, int(round(STROKE_WIDTH * sx)))
    radius = stroke_px / 2.0
    for stroke in page.strokes:
        pts = np.asarray(stroke, dtype=np.float64)
        if pts.ndim != 2 or len(pts) == 0:
            continue
        xy = [(float(p[0] * sx), float(p[1] * sy)) for p in pts]
        if len(xy) == 1:
            x0, y0 = xy[0]
            draw.ellipse([x0 - radius, y0 - radius, x0 + radius, y0 + radius], fill=0)
            continue
        draw.line(xy, fill=0, width=stroke_px, joint="curve")
        for x0, y0 in (xy[0], xy[-1]):
            draw.ellipse([x0 - radius, y0 - radius, x0 + radius, y0 + radius], fill=0)

    final_img = img.resize((out_w, out_h), Image.LANCZOS)
    buf = io.BytesIO()
    final_img.save(buf, format="PNG", optimize=True)
    return buf.getvalue()


# --------------------------------------------------------------------------
# Layout & settings helpers
# --------------------------------------------------------------------------


def _build_layout_options(layout_name: str | None, slant: float | None) -> LayoutOptions:
    if layout_name is not None and layout_name not in LAYOUT_PRESETS:
        raise ValueError(f"unknown layout {layout_name!r}; expected one of {list(SUPPORTED_LAYOUTS)}")
    if slant is not None:
        if isinstance(slant, bool) or not isinstance(slant, (int, float)):
            raise ValueError(f"slant must be a number of degrees, got {slant!r}")
        slant_val = float(slant)
        if not -30.0 <= slant_val <= 30.0:
            raise ValueError(f"slant must be between -30 and 30 degrees, got {slant_val:g}")
    else:
        slant_val = None

    name = layout_name if layout_name is not None else DEFAULT_LAYOUT
    return layout_preset(name, slant=slant_val)


def _parse_settings(
    postavke: Mapping[str, Any] | None,
    explicit_izlaz: str | Path | None,
    *,
    explicit_layout: str | None = None,
    explicit_slant: float | None = None,
    explicit_seed: int | None = None,
    explicit_grid: bool | None = None,
    explicit_format: str | None = None,
    explicit_engine: str | None = None,
    explicit_glyph_source: str | None = None,
    explicit_scrawler_ref: str | None = None,
    explicit_text_engine: str | None = None,
) -> dict[str, Any]:
    if postavke is None:
        cfg: dict[str, Any] = {}
    elif isinstance(postavke, Mapping):
        cfg = dict(postavke)
    else:
        raise ValueError(f"postavke must be a mapping/dict, got {type(postavke).__name__}")

    unknown = sorted(set(cfg) - ALLOWED_SETTING_KEYS)
    if unknown:
        raise ValueError(f"unknown setting(s) in postavke: {', '.join(unknown)}")

    layout_name = (
        explicit_layout
        if explicit_layout is not None
        else (cfg.get("layout") if cfg.get("layout") is not None else cfg.get("izgled"))
    )
    slant = (
        explicit_slant
        if explicit_slant is not None
        else (cfg.get("slant") if cfg.get("slant") is not None else cfg.get("nagib"))
    )
    options = _build_layout_options(layout_name, slant)

    raw_seed = (
        explicit_seed
        if explicit_seed is not None
        else (cfg.get("seed") if "seed" in cfg else cfg.get("sjeme", 0))
    )
    if raw_seed is None:
        seed = 0
    elif isinstance(raw_seed, bool) or not isinstance(raw_seed, int):
        try:
            if isinstance(raw_seed, str) and raw_seed.strip().isdigit():
                seed = int(raw_seed.strip())
            else:
                raise ValueError
        except ValueError:
            raise ValueError(f"seed must be a non-negative integer, got {raw_seed!r}") from None
    else:
        seed = raw_seed
    if seed < 0:
        raise ValueError(f"seed must be 0 or greater, got {seed}")

    raw_grid = (
        explicit_grid
        if explicit_grid is not None
        else (cfg.get("grid") if "grid" in cfg else cfg.get("mreza", False))
    )
    if not isinstance(raw_grid, bool):
        raise ValueError(f"grid must be a boolean, got {raw_grid!r}")
    grid = raw_grid

    izlaz = explicit_izlaz if explicit_izlaz is not None else (cfg.get("izlaz") or cfg.get("output"))

    raw_fmt = explicit_format if explicit_format is not None else cfg.get("format")
    if raw_fmt is None:
        if (
            izlaz is not None
            and not str(izlaz).strip().endswith(("/", "\\"))
            and Path(str(izlaz)).suffix.lower() == ".rmdoc"
        ):
            fmt = "rmdoc"
        else:
            fmt = "pdf"
    else:
        fmt = str(raw_fmt).strip().lower().lstrip(".")
        if fmt not in SUPPORTED_FORMATS:
            raise ValueError(f"unknown format {raw_fmt!r}; expected 'pdf' or 'rmdoc'")

    raw_engine = (
        explicit_engine
        if explicit_engine is not None
        else (cfg.get("formule") if cfg.get("formule") is not None else cfg.get("engine"))
    )
    engine = str(raw_engine or "mathtext").strip().lower()
    if engine not in SUPPORTED_ENGINES:
        raise ValueError(f"unknown engine {engine!r}; expected 'mathtext' or 'model'")

    raw_glyphs = (
        explicit_glyph_source
        if explicit_glyph_source is not None
        else (cfg.get("znakovi") if cfg.get("znakovi") is not None else cfg.get("glyph_source"))
    )
    glyph_source_mode = str(raw_glyphs or "bank").strip().lower()
    if glyph_source_mode not in SUPPORTED_GLYPH_SOURCES:
        raise ValueError(
            f"unknown glyph source {glyph_source_mode!r}; expected one of {list(SUPPORTED_GLYPH_SOURCES)}"
        )

    scrawler_ref = (
        explicit_scrawler_ref
        if explicit_scrawler_ref is not None
        else cfg.get("scrawler_ref")
    )

    raw_text = (
        explicit_text_engine
        if explicit_text_engine is not None
        else (cfg.get("tekst") if cfg.get("tekst") is not None else cfg.get("text_engine"))
    )
    text_engine = str(raw_text or "auto").strip().lower()
    if text_engine not in SUPPORTED_TEXT_ENGINES:
        raise ValueError(
            f"unknown text engine {text_engine!r}; expected one of {list(SUPPORTED_TEXT_ENGINES)}"
        )

    raw_kind = cfg.get("kind") or cfg.get("input_format")
    if raw_kind is not None:
        k = str(raw_kind).strip().lower().lstrip(".")
        if k in ("md", "markdown"):
            input_kind: str | None = "markdown"
        elif k in ("tex", "latex"):
            input_kind = "latex"
        else:
            raise ValueError(f"unknown input format {raw_kind!r}; expected 'markdown' or 'latex'")
    else:
        input_kind = None

    return {
        "options": options,
        "seed": seed,
        "grid": grid,
        "format": fmt,
        "engine": engine,
        "glyph_source": glyph_source_mode,
        "scrawler_ref": scrawler_ref,
        "text_engine": text_engine,
        "izlaz": izlaz,
        "input_kind": input_kind,
    }


def _detect_kind(source: str) -> str:
    return "latex" if _LATEX_HINT_RE.search(source) else "markdown"


def _render_supports_text_engine() -> bool:
    return "text_engine" in inspect.signature(render_document).parameters


def _enable_model_text(style_name: str, kwargs: dict[str, Any], warn: Callable[[str], None]) -> None:
    """Switch the render to the connected-text engine (``tekst=model``), or warn and fall back."""
    if not _render_supports_text_engine():
        warn(
            "cursive text engine ('tekst=model') is not available in this build yet; "
            "falling back to print/bank text"
        )
        return
    from . import style_profile
    from .textmodel.backend import default_scrawler_dir
    from .textmodel.engine import resolve_text_style
    from .textmodel.style_store import TextStyleError

    missing = style_profile.text_model_missing()
    if missing:
        warn(
            f"cursive text engine ('tekst=model') unavailable (missing: {missing} at {default_scrawler_dir()}); "
            "falling back to print/bank text (install with './scripts/setup.sh --with-scrawler --with-model')"
        )
        return
    try:
        resolved_ts = resolve_text_style(
            None,
            pack_style_name=style_name if style_name != "generic" else None,
        )
    except TextStyleError as exc:
        warn(f"cursive text engine ('tekst=model') unavailable ({exc}); falling back to print/bank text")
        return
    kwargs["text_engine"] = "model"
    kwargs["text_style"] = resolved_ts


# --------------------------------------------------------------------------
# Capability inspection helpers (lightweight; never imports torch)
# --------------------------------------------------------------------------


def _pkg_installed(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def _scrawler_capability() -> dict[str, Any]:
    from .style_profile import scrawler_capability

    return scrawler_capability()


def _formula_model_capability() -> dict[str, Any]:
    env_key = "DEEPCURSIVE_FORMULA_CHECKPOINT"
    candidates = (
        ("m-nosynth", Path("runs") / "full-v2-m-nosynth" / "last.pt"),
        ("s-nosynth", Path("runs") / "abl-s-nosynth" / "last.pt"),
        ("s", Path("runs") / "full-v2-s" / "last.pt"),
        ("m", Path("runs") / "full-v2-m" / "last.pt"),
    )

    root = data_dir()
    has_torch = _pkg_installed("torch")
    found_models: list[str] = []
    resolved: Path | None = None

    env_val = os.environ.get(env_key, "").strip()
    if env_val:
        env_path = Path(env_val).expanduser()
        if env_path.is_file():
            resolved = env_path
            found_models.append(f"custom ({env_key})")

    for label, rel in candidates:
        p = root / rel
        if p.is_file():
            found_models.append(label)
            if resolved is None:
                resolved = p

    ckpt_exists = resolved is not None and resolved.is_file()
    return {
        "dostupno": has_torch and ckpt_exists,
        "checkpoint": str(resolved) if ckpt_exists else None,
        "dostupni_modeli": found_models,
        "torch_instaliran": has_torch,
        "sto_dobivas": (
            "Neuronski model formula (--engine model / formule='model') uz provjeru sucem; "
            "zadani mathtext raspored radi i bez ovih težina."
        ),
        "naredba": "./scripts/setup.sh --with-model",
    }


# --------------------------------------------------------------------------
# Public MCP tool functions
# --------------------------------------------------------------------------


def _napisi_with_preview(
    dokument: str | None = None,
    stil: str = "generic",
    postavke: Mapping[str, Any] | None = None,
    *,
    putanja: str | Path | None = None,
    izlaz: str | Path | None = None,
    layout: str | None = None,
    izgled: str | None = None,
    slant: float | None = None,
    sjeme: int | None = None,
    format: str | None = None,
    formule: str | None = None,
    znakovi: str | None = None,
    scrawler_ref: str | None = None,
    tekst: str | None = None,
    grid: bool | None = None,
    output_dir: str | Path | None = None,
    allowed_dirs: Sequence[str | Path] | None = None,
    bank: SymbolBank | None = None,
    glyph_source: Any | None = None,
) -> tuple[dict[str, Any], bytes]:
    if dokument is None and putanja is None:
        raise ValueError("either 'dokument' (text) or 'putanja' (file path) must be provided")
    if dokument is not None and putanja is not None:
        raise ValueError("pass either 'dokument' or 'putanja', not both")

    roots, base_out_dir = _resolve_sandbox(output_dir, allowed_dirs)
    effective_layout = layout if layout is not None else izgled
    parsed = _parse_settings(
        postavke,
        izlaz,
        explicit_layout=effective_layout,
        explicit_slant=slant,
        explicit_seed=sjeme,
        explicit_grid=grid,
        explicit_format=format,
        explicit_engine=formule,
        explicit_glyph_source=znakovi,
        explicit_scrawler_ref=scrawler_ref,
        explicit_text_engine=tekst,
    )
    options: LayoutOptions = parsed["options"]
    seed: int = parsed["seed"]
    use_grid: bool = parsed["grid"]
    fmt: str = parsed["format"]
    engine: str = parsed["engine"]
    glyph_mode: str = parsed["glyph_source"]
    chosen_scrawler_ref: str | None = parsed["scrawler_ref"]
    text_engine_mode: str = parsed["text_engine"]
    chosen_izlaz = parsed["izlaz"]
    explicit_kind: str | None = parsed["input_kind"]

    input_file: Path | None = None
    if putanja is not None:
        input_file = _validate_input_path(putanja, roots)
    else:
        if isinstance(dokument, Path):
            raise ValueError("pass file paths via 'putanja', not 'dokument'")
        if not isinstance(dokument, str):
            raise ValueError(f"dokument must be a string, got {type(dokument).__name__}")
        if not dokument.strip():
            raise ValueError("dokument must not be empty")

    if input_file is not None:
        source_text = input_file.read_text(encoding="utf-8")
        doc_kind = explicit_kind or kind_of(input_file)
        default_stem = input_file.stem
    else:
        assert isinstance(dokument, str)
        source_text = dokument
        doc_kind = explicit_kind or _detect_kind(source_text)
        default_stem = "dokument"

    out_path = _resolve_output_path(
        chosen_izlaz,
        base_output_dir=base_out_dir,
        allowed_roots=roots,
        default_stem=default_stem,
        fmt=fmt,
    )

    if fmt == "rmdoc":
        from .rm import require_rmscene

        require_rmscene()

    warnings_list: list[str] = []
    fallbacks: list[str] = []

    def _collect_warn(msg: str) -> None:
        text = str(msg)
        warnings_list.append(text)
        low = text.lower()
        if any(tok in low for tok in ("falling back", "fallback", "rezerv", "unavailable")):
            fallbacks.append(text)

    style_name = (stil or "generic").strip()
    if style_name != "generic":
        _check_style_ref_name(style_name, "stil")
    if chosen_scrawler_ref is not None:
        chosen_scrawler_ref = _validate_scrawler_ref(chosen_scrawler_ref, roots)
    sdir = style_dir(style_name) if style_name != "generic" else None
    has_text_only_style = (
        sdir is not None
        and not (sdir / "bank.npz").is_file()
        and ((sdir / "text_style.json").is_file() or (sdir / "lines.jsonl").is_file())
    )

    from . import style_profile

    profile = None
    if style_name != "generic":
        try:
            profile = style_profile.load_profile(style_name)
        except style_profile.ProfileError as exc:
            raise ValueError(str(exc)) from None

    owns_glyph_source = False
    glyph_source_obj = glyph_source
    effective_glyph_mode = glyph_mode
    extra_render_kwargs: dict[str, Any] = {}
    writer = None
    effective_style_name = style_name
    # PyTorch reads PYTORCH_ENABLE_MPS_FALLBACK once, at the first `import torch`; glyph preparation in
    # plan_render / ScrawlerGlyphSource may import it before the text engine does, so set it up front.
    if text_engine_mode == "model" or (
        profile is not None and text_engine_mode == "auto"
        and style_profile.text_engine_for(profile)[0] == "model"
    ):
        from .textmodel.backend import enable_mps_fallback_for_process

        enable_mps_fallback_for_process("auto")
    if profile is not None:
        # Same path as `deepcursive render --style NAME` (style_profile.plan_render).
        cfg = dict(postavke or {})
        given_layout = effective_layout if effective_layout is not None else (
            cfg.get("layout") if cfg.get("layout") is not None else cfg.get("izgled"))
        given_slant = slant if slant is not None else (
            cfg.get("slant") if cfg.get("slant") is not None else cfg.get("nagib"))
        raw_mode = znakovi if znakovi is not None else (
            cfg.get("znakovi") if cfg.get("znakovi") is not None else cfg.get("glyph_source"))
        explicit_mode = None if raw_mode is None or str(raw_mode).strip().lower() == "auto" \
            else str(raw_mode).strip().lower()
        with _STYLE_JOBS_LOCK:
            job_running = (_STYLE_JOBS.get(style_name) or {}).get("status") == "generating"
        if job_running:
            warnings_list.append(
                f"formula glyphs of '{style_name}' are being prepared in the background "
                "(see stanje_stila); this render does not start a second preparation"
            )
        plan = style_profile.plan_render(
            style_name,
            profile,
            seed=seed,
            glyph_source=explicit_mode,
            scrawler_ref=chosen_scrawler_ref,
            slant=given_slant,
            layout=given_layout,
            bank=bank,
            glyph_source_obj=glyph_source,
            prepare=not job_running,
            warn=_collect_warn,
            progress=lambda msg: print(msg, file=sys.stderr),
            text_engine="glyphs" if text_engine_mode == "bank" else text_engine_mode,
        )
        options = plan.options
        writer = plan.writer
        glyph_source_obj = plan.glyph_source
        owns_glyph_source = plan.owns_glyph_source
        effective_glyph_mode = plan.glyph_mode
        for note in plan.notes:
            if note.startswith("connected text unavailable"):
                _collect_warn(note)
            elif not note.startswith("text:"):
                warnings_list.append(note)
        for msg in plan.explicit_failures:
            _collect_warn(msg)
        if style_profile.SOURCE_OWN not in plan.sources and style_profile.SOURCE_SCRAWLER not in plan.sources:
            effective_style_name = "generic"
            fallbacks.append(
                f"style '{style_name}' has no reviewed own symbols and no Scrawler glyphs here; "
                "symbols in the generic hand (with the style's measured slant and size)"
            )
        # tekst=auto: a style with a text style uses the connected text when the model is installed
        # (plan.text_engine; a missing model is already reported once in plan.notes); tekst=bank wins.
        if text_engine_mode == "model" or (text_engine_mode == "auto" and plan.text_engine == "model"):
            _enable_model_text(style_name, extra_render_kwargs, _collect_warn)
    else:
        # Resolve Scrawler glyph source when requested (or auto for a line/text style).
        if glyph_source_obj is None and (
            glyph_mode == "scrawler" or (glyph_mode == "auto" and has_text_only_style)
        ):
            from .scrawler_glyphs import ScrawlerGlyphSource

            ref_arg = chosen_scrawler_ref
            if ref_arg is None and style_name != "generic":
                ref_arg = style_name
            src = ScrawlerGlyphSource(ref=ref_arg, warn=_collect_warn)
            if src.available:
                glyph_source_obj = src
                owns_glyph_source = True
                effective_glyph_mode = "scrawler"
            else:
                reason = src.unavailable_reason or "unavailable"
                msg = (
                    f"scrawler glyph source unavailable ({reason}); falling back to generic bank "
                    "(install with './scripts/setup.sh --with-scrawler --with-model')"
                )
                _collect_warn(msg)
                effective_glyph_mode = "bank"
        elif glyph_source_obj is not None:
            effective_glyph_mode = "scrawler"

        # Handle cursive text engine option if requested.
        if text_engine_mode == "model":
            _enable_model_text(style_name, extra_render_kwargs, _collect_warn)

        if style_name != "generic":
            try:
                writer = load_style(
                    style_name,
                    seed=seed,
                    warn=_collect_warn,
                    glyph_source=glyph_source_obj,
                )
            except StyleError:
                if has_text_only_style:
                    if glyph_source_obj is None:
                        _collect_warn(
                            f"style '{style_name}' has reference lines but no symbol bank and Scrawler "
                            "is unavailable; falling back to generic handwriting "
                            "(install Scrawler with './scripts/setup.sh --with-scrawler --with-model')"
                        )
                        effective_style_name = "generic"
                        writer = None
                    else:
                        from .glyphs import GlyphWriter
                        from . import render as render_mod

                        base_bank = bank if bank is not None else render_mod.default_bank()
                        writer = GlyphWriter(base_bank, style_seed=seed, glyph_source=glyph_source_obj)
                else:
                    raise
        elif glyph_source_obj is not None:
            from .glyphs import GlyphWriter
            from . import render as render_mod

            base_bank = bank if bank is not None else render_mod.default_bank()
            writer = GlyphWriter(base_bank, style_seed=seed, glyph_source=glyph_source_obj)

    doc = parse(source_text, doc_kind)
    # Redirect any stray stdout library messages to stderr so stdio MCP stays clean.
    try:
        with contextlib.redirect_stdout(sys.stderr):
            result: RenderResult = render_document(
                doc,
                engine=engine,
                seed=seed,
                grid=use_grid,
                bank=bank,
                options=options,
                warn=_collect_warn,
                writer=writer,
                base_dir=input_file.parent if input_file is not None else None,
                **extra_render_kwargs,
            )
        if glyph_source_obj is not None and (
            not getattr(glyph_source_obj, "available", True)
            or getattr(glyph_source_obj, "runtime_failure", False)
        ):
            reason = getattr(glyph_source_obj, "unavailable_reason", None) or "runtime failure"
            _collect_warn(f"scrawler glyph source failed during render ({reason}); fell back to bank")
    finally:
        if owns_glyph_source and glyph_source_obj is not None and hasattr(glyph_source_obj, "close"):
            glyph_source_obj.close()

    if profile is not None:
        with _STYLE_JOBS_LOCK:
            job_active = (_STYLE_JOBS.get(style_name) or {}).get("status") == "generating"
        if not job_active:
            try:  # keep the glyph count in profile.json current (what stanje_stila shows)
                style_profile.refresh_glyph_status(style_name)
            except Exception:  # noqa: BLE001 - bookkeeping must never fail a render
                pass

    out_path.parent.mkdir(parents=True, exist_ok=True)
    saved_source_path: Path | None = None
    if input_file is None:
        src_ext = ".tex" if doc_kind == "latex" else ".md"
        src_candidate = out_path.with_suffix(src_ext).resolve()
        if _is_within(src_candidate, base_out_dir) and _is_within_any(src_candidate, roots):
            _check_protected_output_path(src_candidate)
            src_candidate.write_text(source_text, encoding="utf-8")
            saved_source_path = src_candidate

    if fmt == "rmdoc":
        write_rmdoc(
            out_path,
            result.pages,
            name=out_path.stem,
            grid=use_grid,
            width=options.page_width,
            height=options.page_height,
        )
    else:
        out_path.write_bytes(result.pdf)

    first_page = result.pages[0] if result.pages else Page()
    preview_png = render_page_preview_png(
        first_page,
        width=options.page_width,
        height=options.page_height,
        grid=GRID_PITCH if use_grid else None,
    )

    if engine == "model" and result.engine_name != "model":
        fallbacks.append(f"formula engine 'model' fell back to '{result.engine_name}'")
    if result.engine_fallbacks:
        fallbacks.append(
            f"{len(result.engine_fallbacks)} formula(s) fell back to mathtext"
        )
    if result.unsupported:
        fallbacks.append(
            f"{len(result.unsupported)} formula(s) written as raw source text"
        )

    # Deduplicate while preserving order.
    dedup_fallbacks = list(dict.fromkeys(fallbacks))
    strict_warnings = [issue.describe() for issue in result.strict_failures]
    all_warnings = [issue.describe() for issue in result.issues] + warnings_list
    pages_count = len(result.pages)
    strokes_count = sum(len(page.strokes) for page in result.pages)

    if strict_warnings:
        warn_summary = f"{len(strict_warnings)} strict warning(s): " + "; ".join(strict_warnings)
    elif dedup_fallbacks:
        warn_summary = f"0 strict warnings; fallback(s): " + "; ".join(dedup_fallbacks)
    elif all_warnings:
        warn_summary = f"0 strict warnings ({len(all_warnings)} note(s))"
    else:
        warn_summary = "0 warnings"

    summary = (
        f"wrote {out_path} ({pages_count} page{'s' if pages_count != 1 else ''}, "
        f"{strokes_count} strokes, style '{effective_style_name}', "
        f"engine '{result.engine_name}', glyphs '{effective_glyph_mode}', {warn_summary})"
    )
    payload: dict[str, Any] = {
        "putanja": str(out_path),
        "izvorna_datoteka": str(saved_source_path) if saved_source_path is not None else None,
        "format": fmt,
        "stil": effective_style_name,
        "formule": result.engine_name,
        "znakovi": effective_glyph_mode,
        "tekst": result.text_engine_name,
        "stranice": pages_count,
        "potezi": strokes_count,
        "strict_ok": len(strict_warnings) == 0,
        "upozorenja": strict_warnings,
        "sva_upozorenja": all_warnings,
        "rezerve": dedup_fallbacks,
        "pregled_png_bajtovi": len(preview_png),
        "sazetak": summary,
    }
    return payload, preview_png


def napisi(
    dokument: str | None = None,
    stil: str = "generic",
    postavke: Mapping[str, Any] | None = None,
    *,
    putanja: str | Path | None = None,
    izlaz: str | Path | None = None,
    layout: str | None = None,
    izgled: str | None = None,
    slant: float | None = None,
    sjeme: int | None = None,
    format: str | None = None,
    formule: str | None = None,
    znakovi: str | None = None,
    scrawler_ref: str | None = None,
    tekst: str | None = None,
    grid: bool | None = None,
    output_dir: str | Path | None = None,
    allowed_dirs: Sequence[str | Path] | None = None,
    bank: SymbolBank | None = None,
    glyph_source: Any | None = None,
) -> dict[str, Any]:
    """Render markdown or LaTeX notes to a handwritten vector PDF or ``.rmdoc``.

    Accepts either inline text (``dokument``) or an existing file path
    (``putanja``) within the allowed directories. Inline text is also saved
    alongside the output inside the MCP output directory.
    """
    payload, _ = _napisi_with_preview(
        dokument=dokument,
        stil=stil,
        postavke=postavke,
        putanja=putanja,
        izlaz=izlaz,
        layout=layout,
        izgled=izgled,
        slant=slant,
        sjeme=sjeme,
        format=format,
        formule=formule,
        znakovi=znakovi,
        scrawler_ref=scrawler_ref,
        tekst=tekst,
        grid=grid,
        output_dir=output_dir,
        allowed_dirs=allowed_dirs,
        bank=bank,
        glyph_source=glyph_source,
    )
    return payload


def popis_stilova() -> list[dict[str, Any]]:
    """Return all available handwriting styles (symbol packs, line styles, and text styles)."""
    installed = list_styles()
    text_styles = list_text_styles()
    out: list[dict[str, Any]] = []
    names: set[str] = set()
    for s in installed:
        names.add(s.name)
        out.append({
            "ime": s.name,
            "vrsta": s.kind,
            "simboli": int(s.symbols),
            "varijante": int(s.variants),
            "redci": int(s.lines),
        })
    for ts in text_styles:
        out.append({
            "ime": ts.name,
            "vrsta": "text",
            "simboli": 0,
            "varijante": 0,
            "referentni_redci": len(ts.ref_lines),
            "fine_tuned": bool(ts.checkpoint and ts.checkpoint.is_file()),
        })
    if "generic" not in names and (find_symbols_dir() is not None or prebuilt_generic_bank_path() is not None):
        out.insert(0, {
            "ime": "generic",
            "vrsta": "generic",
            "simboli": 0,
            "varijante": 0,
            "redci": 0,
            "napomena": "built from MathWriting on first use",
        })
    return out


# --------------------------------------------------------------------------
# Style import (dodaj_stil) & background Scrawler glyph status (stanje_stila)
# --------------------------------------------------------------------------


def _strokes_from_sample_list(raw_strokes: Sequence[Any]) -> list[np.ndarray]:
    strokes: list[np.ndarray] = []
    for raw in raw_strokes:
        arr = np.asarray(raw, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[1] < 2 or arr.shape[0] < 1:
            raise ValueError("each stroke must be a non-empty list of [x, y] points")
        strokes.append(arr[:, :2])
    if not strokes:
        raise ValueError("sample line must contain at least one stroke")
    return strokes


def _save_single_line_style(
    name: str,
    strokes: list[np.ndarray],
    *,
    source_name: str,
    text: str = "",
    fmt: str = "sample",
    overwrite: bool = False,
    append: bool = False,
) -> tuple[TextStyle, int]:
    from .textmodel.style_store import _update_lines_meta, read_lines_jsonl, write_lines_jsonl

    if overwrite and append:
        raise ValueError("zamijeni (overwrite) and dodaj (append) cannot be used together")
    target = style_dir(name)
    lines_path = target / "lines.jsonl"
    if (
        any((target / f).exists() for f in ("lines.jsonl", "text_style.json", "profile.json"))
        and not overwrite
        and not append
    ):
        raise StyleError(
            f"style '{name}' already exists at {target} (pass zamijeni=True to replace or dodaj=True to append)"
        )
    existing = read_lines_jsonl(lines_path, writer_id=name) if (append and lines_path.is_file()) else []
    idx = len(existing) + 1
    line = TextLine(
        strokes=strokes,
        text=text,
        id=f"{Path(source_name).stem}:p01-{idx:03d}",
        source=source_name,
        page=1,
        writer_id=name,
        extra={"format": fmt, "unit": "unknown", "index": idx}  # raw strokes carry no unit,
    )
    all_lines = existing + [line]
    write_lines_jsonl(lines_path, [line], append=bool(existing))
    _update_lines_meta(target, name, [line], len(all_lines), append=bool(existing))
    ts = save_text_style(
        name=name,
        ref_lines=all_lines[:5],
        sources=[source_name],
        overwrite=True,
    )
    return ts, len(all_lines)


def _import_single_line_file(
    resolved: Path,
    name: str,
    *,
    overwrite: bool = False,
    append: bool = False,
) -> tuple[TextStyle, int]:
    suf = resolved.suffix.lower()
    if suf == ".npy":
        arr = np.load(resolved, allow_pickle=False)
        arr = np.asarray(arr, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[1] < 3 or arr.shape[0] < 2:
            raise ValueError(
                f"expected an (N, 3) delta array in {resolved.name}, got shape {tuple(arr.shape)}"
            )
        strokes = deltas_to_strokes(arr[:, :3])
        if not strokes:
            raise ValueError(f"no strokes could be decoded from {resolved.name}")
        ts, total = _save_single_line_style(
            name,
            strokes,
            source_name=resolved.name,
            fmt="npy",
            overwrite=overwrite,
            append=append,
        )
        return ts, total

    if suf in (".json", ".jsonl"):
        raw_text = resolved.read_text(encoding="utf-8").strip()
        if not raw_text:
            raise ValueError(f"sample file {resolved.name} is empty")
        first_obj = json.loads(raw_text.splitlines()[0] if suf == ".jsonl" else raw_text)
        text = ""
        if isinstance(first_obj, dict) and "strokes" in first_obj:
            raw_strokes = first_obj["strokes"]
            text = str(first_obj.get("text", ""))
        elif isinstance(first_obj, list):
            raw_strokes = first_obj
        else:
            raise ValueError(
                f"sample file {resolved.name} must be a JSON object with 'strokes' or a list of strokes"
            )
        strokes = _strokes_from_sample_list(raw_strokes)
        return _save_single_line_style(
            name,
            strokes,
            source_name=resolved.name,
            text=text,
            fmt=suf.lstrip("."),
            overwrite=overwrite,
            append=append,
        )

    raise ValueError(f"unsupported single-line sample file format: {resolved.suffix!r}")


def _start_background_glyph_job(style_name: str, labels: Sequence[str] = _CORE_SCRAWLER_PREFETCH) -> dict[str, Any]:
    with _STYLE_JOBS_LOCK:
        existing = _STYLE_JOBS.get(style_name)
        if existing and existing.get("status") == "generating":
            return dict(existing)
        job: dict[str, Any] = {
            "status": "generating",
            "zapoceto": time.time(),
            "zavrseno": None,
            "ukupno": len(labels),
            "generirano": 0,
            "greska": None,
        }
        _STYLE_JOBS[style_name] = job

    def _worker() -> None:
        try:
            from . import style_profile
            from .scrawler_glyphs import ScrawlerGlyphSource

            if style_profile.has_profile(style_name):
                status = style_profile.prepare_glyphs(style_name, labels=labels, progress=lambda _m: None)
                if status.get("status") not in ("ready", "partial"):
                    raise RuntimeError(
                        status.get("reason") or "; ".join(status.get("missing") or []) or status.get("status")
                    )
                partial_reason = status.get("reason") if status.get("status") == "partial" else None
                with _STYLE_JOBS_LOCK:
                    _STYLE_JOBS[style_name].update({
                        "status": "partial" if partial_reason else "ready",
                        "zavrseno": time.time(),
                        "generirano": int(status.get("symbols", 0)),
                        "greska": partial_reason,
                    })
                return
            with ScrawlerGlyphSource(ref=style_name) as src:
                if not src.available or src.cache_only:
                    raise RuntimeError(src.unavailable_reason or "Scrawler glyph generation unavailable")
                src.prefetch(labels)
                stats = src.summary_stats()
            with _STYLE_JOBS_LOCK:
                _STYLE_JOBS[style_name].update({
                    "status": "ready",
                    "zavrseno": time.time(),
                    "generirano": int(stats.get("cached_labels", 0)),
                    "greska": None,
                })
        except Exception as exc:
            with _STYLE_JOBS_LOCK:
                _STYLE_JOBS[style_name].update({
                    "status": "error",
                    "zavrseno": time.time(),
                    "greska": str(exc),
                })

    t = threading.Thread(target=_worker, name=f"dc-scrawler-glyphs-{style_name}", daemon=True)
    t.start()
    return dict(job)


def _inspect_style_scrawler_cache(style_name: str) -> dict[str, Any]:
    with _STYLE_JOBS_LOCK:
        job = dict(_STYLE_JOBS[style_name]) if style_name in _STYLE_JOBS else None

    cap = _scrawler_capability()
    if job is not None and job.get("status") == "generating":
        return {
            "status": "generating",
            "predmemorirano_znakova": int(job.get("generirano", 0)),
            "posao": job,
            "poruka": "Znakovi formula se trenutno generiraju u pozadini.",
        }
    if job is not None and job.get("status") == "error":
        return {
            "status": "error",
            "predmemorirano_znakova": int(job.get("generirano", 0)),
            "posao": job,
            "poruka": f"Pozadinsko generiranje znakova nije uspjelo: {job.get('greska')}",
        }

    from . import style_profile

    if style_profile.has_profile(style_name):
        return _profile_glyph_status(style_name, job, cap)

    cached_count = 0
    if cap["dostupno"] and (style_dir(style_name) / "ref_primary.npy").is_file():
        try:
            from .scrawler_glyphs import ScrawlerGlyphSource

            src = ScrawlerGlyphSource(ref=style_name, verify_with_judge=False)
            cached_count = int(src.summary_stats().get("cached_labels", 0))
        except Exception:
            cached_count = 0

    if cached_count > 0:
        return {
            "status": "ready",
            "predmemorirano_znakova": cached_count,
            "posao": job,
            "poruka": f"U predmemoriji je spremno {cached_count} provjerenih Scrawlerovih znakova formula.",
        }
    if cap["spremno_za_generiranje"]:
        return {
            "status": "pending_on_first_use",
            "predmemorirano_znakova": 0,
            "posao": job,
            "poruka": (
                "Znakovi formula generirat će se automatski pri prvoj uporabi (znakovi='scrawler') "
                "ili u pozadini uz pripremi_znakove=True."
            ),
        }
    return {
        "status": "unavailable",
        "predmemorirano_znakova": 0,
        "posao": job,
        "poruka": (
            "Scrawler ili sudac za provjeru nisu instalirani; formule koriste generičke simbole. "
            "Za znakove formula u vlastitom rukopisu pokreni: ./scripts/setup.sh --with-scrawler --with-model"
        ),
    }


_PROFILE_STATUS_TO_MCP = {"ready": "ready", "partial": "partial"}


def _profile_glyph_status(style_name: str, job: dict[str, Any] | None, cap: dict[str, Any]) -> dict[str, Any]:
    """MCP view of the Scrawler glyph status kept in a style's ``profile.json``."""
    from . import style_profile

    try:
        profile = style_profile.load_profile(style_name) or {}
        g = style_profile.refresh_glyph_status(style_name, profile)
    except Exception as exc:  # noqa: BLE001 - status inspection never raises
        return {"status": "error", "predmemorirano_znakova": 0, "posao": job,
                "poruka": f"Stanje znakova formula nije moguće pročitati: {exc}"}
    n = int(g.get("symbols") or 0)
    status = _PROFILE_STATUS_TO_MCP.get(str(g.get("status")))
    base = {"predmemorirano_znakova": n, "posao": job, "profil": g}
    if status == "ready":
        return {**base, "status": "ready",
                "poruka": f"U predmemoriji je {n} sucem provjerenih Scrawlerovih znakova formula "
                          f"(sudac '{g.get('judge')}', odbijeno {len(g.get('rejected') or [])})."}
    if status == "partial":
        return {**base, "status": "partial",
                "poruka": f"Pripremljeno {n} znakova; ostali se generiraju pri prvoj uporabi."}
    if g.get("status") == "failed":
        return {**base, "status": "error",
                "poruka": f"Generiranje znakova formula nije uspjelo: {g.get('reason') or 'nepoznat razlog'}; "
                          "formule koriste generički rukopis."}
    if g.get("status") == "no_reference":
        return {**base, "status": "unavailable",
                "poruka": "Stil nema čist redak proze za znakove formula; formule koriste generički rukopis."}
    if cap["spremno_za_generiranje"]:
        secs = style_profile.estimate_seconds(profile, len(style_profile.CORE_FORMULA_LABELS))
        return {**base, "status": "pending_on_first_use",
                "poruka": ("Znakovi formula generirat će se automatski pri prvom pisanju ovim stilom "
                           f"(oko {secs / 60:.0f} min, jednom) ili u pozadini uz pripremi_znakove=True.")}
    missing = style_profile.missing_for_scrawler(cap)
    return {**base, "status": "unavailable", "nedostaje": missing,
            "poruka": ("Scrawler ili sudac za provjeru nisu instalirani (nedostaje: " + "; ".join(missing)
                       + "); formule koriste generičke simbole. Za znakove formula u vlastitom rukopisu "
                       "pokreni: ./scripts/setup.sh --with-scrawler --with-model")}


def dodaj_stil(
    datoteka: str | Path | None = None,
    ime: str | None = None,
    *,
    uzorak_potezi: Sequence[Any] | None = None,
    tekst_uzorka: str = "",
    stranice: str | None = None,
    zamijeni: bool = False,
    dodaj: bool = False,
    pripremi_znakove: bool = False,
    allowed_dirs: Sequence[str | Path] | None = None,
) -> dict[str, Any]:
    """Import a personal handwriting style from notes or a single sample line.

    Supports reMarkable PDF / ``.rm`` / ``.rmdoc``, InkML, and Xournal++ ``.xopp``
    (same pipeline as ``deepcursive style add``), as well as a single reference line
    in ``.npy`` / ``.json`` / ``.jsonl`` or inline ``uzorak_potezi``.
    """
    if ime is None or not str(ime).strip():
        raise ValueError("style name ('ime') is required")
    style_name = str(ime).strip()
    check_style_name(style_name)

    if datoteka is None and uzorak_potezi is None:
        raise ValueError("either 'datoteka' (path to notes/sample) or 'uzorak_potezi' must be provided")
    if datoteka is not None and uzorak_potezi is not None:
        raise ValueError("pass either 'datoteka' or 'uzorak_potezi', not both")
    if zamijeni and dodaj:
        raise ValueError("zamijeni (overwrite) and dodaj (append) cannot be used together")

    roots = (
        _default_allowed_roots()
        if allowed_dirs is None
        else _explicit_allowed_roots(allowed_dirs)
    )

    resolved_file: Path | None = None
    formats_seen: list[str] = []
    pages_count = 0

    if datoteka is not None:
        resolved_file = _validate_readable_file(datoteka, roots, label="input path")
        suf = resolved_file.suffix.lower()
        if suf in (".npy", ".json", ".jsonl"):
            text_style, total_lines = _import_single_line_file(
                resolved_file,
                style_name,
                overwrite=zamijeni,
                append=dodaj,
            )
            formats_seen = [suf.lstrip(".")]
            pages_count = 1
        else:
            rep = add_style_lines(
                [resolved_file],
                style_name,
                pages=stranice,
                overwrite=zamijeni,
                append=dodaj,
            )
            text_style = add_style_from_lines(
                rep.new_lines,
                style_name,
                max_refs=5,
                overwrite=zamijeni,
                append=dodaj,
            )
            total_lines = rep.total_lines
            formats_seen = list(rep.formats)
            pages_count = rep.pages
    else:
        assert uzorak_potezi is not None
        strokes = _strokes_from_sample_list(uzorak_potezi)
        text_style, total_lines = _save_single_line_style(
            style_name,
            strokes,
            source_name="uzorak_potezi",
            text=tekst_uzorka,
            fmt="strokes",
            overwrite=zamijeni,
            append=dodaj,
        )
        formats_seen = ["strokes"]
        pages_count = 1

    from . import style_profile

    profile, profile_err = style_profile.finish_style(style_name, prepare=False)
    cap = _scrawler_capability()
    has_glyph_ref = not profile or style_profile.glyph_reference_path(style_name, profile) is not None
    if pripremi_znakove and cap["spremno_za_generiranje"] and has_glyph_ref:
        job = _start_background_glyph_job(style_name)
        glyph_status: dict[str, Any] = {
            "status": "generating",
            "predmemorirano_znakova": int(job.get("generirano", 0)),
            "posao": job,
            "poruka": "Generiranje znakova formula pokrenuto je u pozadini; provjeri napredak alatom stanje_stila.",
        }
    else:
        glyph_status = _inspect_style_scrawler_cache(style_name)

    target = style_dir(style_name)
    diacritics_counts = {k: len(v) for k, v in text_style.diacritic_marks.items()}
    summary = (
        f"Dodan stil '{style_name}' ({total_lines} redaka, {len(text_style.ref_lines)} referentnih redaka; "
        f"znakovi formula: {glyph_status['status']})."
    )
    if pripremi_znakove and cap["spremno_za_generiranje"] and not has_glyph_ref:
        summary += " Znakovi formula nisu pripremljeni: stil nema čist redak proze za referencu."
    if pripremi_znakove and not cap["spremno_za_generiranje"]:
        summary += " Znakovi formula nisu pripremljeni: " + "; ".join(style_profile.missing_for_scrawler(cap)) + "."
    return {
        "profil": profile,
        "profil_greska": profile_err,
        "opis": style_profile.describe(profile, cap) if profile else [],
        "ok": True,
        "podrzano": True,
        "ime": style_name,
        "putanja_stila": str(target),
        "izvor": str(resolved_file) if resolved_file is not None else "uzorak_potezi",
        "formati": formats_seen,
        "stranice": pages_count,
        "redci": total_lines,
        "referentni_redci": len(text_style.ref_lines),
        "dijakritici": diacritics_counts,
        "scrawler_dostupan": cap["dostupno"],
        "znakovi_formula": glyph_status,
        "sazetak": summary,
    }


def stanje_stila(ime: str) -> dict[str, Any]:
    """Inspect a handwriting style's symbol bank, reference lines, text style, and Scrawler glyph status."""
    style_name = str(ime or "").strip()
    if not style_name:
        raise ValueError("style name ('ime') is required")
    if style_name != "generic":
        check_style_name(style_name)

    target = style_dir(style_name)
    bank_path = target / "bank.npz"
    lines_path = target / "lines.jsonl"
    text_meta_path = target / "text_style.json"

    has_bank = bank_path.is_file()
    symbols_count = 0
    variants_count = 0
    if has_bank:
        try:
            meta = json.loads((target / "meta.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            meta = {}
        symbols_count = int(meta.get("symbols") or 0)
        variants_count = int(meta.get("variants") or 0)
        if not symbols_count or not variants_count:
            try:
                b = SymbolBank.load(bank_path)
                symbols_count, variants_count = len(b.labels()), len(b)
            except (OSError, ValueError, KeyError):
                pass

    lines_count = 0
    if lines_path.is_file():
        try:
            lines_count = sum(1 for ln in lines_path.read_text(encoding="utf-8").splitlines() if ln.strip())
        except OSError:
            lines_count = 0

    text_info: dict[str, Any] = {
        "postoji": False,
        "referentni_redci": 0,
        "fine_tuned": False,
        "dijakritici": {},
    }
    if text_meta_path.is_file():
        try:
            ts = load_text_style(style_name)
            text_info = {
                "postoji": True,
                "referentni_redci": len(ts.ref_lines),
                "fine_tuned": bool(ts.checkpoint and ts.checkpoint.is_file()),
                "dijakritici": {k: len(v) for k, v in ts.diacritic_marks.items()},
            }
        except (TextStyleError, OSError, ValueError) as exc:
            text_info["greska"] = str(exc)

    if style_name == "generic":
        exists = has_bank or find_symbols_dir() is not None or prebuilt_generic_bank_path() is not None
        glyph_status: dict[str, Any] = {
            "status": "ready" if exists else "unavailable",
            "predmemorirano_znakova": symbols_count,
            "poruka": "Generički rukopis iz MathWriting banke simbola."
            if exists
            else "Generički simboli nisu instalirani; pokreni ./scripts/setup.sh.",
        }
    else:
        exists = has_bank or lines_path.is_file() or text_meta_path.is_file()
        glyph_status = (
            _inspect_style_scrawler_cache(style_name)
            if exists
            else {
                "status": "not_found",
                "predmemorirano_znakova": 0,
                "poruka": f"Stil '{style_name}' ne postoji. Dodaj ga alatom dodaj_stil.",
            }
        )

    from . import style_profile

    profile = None
    if style_name != "generic" and style_profile.has_profile(style_name):
        try:
            profile = style_profile.load_profile(style_name)
        except style_profile.ProfileError as exc:
            profile = {"greska": str(exc)}
    return {
        "profil": profile,
        "opis": style_profile.describe(profile) if profile and "greska" not in profile else [],
        "ime": style_name,
        "postoji": exists,
        "putanja": str(target),
        "banka_simbola": {
            "postoji": has_bank,
            "simboli": symbols_count,
            "varijante": variants_count,
        },
        "redci": lines_count,
        "stil_teksta": text_info,
        "znakovi_formula": glyph_status,
        "sazetak": (
            f"Stil '{style_name}': banka={symbols_count} simbola, redci={lines_count}, "
            f"referentni={text_info['referentni_redci']}, znakovi formula={glyph_status['status']}."
            if exists
            else f"Stil '{style_name}' nije pronađen."
        ),
    }


def stanje() -> dict[str, Any]:
    """Report DeepCursive installation status, optional components, available styles, and setup hints."""
    from .eval.judges import default_eval_python, eval_env_available

    d_dir = data_dir().resolve()
    prebuilt_bank = prebuilt_generic_bank_path()
    mw_syms = find_symbols_dir()
    if prebuilt_bank is not None:
        generic_info = {
            "dostupno": True,
            "izvor": "prebuilt_bank",
            "putanja": str(prebuilt_bank),
        }
    elif mw_syms is not None:
        generic_info = {
            "dostupno": True,
            "izvor": "mathwriting",
            "putanja": str(mw_syms),
        }
    else:
        generic_info = {
            "dostupno": False,
            "izvor": "missing",
            "putanja": None,
        }

    formula_info = _formula_model_capability()
    judge_ok = eval_env_available()
    judge_info = {
        "dostupno": judge_ok,
        "putanja": str(default_eval_python()) if judge_ok else None,
        "sto_dobivas": (
            "TexTeller prepoznavač formula u .venv-eval za provjeru neuronskog modela formula "
            "i Scrawlerovih znakova."
        ),
        "naredba": "./scripts/setup.sh --with-model",
    }
    scrawler_info = _scrawler_capability()
    rmscene_ok = _pkg_installed("rmscene")
    mcp_ok = _pkg_installed("mcp")
    cursive_ready = _render_supports_text_engine() and scrawler_info["dostupno"]

    styles = popis_stilova()
    missing: list[dict[str, str]] = []
    if not generic_info["dostupno"]:
        missing.append({
            "komponenta": "genericki_simboli",
            "sto_dobivas": "Osnovni generički rukopis za pisanje bez vlastitog stila.",
            "naredba": "./scripts/setup.sh",
        })
    if not formula_info["dostupno"] or not judge_info["dostupno"]:
        missing.append({
            "komponenta": "model_formula_i_sudac",
            "sto_dobivas": formula_info["sto_dobivas"],
            "naredba": "./scripts/setup.sh --with-model",
        })
    if not scrawler_info["spremno_za_generiranje"]:
        missing.append({
            "komponenta": "scrawler",
            "sto_dobivas": scrawler_info["sto_dobivas"],
            "naredba": "./scripts/setup.sh --with-scrawler --with-model",
        })
    if not rmscene_ok:
        missing.append({
            "komponenta": "remarkable",
            "sto_dobivas": "Izvoz u uređive reMarkable .rmdoc bilježnice (format='rmdoc').",
            "naredba": "./scripts/setup.sh --with-remarkable",
        })

    ready_parts = ["osnovni renderer (mathtext)"]
    if generic_info["dostupno"]:
        ready_parts.append("generički rukopis")
    if formula_info["dostupno"]:
        ready_parts.append("model formula")
    if judge_info["dostupno"]:
        ready_parts.append("sudac TexTeller")
    if scrawler_info["dostupno"]:
        ready_parts.append("Scrawler")
    if rmscene_ok:
        ready_parts.append("reMarkable .rmdoc")

    summary = (
        f"DeepCursive {__version__}: spremno [{', '.join(ready_parts)}]; "
        f"stilova={len(styles)}"
        + (
            f"; nedostaju opcijski dodaci: {', '.join(m['komponenta'] for m in missing)}"
            if missing
            else "; sve opcijske komponente instalirane"
        )
        + "."
    )

    return {
        "inacica": __version__,
        "verzija": __version__,
        "python": platform.python_version(),
        "repo": str(REPO_ROOT.resolve()),
        "podaci_mapa": str(d_dir),
        "genericki_simboli": generic_info,
        "komponente": {
            "mcp": {"instalirano": mcp_ok},
            "remarkable": {
                "instalirano": rmscene_ok,
                "sto_dobivas": "Izvoz u reMarkable .rmdoc format.",
                "naredba": "./scripts/setup.sh --with-remarkable",
            },
            "torch": {"instalirano": _pkg_installed("torch")},
            "model_formula": formula_info,
            "sudac": judge_info,
            "scrawler": scrawler_info,
            "vezani_tekst": {
                "dostupno": cursive_ready,
                "napomena": (
                    "Dostupno."
                    if cursive_ready
                    else "Vezani tekst (tekst='model') još nije spojen u ovu inačicu; tekst se piše slovo po slovo."
                ),
            },
        },
        "stilovi": styles,
        "nedostaje": missing,
        "sazetak": summary,
    }


# --------------------------------------------------------------------------
# Thin MCP stdio server wrapper
# --------------------------------------------------------------------------


def create_mcp_server(
    *,
    output_dir: str | Path | None = None,
    allowed_dirs: Sequence[str | Path] | None = None,
) -> Any:
    """Create and configure the local DeepCursive MCP server instance."""
    server_cls = require_mcp()
    roots, base_out = _resolve_sandbox(output_dir, allowed_dirs)
    is_real_mcp = _is_real_mcp_server_class(server_cls)

    mcp = server_cls("deepcursive")

    @mcp.tool(name="napisi")
    def _napisi_tool(
        dokument: str | None = None,
        stil: str = "generic",
        postavke: dict[str, Any] | None = None,
        putanja: str | None = None,
        izlaz: str | None = None,
        layout: str | None = None,
        izgled: str | None = None,
        slant: float | None = None,
        sjeme: int | None = None,
        format: str | None = None,
        formule: str | None = None,
        znakovi: str | None = None,
        scrawler_ref: str | None = None,
        tekst: str | None = None,
        grid: bool | None = None,
    ) -> Any:
        """Render Markdown or LaTeX notes into a handwritten vector PDF or reMarkable .rmdoc and return a PNG preview of page 1. Pass inline text in 'dokument' OR an existing file path in 'putanja'. Options: stil (e.g. 'generic', 'zebornito', or a style from popis_stilova), izgled/layout ('airy'|'compact'), sjeme/seed, format ('pdf'|'rmdoc'), formule ('mathtext'|'model'), znakovi ('bank'|'scrawler'), grid, slant, izlaz.
        Pretvori Markdown ili LaTeX bilješke (izravno tekst u 'dokument' ili putanju u 'putanja') u rukopisni PDF ili .rmdoc, vrati putanju, broj stranica, upozorenja i sliku prve stranice."""
        if not is_real_mcp:
            return napisi(
                dokument=dokument,
                stil=stil,
                postavke=postavke,
                putanja=putanja,
                izlaz=izlaz,
                layout=layout,
                izgled=izgled,
                slant=slant,
                sjeme=sjeme,
                format=format,
                formule=formule,
                znakovi=znakovi,
                scrawler_ref=scrawler_ref,
                tekst=tekst,
                grid=grid,
                output_dir=base_out,
                allowed_dirs=roots,
            )
        try:
            payload, preview_png = _napisi_with_preview(
                dokument=dokument,
                stil=stil,
                postavke=postavke,
                putanja=putanja,
                izlaz=izlaz,
                layout=layout,
                izgled=izgled,
                slant=slant,
                sjeme=sjeme,
                format=format,
                formule=formule,
                znakovi=znakovi,
                scrawler_ref=scrawler_ref,
                tekst=tekst,
                grid=grid,
                output_dir=base_out,
                allowed_dirs=roots,
            )
            return _make_mcp_result(payload, image_png=preview_png, is_error=False)
        except Exception as exc:
            return _make_mcp_result(_format_mcp_error(exc), is_error=True)

    @mcp.tool(name="popis_stilova")
    def _popis_stilova_tool() -> Any:
        """List all installed handwriting styles (generic, personal symbol packs, line/text styles).
        Ispiši sve dostupne stilove rukopisa (generički, osobni paketi, stilovi teksta i redaka)."""
        if not is_real_mcp:
            return popis_stilova()
        try:
            return _make_mcp_result(popis_stilova(), is_error=False)
        except Exception as exc:
            return _make_mcp_result(_format_mcp_error(exc), is_error=True)

    @mcp.tool(name="dodaj_stil")
    def _dodaj_stil_tool(
        datoteka: str | None = None,
        ime: str | None = None,
        uzorak_potezi: list[list[list[float]]] | None = None,
        tekst_uzorka: str = "",
        stranice: str | None = None,
        zamijeni: bool = False,
        dodaj: bool = False,
        pripremi_znakove: bool = False,
    ) -> Any:
        """Add a personal handwriting style from notes (reMarkable PDF/.rm/.rmdoc, InkML, Xournal++ .xopp) or a single sample line (.npy/.json or 'uzorak_potezi'). Saves the text style immediately; formula glyphs (Scrawler) generate on first use or in the background when pripremi_znakove=True (track with 'stanje_stila').
        Dodaj vlastiti stil rukopisa iz datoteke bilješki ili jednog retka uzorka pod zadanim imenom (bez kosih crta)."""
        if not is_real_mcp:
            return dodaj_stil(
                datoteka=datoteka,
                ime=ime,
                uzorak_potezi=uzorak_potezi,
                tekst_uzorka=tekst_uzorka,
                stranice=stranice,
                zamijeni=zamijeni,
                dodaj=dodaj,
                pripremi_znakove=pripremi_znakove,
                allowed_dirs=roots,
            )
        try:
            res = dodaj_stil(
                datoteka=datoteka,
                ime=ime,
                uzorak_potezi=uzorak_potezi,
                tekst_uzorka=tekst_uzorka,
                stranice=stranice,
                zamijeni=zamijeni,
                dodaj=dodaj,
                pripremi_znakove=pripremi_znakove,
                allowed_dirs=roots,
            )
            return _make_mcp_result(res, is_error=False)
        except Exception as exc:
            return _make_mcp_result(_format_mcp_error(exc), is_error=True)

    @mcp.tool(name="stanje_stila")
    def _stanje_stila_tool(ime: str) -> Any:
        """Inspect a handwriting style's symbol bank, reference lines, text style, and Scrawler formula glyph generation/cache status.
        Provjeri stanje stila rukopisa (banka simbola, referentni redci, status znakova formula)."""
        if not is_real_mcp:
            return stanje_stila(ime)
        try:
            return _make_mcp_result(stanje_stila(ime), is_error=False)
        except Exception as exc:
            return _make_mcp_result(_format_mcp_error(exc), is_error=True)

    @mcp.tool(name="stanje")
    def _stanje_tool() -> Any:
        """Report DeepCursive version, installed optional components (formula model, TexTeller judge, Scrawler, rmscene), available styles, and setup commands for missing features.
        Prikaži stanje instalacije DeepCursivea (model formula, sudac, Scrawler), dostupne stilove i naredbe kojima se dodaju nedostajuće mogućnosti."""
        if not is_real_mcp:
            return stanje()
        try:
            return _make_mcp_result(stanje(), is_error=False)
        except Exception as exc:
            return _make_mcp_result(_format_mcp_error(exc), is_error=True)

    return mcp


def add_cli_command(sub: Any) -> None:
    """Register the ``deepcursive mcp`` subcommand on an argparse subparsers object."""
    p = sub.add_parser("mcp", help="run the local MCP server over stdio")
    p.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="directory where 'napisi' writes output files (default: outputs/mcp/)",
    )
    p.add_argument(
        "--allow-dir",
        action="append",
        type=Path,
        default=None,
        dest="allowed_dirs",
        help="additional directory allowed for reading input files or writing outputs",
    )


def run_cli_mcp(args: argparse.Namespace) -> int:
    """Entry point for ``deepcursive mcp``."""
    try:
        output_dir = getattr(args, "output_dir", None)
        cli_allowed = getattr(args, "allowed_dirs", None)
        if cli_allowed:
            extra_roots: list[str | Path] = list(cli_allowed)
            if output_dir is not None:
                _resolve_dir_entry(output_dir, "output directory")
                extra_roots.append(output_dir)
            effective_allowed: Sequence[str | Path] | None = _default_allowed_roots(extra_roots)
        else:
            effective_allowed = None
        server = create_mcp_server(
            output_dir=output_dir,
            allowed_dirs=effective_allowed,
        )
    except (McpUnavailable, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    server.run(transport="stdio")
    return 0


__all__ = [
    "DEFAULT_OUTPUT_SUBDIR",
    "McpUnavailable",
    "add_cli_command",
    "create_mcp_server",
    "dodaj_stil",
    "napisi",
    "popis_stilova",
    "render_page_preview_png",
    "require_mcp",
    "run_cli_mcp",
    "stanje",
    "stanje_stila",
]
