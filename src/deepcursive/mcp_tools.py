"""Local MCP tools and thin stdio server wrapper around the DeepCursive renderer.

The core functions (:func:`napisi`, :func:`popis_stilova`, :func:`dodaj_stil`)
are pure Python callables that do not depend on the optional ``mcp`` package,
so they can be imported and tested in any environment. :func:`create_mcp_server`
and :func:`run_mcp_server` lazily import ``mcp`` and expose these functions over
stdio without any network access.
"""

from __future__ import annotations

import argparse
import contextlib
import re
import sys
import unicodedata
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .layout import DEFAULT_LAYOUT, LAYOUT_PRESETS, LayoutOptions, layout_preset
from .paths import REPO_ROOT, data_dir
from .render import RenderResult, kind_of, parse, render_document
from .rm import write_rmdoc
from .styles import list_styles, load_style
from .symbols import SymbolBank, find_symbols_dir
from .textmodel import list_text_styles

DEFAULT_OUTPUT_SUBDIR = Path("outputs") / "mcp"
SUPPORTED_FORMATS = ("pdf", "rmdoc")
SUPPORTED_LAYOUTS = tuple(sorted(LAYOUT_PRESETS))
ALLOWED_SETTING_KEYS = frozenset({
    "layout",
    "slant",
    "seed",
    "grid",
    "format",
    "engine",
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
            "Install it in a dedicated environment with: pip install -e '.[mcp]'"
        ) from exc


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
) -> tuple[LayoutOptions, int, bool, str, str, str | Path | None, str | None]:
    if postavke is None:
        cfg: dict[str, Any] = {}
    elif isinstance(postavke, Mapping):
        cfg = dict(postavke)
    else:
        raise ValueError(f"postavke must be a mapping/dict, got {type(postavke).__name__}")

    unknown = sorted(set(cfg) - ALLOWED_SETTING_KEYS)
    if unknown:
        raise ValueError(f"unknown setting(s) in postavke: {', '.join(unknown)}")

    layout_name = explicit_layout if explicit_layout is not None else cfg.get("layout")
    slant = explicit_slant if explicit_slant is not None else cfg.get("slant")
    options = _build_layout_options(layout_name, slant)

    raw_seed = cfg.get("seed", 0)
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

    raw_grid = cfg.get("grid", False)
    if not isinstance(raw_grid, bool):
        raise ValueError(f"grid must be a boolean, got {raw_grid!r}")
    grid = raw_grid

    izlaz = explicit_izlaz if explicit_izlaz is not None else (cfg.get("izlaz") or cfg.get("output"))

    raw_fmt = cfg.get("format")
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

    engine = str(cfg.get("engine") or "mathtext").strip()
    if engine not in ("mathtext", "model"):
        raise ValueError(f"unknown engine {engine!r}; expected 'mathtext' or 'model'")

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

    return options, seed, grid, fmt, engine, izlaz, input_kind


def _detect_kind(source: str) -> str:
    return "latex" if _LATEX_HINT_RE.search(source) else "markdown"


# --------------------------------------------------------------------------
# Public MCP tool functions
# --------------------------------------------------------------------------


def napisi(
    dokument: str | None = None,
    stil: str = "generic",
    postavke: Mapping[str, Any] | None = None,
    *,
    putanja: str | Path | None = None,
    izlaz: str | Path | None = None,
    layout: str | None = None,
    slant: float | None = None,
    output_dir: str | Path | None = None,
    allowed_dirs: Sequence[str | Path] | None = None,
    bank: SymbolBank | None = None,
) -> dict[str, Any]:
    """Render markdown or LaTeX notes to a handwritten vector PDF or ``.rmdoc``.

    Parameters
    ----------
    dokument:
        Markdown or LaTeX source text (never interpreted as a file path).
    stil:
        Style pack name (default ``"generic"``).
    postavke:
        Optional dictionary with ``layout`` (``"airy"`` | ``"compact"``),
        ``slant`` (degrees in ``[-30, 30]``), ``seed`` (int >= 0), ``grid``
        (bool), ``format`` (``"pdf"`` | ``"rmdoc"``), and optional ``output`` /
        ``izlaz`` filename.
    putanja:
        Path to an existing input ``.md`` / ``.tex`` file inside the allowed
        directories.
    izlaz:
        Optional output filename or relative path inside the output directory.
    layout:
        Optional layout preset override (``"airy"`` or ``"compact"``; default ``"airy"``).
    slant:
        Optional handwriting lean override in degrees (``-30`` to ``30``).
    output_dir:
        Allowed target directory for written files (defaults to ``outputs/mcp/``).
    allowed_dirs:
        Explicit list of allowed root directories for path sandboxing.
    bank:
        Optional :class:`SymbolBank` override (for unit tests without dataset).
    """
    if dokument is None and putanja is None:
        raise ValueError("either 'dokument' (text) or 'putanja' (file path) must be provided")
    if dokument is not None and putanja is not None:
        raise ValueError("pass either 'dokument' or 'putanja', not both")

    roots, base_out_dir = _resolve_sandbox(output_dir, allowed_dirs)
    options, seed, grid, fmt, engine, chosen_izlaz, explicit_kind = _parse_settings(
        postavke,
        izlaz,
        explicit_layout=layout,
        explicit_slant=slant,
    )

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

    def _collect_warn(msg: str) -> None:
        warnings_list.append(str(msg))

    style_name = (stil or "generic").strip()
    writer = None
    if style_name != "generic":
        writer = load_style(style_name, seed=seed, warn=_collect_warn)

    doc = parse(source_text, doc_kind)
    # Redirect any stray stdout library messages to stderr so stdio MCP stays clean.
    with contextlib.redirect_stdout(sys.stderr):
        result: RenderResult = render_document(
            doc,
            engine=engine,
            seed=seed,
            grid=grid,
            bank=bank,
            options=options,
            warn=_collect_warn,
            writer=writer,
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    if fmt == "rmdoc":
        write_rmdoc(
            out_path,
            result.pages,
            name=out_path.stem,
            grid=grid,
            width=options.page_width,
            height=options.page_height,
        )
    else:
        out_path.write_bytes(result.pdf)

    strict_warnings = [issue.describe() for issue in result.strict_failures]
    all_warnings = [issue.describe() for issue in result.issues] + warnings_list
    pages_count = len(result.pages)
    strokes_count = sum(len(page.strokes) for page in result.pages)

    if strict_warnings:
        warn_summary = f"{len(strict_warnings)} strict warning(s): " + "; ".join(strict_warnings)
    elif all_warnings:
        warn_summary = f"0 strict warnings ({len(all_warnings)} note(s))"
    else:
        warn_summary = "0 warnings"

    summary = (
        f"wrote {out_path} ({pages_count} page{'s' if pages_count != 1 else ''}, "
        f"{strokes_count} strokes, style '{style_name}', {warn_summary})"
    )
    return {
        "putanja": str(out_path),
        "format": fmt,
        "stil": style_name,
        "stranice": pages_count,
        "potezi": strokes_count,
        "strict_ok": len(strict_warnings) == 0,
        "upozorenja": strict_warnings,
        "sva_upozorenja": all_warnings,
        "sazetak": summary,
    }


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
    if "generic" not in names and find_symbols_dir() is not None:
        out.insert(0, {
            "ime": "generic",
            "vrsta": "generic",
            "simboli": 0,
            "varijante": 0,
            "redci": 0,
            "napomena": "built from MathWriting on first use",
        })
    return out


def dodaj_stil(
    datoteka: str | Path | None = None,
    ime: str | None = None,
) -> dict[str, Any]:
    """Stub for importing a new handwriting style (not yet supported on this branch)."""
    return {
        "podrzano": False,
        "status": "not_supported",
        "datoteka": str(datoteka) if datoteka is not None else None,
        "ime": ime,
        "poruka": "dodaj_stil nije još podržano (dolazi s drugom granom).",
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

    mcp = server_cls("deepcursive")

    @mcp.tool(name="napisi")
    def _napisi_tool(
        dokument: str | None = None,
        stil: str = "generic",
        postavke: dict[str, Any] | None = None,
        putanja: str | None = None,
        izlaz: str | None = None,
        layout: str | None = None,
        slant: float | None = None,
    ) -> dict[str, Any]:
        """Render markdown or LaTeX notes (text in 'dokument' or file path in 'putanja') as a handwritten PDF or .rmdoc."""
        return napisi(
            dokument=dokument,
            stil=stil,
            postavke=postavke,
            putanja=putanja,
            izlaz=izlaz,
            layout=layout,
            slant=slant,
            output_dir=base_out,
            allowed_dirs=roots,
        )

    @mcp.tool(name="popis_stilova")
    def _popis_stilova_tool() -> list[dict[str, Any]]:
        """List installed handwriting style packs with symbol and variant counts."""
        return popis_stilova()

    @mcp.tool(name="dodaj_stil")
    def _dodaj_stil_tool(
        datoteka: str | None = None,
        ime: str | None = None,
    ) -> dict[str, Any]:
        """Stub for adding a personal style from handwriting notes (not yet supported)."""
        return dodaj_stil(datoteka=datoteka, ime=ime)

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
    "require_mcp",
    "run_cli_mcp",
]
