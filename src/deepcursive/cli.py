"""Command line: ``render INPUT -o OUT.pdf`` or ``deepcursive render ...``."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import cli_style, mcp_config, mcp_tools, models_download
from .textmodel import learn as cli_learn
from .engines.registry import ENGINE_NAMES
from .layout import DEFAULT_LAYOUT, LAYOUT_PRESETS, layout_preset


def _seed(value: str) -> int:
    try:
        seed = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"seed must be an integer, got {value!r}") from None
    if seed < 0:
        raise argparse.ArgumentTypeError(f"seed must be 0 or greater, got {seed}")
    return seed


def _slant(value: str) -> float:
    try:
        slant = float(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"slant must be a number of degrees, got {value!r}") from None
    if not -30.0 <= slant <= 30.0:
        raise argparse.ArgumentTypeError(f"slant must be between -30 and 30 degrees, got {slant:g}")
    return slant


def _samples(value: str) -> int:
    try:
        n = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"samples must be an integer, got {value!r}") from None
    if n < 1:
        raise argparse.ArgumentTypeError(f"samples must be 1 or greater, got {n}")
    return n


def _add_render_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("input", type=Path, help="input notes (.md or .tex)")
    parser.add_argument("-o", "--output", type=Path,
                        help="output file (.pdf or .rmdoc; default: INPUT with .pdf)")
    parser.add_argument("--rmdoc", type=Path,
                        help="also write an editable reMarkable .rmdoc archive")
    parser.add_argument("--engine", choices=ENGINE_NAMES, default="mathtext",
                        help="formula engine (default: mathtext; 'model' falls back to mathtext)")
    parser.add_argument("--samples", type=_samples, default=8, metavar="N",
                        help="candidate samples per formula for '--engine model' (default: 8)")
    parser.add_argument("--verify", choices=("on", "off"), default="on",
                        help="verify '--engine model' formulas with a recognizer (default: on)")
    parser.add_argument("--device", default=None,
                        help="torch device for '--engine model' (default: cpu, or $DEEPCURSIVE_FORMULA_DEVICE)")
    parser.add_argument("--split-long", choices=("on", "off"), default="off",
                        help="split failed/long formulas at top-level operators for '--engine model' (default: off)")
    parser.add_argument("--seed", type=_seed, default=0,
                        help="seed of the hand and of all imperfections (same seed = same PDF)")
    parser.add_argument("--grid", action="store_true", help="draw the squared-paper grid faintly")
    parser.add_argument("--layout", choices=sorted(LAYOUT_PRESETS), default=DEFAULT_LAYOUT,
                        help="look of the page (default: %(default)s; 'compact' is the original "
                             "dense, upright print)")
    parser.add_argument("--slant", type=_slant, default=None, metavar="DEGREES",
                        help="lean of the handwriting to the right in degrees, 0 = upright "
                             "(default: the layout's, airy 8.5, compact 0)")
    parser.add_argument("--style", default="generic",
                        help="style pack (default: generic; see 'deepcursive styles'); symbols "
                             "the pack lacks come from the generic hand")
    parser.add_argument("--glyph-source", choices=("bank", "scrawler"), default="bank",
                        help="source for symbols missing from the style (default: bank; 'scrawler' "
                             "generates missing symbols with Scrawler's diffusion glyph model)")
    parser.add_argument("--scrawler-ref", default=None,
                        help="writer reference (.npy or saved text style name) for --glyph-source "
                             "scrawler (default: --style when personal, else Scrawler's default)")
    parser.add_argument("--text-engine", choices=("glyphs", "model"), default="glyphs",
                        help="text engine (default: glyphs; 'model' writes cursive prose via Scrawler)")
    parser.add_argument("--text-style", default=None, metavar="NAME",
                        help="text style for --text-engine model (default: same as --style if it has one)")
    parser.add_argument("--text-device", choices=("cpu", "mps", "auto"), default="auto",
                        help="torch device for --text-engine model (default: auto; uses MPS when available, else CPU)")
    parser.add_argument("--second-reader", choices=("off", "auto", "vision", "qwen"), default="auto",
                        help="independent second reader for --text-engine model (default: auto; Apple Vision on macOS "
                             "+ Qwen3-VL for Croatian diacritics when installed)")
    parser.add_argument("-v", "--verbose", action="store_true",
                        help="report pages, glyph coverage, symbol sources and fallbacks on stderr")
    parser.add_argument("--strict", action="store_true",
                        help="exit with code 3 if any content was lost, unknown, written as source text "
                             "or scaled below the readable minimum")


def _run_render(args: argparse.Namespace) -> int:
    from .render import kind_of, render_file, report
    from .rm import RmSceneUnavailable, require_rmscene, write_cli_rmdoc
    from .symbols import SymbolBankUnavailable

    try:
        kind_of(args.input)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if not args.input.is_file():
        print(f"error: {args.input} does not exist", file=sys.stderr)
        return 2
    output = args.output or args.input.with_suffix(".pdf")
    rmdoc = getattr(args, "rmdoc", None)
    if rmdoc is not None and output.suffix.lower() != ".rmdoc" and output.resolve() == rmdoc.resolve():
        print(f"error: --rmdoc path {rmdoc} must differ from output path {output}", file=sys.stderr)
        return 2
    # Must run before the first ``import torch`` in this process when --text-engine model targets MPS.
    if getattr(args, "text_engine", "glyphs") == "model":
        text_dev_early = getattr(args, "text_device", "auto")
        if text_dev_early != "cpu":
            from .textmodel.backend import enable_mps_fallback_for_process

            enable_mps_fallback_for_process(text_dev_early)
    glyph_source_name = getattr(args, "glyph_source", "bank")
    glyph_source_obj = None
    glyph_source_unavailable_reason: str | None = None
    if glyph_source_name == "scrawler":
        from .scrawler_glyphs import ScrawlerGlyphSource

        scrawler_ref = getattr(args, "scrawler_ref", None)
        if scrawler_ref is None and args.style != "generic":
            scrawler_ref = args.style
        src = ScrawlerGlyphSource(
            ref=scrawler_ref,
            warn=lambda msg: print(f"warning: {msg}", file=sys.stderr),
        )
        if src.available:
            glyph_source_obj = src
        else:
            glyph_source_unavailable_reason = src.unavailable_reason or "unavailable"
            if hasattr(src, "_warn_unavailable_once"):
                src._warn_unavailable_once()
            else:
                print(
                    f"warning: scrawler glyph source unavailable ({glyph_source_unavailable_reason}); "
                    "falling back to bank",
                    file=sys.stderr,
                )

    writer = None
    text_engine = getattr(args, "text_engine", "glyphs")
    if args.style != "generic":
        from .styles import StyleError, load_style

        try:
            writer = load_style(args.style, seed=args.seed,
                                warn=lambda msg: print(f"warning: {msg}", file=sys.stderr),
                                glyph_source=glyph_source_obj,
                                allow_text_only=(text_engine == "model"))
        except StyleError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
    try:
        if rmdoc is not None:
            require_rmscene()
        if writer is None and (glyph_source_obj is not None or (args.verbose and glyph_source_name == "scrawler")):
            from . import render as render_mod
            from .glyphs import GlyphWriter

            writer = GlyphWriter(render_mod.default_bank(), style_seed=args.seed, glyph_source=glyph_source_obj)
        layout_name = getattr(args, "layout", DEFAULT_LAYOUT)
        slant = getattr(args, "slant", None)
        if slant is None and writer is not None and layout_name == DEFAULT_LAYOUT:
            slant = getattr(writer, "default_slant", None)
        options = layout_preset(layout_name, slant=slant)
        text_kwargs = {}
        text_engine = getattr(args, "text_engine", "glyphs")
        if text_engine != "glyphs":
            text_kwargs["text_engine"] = text_engine
            text_style = getattr(args, "text_style", None)
            if text_style is None and args.style != "generic":
                text_style = args.style
            text_kwargs["text_style"] = text_style
            text_device = getattr(args, "text_device", "auto")
            text_kwargs["text_device"] = text_device
            text_kwargs["text_second_reader"] = getattr(args, "second_reader", "auto")
        result = render_file(args.input, output, engine=args.engine, seed=args.seed, grid=args.grid,
                             writer=writer, options=options,
                             samples=getattr(args, "samples", 8),
                             verify=getattr(args, "verify", "on"),
                             device=getattr(args, "device", None),
                             split_long=getattr(args, "split_long", "off"),
                             **text_kwargs)
        if glyph_source_obj is not None and (
            not getattr(glyph_source_obj, "available", True)
            or getattr(glyph_source_obj, "runtime_failure", False)
        ):
            glyph_source_unavailable_reason = (
                getattr(glyph_source_obj, "unavailable_reason", None)
                or "scrawler glyph source failed during render"
            )
            if hasattr(glyph_source_obj, "_warn_unavailable_once"):
                glyph_source_obj._warn_unavailable_once()
        extra_rmdoc = write_cli_rmdoc(result, output, rmdoc, grid=args.grid)
    except (SymbolBankUnavailable, RmSceneUnavailable) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        from .textmodel.engine import SecondReaderUnavailableError
        from .textmodel.style_store import TextStyleError

        if isinstance(exc, (TextStyleError, SecondReaderUnavailableError)):
            print(f"error: {exc}", file=sys.stderr)
            return 2
        raise
    finally:
        if glyph_source_obj is not None and hasattr(glyph_source_obj, "close"):
            glyph_source_obj.close()
    if args.verbose:
        report(result)
        if writer is not None:
            from .styles import origin_report

            orig_rep = origin_report(writer, result.coverage)
            if glyph_source_name == "scrawler" and "from 'scrawler'" not in orig_rep:
                orig_rep += "\n  from 'scrawler': 0 distinct (0 total)"
            print(orig_rep, file=sys.stderr)
    pages_label = f"{len(result.pages)} page{'s' if len(result.pages) != 1 else ''}"
    print(f"wrote {output} ({pages_label})", file=sys.stderr)
    if extra_rmdoc is not None:
        print(f"wrote {extra_rmdoc} ({pages_label})", file=sys.stderr)
    strict_problems = [issue.describe() for issue in result.strict_failures]
    if glyph_source_name == "scrawler" and glyph_source_unavailable_reason is not None:
        strict_problems.append(f"glyph-source scrawler unavailable: {glyph_source_unavailable_reason}")
    if getattr(args, "strict", False) and strict_problems:
        print(f"strict: {len(strict_problems)} problem(s):", file=sys.stderr)
        for msg in strict_problems:
            print(f"  {msg}", file=sys.stderr)
        return 3
    return 0


def render_main(argv: list[str] | None = None) -> int:
    """Entry point of the ``render`` console script."""
    parser = argparse.ArgumentParser(prog="render", description="Render notes as a handwritten vector PDF.")
    _add_render_args(parser)
    return _run_render(parser.parse_args(argv))


def main(argv: list[str] | None = None) -> int:
    """Entry point of the ``deepcursive`` console script."""
    parser = argparse.ArgumentParser(prog="deepcursive", description="Handwritten notes from markdown/LaTeX.")
    sub = parser.add_subparsers(dest="command", required=True)
    _add_render_args(sub.add_parser("render", help="render notes as a handwritten vector PDF"))
    cli_style.add_commands(sub)
    cli_learn.add_cli_command(sub)
    mcp_tools.add_cli_command(sub)
    mcp_config.add_cli_command(sub)
    models_download.add_cli_command(sub)
    args = parser.parse_args(argv)
    if args.command == "render":
        return _run_render(args)
    if args.command == "learn":
        return cli_learn.run_cli_learn(args)
    if args.command == "mcp":
        return mcp_tools.run_cli_mcp(args)
    if args.command == "mcp-config":
        return mcp_config.run_cli_mcp_config(args)
    if args.command == "download-models":
        return models_download.run_cli_download_models(args)
    if args.command in cli_style.COMMANDS:
        return cli_style.COMMANDS[args.command](args)
    parser.error(f"unknown command {args.command!r}")
    return 2


if __name__ == "__main__":
    sys.exit(main())
