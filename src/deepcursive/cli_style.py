"""Subcommands of the personal-style loop: ``template``, ``extract``,
``build-style`` and ``styles`` (registered by :mod:`deepcursive.cli`)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def add_commands(sub) -> None:
    p = sub.add_parser("template", help="write the symbol template to fill in on a reMarkable")
    p.add_argument("-o", "--output", type=Path, default=Path("template.pdf"), help="template PDF")
    p.add_argument("--json", type=Path, help="cell description (default: OUTPUT with .json)")
    p.add_argument("--missing-from", metavar="STYLE", default=None,
                   help="only include symbols absent or rare in an existing style pack")
    p.add_argument("--min-variants", type=int, default=4,
                   help="with --missing-from: include symbols with fewer than this many variants (default 4)")
    p.add_argument("--pages", type=int, default=1,
                   help="with --missing-from: maximum pages to generate (default 1; 0 for all missing)")

    p = sub.add_parser("extract", help="pen strokes of a reMarkable PDF export as JSON")
    p.add_argument("input", type=Path, help="reMarkable PDF export")
    p.add_argument("-o", "--output", type=Path, help="strokes JSON (default: INPUT with .strokes.json)")
    p.add_argument("--min-width", type=float, default=None,
                   help="drop thinner strokes (template lines); default 0.8 pt")
    p.add_argument("--words", action="store_true", help="also group strokes into words by proximity")

    p = sub.add_parser("build-style", help="build a style pack from a filled-in template")
    p.add_argument("input", type=Path, help="filled-in template, exported from the reMarkable as PDF")
    p.add_argument("--template", type=Path, required=True, help="template.json written with the template")
    p.add_argument("--name", required=True, help="name of the style (used as render --style NAME)")
    p.add_argument("--force", action="store_true", help="replace an existing style of that name")
    p.add_argument("--merge", action="store_true",
                   help="merge newly extracted variants into an existing style pack")
    p.add_argument("--min-width", type=float, default=None,
                   help="thinnest stroke that counts as ink (default 0.8 pt; lower it for a thin pen)")
    p.add_argument("--keep-suspicious", action="store_true",
                   help="keep cells with far too many strokes (left out by default)")

    p = sub.add_parser("styles", help="list installed style packs")
    p.add_argument("--preview", type=Path, metavar="DIR",
                   help="render a PNG preview (same sentence and formula) for every style into DIR")

    p = sub.add_parser("style-prune", help="drop variants listed as symbol:number from a style pack")
    p.add_argument("name", help="style pack name")
    p.add_argument("--reject", type=Path, required=True, help="text file with symbol:number lines")

    style_p = sub.add_parser("style", help="manage handwriting styles and reference lines")
    style_sub = style_p.add_subparsers(dest="style_command", required=True)
    add_p = style_sub.add_parser(
        "add",
        help="import strokes (PDF, .rm, .rmdoc, InkML, .xopp) and cut lines into a style",
    )
    add_p.add_argument("inputs", nargs="+", type=Path, help="ink file(s) or directory of ink files")
    add_p.add_argument("--name", required=True, help="style name (stored under $DEEPCURSIVE_DATA/styles/NAME)")
    add_p.add_argument("--pages", default=None, help="1-based page selection, e.g. '1-5' or '1,3,7-10'")
    add_p.add_argument("--force", action="store_true", help="replace existing lines.jsonl for this style")
    add_p.add_argument("--append", action="store_true", help="append cut lines to an existing style")
    add_p.add_argument("--min-width", type=float, default=None,
                       help="minimum stroke width for PDF imports (default: 0.8 pt)")
    add_p.add_argument("--max-gap", type=float, default=None,
                       help="maximum horizontal gap between words on the same line (default: auto)")
    add_p.add_argument("--keep-drawings", action="store_true",
                       help="do not filter out tall drawing strokes (braces, arrows, boxes)")
    add_p.add_argument("--transcriptions", nargs="*", type=Path, default=None,
                       help="optional transcription file(s) (.json / .jsonl) mapping line id -> text; "
                            "written into lines.jsonl as 'text'")
    add_p.add_argument("--max-refs", type=int, default=None,
                       help="maximum number of reference lines for a text style (used by the text-style "
                            "builder when installed; recorded in meta.json)")


def _run_template(args: argparse.Namespace) -> int:
    from .styles import StyleError, load_pack
    from .template import Geometry, TemplateError, build_template, missing_symbols, stats, write_template

    tpl = None
    if args.missing_from:
        try:
            bank = load_pack(args.missing_from)
        except StyleError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        g = Geometry()
        max_rows = args.pages * g.rows_per_page if args.pages and args.pages > 0 else None
        syms = missing_symbols(bank, min_variants=args.min_variants, max_rows=max_rows)
        if not syms:
            print(f"style '{args.missing_from}' already has at least {args.min_variants} variants of every symbol",
                  file=sys.stderr)
            return 1
        try:
            tpl = build_template(syms, g)
        except TemplateError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
    tpl = write_template(args.output, args.json, tpl=tpl)
    st = stats(tpl)
    json_path = args.json or args.output.with_suffix(".json")
    print(f"wrote {args.output} ({st.pages} pages, {st.symbols} symbols + {st.optional_rows} optional rows, "
          f"{st.cells} cells) and {json_path}", file=sys.stderr)
    return 0


def _run_extract(args: argparse.Namespace) -> int:
    from .remarkable import DEFAULT_MIN_WIDTH, PdfError, extract_strokes, write_strokes_json

    if not args.input.is_file():
        print(f"error: {args.input} does not exist", file=sys.stderr)
        return 2
    try:
        pages = extract_strokes(args.input, min_width=args.min_width if args.min_width is not None
                                else DEFAULT_MIN_WIDTH)
    except PdfError as exc:
        print(f"error: {args.input}: {exc}", file=sys.stderr)
        return 1
    output = args.output or args.input.with_suffix(".strokes.json")
    write_strokes_json(output, pages, source=args.input.name, words=args.words)
    n = sum(len(p.strokes) for p in pages)
    print(f"wrote {output} ({len(pages)} pages, {n} strokes)", file=sys.stderr)
    return 0


def _run_build_style(args: argparse.Namespace) -> int:
    from .remarkable import PdfError
    from .styles import StyleError, build_style
    from .template import TemplateError

    for path in (args.input, args.template):
        if not path.is_file():
            print(f"error: {path} does not exist", file=sys.stderr)
            return 2
    try:
        kwargs = {} if args.min_width is None else {"min_width": args.min_width}
        _, rep = build_style(args.input, args.template, args.name, overwrite=args.force,
                             merge=args.merge, keep_suspicious=args.keep_suspicious, **kwargs)
    except (StyleError, TemplateError, PdfError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    from .symbols import style_dir

    print(rep.summary(), file=sys.stderr)
    print(f"wrote style '{args.name}' to {style_dir(args.name)}", file=sys.stderr)
    return 0


def _run_style(args: argparse.Namespace) -> int:
    if args.style_command == "add":
        return _run_style_add(args)
    print(f"error: unknown style subcommand {args.style_command!r}", file=sys.stderr)
    return 2


def _run_style_add(args: argparse.Namespace) -> int:
    from .rm import RmSceneUnavailable
    from .styles import StyleError, add_style_lines

    if args.force and args.append:
        print("error: --force and --append cannot be used together", file=sys.stderr)
        return 2
    for p in args.inputs:
        if not p.exists():
            print(f"error: {p} does not exist", file=sys.stderr)
            return 2
    for tp in args.transcriptions or []:
        if not tp.is_file():
            print(f"error: transcription file {tp} does not exist", file=sys.stderr)
            return 2
    try:
        rep = add_style_lines(
            args.inputs,
            args.name,
            pages=args.pages,
            overwrite=args.force,
            append=args.append,
            min_width=args.min_width,
            max_gap=args.max_gap,
            filter_drawings=not args.keep_drawings,
            transcriptions=args.transcriptions or None,
            max_refs=args.max_refs,
        )
    except (StyleError, RmSceneUnavailable, ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(rep.summary(), file=sys.stderr)
    return _build_text_style(args, rep)


#: Extension point for the text-style builder (branch ``feat/v2-text``). If the module
#: ``deepcursive.textmodel`` defines ``add_style_from_lines(lines, name, *, max_refs, overwrite, append)``
#: it is called with the lines just written to ``lines.jsonl`` (``deepcursive.lines.Line`` objects,
#: ``Line.text`` filled from ``--transcriptions``). Without it, ``--max-refs`` has no effect.
def _build_text_style(args: argparse.Namespace, rep) -> int:
    try:
        from .textmodel import add_style_from_lines  # type: ignore[attr-defined]
    except ImportError:
        if args.max_refs is not None:
            print("note: --max-refs ignored (no text-style builder installed)", file=sys.stderr)
        return 0
    try:
        result = add_style_from_lines(
            rep.new_lines,
            args.name,
            max_refs=args.max_refs if args.max_refs is not None else 5,
            overwrite=args.force,
            append=args.append,
        )
    except Exception as exc:  # builder-specific errors (e.g. TextStyleError) are reported, not raised
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(str(result), file=sys.stderr)
    return 0


def _run_styles(args: argparse.Namespace) -> int:
    from .styles import GENERIC_DESCRIPTION, StyleError, build_generic_styles, list_styles, preview_styles
    from .symbols import SymbolBankUnavailable, build_generic_bank, find_symbols_dir, prebuilt_generic_bank_path
    from .textmodel import list_text_styles

    has_generic_source = find_symbols_dir() is not None or prebuilt_generic_bank_path() is not None
    if has_generic_source:
        try:
            build_generic_bank()
            build_generic_styles()
        except SymbolBankUnavailable:
            pass
    preview_dir = getattr(args, "preview", None)
    written = []
    if preview_dir is not None:
        try:
            written = preview_styles(preview_dir)
        except (StyleError, SymbolBankUnavailable) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
    styles = list_styles()
    text_styles = list_text_styles()
    names = {s.name for s in styles}
    for s in styles:
        desc = f"  {s.description:<32}" if s.description else ""
        if s.symbols > 0 and s.lines > 0:
            print(f"{s.name:<20} {s.kind:<9} {s.symbols:>4} symbols {s.variants:>6} variants {s.lines:>6} lines{desc}  {s.path}")
        elif s.lines > 0 and s.symbols == 0:
            print(f"{s.name:<20} {s.kind:<9} {s.lines:>4} lines{desc}  {s.path}")
        else:
            print(f"{s.name:<20} {s.kind:<9} {s.symbols:>4} symbols {s.variants:>6} variants{desc}  {s.path}")
    for ts in text_styles:
        ckpt_tag = " (fine-tuned)" if (ts.checkpoint and ts.checkpoint.is_file()) else ""
        print(f"{ts.name:<20} {'text':<9} {len(ts.ref_lines):>4} refs{ckpt_tag:<16}  {ts.path}")
    if "generic" not in names and find_symbols_dir() is not None:
        print(f"{'generic':<20} {'generic':<9} ({GENERIC_DESCRIPTION}; built from MathWriting on first use)")
    if not styles and not text_styles and not has_generic_source:
        print("no styles installed (and no MathWriting data for the generic style)", file=sys.stderr)
    if written:
        print(f"wrote {len(written)} preview image(s) to {preview_dir}", file=sys.stderr)
    return 0


def _run_style_prune(args: argparse.Namespace) -> int:
    from .mined_style import prune_style
    from .styles import StyleError

    if not args.reject.is_file():
        print(f"error: {args.reject} does not exist", file=sys.stderr)
        return 2
    try:
        res = prune_style(args.name, args.reject)
    except (StyleError, OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(f"style '{args.name}': removed {res['removed']} variants, now {res['symbols']} symbols, "
          f"{res['variants']} variants", file=sys.stderr)
    if res["unknown"]:
        print(f"warning: not in the pack (already removed or mistyped): {' '.join(res['unknown'])}",
              file=sys.stderr)
    return 0


COMMANDS = {
    "template": _run_template,
    "extract": _run_extract,
    "build-style": _run_build_style,
    "style": _run_style,
    "styles": _run_styles,
    "style-prune": _run_style_prune,
}
