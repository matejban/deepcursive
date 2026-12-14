"""High-level API: markdown / LaTeX source -> handwritten vector PDF."""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .document import Document, Issue
from .engines.base import FormulaEngine
from .engines.mathtext import MathtextEngine
from .engines.registry import get_engine
from .glyphs import Coverage, GlyphWriter, Jitter
from .latex import parse_latex
from .layout import InkSetter, LayoutInfo, LayoutOptions, layout_document, layout_preset
from .markdown import parse_markdown
from .pdf import GRID_PITCH, Page, render_pdf
from .symbols import SymbolBank, default_bank

INPUT_KINDS = {".md": "markdown", ".markdown": "markdown", ".tex": "latex", ".latex": "latex"}
TEXT_ENGINE_NAMES = ("glyphs", "model")


def kind_of(path: str | Path) -> str:
    """``markdown`` or ``latex`` from the file extension."""
    suffix = Path(path).suffix.lower()
    if suffix not in INPUT_KINDS:
        raise ValueError(f"unknown input type {suffix!r}; expected one of {sorted(INPUT_KINDS)}")
    return INPUT_KINDS[suffix]


def parse(source: str, kind: str) -> Document:
    if kind == "markdown":
        return parse_markdown(source)
    if kind == "latex":
        return parse_latex(source)
    raise ValueError(f"unknown input kind {kind!r}")


@dataclass
class RenderResult:
    pages: list[Page]
    pdf: bytes
    coverage: Coverage
    unsupported: list[str] = field(default_factory=list)  # written out as source text
    engine_fallbacks: list[str] = field(default_factory=list)  # done by mathtext instead
    engine_name: str = "mathtext"
    #: Everything that was not laid out as intended, with its page.
    issues: list[Issue] = field(default_factory=list)
    #: Read-only layout geometry and accounting (blocks, baselines, table cells).
    layout: LayoutInfo | None = None
    #: Optional per-engine formula accounting (e.g. model vs mathtext fallback reasons).
    engine_stats: dict[str, object] | None = None
    #: Text engine used (``"glyphs"`` or ``"model"``) and optional model accounting.
    text_engine_name: str = "glyphs"
    text_stats: object | None = None

    @property
    def strict_failures(self) -> list[Issue]:
        """Issues after which ``--strict`` fails (content lost, written as source, or unverified after reader error)."""
        out = [i for i in self.issues if i.kind in Issue.STRICT]
        if self.text_stats is not None:
            n_unv = int(getattr(self.text_stats, "accepted_without_second_reader", 0) or 0)
            if n_unv > 0:
                out.append(
                    Issue(
                        kind="second_reader",
                        source="text-engine",
                        reason=f"{n_unv} segment(s) accepted without second-reader verification",
                    )
                )
        return out


def render_document(
    doc: Document,
    *,
    engine: str | FormulaEngine = "mathtext",
    seed: int = 0,
    grid: bool = False,
    bank: SymbolBank | None = None,
    options: LayoutOptions | None = None,
    jitter: Jitter | None = None,
    warn=None,
    writer: GlyphWriter | None = None,
    samples: int = 8,
    verify: str = "on",
    checkpoint: str | Path | None = None,
    device: str | None = None,
    cer_threshold: float = 0.0,
    use_cache: bool = True,
    split_long: str = "off",
    style_select: bool = True,
    glyph_source=None,
    text_engine: str = "glyphs",
    text_style: str | Path | object | None = None,
    text_backend: object | None = None,
    text_attempts: int = 2,
    text_max_cer: float = 0.0,
    text_cache: bool = True,
    text_device: str = "auto",
    text_doc_prefetch: bool = True,
    text_style_select: bool = True,
    text_subword_fallback: bool = True,
    text_batch_size: int | None = None,
    text_second_reader: str = "auto",
    text_second_reader_judge: object | None = None,
    text_qwen_judge: object | None = None,
    text_vision_max_cer: float | None = None,
    text_qwen_max_cer: float | None = None,
    base_dir: str | Path | None = None,
) -> RenderResult:
    """Lay out a parsed document and serialize it to PDF bytes.

    The same ``seed`` (and inputs) always gives byte-identical output. The
    seed picks the "hand" (which variants of each symbol are used) and drives
    every random imperfection. ``writer`` replaces the default glyph writer
    (e.g. a personal style, see :func:`deepcursive.styles.load_style`).
    ``options`` default to the ``airy`` layout preset
    (:func:`deepcursive.layout.layout_preset`; ``compact`` is the original
    dense, upright look).
    """
    if text_engine not in TEXT_ENGINE_NAMES:
        raise ValueError(f"unknown text engine {text_engine!r}; expected one of {TEXT_ENGINE_NAMES}")
    if (
        text_engine == "model"
        and text_device != "cpu"
        and (text_backend is None or getattr(text_backend, "device", text_device) != "cpu")
    ):
        from .textmodel.backend import enable_mps_fallback_for_process

        enable_mps_fallback_for_process(text_device)
    if writer is None:
        bank = bank if bank is not None else default_bank()
        writer = GlyphWriter(bank, style_seed=seed, jitter=jitter, glyph_source=glyph_source)
    bank = writer.bank
    options = options or layout_preset(slant=getattr(writer, "default_slant", None))
    fallback = MathtextEngine(bank, writer=writer)
    owns_engine = isinstance(engine, str)
    if not isinstance(engine, str):
        formula_engine = engine
    elif engine == "mathtext":
        formula_engine = fallback
    else:
        model_options = {
            "samples": samples,
            "verify": verify,
            "checkpoint": checkpoint,
            "device": device,
            "cer_threshold": cer_threshold,
            "use_cache": use_cache,
            "warn": warn,
            "split_long": split_long,
            "target_slant": options.slant,
            "inline_slant_factor": options.inline_slant,
            "style_select": style_select,
            "fallback_engine": fallback,
        }
        formula_engine = get_engine(engine, model_options=model_options, bank=bank, writer=writer)
    if isinstance(formula_engine, MathtextEngine):
        # Mathtext already (also when 'model' was unavailable): the same object, so
        # that a refused formula is not tried twice.
        fallback = formula_engine
    cursive_engine = None
    if text_engine == "model":
        from .textmodel.engine import CursiveTextEngine, resolve_text_style

        pack_name = getattr(writer.bank, "name", None)
        resolved_ts = resolve_text_style(text_style, pack_style_name=pack_name)
        ce_kwargs: dict[str, object] = {
            "backend": text_backend,
            "seed": seed,
            "attempts": text_attempts,
            "max_cer": text_max_cer,
            "use_cache": text_cache,
            "device": text_device,
            "batch_size": text_batch_size,
            "doc_prefetch": text_doc_prefetch,
            "style_select": text_style_select,
            "subword_fallback": text_subword_fallback,
            "target_slant": options.slant,
            "second_reader": text_second_reader,
            "second_reader_judge": text_second_reader_judge,
            "qwen_judge": text_qwen_judge,
            "warn": warn,
        }
        if text_vision_max_cer is not None:
            ce_kwargs["vision_max_cer"] = text_vision_max_cer
        if text_qwen_max_cer is not None:
            ce_kwargs["qwen_max_cer"] = text_qwen_max_cer
        cursive_engine = CursiveTextEngine(resolved_ts, **ce_kwargs)  # type: ignore[arg-type]
    rng = np.random.default_rng([int(seed), 0xD0C])
    # Prefer symbol variants that lean with the text, without mutating a caller's writer.
    prev_slant = writer.min_slant
    writer.prefer_slant(options.shear or None)
    engine_stats = None
    try:
        setter = InkSetter(writer, formula_engine, fallback, options, rng, warn=warn, text_engine=cursive_engine)
        pages = layout_document(doc, setter, base_dir=base_dir)
        if hasattr(formula_engine, "stats_summary"):
            engine_stats = formula_engine.stats_summary()  # type: ignore[attr-defined]
    finally:
        writer.prefer_slant(prev_slant)
        if owns_engine and hasattr(formula_engine, "close"):
            formula_engine.close()  # type: ignore[attr-defined]
        if cursive_engine is not None:
            cursive_engine.close()
    pdf = render_pdf(pages, width=options.page_width, height=options.page_height,
                     grid=GRID_PITCH if grid else None)
    engine_label = getattr(formula_engine, "name", engine if isinstance(engine, str) else "unknown")
    return RenderResult(pages, pdf, writer.coverage, setter.unsupported, setter.engine_fallbacks,
                        engine_label, list(getattr(setter, "layout_issues", [])),
                        getattr(setter, "layout_info", None), engine_stats,
                        text_engine_name=text_engine,
                        text_stats=cursive_engine.stats if cursive_engine is not None else None)


def render_file(
    input_path: str | Path,
    output_path: str | Path,
    **kwargs,
) -> RenderResult:
    """Render a ``.md`` or ``.tex`` file to a PDF or ``.rmdoc`` file."""
    out = Path(output_path)
    is_rmdoc = out.suffix.lower() == ".rmdoc"
    if is_rmdoc:
        from .rm import require_rmscene

        require_rmscene()
    source = Path(input_path).read_text(encoding="utf-8")
    doc = parse(source, kind_of(input_path))
    if "base_dir" not in kwargs:
        kwargs = {**kwargs, "base_dir": Path(input_path).resolve().parent}
    result = render_document(doc, **kwargs)
    if out.parent and not out.parent.exists():
        out.parent.mkdir(parents=True, exist_ok=True)
    if is_rmdoc:
        from .rm import write_rmdoc

        options = kwargs.get("options")
        rm_kwargs = {"name": out.stem, "grid": bool(kwargs.get("grid", False))}
        if options is not None:
            rm_kwargs["width"] = options.page_width
            rm_kwargs["height"] = options.page_height
        write_rmdoc(out, result.pages, **rm_kwargs)
    else:
        out.write_bytes(result.pdf)
    return result


def report(result: RenderResult, file=None) -> None:
    """Human-readable summary for ``--verbose`` (stderr by default)."""
    file = file if file is not None else sys.stderr
    print(f"pages: {len(result.pages)}, formula engine: {result.engine_name}", file=file)
    if result.text_engine_name != "glyphs" and result.text_stats is not None:
        print(result.text_stats.summary(), file=file)  # type: ignore[union-attr]
    print(result.coverage.summary(), file=file)
    if result.engine_stats is not None:
        stats = result.engine_stats
        model_n = int(stats.get("model", 0))
        split_n = int(stats.get("model_split", 0))
        mathtext_n = int(stats.get("mathtext", 0))
        cache_n = int(stats.get("cache_hits", 0))
        cache_note = f" ({cache_n} cached)" if cache_n else ""
        if split_n > 0:
            pm = int(stats.get("split_pieces_model", 0))
            pt = int(stats.get("split_pieces_total", 0))
            pct = (100.0 * pm / pt) if pt else 0.0
            print(
                f"formulas: model={model_n}, split={split_n} "
                f"({pm}/{pt} model pieces, {pct:.0f}%){cache_note}, mathtext={mathtext_n}",
                file=file,
            )
        else:
            print(f"formulas: model={model_n}{cache_note}, mathtext={mathtext_n}", file=file)
        reasons = stats.get("reasons")
        if isinstance(reasons, dict) and reasons:
            parts = ", ".join(f"{k}={v}" for k, v in sorted(reasons.items()) if v)
            if parts:
                print(f"  mathtext fallback reasons: {parts}", file=file)
    if result.engine_fallbacks:
        print(f"formulas done by mathtext instead of the engine: {len(result.engine_fallbacks)}", file=file)
        for latex in result.engine_fallbacks:
            print(f"  {latex}", file=file)
    if result.unsupported:
        print(f"formulas written as source text: {len(result.unsupported)}", file=file)
        for latex in result.unsupported:
            print(f"  {latex}", file=file)
    if result.issues:
        print(f"not laid out as intended: {len(result.issues)}", file=file)
        for issue in result.issues:
            print(f"  {issue.describe()}", file=file)
