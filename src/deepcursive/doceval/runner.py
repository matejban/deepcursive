"""Evaluation runner: orchestrates rendering, metric computation, and pass/fail checks."""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .. import inkprobe
from ..glyphs import GlyphWriter
from ..layout import LayoutOptions
from ..paths import REPO_ROOT, data_dir
from ..render import INPUT_KINDS, kind_of, parse, render_document
from ..styles import load_style
from ..symbols import SymbolBank
from .config import EvalTargets, load_doc_manifest, load_local_manifest, readability_baseline
from .metrics import (
    APPEARANCE_KEYS,
    AppearanceSummary,
    ContentMetrics,
    LayoutMetrics,
    ReferenceDistance,
    ReproSpeedMetrics,
    UnmeasuredGroup,
    compare_with_reference,
    content_from_result,
    document_appearance_stats,
    measure_layout,
    measure_reproducibility_and_speed,
)
from .readability import (
    FormulaReadability,
    StrokeReader,
    TextReadability,
    measure_formula_readability,
    measure_text_readability,
)

APPEARANCE_LABELS_HR: dict[str, str] = {
    "slant_deg": "Nagib slova (°)",
    "x_height_ratio": "Visina malih slova / rešetka",
    "line_fill": "Popunjenost retka",
    "ink_density": "Gustoća tinte",
    "word_gap_ratio": "Razmak riječi / visina slova",
    "blank_line_ratio": "Udio praznih redaka",
}


@dataclass(frozen=True)
class MetricCheck:
    """One row of the evaluation table (hard, soft, info, or unmeasured)."""

    group: int
    key: str
    label: str
    value: Any
    threshold: str
    kind: str  # "hard" | "soft" | "info" | "unmeasured"
    passed: bool | None
    detail: str = ""


@dataclass(frozen=True)
class SeedReport:
    seed: int
    pages: int
    content: ContentMetrics
    layout: LayoutMetrics
    appearance: AppearanceSummary
    repro_speed: ReproSpeedMetrics
    unmeasured: tuple[UnmeasuredGroup, ...]
    reference_distances: dict[str, ReferenceDistance]
    checks: tuple[MetricCheck, ...]
    hard_passed: bool
    soft_passed: bool
    formula_readability: FormulaReadability | None = None
    text_readability: TextReadability | None = None


@dataclass(frozen=True)
class DocumentReport:
    name: str
    path: str
    source_kind: str
    style: str
    engine: str
    seeds: tuple[SeedReport, ...]
    hard_passed: bool
    soft_passed: bool
    text_engine: str = "glyphs"
    text_style: str | None = None


@dataclass(frozen=True)
class ResolvedDoc:
    name: str
    path: Path
    is_local: bool = False


@dataclass(frozen=True)
class SkippedDoc:
    name: str
    rel_path: str
    expected_path: str
    reason: str


@dataclass(frozen=True)
class EvalSuiteReport:
    targets_path: str
    reference_stats_path: str | None
    style: str
    engine: str
    seeds: tuple[int, ...]
    documents: tuple[DocumentReport, ...]
    skipped: tuple[SkippedDoc, ...]
    require_all: bool
    hard_passed: bool
    soft_passed: bool
    exit_code: int
    text_engine: str = "glyphs"
    text_style: str | None = None
    #: Groups required by --require-all that could not be measured (reasons).
    missing_groups: tuple[str, ...] = ()


def _build_unmeasured(targets: EvalTargets) -> tuple[UnmeasuredGroup, ...]:
    defaults = [
        UnmeasuredGroup(
            group=2,
            key="formula_readability",
            name="Čitljivost formula",
            note="Čeka suca formula (TexTeller) iz faze 2.",
        ),
        UnmeasuredGroup(
            group=3,
            key="text_readability",
            name="Čitljivost teksta",
            note="Prepoznavač hrvatskog rukopisnog teksta još nije odabran (faza 3).",
        ),
    ]
    if not targets.unmeasured_groups:
        return tuple(defaults)
    out: list[UnmeasuredGroup] = []
    for default in defaults:
        cfg = targets.unmeasured_groups.get(default.key, {})
        out.append(
            UnmeasuredGroup(
                group=int(cfg.get("group", default.group)),
                key=default.key,
                name=str(cfg.get("name", default.name)),
                status=str(cfg.get("status", "not_measured")),
                label="nije mjereno",
                note=str(cfg.get("note", default.note)),
            )
        )
    return tuple(out)


def evaluate_seed_metrics(
    *,
    seed: int,
    pages: int,
    content: ContentMetrics,
    layout: LayoutMetrics,
    appearance: AppearanceSummary,
    repro_speed: ReproSpeedMetrics,
    targets: EvalTargets,
    reference_stats: Mapping[str, Any] | None = None,
    formula: FormulaReadability | None = None,
    text: TextReadability | None = None,
    doc_name: str | None = None,
    style: str = "generic",
    engine: str = "mathtext",
    text_engine: str = "glyphs",
) -> SeedReport:
    """Turn pure metric structs into threshold checks and pass/fail verdicts.

    ``formula`` / ``text`` are the Group 2 / 3 measurements; ``None`` keeps the
    Phase 1 "nije mjereno" placeholder. ``doc_name`` (with ``style``,
    ``engine`` and ``text_engine``) selects the per-document baselines from
    ``targets`` for the regression thresholds.
    """
    unmeasured = _build_unmeasured(targets)
    ref_dists: dict[str, ReferenceDistance] = {}
    if reference_stats is not None:
        ref_dists = compare_with_reference(
            appearance,
            reference_stats,
            max_ranges=targets.max_appearance_distance_ranges,
        )

    checks: list[MetricCheck] = []

    # Group 1: Content (hard)
    checks.append(
        MetricCheck(
            1, "content.lost", "Izgubljeni elementi", content.lost,
            f"≤ {targets.max_lost}", "hard", content.lost <= targets.max_lost,
        )
    )
    checks.append(
        MetricCheck(
            1, "content.unknown", "Nepoznate naredbe", content.unknown,
            f"≤ {targets.max_unknown}", "hard", content.unknown <= targets.max_unknown,
        )
    )
    checks.append(
        MetricCheck(
            1, "content.raw", "Sadržaj kao izvorni tekst (raw)", content.raw,
            f"≤ {targets.max_raw}", "hard", content.raw <= targets.max_raw,
        )
    )
    checks.append(
        MetricCheck(
            1, "content.scaled", "Smanjeno ispod čitljivog minimuma", content.scaled,
            f"≤ {targets.max_scaled}", "hard", content.scaled <= targets.max_scaled,
        )
    )
    cell_detail = f"{content.table_cells_rendered}/{content.table_cells_source}"
    checks.append(
        MetricCheck(
            1, "content.table_cells_diff", "Razlika ćelija tablica", content.table_cells_diff,
            f"≤ {targets.max_table_cells_diff}", "hard",
            content.table_cells_diff <= targets.max_table_cells_diff,
            detail=cell_detail,
        )
    )

    # Groups 2 & 3: measured when a judge / reader was given, else placeholders
    for ug in unmeasured:
        measured = formula if ug.group == 2 else text
        if measured is not None and measured.status == "measured":
            if ug.group == 2:
                checks.extend(_formula_checks(formula, targets, doc_name, seed, style, engine))
            else:
                checks.extend(_text_checks(text, targets, doc_name, seed, text_engine))
            continue
        note = measured.note if measured is not None and measured.note else ug.note
        checks.append(
            MetricCheck(
                ug.group, f"unmeasured.{ug.key}", ug.name, ug.label,
                "—", "unmeasured", None, detail=note,
            )
        )

    # Group 4: Layout (page-edge guard + true ink overlaps hard; nominal margin excursions & baseline start soft; bbox overlaps & line slope info)
    m = layout.margins
    min_edge_s = (
        f"{m.min_page_edge_distance_pt:.2f} pt"
        if m.min_page_edge_distance_pt < float("inf")
        else "nema poteza"
    )
    if m.page_edge_violations > 0:
        viol_blocks_s = ""
        if m.violations:
            parts = [
                f"str. {v.page} blok #{v.page_block_index} ({v.kind}{'/' + v.role if v.role else ''}, "
                f"udalj. {v.min_page_edge_distance_pt:.2f} pt)"
                for v in m.violations[:5]
            ]
            if len(m.violations) > 5:
                parts.append(f"+{len(m.violations) - 5}")
            viol_blocks_s = f"; blokovi: {', '.join(parts)}"
        edge_detail = (
            f"L={m.left_edge_violations}, D={m.right_edge_violations}, G={m.top_edge_violations}, "
            f"Do={m.bottom_edge_violations}, izvan str.={m.outside_page}, "
            f"min. udalj. {min_edge_s}{viol_blocks_s}"
        )
    else:
        edge_detail = f"min. udaljenost od ruba str. {min_edge_s} (granica ≥ {m.min_page_edge_pt:g} pt)"
    checks.append(
        MetricCheck(
            4, "layout.page_edge_violations",
            f"Tinta preblizu rubu stranice (< {m.min_page_edge_pt:g} pt)",
            m.page_edge_violations,
            f"≤ {targets.max_page_edge_violations}", "hard",
            m.page_edge_violations <= targets.max_page_edge_violations,
            detail=edge_detail,
        )
    )
    nom_margin_detail = (
        f"maks. izlazak {m.nominal_max_overshoot_pt:.2f} pt "
        f"({m.nominal_out_of_margin_ink_length_pt:.1f}/{m.total_ink_length_pt:.1f} pt, "
        f"{m.nominal_out_of_margin} poteza)"
    )
    checks.append(
        MetricCheck(
            4, "layout.out_of_nominal_margin_ink_share",
            "Tinta izvan nazivne margine (udio duljine)",
            m.nominal_out_of_margin_ink_share,
            f"≤ {targets.max_out_of_nominal_margin_ink_share * 100:g} %",
            "soft",
            m.nominal_out_of_margin_ink_share <= targets.max_out_of_nominal_margin_ink_share + 1e-12,
            detail=nom_margin_detail,
        )
    )
    nom_max_detail = (
        f"L={m.nominal_max_left_overshoot_pt:.2f}, D={m.nominal_max_right_overshoot_pt:.2f}, "
        f"G={m.nominal_max_top_overshoot_pt:.2f}, Do={m.nominal_max_bottom_overshoot_pt:.2f} pt"
        if m.nominal_max_overshoot_pt > 0.0
        else "unutar nazivnih margina"
    )
    if targets.max_out_of_nominal_margin_max_pt is None:
        checks.append(
            MetricCheck(
                4, "layout.out_of_nominal_margin_max_pt",
                "Najveći izlazak izvan nazivne margine (pt)",
                m.nominal_max_overshoot_pt,
                "informativno",
                "info",
                None,
                detail=nom_max_detail,
            )
        )
    else:
        checks.append(
            MetricCheck(
                4, "layout.out_of_nominal_margin_max_pt",
                "Najveći izlazak izvan nazivne margine (pt)",
                m.nominal_max_overshoot_pt,
                f"≤ {targets.max_out_of_nominal_margin_max_pt:g} pt",
                "soft",
                m.nominal_max_overshoot_pt <= targets.max_out_of_nominal_margin_max_pt + 1e-12,
                detail=nom_max_detail,
            )
        )
    ink_ov = layout.ink_overlaps
    ink_min_s = f"{ink_ov.min_distance_pt:.2f} pt" if ink_ov.min_distance_pt < float("inf") else "nema parova"
    ink_detail = f"min. udaljenost {ink_min_s}"
    checks.append(
        MetricCheck(
            4, "layout.ink_overlaps",
            f"Preklapanja tinte blokova (< {ink_ov.threshold_pt:g} pt)",
            ink_ov.count, f"≤ {targets.max_ink_overlaps}", "hard",
            ink_ov.count <= targets.max_ink_overlaps,
            detail=ink_detail,
        )
    )
    ov = layout.overlaps
    ov_detail = f"maks. {ov.max_overlap_pt:.2f} pt" if ov.count > 0 else ""
    if targets.max_block_overlaps is None:
        checks.append(
            MetricCheck(
                4, "layout.block_overlaps",
                f"Preklapanja okvira blokova (> {ov.min_overlap_pt:g} pt)",
                ov.count, "informativno", "info", None,
                detail=ov_detail,
            )
        )
    else:
        checks.append(
            MetricCheck(
                4, "layout.block_overlaps",
                f"Preklapanja okvira blokova (> {ov.min_overlap_pt:g} pt)",
                ov.count, f"≤ {targets.max_block_overlaps}", "soft",
                ov.count <= targets.max_block_overlaps,
                detail=ov_detail,
            )
        )
    bl = layout.baselines
    bl_detail = (
        f"{bl.within_limit_count}/{bl.line_count} redaka, p99={bl.p99_deviation_ratio * 100:.1f} %"
        if bl.line_count > 0
        else "nema redaka"
    )
    checks.append(
        MetricCheck(
            4, "layout.baseline_within_limit_share",
            f"Osnovna crta na početku retka (≤ {bl.max_deviation_limit * 100:g} % rešetke)",
            bl.within_limit_share,
            f"≥ {targets.min_baseline_within_limit_share * 100:g} %",
            "soft",
            bl.within_limit_share >= targets.min_baseline_within_limit_share - 1e-12,
            detail=bl_detail,
        )
    )
    slope_detail = (
        f"std={bl.std_slope_deg:.2f}°, p95={bl.p95_abs_slope_deg:.2f}°, maks.={bl.max_abs_slope_deg:.2f}°"
        if bl.line_count > 0
        else "nema redaka"
    )
    checks.append(
        MetricCheck(
            4, "layout.line_slope_deg",
            "Nagib retka (medijan, °)",
            bl.median_abs_slope_deg,
            "informativno",
            "info",
            None,
            detail=slope_detail,
        )
    )

    # Group 5: Appearance statistics (and soft distance check if --reference-stats given)
    for key in APPEARANCE_KEYS:
        val = appearance.metrics[key]
        label = APPEARANCE_LABELS_HR[key]
        if key in ref_dists:
            rd = ref_dists[key]
            checks.append(
                MetricCheck(
                    5, f"appearance.{key}", label, val,
                    f"≤ {rd.max_ranges:g} raspona", "soft", rd.passed,
                    detail=f"udaljenost {rd.distance_ranges:.2f} raspona (uzor med={rd.ref_median:.3f}, raspon={rd.ref_range:.3f})",
                )
            )
        else:
            checks.append(
                MetricCheck(
                    5, f"appearance.{key}", label, val,
                    "bez uzora", "info", None,
                )
            )

    # Group 6: Reproducibility (hard) and speed (soft)
    repro_ok = repro_speed.byte_identical if targets.require_byte_identical else True
    checks.append(
        MetricCheck(
            6, "reproducibility.byte_identical", "Ponovljivost (bajt po bajt)",
            repro_speed.byte_identical,
            "jednako" if targets.require_byte_identical else "—",
            "hard", repro_ok,
            detail=f"{repro_speed.pdf_bytes} B",
        )
    )
    checks.append(
        MetricCheck(
            6, "speed.seconds_per_page", "Brzina (s / stranici)",
            repro_speed.seconds_per_page,
            f"≤ {targets.max_seconds_per_page:g} s/str",
            "soft",
            repro_speed.seconds_per_page <= targets.max_seconds_per_page + 1e-12,
            detail=f"{repro_speed.render_seconds:.2f} s za {repro_speed.pages} str.",
        )
    )

    hard_passed = all(c.passed is True for c in checks if c.kind == "hard")
    soft_passed = all(c.passed is True for c in checks if c.kind == "soft")
    return SeedReport(
        seed=seed,
        pages=pages,
        content=content,
        layout=layout,
        appearance=appearance,
        repro_speed=repro_speed,
        unmeasured=unmeasured,
        reference_distances=ref_dists,
        checks=tuple(checks),
        hard_passed=hard_passed,
        soft_passed=soft_passed,
        formula_readability=formula,
        text_readability=text,
    )


def _baseline_applies(cfg: Mapping[str, Any], **actual: str) -> bool:
    """Baselines were measured with one renderer configuration; other configurations get none."""
    bc = cfg.get("baseline_config")
    if not isinstance(bc, Mapping):
        return True
    return all(str(bc[k]) == str(v) for k, v in actual.items() if k in bc)


def _formula_checks(
    fr: FormulaReadability,
    targets: EvalTargets,
    doc_name: str | None,
    seed: int,
    style: str,
    engine: str,
) -> list[MetricCheck]:
    cfg = targets.formula_readability
    max_reg = float(cfg.get("max_regression", 0.02))
    target = float(cfg.get("target_cer", 0.143))
    detail = (
        f"sudac {fr.judge}; {fr.judged} formula ≥ {int(cfg.get('min_tokens', 3))} tokena "
        f"(od {fr.formulas_on_page} na stranici), {fr.edits}/{fr.ref_tokens} tokena krivo"
        + (f", {fr.raw} ispisano kao izvor" if fr.raw else "")
    )
    if fr.cer is None:
        return [MetricCheck(2, "formula_readability.cer", "Čitljivost formula: CER nad tokenima",
                            "nema formula", "—", "info", None, detail=detail)]
    out: list[MetricCheck] = []
    base = None
    if doc_name is not None and _baseline_applies(cfg, style=style, engine=engine):
        base = readability_baseline(cfg, doc_name, seed)
    if base is not None:
        limit = base + max_reg
        out.append(MetricCheck(
            2, "formula_readability.cer", "Čitljivost formula: CER nad tokenima", fr.cer,
            f"≤ {limit:.4f} (polazno {base:.4f} + {max_reg:g})", "hard", fr.cer <= limit + 1e-12,
            detail=detail,
        ))
    else:
        out.append(MetricCheck(
            2, "formula_readability.cer", "Čitljivost formula: CER nad tokenima", fr.cer,
            "nema polazne vrijednosti", "info", None, detail=detail,
        ))
    out.append(MetricCheck(
        2, "formula_readability.target_cer", "Čitljivost formula: cilj CER", fr.cer,
        f"≤ {target:g}", "soft", fr.cer <= target + 1e-12,
    ))
    out.append(MetricCheck(
        2, "formula_readability.exprate", "Čitljivost formula: ExpRate", fr.exprate,
        "informativno", "info", None, detail=f"{sum(1 for x in fr.samples if x.exact)}/{fr.judged} točno",
    ))
    return out


def _text_checks(
    tr: TextReadability,
    targets: EvalTargets,
    doc_name: str | None,
    seed: int,
    text_engine: str,
) -> list[MetricCheck]:
    cfg = targets.text_readability
    hard = str(cfg.get("status", "info")).strip().lower() == "hard"
    max_reg = float(cfg.get("max_regression", 0.02))
    diac = (
        f"{tr.diacritic_errors}/{tr.diacritics} č ć đ š ž krivo"
        if tr.diacritics else "nema č ć đ š ž"
    )
    detail = f"čitač {tr.reader}; {tr.runs} redaka, {tr.edits}/{tr.ref_chars} znakova krivo; {diac}"
    if tr.cer is None:
        return [MetricCheck(3, "text_readability.cer", "Čitljivost teksta: CER po retku",
                            "nema redaka", "—", "info", None, detail=detail)]
    base = readability_baseline(cfg, doc_name, seed, config_key=text_engine) if doc_name else None
    if hard and base is not None:
        limit = base + max_reg
        check = MetricCheck(
            3, "text_readability.cer", "Čitljivost teksta: CER po retku", tr.cer,
            f"≤ {limit:.4f} (polazno {base:.4f} + {max_reg:g})", "hard", tr.cer <= limit + 1e-12,
            detail=detail,
        )
    else:
        why = (
            "informativno (nema upotrebljivog čitača: "
            f"najbolji CER na pravim retcima {cfg['best_calibration_cer']:.3f} > {float(cfg.get('usable_cer', 0.15)):g})"
            if not hard and "best_calibration_cer" in cfg
            else ("informativno" if not hard else "nema polazne vrijednosti")
        )
        check = MetricCheck(3, "text_readability.cer", "Čitljivost teksta: CER po retku", tr.cer,
                            why, "info", None, detail=detail)
    return [
        check,
        MetricCheck(
            3, "text_readability.diacritic_error_rate", "Čitljivost teksta: greške na č ć đ š ž",
            tr.diacritic_error_rate if tr.diacritic_error_rate is not None else "nema",
            "informativno", "info", None, detail=diac,
        ),
    ]


def _make_writer(
    style: str,
    seed: int,
    bank: SymbolBank | None,
    warn: Callable[[str], None] | None,
    glyph_source: Any | None = None,
    *,
    allow_text_only: bool = False,
) -> GlyphWriter | None:
    if style != "generic":
        return load_style(
            style,
            seed=seed,
            warn=warn,
            glyph_source=glyph_source,
            allow_text_only=allow_text_only,
        )
    if glyph_source is not None:
        from ..symbols import default_bank

        use_bank = bank if bank is not None else default_bank()
        return GlyphWriter(use_bank, style_seed=seed, glyph_source=glyph_source)
    return None


def evaluate_document(
    path: str | Path,
    *,
    targets: EvalTargets,
    seeds: Sequence[int] | None = None,
    style: str = "generic",
    engine: str = "mathtext",
    text_engine: str = "glyphs",
    text_style: str | Path | object | None = None,
    text_device: str = "auto",
    text_backend: object | None = None,
    bank: SymbolBank | None = None,
    glyph_source: Any | None = None,
    reference_stats: Mapping[str, Any] | None = None,
    options: LayoutOptions | None = None,
    name: str | None = None,
    warn: Callable[[str], None] | None = None,
    formula_reader: StrokeReader | None = None,
    text_reader: StrokeReader | None = None,
    formula_skip_reason: str | None = None,
    text_skip_reason: str | None = None,
) -> DocumentReport:
    """Render and evaluate a single document across all requested seeds.

    ``formula_reader`` / ``text_reader`` enable Groups 2 / 3 (ink is cut from
    the first render of each seed via :mod:`deepcursive.inkprobe`, which does
    not change the PDF). Without a reader, ``*_skip_reason`` is reported
    instead of the Phase 1 placeholder note.
    """
    # Documented behaviour: without an explicit reference, Group 5 compares with
    # the statistics stored in targets.yaml (``appearance_reference``).
    if reference_stats is None and targets.appearance_reference:
        reference_stats = targets.appearance_reference
    doc_path = Path(path)
    source_kind = kind_of(doc_path)
    source = doc_path.read_text(encoding="utf-8")
    doc = parse(source, source_kind)
    use_seeds = tuple(targets.seeds if seeds is None else (int(s) for s in seeds))
    quiet_warn = warn or (lambda _msg: None)
    text_kwargs: dict[str, Any] = {}
    if text_engine != "glyphs":
        text_kwargs["text_engine"] = text_engine
        resolved_ts = text_style
        if resolved_ts is None and style != "generic":
            resolved_ts = style
        text_kwargs["text_style"] = resolved_ts
        text_kwargs["text_device"] = text_device
        if text_backend is not None:
            text_kwargs["text_backend"] = text_backend
    text_style_label = (
        text_style if isinstance(text_style, str)
        else (str(text_style) if isinstance(text_style, Path)
              else (getattr(text_style, "name", None) if text_style is not None else None))
    )

    seed_reports: list[SeedReport] = []
    allow_text_only = text_engine == "model"
    for seed in use_seeds:
        writer1 = _make_writer(
            style, seed, bank, quiet_warn, glyph_source=glyph_source, allow_text_only=allow_text_only
        )
        probe_ctx = inkprobe.probing() if (formula_reader or text_reader) else None
        probe = probe_ctx.__enter__() if probe_ctx is not None else None
        try:
            t0 = time.perf_counter()
            res1 = render_document(
                doc,
                engine=engine,
                seed=seed,
                bank=bank if writer1 is None else None,
                options=options,
                warn=quiet_warn,
                writer=writer1,
                base_dir=doc_path.resolve().parent,
                **text_kwargs,
            )
            elapsed = time.perf_counter() - t0
        finally:
            if probe_ctx is not None:
                probe_ctx.__exit__(None, None, None)

        writer2 = _make_writer(
            style, seed, bank, quiet_warn, glyph_source=glyph_source, allow_text_only=allow_text_only
        )
        t1 = time.perf_counter()
        res2 = render_document(
            doc,
            engine=engine,
            seed=seed,
            bank=bank if writer2 is None else None,
            options=options,
            warn=quiet_warn,
            writer=writer2,
            base_dir=doc_path.resolve().parent,
            **text_kwargs,
        )
        elapsed_plain = time.perf_counter() - t1
        # Group 6 timing must be the plain render: when readers tag strokes, the
        # first render carries that overhead, so time the untagged second render.
        if probe is not None:
            elapsed = elapsed_plain

        if res1.layout is None:
            raise RuntimeError("renderer did not attach LayoutInfo to RenderResult")

        content = content_from_result(res1)
        layout = measure_layout(
            res1.pages,
            res1.layout,
            min_page_edge_pt=targets.min_page_edge_pt,
            min_ink_distance_pt=targets.min_ink_distance_pt,
            min_overlap_pt=targets.min_overlap_pt,
            max_baseline_deviation_ratio=targets.max_baseline_deviation_ratio,
        )
        appearance = document_appearance_stats(res1.pages, options=res1.layout.options)
        repro_speed = measure_reproducibility_and_speed(
            res1.pdf, res2.pdf, elapsed, len(res1.pages),
        )
        formula_res = _measure_group(
            lambda: measure_formula_readability(
                res1.pages, probe, formula_reader,
                min_tokens=int(targets.formula_readability.get("min_tokens", 3)),
            ) if formula_reader is not None and probe is not None else None,
            formula_skip_reason, FormulaReadability,
        )
        text_res = _measure_group(
            lambda: measure_text_readability(res1.pages, probe, text_reader)
            if text_reader is not None and probe is not None else None,
            text_skip_reason, TextReadability,
        )
        seed_reports.append(
            evaluate_seed_metrics(
                seed=seed,
                pages=len(res1.pages),
                content=content,
                layout=layout,
                appearance=appearance,
                repro_speed=repro_speed,
                targets=targets,
                reference_stats=reference_stats,
                formula=formula_res,
                text=text_res,
                doc_name=name or doc_path.stem,
                style=style,
                engine=engine if isinstance(engine, str) else getattr(engine, "name", str(engine)),
                text_engine=text_engine,
            )
        )

    hard_ok = all(sr.hard_passed for sr in seed_reports)
    soft_ok = all(sr.soft_passed for sr in seed_reports)
    return DocumentReport(
        name=name or doc_path.stem,
        path=str(doc_path),
        source_kind=source_kind,
        style=style,
        engine=engine,
        seeds=tuple(seed_reports),
        hard_passed=hard_ok,
        soft_passed=soft_ok,
        text_engine=text_engine,
        text_style=text_style_label,
    )


def _measure_group(measure: Callable[[], Any], skip_reason: str | None, cls: type) -> Any:
    """Run a Group 2/3 measurement; any failing judge/reader becomes a "skipped" result with the reason.

    ``--require-all`` turns a skipped group into a failed run (see ``missing_groups``).
    """
    try:
        result = measure()
    except Exception as exc:  # noqa: BLE001 - one broken judge must not abort the evaluation
        return cls(status="skipped", note=f"judge/reader failed: {type(exc).__name__}: {exc}")
    if result is not None:
        return result
    if skip_reason:
        return cls(status="skipped", note=skip_reason)
    return None


def resolve_inputs(
    inputs: Sequence[str | Path],
    *,
    data_root: Path | None = None,
) -> tuple[list[ResolvedDoc], list[SkippedDoc]]:
    """Expand files, directories, and YAML manifests (``public.yaml``, ``local.yaml``) into document lists.

    Explicitly named missing files and missing public manifest entries raise
    :class:`FileNotFoundError`. Missing entries inside a local (``base: data``)
    manifest or ``$DEEPCURSIVE_DATA/eval-docs.yaml`` are returned in ``skipped``.
    """
    root = data_root if data_root is not None else data_dir()
    resolved: list[ResolvedDoc] = []
    skipped: list[SkippedDoc] = []

    def add_manifest(manifest_path: Path) -> None:
        manifest = load_doc_manifest(manifest_path)
        if manifest.base == "repo":
            for entry in manifest.documents:
                full = REPO_ROOT / entry.rel_path
                if not full.is_file():
                    alt = manifest_path.parent / entry.rel_path
                    if alt.is_file():
                        full = alt
                    else:
                        raise FileNotFoundError(
                            f"public document from {manifest_path} does not exist: {full}"
                        )
                kind_of(full)
                resolved.append(ResolvedDoc(name=entry.name, path=full, is_local=False))
            return

        for entry in load_local_manifest(manifest_path, data_root=root):
            full = root / entry.rel_path
            if full.is_file():
                resolved.append(ResolvedDoc(name=entry.name, path=full, is_local=True))
            else:
                skipped.append(
                    SkippedDoc(
                        name=entry.name,
                        rel_path=entry.rel_path,
                        expected_path=str(full),
                        reason="lokalni dokument nije pronađen",
                    )
                )

    for raw in inputs:
        p = Path(raw)
        if p.is_dir():
            public_manifest = p / "public.yaml"
            if public_manifest.is_file():
                add_manifest(public_manifest)
            for child in sorted(p.iterdir()):
                if child.is_file() and child.suffix.lower() in INPUT_KINDS:
                    resolved.append(ResolvedDoc(name=child.stem, path=child, is_local=False))
            local_manifest = p / "local.yaml"
            if local_manifest.is_file():
                add_manifest(local_manifest)
        elif p.suffix.lower() in (".yaml", ".yml"):
            if not p.is_file():
                raise FileNotFoundError(f"manifest does not exist: {p}")
            add_manifest(p)
        else:
            if not p.is_file():
                raise FileNotFoundError(f"document does not exist: {p}")
            kind_of(p)  # validate extension early
            resolved.append(ResolvedDoc(name=p.stem, path=p, is_local=False))

    return resolved, skipped


def evaluate_suite(
    inputs: Sequence[str | Path],
    *,
    targets: EvalTargets,
    targets_path: str | Path = "",
    seeds: Sequence[int] | None = None,
    style: str = "generic",
    engine: str = "mathtext",
    text_engine: str = "glyphs",
    text_style: str | Path | object | None = None,
    text_device: str = "auto",
    text_backend: object | None = None,
    bank: SymbolBank | None = None,
    reference_stats: Mapping[str, Any] | None = None,
    reference_stats_path: str | Path | None = None,
    options: LayoutOptions | None = None,
    require_all: bool = False,
    data_root: Path | None = None,
    warn: Callable[[str], None] | None = None,
    formula_reader: StrokeReader | None = None,
    text_reader: StrokeReader | None = None,
    formula_skip_reason: str | None = None,
    text_skip_reason: str | None = None,
) -> EvalSuiteReport:
    """Resolve inputs, evaluate all available documents, and compute overall exit code.

    With ``require_all``, Group 2 must be measured for every evaluated
    document and seed (and Group 3 too when ``targets`` makes it hard);
    otherwise the suite fails with exit code 1.
    """
    resolved, skipped = resolve_inputs(inputs, data_root=data_root)
    use_seeds = tuple(targets.seeds if seeds is None else (int(s) for s in seeds))

    doc_reports = [
        evaluate_document(
            item.path,
            targets=targets,
            seeds=use_seeds,
            style=style,
            engine=engine,
            text_engine=text_engine,
            text_style=text_style,
            text_device=text_device,
            text_backend=text_backend,
            bank=bank,
            reference_stats=reference_stats,
            options=options,
            name=item.name,
            warn=warn,
            formula_reader=formula_reader,
            text_reader=text_reader,
            formula_skip_reason=formula_skip_reason,
            text_skip_reason=text_skip_reason,
        )
        for item in resolved
    ]

    missing_groups: list[str] = []
    if require_all:
        text_hard = str(targets.text_readability.get("status", "info")).strip().lower() == "hard"
        for doc in doc_reports:
            for sr in doc.seeds:
                fr = sr.formula_readability
                if fr is None or fr.status != "measured":
                    reason = fr.note if fr is not None and fr.note else "sudac formula nije zadan"
                    missing_groups.append(f"{doc.name}/sjeme {sr.seed}: skupina 2 — {reason}")
                tr = sr.text_readability
                if text_hard and (tr is None or tr.status != "measured"):
                    reason = tr.note if tr is not None and tr.note else "čitač teksta nije zadan"
                    missing_groups.append(f"{doc.name}/sjeme {sr.seed}: skupina 3 — {reason}")

    missing_required = require_all and (len(skipped) > 0 or len(missing_groups) > 0)
    hard_passed = (not missing_required) and all(d.hard_passed for d in doc_reports)
    soft_passed = all(d.soft_passed for d in doc_reports)
    exit_code = 0 if hard_passed else 1
    text_style_label = (
        text_style if isinstance(text_style, str)
        else (str(text_style) if isinstance(text_style, Path)
              else (getattr(text_style, "name", None) if text_style is not None else None))
    )

    return EvalSuiteReport(
        targets_path=str(targets_path),
        reference_stats_path=(
            str(reference_stats_path) if reference_stats_path is not None
            else (f"{targets_path or 'targets'} (appearance_reference)"
                  if reference_stats is None and targets.appearance_reference else None)
        ),
        style=style,
        engine=engine,
        seeds=use_seeds,
        documents=tuple(doc_reports),
        skipped=tuple(skipped),
        require_all=bool(require_all),
        hard_passed=hard_passed,
        soft_passed=soft_passed,
        exit_code=exit_code,
        text_engine=text_engine,
        text_style=text_style_label,
        missing_groups=tuple(missing_groups),
    )
