"""JSON and Croatian Markdown reporting for whole-document evaluation."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from .metrics import APPEARANCE_KEYS, InkOverlapPair, MarginViolation, OverlapEvent
from .runner import DocumentReport, EvalSuiteReport, MetricCheck, SeedReport


def _clean_float(value: float | None, digits: int = 4) -> float | None:
    if value is None:
        return None
    if math.isnan(value) or math.isinf(value):
        return None
    return round(float(value), digits)


def _margin_violation_to_dict(v: MarginViolation) -> dict[str, Any]:
    return {
        "page": v.page,
        "block_index": v.block_index,
        "page_block_index": v.page_block_index,
        "kind": v.kind,
        "role": v.role,
        "stroke_count": v.stroke_count,
        "sides": list(v.sides),
        "max_intrusion_pt": round(v.max_intrusion_pt, 3),
        "nominal_overshoot_pt": round(v.nominal_overshoot_pt, 3),
        "min_page_edge_distance_pt": _clean_float(v.min_page_edge_distance_pt, 3),
        "bbox": [round(val, 2) for val in v.bbox],
    }


def _ink_pair_to_dict(pair: InkOverlapPair) -> dict[str, Any]:
    return {
        "page": pair.page,
        "kind_a": pair.kind_a,
        "kind_b": pair.kind_b,
        "distance_pt": round(pair.distance_pt, 4),
        "bbox_a": [round(v, 2) for v in pair.bbox_a],
        "bbox_b": [round(v, 2) for v in pair.bbox_b],
    }


def _overlap_to_dict(ev: OverlapEvent) -> dict[str, Any]:
    return {
        "page": ev.page,
        "kind_a": ev.kind_a,
        "kind_b": ev.kind_b,
        "overlap_x_pt": round(ev.overlap_x, 3),
        "overlap_y_pt": round(ev.overlap_y, 3),
        "bbox_a": [round(v, 2) for v in ev.bbox_a],
        "bbox_b": [round(v, 2) for v in ev.bbox_b],
    }


def _check_to_dict(check: MetricCheck) -> dict[str, Any]:
    val = check.value
    if isinstance(val, float):
        val = _clean_float(val, 6)
    return {
        "group": check.group,
        "key": check.key,
        "label": check.label,
        "value": val,
        "threshold": check.threshold,
        "kind": check.kind,
        "passed": check.passed,
        "detail": check.detail,
    }


def _formula_group(sr: SeedReport) -> dict[str, Any]:
    fr = sr.formula_readability
    if fr is None or fr.status != "measured":
        note = fr.note if fr is not None and fr.note else next((u.note for u in sr.unmeasured if u.group == 2), "")
        return {"status": "not_measured", "label": "nije mjereno", "note": note}
    return {
        "status": "measured",
        "label": "izmjereno",
        "judge": fr.judge,
        "formulas_on_page": fr.formulas_on_page,
        "judged": fr.judged,
        "too_short": fr.too_short,
        "raw": fr.raw,
        "ref_tokens": fr.ref_tokens,
        "edits": fr.edits,
        "cer": _clean_float(fr.cer),
        "mean_cer": _clean_float(fr.mean_cer),
        "exprate": _clean_float(fr.exprate),
        "samples": [
            {"page": x.page, "latex": x.latex, "prediction": x.prediction, "ref_tokens": x.ref_tokens,
             "edits": x.edits, "cer": _clean_float(x.cer), "exact": x.exact, "raw": x.raw}
            for x in fr.samples
        ],
    }


def _text_group(sr: SeedReport) -> dict[str, Any]:
    tr = sr.text_readability
    if tr is None or tr.status != "measured":
        note = tr.note if tr is not None and tr.note else next((u.note for u in sr.unmeasured if u.group == 3), "")
        return {"status": "not_measured", "label": "nije mjereno", "note": note}
    return {
        "status": "measured",
        "label": "izmjereno",
        "reader": tr.reader,
        "runs": tr.runs,
        "ref_chars": tr.ref_chars,
        "edits": tr.edits,
        "cer": _clean_float(tr.cer),
        "mean_cer": _clean_float(tr.mean_cer),
        "diacritics": tr.diacritics,
        "diacritic_errors": tr.diacritic_errors,
        "diacritic_error_rate": _clean_float(tr.diacritic_error_rate),
        "samples": [
            {"page": x.page, "text": x.text, "prediction": x.prediction, "cer": _clean_float(x.cer),
             "diacritics": x.diacritics, "diacritic_errors": x.diacritic_errors}
            for x in tr.samples
        ],
    }


def _seed_to_dict(sr: SeedReport) -> dict[str, Any]:
    c = sr.content
    m = sr.layout.margins
    ink_ov = sr.layout.ink_overlaps
    ov = sr.layout.overlaps
    bl = sr.layout.baselines
    rs = sr.repro_speed
    ref_out = {
        k: {
            "value": _clean_float(rd.value),
            "ref_median": _clean_float(rd.ref_median),
            "ref_range": _clean_float(rd.ref_range),
            "distance_ranges": _clean_float(rd.distance_ranges),
            "max_ranges": rd.max_ranges,
            "passed": rd.passed,
        }
        for k, rd in sr.reference_distances.items()
    }
    return {
        "seed": sr.seed,
        "pages": sr.pages,
        "hard_passed": sr.hard_passed,
        "soft_passed": sr.soft_passed,
        "groups": {
            "1_content": {
                "lost": c.lost,
                "unknown": c.unknown,
                "raw": c.raw,
                "scaled": c.scaled,
                "placeholder": c.placeholder,
                "strict_failures": c.strict_failures,
                "unsupported_formulas": c.unsupported_formulas,
                "table_cells_source": c.table_cells_source,
                "table_cells_rendered": c.table_cells_rendered,
                "table_cells_diff": c.table_cells_diff,
                "issue_samples": list(c.issue_samples),
            },
            "2_formula_readability": _formula_group(sr),
            "3_text_readability": _text_group(sr),
            "4_layout": {
                "margins": {
                    "page_edge_violations": m.page_edge_violations,
                    "left_edge_violations": m.left_edge_violations,
                    "right_edge_violations": m.right_edge_violations,
                    "top_edge_violations": m.top_edge_violations,
                    "bottom_edge_violations": m.bottom_edge_violations,
                    "outside_page": m.outside_page,
                    "min_page_edge_pt": m.min_page_edge_pt,
                    "min_page_edge_distance_pt": _clean_float(m.min_page_edge_distance_pt, 3),
                    "max_page_edge_intrusion_pt": round(m.max_page_edge_intrusion_pt, 3),
                    "nominal_out_of_margin": m.nominal_out_of_margin,
                    "nominal_left_violations": m.nominal_left_violations,
                    "nominal_right_violations": m.nominal_right_violations,
                    "nominal_top_violations": m.nominal_top_violations,
                    "nominal_bottom_violations": m.nominal_bottom_violations,
                    "nominal_max_overshoot_pt": round(m.nominal_max_overshoot_pt, 3),
                    "nominal_max_left_overshoot_pt": round(m.nominal_max_left_overshoot_pt, 3),
                    "nominal_max_right_overshoot_pt": round(m.nominal_max_right_overshoot_pt, 3),
                    "nominal_max_top_overshoot_pt": round(m.nominal_max_top_overshoot_pt, 3),
                    "nominal_max_bottom_overshoot_pt": round(m.nominal_max_bottom_overshoot_pt, 3),
                    "nominal_out_of_margin_ink_length_pt": round(m.nominal_out_of_margin_ink_length_pt, 3),
                    "total_ink_length_pt": round(m.total_ink_length_pt, 3),
                    "nominal_out_of_margin_ink_share": round(m.nominal_out_of_margin_ink_share, 6),
                    "violations": [_margin_violation_to_dict(v) for v in m.violations[:50]],
                },
                "ink_overlaps": {
                    "count": ink_ov.count,
                    "min_distance_pt": _clean_float(ink_ov.min_distance_pt, 4),
                    "threshold_pt": ink_ov.threshold_pt,
                    "worst_pairs": [_ink_pair_to_dict(p) for p in ink_ov.worst_pairs],
                    "violations": [_ink_pair_to_dict(p) for p in ink_ov.violations[:50]],
                },
                "overlaps": {
                    "count": ov.count,
                    "max_overlap_pt": round(ov.max_overlap_pt, 3),
                    "min_overlap_pt": ov.min_overlap_pt,
                    "events": [_overlap_to_dict(ev) for ev in ov.events[:50]],
                },
                "baselines": {
                    "line_count": bl.line_count,
                    "within_limit_count": bl.within_limit_count,
                    "within_limit_share": round(bl.within_limit_share, 6),
                    "median_deviation_ratio": round(bl.median_deviation_ratio, 6),
                    "p99_deviation_ratio": round(bl.p99_deviation_ratio, 6),
                    "max_deviation_ratio": round(bl.max_deviation_ratio, 6),
                    "max_deviation_limit": bl.max_deviation_limit,
                    "median_abs_slope_deg": round(bl.median_abs_slope_deg, 4),
                    "p95_abs_slope_deg": round(bl.p95_abs_slope_deg, 4),
                    "max_abs_slope_deg": round(bl.max_abs_slope_deg, 4),
                    "std_slope_deg": round(bl.std_slope_deg, 4),
                    "max_abs_slope_rad": round(bl.max_abs_slope_rad, 6),
                },
            },
            "5_appearance": {
                "summary": {k: _clean_float(sr.appearance.metrics[k]) for k in APPEARANCE_KEYS},
                "per_page": [
                    {
                        "page": idx + 1,
                        **{k: _clean_float(v) for k, v in p.as_metric_dict().items()},
                        "detected_lines": p.detected_lines,
                        "stroke_count": p.stroke_count,
                    }
                    for idx, p in enumerate(sr.appearance.per_page)
                ],
                "reference_distances": ref_out,
            },
            "6_reproducibility_and_speed": {
                "byte_identical": rs.byte_identical,
                "render_seconds": round(rs.render_seconds, 4),
                "pages": rs.pages,
                "seconds_per_page": round(rs.seconds_per_page, 4),
                "pdf_bytes": rs.pdf_bytes,
            },
        },
        "checks": [_check_to_dict(ch) for ch in sr.checks],
    }


def report_to_dict(suite: EvalSuiteReport) -> dict[str, Any]:
    """Serialize an :class:`EvalSuiteReport` to a JSON-compatible dictionary."""
    return {
        "format": "deepcursive-doc-eval",
        "version": 1,
        "hard_passed": suite.hard_passed,
        "soft_passed": suite.soft_passed,
        "exit_code": suite.exit_code,
        "style": suite.style,
        "engine": suite.engine,
        "text_engine": suite.text_engine,
        "text_style": suite.text_style,
        "seeds": list(suite.seeds),
        "targets_path": suite.targets_path,
        "reference_stats_path": suite.reference_stats_path,
        "require_all": suite.require_all,
        "missing_groups": list(suite.missing_groups),
        "skipped": [
            {
                "name": s.name,
                "rel_path": s.rel_path,
                "expected_path": s.expected_path,
                "reason": s.reason,
            }
            for s in suite.skipped
        ],
        "documents": [
            {
                "name": doc.name,
                "path": doc.path,
                "source_kind": doc.source_kind,
                "style": doc.style,
                "engine": doc.engine,
                "text_engine": doc.text_engine,
                "text_style": doc.text_style,
                "hard_passed": doc.hard_passed,
                "soft_passed": doc.soft_passed,
                "seeds": [_seed_to_dict(sr) for sr in doc.seeds],
            }
            for doc in suite.documents
        ],
    }


# --------------------------------------------------------------------------
# Markdown report (Croatian)
# --------------------------------------------------------------------------

_KIND_HR = {
    "hard": "tvrdi",
    "soft": "meki",
    "info": "statistika",
    "unmeasured": "nije mjereno",
}


def _fmt_value(check: MetricCheck) -> str:
    val = check.value
    if isinstance(val, bool):
        return "da" if val else "ne"
    if isinstance(val, int):
        return str(val)
    if isinstance(val, float):
        if check.key in ("layout.baseline_within_limit_share", "layout.out_of_nominal_margin_ink_share"):
            return f"{val * 100:.2f} %"
        if check.key == "layout.out_of_nominal_margin_max_pt":
            return f"{val:.2f} pt"
        if check.key == "layout.line_slope_deg":
            return f"{val:.2f}°"
        if check.key == "speed.seconds_per_page":
            return f"{val:.3f} s/str"
        if check.key == "appearance.slant_deg":
            return f"{val:.2f}°"
        if check.key == "appearance.ink_density":
            return f"{val:.4f}"
        return f"{val:.3f}"
    return str(val)


def _fmt_pass(check: MetricCheck) -> str:
    if check.kind == "unmeasured":
        return "nije mjereno"
    if check.passed is None:
        return "—"
    return "DA" if check.passed else "NE"


def _render_seed_md(sr: SeedReport) -> list[str]:
    status = "PROLAZ" if sr.hard_passed else "PAD"
    lines = [
        f"### Sjeme `{sr.seed}` — **{status}** ({sr.pages} str.)",
        "",
        "| Skupina | Metrika | Vrijednost | Prag | Vrsta | Prolaz | Napomena |",
        "|---|---|---|---|---|---|---|",
    ]
    for ch in sr.checks:
        lines.append(
            f"| {ch.group} | {ch.label} | {_fmt_value(ch)} | {ch.threshold} "
            f"| {_KIND_HR.get(ch.kind, ch.kind)} | {_fmt_pass(ch)} | {ch.detail} |"
        )
    lines.append("")

    fr = sr.formula_readability
    if fr is not None and fr.status == "measured" and fr.samples:
        worst = sorted(fr.samples, key=lambda x: (-x.edits, x.page))[:5]
        if worst[0].edits > 0:
            lines.append("**Najlošije pročitane formule (skupina 2):**")
            for x in worst:
                if x.edits == 0:
                    break
                lines.append(f"- str. {x.page}: `{x.latex}` → `{x.prediction}` ({x.edits}/{x.ref_tokens})")
            lines.append("")
    tr = sr.text_readability
    if tr is not None and tr.status == "measured" and tr.samples:
        worst_t = sorted(tr.samples, key=lambda x: (-x.cer, x.page))[:5]
        lines.append("**Najlošije pročitani retci teksta (skupina 3):**")
        for x in worst_t:
            lines.append(f"- str. {x.page}: „{x.text}” → „{x.prediction}” (CER {x.cer:.2f})")
        lines.append("")

    if sr.layout.ink_overlaps.worst_pairs:
        worst_parts = [
            f"str. {p.page} ({p.kind_a}/{p.kind_b}, {p.distance_pt:.2f} pt)"
            for p in sr.layout.ink_overlaps.worst_pairs
        ]
        lines.append(f"**Najbliži parovi blokova (tinta, top {len(worst_parts)}):** {', '.join(worst_parts)}")
        lines.append("")

    # Concise diagnostic notes for hard failures
    failed_hard = [c for c in sr.checks if c.kind == "hard" and not c.passed]
    if failed_hard:
        lines.append("**Nalazi (pali tvrdi pragovi):**")
        for c in failed_hard:
            extra = f" ({c.detail})" if c.detail else ""
            lines.append(f"- `{c.key}`: vrijednost `{_fmt_value(c)}`, prag `{c.threshold}`{extra}")
        if sr.layout.margins.violations:
            shown_m = sr.layout.margins.violations[:10]
            m_parts = [
                f"str. {v.page} blok #{v.page_block_index} ({v.kind}{'/' + v.role if v.role else ''}, "
                f"rub {v.min_page_edge_distance_pt:.2f} pt, izvan naz. {v.nominal_overshoot_pt:.2f} pt)"
                for v in shown_m
            ]
            more_m = (
                f" (+ još {len(sr.layout.margins.violations) - len(shown_m)})"
                if len(sr.layout.margins.violations) > len(shown_m)
                else ""
            )
            lines.append(f"- Blokovi preblizu rubu stranice: {', '.join(m_parts)}{more_m}")
        if sr.layout.ink_overlaps.violations:
            shown = sr.layout.ink_overlaps.violations[:10]
            parts = [
                f"str. {p.page} ({p.kind_a}/{p.kind_b}, {p.distance_pt:.2f} pt)"
                for p in shown
            ]
            more = (
                f" (+ još {len(sr.layout.ink_overlaps.violations) - len(shown)})"
                if len(sr.layout.ink_overlaps.violations) > len(shown)
                else ""
            )
            lines.append(f"- Preklapanja tinte: {', '.join(parts)}{more}")
        if sr.content.issue_samples:
            lines.append(f"- Problemi sadržaja: {'; '.join(sr.content.issue_samples[:10])}")
        lines.append("")
    return lines


def _render_doc_md(doc: DocumentReport) -> list[str]:
    status = "PROLAZ" if doc.hard_passed else "PAD"
    lines = [
        f"## Dokument: `{doc.name}` — **{status}**",
        "",
        f"- Tip: `{doc.source_kind}` · stil: `{doc.style}` · motor: `{doc.engine}`",
        "",
    ]
    for sr in doc.seeds:
        lines.extend(_render_seed_md(sr))
    return lines


def render_markdown(suite: EvalSuiteReport) -> str:
    """Render a Croatian Markdown report with metric tables per document and seed."""
    overall = "PROLAZ" if suite.hard_passed else "PAD"
    text_extra = (
        f" · tekst: `{suite.text_engine}`"
        + (f" ({suite.text_style})" if suite.text_style else "")
        if suite.text_engine != "glyphs"
        else ""
    )
    lines = [
        f"# Evaluacija dokumenta — **{overall}**",
        "",
        f"- Pragovi: `{suite.targets_path or 'zadani'}`",
        f"- Stil: `{suite.style}` · motor formula: `{suite.engine}`{text_extra} · sjemena: `{', '.join(map(str, suite.seeds))}`",
        f"- Uzor izgleda (`--reference-stats`): `{suite.reference_stats_path or 'nije zadan'}`",
        f"- Izlazni kod: `{suite.exit_code}`",
        "",
    ]

    if suite.missing_groups:
        lines.append("## Nemjerene skupine (PAD zbog `--require-all`)")
        lines.append("")
        lines.extend(f"- {m}" for m in suite.missing_groups)
        lines.append("")

    if suite.skipped:
        hdr = "## Nedostajući lokalni dokumenti (PAD zbog `--require-all`)" if suite.require_all else "## Preskočeni lokalni dokumenti"
        lines.append(hdr)
        lines.append("")
        for sk in suite.skipped:
            lines.append(f"- `{sk.rel_path}` ({sk.name}): {sk.reason} (`{sk.expected_path}`)")
        lines.append("")

    if suite.documents:
        lines.append("## Sažetak po dokumentima")
        lines.append("")
        lines.append("| Dokument | Sjemena | Tvrdi pragovi | Meki pragovi |")
        lines.append("|---|---|---|---|")
        for doc in suite.documents:
            hard_s = "PROLAZ" if doc.hard_passed else "PAD"
            soft_s = "PROLAZ" if doc.soft_passed else "UPOZORENJE"
            seeds_s = ", ".join(str(sr.seed) for sr in doc.seeds)
            lines.append(f"| `{doc.name}` | {seeds_s} | **{hard_s}** | {soft_s} |")
        lines.append("")

        for doc in suite.documents:
            lines.extend(_render_doc_md(doc))

    return "\n".join(lines).rstrip() + "\n"


def write_reports(suite: EvalSuiteReport, out_dir: str | Path) -> tuple[Path, Path]:
    """Write ``report.json`` and ``report.md`` into ``out_dir``."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    json_path = out / "report.json"
    md_path = out / "report.md"
    json_path.write_text(
        json.dumps(report_to_dict(suite), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    md_path.write_text(render_markdown(suite), encoding="utf-8")
    return json_path, md_path
