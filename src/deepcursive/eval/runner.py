"""End-to-end formula legibility evaluation pipeline and report formatting."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from datetime import datetime, timezone
import json
from pathlib import Path
import time
from typing import Any

from .. import mathwriting
from ..paths import REPO_ROOT
from ..raster import rasterize
from .controls import evaluate_pilot_gate_from_systems
from .judges import FakeJudge, Judge, Pix2TextJudge, TexTellerJudge
from .metrics import (
    ALL_SUBSETS,
    PilotGateDecision,
    SampleScore,
    compare_systems_on_intersection,
    compute_subset_metrics,
    is_model_system,
    is_scrawler_system,
    penalized_unsupported_score,
    score_formula,
)
from .sets import SHORT_QUARTILES, EvalSet, load_eval_set
from .systems import (
    EvalFormula,
    FormulaSystem,
    HumanSystem,
    MathtextSystem,
    ModelSystem,
    SampleOutput,
    ScrawlerSystem,
)

DEFAULT_RASTER_CONFIG_PATH = REPO_ROOT / "eval" / "raster.json"

DEFAULT_RASTER_CONFIG: dict[str, Any] = {
    "height": 192,
    "padding": 0.12,
    "line_width": None,
    "max_width": None,
    "smooth": True,
}

SUBSET_LABELS: dict[str, str] = {
    "all": "All",
    "short": "Short (q1+q2)",
    "q1": "q1",
    "q2": "q2",
    "q3": "q3",
    "q4": "q4",
    "has_frac": r"Has `\frac`",
    "has_sqrt": r"Has `\sqrt`",
    "has_bigop": r"Has `\sum/\int/\prod`",
    "has_matrix": "Has matrix",
}


def load_raster_config(path: str | Path | None = None) -> dict[str, Any]:
    """Load rasterization parameters from JSON (default ``eval/raster.json``)."""
    cfg_path = Path(path) if path is not None else DEFAULT_RASTER_CONFIG_PATH
    data = json.loads(cfg_path.read_text(encoding="utf-8"))
    cfg = dict(DEFAULT_RASTER_CONFIG)
    for key in DEFAULT_RASTER_CONFIG:
        if key in data:
            cfg[key] = data[key]
    return cfg


def load_eval_formulas(
    eval_set: EvalSet,
    *,
    split: str | None = None,
    data_root: Path | None = None,
    limit: int | None = None,
) -> tuple[str, list[EvalFormula]]:
    """Load InkML strokes and labels for every item in ``eval_set``."""
    resolved_split = split or eval_set.split
    if not resolved_split:
        raise ValueError(
            "Could not determine MathWriting split from set file header; pass --split explicitly."
        )
    sdir = mathwriting.split_dir(resolved_split, root=data_root)
    items = eval_set.items[:limit] if limit is not None else eval_set.items
    formulas: list[EvalFormula] = []
    for item in items:
        ink_path = sdir / f"{item.sample_id}.inkml"
        if not ink_path.is_file():
            raise FileNotFoundError(
                f"InkML file not found for sample {item.sample_id!r}: {ink_path}"
            )
        ink = mathwriting.read_inkml(ink_path)
        formulas.append(
            EvalFormula(
                sample_id=item.sample_id,
                quartile=item.quartile,
                label=mathwriting.label_of(ink),
                strokes=ink.strokes,
            )
        )
    return resolved_split, formulas


def build_judge(
    judge_name: str,
    *,
    batch_size: int | None = None,
    local_files_only: bool = False,
) -> Judge:
    """Instantiate a formula-recognition judge by CLI name (always on CPU)."""
    if judge_name == "texteller":
        kwargs: dict[str, Any] = {"device": "cpu", "local_files_only": local_files_only}
        if batch_size is not None:
            kwargs["batch_size"] = batch_size
        return TexTellerJudge(**kwargs)
    if judge_name == "pix2text":
        kwargs = {"device": "cpu", "local_files_only": local_files_only}
        if batch_size is not None:
            kwargs["batch_size"] = batch_size
        return Pix2TextJudge(**kwargs)
    if judge_name == "fake":
        return FakeJudge("x", name="fake")
    raise ValueError(f"Unknown judge {judge_name!r} (expected 'texteller', 'pix2text', or 'fake')")


def build_systems(
    system_names: Sequence[str],
    *,
    checkpoint: str | Path | None = None,
    device: str = "auto",
    temperature: float = 0.7,
    top_p: float = 0.95,
    max_ink_len: int = 1024,
    model_batch_size: int = 16,
    scrawler_ref: str | Path | None = None,
    scrawler_dir: str | Path | None = None,
) -> list[FormulaSystem]:
    """Build requested evaluation systems in order."""
    systems: list[FormulaSystem] = []
    seen: set[str] = set()
    for name in system_names:
        if name in seen:
            continue
        seen.add(name)
        if name == "human":
            systems.append(HumanSystem())
        elif name == "mathtext":
            systems.append(MathtextSystem())
        elif name == "mathtext+scrawler":
            from ..scrawler_glyphs import ScrawlerGlyphSource

            gsrc = ScrawlerGlyphSource(
                scrawler_ref,
                scrawler_dir=scrawler_dir,
                device=device,
            )
            systems.append(MathtextSystem(glyph_source=gsrc, name="mathtext+scrawler"))
        elif name == "model":
            if checkpoint is None:
                raise ValueError("System 'model' requires --checkpoint PATH.")
            systems.append(
                ModelSystem(
                    checkpoint,
                    device=device,
                    temperature=temperature,
                    top_p=top_p,
                    max_len=max_ink_len,
                    batch_size=model_batch_size,
                )
            )
        elif name == "scrawler":
            systems.append(
                ScrawlerSystem(
                    scrawler_ref,
                    scrawler_dir=scrawler_dir,
                    device=device,
                )
            )
        else:
            raise ValueError(
                f"Unknown system {name!r} (expected 'human', 'mathtext', 'mathtext+scrawler', 'model', or 'scrawler')"
            )
    return systems


def _build_system_report(
    *,
    formulas: Sequence[EvalFormula],
    scores_by_id: dict[str, SampleScore],
    unsupported_by_id: dict[str, str],
    finished_count: int | None,
    finished_denom: int | None,
    short_finished_count: int | None = None,
    short_finished_denom: int | None = None,
    elapsed_seconds: float,
    same_judge_selection: bool = False,
    penalize_unsupported: bool = False,
    include_penalized_subsets: bool = False,
    extra_meta: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], list[SampleScore]]:
    total = len(formulas)
    supported_scores: list[SampleScore] = []
    metric_scores: list[SampleScore] = []
    penalized_scores: list[SampleScore] = []
    sample_records: list[dict[str, Any]] = []
    reason_counts: Counter[str] = Counter()

    for item in formulas:
        if item.sample_id in unsupported_by_id:
            reason = unsupported_by_id[item.sample_id]
            reason_counts[reason] += 1
            if penalize_unsupported or include_penalized_subsets:
                pen = penalized_unsupported_score(item.sample_id, item.quartile, item.label)
                penalized_scores.append(pen)
            else:
                pen = None
            if penalize_unsupported:
                assert pen is not None
                metric_scores.append(pen)
                rec = pen.to_dict()
                rec["id"] = rec.pop("sample_id")
                rec["supported"] = False
                rec["unsupported_reason"] = reason
                sample_records.append(rec)
            else:
                sample_records.append(
                    {
                        "id": item.sample_id,
                        "quartile": item.quartile,
                        "supported": False,
                        "unsupported_reason": reason,
                        "ref_raw": item.label,
                    }
                )
        else:
            sc = scores_by_id[item.sample_id]
            supported_scores.append(sc)
            metric_scores.append(sc)
            if penalize_unsupported or include_penalized_subsets:
                penalized_scores.append(sc)
            rec = sc.to_dict()
            rec["id"] = rec.pop("sample_id")
            rec["supported"] = True
            rec["unsupported_reason"] = None
            sample_records.append(rec)

    supported_n = len(supported_scores)
    unsupported_n = total - supported_n
    short_total = sum(1 for item in formulas if item.quartile in SHORT_QUARTILES)
    short_supported = sum(1 for sc in supported_scores if sc.quartile in SHORT_QUARTILES)
    subsets = compute_subset_metrics(metric_scores)
    finished_rate = (
        None
        if finished_count is None or not finished_denom
        else finished_count / finished_denom
    )
    short_finished_rate = (
        None
        if short_finished_count is None or not short_finished_denom
        else short_finished_count / short_finished_denom
    )

    unsupported_policy = (
        "penalized"
        if penalize_unsupported
        else ("dual" if include_penalized_subsets else "supported_only")
    )
    report: dict[str, Any] = {
        "available": True,
        "unavailable_reason": None,
        "unsupported_policy": unsupported_policy,
        "total": total,
        "supported": supported_n,
        "unsupported": unsupported_n,
        "support_rate": (supported_n / total) if total > 0 else 0.0,
        "short_total": short_total,
        "short_supported": short_supported,
        "short_support_rate": (short_supported / short_total) if short_total > 0 else 0.0,
        "unsupported_reasons": dict(reason_counts),
        "finished": finished_count,
        "finished_total": finished_denom,
        "finished_rate": finished_rate,
        "short_finished": short_finished_count,
        "short_finished_total": short_finished_denom,
        "short_finished_rate": short_finished_rate,
        "same_judge_selection": same_judge_selection,
        "elapsed_seconds": round(elapsed_seconds, 3),
        "subsets": {k: v.to_dict() for k, v in subsets.items()},
        "samples": sample_records,
    }
    if include_penalized_subsets and not penalize_unsupported:
        subsets_pen = compute_subset_metrics(penalized_scores)
        report["subsets_penalized"] = {k: v.to_dict() for k, v in subsets_pen.items()}
    if extra_meta:
        report.update(extra_meta)
    return report, supported_scores


def _evaluate_one_system(
    system: FormulaSystem,
    formulas: Sequence[EvalFormula],
    judge: Judge,
    raster_cfg: dict[str, Any],
    *,
    num_samples: int,
    seed: int,
    log=print,
) -> tuple[dict[str, dict[str, Any]], dict[str, list[SampleScore]]]:
    """Generate ink, rasterize, judge, and score one system (plus best-of-N if applicable)."""
    if not system.available:
        log(f"[{system.name}] unavailable: {system.unavailable_reason}")
        return (
            {
                system.name: {
                    "available": False,
                    "unavailable_reason": system.unavailable_reason,
                    "total": len(formulas),
                    "supported": 0,
                    "unsupported": len(formulas),
                    "support_rate": 0.0,
                    "unsupported_reasons": {},
                    "finished": None,
                    "finished_total": None,
                    "finished_rate": None,
                    "same_judge_selection": False,
                    "elapsed_seconds": 0.0,
                    "subsets": {},
                    "samples": [],
                }
            },
            {},
        )

    eff_samples = num_samples if system.supports_multi_sample else 1
    t0 = time.monotonic()
    gsrc = getattr(system, "glyph_source", None)
    attached_judge = False
    if gsrc is not None and hasattr(gsrc, "attach_judge"):
        attached_judge = bool(gsrc.attach_judge(judge))
    try:
        outputs_per_formula = system.generate(formulas, num_samples=eff_samples, seed=seed)
    finally:
        if attached_judge and hasattr(gsrc, "detach_judge"):
            gsrc.detach_judge(judge)
    gen_elapsed = time.monotonic() - t0

    unsupported_by_id: dict[str, str] = {}
    # Flatten all supported samples into one list of (formula_idx, sample_k, SampleOutput)
    jobs: list[tuple[int, int, SampleOutput]] = []
    for f_idx, (item, samples) in enumerate(zip(formulas, outputs_per_formula)):
        if not samples or not samples[0].supported:
            reason = samples[0].unsupported_reason if samples else "no_output"
            unsupported_by_id[item.sample_id] = reason or "unsupported"
            continue
        for k, sample_out in enumerate(samples):
            jobs.append((f_idx, k, sample_out))

    supported_n = len(formulas) - len(unsupported_by_id)
    log(
        f"[{system.name}] generated {supported_n}/{len(formulas)} supported "
        f"(x{eff_samples} sample(s), {gen_elapsed:.1f}s); rasterizing & judging {len(jobs)} image(s)..."
    )

    t_judge = time.monotonic()
    images = [rasterize(sample_out.strokes or [], **raster_cfg) for _, _, sample_out in jobs]
    predictions = judge.read(images) if images else []
    judge_elapsed = time.monotonic() - t_judge
    total_elapsed = time.monotonic() - t0

    # Group scored candidates by formula index
    per_formula_scores: dict[int, list[SampleScore]] = {}
    for (f_idx, k, sample_out), pred in zip(jobs, predictions):
        item = formulas[f_idx]
        sc = score_formula(
            item.sample_id,
            item.quartile,
            item.label,
            pred,
            finished=sample_out.finished,
            best_sample_index=k if eff_samples > 1 else None,
        )
        per_formula_scores.setdefault(f_idx, []).append(sc)

    extra_meta: dict[str, Any] = {
        "generation_seconds": round(gen_elapsed, 3),
        "judge_seconds": round(judge_elapsed, 3),
    }
    if isinstance(system, ModelSystem) and system.checkpoint_meta:
        extra_meta["checkpoint"] = str(system.checkpoint_path)
        extra_meta["checkpoint_meta"] = system.checkpoint_meta
    scrawler_meta = getattr(system, "scrawler_meta", None)
    if scrawler_meta:
        extra_meta["scrawler_meta"] = dict(scrawler_meta)

    penalize_model = is_model_system(system.name)
    dual_scrawler = is_scrawler_system(system.name)

    # Primary N = 1 report (sample k = 0)
    n1_scores_by_id: dict[str, SampleScore] = {}
    n1_finished_flags: list[bool] = []
    n1_short_finished_flags: list[bool] = []
    for f_idx, cands in per_formula_scores.items():
        first = cands[0]
        if eff_samples > 1:
            # Strip best_sample_index on the primary N=1 entry
            first = SampleScore(
                sample_id=first.sample_id,
                quartile=first.quartile,
                content_tags=first.content_tags,
                ref_raw=first.ref_raw,
                ref_canon=first.ref_canon,
                pred_raw=first.pred_raw,
                pred_canon=first.pred_canon,
                ref_tokens=first.ref_tokens,
                edits=first.edits,
                substitutions=first.substitutions,
                deletions=first.deletions,
                insertions=first.insertions,
                cer=first.cer,
                exact=first.exact,
                finished=first.finished,
                best_sample_index=None,
            )
        n1_scores_by_id[first.sample_id] = first
        if first.finished is not None:
            n1_finished_flags.append(first.finished)
            if first.quartile in SHORT_QUARTILES:
                n1_short_finished_flags.append(first.finished)

    if penalize_model:
        for item in formulas:
            if item.sample_id in unsupported_by_id:
                n1_finished_flags.append(False)
                if item.quartile in SHORT_QUARTILES:
                    n1_short_finished_flags.append(False)

    n1_fin_count = sum(n1_finished_flags) if n1_finished_flags else None
    n1_fin_total = len(n1_finished_flags) if n1_finished_flags else None
    n1_short_fin_count = sum(n1_short_finished_flags) if n1_short_finished_flags else None
    n1_short_fin_total = len(n1_short_finished_flags) if n1_short_finished_flags else None
    n1_report, n1_scores = _build_system_report(
        formulas=formulas,
        scores_by_id=n1_scores_by_id,
        unsupported_by_id=unsupported_by_id,
        finished_count=n1_fin_count,
        finished_denom=n1_fin_total,
        short_finished_count=n1_short_fin_count,
        short_finished_denom=n1_short_fin_total,
        elapsed_seconds=total_elapsed,
        same_judge_selection=False,
        penalize_unsupported=penalize_model,
        include_penalized_subsets=dual_scrawler,
        extra_meta=extra_meta,
    )

    reports: dict[str, dict[str, Any]] = {system.name: n1_report}
    scored_map: dict[str, list[SampleScore]] = {system.name: n1_scores}

    # Best-of-N report when N > 1
    if eff_samples > 1:
        best_name = f"{system.name}_best_of_{eff_samples}"
        best_scores_by_id: dict[str, SampleScore] = {}
        all_finished_flags: list[bool] = []
        all_short_finished_flags: list[bool] = []
        selected_finished_flags: list[bool] = []
        for f_idx, cands in per_formula_scores.items():
            for c in cands:
                if c.finished is not None:
                    all_finished_flags.append(c.finished)
                    if c.quartile in SHORT_QUARTILES:
                        all_short_finished_flags.append(c.finished)
            best = min(cands, key=lambda sc: (sc.edits, sc.best_sample_index or 0))
            best_scores_by_id[best.sample_id] = best
            if best.finished is not None:
                selected_finished_flags.append(best.finished)

        if penalize_model:
            for item in formulas:
                if item.sample_id in unsupported_by_id:
                    all_finished_flags.extend([False] * eff_samples)
                    selected_finished_flags.append(False)
                    if item.quartile in SHORT_QUARTILES:
                        all_short_finished_flags.extend([False] * eff_samples)

        all_fin_count = sum(all_finished_flags) if all_finished_flags else None
        all_fin_total = len(all_finished_flags) if all_finished_flags else None
        all_short_fin_count = sum(all_short_finished_flags) if all_short_finished_flags else None
        all_short_fin_total = len(all_short_finished_flags) if all_short_finished_flags else None
        best_extra = dict(extra_meta)
        best_extra["num_samples"] = eff_samples
        if selected_finished_flags:
            best_extra["selected_finished_rate"] = sum(selected_finished_flags) / len(
                selected_finished_flags
            )
        best_report, best_scores = _build_system_report(
            formulas=formulas,
            scores_by_id=best_scores_by_id,
            unsupported_by_id=unsupported_by_id,
            finished_count=all_fin_count,
            finished_denom=all_fin_total,
            short_finished_count=all_short_fin_count,
            short_finished_denom=all_short_fin_total,
            elapsed_seconds=total_elapsed,
            same_judge_selection=True,
            penalize_unsupported=penalize_model,
            include_penalized_subsets=dual_scrawler,
            extra_meta=best_extra,
        )
        reports[best_name] = best_report
        scored_map[best_name] = best_scores

    all_m = n1_report["subsets"]["all"]
    short_m = n1_report["subsets"]["short"]
    cer_all = f"{all_m['cer']:.4f}" if all_m["cer"] is not None else "n/a"
    cer_short = f"{short_m['cer']:.4f}" if short_m["cer"] is not None else "n/a"
    exp_all = f"{100 * all_m['exprate']:.1f}%" if all_m["exprate"] is not None else "n/a"
    pen_note = ""
    if "subsets_penalized" in n1_report:
        p_all = n1_report["subsets_penalized"]["all"]
        p_short = n1_report["subsets_penalized"]["short"]
        p_cer_all = f"{p_all['cer']:.4f}" if p_all["cer"] is not None else "n/a"
        p_cer_short = f"{p_short['cer']:.4f}" if p_short["cer"] is not None else "n/a"
        pen_note = f" | penalized (unsupported=1.0): all={p_cer_all}, short={p_cer_short}"
    log(
        f"[{system.name}] done in {total_elapsed:.1f}s — "
        f"CER all={cer_all}, short={cer_short}, ExpRate={exp_all}{pen_note}"
    )

    return reports, scored_map


def _fmt_float(val: float | None, digits: int = 4) -> str:
    return "—" if val is None else f"{val:.{digits}f}"


def _fmt_pct(val: float | None, digits: int = 1) -> str:
    return "—" if val is None else f"{100.0 * val:.{digits}f}%"


def format_summary_markdown(results: dict[str, Any]) -> str:
    """Render a concise Markdown summary table (system x subset, coverage, gate)."""
    cfg = results["config"]
    systems = results["systems"]
    lines: list[str] = [
        "# Formula Legibility Evaluation Summary",
        "",
        f"- **Set:** `{cfg['set_path']}` (split `{cfg['split']}`, {cfg['num_formulas']} formulas)",
        f"- **Judge:** `{cfg['judge']}`",
        (
            f"- **Raster:** height={cfg['raster']['height']}, "
            f"padding={cfg['raster']['padding']}, "
            f"line_width={cfg['raster']['line_width']}, "
            f"smooth={cfg['raster']['smooth']}"
        ),
        f"- **Elapsed:** {cfg['elapsed_seconds']:.1f} s",
        "",
        "## Systems & Coverage",
        "",
        "| System | Status | Supported | Support % | EOS Finished % | Notes |",
        "|---|---|---:|---:|---:|---|",
    ]
    for name, sdata in systems.items():
        if not sdata["available"]:
            lines.append(
                f"| `{name}` | unavailable | 0/{sdata['total']} | 0.0% | — | {sdata['unavailable_reason']} |"
            )
            continue
        notes: list[str] = []
        if sdata.get("unsupported_policy") == "dual":
            notes.append("dual CER: supported-only + penalized-unsupported")
        if sdata.get("same_judge_selection"):
            notes.append("same-judge best-of-N (inflated)")
        if sdata["unsupported"] > 0:
            top_reasons = ", ".join(
                f"{r} ({c})" for r, c in sorted(sdata["unsupported_reasons"].items(), key=lambda kv: -kv[1])[:3]
            )
            notes.append(f"unsupported: {top_reasons}")
        lines.append(
            f"| `{name}` | ok | {sdata['supported']}/{sdata['total']} | "
            f"{_fmt_pct(sdata['support_rate'])} | {_fmt_pct(sdata['finished_rate'])} | "
            f"{'; '.join(notes) or '—'} |"
        )

    avail_names = [name for name, sdata in systems.items() if sdata["available"]]
    if avail_names:
        lines.extend(
            [
                "",
                "> **Unsupported-formula CER rule:** `model` counts unsupported formulas as full errors "
                "(CER = 1.0, all reference tokens deleted, ExpRate = 0); `human` and `mathtext` compute "
                "CER over supported formulas only; `scrawler` and `mathtext+scrawler` report **both** "
                "(supported-only in the main table below, and both supported-only and penalized-unsupported "
                "side-by-side in the dual CER breakdown).",
                "",
                "## Metrics by Subset (System × Subset)",
                "",
            ]
        )
        header = "| Subset |"
        sep = "|---|"
        for name in avail_names:
            header += f" `{name}` n | `{name}` CER | `{name}` Mean CER | `{name}` ExpRate | `{name}` S/D/I |"
            sep += "---:|---:|---:|---:|---:|"
        lines.append(header)
        lines.append(sep)
        for subset in ALL_SUBSETS:
            row = f"| {SUBSET_LABELS.get(subset, subset)} |"
            for name in avail_names:
                m = systems[name]["subsets"].get(subset)
                if not m or m["count"] == 0:
                    row += " 0 | — | — | — | — |"
                else:
                    sdi = f"{m['substitutions']}/{m['deletions']}/{m['insertions']}"
                    row += (
                        f" {m['count']} | {_fmt_float(m['cer'])} | {_fmt_float(m['mean_cer'])} | "
                        f"{_fmt_pct(m['exprate'])} | {sdi} |"
                    )
            lines.append(row)

        dual_names = [
            name for name in avail_names if isinstance(systems[name].get("subsets_penalized"), dict)
        ]
        if dual_names:
            lines.extend(
                [
                    "",
                    "### Dual CER Breakdown (`scrawler` / `mathtext+scrawler`: Supported-Only vs. Penalized Unsupported)",
                    "",
                    "Supported-only excludes unsupported formulas from the denominator (as in `mathtext`); "
                    "penalized counts every unsupported formula as a full error (CER = 1.0, all deletions, "
                    "ExpRate = 0, matching `model`).",
                    "",
                    "| System | Subset | Supported / Total | CER (supported) | CER (penalized) | ExpRate (supported) | ExpRate (penalized) |",
                    "|---|---|---:|---:|---:|---:|---:|",
                ]
            )
            for name in dual_names:
                sup_map = systems[name]["subsets"]
                pen_map = systems[name]["subsets_penalized"]
                for subset in ALL_SUBSETS:
                    ms = sup_map.get(subset)
                    mp = pen_map.get(subset)
                    if not mp or mp["count"] == 0:
                        continue
                    sup_n = ms["count"] if ms else 0
                    lines.append(
                        f"| `{name}` | {SUBSET_LABELS.get(subset, subset)} | {sup_n}/{mp['count']} | "
                        f"{_fmt_float(ms['cer'] if ms else None)} | {_fmt_float(mp['cer'])} | "
                        f"{_fmt_pct(ms['exprate'] if ms else None)} | {_fmt_pct(mp['exprate'])} |"
                    )

    pairwise = results.get("pairwise") or []
    if pairwise:
        lines.extend(
            [
                "",
                "## Pairwise Comparisons (Intersection of Supported Formulas)",
                "",
                "| Pair | Subset | Common n | CER A | CER B | ΔCER (B − A) | ExpRate A | ExpRate B |",
                "|---|---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for entry in pairwise:
            a, b = entry["system_a"], entry["system_b"]
            for subset in ("all", "short"):
                sub = entry["subsets"][subset]
                ma, mb = sub[a], sub[b]
                delta = sub["delta_cer"]
                delta_str = "—" if delta is None else f"{delta:+.4f}"
                lines.append(
                    f"| `{a}` vs `{b}` | {subset} | {sub['count']} | "
                    f"{_fmt_float(ma['cer'])} | {_fmt_float(mb['cer'])} | {delta_str} | "
                    f"{_fmt_pct(ma['exprate'])} | {_fmt_pct(mb['exprate'])} |"
                )

    gate = results.get("gate")
    if gate is not None:
        gate_delta = gate["delta_cer"]
        gate_delta_str = "—" if gate_delta is None else f"{gate_delta:+.4f}"
        short_fin = gate.get("short_finished_rate", gate.get("finished_rate"))
        shuf_cer = gate.get("model_short_shuffled_cer")
        shuf_ratio = gate.get("shuffled_ratio")
        lines.extend(
            [
                "",
                "## Pilot Continuation Gate",
                "",
                f"- **Decision:** **{gate['outcome_hr']}** (`{gate['outcome']}`)",
                f"- **Human short CER (U):** {_fmt_float(gate['human_short_cer'])}",
                f"- **Model short CER (N=1):** {_fmt_float(gate['model_short_cer'])}",
                f"- **Model − Human (ΔCER):** {gate_delta_str}",
                f"- **EOS Finished Rate (short):** {_fmt_pct(short_fin)}",
                f"- **Shuffled-Label Control CER (short):** {_fmt_float(shuf_cer)} (ratio {_fmt_float(shuf_ratio)})",
                f"- **Reason:** {gate['reason']}",
            ]
        )

    return "\n".join(lines) + "\n"


def run_evaluation(
    *,
    set_path: str | Path,
    systems: Sequence[FormulaSystem],
    out_dir: str | Path,
    judge: Judge | None = None,
    judge_name: str = "texteller",
    judge_batch_size: int | None = None,
    local_files_only: bool = False,
    split: str | None = None,
    data_root: Path | None = None,
    raster_config_path: str | Path | None = None,
    limit: int | None = None,
    num_samples: int = 1,
    seed: int = 0,
    temperature: float = 0.7,
    top_p: float = 0.95,
    log=print,
) -> tuple[dict[str, Any], PilotGateDecision | None]:
    """Run the full legibility evaluation and write ``results.json`` + ``summary.md``."""
    t_start = time.monotonic()
    eval_set = load_eval_set(set_path)
    resolved_split, formulas = load_eval_formulas(
        eval_set, split=split, data_root=data_root, limit=limit
    )
    raster_cfg = load_raster_config(raster_config_path)

    owns_judge = judge is None
    active_judge = (
        judge
        if judge is not None
        else build_judge(
            judge_name,
            batch_size=judge_batch_size,
            local_files_only=local_files_only,
        )
    )

    all_reports: dict[str, dict[str, Any]] = {}
    all_scores: dict[str, list[SampleScore]] = {}
    try:
        for system in systems:
            sys_reports, sys_scores = _evaluate_one_system(
                system,
                formulas,
                active_judge,
                raster_cfg,
                num_samples=num_samples,
                seed=seed,
                log=log,
            )
            all_reports.update(sys_reports)
            all_scores.update(sys_scores)
    finally:
        if owns_judge and hasattr(active_judge, "close"):
            active_judge.close()  # type: ignore[attr-defined]

    # Pairwise intersection comparisons across all available systems
    avail_keys = [name for name, data in all_reports.items() if data["available"]]
    pairwise: list[dict[str, Any]] = []
    for i in range(len(avail_keys)):
        for j in range(i + 1, len(avail_keys)):
            a, b = avail_keys[i], avail_keys[j]
            pairwise.append(compare_systems_on_intersection(all_scores[a], all_scores[b], a, b))

    # Unified A7 pilot continuation gate whenever both human and model (N=1) are available
    gate_decision: PilotGateDecision | None = None
    if (
        "human" in all_reports
        and "model" in all_reports
        and all_reports["human"]["available"]
        and all_reports["model"]["available"]
    ):
        gate_decision, _ = evaluate_pilot_gate_from_systems(
            all_reports["human"],
            all_reports["model"],
            seed=0,
        )

    elapsed = round(time.monotonic() - t_start, 3)
    results: dict[str, Any] = {
        "config": {
            "set_path": str(set_path),
            "split": resolved_split,
            "num_formulas": len(formulas),
            "limit": limit,
            "judge": active_judge.name,
            "raster": raster_cfg,
            "seed": seed,
            "samples": num_samples,
            "temperature": temperature,
            "top_p": top_p,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "elapsed_seconds": elapsed,
        },
        "systems": all_reports,
        "pairwise": pairwise,
        "gate": gate_decision.to_dict() if gate_decision is not None else None,
    }

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    (out_path / "results.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (out_path / "summary.md").write_text(format_summary_markdown(results), encoding="utf-8")

    return results, gate_decision
