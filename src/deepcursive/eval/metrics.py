"""Token-level legibility metrics, subset breakdowns, and pilot gate logic.

Edit distance operates on tokens from :func:`deepcursive.model.latex_tokens.tokenize`
after both ground truth and recognizer prediction pass through
:func:`deepcursive.latexnorm.canonicalize`.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
import math

from ..latexnorm import canonicalize
from ..model.latex_tokens import tokenize
from .sets import QUARTILES, SHORT_QUARTILES

BIGOP_TOKENS: frozenset[str] = frozenset(
    {r"\sum", r"\int", r"\iint", r"\iiint", r"\oint", r"\prod"}
)
CONTENT_SUBSETS: tuple[str, ...] = ("has_frac", "has_sqrt", "has_bigop", "has_matrix")
ALL_SUBSETS: tuple[str, ...] = ("all", "short", *QUARTILES, *CONTENT_SUBSETS)


@dataclass(frozen=True)
class EditOps:
    """Levenshtein edit distance decomposed into substitutions, deletions, insertions."""

    distance: int
    substitutions: int
    deletions: int
    insertions: int


def token_edit_ops(ref_tokens: Sequence[str], pred_tokens: Sequence[str]) -> EditOps:
    """Compute minimal Levenshtein edits from ``ref_tokens`` to ``pred_tokens``.

    - Substitution: ``ref[i]`` replaced by a different ``pred[j]``.
    - Deletion: ``ref[i]`` omitted in ``pred`` (skipped symbol).
    - Insertion: extra ``pred[j]`` absent from ``ref``.

    Tie-breaking is deterministic: match/substitution > deletion > insertion.
    """
    m, n = len(ref_tokens), len(pred_tokens)
    # dp[i][j] = (distance, substitutions, deletions, insertions)
    prev: list[tuple[int, int, int, int]] = [(j, 0, 0, j) for j in range(n + 1)]
    for i in range(1, m + 1):
        r_tok = ref_tokens[i - 1]
        cur: list[tuple[int, int, int, int]] = [(i, 0, i, 0)]
        for j in range(1, n + 1):
            p_tok = pred_tokens[j - 1]
            # 1) Match or substitution
            d0, s0, del0, ins0 = prev[j - 1]
            if r_tok == p_tok:
                cand_sub = (d0, s0, del0, ins0)
            else:
                cand_sub = (d0 + 1, s0 + 1, del0, ins0)
            # 2) Deletion of ref[i-1]
            d1, s1, del1, ins1 = prev[j]
            cand_del = (d1 + 1, s1, del1 + 1, ins1)
            # 3) Insertion of pred[j-1]
            d2, s2, del2, ins2 = cur[j - 1]
            cand_ins = (d2 + 1, s2, del2, ins2 + 1)

            best = cand_sub
            if cand_del[0] < best[0]:
                best = cand_del
            if cand_ins[0] < best[0]:
                best = cand_ins
            cur.append(best)
        prev = cur

    dist, subs, dels, ins = prev[n]
    return EditOps(distance=dist, substitutions=subs, deletions=dels, insertions=ins)


def content_tags(canonical_latex: str) -> tuple[str, ...]:
    """Return structural content tags present in a canonicalized LaTeX formula."""
    toks = set(tokenize(canonical_latex))
    tags: list[str] = []
    if r"\frac" in toks:
        tags.append("has_frac")
    if r"\sqrt" in toks:
        tags.append("has_sqrt")
    if toks & BIGOP_TOKENS:
        tags.append("has_bigop")
    if r"\begin{matrix}" in toks:
        tags.append("has_matrix")
    return tuple(tags)


@dataclass(frozen=True)
class SampleScore:
    """Canonicalized comparison result for one supported formula."""

    sample_id: str
    quartile: str
    content_tags: tuple[str, ...]
    ref_raw: str
    ref_canon: str
    pred_raw: str
    pred_canon: str
    ref_tokens: int
    edits: int
    substitutions: int
    deletions: int
    insertions: int
    cer: float
    exact: bool
    finished: bool | None = None
    best_sample_index: int | None = None

    def to_dict(self) -> dict:
        data = asdict(self)
        data["content_tags"] = list(self.content_tags)
        return data


def is_model_system(system_name: str) -> bool:
    """Return True for neural model system keys (``model``, ``model_best_of_N``)."""
    return system_name == "model" or system_name.startswith("model_")


def is_scrawler_system(system_name: str) -> bool:
    """Return True for Scrawler-based system keys (``scrawler``, ``mathtext+scrawler``)."""
    return (
        system_name == "scrawler"
        or system_name.startswith("scrawler_")
        or system_name == "mathtext+scrawler"
        or system_name.startswith("mathtext+scrawler_")
    )


def penalized_unsupported_score(
    sample_id: str,
    quartile: str,
    ref_latex: str,
) -> SampleScore:
    """Score an unsupported model formula as unfinished with CER=1 (all deletions)."""
    ref_canon = canonicalize(ref_latex)
    ref_toks = tokenize(ref_canon)
    n_toks = len(ref_toks)
    return SampleScore(
        sample_id=sample_id,
        quartile=quartile,
        content_tags=content_tags(ref_canon),
        ref_raw=ref_latex,
        ref_canon=ref_canon,
        pred_raw="",
        pred_canon="",
        ref_tokens=n_toks,
        edits=n_toks,
        substitutions=0,
        deletions=n_toks,
        insertions=0,
        cer=1.0,
        exact=False,
        finished=False,
        best_sample_index=None,
    )


def score_formula(
    sample_id: str,
    quartile: str,
    ref_latex: str,
    pred_latex: str,
    *,
    finished: bool | None = None,
    best_sample_index: int | None = None,
) -> SampleScore:
    """Canonicalize and score one ``(reference, prediction)`` pair."""
    ref_canon = canonicalize(ref_latex)
    pred_canon = canonicalize(pred_latex)
    ref_toks = tokenize(ref_canon)
    pred_toks = tokenize(pred_canon)
    ops = token_edit_ops(ref_toks, pred_toks)
    if len(ref_toks) == 0:
        cer = 0.0 if ops.distance == 0 else float(ops.distance)
    else:
        cer = ops.distance / len(ref_toks)
    return SampleScore(
        sample_id=sample_id,
        quartile=quartile,
        content_tags=content_tags(ref_canon),
        ref_raw=ref_latex,
        ref_canon=ref_canon,
        pred_raw=pred_latex,
        pred_canon=pred_canon,
        ref_tokens=len(ref_toks),
        edits=ops.distance,
        substitutions=ops.substitutions,
        deletions=ops.deletions,
        insertions=ops.insertions,
        cer=cer,
        exact=(ops.distance == 0),
        finished=finished,
        best_sample_index=best_sample_index,
    )


@dataclass(frozen=True)
class SubsetMetrics:
    """Aggregated CER, error breakdown, and ExpRate over a subset of formulas."""

    count: int
    ref_tokens: int
    edits: int
    substitutions: int
    deletions: int
    insertions: int
    cer: float | None
    mean_cer: float | None
    sub_rate: float | None
    del_rate: float | None
    ins_rate: float | None
    exact: int
    exprate: float | None

    def to_dict(self) -> dict:
        return asdict(self)


def aggregate_scores(scores: Sequence[SampleScore]) -> SubsetMetrics:
    """Compute micro-CER, macro-CER, error breakdown, and ExpRate."""
    n = len(scores)
    if n == 0:
        return SubsetMetrics(
            count=0,
            ref_tokens=0,
            edits=0,
            substitutions=0,
            deletions=0,
            insertions=0,
            cer=None,
            mean_cer=None,
            sub_rate=None,
            del_rate=None,
            ins_rate=None,
            exact=0,
            exprate=None,
        )

    ref_tokens = sum(s.ref_tokens for s in scores)
    edits = sum(s.edits for s in scores)
    subs = sum(s.substitutions for s in scores)
    dels = sum(s.deletions for s in scores)
    ins = sum(s.insertions for s in scores)
    exact = sum(1 for s in scores if s.exact)
    denom = ref_tokens if ref_tokens > 0 else 1

    return SubsetMetrics(
        count=n,
        ref_tokens=ref_tokens,
        edits=edits,
        substitutions=subs,
        deletions=dels,
        insertions=ins,
        cer=(0.0 if ref_tokens == 0 and edits == 0 else edits / denom),
        mean_cer=sum(s.cer for s in scores) / n,
        sub_rate=subs / denom if ref_tokens > 0 else 0.0,
        del_rate=dels / denom if ref_tokens > 0 else 0.0,
        ins_rate=ins / denom if ref_tokens > 0 else 0.0,
        exact=exact,
        exprate=exact / n,
    )


def compute_subset_metrics(scores: Sequence[SampleScore]) -> dict[str, SubsetMetrics]:
    """Compute aggregated metrics overall, for short (q1+q2), by quartile, and by content."""
    result: dict[str, SubsetMetrics] = {
        "all": aggregate_scores(scores),
        "short": aggregate_scores([s for s in scores if s.quartile in SHORT_QUARTILES]),
    }
    for q in QUARTILES:
        result[q] = aggregate_scores([s for s in scores if s.quartile == q])
    for tag in CONTENT_SUBSETS:
        result[tag] = aggregate_scores([s for s in scores if tag in s.content_tags])
    return result


def compare_systems_on_intersection(
    scores_a: Sequence[SampleScore],
    scores_b: Sequence[SampleScore],
    name_a: str,
    name_b: str,
) -> dict:
    """Compare two systems strictly on the formulas supported by both."""
    by_id_a = {s.sample_id: s for s in scores_a}
    by_id_b = {s.sample_id: s for s in scores_b}
    common_ids = sorted(by_id_a.keys() & by_id_b.keys())
    common_a = [by_id_a[sid] for sid in common_ids]
    common_b = [by_id_b[sid] for sid in common_ids]

    out_subsets: dict[str, dict] = {}
    for subset in ("all", "short"):
        if subset == "all":
            sub_a, sub_b = common_a, common_b
        else:
            sub_a = [s for s in common_a if s.quartile in SHORT_QUARTILES]
            sub_b = [s for s in common_b if s.quartile in SHORT_QUARTILES]
        ma = aggregate_scores(sub_a)
        mb = aggregate_scores(sub_b)
        delta_cer = (
            None if ma.cer is None or mb.cer is None else mb.cer - ma.cer
        )
        delta_exprate = (
            None if ma.exprate is None or mb.exprate is None else mb.exprate - ma.exprate
        )
        out_subsets[subset] = {
            "count": ma.count,
            name_a: ma.to_dict(),
            name_b: mb.to_dict(),
            "delta_cer": delta_cer,
            "delta_exprate": delta_exprate,
        }

    return {
        "system_a": name_a,
        "system_b": name_b,
        "intersection_count": len(common_ids),
        "subsets": out_subsets,
    }


# ---------------------------------------------------------------------------
# Pilot continuation gate (2026-11-19-arhitektura-modela-formula.md)
# ---------------------------------------------------------------------------

OUTCOME_LABELS_HR: dict[str, str] = {
    "judge_unusable": "sudac neupotrebljiv",
    "pass": "prolaz",
    "partial_fail": "djelomičan pad",
    "full_fail": "potpun pad",
}


@dataclass(frozen=True)
class PilotGateDecision:
    """Exhaustive, mutually exclusive pilot continuation gate decision (A7).

    Used identically by both ``scripts/eval_legibility.py --gate`` and
    ``scripts/pilot_report.py --gate``.
    """

    outcome: str  # judge_unusable | pass | partial_fail | full_fail
    outcome_hr: str
    passed: bool
    human_short_cer: float | None
    model_short_cer: float | None
    delta_cer: float | None
    short_finished_rate: float | None
    model_short_shuffled_cer: float | None
    shuffled_ratio: float | None
    checks: dict[str, bool]
    failed_conditions: tuple[str, ...]
    failed_details_hr: tuple[str, ...]
    reason: str
    reason_hr: str

    @property
    def finished_rate(self) -> float | None:
        """Alias for ``short_finished_rate`` kept for backwards compatibility."""
        return self.short_finished_rate

    def to_dict(self) -> dict:
        data = asdict(self)
        data["finished_rate"] = self.short_finished_rate
        data["failed_conditions"] = list(self.failed_conditions)
        data["failed_details_hr"] = list(self.failed_details_hr)
        return data


def _clean_float(val: float | None) -> float | None:
    if val is None:
        return None
    f = float(val)
    return f if math.isfinite(f) else None


def evaluate_pilot_gate(
    human_short_cer: float | None,
    model_short_cer: float | None,
    short_finished_rate: float | None,
    model_short_shuffled_cer: float | None,
    *,
    max_judge_cer: float = 0.30,
    pass_margin: float = 0.25,
    full_fail_margin: float = 0.45,
    min_finished_rate: float = 0.95,
    max_shuffled_ratio: float = 0.50,
) -> PilotGateDecision:
    """Evaluate the authoritative A7 pilot continuation gate.

    Outcomes partition the entire input space into 4 mutually exclusive cases
    (matching ``2026-11-19-arhitektura-modela-formula.md`` §Uvjet za nastavak):

    1. ``judge_unusable`` ("sudac neupotrebljiv"): ``U`` missing or ``U > 0.30``.
    2. ``full_fail`` ("potpun pad"): ``U <= 0.30`` and (``M`` missing or ``M > U + 0.45``).
    3. ``pass`` ("prolaz"): ``U <= 0.30`` and ``M <= U + 0.25`` and
       ``short_finished_rate >= 0.95`` and ``M <= 0.5 * S`` (with ``S > 0``).
    4. ``partial_fail`` ("djelomičan pad"): everything else (``U <= 0.30`` and
       ``M <= U + 0.45``, with at least one pass condition unmet).
    """
    eps = 1e-12
    u = _clean_float(human_short_cer)
    m = _clean_float(model_short_cer)
    fin = _clean_float(short_finished_rate)
    shuf = _clean_float(model_short_shuffled_cer)

    delta = None if (u is None or m is None) else (m - u)
    ratio = None if (m is None or shuf is None or shuf <= 0.0) else (m / shuf)

    judge_usable = (u is not None) and (u <= max_judge_cer + eps)
    cer_not_full_fail = (u is not None and m is not None) and (m <= u + full_fail_margin + eps)
    cer_pass = (u is not None and m is not None) and (m <= u + pass_margin + eps)
    finished_ok = (fin is not None) and (fin >= min_finished_rate - eps)
    control_ok = (
        m is not None
        and shuf is not None
        and shuf > 0.0
        and m <= max_shuffled_ratio * shuf + eps
    )

    checks = {
        "judge_usable": judge_usable,
        "cer_pass": cer_pass,
        "cer_not_full_fail": cer_not_full_fail,
        "finished_rate": finished_ok,
        "shuffled_control": control_ok,
    }

    # Branch 1: judge_unusable
    if not judge_usable:
        if u is None:
            detail_hr = "nema podržanih kratkih ljudskih formula za mjerenje U"
            reason = "No supported human short formulas to measure U."
        else:
            detail_hr = f"U = {u:.4f} > {max_judge_cer:.2f} (granica upotrebljivosti suca)"
            reason = f"Human short CER U={u:.4f} exceeds usability limit {max_judge_cer:.2f}."
        return PilotGateDecision(
            outcome="judge_unusable",
            outcome_hr=OUTCOME_LABELS_HR["judge_unusable"],
            passed=False,
            human_short_cer=u,
            model_short_cer=m,
            delta_cer=delta,
            short_finished_rate=fin,
            model_short_shuffled_cer=shuf,
            shuffled_ratio=ratio,
            checks=checks,
            failed_conditions=("judge_cer",),
            failed_details_hr=(detail_hr,),
            reason=reason,
            reason_hr=detail_hr,
        )

    assert u is not None  # guaranteed by judge_usable

    def _collect_secondary_failures(
        codes: list[str], details_hr: list[str], details_en: list[str]
    ) -> None:
        if not finished_ok:
            codes.append("finished_rate")
            if fin is None:
                details_hr.append("udio završenih kratkih formula nije dostupan")
                details_en.append("short EOS completion rate is missing")
            else:
                details_hr.append(
                    f"završenost na kratkima {100.0 * fin:.1f} % < {100.0 * min_finished_rate:.1f} %"
                )
                details_en.append(
                    f"short finished rate {fin:.4f} < {min_finished_rate:.2f}"
                )
        if not control_ok:
            codes.append("shuffled_control")
            if shuf is None or shuf <= 0.0:
                details_hr.append("kontrola s izmiješanim oznakama nije dostupna")
                details_en.append("shuffled-label control CER is unavailable")
            elif m is None:
                details_hr.append("CER modela nije dostupan za kontrolu s izmiješanim oznakama")
                details_en.append("model CER missing for shuffled control")
            else:
                limit = max_shuffled_ratio * shuf
                details_hr.append(
                    f"kontrola s izmiješanim oznakama: CER {m:.4f} > "
                    f"{max_shuffled_ratio:.2f} × {shuf:.4f} ({limit:.4f}, omjer {m / shuf:.3f})"
                )
                details_en.append(
                    f"shuffled control failed: {m:.4f} > {max_shuffled_ratio:.2f} * {shuf:.4f} ({limit:.4f})"
                )

    # Branch 2: full_fail (model CER missing or > U + 0.45)
    if m is None or not cer_not_full_fail:
        codes: list[str] = []
        details_hr: list[str] = []
        details_en: list[str] = []
        if m is None:
            codes.append("model_cer")
            details_hr.append("model nema podržanih kratkih formula")
            details_en.append("model supported zero short formulas")
        else:
            codes.append("model_cer_full_fail")
            limit_ff = u + full_fail_margin
            details_hr.append(
                f"CER modela na kratkima {m:.4f} > U + {full_fail_margin:.2f} ({limit_ff:.4f})"
            )
            details_en.append(
                f"model short CER {m:.4f} exceeds U+{full_fail_margin:.2f} ({limit_ff:.4f})"
            )
        _collect_secondary_failures(codes, details_hr, details_en)
        return PilotGateDecision(
            outcome="full_fail",
            outcome_hr=OUTCOME_LABELS_HR["full_fail"],
            passed=False,
            human_short_cer=u,
            model_short_cer=m,
            delta_cer=delta,
            short_finished_rate=fin,
            model_short_shuffled_cer=shuf,
            shuffled_ratio=ratio,
            checks=checks,
            failed_conditions=tuple(codes),
            failed_details_hr=tuple(details_hr),
            reason="; ".join(details_en),
            reason_hr="; ".join(details_hr),
        )

    # Branch 3: pass
    if cer_pass and finished_ok and control_ok:
        assert fin is not None and shuf is not None
        reason_en = (
            f"model short CER {m:.4f} <= U+{pass_margin:.2f} ({u + pass_margin:.4f}), "
            f"short finished {100.0 * fin:.1f}% >= {100.0 * min_finished_rate:.1f}%, "
            f"shuffled control {m:.4f} <= {max_shuffled_ratio:.2f}*{shuf:.4f} ({max_shuffled_ratio * shuf:.4f})"
        )
        reason_hr = (
            f"CER modela na kratkima {m:.4f} ≤ U + {pass_margin:.2f} ({u + pass_margin:.4f}), "
            f"završenost {100.0 * fin:.1f} % ≥ {100.0 * min_finished_rate:.1f} %, "
            f"kontrola {m:.4f} ≤ {max_shuffled_ratio:.2f} × {shuf:.4f} ({max_shuffled_ratio * shuf:.4f})"
        )
        return PilotGateDecision(
            outcome="pass",
            outcome_hr=OUTCOME_LABELS_HR["pass"],
            passed=True,
            human_short_cer=u,
            model_short_cer=m,
            delta_cer=delta,
            short_finished_rate=fin,
            model_short_shuffled_cer=shuf,
            shuffled_ratio=ratio,
            checks=checks,
            failed_conditions=(),
            failed_details_hr=(),
            reason=reason_en,
            reason_hr=reason_hr,
        )

    # Branch 4: partial_fail (everything else: U <= 0.30, M <= U + 0.45, >=1 pass condition unmet)
    codes = []
    details_hr = []
    details_en = []
    if not cer_pass:
        codes.append("model_cer")
        limit_pass = u + pass_margin
        details_hr.append(
            f"CER modela na kratkima {m:.4f} > U + {pass_margin:.2f} ({limit_pass:.4f})"
        )
        details_en.append(
            f"model short CER {m:.4f} > U+{pass_margin:.2f} ({limit_pass:.4f})"
        )
    _collect_secondary_failures(codes, details_hr, details_en)
    return PilotGateDecision(
        outcome="partial_fail",
        outcome_hr=OUTCOME_LABELS_HR["partial_fail"],
        passed=False,
        human_short_cer=u,
        model_short_cer=m,
        delta_cer=delta,
        short_finished_rate=fin,
        model_short_shuffled_cer=shuf,
        shuffled_ratio=ratio,
        checks=checks,
        failed_conditions=tuple(codes),
        failed_details_hr=tuple(details_hr),
        reason="; ".join(details_en),
        reason_hr="; ".join(details_hr),
    )
