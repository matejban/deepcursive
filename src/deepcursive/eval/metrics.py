"""Token-level legibility metrics, subset breakdowns, and pilot gate logic.

Edit distance operates on tokens from :func:`deepcursive.model.latex_tokens.tokenize`
after both ground truth and recognizer prediction pass through
:func:`deepcursive.latexnorm.canonicalize`.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass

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
    """Continuation decision after the pilot run."""

    outcome: str  # judge_unusable | pass | partial_fail | full_fail
    outcome_hr: str
    passed: bool
    human_short_cer: float | None
    model_short_cer: float | None
    delta_cer: float | None
    finished_rate: float | None
    reason: str

    def to_dict(self) -> dict:
        return asdict(self)


def evaluate_pilot_gate(
    human_short_cer: float | None,
    model_short_cer: float | None,
    finished_rate: float | None,
    *,
    max_judge_cer: float = 0.30,
    pass_margin: float = 0.25,
    partial_margin: float = 0.45,
    min_finished_rate: float = 0.95,
) -> PilotGateDecision:
    """Evaluate the pilot continuation gate from architecture decision rules.

    Let ``U = human_short_cer``:
    - ``judge_unusable`` ("sudac neupotrebljiv"): ``U`` missing or ``U > 0.30``
    - ``pass`` ("prolaz"): ``model_short_cer <= U + 0.25`` and ``finished_rate >= 0.95``
    - ``partial_fail`` ("djelomičan pad"): ``U + 0.25 < model_short_cer <= U + 0.45``
      and ``finished_rate >= 0.95``
    - ``full_fail`` ("potpun pad"): ``model_short_cer > U + 0.45`` or
      ``finished_rate < 0.95`` (or missing)
    """
    eps = 1e-12
    delta = (
        None
        if human_short_cer is None or model_short_cer is None
        else model_short_cer - human_short_cer
    )

    if human_short_cer is None:
        return PilotGateDecision(
            outcome="judge_unusable",
            outcome_hr=OUTCOME_LABELS_HR["judge_unusable"],
            passed=False,
            human_short_cer=None,
            model_short_cer=model_short_cer,
            delta_cer=None,
            finished_rate=finished_rate,
            reason="No supported human short formulas to measure U.",
        )

    if human_short_cer > max_judge_cer + eps:
        return PilotGateDecision(
            outcome="judge_unusable",
            outcome_hr=OUTCOME_LABELS_HR["judge_unusable"],
            passed=False,
            human_short_cer=human_short_cer,
            model_short_cer=model_short_cer,
            delta_cer=delta,
            finished_rate=finished_rate,
            reason=f"Human short CER U={human_short_cer:.4f} exceeds usability limit {max_judge_cer:.2f}.",
        )

    if model_short_cer is None:
        return PilotGateDecision(
            outcome="full_fail",
            outcome_hr=OUTCOME_LABELS_HR["full_fail"],
            passed=False,
            human_short_cer=human_short_cer,
            model_short_cer=None,
            delta_cer=None,
            finished_rate=finished_rate,
            reason="Model supported zero short formulas.",
        )

    if finished_rate is None or finished_rate < min_finished_rate - eps:
        fr_text = "None" if finished_rate is None else f"{finished_rate:.4f}"
        return PilotGateDecision(
            outcome="full_fail",
            outcome_hr=OUTCOME_LABELS_HR["full_fail"],
            passed=False,
            human_short_cer=human_short_cer,
            model_short_cer=model_short_cer,
            delta_cer=delta,
            finished_rate=finished_rate,
            reason=f"EOS completion rate {fr_text} is below required {min_finished_rate:.2f}.",
        )

    if model_short_cer <= human_short_cer + pass_margin + eps:
        return PilotGateDecision(
            outcome="pass",
            outcome_hr=OUTCOME_LABELS_HR["pass"],
            passed=True,
            human_short_cer=human_short_cer,
            model_short_cer=model_short_cer,
            delta_cer=delta,
            finished_rate=finished_rate,
            reason=(
                f"Model short CER {model_short_cer:.4f} <= U+{pass_margin:.2f} "
                f"({human_short_cer + pass_margin:.4f}) and finished {finished_rate:.1%} >= {min_finished_rate:.0%}."
            ),
        )

    if model_short_cer <= human_short_cer + partial_margin + eps:
        return PilotGateDecision(
            outcome="partial_fail",
            outcome_hr=OUTCOME_LABELS_HR["partial_fail"],
            passed=False,
            human_short_cer=human_short_cer,
            model_short_cer=model_short_cer,
            delta_cer=delta,
            finished_rate=finished_rate,
            reason=(
                f"Model short CER {model_short_cer:.4f} in (U+{pass_margin:.2f}, U+{partial_margin:.2f}] "
                f"= ({human_short_cer + pass_margin:.4f}, {human_short_cer + partial_margin:.4f}]."
            ),
        )

    return PilotGateDecision(
        outcome="full_fail",
        outcome_hr=OUTCOME_LABELS_HR["full_fail"],
        passed=False,
        human_short_cer=human_short_cer,
        model_short_cer=model_short_cer,
        delta_cer=delta,
        finished_rate=finished_rate,
        reason=(
            f"Model short CER {model_short_cer:.4f} exceeds U+{partial_margin:.2f} "
            f"({human_short_cer + partial_margin:.4f})."
        ),
    )
