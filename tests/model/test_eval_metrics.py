"""Unit tests for legibility metrics, subset aggregation, and pilot gate logic."""

from __future__ import annotations

import pytest

from deepcursive.eval.metrics import (
    ALL_SUBSETS,
    EditOps,
    aggregate_scores,
    compare_systems_on_intersection,
    compute_subset_metrics,
    content_tags,
    evaluate_pilot_gate,
    is_model_system,
    penalized_unsupported_score,
    score_formula,
    token_edit_ops,
)


def test_token_edit_ops_hand_computed():
    # Identical sequences
    assert token_edit_ops(["x", "^", "{", "2", "}"], ["x", "^", "{", "2", "}"]) == EditOps(0, 0, 0, 0)
    # Empty edge cases
    assert token_edit_ops([], []) == EditOps(0, 0, 0, 0)
    assert token_edit_ops(["a", "b"], []) == EditOps(2, 0, 2, 0)
    assert token_edit_ops([], ["a", "b", "c"]) == EditOps(3, 0, 0, 3)
    # Pure substitution
    assert token_edit_ops(["a", "+", "b"], ["a", "-", "b"]) == EditOps(1, 1, 0, 0)
    # Pure deletion (skipped symbols)
    assert token_edit_ops(["x", "_", "{", "1", "}"], ["x"]) == EditOps(4, 0, 4, 0)
    # Pure insertion (hallucinated symbols)
    assert token_edit_ops(["x"], ["x", "+", "1"]) == EditOps(2, 0, 0, 2)
    # Combined: 1 sub (b->X) + 1 del (c) + 1 ins (Z) with unique alignment around anchors d, e, f
    ops = token_edit_ops(["a", "b", "c", "d", "e", "f"], ["a", "X", "d", "e", "Z", "f"])
    assert ops == EditOps(distance=3, substitutions=1, deletions=1, insertions=1)
    assert ops.distance == ops.substitutions + ops.deletions + ops.insertions


def test_score_formula_applies_canonicalization_to_both():
    # Equivalent after canonicalization -> 0 edits, exact=True
    s = score_formula("f1", "q1", r"\sum_{0\le k\le n}\binom{n}{k}", r"\sum_{0 \leq k \leq n}\begin{pmatrix}n\\ k\end{pmatrix}")
    assert s.edits == 0
    assert s.exact is True
    assert s.cer == 0.0
    assert "has_bigop" in s.content_tags
    assert "has_matrix" in s.content_tags

    # Genuine 1-token substitution: ref "\frac{a}{b}" = [\frac, {, a, }, {, b, }] (7 tokens)
    # pred "\frac{a}{c}" -> 1 substitution -> CER = 1/7
    s2 = score_formula("f2", "q2", r"\frac{a}{b}", r"\dfrac{a}{c}")
    assert s2.ref_tokens == 7
    assert s2.edits == 1
    assert s2.substitutions == 1
    assert s2.deletions == 0
    assert s2.insertions == 0
    assert s2.exact is False
    assert s2.cer == pytest.approx(1 / 7)
    assert s2.content_tags == ("has_frac",)


def test_content_tags_detection():
    assert content_tags(r"\frac{\sqrt{x}}{2}") == ("has_frac", "has_sqrt")
    assert content_tags(r"\int_{0}^{1}xdx") == ("has_bigop",)
    assert content_tags(r"\prod_{i=1}^{n}a_{i}") == ("has_bigop",)
    assert content_tags(r"(\begin{matrix}1&2\\ 3&4\end{matrix})") == ("has_matrix",)
    assert content_tags("x+y=z") == ()


def test_micro_vs_macro_cer_and_subsets():
    # Hand-computed dataset of 4 formulas across q1..q4:
    # f1 (q1): ref "x+y" (3 tokens), pred "x+y" -> 0 edits, CER=0.0
    # f2 (q2): ref "\frac{a}{b}" (7 tokens), pred "\frac{a}{c}" -> 1 sub, CER=1/7
    # f3 (q3): ref "\sqrt{x}+1" (6 tokens), pred "\sqrt{x}" -> 2 dels, CER=2/6=1/3
    # f4 (q4): ref "\sum_{i}x_{i}" (10 tokens), pred "\sum_{i}x_{i}+0" -> 2 ins, CER=2/10=0.2
    scores = [
        score_formula("f1", "q1", "x+y", "x+y"),
        score_formula("f2", "q2", r"\frac{a}{b}", r"\frac{a}{c}"),
        score_formula("f3", "q3", r"\sqrt{x}+1", r"\sqrt{x}"),
        score_formula("f4", "q4", r"\sum_{i}x_{i}", r"\sum_{i}x_{i}+0"),
    ]
    subsets = compute_subset_metrics(scores)
    assert tuple(subsets.keys()) == ALL_SUBSETS

    # Overall: ref_tokens = 3+7+6+10 = 26, edits = 0+1+2+2 = 5 -> micro CER = 5/26
    all_m = subsets["all"]
    assert all_m.count == 4
    assert all_m.ref_tokens == 26
    assert all_m.edits == 5
    assert (all_m.substitutions, all_m.deletions, all_m.insertions) == (1, 2, 2)
    assert all_m.cer == pytest.approx(5 / 26)
    assert all_m.mean_cer == pytest.approx((0.0 + 1 / 7 + 2 / 6 + 2 / 10) / 4)
    assert all_m.exact == 1
    assert all_m.exprate == pytest.approx(0.25)

    # Short (q1 + q2): ref_tokens = 3+7 = 10, edits = 0+1 = 1 -> micro CER = 0.10, ExpRate = 0.5
    short_m = subsets["short"]
    assert short_m.count == 2
    assert short_m.cer == pytest.approx(1 / 10)
    assert short_m.exprate == pytest.approx(0.5)

    # Content subsets
    assert subsets["has_frac"].count == 1
    assert subsets["has_frac"].cer == pytest.approx(1 / 7)
    assert subsets["has_sqrt"].count == 1
    assert subsets["has_sqrt"].cer == pytest.approx(2 / 6)
    assert subsets["has_bigop"].count == 1
    assert subsets["has_bigop"].cer == pytest.approx(2 / 10)
    assert subsets["has_matrix"].count == 0
    assert subsets["has_matrix"].cer is None
    assert subsets["has_matrix"].exprate is None


def test_pairwise_intersection_comparison():
    human = [
        score_formula("f1", "q1", "a+b", "a+b"),  # 3 tok, 0 edits
        score_formula("f2", "q2", "x+y", "x-y"),  # 3 tok, 1 edit
        score_formula("f3", "q3", "a+b+c", "a+b+c"),  # only in human
    ]
    model = [
        score_formula("f1", "q1", "a+b", "a-b"),  # 3 tok, 1 edit
        score_formula("f2", "q2", "x+y", "x-z"),  # 3 tok, 2 edits
    ]
    pair = compare_systems_on_intersection(human, model, "human", "model")
    assert pair["intersection_count"] == 2
    all_sub = pair["subsets"]["all"]
    assert all_sub["count"] == 2
    assert all_sub["human"]["cer"] == pytest.approx(1 / 6)
    assert all_sub["model"]["cer"] == pytest.approx(3 / 6)
    assert all_sub["delta_cer"] == pytest.approx(2 / 6)
    assert all_sub["delta_exprate"] == pytest.approx(-0.5)


@pytest.mark.parametrize(
    "u,model_cer,short_finished,shuffled_cer,expected_outcome,expected_hr,expected_pass",
    [
        # 1. Judge unusable (U > 0.30 or missing) takes precedence even if model is bad/unfinished
        (0.31, 0.10, 1.00, 1.00, "judge_unusable", "sudac neupotrebljiv", False),
        (0.35, 0.90, 0.50, 1.00, "judge_unusable", "sudac neupotrebljiv", False),
        (None, 0.10, 1.00, 1.00, "judge_unusable", "sudac neupotrebljiv", False),
        # 2. Pass (U <= 0.30, M <= U + 0.25, short_finished >= 0.95, M <= 0.5 * S), exact boundaries
        (0.05, 0.20, 0.98, 0.90, "pass", "prolaz", True),
        (0.30, 0.55, 0.95, 1.10, "pass", "prolaz", True),
        (0.10, 0.35, 0.95, 0.70, "pass", "prolaz", True),
        # 3. Partial fail (M <= U + 0.45, with >= 1 pass condition unmet: CER, finished, or control)
        (0.10, 0.36, 0.99, 1.00, "partial_fail", "djelomičan pad", False),
        (0.10, 0.55, 0.95, 1.20, "partial_fail", "djelomičan pad", False),
        (0.10, 0.15, 0.94, 1.00, "partial_fail", "djelomičan pad", False),
        (0.10, 0.40, 0.90, 1.00, "partial_fail", "djelomičan pad", False),
        (0.10, 0.20, 1.00, 0.35, "partial_fail", "djelomičan pad", False),
        # 4. Full fail (ONLY when M > U + 0.45 or M is missing)
        (0.10, 0.56, 1.00, 1.20, "full_fail", "potpun pad", False),
        (0.10, None, 1.00, 1.00, "full_fail", "potpun pad", False),
    ],
)
def test_evaluate_pilot_gate_all_four_outcomes(
    u, model_cer, short_finished, shuffled_cer, expected_outcome, expected_hr, expected_pass
):
    from deepcursive.eval.controls import ExtendedPilotGateDecision, evaluate_extended_pilot_gate
    from deepcursive.eval.metrics import PilotGateDecision

    assert evaluate_pilot_gate is evaluate_extended_pilot_gate
    assert PilotGateDecision is ExtendedPilotGateDecision

    decision = evaluate_pilot_gate(u, model_cer, short_finished, shuffled_cer)
    assert decision.outcome == expected_outcome
    assert decision.outcome_hr == expected_hr
    assert decision.passed is expected_pass
    assert decision.finished_rate == decision.short_finished_rate


def test_aggregate_empty():
    m = aggregate_scores([])
    assert m.count == 0
    assert m.cer is None
    assert m.mean_cer is None
    assert m.exprate is None


def test_is_model_system_and_penalized_unsupported_score():
    assert is_model_system("model") is True
    assert is_model_system("model_best_of_4") is True
    assert is_model_system("human") is False
    assert is_model_system("mathtext") is False

    sc = penalized_unsupported_score("u1", "q2", r"\frac{a}{b}")
    assert sc.ref_tokens == 7
    assert sc.edits == 7
    assert sc.substitutions == 0
    assert sc.deletions == 7
    assert sc.insertions == 0
    assert sc.cer == pytest.approx(1.0)
    assert sc.exact is False
    assert sc.finished is False
    assert sc.pred_raw == ""
    assert sc.pred_canon == ""
    assert sc.content_tags == ("has_frac",)
