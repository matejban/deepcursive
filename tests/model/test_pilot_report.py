"""Unit and CLI tests for pilot evaluation controls (A7) and scripts/pilot_report.py."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from deepcursive.eval.controls import (
    SampleRecord,
    bootstrap_cer,
    bootstrap_cer_diff,
    build_pilot_report,
    evaluate_extended_pilot_gate,
    evaluate_seen_unseen,
    evaluate_shuffled_control,
    evaluate_synthetic_only_tokens,
    format_pilot_report_markdown,
    load_or_build_synthetic_tokens,
    load_or_build_train_index,
    random_derangement,
    read_inkml_label,
)
from deepcursive.eval.metrics import score_formula
from deepcursive.paths import REPO_ROOT


def _load_pilot_script():
    path = REPO_ROOT / "scripts" / "pilot_report.py"
    spec = importlib.util.spec_from_file_location("pilot_report_cli", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_sample_dict(
    sid: str,
    quartile: str,
    ref: str,
    pred: str,
    *,
    finished: bool | None = None,
) -> dict:
    sc = score_formula(sid, quartile, ref, pred, finished=finished)
    rec = sc.to_dict()
    rec["id"] = rec.pop("sample_id")
    rec["supported"] = True
    rec["unsupported_reason"] = None
    return rec


def _make_unsupported_dict(sid: str, quartile: str, ref: str, reason: str = "unknown_tokens") -> dict:
    return {
        "id": sid,
        "quartile": quartile,
        "supported": False,
        "unsupported_reason": reason,
        "ref_raw": ref,
    }


def _write_results_json(
    path: Path,
    systems_samples: dict[str, list[dict]],
    *,
    split: str = "valid",
    judge: str = "texteller",
) -> Path:
    systems: dict[str, dict] = {}
    num_formulas = 0
    for name, samples in systems_samples.items():
        num_formulas = max(num_formulas, len(samples))
        supported = sum(1 for s in samples if s.get("supported", True))
        systems[name] = {
            "available": True,
            "unavailable_reason": None,
            "total": len(samples),
            "supported": supported,
            "unsupported": len(samples) - supported,
            "support_rate": supported / len(samples) if samples else 0.0,
            "unsupported_reasons": {},
            "finished": None,
            "finished_total": None,
            "finished_rate": None,
            "same_judge_selection": False,
            "subsets": {},
            "samples": samples,
        }
    payload = {
        "config": {
            "set_path": "eval/formula_devset.txt",
            "split": split,
            "num_formulas": num_formulas,
            "judge": judge,
        },
        "systems": systems,
        "pairwise": [],
        "gate": None,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def _write_fake_splits(root: Path, train_labels: list[str], synth_labels: list[str]) -> Path:
    from .conftest import fake_strokes, inkml

    rng = np.random.default_rng(7)
    for split, labels in (("train", train_labels), ("synthetic", synth_labels)):
        sdir = root / split
        sdir.mkdir(parents=True, exist_ok=True)
        for i, lbl in enumerate(labels):
            (sdir / f"{split}_{i:03d}.inkml").write_text(
                inkml(lbl, fake_strokes("short", rng)), encoding="utf-8"
            )
    return root


# ---------------------------------------------------------------------------
# (a) Derangement & shuffled-label control
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n", [2, 3, 5, 50])
def test_random_derangement_no_fixed_points_and_reproducible(n: int):
    p1 = random_derangement(n, np.random.default_rng(0))
    p2 = random_derangement(n, np.random.default_rng(0))
    assert np.array_equal(p1, p2)
    assert sorted(p1.tolist()) == list(range(n))
    assert all(int(p1[i]) != i for i in range(n))


def test_random_derangement_rejects_small_n():
    with pytest.raises(ValueError):
        random_derangement(1, np.random.default_rng(0))


def test_shuffled_control_within_quartile_hand_computed():
    # Two disjoint formulas per quartile -> derangement within each quartile is the unique swap (0 <-> 1).
    # q1: "a" (1 tok) vs "b" (1 tok) -> exact preds give 0 actual edits, 1+1=2 shuffled edits (CER = 2/2 = 1.0)
    # q2: "x+y" (3 tok) vs "1-2" (3 tok) -> exact preds give 0 actual edits, 3+3=6 shuffled edits (CER = 6/6 = 1.0)
    # q3: "p+q+r" (5 tok) vs "u-v-w" (5 tok) -> exact preds give 0 actual edits, 5+5=10 shuffled edits
    # q4: "a+b+c+d" (7 tok) vs "1-2-3-4" (7 tok) -> 1 error on q4_0 ("a+b+c+e" -> 1 edit), exact on q4_1
    raw = [
        ("q1_0", "q1", "a", "a"),
        ("q1_1", "q1", "b", "b"),
        ("q2_0", "q2", "x+y", "x+y"),
        ("q2_1", "q2", "1-2", "1-2"),
        ("q3_0", "q3", "p+q+r", "p+q+r"),
        ("q3_1", "q3", "u-v-w", "u-v-w"),
        ("q4_0", "q4", "a+b+c+d", "a+b+c+e"),
        ("q4_1", "q4", "1-2-3-4", "1-2-3-4"),
    ]
    samples = []
    for sid, q, ref, pred in raw:
        sc = score_formula(sid, q, ref, pred)
        samples.append(
            SampleRecord(
                sample_id=sid,
                quartile=q,
                supported=True,
                ref_raw=ref,
                ref_canon=sc.ref_canon,
                pred_canon=sc.pred_canon,
                ref_tokens=sc.ref_tokens,
                edits=sc.edits,
                exact=sc.exact,
            )
        )

    res1 = evaluate_shuffled_control(samples, seed=0)
    res2 = evaluate_shuffled_control(list(reversed(samples)), seed=0)
    assert res1 == res2  # deterministic and independent of input order

    # Short (q1+q2): ref_tokens = 2 + 6 = 8, actual_edits = 0, shuffled_edits = 2 + 6 = 8
    assert res1.short.count == 4
    assert res1.short.shuffled_count == 4
    assert res1.short.actual_cer == pytest.approx(0.0)
    assert res1.short.shuffled_cer == pytest.approx(1.0)
    assert res1.short.ratio == pytest.approx(0.0)

    # All: ref_tokens = 2 + 6 + 10 + 14 = 32, actual_edits = 1, shuffled_edits = 2 + 6 + 10 + 14 = 32
    assert res1.all.count == 8
    assert res1.all.actual_cer == pytest.approx(1 / 32)
    assert res1.all.shuffled_cer == pytest.approx(1.0)
    assert res1.all.ratio == pytest.approx(1 / 32)
    assert res1.all.skipped_quartiles == ()


def test_shuffled_control_skips_singleton_quartile_gracefully():
    samples = [
        SampleRecord("a", "q1", True, "x", "x", "x", 1, 0, True),
        SampleRecord("b", "q1", True, "y", "y", "y", 1, 0, True),
        SampleRecord("c", "q4", True, "z+w", "z+w", "z+w", 3, 0, True),
    ]
    res = evaluate_shuffled_control(samples, seed=0)
    assert res.short.shuffled_cer == pytest.approx(1.0)
    assert res.all.skipped_quartiles == ("q4",)
    assert res.all.shuffled_count == 2


# ---------------------------------------------------------------------------
# (b) Formula-level bootstrap CIs
# ---------------------------------------------------------------------------


def test_bootstrap_cer_reproducible_and_paired_diff_on_intersection():
    human = [
        SampleRecord("f1", "q1", True, "a+b", "a+b", "a+b", 3, 0, True),
        SampleRecord("f2", "q1", True, "c+d", "c+d", "c+d", 3, 0, True),
        SampleRecord("f3", "q2", True, "x+y+z", "x+y+z", "x+y+w", 5, 1, False),
        SampleRecord("f4", "q2", True, "p+q", "p+q", "p+q", 3, 0, True),  # only supported by human
    ]
    model = [
        SampleRecord("f1", "q1", True, "a+b", "a+b", "a-b", 3, 1, False),
        SampleRecord("f2", "q1", True, "c+d", "c+d", "c-d", 3, 1, False),
        SampleRecord("f3", "q2", True, "x+y+z", "x+y+z", "x-y-w", 5, 3, False),
        SampleRecord("f4", "q2", False, "p+q"),  # unsupported
    ]

    ci_h1 = bootstrap_cer(human, n_boot=2000, seed=0)
    ci_h2 = bootstrap_cer(human, n_boot=2000, seed=0)
    assert ci_h1 == ci_h2
    assert ci_h1.count == 4
    assert ci_h1.cer == pytest.approx(1 / 14)
    assert 0.0 <= ci_h1.ci_low <= ci_h1.cer <= ci_h1.ci_high <= 1.0

    # Constant CER across all formulas collapses CI width to 0
    const = [
        SampleRecord(f"c{i}", "q1", True, "a+b", "a+b", "a-b", 3, 1, False) for i in range(10)
    ]
    ci_const = bootstrap_cer(const, n_boot=500, seed=0)
    assert ci_const.ci_low == pytest.approx(1 / 3)
    assert ci_const.ci_high == pytest.approx(1 / 3)

    # Paired difference on intersection (f1, f2, f3 only -> count == 3)
    diff = bootstrap_cer_diff(human, model, n_boot=2000, seed=0)
    assert diff.count == 3
    assert diff.cer_a == pytest.approx(1 / 11)
    assert diff.cer_b == pytest.approx(5 / 11)
    assert diff.delta == pytest.approx(4 / 11)
    # Model has strictly more edits on every formula in the intersection -> entire 95% CI > 0
    assert diff.ci_low is not None and diff.ci_low > 0.0
    assert diff.ci_low <= diff.delta <= diff.ci_high


# ---------------------------------------------------------------------------
# Fast InkML label reader & (c) seen/unseen + (d) synthetic-only tokens + cache
# ---------------------------------------------------------------------------


def test_read_inkml_label_handles_entities_empty_norm_and_fallback(tmp_path: Path):
    # Standard header with XML entities
    p1 = tmp_path / "m1.inkml"
    p1.write_text(
        '<ink xmlns="http://www.w3.org/2003/InkML">\n'
        '<annotation type="label">a &lt; b &amp; c</annotation>\n'
        '<annotation type="normalizedLabel">a&lt;b&amp;c</annotation>\n'
        '<trace id="0">0 0 0,1 1 1</trace>\n</ink>\n',
        encoding="utf-8",
    )
    assert read_inkml_label(p1) == "a<b&c"

    # Empty normalizedLabel falls back to raw label
    p2 = tmp_path / "m2.inkml"
    p2.write_text(
        '<ink xmlns="http://www.w3.org/2003/InkML">\n'
        '<annotation type="label">x+1</annotation>\n'
        '<annotation type="normalizedLabel"></annotation>\n'
        '<trace id="0">0 0 0</trace>\n</ink>\n',
        encoding="utf-8",
    )
    assert read_inkml_label(p2) == "x+1"

    # Annotation after trace forces full ElementTree fallback
    p3 = tmp_path / "m3.inkml"
    p3.write_text(
        '<ink xmlns="http://www.w3.org/2003/InkML">\n'
        '<trace id="0">0 0 0</trace>\n'
        '<annotation type="normalizedLabel">\\frac{1}{2}</annotation>\n</ink>\n',
        encoding="utf-8",
    )
    assert read_inkml_label(p3) == r"\frac{1}{2}"


def test_seen_unseen_and_synthetic_only_tokens_with_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    data_root = _write_fake_splits(
        tmp_path / "mathwriting",
        train_labels=[r"\dfrac{a}{b}", "x+y", "a+b"],
        synth_labels=[r"\beta+x", r"\pi+1", "a+b"],
    )
    cache_dir = tmp_path / "cache"

    # First call builds cache
    train_idx = load_or_build_train_index(data_root=data_root, cache_dir=cache_dir)
    assert train_idx.available is True
    assert train_idx.from_cache is False
    assert train_idx.cache_path is not None and train_idx.cache_path.is_file()
    assert train_idx.cache_path.parent == cache_dir

    synth_idx = load_or_build_synthetic_tokens(data_root=data_root, cache_dir=cache_dir)
    assert synth_idx.available is True
    assert synth_idx.from_cache is False
    assert synth_idx.cache_path is not None and synth_idx.cache_path.is_file()

    # Second call reads strictly from cache without re-opening InkML files
    import deepcursive.eval.controls as controls_mod

    monkeypatch.setattr(
        controls_mod,
        "read_inkml_label",
        lambda _p: (_ for _ in ()).throw(AssertionError("should have used cache")),
    )
    train_idx2 = load_or_build_train_index(data_root=data_root, cache_dir=cache_dir)
    synth_idx2 = load_or_build_synthetic_tokens(data_root=data_root, cache_dir=cache_dir)
    assert train_idx2.from_cache is True
    assert train_idx2.canonical_labels == train_idx.canonical_labels
    assert synth_idx2.from_cache is True
    assert synth_idx2.tokens == synth_idx.tokens

    # (c) Seen/unseen: \frac{a}{b} matches \dfrac{a}{b} via canonicalization!
    sc_seen = score_formula("s1", "q1", r"\frac{a}{b}", r"\frac{a}{b}")
    sc_unseen = score_formula("s2", "q2", r"\beta+x", r"\beta-x")
    sc_unseen_long = score_formula("s3", "q3", r"\pi+a+\gamma", r"\pi+a")
    recs = [
        SampleRecord("s1", "q1", True, sc_seen.ref_raw, sc_seen.ref_canon, sc_seen.pred_canon, sc_seen.ref_tokens, sc_seen.edits, sc_seen.exact),
        SampleRecord("s2", "q2", True, sc_unseen.ref_raw, sc_unseen.ref_canon, sc_unseen.pred_canon, sc_unseen.ref_tokens, sc_unseen.edits, sc_unseen.exact),
        SampleRecord("s3", "q3", True, sc_unseen_long.ref_raw, sc_unseen_long.ref_canon, sc_unseen_long.pred_canon, sc_unseen_long.ref_tokens, sc_unseen_long.edits, sc_unseen_long.exact),
    ]
    su = evaluate_seen_unseen(recs, train_idx2.canonical_labels)
    assert su.all.seen.count == 1 and su.all.seen.cer == pytest.approx(0.0)
    assert su.all.unseen.count == 2 and su.all.unseen.cer == pytest.approx((1 + 2) / (3 + 5))
    assert su.short.seen.count == 1 and su.short.unseen.count == 1

    # (d) Synthetic-only tokens in eval set: \beta (short) and \pi (long);
    # \frac (train only had \dfrac raw) and \gamma are OOV in raw tokenization
    eval_formulas = [
        ("s1", "q1", r"\frac{a}{b}"),
        ("s2", "q2", r"\beta+x"),
        ("s3", "q3", r"\pi+a+\gamma"),
    ]
    st = evaluate_synthetic_only_tokens(eval_formulas, train_idx2.tokens, synth_idx2.tokens)
    assert st.synthetic_only_token_count == 2
    assert st.synthetic_only_tokens == (r"\beta", r"\pi")
    assert st.formulas_with_synthetic_only_tokens == 2
    assert st.short_formulas_with_synthetic_only_tokens == 1
    assert st.oov_token_count == 2
    assert st.oov_tokens == (r"\frac", r"\gamma")
    assert st.formulas_with_oov_tokens == 2


def test_missing_dataset_skips_cleanly_without_creating_cache(tmp_path: Path):
    missing = tmp_path / "does_not_exist"
    cache_dir = tmp_path / "should_not_exist_cache"
    t = load_or_build_train_index(data_root=missing, cache_dir=cache_dir)
    s = load_or_build_synthetic_tokens(data_root=missing, cache_dir=cache_dir)
    assert t.available is False and t.reason
    assert s.available is False and s.reason
    assert not cache_dir.exists()


# ---------------------------------------------------------------------------
# (f) Extended A7 pilot gate — exhaustive & mutually exclusive truth table
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "u,m,fin,shuf,expected_outcome,expected_hr,expected_pass,expected_failed",
    [
        # 1. judge_unusable (U missing, NaN, or U > 0.30) — always takes precedence
        (None, 0.05, 1.00, 1.00, "judge_unusable", "sudac neupotrebljiv", False, ("judge_cer",)),
        (float("nan"), 0.05, 1.00, 1.00, "judge_unusable", "sudac neupotrebljiv", False, ("judge_cer",)),
        (0.3001, 0.05, 1.00, 1.00, "judge_unusable", "sudac neupotrebljiv", False, ("judge_cer",)),
        (0.40, 0.99, 0.10, 0.10, "judge_unusable", "sudac neupotrebljiv", False, ("judge_cer",)),
        # 2. pass — all 3 conditions met, including exact boundaries
        (0.05, 0.20, 0.98, 0.90, "pass", "prolaz", True, ()),
        (0.30, 0.55, 0.95, 1.10, "pass", "prolaz", True, ()),  # exact U=0.30, M=U+0.25, F=0.95, M=0.5*S
        (0.00, 0.25, 0.95, 0.50, "pass", "prolaz", True, ()),
        # 3. full_fail — M missing, NaN, or M > U + 0.45 (regardless of fin / shuf)
        (0.05, None, 1.00, 1.00, "full_fail", "potpun pad", False, ("model_cer", "shuffled_control")),
        (0.05, float("nan"), 1.00, 1.00, "full_fail", "potpun pad", False, ("model_cer", "shuffled_control")),
        (0.05, 0.501, 1.00, 1.20, "full_fail", "potpun pad", False, ("model_cer_full_fail",)),
        (0.05, 0.60, 0.80, 1.50, "full_fail", "potpun pad", False, ("model_cer_full_fail", "finished_rate")),
        (0.05, 0.60, 1.00, 1.00, "full_fail", "potpun pad", False, ("model_cer_full_fail", "shuffled_control")),
        (0.05, 0.60, 0.80, 1.00, "full_fail", "potpun pad", False, ("model_cer_full_fail", "finished_rate", "shuffled_control")),
        # 4. partial_fail — M <= U + 0.25, but finished < 95% and/or shuffled control failed
        (0.05, 0.20, 0.94, 1.00, "partial_fail", "djelomičan pad", False, ("finished_rate",)),
        (0.05, 0.20, None, 1.00, "partial_fail", "djelomičan pad", False, ("finished_rate",)),
        (0.05, 0.20, 0.99, 0.35, "partial_fail", "djelomičan pad", False, ("shuffled_control",)),
        (0.05, 0.20, 0.99, None, "partial_fail", "djelomičan pad", False, ("shuffled_control",)),
        (0.05, 0.20, 0.99, 0.00, "partial_fail", "djelomičan pad", False, ("shuffled_control",)),
        (0.05, 0.20, 0.90, 0.35, "partial_fail", "djelomičan pad", False, ("finished_rate", "shuffled_control")),
        # 5. partial_fail — U + 0.25 < M <= U + 0.45 (including exact M == U + 0.45)
        (0.05, 0.35, 0.98, 1.00, "partial_fail", "djelomičan pad", False, ("model_cer",)),
        (0.05, 0.50, 0.98, 1.00, "partial_fail", "djelomičan pad", False, ("model_cer",)),  # exact M=U+0.45, M=0.5*S
        (0.05, 0.35, 0.90, 1.00, "partial_fail", "djelomičan pad", False, ("model_cer", "finished_rate")),
        (0.05, 0.35, 0.98, 0.60, "partial_fail", "djelomičan pad", False, ("model_cer", "shuffled_control")),
        (0.05, 0.35, 0.90, 0.60, "partial_fail", "djelomičan pad", False, ("model_cer", "finished_rate", "shuffled_control")),
    ],
)
def test_extended_pilot_gate_truth_table(
    u, m, fin, shuf, expected_outcome, expected_hr, expected_pass, expected_failed
):
    decision = evaluate_extended_pilot_gate(u, m, fin, shuf)
    assert decision.outcome == expected_outcome
    assert decision.outcome_hr == expected_hr
    assert decision.passed is expected_pass
    assert decision.failed_conditions == expected_failed
    if expected_pass:
        assert decision.failed_details_hr == ()
    else:
        assert len(decision.failed_details_hr) == len(expected_failed)


def test_extended_pilot_gate_exhaustive_and_mutually_exclusive_grid():
    u_vals = [None, 0.0, 0.10, 0.30, 0.35]
    m_vals = [None, 0.0, 0.20, 0.35, 0.50, 0.70, 0.90]
    f_vals = [None, 0.0, 0.90, 0.95, 1.0]
    s_vals = [None, 0.0, 0.30, 0.80, 1.50]
    valid_outcomes = {"judge_unusable", "pass", "partial_fail", "full_fail"}

    seen_outcomes: set[str] = set()
    for u in u_vals:
        for m in m_vals:
            for fin in f_vals:
                for shuf in s_vals:
                    d = evaluate_extended_pilot_gate(u, m, fin, shuf)
                    assert d.outcome in valid_outcomes
                    seen_outcomes.add(d.outcome)
                    assert d.passed is (d.outcome == "pass")
                    assert (len(d.failed_conditions) == 0) is (d.outcome == "pass")

                    # Independent mutually exclusive partition predicates
                    is_unusable = u is None or u > 0.30 + 1e-12
                    is_full_fail = (not is_unusable) and (m is None or m > u + 0.45 + 1e-12)
                    is_pass = (
                        (not is_unusable)
                        and (m is not None and m <= u + 0.25 + 1e-12)
                        and (fin is not None and fin >= 0.95 - 1e-12)
                        and (shuf is not None and shuf > 0.0 and m <= 0.50 * shuf + 1e-12)
                    )
                    is_partial = (not is_unusable) and (not is_full_fail) and (not is_pass)

                    matches = [is_unusable, is_full_fail, is_pass, is_partial]
                    assert sum(matches) == 1
                    expected = ["judge_unusable", "full_fail", "pass", "partial_fail"][matches.index(True)]
                    assert d.outcome == expected

    assert seen_outcomes == valid_outcomes


# ---------------------------------------------------------------------------
# Short-only finished rate & unfinished samples entering CER
# ---------------------------------------------------------------------------


def test_short_finished_rate_ignores_long_unfinished_and_unfinished_enters_cer(tmp_path: Path):
    # 4 short formulas (q1, q2) and 4 long formulas (q3, q4).
    # All short formulas finish (100%), all long formulas fail to finish (0%).
    # Extended gate uses SHORT finished rate -> must PASS!
    base_formulas = [
        ("s0", "q1", "a"),
        ("s1", "q1", "b"),
        ("s2", "q2", "x+y"),
        ("s3", "q2", "1-2"),
        ("l0", "q3", "p+q+r"),
        ("l1", "q3", "u-v-w"),
        ("l2", "q4", "a+b+c+d"),
        ("l3", "q4", "1-2-3-4"),
    ]
    human_samples = [_make_sample_dict(sid, q, ref, ref, finished=None) for sid, q, ref in base_formulas]
    model_samples = [
        _make_sample_dict(sid, q, ref, ref, finished=(q in ("q1", "q2")))
        for sid, q, ref in base_formulas
    ]
    res_path = _write_results_json(
        tmp_path / "results_pass.json", {"human": human_samples, "model": model_samples}
    )
    report, gate = build_pilot_report(
        final_path=res_path, data_root=tmp_path / "missing", n_boot=200, seed=0
    )
    assert gate is not None
    assert report["final"]["systems"]["model"]["finished"]["all"]["rate"] == pytest.approx(0.5)
    assert report["final"]["systems"]["model"]["finished"]["short"]["rate"] == pytest.approx(1.0)
    assert gate.outcome == "pass"

    # Now make 1 of 4 short formulas unfinished with wrong pred ("z" for "1-2" -> 3 edits):
    # short_finished_rate = 3/4 = 0.75 < 0.95 AND unfinished sample's 3 edits MUST enter short CER (3/8 = 0.375)
    model_samples_unfin = [
        _make_sample_dict(
            sid,
            q,
            ref,
            "z" if sid == "s3" else ref,
            finished=(False if sid == "s3" else True),
        )
        for sid, q, ref in base_formulas
    ]
    res_path2 = _write_results_json(
        tmp_path / "results_partial.json", {"human": human_samples, "model": model_samples_unfin}
    )
    report2, gate2 = build_pilot_report(
        final_path=res_path2, data_root=tmp_path / "missing", n_boot=200, seed=0
    )
    assert gate2 is not None
    assert gate2.model_short_cer == pytest.approx(3 / 8)
    assert gate2.short_finished_rate == pytest.approx(0.75)
    assert gate2.outcome == "partial_fail"
    assert "model_cer" in gate2.failed_conditions
    assert "finished_rate" in gate2.failed_conditions


# ---------------------------------------------------------------------------
# CLI end-to-end tests: --final, --gate, --human, --step, missing dataset
# ---------------------------------------------------------------------------


def test_pilot_report_cli_final_gate_and_outputs(tmp_path: Path):
    cli = _load_pilot_script()
    data_root = _write_fake_splits(
        tmp_path / "mw",
        train_labels=["a", "x+y", "1-2", "p+q+r", "u-v-w"],
        synth_labels=[r"\beta", "1-2", "u-v-w"],
    )
    cache_dir = tmp_path / "cache"

    formulas = [
        ("s0", "q1", "a"),
        ("s1", "q1", r"\beta"),
        ("s2", "q2", "x+y"),
        ("s3", "q2", "1-2"),
        ("l0", "q3", "p+q+r"),
        ("l1", "q3", "u-v-w"),
        ("l2", "q4", "a+b+c+d"),
        ("l3", "q4", "1-2-3-4"),
    ]
    human_samples = [_make_sample_dict(sid, q, ref, ref) for sid, q, ref in formulas]
    model_pass = [_make_sample_dict(sid, q, ref, ref, finished=True) for sid, q, ref in formulas]
    model_partial = [
        _make_sample_dict(sid, q, ref, ref, finished=(sid != "s0")) for sid, q, ref in formulas
    ]
    model_full_fail = [
        _make_sample_dict(sid, q, ref, "", finished=True) for sid, q, ref in formulas
    ]

    # Case 1: pass -> exit code 0
    p_pass = _write_results_json(
        tmp_path / "pass.json", {"human": human_samples, "model": model_pass}
    )
    out_pass = tmp_path / "out_pass"
    rc = cli.main(
        [
            "--final",
            str(p_pass),
            "--out",
            str(out_pass),
            "--data-root",
            str(data_root),
            "--cache-dir",
            str(cache_dir),
            "--bootstrap",
            "200",
            "--gate",
        ]
    )
    assert rc == 0
    md_text = (out_pass / "pilot_report.md").read_text(encoding="utf-8")
    js_data = json.loads((out_pass / "pilot_report.json").read_text(encoding="utf-8"))
    assert "# Izvještaj pilota" in md_text
    assert "## Intervali pouzdanosti za CER (bootstrap 95 %)" in md_text
    assert "## Kontrola s izmiješanim oznakama" in md_text
    assert "## Viđene i neviđene oznake (MathWriting train)" in md_text
    assert "## Tokeni samo u sintetici" in md_text
    assert "## Prošireni uvjet za nastavak pilota" in md_text
    assert "**prolaz**" in md_text
    assert js_data["gate"]["outcome"] == "pass"
    assert js_data["final"]["synthetic_only_tokens"]["synthetic_only_tokens"] == [r"\beta"]

    # Case 2: partial_fail (CER=0, but short finished = 75% < 95%) -> exit code 1
    p_part = _write_results_json(
        tmp_path / "partial.json", {"human": human_samples, "model": model_partial}
    )
    out_part = tmp_path / "out_part"
    rc_part = cli.main(
        [
            "--final",
            str(p_part),
            "--out",
            str(out_part),
            "--data-root",
            str(tmp_path / "no_dataset"),
            "--bootstrap",
            "200",
            "--gate",
        ]
    )
    assert rc_part == 1
    part_md = (out_part / "pilot_report.md").read_text(encoding="utf-8")
    assert "**djelomičan pad**" in part_md
    assert "Neispunjeni uvjeti:" in part_md
    assert "Preskočeno:" in part_md

    # Case 3: full_fail (CER=1.0 > U+0.45) -> exit code 1
    p_ff = _write_results_json(
        tmp_path / "ff.json", {"human": human_samples, "model": model_full_fail}
    )
    rc_ff = cli.main(
        [
            "--final",
            str(p_ff),
            "--out",
            str(tmp_path / "out_ff"),
            "--data-root",
            str(tmp_path / "no_dataset"),
            "--bootstrap",
            "200",
            "--gate",
        ]
    )
    assert rc_ff == 1

    # Case 4: split --final (model only) + --human (human only) -> exit code 0
    p_model_only = _write_results_json(tmp_path / "model_only.json", {"model": model_pass})
    p_human_only = _write_results_json(tmp_path / "human_only.json", {"human": human_samples})
    rc_split = cli.main(
        [
            "--final",
            str(p_model_only),
            "--human",
            str(p_human_only),
            "--out",
            str(tmp_path / "out_split"),
            "--data-root",
            str(tmp_path / "no_dataset"),
            "--bootstrap",
            "200",
            "--gate",
        ]
    )
    assert rc_split == 0

    # Case 5: --gate on human-only file (no model) -> exit code 1
    rc_no_model = cli.main(
        [
            "--final",
            str(p_human_only),
            "--out",
            str(tmp_path / "out_no_model"),
            "--data-root",
            str(tmp_path / "no_dataset"),
            "--bootstrap",
            "200",
            "--gate",
        ]
    )
    assert rc_no_model == 1


def test_pilot_report_cli_step_progression_table(tmp_path: Path):
    cli = _load_pilot_script()
    formulas = [
        ("s0", "q1", "a"),
        ("s1", "q1", "b"),
        ("s2", "q2", "x+y"),
        ("s3", "q2", "1-2"),
        ("l0", "q3", "p+q+r"),
        ("l1", "q4", "a+b+c+d"),
    ]
    # Step 5000: all wrong, 50% finished on short
    s5 = _write_results_json(
        tmp_path / "step5000.json",
        {
            "model": [
                _make_sample_dict(sid, q, ref, "z", finished=(sid in ("s0", "s2")))
                for sid, q, ref in formulas
            ]
        },
    )
    # Step 10000: 3/4 short exact, 100% finished
    s10 = _write_results_json(
        tmp_path / "step10000.json",
        {
            "model": [
                _make_sample_dict(sid, q, ref, ("z" if sid == "s3" else ref), finished=True)
                for sid, q, ref in formulas
            ]
        },
    )
    # Step 12000: all exact, 100% finished, 1 unsupported long formula
    s12 = _write_results_json(
        tmp_path / "step12000.json",
        {
            "model": [
                (
                    _make_unsupported_dict(sid, q, ref)
                    if sid == "l1"
                    else _make_sample_dict(sid, q, ref, ref, finished=True)
                )
                for sid, q, ref in formulas
            ]
        },
    )

    out_dir = tmp_path / "steps_out"
    # Pass out of order to verify numeric sorting
    rc = cli.main(
        [
            "--step",
            f"12000={s12}",
            "--step",
            f"5000={s5}",
            "--step",
            f"10000={s10}",
            "--out",
            str(out_dir),
        ]
    )
    assert rc == 0
    data = json.loads((out_dir / "pilot_report.json").read_text(encoding="utf-8"))
    steps = data["steps"]
    assert [row["step"] for row in steps] == [5000, 10000, 12000]
    assert steps[0]["short_finished_rate"] == pytest.approx(0.5)
    assert steps[1]["short_cer"] == pytest.approx(3 / 8)
    assert steps[2]["short_cer"] == pytest.approx(0.0)
    assert steps[2]["short_finished_rate"] == pytest.approx(1.0)
    assert steps[2]["supported"] == 5 and steps[2]["total"] == 6
    assert steps[2]["support_rate"] == pytest.approx(5 / 6)
    # Unsupported long formula l1 ("a+b+c+d", 7 tokens) counts as CER=1 (7 deletions) & unfinished!
    # Total ref tokens = 1 + 1 + 3 + 3 + 5 + 7 = 20 -> all_cer = 7/20, all_finished = 5/6, all_exprate = 5/6
    assert steps[2]["all_cer"] == pytest.approx(7 / 20)
    assert steps[2]["all_finished_rate"] == pytest.approx(5 / 6)
    assert steps[2]["all_exprate"] == pytest.approx(5 / 6)

    md = (out_dir / "pilot_report.md").read_text(encoding="utf-8")
    assert "## CER po koracima" in md
    assert "| 5000 |" in md and "| 10000 |" in md and "| 12000 |" in md
    assert md.index("| 5000 |") < md.index("| 10000 |") < md.index("| 12000 |")


def test_pilot_report_handles_older_minimal_sample_schema(tmp_path: Path):
    # Minimal fields only (as written by earlier eval_legibility.py): no 'edits'/'ref_tokens'/'exact'
    payload = {
        "config": {"split": "valid", "num_formulas": 4},
        "systems": {
            "human": {
                "available": True,
                "samples": [
                    {"id": "a", "quartile": "q1", "supported": True, "ref_raw": "x", "pred_raw": "x"},
                    {"id": "b", "quartile": "q1", "supported": True, "ref_raw": "y", "pred_raw": "y"},
                    {"id": "c", "quartile": "q2", "supported": True, "ref_raw": "a+b", "pred_raw": "a-b"},
                    {"id": "d", "quartile": "q2", "supported": True, "ref_raw": "1+2", "pred_raw": "1+2"},
                ],
            }
        },
    }
    p = tmp_path / "old_results.json"
    p.write_text(json.dumps(payload), encoding="utf-8")
    report, gate = build_pilot_report(final_path=p, data_root=tmp_path / "no_data", n_boot=100, seed=0)
    assert gate is None
    h = report["final"]["systems"]["human"]
    assert h["metrics"]["short"]["cer"] == pytest.approx(1 / 8)
    assert h["shuffled_control"]["short"]["shuffled_cer"] is not None
    md = format_pilot_report_markdown(report)
    assert "| `human` |" in md


def test_pilot_report_human_mismatched_ids_or_quartiles_fails(tmp_path: Path):
    cli = _load_pilot_script()
    model_samples = [
        _make_sample_dict("a", "q1", "x", "x", finished=True),
        _make_sample_dict("b", "q1", "y", "y", finished=True),
        _make_sample_dict("c", "q2", "a+b", "a+b", finished=True),
        _make_sample_dict("d", "q2", "1+2", "1+2", finished=True),
    ]
    human_different_id = [
        _make_sample_dict("a", "q1", "x", "x"),
        _make_sample_dict("b", "q1", "y", "y"),
        _make_sample_dict("c", "q2", "a+b", "a+b"),
        _make_sample_dict("DIFFERENT", "q2", "1+2", "1+2"),
    ]
    human_different_quartile = [
        _make_sample_dict("a", "q1", "x", "x"),
        _make_sample_dict("b", "q1", "y", "y"),
        _make_sample_dict("c", "q2", "a+b", "a+b"),
        _make_sample_dict("d", "q3", "1+2", "1+2"),  # wrong quartile
    ]
    p_model = _write_results_json(tmp_path / "m.json", {"model": model_samples})
    p_h_id = _write_results_json(tmp_path / "h_id.json", {"human": human_different_id})
    p_h_q = _write_results_json(tmp_path / "h_q.json", {"human": human_different_quartile})

    with pytest.raises(ValueError, match="Formula set mismatch"):
        build_pilot_report(final_path=p_model, human_path=p_h_id, data_root=tmp_path / "no_mw", n_boot=50)

    rc = cli.main(
        [
            "--final", str(p_model),
            "--human", str(p_h_id),
            "--out", str(tmp_path / "out_err"),
            "--data-root", str(tmp_path / "no_mw"),
            "--bootstrap", "50",
            "--gate",
        ]
    )
    assert rc == 2

    with pytest.raises(ValueError, match="Quartile mismatch"):
        build_pilot_report(final_path=p_model, human_path=p_h_q, data_root=tmp_path / "no_mw", n_boot=50)


def test_pilot_report_rescores_from_raw_ignoring_stale_precomputed_fields(tmp_path: Path):
    """pilot_report must recompute canonicalization, edits, CER, and finished strictly from raw fields."""
    # Craft a results.json mimicking an older worktree with stale/wrong cached fields:
    # - s0: \mathcal{L} vs L (stale cached edits=0, exact=True; current latexnorm keeps \mathcal{L} != L -> 3 edits!)
    # - s1: \overset{ab}{c} vs \overset{a}{bc} (stale cached edits=0, exact=True; current keeps braces -> 2 edits!)
    # - s2: x+1 vs \kern2pt x+1 (stale cached pred_canon="ptx+1", edits=2, exact=False; current drops \kern2pt -> 0 edits!)
    # - s3: unsupported minimal record (no ref_canon/edits/finished in JSON -> penalized as 3 deletions & unfinished!)
    stale_model_samples = [
        {
            "id": "s0",
            "quartile": "q1",
            "supported": True,
            "ref_raw": r"\mathcal{L}",
            "ref_canon": "L",
            "pred_raw": "L",
            "pred_canon": "L",
            "ref_tokens": 1,
            "edits": 0,
            "exact": True,
            "finished": True,
        },
        {
            "id": "s1",
            "quartile": "q1",
            "supported": True,
            "ref_raw": r"\overset{ab}{c}",
            "ref_canon": r"\overset abc",
            "pred_raw": r"\overset{a}{bc}",
            "pred_canon": r"\overset abc",
            "ref_tokens": 4,
            "edits": 0,
            "exact": True,
            "finished": True,
        },
        {
            "id": "s2",
            "quartile": "q2",
            "supported": True,
            "ref_raw": "x+1",
            "ref_canon": "x+1",
            "pred_raw": r"\kern2pt x+1",
            "pred_canon": "ptx+1",
            "ref_tokens": 3,
            "edits": 2,
            "exact": False,
            "finished": True,
        },
        {
            "id": "s3",
            "quartile": "q2",
            "supported": False,
            "unsupported_reason": "unknown_tokens: \\foo",
            "ref_raw": "a+b",
        },
    ]
    stale_human_samples = [
        {
            "id": "s0",
            "quartile": "q1",
            "supported": True,
            "ref_raw": r"\mathcal{L}",
            "ref_canon": "L",
            "pred_raw": r"\mathcal{L}",
            "pred_canon": "L",
            "ref_tokens": 1,
            "edits": 99,  # blatantly bogus stale value, must be ignored!
            "exact": False,
        },
        {
            "id": "s1",
            "quartile": "q1",
            "supported": True,
            "ref_raw": r"\overset{ab}{c}",
            "ref_canon": "bogus",
            "pred_raw": r"\overset{ab}{c}",
            "pred_canon": "bogus",
            "ref_tokens": 99,
            "edits": 99,
            "exact": False,
        },
        {
            "id": "s2",
            "quartile": "q2",
            "supported": True,
            "ref_raw": "x+1",
            "ref_canon": "x+1",
            "pred_raw": r"\mkern3mu x+1",
            "pred_canon": "mux+1",
            "ref_tokens": 3,
            "edits": 2,
            "exact": False,
        },
        {
            "id": "s3",
            "quartile": "q2",
            "supported": True,
            "ref_raw": "a+b",
            "ref_canon": "a+b",
            "pred_raw": "a+b",
            "pred_canon": "a+b",
            "ref_tokens": 3,
            "edits": 5,
            "exact": False,
        },
    ]
    p = _write_results_json(
        tmp_path / "stale.json",
        {"human": stale_human_samples, "model": stale_model_samples},
    )
    report, gate = build_pilot_report(
        final_path=p,
        steps=[(12000, p)],
        data_root=tmp_path / "no_mw",
        n_boot=100,
        seed=0,
    )

    # Expected fresh scores from current latexnorm:
    # s0: \mathcal{L} = [\mathcal, {, L, }] (4 tok) vs [L] -> 3 deletions
    # s1: \overset{ab}{c} = [\overset, {, a, b, }, {, c, }] (8 tok) vs [\overset, {, a, }, {, b, c, }] -> 2 edits (del b, ins b)
    # s2: x+1 (3 tok) vs x+1 (after dropping \kern2pt) -> 0 edits, exact=True
    # s3: unsupported a+b (3 tok) -> penalized as 3 deletions, exact=False, finished=False
    # Total ref_tokens = 4 + 8 + 3 + 3 = 18; model edits = 3 + 2 + 0 + 3 = 8; model exact = 1/4
    h = report["final"]["systems"]["human"]
    m = report["final"]["systems"]["model"]
    assert h["metrics"]["short"]["ref_tokens"] == 18
    assert h["metrics"]["short"]["edits"] == 0
    assert h["metrics"]["short"]["cer"] == pytest.approx(0.0)
    assert h["metrics"]["short"]["exprate"] == pytest.approx(1.0)

    assert m["metrics"]["short"]["ref_tokens"] == 18
    assert m["metrics"]["short"]["edits"] == 8
    assert m["metrics"]["short"]["cer"] == pytest.approx(8 / 18)
    assert m["metrics"]["short"]["exprate"] == pytest.approx(1 / 4)
    assert m["finished"]["short"]["done"] == 3
    assert m["finished"]["short"]["total"] == 4
    assert m["finished"]["short"]["rate"] == pytest.approx(0.75)
    assert m["support"]["short"]["rate"] == pytest.approx(0.75)

    # Step summary also rescored identically from raw
    step_row = report["steps"][0]
    assert step_row["short_cer"] == pytest.approx(8 / 18)
    assert step_row["short_finished_rate"] == pytest.approx(0.75)
    assert step_row["support_rate"] == pytest.approx(0.75)

    assert gate is not None
    assert gate.human_short_cer == pytest.approx(0.0)
    assert gate.model_short_cer == pytest.approx(8 / 18)
    assert gate.short_finished_rate == pytest.approx(0.75)
    assert gate.outcome == "partial_fail"
