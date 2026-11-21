"""Unit tests for the coverage benchmark (fake judge, no dataset required)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest
import torch

from deepcursive.bench import (
    REASON_JUDGE_BLIND,
    REASON_MISREAD,
    REASON_OUT_OF_VOCAB,
    REASON_UNSUPPORTED,
    TextJudge,
    bench_canonicalize,
    classify_failure_reason,
    format_bench_report_markdown,
    formula_frequency_weight,
    load_formulas_tsv,
    load_symbols_tsv,
    load_text_tsv,
    parse_parts_spec,
    parse_system_spec,
    reliable_threshold,
    rewrite_for_model,
    run_benchmark,
    symbol_alone_matched,
    symbol_frequency_weight,
    symbol_matched_in_carrier,
)
from deepcursive.eval.judges import FakeJudge
from deepcursive.model.inkcode import EOS as INK_EOS, InkCodec
from deepcursive.model.latex_tokens import LatexVocab
from deepcursive.model.net import InkTransformer, ModelConfig
from deepcursive.paths import REPO_ROOT


def _load_bench_script():
    path = REPO_ROOT / "scripts" / "bench.py"
    spec = importlib.util.spec_from_file_location("bench_cli", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_tiny_checkpoint(path: Path, labels: list[str]) -> Path:
    codec = InkCodec()
    vocab = LatexVocab.build(labels)
    cfg = ModelConfig(
        ink_vocab=codec.vocab_size,
        latex_vocab=len(vocab),
        d_model=32,
        n_heads=2,
        enc_layers=1,
        dec_layers=1,
        max_latex_len=64,
        max_ink_len=32,
    )
    torch.manual_seed(0)
    model = InkTransformer(cfg, codec)
    with torch.no_grad():
        model.head.weight.zero_()
        model.head.bias.zero_()
        # Emit valid pen-down move tokens so decoded strokes are always non-empty
        model.head.bias[codec.step_offset] = 50.0
    torch.save(
        {
            "model": model.state_dict(),
            "model_config": cfg.to_dict(),
            "codec": codec.to_config(),
            "latex_vocab": vocab.tokens,
            "state": {"step": 10, "epoch": 1, "best_val_loss": 1.0},
        },
        path,
    )
    return path


def test_tsv_loading_counts_and_fields():
    syms = load_symbols_tsv()
    assert len(syms) == 365
    assert syms[0].id == "sym-dig-001"
    assert syms[0].latex == "0"
    assert syms[0].carrier == "x = 10 - y"

    forms = load_formulas_tsv()
    assert len(forms) == 262
    assert [sum(1 for f in forms if f.level == lvl) for lvl in (1, 2, 3, 4)] == [97, 55, 60, 50]

    hr = load_text_tsv(REPO_ROOT / "bench" / "text_hr.tsv", lang="hr")
    en = load_text_tsv(REPO_ROOT / "bench" / "text_en.tsv", lang="en")
    assert len(hr) == 450
    assert len(en) == 310
    # Verify double-quote row was not swallowed by CSV quoting
    q_hr = next(item for item in hr if item.id == "hr-punct-020")
    assert q_hr.text == '"'


def test_pass_thresholds_and_symbol_alignment():
    assert reliable_threshold(5) == 4
    assert reliable_threshold(2) == 2
    assert reliable_threshold(1) == 1

    # Target symbol matched at right position in carrier despite surrounding edit error
    assert symbol_matched_in_carrier(r"\alpha", r"2 \alpha + 1", r"3 \alpha + 1")
    # Target symbol replaced by another symbol -> False
    assert not symbol_matched_in_carrier(r"\alpha", r"2 \alpha + 1", r"2 \beta + 1")
    # Calligraphic \mathcal{A} read as plain A -> must fail!
    assert not symbol_matched_in_carrier(r"\mathcal{A}", r"x \in \mathcal{A}", r"x \in A")
    assert symbol_matched_in_carrier(r"\mathcal{A}", r"x \in \mathcal{A}", r"x \in \mathcal{A}")
    # Prime with different base letter in carrier (sym-acc-013: a' in f'(x)=0)
    assert symbol_matched_in_carrier("a'", "f' ( x ) = 0", r"f^{\prime}(x)=0")
    assert not symbol_matched_in_carrier("a'", "f' ( x ) = 0", "f(x)=0")

    # Standalone symbol confusable groups
    assert symbol_alone_matched("0", "O")
    assert symbol_alone_matched("1", "l")
    assert symbol_alone_matched("x", r"\times")
    assert not symbol_alone_matched("a", "b")


def test_rewrite_for_model():
    assert rewrite_for_model(r"\lim_{x \to 0} \sin x") == r"l i m _ { x \rightarrow 0 } s i n x"
    assert rewrite_for_model(r"\begin{pmatrix} a & b \\ c & d \end{pmatrix}") == (
        r"( \begin{matrix} a & b \\ c & d \end{matrix} )"
    )
    assert rewrite_for_model(r"f'' ( x )") == r"f ^ { \prime \prime } ( x )"
    assert rewrite_for_model(r"\mathrm{d} x") == "d x"
    assert rewrite_for_model(r"x = 1 \text{ ako } y > 0") == "x = 1 a k o y > 0"
    # Semantic font/operator commands MUST NOT be stripped into plain variables
    assert r"\mathbf" in rewrite_for_model(r"\mathbf{x}")
    assert rewrite_for_model(r"\mathbf{x}") != "x"
    assert r"\mathit" in rewrite_for_model(r"\mathit{x}")
    assert rewrite_for_model(r"\mathit{x}") != "x"
    assert r"\operatorname" in rewrite_for_model(r"\operatorname{rang} A")
    assert r"\mathcal" in rewrite_for_model(r"\mathcal{A}")
    assert r"\mathfrak" in rewrite_for_model(r"\mathfrak{g}")


def test_failure_reasons_classification():
    # 1) Unsupported (renderer outline or rejected)
    st, r = classify_failure_reason(
        supported=False,
        failure_kind="unsupported",
        latex=r"\oslash",
        renderer_how="outline",
        is_renderer_system=True,
        print_cal_entry=None,
        human_token_cal={},
        target_tokens=[r"\oslash"],
    )
    assert st == "unsupported" and r == REASON_UNSUPPORTED

    # 2) Out of vocabulary (model)
    st, r = classify_failure_reason(
        supported=False,
        failure_kind="out_of_vocab",
        latex=r"\binom{n}{k}",
        renderer_how="bank",
        is_renderer_system=False,
        print_cal_entry=None,
        human_token_cal={},
        target_tokens=[r"\binom"],
    )
    assert st == "out_of_vocab" and r == REASON_OUT_OF_VOCAB

    # 3) Judge blind (fails on print without font substitution AND fails/absent on human)
    st, r = classify_failure_reason(
        supported=True,
        failure_kind=None,
        latex=r"\triangleq",
        renderer_how="bank",
        is_renderer_system=False,
        print_cal_entry={"passed": False, "font_substituted": False},
        human_token_cal={r"\triangleq": {"hits": 0, "total": 3, "accuracy": 0.0}},
        target_tokens=[r"\triangleq"],
    )
    assert st == "judge_blind" and r == REASON_JUDGE_BLIND

    # 4) Misread when print passes or human accuracy >= 50% or renderer did lookalike substitution
    st, r = classify_failure_reason(
        supported=True,
        failure_kind=None,
        latex=r"\alpha",
        renderer_how="bank",
        is_renderer_system=False,
        print_cal_entry={"passed": True, "font_substituted": False},
        human_token_cal={r"\alpha": {"hits": 10, "total": 10, "accuracy": 1.0}},
        target_tokens=[r"\alpha"],
    )
    assert st == "misread" and r == REASON_MISREAD

    st_sub, r_sub = classify_failure_reason(
        supported=True,
        failure_kind=None,
        latex=r"\mathcal{A}",
        renderer_how="bank",
        is_renderer_system=True,
        print_cal_entry={"passed": False, "font_substituted": True},
        human_token_cal={},
        target_tokens=[r"\mathcal", "A"],
    )
    assert st_sub == "misread" and r_sub == REASON_MISREAD

    # 5) Print passed on at least one seed (possible=True) -> judge is NOT blind -> misread
    st_pos, r_pos = classify_failure_reason(
        supported=True,
        failure_kind=None,
        latex=r"\zeta",
        renderer_how="bank",
        is_renderer_system=True,
        print_cal_entry={"passed": False, "possible": True, "supported": True, "font_substituted": False},
        human_token_cal={},
        target_tokens=[r"\zeta"],
    )
    assert st_pos == "misread" and r_pos == REASON_MISREAD

    # 6) Print did not support the item (supported=False) and human has no data -> misread (not judge_blind)
    st_unsup, r_unsup = classify_failure_reason(
        supported=True,
        failure_kind=None,
        latex=r"\begin{aligned} a & = b \end{aligned}",
        renderer_how="unsupported",
        is_renderer_system=False,
        print_cal_entry={"passed": False, "possible": False, "supported": False, "font_substituted": False},
        human_token_cal={},
        target_tokens=["a", "=", "b"],
    )
    assert st_unsup == "misread" and r_unsup == REASON_MISREAD


def test_bench_script_on_5_items_with_fake_judge(tmp_path: Path, synthetic_bank):
    cli = _load_bench_script()
    out_dir = tmp_path / "bench_print"
    cache_dir = tmp_path / "cache"

    # First 5 symbols (0..4) and first 5 formulas across 5 seeds -> 5*5 + 5*5 = 50 judge calls
    syms5 = load_symbols_tsv(limit=5)
    forms5 = load_formulas_tsv(limit=5)

    # Make sym 0 pass 5/5, sym 1 pass 4/5 (passes reliable!), sym 2 pass 3/5 (fails, possible=True),
    # sym 3 pass 1/5 (fails, possible=True), sym 4 pass 0/5 (fails, possible=False -> judge_blind)
    sym_responses: list[str] = []
    pass_counts = [5, 4, 3, 1, 0]
    for item, k_pass in zip(syms5, pass_counts):
        for s_idx in range(5):
            if s_idx < k_pass:
                sym_responses.append(item.carrier)
            else:
                sym_responses.append("z = 999")

    # For 5 formulas across 5 seeds: first 3 pass 4/5, last 2 pass 0/5
    form_responses: list[str] = []
    f_pass_counts = [5, 4, 4, 2, 0]
    for item, k_pass in zip(forms5, f_pass_counts):
        for s_idx in range(5):
            if s_idx < k_pass:
                form_responses.append(item.latex)
            else:
                form_responses.append("z")

    judge = FakeJudge(sym_responses + form_responses, name="fake")
    rc = cli.main(
        [
            "--system",
            "print",
            "--parts",
            "symbols,formulas,text",
            "--out",
            str(out_dir),
            "--seeds",
            "0",
            "1",
            "2",
            "3",
            "4",
            "--limit",
            "5",
        ],
        judge=judge,
        bank=synthetic_bank,
        cache_dir=cache_dir,
    )
    assert rc == 0
    assert (out_dir / "report.md").is_file()
    assert (out_dir / "report.json").is_file()

    rep = json.loads((out_dir / "report.json").read_text(encoding="utf-8"))
    sym_sum = rep["parts"]["symbols"]["summary"]
    assert sym_sum["total"] == 5
    assert sym_sum["passed"] == 2  # 5/5 and 4/5
    assert sym_sum["possible"] == 4  # 5/5, 4/5, 3/5, 1/5
    assert sym_sum["judge_blind"] == 1  # only 0/5 item is judge_blind
    assert sym_sum["misread"] == 2  # 3/5 and 1/5 items are misread
    # Failure detail should show the failing prediction ("z=999"), not a passing seed's prediction
    sym_items = rep["parts"]["symbols"]["items"]
    assert sym_items[2]["status"] == "misread"
    assert "z=999" in (sym_items[2]["failure_detail"] or "")
    assert sym_items[4]["status"] == "judge_blind"

    form_sum = rep["parts"]["formulas"]["summary"]
    assert form_sum["total"] == 5
    assert form_sum["passed"] == 3  # 5/5, 4/5, 4/5
    assert form_sum["possible"] == 4  # 5/5, 4/5, 4/5, 2/5
    assert form_sum["judge_blind"] == 1  # 0/5 item
    assert form_sum["misread"] == 1  # 2/5 item
    assert "'z'" in (rep["parts"]["formulas"]["items"][3]["failure_detail"] or "")

    hr_sum = rep["parts"]["text_hr"]["summary"]
    assert hr_sum["total"] == 5
    assert hr_sum["strict_passed"] == 5
    assert hr_sum["legibility_status"] == "nije mjereno"
    assert rep["parts"]["text_hr"]["text_judges"]["local_recognizer"]["status"] == "nije mjereno"
    assert rep["parts"]["text_hr"]["text_judges"]["vlm_recognizer"]["status"] == "nije mjereno"


def test_bench_documents_part(tmp_path: Path, synthetic_bank):
    out_dir = tmp_path / "bench_docs"
    rep = run_benchmark(
        system="print",
        parts="documents",
        out_dir=out_dir,
        seeds=[0],
        limit=1,
        bank=synthetic_bank,
        cache_dir=tmp_path / "cache",
    )
    assert rep["parts"]["documents"]["summary"]["total"] == 1
    assert (out_dir / "report.md").is_file()
    assert "Dokumenti" in (out_dir / "report.md").read_text(encoding="utf-8")


def test_bench_model_system_with_oov_and_fallback(tmp_path: Path, synthetic_bank):
    # Create tiny checkpoint supporting only items 0 and 1 of formulas5
    forms5 = load_formulas_tsv(limit=5)
    supported_labels = [rewrite_for_model(forms5[0].latex), rewrite_for_model(forms5[1].latex)]
    ckpt_path = _make_tiny_checkpoint(tmp_path / "tiny.pt", supported_labels)

    out_dir = tmp_path / "bench_model"
    cache_dir = tmp_path / "cache"
    # Judge always returns exact match for the first formula
    judge = FakeJudge(forms5[0].latex, name="fake")

    rep = run_benchmark(
        system=f"model:{ckpt_path}",
        parts="formulas",
        out_dir=out_dir,
        seeds=[0, 1],
        limit=5,
        device="cpu",
        judge=judge,
        bank=synthetic_bank,
        cache_dir=cache_dir,
    )
    f_part = rep["parts"]["formulas"]
    # Some formulas are out_of_vocab for this tiny vocab
    assert f_part["summary"]["out_of_vocab"] >= 1
    assert "strict_summary" in f_part
    assert "fallback_summary" in f_part
    # Fallback renderer supports all 5 formulas
    assert f_part["fallback_summary"]["supported"] == 5


def test_frequency_weights_known_tokens_only_and_geometric_mean():
    import math

    freqs = {"x": 0.2, "+": 0.1, "1": 0.05, r"\hat": 0.01, "a": 0.08, r"\zero": 0.0}

    # Known symbol gets its observed primary-token frequency
    assert symbol_frequency_weight("x", freqs) == pytest.approx(0.2)
    assert symbol_frequency_weight(r"\hat{a}", freqs) == pytest.approx(0.01)
    # Missing or zero-frequency token -> None (no artificial floor)
    assert symbol_frequency_weight(r"\oslash", freqs) is None
    assert symbol_frequency_weight(r"\zero", freqs) is None
    assert symbol_frequency_weight(r"\hat{z}", freqs) is None
    assert symbol_frequency_weight(r"\oslash", {r"\zero": 0.0}) is None

    # Formula weight is geometric mean when ALL tokens are known
    expected_known = math.exp((math.log(0.2) + math.log(0.1) + math.log(0.05)) / 3.0)
    assert formula_frequency_weight("x + 1", freqs) == pytest.approx(expected_known)

    # Formula with any missing or zero-frequency token gets weight None
    assert formula_frequency_weight(r"x + \oslash", freqs) is None
    assert formula_frequency_weight(r"x + \zero", freqs) is None
    assert formula_frequency_weight(r"\oslash", {r"\zero": 0.0}) is None

    # Without dataset (empty token_freqs), weights are unavailable (None)
    assert symbol_frequency_weight("x", {}) is None
    assert formula_frequency_weight("x + 1", {}) is None


def test_weighted_coverage_excludes_unknown_tokens_and_reports_unweighted_row(
    tmp_path: Path, synthetic_bank, monkeypatch: pytest.MonkeyPatch
):
    import math

    # Synthetic frequencies where "0", "1", "x", "+" are known and "2" is unknown
    # (no artificial floor; "2" is supported by renderer so we can flip its pass/fail).
    bdir = tmp_path / "mini_w"
    bdir.mkdir()
    (bdir / "symbols.tsv").write_text(
        "id\tlatex\tcategory\tcarrier\tin_model_vocab\tin_model_vocab_after_rewrite\t"
        "carrier_in_model_vocab\tin_renderer\trenderer_how\tcarrier_in_renderer\t"
        "carrier_renderer_how\n"
        "s0\t0\tdigit\tx = 0 + y\tyes\tyes\tyes\tyes\tbank\tyes\tbank\n"
        "s1\t1\tdigit\tx = 1 + y\tyes\tyes\tyes\tyes\tbank\tyes\tbank\n"
        "s2\t2\tdigit\tx = 2 + y\tyes\tyes\tyes\tyes\tbank\tyes\tbank\n",
        encoding="utf-8",
    )
    (bdir / "formulas.tsv").write_text(
        "id\tlevel\tconstructs\tlatex\ttokens_in_model_vocab\tin_model_vocab_after_rewrite\t"
        "in_renderer\trenderer_how\tn_tokens\toov_tokens\n"
        "f0\t1\tadd\tx + 0\tyes\tyes\tyes\tbank\t3\t\n"
        "f1\t1\tadd\tx + 1\tyes\tyes\tyes\tbank\t3\t\n"
        "f2\t1\tadd\tx + 2\tyes\tyes\tyes\tbank\t3\t\n",
        encoding="utf-8",
    )

    cache_with_freqs = tmp_path / "cache_freqs"
    cache_with_freqs.mkdir(parents=True)
    freqs = {"0": 0.6, "1": 0.4, "x": 0.3, "+": 0.2}
    (cache_with_freqs / "mathwriting_train_token_freqs.json").write_text(
        json.dumps({"frequencies": freqs}),
        encoding="utf-8",
    )

    expected_f0_w = math.exp((math.log(0.3) + math.log(0.2) + math.log(0.6)) / 3.0)
    expected_f1_w = math.exp((math.log(0.3) + math.log(0.2) + math.log(0.4)) / 3.0)
    expected_form_wcov = round(expected_f0_w / (expected_f0_w + expected_f1_w), 4)

    # Run 1: known item 0 passes, known item 1 fails, unknown-token item 2 FAILS
    judge_fail = FakeJudge(
        ["x = 0 + y", "z = 9", "z = 9", "x + 0", "z", "z"],
        name="fake",
    )
    out_fail = tmp_path / "out_fail"
    rep_fail = run_benchmark(
        system="print",
        parts="symbols,formulas",
        out_dir=out_fail,
        seeds=[0],
        judge=judge_fail,
        bench_dir=bdir,
        bank=synthetic_bank,
        cache_dir=cache_with_freqs,
    )

    # Run 2: known item 0 passes, known item 1 fails, unknown-token item 2 PASSES
    judge_pass = FakeJudge(
        ["x = 0 + y", "z = 9", "x = 2 + y", "x + 0", "z", "x + 2"],
        name="fake",
    )
    out_pass = tmp_path / "out_pass"
    rep_pass = run_benchmark(
        system="print",
        parts="symbols,formulas",
        out_dir=out_pass,
        seeds=[0],
        judge=judge_pass,
        bench_dir=bdir,
        bank=synthetic_bank,
        cache_dir=cache_with_freqs,
    )

    for rep, unk_passed in ((rep_fail, False), (rep_pass, True)):
        assert rep["config"]["weighted_by_mathwriting_train"] is True
        # Symbols: item s2 has weight None and NEVER changes weighted_coverage (0.6 / 1.0 = 0.6)
        s_part = rep["parts"]["symbols"]
        assert s_part["items"][2]["weight"] is None
        s_sum = s_part["summary"]
        assert s_sum["weighted_coverage"] == pytest.approx(0.6)
        assert s_sum["weighted_count"] == 2
        assert s_sum["unweighted_count"] == 1
        assert s_sum["coverage"] == pytest.approx(round((2 if unk_passed else 1) / 3, 4))
        assert s_part["unweighted_summary"]["total"] == 1
        assert s_part["unweighted_summary"]["passed"] == (1 if unk_passed else 0)
        assert s_part["unweighted_summary"]["coverage"] == pytest.approx(1.0 if unk_passed else 0.0)

        # Formulas: item f2 has weight None and NEVER changes weighted_coverage
        f_part = rep["parts"]["formulas"]
        assert f_part["items"][2]["weight"] is None
        f_sum = f_part["summary"]
        assert f_sum["weighted_coverage"] == pytest.approx(expected_form_wcov)
        assert f_sum["weighted_count"] == 2
        assert f_sum["unweighted_count"] == 1
        assert f_sum["coverage"] == pytest.approx(round((2 if unk_passed else 1) / 3, 4))
        assert f_part["unweighted_summary"]["total"] == 1
        assert f_part["unweighted_summary"]["passed"] == (1 if unk_passed else 0)
        assert f_part["unweighted_summary"]["coverage"] == pytest.approx(1.0 if unk_passed else 0.0)

    md_fail = (out_fail / "report.md").read_text(encoding="utf-8")
    md_pass = (out_pass / "report.md").read_text(encoding="utf-8")
    assert "nad 2 stavke; 1 bez težine" in md_fail
    assert "stavke bez težine" in md_fail.lower()
    assert "0.0 %" in md_fail
    assert "100.0 %" in md_pass
    assert "najmanju opaženu učestalost" not in md_fail.lower()

    # Without dataset (DEEPCURSIVE_DATA=/nonexistent and empty cache):
    # weights are None and report explicitly says "težine nisu dostupne".
    monkeypatch.setenv("DEEPCURSIVE_DATA", "/nonexistent")
    empty_cache = tmp_path / "empty_cache"
    out_nodata = tmp_path / "out_nodata"
    judge_nd = FakeJudge(["x = 0 + y", "z = 9", "z = 9"], name="fake")
    rep_nd = run_benchmark(
        system="print",
        parts="symbols",
        out_dir=out_nodata,
        seeds=[0],
        judge=judge_nd,
        bench_dir=bdir,
        bank=synthetic_bank,
        cache_dir=empty_cache,
    )
    assert rep_nd["config"]["weighted_by_mathwriting_train"] is False
    assert rep_nd["parts"]["symbols"]["summary"]["weighted_coverage"] is None
    assert all(it["weight"] is None for it in rep_nd["parts"]["symbols"]["items"])
    md_nd = (out_nodata / "report.md").read_text(encoding="utf-8")
    assert "težine nisu dostupne" in md_nd


def test_examples_and_help_use_style_ime_placeholder():
    import re

    cli_src = (REPO_ROOT / "scripts" / "bench.py").read_text(encoding="utf-8")
    bench_src = (REPO_ROOT / "src" / "deepcursive" / "bench.py").read_text(encoding="utf-8")
    assert "style:IME" in cli_src
    assert "style:IME" in bench_src
    # All literal style:<token> examples in CLI/bench code must use the IME placeholder
    cli_style_refs = set(re.findall(r"style:[A-Za-z0-9_-]+", cli_src))
    bench_style_refs = set(re.findall(r"style:[A-Za-z0-9_-]+", bench_src))
    assert cli_style_refs == {"style:IME"}
    assert bench_style_refs == {"style:IME"}

    with pytest.raises(ValueError, match="style:IME"):
        parse_system_spec("style:")
    with pytest.raises(ValueError, match="style:IME"):
        parse_system_spec("bogus")


def _assert_summary_partition(summary: dict) -> None:
    parts_sum = (
        summary["passed"]
        + summary["unsupported"]
        + summary["out_of_vocab"]
        + summary["judge_blind"]
        + summary["misread"]
    )
    assert parts_sum == summary["total"]
    assert summary["supported"] + summary["unsupported"] + summary["out_of_vocab"] == summary["total"]


def _assert_items_mutually_exclusive(items: list[dict], summary: dict) -> None:
    expected_reason = {
        "pass": None,
        "unsupported": REASON_UNSUPPORTED,
        "out_of_vocab": REASON_OUT_OF_VOCAB,
        "judge_blind": REASON_JUDGE_BLIND,
        "misread": REASON_MISREAD,
    }
    counts = {k: 0 for k in expected_reason}
    for it in items:
        st = it["status"]
        assert st in expected_reason
        counts[st] += 1
        assert it["failure_reason"] == expected_reason[st]
        if st == "pass":
            assert it["passed"] is True
            assert it["supported"] is True
        elif st in ("unsupported", "out_of_vocab"):
            assert it["passed"] is False
            assert it["supported"] is False
        else:
            assert it["passed"] is False
            assert it["supported"] is True
    assert counts["pass"] == summary["passed"]
    assert counts["unsupported"] == summary["unsupported"]
    assert counts["out_of_vocab"] == summary["out_of_vocab"]
    assert counts["judge_blind"] == summary["judge_blind"]
    assert counts["misread"] == summary["misread"]
    _assert_summary_partition(summary)


def test_failure_reason_exclusivity_at_item_level(tmp_path: Path, synthetic_bank):
    # Mini bench with symbols & formulas covering pass, unsupported, out_of_vocab, judge_blind, misread
    bdir = tmp_path / "mini_bench"
    bdir.mkdir()
    (bdir / "symbols.tsv").write_text(
        "id\tlatex\tcategory\tcarrier\tin_model_vocab\tin_model_vocab_after_rewrite\t"
        "carrier_in_model_vocab\tin_renderer\trenderer_how\tcarrier_in_renderer\t"
        "carrier_renderer_how\n"
        "s1\t0\tdigit\tx = 0 + y\tyes\tyes\tyes\tyes\tbank\tyes\tbank\n"
        "s2\t1\tdigit\tx = 1 + y\tyes\tyes\tyes\tyes\tbank\tyes\tbank\n"
        "s3\t2\tdigit\tx = 2 + y\tyes\tyes\tyes\tyes\tbank\tyes\tbank\n"
        "s4\t\\oslash\toperator\ta \\oslash b\tno\tno\tno\tno\toutline\tno\tbank+outline\n",
        encoding="utf-8",
    )
    (bdir / "formulas.tsv").write_text(
        "id\tlevel\tconstructs\tlatex\ttokens_in_model_vocab\tin_model_vocab_after_rewrite\t"
        "in_renderer\trenderer_how\tn_tokens\toov_tokens\n"
        "f1\t1\tadd\tx + 1\tyes\tyes\tyes\tbank\t3\t\n"
        "f2\t1\tadd\tx + 2\tyes\tyes\tyes\tbank\t3\t\n"
        "f3\t1\tbold\t\\mathbf{x}\tno\tno\tyes\tbank\t4\t\\mathbf\n"
        "f4\t1\talign\t\\begin{aligned} a & = b \\end{aligned}\tno\tyes\tno\tunsupported\t7\t\n",
        encoding="utf-8",
    )

    cache_dir = tmp_path / "cache"
    # 1) Print system (2 seeds -> threshold 2/2):
    #    s1: 2/2 pass, s2: 1/2 misread, s3: 0/2 judge_blind, s4: unsupported (outline -> 0 judge calls)
    #    f1: 2/2 pass, f2: 0/2 judge_blind, f3: 1/2 misread, f4: unsupported (0 judge calls)
    print_judge = FakeJudge(
        [
            "x = 0 + y", "x = 0 + y",
            "x = 1 + y", "z = 9",
            "z = 9", "z = 9",
            "x + 1", "x + 1",
            "z", "z",
            "\\mathbf{x}", "z",
        ],
        name="fake",
    )
    rep_p = run_benchmark(
        system="print",
        parts="symbols,formulas",
        out_dir=tmp_path / "out_print",
        seeds=[0, 1],
        judge=print_judge,
        bench_dir=bdir,
        bank=synthetic_bank,
        cache_dir=cache_dir,
    )
    _assert_items_mutually_exclusive(
        rep_p["parts"]["symbols"]["items"], rep_p["parts"]["symbols"]["summary"]
    )
    assert rep_p["parts"]["symbols"]["summary"]["passed"] == 1
    assert rep_p["parts"]["symbols"]["summary"]["misread"] == 1
    assert rep_p["parts"]["symbols"]["summary"]["judge_blind"] == 1
    assert rep_p["parts"]["symbols"]["summary"]["unsupported"] == 1
    for cat_sum in rep_p["parts"]["symbols"]["by_category"].values():
        _assert_summary_partition(cat_sum)

    _assert_items_mutually_exclusive(
        rep_p["parts"]["formulas"]["items"], rep_p["parts"]["formulas"]["summary"]
    )
    assert rep_p["parts"]["formulas"]["summary"]["passed"] == 1
    assert rep_p["parts"]["formulas"]["summary"]["misread"] == 1
    assert rep_p["parts"]["formulas"]["summary"]["judge_blind"] == 1
    assert rep_p["parts"]["formulas"]["summary"]["unsupported"] == 1

    # 2) Model system: vocab supports s1, s2, f1, f2; s3/s4/f3/f4 are OOV
    ckpt = _make_tiny_checkpoint(
        tmp_path / "tiny_excl.pt",
        ["x = 0 + y", "x = 1 + y", "x + 1", "x + 2"],
    )
    model_judge = FakeJudge(["x = 0 + y", "x = 0 + y", "z = 9", "z = 9"] * 10, name="fake")
    rep_m = run_benchmark(
        system=f"model:{ckpt}",
        parts="symbols,formulas",
        out_dir=tmp_path / "out_model",
        seeds=[0, 1],
        device="cpu",
        judge=model_judge,
        bench_dir=bdir,
        bank=synthetic_bank,
        cache_dir=cache_dir,
    )
    for part_name in ("symbols", "formulas"):
        part = rep_m["parts"][part_name]
        _assert_items_mutually_exclusive(part["items"], part["summary"])
        _assert_summary_partition(part["strict_summary"])
        _assert_summary_partition(part["fallback_summary"])
        assert part["summary"]["out_of_vocab"] >= 1


def test_benchmark_item_fixes_and_document3_breaks(tmp_path: Path, synthetic_bank):
    syms = {s.id: s for s in load_symbols_tsv()}
    # Carriers for a' and a'' must use the same base letter 'a' as the target
    assert syms["sym-acc-013"].latex == "a'"
    assert syms["sym-acc-013"].carrier.startswith("a'")
    assert syms["sym-acc-014"].latex == "a''"
    assert syms["sym-acc-014"].carrier.startswith("a''")

    # Obsolete static personal-style column must be absent from symbols.tsv and SymbolBenchItem
    sym_lines = [
        ln
        for ln in (REPO_ROOT / "bench" / "symbols.tsv").read_text(encoding="utf-8").splitlines()
        if ln.strip() and not ln.startswith("#")
    ]
    header_cols = sym_lines[0].split("\t")
    assert len(header_cols) == 11
    assert not any(col.endswith("_bank") for col in header_cols)
    assert not any(f.endswith("_bank") for f in syms["sym-dig-001"].__dataclass_fields__)

    # All 3 benchmark documents (including document 3 with breakable long formula) pass --strict
    rep_docs = run_benchmark(
        system="print",
        parts="documents",
        out_dir=tmp_path / "bench_all_docs",
        seeds=[0],
        bank=synthetic_bank,
        cache_dir=tmp_path / "cache",
    )
    assert rep_docs["parts"]["documents"]["summary"]["total"] == 3
    assert rep_docs["parts"]["documents"]["summary"]["strict_passed"] == 3
    doc3 = next(
        d for d in rep_docs["parts"]["documents"]["items"] if d["id"] == "d3-titranje-i-signali"
    )
    assert doc3["strict_passed"] is True
    assert doc3["strict_failures"] == []


def test_benchmark_only_equivalent_spellings(tmp_path: Path, synthetic_bank):
    from deepcursive.latexnorm import canonicalize

    # Model canonicalization (latexnorm) must NOT be altered for these benchmark-only synonyms
    assert canonicalize(r"a \iff b") != canonicalize(r"a \Leftrightarrow b")
    assert canonicalize(r"a \perp b") != canonicalize(r"a \bot b")
    assert canonicalize(r"a \longrightarrow b") != canonicalize(r"a \rightarrow b")
    assert canonicalize("x = 3{,}14") != canonicalize("x = 3.14")

    # Benchmark-only canonicalization treats them as equivalent
    assert bench_canonicalize(r"a \iff b") == bench_canonicalize(r"a \Leftrightarrow b")
    assert bench_canonicalize(r"a \perp b") == bench_canonicalize(r"a \bot b")
    assert bench_canonicalize(r"a \longrightarrow b") == bench_canonicalize(r"a \rightarrow b")
    assert bench_canonicalize("0{,}5") == bench_canonicalize("0.5")
    assert bench_canonicalize("x = 3{,}14") == bench_canonicalize("x = 3.14")
    assert bench_canonicalize(
        r"H ( z ) = \frac{1 - z^{-1}}{1 - 0{,}5 z^{-1}}"
    ) == bench_canonicalize(r"H(z)=\frac{1-z^{-1}}{1-0.5z^{-1}}")
    # Bare commas between digits or letters MUST remain commas (not decimal points)
    assert bench_canonicalize("f ( x , y )") == "f(x,y)"
    assert bench_canonicalize("f(1,2)") != bench_canonicalize("f(1.2)")
    assert bench_canonicalize("f(1,2)") == "f(1,2)"
    assert bench_canonicalize("(1,2)") == "(1,2)"
    assert bench_canonicalize("(1, 2)") == "(1,2)"
    assert bench_canonicalize("(1,2)") != bench_canonicalize("(1.2)")
    assert bench_canonicalize("0,5") == "0,5"
    assert bench_canonicalize("0,5") != bench_canonicalize("0.5")

    # Symbol carrier matching uses benchmark equivalences
    assert symbol_matched_in_carrier(r"\iff", r"a \iff b", r"a \Leftrightarrow b")
    assert symbol_matched_in_carrier(r"\perp", r"a \perp b", r"a \bot b")
    assert symbol_matched_in_carrier(r"\bot", r"p = \bot", r"p = \perp")
    assert symbol_matched_in_carrier(r"\longrightarrow", r"a \longrightarrow b", r"a \rightarrow b")

    # Formula evaluation in run_benchmark accepts benchmark-equivalent judge predictions
    # while rejecting bare-comma vs dot mismatches like f(1,2) vs f(1.2)
    bdir = tmp_path / "eq_bench"
    bdir.mkdir()
    (bdir / "formulas.tsv").write_text(
        "id\tlevel\tconstructs\tlatex\ttokens_in_model_vocab\tin_model_vocab_after_rewrite\t"
        "in_renderer\trenderer_how\tn_tokens\toov_tokens\n"
        "eq1\t1\tdecimal_comma\tH ( z ) = \\frac{1 - z^{-1}}{1 - 0{,}5 z^{-1}}\tyes\tyes\tyes\tbank\t31\t\n"
        "eq2\t1\tdecimal_comma\tx = 3{,}14\tyes\tyes\tyes\tbank\t8\t\n"
        "eq3\t1\tarrow\ta \\rightarrow b\tyes\tyes\tyes\tbank\t3\t\n"
        "eq4\t1\tpair\tf ( 1 , 2 )\tyes\tyes\tyes\tbank\t6\t\n"
        "eq5\t1\tpair\t( 1 , 2 )\tyes\tyes\tyes\tbank\t5\t\n",
        encoding="utf-8",
    )
    judge = FakeJudge(
        [
            r"H(z)= \frac{1-z^{-1}}{1-0.5z^{-1}}",
            r"x=3,14",
            r"a \longrightarrow b",
            r"f(1.2)",
            r"(1.2)",
        ],
        name="fake",
    )
    rep = run_benchmark(
        system="print",
        parts="formulas",
        out_dir=tmp_path / "out_eq",
        seeds=[0],
        judge=judge,
        bench_dir=bdir,
        bank=synthetic_bank,
        cache_dir=tmp_path / "cache",
    )
    by_id = {it["id"]: it for it in rep["parts"]["formulas"]["items"]}
    assert by_id["eq1"]["passed"] is True
    assert by_id["eq2"]["passed"] is True
    assert by_id["eq3"]["passed"] is True
    assert by_id["eq4"]["passed"] is False
    assert by_id["eq5"]["passed"] is False
    assert rep["parts"]["formulas"]["summary"]["passed"] == 3
