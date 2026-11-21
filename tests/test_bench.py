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
    classify_failure_reason,
    load_formulas_tsv,
    load_symbols_tsv,
    load_text_tsv,
    parse_parts_spec,
    parse_system_spec,
    reliable_threshold,
    rewrite_for_model,
    run_benchmark,
    symbol_alone_matched,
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
