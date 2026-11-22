"""Unit tests for ScrawlerSystem integration in eval_legibility and bench.

All tests run without Scrawler weights, Node/MathJax, or MathWriting data by
injecting a lightweight fake formula writer.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from deepcursive.bench import (
    REASON_MISREAD,
    REASON_UNSUPPORTED,
    load_formulas_tsv,
    load_symbols_tsv,
    parse_system_spec,
    run_benchmark,
)
from deepcursive.eval.judges import FakeJudge
from deepcursive.eval.runner import build_systems, run_evaluation
from deepcursive.eval.sets import build_eval_set, load_eval_set, write_eval_set
from deepcursive.eval.systems import (
    EvalFormula,
    ScrawlerSystem,
    load_scrawler_reference,
)
from deepcursive.paths import REPO_ROOT
from deepcursive.textmodel.strokes import TextLine
from deepcursive.textmodel.style_store import save_text_style


def _load_script(rel_path: str, module_name: str):
    path = REPO_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(module_name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _FakeFormulaWriter:
    """Deterministic double for ``scrawler.formula.FormulaWriter``."""

    def __init__(self) -> None:
        self.calls: list[str] = []

    def compose(self, tex: str, rng: np.random.Generator):
        self.calls.append(tex)
        if r"\badlayout" in tex:
            return None, ["LAYOUT"]
        if r"\forall" in tex or r"\oslash" in tex:
            # Simulates partial strokes with a non-empty missing list -> unsupported
            return [[[0.0, 0.0], [1.0, 1.0]]], ["∀"]
        if r"\emptyformula" in tex:
            return [], []
        jitter = float(rng.uniform(0.0, 0.05))
        stroke = [[0.0, 0.0], [0.5 + jitter, 0.8], [1.2, 0.1 + jitter]]
        return [stroke], []


def test_load_scrawler_reference_from_npy_and_saved_text_style(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    # 1) Direct .npy file
    npy_path = tmp_path / "sample_ref.npy"
    raw = np.array([[0.0, 0.0, 0.0], [0.2, 0.1, 0.0], [0.3, -0.1, 1.0]], dtype=np.float32)
    np.save(npy_path, raw)
    loaded, label = load_scrawler_reference(npy_path)
    assert loaded.shape == (3, 3)
    assert loaded.dtype == np.float32
    assert np.allclose(loaded, raw)
    assert label == str(npy_path)

    # 2) Saved text style by name under $DEEPCURSIVE_DATA/styles/<name>/
    monkeypatch.setenv("DEEPCURSIVE_DATA", str(tmp_path / "data"))
    stroke = np.array([[0.0, 0.0], [10.0, 5.0], [20.0, 0.0], [30.0, 8.0]], dtype=np.float32)
    save_text_style(
        "writer_demo",
        [TextLine(strokes=[stroke], text="hello", id="p01-001", source="demo")],
        overwrite=True,
    )
    loaded_style, style_label = load_scrawler_reference("writer_demo")
    assert loaded_style.ndim == 2 and loaded_style.shape[1] == 3 and len(loaded_style) > 0
    assert style_label == "style:writer_demo"

    # 3) Missing reference raises FileNotFoundError
    with pytest.raises(FileNotFoundError):
        load_scrawler_reference("does_not_exist_ref")


def test_scrawler_system_reports_unavailable_without_scrawler_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv("DEEPCURSIVE_DATA", str(tmp_path / "nonexistent_data"))
    monkeypatch.delenv("SCRAWLER_DIR", raising=False)
    sys_s = ScrawlerSystem("some_ref")
    assert sys_s.name == "scrawler"
    assert sys_s.available is False
    assert sys_s.unavailable_reason is not None
    assert "Scrawler-open" in sys_s.unavailable_reason
    with pytest.raises(RuntimeError):
        sys_s.generate([EvalFormula("f0", "q1", "x", [])])


def test_scrawler_system_with_fake_writer_handles_supported_missing_and_multisample():
    writer = _FakeFormulaWriter()
    sys_s = ScrawlerSystem(writer=writer, ref_label="fake_style")
    assert sys_s.available is True
    assert sys_s.scrawler_meta["ref"] == "fake_style"

    formulas = [
        EvalFormula("ok", "q1", "x+1", []),
        EvalFormula("layout_fail", "q2", r"\badlayout", []),
        EvalFormula("missing_glyph", "q3", r"\forall x", []),
        EvalFormula("empty", "q4", r"\emptyformula", []),
    ]

    out1 = sys_s.generate(formulas, num_samples=1, seed=7)
    out2 = sys_s.generate(formulas, num_samples=2, seed=7)

    assert out1[0][0].supported is True
    assert out1[0][0].strokes is not None and len(out1[0][0].strokes) == 1
    assert out1[0][0].strokes[0].shape == (3, 2)
    assert out1[0][0].strokes[0].dtype == np.float32

    assert out1[1][0].supported is False
    assert out1[1][0].unsupported_reason == "LAYOUT"

    assert out1[2][0].supported is False
    assert out1[2][0].unsupported_reason == "missing_glyphs: ∀"

    assert out1[3][0].supported is False
    assert out1[3][0].unsupported_reason == "empty_strokes"

    # Multi-sample: sample 0 matches num_samples=1 bit-for-bit, sample 1 differs
    assert len(out2[0]) == 2
    assert np.allclose(out2[0][0].strokes[0], out1[0][0].strokes[0])
    assert not np.allclose(out2[0][1].strokes[0], out2[0][0].strokes[0])


def test_eval_legibility_cli_and_runner_with_fake_scrawler(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    import deepcursive.eval.runner as runner_mod
    from .conftest import fake_strokes, inkml

    rng = np.random.default_rng(1)
    mw_root = tmp_path / "mw"
    valid_dir = mw_root / "valid"
    valid_dir.mkdir(parents=True)

    entries = [
        ("s0", "x"),
        ("s1", "a+b"),
        ("s2", r"\forall x"),  # triggers missing glyph in _FakeFormulaWriter
        ("s3", r"\badlayout"),  # triggers LAYOUT failure
    ]
    for sid, lbl in entries:
        (valid_dir / f"{sid}.inkml").write_text(
            inkml(lbl, fake_strokes("short", rng)), encoding="utf-8"
        )

    eval_set = build_eval_set("valid", per_quartile=1, seed=0, root=mw_root)
    set_path = write_eval_set(eval_set, tmp_path / "dev.txt")
    ordered = load_eval_set(set_path).items
    id_to_lbl = dict(entries)

    captured_kwargs: dict[str, object] = {}

    def _fake_scrawler_ctor(ref=None, *, scrawler_dir=None, device="auto"):
        captured_kwargs["ref"] = ref
        captured_kwargs["device"] = device
        return ScrawlerSystem(writer=_FakeFormulaWriter(), ref_label=str(ref), device=device)

    monkeypatch.setattr(runner_mod, "ScrawlerSystem", _fake_scrawler_ctor)

    cli = _load_script("scripts/eval_legibility.py", "eval_legibility_scrawler_test")
    supported_preds = [
        id_to_lbl[it.sample_id] for it in ordered if it.sample_id in ("s0", "s1")
    ]
    out_dir = tmp_path / "out_eval"
    rc = cli.main(
        [
            "--set",
            str(set_path),
            "--systems",
            "scrawler",
            "--scrawler-ref",
            "owner_style",
            "--device",
            "cpu",
            "--out",
            str(out_dir),
            "--data-root",
            str(mw_root),
        ],
        judge=FakeJudge(supported_preds, name="fake"),
    )
    assert rc == 0
    assert captured_kwargs == {"ref": "owner_style", "device": "cpu"}

    results = json.loads((out_dir / "results.json").read_text(encoding="utf-8"))
    sc = results["systems"]["scrawler"]
    assert sc["available"] is True
    assert sc["total"] == 4
    assert sc["supported"] == 2
    assert sc["unsupported"] == 2
    assert sc["unsupported_reasons"] == {"missing_glyphs: ∀": 1, "LAYOUT": 1}
    assert sc["subsets"]["all"]["cer"] == 0.0
    assert sc["subsets"]["all"]["exprate"] == 1.0
    assert sc["scrawler_meta"]["ref"] == "owner_style"


def test_bench_scrawler_spec_and_cli_with_fake_writer(tmp_path: Path, synthetic_bank):
    spec = parse_system_spec("scrawler:tinf")
    assert spec.kind == "scrawler"
    assert spec.arg == "tinf"
    assert spec.label == "scrawler:tinf"

    with pytest.raises(ValueError, match="scrawler:REF"):
        parse_system_spec("scrawler:")

    # Reject non-formula/symbol parts cleanly
    fake_sys = ScrawlerSystem(writer=_FakeFormulaWriter(), ref_label="fake_ref", device="cpu")
    with pytest.raises(ValueError, match="only supports parts"):
        run_benchmark(
            system="scrawler:fake_ref",
            parts="text",
            out_dir=tmp_path / "bad_part",
            seeds=[0],
            scrawler_sys=fake_sys,
            bank=synthetic_bank,
            cache_dir=tmp_path / "cache",
        )

    # Mini benchmark TSV with supported + unsupported symbols & formulas
    bdir = tmp_path / "mini_bench"
    bdir.mkdir()
    (bdir / "symbols.tsv").write_text(
        "id\tlatex\tcategory\tcarrier\tin_model_vocab\tin_model_vocab_after_rewrite\t"
        "carrier_in_model_vocab\tin_renderer\trenderer_how\tcarrier_in_renderer\t"
        "carrier_renderer_how\n"
        "s0\t0\tdigit\tx = 0 + y\tyes\tyes\tyes\tyes\tbank\tyes\tbank\n"
        "s1\t1\tdigit\tx = 1 + y\tyes\tyes\tyes\tyes\tbank\tyes\tbank\n"
        "s2\t\\oslash\toperator\ta \\oslash b\tno\tno\tno\tno\toutline\tno\tbank+outline\n",
        encoding="utf-8",
    )
    (bdir / "formulas.tsv").write_text(
        "id\tlevel\tconstructs\tlatex\ttokens_in_model_vocab\tin_model_vocab_after_rewrite\t"
        "in_renderer\trenderer_how\tn_tokens\toov_tokens\n"
        "f0\t1\tadd\tx + 1\tyes\tyes\tyes\tbank\t3\t\n"
        "f1\t2\tquant\t\\forall x\tyes\tyes\tyes\tbank\t2\t\n"
        "f2\t3\tbad\t\\badlayout\tno\tno\tno\tunsupported\t1\t\\badlayout\n",
        encoding="utf-8",
    )

    # 2 seeds: s0 passes 2/2, s1 passes 1/2 (misread), s2 unsupported (0 judge calls)
    #          f0 passes 2/2, f1 unsupported (missing_glyphs), f2 unsupported (LAYOUT)
    judge = FakeJudge(
        ["x = 0 + y", "x = 0 + y", "x = 1 + y", "z = 9", "x + 1", "x + 1"],
        name="fake",
    )
    cli = _load_script("scripts/bench.py", "bench_scrawler_test")
    out_dir = tmp_path / "out_bench"
    rc = cli.main(
        [
            "--system",
            "scrawler:fake_ref",
            "--parts",
            "symbols",
            "formulas",
            "--out",
            str(out_dir),
            "--seeds",
            "0",
            "1",
            "--bench-dir",
            str(bdir),
        ],
        judge=judge,
        bank=synthetic_bank,
        scrawler_sys=fake_sys,
        cache_dir=tmp_path / "cache",
    )
    assert rc == 0
    rep = json.loads((out_dir / "report.json").read_text(encoding="utf-8"))
    assert rep["config"]["system"] == "scrawler:fake_ref"
    assert rep["config"]["system_kind"] == "scrawler"

    sym_s = rep["parts"]["symbols"]["summary"]
    assert sym_s["total"] == 3
    assert sym_s["supported"] == 2
    assert sym_s["unsupported"] == 1
    assert sym_s["passed"] == 1
    assert sym_s["misread"] == 1
    assert rep["parts"]["symbols"]["items"][1]["failure_reason"] == REASON_MISREAD
    assert rep["parts"]["symbols"]["items"][2]["failure_reason"] == REASON_UNSUPPORTED
    assert "missing_glyphs" in (rep["parts"]["symbols"]["items"][2]["failure_detail"] or "")

    form_s = rep["parts"]["formulas"]["summary"]
    assert form_s["total"] == 3
    assert form_s["supported"] == 1
    assert form_s["unsupported"] == 2
    assert form_s["passed"] == 1
    assert rep["parts"]["formulas"]["items"][1]["failure_reason"] == REASON_UNSUPPORTED
    assert rep["parts"]["formulas"]["items"][2]["failure_detail"] == "LAYOUT"
