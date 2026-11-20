"""End-to-end tests for scripts/eval_legibility.py using FakeJudge and fake MathWriting."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from deepcursive.engines.base import UnsupportedFormula
from deepcursive.eval.judges import FakeJudge
from deepcursive.eval.sets import build_eval_set, write_eval_set
from deepcursive.eval.systems import MathtextSystem
from deepcursive.ink import FormulaInk
from deepcursive.model.inkcode import EOS as INK_EOS, InkCodec
from deepcursive.model.latex_tokens import LatexVocab
from deepcursive.model.net import InkTransformer, ModelConfig
from deepcursive.paths import REPO_ROOT


def _load_eval_script():
    path = REPO_ROOT / "scripts" / "eval_legibility.py"
    spec = importlib.util.spec_from_file_location("eval_legibility_cli", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_fake_dataset_and_set(tmp_path: Path) -> tuple[Path, Path, list[tuple[str, str]]]:
    from .conftest import fake_strokes, inkml

    rng = np.random.default_rng(42)
    root = tmp_path / "mathwriting"
    valid_dir = root / "valid"
    valid_dir.mkdir(parents=True)

    # 8 formulas spanning distinct token lengths and all 4 content categories
    entries = [
        ("f0", "x"),  # len 1 (q1)
        ("f1", "a+b"),  # len 3 (q1)
        ("f2", "x^{2}+y"),  # len 7 (q2)
        ("f3", r"\sqrt{x}+1"),  # len 6 (q2), sqrt
        ("f4", r"\frac{a}{b}+x"),  # len 9 (q3), frac
        ("f5", r"\sum_{i=1}^{n}x_{i}"),  # len 15 (q3), bigop
        ("f6", r"(\begin{matrix}a&b\\ c&d\end{matrix})+x+y"),  # len 15 (q4), matrix
        ("f7", r"\int_{0}^{1}\frac{x}{2}dx+\alpha"),  # len 20 (q4), frac+bigop+unknown \alpha
    ]
    for sid, label in entries:
        (valid_dir / f"{sid}.inkml").write_text(
            inkml(label, fake_strokes("short", rng)), encoding="utf-8"
        )

    eval_set = build_eval_set("valid", per_quartile=2, seed=0, root=root)
    set_path = write_eval_set(eval_set, tmp_path / "devset.txt")
    return root, set_path, entries


def _make_checkpoint(path: Path, labels: list[str], *, force_eos: bool = True) -> Path:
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
    # head is an untied linear projection with bias; zeroing weight and setting
    # bias[EOS] strongly positive/negative deterministically controls EOS termination.
    with torch.no_grad():
        model.head.weight.zero_()
        model.head.bias.zero_()
        model.head.bias[INK_EOS] = 50.0 if force_eos else -50.0
    torch.save(
        {
            "model": model.state_dict(),
            "model_config": cfg.to_dict(),
            "codec": codec.to_config(),
            "latex_vocab": vocab.tokens,
            "state": {"step": 5, "epoch": 1, "best_val_loss": 1.2},
        },
        path,
    )
    return path


class _StubMathtextEngine:
    """Lightweight deterministic MathtextEngine double that rejects matrices."""

    name = "mathtext"

    def render(self, latex: str, rng: np.random.Generator) -> FormulaInk:
        del rng
        if r"\begin{matrix}" in latex:
            raise UnsupportedFormula("matrices not supported")
        stroke = np.array([[0.0, 0.0], [10.0, 10.0]], dtype=np.float32)
        return FormulaInk(strokes=[stroke], width=1.0, height=1.0, depth=0.0)


class _UnavailableMathtextSystem(MathtextSystem):
    def __init__(self) -> None:
        self._engine = None
        self.available = False
        self.unavailable_reason = "MathtextEngine unavailable (mocked)"


@pytest.mark.parametrize("mathtext_available", [False, True])
def test_eval_legibility_end_to_end_with_fake_judge_and_multisample(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mathtext_available: bool
):
    import deepcursive.eval.runner as runner_mod

    if mathtext_available:
        monkeypatch.setattr(
            runner_mod, "MathtextSystem", lambda: MathtextSystem(engine=_StubMathtextEngine())
        )
    else:
        monkeypatch.setattr(runner_mod, "MathtextSystem", _UnavailableMathtextSystem)

    cli = _load_eval_script()
    root, set_path, entries = _make_fake_dataset_and_set(tmp_path)
    # Exclude \alpha from vocab so f7 is unsupported by model
    ckpt = _make_checkpoint(tmp_path / "last.pt", [lbl for sid, lbl in entries if sid != "f7"])
    out_dir = tmp_path / "out"

    # Build a FakeJudge with exact predictions for human (8 calls), optional mathtext
    # (7 supported calls when available, f6 matrix rejected), and model's 2 samples
    # (7 supported * 2 = 14 calls).
    id_to_label = dict(entries)
    from deepcursive.eval.sets import load_eval_set

    ordered_ids = [it.sample_id for it in load_eval_set(set_path).items]
    human_preds = [id_to_label[sid] for sid in ordered_ids]
    mathtext_preds = (
        [id_to_label[sid] for sid in ordered_ids if sid != "f6"] if mathtext_available else []
    )
    model_supported_ids = [sid for sid in ordered_ids if sid != "f7"]
    # For each supported formula, sample 0 has a wrong token, sample 1 is exact!
    model_preds = []
    for sid in model_supported_ids:
        model_preds.append("z")  # sample 0 (N=1)
        model_preds.append(id_to_label[sid])  # sample 1 (makes best-of-2 exact!)

    judge = FakeJudge(human_preds + mathtext_preds + model_preds, name="fake-seq")
    rc = cli.main(
        [
            "--set",
            str(set_path),
            "--systems",
            "human",
            "mathtext",
            "model",
            "--checkpoint",
            str(ckpt),
            "--out",
            str(out_dir),
            "--data-root",
            str(root),
            "--samples",
            "2",
            "--device",
            "cpu",
            "--max-ink-len",
            "32",
        ],
        judge=judge,
    )
    assert rc == 0

    results_path = out_dir / "results.json"
    summary_path = out_dir / "summary.md"
    assert results_path.is_file()
    assert summary_path.is_file()

    data = json.loads(results_path.read_text(encoding="utf-8"))
    assert data["config"]["split"] == "valid"
    assert data["config"]["num_formulas"] == 8
    assert data["config"]["raster"]["height"] == 192
    assert data["config"]["raster"]["padding"] == 0.12

    # Human: all 8 supported, 0 CER, 100% ExpRate
    human = data["systems"]["human"]
    assert human["available"] is True
    assert human["supported"] == 8 and human["unsupported"] == 0
    assert human["subsets"]["all"]["cer"] == 0.0
    assert human["subsets"]["all"]["exprate"] == 1.0
    assert human["subsets"]["has_frac"]["count"] == 2
    assert human["subsets"]["has_sqrt"]["count"] == 1
    assert human["subsets"]["has_bigop"]["count"] == 2
    assert human["subsets"]["has_matrix"]["count"] == 1

    # Mathtext: cleanly reported in both unavailable and available modes
    mathtext = data["systems"]["mathtext"]
    assert mathtext["available"] is mathtext_available
    if mathtext_available:
        assert mathtext["supported"] == 7 and mathtext["unsupported"] == 1
        assert mathtext["subsets"]["all"]["cer"] == 0.0
        assert mathtext["subsets"]["all"]["exprate"] == 1.0
        mm_pair = next(
            p for p in data["pairwise"] if p["system_a"] == "mathtext" and p["system_b"] == "model"
        )
        # f6 unsupported by mathtext, f7 unsupported by model -> 6 shared formulas
        assert mm_pair["intersection_count"] == 6
    else:
        assert mathtext["supported"] == 0 and mathtext["unsupported"] == 8
        assert mathtext["unavailable_reason"] is not None

    # Model N=1 and best-of-2 both reported; f7 (q4, 20 tokens) is unsupported and
    # penalized as unfinished + CER=1 (all 20 tokens are deletions) rather than dropped.
    model_n1 = data["systems"]["model"]
    model_b2 = data["systems"]["model_best_of_2"]
    assert model_n1["supported"] == 7 and model_n1["unsupported"] == 1
    assert model_n1["support_rate"] == pytest.approx(7 / 8)
    assert model_n1["short_supported"] == 4 and model_n1["short_total"] == 4
    assert model_n1["same_judge_selection"] is False
    assert model_b2["same_judge_selection"] is True
    assert model_n1["subsets"]["all"]["count"] == 8
    assert model_b2["subsets"]["all"]["count"] == 8
    assert model_b2["subsets"]["short"]["cer"] == 0.0
    assert model_b2["subsets"]["all"]["deletions"] == 20
    assert model_b2["subsets"]["all"]["cer"] > 0.0
    assert model_n1["subsets"]["all"]["cer"] > model_b2["subsets"]["all"]["cer"]
    assert model_n1["finished_rate"] == pytest.approx(7 / 8)
    assert model_n1["short_finished_rate"] == pytest.approx(1.0)

    # Pairwise intersection computed on the 7 shared formulas
    hm_pair = next(p for p in data["pairwise"] if p["system_a"] == "human" and p["system_b"] == "model")
    assert hm_pair["intersection_count"] == 7

    # Gate present and summary markdown includes key sections
    assert data["gate"] is not None
    summary_text = summary_path.read_text(encoding="utf-8")
    assert "## Metrics by Subset" in summary_text
    assert "## Pilot Continuation Gate" in summary_text
    assert "same-judge best-of-N" in summary_text


def test_eval_legibility_limit_flag(tmp_path: Path):
    cli = _load_eval_script()
    root, set_path, _ = _make_fake_dataset_and_set(tmp_path)
    out_dir = tmp_path / "out_lim"
    rc = cli.main(
        [
            "--set",
            str(set_path),
            "--systems",
            "human",
            "--out",
            str(out_dir),
            "--data-root",
            str(root),
            "--limit",
            "4",
        ],
        judge=FakeJudge("x"),
    )
    assert rc == 0
    data = json.loads((out_dir / "results.json").read_text(encoding="utf-8"))
    assert data["config"]["num_formulas"] == 4
    assert data["systems"]["human"]["total"] == 4


@pytest.mark.parametrize(
    "case,human_pred,model_pred,force_eos,expected_outcome,expected_rc",
    [
        # 4 short formulas (q1+q2) have total ref tokens = 1 + 3 + 7 + 6 = 17.
        # Case 1: human exact (U=0.0), model exact (CER=0.0), EOS=100% -> pass (rc=0)
        ("pass", "EXACT", "EXACT", True, "pass", 0),
        # Case 2: human exact (U=0.0), model returns "x+1" on every short formula
        # Edits on q1+q2: ("x"->"x+1": 2), ("a+b"->"x+1": 2), ("x^{2}+y"->"x+1": 6), ("\sqrt{x}+1"->"x+1": 4)
        # Wait: let's compute exact CER = (2+2+6+4)/17 -> ~0.82 > 0.45.
        # For partial_fail (0.25 < CER <= 0.45 on 17 tokens, need 5..7 edits):
        # Return exact on f0, f1, f2 and empty "" on f3 (6 deletions -> 6/17 = 0.3529 in (0.25, 0.45])!
        ("partial_fail", "EXACT", "PARTIAL", True, "partial_fail", 1),
        # Case 3: human exact (U=0.0), model empty "" everywhere (CER=1.0 > 0.45) -> full_fail (rc=1)
        ("full_fail_cer", "EXACT", "", True, "full_fail", 1),
        # Case 4: human exact (U=0.0), model exact (M=0.0 <= U+0.45), but never finishes EOS -> partial_fail (rc=1)
        ("partial_fail_eos", "EXACT", "EXACT", False, "partial_fail", 1),
        # Case 5: human empty "" (U=1.0 > 0.30) -> judge_unusable (rc=1)
        ("judge_unusable", "", "EXACT", True, "judge_unusable", 1),
    ],
)
def test_eval_legibility_gate_exit_codes_all_outcomes(
    tmp_path: Path,
    case: str,
    human_pred: str,
    model_pred: str,
    force_eos: bool,
    expected_outcome: str,
    expected_rc: int,
):
    cli = _load_eval_script()
    root, set_path, entries = _make_fake_dataset_and_set(tmp_path)
    ckpt = _make_checkpoint(
        tmp_path / f"ckpt_{case}.pt",
        [lbl for _, lbl in entries],
        force_eos=force_eos,
    )

    from deepcursive.eval.sets import load_eval_set

    id_to_label = dict(entries)
    ordered_ids = [it.sample_id for it in load_eval_set(set_path).items]

    def _preds_for(mode: str) -> list[str]:
        if mode == "EXACT":
            return [id_to_label[sid] for sid in ordered_ids]
        if mode == "PARTIAL":
            # Drop f3 (\sqrt{x}+1, 6 tokens) -> 6 / 17 = 0.3529 short CER
            return ["" if sid == "f3" else id_to_label[sid] for sid in ordered_ids]
        return [mode for _ in ordered_ids]

    judge = FakeJudge(_preds_for(human_pred) + _preds_for(model_pred), name="fake-gate")
    out_dir = tmp_path / f"out_{case}"
    rc = cli.main(
        [
            "--set",
            str(set_path),
            "--systems",
            "human",
            "model",
            "--checkpoint",
            str(ckpt),
            "--out",
            str(out_dir),
            "--data-root",
            str(root),
            "--device",
            "cpu",
            "--max-ink-len",
            "16",
            "--gate",
        ],
        judge=judge,
    )
    assert rc == expected_rc
    data = json.loads((out_dir / "results.json").read_text(encoding="utf-8"))
    assert data["gate"]["outcome"] == expected_outcome
    assert data["gate"]["passed"] is (expected_rc == 0)


def _load_pilot_script():
    path = REPO_ROOT / "scripts" / "pilot_report.py"
    spec = importlib.util.spec_from_file_location("pilot_report_cli_agree", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_eval_legibility_and_pilot_report_gates_agree_on_shuffled_control_and_short_eos(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Both CLIs must invoke the single unified gate and never disagree."""
    from .conftest import fake_strokes, inkml
    from deepcursive.eval.sets import load_eval_set
    from deepcursive.eval.systems import ModelSystem, SampleOutput

    eval_cli = _load_eval_script()
    pilot_cli = _load_pilot_script()

    rng = np.random.default_rng(123)
    root = tmp_path / "mw"
    valid_dir = root / "valid"
    valid_dir.mkdir(parents=True)
    # 2 formulas per quartile: q1 and q2 differ only in last digit so constant-per-quartile
    # model predictions get M = 2/12 = 0.1667 <= U+0.25 yet shuffled_cer = 2/12 -> ratio = 1.0!
    entries = [
        ("a0", "x+1"),  # q1 (3 tok)
        ("a1", "x+2"),  # q1 (3 tok)
        ("b0", "y+1+0"),  # q2 (5 tok)
        ("b1", "y+2+0"),  # q2 (5 tok)
        ("c0", "a+b+c+1"),  # q3 (7 tok)
        ("c1", "a+b+c+2"),  # q3 (7 tok)
        ("d0", "p+q+r+s+1"),  # q4 (9 tok)
        ("d1", "p+q+r+s+2"),  # q4 (9 tok)
    ]
    for sid, lbl in entries:
        (valid_dir / f"{sid}.inkml").write_text(
            inkml(lbl, fake_strokes("short", rng)), encoding="utf-8"
        )
    eval_set = build_eval_set("valid", per_quartile=2, seed=0, root=root)
    set_path = write_eval_set(eval_set, tmp_path / "devset.txt")
    ordered_items = load_eval_set(set_path).items
    id_to_label = dict(entries)
    ckpt = _make_checkpoint(tmp_path / "last.pt", [lbl for _, lbl in entries], force_eos=True)

    # Scenario A: M = 2/16 = 0.125 <= U+0.25, finished=100%, but shuffled_ratio = 1.0 > 0.5 -> partial_fail (rc=1)
    human_preds = [id_to_label[it.sample_id] for it in ordered_items]
    const_preds = [
        {"q1": "x+1", "q2": "y+1+0", "q3": "a+b+c+1", "q4": "p+q+r+s+1"}[it.quartile]
        for it in ordered_items
    ]
    out_shuf = tmp_path / "eval_shuf"
    rc_eval_shuf = eval_cli.main(
        [
            "--set", str(set_path), "--systems", "human", "model",
            "--checkpoint", str(ckpt), "--out", str(out_shuf),
            "--data-root", str(root), "--device", "cpu", "--max-ink-len", "16", "--gate",
        ],
        judge=FakeJudge(human_preds + const_preds, name="fake-shuf"),
    )
    out_pilot_shuf = tmp_path / "pilot_shuf"
    rc_pilot_shuf = pilot_cli.main(
        [
            "--final", str(out_shuf / "results.json"),
            "--out", str(out_pilot_shuf),
            "--data-root", str(tmp_path / "no_mw"),
            "--bootstrap", "100", "--gate",
        ]
    )
    eval_gate_a = json.loads((out_shuf / "results.json").read_text(encoding="utf-8"))["gate"]
    pilot_gate_a = json.loads((out_pilot_shuf / "pilot_report.json").read_text(encoding="utf-8"))["gate"]
    assert rc_eval_shuf == rc_pilot_shuf == 1
    assert eval_gate_a == pilot_gate_a
    assert eval_gate_a["outcome"] == "partial_fail"
    assert eval_gate_a["checks"]["cer_pass"] is True
    assert eval_gate_a["checks"]["finished_rate"] is True
    assert eval_gate_a["checks"]["shuffled_control"] is False

    # Scenario B (Review 2 counterexample): short 100% finished, long 0% finished, exact preds -> BOTH pass (rc=0)
    real_generate = ModelSystem.generate

    def _short_only_finished(self, formulas, *, num_samples=1, seed=0):
        res = real_generate(self, formulas, num_samples=num_samples, seed=seed)
        patched = []
        for item, samps in zip(formulas, res):
            is_short = item.quartile in ("q1", "q2")
            patched.append(
                [
                    SampleOutput(
                        strokes=s.strokes,
                        unsupported_reason=s.unsupported_reason,
                        finished=is_short,
                        n_tokens=s.n_tokens,
                    )
                    for s in samps
                ]
            )
        return patched

    monkeypatch.setattr(ModelSystem, "generate", _short_only_finished)
    out_eos = tmp_path / "eval_short_eos"
    rc_eval_eos = eval_cli.main(
        [
            "--set", str(set_path), "--systems", "human", "model",
            "--checkpoint", str(ckpt), "--out", str(out_eos),
            "--data-root", str(root), "--device", "cpu", "--max-ink-len", "16", "--gate",
        ],
        judge=FakeJudge(human_preds + human_preds, name="fake-eos"),
    )
    out_pilot_eos = tmp_path / "pilot_short_eos"
    rc_pilot_eos = pilot_cli.main(
        [
            "--final", str(out_eos / "results.json"),
            "--out", str(out_pilot_eos),
            "--data-root", str(tmp_path / "no_mw"),
            "--bootstrap", "100", "--gate",
        ]
    )
    eval_gate_b = json.loads((out_eos / "results.json").read_text(encoding="utf-8"))["gate"]
    pilot_gate_b = json.loads((out_pilot_eos / "pilot_report.json").read_text(encoding="utf-8"))["gate"]
    assert rc_eval_eos == rc_pilot_eos == 0
    assert eval_gate_b == pilot_gate_b
    assert eval_gate_b["outcome"] == "pass"
    assert eval_gate_b["short_finished_rate"] == pytest.approx(1.0)


def test_unsupported_short_formula_penalized_consistently_in_eval_and_pilot_report(
    tmp_path: Path,
):
    """Unsupported model formula in short subset counts as unfinished & CER=1 (all deletions)."""
    from deepcursive.eval.sets import load_eval_set

    eval_cli = _load_eval_script()
    pilot_cli = _load_pilot_script()
    root, set_path, entries = _make_fake_dataset_and_set(tmp_path)
    # Exclude f3 ("\sqrt{x}+1", q2, 6 tokens) from vocab so model rejects a SHORT formula!
    ckpt = _make_checkpoint(
        tmp_path / "no_sqrt.pt",
        [lbl for sid, lbl in entries if sid != "f3"],
        force_eos=True,
    )
    id_to_label = dict(entries)
    ordered_ids = [it.sample_id for it in load_eval_set(set_path).items]
    human_preds = [id_to_label[sid] for sid in ordered_ids]
    # Model generates exact predictions for every formula it supports (all except f3).
    model_preds = [id_to_label[sid] for sid in ordered_ids if sid != "f3"]

    out_eval = tmp_path / "eval_unsup"
    rc_eval = eval_cli.main(
        [
            "--set", str(set_path), "--systems", "human", "model",
            "--checkpoint", str(ckpt), "--out", str(out_eval),
            "--data-root", str(root), "--device", "cpu", "--max-ink-len", "16", "--gate",
        ],
        judge=FakeJudge(human_preds + model_preds, name="fake-unsup"),
    )
    out_pilot = tmp_path / "pilot_unsup"
    rc_pilot = pilot_cli.main(
        [
            "--final", str(out_eval / "results.json"),
            "--out", str(out_pilot),
            "--data-root", str(tmp_path / "no_mw"),
            "--bootstrap", "100", "--gate",
        ]
    )

    eval_data = json.loads((out_eval / "results.json").read_text(encoding="utf-8"))
    pilot_data = json.loads((out_pilot / "pilot_report.json").read_text(encoding="utf-8"))
    pilot_md = (out_pilot / "pilot_report.md").read_text(encoding="utf-8")

    # 4 short formulas: total ref tokens = 1 + 3 + 7 + 6 = 17; f3 (6 tokens) is unsupported -> 6 deletions!
    # U = 0.0 on all 4 short formulas; M = 6/17 = 0.3529 on all 4 short formulas; short finished = 3/4 = 0.75
    assert rc_eval == rc_pilot == 1
    assert eval_data["gate"] == pilot_data["gate"]
    gate = eval_data["gate"]
    assert gate["outcome"] == "partial_fail"
    assert gate["human_short_cer"] == pytest.approx(0.0)
    assert gate["model_short_cer"] == pytest.approx(6 / 17)
    assert gate["short_finished_rate"] == pytest.approx(3 / 4)
    assert set(gate["failed_conditions"]) == {"model_cer", "finished_rate"}

    # Model subset counts and support rates agree across both reports
    m_eval = eval_data["systems"]["model"]
    m_pilot = pilot_data["final"]["systems"]["model"]
    assert m_eval["supported"] == 7 and m_eval["total"] == 8
    assert m_eval["short_supported"] == 3 and m_eval["short_total"] == 4
    assert m_eval["subsets"]["short"]["count"] == 4
    assert m_eval["subsets"]["short"]["deletions"] == 6
    assert m_eval["subsets"]["short"]["cer"] == pytest.approx(6 / 17)
    assert m_pilot["support"]["short"]["supported"] == 3
    assert m_pilot["support"]["short"]["total"] == 4
    assert m_pilot["support"]["short"]["rate"] == pytest.approx(0.75)
    assert m_pilot["metrics"]["short"]["deletions"] == 6
    assert m_pilot["metrics"]["short"]["cer"] == pytest.approx(6 / 17)
    assert pilot_data["final"]["model_minus_human"]["short"]["count"] == 4
    assert pilot_data["final"]["model_minus_human"]["short"]["delta"] == pytest.approx(6 / 17)
    # Markdown prints support share
    assert "3/4 (75.0 %)" in pilot_md
    assert "7/8 (87.5 %)" in pilot_md
