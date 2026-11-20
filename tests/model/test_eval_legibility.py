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

    # Model N=1 and best-of-2 both reported; f7 counted unsupported
    model_n1 = data["systems"]["model"]
    model_b2 = data["systems"]["model_best_of_2"]
    assert model_n1["supported"] == 7 and model_n1["unsupported"] == 1
    assert model_n1["same_judge_selection"] is False
    assert model_b2["same_judge_selection"] is True
    assert model_b2["subsets"]["all"]["cer"] == 0.0
    assert model_n1["subsets"]["all"]["cer"] > 0.0
    assert model_n1["finished_rate"] == pytest.approx(1.0)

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
        # Case 4: human exact (U=0.0), model exact, but never finishes EOS (max_ink_len too short / no EOS bias) -> full_fail (rc=1)
        ("full_fail_eos", "EXACT", "EXACT", False, "full_fail", 1),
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
