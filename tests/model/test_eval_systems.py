"""Unit tests for evaluation formula systems (human, mathtext, model)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from deepcursive.engines.base import UnsupportedFormula
from deepcursive.eval.systems import (
    EvalFormula,
    HumanSystem,
    MathtextSystem,
    ModelSystem,
)
from deepcursive.ink import FormulaInk
from deepcursive.model.inkcode import InkCodec
from deepcursive.model.latex_tokens import LatexVocab
from deepcursive.model.net import InkTransformer, ModelConfig


def _dummy_stroke() -> np.ndarray:
    return np.array([[0.0, 0.0], [10.0, 10.0]], dtype=np.float32)


def _write_tiny_checkpoint(path: Path, *, max_latex_len: int = 16, max_ink_len: int = 32) -> Path:
    codec = InkCodec()
    vocab = LatexVocab.build(["x^{2}", "a+b", "y"])
    cfg = ModelConfig(
        ink_vocab=codec.vocab_size,
        latex_vocab=len(vocab),
        d_model=32,
        n_heads=2,
        enc_layers=1,
        dec_layers=1,
        max_latex_len=max_latex_len,
        max_ink_len=max_ink_len,
    )
    torch.manual_seed(0)
    model = InkTransformer(cfg, codec)
    payload = {
        "model": model.state_dict(),
        "model_config": cfg.to_dict(),
        "codec": codec.to_config(),
        "latex_vocab": vocab.tokens,
        "state": {"step": 10, "epoch": 1, "best_val_loss": 2.5},
    }
    torch.save(payload, path)
    return path


def test_human_system_handles_valid_and_empty():
    formulas = [
        EvalFormula("f1", "q1", "x^{2}", [_dummy_stroke()]),
        EvalFormula("f2", "q1", "y", []),
    ]
    sys_h = HumanSystem()
    assert sys_h.available is True
    out = sys_h.generate(formulas)
    assert len(out) == 2
    assert out[0][0].supported is True
    assert len(out[0][0].strokes) == 1
    assert out[1][0].supported is False
    assert out[1][0].unsupported_reason == "empty_strokes"


def test_mathtext_system_reports_unavailable_without_crashing(monkeypatch: pytest.MonkeyPatch):
    # Force DEEPCURSIVE_DATA to a nonexistent path so the lazy symbol bank lookup fails.
    monkeypatch.setenv("DEEPCURSIVE_DATA", "/nonexistent-deepcursive-data")
    sys_m = MathtextSystem()
    assert sys_m.name == "mathtext"
    assert sys_m.available is False
    assert sys_m.unavailable_reason is not None
    assert "MathtextEngine" in sys_m.unavailable_reason
    assert "SymbolBankUnavailable" in sys_m.unavailable_reason


def test_mathtext_system_reports_unavailable_on_import_error(monkeypatch: pytest.MonkeyPatch):
    import importlib

    real_import = importlib.import_module

    def _fail_mathtext(name: str, *args, **kwargs):
        if name == "deepcursive.engines.mathtext":
            raise ImportError("no mathtext module")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(importlib, "import_module", _fail_mathtext)
    sys_m = MathtextSystem()
    assert sys_m.available is False
    assert sys_m.unavailable_reason is not None
    assert "MathtextEngine unavailable" in sys_m.unavailable_reason


def test_mathtext_system_with_mock_engine_counts_unsupported():
    class _StubEngine:
        name = "mathtext"

        def render(self, latex: str, rng: np.random.Generator) -> FormulaInk:
            if r"\begin{matrix}" in latex:
                raise UnsupportedFormula("matrices not supported")
            return FormulaInk(strokes=[_dummy_stroke()], width=1.0, height=1.0, depth=0.0)

    sys_m = MathtextSystem(engine=_StubEngine())
    assert sys_m.available is True
    formulas = [
        EvalFormula("f1", "q1", "a+b", [_dummy_stroke()]),
        EvalFormula("f2", "q4", r"\begin{matrix}1&2\\ 3&4\end{matrix}", [_dummy_stroke()]),
    ]
    out = sys_m.generate(formulas, seed=0)
    assert out[0][0].supported is True
    assert out[1][0].supported is False
    assert out[1][0].unsupported_reason == "matrices not supported"


def test_model_system_unsupported_eos_tracking_and_multisample(tmp_path: Path):
    ckpt = _write_tiny_checkpoint(tmp_path / "last.pt", max_latex_len=10, max_ink_len=24)
    sys_model = ModelSystem(
        ckpt, device="cpu", temperature=0.7, top_p=0.95, max_len=24, batch_size=2
    )
    assert sys_model.available is True

    formulas = [
        EvalFormula("ok1", "q1", "x^{2}", [_dummy_stroke()]),
        EvalFormula("unk", "q1", r"\alpha+x", [_dummy_stroke()]),  # unknown token \alpha
        EvalFormula("long", "q4", "a+b+a+b+a+b", [_dummy_stroke()]),  # 11 tokens + BOS/EOS = 13 > 10
        EvalFormula("ok2", "q2", "a+b", [_dummy_stroke()]),
    ]

    out1 = sys_model.generate(formulas, num_samples=1, seed=0)
    out2 = sys_model.generate(formulas, num_samples=2, seed=0)

    # Unsupported entries do not crash and carry clear reasons.
    assert out1[1][0].supported is False
    assert "unknown_tokens" in (out1[1][0].unsupported_reason or "")
    assert out1[2][0].supported is False
    assert "latex_too_long" in (out1[2][0].unsupported_reason or "")

    # Supported entries produce strokes + boolean finished flag + token length.
    for idx in (0, 3):
        assert out1[idx][0].supported is True
        assert isinstance(out1[idx][0].finished, bool)
        assert isinstance(out1[idx][0].n_tokens, int) and out1[idx][0].n_tokens >= 1

        # Multi-sample returns 2 samples and sample 0 matches num_samples=1 identically.
        assert len(out2[idx]) == 2
        assert out2[idx][0].finished == out1[idx][0].finished
        assert out2[idx][0].n_tokens == out1[idx][0].n_tokens
        assert len(out2[idx][0].strokes) == len(out1[idx][0].strokes)


def test_model_system_missing_checkpoint_marks_unavailable(tmp_path: Path):
    sys_model = ModelSystem(tmp_path / "does_not_exist.pt", device="cpu")
    assert sys_model.available is False
    assert "Checkpoint not found" in (sys_model.unavailable_reason or "")
