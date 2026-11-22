"""Tests for ModelEngine enhancements: defaults, CPU device, early abort, style selection, splitting."""

from __future__ import annotations

import io
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from deepcursive import cli
from deepcursive.engines.base import UnsupportedFormula
from deepcursive.engines.mathtext import MathtextEngine
from deepcursive.engines.model import (
    DEFAULT_DEVICE,
    DEFAULT_SAMPLES,
    ENV_CHECKPOINT,
    ENV_DEVICE,
    INK_TOKENS_BASE,
    INK_TOKENS_PER_LATEX,
    REASON_NO_CANDIDATE_PASSED,
    REASON_OUT_OF_VOCAB,
    CandidateBounds,
    ModelEngine,
    _reference_geometry,
    compute_candidate_bounds,
    dynamic_max_ink_len,
    is_runaway_strokes,
    resolve_device,
    split_formula_latex,
    stitch_formula_pieces,
)
from deepcursive.eval.continuation import shear_strokes, slant_deg
from deepcursive.eval.judges import FakeJudge
from deepcursive.ink import FormulaInk
from deepcursive.model.inkcode import EOS as INK_EOS, InkCodec
from deepcursive.model.latex_tokens import SPECIALS, LatexVocab
from deepcursive.model.net import InkTransformer, ModelConfig
from deepcursive.render import parse, render_document, report


def _make_vocab() -> LatexVocab:
    tokens = list(SPECIALS) + list("abcdxy012+=^_{}()") + [r"\frac", r"\leq", r"\approx", r"\left", r"\right"]
    return LatexVocab(tokens)


def _encode_strokes(codec: InkCodec, strokes: list[np.ndarray], *, finished: bool = True) -> list[int]:
    toks = codec.encode(strokes).tolist()
    if not finished:
        assert toks[-1] == INK_EOS
        toks = toks[:-1]
    return toks


def _vertical_glyph(slant_degrees: float = 0.0, scale: float = 1.0) -> list[np.ndarray]:
    """Two-stroke tall 'H'-like shape with controllable slant and height."""
    s1 = np.array([[0.0, 0.0], [0.0, 1.0 * scale]], dtype=np.float32)
    s2 = np.array([[0.6 * scale, 0.0], [0.6 * scale, 1.0 * scale]], dtype=np.float32)
    s3 = np.array([[0.0, 0.5 * scale], [0.6 * scale, 0.5 * scale]], dtype=np.float32)
    strokes = [s1, s2, s3]
    if slant_degrees != 0.0:
        strokes = [s.astype(np.float32) for s in shear_strokes(strokes, slant_degrees)]
    return strokes


class _CustomStrokeModel:
    """Fake model returning caller-specified stroke sets per candidate index."""

    def __init__(
        self,
        codec: InkCodec,
        candidate_strokes: list[list[np.ndarray]],
        *,
        max_latex_len: int = 32,
        finished_flags: list[bool] | None = None,
    ) -> None:
        self.codec = codec
        self.candidate_strokes = candidate_strokes
        self.finished_flags = finished_flags
        self.config = SimpleNamespace(max_latex_len=max_latex_len)
        self._param = torch.zeros(1)
        self.recorded_max_lens: list[int] = []
        self.recorded_batches: list[int] = []

    def parameters(self):
        return iter([self._param])

    def generate(
        self,
        latex: torch.Tensor,
        source: torch.Tensor | None = None,
        max_len: int = 1024,
        temperature: float = 0.7,
        top_p: float = 0.95,
        generator: torch.Generator | None = None,
    ) -> list[list[int]]:
        del source, temperature, top_p, generator
        batch = int(latex.shape[0])
        self.recorded_batches.append(batch)
        self.recorded_max_lens.append(int(max_len))
        out: list[list[int]] = []
        for idx in range(batch):
            st = self.candidate_strokes[idx % len(self.candidate_strokes)]
            done = True if self.finished_flags is None else self.finished_flags[idx % len(self.finished_flags)]
            out.append(_encode_strokes(self.codec, st, finished=done))
        return out


class _BatchedFakeJudge(FakeJudge):
    """FakeJudge exposing a ``batch_size`` attribute like TexTellerJudge."""

    def __init__(self, responses, *, batch_size: int = 4) -> None:
        super().__init__(responses)
        self.batch_size = batch_size


def test_default_samples_and_device_resolution(monkeypatch):
    assert DEFAULT_SAMPLES == 8
    assert DEFAULT_DEVICE == "cpu"

    monkeypatch.delenv(ENV_DEVICE, raising=False)
    assert resolve_device() == "cpu"
    assert resolve_device(None) == "cpu"
    assert resolve_device("mps") == "mps"

    monkeypatch.setenv(ENV_DEVICE, "cuda")
    assert resolve_device() == "cuda"
    assert resolve_device("cpu") == "cpu"  # explicit overrides env

    codec = InkCodec()
    vocab = _make_vocab()
    fake = _CustomStrokeModel(codec, [_vertical_glyph(0.0)])
    monkeypatch.delenv(ENV_DEVICE, raising=False)
    eng = ModelEngine(model=fake, codec=codec, vocab=vocab, use_cache=False, verify="off")
    assert eng.samples == 8
    assert eng.device_name == "cpu"


def test_dynamic_ink_cap_derived_from_latex_length():
    assert dynamic_max_ink_len("x") == INK_TOKENS_PER_LATEX * 1 + INK_TOKENS_BASE
    assert dynamic_max_ink_len("a+b=c") == INK_TOKENS_PER_LATEX * 5 + INK_TOKENS_BASE
    assert dynamic_max_ink_len("a" * 100, ceiling=1024) == 1024
    assert dynamic_max_ink_len("a+b=c", ceiling=100) == 100

    codec = InkCodec()
    vocab = _make_vocab()
    fake = _CustomStrokeModel(codec, [_vertical_glyph(0.0)])
    eng = ModelEngine(
        samples=2,
        verify="off",
        use_cache=False,
        model=fake,
        codec=codec,
        vocab=vocab,
    )
    eng.render("a+b", np.random.default_rng(0))
    assert fake.recorded_max_lens == [INK_TOKENS_PER_LATEX * 3 + INK_TOKENS_BASE]

    # Disabling dynamic cap falls back to fixed max_ink_len
    eng_fixed = ModelEngine(
        samples=2,
        verify="off",
        use_cache=False,
        max_ink_len=512,
        dynamic_ink_cap=False,
        model=fake,
        codec=codec,
        vocab=vocab,
    )
    eng_fixed.render("a+b", np.random.default_rng(0))
    assert fake.recorded_max_lens[-1] == 512


def test_runaway_geometry_rejection_skips_judge():
    codec = InkCodec()
    vocab = _make_vocab()
    # Candidate 0: huge single horizontal stroke (12 units wide on "a+b", ref ~3u)
    runaway_stroke = [np.array([[0.0, 0.0], [12.0, 0.0]], dtype=np.float32)]
    # Candidate 1: ink jumps 15 units away vertically (escapes mathtext bbox)
    escaped_ink = [
        np.array([[0.0, 0.0], [0.5, 0.5]], dtype=np.float32),
        np.array([[0.0, 15.0], [0.5, 15.5]], dtype=np.float32),
    ]
    # Candidate 2: normal compact strokes
    normal = _vertical_glyph(0.0, scale=1.0)

    bounds = compute_candidate_bounds(_reference_geometry("a+b"))
    assert bounds is not None
    assert is_runaway_strokes(runaway_stroke, bounds) is True
    assert is_runaway_strokes(escaped_ink, bounds) is True
    assert is_runaway_strokes(normal, bounds) is False

    fake = _CustomStrokeModel(codec, [runaway_stroke, escaped_ink, normal])
    judge = FakeJudge(["a+b"])  # only 1 image should reach the judge!
    eng = ModelEngine(
        samples=3,
        verify="on",
        judge=judge,
        use_cache=False,
        model=fake,
        codec=codec,
        vocab=vocab,
    )
    ink = eng.render("a+b", np.random.default_rng(0))
    assert len(ink.strokes) == 3
    assert judge.call_sizes == [1]
    stats = eng.stats_summary()
    assert stats["geometry_rejected"] == 2
    assert stats["judge_batches"] == 1
    assert stats["judge_images"] == 1


def test_ink_transformer_online_abort_bounds_stops_early():
    codec = InkCodec()
    vocab = _make_vocab()
    cfg = ModelConfig(
        ink_vocab=codec.vocab_size,
        latex_vocab=len(vocab),
        d_model=32,
        n_heads=2,
        enc_layers=1,
        dec_layers=1,
        ff_mult=2,
        dropout=0.0,
        max_latex_len=16,
    )
    torch.manual_seed(0)
    net = InkTransformer(cfg, codec).eval()
    latex = torch.tensor([vocab.encode("x+1")] * 4, dtype=torch.long)

    # Tight bounds (0.01 model units) force immediate abort after the first stroke starts/steps.
    tight = (0.01, 0.01, 0.01, 0.01, 0.01)
    gen = torch.Generator().manual_seed(0)
    rows = net.generate(latex, max_len=200, temperature=1.0, top_p=0.95, generator=gen, abort_bounds=tight)
    assert len(rows) == 4
    # Every row stopped early well before max_len=200 and none emitted EOS.
    assert all(len(r) < 40 for r in rows)
    assert all(INK_EOS not in r for r in rows)


def test_style_selection_picks_closest_slant_within_first_passing_batch():
    codec = InkCodec()
    vocab = _make_vocab()
    # 8 candidates: batch 1 has indices 0..3 (slants -15, +9, +25, -5);
    # batch 2 has indices 4..7 and must NOT be read by the judge once batch 1 passes.
    cands = [
        _vertical_glyph(-15.0),
        _vertical_glyph(9.0),
        _vertical_glyph(25.0),
        _vertical_glyph(-5.0),
        _vertical_glyph(8.5),
        _vertical_glyph(8.5),
        _vertical_glyph(8.5),
        _vertical_glyph(8.5),
    ]
    fake = _CustomStrokeModel(codec, cands)
    judge = _BatchedFakeJudge(["a+b"] * 4, batch_size=4)
    eng = ModelEngine(
        samples=8,
        verify="on",
        judge=judge,
        use_cache=False,
        target_slant=8.5,
        style_select=True,
        model=fake,
        codec=codec,
        vocab=vocab,
    )
    ink = eng.render("a+b", np.random.default_rng(0))
    # Stopped after first batch of 4!
    assert judge.call_sizes == [4]
    # Selected candidate 1 (~+9 deg), closest to target 8.5 deg.
    measured = slant_deg(ink.strokes)
    assert abs(measured - 9.0) < 3.5

    # With style_select=False, picks candidate 0 (~-15 deg).
    judge_first = _BatchedFakeJudge(["a+b"] * 4, batch_size=4)
    eng_first = ModelEngine(
        samples=8,
        verify="on",
        judge=judge_first,
        use_cache=False,
        target_slant=8.5,
        style_select=False,
        model=fake,
        codec=codec,
        vocab=vocab,
    )
    ink_first = eng_first.render("a+b", np.random.default_rng(0))
    assert judge_first.call_sizes == [4]
    assert slant_deg(ink_first.strokes) < -8.0


def test_split_formula_latex_respects_braces_and_delimiters():
    # Must NOT split inside \frac{...}{...} or \left(...\right)
    parts = split_formula_latex(r"\frac{a+b}{c+d} + \left(x+y\right) = a + b + c + d", max_tokens=12)
    texts = [p for p, _ in parts]
    assert len(parts) >= 2
    assert any(r"\frac{a+b}{c+d}" in t for t in texts)
    assert any(r"\left(x+y\right)" in t for t in texts)

    # Unsplittable expression inside braces stays as 1 piece even with force_split
    single = split_formula_latex(r"\frac{a+b+c+d+x+y}{a+b+c+d}", max_tokens=5, force_split=True)
    assert len(single) == 1

    # Wide space (\qquad) splits cleanly and records separator
    spaced = split_formula_latex(r"a + b = c, \qquad x + y = 0", max_tokens=10)
    assert len(spaced) == 2
    assert spaced[0] == ("a + b = c,", "")
    assert spaced[1] == ("x + y = 0", r"\qquad")


def test_split_long_partial_model_and_mathtext_fallback_with_cache(tmp_path, synthetic_bank):
    codec = InkCodec()
    vocab = _make_vocab()
    fake = _CustomStrokeModel(codec, [_vertical_glyph(0.0)], max_latex_len=32)
    fallback = MathtextEngine(synthetic_bank)
    cache_dir = tmp_path / "split-cache"

    # Whole formula has \alpha (OOV) on the left and "a+b" (in-vocab) on the right:
    # splitting lets mathtext render "\alpha" and model render "= a + b".
    judge = FakeJudge(["= a + b", "= a + b"])
    eng = ModelEngine(
        samples=2,
        verify="on",
        judge=judge,
        cache_dir=cache_dir,
        use_cache=True,
        split_long="on",
        split_max_tokens=10,
        fallback_engine=fallback,
        model=fake,
        codec=codec,
        vocab=vocab,
        checkpoint_id="split-test-ckpt",
    )
    doc = parse(r"Test: $\alpha = a + b$ i $x$.", "markdown")
    # Also allow "x" to pass whole
    judge_full = FakeJudge(["= a + b", "= a + b", "x", "x"])
    eng._judge = judge_full
    res = render_document(doc, engine=eng, seed=3, bank=synthetic_bank)

    assert res.engine_stats is not None
    assert res.engine_stats["model"] == 1
    assert res.engine_stats["model_split"] == 1
    assert res.engine_stats["split_pieces_model"] == 1
    assert res.engine_stats["split_pieces_total"] == 2
    assert res.engine_stats["mathtext"] == 0

    buf = io.StringIO()
    report(res, file=buf)
    out = buf.getvalue()
    assert "model=1, split=1 (1/2 model pieces, 50%)" in out

    # Warm cache replay: zero model/judge calls, identical PDF and split stats
    fake2 = _CustomStrokeModel(codec, [_vertical_glyph(0.0)], max_latex_len=32)
    judge2 = FakeJudge("unused")
    eng2 = ModelEngine(
        samples=2,
        verify="on",
        judge=judge2,
        cache_dir=cache_dir,
        use_cache=True,
        split_long="on",
        split_max_tokens=10,
        fallback_engine=fallback,
        model=fake2,
        codec=codec,
        vocab=vocab,
        checkpoint_id="split-test-ckpt",
    )
    res2 = render_document(doc, engine=eng2, seed=3, bank=synthetic_bank)
    assert res2.pdf == res.pdf
    assert fake2.recorded_batches == []
    assert judge2.call_sizes == []
    assert res2.engine_stats is not None
    assert res2.engine_stats["model"] == 1
    assert res2.engine_stats["model_split"] == 1
    assert res2.engine_stats["split_pieces_model"] == 1
    assert res2.engine_stats["split_pieces_total"] == 2
    assert res2.engine_stats["cache_hits"] == 2


def test_split_long_all_pieces_fail_falls_back_cleanly(synthetic_bank):
    codec = InkCodec()
    vocab = _make_vocab()
    fake = _CustomStrokeModel(codec, [_vertical_glyph(0.0)], max_latex_len=32)
    fallback = MathtextEngine(synthetic_bank)
    # Judge rejects everything -> neither whole nor any piece passes -> must raise UnsupportedFormula
    eng = ModelEngine(
        samples=2,
        verify="on",
        judge=FakeJudge("wrong"),
        use_cache=False,
        split_long="on",
        split_max_tokens=4,
        fallback_engine=fallback,
        model=fake,
        codec=codec,
        vocab=vocab,
    )
    with pytest.raises(UnsupportedFormula):
        eng.render("a + b = c + d", np.random.default_rng(0))
    assert eng.model_count == 0
    assert eng.model_split_count == 0
    assert eng.fallback_reasons[REASON_NO_CANDIDATE_PASSED] == 1


def test_stitch_formula_pieces_aligns_baseline_and_advances_x():
    p1 = FormulaInk(strokes=[np.array([[0.0, -0.5], [0.8, 0.0]], dtype=np.float32)], width=0.8, height=0.5, depth=0.0)
    p2 = FormulaInk(strokes=[np.array([[0.1, -0.4], [0.9, 0.1]], dtype=np.float32)], width=0.9, height=0.4, depth=0.1)
    stitched = stitch_formula_pieces([p1, p2], [("a", ""), ("= b", "")])
    assert len(stitched.strokes) == 2
    # Second piece starts strictly to the right of first piece by mathtext gap
    p1_xmax = float(stitched.strokes[0][:, 0].max())
    p2_xmin = float(stitched.strokes[1][:, 0].min())
    assert p2_xmin - p1_xmax >= 0.20
    assert stitched.height == pytest.approx(0.5, abs=1e-5)
    assert stitched.depth == pytest.approx(0.1, abs=1e-5)


def test_cli_new_options_device_and_split_long(tmp_path, monkeypatch, synthetic_bank):
    from deepcursive import render as render_mod

    monkeypatch.setattr(render_mod, "default_bank", lambda: synthetic_bank)
    src = tmp_path / "doc.md"
    src.write_text("Tekst $x$.\n", encoding="utf-8")
    out = tmp_path / "doc.pdf"

    with pytest.raises(SystemExit) as exc:
        cli.main(["render", str(src), "--split-long", "auto"])
    assert exc.value.code == 2

    monkeypatch.setenv(ENV_CHECKPOINT, str(tmp_path / "missing.pt"))
    rc = cli.main([
        "render",
        str(src),
        "-o",
        str(out),
        "--engine",
        "model",
        "--device",
        "cpu",
        "--split-long",
        "on",
    ])
    assert rc == 0
    assert out.read_bytes().startswith(b"%PDF")
