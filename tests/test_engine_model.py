"""Tests for ModelEngine: verification, fallbacks, caching, reproducibility, geometry, CLI."""

from __future__ import annotations

import io
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from deepcursive import cli
from deepcursive.engines import model as model_mod
from deepcursive.engines.base import UnsupportedFormula
from deepcursive.engines.mathtext import MathtextEngine
from deepcursive.engines.model import (
    ENV_CHECKPOINT,
    REASON_JUDGE_UNAVAILABLE,
    REASON_NO_CANDIDATE_PASSED,
    REASON_OUT_OF_VOCAB,
    REASON_TOO_LONG,
    ModelEngine,
    place_model_ink,
    resolve_checkpoint_path,
)
from deepcursive.engines.registry import get_engine
from deepcursive.eval.judges import FakeJudge, JudgeError
from deepcursive.model.inkcode import EOS as INK_EOS, InkCodec
from deepcursive.model.latex_tokens import SPECIALS, LatexVocab
from deepcursive.render import parse, render_document, report


def _make_vocab() -> LatexVocab:
    tokens = list(SPECIALS) + list("abxy012+=^_{}()") + [r"\frac"]
    return LatexVocab(tokens)


def _sample_stroke_tokens(codec: InkCodec, dx: float = 0.0, dy: float = 0.0, finished: bool = True) -> list[int]:
    """Encode a simple 2-stroke glyph using the real InkCodec."""
    s1 = np.array([[0.0 + dx, 0.0 + dy], [1.0 + dx, 1.0 + dy]], dtype=np.float32)
    s2 = np.array([[1.0 + dx, 0.0 + dy], [0.0 + dx, 1.0 + dy]], dtype=np.float32)
    toks = codec.encode([s1, s2]).tolist()
    if not finished:
        assert toks[-1] == INK_EOS
        toks = toks[:-1]
    return toks


class _FakeModel:
    """Minimal stand-in for InkTransformer usable with ``sample_formulas``."""

    def __init__(
        self,
        codec: InkCodec,
        *,
        max_latex_len: int = 12,
        finished_pattern: tuple[bool, ...] | None = None,
    ) -> None:
        self.codec = codec
        self.config = SimpleNamespace(max_latex_len=max_latex_len)
        self._param = torch.zeros(1)
        self.finished_pattern = finished_pattern
        self.generate_calls: list[tuple[int, int]] = []  # (batch_size, seq_len)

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
        del source, max_len, temperature, top_p
        batch, seq_len = int(latex.shape[0]), int(latex.shape[1])
        self.generate_calls.append((batch, seq_len))
        out: list[list[int]] = []
        for idx in range(batch):
            jitter = float(torch.randint(0, 100, (1,), generator=generator).item()) * 0.003
            is_done = True
            if self.finished_pattern is not None:
                is_done = self.finished_pattern[idx % len(self.finished_pattern)]
            # Distinct small shift per candidate index so candidate selection is observable.
            out.append(_sample_stroke_tokens(self.codec, dx=0.1 * idx + jitter, dy=0.05 * idx, finished=is_done))
        return out


class _FailingJudge:
    name = "failing"

    def __init__(self, message: str = "worker crashed") -> None:
        self.message = message
        self.calls = 0
        self.closed = False

    def read(self, images):
        self.calls += 1
        raise JudgeError(self.message)

    def close(self) -> None:
        self.closed = True


def _make_engine(
    *,
    samples: int = 4,
    verify: str = "on",
    cer_threshold: float = 0.0,
    finished_pattern: tuple[bool, ...] | None = None,
    judge=None,
    judge_factory=None,
    cache_dir: Path | None = None,
    use_cache: bool = False,
    max_latex_len: int = 12,
    warn=None,
    checkpoint_id: str = "fake-ckpt-1",
) -> tuple[ModelEngine, _FakeModel]:
    codec = InkCodec()
    vocab = _make_vocab()
    fake_model = _FakeModel(codec, max_latex_len=max_latex_len, finished_pattern=finished_pattern)
    engine = ModelEngine(
        samples=samples,
        verify=verify,
        cer_threshold=cer_threshold,
        judge=judge,
        judge_factory=judge_factory,
        cache_dir=cache_dir,
        use_cache=use_cache,
        warn=warn,
        model=fake_model,
        codec=codec,
        vocab=vocab,
        checkpoint_id=checkpoint_id,
    )
    return engine, fake_model


def test_checkpoint_resolution_and_missing_fallback(monkeypatch, tmp_path, capsys, synthetic_bank):
    monkeypatch.delenv(ENV_CHECKPOINT, raising=False)
    monkeypatch.setenv("DEEPCURSIVE_DATA", str(tmp_path / "data"))

    # Default resolves under $DEEPCURSIVE_DATA/runs/full-v2-s/last.pt
    assert resolve_checkpoint_path() == tmp_path / "data" / "runs" / "full-v2-s" / "last.pt"

    # Environment variable overrides default
    env_path = tmp_path / "env_ckpt.pt"
    monkeypatch.setenv(ENV_CHECKPOINT, str(env_path))
    assert resolve_checkpoint_path() == env_path

    # Explicit argument overrides environment variable
    arg_path = tmp_path / "arg_ckpt.pt"
    assert resolve_checkpoint_path(arg_path) == arg_path

    # Missing checkpoint raises in ModelEngine and triggers mathtext fallback in registry
    with pytest.raises(FileNotFoundError):
        ModelEngine(checkpoint=arg_path)
    eng = get_engine("model", model_options={"checkpoint": arg_path}, bank=synthetic_bank)
    assert isinstance(eng, MathtextEngine)
    err = capsys.readouterr().err
    assert "warning:" in err and "mathtext" in err


def test_accepts_first_passing_and_skips_unfinished():
    # Candidate 0 unfinished, 1 wrong, 2 canonical match (x^{2} == x^2), 3 also matches.
    judge = FakeJudge(["y", "x^{2}", "x^2"])
    engine, fake_model = _make_engine(
        samples=4,
        finished_pattern=(False, True, True, True),
        judge=judge,
    )
    rng = np.random.default_rng(42)
    ink = engine.render("x^2", rng)

    assert len(ink.strokes) == 2
    assert ink.width > 0 and ink.height > 0
    assert fake_model.generate_calls == [(4, 5)]  # one batch of N=4
    # Only the 3 finished candidates were sent to the judge
    assert judge.call_sizes == [3]
    assert engine.stats_summary()["model"] == 1
    assert engine.stats_summary()["mathtext"] == 0

    # Verify candidate 2 (not 3) was selected by checking against a judge where only cand 2 passes
    judge_only_2 = FakeJudge(["y", "x^{2}", "z"])
    engine2, _ = _make_engine(
        samples=4,
        finished_pattern=(False, True, True, True),
        judge=judge_only_2,
    )
    ink2 = engine2.render("x^2", np.random.default_rng(42))
    assert len(ink.strokes) == len(ink2.strokes)
    for a, b in zip(ink.strokes, ink2.strokes):
        np.testing.assert_array_equal(a, b)


def test_cer_threshold_accepts_lowest_cer():
    # Ref "a+b" has 3 tokens; "a+x" has CER = 1/3, "a+y" also 1/3, "x+y" has 2/3.
    judge_strict = FakeJudge(["x+y", "a+x"])
    eng_strict, _ = _make_engine(samples=2, cer_threshold=0.0, judge=judge_strict)
    with pytest.raises(UnsupportedFormula):
        eng_strict.render("a+b", np.random.default_rng(0))
    assert eng_strict.fallback_reasons[REASON_NO_CANDIDATE_PASSED] == 1

    judge_relaxed = FakeJudge(["x+y", "a+x"])
    eng_relaxed, _ = _make_engine(samples=2, cer_threshold=0.35, judge=judge_relaxed)
    ink = eng_relaxed.render("a+b", np.random.default_rng(0))
    assert len(ink.strokes) == 2
    assert eng_relaxed.model_count == 1


def test_fallback_reasons_oov_too_long_and_failed_candidates():
    judge = FakeJudge("wrong")
    engine, fake_model = _make_engine(samples=3, max_latex_len=8, judge=judge)
    rng = np.random.default_rng(1)

    # 1) Out of vocabulary (\alpha not in fake vocab)
    with pytest.raises(UnsupportedFormula):
        engine.render(r"\alpha + x", rng)

    # 2) Too long (encoded with BOS+EOS > 8)
    with pytest.raises(UnsupportedFormula):
        engine.render("a+b+x+y+a+b", rng)

    # 3) No candidate passed judge verification
    with pytest.raises(UnsupportedFormula):
        engine.render("a+b", rng)

    assert engine.fallback_reasons == {
        REASON_OUT_OF_VOCAB: 1,
        REASON_TOO_LONG: 1,
        REASON_NO_CANDIDATE_PASSED: 1,
    }
    # Model was only sampled once (for "a+b"), not for OOV or too-long
    assert len(fake_model.generate_calls) == 1
    assert judge.call_sizes == [3]

    # 4) All candidates unfinished -> no_candidate_passed without calling judge
    judge2 = FakeJudge("a+b")
    eng_unfin, _ = _make_engine(samples=2, finished_pattern=(False, False), judge=judge2)
    with pytest.raises(UnsupportedFormula):
        eng_unfin.render("a+b", np.random.default_rng(2))
    assert eng_unfin.fallback_reasons[REASON_NO_CANDIDATE_PASSED] == 1
    assert judge2.call_sizes == []


def test_judge_unavailable_warns_once_and_skips_cache(monkeypatch, tmp_path):
    warnings: list[str] = []
    monkeypatch.setattr(model_mod, "eval_env_available", lambda: False)
    cache_dir = tmp_path / "cache"
    engine, fake_model = _make_engine(samples=2, cache_dir=cache_dir, use_cache=True, warn=warnings.append)
    rng = np.random.default_rng(0)

    for expr in ("a+b", "x+y", "a=1"):
        with pytest.raises(UnsupportedFormula):
            engine.render(expr, rng)

    assert len(warnings) == 1
    assert "judge" in warnings[0].lower() and "mathtext" in warnings[0].lower()
    assert engine.fallback_reasons[REASON_JUDGE_UNAVAILABLE] == 3
    assert fake_model.generate_calls == []  # didn't waste compute when judge env is missing
    assert not cache_dir.exists() or list(cache_dir.iterdir()) == []

    # Also handle JudgeError raised during read()
    warnings2: list[str] = []
    failing = _FailingJudge("boom")
    engine2, _ = _make_engine(
        samples=2,
        judge_factory=lambda: failing,
        cache_dir=cache_dir,
        use_cache=True,
        warn=warnings2.append,
    )
    for expr in ("a+b", "x+y"):
        with pytest.raises(UnsupportedFormula):
            engine2.render(expr, np.random.default_rng(0))
    assert len(warnings2) == 1
    assert failing.calls == 1
    assert failing.closed is True
    assert engine2.fallback_reasons[REASON_JUDGE_UNAVAILABLE] == 2


def test_verify_off_picks_first_finished_without_judge():
    judge = FakeJudge("never-called")
    engine, _ = _make_engine(
        samples=3,
        verify="off",
        finished_pattern=(False, True, True),
        judge=judge,
    )
    ink = engine.render("a+b", np.random.default_rng(5))
    assert len(ink.strokes) == 2
    assert judge.call_sizes == []
    assert engine.model_count == 1

    # All unfinished under verify="off" still falls back
    engine_unfin, _ = _make_engine(samples=2, verify="off", finished_pattern=(False, False))
    with pytest.raises(UnsupportedFormula):
        engine_unfin.render("a+b", np.random.default_rng(5))
    assert engine_unfin.fallback_reasons[REASON_NO_CANDIDATE_PASSED] == 1


def test_persistent_judge_and_cache_reproducibility(tmp_path, synthetic_bank):
    created: list[FakeJudge] = []
    closed_flags: list[bool] = []

    class _CountingJudge(FakeJudge):
        def close(self) -> None:
            closed_flags.append(True)

    def make_judge() -> _CountingJudge:
        # Accept "x", reject "a+b", accept "y"
        j = _CountingJudge(["x", "x", "wrong", "wrong", "y", "y"])
        created.append(j)
        return j

    doc = parse(r"Tekst $x$, zatim $a+b$, pa $y$ i $\alpha$.", "markdown")
    cache_dir = tmp_path / "formula-cache"

    # Run 1: cold cache
    eng1, fm1 = _make_engine(samples=2, judge_factory=make_judge, cache_dir=cache_dir, use_cache=True)
    with eng1:
        res1 = render_document(doc, engine=eng1, seed=7, bank=synthetic_bank)

    assert len(created) == 1  # persistent judge created ONCE for the whole document
    assert closed_flags == [True]  # closed cleanly
    assert len(fm1.generate_calls) == 3  # x, a+b, y (not \alpha)
    assert res1.engine_stats is not None
    assert res1.engine_stats["model"] == 2
    assert res1.engine_stats["mathtext"] == 2
    assert res1.engine_stats["reasons"] == {REASON_OUT_OF_VOCAB: 1, REASON_NO_CANDIDATE_PASSED: 1}
    assert res1.strict_failures == []  # fallback to mathtext is not a strict error

    # Run 2: warm cache, same seed -> byte-for-byte identical PDF, zero model/judge calls
    created2: list[FakeJudge] = []
    eng2, fm2 = _make_engine(
        samples=2,
        judge_factory=lambda: created2.append(FakeJudge("unused")) or created2[-1],
        cache_dir=cache_dir,
        use_cache=True,
    )
    with eng2:
        res2 = render_document(doc, engine=eng2, seed=7, bank=synthetic_bank)

    assert res2.pdf == res1.pdf
    assert fm2.generate_calls == []
    assert created2 == []  # judge not even started on full cache hit!
    assert res2.engine_stats is not None
    assert res2.engine_stats["model"] == 2
    assert res2.engine_stats["cache_hits"] == 3  # x, a+b (cached fallback), y
    assert res2.engine_stats["reasons"] == {REASON_OUT_OF_VOCAB: 1, REASON_NO_CANDIDATE_PASSED: 1}

    # Different seed -> cache miss and different PDF
    eng3, fm3 = _make_engine(samples=2, judge=FakeJudge(["x", "x", "wrong", "wrong", "y", "y"]), cache_dir=cache_dir, use_cache=True)
    res3 = render_document(doc, engine=eng3, seed=8, bank=synthetic_bank)
    assert len(fm3.generate_calls) == 3
    assert res3.pdf != res1.pdf


def test_works_without_data_dir_no_cache(monkeypatch):
    monkeypatch.setenv("DEEPCURSIVE_DATA", "/nonexistent/deepcursive-test-path")
    engine, _ = _make_engine(samples=2, judge=FakeJudge("x"), use_cache=True)
    assert engine.cache_dir is None
    ink = engine.render("x", np.random.default_rng(0))
    assert len(ink.strokes) == 2


def test_geometry_places_formulas_on_baseline():
    # Simple unit-square stroke in model coords [0, 2] x [0, 2]
    unit_sq = [np.array([[0.0, 0.0], [2.0, 0.0], [2.0, 2.0], [0.0, 2.0]], dtype=np.float32)]

    # Plain x sits on baseline (depth ~ 0, height ~ 0.55 em)
    ink_x = place_model_ink(unit_sq, "x")
    assert 0.45 <= ink_x.height <= 0.65
    assert ink_x.depth <= 0.05

    # Fraction (numerator, bar, denominator) extends both above and below baseline
    frac_strokes = [
        np.array([[0.2, 0.0], [1.0, 0.9]], dtype=np.float32),
        np.array([[0.0, 1.3], [1.2, 1.3]], dtype=np.float32),
        np.array([[0.2, 1.7], [1.0, 2.6]], dtype=np.float32),
    ]
    ink_frac = place_model_ink(frac_strokes, r"\frac{a}{b}")
    assert ink_frac.height > 0.8
    assert ink_frac.depth > 0.3

    # Subscript extends below baseline
    ink_sub = place_model_ink(unit_sq, "a_n")
    assert ink_sub.height > 0.45
    assert ink_sub.depth > 0.08

    # Flat formula ("=") scales by width without blowing up vertically
    flat = [np.array([[0.0, 0.0], [2.0, 0.01]], dtype=np.float32)]
    ink_eq = place_model_ink(flat, "=")
    assert 0.3 <= ink_eq.width <= 1.2
    assert ink_eq.height < 1.0 and ink_eq.depth < 1.0

    # Formula unsupported by mathtext still gets valid fallback geometry
    ink_unk = place_model_ink(unit_sq, r"\begin{tabular}a\end{tabular}")
    assert ink_unk.width > 0 and (ink_unk.height + ink_unk.depth) > 0


def test_verbose_report_and_strict_exit_code(synthetic_bank):
    judge = FakeJudge(["x", "wrong"])
    engine, _ = _make_engine(samples=1, max_latex_len=6, judge=judge)
    doc = parse(r"Formule: $x$, $a+b$, $a+b+x+y$, $\alpha$.", "markdown")
    res = render_document(doc, engine=engine, seed=0, bank=synthetic_bank)

    buf = io.StringIO()
    report(res, file=buf)
    out = buf.getvalue()
    assert "formulas: model=1, mathtext=3" in out
    assert f"{REASON_NO_CANDIDATE_PASSED}=1" in out
    assert f"{REASON_TOO_LONG}=1" in out
    assert f"{REASON_OUT_OF_VOCAB}=1" in out
    assert res.strict_failures == []


def test_cli_samples_and_verify_options(tmp_path, monkeypatch, capsys, synthetic_bank):
    from deepcursive import render as render_mod

    monkeypatch.setattr(render_mod, "default_bank", lambda: synthetic_bank)
    src = tmp_path / "doc.md"
    src.write_text("Tekst $x$.\n", encoding="utf-8")
    out = tmp_path / "doc.pdf"

    # Reject invalid --samples
    with pytest.raises(SystemExit) as exc:
        cli.main(["render", str(src), "--samples", "0"])
    assert exc.value.code == 2

    # Reject invalid --verify
    with pytest.raises(SystemExit) as exc2:
        cli.main(["render", str(src), "--verify", "maybe"])
    assert exc2.value.code == 2

    # Valid flags accepted and forwarded (with model unavailable fallback)
    monkeypatch.setenv(ENV_CHECKPOINT, str(tmp_path / "missing.pt"))
    rc = cli.main(["render", str(src), "-o", str(out), "--engine", "model", "--samples", "2", "--verify", "off", "--strict"])
    assert rc == 0
    assert out.read_bytes().startswith(b"%PDF")
    assert "warning:" in capsys.readouterr().err


@pytest.mark.data
def test_real_checkpoint_renders_formula_if_present():
    ckpt = resolve_checkpoint_path()
    if not ckpt.is_file():
        pytest.skip(f"checkpoint not present: {ckpt}")
    with ModelEngine(checkpoint=ckpt, samples=1, verify="off", use_cache=False, device="cpu") as eng:
        ink = eng.render("x+1", np.random.default_rng(0))
        assert len(ink.strokes) >= 1
        assert ink.width > 0 and ink.height > 0
