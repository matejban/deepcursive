"""Regression tests for ModelEngine review fixes."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from deepcursive import cli
from deepcursive.engines.base import UnsupportedFormula
from deepcursive.engines.mathtext import MathtextEngine
from deepcursive.engines.model import (
    ENV_CHECKPOINT,
    REASON_JUDGE_UNAVAILABLE,
    ModelEngine,
    resolve_checkpoint_path,
    split_formula_latex,
)
from deepcursive.eval.judges import FakeJudge, Pix2TextJudge, TexTellerJudge
from deepcursive.model.inkcode import InkCodec
from deepcursive.model.latex_tokens import SPECIALS, LatexVocab
from deepcursive.render import parse

# Computed from `git archive c193d48` (main) via:
#   cli.main(["render", "sample.tex", "-o", "sample.pdf", "--engine", "mathtext", "--seed", "5", "--strict"])
# with DEEPCURSIVE_DATA=<repo>/data on `_DEFAULT_PATH_DOC`.
_MAIN_MATHTEXT_PDF_SHA256 = "2f0380ffe5c5dff1dcbd42164edd6f24c56148cf9e2d26713413f65232c6b650"

_DEFAULT_PATH_DOC = r"""\documentclass{article}
\begin{document}
\section{Sažetak}
Često računamo $a^2 + b^2 = c^2$ uz čćđšž i ČĆĐŠŽ.\footnote{Kratka fusnota uz $x_1$.}

\[
\int_0^1 x^2 \, dx = \frac{1}{3}
\]

\begin{itemize}
\item Prva stavka s dijakriticima: škola i žlica.
\item Druga stavka s formulom $\alpha + \beta = 1$.
\end{itemize}

\begin{verbatim}
def f(x):
    return x * x + 1
\end{verbatim}
\end{document}
"""


def _make_vocab() -> LatexVocab:
    tokens = list(SPECIALS) + list("abxy012+=^_{}()") + [r"\frac"]
    return LatexVocab(tokens)


def _sample_strokes() -> list[np.ndarray]:
    return [
        np.array([[0.0, 0.0], [1.0, 1.0]], dtype=np.float32),
        np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32),
    ]


class _FakeModel:
    def __init__(self, codec: InkCodec, *, max_latex_len: int = 16) -> None:
        self.codec = codec
        self.config = SimpleNamespace(max_latex_len=max_latex_len)
        self._param = torch.zeros(1)
        self.generate_calls: list[int] = []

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
        del source, max_len, temperature, top_p, generator
        batch = int(latex.shape[0])
        self.generate_calls.append(batch)
        toks = self.codec.encode(_sample_strokes()).tolist()
        return [list(toks) for _ in range(batch)]


def _make_engine(
    *,
    samples: int = 3,
    verify: str = "on",
    judge=None,
    cache_dir: Path | None = None,
    use_cache: bool = False,
    raster_config: dict | None = None,
    warn=None,
    split_long: str = "off",
    fallback_engine=None,
    checkpoint_id: str = "review-ckpt",
) -> tuple[ModelEngine, _FakeModel]:
    codec = InkCodec()
    vocab = _make_vocab()
    fake_model = _FakeModel(codec)
    eng = ModelEngine(
        samples=samples,
        verify=verify,
        judge=judge,
        cache_dir=cache_dir,
        use_cache=use_cache,
        raster_config=raster_config,
        warn=warn,
        split_long=split_long,
        fallback_engine=fallback_engine,
        model=fake_model,
        codec=codec,
        vocab=vocab,
        checkpoint_id=checkpoint_id,
    )
    return eng, fake_model


# -- 1. Corrupt / invalid cache entries treated as cache miss --------------


@pytest.mark.parametrize(
    "raw_content",
    [
        # Empty strokes list on status=ok
        json.dumps({"status": "ok", "strokes": [], "width": 1.0, "height": 1.0, "depth": 0.0}),
        # Stroke with zero points
        json.dumps({"status": "ok", "strokes": [[]], "width": 1.0, "height": 1.0, "depth": 0.0}),
        # Missing required key ("depth")
        json.dumps({"status": "ok", "strokes": [[[0.0, 0.0], [1.0, 1.0]]], "width": 1.0, "height": 1.0}),
        # Missing strokes key
        json.dumps({"status": "ok", "width": 1.0, "height": 1.0, "depth": 0.0}),
        # Non-numeric width
        json.dumps({"status": "ok", "strokes": [[[0.0, 0.0], [1.0, 1.0]]], "width": "x", "height": 1.0, "depth": 0.0}),
        # Non-finite number (NaN / Inf)
        '{"status": "ok", "strokes": [[[0.0, 0.0], [1.0, NaN]]], "width": 1.0, "height": 1.0, "depth": 0.0}',
        '{"status": "ok", "strokes": [[[0.0, 0.0], [1.0, 1.0]]], "width": Infinity, "height": 1.0, "depth": 0.0}',
        # Truncated JSON
        '{"status": "ok", "strokes": [[[0.0, 0.0], [1.0',
        # Fallback missing reason
        json.dumps({"status": "fallback"}),
    ],
)
def test_corrupt_cache_entry_is_miss_and_regenerates(tmp_path: Path, raw_content: str):
    cache_dir = tmp_path / "cache"
    judge = FakeJudge("x")
    eng, fake_model = _make_engine(samples=2, judge=judge, cache_dir=cache_dir, use_cache=True)

    # Pre-populate the exact cache file that render("x", rng) will look up.
    seed_val = int(np.random.default_rng(11).integers(0, 2**31 - 1))
    cache_path = eng._cache_path("x", "x", seed_val, inline=False, split_mode="off")
    assert cache_path is not None
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(raw_content, encoding="utf-8")

    # Corrupt entry must NOT raise, must NOT count as a hit, and must regenerate valid ink.
    ink = eng.render("x", np.random.default_rng(11))
    assert eng.cache_hits == 0
    assert len(fake_model.generate_calls) == 1
    assert len(ink.strokes) == 2
    assert all(len(s) >= 1 for s in ink.strokes)
    assert ink.width > 0 and ink.height > 0

    # Regenerated valid entry overwrote the corrupt file, so the next call hits cache.
    ink2 = eng.render("x", np.random.default_rng(11))
    assert eng.cache_hits == 1
    assert len(fake_model.generate_calls) == 1
    assert len(ink2.strokes) == 2


def test_corrupt_split_cache_entry_is_miss_and_regenerates(tmp_path: Path, synthetic_bank):
    cache_dir = tmp_path / "split-cache"
    eng, fake_model = _make_engine(
        samples=2,
        judge=FakeJudge("x"),
        cache_dir=cache_dir,
        use_cache=True,
        split_long="on",
        fallback_engine=MathtextEngine(synthetic_bank),
    )
    seed_val = int(np.random.default_rng(3).integers(0, 2**31 - 1))
    cache_path = eng._cache_path("x", "x", seed_val, inline=False, split_mode="on")
    assert cache_path is not None
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(
        json.dumps({"status": "ok_split", "strokes": [], "width": 1.0, "height": 1.0, "depth": 0.0}),
        encoding="utf-8",
    )

    ink = eng.render("x", np.random.default_rng(3))
    assert eng.cache_hits == 0
    assert len(fake_model.generate_calls) == 1
    assert len(ink.strokes) == 2


# -- 2. Judge returning mismatched prediction count ------------------------


class _MismatchedCountJudge:
    name = "bad-count"

    def __init__(self, delta: int) -> None:
        self.delta = delta
        self.calls = 0

    def read(self, images):
        self.calls += 1
        n = max(0, len(images) + self.delta)
        return ["x"] * n


@pytest.mark.parametrize("delta", [-1, +1])
def test_judge_prediction_count_mismatch_treated_as_judge_error(tmp_path: Path, delta: int):
    warnings: list[str] = []
    cache_dir = tmp_path / "cache"
    bad_judge = _MismatchedCountJudge(delta)
    eng, fake_model = _make_engine(
        samples=3,
        judge=bad_judge,
        cache_dir=cache_dir,
        use_cache=True,
        warn=warnings.append,
    )

    # First formula: judge returns wrong number of predictions -> treated as judge failure.
    with pytest.raises(UnsupportedFormula):
        eng.render("x", np.random.default_rng(0))

    # Second formula: judge already marked unavailable -> no second call, no second warning.
    with pytest.raises(UnsupportedFormula):
        eng.render("a+b", np.random.default_rng(1))

    assert len(warnings) == 1
    assert "judge" in warnings[0].lower()
    assert bad_judge.calls == 1
    assert len(fake_model.generate_calls) == 1
    assert eng.model_count == 0
    assert eng.fallback_reasons[REASON_JUDGE_UNAVAILABLE] == 2
    assert not cache_dir.exists() or list(cache_dir.iterdir()) == []


# -- 3. Cache key varies with raster_config and judge identity -------------


def test_cache_key_changes_with_raster_config_and_judge_identity(tmp_path: Path):
    cache_dir = tmp_path / "cache"
    base_raster = {"height": 192, "padding": 0.12, "line_width": None, "max_width": None, "smooth": True}

    eng_a, _ = _make_engine(
        judge=FakeJudge("x", name="judge-a"),
        cache_dir=cache_dir,
        use_cache=True,
        raster_config=base_raster,
    )
    eng_b, _ = _make_engine(
        judge=FakeJudge("x", name="judge-b"),
        cache_dir=cache_dir,
        use_cache=True,
        raster_config=base_raster,
    )
    eng_raster, _ = _make_engine(
        judge=FakeJudge("x", name="judge-a"),
        cache_dir=cache_dir,
        use_cache=True,
        raster_config={**base_raster, "height": 256},
    )

    k_a = eng_a._cache_path("x", "x", 7)
    k_b = eng_b._cache_path("x", "x", 7)
    k_raster = eng_raster._cache_path("x", "x", 7)
    assert k_a is not None and k_b is not None and k_raster is not None
    assert k_a != k_b
    assert k_a != k_raster

    # Judge model_id / backend changes key; default judge matches explicit TexTellerJudge(device="cpu").
    eng_default, _ = _make_engine(judge=None, cache_dir=cache_dir, use_cache=True, raster_config=base_raster)
    eng_tt_default, _ = _make_engine(
        judge=TexTellerJudge(device="cpu"),
        cache_dir=cache_dir,
        use_cache=True,
        raster_config=base_raster,
    )
    eng_tt_alt, _ = _make_engine(
        judge=TexTellerJudge(device="cpu", model_id="custom/TexTeller-v4"),
        cache_dir=cache_dir,
        use_cache=True,
        raster_config=base_raster,
    )
    eng_p2t, _ = _make_engine(
        judge=Pix2TextJudge(device="cpu"),
        cache_dir=cache_dir,
        use_cache=True,
        raster_config=base_raster,
    )
    assert eng_default._cache_path("x", "x", 7) == eng_tt_default._cache_path("x", "x", 7)
    assert eng_tt_default._cache_path("x", "x", 7) != eng_tt_alt._cache_path("x", "x", 7)
    assert eng_tt_default._cache_path("x", "x", 7) != eng_p2t._cache_path("x", "x", 7)

    # Custom version / model_path attributes also change the cache key.
    j_v1 = FakeJudge("x", name="custom")
    j_v1.version = "1.0"  # type: ignore[attr-defined]
    j_v2 = FakeJudge("x", name="custom")
    j_v2.version = "2.0"  # type: ignore[attr-defined]
    eng_v1, _ = _make_engine(judge=j_v1, cache_dir=cache_dir, use_cache=True, raster_config=base_raster)
    eng_v2, _ = _make_engine(judge=j_v2, cache_dir=cache_dir, use_cache=True, raster_config=base_raster)
    assert eng_v1._cache_path("x", "x", 7) != eng_v2._cache_path("x", "x", 7)

    # End-to-end: rendering with judge-a does not serve a cache hit to judge-b or different raster.
    eng_a.render("x", np.random.default_rng(7))
    eng_b.render("x", np.random.default_rng(7))
    eng_raster.render("x", np.random.default_rng(7))
    assert eng_a.cache_hits == 0
    assert eng_b.cache_hits == 0
    assert eng_raster.cache_hits == 0


# -- 4. Default path (--engine mathtext, seed 5) byte-identical to main ----


@pytest.mark.data
def test_default_mathtext_path_matches_main_sha256(tmp_path: Path):
    src = tmp_path / "sample.tex"
    out = tmp_path / "sample.pdf"
    src.write_text(_DEFAULT_PATH_DOC, encoding="utf-8")

    # Sanity-check that the fixture parses all expected structural elements.
    doc = parse(_DEFAULT_PATH_DOC, "latex")
    assert [type(b).__name__ for b in doc.blocks] == [
        "Heading",
        "Paragraph",
        "DisplayMath",
        "ListBlock",
        "CodeBlock",
    ]

    rc = cli.main(["render", str(src), "-o", str(out), "--engine", "mathtext", "--seed", "5", "--strict"])
    assert rc == 0
    pdf = out.read_bytes()
    assert pdf.startswith(b"%PDF")
    assert hashlib.sha256(pdf).hexdigest() == _MAIN_MATHTEXT_PDF_SHA256


# -- 5. split_formula_latex never cuts right after `_` or `^` --------------


def test_split_formula_latex_never_cuts_after_script_operator():
    # Cannot cut right after `_` or `^` before a relation.
    assert split_formula_latex(r"x_\le y", max_tokens=2, force_split=True) == [(r"x_\le y", "")]
    assert split_formula_latex(r"x^= y", max_tokens=2, force_split=True) == [(r"x^= y", "")]

    # Cannot cut right after `_` or `^` before a wide space.
    assert split_formula_latex(r"x_\quad y", max_tokens=2, force_split=True) == [(r"x_\quad y", "")]
    assert split_formula_latex(r"x^\qquad y", max_tokens=2, force_split=True) == [(r"x^\qquad y", "")]

    # When a later valid operator exists, split there instead of after `_` or `^`.
    parts_sup = split_formula_latex(r"x^= y + z", max_tokens=2, force_split=True)
    assert len(parts_sup) == 2
    assert parts_sup == [(r"x^= y", ""), ("+ z", "")]

    parts_sub = split_formula_latex(r"a_\to b + c", max_tokens=2, force_split=True)
    assert len(parts_sub) == 2
    assert parts_sub == [(r"a_\to b", ""), ("+ c", "")]

    # Escaped underscore `\_` is a literal symbol, NOT a subscript operator, so splitting is allowed.
    parts_esc = split_formula_latex(r"a\_ = b", max_tokens=2, force_split=True)
    assert parts_esc == [(r"a\_", ""), ("= b", "")]


# -- 6. Default checkpoint precedence (abl-s-nosynth > full-v2-s) ----------


def test_checkpoint_precedence_prefers_abl_s_nosynth_when_present(monkeypatch, tmp_path: Path):
    data_root = tmp_path / "data"
    monkeypatch.delenv(ENV_CHECKPOINT, raising=False)
    monkeypatch.setenv("DEEPCURSIVE_DATA", str(data_root))

    abl = data_root / "runs" / "abl-s-nosynth" / "last.pt"
    full = data_root / "runs" / "full-v2-s" / "last.pt"

    # Neither exists -> falls back to full-v2-s path
    assert resolve_checkpoint_path() == full

    # Only full-v2-s exists -> selects full-v2-s
    full.parent.mkdir(parents=True, exist_ok=True)
    full.write_bytes(b"full")
    assert resolve_checkpoint_path() == full

    # Both exist -> abl-s-nosynth takes precedence
    abl.parent.mkdir(parents=True, exist_ok=True)
    abl.write_bytes(b"abl")
    assert resolve_checkpoint_path() == abl

    # M without synthetic data (best measured) beats everything else
    m_nosynth = data_root / "runs" / "full-v2-m-nosynth" / "last.pt"
    m_nosynth.parent.mkdir(parents=True, exist_ok=True)
    m_nosynth.write_bytes(b"m")
    assert resolve_checkpoint_path() == m_nosynth

    # An explicit env var still wins
    monkeypatch.setenv(ENV_CHECKPOINT, str(full))
    assert resolve_checkpoint_path() == full
    monkeypatch.delenv(ENV_CHECKPOINT)
    m_nosynth.unlink()

    # Only abl-s-nosynth exists -> selects abl-s-nosynth
    full.unlink()
    assert resolve_checkpoint_path() == abl

    # Environment variable still overrides abl-s-nosynth
    env_ckpt = tmp_path / "env.pt"
    monkeypatch.setenv(ENV_CHECKPOINT, str(env_ckpt))
    assert resolve_checkpoint_path() == env_ckpt

    # Explicit argument overrides environment variable and abl-s-nosynth
    arg_ckpt = tmp_path / "arg.pt"
    assert resolve_checkpoint_path(arg_ckpt) == arg_ckpt
