"""Review regression tests for Scrawler eval and ScrawlerGlyphSource.

Covers:
1. Global RNG (NumPy + PyTorch) and environment (SCRAWLER_DEVICE, sys.path, PATH)
   preservation in ScrawlerSystem and ScrawlerGlyphSource.
2. Explicit dual CER reporting (supported-only and penalized-unsupported) for
   ``scrawler`` and ``mathtext+scrawler`` in results.json and summary.md.
3. Judge-filtered variant selection (GlyphPicker + recognizer judge in carrier
   formulas) and clean fallback to generic symbols when no candidate passes.
4. Byte-identical default path (``--glyph-source bank``) matching ``main`` PDF SHA-256.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

from deepcursive import cli
from deepcursive.bench import build_fallback_test_bank
from deepcursive.engines.base import UnsupportedFormula
from deepcursive.engines.mathtext import MathtextEngine
from deepcursive.eval.judges import FakeJudge
from deepcursive.eval.runner import format_summary_markdown, run_evaluation
from deepcursive.eval.sets import build_eval_set, write_eval_set
from deepcursive.eval.systems import (
    EvalFormula,
    MathtextSystem,
    ScrawlerSystem,
    _scrawler_import_env,
    _temporary_path_prepend,
    preserve_global_rng,
)
from deepcursive.glyphs import GlyphWriter
from deepcursive.scrawler_glyphs import (
    ScrawlerGlyphSource,
    carrier_for_label,
    style_fingerprint,
)

# Computed from `git archive main` (521d475) via:
#   cli.main(["render", "sample.tex", "-o", "sample.pdf", "--seed", "5", "--strict"])
# with DEEPCURSIVE_DATA=<repo>/data on `_DEFAULT_PATH_DOC`.
_MAIN_DEFAULT_PDF_SHA256 = "2f0380ffe5c5dff1dcbd42164edd6f24c56148cf9e2d26713413f65232c6b650"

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


# ---------------------------------------------------------------------------
# 1. Global RNG and environment isolation (B.1)
# ---------------------------------------------------------------------------


class _MutatingFormulaWriter:
    """Fake writer that deliberately mutates global NumPy and Torch RNGs."""

    def compose(self, tex: str, rng: np.random.Generator):
        del tex, rng
        np.random.seed(99999)
        _ = np.random.rand(17)
        torch.manual_seed(88888)
        _ = torch.randn(11)
        return [[[0.0, 0.0], [1.0, 0.5], [2.0, 0.0]]], []


class _MutatingGlyphModel:
    """Fake GlyphModel that deliberately mutates global NumPy and Torch RNGs."""

    def __init__(self, classes: list[str] | None = None) -> None:
        self.classes = classes or ["a", "b", "U", ",", "x"]
        self.calls: list[list[str]] = []

    def sample(self, classes, style, rng):
        del style
        self.calls.append(list(classes))
        np.random.seed(77777)
        _ = np.random.rand(13)
        torch.manual_seed(66666)
        _ = torch.randn(9)
        out = []
        for idx, cls in enumerate(classes):
            dx = float(rng.uniform(-0.02, 0.02)) + 0.001 * idx
            stroke = [
                [-0.2 + dx, -0.2, 0.0, 0.5],
                [0.2, -0.2, 0.0, 0.5],
                [0.2, 0.2, 0.0, 0.5],
            ]
            out.append({"strokes": [stroke]})
        return out


class _AcceptAllPicker:
    def __init__(self, classes: list[str] | None = None) -> None:
        self.index = {c: i for i, c in enumerate(classes or ["a", "b", "U", ",", "x"])}
        self.stroke_counts: dict[str, dict[int, int]] = {}

    def pick(self, variants, cls, relative_height, force=False):
        del cls, relative_height, force
        return 0 if variants else None


def test_scrawler_system_preserves_global_rng_state():
    # Compute reference draws from a fixed seed without touching ScrawlerSystem
    np.random.seed(12345)
    torch.manual_seed(54321)
    expected_np = np.random.rand(5).copy()
    expected_torch = torch.randn(5).clone()

    # Reset to the exact same state, call ScrawlerSystem.generate(), and check next draws
    np.random.seed(12345)
    torch.manual_seed(54321)
    sys_s = ScrawlerSystem(writer=_MutatingFormulaWriter(), ref_label="rng_test")
    sys_s._torch = torch
    out = sys_s.generate([EvalFormula("f0", "q1", "a+b", [])], num_samples=2, seed=42)
    assert out[0][0].supported is True

    actual_np = np.random.rand(5)
    actual_torch = torch.randn(5)
    assert np.array_equal(actual_np, expected_np)
    assert torch.equal(actual_torch, expected_torch)


def test_scrawler_glyph_source_preserves_global_rng_state(tmp_path: Path):
    np.random.seed(24680)
    torch.manual_seed(13579)
    expected_np = np.random.rand(5).copy()
    expected_torch = torch.randn(5).clone()

    np.random.seed(24680)
    torch.manual_seed(13579)
    src = ScrawlerGlyphSource(
        ref=np.ones((4, 3), dtype=np.float32),
        ref_label="rng_glyphs",
        cache_dir=tmp_path / "cache",
        num_variants=2,
        candidates=4,
        glyph_model=_MutatingGlyphModel(),
        glyph_picker=_AcceptAllPicker(),
        style_row=np.zeros(256, dtype=np.float32),
    )
    vars_a = src.variants("a")
    assert len(vars_a) == 2

    actual_np = np.random.rand(5)
    actual_torch = torch.randn(5)
    assert np.array_equal(actual_np, expected_np)
    assert torch.equal(actual_torch, expected_torch)


def test_scrawler_env_and_path_helpers_restore_on_exit_and_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("SCRAWLER_DEVICE", raising=False)
    orig_sys_path = list(sys.path)
    orig_path = os.environ.get("PATH")
    fake_dir = tmp_path / "scrawler_root"
    fake_dir.mkdir()

    with _scrawler_import_env(fake_dir, "cpu"):
        assert os.environ.get("SCRAWLER_DEVICE") == "cpu"
        assert str(fake_dir) in sys.path
    assert "SCRAWLER_DEVICE" not in os.environ
    assert sys.path == orig_sys_path

    # Existing SCRAWLER_DEVICE is restored even when an exception is raised
    monkeypatch.setenv("SCRAWLER_DEVICE", "mps")
    with pytest.raises(RuntimeError):
        with _scrawler_import_env(fake_dir, "cpu"):
            assert os.environ["SCRAWLER_DEVICE"] == "cpu"
            raise RuntimeError("boom")
    assert os.environ["SCRAWLER_DEVICE"] == "mps"
    assert sys.path == orig_sys_path

    # PATH helper restores PATH cleanly
    with _temporary_path_prepend("/opt/homebrew/bin"):
        assert os.environ["PATH"].startswith(f"/opt/homebrew/bin{os.pathsep}")
    assert os.environ.get("PATH") == orig_path


def test_preserve_global_rng_restores_on_exception():
    np.random.seed(31415)
    torch.manual_seed(27182)
    expected_np = np.random.rand(4).copy()
    expected_torch = torch.randn(4).clone()

    np.random.seed(31415)
    torch.manual_seed(27182)
    with pytest.raises(ValueError):
        with preserve_global_rng(torch_mod=torch):
            np.random.seed(0)
            torch.manual_seed(0)
            raise ValueError("fail")
    assert np.array_equal(np.random.rand(4), expected_np)
    assert torch.equal(torch.randn(4), expected_torch)


# ---------------------------------------------------------------------------
# 2. Dual CER reporting for scrawler & mathtext+scrawler (B.2)
# ---------------------------------------------------------------------------


class _PartialFormulaWriter:
    def compose(self, tex: str, rng: np.random.Generator):
        del rng
        if r"\bad" in tex:
            return None, ["LAYOUT"]
        return [[[0.0, 0.0], [1.0, 0.5], [2.0, 0.0]]], []


class _PartialMathtextEngine:
    def render(self, latex: str, rng: np.random.Generator):
        del rng
        if r"\bad" in latex:
            raise UnsupportedFormula("unsupported_construct")
        from deepcursive.ink import Ink

        return Ink([np.array([[0.0, 0.0], [10.0, 5.0]], dtype=np.float32)])


def _tiny_inkml(label: str) -> str:
    return (
        '<ink xmlns="http://www.w3.org/2003/InkML">'
        f'<annotation type="normalizedLabel">{label}</annotation>'
        "<trace>0 0, 10 5, 20 0</trace>"
        "</ink>\n"
    )


def test_dual_cer_reported_for_scrawler_and_mathtext_scrawler(tmp_path: Path):
    mw_root = tmp_path / "mw"
    valid_dir = mw_root / "valid"
    valid_dir.mkdir(parents=True)

    # 4 formulas across q1..q4: 2 supported (exact match CER=0.0), 2 unsupported
    entries = [
        ("f0", "x"),
        ("f1", "a+b"),
        ("f2", r"\bad+1"),
        ("f3", r"\bad+2+3"),
    ]
    for sid, lbl in entries:
        (valid_dir / f"{sid}.inkml").write_text(_tiny_inkml(lbl), encoding="utf-8")

    eval_set = build_eval_set("valid", per_quartile=1, seed=0, root=mw_root)
    set_path = write_eval_set(eval_set, tmp_path / "set.txt")
    id_to_lbl = dict(entries)
    ordered = [it.sample_id for it in eval_set.items]
    supported_preds = [id_to_lbl[sid] for sid in ordered if not id_to_lbl[sid].startswith(r"\bad")]

    sc_sys = ScrawlerSystem(writer=_PartialFormulaWriter(), ref_label="test_ref")
    ms_sys = MathtextSystem(engine=_PartialMathtextEngine(), name="mathtext+scrawler")
    mt_sys = MathtextSystem(engine=_PartialMathtextEngine(), name="mathtext")

    out_dir = tmp_path / "eval_out"
    # 3 systems x 2 supported predictions each
    judge = FakeJudge(supported_preds * 3, name="fake")
    results, _ = run_evaluation(
        set_path=set_path,
        systems=[sc_sys, ms_sys, mt_sys],
        out_dir=out_dir,
        judge=judge,
        data_root=mw_root,
    )

    for sys_name in ("scrawler", "mathtext+scrawler"):
        srep = results["systems"][sys_name]
        assert srep["unsupported_policy"] == "dual"
        assert srep["supported"] == 2
        assert srep["unsupported"] == 2
        # Supported-only CER is 0.0 (2/2 exact)
        assert srep["subsets"]["all"]["count"] == 2
        assert srep["subsets"]["all"]["cer"] == 0.0
        assert srep["subsets"]["all"]["exprate"] == 1.0
        # Penalized CER counts the 2 unsupported formulas as full errors (CER > 0, ExpRate = 0.5)
        assert "subsets_penalized" in srep
        pen_all = srep["subsets_penalized"]["all"]
        assert pen_all["count"] == 4
        assert pen_all["cer"] > 0.5
        assert pen_all["exprate"] == pytest.approx(0.5)

    # Plain mathtext remains supported_only (no subsets_penalized)
    assert results["systems"]["mathtext"]["unsupported_policy"] == "supported_only"
    assert "subsets_penalized" not in results["systems"]["mathtext"]

    summary_md = (out_dir / "summary.md").read_text(encoding="utf-8")
    assert "Unsupported-formula CER rule" in summary_md
    assert "Dual CER Breakdown" in summary_md
    assert "CER (supported)" in summary_md
    assert "CER (penalized)" in summary_md
    assert "`scrawler`" in summary_md
    assert "`mathtext+scrawler`" in summary_md
    # Re-formatting from loaded JSON produces identical markdown
    assert format_summary_markdown(json.loads((out_dir / "results.json").read_text(encoding="utf-8"))) == summary_md


# ---------------------------------------------------------------------------
# 3. Judge-filtered variant selection & generic fallback (C)
# ---------------------------------------------------------------------------


def test_judge_filtered_scrawler_glyph_source_accepts_good_and_falls_back_on_bad(tmp_path: Path):
    assert carrier_for_label("b") == ("b", "2 b + 1")
    assert carrier_for_label("U") == ("U", "2 U + 1")
    assert carrier_for_label(",") == (",", "f ( x , y )")

    bank = build_fallback_test_bank()
    ref = np.ones((4, 3), dtype=np.float32)

    # Fingerprint separates judge-verified from unverified caches
    assert style_fingerprint(ref, ref_label="tinf", judge_tag="texteller") != style_fingerprint(
        ref, ref_label="tinf", judge_tag="none"
    )

    # 4 candidates for 'b': cand 0 misread as B, cand 1 OK, cand 2 misread as \beta, cand 3 OK
    # 4 candidates + 2 retries for 'U': all 6 misread as lowercase 'u' -> rejected -> generic fallback
    # 4 candidates for ',': cand 0 misread as '9', cand 1 OK, cand 2 misread as 'q', cand 3 OK
    judge_responses = [
        # 'b' round 1 (4 candidates)
        "2 B + 1",
        "2 b + 1",
        r"2 \beta + 1",
        "2 b + 1",
        # 'U' round 1 (4 candidates) + retry (2 candidates)
        "2 u + 1",
        "2 u + 1",
        "2 u + 1",
        "2 u + 1",
        "2 u + 1",
        "2 u + 1",
        # ',' round 1 (4 candidates)
        "f ( x 9 y )",
        "f ( x , y )",
        "f ( x q y )",
        "f ( x , y )",
    ]
    fake_judge = FakeJudge(judge_responses, name="fake-tt")
    model = _MutatingGlyphModel(classes=["b", "U", ","])
    picker = _AcceptAllPicker(classes=["b", "U", ","])
    cache_dir = tmp_path / "cache"

    src = ScrawlerGlyphSource(
        ref=ref,
        ref_label="tinf",
        cache_dir=cache_dir,
        num_variants=2,
        candidates=4,
        retries=2,
        judge=fake_judge,
        carrier_bank=bank,
        glyph_model=model,
        glyph_picker=picker,
        style_row=np.zeros(256, dtype=np.float32),
    )
    assert src.judge_tag == "fake-tt"

    vars_b = src.variants("b")
    assert len(vars_b) == 2

    vars_U = src.variants("U")
    assert vars_U == []
    assert src.supports("U") is False

    vars_comma = src.variants(",")
    assert len(vars_comma) == 2

    stats = src.summary_stats()
    assert stats["judge_candidates_checked"] == 14
    assert stats["judge_candidates_passed"] == 4
    assert stats["judge_candidates_rejected"] == 10
    assert stats["judge_labels_passed"] == 2
    assert stats["judge_labels_rejected"] == 1
    assert stats["rejected_labels"] == ["U"]

    # GlyphWriter uses Scrawler for 'b' and ',' and falls back to generic bank for 'U'
    writer = GlyphWriter(bank, style_seed=0, glyph_source=src)
    assert writer.pool("b")
    assert writer.origin_of("b") == "scrawler"
    assert writer.pool(",")
    assert writer.origin_of(",") == "scrawler"
    assert writer.pool("U")
    assert writer.origin_of("U") == bank.name

    # Reloading from disk cache makes ZERO model and ZERO judge calls
    fresh_judge = FakeJudge([], name="fake-tt")
    fresh_model = _MutatingGlyphModel(classes=["b", "U", ","])
    src2 = ScrawlerGlyphSource(
        ref=ref,
        ref_label="tinf",
        cache_dir=cache_dir,
        num_variants=2,
        candidates=4,
        retries=2,
        judge=fresh_judge,
        carrier_bank=bank,
        glyph_model=fresh_model,
        glyph_picker=picker,
        style_row=np.zeros(256, dtype=np.float32),
    )
    assert len(src2.variants("b")) == 2
    assert src2.variants("U") == []
    assert len(src2.variants(",")) == 2
    assert fresh_judge.call_sizes == []
    assert fresh_model.calls == []


# ---------------------------------------------------------------------------
# 4. Default path (--glyph-source bank) byte-identical to main (F)
# ---------------------------------------------------------------------------


@pytest.mark.data
def test_default_bank_path_matches_main_sha256(tmp_path: Path):
    src = tmp_path / "sample.tex"
    out_default = tmp_path / "default.pdf"
    out_bank = tmp_path / "bank.pdf"
    src.write_text(_DEFAULT_PATH_DOC, encoding="utf-8")

    rc1 = cli.main(["render", str(src), "-o", str(out_default), "--seed", "5", "--strict"])
    assert rc1 == 0
    pdf_default = out_default.read_bytes()
    assert pdf_default.startswith(b"%PDF")
    assert hashlib.sha256(pdf_default).hexdigest() == _MAIN_DEFAULT_PDF_SHA256

    rc2 = cli.main(
        ["render", str(src), "-o", str(out_bank), "--glyph-source", "bank", "--seed", "5", "--strict"]
    )
    assert rc2 == 0
    pdf_bank = out_bank.read_bytes()
    assert pdf_bank == pdf_default
    assert hashlib.sha256(pdf_bank).hexdigest() == _MAIN_DEFAULT_PDF_SHA256
