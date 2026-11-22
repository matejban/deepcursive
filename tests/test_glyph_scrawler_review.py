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

import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import types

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
    SCRAWLER_DONORS,
    ScrawlerGlyphSource,
    _is_drawn,
    carrier_for_label,
    label_to_scrawler_class,
    scrawler_weights_fingerprint,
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
    """Fake writer that deliberately mutates global random, NumPy, and Torch RNGs."""

    def compose(self, tex: str, rng: np.random.Generator):
        del tex, rng
        random.seed(55555)
        _ = random.random()
        np.random.seed(99999)
        _ = np.random.rand(17)
        torch.manual_seed(88888)
        _ = torch.randn(11)
        return [[[0.0, 0.0], [1.0, 0.5], [2.0, 0.0]]], []


class _MutatingGlyphModel:
    """Fake GlyphModel that deliberately mutates global random, NumPy, and Torch RNGs."""

    def __init__(self, classes: list[str] | None = None) -> None:
        self.classes = classes or ["a", "b", "U", ",", "x"]
        self.calls: list[list[str]] = []

    def sample(self, classes, style, rng):
        del style
        self.calls.append(list(classes))
        random.seed(44444)
        _ = random.random()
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
    random.seed(11111)
    np.random.seed(12345)
    torch.manual_seed(54321)
    expected_py = [random.random() for _ in range(5)]
    expected_np = np.random.rand(5).copy()
    expected_torch = torch.randn(5).clone()

    # Reset to the exact same state, call ScrawlerSystem.generate(), and check next draws
    random.seed(11111)
    np.random.seed(12345)
    torch.manual_seed(54321)
    sys_s = ScrawlerSystem(writer=_MutatingFormulaWriter(), ref_label="rng_test")
    sys_s._torch = torch
    out = sys_s.generate([EvalFormula("f0", "q1", "a+b", [])], num_samples=2, seed=42)
    assert out[0][0].supported is True

    actual_py = [random.random() for _ in range(5)]
    actual_np = np.random.rand(5)
    actual_torch = torch.randn(5)
    assert actual_py == expected_py
    assert np.array_equal(actual_np, expected_np)
    assert torch.equal(actual_torch, expected_torch)


def test_scrawler_glyph_source_preserves_global_rng_state(tmp_path: Path):
    bank = build_fallback_test_bank()
    random.seed(22222)
    np.random.seed(24680)
    torch.manual_seed(13579)
    expected_py = [random.random() for _ in range(5)]
    expected_np = np.random.rand(5).copy()
    expected_torch = torch.randn(5).clone()

    random.seed(22222)
    np.random.seed(24680)
    torch.manual_seed(13579)
    src = ScrawlerGlyphSource(
        ref=np.ones((4, 3), dtype=np.float32),
        ref_label="rng_glyphs",
        cache_dir=tmp_path / "cache",
        num_variants=2,
        candidates=4,
        judge=FakeJudge(["2 a + 1"] * 4, name="fake-tt"),
        carrier_bank=bank,
        glyph_model=_MutatingGlyphModel(),
        glyph_picker=_AcceptAllPicker(),
        style_row=np.zeros(256, dtype=np.float32),
    )
    vars_a = src.variants("a")
    assert len(vars_a) == 2

    actual_py = [random.random() for _ in range(5)]
    actual_np = np.random.rand(5)
    actual_torch = torch.randn(5)
    assert actual_py == expected_py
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
    random.seed(98765)
    np.random.seed(31415)
    torch.manual_seed(27182)
    expected_py = [random.random() for _ in range(4)]
    expected_np = np.random.rand(4).copy()
    expected_torch = torch.randn(4).clone()

    random.seed(98765)
    np.random.seed(31415)
    torch.manual_seed(27182)
    with pytest.raises(ValueError):
        with preserve_global_rng(torch_mod=torch):
            random.seed(0)
            np.random.seed(0)
            torch.manual_seed(0)
            raise ValueError("fail")
    assert [random.random() for _ in range(4)] == expected_py
    assert np.array_equal(np.random.rand(4), expected_np)
    assert torch.equal(torch.randn(4), expected_torch)


def test_preserve_global_rng_handles_torch_imported_inside_block(monkeypatch: pytest.MonkeyPatch):
    # 1) Subprocess test: torch is NOT imported before entering preserve_global_rng(),
    #    is imported and manually seeded inside the block, and its RNG state is restored on exit.
    script = (
        "import random, sys\n"
        "from deepcursive.eval.systems import preserve_global_rng\n"
        "assert 'torch' not in sys.modules\n"
        "random.seed(123)\n"
        "expected_r = random.random()\n"
        "random.seed(123)\n"
        "with preserve_global_rng():\n"
        "    import torch\n"
        "    random.seed(999)\n"
        "    torch.manual_seed(424242)\n"
        "    _ = torch.randn(5)\n"
        "    mutated_state = torch.random.get_rng_state().clone()\n"
        "import torch\n"
        "assert random.random() == expected_r\n"
        "restored_state = torch.random.get_rng_state().clone()\n"
        "assert not torch.equal(restored_state, mutated_state)\n"
    )
    src_root = str(Path(__file__).resolve().parents[1] / "src")
    env = dict(os.environ)
    env["PYTHONPATH"] = src_root + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"

    # 2) Mocked late torch appearing in sys.modules inside the block gets reseeded cleanly.
    seeded = []

    class _FakeLateTorch(types.ModuleType):
        class random:
            @staticmethod
            def seed():
                seeded.append("reseeded")

        class cuda:
            @staticmethod
            def is_available():
                return False

    monkeypatch.delitem(sys.modules, "torch", raising=False)
    with preserve_global_rng():
        sys.modules["torch"] = _FakeLateTorch("torch")
    assert seeded == ["reseeded"]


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


# ---------------------------------------------------------------------------
# 5. Independent review fixes (items 1-6)
# ---------------------------------------------------------------------------


def _install_carrier_echo_judge(monkeypatch: pytest.MonkeyPatch, *, name: str = "fake-tt"):
    import deepcursive.scrawler_glyphs as sg_mod

    pending: list[str] = []
    orig_render = sg_mod._render_candidate_for_judge

    def _wrapped(label, sym, carrier_latex, **kwargs):
        pending.append(carrier_latex)
        return orig_render(label, sym, carrier_latex, **kwargs)

    monkeypatch.setattr(sg_mod, "_render_candidate_for_judge", _wrapped)

    class _EchoJudge:
        def __init__(self) -> None:
            self.name = name
            self.calls: list[int] = []

        def read(self, images):
            self.calls.append(len(images))
            return [pending.pop(0) for _ in images]

    return _EchoJudge()


def test_review_1_no_donors_and_no_unverified_generation_without_judge(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    # (a) No meaning-changing donors exist: O(n) never receives '0'
    assert SCRAWLER_DONORS == {}
    assert label_to_scrawler_class("O") is None
    assert label_to_scrawler_class("o") == "o"
    assert label_to_scrawler_class(r"\kappa") is None
    assert label_to_scrawler_class(r"\Sigma") is None
    assert label_to_scrawler_class(r"\Theta") is None

    bank = build_fallback_test_bank()
    ref = np.ones((4, 3), dtype=np.float32)
    cache_dir = tmp_path / "cache"

    # (b) Without a judge and without a verified cache -> unavailable, ZERO model calls
    model_no_judge = _MutatingGlyphModel(classes=["a", "b", "0"])
    picker = _AcceptAllPicker(classes=["a", "b", "0"])
    src_no_judge = ScrawlerGlyphSource(
        ref=ref,
        ref_label="tinf",
        cache_dir=cache_dir,
        num_variants=2,
        candidates=4,
        glyph_model=model_no_judge,
        glyph_picker=picker,
        style_row=np.zeros(256, dtype=np.float32),
    )
    assert src_no_judge.available is False
    assert src_no_judge.unavailable_reason is not None
    assert "judge" in src_no_judge.unavailable_reason.lower()
    assert src_no_judge.supports("a") is False
    assert src_no_judge.variants("a") == []
    assert model_no_judge.calls == []

    # (c) verify_with_judge=False without verified cache -> also unavailable, ZERO model calls
    src_disabled = ScrawlerGlyphSource(
        ref=ref,
        ref_label="tinf",
        cache_dir=cache_dir,
        verify_with_judge=False,
        glyph_model=model_no_judge,
        glyph_picker=picker,
        style_row=np.zeros(256, dtype=np.float32),
    )
    assert src_disabled.available is False
    assert src_disabled.variants("a") == []
    assert model_no_judge.calls == []

    # (d) Unverified cache crafted on disk (judge_tag='none' / judge_verified=False) is ignored
    fake_judge = _install_carrier_echo_judge(monkeypatch, name="fake-tt")
    src_verified = ScrawlerGlyphSource(
        ref=ref,
        ref_label="tinf",
        cache_dir=cache_dir,
        num_variants=2,
        candidates=4,
        judge=fake_judge,
        carrier_bank=bank,
        glyph_model=_MutatingGlyphModel(classes=["a", "b", "0"]),
        glyph_picker=picker,
        style_row=np.zeros(256, dtype=np.float32),
    )
    assert len(src_verified.variants("a")) == 2
    assert src_verified.cache_path is not None
    meta_path = src_verified.cache_path / "meta.json"
    saved_meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert saved_meta["judge_verified"] is True
    assert saved_meta["judge_tag"] == "fake-tt"

    # Tamper meta to mark unverified -> must be refused by cache-only loader
    tampered_meta = dict(saved_meta, judge_verified=False)
    meta_path.write_text(json.dumps(tampered_meta), encoding="utf-8")
    src_tampered = ScrawlerGlyphSource(
        ref=ref,
        ref_label="tinf",
        cache_dir=cache_dir,
        num_variants=2,
        candidates=4,
        judge_tag="fake-tt",
        glyph_model=model_no_judge,
        glyph_picker=picker,
        style_row=np.zeros(256, dtype=np.float32),
    )
    assert src_tampered.available is False
    assert src_tampered.variants("a") == []

    # (e) Restore verified meta -> source without judge runs in verified cache-only mode:
    #     serves cached 'a' with ZERO model calls, refuses uncached 'b' (no unverified gen)
    meta_path.write_text(json.dumps(saved_meta), encoding="utf-8")
    src_cache_only = ScrawlerGlyphSource(
        ref=ref,
        ref_label="tinf",
        cache_dir=cache_dir,
        num_variants=2,
        candidates=4,
        judge_tag="fake-tt",
        glyph_model=model_no_judge,
        glyph_picker=picker,
        style_row=np.zeros(256, dtype=np.float32),
    )
    assert src_cache_only.available is True
    assert src_cache_only.cache_only is True
    assert src_cache_only.supports("a") is True
    assert src_cache_only.supports("b") is False
    assert len(src_cache_only.variants("a")) == 2
    assert src_cache_only.variants("b") == []
    assert model_no_judge.calls == []

    # (f) Real backend with eval_env_available() == False and no verified cache -> unavailable
    import deepcursive.eval.judges as judges_mod

    monkeypatch.setattr(judges_mod, "eval_env_available", lambda: False)
    fake_sdir = tmp_path / "scrawler_open"
    (fake_sdir / "examples").mkdir(parents=True)
    np.save(fake_sdir / "examples" / "ref_hwr200.npy", ref)
    src_real_no_judge = ScrawlerGlyphSource(
        ref=None,
        scrawler_dir=fake_sdir,
        device="cpu",
        cache_dir=tmp_path / "empty_cache",
    )
    assert src_real_no_judge.available is False
    assert src_real_no_judge.unavailable_reason is not None
    assert "judge" in src_real_no_judge.unavailable_reason.lower()

    # (g) Judge crashing mid-render emits single warning and returns NO unverified glyphs
    warnings: list[str] = []

    class _BoomJudge:
        name = "boom-judge"

        def read(self, images):
            del images
            raise RuntimeError("judge crashed")

    src_boom = ScrawlerGlyphSource(
        ref=ref,
        ref_label="boom",
        cache_dir=tmp_path / "boom_cache",
        num_variants=2,
        candidates=4,
        judge=_BoomJudge(),
        carrier_bank=bank,
        warn=warnings.append,
        glyph_model=_MutatingGlyphModel(classes=["a", "b"]),
        glyph_picker=picker,
        style_row=np.zeros(256, dtype=np.float32),
    )
    assert src_boom.variants("a") == []
    assert src_boom.variants("b") == []
    assert src_boom.runtime_failure is True
    assert src_boom.available is False
    assert len(warnings) == 1
    assert "judge crashed" in warnings[0]


def test_review_2_mid_render_and_startup_failure_warning_verbose_and_strict(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    import deepcursive.render as render_mod
    import deepcursive.scrawler_glyphs as sg_mod
    import deepcursive.symbols as sym_mod

    bank = build_fallback_test_bank()
    monkeypatch.setattr(sym_mod, "default_bank", lambda: bank)
    monkeypatch.setattr(render_mod, "default_bank", lambda: bank)

    md_path = tmp_path / "doc.md"
    md_path.write_text("Formula $a + b = 1$.\n", encoding="utf-8")

    # (a) Startup unavailability: single warning with reason, -v source counts, --strict exits != 0
    monkeypatch.setenv("DEEPCURSIVE_DATA", str(tmp_path / "no_data"))
    monkeypatch.delenv("SCRAWLER_DIR", raising=False)
    out_start = tmp_path / "start.pdf"
    rc_warn = cli.render_main([str(md_path), "-o", str(out_start), "--glyph-source", "scrawler", "-v"])
    err_warn = capsys.readouterr().err
    assert rc_warn == 0
    assert err_warn.count("warning: scrawler glyph source unavailable") == 1
    assert "Scrawler-open directory not found" in err_warn
    assert "symbol sources:" in err_warn
    assert "from 'scrawler': 0 distinct (0 total)" in err_warn
    assert f"from '{bank.name}':" in err_warn

    rc_strict_start = cli.render_main(
        [str(md_path), "-o", str(out_start), "--glyph-source", "scrawler", "--strict"]
    )
    err_strict_start = capsys.readouterr().err
    assert rc_strict_start == 3
    assert "strict:" in err_strict_start
    assert "glyph-source scrawler unavailable" in err_strict_start

    # (b) Mid-render failure inside _ensure_models(): single warning with reason,
    #     -v source counts, exit 0 without --strict, exit 3 with --strict
    fake_sdir = tmp_path / "broken_scrawler"
    (fake_sdir / "examples").mkdir(parents=True)
    np.save(fake_sdir / "examples" / "ref_hwr200.npy", np.ones((4, 3), dtype=np.float32))
    # Place a broken scrawler package inside fake_sdir so _ensure_models fails mid-render
    pkg = fake_sdir / "scrawler"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("raise RuntimeError('corrupt scrawler checkpoint')\n", encoding="utf-8")

    def _make_mid_render_failing_src(*a, **kw):
        return ScrawlerGlyphSource(
            ref=None,
            scrawler_dir=fake_sdir,
            device="cpu",
            cache_dir=tmp_path / "mid_cache",
            judge=FakeJudge(["2 a + 1"], name="fake-tt"),
            carrier_bank=bank,
            warn=kw.get("warn"),
        )

    monkeypatch.setattr(sg_mod, "ScrawlerGlyphSource", _make_mid_render_failing_src)
    # Ensure no cached real 'scrawler' module shadows fake_sdir
    for mod_name in [k for k in list(sys.modules) if k == "scrawler" or k.startswith("scrawler.")]:
        monkeypatch.delitem(sys.modules, mod_name, raising=False)

    out_mid = tmp_path / "mid.pdf"
    rc_mid = cli.render_main([str(md_path), "-o", str(out_mid), "--glyph-source", "scrawler", "-v"])
    err_mid = capsys.readouterr().err
    assert rc_mid == 0
    assert err_mid.count("warning: scrawler glyph source unavailable") == 1
    assert "corrupt scrawler checkpoint" in err_mid
    assert "symbol sources:" in err_mid
    assert "from 'scrawler': 0 distinct (0 total)" in err_mid
    assert f"from '{bank.name}':" in err_mid

    for mod_name in [k for k in list(sys.modules) if k == "scrawler" or k.startswith("scrawler.")]:
        monkeypatch.delitem(sys.modules, mod_name, raising=False)

    rc_mid_strict = cli.render_main(
        [str(md_path), "-o", str(out_mid), "--glyph-source", "scrawler", "--strict"]
    )
    err_mid_strict = capsys.readouterr().err
    assert rc_mid_strict == 3
    assert err_mid_strict.count("warning: scrawler glyph source unavailable") == 1
    assert "corrupt scrawler checkpoint" in err_mid_strict
    assert "strict:" in err_mid_strict


@pytest.mark.parametrize(
    "corrupt_bytes",
    [
        b"",  # 0-byte file -> EOFError / BadZipFile
        b"PK\x03\x04truncated-zip-header",  # truncated zip -> zipfile.BadZipFile
        b"not a zip at all 1234567890",  # garbage -> BadZipFile
    ],
)
def test_review_3_corrupt_bank_npz_treated_as_miss_and_regenerated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, corrupt_bytes: bytes
):
    bank = build_fallback_test_bank()
    ref = np.ones((4, 3), dtype=np.float32)
    cache_dir = tmp_path / "cache"
    picker = _AcceptAllPicker(classes=["a", "b"])

    judge1 = _install_carrier_echo_judge(monkeypatch, name="fake-tt")
    src1 = ScrawlerGlyphSource(
        ref=ref,
        ref_label="tinf",
        cache_dir=cache_dir,
        num_variants=2,
        candidates=4,
        judge=judge1,
        carrier_bank=bank,
        glyph_model=_MutatingGlyphModel(classes=["a", "b"]),
        glyph_picker=picker,
        style_row=np.zeros(256, dtype=np.float32),
    )
    assert len(src1.variants("a")) == 2
    assert src1.cache_path is not None

    # Corrupt bank.npz on disk
    (src1.cache_path / "bank.npz").write_bytes(corrupt_bytes)

    # Fresh source must NOT crash; treats corrupt bank as miss and regenerates cleanly
    model2 = _MutatingGlyphModel(classes=["a", "b"])
    src2 = ScrawlerGlyphSource(
        ref=ref,
        ref_label="tinf",
        cache_dir=cache_dir,
        num_variants=2,
        candidates=4,
        judge=judge1,
        carrier_bank=bank,
        glyph_model=model2,
        glyph_picker=picker,
        style_row=np.zeros(256, dtype=np.float32),
    )
    assert src2.available is True
    vars_a = src2.variants("a")
    assert len(vars_a) == 2
    assert len(model2.calls) == 1

    # Third load hits repaired cache with zero model calls
    model3 = _MutatingGlyphModel(classes=["a", "b"])
    src3 = ScrawlerGlyphSource(
        ref=ref,
        ref_label="tinf",
        cache_dir=cache_dir,
        num_variants=2,
        candidates=4,
        judge=FakeJudge([], name="fake-tt"),
        carrier_bank=bank,
        glyph_model=model3,
        glyph_picker=picker,
        style_row=np.zeros(256, dtype=np.float32),
    )
    assert len(src3.variants("a")) == 2
    assert model3.calls == []


def test_review_4_concurrent_cache_writes_merge_without_data_loss(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    bank = build_fallback_test_bank()
    ref = np.ones((4, 3), dtype=np.float32)
    cache_dir = tmp_path / "shared_cache"
    labels = ["a", "b", "x", "U"]
    picker = _AcceptAllPicker(classes=labels)

    # 1) Interleaved writers that both started from empty cache
    judge_a = FakeJudge(["2 a + 1"] * 4, name="fake-tt")
    judge_b = FakeJudge(["2 b + 1"] * 4, name="fake-tt")
    src_a = ScrawlerGlyphSource(
        ref=ref,
        ref_label="tinf",
        cache_dir=cache_dir,
        num_variants=2,
        candidates=4,
        judge=judge_a,
        carrier_bank=bank,
        glyph_model=_MutatingGlyphModel(classes=labels),
        glyph_picker=picker,
        style_row=np.zeros(256, dtype=np.float32),
    )
    src_b = ScrawlerGlyphSource(
        ref=ref,
        ref_label="tinf",
        cache_dir=cache_dir,
        num_variants=2,
        candidates=4,
        judge=judge_b,
        carrier_bank=bank,
        glyph_model=_MutatingGlyphModel(classes=labels),
        glyph_picker=picker,
        style_row=np.zeros(256, dtype=np.float32),
    )
    assert len(src_a.variants("a")) == 2
    assert len(src_b.variants("b")) == 2

    # 2) Concurrent multi-threaded writes of additional disjoint labels
    def _write_one(lab: str) -> int:
        _, carrier = carrier_for_label(lab)
        src_w = ScrawlerGlyphSource(
            ref=ref,
            ref_label="tinf",
            cache_dir=cache_dir,
            num_variants=2,
            candidates=4,
            judge=FakeJudge([carrier] * 4, name="fake-tt"),
            carrier_bank=bank,
            glyph_model=_MutatingGlyphModel(classes=labels),
            glyph_picker=picker,
            style_row=np.zeros(256, dtype=np.float32),
        )
        return len(src_w.variants(lab))

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        futs = [pool.submit(_write_one, lab) for lab in ("x", "U")]
        assert [f.result() for f in futs] == [2, 2]

    # Fresh reader sees ALL 4 labels with ZERO model calls
    model_reader = _MutatingGlyphModel(classes=labels)
    reader = ScrawlerGlyphSource(
        ref=ref,
        ref_label="tinf",
        cache_dir=cache_dir,
        num_variants=2,
        candidates=4,
        judge=FakeJudge([], name="fake-tt"),
        carrier_bank=bank,
        glyph_model=model_reader,
        glyph_picker=picker,
        style_row=np.zeros(256, dtype=np.float32),
    )
    for lab in labels:
        assert len(reader.variants(lab)) == 2
    assert model_reader.calls == []


def test_review_5_per_label_seed_independence_and_weights_device_cache_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    bank = build_fallback_test_bank()
    ref = np.ones((4, 3), dtype=np.float32)
    labels = ["a", "b", "x", "U"]
    picker = _AcceptAllPicker(classes=labels)

    judge = _install_carrier_echo_judge(monkeypatch, name="fake-tt")

    # Generate 'a' alone
    src_single = ScrawlerGlyphSource(
        ref=ref,
        ref_label="tinf",
        cache_dir=tmp_path / "cache_single",
        num_variants=2,
        candidates=4,
        seed=7,
        judge=judge,
        carrier_bank=bank,
        glyph_model=_MutatingGlyphModel(classes=labels),
        glyph_picker=picker,
        style_row=np.zeros(256, dtype=np.float32),
    )
    single_a = src_single.variants("a")

    # Generate 'a' as part of a multi-label prefetch batch in a different order
    src_batch = ScrawlerGlyphSource(
        ref=ref,
        ref_label="tinf",
        cache_dir=tmp_path / "cache_batch",
        num_variants=2,
        candidates=4,
        seed=7,
        judge=judge,
        carrier_bank=bank,
        glyph_model=_MutatingGlyphModel(classes=labels),
        glyph_picker=picker,
        style_row=np.zeros(256, dtype=np.float32),
    )
    src_batch.prefetch(["U", "x", "a", "b"])
    batch_a = src_batch.variants("a")

    assert len(single_a) == len(batch_a) == 2
    for s1, s2 in zip(single_a, batch_a):
        assert len(s1.strokes) == len(s2.strokes)
        for st1, st2 in zip(s1.strokes, s2.strokes):
            assert np.array_equal(st1, st2)

    # Weights fingerprint changes when weight file size or mtime changes
    sdir = tmp_path / "scrawler_weights"
    ckpt = sdir / "ckpt_glyph_dn_u2s" / "fp16" / "step050000.pt"
    ckpt.parent.mkdir(parents=True)
    ckpt.write_bytes(b"weights-v1")
    w1 = scrawler_weights_fingerprint(sdir)
    fp1 = style_fingerprint(ref, ref_label="tinf", judge_tag="texteller", weights_tag=w1, device="cpu")

    # Change size
    ckpt.write_bytes(b"weights-v2-longer")
    w2 = scrawler_weights_fingerprint(sdir)
    assert w2 != w1
    fp2 = style_fingerprint(ref, ref_label="tinf", judge_tag="texteller", weights_tag=w2, device="cpu")
    assert fp2 != fp1

    # Change mtime only (same size)
    st = ckpt.stat()
    os.utime(ckpt, ns=(st.st_atime_ns, st.st_mtime_ns + 5_000_000_000))
    w3 = scrawler_weights_fingerprint(sdir)
    assert w3 != w2

    # Device is part of the cache fingerprint
    fp_mps = style_fingerprint(ref, ref_label="tinf", judge_tag="texteller", weights_tag=w1, device="mps")
    assert fp_mps != fp1


def test_review_6_is_drawn_rejects_dots_and_zero_width_or_height_lines(tmp_path: Path):
    dot_single = {"strokes": [[[0.1, 0.2, 0.0, 0.5]]]}
    dot_multi = {"strokes": [[[0.1, 0.2, 0.0, 0.5], [0.1, 0.2, 0.0, 0.5], [0.1, 0.2, 0.0, 0.5]]]}
    horiz_line = {"strokes": [[[-0.3, 0.0, 0.0, 0.5], [0.3, 0.0, 0.0, 0.5]]]}
    vert_line = {"strokes": [[[0.0, -0.3, 0.0, 0.5], [0.0, 0.3, 0.0, 0.5]]]}
    nan_stroke = {"strokes": [[[0.0, float("nan"), 0.0, 0.5], [0.2, 0.2, 0.0, 0.5]]]}
    normal_2d = {"strokes": [[[-0.2, -0.2, 0.0, 0.5], [0.2, -0.2, 0.0, 0.5], [0.2, 0.2, 0.0, 0.5]]]}

    # Regular 2D glyphs reject dots, flat horizontal lines, flat vertical lines, and NaNs
    for bad in ({"strokes": []}, dot_single, dot_multi, horiz_line, vert_line, nan_stroke):
        assert _is_drawn(bad, cls="a") is False
        assert _is_drawn(bad, cls="0") is False
        assert _is_drawn(bad) is False
    assert _is_drawn(normal_2d, cls="a") is True

    # Expected 0-D / 1-D classes allow their degenerate geometry only
    assert _is_drawn(dot_single, cls=".") is True
    assert _is_drawn(dot_multi, cls=".") is True
    assert _is_drawn(horiz_line, cls="-") is True
    assert _is_drawn(horiz_line, cls="−") is True
    assert _is_drawn(vert_line, cls="-") is False
    assert _is_drawn(vert_line, cls="|") is True
    assert _is_drawn(horiz_line, cls="|") is False

    # End-to-end: degenerate candidates from model are skipped before picker & judge
    class _DegenerateThenValidModel:
        classes = ["a"]

        def sample(self, classes, style, rng):
            del style, rng
            # 2 degenerate + 2 valid
            return [dot_multi, horiz_line, normal_2d, normal_2d][: len(classes)]

    bank = build_fallback_test_bank()
    src = ScrawlerGlyphSource(
        ref=np.ones((4, 3), dtype=np.float32),
        ref_label="geom",
        cache_dir=tmp_path / "geom_cache",
        num_variants=2,
        candidates=4,
        judge=FakeJudge(["2 a + 1"] * 2, name="fake-tt"),
        carrier_bank=bank,
        glyph_model=_DegenerateThenValidModel(),
        glyph_picker=_AcceptAllPicker(classes=["a"]),
        style_row=np.zeros(256, dtype=np.float32),
    )
    vars_a = src.variants("a")
    assert len(vars_a) == 2
    for sym in vars_a:
        assert sym.width > 0.1 and sym.height > 0.1
