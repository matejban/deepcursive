"""Unit tests for the Scrawler diffusion glyph source integration.

All tests run without Scrawler weights, PyTorch checkpoints, or MathWriting
data by injecting deterministic fake GlyphModel / GlyphPicker doubles.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from deepcursive import cli
from deepcursive.bench import build_fallback_test_bank, parse_system_spec, run_benchmark
from deepcursive.engines.mathtext import MathtextEngine
from deepcursive.eval.judges import FakeJudge
from deepcursive.eval.runner import build_systems
from deepcursive.eval.systems import EvalFormula, MathtextSystem
from deepcursive.glyphs import GlyphWriter
from deepcursive.ink import Ink
from deepcursive.markdown import parse_markdown
from deepcursive.paths import REPO_ROOT
from deepcursive.render import render_document
from deepcursive.scrawler_glyphs import (
    SCRAWLER_DONORS,
    ScrawlerGlyphSource,
    _is_drawn,
    carrier_for_label,
    label_to_scrawler_class,
    scrawler_strokes_to_symbol,
    scrawler_weights_fingerprint,
    style_fingerprint,
)
from deepcursive.styles import StyleWriter, merge_banks, origin_report
from deepcursive.symbols import SymbolBank


def _load_script(rel_path: str, module_name: str):
    path = REPO_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(module_name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _FakeGlyphModel:
    """Deterministic double for ``scrawler.glyph_model.GlyphModel``."""

    def __init__(self, classes: list[str] | None = None) -> None:
        self.classes = classes or ["a", "b", "x", "p", "A", "S", "Z", "[", "0", "1", "+", "=", "−", "α"]
        self.calls: list[list[str]] = []

    def sample(self, classes, style, rng):
        self.calls.append(list(classes))
        out = []
        for cls in classes:
            if cls not in self.classes:
                out.append({"strokes": []})
                continue
            dx = float(rng.uniform(-0.02, 0.02))
            if cls == "p":
                # Tall descender shape (aspect < 0.6)
                stroke = [
                    [0.0 + dx, -0.35, 0.0, 0.5],
                    [0.18, -0.25, 0.0, 0.5],
                    [0.0, -0.10, 0.0, 0.5],
                    [0.0, 0.45, 0.0, 0.5],
                ]
                out.append({"strokes": [stroke]})
            elif cls == "Z":
                # Alternate 1-stroke and 2-stroke so modal filter (2 strokes) is exercised
                s1 = [[-0.2 + dx, -0.3, 0.0, 0.5], [0.2, -0.3, 0.0, 0.5], [-0.2, 0.3, 0.0, 0.5], [0.2, 0.3, 0.0, 0.5]]
                s2 = [[-0.1, 0.0, 0.0, 0.5], [0.1, 0.0, 0.0, 0.5]]
                out.append({"strokes": [s1, s2] if rng.random() > 0.25 else [s1]})
            else:
                stroke = [
                    [-0.2 + dx, -0.2, 0.0, 0.5],
                    [0.2, -0.2, 0.0, 0.5],
                    [0.2, 0.2, 0.0, 0.5],
                ]
                out.append({"strokes": [stroke]})
        return out


class _FakeGlyphPicker:
    """Deterministic double for ``scrawler.glyph_model.GlyphPicker``."""

    def __init__(self, *, reject_classes: set[str] | None = None) -> None:
        self.index = {
            c: i
            for i, c in enumerate(["a", "b", "x", "p", "A", "S", "0", "1", "+", "=", "−", "α"])
        }
        self.stroke_counts = {
            "Z": {2: 16, 1: 1},
            "[": {1: 12},
        }
        self.reject_classes = reject_classes or set()
        self.pick_calls: list[tuple[str, float, bool]] = []

    def pick(self, variants, cls, relative_height, force=False):
        self.pick_calls.append((cls, float(relative_height), bool(force)))
        if not variants:
            return None
        if cls in self.reject_classes and not force:
            return None
        return 0


def _make_per_label_judge(
    *,
    name: str = "fake-judge",
    reject_labels: set[str] | None = None,
):
    """Return a fake judge that echoes the exact carrier of each candidate unless rejected."""
    rejected = set(reject_labels or ())
    pending_carriers: list[tuple[str, str]] = []

    class _ExactCarrierJudge:
        def __init__(self) -> None:
            self.name = name
            self.calls: list[int] = []

        def read(self, images):
            self.calls.append(len(images))
            out = []
            for _ in images:
                lab, carrier = pending_carriers.pop(0)
                out.append("?" if lab in rejected else carrier)
            return out

    def _record_render(orig_render):
        def _wrapped(label, sym, carrier_latex, **kwargs):
            pending_carriers.append((label, carrier_latex))
            return orig_render(label, sym, carrier_latex, **kwargs)

        return _wrapped

    return _ExactCarrierJudge(), _record_render


def test_label_to_scrawler_class_mapping_and_exclusions():
    # Direct ASCII and TeX mappings
    assert label_to_scrawler_class("a") == "a"
    assert label_to_scrawler_class("A") == "A"
    assert label_to_scrawler_class("-") == "−"
    assert label_to_scrawler_class("*") == "∗"
    assert label_to_scrawler_class(r"\{") == "{"
    assert label_to_scrawler_class(r"\alpha") == "α"
    assert label_to_scrawler_class(r"\le") == "≤"
    assert label_to_scrawler_class(r"\ge") == "≥"
    assert label_to_scrawler_class(r"\sum") == "∑"
    assert label_to_scrawler_class(r"\int") == "∫"
    # Vetted non-picker classes
    assert label_to_scrawler_class("W") == "W"
    assert label_to_scrawler_class("Z") == "Z"
    assert label_to_scrawler_class("[") == "["
    # Meaning-changing donors MUST NOT map to another symbol
    assert SCRAWLER_DONORS == {}
    assert label_to_scrawler_class("O") is None
    assert label_to_scrawler_class("o") == "o"
    assert label_to_scrawler_class(r"\kappa") is None
    assert label_to_scrawler_class(r"\Sigma") is None
    assert label_to_scrawler_class(r"\Theta") is None
    # Excluded marks (dots, vertical bars, slashes, accents, arrows, blackboard)
    for excluded in (".", r"\cdot", ":", "|", r"\|", "/", r"\rightarrow", r"\leftarrow",
                     r"\Rightarrow", r"\hat", r"\tilde", r"\vec", r"\dot", r"\overline",
                     r"\mathbb{R}", r"\emptyset", r"\equiv"):
        assert label_to_scrawler_class(excluded) is None, f"expected {excluded!r} to be excluded"


def test_scrawler_strokes_to_symbol_normalization_descenders_and_uppercase():
    # Descender 'p': tall narrow shape with top loop wider than bottom stem (y down)
    p_raw = [[[0.0, -0.4, 0.0, 0.5], [0.25, -0.3, 0.0, 0.5], [0.0, -0.1, 0.0, 0.5], [0.0, 0.4, 0.0, 0.5]]]
    sym_p = scrawler_strokes_to_symbol(p_raw, "p", source="scrawler:p#0")
    assert sym_p is not None
    assert sym_p.label == "p"
    assert np.isclose(max(sym_p.width, sym_p.height), 1.0)
    assert sym_p.height == pytest.approx(1.0)
    assert sym_p.width < 0.5
    assert sym_p.source_size > 24.0
    pts = np.concatenate(sym_p.strokes, axis=0)
    assert pts[:, 0].min() == pytest.approx(0.0, abs=1e-3)
    assert pts[:, 1].min() == pytest.approx(0.0, abs=1e-3)
    # Top half still wider than bottom half (orientation preserved, y down)
    top_x = pts[pts[:, 1] < 0.5, 0]
    bot_x = pts[pts[:, 1] >= 0.5, 0]
    assert np.ptp(top_x) > np.ptp(bot_x)

    # Uppercase 'A': wider at bottom than top
    a_raw = [[[-0.3, 0.35, 0.0, 0.5], [0.0, -0.35, 0.0, 0.5], [0.3, 0.35, 0.0, 0.5]]]
    sym_a = scrawler_strokes_to_symbol(a_raw, "A", source="scrawler:A#0")
    assert sym_a is not None
    assert np.isclose(max(sym_a.width, sym_a.height), 1.0)

    # Reject empty / non-finite strokes
    assert scrawler_strokes_to_symbol([], "x") is None
    assert scrawler_strokes_to_symbol([[[0.0, float("nan"), 0.0, 0.5], [1.0, 1.0, 0.0, 0.5]]], "x") is None


def test_scrawler_glyph_source_picker_retry_and_disk_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import deepcursive.scrawler_glyphs as sg_mod

    ref_a = np.array([[0.0, 0.0, 0.0], [0.2, 0.1, 0.0], [0.4, -0.1, 1.0]], dtype=np.float32)
    ref_b = np.array([[0.0, 0.0, 0.0], [0.5, 0.3, 0.0], [0.1, -0.2, 1.0]], dtype=np.float32)
    assert style_fingerprint(ref_a, ref_label="tinf") != style_fingerprint(ref_b, ref_label="tinf")

    judge1, wrap_render = _make_per_label_judge(name="fake-tt")
    monkeypatch.setattr(sg_mod, "_render_candidate_for_judge", wrap_render(sg_mod._render_candidate_for_judge))

    bank = build_fallback_test_bank()
    model = _FakeGlyphModel()
    picker = _FakeGlyphPicker(reject_classes={"S"})
    cache_root = tmp_path / "cache" / "glyph-scrawler"

    src1 = ScrawlerGlyphSource(
        ref=ref_a,
        ref_label="tinf",
        cache_dir=cache_root,
        num_variants=2,
        candidates=4,
        retries=4,
        judge=judge1,
        carrier_bank=bank,
        glyph_model=model,
        glyph_picker=picker,
        style_row=np.ones(256, dtype=np.float32),
    )
    assert src1.available is True
    assert src1.supports("a") is True
    assert src1.supports("Z") is True
    assert src1.supports(r"\rightarrow") is False

    # 1) Normal picker class 'a' -> 2 variants, relative_height < uppercase 'A'
    vars_a = src1.variants("a")
    vars_A = src1.variants("A")
    assert len(vars_a) == 2
    assert len(vars_A) == 2
    rh_a = next(rh for cls, rh, _ in picker.pick_calls if cls == "a")
    rh_A = next(rh for cls, rh, _ in picker.pick_calls if cls == "A")
    assert rh_A > rh_a

    # 2) Rejected class 'S' triggers retry and cleanly falls back (returns []) when picker still rejects
    vars_S = src1.variants("S")
    assert vars_S == []
    assert src1.stats["retries"] == 1
    assert src1.stats["rejected_empty"] == 1
    assert src1.supports("S") is False  # cached as empty so it won't retry again

    # 3) Vetted non-picker class 'Z' filters by modal stroke count (2 strokes)
    vars_Z = src1.variants("Z")
    assert len(vars_Z) >= 1
    assert all(len(s.strokes) == 2 for s in vars_Z)

    # 4) Disk cache exists under <cache_root>/<fingerprint>/ with judge_verified=True
    assert src1.cache_path is not None
    assert (src1.cache_path / "bank.npz").is_file()
    assert (src1.cache_path / "meta.json").is_file()
    meta = json.loads((src1.cache_path / "meta.json").read_text(encoding="utf-8"))
    assert meta["judge_verified"] is True
    assert meta["judge_tag"] == "fake-tt"

    # 5) Fresh instance with same ref reads from disk with ZERO model and ZERO judge calls
    model2 = _FakeGlyphModel()
    picker2 = _FakeGlyphPicker()
    judge2 = FakeJudge([], name="fake-tt")
    src2 = ScrawlerGlyphSource(
        ref=ref_a,
        ref_label="tinf",
        cache_dir=cache_root,
        num_variants=2,
        candidates=4,
        retries=4,
        judge=judge2,
        carrier_bank=bank,
        glyph_model=model2,
        glyph_picker=picker2,
        style_row=np.ones(256, dtype=np.float32),
    )
    loaded_a = src2.variants("a")
    loaded_S = src2.variants("S")
    assert len(loaded_a) == 2
    assert loaded_S == []
    assert len(model2.calls) == 0
    assert judge2.call_sizes == []
    assert src2.stats["cache_hits"] == 1

    # 6) Different reference generates into a separate cache directory
    src3 = ScrawlerGlyphSource(
        ref=ref_b,
        ref_label="other",
        cache_dir=cache_root,
        num_variants=2,
        candidates=4,
        retries=4,
        judge=judge1,
        carrier_bank=bank,
        glyph_model=model2,
        glyph_picker=picker2,
        style_row=np.zeros(256, dtype=np.float32),
    )
    assert src3.fingerprint != src1.fingerprint
    assert len(src3.variants("a")) == 2
    assert len(model2.calls) == 1


def test_three_tier_priority_personal_scrawler_generic(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import deepcursive.scrawler_glyphs as sg_mod

    judge, wrap_render = _make_per_label_judge(name="fake-tt")
    monkeypatch.setattr(sg_mod, "_render_candidate_for_judge", wrap_render(sg_mod._render_candidate_for_judge))

    generic_bank = build_fallback_test_bank()
    # Personal bank has ONLY 'x'
    personal_x = Ink([np.array([[0.0, 0.0], [10.0, 10.0]], dtype=np.float32)])
    personal_bank = SymbolBank.from_inks({"x": [personal_x]}, name="owner")
    merged, origin = merge_banks(personal_bank, generic_bank)

    model = _FakeGlyphModel(classes=["x", "a", "+"])
    picker = _FakeGlyphPicker()
    src = ScrawlerGlyphSource(
        ref=np.ones((4, 3), dtype=np.float32),
        ref_label="owner",
        cache_dir=tmp_path / "cache",
        num_variants=2,
        candidates=4,
        judge=judge,
        carrier_bank=generic_bank,
        glyph_model=model,
        glyph_picker=picker,
        style_row=np.zeros(256, dtype=np.float32),
    )

    writer = StyleWriter(merged, origin, "owner", style_seed=0, glyph_source=src)
    engine = MathtextEngine(merged, writer=writer)
    ink = engine.render(r"x + a \rightarrow 0", np.random.default_rng(0))
    assert len(ink.strokes) > 0

    # 1) 'x' came from personal style -> Scrawler was NEVER asked for 'x'
    assert writer.origin_of("x") == "owner"
    assert all("x" not in batch for batch in model.calls)
    # 2) 'a' and '+' came from Scrawler
    assert writer.origin_of("a") == "scrawler"
    assert writer.origin_of("+") == "scrawler"
    # 3) '\rightarrow' (excluded from Scrawler) and '0' (not in fake model) fell back to generic
    assert writer.origin_of(r"\rightarrow") == generic_bank.name
    assert writer.origin_of("0") == generic_bank.name

    rep = origin_report(writer, writer.coverage)
    assert "from style 'owner'" in rep
    assert "from 'scrawler'" in rep
    assert f"from '{generic_bank.name}'" in rep
    assert "distinct" in rep and "total" in rep


def test_default_bank_byte_identical_and_unavailable_scrawler_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv("DEEPCURSIVE_DATA", str(tmp_path / "nonexistent_data"))
    monkeypatch.delenv("SCRAWLER_DIR", raising=False)

    bank = build_fallback_test_bank()
    doc = parse_markdown("Formula $a + b = 1$.\n")

    res_default = render_document(doc, seed=0, bank=bank)
    res_bank = render_document(doc, seed=0, bank=bank, glyph_source=None)
    assert res_default.pdf == res_bank.pdf

    # Without Scrawler-open, ScrawlerGlyphSource cleanly reports unavailable and falls back
    unavail = ScrawlerGlyphSource("tinf")
    assert unavail.available is False
    assert unavail.supports("a") is False
    assert unavail.variants("a") == []

    res_fallback = render_document(doc, seed=0, bank=bank, glyph_source=unavail)
    assert res_fallback.pdf == res_default.pdf


def test_cli_render_glyph_source_flag(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    bank = build_fallback_test_bank()
    md_path = tmp_path / "note.md"
    md_path.write_text("Test $a + x = 1$.\n", encoding="utf-8")

    import deepcursive.render as render_mod
    import deepcursive.symbols as sym_mod

    monkeypatch.setattr(sym_mod, "default_bank", lambda: bank)
    monkeypatch.setattr(render_mod, "default_bank", lambda: bank)

    out_default = tmp_path / "def.pdf"
    out_bank = tmp_path / "bank.pdf"
    assert cli.render_main([str(md_path), "-o", str(out_default)]) == 0
    assert cli.render_main([str(md_path), "-o", str(out_bank), "--glyph-source", "bank"]) == 0
    assert out_default.read_bytes() == out_bank.read_bytes()

    # With fake ScrawlerGlyphSource + fake judge injected, --glyph-source scrawler succeeds
    import deepcursive.scrawler_glyphs as sg_mod

    judge, wrap_render = _make_per_label_judge(name="fake-tt")
    monkeypatch.setattr(sg_mod, "_render_candidate_for_judge", wrap_render(sg_mod._render_candidate_for_judge))

    fake_src = ScrawlerGlyphSource(
        ref=np.ones((4, 3), dtype=np.float32),
        ref_label="demo",
        cache_dir=tmp_path / "cache",
        num_variants=2,
        candidates=4,
        judge=judge,
        carrier_bank=bank,
        glyph_model=_FakeGlyphModel(),
        glyph_picker=_FakeGlyphPicker(),
        style_row=np.zeros(256, dtype=np.float32),
    )

    monkeypatch.setattr(sg_mod, "ScrawlerGlyphSource", lambda *a, **kw: fake_src)
    out_sc = tmp_path / "sc.pdf"
    assert cli.render_main([str(md_path), "-o", str(out_sc), "--glyph-source", "scrawler", "-v"]) == 0
    assert out_sc.is_file() and out_sc.stat().st_size > 100


def test_bench_specs_and_run_with_fake_glyph_source(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import deepcursive.scrawler_glyphs as sg_mod

    s1 = parse_system_spec("print+scrawler:tinf")
    assert s1.kind == "print" and s1.glyph_source == "scrawler" and s1.scrawler_ref == "tinf"
    assert s1.label == "print+scrawler:tinf"

    s2 = parse_system_spec("empty+scrawler:tinf")
    assert s2.kind == "print" and s2.glyph_source == "scrawler" and s2.scrawler_ref == "tinf"

    s3 = parse_system_spec("style:tinf+scrawler")
    assert s3.kind == "style" and s3.arg == "tinf" and s3.glyph_source == "scrawler" and s3.scrawler_ref == "tinf"
    assert s3.label == "style:tinf+scrawler"

    s4 = parse_system_spec("style:tinf+scrawler:other")
    assert s4.kind == "style" and s4.arg == "tinf" and s4.scrawler_ref == "other"
    assert s4.label == "style:tinf+scrawler:other"

    with pytest.raises(ValueError):
        parse_system_spec("style:+scrawler")
    with pytest.raises(ValueError):
        parse_system_spec("print+scrawler:")

    # Set up isolated data dir with a personal style 'demo' that only has 'x'
    data_root = tmp_path / "data"
    monkeypatch.setenv("DEEPCURSIVE_DATA", str(data_root))
    personal_bank = SymbolBank.from_inks(
        {"x": [Ink([np.array([[0.0, 0.0], [10.0, 10.0]], dtype=np.float32)])]},
        name="demo",
    )
    style_path = data_root / "styles" / "demo"
    personal_bank.save(style_path / "bank.npz")
    (style_path / "meta.json").write_text('{"version": 2, "kind": "personal", "name": "demo"}\n', encoding="utf-8")

    fallback_bank = build_fallback_test_bank()
    import deepcursive.styles as styles_mod

    monkeypatch.setattr(styles_mod, "default_bank", lambda: fallback_bank)

    # Mini benchmark TSV
    bdir = tmp_path / "mini_bench"
    bdir.mkdir()
    (bdir / "symbols.tsv").write_text(
        "id\tlatex\tcategory\tcarrier\tin_model_vocab\tin_model_vocab_after_rewrite\t"
        "carrier_in_model_vocab\tin_renderer\trenderer_how\tcarrier_in_renderer\t"
        "carrier_renderer_how\n"
        "s0\ta\tlatin_lower\tx = a + 1\tyes\tyes\tyes\tyes\tbank\tyes\tbank\n",
        encoding="utf-8",
    )
    (bdir / "formulas.tsv").write_text(
        "id\tlevel\tconstructs\tlatex\ttokens_in_model_vocab\tin_model_vocab_after_rewrite\t"
        "in_renderer\trenderer_how\tn_tokens\toov_tokens\n"
        "f0\t1\tadd\tx + a = 1\tyes\tyes\tyes\tbank\t5\t\n",
        encoding="utf-8",
    )

    glyph_judge, wrap_render = _make_per_label_judge(name="fake-tt")
    monkeypatch.setattr(sg_mod, "_render_candidate_for_judge", wrap_render(sg_mod._render_candidate_for_judge))

    fake_src = ScrawlerGlyphSource(
        ref=np.ones((4, 3), dtype=np.float32),
        ref_label="demo",
        cache_dir=tmp_path / "sc_cache",
        num_variants=2,
        candidates=4,
        judge=glyph_judge,
        carrier_bank=fallback_bank,
        glyph_model=_FakeGlyphModel(classes=["a", "+"]),
        glyph_picker=_FakeGlyphPicker(),
        style_row=np.zeros(256, dtype=np.float32),
    )

    # Variant (a): print+scrawler:demo (must NOT write bench_print_calibration.json)
    bench_cache = tmp_path / "bench_cache"
    rep_a = run_benchmark(
        system="print+scrawler:demo",
        parts=["formulas", "symbols"],
        out_dir=tmp_path / "out_a",
        seeds=[0, 1],
        judge=FakeJudge(["x + a = 1", "x + a = 1", "x = a + 1", "x = a + 1"], name="fake"),
        bench_dir=bdir,
        bank=fallback_bank,
        glyph_source=fake_src,
        cache_dir=bench_cache,
    )
    assert rep_a["config"]["glyph_source"] == "scrawler"
    assert not (bench_cache / "bench_print_calibration.json").exists()
    occ_a = rep_a["parts"]["formulas"]["glyph_sources"]["occurrences"]
    assert occ_a.get("scrawler", 0) >= 2  # 'a' and '+'
    assert occ_a.get("generic", 0) >= 2  # 'x', '=', '1'

    # Variant (b): style:demo+scrawler via scripts/bench.py CLI
    bench_cli = _load_script("scripts/bench.py", "bench_glyph_scrawler_test")
    rc = bench_cli.main(
        [
            "--system", "style:demo+scrawler",
            "--parts", "formulas", "symbols",
            "--out", str(tmp_path / "out_b"),
            "--seeds", "0", "1",
            "--bench-dir", str(bdir),
        ],
        judge=FakeJudge(["x + a = 1", "x + a = 1", "x = a + 1", "x = a + 1"], name="fake"),
        bank=fallback_bank,
        glyph_source=fake_src,
        cache_dir=bench_cache,
    )
    assert rc == 0
    rep_b = json.loads((tmp_path / "out_b" / "report.json").read_text(encoding="utf-8"))
    occ_b = rep_b["parts"]["formulas"]["glyph_sources"]["occurrences"]
    assert occ_b.get("personal", 0) == 1  # 'x'
    assert occ_b.get("scrawler", 0) == 2  # 'a' and '+'
    assert occ_b.get("generic", 0) == 2  # '=' and '1'


def test_eval_legibility_mathtext_scrawler_system(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import deepcursive.scrawler_glyphs as sg_mod

    monkeypatch.setenv("DEEPCURSIVE_DATA", str(tmp_path / "nonexistent_data"))
    monkeypatch.delenv("SCRAWLER_DIR", raising=False)

    # Without Scrawler, mathtext+scrawler cleanly reports unavailable
    systems = build_systems(["mathtext+scrawler"], scrawler_ref="missing")
    assert len(systems) == 1
    assert systems[0].name == "mathtext+scrawler"
    assert systems[0].available is False

    # With fake source + fake judge + fallback bank, MathtextSystem renders normally
    bank = build_fallback_test_bank()
    glyph_judge, wrap_render = _make_per_label_judge(name="fake-tt")
    monkeypatch.setattr(sg_mod, "_render_candidate_for_judge", wrap_render(sg_mod._render_candidate_for_judge))

    fake_src = ScrawlerGlyphSource(
        ref=np.ones((4, 3), dtype=np.float32),
        ref_label="demo",
        cache_dir=tmp_path / "cache",
        num_variants=2,
        candidates=4,
        judge=glyph_judge,
        carrier_bank=bank,
        glyph_model=_FakeGlyphModel(),
        glyph_picker=_FakeGlyphPicker(),
        style_row=np.zeros(256, dtype=np.float32),
    )
    engine = MathtextEngine(bank, glyph_source=fake_src)
    sys_ms = MathtextSystem(engine=engine, glyph_source=fake_src, name="mathtext+scrawler")
    assert sys_ms.available is True
    out = sys_ms.generate([EvalFormula("f0", "q1", "a + x = 1", [])], seed=0)
    assert out[0][0].supported is True
    assert out[0][0].strokes
