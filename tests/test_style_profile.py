"""Writer profile (``profile.json``): traits, reference line, glyph-source order, CLI and MCP.

No dataset, no Scrawler, no judge: lines are synthetic cursive-like loops, the
glyph source is a fake that hands out variants of the synthetic bank, and the
capability check is monkeypatched.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from deepcursive import cli, mcp_tools, render, style_profile
from deepcursive.layout import layout_preset
from deepcursive.lines import Line, write_lines_jsonl
from deepcursive.symbols import SymbolBank, style_dir

DOC_MD = "# Naslov\n\nTekst s formulom $a + b = c$ i $x^2 \\le y$.\n"


# --------------------------------------------------------------------------
# Synthetic handwriting
# --------------------------------------------------------------------------


def _word(x0: float, baseline: float, letters: int, xh: float, *, rng) -> list[np.ndarray]:
    """One connected 'word' of zigzag letters: a slanting upstroke, then a vertical downstroke.

    Every third letter has an ascender (2.3 x-height), long words end in a descender.
    """
    pts = [np.array([[x0, baseline]])]
    x = x0
    for i in range(letters):
        h = xh * (2.3 if i % 3 == 1 else 1.0)
        up = np.stack([np.linspace(x, x + 1.3 * h, 10), np.linspace(baseline, baseline - h, 10)], axis=1)
        down = np.stack([np.full(10, x + 1.3 * h), np.linspace(baseline - h, baseline, 10)], axis=1)
        pts += [up[1:], down[1:]]
        x += 1.3 * h + 0.1 * xh
    if letters > 4:
        pts.append(np.stack([np.full(8, x), np.linspace(baseline, baseline + 0.9 * xh, 8)], axis=1))
    stroke = np.concatenate(pts, axis=0)
    stroke += rng.normal(0.0, 0.01 * xh, size=stroke.shape)
    return [stroke]


def _shear(strokes, slant_deg: float, baseline: float):
    k = math.tan(math.radians(slant_deg))
    return [np.stack([s[:, 0] - k * (s[:, 1] - baseline), s[:, 1]], axis=1) for s in strokes]


def make_lines(n: int = 8, *, xh: float = 6.0, slant: float = 12.0, gap: float = 9.0,
               spacing: float = 24.0, unit: str = "pt", caps_line: bool = False) -> list[Line]:
    rng = np.random.default_rng(1)
    out = []
    for i in range(n):
        baseline = 80.0 + i * spacing
        strokes = []
        x = 40.0
        for _ in range(4):
            letters = int(rng.integers(5, 8))
            strokes += _word(x, baseline, letters, xh, rng=rng)
            x = max(float(s[:, 0].max()) for s in strokes) + gap
        strokes = _shear(strokes, slant, baseline)
        pts = np.concatenate(strokes)
        bbox = (float(pts[:, 0].min()), float(pts[:, 1].min()), float(pts[:, 0].max()), float(pts[:, 1].max()))
        out.append(Line(id=f"notes:p01-{i + 1:03d}", page=1, index=i + 1, bbox=bbox, strokes=strokes,
                        source="notes.pdf", format="pdf", unit=unit))
    if caps_line:
        # Printed capitals: many short strokes, all of the same height.
        baseline = 80.0 + n * spacing
        strokes = []
        for j in range(30):
            x = 40.0 + j * 9.0
            strokes.append(np.array([[x, baseline], [x, baseline - 1.6 * xh]]))
            strokes.append(np.array([[x, baseline - 1.6 * xh], [x + 4.0, baseline - 1.6 * xh]]))
        pts = np.concatenate(strokes)
        bbox = (float(pts[:, 0].min()), float(pts[:, 1].min()), float(pts[:, 0].max()), float(pts[:, 1].max()))
        out.append(Line(id=f"notes:p01-{n + 1:03d}", page=1, index=n + 1, bbox=bbox, strokes=strokes,
                        source="notes.pdf", format="pdf", unit=unit))
    return out


def _write_sample_inkml(path: Path) -> Path:
    """A minimal W3C InkML file with one short line (no units)."""
    path.write_text(
        """<?xml version="1.0" encoding="UTF-8"?>
<ink xmlns="http://www.w3.org/2003/InkML">
  <traceFormat><channel name="X" type="decimal"/><channel name="Y" type="decimal"/></traceFormat>
  <trace id="t0">10 40, 18 32, 24 40, 30 35</trace>
  <trace id="t1">38 30, 40 42, 48 36, 54 40</trace>
  <trace id="t2">62 34, 68 41, 76 33, 84 40</trace>
</ink>
""",
        encoding="utf-8",
    )
    return path


def _make_style(name: str, lines: list[Line]) -> Path:
    sdir = style_dir(name)
    sdir.mkdir(parents=True, exist_ok=True)
    write_lines_jsonl(sdir / "lines.jsonl", lines)
    (sdir / "meta.json").write_text(json.dumps({"version": 1, "kind": "lines", "name": name,
                                                "lines_sources": ["notes.pdf"]}), encoding="utf-8")
    return sdir


class FakeGlyphSource:
    """Stands in for ScrawlerGlyphSource: 'generates' variants of a bank, counts work."""

    name = "scrawler"

    def __init__(self, bank: SymbolBank, *, labels: set[str] | None = None, reject: set[str] = frozenset()):
        self._bank = bank
        self._labels = labels
        self._reject = set(reject)
        self._symbols: dict = {}
        self._empty_labels: set[str] = set()
        self._allowed_classes = None
        self.available = True
        self.cache_only = False
        self.runtime_failure = False
        self.unavailable_reason = None
        self.fingerprint = "fake-0123"
        self.generated = 0
        self.closed = False

    def _ok(self, label: str) -> bool:
        return label in self._bank and (self._labels is None or label in self._labels)

    def supports(self, label: str) -> bool:
        return self._ok(label) and label not in self._empty_labels

    def _gen(self, label: str) -> None:
        if label in self._symbols or label in self._empty_labels:
            return
        self.generated += 1
        if label in self._reject or not self._ok(label):  # the judge rejects what it cannot read
            self._empty_labels.add(label)
        else:
            self._symbols[label] = self._bank.variants(label)

    def prefetch(self, labels) -> None:
        for label in labels:
            self._gen(label)

    def variants(self, label: str):
        self._gen(label)
        return list(self._symbols.get(label, []))

    def summary_stats(self) -> dict:
        return {"fingerprint": self.fingerprint, "judge_tag": "fakejudge", "weights_tag": "w",
                "device": "cpu", "cached_labels": len(self._symbols),
                "rejected_labels": sorted(self._empty_labels), "generated_labels": self.generated}

    def close(self) -> None:
        self.closed = True


def _cap(ready: bool) -> dict:
    return {"dostupno": ready, "spremno_za_generiranje": ready, "putanja": "/x" if ready else None,
            "tezine_prisutne": ready, "nedostaju_datoteke": [], "torch_instaliran": ready,
            "sudac_dostupan": ready, "sto_dobivas": "", "naredba": "./scripts/setup.sh --with-scrawler --with-model"}


@pytest.fixture
def data_tmp(tmp_path, monkeypatch):
    monkeypatch.setenv("DEEPCURSIVE_DATA", str(tmp_path / "data"))
    monkeypatch.delenv("SCRAWLER_DIR", raising=False)
    monkeypatch.setenv("DEEPCURSIVE_EVAL_PYTHON", str(tmp_path / "no-eval-python"))
    return tmp_path / "data"


@pytest.fixture
def scrawler_ready(monkeypatch, synthetic_bank):
    """Scrawler 'installed': plan_render/prepare_glyphs get a FakeGlyphSource."""
    made: list[FakeGlyphSource] = []
    calls: list[dict] = []

    def fake_make(name, profile=None, *, ref=None, warn=None, **kw):
        calls.append({"name": name, "ref": ref, "path": style_profile.glyph_reference_path(name, profile), **kw})
        src = FakeGlyphSource(synthetic_bank, labels={"a", "b", "c", "x", "y", "+", "=", "2"})
        # The disk cache survives between sources of the same style.
        for prev in made:
            src._symbols.update(prev._symbols)
            src._empty_labels |= prev._empty_labels
        made.append(src)
        return src

    monkeypatch.setattr(style_profile, "scrawler_capability", lambda: _cap(True))
    monkeypatch.setattr(style_profile, "make_glyph_source", fake_make)
    return made, calls


@pytest.fixture
def no_scrawler(monkeypatch):
    monkeypatch.setattr(style_profile, "scrawler_capability", lambda: _cap(False))


# --------------------------------------------------------------------------
# Traits and reference line
# --------------------------------------------------------------------------


def test_measure_traits_recovers_slant_size_and_spacing():
    lines = make_lines(xh=6.0, slant=12.0, gap=9.0, spacing=24.0)
    tr = style_profile.measure_traits(lines)
    assert tr["unit"] == "pt"
    assert tr["slant_deg"] == pytest.approx(12.0, abs=2.0)
    assert tr["x_height"] == pytest.approx(6.0, rel=0.2)
    assert tr["word_gap"] == pytest.approx(9.0, rel=0.3)
    assert tr["line_spacing"] == pytest.approx(24.0, rel=0.1)
    upright = style_profile.measure_traits(make_lines(slant=0.0))
    assert upright["slant_deg"] == pytest.approx(0.0, abs=2.0)
    left = style_profile.measure_traits(make_lines(slant=-8.0))
    assert left["slant_deg"] == pytest.approx(-8.0, abs=2.0)


def test_measure_traits_without_ink_reports_none():
    tr = style_profile.measure_traits([])
    assert tr["slant_deg"] is None and tr["x_height"] is None and tr["word_gap"] is None


def test_render_defaults_follow_traits_within_limits():
    rd = style_profile.render_defaults({"unit": "pt", "slant_deg": 12.0, "x_height": 8.75,
                                        "word_gap_per_x_height": 1.5})
    assert rd["slant"] == 12.0
    assert rd["font_size"] == pytest.approx(8.75 / style_profile.TEXT_X_HEIGHT_EM, rel=0.01)
    assert rd["word_gap"] == pytest.approx(1.5 * style_profile.TEXT_X_HEIGHT_EM, rel=0.01)
    # Unknown units never set a size; extreme values are clamped.
    assert "font_size" not in style_profile.render_defaults({"unit": "unknown", "x_height": 3.0})
    tiny = style_profile.render_defaults({"unit": "pt", "x_height": 0.5, "slant_deg": 80.0})
    assert tiny["font_size"] == pytest.approx(0.8 * 16.0)
    assert tiny["slant"] == 30.0


def test_reference_line_prefers_transcribed_prose_with_most_letters():
    lines = make_lines(n=4)
    lines[0].text = "abc abc abc abc abc"  # few distinct letters
    lines[1].text = "x = 2 + y, sum_i a_i"  # math and digits: not prose
    lines[2].text = "the quick brown fox jumps"
    lines[3].text = "JUST CAPITALS HERE"
    ref, info = style_profile.choose_glyph_reference(lines, x_height=6.0)
    assert ref is lines[2]
    assert info["chosen_by"] == "transcription"
    assert info["distinct_letters"] == len(set("thequickbrownfoxjumps"))


def test_reference_line_by_shape_skips_printed_capitals():
    lines = make_lines(n=3, caps_line=True)
    ref, info = style_profile.choose_glyph_reference(lines, x_height=6.0)
    assert info["chosen_by"] == "shape"
    assert ref is not None and ref.id != lines[-1].id
    caps_only = [lines[-1]]
    ref2, info2 = style_profile.choose_glyph_reference(caps_only, x_height=6.0)
    assert ref2 is None and "capitals" in info2["reason"]


# --------------------------------------------------------------------------
# build_profile and style add
# --------------------------------------------------------------------------


def test_build_profile_writes_profile_and_glyph_reference(data_tmp, no_scrawler):
    sdir = _make_style("ana", make_lines())
    prof = style_profile.build_profile("ana")
    saved = json.loads((sdir / "profile.json").read_text(encoding="utf-8"))
    assert saved == prof
    assert prof["version"] == style_profile.PROFILE_VERSION
    assert prof["lines"] == 8
    assert prof["glyph_reference"]["file"] == "glyph_ref.npy"
    ref = np.load(sdir / "glyph_ref.npy")
    assert ref.ndim == 2 and ref.shape[1] == 3 and len(ref) == prof["glyph_reference"]["points"]
    assert prof["own_symbols"] == {"present": False, "symbols": 0, "variants": 0, "reviewed": False}
    assert prof["text_style"]["present"] is False
    assert prof["render"]["slant"] == pytest.approx(12.0, abs=2.0)
    assert prof["scrawler_glyphs"]["status"] == "not_prepared"


def test_style_add_cli_writes_profile_and_says_what_is_missing(data_tmp, tmp_path, no_scrawler, capsys):
    inkml = _write_sample_inkml(tmp_path / "notes.inkml")
    assert cli.main(["style", "add", str(inkml), "--name", "iva", "--prepare-glyphs"]) == 0
    err = capsys.readouterr().err
    assert (data_tmp / "styles" / "iva" / "profile.json").is_file()
    assert "style 'iva'" in err
    # Nothing skipped silently: missing reference line / Scrawler and the generic fallback are named.
    assert "reference line for formula glyphs" in err
    assert "Scrawler glyphs" in err and "generic hand" in err
    assert "measured:" in err and "render --style iva uses" in err


def test_style_show_review_and_rebuild(data_tmp, no_scrawler, synthetic_bank, capsys):
    sdir = _make_style("ana", make_lines())
    assert cli.main(["style", "show", "ana"]) == 1  # no profile yet: says so, writes nothing
    assert not (sdir / "profile.json").exists()
    assert "works as before" in capsys.readouterr().err
    assert cli.main(["style", "show", "ana", "--rebuild"]) == 0
    capsys.readouterr()
    # No own bank -> reviewing is refused.
    assert cli.main(["style", "show", "ana", "--symbols-reviewed", "yes"]) == 1
    synthetic_bank.save(sdir / "bank.npz")
    assert cli.main(["style", "show", "ana", "--rebuild"]) == 0
    assert "NOT reviewed" in capsys.readouterr().err
    assert cli.main(["style", "show", "ana", "--symbols-reviewed", "yes"]) == 0
    assert "reviewed, used first" in capsys.readouterr().out
    prof = style_profile.load_profile("ana")
    assert prof["own_symbols"]["reviewed"] is True
    # Rebuilding keeps the review while the bank is unchanged...
    style_profile.build_profile("ana")
    assert style_profile.load_profile("ana")["own_symbols"]["reviewed"] is True
    # ...and drops it when the bank changes.
    SymbolBank({"a": synthetic_bank.variants("a")}, name="ana").save(sdir / "bank.npz")
    style_profile.build_profile("ana")
    assert style_profile.load_profile("ana")["own_symbols"]["reviewed"] is False


def test_unsupported_profile_version_is_an_error(data_tmp, fake_default_bank_cli, tmp_path, capsys):
    sdir = _make_style("ana", make_lines())
    (sdir / "profile.json").write_text(json.dumps({"version": 99}), encoding="utf-8")
    src = tmp_path / "d.md"
    src.write_text(DOC_MD, encoding="utf-8")
    assert cli.main(["render", str(src), "--style", "ana", "-o", str(tmp_path / "o.pdf")]) == 2
    assert "version" in capsys.readouterr().err


# --------------------------------------------------------------------------
# Glyph preparation
# --------------------------------------------------------------------------


def test_prepare_glyphs_records_cache_judge_and_rate(data_tmp, scrawler_ready, capsys):
    made, calls = scrawler_ready
    _make_style("ana", make_lines())
    style_profile.build_profile("ana")
    status = style_profile.prepare_glyphs("ana", progress=lambda m: print(m))
    out = capsys.readouterr().out
    assert "preparing" in out and "once" in out
    assert status["status"] == "ready"
    assert status["cache"] == "fake-0123" and status["judge"] == "fakejudge"
    assert status["symbols"] == len(made[0]._symbols) > 0
    assert "seconds_per_glyph" in status
    assert calls[0]["path"] == style_dir("ana") / "glyph_ref.npy"
    assert made[0].closed
    assert style_profile.load_profile("ana")["scrawler_glyphs"]["status"] == "ready"


def test_prepare_glyphs_without_scrawler_generates_nothing(data_tmp, no_scrawler, monkeypatch):
    _make_style("ana", make_lines())
    style_profile.build_profile("ana")
    monkeypatch.setattr(style_profile, "make_glyph_source",
                        lambda *a, **k: pytest.fail("no source may be created without Scrawler"))
    status = style_profile.prepare_glyphs("ana", progress=lambda m: None)
    assert status["status"] == "unavailable"
    assert any("Scrawler" in m for m in status["missing"])
    assert any("judge" in m for m in status["missing"])


# --------------------------------------------------------------------------
# render --style NAME with a profile
# --------------------------------------------------------------------------


@pytest.fixture
def fake_default_bank_cli(monkeypatch, synthetic_bank):
    monkeypatch.setattr(render, "default_bank", lambda: synthetic_bank)
    return synthetic_bank


def _render(tmp_path, *extra):
    src = tmp_path / "doc.md"
    src.write_text(DOC_MD, encoding="utf-8")
    out = tmp_path / "doc.pdf"
    rc = cli.main(["render", str(src), "-o", str(out), *extra])
    return rc, out


def test_render_profile_style_uses_scrawler_then_generic(data_tmp, tmp_path, scrawler_ready,
                                                         fake_default_bank_cli, capsys, monkeypatch):
    made, _ = scrawler_ready
    _make_style("ana", make_lines(slant=12.0))
    style_profile.build_profile("ana")
    seen = {}
    real_render_file = render.render_file

    def spy(*a, **kw):
        seen.update(kw)
        return real_render_file(*a, **kw)

    monkeypatch.setattr(render, "render_file", spy)
    rc, out = _render(tmp_path, "--style", "ana", "-v", "--strict")
    err = capsys.readouterr().err
    assert rc == 0 and out.read_bytes().startswith(b"%PDF")
    assert "preparing" in err  # first render prepares the core glyphs, with a time estimate
    assert "glyphs from scrawler -> generic" in err
    m = [ln for ln in err.splitlines() if ln.startswith("glyph sources:")][0]
    assert "scrawler 0 distinct" not in m and "generic" in m
    # Slant is the profile's measured one (not reduced by the glyphs' lean); formulas get no
    # extra shear because Scrawler glyphs already lean like the writer.
    prof = style_profile.load_profile("ana")
    assert seen["options"].slant == pytest.approx(prof["render"]["slant"], abs=0.051)
    assert seen["options"].inline_slant == 0.0
    assert seen["writer"].glyph_source in made and seen["writer"].glyph_source.closed
    assert style_profile.load_profile("ana")["scrawler_glyphs"]["status"] == "ready"
    # Second render: nothing left to prepare.
    rc, _ = _render(tmp_path, "--style", "ana")
    assert rc == 0 and "preparing" not in capsys.readouterr().err


def test_render_profile_options_given_by_user_win(data_tmp, tmp_path, no_scrawler,
                                                  fake_default_bank_cli, capsys, monkeypatch):
    _make_style("ana", make_lines(slant=12.0))
    style_profile.build_profile("ana")
    seen = []
    real_render_file = render.render_file
    monkeypatch.setattr(render, "render_file", lambda *a, **kw: (seen.append(kw), real_render_file(*a, **kw))[1])
    assert _render(tmp_path, "--style", "ana", "--slant", "3")[0] == 0
    assert seen[-1]["options"].slant == 3.0
    assert _render(tmp_path, "--style", "ana", "--layout", "compact")[0] == 0
    assert seen[-1]["options"] == layout_preset("compact")
    prof = style_profile.load_profile("ana")
    assert _render(tmp_path, "--style", "ana")[0] == 0
    assert seen[-1]["options"].font_size == prof["render"]["font_size"]
    err = capsys.readouterr().err
    assert "Scrawler is not installed" in err  # said, not silent


def test_render_profile_strict_only_fails_for_explicit_sources(data_tmp, tmp_path, no_scrawler,
                                                               fake_default_bank_cli, capsys):
    _make_style("ana", make_lines())
    style_profile.build_profile("ana")
    # Automatic choice: Scrawler missing is a note, not a strict failure.
    assert _render(tmp_path, "--style", "ana", "--strict")[0] == 0
    capsys.readouterr()
    # Explicitly requested Scrawler that cannot work: --strict fails.
    rc, _ = _render(tmp_path, "--style", "ana", "--glyph-source", "scrawler", "--strict")
    err = capsys.readouterr().err
    assert rc == 3 and "Scrawler glyphs unavailable" in err


def test_render_profile_explicit_bank_skips_scrawler(data_tmp, tmp_path, scrawler_ready,
                                                     fake_default_bank_cli, capsys):
    made, _ = scrawler_ready
    _make_style("ana", make_lines())
    style_profile.build_profile("ana")
    assert _render(tmp_path, "--style", "ana", "--glyph-source", "bank", "-v")[0] == 0
    assert made == []
    assert "glyphs from generic" in capsys.readouterr().err


def test_render_profile_own_symbols_only_when_reviewed(data_tmp, tmp_path, scrawler_ready,
                                                       fake_default_bank_cli, synthetic_bank, capsys):
    sdir = _make_style("ana", make_lines())
    SymbolBank({lb: synthetic_bank.variants(lb) for lb in ("a", "b")}, name="ana").save(sdir / "bank.npz")
    style_profile.build_profile("ana")
    assert _render(tmp_path, "--style", "ana", "-v")[0] == 0
    err = capsys.readouterr().err
    assert "not reviewed" in err
    assert "glyph sources: own 0 distinct" in err
    style_profile.set_symbols_reviewed("ana", True)
    assert _render(tmp_path, "--style", "ana", "-v")[0] == 0
    err = capsys.readouterr().err
    assert "glyphs from own -> scrawler -> generic" in err
    line = [ln for ln in err.splitlines() if ln.startswith("glyph sources:")][0]
    assert not line.startswith("glyph sources: own 0 distinct")


def test_style_without_profile_never_takes_the_profile_path(data_tmp, tmp_path, fake_default_bank_cli,
                                                            synthetic_bank, monkeypatch):
    sdir = style_dir("old")
    sdir.mkdir(parents=True)
    synthetic_bank.save(sdir / "bank.npz")
    monkeypatch.setattr(cli, "_run_render_profile", lambda *a, **k: pytest.fail("profile path used"))
    monkeypatch.setattr(style_profile, "plan_render", lambda *a, **k: pytest.fail("plan_render used"))
    assert _render(tmp_path, "--style", "old")[0] == 0
    assert _render(tmp_path)[0] == 0


def test_default_render_unchanged_by_new_defaults(data_tmp, tmp_path, fake_default_bank_cli):
    """--layout/--glyph-source defaults became None: same PDF as passing the old defaults."""
    rc, out = _render(tmp_path, "--seed", "3")
    a = out.read_bytes()
    rc2, out2 = _render(tmp_path, "--seed", "3", "--layout", "airy", "--glyph-source", "bank")
    assert rc == rc2 == 0 and out2.read_bytes() == a


# --------------------------------------------------------------------------
# Text-engine hook
# --------------------------------------------------------------------------


def test_text_engine_for_follows_style_request_and_installation(monkeypatch):
    prof = {"text_style": {"present": True}}
    monkeypatch.setattr(style_profile, "text_model_missing", lambda: None)
    assert style_profile.text_engine_for(prof)[0] == "model"
    assert style_profile.text_engine_for(prof, "auto")[0] == "model"
    assert style_profile.text_engine_for(prof, "glyphs")[0] is None  # an explicit request wins
    assert style_profile.text_engine_for({"text_style": {"present": False}})[0] is None
    monkeypatch.setattr(style_profile, "text_model_missing", lambda: "the Scrawler checkout")
    engine, why = style_profile.text_engine_for(prof)
    assert engine is None and why.startswith("connected text unavailable") and "Scrawler checkout" in why


def test_text_model_missing_names_what_is_absent(data_tmp, monkeypatch):
    assert "Scrawler checkout" in style_profile.text_model_missing()
    sdir = data_tmp / "scr"
    sdir.mkdir(parents=True)
    monkeypatch.setenv("SCRAWLER_DIR", str(sdir))
    assert "weights" in style_profile.text_model_missing()
    for rel in style_profile._TEXT_MODEL_WEIGHT_FILES:
        (sdir / rel).parent.mkdir(parents=True, exist_ok=True)
        (sdir / rel).write_bytes(b"x")
    monkeypatch.setattr("importlib.util.find_spec", lambda name, *a: object())
    assert style_profile.text_model_missing() is None


# --------------------------------------------------------------------------
# MCP: same path
# --------------------------------------------------------------------------


def test_mcp_dodaj_stil_and_stanje_stila_use_the_profile(data_tmp, tmp_path, no_scrawler, fake_default_bank_cli):
    ws = tmp_path / "ws"
    ws.mkdir()
    inkml = _write_sample_inkml(ws / "b.inkml")
    res = mcp_tools.dodaj_stil(datoteka=inkml, ime="ana", allowed_dirs=[ws], pripremi_znakove=True)
    assert res["profil"]["name"] == "ana"
    assert res["profil"] == style_profile.load_profile("ana")
    assert res["opis"] and res["opis"][0].startswith("style 'ana'")
    assert "nisu pripremljeni" in res["sazetak"]
    st = mcp_tools.stanje_stila("ana")
    assert st["profil"]["name"] == "ana" and st["opis"]
    assert st["znakovi_formula"]["status"] == "unavailable"


def test_mcp_napisi_profile_style_uses_plan(data_tmp, tmp_path, scrawler_ready, fake_default_bank_cli):
    made, _ = scrawler_ready
    _make_style("ana", make_lines(slant=12.0))
    style_profile.build_profile("ana")
    res = mcp_tools.napisi(DOC_MD, stil="ana", output_dir=tmp_path / "o", allowed_dirs=[tmp_path])
    assert res["stil"] == "ana"
    assert res["znakovi"] == "scrawler"
    assert made and made[-1].closed
    res2 = mcp_tools.napisi(DOC_MD, stil="ana", znakovi="bank", output_dir=tmp_path / "o",
                            allowed_dirs=[tmp_path])
    assert res2["znakovi"] == "bank" and res2["stil"] == "generic"
    assert any("generic hand" in r for r in res2["rezerve"])


# --------------------------------------------------------------------------
# Wiring: render --style NAME and MCP napisi pick the connected-text engine
# --------------------------------------------------------------------------


@pytest.fixture
def text_style_ready(data_tmp, tmp_path, no_scrawler, fake_default_bank_cli, monkeypatch):
    """Style 'ana' with reference lines and a text style; the text backend is the fake one."""
    from deepcursive.textmodel import engine as eng_mod
    from deepcursive.textmodel import FakeTextBackend, TextLine, save_text_style

    _make_style("ana", make_lines(slant=12.0))
    t = np.linspace(0.0, 2.0 * np.pi, 32, dtype=np.float32)
    ref = TextLine(strokes=[np.stack([t * 6.0, 10.0 + 5.0 * np.sin(t)], axis=1).astype(np.float32)],
                   text="Primjer teksta za test", id="p01-001", source="test")
    save_text_style("ana", [ref], overwrite=True)
    style_profile.build_profile("ana")
    monkeypatch.setattr(eng_mod, "ScrawlerBackend", lambda **kw: FakeTextBackend())
    monkeypatch.setattr(style_profile, "text_model_missing", lambda: None)
    seen: dict = {}
    real_render_file = render.render_file

    def spy(*a, **kw):
        seen.clear()
        seen.update(kw)
        return real_render_file(*a, **kw)

    monkeypatch.setattr(render, "render_file", spy)
    return seen


def test_render_style_with_text_style_uses_connected_text(text_style_ready, tmp_path, capsys):
    rc, out = _render(tmp_path, "--style", "ana", "-v")
    err = capsys.readouterr().err
    assert rc == 0 and out.read_bytes().startswith(b"%PDF")
    assert text_style_ready["text_engine"] == "model" and text_style_ready["text_style"] == "ana"
    assert "text engine: model" in err
    assert "connected text unavailable" not in err


def test_render_style_explicit_glyphs_wins(text_style_ready, tmp_path, capsys):
    rc, out = _render(tmp_path, "--style", "ana", "--text-engine", "glyphs")
    err = capsys.readouterr().err
    assert rc == 0 and "text_engine" not in text_style_ready
    assert "connected text unavailable" not in err


def test_render_style_without_text_model_falls_back_with_one_line(text_style_ready, tmp_path, capsys,
                                                                  monkeypatch):
    monkeypatch.setattr(style_profile, "text_model_missing", lambda: "the Scrawler checkout")
    rc, out = _render(tmp_path, "--style", "ana")
    err = capsys.readouterr().err
    assert rc == 0 and out.read_bytes().startswith(b"%PDF")
    assert "text_engine" not in text_style_ready
    assert err.count("connected text unavailable") == 1 and "Scrawler checkout" in err


def test_render_style_without_text_style_is_unchanged(data_tmp, tmp_path, no_scrawler, fake_default_bank_cli,
                                                      monkeypatch, capsys):
    _make_style("bea", make_lines(slant=12.0))
    style_profile.build_profile("bea")
    monkeypatch.setattr(style_profile, "text_model_missing", lambda: None)
    seen: dict = {}
    real = render.render_file
    monkeypatch.setattr(render, "render_file", lambda *a, **kw: (seen.update(kw), real(*a, **kw))[1])
    rc, out = _render(tmp_path, "--style", "bea")
    err = capsys.readouterr().err
    assert rc == 0 and "text_engine" not in seen and "connected text" not in err


def test_render_without_style_ignores_profile_wiring(data_tmp, tmp_path, fake_default_bank_cli, monkeypatch, capsys):
    monkeypatch.setattr(style_profile, "text_model_missing", lambda: None)
    seen: dict = {}
    real = render.render_file
    monkeypatch.setattr(render, "render_file", lambda *a, **kw: (seen.update(kw), real(*a, **kw))[1])
    rc, out = _render(tmp_path)
    assert rc == 0 and "text_engine" not in seen


def test_style_show_states_the_text_engine(text_style_ready, monkeypatch):
    prof = style_profile.load_profile("ana")
    assert any("connected-text engine" in ln for ln in style_profile.describe(prof))
    monkeypatch.setattr(style_profile, "text_model_missing", lambda: "PyTorch")
    lines = style_profile.describe(prof)
    assert any("connected text unavailable" in ln and "PyTorch" in ln for ln in lines)
    assert not any("not in this build" in ln for ln in lines)


def test_mcp_napisi_auto_uses_connected_text_and_glyphs_wins(text_style_ready, tmp_path):
    res = mcp_tools.napisi(DOC_MD, stil="ana", output_dir=tmp_path / "o", allowed_dirs=[tmp_path])
    assert res["tekst"] == "model"
    assert not any("unavailable" in w for w in res["sva_upozorenja"])
    res2 = mcp_tools.napisi(DOC_MD, stil="ana", tekst="bank", output_dir=tmp_path / "o",
                            allowed_dirs=[tmp_path])
    assert res2["tekst"] == "glyphs"


def test_mcp_napisi_without_text_model_says_so_once(text_style_ready, tmp_path, monkeypatch):
    monkeypatch.setattr(style_profile, "text_model_missing", lambda: "the Scrawler checkout")
    res = mcp_tools.napisi(DOC_MD, stil="ana", output_dir=tmp_path / "o", allowed_dirs=[tmp_path])
    assert res["tekst"] == "glyphs"
    msgs = [w for w in res["sva_upozorenja"] if "connected text unavailable" in w]
    assert len(msgs) == 1


def test_mcp_napisi_style_without_text_style_stays_glyphs(data_tmp, tmp_path, no_scrawler, fake_default_bank_cli,
                                                          monkeypatch):
    _make_style("bea", make_lines(slant=12.0))
    style_profile.build_profile("bea")
    monkeypatch.setattr(style_profile, "text_model_missing", lambda: None)
    res = mcp_tools.napisi(DOC_MD, stil="bea", output_dir=tmp_path / "o", allowed_dirs=[tmp_path])
    assert res["tekst"] == "glyphs"


# --------------------------------------------------------------------------
# Review 2 (feat/new-writer): unknown engine, clean error without the model, MPS fallback up front
# --------------------------------------------------------------------------


def test_text_engine_for_rejects_an_unknown_engine():
    with pytest.raises(ValueError, match="unknown text engine"):
        style_profile.text_engine_for({"text_style": {"present": True}}, "nepoznato")


def test_scrawler_backend_without_checkout_raises_the_named_error(tmp_path):
    from deepcursive.textmodel.backend import ScrawlerBackend, TextBackendUnavailableError

    with pytest.raises(TextBackendUnavailableError, match="setup.sh"):
        ScrawlerBackend(scrawler_dir=tmp_path / "missing")


def test_render_style_text_engine_model_without_model_is_a_clean_error(text_style_ready, tmp_path, capsys,
                                                                       monkeypatch):
    from deepcursive.textmodel import engine as eng_mod
    from deepcursive.textmodel.backend import TextBackendUnavailableError

    def unavailable(**kw):
        raise TextBackendUnavailableError("connected-text model unavailable: no Scrawler checkout")

    monkeypatch.setattr(eng_mod, "ScrawlerBackend", unavailable)
    rc, _ = _render(tmp_path, "--style", "ana", "--text-engine", "model")
    err = capsys.readouterr().err
    assert rc == 2 and "error: connected-text model unavailable" in err and "Traceback" not in err


def test_render_style_auto_model_enables_mps_fallback_before_planning(text_style_ready, tmp_path, monkeypatch):
    from deepcursive.textmodel import backend as backend_mod

    calls: list[str] = []
    monkeypatch.setattr(backend_mod, "enable_mps_fallback_for_process", lambda device="auto": calls.append(device))
    real_plan = style_profile.plan_render

    def plan(*a, **kw):
        assert calls, "MPS fallback must be enabled before plan_render"
        return real_plan(*a, **kw)

    monkeypatch.setattr(style_profile, "plan_render", plan)
    rc, _ = _render(tmp_path, "--style", "ana")
    assert rc == 0 and calls


_REAL_TEXT_MODEL_MISSING = style_profile.text_model_missing


def test_text_model_missing_names_every_required_file(tmp_path, monkeypatch):
    sdir = tmp_path / "scr"
    monkeypatch.setenv("SCRAWLER_DIR", str(sdir))
    files = style_profile._TEXT_MODEL_WEIGHT_FILES
    assert len(files) == 7 and "scrawler/site_model.py" in files
    for rel in ("ckpt_dl/planner7/best.pt", "ckpt_ctc4/ctc_fp16.pt", "ckpt_stylecls/embed_fp16.pt"):
        assert rel in files
    for skipped in files:
        for rel in files:
            f = sdir / rel
            if rel == skipped:
                if f.exists():
                    f.unlink()
                continue
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_bytes(b"x")
        assert skipped in (style_profile.text_model_missing() or "")


def test_text_model_missing_is_exported():
    assert "text_model_missing" in style_profile.__all__


def _fake_scrawler_modules(monkeypatch, tmp_path, site_model_cls):
    import sys
    import types

    sdir = tmp_path / "scr"
    sdir.mkdir(exist_ok=True)
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setenv("SCRAWLER_DEVICE", "cpu")
    monkeypatch.setitem(sys.modules, "torch", types.ModuleType("torch"))
    monkeypatch.delitem(sys.modules, "scrawler.common", raising=False)
    site = types.ModuleType("scrawler.site_model")
    site.SiteModel = site_model_cls
    site.SiteDenoiser = object
    tm = types.ModuleType("scrawler.text_model")
    tm.Planner = object
    pkg = types.ModuleType("scrawler")
    pkg.__path__ = []
    monkeypatch.setitem(sys.modules, "scrawler", pkg)
    monkeypatch.setitem(sys.modules, "scrawler.site_model", site)
    monkeypatch.setitem(sys.modules, "scrawler.text_model", tm)
    return sdir


def test_scrawler_backend_turns_a_missing_weight_exit_into_the_named_error(tmp_path, monkeypatch):
    from deepcursive.textmodel.backend import ScrawlerBackend, TextBackendUnavailableError

    def site_model(kind):
        raise SystemExit("missing checkpoint ckpt_ctc4/ctc_fp16.pt")

    sdir = _fake_scrawler_modules(monkeypatch, tmp_path, site_model)
    with pytest.raises(TextBackendUnavailableError, match="weights missing"):
        ScrawlerBackend(scrawler_dir=sdir, device="cpu")


def test_scrawler_backend_turns_missing_pytorch_into_the_named_error(tmp_path, monkeypatch):
    import sys

    from deepcursive.textmodel.backend import ScrawlerBackend, TextBackendUnavailableError

    sdir = _fake_scrawler_modules(monkeypatch, tmp_path, object)
    monkeypatch.setitem(sys.modules, "torch", None)  # import torch -> ImportError
    with pytest.raises(TextBackendUnavailableError, match="setup.sh"):
        ScrawlerBackend(scrawler_dir=sdir, device="cpu")


def test_render_plain_text_engine_model_without_model_is_a_clean_error(text_style_ready, tmp_path, capsys,
                                                                       monkeypatch):
    from deepcursive.textmodel import engine as eng_mod
    from deepcursive.textmodel.backend import TextBackendUnavailableError

    def unavailable(**kw):
        raise TextBackendUnavailableError("connected-text model unavailable: no Scrawler checkout")

    monkeypatch.setattr(eng_mod, "ScrawlerBackend", unavailable)
    rc, _ = _render(tmp_path, "--text-engine", "model", "--text-style", "ana")
    err = capsys.readouterr().err
    assert rc == 2 and "error: connected-text model unavailable" in err and "Traceback" not in err


def test_render_style_explicit_model_enables_mps_fallback_before_planning(text_style_ready, tmp_path, monkeypatch):
    from deepcursive.textmodel import backend as backend_mod

    calls: list[str] = []
    monkeypatch.setattr(backend_mod, "enable_mps_fallback_for_process", lambda device="auto": calls.append(device))
    real_plan = style_profile.plan_render

    def plan(*a, **kw):
        assert calls
        return real_plan(*a, **kw)

    monkeypatch.setattr(style_profile, "plan_render", plan)
    rc, _ = _render(tmp_path, "--style", "ana", "--text-engine", "model")
    assert rc == 0 and calls


def test_render_style_glyphs_does_not_touch_the_mps_fallback(text_style_ready, tmp_path, monkeypatch):
    from deepcursive.textmodel import backend as backend_mod

    calls: list[str] = []
    monkeypatch.setattr(backend_mod, "enable_mps_fallback_for_process", lambda device="auto": calls.append(device))
    rc, _ = _render(tmp_path, "--style", "ana", "--text-engine", "glyphs")
    assert rc == 0 and not calls


def test_mcp_napisi_auto_enables_mps_fallback_before_planning(text_style_ready, tmp_path, monkeypatch):
    from deepcursive.textmodel import backend as backend_mod

    calls: list[str] = []
    monkeypatch.setattr(backend_mod, "enable_mps_fallback_for_process", lambda device="auto": calls.append(device))
    real_plan = style_profile.plan_render

    def plan(*a, **kw):
        assert calls, "MPS fallback must be enabled before plan_render"
        return real_plan(*a, **kw)

    monkeypatch.setattr(style_profile, "plan_render", plan)
    res = mcp_tools.napisi(DOC_MD, stil="ana", output_dir=tmp_path / "o", allowed_dirs=[tmp_path])
    assert res["tekst"] == "model" and calls


def test_mcp_napisi_text_model_with_empty_scrawler_dir_falls_back_without_crashing(text_style_ready, tmp_path,
                                                                                   monkeypatch):
    empty = tmp_path / "empty-scrawler"
    empty.mkdir()
    monkeypatch.setenv("SCRAWLER_DIR", str(empty))
    monkeypatch.setattr(style_profile, "text_model_missing", _REAL_TEXT_MODEL_MISSING)
    res = mcp_tools.napisi(DOC_MD, stil="ana", tekst="model", output_dir=tmp_path / "o", allowed_dirs=[tmp_path])
    assert res["tekst"] == "glyphs"
    assert any("unavailable" in w and "weights" in w for w in res["rezerve"])


def test_mcp_napisi_missing_model_note_is_listed_as_a_fallback(text_style_ready, tmp_path, monkeypatch):
    monkeypatch.setattr(style_profile, "text_model_missing", lambda: "the Scrawler checkout")
    res = mcp_tools.napisi(DOC_MD, stil="ana", output_dir=tmp_path / "o", allowed_dirs=[tmp_path])
    assert any("connected text unavailable" in r for r in res["rezerve"])
