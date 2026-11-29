"""Regression tests for the second-model review of feat/new-writer (findings 1-13)."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest

from deepcursive import cli, mcp_config, mcp_tools, style_profile
from deepcursive.bench import run_benchmark
from deepcursive.eval.judges import FakeJudge
from deepcursive.styles import StyleError, add_style_lines
from deepcursive.symbols import Symbol, SymbolBank, style_dir

from tests.test_style_profile import (  # noqa: F401  (fixtures are used by name)
    DOC_MD,
    FakeGlyphSource,
    _make_style,
    _write_sample_inkml,
    data_tmp,
    fake_default_bank_cli,
    make_lines,
    no_scrawler,
    scrawler_ready,
)


# 1 -- style names are never paths ------------------------------------------------------


@pytest.mark.parametrize("bad", ["../evil", "/abs/path", "a/b", "..", ".hidden", ""])
def test_profile_paths_refuse_non_style_names(data_tmp, bad):
    with pytest.raises(style_profile.ProfileError):
        style_profile.profile_path(bad)
    with pytest.raises(style_profile.ProfileError):
        style_profile.load_profile(bad)
    with pytest.raises(style_profile.ProfileError):
        style_profile.save_profile(bad, {"version": 1})
    assert style_profile.has_profile(bad) is False


def test_render_style_outside_styles_dir_is_refused_and_writes_nothing(data_tmp, tmp_path, capsys):
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "profile.json").write_text(json.dumps({"version": 1, "name": "x"}), encoding="utf-8")
    before = (outside / "profile.json").read_bytes()
    src = tmp_path / "doc.md"
    src.write_text(DOC_MD, encoding="utf-8")
    rc = cli.main(["render", str(src), "-o", str(tmp_path / "o.pdf"), "--style", str(outside)])
    assert rc == 2 and "not a style name" in capsys.readouterr().err
    assert (outside / "profile.json").read_bytes() == before
    assert sorted(p.name for p in outside.iterdir()) == ["profile.json"]


# 10 -- profile version -------------------------------------------------------------------


@pytest.mark.parametrize("version", [True, False, 0, -1, "1", None, 99])
def test_profile_version_must_be_a_positive_int_not_newer(data_tmp, version):
    sdir = style_dir("v")
    sdir.mkdir(parents=True)
    (sdir / "profile.json").write_text(json.dumps({"version": version}), encoding="utf-8")
    with pytest.raises(style_profile.ProfileError):
        style_profile.load_profile("v")


# 2 -- existing styles are protected --------------------------------------------------------


def _existing_text_style(name: str, synthetic_bank) -> Path:
    sdir = style_dir(name)
    sdir.mkdir(parents=True)
    SymbolBank({"a": synthetic_bank.variants("a")}, name=name).save(sdir / "bank.npz")
    (sdir / "text_style.json").write_text("{}", encoding="utf-8")
    return sdir


def test_style_add_refuses_existing_style_without_lines_and_keeps_it(data_tmp, tmp_path, synthetic_bank, capsys):
    sdir = _existing_text_style("old", synthetic_bank)
    ink = _write_sample_inkml(tmp_path / "n.inkml")
    rc = cli.main(["style", "add", str(ink), "--name", "old"])
    assert rc != 0 and "already exists" in capsys.readouterr().err
    assert sorted(p.name for p in sdir.iterdir()) == ["bank.npz", "text_style.json"]
    with pytest.raises(StyleError):
        add_style_lines([ink], "old")


def test_style_add_does_not_write_profile_when_text_style_build_fails(data_tmp, tmp_path, monkeypatch, capsys):
    ink = _write_sample_inkml(tmp_path / "n.inkml")
    monkeypatch.setattr(cli_style_module(), "_build_text_style", lambda args, rep: 1)
    assert cli.main(["style", "add", str(ink), "--name", "fresh"]) == 1
    assert not (style_dir("fresh") / "profile.json").exists()


def cli_style_module():
    from deepcursive import cli_style

    return cli_style


def test_mcp_dodaj_stil_refuses_existing_style_with_bank(data_tmp, tmp_path, synthetic_bank, no_scrawler):
    sdir = _existing_text_style("old", synthetic_bank)
    ws = tmp_path / "ws"
    ws.mkdir()
    ink = _write_sample_inkml(ws / "n.inkml")
    with pytest.raises(StyleError):
        mcp_tools.dodaj_stil(datoteka=ink, ime="old", allowed_dirs=[ws])
    with pytest.raises(StyleError):
        mcp_tools.dodaj_stil(ime="old", uzorak_potezi=[[[0, 0], [1, 1]]])
    assert sorted(p.name for p in sdir.iterdir()) == ["bank.npz", "text_style.json"]


# 3 -- reviewed flag only counts for the reviewed bank -----------------------------------


def _own_bank_style(synthetic_bank):
    sdir = _make_style("ana", make_lines())
    SymbolBank({lb: synthetic_bank.variants(lb) for lb in ("a", "b")}, name="ana").save(sdir / "bank.npz")
    style_profile.build_profile("ana")
    style_profile.set_symbols_reviewed("ana", True)
    return sdir


def test_changed_bank_is_not_used_until_reviewed_again(data_tmp, no_scrawler, synthetic_bank):
    sdir = _own_bank_style(synthetic_bank)
    profile = style_profile.load_profile("ana")
    plan = style_profile.plan_render("ana", profile, glyph_source="bank", bank=synthetic_bank)
    assert style_profile.SOURCE_OWN in plan.sources
    SymbolBank({lb: synthetic_bank.variants(lb) for lb in ("a", "b", "c")}, name="ana").save(sdir / "bank.npz")
    profile = style_profile.load_profile("ana")  # still says reviewed
    assert profile["own_symbols"]["reviewed"] is True
    plan = style_profile.plan_render("ana", profile, glyph_source="bank", bank=synthetic_bank)
    assert style_profile.SOURCE_OWN not in plan.sources
    assert any("not reviewed" in n for n in plan.notes)


def test_style_show_refreshes_the_reviewed_flag(data_tmp, no_scrawler, synthetic_bank, capsys):
    sdir = _own_bank_style(synthetic_bank)
    SymbolBank({"a": synthetic_bank.variants("a")}, name="ana").save(sdir / "bank.npz")
    assert cli.main(["style", "show", "ana"]) == 0
    assert "NOT reviewed" in capsys.readouterr().out
    assert style_profile.load_profile("ana")["own_symbols"]["reviewed"] is False


# 4 -- profile writes and background jobs ---------------------------------------------------


def test_save_profile_uses_unique_temp_files_and_leaves_none(data_tmp):
    style_profile.save_profile("t", {"version": 1})
    style_profile.save_profile("t", {"version": 1, "x": 2})
    assert sorted(p.name for p in style_dir("t").iterdir() if p.name != ".profile.lock") == ["profile.json"]


def test_prepare_glyphs_does_not_overwrite_changes_made_meanwhile(data_tmp, synthetic_bank, scrawler_ready):
    sdir = _make_style("ana", make_lines())
    SymbolBank({"a": synthetic_bank.variants("a")}, name="ana").save(sdir / "bank.npz")
    style_profile.build_profile("ana")
    real_prefetch = FakeGlyphSource.prefetch

    def slow_prefetch(self, labels):
        style_profile.set_symbols_reviewed("ana", True)  # the user reviews while Scrawler works
        real_prefetch(self, labels)

    FakeGlyphSource.prefetch = slow_prefetch
    try:
        style_profile.prepare_glyphs("ana")
    finally:
        FakeGlyphSource.prefetch = real_prefetch
    prof = style_profile.load_profile("ana")
    assert prof["own_symbols"]["reviewed"] is True
    assert prof["scrawler_glyphs"]["status"] in ("ready", "partial")


def _wait_job(name):
    import time

    for _ in range(200):
        with mcp_tools._STYLE_JOBS_LOCK:
            if mcp_tools._STYLE_JOBS[name]["status"] != "generating":
                return dict(mcp_tools._STYLE_JOBS[name])
        time.sleep(0.02)
    raise AssertionError("background job did not finish")


def test_background_job_partial_after_runtime_failure_is_not_ready(data_tmp, monkeypatch, no_scrawler):
    _make_style("bg", make_lines())
    style_profile.build_profile("bg")
    monkeypatch.setattr(style_profile, "prepare_glyphs",
                        lambda *a, **k: {"status": "partial", "symbols": 3, "reason": "CUDA exploded"})
    mcp_tools._STYLE_JOBS.pop("bg", None)
    mcp_tools._start_background_glyph_job("bg")
    job = _wait_job("bg")
    assert job["status"] == "partial" and job["greska"] == "CUDA exploded"
    monkeypatch.setattr(style_profile, "prepare_glyphs", lambda *a, **k: {"status": "partial", "symbols": 3})
    mcp_tools._STYLE_JOBS.pop("bg", None)
    mcp_tools._start_background_glyph_job("bg")
    assert _wait_job("bg")["status"] == "ready"


def test_napisi_during_background_job_does_not_prepare_again(data_tmp, tmp_path, scrawler_ready,
                                                              fake_default_bank_cli, monkeypatch):
    _make_style("ana", make_lines())
    style_profile.build_profile("ana")
    calls = []
    monkeypatch.setattr(style_profile, "prepare_glyphs", lambda *a, **k: calls.append(1) or {})
    with mcp_tools._STYLE_JOBS_LOCK:
        mcp_tools._STYLE_JOBS["ana"] = {"status": "generating", "generirano": 0}
    try:
        res = mcp_tools.napisi(DOC_MD, stil="ana", output_dir=tmp_path / "o", allowed_dirs=[tmp_path])
    finally:
        with mcp_tools._STYLE_JOBS_LOCK:
            mcp_tools._STYLE_JOBS.pop("ana", None)
    assert calls == []
    assert res["putanja"].endswith(".pdf")


def test_dodaj_stil_without_glyph_reference_starts_no_job(data_tmp, tmp_path, scrawler_ready,
                                                           fake_default_bank_cli, monkeypatch):
    started = []
    monkeypatch.setattr(mcp_tools, "_start_background_glyph_job", lambda *a, **k: started.append(1) or {})
    res = mcp_tools.dodaj_stil(ime="short", uzorak_potezi=[[[0, 0], [5, 5], [9, 0]]], pripremi_znakove=True)
    assert started == [] and "referenc" in res["sazetak"]


def test_napisi_refreshes_glyph_count_in_profile(data_tmp, tmp_path, scrawler_ready, fake_default_bank_cli):
    _make_style("ana", make_lines())
    style_profile.build_profile("ana")
    mcp_tools.napisi(DOC_MD, stil="ana", output_dir=tmp_path / "o", allowed_dirs=[tmp_path])
    assert style_profile.load_profile("ana")["scrawler_glyphs"].get("status") in ("ready", "partial")


# 5 -- slant ------------------------------------------------------------------------------


def test_slant_is_not_reduced_by_glyph_lean_and_formulas_get_no_extra_shear(data_tmp, scrawler_ready,
                                                                           synthetic_bank):
    _make_style("ana", make_lines(slant=12.0))
    profile = style_profile.build_profile("ana")
    plan = style_profile.plan_render("ana", profile, bank=synthetic_bank)
    assert plan.options.slant == pytest.approx(profile["render"]["slant"], abs=0.051)
    assert plan.options.inline_slant == 0.0
    ext = style_profile.plan_render("ana", profile, scrawler_ref="/some/ref.npy", bank=synthetic_bank)
    assert ext.options.slant == pytest.approx(profile["render"]["slant"], abs=0.051)


def test_without_scrawler_formulas_keep_the_default_inline_shear(data_tmp, no_scrawler, synthetic_bank):
    _make_style("ana", make_lines(slant=12.0))
    profile = style_profile.build_profile("ana")
    plan = style_profile.plan_render("ana", profile, glyph_source="bank", bank=synthetic_bank)
    assert plan.options.inline_slant == 0.5


# 6 -- scrawler_ref files are always sandboxed ----------------------------------------------


def test_scrawler_ref_npy_without_slash_is_checked_against_allowed_dirs(tmp_path, monkeypatch):
    ws = tmp_path / "ws"
    ws.mkdir()
    other = tmp_path / "other"
    other.mkdir()
    np.save(other / "secret.npy", np.zeros((4, 3), dtype=np.float32))
    monkeypatch.chdir(other)
    with pytest.raises(ValueError, match="outside allowed"):
        mcp_tools._validate_scrawler_ref("secret.npy", [ws.resolve()])
    assert mcp_tools._validate_scrawler_ref("ana", [ws.resolve()]) == "ana"


# 7 -- float32 in memory equals the stored bank --------------------------------------------


def test_scrawler_cache_symbols_match_what_the_bank_stores(tmp_path):
    from deepcursive.scrawler_glyphs import _as_stored

    sym = Symbol("a", (np.array([[0.1234567891, 0.2], [0.3, 0.4]], dtype=np.float64),),
                 0.7654321098, 1.0, 0.1234567891, "s", 123.456789012)
    path = tmp_path / "bank.npz"
    SymbolBank({"a": [_as_stored(sym)]}).save(path)
    mem, disk = _as_stored(sym), SymbolBank.load(path).variants("a")[0]
    assert (mem.width, mem.height, mem.slant, mem.source_size) == (disk.width, disk.height, disk.slant,
                                                                   disk.source_size)
    assert mem.strokes[0].dtype == disk.strokes[0].dtype
    assert np.array_equal(mem.strokes[0], disk.strokes[0])


# 8 -- failed status shows its reason -------------------------------------------------------


def test_failed_glyph_status_shows_the_reason(data_tmp, scrawler_ready):
    _make_style("ana", make_lines())
    profile = style_profile.build_profile("ana")
    profile["scrawler_glyphs"] = {"status": "failed", "reason": "CUDA exploded"}
    text = "\n".join(style_profile.describe(profile, scrawler_capability_ready()))
    assert "CUDA exploded" in text


def scrawler_capability_ready():
    from tests.test_style_profile import _cap

    return _cap(True)


def test_mcp_failed_glyph_status_shows_the_reason(data_tmp, scrawler_ready, monkeypatch):
    _make_style("ana", make_lines())
    style_profile.build_profile("ana")
    monkeypatch.setattr(style_profile, "refresh_glyph_status",
                        lambda name, profile=None, **k: {"status": "failed", "reason": "CUDA exploded"})
    res = mcp_tools._profile_glyph_status("ana", None, scrawler_capability_ready())
    assert "CUDA exploded" in res["poruka"] and res["status"] == "error"


# 9 -- bench respects no_reference ------------------------------------------------------------


def test_bench_style_without_glyph_reference_is_an_error(data_tmp, tmp_path, synthetic_bank):
    _make_style("ana", make_lines())
    profile = style_profile.build_profile("ana")
    profile["glyph_reference"] = {"reason": "no prose line"}
    style_profile.save_profile("ana", profile)
    (style_dir("ana") / style_profile.GLYPH_REF_FILE).unlink(missing_ok=True)
    with pytest.raises(FileNotFoundError, match="no reference line"):
        run_benchmark(system="style:ana+scrawler", parts="symbols", out_dir=tmp_path / "b",
                      judge=FakeJudge("x"), bank=synthetic_bank, limit=1, seeds=[0])


# 11 -- single-line samples carry no unit -----------------------------------------------------


def test_single_line_sample_has_unknown_unit_and_no_forced_font_size(data_tmp, no_scrawler, fake_default_bank_cli):
    res = mcp_tools.dodaj_stil(ime="smp", uzorak_potezi=[[[float(i), float(i % 5)] for i in range(80)]])
    assert res["profil"]["traits"]["unit"] == "unknown"
    assert "font_size" not in res["profil"]["render"]


def test_scattered_angles_give_no_slant():
    from types import SimpleNamespace

    rng = np.random.default_rng(0)
    lines = []
    for i in range(6):
        walk = np.cumsum(rng.normal(0, 5, size=(400, 2)), axis=0)
        walk -= walk.min(axis=0)
        lines.append(SimpleNamespace(strokes=[walk], bbox=(0.0, 100.0 * i, float(walk[:, 0].max()),
                                                           100.0 * i + float(walk[:, 1].max())),
                                     unit="pt", source="s", page=1))
    traits = style_profile.measure_traits(lines)
    assert traits["samples"]["slant_segments"] >= 20 and traits["slant_deg"] is None


# 13 -- config symlink, .gitignore -------------------------------------------------------------


def test_write_merged_config_keeps_symlink(tmp_path):
    real = tmp_path / "real" / "mcp.json"
    real.parent.mkdir()
    real.write_text(json.dumps({"mcpServers": {"other": {"command": "x"}}}), encoding="utf-8")
    link = tmp_path / "link.json"
    link.symlink_to(real)
    mcp_config.write_merged_config(link, {"command": "deepcursive-mcp"})
    assert link.is_symlink() and os.path.realpath(link) == str(real.resolve())
    servers = json.loads(real.read_text(encoding="utf-8"))["mcpServers"]
    assert "other" in servers and len(servers) == 2


def test_mcp_json_is_gitignored():
    from deepcursive.paths import REPO_ROOT

    lines = (REPO_ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
    assert ".mcp.json" in [ln.strip() for ln in lines]
