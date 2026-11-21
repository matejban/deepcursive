"""CLI tests for ``deepcursive style add`` and ``deepcursive styles``."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from deepcursive import cli
from deepcursive.lines import read_lines_jsonl
from deepcursive.paths import data_dir
from deepcursive.styles import list_styles

DATA_DIR = Path(__file__).resolve().parent / "data"


@pytest.fixture
def data_tmp(tmp_path, monkeypatch):
    monkeypatch.setenv("DEEPCURSIVE_DATA", str(tmp_path / "data"))
    return tmp_path / "data"


@pytest.mark.parametrize(
    "fixture_name,expected_fmt",
    [
        ("sample_remarkable.pdf", "pdf"),
        ("sample_w3c.inkml", "inkml"),
        ("sample_notes.xopp", "xopp"),
        ("sample_page.rm", "rm"),
        ("sample_notebook.rmdoc", "rmdoc"),
    ],
)
def test_cli_style_add_all_formats(fixture_name, expected_fmt, data_tmp, capsys):
    if expected_fmt in ("rm", "rmdoc"):
        pytest.importorskip("rmscene")

    path = DATA_DIR / fixture_name
    name = f"s_{expected_fmt}"
    rc = cli.main(["style", "add", str(path), "--name", name])
    assert rc == 0
    err = capsys.readouterr().err
    assert f"style '{name}'" in err
    assert expected_fmt in err
    assert "page" in err and "line" in err and "stroke" in err

    lines_file = data_tmp / "styles" / name / "lines.jsonl"
    assert lines_file.is_file()
    lines = read_lines_jsonl(lines_file)
    assert len(lines) >= 1
    assert all(ln.source == fixture_name and ln.format == expected_fmt for ln in lines)

    # `deepcursive styles` displays the added line style.
    assert cli.main(["styles"]) == 0
    out = capsys.readouterr().out
    assert name in out and "lines" in out


def test_cli_style_add_pages_force_append_and_directory(data_tmp, tmp_path, capsys):
    xopp = DATA_DIR / "sample_notes.xopp"

    # --pages 1 imports only page 1
    assert cli.main(["style", "add", str(xopp), "--name", "ana", "--pages", "1"]) == 0
    capsys.readouterr()
    lines1 = read_lines_jsonl(data_tmp / "styles" / "ana" / "lines.jsonl")
    assert all(ln.page == 1 for ln in lines1)

    # Re-adding without --force or --append fails cleanly.
    assert cli.main(["style", "add", str(xopp), "--name", "ana"]) == 1
    assert "--force" in capsys.readouterr().err

    # --append adds page 2 to the existing style.
    assert cli.main(["style", "add", str(xopp), "--name", "ana", "--pages", "2", "--append"]) == 0
    err = capsys.readouterr().err
    assert "total stored:" in err
    lines_both = read_lines_jsonl(data_tmp / "styles" / "ana" / "lines.jsonl")
    assert {ln.page for ln in lines_both} == {1, 2}

    # --force replaces with page 2 only.
    assert cli.main(["style", "add", str(xopp), "--name", "ana", "--pages", "2", "--force"]) == 0
    capsys.readouterr()
    lines2 = read_lines_jsonl(data_tmp / "styles" / "ana" / "lines.jsonl")
    assert {ln.page for ln in lines2} == {2}

    # --force and --append together is rejected with code 2.
    assert cli.main(["style", "add", str(xopp), "--name", "ana", "--force", "--append"]) == 2
    capsys.readouterr()

    # Directory input: put two InkML files in one folder.
    folder = tmp_path / "writer_a"
    folder.mkdir()
    raw = (DATA_DIR / "sample_w3c.inkml").read_bytes()
    (folder / "f1.inkml").write_bytes(raw)
    (folder / "f2.inkml").write_bytes(raw)
    assert cli.main(["style", "add", str(folder), "--name", "writer_a"]) == 0
    capsys.readouterr()
    wlines = read_lines_jsonl(data_tmp / "styles" / "writer_a" / "lines.jsonl")
    assert {ln.source for ln in wlines} == {"f1.inkml", "f2.inkml"}
    # Finding 3: every line ID includes the source and is unique across multiple files and --append.
    assert len({ln.id for ln in wlines}) == len(wlines)
    assert all(ln.id.startswith(("f1:", "f2:")) for ln in wlines)

    # Appending the same file again must still produce unique IDs in lines.jsonl.
    assert cli.main(["style", "add", str(folder / "f1.inkml"), "--name", "writer_a", "--append"]) == 0
    capsys.readouterr()
    wlines_appended = read_lines_jsonl(data_tmp / "styles" / "writer_a" / "lines.jsonl")
    assert len(wlines_appended) == len(wlines) + 1
    assert len({ln.id for ln in wlines_appended}) == len(wlines_appended)

    # Unified CLI flags --transcriptions and --max-refs work and attach text to lines.jsonl.
    tr_file = tmp_path / "tr.json"
    tr_file.write_text(json.dumps({"lines": {"f1:p01-001": "a + b"}}), encoding="utf-8")
    assert (
        cli.main(
            [
                "style",
                "add",
                str(folder / "f1.inkml"),
                "--name",
                "writer_tr",
                "--transcriptions",
                str(tr_file),
                "--max-refs",
                "3",
            ]
        )
        == 0
    )
    capsys.readouterr()
    tr_lines = read_lines_jsonl(data_tmp / "styles" / "writer_tr" / "lines.jsonl")
    assert tr_lines[0].id == "f1:p01-001"
    assert tr_lines[0].text == "a + b"


def test_cli_style_add_preserves_existing_symbol_bank(data_tmp, capsys):
    # Simulate an existing personal style with bank.npz + meta.json.
    sdir = data_tmp / "styles" / "combo"
    sdir.mkdir(parents=True)
    (sdir / "bank.npz").write_bytes(b"placeholder")
    (sdir / "meta.json").write_text(
        json.dumps({"version": 2, "kind": "personal", "name": "combo", "symbols": 55, "variants": 682}),
        encoding="utf-8",
    )

    assert cli.main(["style", "add", str(DATA_DIR / "sample_remarkable.pdf"), "--name", "combo"]) == 0
    capsys.readouterr()
    assert (sdir / "bank.npz").read_bytes() == b"placeholder"
    meta = json.loads((sdir / "meta.json").read_text(encoding="utf-8"))
    assert meta["symbols"] == 55 and meta["variants"] == 682 and meta["lines"] >= 1

    infos = {s.name: s for s in list_styles()}
    assert infos["combo"].symbols == 55 and infos["combo"].lines >= 1

    assert cli.main(["styles"]) == 0
    out = capsys.readouterr().out
    assert "combo" in out and "55 symbols" in out and "lines" in out


def test_cli_style_add_textmodel_extension_point(data_tmp, tmp_path, monkeypatch, capsys):
    """Extension point calls deepcursive.textmodel.add_style_from_lines with exact flags."""
    import types

    calls: list[dict] = []

    def fake_add_style_from_lines(lines, name, *, max_refs=5, overwrite=False, append=False):
        calls.append(
            {
                "ids": [ln.id for ln in lines],
                "texts": [ln.text for ln in lines],
                "name": name,
                "max_refs": max_refs,
                "overwrite": overwrite,
                "append": append,
            }
        )
        return f"text style '{name}': {len(lines)} lines"

    fake_mod = types.ModuleType("deepcursive.textmodel")
    fake_mod.add_style_from_lines = fake_add_style_from_lines
    monkeypatch.setitem(sys.modules, "deepcursive.textmodel", fake_mod)

    xopp = DATA_DIR / "sample_notes.xopp"
    tr = tmp_path / "tr.json"
    tr.write_text(json.dumps({"lines": {"sample_notes:p01-001": "hello"}}), encoding="utf-8")

    assert (
        cli.main(
            [
                "style",
                "add",
                str(xopp),
                "--name",
                "ext_test",
                "--pages",
                "1",
                "--transcriptions",
                str(tr),
                "--max-refs",
                "3",
            ]
        )
        == 0
    )
    capsys.readouterr()
    assert len(calls) == 1
    assert calls[0]["name"] == "ext_test"
    assert calls[0]["max_refs"] == 3
    assert calls[0]["overwrite"] is False
    assert calls[0]["append"] is False
    assert calls[0]["ids"][0] == "sample_notes:p01-001"
    assert calls[0]["texts"][0] == "hello"

    # --append must pass append=True, overwrite=False so textmodel merges with existing lines.jsonl.
    assert cli.main(["style", "add", str(xopp), "--name", "ext_test", "--pages", "2", "--append"]) == 0
    capsys.readouterr()
    assert len(calls) == 2
    assert calls[1]["overwrite"] is False
    assert calls[1]["append"] is True
    assert calls[1]["max_refs"] == 5

    # --force must pass overwrite=True, append=False.
    assert cli.main(["style", "add", str(xopp), "--name", "ext_test", "--pages", "1", "--force"]) == 0
    capsys.readouterr()
    assert len(calls) == 3
    assert calls[2]["overwrite"] is True
    assert calls[2]["append"] is False


def test_cli_style_add_errors(data_tmp, tmp_path, monkeypatch, capsys):
    # Missing input file -> exit code 2
    assert cli.main(["style", "add", str(tmp_path / "nope.pdf"), "--name", "x"]) == 2
    capsys.readouterr()

    # Reserved / invalid style name -> exit code 1
    assert cli.main(["style", "add", str(DATA_DIR / "sample_w3c.inkml"), "--name", "generic"]) == 1
    assert "reserved" in capsys.readouterr().err

    # Missing rmscene for .rm -> exit code 1 with install hint
    monkeypatch.setitem(sys.modules, "rmscene", None)
    monkeypatch.setitem(sys.modules, "rmscene.scene_items", None)
    monkeypatch.setitem(sys.modules, "rmscene.crdt_sequence", None)
    assert cli.main(["style", "add", str(DATA_DIR / "sample_page.rm"), "--name", "rmfail"]) == 1
    assert "deepcursive[remarkable]" in capsys.readouterr().err


def test_cli_style_add_crohme_writer_when_available(tmp_path, monkeypatch, capsys):
    crohme_root = data_dir() / "crohme" / "TC11_CROHME23" / "INKML" / "train" / "CROHME2023_train"
    if not crohme_root.is_dir():
        pytest.skip("CROHME dataset not available under $DEEPCURSIVE_DATA/crohme")

    # Collect up to 10 expressions from one writer (J025 if present, else first writer found).
    writer_files: list[Path] = []
    for p in sorted(crohme_root.glob("*.inkml")):
        if b">J025<" in p.read_bytes():
            writer_files.append(p)
            if len(writer_files) >= 10:
                break
    if not writer_files:
        writer_files = sorted(crohme_root.glob("*.inkml"))[:5]

    monkeypatch.setenv("DEEPCURSIVE_DATA", str(tmp_path / "outdata"))
    rc = cli.main(["style", "add", *[str(p) for p in writer_files], "--name", "crohme-j025"])
    assert rc == 0
    err = capsys.readouterr().err
    assert "crohme-j025" in err and "inkml" in err
    lines = read_lines_jsonl(tmp_path / "outdata" / "styles" / "crohme-j025" / "lines.jsonl")
    assert len(lines) >= len(writer_files)
