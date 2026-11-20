"""Command line of the personal-style loop: template, extract, build-style,
styles and render --style."""

from __future__ import annotations

import json

import pytest
import rm_sim
from test_remarkable import make_pdf

from deepcursive import cli, styles
from deepcursive.template import SERIF, build_template, template_pdf, template_symbols, write_template


@pytest.fixture
def data_tmp(tmp_path, monkeypatch):
    monkeypatch.setenv("DEEPCURSIVE_DATA", str(tmp_path / "data"))
    return tmp_path / "data"


@pytest.fixture(scope="module")
def full():
    tpl = build_template()
    pdf = template_pdf(tpl)
    person = rm_sim.outline_bank(tpl.symbols, SERIF)
    filled = rm_sim.fill_template(tpl, person, seed=3, empty=0.04, skip_labels=("q",))
    return tpl, pdf, person, filled, rm_sim.export_pdf(tpl, pdf, filled)


@pytest.fixture(scope="module")
def small():
    tpl = build_template(template_symbols()[:20])
    return tpl, template_pdf(tpl), rm_sim.outline_bank(tpl.symbols, SERIF)


def test_cli_extract(tmp_path, capsys):
    pen = b"1.27 w 10 10 m 50 50 l S 150 10 m 151 10 l S q 0.3 w 0 5 m 200 5 l S Q"
    pdf = tmp_path / "notes.pdf"
    pdf.write_bytes(make_pdf([{"contents": [(pen, False)]}] * 2))
    out = tmp_path / "s.json"
    assert cli.main(["extract", str(pdf), "-o", str(out), "--words"]) == 0
    assert "2 pages, 4 strokes" in capsys.readouterr().err
    data = json.loads(out.read_text())
    assert data["pages"][0]["strokes"][0]["points"] == [[10.0, 90.0], [50.0, 50.0]]
    assert data["pages"][0]["words"] == [[0], [1]]
    assert cli.main(["extract", str(pdf), "--min-width", "0.1"]) == 0
    assert "6 strokes" in capsys.readouterr().err
    assert (tmp_path / "notes.strokes.json").is_file()
    assert cli.main(["extract", str(tmp_path / "missing.pdf")]) == 2
    bad = tmp_path / "bad.pdf"
    bad.write_bytes(b"not a pdf")
    assert cli.main(["extract", str(bad)]) == 1
    assert "not a PDF" in capsys.readouterr().err


def test_cli_template(tmp_path, capsys):
    out = tmp_path / "x" / "template.pdf"
    assert cli.main(["template", "-o", str(out)]) == 0
    assert out.is_file() and (tmp_path / "x" / "template.json").is_file()
    err = capsys.readouterr().err
    assert "14 pages" in err and "178 symbols + 2 optional rows" in err and "1440 cells" in err


def test_cli_build_style_render_and_styles(full, data_tmp, tmp_path, synthetic_bank, monkeypatch, capsys):
    tpl, _, _, filled, export = full
    (tmp_path / "filled.pdf").write_bytes(export)
    write_template(tmp_path / "template.pdf", tpl=tpl)
    args = ["build-style", str(tmp_path / "filled.pdf"), "--template", str(tmp_path / "template.json"),
            "--name", "matej"]
    assert cli.main(args) == 0
    err = capsys.readouterr().err
    assert f"{len(filled.cells)} filled" in err and "symbols without any ink" in err
    assert cli.main(args) == 1  # exists: needs --force
    assert "--force" in capsys.readouterr().err
    assert cli.main(args + ["--force"]) == 0
    capsys.readouterr()

    assert cli.main(["styles"]) == 0
    out = capsys.readouterr().out
    assert "matej" in out and "personal" in out

    monkeypatch.setattr(styles, "default_bank", lambda: synthetic_bank)
    md = tmp_path / "n.md"
    md.write_text("Entropija $H(X) = -\\sum p \\log p$ i čćšžđ, q.\n", encoding="utf-8")
    out_pdf = tmp_path / "n.pdf"
    assert cli.main(["render", str(md), "-o", str(out_pdf), "--style", "matej", "-v"]) == 0
    err = capsys.readouterr().err
    assert "from style 'matej'" in err and "from 'synthetic'" in err
    assert out_pdf.read_bytes().startswith(b"%PDF")
    assert cli.main(["render", str(md), "-o", str(out_pdf), "--style", "nobody"]) == 2
    assert "not found" in capsys.readouterr().err


def test_cli_wrong_template_version(small, tmp_path, capsys):
    tpl, pdf, person = small
    write_template(tmp_path / "t.pdf", tpl=tpl)
    data = json.loads((tmp_path / "t.json").read_text())
    data["version"] = 99
    (tmp_path / "t.json").write_text(json.dumps(data))
    export = rm_sim.export_pdf(tpl, pdf, rm_sim.fill_template(tpl, person))
    (tmp_path / "f.pdf").write_bytes(export)
    code = cli.main(["build-style", str(tmp_path / "f.pdf"), "--template", str(tmp_path / "t.json"),
                     "--name", "x"])
    assert code == 1
    assert "template version 99 is not supported" in capsys.readouterr().err



def test_cli_render_style_without_generic_bank(full, data_tmp, capsys):
    tpl, _, _, _, export = full
    styles.build_style(export, tpl, "solo")
    md = data_tmp / "x.md"
    md.write_text("a\n", encoding="utf-8")
    assert cli.main(["render", str(md), "--style", "solo"]) == 0
    assert "warning: generic bank unavailable" in capsys.readouterr().err


def test_cli_build_style_min_width(small, data_tmp, tmp_path, capsys):
    tpl, pdf, person = small
    filled = rm_sim.fill_template(tpl, person, seed=4)
    (tmp_path / "f.pdf").write_bytes(rm_sim.export_pdf(tpl, pdf, filled))
    write_template(tmp_path / "t.pdf", tpl=tpl)
    base = ["build-style", str(tmp_path / "f.pdf"), "--template", str(tmp_path / "t.json"), "--name", "w"]
    # A minimum above the pen width: no ink at all.
    assert cli.main(base + ["--min-width", "2"]) == 1
    assert "no handwriting found" in capsys.readouterr().err
    assert cli.main(base + ["--min-width", "1.0"]) == 0
