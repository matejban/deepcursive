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


def test_cli_template_missing_from_and_build_style_merge(small, data_tmp, tmp_path, capsys):
    from deepcursive.mined_style import prune_style, write_review
    from deepcursive.symbols import Symbol, SymbolBank
    from deepcursive.template import load_template

    # Build a small existing style pack where 'a' has 6 variants, 'b' has 2 (< 4), and others are missing.
    _, _, person = small
    base_syms = {
        "a": [Symbol("a", person.variants("a")[0].strokes, 0.8, 0.8, 0.0, source=f"m-a-{k}", source_size=10.0)
              for k in range(6)],
        "b": [Symbol("b", person.variants("b")[0].strokes, 0.8, 0.8, 0.0, source=f"m-b-{k}", source_size=10.0)
              for k in range(2)],
    }
    pack_dir = data_tmp / "styles" / "mine"
    pack_dir.mkdir(parents=True)
    SymbolBank(base_syms, name="mine").save(pack_dir / "bank.npz")
    (pack_dir / "meta.json").write_text(json.dumps({
        "version": 2, "kind": "personal", "name": "mine", "symbols": 2, "variants": 8,
    }), encoding="utf-8")
    (pack_dir / "variants.json").write_text(json.dumps([
        {"label": "a", "number": k + 1, "source": f"m-a-{k}", "flags": []} for k in range(6)
    ] + [
        {"label": "b", "number": k + 1, "source": f"m-b-{k}", "flags": ["only 2 variants"]} for k in range(2)
    ]), encoding="utf-8")

    # 1. Generate a 1-page missing-symbols template for 'mine'.
    out_pdf = tmp_path / "extra.pdf"
    assert cli.main(["template", "--missing-from", "mine", "-o", str(out_pdf)]) == 0
    tpl = load_template(tmp_path / "extra.json")
    assert tpl.num_pages == 1
    tpl_labels = [s.label for s in tpl.symbols]
    assert "a" not in tpl_labels  # already has 6 >= 4 variants
    assert len(tpl_labels) == tpl.geometry.rows_per_page

    # 2. --pages 0 includes all missing symbols (including 'b' which has 2 < 4).
    all_pdf = tmp_path / "all_missing.pdf"
    assert cli.main(["template", "--missing-from", "mine", "--pages", "0", "-o", str(all_pdf)]) == 0
    tpl_all = load_template(tmp_path / "all_missing.json")
    all_labels = {s.label for s in tpl_all.symbols}
    assert "a" not in all_labels and "b" in all_labels

    # Unknown style fails cleanly.
    assert cli.main(["template", "--missing-from", "nope", "-o", str(tmp_path / "x.pdf")]) != 0

    # 3. Fill the 1-page template (make sure 'b' is on a custom 1-page template too) and merge into 'mine'.
    extra_pdf_bytes = template_pdf(tpl)
    extra_person = rm_sim.outline_bank(tpl.symbols, SERIF)
    filled = rm_sim.fill_template(tpl, extra_person, seed=9, empty=0.0)
    filled_path = tmp_path / "filled_extra.pdf"
    filled_path.write_bytes(rm_sim.export_pdf(tpl, extra_pdf_bytes, filled))

    # --merge on a nonexistent style fails; --merge + --force fails.
    assert cli.main(["build-style", str(filled_path), "--template", str(tmp_path / "extra.json"),
                     "--name", "nope", "--merge"]) == 1
    assert cli.main(["build-style", str(filled_path), "--template", str(tmp_path / "extra.json"),
                     "--name", "mine", "--merge", "--force"]) != 0

    assert cli.main(["build-style", str(filled_path), "--template", str(tmp_path / "extra.json"),
                     "--name", "mine", "--merge"]) == 0
    merged = styles.load_pack("mine")
    assert len(merged.variants("a")) == 6  # existing variants untouched
    assert len(merged.variants("b")) == 2
    for lab in tpl_labels:
        assert len(merged.variants(lab)) == tpl.geometry.cells_per_row
        assert all(":" not in v.source for v in merged.variants(lab))  # no fake habit prefix

    # Review sheets and style-prune still work seamlessly after merging.
    review_dir = tmp_path / "review"
    assert write_review("mine", review_dir).is_file()
    rej = tmp_path / "rej.txt"
    rej.write_text(f"{tpl_labels[0]}:1\n", encoding="utf-8")
    res = prune_style("mine", rej)
    assert res["removed"] == 1
    assert len(styles.load_pack("mine").variants(tpl_labels[0])) == tpl.geometry.cells_per_row - 1


def test_cli_generic_styles_and_preview(data_tmp, tmp_path, synthetic_bank, monkeypatch, capsys):
    from deepcursive import render as render_mod

    monkeypatch.setattr(styles, "default_bank", lambda: synthetic_bank)
    monkeypatch.setattr(render_mod, "default_bank", lambda: synthetic_bank)
    preview_dir = tmp_path / "previews"
    assert cli.main(["styles", "--preview", str(preview_dir)]) == 0
    captured = capsys.readouterr()
    for name in styles.GENERIC_STYLES:
        assert name in captured.out
        png = preview_dir / f"{name}.png"
        assert png.is_file() and png.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    assert (preview_dir / "generic.png").is_file()
    assert "wrote 6 preview image(s)" in captured.err

    md = tmp_path / "note.md"
    md.write_text("Tekst i formula $x + y = z$.\n", encoding="utf-8")
    pdf_gen = tmp_path / "gen.pdf"
    pdf_g1 = tmp_path / "g1.pdf"
    assert cli.main(["render", str(md), "-o", str(pdf_gen), "--style", "generic", "--seed", "2"]) == 0
    assert cli.main(["render", str(md), "-o", str(pdf_g1), "--style", "generic-1", "--seed", "2"]) == 0
    assert pdf_gen.read_bytes().startswith(b"%PDF")
    assert pdf_g1.read_bytes().startswith(b"%PDF")
    assert pdf_gen.read_bytes() != pdf_g1.read_bytes()
