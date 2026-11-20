import sys

import pytest

from deepcursive import cli, render
from deepcursive.engines.mathtext import MathtextEngine
from deepcursive.engines.registry import get_engine
from deepcursive.render import parse, render_document

MD = """# Naslov

Entropija $H(X) = -\\sum_{x} p(x) \\log_2 p(x)$ i čćšžđ ČĆŠŽĐ.

$$C = B \\log_2\\left(1 + \\frac{S}{N}\\right)$$

- jedan
- dva
"""


@pytest.fixture
def fake_default_bank(monkeypatch, synthetic_bank):
    monkeypatch.setattr(render, "default_bank", lambda: synthetic_bank)
    return synthetic_bank


def test_same_seed_gives_identical_pdf(synthetic_bank):
    doc = parse(MD, "markdown")
    a = render_document(doc, seed=7, bank=synthetic_bank).pdf
    b = render_document(doc, seed=7, bank=synthetic_bank).pdf
    c = render_document(doc, seed=8, bank=synthetic_bank).pdf
    assert a == b
    assert a != c


def test_render_result_reports_coverage(synthetic_bank):
    result = render_document(parse(MD, "markdown"), bank=synthetic_bank)
    assert len(result.pages) == 1
    kinds = result.coverage.by_kind()
    assert ord("č") in kinds["composed"]
    assert result.unsupported == []


def test_model_engine_falls_back_to_mathtext(monkeypatch, capsys, synthetic_bank):
    # Simulate a missing optional module: importing it raises ImportError.
    monkeypatch.setitem(sys.modules, "deepcursive.engines.model", None)
    engine = get_engine("model", bank=synthetic_bank)
    assert isinstance(engine, MathtextEngine)
    err = capsys.readouterr().err
    assert err.count("\n") == 1 and "warning" in err and "mathtext" in err
    with pytest.raises(ValueError):
        get_engine("nonsense")


def test_cli_end_to_end(tmp_path, fake_default_bank, monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "deepcursive.engines.model", None)
    src = tmp_path / "notes.md"
    src.write_text(MD, encoding="utf-8")
    out = tmp_path / "out" / "notes.pdf"
    assert cli.main(["render", str(src), "-o", str(out), "--seed", "3", "--engine", "model", "-v"]) == 0
    data = out.read_bytes()
    assert data.startswith(b"%PDF")
    err = capsys.readouterr().err
    assert "glyph coverage" in err and "wrote" in err and "warning" in err
    out2 = tmp_path / "again.pdf"
    assert cli.render_main([str(src), "-o", str(out2), "--seed", "3"]) == 0
    assert out2.read_bytes() == data  # model fell back to mathtext: same result


def test_cli_latex_and_grid(tmp_path, fake_default_bank):
    src = tmp_path / "notes.tex"
    src.write_text(r"\section{A} Tekst $x^2$. \[ \frac{a}{b} \]", encoding="utf-8")
    out = tmp_path / "notes.pdf"
    assert cli.render_main([str(src), "-o", str(out), "--grid"]) == 0
    assert out.read_bytes().startswith(b"%PDF")


def test_cli_rejects_unknown_extension(tmp_path, capsys):
    src = tmp_path / "notes.txt"
    src.write_text("x")
    assert cli.render_main([str(src)]) == 2
    assert "unknown input type" in capsys.readouterr().err


def test_model_fallback_to_mathtext_tries_each_formula_once(monkeypatch, synthetic_bank):
    monkeypatch.setitem(sys.modules, "deepcursive.engines.model", None)
    bad = r"\begin{tabular}a\end{tabular}"
    calls = []
    real = MathtextEngine.render

    def counting(self, latex, rng, **kw):
        calls.append(latex)
        return real(self, latex, rng, **kw)

    monkeypatch.setattr(MathtextEngine, "render", counting)
    result = render_document(parse(f"Tekst ${bad}$ i $x$.", "markdown"), engine="model", bank=synthetic_bank)
    assert result.unsupported == [bad]
    assert result.engine_fallbacks == []
    assert calls.count(bad) == 1


def test_cli_rejects_negative_seed(tmp_path, capsys):
    src = tmp_path / "notes.md"
    src.write_text("x", encoding="utf-8")
    with pytest.raises(SystemExit) as exc:
        cli.render_main([str(src), "--seed", "-1"])
    assert exc.value.code == 2
    assert "seed" in capsys.readouterr().err


def test_strict_fails_when_content_is_unknown_or_raw(tmp_path, fake_default_bank, capsys):
    src = tmp_path / "notes.tex"
    src.write_text(r"Tekst \nepoznato{x} i $\begin{tikzcd} a \end{tikzcd}$.", encoding="utf-8")
    out = tmp_path / "notes.pdf"
    assert cli.render_main([str(src), "-o", str(out), "-v"]) == 0  # without --strict: a warning only
    err = capsys.readouterr().err
    assert "not laid out as intended: 2" in err and "page 1: unknown" in err and "page 1: raw" in err
    assert cli.render_main([str(src), "-o", str(out), "--strict"]) == 3
    assert "strict: 2 problem(s)" in capsys.readouterr().err


def test_strict_passes_for_a_clean_document_with_a_figure(tmp_path, fake_default_bank):
    src = tmp_path / "notes.tex"
    src.write_text(r"\section{A} Tekst $x^2$.\begin{figure}\includegraphics{a.png}\caption{B}\end{figure}",
                   encoding="utf-8")
    out = tmp_path / "notes.pdf"
    assert cli.render_main([str(src), "-o", str(out), "--strict"]) == 0


def test_issues_carry_the_page_they_are_on(synthetic_bank):
    src = "\n\n".join(["riječ " * 60] * 12) + "\n\n\\nepoznato{x}"
    result = render_document(parse(src, "latex"), bank=synthetic_bank)
    assert len(result.pages) >= 2
    assert [(i.kind, i.page) for i in result.issues] == [("unknown", len(result.pages))]
