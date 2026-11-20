"""Tests on the real MathWriting data (skipped without the dataset)."""

import subprocess
import sys
from pathlib import Path

import pytest

from deepcursive import mathwriting
from deepcursive.engines.mathtext import MathtextEngine
from deepcursive.render import parse, render_document
from deepcursive.symbols import default_bank

pytestmark = pytest.mark.data
ROOT = Path(__file__).resolve().parents[1]


def test_generic_bank_has_text_and_math_symbols():
    bank = default_bank()
    for label in list("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789") + [
        "(", ")", "+", "-", "=", ",", ".", r"\sum", r"\alpha", r"\int", r"\le",
    ]:
        assert label in bank, label


def test_examples_need_no_outline_fallback():
    for name in ("primjer.md", "primjer.tex"):
        path = ROOT / "examples" / name
        kind = "markdown" if name.endswith(".md") else "latex"
        result = render_document(parse(path.read_text(encoding="utf-8"), kind))
        kinds = result.coverage.by_kind()
        assert not kinds.get("outline") and not kinds.get("missing"), result.coverage.summary()
        assert result.unsupported == []


def test_mathtext_supports_most_valid_labels():
    paths = mathwriting.list_split("valid")[:500]
    engine = MathtextEngine(bank=None)
    labels = [mathwriting.label_of(mathwriting.read_inkml(p)) for p in paths]
    share = sum(engine.supports(label) for label in labels) / len(labels)
    assert share > 0.97


def test_cli_subprocess(tmp_path):
    out = tmp_path / "primjer.pdf"
    proc = subprocess.run(
        [sys.executable, "-m", "deepcursive.cli", "render", str(ROOT / "examples" / "primjer.md"), "-o", str(out)],
        capture_output=True, text=True, cwd=ROOT, env={**__import__("os").environ, "PYTHONPATH": str(ROOT / "src")},
    )
    assert proc.returncode == 0, proc.stderr
    assert out.read_bytes().startswith(b"%PDF")
