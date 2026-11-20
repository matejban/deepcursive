"""Shared fixtures: a tiny fake MathWriting tree and its prepared (tokenized) form."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from deepcursive.model.data import prepare_all

TINY_PRESET = (32, 2, 1, 1)  # d_model, n_heads, enc_layers, dec_layers

# split -> list of (sample id, normalized label, kind of ink)
FAKE_SPLITS = {
    "train": [(f"tr{i:02d}", label, "short") for i, label in enumerate(
        ["x^{2}", "a+b", "\\frac{1}{2}", "y=x", "\\alpha", "e^{x}", "x_{1}", "a-b", "2x", "\\sqrt{x}"]
    )]
    + [("tr_long", "x+y", "long")],
    "symbols": [("sy00", "x", "short"), ("sy01", "\\alpha", "short"), ("sy02", "+", "short")],
    "synthetic": [(f"sn{i:02d}", label, "short") for i, label in enumerate(
        ["\\beta", "x+1", "a^{2}", "\\pi", "z", "b-1", "c", "1+2", "y^{3}", "\\beta^{2}"]
    )],
    "valid": [("va00", "\\gamma+x", "short"), ("va01", "x^{2}", "short"), ("va02", "a+b", "short"), ("va03", "y", "short")],
    "test": [("te00", "\\delta", "short"), ("te01", "a", "short"), ("te_long", "b", "long")],
}
MAX_INK_TOKENS = 400  # the "long" inks exceed this, the short ones do not


def fake_strokes(kind: str, rng: np.random.Generator) -> list[np.ndarray]:
    if kind == "long":  # 300 small zigzag strokes: far more than MAX_INK_TOKENS tokens
        t = np.linspace(0, 4 * math.pi, 40)
        zigzag = np.stack([t * 2, 8 * np.sin(t)], axis=1)
        return [zigzag + [30 * (k % 30), 30 * (k // 30)] for k in range(300)]
    strokes = []
    for k in range(int(rng.integers(1, 4))):
        n = int(rng.integers(4, 12))
        pts = np.cumsum(rng.normal(0, 6, size=(n, 2)), axis=0) + [100 + 40 * k, 100]
        strokes.append(pts)
    return strokes


def inkml(label: str, strokes: list[np.ndarray]) -> str:
    traces = "\n".join(
        f'<trace id="{i}">' + ",".join(f"{x:.2f} {y:.2f} {j}" for j, (x, y) in enumerate(s)) + "</trace>"
        for i, s in enumerate(strokes)
    )
    label = label.replace("&", "&amp;").replace("<", "&lt;")
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n<ink xmlns="http://www.w3.org/2003/InkML">\n'
        f'<annotation type="label">{label}</annotation>\n'
        f'<annotation type="normalizedLabel">{label}</annotation>\n{traces}\n</ink>\n'
    )


def write_fake_mathwriting(root: Path, seed: int = 0) -> Path:
    rng = np.random.default_rng(seed)
    for split, rows in FAKE_SPLITS.items():
        (root / split).mkdir(parents=True, exist_ok=True)
        for sample_id, label, kind in rows:
            (root / split / f"{sample_id}.inkml").write_text(inkml(label, fake_strokes(kind, rng)), encoding="utf-8")
    return root


@pytest.fixture(scope="session")
def fake_mathwriting(tmp_path_factory) -> Path:
    return write_fake_mathwriting(tmp_path_factory.mktemp("mathwriting"))


@pytest.fixture(scope="session")
def prepared_dir(fake_mathwriting, tmp_path_factory) -> Path:
    out = tmp_path_factory.mktemp("prepared")
    prepare_all(out, root=fake_mathwriting, max_ink_tokens=MAX_INK_TOKENS)
    return out
