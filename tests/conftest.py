"""Shared fixtures.

Unit tests never need the MathWriting dataset: ``synthetic_bank`` is a tiny
symbol bank whose "handwriting" is the outline of the DejaVu font glyph, with
two slightly different variants per label.
"""

from __future__ import annotations

import numpy as np
import pytest

from deepcursive import mathwriting
from deepcursive.glyphs import TEXT_FONT, glyph_outline
from deepcursive.ink import Ink
from deepcursive.symbols import SymbolBank

_ASCII = (
    "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
    "!()*+,-./:;<=>?[]|"
)
_TEX = {
    r"\alpha": "α", r"\beta": "β", r"\sigma": "σ", r"\pi": "π", r"\sum": "∑",
    r"\int": "∫", r"\le": "≤", r"\ge": "≥", r"\rightarrow": "→", r"\infty": "∞",
    r"\{": "{", r"\}": "}", r"\mathbb{R}": "ℝ", r"\cdot": "·", r"\times": "×",
}


def _ink_for(char: str, variant: int) -> Ink:
    contours = glyph_outline(TEXT_FONT, ord(char))
    strokes = []
    for c in contours:
        pts = np.asarray(c, dtype=np.float32) * 100.0
        pts[:, 1] *= -1.0  # font y up -> ink y down
        pts[:, 0] += variant * 0.04 * pts[:, 1]  # second variant leans a bit
        strokes.append(pts)
    return Ink(strokes=strokes)


def make_synthetic_bank() -> SymbolBank:
    inks: dict[str, list[Ink]] = {}
    for ch in _ASCII:
        inks[ch] = [_ink_for(ch, v) for v in (0, 1)]
    for label, ch in _TEX.items():
        inks[label] = [_ink_for(ch, v) for v in (0, 1)]
    return SymbolBank.from_inks(inks, name="synthetic")


@pytest.fixture(scope="session")
def synthetic_bank() -> SymbolBank:
    return make_synthetic_bank()


def pytest_collection_modifyitems(config, items):
    if mathwriting.is_available():
        return
    skip = pytest.mark.skip(reason="MathWriting dataset not available (set DEEPCURSIVE_DATA)")
    for item in items:
        if "data" in item.keywords:
            item.add_marker(skip)
