"""Continuation experiment: prefix-forced sampling and style measures."""

import math

import numpy as np
import pytest
import torch

from deepcursive.eval.continuation import (
    generate_with_prefix,
    half_cut,
    prefix_tokens,
    scale_strokes,
    shear_slope,
    shear_strokes,
    size_units,
    slant_deg,
    spearman,
)
from deepcursive.model.inkcode import BOS, EOS, InkCodec
from deepcursive.model.net import InkTransformer, ModelConfig

CODEC = InkCodec()


def tiny_model(seed: int = 0) -> InkTransformer:
    torch.manual_seed(seed)
    config = ModelConfig(ink_vocab=CODEC.vocab_size, latex_vocab=40, d_model=32, n_heads=2, enc_layers=1, dec_layers=2)
    return InkTransformer(config, CODEC).eval()


def latex_batch() -> torch.Tensor:
    return torch.tensor([[2, 5, 7, 9, 11, 3], [2, 6, 8, 3, 0, 0]])


def synthetic_ink(n_letters: int = 6, height: float = 1.0) -> list[np.ndarray]:
    """Upright 'l'-like vertical strokes plus a short connector, in model units."""
    strokes = []
    for i in range(n_letters):
        x = 0.6 * i
        ys = np.linspace(0.0, height, 20)
        strokes.append(np.stack([np.full_like(ys, x), ys], axis=1))
        strokes.append(np.array([[x, height], [x + 0.25, height * 0.9]]))
    return strokes


def test_forced_prefix_is_reproduced_exactly():
    model = tiny_model()
    strokes = synthetic_ink(3)
    p0 = prefix_tokens(strokes[:3], CODEC)
    p1 = prefix_tokens(strokes[:1], CODEC)
    out = generate_with_prefix(model, latex_batch(), [p0, p1], max_len=60, generator=torch.Generator().manual_seed(0))
    assert out[0][: len(p0)] == p0
    assert out[1][: len(p1)] == p1
    assert all(len(row) <= 60 for row in out)
    for row, p in zip(out, (p0, p1)):
        assert EOS not in row[: len(p)]


def test_empty_prefix_equals_generate():
    model = tiny_model()
    latex = latex_batch()
    ref = model.generate(latex, max_len=80, temperature=0.7, top_p=0.95, generator=torch.Generator().manual_seed(3))
    got = generate_with_prefix(
        model, latex, [[BOS], [BOS]], max_len=80, temperature=0.7, top_p=0.95, generator=torch.Generator().manual_seed(3)
    )
    assert got == ref


def test_prefix_of_generated_sample_reproduces_it():
    """Forcing a model's own sample as prefix with the same RNG gives the same row."""
    model = tiny_model(1)
    latex = latex_batch()[:1]
    ref = model.generate(latex, max_len=80, generator=torch.Generator().manual_seed(5), temperature=0.7)[0]
    cut = len(ref) // 2
    got = generate_with_prefix(
        model, latex, [ref[:cut]], max_len=80, temperature=0.7, generator=torch.Generator().manual_seed(5)
    )[0]
    assert got == ref


def test_prefix_tokens_are_prefix_of_full_encoding():
    strokes = synthetic_ink(4)
    full = [int(t) for t in CODEC.encode(strokes)]
    p = prefix_tokens(strokes[:5], CODEC)
    assert full[: len(p)] == p
    assert full[len(p)] in range(CODEC.jx_offset, CODEC.jy_offset)


def test_half_cut_is_near_middle():
    strokes = synthetic_ink(6)  # 12 strokes of equal shape pairs
    tokens = [int(t) for t in CODEC.encode(strokes)]
    k = half_cut(tokens, CODEC)
    assert k == 6
    assert half_cut([int(t) for t in CODEC.encode(strokes[:1])], CODEC) == 0


@pytest.mark.parametrize("angle", [15.0, -15.0])
def test_slant_of_sheared_ink(angle):
    strokes = synthetic_ink()
    assert abs(slant_deg(strokes)) < 0.5
    sheared = shear_strokes(strokes, angle)
    assert slant_deg(sheared) == pytest.approx(angle, abs=0.5)
    # also after the codec round trip (96 directions, 3.75 deg apart)
    decoded = CODEC.decode(CODEC.encode(sheared))
    assert slant_deg(decoded) == pytest.approx(angle, abs=2.0)


def test_positive_shear_leans_right():
    stroke = shear_strokes([np.array([[0.0, 0.0], [0.0, 1.0]])], 15.0)[0]
    top, bottom = stroke[0], stroke[1]  # y down: top has the smaller y
    assert top[0] > bottom[0]


def test_size_ratio_of_scaled_ink():
    strokes = synthetic_ink(height=1.0)
    big, small = scale_strokes(strokes, 1.33), scale_strokes(strokes, 0.75)
    assert size_units(big) / size_units(small) == pytest.approx(1.33 / 0.75, rel=1e-6)
    assert np.allclose(big[0][0], 0.0)
    decoded = [CODEC.decode(CODEC.encode(s)) for s in (big, small)]
    assert size_units(decoded[0]) / size_units(decoded[1]) == pytest.approx(1.33 / 0.75, rel=0.05)


def test_stats_helpers():
    assert shear_slope([-15, 0, 15], [-15, 0, 15]) == pytest.approx(1.0)
    assert shear_slope([-15, 0, 15], [2, 2, 2]) == pytest.approx(0.0)
    rho, n = spearman([1, 2, 3, 4, math.nan], [10, 20, 30, 40, 1])
    assert n == 4 and rho == pytest.approx(1.0)
