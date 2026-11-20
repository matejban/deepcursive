import math

import numpy as np
import pytest

from deepcursive.model.inkcode import BOS, EOS, InkCodec, normalize, stroke_scale


def _circle(cx, cy, r, n=60):
    t = np.linspace(0, 2 * math.pi, n)
    return np.stack([cx + r * np.cos(t), cy + r * np.sin(t)], axis=1)


def _line(x0, y0, x1, y1, n=30):
    return np.stack([np.linspace(x0, x1, n), np.linspace(y0, y1, n)], axis=1)


def _distance_to_polyline(points, polyline):
    a, b = polyline[:-1], polyline[1:]
    ab = b - a
    denom = np.maximum((ab**2).sum(1), 1e-12)
    t = np.clip(((points[:, None, :] - a[None]) * ab[None]).sum(2) / denom[None], 0, 1)
    proj = a[None] + t[..., None] * ab[None]
    return np.linalg.norm(points[:, None, :] - proj, axis=2).min(1)


INK = [_circle(0.5, 0.0, 0.5), _line(1.5, -0.6, 1.5, 0.6), _line(2.0, 0.0, 9.0, 0.0), np.array([[9.5, 0.3]])]


@pytest.mark.parametrize("codec", [InkCodec(), InkCodec(levels=(1,)), InkCodec(step=0.08, n_dirs=72)])
def test_roundtrip_is_close(codec):
    tokens = codec.encode(INK)
    assert tokens[0] == BOS and tokens[-1] == EOS
    assert tokens.max() < codec.vocab_size
    decoded = codec.decode(tokens)
    assert len(decoded) == len(INK)
    for original, restored in zip(INK[:3], decoded[:3]):
        assert _distance_to_polyline(original, restored.astype(np.float64)).max() < 0.08
    assert len(decoded[3]) == 1  # the dot survives as a single point
    np.testing.assert_allclose(decoded[3][0], INK[3][0], atol=0.05)


def test_adaptive_steps_shorten_straight_lines():
    line = [_line(0, 0, 8, 0)]
    fixed = InkCodec(levels=(1,)).encode(line)
    adaptive = InkCodec(levels=(1, 2, 4)).encode(line)
    assert len(adaptive) < len(fixed) / 3


def test_errors_do_not_accumulate_over_long_inks():
    # 40 symbols in a row: the last one must land where it was written
    strokes = [_circle(1.2 * i + 0.5, 0.2 * math.sin(i), 0.4) for i in range(40)]
    codec = InkCodec()
    decoded = codec.decode(codec.encode(strokes))
    assert _distance_to_polyline(strokes[-1], decoded[-1].astype(np.float64)).max() < 0.08


def test_delta_table_matches_decode():
    codec = InkCodec()
    tokens = codec.encode(INK)
    positions = np.cumsum(codec.delta_table()[tokens], axis=0)
    decoded = codec.decode(tokens)
    np.testing.assert_allclose(positions[-2], decoded[-1][-1], atol=1e-4)  # before EOS
    kinds = codec.token_kinds()
    assert kinds[tokens[1]] == 2 and kinds[tokens[2]] == 3 and kinds[tokens[3]] == 1


def test_jump_grid_is_fine_near_zero_and_covers_long_jumps():
    values = InkCodec().jump_values
    assert np.all(np.diff(values) > 0)
    assert values[len(values) // 2] == 0.0
    assert values[-1] >= 60 and values[0] <= -60
    near = np.abs(values) <= 6.0
    assert np.diff(values[near]).max() <= 0.05 + 1e-9
    assert values[values > 0].min() == pytest.approx(0.05)
    far = values[values > 6.0]
    assert (np.diff(far) / far[:-1]).max() < 0.021


def test_decode_tolerates_malformed_sequences():
    codec = InkCodec()
    step = codec.step_offset + 5
    assert codec.decode([]) == []
    assert len(codec.decode([BOS, step, step, EOS])) == 1  # steps without a jump
    assert len(codec.decode([BOS, codec.jx_offset + 3])) == 1  # truncated jump
    tokens = codec.encode(INK)
    assert len(codec.decode(tokens[: len(tokens) // 2])) >= 1


def test_config_roundtrip():
    codec = InkCodec(step=0.08, levels=(1, 2))
    assert InkCodec.from_config(codec.to_config()) == codec


def test_normalize_unit_and_origin():
    strokes = [_circle(100, 50, 10), _circle(140, 50, 10), _line(90, 80, 150, 80)]
    normalized, unit = normalize(strokes)
    assert unit == pytest.approx(20, rel=0.05)  # the long bar is not a symbol
    np.testing.assert_allclose(normalized[0][0], [0.0, 0.0], atol=1e-12)  # origin = first point
    np.testing.assert_allclose(normalized[2][0], (np.array([90, 80]) - strokes[0][0]) / unit)
    assert normalize([]) == ([], 1.0)
    dots, unit = normalize([np.array([[0.0, 0.0]]), np.array([[5.0, 0.0]])])
    assert unit > 0 and len(dots) == 2


def test_first_jump_is_zero():
    codec = InkCodec()
    tokens = codec.encode(normalize([_circle(300, 200, 25), _line(250, 260, 400, 260)])[0])
    zero = int(np.flatnonzero(codec.jump_values == 0.0)[0])
    assert tokens[1] == codec.jx_offset + zero and tokens[2] == codec.jy_offset + zero


def test_stroke_scale_ignores_dots_and_bars():
    symbols = [_circle(30 * i, 0, 10) for i in range(4)]  # four symbols of size 20
    dots = [np.array([[30.0 * i, 40.0], [30.5 * i, 40.5]]) for i in range(10)]
    bars = [_line(0, 60, 200, 60), _line(0, 70, 150, 71)]
    assert stroke_scale(symbols) == pytest.approx(20, rel=0.02)
    # the plain median would follow the dots down to ~0.5 and the bars up
    assert stroke_scale(symbols + dots) == pytest.approx(20, rel=0.02)
    assert stroke_scale(symbols + bars) == pytest.approx(20, rel=0.02)
    assert stroke_scale(symbols + dots + bars) == pytest.approx(20, rel=0.02)
    # tall thin strokes (1, l) are symbols, not bars
    assert stroke_scale(symbols + [_line(0, 0, 0, 20)] * 3) == pytest.approx(20, rel=0.02)


def test_stroke_scale_falls_back_when_the_filter_leaves_nothing():
    only_bars = [_line(0, 0, 100, 0), _line(0, 10, 120, 10.5)]
    assert stroke_scale(only_bars) == pytest.approx(110, rel=0.02)  # plain median
    assert stroke_scale([np.array([[1.0, 1.0]])]) == 0.0
    normalized, unit = normalize([np.array([[1.0, 1.0]])])  # a single dot
    assert unit == 1.0 and np.allclose(normalized[0], 0.0)


# ---- documented defects (review 2026-11-20, findings 2 and 6) -----------------------
# Fixing these changes the codec output, so data/prepared/v2 and the checkpoints
# trained on it would no longer match. They are kept as strict xfails until a
# deliberate re-preparation; a fix makes them pass and turns them into failures.
FINDING_2 = (
    "review finding 2: the fallback in normalize keeps a dot-sized unit when the largest stroke is "
    "itself a dot, and stroke_scale drops the bar of \\div as a 'long bar' against a dot-sized median; "
    "the fix changes the codec output (needs a new prepared set)"
)
FINDING_6 = (
    "review finding 6: on coarse jump bins (spacing ~1 unit near 50) the quantized jump can overshoot "
    "a short stroke, whose first step then points backwards; the fix changes the codec output"
)


@pytest.mark.xfail(strict=True, reason=FINDING_2)
def test_vdots_made_of_noise_dots_keeps_a_sane_scale():
    # \vdots as a stylus writes it: three dots of 0-1 px, 130 px apart
    dots = [np.array([[100, 100], [100, 100.0]]), np.array([[100, 160], [100, 161.0]]), np.array([[100, 230], [100, 230.0]])]
    strokes, _ = normalize(dots)
    extent = np.ptp(np.concatenate(strokes), axis=0)
    assert extent.max() <= 10  # today: 130 units, beyond the linear jump range


@pytest.mark.xfail(strict=True, reason=FINDING_2)
def test_div_keeps_its_bar_in_the_scale_estimate():
    div = [np.array([[40, 0], [42, 2.0]]), np.array([[0, 30], [70, 32.0]]), np.array([[40, 60], [43, 62.0]])]
    strokes, unit = normalize(div)
    assert unit >= 20  # today: 2.5 (a dot), so \div becomes ~28 units and 88 tokens
    assert len(InkCodec().encode(strokes)) <= 40


@pytest.mark.xfail(strict=True, reason=FINDING_6)
def test_short_stroke_after_a_coarse_jump_keeps_its_direction():
    codec = InkCodec()
    stroke = np.array([[50.44, 0.0], [50.84, 0.0]])  # 0.4 units to the right, ~50 units from the pen
    (decoded,) = codec.decode(codec.encode([stroke]))
    assert decoded[-1, 0] > decoded[0, 0]  # today: 50.93 -> 50.53, written right to left
