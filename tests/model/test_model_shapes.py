"""Vocabulary layout and parameter counts: catch accidental format/architecture changes."""

import numpy as np

from deepcursive.model.inkcode import N_SPECIAL, InkCodec
from deepcursive.model.net import InkTransformer, preset


def test_ink_vocabulary_breakdown():
    codec = InkCodec()
    assert N_SPECIAL == 3
    assert codec.n_dirs == 96 and codec.levels == (1, 2, 4, 8) and codec.step == 0.05
    assert codec.n_step == 96 * 4 == 384
    # one jump axis: zero, 120 linear bins of 0.05 up to 6, 117 geometric (x1.02) up to >= 60, both signs
    assert codec.n_jump == 1 + 2 * (120 + 117) == 475
    values = codec.jump_values
    np.testing.assert_allclose(values[237 : 237 + 121], 0.05 * np.arange(121), atol=1e-9)
    assert values[-2] < 60 <= values[-1]
    assert codec.step_offset == 3
    assert codec.jx_offset == 3 + 384
    assert codec.jy_offset == 3 + 384 + 475
    assert codec.vocab_size == 3 + 384 + 2 * 475 == 1337
    kinds = codec.token_kinds()
    assert [(kinds == k).sum() for k in range(4)] == [3, 384, 475, 475]


def test_preset_parameter_counts():
    codec = InkCodec()
    counts = {name: InkTransformer(preset(name, codec.vocab_size, 300), codec).num_parameters() for name in ("s", "m")}
    assert counts == {"s": 9_468_672, "m": 27_198_720}
