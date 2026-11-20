"""Vocabulary layout and parameter counts: catch accidental format/architecture changes."""

from deepcursive.model.inkcode import N_SPECIAL, InkCodec
from deepcursive.model.net import InkTransformer, preset


def test_ink_vocabulary_breakdown():
    codec = InkCodec()
    assert N_SPECIAL == 3
    assert codec.n_dirs == 96 and len(codec.levels) == 3
    assert codec.n_step == 288
    assert codec.n_jump == 325
    assert codec.step_offset == 3
    assert codec.jx_offset == 3 + 288
    assert codec.jy_offset == 3 + 288 + 325
    assert codec.vocab_size == 3 + 288 + 2 * 325 == 941
    kinds = codec.token_kinds()
    assert [(kinds == k).sum() for k in range(4)] == [3, 288, 325, 325]


def test_preset_parameter_counts():
    codec = InkCodec()
    counts = {name: InkTransformer(preset(name, codec.vocab_size, 300), codec).num_parameters() for name in ("s", "m")}
    assert counts == {"s": 9_367_296, "m": 27_046_656}
