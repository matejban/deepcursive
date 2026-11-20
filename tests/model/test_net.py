"""InkTransformer: KV-cache decoding matches teacher forcing; grammar of sampled tokens."""

import numpy as np
import pytest
import torch

from deepcursive.model.inkcode import BOS, EOS, PAD, InkCodec
from deepcursive.model.net import InkTransformer, ModelConfig

CODEC = InkCodec()
KINDS = CODEC.token_kinds()  # 0 special, 1 step, 2 jump-x, 3 jump-y


def tiny_model(seed: int = 0, layers: int = 2) -> InkTransformer:
    torch.manual_seed(seed)
    config = ModelConfig(
        ink_vocab=CODEC.vocab_size, latex_vocab=40, d_model=32, n_heads=2, enc_layers=layers, dec_layers=layers
    )
    return InkTransformer(config, CODEC).eval()


def latex_batch() -> torch.Tensor:
    return torch.tensor([[2, 5, 7, 9, 11, 3], [2, 6, 8, 3, 0, 0]])


def valid_ink_sequence(rng: np.random.Generator, n_strokes: int = 3) -> list[int]:
    tokens = [BOS]
    for _ in range(n_strokes):
        tokens += [CODEC.jx_offset + int(rng.integers(CODEC.n_jump)), CODEC.jy_offset + int(rng.integers(CODEC.n_jump))]
        tokens += [CODEC.step_offset + int(t) for t in rng.integers(CODEC.n_step, size=int(rng.integers(0, 6)))]
    return tokens + [EOS]


def test_kv_cache_step_matches_teacher_forcing():
    model = tiny_model()
    rng = np.random.default_rng(0)
    rows = [valid_ink_sequence(rng), valid_ink_sequence(rng)]
    length = max(map(len, rows))
    ink = torch.zeros(2, length, dtype=torch.long)
    for i, row in enumerate(rows):
        ink[i, : len(row)] = torch.tensor(row)
    latex, source = latex_batch(), torch.tensor([0, 1])
    with torch.no_grad():
        full = model(latex, source, ink)  # (B, T-1, V)
        memory, cross_mask = model.encode(latex, source)
        cross_kvs = [layer.cross_attn.keys_values(memory) for layer in model.decoder]
        caches = [None] * len(model.decoder)
        pen = torch.zeros(2, 2)
        steps = []
        for index in range(length - 1):
            current = ink[:, index]
            pen = pen + model.delta_table[current]
            x = model._embed_ink(current[:, None], pen[:, None, :], first_index=index)
            for i, layer in enumerate(model.decoder):
                x, caches[i] = layer.step(x, caches[i], cross_kvs[i], cross_mask)
            steps.append(model.head(model.dec_norm(x))[:, 0])
    incremental = torch.stack(steps, dim=1)
    assert incremental.shape == full.shape
    torch.testing.assert_close(incremental, full, atol=1e-4, rtol=0)


def allowed_after(model: InkTransformer, previous: int) -> np.ndarray:
    mask = model._grammar_mask(torch.tensor([previous]))[0].numpy()
    return mask


def test_grammar_mask():
    model = tiny_model()
    step_tok, jx_tok, jy_tok = CODEC.step_offset + 5, CODEC.jx_offset + 7, CODEC.jy_offset + 9
    is_step, is_jx, is_jy = KINDS == 1, KINDS == 2, KINDS == 3
    for previous in (BOS, jx_tok, jy_tok, step_tok):
        mask = allowed_after(model, previous)
        assert not mask[PAD] and not mask[BOS]
        if previous == BOS:
            expected = is_jx
        elif previous == jx_tok:
            expected = is_jy
        else:
            expected = is_step | is_jx
            expected[EOS] = True
        np.testing.assert_array_equal(mask, expected, err_msg=f"after token {previous}")


def check_grammar(tokens: list[int]) -> None:
    assert tokens[0] == BOS
    assert PAD not in tokens and BOS not in tokens[1:]
    for previous, token in zip(tokens, tokens[1:]):
        if previous == BOS:
            assert KINDS[token] == 2
        elif KINDS[previous] == 2:
            assert KINDS[token] == 3
        else:
            assert previous != EOS, "nothing may follow EOS"
            assert KINDS[token] in (1, 2) or token == EOS


@pytest.mark.parametrize("temperature", [0.0, 0.7, 1.5])
def test_generate_obeys_grammar_and_decodes(temperature):
    model = tiny_model(seed=1)
    for seed in range(3):
        generator = torch.Generator().manual_seed(seed)
        rows = model.generate(latex_batch(), max_len=120, temperature=temperature, generator=generator)
        assert len(rows) == 2
        for row in rows:
            assert 2 <= len(row) <= 120
            check_grammar(row)
            strokes = CODEC.decode(row)
            assert len(strokes) >= 1
            assert all(s.ndim == 2 and s.shape[1] == 2 and len(s) >= 1 for s in strokes)


def test_greedy_generation_is_deterministic():
    model = tiny_model(seed=2)
    a = model.generate(latex_batch(), max_len=80, temperature=0)
    b = model.generate(latex_batch(), max_len=80, temperature=0)
    assert a == b
    # sampling with the same generator seed is reproducible too
    c = model.generate(latex_batch(), max_len=80, temperature=1.0, generator=torch.Generator().manual_seed(5))
    d = model.generate(latex_batch(), max_len=80, temperature=1.0, generator=torch.Generator().manual_seed(5))
    assert c == d
