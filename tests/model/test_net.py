"""InkTransformer: KV-cache decoding matches teacher forcing; grammar of sampled tokens."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from deepcursive.model.inkcode import BOS, EOS, PAD, InkCodec
from deepcursive.model.net import InkTransformer, ModelConfig

CODEC = InkCodec()
KINDS = CODEC.token_kinds()  # 0 special, 1 step, 2 jump-x, 3 jump-y


def tiny_model(seed: int = 0, layers: int = 2, **overrides) -> InkTransformer:
    torch.manual_seed(seed)
    config = ModelConfig(
        ink_vocab=CODEC.vocab_size, latex_vocab=40, d_model=32, n_heads=2, enc_layers=layers, dec_layers=layers, **overrides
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
            x = model._embed_ink(current[:, None], pen[:, None, :], source)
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


# ---- architecture details ------------------------------------------------------
def test_generation_runs_past_the_longest_training_position():
    model = tiny_model(seed=3, max_ink_len=16)  # RoPE: nothing is sized by max_ink_len
    with torch.no_grad():
        model.head.bias[EOS] = -1e4  # never stop: force 60 positions
    rows = model.generate(latex_batch(), max_len=60, temperature=1.0, generator=torch.Generator().manual_seed(0))
    assert [len(r) for r in rows] == [60, 60]
    for row in rows:
        check_grammar(row)


def test_rope_attention_depends_on_relative_position_only():
    from deepcursive.model.net import apply_rope, rope_tables

    torch.manual_seed(0)
    q, k = torch.randn(1, 1, 1, 16), torch.randn(1, 1, 1, 16)

    def score(i, j):
        qi = apply_rope(q, rope_tables(torch.tensor([i]), 16, 10000.0))
        kj = apply_rope(k, rope_tables(torch.tensor([j]), 16, 10000.0))
        return float((qi * kj).sum())

    assert score(3, 1) == pytest.approx(score(1203, 1201), abs=1e-3)
    assert score(3, 1) != pytest.approx(score(3, 2), abs=1e-3)


def test_padding_rows_are_zero_after_init():
    model = tiny_model()
    assert torch.count_nonzero(model.latex_emb.weight[0]) == 0
    assert torch.count_nonzero(model.ink_emb.weight[PAD]) == 0
    assert torch.count_nonzero(model.ink_emb.weight[BOS]) > 0


def test_decoder_input_is_unscaled_token_plus_pen_plus_source():
    model = tiny_model()
    tokens = torch.tensor([[BOS, CODEC.jx_offset + 3, CODEC.jy_offset + 4]])
    pen = model.delta_table[tokens].cumsum(dim=1)
    source = torch.tensor([1])
    expected = model.ink_emb(tokens) + model.pen_proj(model.pen_features(pen)) + model.ink_source_emb(source)[:, None]
    torch.testing.assert_close(model._embed_ink(tokens, pen, source), expected)
    # the source reaches the decoder directly, not only through the encoder
    assert not torch.allclose(model._embed_ink(tokens, pen, torch.tensor([0])), expected)


def test_head_is_untied_with_bias_and_pen_projection_is_an_mlp():
    model = tiny_model()
    assert model.head.weight.data_ptr() != model.ink_emb.weight.data_ptr()
    assert model.head.bias is not None and model.head.bias.shape == (CODEC.vocab_size,)
    linears = [m for m in model.pen_proj if isinstance(m, torch.nn.Linear)]
    assert len(linears) == 2 and linears[0].in_features == 4 * model.config.pos_octaves + 2
    wavelengths = (2 * np.pi / model.pos_freqs).numpy()
    np.testing.assert_allclose(wavelengths[0], 0.5)
    assert wavelengths[-1] >= 100
    assert not hasattr(model, "ink_pos")


# ---- neighbour label smoothing ---------------------------------------------------
def test_neighbor_table():
    from deepcursive.model.net import neighbor_table

    table = neighbor_table(CODEC)
    s0 = CODEC.step_offset
    n = CODEC.n_dirs
    assert table[s0 + 5].tolist() == [s0 + 4, s0 + 6]
    assert table[s0].tolist() == [s0 + n - 1, s0 + 1]  # circular
    assert table[s0 + n].tolist() == [s0 + 2 * n - 1, s0 + n + 1]  # same step length
    jx, jy = CODEC.jx_offset, CODEC.jy_offset
    assert table[jx + 10].tolist() == [jx + 9, jx + 11]
    assert table[jx].tolist() == [jx, jx + 1]  # end of the grid: no neighbour on one side
    assert table[jy - 1].tolist() == [jy - 2, jy - 1]  # last jump-x does not leak into jump-y
    assert table[jy].tolist() == [jy, jy + 1]
    for special in (PAD, BOS, EOS):
        assert table[special].tolist() == [special, special]


def test_smoothed_nll():
    from deepcursive.model.net import smoothed_nll

    model = tiny_model()
    torch.manual_seed(0)
    logits = torch.randn(1, 4, CODEC.vocab_size)
    s0, jx = CODEC.step_offset, CODEC.jx_offset
    targets = torch.tensor([[s0 + 5, jx + 10, EOS, jx]])
    logp = torch.log_softmax(logits, -1)[0]
    plain = torch.nn.functional.cross_entropy(logits[0], targets[0], reduction="none")
    torch.testing.assert_close(smoothed_nll(logits, targets, model.neighbors, 0.0)[0], plain)
    got = smoothed_nll(logits, targets, model.neighbors, 0.1)[0]
    expected = torch.stack(
        [
            -(0.9 * logp[0, s0 + 5] + 0.05 * logp[0, s0 + 4] + 0.05 * logp[0, s0 + 6]),
            -(0.9 * logp[1, jx + 10] + 0.05 * logp[1, jx + 9] + 0.05 * logp[1, jx + 11]),
            -logp[2, EOS],  # special tokens are never smoothed
            -(0.95 * logp[3, jx] + 0.05 * logp[3, jx + 1]),  # grid end: missing side stays on the target
        ]
    )
    torch.testing.assert_close(got, expected)


def ink_batch(seed: int = 0) -> torch.Tensor:
    rng = np.random.default_rng(seed)
    rows = [valid_ink_sequence(rng, 4), valid_ink_sequence(rng, 2)]
    ink = torch.zeros(2, max(map(len, rows)), dtype=torch.long)
    for i, row in enumerate(rows):
        ink[i, : len(row)] = torch.tensor(row)
    return ink


def test_loss_with_smoothing_ignores_padding_and_defaults_to_cross_entropy():
    model = tiny_model()
    latex, source, ink = latex_batch(), torch.tensor([0, 1]), ink_batch()
    with torch.no_grad():
        logits = model(latex, source, ink)
        plain = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]), ink[:, 1:].reshape(-1), ignore_index=PAD)
        torch.testing.assert_close(model.loss(latex, source, ink), plain)
        torch.testing.assert_close(model.loss(latex, source, ink, smoothing=0.0), plain)
        smoothed = model.loss(latex, source, ink, smoothing=0.1)
        assert not torch.isclose(smoothed, plain)


# ---- input noise ---------------------------------------------------------------
def test_input_noise_off_is_exactly_the_plain_loss_and_draws_no_randomness():
    model = tiny_model()
    latex, source, ink = latex_batch(), torch.tensor([0, 1]), ink_batch()
    state = torch.get_rng_state()
    with torch.no_grad():
        a = model.loss(latex, source, ink)
        b = model.loss(latex, source, ink, input_noise=0.0)
    assert torch.equal(a, b)
    assert torch.equal(torch.get_rng_state(), state)
    assert model.noisy_inputs(ink, 0.0) is ink


def test_input_noise_changes_step_inputs_only_and_keeps_targets():
    model = tiny_model()
    ink = ink_batch(seed=3)
    inputs = ink[:, :-1]
    noisy = model.noisy_inputs(inputs, 1.0)
    is_step = torch.from_numpy(KINDS)[inputs] == 1
    assert torch.equal(noisy[~is_step], inputs[~is_step])  # jumps, specials, padding untouched
    assert bool((noisy[is_step] != inputs[is_step]).all())
    neighbors = model.neighbors[inputs[is_step]]
    assert bool(((noisy[is_step][:, None] == neighbors).any(-1)).all())  # same step length, adjacent direction
    partial = model.noisy_inputs(inputs, 0.3)
    changed = (partial != inputs).float()[is_step].mean()
    assert 0.0 < float(changed) < 1.0

    # the loss feeds the noisy inputs but scores the clean targets
    latex, source = latex_batch(), torch.tensor([0, 1])
    torch.manual_seed(11)
    with torch.no_grad():
        noisy_loss = model.loss(latex, source, ink, input_noise=0.5)
    torch.manual_seed(11)
    expected_inputs = model.noisy_inputs(ink[:, :-1], 0.5)
    with torch.no_grad():
        logits = model(latex, source, ink, inputs=expected_inputs)
        expected = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]), ink[:, 1:].reshape(-1), ignore_index=PAD)
    torch.testing.assert_close(noisy_loss, expected)
    assert not torch.equal(expected_inputs, ink[:, :-1])


# ---- causality, padding and edge cases ---------------------------------------------
def padded(rows: list[list[int]], width: int | None = None) -> torch.Tensor:
    width = width or max(map(len, rows))
    out = torch.zeros(len(rows), width, dtype=torch.long)
    for i, row in enumerate(rows):
        out[i, : len(row)] = torch.tensor(row)
    return out


@pytest.mark.parametrize("cut", [1, 3, 6, 10])
def test_future_ink_tokens_never_change_earlier_logits(cut):
    """Output i sees inputs 0..i only, including the pen position (a cumulative
    sum of the input deltas): changing tokens from ``cut`` on must not move
    any logit before ``cut``."""
    model = tiny_model(seed=4)
    rng = np.random.default_rng(cut)
    rows = [valid_ink_sequence(rng, 4), valid_ink_sequence(rng, 4)]
    ink = padded(rows)
    assert ink.shape[1] > cut + 1
    mutated = ink.clone()
    future = mutated[:, cut:]
    real = future != PAD
    # other tokens of the same kind keep the sequence grammatical and move the pen
    shifted = torch.where(torch.from_numpy(KINDS)[future] == 1, CODEC.step_offset + (future - CODEC.step_offset + 7) % CODEC.n_step, future)
    shifted = torch.where(torch.from_numpy(KINDS)[future] >= 2, future + 1 - 2 * (future % 2), shifted)
    mutated[:, cut:] = torch.where(real, shifted, future)
    assert not torch.equal(mutated, ink)
    latex, source = latex_batch(), torch.tensor([0, 1])
    with torch.no_grad():
        a, b = model(latex, source, ink), model(latex, source, mutated)
    torch.testing.assert_close(a[:, :cut], b[:, :cut], atol=0, rtol=0)
    assert not torch.allclose(a[:, cut], b[:, cut])  # the first changed input does matter


def test_padding_does_not_change_real_logits_loss_or_greedy_samples():
    model = tiny_model(seed=5)
    rng = np.random.default_rng(1)
    rows = [valid_ink_sequence(rng, 2), valid_ink_sequence(rng, 3)]
    latex, source = latex_batch(), torch.tensor([0, 1])
    with torch.no_grad():
        tight = model(latex, source, padded(rows))
        wide_latex = torch.cat([latex, torch.zeros(2, 5, dtype=torch.long)], dim=1)
        wide = model(wide_latex, source, padded(rows, width=padded(rows).shape[1] + 7))
        for i, row in enumerate(rows):  # each row alone, without the other row's padding
            alone = model(latex[i : i + 1, : int((latex[i] != 0).sum())], source[i : i + 1], padded([row]))
            torch.testing.assert_close(alone[0, : len(row) - 1], tight[i, : len(row) - 1], atol=1e-5, rtol=0)
        loss_tight = model.loss(latex, source, padded(rows))
        loss_wide = model.loss(wide_latex, source, padded(rows, width=padded(rows).shape[1] + 7))
    torch.testing.assert_close(wide[:, : tight.shape[1]], tight, atol=1e-5, rtol=0)
    torch.testing.assert_close(loss_wide, loss_tight, atol=1e-6, rtol=0)
    batch = model.generate(latex, source, max_len=40, temperature=0)
    singles = [model.generate(latex[i : i + 1, : int((latex[i] != 0).sum())], source[i : i + 1], max_len=40, temperature=0)[0] for i in range(2)]
    assert batch == singles


def test_padding_rows_stay_zero_after_an_adamw_step():
    model = tiny_model(seed=6).train()
    decay = [p for p in model.parameters() if p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.dim() < 2]
    optimizer = torch.optim.AdamW([{"params": decay, "weight_decay": 0.05}, {"params": no_decay, "weight_decay": 0.0}], lr=1e-2)
    rng = np.random.default_rng(2)
    ink = padded([valid_ink_sequence(rng, 2), valid_ink_sequence(rng, 4)])
    for _ in range(3):
        optimizer.zero_grad()
        model.loss(latex_batch(), torch.tensor([0, 1]), ink, smoothing=0.1, input_noise=0.3).backward()
        optimizer.step()
    assert torch.count_nonzero(model.latex_emb.weight[0]) == 0
    assert torch.count_nonzero(model.ink_emb.weight[PAD]) == 0
    assert torch.count_nonzero(model.ink_emb.weight[BOS]) > 0


def test_generate_rows_that_finish_early_are_cut_at_eos():
    model = tiny_model(seed=7)
    with torch.no_grad():
        model.head.bias[EOS] += 20.0  # make EOS likely so rows really end early
    rows = model.generate(latex_batch(), max_len=60, temperature=1.0, generator=torch.Generator().manual_seed(3))
    for row in rows:
        check_grammar(row)
        assert EOS not in row[:-1]
        assert row[-1] == EOS or len(row) == 60
    assert any(row[-1] == EOS and len(row) < 60 for row in rows)


@pytest.mark.parametrize("top_p", [0.0, -1.0, 1e-9])
def test_top_p_at_or_below_zero_samples_the_most_likely_token(top_p):
    model = tiny_model(seed=8)
    greedy = model.generate(latex_batch(), max_len=50, temperature=0)
    sampled = model.generate(latex_batch(), max_len=50, temperature=0.7, top_p=top_p, generator=torch.Generator().manual_seed(0))
    assert sampled == greedy


def test_generate_edge_cases_raise_clear_errors():
    model = tiny_model().train()
    for max_len in (0, 1):
        with pytest.raises(ValueError, match="max_len"):
            model.generate(latex_batch(), max_len=max_len)
    long_latex = torch.full((1, model.config.max_latex_len + 1), 5)
    with pytest.raises(ValueError, match="max_latex_len"):
        model.generate(long_latex, max_len=10)
    assert model.training  # restored even though generate raised
    with pytest.raises(ValueError, match="CPU generator"):
        accelerator = SimpleNamespace(device=torch.device("cuda"))  # stands in for a CUDA/MPS generator
        model.generate(latex_batch(), max_len=10, generator=accelerator)


def test_generate_with_synthetic_source():
    model = tiny_model(seed=9)
    human = model.generate(latex_batch(), torch.tensor([0, 0]), max_len=40, temperature=0)
    synthetic = model.generate(latex_batch(), torch.tensor([1, 1]), max_len=40, temperature=0)
    for row in synthetic:
        check_grammar(row)
    assert human != synthetic
