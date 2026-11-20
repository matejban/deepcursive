"""prepare_all on a fake MathWriting tree; TokenSet, collate and BatchSampler."""

import json

import numpy as np
import pytest

from conftest import FAKE_SPLITS, MAX_INK_TOKENS
from deepcursive.model.data import HUMAN, SYNTHETIC, BatchSampler, TokenSet, collate, load_meta
from deepcursive.model.inkcode import BOS, EOS, InkCodec
from deepcursive.model.latex_tokens import LatexVocab, tokenize


# ---- prepare_all -------------------------------------------------------------
def test_meta_json(prepared_dir):
    meta = json.loads((prepared_dir / "meta.json").read_text(encoding="utf-8"))
    assert set(meta) == {"codec", "latex_vocab", "max_ink_tokens", "max_latex_tokens", "counts"}
    assert InkCodec.from_config(meta["codec"]) == InkCodec()
    assert meta["max_ink_tokens"] == MAX_INK_TOKENS and meta["max_latex_tokens"] == 192
    codec, vocab, _ = load_meta(prepared_dir)
    assert codec == InkCodec()
    assert isinstance(vocab, LatexVocab) and vocab.tokens == meta["latex_vocab"]


def test_counts_and_dropped_samples(prepared_dir):
    counts = json.loads((prepared_dir / "meta.json").read_text(encoding="utf-8"))["counts"]
    assert set(counts) == set(FAKE_SPLITS)
    for split, rows in FAKE_SPLITS.items():
        n_long = sum(kind == "long" for *_, kind in rows)
        assert counts[split]["files"] == len(rows), split
        assert counts[split]["kept"] == len(rows) - n_long, split
        with np.load(prepared_dir / f"{split}.npz") as z:
            ids = list(z["ids"])
            assert len(ids) == counts[split]["kept"]
            assert counts[split]["ink_tokens"] == len(z["ink"])
            assert len(z["ink_offsets"]) == len(ids) + 1
            assert np.diff(z["ink_offsets"]).max() <= MAX_INK_TOKENS
        assert not any(i.endswith("_long") for i in ids)


def test_vocabulary_comes_from_training_splits_only(prepared_dir):
    _, vocab, _ = load_meta(prepared_dir)
    train_tokens = {t for split in ("train", "symbols", "synthetic") for _, label, _ in FAKE_SPLITS[split] for t in tokenize(label)}
    assert set(vocab.tokens[4:]) == train_tokens
    assert "\\beta" in vocab.tokens  # only in synthetic
    assert "\\gamma" not in vocab.tokens and "\\delta" not in vocab.tokens  # only in valid / test


def test_tokenset_get_and_collate_round_trip(prepared_dir):
    _, vocab, _ = load_meta(prepared_dir)
    data = TokenSet.load(prepared_dir, ("train", "synthetic"))
    n_train = len(FAKE_SPLITS["train"]) - 1
    assert len(data) == n_train + len(FAKE_SPLITS["synthetic"])
    assert (data.source[:n_train] == HUMAN).all() and (data.source[n_train:] == SYNTHETIC).all()
    labels = {sid: label for split in ("train", "synthetic") for sid, label, _ in FAKE_SPLITS[split]}
    samples = [data.get(i) for i in range(len(data))]
    for i, (latex, ink, source) in enumerate(samples):
        assert vocab.decode(latex.tolist()) == labels[str(data.ids[i])].replace(" ", "")
        assert ink[0] == BOS and ink[-1] == EOS and len(ink) == data.ink_len(i)
        assert source == data.source[i]
    batch = collate(samples[:5])
    assert batch["ink"].shape == (5, max(len(s[1]) for s in samples[:5]))
    for row, (latex, ink, source) in enumerate(samples[:5]):
        np.testing.assert_array_equal(batch["ink"][row, : len(ink)], ink)
        assert (batch["ink"][row, len(ink) :] == 0).all()
        np.testing.assert_array_equal(batch["latex"][row, : len(latex)], latex)
        assert (batch["latex"][row, len(latex) :] == 0).all()
        assert batch["source"][row] == source


# ---- BatchSampler ------------------------------------------------------------
def fake_tokenset(n_human: int = 600, n_synthetic: int = 1500, seed: int = 0) -> TokenSet:
    rng = np.random.default_rng(seed)
    lengths = rng.integers(10, 300, size=n_human + n_synthetic)
    offsets = np.concatenate([[0], np.cumsum(lengths)])
    source = np.array([HUMAN] * n_human + [SYNTHETIC] * n_synthetic)
    return TokenSet(
        ink=np.zeros(offsets[-1], dtype=np.int16),
        ink_offsets=offsets,
        latex=np.zeros(0, dtype=np.int16),
        latex_offsets=np.zeros(len(lengths) + 1, dtype=np.int64),
        source=source,
        ids=np.arange(len(lengths)).astype(str),
    )


def test_epoch_composition_with_synthetic_fraction():
    data = fake_tokenset()
    sampler = BatchSampler(data, max_tokens=2000, max_batch=32, seed=3, synthetic_fraction=0.4)
    for epoch in range(3):
        indices = np.concatenate(sampler.epoch_batches(epoch))
        assert len(indices) == len(set(indices.tolist()))  # nothing twice
        human = indices[data.source[indices] == HUMAN]
        synthetic = indices[data.source[indices] == SYNTHETIC]
        assert sorted(human.tolist()) == list(range(600))  # every human sample exactly once
        assert len(synthetic) / len(indices) == pytest.approx(0.4, abs=0.01)


def test_no_fraction_uses_everything():
    data = fake_tokenset()
    sampler = BatchSampler(data, max_tokens=2000, seed=0, synthetic_fraction=None)
    assert sorted(np.concatenate(sampler.epoch_batches(0)).tolist()) == list(range(len(data)))


@pytest.mark.parametrize("max_tokens,max_batch", [(2000, 32), (600, 4), (100, 256)])
def test_batches_respect_limits(max_tokens, max_batch):
    data = fake_tokenset()
    lengths = data.ink_lengths()
    for batch in BatchSampler(data, max_tokens=max_tokens, max_batch=max_batch, synthetic_fraction=0.4).epoch_batches(0):
        assert 1 <= len(batch) <= max_batch
        # a single over-long sample still gets its own batch
        assert len(batch) == 1 or lengths[batch].max() * len(batch) <= max_tokens


def test_stream_is_pure_function_of_seed_and_epoch():
    data = fake_tokenset()
    a = BatchSampler(data, max_tokens=2000, seed=7, synthetic_fraction=0.4)
    b = BatchSampler(data, max_tokens=2000, seed=7, synthetic_fraction=0.4)
    b.epoch_batches(5)  # history must not matter
    for epoch in (0, 1, 4):
        for x, y in zip(a.epoch_batches(epoch), b.epoch_batches(epoch), strict=True):
            np.testing.assert_array_equal(x, y)
    other_seed = BatchSampler(data, max_tokens=2000, seed=8, synthetic_fraction=0.4)
    assert not np.array_equal(np.concatenate(a.epoch_batches(0)), np.concatenate(other_seed.epoch_batches(0)))


def test_epochs_draw_different_synthetic_subsets():
    data = fake_tokenset()
    sampler = BatchSampler(data, max_tokens=2000, seed=0, synthetic_fraction=0.4)
    subsets = []
    for epoch in range(3):
        indices = np.concatenate(sampler.epoch_batches(epoch))
        subsets.append(set(indices[data.source[indices] == SYNTHETIC].tolist()))
    assert subsets[0] != subsets[1] != subsets[2]
    assert len(subsets[0] | subsets[1]) > len(subsets[0])


# ---- BatchSampler: quadratic budget ------------------------------------------
@pytest.mark.parametrize("max_attention", [200_000, 1_000_000])
def test_max_attention_caps_rows_times_length_squared(max_attention):
    data = fake_tokenset()
    lengths = data.ink_lengths()
    sampler = BatchSampler(data, max_tokens=4000, max_batch=64, synthetic_fraction=0.4, max_attention=max_attention)
    batches = sampler.epoch_batches(0)
    for batch in batches:
        longest = int(lengths[batch].max())
        assert len(batch) == 1 or len(batch) * longest**2 <= max_attention
        assert len(batch) * longest <= 4000 or len(batch) == 1
    indices = np.concatenate(batches)
    assert len(indices) == len(set(indices.tolist()))
    human = indices[data.source[indices] == HUMAN]
    assert sorted(human.tolist()) == list(range(600))  # the budget drops nothing


def test_max_attention_only_splits_long_batches():
    data = fake_tokenset()
    lengths = data.ink_lengths()
    plain = BatchSampler(data, max_tokens=4000, max_batch=64, seed=2, synthetic_fraction=0.4)
    capped = BatchSampler(data, max_tokens=4000, max_batch=64, seed=2, synthetic_fraction=0.4, max_attention=500_000)
    assert len(capped.epoch_batches(0)) > len(plain.epoch_batches(0))
    # a budget that never binds (rows * T <= max_tokens implies rows * T**2 <= max_tokens * T) changes nothing
    loose = BatchSampler(
        data, max_tokens=4000, max_batch=64, seed=2, synthetic_fraction=0.4, max_attention=4000 * int(lengths.max())
    )
    for x, y in zip(plain.epoch_batches(0), loose.epoch_batches(0), strict=True):
        np.testing.assert_array_equal(x, y)
    for batch in capped.epoch_batches(0):
        assert len(batch) * int(lengths[batch].max()) ** 2 <= 500_000 or len(batch) == 1


def test_max_attention_none_is_unchanged_and_pure():
    data = fake_tokenset()
    a = BatchSampler(data, max_tokens=2000, seed=4, synthetic_fraction=0.4)
    b = BatchSampler(data, max_tokens=2000, seed=4, synthetic_fraction=0.4, max_attention=None)
    c = BatchSampler(data, max_tokens=2000, seed=4, synthetic_fraction=0.4, max_attention=300_000)
    d = BatchSampler(data, max_tokens=2000, seed=4, synthetic_fraction=0.4, max_attention=300_000)
    d.epoch_batches(3)  # history must not matter
    for epoch in (0, 2):
        for x, y in zip(a.epoch_batches(epoch), b.epoch_batches(epoch), strict=True):
            np.testing.assert_array_equal(x, y)
        for x, y in zip(c.epoch_batches(epoch), d.epoch_batches(epoch), strict=True):
            np.testing.assert_array_equal(x, y)
