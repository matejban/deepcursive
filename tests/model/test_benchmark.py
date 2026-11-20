"""Benchmark helpers: length table, epoch statistics, time estimates, result rows."""

import numpy as np
import pytest
import torch

from .conftest import TINY_PRESET
from deepcursive.model import benchmark, net
from deepcursive.model.data import HUMAN, SYNTHETIC, BatchSampler
from deepcursive.model.inkcode import BOS, EOS, InkCodec


def test_quantile_tables_are_consistent():
    for table, mean in (
        (benchmark.HUMAN_LENGTH_QUANTILES, benchmark.HUMAN_MEAN_TOKENS),
        (benchmark.SYNTHETIC_LENGTH_QUANTILES, benchmark.SYNTHETIC_MEAN_TOKENS),
    ):
        assert len(table) == len(benchmark.QUANTILE_LEVELS)
        assert list(table) == sorted(table)
        lengths = benchmark.sample_lengths(200_000, table, np.random.default_rng(0))
        assert lengths.mean() == pytest.approx(mean, rel=0.01)
        assert np.median(lengths) == pytest.approx(table[50], abs=2)


def test_table_tokenset_shape():
    data = benchmark.table_tokenset(InkCodec(), n_human=500)
    n_syn = (data.source == SYNTHETIC).sum()
    assert (data.source == HUMAN).sum() == 500
    assert n_syn == round(500 * benchmark.SYNTHETIC_INKS / benchmark.HUMAN_INKS)
    latex, ink, _ = data.get(3)
    assert ink[0] == BOS and ink[-1] == EOS and len(latex) >= 4


def test_epoch_stats_scale_to_full_dataset():
    data = benchmark.table_tokenset(InkCodec(), n_human=2000)
    stats = benchmark.epoch_stats(data, BatchSampler(data, synthetic_fraction=0.4), scale_to_full=True)
    human = benchmark.HUMAN_INKS * benchmark.HUMAN_MEAN_TOKENS / 1e6
    synthetic = benchmark.HUMAN_INKS * 0.4 / 0.6 * benchmark.SYNTHETIC_MEAN_TOKENS / 1e6
    assert stats["tokens_per_epoch_human_m"] == pytest.approx(human, abs=0.01)
    assert stats["tokens_per_epoch_synthetic_m"] == pytest.approx(synthetic, abs=0.01)
    assert 8000 < stats["tokens_per_step"] <= 16384
    human_only, _, _ = benchmark.load_data(None, use_synthetic=False)
    stats = benchmark.epoch_stats(human_only, BatchSampler(human_only), scale_to_full=True)
    assert stats["tokens_per_epoch_synthetic_m"] == 0


def test_epoch_stats_on_real_prepared_dir(prepared_dir):
    data, latex_vocab, is_table = benchmark.load_data(prepared_dir)
    assert not is_table and latex_vocab > 4
    sampler = BatchSampler(data, max_tokens=200, synthetic_fraction=None)
    stats = benchmark.epoch_stats(data, sampler, scale_to_full=False)
    assert stats["tokens_per_epoch_m"] == pytest.approx(data.ink_lengths().sum() / 1e6, abs=0.01)


def test_estimate_hours():
    out = benchmark.estimate_hours(10_000, tokens_per_epoch_m=36.0, tokens_per_step=12_000, total_steps=60_000, epochs=2)
    assert out["minutes_per_epoch"] == 60.0
    assert out["hours_for_steps"] == 20.0
    assert out["epochs_for_steps"] == 20.0
    assert out["hours_for_epochs"] == 2.0
    assert "hours_for_epochs" not in benchmark.estimate_hours(1, 1, 1)


def test_measure_row_records_environment(prepared_dir, monkeypatch):
    monkeypatch.setitem(net.PRESETS, "tiny", TINY_PRESET)
    data, latex_vocab, _ = benchmark.load_data(prepared_dir)
    row = benchmark.measure("tiny", torch.device("cpu"), False, data, latex_vocab, max_tokens=200, steps=2, warmup=1)
    for key in ("torch", "python", "platform", "device", "device_name", "amp", "max_tokens", "steps", "tokens_per_s"):
        assert row[key] not in (None, ""), key
    assert row["torch"] == torch.__version__ and row["steps"] == 2 and row["amp"] is False
    assert row["finite_loss"]
    assert "pytest" in benchmark.command_line() or "py.test" in benchmark.command_line()


def test_measure_records_peak_memory_and_stops_at_ceiling(prepared_dir, monkeypatch):
    monkeypatch.setitem(net.PRESETS, "tiny", TINY_PRESET)
    data, latex_vocab, _ = benchmark.load_data(prepared_dir)
    row = benchmark.measure("tiny", torch.device("cpu"), False, data, latex_vocab, max_tokens=200, steps=2, warmup=1)
    assert row["peak_memory_gb"] > 0 and "stopped" not in row and row["steps"] == 2
    row = benchmark.measure(
        "tiny", torch.device("cpu"), False, data, latex_vocab, max_tokens=200, steps=5, warmup=1, max_memory_gb=0.001
    )
    assert row["stopped"] == "memory limit"
    assert row["steps"] == 0  # stopped during warmup: no throughput claimed
    assert row["tokens_per_s"] == 0
