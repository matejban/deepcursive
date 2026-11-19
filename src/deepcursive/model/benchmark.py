"""Training-speed benchmark that needs no dataset.

Batches are random tokens with the length distribution measured on
MathWriting, so the same function gives comparable numbers on a laptop and
on Colab before any data is downloaded there.
"""

from __future__ import annotations

import time

import numpy as np
import torch

from .inkcode import BOS, EOS, InkCodec
from .net import InkTransformer, preset

# Measured on the prepared data (codec defaults): ink tokens per sample.
HUMAN_MEAN_TOKENS = 135
SYNTHETIC_MEAN_TOKENS = 217
HUMAN_INKS = 229_864 + 6_423
SYNTHETIC_INKS = 396_014


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def random_batch(codec: InkCodec, latex_vocab: int, max_tokens: int, rng: np.random.Generator, device):
    """A padded batch shaped like a real one (similar lengths bucketed together)."""
    length = int(np.clip(rng.lognormal(np.log(150), 0.5), 40, 900))
    rows = max(1, min(256, max_tokens // length))
    lengths = np.clip((length * rng.uniform(0.9, 1.0, size=rows)).astype(int), 8, length)
    lengths[0] = length
    ink = np.zeros((rows, length), dtype=np.int64)
    for r, n in enumerate(lengths):
        ink[r, :n] = rng.integers(3, codec.vocab_size, size=n)
        ink[r, 0], ink[r, n - 1] = BOS, EOS
    latex_len = max(6, length // 8)
    latex = rng.integers(4, latex_vocab, size=(rows, latex_len))
    source = rng.integers(0, 2, size=rows)
    to = lambda a: torch.from_numpy(a).to(device)  # noqa: E731
    return to(latex), to(source), to(ink), int(lengths.sum())


def measure(
    preset_name: str,
    device: torch.device,
    amp: bool,
    max_tokens: int = 16384,
    steps: int = 30,
    warmup: int = 5,
    latex_vocab: int = 300,
    seed: int = 0,
) -> dict:
    """Train on random batches for ``steps`` steps; report real tokens per second."""
    codec = InkCodec()
    torch.manual_seed(seed)
    model = InkTransformer(preset(preset_name, codec.vocab_size, latex_vocab), codec).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    scaler = torch.amp.GradScaler(device.type, enabled=amp and device.type == "cuda")
    rng = np.random.default_rng(seed)
    tokens, started = 0, None
    for step in range(warmup + steps):
        if step == warmup:
            _sync(device)
            started = time.perf_counter()
        latex, source, ink, n = random_batch(codec, latex_vocab, max_tokens, rng, device)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
            loss = model.loss(latex, source, ink)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        if step >= warmup:
            tokens += n
    float(loss)
    _sync(device)
    seconds = time.perf_counter() - started
    result = {
        "preset": preset_name,
        "parameters_m": round(model.num_parameters() / 1e6, 1),
        "device": device.type,
        "amp": amp,
        "max_tokens": max_tokens,
        "tokens_per_s": round(tokens / seconds),
        "steps_per_s": round(steps / seconds, 2),
        "finite_loss": bool(torch.isfinite(loss)),
    }
    if device.type == "cuda":
        result["peak_memory_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
        result["gpu"] = torch.cuda.get_device_name(0)
    return result


def estimate_hours(tokens_per_s: float, epochs: float, synthetic_fraction: float | None = 0.4) -> dict:
    """Wall-clock estimate for ``epochs`` passes over the human data.

    One "epoch" is all human inks plus the configured share of synthetic ones,
    matching ``BatchSampler``.
    """
    human_tokens = HUMAN_INKS * HUMAN_MEAN_TOKENS
    if synthetic_fraction is None:
        synthetic_inks = SYNTHETIC_INKS
    else:
        synthetic_inks = min(SYNTHETIC_INKS, HUMAN_INKS * synthetic_fraction / (1 - synthetic_fraction))
    tokens_per_epoch = human_tokens + synthetic_inks * SYNTHETIC_MEAN_TOKENS
    hours = tokens_per_epoch * epochs / tokens_per_s / 3600
    return {
        "tokens_per_epoch_m": round(tokens_per_epoch / 1e6, 1),
        "minutes_per_epoch": round(tokens_per_epoch / tokens_per_s / 60, 1),
        "hours_total": round(hours, 1),
    }
