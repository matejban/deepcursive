"""Training-speed benchmark for the formula model.

Two sources of batches, both cut by the trainer's ``BatchSampler`` so batch
shapes (length bucketing, ``max_tokens`` / ``max_batch``) match training:

* real prepared data (``prepared_dir``): the actual inks and LaTeX;
* no data: random tokens whose lengths follow the empirical quantiles of the
  prepared MathWriting data embedded below, so the same numbers can be
  produced on Colab before the dataset is there.

Each result row records the software/hardware environment so a number can
be reproduced or compared later.
"""

from __future__ import annotations

import platform
import shlex
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

from .data import HUMAN, SYNTHETIC, BatchSampler, TokenSet, collate, load_meta
from .inkcode import BOS, EOS, InkCodec
from .memory import MemoryGuard, limit_device_memory
from .net import InkTransformer, preset

# Measured on data/prepared/v2 (InkCodec defaults, K=3 augmented variants of
# train inks, max_ink_tokens=1024, max_latex_tokens=192; 2026-11-20) with
#   human: BatchSampler(TokenSet.load(p, ("train", "symbols")), synthetic_fraction=None).epoch_rows(0)
#          -> ink_lengths()[rows]  (one version of each sample, as one epoch trains it)
#   synthetic: TokenSet.load(p, ("synthetic",)).ink_lengths()
#   -> mean and np.quantile(lengths, QUANTILE_LEVELS)
# Lengths count every token of a sample including BOS and EOS.
HUMAN_INKS = 229_863 + 6_423  # train + symbols, kept after length filtering
SYNTHETIC_INKS = 394_342  # 1,672 over-long synthetic inks dropped
HUMAN_MEAN_TOKENS = 124.93
SYNTHETIC_MEAN_TOKENS = 210.32
LATEX_VOCAB = 257
# Ink length quantiles at 0 %, 1 %, ..., 99 %, 99.9 %, 100 % (np.quantile,
# rounded); sampling through them reproduces the means above within 0.3 %.
QUANTILE_LEVELS = np.concatenate([np.linspace(0.0, 0.99, 100), [0.999, 1.0]])
HUMAN_LENGTH_QUANTILES = (
    4, 14, 18, 21, 25, 27, 30, 33, 35, 37, 40, 41, 43, 45, 47, 49, 51, 53, 55, 57,
    59, 61, 63, 65, 68, 70, 72, 74, 76, 78, 80, 82, 84, 86, 88, 90, 92, 94, 96, 97,
    99, 101, 103, 105, 107, 109, 110, 112, 114, 116, 118, 120, 122, 123, 125, 127, 129, 131, 133, 135,
    137, 139, 140, 143, 145, 147, 149, 151, 153, 155, 157, 159, 162, 164, 167, 169, 172, 174, 177, 180,
    182, 185, 188, 192, 195, 198, 202, 206, 210, 214, 219, 224, 230, 236, 243, 251, 261, 273, 289, 317,
    418, 819,
)  # fmt: skip
SYNTHETIC_LENGTH_QUANTILES = (
    9, 30, 34, 37, 40, 43, 45, 48, 50, 52, 54, 56, 58, 60, 61, 63, 65, 67, 69, 71,
    73, 75, 77, 79, 81, 83, 85, 87, 89, 92, 94, 96, 99, 101, 104, 107, 109, 112, 115, 118,
    121, 124, 127, 131, 134, 138, 141, 145, 149, 153, 157, 161, 165, 169, 173, 178, 182, 186, 191, 195,
    200, 205, 210, 215, 221, 226, 232, 237, 243, 249, 256, 262, 269, 276, 283, 291, 298, 306, 315, 323,
    332, 342, 351, 361, 371, 382, 393, 405, 419, 432, 447, 463, 481, 500, 523, 549, 581, 621, 682, 786,
    988, 1024,
)  # fmt: skip


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def device_name(device: torch.device) -> str:
    if device.type == "cuda":
        return torch.cuda.get_device_name(device)
    if platform.system() == "Darwin":
        try:
            out = subprocess.run(
                ["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True, timeout=5
            ).stdout.strip()
            if out:
                return out
        except (OSError, subprocess.SubprocessError):
            pass
    return platform.processor() or platform.machine()


def environment(device: torch.device) -> dict:
    return {
        "torch": torch.__version__,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "device": device.type,
        "device_name": device_name(device),
    }


def sample_lengths(n: int, quantiles, rng: np.random.Generator) -> np.ndarray:
    """``n`` lengths drawn from a piecewise-linear inverse CDF given by quantiles."""
    return np.round(np.interp(rng.uniform(size=n), QUANTILE_LEVELS, quantiles)).astype(np.int64).clip(3)


def table_tokenset(
    codec: InkCodec, latex_vocab: int = LATEX_VOCAB, n_human: int = 6000, seed: int = 0
) -> TokenSet:
    """A scaled-down stand-in for the training set: random tokens, real length
    distribution and the real human/synthetic ratio."""
    rng = np.random.default_rng(seed)
    n_synthetic = round(n_human * SYNTHETIC_INKS / HUMAN_INKS)
    lengths = np.concatenate(
        [sample_lengths(n_human, HUMAN_LENGTH_QUANTILES, rng), sample_lengths(n_synthetic, SYNTHETIC_LENGTH_QUANTILES, rng)]
    )
    source = np.array([HUMAN] * n_human + [SYNTHETIC] * n_synthetic, dtype=np.int64)
    ink_offsets = np.concatenate([[0], np.cumsum(lengths)])
    ink = rng.integers(3, codec.vocab_size, size=int(ink_offsets[-1])).astype(np.int16)
    ink[ink_offsets[:-1]] = BOS
    ink[ink_offsets[1:] - 1] = EOS
    latex_lengths = np.clip(lengths // 8, 4, 192)
    latex_offsets = np.concatenate([[0], np.cumsum(latex_lengths)])
    latex = rng.integers(4, latex_vocab, size=int(latex_offsets[-1])).astype(np.int16)
    return TokenSet(ink, ink_offsets, latex, latex_offsets, source, np.arange(len(lengths)).astype(str))


def epoch_stats(data: TokenSet, sampler: BatchSampler, scale_to_full: bool) -> dict:
    """Tokens per epoch and real tokens per optimizer step for this sampler.

    With ``scale_to_full`` (table data) token totals are taken from the
    measured constants; tokens per step comes from the sampler either way.
    """
    lengths = data.ink_lengths()
    indices = sampler.epoch_rows(0)
    batches = sampler.epoch_batches(0)
    tokens_per_step = float(lengths[indices].sum() / len(batches))
    source = data.source_of_rows(indices)
    if scale_to_full:
        human_tokens = HUMAN_INKS * HUMAN_MEAN_TOKENS
        if not (data.source == SYNTHETIC).any():
            synthetic_inks = 0.0
        elif sampler.synthetic_fraction is None:
            synthetic_inks = SYNTHETIC_INKS
        else:
            f = sampler.synthetic_fraction
            synthetic_inks = min(SYNTHETIC_INKS, HUMAN_INKS * f / (1 - f)) if f < 1 else SYNTHETIC_INKS
        synthetic_tokens = synthetic_inks * SYNTHETIC_MEAN_TOKENS
    else:
        human_tokens = float(lengths[indices][source == HUMAN].sum())
        synthetic_tokens = float(lengths[indices][source == SYNTHETIC].sum())
    return {
        "tokens_per_epoch_human_m": round(human_tokens / 1e6, 2),
        "tokens_per_epoch_synthetic_m": round(synthetic_tokens / 1e6, 2),
        "tokens_per_epoch_m": round((human_tokens + synthetic_tokens) / 1e6, 2),
        "tokens_per_step": round(tokens_per_step),
    }


def load_data(
    prepared_dir: Path | None, use_synthetic: bool = True, seed: int = 0
) -> tuple[TokenSet, int, bool]:
    """``(data, latex_vocab_size, is_table)`` for the benchmark."""
    codec = InkCodec()
    if prepared_dir is None:
        data = table_tokenset(codec, seed=seed)
        if not use_synthetic:
            keep = np.flatnonzero(data.source == HUMAN)
            data = TokenSet(
                data.ink[: data.ink_offsets[len(keep)]],
                data.ink_offsets[: len(keep) + 1],
                data.latex[: data.latex_offsets[len(keep)]],
                data.latex_offsets[: len(keep) + 1],
                data.source[keep],
                data.ids[keep],
            )
        return data, LATEX_VOCAB, True
    file_codec, vocab, _ = load_meta(Path(prepared_dir))
    if file_codec != codec:
        raise ValueError("prepared data uses a different codec than the benchmark model")
    splits = ("train", "symbols", "synthetic") if use_synthetic else ("train", "symbols")
    return TokenSet.load(Path(prepared_dir), splits), len(vocab), False


def measure(
    preset_name: str,
    device: torch.device,
    amp: bool,
    data: TokenSet,
    latex_vocab: int,
    max_tokens: int = 16384,
    max_batch: int = 256,
    synthetic_fraction: float | None = 0.4,
    steps: int = 30,
    warmup: int = 5,
    seed: int = 0,
    max_attention: int | None = None,
    max_memory_gb: float | None = None,
    empty_cache_every: int = 1,
    smoothing: float = 0.1,
) -> dict:
    """Train on batches cut by ``BatchSampler`` for ``steps`` steps; report
    real (non-pad) ink tokens per second and peak memory.

    Like the trainer, MPS returns its cached blocks every ``empty_cache_every``
    steps, and the run stops early (``"stopped": "memory limit"``) once memory
    exceeds ``max_memory_gb``. The peak is the largest of process footprint,
    RSS and the device pool, sampled after each step."""
    codec = InkCodec()
    torch.manual_seed(seed)
    model = InkTransformer(preset(preset_name, codec.vocab_size, latex_vocab), codec).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    scaler = torch.amp.GradScaler(device.type, enabled=amp and device.type == "cuda")
    sampler = BatchSampler(
        data,
        max_tokens=max_tokens,
        max_batch=max_batch,
        seed=seed,
        synthetic_fraction=synthetic_fraction,
        max_attention=max_attention,
    )
    guard = MemoryGuard(device, max_memory_gb)
    limit_device_memory(device, max_memory_gb)
    stopped = None
    batches = sampler.epoch_batches(0)
    tokens, started = 0, None
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    for step in range(warmup + steps):
        if step == warmup:
            _sync(device)
            started = time.perf_counter()
        batch = collate([data.get(i) for i in batches[step % len(batches)]])
        latex, source, ink = (torch.from_numpy(batch[k]).to(device) for k in ("latex", "source", "ink"))
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
            loss = model.loss(latex, source, ink, smoothing=smoothing)  # the trainer's default loss
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        if step >= warmup:
            tokens += int((batch["ink"] != 0).sum())
        if device.type == "mps":
            _sync(device)  # the pool reading must include this step
        stopped = guard.check() and "memory limit"
        if device.type == "mps" and empty_cache_every and (step + 1) % empty_cache_every == 0:
            torch.mps.empty_cache()
        if stopped:
            break
    finite = bool(torch.isfinite(loss))
    _sync(device)
    seconds = time.perf_counter() - started if started is not None else float("nan")
    steps_done = max(0, step + 1 - warmup)
    result = {
        "preset": preset_name,
        "parameters": model.num_parameters(),
        "parameters_m": round(model.num_parameters() / 1e6, 1),
        **environment(device),
        "amp": amp,
        "max_tokens": max_tokens,
        "max_batch": max_batch,
        "synthetic_fraction": synthetic_fraction,
        "max_attention": max_attention,
        "steps": steps_done,
        "warmup": warmup,
        "tokens_per_s": round(tokens / seconds) if steps_done else 0,
        "steps_per_s": round(steps_done / seconds, 3) if steps_done else 0.0,
        "finite_loss": finite,
        "peak_memory_gb": round(guard.peak_gb, 2),
        "max_memory_gb": max_memory_gb,
    }
    if stopped:
        result["stopped"] = stopped
    if device.type == "cuda":
        result["peak_cuda_allocated_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
    return result


def estimate_hours(
    tokens_per_s: float,
    tokens_per_epoch_m: float,
    tokens_per_step: float,
    total_steps: int = 60000,
    epochs: float | None = None,
) -> dict:
    """Wall-clock estimates from a measured throughput.

    ``hours_for_steps`` is what the trainer actually runs (``total_steps``
    optimizer steps); ``epochs_for_steps`` says how many passes that is.
    """
    tokens_per_epoch = tokens_per_epoch_m * 1e6
    out = {
        "minutes_per_epoch": round(tokens_per_epoch / tokens_per_s / 60, 1),
        "total_steps": total_steps,
        "epochs_for_steps": round(total_steps * tokens_per_step / tokens_per_epoch, 2),
        "hours_for_steps": round(total_steps * tokens_per_step / tokens_per_s / 3600, 2),
    }
    if epochs is not None:
        out["epochs"] = epochs
        out["hours_for_epochs"] = round(tokens_per_epoch * epochs / tokens_per_s / 3600, 2)
    return out


def command_line() -> str:
    """The exact command that started this process."""
    return shlex.join(getattr(sys, "orig_argv", [sys.executable, *sys.argv]))
