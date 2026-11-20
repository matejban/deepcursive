"""Prepared (tokenized) MathWriting data for the formula model.

``prepare_all`` reads the InkML files once and writes compact arrays:

    <out>/meta.json           codec config, LaTeX vocabulary, counts
    <out>/<split>.npz         ink tokens + LaTeX ids (concatenated, with offsets)

Everything here is derived from MathWriting (CC BY-NC-SA 4.0): keep it under
the data directory, never in the repository.
"""

from __future__ import annotations

import json
import multiprocessing
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .. import mathwriting
from .inkcode import InkCodec, normalize
from .latex_tokens import LatexVocab

HUMAN, SYNTHETIC = 0, 1
TRAIN_SPLITS = ("train", "symbols", "synthetic")
EVAL_SPLITS = ("valid", "test")
_CHUNK = 400


def _encode_files(job: tuple[list[str], dict]) -> list[tuple[str, str, np.ndarray]]:
    paths, codec_config = job
    codec = InkCodec.from_config(codec_config)
    rows = []
    for path in paths:
        try:
            ink = mathwriting.read_inkml(path)
        except Exception:  # a broken file must not kill a 20-minute job
            continue
        label = mathwriting.label_of(ink)
        strokes, _ = normalize(ink.strokes)
        if not label or not strokes:
            continue
        rows.append((Path(path).stem, label, codec.encode(strokes)))
    return rows


def encode_split(
    split: str, codec: InkCodec, root: Path | None = None, workers: int = 0, limit: int | None = None
) -> tuple[list[str], list[str], list[np.ndarray]]:
    """Tokenize every ink of a split. Returns ``(ids, labels, token_arrays)``."""
    paths = [str(p) for p in mathwriting.list_split(split, root)]
    if limit:
        paths = paths[:limit]
    jobs = [(paths[i : i + _CHUNK], codec.to_config()) for i in range(0, len(paths), _CHUNK)]
    ids: list[str] = []
    labels: list[str] = []
    tokens: list[np.ndarray] = []
    started = time.monotonic()
    if workers and workers > 1 and len(jobs) > 1:
        with multiprocessing.get_context("spawn").Pool(workers) as pool:
            results = pool.imap(_encode_files, jobs)
            for n, rows in enumerate(results, 1):
                for sample_id, label, toks in rows:
                    ids.append(sample_id), labels.append(label), tokens.append(toks)
                if n % 100 == 0:
                    print(f"  {split}: {n * _CHUNK}/{len(paths)} files, {time.monotonic() - started:.0f}s", flush=True)
    else:
        for job in jobs:
            for sample_id, label, toks in _encode_files(job):
                ids.append(sample_id), labels.append(label), tokens.append(toks)
    return ids, labels, tokens


def _pack(arrays: list[np.ndarray], dtype) -> tuple[np.ndarray, np.ndarray]:
    offsets = np.zeros(len(arrays) + 1, dtype=np.int64)
    if arrays:
        offsets[1:] = np.cumsum([len(a) for a in arrays])
        flat = np.concatenate(arrays).astype(dtype)
    else:
        flat = np.zeros(0, dtype=dtype)
    return flat, offsets


def prepare_all(
    out_dir: Path,
    codec: InkCodec | None = None,
    root: Path | None = None,
    workers: int = 0,
    max_ink_tokens: int = 1024,
    max_latex_tokens: int = 192,
    limit: int | None = None,
) -> dict:
    """Tokenize all splits into ``out_dir``. Returns the metadata dict."""
    codec = codec or InkCodec()
    out_dir.mkdir(parents=True, exist_ok=True)
    encoded = {}
    for split in (*TRAIN_SPLITS, *EVAL_SPLITS):
        print(f"encoding {split}", flush=True)
        encoded[split] = encode_split(split, codec, root, workers, limit)

    # The vocabulary comes from training data only; valid/test may hit <unk>.
    vocab = LatexVocab.build(label for split in TRAIN_SPLITS for label in encoded[split][1])

    counts = {}
    for split, (ids, labels, tokens) in encoded.items():
        latex = [np.asarray(vocab.encode(label), dtype=np.int16) for label in labels]
        keep = [
            i
            for i in range(len(ids))
            if len(tokens[i]) <= max_ink_tokens and len(latex[i]) <= max_latex_tokens
        ]
        ink_flat, ink_offsets = _pack([tokens[i] for i in keep], np.int16)
        latex_flat, latex_offsets = _pack([latex[i] for i in keep], np.int16)
        np.savez(
            out_dir / f"{split}.npz",
            ink=ink_flat,
            ink_offsets=ink_offsets,
            latex=latex_flat,
            latex_offsets=latex_offsets,
            ids=np.asarray([ids[i] for i in keep]),
        )
        counts[split] = {"files": len(ids), "kept": len(keep), "ink_tokens": int(len(ink_flat))}
        print(f"  {split}: kept {len(keep)}/{len(ids)}, {len(ink_flat) / 1e6:.1f}M ink tokens", flush=True)

    meta = {
        "codec": codec.to_config(),
        "latex_vocab": vocab.tokens,
        "max_ink_tokens": max_ink_tokens,
        "max_latex_tokens": max_latex_tokens,
        "counts": counts,
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    return meta


def load_meta(prepared_dir: Path) -> tuple[InkCodec, LatexVocab, dict]:
    meta = json.loads((prepared_dir / "meta.json").read_text(encoding="utf-8"))
    return InkCodec.from_config(meta["codec"]), LatexVocab(meta["latex_vocab"]), meta


@dataclass
class TokenSet:
    """Tokenized samples of one or more splits, held in memory."""

    ink: np.ndarray
    ink_offsets: np.ndarray
    latex: np.ndarray
    latex_offsets: np.ndarray
    source: np.ndarray  # HUMAN / SYNTHETIC per sample
    ids: np.ndarray

    def __len__(self) -> int:
        return len(self.source)

    def ink_len(self, i: int) -> int:
        return int(self.ink_offsets[i + 1] - self.ink_offsets[i])

    def ink_lengths(self) -> np.ndarray:
        return np.diff(self.ink_offsets)

    def get(self, i: int) -> tuple[np.ndarray, np.ndarray, int]:
        """``(latex_ids, ink_tokens, source)`` of sample ``i``."""
        a, b = self.latex_offsets[i], self.latex_offsets[i + 1]
        c, d = self.ink_offsets[i], self.ink_offsets[i + 1]
        return self.latex[a:b], self.ink[c:d], int(self.source[i])

    @classmethod
    def load(cls, prepared_dir: Path, splits: tuple[str, ...]) -> "TokenSet":
        ink, latex, source, ids = [], [], [], []
        ink_offsets, latex_offsets = [np.zeros(1, dtype=np.int64)], [np.zeros(1, dtype=np.int64)]
        for split in splits:
            with np.load(prepared_dir / f"{split}.npz") as z:
                ink.append(z["ink"]), latex.append(z["latex"]), ids.append(z["ids"])
                ink_offsets.append(z["ink_offsets"][1:] + ink_offsets[-1][-1])
                latex_offsets.append(z["latex_offsets"][1:] + latex_offsets[-1][-1])
                n = len(z["ids"])
            source.append(np.full(n, SYNTHETIC if split == "synthetic" else HUMAN, dtype=np.int64))
        return cls(
            ink=np.concatenate(ink),
            ink_offsets=np.concatenate(ink_offsets),
            latex=np.concatenate(latex),
            latex_offsets=np.concatenate(latex_offsets),
            source=np.concatenate(source),
            ids=np.concatenate(ids),
        )


def collate(samples: list[tuple[np.ndarray, np.ndarray, int]]) -> dict[str, np.ndarray]:
    """Pad a list of samples into arrays (PAD = 0 for both vocabularies)."""
    latex_len = max(len(s[0]) for s in samples)
    ink_len = max(len(s[1]) for s in samples)
    latex = np.zeros((len(samples), latex_len), dtype=np.int64)
    ink = np.zeros((len(samples), ink_len), dtype=np.int64)
    for row, (lx, tk, _) in enumerate(samples):
        latex[row, : len(lx)] = lx
        ink[row, : len(tk)] = tk
    return {"latex": latex, "ink": ink, "source": np.asarray([s[2] for s in samples], dtype=np.int64)}


class BatchSampler:
    """Yields index batches of similar ink length, capped by padded token count.

    Infinite and reproducible: the stream is a pure function of
    ``(seed, epoch)``, so a resumed run continues with fresh epochs.
    ``synthetic_fraction`` caps the share of synthetic samples per epoch by
    drawing a new random subset each epoch (``None`` = use everything).

    ``max_attention`` is a second budget for the quadratic part of a step:
    ``rows * longest**2`` (the size of one attention matrix per head and
    layer). Activation memory of the longest batches grows with it, so it
    gives long batches fewer rows (``None`` = no limit).
    """

    def __init__(
        self,
        data: TokenSet,
        max_tokens: int = 16384,
        max_batch: int = 256,
        seed: int = 0,
        synthetic_fraction: float | None = None,
        max_attention: int | None = None,
    ):
        self.lengths = data.ink_lengths()
        self.source = data.source
        self.max_tokens = max_tokens
        self.max_batch = max_batch
        self.seed = seed
        self.synthetic_fraction = synthetic_fraction
        self.max_attention = max_attention

    def _fits(self, rows: int, longest: int) -> bool:
        if rows * longest > self.max_tokens:
            return False
        return self.max_attention is None or rows * longest * longest <= self.max_attention

    def epoch_indices(self, epoch: int) -> np.ndarray:
        rng = np.random.default_rng([self.seed, epoch])
        human = np.flatnonzero(self.source == HUMAN)
        synthetic = np.flatnonzero(self.source == SYNTHETIC)
        if self.synthetic_fraction is not None and len(synthetic):
            f = self.synthetic_fraction
            target = int(round(len(human) * f / max(1e-9, 1 - f))) if f < 1 else len(synthetic)
            synthetic = rng.choice(synthetic, size=min(target, len(synthetic)), replace=False)
        return np.concatenate([human, synthetic])

    def epoch_batches(self, epoch: int) -> list[np.ndarray]:
        rng = np.random.default_rng([self.seed, epoch, 1])
        indices = self.epoch_indices(epoch)
        # noisy sort: similar lengths end up together, order differs per epoch
        keys = self.lengths[indices] * rng.uniform(0.9, 1.1, size=len(indices))
        indices = indices[np.argsort(keys, kind="stable")]
        batches, start = [], 0
        while start < len(indices):
            end, longest = start, 0
            while end < len(indices) and end - start < self.max_batch:
                longest_next = max(longest, int(self.lengths[indices[end]]))
                if end > start and not self._fits(end - start + 1, longest_next):
                    break
                longest = longest_next
                end += 1
            batches.append(indices[start:end])
            start = end
        order = rng.permutation(len(batches))
        return [batches[i] for i in order]
