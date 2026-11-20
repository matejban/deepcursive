"""Prepared (tokenized) MathWriting data for the formula model.

``prepare_all`` reads the InkML files once and writes compact arrays:

    <out>/meta.json           codec config, LaTeX vocabulary, counts, epoch sizes
    <out>/<split>.npz         ink tokens + LaTeX ids (concatenated, with offsets)
    <out>/train_aug.npz       K augmented token sequences per kept train ink
                              (row i * K + v - 1 = variant v of sample i)

Everything here is derived from MathWriting (CC BY-NC-SA 4.0): keep it under
the data directory, never in the repository.
"""

from __future__ import annotations

import hashlib
import json
import math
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
AUGMENTED_SPLITS = ("train",)  # never valid / test / synthetic / symbols
_CHUNK = 400


@dataclass(frozen=True)
class Augment:
    """Offline augmentation of human inks: ``k`` extra variants per ink.

    Each variant is a random affine map of the *normalized* points (model
    units, origin at the first point), applied before encoding. Normalizing
    first matters: ``normalize`` divides out any uniform scale, so a scale
    applied to the raw points would have no effect at all.
    """

    k: int = 3
    seed: int = 0
    scale: float = 0.12  # uniform scale in [1 - scale, 1 + scale]
    shear: float = 0.15  # x += shear * y, shear in [-shear, shear]
    rotation_deg: float = 3.0
    aspect: float = 0.08  # x scale in [1 - aspect, 1 + aspect] on top of the uniform scale

    def to_config(self) -> dict:
        return {f: getattr(self, f) for f in self.__dataclass_fields__}

    def matrix(self, sample_id: str, variant: int) -> np.ndarray:
        """2x2 map of variant ``variant`` (1..k) of ``sample_id``; a pure
        function of (sample id, variant, seed)."""
        digest = int.from_bytes(hashlib.blake2b(sample_id.encode(), digest_size=8).digest(), "little")
        rng = np.random.default_rng([self.seed, variant, digest])
        s = 1 + rng.uniform(-self.scale, self.scale)
        a = 1 + rng.uniform(-self.aspect, self.aspect)
        k = rng.uniform(-self.shear, self.shear)
        t = math.radians(rng.uniform(-self.rotation_deg, self.rotation_deg))
        rotation = np.array([[math.cos(t), -math.sin(t)], [math.sin(t), math.cos(t)]])
        shear = np.array([[1.0, k], [0.0, 1.0]])
        return rotation @ shear @ np.diag([s * a, s])

    def apply(self, strokes: list[np.ndarray], sample_id: str, variant: int) -> list[np.ndarray]:
        m = self.matrix(sample_id, variant).T
        return [s @ m for s in strokes]


def _encode_files(job: tuple[list[str], dict, dict | None]) -> list[tuple[str, str, list[np.ndarray]]]:
    """``(id, label, [tokens of the original, tokens of variant 1..k])`` per file."""
    paths, codec_config, augment_config = job
    codec = InkCodec.from_config(codec_config)
    augment = Augment(**augment_config) if augment_config else None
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
        sample_id = Path(path).stem
        variants = [codec.encode(strokes)]
        if augment is not None:
            variants += [codec.encode(augment.apply(strokes, sample_id, v)) for v in range(1, augment.k + 1)]
        rows.append((sample_id, label, variants))
    return rows


def encode_split(
    split: str,
    codec: InkCodec,
    root: Path | None = None,
    workers: int = 0,
    limit: int | None = None,
    augment: Augment | None = None,
) -> tuple[list[str], list[str], list[list[np.ndarray]]]:
    """Tokenize every ink of a split. Returns ``(ids, labels, variants)`` where
    ``variants[i]`` is ``[original tokens, variant 1, ..., variant k]``
    (just the original without ``augment``)."""
    paths = [str(p) for p in mathwriting.list_split(split, root)]
    if limit:
        paths = paths[:limit]
    augment_config = augment.to_config() if augment else None
    jobs = [(paths[i : i + _CHUNK], codec.to_config(), augment_config) for i in range(0, len(paths), _CHUNK)]
    ids: list[str] = []
    labels: list[str] = []
    tokens: list[list[np.ndarray]] = []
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
    augment: Augment | None = Augment(),
) -> dict:
    """Tokenize all splits into ``out_dir``. Returns the metadata dict.

    ``augment`` (``None`` = off) adds ``augment.k`` variants of every train
    ink in ``train_aug.npz``. A train ink is kept only if the original and
    all variants fit ``max_ink_tokens``."""
    codec = codec or InkCodec()
    if augment is not None and augment.k < 1:
        augment = None
    out_dir.mkdir(parents=True, exist_ok=True)
    encoded = {}
    for split in (*TRAIN_SPLITS, *EVAL_SPLITS):
        print(f"encoding {split}", flush=True)
        split_augment = augment if split in AUGMENTED_SPLITS else None
        encoded[split] = encode_split(split, codec, root, workers, limit, split_augment)

    # The vocabulary comes from training data only; valid/test may hit <unk>.
    vocab = LatexVocab.build(label for split in TRAIN_SPLITS for label in encoded[split][1])

    counts = {}
    for split, (ids, labels, tokens) in encoded.items():
        latex = [np.asarray(vocab.encode(label), dtype=np.int16) for label in labels]
        keep = [
            i
            for i in range(len(ids))
            if max(len(t) for t in tokens[i]) <= max_ink_tokens and len(latex[i]) <= max_latex_tokens
        ]
        ink_flat, ink_offsets = _pack([tokens[i][0] for i in keep], np.int16)
        latex_flat, latex_offsets = _pack([latex[i] for i in keep], np.int16)
        np.savez(
            out_dir / f"{split}.npz",
            ink=ink_flat,
            ink_offsets=ink_offsets,
            latex=latex_flat,
            latex_offsets=latex_offsets,
            ids=np.asarray([ids[i] for i in keep]),
        )
        counts[split] = {
            "files": len(ids),
            "kept": len(keep),
            "dropped": len(ids) - len(keep),
            "ink_tokens": int(len(ink_flat)),
        }
        if split in AUGMENTED_SPLITS and augment is not None:
            aug_flat, aug_offsets = _pack([t for i in keep for t in tokens[i][1:]], np.int16)
            np.savez(out_dir / f"{split}_aug.npz", ink=aug_flat, ink_offsets=aug_offsets, k=augment.k)
            counts[split]["augmented_ink_tokens"] = int(len(aug_flat))
        elif split in AUGMENTED_SPLITS:
            (out_dir / f"{split}_aug.npz").unlink(missing_ok=True)  # stale variants of an earlier run
        print(f"  {split}: kept {len(keep)}/{len(ids)}, {len(ink_flat) / 1e6:.1f}M ink tokens", flush=True)

    meta = {
        "codec": codec.to_config(),
        "latex_vocab": vocab.tokens,
        "max_ink_tokens": max_ink_tokens,
        "max_latex_tokens": max_latex_tokens,
        "augment": augment.to_config() if augment else None,
        "counts": counts,
    }
    meta["epochs"] = epoch_summary(out_dir)
    (out_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    return meta


def epoch_summary(prepared_dir: Path, max_tokens: int = 16384, max_batch: int = 256, seed: int = 0) -> dict:
    """Tokens and optimizer steps per epoch (epoch 0, trainer defaults) for
    human data only and for human + 40 % synthetic."""
    out = {}
    for name, splits, fraction in (
        ("human_only", ("train", "symbols"), None),
        ("mixed_0.4", ("train", "symbols", "synthetic"), 0.4),
    ):
        data = TokenSet.load(prepared_dir, splits)
        sampler = BatchSampler(data, max_tokens=max_tokens, max_batch=max_batch, seed=seed, synthetic_fraction=fraction)
        batches = sampler.epoch_batches(0)
        rows = np.concatenate(batches)
        lengths = data.ink_lengths()[rows]
        human = data.source_of_rows(rows) == HUMAN
        out[name] = {
            "samples": int(len(rows)),
            "tokens_m": round(float(lengths.sum()) / 1e6, 2),
            "human_tokens_m": round(float(lengths[human].sum()) / 1e6, 2),
            "synthetic_tokens_m": round(float(lengths[~human].sum()) / 1e6, 2),
            "steps": len(batches),
            "tokens_per_step": round(float(lengths.sum()) / len(batches)),
        }
    out["sampler"] = {"max_tokens": max_tokens, "max_batch": max_batch, "seed": seed, "epoch": 0}
    return out


def load_meta(prepared_dir: Path) -> tuple[InkCodec, LatexVocab, dict]:
    meta = json.loads((prepared_dir / "meta.json").read_text(encoding="utf-8"))
    return InkCodec.from_config(meta["codec"]), LatexVocab(meta["latex_vocab"]), meta


@dataclass
class TokenSet:
    """Tokenized samples of one or more splits, held in memory.

    Rows ``0 .. len(self) - 1`` are the samples. With augmentation, more rows
    follow: ``variants[i, v - 1]`` is the row of variant ``v`` of sample
    ``i`` (-1 = none). ``get``, ``ink_len`` and ``ink_lengths`` work on rows;
    ``source`` and ``ids`` describe the samples.
    """

    ink: np.ndarray
    ink_offsets: np.ndarray
    latex: np.ndarray
    latex_offsets: np.ndarray
    source: np.ndarray  # HUMAN / SYNTHETIC per sample
    ids: np.ndarray
    variants: np.ndarray | None = None  # (samples, k) rows of augmented variants, -1 = none
    row_latex: np.ndarray | None = None  # sample whose LaTeX each extra row uses

    def __len__(self) -> int:
        return len(self.source)

    @property
    def n_variants(self) -> int:
        return 0 if self.variants is None else self.variants.shape[1]

    def _sample_of_row(self, row: int) -> int:
        return row if row < len(self.source) else int(self.row_latex[row - len(self.source)])

    def source_of_rows(self, rows: np.ndarray) -> np.ndarray:
        rows = np.asarray(rows)
        samples = np.where(rows < len(self.source), rows, 0)
        if self.row_latex is not None:
            extra = rows >= len(self.source)
            samples[extra] = self.row_latex[rows[extra] - len(self.source)]
        return self.source[samples]

    def ink_len(self, i: int) -> int:
        return int(self.ink_offsets[i + 1] - self.ink_offsets[i])

    def ink_lengths(self) -> np.ndarray:
        return np.diff(self.ink_offsets)

    def get(self, row: int) -> tuple[np.ndarray, np.ndarray, int]:
        """``(latex_ids, ink_tokens, source)`` of row ``row`` (a sample or a variant)."""
        i = self._sample_of_row(row)
        a, b = self.latex_offsets[i], self.latex_offsets[i + 1]
        c, d = self.ink_offsets[row], self.ink_offsets[row + 1]
        return self.latex[a:b], self.ink[c:d], int(self.source[i])

    @classmethod
    def load(cls, prepared_dir: Path, splits: tuple[str, ...], augmented: bool = True) -> "TokenSet":
        """Load splits; with ``augmented`` also the stored variants of
        augmented splits (when the prepared directory has them)."""
        prepared_dir = Path(prepared_dir)
        ink, latex, source, ids = [], [], [], []
        ink_offsets, latex_offsets = [np.zeros(1, dtype=np.int64)], [np.zeros(1, dtype=np.int64)]
        extra = []  # (first sample index, k, ink, offsets) per augmented split
        n_samples = 0
        for split in splits:
            with np.load(prepared_dir / f"{split}.npz") as z:
                ink.append(z["ink"]), latex.append(z["latex"]), ids.append(z["ids"])
                ink_offsets.append(z["ink_offsets"][1:] + ink_offsets[-1][-1])
                latex_offsets.append(z["latex_offsets"][1:] + latex_offsets[-1][-1])
                n = len(z["ids"])
            source.append(np.full(n, SYNTHETIC if split == "synthetic" else HUMAN, dtype=np.int64))
            aug_path = prepared_dir / f"{split}_aug.npz"
            if augmented and split in AUGMENTED_SPLITS and aug_path.exists():
                with np.load(aug_path) as z:
                    extra.append((n_samples, int(z["k"]), z["ink"], z["ink_offsets"]))
            n_samples += n
        variants = row_latex = None
        if extra:
            k = max(e[1] for e in extra)
            variants = np.full((n_samples, k), -1, dtype=np.int64)
            row_latex = []
            next_row = n_samples
            for first, k_split, aug_ink, aug_offsets in extra:
                n_rows = len(aug_offsets) - 1
                samples = first + np.arange(n_rows) // k_split
                variants[samples, np.arange(n_rows) % k_split] = next_row + np.arange(n_rows)
                row_latex.append(samples)
                ink.append(aug_ink)
                ink_offsets.append(aug_offsets[1:] + ink_offsets[-1][-1])
                next_row += n_rows
            row_latex = np.concatenate(row_latex)
        return cls(
            ink=np.concatenate(ink),
            ink_offsets=np.concatenate(ink_offsets),
            latex=np.concatenate(latex),
            latex_offsets=np.concatenate(latex_offsets),
            source=np.concatenate(source),
            ids=np.concatenate(ids),
            variants=variants,
            row_latex=row_latex,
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

    Augmented data (``TokenSet.variants``): each epoch every sample with
    variants contributes exactly one of its ``1 + k`` versions, so the epoch
    size does not change. The version cycles: ``(offset[i] + epoch) % (1 + k)``
    with a per-sample offset drawn from ``seed``, so every version is used
    once in any ``1 + k`` consecutive epochs. ``augmented=False`` always
    uses the original. Batches hold *row* indices (see ``TokenSet``).
    """

    def __init__(
        self,
        data: TokenSet,
        max_tokens: int = 16384,
        max_batch: int = 256,
        seed: int = 0,
        synthetic_fraction: float | None = None,
        max_attention: int | None = None,
        augmented: bool = True,
    ):
        self.lengths = data.ink_lengths()
        self.source = data.source
        self.variants = data.variants if augmented else None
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

    def epoch_rows(self, epoch: int) -> np.ndarray:
        """Rows of this epoch: ``epoch_indices`` with each sample replaced by
        the version (original or variant) it uses this epoch."""
        indices = self.epoch_indices(epoch)
        if self.variants is None:
            return indices
        k = self.variants.shape[1]
        offset = np.random.default_rng([self.seed, 2]).integers(0, k + 1, size=len(self.variants))
        version = (offset[indices] + epoch) % (k + 1)
        rows = indices.copy()
        use = version > 0
        variant_rows = self.variants[indices[use], version[use] - 1]
        rows[use] = np.where(variant_rows >= 0, variant_rows, indices[use])
        return rows

    def epoch_batches(self, epoch: int) -> list[np.ndarray]:
        rng = np.random.default_rng([self.seed, epoch, 1])
        indices = self.epoch_rows(epoch)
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
