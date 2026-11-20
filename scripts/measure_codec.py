#!/usr/bin/env python3
"""Measure the ink normalization and the token codec on real MathWriting inks.

Two measurements (both read a seeded random sample of InkML files):

    # spread of the scale estimate on synthetic inks (constant true font size,
    # so the p95/p5 ratio is pure estimator noise)
    .venv/bin/python scripts/measure_codec.py scale --n 3000

    # tokens per ink and reconstruction error, previous vs current defaults
    .venv/bin/python scripts/measure_codec.py codec --n 2000

Results are printed and, with ``--json``, written to a file.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from deepcursive import mathwriting  # noqa: E402
from deepcursive.model.inkcode import InkCodec, normalize, stroke_scale  # noqa: E402

# The codec of data/prepared/v1 (defaults until 2026-11-20).
V1_CODEC = InkCodec(step=0.1, levels=(1, 2, 4), jump_lin_bins=60, jump_growth=1.03)


def normalize_v1(strokes):
    """The normalization of data/prepared/v1: plain median, bbox left / vertical centre."""
    strokes = [np.asarray(s, dtype=np.float64) for s in strokes if len(s) > 0]
    pts = np.concatenate(strokes, axis=0)
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    sizes = np.array([float(np.ptp(s, axis=0).max()) for s in strokes])
    diag = float(np.hypot(*(hi - lo)))
    unit = float(np.median(sizes))
    if unit < 0.02 * diag or unit <= 0:
        unit = float(sizes.max()) if sizes.max() > 0 else max(diag, 1.0)
    origin = np.array([lo[0], (lo[1] + hi[1]) / 2])
    return [(s - origin) / unit for s in strokes], unit


def plain_median_scale(strokes) -> float:
    return float(np.median([np.ptp(np.asarray(s, dtype=np.float64), axis=0).max() for s in strokes]))


def sample_inks(split: str, n: int, seed: int):
    paths = mathwriting.list_split(split)
    picked = np.random.default_rng(seed).choice(len(paths), size=min(n, len(paths)), replace=False)
    for i in sorted(picked):
        ink = mathwriting.read_inkml(paths[i])
        strokes = [np.asarray(s, dtype=np.float64) for s in ink.strokes if len(s) > 0]
        if strokes:
            yield strokes


def spread(values) -> float:
    values = np.asarray(values)
    return float(np.percentile(values, 95) / np.percentile(values, 5))


def measure_scale(n: int, seed: int) -> dict:
    plain, filtered = [], []
    for strokes in sample_inks("synthetic", n, seed):
        plain.append(plain_median_scale(strokes))
        filtered.append(stroke_scale(strokes))
    return {
        "split": "synthetic",
        "inks": len(plain),
        "p95_p5_plain_median": round(spread(plain), 3),
        "p95_p5_filtered_median": round(spread(filtered), 3),
    }


def distance_to_polyline(points: np.ndarray, polyline: np.ndarray) -> np.ndarray:
    if len(polyline) == 1:
        return np.linalg.norm(points - polyline[0], axis=1)
    a, b = polyline[:-1], polyline[1:]
    ab = b - a
    denom = np.maximum((ab**2).sum(1), 1e-12)
    out = np.empty(len(points))
    for start in range(0, len(points), 256):  # bounded memory for long strokes
        p = points[start : start + 256]
        t = np.clip(((p[:, None, :] - a[None]) * ab[None]).sum(2) / denom[None], 0, 1)
        proj = a[None] + t[..., None] * ab[None]
        out[start : start + 256] = np.linalg.norm(p[:, None, :] - proj, axis=2).min(1)
    return out


def codec_stats(inks, normalizer, codec: InkCodec, max_tokens: int = 1024) -> dict:
    lengths, errors = [], []
    for strokes in inks:
        normalized, _ = normalizer(strokes)
        tokens = codec.encode(normalized)
        lengths.append(len(tokens))
        decoded = codec.decode(tokens)
        assert len(decoded) == len(normalized)
        for original, restored in zip(normalized, decoded):
            errors.append(distance_to_polyline(original, restored.astype(np.float64)))
    lengths, errors = np.asarray(lengths), np.concatenate(errors)
    return {
        "vocab_size": codec.vocab_size,
        "tokens_mean": round(float(lengths.mean()), 1),
        "tokens_p50": int(np.percentile(lengths, 50)),
        "tokens_p99": int(np.percentile(lengths, 99)),
        "tokens_max": int(lengths.max()),
        f"share_over_{max_tokens}": round(float((lengths > max_tokens).mean()), 5),
        "error_mean": round(float(errors.mean()), 4),
        "error_p99": round(float(np.percentile(errors, 99)), 4),
        "error_max": round(float(errors.max()), 4),
    }


def measure_codec(n: int, seed: int) -> dict:
    inks = list(sample_inks("train", n, seed))
    return {
        "split": "train",
        "inks": len(inks),
        "v1 (old normalize, old codec)": codec_stats(inks, normalize_v1, V1_CODEC),
        "new normalize, old codec": codec_stats(inks, normalize, V1_CODEC),
        "v2 (new normalize, new codec)": codec_stats(inks, normalize, InkCodec()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("what", choices=["scale", "codec"])
    parser.add_argument("--n", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--json", type=Path, default=None)
    args = parser.parse_args()
    result = measure_scale(args.n, args.seed) if args.what == "scale" else measure_codec(args.n, args.seed)
    text = json.dumps(result, indent=2)
    print(text)
    if args.json:
        args.json.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
