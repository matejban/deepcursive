"""Fixed stratified evaluation sets (identifiers + length quartiles only).

Dataset samples are stratified into four length quartiles (``q1``..``q4``)
based on token count under :func:`deepcursive.model.latex_tokens.tokenize` of
MathWriting ``normalizedLabel``. Only sample IDs and quartile labels are stored
in repository files (``eval/formula_devset.txt``, ``eval/formula_valset_1000.txt``,
``eval/formula_testset.txt``).
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
import math
from pathlib import Path

import numpy as np

from .. import mathwriting
from ..model.latex_tokens import tokenize

QUARTILES: tuple[str, ...] = ("q1", "q2", "q3", "q4")
SHORT_QUARTILES: frozenset[str] = frozenset({"q1", "q2"})


@dataclass(frozen=True)
class EvalItem:
    """One formula identifier in an evaluation set."""

    sample_id: str
    quartile: str


@dataclass(frozen=True)
class QuartileSpec:
    """Boundaries and pool statistics for one length quartile."""

    quartile: str
    min_tokens: int
    max_tokens: int
    pool_size: int
    selected: int


@dataclass
class EvalSet:
    """A stratified evaluation set loaded from or ready to write to disk."""

    items: list[EvalItem]
    split: str | None = None
    seed: int | None = None
    quartile_mode: str = "quantile"
    quartiles: list[QuartileSpec] = field(default_factory=list)
    headers: dict[str, str] = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.items)


def _measure_split_lengths(split: str, root: Path | None = None) -> list[tuple[str, int]]:
    """Return ``(sample_id, token_len)`` sorted by ``sample_id`` for every file in ``split``."""
    rows: list[tuple[str, int]] = []
    for sample_id, ink in mathwriting.iter_split(split, root=root):
        label = mathwriting.label_of(ink)
        rows.append((sample_id, len(tokenize(label))))
    rows.sort(key=lambda pair: pair[0])
    return rows


def _partition_quartiles(
    rows: list[tuple[str, int]],
    per_quartile: int,
    *,
    excluded: frozenset[str] = frozenset(),
) -> tuple[list[list[tuple[str, int]]], list[list[tuple[str, int]]], str]:
    """Split ``(sample_id, length)`` pairs into 4 length quartiles.

    Quartile thresholds (q25, q50, q75) are always computed over the full
    ``rows`` of the split so that subsets excluding a holdout set (such as the
    devset) share the exact same length boundaries. ``excluded`` IDs are
    filtered out of each bucket only after partitioning. Falls back to
    equal-rank 4-way partitioning on heavily tied toy splits.
    """
    n = len(rows)
    eligible_n = n if not excluded else sum(1 for sid, _ in rows if sid not in excluded)
    if eligible_n < 4 * per_quartile:
        raise ValueError(
            f"Split has only {eligible_n} eligible samples, need at least {4 * per_quartile} "
            f"({per_quartile} per quartile)."
        )

    lengths = np.asarray([length for _, length in rows], dtype=np.int64)
    q25, q50, q75 = np.quantile(lengths, [0.25, 0.50, 0.75])
    b1, b2, b3 = int(math.floor(q25)), int(math.floor(q50)), int(math.floor(q75))

    buckets: list[list[tuple[str, int]]] = [[], [], [], []]
    for item in rows:
        length = item[1]
        if length <= b1:
            buckets[0].append(item)
        elif length <= b2:
            buckets[1].append(item)
        elif length <= b3:
            buckets[2].append(item)
        else:
            buckets[3].append(item)

    full_buckets = [sorted(b, key=lambda pair: pair[0]) for b in buckets]
    elig_buckets = (
        full_buckets
        if not excluded
        else [[pair for pair in b if pair[0] not in excluded] for b in full_buckets]
    )

    if b1 < b2 < b3 and all(len(b) >= per_quartile for b in full_buckets):
        if all(len(b) >= per_quartile for b in elig_buckets):
            return full_buckets, elig_buckets, "quantile"
        raise ValueError(
            f"Cannot select {per_quartile} per quartile after excluding {len(excluded)} IDs "
            f"(eligible quartile sizes: {[len(b) for b in elig_buckets]})."
        )

    # Degenerate ties (typically only in tiny synthetic test splits): rank-partition.
    by_len = sorted(rows, key=lambda pair: (pair[1], pair[0]))
    cuts = [0, n // 4, (2 * n) // 4, (3 * n) // 4, n]
    full_rank = [
        sorted(by_len[cuts[i] : cuts[i + 1]], key=lambda pair: pair[0]) for i in range(4)
    ]
    elig_rank = (
        full_rank
        if not excluded
        else [[pair for pair in b if pair[0] not in excluded] for b in full_rank]
    )
    if any(len(b) < per_quartile for b in elig_rank):
        raise ValueError(
            f"Cannot select {per_quartile} per quartile from {eligible_n} eligible samples "
            f"(bucket sizes: {[len(b) for b in elig_rank]})."
        )
    return full_rank, elig_rank, "rank"


def build_eval_set(
    split: str,
    *,
    per_quartile: int,
    seed: int = 0,
    root: Path | None = None,
    exclude_ids: Iterable[str] | None = None,
) -> EvalSet:
    """Deterministically sample ``per_quartile`` formulas from each length quartile.

    When ``exclude_ids`` is provided, quartile boundaries are computed over the
    entire ``split`` first and excluded sample IDs are removed from each
    quartile pool before sampling.
    """
    if per_quartile < 1:
        raise ValueError(f"per_quartile must be >= 1, got {per_quartile}")

    excluded = frozenset(exclude_ids) if exclude_ids is not None else frozenset()
    rows = _measure_split_lengths(split, root=root)
    full_buckets, elig_buckets, mode = _partition_quartiles(
        rows, per_quartile, excluded=excluded
    )

    rng = np.random.default_rng(seed)
    chosen_per_q: list[list[EvalItem]] = []
    specs: list[QuartileSpec] = []
    for q_name, full_bucket, elig_bucket in zip(QUARTILES, full_buckets, elig_buckets):
        indices = rng.choice(len(elig_bucket), size=per_quartile, replace=False)
        selected_ids = sorted(elig_bucket[int(i)][0] for i in indices)
        chosen_per_q.append([EvalItem(sample_id=sid, quartile=q_name) for sid in selected_ids])
        full_lens = [length for _, length in full_bucket]
        specs.append(
            QuartileSpec(
                quartile=q_name,
                min_tokens=min(full_lens),
                max_tokens=max(full_lens),
                pool_size=len(elig_bucket),
                selected=per_quartile,
            )
        )

    # Interleave q1, q2, q3, q4 round-robin so ``--limit N`` samples all quartiles evenly.
    items: list[EvalItem] = []
    for idx in range(per_quartile):
        for q_list in chosen_per_q:
            items.append(q_list[idx])

    headers = {
        "split": split,
        "seed": str(seed),
        "per_quartile": str(per_quartile),
        "total": str(len(items)),
        "length_metric": "len(deepcursive.model.latex_tokens.tokenize(normalizedLabel))",
        "quartile_mode": mode,
        "ordering": "round-robin across q1..q4 (sorted by sample_id within each quartile)",
    }
    if excluded:
        headers["excluded"] = str(len(excluded))
    for spec in specs:
        headers[spec.quartile] = (
            f"tokens {spec.min_tokens}..{spec.max_tokens} "
            f"(pool={spec.pool_size}, selected={spec.selected})"
        )

    return EvalSet(
        items=items,
        split=split,
        seed=seed,
        quartile_mode=mode,
        quartiles=specs,
        headers=headers,
    )


def format_eval_set(eval_set: EvalSet) -> str:
    """Serialize an :class:`EvalSet` to comment-headed ``id<TAB>quartile`` text."""
    lines = ["# DeepCursive formula evaluation set (sample IDs only; no MathWriting data)"]
    for key, val in eval_set.headers.items():
        lines.append(f"# {key}: {val}")
    for item in eval_set.items:
        lines.append(f"{item.sample_id}\t{item.quartile}")
    return "\n".join(lines) + "\n"


def write_eval_set(eval_set: EvalSet, path: str | Path) -> Path:
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(format_eval_set(eval_set), encoding="utf-8")
    return dest


def load_eval_set(path: str | Path) -> EvalSet:
    """Read an evaluation set file written by :func:`write_eval_set`."""
    src = Path(path)
    headers: dict[str, str] = {}
    items: list[EvalItem] = []
    seen: set[str] = set()
    for lineno, raw in enumerate(src.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw.strip()
        if not line:
            continue
        if line.startswith("#"):
            body = line[1:].strip()
            if ":" in body:
                key, val = body.split(":", 1)
                headers[key.strip()] = val.strip()
            continue
        parts = line.split("\t")
        if len(parts) != 2:
            raise ValueError(f"{src}:{lineno}: expected 'sample_id<TAB>quartile', got {raw!r}")
        sample_id, quartile = parts[0].strip(), parts[1].strip()
        if not sample_id:
            raise ValueError(f"{src}:{lineno}: empty sample_id")
        if quartile not in QUARTILES:
            raise ValueError(f"{src}:{lineno}: invalid quartile {quartile!r}, expected {QUARTILES}")
        if sample_id in seen:
            raise ValueError(f"{src}:{lineno}: duplicate sample_id {sample_id!r}")
        seen.add(sample_id)
        items.append(EvalItem(sample_id=sample_id, quartile=quartile))

    seed_val: int | None = None
    if "seed" in headers:
        try:
            seed_val = int(headers["seed"])
        except ValueError:
            seed_val = None
    return EvalSet(
        items=items,
        split=headers.get("split"),
        seed=seed_val,
        quartile_mode=headers.get("quartile_mode", "quantile"),
        headers=headers,
    )
