"""Pilot evaluation controls, bootstrap CIs, dataset overlap diagnostics, and extended gate.

This module operates purely on saved ``results.json`` files written by
``scripts/eval_legibility.py`` (and optional local MathWriting splits for
seen/unseen and synthetic-only token checks). It never invokes a formula
recognizer judge or a neural model.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass
import hashlib
import html
import json
import math
import os
from pathlib import Path
import re
from typing import Any

import numpy as np

from .. import mathwriting
from ..latexnorm import canonicalize
from ..model.latex_tokens import tokenize
from ..paths import data_dir, mathwriting_dir
from .metrics import (
    OUTCOME_LABELS_HR,
    PilotGateDecision,
    evaluate_pilot_gate,
    is_model_system,
    token_edit_ops,
)
from .sets import QUARTILES, SHORT_QUARTILES

CACHE_VERSION = 1
_LATEXNORM_PATH = Path(__file__).resolve().parents[1] / "latexnorm.py"

_NORM_LABEL_RE = re.compile(
    r"""<annotation\s+type=(["'])normalizedLabel\1>(.*?)</annotation>""",
    re.DOTALL,
)
_RAW_LABEL_RE = re.compile(
    r"""<annotation\s+type=(["'])label\1>(.*?)</annotation>""",
    re.DOTALL,
)


# ---------------------------------------------------------------------------
# Loading & validating saved results.json files
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SampleRecord:
    """Validated per-formula evaluation record rescored from raw fields."""

    sample_id: str
    quartile: str
    supported: bool
    ref_raw: str
    ref_canon: str | None = None
    pred_canon: str | None = None
    ref_tokens: int = 0
    edits: int = 0
    exact: bool = False
    finished: bool | None = None
    pred_raw: str | None = None
    substitutions: int = 0
    deletions: int = 0
    insertions: int = 0
    penalized: bool = False

    @property
    def in_metrics(self) -> bool:
        """Whether this sample contributes to CER, finished rate, controls, and bootstrap."""
        return self.supported or self.penalized


def load_results_json(path: str | Path) -> dict[str, Any]:
    """Load and validate the top-level structure of an ``eval_legibility.py`` results file."""
    src = Path(path)
    if not src.is_file():
        raise FileNotFoundError(f"Results file not found: {src}")
    try:
        data = json.loads(src.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in {src}: {exc}") from exc
    if not isinstance(data, dict) or not isinstance(data.get("systems"), dict):
        raise ValueError(f"{src}: expected a JSON object with a 'systems' dictionary")
    return data


def extract_system_samples(
    system_data: dict[str, Any],
    *,
    system_name: str = "",
    penalize_unsupported: bool | None = None,
) -> list[SampleRecord]:
    """Parse and rescore sample records for one system strictly from raw fields.

    Canonicalization, tokenization, edit ops (substitutions/deletions/insertions),
    exact match, and EOS completion are always recomputed from ``ref_raw``,
    ``pred_raw``, ``supported``, and ``finished`` using the current
    :func:`deepcursive.latexnorm.canonicalize`, ignoring any cached ``ref_canon``,
    ``pred_canon``, ``ref_tokens``, ``edits``, or ``exact`` stored in ``results.json``.

    When ``penalize_unsupported`` is True (default for ``model`` / ``model_*``),
    unsupported formulas are retained in metrics as unfinished (``finished=False``)
    with CER = 1 (all reference tokens counted as deletions, ``pred_canon=""``).
    """
    raw_samples = system_data.get("samples")
    if not isinstance(raw_samples, list):
        raise ValueError(f"System {system_name!r}: missing or invalid 'samples' list")

    should_penalize = (
        is_model_system(system_name) if penalize_unsupported is None else bool(penalize_unsupported)
    )

    records: list[SampleRecord] = []
    for idx, entry in enumerate(raw_samples):
        if not isinstance(entry, dict):
            raise ValueError(f"System {system_name!r}: sample[{idx}] is not a dict")
        sid = entry.get("id")
        quartile = entry.get("quartile")
        if not isinstance(sid, str) or not sid:
            raise ValueError(f"System {system_name!r}: sample[{idx}] missing string 'id'")
        if not isinstance(quartile, str) or not quartile:
            raise ValueError(f"System {system_name!r}: sample {sid!r} missing string 'quartile'")

        supported = bool(entry.get("supported", True))
        if "ref_raw" in entry and entry["ref_raw"] is not None:
            ref_raw = entry["ref_raw"]
        else:
            ref_raw = entry.get("ref_canon")
            if ref_raw is None:
                ref_raw = ""
        if not isinstance(ref_raw, str):
            raise ValueError(f"System {system_name!r}: sample {sid!r} has non-string 'ref_raw'")

        ref_canon = canonicalize(ref_raw)
        ref_toks = tokenize(ref_canon)
        ref_tokens = len(ref_toks)

        if not supported:
            if should_penalize:
                records.append(
                    SampleRecord(
                        sample_id=sid,
                        quartile=quartile,
                        supported=False,
                        ref_raw=ref_raw,
                        ref_canon=ref_canon,
                        pred_canon="",
                        ref_tokens=ref_tokens,
                        edits=ref_tokens,
                        exact=False,
                        finished=False,
                        pred_raw="",
                        substitutions=0,
                        deletions=ref_tokens,
                        insertions=0,
                        penalized=True,
                    )
                )
            else:
                records.append(
                    SampleRecord(
                        sample_id=sid,
                        quartile=quartile,
                        supported=False,
                        ref_raw=ref_raw,
                        ref_canon=ref_canon,
                        ref_tokens=ref_tokens,
                    )
                )
            continue

        if "pred_raw" in entry and entry["pred_raw"] is not None:
            pred_raw_val = entry["pred_raw"]
            if not isinstance(pred_raw_val, str):
                raise ValueError(f"System {system_name!r}: sample {sid!r} has non-string 'pred_raw'")
            pred_source = pred_raw_val
        elif "pred_canon" in entry and entry["pred_canon"] is not None:
            pred_canon_val = entry["pred_canon"]
            if not isinstance(pred_canon_val, str):
                raise ValueError(f"System {system_name!r}: sample {sid!r} has non-string 'pred_canon'")
            pred_raw_val = None
            pred_source = pred_canon_val
        else:
            raise ValueError(
                f"System {system_name!r}: supported sample {sid!r} missing 'pred_raw'/'pred_canon'"
            )

        pred_canon = canonicalize(pred_source)
        pred_toks = tokenize(pred_canon)
        ops = token_edit_ops(ref_toks, pred_toks)

        finished_raw = entry.get("finished")
        finished = None if finished_raw is None else bool(finished_raw)

        records.append(
            SampleRecord(
                sample_id=sid,
                quartile=quartile,
                supported=True,
                ref_raw=ref_raw,
                ref_canon=ref_canon,
                pred_canon=pred_canon,
                ref_tokens=ref_tokens,
                edits=ops.distance,
                exact=(ops.distance == 0),
                finished=finished,
                pred_raw=pred_raw_val,
                substitutions=ops.substitutions,
                deletions=ops.deletions,
                insertions=ops.insertions,
                penalized=False,
            )
        )
    return records


def validate_matching_formula_ids(
    records_a: Sequence[SampleRecord],
    records_b: Sequence[SampleRecord],
    *,
    label_a: str,
    label_b: str,
) -> None:
    """Verify two sample lists cover the exact same set of formula IDs and quartiles."""
    map_a: dict[str, str] = {}
    for r in records_a:
        if r.sample_id in map_a:
            raise ValueError(f"{label_a}: duplicate sample id {r.sample_id!r}")
        map_a[r.sample_id] = r.quartile
    map_b: dict[str, str] = {}
    for r in records_b:
        if r.sample_id in map_b:
            raise ValueError(f"{label_b}: duplicate sample id {r.sample_id!r}")
        map_b[r.sample_id] = r.quartile

    only_a = sorted(map_a.keys() - map_b.keys())
    only_b = sorted(map_b.keys() - map_a.keys())
    if only_a or only_b:
        parts: list[str] = []
        if only_a:
            preview = ", ".join(only_a[:5])
            parts.append(f"{len(only_a)} only in {label_a} (e.g. {preview})")
        if only_b:
            preview = ", ".join(only_b[:5])
            parts.append(f"{len(only_b)} only in {label_b} (e.g. {preview})")
        raise ValueError(
            f"Formula set mismatch between {label_a} ({len(map_a)}) and {label_b} ({len(map_b)}): "
            + "; ".join(parts)
        )

    q_mismatch = [sid for sid in sorted(map_a) if map_a[sid] != map_b[sid]]
    if q_mismatch:
        preview = ", ".join(f"{sid} ({map_a[sid]} vs {map_b[sid]})" for sid in q_mismatch[:5])
        raise ValueError(
            f"Quartile mismatch between {label_a} and {label_b} on {len(q_mismatch)} formula(s): {preview}"
        )


def extract_supported_samples(
    system_data: dict[str, Any],
    *,
    system_name: str = "",
) -> list[SampleRecord]:
    """Return only supported :class:`SampleRecord` entries for one system."""
    return [r for r in extract_system_samples(system_data, system_name=system_name) if r.supported]


def extract_eval_formulas(results: dict[str, Any]) -> list[tuple[str, str, str]]:
    """Return unique ``(sample_id, quartile, ref_raw)`` across all formulas in ``results``."""
    systems = results.get("systems") or {}
    for name, sdata in systems.items():
        if not isinstance(sdata, dict):
            continue
        if not sdata.get("available", True):
            continue
        samples = sdata.get("samples")
        if isinstance(samples, list) and samples:
            parsed = extract_system_samples(sdata, system_name=name)
            seen: set[str] = set()
            out: list[tuple[str, str, str]] = []
            for rec in parsed:
                if rec.sample_id not in seen:
                    seen.add(rec.sample_id)
                    out.append((rec.sample_id, rec.quartile, rec.ref_raw))
            return out
    return []


# ---------------------------------------------------------------------------
# Basic subset aggregation & completion rate helpers
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BasicMetrics:
    """Micro-CER, error breakdown, and ExpRate over a list of scored samples."""

    count: int
    ref_tokens: int
    edits: int
    cer: float | None
    exact: int
    exprate: float | None
    substitutions: int = 0
    deletions: int = 0
    insertions: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_basic_metrics(samples: Sequence[SampleRecord]) -> BasicMetrics:
    """Compute micro-CER, S/D/I counts, and ExpRate over scored ``samples``."""
    n = len(samples)
    if n == 0:
        return BasicMetrics(
            count=0,
            ref_tokens=0,
            edits=0,
            cer=None,
            exact=0,
            exprate=None,
            substitutions=0,
            deletions=0,
            insertions=0,
        )
    ref_tokens = sum(s.ref_tokens for s in samples)
    edits = sum(s.edits for s in samples)
    subs = sum(s.substitutions for s in samples)
    dels = sum(s.deletions for s in samples)
    ins = sum(s.insertions for s in samples)
    exact = sum(1 for s in samples if s.exact)
    cer = 0.0 if (ref_tokens == 0 and edits == 0) else edits / max(ref_tokens, 1)
    return BasicMetrics(
        count=n,
        ref_tokens=ref_tokens,
        edits=edits,
        cer=cer,
        exact=exact,
        exprate=exact / n,
        substitutions=subs,
        deletions=dels,
        insertions=ins,
    )


def filter_short(samples: Sequence[SampleRecord]) -> list[SampleRecord]:
    """Return samples belonging to short quartiles (``q1`` + ``q2``)."""
    return [s for s in samples if s.quartile in SHORT_QUARTILES]


def compute_finished_stats(
    samples: Sequence[SampleRecord],
) -> tuple[int | None, int | None, float | None]:
    """Return ``(finished_count, total_with_flag, finished_rate)`` over ``samples``."""
    flags = [s.finished for s in samples if s.finished is not None]
    if not flags:
        return None, None, None
    done = sum(1 for flag in flags if flag)
    return done, len(flags), done / len(flags)


# ---------------------------------------------------------------------------
# (a) Shuffled-label control (within-quartile derangement)
# ---------------------------------------------------------------------------


def random_derangement(n: int, rng: np.random.Generator) -> np.ndarray:
    """Sample a uniformly random permutation of ``0..n-1`` with no fixed points."""
    if n < 2:
        raise ValueError(f"Derangement requires at least 2 items, got {n}")
    identity = np.arange(n)
    for _ in range(1000):
        perm = rng.permutation(n)
        if not np.any(perm == identity):
            return perm
    # Theoretical fallback (rejection fails with probability < 1e-199): Sattolo cycle.
    perm = np.arange(n)
    for i in range(n - 1, 0, -1):
        j = int(rng.integers(0, i))
        perm[i], perm[j] = perm[j], perm[i]
    return perm


@dataclass(frozen=True)
class ShuffledSubsetResult:
    """Actual vs shuffled-label micro-CER for one subset (e.g. ``all`` or ``short``)."""

    count: int
    shuffled_count: int
    ref_tokens: int
    actual_edits: int
    shuffled_edits: int
    actual_cer: float | None
    shuffled_cer: float | None
    ratio: float | None
    skipped_quartiles: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["skipped_quartiles"] = list(self.skipped_quartiles)
        return data


@dataclass(frozen=True)
class ShuffledControlResult:
    """Shuffled-label control summary across subsets for one system."""

    seed: int
    all: ShuffledSubsetResult
    short: ShuffledSubsetResult
    by_quartile: dict[str, ShuffledSubsetResult]

    def to_dict(self) -> dict[str, Any]:
        return {
            "seed": self.seed,
            "all": self.all.to_dict(),
            "short": self.short.to_dict(),
            "by_quartile": {q: v.to_dict() for q, v in self.by_quartile.items()},
        }


def _ordered_quartiles(samples: Sequence[SampleRecord]) -> list[str]:
    present = {s.quartile for s in samples}
    ordered = [q for q in QUARTILES if q in present]
    extras = sorted(present - set(QUARTILES))
    return ordered + extras


def _combine_shuffled_parts(
    parts: Sequence[tuple[str, ShuffledSubsetResult]],
) -> ShuffledSubsetResult:
    total_count = sum(p.count for _, p in parts)
    shuf_count = sum(p.shuffled_count for _, p in parts)
    ref_tokens = sum(p.ref_tokens for _, p in parts)
    actual_edits = sum(p.actual_edits for _, p in parts)
    shuffled_edits = sum(p.shuffled_edits for _, p in parts)
    skipped = tuple(q for _, p in parts for q in p.skipped_quartiles)

    if total_count == 0:
        actual_cer = None
    else:
        actual_cer = 0.0 if (ref_tokens == 0 and actual_edits == 0) else actual_edits / max(ref_tokens, 1)

    if shuf_count == 0:
        shuffled_cer = None
    else:
        shuf_ref_tokens = sum(p.ref_tokens for _, p in parts if p.shuffled_count > 0)
        shuffled_cer = (
            0.0
            if (shuf_ref_tokens == 0 and shuffled_edits == 0)
            else shuffled_edits / max(shuf_ref_tokens, 1)
        )

    ratio = (
        None
        if actual_cer is None or shuffled_cer is None or shuffled_cer <= 0.0
        else actual_cer / shuffled_cer
    )
    return ShuffledSubsetResult(
        count=total_count,
        shuffled_count=shuf_count,
        ref_tokens=ref_tokens,
        actual_edits=actual_edits,
        shuffled_edits=shuffled_edits,
        actual_cer=actual_cer,
        shuffled_cer=shuffled_cer,
        ratio=ratio,
        skipped_quartiles=skipped,
    )


def evaluate_shuffled_control(
    samples: Sequence[SampleRecord],
    *,
    seed: int = 0,
) -> ShuffledControlResult:
    """Score predictions against deranged reference labels within each length quartile.

    Within each quartile, supported samples are sorted deterministically by
    ``sample_id`` and paired via a fixed-point-free permutation drawn from
    ``np.random.default_rng(seed)``. A quartile with fewer than 2 samples
    cannot be deranged and is recorded in ``skipped_quartiles``.
    """
    scored = [s for s in samples if s.in_metrics]
    rng = np.random.default_rng(seed)
    by_q: dict[str, ShuffledSubsetResult] = {}

    for q in _ordered_quartiles(scored):
        group = sorted((s for s in scored if s.quartile == q), key=lambda s: s.sample_id)
        m = len(group)
        actual_edits = sum(s.edits for s in group)
        ref_tokens = sum(s.ref_tokens for s in group)
        actual_cer = 0.0 if (ref_tokens == 0 and actual_edits == 0) else actual_edits / max(ref_tokens, 1)

        if m < 2:
            by_q[q] = ShuffledSubsetResult(
                count=m,
                shuffled_count=0,
                ref_tokens=ref_tokens,
                actual_edits=actual_edits,
                shuffled_edits=0,
                actual_cer=actual_cer,
                shuffled_cer=None,
                ratio=None,
                skipped_quartiles=(q,),
            )
            continue

        perm = random_derangement(m, rng)
        ref_toks_list = [tokenize(s.ref_canon or "") for s in group]
        pred_toks_list = [tokenize(s.pred_canon or "") for s in group]

        shuffled_edits = 0
        shuffled_ref_tokens = 0
        for i in range(m):
            j = int(perm[i])
            ops = token_edit_ops(ref_toks_list[j], pred_toks_list[i])
            shuffled_edits += ops.distance
            shuffled_ref_tokens += len(ref_toks_list[j])

        shuffled_cer = (
            0.0
            if (shuffled_ref_tokens == 0 and shuffled_edits == 0)
            else shuffled_edits / max(shuffled_ref_tokens, 1)
        )
        ratio = None if shuffled_cer <= 0.0 else actual_cer / shuffled_cer
        by_q[q] = ShuffledSubsetResult(
            count=m,
            shuffled_count=m,
            ref_tokens=ref_tokens,
            actual_edits=actual_edits,
            shuffled_edits=shuffled_edits,
            actual_cer=actual_cer,
            shuffled_cer=shuffled_cer,
            ratio=ratio,
            skipped_quartiles=(),
        )

    all_res = _combine_shuffled_parts(list(by_q.items()))
    short_parts = [(q, res) for q, res in by_q.items() if q in SHORT_QUARTILES]
    short_res = _combine_shuffled_parts(short_parts)
    return ShuffledControlResult(seed=seed, all=all_res, short=short_res, by_quartile=by_q)


# ---------------------------------------------------------------------------
# (b) Formula-level bootstrap confidence intervals
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BootstrapCI:
    """Micro-CER point estimate and two-sided percentile bootstrap CI."""

    count: int
    cer: float | None
    ci_low: float | None
    ci_high: float | None
    n_boot: int
    seed: int
    alpha: float = 0.05

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class BootstrapDiffCI:
    """Paired bootstrap CI for ``CER(system_b) - CER(system_a)`` on their intersection."""

    system_a: str
    system_b: str
    count: int
    cer_a: float | None
    cer_b: float | None
    delta: float | None
    ci_low: float | None
    ci_high: float | None
    n_boot: int
    seed: int
    alpha: float = 0.05

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _micro_cer_from_arrays(edits: np.ndarray, tokens: np.ndarray) -> float:
    e = float(edits.sum())
    t = float(tokens.sum())
    if t == 0.0 and e == 0.0:
        return 0.0
    return e / max(t, 1.0)


def _bootstrap_micro_cer_replicates(
    edits: np.ndarray,
    tokens: np.ndarray,
    n_boot: int,
    rng: np.random.Generator,
) -> np.ndarray:
    n = len(edits)
    out = np.empty(n_boot, dtype=np.float64)
    chunk = 500
    for start in range(0, n_boot, chunk):
        size = min(chunk, n_boot - start)
        idx = rng.integers(0, n, size=(size, n))
        e_sum = edits[idx].sum(axis=1, dtype=np.float64)
        t_sum = tokens[idx].sum(axis=1, dtype=np.float64)
        denom = np.where(t_sum > 0.0, t_sum, 1.0)
        out[start : start + size] = np.where((t_sum == 0.0) & (e_sum == 0.0), 0.0, e_sum / denom)
    return out


def bootstrap_cer(
    samples: Sequence[SampleRecord],
    *,
    n_boot: int = 2000,
    seed: int = 0,
    alpha: float = 0.05,
) -> BootstrapCI:
    """Compute formula-level percentile bootstrap CI for micro-CER."""
    if n_boot < 1:
        raise ValueError(f"n_boot must be >= 1, got {n_boot}")
    scored = sorted((s for s in samples if s.in_metrics), key=lambda s: s.sample_id)
    n = len(scored)
    if n == 0:
        return BootstrapCI(
            count=0, cer=None, ci_low=None, ci_high=None, n_boot=n_boot, seed=seed, alpha=alpha
        )

    edits = np.asarray([s.edits for s in scored], dtype=np.int64)
    tokens = np.asarray([s.ref_tokens for s in scored], dtype=np.int64)
    point = _micro_cer_from_arrays(edits, tokens)
    rng = np.random.default_rng(seed)
    boot = _bootstrap_micro_cer_replicates(edits, tokens, n_boot, rng)
    lo, hi = np.quantile(boot, [alpha / 2.0, 1.0 - alpha / 2.0])
    return BootstrapCI(
        count=n,
        cer=point,
        ci_low=float(lo),
        ci_high=float(hi),
        n_boot=n_boot,
        seed=seed,
        alpha=alpha,
    )


def bootstrap_cer_diff(
    samples_a: Sequence[SampleRecord],
    samples_b: Sequence[SampleRecord],
    *,
    name_a: str = "human",
    name_b: str = "model",
    n_boot: int = 2000,
    seed: int = 0,
    alpha: float = 0.05,
) -> BootstrapDiffCI:
    """Compute paired formula-level bootstrap CI for ``CER(b) - CER(a)`` on intersection."""
    if n_boot < 1:
        raise ValueError(f"n_boot must be >= 1, got {n_boot}")
    map_a = {s.sample_id: s for s in samples_a if s.in_metrics}
    map_b = {s.sample_id: s for s in samples_b if s.in_metrics}
    common_ids = sorted(map_a.keys() & map_b.keys())
    m = len(common_ids)
    if m == 0:
        return BootstrapDiffCI(
            system_a=name_a,
            system_b=name_b,
            count=0,
            cer_a=None,
            cer_b=None,
            delta=None,
            ci_low=None,
            ci_high=None,
            n_boot=n_boot,
            seed=seed,
            alpha=alpha,
        )

    ea = np.asarray([map_a[sid].edits for sid in common_ids], dtype=np.int64)
    ta = np.asarray([map_a[sid].ref_tokens for sid in common_ids], dtype=np.int64)
    eb = np.asarray([map_b[sid].edits for sid in common_ids], dtype=np.int64)
    tb = np.asarray([map_b[sid].ref_tokens for sid in common_ids], dtype=np.int64)

    cer_a = _micro_cer_from_arrays(ea, ta)
    cer_b = _micro_cer_from_arrays(eb, tb)
    delta = cer_b - cer_a

    rng = np.random.default_rng(seed)
    diffs = np.empty(n_boot, dtype=np.float64)
    chunk = 500
    for start in range(0, n_boot, chunk):
        size = min(chunk, n_boot - start)
        idx = rng.integers(0, m, size=(size, m))
        ea_s = ea[idx].sum(axis=1, dtype=np.float64)
        ta_s = ta[idx].sum(axis=1, dtype=np.float64)
        eb_s = eb[idx].sum(axis=1, dtype=np.float64)
        tb_s = tb[idx].sum(axis=1, dtype=np.float64)
        da = np.where(ta_s > 0.0, ta_s, 1.0)
        db = np.where(tb_s > 0.0, tb_s, 1.0)
        ca = np.where((ta_s == 0.0) & (ea_s == 0.0), 0.0, ea_s / da)
        cb = np.where((tb_s == 0.0) & (eb_s == 0.0), 0.0, eb_s / db)
        diffs[start : start + size] = cb - ca

    lo, hi = np.quantile(diffs, [alpha / 2.0, 1.0 - alpha / 2.0])
    return BootstrapDiffCI(
        system_a=name_a,
        system_b=name_b,
        count=m,
        cer_a=cer_a,
        cer_b=cer_b,
        delta=delta,
        ci_low=float(lo),
        ci_high=float(hi),
        n_boot=n_boot,
        seed=seed,
        alpha=alpha,
    )


# ---------------------------------------------------------------------------
# Fast MathWriting label/token index with $DEEPCURSIVE_DATA/cache persistence
# ---------------------------------------------------------------------------


def read_inkml_label(path: Path) -> str:
    """Read ``normalizedLabel`` (or ``label``) from an InkML file without parsing strokes."""
    with path.open("rb") as fh:
        head = fh.read(4096)
    trace_pos = head.find(b"<trace")
    if trace_pos != -1:
        try:
            prefix = head[:trace_pos].decode("utf-8")
        except UnicodeDecodeError:
            prefix = ""
        if prefix:
            m_norm = _NORM_LABEL_RE.search(prefix)
            if m_norm is not None:
                val = html.unescape(m_norm.group(2))
                if val:
                    return val
            m_raw = _RAW_LABEL_RE.search(prefix)
            if m_raw is not None:
                return html.unescape(m_raw.group(2))
    return mathwriting.label_of(mathwriting.read_inkml(path))


def _latexnorm_sha() -> str:
    return hashlib.sha256(_LATEXNORM_PATH.read_bytes()).hexdigest()[:12]


def _default_cache_dir() -> Path:
    return data_dir() / "cache"


def _resolve_cache_file(
    filename: str,
    *,
    data_root: Path | None,
    cache_dir: Path | None,
) -> Path:
    base_dir = Path(cache_dir) if cache_dir is not None else _default_cache_dir()
    if data_root is None or cache_dir is not None:
        return base_dir / filename
    resolved_root = Path(data_root).resolve()
    if resolved_root == mathwriting_dir().resolve():
        return base_dir / filename
    stem, suffix = filename.rsplit(".", 1)
    digest = hashlib.sha256(str(resolved_root).encode("utf-8")).hexdigest()[:8]
    return base_dir / f"{stem}_{digest}.{suffix}"


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, path)
    except OSError:
        # Read-only cache directory: keep working without caching.
        pass


def _count_inkml_files(split_path: Path) -> int:
    if not split_path.is_dir():
        return 0
    return sum(
        1
        for entry in os.scandir(split_path)
        if entry.name.endswith(".inkml") and entry.is_file()
    )


def _iter_inkml_paths(split_path: Path) -> Iterable[Path]:
    with os.scandir(split_path) as entries:
        for entry in entries:
            if entry.name.endswith(".inkml") and entry.is_file():
                yield Path(entry.path)


@dataclass(frozen=True)
class TrainIndex:
    """Cached canonicalized labels and LaTeX tokens extracted from MathWriting ``train``."""

    available: bool
    reason: str | None
    canonical_labels: frozenset[str]
    tokens: frozenset[str]
    file_count: int = 0
    cache_path: Path | None = None
    from_cache: bool = False


@dataclass(frozen=True)
class SyntheticTokenIndex:
    """Cached LaTeX tokens extracted from MathWriting ``synthetic``."""

    available: bool
    reason: str | None
    tokens: frozenset[str]
    file_count: int = 0
    cache_path: Path | None = None
    from_cache: bool = False


def load_or_build_train_index(
    *,
    data_root: Path | None = None,
    cache_dir: Path | None = None,
    force: bool = False,
) -> TrainIndex:
    """Load or build the cached set of canonical labels and tokens from MathWriting ``train``."""
    root = Path(data_root) if data_root is not None else mathwriting_dir()
    train_dir = root / "train"
    n_files = _count_inkml_files(train_dir)
    if n_files == 0:
        return TrainIndex(
            available=False,
            reason=f"MathWriting 'train' split not found or empty under {train_dir}",
            canonical_labels=frozenset(),
            tokens=frozenset(),
        )

    cache_path = _resolve_cache_file(
        "mathwriting_train_labels.json",
        data_root=data_root,
        cache_dir=cache_dir,
    )
    meta = {
        "version": CACHE_VERSION,
        "split": "train",
        "source": str(train_dir.resolve()),
        "files": n_files,
        "latexnorm_sha": _latexnorm_sha(),
        "license": "CC BY-NC-SA 4.0 (derived from Google MathWriting); non-commercial use only",
    }

    if not force and cache_path.is_file():
        try:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            if cached.get("meta") == meta and isinstance(cached.get("canonical_labels"), list):
                return TrainIndex(
                    available=True,
                    reason=None,
                    canonical_labels=frozenset(cached["canonical_labels"]),
                    tokens=frozenset(cached.get("tokens", [])),
                    file_count=n_files,
                    cache_path=cache_path,
                    from_cache=True,
                )
        except (OSError, ValueError, TypeError):
            pass

    canon_labels: set[str] = set()
    tokens: set[str] = set()
    for ink_path in _iter_inkml_paths(train_dir):
        try:
            label = read_inkml_label(ink_path)
        except Exception:
            continue
        if not label:
            continue
        canon_labels.add(canonicalize(label))
        tokens.update(tokenize(label))

    payload = {
        "meta": meta,
        "canonical_labels": sorted(canon_labels),
        "tokens": sorted(tokens),
    }
    _atomic_write_json(cache_path, payload)
    return TrainIndex(
        available=True,
        reason=None,
        canonical_labels=frozenset(canon_labels),
        tokens=frozenset(tokens),
        file_count=n_files,
        cache_path=cache_path,
        from_cache=False,
    )


def load_or_build_synthetic_tokens(
    *,
    data_root: Path | None = None,
    cache_dir: Path | None = None,
    force: bool = False,
) -> SyntheticTokenIndex:
    """Load or build the cached set of LaTeX tokens from MathWriting ``synthetic``."""
    root = Path(data_root) if data_root is not None else mathwriting_dir()
    synth_dir = root / "synthetic"
    n_files = _count_inkml_files(synth_dir)
    if n_files == 0:
        return SyntheticTokenIndex(
            available=False,
            reason=f"MathWriting 'synthetic' split not found or empty under {synth_dir}",
            tokens=frozenset(),
        )

    cache_path = _resolve_cache_file(
        "mathwriting_synthetic_tokens.json",
        data_root=data_root,
        cache_dir=cache_dir,
    )
    meta = {
        "version": CACHE_VERSION,
        "split": "synthetic",
        "source": str(synth_dir.resolve()),
        "files": n_files,
        "license": "CC BY-NC-SA 4.0 (derived from Google MathWriting); non-commercial use only",
    }

    if not force and cache_path.is_file():
        try:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            if cached.get("meta") == meta and isinstance(cached.get("tokens"), list):
                return SyntheticTokenIndex(
                    available=True,
                    reason=None,
                    tokens=frozenset(cached["tokens"]),
                    file_count=n_files,
                    cache_path=cache_path,
                    from_cache=True,
                )
        except (OSError, ValueError, TypeError):
            pass

    tokens: set[str] = set()
    for ink_path in _iter_inkml_paths(synth_dir):
        try:
            label = read_inkml_label(ink_path)
        except Exception:
            continue
        if not label:
            continue
        tokens.update(tokenize(label))

    payload = {
        "meta": meta,
        "tokens": sorted(tokens),
    }
    _atomic_write_json(cache_path, payload)
    return SyntheticTokenIndex(
        available=True,
        reason=None,
        tokens=frozenset(tokens),
        file_count=n_files,
        cache_path=cache_path,
        from_cache=False,
    )


# ---------------------------------------------------------------------------
# (c) Seen vs unseen labels in MathWriting train
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SeenUnseenSplit:
    """Metrics for formulas seen vs unseen in MathWriting ``train``."""

    seen: BasicMetrics
    unseen: BasicMetrics

    def to_dict(self) -> dict[str, Any]:
        return {"seen": self.seen.to_dict(), "unseen": self.unseen.to_dict()}


@dataclass(frozen=True)
class SeenUnseenResult:
    """Seen vs unseen canonicalized-label breakdown (all and short) for one system."""

    all: SeenUnseenSplit
    short: SeenUnseenSplit

    def to_dict(self) -> dict[str, Any]:
        return {"all": self.all.to_dict(), "short": self.short.to_dict()}


def _canonical_ref_for_lookup(sample: SampleRecord) -> str:
    # Always pass through current canonicalize() so comparison against train matches
    # even if results.json came from an older canonicalizer revision.
    raw = sample.ref_raw or sample.ref_canon or ""
    return canonicalize(raw)


def evaluate_seen_unseen(
    samples: Sequence[SampleRecord],
    train_canon_labels: frozenset[str] | set[str],
) -> SeenUnseenResult:
    """Split scored formulas into seen vs unseen canonical labels in MathWriting ``train``."""
    scored = [s for s in samples if s.in_metrics]

    def _split(items: Sequence[SampleRecord]) -> SeenUnseenSplit:
        seen_items: list[SampleRecord] = []
        unseen_items: list[SampleRecord] = []
        for s in items:
            if _canonical_ref_for_lookup(s) in train_canon_labels:
                seen_items.append(s)
            else:
                unseen_items.append(s)
        return SeenUnseenSplit(
            seen=compute_basic_metrics(seen_items),
            unseen=compute_basic_metrics(unseen_items),
        )

    return SeenUnseenResult(all=_split(scored), short=_split(filter_short(scored)))


# ---------------------------------------------------------------------------
# (d) Tokens appearing in synthetic but not in train
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SyntheticOnlyTokensResult:
    """Eval-set LaTeX tokens present in MathWriting ``synthetic`` but absent from ``train``."""

    eval_formulas: int
    eval_short_formulas: int
    eval_unique_tokens: int
    synthetic_only_token_count: int
    synthetic_only_tokens: tuple[str, ...]
    formulas_with_synthetic_only_tokens: int
    short_formulas_with_synthetic_only_tokens: int
    oov_token_count: int
    oov_tokens: tuple[str, ...]
    formulas_with_oov_tokens: int
    global_synthetic_only_token_count: int

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["synthetic_only_tokens"] = list(self.synthetic_only_tokens)
        data["oov_tokens"] = list(self.oov_tokens)
        return data


def evaluate_synthetic_only_tokens(
    eval_formulas: Sequence[tuple[str, str, str]],
    train_tokens: frozenset[str] | set[str],
    synthetic_tokens: frozenset[str] | set[str],
) -> SyntheticOnlyTokensResult:
    """Count eval-set tokens (and formulas containing them) found in ``synthetic`` but not ``train``."""
    global_synth_only = synthetic_tokens - train_tokens
    known_tokens = train_tokens | synthetic_tokens

    eval_all_tokens: set[str] = set()
    synth_only_in_eval: set[str] = set()
    oov_in_eval: set[str] = set()
    formulas_with_synth_only = 0
    short_formulas_with_synth_only = 0
    formulas_with_oov = 0
    short_total = 0

    for _sid, quartile, ref_raw in eval_formulas:
        is_short = quartile in SHORT_QUARTILES
        if is_short:
            short_total += 1
        toks = set(tokenize(ref_raw))
        eval_all_tokens.update(toks)

        hit_synth = toks & global_synth_only
        if hit_synth:
            synth_only_in_eval.update(hit_synth)
            formulas_with_synth_only += 1
            if is_short:
                short_formulas_with_synth_only += 1

        hit_oov = toks - known_tokens
        if hit_oov:
            oov_in_eval.update(hit_oov)
            formulas_with_oov += 1

    return SyntheticOnlyTokensResult(
        eval_formulas=len(eval_formulas),
        eval_short_formulas=short_total,
        eval_unique_tokens=len(eval_all_tokens),
        synthetic_only_token_count=len(synth_only_in_eval),
        synthetic_only_tokens=tuple(sorted(synth_only_in_eval)),
        formulas_with_synthetic_only_tokens=formulas_with_synth_only,
        short_formulas_with_synthetic_only_tokens=short_formulas_with_synth_only,
        oov_token_count=len(oov_in_eval),
        oov_tokens=tuple(sorted(oov_in_eval)),
        formulas_with_oov_tokens=formulas_with_oov,
        global_synthetic_only_token_count=len(global_synth_only),
    )


# ---------------------------------------------------------------------------
# (e) Step progression summary
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class StepSummary:
    """Metrics extracted from one checkpoint step's ``results.json`` (rescored from raw)."""

    step: int
    path: str
    system: str
    supported: int
    total: int
    short_cer: float | None
    all_cer: float | None
    short_finished_rate: float | None
    all_finished_rate: float | None
    short_exprate: float | None
    all_exprate: float | None
    support_rate: float = 0.0
    short_supported: int = 0
    short_total: int = 0
    short_support_rate: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def summarize_step(
    step: int,
    results_path: str | Path,
    *,
    system: str = "model",
) -> StepSummary:
    """Extract and rescore step-level metrics from one ``results.json`` file."""
    data = load_results_json(results_path)
    systems = data["systems"]
    if system not in systems:
        avail = sorted(k for k, v in systems.items() if isinstance(v, dict) and v.get("available", True))
        raise ValueError(
            f"Step {step} ({results_path}): system {system!r} not found (available: {avail})"
        )
    sdata = systems[system]
    if not sdata.get("available", True):
        raise ValueError(
            f"Step {step} ({results_path}): system {system!r} is unavailable "
            f"({sdata.get('unavailable_reason')})"
        )

    all_records = extract_system_samples(sdata, system_name=system)
    supported_count = sum(1 for r in all_records if r.supported)
    total_count = len(all_records)
    short_all = filter_short(all_records)
    short_supported = sum(1 for r in short_all if r.supported)
    short_total = len(short_all)

    scored = [r for r in all_records if r.in_metrics]
    short_scored = filter_short(scored)
    all_m = compute_basic_metrics(scored)
    short_m = compute_basic_metrics(short_scored)
    _, _, all_fin = compute_finished_stats(scored)
    _, _, short_fin = compute_finished_stats(short_scored)

    return StepSummary(
        step=step,
        path=str(results_path),
        system=system,
        supported=supported_count,
        total=total_count,
        short_cer=short_m.cer,
        all_cer=all_m.cer,
        short_finished_rate=short_fin,
        all_finished_rate=all_fin,
        short_exprate=short_m.exprate,
        all_exprate=all_m.exprate,
        support_rate=(supported_count / total_count) if total_count > 0 else 0.0,
        short_supported=short_supported,
        short_total=short_total,
        short_support_rate=(short_supported / short_total) if short_total > 0 else 0.0,
    )


# ---------------------------------------------------------------------------
# (f) Unified pilot continuation gate (A7) — single source of truth in metrics.py
# ---------------------------------------------------------------------------

ExtendedPilotGateDecision = PilotGateDecision
evaluate_extended_pilot_gate = evaluate_pilot_gate


def evaluate_pilot_gate_from_records(
    human_records: Sequence[SampleRecord],
    model_records: Sequence[SampleRecord],
    *,
    seed: int = 0,
    shuffled_model: ShuffledControlResult | None = None,
) -> tuple[PilotGateDecision, ShuffledControlResult]:
    """Compute U, M, short EOS completion, shuffled control, and unified gate decision.

    Requires ``human_records`` and ``model_records`` to cover the exact same
    set of formula IDs and quartiles. Unsupported model formulas must already
    be penalized (as done by :func:`extract_system_samples` for ``model``).
    """
    validate_matching_formula_ids(
        human_records,
        model_records,
        label_a="human",
        label_b="model",
    )
    human_short = filter_short([r for r in human_records if r.in_metrics])
    model_short = filter_short([r for r in model_records if r.in_metrics])
    u_short = compute_basic_metrics(human_short).cer
    m_short = compute_basic_metrics(model_short).cer
    _, _, short_fin = compute_finished_stats(model_short)
    shuf = (
        shuffled_model
        if shuffled_model is not None
        else evaluate_shuffled_control(model_records, seed=seed)
    )
    decision = evaluate_pilot_gate(u_short, m_short, short_fin, shuf.short.shuffled_cer)
    return decision, shuf


def evaluate_pilot_gate_from_systems(
    human_system: dict[str, Any],
    model_system: dict[str, Any],
    *,
    seed: int = 0,
) -> tuple[PilotGateDecision, ShuffledControlResult]:
    """Evaluate the unified pilot gate directly from ``results['systems']`` dicts."""
    human_records = extract_system_samples(
        human_system, system_name="human", penalize_unsupported=False
    )
    model_records = extract_system_samples(
        model_system, system_name="model", penalize_unsupported=True
    )
    return evaluate_pilot_gate_from_records(human_records, model_records, seed=seed)


# ---------------------------------------------------------------------------
# Full pilot report assembly and Croatian Markdown rendering
# ---------------------------------------------------------------------------


def build_pilot_report(
    *,
    final_path: str | Path | None = None,
    human_path: str | Path | None = None,
    steps: Sequence[tuple[int, str | Path]] = (),
    step_system: str = "model",
    data_root: Path | None = None,
    cache_dir: Path | None = None,
    seed: int = 0,
    n_boot: int = 2000,
) -> tuple[dict[str, Any], ExtendedPilotGateDecision | None]:
    """Assemble the complete pilot report dict (for JSON + Markdown) and gate decision."""
    if final_path is None and not steps:
        raise ValueError("Provide --final PATH and/or at least one --step STEP=PATH.")

    report: dict[str, Any] = {
        "config": {
            "final_path": str(final_path) if final_path is not None else None,
            "human_path": str(human_path) if human_path is not None else None,
            "seed": seed,
            "bootstrap_replicates": n_boot,
            "step_system": step_system,
        },
        "steps": [],
        "final": None,
        "gate": None,
    }

    if steps:
        sorted_steps = sorted(steps, key=lambda pair: pair[0])
        report["steps"] = [
            summarize_step(step, path, system=step_system).to_dict()
            for step, path in sorted_steps
        ]

    gate_decision: ExtendedPilotGateDecision | None = None
    if final_path is None:
        return report, None

    final_results = load_results_json(final_path)
    systems_raw: dict[str, dict[str, Any]] = {}
    for name, sdata in final_results["systems"].items():
        if isinstance(sdata, dict):
            systems_raw[name] = sdata

    all_records_by_sys: dict[str, list[SampleRecord]] = {}
    for name, sdata in systems_raw.items():
        if not sdata.get("available", True):
            continue
        all_records_by_sys[name] = extract_system_samples(sdata, system_name=name)

    if human_path is not None:
        human_results = load_results_json(human_path)
        hdata = human_results["systems"].get("human")
        if not isinstance(hdata, dict) or not hdata.get("available", True):
            raise ValueError(f"--human file {human_path} does not contain an available 'human' system")
        human_records = extract_system_samples(
            hdata, system_name="human", penalize_unsupported=False
        )
        if not all_records_by_sys:
            raise ValueError(
                f"--final file {final_path} contains no available systems to match against --human {human_path}"
            )
        for other_name, other_records in all_records_by_sys.items():
            validate_matching_formula_ids(
                human_records,
                other_records,
                label_a=f"--human ({human_path})",
                label_b=f"--final:{other_name} ({final_path})",
            )
        systems_raw["human"] = hdata
        all_records_by_sys["human"] = human_records

    scored_samples: dict[str, list[SampleRecord]] = {
        name: [r for r in parsed if r.in_metrics]
        for name, parsed in all_records_by_sys.items()
    }

    # Per-system basic metrics, support rates, finished rates, shuffled controls, bootstrap CIs
    per_system: dict[str, dict[str, Any]] = {}
    shuffled_by_sys: dict[str, ShuffledControlResult] = {}
    for name, scored in scored_samples.items():
        parsed = all_records_by_sys[name]
        short_all = filter_short(parsed)
        short_scored = filter_short(scored)

        total_all = len(parsed)
        supported_all = sum(1 for r in parsed if r.supported)
        total_short = len(short_all)
        supported_short = sum(1 for r in short_all if r.supported)

        all_m = compute_basic_metrics(scored)
        short_m = compute_basic_metrics(short_scored)
        all_fin_done, all_fin_tot, all_fin_rate = compute_finished_stats(scored)
        short_fin_done, short_fin_tot, short_fin_rate = compute_finished_stats(short_scored)

        shuf = evaluate_shuffled_control(scored, seed=seed)
        shuffled_by_sys[name] = shuf

        boot_all = bootstrap_cer(scored, n_boot=n_boot, seed=seed)
        boot_short = bootstrap_cer(short_scored, n_boot=n_boot, seed=seed)

        per_system[name] = {
            "total": total_all,
            "supported": supported_all,
            "unsupported": total_all - supported_all,
            "support_rate": (supported_all / total_all) if total_all > 0 else 0.0,
            "support": {
                "all": {
                    "supported": supported_all,
                    "total": total_all,
                    "rate": (supported_all / total_all) if total_all > 0 else 0.0,
                },
                "short": {
                    "supported": supported_short,
                    "total": total_short,
                    "rate": (supported_short / total_short) if total_short > 0 else 0.0,
                },
            },
            "same_judge_selection": bool(systems_raw[name].get("same_judge_selection", False)),
            "metrics": {
                "all": all_m.to_dict(),
                "short": short_m.to_dict(),
            },
            "finished": {
                "all": {"done": all_fin_done, "total": all_fin_tot, "rate": all_fin_rate},
                "short": {"done": short_fin_done, "total": short_fin_tot, "rate": short_fin_rate},
            },
            "bootstrap": {
                "all": boot_all.to_dict(),
                "short": boot_short.to_dict(),
            },
            "shuffled_control": shuf.to_dict(),
        }

    # Paired bootstrap diff: model - human (same basis when model penalizes unsupported)
    model_minus_human: dict[str, Any] | None = None
    if "human" in scored_samples and "model" in scored_samples:
        h_all = scored_samples["human"]
        m_all = scored_samples["model"]
        diff_all = bootstrap_cer_diff(
            h_all, m_all, name_a="human", name_b="model", n_boot=n_boot, seed=seed
        )
        diff_short = bootstrap_cer_diff(
            filter_short(h_all),
            filter_short(m_all),
            name_a="human",
            name_b="model",
            n_boot=n_boot,
            seed=seed,
        )
        model_minus_human = {
            "all": diff_all.to_dict(),
            "short": diff_short.to_dict(),
        }

    # (c) Seen vs unseen canonical labels in MathWriting train
    train_idx = load_or_build_train_index(data_root=data_root, cache_dir=cache_dir)
    if train_idx.available:
        seen_unseen_systems = {
            name: evaluate_seen_unseen(scored, train_idx.canonical_labels).to_dict()
            for name, scored in scored_samples.items()
        }
        seen_unseen_section: dict[str, Any] = {
            "available": True,
            "reason": None,
            "train_files": train_idx.file_count,
            "train_unique_canonical_labels": len(train_idx.canonical_labels),
            "cache_path": str(train_idx.cache_path) if train_idx.cache_path else None,
            "from_cache": train_idx.from_cache,
            "systems": seen_unseen_systems,
        }
    else:
        seen_unseen_section = {
            "available": False,
            "reason": train_idx.reason,
            "systems": {},
        }

    # (d) Tokens appearing in synthetic but not in train
    synth_idx = load_or_build_synthetic_tokens(data_root=data_root, cache_dir=cache_dir)
    if train_idx.available and synth_idx.available:
        eval_formulas = extract_eval_formulas(final_results)
        synth_only = evaluate_synthetic_only_tokens(
            eval_formulas,
            train_idx.tokens,
            synth_idx.tokens,
        )
        synth_tokens_section: dict[str, Any] = {
            "available": True,
            "reason": None,
            "train_unique_tokens": len(train_idx.tokens),
            "synthetic_files": synth_idx.file_count,
            "synthetic_unique_tokens": len(synth_idx.tokens),
            "cache_path": str(synth_idx.cache_path) if synth_idx.cache_path else None,
            "from_cache": synth_idx.from_cache,
            **synth_only.to_dict(),
        }
    else:
        reasons = [r for r in (train_idx.reason, synth_idx.reason) if r]
        synth_tokens_section = {
            "available": False,
            "reason": "; ".join(reasons) or "MathWriting train/synthetic dataset not available",
        }

    # (f) Unified pilot continuation gate (always uses primary N=1 'model' vs 'human')
    if "human" in all_records_by_sys and "model" in all_records_by_sys:
        gate_decision, _ = evaluate_pilot_gate_from_records(
            all_records_by_sys["human"],
            all_records_by_sys["model"],
            seed=seed,
            shuffled_model=shuffled_by_sys["model"],
        )

    final_cfg = final_results.get("config") or {}
    report["final"] = {
        "eval_config": {
            "set_path": final_cfg.get("set_path"),
            "split": final_cfg.get("split"),
            "num_formulas": final_cfg.get("num_formulas"),
            "judge": final_cfg.get("judge"),
        },
        "systems": per_system,
        "model_minus_human": model_minus_human,
        "seen_unseen": seen_unseen_section,
        "synthetic_only_tokens": synth_tokens_section,
    }
    report["gate"] = gate_decision.to_dict() if gate_decision is not None else None
    return report, gate_decision


def _fmt_f(val: float | None, digits: int = 4) -> str:
    return "—" if val is None else f"{val:.{digits}f}"


def _fmt_signed(val: float | None, digits: int = 4) -> str:
    return "—" if val is None else f"{val:+.{digits}f}"


def _fmt_pct(val: float | None, digits: int = 1) -> str:
    return "—" if val is None else f"{100.0 * val:.{digits}f} %"


def _fmt_ci(lo: float | None, hi: float | None, digits: int = 4, signed: bool = False) -> str:
    if lo is None or hi is None:
        return "—"
    if signed:
        return f"[{lo:+.{digits}f}, {hi:+.{digits}f}]"
    return f"[{lo:.{digits}f}, {hi:.{digits}f}]"


def format_pilot_report_markdown(report: dict[str, Any]) -> str:
    """Render ``pilot_report.md`` in Croatian (tables only, no decorations)."""
    cfg = report["config"]
    lines: list[str] = ["# Izvještaj pilota", ""]

    if cfg.get("final_path"):
        final = report["final"]
        ec = final["eval_config"]
        lines.append(f"- Konačno mjerenje: `{cfg['final_path']}`")
        if cfg.get("human_path"):
            lines.append(f"- Ljudski referentni skup: `{cfg['human_path']}`")
        meta_bits: list[str] = []
        if ec.get("set_path"):
            meta_bits.append(f"skup `{ec['set_path']}`")
        if ec.get("split"):
            meta_bits.append(f"podjela `{ec['split']}`")
        if ec.get("num_formulas") is not None:
            meta_bits.append(f"{ec['num_formulas']} formula")
        if ec.get("judge"):
            meta_bits.append(f"sudac `{ec['judge']}`")
        if meta_bits:
            lines.append(f"- Evaluacija: {', '.join(meta_bits)}")
        lines.append(
            f"- Parametri kontrole: bootstrap {cfg['bootstrap_replicates']} ponavljanja, sjeme {cfg['seed']}"
        )

    steps = report.get("steps") or []
    if steps:
        lines.extend(
            [
                "",
                "## CER po koracima",
                "",
                "| Korak | Podržano | CER (kratke) | CER (sve) | Završenost (kratke) | Završenost (sve) | ExpRate (kratke) | ExpRate (sve) |",
                "|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for row in steps:
            sup_rate = row.get("support_rate")
            if sup_rate is None and row.get("total"):
                sup_rate = row["supported"] / row["total"]
            lines.append(
                f"| {row['step']} | {row['supported']}/{row['total']} ({_fmt_pct(sup_rate)}) | "
                f"{_fmt_f(row['short_cer'])} | {_fmt_f(row['all_cer'])} | "
                f"{_fmt_pct(row['short_finished_rate'])} | {_fmt_pct(row['all_finished_rate'])} | "
                f"{_fmt_pct(row['short_exprate'])} | {_fmt_pct(row['all_exprate'])} |"
            )

    final = report.get("final")
    if final is None:
        return "\n".join(lines) + "\n"

    systems: dict[str, dict[str, Any]] = final["systems"]
    subset_names = (("short", "kratke (q1+q2)"), ("all", "sve"))

    # Bootstrap CIs + basic metrics + support rate
    lines.extend(
        [
            "",
            "## Intervali pouzdanosti za CER (bootstrap 95 %)",
            "",
            "| Sustav | Podskup | n | Podržano | CER | 95 % IP | ExpRate | Završenost |",
            "|---|---|---:|---:|---:|---|---:|---:|",
        ]
    )
    for sys_name, sdata in systems.items():
        support_info = sdata.get("support") or {}
        for key, label in subset_names:
            m = sdata["metrics"][key]
            b = sdata["bootstrap"][key]
            fin = sdata["finished"][key]["rate"]
            sup = support_info.get(key)
            if sup is not None:
                sup_str = f"{sup['supported']}/{sup['total']} ({_fmt_pct(sup['rate'])})"
            elif key == "all":
                tot = sdata.get("total", 0)
                supp = sdata.get("supported", 0)
                sup_str = f"{supp}/{tot} ({_fmt_pct(supp / tot if tot else None)})"
            else:
                sup_str = "—"
            lines.append(
                f"| `{sys_name}` | {label} | {m['count']} | {sup_str} | {_fmt_f(m['cer'])} | "
                f"{_fmt_ci(b['ci_low'], b['ci_high'])} | {_fmt_pct(m['exprate'])} | {_fmt_pct(fin)} |"
            )

    diff = final.get("model_minus_human")
    if diff is not None:
        lines.extend(
            [
                "",
                "### Razlika model − human na presjeku",
                "",
                "| Podskup | Presjek n | CER (human) | CER (model) | Razlika (model − human) | 95 % IP razlike |",
                "|---|---:|---:|---:|---:|---|",
            ]
        )
        for key, label in subset_names:
            d = diff[key]
            lines.append(
                f"| {label} | {d['count']} | {_fmt_f(d['cer_a'])} | {_fmt_f(d['cer_b'])} | "
                f"{_fmt_signed(d['delta'])} | {_fmt_ci(d['ci_low'], d['ci_high'], signed=True)} |"
            )

    # Shuffled-label control
    lines.extend(
        [
            "",
            "## Kontrola s izmiješanim oznakama",
            "",
            "| Sustav | Podskup | n | Stvarni CER | Izmiješani CER | Omjer (stvarni / izmiješani) |",
            "|---|---|---:|---:|---:|---:|",
        ]
    )
    for sys_name, sdata in systems.items():
        sc = sdata["shuffled_control"]
        for key, label in subset_names:
            sub = sc[key]
            lines.append(
                f"| `{sys_name}` | {label} | {sub['shuffled_count']} | "
                f"{_fmt_f(sub['actual_cer'])} | {_fmt_f(sub['shuffled_cer'])} | "
                f"{_fmt_f(sub['ratio'])} |"
            )

    # Seen vs unseen labels
    lines.extend(["", "## Viđene i neviđene oznake (MathWriting train)", ""])
    su = final["seen_unseen"]
    if not su["available"]:
        lines.append(f"Preskočeno: {su['reason']}.")
    else:
        lines.extend(
            [
                "| Sustav | Podskup | Skupina | n | CER | ExpRate |",
                "|---|---|---|---:|---:|---:|",
            ]
        )
        for sys_name, sys_su in su["systems"].items():
            for key, sub_label in subset_names:
                for grp_key, grp_label in (("seen", "viđene u train"), ("unseen", "neviđene u train")):
                    g = sys_su[key][grp_key]
                    lines.append(
                        f"| `{sys_name}` | {sub_label} | {grp_label} | {g['count']} | "
                        f"{_fmt_f(g['cer'])} | {_fmt_pct(g['exprate'])} |"
                    )

    # Synthetic-only tokens
    lines.extend(["", "## Tokeni samo u sintetici (synthetic \\ train)", ""])
    st = final["synthetic_only_tokens"]
    if not st["available"]:
        lines.append(f"Preskočeno: {st['reason']}.")
    else:
        tok_list = ", ".join(f"`{t}`" for t in st["synthetic_only_tokens"]) if st["synthetic_only_tokens"] else "—"
        oov_list = ", ".join(f"`{t}`" for t in st["oov_tokens"]) if st["oov_tokens"] else "—"
        lines.extend(
            [
                "| Pokazatelj | Vrijednost |",
                "|---|---:|",
                f"| Formula u skupu (ukupno / kratke) | {st['eval_formulas']} / {st['eval_short_formulas']} |",
                f"| Jedinstvenih LaTeX tokena u skupu | {st['eval_unique_tokens']} |",
                f"| Tokena iz skupa samo u `synthetic` (ne u `train`) | {st['synthetic_only_token_count']} |",
                f"| Formula s takvim tokenima (sve / kratke) | {st['formulas_with_synthetic_only_tokens']} / {st['short_formulas_with_synthetic_only_tokens']} |",
                f"| Tokena izvan `train` i `synthetic` (OOV) | {st['oov_token_count']} ({st['formulas_with_oov_tokens']} formula) |",
                "",
                f"- Popis tokena samo u `synthetic`: {tok_list}",
                f"- Popis OOV tokena: {oov_list}",
            ]
        )

    # Extended pilot continuation gate
    gate = report.get("gate")
    if gate is not None:
        u = gate["human_short_cer"]
        m = gate["model_short_cer"]
        fin = gate["short_finished_rate"]
        shuf = gate["model_short_shuffled_cer"]
        ratio = gate["shuffled_ratio"]
        chk = gate["checks"]

        def _yn(ok: bool) -> str:
            return "DA" if ok else "NE"

        u_plus_25 = "—" if u is None else f"{u + 0.25:.4f}"
        u_plus_45 = "—" if u is None else f"{u + 0.45:.4f}"
        half_shuf = "—" if shuf is None else f"{0.5 * shuf:.4f}"
        ratio_str = "—" if ratio is None else f"{ratio:.4f}"

        lines.extend(
            [
                "",
                "## Prošireni uvjet za nastavak pilota",
                "",
                f"- Ishod: **{gate['outcome_hr']}** (`{gate['outcome']}`)",
            ]
        )
        model_sup_short = (systems.get("model") or {}).get("support", {}).get("short")
        if model_sup_short is not None:
            lines.append(
                f"- Podržane kratke formule (`model`): "
                f"{model_sup_short['supported']}/{model_sup_short['total']} "
                f"({_fmt_pct(model_sup_short['rate'])}; nepodržane se broje kao nezavršene s CER = 1)"
            )
        lines.extend(
            [
                "",
                "| Uvjet | Izmjereno | Prag | Ispunjen |",
                "|---|---:|---:|---|",
                f"| Sudac upotrebljiv (U = CER `human` na kratkima) | {_fmt_f(u)} | ≤ 0.3000 | {_yn(chk['judge_usable'])} |",
                f"| CER `model` na kratkima (prag prolaza) | {_fmt_f(m)} | ≤ U + 0.25 ({u_plus_25}) | {_yn(chk['cer_pass'])} |",
                f"| CER `model` na kratkima (granica potpunog pada) | {_fmt_f(m)} | ≤ U + 0.45 ({u_plus_45}) | {_yn(chk['cer_not_full_fail'])} |",
                f"| Završenost na kratkima (EOS) | {_fmt_pct(fin)} | ≥ 95.0 % | {_yn(chk['finished_rate'])} |",
                f"| Kontrola s izmiješanim oznakama (kratke, omjer {ratio_str}) | {_fmt_f(m)} | ≤ 0.5 × {_fmt_f(shuf)} ({half_shuf}) | {_yn(chk['shuffled_control'])} |",
            ]
        )
        if gate["failed_details_hr"]:
            lines.append("")
            lines.append("Neispunjeni uvjeti:")
            for item in gate["failed_details_hr"]:
                lines.append(f"- {item}")

    return "\n".join(lines) + "\n"
