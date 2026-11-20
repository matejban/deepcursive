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
from .metrics import OUTCOME_LABELS_HR, token_edit_ops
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
    """Validated per-formula evaluation record loaded from ``results.json``."""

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
) -> list[SampleRecord]:
    """Parse and validate sample records for one system from ``results.json``.

    Rely only on fields written by ``eval_legibility.py`` (including older
    revisions): ``id``, ``quartile``, ``supported``, ``ref_raw``, ``ref_canon``,
    ``pred_canon``, ``ref_tokens``, ``edits``, ``exact``, and ``finished``.
    """
    raw_samples = system_data.get("samples")
    if not isinstance(raw_samples, list):
        raise ValueError(f"System {system_name!r}: missing or invalid 'samples' list")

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
        ref_raw = entry.get("ref_raw")
        if ref_raw is None:
            ref_raw = entry.get("ref_canon") or ""
        if not isinstance(ref_raw, str):
            raise ValueError(f"System {system_name!r}: sample {sid!r} has non-string 'ref_raw'")

        if not supported:
            records.append(
                SampleRecord(
                    sample_id=sid,
                    quartile=quartile,
                    supported=False,
                    ref_raw=ref_raw,
                )
            )
            continue

        ref_canon = entry.get("ref_canon")
        if ref_canon is None:
            ref_canon = canonicalize(ref_raw)
        pred_canon = entry.get("pred_canon")
        if pred_canon is None:
            pred_raw = entry.get("pred_raw")
            if pred_raw is None:
                raise ValueError(
                    f"System {system_name!r}: supported sample {sid!r} missing 'pred_canon'/'pred_raw'"
                )
            pred_canon = canonicalize(str(pred_raw))

        ref_tokens = entry.get("ref_tokens")
        edits = entry.get("edits")
        if ref_tokens is None or edits is None:
            r_toks = tokenize(ref_canon)
            p_toks = tokenize(pred_canon)
            ops = token_edit_ops(r_toks, p_toks)
            ref_tokens = len(r_toks)
            edits = ops.distance
        else:
            ref_tokens = int(ref_tokens)
            edits = int(edits)

        exact = entry.get("exact")
        exact_bool = (edits == 0) if exact is None else bool(exact)

        finished_raw = entry.get("finished")
        finished = None if finished_raw is None else bool(finished_raw)

        records.append(
            SampleRecord(
                sample_id=sid,
                quartile=quartile,
                supported=True,
                ref_raw=ref_raw,
                ref_canon=str(ref_canon),
                pred_canon=str(pred_canon),
                ref_tokens=ref_tokens,
                edits=edits,
                exact=exact_bool,
                finished=finished,
            )
        )
    return records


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
    """Micro-CER and ExpRate over a list of supported samples."""

    count: int
    ref_tokens: int
    edits: int
    cer: float | None
    exact: int
    exprate: float | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_basic_metrics(samples: Sequence[SampleRecord]) -> BasicMetrics:
    """Compute micro-CER and ExpRate over supported ``samples``."""
    n = len(samples)
    if n == 0:
        return BasicMetrics(count=0, ref_tokens=0, edits=0, cer=None, exact=0, exprate=None)
    ref_tokens = sum(s.ref_tokens for s in samples)
    edits = sum(s.edits for s in samples)
    exact = sum(1 for s in samples if s.exact)
    cer = 0.0 if (ref_tokens == 0 and edits == 0) else edits / max(ref_tokens, 1)
    return BasicMetrics(
        count=n,
        ref_tokens=ref_tokens,
        edits=edits,
        cer=cer,
        exact=exact,
        exprate=exact / n,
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
    supported = [s for s in samples if s.supported]
    rng = np.random.default_rng(seed)
    by_q: dict[str, ShuffledSubsetResult] = {}

    for q in _ordered_quartiles(supported):
        group = sorted((s for s in supported if s.quartile == q), key=lambda s: s.sample_id)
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
    supported = sorted((s for s in samples if s.supported), key=lambda s: s.sample_id)
    n = len(supported)
    if n == 0:
        return BootstrapCI(
            count=0, cer=None, ci_low=None, ci_high=None, n_boot=n_boot, seed=seed, alpha=alpha
        )

    edits = np.asarray([s.edits for s in supported], dtype=np.int64)
    tokens = np.asarray([s.ref_tokens for s in supported], dtype=np.int64)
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
    map_a = {s.sample_id: s for s in samples_a if s.supported}
    map_b = {s.sample_id: s for s in samples_b if s.supported}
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
    """Split supported formulas into seen vs unseen canonical labels in MathWriting ``train``."""
    supported = [s for s in samples if s.supported]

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

    return SeenUnseenResult(all=_split(supported), short=_split(filter_short(supported)))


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
    """Metrics extracted from one checkpoint step's ``results.json``."""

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

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def summarize_step(
    step: int,
    results_path: str | Path,
    *,
    system: str = "model",
) -> StepSummary:
    """Extract step-level metrics from one ``results.json`` file."""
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
    supported = [r for r in all_records if r.supported]
    short_supported = filter_short(supported)
    all_m = compute_basic_metrics(supported)
    short_m = compute_basic_metrics(short_supported)
    _, _, all_fin = compute_finished_stats(supported)
    _, _, short_fin = compute_finished_stats(short_supported)

    return StepSummary(
        step=step,
        path=str(results_path),
        system=system,
        supported=len(supported),
        total=len(all_records),
        short_cer=short_m.cer,
        all_cer=all_m.cer,
        short_finished_rate=short_fin,
        all_finished_rate=all_fin,
        short_exprate=short_m.exprate,
        all_exprate=all_m.exprate,
    )


# ---------------------------------------------------------------------------
# (f) Extended pilot continuation gate (A7)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ExtendedPilotGateDecision:
    """Exhaustive, mutually exclusive extended pilot gate decision (A7)."""

    outcome: str  # judge_unusable | pass | partial_fail | full_fail
    outcome_hr: str
    passed: bool
    human_short_cer: float | None
    model_short_cer: float | None
    delta_cer: float | None
    short_finished_rate: float | None
    model_short_shuffled_cer: float | None
    shuffled_ratio: float | None
    checks: dict[str, bool]
    failed_conditions: tuple[str, ...]
    failed_details_hr: tuple[str, ...]
    reason: str
    reason_hr: str

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["failed_conditions"] = list(self.failed_conditions)
        data["failed_details_hr"] = list(self.failed_details_hr)
        return data


def _clean_float(val: float | None) -> float | None:
    if val is None:
        return None
    f = float(val)
    return f if math.isfinite(f) else None


def evaluate_extended_pilot_gate(
    human_short_cer: float | None,
    model_short_cer: float | None,
    short_finished_rate: float | None,
    model_short_shuffled_cer: float | None,
    *,
    max_judge_cer: float = 0.30,
    pass_margin: float = 0.25,
    full_fail_margin: float = 0.45,
    min_finished_rate: float = 0.95,
    max_shuffled_ratio: float = 0.50,
) -> ExtendedPilotGateDecision:
    """Evaluate the extended A7 pilot continuation gate.

    Outcomes partition the entire input space into 4 mutually exclusive cases:

    1. ``judge_unusable`` ("sudac neupotrebljiv"): ``U`` missing or ``U > 0.30``.
    2. ``full_fail`` ("potpun pad"): ``U <= 0.30`` and (``M`` missing or ``M > U + 0.45``).
    3. ``pass`` ("prolaz"): ``U <= 0.30`` and ``M <= U + 0.25`` and
       ``finished >= 0.95`` and ``M <= 0.5 * S`` (with ``S > 0``).
    4. ``partial_fail`` ("djelomičan pad"): everything else (``U <= 0.30`` and
       ``M <= U + 0.45``, with at least one pass condition unmet).
    """
    eps = 1e-12
    u = _clean_float(human_short_cer)
    m = _clean_float(model_short_cer)
    fin = _clean_float(short_finished_rate)
    shuf = _clean_float(model_short_shuffled_cer)

    delta = None if (u is None or m is None) else (m - u)
    ratio = None if (m is None or shuf is None or shuf <= 0.0) else (m / shuf)

    judge_usable = (u is not None) and (u <= max_judge_cer + eps)
    cer_not_full_fail = (u is not None and m is not None) and (m <= u + full_fail_margin + eps)
    cer_pass = (u is not None and m is not None) and (m <= u + pass_margin + eps)
    finished_ok = (fin is not None) and (fin >= min_finished_rate - eps)
    control_ok = (
        m is not None
        and shuf is not None
        and shuf > 0.0
        and m <= max_shuffled_ratio * shuf + eps
    )

    checks = {
        "judge_usable": judge_usable,
        "cer_pass": cer_pass,
        "cer_not_full_fail": cer_not_full_fail,
        "finished_rate": finished_ok,
        "shuffled_control": control_ok,
    }

    # Branch 1: judge_unusable
    if not judge_usable:
        if u is None:
            detail_hr = "nema podržanih kratkih ljudskih formula za mjerenje U"
            reason = "No supported human short formulas to measure U."
        else:
            detail_hr = f"U = {u:.4f} > {max_judge_cer:.2f} (granica upotrebljivosti suca)"
            reason = f"Human short CER U={u:.4f} exceeds usability limit {max_judge_cer:.2f}."
        return ExtendedPilotGateDecision(
            outcome="judge_unusable",
            outcome_hr=OUTCOME_LABELS_HR["judge_unusable"],
            passed=False,
            human_short_cer=u,
            model_short_cer=m,
            delta_cer=delta,
            short_finished_rate=fin,
            model_short_shuffled_cer=shuf,
            shuffled_ratio=ratio,
            checks=checks,
            failed_conditions=("judge_cer",),
            failed_details_hr=(detail_hr,),
            reason=reason,
            reason_hr=detail_hr,
        )

    assert u is not None  # guaranteed by judge_usable

    def _collect_secondary_failures(
        codes: list[str], details_hr: list[str], details_en: list[str]
    ) -> None:
        if not finished_ok:
            codes.append("finished_rate")
            if fin is None:
                details_hr.append("udio završenih kratkih formula nije dostupan")
                details_en.append("short EOS completion rate is missing")
            else:
                details_hr.append(
                    f"završenost na kratkima {100.0 * fin:.1f} % < {100.0 * min_finished_rate:.1f} %"
                )
                details_en.append(
                    f"short finished rate {fin:.4f} < {min_finished_rate:.2f}"
                )
        if not control_ok:
            codes.append("shuffled_control")
            if shuf is None or shuf <= 0.0:
                details_hr.append("kontrola s izmiješanim oznakama nije dostupna")
                details_en.append("shuffled-label control CER is unavailable")
            elif m is None:
                details_hr.append("CER modela nije dostupan za kontrolu s izmiješanim oznakama")
                details_en.append("model CER missing for shuffled control")
            else:
                limit = max_shuffled_ratio * shuf
                details_hr.append(
                    f"kontrola s izmiješanim oznakama: CER {m:.4f} > "
                    f"{max_shuffled_ratio:.2f} × {shuf:.4f} ({limit:.4f}, omjer {m / shuf:.3f})"
                )
                details_en.append(
                    f"shuffled control failed: {m:.4f} > {max_shuffled_ratio:.2f} * {shuf:.4f} ({limit:.4f})"
                )

    # Branch 2: full_fail (model CER missing or > U + 0.45)
    if m is None or not cer_not_full_fail:
        codes: list[str] = []
        details_hr: list[str] = []
        details_en: list[str] = []
        if m is None:
            codes.append("model_cer")
            details_hr.append("model nema podržanih kratkih formula")
            details_en.append("model supported zero short formulas")
        else:
            codes.append("model_cer_full_fail")
            limit_ff = u + full_fail_margin
            details_hr.append(
                f"CER modela na kratkima {m:.4f} > U + {full_fail_margin:.2f} ({limit_ff:.4f})"
            )
            details_en.append(
                f"model short CER {m:.4f} exceeds U+{full_fail_margin:.2f} ({limit_ff:.4f})"
            )
        _collect_secondary_failures(codes, details_hr, details_en)
        return ExtendedPilotGateDecision(
            outcome="full_fail",
            outcome_hr=OUTCOME_LABELS_HR["full_fail"],
            passed=False,
            human_short_cer=u,
            model_short_cer=m,
            delta_cer=delta,
            short_finished_rate=fin,
            model_short_shuffled_cer=shuf,
            shuffled_ratio=ratio,
            checks=checks,
            failed_conditions=tuple(codes),
            failed_details_hr=tuple(details_hr),
            reason="; ".join(details_en),
            reason_hr="; ".join(details_hr),
        )

    # Branch 3: pass
    if cer_pass and finished_ok and control_ok:
        assert fin is not None and shuf is not None
        reason_en = (
            f"model short CER {m:.4f} <= U+{pass_margin:.2f} ({u + pass_margin:.4f}), "
            f"short finished {100.0 * fin:.1f}% >= {100.0 * min_finished_rate:.1f}%, "
            f"shuffled control {m:.4f} <= {max_shuffled_ratio:.2f}*{shuf:.4f} ({max_shuffled_ratio * shuf:.4f})"
        )
        reason_hr = (
            f"CER modela na kratkima {m:.4f} ≤ U + {pass_margin:.2f} ({u + pass_margin:.4f}), "
            f"završenost {100.0 * fin:.1f} % ≥ {100.0 * min_finished_rate:.1f} %, "
            f"kontrola {m:.4f} ≤ {max_shuffled_ratio:.2f} × {shuf:.4f} ({max_shuffled_ratio * shuf:.4f})"
        )
        return ExtendedPilotGateDecision(
            outcome="pass",
            outcome_hr=OUTCOME_LABELS_HR["pass"],
            passed=True,
            human_short_cer=u,
            model_short_cer=m,
            delta_cer=delta,
            short_finished_rate=fin,
            model_short_shuffled_cer=shuf,
            shuffled_ratio=ratio,
            checks=checks,
            failed_conditions=(),
            failed_details_hr=(),
            reason=reason_en,
            reason_hr=reason_hr,
        )

    # Branch 4: partial_fail (everything else: U <= 0.30, M <= U + 0.45, >=1 pass condition unmet)
    codes = []
    details_hr = []
    details_en = []
    if not cer_pass:
        codes.append("model_cer")
        limit_pass = u + pass_margin
        details_hr.append(
            f"CER modela na kratkima {m:.4f} > U + {pass_margin:.2f} ({limit_pass:.4f})"
        )
        details_en.append(
            f"model short CER {m:.4f} > U+{pass_margin:.2f} ({limit_pass:.4f})"
        )
    _collect_secondary_failures(codes, details_hr, details_en)
    return ExtendedPilotGateDecision(
        outcome="partial_fail",
        outcome_hr=OUTCOME_LABELS_HR["partial_fail"],
        passed=False,
        human_short_cer=u,
        model_short_cer=m,
        delta_cer=delta,
        short_finished_rate=fin,
        model_short_shuffled_cer=shuf,
        shuffled_ratio=ratio,
        checks=checks,
        failed_conditions=tuple(codes),
        failed_details_hr=tuple(details_hr),
        reason="; ".join(details_en),
        reason_hr="; ".join(details_hr),
    )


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

    if human_path is not None:
        human_results = load_results_json(human_path)
        hdata = human_results["systems"].get("human")
        if not isinstance(hdata, dict) or not hdata.get("available", True):
            raise ValueError(f"--human file {human_path} does not contain an available 'human' system")
        systems_raw["human"] = hdata

    avail_samples: dict[str, list[SampleRecord]] = {}
    all_records_by_sys: dict[str, list[SampleRecord]] = {}
    for name, sdata in systems_raw.items():
        if not sdata.get("available", True):
            continue
        parsed = extract_system_samples(sdata, system_name=name)
        all_records_by_sys[name] = parsed
        avail_samples[name] = [r for r in parsed if r.supported]

    # Per-system basic metrics, finished rates, shuffled controls, bootstrap CIs
    per_system: dict[str, dict[str, Any]] = {}
    shuffled_by_sys: dict[str, ShuffledControlResult] = {}
    for name, supported in avail_samples.items():
        short_supported = filter_short(supported)
        all_m = compute_basic_metrics(supported)
        short_m = compute_basic_metrics(short_supported)
        all_fin_done, all_fin_tot, all_fin_rate = compute_finished_stats(supported)
        short_fin_done, short_fin_tot, short_fin_rate = compute_finished_stats(short_supported)

        shuf = evaluate_shuffled_control(supported, seed=seed)
        shuffled_by_sys[name] = shuf

        boot_all = bootstrap_cer(supported, n_boot=n_boot, seed=seed)
        boot_short = bootstrap_cer(short_supported, n_boot=n_boot, seed=seed)

        per_system[name] = {
            "total": len(all_records_by_sys[name]),
            "supported": len(supported),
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

    # Paired bootstrap diff: model - human on intersection
    model_minus_human: dict[str, Any] | None = None
    if "human" in avail_samples and "model" in avail_samples:
        h_all = avail_samples["human"]
        m_all = avail_samples["model"]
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
            name: evaluate_seen_unseen(supported, train_idx.canonical_labels).to_dict()
            for name, supported in avail_samples.items()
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

    # (f) Extended pilot continuation gate (always uses primary N=1 'model' vs 'human')
    if "human" in per_system and "model" in per_system:
        u_short = per_system["human"]["metrics"]["short"]["cer"]
        m_short = per_system["model"]["metrics"]["short"]["cer"]
        short_fin = per_system["model"]["finished"]["short"]["rate"]
        m_shuf_short = shuffled_by_sys["model"].short.shuffled_cer
        gate_decision = evaluate_extended_pilot_gate(
            u_short, m_short, short_fin, m_shuf_short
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
            lines.append(
                f"| {row['step']} | {row['supported']}/{row['total']} | "
                f"{_fmt_f(row['short_cer'])} | {_fmt_f(row['all_cer'])} | "
                f"{_fmt_pct(row['short_finished_rate'])} | {_fmt_pct(row['all_finished_rate'])} | "
                f"{_fmt_pct(row['short_exprate'])} | {_fmt_pct(row['all_exprate'])} |"
            )

    final = report.get("final")
    if final is None:
        return "\n".join(lines) + "\n"

    systems: dict[str, dict[str, Any]] = final["systems"]
    subset_names = (("short", "kratke (q1+q2)"), ("all", "sve"))

    # Bootstrap CIs + basic metrics
    lines.extend(
        [
            "",
            "## Intervali pouzdanosti za CER (bootstrap 95 %)",
            "",
            "| Sustav | Podskup | n | CER | 95 % IP | ExpRate | Završenost |",
            "|---|---|---:|---:|---|---:|---:|",
        ]
    )
    for sys_name, sdata in systems.items():
        for key, label in subset_names:
            m = sdata["metrics"][key]
            b = sdata["bootstrap"][key]
            fin = sdata["finished"][key]["rate"]
            lines.append(
                f"| `{sys_name}` | {label} | {m['count']} | {_fmt_f(m['cer'])} | "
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
