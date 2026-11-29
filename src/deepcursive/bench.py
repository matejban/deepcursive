"""Coverage benchmark runner, scoring, judge calibration, and reporting.

Implements the coverage benchmark defined in decision note
``2026-11-21-benchmark-pokrivenosti.md`` and ``bench/README.md``:

- ``symbols.tsv`` (365 symbols in carrier formulas, plus optional standalone)
- ``formulas.tsv`` (262 formulas across levels 1..4)
- ``text_hr.tsv`` (450 items) and ``text_en.tsv`` (310 items)
- ``documents/*.md`` (3 markdown documents)

Systems evaluated:
- ``print``: generic symbol-bank renderer (:class:`MathtextEngine`)
- ``style:IME``: personal style pack (:func:`deepcursive.styles.load_style`)
- ``model:<CHECKPOINT>``: neural formula model (after MathWriting rewrite, strict
  raw-LaTeX alongside it, and system-with-fallback where unsupported items fall
  back to the renderer).
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Mapping, Sequence
import csv
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import time
from typing import Any, Protocol, runtime_checkable

import numpy as np
from PIL import Image

from .document import Document, Paragraph, Text
from .engines.base import UnsupportedFormula
from .engines.mathtext import MathtextEngine
from .eval.controls import load_or_build_train_index
from .eval.judges import FakeJudge, Judge
from .eval.metrics import token_edit_ops
from .eval.runner import DEFAULT_RASTER_CONFIG_PATH, build_judge, load_raster_config
from .eval.systems import EvalFormula, ModelSystem, ScrawlerSystem
from .glyphs import TEXT_FONT, Coverage, GlyphWriter, glyph_outline
from .ink import Ink, Stroke
from .latexnorm import canonicalize
from .markdown import parse_markdown
from .model.latex_tokens import LatexVocab, tokenize
from .paths import REPO_ROOT, data_dir, mathwriting_dir
from .raster import rasterize
from .render import render_document
from .scrawler_glyphs import GlyphSource, ScrawlerGlyphSource
from .styles import StyleWriter, load_pack, load_style
from .symbols import SymbolBank, SymbolBankUnavailable, default_bank

DEFAULT_BENCH_DIR = REPO_ROOT / "bench"

# Failure reason labels (Croatian) required by the specification.
REASON_UNSUPPORTED = "nije podržano"
REASON_OUT_OF_VOCAB = "izvan rječnika"
REASON_JUDGE_BLIND = "sudac ne čita ni ljudski ni tiskani uzor"
REASON_MISREAD = "krivo pročitano"

ALL_FAILURE_REASONS: tuple[str, ...] = (
    REASON_UNSUPPORTED,
    REASON_OUT_OF_VOCAB,
    REASON_JUDGE_BLIND,
    REASON_MISREAD,
)

# Standalone symbol confusable groups (specification §Metrike i prolaz).
CONFUSABLE_GROUPS: tuple[frozenset[str], ...] = (
    frozenset({"0", "O", "o", r"\circ", r"\emptyset", r"\varnothing"}),
    frozenset({"1", "l", "I", "|", r"\mid", r"\vert", "/"}),
    frozenset({"x", "X", r"\times", r"\chi"}),
    frozenset({".", ",", r"\cdot", r"\bullet"}),
    frozenset({"-", "_", r"\sim", r"\overline"}),
    frozenset({"c", "C", r"\subset"}),
    frozenset({"u", "U", "v", "V", r"\cup", r"\vee", r"\nu", r"\upsilon"}),
    frozenset({"p", "P", r"\rho"}),
    frozenset({"w", "W", r"\omega"}),
    frozenset({"z", "Z"}),
    frozenset({"s", "S"}),
    frozenset({"k", "K"}),
)


# ---------------------------------------------------------------------------
# TextJudge interface (two slots in report: local recognizer + VLM)
# ---------------------------------------------------------------------------


@runtime_checkable
class TextJudge(Protocol):
    """Interface for handwritten text recognizers (local recognizer or VLM)."""

    name: str
    kind: str  # "local" or "vlm"

    def read_lines(self, images: Sequence[Image.Image], *, lang: str = "hr") -> list[str]:
        """Recognize handwritten text images and return one transcribed string each."""
        ...


# ---------------------------------------------------------------------------
# TSV data structures and loaders
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SymbolBenchItem:
    id: str
    latex: str
    category: str
    carrier: str
    in_model_vocab: bool
    in_model_vocab_after_rewrite: bool
    carrier_in_model_vocab: bool
    in_renderer: bool
    renderer_how: str
    carrier_in_renderer: bool
    carrier_renderer_how: str


@dataclass(frozen=True)
class FormulaBenchItem:
    id: str
    level: int
    constructs: tuple[str, ...]
    latex: str
    tokens_in_model_vocab: bool
    in_model_vocab_after_rewrite: bool
    in_renderer: bool
    renderer_how: str
    n_tokens: int
    oov_tokens: tuple[str, ...]


@dataclass(frozen=True)
class TextBenchItem:
    id: str
    kind: str
    text: str
    lang: str


def _yn(val: str) -> bool:
    return val.strip().lower() == "yes"


def _read_tsv_rows(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"Benchmark TSV file not found: {path}")
    with path.open("r", encoding="utf-8") as fh:
        non_comment = [line for line in fh if not line.startswith("#") and line.strip()]
    reader = csv.DictReader(non_comment, delimiter="\t", quoting=csv.QUOTE_NONE)
    return list(reader)


def load_symbols_tsv(path: str | Path | None = None, *, limit: int | None = None) -> list[SymbolBenchItem]:
    tsv_path = Path(path) if path is not None else (DEFAULT_BENCH_DIR / "symbols.tsv")
    rows = _read_tsv_rows(tsv_path)
    if limit is not None:
        rows = rows[:limit]
    items: list[SymbolBenchItem] = []
    for r in rows:
        items.append(
            SymbolBenchItem(
                id=r["id"],
                latex=r["latex"],
                category=r["category"],
                carrier=r["carrier"],
                in_model_vocab=_yn(r["in_model_vocab"]),
                in_model_vocab_after_rewrite=_yn(r["in_model_vocab_after_rewrite"]),
                carrier_in_model_vocab=_yn(r["carrier_in_model_vocab"]),
                in_renderer=_yn(r["in_renderer"]),
                renderer_how=r["renderer_how"],
                carrier_in_renderer=_yn(r["carrier_in_renderer"]),
                carrier_renderer_how=r["carrier_renderer_how"],
            )
        )
    return items


def load_formulas_tsv(path: str | Path | None = None, *, limit: int | None = None) -> list[FormulaBenchItem]:
    tsv_path = Path(path) if path is not None else (DEFAULT_BENCH_DIR / "formulas.tsv")
    rows = _read_tsv_rows(tsv_path)
    if limit is not None:
        rows = rows[:limit]
    items: list[FormulaBenchItem] = []
    for r in rows:
        oov_raw = (r.get("oov_tokens") or "").strip()
        oov = tuple(oov_raw.split()) if oov_raw else ()
        constructs = tuple(c.strip() for c in r["constructs"].split(",") if c.strip())
        items.append(
            FormulaBenchItem(
                id=r["id"],
                level=int(r["level"]),
                constructs=constructs,
                latex=r["latex"],
                tokens_in_model_vocab=_yn(r["tokens_in_model_vocab"]),
                in_model_vocab_after_rewrite=_yn(r["in_model_vocab_after_rewrite"]),
                in_renderer=_yn(r["in_renderer"]),
                renderer_how=r["renderer_how"],
                n_tokens=int(r["n_tokens"]),
                oov_tokens=oov,
            )
        )
    return items


def load_text_tsv(
    path: str | Path,
    *,
    lang: str = "hr",
    limit: int | None = None,
) -> list[TextBenchItem]:
    tsv_path = Path(path)
    rows = _read_tsv_rows(tsv_path)
    if limit is not None:
        rows = rows[:limit]
    return [
        TextBenchItem(id=r["id"], kind=r["kind"], text=r["text"], lang=lang)
        for r in rows
    ]


# ---------------------------------------------------------------------------
# MathWriting rewrite for the formula model (bench/README.md)
# ---------------------------------------------------------------------------

_MODEL_DROP_CMDS: frozenset[str] = frozenset(
    {
        r"\left",
        r"\right",
        r"\middle",
        r"\big",
        r"\Big",
        r"\bigg",
        r"\Bigg",
        r"\bigl",
        r"\bigr",
        r"\Bigl",
        r"\Bigr",
        r"\biggl",
        r"\biggr",
        r"\Biggl",
        r"\Biggr",
        r"\bigm",
        r"\Bigm",
        r"\biggm",
        r"\Biggm",
        r"\displaystyle",
        r"\textstyle",
        r"\scriptstyle",
        r"\scriptscriptstyle",
        r"\limits",
        r"\nolimits",
        r"\,",
        r"\:",
        r"\;",
        r"\!",
        r"\ ",
        r"\quad",
        r"\qquad",
    }
)

_MODEL_SYNONYMS: dict[str, str] = {
    r"\to": r"\rightarrow",
    r"\gets": r"\leftarrow",
    r"\implies": r"\Rightarrow",
    r"\impliedby": r"\Leftarrow",
    r"\bar": r"\overline",
    r"\leq": r"\le",
    r"\geq": r"\ge",
    r"\neq": r"\ne",
    r"\lnot": r"\neg",
    r"\land": r"\wedge",
    r"\lor": r"\vee",
    r"\lbrace": r"\{",
    r"\rbrace": r"\}",
    r"\vert": "|",
    r"\lvert": "|",
    r"\rvert": "|",
    r"\Vert": r"\|",
    r"\lVert": r"\|",
    r"\rVert": r"\|",
    r"\tfrac": r"\frac",
    r"\dfrac": r"\frac",
    r"\cfrac": r"\frac",
    r"\ldots": ". . .",
    r"\dots": ". . .",
    r"\cdots": r"\cdot \cdot \cdot",
}

_MODEL_FUNCS: dict[str, str] = {
    "\\" + fname: " ".join(fname)
    for fname in (
        "sin",
        "cos",
        "tan",
        "cot",
        "sec",
        "csc",
        "arcsin",
        "arccos",
        "arctan",
        "sinh",
        "cosh",
        "tanh",
        "coth",
        "exp",
        "log",
        "ln",
        "lg",
        "lim",
        "limsup",
        "liminf",
        "sup",
        "inf",
        "max",
        "min",
        "arg",
        "deg",
        "det",
        "dim",
        "gcd",
        "hom",
        "ker",
        "Pr",
        "bmod",
    )
}

_MODEL_MATRICES: dict[str, tuple[str, str]] = {
    "pmatrix": ("(", ")"),
    "bmatrix": ("[", "]"),
    "Bmatrix": (r"\{", r"\}"),
    "vmatrix": ("|", "|"),
    "Vmatrix": (r"\|", r"\|"),
    "cases": (r"\{", ""),
    "array": ("", ""),
    "aligned": ("", ""),
}


def rewrite_for_model(latex: str) -> str:
    """Rewrite LaTeX into MathWriting label conventions without changing meaning.

    Follows the exact rules documented in ``bench/README.md``:
    - drop ``\\left``, ``\\right``, ``\\big…``, ``\\displaystyle``, spacing commands;
    - notation synonyms: ``\\to``->``\\rightarrow``, ``\\bar``->``\\overline``,
      ``\\leq``->``\\le`` (and the other synonyms in ``_MODEL_SYNONYMS``),
      ``'``->``^{\\prime}``, ``\\ldots``->``. . .``;
    - standard function names (``\\sin``, ``\\log``, ``\\lim``, ``\\max``…) and
      plain text/upright roman (``\\text{}``, ``\\mathrm{}``) spelled as letters;
    - ``pmatrix``, ``bmatrix``, ``vmatrix``, ``Vmatrix``, ``Bmatrix``, ``cases``,
      ``array``, ``aligned`` as delimiters around ``matrix``.

    Semantic font/operator wrappers (``\\mathbf``, ``\\mathit``, ``\\operatorname``,
    ``\\mathcal``, ``\\mathfrak``) are intentionally NOT rewritten so items that
    require them remain out-of-vocabulary rather than becoming a different formula.
    """
    s = re.sub(r"\\left\s*\.", " ", latex)
    s = re.sub(r"\\right\s*\.", " ", s)
    s = s.replace(r"\not\in", r"\notin").replace(r"\not=", r"\ne")
    s = re.sub(r"\\pmod\s*\{([^{}]*)\}", r"( m o d \1 )", s)
    for tag in ("text", "mathrm"):
        s = re.sub(
            r"\\" + tag + r"\s*\{([^{}]*)\}",
            lambda m: " ".join(c for c in m.group(1) if not c.isspace()),
            s,
        )
    for env, (left, right) in _MODEL_MATRICES.items():
        if env == "array":
            s = re.sub(r"\\begin\{array\}\s*(?:\[[tbc]\]\s*)?\{[^{}]*\}", r"\\begin{matrix}", s)
            s = s.replace(r"\end{array}", r"\end{matrix}")
        else:
            s = s.replace(f"\\begin{{{env}}}", (left + " " if left else "") + r"\begin{matrix}")
            s = s.replace(f"\\end{{{env}}}", r"\end{matrix}" + (" " + right if right else ""))
    s = re.sub(r"'+", lambda m: "^{" + " ".join([r"\prime"] * len(m.group(0))) + "}", s)
    out: list[str] = []
    for tok in tokenize(s):
        if tok in _MODEL_DROP_CMDS:
            continue
        if tok in _MODEL_SYNONYMS:
            out.append(_MODEL_SYNONYMS[tok])
        elif tok in _MODEL_FUNCS:
            out.append(_MODEL_FUNCS[tok])
        else:
            out.append(tok)
    return " ".join(out)


# ---------------------------------------------------------------------------
# Benchmark-only equivalent spellings (latexnorm.canonicalize is untouched)
# ---------------------------------------------------------------------------

BENCH_EQUIVALENT_TOKENS: dict[str, str] = {
    r"\iff": r"\Leftrightarrow",
    r"\bot": r"\perp",
    r"\longrightarrow": r"\rightarrow",
}

_BENCH_EQUIV_CMD_RE = re.compile(r"\\(?:iff|bot|longrightarrow)(?![a-zA-Z])")
_BENCH_DECIMAL_COMMA_RE = re.compile(r"(?<=\d)\s*\{\s*,\s*\}\s*(?=\d)")


def _bench_canonicalize_keep_decimal_comma(latex: str) -> str:
    s = canonicalize(latex)
    return _BENCH_EQUIV_CMD_RE.sub(lambda m: BENCH_EQUIVALENT_TOKENS[m.group(0)], s)


def bench_canonicalize(latex: str) -> str:
    """Canonicalize LaTeX for benchmark scoring only (does not alter ``latexnorm``).

    Applies :func:`deepcursive.latexnorm.canonicalize` followed by the
    benchmark-only equivalent spellings documented in ``bench/README.md``:
    - ``\\iff`` <-> ``\\Leftrightarrow``
    - ``\\perp`` <-> ``\\bot``
    - ``\\longrightarrow`` <-> ``\\rightarrow``
    - LaTeX decimal comma ``{,}`` between digits (``0{,}5``) <-> decimal point
      (``0.5``); bare commas (e.g. ``f(1,2)``, ``(1,2)``) remain commas.
    """
    s = _BENCH_DECIMAL_COMMA_RE.sub(".", latex)
    return _bench_canonicalize_keep_decimal_comma(s)


def _bench_formula_ref_token_variants(ref_latex: str) -> list[list[str]]:
    """Canonical token sequences accepted for a benchmark formula reference.

    Always includes ``tokenize(bench_canonicalize(ref_latex))``. When the
    reference explicitly writes a LaTeX decimal comma ``{,}`` between digits
    (e.g. ``3{,}14``), also accepts the literal-comma canonical form
    (``3,14``) so an accurate recognizer reading the drawn comma still passes,
    while bare commas in references (e.g. ``f(1,2)``) never match ``.``.
    """
    primary = bench_canonicalize(ref_latex)
    variants = [tokenize(primary)]
    if _BENCH_DECIMAL_COMMA_RE.search(ref_latex):
        literal_comma = _bench_canonicalize_keep_decimal_comma(ref_latex)
        if literal_comma != primary:
            variants.append(tokenize(literal_comma))
    return variants


# ---------------------------------------------------------------------------
# Symbol alignment and pass rules
# ---------------------------------------------------------------------------


def reliable_threshold(num_seeds: int) -> int:
    """Minimum passing seeds for 'pouzdano' (4 of 5; scales as ceil(4*K/5))."""
    if num_seeds < 1:
        raise ValueError(f"num_seeds must be >= 1, got {num_seeds}")
    return max(1, int(math.ceil(4 * num_seeds / 5)))


def _find_target_spans(sym_toks: list[str], ref_toks: list[str]) -> list[tuple[int, int]]:
    """Locate contiguous span(s) ``(start, end)`` of ``sym_toks`` inside ``ref_toks``."""
    candidates = [sym_toks]
    if len(sym_toks) > 1 and sym_toks[0].isalpha():
        # Handles e.g. sym-acc-013 (latex="a'", carrier="f'(x)=0") where base letter differs
        candidates.append(sym_toks[1:])
    for cand in candidates:
        if not cand:
            continue
        m = len(cand)
        spans = [
            (i, i + m)
            for i in range(len(ref_toks) - m + 1)
            if ref_toks[i : i + m] == cand
        ]
        if spans:
            return spans
    # Fallback: match individual non-brace tokens in order
    content = [t for t in sym_toks if t not in ("{", "}")] or sym_toks
    spans = []
    for i, tok in enumerate(ref_toks):
        if tok in content:
            spans.append((i, i + 1))
    return spans


def aligned_matched_ref_indices(
    ref_toks: Sequence[str],
    pred_toks: Sequence[str],
    preferred_ref_indices: frozenset[int] = frozenset(),
) -> set[int]:
    """Return reference indices matched identically in an optimal Levenshtein alignment.

    Among minimum-edit-distance alignments, prefers those that maximize exact
    matches on ``preferred_ref_indices`` and then total exact matches.
    """
    m, n = len(ref_toks), len(pred_toks)
    # dp[i][j] = (edits, -preferred_matches, -total_matches)
    dp: list[list[tuple[int, int, int]]] = [[(0, 0, 0)] * (n + 1) for _ in range(m + 1)]
    for j in range(1, n + 1):
        dp[0][j] = (j, 0, 0)
    for i in range(1, m + 1):
        dp[i][0] = (i, 0, 0)
        r_tok = ref_toks[i - 1]
        is_pref = 1 if (i - 1) in preferred_ref_indices else 0
        for j in range(1, n + 1):
            p_tok = pred_toks[j - 1]
            d0, pm0, tm0 = dp[i - 1][j - 1]
            if r_tok == p_tok:
                cand_diag = (d0, pm0 - is_pref, tm0 - 1)
            else:
                cand_diag = (d0 + 1, pm0, tm0)
            d1, pm1, tm1 = dp[i - 1][j]
            cand_del = (d1 + 1, pm1, tm1)
            d2, pm2, tm2 = dp[i][j - 1]
            cand_ins = (d2 + 1, pm2, tm2)
            best = cand_diag
            if cand_del < best:
                best = cand_del
            if cand_ins < best:
                best = cand_ins
            dp[i][j] = best

    matched: set[int] = set()
    i, j = m, n
    while i > 0 and j > 0:
        r_tok = ref_toks[i - 1]
        p_tok = pred_toks[j - 1]
        is_pref = 1 if (i - 1) in preferred_ref_indices else 0
        d0, pm0, tm0 = dp[i - 1][j - 1]
        if r_tok == p_tok and dp[i][j] == (d0, pm0 - is_pref, tm0 - 1):
            matched.add(i - 1)
            i -= 1
            j -= 1
        elif r_tok != p_tok and dp[i][j] == (d0 + 1, pm0, tm0):
            i -= 1
            j -= 1
        elif dp[i][j] == (dp[i - 1][j][0] + 1, dp[i - 1][j][1], dp[i - 1][j][2]):
            i -= 1
        else:
            j -= 1
    return matched


def symbol_matched_in_carrier(
    symbol_latex: str,
    carrier_latex: str,
    pred_latex: str,
) -> bool:
    """Return True if the target symbol is matched at the right place in ``carrier_latex``."""
    sym_canon = bench_canonicalize(symbol_latex)
    ref_canon = bench_canonicalize(carrier_latex)
    pred_canon = bench_canonicalize(pred_latex)
    sym_toks = tokenize(sym_canon)
    ref_toks = tokenize(ref_canon)
    pred_toks = tokenize(pred_canon)
    if not sym_toks or not ref_toks or not pred_toks:
        return False

    spans = _find_target_spans(sym_toks, ref_toks)
    if not spans:
        return False

    preferred = frozenset(idx for s, e in spans for idx in range(s, e))
    matched = aligned_matched_ref_indices(ref_toks, pred_toks, preferred)

    for start, end in spans:
        req = [idx for idx in range(start, end) if ref_toks[idx] not in ("{", "}")]
        if not req:
            req = list(range(start, end))
        if all(idx in matched for idx in req):
            return True
    return False


def symbol_alone_matched(symbol_latex: str, pred_latex: str) -> bool:
    """Return True if a standalone symbol prediction matches (allowing confusable groups)."""
    ref_c = bench_canonicalize(symbol_latex).strip()
    pred_c = bench_canonicalize(pred_latex).strip()
    if not ref_c or not pred_c:
        return False
    if ref_c == pred_c:
        return True
    for group in CONFUSABLE_GROUPS:
        if ref_c in group and pred_c in group:
            return True
    return False


# ---------------------------------------------------------------------------
# Token frequency weights and judge calibration caches ($DEEPCURSIVE_DATA/cache)
# ---------------------------------------------------------------------------


def _cache_dir() -> Path:
    return data_dir() / "cache"


def _load_train_seen_labels(
    *,
    cache_dir: Path | None = None,
) -> frozenset[str]:
    """Load canonical MathWriting ``train`` labels from cache without scanning raw InkMLs in tests."""
    candidates = []
    if cache_dir is not None:
        candidates.append(Path(cache_dir) / "mathwriting_train_labels.json")
    candidates.append(_cache_dir() / "mathwriting_train_labels.json")
    for path in candidates:
        if path.is_file():
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(data.get("canonical_labels"), list):
                    return frozenset(data["canonical_labels"])
            except (OSError, ValueError, TypeError):
                pass
    if cache_dir is not None:
        return frozenset()
    idx = load_or_build_train_index(cache_dir=cache_dir)
    return idx.canonical_labels if idx.available else frozenset()


def load_or_build_token_frequencies(
    *,
    cache_dir: Path | None = None,
) -> dict[str, float]:
    """Return ``{token: relative_frequency}`` from MathWriting ``train``.

    Computed locally from ``$DEEPCURSIVE_DATA/prepared/v2/train.npz`` (or
    ``$DEEPCURSIVE_DATA/mathwriting-2024/train``) and cached in
    ``$DEEPCURSIVE_DATA/cache/mathwriting_train_token_freqs.json`` with relative
    frequencies rounded to 6 and 3 decimals. Returns an empty dict if no dataset
    is present (e.g. ``DEEPCURSIVE_DATA=/nonexistent``).
    """
    cdir = Path(cache_dir) if cache_dir is not None else _cache_dir()
    cache_path = cdir / "mathwriting_train_token_freqs.json"
    if cache_path.is_file():
        try:
            payload = json.loads(cache_path.read_text(encoding="utf-8"))
            if isinstance(payload.get("frequencies"), dict):
                return {str(k): float(v) for k, v in payload["frequencies"].items()}
        except (OSError, ValueError, TypeError):
            pass

    meta_path = data_dir() / "prepared" / "v2" / "meta.json"
    train_npz = data_dir() / "prepared" / "v2" / "train.npz"
    counts_map: Counter[str] = Counter()

    if meta_path.is_file() and train_npz.is_file():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            vocab = list(meta["latex_vocab"])
            with np.load(train_npz) as z:
                lt = z["latex"]
                bc = np.bincount(lt, minlength=len(vocab))
            for idx in range(4, len(vocab)):
                if bc[idx] > 0:
                    counts_map[vocab[idx]] = int(bc[idx])
        except Exception:
            counts_map.clear()

    if not counts_map:
        train_dir = mathwriting_dir() / "train"
        if not train_dir.is_dir():
            return {}
        from .eval.controls import read_inkml_label

        for entry in os.scandir(train_dir):
            if entry.name.endswith(".inkml") and entry.is_file():
                try:
                    lbl = read_inkml_label(Path(entry.path))
                except Exception:
                    continue
                if lbl:
                    counts_map.update(tokenize(lbl))

    total = sum(counts_map.values())
    if total <= 0:
        return {}

    freqs = {tok: count / total for tok, count in sorted(counts_map.items(), key=lambda kv: -kv[1])}
    freqs_3dec = {tok: round(val, 3) for tok, val in freqs.items()}
    try:
        cdir.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(
            json.dumps(
                {
                    "license": "CC BY-NC-SA 4.0 (derived from Google MathWriting train)",
                    "total_tokens": total,
                    "frequencies_3dec": freqs_3dec,
                    "frequencies": {tok: round(val, 8) for tok, val in freqs.items()},
                },
                indent=2,
                ensure_ascii=False,
            )
            + "\n",
            encoding="utf-8",
        )
    except OSError:
        pass
    return freqs


def symbol_frequency_weight(symbol_latex: str, token_freqs: Mapping[str, float]) -> float | None:
    """Relative frequency weight of a symbol in MathWriting ``train``.

    Returns ``None`` when ``token_freqs`` is empty (dataset unavailable) or
    when any token of the symbol (after :func:`rewrite_for_model`) is absent
    from ``token_freqs`` or has non-positive frequency. Otherwise returns the
    observed relative frequency of the symbol's primary token.
    """
    if not token_freqs:
        return None
    rew = rewrite_for_model(symbol_latex)
    toks = [t for t in tokenize(rew) if t not in ("{", "}", "^", "_")]
    if not toks:
        toks = tokenize(rew) or tokenize(symbol_latex)
    if not toks:
        return None
    if any(float(token_freqs.get(t, 0.0)) <= 0.0 for t in toks):
        return None
    # Primary token of the symbol (e.g. \hat for \hat{a}, \prime for a')
    primary = toks[0]
    for tok in toks:
        if tok.startswith("\\") or not tok.isalpha():
            primary = tok
            break
    val = float(token_freqs.get(primary, 0.0))
    return val if val > 0.0 else None


def formula_frequency_weight(formula_latex: str, token_freqs: Mapping[str, float]) -> float | None:
    """Geometric mean of token frequencies of a formula in MathWriting ``train``.

    Returns ``None`` when ``token_freqs`` is empty (dataset unavailable) or
    when any token of the formula (after :func:`rewrite_for_model`, excluding
    ``{`` and ``}``) is absent from ``token_freqs`` or has non-positive
    frequency. Weighted coverage is computed strictly over items where all
    tokens are known in ``train``.
    """
    if not token_freqs:
        return None
    rew = rewrite_for_model(formula_latex)
    toks = [t for t in tokenize(rew) if t not in ("{", "}")]
    if not toks:
        return None
    vals: list[float] = []
    for t in toks:
        v = float(token_freqs.get(t, 0.0))
        if v <= 0.0:
            return None
        vals.append(v)
    return float(math.exp(sum(math.log(v) for v in vals) / len(vals)))


def load_human_token_calibration(
    *,
    cache_dir: Path | None = None,
) -> dict[str, dict[str, Any]]:
    """Load per-token judge accuracy on human handwriting from MathWriting ``valid`` devset."""
    cdir = Path(cache_dir) if cache_dir is not None else _cache_dir()
    cache_path = cdir / "mathwriting_valid_human_token_acc.json"
    if cache_path.is_file():
        try:
            data = json.loads(cache_path.read_text(encoding="utf-8"))
            if isinstance(data.get("tokens"), dict):
                return data["tokens"]
        except (OSError, ValueError, TypeError):
            pass

    if cache_dir is not None or not data_dir().is_dir():
        return {}

    # Look for existing human-devset results.json if available locally
    candidates = [
        REPO_ROOT / "outputs" / "eval" / "human-devset" / "results.json",
        REPO_ROOT.parent / "eval" / "outputs" / "eval" / "human-devset" / "results.json",
        REPO_ROOT.parent.parent / "deepcursive" / "outputs" / "eval" / "human-devset" / "results.json",
    ]
    src_path = next((p for p in candidates if p.is_file()), None)
    if src_path is None:
        return {}

    try:
        raw = json.loads(src_path.read_text(encoding="utf-8"))
        samples = raw.get("systems", {}).get("human", {}).get("samples", [])
    except Exception:
        return {}

    total_c: Counter[str] = Counter()
    hit_c: Counter[str] = Counter()
    for s in samples:
        if not s.get("supported", True):
            continue
        rt = tokenize(canonicalize(s.get("ref_raw", "")))
        pt = tokenize(canonicalize(s.get("pred_raw", "")))
        matched = aligned_matched_ref_indices(rt, pt)
        for idx, tok in enumerate(rt):
            total_c[tok] += 1
            if idx in matched:
                hit_c[tok] += 1

    tokens_info: dict[str, dict[str, Any]] = {}
    for tok, tot in sorted(total_c.items()):
        hits = hit_c[tok]
        tokens_info[tok] = {
            "hits": hits,
            "total": tot,
            "accuracy": round(hits / tot, 4) if tot > 0 else 0.0,
        }

    try:
        cdir.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(
            json.dumps({"source": str(src_path), "tokens": tokens_info}, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
    except OSError:
        pass
    return tokens_info


def load_print_calibration(
    *,
    cache_dir: Path | None = None,
) -> dict[str, dict[str, Any]]:
    """Load saved ``print`` system item calibration from ``$DEEPCURSIVE_DATA/cache``."""
    cdir = Path(cache_dir) if cache_dir is not None else _cache_dir()
    path = cdir / "bench_print_calibration.json"
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data.get("items"), dict):
            return data["items"]
    except (OSError, ValueError, TypeError):
        pass
    return {}


def save_print_calibration(
    items_cal: Mapping[str, dict[str, Any]],
    *,
    cache_dir: Path | None = None,
) -> None:
    """Persist ``print`` system item calibration to ``$DEEPCURSIVE_DATA/cache``."""
    cdir = Path(cache_dir) if cache_dir is not None else _cache_dir()
    path = cdir / "bench_print_calibration.json"
    existing = load_print_calibration(cache_dir=cdir)
    existing.update(items_cal)
    try:
        cdir.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps({"items": existing}, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
    except OSError:
        pass


# ---------------------------------------------------------------------------
# Persistent image-hash judge cache (avoids duplicate ONNX calls on identical bitmaps)
# ---------------------------------------------------------------------------


def _image_sha256(img: Image.Image) -> str:
    h = hashlib.sha256()
    h.update(f"{img.mode}:{img.size[0]}x{img.size[1]}:".encode("ascii"))
    h.update(img.tobytes())
    return h.hexdigest()


def judge_images_cached(
    judge: Judge,
    images: Sequence[Image.Image],
    *,
    use_cache: bool = True,
    cache_dir: Path | None = None,
    log: Callable[[str], None] = print,
) -> list[str]:
    """Read ``images`` with ``judge``, caching deterministic recognizers by image SHA-256."""
    imgs = list(images)
    if not imgs:
        return []
    # Never cache FakeJudge so unit tests with sequential responses or call counts work directly
    if not use_cache or isinstance(judge, FakeJudge) or judge.name == "fake":
        return judge.read(imgs)

    cdir = Path(cache_dir) if cache_dir is not None else _cache_dir()
    cache_path = cdir / f"bench_judge_cache_{judge.name}.json"
    cache: dict[str, str] = {}
    if cache_path.is_file():
        try:
            loaded = json.loads(cache_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                cache = {str(k): str(v) for k, v in loaded.items()}
        except (OSError, ValueError, TypeError):
            cache = {}

    hashes = [_image_sha256(img) for img in imgs]
    missing_by_hash: dict[str, Image.Image] = {}
    for h, img in zip(hashes, imgs):
        if h not in cache and h not in missing_by_hash:
            missing_by_hash[h] = img

    if missing_by_hash:
        # Sort missing images by width so each batch groups similarly sized formulas
        ordered_missing = sorted(missing_by_hash.items(), key=lambda kv: kv[1].size[0])
        total_missing = len(ordered_missing)
        chunk_size = 64
        t0 = time.monotonic()
        for start in range(0, total_missing, chunk_size):
            chunk = ordered_missing[start : start + chunk_size]
            chunk_imgs = [kv[1] for kv in chunk]
            preds = judge.read(chunk_imgs)
            for (h, _), pred in zip(chunk, preds):
                cache[h] = pred
            try:
                cdir.mkdir(parents=True, exist_ok=True)
                tmp = cache_path.with_name(cache_path.name + f".{os.getpid()}.tmp")
                tmp.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
                os.replace(tmp, cache_path)
            except OSError:
                pass
            done = min(start + chunk_size, total_missing)
            elapsed = time.monotonic() - t0
            rate = done / max(elapsed, 1e-3)
            log(f"  [judge:{judge.name}] {done}/{total_missing} new image(s) ({rate:.2f} img/s)")

    return [cache[h] for h in hashes]


# ---------------------------------------------------------------------------
# Fallback synthetic symbol bank for dataset-free unit tests
# ---------------------------------------------------------------------------


def build_fallback_test_bank() -> SymbolBank:
    """Tiny font-outline symbol bank used when ``DEEPCURSIVE_DATA`` is absent in unit tests."""
    ascii_chars = (
        "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
        "!()*+,-./:;<=>?[]|"
    )
    tex_map = {
        r"\alpha": "α",
        r"\beta": "β",
        r"\gamma": "γ",
        r"\delta": "δ",
        r"\epsilon": "ϵ",
        r"\sigma": "σ",
        r"\pi": "π",
        r"\sum": "∑",
        r"\int": "∫",
        r"\le": "≤",
        r"\ge": "≥",
        r"\ne": "≠",
        r"\pm": "±",
        r"\rightarrow": "→",
        r"\infty": "∞",
        r"\{": "{",
        r"\}": "}",
        r"\mathbb{R}": "ℝ",
        r"\cdot": "·",
        r"\times": "×",
        r"\Delta": "Δ",
    }
    inks: dict[str, list[Ink]] = {}
    for ch in ascii_chars:
        contours = glyph_outline(TEXT_FONT, ord(ch))
        if not contours:
            continue
        variants: list[Ink] = []
        for v in (0, 1):
            strokes = []
            for c in contours:
                pts = np.asarray(c, dtype=np.float32) * 100.0
                pts[:, 1] *= -1.0
                pts[:, 0] += v * 0.04 * pts[:, 1]
                strokes.append(pts)
            variants.append(Ink(strokes=strokes))
        inks[ch] = variants
    for label, ch in tex_map.items():
        contours = glyph_outline(TEXT_FONT, ord(ch))
        if not contours:
            continue
        variants = []
        for v in (0, 1):
            strokes = []
            for c in contours:
                pts = np.asarray(c, dtype=np.float32) * 100.0
                pts[:, 1] *= -1.0
                pts[:, 0] += v * 0.04 * pts[:, 1]
                strokes.append(pts)
            variants.append(Ink(strokes=strokes))
        inks[label] = variants
    return SymbolBank.from_inks(inks, name="synthetic-test")


# ---------------------------------------------------------------------------
# System specification parsing & stroke generation
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SystemSpec:
    raw: str
    kind: str  # "print" | "style" | "model" | "scrawler"
    arg: str | None = None  # style name, checkpoint path, or scrawler ref
    glyph_source: str = "bank"  # "bank" | "scrawler"
    scrawler_ref: str | None = None

    @property
    def label(self) -> str:
        if self.kind == "print":
            if self.glyph_source == "scrawler":
                return f"print+scrawler:{self.scrawler_ref}" if self.scrawler_ref else "print+scrawler"
            return "print"
        if self.kind == "style":
            if self.glyph_source == "scrawler":
                if self.scrawler_ref and self.scrawler_ref != self.arg:
                    return f"style:{self.arg}+scrawler:{self.scrawler_ref}"
                return f"style:{self.arg}+scrawler"
            return f"style:{self.arg}"
        if self.kind == "scrawler":
            return f"scrawler:{self.arg}"
        return f"model:{self.arg}"


def parse_system_spec(spec: str) -> SystemSpec:
    s = spec.strip()
    if s in ("print", "generic", "mathtext"):
        return SystemSpec(raw=s, kind="print", arg=None)
    for prefix in ("print+scrawler", "empty+scrawler", "generic+scrawler", "mathtext+scrawler"):
        if s == prefix:
            return SystemSpec(raw=s, kind="print", arg=None, glyph_source="scrawler", scrawler_ref=None)
        if s.startswith(prefix + ":"):
            ref = s.split(":", 1)[1].strip()
            if not ref:
                raise ValueError(f"Invalid --system {spec!r}: expected {prefix}:REF")
            return SystemSpec(raw=s, kind="print", arg=None, glyph_source="scrawler", scrawler_ref=ref)
    if s.startswith("style:"):
        rest = s.split(":", 1)[1].strip()
        if not rest:
            raise ValueError("Invalid --system 'style:': expected style:IME")
        if "+scrawler" in rest:
            style_part, sc_part = rest.split("+scrawler", 1)
            name = style_part.strip()
            if not name:
                raise ValueError(f"Invalid --system {spec!r}: expected style:IME+scrawler")
            if sc_part == "":
                sc_ref = name
            elif sc_part.startswith(":"):
                sc_ref = sc_part[1:].strip()
                if not sc_ref:
                    raise ValueError(f"Invalid --system {spec!r}: expected style:IME+scrawler:REF")
            else:
                raise ValueError(f"Invalid --system {spec!r}: expected style:IME+scrawler[:REF]")
            return SystemSpec(raw=s, kind="style", arg=name, glyph_source="scrawler", scrawler_ref=sc_ref)
        return SystemSpec(raw=s, kind="style", arg=rest)
    if s.startswith("model:"):
        ckpt = s.split(":", 1)[1].strip()
        if not ckpt:
            raise ValueError("Invalid --system 'model:': expected model:CHECKPOINT")
        return SystemSpec(raw=s, kind="model", arg=ckpt)
    if s.startswith("scrawler:"):
        ref = s.split(":", 1)[1].strip()
        if not ref:
            raise ValueError("Invalid --system 'scrawler:': expected scrawler:REF")
        return SystemSpec(raw=s, kind="scrawler", arg=ref)
    raise ValueError(
        f"Invalid --system {spec!r}; expected 'print', 'print+scrawler[:REF]', "
        "'style:IME[+scrawler[:REF]]', 'model:CHECKPOINT', or 'scrawler:REF'"
    )


def parse_parts_spec(parts_arg: Sequence[str] | str) -> list[str]:
    if isinstance(parts_arg, str):
        tokens = [p.strip() for p in parts_arg.split(",") if p.strip()]
    else:
        tokens = []
        for item in parts_arg:
            tokens.extend(p.strip() for p in item.split(",") if p.strip())
    valid = {"symbols", "formulas", "text", "text_hr", "text_en", "documents"}
    out: list[str] = []
    for tok in tokens:
        if tok not in valid:
            raise ValueError(f"Unknown benchmark part {tok!r}; expected one of {sorted(valid)}")
        if tok not in out:
            out.append(tok)
    if not out:
        raise ValueError("At least one benchmark part must be specified via --parts")
    return out


def _uses_font_substitution(latex: str, renderer_how: str) -> bool:
    """Return True when the renderer replaces the symbol with a different letter/lookalike."""
    if r"\mathcal" in latex or r"\mathfrak" in latex or r"\mathscr" in latex:
        return True
    if "lookalike" in renderer_how:
        return True
    return False


@dataclass
class RenderedCandidate:
    supported: bool
    strokes: list[Stroke] | None = None
    unsupported_reason: str | None = None
    failure_kind: str | None = None  # "unsupported" | "out_of_vocab"
    how: str = ""
    personal_only: bool = False
    personal_any: bool = False
    scrawler_any: bool = False
    source_occurrences: dict[str, int] = field(default_factory=dict)
    source_labels: dict[str, set[str]] = field(default_factory=dict)
    finished: bool | None = None


def _classify_writer_coverage(writer: GlyphWriter) -> tuple[dict[str, int], dict[str, set[str]]]:
    """Count rendered glyph occurrences and distinct labels by origin bucket."""
    occ: Counter[str] = Counter()
    labels: dict[str, set[str]] = {}
    personal = writer.personal if isinstance(writer, StyleWriter) else None
    for cp, (kind, detail) in writer.coverage.how.items():
        n = int(writer.coverage.counts.get(cp, 1))
        if kind in ("dataset", "substitute"):
            src = writer.origin_of(detail)
            if personal is not None and src == personal:
                bucket = "personal"
            elif src == "scrawler":
                bucket = "scrawler"
            else:
                bucket = "generic"
            occ[bucket] += n
            labels.setdefault(bucket, set()).add(detail)
        elif kind == "composed":
            base = detail.split("+", 1)[0]
            src = writer.origin_of(base)
            if personal is not None and src == personal:
                bucket = "personal"
            elif src == "scrawler":
                bucket = "scrawler"
            else:
                bucket = "generic"
            occ[bucket] += n
            labels.setdefault(bucket, set()).add(base)
        else:
            occ[kind] += n
            labels.setdefault(kind, set()).add(detail or f"U+{cp:04X}")
    return dict(occ), labels


def _aggregate_source_stats(
    candidates_per_item: Sequence[Sequence[RenderedCandidate]],
) -> dict[str, Any]:
    """Aggregate glyph source occurrence counts and distinct labels (seed 0)."""
    occ: Counter[str] = Counter()
    distinct: dict[str, set[str]] = {}
    for cands in candidates_per_item:
        if not cands:
            continue
        c0 = cands[0]
        if not c0.supported:
            continue
        for bucket, count in c0.source_occurrences.items():
            occ[bucket] += int(count)
        for bucket, labs in c0.source_labels.items():
            distinct.setdefault(bucket, set()).update(labs)
    return {
        "occurrences": dict(sorted(occ.items())),
        "distinct_labels": {k: len(v) for k, v in sorted(distinct.items())},
        "distinct_label_lists": {k: sorted(v) for k, v in sorted(distinct.items())},
    }


def _render_with_mathtext(
    latex: str,
    *,
    bank: SymbolBank,
    style_name: str | None,
    seed: int,
    item_idx: int,
    writer_cache: dict[int, GlyphWriter],
    glyph_source: GlyphSource | None = None,
) -> RenderedCandidate:
    writer = writer_cache.get(seed)
    if writer is None:
        if style_name:
            loaded = load_style(style_name, seed=seed, glyph_source=glyph_source)
            assert loaded is not None
            writer = loaded
        else:
            writer = GlyphWriter(bank, style_seed=seed, glyph_source=glyph_source)
        writer_cache[seed] = writer

    engine = MathtextEngine(writer.bank, writer=writer)
    writer.coverage = Coverage()
    rng = np.random.default_rng([int(seed), int(item_idx)])
    try:
        ink = engine.render(latex, rng)
    except UnsupportedFormula as exc:
        return RenderedCandidate(
            supported=False,
            strokes=None,
            unsupported_reason=str(exc).strip() or "unsupported_formula",
            failure_kind="unsupported",
            how=f"unsupported:{exc}",
        )

    kinds = {k for k, _ in writer.coverage.how.values()}
    mapped = []
    for k in ("dataset", "substitute", "composed", "procedural", "outline", "missing"):
        if k in kinds:
            mapped.append("bank" if k == "dataset" else ("lookalike" if k == "substitute" else k))
    how = "+".join(mapped) if mapped else "none"

    if "outline" in kinds or "missing" in kinds:
        outline_cps = [
            f"{chr(cp)}(U+{cp:04X})"
            for cp, (k, _) in sorted(writer.coverage.how.items())
            if k in ("outline", "missing")
        ]
        return RenderedCandidate(
            supported=False,
            strokes=None,
            unsupported_reason=f"obris fonta ({', '.join(outline_cps)})",
            failure_kind="unsupported",
            how=how,
        )

    source_occ, source_labs = _classify_writer_coverage(writer)
    personal_only = False
    personal_any = False
    scrawler_any = bool(source_occ.get("scrawler", 0))
    if isinstance(writer, StyleWriter):
        origins: list[str] = []
        for k, detail in writer.coverage.how.values():
            if k in ("dataset", "substitute"):
                origins.append(writer.origin_of(detail))
            elif k == "composed":
                base = detail.split("+", 1)[0]
                origins.append(writer.origin_of(base))
        if origins:
            personal_only = all(o == writer.personal for o in origins)
            personal_any = any(o == writer.personal for o in origins)

    return RenderedCandidate(
        supported=True,
        strokes=list(ink.strokes),
        how=how,
        personal_only=personal_only,
        personal_any=personal_any,
        scrawler_any=scrawler_any,
        source_occurrences=source_occ,
        source_labels=source_labs,
    )


# ---------------------------------------------------------------------------
# Item scoring & classification
# ---------------------------------------------------------------------------


def classify_failure_reason(
    *,
    supported: bool,
    failure_kind: str | None,
    latex: str,
    renderer_how: str,
    is_renderer_system: bool,
    print_cal_entry: Mapping[str, Any] | None,
    human_token_cal: Mapping[str, Mapping[str, Any]],
    target_tokens: Sequence[str],
) -> tuple[str, str]:
    """Return ``(status_code, failure_reason_hr)`` for a non-passing item."""
    if not supported:
        if failure_kind == "out_of_vocab":
            return "out_of_vocab", REASON_OUT_OF_VOCAB
        return "unsupported", REASON_UNSUPPORTED

    # If the renderer substituted a lookalike / plain letter for \mathcal or \mathfrak,
    # the renderer drew the wrong glyph, so the judge is not blind.
    if is_renderer_system and _uses_font_substitution(latex, renderer_how):
        return "misread", REASON_MISREAD

    # Check if the judge can read the printed/generic reference.
    # Only treat print as a calibration signal when print actually rendered the item;
    # if at least one print seed passed ("possible"), the judge is not blind to it.
    print_calibrated = print_cal_entry is not None and bool(print_cal_entry.get("supported", True))
    print_readable = False
    print_substituted = _uses_font_substitution(latex, renderer_how)
    if print_cal_entry is not None:
        if print_calibrated:
            print_readable = bool(
                print_cal_entry.get("possible", print_cal_entry.get("passed", False))
            )
        print_substituted = bool(print_cal_entry.get("font_substituted", print_substituted))

    # Check if the judge reads the target token(s) on human handwriting (MathWriting valid)
    human_reads: bool | None = None
    if human_token_cal and target_tokens:
        accs = []
        for tok in target_tokens:
            info = human_token_cal.get(tok)
            if info and int(info.get("total", 0)) >= 2:
                accs.append(float(info["accuracy"]))
        if accs:
            human_reads = min(accs) >= 0.50

    if (
        print_calibrated
        and not print_readable
        and not print_substituted
        and (human_reads is False or human_reads is None)
    ) or (not print_calibrated and human_reads is False):
        return "judge_blind", REASON_JUDGE_BLIND

    return "misread", REASON_MISREAD


def _aggregation_summary(
    records: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    total = len(records)
    if total == 0:
        return {
            "total": 0,
            "supported": 0,
            "unsupported": 0,
            "out_of_vocab": 0,
            "judge_blind": 0,
            "misread": 0,
            "passed": 0,
            "possible": 0,
            "coverage": 0.0,
            "weighted_coverage": None,
            "weighted_count": 0,
            "unweighted_count": 0,
            "unweighted_passed": 0,
            "unweighted_coverage": None,
            "possible_coverage": 0.0,
            "coverage_excluding_blind": 0.0,
            "relative_to_print_matches": 0,
            "relative_to_print_total": 0,
            "personal_only": 0,
            "personal_any": 0,
        }

    supported = sum(1 for r in records if r["supported"])
    unsupported = sum(1 for r in records if r["status"] == "unsupported")
    out_of_vocab = sum(1 for r in records if r["status"] == "out_of_vocab")
    judge_blind = sum(1 for r in records if r["status"] == "judge_blind")
    misread = sum(1 for r in records if r["status"] == "misread")
    passed = sum(1 for r in records if r["passed"])
    possible = sum(1 for r in records if r["possible"])

    weighted_records = [r for r in records if r.get("weight") is not None]
    unweighted_records = [r for r in records if r.get("weight") is None]
    weighted_count = len(weighted_records)
    unweighted_count = len(unweighted_records)
    if weighted_records:
        w_total = sum(float(r["weight"]) for r in weighted_records)
        w_pass = sum(float(r["weight"]) for r in weighted_records if r["passed"])
        weighted_cov = (w_pass / w_total) if w_total > 0.0 else None
    else:
        weighted_cov = None
    unweighted_passed = sum(1 for r in unweighted_records if r["passed"])
    unweighted_cov = (unweighted_passed / unweighted_count) if unweighted_count > 0 else None

    non_blind = total - judge_blind
    cov_no_blind = (passed / non_blind) if non_blind > 0 else 0.0

    rel_records = [r for r in records if r["status"] == "judge_blind" and r.get("matches_print_pred") is not None]
    rel_matches = sum(1 for r in rel_records if r.get("matches_print_pred"))

    personal_only = sum(1 for r in records if r.get("personal_only"))
    personal_any = sum(1 for r in records if r.get("personal_any"))

    cers = [float(r["mean_cer"]) for r in records if r.get("mean_cer") is not None]

    return {
        "total": total,
        "supported": supported,
        "unsupported": unsupported,
        "out_of_vocab": out_of_vocab,
        "judge_blind": judge_blind,
        "misread": misread,
        "passed": passed,
        "possible": possible,
        "coverage": round(passed / total, 4),
        "weighted_coverage": round(weighted_cov, 4) if weighted_cov is not None else None,
        "weighted_count": weighted_count,
        "unweighted_count": unweighted_count,
        "unweighted_passed": unweighted_passed,
        "unweighted_coverage": round(unweighted_cov, 4) if unweighted_cov is not None else None,
        "possible_coverage": round(possible / total, 4),
        "coverage_excluding_blind": round(cov_no_blind, 4),
        "mean_cer": round(sum(cers) / len(cers), 4) if cers else None,
        "relative_to_print_matches": rel_matches,
        "relative_to_print_total": len(rel_records),
        "personal_only": personal_only,
        "personal_any": personal_any,
    }


# ---------------------------------------------------------------------------
# Symbol & Formula evaluation runners
# ---------------------------------------------------------------------------


def _generate_scrawler_bench_candidates(
    scrawler_sys: ScrawlerSystem,
    eval_formulas: Sequence[EvalFormula],
    seeds: Sequence[int],
) -> list[list[RenderedCandidate]]:
    """Generate per-seed Scrawler candidates for benchmark symbol or formula items."""
    candidates_per_item: list[list[RenderedCandidate]] = [[] for _ in range(len(eval_formulas))]
    for seed_idx, seed in enumerate(seeds):
        if seed_idx == 0:
            active_indices = list(range(len(eval_formulas)))
        else:
            active_indices = [
                i
                for i in range(len(eval_formulas))
                if candidates_per_item[i] and candidates_per_item[i][0].supported
            ]
        if not active_indices:
            break
        batch = [eval_formulas[i] for i in active_indices]
        gen_out = scrawler_sys.generate(batch, num_samples=1, seed=seed)
        for orig_idx, sample_list in zip(active_indices, gen_out):
            so = sample_list[0]
            if not so.supported or not so.strokes:
                candidates_per_item[orig_idx].append(
                    RenderedCandidate(
                        supported=False,
                        unsupported_reason=so.unsupported_reason or "empty_strokes",
                        failure_kind="unsupported",
                        how="scrawler",
                    )
                )
            else:
                candidates_per_item[orig_idx].append(
                    RenderedCandidate(
                        supported=True,
                        strokes=so.strokes,
                        how="scrawler",
                    )
                )
    return candidates_per_item


def _evaluate_symbol_items(
    items: Sequence[SymbolBenchItem],
    *,
    sys_spec: SystemSpec,
    seeds: Sequence[int],
    judge: Judge,
    raster_cfg: Mapping[str, Any],
    bank: SymbolBank,
    model_sys: ModelSystem | None,
    scrawler_sys: ScrawlerSystem | None = None,
    glyph_source: GlyphSource | None = None,
    token_freqs: Mapping[str, float],
    print_cal: Mapping[str, Mapping[str, Any]],
    human_cal: Mapping[str, Mapping[str, Any]],
    use_judge_cache: bool = True,
    cache_dir: Path | None = None,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    num_seeds = len(seeds)
    thresh = reliable_threshold(num_seeds)
    writer_cache: dict[int, GlyphWriter] = {}
    fallback_writer_cache: dict[int, GlyphWriter] = {}

    is_renderer = sys_spec.kind in ("print", "style")
    style_name = sys_spec.arg if sys_spec.kind == "style" else None

    # Step 1: check item support and generate strokes across seeds
    # item_idx -> list of RenderedCandidate (one per seed if supported, else 1 unsupported entry)
    candidates_per_item: list[list[RenderedCandidate]] = [[] for _ in range(len(items))]
    fallback_candidates_per_item: dict[int, list[RenderedCandidate]] = {}

    t_render = time.monotonic()
    if is_renderer:
        for idx, item in enumerate(items):
            seed_cands: list[RenderedCandidate] = []
            for seed in seeds:
                cand = _render_with_mathtext(
                    item.carrier,
                    bank=bank,
                    style_name=style_name,
                    seed=seed,
                    item_idx=idx,
                    writer_cache=writer_cache,
                    glyph_source=glyph_source,
                )
                seed_cands.append(cand)
                if not cand.supported:
                    break
            candidates_per_item[idx] = seed_cands
    elif sys_spec.kind == "scrawler":
        assert scrawler_sys is not None
        eval_formulas = [
            EvalFormula(sample_id=item.id, quartile="q1", label=item.carrier, strokes=[])
            for item in items
        ]
        candidates_per_item = _generate_scrawler_bench_candidates(
            scrawler_sys, eval_formulas, seeds
        )
    else:
        assert model_sys is not None
        eval_formulas: list[EvalFormula] = []
        supported_map: list[int] = []
        for idx, item in enumerate(items):
            rew_sym = rewrite_for_model(item.latex)
            rew_carrier = rewrite_for_model(item.carrier)
            assert model_sys.vocab is not None and model_sys.model is not None
            unk_sym = model_sys.vocab.unknown_tokens(rew_sym)
            unk_car = model_sys.vocab.unknown_tokens(rew_carrier)
            unk = sorted(set(unk_sym) | set(unk_car))
            if unk:
                candidates_per_item[idx] = [
                    RenderedCandidate(
                        supported=False,
                        unsupported_reason=f"nepoznati tokeni: {', '.join(unk)}",
                        failure_kind="out_of_vocab",
                    )
                ]
            else:
                reason = model_sys.check_support(rew_carrier)
                if reason is not None:
                    fk = "out_of_vocab" if reason.startswith("unknown_tokens") else "unsupported"
                    candidates_per_item[idx] = [
                        RenderedCandidate(
                            supported=False,
                            unsupported_reason=reason,
                            failure_kind=fk,
                        )
                    ]
                else:
                    supported_map.append(idx)
                    eval_formulas.append(
                        EvalFormula(sample_id=item.id, quartile="q1", label=rew_carrier, strokes=[])
                    )

            # Prepare fallback renderer candidates for unsupported model items
            if not candidates_per_item[idx]:
                continue
            fb_cands: list[RenderedCandidate] = []
            for seed in seeds:
                fb_cand = _render_with_mathtext(
                    item.carrier,
                    bank=bank,
                    style_name=None,
                    seed=seed,
                    item_idx=idx,
                    writer_cache=fallback_writer_cache,
                )
                fb_cands.append(fb_cand)
                if not fb_cand.supported:
                    break
            fallback_candidates_per_item[idx] = fb_cands

        if eval_formulas:
            for seed in seeds:
                gen_out = model_sys.generate(eval_formulas, num_samples=1, seed=seed)
                for orig_idx, sample_list in zip(supported_map, gen_out):
                    so = sample_list[0]
                    if not so.supported or not so.strokes:
                        candidates_per_item[orig_idx].append(
                            RenderedCandidate(
                                supported=False,
                                unsupported_reason=so.unsupported_reason or "empty_strokes",
                                failure_kind="unsupported",
                            )
                        )
                    else:
                        candidates_per_item[orig_idx].append(
                            RenderedCandidate(
                                supported=True,
                                strokes=so.strokes,
                                how="model",
                                finished=so.finished,
                            )
                        )

    render_seconds = round(time.monotonic() - t_render, 3)

    # Step 2: Rasterize all supported candidates (and fallback candidates for model) and run judge
    jobs: list[tuple[str, int, int, Image.Image]] = []  # (kind, item_idx, seed_k, img)
    for idx, cands in enumerate(candidates_per_item):
        if not cands or not cands[0].supported:
            continue
        for k, cand in enumerate(cands):
            if cand.supported and cand.strokes:
                img = rasterize(cand.strokes, **raster_cfg)
                jobs.append(("main", idx, k, img))

    for idx, fb_cands in fallback_candidates_per_item.items():
        if not fb_cands or not fb_cands[0].supported:
            continue
        for k, cand in enumerate(fb_cands):
            if cand.supported and cand.strokes:
                img = rasterize(cand.strokes, **raster_cfg)
                jobs.append(("fb", idx, k, img))

    log(f"[{sys_spec.label}:symbols] judging {len(jobs)} image(s) across {num_seeds} seed(s)...")
    preds = judge_images_cached(
        judge,
        [j[3] for j in jobs],
        use_cache=use_judge_cache,
        cache_dir=cache_dir,
        log=log,
    )

    main_preds: dict[tuple[int, int], str] = {}
    fb_preds: dict[tuple[int, int], str] = {}
    for (jkind, idx, k, _), pred in zip(jobs, preds):
        if jkind == "main":
            main_preds[(idx, k)] = pred
        else:
            fb_preds[(idx, k)] = pred

    # Step 3: Score items
    records: list[dict[str, Any]] = []
    strict_records: list[dict[str, Any]] = []
    fallback_records: list[dict[str, Any]] = []
    new_print_cal: dict[str, dict[str, Any]] = {}

    for idx, item in enumerate(items):
        weight = symbol_frequency_weight(item.latex, token_freqs)
        target_toks = [t for t in tokenize(canonicalize(item.latex)) if t not in ("{", "}")]
        p_cal = print_cal.get(item.id)
        cands = candidates_per_item[idx]
        supported = bool(cands and cands[0].supported and all(c.supported for c in cands))

        seed_preds: list[str] = []
        seed_passed: list[bool] = []
        seed_cers: list[float] = []
        ref_canon = bench_canonicalize(item.carrier)
        ref_toks = tokenize(ref_canon)

        if supported:
            for k in range(len(seeds)):
                pred_raw = main_preds.get((idx, k), "")
                seed_preds.append(pred_raw)
                ok = symbol_matched_in_carrier(item.latex, item.carrier, pred_raw)
                seed_passed.append(ok)
                ops = token_edit_ops(ref_toks, tokenize(bench_canonicalize(pred_raw)))
                seed_cers.append(ops.distance / max(len(ref_toks), 1))

        pass_count = sum(seed_passed)
        passed = supported and (pass_count >= thresh)
        possible = supported and (pass_count >= 1)
        mean_cer = round(sum(seed_cers) / len(seed_cers), 4) if seed_cers else None

        if sys_spec.kind == "print" and sys_spec.glyph_source == "bank":
            p_entry = {
                "passed": passed,
                "possible": possible,
                "pass_count": pass_count,
                "supported": supported,
                "font_substituted": _uses_font_substitution(item.latex, item.carrier_renderer_how),
                "pred_canon": bench_canonicalize(seed_preds[0]) if seed_preds else None,
            }
            new_print_cal[item.id] = p_entry
            p_cal = p_entry

        if passed:
            status = "pass"
            reason_hr = None
            detail = None
        else:
            first_unsup = next((c for c in cands if not c.supported), None)
            fk = (first_unsup.failure_kind if first_unsup is not None else None) or "unsupported"
            status, reason_hr = classify_failure_reason(
                supported=supported,
                failure_kind=fk,
                latex=item.latex,
                renderer_how=item.carrier_renderer_how,
                is_renderer_system=is_renderer,
                print_cal_entry=p_cal,
                human_token_cal=human_cal,
                target_tokens=target_toks,
            )
            first_fail_pred = next(
                (p for p, ok in zip(seed_preds, seed_passed) if not ok),
                seed_preds[0] if seed_preds else "",
            )
            if not supported:
                detail = (
                    first_unsup.unsupported_reason
                    if first_unsup is not None and first_unsup.unsupported_reason
                    else "nepodržano"
                )
            elif _uses_font_substitution(item.latex, item.carrier_renderer_how) and is_renderer:
                detail = f"zamjena u rendereru ({item.renderer_how}) -> pročitano: {bench_canonicalize(first_fail_pred) if first_fail_pred else ''}"
            else:
                pred_sample = bench_canonicalize(first_fail_pred) if first_fail_pred else ""
                detail = f"pročitano '{pred_sample}' umjesto '{ref_canon}' ({pass_count}/{num_seeds} sjemena)"

        matches_print_pred: bool | None = None
        if supported and seed_preds and p_cal and p_cal.get("pred_canon"):
            matches_print_pred = bench_canonicalize(seed_preds[0]) == p_cal["pred_canon"]

        # Standalone personal check for style:IME
        sym_in_personal = False
        if isinstance(writer_cache.get(seeds[0]), StyleWriter):
            sw = writer_cache[seeds[0]]
            assert isinstance(sw, StyleWriter)
            sym_in_personal = sw.origin.get(item.latex) == sw.personal

        rec = {
            "id": item.id,
            "latex": item.latex,
            "category": item.category,
            "carrier": item.carrier,
            "supported": supported,
            "passed": passed,
            "possible": possible,
            "pass_count": pass_count,
            "num_seeds": num_seeds,
            "status": status,
            "failure_reason": reason_hr,
            "failure_detail": detail,
            "mean_cer": mean_cer,
            "weight": weight,
            "predictions": seed_preds,
            "seed_passed": seed_passed,
            "how": cands[0].how if cands else "",
            "personal_only": (cands[0].personal_only if cands else False) if is_renderer else False,
            "personal_any": (cands[0].personal_any if cands else False) if is_renderer else False,
            "symbol_in_personal_bank": sym_in_personal,
            "matches_print_pred": matches_print_pred,
        }
        records.append(rec)

        if sys_spec.kind == "model":
            # 1) Strict record (without MathWriting rewrite)
            assert model_sys is not None and model_sys.vocab is not None
            raw_unk = sorted(
                set(model_sys.vocab.unknown_tokens(item.latex))
                | set(model_sys.vocab.unknown_tokens(item.carrier))
            )
            if not raw_unk and supported:
                strict_records.append(dict(rec))
            else:
                strict_records.append(
                    {
                        **rec,
                        "supported": False,
                        "passed": False,
                        "possible": False,
                        "pass_count": 0,
                        "status": "out_of_vocab" if raw_unk else rec["status"],
                        "failure_reason": REASON_OUT_OF_VOCAB if raw_unk else rec["failure_reason"],
                        "failure_detail": f"nepoznati tokeni (bez prepisivanja): {', '.join(raw_unk)}"
                        if raw_unk
                        else rec["failure_detail"],
                    }
                )

            # 2) Fallback record (renderer writes items unsupported by the model)
            if supported:
                fallback_records.append(dict(rec))
            else:
                fb_cands = fallback_candidates_per_item.get(idx, [])
                fb_sup = bool(fb_cands and fb_cands[0].supported and all(c.supported for c in fb_cands))
                fb_seed_preds: list[str] = []
                fb_seed_passed: list[bool] = []
                fb_seed_cers: list[float] = []
                if fb_sup:
                    for k in range(len(seeds)):
                        pr = fb_preds.get((idx, k), "")
                        fb_seed_preds.append(pr)
                        fb_seed_passed.append(symbol_matched_in_carrier(item.latex, item.carrier, pr))
                        ops = token_edit_ops(ref_toks, tokenize(bench_canonicalize(pr)))
                        fb_seed_cers.append(ops.distance / max(len(ref_toks), 1))
                fb_pc = sum(fb_seed_passed)
                fb_pass = fb_sup and (fb_pc >= thresh)
                fb_poss = fb_sup and (fb_pc >= 1)
                if fb_pass:
                    fb_status, fb_reason, fb_detail = "pass", None, None
                else:
                    fb_fk = fb_cands[0].failure_kind if fb_cands else "unsupported"
                    fb_status, fb_reason = classify_failure_reason(
                        supported=fb_sup,
                        failure_kind=fb_fk,
                        latex=item.latex,
                        renderer_how=item.carrier_renderer_how,
                        is_renderer_system=True,
                        print_cal_entry=p_cal,
                        human_token_cal=human_cal,
                        target_tokens=target_toks,
                    )
                    fb_detail = (
                        fb_cands[0].unsupported_reason
                        if not fb_sup and fb_cands
                        else f"rezervni renderer: {fb_pc}/{num_seeds} sjemena"
                    )
                fallback_records.append(
                    {
                        **rec,
                        "supported": fb_sup,
                        "passed": fb_pass,
                        "possible": fb_poss,
                        "pass_count": fb_pc,
                        "status": fb_status,
                        "failure_reason": fb_reason,
                        "failure_detail": fb_detail,
                        "mean_cer": round(sum(fb_seed_cers) / len(fb_seed_cers), 4) if fb_seed_cers else None,
                        "predictions": fb_seed_preds,
                        "seed_passed": fb_seed_passed,
                        "how": f"fallback:{fb_cands[0].how}" if fb_cands else "fallback",
                    }
                )

    if sys_spec.kind == "print" and sys_spec.glyph_source == "bank" and use_judge_cache:
        save_print_calibration(new_print_cal, cache_dir=cache_dir)

    # Breakdown by category
    categories: list[str] = []
    for r in records:
        if r["category"] not in categories:
            categories.append(r["category"])
    by_category = {
        cat: _aggregation_summary([r for r in records if r["category"] == cat])
        for cat in categories
    }

    summary = _aggregation_summary(records)
    if sys_spec.kind == "style":
        summary["symbol_in_personal_bank"] = sum(1 for r in records if r.get("symbol_in_personal_bank"))

    result: dict[str, Any] = {
        "summary": summary,
        "unweighted_summary": _aggregation_summary([r for r in records if r.get("weight") is None]),
        "by_category": by_category,
        "render_seconds": render_seconds,
        "glyph_sources": _aggregate_source_stats(candidates_per_item) if is_renderer else {},
        "items": records,
    }
    if sys_spec.kind == "model":
        result["strict_summary"] = _aggregation_summary(strict_records)
        result["fallback_summary"] = _aggregation_summary(fallback_records)
        result["strict_unweighted_summary"] = _aggregation_summary(
            [r for r in strict_records if r.get("weight") is None]
        )
        result["fallback_unweighted_summary"] = _aggregation_summary(
            [r for r in fallback_records if r.get("weight") is None]
        )
    return result


def _evaluate_formula_items(
    items: Sequence[FormulaBenchItem],
    *,
    sys_spec: SystemSpec,
    seeds: Sequence[int],
    judge: Judge,
    raster_cfg: Mapping[str, Any],
    bank: SymbolBank,
    model_sys: ModelSystem | None,
    scrawler_sys: ScrawlerSystem | None = None,
    glyph_source: GlyphSource | None = None,
    token_freqs: Mapping[str, float],
    train_seen_labels: frozenset[str],
    print_cal: Mapping[str, Mapping[str, Any]],
    human_cal: Mapping[str, Mapping[str, Any]],
    use_judge_cache: bool = True,
    cache_dir: Path | None = None,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    num_seeds = len(seeds)
    thresh = reliable_threshold(num_seeds)
    writer_cache: dict[int, GlyphWriter] = {}
    fallback_writer_cache: dict[int, GlyphWriter] = {}

    is_renderer = sys_spec.kind in ("print", "style")
    style_name = sys_spec.arg if sys_spec.kind == "style" else None

    candidates_per_item: list[list[RenderedCandidate]] = [[] for _ in range(len(items))]
    fallback_candidates_per_item: dict[int, list[RenderedCandidate]] = {}

    t_render = time.monotonic()
    if is_renderer:
        for idx, item in enumerate(items):
            seed_cands: list[RenderedCandidate] = []
            for seed in seeds:
                cand = _render_with_mathtext(
                    item.latex,
                    bank=bank,
                    style_name=style_name,
                    seed=seed,
                    item_idx=idx,
                    writer_cache=writer_cache,
                    glyph_source=glyph_source,
                )
                seed_cands.append(cand)
                if not cand.supported:
                    break
            candidates_per_item[idx] = seed_cands
    elif sys_spec.kind == "scrawler":
        assert scrawler_sys is not None
        eval_formulas = [
            EvalFormula(sample_id=item.id, quartile=f"L{item.level}", label=item.latex, strokes=[])
            for item in items
        ]
        candidates_per_item = _generate_scrawler_bench_candidates(
            scrawler_sys, eval_formulas, seeds
        )
    else:
        assert model_sys is not None and model_sys.vocab is not None
        eval_formulas: list[EvalFormula] = []
        supported_map: list[int] = []
        for idx, item in enumerate(items):
            rew = rewrite_for_model(item.latex)
            unk = sorted(set(model_sys.vocab.unknown_tokens(rew)))
            if unk:
                candidates_per_item[idx] = [
                    RenderedCandidate(
                        supported=False,
                        unsupported_reason=f"nepoznati tokeni: {', '.join(unk)}",
                        failure_kind="out_of_vocab",
                    )
                ]
            else:
                reason = model_sys.check_support(rew)
                if reason is not None:
                    fk = "out_of_vocab" if reason.startswith("unknown_tokens") else "unsupported"
                    candidates_per_item[idx] = [
                        RenderedCandidate(
                            supported=False,
                            unsupported_reason=reason,
                            failure_kind=fk,
                        )
                    ]
                else:
                    supported_map.append(idx)
                    eval_formulas.append(
                        EvalFormula(sample_id=item.id, quartile=f"L{item.level}", label=rew, strokes=[])
                    )

            if not candidates_per_item[idx]:
                continue
            fb_cands: list[RenderedCandidate] = []
            for seed in seeds:
                fb_cand = _render_with_mathtext(
                    item.latex,
                    bank=bank,
                    style_name=None,
                    seed=seed,
                    item_idx=idx,
                    writer_cache=fallback_writer_cache,
                )
                fb_cands.append(fb_cand)
                if not fb_cand.supported:
                    break
            fallback_candidates_per_item[idx] = fb_cands

        if eval_formulas:
            for seed in seeds:
                gen_out = model_sys.generate(eval_formulas, num_samples=1, seed=seed)
                for orig_idx, sample_list in zip(supported_map, gen_out):
                    so = sample_list[0]
                    if not so.supported or not so.strokes:
                        candidates_per_item[orig_idx].append(
                            RenderedCandidate(
                                supported=False,
                                unsupported_reason=so.unsupported_reason or "empty_strokes",
                                failure_kind="unsupported",
                            )
                        )
                    else:
                        candidates_per_item[orig_idx].append(
                            RenderedCandidate(
                                supported=True,
                                strokes=so.strokes,
                                how="model",
                                finished=so.finished,
                            )
                        )

    render_seconds = round(time.monotonic() - t_render, 3)

    jobs: list[tuple[str, int, int, Image.Image]] = []
    for idx, cands in enumerate(candidates_per_item):
        if not cands or not cands[0].supported:
            continue
        for k, cand in enumerate(cands):
            if cand.supported and cand.strokes:
                img = rasterize(cand.strokes, **raster_cfg)
                jobs.append(("main", idx, k, img))

    for idx, fb_cands in fallback_candidates_per_item.items():
        if not fb_cands or not fb_cands[0].supported:
            continue
        for k, cand in enumerate(fb_cands):
            if cand.supported and cand.strokes:
                img = rasterize(cand.strokes, **raster_cfg)
                jobs.append(("fb", idx, k, img))

    log(f"[{sys_spec.label}:formulas] judging {len(jobs)} image(s) across {num_seeds} seed(s)...")
    preds = judge_images_cached(
        judge,
        [j[3] for j in jobs],
        use_cache=use_judge_cache,
        cache_dir=cache_dir,
        log=log,
    )

    main_preds: dict[tuple[int, int], str] = {}
    fb_preds: dict[tuple[int, int], str] = {}
    for (jkind, idx, k, _), pred in zip(jobs, preds):
        if jkind == "main":
            main_preds[(idx, k)] = pred
        else:
            fb_preds[(idx, k)] = pred

    records: list[dict[str, Any]] = []
    strict_records: list[dict[str, Any]] = []
    fallback_records: list[dict[str, Any]] = []
    new_print_cal: dict[str, dict[str, Any]] = {}

    for idx, item in enumerate(items):
        weight = formula_frequency_weight(item.latex, token_freqs)
        model_ref_canon = canonicalize(item.latex)
        ref_canon = bench_canonicalize(item.latex)
        ref_tok_variants = _bench_formula_ref_token_variants(item.latex)
        ref_toks = ref_tok_variants[0]
        content_toks = [t for t in tokenize(model_ref_canon) if t not in ("{", "}")]
        p_cal = print_cal.get(item.id)
        cands = candidates_per_item[idx]
        supported = bool(cands and cands[0].supported and all(c.supported for c in cands))

        seed_preds: list[str] = []
        seed_passed: list[bool] = []
        seed_cers: list[float] = []

        if supported:
            for k in range(len(seeds)):
                pred_raw = main_preds.get((idx, k), "")
                seed_preds.append(pred_raw)
                pred_toks = tokenize(bench_canonicalize(pred_raw))
                ops = min(
                    (token_edit_ops(rt, pred_toks) for rt in ref_tok_variants),
                    key=lambda o: o.distance,
                )
                seed_passed.append(ops.distance == 0)
                seed_cers.append(ops.distance / max(len(ref_toks), 1))

        pass_count = sum(seed_passed)
        passed = supported and (pass_count >= thresh)
        possible = supported and (pass_count >= 1)
        mean_cer = round(sum(seed_cers) / len(seed_cers), 4) if seed_cers else None
        collapsed = (mean_cer is not None and mean_cer > 0.5) if supported else True

        if sys_spec.kind == "print" and sys_spec.glyph_source == "bank":
            p_entry = {
                "passed": passed,
                "possible": possible,
                "pass_count": pass_count,
                "supported": supported,
                "font_substituted": _uses_font_substitution(item.latex, item.renderer_how),
                "pred_canon": bench_canonicalize(seed_preds[0]) if seed_preds else None,
            }
            new_print_cal[item.id] = p_entry
            p_cal = p_entry

        if passed:
            status = "pass"
            reason_hr = None
            detail = None
        else:
            first_unsup = next((c for c in cands if not c.supported), None)
            fk = (first_unsup.failure_kind if first_unsup is not None else None) or "unsupported"
            status, reason_hr = classify_failure_reason(
                supported=supported,
                failure_kind=fk,
                latex=item.latex,
                renderer_how=item.renderer_how,
                is_renderer_system=is_renderer,
                print_cal_entry=p_cal,
                human_token_cal=human_cal,
                target_tokens=content_toks,
            )
            first_fail_pred = next(
                (p for p, ok in zip(seed_preds, seed_passed) if not ok),
                seed_preds[0] if seed_preds else "",
            )
            if not supported:
                detail = (
                    first_unsup.unsupported_reason
                    if first_unsup is not None and first_unsup.unsupported_reason
                    else "nepodržano"
                )
            elif _uses_font_substitution(item.latex, item.renderer_how) and is_renderer:
                detail = f"zamjena u rendereru ({item.renderer_how}) -> pročitano: {bench_canonicalize(first_fail_pred) if first_fail_pred else ''}"
            else:
                pred_sample = bench_canonicalize(first_fail_pred) if first_fail_pred else ""
                detail = (
                    f"CER={mean_cer:.3f}, točno {pass_count}/{num_seeds} sjemena "
                    f"(pročitano: '{pred_sample[:60]}')"
                    if mean_cer is not None
                    else "nepodržano"
                )

        matches_print_pred: bool | None = None
        if supported and seed_preds and p_cal and p_cal.get("pred_canon"):
            matches_print_pred = bench_canonicalize(seed_preds[0]) == p_cal["pred_canon"]

        seen_in_train = model_ref_canon in train_seen_labels if train_seen_labels else None

        rec = {
            "id": item.id,
            "level": item.level,
            "constructs": list(item.constructs),
            "latex": item.latex,
            "supported": supported,
            "passed": passed,
            "possible": possible,
            "pass_count": pass_count,
            "num_seeds": num_seeds,
            "status": status,
            "failure_reason": reason_hr,
            "failure_detail": detail,
            "mean_cer": mean_cer,
            "collapsed": collapsed if item.level == 4 else None,
            "weight": weight,
            "seen_in_train": seen_in_train,
            "predictions": seed_preds,
            "seed_passed": seed_passed,
            "how": cands[0].how if cands else "",
            "personal_only": (cands[0].personal_only if cands else False) if is_renderer else False,
            "personal_any": (cands[0].personal_any if cands else False) if is_renderer else False,
            "matches_print_pred": matches_print_pred,
        }
        records.append(rec)

        if sys_spec.kind == "model":
            assert model_sys is not None and model_sys.vocab is not None
            raw_unk = sorted(set(model_sys.vocab.unknown_tokens(item.latex)))
            if not raw_unk and supported:
                strict_records.append(dict(rec))
            else:
                strict_records.append(
                    {
                        **rec,
                        "supported": False,
                        "passed": False,
                        "possible": False,
                        "pass_count": 0,
                        "status": "out_of_vocab" if raw_unk else rec["status"],
                        "failure_reason": REASON_OUT_OF_VOCAB if raw_unk else rec["failure_reason"],
                        "failure_detail": f"nepoznati tokeni (bez prepisivanja): {', '.join(raw_unk)}"
                        if raw_unk
                        else rec["failure_detail"],
                    }
                )

            if supported:
                fallback_records.append(dict(rec))
            else:
                fb_cands = fallback_candidates_per_item.get(idx, [])
                fb_sup = bool(fb_cands and fb_cands[0].supported and all(c.supported for c in fb_cands))
                fb_seed_preds: list[str] = []
                fb_seed_passed: list[bool] = []
                fb_seed_cers: list[float] = []
                if fb_sup:
                    for k in range(len(seeds)):
                        pr = fb_preds.get((idx, k), "")
                        fb_seed_preds.append(pr)
                        pr_toks = tokenize(bench_canonicalize(pr))
                        ops = min(
                            (token_edit_ops(rt, pr_toks) for rt in ref_tok_variants),
                            key=lambda o: o.distance,
                        )
                        fb_seed_passed.append(ops.distance == 0)
                        fb_seed_cers.append(ops.distance / max(len(ref_toks), 1))
                fb_pc = sum(fb_seed_passed)
                fb_pass = fb_sup and (fb_pc >= thresh)
                fb_poss = fb_sup and (fb_pc >= 1)
                if fb_pass:
                    fb_status, fb_reason, fb_detail = "pass", None, None
                else:
                    fb_fk = fb_cands[0].failure_kind if fb_cands else "unsupported"
                    fb_status, fb_reason = classify_failure_reason(
                        supported=fb_sup,
                        failure_kind=fb_fk,
                        latex=item.latex,
                        renderer_how=item.renderer_how,
                        is_renderer_system=True,
                        print_cal_entry=p_cal,
                        human_token_cal=human_cal,
                        target_tokens=content_toks,
                    )
                    fb_detail = (
                        fb_cands[0].unsupported_reason
                        if not fb_sup and fb_cands
                        else f"rezervni renderer: {fb_pc}/{num_seeds} sjemena"
                    )
                fallback_records.append(
                    {
                        **rec,
                        "supported": fb_sup,
                        "passed": fb_pass,
                        "possible": fb_poss,
                        "pass_count": fb_pc,
                        "status": fb_status,
                        "failure_reason": fb_reason,
                        "failure_detail": fb_detail,
                        "mean_cer": round(sum(fb_seed_cers) / len(fb_seed_cers), 4) if fb_seed_cers else None,
                        "predictions": fb_seed_preds,
                        "seed_passed": fb_seed_passed,
                        "how": f"fallback:{fb_cands[0].how}" if fb_cands else "fallback",
                    }
                )

    if sys_spec.kind == "print" and sys_spec.glyph_source == "bank" and use_judge_cache:
        save_print_calibration(new_print_cal, cache_dir=cache_dir)

    by_level = {
        str(lvl): _aggregation_summary([r for r in records if r["level"] == lvl])
        for lvl in sorted({r["level"] for r in records})
    }

    all_constructs: list[str] = []
    for r in records:
        for c in r["constructs"]:
            if c not in all_constructs:
                all_constructs.append(c)
    by_construct = {
        c: _aggregation_summary([r for r in records if c in r["constructs"]])
        for c in all_constructs
    }

    # Level 4 stress metrics: collapse (CER > 0.5) and bar_length max passing series length
    l4_records = [r for r in records if r["level"] == 4]
    bar_series: dict[str, dict[str, Any]] = {}
    for series_kind in ("frac", "frac_denominator", "sqrt", "overline"):
        series_items = [
            r
            for r in l4_records
            if "bar_length" in r["constructs"]
            and series_kind in r["constructs"]
            and any(c.startswith("len") for c in r["constructs"])
        ]
        if not series_items:
            continue
        passed_lengths: list[int] = []
        all_lengths: dict[int, bool] = {}
        for r in series_items:
            len_tag = next((c for c in r["constructs"] if c.startswith("len")), "len0")
            try:
                length_val = int(len_tag[3:])
            except ValueError:
                continue
            all_lengths[length_val] = bool(r["passed"])
            if r["passed"]:
                passed_lengths.append(length_val)
        bar_series[series_kind] = {
            "max_passing_length": max(passed_lengths) if passed_lengths else 0,
            "lengths": dict(sorted(all_lengths.items())),
        }

    level4_stress = {
        "total": len(l4_records),
        "collapsed_count": sum(1 for r in l4_records if r.get("collapsed")),
        "collapsed_ids": [r["id"] for r in l4_records if r.get("collapsed")],
        "bar_length_series": bar_series,
    }

    result: dict[str, Any] = {
        "summary": _aggregation_summary(records),
        "unweighted_summary": _aggregation_summary([r for r in records if r.get("weight") is None]),
        "by_level": by_level,
        "by_construct": by_construct,
        "level4_stress": level4_stress,
        "render_seconds": render_seconds,
        "glyph_sources": _aggregate_source_stats(candidates_per_item) if is_renderer else {},
        "items": records,
    }
    if sys_spec.kind == "model":
        result["strict_summary"] = _aggregation_summary(strict_records)
        result["fallback_summary"] = _aggregation_summary(fallback_records)
        result["strict_unweighted_summary"] = _aggregation_summary(
            [r for r in strict_records if r.get("weight") is None]
        )
        result["fallback_unweighted_summary"] = _aggregation_summary(
            [r for r in fallback_records if r.get("weight") is None]
        )
        if train_seen_labels:
            result["seen_in_train_summary"] = _aggregation_summary(
                [r for r in records if r.get("seen_in_train") is True]
            )
            result["unseen_in_train_summary"] = _aggregation_summary(
                [r for r in records if r.get("seen_in_train") is False]
            )
    return result


# ---------------------------------------------------------------------------
# Text & Documents evaluation (renderer --strict check + TextJudge slots)
# ---------------------------------------------------------------------------


def _evaluate_text_items(
    items: Sequence[TextBenchItem],
    *,
    sys_spec: SystemSpec,
    seeds: Sequence[int],
    bank: SymbolBank,
    glyph_source: GlyphSource | None = None,
    local_text_judge: TextJudge | None = None,
    vlm_text_judge: TextJudge | None = None,
) -> dict[str, Any]:
    style_name = sys_spec.arg if sys_spec.kind == "style" else None
    engine_name = "model" if sys_spec.kind == "model" else "mathtext"
    seed0 = seeds[0] if seeds else 0

    if style_name:
        writer0 = load_style(style_name, seed=seed0, glyph_source=glyph_source)
        assert writer0 is not None
    else:
        writer0 = GlyphWriter(bank, style_seed=seed0, glyph_source=glyph_source)

    records: list[dict[str, Any]] = []
    for item in items:
        if item.kind in ("markdown_inline_math", "markdown_structure"):
            doc = parse_markdown(item.text)
        else:
            doc = Document([Paragraph([Text(item.text)])])

        if style_name:
            w = load_style(style_name, seed=seed0, glyph_source=glyph_source)
            assert w is not None
        else:
            w = GlyphWriter(writer0.bank, style_seed=seed0, glyph_source=glyph_source)

        res = render_document(doc, engine=engine_name, seed=seed0, writer=w)
        has_ink = any(p.strokes for p in res.pages)
        strict_ok = len(res.strict_failures) == 0 and has_ink

        kinds = {k for k, _ in res.coverage.how.values()}
        has_outline = ("outline" in kinds) or ("missing" in kinds)
        handwritten_ok = strict_ok and not has_outline

        personal_only = False
        personal_any = False
        if isinstance(w, StyleWriter):
            origins = []
            for k, detail in res.coverage.how.values():
                if k in ("dataset", "substitute"):
                    origins.append(w.origin.get(detail, ""))
                elif k == "composed":
                    origins.append(w.origin.get(detail.split("+", 1)[0], ""))
            if origins:
                personal_only = all(o == w.personal for o in origins)
                personal_any = any(o == w.personal for o in origins)

        failure_reason = None
        failure_detail = None
        status = "pass"
        if not strict_ok:
            status = "unsupported"
            failure_reason = REASON_UNSUPPORTED
            failure_detail = (
                "; ".join(i.describe() for i in res.strict_failures)
                if res.strict_failures
                else "prazan izlaz"
            )
        elif has_outline:
            outline_chars = [
                f"{chr(cp)}(U+{cp:04X})"
                for cp, (k, _) in sorted(res.coverage.how.items())
                if k in ("outline", "missing")
            ]
            failure_detail = f"obris fonta: {', '.join(outline_chars)}"

        records.append(
            {
                "id": item.id,
                "lang": item.lang,
                "kind": item.kind,
                "text": item.text,
                "strict_passed": strict_ok,
                "handwritten_without_outline": handwritten_ok,
                "has_outline": has_outline,
                "passed": strict_ok,
                "possible": strict_ok,
                "supported": strict_ok,
                "status": status,
                "failure_reason": failure_reason,
                "failure_detail": failure_detail,
                "personal_only": personal_only,
                "personal_any": personal_any,
            }
        )

    total = len(records)
    strict_passed = sum(1 for r in records if r["strict_passed"])
    no_outline = sum(1 for r in records if r["handwritten_without_outline"])
    outline_count = sum(1 for r in records if r["has_outline"])

    by_kind: dict[str, dict[str, Any]] = {}
    for k in dict.fromkeys(r["kind"] for r in records):
        sub = [r for r in records if r["kind"] == k]
        by_kind[k] = {
            "total": len(sub),
            "strict_passed": sum(1 for r in sub if r["strict_passed"]),
            "handwritten_without_outline": sum(1 for r in sub if r["handwritten_without_outline"]),
            "has_outline": sum(1 for r in sub if r["has_outline"]),
        }

    # Two TextJudge slots required by owner's decision #1 & #4
    local_slot: dict[str, Any] = {
        "name": local_text_judge.name if local_text_judge is not None else None,
        "kind": "local",
        "measured": False,
        "status": "nije mjereno",
        "cer": None,
        "diacritics_accuracy": None,
    }
    vlm_slot: dict[str, Any] = {
        "name": vlm_text_judge.name if vlm_text_judge is not None else None,
        "kind": "vlm",
        "measured": False,
        "status": "nije mjereno",
        "cer": None,
        "diacritics_accuracy": None,
        "disagreements": None,
    }

    return {
        "summary": {
            "total": total,
            "strict_passed": strict_passed,
            "strict_coverage": round(strict_passed / total, 4) if total else 0.0,
            "handwritten_without_outline": no_outline,
            "handwritten_coverage": round(no_outline / total, 4) if total else 0.0,
            "has_outline": outline_count,
            "personal_only": sum(1 for r in records if r["personal_only"]),
            "personal_any": sum(1 for r in records if r["personal_any"]),
            "legibility_status": "nije mjereno",
        },
        "text_judges": {
            "local_recognizer": local_slot,
            "vlm_recognizer": vlm_slot,
        },
        "by_kind": by_kind,
        "items": records,
    }


def _evaluate_document_items(
    doc_paths: Sequence[Path],
    *,
    sys_spec: SystemSpec,
    seeds: Sequence[int],
    bank: SymbolBank,
    glyph_source: GlyphSource | None = None,
) -> dict[str, Any]:
    style_name = sys_spec.arg if sys_spec.kind == "style" else None
    engine_name = "model" if sys_spec.kind == "model" else "mathtext"
    seed0 = seeds[0] if seeds else 0

    records: list[dict[str, Any]] = []
    for path in doc_paths:
        doc = parse_markdown(path.read_text(encoding="utf-8"))
        if style_name:
            w = load_style(style_name, seed=seed0, glyph_source=glyph_source)
            assert w is not None
        else:
            w = GlyphWriter(bank, style_seed=seed0, glyph_source=glyph_source)
        res = render_document(doc, engine=engine_name, seed=seed0, writer=w)
        has_ink = any(p.strokes for p in res.pages)
        strict_ok = len(res.strict_failures) == 0 and has_ink
        kinds = {k for k, _ in res.coverage.how.values()}
        has_outline = ("outline" in kinds) or ("missing" in kinds)
        records.append(
            {
                "id": path.stem,
                "path": str(path),
                "pages": len(res.pages),
                "strict_passed": strict_ok,
                "has_outline": has_outline,
                "strict_failures": [i.describe() for i in res.strict_failures],
            }
        )

    total = len(records)
    strict_passed = sum(1 for r in records if r["strict_passed"])
    return {
        "summary": {
            "total": total,
            "strict_passed": strict_passed,
            "strict_coverage": round(strict_passed / total, 4) if total else 0.0,
        },
        "items": records,
    }


# ---------------------------------------------------------------------------
# Top-level failure reasons & Markdown report formatting (Croatian)
# ---------------------------------------------------------------------------


def collect_top_failure_reasons(
    report: Mapping[str, Any],
    *,
    limit: int = 20,
) -> list[dict[str, Any]]:
    """Aggregate the top ``limit`` specific failure reasons across symbols and formulas."""
    counter: Counter[tuple[str, str, str]] = Counter()
    examples: dict[tuple[str, str, str], list[str]] = {}

    for part_name in ("symbols", "formulas"):
        part = report.get("parts", {}).get(part_name)
        if not part:
            continue
        for item in part.get("items", []):
            if item.get("passed"):
                continue
            reason = item.get("failure_reason") or REASON_UNSUPPORTED
            cat = item.get("category") or f"razina {item.get('level')}"
            # Sub-bucket detail
            detail = item.get("failure_detail") or ""
            if reason == REASON_OUT_OF_VOCAB:
                sub = detail
            elif reason == REASON_UNSUPPORTED:
                if "obris fonta" in detail:
                    sub = "obris fonta (nedostaje rukopisni simbol u banci)"
                else:
                    sub = detail.split(":")[0] if detail else "nepodržana konstrukcija"
            elif reason == REASON_JUDGE_BLIND:
                sub = "sudac ne prepoznaje ni tiskani uzor ni ljudski rukopis"
            else:
                if "zamjena u rendereru" in detail:
                    sub = r"zamjena sličnim znakom u rendereru (\mathcal/\mathfrak/lookalike)"
                else:
                    sub = "pogrešno pročitano od strane suca"
            key = (part_name, reason, f"{cat}: {sub}")
            counter[key] += 1
            examples.setdefault(key, []).append(f"{item['id']} ({item['latex']})")

    out: list[dict[str, Any]] = []
    for (part_name, reason, desc), count in counter.most_common(limit):
        out.append(
            {
                "part": part_name,
                "reason": reason,
                "description": desc,
                "count": count,
                "examples": examples[(part_name, reason, desc)][:5],
            }
        )
    return out


def _pct(val: float | None) -> str:
    if val is None:
        return "—"
    return f"{100.0 * val:.1f} %"


def _hr_nad_stavkama(n: int) -> str:
    if n % 10 == 1 and n % 100 != 11:
        return f"nad {n} stavkom"
    if 2 <= (n % 10) <= 4 and not (12 <= (n % 100) <= 14):
        return f"nad {n} stavke"
    return f"nad {n} stavki"


def _pct_weighted_summary(summary: Mapping[str, Any], weights_available: bool) -> str:
    if not weights_available:
        return "težine nisu dostupne"
    w_cov = summary.get("weighted_coverage")
    w_n = int(summary.get("weighted_count", 0))
    u_n = int(summary.get("unweighted_count", 0))
    return f"{_pct(w_cov)} ({_hr_nad_stavkama(w_n)}; {u_n} bez težine)"


def _get_unweighted_summary(part_data: Mapping[str, Any]) -> dict[str, Any]:
    if "unweighted_summary" in part_data:
        return part_data["unweighted_summary"]
    return _aggregation_summary([r for r in part_data.get("items", []) if r.get("weight") is None])


def format_bench_report_markdown(report: Mapping[str, Any]) -> str:
    """Format the full Croatian coverage report ``report.md``."""
    cfg = report["config"]
    parts = report.get("parts", {})
    sys_label = cfg["system"]
    seeds = cfg["seeds"]
    thresh = cfg["reliable_threshold"]
    weights_available = bool(cfg.get("weighted_by_mathwriting_train", False))

    lines: list[str] = [
        f"# Izvještaj benchmarka pokrivenosti: `{sys_label}`",
        "",
        f"- **Sustav:** `{sys_label}`",
        f"- **Dijelovi:** `{', '.join(cfg['parts'])}`",
        f"- **Sjemena:** `{seeds}` (prag prolaza: pouzdano ≥ {thresh}/{len(seeds)}, moguće ≥ 1/{len(seeds)})",
        f"- **Sudac formula:** `{cfg['judge']}`",
        f"- **Trajanje:** {cfg['elapsed_seconds']:.1f} s",
        "",
        "## Sažetak pokrivenosti po dijelovima",
        "",
        "| Dio | Stavki | Nepodržano | Izvan rječnika | Sudac slijep | Krivo pročitano | Prolaz (pouzdano) | Moguće (≥1) | Pokrivenost % | Ponderirana % |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    part_titles = {
        "symbols": "Simboli (u nosivoj formuli)",
        "formulas": "Formule (razine 1–4)",
    }
    for pkey in ("symbols", "formulas"):
        if pkey not in parts:
            continue
        s = parts[pkey]["summary"]
        lines.append(
            f"| {part_titles[pkey]} | {s['total']} | {s['unsupported']} | {s['out_of_vocab']} | "
            f"{s['judge_blind']} | {s['misread']} | {s['passed']} | {s['possible']} | "
            f"{_pct(s['coverage'])} | {_pct_weighted_summary(s, weights_available)} |"
        )
        if weights_available and int(s.get("unweighted_count", 0)) > 0:
            u = _get_unweighted_summary(parts[pkey])
            lines.append(
                f"| ↳ {part_titles[pkey]} — stavke bez težine | {u['total']} | {u['unsupported']} | "
                f"{u['out_of_vocab']} | {u['judge_blind']} | {u['misread']} | {u['passed']} | "
                f"{u['possible']} | {_pct(u['coverage'])} | — (bez težine) |"
            )

    for tkey, ttitle in (("text_hr", "Tekst HR"), ("text_en", "Tekst EN")):
        if tkey in parts:
            ts = parts[tkey]["summary"]
            lines.append(
                f"| {ttitle} (`--strict` / bez obrisa) | {ts['total']} | "
                f"{ts['total'] - ts['strict_passed']} (obris: {ts['has_outline']}) | 0 | — | — | "
                f"{ts['strict_passed']} ({ts['handwritten_without_outline']} rukopis) | "
                f"{ts['strict_passed']} | {_pct(ts['strict_coverage'])} ({_pct(ts['handwritten_coverage'])} rukopis) | — |"
            )

    if "documents" in parts:
        ds = parts["documents"]["summary"]
        lines.append(
            f"| Dokumenti (`--strict`) | {ds['total']} | {ds['total'] - ds['strict_passed']} | 0 | — | — | "
            f"{ds['strict_passed']} | {ds['strict_passed']} | {_pct(ds['strict_coverage'])} | — |"
        )

    lines.append("")
    if weights_available:
        lines.append(
            "> **Značenje težina (`Ponderirana %`):** glavna brojka je neponderirana (`Pokrivenost %`). "
            "Ponderirana pokrivenost računa se **samo** nad stavkama kojima su svi tokeni poznati u "
            "MathWriting `train` (za simbole relativna učestalost primarnog tokena; za formule geometrijska "
            "sredina relativnih učestalosti tokena nakon prepisivanja, bez `{` i `}`). Uz svaku ponderiranu "
            "brojku navedeno je nad koliko je stavki izračunata i koliko ih je bez težine; stavke s nepoznatim "
            "tokenom nemaju težinu i prikazane su u vlastitom retku s neponderiranom pokrivenošću."
        )
    else:
        lines.append(
            "> **Značenje težina (`Ponderirana %`):** težine nisu dostupne jer učestalosti tokena iz "
            "MathWriting `train` nisu učitane."
        )

    # Model specific comparison table: after rewrite vs strict vs fallback
    if cfg["system_kind"] == "model":
        lines.extend(
            [
                "",
                "## Model formula: usporedba načina (prepisano / strogo / s rezervom)",
                "",
                "| Dio | Način | Podržano | Izvan rječnika / nepodržano | Prolaz (pouzdano) | Moguće (≥1) | Pokrivenost % | Ponderirana % |",
                "|---|---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for pkey, ptitle in (("symbols", "Simboli"), ("formulas", "Formule")):
            if pkey not in parts:
                continue
            pdata = parts[pkey]
            for mkey, mlabel in (
                ("summary", "Model sam (nakon prepisivanja)"),
                ("strict_summary", "Model sam (strogo, bez prepisivanja)"),
                ("fallback_summary", "Sustav s rezervom (model + renderer)"),
            ):
                ms = pdata.get(mkey)
                if not ms:
                    continue
                unavail = ms["unsupported"] + ms["out_of_vocab"]
                lines.append(
                    f"| {ptitle} | {mlabel} | {ms['supported']}/{ms['total']} | {unavail} | "
                    f"{ms['passed']} | {ms['possible']} | {_pct(ms['coverage'])} | "
                    f"{_pct_weighted_summary(ms, weights_available)} |"
                )
            if weights_available and int(pdata["summary"].get("unweighted_count", 0)) > 0:
                for ukey, ulabel in (
                    ("unweighted_summary", "↳ Stavke bez težine (model sam)"),
                    ("fallback_unweighted_summary", "↳ Stavke bez težine (s rezervom)"),
                ):
                    us = pdata.get(ukey)
                    if not us or us.get("total", 0) == 0:
                        continue
                    unavail = us["unsupported"] + us["out_of_vocab"]
                    lines.append(
                        f"| {ptitle} | {ulabel} | {us['supported']}/{us['total']} | {unavail} | "
                        f"{us['passed']} | {us['possible']} | {_pct(us['coverage'])} | — (bez težine) |"
                    )

        if "formulas" in parts and "seen_in_train_summary" in parts["formulas"]:
            s_seen = parts["formulas"]["seen_in_train_summary"]
            s_unseen = parts["formulas"]["unseen_in_train_summary"]
            lines.extend(
                [
                    "",
                    "### Viđene i neviđene formule u MathWriting `train`",
                    "",
                    "| Skupina | Stavki | Podržano | Prolaz (pouzdano) | Moguće (≥1) | Pokrivenost % | Srednji CER |",
                    "|---|---:|---:|---:|---:|---:|---:|",
                    f"| Viđene u `train` | {s_seen['total']} | {s_seen['supported']} | {s_seen['passed']} | {s_seen['possible']} | {_pct(s_seen['coverage'])} | {s_seen['mean_cer'] if s_seen['mean_cer'] is not None else '—'} |",
                    f"| Neviđene u `train` | {s_unseen['total']} | {s_unseen['supported']} | {s_unseen['passed']} | {s_unseen['possible']} | {_pct(s_unseen['coverage'])} | {s_unseen['mean_cer'] if s_unseen['mean_cer'] is not None else '—'} |",
                ]
            )

    # Personal style share for style:IME
    if cfg["system_kind"] == "style":
        lines.extend(
            [
                "",
                f"## Udio osobnih simbola (`{sys_label}`)",
                "",
                "| Dio | Stavki | Samo osobni simboli | Barem jedan osobni simbol | Zamjena generičkim / obris |",
                "|---|---:|---:|---:|---:|",
            ]
        )
        if "symbols" in parts:
            ss = parts["symbols"]["summary"]
            own_sym = ss.get("symbol_in_personal_bank", 0)
            lines.append(
                f"| Simboli (sam simbol u banci / nosiva formula) | {ss['total']} | "
                f"{own_sym} ({_pct(own_sym / max(ss['total'], 1))}) / nosiva: {ss['personal_only']} ({_pct(ss['personal_only'] / max(ss['total'], 1))}) | "
                f"{ss['personal_any']} ({_pct(ss['personal_any'] / max(ss['total'], 1))}) | "
                f"{ss['total'] - ss['personal_only']} |"
            )
        if "formulas" in parts:
            fs = parts["formulas"]["summary"]
            lines.append(
                f"| Formule | {fs['total']} | {fs['personal_only']} ({_pct(fs['personal_only'] / max(fs['total'], 1))}) | "
                f"{fs['personal_any']} ({_pct(fs['personal_any'] / max(fs['total'], 1))}) | "
                f"{fs['total'] - fs['personal_only']} |"
            )
        for tkey, ttitle in (("text_hr", "Tekst HR"), ("text_en", "Tekst EN")):
            if tkey in parts:
                ts = parts[tkey]["summary"]
                lines.append(
                    f"| {ttitle} | {ts['total']} | {ts['personal_only']} ({_pct(ts['personal_only'] / max(ts['total'], 1))}) | "
                    f"{ts['personal_any']} ({_pct(ts['personal_any'] / max(ts['total'], 1))}) | "
                    f"{ts['total'] - ts['personal_only']} |"
                )

    # Glyph source breakdown (when glyph_source == "scrawler" or present)
    if cfg.get("glyph_source") == "scrawler":
        lines.extend(
            [
                "",
                f"## Izvori znakova (`{sys_label}`)",
                "",
                "| Dio | Osobni (pojav. / razl.) | Scrawler (pojav. / razl.) | Generički (pojav. / razl.) | Proceduralno (pojav. / razl.) |",
                "|---|---:|---:|---:|---:|",
            ]
        )
        for pkey, ptitle in (("symbols", "Simboli"), ("formulas", "Formule")):
            if pkey not in parts:
                continue
            gs = parts[pkey].get("glyph_sources") or {}
            occ = gs.get("occurrences") or {}
            dist = gs.get("distinct_labels") or {}
            lines.append(
                f"| {ptitle} | {occ.get('personal', 0)} / {dist.get('personal', 0)} | "
                f"{occ.get('scrawler', 0)} / {dist.get('scrawler', 0)} | "
                f"{occ.get('generic', 0)} / {dist.get('generic', 0)} | "
                f"{occ.get('procedural', 0)} / {dist.get('procedural', 0)} |"
            )

    # Symbols breakdown by category
    if "symbols" in parts:
        sdata = parts["symbols"]
        lines.extend(
            [
                "",
                "## Simboli po kategoriji",
                "",
                "| Kategorija | Stavki | Nepodržano | Izvan rječnika | Sudac slijep | Krivo pročitano | Prolaz | Moguće | Pokrivenost % | Ponderirana % |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for cat, cs in sdata["by_category"].items():
            lines.append(
                f"| `{cat}` | {cs['total']} | {cs['unsupported']} | {cs['out_of_vocab']} | "
                f"{cs['judge_blind']} | {cs['misread']} | {cs['passed']} | {cs['possible']} | "
                f"{_pct(cs['coverage'])} | {_pct_weighted_summary(cs, weights_available)} |"
            )
        if weights_available and int(sdata["summary"].get("unweighted_count", 0)) > 0:
            su = _get_unweighted_summary(sdata)
            lines.append(
                f"| **Stavke bez težine (ukupno)** | {su['total']} | {su['unsupported']} | "
                f"{su['out_of_vocab']} | {su['judge_blind']} | {su['misread']} | {su['passed']} | "
                f"{su['possible']} | {_pct(su['coverage'])} | — (bez težine) |"
            )

    # Formulas breakdown by level and construct
    if "formulas" in parts:
        fdata = parts["formulas"]
        lines.extend(
            [
                "",
                "## Formule po razini",
                "",
                "| Razina | Stavki | Nepodržano | Izvan rječnika | Sudac slijep | Krivo pročitano | Prolaz | Moguće | Pokrivenost % | Ponderirana % | Srednji CER |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for lvl, ls in fdata["by_level"].items():
            cer_str = f"{ls['mean_cer']:.4f}" if ls.get("mean_cer") is not None else "—"
            lines.append(
                f"| Razina {lvl} | {ls['total']} | {ls['unsupported']} | {ls['out_of_vocab']} | "
                f"{ls['judge_blind']} | {ls['misread']} | {ls['passed']} | {ls['possible']} | "
                f"{_pct(ls['coverage'])} | {_pct_weighted_summary(ls, weights_available)} | {cer_str} |"
            )
        if weights_available and int(fdata["summary"].get("unweighted_count", 0)) > 0:
            fu = _get_unweighted_summary(fdata)
            fu_cer = f"{fu['mean_cer']:.4f}" if fu.get("mean_cer") is not None else "—"
            lines.append(
                f"| **Stavke bez težine (ukupno)** | {fu['total']} | {fu['unsupported']} | "
                f"{fu['out_of_vocab']} | {fu['judge_blind']} | {fu['misread']} | {fu['passed']} | "
                f"{fu['possible']} | {_pct(fu['coverage'])} | — (bez težine) | {fu_cer} |"
            )

        l4 = fdata.get("level4_stress", {})
        if l4 and l4.get("total", 0) > 0:
            lines.extend(
                [
                    "",
                    "### Razina 4: stres i nizovi duljina crte (`bar_length`)",
                    "",
                    f"- **Raspad (CER > 0,5 ili nepodržano):** {l4['collapsed_count']}/{l4['total']} "
                    f"({', '.join(l4['collapsed_ids']) if l4['collapsed_ids'] else 'nema'})",
                ]
            )
            if l4.get("bar_length_series"):
                lines.extend(
                    [
                        "",
                        "| Niz duljina crte | Prolazi po duljini (1, 2, 4, 8, 16) | Najveća duljina koja prolazi |",
                        "|---|---|---:|",
                    ]
                )
                for skind, sinfo in l4["bar_length_series"].items():
                    lmap = ", ".join(
                        f"{k}: {'DA' if v else 'NE'}" for k, v in sinfo["lengths"].items()
                    )
                    lines.append(f"| `{skind}` | {lmap} | **{sinfo['max_passing_length']}** |")

        failing_constructs = [
            (c, cs) for c, cs in fdata.get("by_construct", {}).items() if cs["passed"] < cs["total"]
        ]
        if failing_constructs:
            failing_constructs.sort(key=lambda kv: (kv[1]["coverage"], -(kv[1]["total"] - kv[1]["passed"]), kv[0]))
            lines.extend(
                [
                    "",
                    "### Formule po oznaci konstrukcije (oznake s padovima)",
                    "",
                    "| Oznaka konstrukcije | Stavki | Prolaz | Moguće | Nepodržano / OOV | Pokrivenost % |",
                    "|---|---:|---:|---:|---:|---:|",
                ]
            )
            for cname, cs in failing_constructs[:30]:
                unavail = cs["unsupported"] + cs["out_of_vocab"]
                lines.append(
                    f"| `{cname}` | {cs['total']} | {cs['passed']} | {cs['possible']} | {unavail} | {_pct(cs['coverage'])} |"
                )

    # Text section
    if "text_hr" in parts or "text_en" in parts:
        lines.extend(
            [
                "",
                "## Tekstualni dio",
                "",
                "### Čitljivost teksta (dva čitača)",
                "",
                "| Dio | Čitač | Status | CER | Dijakritici (č ć š ž đ dž lj nj) | Razilaženja čitača |",
                "|---|---|---|---|---|---|",
            ]
        )
        for tkey, ttitle in (("text_hr", "Tekst HR"), ("text_en", "Tekst EN")):
            if tkey not in parts:
                continue
            tj = parts[tkey]["text_judges"]
            loc = tj["local_recognizer"]
            vlm = tj["vlm_recognizer"]
            lines.append(
                f"| {ttitle} | Lokalni prepoznavač | {loc['status']} | "
                f"{loc['cer'] if loc['cer'] is not None else '—'} | "
                f"{loc['diacritics_accuracy'] if loc['diacritics_accuracy'] is not None else '—'} | — |"
            )
            lines.append(
                f"| {ttitle} | Vizualni jezični model (VLM) | {vlm['status']} | "
                f"{vlm['cer'] if vlm['cer'] is not None else '—'} | "
                f"{vlm['diacritics_accuracy'] if vlm['diacritics_accuracy'] is not None else '—'} | "
                f"{vlm['disagreements'] if vlm['disagreements'] is not None else '—'} |"
            )

        for tkey, ttitle in (("text_hr", "Tekst HR"), ("text_en", "Tekst EN")):
            if tkey not in parts:
                continue
            lines.extend(
                [
                    "",
                    f"### {ttitle} po vrsti stavke (`--strict` izvještaj renderera)",
                    "",
                    "| Vrsta (`kind`) | Stavki | Bez gubitka (`--strict`) | Rukopis bez obrisa fonta | Obris fonta (`outline`) |",
                    "|---|---:|---:|---:|---:|",
                ]
            )
            for kind, ks in parts[tkey]["by_kind"].items():
                lines.append(
                    f"| `{kind}` | {ks['total']} | {ks['strict_passed']} | "
                    f"{ks['handwritten_without_outline']} | {ks['has_outline']} |"
                )

    # Judge calibration section (blind items + weak human tokens)
    cal = report.get("judge_calibration", {})
    lines.extend(
        [
            "",
            "## Kalibracija i granice suca",
            "",
        ]
    )
    for pkey, ptitle in (("symbols", "Simboli"), ("formulas", "Formule")):
        if pkey not in parts:
            continue
        ps = parts[pkey]["summary"]
        blind_items = [r for r in parts[pkey]["items"] if r["status"] == "judge_blind"]
        lines.append(
            f"- **{ptitle}:** sudac slijep na **{len(blind_items)}/{ps['total']}** stavki "
            f"(pokrivenost bez tih stavki: **{_pct(ps['coverage_excluding_blind'])}**; "
            f"slaganje s predviđanjem suca na tiskanom uzoru: "
            f"**{ps['relative_to_print_matches']}/{ps['relative_to_print_total']}**)."
        )
        if blind_items:
            blind_list = ", ".join(f"`{r['id']}` (`{r['latex']}`)" for r in blind_items)
            lines.append(f"  - Stavke gdje sudac ne čita ni ljudski ni tiskani uzor: {blind_list}")

    weak_human = cal.get("weak_human_tokens", [])
    if weak_human:
        weak_str = ", ".join(
            f"`{w['token']}` ({w['hits']}/{w['total']}, {100.0 * w['accuracy']:.0f} %)"
            for w in weak_human
        )
        lines.append(f"- **Simboli s nižom točnošću suca na ljudskom rukopisu (`MathWriting valid`):** {weak_str}")

    # Top 20 failure reasons
    top_reasons = report.get("top_failure_reasons", [])
    if top_reasons:
        lines.extend(
            [
                "",
                "## Najčešći razlozi pada (top 20)",
                "",
                "| # | Dio | Razlog pada | Skupina i opis | Broj stavki | Primjeri |",
                "|---:|---|---|---|---:|---|",
            ]
        )
        for rank, entry in enumerate(top_reasons, start=1):
            ex_str = ", ".join(f"`{e}`" for e in entry["examples"][:3])
            lines.append(
                f"| {rank} | `{entry['part']}` | **{entry['reason']}** | {entry['description']} | "
                f"{entry['count']} | {ex_str} |"
            )

    # Full list of failing items by part and category/level
    lines.extend(
        [
            "",
            "## Popis stavki koje padaju (s razlogom)",
            "",
        ]
    )
    if "symbols" in parts:
        failing_syms = [r for r in parts["symbols"]["items"] if not r["passed"]]
        lines.append(f"### Simboli koji padaju ({len(failing_syms)}/{parts['symbols']['summary']['total']})")
        lines.append("")
        if not failing_syms:
            lines.append("Sve stavke prolaze.")
        else:
            for cat in parts["symbols"]["by_category"]:
                cat_fails = [r for r in failing_syms if r["category"] == cat]
                if not cat_fails:
                    continue
                lines.append(f"#### Kategorija `{cat}` ({len(cat_fails)} padova)")
                for r in cat_fails:
                    lines.append(
                        f"- `{r['id']}` (`{r['latex']}`, nosiva: `{r['carrier']}`): "
                        f"**{r['failure_reason']}** — {r['failure_detail']}"
                    )
                lines.append("")

    if "formulas" in parts:
        failing_forms = [r for r in parts["formulas"]["items"] if not r["passed"]]
        lines.append(f"### Formule koje padaju ({len(failing_forms)}/{parts['formulas']['summary']['total']})")
        lines.append("")
        if not failing_forms:
            lines.append("Sve stavke prolaze.")
        else:
            for lvl in sorted({r["level"] for r in failing_forms}):
                lvl_fails = [r for r in failing_forms if r["level"] == lvl]
                lines.append(f"#### Razina {lvl} ({len(lvl_fails)} padova)")
                for r in lvl_fails:
                    lines.append(
                        f"- `{r['id']}` (`{','.join(r['constructs'])}`: `{r['latex']}`): "
                        f"**{r['failure_reason']}** — {r['failure_detail']}"
                    )
                lines.append("")

    return "\n".join(lines).rstrip() + "\n"


# ---------------------------------------------------------------------------
# Main orchestrator
# ---------------------------------------------------------------------------


def run_benchmark(
    *,
    system: str,
    parts: Sequence[str] | str,
    out_dir: str | Path,
    seeds: Sequence[int] = (0, 1, 2, 3, 4),
    limit: int | None = None,
    device: str = "cpu",
    judge: Judge | None = None,
    judge_name: str = "texteller",
    judge_batch_size: int | None = 8,
    local_files_only: bool = False,
    bench_dir: str | Path | None = None,
    raster_config_path: str | Path | None = None,
    bank: SymbolBank | None = None,
    scrawler_sys: ScrawlerSystem | None = None,
    glyph_source: GlyphSource | None = None,
    local_text_judge: TextJudge | None = None,
    vlm_text_judge: TextJudge | None = None,
    use_judge_cache: bool = True,
    cache_dir: Path | None = None,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Run the coverage benchmark for ``system`` and write ``report.md`` and ``report.json``."""
    t_start = time.monotonic()
    sys_spec = parse_system_spec(system)
    part_list = parse_parts_spec(parts)
    seed_list = [int(s) for s in seeds]
    if not seed_list:
        raise ValueError("At least one seed must be provided")
    if limit is not None and limit < 1:
        raise ValueError(f"--limit must be >= 1, got {limit}")
    if sys_spec.kind == "scrawler":
        unsupported_parts = [p for p in part_list if p not in ("symbols", "formulas")]
        if unsupported_parts:
            raise ValueError(
                f"System 'scrawler:REF' only supports parts 'symbols' and 'formulas' "
                f"(got unsupported part(s): {', '.join(unsupported_parts)})"
            )

    bdir = Path(bench_dir) if bench_dir is not None else DEFAULT_BENCH_DIR
    raster_cfg = load_raster_config(raster_config_path)

    # Resolve symbol bank (with graceful fallback in dataset-free test environments)
    active_bank = bank
    if active_bank is None:
        try:
            active_bank = default_bank()
        except SymbolBankUnavailable:
            if sys_spec.kind == "style":
                active_bank = load_pack(sys_spec.arg or "")
            else:
                active_bank = build_fallback_test_bank()

    # Load model checkpoint, Scrawler formula writer, or Scrawler glyph source if requested
    model_sys: ModelSystem | None = None
    if sys_spec.kind == "model":
        assert sys_spec.arg is not None
        model_sys = ModelSystem(
            sys_spec.arg,
            device=device,
            temperature=0.7,
            top_p=0.95,
            max_len=1024,
            batch_size=32,
        )
        if not model_sys.available:
            raise FileNotFoundError(model_sys.unavailable_reason or f"Model unavailable: {sys_spec.arg}")

    active_scrawler: ScrawlerSystem | None = scrawler_sys
    if sys_spec.kind == "scrawler":
        if active_scrawler is None:
            assert sys_spec.arg is not None
            active_scrawler = ScrawlerSystem(sys_spec.arg, device=device)
        if not active_scrawler.available:
            raise FileNotFoundError(
                active_scrawler.unavailable_reason or f"Scrawler unavailable: {sys_spec.arg}"
            )

    needs_formula_judge = any(p in ("symbols", "formulas") for p in part_list)
    owns_judge = judge is None and needs_formula_judge
    active_judge: Judge
    if judge is not None:
        active_judge = judge
    elif needs_formula_judge:
        active_judge = build_judge(
            judge_name,
            batch_size=judge_batch_size,
            local_files_only=local_files_only,
        )
    else:
        active_judge = FakeJudge("x", name="none")

    active_glyph_source: GlyphSource | None = glyph_source
    owns_glyph_source = False
    if sys_spec.glyph_source == "scrawler":
        if active_glyph_source is None:
            from . import style_profile

            profile = None
            if sys_spec.kind == "style" and sys_spec.arg and sys_spec.scrawler_ref in (None, sys_spec.arg):
                profile = style_profile.load_profile(sys_spec.arg)
            if profile is not None and style_profile.glyph_reference_path(sys_spec.arg, profile) is None:
                # `render --style NAME` writes formulas in the generic hand here; a benchmark
                # of the Scrawler system has nothing to measure, so say so instead of
                # silently using another reference.
                if owns_judge and hasattr(active_judge, "close"):
                    active_judge.close()  # type: ignore[attr-defined]
                reason = (profile.get("glyph_reference") or {}).get("reason") or "no suitable line"
                raise FileNotFoundError(
                    f"style '{sys_spec.arg}' has no reference line for Scrawler glyphs ({reason})"
                )
            if profile is not None:
                # Same reference line and glyph cache as `render --style NAME`.
                active_glyph_source = style_profile.make_glyph_source(
                    sys_spec.arg,
                    profile,
                    device=device,
                    judge=active_judge if needs_formula_judge else None,
                    carrier_bank=active_bank,
                )
            else:
                active_glyph_source = ScrawlerGlyphSource(
                    sys_spec.scrawler_ref,
                    device=device,
                    judge=active_judge if needs_formula_judge else None,
                    carrier_bank=active_bank,
                )
            owns_glyph_source = True
        if not active_glyph_source.available:
            reason = getattr(active_glyph_source, "unavailable_reason", None)
            if owns_judge and hasattr(active_judge, "close"):
                active_judge.close()  # type: ignore[attr-defined]
            raise FileNotFoundError(
                reason or f"Scrawler glyph source unavailable: {sys_spec.scrawler_ref}"
            )

    # Load token frequencies, train index, and judge calibrations
    token_freqs = load_or_build_token_frequencies(cache_dir=cache_dir)
    train_seen = _load_train_seen_labels(cache_dir=cache_dir)
    human_cal = load_human_token_calibration(cache_dir=cache_dir)
    print_cal = load_print_calibration(cache_dir=cache_dir)

    parts_out: dict[str, Any] = {}
    try:
        for p in part_list:
            if p == "symbols":
                sym_items = load_symbols_tsv(bdir / "symbols.tsv", limit=limit)
                parts_out["symbols"] = _evaluate_symbol_items(
                    sym_items,
                    sys_spec=sys_spec,
                    seeds=seed_list,
                    judge=active_judge,
                    raster_cfg=raster_cfg,
                    bank=active_bank,
                    model_sys=model_sys,
                    scrawler_sys=active_scrawler,
                    glyph_source=active_glyph_source,
                    token_freqs=token_freqs,
                    print_cal=print_cal,
                    human_cal=human_cal,
                    use_judge_cache=use_judge_cache,
                    cache_dir=cache_dir,
                    log=log,
                )
            elif p == "formulas":
                f_items = load_formulas_tsv(bdir / "formulas.tsv", limit=limit)
                parts_out["formulas"] = _evaluate_formula_items(
                    f_items,
                    sys_spec=sys_spec,
                    seeds=seed_list,
                    judge=active_judge,
                    raster_cfg=raster_cfg,
                    bank=active_bank,
                    model_sys=model_sys,
                    scrawler_sys=active_scrawler,
                    glyph_source=active_glyph_source,
                    token_freqs=token_freqs,
                    train_seen_labels=train_seen,
                    print_cal=print_cal,
                    human_cal=human_cal,
                    use_judge_cache=use_judge_cache,
                    cache_dir=cache_dir,
                    log=log,
                )
            elif p in ("text", "text_hr"):
                hr_items = load_text_tsv(bdir / "text_hr.tsv", lang="hr", limit=limit)
                parts_out["text_hr"] = _evaluate_text_items(
                    hr_items,
                    sys_spec=sys_spec,
                    seeds=seed_list,
                    bank=active_bank,
                    glyph_source=active_glyph_source,
                    local_text_judge=local_text_judge,
                    vlm_text_judge=vlm_text_judge,
                )
                if p == "text":
                    en_items = load_text_tsv(bdir / "text_en.tsv", lang="en", limit=limit)
                    parts_out["text_en"] = _evaluate_text_items(
                        en_items,
                        sys_spec=sys_spec,
                        seeds=seed_list,
                        bank=active_bank,
                        glyph_source=active_glyph_source,
                        local_text_judge=local_text_judge,
                        vlm_text_judge=vlm_text_judge,
                    )
            elif p == "text_en":
                en_items = load_text_tsv(bdir / "text_en.tsv", lang="en", limit=limit)
                parts_out["text_en"] = _evaluate_text_items(
                    en_items,
                    sys_spec=sys_spec,
                    seeds=seed_list,
                    bank=active_bank,
                    glyph_source=active_glyph_source,
                    local_text_judge=local_text_judge,
                    vlm_text_judge=vlm_text_judge,
                )
            elif p == "documents":
                doc_dir = bdir / "documents"
                doc_paths = sorted(doc_dir.glob("*.md"))
                if limit is not None:
                    doc_paths = doc_paths[:limit]
                parts_out["documents"] = _evaluate_document_items(
                    doc_paths,
                    sys_spec=sys_spec,
                    seeds=seed_list,
                    bank=active_bank,
                    glyph_source=active_glyph_source,
                )
    finally:
        if owns_glyph_source and active_glyph_source is not None and hasattr(active_glyph_source, "close"):
            active_glyph_source.close()  # type: ignore[attr-defined]
        if owns_judge and hasattr(active_judge, "close"):
            active_judge.close()  # type: ignore[attr-defined]

    weak_human = [
        {"token": tok, **info}
        for tok, info in sorted(
            human_cal.items(),
            key=lambda kv: (float(kv[1].get("accuracy", 1.0)), -int(kv[1].get("total", 0))),
        )
        if int(info.get("total", 0)) >= 2 and float(info.get("accuracy", 1.0)) < 0.75
    ]

    elapsed = round(time.monotonic() - t_start, 3)
    glyph_source_stats = (
        active_glyph_source.summary_stats()
        if active_glyph_source is not None and hasattr(active_glyph_source, "summary_stats")
        else None
    )
    report: dict[str, Any] = {
        "config": {
            "system": sys_spec.label,
            "system_kind": sys_spec.kind,
            "system_arg": sys_spec.arg,
            "glyph_source": sys_spec.glyph_source,
            "scrawler_ref": sys_spec.scrawler_ref,
            "parts": part_list,
            "seeds": seed_list,
            "reliable_threshold": reliable_threshold(len(seed_list)),
            "possible_threshold": 1,
            "limit": limit,
            "device": device,
            "judge": active_judge.name,
            "raster": dict(raster_cfg),
            "weighted_by_mathwriting_train": bool(token_freqs),
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "elapsed_seconds": elapsed,
            **(
                {"scrawler_meta": dict(active_scrawler.scrawler_meta)}
                if active_scrawler is not None and active_scrawler.scrawler_meta
                else {}
            ),
            **(
                {"glyph_source_stats": glyph_source_stats}
                if glyph_source_stats
                else {}
            ),
        },
        "parts": parts_out,
        "judge_calibration": {
            "weak_human_tokens": weak_human,
            "print_calibration_items": len(load_print_calibration(cache_dir=cache_dir)),
        },
    }
    report["top_failure_reasons"] = collect_top_failure_reasons(report, limit=20)

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    json_path = out_path / "report.json"
    md_path = out_path / "report.md"
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    md_path.write_text(format_bench_report_markdown(report), encoding="utf-8")
    log(f"[{sys_spec.label}] wrote {md_path} and {json_path} ({elapsed:.1f}s)")
    return report
