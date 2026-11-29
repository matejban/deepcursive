"""Groups 2 and 3: legibility of formulas and of text lines taken from the rendered page.

Group 2 (formulas): every formula the layout put on a page, with at least
``min_tokens`` tokens after canonicalization, is cut out of the page by its
provenance tags (:mod:`deepcursive.inkprobe`), rasterized with the same
settings as ``scripts/eval_legibility.py`` (``eval/raster.json``), read by the
same judge (TexTeller), and compared with its source LaTeX (after user macros
were expanded by the parser) via :func:`deepcursive.eval.metrics.score_formula`
(canonicalization + token edit distance). Reported: micro token CER and
ExpRate over the document.

Group 3 (text): maximal runs of text words on one line (broken by inline
formulas) are cut out of the page, rasterized, read by a handwritten-text
reader, and compared with their source text (character CER after whitespace
and dash normalization). Errors on Croatian letters with diacritics
(``č ć đ š ž``) are counted separately.

An ``align``-like row (the layout sets it cell by cell) is judged as ONE
formula: the strokes of all its cells together against the row's source with
the alignment markers removed (``a &= b + c`` -> ``a = b + c``).

Known limits (by design): hard baselines are looked up by document name in ``eval/targets.yaml``; a document
under another name gets no hard threshold (status "info").

Nothing here knows which document is evaluated: inputs are page strokes plus
tags, outputs are aggregates over all formulas / runs, so renaming a document
or reordering its paragraphs cannot change the result except through the ink
itself.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np

from .. import inkprobe
from ..latexnorm import canonicalize
from ..model.latex_tokens import tokenize
from ..raster import rasterize

DIACRITIC_LETTERS = frozenset("čćđšžČĆĐŠŽ")
_FOLD = str.maketrans({"č": "c", "ć": "c", "đ": "d", "š": "s", "ž": "z",
                       "Č": "C", "Ć": "C", "Đ": "D", "Š": "S", "Ž": "Z"})

#: Text runs with fewer alphanumeric characters than this are not read (e.g. a lone ":").
MIN_RUN_ALNUM = 3
#: Formulas with fewer canonical tokens than this are not judged (decision: "barem 3 tokena").
MIN_FORMULA_TOKENS = 3


# --------------------------------------------------------------------------
# Readers (image -> string) over strokes
# --------------------------------------------------------------------------


class StrokeReader(Protocol):
    """Reads lists of strokes (one item = one formula or one text run) into strings."""

    name: str

    def read_strokes(self, items: Sequence[Sequence[np.ndarray]]) -> list[str]: ...


@dataclass
class JudgeStrokeReader:
    """Rasterize each item with ``raster_cfg`` and pass the images to an image judge."""

    judge: Any  # has .read(images) -> list[str]
    raster_cfg: dict[str, Any]
    name: str = ""

    def __post_init__(self) -> None:
        if not self.name:
            self.name = str(getattr(self.judge, "name", "judge"))

    def read_strokes(self, items: Sequence[Sequence[np.ndarray]]) -> list[str]:
        if not items:
            return []
        images = [rasterize(list(strokes), **self.raster_cfg) for strokes in items]
        preds = self.judge.read(images)
        if len(preds) != len(images):
            raise RuntimeError(f"reader {self.name!r} returned {len(preds)} answers for {len(images)} images")
        return [str(p) for p in preds]

    def close(self) -> None:
        close = getattr(self.judge, "close", None)
        if callable(close):
            close()


def fold_diacritics(text: str) -> str:
    return text.translate(_FOLD)


def _align(ref: str, hyp: str) -> list[tuple[int | None, int | None]]:
    """Levenshtein alignment as ``(ref_index, hyp_index)`` pairs (``None`` = gap)."""
    m, n = len(ref), len(hyp)
    d = np.zeros((m + 1, n + 1), dtype=np.int32)
    d[:, 0] = np.arange(m + 1)
    d[0, :] = np.arange(n + 1)
    for i in range(1, m + 1):
        ri = ref[i - 1]
        for j in range(1, n + 1):
            cost = 0 if ri == hyp[j - 1] else 1
            d[i, j] = min(d[i - 1, j - 1] + cost, d[i - 1, j] + 1, d[i, j - 1] + 1)
    pairs: list[tuple[int | None, int | None]] = []
    i, j = m, n
    while i > 0 or j > 0:
        if i > 0 and j > 0 and d[i, j] == d[i - 1, j - 1] + (0 if ref[i - 1] == hyp[j - 1] else 1):
            pairs.append((i - 1, j - 1))
            i, j = i - 1, j - 1
        elif i > 0 and d[i, j] == d[i - 1, j] + 1:
            pairs.append((i - 1, None))
            i -= 1
        else:
            pairs.append((None, j - 1))
            j -= 1
    pairs.reverse()
    return pairs


def merge_diacritics(base: str, accents: str) -> str:
    """Take ``base`` (line reader), but letters' diacritics from ``accents`` (diacritic reader).

    Where the two readings align on the same base letter (equal after folding
    diacritics, case kept from ``base``) and differ only by the diacritic, the
    letter from ``accents`` is used. Everything else comes from ``base``.
    """
    if not base or not accents:
        return base
    out = list(base)
    for bi, ai in _align(fold_diacritics(base).lower(), fold_diacritics(accents).lower()):
        if bi is None or ai is None:
            continue
        b, a = base[bi], accents[ai]
        if b == a or fold_diacritics(b).lower() != fold_diacritics(a).lower():
            continue
        if a in DIACRITIC_LETTERS or b in DIACRITIC_LETTERS:
            out[bi] = a.upper() if b.isupper() else a.lower()
    return "".join(out)


@dataclass
class DiacriticMergeReader:
    """Line reader for the text, a second reader for the letters with diacritics."""

    line_reader: StrokeReader
    accent_reader: StrokeReader
    name: str = ""

    def __post_init__(self) -> None:
        if not self.name:
            self.name = f"{self.line_reader.name}+{self.accent_reader.name}"

    def read_strokes(self, items: Sequence[Sequence[np.ndarray]]) -> list[str]:
        base = self.line_reader.read_strokes(items)
        accents = self.accent_reader.read_strokes(items)
        return [merge_diacritics(b, a) for b, a in zip(base, accents)]

    def close(self) -> None:
        for r in (self.line_reader, self.accent_reader):
            close = getattr(r, "close", None)
            if callable(close):
                close()


# --------------------------------------------------------------------------
# Text scoring
# --------------------------------------------------------------------------


def normalize_text(text: str) -> str:
    """Same normalization as :func:`deepcursive.eval.text_judges.normalize_for_cer`."""
    cleaned = (text or "").replace("–", "-").replace("—", "-").replace("−", "-")
    return " ".join(cleaned.strip().split())


@dataclass(frozen=True)
class TextScore:
    ref: str
    hyp: str
    ref_chars: int
    edits: int
    diacritics: int  # č ć đ š ž (any case) in the reference
    diacritic_errors: int  # of those, not read exactly

    @property
    def cer(self) -> float:
        return self.edits / self.ref_chars if self.ref_chars else float(self.edits > 0)


def score_text(reference: str, hypothesis: str) -> TextScore:
    ref = normalize_text(reference)
    hyp = normalize_text(hypothesis)
    pairs = _align(ref, hyp)
    edits = sum(1 for r, h in pairs if r is None or h is None or ref[r] != hyp[h])
    diac = sum(1 for ch in ref if ch in DIACRITIC_LETTERS)
    diac_err = sum(
        1 for r, h in pairs
        if r is not None and ref[r] in DIACRITIC_LETTERS and (h is None or hyp[h] != ref[r])
    )
    return TextScore(ref, hyp, len(ref), edits, diac, diac_err)


@dataclass(frozen=True)
class TextAggregate:
    count: int
    ref_chars: int
    edits: int
    cer: float | None
    mean_cer: float | None
    diacritics: int
    diacritic_errors: int
    diacritic_error_rate: float | None
    exact: int


def aggregate_text(scores: Sequence[TextScore]) -> TextAggregate:
    n = len(scores)
    chars = sum(s.ref_chars for s in scores)
    edits = sum(s.edits for s in scores)
    diac = sum(s.diacritics for s in scores)
    diac_err = sum(s.diacritic_errors for s in scores)
    return TextAggregate(
        count=n,
        ref_chars=chars,
        edits=edits,
        cer=(edits / chars) if chars else (None if n == 0 else 0.0),
        mean_cer=(sum(s.cer for s in scores) / n) if n else None,
        diacritics=diac,
        diacritic_errors=diac_err,
        diacritic_error_rate=(diac_err / diac) if diac else None,
        exact=sum(1 for s in scores if s.edits == 0),
    )


# --------------------------------------------------------------------------
# Extraction from rendered pages
# --------------------------------------------------------------------------


def _page_strokes(pages: Sequence[Any]) -> list[list[np.ndarray]]:
    return [list(getattr(p, "strokes", p)) for p in pages]


@dataclass(frozen=True)
class FormulaItem:
    page: int
    latex: str
    tokens: int
    raw: bool
    strokes: tuple[np.ndarray, ...]


def formula_token_count(latex: str) -> int:
    try:
        return len(tokenize(canonicalize(latex)))
    except Exception:  # noqa: BLE001 - an unparsable source still counts by raw tokens
        return len(tokenize(latex))


def extract_formulas(pages: Sequence[Any], probe: inkprobe.InkProbe) -> list[FormulaItem]:
    """All formulas present on the pages, with their page-space strokes (placement order)."""
    out: list[FormulaItem] = []
    for ink in inkprobe.page_items(_page_strokes(pages), probe):
        if ink.item.kind != "formula":
            continue
        out.append(FormulaItem(ink.page, ink.item.source, formula_token_count(ink.item.source),
                               ink.item.raw, ink.strokes))
    return out


@dataclass(frozen=True)
class TextItem:
    page: int
    text: str
    strokes: tuple[np.ndarray, ...]


def extract_text_runs(pages: Sequence[Any], probe: inkprobe.InkProbe,
                      *, min_alnum: int = MIN_RUN_ALNUM) -> list[TextItem]:
    out: list[TextItem] = []
    for page, text, strokes in inkprobe.text_runs(_page_strokes(pages), probe):
        if sum(ch.isalnum() for ch in text) < min_alnum:
            continue
        out.append(TextItem(page, text, tuple(strokes)))
    return out


# --------------------------------------------------------------------------
# Group results
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class FormulaSampleResult:
    page: int
    latex: str
    prediction: str
    ref_tokens: int
    edits: int
    cer: float
    exact: bool
    raw: bool


@dataclass(frozen=True)
class FormulaReadability:
    status: str  # "measured" | "skipped"
    judge: str = ""
    note: str = ""
    formulas_on_page: int = 0
    judged: int = 0
    too_short: int = 0
    raw: int = 0
    ref_tokens: int = 0
    edits: int = 0
    cer: float | None = None
    mean_cer: float | None = None
    exprate: float | None = None
    samples: tuple[FormulaSampleResult, ...] = field(default_factory=tuple)


def measure_formula_readability(
    pages: Sequence[Any],
    probe: inkprobe.InkProbe,
    reader: StrokeReader,
    *,
    min_tokens: int = MIN_FORMULA_TOKENS,
) -> FormulaReadability:
    from ..eval.metrics import aggregate_scores, score_formula

    items = extract_formulas(pages, probe)
    judged = [it for it in items if it.tokens >= min_tokens]
    preds = reader.read_strokes([list(it.strokes) for it in judged])
    scores = [score_formula(f"p{it.page + 1}", "doc", it.latex, pred) for it, pred in zip(judged, preds)]
    agg = aggregate_scores(scores)
    samples = tuple(
        FormulaSampleResult(it.page + 1, it.latex, pred, sc.ref_tokens, sc.edits, sc.cer, sc.exact, it.raw)
        for it, pred, sc in zip(judged, preds, scores)
    )
    return FormulaReadability(
        status="measured",
        judge=reader.name,
        formulas_on_page=len(items),
        judged=len(judged),
        too_short=len(items) - len(judged),
        raw=sum(1 for it in judged if it.raw),
        ref_tokens=agg.ref_tokens,
        edits=agg.edits,
        cer=agg.cer,
        mean_cer=agg.mean_cer,
        exprate=agg.exprate,
        samples=samples,
    )


@dataclass(frozen=True)
class TextSampleResult:
    page: int
    text: str
    prediction: str
    cer: float
    diacritics: int
    diacritic_errors: int


@dataclass(frozen=True)
class TextReadability:
    status: str  # "measured" | "skipped"
    reader: str = ""
    note: str = ""
    runs: int = 0
    ref_chars: int = 0
    edits: int = 0
    cer: float | None = None
    mean_cer: float | None = None
    diacritics: int = 0
    diacritic_errors: int = 0
    diacritic_error_rate: float | None = None
    samples: tuple[TextSampleResult, ...] = field(default_factory=tuple)


def measure_text_readability(
    pages: Sequence[Any],
    probe: inkprobe.InkProbe,
    reader: StrokeReader,
) -> TextReadability:
    items = extract_text_runs(pages, probe)
    preds = reader.read_strokes([list(it.strokes) for it in items])
    scores = [score_text(it.text, pred) for it, pred in zip(items, preds)]
    agg = aggregate_text(scores)
    samples = tuple(
        TextSampleResult(it.page + 1, it.text, pred, sc.cer, sc.diacritics, sc.diacritic_errors)
        for it, pred, sc in zip(items, preds, scores)
    )
    return TextReadability(
        status="measured",
        reader=reader.name,
        runs=agg.count,
        ref_chars=agg.ref_chars,
        edits=agg.edits,
        cer=agg.cer,
        mean_cer=agg.mean_cer,
        diacritics=agg.diacritics,
        diacritic_errors=agg.diacritic_errors,
        diacritic_error_rate=agg.diacritic_error_rate,
        samples=samples,
    )


# --------------------------------------------------------------------------
# Building the real judges (optional dependencies)
# --------------------------------------------------------------------------


def build_formula_reader(name: str, *, warn: Callable[[str], None] | None = None) -> tuple[StrokeReader | None, str]:
    """Return ``(reader, reason)``; ``reader`` is ``None`` (with a reason) when unavailable."""
    from ..eval.judges import eval_env_available, default_eval_python
    from ..eval.runner import build_judge, load_raster_config

    key = name.strip().lower()
    if key in ("none", "off", ""):
        return None, "isključeno (--formula-judge none)"
    raster = load_raster_config()
    if key == "texteller":
        if not eval_env_available():
            return None, (
                f"sudac formula (TexTeller) nije instaliran: nema {default_eval_python()} "
                "(postavi DEEPCURSIVE_EVAL_PYTHON ili instaliraj .venv-eval, vidi requirements-eval.txt)"
            )
        return JudgeStrokeReader(build_judge("texteller"), raster, name="texteller"), ""
    if key == "fake":
        return JudgeStrokeReader(build_judge("fake"), raster, name="fake"), ""
    raise ValueError(f"unknown formula judge {name!r} (expected texteller, fake or none)")


def build_text_reader(name: str) -> tuple[StrokeReader | None, str]:
    """Readers for Group 3: ``vision``, ``qwen``, ``vision+qwen`` (Vision lines, Qwen diacritics), ``none``."""
    from ..eval import text_judges as tj

    key = name.strip().lower()
    if key in ("none", "off", ""):
        return None, "isključeno (--text-reader none)"
    parts = key.split("+")
    readers: list[StrokeReader] = []
    for part in parts:
        if part in ("vision", "apple-vision"):
            if not tj.apple_vision_available():
                return None, ("čitač teksta Apple Vision nije dostupan (treba macOS i "
                              "pyobjc-framework-Vision ili $DEEPCURSIVE_DATA/ext/venv-reader)")
            readers.append(JudgeStrokeReader(tj.AppleVisionTextJudge(languages=("cs-CZ",)),
                                             dict(tj.VISION_RASTER_CFG), name="vision-cs"))
        elif part in ("qwen", "qwen3vl"):
            if not tj.qwen_vl_available():
                return None, ("čitač teksta Qwen3-VL-2B nije dostupan (treba "
                              "$DEEPCURSIVE_DATA/ext/venv-reader i lokalne težine)")
            readers.append(JudgeStrokeReader(tj.QwenVLTextJudge(device="cpu", local_files_only=True),
                                             dict(tj.QWEN_RASTER_CFG), name="qwen3vl"))
        else:
            raise ValueError(f"unknown text reader {name!r} (expected vision, qwen, vision+qwen or none)")
    if len(readers) == 1:
        return readers[0], ""
    if len(readers) == 2:
        return DiacriticMergeReader(readers[0], readers[1]), ""
    raise ValueError(f"text reader {name!r}: at most two readers can be combined")
