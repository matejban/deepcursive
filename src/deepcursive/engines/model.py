"""Neural formula engine: autoregressive LaTeX -> ink model with judge verification.

Each formula is sampled in a single batch of ``samples`` (default 4) candidates
using :func:`deepcursive.model.train.sample_formulas`. Unfinished candidates
(lacking EOS) are discarded. When verification is enabled (default ``"on"``),
a persistent formula-recognition judge (TexTeller in ``.venv-eval``) reads the
rasterized candidates using the exact evaluation raster configuration, and only
a candidate whose canonicalized prediction matches the source LaTeX within
``cer_threshold`` (default ``0.0``, exact match) is accepted.

Tie-breaking when multiple candidates pass: the candidate with the lowest CER
is selected, breaking ties by first candidate index. Because all candidates in
a batch are drawn i.i.d. from the same nucleus-sampled distribution
(``temperature=0.7, top_p=0.95``), taking the first passing candidate reuses
:func:`sample_formulas` untouched, avoids an extra teacher-forcing pass, and
avoids the length bias of raw sequence log-probabilities.

Any formula that is out of vocabulary, exceeds ``max_latex_len``, fails
verification across all candidates, or cannot be verified because the judge is
unavailable raises :class:`UnsupportedFormula` so the layout falls back to
:class:`MathtextEngine` and never places an erroneous formula on the page.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Mapping, Sequence
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

from ..bench import rewrite_for_model
from ..eval.judges import Judge, JudgeError, TexTellerJudge, eval_env_available
from ..eval.metrics import score_formula
from ..eval.runner import DEFAULT_RASTER_CONFIG, load_raster_config
from ..eval.systems import _TrackingCodec
from ..ink import FormulaInk, Stroke
from ..model.inkcode import InkCodec, stroke_scale
from ..model.latex_tokens import LatexVocab, tokenize
from ..paths import data_dir
from ..raster import rasterize
from .base import UnsupportedFormula
from .mathtext import MARKERS, layout_formula

ENV_CHECKPOINT = "DEEPCURSIVE_FORMULA_CHECKPOINT"
DEFAULT_CHECKPOINT_REL = Path("runs") / "full-v2-s" / "last.pt"
DEFAULT_CACHE_REL = Path("cache") / "formula-model"

# Canonical fallback reason keys reported in verbose summaries and tests.
REASON_OUT_OF_VOCAB = "out_of_vocab"
REASON_TOO_LONG = "too_long"
REASON_NO_CANDIDATE_PASSED = "no_candidate_passed"
REASON_JUDGE_UNAVAILABLE = "judge_unavailable"

_CACHE_VERSION = 1
_GEOM_VERSION = 2


def resolve_checkpoint_path(checkpoint: str | Path | None = None) -> Path:
    """Resolve the model checkpoint path from argument, env var, or data dir."""
    if checkpoint is not None:
        return Path(checkpoint).expanduser()
    env = os.environ.get(ENV_CHECKPOINT, "").strip()
    if env:
        return Path(env).expanduser()
    return data_dir() / DEFAULT_CHECKPOINT_REL


def _file_fingerprint(path: Path) -> str:
    """Short SHA-256 content digest of a checkpoint file."""
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()[:16]


def _default_cache_dir() -> Path | None:
    """Return ``$DEEPCURSIVE_DATA/cache/formula-model`` iff ``$DEEPCURSIVE_DATA`` exists."""
    root = data_dir()
    if not root.is_dir():
        return None
    return root / DEFAULT_CACHE_REL


def _safe_load_raster_config() -> dict[str, Any]:
    try:
        return load_raster_config()
    except OSError:
        return dict(DEFAULT_RASTER_CONFIG)


def _reference_geometry(
    latex: str,
) -> tuple[tuple[float, float, float, float], float | None] | None:
    """Visible glyph + rule ink bbox and median symbol size from mathtext layout (em, y down).

    Uses ``inline=False`` because the formula model was trained on MathWriting
    formulas where big operators and fractions follow display-style layout.
    """
    try:
        layout = layout_formula(latex, inline=False)
    except UnsupportedFormula:
        return None
    boxes: list[tuple[float, float, float, float]] = []
    sym_sizes: list[float] = []
    for glyph in layout.glyphs:
        if glyph.codepoint in MARKERS:
            continue
        box = glyph.box()
        if box is not None:
            boxes.append(box)
            sz = max(box[2] - box[0], box[3] - box[1])
            if sz >= 0.25:
                sym_sizes.append(sz)
    boxes.extend(layout.rules)
    if not boxes:
        return None
    bbox = (
        min(b[0] for b in boxes),
        min(b[1] for b in boxes),
        max(b[2] for b in boxes),
        max(b[3] for b in boxes),
    )
    med_sym = float(np.median(sym_sizes)) if sym_sizes else None
    return bbox, med_sym


def place_model_ink(strokes: Sequence[Stroke], latex: str) -> FormulaInk:
    """Scale and baseline-align model-unit strokes into em-unit :class:`FormulaInk`.

    Uses the visible ink bounding box of mathtext's layout of ``latex`` as the
    primary height and baseline-proportion reference, clamped softly against
    the ratio of mathtext's median glyph size to the model's filtered median
    stroke size (:func:`stroke_scale`). This prevents tall descenders from
    shrinking inline formulas and prevents compact handwritten fractions from
    blowing up surrounding letters, while keeping single-line symbols,
    subscripts, superscripts, and fractions on the baseline (``y = 0``).

    Flat formulas (reference height < 0.30 em or model aspect < 0.05) scale by
    width instead of height and center vertically on the reference midpoint.
    If mathtext cannot lay out ``latex``, falls back to scaling by
    ``stroke_scale`` centered on the math axis.
    """
    clean = [np.asarray(s, dtype=np.float32) for s in strokes if len(s) > 0]
    if not clean:
        return FormulaInk(strokes=[], width=0.0, height=0.0, depth=0.0)

    pts = np.concatenate(clean, axis=0)
    m_xmin, m_ymin = float(pts[:, 0].min()), float(pts[:, 1].min())
    m_xmax, m_ymax = float(pts[:, 0].max()), float(pts[:, 1].max())
    m_w = max(0.0, m_xmax - m_xmin)
    m_h = max(0.0, m_ymax - m_ymin)
    model_sym = stroke_scale(clean)

    ref_geom = _reference_geometry(latex)
    if ref_geom is not None:
        (r_xmin, r_ymin, r_xmax, r_ymax), ref_sym = ref_geom
        r_w = max(0.0, r_xmax - r_xmin)
        r_h = max(0.0, r_ymax - r_ymin)
        is_flat = r_h < 0.30 or m_h <= 1e-4 or (m_w > 1e-4 and m_h < 0.05 * m_w)
        if is_flat:
            if r_w > 1e-4 and m_w > 1e-4:
                scale = r_w / m_w
            else:
                scale = 0.65 / model_sym if model_sym > 1e-4 else 0.65
            y_off = 0.5 * (r_ymin + r_ymax) - scale * 0.5 * (m_ymin + m_ymax)
        else:
            scale = r_h / m_h
            if len(clean) >= 3 and ref_sym is not None and ref_sym > 0.20 and model_sym > 1e-4:
                scale_sym = ref_sym / model_sym
                scale = max(0.80 * scale_sym, min(1.20 * scale_sym, scale))
            if r_ymin <= 0.0 <= r_ymax:
                frac_above = -r_ymin / r_h
                y_off = -scale * (m_ymin + frac_above * m_h)
            else:
                y_off = 0.5 * (r_ymin + r_ymax) - scale * 0.5 * (m_ymin + m_ymax)
    else:
        scale = 0.65 / model_sym if model_sym > 1e-4 else 0.65
        # Center on typical math axis (-0.32 em above baseline).
        y_off = -0.32 - scale * 0.5 * (m_ymin + m_ymax)

    x_off = -scale * m_xmin
    k = np.float32(scale)
    shift = np.array([x_off, y_off], dtype=np.float32)
    placed = [(s * k + shift).astype(np.float32) for s in clean]

    p_pts = np.concatenate(placed, axis=0)
    width = max(0.0, float(p_pts[:, 0].max()))
    height = max(0.0, float(-p_pts[:, 1].min()))
    depth = max(0.0, float(p_pts[:, 1].max()))
    return FormulaInk(strokes=placed, width=width, height=height, depth=depth)


class ModelEngine:
    """``FormulaEngine`` backed by a trained LaTeX -> ink transformer and judge."""

    name = "model"

    def __init__(
        self,
        checkpoint: str | Path | None = None,
        *,
        samples: int = 4,
        verify: str = "on",
        cer_threshold: float = 0.0,
        temperature: float = 0.7,
        top_p: float = 0.95,
        max_ink_len: int = 1024,
        device: str = "auto",
        judge: Judge | None = None,
        judge_factory: Callable[[], Judge] | None = None,
        cache_dir: str | Path | None = None,
        use_cache: bool = True,
        raster_config: Mapping[str, Any] | None = None,
        warn: Callable[[str], None] | None = None,
        # Optional pre-loaded components (used in unit tests without weights).
        model: Any | None = None,
        codec: InkCodec | None = None,
        vocab: LatexVocab | None = None,
        checkpoint_id: str | None = None,
    ) -> None:
        if samples < 1:
            raise ValueError(f"samples must be >= 1, got {samples}")
        if verify not in ("on", "off"):
            raise ValueError(f"verify must be 'on' or 'off', got {verify!r}")
        if cer_threshold < 0.0:
            raise ValueError(f"cer_threshold must be >= 0.0, got {cer_threshold}")

        self.samples = int(samples)
        self.verify = verify
        self.cer_threshold = float(cer_threshold)
        self.temperature = float(temperature)
        self.top_p = float(top_p)
        self.max_ink_len = int(max_ink_len)
        self.warn = warn or (lambda msg: print(f"warning: {msg}", file=sys.stderr))
        self.raster_config = dict(raster_config) if raster_config is not None else _safe_load_raster_config()

        if model is not None and codec is not None and vocab is not None:
            self.checkpoint_path: Path | None = Path(checkpoint) if checkpoint is not None else None
            self.model = model
            self.codec = codec
            self.vocab = vocab
            self.device_name = str(device)
            self.checkpoint_fingerprint = checkpoint_id or "in-memory"
        else:
            from ..model.train import load_checkpoint_model, pick_device

            ckpt_path = resolve_checkpoint_path(checkpoint)
            if not ckpt_path.is_file():
                raise FileNotFoundError(f"formula model checkpoint not found: {ckpt_path}")
            torch_device = pick_device(device)
            loaded_model, loaded_codec, loaded_vocab, _ = load_checkpoint_model(ckpt_path, device=torch_device)
            self.checkpoint_path = ckpt_path
            self.model = loaded_model
            self.codec = loaded_codec
            self.vocab = loaded_vocab
            self.device_name = torch_device.type
            self.checkpoint_fingerprint = checkpoint_id or _file_fingerprint(ckpt_path)

        self._judge: Judge | None = judge
        self._owns_judge: bool = False
        self._judge_factory = judge_factory
        self._judge_unavailable: bool = False
        self._judge_warned: bool = False

        if not use_cache:
            self.cache_dir: Path | None = None
        elif cache_dir is not None:
            self.cache_dir = Path(cache_dir)
        else:
            self.cache_dir = _default_cache_dir()

        # Per-engine accounting and timing statistics.
        self.model_count: int = 0
        self.cache_hits: int = 0
        self.fallback_reasons: Counter[str] = Counter()
        self.sample_seconds: float = 0.0
        self.judge_seconds: float = 0.0
        self.sampled_formulas: int = 0

    def stats_summary(self) -> dict[str, Any]:
        """Return formula counts and fallback reasons for verbose reporting."""
        return {
            "model": self.model_count,
            "mathtext": sum(self.fallback_reasons.values()),
            "cache_hits": self.cache_hits,
            "reasons": dict(self.fallback_reasons),
            "sample_seconds": round(self.sample_seconds, 4),
            "judge_seconds": round(self.judge_seconds, 4),
            "sampled_formulas": self.sampled_formulas,
        }

    def close(self) -> None:
        """Close the persistent judge worker if owned by this engine."""
        if self._owns_judge and self._judge is not None and hasattr(self._judge, "close"):
            try:
                self._judge.close()  # type: ignore[attr-defined]
            finally:
                self._judge = None
                self._owns_judge = False

    def __enter__(self) -> ModelEngine:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    # -- LaTeX preparation & caching ---------------------------------------

    def _prepare_latex(self, latex: str) -> tuple[str | None, str | None]:
        """Return ``(model_latex, failure_reason)`` for ``latex``."""
        rewritten = rewrite_for_model(latex)
        rew_toks = tokenize(rewritten)
        if rew_toks and not self.vocab.unknown_tokens(rewritten):
            chosen = rewritten
        else:
            raw_toks = tokenize(latex)
            if raw_toks and not self.vocab.unknown_tokens(latex):
                chosen = latex
            else:
                return None, REASON_OUT_OF_VOCAB

        encoded = self.vocab.encode(chosen)
        max_latex_len = int(self.model.config.max_latex_len)
        if len(encoded) > max_latex_len:
            return None, REASON_TOO_LONG
        return chosen, None

    def _cache_path(self, latex: str, model_latex: str, formula_seed: int) -> Path | None:
        if self.cache_dir is None:
            return None
        payload = {
            "v": _CACHE_VERSION,
            "geom_v": _GEOM_VERSION,
            "checkpoint": self.checkpoint_fingerprint,
            "latex": latex,
            "model_latex": model_latex,
            "seed": formula_seed,
            "samples": self.samples,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "max_ink_len": self.max_ink_len,
            "verify": self.verify,
            "cer_threshold": self.cer_threshold,
            "device": self.device_name,
        }
        digest = hashlib.sha256(
            json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        return self.cache_dir / f"{digest[:32]}.json"

    def _read_cache(self, path: Path | None) -> dict[str, Any] | None:
        if path is None or not path.is_file():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        if not isinstance(data, dict) or data.get("status") not in ("ok", "fallback"):
            return None
        return data

    def _write_cache(self, path: Path | None, payload: dict[str, Any]) -> None:
        if path is None:
            return
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
            tmp.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
            os.replace(tmp, path)
        except OSError:
            pass

    # -- Judge lifecycle ---------------------------------------------------

    def _mark_judge_unavailable(self, detail: str) -> None:
        self._judge_unavailable = True
        if self._owns_judge and self._judge is not None and hasattr(self._judge, "close"):
            try:
                self._judge.close()  # type: ignore[attr-defined]
            except Exception:  # noqa: BLE001
                pass
            self._judge = None
            self._owns_judge = False
        if not self._judge_warned:
            self._judge_warned = True
            self.warn(
                f"formula judge is unavailable ({detail}); falling back to 'mathtext' "
                "(use --verify off to skip verification)"
            )

    def _get_judge(self) -> Judge | None:
        if self._judge_unavailable:
            return None
        if self._judge is not None:
            return self._judge
        if self._judge_factory is not None:
            try:
                self._judge = self._judge_factory()
                self._owns_judge = True
                return self._judge
            except Exception as exc:  # noqa: BLE001
                self._mark_judge_unavailable(str(exc) or type(exc).__name__)
                return None
        if not eval_env_available():
            self._mark_judge_unavailable("eval environment .venv-eval not found")
            return None
        self._judge = TexTellerJudge(device="cpu")
        self._owns_judge = True
        return self._judge

    # -- Sampling & verification -------------------------------------------

    def _sample_batch(self, model_latex: str, formula_seed: int) -> list[tuple[list[np.ndarray], bool]]:
        from ..model.train import sample_formulas

        tracker = _TrackingCodec(self.codec)
        t0 = time.monotonic()
        inks = sample_formulas(
            self.model,
            tracker,  # type: ignore[arg-type]
            self.vocab,
            [model_latex] * self.samples,
            seed=formula_seed,
            temperature=self.temperature,
            top_p=self.top_p,
            max_len=self.max_ink_len,
        )
        self.sample_seconds += time.monotonic() - t0
        self.sampled_formulas += 1
        return list(zip(inks, tracker.finished))

    def _record_fallback(self, reason: str, detail: str | None = None) -> None:
        self.fallback_reasons[reason] += 1
        raise UnsupportedFormula(detail or reason)

    def render(self, latex: str, rng: np.random.Generator) -> FormulaInk:
        """Render ``latex`` with the neural model or raise :class:`UnsupportedFormula`."""
        # Always advance rng by one integer so cached and uncached runs keep
        # identical RNG state for the rest of the document.
        formula_seed = int(rng.integers(0, 2**31 - 1))

        model_latex, prep_err = self._prepare_latex(latex)
        if prep_err is not None or model_latex is None:
            self._record_fallback(prep_err or REASON_OUT_OF_VOCAB)

        cache_path = self._cache_path(latex, model_latex, formula_seed)
        cached = self._read_cache(cache_path)
        if cached is not None:
            self.cache_hits += 1
            if cached["status"] == "ok":
                strokes = [np.asarray(s, dtype=np.float32) for s in cached["strokes"]]
                self.model_count += 1
                return FormulaInk(
                    strokes=strokes,
                    width=float(cached["width"]),
                    height=float(cached["height"]),
                    depth=float(cached["depth"]),
                )
            reason = str(cached.get("reason") or REASON_NO_CANDIDATE_PASSED)
            self._record_fallback(reason)

        judge: Judge | None = None
        if self.verify == "on":
            judge = self._get_judge()
            if judge is None:
                # Never cache judge_unavailable: the judge may become available later.
                self._record_fallback(REASON_JUDGE_UNAVAILABLE)

        candidates = self._sample_batch(model_latex, formula_seed)
        finished = [
            (idx, strokes)
            for idx, (strokes, is_done) in enumerate(candidates)
            if is_done and any(len(s) > 0 for s in strokes)
        ]

        if not finished:
            self._write_cache(cache_path, {"status": "fallback", "reason": REASON_NO_CANDIDATE_PASSED})
            self._record_fallback(REASON_NO_CANDIDATE_PASSED, "no candidate finished with EOS")

        selected_strokes: list[np.ndarray] | None = None
        if self.verify == "off":
            selected_strokes = finished[0][1]
        else:
            assert judge is not None
            chunk_size = int(getattr(judge, "batch_size", 0) or len(finished))
            chunk_size = max(1, min(chunk_size, len(finished)))
            passing: list[tuple[float, int, list[np.ndarray]]] = []
            for start in range(0, len(finished), chunk_size):
                chunk = finished[start : start + chunk_size]
                images = [rasterize(strokes, **self.raster_config) for _, strokes in chunk]
                t0 = time.monotonic()
                try:
                    predictions = judge.read(images)
                except (JudgeError, Exception) as exc:  # noqa: BLE001
                    self._mark_judge_unavailable(str(exc).splitlines()[0] if str(exc) else type(exc).__name__)
                    self._record_fallback(REASON_JUDGE_UNAVAILABLE)
                self.judge_seconds += time.monotonic() - t0
                for (cand_idx, strokes), pred in zip(chunk, predictions):
                    sc = score_formula("", "", latex, pred)
                    if sc.cer <= self.cer_threshold + 1e-12:
                        passing.append((sc.cer, cand_idx, strokes))
                # At CER threshold 0.0, tie-breaking picks the first passing candidate,
                # so later judge batches cannot improve on an already-accepted match.
                if passing and self.cer_threshold <= 0.0:
                    break
            if not passing:
                self._write_cache(cache_path, {"status": "fallback", "reason": REASON_NO_CANDIDATE_PASSED})
                self._record_fallback(REASON_NO_CANDIDATE_PASSED, "no candidate passed judge verification")
            passing.sort(key=lambda item: (item[0], item[1]))
            selected_strokes = passing[0][2]

        ink = place_model_ink(selected_strokes, latex)
        self._write_cache(
            cache_path,
            {
                "status": "ok",
                "strokes": [s.tolist() for s in ink.strokes],
                "width": ink.width,
                "height": ink.height,
                "depth": ink.depth,
            },
        )
        self.model_count += 1
        return ink
