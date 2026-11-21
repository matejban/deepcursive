"""Text-line generation backends and the public ``write_line`` API.

- :class:`TextBackend` defines the minimal backend interface.
- :class:`FakeTextBackend` is a deterministic, dependency-free backend used in
  unit tests (no PyTorch or Scrawler weights required).
- :class:`ScrawlerBackend` wraps ``Levos06/Scrawler-open`` (``bilingual`` model)
  with lazy imports so the core package stays lightweight and passes tests with
  ``DEEPCURSIVE_DATA=/nonexistent``.
"""

from __future__ import annotations

import os
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol, runtime_checkable

import numpy as np

from ..ink import Stroke
from ..paths import data_dir
from .diacritics import apply_diacritic_overlay, ascii_fold_text, fold_croatian
from .strokes import TextLine, deltas_to_strokes, strokes_to_deltas
from .style_store import TextStyle, load_text_style


@dataclass
class RawGeneration:
    """Low-level output returned by a :class:`TextBackend`."""

    deltas: np.ndarray  # (N, 3) float32 (dx, dy, pen_up)
    rendered_text: str
    durations: list[int]
    cer: float | None = None
    cos: float | None = None
    attempt_cers: list[float] = field(default_factory=list)
    attempt_cos: list[float] = field(default_factory=list)


@dataclass
class WriteResult:
    """Full output of :func:`write_line` when ``return_result=True``."""

    strokes: list[Stroke]
    deltas: np.ndarray
    text: str
    rendered_text: str
    durations: list[int]
    cer: float | None = None
    cos: float | None = None
    attempt_cers: list[float] = field(default_factory=list)
    attempt_cos: list[float] = field(default_factory=list)
    diacritics_applied: int = 0


@runtime_checkable
class TextBackend(Protocol):
    """Minimal interface for a cursive text-line generation backend."""

    @property
    def known_chars(self) -> set[str]: ...

    def generate(
        self,
        text: str,
        ref_deltas: np.ndarray,
        ref_text: str = "",
        *,
        attempts: int = 4,
        seed: int = 0,
    ) -> RawGeneration: ...


def edit_distance_rate(target: str, hypothesis: str) -> float:
    """Character Error Rate (Levenshtein distance divided by ``max(1, len(target))``)."""
    if not target and not hypothesis:
        return 0.0
    row = list(range(len(hypothesis) + 1))
    for i, a in enumerate(target, 1):
        prev, row[0] = row[0], i
        for j, b in enumerate(hypothesis, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (a != b))
    return row[len(hypothesis)] / max(1, len(target))


class FakeTextBackend:
    """Deterministic lightweight backend for tests (no PyTorch or weights).

    Synthesizes smooth sinusoidal cursive loops whose horizontal span and point
    count scale cleanly with text length and ``durations`` (default 10 pts/char).
    """

    def __init__(
        self,
        known_chars: set[str] | None = None,
        pts_per_char: int = 10,
    ) -> None:
        if known_chars is None:
            ascii_chars = set(
                "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
                "0123456789 .,;:!?()-'\"/"
            )
            self._known = ascii_chars
        else:
            self._known = set(known_chars)
        self._pts_per_char = max(3, int(pts_per_char))

    @property
    def known_chars(self) -> set[str]:
        return self._known

    def generate(
        self,
        text: str,
        ref_deltas: np.ndarray,
        ref_text: str = "",
        *,
        attempts: int = 4,
        seed: int = 0,
    ) -> RawGeneration:
        clean = "".join(c for c in text if c in self._known)
        if not clean:
            raise ValueError("no known characters in text")
        rng = np.random.default_rng(seed)
        durations = [self._pts_per_char for _ in clean]
        strokes: list[Stroke] = []
        cursor_x = 0.0
        for idx, ch in enumerate(clean):
            n = durations[idx]
            if ch == " ":
                # Represent space as a tiny lifted step to keep duration alignment exact.
                xs = np.linspace(cursor_x, cursor_x + 0.35, n, dtype=np.float32)
                ys = np.full(n, 0.55, dtype=np.float32)
                cursor_x += 0.40
                strokes.append(np.stack([xs, ys], axis=1))
                continue
            t = np.linspace(0.0, 2.0 * np.pi, n, dtype=np.float32)
            phase = float(rng.uniform(-0.15, 0.15))
            amp_y = 0.36 if ch.isupper() or ch in "bdfhklt" else 0.22
            y_center = 0.38 if ch.isupper() or ch in "bdfhklt" else 0.52
            w = 0.42
            xs = cursor_x + np.linspace(0.0, w, n, dtype=np.float32) + 0.04 * np.sin(t + phase)
            ys = y_center + amp_y * np.cos(t + phase)
            strokes.append(np.stack([xs, ys], axis=1))
            cursor_x += w + 0.06

        # Build exact deltas preserving exact durations per char.
        pts_all = np.concatenate(strokes, axis=0)
        pen_all = np.zeros(len(pts_all), dtype=np.float32)
        pos = 0
        for s in strokes:
            pos += len(s)
            pen_all[pos - 1] = 1.0
        deltas = np.zeros((len(pts_all), 3), dtype=np.float32)
        deltas[1:, :2] = np.diff(pts_all, axis=0)
        deltas[:, 2] = pen_all
        cers = [0.0 for _ in range(max(1, attempts))]
        coss = [0.85 for _ in range(max(1, attempts))]
        return RawGeneration(
            deltas=deltas,
            rendered_text=clean,
            durations=durations,
            cer=0.0,
            cos=0.85,
            attempt_cers=cers,
            attempt_cos=coss,
        )


def default_scrawler_dir() -> Path:
    env = os.environ.get("SCRAWLER_DIR")
    if env:
        return Path(env).expanduser()
    return data_dir() / "ext" / "Scrawler-open"


class ScrawlerBackend:
    """Wrapper around ``Levos06/Scrawler-open`` ``SiteModel('bilingual')``.

    Defaults strictly to ``device='cpu'`` unless overridden explicitly, and
    supports loading a fine-tuned ``SiteDenoiser`` (and optional expanded
    vocabulary / ``Planner``) checkpoint produced by ``scripts/finetune_text.py``.
    """

    def __init__(
        self,
        *,
        scrawler_dir: Path | str | None = None,
        kind: str = "bilingual",
        device: str = "cpu",
        checkpoint: Path | str | None = None,
    ) -> None:
        self.scrawler_dir = Path(scrawler_dir) if scrawler_dir is not None else default_scrawler_dir()
        if not self.scrawler_dir.is_dir():
            raise RuntimeError(
                f"Scrawler-open directory not found at {self.scrawler_dir}; "
                "clone Levos06/Scrawler-open into data/ext/Scrawler-open and run download_weights.py --bilingual"
            )
        os.environ["SCRAWLER_DEVICE"] = device
        s_dir = str(self.scrawler_dir)
        if s_dir not in sys.path:
            sys.path.insert(0, s_dir)

        import torch
        from scrawler.site_model import SiteDenoiser, SiteModel
        from scrawler.text_model import Planner

        self._torch = torch
        self.device = device
        self.model = SiteModel(kind)
        self._ref_cache: dict[tuple[int, str], dict] = {}

        if checkpoint is not None:
            self.load_finetuned(checkpoint)

        self._SiteDenoiser = SiteDenoiser
        self._Planner = Planner

    def load_finetuned(self, checkpoint: Path | str) -> None:
        """Load fine-tuned weights (including optional expanded vocab & planner)."""
        import torch
        from scrawler.site_model import SiteDenoiser
        from scrawler.text_model import Planner

        ckpt = torch.load(str(checkpoint), map_location=self.device, weights_only=True)
        new_itos = ckpt.get("itos")
        if new_itos is not None and list(new_itos) != list(self.model.itos):
            self.model.itos = list(new_itos)
            self.model.stoi = {s: i for i, s in enumerate(self.model.itos)}
            self.model.null_token = len(self.model.itos)
            self.model.net = SiteDenoiser(len(self.model.itos)).to(self.device)
        weights = ckpt.get("e") or ckpt.get("model") or ckpt
        unused = ("enc.proj.", "enc.cls.")
        self.model.net.load_state_dict(
            {k: v.float() for k, v in weights.items() if not k.startswith(unused)}
        )
        self.model.net.eval()

        if "planner" in ckpt and ckpt["planner"] is not None:
            p_vocab = ckpt.get("planner_vocab_size", len(self.model.itos))
            self.model.planner = Planner(p_vocab).to(self.device)
            self.model.planner.load_state_dict({k: v.float() for k, v in ckpt["planner"].items()})
            self.model.planner.eval()
        self._ref_cache.clear()

    @property
    def known_chars(self) -> set[str]:
        return set(self.model.stoi.keys())

    def reference(self, ref_deltas: np.ndarray, ref_text: str = "") -> dict:
        key = (hash(ref_deltas.tobytes()), ref_text)
        if key not in self._ref_cache:
            used_text = ref_text if ref_text else self.model.read(ref_deltas)
            # Fold any unseen Croatian chars in ref_text so spread reflects actual character count.
            folded_ref = ascii_fold_text(used_text)
            self._ref_cache[key] = self.model.reference(ref_deltas.astype(np.float32), folded_ref)
        return self._ref_cache[key]

    def read(self, deltas: np.ndarray) -> str:
        """Recognize text from a ``(N, 3)`` line using Scrawler's CTC recognizer."""
        return str(self.model.read(np.asarray(deltas, dtype=np.float32)))

    def cer(self, deltas: np.ndarray, target_text: str, *, fold_hr: bool = True) -> tuple[float, str]:
        """Compute CTC Character Error Rate of ``deltas`` against ``target_text``."""
        hyp = self.read(deltas)
        tgt = ascii_fold_text(target_text) if fold_hr else target_text
        return edit_distance_rate(tgt, hyp), hyp

    def style_similarity(self, deltas_a: np.ndarray, deltas_b: np.ndarray) -> float:
        """Cosine similarity in Scrawler's writer-classifier embedding space."""
        ea = self.model._embed(np.asarray(deltas_a, dtype=np.float32))
        eb = self.model._embed(np.asarray(deltas_b, dtype=np.float32))
        return float((ea @ eb).item())

    def generate(
        self,
        text: str,
        ref_deltas: np.ndarray,
        ref_text: str = "",
        *,
        attempts: int = 4,
        seed: int = 0,
    ) -> RawGeneration:
        ref = self.reference(ref_deltas, ref_text)
        res = self.model.write(text, ref, attempts=attempts, seed=seed)
        pick = int(res["pick"])
        return RawGeneration(
            deltas=np.asarray(res["lines"][pick], dtype=np.float32),
            rendered_text=str(res["text"]),
            durations=[int(d) for d in res["durations"]],
            cer=float(res["cer"][pick]),
            cos=float(res["cos"][pick]),
            attempt_cers=[float(c) for c in res["cer"]],
            attempt_cos=[float(c) for c in res["cos"]],
        )


def _resolve_style(style: str | Path | TextStyle | TextLine | Sequence[Stroke]) -> TextStyle:
    if isinstance(style, TextStyle):
        return style
    if isinstance(style, TextLine):
        return TextStyle(name=style.writer_id or "inline", ref_lines=[style])
    if isinstance(style, (str, Path)):
        return load_text_style(style)
    # Sequence of raw strokes -> wrap as an inline style.
    strokes = [np.asarray(s, dtype=np.float32)[:, :2] for s in style if len(s) > 0]
    if not strokes:
        raise ValueError("empty style strokes")
    return TextStyle(name="inline", ref_lines=[TextLine(strokes=strokes)])


def write_line(
    text: str,
    style: str | Path | TextStyle | TextLine | Sequence[Stroke],
    *,
    backend: TextBackend | None = None,
    attempts: int = 4,
    seed: int = 0,
    diacritics: str = "overlay",
    device: str = "cpu",
    return_result: bool = False,
) -> list[Stroke] | WriteResult:
    """Generate a single handwritten cursive line for ``text`` in ``style``.

    Parameters
    ----------
    text:
        Text of the line to write.
    style:
        Installed text style name (under ``$DEEPCURSIVE_DATA/styles/<name>/``),
        directory path, :class:`TextStyle`, :class:`TextLine`, or raw strokes.
    backend:
        Generation backend. If ``None``, lazily initializes
        :class:`ScrawlerBackend` (loading the style's fine-tuned checkpoint if
        present).
    attempts:
        Number of diffusion samples to draw (best-of-N selection).
    seed:
        Random seed.
    diacritics:
        How to handle Croatian diacritics (``č ć š ž đ``) missing from the
        backend vocabulary:
        - ``"overlay"`` (default): fold to base ASCII letters, then attach
          writer-mined (or fallback) caron/acute/crossbar strokes at exact
          per-character ``durations`` slices.
        - ``"ascii"``: fold to ASCII base letters without adding marks.
        - ``"drop"``: pass raw text directly (Scrawler's default drops them).
    device:
        Device passed to :class:`ScrawlerBackend` when ``backend is None``
        (defaults to ``"cpu"``).
    return_result:
        When ``True``, return a :class:`WriteResult` with strokes, CER, cosine
        similarity, and diagnostics; otherwise return ``list[Stroke]``.
    """
    if diacritics not in ("overlay", "ascii", "drop"):
        raise ValueError(f"diacritics must be 'overlay', 'ascii', or 'drop', got {diacritics!r}")

    resolved = _resolve_style(style)
    if backend is None:
        ckpt = resolved.checkpoint if (resolved.checkpoint and resolved.checkpoint.is_file()) else None
        backend = ScrawlerBackend(device=device, checkpoint=ckpt)

    ref_line = resolved.primary_line
    ref_deltas = resolved.primary_deltas()

    if diacritics == "drop":
        model_text, specs = text, []
    else:
        model_text, specs = fold_croatian(text, known_chars=backend.known_chars)

    raw = backend.generate(
        model_text,
        ref_deltas,
        ref_text=ref_line.text,
        attempts=attempts,
        seed=seed,
    )
    strokes = deltas_to_strokes(raw.deltas)

    applied = 0
    if diacritics == "overlay" and specs:
        # Remap char indices if backend.clean() dropped any non-diacritic unknown chars.
        # Build mapping from index in model_text -> index in raw.rendered_text.
        kept_map: dict[int, int] = {}
        out_i = 0
        for in_i, ch in enumerate(model_text):
            if out_i < len(raw.rendered_text) and raw.rendered_text[out_i] == ch:
                kept_map[in_i] = out_i
                out_i += 1
        remapped = [
            type(s)(
                char_index=kept_map[s.char_index],
                original_char=s.original_char,
                base_char=s.base_char,
                kind=s.kind,
                is_upper=s.is_upper,
            )
            for s in specs
            if s.char_index in kept_map
        ]
        strokes = apply_diacritic_overlay(
            strokes,
            raw.deltas,
            raw.durations,
            remapped,
            writer_marks=resolved.diacritic_marks or None,
            seed=seed,
        )
        applied = len(remapped)

    if return_result:
        return WriteResult(
            strokes=strokes,
            deltas=raw.deltas,
            text=text,
            rendered_text=raw.rendered_text,
            durations=raw.durations,
            cer=raw.cer,
            cos=raw.cos,
            attempt_cers=raw.attempt_cers,
            attempt_cos=raw.attempt_cos,
            diacritics_applied=applied,
        )
    return strokes
