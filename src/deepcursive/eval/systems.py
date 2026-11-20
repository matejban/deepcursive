"""Formula generation systems evaluated for legibility.

Each system turns an :class:`EvalFormula` into stroke sequences (or reports an
explicit ``unsupported_reason`` so unsupported formulas stay in the eval set
and are accounted for separately):

- :class:`HumanSystem`: original MathWriting strokes (upper bound for the judge).
- :class:`MathtextSystem`: ``deepcursive.engines.mathtext.MathtextEngine`` when
  importable; cleanly reports itself unavailable otherwise (never crashes).
- :class:`ModelSystem`: neural checkpoint loaded via
  :func:`deepcursive.model.train.load_checkpoint_model` and sampled via
  :func:`deepcursive.model.train.sample_formulas`, tracking EOS completion.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import importlib
from pathlib import Path
from typing import Any

import numpy as np

from ..engines.base import UnsupportedFormula
from ..ink import Stroke
from ..model.inkcode import EOS as INK_EOS, InkCodec
from ..model.latex_tokens import tokenize


@dataclass(frozen=True)
class EvalFormula:
    """One MathWriting evaluation item loaded from InkML."""

    sample_id: str
    quartile: str
    label: str
    strokes: list[Stroke]


@dataclass
class SampleOutput:
    """Generated strokes for one formula (or why the formula is unsupported)."""

    strokes: list[Stroke] | None
    unsupported_reason: str | None = None
    finished: bool | None = None
    n_tokens: int | None = None

    @property
    def supported(self) -> bool:
        return self.strokes is not None and self.unsupported_reason is None


class FormulaSystem:
    """Base interface for systems compared in legibility evaluation."""

    name: str
    available: bool = True
    unavailable_reason: str | None = None
    supports_multi_sample: bool = False

    def generate(
        self,
        formulas: Sequence[EvalFormula],
        *,
        num_samples: int = 1,
        seed: int = 0,
    ) -> list[list[SampleOutput]]:
        raise NotImplementedError


class HumanSystem(FormulaSystem):
    """Original handwritten strokes from MathWriting InkML files."""

    name = "human"
    available = True
    unavailable_reason = None
    supports_multi_sample = False

    def generate(
        self,
        formulas: Sequence[EvalFormula],
        *,
        num_samples: int = 1,
        seed: int = 0,
    ) -> list[list[SampleOutput]]:
        del num_samples, seed
        out: list[list[SampleOutput]] = []
        for item in formulas:
            if not item.strokes:
                out.append([SampleOutput(strokes=None, unsupported_reason="empty_strokes")])
            else:
                out.append([SampleOutput(strokes=list(item.strokes))])
        return out


class MathtextSystem(FormulaSystem):
    """Deterministic mathtext + symbol-bank baseline (from branch ``poc``).

    If ``deepcursive.engines.mathtext.MathtextEngine`` cannot be imported (or
    fails to initialize because its symbol bank is absent), the system marks
    ``available = False`` with a clear ``unavailable_reason`` instead of
    raising.
    """

    name = "mathtext"
    supports_multi_sample = False

    def __init__(self, engine: Any | None = None) -> None:
        self._engine: Any | None = None
        if engine is not None:
            self._engine = engine
            self.available = True
            self.unavailable_reason = None
            return

        try:
            mod = importlib.import_module("deepcursive.engines.mathtext")
            engine_cls = getattr(mod, "MathtextEngine")
        except (ImportError, AttributeError) as exc:
            self.available = False
            self.unavailable_reason = (
                f"deepcursive.engines.mathtext.MathtextEngine unavailable: {exc}"
            )
            return

        try:
            self._engine = engine_cls()
            # MathtextEngine loads the symbol bank lazily on first .writer access;
            # probe it here so missing MathWriting symbols mark the system unavailable
            # instead of crashing mid-evaluation inside generate().
            if hasattr(self._engine, "writer"):
                _ = self._engine.writer
        except Exception as exc:
            self._engine = None
            self.available = False
            self.unavailable_reason = (
                f"Failed to initialize MathtextEngine: {type(exc).__name__}: {exc}"
            )
            return

        self.available = True
        self.unavailable_reason = None

    def generate(
        self,
        formulas: Sequence[EvalFormula],
        *,
        num_samples: int = 1,
        seed: int = 0,
    ) -> list[list[SampleOutput]]:
        del num_samples
        if not self.available or self._engine is None:
            raise RuntimeError(self.unavailable_reason or "MathtextSystem is unavailable")

        out: list[list[SampleOutput]] = []
        for idx, item in enumerate(formulas):
            rng = np.random.default_rng([seed, idx])
            try:
                rendered = self._engine.render(item.label, rng)
            except UnsupportedFormula as exc:
                reason = str(exc).strip() or "unsupported_formula"
                out.append([SampleOutput(strokes=None, unsupported_reason=reason)])
                continue
            strokes = list(rendered.strokes) if rendered is not None else []
            if not strokes:
                out.append([SampleOutput(strokes=None, unsupported_reason="empty_strokes")])
            else:
                out.append([SampleOutput(strokes=strokes)])
        return out


class _TrackingCodec:
    """Thin proxy around :class:`InkCodec` to record EOS completion during ``sample_formulas``."""

    def __init__(self, codec: InkCodec) -> None:
        self._codec = codec
        self.finished: list[bool] = []
        self.lengths: list[int] = []

    def decode(self, tokens: Sequence[int]) -> list[np.ndarray]:
        self.finished.append(INK_EOS in tokens)
        self.lengths.append(len(tokens))
        return self._codec.decode(tokens)


class ModelSystem(FormulaSystem):
    """Autoregressive LaTeX -> ink transformer loaded from a training checkpoint."""

    name = "model"
    supports_multi_sample = True

    def __init__(
        self,
        checkpoint_path: str | Path,
        *,
        device: str = "auto",
        temperature: float = 0.7,
        top_p: float = 0.95,
        max_len: int = 1024,
        batch_size: int = 16,
    ) -> None:
        from ..model.train import load_checkpoint_model, pick_device

        self.checkpoint_path = Path(checkpoint_path)
        self.temperature = temperature
        self.top_p = top_p
        self.max_len = max_len
        self.batch_size = max(1, batch_size)
        self.device = pick_device(device)

        if not self.checkpoint_path.is_file():
            self.available = False
            self.unavailable_reason = f"Checkpoint not found: {self.checkpoint_path}"
            self.model = None
            self.codec = None
            self.vocab = None
            self.checkpoint_meta: dict[str, Any] = {}
            return

        model, codec, vocab, ckpt = load_checkpoint_model(self.checkpoint_path, device=self.device)
        self.model = model
        self.codec = codec
        self.vocab = vocab
        self.checkpoint_meta = {
            "step": ckpt.get("state", {}).get("step"),
            "epoch": ckpt.get("state", {}).get("epoch"),
            "best_val_loss": ckpt.get("state", {}).get("best_val_loss"),
            "model_config": ckpt.get("model_config"),
            "device": str(self.device),
        }
        self.available = True
        self.unavailable_reason = None

    def check_support(self, label: str) -> str | None:
        """Return ``None`` if the model supports ``label``, else a concise reason."""
        assert self.vocab is not None and self.model is not None
        tokens = tokenize(label)
        if not tokens:
            return "empty_label"
        unknown = self.vocab.unknown_tokens(label)
        if unknown:
            uniq = ", ".join(sorted(set(unknown)))
            return f"unknown_tokens: {uniq}"
        encoded = self.vocab.encode(label)
        max_latex_len = int(self.model.config.max_latex_len)
        if len(encoded) > max_latex_len:
            return f"latex_too_long: {len(encoded)} > {max_latex_len}"
        return None

    def generate(
        self,
        formulas: Sequence[EvalFormula],
        *,
        num_samples: int = 1,
        seed: int = 0,
    ) -> list[list[SampleOutput]]:
        from ..model.train import sample_formulas

        if not self.available or self.model is None or self.codec is None or self.vocab is None:
            raise RuntimeError(self.unavailable_reason or "ModelSystem is unavailable")
        if num_samples < 1:
            raise ValueError(f"num_samples must be >= 1, got {num_samples}")

        results: list[list[SampleOutput]] = [[] for _ in range(len(formulas))]
        supported_indices: list[int] = []
        supported_labels: list[str] = []

        for idx, item in enumerate(formulas):
            reason = self.check_support(item.label)
            if reason is not None:
                results[idx] = [SampleOutput(strokes=None, unsupported_reason=reason)]
            else:
                supported_indices.append(idx)
                supported_labels.append(item.label)

        if not supported_indices:
            return results

        # Sample k = 0 .. num_samples - 1 so k=0 matches --samples 1 bit-for-bit.
        for sample_k in range(num_samples):
            for batch_i, start in enumerate(range(0, len(supported_indices), self.batch_size)):
                end = min(start + self.batch_size, len(supported_indices))
                batch_labels = supported_labels[start:end]
                tracker = _TrackingCodec(self.codec)
                batch_seed = seed + sample_k * 100003 + batch_i
                inks = sample_formulas(
                    self.model,
                    tracker,  # type: ignore[arg-type]
                    self.vocab,
                    batch_labels,
                    seed=batch_seed,
                    temperature=self.temperature,
                    top_p=self.top_p,
                    max_len=self.max_len,
                )
                for offset, strokes in enumerate(inks):
                    orig_idx = supported_indices[start + offset]
                    results[orig_idx].append(
                        SampleOutput(
                            strokes=strokes,
                            unsupported_reason=None,
                            finished=tracker.finished[offset],
                            n_tokens=tracker.lengths[offset],
                        )
                    )

        return results
