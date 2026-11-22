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
- :class:`ScrawlerSystem`: ``Scrawler-open`` formula module (MathJax layout +
  diffusion glyph model conditioned on a single writer reference line).
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
import contextlib
from dataclasses import dataclass
import importlib
import os
from pathlib import Path
import random
import shutil
import sys
from typing import Any

import numpy as np

from ..engines.base import UnsupportedFormula
from ..ink import Stroke
from ..model.inkcode import EOS as INK_EOS, InkCodec
from ..model.latex_tokens import tokenize
from ..textmodel.backend import default_scrawler_dir
from ..textmodel.style_store import TextStyleError, load_text_style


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

    def __init__(
        self,
        engine: Any | None = None,
        *,
        glyph_source: Any | None = None,
        name: str = "mathtext",
    ) -> None:
        self.name = name
        self._engine: Any | None = None
        self.glyph_source = glyph_source
        if engine is not None:
            self._engine = engine
            self.available = True
            self.unavailable_reason = None
            return

        if glyph_source is not None and not getattr(glyph_source, "available", True):
            self.available = False
            self.unavailable_reason = (
                getattr(glyph_source, "unavailable_reason", None)
                or "glyph source is unavailable"
            )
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
            self._engine = (
                engine_cls(glyph_source=glyph_source)
                if glyph_source is not None
                else engine_cls()
            )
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


def _format_scrawler_missing(missing: Sequence[Any] | None) -> str:
    items = [str(m).strip() for m in (missing or []) if str(m).strip()]
    if not items:
        return "empty_strokes"
    if len(items) == 1 and (
        items[0] in ("LAYOUT", "EMPTY") or items[0].startswith("ERROR")
    ):
        return items[0]
    uniq = list(dict.fromkeys(items))
    return f"missing_glyphs: {', '.join(uniq)}"


def load_scrawler_reference(
    ref: str | Path | np.ndarray | None = None,
    *,
    scrawler_dir: str | Path | None = None,
) -> tuple[np.ndarray, str]:
    """Load a ``(N, 3)`` float32 writer reference line for Scrawler.

    ``ref`` may be:
    - ``None``: defaults to ``<scrawler_dir>/examples/ref_hwr200.npy``;
    - an ``np.ndarray`` of shape ``(N, >=3)``;
    - a path to a ``.npy`` file (as accepted by Scrawler's ``write_pages.py --ref``);
    - a saved text style name (or directory) loadable via
      :func:`deepcursive.textmodel.style_store.load_text_style`.
    """
    if isinstance(ref, np.ndarray):
        arr = np.asarray(ref, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] < 3:
            raise ValueError(f"Scrawler reference array must have shape (N, >=3), got {arr.shape}")
        return arr[:, :3].copy(), "array"

    if ref is None:
        sdir = Path(scrawler_dir).expanduser() if scrawler_dir is not None else default_scrawler_dir()
        default_path = sdir / "examples" / "ref_hwr200.npy"
        if not default_path.is_file():
            raise FileNotFoundError(f"Default Scrawler reference not found: {default_path}")
        arr = np.load(default_path).astype(np.float32)
        if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] < 3:
            raise ValueError(f"Invalid Scrawler reference array in {default_path}: shape {arr.shape}")
        return arr[:, :3], str(default_path)

    p = Path(ref).expanduser()
    if p.is_file() and p.suffix.lower() == ".npy":
        arr = np.load(p).astype(np.float32)
        if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] < 3:
            raise ValueError(f"Invalid Scrawler reference array in {p}: shape {arr.shape}")
        return arr[:, :3], str(p)

    try:
        style = load_text_style(ref)
    except TextStyleError as exc:
        raise FileNotFoundError(
            f"Scrawler reference {str(ref)!r} is neither a .npy file nor a saved text style: {exc}"
        ) from exc

    if style.path is not None and (style.path / "ref_primary.npy").is_file():
        arr = np.load(style.path / "ref_primary.npy").astype(np.float32)
    else:
        arr = np.asarray(style.primary_deltas(), dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] < 3:
        raise ValueError(f"Invalid primary reference deltas for text style {style.name!r}: shape {arr.shape}")
    return arr[:, :3], f"style:{style.name}"


def _find_node() -> tuple[str | None, str | None]:
    """Locate ``node`` without mutating ``os.environ['PATH']``.

    Returns ``(node_path, extra_path_dir)`` where ``extra_path_dir`` is set
    only when ``node`` was found outside the current ``PATH`` (e.g. Homebrew).
    """
    node = shutil.which("node")
    if node:
        return node, None
    brew_node = Path("/opt/homebrew/bin/node")
    if brew_node.is_file():
        return str(brew_node), str(brew_node.parent)
    return None, None


@contextlib.contextmanager
def _temporary_path_prepend(extra_dir: str | None) -> Iterator[None]:
    """Temporarily prepend ``extra_dir`` to ``os.environ['PATH']`` and restore on exit."""
    if not extra_dir:
        yield
        return
    prev_path = os.environ.get("PATH")
    os.environ["PATH"] = f"{extra_dir}{os.pathsep}{prev_path}" if prev_path else extra_dir
    try:
        yield
    finally:
        if prev_path is None:
            os.environ.pop("PATH", None)
        else:
            os.environ["PATH"] = prev_path


@contextlib.contextmanager
def _scrawler_import_env(sdir: Path, resolved_device: str) -> Iterator[None]:
    """Temporarily configure ``SCRAWLER_DEVICE`` and ``sys.path`` for importing ``scrawler``.

    Both ``os.environ['SCRAWLER_DEVICE']`` and ``sys.path`` are restored on exit
    so Scrawler initialization does not permanently mutate process state.
    Note: upstream ``scrawler.common`` caches ``DEVICE`` once on first import,
    so subsequent imports in the same Python process reuse that device.
    """
    prev_dev = os.environ.get("SCRAWLER_DEVICE")
    s_dir_str = str(sdir)
    added_path = s_dir_str not in sys.path
    os.environ["SCRAWLER_DEVICE"] = resolved_device
    if added_path:
        sys.path.insert(0, s_dir_str)
    try:
        yield
    finally:
        if prev_dev is None:
            os.environ.pop("SCRAWLER_DEVICE", None)
        else:
            os.environ["SCRAWLER_DEVICE"] = prev_dev
        if added_path:
            try:
                sys.path.remove(s_dir_str)
            except ValueError:
                pass


def _capture_torch_rng(torch_ref: Any) -> tuple[Any | None, Any | None, Any | None]:
    cpu_state = torch_ref.random.get_rng_state()
    cuda_states = None
    if hasattr(torch_ref, "cuda") and torch_ref.cuda.is_available():
        cuda_states = torch_ref.cuda.get_rng_state_all()
    mps_state = None
    mps = getattr(torch_ref, "mps", None)
    if (
        mps is not None
        and hasattr(mps, "get_rng_state")
        and hasattr(torch_ref, "backends")
        and hasattr(torch_ref.backends, "mps")
        and torch_ref.backends.mps.is_available()
    ):
        mps_state = mps.get_rng_state()
    return cpu_state, cuda_states, mps_state


def _restore_torch_rng(
    torch_ref: Any,
    cpu_state: Any | None,
    cuda_states: Any | None,
    mps_state: Any | None,
) -> None:
    if cpu_state is not None:
        torch_ref.random.set_rng_state(cpu_state)
    if cuda_states is not None:
        torch_ref.cuda.set_rng_state_all(cuda_states)
    if mps_state is not None:
        torch_ref.mps.set_rng_state(mps_state)


def _reseed_late_torch(torch_ref: Any) -> None:
    """Reseed a torch module imported only inside ``preserve_global_rng`` from OS entropy."""
    rng_mod = getattr(torch_ref, "random", None)
    if rng_mod is not None and hasattr(rng_mod, "seed"):
        rng_mod.seed()
    elif hasattr(torch_ref, "manual_seed"):
        seed_val = int.from_bytes(os.urandom(8), "little") & ((1 << 63) - 1)
        torch_ref.manual_seed(seed_val)
    if hasattr(torch_ref, "cuda") and hasattr(torch_ref.cuda, "is_available") and torch_ref.cuda.is_available():
        if hasattr(torch_ref.cuda, "seed_all"):
            torch_ref.cuda.seed_all()
    mps = getattr(torch_ref, "mps", None)
    if (
        mps is not None
        and hasattr(mps, "seed")
        and hasattr(torch_ref, "backends")
        and hasattr(torch_ref.backends, "mps")
        and torch_ref.backends.mps.is_available()
    ):
        mps.seed()


@contextlib.contextmanager
def preserve_global_rng(*, torch_mod: Any | None = None) -> Iterator[None]:
    """Save and restore global Python ``random``, NumPy, and PyTorch RNG states.

    If ``torch`` has not yet been imported when entering the block, attempts to
    import it beforehand (when not masked out in ``sys.modules``) so its initial
    state is saved and restored even if code inside the block imports ``torch``
    and mutates its global seed. If a ``torch`` module only appears inside the
    block (e.g. a mocked module), it is reseeded from OS entropy on exit.
    """
    py_state = random.getstate()
    np_state = np.random.get_state()
    torch_ref = torch_mod if torch_mod is not None else sys.modules.get("torch")
    if torch_ref is None and "torch" not in sys.modules and "torch._C" not in sys.modules:
        try:
            import torch as _torch_imported

            torch_ref = _torch_imported
        except ImportError:
            torch_ref = None
    cpu_state = None
    cuda_states = None
    mps_state = None
    if torch_ref is not None:
        cpu_state, cuda_states, mps_state = _capture_torch_rng(torch_ref)
    try:
        yield
    finally:
        random.setstate(py_state)
        np.random.set_state(np_state)
        if torch_ref is not None:
            _restore_torch_rng(torch_ref, cpu_state, cuda_states, mps_state)
        else:
            torch_after = sys.modules.get("torch")
            if torch_after is not None:
                _reseed_late_torch(torch_after)


def _pick_scrawler_device(device: str) -> str:
    if device != "auto":
        return device
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class ScrawlerSystem(FormulaSystem):
    """Scrawler-open formula module (MathJax layout + diffusion glyph model).

    Loads ``TextModel``, ``StyleNet`` + ``style_vector``, and ``FormulaWriter``
    from ``data/ext/Scrawler-open`` (or ``SCRAWLER_DIR``) lazily. Pass ``writer``
    to inject a lightweight fake writer in dataset-free unit tests.

    Environment & RNG notes:
    - ``SCRAWLER_DEVICE`` and ``sys.path`` are set only transiently around the
      ``scrawler`` import and restored immediately afterward; note that upstream
      ``scrawler.common.DEVICE`` is evaluated once on first import per process.
    - If ``node`` is absent from ``PATH`` and found under ``/opt/homebrew/bin``,
      that directory is prepended to ``PATH`` only during :meth:`generate`.
    - Global NumPy and PyTorch RNG states are saved and restored around
      :meth:`generate` so per-formula seeding does not affect callers.
    """

    name = "scrawler"
    supports_multi_sample = True

    def __init__(
        self,
        ref: str | Path | np.ndarray | None = None,
        *,
        scrawler_dir: str | Path | None = None,
        device: str = "auto",
        writer: Any | None = None,
        ref_label: str | None = None,
    ) -> None:
        self._writer: Any | None = None
        self._torch: Any | None = None
        self._extra_node_dir: str | None = None
        self.device = device
        self.ref_label = ref_label or (str(ref) if isinstance(ref, (str, Path)) else "default")
        self.scrawler_meta: dict[str, Any] = {}

        if writer is not None:
            self._writer = writer
            self.available = True
            self.unavailable_reason = None
            self.scrawler_meta = {"ref": self.ref_label, "device": self.device}
            return

        sdir = Path(scrawler_dir).expanduser() if scrawler_dir is not None else default_scrawler_dir()
        if not sdir.is_dir():
            self.available = False
            self.unavailable_reason = f"Scrawler-open directory not found: {sdir}"
            return

        node_path, self._extra_node_dir = _find_node()
        mathjax_mods = sdir / "tools" / "mathjax" / "node_modules"
        if not node_path or not mathjax_mods.is_dir():
            self.available = False
            self.unavailable_reason = (
                f"Scrawler formulas require Node.js and MathJax node_modules under {mathjax_mods}"
            )
            return

        try:
            reference, resolved_label = load_scrawler_reference(ref, scrawler_dir=sdir)
        except Exception as exc:
            self.available = False
            self.unavailable_reason = f"Failed to load Scrawler reference: {exc}"
            return

        self.ref_label = ref_label or resolved_label

        try:
            import torch

            resolved_device = _pick_scrawler_device(device)
            s_dir_str = str(sdir)
            with preserve_global_rng(torch_mod=torch), _scrawler_import_env(sdir, resolved_device):
                from scrawler import common as scrawler_common
                from scrawler.formula import FormulaWriter
                from scrawler.style_encoder import load_style_net, style_vector
                from scrawler.text_model import TextModel

                actual_device = str(scrawler_common.DEVICE)
                text_model = TextModel()
                style_net = load_style_net()
                semb = style_vector(style_net, reference)
                self._writer = FormulaWriter(text_model, reference, semb)
            self._torch = torch
            self.device = actual_device
            self.scrawler_meta = {
                "ref": self.ref_label,
                "device": actual_device,
                "scrawler_dir": s_dir_str,
                "ref_points": int(len(reference)),
            }
        except (SystemExit, Exception) as exc:
            self._writer = None
            self.available = False
            self.unavailable_reason = (
                f"Failed to initialize Scrawler FormulaWriter: {type(exc).__name__}: {exc}"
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
        if not self.available or self._writer is None:
            raise RuntimeError(self.unavailable_reason or "ScrawlerSystem is unavailable")
        if num_samples < 1:
            raise ValueError(f"num_samples must be >= 1, got {num_samples}")

        results: list[list[SampleOutput]] = []
        with preserve_global_rng(torch_mod=self._torch), _temporary_path_prepend(self._extra_node_dir):
            for idx, item in enumerate(formulas):
                samples: list[SampleOutput] = []
                for sample_k in range(num_samples):
                    rng = np.random.default_rng([int(seed), int(sample_k), int(idx)])
                    if self._torch is not None:
                        self._torch.manual_seed(int(rng.integers(1 << 31)))
                    raw_strokes, missing = self._writer.compose(item.label, rng)
                    if raw_strokes is None or missing:
                        reason = _format_scrawler_missing(missing)
                        samples.append(SampleOutput(strokes=None, unsupported_reason=reason))
                        if sample_k == 0:
                            break
                        continue

                    strokes: list[Stroke] = []
                    non_finite = False
                    for raw in raw_strokes:
                        arr = np.asarray(raw, dtype=np.float32)
                        if arr.size == 0:
                            continue
                        if arr.ndim != 2 or arr.shape[1] < 2:
                            continue
                        xy = arr[:, :2]
                        if not np.all(np.isfinite(xy)):
                            non_finite = True
                            break
                        strokes.append(xy)

                    if non_finite:
                        samples.append(SampleOutput(strokes=None, unsupported_reason="non_finite_strokes"))
                        if sample_k == 0:
                            break
                    elif not strokes:
                        samples.append(SampleOutput(strokes=None, unsupported_reason="empty_strokes"))
                        if sample_k == 0:
                            break
                    else:
                        samples.append(SampleOutput(strokes=strokes))
                results.append(samples)

        return results
