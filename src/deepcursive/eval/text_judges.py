"""Independent handwritten text and single-glyph recognition judges.

Provides a lightweight :class:`TextJudge` protocol (``read(images) -> list[str]``),
a deterministic :class:`FakeTextJudge` for dependency-free tests, and real local
readers behind optional dependencies:

- :class:`QwenVLTextJudge` (``Qwen/Qwen3-VL-2B-Instruct``): best overall local
  second reader for both Croatian prose (with diacritics) and isolated/carrier
  formula glyphs.
- :class:`AppleVisionTextJudge` (macOS ``VNRecognizeTextRequest``): fast local
  prose second reader (~45–60 ms/line on Apple Silicon Neural Engine; requires
  macOS + ``pyobjc-framework-Vision`` either in-process or in ``venv-reader``).
- :class:`TrOCRTextJudge` and :class:`EasyOCRTextJudge`: benchmarked baseline
  readers exposed through the same worker protocol.

Real backends run strictly locally (no network API calls; only local weights).
When the optional reader environment (``$DEEPCURSIVE_DATA/ext/venv-reader`` or
``DEEPCURSIVE_READER_PYTHON``) is missing, starting a real reader raises
:class:`TextJudgeError` with clear installation instructions.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import hashlib
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from typing import Any, Protocol, runtime_checkable

from PIL import Image

from ..paths import REPO_ROOT, data_dir
from ..textmodel.backend import edit_distance_rate
from ..textmodel.diacritics import ascii_fold_text
from .judges import JudgeError, SubprocessJudge

#: Canonical rasterization settings calibrated on Datasets A/B/C.
VISION_RASTER_NAME = "h96_thin"
VISION_RASTER_CFG: dict[str, Any] = {
    "height": 96,
    "line_width": 2.0,
    "padding": 0.12,
    "smooth": True,
}
QWEN_RASTER_NAME = "h192_thin"
QWEN_RASTER_CFG: dict[str, Any] = {
    "height": 192,
    "line_width": 4.0,
    "padding": 0.12,
    "smooth": True,
}


def raster_cfg_fingerprint(cfg: Mapping[str, Any]) -> str:
    """Return a stable short SHA-256 digest of a rasterization config mapping."""
    payload = json.dumps(dict(cfg), sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]

_VISION_SUBPROC_PROBE_CACHE: dict[str, bool] = {}


class TextJudgeError(JudgeError):
    """Raised when a text judge is unavailable, crashes, or returns invalid output."""


@runtime_checkable
class TextJudge(Protocol):
    """Interface implemented by every handwritten-text / glyph recognizer."""

    name: str

    def read(self, images: Sequence[Image.Image]) -> list[str]:
        """Recognize handwritten text or symbol images and return one string each."""
        ...


def default_reader_python() -> Path:
    """Path to the isolated reader Python interpreter.

    ``DEEPCURSIVE_READER_PYTHON`` overrides the default
    ``$DEEPCURSIVE_DATA/ext/venv-reader/bin/python``.
    """
    env = os.environ.get("DEEPCURSIVE_READER_PYTHON")
    if env:
        return Path(env).expanduser()
    return data_dir() / "ext" / "venv-reader" / "bin" / "python"


def default_text_worker_script() -> Path:
    """Path to the persistent text-reader worker script."""
    return REPO_ROOT / "scripts" / "text_judge_worker.py"


def reader_env_available(python_executable: str | Path | None = None) -> bool:
    """Return True if the isolated text-reader Python interpreter exists."""
    path = Path(python_executable) if python_executable is not None else default_reader_python()
    return path.is_file()


def _hf_hub_cache_dir() -> Path:
    hub = os.environ.get("HF_HUB_CACHE") or os.environ.get("HUGGINGFACE_HUB_CACHE")
    if hub:
        return Path(hub).expanduser()
    home = os.environ.get("HF_HOME")
    if home:
        return Path(home).expanduser() / "hub"
    return Path.home() / ".cache" / "huggingface" / "hub"


def _hf_model_cached(model_id: str) -> bool:
    repo_dir = _hf_hub_cache_dir() / ("models--" + model_id.replace("/", "--"))
    snaps = repo_dir / "snapshots"
    if not snaps.is_dir():
        return False
    for snap in snaps.iterdir():
        if not snap.is_dir():
            continue
        if any(snap.glob("*.safetensors")) or any(snap.glob("*.bin")):
            return True
    return False


def apple_vision_available(python_executable: str | Path | None = None) -> bool:
    """Return True if Apple Vision is available in-process or via ``venv-reader`` on macOS."""
    if sys.platform != "darwin":
        return False
    if _import_apple_vision() is not None:
        return True
    py = Path(python_executable) if python_executable is not None else default_reader_python()
    if not py.is_file():
        return False
    key = str(py)
    cached = _VISION_SUBPROC_PROBE_CACHE.get(key)
    if cached is not None:
        return cached
    try:
        proc = subprocess.run(
            [key, "-c", "import Vision"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=10,
            check=False,
        )
        ok = proc.returncode == 0
    except OSError:
        ok = False
    except subprocess.TimeoutExpired:
        ok = False
    _VISION_SUBPROC_PROBE_CACHE[key] = ok
    return ok


def qwen_vl_available(
    python_executable: str | Path | None = None,
    *,
    model_id: str = "Qwen/Qwen3-VL-2B-Instruct",
    require_cached_weights: bool = True,
) -> bool:
    """Return True if ``venv-reader`` exists (and optionally local Qwen weights are cached)."""
    if not reader_env_available(python_executable):
        return False
    if require_cached_weights and not _hf_model_cached(model_id):
        return False
    return True


def _install_hint(backend: str, python_path: Path) -> str:
    if backend == "apple-vision":
        return (
            f"Apple Vision text judge requires macOS and pyobjc-framework-Vision "
            f"(not importable in-process and reader env not found at {python_path}). "
            "Create $DEEPCURSIVE_DATA/ext/venv-reader and install "
            "'pyobjc-framework-Vision pyobjc-framework-Quartz pillow', "
            "or set DEEPCURSIVE_READER_PYTHON."
        )
    return (
        f"Optional text-reader environment for {backend!r} not found at {python_path}. "
        "Create $DEEPCURSIVE_DATA/ext/venv-reader with Python 3.11 and install "
        "'torch transformers pillow' (plus 'easyocr' for EasyOCR or "
        "'pyobjc-framework-Vision' on macOS), or set DEEPCURSIVE_READER_PYTHON."
    )


class FakeTextJudge:
    """Deterministic in-process text judge for unit tests.

    ``responses`` may be:
    - a single ``str`` returned for every image;
    - a callable ``(Image.Image) -> str`` evaluated per image;
    - a sequence of strings consumed sequentially across :meth:`read` calls.
    """

    def __init__(
        self,
        responses: str | Sequence[str] | Callable[[Image.Image], str] = "primjer",
        *,
        name: str = "fake-text",
    ) -> None:
        self.name = name
        self.version_tag = f"fake:v1:name={name}"
        self._responses = responses
        self._cursor = 0
        self.call_sizes: list[int] = []

    def read(self, images: Sequence[Image.Image]) -> list[str]:
        imgs = list(images)
        self.call_sizes.append(len(imgs))
        if not imgs:
            return []
        for idx, img in enumerate(imgs):
            if not isinstance(img, Image.Image):
                raise TypeError(
                    f"images[{idx}] must be a PIL.Image.Image, got {type(img).__name__}"
                )
        if isinstance(self._responses, str):
            return [self._responses] * len(imgs)
        if callable(self._responses):
            return [str(self._responses(img)) for img in imgs]
        end = self._cursor + len(imgs)
        if end > len(self._responses):
            raise TextJudgeError(
                f"FakeTextJudge exhausted: needed {end} responses, "
                f"only {len(self._responses)} provided"
            )
        out = [str(item) for item in self._responses[self._cursor : end]]
        self._cursor = end
        return out

    def close(self) -> None:
        pass

    def __enter__(self) -> FakeTextJudge:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


class _SubprocessTextJudge(SubprocessJudge):
    """Subprocess-backed text judge using ``scripts/text_judge_worker.py``."""

    def __init__(
        self,
        backend: str,
        *,
        name: str | None = None,
        python_executable: str | Path | None = None,
        worker_script: str | Path | None = None,
        command: Sequence[str] | None = None,
        extra_args: Sequence[str] = (),
        batch_size: int = 8,
        startup_timeout: float = 300.0,
        request_timeout: float = 300.0,
    ) -> None:
        py = Path(python_executable) if python_executable is not None else default_reader_python()
        ws = Path(worker_script) if worker_script is not None else default_text_worker_script()
        super().__init__(
            backend=backend,
            name=name or backend,
            python_executable=py,
            worker_script=ws,
            command=command,
            extra_args=extra_args,
            batch_size=batch_size,
            startup_timeout=startup_timeout,
            request_timeout=request_timeout,
        )

    def _build_command(self) -> list[str]:
        if self._custom_command is not None:
            return list(self._custom_command)
        if not self.python_executable.is_file():
            raise TextJudgeError(_install_hint(self.backend, self.python_executable))
        if not self.worker_script.is_file():
            raise TextJudgeError(f"Text judge worker script not found at {self.worker_script}.")
        return [
            str(self.python_executable),
            str(self.worker_script),
            "--backend",
            self.backend,
            *self._extra_args,
        ]

    def read(self, images: Sequence[Image.Image]) -> list[str]:
        try:
            return super().read(images)
        except TextJudgeError:
            raise
        except JudgeError as exc:
            raise TextJudgeError(str(exc)) from exc


DEFAULT_QWEN_LINE_PROMPT = (
    "Transcribe the handwritten Latin-script Croatian/technical text line in this image. "
    "Use Croatian diacritics (č, ć, š, ž, đ) when written. Output ONLY the transcribed line, nothing else."
)

DEFAULT_QWEN_GLYPH_PROMPT = (
    "Transcribe the handwritten character, symbol, or expression in this image verbatim. "
    "Output ONLY the text, nothing else."
)


class QwenVLTextJudge(_SubprocessTextJudge):
    """Local ``Qwen/Qwen3-VL-2B-Instruct`` second reader (Croatian prose + single glyphs).

    Runs in the isolated ``data/ext/venv-reader`` environment on MPS (or CPU),
    using local HuggingFace weights (~4.26 GB, no cloud/API traffic).
    """

    def __init__(
        self,
        *,
        model_id: str = "Qwen/Qwen3-VL-2B-Instruct",
        device: str = "auto",
        mode: str = "line",
        prompt: str | None = None,
        max_new_tokens: int | None = None,
        local_files_only: bool = False,
        batch_size: int = 8,
        python_executable: str | Path | None = None,
        worker_script: str | Path | None = None,
        command: Sequence[str] | None = None,
        startup_timeout: float = 300.0,
        request_timeout: float = 300.0,
    ) -> None:
        if mode not in ("line", "glyph"):
            raise ValueError(f"mode must be 'line' or 'glyph', got {mode!r}")
        self.model_id = model_id
        self.mode = mode
        self.version_tag = f"qwen3vl:v1:model={model_id}:mode={mode}"
        eff_prompt = prompt or (
            DEFAULT_QWEN_LINE_PROMPT if mode == "line" else DEFAULT_QWEN_GLYPH_PROMPT
        )
        eff_tokens = max_new_tokens if max_new_tokens is not None else (64 if mode == "line" else 24)
        extra_args = [
            "--model-id",
            model_id,
            "--device",
            device,
            "--prompt",
            eff_prompt,
            "--max-new-tokens",
            str(eff_tokens),
        ]
        if local_files_only:
            extra_args.append("--local-files-only")
        super().__init__(
            backend="qwen3vl",
            name="qwen3vl",
            python_executable=python_executable,
            worker_script=worker_script,
            command=command,
            extra_args=extra_args,
            batch_size=batch_size,
            startup_timeout=startup_timeout,
            request_timeout=request_timeout,
        )


def _import_apple_vision() -> Any | None:
    if sys.platform != "darwin":
        return None
    try:
        import Vision  # type: ignore[import-not-found]
    except ImportError:
        return None
    return Vision


class AppleVisionTextJudge:
    """macOS Apple Vision (``VNRecognizeTextRequest`` accurate) text reader.

    Apple Vision does not list ``hr-HR`` among supported recognition languages,
    so the default uses ``languages=("cs-CZ",)`` with language correction
    (which preserves Latin/Slavic diacritics and gave the lowest CER on real
    Croatian notes) or ``auto_detect=True, uses_language_correction=False``.

    Runs in-process when ``pyobjc-framework-Vision`` is importable in the
    current interpreter; otherwise delegates to a persistent worker in
    ``data/ext/venv-reader`` (if available). Raises :class:`TextJudgeError`
    with an actionable message when neither is available.
    """

    def __init__(
        self,
        *,
        languages: Sequence[str] | None = ("cs-CZ",),
        auto_detect: bool = False,
        uses_language_correction: bool = True,
        minimum_text_height: float = 0.0,
        name: str = "apple-vision",
        prefer_in_process: bool = True,
        python_executable: str | Path | None = None,
        worker_script: str | Path | None = None,
        command: Sequence[str] | None = None,
        batch_size: int = 16,
        startup_timeout: float = 120.0,
        request_timeout: float = 180.0,
    ) -> None:
        self.name = name
        self.languages = tuple(languages) if languages is not None else ()
        self.auto_detect = bool(auto_detect)
        self.uses_language_correction = bool(uses_language_correction)
        lang_tag = "auto" if self.auto_detect else (",".join(self.languages) or "none")
        self.version_tag = f"apple-vision:v1:langs={lang_tag}:corr={int(self.uses_language_correction)}"
        self.minimum_text_height = float(minimum_text_height)
        self._prefer_in_process = bool(prefer_in_process)
        self._python_executable = (
            Path(python_executable) if python_executable is not None else default_reader_python()
        )
        self._worker_script = (
            Path(worker_script) if worker_script is not None else default_text_worker_script()
        )
        self._command = list(command) if command is not None else None
        self._batch_size = batch_size
        self._startup_timeout = startup_timeout
        self._request_timeout = request_timeout
        self._subprocess: _SubprocessTextJudge | None = None

    def _read_in_process(self, vision_mod: Any, imgs: list[Image.Image]) -> list[str]:
        preds: list[str] = []
        for img in imgs:
            buf = io.BytesIO()
            img.save(buf, format="PNG")
            req = vision_mod.VNRecognizeTextRequest.alloc().init()
            req.setRecognitionLevel_(vision_mod.VNRequestTextRecognitionLevelAccurate)
            req.setUsesLanguageCorrection_(self.uses_language_correction)
            if self.minimum_text_height >= 0.0:
                req.setMinimumTextHeight_(self.minimum_text_height)
            if self.auto_detect:
                req.setAutomaticallyDetectsLanguage_(True)
            elif self.languages:
                req.setRecognitionLanguages_(list(self.languages))
            handler = vision_mod.VNImageRequestHandler.alloc().initWithData_options_(
                buf.getvalue(), None
            )
            ok, err = handler.performRequests_error_([req], None)
            if not ok and err is not None:
                raise TextJudgeError(f"Apple Vision request failed: {err}")
            obs = req.results() or []
            items: list[tuple[float, str]] = []
            for o in obs:
                cands = o.topCandidates_(1)
                if cands:
                    bb = o.boundingBox()
                    items.append((float(bb.origin.x), str(cands[0].string())))
            items.sort(key=lambda pair: pair[0])
            preds.append(" ".join(text for _, text in items).strip())
        return preds

    def _get_subprocess(self) -> _SubprocessTextJudge:
        if self._subprocess is None:
            extra_args: list[str] = []
            if self.auto_detect:
                extra_args.append("--auto-detect")
            elif self.languages:
                extra_args.extend(["--languages", ",".join(self.languages)])
            if not self.uses_language_correction:
                extra_args.append("--no-language-correction")
            if self.minimum_text_height > 0.0:
                extra_args.extend(["--min-text-height", str(self.minimum_text_height)])
            self._subprocess = _SubprocessTextJudge(
                backend="apple-vision",
                name=self.name,
                python_executable=self._python_executable,
                worker_script=self._worker_script,
                command=self._command,
                extra_args=extra_args,
                batch_size=self._batch_size,
                startup_timeout=self._startup_timeout,
                request_timeout=self._request_timeout,
            )
        return self._subprocess

    def read(self, images: Sequence[Image.Image]) -> list[str]:
        imgs = list(images)
        if not imgs:
            return []
        for idx, img in enumerate(imgs):
            if not isinstance(img, Image.Image):
                raise TypeError(
                    f"images[{idx}] must be a PIL.Image.Image, got {type(img).__name__}"
                )
        if self._command is not None:
            return self._get_subprocess().read(imgs)
        if sys.platform != "darwin":
            raise TextJudgeError(
                "AppleVisionTextJudge is only supported on macOS (darwin). "
                "Use QwenVLTextJudge on Linux/Windows."
            )
        if self._prefer_in_process:
            vision_mod = _import_apple_vision()
            if vision_mod is not None:
                return self._read_in_process(vision_mod, imgs)
        return self._get_subprocess().read(imgs)

    def close(self) -> None:
        if self._subprocess is not None:
            self._subprocess.close()
            self._subprocess = None

    def __enter__(self) -> AppleVisionTextJudge:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


class TrOCRTextJudge(_SubprocessTextJudge):
    """HuggingFace TrOCR handwritten text recognizer (baseline candidate)."""

    def __init__(
        self,
        *,
        model_id: str = "microsoft/trocr-base-handwritten",
        device: str = "auto",
        max_new_tokens: int = 64,
        local_files_only: bool = False,
        batch_size: int = 16,
        python_executable: str | Path | None = None,
        worker_script: str | Path | None = None,
        command: Sequence[str] | None = None,
        startup_timeout: float = 300.0,
        request_timeout: float = 300.0,
    ) -> None:
        extra_args = [
            "--model-id",
            model_id,
            "--device",
            device,
            "--max-new-tokens",
            str(max_new_tokens),
        ]
        if local_files_only:
            extra_args.append("--local-files-only")
        super().__init__(
            backend="trocr",
            name="trocr",
            python_executable=python_executable,
            worker_script=worker_script,
            command=command,
            extra_args=extra_args,
            batch_size=batch_size,
            startup_timeout=startup_timeout,
            request_timeout=request_timeout,
        )


class EasyOCRTextJudge(_SubprocessTextJudge):
    """EasyOCR Croatian (``hr``) text recognizer (baseline candidate)."""

    def __init__(
        self,
        *,
        languages: Sequence[str] = ("hr",),
        mode: str = "recognize",
        gpu: bool = True,
        batch_size: int = 16,
        python_executable: str | Path | None = None,
        worker_script: str | Path | None = None,
        command: Sequence[str] | None = None,
        startup_timeout: float = 300.0,
        request_timeout: float = 300.0,
    ) -> None:
        if mode not in ("recognize", "readtext"):
            raise ValueError(f"mode must be 'recognize' or 'readtext', got {mode!r}")
        extra_args = [
            "--languages",
            ",".join(languages),
            "--easyocr-mode",
            mode,
        ]
        if not gpu:
            extra_args.append("--cpu")
        super().__init__(
            backend="easyocr",
            name="easyocr",
            python_executable=python_executable,
            worker_script=worker_script,
            command=command,
            extra_args=extra_args,
            batch_size=batch_size,
            startup_timeout=startup_timeout,
            request_timeout=request_timeout,
        )


def build_text_judge(name: str, **kwargs: Any) -> TextJudge:
    """Instantiate a text judge by canonical short name."""
    key = name.strip().lower()
    if key in ("qwen3vl", "qwen-vl", "qwen"):
        return QwenVLTextJudge(**kwargs)
    if key in ("apple-vision", "vision"):
        return AppleVisionTextJudge(**kwargs)
    if key == "trocr":
        return TrOCRTextJudge(**kwargs)
    if key == "easyocr":
        return EasyOCRTextJudge(**kwargs)
    if key in ("fake", "fake-text"):
        return FakeTextJudge(**kwargs)
    raise ValueError(
        f"Unknown text judge {name!r}; expected one of: "
        "'qwen3vl', 'apple-vision', 'trocr', 'easyocr', 'fake'."
    )


def normalize_for_cer(text: str, *, fold_diacritics: bool = False) -> str:
    """Normalize whitespace and dash variants before computing text CER."""
    cleaned = (text or "").replace("–", "-").replace("—", "-").replace("−", "-")
    if fold_diacritics:
        cleaned = ascii_fold_text(cleaned)
    return " ".join(cleaned.strip().split())


def text_cer(reference: str, hypothesis: str, *, fold_diacritics: bool = False) -> float:
    """Compute character error rate between ``reference`` and ``hypothesis``."""
    ref = normalize_for_cer(reference, fold_diacritics=fold_diacritics)
    hyp = normalize_for_cer(hypothesis, fold_diacritics=fold_diacritics)
    return edit_distance_rate(ref, hyp)


@dataclass(frozen=True)
class DualReaderResult:
    """Outcome of a dual-reader acceptance check for one generated line."""

    accepted: bool
    primary_cer: float
    secondary_cer: float
    reason: str


def evaluate_dual_reader(
    reference: str,
    primary_pred: str,
    secondary_pred: str,
    *,
    primary_max_cer: float = 0.06,
    secondary_max_cer: float = 0.05,
    primary_fold_diacritics: bool = True,
    secondary_fold_diacritics: bool = False,
) -> DualReaderResult:
    """Decide whether a generated line passes both primary and secondary readers.

    Default thresholds reflect the calibration on Dataset B (60 zero-shot lines):
    both readers must stay within tight CER bounds (reducing false accepts by
    >2x compared to a single reader without requiring brittle byte-for-byte
    string equality across whitespace/punctuation).
    """
    p_cer = text_cer(reference, primary_pred, fold_diacritics=primary_fold_diacritics)
    s_cer = text_cer(reference, secondary_pred, fold_diacritics=secondary_fold_diacritics)
    p_ok = p_cer <= primary_max_cer
    s_ok = s_cer <= secondary_max_cer
    if p_ok and s_ok:
        return DualReaderResult(True, p_cer, s_cer, "both_passed")
    if not p_ok and not s_ok:
        return DualReaderResult(False, p_cer, s_cer, "both_failed")
    if not p_ok:
        return DualReaderResult(False, p_cer, s_cer, "primary_failed")
    return DualReaderResult(False, p_cer, s_cer, "secondary_failed")


_UNICODE_TO_LATEX: dict[str, str] = {
    "−": "-",
    "–": "-",
    "—": "-",
    "∗": "*",
    "≤": r"\le ",
    "≥": r"\ge ",
    "≠": r"\ne ",
    "±": r"\pm ",
    "×": r"\times ",
    "ħ": r"\hbar ",
    "Δ": r"\Delta ",
    "Ω": r"\Omega ",
    "α": r"\alpha ",
    "β": r"\beta ",
    "γ": r"\gamma ",
    "δ": r"\delta ",
    "ε": r"\epsilon ",
    "ϵ": r"\epsilon ",
    "θ": r"\theta ",
    "ϑ": r"\theta ",
    "λ": r"\lambda ",
    "μ": r"\mu ",
    "ξ": r"\xi ",
    "π": r"\pi ",
    "ρ": r"\rho ",
    "ϱ": r"\rho ",
    "σ": r"\sigma ",
    "τ": r"\tau ",
    "φ": r"\phi ",
    "ϕ": r"\phi ",
    "ψ": r"\psi ",
    "Ψ": r"\Psi ",
    "ω": r"\omega ",
    "′": r"\prime ",
    "∀": r"\forall ",
    "∂": r"\partial ",
    "∃": r"\exists ",
    "∈": r"\in ",
    "∑": r"\sum ",
    "∞": r"\infty ",
    "∫": r"\int ",
    "∼": r"\sim ",
    "≈": r"\approx ",
    "⊥": r"\perp ",
    "⟨": r"\langle ",
    "⟩": r"\rangle ",
    "⊂": r"\subset ",
    "∩": r"\cap ",
    "∪": r"\cup ",
    "→": r"\to ",
}


def qwen_glyph_to_latex(pred: str, *, target_latex: str = "") -> str:
    """Convert raw Qwen3-VL math/symbol transcription (Unicode or LaTeX) into LaTeX tokens."""
    s = (pred or "").strip()
    if not s:
        return ""
    s = s.strip("`").strip()
    if s.startswith("$$") and s.endswith("$$") and len(s) >= 4:
        s = s[2:-2].strip()
    elif s.startswith("$") and s.endswith("$") and len(s) >= 2:
        s = s[1:-1].strip()
    elif s.startswith(r"\(") and s.endswith(r"\)") and len(s) >= 4:
        s = s[2:-2].strip()
    if target_latex == r"\prime":
        s = s.replace("'", r"\prime ")
    if target_latex == "l":
        s = s.replace("ℓ", "l")
    elif "ℓ" in s:
        s = s.replace("ℓ", r" \ell ")
    out_parts: list[str] = []
    for ch in s:
        mapped = _UNICODE_TO_LATEX.get(ch)
        if mapped is not None:
            out_parts.append(" " + mapped)
        else:
            out_parts.append(ch)
    joined = "".join(out_parts)
    # Normalize backslash-braces only when target expects set braces.
    if target_latex in (r"\{", r"\}"):
        joined = re.sub(r"(?<!\\)\{", r"\\{", joined)
        joined = re.sub(r"(?<!\\)\}", r"\\}", joined)
    return " ".join(joined.split())


__all__ = [
    "AppleVisionTextJudge",
    "DEFAULT_QWEN_GLYPH_PROMPT",
    "DEFAULT_QWEN_LINE_PROMPT",
    "DualReaderResult",
    "EasyOCRTextJudge",
    "FakeTextJudge",
    "QWEN_RASTER_CFG",
    "QWEN_RASTER_NAME",
    "QwenVLTextJudge",
    "TextJudge",
    "TextJudgeError",
    "TrOCRTextJudge",
    "VISION_RASTER_CFG",
    "VISION_RASTER_NAME",
    "apple_vision_available",
    "build_text_judge",
    "default_reader_python",
    "default_text_worker_script",
    "evaluate_dual_reader",
    "normalize_for_cer",
    "qwen_glyph_to_latex",
    "qwen_vl_available",
    "raster_cfg_fingerprint",
    "reader_env_available",
    "text_cer",
]
