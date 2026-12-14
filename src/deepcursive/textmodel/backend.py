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
    recognized_text: str | None = None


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
    recognized_text: str | None = None
    second_reader_reads: dict[str, str] = field(default_factory=dict)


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

    @property
    def recognizer_known_chars(self) -> set[str]:
        return self._known

    @property
    def device(self) -> str:
        return "cpu"

    @property
    def supports_second_reader(self) -> bool:
        return False

    @property
    def default_x_height(self) -> float:
        return 0.42

    @property
    def x_height_bounds(self) -> tuple[float, float]:
        return (0.16, 0.60)

    @property
    def default_units_per_char(self) -> float:
        return 0.48

    def estimate_model_width(self, text: str) -> float:
        spaces = text.count(" ")
        non_spaces = len(text) - spaces
        return non_spaces * 0.48 + spaces * 0.40

    @property
    def model_version(self) -> str:
        return f"fake:pts={self._pts_per_char}:vocab={len(self._known)}"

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
            recognized_text=clean,
        )


TEXT_DEVICE_CHOICES: tuple[str, ...] = ("auto", "mps", "cpu")
DEFAULT_TEXT_DEVICE = "auto"

_MPS_PROBE_RESULT: bool | None = None


def _probe_mps(torch_mod) -> bool:
    """Verify that PyTorch MPS works for packed bidirectional GRU (used by Scrawler)."""
    global _MPS_PROBE_RESULT
    if _MPS_PROBE_RESULT is not None:
        return _MPS_PROBE_RESULT
    try:
        if not (hasattr(torch_mod.backends, "mps") and torch_mod.backends.mps.is_available()):
            _MPS_PROBE_RESULT = False
            return False
        import torch.nn as nn

        x = torch_mod.zeros((2, 4, 8), device="mps", dtype=torch_mod.float32)
        lens = torch_mod.tensor([4, 3], dtype=torch_mod.long)
        gru = nn.GRU(8, 8, batch_first=True, bidirectional=True).to("mps")
        with torch_mod.no_grad():
            packed = nn.utils.rnn.pack_padded_sequence(x, lens, batch_first=True, enforce_sorted=False)
            out, _ = gru(packed)
            out, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True, total_length=4)
        _ = float(out[0, 0, 0].cpu().item())
        _MPS_PROBE_RESULT = True
    except Exception:  # noqa: BLE001
        _MPS_PROBE_RESULT = False
    return _MPS_PROBE_RESULT


class TextBackendUnavailableError(RuntimeError):
    """The connected-text model cannot be loaded (no Scrawler checkout, weights or PyTorch)."""


INSTALL_HINT = "install it with './scripts/setup.sh --with-scrawler --with-model'"


def enable_mps_fallback_for_process(device: str = DEFAULT_TEXT_DEVICE) -> bool:
    """Enable ``PYTORCH_ENABLE_MPS_FALLBACK=1`` for the entire process when MPS may be used.

    PyTorch reads ``PYTORCH_ENABLE_MPS_FALLBACK`` once when registering its MPS
    dispatcher, so this flag is inherently process-wide and cannot be scoped to
    individual calls. Call this *before* the first ``import torch`` whenever
    ``--text-engine model`` targets MPS (``device`` in ``("auto", "mps")`` on
    macOS, or explicit ``device == "mps"``). Other models in the same process
    (such as the formula :class:`~deepcursive.engines.model.ModelEngine`) still
    select their own explicitly requested device (defaulting to ``cpu``).

    Returns ``True`` if ``PYTORCH_ENABLE_MPS_FALLBACK`` is enabled.
    """
    if device not in ("auto", "mps"):
        return False
    if device == "auto" and sys.platform != "darwin":
        return False
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    return os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") == "1"


def resolve_text_device(device: str = DEFAULT_TEXT_DEVICE) -> str:
    """Resolve ``--text-device`` (``auto``, ``mps``, ``cpu``, or ``cuda``) to an active PyTorch device.

    When ``device`` may use MPS (``"auto"`` on macOS or ``"mps"``), sets
    ``PYTORCH_ENABLE_MPS_FALLBACK=1`` for the process before importing PyTorch
    so Scrawler's packed bidirectional GRU ops can fall back when needed.
    """
    if device == "cuda":
        import torch

        if torch.cuda.is_available():
            return "cuda"
        raise RuntimeError("PyTorch CUDA device requested (--device cuda) but CUDA is unavailable")
    if device not in TEXT_DEVICE_CHOICES:
        raise ValueError(f"text device must be one of {TEXT_DEVICE_CHOICES}, got {device!r}")
    if device == "cpu":
        return "cpu"
    enable_mps_fallback_for_process(device)
    import torch

    if _probe_mps(torch):
        return "mps"
    if device == "mps":
        raise RuntimeError(
            "PyTorch MPS device requested (--text-device mps) but MPS is unavailable or failed probe"
        )
    return "cpu"


def _sync_scrawler_device(device: str, torch_mod) -> None:
    """Keep already-imported ``scrawler.*`` module globals aligned with ``device``."""
    common = sys.modules.get("scrawler.common")
    if common is None or getattr(common, "DEVICE", None) == device:
        return
    common.DEVICE = device
    common.AMP = device == "cuda"
    for mod_name in ("scrawler.text_model", "scrawler.style_encoder", "scrawler.site_model"):
        mod = sys.modules.get(mod_name)
        if mod is None:
            continue
        if hasattr(mod, "DEVICE"):
            mod.DEVICE = device
        if hasattr(mod, "AMP"):
            mod.AMP = device == "cuda"
        if hasattr(mod, "ALPHA_BAR") and hasattr(mod.ALPHA_BAR, "to"):
            mod.ALPHA_BAR = mod.ALPHA_BAR.to(device)


def default_scrawler_dir() -> Path:
    env = os.environ.get("SCRAWLER_DIR")
    if env:
        return Path(env).expanduser()
    return data_dir() / "ext" / "Scrawler-open"


class ScrawlerBackend:
    """Wrapper around ``Levos06/Scrawler-open`` ``SiteModel('bilingual')``.

    Defaults to ``device='auto'`` (MPS when available and verified, else CPU)
    and supports loading a fine-tuned ``SiteDenoiser`` (and optional expanded
    vocabulary / ``Planner``) checkpoint produced by ``scripts/finetune_text.py``.
    """

    def __init__(
        self,
        *,
        scrawler_dir: Path | str | None = None,
        kind: str = "bilingual",
        device: str = DEFAULT_TEXT_DEVICE,
        checkpoint: Path | str | None = None,
    ) -> None:
        self.scrawler_dir = Path(scrawler_dir) if scrawler_dir is not None else default_scrawler_dir()
        if not self.scrawler_dir.is_dir():
            raise TextBackendUnavailableError(
                f"connected-text model unavailable: Scrawler-open directory not found at {self.scrawler_dir}; "
                + INSTALL_HINT
            )
        resolved_device = resolve_text_device(device)
        os.environ["SCRAWLER_DEVICE"] = resolved_device
        s_dir = str(self.scrawler_dir)
        if s_dir not in sys.path:
            sys.path.insert(0, s_dir)

        try:
            import torch

            _sync_scrawler_device(resolved_device, torch)
            from scrawler.site_model import SiteDenoiser, SiteModel
            from scrawler.text_model import Planner
        except ImportError as exc:
            raise TextBackendUnavailableError(
                f"connected-text model unavailable: {exc}; " + INSTALL_HINT
            ) from exc

        _sync_scrawler_device(resolved_device, torch)
        self._torch = torch
        self.device = resolved_device
        self.kind = kind
        self._checkpoint_tag = "stock"
        try:
            self.model = SiteModel(kind)
        except SystemExit as exc:  # scrawler.common.load_checkpoint exits on a missing weight file
            raise TextBackendUnavailableError(
                f"connected-text model unavailable: Scrawler weights missing in {self.scrawler_dir} ({exc}); "
                + INSTALL_HINT
            ) from None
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

        ckpt_path = Path(checkpoint)
        ckpt = torch.load(str(ckpt_path), map_location=self.device, weights_only=True)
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
        try:
            st = ckpt_path.stat()
            self._checkpoint_tag = f"ckpt:{ckpt_path.name}:{st.st_size}:{int(st.st_mtime)}"
        except OSError:
            self._checkpoint_tag = f"ckpt:{ckpt_path.name}"
        self._ref_cache.clear()

    @property
    def case_body_height(self) -> float:
        """Body height of this model's lowercase letters in the case-geometry measure (model units)."""
        return SCRAWLER_CASE_BODY_HEIGHT

    @property
    def known_chars(self) -> set[str]:
        return set(self.model.stoi.keys())

    @property
    def recognizer_known_chars(self) -> set[str]:
        rec = self.model.recognisers.get("any")
        if rec is not None and hasattr(rec, "out") and hasattr(rec.out, "out_features"):
            n = min(int(rec.out.out_features), len(self.model.itos))
            return set(self.model.itos[:n])
        return set(self.model.stoi.keys())

    @property
    def model_version(self) -> str:
        return f"scrawler:{self.kind}:{self._checkpoint_tag}"

    def plan_durations(self, text: str, ref_deltas: np.ndarray, ref_text: str = "") -> tuple[str, list[int]]:
        """Predict per-character point counts using the lightweight planner (~1 ms)."""
        ref = self.reference(ref_deltas, ref_text)
        clean = self.model.clean(text)
        if not clean:
            return "", []
        durs = [max(1, int(round(d * ref["spread"]))) for d in self.model._durations(clean, ref["semb"])]
        return clean, durs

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
        target_slant: float | None = None,
        early_exit: bool = True,
        mini_batch: int = 2,
    ) -> RawGeneration:
        """Generate one cursive line, optionally stopping as soon as a mini-batch passes strictly."""
        from scrawler.site_model import CER_SLACK

        n_att = max(1, int(attempts))
        step_size = max(1, min(n_att, int(mini_batch))) if early_exit else n_att
        if step_size >= n_att:
            return self._generate_batch_core(
                [(text, int(seed))],
                ref_deltas,
                ref_text=ref_text,
                attempts=n_att,
                target_slant=target_slant,
            )[0]

        all_lines: list[np.ndarray] = []
        all_hyps: list[str] = []
        all_cers: list[float] = []
        all_coss: list[float] = []
        rendered_text = ""
        durations: list[int] = []
        done = 0
        chunk_idx = 0
        while done < n_att:
            cur_att = min(step_size, n_att - done)
            cur_seed = (int(seed) + chunk_idx * 1_000_003) & 0x7FFFFFFF
            raw = self._generate_batch_core(
                [(text, cur_seed)],
                ref_deltas,
                ref_text=ref_text,
                attempts=cur_att,
                target_slant=target_slant,
            )[0]
            rendered_text = raw.rendered_text
            durations = raw.durations
            all_lines.append(raw.deltas)
            all_hyps.append(raw.recognized_text or "")
            all_cers.append(float(raw.cer) if raw.cer is not None else 1.0)
            all_coss.append(float(raw.cos) if raw.cos is not None else 0.0)
            done += cur_att
            chunk_idx += 1
            if _is_strict_match(
                rendered_text,
                raw.recognized_text or "",
                raw.cer,
                deltas=raw.deltas,
                durations=durations,
            ):
                return RawGeneration(
                    deltas=raw.deltas,
                    rendered_text=rendered_text,
                    durations=durations,
                    cer=raw.cer,
                    cos=raw.cos,
                    attempt_cers=list(all_cers),
                    attempt_cos=list(all_coss),
                    recognized_text=raw.recognized_text,
                )

        cers_arr = np.asarray(all_cers, dtype=np.float32)
        coss_arr = np.asarray(all_coss, dtype=np.float32)
        pick = _pick_best_attempt(
            rendered_text,
            all_hyps,
            cers_arr,
            coss_arr,
            CER_SLACK,
            lines=all_lines,
            durations=durations,
            target_slant=target_slant,
        )
        return RawGeneration(
            deltas=all_lines[pick],
            rendered_text=rendered_text,
            durations=durations,
            cer=float(cers_arr[pick]),
            cos=float(coss_arr[pick]),
            attempt_cers=list(all_cers),
            attempt_cos=list(all_coss),
            recognized_text=all_hyps[pick],
        )

    def generate_batch(
        self,
        items: Sequence[tuple[str, int]],
        ref_deltas: np.ndarray,
        ref_text: str = "",
        *,
        attempts: int = 1,
        target_slant: float | None = None,
    ) -> list[RawGeneration]:
        """Generate multiple ``(text, seed)`` lines in one padded denoiser batch.

        Using a single padded forward pass amortizes linear/GRU weight reads on
        CPU and GPU (MPS). Per-item random noise uses an independent CPU
        ``torch.Generator`` seeded with each item's ``seed``, keeping outputs
        deterministic and independent of batch ordering.
        """
        if not items:
            return []
        return self._generate_batch_core(
            items,
            ref_deltas,
            ref_text=ref_text,
            attempts=attempts,
            target_slant=target_slant,
        )

    def _generate_batch_core(
        self,
        items: Sequence[tuple[str, int]],
        ref_deltas: np.ndarray,
        ref_text: str = "",
        *,
        attempts: int = 1,
        target_slant: float | None = None,
    ) -> list[RawGeneration]:
        return self._generate_batch_core_inner(
            items,
            ref_deltas,
            ref_text=ref_text,
            attempts=attempts,
            target_slant=target_slant,
        )

    def _generate_batch_core_inner(
        self,
        items: Sequence[tuple[str, int]],
        ref_deltas: np.ndarray,
        ref_text: str = "",
        *,
        attempts: int = 1,
        target_slant: float | None = None,
    ) -> list[RawGeneration]:
        torch = self._torch
        from scrawler.common import AMP, DEVICE
        from scrawler.site_model import CER_SLACK, FIRST_LETTER_PREFIX, _edit_rate, is_russian
        from scrawler.text_model import (
            ADVANCE,
            ALPHA_BAR,
            GUIDANCE,
            MAX_POINTS,
            NOISE_STEPS,
            SAMPLE_STEPS,
            SCALE_X,
            SCALE_Y,
            _plan,
        )

        m = self.model
        ref = self.reference(ref_deltas, ref_text)
        n_att = max(1, int(attempts))

        cleaned: list[str] = []
        all_ids: list[list[int]] = []
        all_durs: list[list[int]] = []
        plans: list[tuple] = []
        lengths: list[int] = []
        for txt, _ in items:
            c = m.clean(txt)
            if not c:
                raise ValueError("no characters the model knows")
            ids = [m.stoi[ch] for ch in c]
            durs = [max(1, int(round(d * ref["spread"]))) for d in m._durations(c, ref["semb"])]
            if m.kind == "bilingual" and c[0].isupper() and is_russian(c[0]):
                inside = m._durations(FIRST_LETTER_PREFIX + c, ref["semb"])[len(FIRST_LETTER_PREFIX)]
                durs[0] = min(durs[0], max(1, int(round(max(1, inside) * ref["spread"]))))
            length = sum(durs)
            if length > MAX_POINTS:
                raise ValueError(
                    f"the line is too long: {length} pen points, the model takes {MAX_POINTS}. Shorten the text."
                )
            cleaned.append(c)
            all_ids.append(ids)
            all_durs.append(durs)
            plans.append(_plan(ids, durs))
            lengths.append(length)

        max_len = max(lengths)
        B = len(items) * n_att
        cond = {k: torch.zeros(B, max_len, dtype=torch.long, device=DEVICE) for k in ("char", "prev", "next", "phase")}
        cond.update(
            progress=torch.zeros(B, max_len, device=DEVICE),
            duration=torch.zeros(B, max_len, device=DEVICE),
            mask=torch.zeros(B, max_len, device=DEVICE),
        )
        z_rows = []
        for idx, (plan, length, (_, seed)) in enumerate(zip(plans, lengths, items)):
            gen = torch.Generator().manual_seed(int(seed))
            z_item = torch.randn(n_att, length, 3, generator=gen)
            for a in range(n_att):
                row = idx * n_att + a
                for key, vals in zip(("char", "prev", "next", "phase", "progress", "duration"), plan):
                    cond[key][row, :length] = torch.tensor(vals, dtype=cond[key].dtype, device=DEVICE)
                cond["mask"][row, :length] = 1.0
                zi = torch.zeros(max_len, 3)
                zi[:length] = z_item[a]
                z_rows.append(zi)

        dropped = {
            k: (torch.where(cond["mask"] > 0, torch.full_like(v, m.null_token), v) if k in ("char", "prev", "next") else v)
            for k, v in cond.items()
        }
        cond2 = {k: torch.cat([cond[k], dropped[k]], 0) for k in cond}
        style2 = ref["style"].expand(2 * B, -1)
        keys2 = ref["keys"].expand(2 * B, -1, -1)

        mask = cond["mask"][..., None]
        z = torch.stack(z_rows, 0).to(DEVICE) * mask
        self_cond = torch.zeros_like(z)
        steps = np.linspace(NOISE_STEPS - 1, 0, SAMPLE_STEPS).round().astype(int)
        with torch.no_grad():
            for k, t in enumerate(steps):
                tt = torch.full((2 * B,), int(t), device=DEVICE, dtype=torch.long)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=AMP):
                    xy, pen = m.net(
                        torch.cat([z, z], 0),
                        tt,
                        cond2,
                        style2,
                        torch.cat([self_cond, self_cond], 0),
                        keys2,
                    )
                xy = xy[B:] + GUIDANCE * (xy[:B] - xy[B:])
                pen = pen[B:] + GUIDANCE * (pen[:B] - pen[B:])
                x0 = torch.cat([xy.float(), torch.tanh(pen.float() / 2)[..., None]], -1) * mask
                self_cond = x0
                if k == len(steps) - 1:
                    break
                a, a_next = ALPHA_BAR[t], ALPHA_BAR[steps[k + 1]]
                eps = (z - a.sqrt() * x0) / (1 - a).sqrt()
                z = (a_next.sqrt() * x0 + (1 - a_next).sqrt() * eps) * mask

            index = torch.arange(max_len, device=DEVICE, dtype=torch.float32)[None]
            points = torch.stack([x0[..., 0] * SCALE_X + ADVANCE * index, x0[..., 1] * SCALE_Y], -1).cpu().numpy()
            pen_up = (pen.float() > 0.0).float().cpu().numpy()

        results: list[RawGeneration] = []
        for idx, (c, ids, durs, length) in enumerate(zip(cleaned, all_ids, all_durs, lengths)):
            att_lines: list[np.ndarray] = []
            for a in range(n_att):
                row = idx * n_att + a
                d = np.zeros((length, 3), np.float32)
                d[1:, :2] = np.diff(points[row, :length], axis=0)
                d[:, 2] = pen_up[row, :length]
                d[-1, 2] = 1
                att_lines.append(d)
            reads = m._read(att_lines, m._recogniser(c))
            hyps = ["".join(s for s in (m.itos[i] for i in r) if len(s) == 1) for r in reads]
            cers = np.array([_edit_rate(ids, h) for h in reads], np.float32)
            coss = np.array([float(m._embed(q) @ ref["embedding"]) for q in att_lines], np.float32)
            pick = _pick_best_attempt(
                c,
                hyps,
                cers,
                coss,
                CER_SLACK,
                lines=att_lines,
                durations=durs,
                target_slant=target_slant,
            )
            hyp = hyps[pick]
            results.append(
                RawGeneration(
                    deltas=att_lines[pick],
                    rendered_text=c,
                    durations=durs,
                    cer=float(cers[pick]),
                    cos=float(coss[pick]),
                    attempt_cers=[float(v) for v in cers],
                    attempt_cos=[float(v) for v in coss],
                    recognized_text=hyp,
                )
            )
        return results


#: Letters whose handwritten uppercase and lowercase shapes are visually identical.
AMBIGUOUS_CASE_CHARS: frozenset[str] = frozenset("cosvwxzčćšžCOSVWXZČĆŠŽ")

#: Lowercase body-only letters (no ascenders or descenders) used for x-height reference.
LOWERCASE_BODY_CHARS: frozenset[str] = frozenset("acemnorsuvwxz")

#: Letters that sit on the baseline (no descender); their bottoms give the segment baseline.
_CASE_BASELINE_CHARS: frozenset[str] = frozenset(
    "abcdefhiklmnorstuvwxzABCDEFGHIJKLMNOPRSTUVWXZ0123456789čćšžđČĆŠŽĐ"
)

#: Calibrated bounds on ``AmbiguousLetterMeasure.rise`` (height of a letter's top above
#: the baseline over the segment's lowercase body height); see
#: ``scripts/calibrate_case_geometry.py``. A lowercase target must not rise above
#: ``AMBIGUOUS_LOWER_MAX_RATIO`` and an uppercase target must rise at least
#: ``AMBIGUOUS_UPPER_MIN_RATIO``.
AMBIGUOUS_UPPER_MIN_RATIO: float = 1.35
AMBIGUOUS_LOWER_MAX_RATIO: float = 1.65
#: Reference body letters needed before the segment's own body height is trusted alone.
AMBIGUOUS_MIN_REF_CHARS: int = 3
#: Weight (in reference letters) of the prior body height when fewer than
#: ``AMBIGUOUS_MIN_REF_CHARS`` reference letters exist.
AMBIGUOUS_PRIOR_WEIGHT: float = 2.0
#: Lowercase body height (``baseline - top`` of body letters, model units) the Scrawler
#: model writes in short segments (median 0.375 for 1-12 characters, 0.29 for 20+;
#: calibration of 2026-12-14); prior for the case check on segments with fewer than
#: ``AMBIGUOUS_MIN_REF_CHARS`` reference letters.
SCRAWLER_CASE_BODY_HEIGHT: float = 0.36


def fold_ambiguous_case(text: str) -> str:
    """Lowercase only letters with identical upper/lower handwritten shapes (c/o/s/v/w/x/z + č/ć/š/ž)."""
    return "".join(ch.lower() if ch in AMBIGUOUS_CASE_CHARS else ch for ch in text)


def _slice_ink_height(ys: np.ndarray) -> float:
    if len(ys) < 2:
        return 0.0
    if len(ys) >= 5:
        return float(np.percentile(ys, 95) - np.percentile(ys, 5))
    return float(ys.max() - ys.min())


def _slice_top(ys: np.ndarray) -> float:
    return float(np.percentile(ys, 5)) if len(ys) >= 5 else float(ys.min())


def _slice_bottom(ys: np.ndarray) -> float:
    return float(np.percentile(ys, 92)) if len(ys) >= 5 else float(ys.max())


def _collapsed_index_map(text: str) -> tuple[str, list[int]]:
    """Collapse whitespace like ``' '.join(text.split())`` while keeping original char indices."""
    norm = text.replace("\u00a0", " ")
    chars: list[str] = []
    indices: list[int] = []
    in_space = True
    for i, ch in enumerate(norm):
        if ch.isspace():
            if not in_space and chars:
                chars.append(" ")
                indices.append(i)
                in_space = True
        else:
            chars.append(ch)
            indices.append(i)
            in_space = False
    if chars and chars[-1] == " ":
        chars.pop()
        indices.pop()
    return "".join(chars), indices


@dataclass(frozen=True)
class AmbiguousLetterMeasure:
    """Geometry of one same-shape ambiguous letter relative to its segment.

    ``rise`` (the measure the check uses) is the height of the letter's top
    (5th percentile of its points) above the segment baseline, over the
    segment's lowercase body height; descending loops and the low ends of
    connecting strokes do not count. ``full`` is the letter's whole ink height
    over the median ink height of the reference letters (the measure used
    before calibration; kept for diagnostics). ``n_ref`` counts the reference
    letters (lowercase body letters that are not checked themselves); with
    fewer than ``AMBIGUOUS_MIN_REF_CHARS`` the body height is shrunk towards a
    prior, see :func:`measure_ambiguous_letters`. ``body`` is the body height
    used, in model units.
    """

    index: int
    char: str
    is_upper: bool
    rise: float
    full: float
    n_ref: int
    body: float


def _shrink(values: Sequence[float], prior: float, min_count: int, weight: float) -> float:
    """Median of ``values``; with fewer than ``min_count`` values, a weighted mean with ``prior``."""
    if len(values) >= min_count:
        return float(np.median(values))
    if not values:
        return float(prior)
    n = float(len(values))
    return float((n * float(np.median(values)) + weight * float(prior)) / (n + weight))


def measure_ambiguous_letters(
    deltas: np.ndarray,
    rendered_text: str,
    durations: Sequence[int],
    target_text: str,
    *,
    recognizer_known_chars: set[str] | None = None,
    style_x_height: float = 0.255,
    body_prior: float | None = None,
    min_ref_chars: int = AMBIGUOUS_MIN_REF_CHARS,
    prior_weight: float = AMBIGUOUS_PRIOR_WEIGHT,
) -> list[AmbiguousLetterMeasure] | None:
    """Measure every target letter in ``AMBIGUOUS_CASE_CHARS``; ``None`` if the data is unusable.

    Baseline: median bottom (92nd percentile) of the segment's unchecked
    letters that sit on the baseline (all letters if every one is checked).
    Body height: median of ``baseline - top`` over the reference letters
    (``LOWERCASE_BODY_CHARS`` that are not ambiguous and not checked). With
    fewer than ``min_ref_chars`` reference letters, the available ones are
    averaged with ``body_prior`` counted as ``prior_weight`` letters.

    ``body_prior`` must be in the units of this measure (the backend's
    ``case_body_height``); without it ``style_x_height`` is used. The engine's
    layout x-height is *not* a good prior for Scrawler: it starts at
    ``DEFAULT_STYLE_X_HEIGHT`` (0.255) and is clipped to at most 0.34, while
    the stock model writes short segments (the only ones that need a prior)
    with a body about 0.37 high in this measure (long lines about 0.30), so
    every letter of a short word looked 1.4-1.5x too tall.
    """
    tgt_collapsed, _ = _collapsed_index_map(target_text)
    tgt_folded, _ = fold_croatian(tgt_collapsed, known_chars=recognizer_known_chars)
    rend_collapsed, rend_idx_map = _collapsed_index_map(rendered_text)
    if len(rend_collapsed) != len(tgt_folded):
        return None

    to_check: list[tuple[int, str]] = [
        (rend_idx_map[i], tch) for i, tch in enumerate(tgt_folded) if tch in AMBIGUOUS_CASE_CHARS
    ]
    if not to_check:
        return []

    arr = np.asarray(deltas, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] < 2:
        return None
    if not durations or len(durations) != len(rendered_text):
        return None

    pts = np.cumsum(arr[:, :2], axis=0)
    starts = np.cumsum([0] + [max(1, int(d)) for d in durations])
    checked = {ri for ri, _ in to_check}

    def ys_of(i: int) -> np.ndarray | None:
        p0 = int(starts[i])
        p1 = min(int(starts[i + 1]), len(pts))
        return pts[p0:p1, 1] if p1 > p0 + 1 else None

    bottoms: list[float] = []
    checked_bottoms: list[float] = []
    refs: list[tuple[float, float]] = []  # (top, ink height)
    for i, ch in enumerate(rendered_text):
        ys = ys_of(i)
        if ys is None:
            continue
        if i in checked:
            checked_bottoms.append(_slice_bottom(ys))
            continue
        if ch in _CASE_BASELINE_CHARS:
            bottoms.append(_slice_bottom(ys))
        if ch in LOWERCASE_BODY_CHARS and ch not in AMBIGUOUS_CASE_CHARS:
            h = _slice_ink_height(ys)
            if h > 1e-4:
                refs.append((_slice_top(ys), h))

    if bottoms:
        baseline = float(np.median(bottoms))
    elif checked_bottoms:
        baseline = float(np.median(checked_bottoms))
    else:
        return None

    prior = float(body_prior if body_prior is not None else style_x_height)
    if not (np.isfinite(prior) and prior > 1e-4):
        return None
    body = _shrink([baseline - top for top, _ in refs], prior, min_ref_chars, prior_weight)
    # ``full`` is diagnostic only; its reference falls back on the same prior.
    ref_h = _shrink([h for _, h in refs], prior, min_ref_chars, prior_weight)
    if not (np.isfinite(body) and body > 1e-4 and np.isfinite(ref_h) and ref_h > 1e-4):
        return None

    out: list[AmbiguousLetterMeasure] = []
    for ri, tch in to_check:
        ys = ys_of(ri)
        if ys is None:
            return None
        out.append(
            AmbiguousLetterMeasure(
                index=ri,
                char=tch,
                is_upper=tch.isupper(),
                rise=(baseline - _slice_top(ys)) / body,
                full=_slice_ink_height(ys) / ref_h,
                n_ref=len(refs),
                body=body,
            )
        )
    return out


def check_ambiguous_case_geometry(
    deltas: np.ndarray,
    rendered_text: str,
    durations: Sequence[int],
    target_text: str,
    hyp: str = "",
    *,
    recognizer_known_chars: set[str] | None = None,
    style_x_height: float = 0.255,
    body_prior: float | None = None,
    upper_min_ratio: float = AMBIGUOUS_UPPER_MIN_RATIO,
    lower_max_ratio: float = AMBIGUOUS_LOWER_MAX_RATIO,
    min_ref_chars: int = AMBIGUOUS_MIN_REF_CHARS,
) -> tuple[bool, str]:
    """Verify the case of same-shape ambiguous letters (``c o s v w x z č ć š ž``) by height.

    Every target letter in ``AMBIGUOUS_CASE_CHARS`` is checked whatever the
    recognizer read: an uppercase target needs ``rise >= upper_min_ratio`` and
    a lowercase target ``rise <= lower_max_ratio`` (see
    :class:`AmbiguousLetterMeasure` and :func:`measure_ambiguous_letters`).
    The bounds come from ``scripts/calibrate_case_geometry.py``; between them
    lies a dead zone where neither case is clearly written. A lowercase target
    in the dead zone (``rise > upper_min_ratio``) that the recognizer ``hyp``
    reads as a capital is rejected too (2.4 % -> 3.2 % false rejections in
    calibration). The reverse tie-break is not used: the recognizer reads
    about one capital in five as lowercase, so it would reject ~10 % of
    correct capitals.
    """
    measures = measure_ambiguous_letters(
        deltas,
        rendered_text,
        durations,
        target_text,
        recognizer_known_chars=recognizer_known_chars,
        style_x_height=style_x_height,
        body_prior=body_prior,
        min_ref_chars=min_ref_chars,
    )
    if measures is None:
        return False, "case_geometry"
    hyp_case = _hyp_case_by_index(rendered_text, hyp)
    for m in measures:
        if m.is_upper and m.rise < upper_min_ratio:
            return False, "case_geometry"
        if not m.is_upper and m.rise > lower_max_ratio:
            return False, "case_geometry"
        if not m.is_upper and m.rise > upper_min_ratio and hyp_case.get(m.index) is True:
            return False, "case_geometry"
    return True, ""


def _hyp_case_by_index(rendered_text: str, hyp: str) -> dict[int, bool]:
    """Map rendered-text indices to ``isupper()`` of the recognized letter (empty if unaligned)."""
    rend_collapsed, rend_idx_map = _collapsed_index_map(rendered_text)
    hyp_collapsed = " ".join(hyp.split())
    if not hyp_collapsed or len(hyp_collapsed) != len(rend_collapsed):
        return {}
    return {ri: hc.isupper() for ri, hc in zip(rend_idx_map, hyp_collapsed) if hc.isalpha()}


def _is_strict_match(
    target: str,
    hyp: str,
    cer: float | None,
    *,
    deltas: np.ndarray | None = None,
    durations: Sequence[int] | None = None,
    style_x_height: float = 0.255,
    body_prior: float | None = SCRAWLER_CASE_BODY_HEIGHT,
) -> bool:
    """Return True if ``hyp`` matches ``target`` with exact case except verified same-shape letters.

    Used by :class:`ScrawlerBackend` to pick among its own attempts, so the
    case check gets Scrawler's ``case_body_height`` prior by default.
    """
    tgt_collapsed = " ".join(target.split())
    hyp_collapsed = " ".join(hyp.split())
    if fold_ambiguous_case(hyp_collapsed) != fold_ambiguous_case(tgt_collapsed):
        return False
    tgt_dp = "".join(ch for ch in target if ch.isdigit() or (not ch.isalpha() and not ch.isspace()))
    hyp_dp = "".join(ch for ch in hyp if ch.isdigit() or (not ch.isalpha() and not ch.isspace()))
    if hyp_dp != tgt_dp:
        return False
    if deltas is not None and durations is not None:
        ok, _ = check_ambiguous_case_geometry(
            deltas,
            target,
            durations,
            target,
            hyp,
            style_x_height=style_x_height,
            body_prior=body_prior,
        )
        if not ok:
            return False
    return True


def _delta_slant_deg(deltas: np.ndarray) -> float | None:
    """Estimate slant angle (deg, + = right lean) of a model ``(N, 3)`` delta line."""
    strokes = deltas_to_strokes(deltas)
    angles: list[np.ndarray] = []
    for s in strokes:
        if len(s) < 2:
            continue
        d = np.diff(s, axis=0)
        dx, dy = d[:, 0], d[:, 1]
        seg = np.hypot(dx, dy)
        vert = (np.abs(dy) > 1.5 * np.abs(dx)) & (seg > 0.015)
        if vert.any():
            ang = np.degrees(np.arctan2(-dx[vert] * np.sign(dy[vert]), np.abs(dy[vert])))
            angles.append(ang)
    if not angles:
        return None
    cat = np.concatenate(angles)
    if len(cat) < 4:
        return None
    return float(np.median(cat))


def _style_score(
    cos: float,
    deltas: np.ndarray | None,
    target_slant: float | None,
    *,
    is_exact: bool = True,
) -> float:
    """Combined style closeness score: Scrawler ``cos`` minus slant deviation penalty."""
    score = float(cos)
    if not is_exact:
        score -= 0.03
    if target_slant is not None and deltas is not None:
        sl = _delta_slant_deg(deltas)
        if sl is not None:
            score -= 0.012 * abs(sl - float(target_slant))
    return score


def _pick_best_attempt(
    target: str,
    hyps: Sequence[str],
    cers: np.ndarray,
    coss: np.ndarray,
    cer_slack: float,
    *,
    lines: Sequence[np.ndarray] | None = None,
    durations: Sequence[int] | None = None,
    target_slant: float | None = None,
    style_x_height: float = 0.255,
) -> int:
    """Prefer strict-matching attempts; rank passing candidates by style ``cos`` and target slant."""
    passing = [
        idx
        for idx, h in enumerate(hyps)
        if _is_strict_match(
            target,
            h,
            float(cers[idx]),
            deltas=lines[idx] if lines is not None else None,
            durations=durations,
            style_x_height=style_x_height,
        )
    ]
    if passing:
        return int(
            max(
                passing,
                key=lambda idx: _style_score(
                    float(coss[idx]),
                    lines[idx] if lines is not None else None,
                    target_slant,
                    is_exact=(float(cers[idx]) == 0.0),
                ),
            )
        )

    legible = np.flatnonzero(cers <= cers.min() + cer_slack)
    return int(
        max(
            (int(i) for i in legible),
            key=lambda idx: _style_score(
                float(coss[idx]),
                lines[idx] if lines is not None else None,
                target_slant,
                is_exact=False,
            ),
        )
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
    device: str = DEFAULT_TEXT_DEVICE,
    target_slant: float | None = None,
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

    gen_kwargs: dict[str, object] = {
        "ref_text": ref_line.text,
        "attempts": attempts,
        "seed": seed,
    }
    if target_slant is not None and isinstance(backend, ScrawlerBackend):
        gen_kwargs["target_slant"] = target_slant
    raw = backend.generate(model_text, ref_deltas, **gen_kwargs)  # type: ignore[arg-type]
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
            recognized_text=raw.recognized_text,
        )
    return strokes
