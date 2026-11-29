"""Weight blending (WiSE-FT), geometric style metrics, and blend selection for Scrawler text models.

Provides:
- :func:`blend_embedding_matrix`, :func:`blend_state_dicts`, :func:`blend_checkpoints`:
  linear weight interpolation between the published Scrawler-open bilingual checkpoint
  and a fine-tuned checkpoint, aligning ``null_token`` (always the last row of
  ``ec.weight``, ``ep.weight``, ``en.weight``) even when the fine-tuned vocabulary
  was expanded with Croatian diacritics.
- :func:`measure_line_geometry`: three scale-invariant geometric style metrics on
  handwritten lines (slant in degrees, letter height-to-width aspect ratio, and
  normalized inter-word spacing).
- :func:`select_blend_alpha`: chooses the largest blend weight ``alpha`` whose
  legibility CER stays within a configurable threshold (default ``0.05``).
- :func:`read_lines_apple_vision`: optional macOS Apple Vision (``cs-CZ``) second
  reader helper (runs in-process or via ``$DEEPCURSIVE_DATA/ext/venv-reader`` when
  present; returns ``None`` if unavailable).
"""

from __future__ import annotations

import base64
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
import io
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from typing import Any

import numpy as np

from ..ink import Stroke
from ..paths import data_dir
from .backend import ScrawlerBackend, TextBackend, default_scrawler_dir, edit_distance_rate, write_line
from .diacritics import HR_INIT_PARENT, ascii_fold_text
from .strokes import TextLine, deltas_to_strokes, strokes_to_deltas
from .style_store import TextStyle

EMBEDDING_KEYS_WITH_NULL: tuple[str, ...] = ("ec.weight", "ep.weight", "en.weight")
PLANNER_EMBEDDING_KEYS: tuple[str, ...] = ("emb.weight",)
UNUSED_DENOISER_PREFIXES: tuple[str, ...] = ("enc.proj.", "enc.cls.")

EXISTING_EVAL_SENTENCES: tuple[str, ...] = (
    "U privitku vam šaljem traženi dokument.",
    "Sastanak je zakazan za ponedjeljak u deset sati.",
    "Gojazni đačić s biciklom",
    "Funkcija je neprekidna na zatvorenom intervalu.",
    "Želim još jednom provjeriti rješenje zadatka.",
    "Zapisujemo rezultat mjerenja u preglednu tablicu.",
    "Svaki korak algoritma treba pažljivo provjeriti.",
    "Najveća pogreška nastaje na rubu intervala.",
    "Predznak rezultata ovisi o početnom uvjetu.",
    "Zanemarivi članovi mogu se slobodno odbaciti.",
)

NEW_CROATIAN_EVAL_SENTENCES: tuple[str, ...] = (
    "Šećer, đak, žaba, čvor, ćup 123",
    "Četvrtak, 28. studenog 2026. u 14:30.",
    "Đaci su riješili 45 od 50 zadataka.",
    "Žućkasti čaj košta 3,75 eura.",
    "Širina mreže iznosi 64 čvora.",
    "Ćelija broj 89 sadrži ključnu vrijednost.",
    "Prošli tjedan je palo 120 mm kiše.",
    "Računalo obrađuje 900 redaka u sekundi.",
    "Članak 7. opisuje nužan i dovoljan uvjet.",
    "Rođendan počinje u 19 sati, ulaz 0.",
)

DEFAULT_EVAL_SENTENCES: tuple[str, ...] = EXISTING_EVAL_SENTENCES + NEW_CROATIAN_EVAL_SENTENCES

DEFAULT_BLEND_ALPHAS: tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 1.0)


def _validate_alpha(alpha: float) -> float:
    a = float(alpha)
    if not (0.0 <= a <= 1.0) or math.isnan(a):
        raise ValueError(f"blend alpha must be in [0.0, 1.0], got {alpha!r}")
    return a


def resolve_base_scrawler_checkpoints(
    scrawler_dir: Path | str | None = None,
    *,
    kind: str = "bilingual",
) -> tuple[Path, Path]:
    """Return ``(text_ckpt_path, planner_ckpt_path)`` inside a Scrawler-open checkout."""
    root = Path(scrawler_dir) if scrawler_dir is not None else default_scrawler_dir()
    if kind == "bilingual":
        text_ckpt = root / "ckpt_dl" / "u4s2" / "fp16" / "step020000_fp16.pt"
    elif kind == "site":
        text_ckpt = root / "ckpt_dl" / "u3ref" / "fp16" / "step060000_fp16.pt"
    else:
        raise ValueError(f"unknown Scrawler model kind {kind!r} (expected 'bilingual' or 'site')")
    planner_ckpt = root / "ckpt_dl" / "planner7" / "best.pt"
    if not text_ckpt.is_file():
        raise FileNotFoundError(f"Scrawler base text checkpoint not found at {text_ckpt}")
    if not planner_ckpt.is_file():
        raise FileNotFoundError(f"Scrawler base planner checkpoint not found at {planner_ckpt}")
    return text_ckpt, planner_ckpt


def blend_embedding_matrix(
    base_w,
    ft_w,
    base_itos: Sequence[str],
    ft_itos: Sequence[str],
    alpha: float,
    *,
    has_null_token: bool = True,
    vocab_mode: str = "expanded",
    init_parents: Mapping[str, str] = HR_INIT_PARENT,
):
    """Interpolate an embedding matrix while keeping token identities and ``null_token`` aligned.

    Scrawler stores ``null_token`` at the final row (index ``len(itos)``) of
    ``ec.weight``, ``ep.weight``, and ``en.weight``. When the fine-tuned vocabulary
    was expanded (e.g. +10 Croatian tokens), naive slicing would mix the base
    ``null_token`` row with the first extra token. This function maps every token
    explicitly by string and always pairs ``base_w[len(base_itos)]`` with
    ``ft_w[len(ft_itos)]``.

    Parameters
    ----------
    vocab_mode:
        - ``"expanded"``: output uses ``ft_itos``; extra tokens absent from
          ``base_itos`` interpolate from their ASCII base letter (``init_parents``)
          in ``base_w`` (or the mean of ``base_w[:len(base_itos)]``).
        - ``"base"``: output uses ``base_itos``; shared tokens and the final
          ``null_token`` row are interpolated, dropping fine-tuned extra tokens so
          ``write_line`` continues to apply writer-mined diacritic overlays.
    """
    import torch

    a = _validate_alpha(alpha)
    if vocab_mode not in ("expanded", "base"):
        raise ValueError(f"vocab_mode must be 'expanded' or 'base', got {vocab_mode!r}")

    extra = 1 if has_null_token else 0
    v_base = len(base_itos)
    v_ft = len(ft_itos)
    if base_w.ndim != 2 or ft_w.ndim != 2:
        raise ValueError(f"embedding weights must be 2D, got {tuple(base_w.shape)} and {tuple(ft_w.shape)}")
    if base_w.shape[1] != ft_w.shape[1]:
        raise ValueError(f"embedding dims differ: {base_w.shape[1]} vs {ft_w.shape[1]}")
    if base_w.shape[0] != v_base + extra:
        raise ValueError(f"base embedding rows ({base_w.shape[0]}) != len(base_itos) + {extra} ({v_base + extra})")
    if ft_w.shape[0] != v_ft + extra:
        raise ValueError(f"fine-tuned embedding rows ({ft_w.shape[0]}) != len(ft_itos) + {extra} ({v_ft + extra})")

    dim = int(base_w.shape[1])
    base_f = base_w.detach().float()
    ft_f = ft_w.detach().float()
    base_stoi = {tok: i for i, tok in enumerate(base_itos)}
    ft_stoi = {tok: i for i, tok in enumerate(ft_itos)}

    if vocab_mode == "base":
        out = torch.empty((v_base + extra, dim), dtype=torch.float32)
        for b_idx, tok in enumerate(base_itos):
            f_idx = ft_stoi.get(tok)
            if f_idx is not None:
                out[b_idx] = (1.0 - a) * base_f[b_idx] + a * ft_f[f_idx]
            else:
                out[b_idx] = base_f[b_idx]
        if has_null_token:
            out[v_base] = (1.0 - a) * base_f[v_base] + a * ft_f[v_ft]
        return out

    # vocab_mode == "expanded"
    out = torch.empty((v_ft + extra, dim), dtype=torch.float32)
    base_mean = base_f[:v_base].mean(dim=0) if v_base > 0 else torch.zeros(dim, dtype=torch.float32)
    for f_idx, tok in enumerate(ft_itos):
        b_idx = base_stoi.get(tok)
        if b_idx is not None:
            b_vec = base_f[b_idx]
        else:
            parent = init_parents.get(tok)
            p_idx = base_stoi.get(parent) if parent is not None else None
            b_vec = base_f[p_idx] if p_idx is not None else base_mean
        out[f_idx] = (1.0 - a) * b_vec + a * ft_f[f_idx]
    if has_null_token:
        out[v_ft] = (1.0 - a) * base_f[v_base] + a * ft_f[v_ft]
    return out


def _cast_tensor(tensor, *, fp16: bool):
    if fp16 and tensor.is_floating_point():
        return tensor.half()
    return tensor


def blend_state_dicts(
    base_e: Mapping[str, Any],
    ft_e: Mapping[str, Any],
    base_itos: Sequence[str],
    ft_itos: Sequence[str],
    alpha: float,
    *,
    vocab_mode: str = "expanded",
    base_planner: Mapping[str, Any] | None = None,
    ft_planner: Mapping[str, Any] | None = None,
    base_planner_itos: Sequence[str] | None = None,
    fp16: bool = True,
    metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Blend base and fine-tuned Scrawler state dicts into an inference-ready checkpoint dict."""
    a = _validate_alpha(alpha)
    if vocab_mode not in ("expanded", "base"):
        raise ValueError(f"vocab_mode must be 'expanded' or 'base', got {vocab_mode!r}")

    out_itos = list(base_itos) if vocab_mode == "base" else list(ft_itos)
    blended_e: dict[str, Any] = {}

    clean_base = {k: v for k, v in base_e.items() if not k.startswith(UNUSED_DENOISER_PREFIXES)}
    clean_ft = {k: v for k, v in ft_e.items() if not k.startswith(UNUSED_DENOISER_PREFIXES)}

    missing_in_ft = set(clean_base) - set(clean_ft)
    missing_in_base = set(clean_ft) - set(clean_base)
    if missing_in_ft or missing_in_base:
        raise ValueError(
            f"denoiser state_dict key mismatch: missing_in_ft={sorted(missing_in_ft)[:5]}, "
            f"missing_in_base={sorted(missing_in_base)[:5]}"
        )

    for k in clean_ft:
        bv = clean_base[k]
        fv = clean_ft[k]
        if k in EMBEDDING_KEYS_WITH_NULL:
            w = blend_embedding_matrix(
                bv,
                fv,
                base_itos,
                ft_itos,
                a,
                has_null_token=True,
                vocab_mode=vocab_mode,
            )
            blended_e[k] = _cast_tensor(w, fp16=fp16)
        elif bv.shape == fv.shape:
            if bv.is_floating_point() and fv.is_floating_point():
                w = (1.0 - a) * bv.detach().float() + a * fv.detach().float()
                blended_e[k] = _cast_tensor(w, fp16=fp16)
            else:
                blended_e[k] = fv.detach().clone() if a >= 0.5 else bv.detach().clone()
        else:
            raise ValueError(f"unexpected shape mismatch for key {k!r}: {tuple(bv.shape)} vs {tuple(fv.shape)}")

    payload: dict[str, Any] = {
        "e": blended_e,
        "itos": out_itos,
        "blend_alpha": a,
        "vocab_mode": vocab_mode,
    }

    if base_planner is not None and ft_planner is not None:
        p_base_itos = list(base_planner_itos) if base_planner_itos is not None else list(base_itos)
        p_missing_ft = set(base_planner) - set(ft_planner)
        p_missing_base = set(ft_planner) - set(base_planner)
        if p_missing_ft or p_missing_base:
            raise ValueError(
                f"planner state_dict key mismatch: missing_in_ft={sorted(p_missing_ft)[:5]}, "
                f"missing_in_base={sorted(p_missing_base)[:5]}"
            )
        blended_p: dict[str, Any] = {}
        for k in ft_planner:
            bv = base_planner[k]
            fv = ft_planner[k]
            if k in PLANNER_EMBEDDING_KEYS:
                w = blend_embedding_matrix(
                    bv,
                    fv,
                    p_base_itos,
                    ft_itos,
                    a,
                    has_null_token=False,
                    vocab_mode=vocab_mode,
                )
                blended_p[k] = _cast_tensor(w, fp16=fp16)
            elif bv.shape == fv.shape:
                if bv.is_floating_point() and fv.is_floating_point():
                    w = (1.0 - a) * bv.detach().float() + a * fv.detach().float()
                    blended_p[k] = _cast_tensor(w, fp16=fp16)
                else:
                    blended_p[k] = fv.detach().clone() if a >= 0.5 else bv.detach().clone()
            else:
                raise ValueError(
                    f"unexpected planner shape mismatch for key {k!r}: {tuple(bv.shape)} vs {tuple(fv.shape)}"
                )
        payload["planner"] = blended_p
        payload["planner_vocab_size"] = len(out_itos)

    if metadata:
        for mk, mv in metadata.items():
            payload.setdefault(mk, mv)
    return payload


def blend_checkpoints(
    ft_ckpt_path: Path | str,
    alpha: float,
    *,
    base_text_path: Path | str | None = None,
    base_planner_path: Path | str | None = None,
    scrawler_dir: Path | str | None = None,
    kind: str = "bilingual",
    vocab_mode: str = "expanded",
    out_path: Path | str | None = None,
    fp16: bool = True,
) -> dict[str, Any]:
    """Load base and fine-tuned checkpoints, blend at ``alpha``, and optionally write ``out_path``."""
    import torch

    a = _validate_alpha(alpha)
    if base_text_path is None or base_planner_path is None:
        res_text, res_plan = resolve_base_scrawler_checkpoints(scrawler_dir=scrawler_dir, kind=kind)
        if base_text_path is None:
            base_text_path = res_text
        if base_planner_path is None:
            base_planner_path = res_plan

    base_text = torch.load(str(base_text_path), map_location="cpu", weights_only=True)
    ft_ckpt = torch.load(str(ft_ckpt_path), map_location="cpu", weights_only=True)
    base_e = base_text.get("e") or base_text.get("model") or base_text
    ft_e = ft_ckpt.get("e") or ft_ckpt.get("model") or ft_ckpt
    base_itos = list(base_text["itos"])
    ft_itos = list(ft_ckpt.get("itos") or base_itos)

    base_planner = None
    base_planner_itos = None
    ft_planner = ft_ckpt.get("planner")
    if ft_planner is not None and base_planner_path is not None:
        bp_raw = torch.load(str(base_planner_path), map_location="cpu", weights_only=True)
        base_planner = bp_raw.get("m") or bp_raw.get("planner") or bp_raw
        base_planner_itos = list(bp_raw.get("itos") or base_itos)

    meta = {
        "source_checkpoint": str(Path(ft_ckpt_path).name),
        "step": ft_ckpt.get("step"),
        "style_name": ft_ckpt.get("style_name"),
        "train_mode": ft_ckpt.get("train_mode"),
    }
    payload = blend_state_dicts(
        base_e,
        ft_e,
        base_itos,
        ft_itos,
        a,
        vocab_mode=vocab_mode,
        base_planner=base_planner,
        ft_planner=ft_planner,
        base_planner_itos=base_planner_itos,
        fp16=fp16,
        metadata=meta,
    )

    if out_path is not None:
        dst = Path(out_path)
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_suffix(dst.suffix + ".tmp")
        torch.save(payload, str(tmp))
        tmp.replace(dst)
    return payload


# ---------------------------------------------------------------------------
# Geometric handwriting style metrics (slant, letter aspect, word spacing)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LineGeometry:
    """Three scale-invariant geometric style metrics for a handwritten text line."""

    slant_deg: float  # weighted median rightward slant of downstrokes in degrees
    letter_aspect: float  # body height / letter width (higher = taller/narrower letters)
    word_spacing: float  # median inter-word gap / body height


def _weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    if len(values) == 0:
        return 0.0
    order = np.argsort(values)
    v = values[order]
    w = weights[order]
    total = float(np.sum(w))
    if total <= 0.0:
        return float(np.median(v))
    cdf = np.cumsum(w) / total
    idx = int(np.searchsorted(cdf, 0.5))
    return float(v[min(idx, len(v) - 1)])


def measure_line_geometry(strokes: Sequence[Stroke], text: str = "") -> LineGeometry:
    """Compute slant (deg), letter height/width ratio, and normalized word spacing.

    Expects y-down coordinates (the standard representation for both extracted
    notes and ``deltas_to_strokes``). All metrics are invariant to uniform
    translation and scaling.
    """
    valid = [np.asarray(s, dtype=np.float64)[:, :2] for s in strokes if len(s) >= 1]
    if not valid:
        return LineGeometry(slant_deg=0.0, letter_aspect=0.0, word_spacing=0.0)

    all_pts = np.concatenate(valid, axis=0)
    ys = all_pts[:, 1]
    y_span = float(np.max(ys) - np.min(ys))
    if y_span <= 1e-6:
        return LineGeometry(slant_deg=0.0, letter_aspect=0.0, word_spacing=0.0)

    body_h = float(np.percentile(ys, 90) - np.percentile(ys, 10))
    if body_h <= 1e-4 * y_span:
        body_h = y_span

    # 1. Slant angle (deg, positive = leaning right like '/') over steep segments.
    angles: list[float] = []
    weights: list[float] = []
    for s in valid:
        if len(s) < 2:
            continue
        diffs = np.diff(s, axis=0)
        ds = np.hypot(diffs[:, 0], diffs[:, 1])
        mask = (ds > 1e-5 * body_h) & (np.abs(diffs[:, 1]) >= 0.35 * ds)
        if not np.any(mask):
            continue
        dx = diffs[mask, 0]
        dy = diffs[mask, 1]
        w = ds[mask]
        # Orient every segment downward (dy > 0); rightward top-to-bottom lean has dx < 0.
        flip = dy < 0
        dx_d = np.where(flip, -dx, dx)
        dy_d = np.where(flip, -dy, dy)
        deg = np.degrees(np.arctan2(-dx_d, dy_d))
        deg = np.clip(deg, -60.0, 60.0)
        angles.extend(deg.tolist())
        weights.extend(w.tolist())

    slant_deg = _weighted_median(np.asarray(angles, dtype=np.float64), np.asarray(weights, dtype=np.float64))

    # 2. Horizontal ink intervals (ignoring tiny dots / diacritics).
    intervals: list[tuple[float, float]] = []
    stroke_aspects: list[float] = []
    for s in valid:
        x0, x1 = float(np.min(s[:, 0])), float(np.max(s[:, 0]))
        y0, y1 = float(np.min(s[:, 1])), float(np.max(s[:, 1]))
        sw = x1 - x0
        sh = y1 - y0
        if max(sw, sh) < 0.12 * body_h:
            continue
        intervals.append((x0, x1))
        if sw > 0.05 * body_h and sh > 0.10 * body_h:
            stroke_aspects.append(sh / sw)

    if not intervals:
        intervals = [(float(np.min(all_pts[:, 0])), float(np.max(all_pts[:, 0])))]

    intervals.sort(key=lambda iv: iv[0])
    merged: list[tuple[float, float]] = [intervals[0]]
    for x0, x1 in intervals[1:]:
        px0, px1 = merged[-1]
        if x0 <= px1:
            merged[-1] = (px0, max(px1, x1))
        else:
            merged.append((x0, x1))

    gaps = [merged[i + 1][0] - merged[i][1] for i in range(len(merged) - 1)]
    words = [w for w in text.strip().split() if w]
    n_word_gaps = max(0, len(words) - 1)

    if n_word_gaps > 0 and len(gaps) >= n_word_gaps:
        chosen_gaps = sorted(gaps, reverse=True)[:n_word_gaps]
        word_spacing = float(np.median(chosen_gaps)) / body_h
        gap_sum = float(sum(chosen_gaps))
    else:
        big_gaps = [g for g in gaps if g >= 0.35 * body_h]
        word_spacing = (float(np.median(big_gaps)) / body_h) if big_gaps else 0.0
        gap_sum = float(sum(big_gaps))

    # 3. Letter height / width ratio.
    total_x_span = float(merged[-1][1] - merged[0][0])
    ink_width = max(total_x_span - gap_sum, 1e-4 * body_h)
    nonspace_chars = sum(1 for c in text if not c.isspace())
    if nonspace_chars >= 2:
        mean_char_w = ink_width / float(nonspace_chars)
        letter_aspect = float(body_h / max(mean_char_w, 1e-4))
    elif stroke_aspects:
        letter_aspect = float(np.median(stroke_aspects))
    else:
        letter_aspect = float(body_h / max(ink_width, 1e-4))

    return LineGeometry(
        slant_deg=round(slant_deg, 3),
        letter_aspect=round(letter_aspect, 4),
        word_spacing=round(word_spacing, 4),
    )


def summarize_geometries(items: Sequence[LineGeometry]) -> LineGeometry:
    """Mean of a non-empty sequence of :class:`LineGeometry` measurements."""
    if not items:
        return LineGeometry(slant_deg=0.0, letter_aspect=0.0, word_spacing=0.0)
    return LineGeometry(
        slant_deg=round(float(np.mean([g.slant_deg for g in items])), 3),
        letter_aspect=round(float(np.mean([g.letter_aspect for g in items])), 4),
        word_spacing=round(float(np.mean([g.word_spacing for g in items])), 4),
    )


# ---------------------------------------------------------------------------
# Optional macOS Apple Vision (cs-CZ) second reader
# ---------------------------------------------------------------------------

_VISION_SUBPROCESS_CODE = r"""
import base64, json, sys
import Vision

payload = json.loads(sys.stdin.read())
languages = payload.get("languages", ["cs-CZ"])
use_lc = bool(payload.get("uses_language_correction", True))
out = []
for b64 in payload["images"]:
    raw = base64.b64decode(b64)
    req = Vision.VNRecognizeTextRequest.alloc().init()
    req.setRecognitionLevel_(Vision.VNRequestTextRecognitionLevelAccurate)
    req.setUsesLanguageCorrection_(use_lc)
    if languages:
        req.setRecognitionLanguages_(list(languages))
    handler = Vision.VNImageRequestHandler.alloc().initWithData_options_(raw, None)
    ok, err = handler.performRequests_error_([req], None)
    if not ok and err is not None:
        out.append("")
        continue
    obs = req.results() or []
    items = []
    for o in obs:
        cands = o.topCandidates_(1)
        if cands:
            bb = o.boundingBox()
            items.append((float(bb.origin.x), str(cands[0].string())))
    items.sort(key=lambda pair: pair[0])
    out.append(" ".join(t for _, t in items).strip())
sys.stdout.write(json.dumps(out, ensure_ascii=False))
"""


def default_reader_python() -> Path:
    env = os.environ.get("DEEPCURSIVE_READER_PYTHON")
    if env:
        return Path(env).expanduser()
    return data_dir() / "ext" / "venv-reader" / "bin" / "python"


def render_strokes_to_pil(
    strokes: Sequence[Stroke],
    *,
    height: int = 128,
    pad: int = 18,
    line_width: float = 2.6,
):
    """Render a single handwritten line as a crisp black-on-white RGB PIL Image."""
    from PIL import Image, ImageDraw

    valid = [np.asarray(s, dtype=np.float64)[:, :2] for s in strokes if len(s) >= 1]
    if not valid:
        return Image.new("RGB", (height * 2, height), (255, 255, 255))
    pts = np.concatenate(valid, axis=0)
    x0, y0 = float(pts[:, 0].min()), float(pts[:, 1].min())
    x1, y1 = float(pts[:, 0].max()), float(pts[:, 1].max())
    w = max(x1 - x0, 1e-4)
    h = max(y1 - y0, 1e-4)
    inner_h = max(16, height - 2 * pad)
    scale = inner_h / h
    img_w = max(height, int(math.ceil(w * scale)) + 2 * pad)
    img = Image.new("RGB", (img_w, height), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    lw = max(1, int(round(line_width)))
    for s in valid:
        xy = [((float(p[0]) - x0) * scale + pad, (float(p[1]) - y0) * scale + pad) for p in s]
        if len(xy) == 1:
            px, py = xy[0]
            r = max(1.0, lw * 0.6)
            draw.ellipse((px - r, py - r, px + r, py + r), fill=(15, 15, 15))
        else:
            draw.line(xy, fill=(15, 15, 15), width=lw, joint="curve")
    return img


def read_lines_apple_vision(
    images: Sequence[Any],
    *,
    languages: Sequence[str] = ("cs-CZ",),
    uses_language_correction: bool = True,
    python_executable: Path | str | None = None,
    timeout: float = 120.0,
) -> list[str] | None:
    """Recognize line images with macOS Apple Vision (``cs-CZ`` by default).

    Returns ``None`` if not on macOS or if ``pyobjc-framework-Vision`` is neither
    importable in-process nor installed in ``$DEEPCURSIVE_DATA/ext/venv-reader``.
    """
    if sys.platform != "darwin":
        return None
    imgs = list(images)
    if not imgs:
        return []

    encoded: list[str] = []
    for img in imgs:
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        encoded.append(base64.b64encode(buf.getvalue()).decode("ascii"))

    # Fast in-process path if Vision is importable in the current interpreter.
    try:
        import Vision  # type: ignore[import-not-found]

        out: list[str] = []
        for b64 in encoded:
            raw = base64.b64decode(b64)
            req = Vision.VNRecognizeTextRequest.alloc().init()
            req.setRecognitionLevel_(Vision.VNRequestTextRecognitionLevelAccurate)
            req.setUsesLanguageCorrection_(uses_language_correction)
            if languages:
                req.setRecognitionLanguages_(list(languages))
            handler = Vision.VNImageRequestHandler.alloc().initWithData_options_(raw, None)
            ok, err = handler.performRequests_error_([req], None)
            if not ok and err is not None:
                out.append("")
                continue
            obs = req.results() or []
            items: list[tuple[float, str]] = []
            for o in obs:
                cands = o.topCandidates_(1)
                if cands:
                    bb = o.boundingBox()
                    items.append((float(bb.origin.x), str(cands[0].string())))
            items.sort(key=lambda pair: pair[0])
            out.append(" ".join(t for _, t in items).strip())
        return out
    except ImportError:
        pass

    py = Path(python_executable) if python_executable is not None else default_reader_python()
    if not py.is_file():
        return None
    payload = json.dumps(
        {
            "languages": list(languages),
            "uses_language_correction": bool(uses_language_correction),
            "images": encoded,
        }
    )
    try:
        proc = subprocess.run(
            [str(py), "-c", _VISION_SUBPROCESS_CODE],
            input=payload,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0 or not proc.stdout.strip():
        return None
    try:
        parsed = json.loads(proc.stdout)
    except ValueError:
        return None
    if not isinstance(parsed, list) or len(parsed) != len(imgs):
        return None
    return [str(x) for x in parsed]


# ---------------------------------------------------------------------------
# Selection rule & sweep summary structures
# ---------------------------------------------------------------------------


@dataclass
class BlendAlphaResult:
    """Summary metrics for one blend weight ``alpha``."""

    alpha: float
    cer_best4: float
    cer_best2: float
    cer_raw_best4: float
    vision_cer_best4: float | None = None
    vision_cer_folded_best4: float | None = None
    ref_cos_best4: float = 0.0
    holdout_cos: float | None = None
    locked_test_cos: float | None = None
    geom_gen: LineGeometry | None = None
    geom_gen_holdout: LineGeometry | None = None
    geom_gen_textfree: LineGeometry | None = None
    geom_holdout_real: LineGeometry | None = None
    geom_locked_real: LineGeometry | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def select_blend_alpha(
    results: Sequence[BlendAlphaResult],
    *,
    max_cer: float = 0.05,
    cer_attr: str = "cer_best4",
) -> tuple[BlendAlphaResult, bool]:
    """Select the largest ``alpha`` whose CER (``cer_attr``) is ``<= max_cer``.

    Returns ``(chosen_result, threshold_met)``. If no candidate satisfies the
    threshold, falls back to the candidate with the lowest CER (breaking ties
    toward smaller ``alpha``) and returns ``threshold_met=False``.
    """
    if not results:
        raise ValueError("results must be non-empty")

    def _cer(item: BlendAlphaResult) -> float:
        val = getattr(item, cer_attr)
        return float("inf") if (val is None or math.isnan(float(val))) else float(val)

    eligible = [r for r in results if _cer(r) <= max_cer]
    if eligible:
        chosen = max(eligible, key=lambda r: (r.alpha, -_cer(r)))
        return chosen, True
    fallback = min(results, key=lambda r: (_cer(r), r.alpha))
    return fallback, False


def pick_best_attempt(attempt_cers: Sequence[float], attempt_cos: Sequence[float], *, cer_slack: float = 0.02) -> int:
    """Apply Scrawler's selection rule: among attempts within ``cer_slack`` of min CER, pick max ``cos``."""
    if not attempt_cers:
        return 0
    cers = np.asarray(attempt_cers, dtype=np.float64)
    coss = np.asarray(attempt_cos, dtype=np.float64) if attempt_cos else np.zeros_like(cers)
    min_cer = float(np.min(cers))
    legible = np.flatnonzero(cers <= min_cer + cer_slack)
    if len(legible) == 0:
        return int(np.argmin(cers))
    return int(legible[int(np.argmax(coss[legible]))])


def evaluate_backend_on_sentences(
    backend: TextBackend,
    style: TextStyle | TextLine,
    sentences: Sequence[str],
    *,
    attempts: int = 4,
    seed_offset: int = 0,
    use_vision: bool = False,
    vision_python: Path | str | None = None,
) -> dict[str, Any]:
    """Evaluate a backend on ``sentences`` and return per-sentence metrics and strokes.

    Works with both :class:`ScrawlerBackend` and :class:`FakeTextBackend`.
    """
    per_line: list[dict[str, Any]] = []
    strokes_list: list[list[Stroke]] = []
    deltas_list: list[np.ndarray] = []

    for idx, text in enumerate(sentences):
        res = write_line(
            text,
            style,
            backend=backend,
            attempts=attempts,
            seed=seed_offset + idx,
            return_result=True,
        )
        # Folded Scrawler CTC CER on the chosen line (accurate even when vocab has HR tokens).
        if isinstance(backend, ScrawlerBackend):
            folded_cer, hyp = backend.cer(res.deltas, text, fold_hr=True)
        else:
            folded_cer = float(res.cer) if res.cer is not None else 0.0
            hyp = res.rendered_text

        # Estimate best-of-2 from the first two attempts (same Scrawler rule).
        att_cers = list(res.attempt_cers)
        att_cos = list(res.attempt_cos)
        if len(att_cers) >= 2:
            pick2 = pick_best_attempt(att_cers[:2], att_cos[:2])
            raw_cer_2 = float(att_cers[pick2])
            raw_cer_4 = float(res.cer) if res.cer is not None else float(min(att_cers))
            # Adjust folded_cer by the raw delta between best-of-2 and best-of-4.
            cer_2 = max(0.0, folded_cer + (raw_cer_2 - raw_cer_4))
        else:
            raw_cer_4 = float(res.cer) if res.cer is not None else folded_cer
            cer_2 = folded_cer

        geom = measure_line_geometry(res.strokes, text=text)
        strokes_list.append(res.strokes)
        deltas_list.append(res.deltas)
        per_line.append(
            {
                "text": text,
                "rendered_text": res.rendered_text,
                "ctc_hyp": hyp,
                "cer_best4": float(folded_cer),
                "cer_best2": float(cer_2),
                "cer_raw_best4": float(raw_cer_4),
                "cos": float(res.cos) if res.cos is not None else 0.0,
                "diacritics_applied": int(res.diacritics_applied),
                "geometry": asdict(geom),
            }
        )

    vision_cer: float | None = None
    vision_cer_folded: float | None = None
    if use_vision and strokes_list:
        imgs = [render_strokes_to_pil(st) for st in strokes_list]
        preds = read_lines_apple_vision(imgs, languages=("cs-CZ",), python_executable=vision_python)
        if preds is not None:
            v_cers: list[float] = []
            vf_cers: list[float] = []
            for item, pred in zip(per_line, preds):
                c_exact = edit_distance_rate(item["text"], pred)
                c_fold = edit_distance_rate(ascii_fold_text(item["text"]), ascii_fold_text(pred))
                item["vision_hyp"] = pred
                item["vision_cer"] = float(c_exact)
                item["vision_cer_folded"] = float(c_fold)
                v_cers.append(c_exact)
                vf_cers.append(c_fold)
            vision_cer = float(np.mean(v_cers))
            vision_cer_folded = float(np.mean(vf_cers))

    geoms = [LineGeometry(**item["geometry"]) for item in per_line]
    return {
        "per_line": per_line,
        "strokes": strokes_list,
        "deltas": deltas_list,
        "mean_cer_best4": float(np.mean([x["cer_best4"] for x in per_line])) if per_line else 0.0,
        "mean_cer_best2": float(np.mean([x["cer_best2"] for x in per_line])) if per_line else 0.0,
        "mean_cer_raw_best4": float(np.mean([x["cer_raw_best4"] for x in per_line])) if per_line else 0.0,
        "mean_cos": float(np.mean([x["cos"] for x in per_line])) if per_line else 0.0,
        "mean_vision_cer": vision_cer,
        "mean_vision_cer_folded": vision_cer_folded,
        "mean_geometry": summarize_geometries(geoms),
    }


def load_locked_test_lines(
    split_json: Path | str,
    biljeske_dir: Path | str,
    *,
    max_lines: int = 30,
    seed: int = 0,
) -> tuple[list[TextLine], int]:
    """Load real clean-text lines from the locked test pages in ``statistika_i_podjela.json``.

    Returns ``(selected_lines, transcribed_count)``. Reads ``data/biljeske`` strictly
    read-only. When locked test pages have no transcriptions, ``transcribed_count``
    is 0 and lines are selected deterministically from clean prose-like lines
    across the locked test pages.
    """
    split_data = json.loads(Path(split_json).read_text(encoding="utf-8"))
    test_split = split_data.get("test_split", {})
    root = Path(biljeske_dir)

    candidates_with_text: list[TextLine] = []
    candidates_untranscribed: list[TextLine] = []

    for doc, info in sorted(test_split.items()):
        pages = {int(p["page"]) for p in info.get("test_pages", []) if "page" in p}
        if not pages:
            continue
        rpath = root / doc / "retci.json"
        if not rpath.is_file():
            continue
        tpath = root / doc / "transkripcija.json"
        trans_map: dict[str, str] = {}
        if tpath.is_file():
            tr = json.loads(tpath.read_text(encoding="utf-8"))
            if isinstance(tr, dict):
                raw_lines = tr.get("lines", tr)
                if isinstance(raw_lines, dict):
                    for k, v in raw_lines.items():
                        txt = v.get("text", "") if isinstance(v, dict) else str(v)
                        if txt.strip():
                            trans_map[str(k)] = txt.strip()
                elif isinstance(raw_lines, list):
                    for item in raw_lines:
                        if isinstance(item, dict) and item.get("id") and str(item.get("text", "")).strip():
                            trans_map[str(item["id"])] = str(item["text"]).strip()

        rc = json.loads(rpath.read_text(encoding="utf-8"))
        rc_lines = rc.get("lines", rc) if isinstance(rc, dict) else rc
        for item in rc_lines:
            if not isinstance(item, dict):
                continue
            page = int(item.get("page", 0))
            if page not in pages:
                continue
            raw_strokes = item.get("strokes", [])
            strokes = [np.asarray(s, dtype=np.float32)[:, :2] for s in raw_strokes if len(s) >= 2]
            if len(strokes) < 6:
                continue
            pts = np.concatenate(strokes, axis=0)
            w = float(pts[:, 0].max() - pts[:, 0].min())
            h = float(pts[:, 1].max() - pts[:, 1].min())
            if h <= 1e-3:
                continue
            aspect = w / h
            # Filter for prose-like line proportions (exclude isolated formulas/diagrams).
            if not (4.0 <= aspect <= 22.0 and 120 <= len(pts) <= 2200):
                continue
            lid = str(item.get("id", ""))
            txt = trans_map.get(lid, "")
            tl = TextLine(
                strokes=strokes,
                text=txt,
                id=f"{doc}:{lid}" if lid and ":" not in lid else lid,
                source=doc,
                page=page,
                writer_id=doc,
            )
            if txt:
                candidates_with_text.append(tl)
            else:
                candidates_untranscribed.append(tl)

    rng = np.random.default_rng(seed)
    if len(candidates_with_text) >= max_lines:
        idxs = sorted(rng.choice(len(candidates_with_text), size=max_lines, replace=False).tolist())
        return [candidates_with_text[i] for i in idxs], max_lines

    selected = list(candidates_with_text)
    transcribed_count = len(selected)
    remaining = max(0, max_lines - len(selected))
    if remaining > 0 and candidates_untranscribed:
        n_take = min(remaining, len(candidates_untranscribed))
        idxs = sorted(rng.choice(len(candidates_untranscribed), size=n_take, replace=False).tolist())
        selected.extend(candidates_untranscribed[i] for i in idxs)
    return selected, transcribed_count


def mean_pairwise_style_similarity(
    backend: ScrawlerBackend,
    gen_deltas: Sequence[np.ndarray],
    real_lines: Sequence[TextLine],
    *,
    paired: bool = False,
) -> float:
    """Mean cosine similarity in Scrawler's writer-classifier space.

    When ``paired=True``, compares ``gen_deltas[i]`` with ``real_lines[i]`` (same text).
    When ``paired=False``, computes the mean cosine similarity between generated line
    embeddings and the centroid / individual embeddings of ``real_lines``.
    """
    if not gen_deltas or not real_lines:
        return 0.0
    real_embs = [
        backend.model._embed(strokes_to_deltas(ln.strokes, height_norm=True))
        for ln in real_lines
    ]
    gen_embs = [backend.model._embed(np.asarray(d, dtype=np.float32)) for d in gen_deltas]
    if paired:
        n = min(len(gen_embs), len(real_embs))
        return float(np.mean([float((gen_embs[i] @ real_embs[i]).item()) for i in range(n)]))
    sims = [float((ge @ re).item()) for ge in gen_embs for re in real_embs]
    return float(np.mean(sims))


# ---------------------------------------------------------------------------
# Comparison sheet rendering (PNG + vector PDF)
# ---------------------------------------------------------------------------


@dataclass
class ComparisonCell:
    """One rendered line cell in the owner comparison sheet."""

    strokes: list[Stroke] | None
    cer: float | None = None
    cos: float | None = None
    vision_cer: float | None = None
    note: str = ""


def render_comparison_sheet(
    sentences: Sequence[str],
    columns: Sequence[tuple[str, Sequence[ComparisonCell]]],
    out_png: Path | str | None = None,
    out_pdf: Path | str | None = None,
    *,
    title: str = "DeepCursive learn — usporedba mješavine težina",
    dpi: int = 180,
) -> tuple[Path | None, Path | None]:
    """Render a side-by-side comparison grid of handwritten lines as PNG and/or vector PDF.

    Each row is one sentence; each column is one model variant (e.g. real owner line,
    zero-shot, blend 0.25, blend 0.50, chosen blend, full fine-tune) with CER and style
    cosine similarity printed beneath every cell.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection

    n_rows = len(sentences)
    n_cols = len(columns)
    if n_rows == 0 or n_cols == 0:
        raise ValueError("sentences and columns must both be non-empty")

    col_w = 3.6
    row_h = 1.25
    fig_w = max(10.0, col_w * n_cols + 0.8)
    fig_h = max(4.0, row_h * n_rows + 1.35)

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(fig_w, fig_h), squeeze=False)
    fig.patch.set_facecolor("white")
    fig.suptitle(title, fontsize=12, fontweight="bold", y=0.99)

    for c_idx, (col_title, cells) in enumerate(columns):
        axes[0, c_idx].set_title(col_title, fontsize=9.5, fontweight="bold", pad=18)
        for r_idx in range(n_rows):
            ax = axes[r_idx, c_idx]
            ax.set_facecolor("#fafafa")
            for spine in ax.spines.values():
                spine.set_color("#d8d8d8")
                spine.set_linewidth(0.6)
            ax.set_xticks([])
            ax.set_yticks([])

            cell = cells[r_idx] if r_idx < len(cells) else ComparisonCell(strokes=None)
            valid = [np.asarray(s, dtype=np.float64)[:, :2] for s in (cell.strokes or []) if len(s) >= 1]
            if valid:
                all_pts = np.concatenate(valid, axis=0)
                x0, y0 = float(all_pts[:, 0].min()), float(all_pts[:, 1].min())
                x1, y1 = float(all_pts[:, 0].max()), float(all_pts[:, 1].max())
                w = max(x1 - x0, 1e-4)
                h = max(y1 - y0, 1e-4)
                segs = []
                dots_x = []
                dots_y = []
                for s in valid:
                    if len(s) >= 2:
                        segs.append(s)
                    else:
                        dots_x.append(float(s[0, 0]))
                        dots_y.append(float(s[0, 1]))
                if segs:
                    ax.add_collection(LineCollection(segs, colors="#141414", linewidths=1.05, capstyle="round", joinstyle="round"))
                if dots_x:
                    ax.scatter(dots_x, dots_y, s=3.5, c="#141414")
                pad_x = max(0.04 * w, 0.25 * h)
                pad_y = 0.22 * h
                ax.set_xlim(x0 - pad_x, x1 + pad_x)
                # y-down display
                ax.set_ylim(y1 + pad_y, y0 - pad_y)
                ax.set_aspect("equal", adjustable="datalim")
            else:
                msg = cell.note or "— (nema stvarnog retka)"
                ax.text(0.5, 0.5, msg, ha="center", va="center", fontsize=7.5, color="#888888", transform=ax.transAxes)

            # Bottom metrics caption
            parts: list[str] = []
            if cell.cer is not None and not math.isnan(cell.cer):
                parts.append(f"CER {cell.cer:.3f}")
            if cell.vision_cer is not None and not math.isnan(cell.vision_cer):
                parts.append(f"V {cell.vision_cer:.3f}")
            if cell.cos is not None and not math.isnan(cell.cos):
                parts.append(f"cos {cell.cos:.3f}")
            if cell.note and valid:
                parts.append(cell.note)
            if parts:
                ax.set_xlabel(" | ".join(parts), fontsize=7.2, color="#333333", labelpad=3)

            if c_idx == 0:
                label = sentences[r_idx]
                if len(label) > 46:
                    label = label[:44] + "…"
                ax.text(
                    0.0,
                    1.03,
                    f"{r_idx + 1}. {label}",
                    ha="left",
                    va="bottom",
                    fontsize=7.5,
                    color="#222222",
                    transform=ax.transAxes,
                )

    plt.tight_layout(rect=(0.0, 0.0, 1.0, 0.965), h_pad=1.1, w_pad=0.35)

    saved_png: Path | None = None
    saved_pdf: Path | None = None
    if out_png is not None:
        saved_png = Path(out_png)
        saved_png.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(str(saved_png), dpi=dpi, format="png")
    if out_pdf is not None:
        saved_pdf = Path(out_pdf)
        saved_pdf.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(str(saved_pdf), format="pdf")
    plt.close(fig)
    return saved_png, saved_pdf

