#!/usr/bin/env python3
"""Persistent formula-recognition worker launched inside ``.venv-eval``.

Reads line-delimited JSON requests on stdin and writes line-delimited JSON
responses on stdout (real stdout fd is isolated from library output, which is
redirected to stderr).

Protocol:
  Startup -> {"event": "ready", "backend": ..., "device": ..., "pid": ...}
          or {"event": "error", "kind": ..., "error": ...}
  Request <- {"cmd": "read", "id": 1, "paths": ["/tmp/.../0.png", ...]}
  Reply   -> {"id": 1, "ok": true, "predictions": ["x^{2}", ...]}
          or {"id": 1, "ok": false, "kind": ..., "error": ...}
  Close   <- {"cmd": "close"}
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import re
import sys
import time
import traceback
from typing import Any, Callable, TextIO


def _send(stream: TextIO, payload: dict[str, Any]) -> None:
    stream.write(json.dumps(payload, ensure_ascii=False) + "\n")
    stream.flush()


def _rss_mb() -> float:
    try:
        import psutil

        return psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024)
    except Exception:
        return 0.0


# ---------------------------------------------------------------------------
# Style cleanup ported from OleehyO/TexTeller (Apache-2.0)
# ---------------------------------------------------------------------------

def _unwrap_command(text: str, cmd: str) -> str:
    """Replace ``cmd{inner}`` with `` inner `` while respecting nested braces."""
    prefix = cmd + "{"
    while True:
        idx = text.find(prefix)
        if idx == -1:
            return text
        start = idx + len(cmd)
        depth = 1
        j = start + 1
        n = len(text)
        escaped = False
        while j < n and depth > 0:
            ch = text[j]
            if ch == "\\" and not escaped:
                escaped = True
                j += 1
                continue
            if not escaped:
                if ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        break
            escaped = False
            j += 1
        if depth == 0:
            inner = text[start + 1 : j]
            text = text[:idx] + " " + inner + " " + text[j + 1 :]
        else:
            # Unbalanced brace: strip only the opening wrapper to avoid infinite loop.
            text = text[:idx] + " " + text[start + 1 :]


def _remove_texteller_style(text: str) -> str:
    for cmd in (r"\bm", r"\boldsymbol", r"\textit", r"\textbf", r"\mathbf"):
        text = _unwrap_command(text, cmd)
    return re.sub(r"\s+", " ", text).strip()


def _strip_math_delimiters(text: str) -> str:
    """Strip a single matching outer math-mode wrapper emitted by TexTeller 3.0."""
    s = text.strip()
    for left, right in ((r"\[", r"\]"), ("$$", "$$"), (r"\(", r"\)"), ("$", "$")):
        if s.startswith(left) and s.endswith(right) and len(s) >= len(left) + len(right):
            inner = s[len(left) : -len(right)].strip()
            # Only unwrap if the delimiter pair does not reappear inside (avoids mangling two inline spans).
            if left not in inner and right not in inner:
                return inner
    return s


# ---------------------------------------------------------------------------
# Fake backend (stdlib + PIL only; used by unit tests in main .venv)
# ---------------------------------------------------------------------------

class _FakeBackend:
    def __init__(self) -> None:
        self.info = {"device": "cpu", "model_id": "fake"}

    def predict(self, paths: list[str]) -> list[str]:
        from PIL import Image

        out: list[str] = []
        for path in paths:
            with Image.open(path) as im:
                out.append(f"fake:{im.width}x{im.height}")
        return out


# ---------------------------------------------------------------------------
# ONNX Runtime helpers
# ---------------------------------------------------------------------------

def _ort_providers(device: str) -> tuple[list[str], str]:
    import onnxruntime as ort

    available = set(ort.get_available_providers())
    if device == "cpu":
        return ["CPUExecutionProvider"], "cpu"
    if device == "coreml":
        if "CoreMLExecutionProvider" in available:
            return ["CoreMLExecutionProvider", "CPUExecutionProvider"], "coreml"
        return ["CPUExecutionProvider"], "cpu"
    raise ValueError(f"Unsupported ONNX device {device!r} (expected 'cpu' or 'coreml')")


def _download_hf_files(
    repo_id: str, filenames: list[str], *, local_files_only: bool
) -> dict[str, str]:
    from huggingface_hub import hf_hub_download

    paths: dict[str, str] = {}
    for filename in filenames:
        paths[filename] = hf_hub_download(
            repo_id=repo_id,
            filename=filename,
            local_files_only=local_files_only,
        )
    return paths


def _trim_white_border(rgb: Any) -> Any:
    """Crop uniform border matching TexTeller's ``trim_white_border``."""
    import numpy as np

    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError(f"Expected RGB uint8 array, got shape {rgb.shape}")
    corners = [
        tuple(int(c) for c in rgb[0, 0]),
        tuple(int(c) for c in rgb[0, -1]),
        tuple(int(c) for c in rgb[-1, 0]),
        tuple(int(c) for c in rgb[-1, -1]),
    ]
    bg = np.array(Counter(corners).most_common(1)[0][0], dtype=np.int16)
    diff = np.abs(rgb.astype(np.int16) - bg)
    # Grayscale magnitude of difference (threshold 15 matches TexTeller)
    gray_diff = (
        0.299 * diff[:, :, 0] + 0.587 * diff[:, :, 1] + 0.114 * diff[:, :, 2]
    )
    mask = gray_diff > 15.0
    if not np.any(mask):
        return rgb
    ys, xs = np.nonzero(mask)
    return rgb[int(ys.min()) : int(ys.max()) + 1, int(xs.min()) : int(xs.max()) + 1]


def _greedy_decode_onnx(
    decoder_sess: Any,
    encoder_hidden_states: Any,
    *,
    start_token_id: int,
    eos_token_id: int,
    pad_token_id: int,
    max_new_tokens: int,
) -> list[list[int]]:
    """Greedy autoregressive decoding for ONNX encoder-decoder models.

    Supports both:
    - stateless ``decoder_model.onnx`` (Pix2Text MFR 1.5), and
    - KV-cached ``decoder_model_merged.onnx`` (TexTeller 3.0).

    Finished rows are compacted out of the active batch so long formulas do not
    slow down shorter ones in the same batch.
    """
    import numpy as np

    batch_size = int(encoder_hidden_states.shape[0])
    input_specs = decoder_sess.get_inputs()
    input_names = [spec.name for spec in input_specs]
    output_names = [spec.name for spec in decoder_sess.get_outputs()]

    has_cache_branch = "use_cache_branch" in input_names
    past_specs = [spec for spec in input_specs if spec.name.startswith("past_key_values.")]
    present_names = [name for name in output_names if name.startswith("present.")]

    sequences: list[list[int]] = [[start_token_id] for _ in range(batch_size)]
    active_idx = np.arange(batch_size, dtype=np.int64)
    active_enc = encoder_hidden_states

    if not has_cache_branch:
        # Stateless decoder: feed full prefix each step (e.g. Pix2Text MFR 1.5).
        active_ids = np.full((batch_size, 1), start_token_id, dtype=np.int64)
        for _ in range(max_new_tokens):
            feeds: dict[str, Any] = {
                "input_ids": active_ids,
                "encoder_hidden_states": active_enc,
            }
            logits = decoder_sess.run(["logits"], feeds)[0]
            next_tokens = np.argmax(logits[:, -1, :], axis=-1).astype(np.int64)

            keep_mask = np.ones(len(active_idx), dtype=bool)
            for row_i, orig_i in enumerate(active_idx):
                tok = int(next_tokens[row_i])
                sequences[int(orig_i)].append(tok)
                if tok == eos_token_id:
                    keep_mask[row_i] = False

            if not np.any(keep_mask):
                break
            if np.all(keep_mask):
                active_ids = np.concatenate([active_ids, next_tokens[:, None]], axis=1)
            else:
                active_idx = active_idx[keep_mask]
                active_enc = active_enc[keep_mask]
                active_ids = np.concatenate(
                    [active_ids[keep_mask], next_tokens[keep_mask, None]], axis=1
                )
        return sequences

    # Merged decoder with KV cache (e.g. TexTeller 3.0 decoder_model_merged.onnx).
    # Build dummy zero-length past tensors for the initial (use_cache_branch=False) step.
    def _empty_past(spec: Any, cur_batch: int) -> Any:
        shape = []
        for dim_i, dim in enumerate(spec.shape):
            if dim_i == 0:
                shape.append(cur_batch)
            elif isinstance(dim, int):
                shape.append(dim)
            else:
                shape.append(0)
        return np.zeros(shape, dtype=np.float32)

    past_by_name: dict[str, Any] = {
        spec.name: _empty_past(spec, batch_size) for spec in past_specs
    }
    decoder_past_indices = [
        i for i, name in enumerate(present_names) if ".decoder." in name
    ]
    step_ids = np.full((batch_size, 1), start_token_id, dtype=np.int64)
    use_cache = False

    for _ in range(max_new_tokens):
        feeds = {
            "input_ids": step_ids,
            "use_cache_branch": np.array([use_cache], dtype=bool),
        }
        if "encoder_hidden_states" in input_names:
            feeds["encoder_hidden_states"] = active_enc
        feeds.update(past_by_name)

        outputs = decoder_sess.run(output_names, feeds)
        logits = outputs[0]
        next_tokens = np.argmax(logits[:, -1, :], axis=-1).astype(np.int64)

        keep_mask = np.ones(len(active_idx), dtype=bool)
        for row_i, orig_i in enumerate(active_idx):
            tok = int(next_tokens[row_i])
            sequences[int(orig_i)].append(tok)
            if tok == eos_token_id:
                keep_mask[row_i] = False

        if not np.any(keep_mask):
            break

        # Update KV cache: on step 0 keep both decoder and encoder KV;
        # on subsequent steps encoder KV is constant, so reuse the cached encoder KV.
        new_past: dict[str, Any] = {}
        for out_i, present_name in enumerate(present_names):
            past_name = present_name.replace("present.", "past_key_values.", 1)
            if use_cache and out_i not in decoder_past_indices:
                tensor = past_by_name[past_name]
            else:
                tensor = outputs[1 + out_i]
            if not np.all(keep_mask):
                tensor = np.ascontiguousarray(tensor[keep_mask])
            new_past[past_name] = tensor

        past_by_name = new_past
        if not np.all(keep_mask):
            active_idx = active_idx[keep_mask]
            active_enc = np.ascontiguousarray(active_enc[keep_mask])
            step_ids = next_tokens[keep_mask, None]
        else:
            step_ids = next_tokens[:, None]
        use_cache = True

    return sequences


# ---------------------------------------------------------------------------
# TexTeller 3.0 backend (ONNX default, or PyTorch CPU/MPS)
# ---------------------------------------------------------------------------

class _TexTellerBackend:
    IMAGE_MEAN = 0.9545467
    IMAGE_STD = 0.15394445
    FIXED_IMG_SIZE = 448

    def __init__(
        self,
        *,
        model_id: str,
        device: str,
        use_onnx: bool,
        max_new_tokens: int,
        trim_border: bool,
        remove_style: bool,
        strip_delimiters: bool,
        local_files_only: bool,
    ) -> None:
        import torch
        from torchvision.transforms import v2
        from transformers import RobertaTokenizerFast

        self.model_id = model_id
        self.use_onnx = use_onnx
        self.max_new_tokens = max_new_tokens
        self.trim_border = trim_border
        self.remove_style = remove_style
        self.strip_delimiters = strip_delimiters

        self._transform = v2.Compose(
            [
                v2.ToImage(),
                v2.ToDtype(torch.uint8, scale=True),
                v2.Grayscale(),
                v2.Resize(
                    size=self.FIXED_IMG_SIZE - 1,
                    interpolation=v2.InterpolationMode.BICUBIC,
                    max_size=self.FIXED_IMG_SIZE,
                    antialias=True,
                ),
                v2.ToDtype(torch.float32, scale=True),
                v2.Normalize(mean=[self.IMAGE_MEAN], std=[self.IMAGE_STD]),
            ]
        )

        common_files = [
            "config.json",
            "generation_config.json",
            "added_tokens.json",
            "merges.txt",
            "special_tokens_map.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "vocab.json",
        ]

        if use_onnx:
            import onnxruntime as ort

            files = _download_hf_files(
                model_id,
                common_files + ["encoder_model.onnx", "decoder_model_merged.onnx"],
                local_files_only=local_files_only,
            )
            cache_dir = str(Path(files["config.json"]).parent)
            self.tokenizer = RobertaTokenizerFast.from_pretrained(
                cache_dir, local_files_only=True
            )
            # TexTeller 3.0 decodes starting from bos_token_id (0, <s>), matching
            # generation_config.json and VisionEncoderDecoderModel.generate().
            # (config["decoder"]["decoder_start_token_id"] is an unused TrOCR default = 2.)
            self.start_token_id = int(self.tokenizer.bos_token_id)
            self.eos_token_id = int(self.tokenizer.eos_token_id)
            self.pad_token_id = int(self.tokenizer.pad_token_id)

            providers, resolved_device = _ort_providers(device)
            sess_opts = ort.SessionOptions()
            self.encoder_sess = ort.InferenceSession(
                files["encoder_model.onnx"], sess_options=sess_opts, providers=providers
            )
            self.decoder_sess = ort.InferenceSession(
                files["decoder_model_merged.onnx"], sess_options=sess_opts, providers=providers
            )
            self.device = resolved_device
        else:
            from transformers import VisionEncoderDecoderModel

            if device == "mps":
                if not torch.backends.mps.is_available():
                    raise RuntimeError("Requested device='mps' but MPS is not available")
                torch_device = torch.device("mps")
            elif device == "cpu":
                torch_device = torch.device("cpu")
            else:
                raise ValueError(f"Unsupported PyTorch device {device!r} (expected 'cpu' or 'mps')")

            self.tokenizer = RobertaTokenizerFast.from_pretrained(
                model_id, local_files_only=local_files_only
            )
            self.pt_model = VisionEncoderDecoderModel.from_pretrained(
                model_id, local_files_only=local_files_only
            ).to(torch_device)
            self.pt_model.eval()
            self.torch_device = torch_device
            self.device = device

        self.info = {
            "device": self.device,
            "runtime": "onnx" if use_onnx else "pytorch",
            "model_id": model_id,
        }

    def _preprocess(self, paths: list[str]) -> Any:
        import numpy as np
        from PIL import Image
        import torch
        from torchvision.transforms import v2

        tensors = []
        for path in paths:
            with Image.open(path) as im:
                rgb = np.array(im.convert("RGB"), dtype=np.uint8)
            if self.trim_border:
                rgb = _trim_white_border(rgb)
            t = self._transform(rgb)
            pad_right = self.FIXED_IMG_SIZE - int(t.shape[2])
            pad_bottom = self.FIXED_IMG_SIZE - int(t.shape[1])
            t = v2.functional.pad(t, padding=[0, 0, pad_right, pad_bottom])
            tensors.append(t)
        return torch.stack(tensors, dim=0)

    def predict(self, paths: list[str]) -> list[str]:
        import torch

        pixel_values = self._preprocess(paths)
        if self.use_onnx:
            enc_hidden = self.encoder_sess.run(
                ["last_hidden_state"], {"pixel_values": pixel_values.numpy()}
            )[0]
            seqs = _greedy_decode_onnx(
                self.decoder_sess,
                enc_hidden,
                start_token_id=self.start_token_id,
                eos_token_id=self.eos_token_id,
                pad_token_id=self.pad_token_id,
                max_new_tokens=self.max_new_tokens,
            )
            preds = self.tokenizer.batch_decode(
                seqs, skip_special_tokens=True, clean_up_tokenization_spaces=False
            )
        else:
            with torch.inference_mode():
                generated = self.pt_model.generate(
                    pixel_values.to(self.torch_device),
                    max_new_tokens=self.max_new_tokens,
                    num_beams=1,
                    do_sample=False,
                    decoder_start_token_id=self.tokenizer.bos_token_id,
                    pad_token_id=self.tokenizer.pad_token_id,
                    eos_token_id=self.tokenizer.eos_token_id,
                    bos_token_id=self.tokenizer.bos_token_id,
                )
            preds = self.tokenizer.batch_decode(
                generated, skip_special_tokens=True, clean_up_tokenization_spaces=False
            )

        if self.strip_delimiters:
            preds = [_strip_math_delimiters(p) for p in preds]
        if self.remove_style:
            preds = [_remove_texteller_style(p) for p in preds]
        else:
            preds = [p.strip() for p in preds]
        return preds


# ---------------------------------------------------------------------------
# Pix2Text MFR 1.5 backend (ONNX only)
# ---------------------------------------------------------------------------

class _Pix2TextBackend:
    def __init__(
        self,
        *,
        model_id: str,
        device: str,
        max_new_tokens: int,
        local_files_only: bool,
    ) -> None:
        import onnxruntime as ort
        from tokenizers import Tokenizer

        self.model_id = model_id
        self.max_new_tokens = max_new_tokens

        files = _download_hf_files(
            model_id,
            [
                "config.json",
                "preprocessor_config.json",
                "tokenizer.json",
                "encoder_model.onnx",
                "decoder_model.onnx",
            ],
            local_files_only=local_files_only,
        )
        # Load tokenizer.json directly via HuggingFace `tokenizers` rather than
        # TrOCRProcessor, because pix2text-mfr-1.5's tokenizer_config.json has
        # `"extra_special_tokens": {}` (dict) which transformers>=5 rejects.
        self.tokenizer = Tokenizer.from_file(files["tokenizer.json"])

        with open(files["config.json"], encoding="utf-8") as f:
            cfg = json.load(f)
        self.start_token_id = int(cfg.get("decoder_start_token_id", 1))
        self.eos_token_id = int(cfg.get("eos_token_id", 2))
        self.pad_token_id = int(cfg.get("pad_token_id", 0))

        with open(files["preprocessor_config.json"], encoding="utf-8") as f:
            prep = json.load(f)
        size = prep.get("size", {"height": 384, "width": 384})
        self.img_height = int(size.get("height", 384))
        self.img_width = int(size.get("width", 384))
        self.image_mean = prep.get("image_mean", [0.5, 0.5, 0.5])
        self.image_std = prep.get("image_std", [0.5, 0.5, 0.5])

        providers, resolved_device = _ort_providers(device)
        sess_opts = ort.SessionOptions()
        self.encoder_sess = ort.InferenceSession(
            files["encoder_model.onnx"], sess_options=sess_opts, providers=providers
        )
        self.decoder_sess = ort.InferenceSession(
            files["decoder_model.onnx"], sess_options=sess_opts, providers=providers
        )
        self.info = {
            "device": resolved_device,
            "runtime": "onnx",
            "model_id": model_id,
        }

    def predict(self, paths: list[str]) -> list[str]:
        import numpy as np
        from PIL import Image

        mean = np.asarray(self.image_mean, dtype=np.float32).reshape(1, 1, 3)
        std = np.asarray(self.image_std, dtype=np.float32).reshape(1, 1, 3)
        batch = []
        for path in paths:
            with Image.open(path) as im:
                rgb = im.convert("RGB").resize(
                    (self.img_width, self.img_height), Image.Resampling.BICUBIC
                )
            arr = (np.asarray(rgb, dtype=np.float32) / 255.0 - mean) / std
            batch.append(arr.transpose(2, 0, 1))
        pixel_values = np.stack(batch, axis=0)

        enc_hidden = self.encoder_sess.run(
            ["last_hidden_state"], {"pixel_values": pixel_values}
        )[0]
        seqs = _greedy_decode_onnx(
            self.decoder_sess,
            enc_hidden,
            start_token_id=self.start_token_id,
            eos_token_id=self.eos_token_id,
            pad_token_id=self.pad_token_id,
            max_new_tokens=self.max_new_tokens,
        )
        preds = [self.tokenizer.decode(seq, skip_special_tokens=True) for seq in seqs]
        return [re.sub(r"\s+", " ", p).strip() for p in preds]


# ---------------------------------------------------------------------------
# Worker entrypoint
# ---------------------------------------------------------------------------

def _classify_load_error(exc: Exception) -> str:
    if isinstance(exc, ImportError):
        return "missing_dependency"
    name = type(exc).__name__
    if isinstance(exc, FileNotFoundError) or name in {
        "LocalEntryNotFoundError",
        "EntryNotFoundError",
        "RepositoryNotFoundError",
        "GatedRepoError",
        "HfHubHTTPError",
    }:
        return "missing_weights"
    return "load_error"


def _build_backend(args: argparse.Namespace) -> Any:
    if args.backend == "fake":
        return _FakeBackend()
    if args.backend == "texteller":
        return _TexTellerBackend(
            model_id=args.model_id or "OleehyO/TexTeller",
            device=args.device,
            use_onnx=not args.no_onnx,
            max_new_tokens=args.max_new_tokens,
            trim_border=not args.no_trim_border,
            remove_style=not args.keep_style,
            strip_delimiters=not args.keep_delimiters,
            local_files_only=args.local_files_only,
        )
    if args.backend == "pix2text":
        return _Pix2TextBackend(
            model_id=args.model_id or "breezedeus/pix2text-mfr-1.5",
            device=args.device,
            max_new_tokens=args.max_new_tokens,
            local_files_only=args.local_files_only,
        )
    raise ValueError(f"Unknown backend {args.backend!r}")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="DeepCursive formula judge worker")
    parser.add_argument("--backend", required=True, choices=["texteller", "pix2text", "fake"])
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--model-id", default=None)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--no-onnx", action="store_true")
    parser.add_argument("--no-trim-border", action="store_true")
    parser.add_argument("--keep-style", action="store_true")
    parser.add_argument("--keep-delimiters", action="store_true")
    parser.add_argument("--local-files-only", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    # Isolate protocol stdout (original fd 1) so C/C++/Python library logs on
    # stdout cannot corrupt the JSON-lines stream.
    protocol_fd = os.dup(1)
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    protocol_out = os.fdopen(protocol_fd, "w", encoding="utf-8", buffering=1)

    args = parse_args(argv)
    t0 = time.perf_counter()
    try:
        backend = _build_backend(args)
    except Exception as exc:
        traceback.print_exc(file=sys.stderr)
        _send(
            protocol_out,
            {
                "event": "error",
                "kind": _classify_load_error(exc),
                "error": f"{type(exc).__name__}: {exc}",
            },
        )
        return 1

    load_seconds = round(time.perf_counter() - t0, 3)
    _send(
        protocol_out,
        {
            "event": "ready",
            "backend": args.backend,
            "pid": os.getpid(),
            "load_seconds": load_seconds,
            "rss_mb": round(_rss_mb(), 1),
            **backend.info,
        },
    )

    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except json.JSONDecodeError as exc:
            _send(
                protocol_out,
                {"id": None, "ok": False, "kind": "protocol_error", "error": str(exc)},
            )
            continue

        cmd = req.get("cmd")
        if cmd == "close":
            break
        req_id = req.get("id")
        if cmd != "read":
            _send(
                protocol_out,
                {
                    "id": req_id,
                    "ok": False,
                    "kind": "protocol_error",
                    "error": f"Unknown command {cmd!r}",
                },
            )
            continue

        paths = req.get("paths")
        if not isinstance(paths, list) or not all(isinstance(p, str) for p in paths):
            _send(
                protocol_out,
                {
                    "id": req_id,
                    "ok": False,
                    "kind": "protocol_error",
                    "error": "'paths' must be a list of file paths",
                },
            )
            continue

        try:
            preds = backend.predict(paths)
            _send(
                protocol_out,
                {
                    "id": req_id,
                    "ok": True,
                    "predictions": preds,
                    "rss_mb": round(_rss_mb(), 1),
                },
            )
        except Exception as exc:
            traceback.print_exc(file=sys.stderr)
            _send(
                protocol_out,
                {
                    "id": req_id,
                    "ok": False,
                    "kind": "inference_error",
                    "error": f"{type(exc).__name__}: {exc}",
                },
            )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
