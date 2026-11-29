#!/usr/bin/env python3
"""Persistent text-recognition worker launched inside ``data/ext/venv-reader``.

Speaks the exact line-delimited JSON protocol expected by
:class:`deepcursive.eval.judges.SubprocessJudge`:

  Startup -> {"event": "ready", "backend": ..., "device": ..., "pid": ...}
          or {"event": "error", "kind": ..., "error": ...}
  Request <- {"cmd": "read", "id": 1, "paths": ["/tmp/.../0.png", ...]}
  Reply   -> {"id": 1, "ok": true, "predictions": ["...", ...]}
          or {"id": 1, "ok": false, "kind": ..., "error": ...}
  Close   <- {"cmd": "close"}

Supported local-only backends: ``apple-vision``, ``qwen3vl``, ``trocr``,
``easyocr``. Nothing is ever sent to any external API.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import traceback
from typing import Any, Callable, TextIO


def _send(stream: TextIO, payload: dict[str, Any]) -> None:
    stream.write(json.dumps(payload, ensure_ascii=False) + "\n")
    stream.flush()


def _rss_mb() -> float:
    try:
        import resource

        usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        # macOS reports bytes, Linux reports KiB.
        divisor = (1024 * 1024) if sys.platform == "darwin" else 1024
        return float(usage) / divisor
    except Exception:
        return 0.0


def _pick_device(requested: str) -> str:
    if requested != "auto":
        return requested
    import torch

    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def _load_apple_vision(args: argparse.Namespace) -> tuple[Callable[[list[str]], list[str]], str]:
    if sys.platform != "darwin":
        raise RuntimeError("apple-vision backend requires macOS (darwin)")
    import Vision  # type: ignore[import-not-found]

    langs = [s.strip() for s in args.languages.split(",") if s.strip()] if args.languages else []
    auto_detect = bool(args.auto_detect)
    use_corr = not bool(args.no_language_correction)
    min_h = float(args.min_text_height)

    def _predict(paths: list[str]) -> list[str]:
        out: list[str] = []
        for path in paths:
            data = Path(path).read_bytes()
            req = Vision.VNRecognizeTextRequest.alloc().init()
            req.setRecognitionLevel_(Vision.VNRequestTextRecognitionLevelAccurate)
            req.setUsesLanguageCorrection_(use_corr)
            if min_h >= 0.0:
                req.setMinimumTextHeight_(min_h)
            if auto_detect:
                req.setAutomaticallyDetectsLanguage_(True)
            elif langs:
                req.setRecognitionLanguages_(langs)
            handler = Vision.VNImageRequestHandler.alloc().initWithData_options_(data, None)
            ok, err = handler.performRequests_error_([req], None)
            if not ok and err is not None:
                raise RuntimeError(f"Apple Vision failed on {path}: {err}")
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

    return _predict, "ane/cpu"


def _load_qwen3vl(args: argparse.Namespace) -> tuple[Callable[[list[str]], list[str]], str]:
    from PIL import Image
    import torch
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    device = _pick_device(args.device)
    dtype = torch.bfloat16 if device in ("mps", "cuda") else torch.float32
    processor = AutoProcessor.from_pretrained(
        args.model_id, local_files_only=bool(args.local_files_only)
    )
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        args.model_id,
        dtype=dtype,
        local_files_only=bool(args.local_files_only),
    ).to(device).eval()
    prompt = str(args.prompt)
    max_tokens = int(args.max_new_tokens)

    def _predict(paths: list[str]) -> list[str]:
        out: list[str] = []
        for path in paths:
            with Image.open(path) as im:
                rgb = im.convert("RGB")
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": rgb},
                        {"type": "text", "text": prompt},
                    ],
                }
            ]
            inputs = processor.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
                return_dict=True,
                return_tensors="pt",
            ).to(device)
            with torch.no_grad():
                ids = model.generate(**inputs, max_new_tokens=max_tokens, do_sample=False)
            trimmed = ids[:, inputs.input_ids.shape[1] :]
            txt = processor.batch_decode(trimmed, skip_special_tokens=True)[0].strip()
            out.append(" ".join(txt.splitlines()).strip())
        if device == "mps":
            torch.mps.synchronize()
        return out

    return _predict, device


def _load_trocr(args: argparse.Namespace) -> tuple[Callable[[list[str]], list[str]], str]:
    from PIL import Image
    import torch
    from transformers import TrOCRProcessor, VisionEncoderDecoderModel

    device = _pick_device(args.device)
    processor = TrOCRProcessor.from_pretrained(
        args.model_id, local_files_only=bool(args.local_files_only)
    )
    model = VisionEncoderDecoderModel.from_pretrained(
        args.model_id, local_files_only=bool(args.local_files_only)
    ).to(device).eval()
    max_tokens = int(args.max_new_tokens)

    def _predict(paths: list[str]) -> list[str]:
        imgs: list[Image.Image] = []
        for path in paths:
            with Image.open(path) as im:
                imgs.append(im.convert("RGB"))
        with torch.no_grad():
            px = processor(images=imgs, return_tensors="pt").pixel_values.to(device)
            ids = model.generate(px, max_new_tokens=max_tokens)
            decoded = processor.batch_decode(ids, skip_special_tokens=True)
        if device == "mps":
            torch.mps.synchronize()
        return [s.strip() for s in decoded]

    return _predict, device


def _load_easyocr(args: argparse.Namespace) -> tuple[Callable[[list[str]], list[str]], str]:
    import easyocr  # type: ignore[import-not-found]
    import numpy as np
    from PIL import Image

    langs = [s.strip() for s in args.languages.split(",") if s.strip()] or ["hr"]
    use_gpu = not bool(args.cpu)
    mode = str(args.easyocr_mode)
    reader = easyocr.Reader(langs, gpu=use_gpu, verbose=False)

    def _predict(paths: list[str]) -> list[str]:
        out: list[str] = []
        for path in paths:
            with Image.open(path) as im:
                arr = np.asarray(im.convert("RGB"))
            if mode == "recognize":
                res = reader.recognize(arr, detail=0, paragraph=False)
                out.append(" ".join(str(x) for x in res).strip())
            else:
                res = reader.readtext(arr, detail=1, paragraph=False)
                res.sort(key=lambda item: min(pt[0] for pt in item[0]))
                out.append(" ".join(str(item[1]) for item in res).strip())
        return out

    return _predict, ("gpu" if use_gpu else "cpu")


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Persistent local text-judge worker.")
    p.add_argument(
        "--backend",
        required=True,
        choices=["apple-vision", "qwen3vl", "trocr", "easyocr"],
    )
    p.add_argument("--model-id", default="Qwen/Qwen3-VL-2B-Instruct")
    p.add_argument("--device", default="auto")
    p.add_argument("--prompt", default="Transcribe the handwritten text in this image. Output ONLY the text.")
    p.add_argument("--max-new-tokens", type=int, default=64)
    p.add_argument("--local-files-only", action="store_true")
    p.add_argument("--languages", default="")
    p.add_argument("--auto-detect", action="store_true")
    p.add_argument("--no-language-correction", action="store_true")
    p.add_argument("--min-text-height", type=float, default=0.0)
    p.add_argument("--easyocr-mode", default="recognize", choices=["recognize", "readtext"])
    p.add_argument("--cpu", action="store_true")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    # Isolate protocol stdout from noisy library prints.
    proto_fd = os.dup(1)
    os.dup2(2, 1)
    proto_out = os.fdopen(proto_fd, "w", encoding="utf-8", buffering=1)

    loaders = {
        "apple-vision": _load_apple_vision,
        "qwen3vl": _load_qwen3vl,
        "trocr": _load_trocr,
        "easyocr": _load_easyocr,
    }
    try:
        predict, device = loaders[args.backend](args)
    except Exception as exc:
        _send(
            proto_out,
            {
                "event": "error",
                "kind": type(exc).__name__,
                "error": f"{exc}\n{traceback.format_exc()}",
            },
        )
        return 1

    _send(
        proto_out,
        {
            "event": "ready",
            "backend": args.backend,
            "device": device,
            "pid": os.getpid(),
            "rss_mb": round(_rss_mb(), 1),
        },
    )

    for raw in sys.stdin:
        raw = raw.strip()
        if not raw:
            continue
        try:
            req = json.loads(raw)
        except json.JSONDecodeError as exc:
            _send(proto_out, {"id": None, "ok": False, "kind": "bad_json", "error": str(exc)})
            continue
        cmd = req.get("cmd")
        if cmd == "close":
            break
        req_id = req.get("id")
        if cmd != "read":
            _send(
                proto_out,
                {"id": req_id, "ok": False, "kind": "unknown_cmd", "error": f"Unknown cmd {cmd!r}"},
            )
            continue
        paths = req.get("paths") or []
        try:
            preds = predict([str(p) for p in paths])
            _send(
                proto_out,
                {
                    "id": req_id,
                    "ok": True,
                    "predictions": preds,
                    "rss_mb": round(_rss_mb(), 1),
                },
            )
        except Exception as exc:
            _send(
                proto_out,
                {
                    "id": req_id,
                    "ok": False,
                    "kind": type(exc).__name__,
                    "error": f"{exc}\n{traceback.format_exc()}",
                },
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
