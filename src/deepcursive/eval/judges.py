"""Formula-recognition judges: image -> LaTeX wrappers over isolated workers.

Real recognizers (TexTeller 3.0, Pix2Text MFR 1.5) depend on ONNX Runtime and
HuggingFace libraries that live in a separate ``.venv-eval`` virtual
environment. The main process never imports those packages; instead,
:class:`SubprocessJudge` launches ``scripts/judge_worker.py`` inside
``.venv-eval`` once and sends batched PNG paths over a line-delimited JSON
protocol on stdin/stdout.
"""

from __future__ import annotations

import atexit
from collections import deque
from collections.abc import Callable, Mapping, Sequence
import json
import os
from pathlib import Path
import queue
import subprocess
import tempfile
import threading
from typing import Any, Protocol, runtime_checkable
import weakref

from PIL import Image

from ..paths import REPO_ROOT


class JudgeError(RuntimeError):
    """Raised when a judge cannot start, crashes, or returns an invalid reply."""


@runtime_checkable
class Judge(Protocol):
    """Interface every formula recognizer implements."""

    name: str

    def read(self, images: Sequence[Image.Image]) -> list[str]:
        """Recognize handwritten formula images and return one LaTeX string each."""
        ...


def default_eval_python() -> Path:
    """Path to the isolated evaluation Python interpreter.

    ``DEEPCURSIVE_EVAL_PYTHON`` overrides the default ``<repo>/.venv-eval/bin/python``
    (or ``.venv-eval/Scripts/python.exe`` on Windows).
    """
    env = os.environ.get("DEEPCURSIVE_EVAL_PYTHON")
    if env:
        return Path(env).expanduser()
    if os.name == "nt":
        win_py = REPO_ROOT / ".venv-eval" / "Scripts" / "python.exe"
        if win_py.is_file():
            return win_py
    return REPO_ROOT / ".venv-eval" / "bin" / "python"


def default_worker_script() -> Path:
    return REPO_ROOT / "scripts" / "judge_worker.py"


def eval_env_available(python_executable: str | Path | None = None) -> bool:
    """Return True if the isolated evaluation Python interpreter exists."""
    path = Path(python_executable) if python_executable is not None else default_eval_python()
    return path.is_file()


class FakeJudge:
    """Deterministic in-process judge for unit tests.

    ``responses`` may be:
    - a single ``str`` returned for every image;
    - a callable ``(Image.Image) -> str`` evaluated per image;
    - a sequence of strings consumed sequentially across :meth:`read` calls.
    """

    def __init__(
        self,
        responses: str | Sequence[str] | Callable[[Image.Image], str] = "x",
        *,
        name: str = "fake",
    ) -> None:
        self.name = name
        self._responses = responses
        self._cursor = 0
        self.call_sizes: list[int] = []

    def read(self, images: Sequence[Image.Image]) -> list[str]:
        imgs = list(images)
        self.call_sizes.append(len(imgs))
        if not imgs:
            return []
        if isinstance(self._responses, str):
            return [self._responses] * len(imgs)
        if callable(self._responses):
            return [str(self._responses(img)) for img in imgs]
        end = self._cursor + len(imgs)
        if end > len(self._responses):
            raise JudgeError(
                f"FakeJudge exhausted: needed {end} responses, only {len(self._responses)} provided"
            )
        out = [str(item) for item in self._responses[self._cursor : end]]
        self._cursor = end
        return out

    def close(self) -> None:
        pass

    def __enter__(self) -> FakeJudge:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


def _close_weakref(ref: weakref.ReferenceType[SubprocessJudge]) -> None:
    judge = ref()
    if judge is not None:
        judge.close()


class SubprocessJudge:
    """Persistent worker-process judge speaking line-delimited JSON on stdio.

    The worker is started lazily on the first non-empty :meth:`read` call and
    reused across calls so model weights are loaded only once. Call
    :meth:`close` (or use as a context manager) to shut the worker down cleanly.
    """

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
        env: Mapping[str, str] | None = None,
    ) -> None:
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")
        self.backend = backend
        self.name = name or backend
        self.python_executable = (
            Path(python_executable) if python_executable is not None else default_eval_python()
        )
        self.worker_script = (
            Path(worker_script) if worker_script is not None else default_worker_script()
        )
        self._custom_command = list(command) if command is not None else None
        self._extra_args = list(extra_args)
        self.batch_size = batch_size
        self.startup_timeout = startup_timeout
        self.request_timeout = request_timeout
        self._env_overrides = dict(env) if env is not None else None

        self._proc: subprocess.Popen[str] | None = None
        self._stdout_queue: queue.Queue[str | None] | None = None
        self._stdout_thread: threading.Thread | None = None
        self._stderr_lines: deque[str] = deque(maxlen=60)
        self._stderr_thread: threading.Thread | None = None
        self._next_id = 0
        self.worker_info: dict[str, Any] = {}
        self.last_rss_mb: float | None = None
        self.peak_rss_mb: float | None = None

        atexit.register(_close_weakref, weakref.ref(self))

    @property
    def is_running(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def _build_command(self) -> list[str]:
        if self._custom_command is not None:
            return list(self._custom_command)
        if not self.python_executable.is_file():
            raise JudgeError(
                f"Eval environment not found at {self.python_executable}. "
                "Create .venv-eval and install requirements-eval.txt, "
                "or set DEEPCURSIVE_EVAL_PYTHON."
            )
        if not self.worker_script.is_file():
            raise JudgeError(f"Judge worker script not found at {self.worker_script}.")
        return [
            str(self.python_executable),
            str(self.worker_script),
            "--backend",
            self.backend,
            *self._extra_args,
        ]

    def _stderr_tail(self) -> str:
        if self._stderr_thread is not None:
            self._stderr_thread.join(timeout=1.0)
        lines = [line.rstrip("\r\n") for line in self._stderr_lines if line.strip()]
        if not lines:
            return "(no stderr output)"
        return "\n".join(lines[-20:])

    def _start(self) -> None:
        cmd = self._build_command()
        env = os.environ.copy()
        if self._env_overrides:
            env.update(self._env_overrides)
        env.setdefault("PYTHONUNBUFFERED", "1")

        self._stderr_lines = deque(maxlen=60)
        try:
            proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                bufsize=1,
                env=env,
            )
        except OSError as exc:
            raise JudgeError(f"Failed to launch {self.name} judge worker ({cmd[0]}): {exc}") from exc

        assert proc.stdin is not None and proc.stdout is not None and proc.stderr is not None
        out_queue: queue.Queue[str | None] = queue.Queue()

        def _pump_stdout() -> None:
            try:
                assert proc.stdout is not None
                for line in proc.stdout:
                    out_queue.put(line)
            finally:
                out_queue.put(None)

        def _pump_stderr() -> None:
            assert proc.stderr is not None
            for line in proc.stderr:
                self._stderr_lines.append(line)

        self._proc = proc
        self._stdout_queue = out_queue
        self._stdout_thread = threading.Thread(
            target=_pump_stdout, name=f"judge-{self.name}-stdout", daemon=True
        )
        self._stderr_thread = threading.Thread(
            target=_pump_stderr, name=f"judge-{self.name}-stderr", daemon=True
        )
        self._stdout_thread.start()
        self._stderr_thread.start()

        msg = self._read_message(timeout=self.startup_timeout, context="during startup")
        event = msg.get("event")
        if event == "ready":
            self.worker_info = dict(msg)
            self._record_rss(msg.get("rss_mb"))
            return
        if event == "error":
            kind = msg.get("kind", "startup_error")
            detail = msg.get("error", "unknown worker startup error")
            self._terminate_and_reset()
            raise JudgeError(f"{self.name} judge failed to start ({kind}): {detail}")
        self._terminate_and_reset()
        raise JudgeError(
            f"{self.name} judge returned unexpected startup message: {msg!r}"
        )

    def _read_message(self, *, timeout: float, context: str) -> dict[str, Any]:
        assert self._stdout_queue is not None and self._proc is not None
        try:
            raw = self._stdout_queue.get(timeout=timeout)
        except queue.Empty as exc:
            self._terminate_and_reset()
            raise JudgeError(
                f"{self.name} judge timed out after {timeout:.1f}s {context}.\n"
                f"Worker stderr:\n{self._stderr_tail()}"
            ) from exc

        if raw is None:
            rc = self._proc.poll()
            if rc is None:
                try:
                    rc = self._proc.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    rc = None
            stderr = self._stderr_tail()
            self._terminate_and_reset()
            raise JudgeError(
                f"{self.name} judge worker exited unexpectedly {context} "
                f"(exit code {rc}).\nWorker stderr:\n{stderr}"
            )

        try:
            data = json.loads(raw)
        except json.JSONDecodeError as exc:
            self._terminate_and_reset()
            raise JudgeError(
                f"{self.name} judge worker emitted invalid JSON {context}: {raw!r}\n"
                f"Worker stderr:\n{self._stderr_tail()}"
            ) from exc

        if not isinstance(data, dict):
            self._terminate_and_reset()
            raise JudgeError(
                f"{self.name} judge worker emitted non-object JSON {context}: {data!r}"
            )
        return data

    def _ensure_started(self) -> None:
        if self._proc is None:
            self._start()
            return
        rc = self._proc.poll()
        if rc is not None:
            stderr = self._stderr_tail()
            self._terminate_and_reset()
            raise JudgeError(
                f"{self.name} judge worker died before request (exit code {rc}).\n"
                f"Worker stderr:\n{stderr}"
            )

    def read(self, images: Sequence[Image.Image]) -> list[str]:
        imgs = list(images)
        if not imgs:
            return []
        for idx, img in enumerate(imgs):
            if not isinstance(img, Image.Image):
                raise TypeError(f"images[{idx}] must be a PIL.Image.Image, got {type(img).__name__}")

        self._ensure_started()
        results: list[str] = []
        for start in range(0, len(imgs), self.batch_size):
            batch = imgs[start : start + self.batch_size]
            results.extend(self._read_batch(batch))
        return results

    def _read_batch(self, batch: list[Image.Image]) -> list[str]:
        assert self._proc is not None and self._proc.stdin is not None
        self._next_id += 1
        req_id = self._next_id

        with tempfile.TemporaryDirectory(prefix="deepcursive-judge-") as tmpdir:
            paths: list[str] = []
            for idx, img in enumerate(batch):
                path = Path(tmpdir) / f"{idx:06d}.png"
                img.save(path, format="PNG")
                paths.append(str(path))

            payload = json.dumps({"cmd": "read", "id": req_id, "paths": paths}) + "\n"
            try:
                self._proc.stdin.write(payload)
                self._proc.stdin.flush()
            except OSError as exc:
                rc = self._proc.poll()
                if rc is None:
                    try:
                        rc = self._proc.wait(timeout=2.0)
                    except subprocess.TimeoutExpired:
                        rc = None
                stderr = self._stderr_tail()
                self._terminate_and_reset()
                raise JudgeError(
                    f"Failed to send batch {req_id} to {self.name} judge worker "
                    f"(exit code {rc}): {exc}\nWorker stderr:\n{stderr}"
                ) from exc

            resp = self._read_message(
                timeout=self.request_timeout,
                context=f"on batch {req_id} ({len(batch)} images)",
            )

        if resp.get("id") != req_id:
            self._terminate_and_reset()
            raise JudgeError(
                f"{self.name} judge protocol mismatch: expected id={req_id}, got {resp.get('id')!r}"
            )
        if not resp.get("ok", False):
            kind = resp.get("kind", "inference_error")
            detail = resp.get("error", "unknown worker error")
            raise JudgeError(f"{self.name} judge inference failed ({kind}): {detail}")

        preds = resp.get("predictions")
        if not isinstance(preds, list) or len(preds) != len(batch):
            self._terminate_and_reset()
            got = len(preds) if isinstance(preds, list) else type(preds).__name__
            raise JudgeError(
                f"{self.name} judge returned {got} predictions for batch of {len(batch)}"
            )
        if not all(isinstance(item, str) for item in preds):
            self._terminate_and_reset()
            raise JudgeError(f"{self.name} judge returned non-string prediction in {preds!r}")
        self._record_rss(resp.get("rss_mb"))
        return preds

    def _record_rss(self, rss_mb: Any) -> None:
        if isinstance(rss_mb, (int, float)) and rss_mb > 0:
            val = float(rss_mb)
            self.last_rss_mb = val
            if self.peak_rss_mb is None or val > self.peak_rss_mb:
                self.peak_rss_mb = val

    def _terminate_and_reset(self) -> None:
        proc = self._proc
        self._proc = None
        self._stdout_queue = None
        if proc is None:
            return
        try:
            if proc.stdin is not None and not proc.stdin.closed:
                proc.stdin.close()
        except OSError:
            pass
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=2.0)
        for stream in (proc.stdout, proc.stderr):
            try:
                if stream is not None and not stream.closed:
                    stream.close()
            except OSError:
                pass

    def close(self) -> None:
        proc = self._proc
        if proc is None:
            return
        if proc.poll() is None and proc.stdin is not None and not proc.stdin.closed:
            try:
                proc.stdin.write(json.dumps({"cmd": "close"}) + "\n")
                proc.stdin.flush()
                proc.stdin.close()
                proc.wait(timeout=5.0)
            except (OSError, subprocess.TimeoutExpired):
                pass
        self._terminate_and_reset()

    def __enter__(self) -> SubprocessJudge:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


class TexTellerJudge(SubprocessJudge):
    """TexTeller 3.0 handwritten/printed formula recognizer (``OleehyO/TexTeller``).

    Defaults reflect M4 calibration on ``deepcursive.raster.rasterize`` images:
    CPU ONNX runtime, ``batch_size=4`` (~3.1 GB RSS vs ~4.6 GB at batch 8), and
    ``trim_border=False`` to preserve the white margin around strokes.
    """

    def __init__(
        self,
        *,
        device: str = "cpu",
        use_onnx: bool = True,
        model_id: str = "OleehyO/TexTeller",
        batch_size: int = 4,
        max_new_tokens: int = 512,
        trim_border: bool = False,
        remove_style: bool = True,
        strip_delimiters: bool = True,
        local_files_only: bool = False,
        python_executable: str | Path | None = None,
        worker_script: str | Path | None = None,
        startup_timeout: float = 300.0,
        request_timeout: float = 300.0,
    ) -> None:
        extra_args = [
            "--device",
            device,
            "--model-id",
            model_id,
            "--max-new-tokens",
            str(max_new_tokens),
        ]
        if not use_onnx:
            extra_args.append("--no-onnx")
        if not trim_border:
            extra_args.append("--no-trim-border")
        if not remove_style:
            extra_args.append("--keep-style")
        if not strip_delimiters:
            extra_args.append("--keep-delimiters")
        if local_files_only:
            extra_args.append("--local-files-only")
        super().__init__(
            backend="texteller",
            name="texteller",
            python_executable=python_executable,
            worker_script=worker_script,
            extra_args=extra_args,
            batch_size=batch_size,
            startup_timeout=startup_timeout,
            request_timeout=request_timeout,
        )


class Pix2TextJudge(SubprocessJudge):
    """Pix2Text MFR 1.5 ONNX formula recognizer (``breezedeus/pix2text-mfr-1.5``)."""

    def __init__(
        self,
        *,
        device: str = "cpu",
        model_id: str = "breezedeus/pix2text-mfr-1.5",
        batch_size: int = 8,
        max_new_tokens: int = 512,
        local_files_only: bool = False,
        python_executable: str | Path | None = None,
        worker_script: str | Path | None = None,
        startup_timeout: float = 300.0,
        request_timeout: float = 300.0,
    ) -> None:
        extra_args = [
            "--device",
            device,
            "--model-id",
            model_id,
            "--max-new-tokens",
            str(max_new_tokens),
        ]
        if local_files_only:
            extra_args.append("--local-files-only")
        super().__init__(
            backend="pix2text",
            name="pix2text",
            python_executable=python_executable,
            worker_script=worker_script,
            extra_args=extra_args,
            batch_size=batch_size,
            startup_timeout=startup_timeout,
            request_timeout=request_timeout,
        )
