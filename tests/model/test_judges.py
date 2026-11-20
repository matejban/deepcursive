"""Unit tests for the formula-recognition judge wrapper and worker protocol.

All non-@pytest.mark.judge tests run inside the main .venv without ML packages
and without network access.
"""

from __future__ import annotations

from pathlib import Path
import sys
import textwrap

import numpy as np
from PIL import Image
import pytest

from deepcursive.eval import (
    FakeJudge,
    Judge,
    JudgeError,
    Pix2TextJudge,
    SubprocessJudge,
    TexTellerJudge,
    eval_env_available,
)
from deepcursive.raster import rasterize


def _img(width: int, height: int = 32, value: int = 200) -> Image.Image:
    return Image.new("L", (width, height), color=value)


def _write_worker(tmp_path: Path, body: str, name: str = "fake_worker.py") -> Path:
    path = tmp_path / name
    path.write_text(textwrap.dedent(body), encoding="utf-8")
    return path


def test_fake_judge_modes_and_protocol():
    const = FakeJudge("a+b")
    assert isinstance(const, Judge)
    assert const.read([]) == []
    assert const.read([_img(10), _img(20)]) == ["a+b", "a+b"]
    assert const.call_sizes == [0, 2]

    fn = FakeJudge(lambda im: f"w={im.width}")
    assert fn.read([_img(16), _img(48)]) == ["w=16", "w=48"]

    seq = FakeJudge(["x^{2}", "y+1", "z"])
    with seq:
        assert seq.read([_img(10), _img(12)]) == ["x^{2}", "y+1"]
        assert seq.read([_img(14)]) == ["z"]
        with pytest.raises(JudgeError, match="exhausted"):
            seq.read([_img(16)])


def test_subprocess_judge_batches_order_and_single_load(tmp_path: Path):
    start_log = tmp_path / "starts.log"
    seen_dirs = tmp_path / "dirs.log"
    worker = _write_worker(
        tmp_path,
        f"""
        import json, os, sys
        from pathlib import Path
        from PIL import Image

        with open({str(start_log)!r}, "a", encoding="utf-8") as f:
            f.write(f"{{os.getpid()}}\\n")

        print(json.dumps({{"event": "ready", "backend": "test", "pid": os.getpid()}}), flush=True)
        for line in sys.stdin:
            req = json.loads(line)
            if req.get("cmd") == "close":
                break
            paths = req["paths"]
            with open({str(seen_dirs)!r}, "a", encoding="utf-8") as f:
                f.write(str(Path(paths[0]).parent) + "\\n")
            preds = []
            for p in paths:
                with Image.open(p) as im:
                    preds.append(f"{{im.width}}x{{im.height}}:{{im.getpixel((0, 0))}}")
            print(json.dumps({{"id": req["id"], "ok": True, "predictions": preds}}), flush=True)
        """,
    )

    judge = SubprocessJudge(
        "test",
        command=[sys.executable, str(worker)],
        batch_size=3,
        startup_timeout=10.0,
        request_timeout=10.0,
    )
    assert isinstance(judge, Judge)

    # Empty read must not launch the worker.
    assert judge.read([]) == []
    assert not judge.is_running
    assert not start_log.exists()

    images_a = [_img(10 + 5 * i, height=24, value=50 + 10 * i) for i in range(7)]
    images_b = [_img(80, height=20, value=123), _img(90, height=20, value=45)]

    with judge:
        out_a = judge.read(images_a)
        assert judge.is_running
        out_b = judge.read(images_b)

    assert not judge.is_running
    assert out_a == [f"{10 + 5 * i}x24:{50 + 10 * i}" for i in range(7)]
    assert out_b == ["80x20:123", "90x20:45"]

    # Loaded once across 4 batches (3 + 3 + 1 + 2).
    starts = start_log.read_text(encoding="utf-8").strip().splitlines()
    assert len(starts) == 1
    assert judge.worker_info["pid"] == int(starts[0])

    # Every batch used a temp dir that was cleaned up immediately afterward.
    batch_dirs = seen_dirs.read_text(encoding="utf-8").strip().splitlines()
    assert len(batch_dirs) == 4
    assert all(not Path(d).exists() for d in batch_dirs)


def test_subprocess_judge_missing_env_and_validation(tmp_path: Path):
    missing_py = tmp_path / "no-venv" / "bin" / "python"
    judge = TexTellerJudge(python_executable=missing_py)
    with pytest.raises(JudgeError, match=r"\.venv-eval"):
        judge.read([_img(16)])

    missing_script = tmp_path / "missing_worker.py"
    judge_bad_script = Pix2TextJudge(
        python_executable=sys.executable, worker_script=missing_script
    )
    with pytest.raises(JudgeError, match="worker script not found"):
        judge_bad_script.read([_img(16)])

    with pytest.raises(ValueError, match="batch_size"):
        SubprocessJudge("x", batch_size=0)

    with pytest.raises(TypeError, match="PIL.Image.Image"):
        SubprocessJudge("x", command=[sys.executable]).read(["not-an-image"])  # type: ignore[list-item]


def test_subprocess_judge_startup_errors(tmp_path: Path):
    # Structured startup error (e.g. missing weights).
    w_weights = _write_worker(
        tmp_path,
        """
        import json, sys
        print(json.dumps({
            "event": "error",
            "kind": "missing_weights",
            "error": "Model weights not found in local cache",
        }), flush=True)
        sys.exit(1)
        """,
        name="missing_weights.py",
    )
    j1 = SubprocessJudge("w", command=[sys.executable, str(w_weights)])
    with pytest.raises(JudgeError, match=r"missing_weights.*not found in local cache"):
        j1.read([_img(16)])
    assert not j1.is_running

    # Unhandled crash during startup.
    w_crash = _write_worker(
        tmp_path,
        """
        import sys
        print("fatal import error: no onnxruntime", file=sys.stderr, flush=True)
        sys.exit(3)
        """,
        name="startup_crash.py",
    )
    j2 = SubprocessJudge("w", command=[sys.executable, str(w_crash)])
    with pytest.raises(JudgeError, match=r"exit code 3[\s\S]*no onnxruntime"):
        j2.read([_img(16)])
    assert not j2.is_running


def test_subprocess_judge_crash_mid_batch(tmp_path: Path):
    worker = _write_worker(
        tmp_path,
        """
        import json, sys
        print(json.dumps({"event": "ready"}), flush=True)
        count = 0
        for line in sys.stdin:
            req = json.loads(line)
            if req.get("cmd") == "close":
                break
            count += 1
            if count == 2:
                print("boom on batch 2", file=sys.stderr, flush=True)
                sys.exit(42)
            print(json.dumps({"id": req["id"], "ok": True, "predictions": ["ok"] * len(req["paths"])}), flush=True)
        """,
    )
    judge = SubprocessJudge("crasher", command=[sys.executable, str(worker)], batch_size=2)
    with pytest.raises(JudgeError, match=r"exit code 42[\s\S]*boom on batch 2"):
        judge.read([_img(10), _img(10), _img(10)])
    assert not judge.is_running


@pytest.mark.parametrize(
    "reply_expr,match",
    [
        ("'not valid json'", "invalid JSON"),
        ('json.dumps({"id": 999, "ok": True, "predictions": ["a"]})', "protocol mismatch"),
        ('json.dumps({"id": req["id"], "ok": True, "predictions": ["only-one"]})', "returned 1 predictions"),
        ('json.dumps({"id": req["id"], "ok": False, "kind": "bad_image", "error": "corrupt png"})', "corrupt png"),
    ],
)
def test_subprocess_judge_bad_replies(tmp_path: Path, reply_expr: str, match: str):
    worker = _write_worker(
        tmp_path,
        f"""
        import json, sys
        print(json.dumps({{"event": "ready"}}), flush=True)
        for line in sys.stdin:
            req = json.loads(line)
            if req.get("cmd") == "close":
                break
            print({reply_expr}, flush=True)
        """,
    )
    judge = SubprocessJudge("bad", command=[sys.executable, str(worker)], batch_size=2)
    try:
        with pytest.raises(JudgeError, match=match):
            judge.read([_img(10), _img(12)])
    finally:
        judge.close()


def test_subprocess_judge_timeout(tmp_path: Path):
    worker = _write_worker(
        tmp_path,
        """
        import json, sys, time
        print(json.dumps({"event": "ready"}), flush=True)
        for line in sys.stdin:
            time.sleep(5)
        """,
    )
    judge = SubprocessJudge(
        "slow",
        command=[sys.executable, str(worker)],
        startup_timeout=5.0,
        request_timeout=0.3,
    )
    with pytest.raises(JudgeError, match="timed out"):
        judge.read([_img(10)])
    assert not judge.is_running


def test_real_worker_script_fake_backend():
    """Exercise scripts/judge_worker.py directly using the main Python (no ML deps)."""
    with SubprocessJudge(
        "fake",
        python_executable=sys.executable,
        batch_size=2,
        startup_timeout=10.0,
        request_timeout=10.0,
    ) as judge:
        preds = judge.read([_img(20, 10), _img(30, 12), _img(40, 14)])
    assert preds == ["fake:20x10", "fake:30x12", "fake:40x14"]


@pytest.mark.judge
@pytest.mark.skipif(not eval_env_available(), reason=".venv-eval not installed")
def test_texteller_judge_real_inference():
    # Draw simple handwritten-like strokes: "x" and "1 + 1"
    x_strokes = [
        np.array([[0.0, 0.0], [100.0, 100.0]], dtype=np.float32),
        np.array([[100.0, 0.0], [0.0, 100.0]], dtype=np.float32),
    ]
    plus_strokes = [
        np.array([[0.0, 0.0], [0.0, 100.0]], dtype=np.float32),
        np.array([[60.0, 50.0], [140.0, 50.0]], dtype=np.float32),
        np.array([[100.0, 10.0], [100.0, 90.0]], dtype=np.float32),
        np.array([[200.0, 0.0], [200.0, 100.0]], dtype=np.float32),
    ]
    images = [rasterize(x_strokes, height=96), rasterize(plus_strokes, height=96)]
    with TexTellerJudge(device="cpu", batch_size=2, max_new_tokens=64) as judge:
        preds = judge.read(images)
    assert len(preds) == 2
    assert all(isinstance(p, str) and len(p.strip()) > 0 for p in preds)
