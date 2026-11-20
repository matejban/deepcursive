"""Memory ceiling: readings, the guard, and a clean stop of the trainer."""

import pytest
import torch

from .conftest import TINY_PRESET
from deepcursive.model import memory, net
from deepcursive.model.train import TrainConfig, resolve_max_memory_gb, train
from .test_train import tiny_config


def test_process_memory_is_measured():
    readings = memory.memory_snapshot(torch.device("cpu"))
    assert set(readings) == {"rss", "footprint", "allocated", "driver"}
    assert readings["rss"] > 10 * 2**20  # a Python process with torch loaded
    assert readings["footprint"] > 0


def test_guard_trips_only_above_ceiling():
    cpu = torch.device("cpu")
    assert memory.MemoryGuard(cpu, None).check() is None
    assert memory.MemoryGuard(cpu, 10_000.0).check() is None
    guard = memory.MemoryGuard(cpu, 0.001)
    reason = guard.check()
    assert reason and "exceeds the 0.001 GB ceiling" in reason
    assert guard.peak_gb > 0.001


def test_default_ceiling():
    assert resolve_max_memory_gb(None, torch.device("mps")) == 16.0
    assert resolve_max_memory_gb(None, torch.device("cpu")) is None
    assert resolve_max_memory_gb(0, torch.device("mps")) is None
    assert resolve_max_memory_gb(3.5, torch.device("cpu")) == 3.5
    assert TrainConfig(prepared_dir="", run_dir="").max_memory_gb is None


def test_is_out_of_memory():
    assert memory.is_out_of_memory(RuntimeError("MPS backend out of memory (MPS allocated: 1 GiB)"))
    assert memory.is_out_of_memory(torch.OutOfMemoryError("CUDA out of memory"))
    assert not memory.is_out_of_memory(RuntimeError("shape mismatch"))
    assert not memory.is_out_of_memory(ValueError("out of memory"))


@pytest.fixture
def tiny(monkeypatch):
    monkeypatch.setitem(net.PRESETS, "tiny", TINY_PRESET)


def test_tiny_ceiling_stops_cleanly_and_resumes(prepared_dir, tmp_path, tiny):
    messages = []
    summary = train(tiny_config(prepared_dir, tmp_path, "tiny", max_memory_gb=0.001), log=messages.append)
    assert summary["stop_reason"] == "memory limit"
    assert summary["step"] == 1  # stops after the first step that exceeds the ceiling
    assert summary["peak_memory_gb"] > 0.001
    assert any("STOP at step 1" in m and "0.001 GB ceiling" in m for m in messages)
    saved = torch.load(tmp_path / "last.pt", map_location="cpu", weights_only=False)
    assert saved["state"]["step"] == 1
    resumed = train(tiny_config(prepared_dir, tmp_path, "tiny", max_memory_gb=0), log=lambda *_: None)
    assert resumed["stop_reason"] == "finished" and resumed["step"] > 1


def test_out_of_memory_inside_a_step_stops_cleanly(prepared_dir, tmp_path, tiny, monkeypatch):
    real_loss, calls = net.InkTransformer.loss, {"n": 0}

    def loss(self, *args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 4:
            raise RuntimeError("MPS backend out of memory (simulated)")
        return real_loss(self, *args, **kwargs)

    monkeypatch.setattr(net.InkTransformer, "loss", loss)
    messages = []
    summary = train(tiny_config(prepared_dir, tmp_path, "tiny"), log=messages.append)
    assert summary["stop_reason"] == "memory limit"
    assert summary["step"] == 3  # the failed step is not counted; it is retried on resume
    assert torch.load(tmp_path / "last.pt", map_location="cpu", weights_only=False)["state"]["step"] == 3
    assert any("out of memory (simulated)" in m for m in messages)


def test_other_errors_still_raise(prepared_dir, tmp_path, tiny, monkeypatch):
    def loss(self, *args, **kwargs):
        raise RuntimeError("shape mismatch (simulated)")

    monkeypatch.setattr(net.InkTransformer, "loss", loss)
    with pytest.raises(RuntimeError, match="shape mismatch"):
        train(tiny_config(prepared_dir, tmp_path, "tiny"), log=lambda *_: None)
