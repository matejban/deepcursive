"""Process and accelerator memory readings, and a ceiling that stops a run.

On Apple silicon the GPU shares RAM with the CPU, so a training run that
grows without bound swaps the whole machine to a halt. ``MemoryGuard`` is
checked after every optimizer step; when it trips, the trainer saves
``last.pt`` and stops with ``stop_reason == "memory limit"``.

Process memory is read without extra dependencies:

* macOS: ``proc_pid_rusage`` -> resident size and *physical footprint* (what
  Activity Monitor calls "Memory"; it includes GPU buffers the process owns,
  which RSS may not show);
* Linux: ``/proc/self/statm`` (resident size; footprint = RSS).
"""

from __future__ import annotations

import ctypes
import ctypes.util
import os
import sys
from dataclasses import dataclass

import torch

GB = 2**30


class _RusageInfoV0(ctypes.Structure):
    _fields_ = [
        ("ri_uuid", ctypes.c_uint8 * 16),
        ("ri_user_time", ctypes.c_uint64),
        ("ri_system_time", ctypes.c_uint64),
        ("ri_pkg_idle_wkups", ctypes.c_uint64),
        ("ri_interrupt_wkups", ctypes.c_uint64),
        ("ri_pageins", ctypes.c_uint64),
        ("ri_wired_size", ctypes.c_uint64),
        ("ri_resident_size", ctypes.c_uint64),
        ("ri_phys_footprint", ctypes.c_uint64),
        ("ri_proc_start_abstime", ctypes.c_uint64),
        ("ri_proc_exit_abstime", ctypes.c_uint64),
    ]


_libc = None


def _darwin_rusage() -> _RusageInfoV0 | None:
    global _libc
    try:
        if _libc is None:
            _libc = ctypes.CDLL(ctypes.util.find_library("c") or "libc.dylib", use_errno=True)
        info = _RusageInfoV0()
        if _libc.proc_pid_rusage(os.getpid(), 0, ctypes.byref(info)) != 0:  # RUSAGE_INFO_V0
            return None
        return info
    except (OSError, AttributeError):
        return None


def process_memory() -> dict[str, int]:
    """``{"rss": bytes, "footprint": bytes}`` of this process (0 if unknown)."""
    if sys.platform == "darwin":
        info = _darwin_rusage()
        if info is not None:
            return {"rss": int(info.ri_resident_size), "footprint": int(info.ri_phys_footprint)}
    try:
        with open("/proc/self/statm") as f:
            rss = int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE")
        return {"rss": rss, "footprint": rss}
    except (OSError, ValueError, IndexError):
        return {"rss": 0, "footprint": 0}


def device_memory(device: torch.device) -> dict[str, int]:
    """Accelerator memory: ``allocated`` (live tensors) and ``driver`` (pool
    held by the allocator, including cached blocks)."""
    if device.type == "mps":
        return {"allocated": torch.mps.current_allocated_memory(), "driver": torch.mps.driver_allocated_memory()}
    if device.type == "cuda":
        return {"allocated": torch.cuda.memory_allocated(device), "driver": torch.cuda.memory_reserved(device)}
    return {"allocated": 0, "driver": 0}


def memory_snapshot(device: torch.device) -> dict[str, int]:
    return {**process_memory(), **device_memory(device)}


def default_max_memory_gb(device: torch.device) -> float | None:
    """16 GB on MPS (24 GB machine, leaves room for the OS and other apps);
    no default ceiling elsewhere (CUDA has its own OOM error)."""
    return 16.0 if device.type == "mps" else None


@dataclass
class MemoryGuard:
    """Trips when the process footprint, its RSS or the MPS/CUDA driver pool
    exceeds ``max_gb``. ``None`` disables the guard."""

    device: torch.device
    max_gb: float | None
    peak_gb: float = 0.0

    def usage_gb(self) -> tuple[float, str]:
        """``(largest reading in GB, its name)``."""
        readings = memory_snapshot(self.device)
        name = max(readings, key=readings.get)
        return readings[name] / GB, name

    def check(self) -> str | None:
        """``None`` if fine, otherwise a human-readable reason to stop."""
        value, name = self.usage_gb()
        self.peak_gb = max(self.peak_gb, value)
        if self.max_gb is not None and value > self.max_gb:
            return f"memory {name} {value:.1f} GB exceeds the {self.max_gb:g} GB ceiling"
        return None


def limit_device_memory(device: torch.device, max_gb: float | None) -> None:
    """Hard backstop on MPS: allocations beyond ``max_gb`` raise an
    out-of-memory error inside the step instead of swapping the machine.
    (``MemoryGuard`` only looks between steps.)"""
    if device.type != "mps" or max_gb is None:
        return
    fraction = max_gb * GB / torch.mps.recommended_max_memory()
    torch.mps.set_per_process_memory_fraction(min(fraction, 2.0))


def is_out_of_memory(error: BaseException) -> bool:
    if isinstance(error, torch.OutOfMemoryError):
        return True
    return isinstance(error, RuntimeError) and "out of memory" in str(error)
