"""Locations of local data that never goes into the repository."""

from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]

MATHWRITING_DIRNAME = "mathwriting-2024"


def data_dir() -> Path:
    """Root of local data.

    ``DEEPCURSIVE_DATA`` overrides the default ``<repo>/data`` so that git
    worktrees and Colab can share one copy of the dataset.
    """
    env = os.environ.get("DEEPCURSIVE_DATA")
    return Path(env).expanduser() if env else REPO_ROOT / "data"


def mathwriting_dir() -> Path:
    return data_dir() / MATHWRITING_DIRNAME
