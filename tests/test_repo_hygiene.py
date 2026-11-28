"""Repository hygiene tests: keep large binaries, data/, and outputs/ out of git."""

from __future__ import annotations

from pathlib import Path
import shutil
import subprocess

import pytest

from deepcursive.paths import REPO_ROOT

MAX_ANY_TRACKED_BYTES = 5 * 1024 * 1024  # 5 MB hard cap everywhere
MAX_NON_GALLERY_BYTES = 1 * 1024 * 1024  # 1 MB cap outside docs/gallery/


def _tracked_files(repo_root: Path) -> list[str]:
    if shutil.which("git") is None or not (repo_root / ".git").exists():
        pytest.skip("git or .git directory unavailable")
    proc = subprocess.run(
        ["git", "ls-files", "-z"],
        cwd=str(repo_root),
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0:
        pytest.skip(f"git ls-files failed: {proc.stderr.decode(errors='replace')}")
    raw = proc.stdout.decode("utf-8", errors="surrogateescape")
    return [entry for entry in raw.split("\0") if entry]


def test_no_data_or_outputs_tracked_in_git():
    tracked = _tracked_files(REPO_ROOT)
    forbidden = [p for p in tracked if p.startswith(("data/", "outputs/")) or p in ("data", "outputs")]
    assert not forbidden, f"forbidden paths tracked in git under data/ or outputs/: {forbidden}"


def test_tracked_file_size_limits():
    tracked = _tracked_files(REPO_ROOT)
    over_5mb: list[tuple[str, int]] = []
    over_1mb_outside_gallery: list[tuple[str, int]] = []

    for rel in tracked:
        fpath = REPO_ROOT / rel
        if not fpath.is_file() or fpath.is_symlink():
            continue
        size = fpath.stat().st_size
        if size > MAX_ANY_TRACKED_BYTES:
            over_5mb.append((rel, size))
        elif size > MAX_NON_GALLERY_BYTES and not rel.startswith("docs/gallery/"):
            over_1mb_outside_gallery.append((rel, size))

    assert not over_5mb, f"tracked file(s) exceed 5 MB limit: {over_5mb}"
    assert not over_1mb_outside_gallery, (
        f"tracked file(s) outside docs/gallery/ exceed 1 MB limit: {over_1mb_outside_gallery}"
    )
