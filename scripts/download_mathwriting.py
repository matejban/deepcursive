#!/usr/bin/env python3
"""Download and extract Google MathWriting into the local data directory.

Usage:
    .venv/bin/python scripts/download_mathwriting.py            # full set (~2.9 GB)
    .venv/bin/python scripts/download_mathwriting.py --excerpt  # tiny sample

The download resumes if interrupted. The data is CC BY-NC-SA 4.0 and must
never be committed; it lands in ``data/`` (or ``$DEEPCURSIVE_DATA``).
"""

from __future__ import annotations

import argparse
import sys
import tarfile
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from deepcursive.paths import data_dir  # noqa: E402

BASE_URL = "https://storage.googleapis.com/mathwriting_data/"
FULL = "mathwriting-2024.tgz"
EXCERPT = "mathwriting-2024-excerpt.tgz"
CHUNK = 1 << 20


def remote_size(url: str) -> int:
    request = urllib.request.Request(url, method="HEAD")
    with urllib.request.urlopen(request, timeout=60) as response:
        return int(response.headers["Content-Length"])


def _fetch_from(url: str, dest: Path, done: int, total: int) -> int:
    """Append bytes ``done..`` of ``url`` to ``dest``; return the new size."""
    request = urllib.request.Request(url, headers={"Range": f"bytes={done}-"})
    last_report = time.monotonic()
    with urllib.request.urlopen(request, timeout=60) as response, dest.open("ab") as out:
        while chunk := response.read(CHUNK):
            out.write(chunk)
            done += len(chunk)
            if time.monotonic() - last_report > 15:
                last_report = time.monotonic()
                print(f"  {done / 1e9:.2f} / {total / 1e9:.2f} GB", flush=True)
    return done


def download(url: str, dest: Path, max_attempts: int = 20) -> None:
    total = remote_size(url)
    for attempt in range(1, max_attempts + 1):
        done = dest.stat().st_size if dest.exists() else 0
        if done > total:
            dest.unlink()
            done = 0
        if done == total:
            print(f"downloaded: {dest} ({total / 1e9:.2f} GB)")
            return
        try:
            _fetch_from(url, dest, done, total)
        except (OSError, TimeoutError) as error:  # stalls and resets: resume
            print(f"  attempt {attempt} interrupted ({error}); resuming", flush=True)
            time.sleep(min(30, 2 * attempt))
    raise SystemExit(f"download still incomplete after {max_attempts} attempts; run again to resume")


def extract(archive: Path, target_root: Path) -> None:
    print(f"extracting {archive.name} into {target_root} (many small files, takes a while)")
    with tarfile.open(archive, "r:gz") as tar:
        tar.extractall(target_root, filter="data")
    print("extracted")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--excerpt", action="store_true", help="download the small excerpt only")
    parser.add_argument("--keep-archive", action="store_true", help="do not delete the .tgz after extraction")
    args = parser.parse_args()

    name = EXCERPT if args.excerpt else FULL
    root = data_dir()
    root.mkdir(parents=True, exist_ok=True)
    extracted = root / name.removesuffix(".tgz")
    marker = extracted / ".extracted"
    if marker.exists():
        print(f"already present: {extracted}")
        return

    archive = root / name
    download(BASE_URL + name, archive)
    extract(archive, root)
    if not extracted.is_dir():
        raise SystemExit(f"expected {extracted} after extraction; check the archive layout")
    marker.touch()
    if not args.keep_archive:
        archive.unlink()
    print(f"ready: {extracted}")


if __name__ == "__main__":
    main()
