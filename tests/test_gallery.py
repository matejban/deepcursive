"""Tests verifying the README showcase gallery, manifest parity, links, and mcp-beta naming."""

from __future__ import annotations

import json
from pathlib import Path
import re
import subprocess
import sys

from deepcursive.models_download import DEFAULT_TAG
from deepcursive.paths import REPO_ROOT

GALLERY_DIR = REPO_ROOT / "docs" / "gallery"
MANIFEST_PATH = GALLERY_DIR / "manifest.json"
MAKE_GALLERY = REPO_ROOT / "scripts" / "make_gallery.py"
README_PATH = REPO_ROOT / "README.md"

MAX_GALLERY_FILE_BYTES = 3 * 1024 * 1024
MAX_GALLERY_TOTAL_BYTES = 40 * 1024 * 1024

_MD_LINK_RE = re.compile(r"!?\[[^\]]*\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)")


def _load_manifest() -> dict:
    assert MANIFEST_PATH.is_file(), f"missing gallery manifest: {MANIFEST_PATH}"
    return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))


def _manifest_files(manifest: dict) -> set[str]:
    files: set[str] = set()
    for entry in manifest["examples"]:
        for key in ("pdf", "rmdoc"):
            val = entry.get(key)
            if val:
                files.add(str(val))
        for img in entry.get("images", []):
            files.add(str(img))
    return files


def test_gallery_manifest_matches_files_on_disk():
    manifest = _load_manifest()
    examples = manifest.get("examples", [])
    assert examples, "gallery manifest has no examples"

    seen_ids: set[str] = set()
    for entry in examples:
        eid = entry["id"]
        assert eid not in seen_ids, f"duplicate gallery id: {eid}"
        seen_ids.add(eid)
        assert entry.get("section") in {"a", "b", "c", "d", "e", "f", "g", "h", "i", "j"}
        assert entry.get("title")
        assert entry.get("description")
        assert entry.get("mode") in {"render", "rmdoc", "montage", "static"}

    expected = _manifest_files(manifest)
    actual = {
        p.relative_to(GALLERY_DIR).as_posix()
        for p in GALLERY_DIR.rglob("*")
        if p.is_file() and p.name != MANIFEST_PATH.name
    }

    missing = sorted(expected - actual)
    extra = sorted(actual - expected)
    assert not missing, f"gallery files listed in manifest but missing on disk: {missing}"
    assert not extra, f"unlisted files present in docs/gallery/: {extra}"


def test_gallery_file_size_budgets():
    manifest = _load_manifest()
    files = sorted(_manifest_files(manifest))
    total = 0
    oversized: list[tuple[str, int]] = []
    for rel in files:
        fpath = GALLERY_DIR / rel
        sz = fpath.stat().st_size
        assert sz > 0, f"empty gallery file: {rel}"
        total += sz
        if sz > MAX_GALLERY_FILE_BYTES:
            oversized.append((rel, sz))

    assert not oversized, f"gallery file(s) exceed 3 MB limit: {oversized}"
    assert total <= MAX_GALLERY_TOTAL_BYTES, (
        f"total gallery size {total} bytes exceeds {MAX_GALLERY_TOTAL_BYTES} bytes"
    )


def test_readme_links_and_gallery_references_exist():
    readme_text = README_PATH.read_text(encoding="utf-8")
    raw_targets = _MD_LINK_RE.findall(readme_text)
    assert raw_targets, "expected image/file links in README.md"

    missing: list[str] = []
    linked_gallery: set[str] = set()
    for raw in raw_targets:
        if raw.startswith(("http://", "https://", "mailto:", "#")):
            continue
        rel = raw.split("#", 1)[0]
        if not rel:
            continue
        target = (REPO_ROOT / rel).resolve()
        if not target.exists():
            missing.append(rel)
        if rel.startswith("docs/gallery/"):
            linked_gallery.add(rel[len("docs/gallery/"):])

    assert not missing, f"broken local link(s) in README.md: {missing}"

    # Every gallery image/PDF/rmdoc listed in the manifest should be referenced in README.md.
    expected = _manifest_files(_load_manifest())
    unreferenced = sorted(expected - linked_gallery)
    assert not unreferenced, f"gallery file(s) not linked from README.md: {unreferenced}"


def test_make_gallery_check_and_dry_run():
    assert MAKE_GALLERY.is_file()
    check_proc = subprocess.run(
        [sys.executable, str(MAKE_GALLERY), "--check"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert check_proc.returncode == 0, f"make_gallery --check failed:\n{check_proc.stdout}\n{check_proc.stderr}"

    dry_proc = subprocess.run(
        [sys.executable, str(MAKE_GALLERY), "--dry-run"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert dry_proc.returncode == 0, f"make_gallery --dry-run failed:\n{dry_proc.stdout}\n{dry_proc.stderr}"


def test_mcp_beta_naming_consistency():
    assert DEFAULT_TAG == "mcp-beta"
    files_to_check = [
        REPO_ROOT / "README.md",
        REPO_ROOT / "docs" / "mcp.md",
        REPO_ROOT / "scripts" / "setup.sh",
        REPO_ROOT / "scripts" / "setup.ps1",
        REPO_ROOT / "scripts" / "make_release_assets.sh",
        REPO_ROOT / "src" / "deepcursive" / "models_download.py",
        REPO_ROOT / ".github" / "ISSUE_TEMPLATE" / "bug_report.yml",
    ]
    forbidden = re.compile(r"testers-v1|za prijatelje|prijatelj|testeri", re.IGNORECASE)
    hits: list[str] = []
    for path in files_to_check:
        text = path.read_text(encoding="utf-8")
        for m in forbidden.finditer(text):
            hits.append(f"{path.relative_to(REPO_ROOT)}: {m.group(0)!r}")
    assert not hits, f"legacy naming found after mcp-beta rename: {hits}"
