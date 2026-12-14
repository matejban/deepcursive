"""Tests for the static Vercel showcase & MCP setup website under site/."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SITE_DIR = REPO_ROOT / "site"
GALLERY_DIR = REPO_ROOT / "docs" / "gallery"


def test_vercel_config_and_ignore_hygiene() -> None:
    cfg_path = REPO_ROOT / "vercel.json"
    assert cfg_path.is_file()
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    assert cfg["buildCommand"] == "node site/build.mjs"
    assert cfg["outputDirectory"] == "site/dist"

    ignore_lines = {
        line.strip()
        for line in (REPO_ROOT / ".vercelignore").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    }
    for must_ignore in ("data", "outputs", ".venv", ".venv-eval", ".mcp.json", ".env", ".env.*", "*.pt", "*.safetensors"):
        assert must_ignore in ignore_lines, f".vercelignore must exclude {must_ignore!r}"


def test_site_html_i18n_keys_and_mcp_coverage() -> None:
    html = (SITE_DIR / "index.html").read_text(encoding="utf-8")
    js = (SITE_DIR / "app.js").read_text(encoding="utf-8")

    # Every data-i18n / data-i18n-html key referenced in HTML exists in both HR and EN dicts.
    keys = set(re.findall(r'data-i18n(?:-html)?="([^"]+)"', html))
    assert len(keys) >= 40
    hr_block = js.split("hr: {", 1)[1].split("    en: {", 1)[0]
    en_block = js.split("    en: {", 1)[1].split("  };", 1)[0]
    for key in sorted(keys):
        quoted = f'"{key}":'
        assert quoted in hr_block, f"missing HR i18n key: {key}"
        assert quoted in en_block, f"missing EN i18n key: {key}"

    # All 5 real MCP tools and mcp-config are documented, and napisi parameter choices match mcp_tools.py.
    from deepcursive import mcp_tools

    for token in ("napisi", "dodaj_stil", "popis_stilova", "stanje_stila", "stanje", "mcp-config", "--with-mcp"):
        assert token in html or token in js, f"missing MCP documentation token: {token}"

    tekst_match = re.search(r'<span class="param-pill">tekst \(([^)]+)\)</span>', html)
    assert tekst_match, "expected napisi tekst parameter pill in site/index.html"
    doc_text_modes = set(re.findall(r'"([^"]+)"', tekst_match.group(1)))
    assert doc_text_modes == set(mcp_tools.SUPPORTED_TEXT_ENGINES)

    znakovi_match = re.search(r'<span class="param-pill">znakovi \(([^)]+)\)</span>', html)
    assert znakovi_match, "expected napisi znakovi parameter pill in site/index.html"
    doc_glyph_modes = set(re.findall(r'"([^"]+)"', znakovi_match.group(1)))
    assert doc_glyph_modes == set(mcp_tools.SUPPORTED_GLYPH_SOURCES)


def test_site_build_and_all_local_asset_links_exist() -> None:
    if shutil.which("node") is None:
        pytest.skip("node not available")
    proc = subprocess.run(
        ["node", str(SITE_DIR / "build.mjs")],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout
    dist = SITE_DIR / "dist"
    for name in ("index.html", "styles.css", "app.js", "favicon.svg"):
        assert (dist / name).is_file(), f"missing built file: {name}"

    html = (dist / "index.html").read_text(encoding="utf-8")
    js = (dist / "app.js").read_text(encoding="utf-8")
    local_refs = set(
        re.findall(r'(?:src|href|data-lightbox-src)="(/[^"#?]+)"', html)
    ) | set(re.findall(r'"(/(?:gallery|showcase)/[^"]+)"', js))
    assert local_refs, "expected local asset references"
    assert "/showcase/MMI_DZ2_Matej_Ban.pdf" in local_refs
    # site/showcase/ is gitignored (personal files deployed only from a local
    # checkout), so a fresh clone checks only the committed assets.
    have_showcase = (SITE_DIR / "showcase").is_dir()
    for ref in sorted(local_refs):
        if ref.startswith("/showcase/") and not have_showcase:
            continue
        target = dist / ref.lstrip("/")
        assert target.is_file(), f"broken local website asset reference: {ref} -> {target}"
