"""Tests for mcp-beta onboarding scripts (setup.sh, setup.ps1, make_release_assets.sh) and issue template."""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys
import tarfile
import zipfile

import pytest

from deepcursive.models_download import ASSETS, CHECKSUMS_FILENAME, sha256_file
from deepcursive.paths import REPO_ROOT, data_dir
from deepcursive.render import parse, render_document
from deepcursive.styles import load_style
from deepcursive.symbols import SymbolBank
from deepcursive.textmodel import load_text_style

SETUP_SH = REPO_ROOT / "scripts" / "setup.sh"
SETUP_PS1 = REPO_ROOT / "scripts" / "setup.ps1"
RELEASE_SH = REPO_ROOT / "scripts" / "make_release_assets.sh"
ISSUE_TEMPLATE = REPO_ROOT / ".github" / "ISSUE_TEMPLATE" / "bug_report.yml"


def _run_bash(
    script: Path,
    *args: str,
    env: dict[str, str] | None = None,
    cwd: Path | None = None,
) -> subprocess.CompletedProcess[str]:
    merged_env = os.environ.copy()
    if env:
        merged_env.update(env)
    return subprocess.run(
        ["bash", str(script), *args],
        cwd=str(cwd or REPO_ROOT),
        env=merged_env,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        check=False,
    )


def _make_executable(path: Path, content: str) -> None:
    path.write_text(content, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


def _setup_sandbox_repo(tmp_path: Path) -> tuple[Path, Path]:
    """Create a minimal sandbox copy of setup.sh with stubbed .venv binaries calling real CLI."""
    fake_repo = tmp_path / "repo"
    (fake_repo / "scripts").mkdir(parents=True)
    shutil.copy2(SETUP_SH, fake_repo / "scripts" / "setup.sh")

    # Sentinel download_mathwriting.py that fails loudly if invoked unexpectedly.
    mw_sentinel = fake_repo / "mw_invoked.flag"
    (fake_repo / "scripts" / "download_mathwriting.py").write_text(
        f"import pathlib, sys\npathlib.Path({str(mw_sentinel)!r}).write_text('called')\nsys.exit(99)\n",
        encoding="utf-8",
    )

    venv_bin = fake_repo / ".venv" / "bin"
    venv_bin.mkdir(parents=True)
    _make_executable(venv_bin / "python", f"#!/usr/bin/env bash\nexec {sys.executable!r} \"$@\"\n")
    _make_executable(venv_bin / "pip", "#!/usr/bin/env bash\nexit 0\n")
    _make_executable(
        venv_bin / "deepcursive",
        (
            "#!/usr/bin/env bash\n"
            f"export PYTHONPATH={str(REPO_ROOT / 'src')!r}:\"${{PYTHONPATH:-}}\"\n"
            f"exec {sys.executable!r} -m deepcursive.cli \"$@\"\n"
        ),
    )
    return fake_repo, mw_sentinel


def _make_tar(path: Path, files: dict[str, bytes]) -> str:
    import io

    path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(path, "w:gz") as tar:
        for arcname, data in files.items():
            info = tarfile.TarInfo(name=arcname)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return sha256_file(path)


def _build_tiny_release(release_dir: Path, synthetic_bank: SymbolBank) -> dict[str, str]:
    release_dir.mkdir(parents=True, exist_ok=True)
    tmp_npz = release_dir / "_tmp.npz"
    synthetic_bank.save(tmp_npz)
    bank_bytes = tmp_npz.read_bytes()
    tmp_npz.unlink()

    sums = {
        ASSETS["generic-symbols"].filename: _make_tar(
            release_dir / ASSETS["generic-symbols"].filename,
            {
                "styles/generic/bank.npz": bank_bytes,
                "styles/generic/meta.json": b'{"version": 2, "source": "mathwriting-2024/symbols"}\n',
                "styles/generic/LICENSE.txt": b"CC BY-NC-SA 4.0\n",
            },
        ),
        ASSETS["zebornito"].filename: _make_tar(
            release_dir / ASSETS["zebornito"].filename,
            {
                "styles/zebornito/bank.npz": bank_bytes,
                "styles/zebornito/meta.json": b'{"version": 2, "kind": "personal", "name": "zebornito"}\n',
                "styles/zebornito/LICENSE.txt": b"Author permission\n",
            },
        ),
    }
    (release_dir / CHECKSUMS_FILENAME).write_text(
        "".join(f"{d}  {name}\n" for name, d in sums.items()),
        encoding="utf-8",
    )
    return sums


@pytest.mark.skipif(shutil.which("bash") is None, reason="bash not available")
def test_setup_sh_help():
    proc = _run_bash(SETUP_SH, "--help")
    assert proc.returncode == 0, proc.stderr
    assert "--with-model" in proc.stdout
    assert "--with-scrawler" in proc.stdout
    assert "--no-zebornito" in proc.stdout
    assert "--from-mathwriting" in proc.stdout
    assert "--dry-run" in proc.stdout
    assert "--data-dir" in proc.stdout


@pytest.mark.skipif(shutil.which("bash") is None, reason="bash not available")
def test_setup_sh_unknown_option_fails():
    proc = _run_bash(SETUP_SH, "--not-a-real-flag")
    assert proc.returncode == 2
    assert "unknown option" in proc.stderr


@pytest.mark.skipif(shutil.which("bash") is None, reason="bash not available")
def test_setup_sh_dry_run_basic_and_full_touch_nothing(tmp_path: Path):
    empty_data = tmp_path / "empty-data"
    proc = _run_bash(SETUP_SH, "--dry-run", "--data-dir", str(empty_data))
    assert proc.returncode == 0, proc.stderr
    assert not empty_data.exists()
    assert "DRY RUN" in proc.stdout
    assert "CC BY-NC-SA 4.0" in proc.stdout
    assert "zebornito" in proc.stdout

    proc_no_zeb = _run_bash(SETUP_SH, "--dry-run", "--no-zebornito", "--data-dir", str(empty_data))
    assert proc_no_zeb.returncode == 0, proc_no_zeb.stderr
    assert "skipped (--no-zebornito)" in proc_no_zeb.stdout

    proc_all = _run_bash(
        SETUP_SH,
        "--dry-run",
        "--with-model",
        "--with-scrawler",
        "--data-dir",
        str(empty_data),
    )
    assert proc_all.returncode == 0, proc_all.stderr
    assert not empty_data.exists()
    assert ".venv-eval" in proc_all.stdout
    assert "Scrawler-open" in proc_all.stdout
    assert "zebornito" in proc_all.stdout
    assert "Apache-2.0" in proc_all.stdout


@pytest.mark.skipif(shutil.which("bash") is None, reason="bash not available")
def test_setup_sh_dry_run_respects_existing_data(tmp_path: Path):
    existing_data = tmp_path / "data"
    gen_dir = existing_data / "styles" / "generic"
    gen_dir.mkdir(parents=True)
    (gen_dir / "bank.npz").write_bytes(b"placeholder")
    zeb_dir = existing_data / "styles" / "zebornito"
    zeb_dir.mkdir(parents=True)
    (zeb_dir / "bank.npz").write_bytes(b"placeholder")
    sentinel = existing_data / "personal.txt"
    sentinel.write_text("keep", encoding="utf-8")

    proc = _run_bash(SETUP_SH, "--dry-run", "--data-dir", str(existing_data))
    assert proc.returncode == 0, proc.stderr
    assert "Already present" in proc.stdout
    assert "already present" in proc.stdout
    assert sentinel.read_text(encoding="utf-8") == "keep"


@pytest.mark.skipif(shutil.which("bash") is None, reason="bash not available")
def test_setup_sh_installs_generic_and_zebornito_by_default(tmp_path: Path, synthetic_bank: SymbolBank):
    fake_repo, mw_sentinel = _setup_sandbox_repo(tmp_path)
    release_dir = tmp_path / "release"
    _build_tiny_release(release_dir, synthetic_bank)

    # Default setup installs both generic symbols and zebornito.
    data_a = tmp_path / "data-default"
    proc = _run_bash(
        fake_repo / "scripts" / "setup.sh",
        "--data-dir",
        str(data_a),
        env={"DEEPCURSIVE_RELEASE_URL": str(release_dir)},
        cwd=fake_repo,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert (data_a / "styles" / "generic" / "bank.npz").is_file()
    assert (data_a / "styles" / "zebornito" / "bank.npz").is_file()
    assert not mw_sentinel.exists()

    # --no-zebornito installs generic symbols only.
    data_b = tmp_path / "data-no-zeb"
    proc_no = _run_bash(
        fake_repo / "scripts" / "setup.sh",
        "--no-zebornito",
        "--data-dir",
        str(data_b),
        env={"DEEPCURSIVE_RELEASE_URL": str(release_dir)},
        cwd=fake_repo,
    )
    assert proc_no.returncode == 0, proc_no.stdout + proc_no.stderr
    assert (data_b / "styles" / "generic" / "bank.npz").is_file()
    assert not (data_b / "styles" / "zebornito").exists()


@pytest.mark.skipif(shutil.which("bash") is None, reason="bash not available")
def test_setup_sh_stops_with_real_error_instead_of_silent_mathwriting_fallback(
    tmp_path: Path, synthetic_bank: SymbolBank
):
    fake_repo, mw_sentinel = _setup_sandbox_repo(tmp_path)

    # Case 1: missing release dir (simulates unreachable release / missing asset)
    data_1 = tmp_path / "data-missing"
    proc_1 = _run_bash(
        fake_repo / "scripts" / "setup.sh",
        "--data-dir",
        str(data_1),
        env={"DEEPCURSIVE_RELEASE_URL": str(tmp_path / "nonexistent-release")},
        cwd=fake_repo,
    )
    assert proc_1.returncode != 0
    assert not mw_sentinel.exists(), "must never silently download 2.9 GB MathWriting"
    assert "SHA256SUMS.txt" in proc_1.stderr or "not found" in proc_1.stderr

    # Case 2: real SHA-256 mismatch must stop immediately and never fall back
    release_bad = tmp_path / "release-bad-sha"
    _build_tiny_release(release_bad, synthetic_bank)
    (release_bad / CHECKSUMS_FILENAME).write_text(
        f"{'0' * 64}  {ASSETS['generic-symbols'].filename}\n",
        encoding="utf-8",
    )
    data_2 = tmp_path / "data-bad-sha"
    proc_2 = _run_bash(
        fake_repo / "scripts" / "setup.sh",
        "--data-dir",
        str(data_2),
        env={"DEEPCURSIVE_RELEASE_URL": str(release_bad)},
        cwd=fake_repo,
    )
    assert proc_2.returncode == 3
    assert "SHA-256 mismatch" in proc_2.stderr
    assert "Refusing to fall back" in proc_2.stderr
    assert not mw_sentinel.exists()


@pytest.mark.skipif(shutil.which("bash") is None, reason="bash not available")
def test_make_release_assets_help_and_end_to_end(tmp_path: Path):
    help_proc = _run_bash(RELEASE_SH, "--help")
    assert help_proc.returncode == 0, help_proc.stderr
    assert "--data-dir" in help_proc.stdout
    assert "--no-zebornito" in help_proc.stdout
    assert "--dry-run" in help_proc.stdout

    # Build a synthetic data directory with local styles/tinf (and private paths to sanitize).
    fake_data = tmp_path / "data"
    (fake_data / "runs" / "abl-s-nosynth").mkdir(parents=True)
    (fake_data / "runs" / "abl-s-nosynth" / "last.pt").write_bytes(b"s-weights")
    (fake_data / "runs" / "abl-s-nosynth" / "config.json").write_text('{"preset": "s"}\n', encoding="utf-8")

    (fake_data / "runs" / "full-v2-m").mkdir(parents=True)
    (fake_data / "runs" / "full-v2-m" / "last.pt").write_bytes(b"m-weights")
    (fake_data / "runs" / "full-v2-m" / "config.json").write_text('{"preset": "m"}\n', encoding="utf-8")

    (fake_data / "styles" / "generic").mkdir(parents=True)
    (fake_data / "styles" / "generic" / "bank.npz").write_bytes(b"bank")
    orig_meta = {
        "version": 2,
        "source": "/Users/someone/private/data/mathwriting-2024/symbols",
        "files": 10,
        "license": "CC BY-NC-SA 4.0",
    }
    (fake_data / "styles" / "generic" / "meta.json").write_text(json.dumps(orig_meta), encoding="utf-8")

    tinf_dir = fake_data / "styles" / "tinf"
    tinf_dir.mkdir(parents=True)
    (tinf_dir / "bank.npz").write_bytes(b"tinf-bank")
    (tinf_dir / "meta.json").write_text(
        json.dumps({"version": 2, "kind": "personal", "name": "tinf", "source": "/Users/owner/tinf.pdf"}) + "\n",
        encoding="utf-8",
    )
    (tinf_dir / "text_style.json").write_text(
        json.dumps(
            {
                "version": 1,
                "name": "tinf",
                "kind": "text",
                "num_refs": 1,
                "primary_index": 0,
                "primary_text": "Primjer prijepisa",
                "sources": ["/Users/owner/retci.json", "tinf"],
                "checkpoint": None,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    (tinf_dir / "ref_lines.jsonl").write_text(
        json.dumps(
            {
                "id": "p01-001",
                "source": "tinf",
                "format": "json",
                "page": 1,
                "index": 1,
                "unit": "pt",
                "bbox": [0, 0, 10, 10],
                "strokes": [[[0, 0], [10, 10]]],
                "text": "Primjer prijepisa",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    (tinf_dir / "ref_primary.npy").write_bytes(b"npy-bytes")
    (tinf_dir / "diacritics.json").write_text('{"caron": []}\n', encoding="utf-8")
    (tinf_dir / "report.json").write_text('{"should_be_excluded": true, "path": "/Users/owner/secret"}\n', encoding="utf-8")
    (tinf_dir / "variants.json").write_text('[{"should_be_excluded": true}]\n', encoding="utf-8")

    out_dir = tmp_path / "release-out"

    # Dry-run writes nothing
    dry = _run_bash(RELEASE_SH, "--dry-run", "--data-dir", str(fake_data), "--out-dir", str(out_dir))
    assert dry.returncode == 0, dry.stderr
    assert not out_dir.exists()
    assert "deepcursive-style-zebornito.tar.gz" in dry.stdout

    # Missing Python must fail loudly instead of copying unsanitized meta.json!
    no_py = _run_bash(
        RELEASE_SH,
        "--data-dir",
        str(fake_data),
        "--out-dir",
        str(tmp_path / "no-py-out"),
        env={"PYTHON": ""},
    )
    assert no_py.returncode != 0
    assert "Python" in no_py.stderr
    assert not (tmp_path / "no-py-out" / "deepcursive-generic-symbols.tar.gz").exists()

    # Real run builds all 4 archives + SHA256SUMS.txt and prints gh release create --prerelease
    run = _run_bash(RELEASE_SH, "--data-dir", str(fake_data), "--out-dir", str(out_dir), "--tag", "v-test")
    assert run.returncode == 0, run.stderr
    assert "gh release create v-test" in run.stdout
    assert "--prerelease" in run.stdout
    assert "zebornito" in run.stdout

    expected = [
        "deepcursive-formula-s-nosynth.tar.gz",
        "deepcursive-formula-m.tar.gz",
        "deepcursive-generic-symbols.tar.gz",
        "deepcursive-style-zebornito.tar.gz",
    ]
    for name in expected:
        arc = out_dir / name
        assert arc.is_file()
        with tarfile.open(arc, "r:gz") as tar:
            members = tar.getnames()
            assert any(m.endswith("/LICENSE.txt") for m in members), f"missing LICENSE.txt in {name}"
            for m in tar.getmembers():
                if m.isfile() and m.name.endswith((".json", ".jsonl", ".txt")):
                    body = tar.extractfile(m).read().decode("utf-8", errors="replace")
                    assert "/Users/" not in body, f"local path leaked in {name}:{m.name}"
            if name == "deepcursive-generic-symbols.tar.gz":
                meta_member = [m for m in members if m.endswith("meta.json")][0]
                meta_data = json.loads(tar.extractfile(meta_member).read().decode("utf-8"))
                assert meta_data["source"] == "mathwriting-2024/symbols"
            if name == "deepcursive-style-zebornito.tar.gz":
                assert all(m.startswith("styles/zebornito") for m in members)
                assert not any(m.endswith("report.json") for m in members)
                assert not any(m.endswith("variants.json") for m in members)
                assert any(m.endswith("/README.txt") for m in members)

                meta_z = json.loads(tar.extractfile("styles/zebornito/meta.json").read().decode("utf-8"))
                assert meta_z["name"] == "zebornito"

                ts_z = json.loads(tar.extractfile("styles/zebornito/text_style.json").read().decode("utf-8"))
                assert ts_z["name"] == "zebornito"
                assert ts_z["sources"] == ["zebornito"]
                assert ts_z["primary_text"] == "Primjer prijepisa"

                rl_z = json.loads(
                    tar.extractfile("styles/zebornito/ref_lines.jsonl").read().decode("utf-8").strip()
                )
                assert rl_z["source"] == "zebornito"
                assert rl_z["text"] == "Primjer prijepisa"

                lic_z = tar.extractfile("styles/zebornito/LICENSE.txt").read().decode("utf-8")
                assert "transcriptions" in lic_z.lower()
                assert "permission" in lic_z.lower()

    # Original data/ was not modified
    assert json.loads((fake_data / "styles" / "generic" / "meta.json").read_text(encoding="utf-8")) == orig_meta
    assert json.loads((tinf_dir / "meta.json").read_text(encoding="utf-8"))["name"] == "tinf"
    sums = (out_dir / "SHA256SUMS.txt").read_text(encoding="utf-8")
    for name in expected:
        assert name in sums


@pytest.mark.data
@pytest.mark.skipif(shutil.which("bash") is None, reason="bash not available")
def test_packaged_zebornito_matches_tinf_pdf_and_has_no_local_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    real_data = data_dir()
    real_tinf = real_data / "styles" / "tinf"
    real_generic = real_data / "styles" / "generic"
    if not (real_tinf / "bank.npz").is_file() or not (real_generic / "bank.npz").is_file():
        pytest.skip("real styles/tinf or styles/generic not available under $DEEPCURSIVE_DATA")

    # Stage a lightweight source data dir referencing real styles/tinf & styles/generic (read-only)
    # and a tiny stub checkpoint so make_release_assets.sh runs fast without copying 100 MB weights.
    src_data = tmp_path / "src-data"
    (src_data / "runs" / "abl-s-nosynth").mkdir(parents=True)
    (src_data / "runs" / "abl-s-nosynth" / "last.pt").write_bytes(b"stub")
    (src_data / "runs" / "abl-s-nosynth" / "config.json").write_text('{"preset": "s"}\n', encoding="utf-8")
    (src_data / "styles").mkdir(parents=True)
    os.symlink(real_tinf, src_data / "styles" / "tinf")
    os.symlink(real_generic, src_data / "styles" / "generic")

    out_rel = tmp_path / "release"
    proc = _run_bash(
        RELEASE_SH,
        "--no-m",
        "--data-dir",
        str(src_data),
        "--out-dir",
        str(out_rel),
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr

    zeb_arc = out_rel / "deepcursive-style-zebornito.tar.gz"
    gen_arc = out_rel / "deepcursive-generic-symbols.tar.gz"
    assert zeb_arc.is_file()
    assert gen_arc.is_file()

    # Verify zero /Users/ paths anywhere inside both style archives (including inside bank.npz).
    for arc in (zeb_arc, gen_arc):
        with tarfile.open(arc, "r:gz") as tar:
            for member in tar.getmembers():
                if not member.isfile():
                    continue
                raw = tar.extractfile(member).read()
                if member.name.endswith(".npz"):
                    import io

                    with zipfile.ZipFile(io.BytesIO(raw), "r") as zf:
                        for zname in zf.namelist():
                            zraw = zf.read(zname)
                            assert b"/Users/" not in zraw, f"/Users/ in {arc.name}:{member.name}:{zname}"
                            assert "/Users/".encode("utf-32le") not in zraw
                            assert "/Users/".encode("utf-32be") not in zraw
                elif member.name.endswith((".json", ".jsonl", ".txt")):
                    assert b"/Users/" not in raw, f"/Users/ in {arc.name}:{member.name}"

    # Render a small document with original 'tinf' first.
    sample_md = "# Teorija informacije\n\nEntropija: č ć š ž đ i $H(X) = -\\sum_{i=1}^n p_i \\log_2 p_i$.\n"
    doc = parse(sample_md, "markdown")

    writer_tinf = load_style("tinf", seed=7)
    res_tinf = render_document(doc, seed=7, writer=writer_tinf)

    # Unpack packaged zebornito + generic into a clean isolated DEEPCURSIVE_DATA directory.
    unpacked_data = tmp_path / "unpacked-data"
    unpacked_data.mkdir()
    for arc in (gen_arc, zeb_arc):
        with tarfile.open(arc, "r:gz") as tar:
            tar.extractall(unpacked_data, filter="data")

    monkeypatch.setenv("DEEPCURSIVE_DATA", str(unpacked_data))
    ts = load_text_style("zebornito")
    assert ts.name == "zebornito"
    assert len(ts.ref_lines) >= 1
    assert (unpacked_data / "styles" / "zebornito" / "ref_primary.npy").is_file()

    writer_zeb = load_style("zebornito", seed=7)
    res_zeb = render_document(doc, seed=7, writer=writer_zeb)

    assert res_zeb.pdf == res_tinf.pdf


def test_setup_ps1_and_issue_template_exist():
    assert SETUP_PS1.is_file()
    ps_text = SETUP_PS1.read_text(encoding="utf-8")
    for token in ("-WithModel", "-WithScrawler", "-NoZebornito", "-FromMathwriting", "-DryRun", "CC BY-NC-SA 4.0", "NOT been"):
        assert token in ps_text

    assert ISSUE_TEMPLATE.is_file()
    tpl_text = ISSUE_TEMPLATE.read_text(encoding="utf-8")
    for token in ("--verbose", "PDF", "Operacijski sustav"):
        assert token in tpl_text
