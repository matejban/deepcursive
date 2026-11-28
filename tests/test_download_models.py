"""Tests for ``deepcursive download-models`` and pre-built generic bank loading.

All tests run offline against local fake archives and mocked HTTP handlers
(no network, no ``gh`` calls).
"""

from __future__ import annotations

import email.message
import io
import json
from pathlib import Path
import subprocess
import tarfile
import urllib.request

import pytest

from deepcursive import cli
from deepcursive.engines.model import resolve_checkpoint_path
from deepcursive.models_download import (
    ASSETS,
    CHECKSUMS_FILENAME,
    DEFAULT_TAG,
    ChecksumError,
    DownloadError,
    ENV_RELEASE_URL,
    EXIT_CHECKSUM_ERROR,
    _StripAuthRedirectHandler,
    _download_from_base_url,
    download_assets,
    parse_checksums,
    safe_extract_tar,
    sha256_file,
)
from deepcursive.symbols import SymbolBank, build_generic_bank


from deepcursive.models_download import DEFAULT_ASSETS_URL as _REAL_ASSETS_URL  # noqa: E402


@pytest.fixture(autouse=True)
def _offline_hub(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Point the Hugging Face endpoint at an empty local dir so no test reaches the network."""
    monkeypatch.setenv("DEEPCURSIVE_HF_ENDPOINT", str(tmp_path / "no-hub"))
    monkeypatch.setattr("deepcursive.models_download.DEFAULT_ASSETS_URL", str(tmp_path / "no-assets"))
    for name in ("DEEPCURSIVE_RELEASE_URL", "DEEPCURSIVE_RELEASE_REPO", "DEEPCURSIVE_RELEASE_TAG"):
        monkeypatch.delenv(name, raising=False)


def _make_tar_gz(path: Path, files: dict[str, bytes]) -> str:
    """Create a ``.tar.gz`` archive from ``{arcname: content}`` and return its sha256."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(path, "w:gz") as tar:
        for arcname, data in files.items():
            info = tarfile.TarInfo(name=arcname)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return sha256_file(path)


def _populate_fake_release(release_dir: Path, synthetic_bank: SymbolBank) -> dict[str, str]:
    """Build a complete fake release directory with all 4 archives + SHA256SUMS.txt."""
    release_dir.mkdir(parents=True, exist_ok=True)

    bank_tmp = release_dir / "_tmp_bank.npz"
    synthetic_bank.save(bank_tmp)
    bank_bytes = bank_tmp.read_bytes()
    bank_tmp.unlink()

    sums: dict[str, str] = {}
    sums[ASSETS["s-nosynth"].filename] = _make_tar_gz(
        release_dir / ASSETS["s-nosynth"].filename,
        {
            "runs/abl-s-nosynth/last.pt": b"fake-s-checkpoint",
            "runs/abl-s-nosynth/config.json": b'{"preset": "s"}\n',
            "runs/abl-s-nosynth/LICENSE.txt": b"CC BY-NC-SA 4.0\n",
        },
    )
    sums[ASSETS["m"].filename] = _make_tar_gz(
        release_dir / ASSETS["m"].filename,
        {
            "runs/full-v2-m/last.pt": b"fake-m-checkpoint",
            "runs/full-v2-m/config.json": b'{"preset": "m"}\n',
            "runs/full-v2-m/LICENSE.txt": b"CC BY-NC-SA 4.0\n",
        },
    )
    sums[ASSETS["generic-symbols"].filename] = _make_tar_gz(
        release_dir / ASSETS["generic-symbols"].filename,
        {
            "styles/generic/bank.npz": bank_bytes,
            "styles/generic/meta.json": json.dumps(
                {
                    "version": 2,
                    "source": "mathwriting-2024/symbols",
                    "files": len(synthetic_bank),
                    "license": "CC BY-NC-SA 4.0",
                }
            ).encode("utf-8"),
            "styles/generic/LICENSE.txt": b"CC BY-NC-SA 4.0\n",
        },
    )
    sums[ASSETS["zebornito"].filename] = _make_tar_gz(
        release_dir / ASSETS["zebornito"].filename,
        {
            "styles/zebornito/bank.npz": bank_bytes,
            "styles/zebornito/meta.json": b'{"version": 2, "kind": "personal", "name": "zebornito"}\n',
            "styles/zebornito/LICENSE.txt": b"Author's personal handwriting with transcriptions\n",
        },
    )
    lines = [f"{digest}  {name}\n" for name, digest in sums.items()]
    (release_dir / CHECKSUMS_FILENAME).write_text("".join(lines), encoding="utf-8")
    return sums


def test_parse_checksums():
    digest_a = "a" * 64
    digest_b = "B" * 64
    parsed = parse_checksums(f"# comment\n{digest_a}  foo.tar.gz\n{digest_b} *dir/bar.tar.gz\nbadline\n")
    assert parsed == {"foo.tar.gz": digest_a, "bar.tar.gz": digest_b.lower()}


def test_download_models_cli_list(capsys):
    rc = cli.main(["download-models", "--list"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "s-nosynth" in out
    assert "generic-symbols" in out
    assert "zebornito" in out
    assert "CC BY-NC-SA 4.0" in out


def test_download_models_dry_run_touches_nothing(tmp_path: Path, capsys):
    dest = tmp_path / "empty-data"
    rc = cli.main(["download-models", "--model", "s-nosynth", "--dest", str(dest), "--dry-run", "--repo", "matejban/deepcursive"])
    assert rc == 0
    assert not dest.exists()
    out = capsys.readouterr().out
    assert "would download" in out
    assert "CC BY-NC-SA 4.0" in out


def test_download_from_local_dir_and_idempotency(tmp_path: Path, synthetic_bank: SymbolBank, capsys):
    release_dir = tmp_path / "release"
    dest = tmp_path / "data"
    dest.mkdir()
    sentinel = dest / "keep-me.txt"
    sentinel.write_text("untouched", encoding="utf-8")

    _populate_fake_release(release_dir, synthetic_bank)

    # Legacy Release model (s-nosynth) via --base-url local directory
    rc = cli.main(["download-models", "--model", "s-nosynth", "--dest", str(dest), "--base-url", str(release_dir)])
    assert rc == 0
    out = capsys.readouterr().out
    assert "downloaded" in out
    assert "sha256 ok" in out
    assert (dest / "runs" / "abl-s-nosynth" / "last.pt").read_bytes() == b"fake-s-checkpoint"
    assert (dest / "runs" / "abl-s-nosynth" / "LICENSE.txt").is_file()
    assert sentinel.read_text(encoding="utf-8") == "untouched"

    # Re-running is idempotent and does not re-download
    (dest / "runs" / "abl-s-nosynth" / "last.pt").write_bytes(b"modified-local")
    rc2 = cli.main(["download-models", "--model", "s-nosynth", "--dest", str(dest), "--base-url", str(release_dir)])
    assert rc2 == 0
    out2 = capsys.readouterr().out
    assert "already present" in out2
    assert (dest / "runs" / "abl-s-nosynth" / "last.pt").read_bytes() == b"modified-local"

    # --force overwrites with fresh archive contents
    rc3 = cli.main(
        ["download-models", "--model", "s-nosynth", "--dest", str(dest), "--base-url", str(release_dir), "--force"]
    )
    assert rc3 == 0
    assert (dest / "runs" / "abl-s-nosynth" / "last.pt").read_bytes() == b"fake-s-checkpoint"
    assert sentinel.read_text(encoding="utf-8") == "untouched"


def test_download_via_file_url_env_and_prebuilt_generic_bank(
    tmp_path: Path, synthetic_bank: SymbolBank, monkeypatch: pytest.MonkeyPatch
):
    release_dir = tmp_path / "release"
    dest = tmp_path / "clean-data"
    _populate_fake_release(release_dir, synthetic_bank)

    monkeypatch.setenv("DEEPCURSIVE_DATA", str(dest))
    monkeypatch.setenv(ENV_RELEASE_URL, release_dir.as_uri())

    # --symbols alone downloads only generic-symbols (not s-nosynth)
    rc = cli.main(["download-models", "--symbols"])
    assert rc == 0
    assert (dest / "styles" / "generic" / "bank.npz").is_file()
    assert not (dest / "runs" / "abl-s-nosynth" / "last.pt").exists()

    # build_generic_bank() loads the pre-built bank with NO mathwriting-2024/ present!
    bank = build_generic_bank()
    assert bank.name == "generic"
    assert len(bank) == len(synthetic_bank)

    # End-to-end CLI render using the pre-built bank in a clean data dir
    md = tmp_path / "note.md"
    md.write_text("# Test\n\nFormula $a + b = c$.\n", encoding="utf-8")
    pdf = tmp_path / "note.pdf"
    rc_render = cli.main(["render", str(md), "-o", str(pdf)])
    assert rc_render == 0
    assert pdf.is_file() and pdf.stat().st_size > 200


def test_download_model_m_and_zebornito_checkpoint_fallback(
    tmp_path: Path, synthetic_bank: SymbolBank, monkeypatch: pytest.MonkeyPatch
):
    release_dir = tmp_path / "release"
    dest = tmp_path / "data"
    _populate_fake_release(release_dir, synthetic_bank)
    monkeypatch.setenv("DEEPCURSIVE_DATA", str(dest))
    monkeypatch.delenv("DEEPCURSIVE_FORMULA_CHECKPOINT", raising=False)

    rc = cli.main(["download-models", "--model", "m", "--with-zebornito", "--base-url", str(release_dir)])
    assert rc == 0
    assert (dest / "runs" / "full-v2-m" / "last.pt").is_file()
    assert (dest / "styles" / "zebornito" / "bank.npz").is_file()
    # When only model M is installed, resolve_checkpoint_path picks it automatically.
    assert resolve_checkpoint_path() == dest / "runs" / "full-v2-m" / "last.pt"


def test_checksum_mismatch_rejected(tmp_path: Path, synthetic_bank: SymbolBank, capsys):
    release_dir = tmp_path / "release"
    dest = tmp_path / "data"
    _populate_fake_release(release_dir, synthetic_bank)

    # Corrupt SHA256SUMS.txt for s-nosynth
    sums_path = release_dir / CHECKSUMS_FILENAME
    sums_path.write_text(f"{'0' * 64}  {ASSETS['s-nosynth'].filename}\n", encoding="utf-8")

    with pytest.raises(ChecksumError, match="SHA-256 mismatch"):
        download_assets(["s-nosynth"], dest=dest, base_url=str(release_dir))
    assert not (dest / "runs" / "abl-s-nosynth" / "last.pt").exists()

    rc = cli.main(["download-models", "--model", "s-nosynth", "--dest", str(dest), "--base-url", str(release_dir)])
    assert rc == EXIT_CHECKSUM_ERROR
    assert "SHA-256 mismatch" in capsys.readouterr().err


def test_missing_checksums_file_fails_unless_no_verify(tmp_path: Path, synthetic_bank: SymbolBank, capsys):
    release_dir = tmp_path / "release"
    dest = tmp_path / "data"
    _populate_fake_release(release_dir, synthetic_bank)
    (release_dir / CHECKSUMS_FILENAME).unlink()

    rc = cli.main(["download-models", "--model", "s-nosynth", "--dest", str(dest), "--base-url", str(release_dir)])
    assert rc == EXIT_CHECKSUM_ERROR
    err = capsys.readouterr().err
    assert CHECKSUMS_FILENAME in err
    assert "--no-verify" in err
    assert not (dest / "runs" / "abl-s-nosynth" / "last.pt").exists()

    # Explicitly bypassing verification with --no-verify succeeds.
    rc_ok = cli.main(["download-models", "--model", "s-nosynth", "--dest", str(dest), "--base-url", str(release_dir), "--no-verify"])
    assert rc_ok == 0
    out = capsys.readouterr().out
    assert "unverified (--no-verify)" in out
    assert (dest / "runs" / "abl-s-nosynth" / "last.pt").is_file()


def test_missing_archive_entry_in_checksums_fails_unless_no_verify(
    tmp_path: Path, synthetic_bank: SymbolBank, capsys
):
    release_dir = tmp_path / "release"
    dest = tmp_path / "data"
    sums = _populate_fake_release(release_dir, synthetic_bank)

    # Keep only generic-symbols in SHA256SUMS.txt; omit s-nosynth.
    only_gen = f"{sums[ASSETS['generic-symbols'].filename]}  {ASSETS['generic-symbols'].filename}\n"
    (release_dir / CHECKSUMS_FILENAME).write_text(only_gen, encoding="utf-8")

    rc = cli.main(["download-models", "--model", "s-nosynth", "--dest", str(dest), "--base-url", str(release_dir)])
    assert rc == EXIT_CHECKSUM_ERROR
    err = capsys.readouterr().err
    assert ASSETS["s-nosynth"].filename in err
    assert "--no-verify" in err
    assert not (dest / "runs" / "abl-s-nosynth" / "last.pt").exists()

    # With --no-verify it succeeds.
    rc_ok = cli.main(
        ["download-models", "--model", "s-nosynth", "--dest", str(dest), "--base-url", str(release_dir), "--no-verify"]
    )
    assert rc_ok == 0
    assert (dest / "runs" / "abl-s-nosynth" / "last.pt").is_file()


def test_existing_style_files_require_force_before_overwrite(
    tmp_path: Path, synthetic_bank: SymbolBank, capsys
):
    release_dir = tmp_path / "release"
    dest = tmp_path / "data"
    _populate_fake_release(release_dir, synthetic_bank)

    # Pre-populate styles/zebornito with user's existing text style files (no bank.npz).
    zeb_dir = dest / "styles" / "zebornito"
    zeb_dir.mkdir(parents=True)
    existing_meta = zeb_dir / "meta.json"
    existing_meta.write_text('{"custom": true}\n', encoding="utf-8")
    existing_lines = zeb_dir / "lines.jsonl"
    existing_lines.write_text('{"id": "mine:1"}\n', encoding="utf-8")

    # Without --force: refuses to overwrite and leaves files intact.
    rc = cli.main(["download-models", "--with-zebornito", "--dest", str(dest), "--base-url", str(release_dir)])
    assert rc == 1
    err = capsys.readouterr().err
    assert "--force" in err
    assert "zebornito" in err
    assert existing_meta.read_text(encoding="utf-8") == '{"custom": true}\n'
    assert not (zeb_dir / "bank.npz").exists()

    # With --force: warns to stderr and overwrites.
    rc_force = cli.main(
        ["download-models", "--with-zebornito", "--dest", str(dest), "--base-url", str(release_dir), "--force"]
    )
    assert rc_force == 0
    captured = capsys.readouterr()
    assert "warning: overwriting existing style files" in captured.err
    assert (zeb_dir / "bank.npz").is_file()
    assert json.loads(existing_meta.read_text(encoding="utf-8"))["name"] == "zebornito"
    # Existing unrelated files are never deleted.
    assert existing_lines.is_file()

    # Re-running without --force after installation does not overwrite and mentions --force.
    existing_meta.write_text('{"local_edit": true}\n', encoding="utf-8")
    rc_again = cli.main(["download-models", "--with-zebornito", "--dest", str(dest), "--base-url", str(release_dir)])
    assert rc_again == 0
    out_again = capsys.readouterr().out
    assert "already present" in out_again
    assert "--force" in out_again
    assert existing_meta.read_text(encoding="utf-8") == '{"local_edit": true}\n'


def test_redirect_handler_strips_authorization_on_cross_host_redirect(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    seen_requests: list[tuple[str, dict[str, str]]] = []

    class _FakeResponse(io.BytesIO):
        def __init__(self, body: bytes, status: int, headers_dict: dict[str, str], url: str):
            super().__init__(body)
            self.code = status
            self.status = status
            self.msg = "Found" if status in (301, 302, 303, 307, 308) else "OK"
            self.url = url
            msg = email.message.Message()
            for k, v in headers_dict.items():
                msg[k] = v
            self.headers = msg

        def info(self):
            return self.headers

        def geturl(self):
            return self.url

    class _FakeHTTPSHandler(urllib.request.HTTPSHandler):
        def https_open(self, req: urllib.request.Request):
            hdrs = {k.lower(): v for k, v in req.header_items()}
            seen_requests.append((req.full_url, hdrs))
            if req.full_url.startswith("https://github.com/start/"):
                # Same-host redirect first -> Authorization must be preserved.
                resp = _FakeResponse(b"", 302, {"Location": "https://github.com/same-host/file.tar.gz"}, req.full_url)
                return self.parent.error("http", req, resp, 302, "Found", resp.headers)
            if req.full_url == "https://github.com/same-host/file.tar.gz":
                # Cross-host redirect to CDN / third-party host -> Authorization MUST be stripped.
                resp = _FakeResponse(
                    b"",
                    302,
                    {"Location": "https://cdn.example.invalid/signed/file.tar.gz"},
                    req.full_url,
                )
                return self.parent.error("http", req, resp, 302, "Found", resp.headers)
            return _FakeResponse(b"payload-bytes", 200, {}, req.full_url)

    monkeypatch.setenv("GH_TOKEN", "super-secret-gh-token")
    monkeypatch.setattr(
        "deepcursive.models_download._build_url_opener",
        lambda: urllib.request.build_opener(_FakeHTTPSHandler, _StripAuthRedirectHandler),
    )

    out_file = tmp_path / "file.tar.gz"
    ok = _download_from_base_url("https://github.com/start", "file.tar.gz", out_file)
    assert ok is True
    assert out_file.read_bytes() == b"payload-bytes"

    assert len(seen_requests) == 3
    url0, hdr0 = seen_requests[0]
    url1, hdr1 = seen_requests[1]
    url2, hdr2 = seen_requests[2]

    assert url0 == "https://github.com/start/file.tar.gz"
    assert hdr0.get("authorization") == "Bearer super-secret-gh-token"

    assert url1 == "https://github.com/same-host/file.tar.gz"
    assert hdr1.get("authorization") == "Bearer super-secret-gh-token"

    assert url2 == "https://cdn.example.invalid/signed/file.tar.gz"
    assert "authorization" not in hdr2


def test_safe_extract_tar_rejects_traversal_symlinks_and_no_overwrite(tmp_path: Path):
    dest = tmp_path / "out"

    # 1. Path traversal
    bad_trav = tmp_path / "trav.tar.gz"
    _make_tar_gz(bad_trav, {"runs/abl-s-nosynth/../../evil.txt": b"boom"})
    with pytest.raises(DownloadError, match="unsafe archive member"):
        safe_extract_tar(bad_trav, dest, "runs/abl-s-nosynth")

    # 2. Wrong prefix
    bad_prefix = tmp_path / "prefix.tar.gz"
    _make_tar_gz(bad_prefix, {"other/file.txt": b"nope"})
    with pytest.raises(DownloadError, match="escapes expected prefix"):
        safe_extract_tar(bad_prefix, dest, "runs/abl-s-nosynth")

    # 3. Symlink member
    bad_link = tmp_path / "link.tar.gz"
    with tarfile.open(bad_link, "w:gz") as tar:
        info = tarfile.TarInfo(name="runs/abl-s-nosynth/link")
        info.type = tarfile.SYMTYPE
        info.linkname = "/etc/passwd"
        tar.addfile(info)
    with pytest.raises(DownloadError, match="symlinks/devices disallowed"):
        safe_extract_tar(bad_link, dest, "runs/abl-s-nosynth")

    # 4. overwrite=False refuses existing file
    good = tmp_path / "good.tar.gz"
    _make_tar_gz(good, {"styles/zebornito/meta.json": b'{"name": "zebornito"}\n'})
    safe_extract_tar(good, dest, "styles/zebornito", overwrite=False)
    with pytest.raises(DownloadError, match="--force"):
        safe_extract_tar(good, dest, "styles/zebornito", overwrite=False)


def test_download_via_mocked_gh_cli(
    tmp_path: Path, synthetic_bank: SymbolBank, monkeypatch: pytest.MonkeyPatch
):
    release_dir = tmp_path / "release"
    dest = tmp_path / "data"
    _populate_fake_release(release_dir, synthetic_bank)
    monkeypatch.delenv(ENV_RELEASE_URL, raising=False)
    monkeypatch.setattr("shutil.which", lambda name: "/fake/gh" if name == "gh" else None)

    calls: list[list[str]] = []

    def fake_run(cmd, capture_output=True, text=True, check=False):
        calls.append(list(cmd))
        pattern = cmd[cmd.index("--pattern") + 1]
        out_dir = Path(cmd[cmd.index("--dir") + 1])
        src = release_dir / pattern
        if src.is_file():
            (out_dir / pattern).write_bytes(src.read_bytes())
            return subprocess.CompletedProcess(cmd, 0, "", "")
        return subprocess.CompletedProcess(cmd, 1, "", "asset not found")

    monkeypatch.setattr("subprocess.run", fake_run)

    assert DEFAULT_TAG == "mcp-beta"
    results = download_assets(["s-nosynth"], dest=dest, repo="matejban/deepcursive", tag="mcp-beta")
    assert len(results) == 1
    assert results[0].status == "downloaded"
    assert results[0].checksum_verified is True
    assert (dest / "runs" / "abl-s-nosynth" / "last.pt").is_file()
    assert any("--repo" in c and "matejban/deepcursive" in c for c in calls)


def test_download_fails_cleanly_without_gh(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys):
    monkeypatch.delenv(ENV_RELEASE_URL, raising=False)
    monkeypatch.setattr("shutil.which", lambda _: None)
    rc = cli.main(
        ["download-models", "--model", "s-nosynth", "--dest", str(tmp_path / "data"), "--repo", "matejban/deepcursive"]
    )
    assert rc == 1
    err = capsys.readouterr().err
    assert "gh" in err
    assert "DEEPCURSIVE_RELEASE_URL" in err


# ---------------------------------------------------------------------------
# Hugging Face models (pinned revision + hard-coded SHA-256)
# ---------------------------------------------------------------------------


def _fake_hub(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, dict[str, bytes]]:
    from deepcursive import models_download as md

    mirror = tmp_path / "hf-mirror"
    mirror.mkdir()
    files = {"config.json": b'{"fake": true}\n', "model.safetensors": b"fake-weights"}
    for name, data in files.items():
        (mirror / name).write_bytes(data)
    real = md.HUB_MODELS["m-nosynth"]
    fake = md.HubModel(
        key=real.key, repo=real.repo, revision=real.revision, prefix=real.prefix,
        files=tuple((n, sha256_file(mirror / n)) for n in files),
        marker=real.marker, description=real.description,
        license_name=real.license_name, license_note=real.license_note,
    )
    monkeypatch.setitem(md.HUB_MODELS, "m-nosynth", fake)
    monkeypatch.setenv(md.ENV_HF_ENDPOINT, str(mirror))
    return mirror, files


def test_default_model_is_m_nosynth_from_hub(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys):
    _, files = _fake_hub(tmp_path, monkeypatch)
    dest = tmp_path / "data"
    rc = cli.main(["download-models", "--dest", str(dest)])
    assert rc == 0
    out = capsys.readouterr().out
    assert "m-nosynth: downloaded" in out and "sha256 ok" in out
    for name, data in files.items():
        assert (dest / "models" / "formula-m-nosynth" / name).read_bytes() == data
    assert not list(dest.glob("deepcursive-hf-*")), "temporary download dir must be cleaned up"

    rc2 = cli.main(["download-models", "--dest", str(dest)])
    assert rc2 == 0
    assert "already present" in capsys.readouterr().out

    monkeypatch.delenv("DEEPCURSIVE_FORMULA_CHECKPOINT", raising=False)
    monkeypatch.setenv("DEEPCURSIVE_DATA", str(dest))
    assert resolve_checkpoint_path() == dest / "models" / "formula-m-nosynth" / "model.safetensors"
    # A local training checkpoint of the same model still wins.
    best = dest / "runs" / "full-v2-m-nosynth" / "last.pt"
    best.parent.mkdir(parents=True)
    best.write_bytes(b"x")
    assert resolve_checkpoint_path() == best


def test_hub_checksum_mismatch_leaves_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys):
    mirror, _ = _fake_hub(tmp_path, monkeypatch)
    (mirror / "model.safetensors").write_bytes(b"tampered")
    dest = tmp_path / "data"
    rc = cli.main(["download-models", "--model", "m-nosynth", "--dest", str(dest)])
    assert rc == EXIT_CHECKSUM_ERROR
    assert "SHA-256 mismatch" in capsys.readouterr().err
    assert not (dest / "models" / "formula-m-nosynth").exists()
    assert not list(dest.glob("deepcursive-hf-*"))


def test_hub_rejects_plain_http_endpoint(tmp_path: Path):
    from deepcursive.models_download import download_hub_model

    with pytest.raises(DownloadError, match="non-HTTPS"):
        download_hub_model("m-nosynth", dest=tmp_path, endpoint="http://example.com")


def test_hub_model_pins_revision_and_digests():
    from deepcursive.models_download import HUB_MODELS

    model = HUB_MODELS["m-nosynth"]
    assert len(model.revision) == 40
    assert {name for name, _ in model.files} == {"config.json", "model.safetensors"}
    assert all(len(digest) == 64 for _, digest in model.files)


def test_style_packs_default_to_pinned_hub_assets(tmp_path: Path, synthetic_bank: SymbolBank, monkeypatch: pytest.MonkeyPatch, capsys):
    from deepcursive import models_download as md

    assert _REAL_ASSETS_URL.startswith("https://huggingface.co/mbanban/deepcursive-assets/resolve/")
    assert len(_REAL_ASSETS_URL.rsplit("/", 1)[1]) == 40, "assets must be pinned to a commit"
    mirror = tmp_path / "assets"
    _populate_fake_release(mirror, synthetic_bank)
    monkeypatch.setattr(md, "DEFAULT_ASSETS_URL", str(mirror))
    monkeypatch.setattr("shutil.which", lambda _: None)  # gh must not be needed
    dest = tmp_path / "data"
    rc = cli.main(["download-models", "--symbols", "--with-zebornito", "--dest", str(dest)])
    assert rc == 0, capsys.readouterr().err
    assert (dest / "styles" / "generic" / "bank.npz").is_file()
    assert (dest / "styles" / "zebornito" / "bank.npz").is_file()


def test_legacy_models_fail_clearly_without_explicit_source(tmp_path: Path, capsys):
    rc = cli.main(["download-models", "--symbols", "--model", "s-nosynth", "--dest", str(tmp_path / "data")])
    assert rc == 1
    err = capsys.readouterr().err
    assert "not on Hugging Face" in err and "--repo" in err
    assert not (tmp_path / "data").exists()
