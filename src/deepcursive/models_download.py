"""Download model weights (Hugging Face) and style packs (GitHub Release or URL).

Subcommand:
    deepcursive download-models [--model m-nosynth|s-nosynth|m] [--symbols] [--with-zebornito] [--dest DIR]

Formula model ``m-nosynth`` (the default model) comes from the public Hugging
Face repo ``mbanban/deepcursive-formula-m`` at a pinned revision, and every
file is checked against a SHA-256 digest hard-coded below. Set
``$DEEPCURSIVE_HF_ENDPOINT`` to a mirror URL or a local directory to override
the endpoint.

Release archives (symbols, styles, legacy checkpoints) come from, in order of precedence:
1. ``--base-url`` or ``$DEEPCURSIVE_RELEASE_URL`` (``https://``, ``http://``,
   ``file://``, or a local directory path)
2. A GitHub Release via the ``gh`` CLI, only when ``--repo``/``--tag`` (or
   ``$DEEPCURSIVE_RELEASE_REPO``/``$DEEPCURSIVE_RELEASE_TAG``) is given explicitly
3. Default: the public Hugging Face repo ``mbanban/deepcursive-assets`` at a
   pinned revision (``DEFAULT_ASSETS_URL``; the generic symbols and style
   ``zebornito``; legacy ``s-nosynth``/``m`` archives are not there)

SHA-256 verification against ``SHA256SUMS.txt`` is mandatory by default; a
missing checksum file, missing entry, or digest mismatch fails unless
``--no-verify`` is explicitly passed.

Nothing is ever published or uploaded by this module. Existing files under the
destination directory are never deleted; existing style files under
``styles/<name>`` are never overwritten without ``--force``.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import dataclass
import hashlib
import os
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import sys
import tarfile
import tempfile
import urllib.error
import urllib.parse
import urllib.request

from .paths import data_dir

DEFAULT_REPO = "matejban/deepcursive"
DEFAULT_TAG = "mcp-beta"
ENV_RELEASE_URL = "DEEPCURSIVE_RELEASE_URL"
ENV_RELEASE_REPO = "DEEPCURSIVE_RELEASE_REPO"
ENV_RELEASE_TAG = "DEEPCURSIVE_RELEASE_TAG"
CHECKSUMS_FILENAME = "SHA256SUMS.txt"
# Public, pinned (commit) source for the style-pack archives and their SHA256SUMS.txt.
DEFAULT_ASSETS_URL = (
    "https://huggingface.co/mbanban/deepcursive-assets/resolve/79b3e7c0d73058503efa12047e194b42ce8d157b"
)
EXIT_CHECKSUM_ERROR = 3
_CHUNK_BYTES = 1 << 20
_AUTH_ALLOWED_HOSTS = frozenset(
    {
        "github.com",
        "api.github.com",
        "objects.githubusercontent.com",
    }
)


class DownloadError(RuntimeError):
    """Raised when downloading, verifying, or extracting a release asset fails."""


class ChecksumError(DownloadError):
    """Raised when SHA-256 verification fails (missing manifest, missing entry, or mismatch)."""


@dataclass(frozen=True)
class ReleaseAsset:
    """One downloadable archive in a DeepCursive release."""

    key: str
    filename: str
    prefix: str
    marker: str
    description: str
    license_name: str
    license_note: str


ASSETS: dict[str, ReleaseAsset] = {
    "s-nosynth": ReleaseAsset(
        key="s-nosynth",
        filename="deepcursive-formula-s-nosynth.tar.gz",
        prefix="runs/abl-s-nosynth",
        marker="runs/abl-s-nosynth/last.pt",
        description="Formula model S (human-only, best CER 0.038)",
        license_name="CC BY-NC-SA 4.0",
        license_note="Trained on Google MathWriting; non-commercial use only.",
    ),
    "m": ReleaseAsset(
        key="m",
        filename="deepcursive-formula-m.tar.gz",
        prefix="runs/full-v2-m",
        marker="runs/full-v2-m/last.pt",
        description="Formula model M (larger checkpoint, 60k steps)",
        license_name="CC BY-NC-SA 4.0",
        license_note="Trained on Google MathWriting; non-commercial use only.",
    ),
    "generic-symbols": ReleaseAsset(
        key="generic-symbols",
        filename="deepcursive-generic-symbols.tar.gz",
        prefix="styles/generic",
        marker="styles/generic/bank.npz",
        description="Generic handwritten symbol bank (built from MathWriting isolated symbols)",
        license_name="CC BY-NC-SA 4.0",
        license_note="Derived from Google MathWriting isolated symbols; non-commercial use only.",
    ),
    "zebornito": ReleaseAsset(
        key="zebornito",
        filename="deepcursive-style-zebornito.tar.gz",
        prefix="styles/zebornito",
        marker="styles/zebornito/bank.npz",
        description="Owner handwriting style pack 'zebornito' (symbols + text style)",
        license_name="Author permission (non-MathWriting)",
        license_note="Personal handwriting with transcriptions of the project author; shared with author's explicit permission.",
    ),
}

@dataclass(frozen=True)
class HubModel:
    """A formula model published on the Hugging Face Hub at a pinned revision."""

    key: str
    repo: str
    revision: str
    prefix: str
    files: tuple[tuple[str, str], ...]  # (filename, sha256)
    marker: str
    description: str
    license_name: str
    license_note: str

    @property
    def filename(self) -> str:
        return f"{self.repo}@{self.revision[:7]}"


ENV_HF_ENDPOINT = "DEEPCURSIVE_HF_ENDPOINT"
DEFAULT_HF_ENDPOINT = "https://huggingface.co"

HUB_MODELS: dict[str, HubModel] = {
    "m-nosynth": HubModel(
        key="m-nosynth",
        repo="mbanban/deepcursive-formula-m",
        revision="d037b4436acc38f7294e2d36b63b74a1dcf80036",
        prefix="models/formula-m-nosynth",
        files=(
            ("config.json", "e5caa73a4e90f6696836550423a721834db62ca1aebcdcf7e81c93747c8138ec"),
            ("model.safetensors", "92e8a9ef8fae1ef3037c150979e69ace2488fdb74c3e2ff403c1cbe342ef52a2"),
        ),
        marker="models/formula-m-nosynth/model.safetensors",
        description="Formula model M without synthetic data (best: CER 0.029), from Hugging Face",
        license_name="CC BY-NC-SA 4.0",
        license_note="Trained on Google MathWriting; non-commercial use only.",
    ),
}

DEFAULT_MODEL = "m-nosynth"
MODEL_CHOICES: tuple[str, ...] = ("m-nosynth", "s-nosynth", "m")


@dataclass(frozen=True)
class DownloadResult:
    """Outcome for a single requested release asset."""

    asset: ReleaseAsset | HubModel
    status: str  # "downloaded", "already_present", "would_download"
    target_dir: Path
    size_bytes: int
    checksum_verified: bool = False


def format_size(num_bytes: int) -> str:
    """Human-readable byte size (binary units)."""
    size = float(max(0, num_bytes))
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024.0 or unit == "GB":
            return f"{int(size)} B" if unit == "B" else f"{size:.1f} {unit}"
        size /= 1024.0
    return f"{size:.1f} GB"


def dir_size_bytes(path: Path) -> int:
    """Total size of all regular files under ``path`` (or ``path`` itself)."""
    if path.is_file():
        return path.stat().st_size
    if not path.is_dir():
        return 0
    total = 0
    for root, _, files in os.walk(path):
        for fname in files:
            fpath = Path(root) / fname
            try:
                if fpath.is_file() and not fpath.is_symlink():
                    total += fpath.stat().st_size
            except OSError:
                pass
    return total


def _existing_files(path: Path) -> list[str]:
    """Return sorted relative paths of existing files under ``path``."""
    if not path.is_dir():
        return []
    found: list[str] = []
    for root, _, files in os.walk(path):
        for fname in files:
            fpath = Path(root) / fname
            try:
                rel = fpath.relative_to(path)
            except ValueError:
                rel = Path(fname)
            found.append(str(rel))
    return sorted(found)


def sha256_file(path: Path) -> str:
    """Return lowercase hex SHA-256 digest of ``path``."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(_CHUNK_BYTES):
            h.update(chunk)
    return h.hexdigest()


def parse_checksums(text: str) -> dict[str, str]:
    """Parse ``SHA256SUMS.txt`` lines into ``{basename: lowercase_hex}``."""
    out: dict[str, str] = {}
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split(None, 1)
        if len(parts) != 2:
            continue
        digest, name = parts[0].lower(), parts[1].strip()
        if name.startswith("*"):
            name = name[1:]
        if len(digest) == 64 and all(c in "0123456789abcdef" for c in digest):
            out[PurePosixPath(name).name] = digest
    return out


def _normalize_member_path(name: str) -> PurePosixPath:
    """Normalize a tar member path and reject traversal or absolute paths."""
    cleaned = name.replace("\\", "/")
    while cleaned.startswith("./"):
        cleaned = cleaned[2:]
    if not cleaned or cleaned.startswith("/"):
        raise DownloadError(f"unsafe archive member path: {name!r}")
    p = PurePosixPath(cleaned)
    if p.is_absolute() or ".." in p.parts:
        raise DownloadError(f"unsafe archive member path: {name!r}")
    return p


def verify_archive_members(tar: tarfile.TarFile, expected_prefix: str) -> list[tarfile.TarInfo]:
    """Validate that every archive member is a safe file/dir inside ``expected_prefix``."""
    prefix_parts = PurePosixPath(expected_prefix).parts
    safe_members: list[tarfile.TarInfo] = []
    for member in tar.getmembers():
        if not (member.isfile() or member.isdir()):
            raise DownloadError(
                f"refusing unsupported archive member type for {member.name!r} (symlinks/devices disallowed)"
            )
        norm = _normalize_member_path(member.name)
        if len(norm.parts) < len(prefix_parts) or norm.parts[: len(prefix_parts)] != prefix_parts:
            raise DownloadError(
                f"archive member {member.name!r} escapes expected prefix {expected_prefix!r}"
            )
        safe_members.append(member)
    if not safe_members:
        raise DownloadError("archive is empty")
    return safe_members


def safe_extract_tar(
    archive: Path,
    dest: Path,
    expected_prefix: str,
    *,
    overwrite: bool = True,
) -> list[Path]:
    """Validate and extract a ``.tar.gz`` archive into ``dest``.

    When ``overwrite=False``, refuses to overwrite any existing file on disk
    before writing anything.
    """
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    extracted: list[Path] = []
    try:
        with tarfile.open(archive, "r:*") as tar:
            members = verify_archive_members(tar, expected_prefix)
            dest_resolved = dest.resolve()
            resolved_members: list[tuple[tarfile.TarInfo, Path]] = []
            for member in members:
                rel = _normalize_member_path(member.name)
                target = (dest / Path(*rel.parts)).resolve()
                try:
                    target.relative_to(dest_resolved)
                except ValueError as exc:
                    raise DownloadError(
                        f"archive member {member.name!r} resolves outside destination {dest}"
                    ) from exc
                resolved_members.append((member, target))

            if not overwrite:
                collisions = [str(t) for m, t in resolved_members if m.isfile() and t.exists()]
                if collisions:
                    preview = ", ".join(collisions[:3])
                    extra = f" (+{len(collisions) - 3} more)" if len(collisions) > 3 else ""
                    raise DownloadError(
                        f"refusing to overwrite existing file(s): {preview}{extra}; pass --force to overwrite"
                    )

            for member, target in resolved_members:
                if member.isdir():
                    target.mkdir(parents=True, exist_ok=True)
                else:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    src_fh = tar.extractfile(member)
                    if src_fh is None:
                        raise DownloadError(f"could not read member {member.name!r} from {archive.name}")
                    tmp_target = target.with_name(f".{target.name}.tmp.{os.getpid()}")
                    try:
                        with src_fh, tmp_target.open("wb") as out_fh:
                            shutil.copyfileobj(src_fh, out_fh, _CHUNK_BYTES)
                        os.replace(tmp_target, target)
                    finally:
                        if tmp_target.exists():
                            tmp_target.unlink()
                    extracted.append(target)
    except tarfile.TarError as exc:
        raise DownloadError(f"corrupt or unreadable archive {archive.name}: {exc}") from exc
    return extracted


def _url_origin(url: str) -> tuple[str, str, int | None]:
    """Return normalized ``(scheme, host, port)`` for redirect-origin comparison."""
    parsed = urllib.parse.urlparse(url)
    scheme = parsed.scheme.lower()
    host = (parsed.hostname or "").lower()
    port = parsed.port
    if port is None:
        if scheme == "https":
            port = 443
        elif scheme == "http":
            port = 80
    return (scheme, host, port)


class _StripAuthRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Redirect handler that removes ``Authorization`` whenever the origin changes."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        new_req = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new_req is None:
            return None
        if _url_origin(new_req.full_url) != _url_origin(req.full_url):
            for hdr_map in (new_req.headers, new_req.unredirected_hdrs):
                for key in [k for k in hdr_map if k.lower() == "authorization"]:
                    del hdr_map[key]
        return new_req


def _build_url_opener() -> urllib.request.OpenerDirector:
    """Build an URL opener that strips ``Authorization`` on cross-host redirects."""
    return urllib.request.build_opener(_StripAuthRedirectHandler)


def _resolve_local_base(base_url: str) -> Path | None:
    """Return a local directory Path if ``base_url`` is a local dir or ``file://`` URL."""
    parsed = urllib.parse.urlparse(base_url)
    if parsed.scheme == "file":
        local = urllib.request.url2pathname(parsed.path)
        if parsed.netloc and parsed.netloc != "localhost":
            local = f"//{parsed.netloc}{local}"
        return Path(local)
    if parsed.scheme in ("http", "https"):
        return None
    return Path(base_url).expanduser()


def _download_from_base_url(
    base_url: str,
    filename: str,
    target_path: Path,
    *,
    optional: bool = False,
) -> bool:
    """Fetch ``filename`` from a URL or local directory into ``target_path``."""
    local_dir = _resolve_local_base(base_url)
    if local_dir is not None:
        src = local_dir / filename
        if not src.is_file():
            if optional:
                return False
            raise DownloadError(f"asset {filename!r} not found in {local_dir}")
        shutil.copyfile(src, target_path)
        return True

    url = base_url.rstrip("/") + "/" + urllib.parse.quote(filename)
    headers = {"User-Agent": "deepcursive-download-models"}
    parsed = urllib.parse.urlparse(url)
    token = os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN")
    if token and parsed.scheme == "https" and (parsed.hostname or "").lower() in _AUTH_ALLOWED_HOSTS:
        headers["Authorization"] = f"Bearer {token}"

    req = urllib.request.Request(url, headers=headers)
    opener = _build_url_opener()
    try:
        with opener.open(req, timeout=120) as resp, target_path.open("wb") as out:
            while chunk := resp.read(_CHUNK_BYTES):
                out.write(chunk)
        return True
    except urllib.error.HTTPError as exc:
        if optional and exc.code == 404:
            return False
        raise DownloadError(f"HTTP {exc.code} downloading {url}: {exc.reason}") from exc
    except (urllib.error.URLError, OSError, TimeoutError) as exc:
        if optional:
            return False
        raise DownloadError(f"failed to download {url}: {exc}") from exc


def _download_from_gh(
    repo: str,
    tag: str,
    filename: str,
    dest_dir: Path,
    *,
    optional: bool = False,
) -> Path | None:
    """Download ``filename`` from a private GitHub Release via ``gh``."""
    gh_bin = shutil.which("gh")
    if gh_bin is None:
        if optional:
            return None
        raise DownloadError(
            "GitHub CLI ('gh') not found. Install it (https://cli.github.com/) and run "
            "'gh auth login', or set DEEPCURSIVE_RELEASE_URL to an archive URL / local folder."
        )
    cmd = [
        gh_bin,
        "release",
        "download",
        tag,
        "--repo",
        repo,
        "--pattern",
        filename,
        "--dir",
        str(dest_dir),
        "--clobber",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    target = dest_dir / filename
    if proc.returncode != 0 or not target.is_file():
        if optional:
            return None
        detail = (proc.stderr or proc.stdout or "").strip()
        raise DownloadError(
            f"gh release download failed for {filename} (repo={repo}, tag={tag}): {detail or f'exit {proc.returncode}'}\n"
            f"Hint: run 'gh auth login' with an account that has collaborator access to {repo}, "
            f"verify the release tag '{tag}' exists, or set {ENV_RELEASE_URL}."
        )
    return target


def _fetch_checksums_required(
    tmp_dir: Path,
    *,
    base_url: str | None,
    repo: str,
    tag: str,
) -> dict[str, str]:
    """Download and parse ``SHA256SUMS.txt``, failing if missing or unreadable."""
    sums_path = tmp_dir / CHECKSUMS_FILENAME
    try:
        if base_url is not None:
            _download_from_base_url(base_url, CHECKSUMS_FILENAME, sums_path, optional=False)
        else:
            _download_from_gh(repo, tag, CHECKSUMS_FILENAME, tmp_dir, optional=False)
    except DownloadError as exc:
        msg = str(exc)
        low = msg.lower()
        is_missing_manifest = (
            "not found in" in low
            or "http 404" in low
            or "no assets match" in low
            or "asset not found" in low
            or "no asset" in low
        )
        if is_missing_manifest:
            raise ChecksumError(
                f"required checksum file {CHECKSUMS_FILENAME} is missing ({msg}); "
                "refusing unverified download (pass --no-verify to bypass)"
            ) from exc
        # Preserve real auth / network / missing-gh / missing-release error verbatim.
        raise

    if not sums_path.is_file():
        raise ChecksumError(
            f"required checksum file {CHECKSUMS_FILENAME} was not downloaded; "
            "refusing unverified download (pass --no-verify to bypass)"
        )
    checksums = parse_checksums(sums_path.read_text(encoding="utf-8", errors="replace"))
    if not checksums:
        raise ChecksumError(
            f"{CHECKSUMS_FILENAME} contains no valid SHA-256 entries; "
            "refusing unverified download (pass --no-verify to bypass)"
        )
    return checksums


def download_assets(
    asset_keys: Sequence[str],
    *,
    dest: Path | None = None,
    repo: str | None = None,
    tag: str | None = None,
    base_url: str | None = None,
    force: bool = False,
    dry_run: bool = False,
    verify_checksums: bool = True,
) -> list[DownloadResult]:
    """Download and extract one or more release assets into ``dest``."""
    if not asset_keys:
        raise ValueError("at least one asset key must be requested")
    unknown = [k for k in asset_keys if k not in ASSETS]
    if unknown:
        raise ValueError(f"unknown asset(s): {unknown}; expected one of {sorted(ASSETS)}")

    # Preserve order while removing duplicates.
    ordered_keys = list(dict.fromkeys(asset_keys))
    dest_root = Path(dest).expanduser() if dest is not None else data_dir()
    resolved_base_url = (
        base_url.strip()
        if base_url is not None and base_url.strip()
        else os.environ.get(ENV_RELEASE_URL, "").strip() or None
    )
    resolved_repo = (
        repo.strip()
        if repo is not None and repo.strip()
        else os.environ.get(ENV_RELEASE_REPO, "").strip() or DEFAULT_REPO
    )
    resolved_tag = (
        tag.strip()
        if tag is not None and tag.strip()
        else os.environ.get(ENV_RELEASE_TAG, "").strip() or DEFAULT_TAG
    )

    results: list[DownloadResult] = []
    pending: list[ReleaseAsset] = []
    for key in ordered_keys:
        asset = ASSETS[key]
        marker_path = dest_root / asset.marker
        target_dir = dest_root / asset.prefix
        is_style_asset = asset.prefix.startswith("styles/")
        existing_style_files = _existing_files(target_dir) if is_style_asset else []

        if not force and marker_path.is_file():
            results.append(
                DownloadResult(
                    asset=asset,
                    status="already_present",
                    target_dir=target_dir,
                    size_bytes=dir_size_bytes(target_dir),
                )
            )
        elif not force and is_style_asset and existing_style_files:
            preview = ", ".join(existing_style_files[:5])
            extra = f" (+{len(existing_style_files) - 5} more)" if len(existing_style_files) > 5 else ""
            raise DownloadError(
                f"existing style files found in {target_dir} ({preview}{extra}); "
                "refusing to overwrite without --force"
            )
        elif dry_run:
            results.append(
                DownloadResult(
                    asset=asset,
                    status="would_download",
                    target_dir=target_dir,
                    size_bytes=0,
                )
            )
        else:
            if force and is_style_asset and existing_style_files:
                print(
                    f"warning: overwriting existing style files in {target_dir} (--force)",
                    file=sys.stderr,
                )
            pending.append(asset)

    if not pending:
        return results

    with tempfile.TemporaryDirectory(prefix="deepcursive-dl-") as tmp:
        tmp_dir = Path(tmp)
        checksums: dict[str, str] = {}
        if verify_checksums:
            checksums = _fetch_checksums_required(
                tmp_dir,
                base_url=resolved_base_url,
                repo=resolved_repo,
                tag=resolved_tag,
            )
            missing_entries = [a.filename for a in pending if a.filename not in checksums]
            if missing_entries:
                raise ChecksumError(
                    f"{CHECKSUMS_FILENAME} has no SHA-256 entry for {', '.join(missing_entries)}; "
                    "refusing unverified download (pass --no-verify to bypass)"
                )

        for asset in pending:
            archive_path = tmp_dir / asset.filename
            if resolved_base_url is not None:
                _download_from_base_url(resolved_base_url, asset.filename, archive_path, optional=False)
            else:
                _download_from_gh(resolved_repo, resolved_tag, asset.filename, tmp_dir, optional=False)

            verified = False
            if verify_checksums:
                expected_sha = checksums[asset.filename]
                actual_sha = sha256_file(archive_path)
                if actual_sha != expected_sha:
                    raise ChecksumError(
                        f"SHA-256 mismatch for {asset.filename}: expected {expected_sha}, got {actual_sha}"
                    )
                verified = True

            safe_extract_tar(
                archive_path,
                dest_root,
                asset.prefix,
                overwrite=force or not asset.prefix.startswith("styles/"),
            )
            marker_path = dest_root / asset.marker
            if not marker_path.is_file():
                raise DownloadError(
                    f"archive {asset.filename} extracted without expected file {asset.marker}"
                )
            target_dir = dest_root / asset.prefix
            results.append(
                DownloadResult(
                    asset=asset,
                    status="downloaded",
                    target_dir=target_dir,
                    size_bytes=dir_size_bytes(target_dir),
                    checksum_verified=verified,
                )
            )

    return results


def download_hub_model(
    key: str,
    *,
    dest: Path | None = None,
    endpoint: str | None = None,
    force: bool = False,
    dry_run: bool = False,
    verify_checksums: bool = True,
) -> DownloadResult:
    """Download one pinned Hugging Face model into ``<dest>/<prefix>/``.

    Files are fetched into a temporary directory, checked against the pinned
    SHA-256 digests, and only then moved into place, so a failed or corrupted
    download never leaves a half-written model behind.
    """
    if key not in HUB_MODELS:
        raise ValueError(f"unknown hub model {key!r}; expected one of {sorted(HUB_MODELS)}")
    model = HUB_MODELS[key]
    dest_root = Path(dest).expanduser() if dest is not None else data_dir()
    target_dir = dest_root / model.prefix
    if not force and all((target_dir / name).is_file() for name, _ in model.files):
        return DownloadResult(model, "already_present", target_dir, dir_size_bytes(target_dir))
    if dry_run:
        return DownloadResult(model, "would_download", target_dir, 0)

    base = (endpoint or os.environ.get(ENV_HF_ENDPOINT, "").strip() or DEFAULT_HF_ENDPOINT).rstrip("/")
    local = _resolve_local_base(base)
    if local is None:
        parsed = urllib.parse.urlparse(base)
        if parsed.scheme != "https" and (parsed.hostname or "") not in ("localhost", "127.0.0.1"):
            raise DownloadError(f"refusing non-HTTPS Hugging Face endpoint: {base}")
        base = f"{base}/{model.repo}/resolve/{model.revision}"

    dest_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="deepcursive-hf-", dir=dest_root) as tmp:
        tmp_dir = Path(tmp)
        for name, expected in model.files:
            part = tmp_dir / name
            _download_from_base_url(base, name, part)
            if verify_checksums:
                actual = sha256_file(part)
                if actual != expected:
                    raise ChecksumError(
                        f"SHA-256 mismatch for {model.repo}/{name}: expected {expected}, got {actual}"
                    )
        target_dir.mkdir(parents=True, exist_ok=True)
        for name, _ in model.files:
            os.replace(tmp_dir / name, target_dir / name)
    return DownloadResult(
        model, "downloaded", target_dir, dir_size_bytes(target_dir), checksum_verified=verify_checksums
    )


def resolve_requested_assets(args: argparse.Namespace) -> list[str]:
    """Compute the ordered list of asset keys requested by CLI arguments."""
    keys: list[str] = []
    if getattr(args, "all", False):
        keys.extend(["generic-symbols", "zebornito", DEFAULT_MODEL])
    if getattr(args, "symbols", False):
        keys.append("generic-symbols")
    model = getattr(args, "model", None)
    if model is not None:
        keys.append(model)
    if getattr(args, "with_zebornito", False):
        keys.append("zebornito")
    if not keys:
        keys.append(DEFAULT_MODEL)
    return list(dict.fromkeys(keys))


def add_cli_command(sub) -> None:
    """Register ``deepcursive download-models`` on the top-level subparser."""
    p = sub.add_parser(
        "download-models",
        help="download formula model weights and style packs (Hugging Face by default)",
    )
    p.add_argument(
        "--model",
        choices=MODEL_CHOICES,
        default=None,
        help=(
            f"formula model to download (default: {DEFAULT_MODEL} from Hugging Face when no other pack "
            "is chosen; s-nosynth and m are legacy Release archives)"
        ),
    )
    p.add_argument(
        "--symbols",
        action="store_true",
        help="download the pre-built generic handwritten symbol bank (~1.1 MB, CC BY-NC-SA 4.0)",
    )
    p.add_argument(
        "--with-zebornito",
        action="store_true",
        help="download the owner's handwriting style pack 'zebornito' (symbols + text style)",
    )
    p.add_argument(
        "--all",
        action="store_true",
        help=(
            f"download generic symbols, style 'zebornito', and formula model {DEFAULT_MODEL} "
            f"(Hugging Face; offline: set ${ENV_HF_ENDPOINT} to a directory with its files)"
        ),
    )
    p.add_argument(
        "--dest",
        type=Path,
        default=None,
        help="destination data directory (default: $DEEPCURSIVE_DATA or <repo>/data)",
    )
    p.add_argument(
        "--tag",
        default=None,
        help=f"GitHub Release tag (default: ${ENV_RELEASE_TAG} or {DEFAULT_TAG!r})",
    )
    p.add_argument(
        "--repo",
        default=None,
        help=f"GitHub repository OWNER/NAME (default: ${ENV_RELEASE_REPO} or {DEFAULT_REPO!r})",
    )
    p.add_argument(
        "--base-url",
        default=None,
        help=f"download base URL or local directory instead of 'gh' (default: ${ENV_RELEASE_URL})",
    )
    p.add_argument(
        "--force",
        action="store_true",
        help="re-download and overwrite assets/style files even if already present",
    )
    p.add_argument(
        "--no-verify",
        action="store_true",
        help="skip SHA-256 verification against SHA256SUMS.txt (insecure; fails by default if missing)",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="print what would be downloaded and where without writing files",
    )
    p.add_argument(
        "--list",
        action="store_true",
        help="list available release assets and their licenses, then exit",
    )


def run_cli_download_models(args: argparse.Namespace) -> int:
    """Execute ``deepcursive download-models``."""
    if getattr(args, "list", False):
        print("Formula models on Hugging Face:")
        for model in HUB_MODELS.values():
            print(f"  {model.key:<16} {model.filename:<38} [{model.license_name}]")
            print(f"      -> <data>/{model.prefix}/  ({model.description})")
        print("Available DeepCursive release assets:")
        for asset in ASSETS.values():
            print(f"  {asset.key:<16} {asset.filename:<38} [{asset.license_name}]")
            print(f"      -> <data>/{asset.prefix}/  ({asset.description})")
        return 0

    keys = resolve_requested_assets(args)
    dest = args.dest.expanduser() if args.dest is not None else data_dir()
    base_url = args.base_url or os.environ.get(ENV_RELEASE_URL, "").strip() or None
    explicit_repo = args.repo or os.environ.get(ENV_RELEASE_REPO, "").strip() or None
    explicit_tag = args.tag or os.environ.get(ENV_RELEASE_TAG, "").strip() or None
    repo = explicit_repo or DEFAULT_REPO
    tag = explicit_tag or DEFAULT_TAG
    if base_url is None and explicit_repo is None and explicit_tag is None:
        base_url = DEFAULT_ASSETS_URL
        legacy = [k for k in keys if k in ("s-nosynth", "m")]
        if legacy:
            print(
                f"error: legacy model archive(s) {legacy} are not on Hugging Face; use the default model "
                f"({DEFAULT_MODEL}), or pass --base-url / --repo / --tag (or $DEEPCURSIVE_RELEASE_URL) "
                "to fetch them from your own Release",
                file=sys.stderr,
            )
            return 1
    source_desc = base_url if base_url else f"GitHub Release {repo}@{tag} (via gh)"
    verify_checksums = not bool(getattr(args, "no_verify", False))

    hub_keys = [k for k in keys if k in HUB_MODELS]
    release_keys = [k for k in keys if k not in HUB_MODELS]
    if not release_keys:
        source_desc = f"Hugging Face ({os.environ.get(ENV_HF_ENDPOINT, '').strip() or DEFAULT_HF_ENDPOINT})"
    elif hub_keys:
        source_desc += " + Hugging Face"
    try:
        results = []
        if release_keys:
            results.extend(
                download_assets(
                    release_keys,
                    dest=dest,
                    repo=repo,
                    tag=tag,
                    base_url=base_url,
                    force=bool(args.force),
                    dry_run=bool(args.dry_run),
                    verify_checksums=verify_checksums,
                )
            )
        for key in hub_keys:
            results.append(
                download_hub_model(
                    key,
                    dest=dest,
                    force=bool(args.force),
                    dry_run=bool(args.dry_run),
                    verify_checksums=verify_checksums,
                )
            )
    except ChecksumError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_CHECKSUM_ERROR
    except (DownloadError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    print(f"source: {source_desc}")
    print(f"destination: {dest}")
    total_bytes = 0
    for res in results:
        total_bytes += res.size_bytes
        if res.status == "already_present":
            tag_str = f"already present ({format_size(res.size_bytes)}; pass --force to overwrite)"
        elif res.status == "would_download":
            tag_str = "would download"
        else:
            sha_note = ", sha256 ok" if res.checksum_verified else ", unverified (--no-verify)"
            tag_str = f"downloaded ({format_size(res.size_bytes)}{sha_note})"
        print(f"  - {res.asset.key}: {tag_str} -> {res.target_dir}")
        print(f"    license: {res.asset.license_name} — {res.asset.license_note}")
    if total_bytes > 0:
        print(f"installed size (selected assets): {format_size(total_bytes)}")

    # Legacy Release checkpoints are only used when the default model is absent.
    legacy = [k for k in keys if k in ("s-nosynth", "m")]
    if legacy and not args.dry_run:
        hub_marker = dest / HUB_MODELS[DEFAULT_MODEL].marker
        if hub_marker.is_file():
            ckpt = dest / ASSETS[legacy[-1]].marker
            print(
                f"note: {DEFAULT_MODEL} is used by default when present; to use {legacy[-1]} set "
                f"DEEPCURSIVE_FORMULA_CHECKPOINT={ckpt}"
            )
    return 0
