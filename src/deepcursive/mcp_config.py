"""Generate and optionally merge MCP client configuration for DeepCursive.

Subcommand:
    deepcursive mcp-config --client {claude-code,claude-desktop} [--write]

Without ``--write``, nothing on disk is modified: the command prints a
ready-to-use configuration snippet (and ``claude mcp add`` command for Claude
Code) with absolute paths for this repository clone and ``DEEPCURSIVE_DATA``.

With ``--write``, the entry is merged into the target JSON file while keeping
all existing keys and other MCP servers intact; if the file already exists, a
timestamped backup is created first.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from datetime import datetime
import json
import os
from pathlib import Path
import shlex
import shutil
import sys
import tempfile
from typing import Any

from .paths import REPO_ROOT, data_dir

CLIENTS: tuple[str, ...] = ("claude-code", "claude-desktop")
DEFAULT_SERVER_NAME = "deepcursive"

CLAUDE_DESKTOP_PATHS: dict[str, str] = {
    "macOS": "~/Library/Application Support/Claude/claude_desktop_config.json",
    "Windows": r"%APPDATA%\Claude\claude_desktop_config.json",
    "Linux": "~/.config/Claude/claude_desktop_config.json",
}


class McpConfigError(RuntimeError):
    """Raised when an existing MCP config file cannot be safely read or merged."""


def _is_windows_platform(platform: str | None = None) -> bool:
    plat = (platform or sys.platform).lower()
    return plat.startswith("win")


def detect_deepcursive_command(
    *,
    repo_root: Path | None = None,
    platform: str | None = None,
) -> tuple[str, list[str], bool]:
    """Return ``(command, prefix_args, found_in_venv)`` for invoking DeepCursive.

    Prefers the repository's own ``.venv`` console script so the configured
    client always launches this clone's environment. Falls back to the current
    Python interpreter with ``-m deepcursive.cli`` when ``.venv`` is not found.
    """
    root = (repo_root or REPO_ROOT).resolve()
    is_win = _is_windows_platform(platform)
    venv_bin = (
        root / ".venv" / "Scripts" / "deepcursive.exe"
        if is_win
        else root / ".venv" / "bin" / "deepcursive"
    )
    if venv_bin.is_file():
        return str(venv_bin), [], True

    exe_dir = Path(sys.executable).resolve().parent
    sibling_bin = exe_dir / ("deepcursive.exe" if is_win else "deepcursive")
    if sibling_bin.is_file():
        return str(sibling_bin), [], False

    return str(Path(sys.executable).resolve()), ["-m", "deepcursive.cli"], False


def default_config_path(
    client: str,
    *,
    repo_root: Path | None = None,
    platform: str | None = None,
    home: Path | None = None,
    env: dict[str, str] | None = None,
) -> Path:
    """Return the default configuration file path for ``client`` on ``platform``."""
    if client not in CLIENTS:
        raise ValueError(f"unknown client {client!r}; expected one of {list(CLIENTS)}")
    root = (repo_root or REPO_ROOT).resolve()
    if client == "claude-code":
        return root / ".mcp.json"

    plat = (platform or sys.platform).lower()
    user_home = (home or Path.home()).expanduser()
    env_map = os.environ if env is None else env

    if plat == "darwin":
        return user_home / "Library" / "Application Support" / "Claude" / "claude_desktop_config.json"
    if plat.startswith("win"):
        appdata = env_map.get("APPDATA", "").strip()
        if appdata:
            return Path(appdata) / "Claude" / "claude_desktop_config.json"
        return user_home / "AppData" / "Roaming" / "Claude" / "claude_desktop_config.json"
    xdg = env_map.get("XDG_CONFIG_HOME", "").strip()
    if xdg:
        return Path(xdg).expanduser() / "Claude" / "claude_desktop_config.json"
    return user_home / ".config" / "Claude" / "claude_desktop_config.json"


def build_server_entry(
    *,
    repo_root: Path | None = None,
    data_path: str | Path | None = None,
    output_dir: str | Path | None = None,
    allowed_dirs: Sequence[str | Path] | None = None,
    platform: str | None = None,
) -> tuple[dict[str, Any], bool]:
    """Build the ``mcpServers.<name>`` dictionary and report whether ``.venv`` was found."""
    root = (repo_root or REPO_ROOT).resolve()
    resolved_data = (
        Path(data_path).expanduser().resolve() if data_path is not None else data_dir().resolve()
    )
    resolved_out = (
        Path(output_dir).expanduser().resolve()
        if output_dir is not None
        else (root / "outputs" / "mcp").resolve()
    )
    command, prefix_args, in_venv = detect_deepcursive_command(repo_root=root, platform=platform)
    args = [*prefix_args, "mcp", "--output-dir", str(resolved_out)]
    if allowed_dirs:
        for extra in allowed_dirs:
            args.extend(["--allow-dir", str(Path(extra).expanduser().resolve())])
    entry: dict[str, Any] = {
        "command": command,
        "args": args,
        "env": {
            "DEEPCURSIVE_DATA": str(resolved_data),
        },
    }
    return entry, in_venv


def format_claude_code_add_command(
    entry: dict[str, Any],
    *,
    server_name: str = DEFAULT_SERVER_NAME,
) -> str:
    """Format a copy-pasteable ``claude mcp add`` command for Claude Code."""
    parts = ["claude", "mcp", "add", server_name]
    env_map = entry.get("env") or {}
    for key in sorted(env_map):
        parts.extend(["-e", f"{key}={env_map[key]}"])
    parts.append("--")
    parts.append(str(entry["command"]))
    parts.extend(str(a) for a in entry.get("args", ()))
    return " ".join(shlex.quote(p) for p in parts)


def _unique_backup_path(config_path: Path) -> Path:
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    base = config_path.with_name(f"{config_path.name}.bak.{stamp}")
    if not base.exists():
        return base
    counter = 1
    while True:
        cand = config_path.with_name(f"{config_path.name}.bak.{stamp}.{counter}")
        if not cand.exists():
            return cand
        counter += 1


def write_merged_config(
    config_path: str | Path,
    entry: dict[str, Any],
    *,
    server_name: str = DEFAULT_SERVER_NAME,
) -> tuple[Path, Path | None]:
    """Merge ``entry`` into ``config_path`` under ``mcpServers[server_name]``.

    Preserves all unrelated top-level keys and other MCP server definitions.
    When ``config_path`` already exists, creates a timestamped backup before
    replacing the file atomically. Returns ``(written_path, backup_path)``.
    """
    target = Path(config_path).expanduser()
    backup_path: Path | None = None
    payload: dict[str, Any]

    if target.exists():
        if target.is_dir():
            raise McpConfigError(f"config path is a directory, not a file: {target}")
        raw_text = target.read_text(encoding="utf-8")
        if not raw_text.strip():
            payload = {}
        else:
            try:
                loaded = json.loads(raw_text)
            except json.JSONDecodeError as exc:
                raise McpConfigError(
                    f"existing config file {target} is not valid JSON ({exc}); refusing to overwrite"
                ) from exc
            if not isinstance(loaded, dict):
                raise McpConfigError(
                    f"existing config file {target} must contain a JSON object at top level; refusing to overwrite"
                )
            payload = dict(loaded)
        existing_servers = payload.get("mcpServers")
        if existing_servers is None:
            servers: dict[str, Any] = {}
        elif isinstance(existing_servers, dict):
            servers = dict(existing_servers)
        else:
            raise McpConfigError(
                f"'mcpServers' in {target} is not a JSON object; refusing to overwrite"
            )
        backup_path = _unique_backup_path(target)
        shutil.copy2(target, backup_path)
    else:
        payload = {}
        servers = {}

    servers[server_name] = entry
    payload["mcpServers"] = servers

    # A symlinked config stays a symlink: write through to the file it points to.
    write_target = Path(os.path.realpath(target)) if target.is_symlink() else target
    write_target.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{write_target.name}.",
        suffix=".tmp",
        dir=str(write_target.parent),
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(serialized)
        os.replace(tmp_path, write_target)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return target, backup_path


def render_config_output(
    client: str,
    entry: dict[str, Any],
    *,
    config_path: Path,
    server_name: str = DEFAULT_SERVER_NAME,
    written: bool = False,
    backup_path: Path | None = None,
) -> str:
    """Format the user-facing output of ``deepcursive mcp-config``."""
    snippet = json.dumps({"mcpServers": {server_name: entry}}, indent=2, ensure_ascii=False)
    lines: list[str] = []

    if client == "claude-code":
        add_cmd = format_claude_code_add_command(entry, server_name=server_name)
        lines.append("Claude Code MCP configuration")
        lines.append("")
        lines.append("Option 1 — CLI command:")
        lines.append(f"  {add_cmd}")
        lines.append("")
        lines.append(f"Option 2 — project .mcp.json ({config_path}):")
        lines.append(snippet)
        lines.append("")
        if written:
            lines.append(f"Written to: {config_path}")
            if backup_path is not None:
                lines.append(f"Backup saved to: {backup_path}")
        else:
            lines.append("No files were modified. Pass --write to merge into the file above.")
        return "\n".join(lines)

    lines.append("Claude Desktop MCP configuration")
    lines.append("")
    lines.append("Config file locations:")
    for os_label, os_path in CLAUDE_DESKTOP_PATHS.items():
        lines.append(f"  {os_label:<8} {os_path}")
    lines.append(f"  Detected {config_path}")
    lines.append("")
    lines.append("JSON snippet (merge under \"mcpServers\"):")
    lines.append(snippet)
    lines.append("")
    if written:
        lines.append(f"Written to: {config_path}")
        if backup_path is not None:
            lines.append(f"Backup saved to: {backup_path}")
        lines.append("Restart Claude Desktop for the new MCP server to appear.")
    else:
        lines.append("No files were modified. Pass --write to merge into the detected file above.")
    return "\n".join(lines)


def add_cli_command(sub: Any) -> None:
    """Register the ``deepcursive mcp-config`` subcommand."""
    p = sub.add_parser(
        "mcp-config",
        help="print or write MCP client configuration (Claude Code or Claude Desktop)",
    )
    p.add_argument(
        "--client",
        choices=CLIENTS,
        required=True,
        help="target MCP client ('claude-code' or 'claude-desktop')",
    )
    p.add_argument(
        "--write",
        action="store_true",
        help="merge the DeepCursive entry into the client config file (creates a backup first)",
    )
    p.add_argument(
        "--config-path",
        type=Path,
        default=None,
        help="override target JSON config path (default: client's standard location)",
    )
    p.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="directory where MCP 'napisi' writes outputs (default: <repo>/outputs/mcp)",
    )
    p.add_argument(
        "--allow-dir",
        action="append",
        type=Path,
        default=None,
        dest="allowed_dirs",
        help="additional directory allowed for reading input files (repeatable)",
    )
    p.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="override DEEPCURSIVE_DATA path in the generated config",
    )
    p.add_argument(
        "--server-name",
        default=DEFAULT_SERVER_NAME,
        help=f"MCP server key under mcpServers (default: {DEFAULT_SERVER_NAME})",
    )


def run_cli_mcp_config(args: argparse.Namespace) -> int:
    """Entry point for ``deepcursive mcp-config``."""
    try:
        entry, in_venv = build_server_entry(
            data_path=getattr(args, "data_dir", None),
            output_dir=getattr(args, "output_dir", None),
            allowed_dirs=getattr(args, "allowed_dirs", None),
        )
        cfg_path = (
            Path(args.config_path).expanduser().resolve()
            if getattr(args, "config_path", None) is not None
            else default_config_path(args.client)
        )
        server_name = str(getattr(args, "server_name", DEFAULT_SERVER_NAME) or DEFAULT_SERVER_NAME).strip()
        if not server_name:
            raise ValueError("--server-name must not be empty")
        backup_path: Path | None = None
        written = False
        if getattr(args, "write", False):
            cfg_path, backup_path = write_merged_config(cfg_path, entry, server_name=server_name)
            written = True
    except (McpConfigError, ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    if not in_venv:
        print(
            "note: .venv/bin/deepcursive was not found in this clone; using current Python interpreter "
            "(run './scripts/setup.sh --with-mcp' first for a self-contained .venv).",
            file=sys.stderr,
        )
    print(
        render_config_output(
            args.client,
            entry,
            config_path=cfg_path,
            server_name=server_name,
            written=written,
            backup_path=backup_path,
        )
    )
    return 0


__all__ = [
    "CLIENTS",
    "CLAUDE_DESKTOP_PATHS",
    "DEFAULT_SERVER_NAME",
    "McpConfigError",
    "add_cli_command",
    "build_server_entry",
    "default_config_path",
    "detect_deepcursive_command",
    "format_claude_code_add_command",
    "render_config_output",
    "run_cli_mcp_config",
    "write_merged_config",
]
