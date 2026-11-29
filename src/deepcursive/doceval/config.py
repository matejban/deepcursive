"""Configuration loading (targets.yaml and eval/docs/local.yaml).

Uses PyYAML when installed, and falls back to a small, dependency-free parser
for the YAML subset used by ``eval/targets.yaml`` and ``eval/docs/local.yaml``
(mappings, lists, strings, numbers, booleans, nulls, and ``#`` comments).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..paths import REPO_ROOT, data_dir

DEFAULT_TARGETS_PATH = REPO_ROOT / "eval" / "targets.yaml"
DEFAULT_DOCS_DIR = REPO_ROOT / "eval" / "docs"
DEFAULT_DATA_MANIFEST = "eval-docs.yaml"


# --------------------------------------------------------------------------
# Minimal YAML loader (no external dependency required)
# --------------------------------------------------------------------------


def _strip_comment(line: str) -> str:
    """Remove trailing ``# ...`` comments outside single/double quotes."""
    in_single = False
    in_double = False
    escape = False
    for i, ch in enumerate(line):
        if escape:
            escape = False
            continue
        if in_double and ch == "\\":
            escape = True
            continue
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif ch == "#" and not in_single and not in_double:
            if i == 0 or line[i - 1].isspace():
                return line[:i]
    return line


def _parse_scalar(text: str) -> Any:
    s = text.strip()
    if s in ("", "null", "Null", "NULL", "~"):
        return None
    if s in ("true", "True", "TRUE"):
        return True
    if s in ("false", "False", "FALSE"):
        return False
    if s == "{}":
        return {}
    if s == "[]":
        return []
    if len(s) >= 2 and s[0] == '"' and s[-1] == '"':
        return json.loads(s)
    if len(s) >= 2 and s[0] == "'" and s[-1] == "'":
        return s[1:-1].replace("''", "'")
    if s.startswith("[") and s.endswith("]"):
        inner = s[1:-1].strip()
        if not inner:
            return []
        return [_parse_scalar(part) for part in inner.split(",")]
    if re.fullmatch(r"[+-]?\d+", s):
        return int(s)
    if re.fullmatch(r"[+-]?(?:\d+\.\d*|\.\d+)(?:[eE][+-]?\d+)?|[+-]?\d+[eE][+-]?\d+", s):
        return float(s)
    return s


def _split_key_value(text: str) -> tuple[str, str] | None:
    """Split ``key: value`` outside quotes; returns ``None`` if not a mapping entry."""
    in_single = False
    in_double = False
    escape = False
    for i, ch in enumerate(text):
        if escape:
            escape = False
            continue
        if in_double and ch == "\\":
            escape = True
            continue
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif ch == ":" and not in_single and not in_double:
            if i + 1 == len(text) or text[i + 1].isspace():
                key = text[:i].strip()
                if len(key) >= 2 and ((key[0] == '"' and key[-1] == '"') or (key[0] == "'" and key[-1] == "'")):
                    key = str(_parse_scalar(key))
                return key, text[i + 1 :].strip()
    return None


def parse_yaml_text(text: str) -> Any:
    """Parse the YAML subset used by config/manifest files."""
    lines: list[tuple[int, str]] = []
    for raw in text.splitlines():
        cleaned = _strip_comment(raw).rstrip()
        if not cleaned.strip():
            continue
        indent = len(cleaned) - len(cleaned.lstrip(" "))
        if "\t" in cleaned[:indent]:
            raise ValueError("tabs are not allowed for YAML indentation")
        lines.append((indent, cleaned[indent:]))
    if not lines:
        return {}

    def parse_block(idx: int, min_indent: int) -> tuple[Any, int]:
        indent, content = lines[idx]
        if content.startswith("- ") or content == "-":
            return parse_list(idx, indent)
        return parse_mapping(idx, indent)

    def parse_list(idx: int, list_indent: int) -> tuple[list[Any], int]:
        out: list[Any] = []
        n = len(lines)
        while idx < n:
            indent, content = lines[idx]
            if indent < list_indent:
                break
            if indent != list_indent or not (content.startswith("- ") or content == "-"):
                break
            rest = content[2:].strip() if content.startswith("- ") else ""
            idx += 1
            if not rest:
                if idx < n and lines[idx][0] > list_indent:
                    item, idx = parse_block(idx, lines[idx][0])
                else:
                    item = None
                out.append(item)
                continue
            kv = _split_key_value(rest)
            if kv is not None:
                key, val_s = kv
                item_dict: dict[str, Any] = {}
                item_indent = list_indent + 2
                if val_s:
                    item_dict[key] = _parse_scalar(val_s)
                elif idx < n and lines[idx][0] > item_indent:
                    item_dict[key], idx = parse_block(idx, lines[idx][0])
                else:
                    item_dict[key] = None
                if idx < n and lines[idx][0] > list_indent:
                    extra, idx = parse_mapping(idx, lines[idx][0])
                    item_dict.update(extra)
                out.append(item_dict)
            else:
                out.append(_parse_scalar(rest))
        return out, idx

    def parse_mapping(idx: int, map_indent: int) -> tuple[dict[str, Any], int]:
        out: dict[str, Any] = {}
        n = len(lines)
        while idx < n:
            indent, content = lines[idx]
            if indent < map_indent:
                break
            if indent != map_indent:
                raise ValueError(f"unexpected YAML indentation at: {content!r}")
            kv = _split_key_value(content)
            if kv is None:
                raise ValueError(f"expected 'key: value' mapping entry, got: {content!r}")
            key, val_s = kv
            idx += 1
            if val_s:
                out[key] = _parse_scalar(val_s)
            elif idx < n and lines[idx][0] > map_indent:
                out[key], idx = parse_block(idx, lines[idx][0])
            else:
                out[key] = None
        return out, idx

    result, end_idx = parse_block(0, lines[0][0])
    if end_idx != len(lines):
        raise ValueError(f"unexpected trailing YAML content at: {lines[end_idx][1]!r}")
    return result


def load_yaml(path: str | Path) -> Any:
    """Load a YAML file using PyYAML if available, else :func:`parse_yaml_text`."""
    text = Path(path).read_text(encoding="utf-8")
    try:
        import yaml  # type: ignore[import-not-found]
    except ImportError:
        return parse_yaml_text(text)
    data = yaml.safe_load(text)
    return {} if data is None else data


# --------------------------------------------------------------------------
# Typed target thresholds and local manifest
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class EvalTargets:
    """Hard and soft thresholds loaded from ``eval/targets.yaml``."""

    seeds: tuple[int, ...] = (0, 1)
    # Group 1 (hard)
    max_lost: int = 0
    max_unknown: int = 0
    max_raw: int = 0
    max_scaled: int = 0
    max_table_cells_diff: int = 0
    # Group 4 (hard + soft/informative)
    max_page_edge_violations: int = 0
    min_page_edge_pt: float = 6.0
    max_out_of_nominal_margin_ink_share: float = 0.02
    max_out_of_nominal_margin_max_pt: float | None = None
    max_ink_overlaps: int = 0
    min_ink_distance_pt: float = 0.5
    max_block_overlaps: int | None = None
    min_overlap_pt: float = 1.0
    min_baseline_within_limit_share: float = 0.99
    max_baseline_deviation_ratio: float = 0.15
    # Group 5 (soft, used with --reference-stats)
    max_appearance_distance_ranges: float = 2.0
    # Group 6 (hard + soft)
    require_byte_identical: bool = True
    max_seconds_per_page: float = 2.0
    # Phase 2/3 unmeasured group notes
    unmeasured_groups: dict[str, dict[str, Any]] = field(default_factory=dict)
    # Group 2 (formula readability on the page): judge, min_tokens, max_regression,
    # target_cer, baseline_config and per-document/per-seed baselines.
    formula_readability: dict[str, Any] = field(default_factory=dict)
    # Group 3 (text readability per line): reader, status ("info" | "hard"),
    # calibration numbers, max_regression and baselines per text engine.
    text_readability: dict[str, Any] = field(default_factory=dict)
    # Group 5 reference (pages of the owner's notes): page numbers and
    # median/range/min/max per appearance statistic; used when no
    # --reference-stats file is given.
    appearance_reference: dict[str, Any] | None = None


def _section(mapping: dict[str, Any], key: str) -> dict[str, Any]:
    val = mapping.get(key)
    return val if isinstance(val, dict) else {}


def load_targets(path: str | Path | None = None) -> EvalTargets:
    """Load :class:`EvalTargets` from a YAML file."""
    target_path = Path(path) if path is not None else DEFAULT_TARGETS_PATH
    data = load_yaml(target_path)
    if not isinstance(data, dict):
        raise ValueError(f"targets file must contain a YAML mapping: {target_path}")
    hard = _section(data, "hard")
    soft = _section(data, "soft")
    raw_seeds = data.get("seeds", [0, 1])
    if not isinstance(raw_seeds, list) or not raw_seeds:
        raise ValueError("targets 'seeds' must be a non-empty list of integers")
    seeds = tuple(int(s) for s in raw_seeds)

    def h(name: str) -> dict[str, Any]:
        return _section(hard, name)

    def s(name: str) -> dict[str, Any]:
        return _section(soft, name)

    unmeasured = _section(data, "unmeasured_groups")
    edge_cfg = h("layout.page_edge_violations")
    nom_max_cfg = s("layout.out_of_nominal_margin_max_pt")
    raw_nom_max = nom_max_cfg.get("max", None)
    max_nom_max_pt = None if raw_nom_max is None else float(raw_nom_max)
    block_ov_cfg = s("layout.block_overlaps") or h("layout.block_overlaps")
    raw_max_block_ov = block_ov_cfg.get("max", None)
    max_block_ov = None if raw_max_block_ov is None else int(raw_max_block_ov)
    return EvalTargets(
        seeds=seeds,
        max_lost=int(h("content.lost").get("max", 0)),
        max_unknown=int(h("content.unknown").get("max", 0)),
        max_raw=int(h("content.raw").get("max", 0)),
        max_scaled=int(h("content.scaled").get("max", 0)),
        max_table_cells_diff=int(h("content.table_cells_diff").get("max", 0)),
        max_page_edge_violations=int(edge_cfg.get("max", 0)),
        min_page_edge_pt=float(edge_cfg.get("min_page_edge_pt", 6.0)),
        max_out_of_nominal_margin_ink_share=float(
            s("layout.out_of_nominal_margin_ink_share").get("max", 0.02)
        ),
        max_out_of_nominal_margin_max_pt=max_nom_max_pt,
        max_ink_overlaps=int(h("layout.ink_overlaps").get("max", 0)),
        min_ink_distance_pt=float(h("layout.ink_overlaps").get("min_distance_pt", 0.5)),
        max_block_overlaps=max_block_ov,
        min_overlap_pt=float(block_ov_cfg.get("min_overlap_pt", 1.0)),
        min_baseline_within_limit_share=float(s("layout.baseline_within_limit_share").get("min", 0.99)),
        max_baseline_deviation_ratio=float(
            s("layout.baseline_within_limit_share").get("max_deviation_ratio", 0.15)
        ),
        max_appearance_distance_ranges=float(s("appearance.max_distance_ranges").get("max", 2.0)),
        require_byte_identical=bool(h("reproducibility.byte_identical").get("equals", True)),
        max_seconds_per_page=float(s("speed.seconds_per_page").get("max", 2.0)),
        unmeasured_groups={k: dict(v) for k, v in unmeasured.items() if isinstance(v, dict)},
        formula_readability=_section(data, "formula_readability"),
        text_readability=_section(data, "text_readability"),
        appearance_reference=_section(data, "appearance_reference") or None,
    )


def readability_baseline(
    cfg: dict[str, Any],
    doc_name: str,
    seed: int,
    *,
    config_key: str | None = None,
) -> float | None:
    """Baseline value for ``doc_name`` and ``seed`` from a Group 2/3 config section.

    Keyed by document *name* only (no content recognition): a renamed copy has
    no baseline and therefore no hard threshold.

    ``cfg["baselines"]`` maps document name -> seed -> value; when
    ``config_key`` is given the baselines are nested one level deeper under
    it (e.g. the text engine). Seed keys may be ints (PyYAML) or strings
    (built-in parser).
    """
    base = cfg.get("baselines")
    if not isinstance(base, dict):
        return None
    if config_key is not None:
        base = base.get(config_key)
        if not isinstance(base, dict):
            return None
    per_doc = base.get(doc_name)
    if not isinstance(per_doc, dict):
        return None
    val = per_doc.get(seed, per_doc.get(str(seed)))
    return None if val is None else float(val)


@dataclass(frozen=True)
class LocalDocEntry:
    """One document entry from a YAML manifest (e.g. ``public.yaml``, ``local.yaml``, or ``$DEEPCURSIVE_DATA/eval-docs.yaml``)."""

    rel_path: str
    name: str
    description: str = ""


@dataclass(frozen=True)
class DocManifest:
    """Parsed document manifest with resolution base (``repo`` or ``data``)."""

    base: str  # "repo" | "data"
    documents: tuple[LocalDocEntry, ...]
    data_manifest: str | None = None


def _parse_manifest_entries(raw: Any, path: str | Path) -> list[LocalDocEntry]:
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise ValueError(f"'documents' in {path} must be a list")
    entries: list[LocalDocEntry] = []
    for item in raw:
        if isinstance(item, str):
            rel = item.strip()
            if rel:
                entries.append(LocalDocEntry(rel_path=rel, name=Path(rel).stem))
        elif isinstance(item, dict):
            rel = str(item.get("path", "")).strip()
            if not rel:
                raise ValueError(f"missing 'path' in manifest entry: {item!r}")
            name = str(item.get("name") or Path(rel).stem)
            desc = str(item.get("description") or "")
            entries.append(LocalDocEntry(rel_path=rel, name=name, description=desc))
        else:
            raise ValueError(f"invalid entry in manifest {path}: {item!r}")
    return entries


def load_doc_manifest(path: str | Path) -> DocManifest:
    """Read a public or local document manifest YAML file."""
    data = load_yaml(path)
    if not isinstance(data, dict):
        raise ValueError(f"document manifest must contain a YAML mapping: {path}")
    base = str(data.get("base") or "data").strip().lower()
    if base not in ("data", "repo"):
        raise ValueError(f"invalid 'base' in manifest {path}: {base!r} (expected 'data' or 'repo')")
    raw_dm = data.get("data_manifest")
    dm = str(raw_dm).strip() if raw_dm is not None and str(raw_dm).strip() else None
    entries = _parse_manifest_entries(data.get("documents", []), path)
    return DocManifest(base=base, documents=tuple(entries), data_manifest=dm)


def load_local_manifest(
    path: str | Path,
    *,
    data_root: Path | None = None,
) -> list[LocalDocEntry]:
    """Read local document entries from a YAML manifest, including any referenced ``data_manifest`` under ``$DEEPCURSIVE_DATA`` if present."""
    manifest_path = Path(path)
    manifest = load_doc_manifest(manifest_path)
    entries = list(manifest.documents)
    if manifest.data_manifest:
        root = data_root if data_root is not None else data_dir()
        dm_path = root / manifest.data_manifest
        if dm_path.is_file() and dm_path.resolve() != manifest_path.resolve():
            dm = load_doc_manifest(dm_path)
            entries.extend(dm.documents)
    return entries


def resolve_reference_source(
    targets: EvalTargets,
    *,
    data_root: Path | None = None,
    manifest_path: str | Path | None = None,
) -> Path | None:
    """Locate the local file behind ``appearance_reference.source`` (a neutral name).

    The name is looked up in the untracked ``$DEEPCURSIVE_DATA/eval-docs.yaml``
    mapping (the same one used for personal documents); paths there are relative
    to the data directory. Returns ``None`` if there is no reference, no mapping,
    no matching entry, or the file is missing.
    """
    ref = targets.appearance_reference
    name = str(ref.get("source", "")).strip() if ref else ""
    if not name:
        return None
    root = data_root if data_root is not None else data_dir()
    mpath = Path(manifest_path) if manifest_path is not None else root / DEFAULT_DATA_MANIFEST
    if not mpath.is_file():
        return None
    for entry in load_doc_manifest(mpath).documents:
        if entry.name == name:
            full = root / entry.rel_path
            return full if full.is_file() else None
    return None
