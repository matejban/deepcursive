#!/usr/bin/env bash
# Package model weights and the generic symbol bank from the local data/ directory into outputs/release/ for a
# private GitHub Release.
#
# Never publishes anything and never modifies data/.
# Outputs land in outputs/release/ (gitignored).

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

DATA_DIR="${DEEPCURSIVE_DATA:-$REPO_ROOT/data}"
OUT_DIR="$REPO_ROOT/outputs/release"
RELEASE_TAG="${DEEPCURSIVE_RELEASE_TAG:-mcp-beta}"
RELEASE_REPO="${DEEPCURSIVE_RELEASE_REPO:-matejban/deepcursive}"
INCLUDE_M=1
INCLUDE_SYMBOLS=1
DRY_RUN=0

usage() {
  cat <<'EOF'
Usage: scripts/make_release_assets.sh [OPTIONS]

Build release archives in outputs/release/ from local data/ without modifying
data/ and without publishing anything.

Options:
  --data-dir DIR    Source data directory (default: $DEEPCURSIVE_DATA or <repo>/data)
  --out-dir DIR     Output directory (default: <repo>/outputs/release)
  --tag TAG         Release tag used in the printed 'gh release create' command
                    (default: mcp-beta)
  --repo OWNER/REPO Repository for the printed 'gh' command
                    (default: matejban/deepcursive)
  --no-m            Skip formula model M (runs/full-v2-m)
  --no-symbols      Skip pre-built generic symbol bank (styles/generic)
  --dry-run         Show what would be packaged without writing archives
  -h, --help        Show this help and exit

Archives produced (when source files are present):
  deepcursive-formula-s-nosynth.tar.gz   Model S (human-only, CC BY-NC-SA 4.0)
  deepcursive-formula-m.tar.gz           Model M (optional, CC BY-NC-SA 4.0)
  deepcursive-generic-symbols.tar.gz     Generic symbol bank (CC BY-NC-SA 4.0)
  SHA256SUMS.txt                         SHA-256 checksums for all archives
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --data-dir)
      [[ $# -ge 2 ]] || { echo "error: --data-dir requires a value" >&2; exit 2; }
      DATA_DIR="$2"
      shift 2
      ;;
    --out-dir)
      [[ $# -ge 2 ]] || { echo "error: --out-dir requires a value" >&2; exit 2; }
      OUT_DIR="$2"
      shift 2
      ;;
    --tag)
      [[ $# -ge 2 ]] || { echo "error: --tag requires a value" >&2; exit 2; }
      RELEASE_TAG="$2"
      shift 2
      ;;
    --repo)
      [[ $# -ge 2 ]] || { echo "error: --repo requires a value" >&2; exit 2; }
      RELEASE_REPO="$2"
      shift 2
      ;;
    --no-m)
      INCLUDE_M=0
      shift
      ;;
    --no-symbols)
      INCLUDE_SYMBOLS=0
      shift
      ;;
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "error: unknown option '$1' (see --help)" >&2
      exit 2
      ;;
  esac
done

# Resolve Python interpreter. If PYTHON is explicitly set in the environment
# (even to empty or an invalid path), do not silently fall back.
if [[ "${PYTHON+set}" == "set" ]]; then
  PYTHON_BIN="$PYTHON"
elif [[ -x "$REPO_ROOT/.venv/bin/python" ]]; then
  PYTHON_BIN="$REPO_ROOT/.venv/bin/python"
elif command -v python3 >/dev/null 2>&1; then
  PYTHON_BIN="$(command -v python3)"
else
  PYTHON_BIN=""
fi

require_python() {
  if [[ -z "$PYTHON_BIN" ]]; then
    echo "error: Python is required to sanitize release metadata (no python3/.venv found; refusing to package unsanitized metadata). Set PYTHON=/path/to/python3 or create .venv." >&2
    exit 1
  fi
  if ! "$PYTHON_BIN" -c 'import sys' >/dev/null 2>&1; then
    echo "error: configured Python is not runnable: '$PYTHON_BIN' (refusing to package unsanitized metadata)." >&2
    exit 1
  fi
}

sha256_file() {
  local target="$1"
  if command -v shasum >/dev/null 2>&1; then
    shasum -a 256 "$target" | awk '{print $1}'
  elif command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$target" | awk '{print $1}'
  else
    "$PYTHON_BIN" -c 'import hashlib, pathlib, sys; print(hashlib.sha256(pathlib.Path(sys.argv[1]).read_bytes()).hexdigest())' "$target"
  fi
}

write_mathwriting_license() {
  local dest="$1"
  local artifact_desc="$2"
  cat >"$dest" <<EOF
License Notice — DeepCursive Release Asset
==========================================

Artifact: ${artifact_desc}

This archive contains data or model weights derived from Google's MathWriting
dataset (https://github.com/google-research/google-research/tree/master/mathwriting).

License: Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International
         (CC BY-NC-SA 4.0)
         https://creativecommons.org/licenses/by-nc-sa/4.0/

Terms summary:
- Attribution: Derived from Google MathWriting (Gervais et al., 2024).
- NonCommercial: You may NOT use these weights or symbol packs for commercial purposes.
- ShareAlike: Derivative works must be distributed under CC BY-NC-SA 4.0.

Notes:
- DeepCursive source code is separately licensed under the MIT License.
- Scrawler-open weights are NOT included in DeepCursive releases; they are
  downloaded directly from upstream (Levos06/Scrawler-open) and carry their
  own non-commercial research restrictions (BRUSH dataset).
EOF
}

STAGING=""
cleanup() {
  if [[ -n "$STAGING" && -d "$STAGING" ]]; then
    rm -rf "$STAGING"
  fi
}
trap cleanup EXIT

create_tarball() {
  local src_stage="$1"
  local rel_dir="$2"
  local out_file="$3"
  COPYFILE_DISABLE=1 tar -C "$src_stage" -czf "$out_file" "$rel_dir"
}

verify_no_local_paths() {
  local stage_dir="$1"
  "$PYTHON_BIN" - "$stage_dir" <<'PY'
import pathlib, sys, zipfile

root = pathlib.Path(sys.argv[1])
leaks = []
for p in sorted(root.rglob("*")):
    if not p.is_file():
        continue
    rel = p.relative_to(root)
    if p.suffix in {".json", ".jsonl", ".txt", ".md", ".yaml", ".yml"}:
        text = p.read_text(encoding="utf-8", errors="replace")
        if "/Users/" in text:
            leaks.append(str(rel))
    elif p.suffix == ".npz":
        if zipfile.is_zipfile(p):
            with zipfile.ZipFile(p, "r") as zf:
                for name in zf.namelist():
                    raw = zf.read(name)
                    if b"/Users/" in raw or "/Users/".encode("utf-32le") in raw or "/Users/".encode("utf-32be") in raw:
                        leaks.append(f"{rel}:{name}")
        elif b"/Users/" in p.read_bytes():
            leaks.append(str(rel))

if leaks:
    print(f"error: local filesystem path '/Users/' leaked into staged release files: {leaks}", file=sys.stderr)
    sys.exit(1)
PY
}

echo "Source data directory: $DATA_DIR"
echo "Output directory:      $OUT_DIR"

if [[ "$DRY_RUN" -eq 1 ]]; then
  echo "[dry-run] Checking available source files..."
fi

if [[ ! -d "$DATA_DIR" ]]; then
  echo "error: data directory does not exist: $DATA_DIR" >&2
  exit 1
fi

if [[ "$DRY_RUN" -eq 0 ]]; then
  require_python
fi

BUILT_ARCHIVES=()

if [[ "$DRY_RUN" -eq 0 ]]; then
  mkdir -p "$OUT_DIR"
  STAGING="$(mktemp -d "${TMPDIR:-/tmp}/deepcursive-release.XXXXXX")"
fi

# 1. Formula model S without synthetic data (required core model asset)
S_DIR="$DATA_DIR/runs/abl-s-nosynth"
if [[ -f "$S_DIR/last.pt" && -f "$S_DIR/config.json" ]]; then
  ARCHIVE="$OUT_DIR/deepcursive-formula-s-nosynth.tar.gz"
  if [[ "$DRY_RUN" -eq 1 ]]; then
    echo "  [would build] $ARCHIVE (from $S_DIR)"
  else
    STAGE_S="$STAGING/s-nosynth"
    mkdir -p "$STAGE_S/runs/abl-s-nosynth"
    cp "$S_DIR/last.pt" "$S_DIR/config.json" "$STAGE_S/runs/abl-s-nosynth/"
    write_mathwriting_license "$STAGE_S/runs/abl-s-nosynth/LICENSE.txt" \
      "Formula model checkpoint S (abl-s-nosynth, human-only MathWriting training)"
    verify_no_local_paths "$STAGE_S"
    create_tarball "$STAGE_S" "runs/abl-s-nosynth" "$ARCHIVE"
  fi
  BUILT_ARCHIVES+=("$ARCHIVE")
else
  echo "error: required checkpoint missing: $S_DIR/{last.pt,config.json}" >&2
  exit 1
fi

# 2. Formula model M (optional)
if [[ "$INCLUDE_M" -eq 1 ]]; then
  M_DIR="$DATA_DIR/runs/full-v2-m"
  if [[ -f "$M_DIR/last.pt" && -f "$M_DIR/config.json" ]]; then
    ARCHIVE="$OUT_DIR/deepcursive-formula-m.tar.gz"
    if [[ "$DRY_RUN" -eq 1 ]]; then
      echo "  [would build] $ARCHIVE (from $M_DIR)"
    else
      STAGE_M="$STAGING/m"
      mkdir -p "$STAGE_M/runs/full-v2-m"
      cp "$M_DIR/last.pt" "$M_DIR/config.json" "$STAGE_M/runs/full-v2-m/"
      write_mathwriting_license "$STAGE_M/runs/full-v2-m/LICENSE.txt" \
        "Formula model checkpoint M (full-v2-m, 60k steps)"
      verify_no_local_paths "$STAGE_M"
      create_tarball "$STAGE_M" "runs/full-v2-m" "$ARCHIVE"
    fi
    BUILT_ARCHIVES+=("$ARCHIVE")
  else
    echo "note: skipping model M ($M_DIR/{last.pt,config.json} not found)"
  fi
fi

# 3. Pre-built generic symbol bank (optional, strongly recommended for fast setup)
if [[ "$INCLUDE_SYMBOLS" -eq 1 ]]; then
  GEN_DIR="$DATA_DIR/styles/generic"
  if [[ -f "$GEN_DIR/bank.npz" ]]; then
    ARCHIVE="$OUT_DIR/deepcursive-generic-symbols.tar.gz"
    if [[ "$DRY_RUN" -eq 1 ]]; then
      echo "  [would build] $ARCHIVE (from $GEN_DIR)"
    else
      STAGE_G="$STAGING/generic"
      mkdir -p "$STAGE_G/styles/generic"
      cp "$GEN_DIR/bank.npz" "$STAGE_G/styles/generic/"
      if [[ -f "$GEN_DIR/meta.json" ]]; then
        # Always sanitize owner's local filesystem path from meta.json (requires Python).
        "$PYTHON_BIN" - "$GEN_DIR/meta.json" "$STAGE_G/styles/generic/meta.json" <<'PY'
import json, pathlib, re, sys

def strip_abs_paths(obj):
    if isinstance(obj, dict):
        return {k: strip_abs_paths(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [strip_abs_paths(v) for v in obj]
    if isinstance(obj, str) and "/Users/" in obj:
        return pathlib.PurePosixPath(obj).name
    return obj

src, dst = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
data = strip_abs_paths(json.loads(src.read_text(encoding="utf-8")))
data["source"] = "mathwriting-2024/symbols"
data["license"] = "CC BY-NC-SA 4.0 (derived from Google MathWriting); non-commercial use only"
dst.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
PY
      fi
      write_mathwriting_license "$STAGE_G/styles/generic/LICENSE.txt" \
        "Generic handwritten symbol bank (normalized MathWriting isolated symbols)"
      verify_no_local_paths "$STAGE_G"
      create_tarball "$STAGE_G" "styles/generic" "$ARCHIVE"
    fi
    BUILT_ARCHIVES+=("$ARCHIVE")
  else
    echo "note: skipping generic symbols ($GEN_DIR/bank.npz not found)"
  fi
fi

SUMS_FILE="$OUT_DIR/SHA256SUMS.txt"
if [[ "$DRY_RUN" -eq 1 ]]; then
  echo "  [would write] $SUMS_FILE"
  echo "[dry-run] No files written."
  exit 0
fi

: >"$SUMS_FILE"
echo ""
echo "Built release assets in $OUT_DIR:"
for archive in "${BUILT_ARCHIVES[@]}"; do
  digest="$(sha256_file "$archive")"
  base="$(basename "$archive")"
  size_h="$(du -h "$archive" | awk '{print $1}')"
  bytes="$(wc -c <"$archive" | tr -d ' ')"
  printf '%s  %s\n' "$digest" "$base" >>"$SUMS_FILE"
  printf '  %-40s %8s (%s bytes)\n' "$base" "$size_h" "$bytes"
done
printf '  %-40s %8s\n' "SHA256SUMS.txt" "$(du -h "$SUMS_FILE" | awk '{print $1}')"

echo ""
echo "Nothing was published. To create the private prerelease manually, verify"
echo "the repo is still PRIVATE (gh repo view $RELEASE_REPO --json visibility) and run:"
echo ""
printf 'gh release create %s \\\n' "$RELEASE_TAG"
printf '  --repo %s \\\n' "$RELEASE_REPO"
printf '  --prerelease \\\n'
printf '  --title "%s" \\\n' "$RELEASE_TAG"
printf '  --notes "Pre-release assets for DeepCursive (%s). Formula models and generic symbols are derived from Google MathWriting (CC BY-NC-SA 4.0, non-commercial only). Scrawler-open is NOT redistributed here and is downloaded from upstream by scripts/setup.sh --with-scrawler." \\\n' "$RELEASE_TAG"
for archive in "${BUILT_ARCHIVES[@]}"; do
  rel="${archive#"$REPO_ROOT/"}"
  printf '  %s \\\n' "$rel"
done
printf '  %s\n' "${SUMS_FILE#"$REPO_ROOT/"}"
