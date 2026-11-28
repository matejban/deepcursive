#!/usr/bin/env bash
# Idempotent setup script for DeepCursive (macOS and Linux, no sudo).
#
# Creates .venv, installs deepcursive in editable mode, and prepares data:
#   - basic (default): generic handwritten symbol bank (~1.1 MB) + owner style
#     pack 'zebornito' (~0.5 MB) from Hugging Face (mbanban/deepcursive-assets) or
#     $DEEPCURSIVE_RELEASE_URL (disable 'zebornito' with --no-zebornito;
#     build generic symbols from public MathWriting ~2.9 GB only with explicit
#     --from-mathwriting or interactive confirmation)
#   - --with-model:    formula model weights + isolated .venv-eval judge env
#   - --with-scrawler: Levos06/Scrawler-open clone + bilingual weights + optional MathJax npm ci
#   - --with-mcp:      optional local MCP server ('mcp' extra) in the same .venv
#
# Never uses sudo and never deletes existing files in data/.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

DATA_DIR="${DEEPCURSIVE_DATA:-$REPO_ROOT/data}"
PYTHON_OVERRIDE="${PYTHON:-}"
EVAL_PYTHON_OVERRIDE=""
WITH_MODEL=0
MODEL_NAME="m-nosynth"
WITH_SCRAWLER=0
INCLUDE_ZEBORNITO=1
WITH_REMARKABLE=0
WITH_MCP=0
FROM_MATHWRITING=0
MATHWRITING_EXCERPT=0
FORCE=0
DRY_RUN=0

usage() {
  cat <<'EOF'
Usage: scripts/setup.sh [OPTIONS]

Set up DeepCursive on macOS or Linux without sudo. Safe to re-run (idempotent)
and never deletes existing files in data/.

Options:
  (no flags)              Basic setup: .venv + editable install + generic symbol bank
                          (~1.1 MB) + owner handwriting style 'zebornito' (~0.5 MB)
                          downloaded from Hugging Face (stops with the
                          real error if unavailable instead of silently downloading
                          2.9 GB MathWriting)
  --no-zebornito          Skip owner handwriting style pack 'zebornito'
  --with-model            Also install PyTorch, download formula model weights,
                          and create .venv-eval (TexTeller verification judge)
  --model m-nosynth|s-nosynth|m
                          Formula model for --with-model (default: m-nosynth,
                          from Hugging Face; s-nosynth and m are legacy archives that need
                          DEEPCURSIVE_RELEASE_URL or DEEPCURSIVE_RELEASE_REPO/TAG)
  --with-scrawler         Also install PyTorch + huggingface_hub, clone
                          Levos06/Scrawler-open into <data>/ext/Scrawler-open,
                          download its --bilingual weights, and run 'npm ci' in
                          tools/mathjax if Node.js/npm is installed
  --with-remarkable       Also install 'rmscene' for reMarkable .rmdoc export
  --with-mcp              Also install the 'mcp' SDK in .venv for Claude Code / Claude Desktop
  --from-mathwriting      Build generic symbols from public MathWriting (~2.9 GB)
                          instead of downloading the pre-built pack
  --mathwriting-excerpt   Use tiny MathWriting excerpt (~1 MB, partial coverage)
  --data-dir DIR          Data directory (default: $DEEPCURSIVE_DATA or <repo>/data)
  --python PATH           Python >= 3.11 interpreter for .venv
  --eval-python PATH      Python >= 3.11 interpreter for .venv-eval (prefers 3.11)
  --force                 Re-download / rebuild optional assets even if present
  --dry-run               Print planned actions, sizes, and licenses without changing anything
  -h, --help              Show this help and exit

Environment variables:
  DEEPCURSIVE_DATA          Override data directory (default: <repo>/data)
  DEEPCURSIVE_RELEASE_URL   Override style-pack source (URL or local folder; default: Hugging Face)
  DEEPCURSIVE_RELEASE_TAG   Use a GitHub Release via 'gh' instead (setting this or the repo switches to gh)
  DEEPCURSIVE_RELEASE_REPO  GitHub repo for that Release (default: matejban/deepcursive)
  DEEPCURSIVE_HF_ENDPOINT   Mirror URL or local folder for the formula model (default: huggingface.co)
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --with-model)
      WITH_MODEL=1
      shift
      ;;
    --model)
      [[ $# -ge 2 ]] || { echo "error: --model requires a value (m-nosynth|s-nosynth|m)" >&2; exit 2; }
      case "$2" in
        m-nosynth|s-nosynth|m) MODEL_NAME="$2" ;;
        *) echo "error: --model must be 'm-nosynth', 's-nosynth' or 'm', got '$2'" >&2; exit 2 ;;
      esac
      WITH_MODEL=1
      shift 2
      ;;
    --with-scrawler)
      WITH_SCRAWLER=1
      shift
      ;;
    --no-zebornito)
      INCLUDE_ZEBORNITO=0
      shift
      ;;
    --with-remarkable)
      WITH_REMARKABLE=1
      shift
      ;;
    --with-mcp)
      WITH_MCP=1
      shift
      ;;
    --from-mathwriting)
      FROM_MATHWRITING=1
      shift
      ;;
    --mathwriting-excerpt)
      MATHWRITING_EXCERPT=1
      shift
      ;;
    --data-dir)
      [[ $# -ge 2 ]] || { echo "error: --data-dir requires a value" >&2; exit 2; }
      DATA_DIR="$2"
      shift 2
      ;;
    --python)
      [[ $# -ge 2 ]] || { echo "error: --python requires a value" >&2; exit 2; }
      PYTHON_OVERRIDE="$2"
      shift 2
      ;;
    --eval-python)
      [[ $# -ge 2 ]] || { echo "error: --eval-python requires a value" >&2; exit 2; }
      EVAL_PYTHON_OVERRIDE="$2"
      shift 2
      ;;
    --force)
      FORCE=1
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

check_python_ge_311() {
  local py="$1"
  "$py" -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 11) else 1)' >/dev/null 2>&1
}

find_python() {
  if [[ -n "$PYTHON_OVERRIDE" ]]; then
    if ! command -v "$PYTHON_OVERRIDE" >/dev/null 2>&1 && [[ ! -x "$PYTHON_OVERRIDE" ]]; then
      echo "error: specified Python not found: $PYTHON_OVERRIDE" >&2
      exit 1
    fi
    if ! check_python_ge_311 "$PYTHON_OVERRIDE"; then
      echo "error: DeepCursive requires Python >= 3.11 (got $("$PYTHON_OVERRIDE" --version 2>&1))" >&2
      exit 1
    fi
    echo "$PYTHON_OVERRIDE"
    return 0
  fi
  local cand
  for cand in python3 python3.14 python3.13 python3.12 python3.11 /opt/homebrew/bin/python3 /opt/homebrew/bin/python3.11; do
    if command -v "$cand" >/dev/null 2>&1; then
      local resolved
      resolved="$(command -v "$cand")"
      if check_python_ge_311 "$resolved"; then
        echo "$resolved"
        return 0
      fi
    fi
  done
  echo "error: Python >= 3.11 not found. Install Python 3.11+ and re-run." >&2
  exit 1
}

find_eval_python() {
  local fallback_py="$1"
  if [[ -n "$EVAL_PYTHON_OVERRIDE" ]]; then
    if ! check_python_ge_311 "$EVAL_PYTHON_OVERRIDE"; then
      echo "error: --eval-python must be Python >= 3.11: $EVAL_PYTHON_OVERRIDE" >&2
      exit 1
    fi
    echo "$EVAL_PYTHON_OVERRIDE"
    return 0
  fi
  local cand
  for cand in /opt/homebrew/bin/python3.11 python3.11 python3.12 python3.13; do
    if command -v "$cand" >/dev/null 2>&1; then
      local resolved
      resolved="$(command -v "$cand")"
      if check_python_ge_311 "$resolved"; then
        echo "$resolved"
        return 0
      fi
    fi
  done
  echo "$fallback_py"
}

size_of() {
  local target="$1"
  if [[ -e "$target" ]]; then
    du -sh "$target" 2>/dev/null | awk '{print $1}'
  else
    echo "—"
  fi
}

PYTHON_BIN="$(find_python)"
VENV_DIR="$REPO_ROOT/.venv"
VENV_PY="$VENV_DIR/bin/python"
VENV_PIP="$VENV_DIR/bin/pip"
EVAL_VENV_DIR="$REPO_ROOT/.venv-eval"
EVAL_PY="$EVAL_VENV_DIR/bin/python"
EVAL_PIP="$EVAL_VENV_DIR/bin/pip"

export DEEPCURSIVE_DATA="$DATA_DIR"

EXTRAS_LIST=()
if [[ "$WITH_MODEL" -eq 1 || "$WITH_SCRAWLER" -eq 1 ]]; then
  EXTRAS_LIST+=("model")
fi
if [[ "$WITH_REMARKABLE" -eq 1 ]]; then
  EXTRAS_LIST+=("remarkable")
fi
if [[ "$WITH_MCP" -eq 1 ]]; then
  EXTRAS_LIST+=("mcp")
fi

INSTALL_SPEC="."
if [[ ${#EXTRAS_LIST[@]} -gt 0 ]]; then
  IFS=, eval 'JOINED_EXTRAS="${EXTRAS_LIST[*]}"'
  INSTALL_SPEC=".[$JOINED_EXTRAS]"
fi

ACTIONS=()
WARNINGS=()
USED_MATHWRITING_FALLBACK=0

record_action() {
  ACTIONS+=("$1")
}

echo "DeepCursive setup"
echo "  repo:     $REPO_ROOT"
echo "  data dir: $DATA_DIR"
echo "  python:   $PYTHON_BIN ($("$PYTHON_BIN" --version 2>&1))"
if [[ "$DRY_RUN" -eq 1 ]]; then
  echo "  mode:     DRY RUN (no files or network will be touched)"
fi
echo ""

# ---------------------------------------------------------------------------
# Step 1: .venv and editable install
# ---------------------------------------------------------------------------
if [[ -x "$VENV_PY" ]]; then
  echo "[1/4] .venv already exists: $VENV_DIR"
  record_action ".venv: already present ($(size_of "$VENV_DIR"))"
else
  echo "[1/4] Creating virtual environment at $VENV_DIR"
  if [[ "$DRY_RUN" -eq 1 ]]; then
    echo "  [dry-run] $PYTHON_BIN -m venv $VENV_DIR"
    record_action ".venv: would create"
  else
    "$PYTHON_BIN" -m venv "$VENV_DIR"
    record_action ".venv: created"
  fi
fi

if [[ "$DRY_RUN" -eq 1 ]]; then
  echo "  [dry-run] $VENV_PIP install -e '$INSTALL_SPEC'"
  if [[ "$WITH_SCRAWLER" -eq 1 ]]; then
    echo "  [dry-run] $VENV_PIP install huggingface_hub"
  fi
  record_action "package install ($INSTALL_SPEC): would install/update"
else
  echo "  Installing deepcursive ($INSTALL_SPEC)..."
  "$VENV_PIP" install --disable-pip-version-check -e "$REPO_ROOT/$INSTALL_SPEC"
  if [[ "$WITH_SCRAWLER" -eq 1 ]]; then
    "$VENV_PIP" install --disable-pip-version-check huggingface_hub
  fi
  record_action "package install ($INSTALL_SPEC): ready"
fi

# ---------------------------------------------------------------------------
# Step 2: Basic data — generic symbol bank + owner style 'zebornito'
# ---------------------------------------------------------------------------
GENERIC_BANK="$DATA_DIR/styles/generic/bank.npz"
EXCERPT_BANK="$DATA_DIR/styles/generic-excerpt/bank.npz"
MW_FULL_SYMBOLS="$DATA_DIR/mathwriting-2024/symbols"
MW_EXCERPT_SYMBOLS="$DATA_DIR/mathwriting-2024-excerpt/symbols"

echo ""
echo "[2/4] Generic handwritten symbol bank"
if [[ "$FORCE" -eq 0 && -f "$GENERIC_BANK" ]]; then
  echo "  Already present: $GENERIC_BANK (leaving existing data untouched)"
  record_action "generic symbols: already present ($(size_of "$DATA_DIR/styles/generic"))"
elif [[ "$FORCE" -eq 0 && "$MATHWRITING_EXCERPT" -eq 1 && -f "$EXCERPT_BANK" ]]; then
  echo "  Already present (excerpt): $EXCERPT_BANK"
  record_action "generic-excerpt symbols: already present ($(size_of "$DATA_DIR/styles/generic-excerpt"))"
elif [[ "$FORCE" -eq 0 && -d "$MW_FULL_SYMBOLS" ]]; then
  echo "  Found MathWriting symbols in $MW_FULL_SYMBOLS; building cached bank..."
  if [[ "$DRY_RUN" -eq 1 ]]; then
    echo "  [dry-run] $VENV_PY -c 'from deepcursive.symbols import build_generic_bank; build_generic_bank()'"
    record_action "generic symbols: would build from existing MathWriting"
  else
    "$VENV_PY" -c 'from deepcursive.symbols import build_generic_bank; b = build_generic_bank(); print(f"  built generic bank: {len(b.labels())} labels, {len(b)} variants")'
    record_action "generic symbols: built from existing MathWriting ($(size_of "$DATA_DIR/styles/generic"))"
  fi
elif [[ "$FORCE" -eq 0 && -d "$MW_EXCERPT_SYMBOLS" && "$FROM_MATHWRITING" -eq 0 ]]; then
  echo "  Found MathWriting excerpt symbols in $MW_EXCERPT_SYMBOLS; building cached bank..."
  if [[ "$DRY_RUN" -eq 1 ]]; then
    echo "  [dry-run] $VENV_PY -c 'from deepcursive.symbols import build_generic_bank; build_generic_bank()'"
    record_action "generic-excerpt symbols: would build from existing excerpt"
  else
    "$VENV_PY" -c 'from deepcursive.symbols import build_generic_bank; b = build_generic_bank(); print(f"  built excerpt bank: {len(b.labels())} labels, {len(b)} variants")'
    record_action "generic-excerpt symbols: built ($(size_of "$DATA_DIR/styles/generic-excerpt"))"
  fi
else
  if [[ "$DRY_RUN" -eq 1 ]]; then
    if [[ "$FROM_MATHWRITING" -eq 1 ]]; then
      echo "  [dry-run] Download public MathWriting (~2.9 GB) via scripts/download_mathwriting.py and build styles/generic/bank.npz"
      record_action "generic symbols: would download MathWriting (~2.9 GB) and build"
    elif [[ "$MATHWRITING_EXCERPT" -eq 1 ]]; then
      echo "  [dry-run] Download MathWriting excerpt (~1 MB) via scripts/download_mathwriting.py --excerpt and build bank"
      record_action "generic-excerpt symbols: would download excerpt (~1 MB) and build"
    else
      echo "  [dry-run] $VENV_DIR/bin/deepcursive download-models --symbols --dest '$DATA_DIR' (~1.1 MB; stops on failure unless --from-mathwriting)"
      record_action "generic symbols: would download release pack (~1.1 MB)"
    fi
  else
    mkdir -p "$DATA_DIR"
    GOT_GENERIC=0
    if [[ "$FROM_MATHWRITING" -eq 0 && "$MATHWRITING_EXCERPT" -eq 0 ]]; then
      echo "  Downloading pre-built generic symbol pack (~1.1 MB)..."
      DL_ARGS=(download-models --symbols --dest "$DATA_DIR")
      if [[ "$FORCE" -eq 1 ]]; then
        DL_ARGS+=(--force)
      fi
      DL_ERR_FILE="$(mktemp "${TMPDIR:-/tmp}/deepcursive-dl-err.XXXXXX")"
      DL_RC=0
      "$VENV_DIR/bin/deepcursive" "${DL_ARGS[@]}" 2>"$DL_ERR_FILE" || DL_RC=$?
      DL_ERR="$(cat "$DL_ERR_FILE")"
      rm -f "$DL_ERR_FILE"
      if [[ -n "$DL_ERR" ]]; then
        printf '%s\n' "$DL_ERR" >&2
      fi
      if [[ "$DL_RC" -eq 0 ]]; then
        GOT_GENERIC=1
        record_action "generic symbols: downloaded pre-built pack ($(size_of "$DATA_DIR/styles/generic"))"
      else
        if [[ "$DL_RC" -eq 3 ]] || printf '%s' "$DL_ERR" | grep -qiE 'SHA-256|SHA256SUMS'; then
          echo "" >&2
          echo "error: SHA-256 checksum verification failed while downloading generic symbols." >&2
          echo "Refusing to fall back to MathWriting on a checksum failure." >&2
          echo "Verify the release SHA256SUMS.txt or contact the maintainer." >&2
          exit "$DL_RC"
        fi
        echo "" >&2
        echo "error: failed to download the pre-built generic symbol pack (exit code $DL_RC)." >&2
        echo "How to proceed:" >&2
        echo "  - Fix the error shown above (check access to huggingface.co, or set" >&2
        echo "    DEEPCURSIVE_RELEASE_URL to a folder/URL with the archives and SHA256SUMS.txt)." >&2
        echo "  - Or explicitly build generic symbols from public Google MathWriting (~2.9 GB):" >&2
        echo "      ./scripts/setup.sh --from-mathwriting" >&2
        echo "    (or ./scripts/setup.sh --mathwriting-excerpt for the ~1 MB excerpt)." >&2
        if [[ -t 0 ]]; then
          printf "Download public Google MathWriting (~2.9 GB) and build generic symbols locally instead? [y/N] "
          read -r REPLY || REPLY=""
          case "$REPLY" in
            [yY]|[yY][eE][sS])
              USED_MATHWRITING_FALLBACK=1
              ;;
            *)
              exit "$DL_RC"
              ;;
          esac
        else
          exit "$DL_RC"
        fi
      fi
    fi
    if [[ "$GOT_GENERIC" -eq 0 ]]; then
      if [[ "$MATHWRITING_EXCERPT" -eq 1 ]]; then
        "$VENV_PY" "$REPO_ROOT/scripts/download_mathwriting.py" --excerpt
        "$VENV_PY" -c 'from deepcursive.symbols import build_generic_bank; b = build_generic_bank(force=True); print(f"  built excerpt bank: {len(b.labels())} labels, {len(b)} variants")'
        record_action "generic-excerpt symbols: downloaded excerpt + built ($(size_of "$DATA_DIR/styles/generic-excerpt"))"
      else
        "$VENV_PY" "$REPO_ROOT/scripts/download_mathwriting.py"
        "$VENV_PY" -c 'from deepcursive.symbols import build_generic_bank; b = build_generic_bank(force=True); print(f"  built generic bank: {len(b.labels())} labels, {len(b)} variants")'
        record_action "generic symbols: downloaded MathWriting + built ($(size_of "$DATA_DIR/mathwriting-2024"), bank $(size_of "$DATA_DIR/styles/generic"))"
      fi
    fi
  fi
fi

# Owner handwriting style pack 'zebornito' (included by default; opt out with --no-zebornito)
ZEB_BANK="$DATA_DIR/styles/zebornito/bank.npz"
echo ""
if [[ "$INCLUDE_ZEBORNITO" -eq 0 ]]; then
  echo "[style] Owner handwriting style 'zebornito': skipped (--no-zebornito)"
elif [[ "$FROM_MATHWRITING" -eq 1 || "$MATHWRITING_EXCERPT" -eq 1 || "$USED_MATHWRITING_FALLBACK" -eq 1 ]]; then
  echo "[style] Owner handwriting style 'zebornito': skipped (MathWriting-only mode)"
  WARNINGS+=("Skipped style 'zebornito' because MathWriting-only mode was used. Run '.venv/bin/deepcursive download-models --with-zebornito' when huggingface.co is reachable.")
elif [[ "$FORCE" -eq 0 && -f "$ZEB_BANK" ]]; then
  echo "[style] Owner handwriting style 'zebornito': already present ($ZEB_BANK)"
  record_action "style 'zebornito': already present ($(size_of "$DATA_DIR/styles/zebornito"))"
else
  echo "[style] Owner handwriting style pack 'zebornito'"
  if [[ "$DRY_RUN" -eq 1 ]]; then
    echo "  [dry-run] $VENV_DIR/bin/deepcursive download-models --with-zebornito --dest '$DATA_DIR'"
    record_action "style 'zebornito': would download (~0.5 MB)"
  else
    ZEB_ARGS=(download-models --with-zebornito --dest "$DATA_DIR")
    if [[ "$FORCE" -eq 1 ]]; then
      ZEB_ARGS+=(--force)
    fi
    ZEB_ERR_FILE="$(mktemp "${TMPDIR:-/tmp}/deepcursive-zeb-err.XXXXXX")"
    ZEB_RC=0
    "$VENV_DIR/bin/deepcursive" "${ZEB_ARGS[@]}" 2>"$ZEB_ERR_FILE" || ZEB_RC=$?
    ZEB_ERR="$(cat "$ZEB_ERR_FILE")"
    rm -f "$ZEB_ERR_FILE"
    if [[ -n "$ZEB_ERR" ]]; then
      printf '%s\n' "$ZEB_ERR" >&2
    fi
    if [[ "$ZEB_RC" -ne 0 ]]; then
      echo "" >&2
      echo "error: failed to download owner handwriting style 'zebornito' (exit code $ZEB_RC)." >&2
      echo "Fix the error above (or pass --no-zebornito to skip style 'zebornito')." >&2
      exit "$ZEB_RC"
    fi
    record_action "style 'zebornito': ready ($(size_of "$DATA_DIR/styles/zebornito"))"
  fi
fi

# ---------------------------------------------------------------------------
# Step 3: Optional --with-model (formula weights + .venv-eval judge env)
# ---------------------------------------------------------------------------
echo ""
if [[ "$WITH_MODEL" -eq 1 ]]; then
  echo "[3/4] Neural formula model ($MODEL_NAME) + TexTeller judge (.venv-eval)"
  EVAL_PYTHON_BIN="$(find_eval_python "$PYTHON_BIN")"
  if [[ "$DRY_RUN" -eq 1 ]]; then
    echo "  [dry-run] $VENV_DIR/bin/deepcursive download-models --model $MODEL_NAME --dest '$DATA_DIR'"
    echo "  [dry-run] Create $EVAL_VENV_DIR with $EVAL_PYTHON_BIN and install requirements-eval.txt"
    record_action "formula model ($MODEL_NAME): would download"
    record_action ".venv-eval (TexTeller judge): would create/install"
  else
    MOD_ARGS=(download-models --model "$MODEL_NAME" --dest "$DATA_DIR")
    if [[ "$FORCE" -eq 1 ]]; then
      MOD_ARGS+=(--force)
    fi
    "$VENV_DIR/bin/deepcursive" "${MOD_ARGS[@]}"
    if [[ "$MODEL_NAME" == "m-nosynth" ]]; then
      record_action "formula model (m-nosynth): ready ($(size_of "$DATA_DIR/models/formula-m-nosynth"))"
    elif [[ "$MODEL_NAME" == "s-nosynth" ]]; then
      record_action "formula model (s-nosynth): ready ($(size_of "$DATA_DIR/runs/abl-s-nosynth"))"
    else
      record_action "formula model (m): ready ($(size_of "$DATA_DIR/runs/full-v2-m"))"
    fi

    REQ_FILE="$REPO_ROOT/requirements-eval.txt"
    EVAL_STAMP="$EVAL_VENV_DIR/.requirements-eval.sha256"
    REQ_SHA="$("$PYTHON_BIN" -c 'import hashlib, pathlib, sys; print(hashlib.sha256(pathlib.Path(sys.argv[1]).read_bytes()).hexdigest())' "$REQ_FILE")"

    if [[ ! -x "$EVAL_PY" ]]; then
      echo "  Creating isolated judge environment $EVAL_VENV_DIR using $EVAL_PYTHON_BIN..."
      "$EVAL_PYTHON_BIN" -m venv "$EVAL_VENV_DIR"
    fi
    if [[ "$FORCE" -eq 0 && -f "$EVAL_STAMP" && "$(cat "$EVAL_STAMP")" == "$REQ_SHA" ]]; then
      echo "  .venv-eval already up to date: $EVAL_VENV_DIR"
      record_action ".venv-eval (TexTeller judge): already present ($(size_of "$EVAL_VENV_DIR"))"
    else
      echo "  Installing requirements-eval.txt into $EVAL_VENV_DIR..."
      "$EVAL_PIP" install --disable-pip-version-check -r "$REQ_FILE"
      echo "$REQ_SHA" >"$EVAL_STAMP"
      record_action ".venv-eval (TexTeller judge): installed ($(size_of "$EVAL_VENV_DIR"); TexTeller weights download on first run)"
    fi
  fi
else
  echo "[3/4] Formula model + judge: skipped (pass --with-model to enable)"
fi

# ---------------------------------------------------------------------------
# Step 4: Optional --with-scrawler
# ---------------------------------------------------------------------------
echo ""
if [[ "$WITH_SCRAWLER" -eq 1 ]]; then
  SCRAWLER_DIR="$DATA_DIR/ext/Scrawler-open"
  echo "[4/4] Scrawler-open (personal-handwriting glyphs/text)"
  if [[ "$DRY_RUN" -eq 1 ]]; then
    echo "  [dry-run] git clone https://github.com/Levos06/Scrawler-open.git '$SCRAWLER_DIR' (if absent)"
    echo "  [dry-run] (cd '$SCRAWLER_DIR' && '$VENV_PY' download_weights.py --bilingual)"
    echo "  [dry-run] If node & npm are installed: (cd '$SCRAWLER_DIR/tools/mathjax' && npm ci)"
    record_action "Scrawler-open: would clone + download --bilingual weights (~180-230 MB)"
  else
    mkdir -p "$DATA_DIR/ext"
    if [[ -d "$SCRAWLER_DIR/.git" ]]; then
      echo "  Scrawler-open already cloned at $SCRAWLER_DIR"
    elif [[ -d "$SCRAWLER_DIR" ]]; then
      echo "  Scrawler-open directory already present at $SCRAWLER_DIR"
    else
      echo "  Cloning https://github.com/Levos06/Scrawler-open.git into $SCRAWLER_DIR..."
      git clone --depth 1 https://github.com/Levos06/Scrawler-open.git "$SCRAWLER_DIR"
    fi

    SCRAWLER_WEIGHTS_OK=1
    for rel in \
      "ckpt_glyph_dn_u2s/fp16/step050000.pt" \
      "ckpt_dl/glyph_cls2.pt" \
      "ckpt_semb3_all/best.pt" \
      "ckpt_dl/u4s2/fp16/step020000_fp16.pt" \
      "ckpt_semb4/best.pt"; do
      if [[ ! -f "$SCRAWLER_DIR/$rel" ]]; then
        SCRAWLER_WEIGHTS_OK=0
        break
      fi
    done

    if [[ "$FORCE" -eq 0 && "$SCRAWLER_WEIGHTS_OK" -eq 1 ]]; then
      echo "  Scrawler bilingual + glyph weights already present."
    else
      echo "  Downloading Scrawler-open weights (--bilingual) from Hugging Face..."
      (cd "$SCRAWLER_DIR" && "$VENV_PY" download_weights.py --bilingual)
    fi

    MATHJAX_DIR="$SCRAWLER_DIR/tools/mathjax"
    if [[ -f "$MATHJAX_DIR/package-lock.json" ]]; then
      if [[ -d "$MATHJAX_DIR/node_modules" && "$FORCE" -eq 0 ]]; then
        echo "  tools/mathjax node_modules already present."
      elif command -v node >/dev/null 2>&1 && command -v npm >/dev/null 2>&1; then
        echo "  Installing MathJax dependencies in $MATHJAX_DIR (npm ci)..."
        (cd "$MATHJAX_DIR" && npm ci --no-audit --no-fund)
      else
        WARNINGS+=("Node.js/npm not found; skipped 'npm ci' in $MATHJAX_DIR (only needed for Scrawler's own formula.py, NOT for DeepCursive's --glyph-source scrawler).")
      fi
    fi
    record_action "Scrawler-open: ready ($(size_of "$SCRAWLER_DIR"))"
  fi
else
  echo "[4/4] Scrawler-open: skipped (pass --with-scrawler to enable)"
fi

# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------
echo ""
echo "============================================================"
if [[ "$DRY_RUN" -eq 1 ]]; then
  echo "DeepCursive setup — DRY RUN summary"
else
  echo "DeepCursive setup complete"
fi
echo "============================================================"
echo "Actions:"
for item in "${ACTIONS[@]}"; do
  echo "  - $item"
done

if [[ "$DRY_RUN" -eq 0 ]]; then
  echo ""
  echo "Disk usage:"
  printf "  %-36s %s\n" ".venv" "$(size_of "$VENV_DIR")"
  [[ -d "$EVAL_VENV_DIR" ]] && printf "  %-36s %s\n" ".venv-eval" "$(size_of "$EVAL_VENV_DIR")"
  [[ -d "$DATA_DIR/styles/generic" ]] && printf "  %-36s %s\n" "data/styles/generic" "$(size_of "$DATA_DIR/styles/generic")"
  [[ -d "$DATA_DIR/styles/generic-excerpt" ]] && printf "  %-36s %s\n" "data/styles/generic-excerpt" "$(size_of "$DATA_DIR/styles/generic-excerpt")"
  [[ -d "$DATA_DIR/styles/zebornito" ]] && printf "  %-36s %s\n" "data/styles/zebornito" "$(size_of "$DATA_DIR/styles/zebornito")"
  [[ -d "$DATA_DIR/mathwriting-2024" ]] && printf "  %-36s %s\n" "data/mathwriting-2024" "$(size_of "$DATA_DIR/mathwriting-2024")"
  [[ -d "$DATA_DIR/models/formula-m-nosynth" ]] && printf "  %-36s %s\n" "data/models/formula-m-nosynth" "$(size_of "$DATA_DIR/models/formula-m-nosynth")"
  [[ -d "$DATA_DIR/runs/abl-s-nosynth" ]] && printf "  %-36s %s\n" "data/runs/abl-s-nosynth" "$(size_of "$DATA_DIR/runs/abl-s-nosynth")"
  [[ -d "$DATA_DIR/runs/full-v2-m" ]] && printf "  %-36s %s\n" "data/runs/full-v2-m" "$(size_of "$DATA_DIR/runs/full-v2-m")"
  [[ -d "$DATA_DIR/ext/Scrawler-open" ]] && printf "  %-36s %s\n" "data/ext/Scrawler-open" "$(size_of "$DATA_DIR/ext/Scrawler-open")"
fi

if [[ ${#WARNINGS[@]} -gt 0 ]]; then
  echo ""
  echo "Notes:"
  for w in "${WARNINGS[@]}"; do
    echo "  ! $w"
  done
fi

echo ""
echo "Licenses:"
echo "  - DeepCursive code:                MIT License (LICENSE)"
echo "  - MathWriting & generic symbols:   CC BY-NC-SA 4.0 (non-commercial only; Google MathWriting)"
if [[ "$INCLUDE_ZEBORNITO" -eq 1 && "$FROM_MATHWRITING" -eq 0 && "$MATHWRITING_EXCERPT" -eq 0 && "$USED_MATHWRITING_FALLBACK" -eq 0 ]]; then
  echo "  - Style 'zebornito':               Author's personal handwriting with transcriptions (Matej Ban), shared with permission"
fi
if [[ "$WITH_MODEL" -eq 1 ]]; then
  echo "  - Formula model weights:           CC BY-NC-SA 4.0 (non-commercial only; trained on MathWriting)"
  echo "  - TexTeller judge (.venv-eval):    Apache-2.0 (downloaded from Hugging Face on first use)"
fi
if [[ "$WITH_SCRAWLER" -eq 1 ]]; then
  echo "  - Scrawler-open:                   Apache-2.0 code; bilingual/BRUSH weights non-commercial research only"
fi

echo ""
echo "Next command to render a sample PDF:"
echo "  .venv/bin/deepcursive render examples/primjer.md -o outputs/primjer.pdf --verbose"
if [[ "$INCLUDE_ZEBORNITO" -eq 1 && "$FROM_MATHWRITING" -eq 0 && "$MATHWRITING_EXCERPT" -eq 0 && "$USED_MATHWRITING_FALLBACK" -eq 0 ]]; then
  echo "  .venv/bin/deepcursive render examples/primjer.md -o outputs/primjer-zebornito.pdf --style zebornito --verbose"
fi
if [[ "$WITH_MCP" -eq 1 ]]; then
  echo ""
  echo "Connect with Claude (MCP):"
  echo "  Claude Code:    .venv/bin/deepcursive mcp-config --client claude-code --write"
  echo "  Claude Desktop: .venv/bin/deepcursive mcp-config --client claude-desktop --write"
  echo "  (omit --write to inspect the snippet without modifying any config file)"
fi
