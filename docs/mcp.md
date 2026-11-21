# Local MCP Server (`deepcursive mcp`)

DeepCursive includes a minimal **local** [Model Context Protocol (MCP)](https://modelcontextprotocol.io/) server over `stdio`. It is a thin wrapper around the local CLI renderer so that MCP-capable assistants (Claude Code, Claude Desktop) can render Markdown or LaTeX notes into handwritten vector PDFs or editable reMarkable `.rmdoc` notebooks.

## Installation

The official Python `mcp` SDK is an optional dependency (`deepcursive[mcp]`). To keep the main project environment lightweight, install it in a dedicated virtual environment (for example `data/ext/venv-mcp`):

```bash
python3 -m venv data/ext/venv-mcp
data/ext/venv-mcp/bin/pip install -e ".[mcp,remarkable]"
```

Run the server directly over `stdio`:

```bash
DEEPCURSIVE_DATA=/path/to/deepcursive/data \
  data/ext/venv-mcp/bin/deepcursive mcp
```

Optional CLI flags for `deepcursive mcp`:
- `--output-dir DIR`: directory where `napisi` writes generated files (defaults to `outputs/mcp/`).
- `--allow-dir DIR` (repeatable): additional directory allowed for reading input files or writing output files.

## Configuration

### Claude Code (`.mcp.json`)

Add a `deepcursive` entry to your project or user `.mcp.json` (do not overwrite unrelated entries in an existing `.mcp.json`):

```json
{
  "mcpServers": {
    "deepcursive": {
      "command": "/Users/you/projekti/deepcursive/data/ext/venv-mcp/bin/deepcursive",
      "args": ["mcp"],
      "env": {
        "DEEPCURSIVE_DATA": "/Users/you/projekti/deepcursive/data"
      }
    }
  }
}
```

### Claude Desktop (`claude_desktop_config.json`)

On macOS (`~/Library/Application Support/Claude/claude_desktop_config.json`):

```json
{
  "mcpServers": {
    "deepcursive": {
      "command": "/Users/you/projekti/deepcursive/data/ext/venv-mcp/bin/deepcursive",
      "args": [
        "mcp",
        "--output-dir",
        "/Users/you/projekti/deepcursive/outputs/mcp"
      ],
      "env": {
        "DEEPCURSIVE_DATA": "/Users/you/projekti/deepcursive/data"
      }
    }
  }
}
```

## Available Tools

### 1. `napisi`

Renders Markdown or LaTeX notes into a handwritten vector PDF or reMarkable `.rmdoc` archive.

- **Arguments:**
  - `dokument` (`str`, optional): Markdown or LaTeX text content (never interpreted as a file path).
  - `putanja` (`str`, optional): Path to an existing input `.md` or `.tex` file inside an allowed directory.
  - `stil` (`str`, default `"generic"`): Name of the installed handwriting style pack (see `popis_stilova`).
  - `postavke` (`object`, optional):
    - `layout`: `"airy"` or `"compact"`
    - `slant`: handwriting lean in degrees (`-30` to `30`)
    - `seed`: non-negative integer seed (same seed produces byte-identical output; default `0`)
    - `grid`: `true` or `false` (draw squared-paper grid; default `false`)
    - `format`: `"pdf"` or `"rmdoc"` (default `"pdf"`)
    - `engine`: `"mathtext"` or `"model"` (default `"mathtext"`)
    - `izlaz` / `output`: output file name inside the output directory
  - `izlaz` (`str`, optional): Output file name or relative path inside the configured output directory.
  - `layout` (`str`, optional): Layout preset (`"airy"` or `"compact"`; default `"airy"`). Overrides `postavke.layout`.
  - `slant` (`float`, optional): Handwriting lean in degrees (`-30` to `30`). Overrides `postavke.slant`.
- **Returns (`object`):**
  - `putanja`: absolute path to the generated `.pdf` or `.rmdoc` file
  - `format`: `"pdf"` or `"rmdoc"`
  - `stil`: style pack used
  - `stranice`: page count
  - `potezi`: total stroke count
  - `strict_ok`: `true` if there are no `--strict` layout/parsing issues
  - `upozorenja`: list of `--strict` issue descriptions (unknown commands, raw fallback formulas, lost content, or formulas/tables scaled below the readable minimum)
  - `sva_upozorenja`: all layout notices (including figure placeholders and style fallback warnings)
  - `sazetak`: human-readable summary with output path, page count, and warnings

### 2. `popis_stilova`

Lists all installed handwriting styles under `<DEEPCURSIVE_DATA>/styles/` (matching `deepcursive styles`: symbol packs, reference-line styles, cursive text styles, and `generic`).

- **Arguments:** none
- **Returns (`list[object]`):** list of styles with:
  - `ime`: style name (e.g. `"generic"`, `"my-hand"`)
  - `vrsta`: style kind (`"generic"`, `"personal"`, `"lines"`, `"text"`, ...)
  - `simboli`: number of distinct symbols in the pack (`0` for line-only or text styles)
  - `varijante`: total number of symbol variants (`0` for line-only or text styles)
  - `redci`: number of stored reference lines (for symbol/line packs)
  - `referentni_redci` / `fine_tuned`: reference line count and fine-tuned checkpoint status (for `"text"` styles)

### 3. `dodaj_stil` *(stub)*

Placeholder for importing a new personal handwriting style from notes.

- **Arguments:** `datoteka` (`str`, optional), `ime` (`str`, optional)
- **Returns (`object`):** `{"podrzano": false, "status": "not_supported", "poruka": "dodaj_stil nije još podržano (dolazi s drugom granom)."}`

## Privacy and Path Security

- **Strictly local:** `deepcursive mcp` runs exclusively over local `stdio`. It opens no network sockets and never sends handwriting strokes, style packs, or documents outside the machine.
- **Sandboxed paths:**
  - Input file paths (`putanja`) are resolved and checked against the allowed root directories (current working directory unless it is `/`, repository root, `DEEPCURSIVE_DATA`, and any `--allow-dir`).
  - Output files are written **only** inside `outputs/mcp/` (or the user-specified `--output-dir` / `output_dir`), and only with `.pdf` or `.rmdoc` extensions; relative `izlaz` paths are resolved against the output directory, never against the current working directory.
  - Any path containing `..` traversal, null bytes, symlinks escaping the allowed directory, targeting filesystem root `/`, or targeting protected directories (`.git`, `.venv`, `src`, matched case-insensitively) is rejected.
