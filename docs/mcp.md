# mcp-beta: S Claudeom (MCP) — lokalni poslužitelj (`deepcursive mcp`)

DeepCursive includes a **local** [Model Context Protocol (MCP)](https://modelcontextprotocol.io/) server over `stdio`. It exposes the local renderer and style manager to MCP-capable assistants (**Claude Code**, **Claude Desktop**) so you can render Markdown or LaTeX notes into handwritten vector PDFs or editable reMarkable `.rmdoc` notebooks directly from chat.

Everything works out of the box with the generic handwritten style (no neural weights or Scrawler required). Optional neural models and Scrawler glyphs can be added later.

## Installation

Install the optional `mcp` extra into the project's single `.venv` environment:

```bash
./scripts/setup.sh --with-mcp
```

(On Windows PowerShell, experimental/untested: `.\scripts\setup.ps1 -WithMcp`.)

To also enable personal-handwriting formula glyphs (Scrawler) and the neural formula model + judge:

```bash
./scripts/setup.sh --with-mcp --with-scrawler --with-model
```

Or manually in an existing `.venv`:

```bash
.venv/bin/pip install -e ".[mcp]"
```

Run the server directly over `stdio`:

```bash
DEEPCURSIVE_DATA=/path/to/deepcursive/data \
  .venv/bin/deepcursive mcp --output-dir /path/to/deepcursive/outputs/mcp
```

Optional CLI flags for `deepcursive mcp`:
- `--output-dir DIR`: directory where `napisi` writes generated files and saved inline source texts (defaults to `outputs/mcp/`).
- `--allow-dir DIR` (repeatable): additional directory allowed for reading input files (for `napisi` and `dodaj_stil`) or writing output files.

## Configuration (`deepcursive mcp-config`)

Use `deepcursive mcp-config` to generate ready-to-use configuration with absolute paths for this clone and `DEEPCURSIVE_DATA`:

```bash
# Preview only (modifies nothing):
.venv/bin/deepcursive mcp-config --client claude-code
.venv/bin/deepcursive mcp-config --client claude-desktop

# Merge into the client's config file (creates a timestamped backup first):
.venv/bin/deepcursive mcp-config --client claude-code --write
.venv/bin/deepcursive mcp-config --client claude-desktop --write
```

- **Without `--write`:** nothing on disk is touched.
  - For **Claude Code**, it prints both a copy-pasteable `claude mcp add deepcursive -e DEEPCURSIVE_DATA=... -- ...` command and the project `.mcp.json` snippet.
  - For **Claude Desktop**, it prints the JSON snippet and the config file location on macOS (`~/Library/Application Support/Claude/claude_desktop_config.json`), Windows (`%APPDATA%\Claude\claude_desktop_config.json`), and Linux (`~/.config/Claude/claude_desktop_config.json`).
- **With `--write`:** merges only `mcpServers.deepcursive` into the target JSON file while keeping all other servers and top-level keys untouched, after creating a `.bak.<timestamp>` backup if the file already exists. Restart Claude Desktop after writing its config.
- Optional flags: `--config-path PATH`, `--output-dir DIR`, `--allow-dir DIR` (repeatable), `--data-dir DIR`, `--server-name NAME`.

## Available Tools

All tool names are in Croatian (matching the project UI), with bilingual English/Croatian descriptions so assistants understand them reliably. Errors are returned as clear structured MCP error messages rather than unhandled exceptions.

### 1. `napisi`

Renders Markdown or LaTeX notes into a handwritten vector PDF or reMarkable `.rmdoc` archive and returns a PNG preview image of page 1 (`ImageContent`) so Claude can display the result in chat.

- **Arguments:**
  - `dokument` (`str`, optional): Inline Markdown or LaTeX text (never interpreted as a file path). Saved as `.md`/`.tex` alongside the output inside the MCP output directory.
  - `putanja` (`str`, optional): Path to an existing `.md` or `.tex` file inside an allowed directory.
  - `stil` (`str`, default `"generic"`): Handwriting style name (e.g. `"generic"`, `"zebornito"`, or a custom style from `popis_stilova`). If a line/text-only style is requested without Scrawler installed, falls back cleanly to generic handwriting with a warning.
  - `izgled` / `layout` (`str`, optional): Layout preset (`"airy"` or `"compact"`; default `"airy"`).
  - `slant` (`float`, optional): Handwriting lean in degrees (`-30` to `30`).
  - `sjeme` (`int`, optional): Non-negative integer seed (same seed produces byte-identical output; default `0`).
  - `grid` (`bool`, optional): Draw faint squared-paper grid (default `false`).
  - `format` (`str`, optional): `"pdf"` or `"rmdoc"` (default `"pdf"`).
  - `formule` (`str`, optional): Formula engine: `"mathtext"` (default) or `"model"`.
  - `znakovi` (`str`, optional): Formula glyph source: `"bank"` (default), `"scrawler"`, or `"auto"`. For a style with a `profile.json` (made by `dodaj_stil` / `deepcursive style add`), leaving it out (or `"auto"`) picks the sources like `deepcursive render --style NAME`: own reviewed symbols, then judge-verified Scrawler glyphs in the writer's hand, then the generic hand; slant and size come from the profile unless `slant`/`layout` are given.
  - `scrawler_ref` (`str`, optional): Writer reference for Scrawler glyphs (defaults to `stil` when not `"generic"`).
  - `tekst` (`str`, optional): Text engine (`"auto"`, `"bank"`, or `"model"` when cursive text rendering is available; falls back with a warning if unavailable).
  - `izlaz` (`str`, optional): Output file name or relative path inside the configured output directory.
  - `postavke` (`object`, optional): Dictionary accepting any of the above options (`layout`/`izgled`, `slant`/`nagib`, `seed`/`sjeme`, `grid`/`mreza`, `format`, `engine`/`formule`, `glyph_source`/`znakovi`, `scrawler_ref`, `text_engine`/`tekst`, `izlaz`/`output`, `kind`/`input_format`).
- **Returns:** JSON text payload + PNG image of page 1 (`image/png`). The JSON contains:
  - `putanja`: absolute path to the generated `.pdf` or `.rmdoc`
  - `izvorna_datoteka`: absolute path to the saved `.md`/`.tex` source when `dokument` was passed inline (otherwise `null`)
  - `format`, `stil`, `formule`, `znakovi`, `stranice`, `potezi`, `strict_ok`
  - `upozorenja`: `--strict` issues (unknown commands, raw fallback formulas, lost content, scaled below readable minimum)
  - `sva_upozorenja`: all notices and fallback warnings
  - `rezerve`: list of fallbacks that occurred (e.g. unavailable model/Scrawler/cursive text)
  - `pregled_png_bajtovi`: size of the returned PNG preview in bytes
  - `sazetak`: human-readable summary

### 2. `popis_stilova`

Lists all installed handwriting styles under `<DEEPCURSIVE_DATA>/styles/` (symbol packs, line styles, text styles, and `generic`).

- **Arguments:** none
- **Returns (`list[object]`):** `ime`, `vrsta`, `simboli`, `varijante`, `redci` (or `referentni_redci` / `fine_tuned` for text styles).

### 3. `dodaj_stil`

Adds a writer's personal handwriting style from a notes file (reMarkable PDF, `.rm`, `.rmdoc`, InkML, or Xournal++ `.xopp` — same pipeline as `deepcursive style add`) or from a single sample line (`.npy`, `.json`, `.jsonl`, or inline `uzorak_potezi`). Immediately saves the text style (`lines.jsonl`, `text_style.json`, `ref_primary.npy`). Personal formula glyphs (Scrawler, when installed with the judge) are generated lazily on first use or in the background if `pripremi_znakove=true`.

- **Arguments:**
  - `ime` (`str`, required): Style name (letters, digits, `_`, `-`, `.`; no slashes or reserved names like `generic`).
  - `datoteka` (`str`, optional): Path to a notes or sample file inside an allowed directory.
  - `uzorak_potezi` (`list[list[list[float]]]`, optional): Inline strokes of a single sample line (alternative to `datoteka`).
  - `tekst_uzorka` (`str`, optional): Optional transcription for `uzorak_potezi`.
  - `stranice` (`str`, optional): 1-based page selection, e.g. `"1-5"` or `"1,3"`.
  - `zamijeni` (`bool`, default `false`): Replace an existing style of the same name.
  - `dodaj` (`bool`, default `false`): Append lines to an existing style.
  - `pripremi_znakove` (`bool`, default `false`): Start background Scrawler formula-glyph pre-generation when Scrawler + judge are installed (track with `stanje_stila`).
- **Returns (`object`):** `ok`, `ime`, `putanja_stila`, `izvor`, `formati`, `stranice`, `redci`, `referentni_redci`, `dijakritici`, `scrawler_dostupan`, `znakovi_formula`, `profil` (the style's `profile.json`), `profil_greska`, `opis` (what the style has, lacks and what that gives; same lines as `deepcursive style add`), `sazetak`.

Uses the same code path as `deepcursive style add` (`deepcursive.style_profile.finish_style`).

### 4. `stanje_stila`

Checks the status of a specific handwriting style: symbol bank counts, cut lines, text style reference lines, and Scrawler formula-glyph cache or background generation progress.

- **Arguments:** `ime` (`str`, required)
- **Returns (`object`):** `profil`, `opis`, `ime`, `postoji`, `putanja`, `banka_simbola`, `redci`, `stil_teksta`, `znakovi_formula`, `sazetak`. For profile styles `znakovi_formula.status` is one of `ready`, `partial`, `generating`, `pending_on_first_use`, `unavailable` (with `nedostaje`), `error`.

### 5. `stanje`

Reports DeepCursive version, Python version, `DEEPCURSIVE_DATA`, generic symbol bank status, optional components (`model_formula`, `sudac`, `scrawler`, `remarkable`, `vezani_tekst`), installed styles, and exact `./scripts/setup.sh ...` commands for anything missing.

- **Arguments:** none
- **Returns (`object`):** `inacica`, `verzija`, `python`, `repo`, `podaci_mapa`, `genericki_simboli`, `komponente`, `stilovi`, `nedostaje`, `sazetak`.

## Privacy, Licenses, and Path Security

- **Strictly local:** `deepcursive mcp` runs exclusively over local `stdio`. It opens no network sockets and never transmits handwriting strokes, style packs, or documents off the machine.
- **Sandboxed paths (applies to all tools, including `napisi` and `dodaj_stil`):**
  - Input paths (`putanja`, `datoteka`) are resolved and checked against allowed root directories (current working directory unless it is `/`, repository root, `DEEPCURSIVE_DATA`, and any `--allow-dir`).
  - Output files and saved inline sources are written **only** inside `outputs/mcp/` (or `--output-dir`), with `.pdf` / `.rmdoc` (and `.md` / `.tex` for inline text).
  - Any path with `..` traversal, null bytes, symlinks escaping the allowed directories, targeting `/`, or targeting protected directories (`.git`, `.venv`, `.venv-eval`, `src`, matched case-insensitively) is rejected.
  - Style names are validated (`[A-Za-z0-9][A-Za-z0-9_.-]{0,63}`, no slashes, no reserved names).
- **Licenses:** DeepCursive code is **MIT**. Generic symbols and formula model weights derived from Google MathWriting are **CC BY-NC-SA 4.0** (non-commercial only). Scrawler-open weights are for **non-commercial research only**.
