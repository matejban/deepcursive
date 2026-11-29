# DeepCursive — Technical Reference

Turn markdown or LaTeX lecture notes into **handwritten notes with formulas**,
as a vector PDF or editable `.rmdoc` notebook for the reMarkable tablet.

## Overview ("track A")

- **Formulas** are laid out by matplotlib *mathtext* (fontset `dejavusans`).
  Every font glyph is replaced by a handwritten symbol from the isolated
  symbols of Google's [MathWriting](https://github.com/google-research/google-research/tree/master/mathwriting)
  dataset, scaled to the glyph box with a little random offset and rotation.
  Fraction bars, overlines and the square-root sign are slightly wobbly
  hand-drawn strokes.
- **Text** is written letter by letter in print from the same symbols
  (a–z, A–Z, digits, punctuation). Croatian `č ć š ž đ` (and capitals) are
  composed from the base letter and a drawn mark.
- **Output** is strokes only (no fonts, no images): a 445 × 594 pt page,
  1.27 pt round pen, baselines on the 16.49 pt squared-paper grid, like a
  reMarkable export. By default the text leans right and the page is airy
  (see [Look](#look)); `--layout compact` gives the original dense print.

A per-document seed fixes the "hand" (which variants of each symbol are used,
chosen to be mutually similar) and all imperfections (baseline wave, slant,
size/rotation jitter). The same seed gives a byte-identical PDF.

## Quick start (manual setup)

Requirements: Python ≥ 3.11 with `numpy` and `matplotlib` (`pytest` for the
tests). The MathWriting dataset is needed for rendering (the generic hand is
built from it on first use, or downloaded pre-built via `./scripts/setup.sh`).

```bash
python -m venv .venv && .venv/bin/pip install -e ".[dev]"
.venv/bin/python scripts/download_mathwriting.py      # ~2.9 GB into data/
.venv/bin/render examples/primjer.md -o outputs/primjer-md.pdf --verbose
.venv/bin/render examples/primjer.tex -o outputs/primjer-tex.pdf --seed 3 --grid
.venv/bin/render examples/zadaca.tex -o outputs/zadaca.pdf --strict   # every construct
```

`DEEPCURSIVE_DATA=/path/to/data` points to a dataset elsewhere (the directory
that contains `mathwriting-2024/`). Without installing the package:
`PYTHONPATH=src python -m deepcursive.cli render INPUT -o OUT.pdf`.

```
render INPUT -o OUT.pdf|OUT.rmdoc [--rmdoc OUT.rmdoc] [--engine mathtext|model]
                                  [--glyph-source bank|scrawler] [--scrawler-ref REF]
                                  [--layout airy|compact] [--slant DEGREES]
                                  [--style NAME] [--seed N] [--grid] [--verbose] [--strict]
deepcursive render INPUT -o OUT.pdf|OUT.rmdoc ...
```

- `--layout` chooses the look (below); `--slant DEGREES` sets the lean of
  the handwriting (0 = upright, between -30 and 30; default: the layout's).
- `INPUT` is `.md` or `.tex` (chosen by extension).
- `-o OUT.rmdoc` writes an editable reMarkable v6 notebook archive directly;
  `--rmdoc OUT.rmdoc` writes one alongside the PDF. Both require the optional
  `remarkable` extra (`pip install -e ".[remarkable]"`).
- `--engine model` uses a neural formula engine when it is installed and
  falls back to `mathtext` (with a warning) when it is not; formulas the model
  refuses are done by mathtext.
- `--glyph-source scrawler` generates missing symbols in the writer's style from
  a single sample line (`--scrawler-ref`), verified by the formula recognizer
  judge and cached under `<data>/cache/glyph-scrawler/`.
- `--grid` draws the squared paper faintly; `--verbose` reports pages, how
  every glyph was produced (dataset symbol, substitute, composed, procedural,
  font outline) and formulas that needed a fallback, plus every place where
  content was not laid out as intended (page, reason, source text).
- Nothing is dropped silently: whatever cannot be laid out faithfully
  (unknown command, environment or option, formula the engine refuses,
  `\input` file, figure, text the parser had to leave out) is written as its
  source text, as its plain text or as a placeholder, and listed in the
  report. A formula or table that only fits when scaled below the readable
  minimum (72 % for formulas, 60 % for tables in the compact layout; see
  [Look](#look)) is still written, scaled, and reported as `scaled`. `--strict`
  exits with code 3 if anything was lost, unknown, written as source text or
  scaled below the minimum (figure placeholders alone do not fail it).

## Look

Two layout presets (`deepcursive.layout.LAYOUT_PRESETS`):

| | `airy` (default) | `compact` |
|---|---|---|
| body text | 16 pt | 12.5 pt |
| headings (levels 1–3) | 1.7 / 1.4 / 1.2 × text, as written | 1.55 / 1.25 / 1.05 × text, in capitals |
| display formulas | 1.05 × text | 1.15 × text |
| space between words | 0.75 em | 0.68 em |
| ink clearance between lines | 6 pt, at least 2 rows per line | 2.6 pt, at least 1 row |
| between blocks | one more blank row | — |
| list items | a blank row between items | — |
| footnotes | 0.72 × text | 0.82 × text |
| slant | 8.5° | 0° (upright) |

`airy` is closer to real lecture notes; `compact` is the original dense,
upright print and matches earlier versions byte-for-byte for the same seed
(`--layout compact`), except for tables with multi-line cells, footnotes
with tall content (such as fractions), and tall tables split across pages
with footnotes, where spacing now keeps ink from overlapping. `--layout
compact --slant 8.5` is the dense layout with leaning text.

The slant is part of the layout, not a post-processing step: every letter
is sheared around its baseline before letters and words are spaced, so line
breaking, table cells, footnotes, page breaks and the spacing of lines see
the final ink. Inline formulas lean half as much as the text, display
formulas stay upright. With a slant, the hand also prefers symbol variants
that lean at least as much (a hand that leans more keeps its own lean).

The readable minimum of `--strict` (72 % for formulas, 60 % for tables) is
defined for the compact sizes; with bigger letters the same smallest letter
size is allowed (e.g. display formulas in `airy` down to about 62 %).

## Supported input

Markdown: `#`/`##`/`###` and setext (`===`/`---`) headings, paragraphs,
hard line breaks (two trailing spaces, `\`, `<br>`), `-`/`*`/`1.` lists (nested),
inline `$...$` and `\(...\)`, display `$$...$$` and `\[...\]` (rows on `\\`
are aligned at `&`), pipe tables (`| a | b |` with a `---` header row and
`:---:` alignment), `**bold**` (heavier double stroke), `*italic*`
(underlined), fenced code, `---`, `align`/`equation`… also without `$$`;
`` `code` `` is written literally. An image on its own line becomes an
empty frame with its alt text as the caption; images inside text and
`~~strikethrough~~` are reported as not drawn.

LaTeX:
- Preamble: `\documentclass`, `\usepackage` and unknown preamble commands
  are ignored; `\title`/`\author`/`\date` + `\maketitle` become a title block.
- Macros: `\newcommand`, `\renewcommand`, `\providecommand` (with `#1..#9`
  and an optional default argument), `\def` with undelimited parameters,
  `\let`, `\DeclareMathOperator`; expanded in text and math before parsing.
  A recursive macro is cut off, left out and reported.
- Structure: numbered and starred `\section`/`\subsection`/`\subsubsection`,
  `\paragraph`, `itemize`/`enumerate`/`description` (labels by depth as in
  LaTeX, `[(a)]`-style and enumitem `label=`/`start=` options, math in
  `\item[..]`), `quote`, `center`, `verbatim`, theorem-like environments,
  `\footnote` (bottom of the page), `\label`/`\ref`/`\eqref` (`(?)` and a
  report entry when unknown), `\newpage`/`\clearpage`, `\vspace`/`\hspace`/
  `\noindent`, `\\`/`\newline`.
- Text: `\textbf` (heavier stroke), `\textit`/`\emph`/`\underline`
  (underlined), `\textsuperscript`/`\textsubscript`/`\fbox` (written as
  formulas), accent commands (`\v{c}` → č, `\c{c}` → ç), `~`, `--`/`---`, quotes
  ``` ``..'' ``` and `,,..''`, `\%`, `\&`, `\_`, `\#`, `\$`, `\dots`.
- Tables: `tabular` (inside or outside `table`/`center`) with `l c r p{..} |`
  columns, `\hline`, `\cline`, `\multicolumn`, text, inline math and
  footnotes in cells, `\caption` (also in `longtable`). Rules are hand drawn,
  column widths follow the content, a table wider than the text wraps its
  `p`/text columns, then scales (reported when below 60 %), and a table is
  not split across pages unless it is taller than a page.
- Figures: `\includegraphics` becomes a hand-drawn empty frame with the file
  name and the caption.
- Display math: `\[..\]`, `equation`, `align`, `gather`, `multline`,
  `eqnarray`, `split`/`aligned` inside them (starred forms too); rows on
  `\\`, alignment at `&`, equation numbers and `\tag{..}` at the right
  margin (a tag too wide to share the line goes under the formula). A
  formula wider than the text is broken at top-level relations, then at
  top-level `+`/`-` (never inside braces, fractions, roots or delimiters,
  nor between a command and its arguments; continuation lines are indented
  and start with the operator), and only then scaled; scaling below the
  readable minimum is reported as `scaled`. Long inline formulas may break
  across lines.

Formulas: what matplotlib mathtext can lay out, plus MathWriting-style
LaTeX (`\le`, `\ge`, `\ne`, `\mathcal`, `\\` as set minus, `\sqrt[]`) and
matrices (`matrix`, `pmatrix`, `bmatrix`, `cases`, …), which are rebuilt from
stacked fractions with evenly spaced rows; `\boxed` (hand-drawn box),
`\cancel`/`\bcancel`/`\xcancel` (strike over the ink), `\underbrace`/
`\overbrace` with labels, `\underline`, `\text`/`\mathrm`/`\operatorname`,
`\dfrac`/`\tfrac`, `\limits`, spacing commands; `\displaystyle` is ignored. On
all 15,674 labels of MathWriting's `valid` split the engine lays out 100 %
(`python scripts/mathtext_support.py --limit 0`).

## Your own handwriting

### Option 1: From existing handwritten notes (`deepcursive style add`)

```bash
.venv/bin/deepcursive style add biljeske.pdf --name moj-stil
```

Accepts reMarkable PDF exports, `.rm`, `.rmdoc`, InkML, or Xournal++ `.xopp`.
Cuts lines, stores the text style and writes `profile.json` (see below), then
prints what the style has, what it lacks and what that gives.
`--prepare-glyphs` also generates and judge-verifies Scrawler formula glyphs
now; otherwise the first `render --style moj-stil` does it (once, cached).

```bash
.venv/bin/deepcursive render notes.md -o notes.pdf --style moj-stil -v
.venv/bin/deepcursive style show moj-stil            # what the style has
.venv/bin/deepcursive style show moj-stil --symbols-reviewed yes   # own symbols checked
```

`render --style NAME` for a style with a profile chooses glyphs by itself:
own symbols (only when present and reviewed) → Scrawler glyphs in the
writer's hand (judge-verified, cached) → the generic hand. Slant, body size
and word gap come from the profile unless `--slant`/`--layout` are given;
`--glyph-source bank|scrawler` and `--scrawler-ref` still win. `-v` prints
how many glyphs came from which source; `--strict` fails when an explicitly
requested source could not work (automatic fallbacks are printed as notes).
Styles without `profile.json` render exactly as before.

`profile.json` (version 1):

| Key | Contents |
|---|---|
| `version`, `name`, `created`, `updated`, `sources`, `lines` | identity and input |
| `text_style` | `present`, `reference_lines`, `fine_tuned`, `diacritics` |
| `glyph_reference` | line Scrawler reads the hand from: `line_id`, `text`, `distinct_letters`, `chosen_by` (`transcription` or `shape`), `file` (`glyph_ref.npy`), `points` |
| `own_symbols` | `present`, `symbols`, `variants`, `reviewed` (+ `bank_id`; a changed bank is unreviewed again) |
| `scrawler_glyphs` | `status` (`not_prepared`, `partial`, `ready`, `unavailable`, `no_reference`), `cache` (fingerprint under `cache/glyph-scrawler/`), `judge`, `weights`, `symbols`, `rejected`, `median_slant_deg`, `seconds_per_glyph` |
| `traits` | measured `slant_deg`, `x_height`, `word_gap`, `line_spacing` (in `unit`), ratios to the x-height, sample counts |
| `render` | defaults derived from `traits`: `slant`, `font_size`, `word_gap` |

### Option 2: Full symbol template on reMarkable (`template` + `build-style`)

To write every symbol directly in your own hand without a neural generator,
fill in the template on the reMarkable once (about an hour) and build a
*style pack* from it:

```bash
deepcursive template -o template.pdf          # also writes template.json
# copy template.pdf to the tablet, write every symbol 8 times with the black
# Fineliner, export as PDF
deepcursive build-style filled.pdf --template template.json --name me
deepcursive styles                            # installed packs
render notes.md -o notes.pdf --style me --verbose
```

- **Template** (version 2): 14 pages of 445 × 594 pt, 178 symbols (letters,
  digits, `č ć š ž đ`, punctuation, Greek, operators, relations, logic,
  arrows, number sets, big operators) plus two optional rows for personal
  habits (slashed zero, one with a flag), 1440 cells. Write with the black
  **Fineliner**: the tablet exports it as stroked paths; some other pens come
  out as filled outlines that build-style cannot read.
  Every symbol has 8 cells with a faint baseline and x-height guide and a
  small typeset label; look-alikes are named (`small L`, `capital i`,
  `digit one`, `vertical bar`, `sum sign (big)` vs `capital Sigma`…). Rows
  are in a fixed order of importance (from how often the symbols occur in
  MathWriting labels and in Croatian text; no counts are shipped).
  `template.json` describes every cell (page, label, variant, box, baseline,
  x-height) and the registration marks.
- **build-style** reads the pen strokes of the export (opaque, not white:
  highlighter and white pen are ignored), finds the registration marks
  (corner and row squares, a page/template code with check bits at the
  bottom), so scaled, turned (90/180/270°), reordered or missing pages are
  handled, one damaged code mark is repaired, and a PDF from another
  template or an older template version is refused. Every stroke goes to
  the cell that holds most of its length (a stroke mostly outside the cells
  is stray; a dot or accent written over the top border stays with its
  letter); symbols are normalized exactly like the generic MathWriting
  symbols. The pack goes to `<data>/styles/NAME/` (`bank.npz`, `meta.json`,
  `report.json`, `variants.json`) and the report lists symbols found,
  variants per symbol, empty cells, suspicious cells (ink at the border,
  unusual stroke counts; cells with far too many strokes are left out) and
  strokes outside every cell.
- A thin pen may export below 0.8 pt: pass `--min-width` (e.g. `0.5`) to
  `build-style` and `extract`; build-style never takes the template's own
  0.25 pt lines, whatever the value.
- **render --style NAME** uses the pack and falls back to the generic hand
  per symbol; `--verbose` lists which glyphs came from where. Without the
  MathWriting data only the pack is used.

Strokes of any reMarkable export (e.g. to collect writing samples):

```bash
deepcursive extract notes.pdf -o notes.strokes.json [--words]
```

Points are in PDF points, origin top-left, `y` down, in writing order with
their width; template lines thinner than `--min-width` (0.8 pt), white and
translucent strokes are dropped. `--words` adds groups of consecutive strokes
that form words.

A personal style pack contains your handwriting: keep it out of public
repositories unless you mean to publish it.

## Python API

```python
import numpy as np
from deepcursive.engines.mathtext import MathtextEngine
from deepcursive.pdf import Page, write_pdf

engine = MathtextEngine()                     # generic hand from MathWriting
ink = engine.render(r"\frac{a}{\sqrt{b}}", np.random.default_rng(0))
# ink.strokes: list of (N, 2) arrays in em units, origin at the left end of
# the baseline, y down; ink.width / ink.height / ink.depth give the box.

size = 30.0                                    # points per em
strokes = [s * size + (40.0, 100.0) for s in ink.strokes]   # baseline at y=100
write_pdf("formula.pdf", [Page(strokes)])
```

Whole documents: `deepcursive.render.render_file("notes.md", "notes.pdf", seed=1)`
or `render_document(parse(text, "markdown"))`, which returns the pages, the PDF
bytes and a glyph coverage report.

## Development

```bash
.venv/bin/python -m pytest -q
DEEPCURSIVE_DATA=/nonexistent .venv/bin/python -m pytest -q
```

Unit tests use a tiny synthetic symbol bank and need no dataset; tests marked
`@pytest.mark.data` run only when MathWriting is found.

## Additional documentation

- [docs/mcp.md](mcp.md) — local MCP server (`deepcursive mcp` and `mcp-config`)
- [docs/remarkable-format.md](remarkable-format.md) — reMarkable v6 `.rm` / `.rmdoc` export format
- [docs/ink-formats.md](ink-formats.md) — supported digital ink input formats
- [docs/eval-judges.md](eval-judges.md) — formula recognizer judges and legibility evaluation
- [docs/v2-text.md](v2-text.md) — cursive text rendering notes
