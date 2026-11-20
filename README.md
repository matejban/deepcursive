# DeepCursive

Turn markdown or LaTeX lecture notes into **handwritten notes with formulas**,
as a vector PDF for the reMarkable tablet.

This is the training-free proof of concept ("track A"):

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
  reMarkable export.

A per-document seed fixes the "hand" (which variants of each symbol are used,
chosen to be mutually similar) and all imperfections (baseline wave, slant,
size/rotation jitter). The same seed gives a byte-identical PDF.

## Quick start

Requirements: Python ≥ 3.11 with `numpy` and `matplotlib` (`pytest` for the
tests). The MathWriting dataset is needed for rendering (the generic hand is
built from it on first use).

```bash
python -m venv .venv && .venv/bin/pip install -e ".[dev]"
.venv/bin/python scripts/download_mathwriting.py      # ~2.9 GB into data/
.venv/bin/render examples/primjer.md -o outputs/primjer-md.pdf --verbose
.venv/bin/render examples/primjer.tex -o outputs/primjer-tex.pdf --seed 3 --grid
```

`DEEPCURSIVE_DATA=/path/to/data` points to a dataset elsewhere (the directory
that contains `mathwriting-2024/`). Without installing the package:
`PYTHONPATH=src python -m deepcursive.cli render INPUT -o OUT.pdf`.

```
render INPUT -o OUT.pdf [--engine mathtext|model] [--seed N] [--grid] [--verbose]
deepcursive render INPUT -o OUT.pdf ...
```

- `INPUT` is `.md` or `.tex` (chosen by extension).
- `--engine model` uses a neural formula engine when it is installed and
  falls back to `mathtext` (with a warning) when it is not; formulas the model
  refuses are done by mathtext.
- `--grid` draws the squared paper faintly; `--verbose` reports pages, how
  every glyph was produced (dataset symbol, substitute, composed, procedural,
  font outline) and formulas that needed a fallback.

### Supported input

Markdown: `#`/`##`/`###` headings, paragraphs, `-`/`*`/`1.` lists (nested),
inline `$...$` and `\(...\)`, display `$$...$$` and `\[...\]`, fenced code,
`---`; `**bold**`/`*italic*` markers are dropped, `` `code` `` is written literally.

LaTeX: the preamble is ignored (`\title` + `\maketitle` become a heading),
`\section`/`\subsection`/`\subsubsection`, paragraphs, `$...$`, `\(...\)`,
`\[...\]`, `equation`/`align`/`gather` (one formula per row),
`itemize`/`enumerate`, `verbatim`, text commands and accent commands
(`\v{c}` → č).

Formulas: what matplotlib mathtext can lay out, plus MathWriting-style
LaTeX (`\le`, `\ge`, `\ne`, `\mathcal`, `\\` as set minus, `\sqrt[]`) and
matrices (`matrix`, `pmatrix`, `bmatrix`, `cases`, …), which are rebuilt from
stacked fractions. On the first 2,000 labels of MathWriting's `valid` split
the engine lays out 100 % (`python scripts/mathtext_support.py`).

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
```

Unit tests use a tiny synthetic symbol bank and need no dataset; tests marked
`@pytest.mark.data` run only when MathWriting is found.

## Data and licensing

The MathWriting dataset is licensed **CC BY-NC-SA 4.0** (non-commercial,
share-alike). It is never part of this repository: it is downloaded into the
local data directory, and the symbol bank built from it (the *generic style
pack*, cached under `<data>/styles/`) is a derived work of the dataset. Style
packs and any model weights derived from MathWriting are **not** covered by
the license of this code; they may only be used and shared under
CC BY-NC-SA 4.0, with attribution to Google's MathWriting, for non-commercial
purposes.

The code license has not been chosen yet.
