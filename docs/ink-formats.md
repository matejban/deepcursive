# Digital Ink Input Formats (`deepcursive.inkio`)

DeepCursive accepts handwriting from multiple tablets and note-taking apps through a unified reader (`deepcursive.inkio.read_ink`), returning a `Document(pages -> InkPage -> InkStroke)`. All coordinates follow the project convention: `y` grows **downwards**, converted to PostScript points (`pt`, 1 in = 72 pt) whenever physical units or page dimensions are known.

Format detection is **content-based** (`detect_format`), not filename-extension-based.

---

## 1. Implemented Formats

| Format | Content Signature | Dependencies | Units & Channels | Notes |
|---|---|---|---|---|
| **reMarkable vector PDF** | `%PDF-` in first 1024 bytes | stdlib + `numpy` (`deepcursive.remarkable`) | `pt`, `(x, y)`, stroke width, color, alpha | Drops thin template grid lines (`min_width=0.8 pt` default), white pen, and translucent highlighter. |
| **reMarkable `.rm`** | `reMarkable .lines file, version=<N>` | v6: optional `rmscene` (`deepcursive[remarkable]`); v3/v5: built-in binary reader | `pt` (mapped from `1404x1872` screen), `(x, y)`, pressure, tool, color, layer | Skips hidden layers, erasers, and highlighters when `only_ink=True`. See `docs/remarkable-format.md`. |
| **reMarkable `.rmdoc`** | ZIP (`PK\x03\x04`) containing `.content` and/or `.rm` entries | optional `rmscene` for v6 pages | Same as `.rm`, multi-page ordered by `cPages.pages[].idx` (or legacy `pages`) | Skips pages marked `deleted`, reads `visibleName` from `.metadata`, respects `orientation: landscape`. |
| **W3C InkML 1.0** (`.inkml`, `.inkml.gz`) | XML (or gzipped XML) with root `<ink>` | stdlib (`xml.etree.ElementTree`, `gzip`) + `numpy` | `pt` when `units` is `pt`/`in`/`cm`/`mm`/`m`/`um`/`pc`; otherwise raw device units | Supports `<definitions>`, `<context>`, `<traceFormat>`, arbitrary channel ordering (`X`, `Y`, `T`/`time`, `F`/`pressure`), `orientation="-ve"`, `<brush>` / `<brushProperty>` (`color`, `width`, `transparency`), nested `<traceGroup>`, `<traceView traceDataRef="...">` (CROHME style), and W3C difference/repeat syntax (`!`, `'`, `"`, `*`, `?`). |
| **Xournal++ `.xopp`** (and `.xoj`) | Gzipped (or plain) XML with root `<xournal>` | stdlib (`xml.etree.ElementTree`, `gzip`) + `numpy` | `pt` (72 dpi, origin top-left, `y` down), `(x, y)`, base width, optional per-point pressure widths | Reads all pages and `<layer>` elements, parses RGBA hex and named colors, filters `highlighter` and `eraser` when `only_ink=True`. |

---

## 2. Researched Formats (Not Implemented Yet)

Per alpha1 scope, Wacom and Windows Ink are documented here for future implementation once requested.

### Wacom Universal Ink Model (`.uim`) and legacy WILL (`.will`)

- **Specification:** Publicly documented by Wacom under the Universal Ink Model (UIM v3.1.0). UIM uses a **RIFF** container (`RIFF....UINK`) wrapping **Protocol Buffers v3** payloads (stroke geometry, raw sensor channels, brush/style metadata) and **RDF/OWL2** semantic graphs. Legacy `.will` (WILL 2.0) files are ZIP archives containing protobuf section files (`sections/ink`, `sections/paths`, etc.).
- **Open-source Python library:** Wacom publishes the official [`universal-ink-library`](https://github.com/Wacom-Developer/universal-ink-library) on GitHub and PyPI under the **Apache License 2.0** (permissive, compatible with DeepCursive's MIT license).
- **What implementation would require:**
  1. Add an optional extra `wacom = ["universal-ink-library>=2.0"]` in `pyproject.toml` (imports `protobuf` transitively; keep optional to avoid bloating core dependencies).
  2. Extend `detect_format` to recognize `RIFF....UINK` (`.uim`) and ZIP archives containing WILL `sections/` (`.will`).
  3. Decode via `UIMDecoder.decode_from_bytes()` -> iterate `ink_model.strokes` (or `ink_model.sensor_data` for raw pen samples), map `x, y` (and optional `timestamp`, `pressure`) using `InputContext.sensor_context` resolution/units to `pt`, and wrap into `InkStroke` / `InkPage`.

### Microsoft Windows Ink Serialized Format (`.isf`)

- **Specification:** Publicly documented on Microsoft Learn (*Ink Serialized Format (ISF) Specification*) and covered by Microsoft's **Open Specification Promise (OSP)** (irrevocable patent non-assertion covenant, compatible with open-source MIT/GPL implementations).
- **Container & binary encoding:**
  - Raw ISF stream (`.isf`) or embedded inside a **Fortified GIF** (GIF89a Application Extension block containing the ISF payload) or Base64-encoded inside `.ink` / OneNote exports.
  - Tag-Length-Value stream using variable-length multi-byte unsigned integers, Huffman coding, and delta/second-difference prediction (`TAG_STROKE`, `TAG_METRIC_TABLE`, `TAG_TRANSFORM_TABLE`, `TAG_DRAWING_ATTRIBUTES_TABLE`).
  - Spatial coordinates use **HIMETRIC** units (`1 HIMETRIC = 0.01 mm = 72 / 2540 pt`, origin top-left, `y` downwards).
- **Python library ecosystem:** Microsoft provides **no official Python library** (native support is tied to Windows-only `.NET` `Microsoft.Ink` / WinRT `Windows.UI.Input.Inking`). There is no mature, maintained, permissively licensed Python ISF parser on PyPI.
- **What implementation would require:**
  1. Write a clean-room pure-Python binary parser against the public Microsoft ISF specification (multi-byte uint reader, Huffman tables, delta/Gorilla-style predictor decoding for X/Y/pressure packet streams, metric/transform table resolution, and HIMETRIC -> `pt` conversion).
  2. Add optional Fortified GIF extraction (scan GIF89a `0x21 0xFF` application extension blocks for ISF magic).
  3. Build synthetic/captured `.isf` fixtures on Windows to validate every compression mode before enabling in `inkio`.

---

## 3. Public Sample Dataset: CROHME 2023

Used locally under `data/crohme/` (gitignored; **never committed to this repository**) to validate `deepcursive.inkio` and `deepcursive style add` on real third-party handwriting with writer IDs.

- **Source:** ICDAR 2023 CROHME (*Competition on Recognition of Handwritten Mathematical Expressions*), Zenodo record [8428035](https://zenodo.org/records/8428035) (DOI: `10.5281/zenodo.8428034`), direct public download without registration (`CROHME23.zip`, 1.73 GiB).
- **License:** **CC BY-NC-SA 3.0** (non-commercial, attribution, share-alike). No CROHME files or styles derived from CROHME may be shipped under DeepCursive's MIT code license.
- **Contents of `CROHME23.zip`:**
  - Total `.inkml` files in archive: **164,287** (17,225 human-written + 147,062 artificial).
  - Extracted human-written splits under `data/crohme/TC11_CROHME23/INKML/` (**17,225 `.inkml` files**):
    - `train/CROHME2019`: 10,979 files (524 unique writers)
    - `train/CROHME2023_train`: 1,045 files (58 unique writers)
    - `val/CROHME2016_test`: 1,147 files (50 unique writers)
    - `val/CROHME2023_val`: 555 files (37 unique writers)
    - `test/CROHME2019_test`: 1,199 files (80 unique writers)
    - `test/CROHME2023_test`: 2,300 files (112 unique writers)
  - Across all 17,225 human `.inkml` files: **13,564 files** carry a non-empty `<annotation type="writer">` tag covering **808 unique writer IDs** (e.g., `User002`: 226 expressions, `User001`: 182, `J025`: 98, `User035`: 86, `J023`: 85).
  - Format features exercised: top-level `<trace id="...">`, nested `<traceGroup>` with `<annotation type="truth">` and `<traceView traceDataRef="...">`, unitless coordinates, and document annotations (`UI`, `writer`, `truth`, `copyright`).
