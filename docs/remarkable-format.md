# reMarkable v6 (`.rm`) and `.rmdoc` Format Notes

This document summarizes what DeepCursive uses to export editable vector ink for the **reMarkable 2** tablet, citing the exact source for every verified fact and explicitly flagging assumptions that cannot be confirmed without a physical tablet.

## Sources

| Source | License | Role in this research |
|---|---|---|
| [`ricklupton/rmscene`](https://github.com/ricklupton/rmscene) (v0.6.1 installed; v0.8.0 inspected) | MIT | Primary reference for v6 `.rm` binary block framing, tag types, CRDT sequences, `Line`/`Point` serialization, and real tablet `.rm` test fixtures (`tests/data/`). |
| [`ricklupton/rmc`](https://github.com/ricklupton/rmc) (v0.3.0 installed) | MIT | Reference for `.rm` -> SVG rendering (`exporters/svg.py`, `exporters/writing_tools.py`) and real tablet `.rm` fixtures (`tests/rm/page_limits.rm`, `pen_size_test.strokes.rm`, `dot.stroke.rm`). |
| [`Seb-sti1/rmdocs`](https://github.com/Seb-sti1/rmdocs) | MIT | Real tablet `.rmdoc` fixtures (`tests/input/Tools.rmdoc`, `Template grid small.rmdoc`) inspected for archive layout, `.content` v2 (`cPages`), `.metadata`, and Fineliner v2 stroke values. |
| [`drawj2d` reMarkable wiki](https://sourceforge.net/p/drawj2d/wiki/reMarkable/) | GPL/open docs | Documentation of `.rmdoc` upload methods (USB web interface, reMarkable desktop app, `rmapi`) and reMarkable 2 physical screen size (~157 x 209 mm). |
| [`thagvall/rmink`](https://github.com/thagvall/rmink) | AGPL-3.0 | Read-only cross-check of `.rmdoc` JSON schema and `docs/device-acceptance.md` (which records successful reMarkable 2 opening, erasing, lasso, and stroke widths for `rmscene`-generated v6 `.rmdoc`). **No code was copied.** |

---

## 1. `.rm` v6 Binary Format

Verified directly from `rmscene` (`tagged_block_common.py`, `tagged_block_writer.py`, `scene_stream.py`) and real tablet fixtures (`With_SceneInfo_Block.rm`, `dot.stroke.rm`, `Template grid small.rmdoc`):

- **File header**: exact 43-byte ASCII string:
  ```
  b"reMarkable .lines file, version=6          "
  ```
  (10 trailing spaces).
- **Top-level block header**: `uint32` payload length, `uint8` `0`, `uint8` `min_version`, `uint8` `current_version`, `uint8` `block_type` (all little-endian).
- **Tagged fields inside blocks**: varuint `(index << 4) | tag_type` where `TagType` is `Byte1=0x1`, `Byte4=0x4`, `Byte8=0x8`, `Length4=0xC`, `ID=0xF`.
- **CRDT identifiers (`CrdtId(part1: uint8, part2: varuint)`)**:
  - `CrdtId(0, 0)`: end marker / null sentinel.
  - `CrdtId(0, 1)`: scene tree root (`ROOT_ID`).
  - `CrdtId(0, 11)`: default first layer node (`Layer 1` on tablet; labeled `"DeepCursive"` by DeepCursive).
  - `CrdtId(0, 12)`: LWW timestamp for the first layer's label.
  - `CrdtId(0, 13)`: sequence item ID attaching the first layer to `ROOT_ID`.
  - `CrdtId(1, 15 + i)`: stroke items authored by author `1`. Each stroke's `left_id` points to the previous stroke's `item_id` (first stroke has `left_id = CrdtId(0, 0)`), and `right_id = CrdtId(0, 0)`. `rmscene.crdt_sequence.toposort_items` reconstructs exact writing order from this chain.
- **Block sequence written per page** (matching `Template grid small.rmdoc` and `With_SceneInfo_Block.rm`):
  1. `AuthorIdsBlock` (`0x09`): maps author ID `1` to a 16-byte UUID (stored little-endian via `UUID.bytes_le`).
  2. `MigrationInfoBlock` (`0x00`): `migration_id = CrdtId(1, 1)`, `is_device = True`, `_unknown = False`.
  3. `PageInfoBlock` (`0x0A`): `loads_count = 1`, `merges_count = 0`, `text_chars_count = 0`, `text_lines_count = 0`, `type_folio_use_count = 0`.
  4. `SceneInfo` (`0x0D`): `current_layer = LwwValue((0, 0), (0, 11))`, `background_visible = True`, `root_document_visible = True`.
     - **Version note (`rmscene` 0.6 vs 0.7+/0.8+)**: `rmscene 0.7.0` added a 4th field `paper_size: Optional[tuple[int, int]]` (tag 5, two `uint32` values `(1404, 1872)` observed in `Tools.rmdoc` `SceneInfo.extra_data`). In `rmscene 0.8.0`, `paper_size` has no default value in the dataclass constructor, whereas `rmscene 0.6.1` (required by `rmc 0.3.0`) does not accept `paper_size`. `deepcursive.rm` inspects `dataclasses.fields(SceneInfo)` and passes `paper_size=(1404, 1872)` when supported.
  5. `SceneTreeBlock` (`0x01`): declares layer node `tree_id = CrdtId(0, 11)`, `node_id = CrdtId(0, 0)`, `is_update = True`, `parent_id = CrdtId(0, 1)`.
  6. `TreeNodeBlock` (`0x02`) for `CrdtId(0, 1)` (root group, empty label, visible).
  7. `TreeNodeBlock` (`0x02`) for `CrdtId(0, 11)` (layer group, label `"DeepCursive"`, visible).
  8. `SceneGroupItemBlock` (`0x04`): attaches `CrdtId(0, 11)` into root `CrdtId(0, 1)` with `item_id = CrdtId(0, 13)`.
  9. Zero or more `SceneLineItemBlock` (`0x05`, `ITEM_TYPE = 0x03`, block version `(2, 2)`): one per stroke, `parent_id = CrdtId(0, 11)`.

---

## 2. Coordinate System & Scale

Verified from `rmc/tests/rm/page_limits.rm` and `rmc/exporters/svg.py`:

- **reMarkable 2 screen**: `1404 x 1872` pixels, marketed as `226 dpi` (physical display ~157 x 209.5 mm per `drawj2d` wiki, ~227.1 dpi).
- **v6 origin**: **top-center** of the page:
  - `x` increases rightwards from `-702` (left edge) to `+702` (right edge). Measured extent in real tablet fixture `page_limits.rm`: `x in [-702.00, 701.00]`.
  - `y` increases downwards from `0` (top edge) to `1872` (bottom edge). Measured extent in `page_limits.rm`: `y in [-0.02, 1871.08]`.
- **DeepCursive renderer page (`src/deepcursive/pdf.py`)**:
  - `445.0 x 594.0 pt`, origin **top-left**, `y` downwards.
  - Derived from a real reMarkable 2 PDF export where `1404 x 1872 px` (= `27 x 36` squares of `52 px`) is exported into a `445 x 594 pt` MediaBox (`GRID_PITCH = 16.49 pt`, `STROKE_WIDTH = 1.27 pt`).
- **Conversion formulas used in `deepcursive.rm`**:
  ```
  x_rm = x_pt * (1404.0 / page_width) - 702.0
  y_rm = y_pt * (1872.0 / page_height)
  ```
  and exact inverse:
  ```
  x_pt = (x_rm + 702.0) * (page_width / 1404.0)
  y_pt = y_rm * (page_height / 1872.0)
  ```
  Why page-exact mapping rather than nominal `226 / 72`:
  - Maps the full `[0, 445] x [0, 594]` page cleanly onto `[-702, +702] x [0, 1872]` with zero border gap.
  - Keeps DeepCursive's `16.49 pt` baselines aligned to reMarkable's `52 px` small-grid template (`16.49 * 1872 / 594 = 51.97 px`, ~1 px total drift across 34 rows, vs ~8 px drift under `226 / 72`).
  - Maps `1.27 pt` pen width to `4.00 px` (exact Fineliner Medium preset).
  - Note on comparing with `rmc`: `rmc/exporters/svg.py` scales `.rm` pixels by `72 / 226`, producing a `447.29 x 596.39 pt` page (+0.51% in x, +0.40% in y relative to reMarkable's `445 x 594 pt` PDF export). In normalized page coordinates `(u, v) in [0, 1]^2`, `rmc` SVG output and DeepCursive PDF output match directly.

---

## 3. Pen Tool, Stroke Width, and Point Attributes

Verified from `rmscene` (`scene_items.py`, `scene_stream.py`) and real tablet fixtures `rmc/tests/rm/pen_size_test.strokes.rm` and `Seb-sti1/rmdocs/tests/input/Template grid small.rmdoc`:

- **Tool**: `Pen.FINELINER_2` (`17`) — constant-width ink pen used by reMarkable firmware 3.x (unaffected by pressure or tilt).
- **Color**: `PenColor.BLACK` (`0`).
- **Line metadata**: `starting_length = 0.0`, `move_id = None`.
- **Fineliner v2 presets observed in real tablet files**:
  - Thin: `thickness_scale = 1.0`, `Point.width = 8` (`2.0 px * 4`)
  - Medium: `thickness_scale = 2.0`, `Point.width = 16` (`4.0 px * 4` -> ~`1.27 pt` in PDF export)
  - Thick: `thickness_scale = 3.0`, `Point.width = 24` (`6.0 px * 4`)
- **v2 `Point` binary record (14 bytes)**:
  - `x: float32`, `y: float32`
  - `speed: uint16` (stored as `4 * v1_speed`; real Fineliner values observed `0..24`)
  - `width: uint16` (stored as `round(width_px * 4)`)
  - `direction: uint8` (`0..255` mapping `0..2*pi`)
  - `pressure: uint8` (`0..255`; real Fineliner values observed `2..212`)
- **Constant point values written by DeepCursive**:
  - `speed = 4` (steady low speed, `1.0` in v1 units; non-zero, safely inside `uint16`).
  - `direction = 0` (Fineliner is rotationally symmetric).
  - `width = round(stroke_width_px * 4)` (`16` for default `1.27 pt`, matching real Fineliner Medium).
  - `pressure = 128` (mid-range 50% pressure, well away from 0).
  - `thickness_scale = round(stroke_width_px / 2.0, 2)` (`2.0` for default `1.27 pt`).
  - Note: `rmc/exporters/writing_tools.py` draws `Fineliner` with `thickness_scale * 1.8 * (72/226) = 1.147 pt` for `thickness_scale = 2.0` (about 10% thinner than reMarkable's own `1.27 pt` PDF export because `rmc` uses multiplier `1.8` instead of `2.0`).
- **Single-point strokes (dots)**: DeepCursive emits 1-point strokes for dots on `i`, periods, `\cdot`, etc. Because real `.rm` files never contain 1-point strokes (every inspected stroke has `>= 2` points) and SVG `<polyline>` requires `>= 2` points to form a segment, `deepcursive.rm` expands a 1-point stroke `(x, y)` into two points `[(x_rm, y_rm), (x_rm + 0.05, y_rm)]` (`0.05 px` ≈ `0.016 pt`).

---

## 4. `.rmdoc` Archive Structure

Verified against real tablet exports `Tools.rmdoc` and `Template grid small.rmdoc` from `Seb-sti1/rmdocs` (MIT), cross-checked with `drawj2d` wiki and `rmink` (AGPL-3.0, read-only):

A `.rmdoc` file is a standard ZIP archive (`ZIP_DEFLATED`) with top-level entries named after a random UUIDv4 `<doc_uuid>`:

```
<doc_uuid>.content
<doc_uuid>.metadata
<doc_uuid>/<page_uuid_1>.rm
<doc_uuid>/<page_uuid_2>.rm
...
```

- **`<doc_uuid>.content`** (JSON, `formatVersion: 2`, `fileType: "notebook"`):
  - `cPages.pages`: ordered list of page objects `{ "id": "<page_uuid>", "idx": { "timestamp": "1:2", "value": "ba" }, "template": { "timestamp": "1:2", "value": "Blank" } }`. Page order keys `idx.value` use lexicographically increasing fractional strings (`"ba"`, `"bb"`, `"bc"`, ...). When `--grid` is passed, `template.value` is set to `"P Grid small"` (observed directly in `Template grid small.rmdoc`). Reusing the single stamp `"1:2"` across all pages and `lastOpened` has not yet been confirmed on a physical device.
  - `cPages.lastOpened`: `{ "timestamp": "1:2", "value": "<first_page_uuid>" }` (same stamp; not yet confirmed on a device).
  - `cPages.original`: `{ "timestamp": "0:0", "value": -1 }`.
  - `cPages.uuids`: `[{ "first": "<author_uuid>", "second": 1 }]`.
  - Canvas/view fields observed in real `.content`: `orientation: "portrait"`, `customZoomPageWidth: 1404`, `customZoomPageHeight: 1872`, `customZoomCenterX: 0`, `customZoomCenterY: 936`, `customZoomScale: 1`, `customZoomOrientation: "portrait"`, `coverPageNumber: -1`, `margins: 125`, `lineHeight: -1`, `textScale: 1`, `textAlignment: "justify"`, `zoomMode: "bestFit"`, `pageCount`, `sizeInBytes` (written as the string sum of `.rm` byte sizes only; whether firmware expects other archive entries included has not yet been confirmed on a device), `extraMetadata` selecting `Finelinerv2` / `Black` / size `"2"`.
- **`<doc_uuid>.metadata`** (JSON):
  - `type`: `"DocumentType"`
  - `visibleName`: document title shown on tablet (defaults to output file stem)
  - `createdTime`, `lastModified`, `lastOpened`: Unix epoch milliseconds as strings
  - `lastOpenedPage`: `0`
  - `parent`: `""` (root of *My Files*)
  - `pinned`: `false`
- **`.pagedata`**: legacy firmware 2.x plaintext template list. Real firmware 3.x `.rmdoc` exports (`Tools.rmdoc`, `Template grid small.rmdoc`) omit `.pagedata` because templates are stored per page in `cPages.pages[].template`. DeepCursive therefore omits `.pagedata`.

---

## 5. Assumptions & What Cannot Be Verified Without a Tablet

### Verified locally (without a tablet)
- Binary `.rm` v6 round-trip via `rmscene.read_blocks` / `rmscene.read_tree`: all strokes, point coordinates (within `< 0.001 pt` for multi-point strokes, and `~0.016 pt` for the synthetic second point of expanded 1-point dots from `DOT_OFFSET_PX = 0.05 px` — all within the `< 0.05 pt` tolerance checked by tests), writing order, tool (`FINELINER_2`), color (`BLACK`), `thickness_scale` (`2.0`), `Point.width` (`16`), and layer name (`"DeepCursive"`) survive untouched.
- Geometry comparison via `rmc` (`rmc.exporters.svg.tree_to_svg`) against DeepCursive's own PDF streams: bounding boxes and sampled stroke points match the PDF output after accounting for the known `226 dpi` vs `445 x 594 pt` scale factor (0.40–0.51%).
- `.rmdoc` ZIP structure and `.content`/`.metadata` JSON fields match real MIT-licensed firmware 3.x `.rmdoc` exports (`Tools.rmdoc`, `Template grid small.rmdoc`) and `Seb-sti1/rmdocs` parser expectations.

### Assumed / unverified until tested on a physical reMarkable tablet
1. **Firmware import acceptance**: whether the owner's current reMarkable firmware version accepts the generated `.rmdoc` cleanly via the USB web interface (`http://10.11.99.1`) and/or the reMarkable desktop app without missing optional fields (such as `<page_uuid>-metadata.json` or thumbnails, which `Tools.rmdoc` and `Template grid small.rmdoc` also omit).
2. **`cPages` stamps and `sizeInBytes`**: whether reusing the same `"1:2"` timestamp across all pages and `lastOpened`, and reporting `sizeInBytes` as the sum of `.rm` payloads only, are accepted without side effects on the tablet and during cloud sync.
3. **Interactive editing (eraser, selection/lasso, move, undo)**: whether strokes with constant `speed=4`, `direction=0`, `pressure=128` behave identically to stylus-drawn strokes when erased, lasso-selected, moved, scaled, or recolored on-device.
4. **Visual stroke thickness & dot rendering**: whether `thickness_scale=2.0` with `Point.width=16` visually matches `1.27 pt` on the e-ink screen, and whether expanded 2-point dots (`0.05 px` offset) render cleanly for `i`-dots, periods, and `\cdot`.
5. **Scale & grid alignment**: whether pages appear at the exact intended physical scale on reMarkable 2 and whether `--grid` (`"P Grid small"`) aligns with baselines on the owner's firmware (and whether other models such as reMarkable Paper Pro need a different canvas size / `paper_size`).
6. **Multi-page navigation & cloud sync**: whether page turning, thumbnail generation on device, and cloud sync to the desktop/mobile app work without glitches.
7. **`SceneInfo.paper_size` omission under `rmscene 0.6.1`**: `rmscene 0.6.1` does not serialize tag 5 (`paper_size`) in `SceneInfo`, whereas firmware 3.14+ writes it (and `rmscene >= 0.7` supports it). Older firmware 3.4 files (`With_SceneInfo_Block.rm`) work without `paper_size`, and `rmink` confirmed reMarkable 2 acceptance, but exact behavior on the owner's firmware with `rmscene 0.6.1` vs `0.8.0` must be verified on device.
