"""Native reMarkable v6 (``.rm``) and ``.rmdoc`` notebook exporter.

Converts DeepCursive :class:`~deepcursive.pdf.Page` stroke lists into editable
reMarkable v6 pen strokes (Fineliner v2, black, constant width) packaged either
as a single-page ``.rm`` file or a multi-page ``.rmdoc`` ZIP archive.

``rmscene`` is an optional dependency (``pip install 'deepcursive[remarkable]'``)
and is imported lazily so PDF rendering works without it.
"""

from __future__ import annotations

import dataclasses
import io
import json
import time
import zipfile
from collections.abc import Iterator, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

import numpy as np

from .pdf import PAGE_HEIGHT, PAGE_WIDTH, STROKE_WIDTH, Page

#: reMarkable 2 screen dimensions in pixels (v6 canvas: x in [-702, +702], y in [0, 1872]).
RM_WIDTH = 1404
RM_HEIGHT = 1872

#: reMarkable Paper Pro screen dimensions in pixels (v6 canvas: x in [-810, +810], y in [0, 2160]).
RMPP_WIDTH = 1620
RMPP_HEIGHT = 2160

#: Default single layer name written into every exported page.
DEFAULT_LAYER_NAME = "DeepCursive"

#: Constant point attributes for Fineliner v2 (constant-width pen; speed/direction/pressure
#: do not vary Fineliner thickness, so steady mid-range values are stored).
DEFAULT_SPEED = 4        # uint16 (quarter-units; 4 == 1.0 in v1 units)
DEFAULT_DIRECTION = 0    # uint8 (0..255 mapping 0..2*pi)
DEFAULT_PRESSURE = 128   # uint8 (0..255; mid-range 50% pressure)

#: Small horizontal offset (px, ~0.016 pt) used to turn a 1-point stroke into a
#: non-degenerate 2-point segment so SVG viewers and the tablet render a dot.
DOT_OFFSET_PX = 0.05

#: Built-in reMarkable template names for blank and small squared paper (firmware 3.x).
TEMPLATE_BLANK = "Blank"
TEMPLATE_GRID = "P Grid small"

# Conventional CRDT IDs observed in real v6 single-layer pages.
_NULL_ID = (0, 0)
_ROOT_ID = (0, 1)
_LAYER_ID = (0, 11)
_LAYER_LABEL_TS = (0, 12)
_LAYER_ITEM_ID = (0, 13)
_FIRST_STROKE_COUNTER = 15


class RmSceneUnavailable(ImportError):
    """Raised when ``.rm`` / ``.rmdoc`` export is requested without ``rmscene`` installed."""


def require_rmscene() -> tuple[Any, Any, Any]:
    """Lazily import and return ``(rmscene, rmscene.scene_items, CrdtSequenceItem)``."""
    try:
        import rmscene
        from rmscene import scene_items as si
        from rmscene.crdt_sequence import CrdtSequenceItem
    except ImportError as exc:
        raise RmSceneUnavailable(
            "reMarkable export requires the optional 'rmscene' package. "
            "Install it with: pip install 'deepcursive[remarkable]'"
        ) from exc
    return rmscene, si, CrdtSequenceItem


def pt_to_rm(
    pts: np.ndarray,
    *,
    page_width: float = PAGE_WIDTH,
    page_height: float = PAGE_HEIGHT,
    rm_width: float = RM_WIDTH,
    rm_height: float = RM_HEIGHT,
) -> np.ndarray:
    """Convert ``(N, 2)`` page points (origin top-left, ``y`` down) to v6 screen pixels.

    In v6 ``.rm`` files the origin is at the **top-center** of the page:
    ``x in [-rm_width / 2, +rm_width / 2]`` and ``y in [0, rm_height]``.
    """
    arr = np.asarray(pts, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise ValueError(f"expected (N, 2) coordinates, got shape {arr.shape}")
    out = np.empty_like(arr, dtype=np.float32)
    out[:, 0] = arr[:, 0] * (float(rm_width) / float(page_width)) - (float(rm_width) / 2.0)
    out[:, 1] = arr[:, 1] * (float(rm_height) / float(page_height))
    return out


def rm_to_pt(
    pts: np.ndarray,
    *,
    page_width: float = PAGE_WIDTH,
    page_height: float = PAGE_HEIGHT,
    rm_width: float = RM_WIDTH,
    rm_height: float = RM_HEIGHT,
) -> np.ndarray:
    """Inverse of :func:`pt_to_rm`: v6 screen pixels -> ``(N, 2)`` page points."""
    arr = np.asarray(pts, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise ValueError(f"expected (N, 2) coordinates, got shape {arr.shape}")
    out = np.empty_like(arr, dtype=np.float32)
    out[:, 0] = (arr[:, 0] + (float(rm_width) / 2.0)) * (float(page_width) / float(rm_width))
    out[:, 1] = arr[:, 1] * (float(page_height) / float(rm_height))
    return out


def stroke_width_to_rm(
    stroke_width: float = STROKE_WIDTH,
    *,
    page_height: float = PAGE_HEIGHT,
) -> tuple[float, int]:
    """Map a PDF stroke width (pt) to Fineliner v2 ``(thickness_scale, point_width)``.

    Real reMarkable 2 Fineliner v2 strokes store ``Point.width = round(width_px * 4)``
    alongside ``thickness_scale = width_px / 2`` (Thin: ``1.0`` / ``8``, Medium:
    ``2.0`` / ``16``, Thick: ``3.0`` / ``24``). The default PDF width ``1.27 pt``
    maps to ``4.00 px`` -> ``(2.0, 16)``.
    """
    width_px = float(stroke_width) * (RM_HEIGHT / float(page_height))
    point_width = max(1, min(65535, int(round(width_px * 4.0))))
    thickness_scale = max(0.1, round(width_px / 2.0, 2))
    return thickness_scale, point_width


def _make_scene_info(rmscene: Any, null_id: Any, layer_id: Any) -> Any:
    """Build a ``SceneInfo`` block compatible with both ``rmscene`` 0.6.x and 0.7+/0.8+."""
    fields = {f.name for f in dataclasses.fields(rmscene.SceneInfo)}
    kwargs: dict[str, Any] = {
        "current_layer": rmscene.LwwValue(null_id, layer_id),
        "background_visible": rmscene.LwwValue(null_id, True),
        "root_document_visible": rmscene.LwwValue(null_id, True),
    }
    if "paper_size" in fields:
        kwargs["paper_size"] = (RM_WIDTH, RM_HEIGHT)
    return rmscene.SceneInfo(**kwargs)


def _page_blocks(
    page: Page,
    *,
    width: float = PAGE_WIDTH,
    height: float = PAGE_HEIGHT,
    stroke_width: float = STROKE_WIDTH,
    layer_name: str = DEFAULT_LAYER_NAME,
    author_id: UUID | None = None,
) -> Iterator[Any]:
    """Yield the v6 ``rmscene`` blocks for a single :class:`Page`."""
    rmscene, si, CrdtSequenceItem = require_rmscene()
    CrdtId = rmscene.CrdtId
    LwwValue = rmscene.LwwValue

    null_id = CrdtId(*_NULL_ID)
    root_id = CrdtId(*_ROOT_ID)
    layer_id = CrdtId(*_LAYER_ID)
    layer_label_ts = CrdtId(*_LAYER_LABEL_TS)
    layer_item_id = CrdtId(*_LAYER_ITEM_ID)
    author_uuid = author_id if author_id is not None else uuid4()

    yield rmscene.AuthorIdsBlock(author_uuids={1: author_uuid})
    yield rmscene.MigrationInfoBlock(migration_id=CrdtId(1, 1), is_device=True)
    yield rmscene.PageInfoBlock(
        loads_count=1,
        merges_count=0,
        text_chars_count=0,
        text_lines_count=0,
    )
    yield _make_scene_info(rmscene, null_id, layer_id)
    yield rmscene.SceneTreeBlock(
        tree_id=layer_id,
        node_id=null_id,
        is_update=True,
        parent_id=root_id,
    )
    yield rmscene.TreeNodeBlock(si.Group(node_id=root_id))
    yield rmscene.TreeNodeBlock(
        si.Group(
            node_id=layer_id,
            label=LwwValue(layer_label_ts, layer_name),
            visible=LwwValue(null_id, True),
        )
    )
    yield rmscene.SceneGroupItemBlock(
        parent_id=root_id,
        item=CrdtSequenceItem(
            item_id=layer_item_id,
            left_id=null_id,
            right_id=null_id,
            deleted_length=0,
            value=layer_id,
        ),
    )

    thickness_scale, point_width = stroke_width_to_rm(stroke_width, page_height=height)
    left_id = null_id
    counter = _FIRST_STROKE_COUNTER
    for stroke in page.strokes:
        pts = np.asarray(stroke, dtype=np.float64)
        if pts.ndim != 2 or len(pts) == 0:
            continue
        rm_pts = pt_to_rm(pts, page_width=width, page_height=height)
        if len(rm_pts) == 1:
            dot_end = rm_pts[0].copy()
            dot_end[0] += DOT_OFFSET_PX
            rm_pts = np.vstack([rm_pts, dot_end])
        points = [
            si.Point(
                x=float(x),
                y=float(y),
                speed=DEFAULT_SPEED,
                direction=DEFAULT_DIRECTION,
                width=point_width,
                pressure=DEFAULT_PRESSURE,
            )
            for x, y in rm_pts.tolist()
        ]
        line = si.Line(
            color=si.PenColor.BLACK,
            tool=si.Pen.FINELINER_2,
            points=points,
            thickness_scale=thickness_scale,
            starting_length=0.0,
        )
        item_id = CrdtId(1, counter)
        yield rmscene.SceneLineItemBlock(
            parent_id=layer_id,
            item=CrdtSequenceItem(
                item_id=item_id,
                left_id=left_id,
                right_id=null_id,
                deleted_length=0,
                value=line,
            ),
        )
        left_id = item_id
        counter += 1


def render_rm_page(
    page: Page,
    *,
    width: float = PAGE_WIDTH,
    height: float = PAGE_HEIGHT,
    stroke_width: float = STROKE_WIDTH,
    layer_name: str = DEFAULT_LAYER_NAME,
    author_id: UUID | None = None,
) -> bytes:
    """Serialize one :class:`Page` of strokes to v6 ``.rm`` bytes."""
    rmscene, _, _ = require_rmscene()
    buf = io.BytesIO()
    rmscene.write_blocks(
        buf,
        _page_blocks(
            page,
            width=width,
            height=height,
            stroke_width=stroke_width,
            layer_name=layer_name,
            author_id=author_id,
        ),
    )
    return buf.getvalue()


def write_rm_page(path: str | Path, page: Page, **kwargs: Any) -> None:
    """Write one :class:`Page` of strokes to a v6 ``.rm`` file."""
    out = Path(path)
    if out.parent and not out.parent.exists():
        out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(render_rm_page(page, **kwargs))


def read_rm_page(
    data: bytes,
    *,
    page_width: float = PAGE_WIDTH,
    page_height: float = PAGE_HEIGHT,
) -> list[np.ndarray]:
    """Read v6 ``.rm`` bytes via ``rmscene`` and return strokes in DeepCursive points."""
    rmscene, si, _ = require_rmscene()
    tree = rmscene.read_tree(io.BytesIO(data))
    strokes: list[np.ndarray] = []
    for item in tree.walk():
        if isinstance(item, si.Line) and item.points:
            rm_pts = np.array([[p.x, p.y] for p in item.points], dtype=np.float32)
            strokes.append(rm_to_pt(rm_pts, page_width=page_width, page_height=page_height))
    return strokes


def _page_order_keys(count: int) -> list[str]:
    """Return ``count`` lexicographically increasing ``cPages`` ``idx`` keys (``ba``, ``bb``, ...).

    The leading character ranges ``'b'..'z'`` (25 values) and trailing characters
    range ``'a'..'z'`` (26 values), widening automatically above 650 pages.
    """
    if count <= 0:
        return []
    width = 2
    while 25 * (26 ** (width - 1)) < count:
        width += 1
    keys: list[str] = []
    for idx in range(count):
        rem = idx
        tail: list[str] = []
        for _ in range(width - 1):
            rem, digit = divmod(rem, 26)
            tail.append(chr(ord("a") + digit))
        keys.append(chr(ord("b") + rem) + "".join(reversed(tail)))
    return keys


def _build_content(
    page_ids: Sequence[str],
    *,
    author_uuid: UUID,
    size_bytes: int,
    template: str,
) -> dict[str, Any]:
    stamp = "1:2"
    pages_meta = [
        {
            "id": pid,
            "idx": {"timestamp": stamp, "value": key},
            "template": {"timestamp": stamp, "value": template},
        }
        for pid, key in zip(page_ids, _page_order_keys(len(page_ids)), strict=True)
    ]
    return {
        "cPages": {
            "lastOpened": {"timestamp": stamp, "value": page_ids[0] if page_ids else ""},
            "original": {"timestamp": "0:0", "value": -1},
            "pages": pages_meta,
            "uuids": [{"first": str(author_uuid), "second": 1}],
        },
        "coverPageNumber": -1,
        "customZoomCenterX": 0,
        "customZoomCenterY": RM_HEIGHT // 2,
        "customZoomOrientation": "portrait",
        "customZoomPageHeight": RM_HEIGHT,
        "customZoomPageWidth": RM_WIDTH,
        "customZoomScale": 1,
        "documentMetadata": {},
        "extraMetadata": {
            "LastFinelinerv2Color": "Black",
            "LastFinelinerv2Size": "2",
            "LastPen": "Finelinerv2",
            "LastTool": "Finelinerv2",
        },
        "fileType": "notebook",
        "fontName": "",
        "formatVersion": 2,
        "lineHeight": -1,
        "margins": 125,
        "orientation": "portrait",
        "pageCount": len(page_ids),
        "pageTags": [],
        "sizeInBytes": str(size_bytes),
        "tags": [],
        "textAlignment": "justify",
        "textScale": 1,
        "zoomMode": "bestFit",
    }


def _build_metadata(name: str, timestamp_ms: int) -> dict[str, Any]:
    ts = str(int(timestamp_ms))
    return {
        "createdTime": ts,
        "lastModified": ts,
        "lastOpened": ts,
        "lastOpenedPage": 0,
        "parent": "",
        "pinned": False,
        "type": "DocumentType",
        "visibleName": name,
    }


_ZIP_EPOCH_S = datetime(1980, 1, 1, tzinfo=timezone.utc).timestamp()
_ZIP_MAX_S = datetime(2107, 12, 31, 23, 59, 58, tzinfo=timezone.utc).timestamp()


def _zip_datetime(timestamp_ms: int) -> tuple[int, int, int, int, int, int]:
    """UTC ``ZipInfo.date_time`` derived from Unix ms, clamped to valid ZIP years (>= 1980)."""
    secs = timestamp_ms / 1000.0
    if secs <= _ZIP_EPOCH_S:
        return (1980, 1, 1, 0, 0, 0)
    if secs >= _ZIP_MAX_S:
        return (2107, 12, 31, 23, 59, 58)
    dt = datetime.fromtimestamp(secs, tz=timezone.utc)
    return (dt.year, dt.month, dt.day, dt.hour, dt.minute, dt.second)


def _write_zip_entry(
    zf: zipfile.ZipFile,
    arcname: str,
    data: bytes,
    date_time: tuple[int, int, int, int, int, int],
) -> None:
    info = zipfile.ZipInfo(arcname, date_time=date_time)
    info.compress_type = zipfile.ZIP_DEFLATED
    info.external_attr = 0o600 << 16
    zf.writestr(info, data)


def render_rmdoc(
    pages: Sequence[Page],
    *,
    name: str = "DeepCursive",
    width: float = PAGE_WIDTH,
    height: float = PAGE_HEIGHT,
    stroke_width: float = STROKE_WIDTH,
    grid: bool = False,
    layer_name: str = DEFAULT_LAYER_NAME,
    doc_id: str | None = None,
    page_ids: Sequence[str] | None = None,
    author_id: UUID | None = None,
    timestamp_ms: int | None = None,
) -> bytes:
    """Serialize pages of strokes into a multi-page ``.rmdoc`` ZIP archive.

    An empty ``pages`` sequence produces a single empty page, matching
    :func:`deepcursive.pdf.render_pdf`.
    """
    require_rmscene()
    page_list = list(pages) if pages else [Page()]
    doc_uuid = doc_id if doc_id is not None else str(uuid4())
    author_uuid = author_id if author_id is not None else uuid4()
    if page_ids is None:
        pids = [str(uuid4()) for _ in page_list]
    else:
        pids = list(page_ids)
        if len(pids) != len(page_list):
            raise ValueError(f"expected {len(page_list)} page_ids, got {len(pids)}")
    now_ms = int(time.time() * 1000) if timestamp_ms is None else int(timestamp_ms)

    rm_payloads = [
        render_rm_page(
            page,
            width=width,
            height=height,
            stroke_width=stroke_width,
            layer_name=layer_name,
            author_id=author_uuid,
        )
        for page in page_list
    ]
    total_size = sum(len(b) for b in rm_payloads)
    template = TEMPLATE_GRID if grid else TEMPLATE_BLANK
    content_json = json.dumps(
        _build_content(pids, author_uuid=author_uuid, size_bytes=total_size, template=template),
        indent=4,
    ).encode("utf-8")
    metadata_json = json.dumps(_build_metadata(name, now_ms), indent=4).encode("utf-8")

    date_time = _zip_datetime(now_ms)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        _write_zip_entry(zf, f"{doc_uuid}.content", content_json, date_time)
        _write_zip_entry(zf, f"{doc_uuid}.metadata", metadata_json, date_time)
        for pid, payload in zip(pids, rm_payloads, strict=True):
            _write_zip_entry(zf, f"{doc_uuid}/{pid}.rm", payload, date_time)
    return buf.getvalue()


def write_rmdoc(path: str | Path, pages: Sequence[Page], **kwargs: Any) -> None:
    """Write pages of strokes to a ``.rmdoc`` archive file."""
    out = Path(path)
    if out.parent and not out.parent.exists():
        out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(render_rmdoc(pages, **kwargs))


def write_cli_rmdoc(
    result: Any,
    primary_output: Path,
    rmdoc_path: Path | None,
    *,
    grid: bool = False,
) -> Path | None:
    """Write an additional ``--rmdoc`` archive for the CLI, skipping duplicates."""
    if rmdoc_path is None:
        return None
    if primary_output.suffix.lower() == ".rmdoc" and primary_output.resolve() == rmdoc_path.resolve():
        return None
    write_rmdoc(rmdoc_path, result.pages, name=rmdoc_path.stem, grid=grid)
    return rmdoc_path
