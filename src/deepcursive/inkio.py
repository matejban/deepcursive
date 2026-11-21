"""Unified digital-ink reader for multiple handwriting formats.

Supported formats (auto-detected by file content, not extension):

* **reMarkable vector PDF** (via :mod:`deepcursive.remarkable`);
* **reMarkable native ``.rm``** (v6 via optional ``rmscene``, plus legacy v3/v5)
  and **``.rmdoc``** multi-page ZIP archives;
* **W3C InkML 1.0** (``.inkml`` / gzipped InkML): ``<traceFormat>``,
  ``<channel>`` (``X``/``Y``/``T``/``F`` in any order, units, orientation),
  ``<brush>`` / ``<brushProperty>``, ``<context>``, ``<definitions>``,
  ``<traceGroup>``, ``<traceView>``, and relative/velocity/acceleration trace
  encoding — not restricted to Google MathWriting's subset;
* **Xournal++ ``.xopp``** (gzipped or plain XML ``<xournal>``, pages, layers,
  constant and pressure-varying ``width``, RGBA/named colors, tools).

All readers return a :class:`Document` containing :class:`InkPage` instances
with :class:`InkStroke` items (subclass of :class:`~deepcursive.remarkable.PenStroke`).
Coordinates use the project's convention: ``y`` grows **downwards**, converted
to points (``pt``) whenever physical units or page dimensions are known.
"""

from __future__ import annotations

import gzip
import io
import json
import math
import re
import struct
import xml.etree.ElementTree as ET
import zipfile
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .ink import Ink
from .pdf import PAGE_HEIGHT, PAGE_WIDTH
from .remarkable import (
    DEFAULT_MIN_WIDTH,
    DEFAULT_TOLERANCE,
    PdfError,
    PenStroke,
    read_pdf,
)
from .rm import RM_HEIGHT, RM_WIDTH, RmSceneUnavailable, require_rmscene, rm_to_pt


class InkFormatError(ValueError):
    """Raised when an input file cannot be identified or parsed as digital ink."""


# --------------------------------------------------------------------------
# Common data model
# --------------------------------------------------------------------------


@dataclass
class InkStroke(PenStroke):
    """A single pen stroke, extending :class:`~deepcursive.remarkable.PenStroke`.

    ``points`` is an ``(N, 2)`` ``float64`` array with ``y`` growing downwards.
    ``width`` is the nominal stroke width (in page units; ``pt`` when known).
    Optional per-point ``timestamps`` (seconds when units are known) and
    ``pressure`` arrays have shape ``(N,)`` when present.
    """

    timestamps: np.ndarray | None = None
    pressure: np.ndarray | None = None
    tool: str = "pen"
    group: str = ""
    annotations: dict[str, str] = field(default_factory=dict)

    def is_ink(self) -> bool:
        """True for visible, opaque writing strokes (not erasers or highlighters)."""
        if self.tool in ("eraser", "highlighter"):
            return False
        return super().is_ink()


@dataclass
class InkPage:
    """One page (or single-canvas InkML sample) of digital ink."""

    index: int
    width: float
    height: float
    strokes: list[InkStroke] = field(default_factory=list)
    unit: str = "pt"
    annotations: dict[str, str] = field(default_factory=dict)

    def pen_strokes(self, min_width: float | None = None) -> list[InkStroke]:
        """Visible writing strokes in order, optionally filtered by minimum width."""
        out = [s for s in self.strokes if s.is_ink()]
        if min_width is not None:
            out = [s for s in out if s.width >= min_width - 1e-9]
        return out


@dataclass
class Document:
    """A digital ink document: one or more :class:`InkPage` objects."""

    pages: list[InkPage]
    format: str
    source: str = ""
    annotations: dict[str, str] = field(default_factory=dict)

    @property
    def num_strokes(self) -> int:
        return sum(len(p.strokes) for p in self.pages)

    def all_strokes(self) -> list[InkStroke]:
        return [s for p in self.pages for s in p.strokes]

    def to_ink(self, page: int = 0) -> Ink:
        """Convert one page's writing strokes to a lightweight :class:`~deepcursive.ink.Ink`."""
        pg = self.pages[page]
        strokes = [s.points.astype(np.float32) for s in pg.pen_strokes()]
        ann = dict(self.annotations)
        ann.update(pg.annotations)
        return Ink(strokes=strokes, annotations=ann)


# --------------------------------------------------------------------------
# Format detection by content
# --------------------------------------------------------------------------

_RM_HEADER_PREFIX = b"reMarkable .lines file, version="
_XML_TAG_RE = re.compile(rb"<\s*([A-Za-z_][\w:.-]*)")


def _local_tag(tag: str) -> str:
    if "}" in tag:
        return tag.rsplit("}", 1)[1]
    if ":" in tag:
        return tag.rsplit(":", 1)[1]
    return tag


def _peek_xml_root_name(data: bytes) -> str | None:
    """Return the local name of the root XML element without parsing the full file."""
    head = data[:8192]
    if head.startswith(b"\xef\xbb\xbf"):
        head = head[3:]
    pos = 0
    n = len(head)
    while pos < n:
        while pos < n and head[pos] in b" \t\r\n":
            pos += 1
        if pos >= n or head[pos] != 0x3C:  # '<'
            return None
        if head.startswith(b"<?", pos):
            end = head.find(b"?>", pos + 2)
            if end < 0:
                return None
            pos = end + 2
        elif head.startswith(b"<!--", pos):
            end = head.find(b"-->", pos + 4)
            if end < 0:
                return None
            pos = end + 3
        elif head.startswith(b"<!DOCTYPE", pos) or head.startswith(b"<!doctype", pos):
            end = head.find(b">", pos + 9)
            if end < 0:
                return None
            pos = end + 1
        else:
            m = _XML_TAG_RE.match(head, pos)
            if not m:
                return None
            name = m.group(1).decode("ascii", errors="ignore")
            return _local_tag(name).lower()
    return None


def detect_format(data: bytes) -> str:
    """Detect the ink format from raw file bytes.

    Returns one of ``"pdf"``, ``"rm"``, ``"rmdoc"``, ``"inkml"``, ``"xopp"``.
    Raises :class:`InkFormatError` if the bytes do not match a supported format.
    """
    if not data:
        raise InkFormatError("empty input")
    if b"%PDF-" in data[:1024]:
        return "pdf"
    if data.startswith(_RM_HEADER_PREFIX):
        return "rm"
    if data[:4] in (b"PK\x03\x04", b"PK\x05\x06", b"PK\x07\x08"):
        try:
            with zipfile.ZipFile(io.BytesIO(data)) as zf:
                names = zf.namelist()
        except zipfile.BadZipFile as exc:
            raise InkFormatError(f"corrupt ZIP archive: {exc}") from None
        if any(n.endswith(".rm") or n.endswith(".content") for n in names):
            return "rmdoc"
        raise InkFormatError("ZIP archive is not a recognized .rmdoc notebook")
    if data[:2] == b"\x1f\x8b":
        try:
            xml_data = gzip.decompress(data)
        except OSError as exc:
            raise InkFormatError(f"corrupt gzip stream: {exc}") from None
        root = _peek_xml_root_name(xml_data)
        if root == "xournal":
            return "xopp"
        if root == "ink":
            return "inkml"
        raise InkFormatError(f"unsupported gzip XML root element: {root!r}")
    root = _peek_xml_root_name(data)
    if root == "ink":
        return "inkml"
    if root == "xournal":
        return "xopp"
    raise InkFormatError("unrecognized ink file format")


# --------------------------------------------------------------------------
# Color helpers
# --------------------------------------------------------------------------

_NAMED_COLORS: dict[str, tuple[float, float, float]] = {
    "black": (0.0, 0.0, 0.0),
    "white": (1.0, 1.0, 1.0),
    "red": (1.0, 0.0, 0.0),
    "green": (0.0, 0.5, 0.0),
    "lime": (0.0, 1.0, 0.0),
    "blue": (0.0, 0.0, 1.0),
    "yellow": (1.0, 1.0, 0.0),
    "cyan": (0.0, 1.0, 1.0),
    "magenta": (1.0, 0.0, 1.0),
    "orange": (1.0, 0.65, 0.0),
    "purple": (0.5, 0.0, 0.5),
    "pink": (1.0, 0.75, 0.8),
    "gray": (0.5, 0.5, 0.5),
    "grey": (0.5, 0.5, 0.5),
    "darkgray": (0.25, 0.25, 0.25),
    "lightgray": (0.75, 0.75, 0.75),
    "lightblue": (0.0, 0.75, 1.0),
    "lightgreen": (0.0, 0.75, 0.0),
    "brown": (0.65, 0.16, 0.16),
}


def _parse_color(raw: str | None) -> tuple[tuple[float, ...], float | None]:
    """Parse hex (``#RGB``, ``#RRGGBB``, ``#RRGGBBAA``) or named color.

    Returns ``(rgb_tuple, alpha_or_none)``.
    """
    if not raw:
        return (0.0, 0.0, 0.0), None
    s = raw.strip().lower()
    if s in _NAMED_COLORS:
        return _NAMED_COLORS[s], None
    if s.startswith("#"):
        h = s[1:]
        try:
            if len(h) == 3:
                return tuple(int(c * 2, 16) / 255.0 for c in h), None
            if len(h) == 6:
                return (
                    int(h[0:2], 16) / 255.0,
                    int(h[2:4], 16) / 255.0,
                    int(h[4:6], 16) / 255.0,
                ), None
            if len(h) == 8:
                return (
                    int(h[0:2], 16) / 255.0,
                    int(h[2:4], 16) / 255.0,
                    int(h[4:6], 16) / 255.0,
                ), int(h[6:8], 16) / 255.0
        except ValueError:
            pass
    return (0.0, 0.0, 0.0), None


# --------------------------------------------------------------------------
# Unit conversions (to points, 1 in = 72 pt)
# --------------------------------------------------------------------------

_LENGTH_TO_PT: dict[str, float] = {
    "pt": 1.0,
    "point": 1.0,
    "points": 1.0,
    "in": 72.0,
    "inch": 72.0,
    "inches": 72.0,
    "cm": 72.0 / 2.54,
    "mm": 72.0 / 25.4,
    "m": 72000.0 / 25.4,
    "um": 72.0 / 25400.0,
    "µm": 72.0 / 25400.0,
    "pc": 12.0,
}

_TIME_TO_SEC: dict[str, float] = {
    "s": 1.0,
    "sec": 1.0,
    "ms": 1e-3,
    "us": 1e-6,
    "µs": 1e-6,
    "ns": 1e-9,
    "min": 60.0,
}


# --------------------------------------------------------------------------
# 1. reMarkable vector PDF reader
# --------------------------------------------------------------------------


def read_pdf_ink(
    data: bytes,
    *,
    source: str = "",
    min_width: float | None = DEFAULT_MIN_WIDTH,
    only_ink: bool = True,
    tolerance: float = DEFAULT_TOLERANCE,
) -> Document:
    """Read a vector PDF (such as a reMarkable PDF export) into a :class:`Document`."""
    try:
        pdf_pages = read_pdf(data, tolerance=tolerance)
    except PdfError as exc:
        raise InkFormatError(f"invalid PDF: {exc}") from None

    pages: list[InkPage] = []
    for pg in pdf_pages:
        strokes: list[InkStroke] = []
        for s in pg.strokes:
            if min_width is not None and s.width < min_width - 1e-9:
                continue
            tool = "highlighter" if s.alpha < 0.9 else "pen"
            st = InkStroke(
                points=np.asarray(s.points, dtype=np.float64),
                width=float(s.width),
                color=tuple(s.color),
                closed=bool(s.closed),
                alpha=float(s.alpha),
                tool=tool,
            )
            if only_ink and not st.is_ink():
                continue
            strokes.append(st)
        pages.append(InkPage(index=pg.index, width=pg.width, height=pg.height, strokes=strokes, unit="pt"))
    return Document(pages=pages, format="pdf", source=source)


# --------------------------------------------------------------------------
# 2. reMarkable native .rm and .rmdoc readers
# --------------------------------------------------------------------------

_RM_COLOR_RGB: dict[int, tuple[float, float, float]] = {
    0: (0.0, 0.0, 0.0),        # BLACK
    1: (0.5, 0.5, 0.5),        # GRAY
    2: (1.0, 1.0, 1.0),        # WHITE
    3: (1.0, 0.92, 0.2),       # YELLOW
    4: (0.1, 0.6, 0.2),        # GREEN
    5: (1.0, 0.5, 0.7),        # PINK
    6: (0.1, 0.3, 0.8),        # BLUE
    7: (0.85, 0.15, 0.15),     # RED
    8: (0.4, 0.4, 0.4),        # GRAY_OVERLAP
    9: (1.0, 0.92, 0.2),       # HIGHLIGHT
    10: (0.1, 0.6, 0.2),       # GREEN_2
    11: (0.0, 0.75, 0.9),      # CYAN
    12: (0.8, 0.1, 0.8),       # MAGENTA
    13: (1.0, 0.92, 0.2),      # YELLOW_2
}

_RM_HIGHLIGHTER_TOOLS = {5, 18, 23}  # HIGHLIGHTER_1, HIGHLIGHTER_2, SHADER
_RM_ERASER_TOOLS = {6, 8}            # ERASER, ERASER_AREA


def _rm_tool_name(tool_val: int) -> str:
    if tool_val in _RM_ERASER_TOOLS:
        return "eraser"
    if tool_val in _RM_HIGHLIGHTER_TOOLS:
        return "highlighter"
    return "pen"


def _rm_version(data: bytes) -> int:
    m = re.match(rb"reMarkable \.lines file, version=(\d+)", data[:48])
    if not m:
        raise InkFormatError("invalid reMarkable .rm header")
    return int(m.group(1))


def _read_rm_legacy(
    data: bytes,
    version: int,
    *,
    page_index: int,
    page_width: float,
    page_height: float,
    only_ink: bool,
) -> InkPage:
    """Read legacy reMarkable v3/v5 binary ``.rm`` bytes without ``rmscene``."""
    # Legacy v3/v5 header is 43 bytes; coordinates are top-left [0, 1404] x [0, 1872].
    pos = 43
    if len(data) < pos + 4:
        raise InkFormatError("truncated legacy .rm file")
    (n_layers,) = struct.unpack_from("<i", data, pos)
    pos += 4
    sx = float(page_width) / RM_WIDTH
    sy = float(page_height) / RM_HEIGHT
    strokes: list[InkStroke] = []
    for li in range(max(0, n_layers)):
        if pos + 4 > len(data):
            raise InkFormatError("truncated legacy .rm layer")
        (n_lines,) = struct.unpack_from("<i", data, pos)
        pos += 4
        for _ in range(max(0, n_lines)):
            if version >= 5:
                fmt = "<iiifii"
                sz = struct.calcsize(fmt)
                if pos + sz > len(data):
                    raise InkFormatError("truncated legacy .rm stroke")
                brush, color_id, _unk1, brush_size, _unk2, n_pts = struct.unpack_from(fmt, data, pos)
            else:
                fmt = "<iiifi"
                sz = struct.calcsize(fmt)
                if pos + sz > len(data):
                    raise InkFormatError("truncated legacy .rm stroke")
                brush, color_id, _unk1, brush_size, n_pts = struct.unpack_from(fmt, data, pos)
            pos += sz
            pt_bytes = 24 * max(0, n_pts)
            if pos + pt_bytes > len(data):
                raise InkFormatError("truncated legacy .rm points")
            if n_pts > 0:
                arr = np.frombuffer(data, dtype="<f4", count=n_pts * 6, offset=pos).reshape(n_pts, 6)
                pts = np.empty((n_pts, 2), dtype=np.float64)
                pts[:, 0] = arr[:, 0] * sx
                pts[:, 1] = arr[:, 1] * sy
                pressure = arr[:, 5].astype(np.float64).copy()
                width_pt = float(brush_size) * sy
                tool = _rm_tool_name(brush)
                alpha = 0.4 if tool == "highlighter" else 1.0
                color = _RM_COLOR_RGB.get(color_id, (0.0, 0.0, 0.0))
                st = InkStroke(
                    points=pts,
                    width=max(width_pt, 0.1),
                    color=color,
                    alpha=alpha,
                    pressure=pressure,
                    tool=tool,
                    annotations={"layer": f"Layer {li + 1}"},
                )
                if not only_ink or st.is_ink():
                    strokes.append(st)
            pos += pt_bytes
    return InkPage(index=page_index, width=page_width, height=page_height, strokes=strokes, unit="pt")


def _walk_rm_lines(group: Any, si: Any, layer_name: str = "") -> list[tuple[Any, str]]:
    """Collect ``(Line, layer_name)`` pairs from an ``rmscene`` tree, skipping hidden groups."""
    out: list[tuple[Any, str]] = []
    if hasattr(group, "visible") and group.visible is not None and group.visible.value is False:
        return out
    label = layer_name
    if hasattr(group, "label") and group.label is not None and group.label.value:
        label = str(group.label.value)
    for child in group.children.values():
        if isinstance(child, si.Group):
            out.extend(_walk_rm_lines(child, si, label))
        elif isinstance(child, si.Line):
            out.append((child, label))
    return out


def _read_rm_v6_page(
    data: bytes,
    *,
    page_index: int = 0,
    page_width: float = PAGE_WIDTH,
    page_height: float = PAGE_HEIGHT,
    only_ink: bool = True,
) -> InkPage:
    rmscene, si, _ = require_rmscene()
    try:
        tree = rmscene.read_tree(io.BytesIO(data))
    except Exception as exc:
        raise InkFormatError(f"failed to parse .rm v6 data: {exc}") from None

    strokes: list[InkStroke] = []
    scale_y = float(page_height) / RM_HEIGHT
    for line, layer_label in _walk_rm_lines(tree.root, si):
        if not line.points:
            continue
        rm_pts = np.array([[p.x, p.y] for p in line.points], dtype=np.float64)
        pts = rm_to_pt(rm_pts, page_width=page_width, page_height=page_height).astype(np.float64)
        pressure = np.array([p.pressure / 255.0 for p in line.points], dtype=np.float64)

        tool_val = int(line.tool.value) if hasattr(line.tool, "value") else int(line.tool)
        color_val = int(line.color.value) if hasattr(line.color, "value") else int(line.color)
        tool = _rm_tool_name(tool_val)
        color = _RM_COLOR_RGB.get(color_val, (0.0, 0.0, 0.0))
        alpha = 0.4 if tool == "highlighter" or color_val == 9 else 1.0

        # Estimate stroke width in points from point widths (quarter-px) or thickness_scale.
        pw = [p.width for p in line.points if p.width > 0]
        if pw:
            width_px = float(np.median(pw)) / 4.0
        else:
            width_px = float(getattr(line, "thickness_scale", 2.0)) * 2.0
        width_pt = max(0.1, width_px * scale_y)

        ann: dict[str, str] = {}
        if layer_label:
            ann["layer"] = layer_label
        st = InkStroke(
            points=pts,
            width=width_pt,
            color=color,
            alpha=alpha,
            pressure=pressure,
            tool=tool,
            annotations=ann,
        )
        if only_ink and not st.is_ink():
            continue
        strokes.append(st)

    return InkPage(index=page_index, width=page_width, height=page_height, strokes=strokes, unit="pt")


def read_rm_ink(
    data: bytes,
    *,
    source: str = "",
    page_width: float = PAGE_WIDTH,
    page_height: float = PAGE_HEIGHT,
    only_ink: bool = True,
) -> Document:
    """Read a single-page reMarkable ``.rm`` binary file into a :class:`Document`."""
    version = _rm_version(data)
    if version >= 6:
        page = _read_rm_v6_page(
            data,
            page_index=0,
            page_width=page_width,
            page_height=page_height,
            only_ink=only_ink,
        )
    elif version in (3, 5):
        page = _read_rm_legacy(
            data,
            version,
            page_index=0,
            page_width=page_width,
            page_height=page_height,
            only_ink=only_ink,
        )
    else:
        raise InkFormatError(f"unsupported reMarkable .rm version {version}")
    return Document(pages=[page], format="rm", source=source)


def _rmdoc_page_ids(zf: zipfile.ZipFile, names: Sequence[str]) -> tuple[str, list[str], dict[str, Any]]:
    """Extract ``(doc_prefix, ordered_page_ids, content_dict)`` from an ``.rmdoc`` archive."""
    content_names = [n for n in names if n.endswith(".content")]
    if not content_names:
        rm_files = sorted(n for n in names if n.endswith(".rm"))
        if not rm_files:
            raise InkFormatError(".rmdoc archive contains no .rm pages")
        prefix = rm_files[0].rsplit("/", 1)[0] if "/" in rm_files[0] else ""
        pids = [Path(n).stem for n in rm_files]
        return prefix, pids, {}

    cname = sorted(content_names)[0]
    prefix = cname[: -len(".content")]
    try:
        content = json.loads(zf.read(cname).decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise InkFormatError(f"corrupt .content JSON in .rmdoc: {exc}") from None

    cpages = content.get("cPages", {}).get("pages")
    if isinstance(cpages, list):
        active = [
            p for p in cpages
            if isinstance(p, dict) and p.get("id") and not (p.get("deleted", {}).get("value") == 1)
        ]
        active.sort(key=lambda p: str(p.get("idx", {}).get("value", "")))
        return prefix, [str(p["id"]) for p in active], content

    legacy_pages = content.get("pages")
    if isinstance(legacy_pages, list):
        return prefix, [str(pid) for pid in legacy_pages], content

    rm_files = sorted(n for n in names if n.endswith(".rm"))
    return prefix, [Path(n).stem for n in rm_files], content


def read_rmdoc_ink(
    data: bytes,
    *,
    source: str = "",
    page_width: float = PAGE_WIDTH,
    page_height: float = PAGE_HEIGHT,
    only_ink: bool = True,
) -> Document:
    """Read a multi-page reMarkable ``.rmdoc`` ZIP archive into a :class:`Document`."""
    try:
        zf = zipfile.ZipFile(io.BytesIO(data))
    except zipfile.BadZipFile as exc:
        raise InkFormatError(f"corrupt .rmdoc ZIP archive: {exc}") from None

    with zf:
        names = zf.namelist()
        name_set = set(names)
        prefix, page_ids, content = _rmdoc_page_ids(zf, names)

        annotations: dict[str, str] = {}
        meta_name = f"{prefix}.metadata"
        if meta_name in name_set:
            try:
                meta = json.loads(zf.read(meta_name).decode("utf-8"))
                if isinstance(meta, dict) and meta.get("visibleName"):
                    annotations["title"] = str(meta["visibleName"])
            except (UnicodeDecodeError, ValueError):
                pass

        w, h = float(page_width), float(page_height)
        if content.get("orientation") == "landscape":
            w, h = h, w

        pages: list[InkPage] = []
        for idx, pid in enumerate(page_ids):
            candidates = [f"{prefix}/{pid}.rm", f"{pid}.rm"]
            rm_entry = next((c for c in candidates if c in name_set), None)
            if rm_entry is None:
                pages.append(InkPage(index=idx, width=w, height=h, strokes=[], unit="pt"))
                continue
            rm_bytes = zf.read(rm_entry)
            ver = _rm_version(rm_bytes)
            if ver >= 6:
                pg = _read_rm_v6_page(rm_bytes, page_index=idx, page_width=w, page_height=h, only_ink=only_ink)
            elif ver in (3, 5):
                pg = _read_rm_legacy(rm_bytes, ver, page_index=idx, page_width=w, page_height=h, only_ink=only_ink)
            else:
                raise InkFormatError(f"unsupported .rm version {ver} on page {idx + 1}")
            pages.append(pg)

    return Document(pages=pages, format="rmdoc", source=source, annotations=annotations)


# --------------------------------------------------------------------------
# 3. General W3C InkML 1.0 reader
# --------------------------------------------------------------------------

_XML_ID_ATTR = "{http://www.w3.org/XML/1998/namespace}id"


def _elem_id(el: ET.Element) -> str:
    return el.attrib.get(_XML_ID_ATTR) or el.attrib.get("id") or ""


@dataclass
class _ChannelSpec:
    name: str
    kind: str  # "X", "Y", "T", "F", or other
    units: str = ""
    orientation: str = "+ve"
    min_val: float | None = None
    max_val: float | None = None


@dataclass
class _BrushSpec:
    color: tuple[float, ...] = (0.0, 0.0, 0.0)
    width: float = 1.27
    alpha: float = 1.0
    tool: str = "pen"


@dataclass
class _InkmlContext:
    channels: list[_ChannelSpec]
    brush: _BrushSpec


def _canonical_channel_kind(name: str) -> str:
    up = name.strip().upper()
    if up in ("X",):
        return "X"
    if up in ("Y",):
        return "Y"
    if up in ("T", "TIME", "TIMESTAMP"):
        return "T"
    if up in ("F", "FORCE", "PRESSURE", "P"):
        return "F"
    return up


def _parse_optional_float(val: str | None) -> float | None:
    if val is None or val == "":
        return None
    try:
        return float(val)
    except ValueError:
        return None


def _parse_trace_format(el: ET.Element) -> list[_ChannelSpec]:
    channels: list[_ChannelSpec] = []
    for child in el:
        if _local_tag(child.tag) == "channel":
            name = child.attrib.get("name", "")
            channels.append(
                _ChannelSpec(
                    name=name,
                    kind=_canonical_channel_kind(name),
                    units=child.attrib.get("units", "").strip(),
                    orientation=child.attrib.get("orientation", "+ve").strip(),
                    min_val=_parse_optional_float(child.attrib.get("min")),
                    max_val=_parse_optional_float(child.attrib.get("max")),
                )
            )
    return channels


def _parse_brush(el: ET.Element, base: _BrushSpec | None = None) -> _BrushSpec:
    color = base.color if base else (0.0, 0.0, 0.0)
    width = base.width if base else 1.27
    alpha = base.alpha if base else 1.0
    tool = base.tool if base else "pen"
    bid = _elem_id(el).lower()
    if "highlighter" in bid:
        tool = "highlighter"
        alpha = min(alpha, 0.4)
    elif "eraser" in bid:
        tool = "eraser"
    for child in el:
        if _local_tag(child.tag) != "brushProperty":
            continue
        pname = child.attrib.get("name", "").strip().lower()
        pval = child.attrib.get("value", "").strip()
        punits = child.attrib.get("units", "").strip().lower()
        if pname == "color":
            c, a = _parse_color(pval)
            color = c
            if a is not None:
                alpha = a
        elif pname == "width":
            w = _parse_optional_float(pval)
            if w is not None and w > 0:
                width = w * _LENGTH_TO_PT.get(punits, 1.0)
        elif pname == "transparency":
            t = _parse_optional_float(pval)
            if t is not None:
                # W3C InkML: 0 = opaque, 1 (or 255) = fully transparent.
                t_norm = t / 255.0 if t > 1.0 else t
                alpha = max(0.0, min(1.0, 1.0 - t_norm))
        elif pname == "opacity":
            o = _parse_optional_float(pval)
            if o is not None:
                alpha = max(0.0, min(1.0, o / 255.0 if o > 1.0 else o))
        elif pname in ("tip", "tool", "rasterop"):
            low = pval.lower()
            if "highlighter" in low or "maskpen" in low:
                tool = "highlighter"
            elif "eraser" in low:
                tool = "eraser"
    return _BrushSpec(color=color, width=width, alpha=alpha, tool=tool)


# Tokenizer for W3C InkML trace point tokens:
# supports optional mode prefix (!, ', "), repeat (*), missing (?), boolean (T/F),
# and numeric literals (including scientific notation and tightly-packed signs like "10-5").
_INKML_TOKEN_RE = re.compile(
    r"""
    (?P<prefix>[!'"])?
    (?:
        (?P<special>[*?])
        | (?P<num>[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)
        | (?P<bool>[TF])
    )
    """,
    re.VERBOSE,
)


def _decode_inkml_trace(text: str, channels: Sequence[_ChannelSpec]) -> list[list[float | None]]:
    """Decode W3C InkML ``<trace>`` text into a list of channel-value rows.

    Handles explicit (``!``), first-difference velocity (``'``), second-difference
    acceleration (``"``), repeat (``*``), and undefined (``?``) channel values.
    """
    n_ch = len(channels)
    if n_ch == 0:
        # Default W3C InkML channels when no traceFormat is given: X, Y (optional extra ignored).
        n_ch = 2

    rows: list[list[float | None]] = []
    # Modes per channel: '!' explicit, "'" 1st diff, '"' 2nd diff.
    modes: list[str] = ["!"] * n_ch
    prev_val: list[float | None] = [None] * n_ch
    prev_vel: list[float] = [0.0] * n_ch

    for raw_pt in text.split(","):
        raw_pt = raw_pt.strip()
        if not raw_pt:
            continue
        tokens = list(_INKML_TOKEN_RE.finditer(raw_pt))
        if not tokens:
            continue

        # If traceFormat was omitted and the trace has >2 values per point (like MathWriting X Y T),
        # keep the first 2 (or expand dynamically on the first point).
        if not channels and len(tokens) > len(modes):
            extra = len(tokens) - len(modes)
            modes.extend(["!"] * extra)
            prev_val.extend([None] * extra)
            prev_vel.extend([0.0] * extra)
            n_ch = len(modes)

        row: list[float | None] = [None] * n_ch
        for ci, m in enumerate(tokens[:n_ch]):
            pref = m.group("prefix")
            if pref:
                modes[ci] = pref
            spec = m.group("special")
            if spec == "?":
                row[ci] = None
                continue
            if spec == "*":
                # Repeat previous value (or previous velocity in diff mode).
                if prev_val[ci] is not None:
                    if modes[ci] == "'":
                        val = prev_val[ci] + prev_vel[ci]
                        row[ci] = val
                        prev_val[ci] = val
                    elif modes[ci] == '"':
                        val = prev_val[ci] + prev_vel[ci]
                        row[ci] = val
                        prev_val[ci] = val
                    else:
                        row[ci] = prev_val[ci]
                continue

            if m.group("bool") is not None:
                raw_v = 1.0 if m.group("bool") == "T" else 0.0
            else:
                raw_v = float(m.group("num"))

            mode = modes[ci]
            if mode == "!" or prev_val[ci] is None:
                val = raw_v
                if prev_val[ci] is not None:
                    prev_vel[ci] = val - prev_val[ci]
                else:
                    prev_vel[ci] = 0.0
                prev_val[ci] = val
                row[ci] = val
            elif mode == "'":
                vel = raw_v
                val = prev_val[ci] + vel
                prev_vel[ci] = vel
                prev_val[ci] = val
                row[ci] = val
            else:  # '"' second difference (acceleration)
                vel = prev_vel[ci] + raw_v
                val = prev_val[ci] + vel
                prev_vel[ci] = vel
                prev_val[ci] = val
                row[ci] = val

        # Trailing omitted channels repeat previous value if available.
        for ci in range(len(tokens), n_ch):
            row[ci] = prev_val[ci]

        rows.append(row)
    return rows


def read_inkml_ink(data: bytes, *, source: str = "", only_ink: bool = True) -> Document:
    """Read a W3C InkML 1.0 document (raw XML or gzip-compressed) into a :class:`Document`."""
    raw = gzip.decompress(data) if data[:2] == b"\x1f\x8b" else data
    try:
        root = ET.fromstring(raw)
    except ET.ParseError as exc:
        raise InkFormatError(f"invalid InkML XML: {exc}") from None
    if _local_tag(root.tag).lower() != "ink":
        raise InkFormatError(f"expected <ink> root element, got <{_local_tag(root.tag)}>")

    trace_formats: dict[str, list[_ChannelSpec]] = {}
    brushes: dict[str, _BrushSpec] = {}
    contexts: dict[str, _InkmlContext] = {}
    doc_annotations: dict[str, str] = {}

    default_channels = [_ChannelSpec("X", "X"), _ChannelSpec("Y", "Y")]
    default_brush = _BrushSpec()
    current_ctx = _InkmlContext(channels=[], brush=default_brush)

    def resolve_ref(ref: str | None) -> str:
        return ref.lstrip("#") if ref else ""

    def register_context(el: ET.Element, parent: _InkmlContext) -> _InkmlContext:
        ch = list(parent.channels)
        br = parent.brush
        cref = resolve_ref(el.attrib.get("contextRef"))
        if cref and cref in contexts:
            ch = list(contexts[cref].channels)
            br = contexts[cref].brush
        tf_ref = resolve_ref(el.attrib.get("traceFormatRef"))
        if tf_ref and tf_ref in trace_formats:
            ch = list(trace_formats[tf_ref])
        b_ref = resolve_ref(el.attrib.get("brushRef"))
        if b_ref and b_ref in brushes:
            br = brushes[b_ref]
        for child in el:
            t = _local_tag(child.tag)
            if t == "traceFormat":
                parsed = _parse_trace_format(child)
                if parsed:
                    ch = parsed
                    tid = _elem_id(child)
                    if tid:
                        trace_formats[tid] = parsed
            elif t == "brush":
                br = _parse_brush(child, br)
                bid = _elem_id(child)
                if bid:
                    brushes[bid] = br
        ctx = _InkmlContext(channels=ch, brush=br)
        cid = _elem_id(el)
        if cid:
            contexts[cid] = ctx
        return ctx

    def register_definitions(el: ET.Element) -> None:
        for child in el:
            t = _local_tag(child.tag)
            if t == "traceFormat":
                tid = _elem_id(child)
                parsed = _parse_trace_format(child)
                if parsed and tid:
                    trace_formats[tid] = parsed
            elif t == "brush":
                bid = _elem_id(child)
                base = brushes.get(resolve_ref(child.attrib.get("brushRef")))
                parsed_b = _parse_brush(child, base)
                if bid:
                    brushes[bid] = parsed_b
            elif t == "context":
                register_context(child, _InkmlContext(channels=default_channels, brush=default_brush))

    # First pass over direct children to collect <definitions> and top-level formats/brushes/contexts
    # so forward references work too.
    for child in root:
        t = _local_tag(child.tag)
        if t == "definitions":
            register_definitions(child)
        elif t == "traceFormat":
            parsed = _parse_trace_format(child)
            if parsed:
                tid = _elem_id(child)
                if tid:
                    trace_formats[tid] = parsed
                if not current_ctx.channels:
                    current_ctx = _InkmlContext(channels=parsed, brush=current_ctx.brush)
        elif t == "brush":
            parsed_b = _parse_brush(child, current_ctx.brush)
            bid = _elem_id(child)
            if bid:
                brushes[bid] = parsed_b
        elif t == "context":
            current_ctx = register_context(child, current_ctx)
        elif t == "annotation":
            key = child.attrib.get("type")
            if key:
                doc_annotations[key] = (child.text or "").strip()

    strokes: list[InkStroke] = []
    strokes_by_id: dict[str, InkStroke] = {}
    resolved_unit = "unknown"

    def parse_trace_element(
        el: ET.Element,
        ctx: _InkmlContext,
        group_name: str,
        group_ann: dict[str, str],
    ) -> None:
        nonlocal resolved_unit
        ch = ctx.channels
        br = ctx.brush
        cref = resolve_ref(el.attrib.get("contextRef"))
        if cref and cref in contexts:
            ch = contexts[cref].channels
            br = contexts[cref].brush
        bref = resolve_ref(el.attrib.get("brushRef"))
        if bref and bref in brushes:
            br = brushes[bref]
        tfref = resolve_ref(el.attrib.get("traceFormatRef"))
        if tfref and tfref in trace_formats:
            ch = trace_formats[tfref]

        rows = _decode_inkml_trace(el.text or "", ch)
        if not rows:
            return

        effective_ch = ch if ch else default_channels
        idx_x = next((i for i, c in enumerate(effective_ch) if c.kind == "X"), 0)
        idx_y = next((i for i, c in enumerate(effective_ch) if c.kind == "Y"), 1)
        idx_t = next((i for i, c in enumerate(effective_ch) if c.kind == "T"), None)
        idx_f = next((i for i, c in enumerate(effective_ch) if c.kind == "F"), None)

        # If traceFormat wasn't specified but MathWriting-style 3 columns exist, treat 3rd as T.
        if not ch and len(rows[0]) >= 3:
            idx_t = 2
        if not ch and len(rows[0]) >= 4:
            idx_f = 3

        ux = effective_ch[idx_x].units.lower() if idx_x < len(effective_ch) else ""
        uy = effective_ch[idx_y].units.lower() if idx_y < len(effective_ch) else ""
        sx = _LENGTH_TO_PT.get(ux, 1.0)
        sy = _LENGTH_TO_PT.get(uy, 1.0)
        if ux in _LENGTH_TO_PT and uy in _LENGTH_TO_PT:
            resolved_unit = "pt"
        elif ux and ux == uy and resolved_unit == "unknown":
            resolved_unit = ux

        flip_x = -1.0 if (idx_x < len(effective_ch) and effective_ch[idx_x].orientation == "-ve") else 1.0
        flip_y = -1.0 if (idx_y < len(effective_ch) and effective_ch[idx_y].orientation == "-ve") else 1.0

        ut = effective_ch[idx_t].units.lower() if (idx_t is not None and idx_t < len(effective_ch)) else ""
        st_scale = _TIME_TO_SEC.get(ut, 1.0)
        f_max = effective_ch[idx_f].max_val if (idx_f is not None and idx_f < len(effective_ch)) else None
        f_min = effective_ch[idx_f].min_val if (idx_f is not None and idx_f < len(effective_ch)) else None

        pts_list: list[tuple[float, float]] = []
        ts_list: list[float] = []
        fs_list: list[float] = []
        has_t = idx_t is not None
        has_f = idx_f is not None

        for r in rows:
            if idx_x >= len(r) or idx_y >= len(r) or r[idx_x] is None or r[idx_y] is None:
                continue
            pts_list.append((r[idx_x] * sx * flip_x, r[idx_y] * sy * flip_y))
            if has_t:
                tv = r[idx_t] if (idx_t < len(r) and r[idx_t] is not None) else math.nan
                ts_list.append(tv * st_scale if not math.isnan(tv) else math.nan)
            if has_f:
                fv = r[idx_f] if (idx_f < len(r) and r[idx_f] is not None) else math.nan
                if not math.isnan(fv) and f_max is not None and f_max > (f_min or 0.0):
                    lo = f_min or 0.0
                    fv = (fv - lo) / (f_max - lo)
                fs_list.append(fv)

        if not pts_list:
            return

        ts_arr = np.asarray(ts_list, dtype=np.float64) if (has_t and any(not math.isnan(v) for v in ts_list)) else None
        fs_arr = np.asarray(fs_list, dtype=np.float64) if (has_f and any(not math.isnan(v) for v in fs_list)) else None

        ann = dict(group_ann)
        tid = _elem_id(el)
        if tid:
            ann["trace_id"] = tid

        stroke = InkStroke(
            points=np.asarray(pts_list, dtype=np.float64),
            width=br.width,
            color=br.color,
            alpha=br.alpha,
            timestamps=ts_arr,
            pressure=fs_arr,
            tool=br.tool,
            group=group_name,
            annotations=ann,
        )
        if tid:
            strokes_by_id[tid] = stroke
        if only_ink and not stroke.is_ink():
            return
        strokes.append(stroke)

    # Second pass: walk document in order, collecting traces and applying traceGroup metadata.
    active_ctx = current_ctx

    def walk(el: ET.Element, ctx: _InkmlContext, group_name: str, group_ann: dict[str, str]) -> None:
        nonlocal active_ctx
        local_ctx = ctx
        local_group = group_name
        local_ann = dict(group_ann)

        if _local_tag(el.tag) == "traceGroup":
            # Apply group-level brushRef / contextRef and annotations.
            g_ch = list(local_ctx.channels)
            g_br = local_ctx.brush
            cref = resolve_ref(el.attrib.get("contextRef"))
            if cref and cref in contexts:
                g_ch = list(contexts[cref].channels)
                g_br = contexts[cref].brush
            bref = resolve_ref(el.attrib.get("brushRef"))
            if bref and bref in brushes:
                g_br = brushes[bref]
            local_ctx = _InkmlContext(channels=g_ch, brush=g_br)
            gid = _elem_id(el)
            for c in el:
                if _local_tag(c.tag) == "annotation":
                    k = c.attrib.get("type")
                    if k:
                        local_ann[k] = (c.text or "").strip()
            label_candidate = (
                local_ann.get("truth")
                or local_ann.get("label")
                or local_ann.get("glyph")
                or gid
                or local_group
            )
            if label_candidate:
                local_group = label_candidate

        for child in el:
            t = _local_tag(child.tag)
            if t == "definitions":
                continue
            if t == "context":
                local_ctx = register_context(child, local_ctx)
                if el is root:
                    active_ctx = local_ctx
            elif t == "traceFormat":
                parsed = _parse_trace_format(child)
                if parsed:
                    local_ctx = _InkmlContext(channels=parsed, brush=local_ctx.brush)
            elif t == "brush":
                local_ctx = _InkmlContext(channels=local_ctx.channels, brush=_parse_brush(child, local_ctx.brush))
            elif t == "trace":
                parse_trace_element(child, local_ctx, local_group, local_ann)
            elif t == "traceGroup":
                walk(child, local_ctx, local_group, local_ann)
            elif t == "traceView":
                ref = resolve_ref(child.attrib.get("traceDataRef"))
                if ref and ref in strokes_by_id:
                    target = strokes_by_id[ref]
                    if local_group and not target.group:
                        target.group = local_group
                    for k, v in local_ann.items():
                        target.annotations.setdefault(k, v)

    walk(root, active_ctx, "", {})

    # Estimate page dimensions from stroke bounding box.
    if strokes:
        all_pts = np.concatenate([s.points for s in strokes], axis=0)
        (xmin, ymin), (xmax, ymax) = all_pts.min(axis=0), all_pts.max(axis=0)
        width = float(max(xmax, xmax - xmin, 0.0))
        height = float(max(ymax, ymax - ymin, 0.0))
    else:
        width, height = 0.0, 0.0

    page = InkPage(
        index=0,
        width=width,
        height=height,
        strokes=strokes,
        unit=resolved_unit,
        annotations=dict(doc_annotations),
    )
    return Document(pages=[page], format="inkml", source=source, annotations=doc_annotations)


# --------------------------------------------------------------------------
# 4. Xournal++ .xopp reader
# --------------------------------------------------------------------------


def read_xopp_ink(data: bytes, *, source: str = "", only_ink: bool = True) -> Document:
    """Read a Xournal++ ``.xopp`` (gzipped or plain XML) file into a :class:`Document`."""
    raw = gzip.decompress(data) if data[:2] == b"\x1f\x8b" else data
    try:
        root = ET.fromstring(raw)
    except ET.ParseError as exc:
        raise InkFormatError(f"invalid Xournal++ XML: {exc}") from None
    if _local_tag(root.tag).lower() != "xournal":
        raise InkFormatError(f"expected <xournal> root element, got <{_local_tag(root.tag)}>")

    annotations: dict[str, str] = {}
    if root.attrib.get("creator"):
        annotations["creator"] = root.attrib["creator"]
    if root.attrib.get("fileversion"):
        annotations["fileversion"] = root.attrib["fileversion"]

    pages: list[InkPage] = []
    for child in root:
        tag = _local_tag(child.tag).lower()
        if tag == "title" and child.text:
            annotations["title"] = child.text.strip()
        elif tag == "page":
            pw = _parse_optional_float(child.attrib.get("width")) or PAGE_WIDTH
            ph = _parse_optional_float(child.attrib.get("height")) or PAGE_HEIGHT
            page_strokes: list[InkStroke] = []
            for layer in child:
                if _local_tag(layer.tag).lower() != "layer":
                    continue
                layer_name = layer.attrib.get("name", "")
                for item in layer:
                    if _local_tag(item.tag).lower() != "stroke":
                        continue
                    nums_raw = (item.text or "").split()
                    if len(nums_raw) < 2:
                        continue
                    try:
                        coords = [float(x) for x in nums_raw]
                    except ValueError:
                        continue
                    n_pts = len(coords) // 2
                    if n_pts == 0:
                        continue
                    pts = np.asarray(coords[: n_pts * 2], dtype=np.float64).reshape(n_pts, 2)

                    tool = item.attrib.get("tool", "pen").strip().lower() or "pen"
                    color, alpha_from_hex = _parse_color(item.attrib.get("color"))
                    if alpha_from_hex is not None:
                        alpha = alpha_from_hex
                    else:
                        alpha = 0.5 if tool == "highlighter" else 1.0

                    width_tokens = item.attrib.get("width", "1.41").split()
                    widths = [w for w in (_parse_optional_float(t) for t in width_tokens) if w is not None]
                    pressure: np.ndarray | None = None
                    if not widths:
                        base_w = 1.41
                    elif len(widths) == 1:
                        base_w = widths[0]
                    else:
                        base_w = widths[0]
                        seg_w = np.asarray(widths[1:], dtype=np.float64)
                        if len(seg_w) == n_pts:
                            p_arr = seg_w
                        elif len(seg_w) == n_pts - 1:
                            p_arr = np.concatenate([seg_w, seg_w[-1:]])
                        else:
                            idx = np.linspace(0, len(seg_w) - 1, n_pts)
                            p_arr = np.interp(idx, np.arange(len(seg_w)), seg_w)
                        pressure = np.clip(p_arr / max(base_w, 1e-6), 0.0, 2.0)

                    ann: dict[str, str] = {}
                    if layer_name:
                        ann["layer"] = layer_name
                    st = InkStroke(
                        points=pts,
                        width=float(base_w),
                        color=color,
                        alpha=float(alpha),
                        pressure=pressure,
                        tool=tool,
                        annotations=ann,
                    )
                    if only_ink and not st.is_ink():
                        continue
                    page_strokes.append(st)
            pages.append(InkPage(index=len(pages), width=pw, height=ph, strokes=page_strokes, unit="pt"))

    return Document(pages=pages, format="xopp", source=source, annotations=annotations)


# --------------------------------------------------------------------------
# Unified entry points
# --------------------------------------------------------------------------


def read_ink_bytes(
    data: bytes,
    *,
    source: str = "",
    min_width: float | None = None,
    only_ink: bool = True,
    tolerance: float = DEFAULT_TOLERANCE,
) -> Document:
    """Detect the format from ``data`` and parse it into a :class:`Document`."""
    fmt = detect_format(data)
    if fmt == "pdf":
        eff_min = DEFAULT_MIN_WIDTH if min_width is None else min_width
        return read_pdf_ink(data, source=source, min_width=eff_min, only_ink=only_ink, tolerance=tolerance)
    if fmt == "rm":
        return read_rm_ink(data, source=source, only_ink=only_ink)
    if fmt == "rmdoc":
        return read_rmdoc_ink(data, source=source, only_ink=only_ink)
    if fmt == "inkml":
        return read_inkml_ink(data, source=source, only_ink=only_ink)
    if fmt == "xopp":
        return read_xopp_ink(data, source=source, only_ink=only_ink)
    raise InkFormatError(f"unsupported ink format {fmt!r}")


def read_ink(
    path: str | Path,
    *,
    min_width: float | None = None,
    only_ink: bool = True,
    tolerance: float = DEFAULT_TOLERANCE,
) -> Document:
    """Read any supported digital-ink file by content into a :class:`Document`."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"ink file not found: {p}")
    return read_ink_bytes(
        p.read_bytes(),
        source=p.name,
        min_width=min_width,
        only_ink=only_ink,
        tolerance=tolerance,
    )


__all__ = [
    "Document",
    "InkFormatError",
    "InkPage",
    "InkStroke",
    "RmSceneUnavailable",
    "detect_format",
    "read_ink",
    "read_ink_bytes",
    "read_inkml_ink",
    "read_pdf_ink",
    "read_rm_ink",
    "read_rmdoc_ink",
    "read_xopp_ink",
]
