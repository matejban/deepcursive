"""Pen strokes from a reMarkable PDF export.

A reMarkable PDF export keeps the handwriting as real vector paths, in
writing order: every pen stroke is a stroked path of constant width (1.27 pt
for the default pen), without pressure or timestamps. The page template (the
squared grid every 16.49 pt) is drawn with much thinner lines, so it is
dropped by line width.

This module is a small, dependency-free PDF reader that is just complete
enough for that:

* file structure: classic ``xref`` tables, cross-reference streams, object
  streams, incremental updates (``/Prev``), and a brute-force object scan
  when the cross-reference data is broken;
* streams: ``FlateDecode`` (with PNG/TIFF predictors), ``ASCIIHexDecode``,
  ``ASCII85Decode``, chains of filters;
* page tree with inherited ``MediaBox``/``CropBox``/``Resources``/``Rotate``,
  one or several content streams per page;
* content streams: graphics state stack (``q``/``Q``), ``cm``, line width
  (``w`` and ``/LW`` of ``gs``), paths (``m l c v y h re``), painting
  (``S s f F f* B B* b b* n``), form XObjects (``Do``), inline images and
  text are skipped.

Everything is returned in the project's convention: points, origin at the
top-left corner of the (rotated) page, ``y`` growing **downwards**. Bezier
segments are flattened adaptively to a given tolerance.
"""

from __future__ import annotations

import base64
import json
import math
import re
import zlib
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

#: Line width of the default reMarkable pen in a PDF export (points).
PEN_WIDTH = 1.27
#: Strokes thinner than this are template lines (grid, guides), not ink.
DEFAULT_MIN_WIDTH = 0.8
# A stroke lighter than this (white pen) or more transparent (highlighter) is not ink.
INK_MAX_LUMINANCE = 0.8
INK_MIN_ALPHA = 0.9
#: Maximum distance between a flattened curve and the true Bezier (points).
DEFAULT_TOLERANCE = 0.05

STROKES_FORMAT = "deepcursive-strokes"
STROKES_VERSION = 1


class PdfError(ValueError):
    """The file is not a PDF this reader understands."""


# ==========================================================================
# Lexer and objects
# ==========================================================================


class Name(str):
    """A PDF name (``/Foo`` -> ``Name("Foo")``); plain ``bytes`` are strings."""

    __slots__ = ()


@dataclass(frozen=True)
class Ref:
    num: int
    gen: int = 0


@dataclass
class Stream:
    dict: dict
    raw: bytes  # still encoded


class _Op(bytes):
    """A bare keyword / content-stream operator."""


_WS = b" \t\r\n\x0c\x00"
_DELIMS = b"()<>[]{}/%"
_REGULAR = re.compile(rb"[^ \t\r\n\x0c\x00()<>\[\]{}/%]+")
_NUMBER = re.compile(rb"[+-]?(?:\d+\.?\d*|\.\d+)$")
_SKIP = re.compile(rb"(?:[ \t\r\n\x0c\x00]+|%[^\r\n]*)+")


class Lexer:
    """Tokenizer shared by file objects and content streams."""

    __slots__ = ("data", "pos", "n")

    def __init__(self, data: bytes, pos: int = 0):
        self.data = data
        self.pos = pos
        self.n = len(data)

    def skip_ws(self) -> None:
        m = _SKIP.match(self.data, self.pos)
        if m:
            self.pos = m.end()

    def token(self):
        """Next token, or ``None`` at the end.

        Numbers come back as ``int``/``float``, names as :class:`Name`,
        strings as ``bytes``, keywords/operators as :class:`_Op`, and the
        structural tokens ``[ ] << >> { }`` as ``str``.
        """
        self.skip_ws()
        if self.pos >= self.n:
            return None
        data = self.data
        c = data[self.pos]
        if c == 0x2F:  # /
            m = _REGULAR.match(data, self.pos + 1)
            end = m.end() if m else self.pos + 1
            raw = data[self.pos + 1 : end]
            self.pos = end
            if b"#" in raw:
                raw = re.sub(rb"#([0-9A-Fa-f]{2})", lambda mm: bytes([int(mm.group(1), 16)]), raw)
            return Name(raw.decode("latin-1"))
        if c == 0x28:  # (
            return self._literal_string()
        if c == 0x3C:  # <
            if self.pos + 1 < self.n and data[self.pos + 1] == 0x3C:
                self.pos += 2
                return "<<"
            end = data.find(b">", self.pos)
            if end < 0:
                raise PdfError("unterminated hex string")
            hexdigits = re.sub(rb"[^0-9A-Fa-f]", b"", data[self.pos + 1 : end])
            if len(hexdigits) % 2:
                hexdigits += b"0"
            self.pos = end + 1
            return bytes.fromhex(hexdigits.decode("ascii"))
        if c == 0x3E:  # >
            if self.pos + 1 < self.n and data[self.pos + 1] == 0x3E:
                self.pos += 2
                return ">>"
            self.pos += 1
            return ">"
        if c in b"[]{}":
            self.pos += 1
            return chr(c)
        if c == 0x29:  # stray ')'
            self.pos += 1
            return _Op(b")")
        m = _REGULAR.match(data, self.pos)
        word = m.group(0)
        self.pos = m.end()
        if _NUMBER.match(word):
            if b"." in word:
                return float(word)
            return int(word)
        return _Op(word)

    def _literal_string(self) -> bytes:
        data = self.data
        i = self.pos + 1
        depth = 1
        out = bytearray()
        while i < self.n:
            c = data[i]
            if c == 0x5C:  # backslash
                i += 1
                if i >= self.n:
                    break
                e = data[i]
                simple = {0x6E: 10, 0x72: 13, 0x74: 9, 0x62: 8, 0x66: 12}
                if e in simple:
                    out.append(simple[e])
                elif e in b"01234567":
                    j = i
                    while j < self.n and j < i + 3 and data[j] in b"01234567":
                        j += 1
                    out.append(int(data[i:j], 8) & 0xFF)
                    i = j - 1
                elif e == 0x0D:  # line continuation
                    if i + 1 < self.n and data[i + 1] == 0x0A:
                        i += 1
                elif e == 0x0A:
                    pass
                else:
                    out.append(e)
            elif c == 0x28:
                depth += 1
                out.append(c)
            elif c == 0x29:
                depth -= 1
                if depth == 0:
                    i += 1
                    break
                out.append(c)
            else:
                out.append(c)
            i += 1
        self.pos = i
        return bytes(out)


_XREF_ROW = re.compile(rb"[ \t\r\n\f\x00]*(\d{1,10})[ \t]+(\d{1,5})[ \t]+([nf])[ \t]*")


def _parse_value(lexer: Lexer, tok=None):
    """Parse one object starting at ``tok`` (read from ``lexer`` if ``None``).

    Handles ``n g R`` references; returns ``(value, next_token)`` where the
    second item is a token that was read ahead and not consumed (or a sentinel).
    """
    if tok is None:
        tok = lexer.token()
    if tok == "[":
        items = []
        nxt = lexer.token()
        while nxt != "]":
            if nxt is None:
                raise PdfError("unterminated array")
            value, nxt = _parse_value(lexer, nxt)
            items.append(value)
            if nxt is _NOTHING:
                nxt = lexer.token()
        return items, _NOTHING
    if tok == "<<":
        d = {}
        nxt = lexer.token()
        while nxt != ">>":
            if nxt is None:
                raise PdfError("unterminated dictionary")
            if not isinstance(nxt, Name):
                # Tolerate junk: skip it.
                nxt = lexer.token()
                continue
            key = str(nxt)
            value, nxt = _parse_value(lexer)
            d[key] = value
            if nxt is _NOTHING:
                nxt = lexer.token()
        return d, _NOTHING
    if isinstance(tok, int) and not isinstance(tok, bool):
        # Possibly "num gen R".
        save = lexer.pos
        t2 = lexer.token()
        if isinstance(t2, int):
            t3 = lexer.token()
            if t3 == b"R":
                return Ref(tok, t2), _NOTHING
        lexer.pos = save
        return tok, _NOTHING
    if isinstance(tok, _Op):
        if tok == b"true":
            return True, _NOTHING
        if tok == b"false":
            return False, _NOTHING
        if tok == b"null":
            return None, _NOTHING
    return tok, _NOTHING


class _Nothing:
    pass


_NOTHING = _Nothing()


def parse_object_at(data: bytes, pos: int):
    lexer = Lexer(data, pos)
    value, _ = _parse_value(lexer)
    return value, lexer.pos


# ==========================================================================
# Filters
# ==========================================================================


def _png_unpredict(data: bytes, columns: int, colors: int, bpc: int) -> bytes:
    bpp = max(1, colors * bpc // 8)
    rowlen = (columns * colors * bpc + 7) // 8
    out = bytearray()
    prev = bytearray(rowlen)
    i = 0
    while i < len(data):
        ftype = data[i]
        row = bytearray(data[i + 1 : i + 1 + rowlen])
        i += 1 + rowlen
        if len(row) < rowlen:
            row.extend(bytes(rowlen - len(row)))
        for k in range(rowlen):
            a = row[k - bpp] if k >= bpp else 0
            b = prev[k]
            c = prev[k - bpp] if k >= bpp else 0
            if ftype == 1:
                row[k] = (row[k] + a) & 0xFF
            elif ftype == 2:
                row[k] = (row[k] + b) & 0xFF
            elif ftype == 3:
                row[k] = (row[k] + ((a + b) >> 1)) & 0xFF
            elif ftype == 4:
                p = a + b - c
                pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
                pred = a if pa <= pb and pa <= pc else (b if pb <= pc else c)
                row[k] = (row[k] + pred) & 0xFF
        out.extend(row)
        prev = row
    return bytes(out)


def _tiff_unpredict(data: bytes, columns: int, colors: int, bpc: int) -> bytes:
    if bpc != 8:
        raise PdfError("TIFF predictor with bits per component != 8 is not supported")
    rowlen = columns * colors
    out = bytearray(data)
    for start in range(0, len(out), rowlen):
        for k in range(start + colors, min(start + rowlen, len(out))):
            out[k] = (out[k] + out[k - colors]) & 0xFF
    return bytes(out)


def _inflate(data: bytes) -> bytes:
    try:
        return zlib.decompress(data)
    except zlib.error:
        # Truncated or with trailing garbage: take what decompresses.
        d = zlib.decompressobj()
        try:
            return d.decompress(data) + d.flush()
        except zlib.error as exc:
            raise PdfError(f"corrupt Flate stream: {exc}") from None


def decode_stream(stream: Stream, doc: PdfDocument | None = None) -> bytes:
    resolve = doc.resolve if doc is not None else (lambda x: x)
    filters = resolve(stream.dict.get("Filter"))
    params = resolve(stream.dict.get("DecodeParms"))
    if filters is None:
        return stream.raw
    if not isinstance(filters, list):
        filters = [filters]
        params = [params]
    elif not isinstance(params, list):
        params = [params] * len(filters)
    data = stream.raw
    for name, parm in zip(filters, params):
        name = str(resolve(name))
        parm = resolve(parm) or {}
        if name in ("FlateDecode", "Fl"):
            data = _inflate(data)
            predictor = int(resolve(parm.get("Predictor", 1)))
            if predictor >= 10:
                data = _png_unpredict(
                    data,
                    int(resolve(parm.get("Columns", 1))),
                    int(resolve(parm.get("Colors", 1))),
                    int(resolve(parm.get("BitsPerComponent", 8))),
                )
            elif predictor == 2:
                data = _tiff_unpredict(
                    data,
                    int(resolve(parm.get("Columns", 1))),
                    int(resolve(parm.get("Colors", 1))),
                    int(resolve(parm.get("BitsPerComponent", 8))),
                )
        elif name in ("ASCIIHexDecode", "AHx"):
            text = re.sub(rb"[^0-9A-Fa-f]", b"", data.split(b">")[0])
            if len(text) % 2:
                text += b"0"
            data = bytes.fromhex(text.decode("ascii"))
        elif name in ("ASCII85Decode", "A85"):
            text = re.sub(rb"\s", b"", data)
            if text.startswith(b"<~"):
                text = text[2:]
            text = text.split(b"~>")[0]
            data = base64.a85decode(text)
        else:
            raise PdfError(f"unsupported stream filter /{name}")
    return data


# ==========================================================================
# Document
# ==========================================================================


_OBJ_HEADER = re.compile(rb"(?<![0-9])(\d+)[ \t\r\n\x0c\x00]+(\d+)[ \t\r\n\x0c\x00]+obj\b")


class PdfDocument:
    """Random access to the objects of a PDF file."""

    def __init__(self, data: bytes):
        if b"%PDF-" not in data[:1024]:
            raise PdfError("not a PDF file (no %PDF- header)")
        self.data = data
        self._offsets: dict[int, int] = {}  # obj num -> byte offset (type 1)
        self._in_objstm: dict[int, tuple[int, int]] = {}  # num -> (stream num, index)
        self._cache: dict[int, object] = {}
        self._objstm_cache: dict[int, list] = {}
        self.trailer: dict = {}
        try:
            self._read_xref_chain()
        except (PdfError, ValueError, IndexError, KeyError, TypeError, zlib.error):
            self._offsets.clear()
            self._in_objstm.clear()
            self.trailer = {}
        if "Root" not in self.trailer or not self._root_ok():
            self._scan_objects()

    # -- cross-reference ----------------------------------------------------

    def _read_xref_chain(self) -> None:
        tail = self.data[-2048:]
        m = list(re.finditer(rb"startxref\s+(\d+)", tail))
        if not m:
            raise PdfError("no startxref")
        pos = int(m[-1].group(1))
        seen = set()
        first = True
        while pos is not None and pos not in seen:
            seen.add(pos)
            trailer = self._read_xref_at(pos)
            if first:
                self.trailer = dict(trailer)
                first = False
            else:
                for k, v in trailer.items():
                    self.trailer.setdefault(k, v)
            nxt = trailer.get("Prev")
            # Hybrid files: XRefStm holds the objects of a classic table.
            stm = trailer.get("XRefStm")
            if isinstance(stm, int) and stm not in seen:
                seen.add(stm)
                self._read_xref_at(stm)
            pos = int(nxt) if isinstance(nxt, (int, float)) else None

    def _read_xref_at(self, pos: int) -> dict:
        lexer = Lexer(self.data, pos)
        lexer.skip_ws()
        if self.data.startswith(b"xref", lexer.pos):
            return self._read_xref_table(lexer.pos + 4)
        # Cross-reference stream.
        obj, _ = self._parse_indirect_at(pos)
        if not isinstance(obj, Stream) or obj.dict.get("Type") != "XRef":
            raise PdfError("startxref does not point to a cross-reference section")
        d = obj.dict
        data = decode_stream(obj)
        widths = [int(x) for x in d["W"]]
        size = int(d["Size"])
        index = d.get("Index", [0, size])
        rec = sum(widths)
        p = 0
        for start, count in zip(index[0::2], index[1::2]):
            for num in range(int(start), int(start) + int(count)):
                if p + rec > len(data):
                    break
                fields = []
                q = p
                for w in widths:
                    v = 0
                    for _ in range(w):
                        v = (v << 8) | data[q]
                        q += 1
                    fields.append(v)
                p += rec
                ftype = fields[0] if widths[0] else 1
                if num in self._offsets or num in self._in_objstm:
                    continue  # a newer section already defined it
                if ftype == 1:
                    self._offsets[num] = fields[1]
                elif ftype == 2:
                    self._in_objstm[num] = (fields[1], fields[2])
        return d

    def _read_xref_table(self, pos: int) -> dict:
        lexer = Lexer(self.data, pos)
        while True:
            lexer.skip_ws()
            if self.data.startswith(b"trailer", lexer.pos):
                lexer.pos += len(b"trailer")
                trailer, _ = _parse_value(lexer)
                if not isinstance(trailer, dict):
                    raise PdfError("bad trailer")
                return trailer
            start = lexer.token()
            count = lexer.token()
            if not isinstance(start, int) or not isinstance(count, int):
                raise PdfError("bad xref subsection header")
            for i in range(count):
                # Rows are nominally 20 bytes ("oooooooooo ggggg n" + 2-byte
                # EOL), but writers also end them with a single \n or \r:
                # read the three fields, not a fixed width.
                m = _XREF_ROW.match(self.data, lexer.pos)
                if not m:
                    raise PdfError("bad xref entry")
                lexer.pos = m.end()
                num = start + i
                if m.group(3) == b"n" and num not in self._offsets and num not in self._in_objstm:
                    self._offsets[num] = int(m.group(1))

    def _root_ok(self) -> bool:
        try:
            root = self.resolve(self.trailer.get("Root"))
            return isinstance(root, dict) and "Pages" in root
        except PdfError:
            return False

    def _scan_objects(self) -> None:
        """Rebuild the object table by scanning for ``n g obj`` headers."""
        self._offsets.clear()
        self._in_objstm.clear()
        self._cache.clear()
        for m in _OBJ_HEADER.finditer(self.data):
            self._offsets[int(m.group(1))] = m.start()  # later definitions win
        # Objects inside object streams.
        for num in list(self._offsets):
            try:
                obj = self.get(num)
            except PdfError:
                continue
            if isinstance(obj, Stream) and obj.dict.get("Type") == "ObjStm":
                for k, (inner, _off) in enumerate(self._objstm_index(num)):
                    if inner not in self._offsets:
                        self._in_objstm[inner] = (num, k)
        if "Root" not in self.trailer:
            for m in re.finditer(rb"trailer", self.data):
                try:
                    t, _ = parse_object_at(self.data, m.end())
                except PdfError:
                    continue
                if isinstance(t, dict) and "Root" in t:
                    self.trailer = t
        if "Root" not in self.trailer or not self._root_ok():
            for num in sorted(self._offsets):
                try:
                    obj = self.get(num)
                except PdfError:
                    continue
                if isinstance(obj, dict) and obj.get("Type") == "Catalog":
                    self.trailer = {"Root": Ref(num, 0)}
                    break
        if "Root" not in self.trailer:
            raise PdfError("no document catalog found")

    # -- objects -------------------------------------------------------------

    def _parse_indirect_at(self, pos: int):
        m = _OBJ_HEADER.match(self.data, pos)
        if not m:
            # Some writers have whitespace before the header.
            lexer = Lexer(self.data, pos)
            lexer.skip_ws()
            m = _OBJ_HEADER.match(self.data, lexer.pos)
            if not m:
                raise PdfError(f"no object at offset {pos}")
        lexer = Lexer(self.data, m.end())
        value, _ = _parse_value(lexer)
        lexer.skip_ws()
        if isinstance(value, dict) and self.data.startswith(b"stream", lexer.pos):
            start = lexer.pos + len(b"stream")
            if self.data.startswith(b"\r\n", start):
                start += 2
            elif self.data[start : start + 1] in (b"\n", b"\r"):
                start += 1
            length = value.get("Length")
            if isinstance(length, Ref):
                try:
                    length = self.resolve(length)
                except PdfError:
                    length = None
            raw = None
            if isinstance(length, int) and length >= 0:
                end = start + length
                tail = Lexer(self.data, end)
                tail.skip_ws()
                if self.data.startswith(b"endstream", tail.pos):
                    raw = self.data[start:end]
            if raw is None:
                end = self.data.find(b"endstream", start)
                if end < 0:
                    raise PdfError("unterminated stream")
                raw = self.data[start:end]
                if raw.endswith(b"\r\n"):
                    raw = raw[:-2]
                elif raw.endswith((b"\n", b"\r")):
                    raw = raw[:-1]
            return Stream(value, raw), m
        return value, m

    def _objstm_index(self, num: int) -> list[tuple[int, int]]:
        if num not in self._objstm_cache:
            stm = self.get(num)
            if not isinstance(stm, Stream):
                raise PdfError("object stream is not a stream")
            data = decode_stream(stm, self)
            n = int(self.resolve(stm.dict["N"]))
            first = int(self.resolve(stm.dict["First"]))
            lexer = Lexer(data)
            pairs = []
            for _ in range(n):
                a, b = lexer.token(), lexer.token()
                pairs.append((int(a), int(b)))
            self._objstm_cache[num] = [(a, first + b) for a, b in pairs]
            self._objstm_data = getattr(self, "_objstm_data", {})
            self._objstm_data[num] = data
        return self._objstm_cache[num]

    def get(self, num: int):
        if num in self._cache:
            return self._cache[num]
        if num in self._offsets:
            value, _ = self._parse_indirect_at(self._offsets[num])
        elif num in self._in_objstm:
            stm_num, idx = self._in_objstm[num]
            index = self._objstm_index(stm_num)
            inner, off = index[idx]
            value, _ = parse_object_at(self._objstm_data[stm_num], off)
        else:
            value = None  # a missing object is null
        self._cache[num] = value
        return value

    def resolve(self, value, depth: int = 0):
        while isinstance(value, Ref):
            if depth > 64:
                raise PdfError("reference loop")
            value = self.get(value.num)
            depth += 1
        return value

    # -- pages ---------------------------------------------------------------

    def pages(self) -> list[dict]:
        """Page dictionaries with inherited attributes filled in."""
        root = self.resolve(self.trailer.get("Root"))
        if not isinstance(root, dict):
            raise PdfError("no document catalog")
        out: list[dict] = []
        seen: set[int] = set()

        def walk(ref, inherited: dict, depth: int) -> None:
            if depth > 64:
                raise PdfError("page tree too deep")
            if isinstance(ref, Ref):
                if ref.num in seen:
                    return
                seen.add(ref.num)
            node = self.resolve(ref)
            if not isinstance(node, dict):
                return
            attrs = dict(inherited)
            for key in ("MediaBox", "CropBox", "Resources", "Rotate"):
                if key in node:
                    attrs[key] = node[key]
            kids = self.resolve(node.get("Kids"))
            ntype = node.get("Type")
            if ntype == "Pages" or (ntype is None and isinstance(kids, list)):
                for kid in kids or []:
                    walk(kid, attrs, depth + 1)
            else:
                page = dict(node)
                page.update({k: v for k, v in attrs.items() if k not in node})
                out.append(page)

        walk(root.get("Pages"), {}, 0)
        return out


# ==========================================================================
# Geometry
# ==========================================================================

Matrix = tuple[float, float, float, float, float, float]
IDENTITY: Matrix = (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)


def mat_mul(m1: Matrix, m2: Matrix) -> Matrix:
    """``m1`` then ``m2`` (PDF row-vector convention: ``p' = p @ m1 @ m2``)."""
    a1, b1, c1, d1, e1, f1 = m1
    a2, b2, c2, d2, e2, f2 = m2
    return (
        a1 * a2 + b1 * c2,
        a1 * b2 + b1 * d2,
        c1 * a2 + d1 * c2,
        c1 * b2 + d1 * d2,
        e1 * a2 + f1 * c2 + e2,
        e1 * b2 + f1 * d2 + f2,
    )


def apply(m: Matrix, pts: np.ndarray) -> np.ndarray:
    a, b, c, d, e, f = m
    x, y = pts[:, 0], pts[:, 1]
    return np.stack([a * x + c * y + e, b * x + d * y + f], axis=1)


def _flatten_cubic(p0, p1, p2, p3, tol: float, out: list) -> None:
    """Append points of a cubic Bezier (excluding ``p0``) to ``out``."""
    stack = [(p0, p1, p2, p3, 0)]
    tol2 = tol * tol
    while stack:
        q0, q1, q2, q3, depth = stack.pop()
        # Flatness: distance of the control points from the chord.
        dx, dy = q3[0] - q0[0], q3[1] - q0[1]
        norm2 = dx * dx + dy * dy
        if norm2 > 1e-18:
            d1 = ((q1[0] - q0[0]) * dy - (q1[1] - q0[1]) * dx) ** 2 / norm2
            d2 = ((q2[0] - q0[0]) * dy - (q2[1] - q0[1]) * dx) ** 2 / norm2
            # Control points beyond the ends of the chord (cusps) also count.
            t1 = ((q1[0] - q0[0]) * dx + (q1[1] - q0[1]) * dy) / norm2
            t2 = ((q2[0] - q0[0]) * dx + (q2[1] - q0[1]) * dy) / norm2
            off = 0.0
            for t in (t1, t2):
                if t < 0.0:
                    off = max(off, t * t * norm2)
                elif t > 1.0:
                    off = max(off, (t - 1.0) ** 2 * norm2)
            flat = max(d1, d2, off) <= tol2
        else:
            e1 = (q1[0] - q0[0]) ** 2 + (q1[1] - q0[1]) ** 2
            e2 = (q2[0] - q0[0]) ** 2 + (q2[1] - q0[1]) ** 2
            flat = max(e1, e2) <= tol2
        if flat or depth >= 16:
            out.append(q3)
            continue
        # de Casteljau split at t = 0.5; push the second half first.
        m01 = ((q0[0] + q1[0]) / 2, (q0[1] + q1[1]) / 2)
        m12 = ((q1[0] + q2[0]) / 2, (q1[1] + q2[1]) / 2)
        m23 = ((q2[0] + q3[0]) / 2, (q2[1] + q3[1]) / 2)
        a = ((m01[0] + m12[0]) / 2, (m01[1] + m12[1]) / 2)
        b = ((m12[0] + m23[0]) / 2, (m12[1] + m23[1]) / 2)
        mid = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
        stack.append((mid, b, m23, q3, depth + 1))
        stack.append((q0, m01, a, mid, depth + 1))


# ==========================================================================
# Content stream interpretation
# ==========================================================================


@dataclass
class PenStroke:
    """One stroked subpath, in page points (origin top-left, ``y`` down)."""

    points: np.ndarray  # (N, 2) float64
    width: float  # line width on the page, in points
    color: tuple[float, ...] = ()
    closed: bool = False
    alpha: float = 1.0  # stroking opacity (/CA)

    def is_ink(self) -> bool:
        """Drawn with a visible, opaque pen: not white, not a highlighter."""
        return luminance(self.color) <= INK_MAX_LUMINANCE and self.alpha >= INK_MIN_ALPHA

    def length(self) -> float:
        if len(self.points) < 2:
            return 0.0
        return float(np.hypot(*np.diff(self.points, axis=0).T).sum())

    def bbox(self) -> tuple[float, float, float, float]:
        (x0, y0), (x1, y1) = self.points.min(axis=0), self.points.max(axis=0)
        return float(x0), float(y0), float(x1), float(y1)


@dataclass
class FillShape:
    """One filled path (all its subpaths), in page points."""

    polygons: list[np.ndarray]
    color: tuple[float, ...] = ()

    def bbox(self) -> tuple[float, float, float, float]:
        pts = np.concatenate(self.polygons, axis=0)
        (x0, y0), (x1, y1) = pts.min(axis=0), pts.max(axis=0)
        return float(x0), float(y0), float(x1), float(y1)

    def is_rectangle(self, rel_tol: float = 0.08) -> bool:
        """A single (possibly rotated/sheared) 4-corner polygon."""
        if len(self.polygons) != 1:
            return False
        poly = self.polygons[0]
        if len(poly) == 5 and np.allclose(poly[0], poly[-1], atol=1e-6):
            poly = poly[:4]
        if len(poly) != 4:
            return False
        a, b, c, d = poly
        diag1, diag2 = np.hypot(*(c - a)), np.hypot(*(d - b))
        # Parallelogram with equal diagonals.
        return bool(
            np.allclose(a + c, b + d, atol=rel_tol * max(diag1, 1e-6))
            and abs(diag1 - diag2) <= rel_tol * max(diag1, diag2, 1e-6)
        )


@dataclass
class PdfPage:
    index: int
    width: float
    height: float
    strokes: list[PenStroke] = field(default_factory=list)  # every stroked subpath
    fills: list[FillShape] = field(default_factory=list)

    def pen_strokes(self, min_width: float = DEFAULT_MIN_WIDTH) -> list[PenStroke]:
        """The handwriting, in order: opaque, not white, at least ``min_width`` wide.

        White pens (and erasers drawn as white), and translucent strokes such
        as the highlighter, are not ink.
        """
        return [s for s in self.strokes if s.width >= min_width - 1e-9 and s.is_ink()]


def luminance(color: Sequence[float]) -> float:
    """0 (black) .. 1 (white) for a gray, RGB or CMYK colour (black if unknown)."""
    c = [min(max(float(v), 0.0), 1.0) for v in color]
    if len(c) == 1:
        return c[0]
    if len(c) == 3:
        return 0.30 * c[0] + 0.59 * c[1] + 0.11 * c[2]
    if len(c) == 4:
        return 1.0 - min(1.0, 0.30 * c[0] + 0.59 * c[1] + 0.11 * c[2] + c[3])
    return 0.0


@dataclass
class _GState:
    ctm: Matrix = IDENTITY
    line_width: float = 1.0
    stroke_color: tuple[float, ...] = (0.0,)
    fill_color: tuple[float, ...] = (0.0,)
    stroke_alpha: float = 1.0

    def copy(self) -> _GState:
        return _GState(self.ctm, self.line_width, self.stroke_color, self.fill_color, self.stroke_alpha)


_PAINT = {
    b"S": (True, False, False),
    b"s": (True, False, True),
    b"f": (False, True, True),
    b"F": (False, True, True),
    b"f*": (False, True, True),
    b"B": (True, True, True),
    b"B*": (True, True, True),
    b"b": (True, True, True),
    b"b*": (True, True, True),
    b"n": (False, False, False),
}
# Operators whose operands are irrelevant here (text, shading, marked content...).
_COLOR_STROKE = {b"G": 1, b"RG": 3, b"K": 4}
_COLOR_FILL = {b"g": 1, b"rg": 3, b"k": 4}


class _Interpreter:
    def __init__(self, doc: PdfDocument, page_matrix: Matrix, tolerance: float):
        self.doc = doc
        self.page_matrix = page_matrix  # PDF user space of the page -> output
        self.tol = tolerance
        self.strokes: list[PenStroke] = []
        self.fills: list[FillShape] = []

    # The current path is kept in *output* coordinates: per ISO 32000-1
    # 8.5.2 every point is transformed by the CTM in effect when the segment
    # is appended, and the path is not part of the graphics state, so
    # ``q <cm> <path> Q <w> S`` strokes the path where it was built (only the
    # line width uses the CTM at paint time).
    def run(self, content: bytes, resources: dict, gs: _GState, depth: int = 0) -> None:
        if depth > 16:
            return
        doc = self.doc
        stack: list[_GState] = []
        operands: list = []
        subpaths: list[list] = []  # each: [closed, [("m",p)|("l",p)|("c",p1,p2,p3)]]
        current: list | None = None
        cur_pt = (0.0, 0.0)  # output coordinates
        start_pt = (0.0, 0.0)
        lexer = Lexer(content)
        resources = resources if isinstance(resources, dict) else {}

        def num(i):
            v = operands[i]
            return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else 0.0

        def pt(i):
            """Operands ``i, i+1`` as a point in output coordinates."""
            a, b, c, d, e, f = mat_mul(gs.ctm, self.page_matrix)
            x, y = num(i), num(i + 1)
            return (a * x + c * y + e, b * x + d * y + f)

        while True:
            tok = lexer.token()
            if tok is None:
                break
            if not isinstance(tok, _Op):
                if tok == "[" or tok == "<<":
                    value, _ = _parse_value(lexer, tok)
                    operands.append(value)
                elif tok in ("]", ">>", "{", "}", ">"):
                    pass
                else:
                    operands.append(tok)
                continue
            op = bytes(tok)
            try:
                if op == b"m":
                    if len(operands) >= 2:
                        cur_pt = start_pt = pt(-2)
                        current = [False, [("m", cur_pt)]]
                        subpaths.append(current)
                elif op == b"l":
                    if len(operands) >= 2:
                        p = pt(-2)
                        if current is None:
                            current = [False, [("m", cur_pt)]]
                            subpaths.append(current)
                        current[1].append(("l", p))
                        cur_pt = p
                elif op in (b"c", b"v", b"y"):
                    if op == b"c" and len(operands) >= 6:
                        p1, p2, p3 = pt(-6), pt(-4), pt(-2)
                    elif op == b"v" and len(operands) >= 4:
                        p1, p2, p3 = cur_pt, pt(-4), pt(-2)
                    elif op == b"y" and len(operands) >= 4:
                        p1, p2, p3 = pt(-4), pt(-2), pt(-2)
                    else:
                        operands.clear()
                        continue
                    if current is None:
                        current = [False, [("m", cur_pt)]]
                        subpaths.append(current)
                    current[1].append(("c", p1, p2, p3))
                    cur_pt = p3
                elif op == b"h":
                    if current is not None:
                        current[0] = True
                        cur_pt = start_pt
                        current = None  # a following segment starts a new subpath
                elif op == b"re":
                    if len(operands) >= 4:
                        x, y, w, h = num(-4), num(-3), num(-2), num(-1)
                        operands[-4:] = [x, y, x + w, y, x + w, y + h, x, y + h]
                        corners = [pt(-8), pt(-6), pt(-4), pt(-2)]
                        sub = [True, [("m", corners[0])] + [("l", c) for c in corners[1:]]]
                        subpaths.append(sub)
                        cur_pt = start_pt = corners[0]
                        current = None
                elif op in _PAINT:
                    do_stroke, do_fill, close = _PAINT[op]
                    if op in (b"s", b"b", b"b*"):
                        for sp in subpaths:
                            sp[0] = True
                    if do_stroke or do_fill:
                        self._paint(subpaths, gs, do_stroke, do_fill)
                    subpaths = []
                    current = None
                elif op in (b"W", b"W*"):
                    pass  # clipping is ignored
                elif op == b"q":
                    stack.append(gs.copy())
                elif op == b"Q":
                    if stack:
                        gs = stack.pop()
                elif op == b"cm":
                    if len(operands) >= 6:
                        m = tuple(num(i) for i in range(-6, 0))
                        gs.ctm = mat_mul(m, gs.ctm)
                elif op == b"w":
                    if operands:
                        gs.line_width = num(-1)
                elif op == b"gs":
                    if operands and isinstance(operands[-1], Name):
                        ext = doc.resolve(doc.resolve(resources.get("ExtGState", {})) or {})
                        ext = doc.resolve(ext.get(operands[-1])) if isinstance(ext, dict) else None
                        if isinstance(ext, dict) and "LW" in ext:
                            lw = doc.resolve(ext["LW"])
                            if isinstance(lw, (int, float)):
                                gs.line_width = float(lw)
                        if isinstance(ext, dict) and "CA" in ext:
                            ca = doc.resolve(ext["CA"])
                            if isinstance(ca, (int, float)):
                                gs.stroke_alpha = float(ca)
                elif op in _COLOR_STROKE:
                    k = _COLOR_STROKE[op]
                    if len(operands) >= k:
                        gs.stroke_color = tuple(num(i) for i in range(-k, 0))
                elif op in _COLOR_FILL:
                    k = _COLOR_FILL[op]
                    if len(operands) >= k:
                        gs.fill_color = tuple(num(i) for i in range(-k, 0))
                elif op in (b"SC", b"SCN"):
                    vals = [float(v) for v in operands if isinstance(v, (int, float))]
                    if vals:
                        gs.stroke_color = tuple(vals)
                elif op in (b"sc", b"scn"):
                    vals = [float(v) for v in operands if isinstance(v, (int, float))]
                    if vals:
                        gs.fill_color = tuple(vals)
                elif op == b"Do":
                    if operands and isinstance(operands[-1], Name):
                        self._do(operands[-1], resources, gs, depth)
                elif op == b"BI":
                    self._skip_inline_image(lexer)
            except (TypeError, ValueError, IndexError, KeyError) as exc:
                if isinstance(exc, PdfError):
                    raise
                # A malformed operator: ignore it, like viewers do.
            operands.clear()

    def _skip_inline_image(self, lexer: Lexer) -> None:
        data = lexer.data
        i = data.find(b"ID", lexer.pos)
        if i < 0:
            lexer.pos = lexer.n
            return
        j = i + 3
        while True:
            k = data.find(b"EI", j)
            if k < 0:
                lexer.pos = lexer.n
                return
            before = data[k - 1 : k]
            after = data[k + 2 : k + 3]
            if before in (b" ", b"\n", b"\r", b"\t") and (after == b"" or after in (b" ", b"\n", b"\r", b"\t")):
                lexer.pos = k + 2
                return
            j = k + 2

    def _do(self, name: Name, resources: dict, gs: _GState, depth: int) -> None:
        doc = self.doc
        xobjects = doc.resolve(resources.get("XObject"))
        if not isinstance(xobjects, dict):
            return
        xobj = doc.resolve(xobjects.get(str(name)))
        if not isinstance(xobj, Stream) or doc.resolve(xobj.dict.get("Subtype")) != "Form":
            return  # images are not ink
        matrix = doc.resolve(xobj.dict.get("Matrix"))
        m = tuple(float(doc.resolve(v)) for v in matrix) if isinstance(matrix, list) and len(matrix) == 6 else IDENTITY
        inner = gs.copy()
        inner.ctm = mat_mul(m, gs.ctm)
        res = doc.resolve(xobj.dict.get("Resources"))
        if not isinstance(res, dict):
            res = resources
        self.run(decode_stream(xobj, doc), res, inner, depth + 1)

    def _paint(self, subpaths: list, gs: _GState, do_stroke: bool, do_fill: bool) -> None:
        m = mat_mul(gs.ctm, self.page_matrix)
        scale = math.sqrt(abs(m[0] * m[3] - m[1] * m[2]))
        polys = []
        for closed, segs in subpaths:
            if len(segs) == 1 and not closed:
                continue  # a bare moveto paints nothing
            pts = self._flatten(segs)
            if closed and len(pts) > 1 and not np.allclose(pts[0], pts[-1]):
                pts = np.concatenate([pts, pts[:1]], axis=0)
            polys.append((pts, closed))
        if do_stroke:
            width = gs.line_width * scale
            for pts, closed in polys:
                if len(pts):
                    self.strokes.append(PenStroke(pts, float(width), gs.stroke_color, closed, gs.stroke_alpha))
        if do_fill:
            shapes = [pts for pts, _ in polys if len(pts) >= 3]
            if shapes:
                self.fills.append(FillShape(shapes, gs.fill_color))

    def _flatten(self, segs: list) -> np.ndarray:
        """Polyline of one subpath (its points are already in output space)."""
        out: list[tuple[float, float]] = []
        for seg in segs:
            kind = seg[0]
            if kind == "m" or kind == "l":
                out.append(seg[1])
            else:
                p0 = out[-1] if out else seg[1]
                _flatten_cubic(p0, seg[1], seg[2], seg[3], self.tol, out)
        return np.asarray(out, dtype=np.float64).reshape(-1, 2)


def _page_matrix(box: Sequence[float], rotate: int) -> tuple[Matrix, float, float]:
    """PDF user space -> output (origin top-left of the rotated page, ``y`` down)."""
    x0, y0, x1, y1 = (float(v) for v in box)
    x0, x1 = min(x0, x1), max(x0, x1)
    y0, y1 = min(y0, y1), max(y0, y1)
    w, h = x1 - x0, y1 - y0
    rotate %= 360
    # First to an unrotated, y-down page: (x - x0, y1 - y).
    flip: Matrix = (1.0, 0.0, 0.0, -1.0, -x0, y1)
    if rotate == 0:
        return flip, w, h
    if rotate == 90:  # clockwise: (u, v) -> (h - v, u)
        rot: Matrix = (0.0, 1.0, -1.0, 0.0, h, 0.0)
        return mat_mul(flip, rot), h, w
    if rotate == 180:
        rot = (-1.0, 0.0, 0.0, -1.0, w, h)
        return mat_mul(flip, rot), w, h
    if rotate == 270:
        rot = (0.0, -1.0, 1.0, 0.0, 0.0, w)
        return mat_mul(flip, rot), h, w
    raise PdfError(f"unsupported page rotation {rotate}")


def read_pdf(source: str | Path | bytes, *, tolerance: float = DEFAULT_TOLERANCE) -> list[PdfPage]:
    """Every stroked and filled path of every page (no width filtering)."""
    data = source if isinstance(source, (bytes, bytearray)) else Path(source).read_bytes()
    doc = PdfDocument(bytes(data))
    out = []
    for i, page in enumerate(doc.pages()):
        box = doc.resolve(page.get("CropBox")) or doc.resolve(page.get("MediaBox"))
        if not isinstance(box, list) or len(box) != 4:
            box = [0, 0, 612, 792]  # PDF default (US Letter)
        box = [float(doc.resolve(v)) for v in box]
        rotate = int(doc.resolve(page.get("Rotate", 0)) or 0)
        pm, w, h = _page_matrix(box, rotate)
        interp = _Interpreter(doc, pm, tolerance)
        contents = doc.resolve(page.get("Contents"))
        parts = contents if isinstance(contents, list) else [contents]
        chunks = []
        for part in parts:
            part = doc.resolve(part)
            if isinstance(part, Stream):
                chunks.append(decode_stream(part, doc))
        # Content streams of a page are one stream split anywhere (even
        # inside an operator), so join them with whitespace.
        resources = doc.resolve(page.get("Resources"))
        interp.run(b"\n".join(chunks), resources if isinstance(resources, dict) else {}, _GState())
        out.append(PdfPage(i, w, h, interp.strokes, interp.fills))
    return out


def extract_strokes(
    source: str | Path | bytes,
    *,
    min_width: float = DEFAULT_MIN_WIDTH,
    tolerance: float = DEFAULT_TOLERANCE,
) -> list[PdfPage]:
    """Pages with only the pen strokes (width ``>= min_width``) kept."""
    pages = read_pdf(source, tolerance=tolerance)
    for page in pages:
        page.strokes = page.pen_strokes(min_width)
    return pages


# ==========================================================================
# Words
# ==========================================================================


def group_words(
    strokes: Sequence[PenStroke] | Sequence[np.ndarray],
    *,
    gap: float | None = None,
) -> list[list[int]]:
    """Group consecutive strokes (writing order) into words by proximity.

    A stroke joins the current word when its box is horizontally within
    ``gap`` of the word's box and vertically on the same line (dots and
    hooks written right after a word are above it, so the vertical test is
    generous). ``gap`` defaults to 0.6 x the median stroke height of the
    input. Returns lists of stroke indices.
    """
    boxes = []
    for s in strokes:
        pts = s.points if isinstance(s, PenStroke) else np.asarray(s, dtype=np.float64)
        (x0, y0), (x1, y1) = pts.min(axis=0), pts.max(axis=0)
        boxes.append((float(x0), float(y0), float(x1), float(y1)))
    if not boxes:
        return []
    if gap is None:
        heights = sorted(b[3] - b[1] for b in boxes)
        gap = max(1.5, 0.6 * heights[len(heights) // 2])
    words: list[list[int]] = []
    wbox = None
    for i, (x0, y0, x1, y1) in enumerate(boxes):
        if wbox is not None:
            wx0, wy0, wx1, wy1 = wbox
            line_h = max(wy1 - wy0, y1 - y0, gap)
            hdist = max(0.0, x0 - wx1, wx0 - x1)
            # Same line: the stroke's vertical middle is near the word's band.
            cy = 0.5 * (y0 + y1)
            same_line = (wy0 - 1.0 * line_h) <= cy <= (wy1 + 0.5 * line_h)
            if hdist <= gap and same_line:
                words[-1].append(i)
                wbox = (min(wx0, x0), min(wy0, y0), max(wx1, x1), max(wy1, y1))
                continue
        words.append([i])
        wbox = (x0, y0, x1, y1)
    return words


# ==========================================================================
# JSON
# ==========================================================================


def strokes_to_json(pages: Sequence[PdfPage], *, source: str = "", words: bool = False) -> dict:
    out_pages = []
    for page in pages:
        entry = {
            "page": page.index,
            "width": round(page.width, 3),
            "height": round(page.height, 3),
            "strokes": [
                {"width": round(s.width, 3), "points": np.round(s.points, 3).tolist()}
                for s in page.strokes
            ],
        }
        if words:
            entry["words"] = group_words(page.strokes)
        out_pages.append(entry)
    return {
        "format": STROKES_FORMAT,
        "version": STROKES_VERSION,
        "source": source,
        "unit": "pt",
        "origin": "top-left",
        "y_axis": "down",
        "pages": out_pages,
    }


def write_strokes_json(path: str | Path, pages: Sequence[PdfPage], **kwargs) -> None:
    Path(path).write_text(json.dumps(strokes_to_json(pages, **kwargs)) + "\n", encoding="utf-8")

