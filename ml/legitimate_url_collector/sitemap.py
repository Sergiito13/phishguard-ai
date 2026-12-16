"""Atomic, bounded local sitemap documents."""

import re
import zlib
from dataclasses import dataclass, field
from datetime import datetime
from typing import BinaryIO
from xml.parsers import expat

from .inventory import Reject, Row
from .local import DOCUMENT_BYTES, RECORDS, InputError, LocalSource, document, require, valid_url

COMPRESSED_BYTES = 1024 * 1024
ORDER = ("loc", "lastmod", "changefreq", "priority")
NS = "http://www.sitemaps.org/schemas/sitemap/0.9"


@dataclass(frozen=True, slots=True)
class Location:
    url: str = field(repr=False)
    lastmod: str | None = field(default=None, repr=False)


def _inflate(data):
    decoder = zlib.decompressobj(16 + zlib.MAX_WBITS)
    try:
        raw = decoder.decompress(data, DOCUMENT_BYTES + 1)
    except zlib.error:
        raise InputError(Reject.GZIP) from None
    if len(raw) > DOCUMENT_BYTES:
        raise InputError(Reject.OVERSIZED)
    if not decoder.eof or decoder.unused_data:
        raise InputError(Reject.GZIP)
    return raw


def _invalid(*args):
    raise InputError(Reject.XML)


def _declaration(version, encoding, standalone):
    if version != "1.0" or (encoding is not None and encoding.lower() != "utf-8"):
        _invalid()


def _namespace(prefix, uri):
    if uri != NS:
        _invalid()


def _date(value):
    if not re.fullmatch(
        r"[0-9]{4}-[0-9]{2}-[0-9]{2}(?:T[0-9]{2}:[0-5][0-9]:[0-5][0-9]"
        r"(?:\.[0-9]+)?(?:Z|[+-](?:(?:0[0-9]|1[0-3]):[0-5][0-9]|14:00)))?", value
    ):
        _invalid()
    try:
        datetime.fromisoformat(value)
    except ValueError:
        raise InputError(Reject.XML) from None


def read_sitemap(stream: BinaryIO, source: LocalSource) -> tuple[Row[LocalSource, Location], ...]:
    require(source, "xml", "xml.gz")
    raw = (_inflate(document(stream, COMPRESSED_BYTES)) if source.format == "xml.gz"
           else document(stream, DOCUMENT_BYTES))
    try:
        xml = raw.decode("utf-8-sig")
    except UnicodeError:
        raise InputError(Reject.ENCODING) from None
    if "\x00" in xml or xml.startswith("\ufeff"):
        _invalid()

    rows = []
    stack = []
    fields = {}
    chunks = []

    def start(name, attrs):
        if attrs or not name.startswith(NS + " "):
            _invalid()
        tag = name.removeprefix(NS + " ")
        if not stack:
            if tag == "sitemapindex":
                raise InputError(Reject.INDEX)
            if tag != "urlset":
                _invalid()
        elif stack == ["urlset"]:
            if tag != "url":
                _invalid()
            if len(rows) >= RECORDS:
                raise InputError(Reject.RECORD_LIMIT)
            fields.clear()
        elif stack == ["urlset", "url"]:
            if (tag not in ORDER or (not fields and tag != "loc")
                    or (fields and ORDER.index(tag) <= ORDER.index(next(reversed(fields))))):
                _invalid()
            chunks.clear()
        else:
            _invalid()
        stack.append(tag)

    def characters(text):
        if len(stack) == 3:
            chunks.append(text)
        elif text.strip(" \t\r\n"):
            _invalid()

    def end(name):
        tag = stack.pop()
        if tag in ORDER:
            value = "".join(chunks)
            if tag == "lastmod":
                _date(value)
            elif tag == "changefreq":
                if value not in ("always", "hourly", "daily", "weekly", "monthly", "yearly", "never"):
                    _invalid()
            elif tag == "priority":
                if not re.fullmatch(r"[+]?(?:0*1(?:\.0*)?|0+(?:\.[0-9]*)?|\.[0-9]+)|-0+(?:\.0*)?", value.strip(" \t\r\n")):
                    _invalid()
            fields[tag] = value
        elif tag == "url":
            if "loc" not in fields:
                _invalid()
            loc = fields["loc"]
            result = Location(loc, fields.get("lastmod")) if valid_url(loc) else Reject.URL
            rows.append(Row(source, len(rows) + 1, result))
        elif not rows:
            _invalid()

    parser = expat.ParserCreate(namespace_separator=" ")
    parser.XmlDeclHandler = _declaration
    parser.StartNamespaceDeclHandler = _namespace
    parser.StartDoctypeDeclHandler = _invalid
    parser.EntityDeclHandler = _invalid
    parser.ExternalEntityRefHandler = _invalid
    parser.ProcessingInstructionHandler = _invalid
    parser.StartCdataSectionHandler = _invalid
    parser.StartElementHandler = start
    parser.EndElementHandler = end
    parser.CharacterDataHandler = characters
    try:
        parser.Parse(xml, True)
    except expat.ExpatError:
        raise InputError(Reject.XML) from None
    return tuple(rows)
