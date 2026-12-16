"""Declared URL fields in approved, local UTF-8 exports."""

import csv
import re
from dataclasses import dataclass, field
from typing import BinaryIO, Iterator

from .inventory import Reject, Row
from .local import (
    DOCUMENT_BYTES, RECORDS, InputError, LocalSource, decode_json, document,
    lines, require, valid_url,
)

URL_FIELDS = frozenset({"url", "URL", "original_url", "page_url"})
_CELL = r'(?:[^,"\r\n]*|"(?:[^"\r\n]|"")*")'
_ROW = re.compile(_CELL + "(?:," + _CELL + ")*")


@dataclass(frozen=True, slots=True)
class Observation:
    url: str = field(repr=False)
    url_field: str


def _extract(obj, key):
    if isinstance(obj, Reject):
        return obj
    if not isinstance(obj, dict):
        return Reject.FORMAT
    if not valid_url(obj.get(key)):
        return Reject.URL
    return Observation(obj[key], key)


def _csv(line):
    if isinstance(line, Reject):
        return line
    if "\x00" in line or not _ROW.fullmatch(line):
        return Reject.FORMAT
    try:
        return next(csv.reader([line], strict=True))
    except csv.Error:
        return Reject.FORMAT


def _array(stream):
    try:
        data = document(stream, DOCUMENT_BYTES).decode("utf-8")
    except UnicodeError:
        raise InputError(Reject.ENCODING) from None
    items = decode_json(data)
    if isinstance(items, Reject):
        raise InputError(items)
    if not isinstance(items, list):
        raise InputError(Reject.FORMAT)
    if len(items) > RECORDS:
        raise InputError(Reject.RECORD_LIMIT)
    return items


def read_export(stream: BinaryIO, source: LocalSource, *, url_field: str
                ) -> Iterator[Row[LocalSource, Observation]]:
    require(source, "csv", "json", "jsonl")
    if type(url_field) is not str or url_field not in URL_FIELDS:
        raise ValueError("explicit supported URL field required")
    if source.format == "json":
        for number, item in enumerate(_array(stream), 1):
            yield Row(source, number, _extract(item, url_field))
        return

    records = enumerate(lines(stream), 1)
    if source.format == "csv":
        header = _csv(next(records, (0, Reject.HEADER))[1])
        if isinstance(header, Reject):
            raise InputError(header)
        if url_field not in header or len(set(header)) != len(header) or any(
            not name.strip() for name in header
        ):
            raise InputError(Reject.HEADER)
        for number, line in records:
            values = _csv(line)
            if isinstance(values, Reject):
                result = values
            elif len(values) != len(header):
                result = Reject.FIELD_COUNT
            else:
                result = _extract(dict(zip(header, values)), url_field)
            yield Row(source, number, result)
    else:
        for number, line in records:
            item = line if isinstance(line, Reject) else decode_json(line)
            yield Row(source, number, _extract(item, url_field))
