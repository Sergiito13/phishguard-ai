"""Shared controls for explicitly declared binary exports."""

import ipaddress
import json
import math
import re
import unicodedata
from dataclasses import dataclass
from datetime import date
from typing import BinaryIO
from urllib.parse import urlsplit

from .inventory import Reject

LINE_BYTES = 64 * 1024
DOCUMENT_BYTES = 4 * 1024 * 1024
RECORDS = 50_000


@dataclass(frozen=True, slots=True, repr=False)
class LocalSource:
    dataset_id: str
    retrieved_on: date
    authorization_ref: str
    authorized: bool
    format: str

    def __post_init__(self):
        if self.authorized is not True or type(self.retrieved_on) is not date:
            raise ValueError("explicit authorization and retrieval date required")
        for value in (self.dataset_id, self.authorization_ref):
            if type(value) is not str or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,127}", value):
                raise ValueError("opaque dataset and purpose references required")
        if type(self.format) is not str or self.format not in (
            "cdxj", "cc-jsonl", "xml", "xml.gz", "csv", "json", "jsonl"
        ):
            raise ValueError("unknown local format")


def require(source, *formats):
    if type(source) is not LocalSource or source.format not in formats:
        raise TypeError("matching local source required")


class InputError(ValueError):
    """Fatal document failure. Discard all rows from this stream."""

    def __init__(self, reason: Reject):
        self.reason = reason
        super().__init__(reason.value)


def read(stream: BinaryIO, size: int, *, line=False) -> bytes:
    try:
        block = stream.readline(size) if line else stream.read(size)
    except Exception:
        pass
    else:
        if not isinstance(block, bytes) or len(block) > size:
            raise TypeError("bounded binary stream required")
        return block
    # Raising outside the handler also drops sensitive exception context.
    raise OSError("inventory read failed")


def lines(stream: BinaryIO):
    while chunk := read(stream, LINE_BYTES + 2, line=True):
        payload = chunk.removesuffix(b"\r\n" if chunk.endswith(b"\r\n") else b"\n")
        if len(payload) > LINE_BYTES:
            while chunk and not chunk.endswith(b"\n"):
                chunk = read(stream, LINE_BYTES + 2, line=True)
            yield Reject.OVERSIZED
        elif not payload.strip(b" \t\r"):
            yield Reject.BLANK
        else:
            try:
                value = payload.decode("utf-8")
            except UnicodeError:
                value = Reject.ENCODING
            yield value


def document(stream: BinaryIO, limit: int) -> bytes:
    data = bytearray()
    while block := read(stream, min(65536, limit + 1 - len(data))):
        data.extend(block)
        if len(data) > limit:
            raise InputError(Reject.OVERSIZED)
    return bytes(data)


def valid_url(value) -> bool:
    if type(value) is not str or not value or len(value) > 8192:
        return False
    if any(c.isspace() or unicodedata.category(c).startswith("C") for c in value):
        return False
    if re.search(r'[%](?![0-9a-fA-F]{2})|[\\<>"^\x60{}|]', value):
        return False
    try:
        parts = urlsplit(value)
        if parts.scheme not in ("http", "https") or not parts.hostname or parts.port == 0:
            return False
        authority = parts.netloc
        if not authority.isascii() or "@" in authority or authority.endswith(":"):
            return False
        if authority.startswith("["):
            ipaddress.IPv6Address(parts.hostname)
            return bool(re.fullmatch(r"\[[0-9a-fA-F:.]+\](?::[0-9]+)?", authority))
        host = parts.hostname
        if re.fullmatch(r"[0-9.]+", host):
            ipaddress.IPv4Address(host)
        return len(host) <= 253 and all(
            re.fullmatch(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?", label)
            for label in host.split(".")
        )
    except ValueError:
        return False


def _object(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise InputError(Reject.DUPLICATE_KEY)
    return obj


def _finite(token):
    number = float(token)
    if not math.isfinite(number):
        raise ValueError
    return number


def decode_json(text):
    try:
        return json.loads(text, object_pairs_hook=_object, parse_constant=_finite, parse_float=_finite)
    except InputError as error:
        return error.reason
    except (ValueError, RecursionError):
        return Reject.FORMAT
