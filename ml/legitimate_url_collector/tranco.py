"""Read caller-supplied local Tranco data without inferring admission."""

import re
from collections.abc import Iterator
from dataclasses import dataclass, field
from datetime import date
from typing import BinaryIO, Literal

from .inventory import Reject, Row

MAX_ROW_BYTES = 1024
_LABEL = re.compile(rb"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?")


@dataclass(frozen=True, slots=True)
class TrancoSource:
    list_id: str
    retrieved_on: date
    authorization_ref: str = field(repr=False)
    authorized: Literal[True]
    source: Literal["Tranco"] = field(default="Tranco", init=False)

    def __post_init__(self) -> None:
        if self.authorized is not True:
            raise ValueError("explicit use authorization required")
        if type(self.retrieved_on) is not date:
            raise ValueError("retrieval date required")
        if (
            not isinstance(self.list_id, str)
            or not re.fullmatch(r"[A-Za-z0-9]{1,64}", self.list_id)
            or self.list_id.lower() in {"latest", "current", "today", "default"}
        ):
            raise ValueError("stable Tranco list ID required")
        if not isinstance(self.authorization_ref, str) or not re.fullmatch(
            r"[A-Za-z0-9][A-Za-z0-9._:-]{0,127}", self.authorization_ref
        ):
            raise ValueError("authorization evidence reference required")


@dataclass(frozen=True, slots=True)
class RankedDomain:
    rank: int
    domain: str = field(repr=False)


def _parse(payload: bytes) -> RankedDomain | Reject:
    if not payload.strip():
        return Reject.BLANK
    if payload.count(b",") != 1:
        return Reject.FIELD_COUNT
    rank, domain = payload.split(b",")
    if not re.fullmatch(rb"[1-9][0-9]{0,6}", rank) or int(rank) > 1_000_000:
        return Reject.RANK
    domain = domain.lower()
    labels = domain.split(b".")
    if len(domain) > 253 or len(labels) < 2 or not labels[-1].isalpha():
        return Reject.DOMAIN
    if any(label.startswith(b"xn--") or not _LABEL.fullmatch(label) for label in labels):
        return Reject.DOMAIN
    return RankedDomain(int(rank), domain.decode("ascii"))


def read_tranco(stream: BinaryIO, source: TrancoSource) -> Iterator[Row[TrancoSource, RankedDomain]]:
    """Yield one outcome per physical line. The caller owns the binary stream."""
    if not isinstance(source, TrancoSource):
        raise TypeError("Tranco source required")
    line = 0
    while True:
        try:
            # Leave space for CRLF and drain long records without retaining them.
            chunk = stream.readline(MAX_ROW_BYTES + 2)
            if not isinstance(chunk, bytes):
                raise TypeError("binary stream required")
            if not chunk:
                return
            line += 1
            ending = b"\r\n" if chunk.endswith(b"\r\n") else b"\n"
            payload = chunk.removesuffix(ending)
            outcome: RankedDomain | Reject
            if len(payload) > MAX_ROW_BYTES:
                while chunk and not chunk.endswith(b"\n"):
                    chunk = stream.readline(MAX_ROW_BYTES + 2)
                outcome = Reject.OVERSIZED
            else:
                outcome = _parse(payload)
        except (OSError, ValueError):
            raise OSError("inventory read failed") from None
        yield Row(source, line, outcome)
