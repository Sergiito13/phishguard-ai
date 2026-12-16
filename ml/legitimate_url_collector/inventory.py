"""Common physical row outcomes for offline readers."""

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from enum import StrEnum
from typing import Generic, TypeVar


class Reject(StrEnum):
    OVERSIZED = "oversized"
    BLANK = "blank"
    FIELD_COUNT = "field_count"
    RANK = "rank"
    DOMAIN = "domain"
    FORMAT = "format"
    ENCODING = "encoding"
    DUPLICATE_KEY = "duplicate_key"
    URL = "url"
    TIMESTAMP = "timestamp"
    STATUS = "status"
    HEADER = "header"
    XML = "xml"
    INDEX = "index_unsupported"
    GZIP = "gzip"
    RECORD_LIMIT = "record_limit"


T = TypeVar("T")
S = TypeVar("S")


@dataclass(frozen=True, slots=True)
class Row(Generic[S, T]):
    source: S
    line: int
    outcome: T | Reject


def count_rows(rows: Iterable[Row[S, T]]) -> Counter[str]:
    """Consume once, counting parsed observations and each rejection reason."""
    counts: Counter[str] = Counter(parsed=0, rejected=0)
    for row in rows:
        if isinstance(row.outcome, Reject):
            counts["rejected"] += 1
            counts[row.outcome.value] += 1
        else:
            counts["parsed"] += 1
    return counts
