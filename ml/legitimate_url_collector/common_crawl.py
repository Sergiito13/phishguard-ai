"""Historical captures only. No redirect handling or legitimacy decisions."""

import re
from dataclasses import dataclass, field
from datetime import datetime
from typing import BinaryIO, Iterator

from .inventory import Reject, Row
from .local import LocalSource, decode_json, lines, require, valid_url


@dataclass(frozen=True, slots=True)
class Capture:
    url: str = field(repr=False)
    timestamp: str
    status: int
    verified: bool = field(default=False, init=False)


def _capture(text, cdxj):
    stamp = None
    if cdxj:
        match = re.fullmatch(r"([!-~]+) ([^ ]+) (.+)", text)
        if not match:
            return Reject.FORMAT
        _, stamp, text = match.groups()
    obj = decode_json(text)
    if isinstance(obj, Reject):
        return obj
    if not isinstance(obj, dict):
        return Reject.FORMAT
    if not valid_url(obj.get("url")):
        return Reject.URL
    timestamp = obj.get("timestamp", stamp)
    if (type(timestamp) is not str or not re.fullmatch(r"[0-9]{14}", timestamp)
            or (cdxj and stamp != timestamp)):
        return Reject.TIMESTAMP
    try:
        datetime.strptime(timestamp, "%Y%m%d%H%M%S")
    except ValueError:
        return Reject.TIMESTAMP
    status = obj.get("status")
    if type(status) not in (int, str) or not re.fullmatch(r"[1-5][0-9]{2}", str(status)):
        return Reject.STATUS
    return Capture(obj["url"], timestamp, int(status))


def read_common_crawl(stream: BinaryIO, source: LocalSource) -> Iterator[Row[LocalSource, Capture]]:
    require(source, "cdxj", "cc-jsonl")
    for number, line in enumerate(lines(stream), 1):
        result = line if isinstance(line, Reject) else _capture(line, source.format == "cdxj")
        yield Row(source, number, result)
