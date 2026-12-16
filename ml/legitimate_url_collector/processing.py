"""Conservative URL identity. No implicit suffix provider."""
import re
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from hashlib import sha256
from urllib.parse import urlsplit

from .local import valid_url


def digest(value: str) -> str:
    return sha256(value.encode("utf-8")).hexdigest()


def is_digest(value):
    return type(value) is str and bool(re.fullmatch("[0-9a-f]{64}", value))


def domain_key(value: str) -> str:
    if type(value) is str and value.isascii() and len(value) <= 253:
        host = value.lower()
        labels = host.split(".")
        if (len(labels) >= 2 and labels[-1].isalpha()
                and labels[-1] not in {"localhost", "local", "internal", "lan", "home", "localdomain"}
                and host != "home.arpa" and not host.endswith(".home.arpa")
                and all(not label.startswith("xn--") and re.fullmatch(
                    r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?", label) for label in labels)):
            return host
    raise ValueError("unsupported domain")


@dataclass(frozen=True, slots=True, repr=False)
class Provider:
    version: str
    fingerprint: str
    lookup: Callable[[str], str | None]


@dataclass(frozen=True, slots=True, repr=False)
class Observation:
    original: str | None
    exact: str
    canonical: str
    group: str | None
    grouping: str | None


def normalize(value: str, *, retain=False, provider: Provider | None = None,
              expected_grouping: str | None = None) -> Observation:
    if (type(value) is not str or "?" in value or "#" in value or not valid_url(value)
            or re.search(r"%(?:[01][0-9a-f]|7f)", value, re.I)):
        raise ValueError("unsupported URL")
    parts = urlsplit(value)
    host = domain_key(parts.hostname)
    port = parts.port
    if port and not parts.netloc.endswith(f":{port}"):
        raise ValueError("ambiguous port")
    suffix = f":{port}" if port and port != {"http": 80, "https": 443}[parts.scheme] else ""
    canonical = f"{parts.scheme}://{host}{suffix}{parts.path}"
    group = None
    if (type(provider) is Provider and provider.version == "tldextract==5.4.0/offline/private"
            and is_digest(expected_grouping) and is_digest(provider.fingerprint)
            and provider.fingerprint == expected_grouping):
        try:
            candidate = domain_key(provider.lookup(host))
            if host == candidate or host.endswith("." + candidate):
                group = candidate
        except Exception:
            pass  # A failed trusted lookup provides no eligibility.
    return Observation(value if retain is True else None, digest(value), canonical,
                       group, expected_grouping if group else None)


def unique(rows: Iterable[Observation], *, by: str, limit: int) -> Iterator[Observation]:
    """First occurrence wins across the stream. Abort on overflow, never evict."""
    if by not in ("exact", "canonical") or type(limit) is not int or limit < 1:
        raise ValueError("invalid deduplication policy")
    seen = set()
    for row in rows:
        key = row.exact if by == "exact" else row.canonical
        if key not in seen:
            if len(seen) >= limit:
                raise OverflowError("unique key budget exhausted")
            seen.add(key)
            yield row
