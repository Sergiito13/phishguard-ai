"""Aggregate receipt verifier and trusted in-process record checker boundary."""
import hmac
import json
import re
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta
from urllib.parse import urlsplit

from .evidence import Evidence, Purpose, State, review, utc
from .processing import Observation, digest, domain_key, is_digest, normalize

SCHEMA = "v21.2.5-receipt-v1"
BINDINGS = ("protected", "candidates", "protocol", "grouping", "rights")
COVERAGE = ("train", "extension", "private_v19_overlay", "test", "validation",
            "v2_validation", "v3_validation", "mapping", "pilot", "vn_test",
            "vn_val", "frozen", "manual")


@dataclass(frozen=True, slots=True, repr=False)
class Request:
    record_id: str
    exact: str
    canonical_digest: str
    group_digest: str
    evidence_digest: str
    purpose: Purpose
    bindings: tuple[tuple[str, str], ...]
    receipt_mac: str
    quarantine_required: tuple[str, ...]


@dataclass(frozen=True, slots=True, repr=False)
class Decision:
    request: Request
    collision: bool | None
    opposite_label: bool | None
    quarantine_verified: tuple[str, ...] = ()


def _object(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate key")
    return result


def _verify(raw, key, live, now):
    if (type(raw) is not bytes or len(raw) > 16384 or type(key) is not bytes or not key
            or type(live) is not dict or live.keys() != set(BINDINGS)
            or not all(is_digest(v) for v in live.values())):
        return None
    body = json.loads(raw.decode("utf-8"), object_pairs_hook=_object)
    if type(body) is not dict or body.keys() != {"schema", "bindings", "observed_at", "coverage", "mac"}:
        return None
    mac = body.pop("mac")
    payload = json.dumps(body, sort_keys=True, separators=(",", ":")).encode("ascii")
    if not is_digest(mac) or not hmac.compare_digest(mac, hmac.digest(key, payload, "sha256").hex()):
        return None
    coverage = body["coverage"]
    if (body["schema"] != SCHEMA or body["bindings"] != live or type(coverage) is not dict
            or coverage.keys() != set(COVERAGE)
            or any(v not in ("exact_and_group", "group_quarantine", "blocked")
                   for v in coverage.values()) or "blocked" in coverage.values()):
        return None
    stamp = body["observed_at"]
    if not re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z", stamp):
        return None
    if not timedelta() <= now - datetime.fromisoformat(stamp) <= timedelta(hours=24):
        return None
    return mac, tuple(name for name in COVERAGE if coverage[name] == "group_quarantine")


def assess(raw: bytes, *, key: bytes, live: dict[str, str], now: datetime,
           record_id: str, row: Observation, evidence: Evidence, purpose: Purpose,
           checker: Callable[[Request], Decision] | None = None) -> State:
    """Only trusted host code supplies live context, key, clock and synchronous checker."""
    try:
        if (not utc(now) or type(row) is not Observation or not is_digest(row.exact)
                or type(record_id) is not str or not re.fullmatch("[A-Za-z0-9_-]{1,96}", record_id)
                or purpose not in (Purpose.EVALUATION, Purpose.TRAINING)):
            return State.PENDING
        verified = _verify(raw, key, live, now)
        if not verified:
            return State.PENDING
        mac, required = verified
        result = review(evidence, row.exact, purpose, now)
        if result.state is State.EXCLUDED:
            return State.EXCLUDED
        if (checker is None or row.grouping != live["grouping"] or not row.group
                or domain_key(row.group) != row.group or normalize(row.canonical).canonical != row.canonical):
            return State.PENDING
        host = urlsplit(row.canonical).hostname
        if host is None or (host != row.group and not host.endswith("." + row.group)):
            return State.PENDING
        if row.original is not None:
            original = normalize(row.original)
            if original.exact != row.exact or original.canonical != row.canonical:
                return State.PENDING
        if type(evidence) is not Evidence or evidence.exact != row.exact:
            return State.PENDING
        snapshot = json.dumps(asdict(evidence), sort_keys=True, separators=(",", ":"),
                              default=datetime.isoformat)
        request = Request(record_id, row.exact, digest(row.canonical), digest(row.group),
                          digest(snapshot), purpose, tuple((k, live[k]) for k in BINDINGS), mac, required)
        decision = checker(request)
        if type(decision) is not Decision or decision.request != request:
            return State.PENDING
        if decision.collision is True or decision.opposite_label is True:
            return State.EXCLUDED
        if (type(decision.quarantine_verified) is tuple and decision.quarantine_verified == required
                and decision.collision is False and decision.opposite_label is False):
            return result.state
    except Exception:
        return State.PENDING
    return State.PENDING
