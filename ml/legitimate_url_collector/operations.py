"""One authorized snapshot per transaction. Only aggregate observations leave memory."""
import hmac
from collections import Counter
from datetime import date

from .admission import SCHEMA
from .common_crawl import read_common_crawl
from .evidence import State
from .exports import URL_FIELDS, read_export
from .inventory import Reject
from .local import LocalSource, decode_json
from .persistence import checked, encode, storage, transaction
from .processing import domain_key, normalize
from .sitemap import read_sitemap
from .tranco import RankedDomain, TrancoSource, read_tranco

MAX_BYTES = 16 * 1024 * 1024
MAX_ROWS = 100_000
MAX_UNIQUE = 50_000
PROTOCOL = "luc-provisional-v1/" + SCHEMA
FIELDS = ("rows", "parsed", "rejected", "unsupported", "duplicates", State.PENDING.value)


class Bounded:
    def __init__(self, stream, key):
        self.stream = stream
        self.size = 0
        self.digest = hmac.new(key, digestmod="sha256")

    def _take(self, method, size):
        if size < 0:
            raise ValueError
        data = method(min(size, MAX_BYTES + 1 - self.size))
        self.size += len(data)
        if self.size > MAX_BYTES:
            raise OverflowError
        self.digest.update(data)
        return data

    def read(self, size):
        return self._take(self.stream.read, size)

    def readline(self, size):
        return self._take(self.stream.readline, size)


def configuration(path):
    with path.open("rb") as stream:
        raw = stream.read(16385)
    if len(raw) > 16384:
        raise ValueError
    config = decode_json(raw.decode("utf-8"))
    required = {"dataset_id", "retrieved_on", "authorization_ref", "authorized", "format"}
    if type(config) is not dict:
        raise ValueError
    fmt = config.get("format")
    if fmt in ("csv", "json", "jsonl"):
        required.add("url_field")
        if config.get("url_field") not in URL_FIELDS:
            raise ValueError
    if config.keys() != required:
        raise ValueError
    stamp = date.fromisoformat(config["retrieved_on"])
    if stamp.isoformat() != config["retrieved_on"]:
        raise ValueError
    args = config["dataset_id"], stamp, config["authorization_ref"], config["authorized"]
    source = TrancoSource(*args) if fmt == "tranco" else LocalSource(*args, fmt)
    return config, source


def records(stream, source, config):
    fmt = config["format"]
    if fmt == "tranco":
        return read_tranco(stream, source)
    if fmt in ("xml", "xml.gz"):
        return read_sitemap(stream, source)
    if fmt in ("cc-jsonl", "cdxj"):
        return read_common_crawl(stream, source)
    return read_export(stream, source, url_field=config["url_field"])


def summarize(rows, ledger):
    counts = dict.fromkeys(FIELDS, 0)
    seen = set()
    for row in rows:
        counts["rows"] += 1
        if counts["rows"] > MAX_ROWS:
            raise OverflowError
        item = row.outcome
        if isinstance(item, Reject):
            counts["rejected"] += 1
        else:
            counts["parsed"] += 1
            if isinstance(item, RankedDomain):
                counts["rank_min"] = min(counts.get("rank_min", item.rank), item.rank)
                counts["rank_max"] = max(counts.get("rank_max", item.rank), item.rank)
            try:
                identity = (domain_key(item.domain) if isinstance(item, RankedDomain)
                            else normalize(item.url).canonical)
            except ValueError:
                counts["unsupported"] += 1
            else:
                token = ledger.identity(b"canonical", identity.encode())
                if token in seen:
                    counts["duplicates"] += 1
                else:
                    seen.add(token)
                    counts[State.PENDING.value] += 1
        # Invalid records lack reliable identities. Charge each as distinct.
        if len(seen) + counts["rejected"] + counts["unsupported"] > MAX_UNIQUE:
            raise OverflowError
    return counts


def ingest(root, config_file, inventory):
    root = storage(root)
    config_path = checked(config_file)
    if config_path.is_relative_to(root):
        raise ValueError
    config, source = configuration(config_path)
    path = checked(inventory)
    if path == config_path or path.is_relative_to(root) or path.stat().st_size > MAX_BYTES:
        raise ValueError
    with transaction(root) as ledger:
        with path.open("rb") as stream:
            bounded = Bounded(stream, ledger.identity(b"artifact", b"v1"))
            counts = summarize(records(bounded, source, config), ledger)
            if bounded.read(1) or bounded.size != path.stat().st_size:
                raise ValueError
        snapshot = ledger.identity(b"snapshot", encode(config["dataset_id"]))
        created = ledger.save(snapshot, {
            "protocol": PROTOCOL, "format": config["format"],
            "binding": ledger.identity(b"claims", encode(config)).hex(),
            "bytes": bounded.size, "digest": bounded.digest.hexdigest(), "counts": counts,
        })
    return {"new_snapshot": created, "provisional": counts}


def report(root):
    totals = Counter(dict.fromkeys(FIELDS, 0))
    snapshots = 0
    with transaction(root) as ledger:
        for counts in ledger.reports():
            snapshots += 1
            for field in FIELDS:
                totals[field] += counts[field]
            if "rank_min" in counts:
                totals["rank_min"] = min(totals.get("rank_min", counts["rank_min"]), counts["rank_min"])
                totals["rank_max"] = max(totals.get("rank_max", counts["rank_max"]), counts["rank_max"])
    return {"snapshots": snapshots, "provisional": dict(totals)}
