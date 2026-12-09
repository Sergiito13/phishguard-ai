"""PhishGuard V10G: OFFLINE pilot matching CERT Polska phishing domain feed.

This is a risk *corroboration signal* at hostname / domain-group granularity,
NOT URL-level ground truth, a benign signal, or training eligibility.

The feed must be separately downloaded by the user from the official CERT.PL
source, checked for allowed use and kept in the ignored local candidates folder.
No network calls, DNS lookups, URL visits, train/validation/test access, or
model changes. URL-level matches live only in ignored local data.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sqlite3
from collections import Counter, defaultdict
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit

BASE = Path(__file__).resolve().parents[1]
LOCAL = BASE / "data" / "candidate_sources"
REPORTS = BASE / "reports"
V10D = LOCAL / "v10" / "v10d_provenance.sqlite"
V10E = LOCAL / "v10" / "v10e_label_evidence.sqlite"
DEFAULT_FEED = LOCAL / "v10g" / "certpl_domains.txt"
DEFAULT_MATCHES = LOCAL / "v10g" / "certpl_matches.csv"
FEED_SOURCE = "https://hole.cert.pl/domains/v2/domains.txt"
MAX_LINES = 2_000_000
MAX_LINE = 1024
CATEGORIES = (
    "provider_phishing_claim_review", "other_phishing_claim_review",
    "unlabeled_review", "unlabeled_in_phishing_claim_group",
    "benign_claim_review", "conflicting_claims_quarantine",
)
# Keep unparseable candidate hostnames distinct from genuine "not listed" URLs.
# V10D's structural URL normalizer intentionally accepts some hostname forms
# that are stricter than this CERT Polska hostname-only comparison format.
# Neither an invalid hostname nor a feed non-match establishes benignness.
KIND = (
    "exact_hostname", "subdomain_of_listed_hostname", "same_registered_group",
    "no_match", "unmatchable_hostname",
)
POSITIVE_MATCH_KINDS = frozenset(KIND[:3])
HEX = re.compile(r"^[0-9a-f]{64}$")


def require_inside(path: Path, parent: Path) -> Path:
    resolved, root = path.resolve(), parent.resolve()
    if not resolved.is_relative_to(root):
        raise ValueError(f"File must remain inside {root}")
    return resolved


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_hostname(value: str) -> str | None:
    """Strictly parse a hostname (no scheme, port, path, wildcard or IP)."""
    if not isinstance(value, str):
        return None
    value = value.strip().rstrip(".")
    if not value or len(value) > 1024 or any(ch.isspace() for ch in value):
        return None
    if any(ch in value for ch in "/\\:@?*#[]"):
        return None
    try:
        host = value.encode("idna").decode("ascii").lower()
        labels = host.split(".")
        if (len(host) > 253 or len(labels) < 2 or any(
            not item or len(item) > 63 or not re.fullmatch(r"[a-z0-9](?:[a-z0-9-]*[a-z0-9])?", item)
            for item in labels
        )):
            return None
    except (UnicodeError, ValueError):
        return None
    # Disallow numeric-only TLDs, local names and IP-like hosts.
    if host.endswith(".local") or host.endswith(".localhost") or labels[-1].isdigit():
        return None
    return host


def load_feed(path: Path, *, max_lines: int = MAX_LINES) -> tuple[set[str], Counter]:
    require_inside(path, LOCAL)
    if not path.is_file() or path.suffix.lower() != ".txt":
        raise FileNotFoundError("Expected an existing local .txt domain feed")
    if max_lines < 1:
        raise ValueError("Invalid maximum feed line count")
    hosts: set[str] = set()
    stats = Counter()
    with path.open("r", encoding="utf-8-sig", errors="replace") as handle:
        for i, raw in enumerate(handle, 1):
            if i > max_lines:
                raise ValueError("Feed exceeded explicit line bound")
            stats["feed_lines"] += 1
            if len(raw) > MAX_LINE:
                stats["invalid_lines"] += 1
                continue
            item = raw.strip()
            if not item or item.startswith("#"):
                stats["comment_or_empty"] += 1
                continue
            host = canonical_hostname(item)
            if host is None:
                stats["invalid_lines"] += 1
                continue
            if host in hosts:
                stats["duplicate_lines"] += 1
            else:
                hosts.add(host)
    if not hosts:
        raise ValueError("Feed contained no valid domain entries")
    stats["unique_listed_hosts"] = len(hosts)
    return hosts, stats


def source_group(host: str) -> str:
    from stage_large_scale_corpus_v10 import default_grouper
    return default_grouper("https://" + host + "/")


def build_feed_groups(hosts: set[str]) -> tuple[set[str], int]:
    groups = set()
    unresolved = 0
    for host in hosts:
        group = source_group(host)
        if group:
            groups.add(group)
        else:
            unresolved += 1
    return groups, unresolved


def classify_hostname(host: str, candidate_group: str, hosts: set[str], groups: set[str]) -> str:
    if host in hosts:
        return "exact_hostname"
    # Only a child of a listed HOST; dot boundary avoids example.com.evil.test.
    labels = host.split(".")
    for i in range(1, len(labels) - 1):
        if ".".join(labels[i:]) in hosts:
            return "subdomain_of_listed_hostname"
    if candidate_group and candidate_group in groups:
        return "same_registered_group"
    return "no_match"


def read_only_db(path: Path) -> sqlite3.Connection:
    if not path.is_file():
        raise FileNotFoundError(path)
    return sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)


def schema(db: sqlite3.Connection, table: str, required: set[str]) -> None:
    cols = {r[1] for r in db.execute(f"PRAGMA table_info({table})")}
    if not required.issubset(cols):
        raise ValueError(f"Missing columns in {table}: {sorted(required - cols)}")


def analyze(feed_path: Path = DEFAULT_FEED, v10d_path: Path = V10D,
            v10e_path: Path = V10E, matches_path: Path = DEFAULT_MATCHES,
            report_dir: Path = REPORTS, *, max_lines: int = MAX_LINES) -> tuple[dict, list[Path]]:
    """Read V10D/V10E read-only and write review-only data, never labels."""
    for p in (feed_path, v10d_path, v10e_path, matches_path):
        require_inside(p, LOCAL)
    if report_dir.resolve() != REPORTS.resolve():
        raise ValueError("Aggregate reports must remain in ml/reports")
    if matches_path.suffix.lower() != ".csv":
        raise ValueError("Matches output must be a local .csv")
    if matches_path.resolve() in {feed_path.resolve(), v10d_path.resolve(), v10e_path.resolve()}:
        raise ValueError("Matches output overlaps an input")
    if matches_path.exists() or Path(str(matches_path) + ".partial").exists():
        raise FileExistsError("Review CSV already exists; choose a different --matches")
    if not v10d_path.is_file() or not v10e_path.is_file():
        raise FileNotFoundError("Missing V10D/V10E databases")
    hosts, feed_stats = load_feed(feed_path, max_lines=max_lines)
    feed_groups, unresolved = build_feed_groups(hosts)
    source_hash = sha256_file(feed_path)
    v10d_hash = sha256_file(v10d_path)
    v10e_hash = sha256_file(v10e_path)
    fp = hashlib.sha256(json.dumps([source_hash, v10d_hash, v10e_hash], separators=(",", ":")).encode()).hexdigest()[:12]
    prefix = f"certpl_crosscheck_v10g_{fp}"
    report_paths = [report_dir / f"{prefix}_overview.csv", report_dir / f"{prefix}_by_category.csv",
                    report_dir / f"{prefix}_manifest.json"]
    if any(p.exists() or Path(str(p) + ".partial").exists() for p in report_paths):
        raise FileExistsError("Aggregate reports for these inputs already exist")
    with closing(read_only_db(v10d_path)) as d, closing(read_only_db(v10e_path)) as e:
        schema(d, "urls", {"url_hash", "url", "group_key"})
        schema(e, "decisions", {"url_hash", "group_key", "category"})
        schema(e, "audit_meta", {"key", "value"})
        if d.execute("PRAGMA quick_check").fetchone()[0] != "ok" or e.execute("PRAGMA quick_check").fetchone()[0] != "ok":
            raise ValueError("Input database integrity check failed")
        meta = e.execute("SELECT value FROM audit_meta WHERE key='input_database_sha256'").fetchone()
        if not meta or meta[0] != v10d_hash:
            raise ValueError("V10E database does not correspond to V10D input")
        # No TRAIN/TEST/VALIDATION reads. V10E-only hashes carry category but no URL.
        decisions = {r[0]: (r[1], r[2]) for r in e.execute("SELECT url_hash, group_key, category FROM decisions")}
        counts = Counter()
        by_category: dict[str, Counter] = defaultdict(Counter)
        saved = 0
        matches_path.parent.mkdir(parents=True, exist_ok=True)
        partial = Path(str(matches_path) + ".partial")
        try:
            with partial.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=["url_hash", "review_category", "match_kind", "candidate_hostname", "registered_group"])
                writer.writeheader()
                for url_hash, url, group in d.execute("SELECT url_hash,url,group_key FROM urls ORDER BY url_hash"):
                    if not HEX.fullmatch(url_hash) or url_hash not in decisions or decisions[url_hash][0] != group:
                        raise ValueError("V10D and V10E hashes/groups are inconsistent")
                    category = decisions[url_hash][1]
                    if category not in CATEGORIES:
                        raise ValueError("Unexpected V10E review category")
                    # Some URLs accepted into V10D have host syntax that the
                    # strictly domain-only CERT.PL matcher cannot represent
                    # (e.g. underscores in DNS names). This is a *candidate
                    # quality issue*, NOT a corpus integrity failure. Preserve
                    # the record and expose only an aggregate reject count.
                    # A URL that cannot be parsed here is never a feed non-match
                    # and is never exported as a positive match.
                    try:
                        candidate_hostname = urlsplit(url).hostname or ""
                    except ValueError:
                        candidate_hostname = ""
                    host = canonical_hostname(candidate_hostname)
                    kind = (
                        classify_hostname(host, group, hosts, feed_groups)
                        if host is not None else "unmatchable_hostname"
                    )
                    counts[kind] += 1
                    by_category[category][kind] += 1
                    if kind in POSITIVE_MATCH_KINDS:
                        writer.writerow({"url_hash": url_hash, "review_category": category,
                                         "match_kind": kind, "candidate_hostname": host,
                                         "registered_group": group})
                        saved += 1
            if len(decisions) != sum(counts.values()):
                raise ValueError("V10D and V10E candidate counts differ")
            partial.replace(matches_path)
        except Exception:
            partial.unlink(missing_ok=True)
            raise
    overview = {
        "candidate_urls": sum(counts.values()),
        "feed_lines": int(feed_stats["feed_lines"]),
        "unique_listed_hosts": len(hosts),
        "unique_listed_registered_groups": len(feed_groups),
        "feed_unresolved_groups": unresolved,
        "invalid_feed_lines": int(feed_stats["invalid_lines"]),
        "duplicate_feed_lines": int(feed_stats["duplicate_lines"]),
        "exact_hostname": counts["exact_hostname"],
        "subdomain_of_listed_hostname": counts["subdomain_of_listed_hostname"],
        "same_registered_group": counts["same_registered_group"],
        "no_match": counts["no_match"],
        "unmatchable_hostname": counts["unmatchable_hostname"],
        "review_rows_local_only": saved,
        "independently_verified_labels": 0,
        "training_eligible": 0,
        "train_rows_added": 0,
    }
    by_cat = [{"review_category": c, **{k: by_category[c][k] for k in KIND}} for c in CATEGORIES]
    manifest = {
        "kind": "phishguard_certpl_offline_crosscheck_v10g",
        "schema_version": 1,
        "source_name": "CERT Polska Warning List",
        "source_page": "https://cert.pl/en/warning-list/",
        "source_feed": FEED_SOURCE,
        "acquisition_method": "manual_download_not_by_script",
        "input_fingerprints": {"certpl_sha256": source_hash, "v10d_sha256": v10d_hash, "v10e_sha256": v10e_hash},
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "match_semantics": {
            "exact_hostname": "same hostname in official domain-only feed (not URL-level proof)",
            "subdomain_of_listed_hostname": "candidate hostname child of a listed hostname (not URL-level proof)",
            "same_registered_group": "related registered domain-group ONLY; may be shared infrastructure",
            "unmatchable_hostname": "candidate hostname not comparable with strict CERT.PL host syntax; counted separately and not matched",
        },
        "no_benign_inference_from_nonmatch": True,
        "unmatchable_candidates_never_treated_as_feed_nonmatches": True,
        "not_independent_url_label_verification": True,
        "no_training_promotion": True,
        "no_network_access": True,
        "no_train_validation_test_reads": True,
        "no_url_or_domain_in_aggregate_reports": True,
        "sensitive_candidate_matches_only_local": True,
        "note": "External domain alerts are signals for review; a listing cannot prove the particular candidate URL is phishing. No match cannot prove benign.",
    }
    report_dir.mkdir(parents=True, exist_ok=True)
    outputs = []
    for path, rows, fields in (
        (report_paths[0], [overview], list(overview)),
        (report_paths[1], by_cat, ["review_category", *KIND]),
    ):
        with path.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)
        outputs.append(path)
    report_paths[2].write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    outputs.append(report_paths[2])
    return overview, outputs


def main(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--feed", type=Path, default=DEFAULT_FEED)
    parser.add_argument("--v10d", type=Path, default=V10D)
    parser.add_argument("--v10e", type=Path, default=V10E)
    parser.add_argument("--matches", type=Path, default=DEFAULT_MATCHES)
    parser.add_argument("--max-lines", type=int, default=MAX_LINES)
    args = parser.parse_args(argv)
    try:
        result, reports = analyze(args.feed, args.v10d, args.v10e, args.matches, max_lines=args.max_lines)
    except (ValueError, FileNotFoundError, FileExistsError, OSError, sqlite3.Error) as err:
        parser.exit(1, f"V10G stopped safely: {err}\n")
    print("PHISHGUARD V10G — CERT POLSKA OFFLINE PHISHING DOMAIN CROSS-CHECK")
    for key, value in result.items():
        print(f"{key}: {value:,}")
    print(f"Sensitive LOCAL review matches (DO NOT COMMIT): {args.matches}")
    for report in reports:
        print("Aggregate report:", report)
    print("All results are review signals only; no labels automatically verified or promoted.")


if __name__ == "__main__":
    main()
