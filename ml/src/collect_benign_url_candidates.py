r"""Collect *unverified* public URL candidates from manually approved HTTPS sitemaps.

This is a constrained, metadata-only collector: it never visits listed pages,
never assigns benign labels, never edits training data, and never opens held-out
validation/test splits. Only the provided sitemap host and its robots.txt are
fetched. Data-level output (URLs) must stay inside the ignored candidate folder.

Usage (repository root):
  .\.venv\Scripts\python.exe ml/src/collect_benign_url_candidates.py \
      --sources ml/data/candidate_sources/benign/sources.csv
"""

from __future__ import annotations

import argparse
import csv
import gzip
import ipaddress
import random
import re
import socket
import urllib.error
import urllib.request
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit
from urllib.robotparser import RobotFileParser
from xml.etree import ElementTree

BASE_DIR = Path(__file__).resolve().parents[1]
LOCAL_DIRECTORY = BASE_DIR / "data" / "candidate_sources" / "benign"
DEFAULT_OUTPUT = LOCAL_DIRECTORY / "collected_unverified.csv"
DEFAULT_SUMMARY = BASE_DIR / "reports" / "benign_collection_summary.csv"
MANIFEST_COLUMNS = ("source_id", "sitemap_url", "source_reference", "license")
OUTPUT_COLUMNS = ("url", "source_id", "source_reference", "license", "collected_at")
SUMMARY_COLUMNS = (
    "source_id", "sitemaps_fetched", "urls_seen", "urls_collected",
    "urls_rejected", "urls_sampled_out", "locale_buckets_seen", "status",
)
UA = "PhishGuardAI-SitemapResearch/0.1"
MAX_XML_BYTES = 16_000_000
MAX_UNCOMPRESSED_BYTES = 16_000_000
# A bounded full-sitemap pass prevents sampling only the first locale/path.
MAX_SCANNED_URLS = 200_000
MAX_BALANCED_OUTPUT_URLS = 5_000
MAX_LOCALE_BUCKETS = 64
LOCALE_PREFIX_RE = re.compile(r"^[a-z]{2}(?:-[a-z]{2})?$", re.IGNORECASE)
SOURCE_ID_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{1,63}$")
REJECTED_HOST_SUFFIXES = (".local", ".localhost", ".internal", ".lan", ".home", ".onion", ".test", ".example", ".invalid")


class SourceFailure(ValueError):
    """The collection of a source failed; no data from that source is approved."""


@dataclass(frozen=True)
class Source:
    source_id: str
    sitemap_url: str
    source_reference: str
    license: str


def https_url(url: str) -> tuple[str, str]:
    """Validate a public-looking HTTPS URL. Does not resolve its DNS."""
    if not isinstance(url, str) or not url or len(url) > 2048 or any(c.isspace() for c in url):
        raise ValueError("Invalid URL")
    try:
        parsed = urlsplit(url)
        host = parsed.hostname
        port = parsed.port
    except ValueError as exc:
        raise ValueError("Invalid URL") from exc
    if (parsed.scheme.lower() != "https" or not host or parsed.username is not None
            or parsed.password is not None or port not in (None, 443)
            or parsed.fragment or parsed.netloc.endswith(".")):
        raise ValueError("Expected an HTTPS URL without credentials or nonstandard port")
    try:
        ascii_host = host.encode("idna").decode("ascii").lower()
        ipaddress.ip_address(ascii_host)
    except UnicodeError as exc:
        raise ValueError("Invalid hostname") from exc
    except ValueError:
        pass
    else:
        raise ValueError("IP literal URLs are not permitted")
    if ("." not in ascii_host or ascii_host.startswith(".")
            or ".." in ascii_host or ascii_host.endswith(REJECTED_HOST_SUFFIXES)
            or any(not re.fullmatch(r"[a-z0-9-]{1,63}", part)
                   or part.startswith("-") or part.endswith("-")
                   for part in ascii_host.split("."))):
        raise ValueError("Non-public hostname")
    return url, ascii_host


def canonical_candidate(url: str, host: str) -> str | None:
    """Accept only HTTPS paths from the exact declared host, without query/fragment.

    URLs with queries are omitted rather than altered, avoiding accidental
    collection of possible tokens and avoiding changing their meaning.
    """
    try:
        _, other_host = https_url(url)
        parsed = urlsplit(url)
    except ValueError:
        return None
    if (other_host != host or parsed.query or parsed.path in ("", "/")
            or len(url) > 2048 or parsed.path.startswith("//")):
        return None
    return urlunsplit(("https", other_host, parsed.path, "", ""))


def load_sources(path: Path) -> list[Source]:
    if not path.is_file():
        raise FileNotFoundError(f"Source manifest not found: {path}")
    sources: list[Source] = []
    ids: set[str] = set()
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames or set(reader.fieldnames) != set(MANIFEST_COLUMNS):
            raise ValueError(f"Manifest must contain exactly: {MANIFEST_COLUMNS}")
        for row in reader:
            if None in row or not all(isinstance(row[k], str) for k in MANIFEST_COLUMNS):
                raise ValueError("Malformed manifest row")
            sid = row["source_id"].strip()
            if not SOURCE_ID_RE.fullmatch(sid) or sid in ids:
                raise ValueError("Invalid or duplicated source_id")
            sitemap = row["sitemap_url"].strip()
            reference = row["source_reference"].strip()
            license_value = row["license"].strip()
            https_url(sitemap)
            https_url(reference)
            if not license_value or license_value.casefold() in {"unknown", "n/a", "none", "tbd"} or license_value.upper().startswith("REPLACE_"):
                raise ValueError("Document permission/license clearly; no unknown placeholders")
            ids.add(sid)
            sources.append(Source(sid, sitemap, reference, license_value))
    if not sources:
        raise ValueError("Manifest has no sources")
    return sources


def _check_global_dns(host: str) -> None:
    """Best-effort SSRF defense; only use manifests from explicitly trusted sources.

    DNS can change between this check and the HTTP connection, so deployment in
    a protected network would need an IP-pinned egress proxy / firewall.
    """
    try:
        resolved = socket.getaddrinfo(host, 443, type=socket.SOCK_STREAM)
    except OSError as exc:
        raise SourceFailure("DNS resolution failed") from exc
    ips = {ipaddress.ip_address(item[4][0].split("%")[0]) for item in resolved}
    if not ips or not all(ip.is_global for ip in ips):
        raise SourceFailure("Only publicly routed addresses are allowed")


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, request, fp, code, msg, headers, newurl):  # noqa: ARG002
        raise SourceFailure("HTTP redirects are not followed")


def fetch_public(url: str, *, timeout: float = 10.0, limit: int = MAX_XML_BYTES) -> bytes:
    """Bounded HTTPS fetch, with no redirects and proxies disabled."""
    _, host = https_url(url)
    _check_global_dns(host)
    opener = urllib.request.build_opener(_NoRedirect(), urllib.request.ProxyHandler({}))
    request = urllib.request.Request(url, headers={
        "User-Agent": UA,
        "Accept": "application/xml,text/xml,text/plain,application/gzip",
    })
    try:
        with opener.open(request, timeout=timeout) as response:
            if response.status != 200:
                raise SourceFailure("Unexpected HTTP status")
            data = response.read(limit + 1)
    except (OSError, urllib.error.URLError, ValueError) as exc:
        raise SourceFailure("Fetch failed") from exc
    if len(data) > limit:
        raise SourceFailure("Downloaded resource exceeds size limit")
    return data


def load_robots(host: str, fetcher) -> RobotFileParser:
    """Fail closed if robots.txt cannot be retrieved and parsed."""
    url = f"https://{host}/robots.txt"
    try:
        content = fetcher(url)
    except Exception as exc:
        raise SourceFailure("robots.txt could not be retrieved") from exc
    text = content.decode("utf-8-sig", "replace")
    if not text.strip():
        raise SourceFailure("Empty robots.txt")
    rp = RobotFileParser()
    rp.parse(text.splitlines())
    return rp


def parse_sitemap(xml: bytes) -> tuple[str, list[str]]:
    """Parse Sitemap Protocol urlset/sitemapindex, including namespaced tags."""
    if xml[:2] == b"\x1f\x8b":
        try:
            from io import BytesIO
            with gzip.GzipFile(fileobj=BytesIO(xml)) as g:
                xml = g.read(MAX_UNCOMPRESSED_BYTES + 1)
        except (OSError, EOFError) as exc:
            raise SourceFailure("Invalid compressed sitemap") from exc
    if len(xml) > MAX_UNCOMPRESSED_BYTES:
        raise SourceFailure("Uncompressed sitemap exceeds size limit")
    if b"<!DOCTYPE" in xml.upper() or b"<!ENTITY" in xml.upper():
        raise SourceFailure("DTD/entity declarations are not allowed")
    try:
        root = ElementTree.fromstring(xml)
    except ElementTree.ParseError as exc:
        raise SourceFailure("Malformed sitemap XML") from exc
    kind = root.tag.rsplit("}", 1)[-1]
    if kind not in {"urlset", "sitemapindex"}:
        raise SourceFailure("Not a supported sitemap XML document")
    expected_child = "url" if kind == "urlset" else "sitemap"
    results = []
    for child in root:
        if child.tag.rsplit("}", 1)[-1] != expected_child:
            continue
        for item in child:
            if item.tag.rsplit("}", 1)[-1] == "loc" and item.text:
                results.append(item.text.strip())
                break
    return kind, results


def locale_bucket(url: str) -> str:
    """Best-effort language bucket for sampling, never a trusted language label.

    /ar/... and /en-US/... receive separate buckets; non-prefixed paths
    are pooled under '_other'. This is a path-pattern heuristic only.
    """
    pieces = urlsplit(url).path.strip("/").split("/", 1)
    prefix = pieces[0].lower() if pieces else ""
    return prefix if LOCALE_PREFIX_RE.fullmatch(prefix) else "_other"


def select_balanced(reservoirs: dict[str, list[str]], max_urls: int) -> list[str]:
    """Round-robin locale buckets so sitemap ordering cannot dominate output."""
    selected: list[str] = []
    keys = sorted(reservoirs)
    position = 0
    while len(selected) < max_urls:
        added = False
        for key in keys:
            if position < len(reservoirs[key]):
                selected.append(reservoirs[key][position])
                added = True
                if len(selected) == max_urls:
                    break
        if not added:
            break
        position += 1
    return selected


def collect_source(source: Source, fetcher, *, max_urls: int = 1000,
                   max_sitemaps: int = 20, max_depth: int = 2,
                   collected_at: str | None = None,
                   sampling: str = "balanced", sample_seed: int = 42) -> tuple[list[dict[str, str]], dict]:
    """Collect only URL metadata, obey robots, then sample without order bias.

    balanced: scan the full bounded sitemap inventory, maintain a bounded
    reservoir for each observed locale-prefix bucket, and round-robin buckets.
    first: legacy first-N behavior, useful for debugging / comparisons.
    """
    if min(max_urls, max_sitemaps) < 1 or max_depth < 0:
        raise ValueError("Invalid collection limits")
    if sampling not in {"balanced", "first"}:
        raise ValueError("Unknown sampling strategy")
    if sampling == "balanced" and max_urls > MAX_BALANCED_OUTPUT_URLS:
        raise ValueError(f"Balanced sampling supports at most {MAX_BALANCED_OUTPUT_URLS} URLs per source")
    _, host = https_url(source.sitemap_url)
    robots = load_robots(host, fetcher)
    if not robots.can_fetch(UA, source.sitemap_url):
        raise SourceFailure("robots.txt disallows the declared sitemap")
    queue = deque([(source.sitemap_url, 0)])
    visited: set[str] = set()
    found: set[str] = set()
    first_urls: list[str] = []
    reservoirs: dict[str, list[str]] = {}
    counts: dict[str, int] = {}
    rng = random.Random(sample_seed)
    urls_seen = 0
    rejected = 0
    date_string = collected_at or datetime.now(timezone.utc).date().isoformat()
    while queue and len(visited) < max_sitemaps:
        if sampling == "first" and len(first_urls) >= max_urls:
            break
        url, depth = queue.popleft()
        if url in visited:
            continue
        visited.add(url)
        try:
            kind, links = parse_sitemap(fetcher(url))
        except SourceFailure:
            raise
        except Exception as exc:
            raise SourceFailure("Sitemap download failed") from exc
        if kind == "sitemapindex":
            if depth >= max_depth:
                continue
            for child in links:
                try:
                    _, other = https_url(child)
                except ValueError:
                    rejected += 1
                    continue
                if other != host or not robots.can_fetch(UA, child):
                    rejected += 1
                    continue
                if child not in visited:
                    queue.append((child, depth + 1))
        else:
            for candidate in links:
                urls_seen += 1
                if urls_seen > MAX_SCANNED_URLS:
                    raise SourceFailure("Sitemap candidate scan limit exceeded")
                normalized = canonical_candidate(candidate, host)
                if (normalized is None or not robots.can_fetch(UA, normalized)
                        or normalized in found):
                    rejected += 1
                    continue
                found.add(normalized)
                if sampling == "first":
                    first_urls.append(normalized)
                    if len(first_urls) >= max_urls:
                        break
                    continue
                bucket = locale_bucket(normalized)
                if bucket not in reservoirs and len(reservoirs) >= MAX_LOCALE_BUCKETS:
                    bucket = "_overflow"
                if bucket not in reservoirs:
                    reservoirs[bucket] = []
                    counts[bucket] = 0
                counts[bucket] += 1
                entries = reservoirs[bucket]
                # Standard reservoir sampling: every valid URL in a bucket has
                # equal probability of inclusion, independently of sitemap order.
                if len(entries) < max_urls:
                    entries.append(normalized)
                else:
                    replace_at = rng.randrange(counts[bucket])
                    if replace_at < max_urls:
                        entries[replace_at] = normalized
    selected = (first_urls if sampling == "first"
                else select_balanced(reservoirs, max_urls))
    rows = [{
        "url": value,
        "source_id": source.source_id,
        "source_reference": source.source_reference,
        "license": source.license,
        "collected_at": date_string,
    } for value in selected]
    return rows, {
        "source_id": source.source_id,
        "sitemaps_fetched": len(visited),
        "urls_seen": urls_seen,
        "urls_collected": len(rows),
        "urls_rejected": rejected,
        "urls_sampled_out": max(0, len(found) - len(rows)),
        "locale_buckets_seen": len(reservoirs) if sampling == "balanced" else 0,
        "status": "collected" if rows else "no_eligible_urls",
    }


def write_outputs(rows: list[dict[str, str]], summaries: list[dict],
                  output: Path, summary: Path) -> None:
    """Allow URL-level output only inside the project's ignored local folder."""
    if not output.resolve().is_relative_to(LOCAL_DIRECTORY.resolve()):
        raise ValueError("URL output must be within ml/data/candidate_sources/benign/")
    if not rows:
        raise ValueError("No candidates collected; no input CSV was written")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=OUTPUT_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    summary.parent.mkdir(parents=True, exist_ok=True)
    with summary.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=SUMMARY_COLUMNS)
        writer.writeheader()
        writer.writerows(summaries)


def run_collection(sources: list[Source], fetcher, *, max_urls: int = 1000,
                   max_sitemaps: int = 20, max_depth: int = 2,
                   sampling: str = "balanced", sample_seed: int = 42) -> tuple[list[dict], list[dict]]:
    rows: list[dict] = []
    summaries: list[dict] = []
    for source in sources:
        try:
            collected, summary = collect_source(
                source, fetcher, max_urls=max_urls, max_sitemaps=max_sitemaps,
                max_depth=max_depth, sampling=sampling, sample_seed=sample_seed,
            )
            rows.extend(collected)
            summaries.append(summary)
        except SourceFailure:
            # Keep source failures non-identifying; never print URLs from web errors.
            summaries.append({
                "source_id": source.source_id, "sitemaps_fetched": 0,
                "urls_seen": 0, "urls_collected": 0, "urls_rejected": 0,
                "status": "source_failed",
            })
    return rows, summaries


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY)
    parser.add_argument("--max-urls-per-source", type=int, default=1000)
    parser.add_argument("--max-sitemaps-per-source", type=int, default=20)
    parser.add_argument("--max-index-depth", type=int, default=2)
    parser.add_argument("--sampling", choices=("balanced", "first"), default="balanced",
                        help="balanced scans each bounded sitemap and samples across locale-path buckets; first is legacy first-N")
    parser.add_argument("--sample-seed", type=int, default=42,
                        help="Repeatable sampling seed (default: 42)")
    parser.add_argument("--timeout", type=float, default=10.0)
    args = parser.parse_args(argv)
    if min(args.max_urls_per_source, args.max_sitemaps_per_source, args.timeout) <= 0 or args.max_index_depth < 0:
        parser.error("Invalid limits")
    if args.sampling == "balanced" and args.max_urls_per_source > MAX_BALANCED_OUTPUT_URLS:
        parser.error(f"Balanced sampling supports at most {MAX_BALANCED_OUTPUT_URLS} URLs per source")
    # Pre-validate destination before connecting to any external server.
    if not args.output.resolve().is_relative_to(LOCAL_DIRECTORY.resolve()):
        parser.error("URL-level output must remain in ml/data/candidate_sources/benign/")
    sources = load_sources(args.sources)

    def fetch(url: str) -> bytes:
        return fetch_public(url, timeout=args.timeout)

    collected, summaries = run_collection(
        sources, fetch, max_urls=args.max_urls_per_source,
        max_sitemaps=args.max_sitemaps_per_source, max_depth=args.max_index_depth,
        sampling=args.sampling, sample_seed=args.sample_seed,
    )
    print("PUBLIC SITEMAP CANDIDATE COLLECTION (UNVERIFIED)")
    for item in summaries:
        print(f"  {item['source_id']}: {item['status']} — {item['urls_collected']} candidates")
    if not collected:
        raise SystemExit("No candidate URLs found. Check source permission, robots.txt and sitemap URLs.")
    write_outputs(collected, summaries, args.output, args.summary)
    print(f"Saved {len(collected)} unverified candidates locally: {args.output}")
    print(f"Saved aggregate-only report: {args.summary}")
    print("NOT benign labels. Review sources/terms and individual URLs before training.")


if __name__ == "__main__":
    main()
