# PhishGuard Legitimate URL Collector

Version 0.4.0 reads authorized local Tranco, Common Crawl, sitemap and generic exports. The CLI provides help and version information only. All readers operate offline.

## Domain inventory

Pass an open local binary stream and immutable source claims. This synthetic example uses reserved domains.

```python
from datetime import date
from io import BytesIO

from legitimate_url_collector.inventory import count_rows
from legitimate_url_collector.tranco import TrancoSource, read_tranco

source = TrancoSource(
    list_id="TEST1", retrieved_on=date(2025, 1, 1),
    authorization_ref="fixture-authorization", authorized=True,
)
with BytesIO(b"1,Example.org\r\n2,example.net\n") as stream:
    counts = count_rows(read_tranco(stream, source))
    assert counts["parsed"] == 2
```

Supply a stable snapshot ID (1–64 ASCII letters or digits), a retrieval date and an opaque evidence reference for the intended use (1–128 ASCII characters, starting with a letter or digit, also allowing dot, underscore, colon and hyphen). Keep paths and sensitive material out of these identifiers. The caller must establish authorization before reading. LUC records the declaration without verifying rights, legitimacy or admission.

Iterate directly for each row's source, one-based line and outcome (RankedDomain or Reject). The caller owns the stream. count_rows consumes the iterator once and returns parsed and rejected totals plus counts by rejection code. Missing codes count as zero.

Use headerless, unquoted rank,domain records with LF or CRLF and an optional final newline. See [decisions](DECISIONS.md) for limits and normalization.

## Local URL observations

```python
from datetime import date
from io import BytesIO

from legitimate_url_collector.local import LocalSource
from legitimate_url_collector.common_crawl import read_common_crawl
from legitimate_url_collector.sitemap import read_sitemap
from legitimate_url_collector.exports import read_export

source = LocalSource(
    dataset_id="snapshot-2025-01", retrieved_on=date(2025, 1, 1),
    authorization_ref="review-42-research", authorized=True, format="jsonl",
)
with BytesIO(b'{"url":"https://docs.example/guide"}\n') as stream:
    row, = read_export(stream, source, url_field="url")
    assert row.line == 1
```

Open only previously authorized local binary streams. The caller owns the stream and must establish entitlement for the intended purpose. Supply a stable, artifact-specific dataset ID and a reference to evidence covering that purpose. Both use the opaque authorization reference syntax above. These frozen claims are declarations only. Use source and one-based row position together for record identity. Preserve the selected field alongside generic import metadata.

| Reader | LocalSource format | Accepted profile |
| --- | --- | --- |
| read_common_crawl | cdxj | Printable ASCII key, space, UTC timestamp, space, JSON object. A repeated timestamp must agree. |
| read_common_crawl | cc-jsonl | One JSON object per line with timestamp, url and status. |
| read_sitemap | xml or xml.gz | UTF-8 sitemap urlset, optionally one gzip member. |
| read_export | csv | Exact unique nonblank header names, comma delimiter, double quotes with doubled escapes, single physical line per record. |
| read_export | jsonl or json | One object per line or a single array of objects. |

Captures require a calendar-valid YYYYMMDDhhmmss string, a url string and a status integer or three ASCII digits from 100 through 599. HTTP 200 remains unverified. Redirect destinations and other metadata are ignored. Generic exports require an explicit case-sensitive url_field from url, URL, original_url or page_url. Extra fields never establish labels.

URLs retain their original text. The syntax screen accepts HTTP(S), ASCII hosts and Unicode paths, with an 8192-character limit. It rejects userinfo, malformed percent escapes, spaces and control characters. It performs no normalization, network lookup or admission. Queries and fragments may contain sensitive data. Use counts or rejection codes for diagnostics. Keep raw fields, serialized objects and stream contents out of logs.

### Limits and failures

- CSV, CDXJ and JSONL stream UTF-8 physical lines of at most 64 KiB excluding LF or CRLF. Long lines are drained. Each bad data line produces a Reject and the next line is independent. CSV headers count as line 1 and header errors abort. Multiline CSV is outside this profile. Callers must bound total streaming work.
- JSON arrays are read in bounded chunks up to 4 MiB and decoded in memory to validate the entire document before iteration. The standard library decoder materializes the object tree, so memory can exceed the input byte size. The 50,000-item cap applies after decoding. Duplicate JSON keys at any depth invalidate the containing line or entire array. Array element shape and URL failures yield individual rejects.
- Sitemap XML is capped at 4 MiB expanded and 1 MiB compressed, with at most 50,000 entries. The exact namespace is http://www.sitemaps.org/schemas/sitemap/0.9. Only nonempty urlset documents with url entries containing one loc and optional lastmod, changefreq and priority in that order, each at most once are supported. Dates use YYYY-MM-DD or a full timestamp with seconds and timezone. XML comments and predefined XML escapes are allowed. DTDs, custom entities, CDATA, processing instructions, extension fields, foreign namespaces and ordinary attributes are rejected. Indexes fail with index_unsupported. No references are followed.
- Arrays and sitemaps use one-based item ordinals in Row.line. Sitemap results are buffered until complete validation. Invalid URL text yields Reject.URL. Structural errors, bad dates, corrupt gzip and document limits abort with local.InputError carrying a Reject reason. On stream failure discard all products, including earlier streamed rows.

## Processing and review

```python
from legitimate_url_collector.processing import normalize, unique
from legitimate_url_collector.evidence import Evidence, Purpose, State, review
from datetime import datetime, timezone

row = normalize("HTTPS://Docs.Example:443/A//%2f")
assert row.canonical == "https://docs.example/A//%2f"
assert row.original is None and row.group is None
assert list(unique([row, row], by="exact", limit=100)) == [row]
now = datetime.now(timezone.utc).replace(microsecond=0)
assert review(Evidence(row.exact), row.exact, Purpose.EVALUATION, now).state is State.PENDING
```

Only pass retain=True with explicit authorization to retain the observed string. Canonical text can also be sensitive. Never log or serialize observations for diagnostics. Processing rejects query and fragment delimiters including empty ones, ambiguous ports, local names, IPs, IDNA labels and encoded ASCII controls. It preserves empty paths, dot segments, slash runs and escape spelling. Use domain_key for standalone ASCII domains. Never manufacture URLs from domains.

unique retains up to limit distinct exact SHA-256 keys or canonical strings (by="canonical"). It yields the first row per key in order. Preserve provenance separately before filtering. Discard partial output on OverflowError. Supply Provider("tldextract==5.4.0/offline/private", fingerprint, lookup) and independently pinned expected_grouping only after offline calibration. lookup takes a lowercase host and returns the authoritative registrable domain or None.

Trusted reviewers supply Evidence keyed to row.exact with individual Finding values (opaque reference, UTC observation and exclusive expiry at second precision, affirmative boolean). Permissions require access plus the exact requested use. Inspect Review.missing and Review.denied. Access, private evaluation, private training, redistribution and model publication are distinct. Only the two private purposes can reach the admission bridge.

Call admission.assess(receipt_bytes, key=key, live=bindings, now=now, record_id=opaque_id, row=row, evidence=evidence, purpose=Purpose.EVALUATION, checker=trusted_checker) only inside the trusted host described in [architecture](ARCHITECTURE.md). No signing utility, live checker or inventory is provided.

## Verification
Use Python 3.11 or newer. From `ml`, run

```sh
python -m legitimate_url_collector --help
python -m legitimate_url_collector --version
python -B -m unittest discover -s legitimate_url_collector/tests -v
```

With no arguments the CLI prints help. Invalid arguments exit with code 2.

For an optional offline installation from `ml/legitimate_url_collector` in an environment already equipped with pip, setuptools >=64 and wheel, run

```sh
python -m pip install --no-index --no-deps --no-build-isolation .
legitimate-url-collector --version
```

The runtime uses only the standard library. See [the roadmap](ROADMAP.md) for planned capabilities and [architecture](ARCHITECTURE.md) for data boundaries.
