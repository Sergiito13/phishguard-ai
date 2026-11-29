"""Offline-only tests: no network requests and no writes to real datasets."""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import collect_benign_url_candidates as mod  # noqa: E402

SITEMAP = b'''<?xml version="1.0"?><urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9"><url><loc>https://docs.example.org/docs/start</loc></url><url><loc>https://docs.example.org/</loc></url><url><loc>https://docs.example.org/docs/start</loc></url><url><loc>https://docs.example.org/private/page</loc></url><url><loc>http://docs.example.org/page</loc></url><url><loc>https://other.example.org/path</loc></url><url><loc>https://docs.example.org/docs/secret?token=abc</loc></url></urlset>'''
INDEX = b'''<sitemapindex xmlns="http://www.sitemaps.org/schemas/sitemap/0.9"><sitemap><loc>https://docs.example.org/sub.xml</loc></sitemap><sitemap><loc>https://elsewhere.org/other.xml</loc></sitemap></sitemapindex>'''
ROBOTS = b'User-agent: *\nDisallow: /private/\nAllow: /\n'
ROBOT_BLOCK = b'User-agent: *\nDisallow: /\n'


def source(url="https://docs.example.org/sitemap.xml"):
    return mod.Source("docs", url, "https://docs.example.org/terms", "CC-BY-4.0")


def fetch_map(mapping):
    def fetch(url):
        if url not in mapping:
            raise RuntimeError("Not approved")
        return mapping[url]
    return fetch


@pytest.mark.parametrize("url", [
    "http://docs.example.org/sitemap.xml",
    "https://localhost/sitemap.xml",
    "https://127.0.0.1/sitemap.xml",
    "https://user:pass@docs.example.org/sitemap.xml",
    "https://docs.example.org:8000/sitemap.xml",
    "https://host.test/sitemap.xml",
    "https://foo..org/sitemap.xml",
    "https://docs.example.org/sitemap.xml#fragment",
    "javascript:alert(1)",
    "https://onehost/sitemap.xml",
])
def test_https_rejects_bad_urls(url):
    with pytest.raises(ValueError):
        mod.https_url(url)


def test_https_accepts_valid_url():
    assert mod.https_url("https://docs.example.org/sitemap.xml")[1] == "docs.example.org"


def test_canonical_restricts_to_same_host_and_nonempty_path():
    assert mod.canonical_candidate("https://docs.example.org/docs/start#frag", "docs.example.org") is None
    assert mod.canonical_candidate("https://docs.example.org/docs/start?token=1", "docs.example.org") is None
    assert mod.canonical_candidate("https://docs.example.org/docs/start", "docs.example.org") == "https://docs.example.org/docs/start"
    assert mod.canonical_candidate("https://other.example.org/docs/start", "docs.example.org") is None
    assert mod.canonical_candidate("https://docs.example.org/", "docs.example.org") is None


def test_load_sources(tmp_path):
    file = tmp_path / "sources.csv"
    with file.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=mod.MANIFEST_COLUMNS)
        w.writeheader()
        w.writerow(dict(source_id="docs", sitemap_url="https://docs.example.org/sitemap.xml",
                        source_reference="https://docs.example.org/terms", license="CC-BY-4.0"))
    sources = mod.load_sources(file)
    assert sources == [source()]


def test_duplicate_sources_rejected(tmp_path):
    file = tmp_path / "sources.csv"
    with file.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=mod.MANIFEST_COLUMNS)
        w.writeheader()
        w.writerows([dict(source_id="docs", sitemap_url="https://docs.example.org/sitemap.xml",
                          source_reference="https://docs.example.org/terms", license="MIT")] * 2)
    with pytest.raises(ValueError):
        mod.load_sources(file)


def test_unknown_license_rejected(tmp_path):
    file = tmp_path / "sources.csv"
    file.write_text('source_id,sitemap_url,source_reference,license\ndocs,https://docs.example.org/sitemap.xml,https://docs.example.org/terms,unknown\n')
    with pytest.raises(ValueError):
        mod.load_sources(file)


def test_parse_sitemap():
    kind, links = mod.parse_sitemap(SITEMAP)
    assert kind == "urlset" and len(links) == 7


def test_parse_index():
    kind, links = mod.parse_sitemap(INDEX)
    assert kind == "sitemapindex" and len(links) == 2


def test_unknown_root_rejected():
    with pytest.raises(mod.SourceFailure):
        mod.parse_sitemap(b'<html>bad</html>')


def test_bad_xml_rejected():
    with pytest.raises(mod.SourceFailure):
        mod.parse_sitemap(b'not xml')


def test_gzip_xml():
    import gzip
    kind, links = mod.parse_sitemap(gzip.compress(SITEMAP))
    assert kind == "urlset" and links


def test_bounded_gzip():
    import gzip
    with pytest.raises(mod.SourceFailure):
        mod.parse_sitemap(gzip.compress(b"x" * (mod.MAX_UNCOMPRESSED_BYTES + 1)))


def test_fetch_robots_failure_rejected():
    with pytest.raises(mod.SourceFailure):
        mod.load_robots("docs.example.org", fetch_map({}))


def test_collect_single_sitemap_respects_robots_queries_and_hosts():
    rows, summary = mod.collect_source(source(), fetch_map({
        "https://docs.example.org/robots.txt": ROBOTS,
        "https://docs.example.org/sitemap.xml": SITEMAP,
    }), collected_at="2026-11-28")
    assert [row["url"] for row in rows] == ["https://docs.example.org/docs/start"]
    assert rows[0]["collected_at"] == "2026-11-28"
    assert summary["urls_seen"] == 7
    assert summary["urls_collected"] == 1
    assert summary["urls_rejected"] == 6


def test_collect_sitemap_index():
    rows, summary = mod.collect_source(source(), fetch_map({
        "https://docs.example.org/robots.txt": ROBOTS,
        "https://docs.example.org/sitemap.xml": INDEX,
        "https://docs.example.org/sub.xml": SITEMAP,
    }))
    assert len(rows) == 1
    assert summary["sitemaps_fetched"] == 2
    assert summary["urls_rejected"] == 7  # cross-host index + six skipped URL entries


def test_robots_disallows_sitemap():
    with pytest.raises(mod.SourceFailure):
        mod.collect_source(source(), fetch_map({"https://docs.example.org/robots.txt": ROBOT_BLOCK}))


def test_limits_max_urls():
    xml = b'<urlset><url><loc>https://docs.example.org/one</loc></url><url><loc>https://docs.example.org/two</loc></url></urlset>'
    rows, summary = mod.collect_source(source(), fetch_map({
        "https://docs.example.org/robots.txt": ROBOTS,
        "https://docs.example.org/sitemap.xml": xml,
    }), max_urls=1)
    assert len(rows) == 1


def test_source_failure_is_isolated():
    bad = mod.Source("bad", "https://bad.example.org/sitemap.xml", "https://bad.example.org/terms", "CC0")
    rows, reports = mod.run_collection([bad, source()], fetch_map({
        "https://docs.example.org/robots.txt": ROBOTS,
        "https://docs.example.org/sitemap.xml": SITEMAP,
    }))
    assert len(rows) == 1
    assert reports[0]["status"] == "source_failed"
    assert reports[1]["status"] == "collected"


def test_no_url_level_output_outside_ignored_path(tmp_path):
    with pytest.raises(ValueError):
        mod.write_outputs([{"url": "secret"}], [], tmp_path / "leak.csv", tmp_path / "summary.csv")


def test_writes_summary_no_urls(tmp_path, monkeypatch):
    monkeypatch.setattr(mod, "LOCAL_DIRECTORY", tmp_path / "candidate_sources")
    rows = [{"url": "https://docs.example.org/docs/start", "source_id": "docs",
             "source_reference": "https://docs.example.org/terms", "license": "CC-BY-4.0",
             "collected_at": "2026-11-28"}]
    stats = [{"source_id": "docs", "sitemaps_fetched": 1, "urls_seen": 1,
              "urls_collected": 1, "urls_rejected": 0, "status": "collected"}]
    output = mod.LOCAL_DIRECTORY / "collected.csv"
    report = tmp_path / "reports" / "summary.csv"
    mod.write_outputs(rows, stats, output, report)
    assert "docs/start" in output.read_text()
    assert "docs/start" not in report.read_text()
    assert report.read_text().startswith("source_id,")


def test_no_rows_no_write(tmp_path, monkeypatch):
    monkeypatch.setattr(mod, "LOCAL_DIRECTORY", tmp_path / "candidates")
    with pytest.raises(ValueError):
        mod.write_outputs([], [], mod.LOCAL_DIRECTORY / "empty.csv", tmp_path / "summary.csv")
    assert not (tmp_path / "summary.csv").exists()


def test_collection_does_not_read_splits_or_train():
    import inspect
    text = inspect.getsource(mod)
    assert 'splits/test.csv' not in text
    assert 'model.fit' not in text
    assert 'TRAIN_FILE' not in text


def test_source_manifest_placeholder_license_rejected(tmp_path):
    file = tmp_path / "sources.csv"
    file.write_text('source_id,sitemap_url,source_reference,license\ndocs,https://docs.example.org/sitemap.xml,https://docs.example.org/terms,REPLACE_WITH_VERIFIED_LICENSE\n')
    with pytest.raises(ValueError):
        mod.load_sources(file)


def test_entity_declarations_rejected():
    data = b'<!DOCTYPE xml [<!ENTITY x "hello">]><urlset><url><loc>&x;</loc></url></urlset>'
    with pytest.raises(mod.SourceFailure):
        mod.parse_sitemap(data)


def test_local_dns_address_blocked(monkeypatch):
    import socket
    monkeypatch.setattr(socket, "getaddrinfo", lambda *a, **k: [
        (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("10.0.0.1", 443)),
    ])
    with pytest.raises(mod.SourceFailure):
        mod._check_global_dns("docs.example.org")


def test_global_dns_address_allowed(monkeypatch):
    import socket
    monkeypatch.setattr(socket, "getaddrinfo", lambda *a, **k: [
        (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("1.1.1.1", 443)),
    ])
    assert mod._check_global_dns("docs.example.org") is None

# Sampling regression tests: the Astro pilot previously returned only /ar/
# because first-N from a language-sorted sitemap has a systematic bias.
def _site_xml(urls):
    from xml.sax.saxutils import escape
    return ("<urlset>" + "".join(f"<url><loc>{escape(u)}</loc></url>" for u in urls)
            + "</urlset>").encode("utf-8")


def _sample_fixture():
    base = "https://docs.example.org"
    urls = ([f"{base}/ar/guides/guide-{i}/" for i in range(50)]
            + [f"{base}/en/guides/guide-{i}/" for i in range(50)]
            + [f"{base}/es/guides/guide-{i}/" for i in range(50)])
    return fetch_map({
        "https://docs.example.org/robots.txt": ROBOTS,
        "https://docs.example.org/sitemap.xml": _site_xml(urls),
    })


def test_balanced_sampling_handles_language_sorted_sitemaps():
    rows, stat = mod.collect_source(source(), _sample_fixture(), max_urls=12,
                                    sampling="balanced", sample_seed=42)
    assert len(rows) == 12
    by_locale = {locale: sum(f"/{locale}/" in r["url"] for r in rows)
                 for locale in ("ar", "en", "es")}
    assert by_locale == {"ar": 4, "en": 4, "es": 4}
    assert stat["urls_seen"] == 150
    assert stat["urls_sampled_out"] == 138
    assert stat["locale_buckets_seen"] == 3


def test_balanced_sampling_deterministic_for_seed():
    a, _ = mod.collect_source(source(), _sample_fixture(), max_urls=12,
                              sample_seed=42)
    b, _ = mod.collect_source(source(), _sample_fixture(), max_urls=12,
                              sample_seed=42)
    assert a == b
    c, _ = mod.collect_source(source(), _sample_fixture(), max_urls=12,
                              sample_seed=9)
    assert c != a


def test_legacy_first_strategy_keeps_old_behavior():
    rows, stats = mod.collect_source(source(), _sample_fixture(), max_urls=12,
                                     sampling="first")
    assert len(rows) == 12
    assert all("/ar/" in row["url"] for row in rows)
    assert stats["urls_seen"] == 12


def test_sampling_with_non_locale_paths_is_still_bounded_and_diverse():
    base = "https://docs.example.org"
    urls = [f"{base}/guides/page-{i}" for i in range(20)]
    urls += [f"{base}/reference/page-{i}" for i in range(20)]
    fetcher = fetch_map({
        f"{base}/robots.txt": ROBOTS,
        f"{base}/sitemap.xml": _site_xml(urls),
    })
    rows, summary = mod.collect_source(source(), fetcher, max_urls=10)
    assert len(rows) == 10
    assert len({r["url"] for r in rows}) == 10
    assert summary["locale_buckets_seen"] == 1
    assert {r["url"].split("/")[3] for r in rows} == {"guides", "reference"}


def test_balanced_sampling_respects_robots_with_full_scan():
    base = "https://docs.example.org"
    urls = [f"{base}/ar/public/{i}" for i in range(30)]
    urls += [f"{base}/es/private/{i}" for i in range(30)]
    fetcher = fetch_map({
        f"{base}/robots.txt": b"User-agent: *\nDisallow: /es/private/\n",
        f"{base}/sitemap.xml": _site_xml(urls),
    })
    rows, stats = mod.collect_source(source(), fetcher, max_urls=10)
    assert len(rows) == 10
    assert all("/es/private/" not in r["url"] for r in rows)
    assert stats["urls_rejected"] == 30


def test_balanced_sampling_scans_all_sitemap_index_children():
    base = "https://docs.example.org"
    index = _site_xml([])  # replaced with sitemapindex below
    index = (f"<sitemapindex><sitemap><loc>{base}/ar.xml</loc></sitemap>"
             f"<sitemap><loc>{base}/es.xml</loc></sitemap></sitemapindex>").encode()
    fetcher = fetch_map({
        f"{base}/robots.txt": ROBOTS,
        f"{base}/sitemap.xml": index,
        f"{base}/ar.xml": _site_xml([f"{base}/ar/page-{i}" for i in range(25)]),
        f"{base}/es.xml": _site_xml([f"{base}/es/page-{i}" for i in range(25)]),
    })
    rows, stats = mod.collect_source(source(), fetcher, max_urls=10)
    assert len(rows) == 10
    assert sum("/ar/" in r["url"] for r in rows) == 5
    assert sum("/es/" in r["url"] for r in rows) == 5
    assert stats["sitemaps_fetched"] == 3


def test_balanced_sampling_enforces_scan_cap(monkeypatch):
    monkeypatch.setattr(mod, "MAX_SCANNED_URLS", 10)
    with pytest.raises(mod.SourceFailure, match="scan limit"):
        mod.collect_source(source(), _sample_fixture(), max_urls=2)


def test_balanced_sampling_rejects_excessive_requested_output():
    with pytest.raises(ValueError, match="at most"):
        mod.collect_source(source(), _sample_fixture(),
                           max_urls=mod.MAX_BALANCED_OUTPUT_URLS + 1)


def test_locale_bucket_is_heuristic_only():
    assert mod.locale_bucket("https://docs.example.org/ar/page") == "ar"
    assert mod.locale_bucket("https://docs.example.org/en-US/page") == "en-us"
    assert mod.locale_bucket("https://docs.example.org/guides/page") == "_other"
