"""Offline unit tests for V11A. No network or real project data used."""
from __future__ import annotations

import csv
import gzip
import json
import sys
from pathlib import Path
from urllib.parse import urlsplit

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import collect_firstparty_paths_v11a as mod

RIGHTS = "Public source terms reviewed for a local research-only pilot"
REFERENCE = "https://docs.example.org/sitemap.xml"
HOST = "docs.example.org"


def sitemap(*urls):
    body = "".join(f"<url><loc>{u.replace('&','&amp;')}</loc></url>" for u in urls)
    return f'<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">{body}</urlset>'.encode()


def normalize(url):
    p = urlsplit(url)
    if p.scheme not in ("http", "https") or not p.hostname:
        return None
    if " " in url:
        return None
    canon = f"{p.scheme}://{p.hostname}{p.path}"
    if p.query:
        canon += f"?{p.query}"
    return canon, bool(p.path.strip("/")), bool(p.query)


@pytest.fixture
def env(tmp_path, monkeypatch):
    local = tmp_path / "ml" / "data" / "candidate_sources"
    report = tmp_path / "ml" / "reports"
    local.mkdir(parents=True)
    report.mkdir(parents=True)
    monkeypatch.setattr(mod, "LOCAL", local)
    monkeypatch.setattr(mod, "REPORTS", report)
    inp = local / "v11a" / "approved.xml"
    inp.parent.mkdir()
    out = local / "v11" / "paths.csv.gz"
    return inp, out, report


def run(env, **kwargs):
    src, dst, rep = env
    return mod.collect(src, dst, kwargs.get("host", HOST),
                       kwargs.get("reference", REFERENCE),
                       kwargs.get("rights", RIGHTS), report_dir=rep,
                       normalizer=kwargs.get("normalizer", normalize))


def test_firstparty_only_unlabeled_with_paths_and_aggregate(env):
    src, dst, rep = env
    src.write_bytes(sitemap(
        "https://docs.example.org/help/one",
        "https://docs.example.org/help/one",
        "https://docs.example.org/learn/two",
        "https://bad.example.org/phish",
        "http://docs.example.org/insecure",
        "https://docs.example.org/search?q=secret",
        "https://docs.example.org/",
    ))
    result, reports = run(env)
    assert result["sitemap_url_entries"] == 7
    assert result["accepted_unlabeled_with_path"] == 2
    assert result["duplicate_url"] == 1
    assert result["off_host"] == 1
    assert result["non_https"] == 1
    assert result["query_or_credentials"] == 1
    assert result["no_path"] == 1
    assert result["training_rows_added"] == 0
    with gzip.open(dst, "rt", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 2
    assert all(r["label"] == "" and r["label_status"] == "unverified" for r in rows)
    assert all(r["license"] == RIGHTS and r["source_reference"] == REFERENCE for r in rows)
    assert all(r["source_id"] == mod.SOURCE_ID for r in rows)
    assert all("/help/" in r["url"] or "/learn/" in r["url"] for r in rows)
    manifest = json.loads(reports[1].read_text(encoding="utf-8"))
    assert manifest["test_validation_accessed"] is False
    assert manifest["model_modified"] is False
    for p in reports:
        contents = p.read_text(encoding="utf-8")
        assert "docs.example.org" not in contents
        assert "/help/one" not in contents


def test_reject_sitemap_index(env):
    src, dst, _ = env
    src.write_text("<sitemapindex><sitemap><loc>https://docs.example.org/x.xml</loc></sitemap></sitemapindex>")
    with pytest.raises(ValueError, match="urlset"):
        run(env)
    assert not dst.exists()


@pytest.mark.parametrize("payload", [
    b'<!DOCTYPE urlset [<!ENTITY x "hello">]><urlset/>',
    b'<!ENTITY attacker SYSTEM "file:///etc/passwd"><urlset/>',
])
def test_reject_dtd_or_entities(env, payload):
    src, dst, _ = env
    src.write_bytes(payload)
    with pytest.raises(ValueError, match="DTD/entities"):
        run(env)
    assert not dst.exists()


def test_reject_offhost_only(env):
    src, dst, _ = env
    src.write_bytes(sitemap("https://evil.docs.example.org/a", "https://another.org/a"))
    with pytest.raises(ValueError, match="No valid"):
        run(env)
    assert not dst.exists()


def test_reject_http_only(env):
    src, dst, _ = env
    src.write_bytes(sitemap("http://docs.example.org/a"))
    with pytest.raises(ValueError, match="No valid"):
        run(env)
    assert not dst.exists()


def test_reject_query_only(env):
    src, dst, _ = env
    src.write_bytes(sitemap("https://docs.example.org/a?auth=123"))
    with pytest.raises(ValueError, match="No valid"):
        run(env)
    assert not dst.exists()


def test_reject_input_outside_local(env, tmp_path):
    src, dst, rep = env
    other = tmp_path / "outside.xml"
    other.write_bytes(sitemap("https://docs.example.org/a"))
    with pytest.raises(ValueError, match="ignored local"):
        mod.collect(other, dst, HOST, REFERENCE, RIGHTS, report_dir=rep, normalizer=normalize)


def test_reject_output_outside_local(env, tmp_path):
    src, _, rep = env
    src.write_bytes(sitemap("https://docs.example.org/a"))
    with pytest.raises(ValueError, match="ignored local"):
        mod.collect(src, tmp_path / "outside.csv.gz", HOST, REFERENCE, RIGHTS,
                    report_dir=rep, normalizer=normalize)


def test_reject_unreviewed_rights(env):
    src, dst, _ = env
    src.write_bytes(sitemap("https://docs.example.org/a"))
    with pytest.raises(ValueError, match="placeholder"):
        run(env, rights="Rights not reviewed; pending")
    assert not dst.exists()


def test_reject_fake_source_reference(env):
    src, dst, _ = env
    src.write_bytes(sitemap("https://docs.example.org/a"))
    with pytest.raises(ValueError, match="Source reference"):
        run(env, reference="https://attacker.example.org/sitemap.xml")
    assert not dst.exists()


def test_reject_existing_output(env):
    src, dst, _ = env
    src.write_bytes(sitemap("https://docs.example.org/a"))
    dst.parent.mkdir()
    dst.write_text("preserve me")
    with pytest.raises(FileExistsError):
        run(env)
    assert dst.read_text() == "preserve me"


def test_reject_existing_reports(env):
    src, dst, _ = env
    src.write_bytes(sitemap("https://docs.example.org/a"))
    run(env)
    dst.unlink()
    with pytest.raises(FileExistsError):
        run(env)
    assert not dst.exists()


def test_gzip_sitemap(env):
    src, dst, rep = env
    gz = src.with_suffix(".xml.gz")
    with gzip.open(gz, "wb") as handle:
        handle.write(sitemap("https://docs.example.org/one/two"))
    report, _ = mod.collect(gz, dst, HOST, REFERENCE, RIGHTS,
                            report_dir=rep, normalizer=normalize)
    assert report["accepted_unlabeled_with_path"] == 1


def test_reject_large_decompressed(env, monkeypatch):
    src, dst, rep = env
    gz = src.with_suffix(".xml.gz")
    with gzip.open(gz, "wb") as handle:
        handle.write(sitemap("https://docs.example.org/a") + b" " * 5000)
    monkeypatch.setattr(mod, "MAX_XML_BYTES", 300)
    with pytest.raises(ValueError, match="Decompressed"):
        mod.collect(gz, dst, HOST, REFERENCE, RIGHTS,
                    report_dir=rep, normalizer=normalize)


def test_entry_cap(env, monkeypatch):
    src, dst, _ = env
    src.write_bytes(sitemap("https://docs.example.org/a", "https://docs.example.org/b"))
    monkeypatch.setattr(mod, "MAX_URLS", 1)
    with pytest.raises(ValueError, match="maximum URL"):
        run(env)
    assert not dst.exists()


def test_invalid_url_rejected_not_crash(env):
    src, dst, _ = env
    src.write_bytes(sitemap("https://docs.example.org:99999/a", "https://docs.example.org/b"))
    result, _ = run(env)
    assert result["invalid_url"] == 1
    assert result["accepted_unlabeled_with_path"] == 1


def test_reject_improper_output_extension(env):
    src, dst, rep = env
    src.write_bytes(sitemap("https://docs.example.org/a"))
    with pytest.raises(ValueError, match="csv.gz"):
        mod.collect(src, dst.with_suffix(".csv"), HOST, REFERENCE, RIGHTS,
                    report_dir=rep, normalizer=normalize)
