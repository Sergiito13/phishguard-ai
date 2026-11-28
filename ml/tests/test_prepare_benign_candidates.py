"""Synthetic-only unit tests for the conservative candidate-quality gate."""

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import prepare_benign_candidates as mod  # noqa: E402


def row(url="https://docs.site.test/docs/start", **kwargs):
    value = {
        "url": url,
        "source_id": "docs_source",
        "source_reference": "https://source.example.org/catalog",
        "license": "CC-BY-4.0",
        "collected_at": "2026-11-27",
    }
    value.update(kwargs)
    return value


def fake_domain(url):
    from urllib.parse import urlsplit
    host = urlsplit(url).hostname
    if host.endswith(".test"):
        return host, host, "domain:" + ".".join(host.split(".")[-2:]), "domain"
    return host, "", "", "unresolved_domain"


def classify(*rows, groups=()):
    return mod.classify_candidates(pd.DataFrame(rows), set(groups), fake_domain)


@pytest.mark.parametrize("url,reason", [
    ("https://site.test/docs/start", ""),
    ("HTTPS://SITE.TEST/docs", ""),
    ("http://site.test/docs?a=1", ""),
    ("https://site.test", "root_only"),
    ("https://site.test/", "root_only"),
    ("https://site.test/?page=1", "root_only"),
    ("ftp://site.test/docs", "invalid_url"),
    ("javascript:alert(1)", "invalid_url"),
    ("https://user:pass@site.test/docs", "invalid_url"),
    ("https://site.test:bad/docs", "invalid_url"),
    ("https://site.test:99999/docs", "invalid_url"),
    ("https://site.test/hello world", "invalid_url"),
    ("", "invalid_url"),
    (None, "invalid_url"),
    ("https://site.test/" + "x"*2050, "invalid_url"),
])
def test_url_validation(url, reason):
    _, detected = mod.parse_candidate_url(url)
    assert detected == reason


def test_canonical_key_removes_fragments_default_ports():
    a, _ = mod.parse_candidate_url("https://SITE.TEST:443/docs#fragment")
    b, _ = mod.parse_candidate_url("https://site.test/docs")
    assert a == b


@pytest.mark.parametrize("invalid", [
    {"source_id": "?wrong"},
    {"source_id": ""},
    {"license": ""},
    {"source_reference": "http://not-secure.test"},
    {"source_reference": "not a url"},
    {"collected_at": "2026/11/27"},
    {"collected_at": "2026-13-41"},
    {"collected_at": ""},
])
def test_provenance_rejected(invalid):
    assert not mod.valid_provenance(row(**invalid))


def test_provenance_valid():
    assert mod.valid_provenance(row())


def test_existing_group_rejected():
    result = classify(row(), groups={"domain:site.test"})
    assert result.iloc[0]["reason"] == "existing_domain_group"


def test_unverified_candidates_only():
    result = classify(row())
    assert result.iloc[0]["reason"] == "eligible_for_review"
    reports = mod.aggregate_reports(result)
    assert reports["overview"].iloc[0]["reviewed_and_confirmed_labels"] == 0


def test_duplicates_removed_by_canonical_key():
    result = classify(
        row("https://SITE.TEST:443/docs#one"),
        row("https://site.test/docs#two"),
    )
    assert result["reason"].tolist() == ["eligible_for_review", "duplicate_candidate"]


def test_root_only_not_eligible():
    result = classify(row("https://site.test"))
    assert result.iloc[0]["reason"] == "root_only"


def test_invalid_domain_group_rejected():
    result = classify(row("https://foo.org/docs"))
    assert result.iloc[0]["reason"] == "invalid_domain_group"


def test_multi_source_and_diversity_reports():
    result = classify(
        row("https://foo.site.test/a"),
        row("https://bar.site.test/b", source_id="other_source"),
        row("https://other.test/x", source_id="other_source"),
        row("https://site.test/"),
    )
    reports = mod.aggregate_reports(result)
    assert reports["overview"].iloc[0]["eligible_for_review"] == 3
    assert reports["overview"].iloc[0]["eligible_domain_groups"] == 2
    assert reports["overview"].iloc[0]["eligible_source_ids"] == 2
    assert reports["overview"].iloc[0]["rejected_rows"] == 1
    assert reports["sources"]["rows"].sum() == 4


def test_reports_no_identifiers(tmp_path):
    result = classify(row())
    reports = mod.aggregate_reports(result)
    mod.save_reports(reports, tmp_path)
    assert {f.name for f in tmp_path.iterdir()} == set(mod.REPORT_FILES.values())
    for path in tmp_path.iterdir():
        content = path.read_text(encoding="utf-8")
        assert "https://" not in content
        assert "domain:site.test" not in content


def test_reports_refuse_url_column(tmp_path):
    result = classify(row())
    reports = mod.aggregate_reports(result)
    reports["overview"]["url"] = "https://secret.test/path"
    with pytest.raises(ValueError):
        mod.save_reports(reports, tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_review_queue_opt_in_is_unverified(tmp_path):
    result = classify(row(), row("https://site.test/"))
    dest = tmp_path / "review_queue.csv"
    assert mod.save_review_queue(result, dest) == 1
    review = pd.read_csv(dest)
    assert len(review) == 1
    assert (review["review_status"] == "unverified").all()
    assert "label" not in review
    assert "url" in review


def test_inventory_reads_group_only(tmp_path):
    inventory = tmp_path / "domain_groups.csv"
    inventory.write_text(
        "group_key,label,url\ndomain:site.test,0,https://secret.test/path\n"
        "domain:other.test,1,https://evil.test/phish\n", encoding="utf-8"
    )
    assert mod.load_existing_groups(inventory) == {"domain:site.test", "domain:other.test"}


def test_missing_inventory_fails(tmp_path):
    with pytest.raises(FileNotFoundError):
        mod.load_existing_groups(tmp_path / "missing.csv")


def test_invalid_input_rejected(tmp_path):
    file = tmp_path / "candidates.csv"
    file.write_text("url,source_id\nhttps://site.test/docs,a\n", encoding="utf-8")
    with pytest.raises(ValueError):
        mod.load_candidates(file)


def test_input_with_automatic_labels_rejected(tmp_path):
    file = tmp_path / "candidates.csv"
    pd.DataFrame([dict(row(), label=0)]).to_csv(file, index=False)
    with pytest.raises(ValueError, match="labels"):
        mod.load_candidates(file)


def test_aggregate_empty_rejected():
    with pytest.raises(ValueError):
        mod.aggregate_reports(pd.DataFrame())


def test_processing_has_no_model_or_reserved_split_dependency():
    source = Path(mod.__file__).read_text(encoding="utf-8")
    assert "train.csv" not in source
    assert "validation.csv" not in source
    assert "test.csv" not in source
    assert "requests.get(" not in source
    assert "model.fit(" not in source
