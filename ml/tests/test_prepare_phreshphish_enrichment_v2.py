"""Unit tests for local-only source-labeled candidate gate."""
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from prepare_phreshphish_enrichment_v2 import (
    grouping_url, safe_url_identity, classify_candidates,
)


def resolve_group(u):
    from urllib.parse import urlsplit
    host = urlsplit(u).hostname
    if not host or "." not in host:
        raise ValueError("invalid host")
    return "domain:" + ".".join(host.split(".")[-2:])


def test_grouping_keeps_original_for_known_scheme():
    assert grouping_url("http://foo.example/a") == ("http://foo.example/a", False)
    assert grouping_url("foo.example/a") == ("https://foo.example/a", True)
    assert grouping_url("//foo.example/a") == ("https://foo.example/a", True)
    with pytest.raises(ValueError):
        grouping_url("/a")


def test_identity_conservative_does_not_merge_scheme_or_www():
    assert safe_url_identity("https://foo.example") == safe_url_identity("https://FOO.example/")
    assert safe_url_identity("http://foo.example") != safe_url_identity("https://foo.example")
    assert safe_url_identity("https://www.foo.example") != safe_url_identity("https://foo.example")
    assert safe_url_identity("foo.example") != safe_url_identity("https://foo.example")


def test_known_and_reserved_groups_excluded():
    rows = pd.DataFrame({"url": ["https://a.existing.org/foo", "https://safe.new.org/path"],
                         "label": ["benign", "phish"]})
    out, stats = classify_candidates(rows, resolve_group, {"domain:existing.org"})
    assert len(out) == 1
    assert out.iloc[0]["url"] == "https://safe.new.org/path"
    assert stats["excluded_known_or_reserved_group"] == 1


def test_conflicts_quarantined_not_reassigned():
    rows = pd.DataFrame({"url": ["https://same.example/a", "https://same.example/a", "https://new.example/foo"],
                         "label": ["benign", "phish", "benign"]})
    out, stats = classify_candidates(rows, resolve_group, set())
    assert len(out) == 1
    assert out.iloc[0]["url"] == "https://new.example/foo"
    assert stats["conflicting_label_rows"] == 2


def test_cap_is_per_group_and_labels_remain_unverified():
    rows = pd.DataFrame({"url": [f"https://a.example.com/a{i}" for i in range(20)],
                         "label": ["benign"] * 20})
    out, stats = classify_candidates(rows, resolve_group, set(), max_per_group=3)
    assert len(out) == 3
    assert stats["over_group_limit"] == 17
    assert set(out["label_status"]) == {"source_provided_unverified"}
    assert out["has_path"].all()


def test_source_order_does_not_change_selected_urls():
    rows = pd.DataFrame({"url": [f"https://x.example.com/{i}" for i in range(16)],
                         "label": ["benign"] * 16})
    a, _ = classify_candidates(rows, resolve_group, set(), max_per_group=4)
    b, _ = classify_candidates(rows.sample(frac=1, random_state=91), resolve_group, set(), max_per_group=4)
    assert set(a["url"]) == set(b["url"])
