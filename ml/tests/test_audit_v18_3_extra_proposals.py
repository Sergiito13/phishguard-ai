"""Synthetic offline tests for the separate 168-candidate audit."""
import csv
import importlib.util
import sys
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
spec = importlib.util.spec_from_file_location("audit_v18_3_extra_proposals", SRC / "audit_v18_3_extra_proposals.py")
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def row(host, suffix="one", label="0", license="rights reviewed"):
    u = f"https://{host}/docs/{suffix}"
    return {"candidate_id": m.hashlib.sha256(u.encode()).hexdigest(), "url": u, "group_key": f"domain:{host}",
            "label": label, "label_status": "ai_proposed_unverified" if label else "unverified",
            "source_id": "test", "source_reference": f"https://{host}/sitemap.xml",
            "source_license": license, "reviewer": "jarvis_ai", "review_date": "2026-12-10",
            "evidence_kind": "first_party_content" if label == "0" else "corroborated_abuse_report" if label == "1" else "",
            "evidence_reference": f"https://{host}/evidence" if label else "",
            "evidence_note": "Reviewed source and correct official content with independent references" if label else "",
            "confidence": "high" if label else "low"}


def norm(url):
    return url, True, False


def group(url):
    return "domain:" + url.split("/")[2]


def test_counts_and_avoids_auto_training():
    current = row("existing.example")
    rows = [row("new.example"), row("protected.example", license="redistribution rights not assessed"),
            row("existing.example", "different"), row("phish.example", label="1"), row("unknown.example", label="")]
    result = m.audit(rows, [current], {"domain:protected.example"}, norm, group)
    assert result["rows"] == 5
    assert result["proposed_benign"] == 3
    assert result["proposed_phishing"] == 1
    assert result["unclassified"] == 1
    assert result["overlap_reserved_groups"] == 1
    assert result["overlap_existing_review_groups"] == 1
    assert result["overlap_existing_review_urls"] == 0
    assert result["rights_unresolved"] == 1
    assert result["training_approval"] is False
    assert result["test_opened"] is False


def test_exact_duplicate_detected():
    r = row("x.example")
    with pytest.raises(ValueError, match="duplicate"):
        m.audit([r, r], [], {"domain:p"}, norm, group)


def test_changed_id_detected():
    r = row("x.example"); r["candidate_id"] = "0" * 64
    with pytest.raises(ValueError, match="inconsistent"):
        m.audit([r], [], {"domain:p"}, norm, group)


def test_bad_group_recorded_no_label_approval():
    r = row("x.example"); r["group_key"] = "domain:y.example"
    res = m.audit([r], [], {"domain:p"}, norm, group)
    assert res["bad_group_key"] == 1
    assert res["proposed_benign"] == 0


def test_wrong_label_status_rejected():
    r = row("x.example"); r["label_status"] = "verified"
    with pytest.raises(ValueError, match="proposed"):
        m.audit([r], [], {"domain:p"}, norm, group)


def test_same_url_overlap():
    r = row("x.example")
    res = m.audit([r], [r], {"domain:p"}, norm, group)
    assert res["overlap_existing_review_urls"] == 1
