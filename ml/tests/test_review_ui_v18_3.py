"""Synthetic offline tests for read-only V18.3 AI proposals; no real user data."""
from __future__ import annotations

import csv
import importlib.util
import json
import sys
from datetime import date
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
spec = importlib.util.spec_from_file_location("review_ui_v18_3", SRC / "review_ui_v18_3.py")
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def candidates():
    out = []
    for i in range(3):
        url = f"https://legitimate{i}.example/docs/guide-{i}"
        out.append({
            "candidate_id": m.v18.digest(url), "url": url,
            "group_key": f"domain:legitimate{i}.example",
            "candidate_source": "firstparty_sitemap_unlabeled",
            "source_reference": "https://research.example.org/sitemap.xml",
            "source_license": "Sample metadata educational reuse permitted",
            "source_claim": "", "source_label_status": "unverified",
        })
    return out


def proposal(q, *, label="0", confidence="high"):
    return dict(candidate_id=q["candidate_id"], url=q["url"], label=label,
                group_key=q["group_key"], label_status="ai_proposed_unverified" if label else "unverified",
                source_id=q["candidate_source"], source_reference=q["source_reference"],
                source_license=q["source_license"], reviewer="jarvis_ai",
                review_date=date.today().isoformat(),
                evidence_kind="first_party_content" if label == "0" else "corroborated_abuse_report" if label == "1" else "",
                evidence_reference="https://research.example.org/record/123" if label else "",
                evidence_note="Evidence from an independently checked official record on this exact URL" if label else "",
                confidence=confidence)


def write(path, rows, fields=m.AI_FIELDS):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


@pytest.fixture
def setup(tmp_path, monkeypatch):
    monkeypatch.setattr(m.v18, "V18", tmp_path)
    q = candidates()
    p = tmp_path / "ai_review_proposals.csv"
    return q, p


def test_valid_two_labels_and_unclassified(setup):
    q, p = setup
    data = [proposal(q[0]), proposal(q[1], label="1"), proposal(q[2], label="", confidence="low")]
    write(p, data)
    found = m.load_ai(p, q)
    assert len(found) == 3
    assert found[q[0]["candidate_id"]]["label"] == "0"
    assert found[q[1]["candidate_id"]]["label"] == "1"
    assert found[q[2]["candidate_id"]]["label"] == ""
    assert "reviewer" not in found[q[0]["candidate_id"]]


def test_missing_ai_file_remains_usable(setup):
    q, p = setup
    assert m.load_ai(p, q) == {}


def test_missing_fields_rejected(setup):
    q, p = setup
    row = proposal(q[0]); row.pop("evidence_note")
    write(p, [row], tuple(row))
    with pytest.raises(ValueError, match="columns"):
        m.load_ai(p, q)


def test_no_duplicate_ids(setup):
    q, p = setup
    row = proposal(q[0]); write(p, [row, row])
    with pytest.raises(ValueError, match="duplicate"):
        m.load_ai(p, q)


def test_unknown_id_rejected(setup):
    q, p = setup
    row = proposal(q[0]); row["candidate_id"] = "0" * 64
    write(p, [row])
    with pytest.raises(ValueError, match="does not match"):
        m.load_ai(p, q)


def test_changed_url_detected(setup):
    q, p = setup
    row = proposal(q[0]); row["url"] += "-modified"
    write(p, [row])
    with pytest.raises(ValueError, match="immutable candidate queue"):
        m.load_ai(p, q)


def test_changed_group_detected(setup):
    q, p = setup
    row = proposal(q[0]); row["group_key"] = "domain:other.example"
    write(p, [row])
    with pytest.raises(ValueError, match="immutable candidate queue"):
        m.load_ai(p, q)


def test_ai_approval_status_not_allowed(setup):
    q, p = setup
    row = proposal(q[0]); row["label_status"] = "verified"
    write(p, [row])
    with pytest.raises(ValueError, match="marked unverified"):
        m.load_ai(p, q)


def test_missing_labeled_evidence_rejected(setup):
    q, p = setup
    row = proposal(q[0]); row["evidence_note"] = ""
    write(p, [row])
    with pytest.raises(ValueError, match="lacks documented evidence"):
        m.load_ai(p, q)


def test_bad_evidence_kind_rejected(setup):
    q, p = setup
    row = proposal(q[0]); row["evidence_kind"] = "corroborated_abuse_report"
    write(p, [row])
    with pytest.raises(ValueError, match="conflicts"):
        m.load_ai(p, q)


def test_evidence_reference_scheme_rejected(setup):
    q, p = setup
    row = proposal(q[0]); row["evidence_reference"] = "javascript:alert(1)"
    write(p, [row])
    with pytest.raises(ValueError, match="reference"):
        m.load_ai(p, q)


def test_bad_confidence_rejected(setup):
    q, p = setup
    row = proposal(q[0]); row["confidence"] = "extreme"
    write(p, [row])
    with pytest.raises(ValueError, match="confidence"):
        m.load_ai(p, q)


def test_wrong_unclassified_status_rejected(setup):
    q, p = setup
    row = proposal(q[0], label="", confidence="low"); row["label_status"] = "ai_proposed_unverified"
    write(p, [row])
    with pytest.raises(ValueError, match="Unclassified"):
        m.load_ai(p, q)


def test_extra_source_rows_are_not_automatically_added(setup):
    q, p = setup
    extra = {**q[0], "url": "https://extra.example/docs/hi", "group_key": "domain:extra.example"}
    extra["candidate_id"] = m.v18.digest(extra["url"])
    write(p, [proposal(extra)])
    with pytest.raises(ValueError, match="immutable candidate queue"):
        m.load_ai(p, q)


def test_symlinks_refused(setup):
    q, p = setup
    actual = p.parent / "actual.csv"
    write(actual, [proposal(q[0])])
    try:
        p.symlink_to(actual)
    except (OSError, NotImplementedError):
        pytest.skip("Symlinks not available on this filesystem")
    with pytest.raises(ValueError, match="regular"):
        m.load_ai(p, q)


def test_json_stats_only_aggregates(setup, monkeypatch):
    q, p = setup
    write(p, [proposal(q[0]), proposal(q[1], label="", confidence="low")])
    monkeypatch.setattr(m.original.v181, "load_combined", lambda: (
        q,
        [{"candidate_id": x["candidate_id"], **{k: "" for k in m.v18.REVIEW_FIELDS if k != "candidate_id"}} for x in q],
        {"base_count": len(q), "new_count": 0, "new_groups": 0},
    ))
    store = m.JarvisStore(p)
    stats = store.stats()
    assert stats["ai"] == {"available": True, "matched": 2, "benign_proposed": 1,
                           "phishing_proposed": 0, "unclassified": 1,
                           "missing_proposals": 1, "approved_by_ai": 0}
    assert stats["approved_total"] == 0
    assert "legitimate0.example" not in json.dumps(stats)
    items = store.items(status="all", batch="all", search="", offset=0)
    assert items["items"][0]["ai_proposal"]["label"] == "0"
    assert items["items"][1]["ai_proposal"]["label"] == ""
    assert items["items"][2]["ai_proposal"] is None


def test_html_only_text_no_automatic_save():
    page = m.extend_page(m.original.PAGE)
    assert "text('aiEvidence'" in page
    assert "text('aiNote'" in page
    assert "Usar como borrador (sin guardar)" in page
    assert "fill('reviewer','');fill('date','');" in page
    assert "No se visitan enlaces automáticamente" in page
    assert "href=p.evidence_reference" not in page
    assert "fetch(p.evidence_reference" not in page
    assert "save(false)" in page  # Only the existing manual save action remains.


def test_html_cannot_patch_unknown_parent():
    with pytest.raises(ValueError, match="Unexpected V18.2"):
        m.extend_page("<html>wrong implementation</html>")
